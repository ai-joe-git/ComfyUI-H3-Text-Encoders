"""Bounded, invalidating device cache for bundled LoRA tensors.

Why this exists
---------------
``_apply_te_lora_hooks`` / ``_apply_vis_lora_hooks`` register forward hooks that
convert the bundled LoRA A/B tensors on *every* hooked module forward::

    a_dev = a_t.to(device=x.device, dtype=x.dtype)
    b_dev = b_t.to(device=x.device, dtype=x.dtype)

The tensors come from ``safe_open(..., device="cpu")`` and are retained on the
host, so ``Tensor.to`` can never return the same object: the device differs, so
PyTorch allocates a new tensor and performs a pageable host->device copy. For
the shipped ``minimax_h3_32b_pk_lora_vision_qwen3.8_27b`` key that is 256 text
modules / 512 tensors / 304 MiB of FP16 weights, and 110 vision modules /
16 MiB, re-transferred once per text encode and once per vision pass.

Design constraints (each is a test in ``tests/test_lora_cache.py``):

* identity   - an entry is valid only for the same LoRA dict generation and the
               same source tensor objects; replacing the file or the tensors
               invalidates it without a global flush;
* device     - the destination device and dtype are part of the key, and a
               device change clears everything (a moved model never keeps stale
               device memory alive);
* offloading  - nothing is cached when the activation device is not an
               accelerator, so a CPU-offloaded encoder never pins GPU memory;
* lifetime   - the cache is attached to the CLIP object by the caller and is
               cleared by a weakref finalizer when that object dies, so
               ComfyUI unloading the text encoder still frees the weights;
* bounds     - a byte cap evicts everything before it is exceeded;
* concurrency - a lock guards the dict; a hit never holds it during tensor math.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

import torch

#: Default cap. The shipped TE key is 304 MiB and the vision key 16 MiB, so this
#: holds a realistic key with headroom while still bounding a bad caller.
DEFAULT_MAX_BYTES = 768 * 1024 * 1024


class _Entry:
    __slots__ = ("generation", "a_id", "b_id", "a", "b", "nbytes")

    def __init__(self, generation, a_id, b_id, a, b, nbytes):
        self.generation = generation
        self.a_id = a_id
        self.b_id = b_id
        self.a = a
        self.b = b
        self.nbytes = nbytes


class LoraDeviceCache:
    """Per-object cache mapping (module, device, dtype) -> converted A/B pair."""

    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES, tag: str = "lora",
                 cache_cpu: bool = False):
        self.tag = tag
        self.max_bytes = int(max_bytes)
        #: CPU is never cached by default: an offloaded encoder must not pin
        #: device memory. Tests enable it to exercise the cache on CPU tensors.
        self.cache_cpu = bool(cache_cpu)
        self._lock = threading.Lock()
        self._entries: Dict[Tuple[str, str, Optional[int], torch.dtype], _Entry] = {}
        self._bytes = 0
        self._device: Optional[str] = None
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    # -- introspection ---------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "tag": self.tag,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "entries": len(self._entries),
                "cached_bytes": self._bytes,
                "max_bytes": self.max_bytes,
                "device": self._device,
            }

    # -- lifecycle -------------------------------------------------------------
    def clear(self) -> int:
        """Drop every cached tensor and report how many entries were released."""
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            self._bytes = 0
            self._device = None
            return n

    def release(self) -> None:
        """Alias kept explicit for callers that unload a model."""
        self.clear()

    # -- main entry point ------------------------------------------------------
    def get(
        self,
        key: str,
        generation: Any,
        a_cpu: torch.Tensor,
        b_cpu: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return A/B on (device, dtype), allocating at most once per generation.

        Never caches when ``device`` is not an accelerator: a CPU-offloaded text
        encoder must not leave accelerator memory behind.
        """
        device = torch.device(device)
        cacheable = self.cache_cpu or device.type != "cpu"
        slot = (key, device.type, device.index, dtype)

        with self._lock:
            if self._device != device.type:
                # The model moved between accelerator classes or to CPU: nothing
                # cached for the previous device may survive.
                if self._device is not None and self._entries:
                    self.evictions += len(self._entries)
                    self._entries.clear()
                    self._bytes = 0
                self._device = device.type
            if cacheable:
                entry = self._entries.get(slot)
                if (
                    entry is not None
                    and entry.generation == generation
                    and entry.a_id == id(a_cpu)
                    and entry.b_id == id(b_cpu)
                ):
                    self.hits += 1
                    return entry.a, entry.b

        # Miss (or not cacheable): convert outside the lock.
        a_dev = a_cpu if (a_cpu.device == device and a_cpu.dtype == dtype) else a_cpu.to(device=device, dtype=dtype)
        b_dev = b_cpu if (b_cpu.device == device and b_cpu.dtype == dtype) else b_cpu.to(device=device, dtype=dtype)

        with self._lock:
            self.misses += 1
            if not cacheable:
                return a_dev, b_dev
            old = self._entries.pop(slot, None)
            if old is not None:
                self._bytes -= old.nbytes
            nbytes = a_dev.numel() * a_dev.element_size() + b_dev.numel() * b_dev.element_size()
            if self._bytes + nbytes > self.max_bytes:
                self.evictions += len(self._entries)
                self._entries.clear()
                self._bytes = 0
            self._entries[slot] = _Entry(generation, id(a_cpu), id(b_cpu), a_dev, b_dev, nbytes)
            self._bytes += nbytes
            return a_dev, b_dev


def attach(root: Any, attribute: str, tag: str, max_bytes: int = DEFAULT_MAX_BYTES) -> LoraDeviceCache:
    """Return the cache stored on ``root``, creating it once.

    The cache is bound to the CLIP object's lifetime with ``weakref.finalize`` so
    that unloading the text encoder releases the converted weights.
    """
    cache = getattr(root, attribute, None)
    if isinstance(cache, LoraDeviceCache):
        return cache
    cache = LoraDeviceCache(max_bytes=max_bytes, tag=tag)
    try:
        setattr(root, attribute, cache)
    except Exception:  # noqa: BLE001 - a slotted object must not break encoding
        return cache
    try:
        import weakref

        weakref.finalize(root, cache.clear)
    except Exception:  # noqa: BLE001
        pass
    return cache


def enabled_from_env(value: Optional[str]) -> bool:
    """``RIVERFIELD_TE_LORA_CACHE=0`` disables reuse; anything else enables it."""
    return (value or "1").strip().lower() not in ("0", "false", "off", "no")

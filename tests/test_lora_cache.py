"""CPU-only tests for the bundled-LoRA device cache and the hook math.

No CUDA/HIP device is touched: the tests run on CPU tensors, plus the `meta`
device to emulate a second accelerator without allocating anything.

    python3 -m unittest discover -s tests -p 'test_lora_cache.py' -v
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, filename: str):
    """Load a module by path so the package __init__ (ComfyUI imports) is not run."""
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lora_cache = _load("riverfield_lora_cache", "lora_cache.py")


def _pair(rank=4, n_in=16, n_out=8, dtype=torch.float16):
    g = torch.Generator().manual_seed(7)
    a = torch.randn(rank, n_in, generator=g, dtype=torch.float32).to(dtype)
    b = torch.randn(n_out, rank, generator=g, dtype=torch.float32).to(dtype)
    return a, b


class CacheKeyTests(unittest.TestCase):
    def setUp(self):
        self.cache = lora_cache.LoraDeviceCache(cache_cpu=True, tag="test")
        self.a, self.b = _pair()
        self.cpu = torch.device("cpu")

    def test_second_call_is_a_hit_and_returns_the_same_object(self):
        a1, b1 = self.cache.get("m", 1, self.a, self.b, self.cpu, torch.float16)
        a2, b2 = self.cache.get("m", 1, self.a, self.b, self.cpu, torch.float16)
        self.assertIs(a1, a2)
        self.assertIs(b1, b2)
        self.assertEqual(self.cache.stats()["hits"], 1)
        self.assertEqual(self.cache.stats()["misses"], 1)

    def test_generation_change_invalidates(self):
        # meta device forces a real conversion, so a stale entry is observable.
        meta = torch.device("meta")
        a1, _ = self.cache.get("m", 1, self.a, self.b, meta, torch.float16)
        a2, _ = self.cache.get("m", 2, self.a, self.b, meta, torch.float16)
        self.assertIsNot(a1, a2)
        self.assertEqual(self.cache.stats()["misses"], 2)

    def test_replaced_source_tensor_invalidates(self):
        self.cache.get("m", 1, self.a, self.b, self.cpu, torch.float16)
        a_new, b_new = self.a.clone(), self.b.clone()
        a2, _ = self.cache.get("m", 1, a_new, b_new, self.cpu, torch.float16)
        self.assertEqual(self.cache.stats()["misses"], 2)

    def test_dtype_is_part_of_the_key(self):
        self.cache.get("m", 1, self.a, self.b, self.cpu, torch.float16)
        a2, b2 = self.cache.get("m", 1, self.a, self.b, self.cpu, torch.float32)
        self.assertEqual(a2.dtype, torch.float32)
        self.assertEqual(b2.dtype, torch.float32)
        self.assertEqual(self.cache.stats()["misses"], 2)

    def test_module_name_is_part_of_the_key(self):
        meta = torch.device("meta")
        a1, _ = self.cache.get("m1", 1, self.a, self.b, meta, torch.float16)
        a2, _ = self.cache.get("m2", 1, self.a, self.b, meta, torch.float16)
        self.assertIsNot(a1, a2)
        self.assertEqual(self.cache.stats()["misses"], 2)

    def test_to_returns_the_same_object_when_nothing_changes(self):
        # Documents why the old code could not avoid a copy: this branch is only
        # taken when the source already sits on the destination device.
        a_dev = self.a.to(device=self.cpu, dtype=torch.float16)
        self.assertIs(a_dev, self.a)
        a_cuda_like = self.a.to(device=torch.device("meta"), dtype=torch.float16)
        self.assertIsNot(a_cuda_like, self.a)

    def test_clear_releases_every_entry(self):
        self.cache.get("m1", 1, self.a, self.b, self.cpu, torch.float16)
        self.cache.get("m2", 1, self.a, self.b, self.cpu, torch.float16)
        self.assertEqual(self.cache.clear(), 2)
        self.assertEqual(self.cache.stats()["cached_bytes"], 0)


class CacheBoundsTests(unittest.TestCase):
    def test_byte_cap_evicts_instead_of_growing(self):
        a, b = _pair(rank=64, n_in=512, n_out=512)          # ~128 KiB per entry
        cache = lora_cache.LoraDeviceCache(max_bytes=256 * 1024, cache_cpu=True)
        cpu = torch.device("cpu")
        for i in range(6):
            cache.get(f"m{i}", 1, a, b, cpu, torch.float16)
        stats = cache.stats()
        self.assertLessEqual(stats["cached_bytes"], cache.max_bytes)
        self.assertGreater(stats["evictions"], 0)

    def test_cpu_device_is_not_cached_by_default(self):
        a, b = _pair()
        cache = lora_cache.LoraDeviceCache()
        cache.get("m", 1, a, b, torch.device("cpu"), torch.float16)
        self.assertEqual(cache.stats()["cached_bytes"], 0)
        self.assertEqual(cache.stats()["entries"], 0)

    def test_device_change_clears_previous_device(self):
        a, b = _pair()
        cache = lora_cache.LoraDeviceCache(cache_cpu=True)
        cache.get("m", 1, a, b, torch.device("cpu"), torch.float16)
        self.assertGreater(cache.stats()["cached_bytes"], 0)
        cache.get("m", 1, a, b, torch.device("meta"), torch.float16)
        # the CPU entry is gone once the model moved to another device type
        self.assertEqual(cache.stats()["device"], "meta")
        self.assertLessEqual(cache.stats()["entries"], 1)


class HookMathTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(3, 16, dtype=torch.float16)
        self.out = torch.randn(3, 8, dtype=torch.float16)
        self.a, self.b = _pair()

    def _reference(self, x, out, a, b, scale):
        return out + (torch.nn.functional.linear(
            torch.nn.functional.linear(x, a), b) * scale).to(out.dtype)

    def test_uncached_hook_matches_manual_math(self):
        hook = self._hook(cache=None)
        got = hook(None, (self.x,), self.out)
        want = self._reference(self.x, self.out, self.a, self.b, 0.5)
        self.assertTrue(torch.equal(got, want))

    def test_cached_hook_is_bitwise_identical_to_uncached(self):
        cache = lora_cache.LoraDeviceCache(cache_cpu=True)
        cached = self._hook(cache=cache)
        plain = self._hook(cache=None)
        for _ in range(3):          # repeated forwards must reuse the tensors
            got_cached = cached(None, (self.x,), self.out)
            got_plain = plain(None, (self.x,), self.out)
            self.assertTrue(torch.equal(got_cached, got_plain))
        self.assertEqual(cache.stats()["misses"], 1)
        self.assertEqual(cache.stats()["hits"], 2)

    def test_hook_passes_through_non_tensor_inputs(self):
        hook = self._hook(cache=lora_cache.LoraDeviceCache(cache_cpu=True))
        self.assertIs(hook(None, (), self.out), self.out)

    def _hook(self, cache):
        nodes = _load_nodes_hook()
        return nodes(self.a, self.b, 0.5, cache, "layers.0.mlp.up_proj", 1)


def _load_nodes_hook():
    """Extract `_lora_delta_hook` without importing the ComfyUI-dependent package."""
    source = (PROJECT_ROOT / "nodes.py").read_text()
    start = source.index("def _lora_delta_hook(")
    end = source.index("def _apply_te_lora_hooks(")
    namespace = {"torch": torch, "Any": object}
    exec(compile(source[start:end], "nodes.py", "exec"), namespace)  # noqa: S102
    return namespace["_lora_delta_hook"]


class AttachTests(unittest.TestCase):
    def test_attach_reuses_one_cache_per_object(self):
        root = torch.nn.Module()
        c1 = lora_cache.attach(root, "_c", "te")
        c2 = lora_cache.attach(root, "_c", "te")
        self.assertIs(c1, c2)

    def test_attach_survives_a_slotted_object(self):
        class Slotted:
            __slots__ = ()

        cache = lora_cache.attach(Slotted(), "_c", "te")
        self.assertIsInstance(cache, lora_cache.LoraDeviceCache)

    def test_env_switch(self):
        self.assertTrue(lora_cache.enabled_from_env(None))
        self.assertTrue(lora_cache.enabled_from_env("1"))
        for off in ("0", "false", "OFF", "no"):
            self.assertFalse(lora_cache.enabled_from_env(off))


if __name__ == "__main__":
    unittest.main()

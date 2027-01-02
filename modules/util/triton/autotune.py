"""Shared Triton autotune helpers for the fused bf16 SR kernels.

Elementwise config set, do_bench wrapper, in-place restore hooks for the
autotuner's benchmarking reruns, and a ``check_disk_cache`` patch.

The patch is required on stock Triton 3.9: ``cache_results=True`` writes the
tuning key via ``json.dumps``, which raises TypeError on ``tl.constexpr`` /
``tl.dtype`` key entries (our WD_MODE/UPDATE_MODE constexprs). The patch
stringifies the key for the JSON payload only; the in-memory lookup key stays
the original tuple, so cached timings are reused across processes.
"""

from __future__ import annotations

import builtins
import hashlib
import json

import torch

import triton
from triton.compiler.compiler import make_backend
from triton.runtime.autotuner import (
    Autotuner,
    get_cache_invalidating_env_vars,
    triton_key,
)
from triton.runtime.cache import get_cache_manager
from triton.runtime.driver import driver

_NUM_SM_CACHE: dict = {}


def num_sms(device) -> int:
    """Physical SM count of device (cached)."""
    if device not in _NUM_SM_CACHE:
        _NUM_SM_CACHE[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SM_CACHE[device]


def _autotune_do_bench(fn, quantiles):
    import triton.testing
    return triton.testing.do_bench(fn, warmup=10, rep=30, quantiles=quantiles)


def sr_configs():
    """Elementwise SR-apply configs: BLOCK x warps (num_stages is irrelevant
    for a single load-compute-store pass)."""
    return [
        triton.Config({"BLOCK": b}, num_warps=w, num_stages=1)
        for b in (256, 512, 1024, 2048, 4096)
        for w in (2, 4, 8)
    ]


class _RestoreState:
    """Snapshot/restore hook pair for in-place kernels: the autotuner reruns
    the kernel during benchmarking, which would compound writes into the
    target. Set ``.tensors`` before each launch; pre/post hooks clone and
    restore around every config trial."""

    def __init__(self):
        self.tensors: list = []
        self._snap: list = []

    def pre(self, kwargs, reset_only=False):
        if not reset_only:
            self._snap = [t.clone() for t in self.tensors]

    def post(self, kwargs, exception):
        for t, s in zip(self.tensors, self._snap, strict=True):
            t.copy_(s)
        self._snap = []


def _check_disk_cache(self, tuning_key, configs, bench_fn):
    # We can't serialize prehooks, so just give up and run the benchmarks.
    if not tuning_key or any(cfg.pre_hook for cfg in configs):
        bench_fn()
        return False

    fn = self.fn
    while not hasattr(fn, "cache_key"):
        fn = fn.fn

    env_vars = get_cache_invalidating_env_vars()
    cache_key = [
        triton_key(),
        make_backend(driver.active.get_current_target()).hash(),
        fn.cache_key,
        str(sorted(env_vars.items())),
        str(tuning_key),
    ] + [str(c) for c in configs]
    cache_key = hashlib.sha256("-".join(cache_key).encode("utf-8")).hexdigest()
    cache = get_cache_manager(cache_key)
    file_name = f"{fn.__name__[:150]}.autotune.json"
    path = cache.get_file(file_name)
    if path:
        with open(path, "r") as cached_configs:
            timings = json.load(cached_configs)["configs_timings"]
            timings = {triton.Config(**config): timing for config, timing in timings}
            self.cache[tuning_key] = builtins.min(timings, key=timings.get)
            self.configs_timings = timings
        return True

    bench_fn()
    cache.put(
        json.dumps({
            "key": [str(k) for k in tuning_key],
            "configs_timings": [
                (config.__dict__, timings)
                for config, timings in self.configs_timings.items()
                if not config.pre_hook
            ],
        }), file_name, binary=False)
    return False


if getattr(Autotuner, "_onetrainer_patched", False) is not True:
    Autotuner.check_disk_cache = _check_disk_cache
    Autotuner._onetrainer_patched = True

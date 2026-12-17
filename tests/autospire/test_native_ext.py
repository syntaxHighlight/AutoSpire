"""Verification tests for the PyO3 3.14t + rust-numpy `_spire_native` extension."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from autospire.engine.native_ext import default_extension_path, load_native_extension


def test_native_extension_loads_without_enabling_gil() -> None:
    ext = load_native_extension()
    assert load_native_extension(default_extension_path().resolve()) is ext
    tag, gil_disabled = ext.abi_info()
    assert tag.startswith("spire-native-pyo3-")
    assert gil_disabled is True
    assert not getattr(sys, "_is_gil_enabled", lambda: False)()


def test_native_extension_rust_numpy_in_place_and_prefix_sum() -> None:
    ext = load_native_extension()
    buf = np.zeros(16, dtype=np.int32)
    written = ext.fill_i32_into(buf, 10)
    assert written == 16
    assert np.array_equal(buf, np.arange(10, 26, dtype=np.int32))

    counts = np.array([3, 0, 5, 2], dtype=np.int32)
    offsets = ext.prefix_sum_i32(counts)
    assert offsets.dtype == np.int32
    assert np.array_equal(offsets, np.array([0, 3, 3, 8, 10], dtype=np.int32))


def test_native_extension_free_threaded_concurrent_calls() -> None:
    ext = load_native_extension()

    def worker(tid: int) -> bool:
        buf = np.empty(64, dtype=np.int32)
        for step in range(25):
            base = tid * 1000 + step
            assert ext.fill_i32_into(buf, base) == 64
            if buf[0] != base or buf[-1] != base + 63:
                return False
            offsets = ext.prefix_sum_i32(np.ones(16, dtype=np.int32))
            if int(offsets[-1]) != 16:
                return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))
    assert all(results)
    assert not getattr(sys, "_is_gil_enabled", lambda: False)()

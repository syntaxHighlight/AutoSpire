"""Numerical map layout kernels agree for arbitrary ownership subtrees."""

import importlib.util
from unittest.mock import patch

import numpy as np
import pytest

from encoding.array_kernels import (
    _map_selection_loop,
    _map_selection_numpy,
    data_jit_mode,
    map_selection,
    validate_data_jit,
)


def test_map_selection_randomized_and_empty_boundaries() -> None:
    rng = np.random.default_rng(9231)
    for roots_count in (0, 1, 2, 12):
        for _ in range(12):
            prefix = int(rng.integers(0, 9))
            sizes = rng.integers(1, 7, size=roots_count, dtype=np.int64)
            roots = prefix + np.cumsum(sizes) - sizes
            count = prefix + int(sizes.sum())
            blocks = np.zeros(count, dtype=np.int64)
            blocks[prefix:] = 8
            retained = rng.random(count) < 0.25
            edges = rng.integers(0, max(1, count), size=(count * 2, 3), dtype=np.int64)
            expected_keep = blocks != 8
            for root, size in zip(roots.tolist(), sizes.tolist(), strict=True):
                expected_keep[root:root + size] = retained[root:root + size].any()
            selected = np.flatnonzero(expected_keep)
            expected_positions = np.full(count, -1, dtype=np.int64)
            expected_positions[selected] = np.arange(len(selected))
            expected_edges = np.array([
                (expected_positions[source], kind, expected_positions[target])
                for source, kind, target in edges.tolist()
                if expected_keep[source] and expected_keep[target]
            ], dtype=np.int64).reshape(-1, 3)
            for kernel in (_map_selection_numpy, _map_selection_loop):
                actual = kernel(blocks, roots, retained, edges, 8)
                for value, expected in zip(actual, (
                    expected_keep, selected, expected_positions, expected_edges,
                ), strict=True):
                    np.testing.assert_array_equal(value, expected)
                np.testing.assert_array_equal(blocks[prefix:], 8)


def test_backend_is_optional_explicit_and_scope_is_restored() -> None:
    blocks = np.array([0, 8], dtype=np.int64)
    roots = np.array([1], dtype=np.int64)
    retained = np.array([False, False])
    edges = np.empty((0, 3), dtype=np.int64)
    with patch('encoding.array_kernels._numba_map_kernel', return_value=_map_selection_loop) as jit:
        with data_jit_mode('off'):
            map_selection(blocks, roots, retained, edges, 8)
        jit.assert_not_called()
        with pytest.raises(ValueError, match='restore mode'):
            with data_jit_mode('numba'):
                map_selection(blocks, roots, retained, edges, 8)
                raise ValueError('restore mode')
        calls = jit.call_count
        map_selection(blocks, roots, retained, edges, 8)
        assert jit.call_count == calls
    with pytest.raises(ValueError, match='unsupported data JIT mode'):
        validate_data_jit('cuda')


def test_missing_numba_is_reported_only_when_selected() -> None:
    from encoding.array_kernels import _numba_map_kernel

    _numba_map_kernel.cache_clear()
    try:
        with patch('encoding.array_kernels.import_module', side_effect=ImportError('no numba')):
            assert validate_data_jit('off') == 'off'
            with pytest.raises(RuntimeError, match='requires a compatible Numba'):
                validate_data_jit('numba')
    finally:
        _numba_map_kernel.cache_clear()


@pytest.mark.skipif(importlib.util.find_spec('numba') is None, reason='optional Numba extra absent')
def test_numba_nopython_kernel_matches_numpy() -> None:
    from encoding.array_kernels import _numba_map_kernel

    rng = np.random.default_rng(128)
    for size in (0, 1, 16, 93):
        blocks = np.full(size, 8, dtype=np.int64)
        roots = np.arange(0, size, 3, dtype=np.int64)
        retained = rng.random(size) < 0.3
        edges = rng.integers(0, max(1, size), size=(size * 3, 3), dtype=np.int64)
        expected = _map_selection_numpy(blocks, roots, retained, edges, 8)
        with data_jit_mode('numba'):
            actual = map_selection(blocks, roots, retained, edges, 8)
        for result, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(result, reference)
    assert getattr(_numba_map_kernel(), 'nopython_signatures')

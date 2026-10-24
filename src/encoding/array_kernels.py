"""CPU array layout kernels with an explicitly selected optional Numba backend.

Only numerical arrays cross the compilation boundary. Torch tensors, references,
vocabulary objects and scene dictionaries stay in their normal Python callers.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from importlib import import_module
from typing import Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

type DataJitMode = Literal['off', 'numba']
type IntArray = NDArray[np.int64]
type BoolArray = NDArray[np.bool_]
type MapSelection = tuple[BoolArray, IntArray, IntArray, IntArray]
type MapKernel = Callable[[IntArray, IntArray, BoolArray, IntArray, int], MapSelection]

_mode: ContextVar[DataJitMode] = ContextVar('array_data_jit_mode', default='off')


class _Njit(Protocol):
    def __call__(self, *, cache: bool) -> Callable[[MapKernel], MapKernel]: ...


@lru_cache(maxsize=1)
def _numba_map_kernel() -> MapKernel:
    try:
        # Numba is optional and has no bundled typing declaration for its
        # decorator; narrow its documented numerical-callable interface here.
        njit = cast(_Njit, getattr(import_module('numba'), 'njit'))
    except (ImportError, OSError, AttributeError, ValueError, RuntimeError) as error:
        raise RuntimeError(
            'data JIT mode numba requires a compatible Numba installation; '
            'install the data-jit extra or select data JIT mode off'
        ) from error
    return njit(cache=True)(_map_selection_loop)


def validate_data_jit(mode: str) -> DataJitMode:
    """Reject unknown modes and explicitly unavailable optional dependencies."""
    if mode == 'off':
        return 'off'
    if mode == 'numba':
        _numba_map_kernel()
        return 'numba'
    raise ValueError(f'unsupported data JIT mode: {mode!r}')


@contextmanager
def data_jit_mode(mode: str) -> Iterator[None]:
    """Select a backend for this conversion scope, restoring it on exit."""
    token = _mode.set(validate_data_jit(mode))
    try:
        yield
    finally:
        _mode.reset(token)


def _map_selection_numpy(block_ids: IntArray, roots: IntArray, retained: BoolArray,
                         relations: IntArray, map_block: int) -> MapSelection:
    keep = block_ids != map_block
    if len(roots):
        # Map roots and their ownership subtrees form the final scene block.
        ends = np.append(roots[1:], len(keep))
        root_retained = np.logical_or.reduceat(retained, roots)
        keep[roots[0]:] = np.repeat(root_retained, ends - roots)
    selected = np.flatnonzero(keep)
    positions = np.full(len(keep), -1, dtype=np.int64)
    positions[selected] = np.arange(len(selected), dtype=np.int64)
    edges = relations[keep[relations[:, 0]] & keep[relations[:, 2]]].copy()
    edges[:, 0] = positions[edges[:, 0]]
    edges[:, 2] = positions[edges[:, 2]]
    return keep, selected, positions, edges


def _map_selection_loop(block_ids: IntArray, roots: IntArray, retained: BoolArray,
                        relations: IntArray, map_block: int) -> MapSelection:
    """Equivalent scalar loops suited to Numba's nopython compilation."""
    keep = block_ids != map_block
    for index in range(len(roots)):
        start = roots[index]
        end = roots[index + 1] if index + 1 < len(roots) else len(keep)
        retain_root = False
        for location in range(start, end):
            if retained[location]:
                retain_root = True
                break
        for location in range(start, end):
            keep[location] = retain_root
    selected = np.flatnonzero(keep)
    positions = np.full(len(keep), -1, dtype=np.int64)
    for index in range(len(selected)):
        positions[selected[index]] = index
    count = 0
    for index in range(len(relations)):
        if keep[relations[index, 0]] and keep[relations[index, 2]]:
            count += 1
    edges = np.empty((count, 3), dtype=np.int64)
    row = 0
    for index in range(len(relations)):
        source, kind, target = relations[index]
        if keep[source] and keep[target]:
            edges[row, 0] = positions[source]
            edges[row, 1] = kind
            edges[row, 2] = positions[target]
            row += 1
    return keep, selected, positions, edges


def map_selection(block_ids: IntArray, roots: IntArray, retained: BoolArray,
                  relations: IntArray, map_block: int) -> MapSelection:
    """Keep non-map objects and the complete subtree of each retained map root."""
    kernel = _numba_map_kernel() if _mode.get() == 'numba' else _map_selection_numpy
    return kernel(block_ids, roots, retained, relations, map_block)

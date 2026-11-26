"""Exact host field-row deduplication with optional Numba acceleration."""

import sys
from collections.abc import Callable
from threading import Lock
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from autospire.runtime import require_free_threaded_runtime

type HostPreparationBackend = Literal["numpy", "numba"]
type _Bits = NDArray[np.uint32]
type _Presence = NDArray[np.bool_]
type _Representatives = NDArray[np.intp]
type _Inverse = NDArray[np.int32]
type _Finder = Callable[[tuple[_Bits, ...], _Presence, int], tuple[int, _Representatives, _Inverse]]

_numba_finder: _Finder | None = None
_numba_load_seconds: float | None = None
_numba_first_call_seconds: float | None = None
_numba_startup = Lock()


def _find_first_rows(
    columns: tuple[_Bits, ...], present: _Presence, limit: int,
) -> tuple[int, _Representatives, _Inverse]:
    row_count = len(present)
    representatives = np.empty(min(row_count, limit), dtype=np.intp)
    inverse = np.empty(row_count, dtype=np.int32)
    seen = {}
    count = 0
    for row in range(row_count):
        flags = np.uint32(0)
        for column in range(8):
            if present[row, column]:
                flags = np.uint32(flags | np.uint32(1 << column))
        key = (
            columns[0][row], columns[1][row], columns[2][row], columns[3][row],
            columns[4][row], columns[5][row], columns[6][row], columns[7][row], flags,
        )
        if key in seen:
            entry = seen[key]
        else:
            if count == limit:
                return -1, representatives, inverse
            entry = count
            seen[key] = entry
            representatives[count] = row
            count += 1
        inverse[row] = entry
    return count, representatives, inverse


def require_numba() -> _Finder:
    global _numba_finder, _numba_load_seconds
    finder = _numba_finder
    if finder is not None:
        return finder
    with _numba_startup:
        if _numba_finder is None:
            require_free_threaded_runtime()
            started = perf_counter()
            try:
                import numba
            except ModuleNotFoundError as error:
                if error.name not in ("numba", "llvmlite"):
                    raise
                raise RuntimeError("Numba host preparation requires the cpu-jit extra") from error
            require_free_threaded_runtime()
            _numba_finder = numba.njit(nogil=True, cache=False)(_find_first_rows)
            _numba_load_seconds = perf_counter() - started
        return _numba_finder


def numba_metrics() -> dict[str, bool | float | None]:
    with _numba_startup:
        return {
            "loaded": _numba_load_seconds is not None,
            "load_seconds": _numba_load_seconds,
            "first_call_seconds": _numba_first_call_seconds,
            "gil_enabled": sys._is_gil_enabled(),
        }


def _numba_rows(
    find: _Finder, columns: tuple[_Bits, ...], present: _Presence, limit: int,
) -> tuple[int, _Representatives, _Inverse]:
    global _numba_first_call_seconds
    if _numba_first_call_seconds is None:
        with _numba_startup:
            if _numba_first_call_seconds is None:
                started = perf_counter()
                output = find(columns, present, limit)
                _numba_first_call_seconds = perf_counter() - started
                return output
    return find(columns, present, limit)


def first_unique_rows(
    columns: tuple[_Bits, ...], present: _Presence, limit: int, backend: HostPreparationBackend,
) -> tuple[_Representatives, _Inverse] | None:
    if backend == "numba":
        find = require_numba()
        if limit < 0:
            return None
        if (
            len(columns) != 8 or present.ndim != 2 or present.shape[1] != 8 or present.dtype != np.bool_
            or any(column.shape != (present.shape[0],) for column in columns)
        ):
            raise ValueError("Numba field-row deduplication requires eight aligned columns and presence flags")
        count, representatives, inverse = _numba_rows(find, columns, present, limit)
        require_free_threaded_runtime()
        return None if count < 0 else (representatives[:count], inverse)
    if backend != "numpy":
        raise ValueError(f"Unsupported host preparation backend {backend!r}")

    bits = np.column_stack([*columns, present])
    # Compare whole rows as fixed-width bytes, including signed zero and presence bits.
    keys = np.ascontiguousarray(bits).view(np.dtype((np.void, bits.shape[1] * bits.itemsize))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(first) > limit:
        return None
    order = np.argsort(first)
    remap = np.empty(len(order), dtype=np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    return first[order], remap[inverse]

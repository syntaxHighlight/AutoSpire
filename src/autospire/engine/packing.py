"""Synchronous native host slab packing via PyO3."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine.native import load_native_extension
from autospire.recipes import RecipeError
from kernels.torch_device import ColumnTransfer, host_slab

type Integer = NDArray[np.integer] | Sequence[int] | None
type Float = NDArray[np.float32] | None


class Slab(NamedTuple):
    transfer: ColumnTransfer


def pack(
    device: torch.device,
    integers: Sequence[Integer],
    floats: Sequence[Float] = (),
    *,
    int32s: Sequence[NDArray[np.int32] | None] = (),
) -> Slab:
    """Pack integer/int32/float columns into one pinned host slab via Rust."""
    ext = load_native_extension()
    descriptors: list[tuple[int, int, int]] = []
    sources: list[np.ndarray] = []
    size = 0
    for column in integers:
        if column is None:
            continue
        array = np.ascontiguousarray(column, dtype=None if isinstance(column, np.ndarray) else np.int64)
        if not array.dtype.isnative or array.dtype.kind not in "iu" or array.dtype == np.uint64:
            raise RecipeError("Invalid slab index dtype")
        sources.append(array)
        kind = -array.itemsize if array.dtype.kind == "i" else array.itemsize
        descriptors.append((array.__array_interface__["data"][0], array.size, kind))
        size += 8 * array.size
    for column in int32s:
        if column is not None:
            array = np.ascontiguousarray(column, dtype=np.int32)
            sources.append(array)
            descriptors.append((array.__array_interface__["data"][0], array.size, 0))
            size += array.nbytes
    for column in floats:
        if column is not None:
            array = np.ascontiguousarray(column, dtype=np.float32)
            sources.append(array)
            descriptors.append((array.__array_interface__["data"][0], array.size, 0))
            size += array.nbytes

    host = host_slab(size, device)
    raw = np.asarray(host)
    if size:
        failed = ext.spire_pack_slab(descriptors, raw[:size])
        if failed:
            raise RecipeError(f"Invalid slab column {failed - 1}")
    return Slab(ColumnTransfer(integers, floats, int32s=int32s, slab=host))

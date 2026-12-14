"""Rust writes complete device columns into one exclusively leased host slab."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine import native_batch
from autospire.recipes import RecipeError, RecipeRowGroup, RecipeRows
from autospire.representation.packing import PreparedRecipeBatch
from kernels.torch_device import ColumnTransfer, host_slab, pack_indices_to_device

type Integer = NDArray[np.integer] | Sequence[int] | None
type Float = NDArray[np.float32] | None


class Slab(NamedTuple):
    transfer: ColumnTransfer
    recipes: PreparedRecipeBatch | None


def pack(
    device: torch.device, integers: Sequence[Integer], floats: Sequence[Float] = (),
    *, rows: Sequence[RecipeRowGroup] | None = None, compact: Sequence[RecipeRows | None] | None = None,
) -> Slab | None:
    """Keep borrowed sources alive only for the synchronous writes.

    Recipe indices and offsets lead the integers. Recipe weights trail the
    floats, leaving an uninterrupted middle region for the remaining columns.
    """
    lib = native_batch._library
    if lib is None:
        return None
    descriptors = []
    sources = []
    size = 0
    for column in integers:
        if column is None:
            continue
        array = np.ascontiguousarray(column, dtype=None if isinstance(column, np.ndarray) else np.int64)
        if not array.dtype.isnative or array.dtype.kind not in "iu" or array.dtype == np.uint64:
            raise RecipeError("Invalid slab index dtype")
        sources.append(array)
        kind = -array.itemsize if array.dtype.kind == "i" else array.itemsize
        descriptors.append((array.ctypes.data, array.size, kind))
        size += 8 * array.size
    for column in floats:
        if column is not None:
            array = np.ascontiguousarray(column, dtype=np.float32)
            sources.append(array)
            descriptors.append((array.ctypes.data, array.size, 0))
            size += array.nbytes
    csr = None
    prefix = suffix = 0
    if rows is not None:
        if compact is not None:
            csr = native_batch.describe_history(compact)
        if csr is None:
            parts = tuple(part for group in rows for part in group.parts if part.row_count)
            csr = native_batch.describe_csr(parts)
        if csr is None:
            return None
        _, count, terms, weighted = csr
        counts = tuple(group.row_count for group in rows)
        if sum(counts) != count:
            raise RecipeError("Slab recipe spans disagree with group row counts")
        prefix = 8 * (terms + count + 1)
        suffix = 4 * terms if weighted else 0

    host = host_slab(prefix + size + suffix, device)
    if size:
        columns = np.asarray(descriptors, dtype=np.int64)
        failed = lib.spire_pack_slab(columns.ctypes.data, len(columns), host.data_ptr() + prefix, size)
        if failed:
            raise RecipeError(f"Invalid slab column {failed - 1}")
    batch = None
    if csr is not None and rows is not None:
        spans, _, terms, weighted = csr
        raw = np.asarray(host)
        indices = raw[:8 * terms].view(np.int64)
        offsets = raw[8 * terms:prefix].view(np.int64)
        values = raw[prefix + size:].view(np.float32) if weighted else None
        failed = lib.spire_pack_slab_csr(spans, len(spans), offsets.ctypes.data, indices.ctypes.data,
                                         values.ctypes.data if values is not None else None)
        if failed:
            raise RecipeError(f"Invalid slab recipe span in part {failed - 1}")
        for array in (indices, offsets, values):
            if array is not None:
                array.setflags(write=False)
        batch = PreparedRecipeBatch(counts, indices, offsets, values)
        integers = (indices, offsets, *integers)
        floats = (*floats, values)
    return Slab(ColumnTransfer(integers, floats, slab=host), batch)


def upload_indices(
    integers: Sequence[NDArray[np.integer] | Sequence[int]], device: torch.device,
) -> tuple[torch.Tensor, ...]:
    slab = pack(device, integers)
    if slab is None:
        return pack_indices_to_device(integers, device)
    uploaded = slab.transfer.bind(device)
    return tuple(uploaded[col] for col in integers)

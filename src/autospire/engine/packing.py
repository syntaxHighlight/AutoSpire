"""Synchronous native host batching, slab packing, and ready queue via PyO3."""

from __future__ import annotations

from collections.abc import Sequence
from operator import attrgetter
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine.native import load_native_extension
from autospire.recipes import RecipeError, RecipeRowGroup, RecipeRows
from kernels.torch_device import ColumnTransfer, host_slab

if TYPE_CHECKING:
    from autospire.representation.packing import PreparedRecipeBatch

type IndexColumn = tuple[int, ...] | NDArray[np.int64] | NDArray[np.int32]
type Segment = tuple[IndexColumn, int, int]
type SceneSpan = tuple[int, int, int, NDArray[np.int32] | Sequence[int] | None, int, int]
type Integer = NDArray[np.integer] | Sequence[int] | None
type Float = NDArray[np.float32] | None


def describe_csr(
    parts: Sequence[RecipeRows],
) -> tuple[list[tuple[int, int, int, int, int, int, int, int]], int, int, bool] | None:
    """Validate contiguous CSR wire columns and return descriptor tuples."""
    descriptors: list[tuple[int, int, int, int, int, int, int, int]] = []
    rows = terms = 0
    weighted = False
    for i, part in enumerate(parts):
        offsets, indices, weights = part.offsets, part.indices, part.coefficients
        if any(
            a is not None and (not a.flags.c_contiguous or a.ndim != 1 or not a.dtype.isnative)
            for a in (offsets, indices, weights)
        ):
            return None
        if (
            offsets.size != part.row_count + 1
            or offsets.dtype not in (np.uint16, np.uint32)
            or indices.dtype not in (np.uint16, np.uint32)
            or (weights is not None and weights.dtype != np.float32)
        ):
            raise RecipeError(f"Invalid native recipe column in part {i}")
        w_ptr = weights.__array_interface__["data"][0] if weights is not None else 0
        w_size = weights.size if weights is not None else 0
        descriptors.append((
            offsets.__array_interface__["data"][0],
            offsets.itemsize,
            part.row_count,
            indices.__array_interface__["data"][0],
            indices.itemsize,
            indices.size,
            w_ptr,
            w_size,
        ))
        rows += part.row_count
        terms += indices.size
        weighted |= w_size > 0
    return descriptors, rows, terms, weighted


def pack_csr(
    parts: Sequence[RecipeRows],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.float32] | None] | None:
    """Pack contiguous CSR wire columns via Rust. Strided selections return None."""
    plan = describe_csr(parts)
    if plan is None:
        return None
    descriptors, rows, terms, weighted = plan
    ids = np.empty(terms, dtype=np.uint32)
    starts = np.empty(rows + 1, dtype=np.uint32)
    values = np.empty(terms, dtype=np.float32) if weighted else None
    failed = load_native_extension().spire_pack_csr(descriptors, starts, ids, values)
    if failed:
        raise RecipeError(f"Invalid native recipe span in part {failed - 1}")
    for column in (starts, ids, values):
        if column is not None:
            column.setflags(write=False)
    return ids, starts, values


def relocate(parts: Sequence[Segment], *, readonly: bool = True) -> NDArray[np.int64]:
    """Concatenate local indices into [start, stop) spans, retaining literals with stop=-1."""
    if not parts:
        return np.frombuffer(b"", dtype=np.int64)
    spans = [(np.ascontiguousarray(data, dtype=np.int64), start, stop) for data, start, stop in parts]
    output = np.empty(sum(arr.size for arr, _, _ in spans), dtype=np.int64)
    failed = load_native_extension().spire_relocate(spans, output)
    if failed:
        raise RecipeError(f"Row reference outside local span {failed - 1}")
    output.setflags(write=not readonly)
    return output


class ReadyQueue:
    """FIFO owned by the dispatch event loop, backed by PyO3 PyReadyQueue."""

    __slots__ = ("_raw",)

    def __init__(self) -> None:
        self._raw = load_native_extension().PyReadyQueue()

    def push(self, key: int, work: int, queued: float) -> None:
        self._raw.push(key, work, queued)

    def take(self, width: int, budget: int, cutoff: float) -> list[int]:
        return self._raw.take(width, budget, cutoff)


def ready_queue() -> ReadyQueue:
    return ReadyQueue()


class HistoryStep(NamedTuple):
    operands: int
    old: int
    new: int
    removed: int


class HistoryColumns[T](NamedTuple):
    source_rows: T
    source_slots: T
    after_rows: T
    after_slots: T
    removed_slots: T
    position_slots: T


def history_indices(steps: Sequence[Any]) -> tuple[NDArray[np.int64], HistoryColumns[int]]:
    """Produce a single transfer in device index dtype, retaining zero-length columns."""
    old = sum(s.old for s in steps)
    new = sum(s.new for s in steps)
    removed = sum(s.removed for s in steps)
    sizes = HistoryColumns(old + removed, old + removed, new, new, removed, old + new)
    buffer = np.empty(sum(sizes), dtype=np.int64)
    if not load_native_extension().spire_history_indices(list(steps), buffer):
        raise RecipeError("Invalid settled history column sizes")
    return buffer, sizes


def scene_gather(spans: Sequence[SceneSpan], slots: int, length: int) -> NDArray[np.int32]:
    """Gather summary, causal slots, visible entities, and cold-pile slots in expert order."""
    ext = load_native_extension()
    span_args = []
    for readout, start, stop, rows, cold_start, cold_count in spans:
        if rows is None:
            arr = None
        else:
            arr = (
                rows
                if isinstance(rows, np.ndarray) and rows.dtype == np.int32 and rows.flags.c_contiguous
                else np.ascontiguousarray(rows, dtype=np.int32)
            )
        span_args.append((readout, start, stop, arr, cold_start, cold_count))
    try:
        return ext.scene_gather(span_args, slots, length)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc


class Slab(NamedTuple):
    transfer: ColumnTransfer
    recipes: PreparedRecipeBatch | None


def pack(
    device: torch.device,
    integers: Sequence[Integer],
    floats: Sequence[Float] = (),
    *,
    rows: Sequence[RecipeRowGroup] | None = None,
    compact: Sequence[RecipeRows | None] | None = None,
) -> Slab | None:
    """Pack integer/float columns and optional CSR recipes into one host slab via Rust."""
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
    for column in floats:
        if column is not None:
            array = np.ascontiguousarray(column, dtype=np.float32)
            sources.append(array)
            descriptors.append((array.__array_interface__["data"][0], array.size, 0))
            size += array.nbytes

    csr = None
    history_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
    prefix = suffix = 0
    if rows is not None:
        if compact is not None:
            parts_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            h_count = h_terms = 0
            ok = True
            for part in compact:
                if part is None or part.coefficients is None:
                    ok = False
                    break
                o, i, v = part.offsets, part.indices, part.coefficients
                if (
                    o.dtype != np.uint32
                    or i.dtype != np.uint32
                    or v.dtype != np.float32
                    or o.ndim != 1
                    or i.ndim != 1
                    or v.ndim != 1
                    or not o.flags.c_contiguous
                    or not i.flags.c_contiguous
                    or not v.flags.c_contiguous
                    or o.size < 1
                    or int(o[0]) != 0
                    or int(o[-1]) != i.size
                    or v.size != i.size
                ):
                    ok = False
                    break
                parts_list.append((o, i, v))
                h_count += part.row_count
                h_terms += i.size
            if ok:
                history_parts = parts_list
                count, terms, weighted = h_count, h_terms, bool(h_terms)
        if history_parts is None:
            parts = tuple(part for group in rows for part in group.parts if part.row_count)
            csr = describe_csr(parts)
            if csr is None:
                return None
            _, count, terms, weighted = csr
        counts = tuple(map(attrgetter("row_count"), rows))
        if sum(counts) != count:
            raise RecipeError("Slab recipe spans disagree with group row counts")
        prefix = 8 * (terms + count + 1)
        suffix = 4 * terms if weighted else 0

    host = host_slab(prefix + size + suffix, device)
    raw = np.asarray(host)
    if size:
        failed = ext.spire_pack_slab(descriptors, raw[prefix:prefix + size])
        if failed:
            raise RecipeError(f"Invalid slab column {failed - 1}")
    batch = None
    if (history_parts is not None or csr is not None) and rows is not None:
        indices = raw[:8 * terms].view(np.int64)
        offsets = raw[8 * terms:prefix].view(np.int64)
        values = raw[prefix + size:].view(np.float32) if weighted else None
        if history_parts is not None:
            vals_arg = values if values is not None else np.empty(0, dtype=np.float32)
            if not ext.pack_history_slab_csr_into(history_parts, offsets, indices, vals_arg):
                raise RecipeError("Invalid history slab recipe span")
        else:
            assert csr is not None
            spans, _, terms, weighted = csr
            failed = ext.spire_pack_slab_csr(spans, offsets, indices, values)
            if failed:
                raise RecipeError(f"Invalid slab recipe span in part {failed - 1}")
        for array in (indices, offsets, values):
            if array is not None:
                array.setflags(write=False)
        from autospire.representation.packing import PreparedRecipeBatch

        batch = PreparedRecipeBatch(counts, indices, offsets, values)
        integers = (indices, offsets, *integers)
        floats = (*floats, values)
    return Slab(ColumnTransfer(integers, floats, slab=host), batch)


def upload_indices(
    integers: Sequence[NDArray[np.integer] | Sequence[int]], device: torch.device,
) -> tuple[torch.Tensor, ...]:
    slab = pack(device, integers)
    assert slab is not None
    uploaded = slab.transfer.bind(device)
    return tuple(uploaded[col] for col in integers)

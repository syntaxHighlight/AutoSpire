"""Synchronous native host batching. Each result owns its storage independently of the engine."""

import ctypes as ct
from collections.abc import Sequence
from operator import attrgetter
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native_ext import load_native_extension
from autospire.recipes import RecipeError, RecipeRows

_library: ct.CDLL | None = None


class _Part(ct.Structure):
    _fields_ = [
        ("offsets", ct.c_void_p), ("offset_width", ct.c_size_t), ("rows", ct.c_size_t),
        ("indices", ct.c_void_p), ("index_width", ct.c_size_t), ("terms", ct.c_size_t),
        ("weights", ct.c_void_p), ("positions", ct.c_void_p), ("weight_count", ct.c_size_t),
    ]


class _Span(ct.Structure):
    _fields_ = [
        ("source", ct.c_void_p), ("count", ct.c_size_t), ("start", ct.c_int64), ("stop", ct.c_int64),
    ]


class _Scene(ct.Structure):
    _fields_ = [
        ("readout", ct.c_size_t), ("start", ct.c_size_t), ("stop", ct.c_size_t),
        ("rows", ct.c_void_p), ("count", ct.c_size_t),
    ]


class _Prefix(ct.Structure):
    _fields_ = [
        ("rows", ct.c_void_p), ("count", ct.c_size_t), ("picks", ct.c_size_t), ("legal", ct.c_size_t),
    ]


def install(lib: ct.CDLL) -> None:
    global _library
    lib.spire_pack_csr.argtypes = [ct.POINTER(_Part), ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    lib.spire_pack_csr.restype = ct.c_size_t
    lib.spire_pack_slab_csr.argtypes = lib.spire_pack_csr.argtypes
    lib.spire_pack_slab_csr.restype = ct.c_size_t
    lib.spire_pack_slab.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.spire_pack_slab.restype = ct.c_size_t
    lib.spire_relocate.argtypes = [ct.POINTER(_Span), ct.c_size_t, ct.c_void_p]
    lib.spire_relocate.restype = ct.c_size_t
    lib.spire_history_indices.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.spire_history_indices.restype = ct.c_bool
    lib.spire_scene_gather.argtypes = [ct.POINTER(_Scene), ct.c_size_t, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    lib.spire_scene_gather.restype = ct.c_size_t
    lib.spire_prefix_indices.argtypes = [
        ct.POINTER(_Prefix), ct.c_size_t, ct.c_void_p, ct.c_int64, ct.c_void_p, ct.c_size_t,
    ]
    lib.spire_prefix_indices.restype = ct.c_size_t
    lib.training_ready_new.argtypes = []
    lib.training_ready_new.restype = ct.c_void_p
    lib.training_ready_drop.argtypes = [ct.c_void_p]
    lib.training_ready_drop.restype = None
    args = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_double]
    lib.training_ready_push.argtypes = args
    lib.training_ready_push.restype = None
    lib.training_ready_take.argtypes = [*args, ct.POINTER(ct.c_size_t)]
    lib.training_ready_take.restype = ct.c_size_t
    _library = lib


def _dense_csr(
    parts: Sequence[RecipeRows],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.float32]] | None:
    """Combine dense native frame slices without allocating a ctypes descriptor per slice."""
    weights: list[NDArray[np.float32]] = []
    for part in parts:
        values = part.coefficients
        if (values is None or part.coefficient_positions is not None
                or part.offsets.dtype != np.uint32 or part.indices.dtype != np.uint32 or values.dtype != np.float32
                or part.offsets.ndim != 1 or part.indices.ndim != 1 or values.ndim != 1
                or part.offsets.size != part.row_count + 1 or part.row_count < 1
                or values.size != part.indices.size):
            return None
        weights.append(values)
    # A borrowed range can begin at any wire offset. Drop the discontinuities
    # between ranges before accumulating the row lengths in the new buffer.
    raw = np.concatenate([p.offsets for p in parts], dtype=np.int64)
    ends = np.cumsum([p.row_count + 1 for p in parts], dtype=np.intp) - 1
    spans = raw[ends] - raw[np.concatenate(([0], ends[:-1] + 1))]
    if not np.array_equal(spans, [p.indices.size for p in parts]) or spans.sum() > 0xFFFFFFFF:
        raise RecipeError("Invalid native recipe span")
    lengths = np.delete(np.diff(raw), ends[:-1])
    if np.any(lengths < 0):
        raise RecipeError("Invalid native recipe offsets")
    starts = np.empty(lengths.size + 1, dtype=np.uint32)
    starts[0] = 0
    np.cumsum(lengths, out=starts[1:])
    ids = np.concatenate([p.indices for p in parts])
    coefficients = np.concatenate(weights)
    for column in (starts, ids, coefficients):
        column.setflags(write=False)
    return ids, starts, coefficients


def pack_csr(
    parts: Sequence[RecipeRows],
) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.float32] | None] | None:
    """Borrow contiguous wire columns. Strided selections stay on the NumPy path."""
    lib = _library
    if lib is None:
        return None
    if len(parts) >= 32 and (dense := _dense_csr(parts)) is not None:
        return dense
    plan = describe_csr(parts)
    if plan is None:
        return None
    descriptors, rows, terms, weighted = plan
    ids = np.empty(terms, dtype=np.uint32)
    starts = np.empty(rows + 1, dtype=np.uint32)
    values = np.empty(terms, dtype=np.float32) if weighted else None
    failed = lib.spire_pack_csr(descriptors, len(parts), starts.ctypes.data, ids.ctypes.data,
                                values.ctypes.data if values is not None else None)
    if failed:
        raise RecipeError(f"Invalid native recipe span in part {failed - 1}")
    for column in (starts, ids, values):
        if column is not None:
            column.setflags(write=False)
    return ids, starts, values


def describe_history(
    compact: Sequence[RecipeRows | None],
) -> tuple[ct.Array[_Part], int, int, bool] | None:
    """Borrow each complete native history allocation once, including empty steps.

    compact_history publishes [u32 offsets, u32 indices, f32 weights]. The
    original ctypes allocation owns all three columns. Restored or synthetic
    steps without this backing use ordinary column descriptors instead.
    """
    if None in compact:
        return None
    raw = list(map(attrgetter("offsets.base"), compact))
    if not all(isinstance(view, memoryview) and isinstance(view.obj, ct.Array) for view in raw):
        return None
    buffers = list(map(attrgetter("obj"), raw))
    count = len(compact)
    spans = np.empty((count, 9), dtype=np.uintp)
    base, width, rows, ids, index_width, terms, weights, positions, weighted = spans.T
    rows[:] = list(map(attrgetter("row_count"), compact))
    terms[:] = list(map(attrgetter("indices.size"), compact))
    if np.any(rows > 0xFFFFFFFF) or not np.array_equal(list(map(ct.sizeof, buffers)), 4 * (rows + 1 + 2 * terms)):
        return None
    base[:] = list(map(ct.addressof, buffers))
    width.fill(4)
    index_width.fill(4)
    ids[:] = base + 4 * (rows + 1)
    weights[:] = ids + 4 * terms
    positions.fill(0)
    weighted[:] = terms
    length = int(terms.sum())
    return (_Part * count).from_buffer(spans), int(rows.sum()), length, bool(length)


def describe_csr(parts: Sequence[RecipeRows]) -> tuple[ct.Array[_Part], int, int, bool] | None:
    """Borrow pointers only while the caller holds the input rows."""
    descriptors = (_Part * len(parts))()
    rows = terms = 0
    weighted = False
    for i, part in enumerate(parts):
        offsets, indices = part.offsets, part.indices
        weights, positions = part.coefficients, part.coefficient_positions
        if any(a is not None and (not a.flags.c_contiguous or a.ndim != 1 or not a.dtype.isnative)
               for a in (offsets, indices, weights, positions)):
            return None
        if (offsets.size != part.row_count + 1 or offsets.dtype not in (np.uint16, np.uint32)
                or indices.dtype not in (np.uint16, np.uint32)
                or (weights is not None and weights.dtype != np.float32)
                or (positions is not None and (positions.dtype != np.uint32 or weights is None
                                               or positions.size != weights.size))):
            raise RecipeError(f"Invalid native recipe column in part {i}")
        descriptors[i] = _Part(
            offsets.ctypes.data, offsets.itemsize, part.row_count, indices.ctypes.data, indices.itemsize, indices.size,
            weights.ctypes.data if weights is not None else None,
            positions.ctypes.data if positions is not None else None, weights.size if weights is not None else 0,
        )
        rows += part.row_count
        terms += indices.size
        weighted |= weights is not None and weights.size > 0
    return descriptors, rows, terms, weighted


type IndexColumn = tuple[int, ...] | NDArray[np.int64]
type Segment = tuple[IndexColumn, int, int]


def relocate(parts: Sequence[Segment], *, readonly: bool = True) -> NDArray[np.int64]:
    """Concatenate local indices into [start, stop) spans, retaining literals with stop=-1."""
    lib = _library
    if not parts:
        return np.frombuffer(b"", dtype=np.int64)
    if lib is not None and len(parts) >= 32:
        # In large scenes building thousands of pointer wrappers costs more
        # than the relocation itself. Expand the bounds once, in transfer order.
        columns, starts, stops = zip(*parts, strict=True)
        counts = np.fromiter(map(len, columns), dtype=np.intp, count=len(parts))
        output = np.concatenate(columns, dtype=np.int64, casting="unsafe")
        lower = np.repeat(starts, counts)
        upper = np.repeat(stops, counts)
        lookup = upper != -1
        np.add(output, lower, out=output, where=lookup)
        bad = lookup & ((lower < 0) | (output < lower) | (output >= upper))
        if bad.any():
            index = np.searchsorted(np.cumsum(counts), bad.argmax(), side="right")
            raise RecipeError(f"Row reference outside local span {index}")
        output.setflags(write=not readonly)
        return output
    if lib is None:
        output = np.concatenate([np.asarray(data, dtype=np.int64) + start if start else np.asarray(data, dtype=np.int64)
                                 for data, start, _ in parts])
        output.setflags(write=not readonly)
        return output
    # Keep tuple conversions alive until the GIL-releasing call completes.
    arrays = [np.ascontiguousarray(data, dtype=np.int64) for data, _, _ in parts]
    spans = (_Span * len(parts))()
    for i, (array, (_, start, stop)) in enumerate(zip(arrays, parts, strict=True)):
        spans[i] = _Span(array.ctypes.data, array.size, start, stop)
    output = np.empty(sum(a.size for a in arrays), dtype=np.int64)
    failed = lib.spire_relocate(spans, len(parts), output.ctypes.data)
    if failed:
        raise RecipeError(f"Row reference outside local span {failed - 1}")
    output.setflags(write=not readonly)
    return output


class ReadyQueue:
    """FIFO owned by the dispatch event loop. Python keeps requests alive until their IDs return."""

    def __init__(self, lib: ct.CDLL) -> None:
        from weakref import finalize

        self._lib = lib
        self._ptr = lib.training_ready_new()
        finalize(self, lib.training_ready_drop, self._ptr)

    def push(self, key: int, work: int, queued: float) -> None:
        self._lib.training_ready_push(self._ptr, key, work, queued)

    def take(self, width: int, budget: int, cutoff: float) -> list[int]:
        ids = (ct.c_size_t * width)()
        count = self._lib.training_ready_take(self._ptr, width, budget, cutoff, ids)
        return ids[:count]


def ready_queue() -> ReadyQueue | None:
    return ReadyQueue(_library) if _library is not None else None


class HistoryStep(NamedTuple):
    operands: int
    picks: int
    ordered: bool
    control: int
    old: int
    new: int
    removed: int


class HistoryColumns[T](NamedTuple):
    picked_rows: T
    pick_owners: T
    ordered_positions: T
    choice_owners: T
    controls: T
    source_rows: T
    source_slots: T
    after_rows: T
    after_slots: T
    removed_slots: T
    position_slots: T


def history_indices(descriptors: NDArray[np.int64]) -> tuple[NDArray[np.int64], HistoryColumns[int], int]:
    """Produce a single transfer in device index dtype, retaining zero-length columns."""
    _, picks, _, _, old, new, removed = descriptors.sum(axis=0).tolist()
    longest = int(descriptors[:, 1].max(where=descriptors[:, 2] != 0, initial=0))
    choices = int(np.count_nonzero(descriptors[:, 3] >= 0))
    sizes = HistoryColumns(picks, picks, picks if longest else 0, choices, choices,
                           old + removed, old + removed, new, new, removed, old + new)
    lib = _library
    if lib is not None:
        descriptors = np.require(descriptors, dtype=np.int64, requirements=["C", "A"])
        buffer = np.empty(sum(sizes), dtype=np.int64)
        if not lib.spire_history_indices(descriptors.ctypes.data, len(descriptors), buffer.ctypes.data, buffer.size):
            raise RecipeError("Invalid settled history column sizes")
        return buffer, sizes, longest

    # Standalone model use without an installed engine.
    cols: HistoryColumns[list[int]] = HistoryColumns(*([] for _ in sizes))
    row = slot = 0
    for owner, step in enumerate(map(HistoryStep._make, descriptors.tolist())):
        if step.control >= 0:
            cols.choice_owners.append(owner)
            cols.controls.append(step.control)
        first = row + step.operands
        source = first + step.picks
        middle = source + step.old + step.removed
        row = middle + step.new
        old_end = slot + step.old
        new_end = old_end + step.new
        stop = new_end + step.removed
        cols.picked_rows.extend(range(first, source))
        cols.pick_owners.extend([owner] * step.picks)
        if longest:
            cols.ordered_positions.extend(range(1, step.picks + 1) if step.ordered else [0] * step.picks)
        cols.source_rows.extend(range(source, middle))
        cols.after_rows.extend(range(middle, row))
        cols.source_slots.extend(range(slot, old_end))
        cols.source_slots.extend(range(new_end, stop))
        cols.after_slots.extend(range(old_end, new_end))
        cols.removed_slots.extend(range(new_end, stop))
        cols.position_slots.extend(range(slot, new_end))
        slot = stop
    return np.fromiter((index for col in cols for index in col), dtype=np.int64, count=sum(sizes)), sizes, longest


type SceneSpan = tuple[int, int, int, Sequence[int] | None]


def scene_gather(spans: Sequence[SceneSpan], slots: int, length: int) -> NDArray[np.int32]:
    """Gather summary, causal slots and visible entities in expert order."""
    try:
        ext = load_native_extension()
    except FileNotFoundError:
        ext = None
    if ext is not None:
        span_args = []
        for readout, start, stop, rows in spans:
            if rows is None:
                arr = None
            else:
                raw = getattr(rows, "array", rows)
                arr = (
                    raw if isinstance(raw, np.ndarray) and raw.dtype == np.int32 and raw.flags.c_contiguous
                    else np.ascontiguousarray(raw, dtype=np.int32)
                )
            span_args.append((readout, start, stop, arr))
        try:
            return ext.scene_gather(span_args, slots, length)
        except ValueError as exc:
            raise RecipeError(str(exc)) from exc
    output = np.empty(length, dtype=np.int32)
    lib = _library
    if lib is None:
        cursor = 0
        for readout, start, stop, rows in spans:
            output[cursor] = 0
            output[cursor + 1:cursor + 1 + slots] = np.arange(readout, readout + slots)
            cursor += 1 + slots
            indices = np.arange(start, stop) if rows is None else np.asarray(rows, dtype=np.int32) + start
            output[cursor:cursor + indices.size] = indices
            cursor += indices.size
        return output
    arrays = [
        None if rows is None
        else np.asarray(getattr(rows, "array", rows), dtype=np.int32)
        for _, _, _, rows in spans
    ]
    descriptors = (_Scene * len(spans))()
    for i, ((readout, start, stop, _), array) in enumerate(zip(spans, arrays, strict=True)):
        descriptors[i] = _Scene(readout, start, stop, None if array is None else array.ctypes.data,
                                stop - start if array is None else array.size)
    failed = lib.spire_scene_gather(descriptors, len(spans), slots, output.ctypes.data, output.size)
    if failed:
        raise RecipeError(f"Scene row outside local span {failed - 1}")
    return output


type PrefixSpan = tuple[NDArray[np.int64], tuple[int, ...], tuple[int, ...]]


def prefix_indices(
    spans: Sequence[PrefixSpan], add_control: int,
) -> tuple[NDArray[np.int64], tuple[int, ...], list[int]]:
    """Map picks and published domains to local context rows in one transfer layout."""
    starts = [0]
    adds = []
    tokens = []
    picks = 0
    for _, selected, legal in spans:
        starts.append(starts[-1] + len(legal))
        picks += len(selected)
        adds.append(sum(token >= 0 for token in legal))
        tokens.extend(selected)
        tokens.extend(legal)
    size = starts[-1]
    total_adds = sum(adds)
    buffer = np.empty(2 * size + picks + 2 * total_adds, dtype=np.int64)
    lib = _library
    if lib is None:
        controls, owners, picked, positions, rows = np.split(
            buffer, (size, 2 * size, 2 * size + picks, 2 * size + picks + total_adds),
        )
        add = pick = 0
        for owner, (local, selected, legal) in enumerate(spans):
            for token in selected:
                picked[pick] = local[token]
                pick += 1
            for index, token in enumerate(legal, starts[owner]):
                owners[index] = owner
                controls[index] = -token if token < 0 else add_control
                if token >= 0:
                    positions[add] = index
                    rows[add] = local[token]
                    add += 1
    else:
        arrays = [np.require(rows, dtype=np.int64, requirements=["C", "A"]) for rows, _, _ in spans]
        descriptors = (_Prefix * len(spans))()
        for i, (array, (_, selected, legal)) in enumerate(zip(arrays, spans, strict=True)):
            descriptors[i] = _Prefix(array.ctypes.data, array.size, len(selected), len(legal))
        domain = np.asarray(tokens, dtype=np.int64)
        failed = lib.spire_prefix_indices(descriptors, len(spans), domain.ctypes.data, add_control,
                                          buffer.ctypes.data, buffer.size)
        if failed:
            raise RecipeError(f"Choice token outside local span {failed - 1}")
    return buffer, tuple(starts), adds

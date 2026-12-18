"""Read immutable scene plans and precompiled edge columns from Rust."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, overload

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native_routes import route_columns, selected_row_columns
from autospire.engine.training_vocabulary import SECTIONS
from autospire.recipes import RecipeError, RecipeRelation, RecipeRows
from autospire.representation.scene_layout import (
    LEAF_FOLD_KINDS,
    OWNER_BIND_KINDS,
    SceneEncoding,
    SceneLayout,
    _CompiledSceneEdges,
)
from autospire.representation.symbols import OPERATIONS, RELATIONS, ROLES, validate_symbols

if TYPE_CHECKING:
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.representation.recipe_steps import ActionRoutes

_RELATION_IDS = validate_symbols(RELATIONS)
_EMPTY_COLUMNS = {w: np.frombuffer(b"", dtype=np.int32).reshape(w, 0) for w in (2, 4, 5)}
SYMBOLS = (ct.c_int32 * 28)(
    SECTIONS.index("combat"), SECTIONS.index("deck"), SECTIONS.index("map_nodes"), ROLES.index("target_preview"),
    *(RELATIONS.index(k) for k in ("map_origin", "map_child", "preview_target", "target_damage", "target_highlight")),
    *(RELATIONS.index(k) for k in sorted(OWNER_BIND_KINDS)), *(RELATIONS.index(k) for k in LEAF_FOLD_KINDS),
    OPERATIONS.index("travel"), ROLES.index("row"), ROLES.index("col"),
)


class _View(ct.Structure):
    _fields_ = [
        ("layout", ct.c_void_p), ("data", ct.c_void_p), ("length", ct.c_size_t),
        ("modulation", ct.c_void_p), ("count", ct.c_size_t),
    ]


def install(lib: ct.CDLL) -> None:
    lib.training_scene.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(_View)]
    lib.training_scene.restype = ct.c_bool
    lib.training_scene_encode.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(_View)]
    lib.training_scene_encode.restype = ct.c_bool


class _Edges(Sequence[RecipeRelation]):
    """Expose the diagnostic records lazily. Training reads only the columns."""

    __slots__ = ("columns",)

    def __init__(self, columns: NDArray[np.int32]) -> None:
        self.columns = columns

    def __len__(self) -> int:
        return self.columns.shape[1]

    @overload
    def __getitem__(self, index: int) -> RecipeRelation: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[RecipeRelation, ...]: ...
    def __getitem__(self, index: int | slice) -> RecipeRelation | tuple[RecipeRelation, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        a, b, kind, pos = self.columns[:4, index].tolist()
        return RecipeRelation(a, b, RELATIONS[kind], None if pos < 0 else pos)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


class _Pairs(Sequence[tuple[int, int]]):
    """Expose diagnostic index pairs lazily. Training reads only the compiled columns."""

    __slots__ = ("columns",)

    def __init__(self, columns: NDArray[np.int32]) -> None:
        self.columns = columns

    def __len__(self) -> int:
        return self.columns.shape[1]

    @overload
    def __getitem__(self, index: int) -> tuple[int, int]: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[int, int], ...]: ...
    def __getitem__(self, index: int | slice) -> tuple[int, int] | tuple[tuple[int, int], ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        return int(self.columns[0, index]), int(self.columns[1, index])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


class _IntSeq(Sequence[int]):
    """Zero-copy lazy Sequence[int] over a 1D NumPy integer array (avoids hot-path .tolist())."""

    __slots__ = ("array",)

    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __len__(self) -> int:
        return int(self.array.size)

    @overload
    def __getitem__(self, index: int) -> int: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[int, ...]: ...
    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            return tuple(self.array[index].tolist())
        return int(self.array[index])

    def __iter__(self) -> Iterator[int]:
        return iter(self.array.tolist())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _IntSeq):
            return bool(np.array_equal(self.array, other.array))
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes)):
            return tuple(self.array.tolist()) == tuple(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(tuple(self.array.tolist()))


class _IntSet(AbstractSet[int]):
    """Zero-copy lazy Set[int] over a 1D NumPy integer array (avoids hot-path frozenset)."""

    __slots__ = ("array", "_cache")

    def __init__(self, array: np.ndarray) -> None:
        self.array = array
        self._cache: frozenset[int] | None = None

    def _frozen(self) -> frozenset[int]:
        if self._cache is None:
            self._cache = frozenset(self.array.tolist())
        return self._cache

    def __len__(self) -> int:
        return int(self.array.size)

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, int):
            return False
        return bool(np.any(self.array == item)) if self.array.size <= 32 else (item in self._frozen())

    def __iter__(self) -> Iterator[int]:
        return iter(self._frozen())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _IntSet):
            return self._frozen() == other._frozen()
        if isinstance(other, AbstractSet):
            return self._frozen() == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._frozen())


class _Reader:
    def __init__(self, storage: BorrowedFrame, view: _View) -> None:
        self.data = storage.array(view.data, 4 * view.length, np.int32)
        self.words = memoryview(self.data)
        self.pos = storage.array(view.modulation, 4 * view.count, np.float32)
        self.offset = 0
        self.start = 0

    def scalar(self) -> int:
        self.offset += 1
        return self.words[self.offset - 1]

    def rows(self) -> _IntSeq | None:
        length = self.scalar()
        if length < 0:
            return None
        self.offset += length
        return _IntSeq(self.data[self.offset-length:self.offset])

    def rows_with_array(self) -> tuple[_IntSeq | None, NDArray[np.int32] | None]:
        rows = self.rows()
        return rows, None if rows is None else rows.array

    def columns(self, width: int) -> np.ndarray:
        length = self.scalar()
        if not length:
            return _EMPTY_COLUMNS[width]
        offset = self.offset
        self.offset += width * length
        return self.data[offset:self.offset].reshape(width, length)

    def modulation(self, count: int) -> NDArray[np.float32]:
        self.start += count
        return self.pos[self.start-count:self.start]

    def graph(self, compile_edges: bool) -> None:
        start = self.offset
        levels = tuple(self.columns(5 if compile_edges else 4) for _ in range(self.scalar()))
        self.folds = tuple(_Edges(level) for level in levels)
        relations = self.columns(4)
        self.relations: Sequence[RecipeRelation] = _Edges(relations) if relations.size else ()
        max_tag = self.scalar()
        self.hops = self.scalar()
        tags, edges = self.columns(2), self.columns(2)
        self.tags: Sequence[tuple[int, int]] = _Pairs(tags) if tags.size else ()
        self.map_edges: Sequence[tuple[int, int]] = _Pairs(edges) if edges.size else ()
        if compile_edges:
            self.graph_data = self.data[start:self.offset]
            self.compiled = _CompiledSceneEdges(
                _RELATION_IDS,
                tuple((m[0], m[1], m[4], self.modulation(m.shape[1])) for m in levels),
                tags[0] if tags.size else None, tags[1] if tags.size else None, max_tag,
                edges[0] if edges.size else None, edges[1] if edges.size else None, self.hops,
                relations[0] if relations.size else None, relations[1] if relations.size else None,
                relations[2] if relations.size else None, self.modulation(relations.shape[1]) if relations.size else None,
            )

    def check_end(self) -> None:
        assert self.offset == self.data.size and self.start == self.pos.size


class NativeScene:
    __slots__ = ("actions", "actor", "count", "frame", "ptr", "rows")

    def __init__(
        self, frame: BorrowedFrame, view: _View, count: int,
        actor: SceneEncoding, actions: ActionRoutes | None, rows: RecipeRows | None,
    ) -> None:
        self.frame = frame
        self.ptr = view.layout
        self.count = count
        self.actor = actor
        self.actions = actions
        self.rows = rows

    def encode(self, rows: tuple[int, ...] | None) -> SceneEncoding:
        view = _View()
        lib = self.frame._lib
        targets = None if rows is None else (ct.c_int64 * len(rows))(*rows)
        if not lib.training_scene_encode(self.frame.view.owner, self.ptr, targets, len(rows or ()), view):
            raise RecipeError(lib.training_error().decode())
        return scene_encoding_from_raw(self.frame, view, self.count)


def scene_encoding_from_raw(
    frame: BorrowedFrame, view: _View, total_rows: int,
) -> SceneEncoding:
    reader = _Reader(frame, view)
    inputs, input_arr = reader.rows_with_array()
    outputs = reader.rows()
    reader.graph(True)
    reader.check_end()
    count = total_rows if inputs is None else len(inputs)
    return SceneEncoding(
        count, inputs, outputs, reader.folds, reader.relations,
        reader.tags, reader.map_edges, reader.hops, reader.compiled, input_arr,
        (count, reader.graph_data, reader.pos),
    )


def scene_layout_from_raw(
    frame: BorrowedFrame, view: _View, depth: int,
) -> SceneLayout:
    reader = _Reader(frame, view)
    retained, positions, actions = reader.rows(), reader.rows(), reader.rows()
    assert positions is not None and actions is not None
    reader.graph(False)
    layout_folds, layout_relations = reader.folds, reader.relations
    layout_tags, layout_map_edges, layout_hops = reader.tags, reader.map_edges, reader.hops
    # Fused compiled actor encoding immediately follows layout.graph in the same Storage.
    actor_inputs, actor_input_arr = reader.rows_with_array()
    actor_outputs = reader.rows()
    reader.graph(True)
    count = len(positions)
    actor_count = count if actor_inputs is None else len(actor_inputs)
    actor_encoding = SceneEncoding(
        actor_count, actor_inputs, actor_outputs,
        reader.folds, reader.relations, reader.tags, reader.map_edges, reader.hops,
        reader.compiled, actor_input_arr, (actor_count, reader.graph_data, reader.pos),
    )
    # Routes and optional CSR are already part of this frame's layout.
    # Borrow their columns directly, including for the next root after settlement.
    size = reader.scalar()
    routes = rows = None
    if size:
        start = reader.offset
        reader.offset += size
        routes = route_columns(reader.data[start:reader.offset])
        if actor_inputs is not None:
            csr = reader.data[reader.offset:].view(np.uint32)
            rows = selected_row_columns(csr, actor_count)
            reader.offset += csr.size
    reader.check_end()
    return SceneLayout(
        count, retained, positions, layout_folds, layout_relations, layout_tags, layout_map_edges,
        layout_hops, _IntSet(actions.array), depth, NativeScene(frame, view, count, actor_encoding, routes, rows),
    )


def native_layout(frame: BorrowedFrame, depth: int) -> SceneLayout:
    view = _View()
    lib = frame._lib
    if not lib.training_scene(frame.view.owner, SYMBOLS, depth, view):
        raise RecipeError(lib.training_error().decode())
    return scene_layout_from_raw(frame, view, depth)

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

    __slots__ = ("_count", "data", "start")

    def __init__(self, data: NDArray[np.int32], start: int, count: int) -> None:
        self.data, self.start, self._count = data, start, count

    def __len__(self) -> int:
        return self._count

    @overload
    def __getitem__(self, index: int) -> RecipeRelation: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[RecipeRelation, ...]: ...
    def __getitem__(self, index: int | slice) -> RecipeRelation | tuple[RecipeRelation, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        columns = self.data[self.start:self.start + 4 * self._count].reshape(4, self._count)
        a, b, kind, pos = columns[:, index].tolist()
        return RecipeRelation(a, b, RELATIONS[kind], None if pos < 0 else pos)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


class NativePairs(Sequence[tuple[int, int]]):
    """Expose diagnostic index pairs lazily. Training reads only the compiled columns."""

    __slots__ = ("first", "second")

    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        self.first, self.second = first, second

    def __len__(self) -> int:
        return self.first.size

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return zip(self.first.tolist(), self.second.tolist(), strict=True)

    @overload
    def __getitem__(self, index: int) -> tuple[int, int]: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[int, int], ...]: ...
    def __getitem__(self, index: int | slice) -> tuple[int, int] | tuple[tuple[int, int], ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        return int(self.first[index]), int(self.second[index])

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
    __slots__ = ("data", "offset", "pos", "words")

    def __init__(self, storage: BorrowedFrame, view: _View) -> None:
        self.data = storage.array(view.data, 4 * view.length, np.int32)
        self.words = memoryview(self.data)
        self.pos = storage.array(view.modulation, 4 * view.count, np.float32)
        self.offset = 0

    def scalar(self) -> int:
        self.offset += 1
        return self.words[self.offset - 1]

    def rows(self) -> _IntSeq | None:
        length = self.scalar()
        if length < 0:
            return None
        self.offset += length
        return _IntSeq(self.data[self.offset-length:self.offset])

    def pairs(self) -> NativePairs | None:
        length = self.scalar()
        if not length:
            return None
        offset = self.offset
        self.offset += 2 * length
        return NativePairs(self.data[offset:offset + length], self.data[offset + length:self.offset])

    def edges(self, width: int) -> _Edges:
        count = self.scalar()
        edges = _Edges(self.data, self.offset, count)
        self.offset += width * count
        return edges

    def encoding(self, total_rows: int) -> SceneEncoding:
        """Only slice the columns used by the learner. Diagnostics retain flat edge spans."""
        inputs, outputs = self.rows(), self.rows()
        count = total_rows if inputs is None else len(inputs)
        start = self.offset
        data, pos = self.data, self.pos
        folds, depths = [], []
        p = 0
        for _ in range(self.scalar()):
            level = self.edges(5)
            folds.append(level)
            i, n = level.start, level._count
            # The fifth column contains the compact fold kind.
            depths.append((data[i:i + n], data[i + n:i + 2*n], data[i + 4*n:i + 5*n], pos[p:p + n]))
            p += n
        relations = self.edges(4)
        i, n = relations.start, relations._count
        assert p + n == pos.size
        max_tag, hops = self.scalar(), self.scalar()
        tags, edges = self.pairs(), self.pairs()
        compiled = _CompiledSceneEdges(
            _RELATION_IDS, tuple(depths),
            tags.first if tags is not None else None, tags.second if tags is not None else None, max_tag,
            edges.first if edges is not None else None, edges.second if edges is not None else None, hops,
            data[i:i + n] if n else None, data[i + n:i + 2*n] if n else None,
            data[i + 2*n:i + 3*n] if n else None, pos[p:] if n else None,
        )
        return SceneEncoding(
            count, inputs, outputs, tuple(folds), relations if n else (), tags or (), edges or (), hops,
            compiled, inputs.array if inputs is not None else None, (count, data[start:self.offset], pos),
        )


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
    encoding = reader.encoding(total_rows)
    assert reader.offset == reader.data.size
    return encoding


def scene_layout_from_raw(
    frame: BorrowedFrame, view: _View, depth: int,
) -> SceneLayout:
    reader = _Reader(frame, view)
    retained, positions, actions = reader.rows(), reader.rows(), reader.rows()
    assert positions is not None and actions is not None
    layout_folds = tuple(reader.edges(4) for _ in range(reader.scalar()))
    layout_relations = reader.edges(4)
    reader.scalar()  # Maximum owner tag is needed only for the compiled graph.
    layout_hops = reader.scalar()
    layout_tags, layout_map_edges = reader.pairs(), reader.pairs()
    # Fused compiled actor encoding immediately follows layout.graph in the same Storage.
    count = len(positions)
    actor_encoding = reader.encoding(count)
    # Routes and optional CSR are already part of this frame's layout.
    # Borrow their columns directly, including for the next root after settlement.
    size = reader.scalar()
    routes = rows = None
    if size:
        start = reader.offset
        reader.offset += size
        routes = route_columns(reader.data[start:reader.offset])
        if actor_encoding.input_rows is not None:
            csr = reader.data[reader.offset:].view(np.uint32)
            rows = selected_row_columns(csr, actor_encoding.row_count)
            reader.offset += csr.size
    assert reader.offset == reader.data.size
    return SceneLayout(
        count, retained, positions, layout_folds, layout_relations, layout_tags or (), layout_map_edges or (),
        layout_hops, _IntSet(actions.array), depth, NativeScene(frame, view, count, actor_encoding, routes, rows),
    )


def native_layout(frame: BorrowedFrame, depth: int) -> SceneLayout:
    view = _View()
    lib = frame._lib
    if not lib.training_scene(frame.view.owner, SYMBOLS, depth, view):
        raise RecipeError(lib.training_error().decode())
    return scene_layout_from_raw(frame, view, depth)

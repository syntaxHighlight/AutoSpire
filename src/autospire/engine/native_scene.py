"""Read immutable scene plans and precompiled edge columns from Rust."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from functools import cached_property
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import NDArray

from autospire.engine.training_vocabulary import SECTIONS
from autospire.recipes import RecipeError, RecipeRelation
from autospire.representation.scene_layout import (
    LEAF_FOLD_KINDS,
    OWNER_BIND_KINDS,
    SceneEncoding,
    SceneLayout,
    _CompiledSceneEdges,
)
from autospire.representation.symbols import RELATIONS, ROLES, validate_symbols

if TYPE_CHECKING:
    from autospire.engine.native_frame import BorrowedFrame

_RELATION_IDS = validate_symbols(RELATIONS)
SYMBOLS = (ct.c_int32 * 25)(
    SECTIONS.index("combat"), SECTIONS.index("deck"), SECTIONS.index("map_nodes"), ROLES.index("target_preview"),
    *(RELATIONS.index(k) for k in ("map_origin", "map_child", "preview_target", "target_damage", "target_highlight")),
    *(RELATIONS.index(k) for k in sorted(OWNER_BIND_KINDS)), *(RELATIONS.index(k) for k in LEAF_FOLD_KINDS),
)


class _View(ct.Structure):
    _fields_ = [
        ("layout", ct.c_void_p), ("data", ct.c_void_p), ("length", ct.c_size_t),
        ("modulation", ct.c_void_p), ("count", ct.c_size_t), ("arena", ct.c_void_p),
    ]


def install(lib: ct.CDLL) -> None:
    lib.training_scene.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(_View)]
    lib.training_scene.restype = ct.c_void_p
    lib.training_scene_encode.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(_View)]
    lib.training_scene_encode.restype = ct.c_void_p
    drop = "training_scene_drop"
    setattr(lib, drop, ct.PYFUNCTYPE(None, ct.c_void_p)((drop, lib)))


class _Storage:
    def __init__(self, lib: ct.CDLL, address: int) -> None:
        self.lib = lib
        self.address = address

    def __del__(self) -> None:
        if (address := self.__dict__.pop("address", None)) is not None:
            self.lib.training_scene_drop(address)


def _array(owner: object, ptr: int, size: int, dtype: Any) -> np.ndarray:
    buffer: Any = (ct.c_ubyte * (size * np.dtype(dtype).itemsize)).from_address(ptr)
    buffer.owner = owner
    return np.frombuffer(memoryview(buffer).toreadonly(), dtype=dtype)


class _Edges(Sequence[RecipeRelation]):
    """Expose the diagnostic records lazily. Training reads only the columns."""

    def __init__(self, columns: NDArray[np.int64]) -> None:
        self.columns = columns[:4]

    def __len__(self) -> int:
        return self.columns.shape[1]

    @overload
    def __getitem__(self, index: int) -> RecipeRelation: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[RecipeRelation, ...]: ...
    def __getitem__(self, index: int | slice) -> RecipeRelation | tuple[RecipeRelation, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        a, b, kind, pos = self.columns[:, index].tolist()
        return RecipeRelation(a, b, RELATIONS[kind], None if pos < 0 else pos)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Sequence) and tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


class _Pairs(Sequence[tuple[int, int]]):
    """Expose diagnostic index pairs lazily. Training reads only the compiled columns."""

    def __init__(self, columns: NDArray[np.int64]) -> None:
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
    def __init__(self, storage: object, view: _View) -> None:
        self.data = _array(storage, view.data, view.length, np.int64)
        self.pos = _array(storage, view.modulation, view.count, np.float32)
        self.offset = 0
        self.start = 0

    def scalar(self) -> int:
        self.offset += 1
        return int(self.data[self.offset - 1])

    def rows(self) -> _IntSeq | None:
        length = self.scalar()
        if length < 0:
            return None
        self.offset += length
        return _IntSeq(self.data[self.offset-length:self.offset])

    def rows_with_array(self) -> tuple[_IntSeq | None, NDArray[np.int64] | None]:
        length = self.scalar()
        if length < 0:
            return None, None
        self.offset += length
        arr = self.data[self.offset-length:self.offset]
        return _IntSeq(arr), arr

    def columns(self, width: int) -> np.ndarray:
        length = self.scalar()
        offset = self.offset
        self.offset += width * length
        return self.data[offset:self.offset].reshape(width, length)

    def modulation(self, count: int) -> NDArray[np.float32]:
        self.start += count
        return self.pos[self.start-count:self.start]

    def graph(self, compile_edges: bool) -> None:
        levels = tuple(self.columns(5 if compile_edges else 4) for _ in range(self.scalar()))
        self.folds = tuple(_Edges(level) for level in levels)
        relations = self.columns(4)
        self.relations = _Edges(relations)
        max_tag = self.scalar()
        self.hops = self.scalar()
        tags, edges = self.columns(2), self.columns(2)
        self.tags: Sequence[tuple[int, int]] = _Pairs(tags)
        self.map_edges: Sequence[tuple[int, int]] = _Pairs(edges)
        if compile_edges:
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
    def __init__(
        self, frame: BorrowedFrame, storage: object, view: _View, count: int,
        actor_encoding: SceneEncoding | None = None,
    ) -> None:
        self.lib = frame._lib
        self.arena = view.arena
        self.storage = storage
        self.ptr = view.layout
        self.count = count
        if actor_encoding is not None:
            self.__dict__["actor"] = actor_encoding

    @cached_property
    def actor(self) -> SceneEncoding:
        return self.encode(None)

    def encode(self, rows: tuple[int, ...] | None) -> SceneEncoding:
        view = _View(arena=self.arena)
        lib = self.lib
        targets = None if rows is None else (ct.c_int64 * len(rows))(*rows)
        address = lib.training_scene_encode(self.ptr, targets, len(rows or ()), view)
        if not address:
            raise RecipeError(lib.training_error().decode())
        reader = _Reader(self.storage if self.arena else _Storage(lib, address), view)
        inputs, input_arr = reader.rows_with_array()
        outputs = reader.rows()
        reader.graph(True)
        reader.check_end()
        return SceneEncoding(
            self.count if inputs is None else len(inputs), inputs, outputs, reader.folds, reader.relations,
            reader.tags, reader.map_edges, reader.hops, reader.compiled, input_arr,
        )


def scene_encoding_from_raw(
    frame: BorrowedFrame, storage_ptr: int, view: _View, total_rows: int,
) -> SceneEncoding:
    storage: object = frame if view.arena else _Storage(frame._lib, storage_ptr)
    reader = _Reader(storage, view)
    inputs, input_arr = reader.rows_with_array()
    outputs = reader.rows()
    reader.graph(True)
    reader.check_end()
    return SceneEncoding(
        total_rows if inputs is None else len(inputs), inputs, outputs, reader.folds, reader.relations,
        reader.tags, reader.map_edges, reader.hops, reader.compiled, input_arr,
    )


def scene_layout_from_raw(
    frame: BorrowedFrame, storage_ptr: int, view: _View, depth: int,
) -> SceneLayout:
    storage: object = frame if view.arena else _Storage(frame._lib, storage_ptr)
    reader = _Reader(storage, view)
    retained, positions, actions = reader.rows(), reader.rows(), reader.rows()
    assert positions is not None and actions is not None
    reader.graph(False)
    layout_folds, layout_relations = reader.folds, reader.relations
    layout_tags, layout_map_edges, layout_hops = reader.tags, reader.map_edges, reader.hops
    # Fused compiled actor encoding immediately follows layout.graph in the same Storage.
    actor_inputs, actor_input_arr = reader.rows_with_array()
    actor_outputs = reader.rows()
    reader.graph(True)
    reader.check_end()
    count = len(positions)
    actor_encoding = SceneEncoding(
        count if actor_inputs is None else len(actor_inputs), actor_inputs, actor_outputs,
        reader.folds, reader.relations, reader.tags, reader.map_edges, reader.hops,
        reader.compiled, actor_input_arr,
    )
    return SceneLayout(
        count, retained, positions, layout_folds, layout_relations, layout_tags, layout_map_edges,
        layout_hops, _IntSet(actions.array), depth, NativeScene(frame, storage, view, count, actor_encoding),
    )


def native_layout(frame: BorrowedFrame, depth: int) -> SceneLayout:
    view = _View(arena=frame.view.owner if frame.owner is not None else None)
    lib = frame._lib
    address = lib.training_scene(frame.view.owner, SYMBOLS, depth, view)
    if not address:
        raise RecipeError(lib.training_error().decode())
    return scene_layout_from_raw(frame, address, view, depth)

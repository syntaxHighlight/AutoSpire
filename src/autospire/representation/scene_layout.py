"""Plan scene-scoped visible tokens while preserving native decision row addresses."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRelation
from autospire.representation.scene_schema import default_scene_schema

if TYPE_CHECKING:
    from autospire.engine.rollout import NativeScene

_SCENE_SCHEMA = default_scene_schema()
LEAF_FOLD_KINDS = _SCENE_SCHEMA.leaf_fold_kinds
OWNER_BIND_ORDER = _SCENE_SCHEMA.owner_bind_kinds
OWNER_BIND_KINDS = frozenset(OWNER_BIND_ORDER)
COLD_POOL_SLOTS = _SCENE_SCHEMA.cold_pool_slots
COLD_POOL_SECTIONS = _SCENE_SCHEMA.cold_pool_sections


def section_ranges(sections: Sequence[tuple[str, int]]) -> dict[str, range]:
    """Map each published section name to its contiguous native row range."""
    start = 0
    ranges: dict[str, range] = {}
    for name, count in sections:
        ranges[name] = range(start, start + count)
        start += count
    return ranges


@dataclass(frozen=True, slots=True)
class _CompiledSceneEdges:
    """Contiguous scene columns for 1-level folds, typed/directed owner bindings, and cold-pile groups."""

    fold: tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.float32]] | None
    tag_rows: NDArray[np.int32] | None
    tag_vals: NDArray[np.int32] | None
    tag_slots: NDArray[np.int32] | None
    tag_pos: NDArray[np.float32] | None
    max_tag: int
    cold_members: NDArray[np.int32] | None = None
    cold_pile_ids: NDArray[np.int32] | None = None
    cold_group_lens: NDArray[np.int32] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class SceneEncoding:
    row_count: int
    input_rows: NDArray[np.int32] | Sequence[int] | None
    output_rows: NDArray[np.int32] | Sequence[int] | None
    _folds: Sequence[RecipeRelation] | None = ()
    _owner_tags: Sequence[tuple[int, int, int, int]] | None = ()
    _cold_groups: Sequence[tuple[int, NDArray[np.int32] | Sequence[int]]] | None = ()
    _compiled_edges_cache: _CompiledSceneEdges | None = field(default=None, repr=False)
    _input_arr: NDArray[np.int32] | None = field(default=None, repr=False)
    _native: Any = field(default=None, repr=False)
    _materialized: tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
        Sequence[tuple[int, NDArray[np.int32] | Sequence[int]]],
        _CompiledSceneEdges | None,
    ] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (self._folds is None and self._native is not None):
            object.__setattr__(
                self,
                "_materialized",
                (
                    () if self._folds is None else self._folds,
                    () if self._owner_tags is None else self._owner_tags,
                    () if self._cold_groups is None else self._cold_groups,
                    self._compiled_edges_cache,
                ),
            )

    def _materialize_native(
        self,
    ) -> tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
        Sequence[tuple[int, NDArray[np.int32] | Sequence[int]]],
        _CompiledSceneEdges | None,
    ]:
        mat = self._materialized
        if mat is not None:
            return mat
        assert self._native is not None
        from autospire.engine.rollout import materialize_encoding

        # Atomic single-store publication: safe under free-threaded Python 3.14t.
        mat = materialize_encoding(self._native)
        object.__setattr__(self, "_materialized", mat)
        return mat

    @property
    def folds(self) -> Sequence[RecipeRelation]:
        return self._materialize_native()[0]

    @property
    def owner_tags(self) -> Sequence[tuple[int, int, int, int]]:
        return self._materialize_native()[1]

    @property
    def cold_groups(self) -> Sequence[tuple[int, NDArray[np.int32] | Sequence[int]]]:
        return self._materialize_native()[2]

    @property
    def _compiled_edges(self) -> _CompiledSceneEdges | None:
        if self._compiled_edges_cache is not None:
            return self._compiled_edges_cache
        if self._native is not None:
            return self._materialize_native()[3]
        return None

    @_compiled_edges.setter
    def _compiled_edges(self, value: _CompiledSceneEdges | None) -> None:
        object.__setattr__(self, "_compiled_edges_cache", value)

    def input_position(self, row: int) -> int:
        if self.input_rows is None:
            return row
        if isinstance(self.input_rows, np.ndarray):
            return int(np.searchsorted(self.input_rows, row))
        return bisect_left(self.input_rows, row)

    @property
    def hot_rows(self) -> NDArray[np.int32]:
        if self.output_rows is None:
            return np.arange(self.row_count, dtype=np.int32)
        return np.asarray(self.output_rows, dtype=np.int32)

    @property
    def cold_slot_count(self) -> int:
        if self._native is not None:
            return int(self._native.cold_count) * COLD_POOL_SLOTS
        return len(self.cold_groups) * COLD_POOL_SLOTS

    @property
    def message_count(self) -> int:
        if self._native is not None:
            return int(self._native.fold_count)
        return len(self.folds)

    @property
    def owner_tag_count(self) -> int:
        if self._native is not None:
            return int(self._native.tag_count)
        return len(self.owner_tags)


@dataclass(frozen=True, slots=True, eq=False)
class SceneLayout:
    row_count: int
    retained: NDArray[np.int32] | None
    positions: NDArray[np.int32]
    _folds: Sequence[RecipeRelation] | None = ()
    _owner_tags: Sequence[tuple[int, int, int, int]] | None = ()
    action_rows: NDArray[np.int32] = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH
    _cold_groups: Sequence[tuple[int, NDArray[np.int32]]] | None = ()
    _native: NativeScene | None = field(default=None, repr=False)
    _materialized: tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
        Sequence[tuple[int, NDArray[np.int32]]],
    ] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (self._folds is None and self._native is not None):
            object.__setattr__(
                self,
                "_materialized",
                (
                    () if self._folds is None else self._folds,
                    () if self._owner_tags is None else self._owner_tags,
                    () if self._cold_groups is None else self._cold_groups,
                ),
            )

    def _materialize_native(
        self,
    ) -> tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
        Sequence[tuple[int, NDArray[np.int32]]],
    ]:
        mat = self._materialized
        if mat is not None:
            return mat
        assert self._native is not None
        from autospire.engine.rollout import materialize_layout_graph

        # Atomic single-store publication: safe under free-threaded Python 3.14t.
        mat = materialize_layout_graph(self._native._raw)
        object.__setattr__(self, "_materialized", mat)
        return mat

    @property
    def folds(self) -> Sequence[RecipeRelation]:
        return self._materialize_native()[0]

    @property
    def owner_tags(self) -> Sequence[tuple[int, int, int, int]]:
        return self._materialize_native()[1]

    @property
    def cold_groups(self) -> Sequence[tuple[int, NDArray[np.int32]]]:
        return self._materialize_native()[2]

    @property
    def retained_count(self) -> int:
        return self.row_count if self.retained is None else int(self.retained.size)

    @property
    def hot_rows(self) -> NDArray[np.int32]:
        if self.retained is None:
            return np.arange(self.row_count, dtype=np.int32)
        return np.asarray(self.retained, dtype=np.int32)

    @property
    def cold_slot_count(self) -> int:
        if self._native is not None:
            return int(self._native._raw.cold_count) * COLD_POOL_SLOTS
        return len(self.cold_groups) * COLD_POOL_SLOTS

    @property
    def token_count(self) -> int:
        return self.retained_count + self.cold_slot_count

    def row_position(self, row: int) -> int:
        return row if self.retained is None else int(self.positions[row])

    def actor_encoding(self) -> SceneEncoding:
        if self._native is None:
            raise RecipeError("SceneLayout requires a native Rust scene")
        return self._native.actor

    def target_encoding(self, rows: tuple[int, ...]) -> SceneEncoding:
        if self._native is None:
            raise RecipeError("SceneLayout requires a native Rust scene")
        return self._native.encode(rows)


def scene_layout(
    decision: DecisionRecipes, *, noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
) -> SceneLayout:
    if decision.native_frame is None:
        raise RecipeError("scene_layout requires a native Rust decision frame")
    from autospire.engine.rollout import native_layout

    return native_layout(decision.native_frame, noncombat_map_depth)

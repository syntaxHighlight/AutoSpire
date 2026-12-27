"""Plan scene-scoped visible tokens while preserving native decision row addresses."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine.native_frame import BorrowedFrame, _Edges, selected_row_columns
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRelation, RecipeRows
from autospire.representation.routes import ActionRoutes, route_columns
from autospire.representation.scene_schema import default_scene_schema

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


def _cold_groups_from_columns(
    cols: tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]] | None,
) -> tuple[tuple[int, NDArray[np.int32]], ...]:
    if cols is None:
        return ()
    piles, lens, members = cols
    groups: list[tuple[int, NDArray[np.int32]]] = []
    cursor = 0
    for pile_id, length in zip(piles.tolist(), lens.tolist(), strict=True):
        groups.append((pile_id, members[cursor:cursor + length]))
        cursor += length
    return tuple(groups)


def materialize_encoding(
    raw_enc: Any,
) -> tuple[
    Sequence[RecipeRelation],
    tuple[tuple[int, int, int, int], ...],
    tuple[tuple[int, NDArray[np.int32]], ...],
    _CompiledSceneEdges,
]:
    """Build diagnostic and compiled edge views on demand from a PySceneEncoding."""
    fold_cols = raw_enc.fold_columns()
    if fold_cols is not None:
        f_src, f_dst, f_kind, f_pos, f_type, f_mod = fold_cols
        folds: Sequence[RecipeRelation] = _Edges(f_src, f_dst, f_kind, f_pos)
        fold = (f_src, f_dst, f_type, f_mod)
    else:
        folds = ()
        fold = None

    tag_cols = raw_enc.tag_columns()
    if tag_cols is not None:
        t_rows, t_vals, t_slots, t_pos, t_mod = tag_cols
        tags: tuple[tuple[int, int, int, int], ...] = tuple(
            zip(t_rows.tolist(), t_vals.tolist(), t_slots.tolist(), t_pos.tolist(), strict=True)
        )
    else:
        t_rows = t_vals = t_slots = t_mod = None
        tags = ()

    cold_cols = raw_enc.cold_columns()
    cold_groups = _cold_groups_from_columns(cold_cols)
    if cold_cols is not None:
        c_piles, c_lens, c_members = cold_cols
    else:
        c_piles = c_lens = c_members = None

    compiled_edges = _CompiledSceneEdges(
        fold, t_rows, t_vals, t_slots, t_mod, raw_enc.max_tag, c_members, c_piles, c_lens,
    )
    return folds, tags, cold_groups, compiled_edges


def materialize_layout_graph(
    raw_layout: Any,
) -> tuple[
    Sequence[RecipeRelation],
    tuple[tuple[int, int, int, int], ...],
    tuple[tuple[int, NDArray[np.int32]], ...],
]:
    """Build diagnostic layout graph views on demand from a PySceneLayout."""
    fold_cols = raw_layout.fold_columns()
    folds: Sequence[RecipeRelation] = _Edges(*fold_cols) if fold_cols is not None else ()
    tag_cols = raw_layout.tag_columns()
    if tag_cols is not None:
        t_rows, t_vals, t_slots, t_pos = tag_cols
        tags: tuple[tuple[int, int, int, int], ...] = tuple(
            zip(t_rows.tolist(), t_vals.tolist(), t_slots.tolist(), t_pos.tolist(), strict=True)
        )
    else:
        tags = ()
    cold_groups = _cold_groups_from_columns(raw_layout.cold_columns())
    return folds, tags, cold_groups


class NativeScene:
    __slots__ = ("_raw", "actions", "actor", "count", "frame", "rows")

    def __init__(
        self,
        frame: BorrowedFrame,
        raw_scene: Any,
        count: int,
        actor: SceneEncoding,
        actions: ActionRoutes | None,
        rows: RecipeRows | None,
    ) -> None:
        self.frame = frame
        self._raw = raw_scene
        self.count = count
        self.actor = actor
        self.actions = actions
        self.rows = rows

    def encode(self, rows: tuple[int, ...] | None) -> SceneEncoding:
        try:
            raw_enc = self._raw.encode(list(rows) if rows is not None else None)
        except ValueError as exc:
            raise RecipeError(str(exc)) from exc
        return scene_encoding_from_native(raw_enc)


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


def scene_encoding_from_native(raw_enc: Any) -> SceneEncoding:
    inputs_arr = raw_enc.inputs
    return SceneEncoding(
        raw_enc.row_count,
        inputs_arr,
        raw_enc.outputs,
        _folds=None,
        _owner_tags=None,
        _cold_groups=None,
        _compiled_edges_cache=None,
        _input_arr=inputs_arr,
        _native=raw_enc,
    )


def scene_layout_from_native(
    frame: BorrowedFrame, raw_layout: Any, depth: int,
) -> SceneLayout:
    count = raw_layout.row_count
    actor_encoding = scene_encoding_from_native(raw_layout.actor)
    routes_arr = raw_layout.routes
    routes = route_columns(routes_arr) if routes_arr is not None else None
    csr_pair = raw_layout.csr
    rows = selected_row_columns(csr_pair[0], csr_pair[1]) if csr_pair is not None else None
    return SceneLayout(
        count,
        raw_layout.retained,
        raw_layout.positions,
        _folds=None,
        _owner_tags=None,
        action_rows=raw_layout.actions,
        noncombat_map_depth=depth,
        _cold_groups=None,
        _native=NativeScene(frame, raw_layout, count, actor_encoding, routes, rows),
    )


def native_layout(frame: BorrowedFrame, depth: int) -> SceneLayout:
    try:
        raw_layout = frame._raw.scene(depth)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return scene_layout_from_native(frame, raw_layout, depth)


def scene_layout(
    decision: DecisionRecipes, *, noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
) -> SceneLayout:
    if decision.native_frame is None:
        raise RecipeError("scene_layout requires a native Rust decision frame")
    return native_layout(decision.native_frame, noncombat_map_depth)


@dataclass(frozen=True, slots=True)
class NativeEagerDecision:
    """Named view over one 11-tuple PyActorBatch eager item, owning BorrowedFrame lifetime."""

    slot: int
    run_id: str
    character: str | None
    policy_seed: int
    draw_key: int
    visible_key: int
    reset_flag: bool
    frame: BorrowedFrame
    decision: DecisionRecipes
    layout: SceneLayout
    settled: Any
    prev_action_ordinal: int | None


def unpack_native_eager_item(
    raw_item: tuple[Any, ...],
    *,
    scene_depth: int,
) -> NativeEagerDecision:
    """Unpack one 11-tuple native eager input into BorrowedFrame, DecisionRecipes, and SceneLayout."""
    if len(raw_item) != 11:
        raise RecipeError(f"Expected 11-tuple native eager input, got length {len(raw_item)}")
    (
        slot, run_id, character, policy_seed, draw_key_val, visible_key,
        reset_flag, py_frame, py_layout, py_settled, prev_action_ordinal,
    ) = raw_item
    slot_int = int(slot)
    vis_int = int(visible_key)
    frame = BorrowedFrame(py_frame)
    decision = frame.decision(f"native:{slot_int}:{vis_int}")
    layout = scene_layout_from_native(frame, py_layout, scene_depth)
    return NativeEagerDecision(
        slot=slot_int,
        run_id=str(run_id),
        character=None if character is None else str(character),
        policy_seed=int(policy_seed),
        draw_key=int(draw_key_val),
        visible_key=vis_int,
        reset_flag=bool(reset_flag),
        frame=frame,
        decision=decision,
        layout=layout,
        settled=py_settled,
        prev_action_ordinal=None if prev_action_ordinal is None else int(prev_action_ordinal),
    )


def unpack_native_eager_batch(
    batch_obj: Any,
    *,
    scene_depth: int,
) -> list[NativeEagerDecision]:
    """Unpack every 11-tuple eager input from a native PyActorBatch."""
    return [
        unpack_native_eager_item(item, scene_depth=scene_depth)
        for item in batch_obj.to_eager_inputs()
    ]

"""Plan scene-scoped visible tokens while preserving native decision row addresses."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine.native_frame import BorrowedFrame, _Edges
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRelation
from autospire.representation.scene_schema import default_scene_schema

_SCENE_SCHEMA = default_scene_schema()
LEAF_FOLD_KINDS = _SCENE_SCHEMA.leaf_fold_kinds
OWNER_BIND_ORDER = _SCENE_SCHEMA.owner_bind_kinds
OWNER_BIND_KINDS = frozenset(OWNER_BIND_ORDER)


def _materialize_encoding_graph(
    raw_enc: Any,
) -> tuple[
    Sequence[RecipeRelation],
    tuple[tuple[int, int, int, int], ...],
]:
    """Build diagnostic encoding graph views on demand from a PySceneEncoding."""
    fold_cols = raw_enc.fold_columns()
    if fold_cols is not None:
        f_src, f_dst, f_kind, f_pos, _f_type, _f_mod = fold_cols
        folds: Sequence[RecipeRelation] = _Edges(f_src, f_dst, f_kind, f_pos)
    else:
        folds = ()

    tag_cols = raw_enc.tag_columns()
    if tag_cols is not None:
        t_rows, t_vals, t_slots, t_pos, _t_mod = tag_cols
        tags: tuple[tuple[int, int, int, int], ...] = tuple(
            zip(t_rows.tolist(), t_vals.tolist(), t_slots.tolist(), t_pos.tolist(), strict=True)
        )
    else:
        tags = ()

    return folds, tags


def materialize_layout_graph(
    raw_layout: Any,
) -> tuple[
    Sequence[RecipeRelation],
    tuple[tuple[int, int, int, int], ...],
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
    return folds, tags


class NativeScene:
    __slots__ = ("_actor", "_raw", "count", "frame")

    def __init__(
        self,
        frame: BorrowedFrame,
        raw_scene: Any,
        count: int,
    ) -> None:
        self.frame = frame
        self._raw = raw_scene
        self.count = count
        self._actor: SceneEncoding | None = None

    @property
    def actor(self) -> SceneEncoding:
        enc = self._actor
        if enc is None:
            # Atomic single-store publication: safe under free-threaded Python 3.14t.
            enc = scene_encoding_from_native(self._raw.actor)
            self._actor = enc
        return enc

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
    _input_arr: NDArray[np.int32] | None = field(default=None, repr=False)
    _native: Any = field(default=None, repr=False)
    _materialized: tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
    ] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (self._folds is None and self._native is not None):
            object.__setattr__(
                self,
                "_materialized",
                (
                    () if self._folds is None else self._folds,
                    () if self._owner_tags is None else self._owner_tags,
                ),
            )

    def _materialize_native(
        self,
    ) -> tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
    ]:
        mat = self._materialized
        if mat is not None:
            return mat
        assert self._native is not None
        # Atomic single-store publication: safe under free-threaded Python 3.14t.
        mat = _materialize_encoding_graph(self._native)
        object.__setattr__(self, "_materialized", mat)
        return mat

    @property
    def folds(self) -> Sequence[RecipeRelation]:
        return self._materialize_native()[0]

    @property
    def owner_tags(self) -> Sequence[tuple[int, int, int, int]]:
        return self._materialize_native()[1]

    def input_position(self, row: int) -> int:
        if self.input_rows is None:
            return row
        if isinstance(self.input_rows, np.ndarray):
            return int(np.searchsorted(self.input_rows, row))
        return bisect_left(self.input_rows, row)


@dataclass(frozen=True, slots=True, eq=False)
class SceneLayout:
    row_count: int
    retained: NDArray[np.int32] | None
    positions: NDArray[np.int32]
    _folds: Sequence[RecipeRelation] | None = ()
    _owner_tags: Sequence[tuple[int, int, int, int]] | None = ()
    action_rows: NDArray[np.int32] = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH
    _native: NativeScene | None = field(default=None, repr=False)
    _materialized: tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
    ] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (self._folds is None and self._native is not None):
            object.__setattr__(
                self,
                "_materialized",
                (
                    () if self._folds is None else self._folds,
                    () if self._owner_tags is None else self._owner_tags,
                ),
            )

    def _materialize_native(
        self,
    ) -> tuple[
        Sequence[RecipeRelation],
        Sequence[tuple[int, int, int, int]],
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
    def token_count(self) -> int:
        return self.row_count if self.retained is None else int(self.retained.size)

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
        _input_arr=inputs_arr,
        _native=raw_enc,
    )


def scene_layout_from_native(
    frame: BorrowedFrame, raw_layout: Any, depth: int,
) -> SceneLayout:
    count = raw_layout.row_count
    return SceneLayout(
        count,
        raw_layout.retained,
        raw_layout.positions,
        _folds=None,
        _owner_tags=None,
        action_rows=raw_layout.actions,
        noncombat_map_depth=depth,
        _native=NativeScene(frame, raw_layout, count),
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

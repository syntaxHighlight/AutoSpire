"""Compact action routes and settled-step inputs."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native_frame import _OPERATIONS, _ROLES, BorrowedFrame
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeError,
    RecipeRowGroup,
    RecipeRows,
    SegmentedRecipeRows,
)

from .planning import PlanningCounts
from .routes import ActionRoutes, OperandRoutes, compact_actions, route_columns
from .scene_layout import (
    SceneEncoding,
    SceneLayout,
    scene_layout,
    scene_layout_from_native,
)

if TYPE_CHECKING:
    from .packing import PreparedRecipeBatch

__all__ = [
    "ActionRoutes",
    "FusedSettled",
    "OperandRoutes",
    "PreparedRecipeDecision",
    "RecipeStep",
    "action_routes",
    "compact_actions",
    "decode_settled",
    "forced_recipe_action",
    "infer_scene_kind",
    "route_columns",
    "scene_recipe_rows",
    "selected_rows",
    "settle_step",
]

type FusedSettled = tuple[
    SceneLayout | None,
    PlanningCounts[int],
]


def forced_recipe_action(decision: DecisionRecipes) -> int | None:
    routes = decision.routes
    return 0 if routes is not None and len(routes.actions) == 1 else None


def infer_scene_kind(decision: DecisionRecipes) -> int:
    """Return deterministic 4-way scene kind: 0=combat, 1=card_select, 2=map, 3=meta."""
    frame = decision.native_frame
    if frame is not None:
        return frame.scene_kind
    sections = {name for name, count in decision.sections if count > 0}
    if "combat" in sections:
        return 0
    routes = decision.routes
    if routes is not None:
        ops = {action.operation for action in routes.actions}
        if "travel" in ops:
            return 2
        if ops & {"select_one", "take_card_reward", "select_bundle"}:
            return 1
    if "selection" in sections:
        return 1
    return 3


def selected_rows(group: RecipeRowGroup, rows: NDArray[np.int32] | Sequence[int]) -> RecipeRowGroup:
    """Borrow consecutive spans, preserving requested order and repeated indices."""
    count = len(rows)
    if count == 0:
        return SegmentedRecipeRows(0, ())
    parts = group.parts
    starts = tuple(accumulate((part.row_count for part in parts), initial=0))
    total_rows = starts[-1]
    selected: list[RecipeRows] = []
    cursor = 0
    while cursor < count:
        first = last = int(rows[cursor])
        if first < 0 or first >= total_rows:
            raise RecipeError(f"Selected row index {first} out of range for {total_rows} rows")
        cursor += 1
        while cursor < count and int(rows[cursor]) == last + 1:
            last = int(rows[cursor])
            if last >= total_rows:
                raise RecipeError(f"Selected row index {last} out of range for {total_rows} rows")
            cursor += 1
        i = bisect_right(starts, first) - 1
        while first <= last:
            end = min(last + 1, starts[i + 1])
            selected.append(parts[i]._slice(first - starts[i], end - starts[i]))
            i += 1
            first = end
    return SegmentedRecipeRows(count, tuple(selected))


def scene_recipe_rows(group: RecipeRowGroup, layout: SceneEncoding) -> RecipeRowGroup:
    return group if layout.input_rows is None else selected_rows(group, layout.input_rows)


def action_routes(
    decision: DecisionRecipes,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    scene: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    *,
    ordinal: int | None = None,
) -> ActionRoutes | None:
    frame = decision.native_frame
    if (
        frame is None
        or (operation_ids is not _OPERATIONS and operation_ids != _OPERATIONS)
        or (role_ids is not _ROLES and role_ids != _ROLES)
    ):
        return None
    if ordinal is None:
        if scene is None or (native := scene._native) is None or native.frame is not frame or encoding is not native.actor:
            return None
        return native.actions
    if ordinal < 0:
        raise RecipeError("Invalid settled action ordinal")
    try:
        raw_routes = frame._raw.action_routes(_OPERATIONS["travel"], _ROLES["row"], _ROLES["col"], ordinal)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return route_columns(raw_routes)


def _wrap_settled(
    settled: Any,
    after_frame: BorrowedFrame,
    depth: int,
) -> FusedSettled:
    after_py_layout, planning_record = settled
    after_scene = (
        scene_layout_from_native(after_frame, after_py_layout, depth)
        if after_py_layout is not None
        else None
    )
    return (after_scene, PlanningCounts(*planning_record))


def settle_step(
    step: RecipeStep,
    scene: SceneLayout,
) -> FusedSettled | None:
    """Fuse after_scene and planning counts in one PyO3 call."""
    before_frame = step.decision.native_frame
    after_frame = step.after.native_frame
    native_scene = scene._native
    if before_frame is None or after_frame is None or native_scene is None:
        return None
    try:
        settled = before_frame._raw.settle_step(
            after_frame._raw, native_scene._raw, scene.noncombat_map_depth, step.command_ordinal,
        )
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return _wrap_settled(settled, after_frame, scene.noncombat_map_depth)


def decode_settled(
    settled_obj: Any,
    after_frame: BorrowedFrame,
    depth: int,
) -> FusedSettled:
    try:
        decoded = settled_obj.decode(after_frame._raw)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return _wrap_settled(decoded, after_frame, depth)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecipeDecision:
    decision: DecisionRecipes
    entities: PreparedRecipeBatch
    actions: ActionRoutes
    scene: SceneLayout
    encoding: SceneEncoding
    symbol_ids: tuple[Mapping[str, int], Mapping[str, int]] = field(repr=False)
    character: str | None = None

    @property
    def scene_kind(self) -> int:
        return infer_scene_kind(self.decision)


@dataclass(frozen=True, slots=True, eq=False)
class RecipeStep:
    decision: DecisionRecipes
    command_ordinal: int
    prepared: PreparedRecipeDecision | None = None
    _: KW_ONLY
    after: DecisionRecipes
    character: str | None = None
    visible_key: int | None = None
    owner_tag_perm: NDArray[np.int32] | None = field(default=None, repr=False, compare=False)

    planning: PlanningCounts[int] = field(init=False, repr=False, compare=False)
    _fused: object | None = field(default=None, repr=False, compare=False)
    _before_scene: SceneLayout | None = field(default=None, repr=False, compare=False)
    scene: SceneLayout = field(init=False, repr=False)
    encoding: SceneEncoding = field(init=False, repr=False)
    after_scene: SceneLayout | None = field(init=False, repr=False)
    has_choice: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.character is None and self.prepared is not None and self.prepared.character is not None:
            object.__setattr__(self, "character", self.prepared.character)
        scene = (
            self.prepared.scene
            if self.prepared is not None
            else (self._before_scene if self._before_scene is not None else scene_layout(self.decision))
        )
        encoding = self.prepared.encoding if self.prepared is not None else scene.actor_encoding()
        if scene._native is None:
            raise RecipeError("RecipeStep requires native Rust fused settlement")
        fused = self._fused
        if fused is None:
            fused = settle_step(self, scene)
        if fused is None:
            raise RecipeError("RecipeStep requires native Rust fused settlement")
        after_scene, planning = cast(FusedSettled, fused)
        object.__setattr__(self, "_fused", None)
        object.__setattr__(self, "_before_scene", None)
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "encoding", encoding)
        object.__setattr__(self, "after_scene", after_scene)
        object.__setattr__(self, "planning", planning)
        object.__setattr__(self, "has_choice", forced_recipe_action(self.decision) is None)

    @property
    def action(self) -> RecipeAction:
        routes = self.decision.routes
        assert routes is not None
        return routes.actions[self.command_ordinal]

    @property
    def scene_kind(self) -> int:
        return infer_scene_kind(self.decision)

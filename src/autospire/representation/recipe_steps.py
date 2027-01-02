"""Settled-step inputs and slim prepared decision descriptors."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native_frame import BorrowedFrame
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeError,
)

from .planning import PlanningCounts
from .scene_layout import (
    SceneEncoding,
    SceneLayout,
    scene_layout,
    scene_layout_from_native,
)

__all__ = [
    "FusedSettled",
    "PreparedRecipeDecision",
    "RecipeStep",
    "decode_settled",
    "forced_recipe_action",
    "infer_scene_kind",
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
    scene: SceneLayout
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
        object.__setattr__(self, "after_scene", after_scene)
        object.__setattr__(self, "planning", planning)
        object.__setattr__(self, "has_choice", forced_recipe_action(self.decision) is None)

    @property
    def encoding(self) -> SceneEncoding:
        return self.scene.actor_encoding()

    @property
    def action(self) -> RecipeAction:
        routes = self.decision.routes
        assert routes is not None
        return routes.actions[self.command_ordinal]

    @property
    def scene_kind(self) -> int:
        return infer_scene_kind(self.decision)

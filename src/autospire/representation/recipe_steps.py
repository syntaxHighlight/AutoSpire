"""Compact action routes, sparse observed successors, and settled-step inputs."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from autospire.engine.packing import IndexColumn
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeError,
    RecipeRowGroup,
    RecipeRows,
    SegmentedRecipeRows,
)

from .planning import PlanningCounts
from .scene_layout import SceneEncoding, SceneLayout, scene_layout

if TYPE_CHECKING:
    from .packing import PreparedRecipeBatch


def forced_recipe_action(decision: DecisionRecipes) -> int | None:
    routes = decision.routes
    return 0 if routes is not None and len(routes.actions) == 1 else None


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


@dataclass(frozen=True, slots=True, eq=False)
class RecipeTargets:
    before_rows: NDArray[np.int32] | NDArray[np.uint32] | Sequence[int]
    after: RecipeRowGroup
    target_rows: NDArray[np.int32] | NDArray[np.uint32] | Sequence[int]
    removed_rows: tuple[int, ...] = ()
    _from_native: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.before_rows) != len(self.target_rows):
            raise RecipeError("Invalid successor target row alignment")
        if self._from_native and isinstance(self.target_rows, np.ndarray):
            # Rust published these unsigned row references and uses them directly
            # for visibility. Explicit targets (including audits) are checked below.
            return
        if any(not 0 <= int(row) < self.after.row_count for row in self.target_rows):
            raise RecipeError("Invalid successor target row alignment")

    def __len__(self) -> int:
        return len(self.before_rows) + len(self.removed_rows)


@dataclass(frozen=True, slots=True)
class OperandRoutes:
    owners: IndexColumn
    roles: IndexColumn
    values: IndexColumn


@dataclass(frozen=True, slots=True)
class ActionRoutes:
    operations: IndexColumn
    row: OperandRoutes
    scalar: OperandRoutes
    position: OperandRoutes = OperandRoutes((), (), ())
    preview: OperandRoutes = OperandRoutes((), (), ())
    packed: NDArray[np.int64] | None = field(default=None, repr=False, compare=False)
    _native: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecipeDecision:
    decision: DecisionRecipes
    entities: PreparedRecipeBatch
    actions: ActionRoutes
    scene: SceneLayout
    encoding: SceneEncoding
    symbol_ids: tuple[Mapping[str, int], Mapping[str, int]] = field(repr=False)
    character: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ObservedSectionRows:
    before: NDArray[np.uint32]
    after: NDArray[np.uint32]
    # A slot identifies the same published block on both sides of this transition.
    # Borrow the native [slot, position] pairs without creating a tuple per changed row.
    before_positions: NDArray[np.uint32]
    after_positions: NDArray[np.uint32]


@dataclass(frozen=True, slots=True, eq=False)
class RecipeStep:
    decision: DecisionRecipes
    command_ordinal: int
    targets: RecipeTargets
    prepared: PreparedRecipeDecision | None = None
    _: KW_ONLY
    after: DecisionRecipes
    character: str | None = None
    visible_key: int | None = None

    planning: PlanningCounts[int] = field(init=False, repr=False, compare=False)
    _fused: object | None = field(default=None, repr=False, compare=False)
    _before_scene: SceneLayout | None = field(default=None, repr=False, compare=False)
    scene: SceneLayout = field(init=False, repr=False)
    encoding: SceneEncoding = field(init=False, repr=False)
    after_scene: SceneLayout = field(init=False, repr=False)
    target_encoding: SceneEncoding | None = field(init=False, repr=False)
    target_recipes: RecipeRowGroup | None = field(init=False, repr=False)
    visible_before_rows: NDArray[np.int32] = field(init=False, repr=False)
    visible_target_rows: NDArray[np.int32] = field(init=False, repr=False)
    visible_removed_rows: NDArray[np.int32] = field(init=False, repr=False)
    has_visible_targets: bool = field(init=False, repr=False)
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
        if not self.targets._from_native or scene._native is None:
            raise RecipeError("RecipeStep requires native Rust fused settlement")
        fused = self._fused
        if fused is None:
            from autospire.engine.rollout import settle_step as native_settle_step

            fused = native_settle_step(self, scene)
        if fused is None:
            raise RecipeError("RecipeStep requires native Rust fused settlement")
        (
            after_scene, target_encoding, target_recipes,
            visible_before_rows, visible_target_rows, visible_removed_rows,
            planning,
        ) = cast(Any, fused)
        object.__setattr__(self, "_fused", None)
        object.__setattr__(self, "_before_scene", None)
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "encoding", encoding)
        object.__setattr__(self, "after_scene", after_scene)
        object.__setattr__(self, "target_encoding", target_encoding)
        object.__setattr__(self, "target_recipes", target_recipes)
        object.__setattr__(self, "visible_before_rows", visible_before_rows)
        object.__setattr__(self, "visible_target_rows", visible_target_rows)
        object.__setattr__(self, "visible_removed_rows", visible_removed_rows)
        object.__setattr__(self, "planning", planning)
        object.__setattr__(self, "has_visible_targets", bool(visible_before_rows.size or visible_removed_rows.size))
        object.__setattr__(self, "has_choice", forced_recipe_action(self.decision) is None)

    @property
    def action(self) -> RecipeAction:
        routes = self.decision.routes
        assert routes is not None
        return routes.actions[self.command_ordinal]

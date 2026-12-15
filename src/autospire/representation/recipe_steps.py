"""Compact action routes, sparse observed successors, and settled-step inputs."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from itertools import accumulate
from struct import Struct
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native_batch import HistoryStep, IndexColumn
from autospire.engine.native_routes import compact_history
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeChoice,
    RecipeError,
    RecipeRowGroup,
    RecipeRows,
    SegmentedRecipeRows,
    _borrow_rows,
)

from .planning import planning_record
from .scene_layout import SceneEncoding, SceneLayout, scene_layout, section_ranges
from .symbols import CANCEL_CONTROL, SUBMIT_CONTROL

if TYPE_CHECKING:
    from .packing import PreparedRecipeBatch

type RecipeChoiceToken = int | Literal["cancel", "submit"]
type RecipeSelection = tuple[int, ...] | None
type ScoredChoicePrefix = tuple[tuple[int, ...], tuple[RecipeChoiceToken, ...], RecipeChoiceToken]


def bind_choice_prefixes(
    selection: RecipeSelection, domains: Sequence[tuple[RecipeChoiceToken, ...]],
) -> tuple[ScoredChoicePrefix, ...]:
    tokens: tuple[RecipeChoiceToken, ...] = ("cancel",) if selection is None else (*selection, "submit")
    if len(tokens) != len(domains):
        raise RecipeError("Published choice domains do not cover the completed selection")
    steps: list[ScoredChoicePrefix] = []
    for position, (domain, token) in enumerate(zip(domains, tokens, strict=True)):
        if token not in domain:
            raise RecipeError("Selection is outside the published choice domain")
        steps.append(((selection or ())[:position], domain, token))
    return tuple(steps)


def forced_recipe_action(decision: DecisionRecipes) -> tuple[int, RecipeSelection] | None:
    routes = decision.routes
    if routes is None or len(routes.actions) + int(routes.choice is not None) != 1:
        return None
    choice = routes.actions[0].choice if routes.actions else routes.choice
    if choice is None:
        return 0, None
    if choice.cancelable:
        return None
    size = len(choice.rows)
    if not size or choice.maximum == 0:
        return 0, ()
    if choice.maximum > choice.minimum:
        return None
    if choice.allow_repeated:
        return (0, (0,) * choice.minimum) if size == 1 else None
    if choice.minimum < size:
        return None
    if not choice.ordered or size == 1:
        return 0, tuple(range(size))
    ranks = choice.order_groups
    return (0, tuple(sorted(range(size), key=ranks.__getitem__))) if len(set(ranks)) == size else None


def selected_rows(group: RecipeRowGroup, rows: tuple[int, ...]) -> RecipeRowGroup:
    """Borrow consecutive spans, preserving requested order and repeated indices."""
    if not rows:
        return SegmentedRecipeRows(0, ())
    parts = group.parts
    starts = tuple(accumulate((part.row_count for part in parts), initial=0))
    selected: list[RecipeRows] = []
    cursor = 0
    while cursor < len(rows):
        first = last = rows[cursor]
        cursor += 1
        while cursor < len(rows) and rows[cursor] == last + 1:
            last = rows[cursor]
            cursor += 1
        i = bisect_right(starts, first) - 1
        while first <= last:
            end = min(last + 1, starts[i + 1])
            selected.append(parts[i]._slice(first - starts[i], end - starts[i]))
            i += 1
            first = end
    return SegmentedRecipeRows(len(rows), tuple(selected))


def scene_recipe_rows(group: RecipeRowGroup, layout: SceneEncoding) -> RecipeRowGroup:
    return group if layout.input_rows is None else selected_rows(group, layout.input_rows)


@dataclass(frozen=True, slots=True, eq=False)
class RecipeTargets:
    before_rows: tuple[int, ...]
    after: RecipeRowGroup
    target_rows: tuple[int, ...]
    removed_rows: tuple[int, ...] = ()
    _from_native: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.before_rows) != len(self.target_rows) or any(
            not 0 <= row < self.after.row_count for row in self.target_rows
        ):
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
    category: OperandRoutes
    position: OperandRoutes
    preview: OperandRoutes = OperandRoutes((), (), ())
    packed: NDArray[np.int64] | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecipeDecision:
    decision: DecisionRecipes
    entities: PreparedRecipeBatch
    actions: ActionRoutes
    choices: tuple[RecipeChoice | None, ...]
    scene: SceneLayout
    encoding: SceneEncoding
    symbol_ids: tuple[Mapping[str, int], Mapping[str, int], Mapping[str, int]] = field(repr=False)
    character: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class ObservedSectionRows:
    before: tuple[int, ...]
    after: tuple[int, ...]
    # A slot identifies the same published block on both sides of this transition.
    # Borrow the native [slot, position] pairs without creating a tuple per changed row.
    before_positions: NDArray[np.uint32]
    after_positions: NDArray[np.uint32]

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, ObservedSectionRows)
            and self.before == other.before and self.after == other.after
            and np.array_equal(self.before_positions, other.before_positions)
            and np.array_equal(self.after_positions, other.after_positions)
        )


def _sections(frame: DecisionRecipes) -> dict[str, tuple[int, int]]:
    ranges = section_ranges(frame.sections or (("", frame.entities.row_count),))
    return {name: (span.start, len(span)) for name, span in ranges.items()}


def _same_window(
    left: NDArray[np.generic] | None, right: NDArray[np.generic] | None,
) -> bool:
    return left is right or (left is not None and right is not None and left.base is right.base
                             and left.dtype == right.dtype and left.shape == right.shape
                             and left.ctypes.data == right.ctypes.data)


def _coefficient_values(part: RecipeRows) -> NDArray[np.float32]:
    if part.coefficient_positions is None and part.coefficients is not None:
        return part.coefficients
    values = np.ones(part.indices.size, dtype=np.float32)
    if part.coefficient_positions is not None:
        assert part.coefficients is not None
        values[part.coefficient_positions - part.offsets[0]] = part.coefficients
    return values


def _same_coefficients(left: RecipeRows, right: RecipeRows) -> bool:
    if left.coefficients is None and right.coefficients is None:
        return True
    if left.coefficient_positions is not None and right.coefficient_positions is not None:
        assert left.coefficients is not None and right.coefficients is not None
        if left.coefficients.size != right.coefficients.size:
            return False
        if not left.coefficients.size:
            return True
        if not np.array_equal(left.coefficients, right.coefficients):
            return False
        left_origin = int(left.offsets[0])
        right_origin = int(right.offsets[0])
        left_pos = left.coefficient_positions - left_origin if left_origin else left.coefficient_positions
        right_pos = right.coefficient_positions - right_origin if right_origin else right.coefficient_positions
        return bool(np.array_equal(left_pos, right_pos))
    if (left.coefficient_positions is None and right.coefficient_positions is None
            and left.coefficients is not None and right.coefficients is not None):
        return bool(np.array_equal(left.coefficients, right.coefficients))
    return False


def _different_positions(left: RecipeRows, right: RecipeRows) -> Sequence[int]:
    if left is right or (_same_window(left.offsets, right.offsets)
                         and _same_window(left.indices, right.indices)
                         and _same_window(left.coefficients, right.coefficients)
                         and _same_window(left.coefficient_positions, right.coefficient_positions)):
        return ()
    if left.row_count == 1:
        if not np.array_equal(left.indices, right.indices):
            return (0,)
        if _same_coefficients(left, right):
            return ()
        return () if np.array_equal(_coefficient_values(left), _coefficient_values(right)) else (0,)
    # A different term count changes the row layout. Compare the remaining equal-length
    # spans in their respective CSR coordinate systems, without inventing an instance join.
    sizes = left.offsets[1:] - left.offsets[:-1]
    lengths_changed = np.flatnonzero(sizes != (right.offsets[1:] - right.offsets[:-1]))
    if lengths_changed.size:
        rows = []
        start = 0
        for changed in lengths_changed.tolist():
            if changed > start:
                rows.extend(start + i for i in _different_positions(left._slice(start, changed), right._slice(start, changed)))
            rows.append(changed)
            start = changed + 1
        if start < left.row_count:
            rows.extend(start + i for i in _different_positions(left._slice(start, left.row_count),
                                                                  right._slice(start, right.row_count)))
        return rows
    different = left.indices != right.indices
    if not _same_coefficients(left, right):
        different |= _coefficient_values(left) != _coefficient_values(right)
    terms = np.flatnonzero(different)
    if not terms.size:
        return ()
    return np.unique(np.searchsorted(left.offsets[1:], terms + int(left.offsets[0]), side="right")).tolist()


def _observed_sections(before: DecisionRecipes, after: DecisionRecipes) -> ObservedSectionRows:
    before_ranges, after_ranges = _sections(before), _sections(after)
    old_rows: list[int] = []
    new_rows: list[int] = []
    old_positions: list[tuple[int, int]] = []
    new_positions: list[tuple[int, int]] = []
    for slot, name in enumerate(dict.fromkeys((*before_ranges, *after_ranges))):
        old, old_count = before_ranges.get(name, (0, 0))
        new, new_count = after_ranges.get(name, (0, 0))
        shared = min(old_count, new_count)
        different = []
        if shared:
            left = iter(_borrow_rows(before.entities, old, old + shared))
            right = iter(_borrow_rows(after.entities, new, new + shared))
            a, b = next(left), next(right)
            offset = ai = bi = 0
            while offset < shared:
                n = min(a.row_count - ai, b.row_count - bi)
                different.extend(offset + i for i in _different_positions(a._slice(ai, ai + n), b._slice(bi, bi + n)))
                offset += n
                ai += n
                bi += n
                if offset < shared:
                    if ai == a.row_count:
                        a, ai = next(left), 0
                    if bi == b.row_count:
                        b, bi = next(right), 0
        for i in (*different, *range(shared, old_count)):
            old_rows.append(old + i)
            old_positions.append((slot, i))
        for i in (*different, *range(shared, new_count)):
            new_rows.append(new + i)
            new_positions.append((slot, i))
    return ObservedSectionRows(
        tuple(old_rows), tuple(new_rows),
        np.asarray(old_positions, dtype=np.uint32).reshape(-1, 2),
        np.asarray(new_positions, dtype=np.uint32).reshape(-1, 2),
    )


_HISTORY = Struct("=7q")  # Rust HistoryStep


@dataclass(frozen=True, slots=True, eq=False)
class RecipeStep:
    decision: DecisionRecipes
    command_ordinal: int
    selection: RecipeSelection
    targets: RecipeTargets
    prepared: PreparedRecipeDecision | None = None
    _: KW_ONLY
    after: DecisionRecipes
    choice_prefixes: tuple[ScoredChoicePrefix, ...] = ()
    character: str | None = None

    selection_override: RecipeSelection = None

    @property
    def settled_selection(self) -> RecipeSelection:
        """Behavior logP uses selection. History and successor supervision use the executed order."""
        return self.selection if self.selection_override is None else self.selection_override

    planning: bytes = field(init=False, repr=False, compare=False)
    observed: ObservedSectionRows = field(init=False, repr=False)
    history_csr: RecipeRows | None = field(init=False, repr=False, compare=False)
    history_after: RecipeRowGroup = field(init=False, repr=False)
    history_before: RecipeRowGroup = field(init=False, repr=False)
    history_record: bytes = field(init=False, repr=False)
    history_action: ActionRoutes | None = field(default=None, repr=False, compare=False)
    scene: SceneLayout = field(init=False, repr=False)
    encoding: SceneEncoding = field(init=False, repr=False)
    after_scene: SceneLayout = field(init=False, repr=False)
    target_encoding: SceneEncoding | None = field(init=False, repr=False)
    target_recipes: RecipeRowGroup | None = field(init=False, repr=False)
    visible_before_rows: tuple[int, ...] = field(init=False, repr=False)
    visible_target_rows: tuple[int, ...] = field(init=False, repr=False)
    visible_removed_rows: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        routes = self.decision.routes
        assert routes is not None
        if self.character is None and self.prepared is not None and self.prepared.character is not None:
            object.__setattr__(self, "character", self.prepared.character)
        scene = self.prepared.scene if self.prepared is not None else scene_layout(self.decision)
        encoding = self.prepared.encoding if self.prepared is not None else scene.actor_encoding()
        native_obs = self.after.native_observed
        has_root_choice = routes.choice is not None
        if (
            self.targets._from_native
            and native_obs is not None
            and native_obs[0] == self.decision.revision
            and scene._native is not None
        ):
            from autospire.engine.native_settle import settle_step as native_settle_step

            choice = routes.choice
            if choice is None and self.command_ordinal < len(routes.actions):
                # Native action routes never attach a choice on _Actions; check choice only for non-native.
                choice = None
            settled = self.settled_selection
            picks = tuple(choice.rows[pick] for pick in settled) if settled and choice is not None else ()
            ordered_multi = choice is not None and choice.ordered and choice.maximum > 1
            control = -1 if choice is None else CANCEL_CONTROL if self.selection is None else SUBMIT_CONTROL
            fused = native_settle_step(
                self, scene, encoding, picks, has_root_choice, choice is not None, ordered_multi, control,
            )
            if fused is not None:
                (
                    after_scene, target_encoding, target_recipes,
                    visible_before_rows, visible_target_rows, visible_removed_rows,
                    before_rows, after_rows, history_csr, history_record, planning,
                ) = fused
                object.__setattr__(self, "scene", scene)
                object.__setattr__(self, "encoding", encoding)
                object.__setattr__(self, "after_scene", after_scene)
                object.__setattr__(self, "target_encoding", target_encoding)
                object.__setattr__(self, "target_recipes", target_recipes)
                object.__setattr__(self, "visible_before_rows", visible_before_rows)
                object.__setattr__(self, "visible_target_rows", visible_target_rows)
                object.__setattr__(self, "visible_removed_rows", visible_removed_rows)
                object.__setattr__(self, "history_csr", history_csr)
                object.__setattr__(self, "observed", native_obs[1])
                object.__setattr__(self, "history_after", after_rows)
                object.__setattr__(self, "history_before", before_rows)
                object.__setattr__(self, "history_record", history_record)
                object.__setattr__(self, "planning", planning)
                return

        action = self.action
        operands = (() if action is None else
                    tuple(int(operand.value) for operand in action.operands if operand.kind == "row"))
        choice = routes.choice if action is None else action.choice
        settled = self.settled_selection
        picks = tuple(choice.rows[pick] for pick in settled) if settled and choice is not None else ()
        after_scene = scene_layout(self.after, noncombat_map_depth=scene.noncombat_map_depth)
        b_full = scene.retained is None
        a_full = after_scene.retained is None
        b_pos = scene.positions
        a_pos = after_scene.positions
        if b_full and a_full:
            visible_before_rows = self.targets.before_rows
            visible_target_rows = self.targets.target_rows
            visible_removed_rows = self.targets.removed_rows
        else:
            visible_pairs = tuple(
                (before_row, target_row)
                for before_row, target_row in zip(self.targets.before_rows, self.targets.target_rows, strict=True)
                if (b_full or b_pos[before_row] >= 0) and (a_full or a_pos[target_row] >= 0)
            )
            visible_before_rows = tuple(before_row for before_row, _ in visible_pairs)
            visible_target_rows = tuple(target_row for _, target_row in visible_pairs)
            visible_removed_rows = (
                self.targets.removed_rows if b_full
                else tuple(row for row in self.targets.removed_rows if b_pos[row] >= 0)
            )
        target_encoding = None
        target_recipes = None
        if visible_target_rows:
            target_encoding = after_scene.target_encoding(visible_target_rows)
            if target_encoding._input_arr is not None:
                from autospire.engine.native_routes import select_rows as native_select_rows

                target_recipes = native_select_rows(self.after, target_encoding._input_arr)
            if target_recipes is None:
                target_recipes = scene_recipe_rows(self.after.entities, target_encoding)
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "encoding", encoding)
        object.__setattr__(self, "after_scene", after_scene)
        object.__setattr__(self, "target_encoding", target_encoding)
        object.__setattr__(self, "target_recipes", target_recipes)
        object.__setattr__(self, "visible_before_rows", visible_before_rows)
        object.__setattr__(self, "visible_target_rows", visible_target_rows)
        object.__setattr__(self, "visible_removed_rows", visible_removed_rows)
        native = self.after.native_observed
        observed = native[1] if native is not None and native[0] == self.decision.revision else _observed_sections(
            self.decision, self.after,
        )
        before = (*operands, *picks, *observed.before, *self.targets.removed_rows)
        if any(not 0 <= row < self.decision.entities.row_count for row in before):
            raise RecipeError("Settled recipe row is outside the prior decision")
        compact = compact_history(self.decision, self.after, before, observed.after)
        history_csr = None
        if compact is None:
            before_rows = selected_rows(self.decision.entities, before)
            after_rows = selected_rows(self.after.entities, observed.after)
        else:
            before_rows, after_rows, history_csr = compact
        object.__setattr__(self, "history_csr", history_csr)
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "history_after", after_rows)
        object.__setattr__(self, "history_before", before_rows)
        control = -1 if choice is None else CANCEL_CONTROL if self.selection is None else SUBMIT_CONTROL
        object.__setattr__(self, "history_record", _HISTORY.pack(
            len(operands), len(picks), choice is not None and choice.ordered and choice.maximum > 1,
            control, len(observed.before), len(observed.after), len(self.targets.removed_rows),
        ))

        object.__setattr__(self, "planning", planning_record(self, action, len(picks)))

    @property
    def history(self) -> HistoryStep:
        operands, picks, ordered, control, old, new, removed = _HISTORY.unpack(self.history_record)
        return HistoryStep(operands, picks, bool(ordered), control, old, new, removed)

    @property
    def history_picks(self) -> int:
        return self.history.picks

    @property
    def has_visible_targets(self) -> bool:
        return bool(self.visible_before_rows or self.visible_removed_rows)

    @property
    def has_choice(self) -> bool:
        return forced_recipe_action(self.decision) is None

    @property
    def action(self) -> RecipeAction | None:
        routes = self.decision.routes
        assert routes is not None
        return routes.actions[self.command_ordinal] if self.command_ordinal < len(routes.actions) else None

"""Compact action routes, sparse observed successors, and settled-step inputs."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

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

if TYPE_CHECKING:
    from .recipe_embedding import PreparedRecipeBatch

type RecipeChoiceToken = int | Literal["cancel", "submit"]
type RecipeSelection = tuple[int, ...] | None
type ScoredChoicePrefix = tuple[tuple[int, ...], tuple[RecipeChoiceToken, ...], RecipeChoiceToken]


def _successors(choice: RecipeChoice, picks: Sequence[int]) -> tuple[RecipeChoiceToken, ...]:
    count = len(picks)
    tokens: list[RecipeChoiceToken] = []
    if count == 0 and choice.cancelable:
        tokens.append("cancel")
    if count >= choice.minimum:
        tokens.append("submit")
    if count == choice.maximum:
        return tuple(tokens)

    needed = max(1, choice.minimum - count)
    size = len(choice.rows)
    if not choice.ordered:
        start = picks[-1] + int(not choice.allow_repeated) if picks else 0
        stop = size if choice.allow_repeated else size - needed + 1
        tokens.extend(range(start, stop))
        return tuple(tokens)

    used = set() if choice.allow_repeated else set(picks)
    available = [index for index in range(size) if index not in used]
    ranks = choice.order_groups
    if ranks:
        if picks:
            available = [index for index in available if ranks[index] >= ranks[picks[-1]]]
        if not choice.allow_repeated and needed > 1:
            # A viable prefix needs at least `needed` unused positions at its rank or higher.
            cutoff = sorted((ranks[index] for index in available), reverse=True)[needed - 1]
            available = [index for index in available if ranks[index] <= cutoff]
    tokens.extend(available)
    return tuple(tokens)


def _selected_steps(
    choice: RecipeChoice, selection: RecipeSelection,
) -> Iterator[tuple[tuple[RecipeChoiceToken, ...], RecipeChoiceToken]]:
    steps: tuple[RecipeChoiceToken, ...] = ("cancel",) if selection is None else (*selection, "submit")
    picks: list[int] = []
    for token in steps:
        legal = _successors(choice, picks)
        if token not in legal:
            raise RecipeError("Recipe selection is outside the legal action prefix")
        yield legal, token
        if isinstance(token, int):
            picks.append(token)


def scored_choice_prefixes(choice: RecipeChoice | None, selection: RecipeSelection) -> Iterator[ScoredChoicePrefix]:
    if choice is None:
        if selection is not None:
            raise RecipeError("Finite recipe route does not accept a selection")
        return
    for count, (legal, token) in enumerate(_selected_steps(choice, selection)):
        if len(legal) > 1:
            yield (selection or ())[:count], legal, token


def forced_recipe_action(decision: DecisionRecipes) -> tuple[int, RecipeSelection] | None:
    routes = decision.routes
    if routes is None or len(routes.actions) + int(routes.choice is not None) != 1:
        return None
    choice = routes.actions[0].choice if routes.actions else routes.choice
    if choice is None:
        return 0, None
    picks: list[int] = []
    while True:
        legal = _successors(choice, picks)
        if len(legal) != 1:
            return None
        token = legal[0]
        if not isinstance(token, int):
            return 0, None if token == "cancel" else tuple(picks)
        picks.append(token)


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


@dataclass(frozen=True, slots=True, eq=False)
class RecipeTargets:
    before_rows: tuple[int, ...]
    after: RecipeRowGroup
    target_rows: tuple[int, ...]
    removed_rows: tuple[int, ...] = ()
    sparse_after: RecipeRowGroup = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.before_rows) != len(self.target_rows) or any(
            not 0 <= row < self.after.row_count for row in self.target_rows
        ):
            raise RecipeError("Invalid successor target row alignment")
        object.__setattr__(self, "sparse_after", selected_rows(self.after, self.target_rows))

    def __len__(self) -> int:
        return len(self.before_rows) + len(self.removed_rows)


@dataclass(frozen=True, slots=True)
class OperandRoutes:
    owners: tuple[int, ...]
    roles: tuple[int, ...]
    values: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ActionRoutes:
    operations: tuple[int, ...]
    row: OperandRoutes
    scalar: OperandRoutes
    category: OperandRoutes


@dataclass(frozen=True, slots=True)
class RelationRoutes:
    sources: tuple[int, ...]
    targets: tuple[int, ...]
    kinds: tuple[int, ...]
    positions: tuple[int, ...]
    source_offsets: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PolicySceneRows:
    kept: tuple[int, ...]
    pooled: tuple[int, ...]
    offsets: tuple[int, ...]
    inverse_counts: tuple[float, ...]
    positions: tuple[int, ...]

    @property
    def row_count(self) -> int:
        return len(self.kept) + len(self.inverse_counts)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecipeDecision:
    decision: DecisionRecipes
    entities: PreparedRecipeBatch
    actions: ActionRoutes
    choices: tuple[RecipeChoice | None, ...]
    relations: RelationRoutes | None
    policy_scene: PolicySceneRows | None


def policy_scene_rows(decision: DecisionRecipes) -> PolicySceneRows | None:
    sections = _sections(decision)
    if "combat" not in sections:
        return None
    piles = [(start, count) for name, (start, count) in sections.items() if name in ("deck", "draw", "discard", "exhaust")]
    if not piles:
        return None
    routes = decision.routes
    assert routes is not None
    addressed = {int(operand.value) for action in routes.actions for operand in action.operands if operand.kind == "row"}
    for choice in (routes.choice, *(action.choice for action in routes.actions)):
        if choice is not None:
            addressed.update(choice.rows)
    pile_by_row = {row: index for index, (start, count) in enumerate(piles)
                   for row in range(start, start + count) if row not in addressed}
    if not pile_by_row:
        return None
    details = {row for name, (start, count) in sections.items()
               if name in ("upgrade_previews", "card_effects", "target_damage", "parameters")
               for row in range(start, start + count) if row not in addressed}
    owners: dict[int, list[int]] = {}
    for edge in decision.relations:
        if (edge.target in details
                and edge.kind in ("upgrade_preview", "enchantment", "affliction", "target_damage", "parameter")):
            owners.setdefault(edge.target, []).append(edge.source)
    # Native detail rows follow their owners. A row shared with a core entity
    # or across piles keeps its own token.
    for row, parents in sorted(owners.items()):
        if (pile := pile_by_row.get(parents[0])) is not None and all(pile_by_row.get(parent) == pile for parent in parents[1:]):
            pile_by_row[row] = pile
    by_pile: list[list[int]] = [[] for _ in piles]
    for row, pile in pile_by_row.items():
        by_pile[pile].append(row)
    groups = [group for group in by_pile if len(group) > 1]
    if not groups:
        return None
    group_for_row = {row: i for i, group in enumerate(groups) for row in group}
    kept = tuple(row for row in range(decision.entities.row_count) if row not in group_for_row)
    positions = [0] * decision.entities.row_count
    for i, row in enumerate(kept):
        positions[row] = i
    for row, group_index in group_for_row.items():
        positions[row] = len(kept) + group_index
    counts = tuple(map(len, groups))
    return PolicySceneRows(kept, tuple(group_for_row), tuple(accumulate(counts, initial=0)),
                           tuple(1 / count for count in counts), tuple(positions))


@dataclass(frozen=True, slots=True)
class ObservedSectionRows:
    before: tuple[int, ...]
    after: tuple[int, ...]
    # A slot identifies the same published block on both sides of this transition.
    before_positions: tuple[tuple[int, int], ...]
    after_positions: tuple[tuple[int, int], ...]


def _sections(frame: DecisionRecipes) -> dict[str, tuple[int, int]]:
    start = 0
    spans = {}
    for name, count in frame.sections or (("", frame.entities.row_count),):
        spans[name] = (start, count)
        start += count
    return spans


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


def _different_positions(left: RecipeRows, right: RecipeRows) -> Sequence[int]:
    if left is right or (_same_window(left.offsets, right.offsets)
                         and _same_window(left.indices, right.indices)
                         and _same_window(left.coefficients, right.coefficients)
                         and _same_window(left.coefficient_positions, right.coefficient_positions)):
        return ()
    if left.row_count == 1:
        if not np.array_equal(left.indices, right.indices):
            return (0,)
        if left.coefficients is None and right.coefficients is None:
            return ()
        return () if np.array_equal(_coefficient_values(left), _coefficient_values(right)) else (0,)
    # A different term count changes the row layout. Compare the remaining equal-length
    # spans in their respective CSR coordinate systems, without inventing an instance join.
    sizes = np.diff(left.offsets)
    lengths_changed = np.flatnonzero(sizes != np.diff(right.offsets))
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
    if left.coefficients is not None or right.coefficients is not None:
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
    return ObservedSectionRows(tuple(old_rows), tuple(new_rows), tuple(old_positions), tuple(new_positions))


@dataclass(frozen=True, slots=True, eq=False)
class RecipeStep:
    decision: DecisionRecipes
    command_ordinal: int
    selection: RecipeSelection
    targets: RecipeTargets
    prepared: PreparedRecipeDecision | None = None
    after: DecisionRecipes | None = None

    observed: ObservedSectionRows | None = field(init=False, repr=False)
    history_after: RecipeRowGroup = field(init=False, repr=False)
    history_before: RecipeRowGroup = field(init=False, repr=False)
    history_operand_rows: int = field(init=False, repr=False)
    history_picks: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        routes = self.decision.routes
        assert routes is not None
        action = self.action
        operands = (() if action is None else
                    tuple(int(operand.value) for operand in action.operands if operand.kind == "row"))
        choice = routes.choice if action is None else action.choice
        picks = tuple(choice.rows[pick] for pick in self.selection) if self.selection and choice is not None else ()
        observed = _observed_sections(self.decision, self.after) if self.after is not None else None
        if observed is None:
            before = (*operands, *picks, *self.targets.before_rows, *self.targets.removed_rows)
            after_rows = self.targets.sparse_after
        else:
            assert self.after is not None
            before = (*operands, *picks, *observed.before, *self.targets.removed_rows)
            after_rows = selected_rows(self.after.entities, observed.after)
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "history_after", after_rows)
        if any(not 0 <= row < self.decision.entities.row_count for row in before):
            raise RecipeError("Settled recipe row is outside the prior decision")
        object.__setattr__(self, "history_before", selected_rows(self.decision.entities, before))
        object.__setattr__(self, "history_operand_rows", len(operands))
        object.__setattr__(self, "history_picks", len(picks))

    @property
    def space(self) -> RecipeStep:
        return self

    @property
    def has_choice(self) -> bool:
        return forced_recipe_action(self.decision) is None

    @property
    def action(self) -> RecipeAction | None:
        routes = self.decision.routes
        assert routes is not None
        return routes.actions[self.command_ordinal] if self.command_ordinal < len(routes.actions) else None

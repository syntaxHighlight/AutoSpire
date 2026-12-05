"""Plan compact combat state while preserving native decision row addresses."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from autospire.recipes import DecisionRecipes, RecipeRelation

PILE_SECTIONS = ("deck", "draw", "discard", "exhaust")
PILE_QUERIES = 2
COMBAT_FOLD_KINDS = (
    "affliction", "boss", "enchantment", "enchantment_preview", "held_card", "hover_card", "intent", "orb",
    "parameter", "potion", "power", "relic", "transform_preview", "unupgraded_preview", "upgrade_preview",
)
_INVENTORY_AND_ACTOR_DETAILS = frozenset(("boss", "intent", "orb", "potion", "power", "relic"))
_PREVIEW_EDGES = frozenset(("preview_target", "target_damage", "target_highlight"))
_FOLD_KINDS = frozenset(COMBAT_FOLD_KINDS)


@dataclass(frozen=True, slots=True)
class SceneEncoding:
    row_count: int
    input_rows: tuple[int, ...] | None
    output_rows: tuple[int, ...] | None
    piles: tuple[range | None, ...]
    folds: tuple[tuple[RecipeRelation, ...], ...]
    relations: tuple[RecipeRelation, ...]

    def input_position(self, row: int) -> int:
        return row if self.input_rows is None else bisect_left(self.input_rows, row)

    def pile_positions(self, piles: tuple[int, ...]) -> tuple[int, ...]:
        assert self.output_rows is not None
        return _pile_positions(len(self.output_rows), piles)

    @property
    def message_count(self) -> int:
        return len(self.relations) + sum(map(len, self.folds))

    @property
    def populated_piles(self) -> int:
        return sum(bool(rows) for rows in self.piles)

    @property
    def longest_pile(self) -> int:
        return max((len(rows) for rows in self.piles if rows is not None), default=0)


def _pile_positions(first: int, piles: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(first + PILE_QUERIES * pile + query for pile in piles for query in range(PILE_QUERIES))


@dataclass(frozen=True, slots=True)
class SceneLayout:
    row_count: int
    retained: tuple[int, ...] | None
    positions: tuple[int, ...]
    combat_row: int | None
    piles: tuple[range | None, ...]
    folds: tuple[tuple[RecipeRelation, ...], ...]
    relations: tuple[RecipeRelation, ...]
    action_rows: frozenset[int] = frozenset()

    @property
    def token_count(self) -> int:
        return self.row_count if self.retained is None else len(self.retained) + PILE_QUERIES * len(self.piles)

    def row_position(self, row: int) -> int:
        return row if self.retained is None else self.positions[row]

    def pile_positions(self, piles: tuple[int, ...]) -> tuple[int, ...]:
        assert self.retained is not None
        return _pile_positions(len(self.retained), piles)

    def actor_encoding(self) -> SceneEncoding:
        if self.retained is None:
            return SceneEncoding(self.row_count, None, None, (), (), self.relations)
        return self._encoding(self.retained, range(len(self.piles)), self.action_rows)

    def target_encoding(self, rows: tuple[int, ...], piles: tuple[int, ...]) -> SceneEncoding:
        assert all(self.row_position(row) >= 0 for row in rows)
        return self._encoding(rows, piles)

    def _encoding(
        self, output_rows: tuple[int, ...], active_piles: Sequence[int], action_rows: frozenset[int] = frozenset(),
    ) -> SceneEncoding:
        piles = tuple(rows if pile in active_piles else None for pile, rows in enumerate(self.piles))
        readouts = set(output_rows) | action_rows
        for rows in piles:
            if rows:
                readouts.update(rows)
        # Relations read the pre-message rows, so only one relation hop is
        # needed. A folded child can itself depend on deeper folded children.
        relations = tuple(edge for edge in self.relations if edge.source in readouts)
        inputs = readouts | {edge.target for edge in relations}
        folds = []
        for level in reversed(self.folds):
            needed = tuple(edge for edge in level if edge.source in inputs)
            inputs.update(edge.target for edge in needed)
            if needed:
                folds.append(needed)

        input_rows = tuple(sorted(inputs)) if len(inputs) < self.row_count else None
        if input_rows is None:
            return SceneEncoding(self.row_count, None, output_rows, piles, tuple(reversed(folds)), relations)
        positions = {row: index for index, row in enumerate(input_rows)}

        def remap(edge: RecipeRelation) -> RecipeRelation:
            return RecipeRelation(positions[edge.source], positions[edge.target], edge.kind, edge.position)

        mapped_piles = tuple(range(positions[rows.start], positions[rows.start] + len(rows)) if rows else rows
                             for rows in piles)
        return SceneEncoding(
            len(input_rows), input_rows, tuple(map(positions.__getitem__, output_rows)), mapped_piles,
            tuple(tuple(map(remap, edges)) for edges in reversed(folds)), tuple(map(remap, relations)),
        )


def scene_layout(decision: DecisionRecipes) -> SceneLayout:
    row_count = decision.entities.row_count
    start = 0
    sections: dict[str, range] = {}
    for name, count in decision.sections:
        sections[name] = range(start, start + count)
        start += count
    combat = sections.get("combat")
    relations = sorted(decision.relations, key=lambda edge: edge.source)
    if not combat:
        return SceneLayout(row_count, None, (), None, (), (), tuple(relations))

    routes = decision.routes
    operands: set[int] = set()
    preview_operands: set[int] = set()
    if routes is not None:
        choices = [routes.choice]
        for action in routes.actions:
            operands.update(int(arg.value) for arg in action.operands if arg.kind == "row" and arg.role != "target_preview")
            preview_operands.update(int(arg.value) for arg in action.operands if arg.kind == "row" and arg.role == "target_preview")
            choices.append(action.choice)
        operands.update(row for choice in choices if choice is not None for row in choice.rows)

    previews = frozenset(preview_operands
                         | {edge.source for edge in decision.relations if edge.kind == "preview_target"}
                         | {edge.target for edge in decision.relations if edge.kind == "target_damage"})
    piles = tuple(sections.get(name) for name in PILE_SECTIONS)
    map_nodes = sections.get("map_nodes", range(0))
    compressed = {row for rows in (*piles, map_nodes) if rows is not None for row in rows}
    compressed.update(previews)
    incoming: defaultdict[int, list[RecipeRelation]] = defaultdict(list)
    for edge in decision.relations:
        if edge.kind not in _PREVIEW_EDGES and edge.source not in previews and edge.target not in previews:
            incoming[edge.target].append(edge)

    folded = {
        target: edges[0] for target, edges in incoming.items()
        if len(edges) == 1 and target not in compressed and edges[0].source not in map_nodes
        and edges[0].kind in _FOLD_KINDS
        and (target not in operands or edges[0].kind in _INVENTORY_AND_ACTOR_DETAILS)
    }
    bottom_up: defaultdict[int, list[RecipeRelation]] = defaultdict(list)
    levels: dict[int, int] = {}

    def level(target: int) -> int:
        if target in levels:
            return levels[target]
        # Publication uses owner-to-detail edges in an acyclic containment graph.
        children = (edge.target for edge in details[target])
        levels[target] = depth = 1 + max(map(level, children), default=-1)
        return depth

    details: defaultdict[int, list[RecipeRelation]] = defaultdict(list)
    for edge in folded.values():
        details[edge.source].append(edge)
    for target, edge in folded.items():
        bottom_up[level(target)].append(edge)
    compressed.update(folded)
    retained = tuple(row for row in range(row_count) if row not in compressed)
    positions = [-1] * row_count
    for position, row in enumerate(retained):
        positions[row] = position
    # Aliases are self-contained. Their link to a pooled group must never spread
    # that group's chosen candidate details back through unrelated actor keys.
    state_relations = tuple(edge for edge in relations if edge.kind not in _PREVIEW_EDGES
                            and edge.source not in compressed and edge.target not in compressed)
    return SceneLayout(row_count, retained, tuple(positions), combat.start, piles,
                       tuple(tuple(bottom_up[index]) for index in range(len(bottom_up))), state_relations,
                       frozenset(operands | preview_operands))

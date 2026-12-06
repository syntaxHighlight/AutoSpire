"""Plan compact public scenes while preserving native decision row addresses."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import chain

from autospire.recipes import DecisionRecipes, RecipeRelation

PILE_SECTIONS = ("deck", "draw", "discard", "exhaust")
PILE_QUERIES = 2
MAP_QUERIES = 1
_ATTENTION_TILE_ROWS = 32
COMBAT_FOLD_KINDS = (
    "affliction", "boss", "enchantment", "enchantment_preview", "held_card", "hover_card", "intent", "orb",
    "parameter", "potion", "power", "relic", "transform_preview", "unupgraded_preview", "upgrade_preview",
)
_INVENTORY_AND_ACTOR_DETAILS = frozenset(("boss", "intent", "orb", "potion", "power", "relic"))
_PREVIEW_EDGES = frozenset(("preview_target", "target_damage", "target_highlight"))
_FOLD_KINDS = frozenset(COMBAT_FOLD_KINDS)


@dataclass(frozen=True, slots=True)
class MapReadout:
    owner: int
    nodes: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class CompressionWork:
    """Packed Transformer shapes, with each group counted independently."""

    groups: int = 0
    rows: int = 0
    pairs: int = 0
    queries: int = 0
    readout_pairs: int = 0
    longest: int = 0
    max_queries: int = 0
    tiled_pairs: int = 0

    @classmethod
    def from_groups(cls, groups: Iterable[tuple[int, int]]) -> CompressionWork:
        count = rows = pairs = queries = readout_pairs = longest = max_queries = tiled_pairs = 0
        for raw_rows, readouts in groups:
            if not raw_rows:
                continue
            length = raw_rows + readouts
            count += 1
            rows += length
            pairs += length**2
            queries += readouts
            readout_pairs += length * readouts
            longest = max(longest, length)
            max_queries = max(max_queries, readouts)
            tiled_length = (length + _ATTENTION_TILE_ROWS - 1) // _ATTENTION_TILE_ROWS * _ATTENTION_TILE_ROWS
            tiled_pairs += tiled_length**2
        return cls(count, rows, pairs, queries, readout_pairs, longest, max_queries, tiled_pairs)

    def __add__(self, other: CompressionWork) -> CompressionWork:
        if not other.groups:
            return self
        if not self.groups:
            return other
        return CompressionWork(
            self.groups + other.groups, self.rows + other.rows, self.pairs + other.pairs,
            self.queries + other.queries, self.readout_pairs + other.readout_pairs,
            max(self.longest, other.longest), max(self.max_queries, other.max_queries),
            self.tiled_pairs + other.tiled_pairs,
        )


@dataclass(frozen=True, slots=True)
class SceneEncoding:
    row_count: int
    input_rows: tuple[int, ...] | None
    output_rows: tuple[int, ...] | None
    piles: tuple[range | None, ...]
    folds: tuple[tuple[RecipeRelation, ...], ...]
    relations: tuple[RecipeRelation, ...]
    map_reads: tuple[MapReadout, ...] = ()

    def input_position(self, row: int) -> int:
        return row if self.input_rows is None else bisect_left(self.input_rows, row)

    def pile_positions(self, piles: tuple[int, ...]) -> tuple[int, ...]:
        assert self.output_rows is not None
        return _pile_positions(len(self.output_rows), piles)

    @property
    def message_count(self) -> int:
        return len(self.relations) + sum(map(len, self.folds))

    @property
    def compression_work(self) -> CompressionWork:
        return CompressionWork.from_groups(chain(
            ((len(read.nodes), MAP_QUERIES) for read in self.map_reads),
            ((len(rows), PILE_QUERIES) for rows in self.piles if rows is not None),
        ))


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
    map_reads: tuple[MapReadout, ...] = ()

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
        map_reads = tuple(read for read in self.map_reads if read.owner in readouts)
        readouts.update(row for read in map_reads for row, _ in read.nodes)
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
            return SceneEncoding(self.row_count, None, output_rows, piles, tuple(reversed(folds)), relations, map_reads)
        positions = {row: index for index, row in enumerate(input_rows)}

        def remap(edge: RecipeRelation) -> RecipeRelation:
            return RecipeRelation(positions[edge.source], positions[edge.target], edge.kind, edge.position)

        mapped_piles = tuple(range(positions[rows.start], positions[rows.start] + len(rows)) if rows else rows
                             for rows in piles)
        return SceneEncoding(
            len(input_rows), input_rows, tuple(map(positions.__getitem__, output_rows)), mapped_piles,
            tuple(tuple(map(remap, edges)) for edges in reversed(folds)), tuple(map(remap, relations)),
            tuple(MapReadout(positions[read.owner], tuple((positions[row], depth) for row, depth in read.nodes))
                  for read in map_reads),
        )


def _map_reads(
    context: int, nodes: range, origin: int | None, operands: set[int], edges: Sequence[RecipeRelation],
) -> tuple[MapReadout, ...]:
    children: defaultdict[int, list[int]] = defaultdict(list)
    for edge in edges:
        children[edge.source].append(edge.target)

    def reachable_from(source: int) -> list[tuple[int, int]]:
        reachable = [(source, 0)]
        seen = {source}
        # Breadth-first order records the shortest distance through published edges.
        for row, depth in reachable:
            for child in children.get(row, ()):
                if child not in seen:
                    seen.add(child)
                    reachable.append((child, depth + 1))
        return reachable

    context_nodes = tuple((row, 0) for row in nodes) if origin is None else tuple(reachable_from(origin))
    reads = [MapReadout(context, context_nodes)]
    # Score each legal destination from its own forward graph, including jumps.
    for source in sorted(operands.intersection(nodes)):
        reachable = reachable_from(source)
        if len(reachable) > 1:
            reads.append(MapReadout(source, tuple(reachable[1:])))
    return tuple(reads)


def scene_layout(decision: DecisionRecipes) -> SceneLayout:
    row_count = decision.entities.row_count
    start = 0
    sections: dict[str, range] = {}
    for name, count in decision.sections:
        sections[name] = range(start, start + count)
        start += count
    combat = sections.get("combat")
    deck = sections.get("deck")
    map_nodes = sections.get("map_nodes", range(0))
    other_relations: list[RecipeRelation] = []
    map_edges: list[RecipeRelation] = []
    origin = None
    for edge in decision.relations:
        if edge.kind == "map_origin":
            origin = edge.target
        elif edge.kind == "map_child":
            map_edges.append(edge)
        else:
            other_relations.append(edge)
    if not combat and not map_nodes and deck is None:
        ordered = tuple(sorted(chain(other_relations, map_edges), key=lambda edge: edge.source))
        return SceneLayout(row_count, None, (), None, (), (), ordered)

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

    piles = tuple(sections.get(name) for name in PILE_SECTIONS) if combat else (deck,) if deck is not None else ()
    compressed = set(map_nodes)
    compressed.update(row for rows in piles if rows is not None for row in rows)
    relations: Sequence[RecipeRelation] = other_relations
    folds = ()
    if combat:
        relations, folds = _combat_details(relations, compressed, operands, preview_operands)
    elif deck:
        folds = _detail_folds(relations, compressed, operands, owners=deck)
        folded = {edge.target for level in folds for edge in level}
        compressed.update(folded)
        relations = tuple(edge for edge in relations if edge.target not in folded)
    map_reads = ()
    if map_nodes:
        map_reads = _map_reads(sections["context"].start, map_nodes, origin, operands, map_edges)
    ordered = tuple(sorted(chain(relations, map_edges), key=lambda edge: edge.source))
    retained = tuple(row for row in range(row_count) if row not in compressed)
    positions = [-1] * row_count
    for position, row in enumerate(retained):
        positions[row] = position
    return SceneLayout(row_count, retained, tuple(positions), combat.start if combat else None, piles, folds,
                       ordered, frozenset(operands | preview_operands), map_reads)


def _combat_details(
    relations: Sequence[RecipeRelation], compressed: set[int], operands: set[int], preview_operands: set[int],
) -> tuple[tuple[RecipeRelation, ...], tuple[tuple[RecipeRelation, ...], ...]]:
    previews = frozenset(preview_operands
                         | {edge.source for edge in relations if edge.kind == "preview_target"}
                         | {edge.target for edge in relations if edge.kind == "target_damage"})
    compressed.update(previews)
    relations = tuple(edge for edge in relations if edge.kind not in _PREVIEW_EDGES
                      and edge.source not in previews and edge.target not in previews)
    folds = _detail_folds(relations, compressed, operands)
    compressed.update(edge.target for level in folds for edge in level)
    # Aliases are self-contained. Their link to a pooled group must never spread
    # that group's chosen candidate details back through unrelated actor keys.
    return tuple(edge for edge in relations if edge.source not in compressed and edge.target not in compressed), folds


def _detail_folds(
    relations: Sequence[RecipeRelation], compressed: set[int], operands: set[int], *, owners: range | None = None,
) -> tuple[tuple[RecipeRelation, ...], ...]:
    incoming: defaultdict[int, list[RecipeRelation]] = defaultdict(list)
    for edge in relations:
        incoming[edge.target].append(edge)

    folded = tuple(
        edges[0] for target, edges in incoming.items()
        if len(edges) == 1 and target not in compressed and edges[0].kind in _FOLD_KINDS
        and (target not in operands or edges[0].kind in _INVENTORY_AND_ACTOR_DETAILS)
    )
    details: defaultdict[int, list[RecipeRelation]] = defaultdict(list)
    for edge in folded:
        details[edge.source].append(edge)
    if owners is not None:
        # Outside combat, fold only details belonging to the pooled deck groups.
        parents = list(owners)
        deck_details = []
        for row in parents:
            for edge in details.get(row, ()):
                parents.append(edge.target)
                deck_details.append(edge)
        folded = tuple(deck_details)

    bottom_up: defaultdict[int, list[RecipeRelation]] = defaultdict(list)
    levels: dict[int, int] = {}

    def level(target: int) -> int:
        if target in levels:
            return levels[target]
        # Publication uses owner-to-detail edges in an acyclic containment graph.
        children = (edge.target for edge in details.get(target, ()))
        levels[target] = depth = 1 + max(map(level, children), default=-1)
        return depth

    for edge in folded:
        bottom_up[level(edge.target)].append(edge)
    return tuple(tuple(bottom_up[index]) for index in range(len(bottom_up)))

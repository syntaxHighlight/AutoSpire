"""Plan scene-scoped visible tokens while preserving native decision row addresses."""

from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.recipes import DecisionRecipes, RecipeRelation

if TYPE_CHECKING:
    from autospire.engine.native_scene import NativeScene

LEAF_FOLD_KINDS = (
    "effect",
    "intent",
    "parameter",
    "previous_intent",
)
OWNER_BIND_KINDS = frozenset((
    "bundle_card", "known_draw_before", "orb", "owner", "pet", "potion",
    "power", "relic", "reward_card", "selected", "target",
))
_LEAF_FOLD_SET = frozenset(LEAF_FOLD_KINDS)
_PREVIEW_EDGES = frozenset(("preview_target", "target_damage"))
_MAP_TRAVEL_HOPS = 3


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
    """Contiguous scene columns for 1-level folds, owner tags, and map hops."""

    fold: tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.float32]] | None
    tag_rows: NDArray[np.int32] | None
    tag_vals: NDArray[np.int32] | None
    max_tag: int
    map_src: NDArray[np.int32] | None
    map_dst: NDArray[np.int32] | None
    map_hops: int


@dataclass(frozen=True, slots=True)
class SceneEncoding:
    row_count: int
    input_rows: Sequence[int] | None
    output_rows: Sequence[int] | None
    folds: Sequence[RecipeRelation]
    owner_tags: Sequence[tuple[int, int]] = ()
    map_edges: Sequence[tuple[int, int]] = ()
    map_hops: int = 0
    _compiled_edges: _CompiledSceneEdges | None = field(default=None, repr=False, compare=False, hash=False)
    _input_arr: NDArray[np.int32] | None = field(default=None, repr=False, compare=False, hash=False)
    _native_graph: tuple[int, NDArray[np.int32], NDArray[np.float32]] | None = field(
        default=None, repr=False, compare=False, hash=False,
    )

    def input_position(self, row: int) -> int:
        return row if self.input_rows is None else bisect_left(self.input_rows, row)

    @property
    def message_count(self) -> int:
        return len(self.folds) + len(self.map_edges) * 2 * self.map_hops


@dataclass(frozen=True, slots=True)
class SceneLayout:
    row_count: int
    retained: Sequence[int] | None
    positions: Sequence[int]
    folds: Sequence[RecipeRelation]
    owner_tags: Sequence[tuple[int, int]] = ()
    map_edges: Sequence[tuple[int, int]] = ()
    map_hops: int = 0
    action_rows: AbstractSet[int] = frozenset()
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH
    _native: NativeScene | None = field(default=None, repr=False, compare=False, hash=False)

    @property
    def token_count(self) -> int:
        return self.row_count if self.retained is None else len(self.retained)

    def row_position(self, row: int) -> int:
        return row if self.retained is None else self.positions[row]

    def actor_encoding(self) -> SceneEncoding:
        if self._native is not None:
            return self._native.actor
        if self.retained is None:
            return SceneEncoding(
                self.row_count, None, None, self.folds,
                self.owner_tags, self.map_edges, self.map_hops,
            )
        return self._encoding(self.retained, self.action_rows)

    def target_encoding(self, rows: tuple[int, ...]) -> SceneEncoding:
        if self._native is not None:
            return self._native.encode(rows)
        assert all(self.row_position(row) >= 0 for row in rows)
        return self._encoding(rows)

    def _encoding(
        self, output_rows: Sequence[int], action_rows: AbstractSet[int] = frozenset(),
    ) -> SceneEncoding:
        inputs = set(output_rows)
        inputs.update(action_rows)

        # Map propagation runs multi-hop message passing.
        # Include the full visible map subgraph whenever any needed input touches it.
        map_nodes_in_edges = {row for edge in self.map_edges for row in edge}
        if self.map_edges and (inputs & map_nodes_in_edges):
            active_map_edges = self.map_edges
            active_map_hops = self.map_hops
            inputs.update(map_nodes_in_edges)
        else:
            active_map_edges = ()
            active_map_hops = 0

        needed_folds = tuple(edge for edge in self.folds if edge.source in inputs)
        inputs.update(edge.target for edge in needed_folds)

        active_tags = tuple((row, tag) for row, tag in self.owner_tags if row in inputs)
        input_rows = tuple(sorted(inputs)) if len(inputs) < self.row_count else None
        if input_rows is None:
            return SceneEncoding(
                self.row_count, None, output_rows, needed_folds,
                active_tags, active_map_edges, active_map_hops,
            )
        positions = {row: index for index, row in enumerate(input_rows)}

        def remap(edge: RecipeRelation) -> RecipeRelation:
            return RecipeRelation(positions[edge.source], positions[edge.target], edge.kind, edge.position)

        return SceneEncoding(
            len(input_rows),
            input_rows,
            tuple(map(positions.__getitem__, output_rows)),
            tuple(map(remap, needed_folds)),
            tuple((positions[row], tag) for row, tag in active_tags),
            tuple((positions[src], positions[dst]) for src, dst in active_map_edges),
            active_map_hops,
        )


def _visible_map_nodes(
    nodes: range, origin: int | None, operands: set[int], edges: Sequence[RecipeRelation],
    *, max_depth: int | None,
) -> set[int]:
    if not nodes:
        return set()
    node_set = set(nodes)
    mandatory = operands & node_set
    if max_depth == 0:
        return set(mandatory)

    children: defaultdict[int, list[int]] = defaultdict(list)
    has_parent: set[int] = set()
    for edge in edges:
        if edge.source in node_set and edge.target in node_set:
            children[edge.source].append(edge.target)
            has_parent.add(edge.target)

    if origin is not None and origin in node_set:
        starts = [origin]
        depth_limit = max_depth
    else:
        roots = [row for row in nodes if row not in has_parent]
        starts = roots if roots else list(nodes)
        # Before entering Floor 1 (`origin is None`), depth 0 is Floor 1 itself,
        # so `max_depth` floors ahead corresponds to depths `0 .. max_depth - 1`.
        depth_limit = None if max_depth is None else max_depth - 1

    visible: set[int] = set(mandatory)
    seen: set[int] = set(starts)
    queue: deque[tuple[int, int]] = deque((row, 0) for row in starts)
    while queue:
        row, depth = queue.popleft()
        visible.add(row)
        if depth_limit is not None and depth >= depth_limit:
            continue
        for child in children.get(row, ()):
            if child not in seen:
                seen.add(child)
                queue.append((child, depth + 1))
    return visible


def _leaf_folds(
    relations: Sequence[RecipeRelation], hidden: set[int], operands: set[int],
    *, active_hidden: frozenset[int] = frozenset(),
) -> tuple[RecipeRelation, ...]:
    incoming: defaultdict[int, list[RecipeRelation]] = defaultdict(list)
    for edge in relations:
        incoming[edge.target].append(edge)

    dead_owners = hidden - active_hidden
    return tuple(
        edge for edge in relations
        if len(incoming[edge.target]) == 1
        and edge.target not in hidden
        and edge.target not in operands
        and edge.source not in dead_owners
        and edge.kind in _LEAF_FOLD_SET
    )


def _owner_tags(relations: Sequence[RecipeRelation]) -> tuple[tuple[int, int], ...]:
    children_by_owner: defaultdict[int, list[int]] = defaultdict(list)
    for edge in relations:
        if edge.kind in OWNER_BIND_KINDS:
            children_by_owner[edge.source].append(edge.target)
    if not children_by_owner:
        return ()
    # Allow an entity that is both a child and an owner (e.g. player -> pet -> power)
    # to carry both its child tag and its owner tag without orphaning either group.
    tags: set[tuple[int, int]] = set()
    for tag_id, owner in enumerate(sorted(children_by_owner)):
        tags.add((owner, tag_id))
        for child in sorted(children_by_owner[owner]):
            tags.add((child, tag_id))
    return tuple(sorted(tags))


def scene_layout(
    decision: DecisionRecipes, *, noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
) -> SceneLayout:
    if decision.native_frame is not None and decision.native_frame.view.owner:
        from autospire.engine.native_scene import native_layout

        return native_layout(decision.native_frame, noncombat_map_depth)
    row_count = decision.entities.row_count
    sections = section_ranges(decision.sections)

    combat = sections.get("combat")
    deck = sections.get("deck")
    map_nodes = sections.get("map_nodes", range(0))
    run_memory = sections.get("run_memory", range(0))

    other_relations: list[RecipeRelation] = []
    map_edges: list[RecipeRelation] = []
    origin: int | None = None
    for edge in decision.relations:
        if edge.kind == "map_origin":
            origin = edge.target
        elif edge.kind == "map_child":
            map_edges.append(edge)
        else:
            other_relations.append(edge)

    routes = decision.routes
    operands: set[int] = set()
    preview_operands: set[int] = set()
    if routes is not None:
        for action in routes.actions:
            operands.update(int(arg.value) for arg in action.operands if arg.kind == "row" and arg.role != "target_preview")
            preview_operands.update(int(arg.value) for arg in action.operands if arg.kind == "row" and arg.role == "target_preview")

    hidden: set[int] = set()
    relations: Sequence[RecipeRelation] = other_relations

    if combat is not None:
        # Combat keeps live piles (hand/draw/discard/exhaust) and hides map_nodes, permanent deck, and run_memory.
        hidden.update(row for row in map_nodes if row not in operands)
        hidden.update(row for row in run_memory if row not in operands)
        if deck is not None:
            hidden.update(row for row in deck if row not in operands)
        previews = frozenset(
            preview_operands
            | {edge.source for edge in relations if edge.kind == "preview_target"}
            | {edge.target for edge in relations if edge.kind == "target_damage"}
        )
        hidden.update(previews)
        relations = tuple(edge for edge in relations if edge.kind not in _PREVIEW_EDGES)
        visible_map_edges: tuple[tuple[int, int], ...] = ()
        map_hops = 0
    elif map_nodes:
        is_map_travel = bool(operands.intersection(map_nodes))
        visible_nodes = _visible_map_nodes(
            map_nodes, origin, operands, map_edges,
            max_depth=None if is_map_travel else noncombat_map_depth,
        )
        hidden.update(row for row in map_nodes if row not in visible_nodes)
        visible_map_edges = tuple(
            (edge.source, edge.target) for edge in map_edges
            if edge.source in visible_nodes and edge.target in visible_nodes
        )
        if visible_map_edges:
            map_hops = _MAP_TRAVEL_HOPS if is_map_travel else min(2, max(1, noncombat_map_depth))
        else:
            map_hops = 0
    else:
        visible_map_edges = ()
        map_hops = 0

    # Drop non-operand rows whose incoming relations all originate from dead hidden owners
    # (for instance, card details belonging exclusively to a deck card hidden in combat).
    if hidden:
        incoming_sources: defaultdict[int, set[int]] = defaultdict(set)
        for edge in relations:
            incoming_sources[edge.target].add(edge.source)
        changed = True
        while changed:
            changed = False
            dead_owners = hidden - preview_operands
            for target, sources in incoming_sources.items():
                if target not in hidden and target not in operands and sources <= dead_owners:
                    hidden.add(target)
                    changed = True

    # Fold pure 1-level leaf attributes across ALL scenes uniformly.
    folds = _leaf_folds(relations, hidden, operands, active_hidden=frozenset(preview_operands))
    hidden.update(edge.target for edge in folds)

    retained_relations = tuple(
        sorted(
            (edge for edge in relations if edge.source not in hidden and edge.target not in hidden),
            key=lambda edge: (edge.source, edge.target),
        )
    )
    owner_tags = _owner_tags(retained_relations)

    if not hidden and not folds and not visible_map_edges:
        return SceneLayout(
            row_count, None, tuple(range(row_count)),
            (), owner_tags, (), 0, frozenset(operands | preview_operands),
            noncombat_map_depth,
        )

    retained = tuple(row for row in range(row_count) if row not in hidden)
    positions = [-1] * row_count
    for position, row in enumerate(retained):
        positions[row] = position
    return SceneLayout(
        row_count, retained, tuple(positions),
        folds, owner_tags, visible_map_edges, map_hops,
        frozenset(operands | preview_operands), noncombat_map_depth,
    )

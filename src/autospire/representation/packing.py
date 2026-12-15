"""Framework-agnostic NumPy packing IR for recipes, scenes, actions, history, and critic."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from itertools import accumulate, chain, groupby
from operator import attrgetter
from typing import NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.critic_inputs import CriticInputs
from autospire.engine import native_batch, native_routes
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeError,
    RecipeRowGroup,
    RecipeRows,
    RecipeUnsignedColumn,
)

from .recipe_steps import (
    ActionRoutes,
    OperandRoutes,
    PreparedRecipeDecision,
    RecipeStep,
    scene_recipe_rows,
    selected_rows,
)
from .scene_layout import SceneEncoding, SceneLayout, scene_layout
from .symbols import CANCEL_CONTROL, SUBMIT_CONTROL

_STATIC_SCENE_BUCKETS = (32, 64, 128, 192, 256, 384, 512)


def scene_capacity(rows: int) -> int:
    """Snap packed scene length to coarse static buckets (<=512) or tile-aligned steps above 512."""
    if rows <= 0:
        return 0
    for bucket in _STATIC_SCENE_BUCKETS:
        if rows <= bucket:
            return bucket
    q_mask = (1 << (rows.bit_length() - 4)) - 1
    return (rows + q_mask) & ~q_mask


def padded_segment_offsets(starts: Sequence[int], segment_count: int) -> NDArray[np.int32]:
    """Pad scene boundary offsets to a power-of-two segment count for stable graph shapes."""
    total_rows = starts[-1]
    segments = 1 << (segment_count - 1).bit_length()
    return np.asarray((*starts, *((total_rows,) * (segments - segment_count))), dtype=np.int32)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecipeBatch:
    row_counts: tuple[int, ...]
    indices: RecipeUnsignedColumn | NDArray[np.int64]
    offsets: RecipeUnsignedColumn | NDArray[np.int64]
    coefficients: NDArray[np.float32] | None

    @property
    def row_count(self) -> int:
        return self.offsets.size - 1

    def as_rows(self) -> RecipeRows:
        # A completed transfer has already widened its wire columns to i64.
        offsets = self.offsets.astype(np.uint32) if self.offsets.dtype == np.int64 else self.offsets
        indices = self.indices.astype(np.uint32) if self.indices.dtype == np.int64 else self.indices
        return RecipeRows(self.row_count, cast(RecipeUnsignedColumn, offsets), cast(RecipeUnsignedColumn, indices), self.coefficients)


def _combine_offsets(parts: Sequence[RecipeRows], row_count: int) -> RecipeUnsignedColumn:
    if len(parts) == 1 and parts[0].offsets[0] == 0:
        return parts[0].offsets
    offsets = np.empty(row_count + 1, dtype=np.uint32)
    offsets[0] = 0
    row = term = 0
    for part in parts:
        count = part.row_count
        end = row + count
        if count == 1:
            term += part.indices.size
            offsets[end] = term
            row = end
            continue
        dest = offsets[row + 1:end + 1]
        delta = term - int(part.offsets[0])
        if delta < 0:
            np.subtract(part.offsets[1:], np.uint32(-delta), out=dest)
        else:
            np.add(part.offsets[1:], np.uint32(delta), out=dest)
        row = end
        term += part.indices.size
    offsets.setflags(write=False)
    return offsets


def _combine_coefficients(groups: Sequence[RecipeRows], item_count: int) -> NDArray[np.float32] | None:
    if len(groups) == 1 and groups[0].coefficient_positions is None:
        return groups[0].coefficients
    if not any(group.coefficients is not None and group.coefficients.size for group in groups):
        return None
    coefficients = np.ones(item_count, dtype=np.float32)
    start = 0
    for group in groups:
        end = start + group.indices.size
        values = group.coefficients
        if values is not None and values.size:
            positions = group.coefficient_positions
            if positions is None:
                coefficients[start:end] = values
            else:
                origin = int(group.offsets[0])
                coefficients[start + (positions - origin if origin else positions)] = values
        start = end
    coefficients.setflags(write=False)
    return coefficients


def prepare_recipe_batch(rows: Sequence[RecipeRowGroup]) -> PreparedRecipeBatch:
    """Lay out recipe row groups consecutively into one immutable CSR batch."""
    row_counts = tuple(group.row_count for group in rows)
    parts = tuple(part for group in rows for part in group.parts if part.row_count)
    active = tuple(part for part in parts if part.indices.size)
    if len(active) > 1 and (packed := native_batch.pack_csr(parts)) is not None:
        return PreparedRecipeBatch(row_counts, *packed)
    offsets = _combine_offsets(parts, sum(row_counts))
    if not active:
        empty = np.frombuffer(b"", dtype=np.uint32)
        return PreparedRecipeBatch(row_counts, empty, offsets, None)

    if len(active) == 1:
        indices = active[0].indices
    else:
        indices = np.concatenate([group.indices for group in active])
        indices.setflags(write=False)
    return PreparedRecipeBatch(row_counts, indices, offsets, _combine_coefficients(active, indices.size))


def concat_prepared_recipe_batches(batches: Sequence[PreparedRecipeBatch]) -> PreparedRecipeBatch:
    """Merge already-prepared CSR batches into one batch without re-slicing raw recipes."""
    if len(batches) == 1:
        return batches[0]
    rows = tuple(batch.as_rows() for batch in batches)
    return prepare_recipe_batch(rows)


def build_action_routes(
    actions: Sequence[RecipeAction | None],
    *,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    category_ids: Mapping[str, int],
    settled_rows: Sequence[int] = (),
    scene: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    rank_travel: bool = True,
) -> ActionRoutes:
    """Translate legal or settled RecipeActions into dense index routes."""
    operands: defaultdict[str, list[tuple[int, int, int]]] = defaultdict(list)
    travel: list[tuple[int, int, int]] = []
    operations: list[int] = []
    for owner, action in enumerate(actions):
        if action is None:
            operations.append(len(operation_ids))
            continue
        operations.append(operation_ids[action.operation])
        row = settled_rows[owner] if settled_rows else 0
        should_rank_travel = rank_travel and encoding is not None and action.operation == "travel"
        if should_rank_travel:
            coordinates = {operand.role: int(operand.value) for operand in action.operands if operand.kind == "scalar"}
            travel.append((coordinates["row"], coordinates["col"], owner))
        for operand in action.operands:
            if should_rank_travel and operand.role == "col":
                continue
            if operand.kind == "category":
                operands["category"].append((owner, role_ids[operand.role], category_ids[str(operand.value)]))
            elif operand.kind == "row" and settled_rows:
                operands["row"].append((owner, role_ids[operand.role], row))
                row += 1
            elif operand.kind == "row" and scene is not None and encoding is not None:
                native = int(operand.value)
                scene_pos = scene.row_position(native)
                if scene_pos >= 0:
                    operands["row"].append((owner, role_ids[operand.role], scene_pos))
                else:
                    operands["preview"].append((owner, role_ids[operand.role], encoding.input_position(native)))
            else:
                operands[operand.kind].append((owner, role_ids[operand.role], int(operand.value)))

    for _, floor in groupby(sorted(travel), key=lambda candidate: candidate[0]):
        operands["position"].extend((owner, role_ids["col"], rank) for rank, (_, _, owner) in enumerate(floor))

    def route(kind: str) -> OperandRoutes:
        rows = operands[kind]
        if not rows:
            return OperandRoutes((), (), ())
        owners, roles, values = zip(*rows, strict=True)
        return OperandRoutes(owners, roles, values)

    return ActionRoutes(
        tuple(operations), route("row"), route("scalar"), route("category"), route("position"), route("preview"),
    )


def prepare_decision(
    decision: DecisionRecipes,
    *,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    category_ids: Mapping[str, int],
    layout: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    character: str | None = None,
) -> PreparedRecipeDecision:
    """Build the pure-NumPy prepared representation for a single decision."""
    routes = decision.routes
    if routes is None or not (routes.actions or routes.choice is not None):
        raise RecipeError("Decision recipes do not contain legal action routes")
    choices = ((None,) * len(routes.actions) if decision.native_frame is not None
               else tuple(action.choice for action in routes.actions))
    if routes.choice is not None:
        choices = (*choices, routes.choice)
    scene = layout or scene_layout(decision, noncombat_map_depth=noncombat_map_depth)
    encoding = encoding or scene.actor_encoding()
    actions = native_routes.action_routes(decision, operation_ids, role_ids, scene, encoding) or build_action_routes(
        (*routes.actions, None) if routes.choice is not None else routes.actions,
        operation_ids=operation_ids, role_ids=role_ids, category_ids=category_ids,
        scene=scene, encoding=encoding,
    )
    if encoding.input_rows is None and isinstance(decision.entities, RecipeRows) and decision.entities.coefficient_positions is None:
        rows = decision.entities
        entities = PreparedRecipeBatch((rows.row_count,), rows.indices, rows.offsets, rows.coefficients)
    elif encoding._input_arr is not None and (selected := native_routes.select_rows(decision, encoding._input_arr)) is not None:
        entities = PreparedRecipeBatch(
            (selected.row_count,), selected.indices, selected.offsets, selected.coefficients,
        )
    else:
        entities = prepare_recipe_batch((scene_recipe_rows(decision.entities, encoding),))
    symbols = operation_ids, role_ids, category_ids
    return PreparedRecipeDecision(decision, entities, actions, choices, scene, encoding, symbols, character)


def settled_action(prepared: PreparedRecipeDecision, ordinal: int) -> ActionRoutes:
    """Settled row operands index the compact before rows, including preview operands."""
    domain = prepared.decision.routes
    assert domain is not None
    operations, roles, categories = prepared.symbol_ids
    if native := native_routes.action_routes(prepared.decision, operations, roles, ordinal=ordinal):
        return native
    action = domain.actions[ordinal] if ordinal < len(domain.actions) else None
    return build_action_routes(
        (action,), operation_ids=operations, role_ids=roles, category_ids=categories, settled_rows=(0,),
    )


@dataclass(frozen=True, slots=True, eq=False)
class PackedScenePlan:
    gather: NDArray[np.int32]
    starts: tuple[int, ...]
    offsets: NDArray[np.int32]
    capacity: int
    output_spans: tuple[tuple[int, int], ...]
    character_slices: tuple[tuple[str, int, int], ...]


def plan_scene_gather(
    layouts: Sequence[SceneEncoding],
    key_starts: Sequence[int],
    slot_count: int,
    *,
    characters: Sequence[str] | None = None,
) -> PackedScenePlan:
    """Compute gather indices, segment starts, and character slices for a packed scene batch."""
    readout_offset = 1
    entity_offset = readout_offset + len(layouts) * slot_count
    spans: list[native_batch.SceneSpan] = []
    starts = [0]
    output_spans: list[tuple[int, int]] = [(0, 0)] * len(layouts)
    character_slices: list[tuple[str, int, int]] = []

    if characters is not None:
        by_char: dict[str, list[int]] = {}
        for index, char_name in enumerate(characters):
            by_char.setdefault(char_name, []).append(index)
        groups: Sequence[tuple[str | None, Sequence[int]]] = tuple(by_char.items())
    else:
        groups = ((None, range(len(layouts))),)

    for char_name, indices in groups:
        slice_start = starts[-1]
        for i in indices:
            layout = layouts[i]
            readout = readout_offset + i * slot_count
            start = entity_offset + key_starts[i]
            stop = entity_offset + key_starts[i + 1]
            spans.append((readout, start, stop, layout.output_rows))
            scene_len = 1 + slot_count + (stop - start if layout.output_rows is None else len(layout.output_rows))
            scene_start = starts[-1]
            scene_stop = scene_start + scene_len
            starts.append(scene_stop)
            output_spans[i] = (scene_start, scene_stop)
        if char_name is not None:
            character_slices.append((char_name, slice_start, starts[-1]))

    rows = starts[-1]
    return PackedScenePlan(
        gather=native_batch.scene_gather(spans, slot_count, rows),
        starts=tuple(starts),
        offsets=padded_segment_offsets(starts, len(layouts)),
        capacity=scene_capacity(rows),
        output_spans=tuple(output_spans),
        character_slices=tuple(character_slices),
    )


@dataclass(frozen=True, slots=True, eq=False)
class PackedActionBatch:
    root_starts: tuple[int, ...]
    root_owners: NDArray[np.int32]
    output_starts: NDArray[np.int32]
    routes: ActionRoutes


def pack_decision_actions(
    items: Sequence[PreparedRecipeDecision],
    key_spans: Sequence[tuple[int, int]],
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> PackedActionBatch:
    """Flatten root action routes across a batch into global buffer indices."""
    counts = tuple(len(item.actions.operations) for item in items)
    root_starts = tuple(accumulate(counts, initial=0))
    routes = _pack_routes([item.actions for item in items], root_starts, key_spans, output_spans, entity_offset)
    root_owners = np.repeat(np.arange(len(items), dtype=np.int32), counts)
    output_starts = np.asarray([span[0] for span in output_spans], dtype=np.int32)
    root_owners.setflags(write=False)
    output_starts.setflags(write=False)
    return PackedActionBatch(root_starts, root_owners, output_starts, routes)


def _pack_routes(
    items: Sequence[ActionRoutes], root_starts: Sequence[int], key_spans: Sequence[tuple[int, int]],
    output_spans: Sequence[tuple[int, int]], entity_offset: int,
) -> ActionRoutes:
    operations: list[native_batch.Segment] = [(item.operations, 0, -1) for item in items]
    owners: list[native_batch.Segment] = []
    roles: list[native_batch.Segment] = []
    values: list[native_batch.Segment] = []
    sizes = []
    # Keep the transfer order used by _encode_action_routes. All views below
    # share one contiguous buffer, even when policy scenes are reordered.
    for kind in ("row", "preview", "scalar", "category", "position"):
        size = 0
        for i, (item, key, out) in enumerate(zip(items, key_spans, output_spans, strict=True)):
            route: OperandRoutes = getattr(item, kind)
            if not len(route.owners):
                continue
            size += len(route.owners)
            owners.append((route.owners, root_starts[i], root_starts[i + 1]))
            roles.append((route.roles, 0, -1))
            if kind == "row":
                start, stop = out[0] + entity_offset, out[1]
            elif kind == "preview":
                start, stop = key
            else:
                start, stop = 0, -1
            values.append((route.values, start, stop))
        sizes.append(size)
    buffer = native_batch.relocate((*operations, *values, *owners, *roles))
    roots, operands = root_starts[-1], sum(sizes)
    routes = []
    start = roots
    for size in sizes:
        stop = start + size
        routes.append(OperandRoutes(
            buffer[start + operands:stop + operands], buffer[start + 2 * operands:stop + 2 * operands], buffer[start:stop],
        ))
        start = stop
    row, preview, scalar, category, position = routes
    return ActionRoutes(buffer[:roots], row, scalar, category, position, preview, packed=buffer)


@dataclass(frozen=True, slots=True, eq=False)
class PackedSuccessorPlan:
    op_ids: tuple[int, ...]
    row_roles: tuple[int, ...]
    row_base_indices: tuple[int, ...]
    scalar_roles: tuple[int, ...]
    scalar_values: tuple[int, ...]
    cat_roles: tuple[int, ...]
    cat_ids: tuple[int, ...]
    ctrl_ids: tuple[int, ...]
    pick_base_indices: tuple[int, ...]
    pick_ordered_positions: tuple[int, ...]
    max_ordered: int
    starts: tuple[int, ...]
    offsets: NDArray[np.int32]
    gather: NDArray[np.int32]
    capacity: int


def plan_successor_pack(
    base_length: int,
    actor_output_spans: Sequence[tuple[int, int]],
    actor_indices: Sequence[int],
    successor_indices: Sequence[int],
    prepared: Mapping[int, PreparedRecipeDecision],
    steps: Sequence[RecipeStep],
    *,
    entity_offset: int,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    category_ids: Mapping[str, int],
) -> PackedSuccessorPlan:
    """Plan pool layout and gather indices for action-conditioned successor scenes."""
    actor_pos = {idx: pos for pos, idx in enumerate(actor_indices)}
    op_ids: list[int] = []
    row_roles: list[int] = []
    row_base_idx: list[int] = []
    scalar_roles: list[int] = []
    scalar_vals: list[int] = []
    cat_roles: list[int] = []
    cat_ids: list[int] = []
    ctrl_ids: list[int] = []
    pick_base_idx: list[int] = []
    pick_ordered_pos: list[int] = []
    max_ordered = 0

    # Per-decision specs: (base_lo, base_hi, [(kind_code, local_index), ...])
    # kind_code: 1=op, 2=row_op, 3=scalar_op, 4=cat_op, 5=ctrl, 6=pick
    per_dec_specs: list[tuple[int, int, list[tuple[int, int]]]] = []
    succ_starts = [0]
    total_rows = 0

    for idx in successor_indices:
        pos = actor_pos[idx]
        lo, hi = actor_output_spans[pos]
        item = prepared[idx]
        step = steps[idx]
        ordinal = step.command_ordinal
        selection = step.settled_selection
        routes = item.decision.routes
        assert routes is not None
        action = routes.actions[ordinal] if ordinal < len(routes.actions) else None

        extras: list[tuple[int, int]] = []
        op_id = len(operation_ids) if action is None else operation_ids[action.operation]
        extras.append((1, len(op_ids)))
        op_ids.append(op_id)

        if action is not None:
            for operand in action.operands:
                if operand.role == "target_preview":
                    continue
                role_id = role_ids[operand.role]
                if operand.kind == "row":
                    scene_pos = item.scene.row_position(int(operand.value))
                    assert scene_pos >= 0
                    extras.append((2, len(row_roles)))
                    row_roles.append(role_id)
                    row_base_idx.append(lo + entity_offset + scene_pos)
                elif operand.kind == "scalar":
                    extras.append((3, len(scalar_roles)))
                    scalar_roles.append(role_id)
                    scalar_vals.append(int(operand.value))
                else:
                    extras.append((4, len(cat_roles)))
                    cat_roles.append(role_id)
                    cat_ids.append(category_ids[str(operand.value)])

        choice = item.choices[ordinal]
        if choice is not None:
            extras.append((5, len(ctrl_ids)))
            ctrl_ids.append(CANCEL_CONTROL if selection is None else SUBMIT_CONTROL)
            if selection:
                if choice.ordered and len(selection) > max_ordered:
                    max_ordered = len(selection)
                for sel_pos, pick in enumerate(selection):
                    scene_pos = item.scene.row_position(choice.rows[pick])
                    assert scene_pos >= 0
                    extras.append((6, len(pick_base_idx)))
                    pick_base_idx.append(lo + entity_offset + scene_pos)
                    pick_ordered_pos.append(sel_pos if choice.ordered else -1)

        per_dec_specs.append((lo, hi, extras))
        total_rows += (hi - lo) + len(extras)
        succ_starts.append(total_rows)

    pool_offsets: dict[int, int] = {}
    cursor = base_length
    for kind_code, length in (
        (1, len(op_ids)), (2, len(row_roles)), (3, len(scalar_roles)),
        (4, len(cat_roles)), (5, len(ctrl_ids)), (6, len(pick_base_idx)),
    ):
        if length:
            pool_offsets[kind_code] = cursor
            cursor += length
    zero_idx = cursor

    capacity = scene_capacity(total_rows)
    gather = np.full(capacity, zero_idx, dtype=np.int32)
    out_cursor = 0
    for lo, hi, extras in per_dec_specs:
        n_base = hi - lo
        gather[out_cursor:out_cursor + n_base] = np.arange(lo, hi, dtype=np.int32)
        out_cursor += n_base
        for kind_code, local_i in extras:
            gather[out_cursor] = pool_offsets[kind_code] + local_i
            out_cursor += 1

    return PackedSuccessorPlan(
        op_ids=tuple(op_ids),
        row_roles=tuple(row_roles),
        row_base_indices=tuple(row_base_idx),
        scalar_roles=tuple(scalar_roles),
        scalar_values=tuple(scalar_vals),
        cat_roles=tuple(cat_roles),
        cat_ids=tuple(cat_ids),
        ctrl_ids=tuple(ctrl_ids),
        pick_base_indices=tuple(pick_base_idx),
        pick_ordered_positions=tuple(pick_ordered_pos),
        max_ordered=max_ordered,
        starts=tuple(succ_starts),
        offsets=padded_segment_offsets(succ_starts, len(successor_indices)),
        gather=gather,
        capacity=capacity,
    )


class SettledPlan(NamedTuple):
    offsets: tuple[int, ...]
    routes: ActionRoutes
    indices: NDArray[np.int64]
    sizes: native_batch.HistoryColumns[int]
    longest_ordered: int
    pick_counts: NDArray[np.float32] | None
    position_values: NDArray[np.float32] | None
    boundaries: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class PackedSettledBatch:
    batch: PreparedRecipeBatch
    offsets: tuple[int, ...]
    routes: ActionRoutes
    indices: NDArray[np.int64]
    sizes: native_batch.HistoryColumns[int]
    longest_ordered: int
    pick_counts: NDArray[np.float32] | None
    position_values: NDArray[np.float32] | None
    boundaries: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class HistoryRecords:
    """One action descriptor per step, operand triples and disjoint change destinations."""

    indices: NDArray[np.int64]
    sizes: tuple[int, ...]


def history_records(batch: PackedSettledBatch) -> HistoryRecords:
    """Lay out inference records in their final attention spans, with no device scatter reductions."""
    routes = batch.routes
    count = len(routes.operations)
    columns = native_batch.HistoryColumns(*np.split(batch.indices, np.cumsum(batch.sizes[:-1])))
    starts = np.asarray(batch.boundaries, dtype=np.int64) + np.arange(count + 1)
    # action: destination, operation, control, operand start/stop, pick start/count, ordered
    actions = np.zeros((count, 8), dtype=np.int64)
    actions[:, 0] = starts[:-1]
    actions[:, 1] = routes.operations
    actions[:, 2] = -1
    actions[columns.choice_owners, 2] = columns.controls
    if batch.pick_counts is not None:
        actions[:, 6] = batch.pick_counts[:, 0]
        owners_with_picks = np.flatnonzero(actions[:, 6])
        first_pick = np.cumsum(actions[:, 6])[owners_with_picks] - actions[owners_with_picks, 6]
        actions[owners_with_picks, 5] = columns.picked_rows[first_pick]
        if batch.longest_ordered:
            actions[owners_with_picks, 7] = columns.ordered_positions[first_pick] > 0
    # The settled domain uses absolute scalar travel coordinates, not ranked positions.
    parts = routes.row, routes.scalar, routes.category
    assert routes.packed is not None
    values, owners, roles = routes.packed[count:].reshape(3, -1)
    operands = np.empty((len(owners), 3), dtype=np.int64)
    if len(owners):
        actions[:, 4] = np.cumsum(np.bincount(owners, minlength=count))
        actions[1:, 3] = actions[:-1, 4]
        operands[:, 0] = np.repeat(np.arange(3), [len(route.owners) for route in parts])
        operands[:, 1] = roles
        operands[:, 2] = values
        operands = operands[owners.argsort(kind="stable")]

    # Each change owns one projection plus either one position pair or the removal vector.
    slots = np.concatenate((columns.source_slots, columns.after_slots))
    changes = np.full((len(slots), 2), -1, dtype=np.int64)
    changes[:, 0] = np.arange(len(slots)) + np.repeat(np.arange(1, count + 1), np.diff(batch.boundaries))
    changes[columns.position_slots, 1] = np.arange(len(columns.position_slots))
    parts_i64 = (columns.source_rows, columns.after_rows, actions.ravel(), operands.ravel(), changes[slots].ravel())
    return HistoryRecords(np.concatenate(parts_i64), tuple(map(len, parts_i64)))


def _settled_routes(actions: Sequence[ActionRoutes], starts: Sequence[int]) -> ActionRoutes:
    """Each settled root has one operation and its row operands lead its compact span."""
    operations = np.concatenate(list(map(attrgetter("operations"), actions)), dtype=np.int64) if actions else np.empty(0, np.int64)
    values = [operations]
    owners = []
    roles = []
    ends = [len(actions)]
    for kind in ("row", "scalar", "category"):
        local = list(map(attrgetter(kind + ".roles"), actions))
        counts = np.fromiter(map(len, local), dtype=np.int64, count=len(actions))
        size = int(counts.sum())
        ends.append(ends[-1] + size)
        if not size:
            continue
        roles.append(np.concatenate(list(filter(len, local)), dtype=np.int64))
        owners.append(np.repeat(np.arange(len(actions)), counts))
        if kind == "row":
            # Within each owner's compact span row operands always come first.
            values.append(np.arange(size) + np.repeat(np.asarray(starts) + counts - counts.cumsum(), counts))
        else:
            parts = filter(len, map(attrgetter(kind + ".values"), actions))
            values.append(np.concatenate(list(parts), dtype=np.int64))
    buffer = np.concatenate((*values, *owners, *roles))
    buffer.setflags(write=False)
    count = ends[-1] - len(actions)
    row, scalar, category = (
        OperandRoutes(buffer[a + count:b + count], buffer[a + 2 * count:b + 2 * count], buffer[a:b])
        for a, b in zip(ends[:-1], ends[1:], strict=True)
    )
    return ActionRoutes(buffer[:len(actions)], row, scalar, category, OperandRoutes((), (), ()), packed=buffer)


def pack_settled_steps(
    steps: Sequence[RecipeStep],
    *,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    category_ids: Mapping[str, int],
) -> PackedSettledBatch:
    groups = [group for step in steps for group in (step.history_before, step.history_after)]
    plan = plan_settled_steps(
        steps, groups, operation_ids=operation_ids, role_ids=role_ids, category_ids=category_ids,
    )
    return PackedSettledBatch(prepare_recipe_batch(groups), *plan)


def plan_settled_steps(
    steps: Sequence[RecipeStep], groups: Sequence[RecipeRowGroup],
    *, operation_ids: Mapping[str, int], role_ids: Mapping[str, int], category_ids: Mapping[str, int],
) -> SettledPlan:
    """Plan row references before allocating the destination recipe and index columns."""
    offsets = tuple(accumulate(map(attrgetter("row_count"), groups), initial=0))
    actions = list(map(attrgetter("history_action"), steps))
    if None in actions:
        actions = [
            action or build_action_routes(
                (step.action,), operation_ids=operation_ids, role_ids=role_ids, category_ids=category_ids,
                settled_rows=(0,),
            )
            for action, step in zip(actions, steps, strict=True)
        ]
    routes = _settled_routes(actions, offsets[:-1:2])
    descriptors = np.frombuffer(b"".join(map(attrgetter("history_record"), steps)), dtype=np.int64).reshape(-1, 7)
    indices, sizes, longest = native_batch.history_indices(descriptors)
    boundaries = np.empty(len(steps) + 1, dtype=np.int64)
    boundaries[0] = 0
    np.cumsum(descriptors[:, 4:].sum(axis=1), out=boundaries[1:])
    positions = None
    if sizes.position_slots:
        pairs = map(attrgetter("observed.before_positions", "observed.after_positions"), steps)
        positions = np.concatenate(list(chain.from_iterable(pairs)), dtype=np.float32)
        np.log1p(positions, out=positions)
    return SettledPlan(
        offsets=offsets,
        routes=routes,
        indices=indices,
        sizes=sizes,
        longest_ordered=longest,
        pick_counts=descriptors[:, 1:2].astype(np.float32) if sizes.picked_rows else None,
        position_values=positions,
        boundaries=tuple(boundaries.tolist()),
    )


class CriticTokenKind(IntEnum):
    DRAW = 0
    NORMAL_ENCOUNTER = 1
    ELITE_ENCOUNTER = 2
    ENEMY_MOVE = 3
    UNKNOWN_ROOM = 4


def _private_token_count(counts: Sequence[int]) -> int:
    return 2 + sum(count > 0 for count in counts)


def critic_token_count(inputs: CriticInputs) -> int:
    """Count the query, availability, and pooled private tokens in a decision."""
    return _private_token_count(inputs.record_counts)


def critic_private_record_count(inputs: CriticInputs) -> int:
    """Count the records used to build private tokens before attention."""
    return sum(inputs.record_counts)


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticBatch:
    lengths: NDArray[np.int32]
    starts: NDArray[np.int32]
    availability: NDArray[np.float32]
    public_slots: NDArray[np.int32] | None
    history_slots: NDArray[np.int32] | None
    draw_cards: NDArray[np.uint32] | None
    draw_levels: NDArray[np.uint32] | None
    draw_positions: NDArray[np.int32] | None
    encounter_ids: NDArray[np.uint32] | None
    encounter_positions: NDArray[np.int32] | None
    enemy_local_rows: NDArray[np.uint32] | None
    enemy_moves: NDArray[np.uint32] | None
    room_local_rows: NDArray[np.uint32] | None
    room_kinds: NDArray[np.uint8] | None
    private_slots: NDArray[np.int32]
    private_counts: NDArray[np.int32]
    private_kinds: NDArray[np.int32]


def _critic_positions(lengths: NDArray[np.int32]) -> NDArray[np.int32]:
    """Zero-based positions within each nonempty draw or encounter prefix."""
    ends = np.cumsum(lengths, dtype=np.int32)
    return np.arange(ends[-1], dtype=np.int32) - np.repeat(ends - lengths, lengths)


def pack_critic_batch(
    visible_starts: Sequence[int],
    history_count_per_decision: int,
    inputs: Sequence[CriticInputs],
) -> PackedCriticBatch:
    """Assemble pure-NumPy slot and private-record arrays for CriticHead."""
    # The records themselves are ragged views. Collect the views once, then
    # derive every slot and per-record position from the dense count matrix.
    availability: list[tuple[int, ...]] = []
    draw_cards: list[NDArray[np.uint32]] = []
    draw_levels: list[NDArray[np.uint32]] = []
    encounter_ids: list[NDArray[np.uint32]] = []
    enemy_local_rows: list[NDArray[np.uint32]] = []
    enemy_moves: list[NDArray[np.uint32]] = []
    room_local_rows: list[NDArray[np.uint32]] = []
    room_kinds: list[NDArray[np.uint8]] = []
    for entry in inputs:
        draw, moves, rooms = entry.draw_order, entry.enemy_moves, entry.unknown_rooms
        normal, elite = entry.normal_definition_indices, entry.elite_definition_indices
        availability.append((draw is not None, normal is not None, elite is not None,
                             moves is not None, rooms is not None, *entry.record_counts))
        if draw is not None and draw.card_definition_index.size:
            draw_cards.append(draw.card_definition_index)
            draw_levels.append(draw.upgrade_level)
        if normal is not None and normal.size:
            encounter_ids.append(normal)
        if elite is not None and elite.size:
            encounter_ids.append(elite)
        if moves is not None and moves.enemy_row.size:
            enemy_local_rows.append(moves.enemy_row)
            enemy_moves.append(moves.move_index)
        if rooms is not None and rooms.map_node_row.size:
            room_local_rows.append(rooms.map_node_row)
            room_kinds.append(rooms.room_kind)

    features = np.asarray(availability, dtype=np.float32).reshape(-1, 2 * len(CriticTokenKind))
    counts = features[:, len(CriticTokenKind):].astype(np.int32)
    present = counts > 0
    visible = np.asarray(visible_starts, dtype=np.int32)
    public_lengths = np.diff(visible)
    lengths = public_lengths + history_count_per_decision + 2 + present.sum(axis=1, dtype=np.int32)
    starts = np.empty(len(inputs) + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(lengths, out=starts[1:])
    first_public = starts[:-1] + 2
    public = None
    if visible[-1]:
        public = np.arange(visible[-1], dtype=np.int32) + np.repeat(first_public - visible[:-1], public_lengths)
    first_history = first_public + public_lengths
    history = None
    if history_count_per_decision and len(inputs):
        history = (first_history[:, None] + np.arange(history_count_per_decision, dtype=np.int32)).ravel()

    # The Transformer consumes decision-major slots. Private projections consume
    # draw, encounters (normal then elite per decision), enemy and room records.
    decisions, kinds = np.nonzero(present)
    slots = (first_history[:, None] + history_count_per_decision - 1 + np.cumsum(present, axis=1, dtype=np.int32))
    group = np.array([0, 1, 1, 2, 3], dtype=np.int8)[kinds]
    order = np.argsort(group, kind="stable")
    decisions, kinds = decisions[order], kinds[order]
    return PackedCriticBatch(
        lengths=lengths,
        starts=starts,
        availability=features,
        public_slots=public,
        history_slots=history,
        draw_cards=np.concatenate(draw_cards) if draw_cards else None,
        draw_levels=np.concatenate(draw_levels) if draw_levels else None,
        draw_positions=_critic_positions(counts[:, 0]) if draw_cards else None,
        encounter_ids=np.concatenate(encounter_ids) if encounter_ids else None,
        encounter_positions=_critic_positions(counts[:, 1:3].ravel()) if encounter_ids else None,
        enemy_local_rows=np.concatenate(enemy_local_rows) if enemy_local_rows else None,
        enemy_moves=np.concatenate(enemy_moves) if enemy_moves else None,
        room_local_rows=np.concatenate(room_local_rows) if room_local_rows else None,
        room_kinds=np.concatenate(room_kinds) if room_kinds else None,
        private_slots=slots[decisions, kinds],
        private_counts=counts[decisions, kinds],
        private_kinds=kinds.astype(np.int32),
    )


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticAnchors:
    visible_gather: NDArray[np.int32]
    visible_starts: tuple[int, ...]
    enemy_indices: NDArray[np.int32]
    room_order: NDArray[np.int32]
    room_visible_src: NDArray[np.int32]
    room_hidden_batch: PreparedRecipeBatch | None


def plan_critic_anchors(
    steps: Sequence[RecipeStep],
    critic_inputs: Sequence[CriticInputs],
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> PackedCriticAnchors:
    """Plan Actor-H visible gathers and enemy/room anchor lookups in pure NumPy."""
    spans = np.asarray(output_spans, dtype=np.int32).reshape(-1, 2)
    lengths = spans[:, 1] - spans[:, 0] - entity_offset + 1
    starts = np.empty(len(spans) + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(lengths, out=starts[1:])
    # Keep each summary but omit the history slots. Actor expert grouping may
    # permute spans, so gather in original decision order.
    shifts = spans[:, 0] + entity_offset - 1 - starts[:-1]
    gather = np.arange(starts[-1], dtype=np.int32) + np.repeat(shifts, lengths)
    gather[starts[:-1]] = spans[:, 0]
    visible_starts = tuple(starts.tolist())
    enemy_indices: list[int] = []
    room_sources: list[int] = []
    room_hidden_groups: list[RecipeRowGroup] = []
    for i, (step, entry) in enumerate(zip(steps, critic_inputs, strict=True)):
        moves, rooms = entry.enemy_moves, entry.unknown_rooms
        if moves is None and rooms is None:
            continue
        base = visible_starts[i] + 1
        scene = step.scene
        enemy_off = map_off = offset = 0
        for name, size in step.decision.sections:
            if name == "enemies":
                enemy_off = offset
            elif name == "map_nodes":
                map_off = offset
            offset += size
        if moves is not None:
            for row in moves.enemy_row.tolist():
                pos = scene.row_position(enemy_off + row)
                assert pos >= 0
                enemy_indices.append(base + pos)
        if rooms is not None:
            hidden: list[int] = []
            for row in rooms.map_node_row.tolist():
                native_row = map_off + row
                pos = scene.row_position(native_row)
                room_sources.append(base + pos if pos >= 0 else -1)
                if pos < 0:
                    hidden.append(native_row)
            if hidden:
                room_hidden_groups.append(selected_rows(step.decision.entities, tuple(hidden)))

    room_order = np.empty(0, dtype=np.int32)
    sources = np.asarray(room_sources, dtype=np.int32)
    if room_hidden_groups:
        visible_mask = sources >= 0
        sources = sources[visible_mask]
        if sources.size:
            # Restore the input order after concatenating visible and hidden rooms.
            room_order = np.empty(len(room_sources), dtype=np.int32)
            room_order[visible_mask] = np.arange(sources.size, dtype=np.int32)
            room_order[~visible_mask] = np.arange(sources.size, len(room_sources), dtype=np.int32)
    return PackedCriticAnchors(
        visible_gather=gather, visible_starts=visible_starts,
        enemy_indices=np.asarray(enemy_indices, dtype=np.int32),
        room_order=room_order,
        room_visible_src=sources,
        room_hidden_batch=prepare_recipe_batch(room_hidden_groups) if room_hidden_groups else None,
    )

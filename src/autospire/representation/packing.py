"""Framework-agnostic NumPy packing IR for recipes, scenes, actions, history, and critic."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from itertools import accumulate, groupby, repeat

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.critic_inputs import CriticInputs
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
from .scene_layout import SceneEncoding, SceneLayout, scene_layout, section_ranges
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
    indices: RecipeUnsignedColumn
    offsets: RecipeUnsignedColumn
    coefficients: NDArray[np.float32] | None

    @property
    def row_count(self) -> int:
        return self.offsets.size - 1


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
    offsets = _combine_offsets(parts, sum(row_counts))
    active = tuple(part for part in parts if part.indices.size)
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
    rows = tuple(RecipeRows(batch.row_count, batch.offsets, batch.indices, batch.coefficients) for batch in batches)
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
    choices = tuple(action.choice for action in routes.actions)
    if routes.choice is not None:
        choices = (*choices, routes.choice)
    scene = layout or scene_layout(decision, noncombat_map_depth=noncombat_map_depth)
    encoding = encoding or scene.actor_encoding()
    actions = build_action_routes(
        (*routes.actions, None) if routes.choice is not None else routes.actions,
        operation_ids=operation_ids, role_ids=role_ids, category_ids=category_ids,
        scene=scene, encoding=encoding,
    )
    entities = prepare_recipe_batch((scene_recipe_rows(decision.entities, encoding),))
    return PreparedRecipeDecision(decision, entities, actions, choices, scene, encoding, character)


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
    summary_index = np.array([0], dtype=np.int32)
    gather_parts: list[NDArray[np.int32]] = []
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
            gather_parts.append(summary_index)
            r_start = readout_offset + i * slot_count
            gather_parts.append(np.arange(r_start, r_start + slot_count, dtype=np.int32))
            e_start = entity_offset + key_starts[i]
            if layout.output_rows is None:
                e_len = key_starts[i + 1] - key_starts[i]
                gather_parts.append(np.arange(e_start, e_start + e_len, dtype=np.int32))
                scene_len = 1 + slot_count + e_len
            else:
                out_rows = np.asarray(layout.output_rows, dtype=np.int32)
                gather_parts.append(out_rows + e_start)
                scene_len = 1 + slot_count + out_rows.size
            scene_start = starts[-1]
            scene_stop = scene_start + scene_len
            starts.append(scene_stop)
            output_spans[i] = (scene_start, scene_stop)
        if char_name is not None:
            character_slices.append((char_name, slice_start, starts[-1]))

    rows = starts[-1]
    return PackedScenePlan(
        gather=np.concatenate(gather_parts),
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
    root_starts = [0]
    root_owners: list[int] = []
    operation_ids: list[int] = []
    buffers: dict[str, tuple[list[int], list[int], list[int]]] = {
        kind: ([], [], []) for kind in ("row", "preview", "scalar", "category", "position")
    }
    output_starts = [span[0] for span in output_spans]

    def extend(kind: str, route: OperandRoutes, root_start: int, value_start: int = 0) -> None:
        if not route.owners:
            return
        owners, roles, values = buffers[kind]
        owners.extend(root_start + owner for owner in route.owners)
        roles.extend(route.roles)
        values.extend(value_start + value for value in route.values)

    for i, (item, (key_start, _), out_start) in enumerate(zip(items, key_spans, output_starts, strict=True)):
        actions = item.actions
        root_start = root_starts[-1]
        root_starts.append(root_start + len(actions.operations))
        root_owners.extend(repeat(i, len(actions.operations)))
        operation_ids.extend(actions.operations)
        extend("row", actions.row, root_start, out_start + entity_offset)
        extend("preview", actions.preview, root_start, key_start)
        extend("scalar", actions.scalar, root_start)
        extend("category", actions.category, root_start)
        extend("position", actions.position, root_start)

    def freeze(kind: str) -> OperandRoutes:
        owners, roles, values = buffers[kind]
        return OperandRoutes(tuple(owners), tuple(roles), tuple(values))

    return PackedActionBatch(
        root_starts=tuple(root_starts),
        root_owners=np.asarray(root_owners, dtype=np.int32),
        output_starts=np.asarray(output_starts, dtype=np.int32),
        routes=ActionRoutes(
            tuple(operation_ids),
            freeze("row"), freeze("scalar"), freeze("category"), freeze("position"), freeze("preview"),
        ),
    )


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
        selection = step.selection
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


@dataclass(frozen=True, slots=True, eq=False)
class PackedSettledBatch:
    batch: PreparedRecipeBatch
    offsets: tuple[int, ...]
    routes: ActionRoutes
    choice_owners: NDArray[np.int32] | None
    controls: NDArray[np.int32] | None
    picked_rows: NDArray[np.int32] | None
    pick_owners: NDArray[np.int32] | None
    ordered_positions: NDArray[np.int32] | None
    longest_ordered: int
    pick_counts: NDArray[np.float32] | None
    source_rows: NDArray[np.int32] | None
    source_slots: NDArray[np.int32] | None
    after_rows: NDArray[np.int32] | None
    after_slots: NDArray[np.int32] | None
    removed_slots: NDArray[np.int32] | None
    position_values: NDArray[np.float32] | None
    position_slots: NDArray[np.int32] | None
    boundaries: tuple[int, ...]


def pack_settled_steps(
    steps: Sequence[RecipeStep],
    *,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    category_ids: Mapping[str, int],
) -> PackedSettledBatch:
    """Pack settled action and observed-difference indices in pure NumPy."""
    groups = [group for step in steps for group in (step.history_before, step.history_after)]
    batch = prepare_recipe_batch(groups)
    offsets = tuple(accumulate(batch.row_counts, initial=0))
    actions = [step.action for step in steps]
    routes = build_action_routes(
        actions, operation_ids=operation_ids, role_ids=role_ids, category_ids=category_ids,
        settled_rows=offsets[:-1:2],
    )

    choice_owners: list[int] = []
    controls: list[int] = []
    picked_rows: list[int] = []
    pick_owners: list[int] = []
    ordered_positions: list[int] = []
    longest_ordered = 0
    for owner, (step, action, start) in enumerate(zip(steps, actions, offsets[:-1:2], strict=True)):
        step_routes = step.decision.routes
        assert step_routes is not None
        choice = step_routes.choice if action is None else action.choice
        if choice is None:
            continue
        choice_owners.append(owner)
        controls.append(CANCEL_CONTROL if step.selection is None else SUBMIT_CONTROL)
        count = step.history_picks
        first = start + step.history_operand_rows
        picked_rows.extend(range(first, first + count))
        pick_owners.extend(repeat(owner, count))
        if choice.ordered and choice.maximum > 1:
            ordered_positions.extend(range(1, count + 1))
            longest_ordered = max(longest_ordered, count)
        else:
            ordered_positions.extend(repeat(0, count))

    source_rows: list[int] = []
    source_slots: list[int] = []
    after_rows: list[int] = []
    after_slots: list[int] = []
    removed_slots: list[int] = []
    positions: list[tuple[int, int]] = []
    position_slots: list[int] = []
    boundaries = [0]
    for i, step in enumerate(steps):
        first, middle, end = offsets[2 * i:2 * i + 3]
        source = first + step.history_operand_rows + step.history_picks
        slot = boundaries[-1]
        source_rows.extend(range(source, middle))
        after_rows.extend(range(middle, end))
        observed = step.observed
        old_end = slot + len(observed.before)
        new_end = old_end + len(observed.after)
        stop = new_end + len(step.targets.removed_rows)
        source_slots.extend(range(slot, old_end))
        source_slots.extend(range(new_end, stop))
        after_slots.extend(range(old_end, new_end))
        removed_slots.extend(range(new_end, stop))
        positions.extend((*observed.before_positions, *observed.after_positions))
        position_slots.extend(range(slot, new_end))
        boundaries.append(stop)

    return PackedSettledBatch(
        batch=batch,
        offsets=offsets,
        routes=routes,
        choice_owners=np.asarray(choice_owners, dtype=np.int32) if choice_owners else None,
        controls=np.asarray(controls, dtype=np.int32) if choice_owners else None,
        picked_rows=np.asarray(picked_rows, dtype=np.int32) if picked_rows else None,
        pick_owners=np.asarray(pick_owners, dtype=np.int32) if picked_rows else None,
        ordered_positions=np.asarray(ordered_positions, dtype=np.int32) if picked_rows and longest_ordered else None,
        longest_ordered=longest_ordered,
        pick_counts=(np.fromiter((step.history_picks for step in steps), dtype=np.float32, count=len(steps))[:, None]
                     if picked_rows else None),
        source_rows=np.asarray(source_rows, dtype=np.int32) if source_rows else None,
        source_slots=np.asarray(source_slots, dtype=np.int32) if source_rows else None,
        after_rows=np.asarray(after_rows, dtype=np.int32) if after_rows else None,
        after_slots=np.asarray(after_slots, dtype=np.int32) if after_rows else None,
        removed_slots=np.asarray(removed_slots, dtype=np.int32) if removed_slots else None,
        position_values=np.log1p(np.asarray(positions, dtype=np.float32)) if position_slots else None,
        position_slots=np.asarray(position_slots, dtype=np.int32) if position_slots else None,
        boundaries=tuple(boundaries),
    )


class CriticTokenKind(IntEnum):
    DRAW = 0
    NORMAL_ENCOUNTER = 1
    ELITE_ENCOUNTER = 2
    ENEMY_MOVE = 3
    UNKNOWN_ROOM = 4


@dataclass(frozen=True, slots=True)
class PrivateCriticToken:
    slot: int
    count: int
    kind: CriticTokenKind


def _private_record_counts(inputs: CriticInputs) -> tuple[int, ...]:
    draw, normal, elite, moves, rooms = (
        inputs.draw_order, inputs.normal_definition_indices, inputs.elite_definition_indices,
        inputs.enemy_moves, inputs.unknown_rooms,
    )
    return (
        0 if draw is None else draw.card_definition_index.size,
        0 if normal is None else normal.size,
        0 if elite is None else elite.size,
        0 if moves is None else moves.enemy_row.size,
        0 if rooms is None else rooms.map_node_row.size,
    )


def _private_token_count(counts: Sequence[int]) -> int:
    return 2 + sum(count > 0 for count in counts)


def critic_token_count(inputs: CriticInputs) -> int:
    """Count the query, availability, and pooled private tokens in a decision."""
    return _private_token_count(_private_record_counts(inputs))


def critic_private_record_count(inputs: CriticInputs) -> int:
    """Count the records used to build private tokens before attention."""
    return sum(_private_record_counts(inputs))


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
    private_tokens: tuple[PrivateCriticToken, ...]


def pack_critic_batch(
    visible_starts: Sequence[int],
    history_count_per_decision: int,
    inputs: Sequence[CriticInputs],
) -> PackedCriticBatch:
    """Assemble pure-NumPy slot and private-record arrays for CriticHead."""
    count_decisions = len(inputs)
    private_counts = [_private_record_counts(entry) for entry in inputs]
    public_lengths = np.fromiter(
        (visible_starts[row + 1] - visible_starts[row] for row in range(count_decisions)),
        dtype=np.int32, count=count_decisions,
    )
    lengths = np.fromiter(
        (_private_token_count(counts) + int(pub_len) + history_count_per_decision
         for counts, pub_len in zip(private_counts, public_lengths, strict=True)),
        dtype=np.int32, count=count_decisions,
    )
    starts = np.empty(count_decisions + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(lengths, out=starts[1:])

    availability: list[tuple[int, ...]] = []
    public_slot_ranges: list[NDArray[np.int32]] = []
    history_slot_ranges: list[NDArray[np.int32]] = []
    draw_tokens: list[PrivateCriticToken] = []
    draw_cards: list[NDArray[np.uint32]] = []
    draw_levels: list[NDArray[np.uint32]] = []
    draw_positions: list[NDArray[np.int32]] = []
    encounter_tokens: list[PrivateCriticToken] = []
    encounter_ids: list[NDArray[np.uint32]] = []
    encounter_positions: list[NDArray[np.int32]] = []
    enemy_tokens: list[PrivateCriticToken] = []
    enemy_local_rows: list[NDArray[np.uint32]] = []
    enemy_moves: list[NDArray[np.uint32]] = []
    room_tokens: list[PrivateCriticToken] = []
    room_local_rows: list[NDArray[np.uint32]] = []
    room_kinds: list[NDArray[np.uint8]] = []

    for row, (entry, counts, pub_len) in enumerate(zip(inputs, private_counts, public_lengths, strict=True)):
        draw, moves, rooms = entry.draw_order, entry.enemy_moves, entry.unknown_rooms
        normal, elite = entry.normal_definition_indices, entry.elite_definition_indices
        availability.append((draw is not None, normal is not None, elite is not None,
                             moves is not None, rooms is not None, *counts))
        slot = int(starts[row]) + 2
        if pub_len:
            public_slot_ranges.append(np.arange(slot, slot + int(pub_len), dtype=np.int32))
            slot += int(pub_len)
        if history_count_per_decision:
            history_slot_ranges.append(np.arange(slot, slot + history_count_per_decision, dtype=np.int32))
            slot += history_count_per_decision

        if draw is not None and (count := draw.card_definition_index.size):
            draw_tokens.append(PrivateCriticToken(slot, count, CriticTokenKind.DRAW))
            draw_cards.append(draw.card_definition_index)
            draw_levels.append(draw.upgrade_level)
            draw_positions.append(np.arange(count, dtype=np.int32))
            slot += 1
        for kind, definitions in (
            (CriticTokenKind.NORMAL_ENCOUNTER, normal),
            (CriticTokenKind.ELITE_ENCOUNTER, elite),
        ):
            if definitions is not None and (count := definitions.size):
                encounter_tokens.append(PrivateCriticToken(slot, count, kind))
                encounter_ids.append(definitions)
                encounter_positions.append(np.arange(count, dtype=np.int32))
                slot += 1
        if moves is not None and (count := moves.enemy_row.size):
            enemy_tokens.append(PrivateCriticToken(slot, count, CriticTokenKind.ENEMY_MOVE))
            enemy_local_rows.append(moves.enemy_row)
            enemy_moves.append(moves.move_index)
            slot += 1
        if rooms is not None and (count := rooms.map_node_row.size):
            room_tokens.append(PrivateCriticToken(slot, count, CriticTokenKind.UNKNOWN_ROOM))
            room_local_rows.append(rooms.map_node_row)
            room_kinds.append(rooms.room_kind)

    return PackedCriticBatch(
        lengths=lengths,
        starts=starts,
        availability=np.asarray(availability, dtype=np.float32),
        public_slots=np.concatenate(public_slot_ranges) if public_slot_ranges else None,
        history_slots=np.concatenate(history_slot_ranges) if history_slot_ranges else None,
        draw_cards=np.concatenate(draw_cards) if draw_tokens else None,
        draw_levels=np.concatenate(draw_levels) if draw_tokens else None,
        draw_positions=np.concatenate(draw_positions) if draw_tokens else None,
        encounter_ids=np.concatenate(encounter_ids) if encounter_tokens else None,
        encounter_positions=np.concatenate(encounter_positions) if encounter_tokens else None,
        enemy_local_rows=np.concatenate(enemy_local_rows) if enemy_tokens else None,
        enemy_moves=np.concatenate(enemy_moves) if enemy_tokens else None,
        room_local_rows=np.concatenate(room_local_rows) if room_tokens else None,
        room_kinds=np.concatenate(room_kinds) if room_tokens else None,
        private_tokens=(*draw_tokens, *encounter_tokens, *enemy_tokens, *room_tokens),
    )


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticAnchors:
    visible_gather: NDArray[np.int32] | None
    visible_starts: tuple[int, ...]
    enemy_indices: NDArray[np.int32] | None
    total_room_records: int
    room_visible_out: NDArray[np.int32] | None
    room_visible_src: NDArray[np.int32] | None
    room_hidden_out: NDArray[np.int32] | None
    room_hidden_batch: PreparedRecipeBatch | None


def plan_critic_anchors(
    steps: Sequence[RecipeStep],
    critic_inputs: Sequence[CriticInputs],
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> PackedCriticAnchors:
    """Plan Actor-H visible gathers and enemy/room anchor lookups in pure NumPy."""
    gather_parts: list[NDArray[np.int32]] = []
    visible_starts = [0]
    for out_start, out_stop in output_spans:
        gather_parts.append(np.array([out_start], dtype=np.int32))
        e_start = out_start + entity_offset
        e_len = out_stop - e_start
        if e_len:
            gather_parts.append(np.arange(e_start, out_stop, dtype=np.int32))
        visible_starts.append(visible_starts[-1] + 1 + e_len)

    enemy_indices: list[int] = []
    room_vis_out: list[int] = []
    room_vis_src: list[int] = []
    room_hidden_groups: list[RecipeRowGroup] = []
    room_hidden_out: list[int] = []
    total_room_records = 0

    for local_i, (step, entry) in enumerate(zip(steps, critic_inputs, strict=True)):
        vis_base = visible_starts[local_i]
        sc = step.scene
        ranges = section_ranges(step.decision.sections)
        enemy_off = ranges["enemies"].start if "enemies" in ranges else 0
        map_off = ranges["map_nodes"].start if "map_nodes" in ranges else 0
        if entry.enemy_moves is not None and entry.enemy_moves.enemy_row.size:
            for local_row in entry.enemy_moves.enemy_row.tolist():
                pos = sc.row_position(enemy_off + int(local_row))
                assert pos >= 0
                enemy_indices.append(vis_base + 1 + pos)
        if entry.unknown_rooms is not None and entry.unknown_rooms.map_node_row.size:
            dec_hidden_rows: list[int] = []
            for local_row in entry.unknown_rooms.map_node_row.tolist():
                native_row = map_off + int(local_row)
                pos = sc.row_position(native_row)
                if pos >= 0:
                    room_vis_out.append(total_room_records)
                    room_vis_src.append(vis_base + 1 + pos)
                else:
                    dec_hidden_rows.append(native_row)
                    room_hidden_out.append(total_room_records)
                total_room_records += 1
            if dec_hidden_rows:
                room_hidden_groups.append(selected_rows(step.decision.entities, tuple(dec_hidden_rows)))

    return PackedCriticAnchors(
        visible_gather=np.concatenate(gather_parts) if gather_parts else None,
        visible_starts=tuple(visible_starts),
        enemy_indices=np.asarray(enemy_indices, dtype=np.int32) if enemy_indices else None,
        total_room_records=total_room_records,
        room_visible_out=np.asarray(room_vis_out, dtype=np.int32) if room_vis_out else None,
        room_visible_src=np.asarray(room_vis_src, dtype=np.int32) if room_vis_src else None,
        room_hidden_out=np.asarray(room_hidden_out, dtype=np.int32) if room_hidden_out else None,
        room_hidden_batch=prepare_recipe_batch(room_hidden_groups) if room_hidden_groups else None,
    )

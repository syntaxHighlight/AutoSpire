"""Framework-agnostic NumPy packing IR for recipes, scenes, actions, and critic."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from itertools import accumulate
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.critic_inputs import CriticInputs
from autospire.engine import packing as native_batch
from autospire.engine.native import load_native_extension
from autospire.engine.native_frame import select_rows as native_select_rows
from autospire.engine.training_vocabulary import SECTIONS
from autospire.recipes import (
    BorrowedRecipeRows,
    DecisionRecipes,
    RecipeError,
    RecipeRowGroup,
    RecipeRows,
    RecipeUnsignedColumn,
)
from autospire.representation.scene_schema import OPERATIONS, ROLES

from .recipe_steps import (
    ActionRoutes,
    OperandRoutes,
    PreparedRecipeDecision,
    RecipeStep,
    scene_recipe_rows,
    selected_rows,
)
from .recipe_steps import (
    action_routes as native_action_routes,
)
from .scene_layout import SceneEncoding, SceneLayout, scene_layout

if TYPE_CHECKING:
    import torch

    from kernels.torch_device import ColumnTransfer


def scene_capacity(rows: int) -> int:
    """Snap packed scene length to coarse static buckets (<=512) or tile-aligned steps above 512."""
    if rows <= 0:
        return 0
    return int(load_native_extension().scene_capacity(rows))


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


class PreparedSlab(NamedTuple):
    transfer: ColumnTransfer
    recipes: PreparedRecipeBatch | None


def pack_slab(
    device: torch.device,
    integers: Sequence[native_batch.Integer],
    floats: Sequence[native_batch.Float] = (),
    *,
    rows: Sequence[RecipeRowGroup] | None = None,
) -> PreparedSlab | None:
    """Pack host slab via engine.packing and wrap packed CSR columns as PreparedRecipeBatch."""
    slab = native_batch.pack(device, integers, floats, rows=rows)
    if slab is None:
        return None
    batch = None if slab.recipes is None else PreparedRecipeBatch(*slab.recipes)
    return PreparedSlab(slab.transfer, batch)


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
    if len(groups) == 1:
        return groups[0].coefficients
    if not any(group.coefficients is not None and group.coefficients.size for group in groups):
        return None
    coefficients = np.ones(item_count, dtype=np.float32)
    start = 0
    for group in groups:
        end = start + group.indices.size
        values = group.coefficients
        if values is not None and values.size:
            coefficients[start:end] = values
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


def prepare_decision(
    decision: DecisionRecipes,
    *,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    layout: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    character: str | None = None,
) -> PreparedRecipeDecision:
    """Build the pure-NumPy prepared representation for a single decision."""
    routes = decision.routes
    if routes is None or not routes.actions:
        raise RecipeError("Decision recipes do not contain legal action routes")
    scene = layout or scene_layout(decision, noncombat_map_depth=noncombat_map_depth)
    encoding = encoding or scene.actor_encoding()
    actions = native_action_routes(decision, operation_ids, role_ids, scene, encoding)
    if actions is None:
        raise RecipeError("prepare_decision requires native Rust action routes")
    rows = decision.entities if encoding.input_rows is None else None
    if isinstance(rows, BorrowedRecipeRows):
        rows, = rows.parts
    if encoding._input_arr is not None:
        native = scene._native
        if native is not None and native.frame is decision.native_frame and encoding is native.actor:
            rows = native.rows
        else:
            rows = native_select_rows(decision, encoding._input_arr)
    if isinstance(rows, RecipeRows):
        entities = PreparedRecipeBatch((rows.row_count,), rows.indices, rows.offsets, rows.coefficients)
    else:
        entities = prepare_recipe_batch((scene_recipe_rows(decision.entities, encoding),))
    symbols = operation_ids, role_ids
    return PreparedRecipeDecision(decision, entities, actions, scene, encoding, symbols, character)


@dataclass(frozen=True, slots=True, eq=False)
class PackedScenePlan:
    gather: NDArray[np.int32]
    starts: tuple[int, ...]
    capacity: int
    output_spans: tuple[tuple[int, int], ...]
    character_slices: tuple[tuple[str, int, int], ...]


def plan_scene_gather(
    layouts: Sequence[SceneEncoding],
    key_starts: Sequence[int],
    slot_count: int = 0,
    *,
    characters: Sequence[str] | None = None,
    scenes: Sequence[str] | None = None,
) -> PackedScenePlan:
    """Compute gather indices, segment starts, and character slices for a packed scene batch.

    When both ``characters`` and ``scenes`` are supplied, decisions are grouped by
    ``character`` first (preserving one contiguous slice per character) and by
    ``scene`` within each character so ``scene_slices`` stays bounded by at most
    ``num_characters * num_scenes`` contiguous runs instead of fragmenting on every
    episode step transition.
    """
    readout_offset = 1
    entity_offset = readout_offset + len(layouts) * slot_count
    cold_offset = entity_offset + key_starts[-1]
    cold_starts = tuple(accumulate((layout.cold_slot_count for layout in layouts), initial=0))
    spans: list[native_batch.SceneSpan] = []
    starts = [0]
    output_spans: list[tuple[int, int]] = [(0, 0)] * len(layouts)
    character_slices: list[tuple[str, int, int]] = []

    if scenes is not None and len(scenes) != len(layouts):
        raise ValueError(f"scenes length ({len(scenes)}) must match layouts length ({len(layouts)})")

    if characters is not None:
        if len(characters) != len(layouts):
            raise ValueError(f"characters length ({len(characters)}) must match layouts length ({len(layouts)})")
        by_char: dict[str, list[int]] = {}
        for index, char_name in enumerate(characters):
            by_char.setdefault(char_name, []).append(index)
        if scenes is not None:
            grouped: list[tuple[str | None, Sequence[int]]] = []
            for char_name, char_indices in by_char.items():
                by_scene: dict[str, list[int]] = {}
                for idx in char_indices:
                    by_scene.setdefault(scenes[idx], []).append(idx)
                grouped.append((char_name, [idx for part in by_scene.values() for idx in part]))
            groups: Sequence[tuple[str | None, Sequence[int]]] = tuple(grouped)
        else:
            groups = tuple(by_char.items())
    elif scenes is not None:
        by_scene_only: dict[str, list[int]] = {}
        for index, scene_name in enumerate(scenes):
            by_scene_only.setdefault(scene_name, []).append(index)
        groups = ((None, [idx for part in by_scene_only.values() for idx in part]),)
    else:
        groups = ((None, range(len(layouts))),)

    for char_name, indices in groups:
        slice_start = starts[-1]
        for i in indices:
            layout = layouts[i]
            readout = readout_offset + i * slot_count
            start = entity_offset + key_starts[i]
            stop = entity_offset + key_starts[i + 1]
            c_start = cold_offset + cold_starts[i]
            c_count = layout.cold_slot_count
            spans.append((readout, start, stop, layout.output_rows, c_start, c_count))
            scene_len = 1 + slot_count + (stop - start if layout.output_rows is None else len(layout.output_rows)) + c_count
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
    scene_buckets: tuple[tuple[int, NDArray[np.int32], NDArray[np.int32], tuple[int, ...]], ...] = ()

    def scene_bucket_columns(self) -> tuple[NDArray[np.int32], ...]:
        """Flat integer arrays for pinned-slab H2D upload (zero Learner-thread indexing)."""
        if not self.scene_buckets:
            return ()
        cols: list[NDArray[np.int32]] = []
        for _, act_idx, sub_starts, _ in self.scene_buckets:
            cols.append(act_idx)
            cols.append(sub_starts)
        return tuple(cols)


def pack_decision_actions(
    items: Sequence[PreparedRecipeDecision],
    key_spans: Sequence[tuple[int, int]],
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
    scene_kinds: Sequence[int] | None = None,
) -> PackedActionBatch:
    """Flatten root action routes across a batch into global buffer indices."""
    counts = tuple(len(item.actions.operations) for item in items)
    root_starts = tuple(accumulate(counts, initial=0))
    routes = _pack_routes([item.actions for item in items], root_starts, key_spans, output_spans, entity_offset)
    root_owners = np.repeat(np.arange(len(items), dtype=np.int32), counts)
    output_starts = np.asarray([span[0] for span in output_spans], dtype=np.int32)
    root_owners.setflags(write=False)
    output_starts.setflags(write=False)

    scene_buckets: list[tuple[int, NDArray[np.int32], NDArray[np.int32], tuple[int, ...]]] = []
    if scene_kinds is not None and root_starts[-1] > 0:
        if len(scene_kinds) != len(items):
            raise ValueError(f"scene_kinds length ({len(scene_kinds)}) must match items length ({len(items)})")
        by_kind: dict[int, list[int]] = {}
        for dec_idx, kind in enumerate(scene_kinds):
            by_kind.setdefault(int(kind), []).append(dec_idx)
        if len(by_kind) > 1:
            for kind, dec_indices in by_kind.items():
                parts: list[NDArray[np.int32]] = []
                sub_counts: list[int] = []
                for dec_idx in dec_indices:
                    s0, s1 = root_starts[dec_idx], root_starts[dec_idx + 1]
                    if s1 > s0:
                        parts.append(np.arange(s0, s1, dtype=np.int32))
                        sub_counts.append(s1 - s0)
                if not parts:
                    continue
                act_idx = np.concatenate(parts) if len(parts) > 1 else parts[0]
                sub_starts_tuple = tuple(accumulate(sub_counts, initial=0))
                sub_starts_arr = np.asarray(sub_starts_tuple, dtype=np.int32)
                act_idx.setflags(write=False)
                sub_starts_arr.setflags(write=False)
                scene_buckets.append((kind, act_idx, sub_starts_arr, sub_starts_tuple))

    return PackedActionBatch(root_starts, root_owners, output_starts, routes, tuple(scene_buckets))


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
    for kind in ("row", "preview", "scalar", "position"):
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
    row, preview, scalar, position = routes
    return ActionRoutes(buffer[:roots], row, scalar, position, preview, packed=buffer)


@dataclass(frozen=True, slots=True, eq=False)
class PackedSuccessorPlan:
    op_ids: tuple[int, ...]
    row_roles: tuple[int, ...]
    row_base_indices: tuple[int, ...]
    scalar_roles: tuple[int, ...]
    scalar_values: tuple[int, ...]
    starts: tuple[int, ...]
    gather: NDArray[np.int32]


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
) -> PackedSuccessorPlan:
    """Plan pool layout and gather indices for action-conditioned successor scenes."""
    actor_pos = {idx: pos for pos, idx in enumerate(actor_indices)}
    ext = load_native_extension()
    specs: list[tuple[Any, Any, int, int, int]] = []
    for idx in successor_indices:
        step = steps[idx]
        frame = step.decision.native_frame
        native_scene = prepared[idx].scene._native
        if frame is None or native_scene is None:
            raise RecipeError("plan_successor_pack requires native Rust frames and scenes")
        lo, hi = actor_output_spans[actor_pos[idx]]
        specs.append((frame._raw, native_scene._raw, step.command_ordinal, lo, hi))
    op_map = [operation_ids[op] for op in OPERATIONS]
    role_map = [role_ids[r] for r in ROLES]
    op_ids, row_roles, row_base_idx, scalar_roles, scalar_vals, succ_starts, gather = (
        ext.plan_successor_pack_native(
            specs, op_map, role_map, entity_offset, base_length,
        )
    )
    return PackedSuccessorPlan(
        op_ids=tuple(op_ids),
        row_roles=tuple(row_roles),
        row_base_indices=tuple(row_base_idx),
        scalar_roles=tuple(scalar_roles),
        scalar_values=tuple(scalar_vals),
        starts=tuple(succ_starts),
        gather=gather,
    )


class CriticTokenKind(IntEnum):
    DRAW = 0
    NORMAL_ENCOUNTER = 1
    ELITE_ENCOUNTER = 2
    ENEMY_MOVE = 3
    UNKNOWN_ROOM = 4
    HIDDEN_MAP_NODE = 5


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticBatch:
    lengths: NDArray[np.int32]
    starts: NDArray[np.int32]
    availability: NDArray[np.float32]
    public_slots: NDArray[np.int32] | None
    draw_cards: NDArray[np.uint32] | None
    draw_levels: NDArray[np.uint32] | None
    draw_positions: NDArray[np.int32] | None
    encounter_ids: NDArray[np.uint32] | None
    encounter_positions: NDArray[np.int32] | None
    enemy_local_rows: NDArray[np.uint32] | None
    enemy_moves: NDArray[np.uint32] | None
    room_local_rows: NDArray[np.uint32] | None
    room_kinds: NDArray[np.uint8] | None
    hidden_map_local_rows: NDArray[np.uint32] | None
    private_slots: NDArray[np.int32]
    private_kinds: NDArray[np.int32]
    draw_next_turn: NDArray[np.uint8] | None = None
    room_event_ids: NDArray[np.uint32] | None = None


def _critic_positions(lengths: NDArray[np.int32]) -> NDArray[np.int32]:
    """Zero-based positions within each nonempty draw or encounter prefix."""
    ends = np.cumsum(lengths, dtype=np.int32)
    return np.arange(ends[-1], dtype=np.int32) - np.repeat(ends - lengths, lengths)


def pack_critic_batch(
    visible_starts: Sequence[int],
    inputs: Sequence[CriticInputs],
    *,
    hidden_map_counts: NDArray[np.int32] | Sequence[int] | None = None,
    hidden_map_local_rows: NDArray[np.uint32] | None = None,
) -> PackedCriticBatch:
    """Assemble pure-NumPy slot and private-record arrays for CriticHead."""
    # The records themselves are ragged views. Collect the views once, then
    # derive every slot and per-record position from the dense count matrix.
    hm_counts = (
        np.zeros(len(inputs), dtype=np.int32)
        if hidden_map_counts is None
        else np.asarray(hidden_map_counts, dtype=np.int32)
    )
    availability: list[tuple[int, ...]] = []
    draw_cards: list[NDArray[np.uint32]] = []
    draw_levels: list[NDArray[np.uint32]] = []
    draw_next_turn: list[NDArray[np.uint8]] = []
    has_draw_next_turn = False
    encounter_ids: list[NDArray[np.uint32]] = []
    enemy_local_rows: list[NDArray[np.uint32]] = []
    enemy_moves: list[NDArray[np.uint32]] = []
    room_local_rows: list[NDArray[np.uint32]] = []
    room_kinds: list[NDArray[np.uint8]] = []
    room_event_ids: list[NDArray[np.uint32]] = []
    has_room_event_ids = False
    for d, entry in enumerate(inputs):
        draw, moves, rooms = entry.draw_order, entry.enemy_moves, entry.unknown_rooms
        normal, elite = entry.normal_definition_indices, entry.elite_definition_indices
        hm_count = int(hm_counts[d])
        availability.append((
            draw is not None, normal is not None, elite is not None,
            moves is not None, rooms is not None, hm_count > 0,
            *entry.record_counts, hm_count,
        ))
        if draw is not None and draw.card_definition_index.size:
            draw_cards.append(draw.card_definition_index)
            draw_levels.append(draw.upgrade_level)
            if draw.next_turn_draw is not None:
                has_draw_next_turn = True
                draw_next_turn.append(draw.next_turn_draw)
            else:
                draw_next_turn.append(np.zeros(draw.card_definition_index.size, dtype=np.uint8))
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
            if rooms.event_definition_index is not None:
                has_room_event_ids = True
                room_event_ids.append(rooms.event_definition_index)
            else:
                room_event_ids.append(np.zeros(rooms.map_node_row.size, dtype=np.uint32))

    features = np.asarray(availability, dtype=np.float32).reshape(-1, 2 * len(CriticTokenKind))
    counts = features[:, len(CriticTokenKind):].astype(np.int32)
    visible = np.asarray(visible_starts, dtype=np.int32)
    public_lengths = np.diff(visible)
    lengths = public_lengths + 2 + counts.sum(axis=1, dtype=np.int32)
    starts = np.empty(len(inputs) + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(lengths, out=starts[1:])
    first_public = starts[:-1] + 2
    public = None
    if visible[-1]:
        public = np.arange(visible[-1], dtype=np.int32) + np.repeat(first_public - visible[:-1], public_lengths)
    first_private = first_public + public_lengths

    # The Transformer consumes decision-major slots. Private projections consume
    # draw, encounters (normal then elite per decision), enemy, room, and hidden map records.
    kind_ends = np.cumsum(counts, axis=1, dtype=np.int32)
    kind_starts = first_private[:, None] + kind_ends - counts
    decisions, kinds = np.nonzero(counts > 0)
    if decisions.size:
        group = np.array([0, 1, 1, 2, 3, 4], dtype=np.int8)[kinds]
        order = np.argsort(group, kind="stable")
        decisions, kinds = decisions[order], kinds[order]
        seg_counts = counts[decisions, kinds]
        seg_starts = kind_starts[decisions, kinds]
        private_slots = np.repeat(seg_starts, seg_counts) + _critic_positions(seg_counts)
        private_kinds = np.repeat(kinds.astype(np.int32), seg_counts)
    else:
        private_slots = np.empty(0, dtype=np.int32)
        private_kinds = np.empty(0, dtype=np.int32)
    hm_rows = hidden_map_local_rows if hidden_map_local_rows is not None and hidden_map_local_rows.size else None
    return PackedCriticBatch(
        lengths=lengths,
        starts=starts,
        availability=features,
        public_slots=public,
        draw_cards=np.concatenate(draw_cards) if draw_cards else None,
        draw_levels=np.concatenate(draw_levels) if draw_levels else None,
        draw_positions=_critic_positions(counts[:, 0]) if draw_cards else None,
        encounter_ids=np.concatenate(encounter_ids) if encounter_ids else None,
        encounter_positions=_critic_positions(counts[:, 1:3].ravel()) if encounter_ids else None,
        enemy_local_rows=np.concatenate(enemy_local_rows) if enemy_local_rows else None,
        enemy_moves=np.concatenate(enemy_moves) if enemy_moves else None,
        room_local_rows=np.concatenate(room_local_rows) if room_local_rows else None,
        room_kinds=np.concatenate(room_kinds) if room_kinds else None,
        hidden_map_local_rows=hm_rows,
        private_slots=private_slots,
        private_kinds=private_kinds,
        draw_next_turn=np.concatenate(draw_next_turn) if (draw_cards and has_draw_next_turn) else None,
        room_event_ids=np.concatenate(room_event_ids) if (room_local_rows and has_room_event_ids) else None,
    )


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticAnchors:
    visible_gather: NDArray[np.int32]
    visible_starts: tuple[int, ...]
    enemy_indices: NDArray[np.int32]
    room_order: NDArray[np.int32]
    room_visible_src: NDArray[np.int32]
    hidden_room_count: int
    hidden_gather: NDArray[np.int32]
    hidden_map_batch: PreparedRecipeBatch | None
    hidden_map_counts: NDArray[np.int32]
    hidden_map_local_rows: NDArray[np.uint32] | None


def plan_critic_anchors(
    steps: Sequence[RecipeStep | PreparedRecipeDecision],
    critic_inputs: Sequence[CriticInputs],
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> PackedCriticAnchors:
    """Plan Actor-H visible gathers and enemy/room/hidden-map anchor lookups via Rust."""
    ext = load_native_extension()
    enemies_sec = SECTIONS.index("enemies")
    map_nodes_sec = SECTIONS.index("map_nodes")
    entries: list[tuple[Any, Any] | None] = []
    for step, entry in zip(steps, critic_inputs, strict=True):
        frame = step.decision.native_frame
        native_scene = step.scene._native
        if frame is None or native_scene is None:
            if entry.enemy_moves is not None or entry.unknown_rooms is not None:
                raise RecipeError("plan_critic_anchors requires native Rust frames and scenes")
            entries.append(None)
            continue
        entries.append((frame._raw, native_scene._raw))
    (
        gather, v_starts, enemy_idx, room_src, room_ord, hidden_room_count, hidden_gather,
        hidden_map_counts, hidden_map_local_rows, hidden_map_pairs,
    ) = ext.plan_critic_anchors_native(
        list(output_spans), entity_offset, entries, enemies_sec, map_nodes_sec,
    )
    hidden_map_groups = [
        selected_rows(steps[idx].decision.entities, hidden)
        for idx, hidden in hidden_map_pairs
    ]
    return PackedCriticAnchors(
        visible_gather=gather,
        visible_starts=tuple(v_starts),
        enemy_indices=enemy_idx,
        room_order=room_ord,
        room_visible_src=room_src,
        hidden_room_count=hidden_room_count,
        hidden_gather=hidden_gather,
        hidden_map_batch=prepare_recipe_batch(hidden_map_groups) if hidden_map_groups else None,
        hidden_map_counts=hidden_map_counts,
        hidden_map_local_rows=hidden_map_local_rows if hidden_map_local_rows.size else None,
    )

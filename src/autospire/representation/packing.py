"""Framework-agnostic NumPy packing IR for recipes, scenes, actions, and critic."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from itertools import accumulate
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from autospire.config import (
    DEFAULT_CHARACTER_EXPERT_CHARACTERS,
    DEFAULT_NONCOMBAT_MAP_DEPTH,
)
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
from autospire.representation.scene_schema import (
    OPERATIONS,
    SCENE_KINDS,
    V8_ACTION_MAX_GROUPS,
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS,
    V8_NUM_SLOTS,
    V8_TAG_SLOTS,
)

from .critic_inputs import CriticInputs
from .recipe_steps import (
    ActionRoutes,
    OperandRoutes,
    PreparedRecipeDecision,
    RecipeStep,
    scene_recipe_rows,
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


type SlabInteger = NDArray[np.integer] | Sequence[int] | None
type SlabFloat = NDArray[np.float32] | None


class PreparedSlab(NamedTuple):
    transfer: ColumnTransfer
    recipes: PreparedRecipeBatch | None


def pack_slab(
    device: torch.device,
    integers: Sequence[SlabInteger],
    floats: Sequence[SlabFloat] = (),
    *,
    int32s: Sequence[NDArray[np.int32] | None] = (),
    rows: Sequence[RecipeRowGroup] | None = None,
) -> PreparedSlab | None:
    """Pack host slab via engine.packing and wrap packed CSR columns as PreparedRecipeBatch."""
    slab = native_batch.pack(device, integers, floats, int32s=int32s, rows=rows)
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


_DEFAULT_CHAR_ORDER = {name: idx for idx, name in enumerate(DEFAULT_CHARACTER_EXPERT_CHARACTERS)}
_DEFAULT_SCENE_ORDER = {name: idx for idx, name in enumerate(SCENE_KINDS)}


def _sort_key_for_name(name: str, order: Mapping[str, int]) -> tuple[int, int | str]:
    idx = order.get(name)
    return (0, idx) if idx is not None else (1, name)


def plan_scene_gather(
    layouts: Sequence[SceneEncoding],
    key_starts: Sequence[int],
    slot_count: int = 0,
    *,
    characters: Sequence[str] | None = None,
    scenes: Sequence[str] | None = None,
    character_order: Mapping[str, int] | None = None,
    scene_order: Mapping[str, int] | None = None,
) -> PackedScenePlan:
    """Compute gather indices, segment starts, and canonical character/scene slices for a packed scene batch.

    When both ``characters`` and ``scenes`` are supplied, decisions are ordered canonically by
    ``(character, scene)`` so ``character_slices`` matches ``StaticMoEBranch`` expert order with
    zero permutation and ``scene_slices`` has at most one run per active ``(character, scene)``.
    """
    readout_offset = 1
    entity_offset = readout_offset + len(layouts) * slot_count
    spans: list[native_batch.SceneSpan] = []
    starts = [0]
    output_spans: list[tuple[int, int]] = [(0, 0)] * len(layouts)
    character_slices: list[tuple[str, int, int]] = []
    char_rank = _DEFAULT_CHAR_ORDER if character_order is None else character_order
    scene_rank = _DEFAULT_SCENE_ORDER if scene_order is None else scene_order

    if scenes is not None and len(scenes) != len(layouts):
        raise ValueError(f"scenes length ({len(scenes)}) must match layouts length ({len(layouts)})")

    if characters is not None:
        if len(characters) != len(layouts):
            raise ValueError(f"characters length ({len(characters)}) must match layouts length ({len(layouts)})")
        by_char: dict[str, list[int]] = {}
        for index, char_name in enumerate(characters):
            by_char.setdefault(char_name, []).append(index)
        ordered_chars = sorted(by_char, key=lambda name: _sort_key_for_name(name, char_rank))
        if scenes is not None:
            grouped: list[tuple[str | None, Sequence[int]]] = []
            for char_name in ordered_chars:
                by_scene: dict[str, list[int]] = {}
                for idx in by_char[char_name]:
                    by_scene.setdefault(scenes[idx], []).append(idx)
                ordered_scenes = sorted(by_scene, key=lambda name: _sort_key_for_name(name, scene_rank))
                grouped.append((char_name, [idx for s_name in ordered_scenes for idx in by_scene[s_name]]))
            groups: Sequence[tuple[str | None, Sequence[int]]] = tuple(grouped)
        else:
            groups = tuple((char_name, by_char[char_name]) for char_name in ordered_chars)
    elif scenes is not None:
        by_scene_only: dict[str, list[int]] = {}
        for index, scene_name in enumerate(scenes):
            by_scene_only.setdefault(scene_name, []).append(index)
        ordered_scenes = sorted(by_scene_only, key=lambda name: _sort_key_for_name(name, scene_rank))
        groups = ((None, [idx for s_name in ordered_scenes for idx in by_scene_only[s_name]]),)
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
    action_groups: NDArray[np.int32]
    group_starts: tuple[int, ...]
    action_scene_kinds: NDArray[np.int32] | None = None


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
    root_owners = np.repeat(np.arange(len(items), dtype=np.int32), counts)
    # Every prepared decision has legal actions and dense local groups. Prefix
    # counts relocate the IDs without sorting even non-adjacent group members.
    group_starts = np.zeros(len(items) + 1, dtype=np.int32)
    if items:
        action_groups = np.concatenate([item.actions.group_ids for item in items], dtype=np.int32)
        group_counts = np.maximum.reduceat(action_groups, root_starts[:-1]) + 1
        np.cumsum(group_counts, out=group_starts[1:])
        action_groups += group_starts[root_owners]
    else:
        action_groups = np.empty(0, dtype=np.int32)
    action_groups.setflags(write=False)
    routes = _pack_routes(
        [item.actions for item in items], root_starts, key_spans, output_spans, entity_offset, action_groups,
    )
    output_starts = np.asarray([span[0] for span in output_spans], dtype=np.int32)
    root_owners.setflags(write=False)
    output_starts.setflags(write=False)

    action_scene_kinds: NDArray[np.int32] | None = None
    if scene_kinds is not None:
        if len(scene_kinds) != len(items):
            raise ValueError(f"scene_kinds length ({len(scene_kinds)}) must match items length ({len(items)})")
        action_scene_kinds = np.repeat(np.asarray(scene_kinds, dtype=np.int32), counts)
        action_scene_kinds.setflags(write=False)

    return PackedActionBatch(
        root_starts, root_owners, output_starts, routes, action_groups, tuple(group_starts.tolist()), action_scene_kinds,
    )


def _pack_routes(
    items: Sequence[ActionRoutes], root_starts: Sequence[int], key_spans: Sequence[tuple[int, int]],
    output_spans: Sequence[tuple[int, int]], entity_offset: int,
    action_groups: NDArray[np.int32],
) -> ActionRoutes:
    operations: list[native_batch.Segment] = [(item.operations, 0, -1) for item in items]
    owners: list[native_batch.Segment] = []
    roles: list[native_batch.Segment] = []
    values: list[native_batch.Segment] = []
    sizes = []
    # Keep the transfer order used by encode_action_routes. All views below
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
    return ActionRoutes(buffer[:roots], action_groups, row, scalar, position, preview, packed=buffer)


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
class HiddenMapV8:
    """V8 fixed-width `[R, 32]` hidden map node features for CriticHead."""

    row_count: int
    cat_ids: NDArray[np.int32]
    num_ids: NDArray[np.int32]
    num_vals: NDArray[np.float32]


_ACTION_K_EDGES = np.asarray((8, 16, 24, 32), dtype=np.int32)
_MIN_ACTION_BUCKET_ROWS = 32


@dataclass(frozen=True, slots=True, eq=False)
class ActionBucketPlan:
    """CPU-precomputed K/G bucketing plan for Learner dense ActionHead (zero D2H syncs)."""

    order: NDArray[np.int32] | None
    inv_order: NDArray[np.int32] | None
    # Contiguous slices into ordered policy decisions: (start, stop, k_cap, g_cap)
    slices: tuple[tuple[int, int, int, int], ...]


def _round_action_g_cap(raw_g: int) -> int:
    if raw_g <= 4:
        return min(4, V8_ACTION_MAX_GROUPS)
    if raw_g <= 8:
        return min(8, V8_ACTION_MAX_GROUPS)
    return V8_ACTION_MAX_GROUPS


def build_action_bucket_plan(action_groups: NDArray[np.int32]) -> ActionBucketPlan | None:
    """Partition `[B, K_max]` policy decisions into tight `(k_cap, g_cap)` buckets on CPU."""
    if os.environ.get("AUTOSPIRE_ACTION_HEAD_BUCKETS", "1") == "0":
        return None
    if action_groups.ndim != 2:
        return None
    bsz, k_max = action_groups.shape
    if bsz == 0 or k_max == 0:
        return None

    valid = action_groups >= 0
    counts = valid.sum(axis=1, dtype=np.int32)
    max_g = action_groups.max(axis=1)
    g_all = _round_action_g_cap(int(max_g.max()) + 1)

    if bsz < 64 or k_max <= 8:
        if g_all < V8_ACTION_MAX_GROUPS:
            return ActionBucketPlan(None, None, ((0, bsz, k_max, g_all),))
        return None

    bucket_ids = np.searchsorted(_ACTION_K_EDGES, counts, side="left")
    raw_buckets: list[tuple[NDArray[np.int32], int, int]] = []
    edges = (8, 16, 24, 32, k_max)
    for b_idx, edge in enumerate(edges):
        idx = np.flatnonzero(bucket_ids == b_idx).astype(np.int32, copy=False)
        if idx.size == 0:
            continue
        k_cap = min(k_max, edge)
        if k_max >= 2:
            k_cap = max(2, k_cap)
        g_cap = _round_action_g_cap(int(max_g[idx].max()) + 1)
        raw_buckets.append((idx, k_cap, g_cap))

    if not raw_buckets:
        return None

    # Merge tiny lower-K buckets upward into the next bucket (never inflate a big bucket with high-K tails).
    merged: list[tuple[NDArray[np.int32], int, int]] = []
    carry_idx: list[NDArray[np.int32]] = []
    for pos, (idx, k_cap, g_cap) in enumerate(raw_buckets):
        if carry_idx:
            idx = np.concatenate((*carry_idx, idx)).astype(np.int32, copy=False)
            g_cap = _round_action_g_cap(int(max_g[idx].max()) + 1)
            carry_idx.clear()
        if idx.size < _MIN_ACTION_BUCKET_ROWS and pos + 1 < len(raw_buckets):
            carry_idx.append(idx)
            continue
        merged.append((idx, k_cap, g_cap))

    if len(merged) == 1:
        _, k_cap, g_cap = merged[0]
        if k_cap < k_max or g_cap < V8_ACTION_MAX_GROUPS:
            return ActionBucketPlan(None, None, ((0, bsz, k_cap, g_cap),))
        return None

    # Only pay gather/scatter when weighted ActionHead FLOPs drop by at least 10%.
    bucketed_work = sum(idx.size * (2.367 * k_cap + 1.049 * g_cap) for idx, k_cap, g_cap in merged)
    flat_work = bsz * (2.367 * k_max + 1.049 * g_all)
    if bucketed_work >= 0.90 * flat_work:
        if g_all < V8_ACTION_MAX_GROUPS:
            return ActionBucketPlan(None, None, ((0, bsz, k_max, g_all),))
        return None

    order = np.concatenate([idx for idx, _, _ in merged]).astype(np.int32, copy=False)
    inv_order = np.empty(bsz, dtype=np.int32)
    inv_order[order] = np.arange(bsz, dtype=np.int32)
    slices: list[tuple[int, int, int, int]] = []
    cursor = 0
    for idx, k_cap, g_cap in merged:
        stop = cursor + int(idx.size)
        slices.append((cursor, stop, k_cap, g_cap))
        cursor = stop
    return ActionBucketPlan(order, inv_order, tuple(slices))


@dataclass(frozen=True, slots=True, eq=False)
class PackedV8Batch:
    """Contiguous V8 fixed-width token + `[B_pol, K_max]` action batch ready for single Pinned Slab upload."""

    total_tokens: int
    cat_ids: NDArray[np.int32]
    num_ids: NDArray[np.int32]
    num_vals: NDArray[np.float32]
    owner_tags: NDArray[np.int32]
    owner_slots: NDArray[np.int32]
    owner_pos: NDArray[np.float32]
    summary_scene_kinds: NDArray[np.int32]
    token_starts: tuple[int, ...]
    output_spans: tuple[tuple[int, int], ...]
    character_slices: tuple[tuple[str, int, int], ...]
    policy_count: int
    k_max: int
    action_ops: NDArray[np.int32]
    action_groups: NDArray[np.int32]
    action_refs: NDArray[np.int32]
    action_scalars: NDArray[np.float32]
    decision_scene_kinds: NDArray[np.int32]
    summary_indices: NDArray[np.int32]
    chosen_ordinals: NDArray[np.int64] | None = None
    action_buckets: ActionBucketPlan | None = None


_ROLE_NAME_TO_V8_SLOT: dict[str, int] = {
    "source": 0,
    "target": 1,
    "map_node": 2,
    "row": 3,
    "col": 4,
    "actual_damage_to_target": 5,
    "actual_hp_loss_to_target": 6,
    "kills_target": 7,
    "total_aoe_hp_loss": 8,
    "kills_count": 9,
    "gained_block": 10,
    "net_energy_delta": 11,
    "cards_drawn": 12,
    "player_hp_delta": 13,
    "incoming_total_damage": 14,
    "incoming_unblocked_hp_loss": 15,
    "hp_after_end_turn": 16,
    "lethal_if_end_turn": 17,
}
_OP_NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(OPERATIONS)}


def _signed_log1p_f32(x: float) -> float:
    if x == 0.0:
        return 0.0
    return float(np.sign(x) * np.log1p(abs(x)))


def _pack_v8_python_fallback(
    decisions: Sequence[Any],
    policy_flags: Sequence[bool],
    characters: Sequence[str] | None,
    chosen_ordinals: Sequence[int] | None,
    numeric_symbol_set: frozenset[int],
) -> PackedV8Batch:
    """Pure-Python V8 packing fallback for synthetic non-native unit-test DecisionRecipes."""
    from autospire.representation.scene_layout import OWNER_BIND_ORDER

    owner_kind_idx = {k: i for i, k in enumerate(OWNER_BIND_ORDER)}
    n = len(decisions)
    n_tok_list: list[int] = []
    enc_list: list[tuple[Any, SceneLayout | None, SceneEncoding | None]] = []
    for dec in decisions:
        if getattr(dec, "native_frame", None) is not None:
            layout = scene_layout(dec)
            enc = layout.actor_encoding()
            enc_list.append((dec, layout, enc))
            n_tok_list.append(
                len(enc.output_rows) if enc.output_rows is not None else dec.entities.row_count
            )
        else:
            enc_list.append((dec, None, None))
            n_tok_list.append(dec.entities.row_count)

    total_tokens = sum(1 + nt for nt in n_tok_list)
    cat_ids = np.zeros((total_tokens, V8_CAT_SLOTS), dtype=np.int32)
    num_ids = np.zeros((total_tokens, V8_NUM_SLOTS), dtype=np.int32)
    num_vals = np.zeros((total_tokens, V8_NUM_SLOTS), dtype=np.float32)
    owner_tags = np.full((total_tokens, V8_TAG_SLOTS), -1, dtype=np.int32)
    owner_slots = np.full((total_tokens, V8_TAG_SLOTS), -1, dtype=np.int32)
    owner_pos = np.zeros((total_tokens, V8_TAG_SLOTS), dtype=np.float32)
    summary_scene_kinds = np.full((total_tokens,), -1, dtype=np.int32)

    token_starts_list = [0]
    output_spans_list: list[tuple[int, int]] = []
    cursor = 0
    for idx, (dec, _layout, enc) in enumerate(enc_list):
        nt = n_tok_list[idx]
        seg_len = 1 + nt
        sk = int(getattr(dec, "scene_kind", 0))
        summary_scene_kinds[cursor] = sk
        rows_obj = dec.entities
        offs = rows_obj.offsets
        idxs = rows_obj.indices
        coeffs = rows_obj.coefficients
        out_rows = (
            list(range(rows_obj.row_count))
            if enc is None or enc.output_rows is None
            else [int(x) for x in enc.output_rows]
        )
        in_rows = (
            list(range(rows_obj.row_count))
            if enc is None or enc.input_rows is None
            else [int(x) for x in enc.input_rows]
        )
        for local_i, in_idx in enumerate(out_rows):
            orig_r = in_rows[in_idx]
            dst = cursor + 1 + local_i
            lo, hi = int(offs[orig_r]), int(offs[orig_r + 1])
            c_len = n_len = 0
            for t in range(lo, hi):
                sym = int(idxs[t])
                if sym <= 0:
                    continue
                w = 1.0 if coeffs is None else float(coeffs[t])
                if sym in numeric_symbol_set:
                    if w == 0.0:
                        continue
                    if n_len < V8_NUM_SLOTS:
                        num_ids[dst, n_len] = sym
                        num_vals[dst, n_len] = w
                        n_len += 1
                elif c_len < V8_CAT_SLOTS and sym not in cat_ids[dst, :c_len]:
                    cat_ids[dst, c_len] = sym
                    c_len += 1
        tag_lens = [0] * nt
        in_to_out = {in_idx: out_i for out_i, in_idx in enumerate(out_rows)}
        raw_tags = enc.owner_tags if enc is not None else ()
        for row_i, tag, slot, pos in raw_tags:
            out_i = in_to_out.get(int(row_i))
            if out_i is None or tag_lens[out_i] >= V8_TAG_SLOTS:
                continue
            dst = cursor + 1 + out_i
            k_slot = tag_lens[out_i]
            owner_tags[dst, k_slot] = int(tag)
            owner_slots[dst, k_slot] = int(slot) if int(slot) >= 0 else 2 * owner_kind_idx.get("owner", 0)
            p_f = float(int(pos) + 1)
            owner_pos[dst, k_slot] = p_f / (1.0 + p_f)
            tag_lens[out_i] = k_slot + 1
        output_spans_list.append((cursor, cursor + seg_len))
        cursor += seg_len
        token_starts_list.append(cursor)

    pol_indices = [i for i, flag in enumerate(policy_flags) if flag]
    policy_count = len(pol_indices)
    k_max = max((len(decisions[i].actions) for i in pol_indices), default=0)
    if policy_count > 0:
        k_max = max(k_max, 1)
    action_ops = np.zeros((policy_count, k_max), dtype=np.int32)
    action_groups = np.full((policy_count, k_max), -1, dtype=np.int32)
    action_refs = np.full((policy_count, k_max, V8_ACTION_REF_SLOTS), -1, dtype=np.int32)
    action_scalars = np.zeros((policy_count, k_max, V8_ACTION_SCALAR_DIM), dtype=np.float32)
    decision_scene_kinds = np.zeros((policy_count,), dtype=np.int32)
    summary_indices = np.zeros((policy_count,), dtype=np.int32)

    for p_idx, dec_i in enumerate(pol_indices):
        dec, layout, _ = enc_list[dec_i]
        out_start, _ = output_spans_list[dec_i]
        ent_base = out_start + 1
        decision_scene_kinds[p_idx] = int(getattr(dec, "scene_kind", 0))
        summary_indices[p_idx] = out_start
        for a_i, action in enumerate(dec.actions):
            action_ops[p_idx, a_i] = _OP_NAME_TO_ID.get(action.operation, 0)
            action_groups[p_idx, a_i] = 0
            for role, val in action.arguments:
                slot = _ROLE_NAME_TO_V8_SLOT.get(role, -1)
                if 0 <= slot < V8_ACTION_REF_SLOTS:
                    pos = (
                        int(layout.positions[int(val)])
                        if layout is not None and int(val) < len(layout.positions)
                        else int(val)
                    )
                    if pos >= 0:
                        action_refs[p_idx, a_i, slot] = ent_base + pos
                elif slot >= V8_ACTION_REF_SLOTS:
                    s_idx = slot - V8_ACTION_REF_SLOTS
                    if s_idx < V8_ACTION_SCALAR_DIM:
                        action_scalars[p_idx, a_i, s_idx] = _signed_log1p_f32(float(val))

    char_slices: list[tuple[str, int, int]] = []
    if characters is not None and n > 0:
        cur_char = characters[0]
        cur_start = 0
        for i, ch in enumerate(characters):
            if ch != cur_char:
                char_slices.append((cur_char, cur_start, output_spans_list[i][0]))
                cur_char = ch
                cur_start = output_spans_list[i][0]
        char_slices.append((cur_char, cur_start, total_tokens))

    chosen_arr = (
        np.asarray(chosen_ordinals, dtype=np.int64)
        if chosen_ordinals is not None
        else None
    )
    return PackedV8Batch(
        total_tokens=total_tokens,
        cat_ids=cat_ids,
        num_ids=num_ids,
        num_vals=num_vals,
        owner_tags=owner_tags,
        owner_slots=owner_slots,
        owner_pos=owner_pos,
        summary_scene_kinds=summary_scene_kinds,
        token_starts=tuple(token_starts_list),
        output_spans=tuple(output_spans_list),
        character_slices=tuple(char_slices),
        policy_count=policy_count,
        k_max=k_max,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=decision_scene_kinds,
        summary_indices=summary_indices,
        chosen_ordinals=chosen_arr,
        action_buckets=build_action_bucket_plan(action_groups),
    )


def _apply_owner_tag_perms(
    packed: PackedV8Batch,
    order: Sequence[int],
    owner_tag_perms: Sequence[NDArray[np.int32] | None],
) -> PackedV8Batch:
    if packed.total_tokens == 0 or not any(p is not None for p in owner_tag_perms):
        return packed
    remapped = np.array(packed.owner_tags, dtype=np.int32, copy=True)
    for pi, oi in enumerate(order):
        perm = owner_tag_perms[oi]
        if perm is None:
            continue
        start_tok, stop_tok = packed.output_spans[pi]
        sub = remapped[start_tok:stop_tok]
        valid = sub >= 0
        if np.any(valid):
            sub[valid] = perm[sub[valid]]
    return PackedV8Batch(
        total_tokens=packed.total_tokens,
        cat_ids=packed.cat_ids,
        num_ids=packed.num_ids,
        num_vals=packed.num_vals,
        owner_tags=remapped,
        owner_slots=packed.owner_slots,
        owner_pos=packed.owner_pos,
        summary_scene_kinds=packed.summary_scene_kinds,
        token_starts=packed.token_starts,
        output_spans=packed.output_spans,
        character_slices=packed.character_slices,
        policy_count=packed.policy_count,
        k_max=packed.k_max,
        action_ops=packed.action_ops,
        action_groups=packed.action_groups,
        action_refs=packed.action_refs,
        action_scalars=packed.action_scalars,
        decision_scene_kinds=packed.decision_scene_kinds,
        summary_indices=packed.summary_indices,
        chosen_ordinals=packed.chosen_ordinals,
        action_buckets=packed.action_buckets,
    )


def pack_v8_decisions(
    steps_or_decisions: Sequence[Any],
    policy_flags: Sequence[bool],
    *,
    characters: Sequence[str] | None = None,
    character_order: Mapping[str, int] | None = None,
    chosen_ordinals: Sequence[int] | None = None,
    noncombat_map_depth: int = 5,
    numeric_symbol_set: frozenset[int] = frozenset(),
    owner_tag_perms: Sequence[NDArray[np.int32] | None] | None = None,
) -> tuple[PackedV8Batch, tuple[int, ...]]:
    """Compile decisions into V8 rectangular arrays via single-pass Rust `pack_v8_batch`.

    Returns ``(packed, order)`` where ``order`` maps packed decision index -> original index
    (sorted canonically by ``character_order`` when character experts are enabled).
    """
    n = len(steps_or_decisions)
    if n == 0:
        empty_i32 = np.zeros((0,), dtype=np.int32)
        return (
            PackedV8Batch(
                total_tokens=0,
                cat_ids=np.zeros((0, V8_CAT_SLOTS), dtype=np.int32),
                num_ids=np.zeros((0, V8_NUM_SLOTS), dtype=np.int32),
                num_vals=np.zeros((0, V8_NUM_SLOTS), dtype=np.float32),
                owner_tags=np.zeros((0, V8_TAG_SLOTS), dtype=np.int32),
                owner_slots=np.zeros((0, V8_TAG_SLOTS), dtype=np.int32),
                owner_pos=np.zeros((0, V8_TAG_SLOTS), dtype=np.float32),
                summary_scene_kinds=empty_i32,
                token_starts=(0,),
                output_spans=(),
                character_slices=(),
                policy_count=0,
                k_max=0,
                action_ops=np.zeros((0, 0), dtype=np.int32),
                action_groups=np.zeros((0, 0), dtype=np.int32),
                action_refs=np.zeros((0, 0, V8_ACTION_REF_SLOTS), dtype=np.int32),
                action_scalars=np.zeros((0, 0, V8_ACTION_SCALAR_DIM), dtype=np.float32),
                decision_scene_kinds=empty_i32,
                summary_indices=empty_i32,
                chosen_ordinals=np.zeros((0,), dtype=np.int64) if chosen_ordinals is not None else None,
            ),
            (),
        )

    order = list(range(n))
    if characters is not None and character_order is not None:
        order.sort(key=lambda i: character_order.get(characters[i], len(character_order)))
    elif characters is not None:
        order.sort(key=lambda i: characters[i])

    ordered_items = [steps_or_decisions[i] for i in order]
    ordered_flags = [bool(policy_flags[i]) for i in order]
    ordered_chars = [characters[i] for i in order] if characters is not None else None
    ordered_chosen = (
        [chosen_ordinals[i] for i in order if policy_flags[i]]
        if chosen_ordinals is not None
        else None
    )

    native_entries: list[tuple[Any, Any, bool]] = []
    all_native = True
    for item, flag in zip(ordered_items, ordered_flags, strict=True):
        dec = item.decision if hasattr(item, "decision") else item
        frame = getattr(dec, "native_frame", None)
        scene = getattr(item, "scene", None)
        raw_scene = None if scene is None else getattr(scene, "_native", None)
        if frame is None:
            all_native = False
            break
        if raw_scene is None:
            raw_scene = frame._raw.scene(noncombat_map_depth)
        else:
            raw_scene = raw_scene._raw
        native_entries.append((frame._raw, raw_scene, flag))

    if not all_native:
        decs = [item.decision if hasattr(item, "decision") else item for item in ordered_items]
        packed = _pack_v8_python_fallback(
            decs, ordered_flags, ordered_chars, ordered_chosen, numeric_symbol_set,
        )
        if owner_tag_perms is not None:
            packed = _apply_owner_tag_perms(packed, order, owner_tag_perms)
        return packed, tuple(order)

    ext = load_native_extension()
    raw = ext.pack_v8_batch(native_entries)
    output_spans = tuple((int(a), int(b)) for a, b in raw.output_spans)
    token_starts = tuple(int(x) for x in raw.token_starts.tolist())
    char_slices: list[tuple[str, int, int]] = []
    if ordered_chars is not None:
        cur_char = ordered_chars[0]
        cur_start = 0
        for i, ch in enumerate(ordered_chars):
            if ch != cur_char:
                char_slices.append((cur_char, cur_start, output_spans[i][0]))
                cur_char = ch
                cur_start = output_spans[i][0]
        char_slices.append((cur_char, cur_start, int(raw.total_tokens)))

    chosen_arr = (
        np.asarray(ordered_chosen, dtype=np.int64)
        if ordered_chosen is not None
        else None
    )
    pol_cnt = int(raw.policy_count)
    k_max = int(raw.k_max)
    packed = PackedV8Batch(
        total_tokens=int(raw.total_tokens),
        cat_ids=raw.cat_ids,
        num_ids=raw.num_ids,
        num_vals=raw.num_vals,
        owner_tags=raw.owner_tags,
        owner_slots=raw.owner_slots,
        owner_pos=raw.owner_pos,
        summary_scene_kinds=raw.summary_scene_kinds,
        token_starts=token_starts,
        output_spans=output_spans,
        character_slices=tuple(char_slices),
        policy_count=pol_cnt,
        k_max=k_max,
        action_ops=raw.action_ops,
        action_groups=raw.action_groups,
        action_refs=raw.action_refs.reshape(pol_cnt, k_max, V8_ACTION_REF_SLOTS),
        action_scalars=raw.action_scalars.reshape(pol_cnt, k_max, V8_ACTION_SCALAR_DIM),
        decision_scene_kinds=raw.decision_scene_kinds,
        summary_indices=raw.summary_indices,
        chosen_ordinals=chosen_arr,
        action_buckets=build_action_bucket_plan(raw.action_groups),
    )
    if owner_tag_perms is not None:
        packed = _apply_owner_tag_perms(packed, order, owner_tag_perms)
    return packed, tuple(order)


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticAnchors:
    visible_gather: NDArray[np.int32]
    visible_starts: tuple[int, ...]
    enemy_indices: NDArray[np.int32]
    room_order: NDArray[np.int32]
    room_visible_src: NDArray[np.int32]
    hidden_room_count: int
    hidden_gather: NDArray[np.int32]
    hidden_map_batch: HiddenMapV8 | None
    hidden_map_counts: NDArray[np.int32]
    hidden_map_local_rows: NDArray[np.uint32] | None


_ENEMIES_SECTION = SECTIONS.index("enemies")
_MAP_NODES_SECTION = SECTIONS.index("map_nodes")


def _arr_owned_by(arr: np.ndarray | None, owner: object) -> bool:
    cur: Any = arr
    while isinstance(cur, np.ndarray):
        cur = cur.base
    return cur is owner


def _is_native_critic_inputs(raw_frame: Any, entry: CriticInputs) -> bool:
    if not raw_frame.has_critic:
        return (
            entry.draw_order is None
            and entry.normal_definition_indices is None
            and entry.elite_definition_indices is None
            and entry.enemy_moves is None
            and entry.unknown_rooms is None
        )
    has_any = False
    if entry.draw_order is not None:
        has_any = True
        if not _arr_owned_by(entry.draw_order.card_definition_index, raw_frame):
            return False
    if entry.normal_definition_indices is not None:
        has_any = True
        if not _arr_owned_by(entry.normal_definition_indices, raw_frame):
            return False
    if entry.elite_definition_indices is not None:
        has_any = True
        if not _arr_owned_by(entry.elite_definition_indices, raw_frame):
            return False
    if entry.enemy_moves is not None:
        has_any = True
        if not _arr_owned_by(entry.enemy_moves.enemy_row, raw_frame):
            return False
    if entry.unknown_rooms is not None:
        has_any = True
        if not _arr_owned_by(entry.unknown_rooms.map_node_row, raw_frame):
            return False
    return has_any


def _anchors_from_native_packed(raw: Any) -> PackedCriticAnchors:
    hm = raw.hidden_map_v8
    if hm is None:
        hidden_map_batch = None
    else:
        cat_ids, num_ids, num_vals, row_count = hm
        hidden_map_batch = HiddenMapV8(int(row_count), cat_ids, num_ids, num_vals)
    return PackedCriticAnchors(
        visible_gather=raw.visible_gather,
        visible_starts=tuple(raw.visible_starts),
        enemy_indices=raw.enemy_indices,
        room_order=raw.room_order,
        room_visible_src=raw.room_visible_src,
        hidden_room_count=int(raw.hidden_room_count),
        hidden_gather=raw.hidden_gather,
        hidden_map_batch=hidden_map_batch,
        hidden_map_counts=raw.hidden_map_counts,
        hidden_map_local_rows=raw.hidden_map_local_rows,
    )


def _batch_from_native_packed(raw: Any) -> PackedCriticBatch:
    return PackedCriticBatch(
        lengths=raw.lengths,
        starts=raw.starts,
        availability=raw.availability,
        public_slots=raw.public_slots,
        draw_cards=raw.draw_cards,
        draw_levels=raw.draw_levels,
        draw_positions=raw.draw_positions,
        encounter_ids=raw.encounter_ids,
        encounter_positions=raw.encounter_positions,
        enemy_local_rows=raw.enemy_local_rows,
        enemy_moves=raw.enemy_moves,
        room_local_rows=raw.room_local_rows,
        room_kinds=raw.room_kinds,
        hidden_map_local_rows=raw.hidden_map_local_rows,
        private_slots=raw.private_slots,
        private_kinds=raw.private_kinds,
        draw_next_turn=raw.draw_next_turn,
        room_event_ids=raw.room_event_ids,
    )


def pack_critic_native(
    steps: Sequence[RecipeStep | PreparedRecipeDecision],
    critic_inputs: Sequence[CriticInputs] | None,
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> tuple[PackedCriticAnchors, PackedCriticBatch]:
    """Single-pass Rust Critic anchors + private batch + direct hidden-map CSR packing."""
    ext = load_native_extension()
    entries: list[tuple[Any, Any] | None] = []
    all_native = True
    if critic_inputs is None:
        for step in steps:
            frame = step.decision.native_frame
            native_scene = step.scene._native
            if frame is None or native_scene is None:
                raise RecipeError("pack_critic_native requires native Rust frames and scenes")
            entries.append((frame._raw, native_scene._raw))
    else:
        for step, entry in zip(steps, critic_inputs, strict=True):
            frame = step.decision.native_frame
            native_scene = step.scene._native
            if frame is None or native_scene is None:
                if entry.enemy_moves is not None or entry.unknown_rooms is not None:
                    raise RecipeError("pack_critic_native requires native Rust frames and scenes")
                entries.append(None)
                all_native = False
                continue
            raw_frame = frame._raw
            entries.append((raw_frame, native_scene._raw))
            if all_native and not _is_native_critic_inputs(raw_frame, entry):
                all_native = False
    raw = ext.pack_critic_batch_native(
        list(output_spans), entity_offset, entries, _ENEMIES_SECTION, _MAP_NODES_SECTION,
    )
    anchors = _anchors_from_native_packed(raw)
    if all_native or critic_inputs is None:
        return anchors, _batch_from_native_packed(raw)
    packed = pack_critic_batch(
        anchors.visible_starts,
        critic_inputs,
        hidden_map_counts=anchors.hidden_map_counts,
        hidden_map_local_rows=anchors.hidden_map_local_rows,
    )
    return anchors, packed


def pack_actor_critic_batches(
    batches: Sequence[Any],
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> tuple[PackedCriticAnchors, PackedCriticBatch]:
    """Single-pass Rust Critic packing directly over PyActorBatches with zero PyFrame wrapping."""
    ext = load_native_extension()
    raw_batches = [getattr(batch, "_raw", batch) for batch in batches]
    raw = ext.pack_actor_critic_batches_native(
        raw_batches, list(output_spans), entity_offset, _ENEMIES_SECTION, _MAP_NODES_SECTION,
    )
    return _anchors_from_native_packed(raw), _batch_from_native_packed(raw)

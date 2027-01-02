"""Privileged Critic anchors, hidden-map V8 features, and private-record packing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native import load_native_extension
from autospire.engine.training_vocabulary import SECTIONS
from autospire.recipes import RecipeError

from .critic_inputs import CriticInputs
from .recipe_steps import PreparedRecipeDecision, RecipeStep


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


@dataclass(frozen=True, slots=True, eq=False)
class HiddenMapV8:
    """V8 fixed-width `[R, 32]` hidden map node features for CriticHead."""

    row_count: int
    cat_ids: NDArray[np.int32]
    num_ids: NDArray[np.int32]
    num_vals: NDArray[np.float32]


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
    """Single-pass Rust Critic anchors + private batch + direct hidden-map V8 packing."""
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
    keep_mask: Sequence[bool] | None = None,
) -> tuple[PackedCriticAnchors, PackedCriticBatch]:
    """Single-pass Rust Critic packing directly over PyActorBatches with zero PyFrame wrapping."""
    ext = load_native_extension()
    raw_batches = [getattr(batch, "_raw", batch) for batch in batches]
    if keep_mask is None:
        raw = ext.pack_actor_critic_batches_native(
            raw_batches, list(output_spans), entity_offset, _ENEMIES_SECTION, _MAP_NODES_SECTION,
        )
    else:
        raw = ext.pack_actor_critic_batches_native(
            raw_batches, list(output_spans), entity_offset, _ENEMIES_SECTION, _MAP_NODES_SECTION, list(keep_mask),
        )
    return _anchors_from_native_packed(raw), _batch_from_native_packed(raw)


__all__ = [
    "CriticTokenKind",
    "HiddenMapV8",
    "PackedCriticAnchors",
    "PackedCriticBatch",
    "pack_actor_critic_batches",
    "pack_critic_batch",
    "pack_critic_native",
]

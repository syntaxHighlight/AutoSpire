"""Independent value network for public entity and history rows and private inputs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from math import sqrt

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from autospire.config import DEFAULT_CRITIC_BINS
from autospire.critic_inputs import CriticInputs
from kernels.mlx_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
)

from .layers import PackedReadout, TransformerStack

DEFAULT_HL_GAUSS_SIGMA_RATIO = 0.75


@lru_cache(maxsize=16)
def _hl_gauss_geometry(bins: int) -> tuple[mx.array, mx.array]:
    edges = mx.linspace(0.0, 1.0, bins + 1, dtype=mx.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def hl_gauss_bin_centers(bins: int) -> mx.array:
    """Return uniform bin centers over [0, 1] in FP32."""
    return _hl_gauss_geometry(bins)[1]


def hl_gauss_targets(
    values: mx.array, bins: int, *, sigma_ratio: float = DEFAULT_HL_GAUSS_SIGMA_RATIO,
) -> mx.array:
    """Project scalar targets in [0, 1] into truncated HL-Gauss categorical probabilities."""
    edges, _ = _hl_gauss_geometry(bins)
    sigma = sigma_ratio / bins
    inv_sigma_sqrt2 = 1.0 / (sigma * sqrt(2.0))
    clamped = mx.clip(values.astype(mx.float32), 0.0, 1.0)[..., None]
    cdf = 0.5 * (1.0 + mx.erf((edges - clamped) * inv_sigma_sqrt2))
    probs = cdf[..., 1:] - cdf[..., :-1]
    return probs / mx.maximum(mx.sum(probs, axis=-1, keepdims=True), 1e-12)


def hl_gauss_expected_value(logits: mx.array) -> mx.array:
    """Compute expected remaining progress in [0, 1] from HL-Gauss logits."""
    probs = mx.softmax(logits.astype(mx.float32), axis=-1)
    return mx.sum(probs * hl_gauss_bin_centers(logits.shape[-1]), axis=-1)


def hl_gauss_cross_entropy(
    logits: mx.array, targets: mx.array, *, sigma_ratio: float = DEFAULT_HL_GAUSS_SIGMA_RATIO,
) -> mx.array:
    """Compute per-element HL-Gauss cross-entropy loss in FP32."""
    logits_f32 = logits.astype(mx.float32)
    log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
    target_probs = hl_gauss_targets(targets, logits.shape[-1], sigma_ratio=sigma_ratio)
    return -mx.sum(target_probs * log_probs, axis=-1)


class _TokenKind(IntEnum):
    DRAW = 0
    NORMAL_ENCOUNTER = 1
    ELITE_ENCOUNTER = 2
    ENEMY_MOVE = 3
    UNKNOWN_ROOM = 4


@dataclass(frozen=True, slots=True)
class _PrivateToken:
    slot: int
    count: int
    kind: _TokenKind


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


class CriticHead(nn.Module):
    def __init__(
        self, width: int, move_count: int, *, heads: int, layers: int, feed_forward_width: int,
        definition_width: int | None = None, compute_dtype: mx.Dtype = mx.float32,
        readout_hidden_width: int | None = None, readout_layers: int = 1,
        bins: int = DEFAULT_CRITIC_BINS,
    ) -> None:
        super().__init__()
        if type(bins) is not int or bins < 2:
            raise ValueError("Critic bins must be an integer of at least 2")
        definition_width = width if definition_width is None else definition_width
        readout_width = feed_forward_width if readout_hidden_width is None else readout_hidden_width
        self._compute_dtype = compute_dtype
        self.bins = bins
        self.query = mx.random.normal((1, width), scale=width**-0.5)
        self.history_projection = nn.Linear(width, width, bias=False)
        self.definition_projection = (nn.Identity() if definition_width == width
                                      else nn.Linear(definition_width, width, bias=False))
        self.entity_projection = nn.Linear(width, width, bias=False)
        self.availability = nn.Linear(2 * len(_TokenKind), width)
        self.token_kind = nn.Embedding(len(_TokenKind), width)
        self.draw_position = nn.Embedding(8, width)
        self.encounter_position = nn.Embedding(3, width)
        self.upgrade_projection = nn.Linear(1, width, bias=False)
        self.anchor_position = nn.Linear(1, width, bias=False)
        self.enemy_move = nn.Embedding(move_count, width)
        self.room_kind = nn.Embedding(5, width)
        self.transformer = TransformerStack(width, heads, layers, feed_forward_width) if layers else None
        self.readout_hidden: nn.Linear | nn.Sequential | None
        if readout_layers == 0:
            self.readout_hidden = None
        else:
            first = nn.Linear(width, readout_width)
            self.readout_hidden = first if readout_layers == 1 else nn.Sequential(
                first, *(module for _ in range(readout_layers - 1)
                         for module in (nn.gelu, nn.Linear(readout_width, readout_width))),
            )
        output_width = readout_width if readout_layers else width
        self.readout = nn.Linear(output_width, bins)
        # Keep a new critic's untrained logits near zero (uniform distribution, E[V] = 0.5).
        self.readout.weight = 0.01 * self.readout.weight
        self.readout.bias = mx.zeros_like(self.readout.bias)

    def _anchors_packed(self, vectors: mx.array, rows: mx.array) -> mx.array:
        # Row identity distinguishes otherwise identical public entities.
        positions = mx.log1p(rows.astype(mx.float32))[:, None]
        return self.entity_projection(vectors.astype(mx.float32)) + self.anchor_position(positions)

    def _anchors(self, vectors: Sequence[mx.array], rows: Sequence[mx.array]) -> mx.array:
        return self._anchors_packed(mx.concatenate(vectors), mx.concatenate(rows))

    def _pool_private(self, records: Sequence[mx.array], tokens: Sequence[_PrivateToken]) -> mx.array:
        counts = np.fromiter((token.count for token in tokens), dtype=np.int32, count=len(tokens))
        owners = mx.array(np.repeat(np.arange(len(tokens), dtype=np.int32), counts))
        kinds = mx.array(np.fromiter((token.kind for token in tokens), dtype=np.int32, count=len(tokens)))
        # Nonlinearity binds attributes to their position or public anchor before reducing the records.
        values = nn.gelu(mx.concatenate(records))
        pooled = mx.zeros((len(tokens), values.shape[1]), dtype=mx.float32).at[owners].add(values)
        return pooled / mx.array(counts, dtype=mx.float32)[:, None] + self.token_kind(kinds)

    def _finalize_packed(
        self, values: list[mx.array], slots: NDArray[np.int32], lengths: NDArray[np.int32],
        starts: NDArray[np.int32], queries: mx.array,
    ) -> mx.array:
        packed = mx.concatenate(values)
        gather = np.empty(slots.size, dtype=np.int32)
        gather[slots] = np.arange(slots.size, dtype=np.int32)
        tokens = packed[mx.array(gather)]
        if self.transformer is not None:
            bounds = tuple(starts.tolist())
            blocks = self.transformer.blocks
            head_width = tokens.shape[-1] // blocks[0].self_attention.num_heads
            attention = PackedSceneAttention.for_layout(
                bounds, head_width=head_width, dtype=self._compute_dtype,
            ).bind(mx.array(starts))
            readout = PackedReadout(mx.array(starts[:-1]), packed_scene_readout_attention(
                bounds, tuple(range(len(lengths) + 1)),
            ))
            context = self.transformer.packed(
                tokens, attention, [block.fused_projection(mx.float32) for block in blocks],
                compute_dtype=self._compute_dtype, readout=readout,
            )
        else:
            nonquery = np.ones(slots.size, dtype=np.bool_)
            nonquery[starts[:-1]] = False
            rows = mx.array(np.flatnonzero(nonquery).astype(np.int32))
            owners = mx.array(np.repeat(np.arange(len(lengths), dtype=np.int32), lengths - 1))
            pooled = mx.zeros_like(queries).at[owners].add(nn.gelu(tokens[rows]))
            context = queries + pooled / mx.array(lengths - 1, dtype=mx.float32)[:, None]
        if self.readout_hidden is not None:
            context = nn.gelu(self.readout_hidden(context))
        return self.readout(context).astype(mx.float32)

    def forward_packed(
        self, packed_visible: mx.array, visible_starts: Sequence[int],
        packed_enemy_anchors: mx.array | None, packed_room_anchors: mx.array | None,
        packed_histories: mx.array, history_count_per_decision: int,
        inputs: Sequence[CriticInputs], definition_embedding: nn.Embedding,
    ) -> mx.array:
        """Vectorized batch forward over visible relation-encoded scene tokens and private inputs."""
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
        draw_tokens: list[_PrivateToken] = []
        draw_cards: list[NDArray[np.uint32]] = []
        draw_levels: list[NDArray[np.uint32]] = []
        draw_positions: list[NDArray[np.int32]] = []
        encounter_tokens: list[_PrivateToken] = []
        encounter_ids: list[NDArray[np.uint32]] = []
        encounter_positions: list[NDArray[np.int32]] = []
        enemy_tokens: list[_PrivateToken] = []
        enemy_local_rows: list[NDArray[np.uint32]] = []
        enemy_moves: list[NDArray[np.uint32]] = []
        room_tokens: list[_PrivateToken] = []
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
                draw_tokens.append(_PrivateToken(slot, count, _TokenKind.DRAW))
                draw_cards.append(draw.card_definition_index)
                draw_levels.append(draw.upgrade_level)
                draw_positions.append(np.arange(count, dtype=np.int32))
                slot += 1
            for kind, definitions in ((_TokenKind.NORMAL_ENCOUNTER, normal), (_TokenKind.ELITE_ENCOUNTER, elite)):
                if definitions is not None and (count := definitions.size):
                    encounter_tokens.append(_PrivateToken(slot, count, kind))
                    encounter_ids.append(definitions)
                    encounter_positions.append(np.arange(count, dtype=np.int32))
                    slot += 1
            if moves is not None and (count := moves.enemy_row.size):
                enemy_tokens.append(_PrivateToken(slot, count, _TokenKind.ENEMY_MOVE))
                enemy_local_rows.append(moves.enemy_row)
                enemy_moves.append(moves.move_index)
                slot += 1
            if rooms is not None and (count := rooms.map_node_row.size):
                room_tokens.append(_PrivateToken(slot, count, _TokenKind.UNKNOWN_ROOM))
                room_local_rows.append(rooms.map_node_row)
                room_kinds.append(rooms.room_kind)

        queries = mx.broadcast_to(self.query, (count_decisions, self.query.shape[1]))
        status = self.availability(mx.array(np.asarray(availability, dtype=np.float32)))
        values: list[mx.array] = [queries, status]
        slot_parts: list[NDArray[np.int32]] = [starts[:-1], starts[:-1] + 1]

        if public_slot_ranges:
            values.append(self.entity_projection(packed_visible.astype(mx.float32)))
            slot_parts.append(np.concatenate(public_slot_ranges))

        if history_slot_ranges:
            values.append(self.history_projection(packed_histories.astype(mx.float32)))
            slot_parts.append(np.concatenate(history_slot_ranges))

        records: list[mx.array] = []
        if draw_tokens:
            cards = definition_embedding(mx.array(np.concatenate(draw_cards))).astype(mx.float32)
            levels = mx.array(np.concatenate(draw_levels), dtype=mx.float32)[:, None]
            records.append(self.definition_projection(cards) + self.upgrade_projection(levels)
                           + self.draw_position(mx.array(np.concatenate(draw_positions))))
        if encounter_tokens:
            encounters = definition_embedding(mx.array(np.concatenate(encounter_ids))).astype(mx.float32)
            records.append(self.definition_projection(encounters)
                           + self.encounter_position(mx.array(np.concatenate(encounter_positions))))
        if enemy_tokens:
            assert packed_enemy_anchors is not None
            records.append(self._anchors_packed(packed_enemy_anchors, mx.array(np.concatenate(enemy_local_rows)))
                           + self.enemy_move(mx.array(np.concatenate(enemy_moves))))
        if room_tokens:
            assert packed_room_anchors is not None
            kinds = mx.array(np.concatenate(room_kinds), dtype=mx.int32) - 1
            records.append(self._anchors_packed(packed_room_anchors, mx.array(np.concatenate(room_local_rows)))
                           + self.room_kind(kinds))
        private = (*draw_tokens, *encounter_tokens, *enemy_tokens, *room_tokens)
        if private:
            values.append(self._pool_private(records, private))
            slot_parts.append(np.fromiter((token.slot for token in private), dtype=np.int32, count=len(private)))

        return self._finalize_packed(values, np.concatenate(slot_parts), lengths, starts, queries)

    def __call__(
        self, public_entities: Sequence[mx.array], history_rows: Sequence[mx.array], enemy_sections: Sequence[mx.array],
        map_sections: Sequence[mx.array], inputs: Sequence[CriticInputs], definition_embedding: nn.Embedding,
    ) -> mx.array:
        """Return [N, bins] FP32 HL-Gauss logits for remaining progress."""
        private_counts = [_private_record_counts(entry) for entry in inputs]
        lengths = np.fromiter(
            (_private_token_count(counts) + len(entities) + len(history)
             for counts, entities, history in zip(private_counts, public_entities, history_rows, strict=True)),
            dtype=np.int32, count=len(inputs),
        )
        starts = np.empty(len(lengths) + 1, dtype=np.int32)
        starts[0] = 0
        np.cumsum(lengths, out=starts[1:])
        availability: list[tuple[int, ...]] = []
        entity_slots: list[int] = []
        history_slots: list[int] = []
        draw_tokens: list[_PrivateToken] = []
        draw_cards: list[NDArray[np.uint32]] = []
        draw_levels: list[NDArray[np.uint32]] = []
        draw_positions: list[int] = []
        encounter_tokens: list[_PrivateToken] = []
        encounter_ids: list[NDArray[np.uint32]] = []
        encounter_positions: list[int] = []
        enemy_tokens: list[_PrivateToken] = []
        enemy_vectors: list[mx.array] = []
        enemy_rows: list[mx.array] = []
        enemy_moves: list[NDArray[np.uint32]] = []
        room_tokens: list[_PrivateToken] = []
        room_vectors: list[mx.array] = []
        room_rows: list[mx.array] = []
        room_kinds: list[NDArray[np.uint8]] = []
        for row, (entry, counts, entities, history, enemies, nodes) in enumerate(
            zip(inputs, private_counts, public_entities, history_rows, enemy_sections, map_sections, strict=True)
        ):
            draw, moves, rooms = entry.draw_order, entry.enemy_moves, entry.unknown_rooms
            normal, elite = entry.normal_definition_indices, entry.elite_definition_indices
            availability.append((draw is not None, normal is not None, elite is not None,
                                 moves is not None, rooms is not None, *counts))
            slot = int(starts[row]) + 2
            entity_slots.extend(range(slot, slot + len(entities)))
            slot += len(entities)
            history_slots.extend(range(slot, slot + len(history)))
            slot += len(history)
            if draw is not None and (count := draw.card_definition_index.size):
                draw_tokens.append(_PrivateToken(slot, count, _TokenKind.DRAW))
                draw_cards.append(draw.card_definition_index)
                draw_levels.append(draw.upgrade_level)
                draw_positions.extend(range(count))
                slot += 1
            for kind, definitions in ((_TokenKind.NORMAL_ENCOUNTER, normal), (_TokenKind.ELITE_ENCOUNTER, elite)):
                if definitions is not None and (count := definitions.size):
                    encounter_tokens.append(_PrivateToken(slot, count, kind))
                    encounter_ids.append(definitions)
                    encounter_positions.extend(range(count))
                    slot += 1
            if moves is not None and (count := moves.enemy_row.size):
                enemy_tokens.append(_PrivateToken(slot, count, _TokenKind.ENEMY_MOVE))
                indices = mx.array(moves.enemy_row)
                enemy_vectors.append(enemies[indices])
                enemy_rows.append(indices)
                enemy_moves.append(moves.move_index)
                slot += 1
            if rooms is not None and (count := rooms.map_node_row.size):
                room_tokens.append(_PrivateToken(slot, count, _TokenKind.UNKNOWN_ROOM))
                indices = mx.array(rooms.map_node_row)
                room_vectors.append(nodes[indices])
                room_rows.append(indices)
                room_kinds.append(rooms.room_kind)

        queries = mx.broadcast_to(self.query, (len(inputs), self.query.shape[1]))
        status = self.availability(mx.array(availability, dtype=mx.float32))
        public = self.entity_projection(mx.concatenate(public_entities).astype(mx.float32))
        history = self.history_projection(mx.concatenate(history_rows).astype(mx.float32))
        values = [queries, status, public, history]
        records = []
        if draw_tokens:
            cards = definition_embedding(mx.array(np.concatenate(draw_cards))).astype(mx.float32)
            levels = mx.array(np.concatenate(draw_levels), dtype=mx.float32)[:, None]
            records.append(self.definition_projection(cards) + self.upgrade_projection(levels)
                           + self.draw_position(mx.array(draw_positions)))
        if encounter_tokens:
            encounters = definition_embedding(mx.array(np.concatenate(encounter_ids))).astype(mx.float32)
            records.append(self.definition_projection(encounters) + self.encounter_position(mx.array(encounter_positions)))
        if enemy_tokens:
            records.append(self._anchors(enemy_vectors, enemy_rows) + self.enemy_move(mx.array(np.concatenate(enemy_moves))))
        if room_tokens:
            kinds = mx.array(np.concatenate(room_kinds), dtype=mx.int32) - 1
            records.append(self._anchors(room_vectors, room_rows) + self.room_kind(kinds))
        private = (*draw_tokens, *encounter_tokens, *enemy_tokens, *room_tokens)
        if private:
            values.append(self._pool_private(records, private))

        slots = np.asarray(
            [*starts[:-1].tolist(), *(starts[:-1] + 1).tolist(),
             *entity_slots, *history_slots, *(token.slot for token in private)],
            dtype=np.int32,
        )
        return self._finalize_packed(values, slots, lengths, starts, queries)

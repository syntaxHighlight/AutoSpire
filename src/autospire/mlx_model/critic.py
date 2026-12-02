"""Late fusion of public scene outputs and training-only value inputs."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from autospire.critic_inputs import CriticInputs

from .layers import TransformerStack


class _TokenKind(IntEnum):
    DRAW = 0
    NORMAL_ENCOUNTER = 1
    ELITE_ENCOUNTER = 2
    ENEMY_MOVE = 3
    UNKNOWN_ROOM = 4


def critic_token_count(inputs: CriticInputs) -> int:
    return (
        2  # public query and availability
        + (0 if inputs.draw_order is None else inputs.draw_order.card_definition_index.size)
        + int(inputs.normal_definition_index is not None) + int(inputs.elite_definition_index is not None)
        + (0 if inputs.enemy_moves is None else inputs.enemy_moves.enemy_row.size)
        + (0 if inputs.unknown_rooms is None else inputs.unknown_rooms.map_node_row.size)
    )


class CriticHead(nn.Module):
    def __init__(
        self, public_width: int, move_count: int, *, width: int, heads: int, layers: int, hidden_width: int,
        definition_width: int | None = None, transformer_feed_forward_width: int | None = None,
        readout_hidden_width: int | None = None, readout_layers: int = 1,
    ) -> None:
        super().__init__()
        definition_width = public_width if definition_width is None else definition_width
        feed_forward_width = hidden_width if transformer_feed_forward_width is None else transformer_feed_forward_width
        readout_width = hidden_width if readout_hidden_width is None else readout_hidden_width
        self.query_projection = nn.Linear(public_width, width)
        self.definition_projection = nn.Linear(definition_width, width, bias=False)
        self.entity_projection = nn.Linear(public_width, width, bias=False)
        self.availability = nn.Linear(len(_TokenKind), width)
        self.token_kind = nn.Embedding(len(_TokenKind), width)
        self.draw_position = nn.Embedding(8, width)
        self.upgrade_projection = nn.Linear(1, width, bias=False)
        self.enemy_move = nn.Embedding(move_count, width)
        self.room_kind = nn.Embedding(5, width)
        self.transformer = TransformerStack(width, heads, layers, feed_forward_width, causal=False) if layers else None
        self.readout_hidden: nn.Linear | nn.Sequential | None
        if readout_layers == 0:
            self.readout_hidden = None
        else:
            first = nn.Linear(width, readout_width)
            self.readout_hidden = first if readout_layers == 1 else nn.Sequential(
                first, *(module for _ in range(readout_layers - 1)
                         for module in (nn.gelu, nn.Linear(readout_width, readout_width))),
            )
        self.readout = nn.Linear(readout_width if readout_layers else width, 1)
        # Keep a new critic's untrained predictions small on the progress scale.
        self.readout.weight = 0.01 * self.readout.weight
        self.readout.bias = mx.zeros_like(self.readout.bias)

    def __call__(
        self, public_queries: Sequence[mx.array], enemy_sections: Sequence[mx.array], map_sections: Sequence[mx.array],
        inputs: Sequence[CriticInputs], definition_embedding: nn.Embedding,
    ) -> mx.array:
        lengths = np.fromiter(map(critic_token_count, inputs), dtype=np.int32, count=len(inputs))
        length = int(lengths.max())
        availability: list[tuple[bool, ...]] = []
        draw_slots: list[int] = []
        draw_cards: list[NDArray[np.uint32]] = []
        draw_levels: list[NDArray[np.uint32]] = []
        draw_positions: list[int] = []
        encounter_slots: list[int] = []
        encounter_ids: list[int] = []
        encounter_kinds: list[int] = []
        enemy_slots: list[int] = []
        enemy_vectors: list[mx.array] = []
        enemy_moves: list[NDArray[np.uint32]] = []
        room_slots: list[int] = []
        room_vectors: list[mx.array] = []
        room_kinds: list[NDArray[np.uint8]] = []
        for row, (entry, enemies, nodes) in enumerate(zip(inputs, enemy_sections, map_sections, strict=True)):
            draw, moves, rooms = entry.draw_order, entry.enemy_moves, entry.unknown_rooms
            availability.append((draw is not None, entry.normal_definition_index is not None,
                                 entry.elite_definition_index is not None, moves is not None, rooms is not None))
            slot = row * length + 2
            if draw is not None and (count := draw.card_definition_index.size):
                draw_slots.extend(range(slot, slot + count))
                draw_cards.append(draw.card_definition_index)
                draw_levels.append(draw.upgrade_level)
                draw_positions.extend(range(count))
                slot += count
            for kind, definition in ((_TokenKind.NORMAL_ENCOUNTER, entry.normal_definition_index),
                                     (_TokenKind.ELITE_ENCOUNTER, entry.elite_definition_index)):
                if definition is not None:
                    encounter_slots.append(slot)
                    encounter_ids.append(definition)
                    encounter_kinds.append(kind)
                    slot += 1
            if moves is not None and (count := moves.enemy_row.size):
                enemy_slots.extend(range(slot, slot + count))
                enemy_vectors.append(enemies[mx.array(moves.enemy_row)])
                enemy_moves.append(moves.move_index)
                slot += count
            if rooms is not None and (count := rooms.map_node_row.size):
                room_slots.extend(range(slot, slot + count))
                room_vectors.append(nodes[mx.array(rooms.map_node_row)])
                room_kinds.append(rooms.room_kind)

        queries = self.query_projection(mx.stack(public_queries).astype(mx.float32))
        status = self.availability(mx.array(availability, dtype=mx.float32))
        values = [queries, status]
        if draw_slots:
            cards = definition_embedding(mx.array(np.concatenate(draw_cards))).astype(mx.float32)
            levels = mx.array(np.concatenate(draw_levels), dtype=mx.float32)[:, None]
            values.append(self.definition_projection(cards) + self.upgrade_projection(levels)
                          + self.draw_position(mx.array(draw_positions)) + self.token_kind.weight[_TokenKind.DRAW])
        if encounter_slots:
            encounters = definition_embedding(mx.array(encounter_ids)).astype(mx.float32)
            values.append(self.definition_projection(encounters) + self.token_kind(mx.array(encounter_kinds)))
        if enemy_slots:
            values.append(self.entity_projection(mx.concatenate(enemy_vectors).astype(mx.float32))
                          + self.enemy_move(mx.array(np.concatenate(enemy_moves)))
                          + self.token_kind.weight[_TokenKind.ENEMY_MOVE])
        if room_slots:
            kinds = mx.array(np.concatenate(room_kinds), dtype=mx.int32) - 1
            values.append(self.entity_projection(mx.concatenate(room_vectors).astype(mx.float32))
                          + self.room_kind(kinds) + self.token_kind.weight[_TokenKind.UNKNOWN_ROOM])

        # Grouped projections above touch only valid tokens. Gather them back
        # into each decision's sequence and mask the tail of shorter sequences.
        packed = mx.concatenate(values)
        slots = [*range(0, length * len(inputs), length), *range(1, length * len(inputs), length),
                 *draw_slots, *encounter_slots, *enemy_slots, *room_slots]
        gather = np.zeros((len(inputs), length), dtype=np.int32)
        gather.flat[slots] = np.arange(len(slots), dtype=np.int32)
        tokens = packed[mx.array(gather)]
        valid = mx.arange(length) < mx.array(lengths)[:, None]
        if self.transformer is not None:
            mask = mx.where(valid[:, None, None, :], 0.0, -mx.inf)
            context = self.transformer(tokens, attention_mask=mask)[:, 0]
        else:
            # Activating each token before pooling preserves its content/position
            # interaction even when the optional Transformer has no layers.
            private = mx.where(valid[:, 1:, None], nn.gelu(tokens[:, 1:]), 0.0)
            context = tokens[:, 0] + private.sum(axis=1) / mx.array(lengths - 1, dtype=mx.float32)[:, None]
        if self.readout_hidden is not None:
            context = nn.gelu(self.readout_hidden(context))
        return self.readout(context)[:, 0].astype(mx.float32)

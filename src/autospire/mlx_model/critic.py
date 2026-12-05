"""Independent value network for public entity and history rows and private inputs."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from autospire.critic_inputs import CriticInputs
from kernels.mlx_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
)

from .layers import PackedReadout, TransformerStack


class _TokenKind(IntEnum):
    DRAW = 0
    NORMAL_ENCOUNTER = 1
    ELITE_ENCOUNTER = 2
    ENEMY_MOVE = 3
    UNKNOWN_ROOM = 4


def critic_token_count(inputs: CriticInputs) -> int:
    """Count the query, availability, and private rows in a decision."""
    return (
        2
        + (0 if inputs.draw_order is None else inputs.draw_order.card_definition_index.size)
        + int(inputs.normal_definition_index is not None) + int(inputs.elite_definition_index is not None)
        + (0 if inputs.enemy_moves is None else inputs.enemy_moves.enemy_row.size)
        + (0 if inputs.unknown_rooms is None else inputs.unknown_rooms.map_node_row.size)
    )


class CriticHead(nn.Module):
    def __init__(
        self, width: int, move_count: int, *, heads: int, layers: int, feed_forward_width: int,
        definition_width: int | None = None, compute_dtype: mx.Dtype = mx.float32,
        readout_hidden_width: int | None = None, readout_layers: int = 1,
    ) -> None:
        super().__init__()
        definition_width = width if definition_width is None else definition_width
        readout_width = feed_forward_width if readout_hidden_width is None else readout_hidden_width
        self._compute_dtype = compute_dtype
        self.query = mx.random.normal((1, width), scale=width**-0.5)
        self.history_projection = nn.Linear(width, width, bias=False)
        self.definition_projection = nn.Linear(definition_width, width, bias=False)
        self.entity_projection = nn.Linear(width, width, bias=False)
        self.availability = nn.Linear(len(_TokenKind), width)
        self.token_kind = nn.Embedding(len(_TokenKind), width)
        self.draw_position = nn.Embedding(8, width)
        self.upgrade_projection = nn.Linear(1, width, bias=False)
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
        self.readout = nn.Linear(output_width, 1)
        self.survival_readout = nn.Linear(output_width, 1)
        # Keep a new critic's untrained predictions close to zero.
        for readout in (self.readout, self.survival_readout):
            readout.weight = 0.01 * readout.weight
            readout.bias = mx.zeros_like(readout.bias)

    def __call__(
        self, public_entities: Sequence[mx.array], history_rows: Sequence[mx.array], enemy_sections: Sequence[mx.array],
        map_sections: Sequence[mx.array], inputs: Sequence[CriticInputs], definition_embedding: nn.Embedding,
    ) -> mx.array:
        """Return remaining progress and combat survival in columns 0 and 1."""
        lengths = np.fromiter(
            (critic_token_count(entry) + len(entities) + len(history)
             for entry, entities, history in zip(inputs, public_entities, history_rows, strict=True)),
            dtype=np.int32, count=len(inputs),
        )
        starts = np.empty(len(lengths) + 1, dtype=np.int32)
        starts[0] = 0
        np.cumsum(lengths, out=starts[1:])
        availability: list[tuple[bool, ...]] = []
        entity_slots: list[int] = []
        history_slots: list[int] = []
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
        for row, (entry, entities, history, enemies, nodes) in enumerate(
            zip(inputs, public_entities, history_rows, enemy_sections, map_sections, strict=True)
        ):
            draw, moves, rooms = entry.draw_order, entry.enemy_moves, entry.unknown_rooms
            availability.append((draw is not None, entry.normal_definition_index is not None,
                                 entry.elite_definition_index is not None, moves is not None, rooms is not None))
            slot = int(starts[row]) + 2
            entity_slots.extend(range(slot, slot + len(entities)))
            slot += len(entities)
            history_slots.extend(range(slot, slot + len(history)))
            slot += len(history)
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

        queries = mx.broadcast_to(self.query, (len(inputs), self.query.shape[1]))
        status = self.availability(mx.array(availability, dtype=mx.float32))
        public = self.entity_projection(mx.concatenate(public_entities).astype(mx.float32))
        history = self.history_projection(mx.concatenate(history_rows).astype(mx.float32))
        values = [queries, status, public, history]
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

        # Gather by decision into the shared Transformer block's packed layout.
        packed = mx.concatenate(values)
        slots = [*starts[:-1].tolist(), *(starts[:-1] + 1).tolist(),
                 *entity_slots, *history_slots, *draw_slots, *encounter_slots, *enemy_slots, *room_slots]
        gather = np.empty(len(slots), dtype=np.int32)
        gather[slots] = np.arange(len(slots), dtype=np.int32)
        tokens = packed[mx.array(gather)]
        if self.transformer is not None:
            bounds = tuple(starts.tolist())
            blocks = self.transformer.blocks
            head_width = tokens.shape[-1] // blocks[0].self_attention.num_heads
            attention = PackedSceneAttention.for_layout(
                bounds, head_width=head_width, dtype=self._compute_dtype,
            ).bind(mx.array(starts))
            readout = PackedReadout(mx.array(starts[:-1]), packed_scene_readout_attention(
                bounds, tuple(range(len(inputs) + 1)),
            ))
            context = self.transformer.packed(
                tokens, attention, [block.fused_projection(mx.float32) for block in blocks],
                compute_dtype=self._compute_dtype, readout=readout,
            )
        else:
            nonquery = np.ones(len(slots), dtype=np.bool_)
            nonquery[starts[:-1]] = False
            rows = mx.array(np.flatnonzero(nonquery), dtype=mx.int32)
            owners = mx.array(np.repeat(np.arange(len(inputs), dtype=np.int32), lengths - 1))
            pooled = mx.zeros_like(queries).at[owners].add(nn.gelu(tokens[rows]))
            context = queries + pooled / mx.array(lengths - 1, dtype=mx.float32)[:, None]
        if self.readout_hidden is not None:
            context = nn.gelu(self.readout_hidden(context))
        return mx.concatenate((self.readout(context), self.survival_readout(context)), axis=-1).astype(mx.float32)

"""Independent value network for public entity and history rows and private inputs."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import sqrt

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from autospire.config import DEFAULT_CRITIC_BINS
from autospire.critic_inputs import CriticInputs
from autospire.representation.packing import (
    CriticTokenKind,
    PrivateCriticToken,
    pack_critic_batch,
)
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


class CriticHead(nn.Module):
    def __init__(
        self, width: int, move_count: int, *, heads: int, layers: int, feed_forward_width: int,
        definition_width: int | None = None, compute_dtype: mx.Dtype = mx.float32,
        readout_hidden_width: int | None = None, readout_layers: int = 1,
        bins: int = DEFAULT_CRITIC_BINS,
    ) -> None:
        super().__init__()
        if type(layers) is not int or layers < 1:
            raise ValueError("Critic layers must be an integer of at least 1")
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
        self.availability = nn.Linear(2 * len(CriticTokenKind), width)
        self.token_kind = nn.Embedding(len(CriticTokenKind), width)
        self.draw_position = nn.Embedding(8, width)
        self.encounter_position = nn.Embedding(3, width)
        self.upgrade_projection = nn.Linear(1, width, bias=False)
        self.anchor_position = nn.Linear(1, width, bias=False)
        self.enemy_move = nn.Embedding(move_count, width)
        self.room_kind = nn.Embedding(5, width)
        self.transformer = TransformerStack(width, heads, layers, feed_forward_width)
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

    def _pool_private(self, records: Sequence[mx.array], tokens: Sequence[PrivateCriticToken]) -> mx.array:
        counts = np.fromiter((token.count for token in tokens), dtype=np.int32, count=len(tokens))
        owners = mx.array(np.repeat(np.arange(len(tokens), dtype=np.int32), counts))
        kinds = mx.array(np.fromiter((token.kind for token in tokens), dtype=np.int32, count=len(tokens)))
        # Nonlinearity binds attributes to their position or public anchor before reducing the records.
        values = nn.gelu(mx.concatenate(list(records)))
        pooled = mx.zeros((len(tokens), values.shape[1]), dtype=mx.float32).at[owners].add(values)
        return pooled / mx.array(counts, dtype=mx.float32)[:, None] + self.token_kind(kinds)

    def _finalize_packed(
        self, values: list[mx.array], slots: NDArray[np.int32], lengths: NDArray[np.int32],
        starts: NDArray[np.int32],
    ) -> mx.array:
        packed = mx.concatenate(values)
        gather = np.empty(slots.size, dtype=np.int32)
        gather[slots] = np.arange(slots.size, dtype=np.int32)
        tokens = packed[mx.array(gather)]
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
        if self.readout_hidden is not None:
            context = nn.gelu(self.readout_hidden(context))
        return self.readout(context).astype(mx.float32)

    def forward_packed(
        self, packed_visible: mx.array, visible_starts: Sequence[int],
        packed_enemy_anchors: mx.array | None, packed_room_anchors: mx.array | None,
        packed_histories: mx.array, history_count_per_decision: int,
        inputs: Sequence[CriticInputs], definition_embedding: nn.Embedding,
    ) -> mx.array:
        """Vectorized batch forward over visible scene tokens, histories, and private inputs."""
        packed = pack_critic_batch(visible_starts, history_count_per_decision, inputs)
        queries = mx.broadcast_to(self.query, (len(inputs), self.query.shape[1]))
        status = self.availability(mx.array(packed.availability))
        values: list[mx.array] = [queries, status]
        slot_parts: list[NDArray[np.int32]] = [packed.starts[:-1], packed.starts[:-1] + 1]

        if packed.public_slots is not None:
            values.append(self.entity_projection(packed_visible.astype(mx.float32)))
            slot_parts.append(packed.public_slots)
        if packed.history_slots is not None:
            values.append(self.history_projection(packed_histories.astype(mx.float32)))
            slot_parts.append(packed.history_slots)

        records: list[mx.array] = []
        if packed.draw_cards is not None:
            assert packed.draw_levels is not None and packed.draw_positions is not None
            cards = definition_embedding(mx.array(packed.draw_cards)).astype(mx.float32)
            levels = mx.array(packed.draw_levels, dtype=mx.float32)[:, None]
            records.append(self.definition_projection(cards) + self.upgrade_projection(levels)
                           + self.draw_position(mx.array(packed.draw_positions)))
        if packed.encounter_ids is not None:
            assert packed.encounter_positions is not None
            encounters = definition_embedding(mx.array(packed.encounter_ids)).astype(mx.float32)
            records.append(self.definition_projection(encounters)
                           + self.encounter_position(mx.array(packed.encounter_positions)))
        if packed.enemy_local_rows is not None:
            assert packed_enemy_anchors is not None and packed.enemy_moves is not None
            records.append(self._anchors_packed(packed_enemy_anchors, mx.array(packed.enemy_local_rows))
                           + self.enemy_move(mx.array(packed.enemy_moves)))
        if packed.room_local_rows is not None:
            assert packed_room_anchors is not None and packed.room_kinds is not None
            kinds = mx.array(packed.room_kinds, dtype=mx.int32) - 1
            records.append(self._anchors_packed(packed_room_anchors, mx.array(packed.room_local_rows))
                           + self.room_kind(kinds))
        if packed.private_tokens:
            values.append(self._pool_private(records, packed.private_tokens))
            slot_parts.append(
                np.fromiter((token.slot for token in packed.private_tokens),
                            dtype=np.int32, count=len(packed.private_tokens))
            )

        return self._finalize_packed(values, np.concatenate(slot_parts), packed.lengths, packed.starts)

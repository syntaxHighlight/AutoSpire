"""Independent value network for public entity and history rows and private inputs."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.config import DEFAULT_CRITIC_BINS
from autospire.critic_inputs import CriticInputs
from autospire.representation.packing import (
    CriticTokenKind,
    PrivateCriticToken,
    pack_critic_batch,
)
from kernels.torch_device import pack_indices_to_device, to_device
from kernels.torch_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
)

from .layers import PackedReadout, TransformerLayer, TransformerStack

DEFAULT_HL_GAUSS_SIGMA_RATIO = 0.75


@lru_cache(maxsize=32)
def _hl_gauss_geometry(bins: int, device_str: str) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode(False):
        device = torch.device(device_str)
        edges = torch.linspace(0.0, 1.0, bins + 1, dtype=torch.float32, device=device)
        centers = 0.5 * (edges[:-1] + edges[1:])
        return edges, centers


def hl_gauss_bin_centers(bins: int, *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return uniform bin centers over [0, 1] in FP32."""
    return _hl_gauss_geometry(bins, str(device))[1]


def hl_gauss_targets(
    values: torch.Tensor, bins: int, *, sigma_ratio: float = DEFAULT_HL_GAUSS_SIGMA_RATIO,
) -> torch.Tensor:
    """Project scalar targets in [0, 1] into truncated HL-Gauss categorical probabilities."""
    edges, _ = _hl_gauss_geometry(bins, str(values.device))
    sigma = sigma_ratio / bins
    inv_sigma_sqrt2 = 1.0 / (sigma * sqrt(2.0))
    clamped = values.float().clamp(0.0, 1.0)[..., None]
    cdf = 0.5 * (1.0 + torch.erf((edges - clamped) * inv_sigma_sqrt2))
    probs = cdf[..., 1:] - cdf[..., :-1]
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)


def hl_gauss_expected_value(logits: torch.Tensor) -> torch.Tensor:
    """Compute expected remaining progress in [0, 1] from HL-Gauss logits."""
    probs = F.softmax(logits.float(), dim=-1)
    return torch.sum(probs * hl_gauss_bin_centers(logits.shape[-1], device=logits.device), dim=-1)


def hl_gauss_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, *, sigma_ratio: float = DEFAULT_HL_GAUSS_SIGMA_RATIO,
) -> torch.Tensor:
    """Compute per-element HL-Gauss cross-entropy loss in FP32."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    target_probs = hl_gauss_targets(targets, logits.shape[-1], sigma_ratio=sigma_ratio)
    return -torch.sum(target_probs * log_probs, dim=-1)


class CriticHead(nn.Module):
    def __init__(
        self, width: int, move_count: int, *, heads: int, layers: int, feed_forward_width: int,
        definition_width: int | None = None, compute_dtype: torch.dtype = torch.float32,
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
        self.query = nn.Parameter(torch.randn(1, width) * width**-0.5)
        self.history_projection = nn.Linear(width, width, bias=False)
        self.definition_projection: nn.Module = (
            nn.Identity() if definition_width == width
            else nn.Linear(definition_width, width, bias=False)
        )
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
                first, *(
                    module for _ in range(readout_layers - 1)
                    for module in (nn.GELU(), nn.Linear(readout_width, readout_width))
                ),
            )
        output_width = readout_width if readout_layers else width
        self.readout = nn.Linear(output_width, bins)
        # Keep a new critic's untrained logits near zero (uniform distribution, E[V] = 0.5).
        with torch.no_grad():
            self.readout.weight.mul_(0.01)
            self.readout.bias.zero_()

    def _anchors_packed(self, vectors: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        # Row identity distinguishes otherwise identical public entities.
        positions = torch.log1p(rows.float())[:, None]
        return self.entity_projection(vectors.float()) + self.anchor_position(positions)

    def _pool_private(self, records: Sequence[torch.Tensor], tokens: Sequence[PrivateCriticToken]) -> torch.Tensor:
        device = self.query.device
        counts = np.fromiter((token.count for token in tokens), dtype=np.int32, count=len(tokens))
        owners, kinds = pack_indices_to_device(
            (
                np.repeat(np.arange(len(tokens), dtype=np.int64), counts),
                np.fromiter((token.kind for token in tokens), dtype=np.int64, count=len(tokens)),
            ),
            device, dtype=torch.long,
        )
        # Nonlinearity binds attributes to their position or public anchor before reducing the records.
        values = F.gelu(torch.cat(list(records), dim=0))
        pooled = torch.zeros((len(tokens), values.shape[1]), dtype=torch.float32, device=device)
        pooled.index_add_(0, owners, values)
        return pooled / to_device(counts, device, dtype=torch.float32)[:, None] + self.token_kind(kinds)

    def _finalize_packed(
        self, values: list[torch.Tensor], slots: NDArray[np.int32], lengths: NDArray[np.int32],
        starts: NDArray[np.int32],
    ) -> torch.Tensor:
        device = self.query.device
        packed = torch.cat(values, dim=0)
        gather = np.empty(slots.size, dtype=np.int64)
        gather[slots] = np.arange(slots.size, dtype=np.int64)
        gather_t, starts_long = pack_indices_to_device((gather, starts), device, dtype=torch.long)
        tokens = packed[gather_t]
        bounds = tuple(starts.tolist())
        blocks = self.transformer.blocks
        first = blocks[0]
        assert isinstance(first, TransformerLayer)
        head_width = tokens.shape[-1] // first.self_attention.num_heads
        attention = PackedSceneAttention.for_layout(
            bounds, head_width=head_width, dtype=self._compute_dtype, device=device,
        ).bind(starts_long.to(torch.int32))
        readout = PackedReadout(
            starts_long[:-1],
            packed_scene_readout_attention(bounds, tuple(range(len(lengths) + 1)), device=device),
        )
        context = self.transformer.packed(
            tokens, attention, compute_dtype=self._compute_dtype, readout=readout,
        )
        if self.readout_hidden is not None:
            context = F.gelu(self.readout_hidden(context))
        return self.readout(context).float()

    def forward_packed(
        self, packed_visible: torch.Tensor, visible_starts: Sequence[int],
        packed_enemy_anchors: torch.Tensor | None, packed_room_anchors: torch.Tensor | None,
        packed_histories: torch.Tensor, history_count_per_decision: int,
        inputs: Sequence[CriticInputs], definition_embedding: nn.Embedding,
    ) -> torch.Tensor:
        """Vectorized batch forward over visible scene tokens, histories, and private inputs."""
        device = self.query.device
        packed = pack_critic_batch(visible_starts, history_count_per_decision, inputs)
        queries = self.query.expand(len(inputs), self.query.shape[1])
        status = self.availability(to_device(packed.availability, device, dtype=torch.float32))
        values: list[torch.Tensor] = [queries, status]
        slot_parts: list[NDArray[np.int32]] = [packed.starts[:-1], packed.starts[:-1] + 1]

        if packed.public_slots is not None:
            values.append(self.entity_projection(packed_visible.float()))
            slot_parts.append(packed.public_slots)
        if packed.history_slots is not None:
            values.append(self.history_projection(packed_histories.float()))
            slot_parts.append(packed.history_slots)

        records: list[torch.Tensor] = []
        if packed.draw_cards is not None:
            assert packed.draw_levels is not None and packed.draw_positions is not None
            cards = definition_embedding(torch.as_tensor(packed.draw_cards, dtype=torch.long, device=device)).float()
            levels = torch.as_tensor(packed.draw_levels, dtype=torch.float32, device=device)[:, None]
            records.append(
                self.definition_projection(cards) + self.upgrade_projection(levels)
                + self.draw_position(torch.as_tensor(packed.draw_positions, dtype=torch.long, device=device))
            )
        if packed.encounter_ids is not None:
            assert packed.encounter_positions is not None
            encounters = definition_embedding(
                torch.as_tensor(packed.encounter_ids, dtype=torch.long, device=device),
            ).float()
            records.append(
                self.definition_projection(encounters)
                + self.encounter_position(torch.as_tensor(packed.encounter_positions, dtype=torch.long, device=device))
            )
        if packed.enemy_local_rows is not None:
            assert packed_enemy_anchors is not None and packed.enemy_moves is not None
            records.append(
                self._anchors_packed(packed_enemy_anchors, torch.as_tensor(packed.enemy_local_rows, device=device))
                + self.enemy_move(torch.as_tensor(packed.enemy_moves, dtype=torch.long, device=device))
            )
        if packed.room_local_rows is not None:
            assert packed_room_anchors is not None and packed.room_kinds is not None
            kinds = torch.as_tensor(packed.room_kinds, dtype=torch.long, device=device) - 1
            records.append(
                self._anchors_packed(packed_room_anchors, torch.as_tensor(packed.room_local_rows, device=device))
                + self.room_kind(kinds)
            )
        if packed.private_tokens:
            values.append(self._pool_private(records, packed.private_tokens))
            slot_parts.append(
                np.fromiter((token.slot for token in packed.private_tokens),
                            dtype=np.int32, count=len(packed.private_tokens)),
            )

        return self._finalize_packed(values, np.concatenate(slot_parts), packed.lengths, packed.starts)

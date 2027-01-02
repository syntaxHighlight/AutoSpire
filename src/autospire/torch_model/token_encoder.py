"""V8 fixed-width rectangular Token Encoder (replaces CSR DualEmbeddingBag + SceneEncoder GNN)."""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Self

import torch
from torch import nn

from autospire.representation.scene_layout import OWNER_BIND_ORDER
from autospire.representation.scene_schema import SCENE_KINDS
from kernels.dispatch import fused_owner_tag_tail_enabled, use_scene_kernels
from kernels.nn_ops import relu_squared
from kernels.token_action_ops import fused_owner_tag_tail, structured_token_bag

from .frozen_weights import (
    ComputeBinding,
    ComputeBuffer,
    FrozenLinear,
)
from .layers import policy_linear, policy_norm

_OWNER_TAGS = 128


def parse_compute_dtype(compute_dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(compute_dtype, str):
        if compute_dtype == "bfloat16":
            return torch.bfloat16
        if compute_dtype == "float32":
            return torch.float32
        raise ValueError(f"Unsupported token compute dtype {compute_dtype}")
    if compute_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported token compute dtype {compute_dtype}")
    return compute_dtype


class StructuredTokenEncoder(nn.Module):
    """Fixed-width `[N, 32]` discrete/numeric token encoder + direct `[N, 4]` owner-tag relational binding.

    Eliminates variable-length CSR offsets, `numeric_mask` branching, and `SceneEncoder` GNN scatter-adds.
    Exposes `.embedding` (`nn.Embedding(table_size, width)`) for shared Critic definition lookup and
    vocabulary migration.
    """

    owner_tag_perm: torch.Tensor

    def __init__(
        self,
        table_size: int,
        width: int,
        compute_dtype: torch.dtype | str = torch.float32,
    ) -> None:
        super().__init__()
        resolved = parse_compute_dtype(compute_dtype)
        self.width = width
        self.compute_dtype = resolved
        self.embedding = nn.Embedding(table_size, width)
        self._embedding_buf = ComputeBuffer()

        self.discrete_norm = nn.RMSNorm(width, eps=1e-5)
        self.numeric_norm = nn.RMSNorm(width, eps=1e-5)
        self.numeric_scale = nn.Parameter(torch.ones(width))
        self.normalization = nn.RMSNorm(width, eps=1e-5)
        self.entity_ffn_in = FrozenLinear(width, 2 * width, bias=False, cuda_only=True)
        self.entity_ffn_out = FrozenLinear(2 * width, width, bias=False, cuda_only=True)
        with torch.no_grad():
            nn.init.zeros_(self.entity_ffn_out.weight)

        # Direct 4-slot owner-tag relational binding (zero index_add_ scatter, zero FP32 atomics).
        scale = width**-0.5
        self.owner_tag_embedding = nn.Embedding(_OWNER_TAGS, width)
        with torch.no_grad():
            nn.init.orthogonal_(self.owner_tag_embedding.weight)
            self.owner_tag_embedding.weight.mul_(math.sqrt(width / 2.0))
        self.register_buffer("owner_tag_perm", torch.arange(_OWNER_TAGS, dtype=torch.long), persistent=False)
        self.owner_tag_weight = nn.Parameter(torch.randn(width) * scale)
        self.owner_rel_scale = nn.Embedding(2 * len(OWNER_BIND_ORDER), width)
        self.owner_rel_bias = nn.Embedding(2 * len(OWNER_BIND_ORDER), width)
        self.owner_pos_weight = nn.Parameter(torch.zeros(width))
        with torch.no_grad():
            self.owner_rel_scale.weight.zero_()
            self.owner_rel_bias.weight.zero_()
        self.output_norm = nn.RMSNorm(width, eps=1e-5)

        # Per-scene CLS summary token (replaces 4-way Scene MoE routing with zero-FLOP scene conditioning).
        self.scene_summary_embed = nn.Embedding(len(SCENE_KINDS), width)
        with torch.no_grad():
            nn.init.normal_(self.scene_summary_embed.weight, std=scale)

    def _apply(self, fn: Any, recurse: bool = True) -> Self:
        self._embedding_buf.clear(release=True)
        return super()._apply(fn, recurse=recurse)

    def _compute_bindings(self) -> tuple[ComputeBinding, ...]:
        if self.embedding.weight.is_cuda:
            return ()
        return (ComputeBinding(self._embedding_buf, self.embedding.weight),)

    def preview_subnode_wiring(self) -> tuple[set[str], set[str], list[tuple[str, str]]] | None:
        """Declare parallel discrete/numeric/owner-binding submodule topology for architecture preview."""
        present = {name for name, _ in self.named_children()}
        entries = {"embedding", "owner_tag_embedding", "owner_rel_scale", "owner_rel_bias"} & present
        exits = ({"scene_summary_embed"} & present) or ({"output_norm"} & present)
        edges = [
            (a, b)
            for a, b in (
                ("embedding", "discrete_norm"),
                ("embedding", "numeric_norm"),
                ("discrete_norm", "normalization"),
                ("numeric_norm", "normalization"),
                ("normalization", "entity_ffn_in"),
                ("entity_ffn_in", "entity_ffn_out"),
                ("entity_ffn_out", "output_norm"),
                ("owner_tag_embedding", "output_norm"),
                ("owner_rel_scale", "output_norm"),
                ("owner_rel_bias", "output_norm"),
                ("output_norm", "scene_summary_embed"),
            )
            if a in present and b in present
        ]
        return (entries, exits, edges) if (entries and exits and edges) else None

    def shuffle_owner_tag_perm(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample a fresh permutation and copy in-place so CUDA Graph addresses stay fixed."""
        gen_device = generator.device if generator is not None else torch.device("cpu")
        perm = torch.randperm(_OWNER_TAGS, generator=generator, dtype=torch.long, device=gen_device)
        with torch.inference_mode(False):
            self.owner_tag_perm.copy_(perm.to(self.owner_tag_perm.device))
        return perm.detach().cpu().clone()

    def set_owner_tag_perm(self, perm: torch.Tensor) -> None:
        """Copy a permutation in-place into owner_tag_perm without changing tensor storage."""
        if perm.shape != (_OWNER_TAGS,):
            raise ValueError(f"Expected owner_tag_perm of shape ({_OWNER_TAGS},), got {tuple(perm.shape)}")
        with torch.inference_mode(False):
            self.owner_tag_perm.copy_(perm.to(device=self.owner_tag_perm.device, dtype=torch.long))

    @contextmanager
    def canonical_owner_tags(self) -> Generator[None]:
        saved = self.owner_tag_perm.clone()
        with torch.inference_mode(False):
            self.owner_tag_perm.copy_(torch.arange(_OWNER_TAGS, dtype=torch.long, device=self.owner_tag_perm.device))
        try:
            yield
        finally:
            with torch.inference_mode(False):
                self.owner_tag_perm.copy_(saved)

    def _combine_and_normalize(self, disc: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        if disc.is_cuda and use_scene_kernels(disc.device):
            from kernels._triton_learner import dual_channel_norm

            return dual_channel_norm(
                disc, num, self.discrete_norm, self.numeric_norm, self.numeric_scale,
                self.normalization, out_dtype=self.compute_dtype,
            )
        rows = (
            policy_norm(self.discrete_norm, disc.float())
            + policy_norm(self.numeric_norm, num.float()) * self.numeric_scale.float()
        )
        return policy_norm(self.normalization, rows, out_dtype=self.compute_dtype)

    def _apply_entity_ffn(self, rows: torch.Tensor) -> torch.Tensor:
        if rows.is_cuda and rows.dtype != self.compute_dtype:
            rows = rows.to(self.compute_dtype)
        proj_dtype = self.compute_dtype if rows.is_cuda else torch.float32
        proj = policy_linear(self.entity_ffn_in, rows if rows.dtype == proj_dtype else rows.to(proj_dtype))
        hidden = relu_squared(proj)
        delta = policy_linear(self.entity_ffn_out, hidden)
        rows = rows + (delta if delta.dtype == rows.dtype else delta.to(rows.dtype))
        return rows if rows.dtype == self.compute_dtype else rows.to(self.compute_dtype)

    def encode_flat(
        self,
        cat_ids: torch.Tensor,
        num_ids: torch.Tensor,
        num_vals: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `[N, K_cat]` discrete + `[N, K_num]` numeric rows without owner tags (used for Critic hidden map)."""
        if cat_ids.shape[0] == 0:
            return torch.zeros((0, self.width), dtype=self.compute_dtype, device=self.embedding.weight.device)
        disc, num = structured_token_bag(
            cat_ids, num_ids, num_vals, self.embedding.weight, out_dtype=self.compute_dtype,
        )
        return self._apply_entity_ffn(self._combine_and_normalize(disc, num))

    def _owner_tag_tail(
        self,
        x: torch.Tensor,
        owner_tags: torch.Tensor,
        owner_slots: torch.Tensor,
        owner_pos: torch.Tensor,
        summary_scene_kinds: torch.Tensor,
    ) -> torch.Tensor:
        if fused_owner_tag_tail_enabled(x.device) and self.output_norm.weight is not None:
            eps = float(torch.finfo(torch.float32).eps if self.output_norm.eps is None else self.output_norm.eps)
            return fused_owner_tag_tail(
                x,
                owner_tags,
                owner_slots,
                owner_pos,
                summary_scene_kinds,
                self.owner_tag_perm,
                self.owner_tag_embedding.weight,
                self.owner_tag_weight,
                self.owner_rel_scale.weight,
                self.owner_rel_bias.weight,
                self.owner_pos_weight,
                self.output_norm.weight,
                self.scene_summary_embed.weight,
                eps,
                self.compute_dtype,
            )

        # Pure-PyTorch fallback (CPU / unit tests / kill-switch):
        valid_tag = owner_tags >= 0
        safe_tags = owner_tags.clamp(0, _OWNER_TAGS - 1).long()
        perm_tags = self.owner_tag_perm[safe_tags]
        max_slot = self.owner_rel_scale.num_embeddings - 1
        safe_slots = owner_slots.clamp(0, max_slot).long()

        tag_vec = self.owner_tag_embedding(perm_tags).float() * self.owner_tag_weight.float()
        rel_scale = self.owner_rel_scale(safe_slots).float()
        rel_bias = self.owner_rel_bias(safe_slots).float()
        pos_term = owner_pos.float().unsqueeze(-1) * self.owner_pos_weight.float()
        bound = (tag_vec * (1.0 + rel_scale) + rel_bias + pos_term) * valid_tag.float().unsqueeze(-1)
        tag_delta = bound.sum(dim=1)
        encoded = policy_norm(self.output_norm, x.float() + tag_delta, out_dtype=self.compute_dtype)

        # Substitute per-scene CLS summary embedding on summary rows (`summary_scene_kinds >= 0`).
        is_summary = summary_scene_kinds >= 0
        safe_scenes = summary_scene_kinds.clamp(0, self.scene_summary_embed.num_embeddings - 1).long()
        summaries = self.scene_summary_embed(safe_scenes).to(encoded.dtype)
        return torch.where(is_summary.unsqueeze(-1), summaries, encoded)

    def forward(
        self,
        cat_ids: torch.Tensor,
        num_ids: torch.Tensor,
        num_vals: torch.Tensor,
        owner_tags: torch.Tensor,
        owner_slots: torch.Tensor,
        owner_pos: torch.Tensor,
        summary_scene_kinds: torch.Tensor,
    ) -> torch.Tensor:
        """Encode full backbone token sequence `[N, D]` directly in final backbone order (CLS + entities)."""
        n_rows = cat_ids.shape[0]
        if n_rows == 0:
            return torch.zeros((0, self.width), dtype=self.compute_dtype, device=self.embedding.weight.device)

        x = self.encode_flat(cat_ids, num_ids, num_vals)
        return self._owner_tag_tail(x, owner_tags, owner_slots, owner_pos, summary_scene_kinds)

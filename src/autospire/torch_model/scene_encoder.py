"""Normalized leaf folding (shared projection + FiLM), owner-tag binding, bidirectional relations, and map propagation."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.representation.scene_layout import LEAF_FOLD_KINDS, SceneEncoding
from kernels.torch_device import pack_floats_to_device, pack_indices_to_device

from .layers import policy_linear, policy_norm, sinusoidal_positions

_FOLD_KIND_IDS = {kind: idx for idx, kind in enumerate(LEAF_FOLD_KINDS)}


def _edge_inv_sqrt(total_rows: int, targets: NDArray[np.int64]) -> NDArray[np.float32]:
    """Precompute per-edge 1/sqrt(deg[target]) weights on CPU so scatter uses one GPU index_add_."""
    counts = np.bincount(targets, minlength=total_rows)
    inv_sqrt = np.zeros(total_rows, dtype=np.float32)
    nonzero = counts > 0
    inv_sqrt[nonzero] = (1.0 / np.sqrt(counts[nonzero])).astype(np.float32)
    return inv_sqrt[targets]


def _scatter_weighted(
    total_rows: int, targets: torch.Tensor, messages: torch.Tensor, weights: torch.Tensor, width: int,
) -> torch.Tensor:
    summed = torch.zeros((total_rows, width), dtype=torch.float32, device=messages.device)
    summed.index_add_(0, targets, messages.float() * weights[:, None])
    return summed


class SceneEncoder(nn.Module):
    def __init__(self, width: int, relation_ids: dict[str, int]) -> None:
        super().__init__()
        self._relation_ids = relation_ids
        scale = width**-0.5
        self.relation_embeddings = nn.Embedding(len(relation_ids), width)
        self.relation_source = nn.Linear(width, width, bias=False)
        self.relation_target = nn.Linear(width, width, bias=False)
        self.reverse_relation_bias = nn.Parameter(torch.randn(width) * scale)
        self.relation_position = nn.Parameter(torch.randn(width) * scale)
        self.owner_tag_weight = nn.Parameter(torch.randn(width) * scale)
        # Single shared fold projection with per-kind FiLM modulation collapses up to 10 GEMMs/depth into 1.
        self.fold_projection = nn.Linear(width, width, bias=False)
        self.fold_kind_scale = nn.Embedding(len(LEAF_FOLD_KINDS), width)
        self.fold_kind_bias = nn.Embedding(len(LEAF_FOLD_KINDS), width)
        with torch.no_grad():
            self.fold_kind_scale.weight.zero_()
            self.fold_kind_bias.weight.zero_()
        self.map_up = nn.Linear(width, width, bias=False)
        self.map_down = nn.Linear(width, width, bias=False)
        self.output_norm = nn.RMSNorm(width, eps=1e-5)

    def rollout_work(self, layout: SceneEncoding) -> int:
        return layout.message_count

    def _fold(self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: torch.Tensor) -> torch.Tensor:
        max_depth = max((len(layout.folds) for layout in layouts), default=0)
        if not max_depth:
            return entities
        total_rows, width = entities.shape
        device = entities.device
        rel_pos = self.relation_position.float()
        kind_ids_map = _FOLD_KIND_IDS
        for depth in range(max_depth):
            sources: list[int] = []
            targets: list[int] = []
            kinds: list[int] = []
            positions: list[int] = []
            for layout, start in zip(layouts, starts, strict=True):
                if depth < len(layout.folds):
                    for edge in layout.folds[depth]:
                        sources.append(start + edge.source)
                        targets.append(start + edge.target)
                        kinds.append(kind_ids_map[edge.kind])
                        positions.append(0 if edge.position is None else edge.position + 1)
            if not sources:
                continue
            src_np = np.asarray(sources, dtype=np.int64)
            pos_np = np.asarray(positions, dtype=np.float32)
            pos_mod_np = (pos_np / (1.0 + pos_np)).astype(np.float32)
            edge_scale_np = _edge_inv_sqrt(total_rows, src_np)
            src_idx, tgt_idx, kind_idx = pack_indices_to_device((src_np, targets, kinds), device, dtype=torch.long)
            (pos_mod, edge_scale) = pack_floats_to_device((pos_mod_np, edge_scale_np), device)
            # Bounded position modulation + per-kind FiLM scale/bias with a single shared GEMM.
            order = 1.0 + self.fold_kind_scale(kind_idx).float() + pos_mod[:, None] * rel_pos
            projected = policy_linear(self.fold_projection, entities[tgt_idx] * order)
            messages = F.silu(projected + self.fold_kind_bias(kind_idx).float())
            entities = entities + _scatter_weighted(total_rows, src_idx, messages, edge_scale, width)
        return entities

    def _apply_owner_tags(
        self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: torch.Tensor,
    ) -> torch.Tensor:
        rows: list[int] = []
        tags: list[int] = []
        for layout, start in zip(layouts, starts, strict=True):
            for row, tag in layout.owner_tags:
                rows.append(start + row)
                tags.append(tag)
        if not rows:
            return entities
        width = entities.shape[1]
        device = entities.device
        max_tag = max(tags)
        table = sinusoidal_positions(max_tag + 1, width, torch.float32, device=device) * self.owner_tag_weight.float()
        row_idx, tag_idx = pack_indices_to_device((rows, tags), device, dtype=torch.long)
        return entities.index_add(0, row_idx, table[tag_idx])

    def _propagate_map(
        self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: torch.Tensor,
    ) -> torch.Tensor:
        max_hops = max((layout.map_hops for layout in layouts), default=0)
        if not max_hops:
            return entities
        total_rows, width = entities.shape
        device = entities.device
        for hop in range(max_hops):
            parents: list[int] = []
            children: list[int] = []
            for layout, start in zip(layouts, starts, strict=True):
                if hop < layout.map_hops and layout.map_edges:
                    for src, dst in layout.map_edges:
                        parents.append(start + src)
                        children.append(start + dst)
            if not parents:
                continue
            p_np = np.asarray(parents, dtype=np.int64)
            c_np = np.asarray(children, dtype=np.int64)
            p_scale_np = 0.5 * _edge_inv_sqrt(total_rows, p_np)
            c_scale_np = 0.5 * _edge_inv_sqrt(total_rows, c_np)
            p_idx, c_idx = pack_indices_to_device((p_np, c_np), device, dtype=torch.long)
            p_scale, c_scale = pack_floats_to_device((p_scale_np, c_scale_np), device)
            up_msg = F.silu(policy_linear(self.map_up, entities[c_idx])) * p_scale[:, None]
            down_msg = F.silu(policy_linear(self.map_down, entities[p_idx])) * c_scale[:, None]
            update = torch.zeros((total_rows, width), dtype=torch.float32, device=device)
            update.index_add_(0, torch.cat((p_idx, c_idx), dim=0), torch.cat((up_msg, down_msg), dim=0))
            entities = entities + update
        return entities

    def _relate(
        self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: torch.Tensor,
    ) -> torch.Tensor:
        sources: list[int] = []
        targets: list[int] = []
        kinds: list[int] = []
        positions: list[int] = []
        relation_ids = self._relation_ids
        for layout, start in zip(layouts, starts, strict=True):
            for edge in layout.relations:
                sources.append(start + edge.source)
                targets.append(start + edge.target)
                kinds.append(relation_ids[edge.kind])
                positions.append(0 if edge.position is None else edge.position + 1)
        if not sources:
            return entities
        total_rows, width = entities.shape
        device = entities.device
        src_np = np.asarray(sources, dtype=np.int64)
        tgt_np = np.asarray(targets, dtype=np.int64)
        pos_np = np.asarray(positions, dtype=np.float32)
        pos_mod_np = (pos_np / (1.0 + pos_np)).astype(np.float32)
        src_scale_np = 0.5 * _edge_inv_sqrt(total_rows, src_np)
        tgt_scale_np = 0.5 * _edge_inv_sqrt(total_rows, tgt_np)
        src_idx, tgt_idx, kind_idx = pack_indices_to_device((src_np, tgt_np, kinds), device, dtype=torch.long)
        pos_mod, src_scale, tgt_scale = pack_floats_to_device((pos_mod_np, src_scale_np, tgt_scale_np), device)
        bias = self.relation_embeddings(kind_idx).float() + pos_mod[:, None] * self.relation_position.float()
        # Bidirectional degree-normalized message passing: child->owner and owner->child.
        edge_count = len(sources)
        if total_rows <= 2 * edge_count:
            all_src = policy_linear(self.relation_source, entities)
            all_tgt = policy_linear(self.relation_target, entities)
            fwd_sum = all_src[src_idx] + all_tgt[tgt_idx]
            bwd_sum = all_src[tgt_idx] + all_tgt[src_idx]
        else:
            both = torch.cat((entities[src_idx], entities[tgt_idx]), dim=0)
            proj_s = policy_linear(self.relation_source, both)
            proj_t = policy_linear(self.relation_target, both)
            fwd_sum = proj_s[:edge_count] + proj_t[edge_count:]
            bwd_sum = proj_s[edge_count:] + proj_t[:edge_count]
        msg_fwd = torch.tanh(fwd_sum + bias) * src_scale[:, None]
        msg_bwd = torch.tanh(bwd_sum + bias + self.reverse_relation_bias.float()) * tgt_scale[:, None]
        update = torch.zeros((total_rows, width), dtype=torch.float32, device=device)
        update.index_add_(0, torch.cat((src_idx, tgt_idx), dim=0), torch.cat((msg_fwd, msg_bwd), dim=0))
        return entities + update

    def encode_raw(
        self, layouts: Sequence[SceneEncoding], entities: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Encode leaf folds, owner tags, map topology, bidirectional relations, and output norm."""
        starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
        if not layouts:
            return entities, starts
        if starts[-1] != len(entities):
            raise ValueError("Packed entity rows must match the scene encoding row counts")
        # Stay in FP32 across all message-passing stages to avoid repeated BF16 round-trip rounding.
        dtype = entities.dtype
        cur = entities.float()
        cur = self._fold(layouts, starts[:-1], cur)
        cur = self._apply_owner_tags(layouts, starts[:-1], cur)
        cur = self._propagate_map(layouts, starts[:-1], cur)
        cur = self._relate(layouts, starts[:-1], cur)
        cur = policy_norm(self.output_norm, cur)
        return cur.to(dtype), starts

"""Normalized leaf folding, owner-tag binding, bidirectional relations, and map propagation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch import nn

from autospire.representation.scene_layout import LEAF_FOLD_KINDS, SceneEncoding
from kernels.torch_device import pack_indices_to_device

from .layers import policy_linear, policy_norm, sinusoidal_positions


def _scatter_sqrt_norm(
    total_rows: int, targets: torch.Tensor, messages: torch.Tensor, width: int,
) -> torch.Tensor:
    """Sum `messages` into `targets` and divide each touched row by sqrt(degree) on device."""
    device = messages.device
    summed = torch.zeros((total_rows, width), dtype=torch.float32, device=device)
    summed.index_add_(0, targets, messages.float())
    counts = torch.zeros((total_rows,), dtype=torch.float32, device=device)
    counts.index_add_(0, targets, torch.ones((targets.shape[0],), dtype=torch.float32, device=device))
    inv_sqrt = torch.where(counts > 0.0, torch.rsqrt(counts.clamp(min=1.0)), torch.zeros_like(counts))
    return summed * inv_sqrt[:, None]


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
        self.fold_projection = nn.ModuleDict({kind: nn.Linear(width, width, bias=False) for kind in LEAF_FOLD_KINDS})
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
        for depth in range(max_depth):
            routes: defaultdict[str, list[tuple[int, int, int]]] = defaultdict(list)
            for layout, start in zip(layouts, starts, strict=True):
                if depth < len(layout.folds):
                    for edge in layout.folds[depth]:
                        position = 0 if edge.position is None else edge.position + 1
                        routes[edge.kind].append((start + edge.source, start + edge.target, position))
            if not routes:
                continue
            route_items = list(routes.items())
            packed_arrays: list[Sequence[int]] = []
            owners: list[int] = []
            for _, edges in route_items:
                source, target, position = zip(*edges, strict=True)
                owners.extend(source)
                packed_arrays.append(target)
                packed_arrays.append(position)
            packed_arrays.append(owners)
            transferred = pack_indices_to_device(packed_arrays, device, dtype=torch.long)
            owner_idx = transferred[-1]
            messages: list[torch.Tensor] = []
            for idx_i, (kind, _) in enumerate(route_items):
                target_idx = transferred[2 * idx_i]
                pos = transferred[2 * idx_i + 1].float()[:, None]
                child = entities[target_idx]
                # Bounded position modulation prevents unbounded growth at high sibling counts.
                order = 1.0 + (pos / (1.0 + pos)) * rel_pos
                proj = self.fold_projection[kind]
                assert isinstance(proj, nn.Linear)
                messages.append(F.silu(policy_linear(proj, child * order)))
            update = _scatter_sqrt_norm(total_rows, owner_idx, torch.cat(messages, dim=0), width)
            entities = entities + update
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
            p_idx, c_idx = pack_indices_to_device((parents, children), device, dtype=torch.long)
            up_msg = F.silu(policy_linear(self.map_up, entities[c_idx]))
            down_msg = F.silu(policy_linear(self.map_down, entities[p_idx]))
            up_update = _scatter_sqrt_norm(total_rows, p_idx, up_msg, width)
            down_update = _scatter_sqrt_norm(total_rows, c_idx, down_msg, width)
            entities = entities + 0.5 * (up_update + down_update)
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
        src_idx, tgt_idx, kind_idx, pos_idx = pack_indices_to_device(
            (sources, targets, kinds, positions), device, dtype=torch.long,
        )
        pos = pos_idx.float()[:, None]
        bias = (
            self.relation_embeddings(kind_idx).float()
            + (pos / (1.0 + pos)) * self.relation_position.float()
        )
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
        msg_fwd = torch.tanh(fwd_sum + bias)
        msg_bwd = torch.tanh(bwd_sum + bias + self.reverse_relation_bias.float())
        upd_fwd = _scatter_sqrt_norm(total_rows, src_idx, msg_fwd, width)
        upd_bwd = _scatter_sqrt_norm(total_rows, tgt_idx, msg_bwd, width)
        return entities + 0.5 * (upd_fwd + upd_bwd)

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

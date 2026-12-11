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
        self._width = width
        self._sinusoidal_cache: torch.Tensor | None = None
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

    def _owner_tag_table(self, length: int, device: torch.device) -> torch.Tensor:
        cached = self._sinusoidal_cache
        if cached is not None and cached.device == device and cached.shape[0] >= length:
            return cached[:length]
        capacity = max(length, 64)
        table = sinusoidal_positions(capacity, self._width, torch.float32, device=device)
        self._sinusoidal_cache = table
        return table[:length]

    def encode_raw(
        self, layouts: Sequence[SceneEncoding], entities: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Encode leaf folds, owner tags, map topology, bidirectional relations, and output norm."""
        starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
        if not layouts:
            return entities, starts
        if starts[-1] != len(entities):
            raise ValueError("Packed entity rows must match the scene encoding row counts")

        total_rows, width = entities.shape
        device = entities.device
        scene_starts = starts[:-1]

        # Collect all index and float buffers across all stages so host->device uses at most 2 transfers total.
        int_bufs: list[NDArray[np.int64] | Sequence[int]] = []
        flt_bufs: list[NDArray[np.float32]] = []

        def add_int(arr: NDArray[np.int64] | Sequence[int]) -> int:
            idx = len(int_bufs)
            int_bufs.append(arr)
            return idx

        def add_flt(arr: NDArray[np.float32]) -> int:
            idx = len(flt_bufs)
            flt_bufs.append(arr)
            return idx

        # 1. Leaf fold depths
        max_depth = max((len(layout.folds) for layout in layouts), default=0)
        fold_specs: list[tuple[int, int, int, int, int]] = []
        kind_ids_map = _FOLD_KIND_IDS
        for depth in range(max_depth):
            sources: list[int] = []
            targets: list[int] = []
            kinds: list[int] = []
            positions: list[int] = []
            for layout, start in zip(layouts, scene_starts, strict=True):
                if depth < len(layout.folds):
                    for edge in layout.folds[depth]:
                        sources.append(start + edge.source)
                        targets.append(start + edge.target)
                        kinds.append(kind_ids_map[edge.kind])
                        positions.append(0 if edge.position is None else edge.position + 1)
            if sources:
                src_np = np.asarray(sources, dtype=np.int64)
                pos_np = np.asarray(positions, dtype=np.float32)
                fold_specs.append((
                    add_int(src_np),
                    add_int(targets),
                    add_int(kinds),
                    add_flt((pos_np / (1.0 + pos_np)).astype(np.float32)),
                    add_flt(_edge_inv_sqrt(total_rows, src_np)),
                ))

        # 2. Owner tags
        tag_rows: list[int] = []
        tag_vals: list[int] = []
        for layout, start in zip(layouts, scene_starts, strict=True):
            for row, tag in layout.owner_tags:
                tag_rows.append(start + row)
                tag_vals.append(tag)
        owner_spec: tuple[int, int, int] | None = (
            (add_int(tag_rows), add_int(tag_vals), max(tag_vals) + 1) if tag_rows else None
        )

        # 3. Map topology propagation
        max_hops = max((layout.map_hops for layout in layouts), default=0)
        map_specs: list[tuple[int, int, int, int]] = []
        for hop in range(max_hops):
            parents: list[int] = []
            children: list[int] = []
            for layout, start in zip(layouts, scene_starts, strict=True):
                if hop < layout.map_hops and layout.map_edges:
                    for src, dst in layout.map_edges:
                        parents.append(start + src)
                        children.append(start + dst)
            if parents:
                p_np = np.asarray(parents, dtype=np.int64)
                c_np = np.asarray(children, dtype=np.int64)
                map_specs.append((
                    add_int(p_np),
                    add_int(c_np),
                    add_flt(0.5 * _edge_inv_sqrt(total_rows, p_np)),
                    add_flt(0.5 * _edge_inv_sqrt(total_rows, c_np)),
                ))

        # 4. Bidirectional relations
        rel_src: list[int] = []
        rel_tgt: list[int] = []
        rel_kind: list[int] = []
        rel_pos: list[int] = []
        relation_ids = self._relation_ids
        for layout, start in zip(layouts, scene_starts, strict=True):
            for edge in layout.relations:
                rel_src.append(start + edge.source)
                rel_tgt.append(start + edge.target)
                rel_kind.append(relation_ids[edge.kind])
                rel_pos.append(0 if edge.position is None else edge.position + 1)
        rel_spec: tuple[int, int, int, int, int, int, int] | None = None
        if rel_src:
            src_np = np.asarray(rel_src, dtype=np.int64)
            tgt_np = np.asarray(rel_tgt, dtype=np.int64)
            pos_np = np.asarray(rel_pos, dtype=np.float32)
            rel_spec = (
                add_int(src_np),
                add_int(tgt_np),
                add_int(rel_kind),
                add_flt((pos_np / (1.0 + pos_np)).astype(np.float32)),
                add_flt(0.5 * _edge_inv_sqrt(total_rows, src_np)),
                add_flt(0.5 * _edge_inv_sqrt(total_rows, tgt_np)),
                len(rel_src),
            )

        int_t = pack_indices_to_device(int_bufs, device, dtype=torch.long) if int_bufs else ()
        flt_t = pack_floats_to_device(flt_bufs, device) if flt_bufs else ()

        # Stay in FP32 across all message-passing stages to avoid repeated BF16 round-trip rounding.
        dtype = entities.dtype
        cur = entities.float()

        if fold_specs:
            rel_pos_w = self.relation_position.float()
            for i_src, i_tgt, i_kind, f_pos, f_scale in fold_specs:
                kind_idx = int_t[i_kind]
                order = 1.0 + self.fold_kind_scale(kind_idx).float() + flt_t[f_pos][:, None] * rel_pos_w
                projected = policy_linear(self.fold_projection, cur[int_t[i_tgt]] * order)
                messages = F.silu(projected + self.fold_kind_bias(kind_idx).float())
                cur = cur + _scatter_weighted(total_rows, int_t[i_src], messages, flt_t[f_scale], width)

        if owner_spec is not None:
            i_rows, i_tags, table_len = owner_spec
            table = self._owner_tag_table(table_len, device) * self.owner_tag_weight.float()
            cur = cur.index_add(0, int_t[i_rows], table[int_t[i_tags]])

        for i_p, i_c, f_ps, f_cs in map_specs:
            p_idx, c_idx = int_t[i_p], int_t[i_c]
            up_msg = F.silu(policy_linear(self.map_up, cur[c_idx])) * flt_t[f_ps][:, None]
            down_msg = F.silu(policy_linear(self.map_down, cur[p_idx])) * flt_t[f_cs][:, None]
            update = torch.zeros((total_rows, width), dtype=torch.float32, device=device)
            update.index_add_(0, torch.cat((p_idx, c_idx), dim=0), torch.cat((up_msg, down_msg), dim=0))
            cur = cur + update

        if rel_spec is not None:
            i_src, i_tgt, i_kind, f_pos, f_ss, f_ts, edge_count = rel_spec
            src_idx, tgt_idx, kind_idx = int_t[i_src], int_t[i_tgt], int_t[i_kind]
            bias = self.relation_embeddings(kind_idx).float() + flt_t[f_pos][:, None] * self.relation_position.float()
            if total_rows <= 2 * edge_count:
                all_src = policy_linear(self.relation_source, cur)
                all_tgt = policy_linear(self.relation_target, cur)
                fwd_sum = all_src[src_idx] + all_tgt[tgt_idx]
                bwd_sum = all_src[tgt_idx] + all_tgt[src_idx]
            else:
                both = torch.cat((cur[src_idx], cur[tgt_idx]), dim=0)
                proj_s = policy_linear(self.relation_source, both)
                proj_t = policy_linear(self.relation_target, both)
                fwd_sum = proj_s[:edge_count] + proj_t[edge_count:]
                bwd_sum = proj_s[edge_count:] + proj_t[:edge_count]
            msg_fwd = torch.tanh(fwd_sum + bias) * flt_t[f_ss][:, None]
            msg_bwd = torch.tanh(bwd_sum + bias + self.reverse_relation_bias.float()) * flt_t[f_ts][:, None]
            update = torch.zeros((total_rows, width), dtype=torch.float32, device=device)
            update.index_add_(0, torch.cat((src_idx, tgt_idx), dim=0), torch.cat((msg_fwd, msg_bwd), dim=0))
            cur = cur + update

        cur = policy_norm(self.output_norm, cur)
        return cur.to(dtype), starts

"""Normalized leaf folding (shared projection + FiLM), owner-tag binding, bidirectional relations, and map propagation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class _CompiledSceneEdges:
    """Pre-vectorized per-scene NumPy edge arrays built on prepare worker threads."""

    fold_depths: tuple[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]] | None, ...]
    tag_rows: NDArray[np.int64] | None
    tag_vals: NDArray[np.int64] | None
    max_tag: int
    map_src: NDArray[np.int64] | None
    map_dst: NDArray[np.int64] | None
    map_hops: int
    rel_src: NDArray[np.int64] | None
    rel_tgt: NDArray[np.int64] | None
    rel_kind: NDArray[np.int64] | None
    rel_pos_mod: NDArray[np.float32] | None


def _compile_scene_edges(layout: SceneEncoding, relation_ids: dict[str, int]) -> _CompiledSceneEdges:
    cached = layout._compiled_edges
    if isinstance(cached, _CompiledSceneEdges):
        return cached
    kind_ids_map = _FOLD_KIND_IDS
    fold_depths: list[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.float32]] | None] = []
    for level in layout.folds:
        if not level:
            fold_depths.append(None)
            continue
        n = len(level)
        src = np.fromiter((e.source for e in level), dtype=np.int64, count=n)
        tgt = np.fromiter((e.target for e in level), dtype=np.int64, count=n)
        knd = np.fromiter((kind_ids_map[e.kind] for e in level), dtype=np.int64, count=n)
        pos = np.fromiter((0 if e.position is None else e.position + 1 for e in level), dtype=np.float32, count=n)
        fold_depths.append((src, tgt, knd, (pos / (1.0 + pos)).astype(np.float32)))

    if layout.owner_tags:
        n_tags = len(layout.owner_tags)
        tag_rows = np.fromiter((row for row, _ in layout.owner_tags), dtype=np.int64, count=n_tags)
        tag_vals = np.fromiter((tag for _, tag in layout.owner_tags), dtype=np.int64, count=n_tags)
        max_tag = int(tag_vals.max())
    else:
        tag_rows = tag_vals = None
        max_tag = -1

    if layout.map_hops and layout.map_edges:
        n_map = len(layout.map_edges)
        map_src = np.fromiter((s for s, _ in layout.map_edges), dtype=np.int64, count=n_map)
        map_dst = np.fromiter((d for _, d in layout.map_edges), dtype=np.int64, count=n_map)
    else:
        map_src = map_dst = None

    if layout.relations:
        n_rel = len(layout.relations)
        rel_src = np.fromiter((e.source for e in layout.relations), dtype=np.int64, count=n_rel)
        rel_tgt = np.fromiter((e.target for e in layout.relations), dtype=np.int64, count=n_rel)
        rel_kind = np.fromiter((relation_ids[e.kind] for e in layout.relations), dtype=np.int64, count=n_rel)
        rpos = np.fromiter(
            (0 if e.position is None else e.position + 1 for e in layout.relations), dtype=np.float32, count=n_rel,
        )
        rel_pos_mod = (rpos / (1.0 + rpos)).astype(np.float32)
    else:
        rel_src = rel_tgt = rel_kind = None
        rel_pos_mod = None

    compiled = _CompiledSceneEdges(
        fold_depths=tuple(fold_depths),
        tag_rows=tag_rows,
        tag_vals=tag_vals,
        max_tag=max_tag,
        map_src=map_src,
        map_dst=map_dst,
        map_hops=layout.map_hops if map_src is not None else 0,
        rel_src=rel_src,
        rel_tgt=rel_tgt,
        rel_kind=rel_kind,
        rel_pos_mod=rel_pos_mod,
    )
    object.__setattr__(layout, "_compiled_edges", compiled)
    return compiled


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

    def precompile(self, layout: SceneEncoding) -> None:
        """Pre-pack a scene's edge arrays on CPU worker threads before GPU batching."""
        _compile_scene_edges(layout, self._relation_ids)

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
        compiled_list = [_compile_scene_edges(layout, self._relation_ids) for layout in layouts]

        # Collect all index and float buffers across all stages so host->device uses at most 2 transfers total.
        int_bufs: list[NDArray[np.int64]] = []
        flt_bufs: list[NDArray[np.float32]] = []

        def add_int(arr: NDArray[np.int64]) -> int:
            idx = len(int_bufs)
            int_bufs.append(arr)
            return idx

        def add_flt(arr: NDArray[np.float32]) -> int:
            idx = len(flt_bufs)
            flt_bufs.append(arr)
            return idx

        # 1. Leaf fold depths
        max_depth = max((len(c.fold_depths) for c in compiled_list), default=0)
        fold_specs: list[tuple[int, int, int, int, int]] = []
        for depth in range(max_depth):
            src_parts: list[NDArray[np.int64]] = []
            tgt_parts: list[NDArray[np.int64]] = []
            knd_parts: list[NDArray[np.int64]] = []
            pos_parts: list[NDArray[np.float32]] = []
            for comp, start in zip(compiled_list, scene_starts, strict=True):
                if depth < len(comp.fold_depths):
                    level = comp.fold_depths[depth]
                    if level is not None:
                        s_arr, t_arr, k_arr, p_arr = level
                        src_parts.append(s_arr + start if start else s_arr)
                        tgt_parts.append(t_arr + start if start else t_arr)
                        knd_parts.append(k_arr)
                        pos_parts.append(p_arr)
            if src_parts:
                src_np = src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
                tgt_np = tgt_parts[0] if len(tgt_parts) == 1 else np.concatenate(tgt_parts)
                knd_np = knd_parts[0] if len(knd_parts) == 1 else np.concatenate(knd_parts)
                pos_np = pos_parts[0] if len(pos_parts) == 1 else np.concatenate(pos_parts)
                fold_specs.append((
                    add_int(src_np),
                    add_int(tgt_np),
                    add_int(knd_np),
                    add_flt(pos_np),
                    add_flt(_edge_inv_sqrt(total_rows, src_np)),
                ))

        # 2. Owner tags
        tag_row_parts: list[NDArray[np.int64]] = []
        tag_val_parts: list[NDArray[np.int64]] = []
        max_tag = -1
        for comp, start in zip(compiled_list, scene_starts, strict=True):
            if comp.tag_rows is not None and comp.tag_vals is not None:
                tag_row_parts.append(comp.tag_rows + start if start else comp.tag_rows)
                tag_val_parts.append(comp.tag_vals)
                if comp.max_tag > max_tag:
                    max_tag = comp.max_tag
        owner_spec: tuple[int, int, int] | None = None
        if tag_row_parts:
            tr_np = tag_row_parts[0] if len(tag_row_parts) == 1 else np.concatenate(tag_row_parts)
            tv_np = tag_val_parts[0] if len(tag_val_parts) == 1 else np.concatenate(tag_val_parts)
            owner_spec = (add_int(tr_np), add_int(tv_np), max_tag + 1)

        # 3. Map topology propagation
        max_hops = max((c.map_hops for c in compiled_list), default=0)
        map_specs: list[tuple[int, int, int, int]] = []
        for hop in range(max_hops):
            p_parts: list[NDArray[np.int64]] = []
            c_parts: list[NDArray[np.int64]] = []
            for comp, start in zip(compiled_list, scene_starts, strict=True):
                if hop < comp.map_hops and comp.map_src is not None and comp.map_dst is not None:
                    p_parts.append(comp.map_src + start if start else comp.map_src)
                    c_parts.append(comp.map_dst + start if start else comp.map_dst)
            if p_parts:
                p_np = p_parts[0] if len(p_parts) == 1 else np.concatenate(p_parts)
                c_np = c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts)
                map_specs.append((
                    add_int(p_np),
                    add_int(c_np),
                    add_flt(0.5 * _edge_inv_sqrt(total_rows, p_np)),
                    add_flt(0.5 * _edge_inv_sqrt(total_rows, c_np)),
                ))

        # 4. Bidirectional relations
        rel_src_parts: list[NDArray[np.int64]] = []
        rel_tgt_parts: list[NDArray[np.int64]] = []
        rel_knd_parts: list[NDArray[np.int64]] = []
        rel_pos_parts: list[NDArray[np.float32]] = []
        for comp, start in zip(compiled_list, scene_starts, strict=True):
            if comp.rel_src is not None and comp.rel_tgt is not None and comp.rel_kind is not None and comp.rel_pos_mod is not None:
                rel_src_parts.append(comp.rel_src + start if start else comp.rel_src)
                rel_tgt_parts.append(comp.rel_tgt + start if start else comp.rel_tgt)
                rel_knd_parts.append(comp.rel_kind)
                rel_pos_parts.append(comp.rel_pos_mod)
        rel_spec: tuple[int, int, int, int, int, int, int] | None = None
        if rel_src_parts:
            src_np = rel_src_parts[0] if len(rel_src_parts) == 1 else np.concatenate(rel_src_parts)
            tgt_np = rel_tgt_parts[0] if len(rel_tgt_parts) == 1 else np.concatenate(rel_tgt_parts)
            knd_np = rel_knd_parts[0] if len(rel_knd_parts) == 1 else np.concatenate(rel_knd_parts)
            pos_np = rel_pos_parts[0] if len(rel_pos_parts) == 1 else np.concatenate(rel_pos_parts)
            rel_spec = (
                add_int(src_np),
                add_int(tgt_np),
                add_int(knd_np),
                add_flt(pos_np),
                add_flt(0.5 * _edge_inv_sqrt(total_rows, src_np)),
                add_flt(0.5 * _edge_inv_sqrt(total_rows, tgt_np)),
                int(src_np.size),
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

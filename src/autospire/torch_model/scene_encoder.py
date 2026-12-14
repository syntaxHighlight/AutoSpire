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

from autospire.engine.native_batch import Segment, relocate
from autospire.representation.scene_layout import LEAF_FOLD_KINDS, SceneEncoding
from kernels.actor import use_scene_kernels
from kernels.torch_device import DeviceColumns, to_device

from .layers import policy_linear, policy_norm, select_rows, sinusoidal_positions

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


@dataclass(frozen=True, slots=True, eq=False)
class PreparedScene:
    starts: tuple[int, ...]
    indices: NDArray[np.int64] | None
    lengths: list[int]
    weights: NDArray[np.float32] | None
    sizes: list[int]
    folds: list[tuple[int, int, int, int, int]]
    owner: tuple[int, int, int] | None
    maps: list[tuple[int, int, int, int]]
    relations: tuple[int, int, int, int, int, int, int] | None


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
        return self.encode_prepared(self.prepare(layouts), entities)

    def prepare(self, layouts: Sequence[SceneEncoding]) -> PreparedScene:
        """Relocate CPU columns and compute degree weights before device dispatch."""
        starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
        total_rows = starts[-1]
        scene_spans = tuple(zip(starts[:-1], starts[1:], strict=True))
        compiled_list = [_compile_scene_edges(layout, self._relation_ids) for layout in layouts]

        # Plan all stages first. Rust relocates the indices directly into transfer order.
        spans: list[Segment] = []
        lengths: list[int] = []
        floats: list[list[NDArray[np.float32]] | tuple[int, float]] = []

        def add_int(parts: list[Segment]) -> int:
            spans.extend(parts)
            lengths.append(sum(len(data) for data, _, _ in parts))
            return len(lengths) - 1

        def add_flt(parts: list[NDArray[np.float32]] | tuple[int, float]) -> int:
            # A tuple denotes degree weights derived from a relocated index column.
            floats.append(parts)
            return len(floats) - 1

        # 1. Leaf fold depths
        max_depth = max((len(c.fold_depths) for c in compiled_list), default=0)
        fold_specs: list[tuple[int, int, int, int, int]] = []
        for depth in range(max_depth):
            src_parts: list[Segment] = []
            tgt_parts: list[Segment] = []
            knd_parts: list[Segment] = []
            pos_parts: list[NDArray[np.float32]] = []
            for comp, (start, stop) in zip(compiled_list, scene_spans, strict=True):
                if depth < len(comp.fold_depths):
                    level = comp.fold_depths[depth]
                    if level is not None:
                        s_arr, t_arr, k_arr, p_arr = level
                        src_parts.append((s_arr, start, stop))
                        tgt_parts.append((t_arr, start, stop))
                        knd_parts.append((k_arr, 0, -1))
                        pos_parts.append(p_arr)
            if src_parts:
                source = add_int(src_parts)
                fold_specs.append((
                    source, add_int(tgt_parts), add_int(knd_parts), add_flt(pos_parts), add_flt((source, 1.0)),
                ))

        # 2. Owner tags
        tag_row_parts: list[Segment] = []
        tag_val_parts: list[Segment] = []
        max_tag = -1
        for comp, (start, stop) in zip(compiled_list, scene_spans, strict=True):
            if comp.tag_rows is not None and comp.tag_vals is not None:
                tag_row_parts.append((comp.tag_rows, start, stop))
                tag_val_parts.append((comp.tag_vals, 0, -1))
                if comp.max_tag > max_tag:
                    max_tag = comp.max_tag
        owner_spec: tuple[int, int, int] | None = None
        if tag_row_parts:
            owner_spec = (add_int(tag_row_parts), add_int(tag_val_parts), max_tag + 1)

        # 3. Map topology propagation
        max_hops = max((c.map_hops for c in compiled_list), default=0)
        map_specs: list[tuple[int, int, int, int]] = []
        for hop in range(max_hops):
            # Until some scene finishes propagation the topology and degree
            # weights are identical. Reuse their packed device buffers.
            if hop and all(comp.map_hops != hop for comp in compiled_list):
                map_specs.append(map_specs[-1])
                continue
            p_parts: list[Segment] = []
            c_parts: list[Segment] = []
            for comp, (start, stop) in zip(compiled_list, scene_spans, strict=True):
                if hop < comp.map_hops and comp.map_src is not None and comp.map_dst is not None:
                    p_parts.append((comp.map_src, start, stop))
                    c_parts.append((comp.map_dst, start, stop))
            if p_parts:
                parent, child = add_int(p_parts), add_int(c_parts)
                map_specs.append((parent, child, add_flt((parent, 0.5)), add_flt((child, 0.5))))

        # 4. Bidirectional relations
        rel_src_parts: list[Segment] = []
        rel_tgt_parts: list[Segment] = []
        rel_knd_parts: list[Segment] = []
        rel_pos_parts: list[NDArray[np.float32]] = []
        for comp, (start, stop) in zip(compiled_list, scene_spans, strict=True):
            if comp.rel_src is not None and comp.rel_tgt is not None and comp.rel_kind is not None and comp.rel_pos_mod is not None:
                rel_src_parts.append((comp.rel_src, start, stop))
                rel_tgt_parts.append((comp.rel_tgt, start, stop))
                rel_knd_parts.append((comp.rel_kind, 0, -1))
                rel_pos_parts.append(comp.rel_pos_mod)
        rel_spec: tuple[int, int, int, int, int, int, int] | None = None
        if rel_src_parts:
            source, target = add_int(rel_src_parts), add_int(rel_tgt_parts)
            rel_spec = (
                source, target, add_int(rel_knd_parts), add_flt(rel_pos_parts),
                add_flt((source, 0.5)), add_flt((target, 0.5)), lengths[source],
            )

        indices = packed_weights = None
        sizes: list[int] = []
        if spans:
            indices = relocate(spans, readonly=False)
            if floats:
                offsets = tuple(accumulate(lengths, initial=0))
                parts: list[NDArray[np.float32]] = []
                for spec in floats:
                    if isinstance(spec, tuple):
                        col, scale = spec
                        weights = _edge_inv_sqrt(total_rows, indices[offsets[col]:offsets[col + 1]])
                        weights *= scale
                        parts.append(weights)
                        sizes.append(weights.size)
                    else:
                        parts.extend(spec)
                        sizes.append(sum(arr.size for arr in spec))
                packed_weights = np.concatenate(parts)
        return PreparedScene(starts, indices, lengths, packed_weights, sizes, fold_specs, owner_spec, map_specs, rel_spec)

    def encode_prepared(
        self, prepared: PreparedScene, entities: torch.Tensor, columns: DeviceColumns | None = None,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        starts = prepared.starts
        if len(starts) == 1:
            return entities, starts
        if starts[-1] != len(entities):
            raise ValueError("Packed entity rows must match the scene encoding row counts")
        total_rows, width = entities.shape
        device = entities.device
        int_t = flt_t = ()
        if prepared.indices is not None:
            indices = columns[prepared.indices] if columns else to_device(prepared.indices, device, dtype=torch.long)
            int_t = indices.split(prepared.lengths)
        if prepared.weights is not None:
            weights = columns[prepared.weights] if columns else to_device(prepared.weights, device, dtype=torch.float32)
            flt_t = weights.split(prepared.sizes)
        fold_specs, owner_spec = prepared.folds, prepared.owner
        map_specs, rel_spec = prepared.maps, prepared.relations

        # Stay in FP32 across all message-passing stages to avoid repeated BF16 round-trip rounding.
        dtype = entities.dtype

        fused = use_scene_kernels(device) and total_rows > 0
        cur = entities.float()
        if fused:
            from kernels import _triton_actor

            cur = cur.contiguous()

        if fold_specs:
            rel_pos_w = self.relation_position.float()
            for i_src, i_tgt, i_kind, f_pos, f_scale in fold_specs:
                kind_idx = int_t[i_kind]
                if fused:
                    inputs = _triton_actor.fold_input(
                        cur, int_t[i_tgt], kind_idx, flt_t[f_pos], self.fold_kind_scale.weight, rel_pos_w,
                    )
                    cur = _triton_actor.scatter_silu(
                        cur, policy_linear(self.fold_projection, inputs), int_t[i_src], flt_t[f_scale],
                        kinds=kind_idx, bias=self.fold_kind_bias.weight,
                    )
                    continue
                order = 1.0 + self.fold_kind_scale(kind_idx).float() + flt_t[f_pos][:, None] * rel_pos_w
                projected = policy_linear(self.fold_projection, select_rows(cur, int_t[i_tgt]) * order)
                messages = F.silu(projected + self.fold_kind_bias(kind_idx).float())
                cur = cur + _scatter_weighted(total_rows, int_t[i_src], messages, flt_t[f_scale], width)

        if owner_spec is not None:
            i_rows, i_tags, table_len = owner_spec
            table = self._owner_tag_table(table_len, device)
            if fused and not torch.is_grad_enabled():
                # Casting, contiguous conversion or a fold already produced private storage.
                if cur is entities:
                    cur = cur.clone()
                _triton_actor.add_owner_tags_(cur, int_t[i_rows], int_t[i_tags], table, self.owner_tag_weight)
            else:
                weighted = table * self.owner_tag_weight.float()
                cur = cur.index_add(0, int_t[i_rows], select_rows(weighted, int_t[i_tags]))

        for i_p, i_c, f_ps, f_cs in map_specs:
            p_idx, c_idx = int_t[i_p], int_t[i_c]
            if fused:
                cur = _triton_actor.scatter_silu(
                    cur, policy_linear(self.map_up, select_rows(cur, c_idx)), p_idx, flt_t[f_ps],
                    down=policy_linear(self.map_down, select_rows(cur, p_idx)), children=c_idx, child_scale=flt_t[f_cs],
                )
                continue
            up_msg = F.silu(policy_linear(self.map_up, select_rows(cur, c_idx))) * flt_t[f_ps][:, None]
            down_msg = F.silu(policy_linear(self.map_down, select_rows(cur, p_idx))) * flt_t[f_cs][:, None]
            update = torch.zeros((total_rows, width), dtype=torch.float32, device=device)
            update.index_add_(0, torch.cat((p_idx, c_idx), dim=0), torch.cat((up_msg, down_msg), dim=0))
            cur = cur + update

        if fused:
            residual = None
            if rel_spec is not None:
                i_src, i_tgt, i_kind, f_pos, f_ss, f_ts, _ = rel_spec
                residual = _triton_actor.relations(
                    policy_linear(self.relation_source, cur), policy_linear(self.relation_target, cur),
                    int_t[i_src], int_t[i_tgt], int_t[i_kind], flt_t[f_pos], flt_t[f_ss], flt_t[f_ts],
                    self.relation_embeddings.weight, self.relation_position, self.reverse_relation_bias,
                )
            return _triton_actor.norm(cur, residual, self.output_norm, dtype), starts

        if rel_spec is not None:
            i_src, i_tgt, i_kind, f_pos, f_ss, f_ts, edge_count = rel_spec
            src_idx, tgt_idx, kind_idx = int_t[i_src], int_t[i_tgt], int_t[i_kind]
            bias = self.relation_embeddings(kind_idx).float() + flt_t[f_pos][:, None] * self.relation_position.float()
            if total_rows <= 2 * edge_count:
                all_src = policy_linear(self.relation_source, cur)
                all_tgt = policy_linear(self.relation_target, cur)
                fwd_sum = select_rows(all_src, src_idx) + select_rows(all_tgt, tgt_idx)
                bwd_sum = select_rows(all_src, tgt_idx) + select_rows(all_tgt, src_idx)
            else:
                both = torch.cat((select_rows(cur, src_idx), select_rows(cur, tgt_idx)), dim=0)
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

"""Normalized 1-level leaf folding (shared projection + FiLM) and typed/directed owner bindings."""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate, pairwise

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.engine.native import load_native_extension
from autospire.recipes import RecipeError
from autospire.representation.scene_layout import (
    COLD_POOL_SECTIONS,
    COLD_POOL_SLOTS,
    LEAF_FOLD_KINDS,
    OWNER_BIND_ORDER,
    SceneEncoding,
    _CompiledSceneEdges,
)
from autospire.torch_model.static_buckets import StaticSceneBucketSpec, default_scene_bucket
from kernels.actor import use_scene_kernels
from kernels.torch_device import DeviceColumns, to_device
from kernels.torch_scene_attention import (
    can_use_varlen_attention,
    packed_scene_readout_attention,
    varlen_cross_attention,
)

from .frozen_weights import FrozenLinear
from .layers import policy_linear, policy_norm, select_rows

_FOLD_KIND_IDS = {kind: idx for idx, kind in enumerate(LEAF_FOLD_KINDS)}
_OWNER_TAGS = 128


def _compile_scene_edges(layout: SceneEncoding) -> _CompiledSceneEdges:
    cached = layout._compiled_edges
    if isinstance(cached, _CompiledSceneEdges):
        return cached
    if layout.folds:
        n = len(layout.folds)
        src = np.fromiter((e.source for e in layout.folds), dtype=np.int32, count=n)
        tgt = np.fromiter((e.target for e in layout.folds), dtype=np.int32, count=n)
        knd = np.fromiter((_FOLD_KIND_IDS[e.kind] for e in layout.folds), dtype=np.int32, count=n)
        pos = np.fromiter((0 if e.position is None else e.position + 1 for e in layout.folds), dtype=np.float32, count=n)
        fold = (src, tgt, knd, (pos / (1.0 + pos)).astype(np.float32))
    else:
        fold = None

    if layout.owner_tags:
        n_tags = len(layout.owner_tags)
        tag_rows = np.fromiter((row for row, _, _, _ in layout.owner_tags), dtype=np.int32, count=n_tags)
        tag_vals = np.fromiter((tag for _, tag, _, _ in layout.owner_tags), dtype=np.int32, count=n_tags)
        tag_slots = np.fromiter((slot for _, _, slot, _ in layout.owner_tags), dtype=np.int32, count=n_tags)
        raw_pos = np.fromiter((p + 1 for _, _, _, p in layout.owner_tags), dtype=np.float32, count=n_tags)
        tag_pos = (raw_pos / (1.0 + raw_pos)).astype(np.float32)
        max_tag = int(tag_vals.max())
    else:
        tag_rows = tag_vals = tag_slots = None
        tag_pos = None
        max_tag = -1

    if layout.cold_groups:
        pile_ids = np.fromiter((pile_id for pile_id, _ in layout.cold_groups), dtype=np.int32, count=len(layout.cold_groups))
        group_lens = np.fromiter((len(members) for _, members in layout.cold_groups), dtype=np.int32, count=len(layout.cold_groups))
        cold_members = np.concatenate([
            np.asarray(members, dtype=np.int32)
            for _, members in layout.cold_groups
        ])
    else:
        cold_members = pile_ids = group_lens = None

    compiled = _CompiledSceneEdges(
        fold=fold,
        tag_rows=tag_rows,
        tag_vals=tag_vals,
        tag_slots=tag_slots,
        tag_pos=tag_pos,
        max_tag=max_tag,
        cold_members=cold_members,
        cold_pile_ids=pile_ids,
        cold_group_lens=group_lens,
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
    indices: NDArray[np.int64] | NDArray[np.int32] | None
    lengths: list[int]
    weights: NDArray[np.float32] | None
    sizes: list[int]
    fold: tuple[int, int, int, int, int] | None
    owner: tuple[int, int, int, int, int] | None
    cold: tuple[int, int, int | None, int, int, int, int, int] | None = None
    cold_kv_starts: tuple[int, ...] = ()


@lru_cache(maxsize=16)
def _scene_bucket(rows_or_spec: int | StaticSceneBucketSpec) -> PreparedScene:
    """Static column layout. Edge counts never contribute a graph cache key."""
    spec = default_scene_bucket(rows_or_spec) if isinstance(rows_or_spec, int) else rows_or_spec
    lengths: list[int] = []
    sizes: list[int] = []

    def stage(capacity: int, integers: int, floats: int) -> tuple[int, int]:
        i, f = len(lengths), len(sizes)
        lengths.extend([capacity] * integers)
        sizes.extend([capacity] * floats)
        return i, f

    i, f = stage(spec.fold_cap, 3, 2)
    fold = (i, i + 1, i + 2, f, f + 1)
    i, f = stage(spec.owner_cap, 3, 1)
    owner = (i, i + 1, i + 2, f, spec.owner_tags)
    cold_mem_col = len(lengths)
    lengths.extend((
        spec.cold_member_cap,
        spec.cold_group_cap,
        spec.cold_group_cap + 1,
        spec.cold_group_cap,
        spec.rows,
    ))
    hot_w_col = len(sizes)
    sizes.append(spec.rows)
    cold = (
        cold_mem_col,
        cold_mem_col + 1,
        cold_mem_col + 2,
        spec.cold_group_cap,
        cold_mem_col + 3,
        cold_mem_col + 4,
        hot_w_col,
        spec.cold_group_cap + 1,
    )
    return PreparedScene((0, spec.rows), None, lengths, None, sizes, fold, owner, cold)


class SceneEncoder(nn.Module):
    owner_tag_perm: torch.Tensor

    def __init__(self, width: int, *, heads: int = 1) -> None:
        super().__init__()
        if heads <= 0 or width % heads:
            raise ValueError("SceneEncoder heads must be positive and divide width")
        self._width = width
        self._heads = heads
        self._head_width = width // heads
        scale = width**-0.5
        self.relation_position = nn.Parameter(torch.randn(width) * scale)
        self.owner_tag_embedding = nn.Embedding(_OWNER_TAGS, width)
        with torch.no_grad():
            nn.init.orthogonal_(self.owner_tag_embedding.weight)
            self.owner_tag_embedding.weight.mul_(math.sqrt(width / 2.0))
        self.register_buffer("owner_tag_perm", torch.arange(_OWNER_TAGS, dtype=torch.long), persistent=False)
        self.owner_tag_weight = nn.Parameter(torch.randn(width) * scale)
        self.owner_rel_scale = nn.Embedding(2 * len(OWNER_BIND_ORDER), width)
        self.owner_rel_bias = nn.Embedding(2 * len(OWNER_BIND_ORDER), width)
        self.owner_pos_weight = nn.Parameter(torch.zeros(width))
        self.fold_projection = FrozenLinear(width, width, bias=False, cuda_only=True)
        self.fold_kind_scale = nn.Embedding(len(LEAF_FOLD_KINDS), width)
        self.fold_kind_bias = nn.Embedding(len(LEAF_FOLD_KINDS), width)
        with torch.no_grad():
            self.fold_kind_scale.weight.zero_()
            self.fold_kind_bias.weight.zero_()
            self.owner_rel_scale.weight.zero_()
            self.owner_rel_bias.weight.zero_()
        self.output_norm = nn.RMSNorm(width, eps=1e-5)
        self.cold_pool_slots = COLD_POOL_SLOTS
        self.cold_pile_count = max(1, len(COLD_POOL_SECTIONS))
        self.cold_pool_queries = nn.Parameter(
            torch.randn(self.cold_pile_count, self.cold_pool_slots, width) * scale,
        )
        self.cold_pool_ctx = FrozenLinear(width, width, bias=False, cuda_only=True)
        with torch.no_grad():
            nn.init.zeros_(self.cold_pool_ctx.weight)
        self.cold_pool_q = FrozenLinear(width, width, bias=False, cuda_only=True)
        self.cold_pool_kv = FrozenLinear(width, 2 * width, bias=False, cuda_only=True)
        self.cold_pool_out = FrozenLinear(width, width, bias=False, cuda_only=True)
        self.cold_pool_norm = nn.RMSNorm(width, eps=1e-5)

    @property
    def projections(self) -> tuple[FrozenLinear, ...]:
        return (
            self.fold_projection,
            self.cold_pool_ctx,
            self.cold_pool_q,
            self.cold_pool_kv,
            self.cold_pool_out,
        )

    def precompile(self, layout: SceneEncoding) -> None:
        """Pre-pack a scene's edge arrays on CPU worker threads before GPU batching."""
        if layout._native is None:
            _compile_scene_edges(layout)

    def shuffle_owner_tag_perm(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample a fresh permutation and copy it in-place so CUDA Graph addresses stay fixed."""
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
        """Temporarily switch owner_tag_perm to identity in-place, then restore."""
        saved = self.owner_tag_perm.clone()
        with torch.inference_mode(False):
            self.owner_tag_perm.copy_(torch.arange(_OWNER_TAGS, dtype=torch.long, device=self.owner_tag_perm.device))
        try:
            yield
        finally:
            with torch.inference_mode(False):
                self.owner_tag_perm.copy_(saved)

    def prepare_static_into(
        self, layouts: Sequence[SceneEncoding], rows: int,
        out: tuple[NDArray[np.int32], NDArray[np.float32]],
        *, spec: StaticSceneBucketSpec | None = None,
    ) -> PreparedScene | None:
        """Single-pass Rust direct pack into pinned _Host (edges, weights) without intermediate relocate/bincount."""
        encodings = [layout._native for layout in layouts]
        if None in encodings:
            raise RecipeError("prepare_static_into requires native Rust scene graphs")
        ext = load_native_extension()
        bucket = default_scene_bucket(rows) if spec is None else spec
        ok = ext.pack_static_scene_into(
            bucket.rows,
            bucket.fold_cap,
            bucket.owner_cap,
            bucket.owner_tags,
            bucket.cold_group_cap,
            bucket.cold_member_cap,
            encodings,
            out[0],
            out[1],
        )
        if not ok:
            return None
        return replace(_scene_bucket(bucket), indices=out[0], weights=out[1])

    def prepare(self, layouts: Sequence[SceneEncoding]) -> PreparedScene:
        """Relocate CPU columns and compute degree weights before device dispatch."""
        if layouts:
            encodings = [layout._native for layout in layouts]
            if None not in encodings:
                ext = load_native_extension()
                packed = ext.pack_dynamic_scene(encodings)
                if packed is not None:
                    starts_l, indices, lengths, weights, sizes, fold_spec, owner_spec, cold_raw, cold_kv = packed
                    lengths_list = list(lengths)
                    cold_kv_tuple = tuple(cold_kv)
                    if cold_raw is None:
                        cold_spec = None
                    else:
                        if cold_kv_tuple:
                            kv_col = len(lengths_list)
                            kv_arr = np.asarray(cold_kv_tuple, dtype=indices.dtype)
                            indices = np.concatenate((indices, kv_arr)) if indices is not None else kv_arr
                            lengths_list.append(int(kv_arr.size))
                        else:
                            kv_col = None
                        cold_spec = (
                            cold_raw[0],
                            cold_raw[1],
                            kv_col,
                            cold_raw[2],
                            cold_raw[3],
                            cold_raw[4],
                            cold_raw[5],
                            cold_raw[6],
                        )
                    return PreparedScene(
                        tuple(starts_l), indices, lengths_list, weights, list(sizes),
                        fold_spec, owner_spec, cold_spec, cold_kv_tuple,
                    )
        starts_list = [0]
        total_rows = 0
        fold_s: list[tuple[NDArray[np.int32], int]] = []
        fold_t: list[tuple[NDArray[np.int32], int]] = []
        fold_k: list[tuple[NDArray[np.int32], int]] = []
        fold_p: list[NDArray[np.float32]] = []
        owner_r: list[tuple[NDArray[np.int32], int]] = []
        owner_v: list[tuple[NDArray[np.int32], int]] = []
        owner_s: list[tuple[NDArray[np.int32], int]] = []
        owner_p: list[NDArray[np.float32]] = []
        cold_m: list[tuple[NDArray[np.int32], int]] = []
        cold_p: list[tuple[NDArray[np.int32], int]] = []
        cold_decs: list[tuple[NDArray[np.int32], int, int]] = []
        cold_kv_list = [0]
        max_tag = -1

        for layout in layouts:
            base = total_rows
            total_rows += layout.row_count
            starts_list.append(total_rows)
            edges = _compile_scene_edges(layout)
            if edges.fold is not None:
                src, tgt, knd, pos = edges.fold
                fold_s.append((src, base))
                fold_t.append((tgt, base))
                fold_k.append((knd, 0))
                fold_p.append(pos)
            if edges.tag_rows is not None:
                assert edges.tag_vals is not None and edges.tag_slots is not None and edges.tag_pos is not None
                owner_r.append((edges.tag_rows, base))
                owner_v.append((edges.tag_vals, 0))
                owner_s.append((edges.tag_slots, 0))
                owner_p.append(edges.tag_pos)
                if edges.max_tag > max_tag:
                    max_tag = edges.max_tag
            if edges.cold_members is not None:
                assert edges.cold_pile_ids is not None and edges.cold_group_lens is not None
                cold_m.append((edges.cold_members, base))
                cold_p.append((edges.cold_pile_ids, 0))
                cold_decs.append((layout.hot_rows, base, int(edges.cold_pile_ids.size)))
                for gl in edges.cold_group_lens.tolist():
                    cold_kv_list.append(cold_kv_list[-1] + gl)

        starts = tuple(starts_list)
        if not fold_s and not owner_r and not cold_m:
            return PreparedScene(starts, None, [], None, [], None, None)

        int_groups: list[list[tuple[NDArray[np.int32], int]]] = []
        weight_specs: list[list[NDArray[np.float32]] | tuple[int, float]] = []

        fold_spec = None
        if fold_s:
            src_col = len(int_groups)
            int_groups.extend((fold_s, fold_t, fold_k))
            pos_col = len(weight_specs)
            weight_specs.extend((fold_p, (src_col, 1.0)))
            fold_spec = (src_col, src_col + 1, src_col + 2, pos_col, pos_col + 1)

        owner_spec = None
        if owner_r:
            row_col = len(int_groups)
            int_groups.extend((owner_r, owner_v, owner_s))
            pos_col = len(weight_specs)
            weight_specs.append(owner_p)
            owner_spec = (row_col, row_col + 1, row_col + 2, pos_col, max_tag + 1)

        cold_spec = None
        if cold_m:
            num_cold_decs = len(cold_decs)
            dec_slots = num_cold_decs + 1
            sink = num_cold_decs
            cold_dec_arr = np.concatenate([
                np.full(n_groups, c_dec, dtype=np.int32)
                for c_dec, (_, _, n_groups) in enumerate(cold_decs)
            ])
            hot_dec_arr = np.full(total_rows, sink, dtype=np.int32)
            hot_w_arr = np.zeros(total_rows, dtype=np.float32)
            for c_dec, (hot_rows, base, _) in enumerate(cold_decs):
                if hot_rows.size > 0:
                    idx = hot_rows + base
                    hot_dec_arr[idx] = c_dec
                    hot_w_arr[idx] = 1.0 / float(hot_rows.size)
            mem_col = len(int_groups)
            cold_kv_arr = np.asarray(cold_kv_list, dtype=np.int32)
            int_groups.extend((cold_m, cold_p, [(cold_kv_arr, 0)], [(cold_dec_arr, 0)], [(hot_dec_arr, 0)]))
            hot_w_col = len(weight_specs)
            weight_specs.append([hot_w_arr])
            cold_spec = (
                mem_col,
                mem_col + 1,
                mem_col + 2,
                len(cold_kv_list) - 1,
                mem_col + 3,
                mem_col + 4,
                hot_w_col,
                dec_slots,
            )

        col_arrays = [
            np.concatenate([arr.astype(np.int64) + base for arr, base in group])
            for group in int_groups
        ]
        lengths = [arr.size for arr in col_arrays]
        indices = np.concatenate(col_arrays)
        packed_weights = None
        sizes: list[int] = []
        if weight_specs:
            offsets = tuple(accumulate(lengths, initial=0))
            parts: list[NDArray[np.float32]] = []
            for spec in weight_specs:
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
        return PreparedScene(
            starts, indices, lengths, packed_weights, sizes, fold_spec, owner_spec,
            cold_spec, tuple(cold_kv_list) if cold_spec is not None else (),
        )

    def _pool_cold_piles(
        self,
        encoded_entities: torch.Tensor,
        cold_spec: tuple[int, int, int | None, int, int, int, int, int],
        int_t: Sequence[torch.Tensor],
        flt_t: Sequence[torch.Tensor],
        kv_starts_tuple: tuple[int, ...],
    ) -> torch.Tensor:
        i_mem, i_pile, i_starts, group_count, i_cold_dec, i_hot_dec, f_hot_w, dec_slots = cold_spec
        dtype = encoded_entities.dtype
        device = encoded_entities.device
        if group_count == 0:
            return encoded_entities.new_empty((0, self._width))
        proj_dtype = dtype if encoded_entities.is_cuda else torch.float32
        members = select_rows(encoded_entities, int_t[i_mem]).to(proj_dtype)
        pile_ids = int_t[i_pile]
        base_q = select_rows(self.cold_pool_queries, pile_ids).to(proj_dtype)  # [G, S_cold, W]
        if use_scene_kernels(device) and encoded_entities.dtype in (torch.float32, torch.bfloat16):
            from kernels import _triton_actor

            hot_summary = _triton_actor.weighted_scatter_add(
                encoded_entities, int_t[i_hot_dec], flt_t[f_hot_w], dec_slots,
            )
        else:
            hot_summary = torch.zeros((dec_slots, self._width), dtype=torch.float32, device=device)
            hot_summary.index_add_(0, int_t[i_hot_dec], encoded_entities.float() * flt_t[f_hot_w][:, None])
        ctx_delta = policy_linear(self.cold_pool_ctx, hot_summary.to(proj_dtype))
        group_ctx = select_rows(ctx_delta, int_t[i_cold_dec])
        q_in = base_q + group_ctx[:, None, :]
        q_flat = q_in.reshape(-1, self._width)
        q = policy_linear(self.cold_pool_q, q_flat).reshape(-1, self._heads, self._head_width)
        k_flat, v_flat = policy_linear(self.cold_pool_kv, members).chunk(2, dim=-1)
        k = k_flat.reshape(-1, self._heads, self._head_width)
        v = v_flat.reshape(-1, self._heads, self._head_width)
        if i_starts is not None and encoded_entities.is_cuda and can_use_varlen_attention(device, q.dtype, self._head_width):
            kv_starts_t = int_t[i_starts]
            cu_q = torch.arange(
                0, (group_count + 1) * self.cold_pool_slots, self.cold_pool_slots,
                dtype=torch.int32, device=device,
            )
            max_kv = (
                max((b - a for a, b in pairwise(kv_starts_tuple)), default=k.shape[0])
                if kv_starts_tuple else k.shape[0]
            )
            pooled = varlen_cross_attention(
                q, k, v, cu_q, kv_starts_t.to(torch.int32), self.cold_pool_slots, max_kv,
            )
        else:
            q_starts = tuple(range(0, (group_count + 1) * self.cold_pool_slots, self.cold_pool_slots))
            starts_tuple = (
                kv_starts_tuple
                if kv_starts_tuple
                else (tuple(int(x) for x in int_t[i_starts].tolist()) if i_starts is not None else ())
            )
            attend = packed_scene_readout_attention(starts_tuple, q_starts, device=device)
            if not encoded_entities.is_cuda:
                q, k, v = q.float(), k.float(), v.float()
            pooled = attend(q, k, v)
        projected = policy_linear(self.cold_pool_out, pooled.reshape(-1, self._width).to(proj_dtype))
        return policy_norm(self.cold_pool_norm, q_in.reshape(-1, self._width) + projected, out_dtype=dtype)

    def encode_scene_prepared(
        self, prepared: PreparedScene, entities: torch.Tensor, columns: DeviceColumns | None = None,
        *, include_cold: bool = True, static_pad_sentinel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
        starts = prepared.starts
        if len(starts) == 1:
            return entities, entities.new_empty((0, entities.shape[-1])), starts
        if starts[-1] != len(entities):
            raise ValueError("Packed entity rows must match the scene encoding row counts")
        total_rows, width = entities.shape
        device = entities.device
        int_t: Sequence[torch.Tensor] = ()
        flt_t: Sequence[torch.Tensor] = ()
        if prepared.indices is not None:
            indices = columns[prepared.indices] if columns else to_device(prepared.indices, device, dtype=torch.long)
            int_t = indices.split(prepared.lengths)
        if prepared.weights is not None:
            weights = columns[prepared.weights] if columns else to_device(prepared.weights, device, dtype=torch.float32)
            flt_t = weights.split(prepared.sizes)
        fold_spec, owner_spec, cold_spec = prepared.fold, prepared.owner, prepared.cold

        dtype = entities.dtype
        projection_dtype = dtype if entities.is_cuda else torch.float32

        fused = use_scene_kernels(device) and total_rows > 0
        no_grad_inplace = fused and not torch.is_grad_enabled() and (fold_spec is not None or owner_spec is not None)
        if entities.dtype != torch.float32:
            cur = entities.float()
        elif no_grad_inplace:
            cur = entities.clone(memory_format=torch.contiguous_format)
        else:
            cur = entities.float()
        if fused:
            from kernels import _triton_actor

            cur = cur.contiguous()

        if fold_spec is not None:
            i_src, i_tgt, i_kind, f_pos, f_scale = fold_spec
            rel_pos_w = self.relation_position.float()
            kind_idx = int_t[i_kind]
            if fused:
                inputs = _triton_actor.fold_input(
                    cur, int_t[i_tgt], kind_idx, flt_t[f_pos], self.fold_kind_scale.weight, rel_pos_w,
                    out_dtype=projection_dtype,
                )
                cur = _triton_actor.scatter_silu(
                    cur, policy_linear(self.fold_projection, inputs), int_t[i_src], flt_t[f_scale],
                    kinds=kind_idx, bias=self.fold_kind_bias.weight, inplace=no_grad_inplace,
                )
            else:
                order = 1.0 + self.fold_kind_scale(kind_idx).float() + flt_t[f_pos][:, None] * rel_pos_w
                inputs = select_rows(cur, int_t[i_tgt]) * order
                projected = policy_linear(self.fold_projection, inputs.to(projection_dtype))
                messages = F.silu(projected + self.fold_kind_bias(kind_idx).float())
                cur = cur + _scatter_weighted(total_rows, int_t[i_src], messages, flt_t[f_scale], width)

        if owner_spec is not None:
            i_rows, i_tags, i_slots, f_pos, _ = owner_spec
            if no_grad_inplace:
                cur = _triton_actor.owner_scatter_add_inplace(
                    cur,
                    int_t[i_rows],
                    int_t[i_tags],
                    int_t[i_slots],
                    flt_t[f_pos],
                    self.owner_tag_perm,
                    self.owner_tag_embedding.weight,
                    self.owner_tag_weight,
                    self.owner_rel_scale.weight,
                    self.owner_rel_bias.weight,
                    self.owner_pos_weight,
                    skip_row=(total_rows - 1) if static_pad_sentinel else -1,
                )
            else:
                mapped_tags = select_rows(self.owner_tag_perm, int_t[i_tags].remainder(_OWNER_TAGS))
                base_tag = select_rows(self.owner_tag_embedding.weight, mapped_tags).float()
                slot_idx = int_t[i_slots]
                scale = self.owner_tag_weight.float() + self.owner_rel_scale(slot_idx).float()
                bias = self.owner_rel_bias(slot_idx).float()
                pos_term = flt_t[f_pos][:, None] * self.owner_pos_weight.float()
                owner_msg = base_tag * scale + bias + pos_term
                row_idx = int_t[i_rows]
                if static_pad_sentinel:
                    owner_msg = owner_msg * (row_idx != total_rows - 1).to(owner_msg.dtype)[:, None]
                cur = cur.index_add(0, row_idx, owner_msg)

        encoded_entities = policy_norm(self.output_norm, cur, out_dtype=dtype)
        if include_cold and cold_spec is not None:
            cold_tokens = self._pool_cold_piles(encoded_entities, cold_spec, int_t, flt_t, prepared.cold_kv_starts)
        else:
            cold_tokens = encoded_entities.new_empty((0, width))
        return encoded_entities, cold_tokens, starts

    def encode_prepared(
        self, prepared: PreparedScene, entities: torch.Tensor, columns: DeviceColumns | None = None,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        encoded_entities, _, starts = self.encode_scene_prepared(prepared, entities, columns, include_cold=False)
        return encoded_entities, starts

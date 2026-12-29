"""Normalized 1-level leaf folding (shared projection + FiLM) and typed/directed owner bindings."""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.engine.native import load_native_extension
from autospire.recipes import RecipeError
from autospire.representation.scene_layout import (
    LEAF_FOLD_KINDS,
    OWNER_BIND_ORDER,
    SceneEncoding,
    _CompiledSceneEdges,
)
from autospire.torch_model.static_buckets import StaticSceneBucketSpec, default_scene_bucket
from kernels.actor import use_scene_kernels
from kernels.torch_device import DeviceColumns, to_device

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

    compiled = _CompiledSceneEdges(
        fold=fold,
        tag_rows=tag_rows,
        tag_vals=tag_vals,
        tag_slots=tag_slots,
        tag_pos=tag_pos,
        max_tag=max_tag,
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
    return PreparedScene((0, spec.rows), None, lengths, None, sizes, fold, owner)


class SceneEncoder(nn.Module):
    owner_tag_perm: torch.Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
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
                    starts, indices, lengths, weights, sizes, fold_spec, owner_spec = packed
                    return PreparedScene(
                        tuple(starts), indices, list(lengths), weights, list(sizes), fold_spec, owner_spec,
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

        starts = tuple(starts_list)
        if not fold_s and not owner_r:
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
        return PreparedScene(starts, indices, lengths, packed_weights, sizes, fold_spec, owner_spec)

    def encode_prepared(
        self, prepared: PreparedScene, entities: torch.Tensor, columns: DeviceColumns | None = None,
        *, static_pad_sentinel: bool = False,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        starts = prepared.starts
        if len(starts) == 1:
            return entities, starts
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
        fold_spec, owner_spec = prepared.fold, prepared.owner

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

        return policy_norm(self.output_norm, cur, out_dtype=dtype), starts

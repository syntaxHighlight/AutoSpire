"""Normalized 1-level leaf folding (shared projection + FiLM), owner-tag binding, and map propagation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.engine.native_batch import Segment, relocate
from autospire.representation.scene_layout import LEAF_FOLD_KINDS, SceneEncoding, _CompiledSceneEdges
from kernels.actor import use_scene_kernels
from kernels.torch_device import DeviceColumns, to_device

from .frozen_weights import FrozenLinear
from .layers import policy_linear, policy_norm, select_rows, sinusoidal_positions

_FOLD_KIND_IDS = {kind: idx for idx, kind in enumerate(LEAF_FOLD_KINDS)}
_OWNER_TAGS = 64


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
        tag_rows = np.fromiter((row for row, _ in layout.owner_tags), dtype=np.int32, count=n_tags)
        tag_vals = np.fromiter((tag for _, tag in layout.owner_tags), dtype=np.int32, count=n_tags)
        max_tag = int(tag_vals.max())
    else:
        tag_rows = tag_vals = None
        max_tag = -1

    if layout.map_hops and layout.map_edges:
        n_map = len(layout.map_edges)
        map_src = np.fromiter((s for s, _ in layout.map_edges), dtype=np.int32, count=n_map)
        map_dst = np.fromiter((d for _, d in layout.map_edges), dtype=np.int32, count=n_map)
    else:
        map_src = map_dst = None

    compiled = _CompiledSceneEdges(
        fold=fold,
        tag_rows=tag_rows,
        tag_vals=tag_vals,
        max_tag=max_tag,
        map_src=map_src,
        map_dst=map_dst,
        map_hops=layout.map_hops if map_src is not None else 0,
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
    owner: tuple[int, int, int] | None
    maps: list[tuple[int, int, int, int]]
    map_rows: int | None = None


def static_map_capacity(rows: int) -> int:
    """Edges available per hop, matching the native static scene packer."""
    return max(96, rows // 4)


@lru_cache(maxsize=8)
def _scene_bucket(rows: int) -> PreparedScene:
    """Static column layout. Edge counts never contribute a graph cache key."""
    lengths: list[int] = []
    sizes: list[int] = []

    def stage(capacity: int, integers: int, floats: int) -> tuple[int, int]:
        i, f = len(lengths), len(sizes)
        lengths.extend([capacity] * integers)
        sizes.extend([capacity] * floats)
        return i, f

    i, f = stage(max(16, rows * 3 // 8), 3, 2)
    fold = (i, i + 1, i + 2, f, f + 1)
    i, _ = stage(max(16, rows // 2), 2, 0)
    owner = (i, i + 1, _OWNER_TAGS)
    maps = []
    for _hop in range(3):
        i, f = stage(static_map_capacity(rows), 2, 2)
        maps.append((i, i + 1, f, f + 1))
    return PreparedScene((0, rows), None, lengths, None, sizes, fold, owner, maps)


def pad_scene(
    scene: PreparedScene, rows: int,
    *, out: tuple[NDArray[np.int32], NDArray[np.float32]] | None = None,
) -> PreparedScene | None:
    """Pad relocated scene columns for replay. Return None on any bucket miss.

    Only the encoded rows are used by the static actor. Original per-scene
    boundaries live in the caller's gather plan and action routes.
    """
    shape = _scene_bucket(rows)
    if (scene.map_rows is not None or scene.starts[-1] >= rows
            or len(scene.maps) > len(shape.maps)
            or (scene.owner is not None and scene.owner[2] > _OWNER_TAGS)):
        return None
    assert shape.fold is not None and shape.owner is not None
    stages: list[tuple[tuple[int, ...], tuple[int, ...], int]] = [
        *((src, dst, 2) for src, dst in zip(scene.maps, shape.maps, strict=False)),
    ]
    if scene.fold is not None:
        stages.append((scene.fold, shape.fold, 3))
    if scene.owner is not None:
        stages.append((scene.owner[:2], shape.owner[:2], 2))
    if any(scene.lengths[src[0]] > shape.lengths[dst[0]] for src, dst, _ in stages):
        return None

    # All padded messages have zero degree weight. Owner tags are the sole
    # unweighted updates, so direct their padding to a private sentinel row.
    if out is None:
        indices = np.zeros(sum(shape.lengths), dtype=np.int32)
        weights = np.zeros(sum(shape.sizes), dtype=np.float32)
    else:
        indices, weights = out
        indices.fill(0)
        weights.fill(0)
    src_i = tuple(accumulate(scene.lengths, initial=0))
    src_f = tuple(accumulate(scene.sizes, initial=0))
    dst_i = tuple(accumulate(shape.lengths, initial=0))
    dst_f = tuple(accumulate(shape.sizes, initial=0))
    owner = shape.owner[0]
    indices[dst_i[owner]:dst_i[owner + 1]] = rows - 1
    for src, dst, n_int in stages:
        assert scene.indices is not None
        count = scene.lengths[src[0]]
        for a, b in zip(src[:n_int], dst[:n_int], strict=True):
            indices[dst_i[b]:dst_i[b] + count] = scene.indices[src_i[a]:src_i[a] + count]
        for a, b in zip(src[n_int:], dst[n_int:], strict=True):
            assert scene.weights is not None
            weights[dst_f[b]:dst_f[b] + count] = scene.weights[src_f[a]:src_f[a] + count]
    return replace(shape, indices=indices, weights=weights)


class SceneEncoder(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self._width = width
        self._sinusoidal_cache: torch.Tensor | None = None
        scale = width**-0.5
        self.relation_position = nn.Parameter(torch.randn(width) * scale)
        self.owner_tag_weight = nn.Parameter(torch.randn(width) * scale)
        self.fold_projection = FrozenLinear(width, width, bias=False)
        self.fold_kind_scale = nn.Embedding(len(LEAF_FOLD_KINDS), width)
        self.fold_kind_bias = nn.Embedding(len(LEAF_FOLD_KINDS), width)
        with torch.no_grad():
            self.fold_kind_scale.weight.zero_()
            self.fold_kind_bias.weight.zero_()
        self.map_up = FrozenLinear(width, width, bias=False)
        self.map_down = FrozenLinear(width, width, bias=False)
        self.output_norm = nn.RMSNorm(width, eps=1e-5)

    @property
    def projections(self) -> tuple[FrozenLinear, ...]:
        return self.fold_projection, self.map_up, self.map_down

    def precompile(self, layout: SceneEncoding) -> None:
        """Pre-pack a scene's edge arrays on CPU worker threads before GPU batching."""
        if layout._native_graph is None:
            _compile_scene_edges(layout)

    def _owner_tag_table(self, length: int, device: torch.device) -> torch.Tensor:
        cached = self._sinusoidal_cache
        if cached is not None and cached.device == device and cached.shape[0] >= length:
            return cached[:length]
        # A graph holds the address of the small table. An oversized eager
        # fallback must never replace that storage while replay is possible.
        if device.type == "cuda" and length > _OWNER_TAGS:
            return sinusoidal_positions(length, self._width, torch.float32, device=device)
        capacity = max(length, _OWNER_TAGS)
        table = sinusoidal_positions(capacity, self._width, torch.float32, device=device)
        self._sinusoidal_cache = table
        return table[:length]

    def encode_raw(
        self, layouts: Sequence[SceneEncoding], entities: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Encode 1-level leaf folds, owner tags, map topology, and output norm."""
        return self.encode_prepared(self.prepare(layouts), entities)

    def prepare_static_into(
        self, layouts: Sequence[SceneEncoding], rows: int,
        out: tuple[NDArray[np.int32], NDArray[np.float32]],
    ) -> PreparedScene | None:
        """Single-pass Rust direct pack into pinned _Host (edges, weights) without intermediate relocate/bincount."""
        from autospire.engine.native_ext import load_native_extension

        try:
            ext = load_native_extension()
        except FileNotFoundError:
            return None
        graphs = [layout._native_graph for layout in layouts]
        if None in graphs:
            return pad_scene(self.prepare(layouts), rows, out=out)
        ok = ext.pack_static_scene_into(rows, graphs, out[0], out[1])
        if not ok:
            return None
        return replace(_scene_bucket(rows), indices=out[0], weights=out[1])

    def prepare(self, layouts: Sequence[SceneEncoding]) -> PreparedScene:
        """Relocate CPU columns and compute degree weights before device dispatch."""
        starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
        total_rows = starts[-1]
        scene_spans = tuple(zip(starts[:-1], starts[1:], strict=True))
        compiled_list = [_compile_scene_edges(layout) for layout in layouts]

        spans: list[Segment] = []
        lengths: list[int] = []
        floats: list[list[NDArray[np.float32]] | tuple[int, float]] = []

        def add_int(parts: list[Segment]) -> int:
            spans.extend(parts)
            lengths.append(sum(len(data) for data, _, _ in parts))
            return len(lengths) - 1

        def add_flt(parts: list[NDArray[np.float32]] | tuple[int, float]) -> int:
            floats.append(parts)
            return len(floats) - 1

        # 1. Single-level leaf folds
        src_parts: list[Segment] = []
        tgt_parts: list[Segment] = []
        knd_parts: list[Segment] = []
        pos_parts: list[NDArray[np.float32]] = []
        for comp, (start, stop) in zip(compiled_list, scene_spans, strict=True):
            if comp.fold is not None:
                s_arr, t_arr, k_arr, p_arr = comp.fold
                src_parts.append((s_arr, start, stop))
                tgt_parts.append((t_arr, start, stop))
                knd_parts.append((k_arr, 0, -1))
                pos_parts.append(p_arr)
        fold_spec: tuple[int, int, int, int, int] | None = None
        if src_parts:
            source = add_int(src_parts)
            fold_spec = (
                source, add_int(tgt_parts), add_int(knd_parts), add_flt(pos_parts), add_flt((source, 1.0)),
            )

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
        return PreparedScene(starts, indices, lengths, packed_weights, sizes, fold_spec, owner_spec, map_specs)

    def prepare_training(self, layouts: Sequence[SceneEncoding]) -> PreparedScene:
        """Keep sparse multi-hop propagation off unrelated rows of the learner slab."""
        scene = self.prepare(layouts)
        total = scene.starts[-1]
        if len(scene.maps) < 2 or scene.lengths[scene.maps[0][0]] * 4 > total:
            return scene
        assert scene.indices is not None
        offsets = tuple(accumulate(scene.lengths, initial=0))
        first, second = scene.maps[0][:2]
        present = np.zeros(total, dtype=np.bool_)
        present[scene.indices[offsets[first]:offsets[second + 1]]] = True
        rows = np.flatnonzero(present)
        local = np.empty(total, dtype=np.int64)
        local[rows] = np.arange(len(rows))
        indices = np.concatenate((scene.indices, rows))
        for col in {col for hop in scene.maps for col in hop[:2]}:
            endpoints = indices[offsets[col]:offsets[col + 1]]
            endpoints[:] = local[endpoints]
        return replace(scene, indices=indices, lengths=[*scene.lengths, len(rows)], map_rows=len(scene.lengths))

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
        fold_spec, owner_spec, map_specs = prepared.fold, prepared.owner, prepared.maps

        dtype = entities.dtype
        projection_dtype = dtype if entities.is_cuda else torch.float32

        fused = use_scene_kernels(device) and total_rows > 0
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
                )
                cur = _triton_actor.scatter_silu(
                    cur, policy_linear(self.fold_projection, inputs.to(projection_dtype)), int_t[i_src], flt_t[f_scale],
                    kinds=kind_idx, bias=self.fold_kind_bias.weight,
                )
            else:
                order = 1.0 + self.fold_kind_scale(kind_idx).float() + flt_t[f_pos][:, None] * rel_pos_w
                inputs = select_rows(cur, int_t[i_tgt]) * order
                projected = policy_linear(self.fold_projection, inputs.to(projection_dtype))
                messages = F.silu(projected + self.fold_kind_bias(kind_idx).float())
                cur = cur + _scatter_weighted(total_rows, int_t[i_src], messages, flt_t[f_scale], width)

        if owner_spec is not None:
            i_rows, i_tags, table_len = owner_spec
            table = self._owner_tag_table(table_len, device)
            if fused and not torch.is_grad_enabled():
                if cur is entities:
                    cur = cur.clone()
                _triton_actor.add_owner_tags_(cur, int_t[i_rows], int_t[i_tags], table, self.owner_tag_weight)
            else:
                weighted = table * self.owner_tag_weight.float()
                cur = cur.index_add(0, int_t[i_rows], select_rows(weighted, int_t[i_tags]))

        full = cur
        if prepared.map_rows is not None:
            cur = select_rows(full, int_t[prepared.map_rows])
        for i_p, i_c, f_ps, f_cs in map_specs:
            p_idx, c_idx = int_t[i_p], int_t[i_c]
            up = policy_linear(self.map_up, select_rows(cur, c_idx).to(projection_dtype))
            down = policy_linear(self.map_down, select_rows(cur, p_idx).to(projection_dtype))
            if fused:
                cur = _triton_actor.scatter_silu(
                    cur, up, p_idx, flt_t[f_ps], down=down, children=c_idx, child_scale=flt_t[f_cs],
                )
                continue
            up_msg = F.silu(up.float()) * flt_t[f_ps][:, None]
            down_msg = F.silu(down.float()) * flt_t[f_cs][:, None]
            update = torch.zeros_like(cur)
            update.index_add_(0, torch.cat((p_idx, c_idx), dim=0), torch.cat((up_msg, down_msg), dim=0))
            cur = cur + update
        if prepared.map_rows is not None:
            cur = full.index_copy(0, int_t[prepared.map_rows], cur)

        if fused:
            return _triton_actor.norm(cur, None, self.output_norm, dtype), starts

        cur = policy_norm(self.output_norm, cur)
        return cur.to(dtype), starts

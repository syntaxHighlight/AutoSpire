"""Shared attention and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from kernels.torch_device import to_device
from kernels.torch_scene_attention import PackedAttention

type AffineTensors = tuple[torch.Tensor, torch.Tensor]
type StackedExperts = tuple[dict[str, int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
type CachedSplitFFN = tuple[
    tuple[AffineTensors, AffineTensors],
    dict[str, tuple[AffineTensors, AffineTensors]],
    StackedExperts,
]
type CudaGraphCharMode = tuple[str, str] | tuple[str, int] | None
type CudaGraphKey = tuple[int, int, tuple[int, ...], bool, CudaGraphCharMode, int]

_ATTN_TILE_BLOCK = 32
_MAX_TRITON_HEAD_DIM = 64
_TILE_CAP_BUCKETS = (16, 32, 48, 64, 96, 128, 192, 256, 384, 512)
_DEFAULT_MAX_CUDA_GRAPHS = 32


def _cuda_grouped_mm_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_GROUPED_MM", "1") != "0"


def cuda_graph_enabled() -> bool:
    return (
        os.environ.get("AUTOSPIRE_CUDA_GRAPH", "1") != "0"
        and os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0"
    )


def _max_cuda_graphs() -> int:
    raw = os.environ.get("AUTOSPIRE_CUDA_GRAPH_MAX_ENTRIES")
    if raw is None:
        return _DEFAULT_MAX_CUDA_GRAPHS
    try:
        return max(1, int(raw))
    except ValueError:
        return _DEFAULT_MAX_CUDA_GRAPHS


def tile_capacity(n_tiles: int) -> int:
    """Round Triton varlen attention tile count up to a coarse static bucket."""
    if n_tiles <= 0:
        return _TILE_CAP_BUCKETS[0]
    for bucket in _TILE_CAP_BUCKETS:
        if n_tiles <= bucket:
            return bucket
    return ((n_tiles + 127) // 128) * 128


def pack_static_scene_tiles(
    starts: tuple[int, ...],
    *,
    bucket_len: int,
    block: int = _ATTN_TILE_BLOCK,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], int]:
    """Build padded (offsets, tile_scene, tile_start) arrays with dummy trailing tiles pointing to an empty scene."""
    offsets_cap = bucket_len + 3
    dummy_scene = bucket_len + 1
    starts_arr = np.asarray(starts, dtype=np.int32)
    lengths = np.diff(starts_arr)
    nonempty = lengths > 0
    offsets = np.zeros(offsets_cap, dtype=np.int32)
    if not np.any(nonempty):
        tile_cap = tile_capacity(0)
        tile_scene = np.full(tile_cap, dummy_scene, dtype=np.int32)
        tile_start = np.zeros(tile_cap, dtype=np.int32)
        return offsets, tile_scene, tile_start, tile_cap

    ne_lengths = lengths[nonempty]
    ne_starts = starts_arr[:-1][nonempty]
    ne_ends = starts_arr[1:][nonempty]
    offsets[:ne_lengths.size] = ne_starts
    offsets[ne_lengths.size] = ne_ends[-1]
    # Sentinel empty scene at dummy_scene has offsets[dummy_scene] == offsets[dummy_scene + 1] == 0.

    tiles_per_scene = (ne_lengths + (block - 1)) // block
    total_tiles = int(tiles_per_scene.sum())
    tile_cap = tile_capacity(total_tiles)

    tile_scene = np.full(tile_cap, dummy_scene, dtype=np.int32)
    tile_start = np.zeros(tile_cap, dtype=np.int32)
    active_scene = np.repeat(np.arange(ne_lengths.size, dtype=np.int32), tiles_per_scene)
    tile_base = np.repeat(np.cumsum(tiles_per_scene, dtype=np.int32) - tiles_per_scene, tiles_per_scene)
    local_tile = np.arange(total_tiles, dtype=np.int32) - tile_base
    tile_scene[:total_tiles] = active_scene
    tile_start[:total_tiles] = ne_starts[active_scene] + local_tile * block
    return offsets, tile_scene, tile_start, tile_cap


def pack_static_grouped_slices(
    character_slices: Sequence[tuple[str, int, int]],
    char_index: Mapping[str, int],
    *,
    bucket_len: int,
) -> tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.int64]]:
    """Pack (offs, group_ids, char_order_ids) extended to bucket_len for CUDA Graph grouped_mm."""
    group_count = len(character_slices)
    offs = np.empty(group_count, dtype=np.int32)
    order_ids = np.empty(group_count, dtype=np.int64)
    lengths = np.empty(group_count, dtype=np.int64)
    for i, (name, start, stop) in enumerate(character_slices):
        offs[i] = stop
        order_ids[i] = char_index[name]
        lengths[i] = stop - start
    if int(offs[-1]) < bucket_len:
        lengths[-1] += bucket_len - int(offs[-1])
        offs[-1] = bucket_len
    group_ids = np.repeat(np.arange(group_count, dtype=np.int64), lengths)
    return offs, group_ids, order_ids


def cuda_graph_key(
    *,
    bucket_len: int,
    tile_cap: int,
    layer_order: tuple[int, ...],
    normalize: bool,
    char_mode: CudaGraphCharMode,
    device_index: int,
) -> CudaGraphKey:
    """Build the cache key for a captured CUDA Graph."""
    return (bucket_len, tile_cap, layer_order, normalize, char_mode, device_index)


@dataclass(slots=True)
class _CudaGraphEntry:
    graph: Any
    static_tokens: torch.Tensor
    static_i32: torch.Tensor
    static_i64: torch.Tensor | None
    static_output: torch.Tensor


class _CudaGraphCache:
    """Bounded LRU cache for captured CUDA Graphs."""

    def __init__(self, max_entries: int | None = None) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[CudaGraphKey, Any] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def _limit(self) -> int:
        return _max_cuda_graphs() if self._max_entries is None else self._max_entries

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: CudaGraphKey) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry

    def put(self, key: CudaGraphKey, entry: Any) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = entry
        limit = self._limit()
        while len(self._entries) > limit:
            self._entries.popitem(last=False)
            self.evictions += 1

    def clear(self) -> None:
        self._entries.clear()

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }


def _prepare_grouped_slices(
    character_slices: Sequence[tuple[str, int, int]], device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    offs_np = np.fromiter((stop for _, _, stop in character_slices), dtype=np.int32, count=len(character_slices))
    lengths_np = np.fromiter(
        (stop - start for _, start, stop in character_slices), dtype=np.int64, count=len(character_slices),
    )
    group_ids_np = np.repeat(np.arange(len(character_slices), dtype=np.int64), lengths_np)
    return to_device(offs_np, device, dtype=torch.int32), to_device(group_ids_np, device, dtype=torch.long)


def _grouped_expert_ffn_cuda(
    ffn_in_tokens: torch.Tensor,
    active_rows: int,
    offs: torch.Tensor,
    group_ids: torch.Tensor,
    exp_in_w_t: torch.Tensor,
    exp_in_b: torch.Tensor,
    exp_out_w_t: torch.Tensor,
    exp_out_b: torch.Tensor,
    *,
    graph_safe: bool = False,
) -> torch.Tensor:
    """Run all active character experts on CUDA BF16 (Triton when graph-capturing, else _grouped_mm)."""
    x = ffn_in_tokens if active_rows == ffn_in_tokens.shape[0] else ffn_in_tokens[:active_rows]
    x = x.contiguous()
    if graph_safe:
        from kernels._triton_cuda import triton_grouped_linear

        proj = triton_grouped_linear(x, exp_in_w_t, exp_in_b, group_ids)
        gate, up = proj.chunk(2, dim=-1)
        activated = (F.silu(gate) * up).contiguous()
        return triton_grouped_linear(activated, exp_out_w_t, exp_out_b, group_ids)
    # torch._grouped_mm expects (M, K) @ (G, K, N).
    proj = torch._grouped_mm(x, exp_in_w_t, offs=offs) + exp_in_b[group_ids]
    gate, up = proj.chunk(2, dim=-1)
    activated = (F.silu(gate) * up).contiguous()
    return torch._grouped_mm(activated, exp_out_w_t, offs=offs) + exp_out_b[group_ids]


@dataclass(frozen=True, slots=True)
class PackedReadout:
    rows: torch.Tensor
    attention: PackedAttention


def packed_readout_rows(
    starts: tuple[int, ...], rows: Sequence[Sequence[int]], *, device: torch.device,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    positions = [start + row for start, selected in zip(starts[:-1], rows, strict=True) for row in selected]
    return torch.tensor(positions, dtype=torch.long, device=device), tuple(accumulate(map(len, rows), initial=0))


def policy_linear(layer: nn.Linear, inputs: torch.Tensor) -> torch.Tensor:
    """Use the activation dtype for projections while retaining FP32 master parameters."""
    if inputs.dtype == layer.weight.dtype:
        return layer(inputs)
    weight = layer.weight.to(inputs.dtype)
    bias = None if layer.bias is None else layer.bias.to(inputs.dtype)
    return F.linear(inputs, weight, bias)


def policy_norm(layer: nn.RMSNorm, inputs: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(inputs.float(), layer.normalized_shape, layer.weight, layer.eps).to(inputs.dtype)


def sinusoidal_positions(
    length: int, width: int, dtype: torch.dtype, *, device: torch.device,
) -> torch.Tensor:
    pairs = (width + 1) // 2
    positions = torch.arange(length, dtype=torch.float32, device=device)[:, None]
    frequencies = torch.exp(torch.arange(pairs, dtype=torch.float32, device=device) * (-2 * math.log(10_000) / width))
    angles = positions * frequencies
    encoded = torch.stack((torch.sin(angles), torch.cos(angles)), dim=-1).reshape(length, pairs * 2)
    return encoded[:, :width].to(dtype)


def pad_tokens(tokens: torch.Tensor, length: int) -> torch.Tensor:
    missing = length - tokens.shape[0]
    return tokens if missing == 0 else F.pad(tokens, (0, 0, 0, missing))


def _swiglu(projected: torch.Tensor) -> torch.Tensor:
    gate, up = projected.chunk(2, dim=-1)
    return F.silu(gate) * up


class PackedMultiHeadAttention(nn.Module):
    """Bias-free Q/K/V/O linear projections preserving per-matrix weights for Muon."""

    def __init__(self, width: int, heads: int, *, key_input_dims: int | None = None) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"Attention width {width} must be divisible by heads {heads}")
        self.num_heads = heads
        key_width = width if key_input_dims is None else key_input_dims
        self.query_proj = nn.Linear(width, width, bias=False)
        self.key_proj = nn.Linear(key_width, width, bias=False)
        self.value_proj = nn.Linear(key_width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def fused_qkv_weight(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.cat(
            (self.query_proj.weight, self.key_proj.weight, self.value_proj.weight), dim=0,
        ).to(dtype)


class CharacterExpertFFN(nn.Module):
    """Per-character parallel SwiGLU branch with zero-initialized output projection."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.feed_forward_in = nn.Linear(width, 2 * hidden)
        self.feed_forward_out = nn.Linear(hidden, width)
        with torch.no_grad():
            self.feed_forward_out.weight.zero_()
            self.feed_forward_out.bias.zero_()


def _fuse_ffn_parameters(
    shared_in: AffineTensors,
    shared_out: AffineTensors,
    expert: CharacterExpertFFN,
) -> tuple[AffineTensors, AffineTensors]:
    shared_in_w, shared_in_b = shared_in
    shared_out_w, shared_out_b = shared_out
    shared_gate_w, shared_up_w = shared_in_w.chunk(2, dim=0)
    shared_gate_b, shared_up_b = shared_in_b.chunk(2, dim=0)
    expert_gate_w, expert_up_w = expert.feed_forward_in.weight.chunk(2, dim=0)
    expert_gate_b, expert_up_b = expert.feed_forward_in.bias.chunk(2, dim=0)
    fused_in = (
        torch.cat((shared_gate_w, expert_gate_w, shared_up_w, expert_up_w), dim=0),
        torch.cat((shared_gate_b, expert_gate_b, shared_up_b, expert_up_b), dim=0),
    )
    fused_out = (
        torch.cat((shared_out_w, expert.feed_forward_out.weight), dim=1),
        shared_out_b + expert.feed_forward_out.bias,
    )
    return fused_in, fused_out


def _run_affine(params: AffineTensors, inputs: torch.Tensor) -> torch.Tensor:
    weight, bias = params
    w = weight if weight.dtype == inputs.dtype else weight.to(inputs.dtype)
    b = bias if bias.dtype == inputs.dtype else bias.to(inputs.dtype)
    return F.linear(inputs, w, b)


class TransformerLayer(nn.Module):
    def __init__(
        self, width: int, heads: int, hidden: int, *,
        expert_hidden: int | None = None, characters: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width, eps=1e-5)
        self.self_attention = PackedMultiHeadAttention(width, heads)
        self.feed_forward_norm = nn.RMSNorm(width, eps=1e-5)
        self.feed_forward_in = nn.Linear(width, 2 * hidden)
        self.feed_forward_out = nn.Linear(hidden, width)
        self._expert_hidden = expert_hidden
        if expert_hidden is not None:
            self.character_experts = nn.ModuleDict({
                name: CharacterExpertFFN(width, expert_hidden) for name in characters
            })

    @property
    def has_character_experts(self) -> bool:
        return self._expert_hidden is not None

    @property
    def active_feed_forward_width(self) -> int:
        return int(self.feed_forward_out.weight.shape[1]) + (self._expert_hidden or 0)

    def fused_ffn_parameters(self, character: str) -> tuple[AffineTensors, AffineTensors]:
        expert = self.character_experts[character]
        assert isinstance(expert, CharacterExpertFFN)
        return _fuse_ffn_parameters(
            (self.feed_forward_in.weight, self.feed_forward_in.bias),
            (self.feed_forward_out.weight, self.feed_forward_out.bias),
            expert,
        )

    def forward_packed(
        self,
        tokens: torch.Tensor,
        attention: PackedAttention,
        *,
        compute_dtype: torch.dtype,
        rows: torch.Tensor | None = None,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_qkv: torch.Tensor | None = None,
        cached_ffn_by_character: dict[str, tuple[AffineTensors, AffineTensors]] | None = None,
        cached_split_ffn: CachedSplitFFN | None = None,
        grouped_slice_meta: tuple[torch.Tensor, torch.Tensor] | None = None,
        grouped_char_sel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        length, width = tokens.shape
        heads = self.self_attention.num_heads
        normalized = F.rms_norm(
            tokens.float(), self.self_norm.normalized_shape, self.self_norm.weight, self.self_norm.eps,
        )
        qkv_w = (
            self.self_attention.fused_qkv_weight(compute_dtype)
            if cached_qkv is None
            else (cached_qkv if cached_qkv.dtype == compute_dtype else cached_qkv.to(compute_dtype))
        )
        if rows is None:
            q, k, v = F.linear(normalized.to(compute_dtype), qkv_w).chunk(3, dim=-1)
        else:
            q = F.linear(normalized[rows].to(compute_dtype), qkv_w[:width])
            k, v = F.linear(normalized.to(compute_dtype), qkv_w[width:]).chunk(2, dim=-1)
            tokens = tokens[rows]
        attended = attention(
            q.reshape(len(q), heads, -1),
            k.reshape(length, heads, -1),
            v.reshape(length, heads, -1),
        ).reshape(len(q), width)
        tokens = tokens + policy_linear(self.self_attention.out_proj, attended)
        ffn_in_tokens = F.rms_norm(
            tokens.float(), self.feed_forward_norm.normalized_shape,
            self.feed_forward_norm.weight, self.feed_forward_norm.eps,
        ).to(compute_dtype)

        if not self.has_character_experts:
            projected = policy_linear(self.feed_forward_in, ffn_in_tokens)
            return tokens + policy_linear(self.feed_forward_out, _swiglu(projected))

        if character_slices is not None and len(character_slices) > 1:
            # Run shared FFN once across the full batch and only slice compact per-character experts.
            if cached_split_ffn is not None:
                (sh_in, sh_out), exp_map, stacked_exp = cached_split_ffn
                shared_out = _run_affine(sh_out, _swiglu(_run_affine(sh_in, ffn_in_tokens)))
            else:
                shared_out = policy_linear(
                    self.feed_forward_out, _swiglu(policy_linear(self.feed_forward_in, ffn_in_tokens)),
                )
                exp_map = None
                stacked_exp = None

            if (
                tokens.device.type == "cuda"
                and compute_dtype == torch.bfloat16
                and _cuda_grouped_mm_enabled()
                and character_slices[0][1] == 0
                and all(
                    character_slices[i][2] == character_slices[i + 1][1]
                    for i in range(len(character_slices) - 1)
                )
            ):
                if stacked_exp is not None:
                    char_index, all_in_w_t, all_in_b, all_out_w_t, all_out_b = stacked_exp
                    if grouped_char_sel is not None:
                        exp_in_w_t = all_in_w_t.index_select(0, grouped_char_sel)
                        exp_in_b = all_in_b.index_select(0, grouped_char_sel)
                        exp_out_w_t = all_out_w_t.index_select(0, grouped_char_sel)
                        exp_out_b = all_out_b.index_select(0, grouped_char_sel)
                    else:
                        order_ids = [char_index[name] for name, _, _ in character_slices]
                        if len(order_ids) == all_in_w_t.shape[0] and order_ids == list(range(len(order_ids))):
                            exp_in_w_t, exp_in_b, exp_out_w_t, exp_out_b = all_in_w_t, all_in_b, all_out_w_t, all_out_b
                        else:
                            sel = torch.tensor(order_ids, dtype=torch.long, device=tokens.device)
                            exp_in_w_t = all_in_w_t.index_select(0, sel)
                            exp_in_b = all_in_b.index_select(0, sel)
                            exp_out_w_t = all_out_w_t.index_select(0, sel)
                            exp_out_b = all_out_b.index_select(0, sel)
                else:
                    experts: list[CharacterExpertFFN] = []
                    for name, _, _ in character_slices:
                        expert = self.character_experts[name]
                        assert isinstance(expert, CharacterExpertFFN)
                        experts.append(expert)
                    exp_in_w_t = torch.stack([e.feed_forward_in.weight.to(compute_dtype) for e in experts], dim=0).transpose(-1, -2)
                    exp_in_b = torch.stack([e.feed_forward_in.bias.to(compute_dtype) for e in experts], dim=0)
                    exp_out_w_t = torch.stack([e.feed_forward_out.weight.to(compute_dtype) for e in experts], dim=0).transpose(-1, -2)
                    exp_out_b = torch.stack([e.feed_forward_out.bias.to(compute_dtype) for e in experts], dim=0)
                offs, group_ids = (
                    grouped_slice_meta
                    if grouped_slice_meta is not None
                    else _prepare_grouped_slices(character_slices, tokens.device)
                )
                active_rows = len(ffn_in_tokens) if grouped_char_sel is not None else character_slices[-1][2]
                expert_out = _grouped_expert_ffn_cuda(
                    ffn_in_tokens, active_rows, offs, group_ids,
                    exp_in_w_t, exp_in_b, exp_out_w_t, exp_out_b,
                    graph_safe=grouped_char_sel is not None,
                )
            elif exp_map is not None:
                parts = [
                    _run_affine(exp_map[name][1], _swiglu(_run_affine(exp_map[name][0], ffn_in_tokens[start:stop])))
                    for name, start, stop in character_slices
                ]
                expert_out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            else:
                parts = []
                for name, start, stop in character_slices:
                    expert = self.character_experts[name]
                    assert isinstance(expert, CharacterExpertFFN)
                    parts.append(policy_linear(
                        expert.feed_forward_out, _swiglu(policy_linear(expert.feed_forward_in, ffn_in_tokens[start:stop])),
                    ))
                expert_out = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            if len(expert_out) < len(tokens):
                expert_out = pad_tokens(expert_out, len(tokens))
            return tokens + shared_out + expert_out

        active_character = character if character is not None else (character_slices[0][0] if character_slices else None)
        if active_character is None:
            raise ValueError("Character expert layer requires an active character")
        ffn_in, ffn_out = (
            cached_ffn_by_character[active_character]
            if cached_ffn_by_character is not None
            else self.fused_ffn_parameters(active_character)
        )
        return tokens + _run_affine(ffn_out, _swiglu(_run_affine(ffn_in, ffn_in_tokens)))


class TransformerStack(nn.Module):
    def __init__(
        self, width: int, heads: int, layers: int, hidden: int, *,
        expert_layers: Sequence[int] = (), shared_hidden: int | None = None,
        expert_hidden: int | None = None, characters: Sequence[str] = (),
    ) -> None:
        super().__init__()
        expert_set = set(expert_layers)
        if expert_set and (shared_hidden is None or expert_hidden is None or not characters):
            raise ValueError("Character expert stack requires shared_hidden, expert_hidden, and characters")
        self.blocks = nn.ModuleList([
            TransformerLayer(
                width, heads,
                shared_hidden if index in expert_set and shared_hidden is not None else hidden,
                expert_hidden=expert_hidden if index in expert_set else None,
                characters=characters if index in expert_set else (),
            )
            for index in range(layers)
        ])
        self.final_norm = nn.RMSNorm(width, eps=1e-5)
        self._head_width = width // heads
        self._cuda_graphs = _CudaGraphCache()
        self._cuda_graph_pool: Any = None

    def clear_cuda_graphs(self) -> None:
        self._cuda_graphs.clear()
        self._cuda_graph_pool = None

    def cuda_graph_stats(self) -> dict[str, int]:
        return self._cuda_graphs.stats()

    def _apply(self, fn: Any, recurse: bool = True) -> Self:
        result = super()._apply(fn, recurse=recurse)
        self.clear_cuda_graphs()
        return result

    def can_use_cuda_graph(
        self,
        tokens: torch.Tensor,
        starts: tuple[int, ...],
        *,
        compute_dtype: torch.dtype,
        layer_order: Sequence[int] | None = None,
        readout: PackedReadout | None = None,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_qkv: Sequence[torch.Tensor] | None = None,
        cached_ffn: Sequence[dict[str, tuple[AffineTensors, AffineTensors]] | None] | None = None,
        cached_split_ffn: Sequence[CachedSplitFFN | None] | None = None,
    ) -> bool:
        if (
            readout is not None
            or not cuda_graph_enabled()
            or tokens.device.type != "cuda"
            or not torch.cuda.is_available()
            or compute_dtype != torch.bfloat16
            or not (torch.is_inference_mode_enabled() or not torch.is_grad_enabled())
            or len(tokens) == 0
            or len(starts) < 2
            or starts[-1] <= 0
            or cached_qkv is None
            or not (1 <= self._head_width <= _MAX_TRITON_HEAD_DIM)
        ):
            return False
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        has_experts = any(
            isinstance(self.blocks[i], TransformerLayer) and self.blocks[i].has_character_experts
            for i in order
        )
        if not has_experts:
            return True
        if character_slices is not None and len(character_slices) > 1:
            return (
                _cuda_grouped_mm_enabled()
                and cached_split_ffn is not None
                and character_slices[0][1] == 0
                and all(stop > start for _, start, stop in character_slices)
                and all(
                    character_slices[i][2] == character_slices[i + 1][1]
                    for i in range(len(character_slices) - 1)
                )
            )
        active_character = character if character is not None else (character_slices[0][0] if character_slices else None)
        return active_character is not None and cached_ffn is not None

    def packed_cuda_graph(
        self,
        tokens: torch.Tensor,
        starts: tuple[int, ...],
        *,
        compute_dtype: torch.dtype,
        normalize: bool = True,
        layer_order: Sequence[int] | None = None,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_qkv: Sequence[torch.Tensor] | None = None,
        cached_ffn: Sequence[dict[str, tuple[AffineTensors, AffineTensors]] | None] | None = None,
        cached_split_ffn: Sequence[CachedSplitFFN | None] | None = None,
    ) -> torch.Tensor:
        """Execute frozen-cache CUDA BF16 Transformer body via captured/replayed CUDA Graph."""
        assert cached_qkv is not None
        device = tokens.device
        bucket_len = int(tokens.shape[0])
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        has_experts = any(
            isinstance(self.blocks[i], TransformerLayer) and self.blocks[i].has_character_experts
            for i in order
        )

        offsets_np, tile_scene_np, tile_start_np, tile_cap = pack_static_scene_tiles(
            starts, bucket_len=bucket_len,
        )
        offsets_cap = offsets_np.size

        char_mode: CudaGraphCharMode = None
        i64_np: NDArray[np.int64] | None = None
        if has_experts:
            if character_slices is not None and len(character_slices) > 1:
                assert cached_split_ffn is not None
                char_index: dict[str, int] | None = None
                for i in order:
                    split_entry = cached_split_ffn[i]
                    if split_entry is not None:
                        char_index = split_entry[2][0]
                        break
                assert char_index is not None
                offs_np, group_ids_np, order_ids_np = pack_static_grouped_slices(
                    character_slices, char_index, bucket_len=bucket_len,
                )
                char_mode = ("grouped", len(character_slices))
                i32_np = np.concatenate((offsets_np, tile_scene_np, tile_start_np, offs_np))
                i64_np = np.concatenate((group_ids_np, order_ids_np))
            else:
                active_character = (
                    character if character is not None else (character_slices[0][0] if character_slices else None)
                )
                assert active_character is not None
                char_mode = ("single", active_character)
                i32_np = np.concatenate((offsets_np, tile_scene_np, tile_start_np))
        else:
            i32_np = np.concatenate((offsets_np, tile_scene_np, tile_start_np))

        device_index = 0 if device.index is None else int(device.index)
        key = cuda_graph_key(
            bucket_len=bucket_len,
            tile_cap=tile_cap,
            layer_order=order,
            normalize=normalize,
            char_mode=char_mode,
            device_index=device_index,
        )
        tokens_f32 = tokens.float()
        entry: _CudaGraphEntry | None = self._cuda_graphs.get(key)
        if entry is None:
            from kernels._triton_cuda import triton_scene_attention_static

            with torch.inference_mode(False), torch.no_grad():
                static_tokens = torch.empty_like(tokens_f32)
                static_tokens.copy_(tokens_f32)
                static_i32 = torch.empty(i32_np.size, dtype=torch.int32, device=device)
                static_i32.copy_(torch.from_numpy(i32_np), non_blocking=True)
                static_offsets = static_i32[:offsets_cap]
                static_tile_scene = static_i32[offsets_cap:offsets_cap + tile_cap]
                static_tile_start = static_i32[offsets_cap + tile_cap:offsets_cap + 2 * tile_cap]

                static_i64: torch.Tensor | None = None
                grouped_meta: tuple[torch.Tensor, torch.Tensor] | None = None
                grouped_sel: torch.Tensor | None = None
                if i64_np is not None:
                    static_i64 = torch.empty(i64_np.size, dtype=torch.long, device=device)
                    static_i64.copy_(torch.from_numpy(i64_np), non_blocking=True)
                    static_offs = static_i32[offsets_cap + 2 * tile_cap:]
                    static_group_ids = static_i64[:bucket_len]
                    grouped_sel = static_i64[bucket_len:]
                    grouped_meta = (static_offs, static_group_ids)

                static_attn = triton_scene_attention_static(
                    static_offsets, static_tile_scene, static_tile_start, tile_cap,
                )

                def run_body() -> torch.Tensor:
                    x = static_tokens
                    for idx in order:
                        block = self.blocks[idx]
                        assert isinstance(block, TransformerLayer)
                        x = block.forward_packed(
                            x, static_attn, compute_dtype=compute_dtype,
                            character=character, character_slices=character_slices,
                            cached_qkv=cached_qkv[idx],
                            cached_ffn_by_character=None if cached_ffn is None else cached_ffn[idx],
                            cached_split_ffn=None if cached_split_ffn is None else cached_split_ffn[idx],
                            grouped_slice_meta=grouped_meta,
                            grouped_char_sel=grouped_sel,
                        )
                    return policy_norm(self.final_norm, x) if normalize else x

                side_stream = torch.cuda.Stream(device=device)
                side_stream.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(side_stream):
                    for _ in range(2):
                        _ = run_body()
                torch.cuda.current_stream(device=device).wait_stream(side_stream)

                if self._cuda_graph_pool is None:
                    self._cuda_graph_pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._cuda_graph_pool, stream=side_stream):
                    static_output = run_body()

                entry = _CudaGraphEntry(
                    graph=graph,
                    static_tokens=static_tokens,
                    static_i32=static_i32,
                    static_i64=static_i64,
                    static_output=static_output,
                )
                self._cuda_graphs.put(key, entry)
                entry.graph.replay()
            return entry.static_output.clone()

        entry.static_tokens.copy_(tokens_f32)
        entry.static_i32.copy_(torch.from_numpy(i32_np), non_blocking=True)
        if entry.static_i64 is not None:
            assert i64_np is not None
            entry.static_i64.copy_(torch.from_numpy(i64_np), non_blocking=True)
        entry.graph.replay()
        return entry.static_output.clone()

    def packed(
        self,
        tokens: torch.Tensor,
        attention: PackedAttention,
        *,
        compute_dtype: torch.dtype,
        normalize: bool = True,
        layer_order: Sequence[int] | None = None,
        readout: PackedReadout | None = None,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_qkv: Sequence[torch.Tensor] | None = None,
        cached_ffn: Sequence[dict[str, tuple[AffineTensors, AffineTensors]] | None] | None = None,
        cached_split_ffn: Sequence[CachedSplitFFN | None] | None = None,
    ) -> torch.Tensor:
        tokens = tokens.float()
        if not len(tokens):
            return tokens
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        body = order if readout is None else order[:-1]
        grouped_meta: tuple[torch.Tensor, torch.Tensor] | None = None
        if (
            tokens.device.type == "cuda"
            and compute_dtype == torch.bfloat16
            and _cuda_grouped_mm_enabled()
            and character_slices is not None
            and len(character_slices) > 1
            and character_slices[0][1] == 0
            and all(
                character_slices[i][2] == character_slices[i + 1][1]
                for i in range(len(character_slices) - 1)
            )
            and any(isinstance(self.blocks[i], TransformerLayer) and self.blocks[i].has_character_experts for i in body)
        ):
            grouped_meta = _prepare_grouped_slices(character_slices, tokens.device)
        for index in body:
            block = self.blocks[index]
            assert isinstance(block, TransformerLayer)
            tokens = block.forward_packed(
                tokens, attention, compute_dtype=compute_dtype,
                character=character, character_slices=character_slices,
                cached_qkv=None if cached_qkv is None else cached_qkv[index],
                cached_ffn_by_character=None if cached_ffn is None else cached_ffn[index],
                cached_split_ffn=None if cached_split_ffn is None else cached_split_ffn[index],
                grouped_slice_meta=grouped_meta,
            )
        if readout is not None:
            index = order[-1]
            block = self.blocks[index]
            assert isinstance(block, TransformerLayer)
            # Keep thin query / dense K,V readout GEMMs in FP32 across batch shapes.
            tokens = block.forward_packed(
                tokens, readout.attention, compute_dtype=torch.float32, rows=readout.rows,
                character=character, character_slices=character_slices,
                cached_qkv=None if cached_qkv is None else cached_qkv[index],
                cached_ffn_by_character=None if cached_ffn is None else cached_ffn[index],
                cached_split_ffn=None if cached_split_ffn is None else cached_split_ffn[index],
            )
        return policy_norm(self.final_norm, tokens) if normalize else tokens

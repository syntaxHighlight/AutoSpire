"""Shared attention and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise
from typing import Any, Self

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from kernels.actor import use_scene_kernels
from kernels.torch_device import copy_from_host_, cuda_graph_capture, to_device
from kernels.torch_scene_attention import PackedAttention

from .frozen_weights import FrozenLinear

type AffineTensors = tuple[torch.Tensor, torch.Tensor]
type StackedExperts = tuple[dict[str, int], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
type CachedSplitFFN = tuple[
    tuple[AffineTensors, AffineTensors],
    dict[str, tuple[AffineTensors, AffineTensors]],
    StackedExperts,
]
type CudaGraphKey = tuple[int, int, tuple[int, ...], bool, int]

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


def graph_tile_capacity(bucket_len: int, n_tiles: int, block: int = _ATTN_TILE_BLOCK) -> int:
    """Reserve 50% over dense tiling for scene boundaries, then bucket overflow separately."""
    capacity = (3 * bucket_len + 2 * block - 1) // (2 * block)
    return capacity if n_tiles <= capacity else tile_capacity(n_tiles)


def pack_static_scene_tiles(
    starts: tuple[int, ...],
    *,
    bucket_len: int,
    block: int = _ATTN_TILE_BLOCK,
    max_scenes: int | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], int]:
    """Build padded (offsets, tile_scene, tile_start) arrays with dummy trailing tiles pointing to an empty scene."""
    dummy_scene = (bucket_len if max_scenes is None else max_scenes) + 1
    offsets_cap = dummy_scene + 2
    starts_arr = np.asarray(starts, dtype=np.int32)
    lengths = np.diff(starts_arr)
    nonempty = lengths > 0
    offsets = np.zeros(offsets_cap, dtype=np.int32)
    ne_lengths = lengths[nonempty]
    ne_starts = starts_arr[:-1][nonempty]
    offsets[:ne_lengths.size] = ne_starts
    if ne_lengths.size:
        offsets[ne_lengths.size] = starts_arr[-1]
    # Sentinel empty scene at dummy_scene has offsets[dummy_scene] == offsets[dummy_scene + 1] == 0.

    tiles_per_scene = (ne_lengths + (block - 1)) // block
    total_tiles = int(tiles_per_scene.sum())
    if max_scenes is None:
        tile_cap = graph_tile_capacity(bucket_len, total_tiles, block)
    else:
        # Each nonempty scene consumes one row in its first tile. Additional
        # tiles cost at least one full block, regardless of fragmentation.
        tile_cap = max_scenes + (bucket_len - max_scenes) // block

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
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Map rows to dense, ordered groups and groups to the fixed expert weight table."""
    group_ids = np.empty(bucket_len, dtype=np.int32)
    expert_ids = np.zeros(len(char_index), dtype=np.int32)
    # plan_scene_gather emits one contiguous slice per distinct character.
    for group, (name, start, stop) in enumerate(character_slices):
        group_ids[start:stop] = group
        expert_ids[group] = char_index[name]
    group_ids[character_slices[-1][2]:] = len(character_slices) - 1
    return group_ids, expert_ids


@dataclass(frozen=True, slots=True, eq=False)
class PreparedGraph:
    indices: NDArray[np.int32]
    offsets_cap: int
    tile_cap: int


def prepare_graph(
    starts: tuple[int, ...], bucket_len: int, character_slices: Sequence[tuple[str, int, int]] | None,
    char_index: Mapping[str, int] | None,
) -> PreparedGraph:
    offsets, scenes, tiles, tile_cap = pack_static_scene_tiles(starts, bucket_len=bucket_len)
    indices = [offsets, scenes, tiles]
    if char_index is not None:
        assert character_slices
        indices.extend(pack_static_grouped_slices(character_slices, char_index, bucket_len=bucket_len))
    return PreparedGraph(np.concatenate(indices), offsets.size, tile_cap)


def cuda_graph_key(
    *,
    bucket_len: int,
    tile_cap: int,
    layer_order: tuple[int, ...],
    normalize: bool,
    device_index: int,
) -> CudaGraphKey:
    """Build the cache key for a captured CUDA Graph."""
    return (bucket_len, tile_cap, layer_order, normalize, device_index)


@dataclass(slots=True)
class _CudaGraphEntry:
    graph: Any
    static_tokens: torch.Tensor
    static_i32: torch.Tensor
    static_output: torch.Tensor


class _CudaGraphCache:
    """Bounded LRU cache for captured CUDA Graphs."""

    def __init__(self, max_entries: int | None = None) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[CudaGraphKey, Any] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.captures = 0
        self.fallbacks = 0
        self.replay_only = False
        self._seen: OrderedDict[CudaGraphKey, None] | None = None

    def begin_warmup(self) -> None:
        """Admit repeated keys only during the serial startup of a pipelined Actor."""
        self._seen = OrderedDict()

    def seal(self) -> None:
        self.replay_only = True
        self._seen = None

    def admit(self, key: CudaGraphKey) -> bool:
        if self.replay_only:
            self.fallbacks += 1
            return False
        if self._seen is None:
            return True
        if key in self._seen:
            del self._seen[key]
            return True
        self._seen[key] = None
        if len(self._seen) > self._limit():
            self._seen.popitem(last=False)
        self.fallbacks += 1
        return False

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
        self.captures += 1
        self._entries[key] = entry
        limit = self._limit()
        while len(self._entries) > limit:
            self._entries.popitem(last=False)
            self.evictions += 1

    def clear(self) -> None:
        self._entries.clear()
        if self._seen is not None:
            self._seen.clear()

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "captures": self.captures,
            "fallbacks": self.fallbacks,
        }


@dataclass(frozen=True, slots=True)
class _GroupedSlices:
    offsets: torch.Tensor
    group_ids: torch.Tensor
    selection: slice | torch.Tensor | None


@dataclass(frozen=True, slots=True)
class _GraphExperts:
    group_ids: torch.Tensor
    expert_ids: torch.Tensor


def _prepare_grouped_slices(
    character_slices: Sequence[tuple[str, int, int]], device: torch.device,
    char_index: Mapping[str, int] | None = None,
) -> _GroupedSlices:
    offs_np = np.fromiter((stop for _, _, stop in character_slices), dtype=np.int32, count=len(character_slices))
    lengths_np = np.fromiter(
        (stop - start for _, start, stop in character_slices), dtype=np.int64, count=len(character_slices),
    )
    group_ids_np = np.repeat(np.arange(len(character_slices), dtype=np.int64), lengths_np)
    offsets = to_device(offs_np, device, dtype=torch.int32)
    selection: slice | torch.Tensor | None = None
    if char_index is not None:
        # All frozen expert layers use the same character order. Transfer one
        # permutation with the group IDs instead of synchronizing in each layer.
        order = [char_index[name] for name, _, _ in character_slices]
        stop = order[0] + len(order)
        if order == list(range(order[0], stop)):
            selection = slice(order[0], stop)
        else:
            packed = np.concatenate((group_ids_np, np.asarray(order, dtype=np.int64)))
            groups, indices = to_device(packed, device, dtype=torch.long).split((len(group_ids_np), len(order)))
            return _GroupedSlices(offsets, groups, indices)
    return _GroupedSlices(offsets, to_device(group_ids_np, device, dtype=torch.long), selection)


def _grouped_expert_ffn_cuda(
    ffn_in_tokens: torch.Tensor,
    active_rows: int,
    offs: torch.Tensor,
    group_ids: torch.Tensor,
    exp_in_w_t: torch.Tensor,
    exp_in_b: torch.Tensor,
    exp_out_w_t: torch.Tensor,
    exp_out_b: torch.Tensor,
) -> torch.Tensor:
    """Run the active character experts in eager mode."""
    x = ffn_in_tokens if active_rows == ffn_in_tokens.shape[0] else ffn_in_tokens[:active_rows]
    x = x.contiguous()
    # torch._grouped_mm expects (M, K) @ (G, K, N).
    proj = torch._grouped_mm(x, exp_in_w_t, offs=offs) + exp_in_b.index_select(0, group_ids)
    gate, up = proj.chunk(2, dim=-1)
    activated = (F.silu(gate) * up).contiguous()
    return torch._grouped_mm(activated, exp_out_w_t, offs=offs) + exp_out_b.index_select(0, group_ids)


@dataclass(frozen=True, slots=True)
class PackedReadout:
    rows: torch.Tensor
    attention: PackedAttention


def select_rows(values: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather nonnegative packed row IDs, using index_add in CUDA backward even with repeats."""
    return values.index_select(0, rows) if values.is_cuda else values[rows]


def packed_readout_rows(
    starts: tuple[int, ...], rows: Sequence[Sequence[int]], *, device: torch.device,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    positions = [start + row for start, selected in zip(starts[:-1], rows, strict=True) for row in selected]
    return torch.tensor(positions, dtype=torch.long, device=device), tuple(accumulate(map(len, rows), initial=0))


def policy_linear(layer: nn.Linear, inputs: torch.Tensor) -> torch.Tensor:
    """Use the activation dtype for projections while retaining FP32 master parameters."""
    if inputs.dtype == layer.weight.dtype:
        return layer(inputs)
    if isinstance(layer, FrozenLinear) and layer.frozen and not torch.is_grad_enabled():
        assert layer.frozen_weight is not None
        return F.linear(inputs, layer.frozen_weight, layer.frozen_bias)
    weight = layer.weight.to(inputs.dtype)
    bias = None if layer.bias is None else layer.bias.to(inputs.dtype)
    return F.linear(inputs, weight, bias)


def policy_norm(layer: nn.RMSNorm, inputs: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(inputs.float(), layer.normalized_shape, layer.weight, layer.eps).to(inputs.dtype)


def _projection_norm(layer: nn.RMSNorm, tokens: torch.Tensor, dtype: torch.dtype, *, fused: bool) -> torch.Tensor:
    if fused:
        from kernels._triton_actor import norm

        return norm(tokens, None, layer, dtype)
    return F.rms_norm(tokens.float(), layer.normalized_shape, layer.weight, layer.eps).to(dtype)


def _residual_norm(
    tokens: torch.Tensor, delta: torch.Tensor, layer: nn.RMSNorm, *, fused: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if fused and torch.is_grad_enabled():
        from kernels._triton_learner import residual_norm

        return residual_norm(tokens, delta, layer)
    tokens = tokens + delta
    return tokens, _projection_norm(layer, tokens, delta.dtype, fused=fused)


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
    if projected.dtype == torch.bfloat16 and torch.is_grad_enabled() and use_scene_kernels(projected.device):
        from kernels._triton_cuda import swiglu

        return swiglu(projected)
    gate, up = projected.chunk(2, dim=-1)
    return F.silu(gate) * up


class PackedMultiHeadAttention(nn.Module):
    """One QKV projection with three independent square Muon matrices."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"Attention width {width} must be divisible by heads {heads}")
        self.num_heads = heads
        self.qkv_proj = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = FrozenLinear(width, width, bias=False)

    def fused_qkv_weight(self, dtype: torch.dtype, *, out: torch.Tensor | None = None) -> torch.Tensor:
        weight = self.qkv_proj.weight
        if out is not None:
            return out.copy_(weight)
        return weight.to(dtype, copy=not torch.is_grad_enabled())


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


type _Tensors = tuple[torch.Tensor, ...]


class _ProjectionCopy(torch.autograd.Function):
    """Attach fresh autograd edges to the same BF16 storage at every layer use."""

    @staticmethod
    def forward(ctx: Any, copies: _Tensors, *masters: torch.Tensor) -> _Tensors:
        ctx.shared_width = masters[2].shape[1] if len(masters) == 8 else None
        return tuple(copy.detach() for copy in copies)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[None, *tuple[torch.Tensor, ...]]:
        # Convert before accumulating into tied layers, shared experts or earlier microbatches.
        values = tuple(torch.empty_like(grad, dtype=torch.float32) for grad in grads)
        torch._foreach_copy_(values, grads)
        if ctx.shared_width is None:
            return None, *values
        # The FFN stores [shared gate, expert gate, shared up, expert up].
        # Invert that layout and send the combined bias cotangent to both branches.
        weight, bias, out, out_bias = values
        hidden = ctx.shared_width
        weights = weight.unflatten(0, (2, -1))
        biases = bias.unflatten(0, (2, -1))
        return (
            None, weights[:, :hidden].flatten(0, 1), biases[:, :hidden].flatten(), out[:, :hidden], out_bias,
            weights[:, hidden:].flatten(0, 1), biases[:, hidden:].flatten(), out[:, hidden:], out_bias,
        )


@dataclass(frozen=True, slots=True)
class _Projection:
    masters: _Tensors
    copies: _Tensors

    def bind(self) -> _Tensors:
        return _ProjectionCopy.apply(self.copies, *self.masters)


@dataclass(frozen=True, slots=True)
class _TrainingWeights:
    versions: tuple[int, ...]
    attention: _Projection
    ffns: dict[str | None, _Projection]

    def ffn(self, character: str | None, tokens: torch.Tensor) -> torch.Tensor:
        wi, bi, wo, bo = self.ffns[character].bind()
        return F.linear(_swiglu(F.linear(tokens, wi, bi)), wo, bo)


@torch.no_grad()
def refresh_training_weights(model: nn.Module) -> None:
    """Publish detached, physically packed BF16 weights once per master version."""
    sources: list[torch.Tensor] = []
    destinations: list[torch.Tensor] = []
    pending: list[tuple[TransformerLayer, _TrainingWeights]] = []

    def projection(masters: _Tensors, packed: _Tensors) -> _Projection:
        copies = tuple(torch.empty_like(value, dtype=torch.bfloat16) for value in packed)
        sources.extend(packed)
        destinations.extend(copies)
        return _Projection(masters, copies)

    for layer in model.modules():
        if not isinstance(layer, TransformerLayer):
            continue
        versions = tuple(param._version for param in layer.parameters())
        if layer.training_weights is not None and versions == layer.training_weights.versions:
            continue
        attention = layer.self_attention.qkv_proj.weight, layer.self_attention.out_proj.weight
        shared = (layer.feed_forward_in.weight, layer.feed_forward_in.bias,
                  layer.feed_forward_out.weight, layer.feed_forward_out.bias)
        ffns: dict[str | None, _Projection] = {}
        if layer.has_character_experts:
            for name, expert in layer.character_experts.items():
                assert isinstance(expert, CharacterExpertFFN)
                inputs, outputs = layer.fused_ffn_parameters(name)
                masters = (*shared, expert.feed_forward_in.weight, expert.feed_forward_in.bias,
                           expert.feed_forward_out.weight, expert.feed_forward_out.bias)
                ffns[name] = projection(masters, (*inputs, *outputs))
        else:
            ffns[None] = projection(shared, shared)
        pending.append((layer, _TrainingWeights(versions, projection(attention, attention), ffns)))
    if pending:
        torch._foreach_copy_(destinations, sources)
        # Finite FP32 masters can overflow when summed or rounded to BF16.
        # Validate before replacing any layer so publication can roll back.
        peaks = torch._foreach_norm(destinations, float("inf"))
        if not math.isfinite(torch.stack(peaks).amax().item()):
            raise FloatingPointError("Nonfinite BF16 training weights")
        for layer, weights in pending:
            layer.training_weights = weights


def clear_training_weights(model: nn.Module) -> None:
    for layer in model.modules():
        if isinstance(layer, TransformerLayer):
            layer.training_weights = None


class TransformerLayer(nn.Module):
    def __init__(
        self, width: int, heads: int, hidden: int, *,
        expert_hidden: int | None = None, characters: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width, eps=1e-5)
        self.self_attention = PackedMultiHeadAttention(width, heads)
        self.feed_forward_norm = nn.RMSNorm(width, eps=1e-5)
        self.feed_forward_in = FrozenLinear(width, 2 * hidden)
        self.feed_forward_out = FrozenLinear(hidden, width)
        self.training_weights: _TrainingWeights | None = None
        self._critic_qkv: torch.Tensor | None = None
        self._use_critic_qkv = False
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

    def refresh_projections(self, dtype: torch.dtype, *, critic: bool) -> None:
        self.self_attention.out_proj.refresh(dtype)
        if not self.has_character_experts:
            self.feed_forward_in.refresh(dtype)
            self.feed_forward_out.refresh(dtype)
        self._use_critic_qkv = critic
        if critic:
            self._critic_qkv = self.self_attention.fused_qkv_weight(dtype, out=self._critic_qkv)

    def disable_projections(self, *, release: bool) -> None:
        for layer in (self.self_attention.out_proj, self.feed_forward_in, self.feed_forward_out):
            layer.disable(release=release)
        self._use_critic_qkv = False
        if release:
            self._critic_qkv = None

    def fused_ffn_parameters(self, character: str) -> tuple[AffineTensors, AffineTensors]:
        expert = self.character_experts[character]
        assert isinstance(expert, CharacterExpertFFN)
        return _fuse_ffn_parameters(
            (self.feed_forward_in.weight, self.feed_forward_in.bias),
            (self.feed_forward_out.weight, self.feed_forward_out.bias),
            expert,
        )

    def _attention(
        self, normalized: torch.Tensor, attention: PackedAttention, weight: torch.Tensor, rows: torch.Tensor | None,
    ) -> torch.Tensor:
        length, width = normalized.shape
        heads = self.self_attention.num_heads
        if rows is None:
            q, k, v = F.linear(normalized, weight).chunk(3, dim=-1)
        else:
            q = F.linear(select_rows(normalized, rows), weight[:width])
            k, v = F.linear(normalized, weight[width:]).chunk(2, dim=-1)
        return attention(
            q.reshape(len(q), heads, -1),
            k.reshape(length, heads, -1),
            v.reshape(length, heads, -1),
        ).reshape(len(q), width)

    def training_residual(
        self, tokens: torch.Tensor, attention: PackedAttention, normalized: torch.Tensor,
        character: str | None, character_slices: Sequence[tuple[str, int, int]] | None, *, fused_norm: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.training_weights
        assert weights is not None
        qkv, output = weights.attention.bind()
        delta = F.linear(self._attention(normalized, attention, qkv, None), output)
        tokens, inputs = _residual_norm(tokens, delta, self.feed_forward_norm, fused=fused_norm)
        if not self.has_character_experts:
            return tokens, weights.ffn(None, inputs)
        if character_slices is not None and len(character_slices) > 1:
            # Preserve the per-character addmm bias rounding even in a mixed physical batch.
            parts = [weights.ffn(name, inputs[start:stop]) for name, start, stop in character_slices]
            return tokens, pad_tokens(torch.cat(parts), len(tokens))
        active = character if character is not None else (character_slices[0][0] if character_slices else None)
        if active is None:
            raise ValueError("Character expert layer requires an active character")
        return tokens, weights.ffn(active, inputs)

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
        grouped_slice_meta: _GroupedSlices | _GraphExperts | None = None,
        fused_norm: bool = False,
    ) -> torch.Tensor:
        normalized = _projection_norm(self.self_norm, tokens, compute_dtype, fused=fused_norm)
        if rows is None and self.training_weights is not None and torch.is_grad_enabled() and compute_dtype == torch.bfloat16:
            tokens, delta = self.training_residual(
                tokens, attention, normalized, character, character_slices, fused_norm=fused_norm,
            )
            return tokens + delta
        if self._use_critic_qkv and not torch.is_grad_enabled():
            cached_qkv = self._critic_qkv
        qkv_w = (
            self.self_attention.fused_qkv_weight(compute_dtype)
            if cached_qkv is None
            else (cached_qkv if cached_qkv.dtype == compute_dtype else cached_qkv.to(compute_dtype))
        )
        attended = self._attention(normalized, attention, qkv_w, rows)
        if rows is not None:
            tokens = select_rows(tokens, rows)
        delta = policy_linear(self.self_attention.out_proj, attended)
        tokens, ffn_in_tokens = _residual_norm(tokens, delta, self.feed_forward_norm, fused=fused_norm)

        if not self.has_character_experts:
            projected = policy_linear(self.feed_forward_in, ffn_in_tokens)
            return tokens + policy_linear(self.feed_forward_out, _swiglu(projected))

        if isinstance(grouped_slice_meta, _GraphExperts):
            from kernels._triton_cuda import triton_grouped_linear

            # Even a single character uses the same graph. Only the routing buffer
            # changes between replays, never the captured expert weight addresses.
            assert cached_split_ffn is not None
            (sh_in, sh_out), _, (_, w_in, b_in, w_out, b_out) = cached_split_ffn
            shared = _run_affine(sh_out, _swiglu(_run_affine(sh_in, ffn_in_tokens)))
            groups, experts = grouped_slice_meta.group_ids, grouped_slice_meta.expert_ids
            projected = triton_grouped_linear(ffn_in_tokens, w_in, b_in, groups, experts)
            expert_out = triton_grouped_linear(_swiglu(projected), w_out, b_out, groups, experts)
            return tokens + shared + expert_out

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
                meta = grouped_slice_meta or _prepare_grouped_slices(
                    character_slices, tokens.device, stacked_exp[0] if stacked_exp is not None else None,
                )
                if stacked_exp is not None:
                    _, all_in_w_t, all_in_b, all_out_w_t, all_out_b = stacked_exp
                    sel = meta.selection
                    if isinstance(sel, slice):
                        exp_in_w_t, exp_in_b = all_in_w_t[sel], all_in_b[sel]
                        exp_out_w_t, exp_out_b = all_out_w_t[sel], all_out_b[sel]
                    else:
                        assert sel is not None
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
                expert_out = _grouped_expert_ffn_cuda(
                    ffn_in_tokens, character_slices[-1][2], meta.offsets, meta.group_ids,
                    exp_in_w_t, exp_in_b, exp_out_w_t, exp_out_b,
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
        self.allow_cuda_graphs = True
        self._cuda_graphs = _CudaGraphCache()
        self._cuda_graph_pool: Any = None

    def begin_graph_warmup(self) -> None:
        self._cuda_graphs.begin_warmup()

    def seal_cuda_graphs(self) -> None:
        """One-way transition, including across weight refreshes and cache invalidation."""
        self._cuda_graphs.seal()

    @property
    def graph_replay_only(self) -> bool:
        return self._cuda_graphs.replay_only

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
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_qkv: Sequence[torch.Tensor] | None = None,
        cached_split_ffn: Sequence[CachedSplitFFN | None] | None = None,
    ) -> bool:
        if (
            readout is not None
            or not self.allow_cuda_graphs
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
        return (
            _cuda_grouped_mm_enabled()
            and cached_split_ffn is not None
            and character_slices is not None
            and len(character_slices) > 0
            and character_slices[0][1] == 0
            and character_slices[-1][2] == starts[-1]
            and all(stop > start for _, start, stop in character_slices)
            and all(left[2] == right[1] for left, right in pairwise(character_slices))
        )

    def packed_static(
        self,
        tokens: torch.Tensor,
        columns: tuple[torch.Tensor, ...],
        *,
        compute_dtype: torch.dtype,
        normalize: bool,
        layer_order: Sequence[int],
        cached_qkv: Sequence[torch.Tensor],
        cached_split_ffn: Sequence[CachedSplitFFN | None] | None,
    ) -> torch.Tensor:
        """Run the graph body directly on resident tensors, including expert routing."""
        from kernels._triton_cuda import triton_scene_attention_static

        offsets, scenes, starts, *routing = columns
        attention = triton_scene_attention_static(offsets, scenes, starts, len(scenes))
        grouped_meta = _GraphExperts(*routing) if routing else None
        x = tokens.float()
        for idx in layer_order:
            block = self.blocks[idx]
            assert isinstance(block, TransformerLayer)
            x = block.forward_packed(
                x, attention, compute_dtype=compute_dtype,
                cached_qkv=cached_qkv[idx],
                cached_split_ffn=None if cached_split_ffn is None else cached_split_ffn[idx],
                grouped_slice_meta=grouped_meta,
            )
        return policy_norm(self.final_norm, x) if normalize else x

    def packed_cuda_graph(
        self,
        tokens: torch.Tensor,
        starts: tuple[int, ...],
        *,
        prepared: PreparedGraph | None = None,
        compute_dtype: torch.dtype,
        normalize: bool = True,
        layer_order: Sequence[int] | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_qkv: Sequence[torch.Tensor] | None = None,
        cached_split_ffn: Sequence[CachedSplitFFN | None] | None = None,
    ) -> torch.Tensor | None:
        """Return None for eager execution when this miss cannot be captured."""
        assert cached_qkv is not None
        device = tokens.device
        bucket_len = int(tokens.shape[0])
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        has_experts = any(
            isinstance(self.blocks[i], TransformerLayer) and self.blocks[i].has_character_experts
            for i in order
        )

        prepacked = prepared is not None
        if prepared is None:
            char_index = None
            if has_experts:
                assert cached_split_ffn is not None
                char_index = next(split[2][0] for i in order if (split := cached_split_ffn[i]) is not None)
            prepared = prepare_graph(starts, bucket_len, character_slices, char_index)
        i32_np, offsets_cap, tile_cap = prepared.indices, prepared.offsets_cap, prepared.tile_cap

        device_index = 0 if device.index is None else int(device.index)
        key = cuda_graph_key(
            bucket_len=bucket_len,
            tile_cap=tile_cap,
            layer_order=order,
            normalize=normalize,
            device_index=device_index,
        )
        tokens_f32 = tokens.float()
        entry: _CudaGraphEntry | None = self._cuda_graphs.get(key)
        if entry is None:
            capture = self._cuda_graphs.admit(key)
            if not capture and not prepacked:
                return None
            with torch.inference_mode(False), torch.no_grad():
                static_tokens = tokens_f32.clone() if capture else tokens_f32
                static_i32 = torch.empty(i32_np.size, dtype=torch.int32, device=device)
                copy_from_host_(static_i32, i32_np)
                sizes = [offsets_cap, tile_cap, tile_cap]
                if has_experts:
                    sizes.extend((bucket_len, static_i32.numel() - sum(sizes) - bucket_len))
                columns = static_i32.split(sizes)

                def run_body() -> torch.Tensor:
                    return self.packed_static(
                        static_tokens, columns, compute_dtype=compute_dtype, normalize=normalize,
                        layer_order=order, cached_qkv=cached_qkv, cached_split_ffn=cached_split_ffn,
                    )

                if not capture:
                    # An uncaptured bucket after sealing can still reuse the Actor's
                    # tile and expert routing tables in a single eager invocation.
                    return run_body()

                side_stream = torch.cuda.Stream(device=device)
                side_stream.wait_stream(torch.cuda.current_stream(device=device))
                with torch.cuda.stream(side_stream):
                    for _ in range(2):
                        _ = run_body()
                torch.cuda.current_stream(device=device).wait_stream(side_stream)

                if self._cuda_graph_pool is None:
                    self._cuda_graph_pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                with cuda_graph_capture(), torch.cuda.graph(graph, pool=self._cuda_graph_pool, stream=side_stream):
                    static_output = run_body()

                entry = _CudaGraphEntry(
                    graph=graph,
                    static_tokens=static_tokens,
                    static_i32=static_i32,
                    static_output=static_output,
                )
                entry.graph.replay()
                # Publish only after capture and the first replay have succeeded.
                self._cuda_graphs.put(key, entry)
            return entry.static_output.clone()

        entry.static_tokens.copy_(tokens_f32)
        copy_from_host_(entry.static_i32, i32_np)
        entry.graph.replay()
        return entry.static_output.clone()

    def packed(
        self,
        tokens: torch.Tensor,
        attention: PackedAttention,
        *,
        compute_dtype: torch.dtype,
        normalize: bool = True,
        frozen_critic: bool = False,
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
        # Write the projection dtype directly from the FP32 reduction. The
        # online Actor continues to use the same path inside and outside capture.
        fused_norm = ((frozen_critic or torch.is_grad_enabled()) and compute_dtype == torch.bfloat16
                      and use_scene_kernels(tokens.device))
        if body and torch.is_grad_enabled() and compute_dtype == torch.bfloat16:
            first = self.blocks[body[0]]
            assert isinstance(first, TransformerLayer)
            if first.training_weights is not None:
                normalized = _projection_norm(first.self_norm, tokens, compute_dtype, fused=fused_norm)
                for pos, index in enumerate(body):
                    block = self.blocks[index]
                    assert isinstance(block, TransformerLayer)
                    tokens, delta = block.training_residual(
                        tokens, attention, normalized, character, character_slices, fused_norm=fused_norm,
                    )
                    if pos + 1 < len(body):
                        following = self.blocks[body[pos + 1]]
                        assert isinstance(following, TransformerLayer)
                        tokens, normalized = _residual_norm(tokens, delta, following.self_norm, fused=fused_norm)
                    else:
                        tokens = tokens + delta
                body = ()
        grouped_meta: _GroupedSlices | None = None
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
            char_index = None
            if cached_split_ffn is not None:
                char_index = next((entry[2][0] for entry in cached_split_ffn if entry is not None), None)
            grouped_meta = _prepare_grouped_slices(character_slices, tokens.device, char_index)
        for index in body:
            block = self.blocks[index]
            assert isinstance(block, TransformerLayer)
            tokens = block.forward_packed(
                tokens, attention, compute_dtype=compute_dtype,
                character=character, character_slices=character_slices,
                cached_qkv=None if cached_qkv is None else cached_qkv[index],
                cached_ffn_by_character=None if cached_ffn is None else cached_ffn[index],
                cached_split_ffn=None if cached_split_ffn is None else cached_split_ffn[index],
                grouped_slice_meta=grouped_meta, fused_norm=fused_norm,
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

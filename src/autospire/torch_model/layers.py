"""Shared attention and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import batched
from typing import Any, Self, cast

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from kernels.actor import cuda_triton_enabled, use_scene_kernels
from kernels.torch_device import to_device
from kernels.torch_scene_attention import PackedAttention, PackedSelfAttention

from .frozen_weights import FrozenLinear

type AffineTensors = tuple[torch.Tensor, torch.Tensor]
type CudaGraphKey = tuple[int, int, tuple[int, ...], bool]

_DEFAULT_MAX_CUDA_GRAPHS = 32
_TRITON_LINEAR_SWIGLU_MAX_ROWS = 16384


def module_list[M: nn.Module](modules: Iterable[M]) -> Sequence[M]:
    """Register homogeneous submodules without losing their element type to nn.ModuleList."""
    return cast(Sequence[M], nn.ModuleList(modules))


def _cuda_grouped_mm_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_GROUPED_MM", "1") != "0"


def _learner_grouped_mm_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_LEARNER_GROUPED_MM", "0") != "0"


def _can_use_grouped_mm(device: torch.device, dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and _cuda_device_capability(device) != (8, 9)
        and hasattr(F, "grouped_mm")
    )


def cuda_graph_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_GRAPH", "1") != "0" and cuda_triton_enabled()


def _max_cuda_graphs() -> int:
    raw = os.environ.get("AUTOSPIRE_CUDA_GRAPH_MAX_ENTRIES")
    return _DEFAULT_MAX_CUDA_GRAPHS if raw is None else max(1, int(raw))


def pack_static_grouped_slices(
    character_slices: Sequence[tuple[str, int, int]],
    char_index: Mapping[str, int],
    *,
    bucket_len: int,
    out: tuple[NDArray[np.int32], NDArray[np.int32]] | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Map rows to dense, ordered groups and groups to the fixed expert weight table."""
    if out is None:
        group_ids = np.empty(bucket_len, dtype=np.int32)
        expert_ids = np.zeros(len(char_index), dtype=np.int32)
    else:
        group_ids, expert_ids = out
        expert_ids.fill(0)
    # plan_scene_gather emits one contiguous slice per distinct character.
    for group, (name, start, stop) in enumerate(character_slices):
        group_ids[start:stop] = group
        expert_ids[group] = char_index[name]
    group_ids[character_slices[-1][2]:] = len(character_slices) - 1
    return group_ids, expert_ids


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

    def seal(self) -> None:
        self.replay_only = True

    def _limit(self) -> int:
        return _max_cuda_graphs() if self._max_entries is None else self._max_entries

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: CudaGraphKey) -> bool:
        return key in self._entries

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
class _GraphExperts:
    group_ids: torch.Tensor
    expert_ids: torch.Tensor


def _prepare_grouped_slices(
    character_slices: Sequence[tuple[str, int, int]], device: torch.device,
    char_index: Mapping[str, int], bucket_len: int,
) -> _GraphExperts:
    """Upload one routing table for the entire frozen eager stack, including padding."""
    packed = np.empty(bucket_len + len(char_index), dtype=np.int32)
    pack_static_grouped_slices(
        character_slices, char_index, bucket_len=bucket_len, out=(packed[:bucket_len], packed[bucket_len:]),
    )
    columns = to_device(packed, device, dtype=torch.int32)
    return _GraphExperts(columns[:bucket_len], columns[bucket_len:])


@dataclass(frozen=True, slots=True)
class PackedReadout:
    rows: torch.Tensor
    attention: PackedAttention


def select_rows(values: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Gather nonnegative packed row IDs, using index_add in CUDA backward even with repeats."""
    return values.index_select(0, rows) if values.is_cuda else values[rows]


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
    if inputs.is_cuda and layer.weight is not None and use_scene_kernels(inputs.device):
        from kernels._triton_learner import rms_norm

        return rms_norm(inputs, layer)
    weight = None if layer.weight is None else layer.weight.float()
    return F.rms_norm(inputs.float(), layer.normalized_shape, weight, layer.eps).to(inputs.dtype)


def _projection_norm(layer: nn.RMSNorm, tokens: torch.Tensor, dtype: torch.dtype, *, fused: bool = False) -> torch.Tensor:
    if fused and tokens.is_cuda and layer.weight is not None:
        from kernels._triton_learner import rms_norm

        return rms_norm(tokens, layer, out_dtype=dtype)
    weight = None if layer.weight is None else layer.weight.float()
    return F.rms_norm(tokens.float(), layer.normalized_shape, weight, layer.eps).to(dtype)


def _residual_norm(
    tokens: torch.Tensor, delta: torch.Tensor, layer: nn.RMSNorm, *, fused: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if fused and tokens.is_cuda and delta.dtype == torch.bfloat16 and layer.weight is not None:
        from kernels._triton_learner import residual_norm

        return residual_norm(tokens, delta, layer)
    tokens = tokens + delta
    return tokens, _projection_norm(layer, tokens, delta.dtype)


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
    if projected.dtype == torch.bfloat16 and use_scene_kernels(projected.device):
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
        self.qkv_proj = FrozenLinear(width, 3 * width, bias=False)
        self.out_proj = FrozenLinear(width, width, bias=False)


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


@dataclass(frozen=True, slots=True)
class FrozenFFN:
    """One contiguous [expert, output, input] table per projection, shared by eager and graph inference."""

    char_index: dict[str, int]
    inputs: AffineTensors
    outputs: AffineTensors

    def for_character(self, name: str) -> tuple[AffineTensors, AffineTensors]:
        i = self.char_index[name]
        wi, bi = self.inputs
        wo, bo = self.outputs
        return (wi[i], bi[i]), (wo[i], bo[i])

    def grouped(self, inputs: torch.Tensor, routing: _GraphExperts) -> torch.Tensor:
        from kernels._triton_cuda import triton_grouped_linear, triton_grouped_linear_swiglu

        wi, bi = self.inputs
        wo, bo = self.outputs
        groups, experts = routing.group_ids, routing.expert_ids
        hidden = triton_grouped_linear_swiglu(inputs, wi.mT, bi, groups, experts)
        return triton_grouped_linear(hidden, wo.mT, bo, groups, experts)


type _Tensors = tuple[torch.Tensor, ...]
type _BoundProjections = tuple[_Tensors, _Tensors]


class _ProjectionCopy(torch.autograd.Function):
    """Attach fresh autograd edges to the same BF16 storage at every layer use."""

    @staticmethod
    def forward(ctx: Any, copies: _Tensors, tiles: int, *masters: torch.Tensor) -> _Tensors:
        ctx.shared_width = masters[2].shape[1] if len(masters) == 8 else None
        ctx.projections = len(copies)
        # Separate edges keep autograd from summing tile gradients in BF16.
        return tuple(copy.detach() for _ in range(tiles) for copy in copies)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[None, None, *tuple[torch.Tensor, ...]]:
        # One FP32 accumulator and one expert unpack per layer use, across all tiles.
        count = ctx.projections
        values = tuple(torch.empty_like(grad, dtype=torch.float32) for grad in grads[-count:])
        torch._foreach_copy_(values, grads[-count:])
        for stop in range(len(grads) - count, 0, -count):
            torch._foreach_add_(values, grads[stop - count:stop])
        if ctx.shared_width is None:
            return None, None, *values
        # The FFN stores [shared gate, expert gate, shared up, expert up].
        # Invert that layout and send the combined bias cotangent to both branches.
        weight, bias, out, out_bias = values
        hidden = ctx.shared_width
        weights = weight.unflatten(0, (2, -1))
        biases = bias.unflatten(0, (2, -1))
        return (
            None, None, weights[:, :hidden].flatten(0, 1), biases[:, :hidden].flatten(), out[:, :hidden], out_bias,
            weights[:, hidden:].flatten(0, 1), biases[:, hidden:].flatten(), out[:, hidden:], out_bias,
        )


@dataclass(frozen=True, slots=True)
class _Projection:
    masters: _Tensors
    copies: _Tensors

    def bind(self, tiles: int = 1) -> _Tensors:
        return _ProjectionCopy.apply(self.copies, tiles, *self.masters) if torch.is_grad_enabled() else self.copies * tiles


@cache
def _cuda_device_capability(device: torch.device) -> tuple[int, int]:
    return torch.cuda.get_device_capability(device)


def _training_ffn(tokens: torch.Tensor, projection: _Tensors) -> torch.Tensor:
    wi, bi, wo, bo = projection
    # Only the measured L4 tiles benefit. Very large tiles lose locality.
    if (
        tokens.is_cuda and tokens.dtype == torch.bfloat16 and 0 < len(tokens) <= 35 * 1024
        and wi.shape == (1344, 256) and wo.shape == (256, 672) and tokens.is_contiguous()
        and wi.is_contiguous() and wo.is_contiguous() and bi.is_contiguous()
        and use_scene_kernels(tokens.device) and _cuda_device_capability(tokens.device) == (8, 9)
    ):
        from kernels._triton_cuda import training_ffn

        return training_ffn(tokens, wi, bi, wo, bo)
    return F.linear(_swiglu(F.linear(tokens, wi, bi)), wo, bo)


@dataclass(frozen=True, slots=True)
class LayerComputeWeights:
    versions: tuple[tuple[int, int], ...]
    dtype: torch.dtype
    frozen: bool
    attention: _Projection
    ffns: dict[str | None, _Projection]
    frozen_ffn: FrozenFFN | None = None

    def bind_tiles(self, tiles: int, character: str | None) -> tuple[_BoundProjections, ...]:
        ffn = self.ffns[character]
        return tuple(zip(
            batched(self.attention.bind(tiles), len(self.attention.copies), strict=True),
            batched(ffn.bind(tiles), len(ffn.copies), strict=True), strict=True,
        ))


def refresh_training_weights(model: nn.Module) -> None:
    """Publish detached, physically packed BF16 weights once per master version."""
    for layer in model.modules():
        if isinstance(layer, TransformerLayer):
            layer.publish_compute_weights(torch.bfloat16, frozen=False, check_versions=True)


def clear_training_weights(model: nn.Module, *, release: bool = False) -> None:
    for layer in model.modules():
        if isinstance(layer, TransformerLayer):
            layer.clear_compute_weights(release=release)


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
        self.compute_weights: LayerComputeWeights | None = None
        self._frozen_ffn: FrozenFFN | None = None
        self._expert_hidden = expert_hidden
        if expert_hidden is not None:
            self.character_experts = cast(Mapping[str, CharacterExpertFFN], nn.ModuleDict({
                name: CharacterExpertFFN(width, expert_hidden) for name in characters
            }))

    @property
    def has_character_experts(self) -> bool:
        return self._expert_hidden is not None

    @property
    def active_feed_forward_width(self) -> int:
        return int(self.feed_forward_out.weight.shape[1]) + (self._expert_hidden or 0)

    def _direct_parameters(self) -> tuple[torch.Tensor, ...]:
        params: list[torch.Tensor] = [
            self.self_norm.weight,
            self.self_attention.qkv_proj.weight,
            self.self_attention.out_proj.weight,
            self.feed_forward_norm.weight,
            self.feed_forward_in.weight,
            self.feed_forward_in.bias,
            self.feed_forward_out.weight,
            self.feed_forward_out.bias,
        ]
        if self.has_character_experts:
            for expert in self.character_experts.values():
                params.extend((
                    expert.feed_forward_in.weight,
                    expert.feed_forward_in.bias,
                    expert.feed_forward_out.weight,
                    expert.feed_forward_out.bias,
                ))
        return tuple(params)

    def projection_versions(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (id(param), -1 if param.is_inference() else param._version)
            for param in self._direct_parameters()
        )

    def fused_ffn_parameters(self, character: str) -> tuple[AffineTensors, AffineTensors]:
        expert = self.character_experts[character]
        return _fuse_ffn_parameters(
            (self.feed_forward_in.weight, self.feed_forward_in.bias),
            (self.feed_forward_out.weight, self.feed_forward_out.bias),
            expert,
        )

    def refresh_frozen_ffn(self, dtype: torch.dtype, out: FrozenFFN | None) -> FrozenFFN:
        with torch.inference_mode(False), torch.no_grad():
            if out is None:
                char_index = {name: i for i, name in enumerate(self.character_experts)}
                size = len(char_index)
                weight = self.feed_forward_in.weight
                width = weight.shape[1]
                hidden = self.active_feed_forward_width
                out = FrozenFFN(
                    char_index,
                    (weight.new_empty((size, 2 * hidden, width), dtype=dtype), weight.new_empty((size, 2 * hidden), dtype=dtype)),
                    (weight.new_empty((size, width, hidden), dtype=dtype), weight.new_empty((size, width), dtype=dtype)),
                )
            # Match the learner's gate/up order and add the output biases before
            # rounding to BF16. Captured graphs keep these addresses across updates.
            for name in self.character_experts:
                (wi, bi), (wo, bo) = self.fused_ffn_parameters(name)
                (dst_wi, dst_bi), (dst_wo, dst_bo) = out.for_character(name)
                dst_wi.copy_(wi)
                dst_bi.copy_(bi)
                dst_wo.copy_(wo)
                dst_bo.copy_(bo)
            return out

    def publish_compute_weights(
        self, dtype: torch.dtype, *, frozen: bool, check_versions: bool = False,
    ) -> None:
        qkv_proj = self.self_attention.qkv_proj
        out_proj = self.self_attention.out_proj
        if dtype == qkv_proj.weight.dtype:
            self.clear_compute_weights(release=False)
            return
        versions = self.projection_versions()
        device = qkv_proj.weight.device
        existing = self.compute_weights
        if (
            check_versions
            and existing is not None
            and existing.versions == versions
            and existing.dtype == dtype
            and existing.attention.copies[0].device == device
        ):
            if existing.frozen == frozen:
                return
            if frozen:
                qkv_proj._weight_buf.active = True
                out_proj._weight_buf.active = True
                if not self.has_character_experts:
                    self.feed_forward_in._weight_buf.active = True
                    self.feed_forward_in._bias_buf.active = self.feed_forward_in.bias is not None
                    self.feed_forward_out._weight_buf.active = True
                    self.feed_forward_out._bias_buf.active = self.feed_forward_out.bias is not None
                self.compute_weights = LayerComputeWeights(
                    versions, dtype, True, existing.attention, existing.ffns, existing.frozen_ffn,
                )
                return
        with torch.inference_mode(False), torch.no_grad():
            qkv_proj.publish_compute_weights(dtype)
            out_proj.publish_compute_weights(dtype)
            if not frozen:
                qkv_proj.clear_compute_weights(release=False)
                out_proj.clear_compute_weights(release=False)
            assert qkv_proj.frozen_weight is not None and out_proj.frozen_weight is not None
            attention = _Projection((qkv_proj.weight, out_proj.weight), (qkv_proj.frozen_weight, out_proj.frozen_weight))
            shared = (
                self.feed_forward_in.weight, self.feed_forward_in.bias,
                self.feed_forward_out.weight, self.feed_forward_out.bias,
            )
            ffns: dict[str | None, _Projection] = {}
            frozen_ffn: FrozenFFN | None = None
            if self.has_character_experts:
                prev = (
                    self._frozen_ffn
                    if (
                        self._frozen_ffn is not None
                        and self._frozen_ffn.inputs[0].device == device
                        and self._frozen_ffn.inputs[0].dtype == dtype
                    )
                    else None
                )
                frozen_ffn = self.refresh_frozen_ffn(dtype, prev)
                self._frozen_ffn = frozen_ffn
                for name, expert in self.character_experts.items():
                    inputs, outputs = frozen_ffn.for_character(name)
                    masters = (
                        *shared, expert.feed_forward_in.weight, expert.feed_forward_in.bias,
                        expert.feed_forward_out.weight, expert.feed_forward_out.bias,
                    )
                    ffns[name] = _Projection(masters, (*inputs, *outputs))
            else:
                self.feed_forward_in.publish_compute_weights(dtype)
                self.feed_forward_out.publish_compute_weights(dtype)
                if not frozen:
                    self.feed_forward_in.clear_compute_weights(release=False)
                    self.feed_forward_out.clear_compute_weights(release=False)
                assert self.feed_forward_in.frozen_weight is not None and self.feed_forward_in.frozen_bias is not None
                assert self.feed_forward_out.frozen_weight is not None and self.feed_forward_out.frozen_bias is not None
                ffns[None] = _Projection(
                    shared,
                    (
                        self.feed_forward_in.frozen_weight, self.feed_forward_in.frozen_bias,
                        self.feed_forward_out.frozen_weight, self.feed_forward_out.frozen_bias,
                    ),
                )
            self.compute_weights = LayerComputeWeights(versions, dtype, frozen, attention, ffns, frozen_ffn)

    def clear_compute_weights(self, *, release: bool = False) -> None:
        self.self_attention.qkv_proj.clear_compute_weights(release=release)
        self.self_attention.out_proj.clear_compute_weights(release=release)
        self.feed_forward_in.clear_compute_weights(release=release)
        self.feed_forward_out.clear_compute_weights(release=release)
        self.compute_weights = None
        if release:
            self._frozen_ffn = None

    def _attention(
        self, normalized: torch.Tensor, attention: PackedSelfAttention | PackedReadout, weight: torch.Tensor,
    ) -> torch.Tensor:
        length, width = normalized.shape
        heads = self.self_attention.num_heads
        if not isinstance(attention, PackedReadout):
            qkv = F.linear(normalized, weight).view(length, 3, heads, width // heads)
            return attention(qkv).reshape(length, width)
        q = F.linear(select_rows(normalized, attention.rows), weight[:width])
        k, v = F.linear(normalized, weight[width:]).chunk(2, dim=-1)
        return attention.attention(
            q.reshape(len(q), heads, -1),
            k.reshape(length, heads, -1),
            v.reshape(length, heads, -1),
        ).reshape(len(q), width)

    def training_residual(
        self, tokens: torch.Tensor, attention: PackedSelfAttention | PackedReadout, normalized: torch.Tensor,
        character: str | None, character_slices: Sequence[tuple[str, int, int]] | None, *, fused_norm: bool,
        bound: _BoundProjections | None = None, grouped_offs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights = self.compute_weights
        assert weights is not None
        qkv, output = weights.attention.bind() if bound is None else bound[0]
        delta = F.linear(self._attention(normalized, attention, qkv), output)
        if isinstance(attention, PackedReadout):
            tokens = select_rows(tokens, attention.rows)
        tokens, inputs = _residual_norm(tokens, delta, self.feed_forward_norm, fused=fused_norm)
        if bound is not None:
            return tokens, _training_ffn(inputs, bound[1])
        if not self.has_character_experts:
            return tokens, _training_ffn(inputs, weights.ffns[None].bind())
        if character_slices is not None and len(character_slices) > 1:
            if _learner_grouped_mm_enabled() and _can_use_grouped_mm(inputs.device, inputs.dtype):
                total = character_slices[-1][2]
                active_inputs = inputs[:total]
                bound_ffns = [weights.ffns[name].bind() for name, _, _ in character_slices]
                offs = (
                    grouped_offs
                    if grouped_offs is not None
                    else torch.tensor([stop for _, _, stop in character_slices], dtype=torch.int32, device=inputs.device)
                )
                wi_stack = torch.stack([b[0] for b in bound_ffns], dim=0).transpose(1, 2)
                bi_rows = torch.cat([
                    b[1].expand(stop - start, -1)
                    for (_, start, stop), b in zip(character_slices, bound_ffns, strict=True)
                ], dim=0)
                wo_stack = torch.stack([b[2] for b in bound_ffns], dim=0).transpose(1, 2)
                bo_rows = torch.cat([
                    b[3].expand(stop - start, -1)
                    for (_, start, stop), b in zip(character_slices, bound_ffns, strict=True)
                ], dim=0)
                projected = F.grouped_mm(active_inputs, wi_stack, offs=offs) + bi_rows
                hidden = _swiglu(projected)
                out = F.grouped_mm(hidden, wo_stack, offs=offs) + bo_rows
                return tokens, pad_tokens(out, len(tokens))
            # Preserve the per-character addmm bias rounding even in a mixed physical batch.
            parts = [_training_ffn(inputs[start:stop], weights.ffns[name].bind()) for name, start, stop in character_slices]
            return tokens, pad_tokens(torch.cat(parts), len(tokens))
        active = character if character is not None else (character_slices[0][0] if character_slices else None)
        if active is None:
            raise ValueError("Character expert layer requires an active character")
        return tokens, _training_ffn(inputs, weights.ffns[active].bind())

    def forward_packed(
        self,
        tokens: torch.Tensor,
        attention: PackedSelfAttention | PackedReadout,
        *,
        compute_dtype: torch.dtype,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_ffn: FrozenFFN | None = None,
        grouped_slice_meta: _GraphExperts | None = None,
        fused_norm: bool | None = None,
        bound: _BoundProjections | None = None,
        output_fp32: bool = False,
    ) -> torch.Tensor:
        if tokens.is_cuda and tokens.dtype != compute_dtype:
            tokens = tokens.to(compute_dtype)
        if fused_norm is None:
            fused_norm = compute_dtype == torch.bfloat16 and use_scene_kernels(tokens.device)
        normalized = _projection_norm(self.self_norm, tokens, compute_dtype, fused=fused_norm)
        if (
            self.compute_weights is not None
            and compute_dtype == torch.bfloat16
            and (torch.is_grad_enabled() or (not self.compute_weights.frozen and not self.self_attention.qkv_proj.frozen))
        ):
            tokens, delta = self.training_residual(
                tokens, attention, normalized, character, character_slices, fused_norm=fused_norm, bound=bound,
            )
        else:
            tokens, delta = self.projection_residual(
                tokens, attention, normalized, character=character, character_slices=character_slices,
                cached_ffn=cached_ffn, grouped_slice_meta=grouped_slice_meta, fused_norm=fused_norm,
            )
        return (tokens.float() if output_fp32 else tokens) + delta

    def projection_residual(
        self, tokens: torch.Tensor, attention: PackedSelfAttention | PackedReadout,
        normalized: torch.Tensor, *, cached_ffn: FrozenFFN | None,
        grouped_slice_meta: _GraphExperts | None, fused_norm: bool,
        character: str | None = None, character_slices: Sequence[tuple[str, int, int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        qkv_layer = self.self_attention.qkv_proj
        if qkv_layer.frozen and not torch.is_grad_enabled():
            assert qkv_layer.frozen_weight is not None
            qkv_w = qkv_layer.frozen_weight
        else:
            qkv_w = qkv_layer.weight
        if qkv_w.dtype != normalized.dtype:
            qkv_w = qkv_w.to(normalized.dtype)
        attended = self._attention(normalized, attention, qkv_w)
        if isinstance(attention, PackedReadout):
            tokens = select_rows(tokens, attention.rows)
        delta = policy_linear(self.self_attention.out_proj, attended)
        tokens, ffn_in_tokens = _residual_norm(tokens, delta, self.feed_forward_norm, fused=fused_norm)

        if not self.has_character_experts:
            if (
                not torch.is_grad_enabled()
                and ffn_in_tokens.is_cuda
                and ffn_in_tokens.dtype == torch.bfloat16
                and len(ffn_in_tokens) <= _TRITON_LINEAR_SWIGLU_MAX_ROWS
                and use_scene_kernels(ffn_in_tokens.device)
            ):
                layer_in = self.feed_forward_in
                if isinstance(layer_in, FrozenLinear) and layer_in.frozen:
                    w_in, b_in = layer_in.frozen_weight, layer_in.frozen_bias
                else:
                    w_in = layer_in.weight if layer_in.weight.dtype == torch.bfloat16 else layer_in.weight.to(torch.bfloat16)
                    b_in = None if layer_in.bias is None else (
                        layer_in.bias if layer_in.bias.dtype == torch.bfloat16 else layer_in.bias.to(torch.bfloat16)
                    )
                if (
                    w_in is not None
                    and b_in is not None
                    and ffn_in_tokens.is_contiguous()
                    and w_in.is_contiguous()
                    and b_in.is_contiguous()
                    and w_in.shape[1] % 32 == 0
                    and w_in.shape[0] % 2 == 0
                ):
                    from kernels._triton_cuda import triton_linear_swiglu

                    return tokens, policy_linear(self.feed_forward_out, triton_linear_swiglu(ffn_in_tokens, w_in, b_in))
            projected = policy_linear(self.feed_forward_in, ffn_in_tokens)
            return tokens, policy_linear(self.feed_forward_out, _swiglu(projected))

        if grouped_slice_meta is not None:
            assert cached_ffn is not None
            return tokens, cached_ffn.grouped(ffn_in_tokens, grouped_slice_meta)

        def character_ffn(name: str, inputs: torch.Tensor) -> torch.Tensor:
            ffn_in, ffn_out = cached_ffn.for_character(name) if cached_ffn is not None else self.fused_ffn_parameters(name)
            return _run_affine(ffn_out, _swiglu(_run_affine(ffn_in, inputs)))

        if character_slices is not None and len(character_slices) > 1:
            parts = [character_ffn(name, ffn_in_tokens[start:stop]) for name, start, stop in character_slices]
            return tokens, pad_tokens(torch.cat(parts), len(tokens))

        active_character = character if character is not None else (character_slices[0][0] if character_slices else None)
        if active_character is None:
            raise ValueError("Character expert layer requires an active character")
        return tokens, character_ffn(active_character, ffn_in_tokens)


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
        self.blocks = module_list(
            TransformerLayer(
                width, heads,
                shared_hidden if index in expert_set and shared_hidden is not None else hidden,
                expert_hidden=expert_hidden if index in expert_set else None,
                characters=characters if index in expert_set else (),
            )
            for index in range(layers)
        )
        self.final_norm = nn.RMSNorm(width, eps=1e-5)
        self._head_width = width // heads
        self._cuda_graphs = _CudaGraphCache()

    def seal_cuda_graphs(self) -> None:
        """One-way transition, including across weight refreshes and cache invalidation."""
        self._cuda_graphs.seal()

    @property
    def graph_replay_only(self) -> bool:
        return self._cuda_graphs.replay_only

    def clear_cuda_graphs(self) -> None:
        self._cuda_graphs.clear()

    def cuda_graph_stats(self) -> dict[str, int]:
        return self._cuda_graphs.stats()

    def _apply(self, fn: Any, recurse: bool = True) -> Self:
        result = super()._apply(fn, recurse=recurse)
        self.clear_cuda_graphs()
        return result

    def packed_tiles(
        self, tokens: torch.Tensor, tiles: Sequence[tuple[int, PackedSelfAttention | None, PackedReadout | None]], *,
        compute_dtype: torch.dtype, normalize: bool = True, layer_order: Sequence[int] | None = None,
        character: str | None = None,
    ) -> torch.Tensor:
        """Bind each layer use once for a microbatch of complete, single-character scene tiles."""
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        # Only the CPU reference keeps the thin readout projections in FP32.
        body = order if tiles[0][2] is None or tokens.is_cuda else order[:-1]
        bound = []
        if (
            len(tiles) > 1 and body and torch.is_grad_enabled() and compute_dtype == torch.bfloat16
            and self.blocks[body[0]].compute_weights is not None
        ):
            for index in body:
                block = self.blocks[index]
                weights = block.compute_weights
                assert weights is not None
                bound.append(weights.bind_tiles(len(tiles), character if block.has_character_experts else None))
        parts = tokens.split([size for size, _, _ in tiles]) if len(tiles) > 1 else (tokens,)
        outputs = [
            self.packed(
                part, attention, compute_dtype=compute_dtype, normalize=normalize, layer_order=order,
                readout=readout, character=character, bound=tuple(layer[i] for layer in bound) if bound else None,
            )
            for i, (part, (_, attention, readout)) in enumerate(zip(parts, tiles, strict=True))
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def packed(
        self,
        tokens: torch.Tensor,
        attention: PackedSelfAttention | None,
        *,
        compute_dtype: torch.dtype,
        normalize: bool = True,
        layer_order: Sequence[int] | None = None,
        readout: PackedReadout | None = None,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        grouped_slice_meta: _GraphExperts | None = None,
        bound: tuple[_BoundProjections, ...] | None = None,
    ) -> torch.Tensor:
        if not len(tokens):
            return tokens.float()
        # Only inter-layer skips use BF16. The last add remains FP32 for the
        # shared trunk output, matching the Actor's fused final normalization.
        tokens = tokens.to(compute_dtype) if tokens.is_cuda else tokens.float()
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        body = order if readout is None else order[:-1]

        def block_frozen_ffn(block: TransformerLayer) -> FrozenFFN | None:
            cw = block.compute_weights
            return cw.frozen_ffn if (cw is not None and cw.frozen) else None

        if body:
            assert attention is not None
            grad_enabled = torch.is_grad_enabled()
            first = self.blocks[body[0]]
            use_training = (
                compute_dtype == torch.bfloat16
                and first.compute_weights is not None
                and (grad_enabled or (not first.compute_weights.frozen and not first.self_attention.qkv_proj.frozen))
            )
            fused_norm = compute_dtype == torch.bfloat16 and use_scene_kernels(tokens.device)
            grouped_offs = (
                torch.tensor([stop for _, _, stop in character_slices], dtype=torch.int32, device=tokens.device)
                if (
                    use_training
                    and character_slices is not None and len(character_slices) > 1
                    and _learner_grouped_mm_enabled()
                    and _can_use_grouped_mm(tokens.device, tokens.dtype)
                )
                else None
            )
            grouped_meta = grouped_slice_meta
            if (
                not use_training
                and grouped_meta is None
                and character_slices and fused_norm
                and not grad_enabled and _cuda_grouped_mm_enabled()
            ):
                char_index = next(
                    (ffn.char_index for block in self.blocks if (ffn := block_frozen_ffn(block)) is not None),
                    None,
                )
                if char_index is not None:
                    grouped_meta = _prepare_grouped_slices(character_slices, tokens.device, char_index, len(tokens))
            normalized = _projection_norm(first.self_norm, tokens, compute_dtype, fused=fused_norm)
            for pos, index in enumerate(body):
                block = self.blocks[index]
                if use_training:
                    tokens, delta = block.training_residual(
                        tokens, attention, normalized, character, character_slices, fused_norm=fused_norm,
                        bound=None if bound is None else bound[pos], grouped_offs=grouped_offs,
                    )
                else:
                    tokens, delta = block.projection_residual(
                        tokens, attention, normalized,
                        character=character, character_slices=character_slices,
                        cached_ffn=block_frozen_ffn(block),
                        grouped_slice_meta=grouped_meta, fused_norm=fused_norm,
                    )
                if pos + 1 < len(body):
                    following = self.blocks[body[pos + 1]]
                    tokens, normalized = _residual_norm(tokens, delta, following.self_norm, fused=fused_norm)
                else:
                    tokens = (tokens.float() if readout is None else tokens) + delta
        if readout is not None:
            index = order[-1]
            block = self.blocks[index]
            tokens = block.forward_packed(
                tokens, readout, compute_dtype=compute_dtype if tokens.is_cuda else torch.float32,
                character=character, character_slices=character_slices,
                cached_ffn=block_frozen_ffn(block),
                bound=bound[-1] if bound and tokens.is_cuda else None, output_fp32=True,
            )
        tokens = tokens.float()
        return policy_norm(self.final_norm, tokens) if normalize else tokens

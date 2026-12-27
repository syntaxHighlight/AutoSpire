"""Shared attention and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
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

type CudaGraphKey = tuple[int, int, tuple[int, ...], bool]

_DEFAULT_MAX_CUDA_GRAPHS = 32


def module_list[M: nn.Module](modules: Iterable[M]) -> Sequence[M]:
    """Register homogeneous submodules without losing their element type to nn.ModuleList."""
    return cast(Sequence[M], nn.ModuleList(modules))


def _cuda_grouped_mm_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_GROUPED_MM", "1") != "0"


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
        expert_ids = np.zeros(max(len(char_index), len(character_slices)), dtype=np.int32)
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
    expert_slots = max(len(char_index), len(character_slices))
    packed = np.empty(bucket_len + expert_slots, dtype=np.int32)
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
        return F.linear(inputs, layer.frozen_weight)
    weight = layer.weight.to(inputs.dtype)
    bias = None if layer.bias is None else layer.bias.to(inputs.dtype)
    return F.linear(inputs, weight, bias)


def policy_norm(layer: nn.RMSNorm, inputs: torch.Tensor) -> torch.Tensor:
    if inputs.is_cuda and layer.weight is not None and use_scene_kernels(inputs.device):
        from kernels._triton_learner import rms_norm

        return rms_norm(inputs, layer)
    weight = None if layer.weight is None else layer.weight.float()
    return F.rms_norm(inputs.float(), layer.normalized_shape, weight, layer.eps).to(inputs.dtype)


def apply_qk_norm(
    qkv: torch.Tensor, q_norm: nn.RMSNorm, k_norm: nn.RMSNorm, *, inplace: bool | None = None,
) -> torch.Tensor:
    if qkv.is_cuda and use_scene_kernels(qkv.device):
        from kernels._triton_learner import qk_rms_norm

        in_place = (not torch.is_grad_enabled()) if inplace is None else inplace
        return qk_rms_norm(qkv, q_norm, k_norm, inplace=in_place)
    q, k, v = qkv.unbind(1)
    return torch.stack((policy_norm(q_norm, q), policy_norm(k_norm, k), v), dim=1)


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


def _residual_norm_add2(
    tokens: torch.Tensor,
    delta1: torch.Tensor,
    delta2: torch.Tensor,
    layer: nn.RMSNorm,
    *,
    fused: bool = False,
    branch2_inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        fused
        and tokens.is_cuda
        and delta1.dtype == torch.bfloat16
        and delta2.dtype == torch.bfloat16
        and layer.weight is not None
    ):
        from kernels._triton_learner import residual_norm_add2

        return residual_norm_add2(tokens, delta1, delta2, layer, branch2_inv=branch2_inv)
    if branch2_inv is not None:
        if delta2.shape[0] == 0:
            delta2 = torch.zeros_like(delta1)
        else:
            valid = branch2_inv >= 0
            safe_idx = branch2_inv.clamp_min(0).to(torch.int64)
            delta2 = torch.where(valid[:, None], delta2.index_select(0, safe_idx), 0.0)
    tokens = tokens + (delta1 + delta2)
    return tokens, _projection_norm(layer, tokens, delta1.dtype)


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
    """One QKV projection with three independent square Muon matrices and per-head QK-Norm."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"Attention width {width} must be divisible by heads {heads}")
        self.num_heads = heads
        self.head_width = width // heads
        self.qkv_proj = FrozenLinear(width, 3 * width, bias=False)
        self.out_proj = FrozenLinear(width, width, bias=False)
        self.q_norm = nn.RMSNorm(self.head_width, eps=1e-5)
        self.k_norm = nn.RMSNorm(self.head_width, eps=1e-5)


class CharacterExpertFFN(nn.Module):
    """Per-character parallel bias-free SwiGLU branch with zero-initialized output projection."""

    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.feed_forward_in = nn.Linear(width, 2 * hidden, bias=False)
        self.feed_forward_out = nn.Linear(hidden, width, bias=False)
        with torch.no_grad():
            self.feed_forward_out.weight.zero_()


def _fuse_ffn_parameters(
    shared_in_w: torch.Tensor,
    shared_out_w: torch.Tensor,
    expert: CharacterExpertFFN,
) -> tuple[torch.Tensor, torch.Tensor]:
    shared_gate_w, shared_up_w = shared_in_w.chunk(2, dim=0)
    expert_gate_w, expert_up_w = expert.feed_forward_in.weight.chunk(2, dim=0)
    fused_in = torch.cat((shared_gate_w, expert_gate_w, shared_up_w, expert_up_w), dim=0)
    fused_out = torch.cat((shared_out_w, expert.feed_forward_out.weight), dim=1)
    return fused_in, fused_out


def _run_linear(weight: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
    w = weight if weight.dtype == inputs.dtype else weight.to(inputs.dtype)
    return F.linear(inputs, w)


@dataclass(frozen=True, slots=True)
class FrozenFFN:
    """One contiguous [expert, output, input] table per projection, shared by eager and graph inference."""

    char_index: dict[str, int]
    inputs: torch.Tensor
    outputs: torch.Tensor

    def for_character(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        i = self.char_index[name]
        return self.inputs[i], self.outputs[i]

    def grouped(self, inputs: torch.Tensor, routing: _GraphExperts) -> torch.Tensor:
        from kernels._triton_cuda import triton_grouped_linear, triton_grouped_linear_swiglu

        groups, experts = routing.group_ids, routing.expert_ids
        hidden = triton_grouped_linear_swiglu(inputs, self.inputs.mT, groups, experts)
        return triton_grouped_linear(hidden, self.outputs.mT, groups, experts)


@dataclass(frozen=True, slots=True)
class FrozenSceneFFN:
    """One contiguous [scene, output, input] table per projection for the additive scene-expert branch."""

    scene_index: dict[str, int]
    inputs: torch.Tensor
    outputs: torch.Tensor

    def for_scene(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        i = self.scene_index[name]
        return self.inputs[i], self.outputs[i]

    def grouped(self, inputs: torch.Tensor, routing: _GraphExperts) -> torch.Tensor:
        from kernels._triton_cuda import triton_grouped_linear, triton_grouped_linear_swiglu

        groups, experts = routing.group_ids, routing.expert_ids
        hidden = triton_grouped_linear_swiglu(inputs, self.inputs.mT, groups, experts)
        return triton_grouped_linear(hidden, self.outputs.mT, groups, experts)


type _Tensors = tuple[torch.Tensor, ...]


class _ProjectionCopy(torch.autograd.Function):
    """Attach fresh autograd edges to the same BF16 storage at every layer use."""

    @staticmethod
    def forward(ctx: Any, copies: _Tensors, *masters: torch.Tensor) -> _Tensors:
        ctx.shared_width = masters[1].shape[1] if len(masters) == 4 else None
        return tuple(copy.detach() for copy in copies)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[None, *tuple[torch.Tensor, ...]]:
        values = tuple(grad.float() for grad in grads)
        if ctx.shared_width is None:
            return None, *values
        # The FFN stores [shared gate, expert gate, shared up, expert up].
        weight, out = values
        hidden = ctx.shared_width
        weights = weight.unflatten(0, (2, -1))
        return (
            None,
            weights[:, :hidden].flatten(0, 1), out[:, :hidden],
            weights[:, hidden:].flatten(0, 1), out[:, hidden:],
        )


@dataclass(frozen=True, slots=True)
class _Projection:
    masters: _Tensors
    copies: _Tensors

    def bind(self) -> _Tensors:
        return _ProjectionCopy.apply(self.copies, *self.masters) if torch.is_grad_enabled() else self.copies


def _training_ffn(tokens: torch.Tensor, projection: _Tensors) -> torch.Tensor:
    wi, wo = projection
    return F.linear(_swiglu(F.linear(tokens, wi)), wo)


def _swiglu_into(pre: torch.Tensor, y: torch.Tensor, dx: torch.Tensor | None) -> None:
    from kernels._triton_cuda import _launch_swiglu

    _launch_swiglu(pre, y, dx)


def _can_use_l2_hot_ffn(inputs: torch.Tensor) -> bool:
    return inputs.is_cuda and inputs.dtype == torch.bfloat16 and use_scene_kernels(inputs.device)


def _l2_hot_zerocat_ffn_nograd(
    x: torch.Tensor,
    starts: tuple[int, ...],
    flat_weights: Sequence[torch.Tensor],
) -> torch.Tensor:
    total_rows, width = x.shape
    num_experts = len(flat_weights) // 2
    active_end = starts[-1] if starts else 0
    out = torch.empty((total_rows, width), dtype=x.dtype, device=x.device)
    if total_rows > active_end:
        out[active_end:].zero_()
    for i in range(num_experts):
        s, e = starts[i], starts[i + 1]
        if e == s:
            continue
        wi = flat_weights[2 * i]
        wo = flat_weights[2 * i + 1]
        pre_i = torch.mm(x[s:e], wi.T)
        act_i = pre_i.new_empty((e - s, wo.shape[1]))
        _swiglu_into(pre_i, act_i, None)
        torch.mm(act_i, wo.T, out=out[s:e])
    return out


class _L2HotZeroCatFFN(torch.autograd.Function):
    """Per-expert contiguous GEMM + SwiGLU + GEMM keeping pre/act L2-hot without torch.cat."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        starts: tuple[int, ...],
        *flat_weights: torch.Tensor,
    ) -> torch.Tensor:
        total_rows, width = x.shape
        num_experts = len(flat_weights) // 2
        active_end = starts[-1] if starts else 0
        out = torch.empty((total_rows, width), dtype=x.dtype, device=x.device)
        if total_rows > active_end:
            out[active_end:].zero_()
        pres: list[torch.Tensor] = []
        acts: list[torch.Tensor] = []
        for i in range(num_experts):
            s, e = starts[i], starts[i + 1]
            wi = flat_weights[2 * i]
            wo = flat_weights[2 * i + 1]
            if e == s:
                pres.append(x.new_empty((0, wi.shape[0])))
                acts.append(x.new_empty((0, wo.shape[1])))
                continue
            pre_i = torch.mm(x[s:e], wi.T)
            act_i = pre_i.new_empty((e - s, wo.shape[1]))
            _swiglu_into(pre_i, act_i, None)
            torch.mm(act_i, wo.T, out=out[s:e])
            pres.append(pre_i)
            acts.append(act_i)
        ctx.starts = starts
        ctx.num_experts = num_experts
        ctx.save_for_backward(x, *flat_weights, *pres, *acts)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, ...]:
        (dy_raw,) = grad_outputs
        dy = dy_raw.contiguous()
        starts: tuple[int, ...] = ctx.starts
        num_experts: int = ctx.num_experts
        saved = ctx.saved_tensors
        x = saved[0]
        flat_weights = saved[1 : 1 + 2 * num_experts]
        pres = saved[1 + 2 * num_experts : 1 + 3 * num_experts]
        acts = saved[1 + 3 * num_experts :]

        total_rows = x.shape[0]
        active_end = starts[-1] if starts else 0
        needs_grad = ctx.needs_input_grad
        needs_dx = needs_grad[0]
        dx = torch.empty_like(x) if needs_dx else None
        if dx is not None and total_rows > active_end:
            dx[active_end:].zero_()
        w_grads: list[torch.Tensor | None] = [None] * (2 * num_experts)

        for i in range(num_experts):
            s, e = starts[i], starts[i + 1]
            wi = flat_weights[2 * i]
            wo = flat_weights[2 * i + 1]
            needs_wi = needs_grad[2 + 2 * i]
            needs_wo = needs_grad[2 + 2 * i + 1]
            if e == s:
                if needs_wi:
                    w_grads[2 * i] = torch.zeros_like(wi)
                if needs_wo:
                    w_grads[2 * i + 1] = torch.zeros_like(wo)
                continue
            dy_i = dy[s:e]
            pre_i = pres[i]
            act_i = acts[i]
            if needs_dx or needs_wi:
                d_act = torch.mm(dy_i, wo)
                if needs_wo:
                    w_grads[2 * i + 1] = torch.mm(dy_i.T, act_i)
                d_pre = torch.empty_like(pre_i)
                _swiglu_into(pre_i, d_act, d_pre)
                if dx is not None:
                    torch.mm(d_pre, wi, out=dx[s:e])
                if needs_wi:
                    w_grads[2 * i] = torch.mm(d_pre.T, x[s:e])
            elif needs_wo:
                w_grads[2 * i + 1] = torch.mm(dy_i.T, act_i)
        return (dx, None, *w_grads)


def _l2_hot_zerocat_ffn(
    x: torch.Tensor,
    starts: tuple[int, ...],
    weights: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    active_end: int | None = None,
) -> torch.Tensor:
    if len(starts) == len(weights):
        if active_end is None:
            raise ValueError("active_end is required when len(starts) == len(weights)")
        bounds = (*starts, active_end)
    elif len(starts) == len(weights) + 1:
        if active_end is not None and active_end != starts[-1]:
            raise ValueError(f"active_end {active_end} != starts[-1] {starts[-1]}")
        bounds = starts
    else:
        raise ValueError(
            f"Expected starts of length {len(weights)} or {len(weights) + 1}, got {len(starts)}",
        )
    if bounds and (bounds[0] != 0 or bounds[-1] > x.shape[0]):
        raise ValueError(f"Invalid starts {bounds} for input rows {x.shape[0]}")
    x_c = x.contiguous()
    flat_weights: list[torch.Tensor] = []
    grad_enabled = torch.is_grad_enabled()
    needs_grad = grad_enabled and x_c.requires_grad
    for wi, wo in weights:
        wi_c = wi if wi.dtype == x_c.dtype else wi.to(x_c.dtype)
        wo_c = wo if wo.dtype == x_c.dtype else wo.to(x_c.dtype)
        flat_weights.append(wi_c)
        flat_weights.append(wo_c)
        if grad_enabled and (wi_c.requires_grad or wo_c.requires_grad):
            needs_grad = True
    if needs_grad:
        return cast(torch.Tensor, _L2HotZeroCatFFN.apply(x_c, bounds, *flat_weights))
    return _l2_hot_zerocat_ffn_nograd(x_c, bounds, flat_weights)


def _contiguous_unique_runs(
    slices: Sequence[tuple[str, int, int]],
    total_rows: int,
) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
    if not slices:
        return None
    names: list[str] = []
    starts: list[int] = [0]
    seen: set[str] = set()
    prev = 0
    for name, start, stop in slices:
        if start != prev or stop < start or stop > total_rows or name in seen:
            return None
        seen.add(name)
        names.append(name)
        starts.append(stop)
        prev = stop
    return tuple(names), tuple(starts)


@dataclass(frozen=True, slots=True)
class _ScenePermPlan:
    """Precomputed scene-grouping permutation shared across all layers of a packed stack pass."""

    names: tuple[str, ...]
    starts: tuple[int, ...]
    active_rows: int
    total_rows: int
    perm: torch.Tensor | None
    inv: torch.Tensor | None
    inv_active: torch.Tensor | None


def _build_scene_perm_plan(
    scene_slices: Sequence[tuple[str, int, int]],
    total_rows: int,
    device: torch.device,
    *,
    allow_permute: bool = True,
) -> _ScenePermPlan | None:
    if not scene_slices:
        return None
    prev = 0
    by_name: dict[str, list[tuple[int, int]]] = {}
    for name, start, stop in scene_slices:
        if start != prev or stop < start or stop > total_rows:
            return None
        by_name.setdefault(name, []).append((start, stop))
        prev = stop
    active_rows = prev

    names = tuple(by_name.keys())
    starts_list: list[int] = [0]
    is_identity = True
    check_pos = 0
    for name in names:
        total_for_scene = 0
        for s, e in by_name[name]:
            if s != check_pos:
                is_identity = False
            check_pos = e
            total_for_scene += e - s
        starts_list.append(starts_list[-1] + total_for_scene)
    starts = tuple(starts_list)

    if is_identity:
        return _ScenePermPlan(names, starts, active_rows, total_rows, None, None, None)
    if not allow_permute:
        return None

    with torch.no_grad():
        perm = torch.empty(active_rows, dtype=torch.int64, device=device)
        dst = 0
        for name in names:
            for s, e in by_name[name]:
                length = e - s
                if length:
                    torch.arange(s, e, dtype=torch.int64, device=device, out=perm[dst : dst + length])
                    dst += length
        inv = torch.empty(total_rows, dtype=torch.int32, device=device)
        if active_rows < total_rows:
            inv[active_rows:].fill_(-1)
        if active_rows:
            inv[:active_rows].scatter_(
                0, perm, torch.arange(active_rows, dtype=torch.int32, device=device),
            )
        inv_active = inv[:active_rows].to(torch.int64)
    return _ScenePermPlan(names, starts, active_rows, total_rows, perm, inv, inv_active)


def _unpermute_scene_delta(scene_delta: torch.Tensor, plan: _ScenePermPlan) -> torch.Tensor:
    assert plan.inv_active is not None
    unpermuted = scene_delta.index_select(0, plan.inv_active)
    return pad_tokens(unpermuted, plan.total_rows) if plan.active_rows < plan.total_rows else unpermuted


def _apply_scene_moe(
    inputs: torch.Tensor,
    scene: str | None,
    scene_slices: Sequence[tuple[str, int, int]] | None,
    get_weights: Callable[[str], tuple[torch.Tensor, torch.Tensor]],
    *,
    scene_perm_plan: _ScenePermPlan | None = None,
    keep_scene_permuted: bool = False,
) -> torch.Tensor:
    if scene_slices is not None and len(scene_slices) > 1:
        if _can_use_l2_hot_ffn(inputs):
            plan = (
                scene_perm_plan
                if (scene_perm_plan is not None and scene_perm_plan.total_rows == len(inputs))
                else _build_scene_perm_plan(scene_slices, len(inputs), inputs.device, allow_permute=False)
            )
            if plan is not None:
                weights = [get_weights(name) for name in plan.names]
                if plan.perm is None:
                    return _l2_hot_zerocat_ffn(inputs, plan.starts, weights)
                xp = inputs.index_select(0, plan.perm)
                scene_delta = _l2_hot_zerocat_ffn(xp, plan.starts, weights)
                return scene_delta if keep_scene_permuted else _unpermute_scene_delta(scene_delta, plan)
        bound_by_scene: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, _, _ in scene_slices:
            if name not in bound_by_scene:
                bound_by_scene[name] = get_weights(name)
        return _mixed_character_ffn(
            inputs,
            scene_slices,
            lambda name, chunk: _run_linear(
                bound_by_scene[name][1], _swiglu(_run_linear(bound_by_scene[name][0], chunk)),
            ),
        )
    active_scene = scene if scene is not None else (scene_slices[0][0] if scene_slices else None)
    if active_scene is None:
        raise ValueError("Scene expert layer requires an active scene")
    wi, wo = get_weights(active_scene)
    return _run_linear(wo, _swiglu(_run_linear(wi, inputs)))


def _mixed_character_ffn(
    inputs: torch.Tensor, slices: Sequence[tuple[str, int, int]],
    apply: Callable[[str, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    # The packed runs cover a contiguous prefix. Split the padding too so
    # autograd assembles one input gradient across all active experts.
    sizes = [stop - start for _, start, stop in slices]
    padding = len(inputs) - slices[-1][2]
    if padding:
        sizes.append(padding)
    chunks = inputs.split(sizes)
    by_name: dict[str, list[int]] = {}
    for i, (name, _, _) in enumerate(slices):
        by_name.setdefault(name, []).append(i)
    outputs: list[torch.Tensor | None] = [None] * len(slices)
    for name, idxs in by_name.items():
        if len(idxs) == 1:
            idx = idxs[0]
            outputs[idx] = apply(name, chunks[idx])
        else:
            merged = torch.cat([chunks[i] for i in idxs], dim=0)
            merged_out = apply(name, merged)
            part_sizes = [sizes[i] for i in idxs]
            for idx, part in zip(idxs, merged_out.split(part_sizes), strict=True):
                outputs[idx] = part
    final = [cast(torch.Tensor, out) for out in outputs]
    if padding:
        final.append(torch.zeros_like(chunks[-1]))
    return torch.cat(final)


@dataclass(frozen=True, slots=True)
class LayerComputeWeights:
    versions: tuple[tuple[int, int], ...]
    dtype: torch.dtype
    frozen: bool
    attention: _Projection
    ffns: dict[str | None, _Projection]
    frozen_ffn: FrozenFFN | None = None
    scene_ffns: dict[str, _Projection] | None = None
    frozen_scene_ffn: FrozenSceneFFN | None = None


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
        scene_expert_hidden: int | None = None, scenes: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width, eps=1e-5)
        self.self_attention = PackedMultiHeadAttention(width, heads)
        self.feed_forward_norm = nn.RMSNorm(width, eps=1e-5)
        self.feed_forward_in = FrozenLinear(width, 2 * hidden, bias=False)
        self.feed_forward_out = FrozenLinear(hidden, width, bias=False)
        self.compute_weights: LayerComputeWeights | None = None
        self._frozen_ffn: FrozenFFN | None = None
        self._frozen_scene_ffn: FrozenSceneFFN | None = None
        self._expert_hidden = expert_hidden
        self._scene_expert_hidden = scene_expert_hidden
        if expert_hidden is not None:
            self.character_experts = cast(Mapping[str, CharacterExpertFFN], nn.ModuleDict({
                name: CharacterExpertFFN(width, expert_hidden) for name in characters
            }))
        if scene_expert_hidden is not None:
            self.scene_experts = cast(Mapping[str, CharacterExpertFFN], nn.ModuleDict({
                name: CharacterExpertFFN(width, scene_expert_hidden) for name in scenes
            }))

    @property
    def has_character_experts(self) -> bool:
        return self._expert_hidden is not None

    @property
    def has_scene_experts(self) -> bool:
        return self._scene_expert_hidden is not None

    @property
    def active_feed_forward_width(self) -> int:
        return int(self.feed_forward_out.weight.shape[1]) + (self._expert_hidden or 0) + (self._scene_expert_hidden or 0)

    def _direct_parameters(self) -> tuple[torch.Tensor, ...]:
        params: list[torch.Tensor] = [
            self.self_norm.weight,
            self.self_attention.qkv_proj.weight,
            self.self_attention.out_proj.weight,
            self.self_attention.q_norm.weight,
            self.self_attention.k_norm.weight,
            self.feed_forward_norm.weight,
            self.feed_forward_in.weight,
            self.feed_forward_out.weight,
        ]
        if self.has_character_experts:
            for expert in self.character_experts.values():
                params.extend((
                    expert.feed_forward_in.weight,
                    expert.feed_forward_out.weight,
                ))
        if self.has_scene_experts:
            for expert in self.scene_experts.values():
                params.extend((
                    expert.feed_forward_in.weight,
                    expert.feed_forward_out.weight,
                ))
        return tuple(params)

    def projection_versions(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (id(param), -1 if param.is_inference() else param._version)
            for param in self._direct_parameters()
        )

    def fused_ffn_parameters(self, character: str) -> tuple[torch.Tensor, torch.Tensor]:
        expert = self.character_experts[character]
        return _fuse_ffn_parameters(
            self.feed_forward_in.weight,
            self.feed_forward_out.weight,
            expert,
        )

    def refresh_frozen_ffn(self, dtype: torch.dtype, out: FrozenFFN | None) -> FrozenFFN:
        with torch.inference_mode(False), torch.no_grad():
            if out is None:
                char_index = {name: i for i, name in enumerate(self.character_experts)}
                size = len(char_index)
                weight = self.feed_forward_in.weight
                width = weight.shape[1]
                hidden = int(self.feed_forward_out.weight.shape[1]) + (self._expert_hidden or 0)
                out = FrozenFFN(
                    char_index,
                    weight.new_empty((size, 2 * hidden, width), dtype=dtype),
                    weight.new_empty((size, width, hidden), dtype=dtype),
                )
            # Match the learner's gate/up order. Captured graphs keep these addresses across updates.
            for name in self.character_experts:
                wi, wo = self.fused_ffn_parameters(name)
                dst_wi, dst_wo = out.for_character(name)
                dst_wi.copy_(wi)
                dst_wo.copy_(wo)
            return out

    def refresh_frozen_scene_ffn(self, dtype: torch.dtype, out: FrozenSceneFFN | None) -> FrozenSceneFFN:
        with torch.inference_mode(False), torch.no_grad():
            assert self._scene_expert_hidden is not None
            if out is None:
                scene_index = {name: i for i, name in enumerate(self.scene_experts)}
                size = len(scene_index)
                weight = self.feed_forward_in.weight
                width = weight.shape[1]
                hidden = self._scene_expert_hidden
                out = FrozenSceneFFN(
                    scene_index,
                    weight.new_empty((size, 2 * hidden, width), dtype=dtype),
                    weight.new_empty((size, width, hidden), dtype=dtype),
                )
            for name, expert in self.scene_experts.items():
                dst_wi, dst_wo = out.for_scene(name)
                dst_wi.copy_(expert.feed_forward_in.weight)
                dst_wo.copy_(expert.feed_forward_out.weight)
            return out

    def _managed_projections(self) -> tuple[FrozenLinear, ...]:
        if self.has_character_experts:
            return (self.self_attention.qkv_proj, self.self_attention.out_proj)
        return (
            self.self_attention.qkv_proj,
            self.self_attention.out_proj,
            self.feed_forward_in,
            self.feed_forward_out,
        )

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
            if existing.frozen != frozen:
                for layer in self._managed_projections():
                    layer.set_compute_active(frozen)
                self.compute_weights = LayerComputeWeights(
                    versions, dtype, frozen, existing.attention, existing.ffns, existing.frozen_ffn,
                    existing.scene_ffns, existing.frozen_scene_ffn,
                )
            return
        with torch.inference_mode(False), torch.no_grad():
            qkv_proj.publish_compute_weights(dtype, active=frozen)
            out_proj.publish_compute_weights(dtype, active=frozen)
            assert qkv_proj.frozen_weight is not None and out_proj.frozen_weight is not None
            attention = _Projection(
                (qkv_proj.weight, out_proj.weight),
                (qkv_proj.frozen_weight, out_proj.frozen_weight),
            )
            shared = (self.feed_forward_in.weight, self.feed_forward_out.weight)
            ffns: dict[str | None, _Projection] = {}
            frozen_ffn: FrozenFFN | None = None
            if self.has_character_experts:
                prev = (
                    self._frozen_ffn
                    if (
                        self._frozen_ffn is not None
                        and self._frozen_ffn.inputs.device == device
                        and self._frozen_ffn.inputs.dtype == dtype
                    )
                    else None
                )
                frozen_ffn = self.refresh_frozen_ffn(dtype, prev)
                self._frozen_ffn = frozen_ffn
                for name, expert in self.character_experts.items():
                    wi, wo = frozen_ffn.for_character(name)
                    masters = (*shared, expert.feed_forward_in.weight, expert.feed_forward_out.weight)
                    ffns[name] = _Projection(masters, (wi, wo))
            else:
                self.feed_forward_in.publish_compute_weights(dtype, active=frozen)
                self.feed_forward_out.publish_compute_weights(dtype, active=frozen)
                assert self.feed_forward_in.frozen_weight is not None
                assert self.feed_forward_out.frozen_weight is not None
                ffns[None] = _Projection(
                    shared,
                    (self.feed_forward_in.frozen_weight, self.feed_forward_out.frozen_weight),
                )
            scene_ffns: dict[str, _Projection] | None = None
            frozen_scene_ffn: FrozenSceneFFN | None = None
            if self.has_scene_experts:
                prev_scene = (
                    self._frozen_scene_ffn
                    if (
                        self._frozen_scene_ffn is not None
                        and self._frozen_scene_ffn.inputs.device == device
                        and self._frozen_scene_ffn.inputs.dtype == dtype
                    )
                    else None
                )
                frozen_scene_ffn = self.refresh_frozen_scene_ffn(dtype, prev_scene)
                self._frozen_scene_ffn = frozen_scene_ffn
                scene_ffns = {}
                for name, expert in self.scene_experts.items():
                    wi, wo = frozen_scene_ffn.for_scene(name)
                    scene_ffns[name] = _Projection(
                        (expert.feed_forward_in.weight, expert.feed_forward_out.weight),
                        (wi, wo),
                    )
            self.compute_weights = LayerComputeWeights(
                versions, dtype, frozen, attention, ffns, frozen_ffn, scene_ffns, frozen_scene_ffn,
            )

    def clear_compute_weights(self, *, release: bool = False) -> None:
        self.self_attention.qkv_proj.clear_compute_weights(release=release)
        self.self_attention.out_proj.clear_compute_weights(release=release)
        self.feed_forward_in.clear_compute_weights(release=release)
        self.feed_forward_out.clear_compute_weights(release=release)
        self.compute_weights = None
        if release:
            self._frozen_ffn = None
            self._frozen_scene_ffn = None

    def _attention(
        self, normalized: torch.Tensor, attention: PackedSelfAttention | PackedReadout, weight: torch.Tensor,
    ) -> torch.Tensor:
        length, width = normalized.shape
        heads = self.self_attention.num_heads
        if not isinstance(attention, PackedReadout):
            qkv = F.linear(normalized, weight).view(length, 3, heads, width // heads)
            return attention(
                qkv, self.self_attention.q_norm, self.self_attention.k_norm,
                inplace=not torch.is_grad_enabled(),
            ).reshape(length, width)
        q = F.linear(select_rows(normalized, attention.rows), weight[:width]).reshape(len(attention.rows), heads, -1)
        k, v = F.linear(normalized, weight[width:]).chunk(2, dim=-1)
        q = policy_norm(self.self_attention.q_norm, q)
        k = policy_norm(self.self_attention.k_norm, k.reshape(length, heads, -1))
        return attention.attention(q, k, v.reshape(length, heads, -1)).reshape(len(attention.rows), width)

    def _training_residual_branches(
        self, tokens: torch.Tensor, attention: PackedSelfAttention | PackedReadout, normalized: torch.Tensor,
        character: str | None, character_slices: Sequence[tuple[str, int, int]] | None, *, fused_norm: bool,
        scene: str | None = None, scene_slices: Sequence[tuple[str, int, int]] | None = None,
        scene_perm_plan: _ScenePermPlan | None = None, keep_scene_permuted: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        weights = self.compute_weights
        assert weights is not None
        qkv, output = weights.attention.bind()
        delta = F.linear(self._attention(normalized, attention, qkv), output)
        if isinstance(attention, PackedReadout):
            tokens = select_rows(tokens, attention.rows)
        tokens, inputs = _residual_norm(tokens, delta, self.feed_forward_norm, fused=fused_norm)
        if not self.has_character_experts:
            ffn_delta = _training_ffn(inputs, weights.ffns[None].bind())
        elif character_slices is not None and len(character_slices) > 1:
            bound_by_char: dict[str, _Tensors] = {}
            for name, _, _ in character_slices:
                if name not in bound_by_char:
                    bound_by_char[name] = weights.ffns[name].bind()
            char_runs = (
                _contiguous_unique_runs(character_slices, len(inputs))
                if _can_use_l2_hot_ffn(inputs)
                else None
            )
            if char_runs is not None:
                char_names, char_starts = char_runs
                char_weights = [(bound_by_char[name][0], bound_by_char[name][1]) for name in char_names]
                ffn_delta = _l2_hot_zerocat_ffn(inputs, char_starts, char_weights)
            else:
                ffn_delta = _mixed_character_ffn(
                    inputs, character_slices, lambda name, chunk: _training_ffn(chunk, bound_by_char[name]),
                )
        else:
            active = character if character is not None else (character_slices[0][0] if character_slices else None)
            if active is None:
                raise ValueError("Character expert layer requires an active character")
            ffn_delta = _training_ffn(inputs, weights.ffns[active].bind())

        scene_delta: torch.Tensor | None = None
        if self.has_scene_experts:
            assert weights.scene_ffns is not None
            scene_ffns = weights.scene_ffns

            def bind_scene(name: str) -> tuple[torch.Tensor, torch.Tensor]:
                wi, wo = scene_ffns[name].bind()
                return wi, wo

            scene_delta = _apply_scene_moe(
                inputs,
                scene,
                scene_slices,
                bind_scene,
                scene_perm_plan=scene_perm_plan,
                keep_scene_permuted=keep_scene_permuted,
            )

        return tokens, ffn_delta, scene_delta

    def training_residual(
        self, tokens: torch.Tensor, attention: PackedSelfAttention | PackedReadout, normalized: torch.Tensor,
        character: str | None, character_slices: Sequence[tuple[str, int, int]] | None, *, fused_norm: bool,
        scene: str | None = None, scene_slices: Sequence[tuple[str, int, int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, ffn_delta, scene_delta = self._training_residual_branches(
            tokens, attention, normalized, character, character_slices, fused_norm=fused_norm,
            scene=scene, scene_slices=scene_slices,
        )
        return tokens, ffn_delta if scene_delta is None else ffn_delta + scene_delta

    def forward_packed(
        self,
        tokens: torch.Tensor,
        attention: PackedSelfAttention | PackedReadout,
        *,
        compute_dtype: torch.dtype,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        scene: str | None = None,
        scene_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_ffn: FrozenFFN | None = None,
        cached_scene_ffn: FrozenSceneFFN | None = None,
        grouped_slice_meta: _GraphExperts | None = None,
        grouped_scene_meta: _GraphExperts | None = None,
        fused_norm: bool | None = None,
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
                tokens, attention, normalized, character, character_slices, fused_norm=fused_norm,
                scene=scene, scene_slices=scene_slices,
            )
        else:
            tokens, delta = self.projection_residual(
                tokens, attention, normalized, character=character, character_slices=character_slices,
                scene=scene, scene_slices=scene_slices,
                cached_ffn=cached_ffn, cached_scene_ffn=cached_scene_ffn,
                grouped_slice_meta=grouped_slice_meta, grouped_scene_meta=grouped_scene_meta,
                fused_norm=fused_norm,
            )
        return (tokens.float() if output_fp32 else tokens) + delta

    def _projection_residual_branches(
        self, tokens: torch.Tensor, attention: PackedSelfAttention | PackedReadout,
        normalized: torch.Tensor, *, cached_ffn: FrozenFFN | None,
        grouped_slice_meta: _GraphExperts | None, fused_norm: bool,
        character: str | None = None, character_slices: Sequence[tuple[str, int, int]] | None = None,
        scene: str | None = None, scene_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_scene_ffn: FrozenSceneFFN | None = None,
        grouped_scene_meta: _GraphExperts | None = None,
        scene_perm_plan: _ScenePermPlan | None = None,
        keep_scene_permuted: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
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
            projected = policy_linear(self.feed_forward_in, ffn_in_tokens)
            ffn_delta = policy_linear(self.feed_forward_out, _swiglu(projected))
        elif grouped_slice_meta is not None:
            assert cached_ffn is not None
            ffn_delta = cached_ffn.grouped(ffn_in_tokens, grouped_slice_meta)
        else:
            def character_weights(name: str) -> tuple[torch.Tensor, torch.Tensor]:
                return cached_ffn.for_character(name) if cached_ffn is not None else self.fused_ffn_parameters(name)

            def character_ffn(name: str, inputs: torch.Tensor) -> torch.Tensor:
                ffn_in, ffn_out = character_weights(name)
                return _run_linear(ffn_out, _swiglu(_run_linear(ffn_in, inputs)))

            if character_slices is not None and len(character_slices) > 1:
                char_runs = (
                    _contiguous_unique_runs(character_slices, len(ffn_in_tokens))
                    if _can_use_l2_hot_ffn(ffn_in_tokens)
                    else None
                )
                if char_runs is not None:
                    char_names, char_starts = char_runs
                    ffn_delta = _l2_hot_zerocat_ffn(
                        ffn_in_tokens, char_starts, [character_weights(name) for name in char_names],
                    )
                else:
                    ffn_delta = _mixed_character_ffn(ffn_in_tokens, character_slices, character_ffn)
            else:
                active_character = character if character is not None else (character_slices[0][0] if character_slices else None)
                if active_character is None:
                    raise ValueError("Character expert layer requires an active character")
                ffn_delta = character_ffn(active_character, ffn_in_tokens)

        scene_delta: torch.Tensor | None = None
        if self.has_scene_experts:
            if grouped_scene_meta is not None:
                assert cached_scene_ffn is not None
                scene_delta = cached_scene_ffn.grouped(ffn_in_tokens, grouped_scene_meta)
            else:
                def scene_weights(name: str) -> tuple[torch.Tensor, torch.Tensor]:
                    if cached_scene_ffn is not None:
                        return cached_scene_ffn.for_scene(name)
                    expert = self.scene_experts[name]
                    return expert.feed_forward_in.weight, expert.feed_forward_out.weight

                scene_delta = _apply_scene_moe(
                    ffn_in_tokens,
                    scene,
                    scene_slices,
                    scene_weights,
                    scene_perm_plan=scene_perm_plan,
                    keep_scene_permuted=keep_scene_permuted,
                )

        return tokens, ffn_delta, scene_delta

    def projection_residual(
        self, tokens: torch.Tensor, attention: PackedSelfAttention | PackedReadout,
        normalized: torch.Tensor, *, cached_ffn: FrozenFFN | None,
        grouped_slice_meta: _GraphExperts | None, fused_norm: bool,
        character: str | None = None, character_slices: Sequence[tuple[str, int, int]] | None = None,
        scene: str | None = None, scene_slices: Sequence[tuple[str, int, int]] | None = None,
        cached_scene_ffn: FrozenSceneFFN | None = None,
        grouped_scene_meta: _GraphExperts | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, ffn_delta, scene_delta = self._projection_residual_branches(
            tokens, attention, normalized,
            cached_ffn=cached_ffn, grouped_slice_meta=grouped_slice_meta, fused_norm=fused_norm,
            character=character, character_slices=character_slices,
            scene=scene, scene_slices=scene_slices,
            cached_scene_ffn=cached_scene_ffn, grouped_scene_meta=grouped_scene_meta,
        )
        return tokens, ffn_delta if scene_delta is None else ffn_delta + scene_delta


class TransformerStack(nn.Module):
    def __init__(
        self, width: int, heads: int, layers: int, hidden: int, *,
        expert_layers: Sequence[int] = (), shared_hidden: int | None = None,
        expert_hidden: int | None = None, characters: Sequence[str] = (),
        scene_expert_layers: Sequence[int] = (), scene_expert_hidden: int | None = None,
        scenes: Sequence[str] = (),
    ) -> None:
        super().__init__()
        expert_set = set(expert_layers)
        if expert_set and (shared_hidden is None or expert_hidden is None or not characters):
            raise ValueError("Character expert stack requires shared_hidden, expert_hidden, and characters")
        scene_expert_set = set(scene_expert_layers)
        if scene_expert_set and (scene_expert_hidden is None or not scenes):
            raise ValueError("Scene expert stack requires scene_expert_hidden and scenes")
        self.blocks = module_list(
            TransformerLayer(
                width, heads,
                shared_hidden if index in expert_set and shared_hidden is not None else hidden,
                expert_hidden=expert_hidden if index in expert_set else None,
                characters=characters if index in expert_set else (),
                scene_expert_hidden=scene_expert_hidden if index in scene_expert_set else None,
                scenes=scenes if index in scene_expert_set else (),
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
        readout_character_slices: Sequence[tuple[str, int, int]] | None = None,
        scene: str | None = None,
        scene_slices: Sequence[tuple[str, int, int]] | None = None,
        readout_scene_slices: Sequence[tuple[str, int, int]] | None = None,
        grouped_slice_meta: _GraphExperts | None = None,
        grouped_scene_meta: _GraphExperts | None = None,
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

        def block_frozen_scene_ffn(block: TransformerLayer) -> FrozenSceneFFN | None:
            cw = block.compute_weights
            return cw.frozen_scene_ffn if (cw is not None and cw.frozen) else None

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
            grouped_meta = grouped_slice_meta
            if (
                not use_training
                and grouped_meta is None
                and character_slices and fused_norm
                and not grad_enabled and _cuda_grouped_mm_enabled()
                and len(tokens) <= 4096
            ):
                char_index = next(
                    (ffn.char_index for block in self.blocks if (ffn := block_frozen_ffn(block)) is not None),
                    None,
                )
                if char_index is not None:
                    grouped_meta = _prepare_grouped_slices(character_slices, tokens.device, char_index, len(tokens))
            scene_meta = grouped_scene_meta
            if (
                not use_training
                and scene_meta is None
                and scene_slices and fused_norm
                and not grad_enabled and _cuda_grouped_mm_enabled()
                and len(tokens) <= 4096
            ):
                scene_index = next(
                    (ffn.scene_index for block in self.blocks if (ffn := block_frozen_scene_ffn(block)) is not None),
                    None,
                )
                if scene_index is not None:
                    scene_meta = _prepare_grouped_slices(scene_slices, tokens.device, scene_index, len(tokens))
            normalized = _projection_norm(first.self_norm, tokens, compute_dtype, fused=fused_norm)
            scene_perm_plan: _ScenePermPlan | None = None
            if (
                scene_meta is None
                and scene_slices is not None
                and len(scene_slices) > 1
                and _can_use_l2_hot_ffn(normalized)
                and any(self.blocks[index].has_scene_experts for index in body)
            ):
                scene_perm_plan = _build_scene_perm_plan(scene_slices, len(tokens), tokens.device)
            for pos, index in enumerate(body):
                block = self.blocks[index]
                has_next = pos + 1 < len(body)
                keep_scene_permuted = (
                    has_next
                    and scene_perm_plan is not None
                    and scene_perm_plan.perm is not None
                )
                if use_training:
                    tokens, delta, scene_delta = block._training_residual_branches(
                        tokens, attention, normalized, character, character_slices, fused_norm=fused_norm,
                        scene=scene, scene_slices=scene_slices,
                        scene_perm_plan=scene_perm_plan, keep_scene_permuted=keep_scene_permuted,
                    )
                else:
                    tokens, delta, scene_delta = block._projection_residual_branches(
                        tokens, attention, normalized,
                        character=character, character_slices=character_slices,
                        scene=scene, scene_slices=scene_slices,
                        cached_ffn=block_frozen_ffn(block),
                        cached_scene_ffn=block_frozen_scene_ffn(block),
                        grouped_slice_meta=grouped_meta,
                        grouped_scene_meta=scene_meta,
                        fused_norm=fused_norm,
                        scene_perm_plan=scene_perm_plan,
                        keep_scene_permuted=keep_scene_permuted,
                    )
                if has_next:
                    following = self.blocks[body[pos + 1]]
                    if scene_delta is not None:
                        b2_inv = (
                            scene_perm_plan.inv
                            if (keep_scene_permuted and scene_perm_plan is not None)
                            else None
                        )
                        tokens, normalized = _residual_norm_add2(
                            tokens, delta, scene_delta, following.self_norm, fused=fused_norm, branch2_inv=b2_inv,
                        )
                    else:
                        tokens, normalized = _residual_norm(tokens, delta, following.self_norm, fused=fused_norm)
                else:
                    if scene_delta is not None:
                        delta = delta + scene_delta
                    tokens = (tokens.float() if readout is None else tokens) + delta
        if readout is not None:
            index = order[-1]
            block = self.blocks[index]
            r_slices = readout_character_slices if readout_character_slices is not None else character_slices
            r_char = character if character is not None else (r_slices[0][0] if r_slices and len(r_slices) == 1 else None)
            r_scene_slices = readout_scene_slices if readout_scene_slices is not None else scene_slices
            r_scene = scene if scene is not None else (r_scene_slices[0][0] if r_scene_slices and len(r_scene_slices) == 1 else None)
            tokens = block.forward_packed(
                tokens, readout, compute_dtype=compute_dtype if tokens.is_cuda else torch.float32,
                character=r_char, character_slices=r_slices,
                scene=r_scene, scene_slices=r_scene_slices,
                cached_ffn=block_frozen_ffn(block),
                cached_scene_ffn=block_frozen_scene_ffn(block),
                output_fp32=True,
            )
        tokens = tokens.float()
        return policy_norm(self.final_norm, tokens) if normalize else tokens

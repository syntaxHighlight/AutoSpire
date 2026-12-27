"""Shared attention, unified StaticMoEBranch, and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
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
from kernels.v4_ops import (
    fused_residual_norm,
    fused_residual_norm_add2,
    grouped_moe_ffn,
    liger_rms_norm,
    liger_swiglu,
)

from .frozen_weights import ComputeBuffer, FrozenLinear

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
    if isinstance(layer, FrozenLinear):
        return F.linear(inputs, layer.compute_weight(inputs.dtype))
    weight = layer.weight.to(inputs.dtype)
    bias = None if layer.bias is None else layer.bias.to(inputs.dtype)
    return F.linear(inputs, weight, bias)


def policy_norm(
    layer: nn.RMSNorm, inputs: torch.Tensor, *, out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if layer.weight is not None:
        return liger_rms_norm(inputs, layer.weight, layer.eps, out_dtype=out_dtype)
    target_dtype = inputs.dtype if out_dtype is None else out_dtype
    return F.rms_norm(inputs.float(), layer.normalized_shape, None, layer.eps).to(target_dtype)


def apply_qk_norm(
    qkv: torch.Tensor, q_norm: nn.RMSNorm, k_norm: nn.RMSNorm, *, inplace: bool | None = None,
) -> torch.Tensor:
    if qkv.is_cuda and use_scene_kernels(qkv.device):
        from kernels._triton_learner import qk_rms_norm

        in_place = (not torch.is_grad_enabled()) if inplace is None else inplace
        return qk_rms_norm(qkv, q_norm, k_norm, inplace=in_place)
    q, k, v = qkv.unbind(1)
    return torch.stack((policy_norm(q_norm, q), policy_norm(k_norm, k), v), dim=1)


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
    return liger_swiglu(projected)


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


@dataclass(frozen=True, slots=True)
class _ScenePermPlan:
    """Precomputed canonical scene-grouping permutation shared across all layers of a packed stack pass."""

    canonical_starts: tuple[int, ...]
    offs: torch.Tensor | None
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
    expert_names: Sequence[str],
    name_to_index: Mapping[str, int],
) -> _ScenePermPlan:
    if not scene_slices:
        raise ValueError("Scene expert layer requires non-empty scene_slices")
    num_experts = len(expert_names)
    prev = 0
    by_idx: list[list[tuple[int, int]]] = [[] for _ in range(num_experts)]
    for name, start, stop in scene_slices:
        if name not in name_to_index:
            raise ValueError(f"Unknown scene expert name: {name!r}")
        if start != prev or stop < start or stop > total_rows:
            raise ValueError(
                f"Scene slices must form a contiguous prefix of [0, {total_rows}], got {tuple(scene_slices)}",
            )
        by_idx[name_to_index[name]].append((start, stop))
        prev = stop
    active_rows = prev

    starts_list: list[int] = [0]
    is_identity = True
    check_pos = 0
    for runs in by_idx:
        total_for_scene = 0
        for s, e in runs:
            if s != check_pos:
                is_identity = False
            check_pos = e
            total_for_scene += e - s
        starts_list.append(starts_list[-1] + total_for_scene)
    canonical_starts = tuple(starts_list)
    offs = (
        torch.tensor(canonical_starts[1:], dtype=torch.int32, device=device)
        if device.type == "cuda"
        else None
    )

    if is_identity:
        return _ScenePermPlan(canonical_starts, offs, active_rows, total_rows, None, None, None)

    with torch.no_grad():
        perm = torch.empty(active_rows, dtype=torch.int64, device=device)
        dst = 0
        for runs in by_idx:
            for s, e in runs:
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
    return _ScenePermPlan(canonical_starts, offs, active_rows, total_rows, perm, inv, inv_active)


def _unpermute_scene_delta(scene_delta: torch.Tensor, plan: _ScenePermPlan) -> torch.Tensor:
    assert plan.inv_active is not None
    unpermuted = scene_delta.index_select(0, plan.inv_active)
    return pad_tokens(unpermuted, plan.total_rows) if plan.active_rows < plan.total_rows else unpermuted


class StaticMoEBranch(nn.Module):
    """Unified 3D static-routing SwiGLU expert branch shared by character and scene experts."""

    def __init__(
        self,
        num_experts: int,
        width: int,
        hidden: int,
        *,
        names: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if num_experts <= 0 or width <= 0 or hidden <= 0:
            raise ValueError(
                f"StaticMoEBranch requires positive dimensions, got num_experts={num_experts}, "
                f"width={width}, hidden={hidden}",
            )
        if names:
            if len(names) != num_experts or len(set(names)) != num_experts:
                raise ValueError(f"StaticMoEBranch requires {num_experts} distinct expert names, got {tuple(names)}")
            resolved_names = tuple(names)
        else:
            resolved_names = tuple(str(i) for i in range(num_experts))
        self.num_experts = num_experts
        self.width = width
        self.hidden = hidden
        self.names: tuple[str, ...] = resolved_names
        self.name_to_index: dict[str, int] = {name: i for i, name in enumerate(resolved_names)}
        self.w_in = nn.Parameter(torch.empty((num_experts, 2 * hidden, width)))
        self.w_out = nn.Parameter(torch.zeros((num_experts, width, hidden)))
        with torch.no_grad():
            for idx in range(num_experts):
                nn.init.kaiming_uniform_(self.w_in[idx], a=math.sqrt(5))
        self._w_in_buf = ComputeBuffer()
        self._w_out_buf = ComputeBuffer()

    @property
    def frozen(self) -> bool:
        return self._w_in_buf.active and self._w_out_buf.active

    @property
    def training_cached(self) -> bool:
        return self._w_in_buf.training_active and self._w_out_buf.training_active

    @property
    def frozen_w_in(self) -> torch.Tensor | None:
        return self._w_in_buf.tensor

    @property
    def frozen_w_out(self) -> torch.Tensor | None:
        return self._w_out_buf.tensor

    def publish_compute_weights(
        self, dtype: torch.dtype, *, active: bool = True, check_versions: bool = False,
    ) -> None:
        self._w_in_buf.publish(
            self.w_in, dtype, active=active, training=not active, check_versions=check_versions,
        )
        self._w_out_buf.publish(
            self.w_out, dtype, active=active, training=not active, check_versions=check_versions,
        )

    def publish_training_weights(self, dtype: torch.dtype, *, check_versions: bool = False) -> None:
        self._w_in_buf.publish(
            self.w_in, dtype, active=False, training=True, check_versions=check_versions,
        )
        self._w_out_buf.publish(
            self.w_out, dtype, active=False, training=True, check_versions=check_versions,
        )

    def clear_compute_weights(self, *, release: bool = False) -> None:
        self._w_in_buf.clear(release=release)
        self._w_out_buf.clear(release=release)

    def clear_training_weights(self, *, release: bool = False) -> None:
        self._w_in_buf.clear_training(release=release)
        self._w_out_buf.clear_training(release=release)

    def compute_weights(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        return self._w_in_buf.get(self.w_in, dtype), self._w_out_buf.get(self.w_out, dtype)

    def canonical_starts(self, slices: Sequence[tuple[str, int, int]], total_rows: int) -> tuple[int, ...]:
        """Validate contiguous canonical-order slices and return E+1 boundary tuple."""
        if not slices:
            raise ValueError("StaticMoEBranch requires non-empty routing slices")
        starts = [0] * (self.num_experts + 1)
        prev_row = 0
        prev_exp = -1
        for name, start, stop in slices:
            idx = self.name_to_index.get(name)
            if idx is None:
                raise ValueError(f"Unknown expert {name!r} for StaticMoEBranch({self.names})")
            if start != prev_row or stop < start or stop > total_rows:
                raise ValueError(
                    f"StaticMoEBranch slices must form a contiguous prefix of [0, {total_rows}], "
                    f"got {tuple(slices)}",
                )
            if idx <= prev_exp:
                raise ValueError(
                    f"StaticMoEBranch requires slices sorted strictly in canonical expert order "
                    f"{self.names}, got {tuple(slices)}",
                )
            for fill in range(prev_exp + 1, idx):
                starts[fill + 1] = prev_row
            starts[idx + 1] = stop
            prev_row = stop
            prev_exp = idx
        for fill in range(prev_exp + 1, self.num_experts):
            starts[fill + 1] = prev_row
        return tuple(starts)

    def forward_single(self, x: torch.Tensor, name: str) -> torch.Tensor:
        idx = self.name_to_index.get(name)
        if idx is None:
            raise ValueError(f"Unknown expert {name!r} for StaticMoEBranch({self.names})")
        w_in, w_out = self.compute_weights(x.dtype)
        return F.linear(liger_swiglu(F.linear(x, w_in[idx])), w_out[idx])

    def forward_grouped(
        self,
        x: torch.Tensor,
        starts: Sequence[int],
        *,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_in, w_out = self.compute_weights(x.dtype)
        return grouped_moe_ffn(
            x,
            w_in.transpose(-2, -1),
            w_out.transpose(-2, -1),
            starts,
            use_grouped_mm=True,
            offs=offs,
        )

    def forward_static_grouped(self, x: torch.Tensor, routing: _GraphExperts) -> torch.Tensor:
        from kernels._triton_cuda import triton_grouped_linear, triton_grouped_linear_swiglu

        w_in, w_out = self.compute_weights(x.dtype)
        groups, experts = routing.group_ids, routing.expert_ids
        hidden = triton_grouped_linear_swiglu(x, w_in.mT, groups, experts)
        return triton_grouped_linear(hidden, w_out.mT, groups, experts)

    def forward_routed(
        self,
        x: torch.Tensor,
        *,
        expert: str | None = None,
        slices: Sequence[tuple[str, int, int]] | None = None,
        canonical_starts: tuple[int, ...] | None = None,
        offs: torch.Tensor | None = None,
        static_routing: _GraphExperts | None = None,
        perm_plan: _ScenePermPlan | None = None,
        keep_permuted: bool = False,
    ) -> torch.Tensor:
        if static_routing is not None:
            return self.forward_static_grouped(x, static_routing)
        if perm_plan is not None:
            if perm_plan.perm is None:
                return self.forward_grouped(x, perm_plan.canonical_starts, offs=perm_plan.offs)
            xp = x.index_select(0, perm_plan.perm)
            delta = self.forward_grouped(xp, perm_plan.canonical_starts, offs=perm_plan.offs)
            return delta if keep_permuted else _unpermute_scene_delta(delta, perm_plan)
        if canonical_starts is not None:
            return self.forward_grouped(x, canonical_starts, offs=offs)
        if slices is not None:
            if len(slices) == 1 and slices[0][1] == 0 and slices[0][2] == len(x):
                return self.forward_single(x, slices[0][0])
            starts = self.canonical_starts(slices, len(x))
            return self.forward_grouped(x, starts)
        if expert is not None:
            return self.forward_single(x, expert)
        raise ValueError(f"StaticMoEBranch({self.names}) requires active expert routing")


def refresh_training_weights(model: nn.Module) -> None:
    """Publish detached BF16 compute copies for every FrozenLinear and StaticMoEBranch once per step."""
    for module in model.modules():
        if isinstance(module, (FrozenLinear, StaticMoEBranch)):
            module.publish_training_weights(torch.bfloat16, check_versions=True)


def clear_training_weights(model: nn.Module, *, release: bool = False) -> None:
    for module in model.modules():
        if isinstance(module, (FrozenLinear, StaticMoEBranch)):
            module.clear_training_weights(release=release)


@dataclass(frozen=True, slots=True)
class LayerComputeState:
    """Lightweight read-only view of a TransformerLayer's published compute weight state."""

    frozen: bool
    dtype: torch.dtype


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
        self.character_experts: StaticMoEBranch | None = (
            StaticMoEBranch(len(characters), width, expert_hidden, names=characters)
            if expert_hidden is not None
            else None
        )
        self.scene_experts: StaticMoEBranch | None = (
            StaticMoEBranch(len(scenes), width, scene_expert_hidden, names=scenes)
            if scene_expert_hidden is not None
            else None
        )

    @property
    def has_character_experts(self) -> bool:
        return self.character_experts is not None

    @property
    def has_scene_experts(self) -> bool:
        return self.scene_experts is not None

    @property
    def active_feed_forward_width(self) -> int:
        return (
            int(self.feed_forward_out.weight.shape[1])
            + (self.character_experts.hidden if self.character_experts is not None else 0)
            + (self.scene_experts.hidden if self.scene_experts is not None else 0)
        )

    @property
    def frozen(self) -> bool:
        return self.self_attention.qkv_proj.frozen

    @property
    def compute_weights(self) -> LayerComputeState | None:
        qkv = self.self_attention.qkv_proj
        if qkv.frozen_weight is not None and (qkv.frozen or qkv.training_cached):
            return LayerComputeState(frozen=qkv.frozen, dtype=qkv.frozen_weight.dtype)
        return None

    def _managed_modules(self) -> tuple[FrozenLinear | StaticMoEBranch, ...]:
        mods: list[FrozenLinear | StaticMoEBranch] = [
            self.self_attention.qkv_proj,
            self.self_attention.out_proj,
            self.feed_forward_in,
            self.feed_forward_out,
        ]
        if self.character_experts is not None:
            mods.append(self.character_experts)
        if self.scene_experts is not None:
            mods.append(self.scene_experts)
        return tuple(mods)

    def publish_compute_weights(
        self, dtype: torch.dtype, *, frozen: bool, check_versions: bool = False,
    ) -> None:
        if dtype == self.self_attention.qkv_proj.weight.dtype:
            self.clear_compute_weights(release=False)
            return
        for mod in self._managed_modules():
            mod.publish_compute_weights(dtype, active=frozen, check_versions=check_versions)

    def clear_compute_weights(self, *, release: bool = False) -> None:
        for mod in self._managed_modules():
            mod.clear_compute_weights(release=release)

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

    def forward_branches(
        self,
        tokens: torch.Tensor,
        attention: PackedSelfAttention | PackedReadout,
        normalized: torch.Tensor,
        *,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        char_starts: tuple[int, ...] | None = None,
        char_offs: torch.Tensor | None = None,
        scene: str | None = None,
        scene_slices: Sequence[tuple[str, int, int]] | None = None,
        grouped_slice_meta: _GraphExperts | None = None,
        grouped_scene_meta: _GraphExperts | None = None,
        scene_perm_plan: _ScenePermPlan | None = None,
        keep_scene_permuted: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        qkv_w = self.self_attention.qkv_proj.compute_weight(normalized.dtype)
        attended = self._attention(normalized, attention, qkv_w)
        if isinstance(attention, PackedReadout):
            tokens = select_rows(tokens, attention.rows)
        attn_delta = policy_linear(self.self_attention.out_proj, attended)
        tokens, ffn_in = fused_residual_norm(tokens, attn_delta, self.feed_forward_norm)

        shared_delta = policy_linear(
            self.feed_forward_out,
            liger_swiglu(policy_linear(self.feed_forward_in, ffn_in)),
        )
        if self.character_experts is not None:
            char_delta = self.character_experts.forward_routed(
                ffn_in,
                expert=character,
                slices=character_slices,
                canonical_starts=char_starts,
                offs=char_offs,
                static_routing=grouped_slice_meta,
            )
            base_delta = shared_delta + char_delta
        else:
            base_delta = shared_delta

        scene_delta: torch.Tensor | None = None
        if self.scene_experts is not None:
            scene_delta = self.scene_experts.forward_routed(
                ffn_in,
                expert=scene,
                slices=scene_slices,
                static_routing=grouped_scene_meta,
                perm_plan=scene_perm_plan,
                keep_permuted=keep_scene_permuted,
            )
        return tokens, base_delta, scene_delta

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
        grouped_slice_meta: _GraphExperts | None = None,
        grouped_scene_meta: _GraphExperts | None = None,
        output_fp32: bool = False,
    ) -> torch.Tensor:
        if tokens.is_cuda and tokens.dtype != compute_dtype:
            tokens = tokens.to(compute_dtype)
        normalized = policy_norm(self.self_norm, tokens, out_dtype=compute_dtype)
        scene_perm_plan: _ScenePermPlan | None = None
        if (
            self.scene_experts is not None
            and grouped_scene_meta is None
            and scene_slices is not None
            and (len(scene_slices) > 1 or (len(scene_slices) == 1 and scene_slices[0][2] < len(tokens)))
        ):
            target_rows = len(attention.rows) if isinstance(attention, PackedReadout) else len(tokens)
            scene_perm_plan = _build_scene_perm_plan(
                scene_slices, target_rows, tokens.device,
                expert_names=self.scene_experts.names,
                name_to_index=self.scene_experts.name_to_index,
            )
        tokens, base_delta, scene_delta = self.forward_branches(
            tokens, attention, normalized,
            character=character, character_slices=character_slices,
            scene=scene, scene_slices=scene_slices,
            grouped_slice_meta=grouped_slice_meta, grouped_scene_meta=grouped_scene_meta,
            scene_perm_plan=scene_perm_plan, keep_scene_permuted=False,
        )
        delta = base_delta if scene_delta is None else base_delta + scene_delta
        return (tokens.float() if output_fp32 else tokens) + delta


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

    def _prepare_char_plan(
        self,
        block_indices: Sequence[int],
        slices: Sequence[tuple[str, int, int]] | None,
        total_rows: int,
        device: torch.device,
    ) -> tuple[tuple[int, ...] | None, torch.Tensor | None]:
        if slices is None:
            return None, None
        branch = next(
            (b.character_experts for i in block_indices if (b := self.blocks[i]).character_experts is not None),
            None,
        )
        if branch is None:
            return None, None
        if len(slices) == 1 and slices[0][1] == 0 and slices[0][2] == total_rows:
            return None, None
        starts = branch.canonical_starts(slices, total_rows)
        offs = torch.tensor(starts[1:], dtype=torch.int32, device=device) if device.type == "cuda" else None
        return starts, offs

    def _prepare_scene_plan(
        self,
        block_indices: Sequence[int],
        slices: Sequence[tuple[str, int, int]] | None,
        total_rows: int,
        device: torch.device,
    ) -> _ScenePermPlan | None:
        if slices is None:
            return None
        branch = next(
            (b.scene_experts for i in block_indices if (b := self.blocks[i]).scene_experts is not None),
            None,
        )
        if branch is None:
            return None
        if len(slices) == 1 and slices[0][1] == 0 and slices[0][2] == total_rows:
            return None
        return _build_scene_perm_plan(
            slices, total_rows, device,
            expert_names=branch.names,
            name_to_index=branch.name_to_index,
        )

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
        if tokens.is_cuda and torch.is_grad_enabled():
            if compute_dtype != torch.bfloat16:
                raise RuntimeError(f"CUDA training requires bfloat16 compute precision, got {compute_dtype}")
            if not use_scene_kernels(tokens.device):
                raise RuntimeError("CUDA training requires fused Triton scene kernels")
        # Inter-layer skips stay in BF16 on CUDA; final residual add returns to FP32.
        tokens = tokens.to(compute_dtype) if tokens.is_cuda else tokens.float()
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        body = order if readout is None else order[:-1]
        norm_dtype = compute_dtype if (tokens.is_cuda or compute_dtype == torch.bfloat16) else torch.float32

        normalized: torch.Tensor | None = None
        if body:
            assert attention is not None
            char_starts, char_offs = (
                (None, None)
                if grouped_slice_meta is not None
                else self._prepare_char_plan(body, character_slices, len(tokens), tokens.device)
            )
            scene_perm_plan = (
                None
                if grouped_scene_meta is not None
                else self._prepare_scene_plan(body, scene_slices, len(tokens), tokens.device)
            )
            normalized = policy_norm(self.blocks[body[0]].self_norm, tokens, out_dtype=norm_dtype)
            for pos, index in enumerate(body):
                block = self.blocks[index]
                next_block: TransformerLayer | None = (
                    self.blocks[body[pos + 1]]
                    if pos + 1 < len(body)
                    else (self.blocks[order[-1]] if readout is not None else None)
                )
                keep_scene_permuted = (
                    next_block is not None
                    and scene_perm_plan is not None
                    and scene_perm_plan.perm is not None
                )
                tokens, base_delta, scene_delta = block.forward_branches(
                    tokens, attention, normalized,
                    character=character,
                    character_slices=character_slices,
                    char_starts=char_starts,
                    char_offs=char_offs,
                    scene=scene,
                    scene_slices=scene_slices,
                    grouped_slice_meta=grouped_slice_meta,
                    grouped_scene_meta=grouped_scene_meta,
                    scene_perm_plan=scene_perm_plan,
                    keep_scene_permuted=keep_scene_permuted,
                )
                if next_block is not None:
                    if scene_delta is not None:
                        b2_inv = (
                            scene_perm_plan.inv
                            if (keep_scene_permuted and scene_perm_plan is not None)
                            else None
                        )
                        tokens, normalized = fused_residual_norm_add2(
                            tokens, base_delta, scene_delta, next_block.self_norm, branch2_inv=b2_inv,
                        )
                    else:
                        tokens, normalized = fused_residual_norm(tokens, base_delta, next_block.self_norm)
                else:
                    delta = base_delta if scene_delta is None else base_delta + scene_delta
                    tokens = tokens.float() + delta

        if readout is not None:
            readout_idx = order[-1]
            readout_block = self.blocks[readout_idx]
            if normalized is None:
                normalized = policy_norm(readout_block.self_norm, tokens, out_dtype=norm_dtype)
            r_rows = len(readout.rows)
            r_slices = readout_character_slices if readout_character_slices is not None else character_slices
            r_char = character if character is not None else (r_slices[0][0] if r_slices and len(r_slices) == 1 else None)
            r_scene_slices = readout_scene_slices if readout_scene_slices is not None else scene_slices
            r_scene = scene if scene is not None else (
                r_scene_slices[0][0] if r_scene_slices and len(r_scene_slices) == 1 else None
            )
            r_char_starts, r_char_offs = self._prepare_char_plan((readout_idx,), r_slices, r_rows, tokens.device)
            r_scene_perm_plan = self._prepare_scene_plan((readout_idx,), r_scene_slices, r_rows, tokens.device)
            tokens, base_delta, scene_delta = readout_block.forward_branches(
                tokens, readout, normalized,
                character=r_char,
                character_slices=r_slices,
                char_starts=r_char_starts,
                char_offs=r_char_offs,
                scene=r_scene,
                scene_slices=r_scene_slices,
                scene_perm_plan=r_scene_perm_plan,
                keep_scene_permuted=False,
            )
            delta = base_delta if scene_delta is None else base_delta + scene_delta
            tokens = tokens.float() + delta

        tokens = tokens.float()
        return policy_norm(self.final_norm, tokens) if normalize else tokens

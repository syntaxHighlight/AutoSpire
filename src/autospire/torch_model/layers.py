"""Shared attention, unified StaticMoEBranch, and Transformer blocks for policy and value models."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, cast

import torch
import torch.nn.functional as F
from torch import nn

from kernels.actor import use_scene_kernels
from kernels.torch_scene_attention import PackedAttention, PackedSelfAttention
from kernels.v4_ops import (
    fused_residual_norm,
    fused_residual_norm_add2,
    grouped_mm_offsets,
    grouped_moe_ffn,
    liger_rms_norm,
    relu_squared,
    shared_relu_squared_ffn,
)

from .frozen_weights import (
    ComputeBinding,
    ComputeBuffer,
    FrozenLinear,
    clear_compute_weights,
    clear_training_weights,  # noqa: F401
    publish_compute_weights,
    refresh_training_weights,  # noqa: F401
)

if TYPE_CHECKING:
    from .actor_graph import _CudaGraphCache, _GraphExperts


def module_list[M: nn.Module](modules: Iterable[M]) -> Sequence[M]:
    """Register homogeneous submodules without losing their element type to nn.ModuleList."""
    return cast(Sequence[M], nn.ModuleList(modules))


def _cuda_grouped_mm_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_GROUPED_MM", "1") != "0"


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
    target_dtype = inputs.dtype if out_dtype is None else out_dtype
    if torch.compiler.is_compiling():
        weight = None if layer.weight is None else layer.weight.float()
        return F.rms_norm(inputs.float(), layer.normalized_shape, weight, layer.eps).to(target_dtype)
    if layer.weight is not None:
        return liger_rms_norm(inputs, layer.weight, layer.eps, out_dtype=out_dtype)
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


class StaticMoEBranch(nn.Module):
    """Unified 3D static-routing ReLU² expert branch for character experts."""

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
        self.w_in = nn.Parameter(torch.empty((num_experts, hidden, width)))
        self.w_out = nn.Parameter(torch.zeros((num_experts, width, hidden)))
        with torch.no_grad():
            for idx in range(num_experts):
                nn.init.kaiming_uniform_(self.w_in[idx], a=math.sqrt(5))
        self._w_in_buf = ComputeBuffer()
        self._w_out_buf = ComputeBuffer()

    def _compute_bindings(self) -> tuple[ComputeBinding, ...]:
        return (
            ComputeBinding(self._w_in_buf, self.w_in, training_managed=True),
            ComputeBinding(self._w_out_buf, self.w_out, training_managed=True),
        )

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
        return F.linear(relu_squared(F.linear(x, w_in[idx])), w_out[idx])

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
            offs=offs,
        )

    def forward_static_grouped(self, x: torch.Tensor, routing: _GraphExperts) -> torch.Tensor:
        w_in, w_out = self.compute_weights(x.dtype)
        groups, experts = routing.group_ids, routing.expert_ids
        if x.is_cuda:
            from kernels._triton_cuda import triton_grouped_linear, triton_grouped_linear_relu_squared

            hidden = triton_grouped_linear_relu_squared(x, w_in.mT, groups, experts)
            return triton_grouped_linear(hidden, w_out.mT, groups, experts)
        out = torch.zeros_like(x)
        n_groups = int(experts.numel())
        for g in range(n_groups):
            mask = groups == g
            if not bool(mask.any().item()):
                continue
            e_idx = int(experts[g].item())
            if 0 <= e_idx < w_in.shape[0]:
                out[mask] = F.linear(relu_squared(F.linear(x[mask], w_in[e_idx])), w_out[e_idx])
        return out

    def forward_routed(
        self,
        x: torch.Tensor,
        *,
        expert: str | None = None,
        slices: Sequence[tuple[str, int, int]] | None = None,
        canonical_starts: tuple[int, ...] | None = None,
        offs: torch.Tensor | None = None,
        static_routing: _GraphExperts | None = None,
    ) -> torch.Tensor:
        if static_routing is not None:
            return self.forward_static_grouped(x, static_routing)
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


@dataclass(frozen=True, slots=True)
class LayerComputeState:
    """Lightweight read-only view of a TransformerLayer's published compute weight state."""

    frozen: bool
    dtype: torch.dtype


class TransformerLayer(nn.Module):
    def __init__(
        self, width: int, heads: int, hidden: int, *,
        expert_hidden: int | None = None, characters: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.self_norm = nn.RMSNorm(width, eps=1e-5)
        self.self_attention = PackedMultiHeadAttention(width, heads)
        self.feed_forward_norm = nn.RMSNorm(width, eps=1e-5)
        self.feed_forward_in = FrozenLinear(width, hidden, bias=False)
        self.feed_forward_out = FrozenLinear(hidden, width, bias=False)
        self.character_experts: StaticMoEBranch | None = (
            StaticMoEBranch(len(characters), width, expert_hidden, names=characters)
            if expert_hidden is not None
            else None
        )

    @property
    def has_character_experts(self) -> bool:
        return self.character_experts is not None

    @property
    def active_feed_forward_width(self) -> int:
        return (
            int(self.feed_forward_out.weight.shape[1])
            + (self.character_experts.hidden if self.character_experts is not None else 0)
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
        return tuple(mods)

    def publish_compute_weights(
        self, dtype: torch.dtype, *, frozen: bool, check_versions: bool = False,
    ) -> None:
        publish_compute_weights(
            self, dtype, active=frozen, training=not frozen, check_versions=check_versions,
        )

    def clear_compute_weights(self, *, release: bool = False) -> None:
        clear_compute_weights(self, release=release)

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

    def _forward_ffn_branches(
        self,
        tokens: torch.Tensor,
        attention: PackedSelfAttention | PackedReadout,
        normalized: torch.Tensor,
        *,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        char_starts: tuple[int, ...] | None = None,
        char_offs: torch.Tensor | None = None,
        grouped_slice_meta: _GraphExperts | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        qkv_w = self.self_attention.qkv_proj.compute_weight(normalized.dtype)
        attended = self._attention(normalized, attention, qkv_w)
        if isinstance(attention, PackedReadout):
            tokens = select_rows(tokens, attention.rows)
        attn_delta = policy_linear(self.self_attention.out_proj, attended)
        tokens, ffn_in = fused_residual_norm(tokens, attn_delta, self.feed_forward_norm)

        shared_delta = shared_relu_squared_ffn(
            ffn_in,
            self.feed_forward_in.compute_weight(ffn_in.dtype),
            self.feed_forward_out.compute_weight(ffn_in.dtype),
        )
        char_delta: torch.Tensor | None = None
        if self.character_experts is not None:
            char_delta = self.character_experts.forward_routed(
                ffn_in,
                expert=character,
                slices=character_slices,
                canonical_starts=char_starts,
                offs=char_offs,
                static_routing=grouped_slice_meta,
            )
        return tokens, shared_delta, char_delta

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
        grouped_slice_meta: _GraphExperts | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, shared_delta, char_delta = self._forward_ffn_branches(
            tokens, attention, normalized,
            character=character,
            character_slices=character_slices,
            char_starts=char_starts,
            char_offs=char_offs,
            grouped_slice_meta=grouped_slice_meta,
        )
        base_delta = shared_delta if char_delta is None else shared_delta + char_delta
        return tokens, base_delta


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

        def shared_width(index: int) -> int:
            if index in expert_set and shared_hidden is not None:
                return shared_hidden
            return hidden

        self.blocks = module_list(
            TransformerLayer(
                width, heads, shared_width(index),
                expert_hidden=expert_hidden if index in expert_set else None,
                characters=characters if index in expert_set else (),
            )
            for index in range(layers)
        )
        self.final_norm = nn.RMSNorm(width, eps=1e-5)
        self._head_width = width // heads
        from .actor_graph import _CudaGraphCache

        self._cuda_graphs: _CudaGraphCache = _CudaGraphCache()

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
        return starts, grouped_mm_offsets(starts, device)

    def packed(
        self,
        tokens: torch.Tensor,
        attention: PackedSelfAttention | None,
        *,
        compute_dtype: torch.dtype,
        normalize: bool = True,
        layer_order: Sequence[int] | None = None,
        entry_readout: PackedReadout | None = None,
        readout: PackedReadout | None = None,
        character: str | None = None,
        character_slices: Sequence[tuple[str, int, int]] | None = None,
        readout_character_slices: Sequence[tuple[str, int, int]] | None = None,
        grouped_slice_meta: _GraphExperts | None = None,
    ) -> torch.Tensor:
        out_dtype = compute_dtype if tokens.is_cuda else torch.float32
        if not len(tokens):
            return tokens.to(out_dtype)
        if tokens.is_cuda and torch.is_grad_enabled():
            if compute_dtype != torch.bfloat16:
                raise RuntimeError(f"CUDA training requires bfloat16 compute precision, got {compute_dtype}")
            if not use_scene_kernels(tokens.device):
                raise RuntimeError("CUDA training requires fused Triton scene kernels")
        # Inter-layer skips stay in BF16 on CUDA; final norm emits BF16 on CUDA to halve context bandwidth.
        tokens = tokens.to(compute_dtype) if tokens.is_cuda else tokens.float()
        order = tuple(range(len(self.blocks))) if layer_order is None else tuple(layer_order)
        body = order if readout is None else order[:-1]
        norm_dtype = compute_dtype if (tokens.is_cuda or compute_dtype == torch.bfloat16) else torch.float32

        normalized: torch.Tensor | None = None
        if body:
            char_starts, char_offs = (
                (None, None)
                if grouped_slice_meta is not None
                else self._prepare_char_plan(body, character_slices, len(tokens), tokens.device)
            )
            normalized = policy_norm(self.blocks[body[0]].self_norm, tokens, out_dtype=norm_dtype)
            for pos, index in enumerate(body):
                block = self.blocks[index]
                block_attn: PackedSelfAttention | PackedReadout
                if pos == 0 and entry_readout is not None:
                    block_attn = entry_readout
                else:
                    assert attention is not None
                    block_attn = attention
                next_block: TransformerLayer | None = (
                    self.blocks[body[pos + 1]]
                    if pos + 1 < len(body)
                    else (self.blocks[order[-1]] if readout is not None else None)
                )
                next_norm: nn.RMSNorm | None = (
                    next_block.self_norm
                    if next_block is not None
                    else (self.final_norm if normalize and readout is None else None)
                )
                if block.character_experts is not None and next_norm is not None:
                    tokens, shared_delta, char_delta = block._forward_ffn_branches(
                        tokens, block_attn, normalized,
                        character=character,
                        character_slices=character_slices,
                        char_starts=char_starts,
                        char_offs=char_offs,
                        grouped_slice_meta=grouped_slice_meta,
                    )
                    assert char_delta is not None
                    tokens, normalized = fused_residual_norm_add2(
                        tokens, shared_delta, char_delta, next_norm,
                    )
                    if next_block is None:
                        return normalized
                else:
                    tokens, base_delta = block.forward_branches(
                        tokens, block_attn, normalized,
                        character=character,
                        character_slices=character_slices,
                        char_starts=char_starts,
                        char_offs=char_offs,
                        grouped_slice_meta=grouped_slice_meta,
                    )
                    if next_norm is not None:
                        tokens, normalized = fused_residual_norm(tokens, base_delta, next_norm)
                        if next_block is None:
                            return normalized
                    else:
                        tokens = tokens.float() + base_delta

        if readout is not None:
            readout_idx = order[-1]
            readout_block = self.blocks[readout_idx]
            if normalized is None:
                normalized = policy_norm(readout_block.self_norm, tokens, out_dtype=norm_dtype)
            r_rows = len(readout.rows)
            r_slices = readout_character_slices if readout_character_slices is not None else character_slices
            r_char = character if character is not None else (r_slices[0][0] if r_slices and len(r_slices) == 1 else None)
            r_char_starts, r_char_offs = self._prepare_char_plan((readout_idx,), r_slices, r_rows, tokens.device)
            if normalize and readout_block.character_experts is not None:
                tokens, shared_delta, char_delta = readout_block._forward_ffn_branches(
                    tokens, readout, normalized,
                    character=r_char,
                    character_slices=r_slices,
                    char_starts=r_char_starts,
                    char_offs=r_char_offs,
                )
                assert char_delta is not None
                _, final_out = fused_residual_norm_add2(tokens, shared_delta, char_delta, self.final_norm)
                return final_out
            tokens, base_delta = readout_block.forward_branches(
                tokens, readout, normalized,
                character=r_char,
                character_slices=r_slices,
                char_starts=r_char_starts,
                char_offs=r_char_offs,
            )
            if normalize:
                _, final_out = fused_residual_norm(tokens, base_delta, self.final_norm)
                return final_out
            tokens = tokens.float() + base_delta

        tokens = tokens.float()
        return policy_norm(self.final_norm, tokens, out_dtype=out_dtype) if normalize else tokens

"""Action encoding, cross-action attention, decision scoring, and root sampling."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.engine import packing as native_slab
from autospire.engine.packing import IndexColumn
from autospire.representation.packing import PackedActionBatch, pack_decision_actions
from autospire.representation.recipe_steps import ActionRoutes, PreparedRecipeDecision
from autospire.representation.scene_schema import SCENE_KINDS
from kernels.actor import root_cdf, use_actor_kernels
from kernels.torch_device import DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import PackedSceneAttention, can_use_varlen_attention, varlen_self_attention

from .frozen_weights import FrozenLinear
from .layers import _swiglu, apply_qk_norm, policy_linear, policy_norm, select_rows, sinusoidal_positions


def _mix64(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def draw_key(key: int) -> int:
    """Derive a single 64-bit action sampling key from the decision key."""
    return _mix64((key + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)


def uniform_from_key(key: int) -> float:
    """Map an integer RNG key deterministically to a uniform float in [0, 1)."""
    return (_mix64(key & 0xFFFFFFFFFFFFFFFF) >> 11) * (1.0 / (1 << 53))


def _root_uniforms(keys: Sequence[int], *, uniform_fn: Callable[[int], float] = uniform_from_key) -> NDArray[np.float32]:
    # Store distance from the nearer endpoint in the shared FP32 slab.
    # Tiny upper-tail draws stay distinct instead of rounding to 1. Greedy is -1.
    draws = (uniform_fn(key) for key in keys)
    return np.fromiter((u - 1.0 if 0.5 < u < 1.0 else u for u in draws), dtype=np.float32, count=len(keys))


@dataclass(frozen=True, slots=True)
class RootSampling:
    width: int
    first: int
    gather: NDArray[np.int64] | None
    last: NDArray[np.int64] | None
    uniforms: NDArray[np.float32]
    draws: tuple[torch.Tensor, torch.Tensor] | None = None
    uploaded: DeviceColumns | None = None


def _root_sampling(
    counts: Sequence[int], starts: Sequence[int], sentinel: int, keys: Sequence[int], *,
    uniform_fn: Callable[[int], float] = uniform_from_key,
) -> RootSampling:
    width = max(counts)
    gather = last = None
    if min(counts) != width or any(start != starts[0] + i * width for i, start in enumerate(starts)):
        last = np.asarray(counts, dtype=np.int64) - 1
        columns = np.arange(width, dtype=np.int64)
        gather = np.asarray(starts, dtype=np.int64)[:, None] + columns
        gather[columns > last[:, None]] = sentinel
    return RootSampling(width, starts[0], gather, last, _root_uniforms(keys, uniform_fn=uniform_fn))


@dataclass(frozen=True, slots=True, eq=False)
class PackedActionScores:
    log_probs: torch.Tensor
    context: torch.Tensor
    entropies: torch.Tensor | None
    root_starts: torch.Tensor | None


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicyDecision:
    _packed_log_probs: torch.Tensor
    _root_start: int
    _root_stop: int
    prepared: PreparedRecipeDecision
    _packed_context: torch.Tensor
    _out_start: int
    _out_stop: int
    _packed_keys: torch.Tensor
    _key_start: int
    _key_stop: int
    _packed_root_entropies: torch.Tensor | None = None
    _decision_index: int = 0

    @property
    def root_log_probs(self) -> torch.Tensor:
        return self._packed_log_probs[self._root_start:self._root_stop]

    @property
    def context_tokens(self) -> torch.Tensor:
        return self._packed_context[self._out_start:self._out_stop]

    @property
    def entity_keys(self) -> torch.Tensor:
        return self._packed_keys[self._key_start:self._key_stop]

    @property
    def command_ordinals(self) -> range:
        return range(self._root_stop - self._root_start)


def _apply_logit_softcap(scores: torch.Tensor, cap: float | None) -> torch.Tensor:
    return scores if cap is None else cap * torch.tanh(scores / cap)


def _entropy_from_log_probs(log_probs: torch.Tensor) -> torch.Tensor:
    probs = torch.exp(log_probs)
    zero = torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)
    return -torch.sum(torch.where(probs > 0, probs * log_probs, zero))


def _embedding_rows(table: nn.Embedding, rows: torch.Tensor) -> torch.Tensor:
    # Dense role and control tables have no padding or frequency scaling.
    return table.weight.index_select(0, rows) if rows.is_cuda else table(rows)


def _root_segment_log_softmax(scores: torch.Tensor, owners: torch.Tensor, count: int) -> torch.Tensor:
    maximum = torch.full((count,), -float("inf"), dtype=scores.dtype, device=scores.device)
    maximum.scatter_reduce_(0, owners, scores.detach(), reduce="amax", include_self=True)
    # Keep exactly one unit mass out of each sum. Gather its score with
    # gradients so the winner's derivative also retains the small tail.
    rows = torch.arange(scores.numel(), device=scores.device)
    candidates = torch.where(scores == select_rows(maximum, owners), rows, 0)
    pivot = rows.new_zeros(count).scatter_reduce_(0, owners, candidates, reduce="amax")
    winner = select_rows(pivot, owners)
    # The pivot's own difference is identically zero. Mask its backward
    # path too, avoiding cancellation of two unit gradients in index_add.
    is_winner = rows == winner
    shifted = (scores - select_rows(scores, winner)).masked_fill(is_winner, 0.0)
    tails = torch.zeros_like(maximum)
    tails.index_add_(0, owners, torch.exp(shifted).masked_fill(is_winner, 0.0))
    return shifted - select_rows(torch.log1p(tails), owners)


def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


class CrossActionAttention(nn.Module):
    """1-layer Action Transformer block (QK-Norm self-attention + SwiGLU FFN) across legal actions."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_width = width // heads
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.qkv = FrozenLinear(width, 3 * width, bias=False)
        self.q_norm = nn.RMSNorm(self.head_width, eps=1e-5)
        self.k_norm = nn.RMSNorm(self.head_width, eps=1e-5)
        self.out = FrozenLinear(width, width, bias=False)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)
        self.ffn_in = FrozenLinear(width, 2 * width, bias=False)
        self.ffn_out = FrozenLinear(width, width, bias=False)
        with torch.no_grad():
            self.out.weight.zero_()
            self.ffn_out.weight.zero_()

    def _finish_block(self, stream: torch.Tensor, attended: torch.Tensor, proj_dtype: torch.dtype) -> torch.Tensor:
        h = stream + policy_linear(self.out, attended.to(proj_dtype))
        ffn_h = policy_norm(self.ffn_norm, h)
        proj = policy_linear(self.ffn_in, ffn_h.to(proj_dtype))
        act = _swiglu(proj)
        h = h + policy_linear(self.ffn_out, act)
        return h.float()

    def forward(
        self, hidden: torch.Tensor, *, root_starts: Sequence[int] | NDArray[np.int64], compute_dtype: torch.dtype,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden.shape[0] == 0:
            return hidden.float()
        proj_dtype = compute_dtype if hidden.is_cuda else torch.float32
        stream = hidden.to(proj_dtype)
        normed = policy_norm(self.norm, stream)
        qkv = policy_linear(self.qkv, normed.to(proj_dtype)).reshape(-1, 3, self.heads, self.head_width)
        starts = tuple(root_starts.tolist()) if isinstance(root_starts, np.ndarray) else tuple(int(x) for x in root_starts)
        if cu_seqlens is not None and can_use_varlen_attention(qkv.device, qkv.dtype, self.head_width):
            qkv = apply_qk_norm(qkv, self.q_norm, self.k_norm)
            max_seqlen = max((b - a for a, b in pairwise(starts)), default=0)
            attended = varlen_self_attention(qkv, cu_seqlens, max_seqlen).reshape(-1, self.width)
        else:
            attend = PackedSceneAttention.for_layout(
                starts, head_width=self.head_width, dtype=qkv.dtype, device=qkv.device,
            ).bind()
            attended = attend(qkv, self.q_norm, self.k_norm, inplace=not torch.is_grad_enabled()).reshape(-1, self.width)
        return self._finish_block(stream, attended, proj_dtype)

    def forward_static(
        self, hidden: torch.Tensor, starts: torch.Tensor, *, max_choices: int, compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        """CUDA-Graph-safe segmented self-attention using on-device segment bounds."""
        total_actions = hidden.shape[0]
        if total_actions == 0:
            return hidden.float()
        device = hidden.device
        proj_dtype = compute_dtype if hidden.is_cuda else torch.float32
        stream = hidden.to(proj_dtype)
        normed = policy_norm(self.norm, stream)
        qkv = policy_linear(self.qkv, normed.to(proj_dtype)).reshape(total_actions, 3, self.heads, self.head_width)
        qkv = apply_qk_norm(qkv, self.q_norm, self.k_norm)
        if use_actor_kernels(device) and self.head_width % 8 == 0 and proj_dtype in (torch.bfloat16, torch.float16):
            attended = varlen_self_attention(qkv, starts, max_choices).reshape(total_actions, self.width)
            return self._finish_block(stream, attended, proj_dtype)
        seg_starts = starts[:-1].long()
        seg_lens = (starts[1:] - starts[:-1]).long()
        pos = torch.arange(max_choices, device=device, dtype=torch.long)[None, :]
        valid = pos < seg_lens[:, None]
        local = torch.minimum(pos, (seg_lens - 1).clamp_min(0)[:, None])
        gather_idx = (seg_starts[:, None] + local).clamp(0, total_actions - 1)
        gathered = qkv[gather_idx]  # [B, K, 3, H, D]
        q, k, v = (t.transpose(1, 2) for t in gathered.unbind(2))  # each [B, H, K, D]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        attended = attended.transpose(1, 2).reshape(-1, self.width)
        flat = torch.zeros((total_actions + 1, self.width), dtype=attended.dtype, device=device)
        scatter_idx = torch.where(valid, gather_idx, total_actions).reshape(-1)
        flat.index_copy_(0, scatter_idx, attended)
        return self._finish_block(stream, flat[:total_actions], proj_dtype)


def operand_values(
    kind: str, indices: torch.Tensor, max_operand: int, *, width: int,
    scalar_weight: torch.Tensor, position_weight: torch.Tensor, source: torch.Tensor | None = None,
    roles: torch.Tensor | None = None,
) -> torch.Tensor:
    if kind in ("row", "preview"):
        assert source is not None
        return select_rows(source, indices).float()
    if kind == "scalar":
        scaled = _signed_log1p(indices[:, None].float())
        if scalar_weight.ndim == 2:
            if roles is None:
                raise ValueError("2D role-conditioned scalar_weight requires operand roles")
            return scaled * select_rows(scalar_weight, roles).float()
        return scaled * scalar_weight.float()
    assert kind == "position"
    return (
        sinusoidal_positions(max_operand + 1, width, torch.float32, device=indices.device)[indices]
        * position_weight.float()
    )


def operand_tokens(
    kind: str, roles: torch.Tensor, indices: torch.Tensor, max_operand: int, *,
    role_embeddings: nn.Embedding, width: int, scalar_weight: torch.Tensor, position_weight: torch.Tensor,
    source: torch.Tensor | None = None,
) -> torch.Tensor:
    values = operand_values(
        kind, indices, max_operand, width=width,
        scalar_weight=scalar_weight, position_weight=position_weight, source=source, roles=roles,
    )
    return _embedding_rows(role_embeddings, roles).float() + values


def encode_action_routes(
    routes: ActionRoutes, *, device: torch.device, width: int,
    operation_embeddings: nn.Embedding, role_embeddings: nn.Embedding,
    scalar_weight: torch.Tensor, position_weight: torch.Tensor,
    row_source: torch.Tensor, preview_source: torch.Tensor | None = None,
    uploaded: DeviceColumns | None = None,
) -> torch.Tensor:
    """Encode operations and all role-typed operands in one role lookup and one scatter."""
    active: list[tuple[str, IndexColumn, torch.Tensor | None]] = []
    owner_parts: list[IndexColumn] = []
    role_parts: list[IndexColumn] = []
    value_arrays: list[IndexColumn] = [routes.operations]
    for kind, route, source in (
        ("row", routes.row, row_source),
        ("preview", routes.preview, preview_source),
        ("scalar", routes.scalar, None),
        ("position", routes.position, None),
    ):
        if len(route.owners):
            active.append((kind, route.values, source))
            owner_parts.append(route.owners)
            role_parts.append(route.roles)
            value_arrays.append(route.values)
    if not active:
        op_idx = uploaded[routes.packed] if uploaded else to_device(routes.operations, device, dtype=torch.long)
        return select_rows(operation_embeddings.weight, op_idx).float()
    if routes.packed is not None:
        sizes = [len(values) for values in value_arrays]
        count = sum(sizes[1:])
        packed = uploaded[routes.packed] if uploaded else to_device(routes.packed, device, dtype=torch.long)
        transferred = packed.split((*sizes, count, count))
    else:
        all_owners_np = np.concatenate([np.asarray(part, dtype=np.int64) for part in owner_parts])
        all_roles_np = np.concatenate([np.asarray(part, dtype=np.int64) for part in role_parts])
        transferred = pack_indices_to_device((*value_arrays, all_owners_np, all_roles_np), device, dtype=torch.long)
    roots = select_rows(operation_embeddings.weight, transferred[0]).float()
    all_owners = transferred[-2]
    all_roles = transferred[-1]
    role_slices = all_roles.split([len(raw_vals) for _, raw_vals, _ in active])
    val_tensors = [
        operand_values(
            kind, transferred[1 + idx_i], int(max(raw_vals)) if kind == "position" else 0,
            width=width, scalar_weight=scalar_weight, position_weight=position_weight,
            source=source, roles=role_slices[idx_i],
        )
        for idx_i, (kind, raw_vals, source) in enumerate(active)
    ]
    all_values = val_tensors[0] if len(val_tensors) == 1 else torch.cat(val_tensors, dim=0)
    all_tokens = _embedding_rows(role_embeddings, all_roles).float() + all_values
    return roots.index_add(0, all_owners, all_tokens)


class ActionHead(nn.Module):
    """Interactive action scorer over contextualized scene rows."""

    def __init__(self, width: int, heads: int, *, logit_softcap: float | None = None) -> None:
        super().__init__()
        self.width = width
        self.logit_softcap = logit_softcap
        self.action_norm = nn.RMSNorm(width, eps=1e-5)
        self.scorer_in = FrozenLinear(2 * width, 2 * width, bias=False)
        self.cross_attn = CrossActionAttention(width, heads)
        self.scorer_out = nn.Linear(width, 1)
        with torch.no_grad():
            self.scorer_out.weight.mul_(0.1)
            self.scorer_out.bias.zero_()

    def score_raw(
        self, action_vecs: torch.Tensor, summaries: torch.Tensor,
        *, root_starts: Sequence[int] | NDArray[np.int64], compute_dtype: torch.dtype,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        action_vecs = policy_norm(self.action_norm, action_vecs)
        pair = torch.cat((action_vecs, summaries), dim=-1)
        proj_dtype = compute_dtype if pair.is_cuda else torch.float32
        projected = policy_linear(self.scorer_in, pair.to(proj_dtype))
        hidden = _swiglu(projected)
        hidden = self.cross_attn(
            hidden, root_starts=root_starts, compute_dtype=compute_dtype, cu_seqlens=cu_seqlens,
        )
        raw_scores = F.linear(
            hidden, self.scorer_out.weight.float(), self.scorer_out.bias.float(),
        ).squeeze(-1)
        return _apply_logit_softcap(raw_scores, self.logit_softcap)

    def score_static(
        self, inputs: torch.Tensor, starts: torch.Tensor, *, max_choices: int, compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        action_vecs, summaries = inputs.split(self.width, dim=-1)
        action_vecs = policy_norm(self.action_norm, action_vecs)
        pair = torch.cat((action_vecs, summaries), dim=-1)
        proj_dtype = compute_dtype if pair.is_cuda else torch.float32
        projected = policy_linear(self.scorer_in, pair.to(proj_dtype))
        hidden = _swiglu(projected)
        hidden = self.cross_attn.forward_static(
            hidden, starts, max_choices=max_choices, compute_dtype=compute_dtype,
        )
        raw_scores = F.linear(
            hidden, self.scorer_out.weight.float(), self.scorer_out.bias.float(),
        ).squeeze(-1)
        return _apply_logit_softcap(raw_scores, self.logit_softcap)

    def score_decisions(
        self,
        items: Sequence[PreparedRecipeDecision], *, device: torch.device,
        compute_dtype: torch.dtype, entity_offset: int,
        final_norm: nn.RMSNorm, operation_embeddings: nn.Embedding, role_embeddings: nn.Embedding,
        scalar_weight: torch.Tensor, position_weight: torch.Tensor,
        packed_keys: torch.Tensor, key_spans: Sequence[tuple[int, int]],
        packed_output: torch.Tensor, output_spans: Sequence[tuple[int, int]],
        compute_entropy: bool = False, packed_actions: PackedActionBatch | None = None,
        uploaded: DeviceColumns | None = None,
    ) -> tuple[RecipePolicyDecision, ...]:
        return score_decisions_with_heads(
            self, items, device=device, compute_dtype=compute_dtype, entity_offset=entity_offset,
            final_norm=final_norm, operation_embeddings=operation_embeddings, role_embeddings=role_embeddings,
            scalar_weight=scalar_weight, position_weight=position_weight,
            packed_keys=packed_keys, key_spans=key_spans,
            packed_output=packed_output, output_spans=output_spans,
            compute_entropy=compute_entropy, packed_actions=packed_actions, uploaded=uploaded,
        )

    def score_packed(
        self, packed_actions: PackedActionBatch, *, device: torch.device, compute_dtype: torch.dtype,
        final_norm: nn.RMSNorm, operation_embeddings: nn.Embedding, role_embeddings: nn.Embedding,
        scalar_weight: torch.Tensor, position_weight: torch.Tensor,
        packed_keys: torch.Tensor, packed_output: torch.Tensor,
        compute_entropy: bool, uploaded: DeviceColumns | None,
    ) -> PackedActionScores:
        """Score complete segments in request order, independently of the scene packing order."""
        return score_packed_with_heads(
            self, packed_actions, device=device, compute_dtype=compute_dtype, final_norm=final_norm,
            operation_embeddings=operation_embeddings, role_embeddings=role_embeddings,
            scalar_weight=scalar_weight, position_weight=position_weight,
            packed_keys=packed_keys, packed_output=packed_output,
            compute_entropy=compute_entropy, uploaded=uploaded,
        )


def _finalize_packed_scores(
    scores: torch.Tensor,
    owners: torch.Tensor,
    count: int,
    context_packed: torch.Tensor,
    cu_actions: torch.Tensor | None,
    *,
    device: torch.device,
    compute_entropy: bool,
) -> PackedActionScores:
    packed_log_probs = _root_segment_log_softmax(scores, owners, count)
    packed_entropies: torch.Tensor | None = None
    if compute_entropy:
        root_probs = torch.exp(packed_log_probs)
        zero = torch.zeros((), dtype=torch.float32, device=device)
        neg_p_lp = -torch.where(root_probs > 0, root_probs * packed_log_probs, zero)
        packed_entropies = torch.zeros((count,), dtype=torch.float32, device=device)
        packed_entropies.index_add_(0, owners, neg_p_lp)
    return PackedActionScores(packed_log_probs, context_packed, packed_entropies, cu_actions)


def score_packed_with_heads(
    heads: ActionHead | Mapping[str, ActionHead],
    packed_actions: PackedActionBatch,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    final_norm: nn.RMSNorm,
    operation_embeddings: nn.Embedding,
    role_embeddings: nn.Embedding,
    scalar_weight: torch.Tensor,
    position_weight: torch.Tensor,
    packed_keys: torch.Tensor,
    packed_output: torch.Tensor,
    compute_entropy: bool,
    uploaded: DeviceColumns | None,
    scene_kinds: Sequence[int] | None = None,
) -> PackedActionScores:
    """Score complete segments in request order using either one shared head or 4 scene-routed heads."""
    count = len(packed_actions.root_starts) - 1
    context_packed = policy_norm(final_norm, packed_output.float())
    if uploaded is not None:
        output_starts_t, owners = uploaded[packed_actions.output_starts], uploaded[packed_actions.root_owners]
    else:
        output_starts_t, owners = pack_indices_to_device(
            (packed_actions.output_starts, packed_actions.root_owners), device, dtype=torch.long,
        )
    width = context_packed.shape[-1]
    summaries = select_rows(context_packed, output_starts_t)
    action_vecs = encode_action_routes(
        packed_actions.routes, device=device, width=width,
        operation_embeddings=operation_embeddings, role_embeddings=role_embeddings,
        scalar_weight=scalar_weight, position_weight=position_weight,
        row_source=context_packed, preview_source=packed_keys, uploaded=uploaded,
    )
    action_summaries = select_rows(summaries, owners)
    cu_actions = None if uploaded is None else uploaded[packed_actions.root_starts].to(torch.int32)

    if isinstance(heads, ActionHead):
        scores = heads.score_raw(
            action_vecs, action_summaries,
            root_starts=packed_actions.root_starts, compute_dtype=compute_dtype, cu_seqlens=cu_actions,
        )
    else:
        if scene_kinds is None or len(scene_kinds) != count:
            raise ValueError(f"Scene-routed ActionHeads require {count} scene_kinds")
        total_actions = action_vecs.shape[0]
        if total_actions == 0:
            scores = action_vecs.new_empty((0,), dtype=torch.float32)
        elif packed_actions.scene_buckets:
            scores = action_vecs.new_zeros((total_actions,), dtype=torch.float32)
            for kind, act_idx_arr, sub_starts_arr, sub_starts in packed_actions.scene_buckets:
                head = heads[SCENE_KINDS[kind]]
                if uploaded is not None:
                    act_idx_t = uploaded[act_idx_arr]
                    sub_cu = uploaded[sub_starts_arr].to(torch.int32) if cu_actions is not None else None
                else:
                    act_idx_t = to_device(act_idx_arr, device, dtype=torch.long)
                    sub_cu = to_device(sub_starts_arr, device, dtype=torch.int32) if cu_actions is not None else None
                sub_scores = head.score_raw(
                    select_rows(action_vecs, act_idx_t),
                    select_rows(action_summaries, act_idx_t),
                    root_starts=sub_starts, compute_dtype=compute_dtype, cu_seqlens=sub_cu,
                )
                scores = scores.index_copy(0, act_idx_t, sub_scores)
        else:
            by_kind: dict[int, list[int]] = {}
            for dec_idx, kind in enumerate(scene_kinds):
                by_kind.setdefault(int(kind), []).append(dec_idx)
            if len(by_kind) == 1:
                only_kind = next(iter(by_kind))
                head = heads[SCENE_KINDS[only_kind]]
                scores = head.score_raw(
                    action_vecs, action_summaries,
                    root_starts=packed_actions.root_starts, compute_dtype=compute_dtype, cu_seqlens=cu_actions,
                )
            else:
                root_starts = packed_actions.root_starts
                scores = action_vecs.new_zeros((total_actions,), dtype=torch.float32)
                for kind, dec_indices in by_kind.items():
                    head = heads[SCENE_KINDS[kind]]
                    act_indices: list[int] = []
                    sub_starts_list: list[int] = [0]
                    for dec_idx in dec_indices:
                        s0, s1 = root_starts[dec_idx], root_starts[dec_idx + 1]
                        act_indices.extend(range(s0, s1))
                        sub_starts_list.append(len(act_indices))
                    if not act_indices:
                        continue
                    act_idx_t = to_device(np.asarray(act_indices, dtype=np.int64), device, dtype=torch.long)
                    sub_cu = (
                        to_device(np.asarray(sub_starts_list, dtype=np.int32), device, dtype=torch.int32)
                        if cu_actions is not None else None
                    )
                    sub_scores = head.score_raw(
                        select_rows(action_vecs, act_idx_t),
                        select_rows(action_summaries, act_idx_t),
                        root_starts=sub_starts_list, compute_dtype=compute_dtype, cu_seqlens=sub_cu,
                    )
                    scores = scores.index_copy(0, act_idx_t, sub_scores)
    return _finalize_packed_scores(
        scores, owners, count, context_packed, cu_actions,
        device=device, compute_entropy=compute_entropy,
    )


def score_decisions_with_heads(
    heads: ActionHead | Mapping[str, ActionHead],
    items: Sequence[PreparedRecipeDecision],
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    entity_offset: int,
    final_norm: nn.RMSNorm,
    operation_embeddings: nn.Embedding,
    role_embeddings: nn.Embedding,
    scalar_weight: torch.Tensor,
    position_weight: torch.Tensor,
    packed_keys: torch.Tensor,
    key_spans: Sequence[tuple[int, int]],
    packed_output: torch.Tensor,
    output_spans: Sequence[tuple[int, int]],
    compute_entropy: bool = False,
    packed_actions: PackedActionBatch | None = None,
    uploaded: DeviceColumns | None = None,
) -> tuple[RecipePolicyDecision, ...]:
    if not items:
        return ()
    scene_kinds = None if isinstance(heads, ActionHead) else tuple(item.scene_kind for item in items)
    if packed_actions is None:
        packed_actions = pack_decision_actions(
            items, key_spans, output_spans, entity_offset=entity_offset, scene_kinds=scene_kinds,
        )
        slab = native_slab.pack(device, (
            packed_actions.output_starts, packed_actions.root_owners, packed_actions.root_starts,
            packed_actions.routes.packed, *packed_actions.scene_bucket_columns(),
        ))
        if slab is not None:
            uploaded = slab.transfer.bind(device)
    scores = score_packed_with_heads(
        heads, packed_actions, device=device, compute_dtype=compute_dtype, final_norm=final_norm,
        operation_embeddings=operation_embeddings, role_embeddings=role_embeddings,
        scalar_weight=scalar_weight, position_weight=position_weight,
        packed_keys=packed_keys, packed_output=packed_output,
        compute_entropy=compute_entropy, uploaded=uploaded, scene_kinds=scene_kinds,
    )
    root_starts = packed_actions.root_starts
    return tuple(
        RecipePolicyDecision(
            scores.log_probs, root_starts[i], root_starts[i + 1], item,
            scores.context, out_start, out_stop, packed_keys, key_start, key_stop,
            scores.entropies, i,
        )
        for i, (item, (out_start, out_stop), (key_start, key_stop)) in enumerate(
            zip(items, output_spans, key_spans, strict=True),
        )
    )


@dataclass(slots=True)
class FrozenSceneActionHeads:
    """Contiguous stacked weights for the 4 SCENE_KINDS static ActionHeads (in-place updatable)."""

    width: int
    heads: int
    head_width: int
    logit_softcap: float | None
    action_norm_eps: float
    norm_eps: float
    q_norm_eps: float
    k_norm_eps: float
    ffn_norm_eps: float
    scorer_in_w: torch.Tensor
    qkv_w: torch.Tensor
    out_w: torch.Tensor
    ffn_in_w: torch.Tensor
    ffn_out_w: torch.Tensor
    action_norm_w: torch.Tensor
    norm_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    scorer_out_w: torch.Tensor
    scorer_out_b: torch.Tensor
    active: bool = True

    @classmethod
    def from_heads(
        cls,
        heads: Mapping[str, ActionHead],
        *,
        compute_dtype: torch.dtype,
    ) -> FrozenSceneActionHeads:
        first = heads[SCENE_KINDS[0]]
        width = first.width
        num_heads = first.cross_attn.heads
        head_width = first.cross_attn.head_width
        device = first.scorer_in.weight.device
        num_scenes = len(SCENE_KINDS)
        eps_fallback = torch.finfo(torch.float32).eps
        with torch.inference_mode(False), torch.no_grad():
            instance = cls(
                width=width,
                heads=num_heads,
                head_width=head_width,
                logit_softcap=first.logit_softcap,
                action_norm_eps=eps_fallback if first.action_norm.eps is None else first.action_norm.eps,
                norm_eps=eps_fallback if first.cross_attn.norm.eps is None else first.cross_attn.norm.eps,
                q_norm_eps=eps_fallback if first.cross_attn.q_norm.eps is None else first.cross_attn.q_norm.eps,
                k_norm_eps=eps_fallback if first.cross_attn.k_norm.eps is None else first.cross_attn.k_norm.eps,
                ffn_norm_eps=eps_fallback if first.cross_attn.ffn_norm.eps is None else first.cross_attn.ffn_norm.eps,
                scorer_in_w=torch.empty((num_scenes, 2 * width, 2 * width), dtype=compute_dtype, device=device),
                qkv_w=torch.empty((num_scenes, 3 * width, width), dtype=compute_dtype, device=device),
                out_w=torch.empty((num_scenes, width, width), dtype=compute_dtype, device=device),
                ffn_in_w=torch.empty((num_scenes, 2 * width, width), dtype=compute_dtype, device=device),
                ffn_out_w=torch.empty((num_scenes, width, width), dtype=compute_dtype, device=device),
                action_norm_w=torch.empty((num_scenes, width), dtype=torch.float32, device=device),
                norm_w=torch.empty((num_scenes, width), dtype=torch.float32, device=device),
                ffn_norm_w=torch.empty((num_scenes, width), dtype=torch.float32, device=device),
                q_norm_w=torch.empty((num_scenes, head_width), dtype=torch.float32, device=device),
                k_norm_w=torch.empty((num_scenes, head_width), dtype=torch.float32, device=device),
                scorer_out_w=torch.empty((num_scenes, width), dtype=torch.float32, device=device),
                scorer_out_b=torch.empty((num_scenes,), dtype=torch.float32, device=device),
                active=True,
            )
            instance.refresh_from_heads(heads)
            return instance

    def refresh_from_heads(self, heads: Mapping[str, ActionHead]) -> None:
        """Copy all 4 scene ActionHead weights in-place so captured CUDA Graph pointers stay valid."""
        with torch.inference_mode(False), torch.no_grad():
            for i, name in enumerate(SCENE_KINDS):
                h = heads[name]
                ca = h.cross_attn
                self.scorer_in_w[i].copy_(h.scorer_in.weight.detach())
                self.qkv_w[i].copy_(ca.qkv.weight.detach())
                self.out_w[i].copy_(ca.out.weight.detach())
                self.ffn_in_w[i].copy_(ca.ffn_in.weight.detach())
                self.ffn_out_w[i].copy_(ca.ffn_out.weight.detach())
                assert h.action_norm.weight is not None
                assert ca.norm.weight is not None
                assert ca.ffn_norm.weight is not None
                assert ca.q_norm.weight is not None
                assert ca.k_norm.weight is not None
                self.action_norm_w[i].copy_(h.action_norm.weight.detach())
                self.norm_w[i].copy_(ca.norm.weight.detach())
                self.ffn_norm_w[i].copy_(ca.ffn_norm.weight.detach())
                self.q_norm_w[i].copy_(ca.q_norm.weight.detach())
                self.k_norm_w[i].copy_(ca.k_norm.weight.detach())
                self.scorer_out_w[i].copy_(h.scorer_out.weight.detach().squeeze(0))
                self.scorer_out_b[i].copy_(h.scorer_out.bias.detach().squeeze(0))
            self.active = True


def _score_static_scene_heads_grouped(
    frozen: FrozenSceneActionHeads,
    inputs: torch.Tensor,
    starts: torch.Tensor,
    action_scene_kinds: torch.Tensor,
    *,
    max_choices: int,
) -> torch.Tensor:
    """Single-pass CUDA-Graph-safe ActionHead scoring across all 4 scene kinds."""
    from kernels._triton_actor import grouped_qk_rms_norm_fwd, grouped_rms_norm_fwd
    from kernels._triton_cuda import triton_grouped_linear_by_row, triton_grouped_linear_swiglu_by_row

    total_actions = inputs.shape[0]
    if total_actions == 0:
        return inputs.new_empty((0,), dtype=torch.float32)
    num_scenes = len(SCENE_KINDS)
    width = frozen.width
    action_vecs, summaries = inputs.split(width, dim=-1)
    normed_actions = grouped_rms_norm_fwd(
        action_vecs, frozen.action_norm_w, action_scene_kinds, frozen.action_norm_eps,
        out_dtype=torch.bfloat16,
    )
    pair = torch.cat((normed_actions, summaries.to(torch.bfloat16)), dim=-1)
    stream = triton_grouped_linear_swiglu_by_row(
        pair, frozen.scorer_in_w.mT, action_scene_kinds, num_experts=num_scenes,
    )
    normed = grouped_rms_norm_fwd(
        stream, frozen.norm_w, action_scene_kinds, frozen.norm_eps, out_dtype=torch.bfloat16,
    )
    qkv = triton_grouped_linear_by_row(
        normed, frozen.qkv_w.mT, action_scene_kinds, num_experts=num_scenes,
    ).reshape(total_actions, 3, frozen.heads, frozen.head_width)
    qkv = grouped_qk_rms_norm_fwd(
        qkv, frozen.q_norm_w, frozen.k_norm_w, action_scene_kinds,
        frozen.q_norm_eps, frozen.k_norm_eps, inplace=True,
    )
    attended = varlen_self_attention(qkv, starts, max_choices).reshape(total_actions, width)
    h = stream + triton_grouped_linear_by_row(
        attended, frozen.out_w.mT, action_scene_kinds, num_experts=num_scenes,
    )
    ffn_h = grouped_rms_norm_fwd(
        h, frozen.ffn_norm_w, action_scene_kinds, frozen.ffn_norm_eps, out_dtype=torch.bfloat16,
    )
    act = triton_grouped_linear_swiglu_by_row(
        ffn_h, frozen.ffn_in_w.mT, action_scene_kinds, num_experts=num_scenes,
    )
    h = h + triton_grouped_linear_by_row(
        act, frozen.ffn_out_w.mT, action_scene_kinds, num_experts=num_scenes,
    )
    kinds_l = action_scene_kinds.long()
    raw_scores = (
        (h.float() * frozen.scorer_out_w.index_select(0, kinds_l)).sum(-1)
        + frozen.scorer_out_b.index_select(0, kinds_l)
    )
    return _apply_logit_softcap(raw_scores, frozen.logit_softcap)


def score_static_scene_heads(
    heads: Mapping[str, ActionHead],
    inputs: torch.Tensor,
    starts: torch.Tensor,
    action_scene_kinds: torch.Tensor,
    *,
    max_choices: int,
    compute_dtype: torch.dtype,
    fixed_scene: str | None = None,
    frozen_heads: FrozenSceneActionHeads | None = None,
) -> torch.Tensor:
    """CUDA-Graph-safe static dispatch across the 4 scene ActionHeads.

    Inside a captured CUDA Graph, ``action_scene_kinds`` is an on-device tensor
    whose values change across replays. On CUDA BF16 with ``frozen_heads``, all
    4 scene heads are evaluated in a single grouped pass with 1 varlen attention
    call instead of 4 separate head passes. On CPU, non-BF16, or without
    ``frozen_heads``, falls back to evaluating all 4 heads and gathering.
    When a static frame is known out-of-band to belong to one scene, callers
    may pass ``fixed_scene`` to run only that head with identical output.
    """
    if fixed_scene is not None:
        return heads[fixed_scene].score_static(
            inputs, starts, max_choices=max_choices, compute_dtype=compute_dtype,
        )
    if (
        frozen_heads is not None
        and frozen_heads.active
        and inputs.is_cuda
        and compute_dtype == torch.bfloat16
        and use_actor_kernels(inputs.device)
        and frozen_heads.head_width % 8 == 0
    ):
        return _score_static_scene_heads_grouped(
            frozen_heads, inputs, starts, action_scene_kinds, max_choices=max_choices,
        )
    per_scene = torch.stack(
        [
            heads[name].score_static(inputs, starts, max_choices=max_choices, compute_dtype=compute_dtype)
            for name in SCENE_KINDS
        ],
        dim=0,
    )
    return per_scene.gather(0, action_scene_kinds.long().unsqueeze(0)).squeeze(0)


def sample_roots_arrays(
    states: Sequence[RecipePolicyDecision], keys: Sequence[int], *,
    device: torch.device, prepared: RootSampling | None = None, greedy: bool = False,
    uniform_fn: Callable[[int], float] = uniform_from_key,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized batch-width-invariant root sampling without host synchronization."""
    n_items = len(states)
    if len(keys) != n_items:
        raise ValueError("Expected one RNG key per decision state")
    if not n_items:
        return (
            torch.zeros((0,), dtype=torch.int32, device=device),
            torch.zeros((0,), dtype=torch.float32, device=device),
        )
    packed = states[0]._packed_log_probs
    if prepared is None:
        counts = [len(state.command_ordinals) for state in states]
        if all(state._packed_log_probs is packed for state in states):
            starts = [state._root_start for state in states]
        else:
            packed = torch.cat([state.root_log_probs for state in states], dim=0)
            starts = list(accumulate(counts[:-1], initial=0))
        prepared = _root_sampling(counts, starts, len(packed), keys, uniform_fn=uniform_fn)
    if prepared.draws is not None and not greedy:
        from kernels._triton_actor import sample_roots

        return sample_roots(packed, *prepared.draws, prepared.width)
    max_len = prepared.width
    # The fused upload omits gather/last. Greedy eager still needs both for ragged argmax.
    uploaded = None if prepared.draws is not None else prepared.uploaded
    if prepared.gather is None:
        padded = packed.narrow(0, prepared.first, n_items * max_len).view(n_items, max_len)
        last_valid = None
    elif max_len == 1:
        index = uploaded[prepared.gather] if uploaded else to_device(prepared.gather, device, dtype=torch.long)
        padded = packed[index.reshape(n_items, 1)]
        last_valid = None
    else:
        assert prepared.last is not None
        if uploaded is not None:
            gather_flat, last_valid = uploaded[prepared.gather], uploaded[prepared.last]
        else:
            gather_flat, last_valid = pack_indices_to_device(
                (prepared.gather.reshape(-1), prepared.last), device, dtype=torch.long,
            )
        buf = torch.cat((packed, torch.full((1,), -float("inf"), dtype=torch.float32, device=device)), dim=0)
        padded = buf[gather_flat.reshape(n_items, max_len)]
    if max_len == 1:
        return torch.zeros((n_items,), dtype=torch.int32, device=device), padded[:, 0]
    if greedy:
        indices = padded.argmax(dim=-1)
        return indices.to(torch.int32), padded.gather(1, indices[:, None]).squeeze(1)
    uniforms = uploaded[prepared.uniforms] if uploaded else to_device(prepared.uniforms, device, dtype=torch.float32)
    cdf, thresholds = root_cdf(padded, uniforms)
    # Count entries before the first strict hit. Roundoff can leave no hit.
    indices = (cdf <= thresholds[:, None]).sum(dim=-1)
    indices = indices.clamp_max_(max_len - 1) if last_valid is None else torch.minimum(indices, last_valid)
    return indices, padded.gather(1, indices[:, None]).squeeze(1)

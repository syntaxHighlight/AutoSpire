"""Shared scene-conditioned action encoding, cross-action attention, scoring, and root sampling."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.representation.packing import PackedActionBatch, pack_decision_actions, pack_slab
from autospire.representation.recipe_steps import ActionRoutes, PreparedRecipeDecision
from autospire.representation.routes import IndexColumn
from autospire.representation.scene_schema import SCENE_KINDS
from kernels.actor import root_cdf, use_actor_kernels
from kernels.torch_device import DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import PackedSceneAttention, can_use_varlen_attention, varlen_self_attention
from kernels.v4_ops import fused_residual_norm, liger_swiglu

from .frozen_weights import (
    ComputeBinding,
    ComputeBuffer,
    FrozenLinear,
    clear_compute_weights,
    publish_compute_weights,
)
from .layers import apply_qk_norm, policy_linear, policy_norm, select_rows, sinusoidal_positions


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
    tail_barrier: torch.Tensor | None = None
    raw_max_gap: torch.Tensor | None = None
    softcap_sat: torch.Tensor | None = None
    dead_option: torch.Tensor | None = None
    strat_multi_mask: torch.Tensor | None = None
    neutral_log_probs: torch.Tensor | None = None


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


def _centered_segment_softcap(
    scores: torch.Tensor,
    owners: torch.Tensor,
    count: int,
    caps: torch.Tensor | float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Center scores within each legal distribution before applying per-item softcap.

    Returns ``(capped, centered)`` in FP32. Zero host sync and CUDA-Graph-safe.
    """
    ones = torch.ones_like(scores)
    seg_sum = torch.zeros((count,), dtype=scores.dtype, device=scores.device)
    seg_cnt = torch.zeros((count,), dtype=scores.dtype, device=scores.device)
    seg_sum.index_add_(0, owners, scores)
    seg_cnt.index_add_(0, owners, ones)
    seg_mean = seg_sum / seg_cnt.clamp_min(1.0)
    centered = scores - select_rows(seg_mean, owners)
    if caps is None:
        return centered, centered
    if isinstance(caps, (int, float)):
        return (float(caps) * torch.tanh(centered / float(caps)) if caps > 0 else centered), centered
    safe_caps = caps.clamp_min(1e-6)
    capped = torch.where(caps > 0.0, safe_caps * torch.tanh(centered / safe_caps), centered)
    return capped, centered


def _apply_style_exploration_conditional(
    conditional_logp: torch.Tensor,
    groups: torch.Tensor,
    group_count: int,
    safe_kinds: torch.Tensor,
    action_styles: torch.Tensor,
    temperatures: torch.Tensor,
    uniform_mix: torch.Tensor,
) -> torch.Tensor:
    """Apply style-conditioned temperature & uniform floor inside strategic multi-option groups.

    Strictly a no-op for neutral style (``style_id == 0``), combat actions (``scene_kind == 0``),
    or singleton groups (``group_size <= 1``). Same transform runs on Actor & Learner so PPO
    ratios remain ~1 at identical weights.
    """
    ones = torch.ones_like(conditional_logp)
    group_sizes = torch.zeros((group_count,), dtype=conditional_logp.dtype, device=conditional_logp.device)
    group_sizes.index_add_(0, groups, ones)
    m_i = select_rows(group_sizes, groups).clamp_min(1.0)

    safe_styles = action_styles.clamp(0, len(temperatures) - 1).long()
    temps = select_rows(temperatures, safe_styles)
    eps = select_rows(uniform_mix, safe_styles)
    active = (safe_kinds > 0) & (action_styles > 0) & (m_i >= 2.0)

    eff_temp = torch.where(active, temps.clamp_min(1e-3), ones)
    scaled_lp = _root_segment_log_softmax(conditional_logp / eff_temp, groups, group_count)

    eff_eps = torch.where(active, eps.clamp(0.0, 0.999), torch.zeros_like(eps))
    log_keep = torch.log((1.0 - eff_eps).clamp_min(1e-12)) + scaled_lp
    log_uni = torch.log(eff_eps.clamp_min(1e-30)) - torch.log(m_i)
    mixed = torch.where(eff_eps > 0.0, torch.logaddexp(log_keep, log_uni), scaled_lp)
    return torch.where(active, mixed, conditional_logp)


def _compute_tail_barrier_and_diagnostics(
    raw_leaf: torch.Tensor,
    centered_leaf: torch.Tensor,
    conditional_logp: torch.Tensor,
    groups: torch.Tensor,
    group_count: int,
    safe_kinds: torch.Tensor,
    owners: torch.Tensor,
    decision_count: int,
    caps: torch.Tensor | float | None,
    tail_uniform_mass: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-decision truncated within-group log-barrier L_tail, health diagnostics, and valid mask."""
    device = raw_leaf.device
    ones = torch.ones_like(conditional_logp)
    group_sizes = torch.zeros((group_count,), dtype=conditional_logp.dtype, device=device)
    group_sizes.index_add_(0, groups, ones)
    m_i = select_rows(group_sizes, groups).clamp_min(1.0)

    # Non-combat multi-option groups (card_select / map / meta with >= 2 options in the group).
    strat_multi = (safe_kinds > 0) & (m_i >= 2.0)
    log_thresh = math.log(max(tail_uniform_mass, 1e-8)) - torch.log(m_i)
    violation = F.relu(log_thresh - conditional_logp) / m_i
    weighted_violation = torch.where(strat_multi, violation, torch.zeros_like(violation))

    # Average barrier across active multi-option groups within each decision.
    group_active = torch.zeros((group_count,), dtype=torch.float32, device=device)
    group_active.scatter_reduce_(0, groups, strat_multi.float(), reduce="amax", include_self=True)
    group_owner = torch.zeros((group_count,), dtype=owners.dtype, device=device)
    group_owner.scatter_reduce_(0, groups, owners, reduce="amax", include_self=True)
    active_groups_per_dec = torch.zeros((decision_count,), dtype=torch.float32, device=device)
    active_groups_per_dec.index_add_(0, group_owner, group_active)

    tail_barrier = torch.zeros((decision_count,), dtype=torch.float32, device=device)
    tail_barrier.index_add_(0, owners, weighted_violation)
    tail_barrier = tail_barrier / active_groups_per_dec.clamp_min(1.0)

    with torch.no_grad():
        # Within-group raw leaf max gap across strategic multi-option groups (avoids cross-group offset skew).
        raw_d = raw_leaf.detach()
        grp_max = torch.full((group_count,), -float("inf"), dtype=torch.float32, device=device)
        grp_min = torch.full((group_count,), float("inf"), dtype=torch.float32, device=device)
        grp_max.scatter_reduce_(0, groups, raw_d, reduce="amax", include_self=True)
        grp_min.scatter_reduce_(0, groups, raw_d, reduce="amin", include_self=True)
        grp_gap = torch.where(
            (group_active > 0.5) & torch.isfinite(grp_max) & torch.isfinite(grp_min),
            (grp_max - grp_min).clamp_min(0.0),
            torch.zeros_like(grp_max),
        )
        raw_max_gap = torch.zeros((decision_count,), dtype=torch.float32, device=device)
        raw_max_gap.scatter_reduce_(0, group_owner, grp_gap, reduce="amax", include_self=True)

        # Strategic multi-option action count & decision mask (excludes singleton-only strategic decisions).
        strat_multi_f = strat_multi.float()
        strat_multi_cnt = torch.zeros((decision_count,), dtype=torch.float32, device=device)
        strat_multi_cnt.index_add_(0, owners, strat_multi_f)
        has_strat_multi = (strat_multi_cnt > 0.0).float()

        # Softcap saturation fraction over strategic multi-option actions (|centered| > 1.5 * cap).
        if caps is None:
            sat_flag = torch.zeros_like(centered_leaf)
        elif isinstance(caps, (int, float)):
            sat_flag = (
                (strat_multi & (centered_leaf.detach().abs() > 1.5 * float(caps))).float()
                if caps > 0 else torch.zeros_like(centered_leaf)
            )
        else:
            sat_flag = (strat_multi & (caps > 0.0) & (centered_leaf.detach().abs() > 1.5 * caps)).float()
        softcap_sat = torch.zeros((decision_count,), dtype=torch.float32, device=device)
        softcap_sat.index_add_(0, owners, sat_flag)
        softcap_sat = torch.where(strat_multi_cnt > 0.0, softcap_sat / strat_multi_cnt.clamp_min(1.0), torch.zeros_like(softcap_sat))

        # Dead option fraction in strategic multi-option groups (cond prob < 1e-4).
        dead_flag = (strat_multi & (conditional_logp.detach() < math.log(1e-4))).float()
        dead_option = torch.zeros((decision_count,), dtype=torch.float32, device=device)
        dead_option.index_add_(0, owners, dead_flag)
        dead_option = torch.where(strat_multi_cnt > 0.0, dead_option / strat_multi_cnt.clamp_min(1.0), torch.zeros_like(dead_option))

    return tail_barrier, raw_max_gap, softcap_sat, dead_option, has_strat_multi


def _embedding_rows(table: nn.Embedding, rows: torch.Tensor) -> torch.Tensor:
    # Dense role and control tables have no padding or frequency scaling.
    return table.weight.index_select(0, rows) if rows.is_cuda else table(rows)


def _scene_film_rows(table: torch.Tensor, kinds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if table.dtype == torch.bfloat16 and table.requires_grad:
        # Thousands of actions share just four rows. Gather both halves together
        # so backward accumulates once in FP32 before rounding the table gradient.
        rows = select_rows(table.float(), kinds).to(table.dtype)
        scale, shift = rows.chunk(2, dim=-1)
        return scale, shift
    scale, shift = table.chunk(2, dim=-1)
    return select_rows(scale, kinds), select_rows(shift, kinds)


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
        self.qkv = FrozenLinear(width, 3 * width, bias=False, cuda_only=True)
        self.q_norm = nn.RMSNorm(self.head_width, eps=1e-5)
        self.k_norm = nn.RMSNorm(self.head_width, eps=1e-5)
        self.out = FrozenLinear(width, width, bias=False, cuda_only=True)
        self.ffn_norm = nn.RMSNorm(width, eps=1e-5)
        self.ffn_in = FrozenLinear(width, 2 * width, bias=False, cuda_only=True)
        self.ffn_out = FrozenLinear(width, width, bias=False, cuda_only=True)
        with torch.no_grad():
            self.out.weight.zero_()
            self.ffn_out.weight.zero_()

    def _finish_block(self, stream: torch.Tensor, attended: torch.Tensor, proj_dtype: torch.dtype) -> torch.Tensor:
        out_delta = policy_linear(self.out, attended if attended.dtype == proj_dtype else attended.to(proj_dtype))
        h, ffn_h = fused_residual_norm(stream, out_delta, self.ffn_norm)
        proj = policy_linear(self.ffn_in, ffn_h if ffn_h.dtype == proj_dtype else ffn_h.to(proj_dtype))
        act = liger_swiglu(proj)
        h = h + policy_linear(self.ffn_out, act)
        return h.float()

    def forward(
        self, hidden: torch.Tensor, *, root_starts: Sequence[int] | NDArray[np.int64], compute_dtype: torch.dtype,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden.shape[0] == 0:
            return hidden.float()
        proj_dtype = compute_dtype if hidden.is_cuda else torch.float32
        stream = hidden if hidden.dtype == proj_dtype else hidden.to(proj_dtype)
        normed = policy_norm(self.norm, stream, out_dtype=proj_dtype)
        qkv = policy_linear(self.qkv, normed).reshape(-1, 3, self.heads, self.head_width)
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
        stream = hidden if hidden.dtype == proj_dtype else hidden.to(proj_dtype)
        normed = policy_norm(self.norm, stream, out_dtype=proj_dtype)
        qkv = policy_linear(self.qkv, normed).reshape(total_actions, 3, self.heads, self.head_width)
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
        if roles is None:
            raise ValueError("2D role-conditioned scalar_weight requires operand roles")
        return scaled * select_rows(scalar_weight, roles).float()
    assert kind == "position"
    return (
        sinusoidal_positions(max_operand + 1, width, torch.float32, device=indices.device)[indices]
        * position_weight.float()
    )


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
    """Independent category and conditional scores with V7 per-scene softcaps, strategy adapters, and style FiLM."""

    scene_softcaps: torch.Tensor
    _style_temps: torch.Tensor
    _style_eps: torch.Tensor

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        num_scenes: int = len(SCENE_KINDS),
        logit_softcap: float | None = None,
        scene_logit_softcaps: Mapping[str, float] | None = None,
        group_logit_softcap: float | None = None,
        num_characters: int = 0,
        strategy_adapter_rank: int = 0,
        exploration_styles: int = 1,
    ) -> None:
        super().__init__()
        self.width = width
        self.num_scenes = num_scenes
        self.logit_softcap = logit_softcap
        self.group_logit_softcap = group_logit_softcap if group_logit_softcap is not None else logit_softcap
        self.num_characters = max(0, int(num_characters))
        self.strategy_adapter_rank = max(0, int(strategy_adapter_rank))
        self.exploration_styles = max(1, int(exploration_styles))

        caps = [
            float(
                scene_logit_softcaps[name]
                if scene_logit_softcaps is not None and name in scene_logit_softcaps
                else (logit_softcap if logit_softcap is not None else 0.0)
            )
            for name in SCENE_KINDS[:num_scenes]
        ]
        self._has_scene_softcaps = any(c > 0.0 for c in caps)
        self.register_buffer("scene_softcaps", torch.tensor(caps, dtype=torch.float32), persistent=False)
        self.register_buffer("_style_temps", torch.ones((self.exploration_styles,), dtype=torch.float32), persistent=False)
        self.register_buffer("_style_eps", torch.zeros((self.exploration_styles,), dtype=torch.float32), persistent=False)

        self.action_norm = nn.RMSNorm(width, eps=1e-5)
        self.scorer_in = FrozenLinear(2 * width, 2 * width, bias=False, cuda_only=True)
        self.scene_embed = nn.Embedding(num_scenes, width)
        self.scene_film = FrozenLinear(width, 2 * width, bias=False, cuda_only=True)
        self.cross_attn = CrossActionAttention(width, heads)
        self.cross_attn2 = CrossActionAttention(width, heads)
        self.group_pool_w = nn.Parameter(torch.zeros((num_scenes, width)))
        self.group_attn = CrossActionAttention(width, heads)
        self.group_scorer_out_w = nn.Parameter(torch.empty((num_scenes, width)))
        self.group_scorer_out_b = nn.Parameter(torch.zeros((num_scenes,)))
        self.scorer_out_w = nn.Parameter(torch.empty((num_scenes, width)))
        self.scorer_out_b = nn.Parameter(torch.zeros((num_scenes,)))
        self._scene_embed_buf = ComputeBuffer()

        # V7 Character x Strategic-Scene low-rank residual adapter (zero-init up/score => identity at start).
        if self.strategy_adapter_rank > 0 and self.num_characters > 0:
            num_strat_scenes = max(1, num_scenes - 1)
            slots = self.num_characters * num_strat_scenes
            self.strategy_adapter_down: nn.Parameter | None = nn.Parameter(
                torch.empty((slots, self.strategy_adapter_rank, width)),
            )
            self.strategy_adapter_up: nn.Parameter | None = nn.Parameter(
                torch.zeros((slots, self.strategy_adapter_rank, width)),
            )
            self.strategy_adapter_score: nn.Parameter | None = nn.Parameter(
                torch.zeros((slots, width)),
            )
            with torch.no_grad():
                nn.init.normal_(self.strategy_adapter_down, std=width**-0.5)
        else:
            self.register_parameter("strategy_adapter_down", None)
            self.register_parameter("strategy_adapter_up", None)
            self.register_parameter("strategy_adapter_score", None)

        # V7 Episode-level exploration style FiLM (normal embed + zero FiLM => identity at cold start with live grads).
        if self.exploration_styles > 1:
            self.style_embed: nn.Embedding | None = nn.Embedding(self.exploration_styles, width)
            self.style_film: FrozenLinear | None = FrozenLinear(width, 2 * width, bias=False, cuda_only=True)
            self._style_embed_buf: ComputeBuffer | None = ComputeBuffer()
            with torch.no_grad():
                nn.init.normal_(self.style_embed.weight, std=width**-0.5)
                self.style_film.weight.zero_()
        else:
            self.style_embed = None
            self.style_film = None
            self._style_embed_buf = None

        with torch.no_grad():
            nn.init.normal_(self.scene_embed.weight, std=width**-0.5)
            # Zero-init FiLM gives an exact identity modulation (scale=0, shift=0) at cold start.
            self.scene_film.weight.zero_()
            for weight in (self.scorer_out_w, self.group_scorer_out_w):
                nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
                weight.mul_(0.1)

    def configure_exploration_sampling(
        self, temperatures: Sequence[float], uniform_mix: Sequence[float],
    ) -> None:
        """Bind per-style sampling temperatures & uniform floor (style 0 forced neutral)."""
        n = self.exploration_styles
        temps = [1.0] * n
        eps = [0.0] * n
        for i in range(1, min(n, len(temperatures))):
            temps[i] = float(temperatures[i])
        for i in range(1, min(n, len(uniform_mix))):
            eps[i] = float(uniform_mix[i])
        self._style_temps.copy_(torch.tensor(temps, dtype=torch.float32, device=self._style_temps.device))
        self._style_eps.copy_(torch.tensor(eps, dtype=torch.float32, device=self._style_eps.device))

    @torch.no_grad()
    def shrink_and_perturb_character_adapter(
        self, character_index: int, rho: float, *, generator: torch.Generator | None = None,
    ) -> bool:
        """Softly shrink & perturb ONLY one character's strategic adapter slots (zero impact on combat/others)."""
        if self.strategy_adapter_down is None or self.strategy_adapter_up is None or self.strategy_adapter_score is None:
            return False
        if not 0 <= character_index < self.num_characters:
            raise ValueError(f"character_index {character_index} out of range 0..{self.num_characters - 1}")
        num_strat = max(1, self.num_scenes - 1)
        lo = character_index * num_strat
        hi = lo + num_strat
        keep = 1.0 - float(rho)
        noise = torch.randn(
            self.strategy_adapter_down[lo:hi].shape,
            dtype=self.strategy_adapter_down.dtype,
            device=self.strategy_adapter_down.device,
            generator=generator,
        ) * (self.width**-0.5)
        self.strategy_adapter_down[lo:hi].mul_(keep).add_(noise, alpha=float(rho))
        self.strategy_adapter_up[lo:hi].mul_(keep)
        self.strategy_adapter_score[lo:hi].mul_(keep)
        return True

    def character_adapter_slot_range(self, character_index: int) -> tuple[int, int]:
        num_strat = max(1, self.num_scenes - 1)
        lo = character_index * num_strat
        return lo, lo + num_strat

    def _compute_bindings(self) -> tuple[ComputeBinding, ...]:
        bindings: list[ComputeBinding] = [
            ComputeBinding(self._scene_embed_buf, self.scene_embed.weight, cuda_only=True),
        ]
        if self._style_embed_buf is not None and self.style_embed is not None:
            bindings.append(ComputeBinding(self._style_embed_buf, self.style_embed.weight, cuda_only=True))
        return tuple(bindings)

    def publish_compute_weights(self, dtype: torch.dtype, *, check_versions: bool = False) -> None:
        publish_compute_weights(self, dtype, check_versions=check_versions, include_cuda_only=True)

    def clear_compute_weights(self, *, release: bool = False) -> None:
        clear_compute_weights(self, release=release)

    def _prepare_hidden(
        self,
        action_vecs: torch.Tensor,
        summaries: torch.Tensor,
        action_scene_kinds: torch.Tensor,
        *,
        compute_dtype: torch.dtype,
        action_styles: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proj_dtype = compute_dtype if action_vecs.is_cuda else torch.float32
        normed_actions = policy_norm(self.action_norm, action_vecs, out_dtype=proj_dtype)
        sum_proj = summaries if summaries.dtype == proj_dtype else summaries.to(proj_dtype)
        pair = torch.cat((normed_actions, sum_proj), dim=-1)
        hidden = liger_swiglu(policy_linear(self.scorer_in, pair))

        # Actor static buckets fill inactive tail slots with -1; clamp_min(0) keeps table lookups safe.
        safe_kinds = action_scene_kinds.clamp_min(0).long()
        emb_in = self._scene_embed_buf.get(self.scene_embed.weight, proj_dtype)
        film_table = policy_linear(self.scene_film, emb_in)
        scale, shift = _scene_film_rows(film_table, safe_kinds)
        hidden = hidden * (1.0 + scale) + shift

        if action_styles is not None and self.style_embed is not None and self.style_film is not None and self._style_embed_buf is not None:
            safe_styles = action_styles.clamp(0, self.exploration_styles - 1).long()
            st_in = self._style_embed_buf.get(self.style_embed.weight, proj_dtype)
            st_film = policy_linear(self.style_film, st_in)
            st_scale, st_shift = _scene_film_rows(st_film, safe_styles)
            non_neutral = (action_styles > 0).to(hidden.dtype)[:, None]
            hidden = hidden * (1.0 + st_scale * non_neutral) + st_shift * non_neutral

        return hidden, safe_kinds

    def _apply_strategy_adapter(
        self,
        hidden: torch.Tensor,
        safe_kinds: torch.Tensor,
        action_char_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply zero-initialized (character, strategic-scene) low-rank residual + direct score residual."""
        if (
            action_char_ids is None
            or self.strategy_adapter_down is None
            or self.strategy_adapter_up is None
            or self.strategy_adapter_score is None
        ):
            return hidden, None
        num_strat = max(1, self.num_scenes - 1)
        active = (safe_kinds > 0) & (action_char_ids >= 0) & (action_char_ids < self.num_characters)
        slots = (
            action_char_ids.clamp(0, self.num_characters - 1).long() * num_strat
            + (safe_kinds - 1).clamp(0, num_strat - 1).long()
        )
        h_fp32 = hidden.float()
        n_rows, width = h_fp32.shape
        num_slots, rank, _ = self.strategy_adapter_down.shape
        # Zero-materialization low-rank projection: 2 dense GEMMs over [N, S*R] (~9 MiB vs 2+ GiB),
        # CUDA-Graph-safe (fixed static shapes, zero host sync).
        all_mid = F.linear(
            h_fp32, self.strategy_adapter_down.float().reshape(num_slots * rank, width),
        ).view(n_rows, num_slots, rank)
        row_idx = torch.arange(n_rows, device=h_fp32.device)
        mask_f = active.float()
        mid = F.silu(all_mid[row_idx, slots]) * mask_f[:, None]
        sparse_mid = torch.zeros((n_rows, num_slots, rank), dtype=h_fp32.dtype, device=h_fp32.device)
        sparse_mid[row_idx, slots] = mid
        delta = torch.matmul(
            sparse_mid.reshape(n_rows, num_slots * rank),
            self.strategy_adapter_up.float().reshape(num_slots * rank, width),
        )
        adapted = (h_fp32 + delta).to(hidden.dtype)
        w_score = select_rows(self.strategy_adapter_score.float(), slots)
        score_delta = (adapted.float() * w_score).sum(dim=-1) * mask_f
        return adapted, score_delta

    def _raw_scores(
        self, hidden: torch.Tensor, kinds: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
    ) -> torch.Tensor:
        return (hidden.float() * select_rows(weight, kinds)).sum(dim=-1) + select_rows(bias, kinds)

    def _leaf_caps(self, kinds: torch.Tensor) -> torch.Tensor | None:
        if self._has_scene_softcaps:
            return select_rows(self.scene_softcaps, kinds)
        return None

    def _pool_groups(
        self, hidden: torch.Tensor, kinds: torch.Tensor, groups: torch.Tensor, count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Each group belongs to one decision and therefore has a single scene kind.
        group_kinds = kinds.new_zeros(count).scatter_reduce_(0, groups, kinds, reduce="amax")
        # Learned attention pooling: starts exact-uniform when group_pool_w == 0 and
        # sharpens onto the strongest candidate(s) within each action category.
        pool_scores = (hidden.float() * select_rows(self.group_pool_w, kinds)).sum(dim=-1)
        weights = torch.exp(_root_segment_log_softmax(pool_scores, groups, count))
        pooled = hidden.new_zeros((count, hidden.shape[-1])).index_add_(
            0, groups, hidden * weights[:, None].to(hidden.dtype),
        )
        return pooled, group_kinds

    def _joint_log_probs_detailed(
        self,
        hidden: torch.Tensor,
        kinds: torch.Tensor,
        groups: torch.Tensor,
        pooled: torch.Tensor,
        group_kinds: torch.Tensor,
        group_starts: torch.Tensor,
        *,
        action_char_ids: torch.Tensor | None = None,
        action_styles: torch.Tensor | None = None,
        apply_style_exploration: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        adapted_hidden, score_delta = self._apply_strategy_adapter(hidden, kinds, action_char_ids)
        raw_leaf = self._raw_scores(adapted_hidden, kinds, self.scorer_out_w, self.scorer_out_b)
        if score_delta is not None:
            raw_leaf = raw_leaf + score_delta
        raw_group = self._raw_scores(pooled, group_kinds, self.group_scorer_out_w, self.group_scorer_out_b)

        rows = torch.arange(len(pooled), dtype=group_starts.dtype, device=pooled.device)
        group_owners = torch.searchsorted(group_starts[1:], rows, right=True)
        group_logits, _ = _centered_segment_softcap(
            raw_group, group_owners, len(group_starts), self.group_logit_softcap,
        )
        leaf_caps = self._leaf_caps(kinds)
        leaf_logits, centered_leaf = _centered_segment_softcap(raw_leaf, groups, len(pooled), leaf_caps)

        group_logp = _root_segment_log_softmax(group_logits, group_owners, len(group_starts))
        cond_logp = _root_segment_log_softmax(leaf_logits, groups, len(pooled))
        if apply_style_exploration and action_styles is not None and self.exploration_styles > 1:
            eff_cond_logp = _apply_style_exploration_conditional(
                cond_logp, groups, len(pooled), kinds, action_styles, self._style_temps, self._style_eps,
            )
        else:
            eff_cond_logp = cond_logp
        joint = select_rows(group_logp, groups) + eff_cond_logp
        return joint, raw_leaf, centered_leaf, cond_logp, leaf_caps

    def score(
        self,
        action_vecs: torch.Tensor,
        summaries: torch.Tensor,
        action_scene_kinds: torch.Tensor,
        *,
        root_starts: Sequence[int] | NDArray[np.int64],
        action_groups: torch.Tensor,
        group_starts: Sequence[int],
        compute_dtype: torch.dtype,
        cu_seqlens: torch.Tensor | None = None,
        cu_groups: torch.Tensor | None = None,
        action_char_ids: torch.Tensor | None = None,
        action_styles: torch.Tensor | None = None,
        apply_style_exploration: bool = True,
    ) -> torch.Tensor:
        joint, _, _, _, _ = self.score_with_details(
            action_vecs,
            summaries,
            action_scene_kinds,
            root_starts=root_starts,
            action_groups=action_groups,
            group_starts=group_starts,
            compute_dtype=compute_dtype,
            cu_seqlens=cu_seqlens,
            cu_groups=cu_groups,
            action_char_ids=action_char_ids,
            action_styles=action_styles,
            apply_style_exploration=apply_style_exploration,
        )
        return joint

    def score_with_details(
        self,
        action_vecs: torch.Tensor,
        summaries: torch.Tensor,
        action_scene_kinds: torch.Tensor,
        *,
        root_starts: Sequence[int] | NDArray[np.int64],
        action_groups: torch.Tensor,
        group_starts: Sequence[int],
        compute_dtype: torch.dtype,
        cu_seqlens: torch.Tensor | None = None,
        cu_groups: torch.Tensor | None = None,
        action_char_ids: torch.Tensor | None = None,
        action_styles: torch.Tensor | None = None,
        apply_style_exploration: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if action_vecs.shape[0] == 0:
            empty = action_vecs.new_empty((0,), dtype=torch.float32)
            return empty, empty, empty, empty, None
        hidden, safe_kinds = self._prepare_hidden(
            action_vecs, summaries, action_scene_kinds,
            compute_dtype=compute_dtype, action_styles=action_styles,
        )
        hidden = self.cross_attn(
            hidden, root_starts=root_starts, compute_dtype=compute_dtype, cu_seqlens=cu_seqlens,
        )
        hidden = self.cross_attn2(
            hidden, root_starts=root_starts, compute_dtype=compute_dtype, cu_seqlens=cu_seqlens,
        )
        groups = action_groups.long()
        pooled, group_kinds = self._pool_groups(hidden, safe_kinds, groups, int(group_starts[-1]))
        if cu_groups is None:
            cu_groups = to_device(group_starts, hidden.device, dtype=torch.int32)
        pooled = self.group_attn(
            pooled, root_starts=group_starts, compute_dtype=compute_dtype, cu_seqlens=cu_groups,
        )
        return self._joint_log_probs_detailed(
            hidden, safe_kinds, groups, pooled, group_kinds, cu_groups,
            action_char_ids=action_char_ids, action_styles=action_styles,
            apply_style_exploration=apply_style_exploration,
        )

    def score_static(
        self,
        inputs: torch.Tensor,
        starts: torch.Tensor,
        action_scene_kinds: torch.Tensor,
        *,
        action_groups: torch.Tensor,
        group_starts: torch.Tensor,
        max_choices: int,
        compute_dtype: torch.dtype,
        action_char_ids: torch.Tensor | None = None,
        action_styles: torch.Tensor | None = None,
        apply_style_exploration: bool = True,
    ) -> torch.Tensor:
        if inputs.shape[0] == 0:
            return inputs.new_empty((0,), dtype=torch.float32)
        action_vecs, summaries = inputs.split(self.width, dim=-1)
        hidden, safe_kinds = self._prepare_hidden(
            action_vecs, summaries, action_scene_kinds,
            compute_dtype=compute_dtype, action_styles=action_styles,
        )
        hidden = self.cross_attn.forward_static(
            hidden, starts, max_choices=max_choices, compute_dtype=compute_dtype,
        )
        hidden = self.cross_attn2.forward_static(
            hidden, starts, max_choices=max_choices, compute_dtype=compute_dtype,
        )
        # At most one group per action. If there are unused action slots,
        # the last group slot is necessarily unused and can absorb them.
        # Clear uninitialized varlen tail bytes before pooling and group attention.
        unused = action_groups < 0
        hidden = hidden.masked_fill(unused[:, None], 0.0)
        groups = action_groups.masked_fill(unused, len(hidden) - 1).long()
        pooled, group_kinds = self._pool_groups(hidden, safe_kinds, groups, len(hidden))
        pooled = self.group_attn.forward_static(
            pooled, group_starts, max_choices=max_choices, compute_dtype=compute_dtype,
        )
        logp, _, _, _, _ = self._joint_log_probs_detailed(
            hidden, safe_kinds, groups, pooled, group_kinds, group_starts,
            action_char_ids=action_char_ids, action_styles=action_styles,
            apply_style_exploration=apply_style_exploration,
        )
        return logp.masked_fill(unused, 0.0)


def _finalize_packed_scores(
    packed_log_probs: torch.Tensor,
    owners: torch.Tensor,
    count: int,
    context_packed: torch.Tensor,
    cu_actions: torch.Tensor | None,
    *,
    device: torch.device,
    compute_entropy: bool,
    tail_barrier: torch.Tensor | None = None,
    raw_max_gap: torch.Tensor | None = None,
    softcap_sat: torch.Tensor | None = None,
    dead_option: torch.Tensor | None = None,
    strat_multi_mask: torch.Tensor | None = None,
    neutral_log_probs: torch.Tensor | None = None,
) -> PackedActionScores:
    packed_entropies: torch.Tensor | None = None
    if compute_entropy:
        root_probs = torch.exp(packed_log_probs)
        zero = torch.zeros((), dtype=torch.float32, device=device)
        neg_p_lp = -torch.where(root_probs > 0, root_probs * packed_log_probs, zero)
        packed_entropies = torch.zeros((count,), dtype=torch.float32, device=device)
        packed_entropies.index_add_(0, owners, neg_p_lp)
    return PackedActionScores(
        packed_log_probs,
        context_packed,
        packed_entropies,
        cu_actions,
        tail_barrier=tail_barrier,
        raw_max_gap=raw_max_gap,
        softcap_sat=softcap_sat,
        dead_option=dead_option,
        strat_multi_mask=strat_multi_mask,
        neutral_log_probs=neutral_log_probs,
    )


def score_packed_actions(
    head: ActionHead,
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
    scene_kinds: Sequence[int],
    character_ids: Sequence[int] | None = None,
    exploration_styles: Sequence[int] | None = None,
    compute_tail_barrier: bool = False,
    tail_uniform_mass: float = 0.02,
    compute_neutral_log_probs: bool = False,
) -> PackedActionScores:
    """Score complete segments in request order using the shared scene-conditioned ActionHead."""
    count = len(packed_actions.root_starts) - 1
    if len(scene_kinds) != count:
        raise ValueError(f"ActionHead requires {count} scene_kinds, got {len(scene_kinds)}")
    context_packed = policy_norm(final_norm, packed_output.float())
    if uploaded is not None:
        output_starts_t = uploaded[packed_actions.output_starts]
        owners = uploaded[packed_actions.root_owners]
        groups = uploaded[packed_actions.action_groups]
        cu_groups = uploaded[packed_actions.group_starts].to(torch.int32)
    else:
        output_starts_t, owners, groups = pack_indices_to_device(
            (packed_actions.output_starts, packed_actions.root_owners, packed_actions.action_groups),
            device, dtype=torch.long,
        )
        cu_groups = None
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

    if packed_actions.action_scene_kinds is not None:
        action_scene_kinds_t = (
            uploaded[packed_actions.action_scene_kinds]
            if uploaded is not None
            else to_device(packed_actions.action_scene_kinds, device, dtype=torch.long)
        )
    else:
        counts = np.diff(np.asarray(packed_actions.root_starts, dtype=np.int64))
        expanded = np.repeat(np.asarray(scene_kinds, dtype=np.int32), counts)
        action_scene_kinds_t = to_device(expanded, device, dtype=torch.long)

    action_char_ids_t: torch.Tensor | None = None
    if character_ids is not None and head.strategy_adapter_down is not None:
        counts = np.diff(np.asarray(packed_actions.root_starts, dtype=np.int64))
        expanded_chars = np.repeat(np.asarray(character_ids, dtype=np.int64), counts)
        action_char_ids_t = to_device(expanded_chars, device, dtype=torch.long)

    action_styles_t: torch.Tensor | None = None
    has_non_neutral = False
    if exploration_styles is not None and head.exploration_styles > 1:
        has_non_neutral = any(int(s) > 0 for s in exploration_styles)
        if has_non_neutral:
            counts = np.diff(np.asarray(packed_actions.root_starts, dtype=np.int64))
            expanded_styles = np.repeat(np.asarray(exploration_styles, dtype=np.int64), counts)
            action_styles_t = to_device(expanded_styles, device, dtype=torch.long)

    log_probs, raw_leaf, centered_leaf, cond_logp, leaf_caps = head.score_with_details(
        action_vecs,
        action_summaries,
        action_scene_kinds_t,
        root_starts=packed_actions.root_starts,
        action_groups=groups,
        group_starts=packed_actions.group_starts,
        cu_groups=cu_groups,
        compute_dtype=compute_dtype,
        cu_seqlens=cu_actions,
        action_char_ids=action_char_ids_t,
        action_styles=action_styles_t,
        apply_style_exploration=True,
    )

    tail_barrier = raw_max_gap = softcap_sat = dead_option = strat_multi_mask = None
    if compute_tail_barrier and log_probs.numel() > 0:
        tail_barrier, raw_max_gap, softcap_sat, dead_option, strat_multi_mask = _compute_tail_barrier_and_diagnostics(
            raw_leaf,
            centered_leaf,
            cond_logp,
            groups.long(),
            int(packed_actions.group_starts[-1]),
            action_scene_kinds_t.clamp_min(0).long(),
            owners.long(),
            count,
            leaf_caps,
            tail_uniform_mass,
        )

    neutral_log_probs: torch.Tensor | None = None
    if compute_neutral_log_probs and has_non_neutral:
        neutral_log_probs = head.score(
            action_vecs,
            action_summaries,
            action_scene_kinds_t,
            root_starts=packed_actions.root_starts,
            action_groups=groups,
            group_starts=packed_actions.group_starts,
            cu_groups=cu_groups,
            compute_dtype=compute_dtype,
            cu_seqlens=cu_actions,
            action_char_ids=action_char_ids_t,
            action_styles=None,
            apply_style_exploration=False,
        )

    return _finalize_packed_scores(
        log_probs, owners, count, context_packed, cu_actions,
        device=device, compute_entropy=compute_entropy,
        tail_barrier=tail_barrier,
        raw_max_gap=raw_max_gap,
        softcap_sat=softcap_sat,
        dead_option=dead_option,
        strat_multi_mask=strat_multi_mask,
        neutral_log_probs=neutral_log_probs,
    )


def score_decisions(
    head: ActionHead,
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
    character_ids: Sequence[int] | None = None,
    exploration_styles: Sequence[int] | None = None,
) -> tuple[RecipePolicyDecision, ...]:
    if not items:
        return ()
    scene_kinds = tuple(item.scene_kind for item in items)
    if packed_actions is None:
        packed_actions = pack_decision_actions(
            items, key_spans, output_spans, entity_offset=entity_offset, scene_kinds=scene_kinds,
        )
        slab = pack_slab(device, (
            packed_actions.output_starts,
            packed_actions.root_owners,
            packed_actions.root_starts,
            packed_actions.routes.packed,
            packed_actions.action_scene_kinds,
            packed_actions.action_groups,
            packed_actions.group_starts,
        ))
        if slab is not None:
            uploaded = slab.transfer.bind(device)
    scores = score_packed_actions(
        head, packed_actions, device=device, compute_dtype=compute_dtype, final_norm=final_norm,
        operation_embeddings=operation_embeddings, role_embeddings=role_embeddings,
        scalar_weight=scalar_weight, position_weight=position_weight,
        packed_keys=packed_keys, packed_output=packed_output,
        compute_entropy=compute_entropy, uploaded=uploaded, scene_kinds=scene_kinds,
        character_ids=character_ids, exploration_styles=exploration_styles,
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
    counts = [len(state.command_ordinals) for state in states]
    if all(state._packed_log_probs is packed for state in states):
        starts = [state._root_start for state in states]
    else:
        packed = torch.cat([state.root_log_probs for state in states], dim=0)
        starts = list(accumulate(counts[:-1], initial=0))
    if prepared is None:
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


_STATE_MAX_FORK_PROB = 1.0 - 1e-4


def sample_counterfactual_alternatives(
    log_probs: torch.Tensor,
    starts: torch.Tensor,
    primary_ordinals: torch.Tensor,
    draws: torch.Tensor,
    *,
    max_choices: int,
    alt_uniforms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a distinct counterfactual action a1 ~ pi(. | a != a0) and policy entropy without extra forward passes.

    Uses FP64 strict CDF arithmetic matching ``static_sample_roots`` (signed uniforms
    ``u < 0 -> u + 1.0``, no tail clamping). Eligibility ``has_alt`` is strictly
    state-level (``seg_lens >= 2`` and ``max_a pi(a | s) <= 1 - 1e-4``) so ex-ante
    triggering never depends on which primary action ``a0`` was sampled.

    Returns ``(alt_ordinals, alt_logps, entropies)`` where ``alt_logps`` stores the
    *unmasked* policy log-probability ``log pi(a1 | s)`` so PPO ratios stay exact, and
    ineligible / padded decisions emit ``alt_ordinal = -1``.
    """
    device = log_probs.device
    batch = int(starts.shape[0]) - 1
    if batch <= 0 or max_choices <= 0:
        empty_i = torch.empty((0,), dtype=torch.int32, device=device)
        empty_f = torch.empty((0,), dtype=torch.float32, device=device)
        return empty_i, empty_f, empty_f

    seg_starts = starts[:-1].long()
    seg_lens = (starts[1:] - starts[:-1]).long()
    pos = torch.arange(max_choices, device=device, dtype=torch.long)[None, :]
    valid = pos < seg_lens[:, None]
    total_actions = int(log_probs.shape[0])
    safe_idx = (seg_starts[:, None] + pos).clamp(0, max(0, total_actions - 1))
    padded = torch.where(valid, log_probs.float()[safe_idx], torch.full((1,), -float("inf"), device=device))

    # Match _static_sample_roots: exp in FP32 promoted to FP64 for exact CDF accumulation.
    probs_f64 = torch.where(valid, padded.exp().to(torch.float64), torch.zeros(1, dtype=torch.float64, device=device))
    total_f64 = probs_f64.sum(dim=-1)
    safe_lp = torch.where(probs_f64 > 0.0, padded.to(torch.float64), torch.zeros(1, dtype=torch.float64, device=device))
    entropies = (-(probs_f64 * safe_lp).sum(dim=-1)).clamp_min(0.0).to(torch.float32)

    if max_choices == 1:
        return (
            torch.full((batch,), -1, dtype=torch.int32, device=device),
            torch.zeros((batch,), dtype=torch.float32, device=device),
            entropies,
        )

    # Strictly state-level forkability: independent of which primary action a0 was drawn.
    max_prob = probs_f64.max(dim=-1).values
    state_forkable = (
        (seg_lens >= 2)
        & (total_f64 > 0.0)
        & torch.isfinite(total_f64)
        & ((max_prob / total_f64.clamp_min(1e-30)) <= _STATE_MAX_FORK_PROB)
    )

    safe_primary = primary_ordinals.long().clamp(0, max_choices - 1)
    if alt_uniforms is None:
        # Conditional residual U_alt = (U * total - F(a0 - 1)) / p(a0) in FP64 matches static_sample_roots.
        cdf_full = probs_f64.cumsum(dim=-1)
        prev_cdf = torch.cat((torch.zeros((batch, 1), dtype=torch.float64, device=device), cdf_full[:, :-1]), dim=1)
        u_raw = draws.to(torch.float64)
        u_f64 = torch.where(u_raw < 0.0, u_raw + 1.0, u_raw).clamp(0.0, 1.0)
        threshold = u_f64 * total_f64
        p0 = probs_f64.gather(1, safe_primary[:, None]).squeeze(1).clamp_min(1e-30)
        f_prev = prev_cdf.gather(1, safe_primary[:, None]).squeeze(1)
        u_alt = ((threshold - f_prev) / p0).clamp(0.0, 1.0)
    else:
        u_raw = alt_uniforms.to(torch.float64)
        u_alt = torch.where(u_raw < 0.0, u_raw + 1.0, u_raw).clamp(0.0, 1.0)

    alt_mask = valid & (pos != safe_primary[:, None]) & (probs_f64 > 0.0)
    alt_probs = torch.where(alt_mask, probs_f64, torch.zeros_like(probs_f64))
    alt_sum = alt_probs.sum(dim=-1)
    has_alt = state_forkable & (alt_sum > 0.0)
    alt_threshold = u_alt * alt_sum
    alt_cdf = alt_probs.cumsum(dim=-1)
    last_alt = torch.where(alt_mask, pos, torch.full_like(pos, -1)).max(dim=-1).values.clamp_min(0)
    # Count alternative entries with cumulative mass <= alt_threshold (exact FP64 CDF inversion).
    alt_idx = (alt_cdf <= alt_threshold[:, None]).sum(dim=-1).clamp_max(max_choices - 1)
    alt_idx = torch.minimum(alt_idx, last_alt)
    # If alt_idx landed on primary (possible when primary is sandwiched and has 0 mass in alt_probs),
    # step forward to the next valid alternative slot or clamp to last_alt.
    next_alt = torch.where(alt_mask & (pos > safe_primary[:, None]), pos, torch.full_like(pos, max_choices)).min(dim=-1).values
    alt_idx = torch.where(
        alt_idx == safe_primary,
        torch.where(next_alt < max_choices, next_alt, last_alt),
        alt_idx,
    )
    alt_logps = padded.gather(1, alt_idx[:, None]).squeeze(1)
    alt_ordinals = torch.where(has_alt, alt_idx.to(torch.int32), torch.full((batch,), -1, dtype=torch.int32, device=device))
    alt_logps = torch.where(has_alt, alt_logps, torch.zeros_like(alt_logps))
    return alt_ordinals, alt_logps, entropies

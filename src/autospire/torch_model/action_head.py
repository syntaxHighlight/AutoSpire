"""V8 fixed-width rectangular `[B, K_max]` ActionHead with standard SDPA, dense group pooling, and zero scatter-add."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_schema import (
    OPERATIONS,
    SCENE_KINDS,
    V8_ACTION_MAX_GROUPS,
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
)
from kernels.nn_ops import relu_squared
from kernels.token_action_ops import fused_action_refs, sample_dense_actions

if TYPE_CHECKING:
    from autospire.representation.v8_packing import ActionBucketPlan

from .frozen_weights import (
    ComputeBinding,
    ComputeBuffer,
    FrozenLinear,
)
from .layers import policy_linear, policy_norm


def _mix64(value: int) -> int:
    z = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def draw_key(key: int) -> int:
    """Derive a single 64-bit action sampling key from the decision key."""
    return _mix64((key + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)


def branch_draw_key(key: int, branch: int) -> int:
    """Derive an independent 64-bit RNG key for K-way branch `branch` (matches Rust `branch_draw_key`)."""
    if branch < 0:
        raise ValueError(f"branch must be nonnegative, got {branch}")
    masked = key & 0xFFFFFFFFFFFFFFFF
    if branch == 0:
        return masked
    salt = (branch * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    return _mix64(masked ^ salt)


def uniform_from_key(key: int) -> float:
    """Map an integer RNG key deterministically to a uniform float in [0, 1)."""
    return (_mix64(key & 0xFFFFFFFFFFFFFFFF) >> 11) * (1.0 / (1 << 53))


def root_uniforms(
    keys: Sequence[int], *, uniform_fn: Callable[[int], float] = uniform_from_key,
) -> NDArray[np.float32]:
    # Store distance from the nearer endpoint in FP32 so upper-tail draws never round to 1.0. Greedy is -1.0.
    draws = (uniform_fn(key) for key in keys)
    return np.fromiter((u - 1.0 if 0.5 < u < 1.0 else u for u in draws), dtype=np.float32, count=len(keys))


def branch_draw_uniforms(
    keys: Sequence[int],
    max_branches: int,
    *,
    greedy: bool = False,
    uniform_fn: Callable[[int], float] = uniform_from_key,
) -> NDArray[np.float32]:
    """Generate C-contiguous `[len(keys), max_branches]` float32 uniforms matching Rust `pack_static_v8_into`."""
    if max_branches < 1:
        raise ValueError(f"max_branches must be >= 1, got {max_branches}")
    n = len(keys)
    out = np.empty((n, max_branches), dtype=np.float32)
    if n == 0:
        return out
    if greedy:
        out.fill(-1.0)
        return out
    for i, key in enumerate(keys):
        u0_raw = uniform_fn(branch_draw_key(key, 0))
        u0 = np.float32(u0_raw - 1.0 if 0.5 < u0_raw < 1.0 else u0_raw)
        out[i, 0] = u0
        if u0 < -0.5:
            out[i, 1:] = -1.0
        else:
            for m in range(1, max_branches):
                um_raw = uniform_fn(branch_draw_key(key, m))
                out[i, m] = np.float32(um_raw - 1.0 if 0.5 < um_raw < 1.0 else um_raw)
    return out


@dataclass(frozen=True, slots=True, eq=False)
class DenseActionScores:
    """Outputs of V8 dense `[B, K_max]` hierarchical ActionHead (padded log_probs = `-inf`)."""

    log_probs: torch.Tensor
    context: torch.Tensor
    entropies: torch.Tensor | None
    choice_counts: torch.Tensor
    tail_barrier: torch.Tensor | None = None
    raw_max_gap: torch.Tensor | None = None
    softcap_sat: torch.Tensor | None = None
    dead_option: torch.Tensor | None = None
    strat_multi_mask: torch.Tensor | None = None


@dataclass(frozen=True, slots=True, eq=False)
class RecipePolicyDecision:
    """Single-decision view returned by eager / live-play `SamplingPolicy.decisions()`."""

    _log_probs: torch.Tensor
    _action_count: int
    prepared: PreparedRecipeDecision | None
    _packed_context: torch.Tensor
    _out_start: int
    _out_stop: int
    _entropy: torch.Tensor | None = None
    _decision_index: int = 0

    @property
    def root_log_probs(self) -> torch.Tensor:
        return self._log_probs[: self._action_count]

    @property
    def context_tokens(self) -> torch.Tensor:
        return self._packed_context[self._out_start : self._out_stop]

    @property
    def command_ordinals(self) -> range:
        return range(self._action_count)


class DenseActionAttention(nn.Module):
    """Standard batched QK-Norm Transformer block using `F.scaled_dot_product_attention` on `[B, L, D]`."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"Action attention width {width} must be divisible by heads {heads}")
        self.num_heads = heads
        self.head_width = width // heads
        self.norm1 = nn.RMSNorm(width, eps=1e-5)
        self.qkv_proj = FrozenLinear(width, 3 * width, bias=False, cuda_only=True)
        self.out_proj = FrozenLinear(width, width, bias=False, cuda_only=True)
        self.q_norm = nn.RMSNorm(self.head_width, eps=1e-5)
        self.k_norm = nn.RMSNorm(self.head_width, eps=1e-5)
        self.norm2 = nn.RMSNorm(width, eps=1e-5)
        self.ffn_in = FrozenLinear(width, 2 * width, bias=False, cuda_only=True)
        self.ffn_out = FrozenLinear(2 * width, width, bias=False, cuda_only=True)
        with torch.no_grad():
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.ffn_out.weight)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        bsz, seq_len, width = hidden.shape
        if bsz == 0 or seq_len == 0:
            return hidden
        proj_dtype = compute_dtype if hidden.is_cuda else torch.float32
        normed = policy_norm(self.norm1, hidden, out_dtype=proj_dtype)
        qkv = policy_linear(self.qkv_proj, normed).view(bsz, seq_len, 3, self.num_heads, self.head_width)
        q, k, v = qkv.unbind(dim=2)
        q = policy_norm(self.q_norm, q, out_dtype=proj_dtype).transpose(1, 2)
        k = policy_norm(self.k_norm, k, out_dtype=proj_dtype).transpose(1, 2)
        v = v.transpose(1, 2)

        # Ensure slot 0 is always attendable so all-padded rows never produce NaN in SDPA backward.
        col0 = torch.arange(seq_len, device=hidden.device) == 0
        safe_mask = valid_mask | col0[None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask[:, None, None, :])
        attended = attended.transpose(1, 2).reshape(bsz, seq_len, width)
        attn_out = policy_linear(self.out_proj, attended)
        hidden = hidden + (attn_out if attn_out.dtype == hidden.dtype else attn_out.to(hidden.dtype))

        ffn_in = policy_norm(self.norm2, hidden, out_dtype=proj_dtype)
        ffn_mid = relu_squared(policy_linear(self.ffn_in, ffn_in))
        ffn_out = policy_linear(self.ffn_out, ffn_mid)
        hidden = hidden + (ffn_out if ffn_out.dtype == hidden.dtype else ffn_out.to(hidden.dtype))
        return hidden * valid_mask.to(hidden.dtype).unsqueeze(-1)


class ActionHead(nn.Module):
    """V8 dense `[B, K_max]` hierarchical action head (zero ragged scatter-add, identical in Actor & Learner)."""

    scene_softcaps: torch.Tensor

    def __init__(
        self,
        width: int,
        heads: int,
        *,
        num_operations: int = len(OPERATIONS),
        num_scenes: int = len(SCENE_KINDS),
        logit_softcap: float | None = None,
        scene_logit_softcaps: Mapping[str, float] | None = None,
        group_logit_softcap: float | None = None,
    ) -> None:
        super().__init__()
        self.width = width
        self.num_scenes = num_scenes
        self.logit_softcap = logit_softcap
        self.group_logit_softcap = logit_softcap if group_logit_softcap is None else group_logit_softcap
        caps = [0.0 if logit_softcap is None else float(logit_softcap)] * num_scenes
        if scene_logit_softcaps is not None:
            for idx, name in enumerate(SCENE_KINDS):
                if name in scene_logit_softcaps:
                    caps[idx] = float(scene_logit_softcaps[name])
        self.register_buffer("scene_softcaps", torch.tensor(caps, dtype=torch.float32), persistent=False)
        self._has_scene_softcaps = any(c > 0.0 for c in caps)

        # Action descriptor encoder: op + 3 fixed backbone refs (source/target/map_node) + 15 dense scalars.
        scale = width**-0.5
        self.operation_embeddings = nn.Embedding(num_operations, width)
        self.ref_role_embeddings = nn.Embedding(V8_ACTION_REF_SLOTS, width)
        self.scalar_proj = FrozenLinear(V8_ACTION_SCALAR_DIM, width, bias=False, cuda_only=True)
        with torch.no_grad():
            nn.init.normal_(self.operation_embeddings.weight, std=scale)
            nn.init.normal_(self.ref_role_embeddings.weight, std=scale)

        self.action_norm = nn.RMSNorm(width, eps=1e-5)
        self.scorer_in = FrozenLinear(2 * width, width, bias=False, cuda_only=True)
        self.scene_embed = nn.Embedding(num_scenes, width)
        self.scene_film = FrozenLinear(width, 2 * width, bias=False, cuda_only=True)
        self.cross_attn = DenseActionAttention(width, heads)
        self.cross_attn2 = DenseActionAttention(width, heads)
        self.group_pool_w = nn.Parameter(torch.zeros((num_scenes, width)))
        self.group_attn = DenseActionAttention(width, heads)
        self.group_scorer_out_w = nn.Parameter(torch.empty((num_scenes, width)))
        self.group_scorer_out_b = nn.Parameter(torch.zeros((num_scenes,)))
        self.scorer_out_w = nn.Parameter(torch.empty((num_scenes, width)))
        self.scorer_out_b = nn.Parameter(torch.zeros((num_scenes,)))
        self._scene_embed_buf = ComputeBuffer()

        with torch.no_grad():
            nn.init.normal_(self.scene_embed.weight, std=scale)
            self.scene_film.weight.zero_()
            for weight in (self.scorer_out_w, self.group_scorer_out_w):
                nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
                weight.mul_(0.1)

    def _compute_bindings(self) -> tuple[ComputeBinding, ...]:
        return (ComputeBinding(self._scene_embed_buf, self.scene_embed.weight, cuda_only=True),)

    def preview_subnode_wiring(self) -> tuple[set[str], set[str], list[tuple[str, str]]] | None:
        """Declare parallel descriptor encoder + Scene FiLM submodule topology for architecture preview."""
        present = {name for name, _ in self.named_children()}
        entries = {"operation_embeddings", "ref_role_embeddings", "scalar_proj", "scene_embed"} & present
        exits = {"group_attn"} & present
        edges = [
            (a, b)
            for a, b in (
                ("operation_embeddings", "action_norm"),
                ("ref_role_embeddings", "action_norm"),
                ("scalar_proj", "action_norm"),
                ("action_norm", "scorer_in"),
                ("scene_embed", "scene_film"),
                ("scorer_in", "cross_attn"),
                ("scene_film", "cross_attn"),
                ("cross_attn", "cross_attn2"),
                ("cross_attn2", "group_attn"),
            )
            if a in present and b in present
        ]
        return (entries, exits, edges) if (entries and exits and edges) else None

    def score_dense(
        self,
        context: torch.Tensor,
        *,
        action_ops: torch.Tensor,
        action_groups: torch.Tensor,
        action_refs: torch.Tensor,
        action_scalars: torch.Tensor,
        decision_scene_kinds: torch.Tensor,
        summary_indices: torch.Tensor,
        compute_dtype: torch.dtype,
        compute_entropy: bool = True,
        compute_tail_barrier: bool = False,
        tail_uniform_mass: float = 0.02,
        g_max: int = V8_ACTION_MAX_GROUPS,
    ) -> DenseActionScores:
        """Score `[B, K_max]` actions with hierarchical group/leaf distributions in one unified dense pass."""
        bsz, k_max = action_ops.shape
        device = context.device
        if bsz == 0 or k_max == 0:
            empty_2d = torch.empty((bsz, k_max), dtype=torch.float32, device=device)
            empty_1d = torch.empty((bsz,), dtype=torch.float32, device=device)
            return DenseActionScores(
                empty_2d, context, empty_1d if compute_entropy else None,
                torch.zeros((bsz,), dtype=torch.int32, device=device),
            )

        proj_dtype = compute_dtype if context.is_cuda else torch.float32
        valid_mask = action_groups >= 0  # [B, K_max]
        valid_f = valid_mask.float()
        choice_counts = valid_mask.sum(dim=-1, dtype=torch.int32)

        # 1. Action vector encoding in FP32: op + 3 fixed entity refs + 15 dense scalars.
        # Under torch.compile, F.embedding backward triggers Inductor atomic_add storms on padding row 0.
        # Use a masked one-hot GEMM for the tiny op table and a masked Triton gather/scatter custom_op
        # for the 3 entity ref slots (zero graph breaks, skips `< 0` slots in both fwd & bwd).
        op_w = self.operation_embeddings.weight
        if action_ops.is_cuda and torch.is_grad_enabled() and op_w.requires_grad:
            op_oh = F.one_hot(action_ops.clamp_min(0).long(), num_classes=op_w.shape[0]).to(proj_dtype)
            op_oh = op_oh * valid_mask.to(proj_dtype).unsqueeze(-1)
            op_vec = (op_oh.reshape(-1, op_w.shape[0]) @ op_w.to(proj_dtype)).reshape(bsz, k_max, self.width).float()
        else:
            op_vec = self.operation_embeddings(action_ops.clamp_min(0).long()).float()

        ref_vec = fused_action_refs(context, action_refs, self.ref_role_embeddings.weight)

        scalar_in = action_scalars.to(proj_dtype)
        scalar_vec = policy_linear(self.scalar_proj, scalar_in).float()
        action_vecs = (op_vec + ref_vec + scalar_vec) * valid_f.unsqueeze(-1)

        # 2. Hidden projection + per-decision scene FiLM.
        normed_actions = policy_norm(self.action_norm, action_vecs, out_dtype=proj_dtype)
        summaries = F.embedding(summary_indices.long(), context).to(proj_dtype).unsqueeze(1).expand(bsz, k_max, self.width)
        pair = torch.cat((normed_actions, summaries), dim=-1)
        hidden = relu_squared(policy_linear(self.scorer_in, pair))

        scene_l = decision_scene_kinds.clamp(0, self.num_scenes - 1).long()
        emb_in = self._scene_embed_buf.get(self.scene_embed.weight, proj_dtype)
        film_table = policy_linear(self.scene_film, emb_in)
        if film_table.dtype == torch.bfloat16 and film_table.requires_grad:
            film_rows = film_table.float().index_select(0, scene_l).to(film_table.dtype)
        else:
            film_rows = film_table.index_select(0, scene_l)
        scale_f, shift_f = film_rows.chunk(2, dim=-1)
        hidden = (hidden * (1.0 + scale_f.unsqueeze(1)) + shift_f.unsqueeze(1)) * valid_mask.to(hidden.dtype).unsqueeze(-1)

        # 3. 2-layer standard SDPA cross-action attention.
        hidden = self.cross_attn(hidden, valid_mask, compute_dtype=compute_dtype)
        hidden = self.cross_attn2(hidden, valid_mask, compute_dtype=compute_dtype)

        # 4. Dense group pooling over g_max (<= V8_ACTION_MAX_GROUPS) + standard SDPA group attention.
        g_ids = torch.arange(g_max, device=device, dtype=action_groups.dtype)
        g_mask = (action_groups.unsqueeze(1) == g_ids[None, :, None]) & valid_mask.unsqueeze(1)  # [B, G, K]
        g_mask_f = g_mask.float()
        g_cnt = g_mask_f.sum(dim=-1)  # [B, G]
        g_valid = g_cnt > 0.0  # [B, G]

        pool_w = self.group_pool_w.index_select(0, scene_l).unsqueeze(1)  # [B, 1, D]
        pool_scores = (hidden.float() * pool_w).sum(dim=-1)  # [B, K]
        col0 = torch.arange(k_max, device=device) == 0
        safe_g_mask = g_mask | (~g_valid.unsqueeze(-1) & col0[None, None, :])
        g_pool_logits = pool_scores.unsqueeze(1).masked_fill(~safe_g_mask, -float("inf"))
        g_pool_weights = torch.softmax(g_pool_logits, dim=-1) * g_mask_f  # [B, G, K]
        pooled = torch.bmm(g_pool_weights.to(hidden.dtype), hidden)  # [B, G, D]
        pooled = self.group_attn(pooled, g_valid, compute_dtype=compute_dtype)

        # 5. Dense FP32 hierarchical scoring + centered softcaps + standard F.log_softmax.
        g_out_w = self.group_scorer_out_w.index_select(0, scene_l).unsqueeze(1)  # [B, 1, D]
        g_out_b = self.group_scorer_out_b.index_select(0, scene_l).unsqueeze(1)  # [B, 1]
        raw_group = (pooled.float() * g_out_w).sum(dim=-1) + g_out_b  # [B, G]

        g_valid_f = g_valid.float()
        g_mean = (raw_group * g_valid_f).sum(dim=-1, keepdim=True) / g_valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        g_centered = raw_group - g_mean
        if self.group_logit_softcap is not None and self.group_logit_softcap > 0.0:
            g_cap = float(self.group_logit_softcap)
            g_logits = g_cap * torch.tanh(g_centered / g_cap)
        else:
            g_logits = g_centered
        g_col0 = torch.arange(g_max, device=device) == 0
        safe_g_valid = g_valid | g_col0[None, :]
        group_logp = F.log_softmax(g_logits.masked_fill(~safe_g_valid, -float("inf")), dim=-1)  # [B, G]

        l_out_w = self.scorer_out_w.index_select(0, scene_l).unsqueeze(1)  # [B, 1, D]
        l_out_b = self.scorer_out_b.index_select(0, scene_l).unsqueeze(1)  # [B, 1]
        raw_leaf = (hidden.float() * l_out_w).sum(dim=-1) + l_out_b  # [B, K]

        l_raw_3d = raw_leaf.unsqueeze(1)  # [B, 1, K]
        g_cnt_3d = g_cnt.unsqueeze(-1).clamp_min(1.0)  # [B, G, 1]
        l_mean = (l_raw_3d * g_mask_f).sum(dim=-1, keepdim=True) / g_cnt_3d  # [B, G, 1]
        l_centered = l_raw_3d - l_mean  # [B, G, K]
        if self._has_scene_softcaps:
            l_caps = self.scene_softcaps.index_select(0, scene_l).view(bsz, 1, 1)
            l_logits = torch.where(l_caps > 0.0, l_caps * torch.tanh(l_centered / l_caps.clamp_min(1e-6)), l_centered)
        else:
            l_caps = None
            l_logits = l_centered
        cond_logp_3d = F.log_softmax(l_logits.masked_fill(~safe_g_mask, -float("inf")), dim=-1)  # [B, G, K]

        safe_g_idx = action_groups.clamp(0, g_max - 1).long()  # [B, K]
        action_g_logp = group_logp.gather(1, safe_g_idx)  # [B, K]
        action_cond_logp = cond_logp_3d.gather(1, safe_g_idx.unsqueeze(1)).squeeze(1)  # [B, K]
        joint_logp = torch.where(
            valid_mask,
            action_g_logp + action_cond_logp,
            torch.full_like(action_g_logp, -float("inf")),
        )

        entropies: torch.Tensor | None = None
        if compute_entropy:
            safe_lp = torch.where(valid_mask, joint_logp, torch.zeros_like(joint_logp))
            probs = torch.where(valid_mask, safe_lp.clamp_max(0.0).exp(), torch.zeros_like(safe_lp))
            entropies = (-(probs * safe_lp).sum(dim=-1)).clamp_min(0.0)

        tail_barrier = raw_max_gap = softcap_sat = dead_option = strat_multi_mask = None
        if compute_tail_barrier:
            is_strat = (scene_l > 0).unsqueeze(1)  # [B, 1]
            strat_multi_g = is_strat & (g_cnt >= 2.0)  # [B, G]
            strat_multi_g_f = strat_multi_g.float()
            strat_multi_action = strat_multi_g.unsqueeze(-1) & g_mask  # [B, G, K]
            strat_multi_action_f = strat_multi_action.float()

            log_thresh = math.log(max(tail_uniform_mass, 1e-8)) - torch.log(g_cnt_3d)
            safe_cond = torch.where(g_mask, cond_logp_3d, torch.zeros_like(cond_logp_3d))
            viol = F.relu(log_thresh - safe_cond) * strat_multi_action_f
            per_g_viol = viol.sum(dim=-1) / g_cnt.clamp_min(1.0)
            active_g_cnt = strat_multi_g_f.sum(dim=-1)
            tail_barrier = (per_g_viol * strat_multi_g_f).sum(dim=-1) / active_g_cnt.clamp_min(1.0)

            with torch.no_grad():
                strat_multi_mask = (active_g_cnt > 0.0).float()
                raw_d = l_raw_3d.detach()
                g_max_raw = raw_d.masked_fill(~g_mask, -float("inf")).max(dim=-1).values
                g_min_raw = raw_d.masked_fill(~g_mask, float("inf")).min(dim=-1).values
                g_gap = torch.where(strat_multi_g, (g_max_raw - g_min_raw).clamp_min(0.0), torch.zeros_like(g_max_raw))
                raw_max_gap = g_gap.max(dim=-1).values

                act_cnt = strat_multi_action_f.sum(dim=(1, 2))
                if l_caps is not None:
                    sat_flag = (strat_multi_action & (l_caps > 0.0) & (l_centered.detach().abs() > 1.5 * l_caps)).float()
                else:
                    sat_flag = torch.zeros_like(strat_multi_action_f)
                softcap_sat = torch.where(act_cnt > 0.0, sat_flag.sum(dim=(1, 2)) / act_cnt.clamp_min(1.0), torch.zeros_like(act_cnt))

                dead_flag = (strat_multi_action & (safe_cond.detach() < math.log(1e-4))).float()
                dead_option = torch.where(act_cnt > 0.0, dead_flag.sum(dim=(1, 2)) / act_cnt.clamp_min(1.0), torch.zeros_like(act_cnt))

        return DenseActionScores(
            log_probs=joint_logp,
            context=context,
            entropies=entropies,
            choice_counts=choice_counts,
            tail_barrier=tail_barrier,
            raw_max_gap=raw_max_gap,
            softcap_sat=softcap_sat,
            dead_option=dead_option,
            strat_multi_mask=strat_multi_mask,
        )

    def score_dense_bucketed(
        self,
        context: torch.Tensor,
        *,
        action_ops: torch.Tensor,
        action_groups: torch.Tensor,
        action_refs: torch.Tensor,
        action_scalars: torch.Tensor,
        decision_scene_kinds: torch.Tensor,
        summary_indices: torch.Tensor,
        compute_dtype: torch.dtype,
        bucket_plan: ActionBucketPlan | None = None,
        bucket_order: torch.Tensor | None = None,
        bucket_inv_order: torch.Tensor | None = None,
        compute_entropy: bool = True,
        compute_tail_barrier: bool = False,
        tail_uniform_mass: float = 0.02,
    ) -> DenseActionScores:
        """Score `[B, K_max]` actions using CPU-precomputed tight `(k_cap, g_cap)` buckets."""
        bsz, k_max = action_ops.shape
        if bucket_plan is None or bsz == 0 or k_max == 0:
            return self.score_dense(
                context,
                action_ops=action_ops,
                action_groups=action_groups,
                action_refs=action_refs,
                action_scalars=action_scalars,
                decision_scene_kinds=decision_scene_kinds,
                summary_indices=summary_indices,
                compute_dtype=compute_dtype,
                compute_entropy=compute_entropy,
                compute_tail_barrier=compute_tail_barrier,
                tail_uniform_mass=tail_uniform_mass,
            )

        if len(bucket_plan.slices) == 1:
            _, _, k_cap, g_cap = bucket_plan.slices[0]
            if k_cap < k_max:
                sub = self.score_dense(
                    context,
                    action_ops=action_ops[:, :k_cap].contiguous(),
                    action_groups=action_groups[:, :k_cap].contiguous(),
                    action_refs=action_refs[:, :k_cap].contiguous(),
                    action_scalars=action_scalars[:, :k_cap].contiguous(),
                    decision_scene_kinds=decision_scene_kinds,
                    summary_indices=summary_indices,
                    compute_dtype=compute_dtype,
                    compute_entropy=compute_entropy,
                    compute_tail_barrier=compute_tail_barrier,
                    tail_uniform_mass=tail_uniform_mass,
                    g_max=g_cap,
                )
                return DenseActionScores(
                    log_probs=F.pad(sub.log_probs, (0, k_max - k_cap), value=-float("inf")),
                    context=sub.context,
                    entropies=sub.entropies,
                    choice_counts=sub.choice_counts,
                    tail_barrier=sub.tail_barrier,
                    raw_max_gap=sub.raw_max_gap,
                    softcap_sat=sub.softcap_sat,
                    dead_option=sub.dead_option,
                    strat_multi_mask=sub.strat_multi_mask,
                )
            return self.score_dense(
                context,
                action_ops=action_ops,
                action_groups=action_groups,
                action_refs=action_refs,
                action_scalars=action_scalars,
                decision_scene_kinds=decision_scene_kinds,
                summary_indices=summary_indices,
                compute_dtype=compute_dtype,
                compute_entropy=compute_entropy,
                compute_tail_barrier=compute_tail_barrier,
                tail_uniform_mass=tail_uniform_mass,
                g_max=g_cap,
            )

        assert bucket_plan.order is not None and bucket_plan.inv_order is not None
        device = context.device
        order_l = (
            bucket_order.long()
            if bucket_order is not None
            else torch.as_tensor(bucket_plan.order, dtype=torch.long, device=device)
        )
        inv_l = (
            bucket_inv_order.long()
            if bucket_inv_order is not None
            else torch.as_tensor(bucket_plan.inv_order, dtype=torch.long, device=device)
        )

        ord_ops = action_ops.index_select(0, order_l)
        ord_groups = action_groups.index_select(0, order_l)
        ord_refs = action_refs.index_select(0, order_l)
        ord_scalars = action_scalars.index_select(0, order_l)
        ord_scenes = decision_scene_kinds.index_select(0, order_l)
        ord_summaries = summary_indices.index_select(0, order_l)

        log_parts: list[torch.Tensor] = []
        ent_parts: list[torch.Tensor] = []
        cnt_parts: list[torch.Tensor] = []
        tb_parts: list[torch.Tensor] = []
        gap_parts: list[torch.Tensor] = []
        sat_parts: list[torch.Tensor] = []
        dead_parts: list[torch.Tensor] = []
        strat_parts: list[torch.Tensor] = []

        for start, stop, k_cap, g_cap in bucket_plan.slices:
            sub = self.score_dense(
                context,
                action_ops=ord_ops[start:stop, :k_cap].contiguous(),
                action_groups=ord_groups[start:stop, :k_cap].contiguous(),
                action_refs=ord_refs[start:stop, :k_cap].contiguous(),
                action_scalars=ord_scalars[start:stop, :k_cap].contiguous(),
                decision_scene_kinds=ord_scenes[start:stop],
                summary_indices=ord_summaries[start:stop],
                compute_dtype=compute_dtype,
                compute_entropy=compute_entropy,
                compute_tail_barrier=compute_tail_barrier,
                tail_uniform_mass=tail_uniform_mass,
                g_max=g_cap,
            )
            log_parts.append(
                sub.log_probs
                if k_cap == k_max
                else F.pad(sub.log_probs, (0, k_max - k_cap), value=-float("inf")),
            )
            cnt_parts.append(sub.choice_counts)
            if compute_entropy:
                assert sub.entropies is not None
                ent_parts.append(sub.entropies)
            if compute_tail_barrier:
                assert (
                    sub.tail_barrier is not None
                    and sub.raw_max_gap is not None
                    and sub.softcap_sat is not None
                    and sub.dead_option is not None
                    and sub.strat_multi_mask is not None
                )
                tb_parts.append(sub.tail_barrier)
                gap_parts.append(sub.raw_max_gap)
                sat_parts.append(sub.softcap_sat)
                dead_parts.append(sub.dead_option)
                strat_parts.append(sub.strat_multi_mask)

        return DenseActionScores(
            log_probs=torch.cat(log_parts, dim=0).index_select(0, inv_l),
            context=context,
            entropies=torch.cat(ent_parts, dim=0).index_select(0, inv_l) if compute_entropy else None,
            choice_counts=torch.cat(cnt_parts, dim=0).index_select(0, inv_l),
            tail_barrier=torch.cat(tb_parts, dim=0).index_select(0, inv_l) if compute_tail_barrier else None,
            raw_max_gap=torch.cat(gap_parts, dim=0).index_select(0, inv_l) if compute_tail_barrier else None,
            softcap_sat=torch.cat(sat_parts, dim=0).index_select(0, inv_l) if compute_tail_barrier else None,
            dead_option=torch.cat(dead_parts, dim=0).index_select(0, inv_l) if compute_tail_barrier else None,
            strat_multi_mask=torch.cat(strat_parts, dim=0).index_select(0, inv_l) if compute_tail_barrier else None,
        )


def sample_dense_decisions(
    log_probs: torch.Tensor,
    keys: Sequence[int],
    *,
    greedy: bool = False,
    uniform_fn: Callable[[int], float] = uniform_from_key,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample action ordinals from `[B, K_max]` log-probabilities using unified FP64 strict CDF."""
    bsz = log_probs.shape[0]
    if bsz != len(keys):
        raise ValueError("Expected one RNG key per decision")
    if bsz == 0:
        return (
            torch.zeros((0,), dtype=torch.int64, device=log_probs.device),
            torch.zeros((0,), dtype=torch.float32, device=log_probs.device),
        )
    if greedy:
        uniforms = torch.full((bsz,), -1.0, dtype=torch.float32, device=log_probs.device)
    else:
        uniforms = torch.from_numpy(root_uniforms(keys, uniform_fn=uniform_fn)).to(log_probs.device)
    return sample_dense_actions(log_probs, uniforms)

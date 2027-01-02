"""Fixed-width rectangular token and dense action PyTorch/Triton kernels."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from .dispatch import (
    fused_action_refs_enabled,
    fused_owner_tag_tail_enabled,
    token_bag_bwd_stripes_override,
    token_bag_prefix_break_enabled,
    use_scene_kernels,
)

__all__ = [
    "KWayActionSamples",
    "fused_action_refs",
    "fused_owner_tag_tail",
    "fused_owner_tag_tail_enabled",
    "resolve_token_bag_bwd_stripes",
    "sample_dense_actions",
    "sample_dense_actions_kway",
    "structured_token_bag",
    "token_bag_prefix_break_enabled",
]


class KWayActionSamples(NamedTuple):
    """Outputs of `sample_dense_actions_kway` (unpackable 5-tuple)."""

    ordinals: torch.Tensor
    base_logps: torch.Tensor
    top1_prob: torch.Tensor
    entropy: torch.Tensor
    eligible_count: torch.Tensor


def resolve_token_bag_bwd_stripes(rows: int, vocab_size: int, width: int) -> int:
    override = token_bag_bwd_stripes_override()
    if override is not None:
        return override
    # 12 stripes (~48 MiB at vocab<=4096, D=256) fits inside Blackwell's 96 MiB L2 while reducing hot-ID contention.
    if rows >= 4096 and vocab_size > 0 and vocab_size * width <= 8_388_608:
        return 12
    return 1


def structured_token_bag(
    cat_ids: torch.Tensor,
    num_ids: torch.Tensor,
    num_vals: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode fixed-width `[N, K_cat]` discrete + `[N, K_num]` numeric tokens in FP32.

    Zero CSR offsets, zero `numeric_mask` branching. Slot value `0` is strictly padding.
    """
    target_dtype = weight.dtype if out_dtype is None else out_dtype
    if weight.is_cuda and use_scene_kernels(weight.device):
        from ._triton_v8 import triton_structured_token_bag

        return triton_structured_token_bag(cat_ids, num_ids, num_vals, weight, target_dtype)

    # Pure-PyTorch rectangular fallback (CPU / unit tests / no-Triton): exact FP32 accumulation.
    w_f32 = weight.float()
    cat_l = cat_ids.long()
    num_l = num_ids.long()
    cat_mask = (cat_l > 0).to(torch.float32).unsqueeze(-1)
    num_mask = (num_l > 0).to(torch.float32) * num_vals.float()
    disc = (w_f32[cat_l.clamp_min(0)] * cat_mask).sum(dim=1)
    num = (w_f32[num_l.clamp_min(0)] * num_mask.unsqueeze(-1)).sum(dim=1)
    return disc.to(target_dtype), num.to(target_dtype)


def sample_dense_actions(
    log_probs: torch.Tensor,
    uniforms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample action ordinals from rectangular `[B, K_max]` log-probs (padded = `-inf`).

    Uses strict FP64 CDF arithmetic (`u < -0.5` selects greedy argmax; `u < 0` shifts by `+1.0`).
    CUDA Graph compatible with zero host synchronization.
    """
    batch, k_max = log_probs.shape
    if batch == 0 or k_max == 0:
        return (
            torch.zeros((batch,), dtype=torch.int64, device=log_probs.device),
            torch.zeros((batch,), dtype=torch.float32, device=log_probs.device),
        )
    if log_probs.is_cuda and use_scene_kernels(log_probs.device):
        from ._triton_v8 import triton_sample_dense_actions

        return triton_sample_dense_actions(log_probs, uniforms)

    lp = log_probs.float()
    u = uniforms.float()
    valid = lp > -float("inf")
    greedy_idx = lp.argmax(dim=-1)

    probs64 = torch.where(valid, lp.exp().to(torch.float64), torch.zeros(1, dtype=torch.float64, device=lp.device))
    total64 = probs64.sum(dim=-1)
    u64 = torch.where(u < 0.0, u.to(torch.float64) + 1.0, u.to(torch.float64))
    threshold = u64 * total64
    cdf = probs64.cumsum(dim=-1)
    cols = torch.arange(k_max, dtype=torch.int64, device=lp.device)[None, :]
    last_valid = torch.where(valid, cols, torch.full_like(cols, -1)).max(dim=-1).values.clamp_min(0)
    stoch_idx = ((cols < last_valid[:, None]) & (cdf <= threshold[:, None])).sum(dim=-1)

    is_greedy = u < -0.5
    chosen = torch.where(is_greedy, greedy_idx, stoch_idx)
    selected = lp.gather(1, chosen[:, None]).squeeze(1)
    valid_draw = (selected > -float("inf")) & (selected <= 0.0)
    return torch.where(valid_draw, chosen, torch.full_like(chosen, -1)), selected


def sample_dense_actions_kway(
    log_probs: torch.Tensor,
    uniforms: torch.Tensor,
    *,
    min_action_prob: float = 0.0,
) -> KWayActionSamples:
    """Sample `M` distinct actions without replacement from `[B, K_max]` log-probs (padded = `-inf`).

    Uses strict FP64 CDF and remaining-mass renormalization across `m = 0..M-1`. Returned
    `base_logps` are always the original marginal `log_probs[b, ord_m]` (never conditional
    renormalized log-probs); exhausted slots emit `ordinal = -1`, `base_logp = 0.0`.
    CUDA Graph compatible with zero host synchronization.
    """
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must be 2D [B, K_max], got shape {tuple(log_probs.shape)}")
    if uniforms.ndim != 2 or uniforms.shape[0] != log_probs.shape[0]:
        raise ValueError(
            f"uniforms must be 2D [B, M] matching log_probs batch {log_probs.shape[0]}, "
            f"got shape {tuple(uniforms.shape)}",
        )
    batch, k_max = log_probs.shape
    max_branches = uniforms.shape[1]
    if max_branches < 1:
        raise ValueError(f"uniforms.shape[1] (max_branches) must be >= 1, got {max_branches}")
    min_p = float(min_action_prob)
    if min_p < 0.0 or min_p > 1.0:
        raise ValueError(f"min_action_prob must be in [0, 1], got {min_action_prob}")

    device = log_probs.device
    if batch == 0:
        return KWayActionSamples(
            ordinals=torch.empty((0, max_branches), dtype=torch.int64, device=device),
            base_logps=torch.empty((0, max_branches), dtype=torch.float32, device=device),
            top1_prob=torch.empty((0,), dtype=torch.float32, device=device),
            entropy=torch.empty((0,), dtype=torch.float32, device=device),
            eligible_count=torch.empty((0,), dtype=torch.int32, device=device),
        )
    if k_max == 0:
        return KWayActionSamples(
            ordinals=torch.full((batch, max_branches), -1, dtype=torch.int64, device=device),
            base_logps=torch.zeros((batch, max_branches), dtype=torch.float32, device=device),
            top1_prob=torch.zeros((batch,), dtype=torch.float32, device=device),
            entropy=torch.zeros((batch,), dtype=torch.float32, device=device),
            eligible_count=torch.zeros((batch,), dtype=torch.int32, device=device),
        )
    if log_probs.is_cuda and use_scene_kernels(device) and max_branches <= 4:
        from ._triton_v8 import triton_sample_dense_actions_kway

        return KWayActionSamples(
            *triton_sample_dense_actions_kway(log_probs, uniforms, min_action_prob=min_p),
        )

    lp = log_probs.float()
    u = uniforms.float()
    valid0 = (lp > -float("inf")) & (lp <= 0.0)
    zero64 = torch.zeros(1, dtype=torch.float64, device=device)
    probs0 = torch.where(valid0, lp.exp().to(torch.float64), zero64)
    total0 = probs0.sum(dim=-1)
    has_mass0 = total0 > 0.0
    safe_total0 = torch.where(has_mass0, total0, torch.ones_like(total0))
    top1_prob = torch.where(
        has_mass0,
        probs0.max(dim=-1).values / safe_total0,
        torch.zeros_like(total0),
    ).to(torch.float32)
    lp64 = torch.where(valid0, lp.to(torch.float64), zero64)
    entropy = (-(probs0 * lp64).sum(dim=-1)).clamp_min(0.0).to(torch.float32)
    if min_p <= 0.0:
        eligible_count = valid0.sum(dim=-1, dtype=torch.int32)
    else:
        eligible_count = (valid0 & has_mass0[:, None] & (probs0 >= min_p * total0[:, None])).sum(
            dim=-1, dtype=torch.int32,
        )

    avail = valid0.clone()
    cols = torch.arange(k_max, dtype=torch.int64, device=device)[None, :]
    neg_one_cols = torch.full_like(cols, -1)
    neg_ones = torch.full((batch,), -1, dtype=torch.int64, device=device)
    zeros_f = torch.zeros((batch,), dtype=torch.float32, device=device)
    neg_inf = torch.full_like(lp, -float("inf"))

    ord_cols: list[torch.Tensor] = []
    lp_cols: list[torch.Tensor] = []
    for m in range(max_branches):
        u_m = u[:, m]
        mass = torch.where(avail, probs0, zero64)
        rem_total = mass.sum(dim=-1)
        last_valid = torch.where(avail, cols, neg_one_cols).max(dim=-1).values
        has_avail = last_valid >= 0

        masked_lp = torch.where(avail, lp, neg_inf)
        greedy_idx = masked_lp.argmax(dim=-1)

        u64 = torch.where(u_m < 0.0, u_m.to(torch.float64) + 1.0, u_m.to(torch.float64))
        threshold = u64 * rem_total
        cdf = mass.cumsum(dim=-1)
        stoch_idx = ((cols < last_valid.clamp_min(0)[:, None]) & (cdf <= threshold[:, None])).sum(dim=-1)

        use_greedy = (u_m < -0.5) | (rem_total <= 0.0)
        raw_chosen = torch.where(use_greedy, greedy_idx, stoch_idx)
        chosen = torch.where(has_avail, raw_chosen, neg_ones)
        safe_idx = chosen.clamp_min(0)[:, None]
        chosen_lp = torch.where(has_avail, lp.gather(1, safe_idx).squeeze(1), zeros_f)

        ord_cols.append(chosen)
        lp_cols.append(chosen_lp)
        avail = avail & (cols != chosen[:, None])

    return KWayActionSamples(
        ordinals=torch.stack(ord_cols, dim=1),
        base_logps=torch.stack(lp_cols, dim=1),
        top1_prob=top1_prob,
        entropy=entropy,
        eligible_count=eligible_count,
    )


def fused_owner_tag_tail(
    x: torch.Tensor,
    owner_tags: torch.Tensor,
    owner_slots: torch.Tensor,
    owner_pos: torch.Tensor,
    summary_scene_kinds: torch.Tensor,
    owner_tag_perm: torch.Tensor,
    owner_tag_emb: torch.Tensor,
    owner_tag_w: torch.Tensor,
    owner_rel_scale: torch.Tensor,
    owner_rel_bias: torch.Tensor,
    owner_pos_w: torch.Tensor,
    norm_w: torch.Tensor,
    scene_emb: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused owner-tag relational binding + RMSNorm + scene summary substitution.

    On CUDA, runs a single Triton forward + persistent-CTA zero-atomic backward kernel, eliminating
    Inductor `embedding_dense_backward` atomic_add storms on padding row 0 and `[N, 4, D]` temporaries.
    """
    if fused_owner_tag_tail_enabled(x.device):
        from ._triton_v8 import triton_owner_tag_tail

        return triton_owner_tag_tail(
            x, owner_tags, owner_slots, owner_pos, summary_scene_kinds,
            owner_tag_perm, owner_tag_emb, owner_tag_w, owner_rel_scale, owner_rel_bias,
            owner_pos_w, norm_w, scene_emb, eps, out_dtype,
        )

    valid_tag = owner_tags >= 0
    safe_tags = owner_tags.clamp(0, owner_tag_emb.shape[0] - 1).long()
    perm_tags = owner_tag_perm[safe_tags]
    safe_slots = owner_slots.clamp(0, owner_rel_scale.shape[0] - 1).long()

    tag_vec = F.embedding(perm_tags, owner_tag_emb).float() * owner_tag_w.float()
    rel_scale = F.embedding(safe_slots, owner_rel_scale).float()
    rel_bias = F.embedding(safe_slots, owner_rel_bias).float()
    pos_term = owner_pos.float().unsqueeze(-1) * owner_pos_w.float()
    bound = (tag_vec * (1.0 + rel_scale) + rel_bias + pos_term) * valid_tag.float().unsqueeze(-1)
    y = x.float() + bound.sum(dim=1)
    encoded = F.rms_norm(y, (x.shape[-1],), norm_w.float(), eps).to(out_dtype)

    is_summary = summary_scene_kinds >= 0
    safe_scenes = summary_scene_kinds.clamp(0, scene_emb.shape[0] - 1).long()
    summaries = F.embedding(safe_scenes, scene_emb).to(encoded.dtype)
    return torch.where(is_summary.unsqueeze(-1), summaries, encoded)


@torch.library.custom_op("autospire::action_refs_gather", mutates_args=())
def _action_refs_gather_op(
    context: torch.Tensor,
    action_refs: torch.Tensor,
    ref_role: torch.Tensor,
) -> torch.Tensor:
    if context.is_cuda and use_scene_kernels(context.device):
        from ._triton_v8 import triton_action_refs_fwd

        return triton_action_refs_fwd(context, action_refs, ref_role)
    bsz, k_max, _ = action_refs.shape
    out = torch.zeros((bsz, k_max, context.shape[1]), dtype=torch.float32, device=context.device)
    role_f = ref_role.float()
    for slot in range(3):
        slot_ref = action_refs[..., slot]
        slot_valid = (slot_ref >= 0).float().unsqueeze(-1)
        slot_ctx = F.embedding(slot_ref.clamp_min(0).long(), context).float()
        out = out + (slot_ctx + role_f[slot]) * slot_valid
    return out


@_action_refs_gather_op.register_fake
def _action_refs_gather_fake(
    context: torch.Tensor,
    action_refs: torch.Tensor,
    ref_role: torch.Tensor,
) -> torch.Tensor:
    return context.new_empty(
        (action_refs.shape[0], action_refs.shape[1], context.shape[1]),
        dtype=torch.float32,
    )


@torch.library.custom_op("autospire::action_refs_bwd_ctx", mutates_args=())
def _action_refs_bwd_ctx_op(
    grad_out: torch.Tensor,
    action_refs: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    if grad_out.is_cuda and use_scene_kernels(grad_out.device):
        from ._triton_v8 import triton_action_refs_bwd_ctx

        return triton_action_refs_bwd_ctx(grad_out, action_refs, num_tokens)
    width = grad_out.shape[-1]
    grad_ctx = torch.zeros((num_tokens, width), dtype=torch.float32, device=grad_out.device)
    g_flat = grad_out.reshape(-1, width).float()
    for slot in range(3):
        r = action_refs[..., slot].reshape(-1)
        valid = r >= 0
        if bool(valid.any().item()):
            grad_ctx.index_add_(0, r[valid].long(), g_flat[valid])
    return grad_ctx


@_action_refs_bwd_ctx_op.register_fake
def _action_refs_bwd_ctx_fake(
    grad_out: torch.Tensor,
    action_refs: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    return grad_out.new_empty((num_tokens, grad_out.shape[-1]), dtype=torch.float32)


def _action_refs_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    context, action_refs, ref_role = inputs
    ctx.save_for_backward(action_refs)
    ctx.num_tokens = context.shape[0]
    ctx.ctx_dtype = context.dtype
    ctx.role_dtype = ref_role.dtype


def _action_refs_backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor]:
    (action_refs,) = ctx.saved_tensors
    g_ctx = _action_refs_bwd_ctx_op(grad_out, action_refs, ctx.num_tokens).to(ctx.ctx_dtype)
    valid = (action_refs.reshape(-1, 3) >= 0).to(torch.float32).t()
    g_role = (valid @ grad_out.reshape(-1, grad_out.shape[-1]).float()).to(ctx.role_dtype)
    return g_ctx, None, g_role


_action_refs_gather_op.register_autograd(_action_refs_backward, setup_context=_action_refs_setup_context)


def fused_action_refs(
    context: torch.Tensor,
    action_refs: torch.Tensor,
    ref_role: torch.Tensor,
) -> torch.Tensor:
    """Gather and sum 3 action entity refs + role embeddings, skipping `< 0` slots in both fwd & bwd."""
    if action_refs.shape[-1] == 3 and fused_action_refs_enabled(context.device):
        return _action_refs_gather_op(context, action_refs, ref_role)
    bsz, k_max, slots = action_refs.shape
    out = torch.zeros((bsz, k_max, context.shape[1]), dtype=torch.float32, device=context.device)
    role_f = ref_role.float()
    for slot in range(slots):
        slot_ref = action_refs[..., slot]
        slot_valid = (slot_ref >= 0).float().unsqueeze(-1)
        slot_ctx = F.embedding(slot_ref.clamp_min(0).long(), context).float()
        out = out + (slot_ctx + role_f[slot]) * slot_valid
    return out

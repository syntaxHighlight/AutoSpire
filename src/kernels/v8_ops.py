"""V8 fixed-width rectangular PyTorch/Triton kernels: structured token bag and dense [B, K_max] action sampler."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F

from .actor import use_scene_kernels


def token_bag_prefix_break_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", "1") != "0"


def resolve_token_bag_bwd_stripes(rows: int, vocab_size: int, width: int) -> int:
    raw = os.environ.get("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES")
    if raw is not None:
        return max(1, int(raw))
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


def fused_owner_tag_tail_enabled(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and use_scene_kernels(device)
        and os.environ.get("AUTOSPIRE_FUSED_OWNER_TAG_TAIL", "1") != "0"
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
    if (
        action_refs.shape[-1] == 3
        and context.is_cuda
        and use_scene_kernels(context.device)
        and os.environ.get("AUTOSPIRE_FUSED_ACTION_REFS", "1") != "0"
    ):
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

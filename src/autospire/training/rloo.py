"""Whole-run Route B credit and joint policy, successor and Critic updates."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from math import fsum, isfinite, sqrt
from typing import cast

import numpy as np
import torch
from torch import nn

from autospire.critic_inputs import CriticInputs
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.visible_round import VisibleRound
from autospire.training._support import (
    memory_active,
    memory_alloc_retries,
    memory_device_total,
    memory_device_used,
    sample_memory_peak,
)
from autospire.training.batching import MemoryCalibrator, RecipeTrainingMemory
from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import (
    between_combat_beta_for_score,
    conditional_to_marginal,
    macro_step_gae_targets,
    policy_advantages_v2,
    state_value,
    state_value_torch,
)
from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo_math import (
    PolicyScales as _PolicyScales,
)
from autospire.training.rloo_math import (
    PreparedEpisode as _Episode,
)
from autospire.training.rloo_math import (
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    RLOOStep,
    Rollout,
    TrainingBatchLosses,
    TrainingLossRequest,
    build_policy_advantages,
    checked_objective,
    compute_policy_scales,
    critic_explained_variance,
    group_advantages,
)
from autospire.training.rloo_math import (
    prepare_episodes as _prepare,
)
from autospire.training.rloo_plan import (
    ActorBatch as _ActorBatch,
)
from autospire.training.rloo_plan import (
    Block as _Block,
)
from autospire.training.rloo_plan import (
    RecipeMemoryPlan as _RecipeMemoryPlan,
)
from autospire.training.rloo_plan import (
    RoundWork as _RoundWork,
)
from autospire.training.rloo_plan import (
    plan_recipe_update as _plan_recipe_update,
)
from autospire.training.rloo_plan import (
    private_inputs as _private_inputs,
)
from autospire.training.rloo_plan import (
    round_work as _round_work,
)
from kernels.torch_device import to_device

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "group_advantages", "train_rloo",
]

type _ModelLosses = TrainingBatchLosses[torch.Tensor]


def _critic_value_report(
    blocks: Sequence[_Block],
    logits: torch.Tensor,
    options: RLOOOptions,
    head_scales: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    rel_scales: tuple[float, float],
    credit: _RoundCredit,
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = options.critic_value_weight
    rows: list[tuple[float, ...]] = []
    acts_list: list[int] = []
    floor_scale = 0.15
    for block in blocks:
        if (data := block.episode.critic) is None:
            continue
        ep_idx = block.episode.index
        ep_targets = credit.macro_targets[ep_idx]
        ep_masks = credit.macro_masks[ep_idx]
        v0 = credit.v0_frozen[ep_idx]
        bw = data.value_weights.boss
        fw = data.value_weights.floor
        floor_scale = data.value_weights.floor_scale
        for pos in block.positions:
            step = data.credit[pos]
            tgt = ep_targets[pos]
            msk = ep_masks[pos]
            acts_list.append(step.act)
            rows.append((
                tgt[0], tgt[1], tgt[2],
                float(msk[0]), float(msk[1]), float(msk[2]),
                float(step.in_combat), step.act_floor_fraction,
                bw[0], bw[1], bw[2],
                fw[0], fw[1], fw[2],
                v0, data.terminal_y, data.mean_other_y,
                float(data.boss_cleared[0]), float(data.boss_cleared[1]), float(data.boss_cleared[2]),
            ))

    mat = to_device(np.asarray(rows, dtype=np.float32), logits.device)
    targets_3 = mat[:, 0:3]
    masks_3 = mat[:, 3:6]
    combat = mat[:, 6]
    between = 1.0 - combat
    floor_frac = mat[:, 7]
    boss_w = mat[:, 8:11]
    floor_w = mat[:, 11:14]
    v0_t = mat[:, 14]
    y_t = mat[:, 15]
    mean_other_y_t = mat[:, 16]
    outcomes_3 = mat[:, 17:20]
    acts_t = to_device(np.asarray(acts_list, dtype=np.int64), logits.device)

    logits_f = logits.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits_f, targets_3, reduction="none",
    ) * masks_3
    q_losses = [
        head_scales[h][0] * (combat * bce[:, h]).sum() + head_scales[h][1] * (between * bce[:, h]).sum()
        for h in range(3)
    ]

    q_probs = torch.sigmoid(logits_f)
    v_pred = state_value_torch(
        q_probs, acts_t, floor_frac, boss_w, floor_w, floor_scale=floor_scale,
    )
    rel_sq = ((v_pred - v0_t) - (y_t - mean_other_y_t)).square()
    rel_loss_unscaled = rel_scales[0] * (combat * rel_sq).sum() + rel_scales[1] * (between * rel_sq).sum()

    loss = weight * (
        q_losses[0] + q_losses[1] + q_losses[2]
        + options.critic_relative_loss_weight * rel_loss_unscaled
    )

    bce_row = bce.sum(dim=-1).detach()
    combat_bce_sum = (combat * bce_row).sum()
    between_bce_sum = (between * bce_row).sum()

    v_res = v_pred.detach() - y_t
    v_sq = v_res.square()
    q_res = (q_probs.detach() - targets_3) * masks_3
    q_sq = q_res.square()
    mc_masks_3 = torch.stack((
        masks_3[:, 0] * (acts_t == 0).float(),
        masks_3[:, 1] * (acts_t == 1).float(),
        masks_3[:, 2] * (acts_t == 2).float(),
    ), dim=-1)
    q_mc_res = (q_probs.detach() - outcomes_3) * mc_masks_3
    q_mc_sq = q_mc_res.square()

    stats = torch.stack((
        q_losses[0].detach(), q_losses[1].detach(), q_losses[2].detach(),
        rel_loss_unscaled.detach(),
        combat_bce_sum, between_bce_sum,
        (combat * v_sq).sum(), (combat * v_res).sum(),
        (between * v_sq).sum(), (between * v_res).sum(),
        q_sq[:, 0].sum(), q_res[:, 0].sum(),
        q_sq[:, 1].sum(), q_res[:, 1].sum(),
        q_sq[:, 2].sum(), q_res[:, 2].sum(),
        q_mc_sq[:, 0].sum(), q_mc_res[:, 0].sum(),
        q_mc_sq[:, 1].sum(), q_mc_res[:, 1].sum(),
        q_mc_sq[:, 2].sum(), q_mc_res[:, 2].sum(),
    ))
    return loss, stats[None, :]


def _batch_report(
    blocks: tuple[_Block, ...], losses: _ModelLosses, difference_scale: float, options: RLOOOptions,
    *, reports: _Reports, debug_validation: bool, audit_behavior: bool, off_policy: bool = False,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # Only the audit needs original block boundaries. The optimizer and metrics
    # consume sums, with episode and phase normalizations applied per choice.
    include_behavior = audit_behavior or off_policy
    columns: list[tuple[float, ...]] = []
    choice_coverage: list[bool] = []
    for block in blocks:
        episode = block.episode
        credit = episode.critic.credit if episode.critic is not None else None
        adv = advantages_by_episode.get(episode.index)
        for pos in block.positions:
            if not episode.choices[pos]:
                continue
            combat = credit is None or credit[pos].in_combat
            scale = policy_scales.combat_policy if combat else policy_scales.between_policy
            entropy_scale = policy_scales.combat_entropy if combat else policy_scales.between_entropy
            advantage = episode.advantage if adv is None else adv[pos]
            if not episode.policy_signal:
                scale = entropy_scale = 0.0
            choice_coverage.append(episode.covered[pos])
            columns.append((
                float(combat), advantage, scale, entropy_scale,
                *((episode.behavior_logs[pos],) if include_behavior else ()),
            ))

    current, differences, ent = losses.log_probs.float(), losses.differences.float(), losses.entropies.float()
    if debug_validation:
        covered = sum(block.episode.covered[pos] for block in blocks for pos in block.positions)
        if current.shape != (len(columns),) or ent.shape != current.shape or differences.shape != (covered,):
            raise RLOOError("RLOO model results must correspond to requested choices and covered decisions")

    zero = torch.zeros((), dtype=torch.float32, device=device)
    policy_loss = zero
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = zero
    combat_choice_count = between_choice_count = zero
    combat_norm_ent_sum = between_norm_ent_sum = combat_norm_count = between_norm_count = zero
    approx_kl_sum = clipped_count = ppo_choice_count = zero
    errors = None
    difference_loss = differences.sum() * difference_scale if differences.numel() else zero
    if columns:
        host = np.asarray(columns, dtype=np.float32).T
        # Long lambda traces can underflow after normalization. Count actual FP32
        # coefficients before transfer, including choices with only an entropy term.
        with np.errstate(under="ignore"):
            active = (host[1] * host[2] != 0) | (host[3] != 0)
        reports.policy_objective_decisions += int(np.count_nonzero(active))
        reports.policy_and_difference += int(np.count_nonzero(active & choice_coverage))
        metadata = to_device(host, device)
        combat_mask, adv, p_scale, ent_scale = metadata[:4].unbind(0)
        between_mask = 1.0 - combat_mask
        probs = current.detach().clamp_max(0.0).exp()
        combat_choice_count = combat_mask.sum()
        between_choice_count = between_mask.sum()
        combat_ent_sum = (ent.detach() * combat_mask).sum()
        between_ent_sum = (ent.detach() * between_mask).sum()
        combat_prob_sum = (probs * combat_mask).sum()
        between_prob_sum = (probs * between_mask).sum()
        if losses.choice_counts is not None:
            k_counts = losses.choice_counts.to(device=device, dtype=torch.float32)
            multi_mask = (k_counts >= 2.0).float()
            norm_ent = torch.where(k_counts >= 2.0, ent.detach() / torch.log(k_counts.clamp_min(2.0)), zero)
            combat_norm_ent_sum = (norm_ent * combat_mask * multi_mask).sum()
            between_norm_ent_sum = (norm_ent * between_mask * multi_mask).sum()
            combat_norm_count = (combat_mask * multi_mask).sum()
            between_norm_count = (between_mask * multi_mask).sum()

        if any(block.episode.policy_signal for block in blocks):
            if off_policy:
                behavior_logp = metadata[4]
                eps = options.ppo_clip_eps
                log_ratio = (current - behavior_logp).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1.0 - eps, 1.0 + eps)
                surr = torch.minimum(ratio * adv, clipped * adv)
                policy_loss = -(surr * p_scale).sum()
                active_mask = (p_scale > 0).float()
                approx_kl_sum = (((ratio.detach() - 1.0) - log_ratio.detach()) * active_mask).sum()
                clipped_count = (((ratio.detach() - 1.0).abs() > eps).float() * active_mask).sum()
                ppo_choice_count = active_mask.sum()
            else:
                policy_loss = -(current * adv * p_scale).sum()
            if options.entropy_enabled:
                policy_loss = policy_loss - (ent * ent_scale).sum()

        if audit_behavior and not off_policy:
            errors = (current.detach() - metadata[4]).abs()
            errors = torch.where(torch.isfinite(errors), errors, float("inf"))

    total = policy_loss + options.difference_weight * difference_loss
    return total, torch.stack((
        total.detach(), policy_loss.detach(), difference_loss.detach(),
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
        approx_kl_sum, clipped_count, ppo_choice_count,
        combat_norm_ent_sum, between_norm_ent_sum, combat_norm_count, between_norm_count,
    )).unsqueeze(0), errors


@dataclass(slots=True)
class _RoundCredit:
    advantages: dict[int, tuple[float, ...]] = field(default_factory=dict)
    macro_targets: dict[int, tuple[tuple[float, float, float], ...]] = field(default_factory=dict)
    macro_masks: dict[int, tuple[tuple[bool, bool, bool], ...]] = field(default_factory=dict)
    v0_frozen: dict[int, float] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)

    def add(self, blocks: Sequence[_Block], q_probs: torch.Tensor, options: RLOOOptions) -> None:
        ordered = cast(list[list[float]], q_probs.cpu().tolist())
        nonfinite = sum(1 for row in ordered for v in row if not isfinite(v))
        if nonfinite:
            raise RLOOError(
                f"Invalid frozen critic predictions: {nonfinite} non-finite probability values "
                f"out of {len(ordered) * 3} ({len(ordered)} rows)"
            )
        offset = 0
        for block in blocks:
            episode = block.episode
            if (data := episode.critic) is None:
                continue
            end = offset + len(episode.steps)
            q_ep = tuple((row[0], row[1], row[2]) for row in ordered[offset:end])
            offset = end
            v_frozen = tuple(
                state_value(
                    conditional_to_marginal(q[0], q[1], q[2], step.act),
                    step.act,
                    step.act_floor_fraction,
                    data.value_weights,
                )
                for q, step in zip(q_ep, data.credit, strict=True)
            )
            targets, masks = macro_step_gae_targets(
                data.credit, q_ep, data.boss_cleared, critic_lambda=options.critic_lambda,
            )
            advantages = policy_advantages_v2(
                data.credit, v_frozen,
                terminal_y=data.terminal_y,
                rloo_advantage=episode.advantage,
                combat_lambda=options.combat_lambda,
                progress_betas=options.progress_betas,
            )
            self.diagnostics.add(episode, v_frozen, advantages)
            self.advantages[episode.index] = advantages
            self.macro_targets[episode.index] = targets
            self.macro_masks[episode.index] = masks
            self.v0_frozen[episode.index] = v_frozen[0] if v_frozen else 0.0


def _prefetch_critic(
    model: RecipePolicy,
    visible: VisibleRound, blocks: Sequence[_Block],
) -> tuple[tuple[TrainingLossRequest[RecipeStep], ...], tuple[CriticInputs, ...], object | None]:
    """Pack each planned batch once."""
    steps = tuple(block.episode.steps[i] for block in blocks for i in block.positions)
    private = _private_inputs(blocks)
    return tuple(block.request for block in blocks), private, model._pack_visible_critic(steps, private, visible)


@torch.no_grad()
def _frozen_credit(
    model: RecipePolicy, plan: _RecipeMemoryPlan, options: RLOOOptions,
    *, debug_validation: bool, device: torch.device, visible_round: VisibleRound | None,
    calibrator: MemoryCalibrator | None, executor: ThreadPoolExecutor | None,
    cached_credit: _RoundCredit | None = None,
) -> _RoundCredit:
    """Phase A. Gather compact frozen Critic predictions before any backward."""
    if cached_credit is not None:
        return cached_credit
    credit = _RoundCredit()
    if not plan.critic_batches:
        return credit
    raw_logits: list[torch.Tensor] = []
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    prepared_futures: (
        list[Future[tuple[tuple[TrainingLossRequest[RecipeStep], ...], tuple[CriticInputs, ...], object | None]]] | None
    ) = None
    has_visible_rows = visible_round is not None and len(visible_round.rows) > 0
    if executor is not None and has_visible_rows:
        assert visible_round is not None
        prepared_futures = [
            executor.submit(_prefetch_critic, model, visible_round, blocks)
            for blocks in plan.critic_batches
        ]
    critic_only = has_visible_rows and not debug_validation
    try:
        with model.frozen_weights(critic_only=critic_only):
            for idx, (blocks, features) in enumerate(zip(plan.critic_batches, plan.critic_features, strict=True)):
                base = retries = 0
                if track_mem:
                    base = memory_active()
                    retries = memory_alloc_retries()
                    sample_memory_peak()
                if prepared_futures is None:
                    requests, private, prepared = tuple(block.request for block in blocks), _private_inputs(blocks), None
                else:
                    requests, private, prepared = prepared_futures[idx].result()
                logits = model.training_critic_values(
                    requests, critic_inputs=private, visible_round=visible_round,
                    compare_visible=debug_validation, prepared=prepared,
                )
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] != 3:
                    raise RLOOError(
                        f"Invalid frozen critic predictions: shape {tuple(logits.shape)}, "
                        f"expected ({len(private)}, 3) at critic batch {idx}"
                    )
                raw_logits.append(logits.float())
                if track_mem and calibrator is not None:
                    calibrator.observe(
                        "critic", features, base_bytes=base, peak_bytes=sample_memory_peak(),
                        retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
                        device_used_bytes=memory_device_used(),
                    )
    finally:
        if prepared_futures is not None:
            for fut in prepared_futures:
                fut.cancel()
        if not critic_only:
            model.refresh_training_weights()
    if raw_logits:
        all_logits = torch.cat(raw_logits, dim=0)
        if not bool(torch.isfinite(all_logits).all().item()):
            bad = [
                f"batch {idx} (rows={len(t)}, nan={int(torch.isnan(t).sum().item())}, inf={int(torch.isinf(t).sum().item())})"
                for idx, t in enumerate(raw_logits)
                if not bool(torch.isfinite(t).all().item())
            ]
            vis_info = (
                f"visible_used={visible_round.used}, visible_cap={len(visible_round.rows)}"
                if visible_round is not None else "no_visible_round"
            )
            raise RLOOError(
                f"Invalid frozen critic predictions: non-finite logits in {', '.join(bad)} ({vis_info})"
            )
        credit.add(plan.episodes, torch.sigmoid(all_logits), options)
    return credit


@dataclass(slots=True)
class _Reports:
    policy: list[torch.Tensor] = field(default_factory=list)
    critic: list[torch.Tensor] = field(default_factory=list)
    pcgrad: list[torch.Tensor] = field(default_factory=list)
    policy_objective_decisions: int = 0
    policy_and_difference: int = 0


def _differentiate_device_batch(
    batch: _ActorBatch, difference_scale: float, options: RLOOOptions, model: RecipePolicy,
    *,
    head_scales: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    rel_scales: tuple[float, float],
    credit: _RoundCredit,
    reports: _Reports, debug_validation: bool, audit_behavior: bool, off_policy: bool = False,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
    prepared_batch: PreparedTrainingBatch | None = None,
) -> tuple[bool, float | None]:
    """Phase B. All heads consume the same scene graph and contribute to one backward."""
    blocks = batch.blocks
    with torch.set_grad_enabled(any(block.has_signal for block in blocks)):
        losses = model.training_batch_losses(
            batch.requests, critic_inputs=batch.private,
            critic_trunk_grad_scale=options.critic_trunk_grad_scale,
            pcgrad_cap=options.difference_grad_cap, pcgrad_stats_sink=reports.pcgrad, prepared=prepared_batch,
        )
        total, values, audit_errors = _batch_report(
            blocks, losses, difference_scale, options,
            reports=reports, debug_validation=debug_validation, audit_behavior=audit_behavior,
            off_policy=off_policy,
            advantages_by_episode=advantages_by_episode, policy_scales=policy_scales, device=device,
        )
        reports.policy.append(values)
        if batch.private is not None:
            logits = losses.critic_logits
            if logits is None or logits.ndim != 2 or logits.shape[0] != len(batch.private) or logits.shape[1] != 3:
                raise RLOOError("Invalid joint Critic logits shape")
            value_loss, stats = _critic_value_report(
                blocks, logits, options, head_scales, rel_scales, credit,
            )
            reports.critic.append(stats)
            total = total + value_loss
            if debug_validation and not bool(torch.isfinite(stats).all().item()):
                raise RLOOError("Nonfinite RLOO objective or metrics")
    max_error: float | None = None
    if audit_errors is not None:
        remaining = iter(cast(list[float], audit_errors.cpu().tolist()))
        for block in blocks:
            episode = block.episode
            worst, position = max(
                ((next(remaining), pos) for pos in block.positions if episode.choices[pos]),
                key=lambda pair: pair[0], default=(0.0, -1),
            )
            if position < 0:
                continue
            max_error = worst if max_error is None else max(max_error, worst)
            if worst > options.behavior_log_probability_tolerance:
                raise RLOOBehaviorAuditError(
                    episode.index, position, sum(episode.choices[:position]),
                    worst, options.behavior_log_probability_tolerance, batch_context=_batch_context(blocks),
                )
    if debug_validation and not bool(torch.isfinite(total).item()):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    did_backward = total.requires_grad
    if did_backward:
        total.backward()

    if debug_validation and not bool(torch.isfinite(values).all().item()):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return did_backward, max_error


def _batch_context(blocks: tuple[_Block, ...]) -> JSONObject:
    return {
        "members": [
            {"episode": block.episode.index, "positions": list(block.positions),
             "first": block.positions[0], "last": block.positions[-1]}
            for block in blocks
        ],
    }


def _peak(tensors: list[torch.Tensor]) -> float:
    return float(torch.stack(torch._foreach_norm(tensors, float("inf"))).amax().item())


def _all_finite(tensors: Sequence[torch.Tensor]) -> bool:
    batches: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for t in tensors:
        if t.numel() and (t.is_floating_point() or t.is_complex()):
            batches.setdefault((t.device, t.dtype), []).append(t)
    return all(isfinite(_peak(batch)) for batch in batches.values())


def _gradient_norm(grads: Sequence[torch.Tensor]) -> float:
    nonempty = [g.float() for g in grads if g.numel()]
    if not nonempty:
        return 0.0
    inf_peak = torch.stack(torch._foreach_norm(nonempty, float("inf"))).amax()
    l2_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(nonempty)))
    peak, total = cast(list[float], torch.stack((inf_peak, l2_norm)).cpu().tolist())
    if not isfinite(peak):
        raise RLOOError("Nonfinite RLOO gradient")
    if peak == 0.0:
        return 0.0
    if 1e-18 <= peak <= 1e18:
        return total
    normalizer = max(peak, 2**-126)
    inv_root = normalizer**-0.5
    # Preserve host double precision for the final sum and subnormal clipping.
    scaled = torch._foreach_mul(nonempty, inv_root)
    torch._foreach_mul_(scaled, inv_root)
    norms = torch.stack(torch._foreach_norm(scaled))
    squared = sum(n * n for n in cast(list[float], norms.cpu().tolist()))
    return normalizer * sqrt(squared)


def _snapshot(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """One allocation per device and dtype, including the CPU step counters."""
    batches: dict[tuple[torch.device, torch.dtype], list[str]] = {}
    for name, value in tensors.items():
        batches.setdefault((value.device, value.dtype), []).append(name)
    saved: dict[str, torch.Tensor] = {}
    for names in batches.values():
        flat = torch.cat([tensors[name].detach().reshape(-1) for name in names])
        chunks = flat.split([tensors[name].numel() for name in names])
        for name, chunk in zip(names, chunks, strict=True):
            saved[name] = chunk.view_as(tensors[name])
    return saved


def _step_and_validate(
    model: RecipePolicy, optimizer: MoonlightOptimizer, *, params: Sequence[nn.Parameter] | None = None,
) -> None:
    optimizer.step()
    model.clear_compute_weights("all", release=False)
    with torch.no_grad():
        all_params = list(model.parameters()) if params is None else list(params)
        if not _all_finite([*all_params, *optimizer.all_state_tensors()]):
            raise RLOOError("Nonfinite RLOO optimizer update")
    model.refresh_training_weights()


def _publish_update(
    model: RecipePolicy, optimizer: MoonlightOptimizer, *, debug_validation: bool,
    params: Sequence[nn.Parameter] | None = None,
) -> None:
    """A failed production update is fatal. Only debug runs retain a rollback snapshot."""
    if not debug_validation:
        _step_and_validate(model, optimizer, params=params)
        return

    saved_params = _snapshot(dict(model.named_parameters()))
    saved_lr = optimizer.learning_rate
    saved_opt = _snapshot(optimizer.state_views())
    try:
        _step_and_validate(model, optimizer, params=params)
    except BaseException:
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(saved_params[name])
        optimizer.load_state_tensors(saved_opt, rollback_lr=saved_lr)
        raise


def _zero_all_grads(model: RecipePolicy, optimizer: MoonlightOptimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = None


def _compute_update(
    model: RecipePolicy, episodes: Sequence[_Episode[RecipeStep]], *, groups: Sequence[Sequence[Rollout[RecipeStep]]],
    tied_groups: int, policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan, device: torch.device, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None, off_policy: bool = False,
    cached_credit: _RoundCredit | None = None,
    cached_prepared: list[PreparedTrainingBatch | None] | None = None,
    host_executor: ThreadPoolExecutor | None = None,
) -> tuple[RLOOMetrics, bool, _RoundCredit]:
    """Accumulate gradients over all device batches at the frozen learner weights."""
    audit_behavior = debug_validation and policy_decisions > 0
    difference_decisions = sum(sum(episode.covered) for episode in episodes)
    difference_scale = 1 / difference_decisions if difference_decisions else 0.0

    batches = memory_plan.shared_batches
    reusing_prepared = cached_prepared is not None and len(cached_prepared) == len(batches) and all(
        item is not None for item in cached_prepared
    )
    executor = host_executor if batches else None
    pending_futures: deque[Future[PreparedTrainingBatch]] = deque()
    next_prefetch = 0
    prefetch_depth = 3
    track_mem = calibrator is not None and device.type == "cuda"
    total_vram = memory_device_total() if track_mem else 0
    reports = _Reports()
    has_signal_grad = False
    max_error: float | None = None
    multi_episode_batches = max_width = 0
    try:
        has_visible_rows = visible_round is not None and len(visible_round.rows) > 0
        if has_visible_rows:
            assert visible_round is not None
            visible_round.wait()
        if device.type == "cuda" and has_visible_rows and executor is not None and batches and not reusing_prepared:
            from autospire.engine.native import load_native_extension

            load_native_extension()
            upfront = min(prefetch_depth, len(batches))
            for idx in range(upfront):
                upcoming = batches[idx]
                pending_futures.append(
                    executor.submit(model.prepare_training_batch, upcoming.requests, critic_inputs=upcoming.private),
                )
            next_prefetch = upfront
        credit = _frozen_credit(
            model, memory_plan, options, debug_validation=debug_validation, device=device,
            visible_round=visible_round, calibrator=calibrator, executor=executor,
            cached_credit=cached_credit,
        )
        advantages_by_episode = build_policy_advantages(episodes, credit.advantages, options)
        policy_scales = compute_policy_scales(episodes, options)
        if has_visible_rows:
            assert visible_round is not None
            visible_round.release()

        combat_y_targets: list[float] = []
        between_y_targets: list[float] = []
        q_targets: tuple[list[float], list[float], list[float]] = ([], [], [])
        q_mc_outcomes: tuple[list[float], list[float], list[float]] = ([], [], [])
        q_combat_counts = [0, 0, 0]
        q_between_counts = [0, 0, 0]
        for episode in episodes:
            if (data := episode.critic) is None:
                continue
            ep_targets = credit.macro_targets[episode.index]
            ep_masks = credit.macro_masks[episode.index]
            for pos, step in enumerate(data.credit):
                (combat_y_targets if step.in_combat else between_y_targets).append(data.terminal_y)
                msk = ep_masks[pos]
                tgt = ep_targets[pos]
                for h in range(3):
                    if msk[h]:
                        q_targets[h].append(tgt[h])
                        if step.act == h:
                            q_mc_outcomes[h].append(float(data.boss_cleared[h]))
                        if step.in_combat:
                            q_combat_counts[h] += 1
                        else:
                            q_between_counts[h] += 1
        combat_count, between_count = len(combat_y_targets), len(between_y_targets)
        critic_decisions = combat_count + between_count
        critic_scale = 1 / critic_decisions if critic_decisions else 0.0
        rel_scales = (
            (0.5 / combat_count, 0.5 / between_count)
            if (combat_count and between_count)
            else (critic_scale, critic_scale)
        )
        head_scales_list: list[tuple[float, float]] = []
        for h in range(3):
            ch, bh = q_combat_counts[h], q_between_counts[h]
            tot = ch + bh
            if ch and bh:
                head_scales_list.append((0.5 / ch, 0.5 / bh))
            elif tot:
                head_scales_list.append((1.0 / tot, 1.0 / tot))
            else:
                head_scales_list.append((0.0, 0.0))
        head_scales = (head_scales_list[0], head_scales_list[1], head_scales_list[2])

        for index, batch in enumerate(batches):
            prepared_batch: PreparedTrainingBatch | None = None
            if reusing_prepared:
                assert cached_prepared is not None
                prepared_batch = cached_prepared[index]
            elif executor is not None:
                if next_prefetch <= index:
                    next_prefetch = index
                while next_prefetch < len(batches) and len(pending_futures) < prefetch_depth:
                    following = batches[next_prefetch]
                    pending_futures.append(executor.submit(
                        model.prepare_training_batch, following.requests, critic_inputs=following.private,
                    ))
                    next_prefetch += 1
                prepared_batch = pending_futures.popleft().result()
                while next_prefetch < len(batches) and len(pending_futures) < prefetch_depth:
                    following = batches[next_prefetch]
                    pending_futures.append(executor.submit(
                        model.prepare_training_batch, following.requests, critic_inputs=following.private,
                    ))
                    next_prefetch += 1
            elif cached_prepared is not None:
                prepared_batch = model.prepare_training_batch(batch.requests, critic_inputs=batch.private)
            if cached_prepared is not None and not reusing_prepared:
                cached_prepared[index] = prepared_batch
            width = len(batch.blocks)
            multi_episode_batches += width > 1
            max_width = max(max_width, width)
            base = retries = 0
            sample_actor = track_mem and calibrator is not None and calibrator.should_sample("actor")
            if sample_actor:
                base = memory_active()
                retries = memory_alloc_retries()
                sample_memory_peak()
            did_bwd, batch_error = _differentiate_device_batch(
                batch, difference_scale, options, model,
                head_scales=head_scales, rel_scales=rel_scales, credit=credit,
                reports=reports, debug_validation=debug_validation,
                audit_behavior=audit_behavior, off_policy=off_policy, advantages_by_episode=advantages_by_episode,
                policy_scales=policy_scales, device=device, prepared_batch=prepared_batch,
            )
            if sample_actor and calibrator is not None:
                calibrator.observe(
                    "actor", batch.features, base_bytes=base, peak_bytes=sample_memory_peak(),
                    retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
                    update_weights=did_bwd,
                )
            has_signal_grad |= did_bwd
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)
    finally:
        for fut in pending_futures:
            fut.cancel()

    policy_loss = difference_loss = 0.0
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = 0.0
    combat_choice_sum = between_choice_sum = 0.0
    combat_norm_ent_sum = between_norm_ent_sum = combat_norm_count = between_norm_count = 0.0
    approx_kl_sum = clipped_sum = ppo_choice_sum = 0.0
    q1_loss = q2_loss = q3_loss = rel_loss = 0.0
    combat_bce_sum = between_bce_sum = 0.0
    combat_v_sq = combat_v_res = between_v_sq = between_v_res = 0.0
    q1_sq = q1_res = q2_sq = q2_res = q3_sq = q3_res = 0.0
    q1_mc_sq = q1_mc_res = q2_mc_sq = q2_mc_res = q3_mc_sq = q3_mc_res = 0.0
    diff_grad_cos = diff_grad_conflict = diff_grad_raw = diff_grad_eff = None

    # Fuse policy, critic, and pcgrad GPU metric reductions into a single D2H transfer.
    packed_parts: list[torch.Tensor] = []
    if reports.policy:
        packed_parts.append(torch.cat(reports.policy, dim=0).sum(dim=0))
    if reports.critic:
        packed_parts.append(torch.cat(reports.critic, dim=0).sum(dim=0))
    if reports.pcgrad:
        packed_parts.append(torch.stack(reports.pcgrad, dim=0).sum(dim=0))
    if packed_parts:
        flat = cast(list[float], torch.cat(packed_parts, dim=0).cpu().tolist())
        offset = 0
        if reports.policy:
            row = flat[offset:offset + 16]
            offset += 16
            policy_loss = row[1]
            difference_loss = row[2]
            combat_ent_sum = row[3]
            between_ent_sum = row[4]
            combat_prob_sum = row[5]
            between_prob_sum = row[6]
            combat_choice_sum = row[7]
            between_choice_sum = row[8]
            approx_kl_sum = row[9]
            clipped_sum = row[10]
            ppo_choice_sum = row[11]
            combat_norm_ent_sum = row[12]
            between_norm_ent_sum = row[13]
            combat_norm_count = row[14]
            between_norm_count = row[15]
        if reports.critic:
            (
                q1_loss, q2_loss, q3_loss, rel_loss,
                combat_bce_sum, between_bce_sum,
                combat_v_sq, combat_v_res, between_v_sq, between_v_res,
                q1_sq, q1_res, q2_sq, q2_res, q3_sq, q3_res,
                q1_mc_sq, q1_mc_res, q2_mc_sq, q2_mc_res, q3_mc_sq, q3_mc_res,
            ) = flat[offset:offset + 22]
            offset += 22
        if reports.pcgrad:
            pcgrad_summed = flat[offset:offset + 5]
            active_batches = pcgrad_summed[4]
            if active_batches > 0:
                diff_grad_cos = pcgrad_summed[0] / active_batches
                diff_grad_conflict = pcgrad_summed[1] / active_batches
                diff_grad_raw = pcgrad_summed[2] / active_batches
                diff_grad_eff = pcgrad_summed[3] / active_batches

    value_loss = q1_loss + q2_loss + q3_loss + options.critic_relative_loss_weight * rel_loss
    explained_variance = critic_explained_variance(
        (combat_y_targets, between_y_targets), critic_decisions, combat_v_sq + between_v_sq, combat_v_res + between_v_res,
    )
    objective_value = checked_objective(options, policy_loss, difference_loss, value_loss)

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    advantages = tuple(
        weights[i] for e in episodes if (weights := credit.advantages.get(e.index)) is not None
        for i, choice in enumerate(e.choices) if choice
    )
    between_betas = [
        between_combat_beta_for_score(e.critic.credit[i].score_before, options.progress_betas)
        for e in episodes if e.critic is not None
        for i, choice in enumerate(e.choices) if choice and not e.critic.credit[i].in_combat
    ]
    return RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, len(groups), tied_groups, policy_decisions,
        reports.policy_objective_decisions, difference_decisions, difference_decisions - reports.policy_and_difference,
        has_grads, len(batches), multi_episode_batches, max_width, 0,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
        critic_value_loss=value_loss if critic_decisions else None,
        critic_explained_variance=explained_variance,
        critic_decisions=critic_decisions,
        critic_combat_value_loss=combat_bce_sum / combat_count if combat_count else None,
        critic_combat_explained_variance=critic_explained_variance(
            (combat_y_targets,), combat_count, combat_v_sq, combat_v_res,
        ),
        critic_combat_decisions=combat_count,
        critic_between_combat_value_loss=between_bce_sum / between_count if between_count else None,
        critic_between_combat_explained_variance=critic_explained_variance(
            (between_y_targets,), between_count, between_v_sq, between_v_res,
        ),
        critic_between_combat_decisions=between_count,
        critic_q1_loss=q1_loss if q_targets[0] else None,
        critic_q2_loss=q2_loss if q_targets[1] else None,
        critic_q3_loss=q3_loss if q_targets[2] else None,
        critic_rel_loss=rel_loss if critic_decisions else None,
        critic_q1_ev=critic_explained_variance((q_targets[0],), len(q_targets[0]), q1_sq, q1_res),
        critic_q2_ev=critic_explained_variance((q_targets[1],), len(q_targets[1]), q2_sq, q2_res),
        critic_q3_ev=critic_explained_variance((q_targets[2],), len(q_targets[2]), q3_sq, q3_res),
        critic_q1_mc_ev=critic_explained_variance((q_mc_outcomes[0],), len(q_mc_outcomes[0]), q1_mc_sq, q1_mc_res),
        critic_q2_mc_ev=critic_explained_variance((q_mc_outcomes[1],), len(q_mc_outcomes[1]), q2_mc_sq, q2_mc_res),
        critic_q3_mc_ev=critic_explained_variance((q_mc_outcomes[2],), len(q_mc_outcomes[2]), q3_mc_sq, q3_mc_res),
        critic_device_batch_count=len(reports.critic),
        difference_grad_cos=diff_grad_cos,
        difference_grad_conflict_fraction=diff_grad_conflict,
        difference_grad_raw_ratio=diff_grad_raw,
        difference_grad_effective_ratio=diff_grad_eff,
        effective_difference_weight=options.difference_weight,
        effective_critic_lambda=options.critic_lambda,
        between_causal_beta=fsum(between_betas) / len(between_betas) if between_betas else None,
        combat_entropy=combat_ent_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_entropy=between_ent_sum / between_choice_sum if between_choice_sum > 0 else None,
        combat_normalized_entropy=combat_norm_ent_sum / combat_norm_count if combat_norm_count > 0 else None,
        between_combat_normalized_entropy=(
            between_norm_ent_sum / between_norm_count if between_norm_count > 0 else None
        ),
        combat_entropy_alpha=options.combat_entropy_weight,
        between_combat_entropy_alpha=options.between_combat_entropy_weight,
        combat_mean_prob=combat_prob_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_mean_prob=between_prob_sum / between_choice_sum if between_choice_sum > 0 else None,
        approx_kl=approx_kl_sum / ppo_choice_sum if ppo_choice_sum > 0 else None,
        clip_fraction=clipped_sum / ppo_choice_sum if ppo_choice_sum > 0 else None,
        credit_diagnostics=credit.diagnostics.summary(),
        mean_abs_advantage=fsum(map(abs, advantages)) / len(advantages) if advantages else None,
        nonzero_advantage_fraction=sum(value != 0 for value in advantages) / len(advantages) if advantages else None,
    ), has_grads, credit


def _clip_gradients(grads: list[torch.Tensor], limit: float | None, debug: bool) -> tuple[float | None, float | None]:
    if not grads:
        return None, None
    if limit is None and not debug:
        if not _all_finite(grads):
            raise RLOOError("Nonfinite RLOO gradient")
        return None, None
    norm = _gradient_norm(grads)
    scale = limit / norm if limit is not None and norm > limit else 1.0
    if scale < 1.0:
        with torch.no_grad():
            if 0.0 < scale < 2**-126:
                root = sqrt(scale)
                torch._foreach_mul_(grads, root)
                torch._foreach_mul_(grads, root)
            else:
                torch._foreach_mul_(grads, scale)
    return norm, scale


def _validate_and_publish(
    model: RecipePolicy, optimizer: MoonlightOptimizer, metrics: RLOOMetrics, options: RLOOOptions, *, debug_validation: bool,
) -> RLOOMetrics:
    if not metrics.did_update:
        return metrics
    actor, critic, all_params, missing = [], [], [], []
    for name, param in model.named_parameters():
        all_params.append(param)
        if param.grad is not None:
            (critic if name.startswith("critic.") else actor).append(param.grad)
        elif (
            param.requires_grad
            and ".character_experts." not in name
            and (options.difference_enabled or not (name.startswith("successor_head.") or name == "removed"))
        ):
            missing.append(param)
    actor_norm, actor_scale = _clip_gradients(actor, options.max_grad_norm, debug_validation)
    critic_norm, critic_scale = _clip_gradients(critic, options.critic_max_grad_norm, debug_validation)
    # Leave absent experts untouched. Zero-fill other parameters for global optimizer decay.
    for param in missing:
        param.grad = torch.zeros_like(param)
    _publish_update(model, optimizer, debug_validation=debug_validation, params=all_params)
    return replace(
        metrics, actor_gradient_norm=actor_norm, actor_gradient_clip_scale=actor_scale,
        critic_gradient_norm=critic_norm, critic_gradient_clip_scale=critic_scale,
    )


def prepare_round_work(
    model: RecipePolicy,
    groups: Sequence[Sequence[Rollout[RecipeStep]]],
    auxiliary: Sequence[Sequence[RecipeStep]],
    options: RLOOOptions,
    *,
    debug_validation: bool,
    memory: RecipeTrainingMemory,
) -> tuple[list[_Episode[RecipeStep]], int, int, _RoundWork]:
    """Pure-CPU episode preparation and shape matrix construction for cross-round overlap."""
    episodes, tied_groups, policy_decisions = _prepare(
        groups, auxiliary, options, debug_validation=debug_validation,
    )
    work = _round_work(model, episodes, memory)
    return episodes, tied_groups, policy_decisions, work


def train_rloo(
    model: RecipePolicy, optimizer: MoonlightOptimizer, groups: Sequence[Sequence[Rollout[RecipeStep]]], *,
    options: RLOOOptions, training_memory_budget_bytes: int, auxiliary: Sequence[Sequence[RecipeStep]] = (),
    debug_validation: bool = False, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None, off_policy: bool = False,
    precomputed: tuple[list[_Episode[RecipeStep]], int, int, _RoundWork] | None = None,
    host_executor: ThreadPoolExecutor | None = None,
) -> RLOOMetrics:
    """Accumulate one batch and publish up to ppo_epochs optimizer steps."""
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    if precomputed is not None:
        episodes, tied_groups, policy_decisions, precomputed_work = precomputed
    else:
        episodes, tied_groups, policy_decisions = _prepare(
            groups, auxiliary, options, debug_validation=debug_validation,
        )
        precomputed_work = None
    device = model.device
    gradients_bytes = 4 * sum(param.numel() for param in model.parameters() if param.requires_grad)
    if any(layer.compute_weights is None for layer in model.scene.blocks):
        model.refresh_training_weights()
    memory = model.training_memory(memory_active(), gradients_bytes)
    # CUDA memory_allocated includes the full capacity, including unused
    # rows after growth. The optimizer and joint pass never hold this buffer.
    visible_bytes = visible_round.rows.nbytes if visible_round is not None and visible_round.rows.is_cuda else 0
    if visible_bytes or calibrator is not None:
        memory = replace(
            memory, active_bytes=memory.active_bytes - visible_bytes, calibrator=calibrator or memory.calibrator,
        )
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=True),
        visible_bytes=visible_bytes,
        precomputed_work=precomputed_work,
    )

    last_metrics: RLOOMetrics | None = None
    cached_credit: _RoundCredit | None = None
    cached_prepared: list[PreparedTrainingBatch | None] | None = (
        [None] * len(memory_plan.shared_batches)
        if options.ppo_epochs > 1 and memory_plan.shared_batches
        else None
    )
    steps_performed = 0
    scoped_pool: ThreadPoolExecutor | None = None
    if host_executor is None and device.type == "cuda" and memory_plan.shared_batches:
        scoped_pool = ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-host")
    active_executor = host_executor if host_executor is not None else scoped_pool
    try:
        for epoch_index in range(options.ppo_epochs):
            _zero_all_grads(model, optimizer)
            try:
                metrics, has_grads, epoch_credit = _compute_update(
                    model, episodes, groups=groups, tied_groups=tied_groups,
                    policy_decisions=policy_decisions, options=options,
                    debug_validation=debug_validation, memory_plan=memory_plan,
                    device=device,
                    visible_round=visible_round,
                    calibrator=calibrator,
                    off_policy=off_policy or (epoch_index > 0),
                    cached_credit=cached_credit,
                    cached_prepared=cached_prepared,
                    host_executor=active_executor,
                )
                if epoch_index == 0:
                    cached_credit = epoch_credit
                if (
                    epoch_index > 0
                    and options.target_kl is not None
                    and metrics.approx_kl is not None
                    and metrics.approx_kl > options.target_kl
                ):
                    assert last_metrics is not None
                    last_metrics = replace(last_metrics, approx_kl=metrics.approx_kl, clip_fraction=metrics.clip_fraction)
                    break
                metrics = _validate_and_publish(model, optimizer, metrics, options, debug_validation=debug_validation)
            finally:
                _zero_all_grads(model, optimizer)
            last_metrics = metrics
            if not has_grads:
                break
            steps_performed += 1
            if options.difference_enabled:
                model.advance_scene_ema(options.scene_encoder_ema_decay)
    finally:
        if cached_prepared is not None:
            cached_prepared.clear()
        if scoped_pool is not None:
            scoped_pool.shutdown(wait=True)

    assert last_metrics is not None
    return replace(last_metrics, did_update=steps_performed > 0, optimizer_steps_performed=steps_performed)

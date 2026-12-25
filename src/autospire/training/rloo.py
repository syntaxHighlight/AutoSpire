"""Whole-run Route B credit and joint policy, successor and Critic updates."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from math import isfinite, sqrt
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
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
    PROGRESS_BUCKET_EDGES,
    CreditStepArrays,
    extract_credit_step_arrays,
    macro_step_gae_targets_numpy,
    policy_advantages_v2_numpy,
    state_value_numpy,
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
    explained_variance_from_moments,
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

_PROGRESS_EDGES = np.array(PROGRESS_BUCKET_EDGES, dtype=np.float64)


def _centered_sq(values: NDArray[np.float64]) -> float:
    if values.size == 0:
        return 0.0
    mean = float(values.mean())
    return float(np.square(values - mean).sum())


def _ev_from_moments(
    target_centered_sq: float, count: int, squared_error: float, residual_sum: float,
) -> float | None:
    if not count:
        return None
    residual_centered_sq = max(0.0, squared_error - (residual_sum * residual_sum) / count)
    return explained_variance_from_moments(target_centered_sq, residual_centered_sq, count)


@dataclass(frozen=True, slots=True)
class _RoundCriticStats:
    combat_count: int
    between_count: int
    critic_decisions: int
    rel_scales: tuple[float, float]
    head_scales: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    all_y_centered_sq: float
    combat_y_centered_sq: float
    between_y_centered_sq: float
    q_counts: tuple[int, int, int]
    q_centered_sq: tuple[float, float, float]
    q_mc_counts: tuple[int, int, int]
    q_mc_centered_sq: tuple[float, float, float]
    between_causal_beta: float | None
    mean_abs_advantage: float | None
    nonzero_advantage_fraction: float | None


def _empty_round_stats() -> _RoundCriticStats:
    return _RoundCriticStats(
        combat_count=0,
        between_count=0,
        critic_decisions=0,
        rel_scales=(0.0, 0.0),
        head_scales=((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        all_y_centered_sq=0.0,
        combat_y_centered_sq=0.0,
        between_y_centered_sq=0.0,
        q_counts=(0, 0, 0),
        q_centered_sq=(0.0, 0.0, 0.0),
        q_mc_counts=(0, 0, 0),
        q_mc_centered_sq=(0.0, 0.0, 0.0),
        between_causal_beta=None,
        mean_abs_advantage=None,
        nonzero_advantage_fraction=None,
    )


def _build_critic_report_host(
    blocks: Sequence[_Block],
    credit: _RoundCredit,
) -> tuple[NDArray[np.float32], NDArray[np.int64], float]:
    critic_blocks = [block for block in blocks if block.episode.critic is not None]
    total_rows = sum(len(block.positions) for block in critic_blocks)
    mat_host = np.empty((total_rows, 20), dtype=np.float32)
    acts_host = np.empty(total_rows, dtype=np.int64)
    floor_scale = 0.15
    cursor = 0
    for block in critic_blocks:
        data = block.episode.critic
        assert data is not None
        ep_idx = block.episode.index
        positions = block.positions
        m = len(positions)
        floor_scale = data.value_weights.floor_scale
        if m == 0:
            continue
        ep_targets = credit.macro_targets[ep_idx]
        ep_masks = credit.macro_masks[ep_idx]
        step_arr = credit.step_arrays[ep_idx]
        v0 = credit.v0_frozen[ep_idx]

        pos_arr = np.asarray(positions, dtype=np.intp)
        p0 = int(pos_arr[0])
        if m == 1 or (int(pos_arr[-1]) - p0 + 1 == m and bool(np.all(pos_arr[1:] == pos_arr[:-1] + 1))):
            sel: slice | NDArray[np.intp] = slice(p0, p0 + m)
        else:
            sel = pos_arr

        dst = mat_host[cursor:cursor + m]
        dst[:, 0:3] = ep_targets[sel]
        dst[:, 3:6] = ep_masks[sel]
        dst[:, 6] = step_arr.in_combat[sel]
        dst[:, 7] = step_arr.act_floor_fraction[sel]
        dst[:, 8:11] = data.value_weights.boss
        dst[:, 11:14] = data.value_weights.floor
        dst[:, 14] = v0
        dst[:, 15] = data.terminal_y
        dst[:, 16] = data.mean_other_y
        dst[:, 17:20] = data.boss_cleared
        acts_host[cursor:cursor + m] = step_arr.act[sel]
        cursor += m
    return mat_host, acts_host, floor_scale


def _critic_value_report(
    blocks: Sequence[_Block],
    logits: torch.Tensor,
    options: RLOOOptions,
    head_scales: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    rel_scales: tuple[float, float],
    credit: _RoundCredit,
    *,
    batch_index: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cached = credit.batch_report_cache.get(batch_index) if batch_index is not None else None
    if cached is not None:
        mat_host, acts_host, floor_scale = cached
    else:
        mat_host, acts_host, floor_scale = _build_critic_report_host(blocks, credit)
        if batch_index is not None:
            credit.batch_report_cache[batch_index] = (mat_host, acts_host, floor_scale)

    mat = to_device(mat_host, logits.device)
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
    acts_t = to_device(acts_host, logits.device)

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

    loss = (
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
    difference_loss = (
        differences.sum() * difference_scale
        if options.difference_enabled and differences.numel()
        else zero
    )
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

    total = policy_loss + difference_loss if options.difference_enabled else policy_loss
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
    macro_targets: dict[int, NDArray[np.float64]] = field(default_factory=dict)
    macro_masks: dict[int, NDArray[np.bool_]] = field(default_factory=dict)
    step_arrays: dict[int, CreditStepArrays] = field(default_factory=dict)
    v0_frozen: dict[int, float] = field(default_factory=dict)
    diagnostics: CreditDiagnostics = field(default_factory=CreditDiagnostics)
    round_stats: _RoundCriticStats | None = None
    batch_report_cache: dict[int, tuple[NDArray[np.float32], NDArray[np.int64], float]] = field(default_factory=dict)

    def add(self, blocks: Sequence[_Block], q_probs: torch.Tensor, options: RLOOOptions) -> None:
        q_np = q_probs.cpu().numpy()
        if not bool(np.isfinite(q_np).all()):
            nonfinite = int(np.count_nonzero(~np.isfinite(q_np)))
            raise RLOOError(
                f"Invalid frozen critic predictions: {nonfinite} non-finite probability values "
                f"out of {q_np.size} ({len(q_np)} rows)"
            )
        q_f64 = np.asarray(q_np, dtype=np.float64)
        critic_blocks = [block for block in blocks if block.episode.critic is not None]
        total_n = sum(len(block.episode.steps) for block in critic_blocks)
        if total_n == 0:
            self.round_stats = _empty_round_stats()
            return

        all_scores = np.empty(total_n, dtype=np.float64)
        all_in_combat = np.empty(total_n, dtype=np.bool_)
        all_choices = np.empty(total_n, dtype=np.bool_)
        all_terminal_y = np.empty(total_n, dtype=np.float64)
        all_v = np.empty(total_n, dtype=np.float64)
        all_adv = np.empty(total_n, dtype=np.float64)
        all_targets = np.empty((total_n, 3), dtype=np.float64)
        all_masks = np.empty((total_n, 3), dtype=np.bool_)
        mc_pos = [0, 0, 0]
        mc_total = [0, 0, 0]

        offset = 0
        for block in critic_blocks:
            episode = block.episode
            data = episode.critic
            assert data is not None
            n = len(episode.steps)
            end = offset + n
            step_arr = extract_credit_step_arrays(data.credit)
            q_ep = q_f64[offset:end]
            v_ep = state_value_numpy(q_ep, step_arr.act, step_arr.act_floor_fraction, data.value_weights)
            targets_ep, masks_ep = macro_step_gae_targets_numpy(
                step_arr.act, step_arr.in_combat, q_ep, data.boss_cleared, critic_lambda=options.critic_lambda,
            )
            adv_ep = policy_advantages_v2_numpy(
                step_arr.score_before, step_arr.in_combat, step_arr.battle, v_ep,
                terminal_y=data.terminal_y,
                rloo_advantage=episode.advantage,
                combat_lambda=options.combat_lambda,
                progress_betas=options.progress_betas,
            )
            all_scores[offset:end] = step_arr.score_before
            all_in_combat[offset:end] = step_arr.in_combat
            all_choices[offset:end] = episode.choices
            all_terminal_y[offset:end] = data.terminal_y
            all_v[offset:end] = v_ep
            all_adv[offset:end] = adv_ep
            all_targets[offset:end] = targets_ep
            all_masks[offset:end] = masks_ep
            for h in range(3):
                cnt_h = int(np.count_nonzero(masks_ep[:, h] & (step_arr.act == h)))
                mc_total[h] += cnt_h
                if data.boss_cleared[h]:
                    mc_pos[h] += cnt_h
            self.step_arrays[episode.index] = step_arr
            self.advantages[episode.index] = tuple(adv_ep.tolist())
            self.macro_targets[episode.index] = targets_ep
            self.macro_masks[episode.index] = masks_ep
            self.v0_frozen[episode.index] = float(v_ep[0]) if n else 0.0
            offset = end

        self.diagnostics.add_arrays(
            values=all_v,
            advantages=all_adv,
            scores=all_scores,
            in_combat=all_in_combat,
            choices=all_choices,
            targets=all_terminal_y,
        )

        combat_count = int(np.count_nonzero(all_in_combat))
        between_count = total_n - combat_count
        critic_scale = 1 / total_n
        rel_scales = (
            (0.5 / combat_count, 0.5 / between_count)
            if (combat_count and between_count)
            else (critic_scale, critic_scale)
        )
        head_scales_list: list[tuple[float, float]] = []
        q_counts_list: list[int] = []
        q_centered_list: list[float] = []
        q_mc_centered_list: list[float] = []
        for h in range(3):
            mask_h = all_masks[:, h]
            tot = int(np.count_nonzero(mask_h))
            ch = int(np.count_nonzero(mask_h & all_in_combat))
            bh = tot - ch
            if ch and bh:
                head_scales_list.append((0.5 / ch, 0.5 / bh))
            elif tot:
                head_scales_list.append((1.0 / tot, 1.0 / tot))
            else:
                head_scales_list.append((0.0, 0.0))
            q_counts_list.append(tot)
            q_centered_list.append(_centered_sq(all_targets[mask_h, h]))
            mc_n = mc_total[h]
            q_mc_centered_list.append((mc_pos[h] * (mc_n - mc_pos[h])) / mc_n if mc_n else 0.0)

        between_choice_mask = all_choices & (~all_in_combat)
        if bool(between_choice_mask.any()):
            buckets = np.searchsorted(_PROGRESS_EDGES, all_scores[between_choice_mask], side="right")
            betas_table = np.asarray(options.progress_betas, dtype=np.float64)
            between_causal_beta: float | None = float(betas_table[buckets].mean())
        else:
            between_causal_beta = None

        chosen_adv = all_adv[all_choices]
        if chosen_adv.size:
            mean_abs_advantage: float | None = float(np.abs(chosen_adv).mean())
            nonzero_advantage_fraction: float | None = float(np.count_nonzero(chosen_adv) / chosen_adv.size)
        else:
            mean_abs_advantage = None
            nonzero_advantage_fraction = None

        self.round_stats = _RoundCriticStats(
            combat_count=combat_count,
            between_count=between_count,
            critic_decisions=total_n,
            rel_scales=rel_scales,
            head_scales=(head_scales_list[0], head_scales_list[1], head_scales_list[2]),
            all_y_centered_sq=_centered_sq(all_terminal_y),
            combat_y_centered_sq=_centered_sq(all_terminal_y[all_in_combat]),
            between_y_centered_sq=_centered_sq(all_terminal_y[~all_in_combat]),
            q_counts=(q_counts_list[0], q_counts_list[1], q_counts_list[2]),
            q_centered_sq=(q_centered_list[0], q_centered_list[1], q_centered_list[2]),
            q_mc_counts=(mc_total[0], mc_total[1], mc_total[2]),
            q_mc_centered_sq=(q_mc_centered_list[0], q_mc_centered_list[1], q_mc_centered_list[2]),
            between_causal_beta=between_causal_beta,
            mean_abs_advantage=mean_abs_advantage,
            nonzero_advantage_fraction=nonzero_advantage_fraction,
        )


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
    on_phase_a_started: Callable[[], None] | None = None,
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
                if idx == 0 and on_phase_a_started is not None:
                    on_phase_a_started()
    finally:
        if prepared_futures is not None:
            for fut in prepared_futures:
                fut.cancel()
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
    batch_index: int | None = None,
) -> tuple[bool, float | None]:
    """Phase B. All heads consume the same scene graph and contribute to one backward."""
    blocks = batch.blocks
    with torch.set_grad_enabled(any(block.has_signal for block in blocks)):
        losses = model.training_batch_losses(
            batch.requests, critic_inputs=batch.private,
            critic_trunk_grad_scale=options.critic_trunk_grad_scale,
            pcgrad_cap=options.difference_grad_cap if options.difference_enabled else None,
            pcgrad_stats_sink=reports.pcgrad, prepared=prepared_batch,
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
                batch_index=batch_index,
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
    difference_decisions = sum(sum(episode.covered) for episode in episodes) if options.difference_enabled else 0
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

        def _prefetch_phase_b() -> None:
            nonlocal next_prefetch
            if next_prefetch == 0 and executor is not None and batches and not reusing_prepared:
                if device.type == "cuda":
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
            on_phase_a_started=_prefetch_phase_b,
        )
        advantages_by_episode = build_policy_advantages(episodes, credit.advantages, options)
        policy_scales = compute_policy_scales(episodes, options)
        if has_visible_rows:
            assert visible_round is not None
            visible_round.release()

        round_stats = credit.round_stats if credit.round_stats is not None else _empty_round_stats()
        combat_count = round_stats.combat_count
        between_count = round_stats.between_count
        critic_decisions = round_stats.critic_decisions
        rel_scales = round_stats.rel_scales
        head_scales = round_stats.head_scales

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
                batch_index=index,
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
    explained_variance = _ev_from_moments(
        round_stats.all_y_centered_sq, critic_decisions, combat_v_sq + between_v_sq, combat_v_res + between_v_res,
    )
    objective_value = checked_objective(options, policy_loss, difference_loss, value_loss)

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    q_counts = round_stats.q_counts
    q_csq = round_stats.q_centered_sq
    q_mc_counts = round_stats.q_mc_counts
    q_mc_csq = round_stats.q_mc_centered_sq
    return RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, len(groups), tied_groups, policy_decisions,
        reports.policy_objective_decisions, difference_decisions, difference_decisions - reports.policy_and_difference,
        has_grads, len(batches), multi_episode_batches, max_width,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
        critic_value_loss=value_loss if critic_decisions else None,
        critic_explained_variance=explained_variance,
        critic_decisions=critic_decisions,
        critic_combat_value_loss=combat_bce_sum / combat_count if combat_count else None,
        critic_combat_explained_variance=_ev_from_moments(
            round_stats.combat_y_centered_sq, combat_count, combat_v_sq, combat_v_res,
        ),
        critic_combat_decisions=combat_count,
        critic_between_combat_value_loss=between_bce_sum / between_count if between_count else None,
        critic_between_combat_explained_variance=_ev_from_moments(
            round_stats.between_y_centered_sq, between_count, between_v_sq, between_v_res,
        ),
        critic_between_combat_decisions=between_count,
        critic_q1_loss=q1_loss if q_counts[0] else None,
        critic_q2_loss=q2_loss if q_counts[1] else None,
        critic_q3_loss=q3_loss if q_counts[2] else None,
        critic_rel_loss=rel_loss if critic_decisions else None,
        critic_q1_ev=_ev_from_moments(q_csq[0], q_counts[0], q1_sq, q1_res),
        critic_q2_ev=_ev_from_moments(q_csq[1], q_counts[1], q2_sq, q2_res),
        critic_q3_ev=_ev_from_moments(q_csq[2], q_counts[2], q3_sq, q3_res),
        critic_q1_mc_ev=_ev_from_moments(q_mc_csq[0], q_mc_counts[0], q1_mc_sq, q1_mc_res),
        critic_q2_mc_ev=_ev_from_moments(q_mc_csq[1], q_mc_counts[1], q2_mc_sq, q2_mc_res),
        critic_q3_mc_ev=_ev_from_moments(q_mc_csq[2], q_mc_counts[2], q3_mc_sq, q3_mc_res),
        critic_device_batch_count=len(reports.critic),
        difference_grad_cos=diff_grad_cos,
        difference_grad_conflict_fraction=diff_grad_conflict,
        difference_grad_raw_ratio=diff_grad_raw,
        difference_grad_effective_ratio=diff_grad_eff,
        effective_difference_grad_cap=options.difference_grad_cap,
        effective_critic_lambda=options.critic_lambda,
        between_causal_beta=round_stats.between_causal_beta,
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
        mean_abs_advantage=round_stats.mean_abs_advantage,
        nonzero_advantage_fraction=round_stats.nonzero_advantage_fraction,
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
        pre_episodes, pre_tied, pre_policy, pre_work = precomputed
        has_pre_diff = any(any(ep.covered) for ep in pre_episodes)
        if not options.difference_enabled and has_pre_diff:
            episodes, tied_groups, policy_decisions = _prepare(
                groups, auxiliary, options, debug_validation=debug_validation,
            )
            precomputed_work = None
        else:
            episodes, tied_groups, policy_decisions, precomputed_work = pre_episodes, pre_tied, pre_policy, pre_work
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
        if cached_credit is not None:
            cached_credit.batch_report_cache.clear()
        if cached_prepared is not None:
            cached_prepared.clear()
        if scoped_pool is not None:
            scoped_pool.shutdown(wait=True)

    assert last_metrics is not None
    return replace(last_metrics, did_update=steps_performed > 0, optimizer_steps_performed=steps_performed)

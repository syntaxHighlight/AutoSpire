"""Whole-run Route B credit and joint policy, successor and Critic updates."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import cast

import torch

from autospire.host_workers import host_workers
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.visible_round import VisibleRound
from autospire.training._support import (
    memory_active,
    memory_alloc_retries,
    memory_device_total,
    sample_memory_peak,
)
from autospire.training.adaptive_schedules import AdaptiveScheduleState
from autospire.training.batching import MemoryCalibrator, RecipeTrainingMemory
from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo_credit import (
    _empty_round_stats,
    _frozen_credit,
    _RoundCredit,
    critic_report_stat_width,
    unpack_critic_report_stats,
)
from autospire.training.rloo_math import (
    PlannedEpisode as _PlannedEpisode,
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
    TrainingLossRequest,
    build_policy_advantages,
    checked_objective,
    compute_policy_scales,
    group_advantages,
)
from autospire.training.rloo_math import (
    prepare_episodes as _prepare,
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
    round_work as _round_work,
)
from autospire.training.rloo_update import (
    _differentiate_device_batch,
    _Reports,
    _validate_and_publish,
    _zero_all_grads,
)

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "group_advantages", "train_rloo",
]


def _compute_update(
    model: RecipePolicy, episodes: Sequence[_PlannedEpisode[RecipeStep]], *, groups: Sequence[Sequence[Rollout[RecipeStep]]],
    tied_groups: int, policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan, device: torch.device, visible_round: VisibleRound | None = None,
    calibrator: MemoryCalibrator | None = None, off_policy: bool = False,
    cached_credit: _RoundCredit | None = None,
    cached_prepared: list[PreparedTrainingBatch | None] | None = None,
    host_executor: ThreadPoolExecutor | None = None,
    adaptive_schedules: AdaptiveScheduleState | None = None,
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
    credit: _RoundCredit | None = None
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
            adaptive_schedules=adaptive_schedules,
        )
        if credit.policy_advantages is None:
            credit.policy_advantages = build_policy_advantages(episodes, credit.advantages, options)
        advantages_by_episode = credit.policy_advantages
        if credit.policy_scales is None:
            credit.policy_scales = compute_policy_scales(episodes, options)
        policy_scales = credit.policy_scales
        if has_visible_rows:
            assert visible_round is not None
            visible_round.release()

        round_stats = (
            credit.round_stats
            if credit.round_stats is not None
            else _empty_round_stats(model.critic.act_boss_heads)
        )
        combat_count = round_stats.combat_count
        between_count = round_stats.between_count
        critic_decisions = round_stats.critic_decisions
        head_scales = round_stats.head_scales

        cache_batch_metadata = options.ppo_epochs > 1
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
                assert prepared_batch is not None
                prepared_batch = prepared_batch.bind_device(device)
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
                head_scales=head_scales, credit=credit,
                reports=reports, debug_validation=debug_validation,
                audit_behavior=audit_behavior, off_policy=off_policy, advantages_by_episode=advantages_by_episode,
                policy_scales=policy_scales, device=device, prepared_batch=prepared_batch,
                batch_index=index if cache_batch_metadata else None,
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
    except BaseException:
        if cached_credit is None and credit is not None:
            credit.clear_device_caches()
        raise
    finally:
        for fut in pending_futures:
            fut.cancel()

    policy_loss = difference_loss = 0.0
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = 0.0
    combat_choice_sum = between_choice_sum = 0.0
    combat_norm_ent_sum = between_norm_ent_sum = combat_norm_count = between_norm_count = 0.0
    approx_kl_sum = clipped_sum = ppo_choice_sum = 0.0
    critic_stat_width = critic_report_stat_width(round_stats.num_heads)
    critic_flat: Sequence[float] = (0.0,) * critic_stat_width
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
            critic_flat = flat[offset:offset + critic_stat_width]
            offset += critic_stat_width
        if reports.pcgrad:
            pcgrad_summed = flat[offset:offset + 5]
            active_batches = pcgrad_summed[4]
            if active_batches > 0:
                diff_grad_cos = pcgrad_summed[0] / active_batches
                diff_grad_conflict = pcgrad_summed[1] / active_batches
                diff_grad_raw = pcgrad_summed[2] / active_batches
                diff_grad_eff = pcgrad_summed[3] / active_batches

    critic_summary = unpack_critic_report_stats(critic_flat, round_stats)
    value_loss = critic_summary.value_loss
    objective_value = checked_objective(options, policy_loss, difference_loss, value_loss)

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    return RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, len(groups), tied_groups, policy_decisions,
        reports.policy_objective_decisions, difference_decisions, difference_decisions - reports.policy_and_difference,
        has_grads, len(batches), multi_episode_batches, max_width,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
        critic_value_loss=value_loss if critic_decisions else None,
        critic_explained_variance=critic_summary.explained_variance,
        critic_decisions=critic_decisions,
        critic_combat_value_loss=critic_summary.combat_value_loss,
        critic_combat_explained_variance=critic_summary.combat_explained_variance,
        critic_combat_decisions=combat_count,
        critic_between_combat_value_loss=critic_summary.between_value_loss,
        critic_between_combat_explained_variance=critic_summary.between_explained_variance,
        critic_between_combat_decisions=between_count,
        critic_q1_loss=critic_summary.q1_loss,
        critic_q2_loss=critic_summary.q2_loss,
        critic_q3_loss=critic_summary.q3_loss,
        critic_q4_loss=critic_summary.q4_loss,
        critic_q1_ev=critic_summary.q1_ev,
        critic_q2_ev=critic_summary.q2_ev,
        critic_q3_ev=critic_summary.q3_ev,
        critic_q4_ev=critic_summary.q4_ev,
        critic_q1_mc_ev=critic_summary.q1_mc_ev,
        critic_q2_mc_ev=critic_summary.q2_mc_ev,
        critic_q3_mc_ev=critic_summary.q3_mc_ev,
        critic_q4_mc_ev=critic_summary.q4_mc_ev,
        critic_device_batch_count=len(reports.critic),
        difference_grad_cos=diff_grad_cos,
        difference_grad_conflict_fraction=diff_grad_conflict,
        difference_grad_raw_ratio=diff_grad_raw,
        difference_grad_effective_ratio=diff_grad_eff,
        effective_difference_grad_cap=options.difference_grad_cap,
        effective_critic_lambda=(
            round_stats.effective_critic_lambda
            if round_stats.effective_critic_lambda is not None
            else options.critic_lambda
        ),
        effective_combat_lambda=round_stats.effective_combat_lambda,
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


def prepare_round_work(
    model: RecipePolicy,
    groups: Sequence[Sequence[Rollout[RecipeStep]]],
    auxiliary: Sequence[Sequence[RecipeStep]],
    options: RLOOOptions,
    *,
    debug_validation: bool,
    memory: RecipeTrainingMemory,
) -> tuple[list[_PlannedEpisode[RecipeStep]], int, int, _RoundWork]:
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
    adaptive_schedules: AdaptiveScheduleState | None = None,
) -> RLOOMetrics:
    """Accumulate one batch and publish up to ppo_epochs optimizer steps."""
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    if model.critic.act_boss_heads != 4:
        raise RLOOError(
            "RL training requires a 4-head V3 critic (critic.actBossHeads=4); "
            "3-head V2 models only support read-only inference or frozen distillation teacher "
            "via 'autospire distill --teacher'"
        )
    if model.successor_head is None and options.difference_enabled:
        raise RLOOError(
            "Cannot train with differenceGradCap > 0 on a model without a SuccessorHead (set differenceGradCap: 0)"
        )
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
    first_behavior_error: float | None = None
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
            if epoch_index == 0:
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
                    adaptive_schedules=adaptive_schedules,
                )
                if epoch_index == 0:
                    cached_credit = epoch_credit
                if first_behavior_error is None and metrics.max_behavior_log_probability_error is not None:
                    first_behavior_error = metrics.max_behavior_log_probability_error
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
            if options.difference_enabled and model.successor_head is not None:
                model.advance_scene_ema(options.scene_encoder_ema_decay)
    finally:
        if cached_credit is not None:
            cached_credit.clear_device_caches()
        if cached_prepared is not None:
            cached_prepared.clear()
        if scoped_pool is not None:
            scoped_pool.shutdown(wait=True)

    assert last_metrics is not None
    return replace(
        last_metrics,
        max_behavior_log_probability_error=(
            first_behavior_error
            if first_behavior_error is not None
            else last_metrics.max_behavior_log_probability_error
        ),
        did_update=steps_performed > 0,
        optimizer_steps_performed=steps_performed,
    )

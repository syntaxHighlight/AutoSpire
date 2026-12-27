"""Whole-run Route B credit and joint policy and Critic updates."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine import packing as native_slab
from autospire.host_workers import host_workers
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.training import rloo_credit, rloo_update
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
    CriticReportHost,
    _empty_round_stats,
    _frozen_credit,
    _RoundCredit,
    critic_report_stat_width,
    unpack_critic_report_stats,
)
from autospire.training.rloo_math import (
    AdvantageSequence,
    PolicyScales,
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOMetrics,
    RLOOOptions,
    RLOOStep,
    Rollout,
    TrainingLossRequest,
    build_policy_advantage_arrays,
    checked_objective,
    compute_policy_scales,
    group_advantages,
)
from autospire.training.rloo_math import (
    PreparedEpisode as _Episode,
)
from autospire.training.rloo_math import (
    prepare_episodes as _prepare,
)
from autospire.training.rloo_plan import (
    ActorBatch as _ActorBatch,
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
)

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "group_advantages", "train_rloo",
]


def _prepare_phase_b_batch(
    model: RecipePolicy,
    batch: _ActorBatch,
    *,
    credit: _RoundCredit,
    advantages_by_episode: Mapping[int, AdvantageSequence],
    policy_scales: PolicyScales,
    include_behavior: bool,
) -> PreparedTrainingBatch:
    """Build Actor + Critic + Policy/Critic reports into ONE Pinned Slab on a host worker."""
    policy_report = rloo_update._build_policy_report_host(
        batch.blocks,
        advantages_by_episode=advantages_by_episode,
        policy_scales=policy_scales,
        include_behavior=include_behavior,
    )
    extra_integers: list[native_slab.Integer] = []
    extra_floats: list[native_slab.Float] = []
    if policy_report.metadata is not None:
        extra_floats.append(policy_report.metadata)
    critic_report: CriticReportHost | None = None
    if batch.private is not None:
        critic_report = rloo_credit._build_critic_report_host(batch.blocks, credit)
        c_ints, c_floats = critic_report.slab_columns()
        extra_integers.extend(c_ints)
        extra_floats.extend(c_floats)
    return model.prepare_training_batch(
        batch.requests,
        critic_inputs=batch.private,
        extra_integers=extra_integers,
        extra_floats=extra_floats,
        policy_report=policy_report,
        critic_report=critic_report,
    )


def _compute_update(
    model: RecipePolicy, episodes: Sequence[_Episode[RecipeStep]], *, groups: Sequence[Sequence[Rollout[RecipeStep]]],
    tied_groups: int, policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan, device: torch.device,
    sampled_critic_values: Mapping[int, NDArray[np.float32]] | None = None,
    calibrator: MemoryCalibrator | None = None, off_policy: bool = False,
    cached_credit: _RoundCredit | None = None,
    cached_prepared: list[PreparedTrainingBatch | None] | None = None,
    host_executor: ThreadPoolExecutor | None = None,
    adaptive_schedules: AdaptiveScheduleState | None = None,
) -> tuple[RLOOMetrics, bool, _RoundCredit]:
    """Accumulate gradients over all Phase B device batches at the frozen learner weights."""
    audit_behavior = debug_validation and policy_decisions > 0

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
        credit = _frozen_credit(
            model, memory_plan, options,
            debug_validation=debug_validation,
            device=device,
            sampled_critic_values=sampled_critic_values,
            cached_credit=cached_credit,
            adaptive_schedules=adaptive_schedules,
        )
        if credit.policy_advantages is None:
            credit.policy_advantages = build_policy_advantage_arrays(episodes, credit.advantages, options)
        advantages_by_episode = credit.policy_advantages
        if credit.policy_scales is None:
            credit.policy_scales = compute_policy_scales(episodes, options)
        policy_scales = credit.policy_scales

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
        include_behavior = audit_behavior or off_policy or cache_batch_metadata

        if executor is not None and batches and not reusing_prepared:
            if device.type == "cuda":
                from autospire.engine.native import load_native_extension

                load_native_extension()
            upfront = min(prefetch_depth, len(batches))
            for idx in range(upfront):
                pending_futures.append(executor.submit(
                    _prepare_phase_b_batch,
                    model, batches[idx],
                    credit=credit,
                    advantages_by_episode=advantages_by_episode,
                    policy_scales=policy_scales,
                    include_behavior=include_behavior,
                ))
            next_prefetch = upfront

        for index, batch in enumerate(batches):
            prepared_batch: PreparedTrainingBatch | None = None
            if reusing_prepared:
                assert cached_prepared is not None
                prepared_batch = cached_prepared[index]
            elif executor is not None:
                if next_prefetch <= index:
                    next_prefetch = index
                while next_prefetch < len(batches) and len(pending_futures) < prefetch_depth:
                    pending_futures.append(executor.submit(
                        _prepare_phase_b_batch,
                        model, batches[next_prefetch],
                        credit=credit,
                        advantages_by_episode=advantages_by_episode,
                        policy_scales=policy_scales,
                        include_behavior=include_behavior,
                    ))
                    next_prefetch += 1
                prepared_batch = pending_futures.popleft().result()
                while next_prefetch < len(batches) and len(pending_futures) < prefetch_depth:
                    pending_futures.append(executor.submit(
                        _prepare_phase_b_batch,
                        model, batches[next_prefetch],
                        credit=credit,
                        advantages_by_episode=advantages_by_episode,
                        policy_scales=policy_scales,
                        include_behavior=include_behavior,
                    ))
                    next_prefetch += 1
            else:
                prepared_batch = _prepare_phase_b_batch(
                    model, batch,
                    credit=credit,
                    advantages_by_episode=advantages_by_episode,
                    policy_scales=policy_scales,
                    include_behavior=include_behavior,
                )
            assert prepared_batch is not None
            if not reusing_prepared:
                prepared_batch = prepared_batch.bind_device(device)
                if cached_prepared is not None:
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
                batch, options, model,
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

    policy_loss = 0.0
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = 0.0
    combat_choice_sum = between_choice_sum = 0.0
    combat_norm_ent_sum = between_norm_ent_sum = combat_norm_count = between_norm_count = 0.0
    approx_kl_sum = clipped_sum = ppo_choice_sum = 0.0
    critic_stat_width = critic_report_stat_width(round_stats.num_heads)
    critic_flat: Sequence[float] = (0.0,) * critic_stat_width

    # Fuse policy and critic GPU metric reductions into a single D2H transfer.
    packed_parts: list[torch.Tensor] = []
    if reports.policy:
        packed_parts.append(torch.cat(reports.policy, dim=0).sum(dim=0))
    if reports.critic:
        packed_parts.append(torch.cat(reports.critic, dim=0).sum(dim=0))
    if packed_parts:
        flat = cast(list[float], torch.cat(packed_parts, dim=0).cpu().tolist())
        offset = 0
        if reports.policy:
            row = flat[offset:offset + 15]
            offset += 15
            policy_loss = row[1]
            combat_ent_sum = row[2]
            between_ent_sum = row[3]
            combat_prob_sum = row[4]
            between_prob_sum = row[5]
            combat_choice_sum = row[6]
            between_choice_sum = row[7]
            approx_kl_sum = row[8]
            clipped_sum = row[9]
            ppo_choice_sum = row[10]
            combat_norm_ent_sum = row[11]
            between_norm_ent_sum = row[12]
            combat_norm_count = row[13]
            between_norm_count = row[14]
        if reports.critic:
            critic_flat = flat[offset:offset + critic_stat_width]
            offset += critic_stat_width

    critic_summary = unpack_critic_report_stats(critic_flat, round_stats)
    value_loss = critic_summary.value_loss
    objective_value = checked_objective(policy_loss, value_loss)

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    return RLOOMetrics(
        objective_value, policy_loss, max_error, len(groups), tied_groups, policy_decisions,
        reports.policy_objective_decisions,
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
    options: RLOOOptions,
    *,
    debug_validation: bool,
    memory: RecipeTrainingMemory,
) -> tuple[list[_Episode[RecipeStep]], int, int, _RoundWork]:
    """Pure-CPU episode preparation and shape matrix construction for cross-round overlap."""
    episodes, tied_groups, policy_decisions = _prepare(
        groups, options, debug_validation=debug_validation,
    )
    work = _round_work(model, episodes, memory)
    return episodes, tied_groups, policy_decisions, work


def train_rloo(
    model: RecipePolicy, optimizer: MoonlightOptimizer, groups: Sequence[Sequence[Rollout[RecipeStep]]], *,
    options: RLOOOptions, training_memory_budget_bytes: int,
    debug_validation: bool = False,
    sampled_critic_values: Mapping[int, NDArray[np.float32]] | None = None,
    calibrator: MemoryCalibrator | None = None, off_policy: bool = False,
    precomputed: tuple[list[_Episode[RecipeStep]], int, int, _RoundWork] | None = None,
    host_executor: ThreadPoolExecutor | None = None,
    adaptive_schedules: AdaptiveScheduleState | None = None,
) -> RLOOMetrics:
    """Accumulate one batch and publish up to ppo_epochs optimizer steps."""
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    if precomputed is not None:
        episodes, tied_groups, policy_decisions, precomputed_work = precomputed
    else:
        episodes, tied_groups, policy_decisions = _prepare(
            groups, options, debug_validation=debug_validation,
        )
        precomputed_work = None
    device = model.device
    gradients_bytes = 4 * sum(param.numel() for param in model.parameters() if param.requires_grad)
    if any(layer.compute_weights is None for layer in model.scene.blocks):
        model.refresh_training_weights()
    memory = model.training_memory(memory_active(), gradients_bytes)
    if calibrator is not None:
        memory = replace(memory, calibrator=calibrator)
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=True),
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
                optimizer.zero_grad(set_to_none=True)
            try:
                metrics, has_grads, epoch_credit = _compute_update(
                    model, episodes, groups=groups, tied_groups=tied_groups,
                    policy_decisions=policy_decisions, options=options,
                    debug_validation=debug_validation, memory_plan=memory_plan,
                    device=device,
                    sampled_critic_values=sampled_critic_values,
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
                optimizer.zero_grad(set_to_none=True)
            last_metrics = metrics
            if not has_grads:
                break
            steps_performed += 1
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

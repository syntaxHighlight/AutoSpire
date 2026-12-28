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

from autospire.host_workers import host_workers
from autospire.representation.packing import SlabFloat, SlabInteger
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
    _compute_round_credit,
    _empty_round_stats,
    _RoundCredit,
    critic_report_stat_width,
    unpack_critic_report_stats,
)
from autospire.training.rloo_math import (
    AdvantageSequence,
    PolicyScales,
    PreparedEpisode,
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
    plan_recipe_minibatches as _plan_recipe_minibatches,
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
    commit_gradient_step,
)

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "group_advantages", "train_rloo",
]


def _prepare_joint_batch(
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
    extra_integers: list[SlabInteger] = []
    extra_floats: list[SlabFloat] = []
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


def _accumulate_batches(
    model: RecipePolicy,
    batches: Sequence[_ActorBatch],
    *,
    options: RLOOOptions,
    debug_validation: bool,
    audit_behavior: bool,
    off_policy: bool,
    credit: _RoundCredit,
    advantages_by_episode: Mapping[int, AdvantageSequence],
    policy_scales: PolicyScales,
    head_scales: Sequence[tuple[float, float]],
    num_heads: int,
    device: torch.device,
    calibrator: MemoryCalibrator | None,
    cached_prepared: list[PreparedTrainingBatch | None] | None,
    host_executor: ThreadPoolExecutor | None,
    batch_index_offset: int = 0,
) -> tuple[list[float], list[float], int, bool, float | None, int, int, int]:
    """Run forward/backward over one minibatch's device batches and return raw GPU moment sums."""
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
    cache_batch_metadata = options.ppo_epochs > 1
    include_behavior = audit_behavior or off_policy or cache_batch_metadata

    try:
        if executor is not None and batches and not reusing_prepared:
            if device.type == "cuda":
                from autospire.engine.native import load_native_extension

                load_native_extension()
            upfront = min(prefetch_depth, len(batches))
            for idx in range(upfront):
                pending_futures.append(executor.submit(
                    _prepare_joint_batch,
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
                        _prepare_joint_batch,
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
                        _prepare_joint_batch,
                        model, batches[next_prefetch],
                        credit=credit,
                        advantages_by_episode=advantages_by_episode,
                        policy_scales=policy_scales,
                        include_behavior=include_behavior,
                    ))
                    next_prefetch += 1
            else:
                prepared_batch = _prepare_joint_batch(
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
            sample_mem = track_mem and calibrator is not None and calibrator.should_sample()
            if sample_mem:
                base = memory_active()
                retries = memory_alloc_retries()
                sample_memory_peak()
            did_bwd, batch_error = _differentiate_device_batch(
                batch, options, model,
                head_scales=head_scales, credit=credit,
                reports=reports, debug_validation=debug_validation,
                audit_behavior=audit_behavior, off_policy=off_policy, advantages_by_episode=advantages_by_episode,
                policy_scales=policy_scales, device=device, prepared_batch=prepared_batch,
                batch_index=(batch_index_offset + index) if cache_batch_metadata else None,
            )
            if sample_mem and calibrator is not None:
                calibrator.observe(
                    batch.features, base_bytes=base, peak_bytes=sample_memory_peak(),
                    retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
                    update_weights=did_bwd,
                )
            has_signal_grad |= did_bwd
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)
    finally:
        for fut in pending_futures:
            fut.cancel()

    policy_row = [0.0] * 15
    critic_stat_width = critic_report_stat_width(num_heads)
    critic_flat = [0.0] * critic_stat_width

    packed_parts: list[torch.Tensor] = []
    if reports.policy:
        packed_parts.append(torch.cat(reports.policy, dim=0).sum(dim=0))
    if reports.critic:
        packed_parts.append(torch.cat(reports.critic, dim=0).sum(dim=0))
    if packed_parts:
        flat = cast(list[float], torch.cat(packed_parts, dim=0).cpu().tolist())
        offset = 0
        if reports.policy:
            policy_row = flat[offset:offset + 15]
            offset += 15
        if reports.critic:
            critic_flat = flat[offset:offset + critic_stat_width]
            offset += critic_stat_width

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    return (
        policy_row, critic_flat, reports.policy_objective_decisions,
        has_grads, max_error, multi_episode_batches, max_width, len(reports.critic),
    )


def _metrics_from_moments(
    *,
    policy_row: Sequence[float],
    policy_loss: float,
    critic_flat: Sequence[float],
    round_stats: rloo_credit._RoundCriticStats,
    credit: _RoundCredit,
    options: RLOOOptions,
    group_count: int,
    tied_groups: int,
    policy_decisions: int,
    policy_objective_decisions: int,
    has_grads: bool,
    max_error: float | None,
    device_batch_count: int,
    multi_episode_batches: int,
    max_width: int,
    estimated_peak_active_bytes: int,
    critic_device_batch_count: int,
    critic_report_stats: rloo_credit._RoundCriticStats | None = None,
    actor_gradient_norm: float | None = None,
    actor_gradient_clip_scale: float | None = None,
    critic_gradient_norm: float | None = None,
    critic_gradient_clip_scale: float | None = None,
) -> RLOOMetrics:
    combat_ent_sum = policy_row[2]
    between_ent_sum = policy_row[3]
    combat_prob_sum = policy_row[4]
    between_prob_sum = policy_row[5]
    combat_choice_sum = policy_row[6]
    between_choice_sum = policy_row[7]
    approx_kl_sum = policy_row[8]
    clipped_sum = policy_row[9]
    ppo_choice_sum = policy_row[10]
    combat_norm_ent_sum = policy_row[11]
    between_norm_ent_sum = policy_row[12]
    combat_norm_count = policy_row[13]
    between_norm_count = policy_row[14]

    report_stats = critic_report_stats if critic_report_stats is not None else round_stats
    critic_summary = unpack_critic_report_stats(critic_flat, report_stats)
    value_loss = critic_summary.value_loss
    objective_value = checked_objective(policy_loss, value_loss)
    critic_decisions = round_stats.critic_decisions

    return RLOOMetrics(
        objective_value, policy_loss, max_error, group_count, tied_groups, policy_decisions,
        policy_objective_decisions,
        has_grads, device_batch_count, multi_episode_batches, max_width,
        estimated_peak_active_bytes=estimated_peak_active_bytes,
        critic_value_loss=value_loss if report_stats.critic_decisions else None,
        critic_explained_variance=critic_summary.explained_variance,
        critic_decisions=critic_decisions,
        critic_combat_value_loss=critic_summary.combat_value_loss,
        critic_combat_explained_variance=critic_summary.combat_explained_variance,
        critic_combat_decisions=round_stats.combat_count,
        critic_between_combat_value_loss=critic_summary.between_value_loss,
        critic_between_combat_explained_variance=critic_summary.between_explained_variance,
        critic_between_combat_decisions=round_stats.between_count,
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
        actor_gradient_norm=actor_gradient_norm,
        actor_gradient_clip_scale=actor_gradient_clip_scale,
        critic_gradient_norm=critic_gradient_norm,
        critic_gradient_clip_scale=critic_gradient_clip_scale,
        critic_device_batch_count=critic_device_batch_count,
        effective_critic_lambda=(
            round_stats.effective_critic_lambda
            if round_stats.effective_critic_lambda is not None
            else options.critic_lambda
        ),
        effective_combat_lambda=round_stats.effective_combat_lambda,
        between_causal_beta=round_stats.between_causal_beta,
        between_critic_mix=options.between_critic_mix,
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
    credit: _RoundCredit | None = None
    try:
        credit = _compute_round_credit(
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
        (
            policy_row, critic_flat, policy_obj_decs,
            has_grads, max_error, multi_ep, max_width, critic_batches,
        ) = _accumulate_batches(
            model, memory_plan.shared_batches,
            options=options,
            debug_validation=debug_validation,
            audit_behavior=audit_behavior,
            off_policy=off_policy,
            credit=credit,
            advantages_by_episode=advantages_by_episode,
            policy_scales=policy_scales,
            head_scales=round_stats.head_scales,
            num_heads=round_stats.num_heads,
            device=device,
            calibrator=calibrator,
            cached_prepared=cached_prepared,
            host_executor=host_executor,
        )
    except BaseException:
        if cached_credit is None and credit is not None:
            credit.clear_device_caches()
        raise

    metrics = _metrics_from_moments(
        policy_row=policy_row,
        policy_loss=policy_row[1],
        critic_flat=critic_flat,
        round_stats=round_stats,
        credit=credit,
        options=options,
        group_count=len(groups),
        tied_groups=tied_groups,
        policy_decisions=policy_decisions,
        policy_objective_decisions=policy_obj_decs,
        has_grads=has_grads,
        max_error=max_error,
        device_batch_count=len(memory_plan.shared_batches),
        multi_episode_batches=multi_ep,
        max_width=max_width,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
        critic_device_batch_count=critic_batches,
    )
    return metrics, has_grads, credit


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
    if options.update_minibatches <= 1 or len(groups) < 2:
        memory_plan = _plan_recipe_update(
            model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
            optimizer_peak_bytes=memory.optimizer_peak(muon=True),
            precomputed_work=precomputed_work,
        )
        full_blocks = memory_plan.episodes
        peak_bytes = memory_plan.peak_bytes
        mb_plans = ((tuple(episodes), memory_plan),)
    else:
        full_blocks, peak_bytes, mb_plans = _plan_recipe_minibatches(
            model, episodes, groups,
            num_minibatches=options.update_minibatches,
            memory=memory,
            budget_bytes=training_memory_budget_bytes,
            optimizer_peak_bytes=memory.optimizer_peak(muon=True),
            precomputed_work=precomputed_work,
        )
    if len(mb_plans) == 1:
        memory_plan = mb_plans[0][1]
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

    # Multi-minibatch path: compute round-wide credit once, then step once per stratified minibatch.
    audit_behavior = debug_validation and policy_decisions > 0
    full_credit_plan = _RecipeMemoryPlan(full_blocks, peak_bytes, ())
    credit: _RoundCredit | None = None
    mb_cached_prepared: list[list[PreparedTrainingBatch | None] | None] = [
        ([None] * len(mb_plan.shared_batches) if options.ppo_epochs > 1 and mb_plan.shared_batches else None)
        for _, mb_plan in mb_plans
    ]
    total_shared_batches = sum(len(mb_plan.shared_batches) for _, mb_plan in mb_plans)
    scoped_pool = None
    if host_executor is None and device.type == "cuda" and total_shared_batches:
        scoped_pool = ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-host")
    active_executor = host_executor if host_executor is not None else scoped_pool
    last_metrics = None
    first_behavior_error = None
    steps_performed = 0
    try:
        credit = _compute_round_credit(
            model, full_credit_plan, options,
            debug_validation=debug_validation,
            device=device,
            sampled_critic_values=sampled_critic_values,
            cached_credit=None,
            adaptive_schedules=adaptive_schedules,
        )
        if credit.policy_advantages is None:
            credit.policy_advantages = build_policy_advantage_arrays(episodes, credit.advantages, options)
        advantages_by_episode = credit.policy_advantages
        round_stats = (
            credit.round_stats
            if credit.round_stats is not None
            else _empty_round_stats(model.critic.act_boss_heads)
        )
        num_heads = round_stats.num_heads
        critic_stat_width = critic_report_stat_width(num_heads)
        mb_scales = [
            (
                compute_policy_scales(mb_eps, options),
                rloo_credit.head_scales_for_episodes(mb_eps, credit, num_heads=num_heads),
            )
            for mb_eps, _ in mb_plans
        ]
        batch_offsets: list[int] = []
        cursor = 0
        for _, mb_plan in mb_plans:
            batch_offsets.append(cursor)
            cursor += len(mb_plan.shared_batches)

        early_stopped = False
        for epoch_index in range(options.ppo_epochs):
            ep_policy_row = [0.0] * 15
            ep_critic_flat = [0.0] * critic_stat_width
            ep_policy_loss_sum = 0.0
            ep_obj_decs = 0
            ep_batch_count = 0
            ep_multi_ep = 0
            ep_max_width = 0
            ep_critic_batches = 0
            ep_mb_executed = 0
            ep_any_grads = False
            ep_max_error: float | None = None
            actor_norms: list[float] = []
            critic_norms: list[float] = []
            actor_clips: list[float] = []
            critic_clips: list[float] = []
            ep_executed_episodes: list[PreparedEpisode[RecipeStep]] = []
            early_stop_kl: float | None = None
            early_stop_clip: float | None = None

            for mb_index, ((mb_eps, mb_plan), (mb_p_scales, mb_h_scales)) in enumerate(
                zip(mb_plans, mb_scales, strict=True),
            ):
                optimizer.zero_grad(set_to_none=True)
                mb_off_policy = off_policy or (epoch_index > 0) or (mb_index > 0)
                try:
                    (
                        mb_row, mb_critic, mb_obj_decs,
                        mb_has_grads, mb_err, mb_multi_ep, mb_max_w, mb_c_batches,
                    ) = _accumulate_batches(
                        model, mb_plan.shared_batches,
                        options=options,
                        debug_validation=debug_validation,
                        audit_behavior=audit_behavior and epoch_index == 0 and mb_index == 0,
                        off_policy=mb_off_policy,
                        credit=credit,
                        advantages_by_episode=advantages_by_episode,
                        policy_scales=mb_p_scales,
                        head_scales=mb_h_scales,
                        num_heads=num_heads,
                        device=device,
                        calibrator=calibrator,
                        cached_prepared=mb_cached_prepared[mb_index],
                        host_executor=active_executor,
                        batch_index_offset=batch_offsets[mb_index],
                    )
                    if first_behavior_error is None and mb_err is not None:
                        first_behavior_error = mb_err
                    if mb_err is not None:
                        ep_max_error = mb_err if ep_max_error is None else max(ep_max_error, mb_err)
                    mb_ppo_choices = mb_row[10]
                    mb_kl = mb_row[8] / mb_ppo_choices if mb_ppo_choices > 0 else None
                    if (
                        (epoch_index > 0 or mb_index > 0)
                        and options.target_kl is not None
                        and mb_kl is not None
                        and mb_kl > options.target_kl
                    ):
                        early_stopped = True
                        early_stop_kl = mb_kl
                        early_stop_clip = mb_row[9] / mb_ppo_choices if mb_ppo_choices > 0 else None
                        if last_metrics is not None and ep_mb_executed == 0:
                            last_metrics = replace(
                                last_metrics,
                                approx_kl=mb_kl,
                                clip_fraction=early_stop_clip,
                            )
                        break
                    if mb_has_grads:
                        grad_stats = commit_gradient_step(
                            model,
                            optimizer,
                            max_grad_norm=options.max_grad_norm,
                            critic_max_grad_norm=options.critic_max_grad_norm,
                            debug_validation=debug_validation,
                            critic_only=not options.policy_update_enabled,
                        )
                        steps_performed += 1
                        if grad_stats.actor_gradient_norm is not None:
                            actor_norms.append(grad_stats.actor_gradient_norm)
                        if grad_stats.critic_gradient_norm is not None:
                            critic_norms.append(grad_stats.critic_gradient_norm)
                        if grad_stats.actor_gradient_clip_scale is not None:
                            actor_clips.append(grad_stats.actor_gradient_clip_scale)
                        if grad_stats.critic_gradient_clip_scale is not None:
                            critic_clips.append(grad_stats.critic_gradient_clip_scale)
                finally:
                    optimizer.zero_grad(set_to_none=True)

                for i in range(15):
                    ep_policy_row[i] += mb_row[i]
                for i in range(critic_stat_width):
                    ep_critic_flat[i] += mb_critic[i]
                ep_policy_loss_sum += mb_row[1]
                ep_obj_decs += mb_obj_decs
                ep_batch_count += len(mb_plan.shared_batches)
                ep_multi_ep += mb_multi_ep
                ep_max_width = max(ep_max_width, mb_max_w)
                ep_critic_batches += mb_c_batches
                ep_any_grads |= mb_has_grads
                ep_mb_executed += 1
                ep_executed_episodes.extend(mb_eps)

            if ep_mb_executed > 0:
                avg_critic_flat = list(ep_critic_flat)
                for h in range(num_heads):
                    avg_critic_flat[h] /= ep_mb_executed
                report_stats = (
                    round_stats
                    if ep_mb_executed == len(mb_plans)
                    else rloo_credit.round_stats_for_episodes(ep_executed_episodes, credit, round_stats)
                )
                last_metrics = _metrics_from_moments(
                    policy_row=ep_policy_row,
                    policy_loss=ep_policy_loss_sum / ep_mb_executed,
                    critic_flat=avg_critic_flat,
                    round_stats=round_stats,
                    credit=credit,
                    options=options,
                    group_count=len(groups),
                    tied_groups=tied_groups,
                    policy_decisions=policy_decisions,
                    policy_objective_decisions=ep_obj_decs,
                    has_grads=ep_any_grads,
                    max_error=ep_max_error,
                    device_batch_count=ep_batch_count,
                    multi_episode_batches=ep_multi_ep,
                    max_width=ep_max_width,
                    estimated_peak_active_bytes=peak_bytes,
                    critic_device_batch_count=ep_critic_batches,
                    critic_report_stats=report_stats,
                    actor_gradient_norm=sum(actor_norms) / len(actor_norms) if actor_norms else None,
                    actor_gradient_clip_scale=min(actor_clips) if actor_clips else None,
                    critic_gradient_norm=sum(critic_norms) / len(critic_norms) if critic_norms else None,
                    critic_gradient_clip_scale=min(critic_clips) if critic_clips else None,
                )
                if early_stop_kl is not None:
                    merged_kl = (
                        early_stop_kl
                        if last_metrics.approx_kl is None
                        else max(last_metrics.approx_kl, early_stop_kl)
                    )
                    merged_clip = (
                        last_metrics.clip_fraction
                        if early_stop_clip is None
                        else (
                            early_stop_clip
                            if last_metrics.clip_fraction is None
                            else max(last_metrics.clip_fraction, early_stop_clip)
                        )
                    )
                    last_metrics = replace(last_metrics, approx_kl=merged_kl, clip_fraction=merged_clip)
            if early_stopped or not ep_any_grads:
                break
    finally:
        if credit is not None:
            credit.clear_device_caches()
        for cache_list in mb_cached_prepared:
            if cache_list is not None:
                cache_list.clear()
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

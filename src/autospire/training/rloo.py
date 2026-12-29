"""Whole-run Route B credit and joint policy and Critic updates."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from math import sqrt
from typing import cast

import torch

from autospire.host_workers import host_workers
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.packing import SlabFloat
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.training import rloo_credit, rloo_update
from autospire.training._support import (
    memory_active,
    memory_alloc_retries,
    memory_device_total,
    sample_memory_peak,
)
from autospire.training.batching import MemoryCalibrator, RecipeTrainingMemory
from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo_credit import (
    CRITIC_STAT_WIDTH,
    CriticReportHost,
    ForkRankPair,
    _compute_round_credit,
    _RoundCredit,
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
    commit_gradient_step,
)

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "group_advantages", "train_rloo", "_plan_recipe_update",
]


def _prepare_joint_batch(
    model: RecipePolicy,
    batch: _ActorBatch,
    *,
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
    extra_floats: list[SlabFloat] = []
    if policy_report.metadata is not None:
        extra_floats.append(policy_report.metadata)
    critic_report: CriticReportHost | None = None
    if batch.private is not None:
        critic_report = rloo_credit._build_critic_report_host(batch.blocks)
        extra_floats.append(critic_report.metadata)
    return model.prepare_training_batch(
        batch.requests,
        critic_inputs=batch.private,
        extra_floats=extra_floats,
        policy_report=policy_report,
        critic_report=critic_report,
    )


def _track_calibrator_memory(device: torch.device) -> bool:
    return device.type == "cuda"


def _accumulate_batches(
    model: RecipePolicy,
    batches: Sequence[_ActorBatch],
    *,
    options: RLOOOptions,
    debug_validation: bool,
    audit_behavior: bool,
    off_policy: bool,
    advantages_by_episode: Mapping[int, AdvantageSequence],
    policy_scales: PolicyScales,
    minibatch_critic_weight_sum: float,
    device: torch.device,
    calibrator: MemoryCalibrator | None,
    cached_prepared: list[PreparedTrainingBatch | None] | None,
    host_executor: ThreadPoolExecutor | None,
) -> tuple[list[float], list[float], int, bool, float | None, int, int, int]:
    """Run forward/backward over one minibatch's device batches and return raw GPU moment sums."""
    reusing_prepared = cached_prepared is not None and len(cached_prepared) == len(batches) and all(
        item is not None for item in cached_prepared
    )
    executor = host_executor if batches else None
    pending_futures: deque[Future[PreparedTrainingBatch]] = deque()
    next_prefetch = 0
    prefetch_depth = 3
    track_mem = calibrator is not None and _track_calibrator_memory(device)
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
                        advantages_by_episode=advantages_by_episode,
                        policy_scales=policy_scales,
                        include_behavior=include_behavior,
                    ))
                    next_prefetch += 1
            else:
                prepared_batch = _prepare_joint_batch(
                    model, batch,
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
                minibatch_critic_weight_sum=minibatch_critic_weight_sum, reports=reports,
                debug_validation=debug_validation, audit_behavior=audit_behavior,
                off_policy=off_policy, prepared_batch=prepared_batch,
            )
            if sample_mem and calibrator is not None:
                # Calibrate joint Actor+Critic memory weights only when Actor autograd actually ran;
                # critic-only warmup skips Actor saved activations and would under-calibrate joint batches.
                policy_report = prepared_batch.policy_report
                joint_backward = (
                    did_bwd
                    and options.policy_update_enabled
                    and policy_report is not None
                    and policy_report.has_policy_signal
                )
                calibrator.observe(
                    batch.features, base_bytes=base, peak_bytes=sample_memory_peak(),
                    retries_delta=memory_alloc_retries() - retries, total_vram_bytes=total_vram,
                    update_weights=joint_backward,
                )
            has_signal_grad |= did_bwd
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)
    finally:
        for fut in pending_futures:
            fut.cancel()

    policy_row = [0.0] * 15
    critic_flat = [0.0] * CRITIC_STAT_WIDTH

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
            critic_flat = flat[offset:offset + CRITIC_STAT_WIDTH]
            offset += CRITIC_STAT_WIDTH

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

    overall, combat, between = unpack_critic_report_stats(critic_flat)
    objective_value = checked_objective(policy_loss, overall.value_loss or 0.0)

    return RLOOMetrics(
        objective_value, policy_loss, max_error, group_count, tied_groups, policy_decisions,
        policy_objective_decisions,
        has_grads, device_batch_count, multi_episode_batches, max_width,
        estimated_peak_active_bytes=estimated_peak_active_bytes,
        critic_value_loss=overall.value_loss,
        critic_brier_score=overall.brier_score,
        critic_explained_variance=overall.explained_variance,
        critic_decisions=overall.count,
        critic_combat_value_loss=combat.value_loss,
        critic_combat_brier_score=combat.brier_score,
        critic_combat_explained_variance=combat.explained_variance,
        critic_combat_decisions=combat.count,
        critic_between_combat_value_loss=between.value_loss,
        critic_between_combat_brier_score=between.brier_score,
        critic_between_combat_explained_variance=between.explained_variance,
        critic_between_combat_decisions=between.count,
        actor_gradient_norm=actor_gradient_norm,
        actor_gradient_clip_scale=actor_gradient_clip_scale,
        critic_gradient_norm=critic_gradient_norm,
        critic_gradient_clip_scale=critic_gradient_clip_scale,
        critic_device_batch_count=critic_device_batch_count,
        effective_combat_lambda=options.combat_lambda,
        between_causal_beta=options.between_causal_beta,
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
        combat_exit_value_jump=credit.diagnostics.combat_exit_value_jump,
        between_control_variate_corr=credit.diagnostics.between_control_variate_corr,
        fork_rate=credit.fork_count / group_count if credit.fork_count and group_count else None,
        fork_divergence_rate=credit.fork_divergence_rate,
        critic_fork_rank_accuracy=credit.fork_rank_accuracy,
        credit_diagnostics=credit.diagnostics.summary(),
        mean_abs_advantage=credit.mean_abs_advantage,
        nonzero_advantage_fraction=credit.nonzero_advantage_fraction,
    )


_FORK_RANK_CHUNK_PAIRS = 8


def _accumulate_fork_rank_loss(
    model: RecipePolicy,
    pairs: Sequence[ForkRankPair],
    *,
    weight: float,
    device: torch.device,
    chunk_pairs: int = _FORK_RANK_CHUNK_PAIRS,
) -> bool:
    """Apply memory-bounded pairwise counterfactual ranking BCE to post-fork sibling states (Critic-only)."""
    if weight <= 0.0 or not pairs:
        return False
    total_pairs = len(pairs)
    step_pairs = max(1, min(_FORK_RANK_CHUNK_PAIRS, chunk_pairs))
    loss_accum = torch.zeros((), dtype=torch.float32, device=device)
    for start in range(0, total_pairs, step_pairs):
        chunk = pairs[start:start + step_pairs]
        steps: list[RecipeStep] = []
        private: list[CriticInputs] = []
        labels: list[float] = []
        for pair in chunk:
            steps.append(pair.parent_step)
            steps.append(pair.child_step)
            private.append(pair.parent_critic)
            private.append(pair.child_critic)
            labels.append(pair.parent_won)
        requests = [(steps, tuple(range(len(steps))), (False,) * len(steps))]
        losses = model.training_batch_losses(requests, critic_inputs=private, policy_grad=False)
        assert losses.critic_logits is not None
        logits = losses.critic_logits.float().view(-1, 2)
        diff = logits[:, 0] - logits[:, 1]
        target = torch.tensor(labels, dtype=torch.float32, device=device)
        rank_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            diff, target, reduction="sum",
        ) * (weight / total_pairs)
        loss_accum = loss_accum + rank_loss.detach()
        rank_loss.backward()
    if not bool(torch.isfinite(loss_accum).item()):
        raise RLOOError("Nonfinite Critic fork counterfactual ranking loss")
    return True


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
    sampled_critic_values: Mapping[int, float] | None = None,
    collect_curriculum: bool = False,
    calibrator: MemoryCalibrator | None = None, off_policy: bool = False,
    precomputed: tuple[list[_Episode[RecipeStep]], int, int, _RoundWork] | None = None,
    host_executor: ThreadPoolExecutor | None = None,
) -> RLOOMetrics:
    """Freeze credit once, then run PPO over complete, group-stratified minibatches."""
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
    full_blocks, peak_bytes, mb_plans = _plan_recipe_minibatches(
        model, episodes, groups, num_minibatches=options.update_minibatches,
        memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=True),
        precomputed_work=precomputed_work,
    )
    credit = _compute_round_credit(
        model, _RecipeMemoryPlan(full_blocks, peak_bytes, ()), options, sampled_critic_values=sampled_critic_values,
        curriculum_groups=groups if collect_curriculum else (),
    )
    advantages = build_policy_advantage_arrays(episodes, credit.advantages)
    mb_scales = [compute_policy_scales(mb_eps, options) for mb_eps, _ in mb_plans]
    mb_cached_prepared: list[list[PreparedTrainingBatch | None] | None] = [
        [None] * len(plan.shared_batches) if options.ppo_epochs > 1 else None for _, plan in mb_plans
    ]
    scoped_pool = None
    if host_executor is None and device.type == "cuda" and full_blocks:
        scoped_pool = ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-host")
    active_executor = host_executor if host_executor is not None else scoped_pool
    last_metrics: RLOOMetrics | None = None
    first_behavior_error = None
    steps_performed = 0
    initial_actor_steps = optimizer.actor_step_count
    stop_kl = stop_clip = None
    try:
        optimizer.zero_grad(set_to_none=True)
        for _ in range(options.ppo_epochs):
            policy_row = [0.0] * 15
            critic_flat = [0.0] * CRITIC_STAT_WIDTH
            objective_decisions = batch_count = critic_batches = multi_episode = max_width = 0
            actor_norms: list[float] = []
            critic_norms: list[float] = []
            actor_clips: list[float] = []
            critic_clips: list[float] = []
            executed = 0
            for index, (mb_eps, plan) in enumerate(mb_plans):
                lagged = off_policy or optimizer.actor_step_count != initial_actor_steps
                try:
                    mb_weight_sum = (
                        sum(
                            ep.critic.weight_sum if ep.critic is not None else sqrt(len(ep.steps))
                            for ep in mb_eps if ep.steps
                        )
                        or 1.0
                    )
                    (
                        row, critic, active, has_grads, error, multi, width, n_critic,
                    ) = _accumulate_batches(
                        model, plan.shared_batches, options=options, debug_validation=debug_validation,
                        audit_behavior=debug_validation and not lagged and policy_decisions > 0,
                        off_policy=lagged, advantages_by_episode=advantages, policy_scales=mb_scales[index],
                        minibatch_critic_weight_sum=mb_weight_sum,
                        device=device,
                        calibrator=calibrator, cached_prepared=mb_cached_prepared[index], host_executor=active_executor,
                    )
                    if error is not None and first_behavior_error is None:
                        first_behavior_error = error
                    checked_objective(row[1], critic[2] + critic[7])
                    # Even the first minibatch can be stale under Lag-1. Never publish
                    # its gradients or advance either optimizer clock on a rejected batch.
                    if row[10] and options.target_kl is not None and row[8] / row[10] > options.target_kl:
                        stop_kl = row[8] / row[10]
                        stop_clip = row[9] / row[10]
                        break
                    if credit.fork_rank_pairs and options.critic_fork_rank_weight > 0.0:
                        mb_indices = {ep.index for ep in mb_eps}
                        mb_pairs = [p for p in credit.fork_rank_pairs if p.parent_episode_index in mb_indices]
                        if mb_pairs:
                            has_grads = _accumulate_fork_rank_loss(
                                model, mb_pairs, weight=options.critic_fork_rank_weight, device=device,
                                chunk_pairs=max(1, min(_FORK_RANK_CHUNK_PAIRS, width)),
                            ) or has_grads
                    if has_grads:
                        grad_stats = commit_gradient_step(
                            model, optimizer, max_grad_norm=options.max_grad_norm,
                            critic_max_grad_norm=options.critic_max_grad_norm, debug_validation=debug_validation,
                            critic_only=active == 0,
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
                for i, value in enumerate(row):
                    policy_row[i] += value
                for i, value in enumerate(critic):
                    critic_flat[i] += value
                objective_decisions += active
                batch_count += len(plan.shared_batches)
                multi_episode += multi
                max_width = max(max_width, width)
                critic_batches += n_critic
                executed += 1

            if executed or last_metrics is None:
                last_metrics = _metrics_from_moments(
                    policy_row=policy_row, policy_loss=policy_row[1] / max(1, executed), critic_flat=critic_flat,
                    credit=credit, options=options, group_count=len(groups), tied_groups=tied_groups,
                    policy_decisions=policy_decisions, policy_objective_decisions=objective_decisions,
                    has_grads=steps_performed > 0, max_error=first_behavior_error,
                    device_batch_count=batch_count, multi_episode_batches=multi_episode,
                    max_width=max_width, estimated_peak_active_bytes=peak_bytes, critic_device_batch_count=critic_batches,
                    actor_gradient_norm=sum(actor_norms) / len(actor_norms) if actor_norms else None,
                    actor_gradient_clip_scale=min(actor_clips) if actor_clips else None,
                    critic_gradient_norm=sum(critic_norms) / len(critic_norms) if critic_norms else None,
                    critic_gradient_clip_scale=min(critic_clips) if critic_clips else None,
                )
            if stop_kl is not None or not steps_performed:
                break
    finally:
        if scoped_pool is not None:
            scoped_pool.shutdown(wait=True)
    assert last_metrics is not None
    return replace(
        last_metrics, optimizer_steps_performed=steps_performed,
        curriculum_observations=credit.curriculum_observations,
        actor_steps_performed=optimizer.actor_step_count - initial_actor_steps,
        kl_early_stop=stop_kl is not None,
        approx_kl=stop_kl if stop_kl is not None else last_metrics.approx_kl,
        clip_fraction=stop_clip if stop_clip is not None else last_metrics.clip_fraction,
    )

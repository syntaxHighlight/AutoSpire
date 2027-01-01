"""Whole-run V7 decoupled PPO + dual-timescale SMDP GAE + HL-Gauss Critic training step."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS
from autospire.host_workers import host_workers
from autospire.representation.packing import SlabFloat
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.sampling_policy import SamplingPolicy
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
    CRITIC_DOMAIN_WIDTH,
    CRITIC_STAT_WIDTH,
    CriticReportHost,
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
    POLICY_CORE_WIDTH,
    POLICY_REPORT_WIDTH,
    ProximalBatch,
    _differentiate_device_batch,
    _Reports,
    commit_gradient_step,
)

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "train_rloo", "_plan_recipe_update",
]

_CHARACTER_NAMES = DEFAULT_CHARACTER_EXPERT_CHARACTERS


def _proximal_mode() -> Literal["prepass", "jit"]:
    mode = os.environ.get("AUTOSPIRE_PROXIMAL_MODE", "prepass").strip().lower()
    if mode == "prepass":
        return "prepass"
    if mode == "jit":
        return "jit"
    raise ValueError(f"AUTOSPIRE_PROXIMAL_MODE must be 'prepass' or 'jit', got {mode!r}")


@torch.no_grad()
def _compute_proximal_logps(
    model: RecipePolicy,
    mb_plans: Sequence[tuple[Sequence[_Episode[RecipeStep]], _RecipeMemoryPlan]],
    *,
    device: torch.device,
    host_executor: ThreadPoolExecutor | None = None,
    start_minibatch: int = 0,
) -> dict[tuple[int, int], ProximalBatch]:
    """Snapshot frozen proximal log ν(·|s) once before MB0, staying GPU-resident per microbatch.

    Returns batch-aligned FP32 chosen-action log-probs (for importance ratio w_t = ν/μ) and
    full-action log-probs (for exact zero-variance D_KL(ν || π) without μ bias), keyed by
    `(minibatch_index, batch_index)` with zero host roundtrip.
    """
    target_plans = mb_plans[start_minibatch:]
    if not target_plans:
        return {}

    proximal_batches: dict[tuple[int, int], ProximalBatch] = {}
    work_items: list[tuple[int, int, _ActorBatch]] = []
    for rel_mb_idx, (_, plan) in enumerate(target_plans):
        mb_idx = start_minibatch + rel_mb_idx
        for batch_idx, batch in enumerate(plan.shared_batches):
            if any(block.episode.choices[pos] for block in batch.blocks for pos in block.positions):
                work_items.append((mb_idx, batch_idx, batch))

    if not work_items:
        return proximal_batches

    pending_futures: deque[Future[PreparedTrainingBatch]] = deque()
    prefetch_depth = 6
    next_prefetch = 0

    try:
        if host_executor is not None:
            if device.type == "cuda":
                from autospire.engine.native import load_native_extension

                load_native_extension()
            upfront = min(prefetch_depth, len(work_items))
            for idx in range(upfront):
                pending_futures.append(host_executor.submit(
                    model.prepare_training_batch,
                    work_items[idx][2].requests,
                    critic_inputs=None,
                ))
            next_prefetch = upfront

        with model.frozen_weights():
            for mb_idx, batch_idx, batch in work_items:
                if host_executor is not None:
                    prepared = pending_futures.popleft().result()
                    while next_prefetch < len(work_items) and len(pending_futures) < prefetch_depth:
                        pending_futures.append(host_executor.submit(
                            model.prepare_training_batch,
                            work_items[next_prefetch][2].requests,
                            critic_inputs=None,
                        ))
                        next_prefetch += 1
                else:
                    prepared = model.prepare_training_batch(
                        batch.requests,
                        critic_inputs=None,
                    )
                bound = prepared.bind_device(device)
                if bound.packed is not None and bound.packed.policy_count > 0:
                    selected_lp, all_lp = model.proximal_batch_log_probs(
                        bound.packed,
                        attention=bound.attention,
                        uploaded=bound.uploaded,
                        policy_inv_order=bound.policy_inv_order,
                    )
                    proximal_batches[(mb_idx, batch_idx)] = ProximalBatch(
                        selected_logps=selected_lp,
                        all_logps=all_lp,
                    )
    finally:
        for fut in pending_futures:
            fut.cancel()

    return proximal_batches


def _prepare_joint_batch(
    model: RecipePolicy,
    batch: _ActorBatch,
    *,
    advantages_by_episode: Mapping[int, AdvantageSequence],
    lambda_returns_by_episode: Mapping[int, NDArray[np.float64]],
    macro_returns_by_episode: Mapping[int, NDArray[np.float64]],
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
        critic_report = rloo_credit._build_critic_report_host(
            batch.blocks, lambda_returns_by_episode, macro_returns_by_episode,
        )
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


def _learner_microbatch_backpressure_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_LEARNER_MICROBATCH_BACKPRESSURE", "1") != "0"


class _CrossMinibatchPrefetcher:
    """Overlap CPU slab packing across minibatch boundaries so GPU never stalls between steps."""

    def __init__(
        self,
        executor: ThreadPoolExecutor,
        model: RecipePolicy,
        mb_plans: Sequence[tuple[Sequence[_Episode[RecipeStep]], _RecipeMemoryPlan]],
        *,
        advantages_by_episode: Mapping[int, AdvantageSequence],
        lambda_returns_by_episode: Mapping[int, NDArray[np.float64]],
        macro_returns_by_episode: Mapping[int, NDArray[np.float64]],
        mb_scales: Sequence[PolicyScales],
        off_policy: bool,
        debug_validation: bool,
        cache_batch_metadata: bool,
        device: torch.device,
        prefetch_depth: int = 6,
        pre_submitted: Mapping[tuple[int, int], Future[PreparedTrainingBatch]] | None = None,
    ) -> None:
        self._executor = executor
        self._model = model
        self._advantages = advantages_by_episode
        self._lambda_returns = lambda_returns_by_episode
        self._macro_returns = macro_returns_by_episode
        self._mb_scales = mb_scales
        self._prefetch_depth = max(1, prefetch_depth)
        self._inflight: dict[tuple[int, int], Future[PreparedTrainingBatch]] = (
            dict(pre_submitted) if pre_submitted is not None else {}
        )
        self._queue: list[tuple[int, int, _ActorBatch, bool]] = []
        for mb_idx, (_, plan) in enumerate(mb_plans):
            lagged = off_policy or mb_idx > 0
            include_behavior = lagged or debug_validation or cache_batch_metadata
            for batch_idx, batch in enumerate(plan.shared_batches):
                if (mb_idx, batch_idx) not in self._inflight:
                    self._queue.append((mb_idx, batch_idx, batch, include_behavior))
        self._next_submit = 0
        if device.type == "cuda" and self._queue:
            from autospire.engine.native import load_native_extension

            load_native_extension()
        self._fill()

    def _fill(self) -> None:
        while self._next_submit < len(self._queue) and len(self._inflight) < self._prefetch_depth:
            mb_idx, batch_idx, batch, include_behavior = self._queue[self._next_submit]
            self._next_submit += 1
            key = (mb_idx, batch_idx)
            self._inflight[key] = self._executor.submit(
                _prepare_joint_batch,
                self._model,
                batch,
                advantages_by_episode=self._advantages,
                lambda_returns_by_episode=self._lambda_returns,
                macro_returns_by_episode=self._macro_returns,
                policy_scales=self._mb_scales[mb_idx],
                include_behavior=include_behavior,
            )

    def pop(self, mb_idx: int, batch_idx: int) -> PreparedTrainingBatch:
        fut = self._inflight.pop((mb_idx, batch_idx))
        self._fill()
        return fut.result()

    def cancel_all(self) -> None:
        for fut in self._inflight.values():
            fut.cancel()
        self._inflight.clear()


def _accumulate_batches(
    model: RecipePolicy,
    batches: Sequence[_ActorBatch],
    *,
    options: RLOOOptions,
    debug_validation: bool,
    audit_behavior: bool,
    off_policy: bool,
    at_proximal: bool = False,
    advantages_by_episode: Mapping[int, AdvantageSequence],
    lambda_returns_by_episode: Mapping[int, NDArray[np.float64]],
    macro_returns_by_episode: Mapping[int, NDArray[np.float64]],
    policy_scales: PolicyScales,
    minibatch_critic_step_count: float,
    device: torch.device,
    calibrator: MemoryCalibrator | None,
    cached_prepared: list[PreparedTrainingBatch | None] | None,
    host_executor: ThreadPoolExecutor | None,
    critic_trunk_grad: bool = True,
    proximal_batches: dict[tuple[int, int], ProximalBatch] | None = None,
    proximal_model: SamplingPolicy | None = None,
    epoch_prefetcher: _CrossMinibatchPrefetcher | None = None,
    minibatch_index: int = 0,
) -> tuple[list[float], list[float], int, bool, float | None, int, int, int]:
    """Run forward/backward over one minibatch's device batches and return raw GPU moment sums."""
    reusing_prepared = cached_prepared is not None and len(cached_prepared) == len(batches) and all(
        item is not None for item in cached_prepared
    )
    use_epoch_prefetcher = epoch_prefetcher is not None and not reusing_prepared
    executor = host_executor if (batches and not use_epoch_prefetcher) else None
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
    backpressure = device.type == "cuda" and _learner_microbatch_backpressure_enabled()
    pending_batch_done: torch.cuda.Event | None = None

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
                    lambda_returns_by_episode=lambda_returns_by_episode,
                    macro_returns_by_episode=macro_returns_by_episode,
                    policy_scales=policy_scales,
                    include_behavior=include_behavior,
                ))
            next_prefetch = upfront

        for index, batch in enumerate(batches):
            prepared_batch: PreparedTrainingBatch | None = None
            if reusing_prepared:
                assert cached_prepared is not None
                prepared_batch = cached_prepared[index]
            elif use_epoch_prefetcher:
                assert epoch_prefetcher is not None
                prepared_batch = epoch_prefetcher.pop(minibatch_index, index)
            elif executor is not None:
                if next_prefetch <= index:
                    next_prefetch = index
                while next_prefetch < len(batches) and len(pending_futures) < prefetch_depth:
                    pending_futures.append(executor.submit(
                        _prepare_joint_batch,
                        model, batches[next_prefetch],
                        advantages_by_episode=advantages_by_episode,
                        lambda_returns_by_episode=lambda_returns_by_episode,
                        macro_returns_by_episode=macro_returns_by_episode,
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
                        lambda_returns_by_episode=lambda_returns_by_episode,
                        macro_returns_by_episode=macro_returns_by_episode,
                        policy_scales=policy_scales,
                        include_behavior=include_behavior,
                    ))
                    next_prefetch += 1
            else:
                prepared_batch = _prepare_joint_batch(
                    model, batch,
                    advantages_by_episode=advantages_by_episode,
                    lambda_returns_by_episode=lambda_returns_by_episode,
                    macro_returns_by_episode=macro_returns_by_episode,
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
            if pending_batch_done is not None:
                pending_batch_done.synchronize()
            prox_batch: ProximalBatch | None = None
            if off_policy and not at_proximal and options.policy_update_enabled:
                if proximal_batches is not None:
                    key = (minibatch_index, index)
                    prox_batch = (
                        proximal_batches.pop(key, None)
                        if options.ppo_epochs == 1
                        else proximal_batches.get(key)
                    )
                elif (
                    proximal_model is not None
                    and prepared_batch.packed is not None
                    and prepared_batch.packed.policy_count > 0
                ):
                    sel_lp, all_lp = proximal_model.proximal_batch_log_probs(
                        prepared_batch.packed,
                        attention=prepared_batch.attention,
                        uploaded=prepared_batch.uploaded,
                        policy_inv_order=prepared_batch.policy_inv_order,
                    )
                    prox_batch = ProximalBatch(selected_logps=sel_lp, all_logps=all_lp)
            base = retries = 0
            sample_mem = track_mem and calibrator is not None and calibrator.should_sample()
            if sample_mem:
                base = memory_active()
                retries = memory_alloc_retries()
                sample_memory_peak()
            did_bwd, batch_error = _differentiate_device_batch(
                batch, options, model,
                minibatch_critic_step_count=minibatch_critic_step_count, reports=reports,
                debug_validation=debug_validation, audit_behavior=audit_behavior,
                off_policy=off_policy, at_proximal=at_proximal, prepared_batch=prepared_batch,
                critic_trunk_grad=critic_trunk_grad,
                proximal_batch=prox_batch,
            )
            if backpressure:
                pending_batch_done = torch.cuda.Event()
                pending_batch_done.record()
            if sample_mem and calibrator is not None:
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

    policy_row = [0.0] * POLICY_REPORT_WIDTH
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
            policy_row = flat[offset:offset + POLICY_REPORT_WIDTH]
            offset += POLICY_REPORT_WIDTH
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
    policy_executed_minibatches: int = 0,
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
    update_kl_sum = policy_row[8]
    clipped_sum = policy_row[9]
    ppo_choice_sum = policy_row[10]
    combat_norm_ent_sum = policy_row[11]
    between_norm_ent_sum = policy_row[12]
    combat_norm_count = policy_row[13]
    between_norm_count = policy_row[14]
    lag_kl_sum = policy_row[15]
    tail_loss_sum = policy_row[16]
    raw_max_gap_sum = policy_row[17]
    softcap_sat_sum = policy_row[18]
    dead_option_sum = policy_row[19]
    lag_choice_sum = policy_row[20]
    strat_multi_sum = policy_row[21]

    num_chars = len(_CHARACTER_NAMES)
    dead_by_char: dict[str, float] = {}
    for idx, name in enumerate(_CHARACTER_NAMES):
        cnt = policy_row[POLICY_CORE_WIDTH + num_chars + idx]
        if cnt > 0.0:
            dead_by_char[name] = policy_row[POLICY_CORE_WIDTH + idx] / cnt

    overall, combat, between = unpack_critic_report_stats(critic_flat)
    objective_value = checked_objective(policy_loss, overall.value_loss or 0.0)
    update_kl = update_kl_sum / ppo_choice_sum if ppo_choice_sum > 0 else None
    lag_kl = lag_kl_sum / lag_choice_sum if lag_choice_sum > 0 else None

    return RLOOMetrics(
        objective_value, policy_loss, max_error, group_count, tied_groups, policy_decisions,
        policy_objective_decisions,
        has_grads, device_batch_count, multi_episode_batches, max_width,
        estimated_peak_active_bytes=estimated_peak_active_bytes,
        critic_value_loss=overall.value_loss,
        critic_win_loss=overall.win_loss,
        critic_hp_loss=combat.hp_loss,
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
        effective_gamma=options.gamma,
        effective_gae_lambda=options.gae_lambda,
        monte_carlo_mix=options.monte_carlo_mix,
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
        approx_kl=update_kl,
        lag_kl=lag_kl,
        update_kl=update_kl,
        clip_fraction=clipped_sum / ppo_choice_sum if ppo_choice_sum > 0 else None,
        tail_barrier_loss=(
            tail_loss_sum / policy_executed_minibatches
            if options.tail_barrier_weight > 0.0 and policy_executed_minibatches > 0 else None
        ),
        raw_max_gap=raw_max_gap_sum / strat_multi_sum if strat_multi_sum > 0 else None,
        softcap_sat_frac=softcap_sat_sum / strat_multi_sum if strat_multi_sum > 0 else None,
        dead_option_frac=dead_option_sum / strat_multi_sum if strat_multi_sum > 0 else None,
        dead_option_by_character=dead_by_char,
        combat_exit_value_jump=credit.diagnostics.combat_exit_value_jump,
        credit_diagnostics=credit.diagnostics.summary(),
        mean_abs_advantage=credit.mean_abs_advantage,
        nonzero_advantage_fraction=credit.nonzero_advantage_fraction,
    )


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
    sampled_critic_values: Mapping[int, float | tuple[float, float]] | None = None,
    collect_curriculum: bool = False,
    calibrator: MemoryCalibrator | None = None, off_policy: bool = False,
    precomputed: tuple[list[_Episode[RecipeStep]], int, int, _RoundWork] | None = None,
    host_executor: ThreadPoolExecutor | None = None,
    shuffle_seed: int = 0,
    on_actor_step: Callable[[], None] | None = None,
    proximal_snapshot: SamplingPolicy | None = None,
) -> RLOOMetrics:
    """Freeze dual-timescale credit once, snapshot proximal ν if lagged, then run decoupled PPO + HL-Gauss."""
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
        shuffle_seed=shuffle_seed,
    )
    credit = _compute_round_credit(
        model, _RecipeMemoryPlan(full_blocks, peak_bytes, ()), options, sampled_critic_values=sampled_critic_values,
        curriculum_groups=groups if collect_curriculum else (),
    )
    advantages = build_policy_advantage_arrays(
        episodes, credit.advantages, std_floor=options.advantage_std_floor,
    )
    mb_scales = [compute_policy_scales(mb_eps, options) for mb_eps, _ in mb_plans]
    mb_cached_prepared: list[list[PreparedTrainingBatch | None] | None] = [
        [None] * len(plan.shared_batches) if options.ppo_epochs > 1 else None for _, plan in mb_plans
    ]
    scoped_pool = None
    if host_executor is None and device.type == "cuda" and full_blocks:
        scoped_pool = ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-host")
    active_executor = host_executor if host_executor is not None else scoped_pool
    proximal_batches: dict[tuple[int, int], ProximalBatch] | None = None
    active_proximal_model: SamplingPolicy | None = None
    last_metrics: RLOOMetrics | None = None
    first_behavior_error = None
    steps_performed = 0
    initial_actor_steps = optimizer.actor_step_count
    stop_kl = stop_clip = None
    actor_stopped = False
    mb0_pre_submitted: dict[tuple[int, int], Future[PreparedTrainingBatch]] = {}
    epoch_prefetcher: _CrossMinibatchPrefetcher | None = None
    try:
        if off_policy and options.policy_update_enabled and policy_decisions > 0:
            start_mb = 1 if options.ppo_epochs == 1 else 0
            if start_mb < len(mb_plans):
                if _proximal_mode() == "jit":
                    if proximal_snapshot is not None:
                        install_actor_weights(proximal_snapshot, model)
                        active_proximal_model = proximal_snapshot
                    else:
                        active_proximal_model = model.make_public_snapshot()
                else:
                    # Pre-submit MB0 slab packing before proximal prepass runs on MB1..N (MB0 runs
                    # at_proximal and never reads proximal_batches), so MB0 is ready immediately.
                    if active_executor is not None and start_mb == 1 and mb_plans:
                        if device.type == "cuda":
                            from autospire.engine.native import load_native_extension

                            load_native_extension()
                        for b_idx, b_item in enumerate(mb_plans[0][1].shared_batches):
                            mb0_pre_submitted[(0, b_idx)] = active_executor.submit(
                                _prepare_joint_batch,
                                model,
                                b_item,
                                advantages_by_episode=advantages,
                                lambda_returns_by_episode=credit.lambda_returns,
                                macro_returns_by_episode=credit.macro_returns,
                                policy_scales=mb_scales[0],
                                include_behavior=True,
                            )
                    proximal_batches = _compute_proximal_logps(
                        model, mb_plans, device=device,
                        host_executor=active_executor,
                        start_minibatch=start_mb,
                    )
        optimizer.zero_grad(set_to_none=True)
        for epoch_idx in range(options.ppo_epochs):
            if active_executor is not None and epoch_idx == 0 and mb_plans:
                epoch_prefetcher = _CrossMinibatchPrefetcher(
                    active_executor,
                    model,
                    mb_plans,
                    advantages_by_episode=advantages,
                    lambda_returns_by_episode=credit.lambda_returns,
                    macro_returns_by_episode=credit.macro_returns,
                    mb_scales=mb_scales,
                    off_policy=off_policy,
                    debug_validation=debug_validation,
                    cache_batch_metadata=options.ppo_epochs > 1,
                    device=device,
                    pre_submitted=mb0_pre_submitted if mb0_pre_submitted else None,
                )
                mb0_pre_submitted.clear()
            else:
                epoch_prefetcher = None
            policy_row = [0.0] * POLICY_REPORT_WIDTH
            critic_flat = [0.0] * CRITIC_STAT_WIDTH
            objective_decisions = batch_count = critic_batches = multi_episode = max_width = 0
            actor_norms: list[float] = []
            critic_norms: list[float] = []
            actor_clips: list[float] = []
            critic_clips: list[float] = []
            executed = 0
            policy_executed = 0
            for index, (mb_eps, plan) in enumerate(mb_plans):
                lagged = off_policy or optimizer.actor_step_count != initial_actor_steps
                at_proximal = off_policy and optimizer.actor_step_count == initial_actor_steps
                mb_step_count = float(sum(len(ep.steps) for ep in mb_eps if ep.steps)) or 1.0
                mb_options = replace(options, policy_update_enabled=False) if actor_stopped else options
                mb_critic_trunk_grad = (not actor_stopped) and mb_options.policy_update_enabled
                try:
                    (
                        row, critic, active, has_grads, error, multi, width, n_critic,
                    ) = _accumulate_batches(
                        model, plan.shared_batches, options=mb_options, debug_validation=debug_validation,
                        audit_behavior=debug_validation and not lagged and not actor_stopped and policy_decisions > 0,
                        off_policy=lagged, at_proximal=at_proximal, advantages_by_episode=advantages,
                        lambda_returns_by_episode=credit.lambda_returns,
                        macro_returns_by_episode=credit.macro_returns,
                        policy_scales=mb_scales[index],
                        minibatch_critic_step_count=mb_step_count,
                        device=device,
                        calibrator=calibrator, cached_prepared=mb_cached_prepared[index], host_executor=active_executor,
                        critic_trunk_grad=mb_critic_trunk_grad,
                        proximal_batches=proximal_batches,
                        proximal_model=active_proximal_model,
                        epoch_prefetcher=epoch_prefetcher,
                        minibatch_index=index,
                    )
                    if error is not None and first_behavior_error is None:
                        first_behavior_error = error
                    checked_objective(row[1], critic[2] + critic[CRITIC_DOMAIN_WIDTH + 2])
                    if (
                        not actor_stopped
                        and row[10]
                        and options.target_kl is not None
                        and row[8] / row[10] > options.target_kl
                    ):
                        # Early stop strictly on intra-round update_kl = KL(nu || pi_theta), never D_lag.
                        # Reuse the already-accumulated critic.* gradients directly (commit_gradient_step
                        # with critic_only=True discards Actor/trunk grads) instead of re-running the minibatch.
                        stop_kl = row[8] / row[10]
                        stop_clip = row[9] / row[10]
                        actor_stopped = True
                        for idx_zero in (0, 1, 8, 9, 10, 15, 16, 20):
                            row[idx_zero] = 0.0
                        active = 0
                        has_grads = n_critic > 0
                    if has_grads:
                        commit_critic_only = actor_stopped or active == 0
                        actor_steps_before = optimizer.actor_step_count
                        grad_stats = commit_gradient_step(
                            model, optimizer, max_grad_norm=options.max_grad_norm,
                            critic_max_grad_norm=options.critic_max_grad_norm, debug_validation=debug_validation,
                            critic_only=commit_critic_only,
                        )
                        steps_performed += 1
                        if (
                            not commit_critic_only
                            and on_actor_step is not None
                            and optimizer.actor_step_count > actor_steps_before
                        ):
                            on_actor_step()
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
                if not actor_stopped and active > 0:
                    policy_executed += 1

            if executed or last_metrics is None:
                last_metrics = _metrics_from_moments(
                    policy_row=policy_row, policy_loss=policy_row[1] / max(1, policy_executed), critic_flat=critic_flat,
                    credit=credit, options=options, group_count=len(groups), tied_groups=tied_groups,
                    policy_decisions=policy_decisions, policy_objective_decisions=objective_decisions,
                    has_grads=steps_performed > 0, max_error=first_behavior_error,
                    device_batch_count=batch_count, multi_episode_batches=multi_episode,
                    max_width=max_width, estimated_peak_active_bytes=peak_bytes, critic_device_batch_count=critic_batches,
                    policy_executed_minibatches=policy_executed,
                    actor_gradient_norm=sum(actor_norms) / len(actor_norms) if actor_norms else None,
                    actor_gradient_clip_scale=min(actor_clips) if actor_clips else None,
                    critic_gradient_norm=sum(critic_norms) / len(critic_norms) if critic_norms else None,
                    critic_gradient_clip_scale=min(critic_clips) if critic_clips else None,
                )
            if actor_stopped or not steps_performed:
                break
    finally:
        for fut in mb0_pre_submitted.values():
            fut.cancel()
        if epoch_prefetcher is not None:
            epoch_prefetcher.cancel_all()
        if scoped_pool is not None:
            scoped_pool.shutdown(wait=True)
    assert last_metrics is not None
    # Note: last_metrics.update_kl reflects the accepted minibatches' update_kl (without the rejected stop peak),
    # while approx_kl preserves the historical stop_kl visibility for monitoring.
    return replace(
        last_metrics, optimizer_steps_performed=steps_performed,
        curriculum_observations=credit.curriculum_observations,
        actor_steps_performed=optimizer.actor_step_count - initial_actor_steps,
        kl_early_stop=stop_kl is not None,
        approx_kl=stop_kl if stop_kl is not None else last_metrics.approx_kl,
        clip_fraction=stop_clip if stop_clip is not None else last_metrics.clip_fraction,
    )

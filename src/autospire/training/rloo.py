"""PyTorch whole-run RLOO/PPO executor with history adjoints and HL-Gauss Critic updates."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import groupby
from math import fsum, isfinite, sqrt
from typing import Protocol, cast, runtime_checkable

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

from autospire.config import normalize_character_name
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.representation.packing import (
    critic_private_record_count,
    critic_token_count,
)
from autospire.torch_model.critic import hl_gauss_cross_entropy, hl_gauss_expected_value
from autospire.training._support import SceneEncoderEMA, memory_active, trim_device_cache
from autospire.training.batch_planning import BatchCandidate, plan_batches
from autospire.training.batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.training.critic_credit import critic_credit_and_targets
from autospire.training.optimizing import MoonlightOptimizer
from autospire.training.rloo_math import (
    CriticEpisodeData as _CriticEpisode,
)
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
from kernels.torch_device import pack_indices_to_device, to_device

__all__ = [
    "RLOOBehaviorAuditError", "RLOOError", "RLOOMetrics", "RLOOModel", "RLOOOptions",
    "RLOOStep", "Rollout", "TrainingLossRequest",
    "group_advantages", "train_rloo",
]

_MAX_PPO_LOG_RATIO = 20.0
_HISTORY_DISPATCH_COST = 4096
# Co-pack short visible-scene trajectories into ~400-600 decision cohorts (peak GPU throughput sweet spot).
_SHORT_SCENE_HISTORY_DISPATCH_PREMIUM = 1024
_SHORT_ACTOR_SCENE_ROWS = 64

type _ModelLosses = TrainingBatchLosses[torch.Tensor]
type AnyOptimizer = MoonlightOptimizer | Optimizer


class RLOOModel[Step: RLOOStep](Protocol):
    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> list[torch.Tensor]: ...

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
    ) -> _ModelLosses: ...

    def training_memory_work(
        self, steps: Sequence[Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]: ...

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory: ...


@runtime_checkable
class _CriticRLOOModel[Step: RLOOStep](RLOOModel[Step], Protocol):
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs],
    ) -> torch.Tensor: ...


@runtime_checkable
class _CachingCriticRLOOModel[Step: RLOOStep](_CriticRLOOModel[Step], Protocol):
    def training_critic_values_and_cache(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs],
    ) -> tuple[torch.Tensor, object]: ...

    def training_critic_values_cached(
        self, cached: object, requests: Sequence[TrainingLossRequest[Step]], *,
        readout_rows: Sequence[torch.Tensor], critic_inputs: Sequence[CriticInputs],
    ) -> torch.Tensor: ...


@runtime_checkable
class _FrozenWeightsModel(Protocol):
    def frozen_weights(self, *, history_only: bool = False) -> AbstractContextManager[None]: ...


def _frozen_forward(model: object, *, history_only: bool = False) -> AbstractContextManager[None]:
    return model.frozen_weights(history_only=history_only) if isinstance(model, _FrozenWeightsModel) else torch.no_grad()


@runtime_checkable
class _PreparedHistoryModel[Step: RLOOStep](Protocol):
    def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> object: ...

    def encode_prepared_history(self, prepared: object) -> list[torch.Tensor]: ...


@runtime_checkable
class _DetachedTargetsModel[Step: RLOOStep](Protocol):
    def detached_successor_targets(
        self, requests: Sequence[TrainingLossRequest[Step]],
    ) -> AbstractContextManager[None]: ...


@runtime_checkable
class _CharacterExpertModel(Protocol):
    @property
    def has_character_experts(self) -> bool: ...


@runtime_checkable
class _HistoryGradModel(Protocol):
    def history_requires_grad(self) -> bool: ...


@runtime_checkable
class _PCGradModel[Step: RLOOStep](Protocol):
    supports_pcgrad: bool

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
        pcgrad_cap: float | None = None, pcgrad_stats_sink: list[torch.Tensor] | None = None,
        pcgrad_stops: tuple[int, ...] = (),
    ) -> _ModelLosses: ...


@dataclass(frozen=True, slots=True)
class _Block[Step: RLOOStep]:
    episode: _Episode[Step]
    positions: tuple[int, ...]

    @property
    def has_actor_signal(self) -> bool:
        return any(
            self.episode.covered[position] or (self.episode.policy_signal and self.episode.choices[position])
            for position in self.positions
        )

    @property
    def has_signal(self) -> bool:
        return self.episode.critic is not None or self.has_actor_signal

    @property
    def request(self) -> TrainingLossRequest[Step]:
        return (
            self.episode.steps,
            self.positions,
            tuple(self.episode.choices[position] for position in self.positions),
            any(self.episode.covered[position] for position in self.positions),
        )


@dataclass(frozen=True, slots=True)
class _RecipeEpisodeWork[Step: RLOOStep]:
    block: _Block[Step]
    positions: tuple[tuple[int, RecipeDecisionWork], ...]
    history_rows: int
    history_pool_rows: int
    history_pool_length: int
    largest_scene: int
    mostly_short_actor_scenes: bool
    has_signal: bool


@dataclass(frozen=True, slots=True)
class _ActorBatch[Step: RLOOStep]:
    blocks: tuple[_Block[Step], ...]
    # Exclusive decision offsets of the original logical batches inside this pack.
    pcgrad_stops: tuple[int, ...]
    peak_bytes: int


@dataclass(slots=True)
class _RecipeCohort[Step: RLOOStep]:
    episodes: tuple[_Block[Step], ...]
    batches: tuple[_ActorBatch[Step], ...]
    critic_batches: tuple[tuple[_Block[Step], ...], ...]
    retain_history: bool
    cache_history_layout: bool
    prepared_history: object | None = None


@dataclass(frozen=True, slots=True)
class _RecipeMemoryPlan[Step: RLOOStep]:
    cohorts: tuple[_RecipeCohort[Step], ...]
    peak_bytes: int


type _RecipePosition[Step: RLOOStep] = tuple[_Episode[Step], int, RecipeDecisionWork]


def _model_device(module: nn.Module) -> torch.device:
    first = next(module.parameters(), None)
    return torch.device("cpu") if first is None else first.device


def _pack_batches[Step: RLOOStep](
    positions: Sequence[_RecipePosition[Step]], plan: Sequence[BatchCandidate],
) -> tuple[tuple[_Block[Step], ...], ...]:
    start = 0
    batches = []
    for batch in plan:
        batches.append(tuple(
            _Block(episode, tuple(position for _, position, _ in entries))
            for episode, entries in groupby(positions[start:batch.stop], key=lambda entry: entry[0])
        ))
        start = batch.stop
    return tuple(batches)


def _singleton_peak(memory: RecipeTrainingMemory, shape: RecipeDecisionWork) -> int:
    critic_tokens = shape.critic_tokens
    actor_peak = memory.scene(
        0, shape.scene_rows, shape.scene_pairs, shape.scene_auxiliary_rows, 0,
        successor_rows=shape.successor_rows, successor_pairs=shape.successor_pairs,
        successor_readout=(int(shape.successor_readout_rows > 0), shape.successor_rows, shape.successor_readout_rows),
        teacher_rows=shape.teacher_rows, teacher_auxiliary=shape.teacher_auxiliary_rows,
        root_score_bytes=shape.root_score_bytes,
    ).peak_bytes
    if critic_tokens:
        return max(actor_peak, memory.critic(
            0, 1, critic_tokens, critic_tokens, 0,
            pool_records=shape.critic_pool_records, public_rows=shape.public_rows,
        ).peak_bytes)
    return actor_peak


def _step_character_key(step: object) -> str | None:
    value = getattr(step, "character", None)
    return normalize_character_name(value) if isinstance(value, str) and value else None


def _actor_batches[Step: RLOOStep](
    group_positions: Sequence[_RecipePosition[Step]], group_plan: tuple[BatchCandidate, ...],
    memory: RecipeTrainingMemory, resident: int, budget_bytes: int,
) -> list[_ActorBatch[Step]] | None:
    """Fuse only whole logical batches within a single history and expert group."""
    batches: list[_ActorBatch[Step]] = []
    logical = _pack_batches(group_positions, group_plan)
    first = 0
    while first < len(logical):
        offset = group_plan[first - 1].stop if first else 0
        end = first + 1
        physical_peak = group_plan[first].peak_bytes
        if memory.triton_attention:
            physical_peak = memory.fused_scene_peak(
                [row[2] for row in group_positions[offset:group_plan[first].stop]], resident,
            )
            if physical_peak > budget_bytes:
                return None
        if memory.scene_fusion > 1 and any(b.has_actor_signal for b in logical[first]):
            while end < min(first + memory.scene_fusion, len(logical)):
                if not any(b.has_actor_signal for b in logical[end]):
                    break
                estimate = memory.fused_scene_peak(
                    [row[2] for row in group_positions[offset:group_plan[end].stop]], resident,
                )
                if estimate > budget_bytes:
                    break
                physical_peak = estimate
                end += 1
        # Retain split episodes and request flags at logical boundaries.
        blocks = tuple(b for batch in logical[first:end] for b in batch)
        stops = tuple(b.stop - offset for b in group_plan[first:end - 1])
        batches.append(_ActorBatch(blocks, stops, physical_peak))
        first = end
    return batches


def _plan_recipe_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int,
) -> _RecipeMemoryPlan[Step]:
    """Plan consecutive history cohorts, then O(N) greedy device sweeps within each cohort."""
    use_character_groups = isinstance(model, _CharacterExpertModel) and model.has_character_experts
    # History cohorts also delimit PCGrad. Keep the same admission test as the logical plan.
    logical_memory = replace(memory, triton_attention=False) if memory.triton_attention else memory
    work: list[_RecipeEpisodeWork[Step]] = []
    for episode in episodes:
        positions = tuple(
            i for i, (choice, covered) in enumerate(zip(episode.choices, episode.covered, strict=True))
            if choice or covered
        )
        if episode.critic is not None:
            positions = tuple(range(len(episode.steps)))
        if not positions:
            continue
        estimates = model.training_memory_work(
            episode.steps, include_policy=episode.choices, include_difference=episode.covered,
        )
        if episode.critic is not None:
            estimates = tuple(
                replace(
                    shape,
                    critic_tokens=(shape.public_rows + memory.history_slots + critic_token_count(inputs)),
                    critic_pool_records=critic_private_record_count(inputs),
                )
                for shape, inputs in zip(estimates, episode.critic.inputs, strict=True)
            )
        scenes = tuple((position, estimates[position]) for position in positions)
        largest_scene = max(_singleton_peak(logical_memory, shape) for _, shape in scenes)
        history = estimates[:positions[-1]]
        rows = sum(estimate.history_rows for estimate in history)
        pool_rows = sum(estimate.history_pool_rows for estimate in history)
        pool_length = max((estimate.history_pool_rows for estimate in history), default=0)
        block = _Block(episode, positions)
        actor_scenes = sum(shape.scene_rows > 0 for _, shape in scenes)
        short_actor_scenes = sum(
            0 < shape.scene_rows <= _SHORT_ACTOR_SCENE_ROWS and shape.successor_rows <= _SHORT_ACTOR_SCENE_ROWS
            for _, shape in scenes
        )
        mostly_short_actor_scenes = 4 * short_actor_scenes > 3 * actor_scenes
        work.append(_RecipeEpisodeWork(
            block, scenes, rows, pool_rows, pool_length, largest_scene, mostly_short_actor_scenes, block.has_signal,
        ))

    if use_character_groups and len(work) > 1:
        grouped: dict[str | None, list[_RecipeEpisodeWork[Step]]] = {}
        for item in work:
            key = _step_character_key(item.block.episode.steps[item.block.positions[0]])
            grouped.setdefault(key, []).append(item)
        work = [item for group in grouped.values() for item in group]

    peak = memory.active_bytes
    if any(row.has_signal for row in work):
        peak = optimizer_peak_bytes
        if peak > budget_bytes:
            raise RLOOError(
                f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes"
            )

    def history_candidates(start: int) -> Iterator[BatchCandidate]:
        rows = steps = longest = largest_scene = pool_rows = pool_length = 0
        dispatch = _HISTORY_DISPATCH_COST
        previous_mostly_short = False
        for index in range(start, len(work)):
            item = work[index]
            length = item.block.positions[-1]
            width = index - start + 1
            rows += item.history_rows
            steps += length
            longest = max(longest, length)
            largest_scene = max(largest_scene, item.largest_scene)
            pool_rows += item.history_pool_rows
            pool_length = max(pool_length, item.history_pool_length)
            if item.mostly_short_actor_scenes and not previous_mostly_short:
                dispatch += _SHORT_SCENE_HISTORY_DISPATCH_PREMIUM
            previous_mostly_short = item.mostly_short_actor_scenes
            resident = memory.history_resident_bytes(width, longest)
            history_peak, padded_work = logical_memory.history_peak(
                width, longest, rows, steps, pool_length, pool_rows=pool_rows,
            )
            required = max(history_peak, largest_scene + resident)
            if required > budget_bytes:
                if width == 1:
                    raise RLOOError(
                        f"Training memory budget {budget_bytes} bytes cannot fit episode "
                        f"{item.block.episode.index} with its causal history and smallest scene batches "
                        f"(estimated {required} bytes)"
                    )
                break
            yield BatchCandidate(index + 1, required, dispatch + padded_work)

    history = plan_batches(tuple(history_candidates(i) for i in range(len(work))), budget_bytes)
    assert history is not None

    # All Critic caches survive until Pass 2 consumes each cohort, before its Actor backward.
    def cache_bytes(shape: RecipeDecisionWork) -> int:
        return memory.critic_cache_bytes(shape.critic_tokens, shape.public_rows, shape.critic_pool_records)

    total_cache = sum(
        cache_bytes(shape) for item in work for _, shape in item.positions if shape.critic_tokens
    ) if memory.triton_attention else 0
    # Only immutable layouts survive across cohorts and optimizer epochs.
    # Charge all of them even to the first batch and the optimizer peak.
    cache_layout = memory.triton_attention and isinstance(model, _PreparedHistoryModel)
    if cache_layout:
        layout_bytes = sum(
            memory.history_layout_bytes(item.history_rows, item.block.positions[-1], item.history_pool_rows)
            for item in work
        )
        peak += layout_bytes
        if peak > budget_bytes:
            raise RLOOError("Training memory budget cannot fit optimizer and cached history layouts")
        total_cache += layout_bytes
    pending_cache = total_cache
    can_retain = (
        memory.triton_attention and not memory.history_pool_pads_keys
        and (not isinstance(model, _HistoryGradModel) or model.history_requires_grad())
    )
    cohorts = []
    start = 0
    for history_batch in history:
        cohort = work[start:history_batch.stop]
        start = history_batch.stop
        longest = max(item.block.positions[-1] for item in cohort)
        steps = sum(item.block.positions[-1] for item in cohort)
        history_rows = sum(item.history_rows for item in cohort)
        pool_rows = sum(item.history_pool_rows for item in cohort)
        resident = memory.history_resident_bytes(len(cohort), longest)
        activation = memory.history_activation_bytes(
            len(cohort), longest, history_rows, steps, pool_rows,
        ) if can_retain and steps and any(item.has_signal for item in cohort) else 0
        positions = tuple((row.block.episode, position, shape) for row in cohort for position, shape in row.positions)

        actor_positions = tuple(row for row in positions if row[0].choices[row[1]] or row[0].covered[row[1]])
        critic_positions = tuple(row for row in positions if row[2].critic_tokens)
        critic_resident = resident + total_cache
        if memory.triton_attention:
            pending_cache -= sum(cache_bytes(shape) for _, _, shape in critic_positions)
        actor_batches: list[_ActorBatch[Step]] = []
        if actor_positions:
            if use_character_groups:
                by_character: dict[str | None, list[_RecipePosition[Step]]] = {}
                for entry in actor_positions:
                    by_character.setdefault(_step_character_key(entry[0].steps[entry[1]]), []).append(entry)
                actor_groups: Sequence[Sequence[_RecipePosition[Step]]] = tuple(by_character.values())
            else:
                actor_groups = (actor_positions,)
            retained_batches: list[_ActorBatch[Step]] = []
            for group_positions in actor_groups:
                # Cache residency must never move logical PCGrad cuts.
                group_plan = memory.plan_scenes(
                    tuple(shape for _, _, shape in group_positions), resident_bytes=resident, budget_bytes=budget_bytes,
                )
                assert group_plan is not None
                actor_resident = resident + pending_cache
                batches = _actor_batches(group_positions, group_plan, memory, actor_resident, budget_bytes)
                if batches is None:
                    raise RLOOError("Training memory budget cannot fit a logical policy batch and cached Critic inputs")
                actor_batches.extend(batches)
                if not activation:
                    continue
                if all(b.peak_bytes + activation <= budget_bytes for b in batches):
                    retained_batches.extend(replace(b, peak_bytes=b.peak_bytes + activation) for b in batches)
                    continue
                # A greedy first pack can be nearly full. Move whole logical batches
                # to its neighbor only if this never increases the number of launches.
                adjusted = _actor_batches(group_positions, group_plan, memory, actor_resident + activation, budget_bytes)
                if adjusted is None or len(adjusted) > len(batches):
                    activation = 0
                else:
                    retained_batches.extend(adjusted)

        critic_shapes = tuple(shape for _, _, shape in critic_positions)
        critic_plan = memory.plan_critic(
            critic_shapes, resident_bytes=critic_resident + activation, budget_bytes=budget_bytes,
        ) if critic_shapes else ()
        if critic_plan is None and activation:
            activation = 0
            critic_plan = memory.plan_critic(
                critic_shapes, resident_bytes=critic_resident, budget_bytes=budget_bytes,
            )
        if activation and actor_positions:
            actor_batches = retained_batches
        for actor_batch in actor_batches:
            peak = max(peak, actor_batch.peak_bytes)
        if critic_plan is None:
            raise RLOOError("Training memory budget cannot fit Critic batch and cached inputs")
        for batch in critic_plan:
            peak = max(peak, batch.peak_bytes)
        history_peak = history_batch.peak_bytes
        if total_cache:
            # The logical history estimate has a CUDA margin. Price the packed history
            # workspace once without that margin, reserving the whole round's cache.
            history_peak, _ = memory.history_peak(
                len(cohort), longest, history_rows, steps, max(item.history_pool_length for item in cohort),
                pool_rows=pool_rows,
            )
            history_peak += total_cache
            if history_peak > budget_bytes:
                raise RLOOError("Training memory budget cannot fit history and cached Critic inputs")
        peak = max(peak, history_peak)
        cohorts.append(_RecipeCohort(
            tuple(row.block for row in cohort),
            tuple(actor_batches),
            _pack_batches(critic_positions, critic_plan), retain_history=bool(activation), cache_history_layout=cache_layout,
        ))
    return _RecipeMemoryPlan(tuple(cohorts), peak)


def _critic_value_report[Step: RLOOStep](
    entries: Sequence[tuple[_Block[Step], _CriticEpisode]], td_targets: Mapping[int, tuple[float, ...]],
    logits: torch.Tensor, weight: float, scales: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    # All blocks in this device batch share phase weights and normalization.
    targets = [
        (td_targets[block.episode.index][pos], data.mc_targets[pos], float(data.credit[pos].in_combat))
        for block, data in entries for pos in block.positions
    ]
    target_td, target_mc, combat = to_device(np.asarray(targets, dtype=np.float32), logits.device).unbind(1)
    ce = hl_gauss_cross_entropy(logits, target_td)
    residual = hl_gauss_expected_value(logits.detach()) - target_mc
    squared = residual.square()
    between = 1.0 - combat
    combat_ce = (combat * ce).sum()
    between_ce = (between * ce).sum()
    loss = weight * (scales[0] * combat_ce + scales[1] * between_ce)
    stats = torch.stack((
        combat_ce.detach(), (combat * squared).sum(), (combat * residual).sum(),
        between_ce.detach(), (between * squared).sum(), (between * residual).sum(),
    ))
    return loss, stats[None, :]


def _batch_report[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...], losses: _ModelLosses, difference_scale: float, options: RLOOOptions,
    *, debug_validation: bool, audit_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    # Only the audit needs original block boundaries. The optimizer and metrics
    # consume sums, with episode and phase normalizations applied per choice.
    columns: list[tuple[float, ...]] = []
    for block in blocks:
        episode = block.episode
        credit = episode.critic.credit if episode.critic is not None else None
        adv = advantages_by_episode.get(episode.index)
        need_logs = audit_behavior or (episode.policy_signal and options.ppo_clip_epsilon is not None)
        for pos in block.positions:
            if not episode.choices[pos]:
                continue
            combat = credit is None or credit[pos].in_combat
            scale = policy_scales.combat_policy if combat else policy_scales.between_policy
            if options.policy_reduction == "episodeSum":
                scale = episode.policy_scale
            entropy_scale = policy_scales.combat_entropy if combat else policy_scales.between_entropy
            columns.append((
                float(combat), episode.advantage if adv is None else adv[pos],
                episode.behavior_logs[pos] if need_logs else 0.0,
                float(episode.policy_signal), scale if episode.policy_signal else 0.0,
                entropy_scale if episode.policy_signal else 0.0,
            ))

    current, differences, ent = (column.float() for column in losses)
    if debug_validation:
        covered = sum(block.episode.covered[pos] for block in blocks for pos in block.positions)
        if current.shape != (len(columns),) or ent.shape != current.shape or differences.shape != (covered,):
            raise RLOOError("RLOO model results must correspond to requested choices and covered decisions")

    zero = torch.zeros((), dtype=torch.float32, device=device)
    policy_loss = zero
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = zero
    combat_choice_count = between_choice_count = zero
    kl_sum = kl_count = clip_sum = clip_denom = zero
    errors = None
    difference_loss = differences.sum() * difference_scale if differences.numel() else zero
    if columns:
        metadata = to_device(np.asarray(columns, dtype=np.float32).T, device)
        combat_mask, adv, behavior, signal, p_scale, ent_scale = metadata.unbind(0)
        between_mask = 1.0 - combat_mask
        probs = current.detach().clamp_max(0.0).exp()
        combat_choice_count = combat_mask.sum()
        between_choice_count = between_mask.sum()
        combat_ent_sum = (ent.detach() * combat_mask).sum()
        between_ent_sum = (ent.detach() * between_mask).sum()
        combat_prob_sum = (probs * combat_mask).sum()
        between_prob_sum = (probs * between_mask).sum()

        if any(block.episode.policy_signal for block in blocks):
            if options.ppo_clip_epsilon is not None:
                eps = options.ppo_clip_epsilon
                log_ratio = (current - behavior).clamp(-_MAX_PPO_LOG_RATIO, _MAX_PPO_LOG_RATIO)
                ratio = log_ratio.exp()
                per_step_policy = -torch.minimum(ratio * adv, ratio.clamp(1.0 - eps, 1.0 + eps) * adv)
                delta = ratio.detach() - 1.0
                kl_sum = ((delta - log_ratio.detach()) * signal).sum()
                kl_count = signal.sum()
                active_adv = (adv.abs() > 0.0) * signal
                clip_sum = ((delta.abs() > eps) * active_adv).sum()
                clip_denom = active_adv.sum()
            else:
                per_step_policy = -current * adv
            policy_loss = (per_step_policy * p_scale).sum()
            if options.entropy_enabled:
                policy_loss = policy_loss - (ent * ent_scale).sum()

        if audit_behavior:
            errors = (current.detach() - behavior).abs()
            errors = torch.where(torch.isfinite(errors), errors, float("inf"))

    total = policy_loss + options.difference_weight * difference_loss
    return total, torch.stack((
        total.detach(), policy_loss.detach(), difference_loss.detach(),
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
        kl_sum, kl_count, clip_sum, clip_denom,
    )).unsqueeze(0), errors


@dataclass(slots=True)
class _CohortAdjoint[Step: RLOOStep]:
    model: RLOOModel[Step]
    queries: tuple[tuple[Sequence[Step], int], ...]
    episode_indices: dict[int, int]
    readouts: list[torch.Tensor]
    cotangents: list[torch.Tensor | None]
    prepared_history: object | None = None
    graph_readouts: list[torch.Tensor] | None = None

    @classmethod
    def prepare(
        cls, model: RLOOModel[Step], cohort: _RecipeCohort[Step], *, debug_validation: bool, retain_graph: bool,
    ) -> _CohortAdjoint[Step]:
        episodes = cohort.episodes
        queries = tuple((block.episode.steps, block.positions[-1]) for block in episodes)
        # The outer frozen Critic pass stays detached. Only the history graph
        # needs to survive, and its detached readouts share the same storage.
        with torch.set_grad_enabled(retain_graph):
            if isinstance(model, _PreparedHistoryModel):
                prepared_history = cohort.prepared_history
                if prepared_history is None:
                    prepared_history = model.prepare_history_batch(queries)
                    if cohort.cache_history_layout:
                        cohort.prepared_history = prepared_history
                raw_readouts = model.encode_prepared_history(prepared_history)
            else:
                prepared_history = None
                raw_readouts = model.training_history_readouts(queries)
            readouts = [readout.detach().float() for readout in raw_readouts]
        if debug_validation and (len(readouts) != len(queries) or any(
            readout.ndim != 3 or readout.shape[0] != position + 1
            for readout, (_, position) in zip(readouts, queries, strict=True)
        )):
            raise RLOOError("RLOO history readouts must cover every position in its requested causal prefix")
        indices = {block.episode.index: index for index, block in enumerate(episodes)}
        return cls(
            model, queries, indices, readouts, [None] * len(episodes),
            prepared_history, raw_readouts if retain_graph else None,
        )

    def select(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[torch.Tensor], *, requires_grad: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        selected: list[torch.Tensor] = []
        for block, rows in zip(blocks, positions, strict=True):
            part = self.readouts[self.episode_indices[block.episode.index]][rows].detach()
            if requires_grad and block.has_signal:
                part.requires_grad_(True)
            selected.append(part)
        return tuple(selected)

    def accumulate(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[torch.Tensor], leaves: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        updated: list[torch.Tensor] = []
        for block, rows, leaf in zip(blocks, positions, leaves, strict=True):
            if not block.has_signal or leaf.grad is None:
                continue
            index = self.episode_indices[block.episode.index]
            total = self.cotangents[index]
            if total is None:
                total = torch.zeros_like(self.readouts[index])
                self.cotangents[index] = total
            total.index_add_(0, rows, leaf.grad.detach().float())
            updated.append(total)
        return updated

    def backward_history(self) -> torch.Tensor | None:
        if not any(value is not None for value in self.cotangents):
            return None
        if self.graph_readouts is not None:
            readouts, self.graph_readouts = self.graph_readouts, None
        elif self.prepared_history is not None and isinstance(self.model, _PreparedHistoryModel):
            readouts = self.model.encode_prepared_history(self.prepared_history)
        else:
            readouts = self.model.training_history_readouts(self.queries)
        terms = [
            torch.sum(readout.float() * cotangent)
            for readout, cotangent in zip(readouts, self.cotangents, strict=True)
            if cotangent is not None
        ]
        contraction = torch.sum(torch.stack(terms))
        if not contraction.requires_grad:
            return None
        contraction.backward()
        return contraction.detach()


type _CriticCache = dict[tuple[int, int], tuple[object, tuple[torch.Tensor, ...]]]


def _collect_critic_credit_and_targets[Step: RLOOStep](
    model: _CriticRLOOModel[Step], memory_plan: _RecipeMemoryPlan[Step], options: RLOOOptions,
    *, debug_validation: bool, device: torch.device,
) -> tuple[dict[int, tuple[float, ...]], dict[int, tuple[float, ...]], _CohortAdjoint[Step] | None, _CriticCache]:
    """Compute frozen Critic values once per round to derive two-timescale GAE and TD(lambda) targets."""
    values: dict[int, list[float]] = {}
    reused_adjoint: _CohortAdjoint[Step] | None = None
    cached_batches: _CriticCache = {}
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    predictions: list[torch.Tensor] = []
    spans: list[tuple[int, int]] = []
    single_cohort = len(memory_plan.cohorts) == 1
    with _frozen_forward(model):
        for cohort_index, cohort in enumerate(memory_plan.cohorts):
            if not cohort.critic_batches:
                continue
            adjoint = _CohortAdjoint.prepare(
                model, cohort, debug_validation=debug_validation, retain_graph=single_cohort and cohort.retain_history,
            )
            for block in cohort.episodes:
                if block.episode.critic is not None:
                    values[block.episode.index] = []
            for batch_index, blocks in enumerate(cohort.critic_batches):
                entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
                assert len(entries) == len(blocks)
                positions = pack_indices_to_device([block.positions for block in blocks], device)
                selected = adjoint.select(blocks, positions, requires_grad=False)
                requests = tuple(block.request for block in blocks)
                private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
                if caching_model is not None:
                    logits, cached = caching_model.training_critic_values_and_cache(
                        requests, readout_rows=selected, critic_inputs=private,
                    )
                    cached_batches[(cohort_index, batch_index)] = cached, positions
                else:
                    logits = model.training_critic_values(requests, readout_rows=selected, critic_inputs=private)
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                    raise RLOOError("Invalid frozen critic predictions")
                predictions.append(hl_gauss_expected_value(logits))
                spans.extend((block.episode.index, len(block.positions)) for block in blocks)
            if single_cohort:
                reused_adjoint = adjoint
            else:
                del adjoint

    if predictions:
        ordered = cast(list[float], torch.cat(predictions).cpu().tolist())
        if not all(map(isfinite, ordered)):
            raise RLOOError("Invalid frozen critic predictions")
        offset = 0
        for index, count in spans:
            values[index].extend(ordered[offset:offset + count])
            offset += count

    raw_advantages: dict[int, tuple[float, ...]] = {}
    td_targets: dict[int, tuple[float, ...]] = {}
    for cohort in memory_plan.cohorts:
        for block in cohort.episodes:
            episode = block.episode
            if (data := episode.critic) is not None:
                plan = critic_credit_and_targets(
                    data.credit, values[episode.index], score=data.score, group_advantage=episode.advantage,
                    combat_lambda=options.combat_lambda, between_combat_lambda=options.between_combat_lambda,
                    credit_weight=options.critic_credit_weight,
                    combat_credit_weight=options.combat_credit_weight,
                    between_combat_credit_weight=options.between_combat_credit_weight,
                )
                raw_advantages[episode.index] = plan.advantages
                td_targets[episode.index] = plan.value_targets
    return raw_advantages, td_targets, reused_adjoint, cached_batches


def _cohort_critic_backward[Step: RLOOStep](
    model: _CriticRLOOModel[Step],
    cohort: _RecipeCohort[Step], adjoint: _CohortAdjoint[Step],
    options: RLOOOptions, critic_scales: tuple[float, float], td_targets: Mapping[int, tuple[float, ...]],
    *, debug_validation: bool, device: torch.device, train_history: bool, cohort_index: int = 0,
    cached_critic_batches: _CriticCache | None = None,
) -> tuple[list[torch.Tensor], bool]:
    """Train HL-Gauss Critic cross-entropy against TD(lambda) targets in bounded device batches."""
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    reports: list[torch.Tensor] = []
    did_backward = False
    for batch_index, blocks in enumerate(cohort.critic_batches):
        entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
        assert len(entries) == len(blocks)
        cached = cached_critic_batches.pop((cohort_index, batch_index), None) if cached_critic_batches is not None else None
        positions = cached[1] if cached is not None else pack_indices_to_device([block.positions for block in blocks], device)
        leaves = adjoint.select(blocks, positions, requires_grad=train_history)
        requests = tuple(block.request for block in blocks)
        private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
        try:
            if cached is not None and caching_model is not None:
                logits = caching_model.training_critic_values_cached(
                    cached[0], requests, readout_rows=leaves, critic_inputs=private,
                )
            else:
                logits = model.training_critic_values(requests, readout_rows=leaves, critic_inputs=private)
            if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                raise RLOOError("Invalid critic logits shape")
            total, stats = _critic_value_report(entries, td_targets, logits, options.critic_value_weight, critic_scales)
            if debug_validation and (not bool(torch.isfinite(total).item()) or not bool(torch.all(torch.isfinite(stats)).item())):
                raise RLOOError("Nonfinite RLOO objective or metrics")
            if total.requires_grad:
                total.backward()
                did_backward = True
            cotangents = adjoint.accumulate(blocks, positions, leaves)
            if debug_validation and not all(bool(torch.all(torch.isfinite(c)).item()) for c in cotangents):
                raise RLOOError("Nonfinite RLOO history cotangent")
            memory_active()
            reports.append(stats)
        finally:
            del cached
    return reports, did_backward


def _differentiate_device_batch[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...],
    difference_scale: float, options: RLOOOptions, adjoint: _CohortAdjoint[Step],
    *, pcgrad_stops: tuple[int, ...], debug_validation: bool, audit_behavior: bool, train_history: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
) -> tuple[torch.Tensor, bool, float | None, torch.Tensor | None]:
    positions = pack_indices_to_device([block.positions for block in blocks], device)
    requests = tuple(block.request for block in blocks)

    model = adjoint.model
    has_diff_request = any(req[3] for req in requests)
    pcgrad_model = model if isinstance(model, _PCGradModel) and model.supports_pcgrad else None
    use_pcgrad = (
        pcgrad_model is not None
        and options.difference_grad_cap is not None
        and options.difference_grad_cap > 0
        and has_diff_request
    )

    def report(
        readouts: Sequence[torch.Tensor], stats_sink: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if stats_sink is not None and pcgrad_model is not None:
            losses = pcgrad_model.training_batch_losses(
                requests, readout_rows=readouts,
                pcgrad_cap=options.difference_grad_cap, pcgrad_stats_sink=stats_sink,
                pcgrad_stops=pcgrad_stops,
            )
        else:
            losses = model.training_batch_losses(requests, readout_rows=readouts)
        return _batch_report(
            blocks, losses, difference_scale, options,
            debug_validation=debug_validation, audit_behavior=audit_behavior,
            advantages_by_episode=advantages_by_episode,
            policy_scales=policy_scales, device=device,
        )

    did_backward = False
    pcgrad_stats: torch.Tensor | None = None
    total_finite = True
    cotangents_finite = True
    actor_signal = any(block.has_actor_signal for block in blocks)
    target_scope = (
        model.detached_successor_targets(requests)
        if isinstance(model, _DetachedTargetsModel) and has_diff_request else nullcontext()
    )
    with target_scope:
        if not actor_signal:
            with torch.no_grad():
                _, values, audit_errors = report(adjoint.select(blocks, positions, requires_grad=False))
        else:
            leaves = adjoint.select(blocks, positions, requires_grad=train_history)
            stats_sink: list[torch.Tensor] | None = [] if use_pcgrad else None
            total, values, audit_errors = report(leaves, stats_sink)
            if debug_validation:
                total_finite = bool(torch.isfinite(total).item())
            if total.requires_grad and total_finite:
                total.backward()
                did_backward = True
                cotangents = adjoint.accumulate(blocks, positions, leaves)
                if debug_validation:
                    cotangents_finite = all(bool(torch.all(torch.isfinite(c)).item()) for c in cotangents)
            if stats_sink:
                pcgrad_stats = torch.sum(torch.stack(stats_sink), dim=0)
            memory_active()

    max_error = 0.0 if audit_behavior else None
    if audit_errors is not None:
        errors = cast(list[float], audit_errors.cpu().tolist())
        max_error = max(errors)
        if max_error > options.behavior_log_probability_tolerance:
            remaining = iter(errors)
            for block in blocks:
                episode = block.episode
                worst, position = max(
                    ((next(remaining), pos) for pos in block.positions if episode.choices[pos]),
                    key=lambda pair: pair[0], default=(0.0, -1),
                )
                if worst > options.behavior_log_probability_tolerance:
                    raise RLOOBehaviorAuditError(
                        episode.index, position, sum(episode.choices[:position]),
                        worst, options.behavior_log_probability_tolerance, batch_context=_batch_context(blocks),
                    )
    if debug_validation:
        if not total_finite:
            raise RLOOError("Nonfinite RLOO objective or metrics")
        if not cotangents_finite:
            raise RLOOError("Nonfinite RLOO history cotangent")
        if not bool(torch.all(torch.isfinite(values)).item()):
            raise RLOOError("Nonfinite RLOO objective or metrics")
    return values, did_backward, max_error, pcgrad_stats


def _batch_context[Step: RLOOStep](blocks: tuple[_Block[Step], ...]) -> JSONObject:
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
    peak = _peak(nonempty)
    if not isfinite(peak):
        raise RLOOError("Nonfinite RLOO gradient")
    if peak == 0.0:
        return 0.0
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


def _optimizer_state_tensors(optimizer: AnyOptimizer) -> list[torch.Tensor]:
    if isinstance(optimizer, MoonlightOptimizer):
        return optimizer.all_state_tensors()
    tensors: list[torch.Tensor] = []
    for state in optimizer.state.values():
        if isinstance(state, dict):
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
    return tensors


def _publish_update(model: nn.Module, optimizer: AnyOptimizer) -> None:
    saved_params = _snapshot(dict(model.named_parameters()))
    if isinstance(optimizer, MoonlightOptimizer):
        saved_lr = optimizer.learning_rate
        saved_opt = _snapshot(optimizer.state_views())
    else:
        saved_lr = None
        saved_opt = deepcopy(optimizer.state_dict())
    try:
        optimizer.step()
        clear_cache = getattr(model, "_clear_frozen_cache", None)
        if callable(clear_cache):
            clear_cache()
        params_list = [param.detach() for param in model.parameters()]
        if not _all_finite(params_list + _optimizer_state_tensors(optimizer)):
            raise RLOOError("Nonfinite RLOO optimizer update")
    except BaseException:
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(saved_params[name])
        if isinstance(optimizer, MoonlightOptimizer):
            optimizer.load_state_tensors(saved_opt, rollback_lr=saved_lr)
        else:
            optimizer.load_state_dict(saved_opt)
        raise


def _zero_all_grads(model: nn.Module, optimizer: AnyOptimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = None


def _read_metrics(batches: list[torch.Tensor], *, reduce: bool = False) -> list[list[float]]:
    """Materialize the end-of-epoch statistics at a single measurable boundary."""
    if not batches:
        return []
    rows = torch.stack(batches).sum(dim=0, keepdim=True) if reduce else torch.cat(batches, dim=0)
    return cast(list[list[float]], rows.cpu().tolist())


def _compute_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, group_count: int, tied_groups: int,
    policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan[Step], critic_model: _CriticRLOOModel[Step] | None, stale_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]],
    td_targets: Mapping[int, tuple[float, ...]],
    policy_scales: _PolicyScales,
    device: torch.device,
    reused_adjoint: _CohortAdjoint[Step] | None = None,
    cached_critic_batches: _CriticCache | None = None,
) -> tuple[RLOOMetrics, bool]:
    """Accumulate gradients over all device batches at the frozen learner weights."""
    assert isinstance(model, nn.Module)
    audit_behavior = debug_validation and not stale_behavior and policy_decisions > 0
    policy_objective_decisions = 0
    difference_decisions = sum(sum(episode.covered) for episode in episodes)
    policy_and_difference = 0
    difference_scale = 1 / difference_decisions if difference_decisions else 0.0
    combat_mc_targets: list[float] = []
    between_mc_targets: list[float] = []
    if critic_model is not None:
        for episode in episodes:
            if (data := episode.critic) is not None:
                for target, step in zip(data.mc_targets, data.credit, strict=True):
                    (combat_mc_targets if step.in_combat else between_mc_targets).append(target)
    combat_count, between_count = len(combat_mc_targets), len(between_mc_targets)
    critic_decisions = combat_count + between_count
    critic_scale = 1 / critic_decisions if critic_decisions else 0.0
    critic_scales = (critic_scale, critic_scale)
    if options.critic_value_reduction == "balancedByPhase" and combat_count and between_count:
        critic_scales = (0.5 / combat_count, 0.5 / between_count)

    train_history = model.history_requires_grad() if isinstance(model, _HistoryGradModel) else True
    has_signal_grad = False
    metrics_batches: list[torch.Tensor] = []
    critic_batches: list[torch.Tensor] = []
    pcgrad_batches: list[torch.Tensor] = []
    max_error: float | None = None
    device_batches = critic_device_batches = multi_episode_batches = max_width = adjoint_cohorts = 0
    for cohort_index, cohort in enumerate(memory_plan.cohorts):
        if cohort_index == 0 and reused_adjoint is not None:
            adjoint = reused_adjoint
        else:
            with nullcontext() if cohort.retain_history else _frozen_forward(model, history_only=True):
                adjoint = _CohortAdjoint.prepare(
                    model, cohort, debug_validation=debug_validation, retain_graph=cohort.retain_history,
                )
        if critic_model is not None and cohort.critic_batches:
            value_reports, did_bwd = _cohort_critic_backward(
                critic_model, cohort, adjoint, options, critic_scales, td_targets,
                debug_validation=debug_validation, device=device, train_history=train_history,
                cohort_index=cohort_index, cached_critic_batches=cached_critic_batches,
            )
            has_signal_grad = has_signal_grad or did_bwd
            critic_batches.extend(value_reports)
            critic_device_batches += len(cohort.critic_batches)
        for block in cohort.episodes:
            episode = block.episode
            if episode.policy_signal:
                weights = advantages_by_episode.get(episode.index)
                for position, choice in enumerate(episode.choices):
                    if choice and (
                        (weights is not None and weights[position] != 0)
                        or (weights is None and episode.advantage != 0)
                        or options.entropy_enabled
                    ):
                        policy_objective_decisions += 1
                        policy_and_difference += episode.covered[position]
        for batch in cohort.batches:
            blocks, stops = batch.blocks, batch.pcgrad_stops
            device_batches += 1
            width = len({block.episode.index for block in blocks}) if stops else len(blocks)
            multi_episode_batches += width > 1
            max_width = max(max_width, width)
            values, did_bwd, batch_error, batch_pcgrad = _differentiate_device_batch(
                blocks, difference_scale, options, adjoint, pcgrad_stops=stops,
                debug_validation=debug_validation, audit_behavior=audit_behavior, train_history=train_history,
                advantages_by_episode=advantages_by_episode,
                policy_scales=policy_scales, device=device,
            )
            has_signal_grad = has_signal_grad or did_bwd
            metrics_batches.append(values)
            if batch_pcgrad is not None:
                pcgrad_batches.append(batch_pcgrad)
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)

        contraction = adjoint.backward_history() if train_history else None
        if contraction is not None:
            if debug_validation and not isfinite(float(contraction.item())):
                raise RLOOError("Nonfinite RLOO history gradient")
            adjoint_cohorts += 1
            memory_active()
        del adjoint

    policy_loss = difference_loss = 0.0
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = 0.0
    combat_choice_sum = between_choice_sum = 0.0
    kl_sum = kl_count = clip_sum = clip_denom = 0.0
    rows = _read_metrics(metrics_batches)
    for row in rows:
        policy_loss += row[1]
        difference_loss += row[2]
        combat_ent_sum += row[3]
        between_ent_sum += row[4]
        combat_prob_sum += row[5]
        between_prob_sum += row[6]
        combat_choice_sum += row[7]
        between_choice_sum += row[8]
        kl_sum += row[9]
        kl_count += row[10]
        clip_sum += row[11]
        clip_denom += row[12]

    combat_ce = combat_sq = combat_res = between_ce = between_sq = between_res = 0.0
    value_rows = _read_metrics(critic_batches)
    for c_ce, c_sq, c_res, b_ce, b_sq, b_res in value_rows:
        combat_ce += c_ce
        combat_sq += c_sq
        combat_res += c_res
        between_ce += b_ce
        between_sq += b_sq
        between_res += b_res

    value_loss = combat_ce * critic_scales[0] + between_ce * critic_scales[1]
    explained_variance = critic_explained_variance(
        (combat_mc_targets, between_mc_targets), critic_decisions, combat_sq + between_sq, combat_res + between_res,
    )
    objective_value = checked_objective(options, policy_loss, difference_loss, value_loss)
    diff_grad_cos = diff_grad_conflict = diff_grad_raw = diff_grad_eff = None
    if pcgrad_batches:
        summed, = _read_metrics(pcgrad_batches, reduce=True)
        active_batches = summed[4]
        if active_batches > 0:
            diff_grad_cos = summed[0] / active_batches
            diff_grad_conflict = summed[1] / active_batches
            diff_grad_raw = summed[2] / active_batches
            diff_grad_eff = summed[3] / active_batches

    has_grads = has_signal_grad and any(p.grad is not None for p in model.parameters())
    return RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, group_count, tied_groups, policy_decisions,
        policy_objective_decisions, difference_decisions, difference_decisions - policy_and_difference,
        has_grads, device_batches, multi_episode_batches, max_width, adjoint_cohorts,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
        critic_value_loss=value_loss if critic_decisions else None,
        critic_explained_variance=explained_variance,
        critic_decisions=critic_decisions,
        critic_combat_value_loss=combat_ce / combat_count if combat_count else None,
        critic_combat_explained_variance=critic_explained_variance(
            (combat_mc_targets,), combat_count, combat_sq, combat_res,
        ),
        critic_combat_decisions=combat_count,
        critic_between_combat_value_loss=between_ce / between_count if between_count else None,
        critic_between_combat_explained_variance=critic_explained_variance(
            (between_mc_targets,), between_count, between_sq, between_res,
        ),
        critic_between_combat_decisions=between_count,
        critic_device_batch_count=critic_device_batches,
        difference_grad_cos=diff_grad_cos,
        difference_grad_conflict_fraction=diff_grad_conflict,
        difference_grad_raw_ratio=diff_grad_raw,
        difference_grad_effective_ratio=diff_grad_eff,
        combat_entropy=combat_ent_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_entropy=between_ent_sum / between_choice_sum if between_choice_sum > 0 else None,
        combat_mean_prob=combat_prob_sum / combat_choice_sum if combat_choice_sum > 0 else None,
        between_combat_mean_prob=between_prob_sum / between_choice_sum if between_choice_sum > 0 else None,
        ppo_clip_fraction=clip_sum / clip_denom if clip_denom > 0 else None,
        approx_kl=kl_sum / kl_count if kl_count > 0 else None,
    ), has_grads


def _validate_and_publish(
    model: nn.Module, optimizer: AnyOptimizer, has_grads: bool,
    *, max_grad_norm: float | None, debug_validation: bool,
) -> tuple[float | None, float | None]:
    norm = clip_scale = None
    if has_grads:
        grads = [param.grad for param in model.parameters() if param.grad is not None]
        report_norm = max_grad_norm is not None or debug_validation
        if report_norm:
            norm = _gradient_norm(grads)
            clip_scale = max_grad_norm / norm if max_grad_norm is not None and norm > max_grad_norm else 1.0
        elif not _all_finite(grads):
            raise RLOOError("Nonfinite RLOO gradient")
        if clip_scale is not None and clip_scale < 1.0:
            with torch.no_grad():
                if 0.0 < clip_scale < 2**-126:
                    root = sqrt(clip_scale)
                    torch._foreach_mul_(grads, root)
                    torch._foreach_mul_(grads, root)
                else:
                    torch._foreach_mul_(grads, clip_scale)
        # Keep absent character experts at grad=None so weight/momentum decay skips them;
        # zero-fill untouched non-expert parameters so global decay matches full-graph autograd.
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is None and ".character_experts." not in name:
                param.grad = torch.zeros_like(param)
        _publish_update(model, optimizer)
    return norm, clip_scale


def train_rloo[Step: RLOOStep](
    model: RLOOModel[Step], optimizer: AnyOptimizer, groups: Sequence[Sequence[Rollout[Step]]], *,
    options: RLOOOptions, training_memory_budget_bytes: int, auxiliary: Sequence[Sequence[Step]] = (),
    debug_validation: bool = False, stale_behavior: bool = False,
) -> RLOOMetrics:
    """Apply whole-run RLOO/PPO + two-timescale HL-Gauss Critic updates over one or more epochs."""
    if not isinstance(model, nn.Module):
        raise TypeError("RLOO model must be a PyTorch nn.Module")
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    if stale_behavior and options.ppo_clip_epsilon is None:
        raise RLOOError("Stale behavior rollouts require ppoClipEpsilon")
    critic_model = None
    if options.critic_value_weight:
        if not isinstance(model, _CriticRLOOModel):
            raise RLOOError("Critic updates require a model with a value head")
        critic_model = model
    episodes, tied_groups, policy_decisions = _prepare(
        groups, auxiliary, options, debug_validation=debug_validation, stale_behavior=stale_behavior,
    )
    device = _model_device(model)
    encoder_ema = model if isinstance(model, SceneEncoderEMA) else None
    gradients_bytes = 4 * sum(param.numel() for param in model.parameters() if param.requires_grad)
    memory = model.training_memory(memory_active(), gradients_bytes)
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(optimizer, MoonlightOptimizer)),
    )

    reused_adjoint: _CohortAdjoint[Step] | None = None
    cached_critic_batches: _CriticCache = {}
    raw_advantages: dict[int, tuple[float, ...]] = {}
    td_targets: dict[int, tuple[float, ...]] = {}
    if critic_model is not None:
        raw_advantages, td_targets, reused_adjoint, cached_critic_batches = _collect_critic_credit_and_targets(
            critic_model, memory_plan, options, debug_validation=debug_validation, device=device,
        )
    advantages_by_episode = build_policy_advantages(episodes, raw_advantages, options)
    policy_scales = compute_policy_scales(episodes, options)

    first_max_error: float | None = None
    final_metrics: RLOOMetrics | None = None
    gradient_norm: float | None = None
    gradient_clip_scale: float | None = None
    any_did_update = False

    try:
        for epoch in range(options.update_epochs):
            epoch_stale = stale_behavior or epoch > 0
            _zero_all_grads(model, optimizer)
            metrics, has_grads = _compute_update(
                model, episodes, group_count=len(groups), tied_groups=tied_groups,
                policy_decisions=policy_decisions, options=options,
                debug_validation=debug_validation, memory_plan=memory_plan,
                critic_model=critic_model, stale_behavior=epoch_stale,
                advantages_by_episode=advantages_by_episode,
                td_targets=td_targets,
                policy_scales=policy_scales,
                device=device,
                reused_adjoint=reused_adjoint if epoch == 0 else None,
                cached_critic_batches=cached_critic_batches if epoch == 0 else None,
            )
            if epoch == 0:
                reused_adjoint = None
                cached_critic_batches.clear()
                first_max_error = metrics.max_behavior_log_probability_error
            gradient_norm, gradient_clip_scale = _validate_and_publish(
                model, optimizer, has_grads,
                max_grad_norm=options.max_grad_norm, debug_validation=debug_validation,
            )
            _zero_all_grads(model, optimizer)
            if metrics.did_update:
                any_did_update = True
                if encoder_ema is not None and options.difference_enabled:
                    encoder_ema.advance_scene_ema(options.scene_encoder_ema_decay)
            final_metrics = metrics
            if not metrics.did_update:
                break
    finally:
        _zero_all_grads(model, optimizer)
        cached_critic_batches.clear()
        trim_device_cache(training_memory_budget_bytes)

    assert final_metrics is not None
    qualified = sum(map(len, groups))
    advantages = tuple(episode.advantage for episode in episodes[:qualified])
    return replace(
        final_metrics,
        did_update=any_did_update,
        max_behavior_log_probability_error=first_max_error,
        mean_abs_advantage=fsum(map(abs, advantages)) / qualified if qualified else None,
        nonzero_advantage_fraction=sum(value != 0 for value in advantages) / qualified if qualified else None,
        gradient_norm=gradient_norm, gradient_clip_scale=gradient_clip_scale,
    )

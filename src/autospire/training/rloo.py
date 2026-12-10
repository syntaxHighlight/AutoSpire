"""PyTorch whole-run RLOO/PPO executor with history adjoints and HL-Gauss Critic updates."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from itertools import groupby
from math import fsum, isfinite, sqrt
from typing import Protocol, cast, runtime_checkable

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

type _LossReport = tuple[torch.Tensor, ...]
type _ModelLosses = tuple[list[torch.Tensor | None], list[torch.Tensor | None], list[torch.Tensor | None]]
type AnyOptimizer = MoonlightOptimizer | Optimizer


class RLOOModel[Step: RLOOStep](Protocol):
    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> list[torch.Tensor]: ...

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[torch.Tensor],
    ) -> Sequence[_ModelLosses]: ...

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
    ) -> Sequence[_ModelLosses]: ...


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
class _RecipeCohort[Step: RLOOStep]:
    episodes: tuple[_Block[Step], ...]
    batches: tuple[tuple[_Block[Step], ...], ...]
    critic_batches: tuple[tuple[_Block[Step], ...], ...]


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


def _plan_recipe_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int,
) -> _RecipeMemoryPlan[Step]:
    """Plan consecutive history cohorts, then O(N) greedy device sweeps within each cohort."""
    use_character_groups = isinstance(model, _CharacterExpertModel) and model.has_character_experts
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
        largest_scene = max(_singleton_peak(memory, shape) for _, shape in scenes)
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
            history_peak, padded_work = memory.history_peak(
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
    cohorts = []
    start = 0
    for history_batch in history:
        cohort = work[start:history_batch.stop]
        start = history_batch.stop
        resident = memory.history_resident_bytes(len(cohort), max(row.block.positions[-1] for row in cohort))
        positions = tuple((row.block.episode, position, shape) for row in cohort for position, shape in row.positions)

        actor_positions = tuple(row for row in positions if row[0].choices[row[1]] or row[0].covered[row[1]])
        critic_positions = tuple(row for row in positions if row[2].critic_tokens)
        actor_batches: list[tuple[_Block[Step], ...]] = []
        if actor_positions:
            if use_character_groups:
                by_character: dict[str | None, list[_RecipePosition[Step]]] = {}
                for entry in actor_positions:
                    by_character.setdefault(_step_character_key(entry[0].steps[entry[1]]), []).append(entry)
                actor_groups: Sequence[Sequence[_RecipePosition[Step]]] = tuple(by_character.values())
            else:
                actor_groups = (actor_positions,)
            for group_positions in actor_groups:
                group_plan = memory.plan_scenes(
                    tuple(shape for _, _, shape in group_positions), resident_bytes=resident, budget_bytes=budget_bytes,
                )
                assert group_plan is not None
                for batch in group_plan:
                    peak = max(peak, batch.peak_bytes)
                actor_batches.extend(_pack_batches(group_positions, group_plan))

        critic_plan = memory.plan_critic(
            tuple(shape for _, _, shape in critic_positions), resident_bytes=resident, budget_bytes=budget_bytes,
        ) if critic_positions else ()
        assert critic_plan is not None
        for batch in critic_plan:
            peak = max(peak, batch.peak_bytes)
        peak = max(peak, history_batch.peak_bytes)
        cohorts.append(_RecipeCohort(
            tuple(row.block for row in cohort),
            tuple(actor_batches),
            _pack_batches(critic_positions, critic_plan),
        ))
    return _RecipeMemoryPlan(tuple(cohorts), peak)


def _critic_value_report(
    data: _CriticEpisode, td_targets: tuple[float, ...], positions: tuple[int, ...], logits: torch.Tensor,
    weight: float, scales: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = logits.device
    target_td = torch.tensor([td_targets[position] for position in positions], dtype=torch.float32, device=device)
    ce = hl_gauss_cross_entropy(logits, target_td)
    expected = hl_gauss_expected_value(logits).detach()
    target_mc = torch.tensor([data.mc_targets[position] for position in positions], dtype=torch.float32, device=device)
    residual = expected - target_mc
    squared = residual * residual
    zero = torch.zeros((), dtype=torch.float32, device=device)
    combat_rows = [index for index, position in enumerate(positions) if data.credit[position].in_combat]
    if len(combat_rows) == len(positions):
        combat_ce, combat_sq, combat_res = torch.sum(ce), torch.sum(squared), torch.sum(residual)
        between_ce, between_sq, between_res = zero, zero, zero
    elif not combat_rows:
        combat_ce, combat_sq, combat_res = zero, zero, zero
        between_ce, between_sq, between_res = torch.sum(ce), torch.sum(squared), torch.sum(residual)
    else:
        combat = torch.tensor(combat_rows, dtype=torch.long, device=device)
        between = torch.tensor(
            [index for index, position in enumerate(positions) if not data.credit[position].in_combat],
            dtype=torch.long, device=device,
        )
        combat_ce, combat_sq, combat_res = torch.sum(ce[combat]), torch.sum(squared[combat]), torch.sum(residual[combat])
        between_ce, between_sq, between_res = torch.sum(ce[between]), torch.sum(squared[between]), torch.sum(residual[between])
    combat_scale, between_scale = scales
    loss = weight * (combat_scale * combat_ce + between_scale * between_ce)
    return loss, combat_ce, combat_sq, combat_res, between_ce, between_sq, between_res


def _block_loss[Step: RLOOStep](
    block: _Block[Step], losses: _ModelLosses, difference_scale: float, options: RLOOOptions,
    *, debug_validation: bool, audit_behavior: bool,
    advantages: tuple[float, ...] | None, policy_scales: _PolicyScales, device: torch.device,
) -> tuple[_LossReport, torch.Tensor | None]:
    episode = block.episode
    positions = block.positions
    output, differences, entropies = losses
    if debug_validation and (len(output) != len(positions) or len(differences) != len(positions) or len(entropies) != len(positions)):
        raise RLOOError("RLOO model results must correspond to the requested decision positions")
    scores: list[torch.Tensor] = []
    step_entropies: list[torch.Tensor] = []
    score_positions: list[int] = []
    difference_losses: list[torch.Tensor] = []
    for position, score, difference, entropy in zip(positions, output, differences, entropies, strict=True):
        if episode.choices[position]:
            if score is None or (debug_validation and score.ndim != 0):
                raise RLOOError("Missing scalar RLOO log probability for a requested decision")
            if entropy is None or (debug_validation and entropy.ndim != 0):
                raise RLOOError("Missing scalar RLOO policy entropy for a requested decision")
            scores.append(score.float())
            step_entropies.append(entropy.float())
            score_positions.append(position)
        if episode.covered[position]:
            if difference is None or (debug_validation and difference.ndim != 0):
                raise RLOOError("Missing scalar RLOO loss for a covered difference decision")
            difference_losses.append(difference.float())

    zero = torch.zeros((), dtype=torch.float32, device=device)
    policy_loss = max_error = zero
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = zero
    combat_choice_count = between_choice_count = zero
    kl_sum = kl_count = clip_sum = clip_denom = zero
    worst_position = None
    difference_loss = torch.sum(torch.stack(difference_losses)) * difference_scale if difference_losses else zero
    if scores:
        current = torch.stack(scores)
        ent = torch.stack(step_entropies)
        probs = torch.exp(torch.clamp(current.detach(), max=0.0))
        if episode.critic is not None:
            combat_mask = torch.tensor(
                [1.0 if episode.critic.credit[pos].in_combat else 0.0 for pos in score_positions],
                dtype=torch.float32, device=device,
            )
        else:
            combat_mask = torch.ones((len(score_positions),), dtype=torch.float32, device=device)
        between_mask = 1.0 - combat_mask
        combat_choice_count = torch.sum(combat_mask)
        between_choice_count = torch.sum(between_mask)
        combat_ent_sum = torch.sum(ent.detach() * combat_mask)
        between_ent_sum = torch.sum(ent.detach() * between_mask)
        combat_prob_sum = torch.sum(probs * combat_mask)
        between_prob_sum = torch.sum(probs * between_mask)

        if episode.policy_signal:
            if advantages is None:
                adv = torch.full((len(score_positions),), episode.advantage, dtype=torch.float32, device=device)
            else:
                adv = torch.tensor([advantages[pos] for pos in score_positions], dtype=torch.float32, device=device)
            if options.policy_reduction == "episodeSum":
                p_scale = torch.full((len(score_positions),), episode.policy_scale, dtype=torch.float32, device=device)
            else:
                p_scale = combat_mask * policy_scales.combat_policy + between_mask * policy_scales.between_policy

            if options.ppo_clip_epsilon is not None:
                behavior = torch.tensor(
                    [episode.behavior_logs[pos] for pos in score_positions], dtype=torch.float32, device=device,
                )
                log_ratio = torch.clamp(current - behavior, -_MAX_PPO_LOG_RATIO, _MAX_PPO_LOG_RATIO)
                ratio = torch.exp(log_ratio)
                eps = options.ppo_clip_epsilon
                clipped_ratio = torch.clamp(ratio, 1.0 - eps, 1.0 + eps)
                per_step_policy = -torch.minimum(ratio * adv, clipped_ratio * adv)
                kl_sum = torch.sum(((ratio - 1.0) - log_ratio).detach())
                kl_count = torch.tensor(float(len(score_positions)), dtype=torch.float32, device=device)
                active_adv = (torch.abs(adv) > 0.0).float().detach()
                clipped = (torch.abs(ratio - 1.0) > eps).float().detach()
                clip_sum = torch.sum(clipped * active_adv)
                clip_denom = torch.sum(active_adv)
            else:
                per_step_policy = -current * adv

            policy_loss = torch.sum(per_step_policy * p_scale)
            if options.entropy_enabled:
                ent_scale = combat_mask * policy_scales.combat_entropy + between_mask * policy_scales.between_entropy
                policy_loss = policy_loss - torch.sum(ent * ent_scale)

        if audit_behavior:
            behavior = torch.tensor(
                [episode.behavior_logs[pos] for pos in score_positions], dtype=torch.float32, device=device,
            )
            errors = torch.abs(current.detach() - behavior)
            errors = torch.where(torch.isfinite(errors), errors, torch.tensor(float("inf"), device=device))
            worst = int(torch.argmax(errors).item())
            max_error = errors[worst]
            worst_position = torch.tensor(score_positions[worst], dtype=torch.int32, device=device)
    total = policy_loss + options.difference_weight * difference_loss
    report = (
        total, policy_loss, difference_loss,
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
        kl_sum, kl_count, clip_sum, clip_denom,
    )
    if audit_behavior:
        return (*report, max_error), (
            worst_position if worst_position is not None else torch.tensor(-1, dtype=torch.int32, device=device)
        )
    return report, None


def _stack_reports[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...], losses: Sequence[_ModelLosses], difference_scale: float, options: RLOOOptions,
    *, debug_validation: bool, audit_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    reports, worst = [], []
    for block, loss in zip(blocks, losses, strict=True):
        report, position = _block_loss(
            block, loss, difference_scale, options, debug_validation=debug_validation, audit_behavior=audit_behavior,
            advantages=advantages_by_episode.get(block.episode.index),
            policy_scales=policy_scales, device=device,
        )
        reports.append(report)
        if position is not None:
            worst.append(position)
    return torch.stack([torch.stack(report) for report in reports]), (
        torch.stack(worst) if audit_behavior else None
    )


@dataclass(slots=True)
class _CohortAdjoint[Step: RLOOStep]:
    model: RLOOModel[Step]
    queries: tuple[tuple[Sequence[Step], int], ...]
    episode_indices: dict[int, int]
    readouts: list[torch.Tensor]
    cotangents: list[torch.Tensor | None]
    prepared_history: object | None = None

    @classmethod
    def prepare(
        cls, model: RLOOModel[Step], episodes: Sequence[_Block[Step]], *, debug_validation: bool,
    ) -> _CohortAdjoint[Step]:
        queries = tuple((block.episode.steps, block.positions[-1]) for block in episodes)
        with torch.no_grad():
            if isinstance(model, _PreparedHistoryModel):
                prepared_history: object | None = model.prepare_history_batch(queries)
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
        return cls(model, queries, indices, readouts, [None] * len(episodes), prepared_history)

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
        if self.prepared_history is not None and isinstance(self.model, _PreparedHistoryModel):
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


def _collect_critic_credit_and_targets[Step: RLOOStep](
    model: _CriticRLOOModel[Step], memory_plan: _RecipeMemoryPlan[Step], options: RLOOOptions,
    *, debug_validation: bool, device: torch.device,
) -> tuple[dict[int, tuple[float, ...]], dict[int, tuple[float, ...]], _CohortAdjoint[Step] | None, dict[tuple[int, int], object]]:
    """Compute frozen Critic values once per round to derive two-timescale GAE and TD(lambda) targets."""
    values: dict[int, list[float]] = {}
    reused_adjoint: _CohortAdjoint[Step] | None = None
    cached_batches: dict[tuple[int, int], object] = {}
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    single_cohort = len(memory_plan.cohorts) == 1
    with torch.no_grad():
        for cohort_index, cohort in enumerate(memory_plan.cohorts):
            if not cohort.critic_batches:
                continue
            adjoint = _CohortAdjoint.prepare(model, cohort.episodes, debug_validation=debug_validation)
            for block in cohort.episodes:
                if block.episode.critic is not None:
                    values[block.episode.index] = []
            for batch_index, blocks in enumerate(cohort.critic_batches):
                entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
                assert len(entries) == len(blocks)
                positions = tuple(torch.tensor(block.positions, dtype=torch.long, device=device) for block in blocks)
                selected = adjoint.select(blocks, positions, requires_grad=False)
                requests = tuple(block.request for block in blocks)
                private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
                if caching_model is not None:
                    logits, cached = caching_model.training_critic_values_and_cache(
                        requests, readout_rows=selected, critic_inputs=private,
                    )
                    cached_batches[(cohort_index, batch_index)] = cached
                else:
                    logits = model.training_critic_values(requests, readout_rows=selected, critic_inputs=private)
                if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                    raise RLOOError("Invalid frozen critic predictions")
                expected = hl_gauss_expected_value(logits)
                ordered = cast(list[float], expected.cpu().tolist())
                if not all(map(isfinite, ordered)):
                    raise RLOOError("Invalid frozen critic predictions")
                offset = 0
                for block in blocks:
                    stop = offset + len(block.positions)
                    values[block.episode.index].extend(ordered[offset:stop])
                    offset = stop
            if single_cohort:
                reused_adjoint = adjoint
            else:
                del adjoint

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
    cached_critic_batches: dict[tuple[int, int], object] | None = None,
) -> tuple[list[torch.Tensor], bool]:
    """Train HL-Gauss Critic cross-entropy against TD(lambda) targets in bounded device batches."""
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    reports: list[torch.Tensor] = []
    did_backward = False
    for batch_index, blocks in enumerate(cohort.critic_batches):
        entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
        assert len(entries) == len(blocks)
        positions = tuple(torch.tensor(block.positions, dtype=torch.long, device=device) for block in blocks)
        leaves = adjoint.select(blocks, positions, requires_grad=train_history)
        requests = tuple(block.request for block in blocks)
        private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
        cached = cached_critic_batches.pop((cohort_index, batch_index), None) if cached_critic_batches is not None else None
        try:
            if cached is not None and caching_model is not None:
                logits = caching_model.training_critic_values_cached(
                    cached, requests, readout_rows=leaves, critic_inputs=private,
                )
            else:
                logits = model.training_critic_values(requests, readout_rows=leaves, critic_inputs=private)
            if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                raise RLOOError("Invalid critic logits shape")
            terms, stats_list = [], []
            offset = 0
            for entry, data in entries:
                stop = offset + len(entry.positions)
                loss, *report = _critic_value_report(
                    data, td_targets[entry.episode.index], entry.positions, logits[offset:stop],
                    options.critic_value_weight, critic_scales,
                )
                terms.append(loss)
                stats_list.append(torch.stack(report).detach())
                offset = stop
            total = torch.sum(torch.stack(terms))
            stats = torch.stack(stats_list)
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
    *, debug_validation: bool, audit_behavior: bool, train_history: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales, device: torch.device,
) -> tuple[torch.Tensor, bool, float | None, torch.Tensor | None]:
    positions = tuple(torch.tensor(block.positions, dtype=torch.long, device=device) for block in blocks)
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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if stats_sink is not None and pcgrad_model is not None:
            losses = pcgrad_model.training_batch_losses(
                requests, readout_rows=readouts,
                pcgrad_cap=options.difference_grad_cap, pcgrad_stats_sink=stats_sink,
            )
        else:
            losses = model.training_batch_losses(requests, readout_rows=readouts)
        if debug_validation and len(losses) != len(blocks):
            raise RLOOError("RLOO device results must correspond to the requested episode blocks")
        return _stack_reports(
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
                values, worst_positions = report(adjoint.select(blocks, positions, requires_grad=False))
        else:
            leaves = adjoint.select(blocks, positions, requires_grad=train_history)
            stats_sink: list[torch.Tensor] | None = [] if use_pcgrad else None
            values, worst_positions = report(leaves, stats_sink)
            total = torch.sum(values[:, 0])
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
            values = values.detach()
            memory_active()

    max_error = None
    if worst_positions is not None:
        errors = cast(list[float], values[:, -1].cpu().tolist())
        max_error = max(errors)
        if max_error > options.behavior_log_probability_tolerance:
            row = next(row for row, error in enumerate(errors) if error > options.behavior_log_probability_tolerance)
            episode = blocks[row].episode
            position = int(worst_positions[row].item())
            raise RLOOBehaviorAuditError(
                episode.index, position, sum(episode.choices[:position]),
                errors[row], options.behavior_log_probability_tolerance,
                batch_context=_batch_context(blocks),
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


def _all_finite(tensors: Sequence[torch.Tensor]) -> bool:
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for t in tensors:
        if t.numel():
            by_device.setdefault(t.device, []).append(torch.all(torch.isfinite(t)))
    return all(bool(torch.all(torch.stack(checks)).item()) for checks in by_device.values())


def _gradient_norm(grads: Sequence[torch.Tensor]) -> float:
    nonempty = [g.float() for g in grads if g.numel()]
    if not nonempty:
        return 0.0
    peak = max(float(torch.max(torch.abs(g)).item()) for g in nonempty)
    if peak == 0.0:
        return 0.0
    normalizer = max(peak, 2**-126)
    inv_root = normalizer**-0.5
    squared = sum(float(torch.sum(((g * inv_root) * inv_root) ** 2).item()) for g in nonempty)
    return normalizer * sqrt(squared)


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
    saved_params = {name: param.detach().clone() for name, param in model.named_parameters()}
    saved_opt: object = (
        optimizer.state_tensors()
        if isinstance(optimizer, MoonlightOptimizer)
        else deepcopy(optimizer.state_dict())
    )
    try:
        optimizer.step()
        clear_cache = getattr(model, "_clear_frozen_cache", None)
        if callable(clear_cache):
            clear_cache()
        params_list = [param.detach() for param in model.parameters()]
        if not _all_finite(params_list) or not _all_finite(_optimizer_state_tensors(optimizer)):
            raise RLOOError("Nonfinite RLOO optimizer update")
    except BaseException:
        with torch.no_grad():
            for name, param in model.named_parameters():
                param.copy_(saved_params[name])
        if isinstance(optimizer, MoonlightOptimizer):
            assert isinstance(saved_opt, dict)
            optimizer.load_state_tensors(saved_opt)
        else:
            assert isinstance(saved_opt, dict)
            optimizer.load_state_dict(saved_opt)
        raise


def _zero_all_grads(model: nn.Module, optimizer: AnyOptimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    for param in model.parameters():
        param.grad = None


def _compute_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, group_count: int, tied_groups: int,
    policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan[Step], critic_model: _CriticRLOOModel[Step] | None, stale_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]],
    td_targets: Mapping[int, tuple[float, ...]],
    policy_scales: _PolicyScales,
    device: torch.device,
    reused_adjoint: _CohortAdjoint[Step] | None = None,
    cached_critic_batches: dict[tuple[int, int], object] | None = None,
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
            adjoint = _CohortAdjoint.prepare(model, cohort.episodes, debug_validation=debug_validation)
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
        for blocks in cohort.batches:
            device_batches += 1
            multi_episode_batches += len(blocks) > 1
            max_width = max(max_width, len(blocks))
            values, did_bwd, batch_error, batch_pcgrad = _differentiate_device_batch(
                blocks, difference_scale, options, adjoint,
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
    rows = cast(list[list[float]], torch.cat(metrics_batches, dim=0).cpu().tolist()) if metrics_batches else []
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
    value_rows = cast(list[list[float]], torch.cat(critic_batches, dim=0).cpu().tolist()) if critic_batches else []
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
        summed = cast(list[float], torch.sum(torch.stack(pcgrad_batches), dim=0).cpu().tolist())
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
        if not _all_finite(grads):
            raise RLOOError("Nonfinite RLOO gradient")
        report_norm = max_grad_norm is not None or debug_validation
        if report_norm:
            norm = _gradient_norm(grads)
            clip_scale = max_grad_norm / norm if max_grad_norm is not None and norm > max_grad_norm else 1.0
        if clip_scale is not None and clip_scale < 1.0:
            with torch.no_grad():
                if 0.0 < clip_scale < 2**-126:
                    root = sqrt(clip_scale)
                    for grad in grads:
                        grad.mul_(root).mul_(root)
                else:
                    for grad in grads:
                        grad.mul_(clip_scale)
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
    cached_critic_batches: dict[tuple[int, int], object] = {}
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

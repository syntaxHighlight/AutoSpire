"""MLX whole-run RLOO/PPO executor with history adjoints and HL-Gauss Critic updates."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
from math import fsum, isfinite, sqrt
from typing import Protocol, cast, runtime_checkable

import mlx.core as mx
from mlx import nn
from mlx.optimizers import MultiOptimizer, Optimizer
from mlx.utils import tree_flatten, tree_map

from autospire.config import normalize_character_name
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.mlx_model._mlx_types import bool_list, flatten_arrays, scalar_float
from autospire.mlx_model.critic import hl_gauss_cross_entropy, hl_gauss_expected_value
from autospire.representation.packing import (
    critic_private_record_count,
    critic_token_count,
)
from autospire.training._support import SceneEncoderEMA
from autospire.training.batch_planning import BatchCandidate, plan_batches
from autospire.training.batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.training.critic_credit import critic_credit_and_targets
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
    TrainingParameterGroups,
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
    "RLOOStep", "Rollout", "TrainingLossRequest", "TrainingParameterGroups",
    "group_advantages", "train_rloo",
]

_MAX_PPO_LOG_RATIO = 20.0
_HISTORY_DISPATCH_COST = 4096
# Co-pack short visible-scene trajectories into ~400-600 decision cohorts (peak GPU throughput sweet spot).
_SHORT_SCENE_HISTORY_DISPATCH_PREMIUM = 1024
_SHORT_ACTOR_SCENE_ROWS = 64

type _ParameterTree = dict[str, _ParameterNode]
type _ParameterNode = mx.array | _ParameterTree | list[_ParameterNode] | tuple[_ParameterNode, ...]
type _LossReport = tuple[mx.array, ...]
type _ModelLosses = tuple[list[mx.array | None], list[mx.array | None], list[mx.array | None]]


class RLOOModel[Step: RLOOStep](Protocol):
    def training_parameter_groups(self, params: _ParameterTree) -> TrainingParameterGroups[_ParameterTree]: ...

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> list[mx.array]: ...

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array],
    ) -> Sequence[_ModelLosses]: ...

    def training_memory_work(
        self, steps: Sequence[Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]: ...

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory: ...


@runtime_checkable
class _CriticRLOOModel[Step: RLOOStep](RLOOModel[Step], Protocol):
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> mx.array: ...


@runtime_checkable
class _CachingCriticRLOOModel[Step: RLOOStep](_CriticRLOOModel[Step], Protocol):
    def training_critic_values_and_cache(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> tuple[mx.array, object]: ...

    def training_critic_values_cached(
        self, cached: object, requests: Sequence[TrainingLossRequest[Step]], *,
        readout_rows: Sequence[mx.array], critic_inputs: Sequence[CriticInputs],
    ) -> mx.array: ...

    @staticmethod
    def critic_cache_arrays(cached: object) -> tuple[mx.array, ...]: ...


@runtime_checkable
class _PreparedHistoryModel[Step: RLOOStep](Protocol):
    def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> object: ...

    def encode_prepared_history(self, prepared: object) -> list[mx.array]: ...


@runtime_checkable
class _DetachedTargetsModel[Step: RLOOStep](Protocol):
    def detached_successor_targets(
        self, requests: Sequence[TrainingLossRequest[Step]],
    ) -> AbstractContextManager[None]: ...


@runtime_checkable
class _CharacterExpertModel(Protocol):
    @property
    def has_character_experts(self) -> bool: ...

    def actor_parameters_for_characters(
        self, actor_params: _ParameterTree, characters: Sequence[str | None],
    ) -> _ParameterTree: ...


@runtime_checkable
class _PCGradModel[Step: RLOOStep](Protocol):
    supports_pcgrad: bool

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array],
        pcgrad_cap: mx.array | None = None, pcgrad_stats: mx.array | None = None,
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
        return (self.episode.steps, self.positions, tuple(self.episode.choices[position] for position in self.positions),
                any(self.episode.covered[position] for position in self.positions))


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


def _pack_batches[Step: RLOOStep](
    positions: Sequence[_RecipePosition[Step]], plan: Sequence[BatchCandidate],
) -> tuple[tuple[_Block[Step], ...], ...]:
    start = 0
    batches = []
    for batch in plan:
        batches.append(tuple(_Block(episode, tuple(position for _, position, _ in entries))
                             for episode, entries in groupby(positions[start:batch.stop], key=lambda entry: entry[0])))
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
        positions = tuple(i for i, (choice, covered) in enumerate(zip(episode.choices, episode.covered, strict=True))
                          if choice or covered)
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
        short_actor_scenes = sum(0 < shape.scene_rows <= _SHORT_ACTOR_SCENE_ROWS
                                 and shape.successor_rows <= _SHORT_ACTOR_SCENE_ROWS for _, shape in scenes)
        mostly_short_actor_scenes = 4 * short_actor_scenes > 3 * actor_scenes
        work.append(_RecipeEpisodeWork(block, scenes, rows, pool_rows, pool_length, largest_scene,
                                       mostly_short_actor_scenes, block.has_signal))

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
            raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes")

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
                    raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit episode "
                                    f"{item.block.episode.index} with its causal history and smallest scene batches "
                                    f"(estimated {required} bytes)")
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
        cohorts.append(_RecipeCohort(tuple(row.block for row in cohort), tuple(actor_batches),
                                     _pack_batches(critic_positions, critic_plan)))
    return _RecipeMemoryPlan(tuple(cohorts), peak)


def _critic_value_report(
    data: _CriticEpisode, td_targets: tuple[float, ...], positions: tuple[int, ...], logits: mx.array,
    weight: float, scales: tuple[float, float],
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    target_td = mx.array([td_targets[position] for position in positions], dtype=mx.float32)
    ce = hl_gauss_cross_entropy(logits, target_td)
    expected = mx.stop_gradient(hl_gauss_expected_value(logits))
    target_mc = mx.array([data.mc_targets[position] for position in positions], dtype=mx.float32)
    residual = expected - target_mc
    squared = mx.square(residual)
    zero = mx.array(0.0, dtype=mx.float32)
    combat_rows = [index for index, position in enumerate(positions) if data.credit[position].in_combat]
    if len(combat_rows) == len(positions):
        combat_ce, combat_sq, combat_res = mx.sum(ce), mx.sum(squared), mx.sum(residual)
        between_ce, between_sq, between_res = zero, zero, zero
    elif not combat_rows:
        combat_ce, combat_sq, combat_res = zero, zero, zero
        between_ce, between_sq, between_res = mx.sum(ce), mx.sum(squared), mx.sum(residual)
    else:
        combat = mx.array(combat_rows, dtype=mx.int32)
        between = mx.array([index for index, position in enumerate(positions) if not data.credit[position].in_combat],
                           dtype=mx.int32)
        combat_ce, combat_sq, combat_res = mx.sum(ce[combat]), mx.sum(squared[combat]), mx.sum(residual[combat])
        between_ce, between_sq, between_res = mx.sum(ce[between]), mx.sum(squared[between]), mx.sum(residual[between])
    combat_scale, between_scale = scales
    loss = weight * (combat_scale * combat_ce + between_scale * between_ce)
    return loss, combat_ce, combat_sq, combat_res, between_ce, between_sq, between_res


def _block_loss[Step: RLOOStep](
    block: _Block[Step], losses: _ModelLosses, difference_scale: float, options: RLOOOptions,
    *, debug_validation: bool, audit_behavior: bool,
    advantages: tuple[float, ...] | None, policy_scales: _PolicyScales,
) -> tuple[_LossReport, mx.array | None]:
    episode = block.episode
    positions = block.positions
    output, differences, entropies = losses
    if debug_validation and (len(output) != len(positions) or len(differences) != len(positions) or len(entropies) != len(positions)):
        raise RLOOError("RLOO model results must correspond to the requested decision positions")
    scores: list[mx.array] = []
    step_entropies: list[mx.array] = []
    score_positions: list[int] = []
    difference_losses: list[mx.array] = []
    for position, score, difference, entropy in zip(positions, output, differences, entropies, strict=True):
        if episode.choices[position]:
            if score is None or (debug_validation and score.ndim != 0):
                raise RLOOError("Missing scalar RLOO log probability for a requested decision")
            if entropy is None or (debug_validation and entropy.ndim != 0):
                raise RLOOError("Missing scalar RLOO policy entropy for a requested decision")
            scores.append(score.astype(mx.float32))
            step_entropies.append(entropy.astype(mx.float32))
            score_positions.append(position)
        if episode.covered[position]:
            if difference is None or (debug_validation and difference.ndim != 0):
                raise RLOOError("Missing scalar RLOO loss for a covered difference decision")
            difference_losses.append(difference.astype(mx.float32))

    zero = mx.array(0.0, dtype=mx.float32)
    policy_loss = max_error = zero
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = zero
    combat_choice_count = between_choice_count = zero
    kl_sum = kl_count = clip_sum = clip_denom = zero
    worst_position = None
    difference_loss = mx.sum(mx.stack(difference_losses)) * difference_scale if difference_losses else zero
    if scores:
        current = mx.stack(scores)
        ent = mx.stack(step_entropies)
        probs = mx.stop_gradient(mx.exp(mx.minimum(current, 0.0)))
        if episode.critic is not None:
            combat_mask = mx.array([1.0 if episode.critic.credit[pos].in_combat else 0.0 for pos in score_positions],
                                   dtype=mx.float32)
        else:
            combat_mask = mx.ones((len(score_positions),), dtype=mx.float32)
        between_mask = 1.0 - combat_mask
        combat_choice_count = mx.sum(combat_mask)
        between_choice_count = mx.sum(between_mask)
        combat_ent_sum = mx.sum(mx.stop_gradient(ent) * combat_mask)
        between_ent_sum = mx.sum(mx.stop_gradient(ent) * between_mask)
        combat_prob_sum = mx.sum(probs * combat_mask)
        between_prob_sum = mx.sum(probs * between_mask)

        if episode.policy_signal:
            if advantages is None:
                adv = mx.full((len(score_positions),), episode.advantage, dtype=mx.float32)
            else:
                adv = mx.array([advantages[pos] for pos in score_positions], dtype=mx.float32)
            if options.policy_reduction == "episodeSum":
                p_scale = mx.full((len(score_positions),), episode.policy_scale, dtype=mx.float32)
            else:
                p_scale = combat_mask * policy_scales.combat_policy + between_mask * policy_scales.between_policy

            if options.ppo_clip_epsilon is not None:
                behavior = mx.array([episode.behavior_logs[pos] for pos in score_positions], dtype=mx.float32)
                log_ratio = mx.clip(current - behavior, -_MAX_PPO_LOG_RATIO, _MAX_PPO_LOG_RATIO)
                ratio = mx.exp(log_ratio)
                eps = options.ppo_clip_epsilon
                clipped_ratio = mx.clip(ratio, 1.0 - eps, 1.0 + eps)
                per_step_policy = -mx.minimum(ratio * adv, clipped_ratio * adv)
                kl_sum = mx.sum(mx.stop_gradient((ratio - 1.0) - log_ratio))
                kl_count = mx.array(float(len(score_positions)), dtype=mx.float32)
                active_adv = mx.stop_gradient((mx.abs(adv) > 0.0).astype(mx.float32))
                clipped = mx.stop_gradient((mx.abs(ratio - 1.0) > eps).astype(mx.float32))
                clip_sum = mx.sum(clipped * active_adv)
                clip_denom = mx.sum(active_adv)
            else:
                per_step_policy = -current * adv

            policy_loss = mx.sum(per_step_policy * p_scale)
            if options.entropy_enabled:
                ent_scale = combat_mask * policy_scales.combat_entropy + between_mask * policy_scales.between_entropy
                policy_loss = policy_loss - mx.sum(ent * ent_scale)

        if audit_behavior:
            behavior = mx.array([episode.behavior_logs[pos] for pos in score_positions], dtype=mx.float32)
            errors = mx.stop_gradient(mx.abs(current - behavior))
            errors = mx.where(mx.isfinite(errors), errors, mx.inf)
            worst = mx.argmax(errors)
            max_error = errors[worst]
            worst_position = mx.array(score_positions, dtype=mx.int32)[worst]
    total = policy_loss + options.difference_weight * difference_loss
    report = (
        total, policy_loss, difference_loss,
        combat_ent_sum, between_ent_sum, combat_prob_sum, between_prob_sum,
        combat_choice_count, between_choice_count,
        kl_sum, kl_count, clip_sum, clip_denom,
    )
    if audit_behavior:
        return (*report, max_error), worst_position if worst_position is not None else mx.array(-1, dtype=mx.int32)
    return report, None


def _stack_reports[Step: RLOOStep](
    blocks: tuple[_Block[Step], ...], losses: Sequence[_ModelLosses], difference_scale: float, options: RLOOOptions,
    *, debug_validation: bool, audit_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales,
) -> tuple[mx.array, mx.array | None]:
    reports, worst = [], []
    for block, loss in zip(blocks, losses, strict=True):
        report, position = _block_loss(
            block, loss, difference_scale, options, debug_validation=debug_validation, audit_behavior=audit_behavior,
            advantages=advantages_by_episode.get(block.episode.index),
            policy_scales=policy_scales,
        )
        reports.append(report)
        if position is not None:
            worst.append(position)
    return mx.stack([mx.stack(report) for report in reports]), (
        mx.stack(worst) if audit_behavior else None
    )


def _float32(gradient: mx.array) -> mx.array:
    return gradient.astype(mx.float32)


def _merge_gradients(total: _ParameterNode, gradient: _ParameterNode) -> _ParameterNode:
    if isinstance(total, dict) and isinstance(gradient, dict):
        merged = dict(total)
        for key, value in gradient.items():
            merged[key] = _merge_gradients(total[key], value) if key in total else tree_map(_float32, value)
        return merged
    if isinstance(total, list) and isinstance(gradient, list):
        return [_merge_gradients(left, right) for left, right in zip(total, gradient, strict=True)]
    if isinstance(total, tuple) and isinstance(gradient, tuple):
        return tuple(_merge_gradients(left, right) for left, right in zip(total, gradient, strict=True))
    assert isinstance(total, mx.array) and isinstance(gradient, mx.array)
    return total + gradient.astype(mx.float32)


def _accumulate(total: _ParameterTree | None, gradients: _ParameterTree) -> _ParameterTree:
    if total is None:
        return tree_map(_float32, gradients)
    return cast(_ParameterTree, _merge_gradients(total, gradients))


@dataclass(slots=True)
class _CohortAdjoint[Step: RLOOStep]:
    model: RLOOModel[Step]
    queries: tuple[tuple[Sequence[Step], int], ...]
    episode_indices: dict[int, int]
    readouts: list[mx.array]
    cotangents: list[mx.array | None]
    prepared_history: object | None = None

    @classmethod
    def prepare(
        cls, model: RLOOModel[Step], episodes: Sequence[_Block[Step]], *, debug_validation: bool,
    ) -> _CohortAdjoint[Step]:
        queries = tuple((block.episode.steps, block.positions[-1]) for block in episodes)
        if isinstance(model, _PreparedHistoryModel):
            prepared_history: object | None = model.prepare_history_batch(queries)
            raw_readouts = model.encode_prepared_history(prepared_history)
        else:
            prepared_history = None
            raw_readouts = model.training_history_readouts(queries)
        readouts = [readout.astype(mx.float32) for readout in raw_readouts]
        if debug_validation and (len(readouts) != len(queries) or any(
            readout.ndim != 3 or readout.shape[0] != position + 1
            for readout, (_, position) in zip(readouts, queries, strict=True)
        )):
            raise RLOOError("RLOO history readouts must cover every position in its requested causal prefix")
        mx.eval(readouts)
        indices = {block.episode.index: index for index, block in enumerate(episodes)}
        return cls(model, queries, indices, readouts, [None] * len(episodes), prepared_history)

    def select(self, blocks: Sequence[_Block[Step]], positions: Sequence[mx.array]) -> tuple[mx.array, ...]:
        return tuple(self.readouts[self.episode_indices[block.episode.index]][rows]
                     for block, rows in zip(blocks, positions, strict=True))

    def accumulate(
        self, blocks: Sequence[_Block[Step]], positions: Sequence[mx.array], gradients: Sequence[mx.array],
    ) -> list[mx.array]:
        updated: list[mx.array] = []
        for block, rows, grad in zip(blocks, positions, gradients, strict=True):
            if not block.has_signal:
                continue
            index = self.episode_indices[block.episode.index]
            total = self.cotangents[index]
            if total is None:
                total = mx.zeros_like(self.readouts[index])
            total = total.at[rows].add(grad.astype(mx.float32))
            self.cotangents[index] = total
            updated.append(total)
        return updated

    def gradient(self, module: nn.Module, params: _ParameterTree) -> tuple[mx.array, _ParameterTree] | None:
        if not any(value is not None for value in self.cotangents):
            return None
        prepared_model = self.model if isinstance(self.model, _PreparedHistoryModel) else None

        def objective(bound_params: _ParameterTree) -> mx.array:
            module.update(bound_params)
            if self.prepared_history is not None and prepared_model is not None:
                readouts = prepared_model.encode_prepared_history(self.prepared_history)
            else:
                readouts = self.model.training_history_readouts(self.queries)
            terms = [mx.sum(readout.astype(mx.float32) * cotangent)
                     for readout, cotangent in zip(readouts, self.cotangents, strict=True) if cotangent is not None]
            return mx.sum(mx.stack(terms))

        try:
            return mx.value_and_grad(objective)(params)
        finally:
            module.update(params)


def _collect_critic_credit_and_targets[Step: RLOOStep](
    model: _CriticRLOOModel[Step], memory_plan: _RecipeMemoryPlan[Step], options: RLOOOptions,
    *, debug_validation: bool,
) -> tuple[dict[int, tuple[float, ...]], dict[int, tuple[float, ...]], _CohortAdjoint[Step] | None, dict[tuple[int, int], object]]:
    """Compute frozen Critic values once per round to derive two-timescale GAE and TD(lambda) targets."""
    values: dict[int, list[float]] = {}
    reused_adjoint: _CohortAdjoint[Step] | None = None
    cached_batches: dict[tuple[int, int], object] = {}
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None
    single_cohort = len(memory_plan.cohorts) == 1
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
            positions = tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
            selected = adjoint.select(blocks, positions)
            requests = tuple(block.request for block in blocks)
            private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
            if caching_model is not None:
                logits, cached = caching_model.training_critic_values_and_cache(
                    requests, readout_rows=selected, critic_inputs=private,
                )
                expected = hl_gauss_expected_value(logits)
                mx.eval(expected, *caching_model.critic_cache_arrays(cached))
                cached_batches[(cohort_index, batch_index)] = cached
            else:
                logits = model.training_critic_values(requests, readout_rows=selected, critic_inputs=private)
                expected = hl_gauss_expected_value(logits)
                mx.eval(expected)
            if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                raise RLOOError("Invalid frozen critic predictions")
            ordered = cast(list[float], expected.tolist())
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
    module: nn.Module, model: _CriticRLOOModel[Step], params: _ParameterTree,
    cohort: _RecipeCohort[Step], adjoint: _CohortAdjoint[Step], gradients: _ParameterTree | None,
    options: RLOOOptions, critic_scales: tuple[float, float], td_targets: Mapping[int, tuple[float, ...]],
    *, debug_validation: bool, cohort_index: int = 0,
    cached_critic_batches: dict[tuple[int, int], object] | None = None,
) -> tuple[list[mx.array], _ParameterTree | None]:
    """Train HL-Gauss Critic cross-entropy against TD(lambda) targets in bounded device batches."""
    caching_model = model if isinstance(model, _CachingCriticRLOOModel) else None

    def objective(
        bound_params: _ParameterTree, readouts: Sequence[mx.array], *,
        requests: tuple[TrainingLossRequest[Step], ...], private: tuple[CriticInputs, ...],
        entries: tuple[tuple[_Block[Step], _CriticEpisode], ...],
        cached: object | None,
    ) -> tuple[mx.array, mx.array]:
        module.update(bound_params)
        if cached is not None and caching_model is not None:
            logits = caching_model.training_critic_values_cached(
                cached, requests, readout_rows=readouts, critic_inputs=private,
            )
        else:
            logits = model.training_critic_values(requests, readout_rows=readouts, critic_inputs=private)
        if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
            raise RLOOError("Invalid critic logits shape")
        terms, stats = [], []
        offset = 0
        for entry, data in entries:
            stop = offset + len(entry.positions)
            loss, *report = _critic_value_report(
                data, td_targets[entry.episode.index], entry.positions, logits[offset:stop],
                options.critic_value_weight, critic_scales,
            )
            terms.append(loss)
            stats.append(mx.stack(report))
            offset = stop
        return mx.sum(mx.stack(terms)), mx.stack(stats)

    reports: list[mx.array] = []
    for batch_index, blocks in enumerate(cohort.critic_batches):
        entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
        assert len(entries) == len(blocks)
        positions = tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
        selected = adjoint.select(blocks, positions)
        requests = tuple(block.request for block in blocks)
        private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
        cached = cached_critic_batches.pop((cohort_index, batch_index), None) if cached_critic_batches is not None else None

        try:
            (total, stats), (block_gradients, d_readouts) = mx.value_and_grad(
                partial(objective, requests=requests, private=private, entries=entries, cached=cached), argnums=(0, 1),
            )(params, selected)
            cotangents = adjoint.accumulate(blocks, positions, d_readouts)
        finally:
            del cached
            module.update(params)
        gradients = _accumulate(gradients, block_gradients)
        flags = (
            mx.stack([mx.isfinite(total) & mx.all(mx.isfinite(stats)), _finite({"historyCotangents": cotangents})])
            if debug_validation else None
        )
        mx.eval(gradients, cotangents, stats, flags)
        if flags is not None:
            total_finite, cotangents_finite = bool_list(flags)
            if not total_finite:
                raise RLOOError("Nonfinite RLOO objective or metrics")
            if not cotangents_finite:
                raise RLOOError("Nonfinite RLOO history cotangent")
        reports.append(stats)
    return reports, gradients


def _differentiate_device_batch[Step: RLOOStep](
    module: nn.Module, parameters: TrainingParameterGroups[_ParameterTree], blocks: tuple[_Block[Step], ...],
    difference_scale: float, options: RLOOOptions, adjoint: _CohortAdjoint[Step], gradients: _ParameterTree | None,
    *, debug_validation: bool, audit_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales,
) -> tuple[mx.array, _ParameterTree | None, float | None, mx.array | None]:
    positions = tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
    selected = adjoint.select(blocks, positions)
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
    pcgrad_cap = mx.array(options.difference_grad_cap, dtype=mx.float32) if use_pcgrad else None

    def report(readouts: Sequence[mx.array], stats_probe: mx.array | None = None) -> tuple[mx.array, mx.array | None]:
        if stats_probe is not None and pcgrad_model is not None:
            losses = pcgrad_model.training_batch_losses(
                requests, readout_rows=readouts, pcgrad_cap=pcgrad_cap, pcgrad_stats=stats_probe,
            )
        else:
            losses = model.training_batch_losses(requests, readout_rows=readouts)
        if debug_validation and len(losses) != len(blocks):
            raise RLOOError("RLOO device results must correspond to the requested episode blocks")
        return _stack_reports(
            blocks, losses, difference_scale, options,
            debug_validation=debug_validation, audit_behavior=audit_behavior,
            advantages_by_episode=advantages_by_episode,
            policy_scales=policy_scales,
        )

    flags = None
    pcgrad_stats: mx.array | None = None
    actor_signal = any(block.has_actor_signal for block in blocks)
    target_scope = (
        model.detached_successor_targets(requests)
        if isinstance(model, _DetachedTargetsModel) and has_diff_request else nullcontext()
    )
    with target_scope:
        if not actor_signal:
            values, worst_positions = report(selected)
            mx.eval(values, worst_positions)
        else:
            params = parameters.actor
            if isinstance(model, _CharacterExpertModel) and model.has_character_experts:
                batch_characters = tuple(
                    getattr(block.episode.steps[position], "character", None)
                    for block in blocks
                    for position in block.positions
                    if block.episode.covered[position]
                    or (block.episode.policy_signal and block.episode.choices[position])
                )
                params = model.actor_parameters_for_characters(params, batch_characters)
            if use_pcgrad:
                stats_probe = mx.zeros((5,), dtype=mx.float32)

                def objective_pcgrad(
                    bound_params: _ParameterTree, readouts: Sequence[mx.array], probe: mx.array,
                ) -> tuple[mx.array, mx.array, mx.array | None]:
                    module.update(bound_params)
                    values, worst_positions = report(readouts, probe)
                    return mx.sum(values[:, 0]), values, worst_positions

                try:
                    (total, values, worst_positions), (block_gradients, d_readouts, pcgrad_stats) = mx.value_and_grad(
                        objective_pcgrad, argnums=(0, 1, 2),
                    )(params, selected, stats_probe)
                    cotangents = adjoint.accumulate(blocks, positions, d_readouts)
                finally:
                    module.update(params)
            else:
                def objective(
                    bound_params: _ParameterTree, readouts: Sequence[mx.array],
                ) -> tuple[mx.array, mx.array, mx.array | None]:
                    module.update(bound_params)
                    values, worst_positions = report(readouts)
                    return mx.sum(values[:, 0]), values, worst_positions

                try:
                    (total, values, worst_positions), (block_gradients, d_readouts) = mx.value_and_grad(
                        objective, argnums=(0, 1),
                    )(params, selected)
                    cotangents = adjoint.accumulate(blocks, positions, d_readouts)
                finally:
                    module.update(params)

            gradients = _accumulate(gradients, block_gradients)
            if debug_validation:
                flags = mx.stack([mx.isfinite(total), _finite({"historyCotangents": cotangents})])
            mx.eval(gradients, cotangents, values, worst_positions, flags, pcgrad_stats)

    max_error = None
    if worst_positions is not None:
        errors = cast(list[float], values[:, -1].tolist())
        max_error = max(errors)
        if max_error > options.behavior_log_probability_tolerance:
            row = next(row for row, error in enumerate(errors) if error > options.behavior_log_probability_tolerance)
            episode = blocks[row].episode
            position = int(cast(int, worst_positions[row].item()))
            raise RLOOBehaviorAuditError(episode.index, position, sum(episode.choices[:position]),
                                         errors[row], options.behavior_log_probability_tolerance,
                                         batch_context=_batch_context(blocks))
    if flags is not None:
        total_finite, cotangents_finite = bool_list(flags)
        if not total_finite:
            raise RLOOError("Nonfinite RLOO objective or metrics")
        if not cotangents_finite:
            raise RLOOError("Nonfinite RLOO history cotangent")
    if debug_validation and not mx.all(mx.isfinite(values)).item():
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return values, gradients, max_error, pcgrad_stats


def _batch_context[Step: RLOOStep](blocks: tuple[_Block[Step], ...]) -> JSONObject:
    return {
        "members": [{"episode": block.episode.index, "positions": list(block.positions),
                     "first": block.positions[0], "last": block.positions[-1]} for block in blocks],
    }


def _finite(tree: object) -> mx.array:
    checks = [mx.all(mx.isfinite(leaf)) for _, leaf in flatten_arrays(tree)]
    return mx.all(mx.stack(checks)) if checks else mx.array(True)


def _gradient_norm_parts(tree: _ParameterTree) -> tuple[mx.array, mx.array]:
    leaves = [leaf for _, leaf in flatten_arrays(tree) if leaf.size]
    if not leaves:
        zero = mx.array(0.0, dtype=mx.float32)
        return zero, zero
    peak = mx.max(mx.stack([mx.max(mx.abs(leaf)) for leaf in leaves]))
    normalizer = mx.maximum(peak, 2**-126)
    inv_root = mx.rsqrt(normalizer)
    squared = mx.sum(mx.stack([mx.sum(mx.square((leaf * inv_root) * inv_root)) for leaf in leaves]))
    return normalizer, squared


def _ensure_optimizer_initialized(optimizer: Optimizer, params: _ParameterTree) -> None:
    sub_optimizers = getattr(optimizer, "optimizers", (optimizer,))
    if any(not getattr(sub, "_initialized", True) for sub in sub_optimizers):
        optimizer.init(params)


def _zero_fill_missing(params: _ParameterTree, gradients: _ParameterTree) -> _ParameterTree:
    def zero_without_character_experts(node: _ParameterNode) -> _ParameterNode:
        if isinstance(node, dict):
            return {
                key: zero_without_character_experts(value)
                for key, value in node.items()
                if key != "character_experts"
            }
        if isinstance(node, list):
            return [zero_without_character_experts(item) for item in node]
        if isinstance(node, tuple):
            return tuple(zero_without_character_experts(item) for item in node)
        return mx.zeros(node.shape, dtype=mx.float32)

    return {
        name: zero_without_character_experts(value)
        for name, value in params.items()
        if name not in gradients
    }


def _publish_update(
    model: nn.Module, optimizer: Optimizer, params: _ParameterTree, grads: _ParameterTree,
) -> None:
    original_state = tree_map(lambda array: array, optimizer.state)
    try:
        _ensure_optimizer_initialized(optimizer, params)
        next_params = optimizer.apply_gradients(grads, params)
        finite = _finite({"parameters": next_params, "optimizer": optimizer.state})
        mx.eval(next_params, optimizer.state, finite)
        if not finite.item():
            raise RLOOError("Nonfinite RLOO optimizer update")
        model.update(next_params)
    except BaseException:
        model.update(params)
        optimizer.state = original_state
        raise


@dataclass(slots=True)
class _ComputedUpdate:
    metrics: RLOOMetrics
    gradients: _ParameterTree | None


def _compute_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, group_count: int, tied_groups: int,
    policy_decisions: int, options: RLOOOptions, debug_validation: bool,
    memory_plan: _RecipeMemoryPlan[Step], critic_model: _CriticRLOOModel[Step] | None, stale_behavior: bool,
    parameters: TrainingParameterGroups[_ParameterTree],
    advantages_by_episode: Mapping[int, tuple[float, ...]],
    td_targets: Mapping[int, tuple[float, ...]],
    policy_scales: _PolicyScales,
    reused_adjoint: _CohortAdjoint[Step] | None = None,
    cached_critic_batches: dict[tuple[int, int], object] | None = None,
) -> _ComputedUpdate:
    """Accumulate all device batches at the frozen learner weights."""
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
    train_history = bool(tree_flatten(parameters.history))
    gradients: _ParameterTree | None = None
    metrics_batches: list[mx.array] = []
    critic_batches: list[mx.array] = []
    pcgrad_batches: list[mx.array] = []
    max_error: float | None = None
    device_batches = critic_device_batches = multi_episode_batches = max_width = adjoint_cohorts = 0
    for cohort_index, cohort in enumerate(memory_plan.cohorts):
        if cohort_index == 0 and reused_adjoint is not None:
            adjoint = reused_adjoint
        else:
            adjoint = _CohortAdjoint.prepare(model, cohort.episodes, debug_validation=debug_validation)
        if critic_model is not None and cohort.critic_batches:
            value_reports, gradients = _cohort_critic_backward(
                model, critic_model, parameters.critic, cohort, adjoint, gradients, options, critic_scales,
                td_targets, debug_validation=debug_validation,
                cohort_index=cohort_index, cached_critic_batches=cached_critic_batches,
            )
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
            values, gradients, batch_error, batch_pcgrad = _differentiate_device_batch(
                model, parameters, blocks, difference_scale, options, adjoint, gradients,
                debug_validation=debug_validation, audit_behavior=audit_behavior,
                advantages_by_episode=advantages_by_episode,
                policy_scales=policy_scales,
            )
            metrics_batches.append(values)
            if batch_pcgrad is not None:
                pcgrad_batches.append(batch_pcgrad)
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)

        history_gradient = adjoint.gradient(model, parameters.history) if train_history else None
        if history_gradient is not None:
            contraction, contribution = history_gradient
            gradients = _accumulate(gradients, contribution)
            mx.eval(gradients)
            if debug_validation and not isfinite(scalar_float(contraction)):
                raise RLOOError("Nonfinite RLOO history gradient")
            adjoint_cohorts += 1
            del history_gradient, contraction, contribution
        del adjoint

    policy_loss = difference_loss = 0.0
    combat_ent_sum = between_ent_sum = combat_prob_sum = between_prob_sum = 0.0
    combat_choice_sum = between_choice_sum = 0.0
    kl_sum = kl_count = clip_sum = clip_denom = 0.0
    rows = cast(list[list[float]], mx.concatenate(metrics_batches).tolist()) if metrics_batches else []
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
    value_rows = cast(list[list[float]], mx.concatenate(critic_batches).tolist()) if critic_batches else []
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
        summed = cast(list[float], mx.sum(mx.stack(pcgrad_batches), axis=0).tolist())
        active_batches = summed[4]
        if active_batches > 0:
            diff_grad_cos = summed[0] / active_batches
            diff_grad_conflict = summed[1] / active_batches
            diff_grad_raw = summed[2] / active_batches
            diff_grad_eff = summed[3] / active_batches

    return _ComputedUpdate(RLOOMetrics(
        objective_value, policy_loss, difference_loss, max_error, group_count, tied_groups, policy_decisions,
        policy_objective_decisions, difference_decisions, difference_decisions - policy_and_difference,
        gradients is not None, device_batches, multi_episode_batches, max_width, adjoint_cohorts,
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
    ), gradients)


def _validate_and_publish(
    model: nn.Module, optimizer: Optimizer, params: _ParameterTree, gradients: _ParameterTree | None,
    *, max_grad_norm: float | None, debug_validation: bool,
) -> tuple[float | None, float | None]:
    norm = clip_scale = None
    if gradients is not None:
        finite = _finite(gradients)
        report_norm = max_grad_norm is not None or debug_validation
        norm_parts = _gradient_norm_parts(gradients) if report_norm else None
        if norm_parts is not None:
            mx.eval(finite, *norm_parts)
        if not finite.item():
            raise RLOOError("Nonfinite RLOO gradient")
        if norm_parts is not None:
            normalizer, squared = norm_parts
            norm = scalar_float(normalizer) * sqrt(scalar_float(squared))
            clip_scale = max_grad_norm / norm if max_grad_norm is not None and norm > max_grad_norm else 1.0
        if clip_scale is not None and clip_scale < 1.0:
            if 0.0 < clip_scale < 2**-126:
                root = sqrt(clip_scale)
                gradients = tree_map(lambda gradient: (gradient * root) * root, gradients)
            else:
                gradients = tree_map(lambda gradient: gradient * clip_scale, gradients)
        gradients |= _zero_fill_missing(params, gradients)
        _publish_update(model, optimizer, params, gradients)
    return norm, clip_scale


def train_rloo[Step: RLOOStep](
    model: RLOOModel[Step], optimizer: Optimizer, groups: Sequence[Sequence[Rollout[Step]]], *,
    options: RLOOOptions, training_memory_budget_bytes: int, auxiliary: Sequence[Sequence[Step]] = (),
    debug_validation: bool = False, stale_behavior: bool = False,
) -> RLOOMetrics:
    """Apply whole-run RLOO/PPO + two-timescale HL-Gauss Critic updates over one or more epochs."""
    if not isinstance(model, nn.Module):
        raise TypeError("RLOO model must be an MLX module")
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
    mx.eval(model.parameters(), optimizer.state)
    encoder_ema = model if isinstance(model, SceneEncoderEMA) else None
    if encoder_ema is not None and options.difference_enabled:
        mx.eval(encoder_ema.scene_ema_parameters())
    params: _ParameterTree = model.trainable_parameters()
    gradients = 4 * sum(array.size for _, array in flatten_arrays(params))
    memory = model.training_memory(mx.get_active_memory(), gradients)
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(optimizer, MultiOptimizer)),
    )

    reused_adjoint: _CohortAdjoint[Step] | None = None
    cached_critic_batches: dict[tuple[int, int], object] = {}
    raw_advantages: dict[int, tuple[float, ...]] = {}
    td_targets: dict[int, tuple[float, ...]] = {}
    if critic_model is not None:
        raw_advantages, td_targets, reused_adjoint, cached_critic_batches = _collect_critic_credit_and_targets(
            critic_model, memory_plan, options, debug_validation=debug_validation,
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
            epoch_params = model.trainable_parameters() if epoch > 0 else params
            computed = _compute_update(
                model, episodes, group_count=len(groups), tied_groups=tied_groups,
                policy_decisions=policy_decisions, options=options,
                debug_validation=debug_validation, memory_plan=memory_plan,
                critic_model=critic_model, stale_behavior=epoch_stale,
                parameters=model.training_parameter_groups(epoch_params),
                advantages_by_episode=advantages_by_episode,
                td_targets=td_targets,
                policy_scales=policy_scales,
                reused_adjoint=reused_adjoint if epoch == 0 else None,
                cached_critic_batches=cached_critic_batches if epoch == 0 else None,
            )
            if epoch == 0:
                reused_adjoint = None
                cached_critic_batches.clear()
                first_max_error = computed.metrics.max_behavior_log_probability_error
            gradient_norm, gradient_clip_scale = _validate_and_publish(
                model, optimizer, epoch_params, computed.gradients,
                max_grad_norm=options.max_grad_norm, debug_validation=debug_validation,
            )
            if computed.metrics.did_update:
                any_did_update = True
                if encoder_ema is not None and options.difference_enabled:
                    encoder_ema.advance_scene_ema(options.scene_encoder_ema_decay)
                    mx.eval(encoder_ema.scene_ema_parameters())
            final_metrics = computed.metrics
            if not computed.metrics.did_update:
                break
    finally:
        cached_critic_batches.clear()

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

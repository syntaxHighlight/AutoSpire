"""REINFORCE / PPO with a leave-one-out baseline and two-timescale HL-Gauss Critic."""

from collections.abc import Iterator, Mapping, Sequence, Sized
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import groupby
from math import fsum, isfinite, log, sqrt
from time import perf_counter
from typing import Literal, Protocol, cast, runtime_checkable

import mlx.core as mx
from mlx import nn
from mlx.optimizers import MultiOptimizer, Optimizer
from mlx.utils import tree_flatten, tree_map

from autospire.config import integer, real, string
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.mlx_model.critic import (
    critic_private_record_count,
    critic_token_count,
    hl_gauss_cross_entropy,
    hl_gauss_expected_value,
)
from autospire.mlx_model.recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.training._support import SceneEncoderEMA
from autospire.training.batch_planning import BatchCandidate, plan_batches
from autospire.training.critic_credit import (
    CriticCreditStep,
    critic_credit_and_targets,
)

_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
_MAX_LOG_IMPORTANCE = log(2.0)
_MAX_PPO_LOG_RATIO = 20.0
_HISTORY_DISPATCH_COST = 4096
# Co-pack short visible-scene trajectories into ~400-600 decision cohorts (peak GPU throughput sweet spot).
_SHORT_SCENE_HISTORY_DISPATCH_PREMIUM = 1024
_SHORT_ACTOR_SCENE_ROWS = 64
type _ParameterTree = dict[str, _ParameterNode]
type _ParameterNode = mx.array | _ParameterTree | list[_ParameterNode] | tuple[_ParameterNode, ...]
type _LossReport = tuple[mx.array, ...]
type _ModelLosses = tuple[list[mx.array | None], list[mx.array | None], list[mx.array | None]]
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...], bool]
type _CriticValueReduction = Literal["perDecision", "balancedByPhase"]
type _PolicyReduction = Literal["episodeSum", "perDecision", "balancedByPhase"]


class RLOOError(ValueError):
    """A trajectory or model result fails the whole-run update contract."""


class RLOOBehaviorAuditError(RLOOError):
    """Frozen behavior disagrees at a choice in the original input order."""

    def __init__(
        self, episode_index: int, position: int, choice_index: int, error: float, tolerance: float,
        *, batch_context: JSONObject | None = None,
    ) -> None:
        self.episode_index = episode_index
        self.position = position
        self.choice_index = choice_index
        self.error = error
        self.tolerance = tolerance
        self.batch_context = batch_context
        super().__init__(
            "Recorded behavior log probability disagrees with frozen policy "
            f"(episode {episode_index}, step {position}, choice {choice_index}, "
            f"absolute error {error}, tolerance {tolerance})"
        )


class _ActionSpace(Protocol):
    @property
    def has_choice(self) -> bool: ...


class RLOOStep(Protocol):
    @property
    def space(self) -> _ActionSpace: ...

    @property
    def targets(self) -> Sized: ...


@dataclass(frozen=True, slots=True)
class TrainingParameterGroups:
    """Trainable parameters used by each objective at the same learner weights."""

    actor: _ParameterTree
    critic: _ParameterTree
    joint: _ParameterTree
    history: _ParameterTree


class RLOOModel[Step: RLOOStep](Protocol):
    def training_parameter_groups(self, params: _ParameterTree) -> TrainingParameterGroups: ...

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[Step], int]]) -> list[mx.array]: ...

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array],
    ) -> Sequence[_ModelLosses]: ...

    def training_memory_work(
        self, steps: Sequence[Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
        include_critic: Sequence[bool] | None = None,
    ) -> tuple[RecipeDecisionWork, ...]: ...

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory: ...


@runtime_checkable
class _CriticRLOOModel[Step: RLOOStep](RLOOModel[Step], Protocol):
    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[Step]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> mx.array: ...


@dataclass(frozen=True, slots=True)
class RLOOOptions:
    difference_weight: float = 1.0
    behavior_log_probability_tolerance: float = 1e-4
    critic_value_weight: float = 0.0
    critic_credit_weight: float = 0.0
    combat_lambda: float = 0.95
    between_combat_lambda: float = 0.9
    combat_credit_weight: float | None = None
    between_combat_credit_weight: float | None = None
    critic_value_reduction: _CriticValueReduction = "perDecision"
    critic_warmup_rounds: int = 0
    max_grad_norm: float | None = None
    scene_encoder_ema_decay: float = 0.98
    difference_grad_cap: float | None = 0.2
    ppo_clip_epsilon: float | None = None
    update_epochs: int = 1
    policy_reduction: _PolicyReduction = "episodeSum"
    advantage_norm_floor: float | None = None
    combat_entropy_weight: float = 0.0
    between_combat_entropy_weight: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.scene_encoder_ema_decay < 1:
            raise RLOOError("Scene encoder EMA decay must be in [0, 1)")
        if any(not isfinite(value) or not 0 <= value <= _FLOAT32_MAX for value in (
            self.difference_weight, self.behavior_log_probability_tolerance, self.critic_value_weight,
            self.combat_entropy_weight, self.between_combat_entropy_weight,
        )):
            raise RLOOError("Invalid RLOO loss, entropy, or behavior tolerance")
        if self.difference_grad_cap is not None and (
            not isfinite(self.difference_grad_cap) or not 0 <= self.difference_grad_cap <= _FLOAT32_MAX
        ):
            raise RLOOError("differenceGradCap must be finite and nonnegative")
        if not all(0 <= value <= 1 for value in (
            self.critic_credit_weight, *self.critic_credit_weights, self.combat_lambda, self.between_combat_lambda,
        )):
            raise RLOOError("Critic credit weights and both lambda values must be in [0, 1]")
        if any(self.critic_credit_weights) and not self.critic_value_weight:
            raise RLOOError("Critic credit requires a positive value loss weight")
        if self.critic_value_reduction not in ("perDecision", "balancedByPhase"):
            raise RLOOError("criticValueReduction must be perDecision or balancedByPhase")
        if self.policy_reduction not in ("episodeSum", "perDecision", "balancedByPhase"):
            raise RLOOError("policyReduction must be episodeSum, perDecision, or balancedByPhase")
        if type(self.critic_warmup_rounds) is not int or self.critic_warmup_rounds < 0:
            raise RLOOError("criticWarmupRounds must be a nonnegative integer")
        if self.max_grad_norm is not None and (not isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise RLOOError("maxGradNorm must be positive and finite")
        if self.ppo_clip_epsilon is not None and (not isfinite(self.ppo_clip_epsilon) or self.ppo_clip_epsilon <= 0):
            raise RLOOError("ppoClipEpsilon must be positive and finite")
        if type(self.update_epochs) is not int or self.update_epochs < 1:
            raise RLOOError("updateEpochs must be an integer of at least 1")
        if self.update_epochs > 1 and self.ppo_clip_epsilon is None:
            raise RLOOError("updateEpochs > 1 requires ppoClipEpsilon")
        if self.advantage_norm_floor is not None and (
            not isfinite(self.advantage_norm_floor) or self.advantage_norm_floor <= 0
        ):
            raise RLOOError("advantageNormFloor must be positive and finite")

    @property
    def difference_enabled(self) -> bool:
        return self.difference_weight > 0 and (self.difference_grad_cap is None or self.difference_grad_cap > 0)

    @property
    def entropy_enabled(self) -> bool:
        return self.combat_entropy_weight > 0 or self.between_combat_entropy_weight > 0

    @property
    def critic_credit_weights(self) -> tuple[float, float]:
        return (
            self.critic_credit_weight if self.combat_credit_weight is None else self.combat_credit_weight,
            self.critic_credit_weight if self.between_combat_credit_weight is None else self.between_combat_credit_weight,
        )

    def for_round(self, round_index: int) -> RLOOOptions:
        """Use raw leave-one-out credit for the initial one-based training rounds."""
        if 1 <= round_index <= self.critic_warmup_rounds:
            return replace(self, critic_credit_weight=0.0, combat_credit_weight=0.0, between_combat_credit_weight=0.0)
        return self

    @classmethod
    def from_config(cls, fields: JSONObject, *, critic_enabled: bool = False) -> RLOOOptions:
        critic_keys = (
            "criticValueWeight", "criticCreditWeight", "combatLambda", "betweenCombatLambda",
            "combatCreditWeight", "betweenCombatCreditWeight", "criticValueReduction", "criticWarmupRounds",
        )
        if not critic_enabled and any(fields.get(key) is not None for key in critic_keys):
            raise RLOOError("Critic training settings require a critic in the model configuration")
        value_weight = real(fields, "criticValueWeight", 0.5) if critic_enabled else 0.0
        if critic_enabled and not value_weight:
            raise RLOOError("criticValueWeight must be positive when the model has a critic")
        reduction = string(fields, "criticValueReduction", "perDecision")
        if reduction != "perDecision" and reduction != "balancedByPhase":
            raise RLOOError("criticValueReduction must be perDecision or balancedByPhase")
        policy_reduction = string(fields, "policyReduction", "episodeSum")
        if policy_reduction not in ("episodeSum", "perDecision", "balancedByPhase"):
            raise RLOOError("policyReduction must be episodeSum, perDecision, or balancedByPhase")
        return cls(
            difference_weight=real(fields, "differenceWeight", 1.0),
            behavior_log_probability_tolerance=real(fields, "behaviorLogProbabilityTolerance"),
            critic_value_weight=value_weight,
            critic_credit_weight=real(fields, "criticCreditWeight", 0.5) if critic_enabled else 0.0,
            combat_lambda=real(fields, "combatLambda", 0.95),
            between_combat_lambda=real(fields, "betweenCombatLambda", 0.9),
            combat_credit_weight=real(fields, "combatCreditWeight") if fields.get("combatCreditWeight") is not None else None,
            between_combat_credit_weight=(real(fields, "betweenCombatCreditWeight")
                                          if fields.get("betweenCombatCreditWeight") is not None else None),
            critic_value_reduction=reduction,
            critic_warmup_rounds=integer(fields, "criticWarmupRounds", 0, minimum=0),
            max_grad_norm=real(fields, "maxGradNorm") if fields.get("maxGradNorm") is not None else None,
            scene_encoder_ema_decay=real(fields, "sceneEncoderEmaDecay", 0.98),
            difference_grad_cap=real(fields, "differenceGradCap", 0.2),
            ppo_clip_epsilon=real(fields, "ppoClipEpsilon") if fields.get("ppoClipEpsilon") is not None else None,
            update_epochs=integer(fields, "updateEpochs", 1, minimum=1),
            policy_reduction=cast(_PolicyReduction, policy_reduction),
            advantage_norm_floor=(real(fields, "advantageNormFloor")
                                  if fields.get("advantageNormFloor") is not None else None),
            combat_entropy_weight=real(fields, "combatEntropyWeight", 0.0),
            between_combat_entropy_weight=real(fields, "betweenCombatEntropyWeight", 0.0),
        )


@dataclass(frozen=True, slots=True)
class Rollout[Step: RLOOStep]:
    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    critic_inputs: Sequence[CriticInputs | None] | None = None
    critic_credit: Sequence[CriticCreditStep] | None = None


@dataclass(slots=True)
class RLOODeviceProfile:
    """Synchronized stage timing and active MLX bytes for one RLOO update."""

    phases: dict[str, float] = field(default_factory=dict)
    intervals: list[JSONObject] = field(default_factory=list)
    peak_active_bytes: int = 0
    shared_peak_window: bool = False

    def start(self) -> tuple[float, int]:
        active = mx.get_active_memory()
        # The device also serves inference between training packets.
        self.peak_active_bytes = max(self.peak_active_bytes, mx.get_peak_memory())
        if not self.shared_peak_window:
            mx.reset_peak_memory()
        return perf_counter(), active

    def record(
        self, phase: str, start: tuple[float, int], evaluation: float, *, episodes: int = 0, decisions: int = 0,
    ) -> None:
        finished = perf_counter()
        graph_seconds, evaluation_seconds = evaluation - start[0], finished - evaluation
        active = mx.get_active_memory()
        peak = max(start[1], active, mx.get_peak_memory())
        self.peak_active_bytes = max(self.peak_active_bytes, peak)
        for name, elapsed in ((f"{phase}_graph", graph_seconds), (f"{phase}_evaluation", evaluation_seconds)):
            self.phases[name] = self.phases.get(name, 0.0) + elapsed
        self.intervals.append({
            "phase": phase, "episodes": episodes, "decisions": decisions,
            "started_monotonic_seconds": start[0], "finished_monotonic_seconds": finished,
            "graph_seconds": graph_seconds, "evaluation_seconds": evaluation_seconds,
            "initial_active_bytes": start[1], "peak_active_bytes": peak, "evaluated_active_bytes": active,
        })

    def to_json(self) -> JSONObject:
        return {"phase_seconds": self.phases, "intervals": list(self.intervals), "peak_active_bytes": self.peak_active_bytes}


@dataclass(frozen=True, slots=True)
class RLOOMetrics:
    loss: float
    policy_loss: float
    difference_loss: float
    max_behavior_log_probability_error: float | None
    group_count: int
    tied_group_count: int
    policy_decision_count: int
    policy_objective_decision_count: int
    difference_decision_count: int
    difference_only_decision_count: int
    did_update: bool
    device_batch_count: int = 0
    multi_episode_batch_count: int = 0
    max_episode_batch_width: int = 0
    history_adjoint_cohort_count: int = 0
    device_profile: RLOODeviceProfile | None = None
    estimated_peak_active_bytes: int | None = None
    mean_abs_advantage: float | None = None
    nonzero_advantage_fraction: float | None = None
    critic_value_loss: float | None = None
    critic_explained_variance: float | None = None
    critic_decisions: int = 0
    critic_combat_value_loss: float | None = None
    critic_combat_explained_variance: float | None = None
    critic_combat_decisions: int = 0
    critic_between_combat_value_loss: float | None = None
    critic_between_combat_explained_variance: float | None = None
    critic_between_combat_decisions: int = 0
    gradient_norm: float | None = None
    gradient_clip_scale: float | None = None
    critic_device_batch_count: int = 0
    difference_grad_cos: float | None = None
    difference_grad_conflict_fraction: float | None = None
    difference_grad_raw_ratio: float | None = None
    difference_grad_effective_ratio: float | None = None
    combat_entropy: float | None = None
    between_combat_entropy: float | None = None
    combat_mean_prob: float | None = None
    between_combat_mean_prob: float | None = None
    ppo_clip_fraction: float | None = None
    approx_kl: float | None = None

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "loss": self.loss, "policyLoss": self.policy_loss,
            "differenceLoss": self.difference_loss,
            "maxBehaviorLogProbabilityError": self.max_behavior_log_probability_error,
            "groupCount": self.group_count,
            "tiedGroupCount": self.tied_group_count, "policyDecisionCount": self.policy_decision_count,
            "policyObjectiveDecisionCount": self.policy_objective_decision_count,
            "differenceDecisionCount": self.difference_decision_count,
            "differenceOnlyDecisionCount": self.difference_only_decision_count,
            "didUpdate": self.did_update,
            "deviceBatchCount": self.device_batch_count, "multiEpisodeBatchCount": self.multi_episode_batch_count,
            "maxEpisodeBatchWidth": self.max_episode_batch_width,
            "historyAdjointCohortCount": self.history_adjoint_cohort_count,
            "estimatedPeakActiveBytes": self.estimated_peak_active_bytes,
            "meanAbsAdvantage": self.mean_abs_advantage,
            "nonzeroAdvantageFraction": self.nonzero_advantage_fraction,
        }
        if self.critic_value_loss is not None:
            result.update(
                criticValueLoss=self.critic_value_loss, criticExplainedVariance=self.critic_explained_variance,
                criticDecisions=self.critic_decisions, criticDeviceBatchCount=self.critic_device_batch_count,
                criticCombatValueLoss=self.critic_combat_value_loss,
                criticCombatExplainedVariance=self.critic_combat_explained_variance,
                criticCombatDecisions=self.critic_combat_decisions,
                criticBetweenCombatValueLoss=self.critic_between_combat_value_loss,
                criticBetweenCombatExplainedVariance=self.critic_between_combat_explained_variance,
                criticBetweenCombatDecisions=self.critic_between_combat_decisions,
            )
        if self.gradient_norm is not None:
            result.update(gradientNorm=self.gradient_norm, gradientClipScale=self.gradient_clip_scale)
        if self.difference_grad_cos is not None:
            result.update(
                differenceGradCos=self.difference_grad_cos,
                differenceGradConflictFraction=self.difference_grad_conflict_fraction,
                differenceGradRawRatio=self.difference_grad_raw_ratio,
                differenceGradEffectiveRatio=self.difference_grad_effective_ratio,
            )
        for key, value in (
            ("combatEntropy", self.combat_entropy),
            ("betweenCombatEntropy", self.between_combat_entropy),
            ("combatMeanProb", self.combat_mean_prob),
            ("betweenCombatMeanProb", self.between_combat_mean_prob),
            ("ppoClipFraction", self.ppo_clip_fraction),
            ("approxKl", self.approx_kl),
        ):
            if value is not None:
                result[key] = value
        return result


def group_advantages(rewards: Sequence[float]) -> tuple[float, ...]:
    """Subtract the mean reward of the other rollouts from each reward."""
    size = len(rewards)
    if size < 2 or not all(isfinite(reward) for reward in rewards):
        raise RLOOError("A RLOO group requires at least two finite episode rewards")
    lowest, highest = min(rewards), max(rewards)
    if lowest == highest:
        return (0.0,) * size
    # Center first to preserve small score differences when averaging.
    origin = lowest / 2 + highest / 2
    centered = tuple(reward - origin for reward in rewards)
    mean = fsum(value / size for value in centered)
    # Subtracting the mean of the other scores is equivalent to this correction.
    leave_one_out = size / (size - 1)
    advantages = tuple((value - mean) * leave_one_out for value in centered)
    if not all(isfinite(advantage) for advantage in advantages):
        raise RLOOError("Nonfinite RLOO advantage")
    return advantages


@dataclass(frozen=True, slots=True)
class _CriticEpisode:
    inputs: tuple[CriticInputs, ...]
    credit: Sequence[CriticCreditStep]
    score: float
    mc_targets: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Episode[Step: RLOOStep]:
    index: int
    steps: Sequence[Step]
    choices: tuple[bool, ...]
    covered: tuple[bool, ...]
    behavior_logs: Sequence[float]
    advantage: float
    policy_scale: float
    policy_signal: bool
    critic: _CriticEpisode | None = None


@dataclass(frozen=True, slots=True)
class _PolicyScales:
    combat_policy: float
    between_policy: float
    combat_entropy: float
    between_entropy: float


def _valid_logs(logs: Sequence[float], choices: tuple[bool, ...]) -> bool:
    return len(logs) == len(choices) and all(
        not selected or -_FLOAT32_MAX <= log_probability <= 0
        for selected, log_probability in zip(choices, logs, strict=True)
    )


def _has_difference_targets(step: RLOOStep) -> bool:
    visible = getattr(step, "has_visible_targets", None)
    return bool(step.targets) if visible is None else bool(visible)


def _prepare[Step: RLOOStep](
    groups: Sequence[Sequence[Rollout[Step]]], auxiliary: Sequence[Sequence[Step]], options: RLOOOptions,
    *, debug_validation: bool, stale_behavior: bool,
) -> tuple[list[_Episode[Step]], int, int]:
    episodes: list[_Episode[Step]] = []
    tied_groups = 0
    policy_decisions = 0
    group_count = len(groups)
    use_difference = options.difference_enabled
    use_critic_credit = any(options.critic_credit_weights)
    require_behavior = debug_validation or stale_behavior or options.ppo_clip_epsilon is not None
    for group in groups:
        advantages = group_advantages([run.reward for run in group])
        tied_groups += not any(advantages)
        scale = 1 / (group_count * len(group))
        for run, advantage in zip(group, advantages, strict=True):
            choices = tuple(step.space.has_choice for step in run.steps)
            choice_count = sum(choices)
            policy_decisions += choice_count
            critic = None
            if options.critic_value_weight and run.steps:
                if run.critic_inputs is None or run.critic_credit is None:
                    raise RLOOError("Critic updates require private input and credit data for each rollout")
                inputs = tuple(value for value in run.critic_inputs if value is not None)
                if len(inputs) != len(run.steps) or len(run.critic_inputs) != len(inputs) or len(run.critic_credit) != len(inputs):
                    raise RLOOError("Critic rollout data must match every settled step")
                mc_targets = tuple(run.reward - step.score_before for step in run.critic_credit)
                critic = _CriticEpisode(inputs, run.critic_credit, run.reward, mc_targets)
            policy_signal = choice_count != 0 and (
                advantage != 0 or (critic is not None and use_critic_credit) or options.entropy_enabled
            )
            if require_behavior and not _valid_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("RLOO rollout requires settled steps and their behavior log probabilities")
            # A zero-advantage rollout needs action scores only for the audit.
            if not (policy_signal or debug_validation):
                choices = (False,) * len(choices)
            episodes.append(_Episode(
                len(episodes), run.steps, choices,
                tuple(use_difference and _has_difference_targets(step) for step in run.steps),
                run.behavior_log_probabilities, advantage, scale, policy_signal, critic,
            ))
    if use_difference:
        for steps in auxiliary:
            episodes.append(_Episode(
                len(episodes), steps, (False,) * len(steps),
                tuple(_has_difference_targets(step) for step in steps),
                (), 0.0, 0.0, False,
            ))
    return episodes, tied_groups, policy_decisions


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
    history_recipe_terms: int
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


def _singleton_peak(memory: RecipeTrainingMemory, shape: RecipeDecisionWork, *, separate_critic: bool) -> int:
    critic_tokens = shape.critic_tokens
    actor_peak = memory.scene(
        0, shape.scene_rows, shape.scene_pairs, shape.scene_auxiliary_rows, 0,
        critic_count=int(critic_tokens > 0 and not separate_critic), critic_tokens=critic_tokens,
        critic_pool_records=shape.critic_pool_records,
        successor_rows=shape.successor_rows, successor_pairs=shape.successor_pairs,
        successor_readout=(int(shape.successor_readout_rows > 0), shape.successor_rows, shape.successor_readout_rows),
        teacher_rows=shape.teacher_rows, teacher_auxiliary=shape.teacher_auxiliary_rows,
        root_score_bytes=shape.root_score_bytes,
        recipe_terms=shape.scene_recipe_terms, teacher_recipe_terms=shape.teacher_recipe_terms,
    ).peak_bytes
    if separate_critic and critic_tokens:
        return max(actor_peak, memory.critic(
            0, 1, critic_tokens, critic_tokens, 0, pool_records=shape.critic_pool_records,
            recipe_terms=shape.public_recipe_terms,
        ).peak_bytes)
    return actor_peak


def _plan_recipe_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, memory: RecipeTrainingMemory,
    budget_bytes: int, optimizer_peak_bytes: int, separate_critic: bool,
) -> _RecipeMemoryPlan[Step]:
    """Plan consecutive history cohorts, then device sweeps within each cohort."""
    work: list[_RecipeEpisodeWork[Step]] = []
    for episode in episodes:
        positions = tuple(i for i, (choice, covered) in enumerate(zip(episode.choices, episode.covered, strict=True))
                          if choice or covered)
        has_critic = episode.critic is not None
        if has_critic:
            positions = tuple(range(len(episode.steps)))
        if not positions:
            continue
        estimates = model.training_memory_work(
            episode.steps, include_policy=episode.choices, include_difference=episode.covered,
            include_critic=(True,) * len(episode.steps) if has_critic and not separate_critic else None,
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
        largest_scene = max(_singleton_peak(memory, shape, separate_critic=separate_critic) for _, shape in scenes)
        history = estimates[:positions[-1]]
        rows = sum(estimate.history_rows for estimate in history)
        recipe_terms = sum(estimate.history_recipe_terms for estimate in history)
        pool_rows = sum(estimate.history_pool_rows for estimate in history)
        pool_length = max((estimate.history_pool_rows for estimate in history), default=0)
        block = _Block(episode, positions)
        # Visible combat scenes and their successors fit in two attention tiles.
        # Use their packing preference only when the actor has its own batches.
        actor_scenes = sum(shape.scene_rows > 0 for _, shape in scenes)
        short_actor_scenes = sum(0 < shape.scene_rows <= _SHORT_ACTOR_SCENE_ROWS
                                 and shape.successor_rows <= _SHORT_ACTOR_SCENE_ROWS for _, shape in scenes)
        mostly_short_actor_scenes = (not has_critic or separate_critic) and 4 * short_actor_scenes > 3 * actor_scenes
        work.append(_RecipeEpisodeWork(block, scenes, rows, recipe_terms, pool_rows, pool_length, largest_scene,
                                       mostly_short_actor_scenes, block.has_signal))

    peak = memory.active_bytes
    if any(row.has_signal for row in work):
        peak = optimizer_peak_bytes
        if peak > budget_bytes:
            raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit the estimated optimizer peak of {peak} bytes")

    def history_candidates(start: int) -> Iterator[BatchCandidate]:
        rows = steps = longest = largest_scene = pool_rows = pool_length = recipe_terms = 0
        dispatch = _HISTORY_DISPATCH_COST
        previous_mostly_short = False
        for index in range(start, len(work)):
            item = work[index]
            length = item.block.positions[-1]
            width = index - start + 1
            rows += item.history_rows
            recipe_terms += item.history_recipe_terms
            steps += length
            longest = max(longest, length)
            largest_scene = max(largest_scene, item.largest_scene)
            pool_rows += item.history_pool_rows
            pool_length = max(pool_length, item.history_pool_length)
            # Co-packing saves the premium only across consecutive short-scene trajectories.
            if item.mostly_short_actor_scenes and not previous_mostly_short:
                dispatch += _SHORT_SCENE_HISTORY_DISPATCH_PREMIUM
            previous_mostly_short = item.mostly_short_actor_scenes
            resident = memory.history_resident_bytes(width, longest)
            history_peak, padded_work = memory.history_peak(
                width, longest, rows, steps, pool_length, pool_rows=pool_rows, recipe_terms=recipe_terms,
            )
            required = max(history_peak, largest_scene + resident)
            if required > budget_bytes:
                # Both the padded history and the largest singleton are monotone.
                if width == 1:
                    raise RLOOError(f"Training memory budget {budget_bytes} bytes cannot fit episode "
                                    f"{item.block.episode.index} with its causal history and smallest scene batches "
                                    f"(estimated {required} bytes)")
                break
            yield BatchCandidate(index + 1, required, dispatch + padded_work)

    history = plan_batches(tuple(history_candidates(i) for i in range(len(work))), budget_bytes)
    assert history is not None  # Each history candidate row admits its singleton or raises.
    cohorts = []
    start = 0
    for history_batch in history:
        cohort = work[start:history_batch.stop]
        start = history_batch.stop
        resident = memory.history_resident_bytes(len(cohort), max(row.block.positions[-1] for row in cohort))
        positions = tuple((row.block.episode, position, shape) for row in cohort for position, shape in row.positions)

        actor_positions = positions
        critic_positions: tuple[_RecipePosition[Step], ...] = ()
        if separate_critic:
            actor_positions = tuple(row for row in positions if row[0].choices[row[1]] or row[0].covered[row[1]])
            critic_positions = tuple(row for row in positions if row[2].critic_tokens)
        actor_plan = memory.plan_scenes(
            tuple(shape for _, _, shape in actor_positions), resident_bytes=resident, budget_bytes=budget_bytes,
            separate_critic=separate_critic,
        ) if actor_positions else ()
        critic_plan = memory.plan_critic(
            tuple(shape for _, _, shape in critic_positions), resident_bytes=resident, budget_bytes=budget_bytes,
        ) if critic_positions else ()
        assert actor_plan is not None and critic_plan is not None  # Cohort admission checked both singleton bounds.
        for batch in (*actor_plan, *critic_plan):
            peak = max(peak, batch.peak_bytes)
        peak = max(peak, history_batch.peak_bytes)
        cohorts.append(_RecipeCohort(tuple(row.block for row in cohort), _pack_batches(actor_positions, actor_plan),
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
    *, debug_validation: bool, audit_behavior: bool, stale_behavior: bool,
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
            elif stale_behavior:
                behavior = mx.array([episode.behavior_logs[pos] for pos in score_positions], dtype=mx.float32)
                log_ratio = mx.clip(current - behavior, -_MAX_PPO_LOG_RATIO, _MAX_PPO_LOG_RATIO)
                ratio_detached = mx.stop_gradient(mx.exp(mx.minimum(current - behavior, _MAX_LOG_IMPORTANCE)))
                per_step_policy = -(current * ratio_detached) * adv
                kl_sum = mx.sum(mx.stop_gradient((mx.exp(log_ratio) - 1.0) - log_ratio))
                kl_count = mx.array(float(len(score_positions)), dtype=mx.float32)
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
    *, debug_validation: bool, audit_behavior: bool, stale_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales,
) -> tuple[mx.array, mx.array | None]:
    reports, worst = [], []
    for block, loss in zip(blocks, losses, strict=True):
        report, position = _block_loss(
            block, loss, difference_scale, options, debug_validation=debug_validation, audit_behavior=audit_behavior,
            stale_behavior=stale_behavior, advantages=advantages_by_episode.get(block.episode.index),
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


def _add_gradient(total: mx.array, gradient: mx.array) -> mx.array:
    return total + gradient.astype(mx.float32)


def _accumulate(total: _ParameterTree | None, gradients: _ParameterTree) -> _ParameterTree:
    if total is None:
        return tree_map(_float32, gradients)
    return total | {
        name: tree_map(_add_gradient, total[name], gradient) if name in total else tree_map(_float32, gradient)
        for name, gradient in gradients.items()
    }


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
        cls, model: RLOOModel[Step], episodes: Sequence[_Block[Step]], profile: RLOODeviceProfile | None,
        *, debug_validation: bool,
    ) -> _CohortAdjoint[Step]:
        started = profile.start() if profile is not None else None
        queries = tuple((block.episode.steps, block.positions[-1]) for block in episodes)
        prepare_batch = getattr(model, "prepare_history_batch", None)
        encode_prepared = getattr(model, "encode_prepared_history", None)
        if prepare_batch is not None and encode_prepared is not None:
            prepared_history = prepare_batch(queries)
            raw_readouts = encode_prepared(prepared_history)
        else:
            prepared_history = None
            raw_readouts = model.training_history_readouts(queries)
        readouts = [readout.astype(mx.float32) for readout in raw_readouts]
        if debug_validation and (len(readouts) != len(queries) or any(
            readout.ndim != 3 or readout.shape[0] != position + 1
            for readout, (_, position) in zip(readouts, queries, strict=True)
        )):
            raise RLOOError("RLOO history readouts must cover every position in its requested causal prefix")
        evaluating = perf_counter() if started is not None else 0.0
        mx.eval(readouts)
        if profile is not None and started is not None:
            profile.record("history_forward", started, evaluating, episodes=len(episodes))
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

        encode_prepared = getattr(self.model, "encode_prepared_history", None)

        def objective(bound_params: _ParameterTree) -> mx.array:
            module.update(bound_params)
            if self.prepared_history is not None and encode_prepared is not None:
                readouts = encode_prepared(self.prepared_history)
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
    profile: RLOODeviceProfile | None, *, debug_validation: bool,
) -> tuple[dict[int, tuple[float, ...]], dict[int, tuple[float, ...]], _CohortAdjoint[Step] | None]:
    """Compute frozen Critic values once per round to derive two-timescale GAE and TD(lambda) targets."""
    values: dict[int, list[float]] = {}
    reused_adjoint: _CohortAdjoint[Step] | None = None
    single_cohort = len(memory_plan.cohorts) == 1
    for cohort in memory_plan.cohorts:
        if not cohort.critic_batches:
            continue
        adjoint = _CohortAdjoint.prepare(model, cohort.episodes, profile, debug_validation=debug_validation)
        for block in cohort.episodes:
            if block.episode.critic is not None:
                values[block.episode.index] = []
        for blocks in cohort.critic_batches:
            entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
            assert len(entries) == len(blocks)
            started = profile.start() if profile is not None else None
            positions = tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
            selected = adjoint.select(blocks, positions)
            requests = tuple(block.request for block in blocks)
            private = tuple(data.inputs[position] for block, data in entries for position in block.positions)
            logits = model.training_critic_values(requests, readout_rows=selected, critic_inputs=private)
            if logits.ndim != 2 or logits.shape[0] != len(private) or logits.shape[1] < 2:
                raise RLOOError("Invalid frozen critic predictions")
            expected = hl_gauss_expected_value(logits)
            evaluating = perf_counter() if started is not None else 0.0
            mx.eval(expected)
            if profile is not None and started is not None:
                profile.record("critic_value_forward", started, evaluating, episodes=len(blocks), decisions=len(private))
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
    return raw_advantages, td_targets, reused_adjoint


def _build_policy_advantages[Step: RLOOStep](
    episodes: Sequence[_Episode[Step]], raw_advantages: Mapping[int, tuple[float, ...]], options: RLOOOptions,
) -> dict[int, tuple[float, ...]]:
    base: dict[int, tuple[float, ...]] = {}
    for episode in episodes:
        if not episode.policy_signal:
            continue
        if episode.index in raw_advantages:
            base[episode.index] = raw_advantages[episode.index]
        else:
            base[episode.index] = (episode.advantage,) * len(episode.steps)
    if options.advantage_norm_floor is None or not base:
        return base

    floor = options.advantage_norm_floor
    combat_sq: list[float] = []
    between_sq: list[float] = []
    for episode in episodes:
        if episode.index not in base:
            continue
        advs = base[episode.index]
        for pos, chosen in enumerate(episode.choices):
            if not chosen:
                continue
            val_sq = advs[pos] * advs[pos]
            if episode.critic is None or episode.critic.credit[pos].in_combat:
                combat_sq.append(val_sq)
            else:
                between_sq.append(val_sq)
    combat_scale = max(sqrt(fsum(combat_sq) / len(combat_sq)), floor) if combat_sq else 1.0
    between_scale = max(sqrt(fsum(between_sq) / len(between_sq)), floor) if between_sq else 1.0

    scaled: dict[int, tuple[float, ...]] = {}
    for episode in episodes:
        if episode.index not in base:
            continue
        advs = base[episode.index]
        if episode.critic is None:
            scaled[episode.index] = tuple(val / combat_scale for val in advs)
        else:
            scaled[episode.index] = tuple(
                val / (combat_scale if step.in_combat else between_scale)
                for val, step in zip(advs, episode.critic.credit, strict=True)
            )
    return scaled


def _compute_policy_scales[Step: RLOOStep](
    episodes: Sequence[_Episode[Step]], options: RLOOOptions,
) -> _PolicyScales:
    combat_choices = between_choices = 0
    for episode in episodes:
        if not episode.policy_signal:
            continue
        for pos, chosen in enumerate(episode.choices):
            if not chosen:
                continue
            if episode.critic is None or episode.critic.credit[pos].in_combat:
                combat_choices += 1
            else:
                between_choices += 1
    total_choices = combat_choices + between_choices
    if options.policy_reduction == "balancedByPhase" and combat_choices and between_choices:
        combat_policy = 0.5 / combat_choices
        between_policy = 0.5 / between_choices
    elif options.policy_reduction in ("perDecision", "balancedByPhase") and total_choices:
        combat_policy = between_policy = 1.0 / total_choices
    else:
        combat_policy = between_policy = 0.0
    combat_entropy = options.combat_entropy_weight / combat_choices if combat_choices else 0.0
    between_entropy = options.between_combat_entropy_weight / between_choices if between_choices else 0.0
    return _PolicyScales(combat_policy, between_policy, combat_entropy, between_entropy)


def _cohort_critic_backward[Step: RLOOStep](
    module: nn.Module, model: _CriticRLOOModel[Step], params: _ParameterTree,
    cohort: _RecipeCohort[Step], adjoint: _CohortAdjoint[Step], gradients: _ParameterTree | None,
    options: RLOOOptions, critic_scales: tuple[float, float], td_targets: Mapping[int, tuple[float, ...]],
    profile: RLOODeviceProfile | None, *, debug_validation: bool,
) -> tuple[list[mx.array], _ParameterTree | None]:
    """Train HL-Gauss Critic cross-entropy against TD(lambda) targets in bounded device batches."""
    def objective(
        bound_params: _ParameterTree, readouts: Sequence[mx.array], *,
        requests: tuple[TrainingLossRequest[Step], ...], private: tuple[CriticInputs, ...],
        entries: tuple[tuple[_Block[Step], _CriticEpisode], ...],
    ) -> tuple[mx.array, mx.array]:
        module.update(bound_params)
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
    for blocks in cohort.critic_batches:
        entries = tuple((block, data) for block in blocks if (data := block.episode.critic) is not None)
        assert len(entries) == len(blocks)
        started = profile.start() if profile is not None else None
        positions = tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
        selected = adjoint.select(blocks, positions)
        requests = tuple(block.request for block in blocks)
        private = tuple(data.inputs[position] for block, data in entries for position in block.positions)

        try:
            (total, stats), (block_gradients, d_readouts) = mx.value_and_grad(
                partial(objective, requests=requests, private=private, entries=entries), argnums=(0, 1),
            )(params, selected)
            cotangents = adjoint.accumulate(blocks, positions, d_readouts)
        finally:
            module.update(params)
        gradients = _accumulate(gradients, block_gradients)
        flags = (
            mx.stack((mx.isfinite(total) & mx.all(mx.isfinite(stats)), _finite({"historyCotangents": cotangents})))
            if debug_validation else None
        )
        evaluating = perf_counter() if started is not None else 0.0
        mx.eval(gradients, cotangents, stats, flags)
        if profile is not None and started is not None:
            profile.record("critic_gradient_batch", started, evaluating, episodes=len(blocks), decisions=len(private))
        if flags is not None:
            total_finite, cotangents_finite = flags.tolist()
            if not total_finite:
                raise RLOOError("Nonfinite RLOO objective or metrics")
            if not cotangents_finite:
                raise RLOOError("Nonfinite RLOO history cotangent")
        reports.append(stats)
    return reports, gradients


def _differentiate_device_batch[Step: RLOOStep](
    module: nn.Module, parameters: TrainingParameterGroups, blocks: tuple[_Block[Step], ...], difference_scale: float,
    options: RLOOOptions, adjoint: _CohortAdjoint[Step], gradients: _ParameterTree | None,
    profile: RLOODeviceProfile | None, *, debug_validation: bool, audit_behavior: bool, stale_behavior: bool,
    advantages_by_episode: Mapping[int, tuple[float, ...]], policy_scales: _PolicyScales,
) -> tuple[mx.array, _ParameterTree | None, float | None, mx.array | None]:
    started = profile.start() if profile is not None else None
    positions = tuple(mx.array(block.positions, dtype=mx.int32) for block in blocks)
    selected = adjoint.select(blocks, positions)
    requests = tuple(block.request for block in blocks)

    detached_targets = getattr(adjoint.model, "detached_successor_targets", None)
    use_pcgrad = (
        bool(getattr(adjoint.model, "_supports_pcgrad", False))
        and options.difference_grad_cap is not None
        and options.difference_grad_cap > 0
        and any(req[3] for req in requests)
    )
    pcgrad_cap = mx.array(options.difference_grad_cap, dtype=mx.float32) if use_pcgrad else None

    def report(readouts: Sequence[mx.array], stats_probe: mx.array | None = None) -> tuple[mx.array, mx.array | None]:
        extra = {"pcgrad_cap": pcgrad_cap, "pcgrad_stats": stats_probe} if stats_probe is not None else {}
        losses = adjoint.model.training_batch_losses(requests, readout_rows=readouts, **extra)
        if debug_validation and len(losses) != len(blocks):
            raise RLOOError("RLOO device results must correspond to the requested episode blocks")
        return _stack_reports(
            blocks, losses, difference_scale, options,
            debug_validation=debug_validation, audit_behavior=audit_behavior,
            stale_behavior=stale_behavior, advantages_by_episode=advantages_by_episode,
            policy_scales=policy_scales,
        )

    flags = None
    pcgrad_stats: mx.array | None = None
    actor_signal = any(block.has_actor_signal for block in blocks)
    has_diff_request = any(req[3] for req in requests)
    target_scope = detached_targets(requests) if detached_targets is not None and has_diff_request else nullcontext()
    with target_scope:
        if not actor_signal:
            values, worst_positions = report(selected)
            phase = "audit_batch" if audit_behavior else "metrics_batch"
            evaluating = perf_counter() if started is not None else 0.0
            mx.eval(values, worst_positions)
        else:
            params = parameters.actor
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
                flags = mx.stack((mx.isfinite(total), _finite({"historyCotangents": cotangents})))
            phase = "gradient_batch"
            evaluating = perf_counter() if started is not None else 0.0
            mx.eval(gradients, cotangents, values, worst_positions, flags, pcgrad_stats)

    if profile is not None and started is not None:
        profile.record(phase, started, evaluating, episodes=len(blocks),
                       decisions=sum(len(block.positions) for block in blocks))

    max_error = None
    if worst_positions is not None:
        errors = cast(list[float], values[:, -1].tolist())
        max_error = max(errors)
        if max_error > options.behavior_log_probability_tolerance:
            row = next(row for row, error in enumerate(errors) if error > options.behavior_log_probability_tolerance)
            episode = blocks[row].episode
            position = int(cast(int, worst_positions[row].item()))
            context = _batch_context(blocks)
            raise RLOOBehaviorAuditError(episode.index, position, sum(episode.choices[:position]),
                                         errors[row], options.behavior_log_probability_tolerance,
                                         batch_context=context)
    if flags is not None:
        total_finite, cotangents_finite = flags.tolist()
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


def _finite(tree: _ParameterTree) -> mx.array:
    checks = [mx.all(mx.isfinite(leaf)) for _, leaf in tree_flatten(tree)]
    return mx.all(mx.stack(checks)) if checks else mx.array(True)


def _gradient_norm_parts(tree: _ParameterTree) -> tuple[mx.array, mx.array]:
    leaves = [leaf for _, leaf in tree_flatten(tree) if leaf.size]
    if not leaves:
        zero = mx.array(0.0, dtype=mx.float32)
        return zero, zero
    # Scale before squaring so a finite FP32 gradient cannot overflow the norm reduction.
    peak = mx.max(mx.stack([mx.max(mx.abs(leaf)) for leaf in leaves]))
    normalizer = mx.maximum(peak, 2**-126)
    inv_root = mx.rsqrt(normalizer)
    squared = mx.sum(mx.stack([mx.sum(mx.square((leaf * inv_root) * inv_root)) for leaf in leaves]))
    return normalizer, squared


def _publish_update(
    model: nn.Module, optimizer: Optimizer, params: _ParameterTree, grads: _ParameterTree, profile: RLOODeviceProfile | None,
) -> None:
    started = profile.start() if profile is not None else None
    # Optimizers replace slots while building their lazy update. Preserve the
    # prior tree until that update materializes and the model can take ownership.
    original_state = tree_map(lambda array: array, optimizer.state)
    try:
        next_params = optimizer.apply_gradients(grads, params)
        finite = _finite({"parameters": next_params, "optimizer": optimizer.state})
        evaluating = perf_counter() if started is not None else 0.0
        mx.eval(next_params, optimizer.state, finite)
        if not finite.item():
            raise RLOOError("Nonfinite RLOO optimizer update")
        model.update(next_params)
        if profile is not None and started is not None:
            profile.record("optimizer", started, evaluating)
    except BaseException:
        model.update(params)
        optimizer.state = original_state
        raise


@dataclass(slots=True)
class _ComputedUpdate:
    metrics: RLOOMetrics
    gradients: _ParameterTree | None


def _critic_explained_variance(
    target_sets: tuple[list[float], ...], count: int, squared_error: float, residual_sum: float,
) -> float | None:
    if not count:
        return None
    target_mean = fsum(map(fsum, target_sets)) / count
    target_variance = fsum((value - target_mean)**2 for targets in target_sets for value in targets) / count
    residual_variance = max(0.0, squared_error / count - (residual_sum / count)**2)
    return 1 - residual_variance / target_variance if target_variance > 1e-24 else None


def _compute_update[Step: RLOOStep](
    model: RLOOModel[Step], episodes: Sequence[_Episode[Step]], *, group_count: int, tied_groups: int,
    policy_decisions: int, options: RLOOOptions, debug_validation: bool, profile: RLOODeviceProfile | None,
    memory_plan: _RecipeMemoryPlan[Step], critic_model: _CriticRLOOModel[Step] | None, stale_behavior: bool,
    parameters: TrainingParameterGroups,
    advantages_by_episode: Mapping[int, tuple[float, ...]],
    td_targets: Mapping[int, tuple[float, ...]],
    policy_scales: _PolicyScales,
    reused_adjoint: _CohortAdjoint[Step] | None = None,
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
    # MLX retains empty parameter subtrees after freezing a module.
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
            adjoint = _CohortAdjoint.prepare(model, cohort.episodes, profile, debug_validation=debug_validation)
        if critic_model is not None and cohort.critic_batches:
            value_reports, gradients = _cohort_critic_backward(
                model, critic_model, parameters.critic, cohort, adjoint, gradients, options, critic_scales,
                td_targets, profile, debug_validation=debug_validation,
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
                model, parameters, blocks, difference_scale, options, adjoint, gradients, profile,
                debug_validation=debug_validation, audit_behavior=audit_behavior,
                stale_behavior=stale_behavior, advantages_by_episode=advantages_by_episode,
                policy_scales=policy_scales,
            )
            metrics_batches.append(values)
            if batch_pcgrad is not None:
                pcgrad_batches.append(batch_pcgrad)
            if batch_error is not None:
                max_error = batch_error if max_error is None else max(max_error, batch_error)

        started = profile.start() if profile is not None else None
        history_gradient = adjoint.gradient(model, parameters.history) if train_history else None
        if history_gradient is not None:
            contraction, contribution = history_gradient
            gradients = _accumulate(gradients, contribution)
            evaluating = perf_counter() if started is not None else 0.0
            mx.eval(gradients)
            if debug_validation and not isfinite(contraction.item()):
                raise RLOOError("Nonfinite RLOO history gradient")
            adjoint_cohorts += 1
            if profile is not None and started is not None:
                profile.record("history_backward", started, evaluating, episodes=len(adjoint.queries))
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
    explained_variance = _critic_explained_variance(
        (combat_mc_targets, between_mc_targets), critic_decisions, combat_sq + between_sq, combat_res + between_res,
    )
    objective_value = _checked_objective(options, policy_loss, difference_loss, value_loss)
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
        gradients is not None, device_batches, multi_episode_batches, max_width, adjoint_cohorts, profile,
        estimated_peak_active_bytes=memory_plan.peak_bytes,
        critic_value_loss=value_loss if critic_decisions else None,
        critic_explained_variance=explained_variance,
        critic_decisions=critic_decisions,
        critic_combat_value_loss=combat_ce / combat_count if combat_count else None,
        critic_combat_explained_variance=_critic_explained_variance(
            (combat_mc_targets,), combat_count, combat_sq, combat_res,
        ),
        critic_combat_decisions=combat_count,
        critic_between_combat_value_loss=between_ce / between_count if between_count else None,
        critic_between_combat_explained_variance=_critic_explained_variance(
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


def _checked_objective(options: RLOOOptions, policy_loss: float, difference_loss: float, value_loss: float) -> float:
    objective_value = policy_loss + options.difference_weight * difference_loss + options.critic_value_weight * value_loss
    if any(not isfinite(value) or abs(value) > _FLOAT32_MAX
           for value in (objective_value, policy_loss, difference_loss, value_loss)):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return objective_value


def _validate_and_publish(
    model: nn.Module, optimizer: Optimizer, params: _ParameterTree, gradients: _ParameterTree | None,
    profile: RLOODeviceProfile | None,
    *, max_grad_norm: float | None, debug_validation: bool,
) -> tuple[float | None, float | None]:
    norm = clip_scale = None
    if gradients is not None:
        # Each contribution only adds to the FP32 buffer. An infinity or NaN
        # therefore remains nonfinite until the final pre-optimizer audit.
        started = profile.start() if profile is not None else None
        finite = _finite(gradients)
        report_norm = max_grad_norm is not None or debug_validation or profile is not None
        norm_parts = _gradient_norm_parts(gradients) if report_norm else None
        evaluating = perf_counter() if started is not None else 0.0
        if norm_parts is not None:
            mx.eval(finite, *norm_parts)
        if not finite.item():
            raise RLOOError("Nonfinite RLOO gradient")
        if norm_parts is not None:
            normalizer, squared = norm_parts
            norm = float(normalizer.item()) * sqrt(float(squared.item()))
            clip_scale = max_grad_norm / norm if max_grad_norm is not None and norm > max_grad_norm else 1.0
        if profile is not None and started is not None:
            profile.record("gradient_validation", started, evaluating)
        if clip_scale is not None and clip_scale < 1.0:
            if 0.0 < clip_scale < 2**-126:
                # Preserve a representable clipped result when the scale itself is subnormal.
                root = sqrt(clip_scale)
                gradients = tree_map(lambda gradient: (gradient * root) * root, gradients)
            else:
                gradients = tree_map(lambda gradient: gradient * clip_scale, gradients)
        # Unused branches have zero derivatives. Preserve their optimizer momentum and decay.
        missing = {name: tree_map(lambda parameter: mx.zeros(parameter.shape, dtype=mx.float32), value)
                   for name, value in params.items() if name not in gradients}
        gradients |= missing
        _publish_update(model, optimizer, params, gradients, profile)
    return norm, clip_scale


def train_rloo[Step: RLOOStep](
    model: RLOOModel[Step], optimizer: Optimizer, groups: Sequence[Sequence[Rollout[Step]]], *,
    options: RLOOOptions, training_memory_budget_bytes: int, auxiliary: Sequence[Sequence[Step]] = (),
    debug_validation: bool = False, profile_device_memory: bool = False, stale_behavior: bool = False,
    shared_peak_window: bool = False,
) -> RLOOMetrics:
    """Apply whole-run RLOO/PPO + two-timescale HL-Gauss Critic updates over one or more epochs."""
    if not isinstance(model, nn.Module):
        raise TypeError("RLOO model must be an MLX module")
    if type(training_memory_budget_bytes) is not int or training_memory_budget_bytes <= 0:
        raise RLOOError("Training memory planning requires a positive byte budget")
    critic_model = None
    if options.critic_value_weight:
        if not isinstance(model, _CriticRLOOModel):
            raise RLOOError("Critic updates require a model with a value head")
        critic_model = model
    episodes, tied_groups, policy_decisions = _prepare(
        groups, auxiliary, options, debug_validation=debug_validation, stale_behavior=stale_behavior,
    )
    profile = RLOODeviceProfile(shared_peak_window=shared_peak_window) if profile_device_memory else None
    planning = perf_counter() if profile is not None else 0.0
    mx.eval(model.parameters(), optimizer.state)
    encoder_ema = model if isinstance(model, SceneEncoderEMA) else None
    if encoder_ema is not None and options.difference_enabled:
        mx.eval(encoder_ema.scene_ema_parameters())
    params: _ParameterTree = model.trainable_parameters()
    gradients = 4 * sum(array.size for _, array in tree_flatten(params))
    memory = model.training_memory(mx.get_active_memory(), gradients)
    memory_plan = _plan_recipe_update(
        model, episodes, memory=memory, budget_bytes=training_memory_budget_bytes,
        optimizer_peak_bytes=memory.optimizer_peak(muon=isinstance(optimizer, MultiOptimizer)),
        separate_critic=critic_model is not None,
    )
    if profile is not None:
        profile.phases["batch_planning"] = perf_counter() - planning

    reused_adjoint: _CohortAdjoint[Step] | None = None
    raw_advantages: dict[int, tuple[float, ...]] = {}
    td_targets: dict[int, tuple[float, ...]] = {}
    if critic_model is not None:
        raw_advantages, td_targets, reused_adjoint = _collect_critic_credit_and_targets(
            critic_model, memory_plan, options, profile, debug_validation=debug_validation,
        )
    advantages_by_episode = _build_policy_advantages(episodes, raw_advantages, options)
    policy_scales = _compute_policy_scales(episodes, options)

    first_max_error: float | None = None
    final_metrics: RLOOMetrics | None = None
    gradient_norm: float | None = None
    gradient_clip_scale: float | None = None
    any_did_update = False

    for epoch in range(options.update_epochs):
        epoch_stale = stale_behavior or epoch > 0
        epoch_params = model.trainable_parameters() if epoch > 0 else params
        computed = _compute_update(
            model, episodes, group_count=len(groups), tied_groups=tied_groups,
            policy_decisions=policy_decisions, options=options,
            debug_validation=debug_validation, profile=profile, memory_plan=memory_plan,
            critic_model=critic_model, stale_behavior=epoch_stale,
            parameters=model.training_parameter_groups(epoch_params),
            advantages_by_episode=advantages_by_episode,
            td_targets=td_targets,
            policy_scales=policy_scales,
            reused_adjoint=reused_adjoint if epoch == 0 else None,
        )
        if epoch == 0:
            reused_adjoint = None
            first_max_error = computed.metrics.max_behavior_log_probability_error
        gradient_norm, gradient_clip_scale = _validate_and_publish(
            model, optimizer, epoch_params, computed.gradients, profile,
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

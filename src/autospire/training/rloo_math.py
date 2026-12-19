"""Options, metrics and whole-batch preparation for Route B updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Sized
from dataclasses import dataclass, field
from math import fsum, isfinite, sqrt
from typing import Literal, NamedTuple, Protocol

from autospire.config import (
    DEFAULT_CRITIC_MAX_GRAD_NORM,
    DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
    DEFAULT_MAX_GRAD_NORM,
    real,
    string,
)
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.training.critic_credit import CriticCreditStep, mc_targets

_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...], bool]
type CriticValueReduction = Literal["perDecision", "balancedByPhase"]
type PolicyReduction = Literal["episodeSum", "perDecision", "balancedByPhase"]


class TrainingBatchLosses[Array](NamedTuple):
    """Request-ordered policy columns, successor errors and optional Critic bin logits."""

    log_probs: Array
    differences: Array
    entropies: Array
    critic_logits: Array | None = None


class RLOOError(ValueError):
    """A trajectory or model result fails the synchronous update contract."""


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


class RLOOStep(Protocol):
    @property
    def has_choice(self) -> bool: ...

    @property
    def targets(self) -> Sized: ...


@dataclass(frozen=True, slots=True)
class RLOOOptions:
    difference_weight: float = 0.0
    behavior_log_probability_tolerance: float = 1e-4
    critic_value_weight: float = 0.0
    combat_lambda: float = 0.95
    critic_value_reduction: CriticValueReduction = "balancedByPhase"
    max_grad_norm: float | None = None
    critic_max_grad_norm: float = DEFAULT_CRITIC_MAX_GRAD_NORM
    critic_trunk_grad_scale: float = DEFAULT_CRITIC_TRUNK_GRAD_SCALE
    scene_encoder_ema_decay: float = 0.98
    difference_grad_cap: float | None = 0.2
    policy_reduction: PolicyReduction = "balancedByPhase"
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
        if not 0 <= self.combat_lambda <= 1:
            raise RLOOError("combatLambda must be in [0, 1]")
        if self.critic_value_reduction not in ("perDecision", "balancedByPhase"):
            raise RLOOError("criticValueReduction must be perDecision or balancedByPhase")
        if self.policy_reduction not in ("episodeSum", "perDecision", "balancedByPhase"):
            raise RLOOError("policyReduction must be episodeSum, perDecision, or balancedByPhase")
        if self.max_grad_norm is not None and (not isfinite(self.max_grad_norm) or self.max_grad_norm <= 0):
            raise RLOOError("maxGradNorm must be positive and finite")
        if not isfinite(self.critic_max_grad_norm) or self.critic_max_grad_norm <= 0:
            raise RLOOError("criticMaxGradNorm must be positive and finite")
        if not 0 <= self.critic_trunk_grad_scale <= _FLOAT32_MAX:
            raise RLOOError("criticTrunkGradScale must be finite and nonnegative")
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

    @classmethod
    def from_config(cls, fields: JSONObject) -> RLOOOptions:
        value_weight = real(fields, "criticValueWeight", 0.5)
        if not value_weight:
            raise RLOOError("criticValueWeight must be positive")
        reduction = string(fields, "criticValueReduction", "balancedByPhase")
        if reduction != "perDecision" and reduction != "balancedByPhase":
            raise RLOOError("criticValueReduction must be perDecision or balancedByPhase")
        policy_reduction = string(fields, "policyReduction", "balancedByPhase")
        if policy_reduction not in ("episodeSum", "perDecision", "balancedByPhase"):
            raise RLOOError("policyReduction must be episodeSum, perDecision, or balancedByPhase")
        return cls(
            difference_weight=real(fields, "differenceWeight", 0.0),
            behavior_log_probability_tolerance=real(fields, "behaviorLogProbabilityTolerance"),
            critic_value_weight=value_weight,
            combat_lambda=real(fields, "combatLambda", 0.95),
            critic_value_reduction=reduction,
            max_grad_norm=real(fields, "maxGradNorm", DEFAULT_MAX_GRAD_NORM),
            critic_max_grad_norm=real(fields, "criticMaxGradNorm", DEFAULT_CRITIC_MAX_GRAD_NORM),
            critic_trunk_grad_scale=real(fields, "criticTrunkGradScale", DEFAULT_CRITIC_TRUNK_GRAD_SCALE),
            scene_encoder_ema_decay=real(fields, "sceneEncoderEmaDecay", 0.98),
            difference_grad_cap=real(fields, "differenceGradCap", 0.2),
            policy_reduction=policy_reduction,
            advantage_norm_floor=(real(fields, "advantageNormFloor")
                                  if fields.get("advantageNormFloor") is not None else None),
            combat_entropy_weight=real(fields, "combatEntropyWeight", 0.0),
            between_combat_entropy_weight=real(fields, "betweenCombatEntropyWeight", 0.0),
        )


@dataclass(frozen=True, slots=True)
class Rollout[Step: RLOOStep]:
    """One complete run with its observed terminal progress."""

    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    critic_inputs: Sequence[CriticInputs | None] | None = None
    critic_credit: Sequence[CriticCreditStep] | None = None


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
    actor_gradient_norm: float | None = None
    actor_gradient_clip_scale: float | None = None
    critic_gradient_norm: float | None = None
    critic_gradient_clip_scale: float | None = None
    critic_trunk_grad_cos: float | None = None
    critic_trunk_grad_ratio: float | None = None
    critic_device_batch_count: int = 0
    difference_grad_cos: float | None = None
    difference_grad_conflict_fraction: float | None = None
    difference_grad_raw_ratio: float | None = None
    difference_grad_effective_ratio: float | None = None
    combat_entropy: float | None = None
    between_combat_entropy: float | None = None
    combat_mean_prob: float | None = None
    between_combat_mean_prob: float | None = None
    credit_diagnostics: JSONObject = field(default_factory=dict)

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
        if self.difference_grad_cos is not None:
            result.update(
                differenceGradCos=self.difference_grad_cos,
                differenceGradConflictFraction=self.difference_grad_conflict_fraction,
                differenceGradRawRatio=self.difference_grad_raw_ratio,
                differenceGradEffectiveRatio=self.difference_grad_effective_ratio,
            )
        for key, value in (
            ("actorGradientNorm", self.actor_gradient_norm),
            ("actorGradientClipScale", self.actor_gradient_clip_scale),
            ("criticGradientNorm", self.critic_gradient_norm),
            ("criticGradientClipScale", self.critic_gradient_clip_scale),
            ("criticTrunkGradCos", self.critic_trunk_grad_cos),
            ("criticTrunkGradRatio", self.critic_trunk_grad_ratio),
            ("combatEntropy", self.combat_entropy),
            ("betweenCombatEntropy", self.between_combat_entropy),
            ("combatMeanProb", self.combat_mean_prob),
            ("betweenCombatMeanProb", self.between_combat_mean_prob),
        ):
            if value is not None:
                result[key] = value
        if self.credit_diagnostics:
            result["creditDiagnostics"] = self.credit_diagnostics
        return result


def group_advantages(rewards: Sequence[float]) -> tuple[float, ...]:
    """Subtract the mean reward of the other rollouts from each reward."""
    size = len(rewards)
    if size < 2 or not all(isfinite(reward) for reward in rewards):
        raise RLOOError("A RLOO group requires at least two finite episode rewards")
    lowest, highest = min(rewards), max(rewards)
    if lowest == highest:
        return (0.0,) * size
    origin = lowest / 2 + highest / 2
    centered = tuple(reward - origin for reward in rewards)
    mean = fsum(value / size for value in centered)
    leave_one_out = size / (size - 1)
    advantages = tuple((value - mean) * leave_one_out for value in centered)
    if not all(isfinite(advantage) for advantage in advantages):
        raise RLOOError("Nonfinite RLOO advantage")
    return advantages


@dataclass(frozen=True, slots=True)
class CriticEpisodeData:
    inputs: tuple[CriticInputs, ...]
    credit: Sequence[CriticCreditStep]
    score: float
    mc_targets: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PreparedEpisode[Step: RLOOStep]:
    index: int
    steps: Sequence[Step]
    choices: tuple[bool, ...]
    covered: tuple[bool, ...]
    behavior_logs: Sequence[float]
    advantage: float
    policy_scale: float
    policy_signal: bool
    critic: CriticEpisodeData | None = None
    # Only qualified decisions enter the batch statistics, even when zero credit
    # lets the Actor skip a forward. Auxiliary-only episodes have no such decisions.
    normalization_choices: tuple[bool, ...] = ()


@dataclass(frozen=True, slots=True)
class PolicyScales:
    combat_policy: float
    between_policy: float
    combat_entropy: float
    between_entropy: float


def valid_behavior_logs(logs: Sequence[float], choices: tuple[bool, ...]) -> bool:
    return len(logs) == len(choices) and all(
        not selected or -_FLOAT32_MAX <= log_probability <= 0
        for selected, log_probability in zip(choices, logs, strict=True)
    )


def has_difference_targets(step: RLOOStep) -> bool:
    visible = getattr(step, "has_visible_targets", None)
    return bool(step.targets) if visible is None else bool(visible)


def prepare_episodes[Step: RLOOStep](
    groups: Sequence[Sequence[Rollout[Step]]], auxiliary: Sequence[Sequence[Step]], options: RLOOOptions,
    *, debug_validation: bool,
) -> tuple[list[PreparedEpisode[Step]], int, int]:
    episodes: list[PreparedEpisode[Step]] = []
    tied_groups = 0
    policy_decisions = 0
    group_count = len(groups)
    use_difference = options.difference_enabled
    for group in groups:
        advantages = group_advantages([run.reward for run in group])
        tied_groups += not any(advantages)
        scale = 1 / (group_count * len(group))
        for run, advantage in zip(group, advantages, strict=True):
            choices = tuple(step.has_choice for step in run.steps)
            choice_count = sum(choices)
            policy_decisions += choice_count
            critic = None
            if options.critic_value_weight and run.steps:
                if run.critic_inputs is None or run.critic_credit is None:
                    raise RLOOError("Critic updates require private input and credit data for each rollout")
                inputs = tuple(value for value in run.critic_inputs if value is not None)
                if len(inputs) != len(run.steps) or len(run.critic_inputs) != len(inputs) or len(run.critic_credit) != len(inputs):
                    raise RLOOError("Critic rollout data must match every settled step")
                critic = CriticEpisodeData(inputs, run.critic_credit, run.reward, mc_targets(run.critic_credit, run.reward))
            # The frozen Critic can assign combat credit even in a tied group.
            # Without Critic phase data, all choices use the combat scales.
            policy_signal = choice_count != 0 and (
                critic is not None or advantage != 0 or options.combat_entropy_weight > 0
            )
            if debug_validation and not valid_behavior_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("Behavior audit requires settled steps and their behavior log probabilities")
            actor_choices = choices if policy_signal or debug_validation else (False,) * len(choices)
            episodes.append(PreparedEpisode(
                len(episodes), run.steps, actor_choices,
                tuple(use_difference and has_difference_targets(step) for step in run.steps),
                run.behavior_log_probabilities, advantage, scale, policy_signal, critic,
                normalization_choices=choices,
            ))
    if use_difference:
        for steps in auxiliary:
            episodes.append(PreparedEpisode(
                len(episodes), steps, (False,) * len(steps),
                tuple(has_difference_targets(step) for step in steps),
                (), 0.0, 0.0, False,
            ))
    return episodes, tied_groups, policy_decisions


def build_policy_advantages[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], raw_advantages: Mapping[int, tuple[float, ...]], options: RLOOOptions,
) -> dict[int, tuple[float, ...]]:
    base: dict[int, tuple[float, ...]] = {}
    for episode in episodes:
        if not episode.policy_signal:
            continue
        if episode.critic is not None:
            advantages = raw_advantages.get(episode.index)
            if advantages is None or len(advantages) != len(episode.steps):
                raise RLOOError("Expected one policy advantage per settled step")
            base[episode.index] = advantages
        else:
            base[episode.index] = (episode.advantage,) * len(episode.steps)
    if options.advantage_norm_floor is None or not base:
        return base

    floor = options.advantage_norm_floor
    combat_sq: list[float] = []
    between_sq: list[float] = []
    for episode in episodes:
        advs = base.get(episode.index)
        for pos, chosen in enumerate(episode.normalization_choices):
            if not chosen:
                continue
            val_sq = advs[pos] * advs[pos] if advs is not None else 0.0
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


def compute_policy_scales[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], options: RLOOOptions,
) -> PolicyScales:
    combat_choices = between_choices = 0
    for episode in episodes:
        for pos, chosen in enumerate(episode.normalization_choices):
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
    return PolicyScales(combat_policy, between_policy, combat_entropy, between_entropy)


def critic_explained_variance(
    target_sets: tuple[list[float], ...], count: int, squared_error: float, residual_sum: float,
) -> float | None:
    if not count:
        return None
    target_mean = fsum(map(fsum, target_sets)) / count
    target_variance = fsum((value - target_mean)**2 for targets in target_sets for value in targets) / count
    residual_variance = max(0.0, squared_error / count - (residual_sum / count)**2)
    return 1 - residual_variance / target_variance if target_variance > 1e-24 else None


def checked_objective(options: RLOOOptions, policy_loss: float, difference_loss: float, value_loss: float) -> float:
    objective_value = policy_loss + options.difference_weight * difference_loss + options.critic_value_weight * value_loss
    if any(not isfinite(value) or abs(value) > _FLOAT32_MAX
           for value in (objective_value, policy_loss, difference_loss, value_loss)):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return objective_value

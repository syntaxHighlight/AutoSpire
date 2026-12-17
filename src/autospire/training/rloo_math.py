"""Framework-agnostic RLOO/PPO options, metrics, advantages, and episode preparation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Sized
from dataclasses import dataclass, field, replace
from math import fsum, isfinite, sqrt
from typing import Literal, NamedTuple, Protocol

from autospire.config import integer, real, string
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.training.critic_credit import CriticCreditResult, CriticCreditStep

_FLOAT32_MAX = float.fromhex("0x1.fffffep127")
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...], bool]
type CriticValueReduction = Literal["perDecision", "balancedByPhase"]
type PolicyReduction = Literal["episodeSum", "perDecision", "balancedByPhase"]
type PolicyObjective = Literal["ppo", "cispo"]


class TrainingBatchLosses[Array](NamedTuple):
    """Compact 1-D columns in request order. Policy columns cover choices, MSE covers supervised steps."""

    log_probs: Array
    differences: Array
    entropies: Array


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


class RLOOStep(Protocol):
    @property
    def has_choice(self) -> bool: ...

    @property
    def targets(self) -> Sized: ...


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
    critic_value_reduction: CriticValueReduction = "balancedByPhase"
    critic_warmup_rounds: int = 0
    max_grad_norm: float | None = None
    scene_encoder_ema_decay: float = 0.98
    difference_grad_cap: float | None = 0.2
    ppo_clip_epsilon: float | None = None
    policy_objective: PolicyObjective = "cispo"
    cispo_clip_high: float | None = None
    vtrace_rho_bar: float | None = None
    vtrace_c_bar: float | None = None
    vtrace_min_lag: int = 2
    update_epochs: int = 1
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
        if self.policy_objective not in ("ppo", "cispo"):
            raise RLOOError("policyObjective must be ppo or cispo")
        if self.cispo_clip_high is not None and (not isfinite(self.cispo_clip_high) or self.cispo_clip_high <= 0):
            raise RLOOError("cispoClipHigh must be positive and finite")
        if self.vtrace_rho_bar is not None and (not isfinite(self.vtrace_rho_bar) or self.vtrace_rho_bar <= 0):
            raise RLOOError("vtraceRhoBar must be positive and finite")
        if self.vtrace_c_bar is not None:
            if not isfinite(self.vtrace_c_bar) or self.vtrace_c_bar <= 0:
                raise RLOOError("vtraceCBar must be positive and finite")
            if self.vtrace_rho_bar is None:
                raise RLOOError("vtraceCBar requires vtraceRhoBar")
        if type(self.vtrace_min_lag) is not int or self.vtrace_min_lag < 0:
            raise RLOOError("vtraceMinLag must be a nonnegative integer")
        if type(self.update_epochs) is not int or self.update_epochs < 1:
            raise RLOOError("updateEpochs must be an integer of at least 1")
        if self.update_epochs > 1 and not self.uses_importance_ratio:
            raise RLOOError("updateEpochs > 1 requires ppoClipEpsilon")
        if self.advantage_norm_floor is not None and (
            not isfinite(self.advantage_norm_floor) or self.advantage_norm_floor <= 0
        ):
            raise RLOOError("advantageNormFloor must be positive and finite")

    @property
    def effective_cispo_clip_high(self) -> float | None:
        return self.cispo_clip_high if self.cispo_clip_high is not None else self.ppo_clip_epsilon

    @property
    def uses_importance_ratio(self) -> bool:
        if self.policy_objective == "cispo":
            return self.effective_cispo_clip_high is not None
        return self.ppo_clip_epsilon is not None

    @property
    def effective_vtrace_c_bar(self) -> float | None:
        return self.vtrace_c_bar if self.vtrace_c_bar is not None else self.vtrace_rho_bar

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
        ppo_clip_epsilon = real(fields, "ppoClipEpsilon") if fields.get("ppoClipEpsilon") is not None else None
        policy_objective = string(fields, "policyObjective", "cispo")
        if policy_objective not in ("ppo", "cispo"):
            raise RLOOError("policyObjective must be ppo or cispo")
        cispo_clip_high = real(fields, "cispoClipHigh") if fields.get("cispoClipHigh") is not None else None
        vtrace_rho_bar = real(fields, "vtraceRhoBar") if fields.get("vtraceRhoBar") is not None else None
        vtrace_c_bar = real(fields, "vtraceCBar") if fields.get("vtraceCBar") is not None else None
        vtrace_min_lag = integer(fields, "vtraceMinLag", 2, minimum=0)
        update_epochs = integer(fields, "updateEpochs", 1, minimum=1)
        has_clip = (
            ppo_clip_epsilon is not None
            or (policy_objective == "cispo" and cispo_clip_high is not None)
        )
        if integer(fields, "maxPolicyLag", 0, minimum=0) > 0 and not has_clip:
            raise RLOOError("maxPolicyLag > 0 requires a positive ppoClipEpsilon")
        return cls(
            difference_weight=real(fields, "differenceWeight", 1.0),
            behavior_log_probability_tolerance=real(fields, "behaviorLogProbabilityTolerance"),
            critic_value_weight=value_weight,
            critic_credit_weight=real(fields, "criticCreditWeight", 0.5),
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
            ppo_clip_epsilon=ppo_clip_epsilon,
            policy_objective=policy_objective,
            cispo_clip_high=cispo_clip_high,
            vtrace_rho_bar=vtrace_rho_bar,
            vtrace_c_bar=vtrace_c_bar,
            vtrace_min_lag=vtrace_min_lag,
            update_epochs=update_epochs,
            policy_reduction=policy_reduction,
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
    max_group_lag: int | None = None
    mean_group_lag: float | None = None
    vtrace_episodes: int = 0
    microbatch_count: int = 1
    policy_lag_diagnostics: JSONObject = field(default_factory=dict)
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
            ("maxGroupLag", self.max_group_lag),
            ("meanGroupLag", self.mean_group_lag),
        ):
            if value is not None:
                result[key] = value
        if self.vtrace_episodes:
            result["vtraceEpisodes"] = self.vtrace_episodes
        if self.microbatch_count > 1:
            result["microbatchCount"] = self.microbatch_count
        if self.policy_lag_diagnostics:
            result["policyLagDiagnostics"] = self.policy_lag_diagnostics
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
    lag: int = 0
    tied_group: bool = False


@dataclass(frozen=True, slots=True)
class PolicyScales:
    combat_policy: float
    between_policy: float
    combat_entropy: float
    between_entropy: float


@dataclass(slots=True)
class RunningNormalization:
    """Cross-round EMA per-group counts and advantage RMS^2 for streaming microbatch accumulation."""

    decay: float = 0.9
    policy_combat_per_group: float | None = None
    policy_between_per_group: float | None = None
    critic_combat_per_group: float | None = None
    critic_between_per_group: float | None = None
    difference_per_group: float | None = None
    combat_adv_sq: float | None = None
    between_adv_sq: float | None = None
    combat_rloo_sq: float | None = None
    between_rloo_sq: float | None = None
    combat_gae_sq: float | None = None
    between_gae_sq: float | None = None

    def _blend(self, current: float | None, observed: float) -> float:
        if current is None:
            return observed
        return self.decay * current + (1.0 - self.decay) * observed

    def bootstrap_credit_if_needed(
        self,
        *,
        combat_rloo_sq_mean: float | None = None,
        between_rloo_sq_mean: float | None = None,
        combat_gae_sq_mean: float | None = None,
        between_gae_sq_mean: float | None = None,
    ) -> None:
        if self.combat_rloo_sq is None and combat_rloo_sq_mean is not None:
            self.combat_rloo_sq = combat_rloo_sq_mean
        if self.between_rloo_sq is None and between_rloo_sq_mean is not None:
            self.between_rloo_sq = between_rloo_sq_mean
        if self.combat_gae_sq is None and combat_gae_sq_mean is not None:
            self.combat_gae_sq = combat_gae_sq_mean
        if self.between_gae_sq is None and between_gae_sq_mean is not None:
            self.between_gae_sq = between_gae_sq_mean

    def bootstrap_if_needed(
        self,
        group_count: int,
        *,
        policy_combat: int,
        policy_between: int,
        critic_combat: int,
        critic_between: int,
        difference_count: int,
        combat_adv_sq_mean: float | None = None,
        between_adv_sq_mean: float | None = None,
        combat_rloo_sq_mean: float | None = None,
        between_rloo_sq_mean: float | None = None,
        combat_gae_sq_mean: float | None = None,
        between_gae_sq_mean: float | None = None,
    ) -> None:
        if group_count <= 0:
            return
        if self.policy_combat_per_group is None and policy_combat > 0:
            self.policy_combat_per_group = policy_combat / group_count
        if self.policy_between_per_group is None and policy_between > 0:
            self.policy_between_per_group = policy_between / group_count
        if self.critic_combat_per_group is None and critic_combat > 0:
            self.critic_combat_per_group = critic_combat / group_count
        if self.critic_between_per_group is None and critic_between > 0:
            self.critic_between_per_group = critic_between / group_count
        if self.difference_per_group is None and difference_count > 0:
            self.difference_per_group = difference_count / group_count
        if self.combat_adv_sq is None and combat_adv_sq_mean is not None:
            self.combat_adv_sq = combat_adv_sq_mean
        if self.between_adv_sq is None and between_adv_sq_mean is not None:
            self.between_adv_sq = between_adv_sq_mean
        self.bootstrap_credit_if_needed(
            combat_rloo_sq_mean=combat_rloo_sq_mean,
            between_rloo_sq_mean=between_rloo_sq_mean,
            combat_gae_sq_mean=combat_gae_sq_mean,
            between_gae_sq_mean=between_gae_sq_mean,
        )

    def update(
        self,
        group_count: int,
        *,
        policy_combat: int,
        policy_between: int,
        critic_combat: int,
        critic_between: int,
        difference_count: int,
        combat_adv_sq_mean: float | None = None,
        between_adv_sq_mean: float | None = None,
        combat_rloo_sq_mean: float | None = None,
        between_rloo_sq_mean: float | None = None,
        combat_gae_sq_mean: float | None = None,
        between_gae_sq_mean: float | None = None,
    ) -> None:
        if group_count <= 0:
            return
        if policy_combat > 0:
            self.policy_combat_per_group = self._blend(self.policy_combat_per_group, policy_combat / group_count)
        if policy_between > 0:
            self.policy_between_per_group = self._blend(self.policy_between_per_group, policy_between / group_count)
        if critic_combat > 0:
            self.critic_combat_per_group = self._blend(self.critic_combat_per_group, critic_combat / group_count)
        if critic_between > 0:
            self.critic_between_per_group = self._blend(self.critic_between_per_group, critic_between / group_count)
        if difference_count > 0:
            self.difference_per_group = self._blend(self.difference_per_group, difference_count / group_count)
        if combat_adv_sq_mean is not None:
            self.combat_adv_sq = self._blend(self.combat_adv_sq, combat_adv_sq_mean)
        if between_adv_sq_mean is not None:
            self.between_adv_sq = self._blend(self.between_adv_sq, between_adv_sq_mean)
        if combat_rloo_sq_mean is not None:
            self.combat_rloo_sq = self._blend(self.combat_rloo_sq, combat_rloo_sq_mean)
        if between_rloo_sq_mean is not None:
            self.between_rloo_sq = self._blend(self.between_rloo_sq, between_rloo_sq_mean)
        if combat_gae_sq_mean is not None:
            self.combat_gae_sq = self._blend(self.combat_gae_sq, combat_gae_sq_mean)
        if between_gae_sq_mean is not None:
            self.between_gae_sq = self._blend(self.between_gae_sq, between_gae_sq_mean)

    def policy_scales(self, target_groups: int, options: RLOOOptions) -> PolicyScales:
        combat = (self.policy_combat_per_group or 0.0) * target_groups
        between = (self.policy_between_per_group or 0.0) * target_groups
        total = combat + between
        if options.policy_reduction == "balancedByPhase" and combat > 0.0 and between > 0.0:
            combat_policy = 0.5 / combat
            between_policy = 0.5 / between
        elif options.policy_reduction in ("perDecision", "balancedByPhase") and total > 0.0:
            combat_policy = between_policy = 1.0 / total
        else:
            combat_policy = between_policy = 0.0
        combat_entropy = options.combat_entropy_weight / combat if combat > 0.0 else 0.0
        between_entropy = options.between_combat_entropy_weight / between if between > 0.0 else 0.0
        return PolicyScales(combat_policy, between_policy, combat_entropy, between_entropy)

    def critic_scales(self, target_groups: int, options: RLOOOptions) -> tuple[float, float]:
        combat = (self.critic_combat_per_group or 0.0) * target_groups
        between = (self.critic_between_per_group or 0.0) * target_groups
        total = combat + between
        if options.critic_value_reduction == "balancedByPhase" and combat > 0.0 and between > 0.0:
            return (0.5 / combat, 0.5 / between)
        scale = 1.0 / total if total > 0.0 else 0.0
        return (scale, scale)

    def difference_scale(self, target_groups: int) -> float:
        total = (self.difference_per_group or 0.0) * target_groups
        return 1.0 / total if total > 0.0 else 0.0

    def advantage_scales(self, floor: float) -> tuple[float, float]:
        combat_scale = max(sqrt(self.combat_adv_sq), floor) if self.combat_adv_sq is not None else 1.0
        between_scale = max(sqrt(self.between_adv_sq), floor) if self.between_adv_sq is not None else 1.0
        return (combat_scale, between_scale)

    def credit_gae_factors(self, floor: float) -> tuple[float, float]:
        combat_rloo = max(sqrt(self.combat_rloo_sq), floor) if self.combat_rloo_sq is not None else 1.0
        combat_gae = max(sqrt(self.combat_gae_sq), floor) if self.combat_gae_sq is not None else 1.0
        between_rloo = max(sqrt(self.between_rloo_sq), floor) if self.between_rloo_sq is not None else 1.0
        between_gae = max(sqrt(self.between_gae_sq), floor) if self.between_gae_sq is not None else 1.0
        return (combat_rloo / combat_gae, between_rloo / between_gae)


def phase_rloo_gae_sq[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], plans: Mapping[int, CriticCreditResult],
) -> tuple[list[float], list[float], list[float], list[float]]:
    combat_rloo_sq: list[float] = []
    between_rloo_sq: list[float] = []
    combat_gae_sq: list[float] = []
    between_gae_sq: list[float] = []
    for episode in episodes:
        if not episode.policy_signal or episode.critic is None:
            continue
        plan = plans.get(episode.index)
        if plan is None:
            continue
        rloo_sq = episode.advantage * episode.advantage
        for pos, chosen in enumerate(episode.choices):
            if not chosen:
                continue
            gae_sq = plan.gae[pos] * plan.gae[pos]
            if episode.critic.credit[pos].in_combat:
                combat_rloo_sq.append(rloo_sq)
                combat_gae_sq.append(gae_sq)
            else:
                between_rloo_sq.append(rloo_sq)
                between_gae_sq.append(gae_sq)
    return combat_rloo_sq, between_rloo_sq, combat_gae_sq, between_gae_sq


def compute_credit_gae_factors[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], plans: Mapping[int, CriticCreditResult], floor: float,
) -> tuple[float, float]:
    combat_rloo, between_rloo, combat_gae, between_gae = phase_rloo_gae_sq(episodes, plans)
    c_rloo = max(sqrt(fsum(combat_rloo) / len(combat_rloo)), floor) if combat_rloo else 1.0
    c_gae = max(sqrt(fsum(combat_gae) / len(combat_gae)), floor) if combat_gae else 1.0
    b_rloo = max(sqrt(fsum(between_rloo) / len(between_rloo)), floor) if between_rloo else 1.0
    b_gae = max(sqrt(fsum(between_gae) / len(between_gae)), floor) if between_gae else 1.0
    return (c_rloo / c_gae, b_rloo / b_gae)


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
    *, debug_validation: bool, group_lags: Sequence[int] | None = None,
) -> tuple[list[PreparedEpisode[Step]], int, int]:
    episodes: list[PreparedEpisode[Step]] = []
    tied_groups = 0
    policy_decisions = 0
    group_count = len(groups)
    use_difference = options.difference_enabled
    use_critic_credit = any(options.critic_credit_weights)
    require_behavior = debug_validation or options.uses_importance_ratio
    if group_lags is None:
        group_lags = (0,) * group_count
    if len(group_lags) != group_count or any(type(lag) is not int or lag < 0 for lag in group_lags):
        raise RLOOError("Expected one nonnegative policy lag per group")
    if any(group_lags) and not options.uses_importance_ratio:
        raise RLOOError("Stale behavior rollouts require ppoClipEpsilon")
    for group, lag in zip(groups, group_lags, strict=True):
        advantages = group_advantages([run.reward for run in group])
        tied_group = not any(advantages)
        tied_groups += tied_group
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
                mc_targets = tuple(run.reward - step.score_before for step in run.critic_credit)
                critic = CriticEpisodeData(inputs, run.critic_credit, run.reward, mc_targets)
            policy_signal = choice_count != 0 and (
                advantage != 0 or (critic is not None and use_critic_credit) or options.entropy_enabled
            )
            if require_behavior and not valid_behavior_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("RLOO rollout requires settled steps and their behavior log probabilities")
            if not (policy_signal or debug_validation):
                choices = (False,) * len(choices)
            episodes.append(PreparedEpisode(
                len(episodes), run.steps, choices,
                tuple(use_difference and has_difference_targets(step) for step in run.steps),
                run.behavior_log_probabilities, advantage, scale, policy_signal, critic, lag, tied_group,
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
    *, fixed_scales: tuple[float, float] | None = None,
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

    if fixed_scales is not None:
        combat_scale, between_scale = fixed_scales
    else:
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


def compute_policy_scales[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], options: RLOOOptions,
) -> PolicyScales:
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

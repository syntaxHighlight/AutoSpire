"""Options, metrics and whole-batch preparation for Route B updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Sized
from dataclasses import dataclass, field
from math import fsum, isfinite, sqrt
from typing import NamedTuple, Protocol

import torch

from autospire.config import (
    DEFAULT_CRITIC_MAX_GRAD_NORM,
    DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
    DEFAULT_MAX_GRAD_NORM,
    integer,
    real,
)
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject, json_object
from autospire.training.adaptive_entropy import AdaptiveEntropyConfig
from autospire.training.critic_credit import (
    CriticCreditStep,
    ValueWeights,
    adaptive_value_weights,
)

_FLOAT32_MAX = torch.finfo(torch.float32).max
_EXPLAINED_VARIANCE_MIN_TARGET_VARIANCE = 1e-24
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...], bool]


class TrainingBatchLosses[Array](NamedTuple):
    """Request-ordered policy columns, successor errors and optional Critic logits."""

    log_probs: Array
    differences: Array
    entropies: Array
    critic_logits: Array | None = None
    choice_counts: Array | None = None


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
    critic_value_weight: float = 1.0
    critic_lambda: float = 0.92
    critic_relative_loss_weight: float = 0.5
    combat_lambda: float = 0.95
    beta_target_ev: float = 0.65
    floor_anneal_threshold: float = 0.45
    combat_policy_weight: float = 0.65
    between_combat_policy_weight: float = 0.35
    max_grad_norm: float | None = DEFAULT_MAX_GRAD_NORM
    critic_max_grad_norm: float = DEFAULT_CRITIC_MAX_GRAD_NORM
    critic_trunk_grad_scale: float = DEFAULT_CRITIC_TRUNK_GRAD_SCALE
    scene_encoder_ema_decay: float = 0.98
    difference_grad_cap: float | None = 0.2
    difference_min_cold_start_rounds: int | None = None
    difference_anneal_rounds: int = 256
    difference_conflict_threshold: float = 0.45
    progress_betas: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    advantage_norm_floor: float | None = None
    combat_entropy_weight: float = 0.0
    between_combat_entropy_weight: float = 0.0
    adaptive_entropy: AdaptiveEntropyConfig | None = None
    ppo_clip_eps: float = 0.2
    ppo_epochs: int = 1
    target_kl: float | None = None
    efficiency_penalty: float = 0.03

    def __post_init__(self) -> None:
        if not 0 <= self.scene_encoder_ema_decay < 1:
            raise RLOOError("Scene encoder EMA decay must be in [0, 1)")
        if any(not isfinite(value) or not 0 <= value <= _FLOAT32_MAX for value in (
            self.difference_weight, self.behavior_log_probability_tolerance, self.critic_value_weight,
            self.critic_relative_loss_weight, self.combat_entropy_weight, self.between_combat_entropy_weight,
            self.combat_policy_weight, self.between_combat_policy_weight,
        )):
            raise RLOOError("Invalid RLOO loss, entropy, or behavior tolerance")
        if self.critic_value_weight <= 0:
            raise RLOOError("criticValueWeight must be positive")
        if self.combat_policy_weight + self.between_combat_policy_weight <= 0:
            raise RLOOError("combatPolicyWeight + betweenCombatPolicyWeight must be positive")
        if not 0 <= self.critic_lambda <= 1:
            raise RLOOError("criticLambda must be in [0, 1]")
        if not isfinite(self.beta_target_ev) or not 0.0 <= self.beta_target_ev <= 1.0:
            raise RLOOError("betaTargetEv must be in [0, 1]")
        if not isfinite(self.floor_anneal_threshold) or not 0.0 <= self.floor_anneal_threshold <= 1.0:
            raise RLOOError("floorAnnealThreshold must be in [0, 1]")
        if self.difference_grad_cap is not None and (
            not isfinite(self.difference_grad_cap) or not 0 <= self.difference_grad_cap <= _FLOAT32_MAX
        ):
            raise RLOOError("differenceGradCap must be finite and nonnegative")
        if self.difference_min_cold_start_rounds is not None and (
            type(self.difference_min_cold_start_rounds) is not int or self.difference_min_cold_start_rounds < 0
        ):
            raise RLOOError("differenceMinColdStartRounds must be a nonnegative integer")
        if type(self.difference_anneal_rounds) is not int or self.difference_anneal_rounds < 1:
            raise RLOOError("differenceAnnealRounds must be an integer >= 1")
        if not isfinite(self.difference_conflict_threshold) or not 0.0 <= self.difference_conflict_threshold <= 1.0:
            raise RLOOError("differenceConflictThreshold must be in [0, 1]")
        if len(self.progress_betas) != 4 or any(
            not isfinite(b) or not 0.0 <= b <= 1.0 for b in self.progress_betas
        ):
            raise RLOOError("progress_betas must be a 4-tuple of numbers in [0, 1]")
        if not 0 <= self.combat_lambda <= 1:
            raise RLOOError("combatLambda must be in [0, 1]")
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
        if not isfinite(self.ppo_clip_eps) or self.ppo_clip_eps <= 0:
            raise RLOOError("ppoClipEps must be positive and finite")
        if type(self.ppo_epochs) is not int or self.ppo_epochs < 1:
            raise RLOOError("ppoEpochs must be an integer >= 1")
        if self.target_kl is not None and (not isfinite(self.target_kl) or self.target_kl <= 0):
            raise RLOOError("targetKl must be positive and finite")
        if not isfinite(self.efficiency_penalty) or not 0.0 <= self.efficiency_penalty <= 0.2:
            raise RLOOError("efficiencyPenalty must be in [0, 0.2]")

    @property
    def difference_enabled(self) -> bool:
        return self.difference_weight > 0 and (self.difference_grad_cap is None or self.difference_grad_cap > 0)

    @property
    def entropy_enabled(self) -> bool:
        return self.combat_entropy_weight > 0 or self.between_combat_entropy_weight > 0

    @classmethod
    def from_config(cls, fields: JSONObject) -> RLOOOptions:
        raw_ae = fields.get("adaptiveEntropy")
        adaptive_entropy = (
            AdaptiveEntropyConfig.from_json(json_object(raw_ae, "adaptiveEntropy"))
            if raw_ae is not None
            else None
        )
        min_cold_start = (
            integer(fields, "differenceMinColdStartRounds", minimum=0)
            if fields.get("differenceMinColdStartRounds") is not None
            else None
        )
        return cls(
            difference_weight=real(fields, "differenceWeight", 0.0),
            behavior_log_probability_tolerance=real(fields, "behaviorLogProbabilityTolerance"),
            critic_value_weight=real(fields, "criticValueWeight", 1.0),
            critic_lambda=real(fields, "criticLambda", 0.92),
            critic_relative_loss_weight=real(fields, "criticRelativeLossWeight", 0.5),
            combat_lambda=real(fields, "combatLambda", 0.95),
            beta_target_ev=real(fields, "betaTargetEv", 0.65),
            floor_anneal_threshold=real(fields, "floorAnnealThreshold", 0.45),
            combat_policy_weight=real(fields, "combatPolicyWeight", 0.65),
            between_combat_policy_weight=real(fields, "betweenCombatPolicyWeight", 0.35),
            max_grad_norm=real(fields, "maxGradNorm", DEFAULT_MAX_GRAD_NORM),
            critic_max_grad_norm=real(fields, "criticMaxGradNorm", DEFAULT_CRITIC_MAX_GRAD_NORM),
            critic_trunk_grad_scale=real(fields, "criticTrunkGradScale", DEFAULT_CRITIC_TRUNK_GRAD_SCALE),
            scene_encoder_ema_decay=real(fields, "sceneEncoderEmaDecay", 0.98),
            difference_grad_cap=real(fields, "differenceGradCap", 0.2),
            difference_min_cold_start_rounds=min_cold_start,
            difference_anneal_rounds=integer(fields, "differenceAnnealRounds", 256, minimum=1),
            difference_conflict_threshold=real(fields, "differenceConflictThreshold", 0.45),
            advantage_norm_floor=(real(fields, "advantageNormFloor")
                                  if fields.get("advantageNormFloor") is not None else None),
            combat_entropy_weight=real(fields, "combatEntropyWeight", 0.0),
            between_combat_entropy_weight=real(fields, "betweenCombatEntropyWeight", 0.0),
            adaptive_entropy=adaptive_entropy,
            ppo_clip_eps=real(fields, "ppoClipEps", 0.2),
            ppo_epochs=integer(fields, "ppoEpochs", 1, minimum=1),
            target_kl=real(fields, "targetKl") if fields.get("targetKl") is not None else None,
            efficiency_penalty=real(fields, "efficiencyPenalty", 0.03),
        )


@dataclass(frozen=True, slots=True)
class Rollout[Step: RLOOStep]:
    """One complete run with its observed terminal return."""

    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    critic_inputs: Sequence[CriticInputs | None] | None = None
    critic_credit: Sequence[CriticCreditStep] | None = None
    boss_cleared: tuple[bool, bool, bool] | None = None
    final_floor_fractions: tuple[float, float, float] | None = None
    value_weights: ValueWeights | None = None
    victory: bool = False
    character: str | None = None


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
    critic_q1_loss: float | None = None
    critic_q2_loss: float | None = None
    critic_q3_loss: float | None = None
    critic_rel_loss: float | None = None
    critic_q1_ev: float | None = None
    critic_q2_ev: float | None = None
    critic_q3_ev: float | None = None
    critic_q1_mc_ev: float | None = None
    critic_q2_mc_ev: float | None = None
    critic_q3_mc_ev: float | None = None
    actor_gradient_norm: float | None = None
    actor_gradient_clip_scale: float | None = None
    critic_gradient_norm: float | None = None
    critic_gradient_clip_scale: float | None = None
    critic_device_batch_count: int = 0
    difference_grad_cos: float | None = None
    difference_grad_conflict_fraction: float | None = None
    difference_grad_raw_ratio: float | None = None
    difference_grad_effective_ratio: float | None = None
    effective_difference_weight: float | None = None
    effective_critic_lambda: float | None = None
    between_causal_beta: float | None = None
    combat_entropy: float | None = None
    between_combat_entropy: float | None = None
    combat_normalized_entropy: float | None = None
    between_combat_normalized_entropy: float | None = None
    combat_entropy_alpha: float | None = None
    between_combat_entropy_alpha: float | None = None
    combat_mean_prob: float | None = None
    between_combat_mean_prob: float | None = None
    approx_kl: float | None = None
    clip_fraction: float | None = None
    optimizer_steps_performed: int = 0
    credit_diagnostics: JSONObject = field(default_factory=dict)

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "loss": self.loss,
            "policy_loss": self.policy_loss,
            "difference_loss": self.difference_loss,
            "max_behavior_log_probability_error": self.max_behavior_log_probability_error,
            "group_count": self.group_count,
            "tied_groups": self.tied_group_count,
            "policy_decision_count": self.policy_decision_count,
            "policy_objective_decision_count": self.policy_objective_decision_count,
            "policy_active_decision_fraction": (
                self.policy_objective_decision_count / self.policy_decision_count
                if self.policy_decision_count else None
            ),
            "difference_decision_count": self.difference_decision_count,
            "difference_only_decision_count": self.difference_only_decision_count,
            "did_update": self.did_update,
            "device_batch_count": self.device_batch_count,
            "multi_episode_batch_count": self.multi_episode_batch_count,
            "max_episode_batch_width": self.max_episode_batch_width,
            "history_adjoint_cohort_count": self.history_adjoint_cohort_count,
            "estimated_peak_active_bytes": self.estimated_peak_active_bytes,
            "mean_abs_advantage": self.mean_abs_advantage,
            "nonzero_advantage_fraction": self.nonzero_advantage_fraction,
            "critic_value_loss": self.critic_value_loss,
            "critic_explained_variance": self.critic_explained_variance,
            "critic_decisions": self.critic_decisions,
            "critic_device_batch_count": self.critic_device_batch_count,
            "critic_combat_value_loss": self.critic_combat_value_loss,
            "critic_combat_explained_variance": self.critic_combat_explained_variance,
            "critic_combat_decisions": self.critic_combat_decisions,
            "critic_between_combat_value_loss": self.critic_between_combat_value_loss,
            "critic_between_combat_explained_variance": self.critic_between_combat_explained_variance,
            "critic_between_combat_decisions": self.critic_between_combat_decisions,
            "critic_q1_loss": self.critic_q1_loss,
            "critic_q2_loss": self.critic_q2_loss,
            "critic_q3_loss": self.critic_q3_loss,
            "critic_rel_loss": self.critic_rel_loss,
            "critic_q1_ev": self.critic_q1_ev,
            "critic_q2_ev": self.critic_q2_ev,
            "critic_q3_ev": self.critic_q3_ev,
            "critic_q1_mc_ev": self.critic_q1_mc_ev,
            "critic_q2_mc_ev": self.critic_q2_mc_ev,
            "critic_q3_mc_ev": self.critic_q3_mc_ev,
            "actor_gradient_norm": self.actor_gradient_norm,
            "actor_gradient_clip_scale": self.actor_gradient_clip_scale,
            "critic_gradient_norm": self.critic_gradient_norm,
            "critic_gradient_clip_scale": self.critic_gradient_clip_scale,
            "difference_grad_cos": self.difference_grad_cos,
            "difference_grad_conflict_fraction": self.difference_grad_conflict_fraction,
            "difference_grad_raw_ratio": self.difference_grad_raw_ratio,
            "difference_grad_effective_ratio": self.difference_grad_effective_ratio,
            "effective_difference_weight": self.effective_difference_weight,
            "effective_critic_lambda": self.effective_critic_lambda,
            "between_causal_beta": self.between_causal_beta,
            "combat_entropy": self.combat_entropy,
            "between_combat_entropy": self.between_combat_entropy,
            "combat_normalized_entropy": self.combat_normalized_entropy,
            "between_combat_normalized_entropy": self.between_combat_normalized_entropy,
            "combat_entropy_alpha": self.combat_entropy_alpha,
            "between_combat_entropy_alpha": self.between_combat_entropy_alpha,
            "combat_mean_prob": self.combat_mean_prob,
            "between_combat_mean_prob": self.between_combat_mean_prob,
            "credit_diagnostics": self.credit_diagnostics,
        }
        for key, value in (
            ("approx_kl", self.approx_kl),
            ("clip_fraction", self.clip_fraction),
        ):
            if value is not None:
                result[key] = value
        if self.optimizer_steps_performed > 0:
            result["ppo_epochs_completed"] = self.optimizer_steps_performed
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
    boss_cleared: tuple[bool, bool, bool]
    final_floor_fractions: tuple[float, float, float]
    value_weights: ValueWeights
    terminal_y: float
    mean_other_y: float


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
    character: str | None = None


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
            fast_choices = getattr(run.steps, "has_choice_tuple", None)
            choices = fast_choices if fast_choices is not None else tuple(step.has_choice for step in run.steps)
            choice_count = sum(choices)
            policy_decisions += choice_count
            critic = None
            if options.critic_value_weight and run.steps:
                if run.critic_inputs is None or run.critic_credit is None:
                    raise RLOOError("Critic updates require private input and credit data for each rollout")
                inputs = tuple(value for value in run.critic_inputs if value is not None)
                if len(inputs) != len(run.steps) or len(run.critic_inputs) != len(inputs) or len(run.critic_credit) != len(inputs):
                    raise RLOOError("Critic rollout data must match every settled step")
                boss_cleared = (
                    run.boss_cleared if run.boss_cleared is not None
                    else (False, False, bool(run.victory))
                )
                final_floors = (
                    run.final_floor_fractions if run.final_floor_fractions is not None
                    else (0.0, 0.0, 1.0 if run.victory else 0.0)
                )
                weights = (
                    run.value_weights if run.value_weights is not None
                    else adaptive_value_weights(
                        0.0, 0.0, 0.0, floor_anneal_threshold=options.floor_anneal_threshold,
                    )
                )
                terminal_y = float(run.reward)
                mean_other_y = terminal_y - advantage
                critic = CriticEpisodeData(
                    inputs=inputs,
                    credit=run.critic_credit,
                    boss_cleared=boss_cleared,
                    final_floor_fractions=final_floors,
                    value_weights=weights,
                    terminal_y=terminal_y,
                    mean_other_y=mean_other_y,
                )
            # The frozen Critic can assign combat credit even in a tied group.
            # Without Critic phase data, all choices use the combat scales.
            policy_signal = choice_count != 0 and (
                critic is not None or advantage != 0 or options.combat_entropy_weight > 0
            )
            if debug_validation and not valid_behavior_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("Behavior audit requires settled steps and their behavior log probabilities")
            actor_choices = choices if policy_signal or debug_validation else (False,) * len(choices)
            if use_difference:
                fast_visible = getattr(run.steps, "has_visible_targets_tuple", None)
                covered = (
                    fast_visible if fast_visible is not None
                    else tuple(has_difference_targets(step) for step in run.steps)
                )
            else:
                covered = (False,) * len(choices)
            episodes.append(PreparedEpisode(
                len(episodes), run.steps, actor_choices,
                covered,
                run.behavior_log_probabilities, advantage, scale, policy_signal, critic,
                normalization_choices=choices, character=run.character,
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
    combat_sq_by_char: dict[str, list[float]] = {}
    between_sq_by_char: dict[str, list[float]] = {}
    for episode in episodes:
        char = episode.character or "*"
        advs = base.get(episode.index)
        for pos, chosen in enumerate(episode.normalization_choices):
            if not chosen:
                continue
            val_sq = advs[pos] * advs[pos] if advs is not None else 0.0
            if episode.critic is None or episode.critic.credit[pos].in_combat:
                combat_sq_by_char.setdefault(char, []).append(val_sq)
            else:
                between_sq_by_char.setdefault(char, []).append(val_sq)
    combat_scales = {
        char: max(sqrt(fsum(vals) / len(vals)), floor)
        for char, vals in combat_sq_by_char.items() if vals
    }
    between_scales = {
        char: max(sqrt(fsum(vals) / len(vals)), floor)
        for char, vals in between_sq_by_char.items() if vals
    }

    scaled: dict[int, tuple[float, ...]] = {}
    for episode in episodes:
        if episode.index not in base:
            continue
        char = episode.character or "*"
        c_scale = combat_scales.get(char, 1.0)
        b_scale = between_scales.get(char, 1.0)
        advs = base[episode.index]
        if episode.critic is None:
            scaled[episode.index] = tuple(val / c_scale for val in advs)
        else:
            scaled[episode.index] = tuple(
                val / (c_scale if step.in_combat else b_scale)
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
    if combat_choices and between_choices:
        total_weight = options.combat_policy_weight + options.between_combat_policy_weight
        combat_policy = (options.combat_policy_weight / total_weight) / combat_choices
        between_policy = (options.between_combat_policy_weight / total_weight) / between_choices
    elif total_choices:
        combat_policy = between_policy = 1.0 / total_choices
    else:
        combat_policy = between_policy = 0.0
    combat_entropy = options.combat_entropy_weight / combat_choices if combat_choices else 0.0
    between_entropy = options.between_combat_entropy_weight / between_choices if between_choices else 0.0
    return PolicyScales(combat_policy, between_policy, combat_entropy, between_entropy)


def explained_variance_from_moments(target_centered_sq: float, residual_centered_sq: float, count: int) -> float | None:
    if not count or target_centered_sq <= count * _EXPLAINED_VARIANCE_MIN_TARGET_VARIANCE:
        return None
    return 1 - residual_centered_sq / target_centered_sq


def critic_explained_variance(
    target_sets: tuple[list[float], ...], count: int, squared_error: float, residual_sum: float,
) -> float | None:
    if not count:
        return None
    target_mean = fsum(map(fsum, target_sets)) / count
    target_centered_sq = fsum((value - target_mean) ** 2 for targets in target_sets for value in targets)
    residual_centered_sq = max(0.0, squared_error - (residual_sum * residual_sum) / count)
    return explained_variance_from_moments(target_centered_sq, residual_centered_sq, count)


def checked_objective(
    options: RLOOOptions, policy_loss: float, difference_loss: float, value_loss: float,
) -> float:
    objective_value = (
        policy_loss
        + options.difference_weight * difference_loss
        + options.critic_value_weight * value_loss
    )
    if any(not isfinite(value) or abs(value) > _FLOAT32_MAX
           for value in (objective_value, policy_loss, difference_loss, value_loss)):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return objective_value

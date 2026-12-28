"""Options, metrics and whole-batch preparation for Route B updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import fsum, isfinite, sqrt
from typing import NamedTuple, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.config import (
    DEFAULT_ADVANTAGE_NORM_FLOOR,
    DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE,
    DEFAULT_EFFICIENCY_PENALTY,
    DEFAULT_PPO_CLIP_EPS,
    RLOOError,
    RLOOOptions,
)
from autospire.json_types import JSONObject
from autospire.representation.critic_inputs import CriticInputs
from autospire.training.critic_credit import (
    CreditStepArrays,
    CriticCreditStep,
    ValueWeights,
    extract_credit_step_arrays,
    milestone_value_weights,
)

__all__ = [
    "DEFAULT_ADVANTAGE_NORM_FLOOR",
    "DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE",
    "DEFAULT_EFFICIENCY_PENALTY",
    "DEFAULT_PPO_CLIP_EPS",
    "CriticEpisodeData",
    "PolicyScales",
    "PreparedEpisode",
    "RLOOBehaviorAuditError",
    "RLOOError",
    "RLOOMetrics",
    "RLOOOptions",
    "RLOOStep",
    "Rollout",
    "TrainingBatchLosses",
    "TrainingLossRequest",
    "build_policy_advantage_arrays",
    "build_policy_advantages",
    "checked_objective",
    "compute_policy_scales",
    "explained_variance_from_moments",
    "group_advantages",
    "prepare_episodes",
    "valid_behavior_logs",
]

_FLOAT32_MAX = torch.finfo(torch.float32).max
_EXPLAINED_VARIANCE_MIN_TARGET_VARIANCE = 1e-24
_DEFAULT_VALUE_WEIGHTS = milestone_value_weights(pure_victory=False, dual_boss=False)
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...]]


class TrainingBatchLosses[Array](NamedTuple):
    """Request-ordered policy columns and optional Critic logits."""

    log_probs: Array
    entropies: Array
    critic_logits: Array | None = None
    choice_counts: Array | None = None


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


@dataclass(frozen=True, slots=True)
class Rollout[Step: RLOOStep]:
    """One qualified complete run with its observed terminal return and critic facts."""

    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    critic_inputs: Sequence[CriticInputs | None] | None = None
    critic_credit: Sequence[CriticCreditStep] | None = None
    boss_cleared: tuple[bool, bool, bool] | tuple[bool, bool, bool, bool] = (False, False, False)
    value_weights: ValueWeights = _DEFAULT_VALUE_WEIGHTS
    character: str | None = None
    ascension: int | None = None
    critic_lambda: float | None = None
    combat_lambda: float | None = None


@dataclass(frozen=True, slots=True)
class RLOOMetrics:
    loss: float
    policy_loss: float
    max_behavior_log_probability_error: float | None
    group_count: int
    tied_group_count: int
    policy_decision_count: int
    policy_objective_decision_count: int
    did_update: bool
    device_batch_count: int = 0
    multi_episode_batch_count: int = 0
    max_episode_batch_width: int = 0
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
    critic_q4_loss: float | None = None
    critic_q1_ev: float | None = None
    critic_q2_ev: float | None = None
    critic_q3_ev: float | None = None
    critic_q4_ev: float | None = None
    critic_q1_mc_ev: float | None = None
    critic_q2_mc_ev: float | None = None
    critic_q3_mc_ev: float | None = None
    critic_q4_mc_ev: float | None = None
    actor_gradient_norm: float | None = None
    actor_gradient_clip_scale: float | None = None
    critic_gradient_norm: float | None = None
    critic_gradient_clip_scale: float | None = None
    critic_device_batch_count: int = 0
    effective_critic_lambda: float | None = None
    effective_combat_lambda: float | None = None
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
            "max_behavior_log_probability_error": self.max_behavior_log_probability_error,
            "group_count": self.group_count,
            "tied_groups": self.tied_group_count,
            "policy_decision_count": self.policy_decision_count,
            "policy_objective_decision_count": self.policy_objective_decision_count,
            "policy_active_decision_fraction": (
                self.policy_objective_decision_count / self.policy_decision_count
                if self.policy_decision_count else None
            ),
            "did_update": self.did_update,
            "device_batch_count": self.device_batch_count,
            "multi_episode_batch_count": self.multi_episode_batch_count,
            "max_episode_batch_width": self.max_episode_batch_width,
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
            "critic_q4_loss": self.critic_q4_loss,
            "critic_q1_ev": self.critic_q1_ev,
            "critic_q2_ev": self.critic_q2_ev,
            "critic_q3_ev": self.critic_q3_ev,
            "critic_q4_ev": self.critic_q4_ev,
            "critic_q1_mc_ev": self.critic_q1_mc_ev,
            "critic_q2_mc_ev": self.critic_q2_mc_ev,
            "critic_q3_mc_ev": self.critic_q3_mc_ev,
            "critic_q4_mc_ev": self.critic_q4_mc_ev,
            "actor_gradient_norm": self.actor_gradient_norm,
            "actor_gradient_clip_scale": self.actor_gradient_clip_scale,
            "critic_gradient_norm": self.critic_gradient_norm,
            "critic_gradient_clip_scale": self.critic_gradient_clip_scale,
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
            ("effective_combat_lambda", self.effective_combat_lambda),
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
    boss_cleared: tuple[bool, bool, bool] | tuple[bool, bool, bool, bool]
    value_weights: ValueWeights
    terminal_y: float
    mean_other_y: float
    dual_boss: bool = False
    ascension: int | None = None
    critic_lambda: float | None = None
    combat_lambda: float | None = None
    step_arrays: CreditStepArrays | None = field(default=None, repr=False, compare=False)

    def credit_arrays(self) -> CreditStepArrays:
        if self.step_arrays is not None:
            return self.step_arrays
        return extract_credit_step_arrays(self.credit)


@dataclass(frozen=True, slots=True)
class PreparedEpisode[Step: RLOOStep]:
    """Qualified rollout contributing policy and critic targets."""

    index: int
    steps: Sequence[Step]
    choices: tuple[bool, ...]
    behavior_logs: Sequence[float]
    advantage: float
    policy_signal: bool
    critic: CriticEpisodeData | None = None
    # Only qualified decisions enter the batch statistics, even when zero credit
    # lets the Actor skip a forward.
    normalization_choices: tuple[bool, ...] = ()
    character: str | None = None
    ascension: int | None = None
    normalization_choices_mask: NDArray[np.bool_] | None = field(default=None, repr=False, compare=False)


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


def prepare_episodes[Step: RLOOStep](
    groups: Sequence[Sequence[Rollout[Step]]], options: RLOOOptions,
    *, debug_validation: bool,
) -> tuple[list[PreparedEpisode[Step]], int, int]:
    episodes: list[PreparedEpisode[Step]] = []
    tied_groups = 0
    policy_decisions = 0
    for group in groups:
        advantages = group_advantages([run.reward for run in group])
        tied_groups += not any(advantages)
        for run, advantage in zip(group, advantages, strict=True):
            choices = tuple(step.has_choice for step in run.steps)
            choice_count = sum(choices)
            policy_decisions += choice_count
            critic = None
            if run.steps:
                if run.critic_inputs is None or run.critic_credit is None:
                    raise RLOOError("Critic updates require private input and credit data for each rollout")
                inputs = tuple(value for value in run.critic_inputs if value is not None)
                if len(inputs) != len(run.steps) or len(run.critic_inputs) != len(inputs) or len(run.critic_credit) != len(inputs):
                    raise RLOOError("Critic rollout data must match every settled step")
                if len(run.boss_cleared) not in (3, 4):
                    raise RLOOError(f"Rollout boss_cleared must have length 3 or 4, got {len(run.boss_cleared)}")
                if run.critic_lambda is not None and (not isfinite(run.critic_lambda) or not 0.0 <= run.critic_lambda <= 1.0):
                    raise RLOOError("Rollout critic_lambda must be finite and in [0, 1]")
                if run.combat_lambda is not None and (not isfinite(run.combat_lambda) or not 0.0 <= run.combat_lambda <= 1.0):
                    raise RLOOError("Rollout combat_lambda must be finite and in [0, 1]")
                terminal_y = float(run.reward)
                mean_other_y = terminal_y - advantage
                dual_boss = (
                    run.ascension >= 10
                    if run.ascension is not None
                    else len(run.value_weights.boss) == 4
                )
                critic = CriticEpisodeData(
                    inputs=inputs,
                    credit=run.critic_credit,
                    boss_cleared=run.boss_cleared,
                    value_weights=run.value_weights,
                    terminal_y=terminal_y,
                    mean_other_y=mean_other_y,
                    dual_boss=dual_boss,
                    ascension=run.ascension,
                    critic_lambda=run.critic_lambda,
                    combat_lambda=run.combat_lambda,
                    step_arrays=extract_credit_step_arrays(run.critic_credit),
                )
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
                run.behavior_log_probabilities, advantage, policy_signal, critic,
                normalization_choices=choices, character=run.character, ascension=run.ascension,
                normalization_choices_mask=np.fromiter(choices, dtype=np.bool_, count=len(choices)),
            ))
    return episodes, tied_groups, policy_decisions


type AdvantageSequence = Sequence[float] | NDArray[np.floating]


def _normalization_mask[Step: RLOOStep](episode: PreparedEpisode[Step]) -> NDArray[np.bool_]:
    if episode.normalization_choices_mask is not None:
        return episode.normalization_choices_mask
    choices = episode.normalization_choices
    return np.fromiter(choices, dtype=np.bool_, count=len(choices))


def _build_policy_advantage_arrays_f64[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
    options: RLOOOptions,
) -> dict[int, NDArray[np.float64]]:
    base: dict[int, NDArray[np.float64]] = {}
    for episode in episodes:
        if not episode.policy_signal:
            continue
        if episode.critic is not None:
            advantages = raw_advantages.get(episode.index)
            if advantages is None or len(advantages) != len(episode.steps):
                raise RLOOError("Expected one policy advantage per settled step")
            base[episode.index] = np.asarray(advantages, dtype=np.float64)
        else:
            base[episode.index] = np.full(len(episode.steps), episode.advantage, dtype=np.float64)
    if options.advantage_norm_floor is None or not base:
        return base

    floor = options.advantage_norm_floor
    combat_sq_by_char: dict[str, list[float]] = {}
    combat_count_by_char: dict[str, int] = {}
    between_sq_by_char: dict[str, list[float]] = {}
    between_count_by_char: dict[str, int] = {}
    episode_combat_masks: dict[int, NDArray[np.bool_]] = {}

    for episode in episodes:
        norm_mask = _normalization_mask(episode)
        if not norm_mask.size or not bool(norm_mask.any()):
            continue
        char = episode.character or "*"
        adv_arr = base.get(episode.index)
        if episode.critic is None:
            c_count = int(np.count_nonzero(norm_mask))
            combat_count_by_char[char] = combat_count_by_char.get(char, 0) + c_count
            if adv_arr is not None:
                c_vals = adv_arr[norm_mask]
                combat_sq_by_char.setdefault(char, []).append(float(np.dot(c_vals, c_vals)))
            continue

        in_combat = episode.critic.credit_arrays().in_combat
        episode_combat_masks[episode.index] = in_combat
        c_mask = norm_mask & in_combat
        b_mask = norm_mask & (~in_combat)
        c_count = int(np.count_nonzero(c_mask))
        b_count = int(np.count_nonzero(b_mask))
        if c_count:
            combat_count_by_char[char] = combat_count_by_char.get(char, 0) + c_count
            if adv_arr is not None:
                c_vals = adv_arr[c_mask]
                combat_sq_by_char.setdefault(char, []).append(float(np.dot(c_vals, c_vals)))
        if b_count:
            between_count_by_char[char] = between_count_by_char.get(char, 0) + b_count
            if adv_arr is not None:
                b_vals = adv_arr[b_mask]
                between_sq_by_char.setdefault(char, []).append(float(np.dot(b_vals, b_vals)))

    combat_scales = {
        char: max(sqrt(fsum(combat_sq_by_char.get(char, ())) / count), floor)
        for char, count in combat_count_by_char.items()
        if count
    }
    between_scales = {
        char: max(sqrt(fsum(between_sq_by_char.get(char, ())) / count), floor)
        for char, count in between_count_by_char.items()
        if count
    }

    scaled: dict[int, NDArray[np.float64]] = {}
    for episode in episodes:
        adv_arr = base.get(episode.index)
        if adv_arr is None:
            continue
        char = episode.character or "*"
        c_scale = combat_scales.get(char, 1.0)
        b_scale = between_scales.get(char, 1.0)
        if episode.critic is None or c_scale == b_scale:
            scaled[episode.index] = adv_arr / c_scale
        else:
            in_combat = episode_combat_masks.get(episode.index)
            if in_combat is None:
                in_combat = episode.critic.credit_arrays().in_combat
            scaled[episode.index] = adv_arr / np.where(in_combat, c_scale, b_scale)
    return scaled


def build_policy_advantage_arrays[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
    options: RLOOOptions,
) -> dict[int, NDArray[np.float32]]:
    """Vectorized per-phase RMS advantage normalization returning zero-boxed FP32 NumPy arrays."""
    scaled_f64 = _build_policy_advantage_arrays_f64(episodes, raw_advantages, options)
    return {
        index: arr.astype(np.float32, copy=False)
        for index, arr in scaled_f64.items()
    }


def build_policy_advantages[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
    options: RLOOOptions,
) -> dict[int, tuple[float, ...]]:
    if options.advantage_norm_floor is None:
        base: dict[int, tuple[float, ...]] = {}
        for episode in episodes:
            if not episode.policy_signal:
                continue
            if episode.critic is not None:
                advantages = raw_advantages.get(episode.index)
                if advantages is None or len(advantages) != len(episode.steps):
                    raise RLOOError("Expected one policy advantage per settled step")
                if isinstance(advantages, tuple):
                    base[episode.index] = advantages
                elif isinstance(advantages, np.ndarray):
                    base[episode.index] = tuple(float(v) for v in advantages.tolist())
                else:
                    base[episode.index] = tuple(float(v) for v in advantages)
            else:
                base[episode.index] = (episode.advantage,) * len(episode.steps)
        return base
    scaled_f64 = _build_policy_advantage_arrays_f64(episodes, raw_advantages, options)
    return {index: tuple(arr.tolist()) for index, arr in scaled_f64.items()}


def compute_policy_scales[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], options: RLOOOptions,
) -> PolicyScales:
    combat_choices = between_choices = 0
    for episode in episodes:
        norm_mask = _normalization_mask(episode)
        if not norm_mask.size:
            continue
        ep_choices = int(np.count_nonzero(norm_mask))
        if not ep_choices:
            continue
        if episode.critic is None:
            combat_choices += ep_choices
        else:
            in_combat = episode.critic.credit_arrays().in_combat
            ep_combat = int(np.count_nonzero(norm_mask & in_combat))
            combat_choices += ep_combat
            between_choices += ep_choices - ep_combat
    total_choices = combat_choices + between_choices
    if combat_choices and between_choices:
        combat_policy = options.combat_policy_share / combat_choices
        between_policy = (1.0 - options.combat_policy_share) / between_choices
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


def checked_objective(policy_loss: float, value_loss: float) -> float:
    objective_value = policy_loss + value_loss
    if any(not isfinite(value) or abs(value) > _FLOAT32_MAX
           for value in (objective_value, policy_loss, value_loss)):
        raise RLOOError("Nonfinite RLOO objective or metrics")
    return objective_value

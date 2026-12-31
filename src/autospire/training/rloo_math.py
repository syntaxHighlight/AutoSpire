"""Options, metrics, and whole-batch preparation for unified V6 PPO + HL-Gauss updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from math import isfinite, sqrt
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.config import (
    DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE,
    DEFAULT_PPO_CLIP_EPS,
    RLOOError,
    RLOOOptions,
)
from autospire.json_types import JSONObject
from autospire.representation.critic_inputs import CriticInputs
from autospire.training.critic_credit import (
    CreditStepArrays,
    CriticCreditStep,
    auxiliary_targets_numpy,
    extract_credit_step_arrays,
)

if TYPE_CHECKING:
    from autospire.torch_model.critic import CriticOutput

__all__ = [
    "DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE",
    "DEFAULT_PPO_CLIP_EPS",
    "CriticEpisodeData",
    "CurriculumObservation",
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
    "checked_objective",
    "compute_policy_scales",
    "explained_variance_from_moments",
    "prepare_episodes",
    "valid_behavior_logs",
]

_FLOAT32_MAX = torch.finfo(torch.float32).max
_EXPLAINED_VARIANCE_MIN_TARGET_VARIANCE = 1e-24
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...]]


@dataclass(frozen=True, slots=True)
class CurriculumObservation:
    """Verified root-episode win counts per (character, ascension, exploration_style) for curriculum/UCB tracking."""

    character: str
    ascension: int
    wins: int
    verified: int
    exploration_style: int = 0


class TrainingBatchLosses[Array](NamedTuple):
    """Request-ordered policy columns, optional V7 tail/style diagnostics, and Critic outputs."""

    log_probs: Array
    entropies: Array
    critic_output: CriticOutput | None = None
    choice_counts: Array | None = None
    tail_barrier: Array | None = None
    raw_max_gap: Array | None = None
    softcap_sat: Array | None = None
    dead_option: Array | None = None
    strat_multi_mask: Array | None = None
    neutral_log_probs: Array | None = None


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
    """One qualified complete run with binary victory, step rewards, exploration style, and Critic inputs."""

    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    critic_inputs: Sequence[CriticInputs | None] | None = None
    critic_credit: Sequence[CriticCreditStep] | None = None
    step_rewards: NDArray[np.float64] | Sequence[float] | None = None
    final_floors: int | None = None
    character: str | None = None
    ascension: int | None = None
    run_id: str | None = None
    exploration_style: int = 0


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
    critic_win_loss: float | None = None
    critic_floors_loss: float | None = None
    critic_hp_loss: float | None = None
    critic_brier_score: float | None = None
    critic_explained_variance: float | None = None
    critic_decisions: int = 0
    critic_combat_value_loss: float | None = None
    critic_combat_brier_score: float | None = None
    critic_combat_explained_variance: float | None = None
    critic_combat_decisions: int = 0
    critic_between_combat_value_loss: float | None = None
    critic_between_combat_brier_score: float | None = None
    critic_between_combat_explained_variance: float | None = None
    critic_between_combat_decisions: int = 0
    actor_gradient_norm: float | None = None
    actor_gradient_clip_scale: float | None = None
    critic_gradient_norm: float | None = None
    critic_gradient_clip_scale: float | None = None
    critic_device_batch_count: int = 0
    effective_gamma: float | None = None
    effective_gae_lambda: float | None = None
    monte_carlo_mix: float | None = None
    combat_entropy: float | None = None
    between_combat_entropy: float | None = None
    combat_normalized_entropy: float | None = None
    between_combat_normalized_entropy: float | None = None
    combat_entropy_alpha: float | None = None
    between_combat_entropy_alpha: float | None = None
    combat_mean_prob: float | None = None
    between_combat_mean_prob: float | None = None
    approx_kl: float | None = None
    lag_kl: float | None = None
    update_kl: float | None = None
    clip_fraction: float | None = None
    tail_barrier_loss: float | None = None
    neutral_distill_loss: float | None = None
    raw_max_gap: float | None = None
    softcap_sat_frac: float | None = None
    dead_option_frac: float | None = None
    dead_option_by_character: dict[str, float] = field(default_factory=dict)
    optimizer_steps_performed: int = 0
    actor_steps_performed: int = 0
    kl_early_stop: bool = False
    combat_exit_value_jump: float | None = None
    curriculum_observations: tuple[CurriculumObservation, ...] = ()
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
            "critic_win_loss": self.critic_win_loss,
            "critic_floors_loss": self.critic_floors_loss,
            "critic_hp_loss": self.critic_hp_loss,
            "critic_brier_score": self.critic_brier_score,
            "critic_explained_variance": self.critic_explained_variance,
            "critic_decisions": self.critic_decisions,
            "critic_device_batch_count": self.critic_device_batch_count,
            "critic_combat_value_loss": self.critic_combat_value_loss,
            "critic_combat_brier_score": self.critic_combat_brier_score,
            "critic_combat_explained_variance": self.critic_combat_explained_variance,
            "critic_combat_decisions": self.critic_combat_decisions,
            "critic_between_combat_value_loss": self.critic_between_combat_value_loss,
            "critic_between_combat_brier_score": self.critic_between_combat_brier_score,
            "critic_between_combat_explained_variance": self.critic_between_combat_explained_variance,
            "critic_between_combat_decisions": self.critic_between_combat_decisions,
            "actor_gradient_norm": self.actor_gradient_norm,
            "actor_gradient_clip_scale": self.actor_gradient_clip_scale,
            "critic_gradient_norm": self.critic_gradient_norm,
            "critic_gradient_clip_scale": self.critic_gradient_clip_scale,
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
            ("effective_gamma", self.effective_gamma),
            ("effective_gae_lambda", self.effective_gae_lambda),
            ("monte_carlo_mix", self.monte_carlo_mix),
            ("approx_kl", self.approx_kl),
            ("lag_kl", self.lag_kl),
            ("update_kl", self.update_kl),
            ("clip_fraction", self.clip_fraction),
            ("tail_barrier_loss", self.tail_barrier_loss),
            ("neutral_distill_loss", self.neutral_distill_loss),
            ("raw_max_gap", self.raw_max_gap),
            ("softcap_sat_frac", self.softcap_sat_frac),
            ("dead_option_frac", self.dead_option_frac),
            ("combat_exit_value_jump", self.combat_exit_value_jump),
        ):
            if value is not None:
                result[key] = value
        if self.dead_option_by_character:
            result["dead_option_by_character"] = dict(self.dead_option_by_character)
        result["optimizer_steps_performed"] = self.optimizer_steps_performed
        result["actor_steps_performed"] = self.actor_steps_performed
        result["kl_early_stop"] = self.kl_early_stop
        return result


@dataclass(frozen=True, slots=True)
class CriticEpisodeData:
    inputs: tuple[CriticInputs, ...]
    credit: InitVar[Sequence[CriticCreditStep]]
    terminal_y: float
    step_rewards: NDArray[np.float64]
    remaining_floors: NDArray[np.float32]
    combat_exit_hp: NDArray[np.float32]
    step_arrays: CreditStepArrays = field(init=False, repr=False, compare=False)

    def __post_init__(self, credit: Sequence[CriticCreditStep]) -> None:
        object.__setattr__(self, "step_arrays", extract_credit_step_arrays(credit))


@dataclass(frozen=True, slots=True)
class PreparedEpisode[Step: RLOOStep]:
    """Qualified rollout contributing uniform-weight policy and Critic updates."""

    index: int
    steps: Sequence[Step]
    choices: tuple[bool, ...]
    behavior_logs: Sequence[float]
    policy_signal: bool
    critic: CriticEpisodeData | None = None
    character: str | None = None
    ascension: int | None = None
    exploration_style: int = 0
    choice_mask: NDArray[np.bool_] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "choice_mask", np.asarray(self.choices, dtype=np.bool_))


@dataclass(frozen=True, slots=True)
class PolicyScales:
    policy_scale: float
    combat_entropy: float
    between_entropy: float
    tail_barrier: float = 0.0
    neutral_distill: float = 0.0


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
        if not group:
            raise RLOOError("A rollout group requires at least one qualified episode")
        if any(run.reward not in (0.0, 1.0) for run in group):
            raise RLOOError("Rollout reward field must carry binary terminal victory in {0.0, 1.0}")
        if len(group) >= 2 and min(run.reward for run in group) == max(run.reward for run in group):
            tied_groups += 1

        for run in group:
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
                terminal_y = float(run.reward)
                if run.step_rewards is not None:
                    rewards_arr = np.asarray(run.step_rewards, dtype=np.float64)
                    if rewards_arr.shape != (len(run.steps),) or not bool(np.isfinite(rewards_arr).all()):
                        raise RLOOError("Rollout step_rewards must have one finite reward per step")
                else:
                    rewards_arr = np.zeros(len(run.steps), dtype=np.float64)
                    rewards_arr[-1] = terminal_y
                arrays = extract_credit_step_arrays(run.critic_credit)
                rem_floors, exit_hp = auxiliary_targets_numpy(
                    arrays, victory=bool(terminal_y >= 0.5), final_floors=run.final_floors,
                )
                critic = CriticEpisodeData(
                    inputs=inputs,
                    credit=run.critic_credit,
                    terminal_y=terminal_y,
                    step_rewards=rewards_arr,
                    remaining_floors=rem_floors,
                    combat_exit_hp=exit_hp,
                )
            policy_signal = choice_count > 0 and options.policy_update_enabled
            if debug_validation and not valid_behavior_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("Behavior audit requires settled steps and their behavior log probabilities")
            episodes.append(PreparedEpisode(
                len(episodes), run.steps, choices,
                run.behavior_log_probabilities, policy_signal, critic,
                character=run.character, ascension=run.ascension,
                exploration_style=int(run.exploration_style),
            ))
    return episodes, tied_groups, policy_decisions


type AdvantageSequence = Sequence[float] | NDArray[np.floating]


def build_policy_advantage_arrays[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
    *,
    std_floor: float = 0.1,
) -> dict[int, NDArray[np.float32]]:
    """Domain-separated (combat vs strategic) advantage standardization with a lower std floor."""
    base: dict[int, NDArray[np.float64]] = {}
    combat_masks: dict[int, NDArray[np.bool_]] = {}
    sums = [0.0, 0.0]  # [strategic, combat]
    sq_sums = [0.0, 0.0]
    counts = [0, 0]
    for episode in episodes:
        if not episode.policy_signal:
            continue
        advantages = raw_advantages.get(episode.index)
        if advantages is None or len(advantages) != len(episode.steps):
            raise RLOOError("Expected one policy advantage per settled step")
        values = np.asarray(advantages, dtype=np.float64)
        base[episode.index] = values
        if episode.critic is not None:
            cmask = episode.critic.step_arrays.in_combat
        else:
            cmask = np.ones(len(episode.steps), dtype=np.bool_)
        combat_masks[episode.index] = cmask
        for dom_idx, mask in ((0, episode.choice_mask & (~cmask)), (1, episode.choice_mask & cmask)):
            chosen = values[mask]
            if chosen.size:
                sums[dom_idx] += float(chosen.sum())
                sq_sums[dom_idx] += float(np.dot(chosen, chosen))
                counts[dom_idx] += int(chosen.size)
    means = [0.0, 0.0]
    denoms = [1.0, 1.0]
    for dom_idx in (0, 1):
        if counts[dom_idx] > 0:
            mean = sums[dom_idx] / counts[dom_idx]
            variance = max(0.0, sq_sums[dom_idx] / counts[dom_idx] - mean * mean)
            means[dom_idx] = mean
            denoms[dom_idx] = max(sqrt(variance), std_floor)
    result: dict[int, NDArray[np.float32]] = {}
    for index, values in base.items():
        cmask = combat_masks[index]
        normed = np.empty_like(values, dtype=np.float32)
        if counts[1] > 0:
            normed[cmask] = ((values[cmask] - means[1]) / denoms[1]).astype(np.float32)
        else:
            normed[cmask] = values[cmask].astype(np.float32)
        smask = ~cmask
        if counts[0] > 0:
            normed[smask] = ((values[smask] - means[0]) / denoms[0]).astype(np.float32)
        else:
            normed[smask] = values[smask].astype(np.float32)
        result[index] = normed
    return result


def compute_policy_scales[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], options: RLOOOptions,
) -> PolicyScales:
    """Single uniform per-choice denominator across all combat and between-combat decisions."""
    total_choices = sum(int(np.count_nonzero(ep.choice_mask)) for ep in episodes if ep.choice_mask.size)
    if total_choices <= 0:
        return PolicyScales(0.0, 0.0, 0.0, 0.0, 0.0)
    inv = 1.0 / total_choices
    return PolicyScales(
        policy_scale=inv,
        combat_entropy=options.combat_entropy_weight * inv,
        between_entropy=options.between_combat_entropy_weight * inv,
        tail_barrier=options.tail_barrier_weight * inv,
        neutral_distill=options.neutral_distill_weight * inv,
    )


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

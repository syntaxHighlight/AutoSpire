"""Options, metrics and whole-batch preparation for Route B updates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from math import exp, fsum, isfinite, sqrt
from typing import Literal, NamedTuple, Protocol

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
from autospire.rollouts.forking import ForkMetadata
from autospire.training.critic_credit import (
    CreditStepArrays,
    CriticCreditStep,
    extract_credit_step_arrays,
)
from autospire.training.curriculum_metrics import CurriculumObservation

__all__ = [
    "DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE",
    "DEFAULT_PPO_CLIP_EPS",
    "CriticEpisodeData",
    "ForkLink",
    "ForkMetadata",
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
    "group_advantages",
    "prepare_episodes",
    "valid_behavior_logs",
]

_FLOAT32_MAX = torch.finfo(torch.float32).max
_EXPLAINED_VARIANCE_MIN_TARGET_VARIANCE = 1e-24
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
    """One qualified complete run (or forked counterfactual suffix) with terminal return and critic facts."""

    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    critic_inputs: Sequence[CriticInputs | None] | None = None
    critic_credit: Sequence[CriticCreditStep] | None = None
    character: str | None = None
    ascension: int | None = None
    run_id: str | None = None
    fork: ForkMetadata | None = None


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
    actor_steps_performed: int = 0
    kl_early_stop: bool = False
    combat_exit_value_jump: float | None = None
    between_control_variate_corr: float | None = None
    fork_rate: float | None = None
    fork_divergence_rate: float | None = None
    critic_fork_rank_accuracy: float | None = None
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
            ("combat_exit_value_jump", self.combat_exit_value_jump),
            ("between_control_variate_corr", self.between_control_variate_corr),
            ("fork_rate", self.fork_rate),
            ("fork_divergence_rate", self.fork_divergence_rate),
            ("critic_fork_rank_accuracy", self.critic_fork_rank_accuracy),
        ):
            if value is not None:
                result[key] = value
        result["optimizer_steps_performed"] = self.optimizer_steps_performed
        result["actor_steps_performed"] = self.actor_steps_performed
        result["kl_early_stop"] = self.kl_early_stop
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
class ForkLink:
    """Pairwise linkage between a trunk episode and its without-replacement counterfactual suffix."""

    role: Literal["parent", "child"]
    sibling_index: int
    fork_step: int
    fork_p0: float
    sibling_y: float


@dataclass(frozen=True, slots=True)
class CriticEpisodeData:
    inputs: tuple[CriticInputs, ...]
    credit: InitVar[Sequence[CriticCreditStep]]
    terminal_y: float
    mean_other_y: float
    fork_link: ForkLink | None = None
    step_targets: NDArray[np.float32] | None = None
    step_weights: NDArray[np.float32] | None = None
    eval_weights: NDArray[np.float32] | None = None
    step_arrays: CreditStepArrays = field(init=False, repr=False, compare=False)

    def __post_init__(self, credit: Sequence[CriticCreditStep]) -> None:
        object.__setattr__(self, "step_arrays", extract_credit_step_arrays(credit))

    @property
    def weight_sum(self) -> float:
        if self.step_weights is not None:
            return float(self.step_weights.sum())
        n = len(self.step_arrays)
        return sqrt(n) if n else 0.0


@dataclass(frozen=True, slots=True)
class PreparedEpisode[Step: RLOOStep]:
    """Qualified rollout contributing policy and critic targets.

    Sampling distribution contract for Y-tree counterfactual forks:
    - ``policy_grad_weights`` (None == all 1.0): prefix ``1``, parent/child fork
      point ``0.5`` each, parent suffix ``p0``, child suffix ``1 - p0``.
    - ``visitation_weights`` (None == all 1.0): prefix ``1``, parent ``[t*:]``
      ``p0``, child ``[0:]`` ``1 - p0``. Used for entropy, KL, clip rate, and
      effective decision denominators.
    """

    index: int
    steps: Sequence[Step]
    choices: tuple[bool, ...]
    behavior_logs: Sequence[float]
    advantage: float
    policy_signal: bool
    critic: CriticEpisodeData | None = None
    character: str | None = None
    ascension: int | None = None
    policy_grad_weights: NDArray[np.float32] | None = None
    visitation_weights: NDArray[np.float32] | None = None
    choice_mask: NDArray[np.bool_] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "choice_mask", np.asarray(self.choices, dtype=np.bool_))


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
        roots = [run for run in group if run.fork is None]
        forks = [run for run in group if run.fork is not None]
        # Validate >= 2 finite root rewards before binary outcome check.
        group_advantages([run.reward for run in roots])
        if any(run.reward not in (0.0, 1.0) for run in group):
            raise RLOOError("RLOO requires binary terminal outcomes")
        parent_to_fork: dict[int, Rollout[Step]] = {}
        root_by_id = {
            run.run_id: idx for idx, run in enumerate(roots) if run.run_id is not None
        }
        matched_forks: list[tuple[int, Rollout[Step]]] = []
        for child in forks:
            meta = child.fork
            assert meta is not None
            parent_local = root_by_id.get(meta.parent_run_id)
            if (
                parent_local is None
                or parent_local in parent_to_fork
                or not (0 <= meta.fork_step < len(roots[parent_local].steps))
                or not (0.0 < meta.fork_p0 < 1.0)
                or not child.steps
            ):
                raise RLOOError(
                    f"Invalid or unmatched forked rollout (parent_run_id={meta.parent_run_id!r}, "
                    f"fork_step={meta.fork_step}, fork_p0={meta.fork_p0})"
                )
            parent_run = roots[parent_local]
            p_step = parent_run.steps[meta.fork_step]
            c_step = child.steps[0]
            p_vk = getattr(p_step, "visible_key", None)
            c_vk = getattr(c_step, "visible_key", None)
            if p_vk is not None and c_vk is not None and p_vk != c_vk:
                raise RLOOError(
                    f"Forked rollout visible_key mismatch with parent step "
                    f"(parent={p_vk}, child={c_vk}, parent_run_id={meta.parent_run_id!r})"
                )
            p_ord = getattr(p_step, "command_ordinal", None)
            c_ord = getattr(c_step, "command_ordinal", None)
            if p_ord is not None and c_ord is not None and p_ord == c_ord:
                raise RLOOError(
                    f"Forked rollout must diverge from parent action at fork_step "
                    f"(ordinal={p_ord}, parent_run_id={meta.parent_run_id!r})"
                )
            if meta.fork_step < len(parent_run.behavior_log_probabilities):
                p_lp = float(parent_run.behavior_log_probabilities[meta.fork_step])
                if isfinite(p_lp) and p_lp <= 0.0 and abs(exp(p_lp) - meta.fork_p0) > 1e-4:
                    raise RLOOError(
                        f"Forked rollout fork_p0={meta.fork_p0} disagrees with parent behavior logp={p_lp}"
                    )
            parent_to_fork[parent_local] = child
            matched_forks.append((parent_local, child))

        # Rao-Blackwellized effective root reward V_rb = p0 * Y_A + (1 - p0) * Y_A'
        # has exact expectation V(s_0) and strictly lower variance for prefix & peer credit.
        effective_root_rewards: list[float] = []
        for local_idx, run in enumerate(roots):
            child = parent_to_fork.get(local_idx)
            if child is not None and child.fork is not None:
                p0 = child.fork.fork_p0
                effective_root_rewards.append(p0 * float(run.reward) + (1.0 - p0) * float(child.reward))
            else:
                effective_root_rewards.append(float(run.reward))

        root_advantages = group_advantages(effective_root_rewards)
        has_fork_divergence = any(
            roots[parent_local].reward != child.reward for parent_local, child in matched_forks
        )
        tied_groups += (not any(root_advantages)) and (not has_fork_divergence)

        base_ep_idx = len(episodes)
        child_ep_idx_by_parent: dict[int, int] = {
            parent_local: base_ep_idx + len(roots) + pos
            for pos, (parent_local, _) in enumerate(matched_forks)
        }

        for local_idx, (run, advantage, eff_y) in enumerate(
            zip(roots, root_advantages, effective_root_rewards, strict=True),
        ):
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
                mean_other_y = eff_y - advantage
                child = parent_to_fork.get(local_idx)
                fork_link = None
                step_targets = None
                step_weights = None
                eval_weights = None
                pg_weights = None
                vis_weights = None
                if child is not None and child.fork is not None:
                    t_star = child.fork.fork_step
                    p0 = child.fork.fork_p0
                    fork_link = ForkLink(
                        role="parent",
                        sibling_index=child_ep_idx_by_parent[local_idx],
                        fork_step=t_star,
                        fork_p0=p0,
                        sibling_y=float(child.reward),
                    )
                    n_steps = len(run.steps)
                    pg_weights = np.ones(n_steps, dtype=np.float32)
                    pg_weights[t_star] = np.float32(0.5)
                    vis_weights = np.ones(n_steps, dtype=np.float32)
                    vis_weights[t_star:] = np.float32(p0)
                    step_targets = np.full(n_steps, terminal_y, dtype=np.float32)
                    step_targets[:t_star + 1] = np.float32(eff_y)
                    inv_sqrt = np.float32(1.0 / sqrt(max(1, n_steps)))
                    step_weights = np.full(n_steps, inv_sqrt, dtype=np.float32)
                    eval_weights = np.ones(n_steps, dtype=np.float32)
                    if t_star + 1 < n_steps:
                        pg_weights[t_star + 1:] = np.float32(p0)
                        step_weights[t_star + 1:] = np.float32(inv_sqrt * p0)
                        eval_weights[t_star + 1:] = np.float32(p0)
                critic = CriticEpisodeData(
                    inputs=inputs,
                    credit=run.critic_credit,
                    terminal_y=terminal_y,
                    mean_other_y=mean_other_y,
                    fork_link=fork_link,
                    step_targets=step_targets,
                    step_weights=step_weights,
                    eval_weights=eval_weights,
                )
            else:
                pg_weights = None
                vis_weights = None
            policy_signal = choice_count > 0 and options.policy_update_enabled
            if debug_validation and not valid_behavior_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("Behavior audit requires settled steps and their behavior log probabilities")
            episodes.append(PreparedEpisode(
                len(episodes), run.steps, choices,
                run.behavior_log_probabilities, advantage, policy_signal, critic,
                character=run.character, ascension=run.ascension,
                policy_grad_weights=pg_weights, visitation_weights=vis_weights,
            ))

        for parent_local, child in matched_forks:
            meta = child.fork
            assert meta is not None
            parent_run = roots[parent_local]
            choices = tuple(step.has_choice for step in child.steps)
            choice_count = sum(choices)
            policy_decisions += choice_count
            if child.critic_inputs is None or child.critic_credit is None:
                raise RLOOError("Critic updates require private input and credit data for each rollout")
            inputs = tuple(value for value in child.critic_inputs if value is not None)
            if len(inputs) != len(child.steps) or len(child.critic_inputs) != len(inputs) or len(child.critic_credit) != len(inputs):
                raise RLOOError("Critic rollout data must match every settled step")
            terminal_y = float(child.reward)
            n_child = len(child.steps)
            q0 = 1.0 - meta.fork_p0
            eff_len = max(1, meta.fork_step + n_child)
            pg_weights = np.full(n_child, q0, dtype=np.float32)
            pg_weights[0] = np.float32(0.5)
            vis_weights = np.full(n_child, q0, dtype=np.float32)
            step_targets = np.full(n_child, terminal_y, dtype=np.float32)
            inv_sqrt = np.float32(1.0 / sqrt(eff_len))
            step_weights = np.full(n_child, inv_sqrt * q0, dtype=np.float32)
            # Step 0 of the forked suffix is identical to parent[t*]; zero its Critic BCE & eval weights
            # so s_{t*} is never double-counted.
            step_weights[0] = 0.0
            eval_weights = np.full(n_child, q0, dtype=np.float32)
            eval_weights[0] = 0.0
            fork_link = ForkLink(
                role="child",
                sibling_index=base_ep_idx + parent_local,
                fork_step=meta.fork_step,
                fork_p0=meta.fork_p0,
                sibling_y=float(parent_run.reward),
            )
            critic = CriticEpisodeData(
                inputs=inputs,
                credit=child.critic_credit,
                terminal_y=terminal_y,
                mean_other_y=float(parent_run.reward),
                fork_link=fork_link,
                step_targets=step_targets,
                step_weights=step_weights,
                eval_weights=eval_weights,
            )
            policy_signal = choice_count > 0 and options.policy_update_enabled
            if debug_validation and not valid_behavior_logs(child.behavior_log_probabilities, choices):
                raise RLOOError("Behavior audit requires settled steps and their behavior log probabilities")
            episodes.append(PreparedEpisode(
                len(episodes), child.steps, choices,
                child.behavior_log_probabilities, terminal_y - float(parent_run.reward),
                policy_signal, critic,
                character=child.character, ascension=child.ascension,
                policy_grad_weights=pg_weights, visitation_weights=vis_weights,
            ))
    return episodes, tied_groups, policy_decisions


type AdvantageSequence = Sequence[float] | NDArray[np.floating]


def build_policy_advantage_arrays[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
) -> dict[int, NDArray[np.float32]]:
    """Per-domain weighted uncentered RMS over the round so combat GAE and between-combat MC stay balanced."""
    base: dict[int, tuple[NDArray[np.float64], NDArray[np.bool_] | None]] = {}
    combat_sum_sq = between_sum_sq = 0.0
    combat_weight = between_weight = 0.0
    for episode in episodes:
        if not episode.policy_signal:
            continue
        advantages = raw_advantages.get(episode.index)
        if advantages is None or len(advantages) != len(episode.steps):
            raise RLOOError("Expected one policy advantage per settled step")
        values = np.asarray(advantages, dtype=np.float64)
        in_combat = None if episode.critic is None else episode.critic.step_arrays.in_combat
        pg_w = (
            None
            if episode.policy_grad_weights is None
            else np.asarray(episode.policy_grad_weights, dtype=np.float64)
        )
        base[episode.index] = (values, in_combat)
        if in_combat is None:
            chosen = values[episode.choice_mask]
            if pg_w is None:
                combat_sum_sq += float(np.dot(chosen, chosen))
                combat_weight += float(chosen.size)
            else:
                w = pg_w[episode.choice_mask]
                combat_sum_sq += float(np.dot(w, chosen * chosen))
                combat_weight += float(w.sum())
        else:
            c_mask = episode.choice_mask & in_combat
            b_mask = episode.choice_mask & (~in_combat)
            if bool(c_mask.any()):
                chosen_c = values[c_mask]
                if pg_w is None:
                    combat_sum_sq += float(np.dot(chosen_c, chosen_c))
                    combat_weight += float(chosen_c.size)
                else:
                    w_c = pg_w[c_mask]
                    combat_sum_sq += float(np.dot(w_c, chosen_c * chosen_c))
                    combat_weight += float(w_c.sum())
            if bool(b_mask.any()):
                chosen_b = values[b_mask]
                if pg_w is None:
                    between_sum_sq += float(np.dot(chosen_b, chosen_b))
                    between_weight += float(chosen_b.size)
                else:
                    w_b = pg_w[b_mask]
                    between_sum_sq += float(np.dot(w_b, chosen_b * chosen_b))
                    between_weight += float(w_b.sum())
    combat_scale = sqrt(combat_sum_sq / combat_weight) if combat_sum_sq and combat_weight > 0.0 else 1.0
    between_scale = sqrt(between_sum_sq / between_weight) if between_sum_sq and between_weight > 0.0 else 1.0
    normalized: dict[int, NDArray[np.float32]] = {}
    for index, (values, in_combat) in base.items():
        if in_combat is None:
            normalized[index] = (values / combat_scale).astype(np.float32)
        else:
            scales = np.where(in_combat, combat_scale, between_scale)
            normalized[index] = (values / scales).astype(np.float32)
    return normalized


def compute_policy_scales[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], options: RLOOOptions,
) -> PolicyScales:
    combat_weight = between_weight = 0.0
    for episode in episodes:
        norm_mask = episode.choice_mask
        if not norm_mask.size or not bool(norm_mask.any()):
            continue
        vis_w = episode.visitation_weights
        if episode.critic is None:
            combat_weight += float(np.count_nonzero(norm_mask)) if vis_w is None else float(vis_w[norm_mask].sum())
        else:
            in_combat = episode.critic.step_arrays.in_combat
            c_mask = norm_mask & in_combat
            b_mask = norm_mask & (~in_combat)
            if vis_w is None:
                combat_weight += float(np.count_nonzero(c_mask))
                between_weight += float(np.count_nonzero(b_mask))
            else:
                if bool(c_mask.any()):
                    combat_weight += float(vis_w[c_mask].sum())
                if bool(b_mask.any()):
                    between_weight += float(vis_w[b_mask].sum())
    total_weight = combat_weight + between_weight
    if combat_weight > 0.0 and between_weight > 0.0:
        combat_policy = options.combat_policy_share / combat_weight
        between_policy = (1.0 - options.combat_policy_share) / between_weight
    elif total_weight > 0.0:
        combat_policy = between_policy = 1.0 / total_weight
    else:
        combat_policy = between_policy = 0.0
    combat_entropy = options.combat_entropy_weight / combat_weight if combat_weight > 0.0 else 0.0
    between_entropy = options.between_combat_entropy_weight / between_weight if between_weight > 0.0 else 0.0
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

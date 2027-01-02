"""Options, metrics, and whole-batch preparation for unified V6 PPO + HL-Gauss updates."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, InitVar, dataclass, field
from dataclasses import fields as dataclass_fields
from math import isfinite, sqrt
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast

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
    CreditStepInput,
    combat_exit_hp_targets_numpy,
    ensure_credit_step_arrays,
)
from autospire.training.ytree_rloo import ForkStepSpec

if TYPE_CHECKING:
    from autospire.torch_model.critic import CriticOutput

__all__ = [
    "DEFAULT_BEHAVIOR_LOG_PROBABILITY_TOLERANCE",
    "DEFAULT_PPO_CLIP_EPS",
    "CriticEpisodeData",
    "CurriculumObservation",
    "ForkStepAdvantageInput",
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
    "build_policy_and_fork_advantages",
    "checked_objective",
    "compile_losses_enabled",
    "compute_policy_scales",
    "explained_variance_from_moments",
    "prepare_episodes",
    "scale_fork_advantages",
    "valid_behavior_logs",
    "_compiled_loss_pair",
]

_FLOAT32_MAX = torch.finfo(torch.float32).max
_EXPLAINED_VARIANCE_MIN_TARGET_VARIANCE = 1e-24
type TrainingLossRequest[Step] = tuple[Sequence[Step], tuple[int, ...], tuple[bool, ...]]


def compile_losses_enabled(device: torch.device) -> bool:
    mode = os.environ.get("AUTOSPIRE_COMPILE_LOSSES", "1").strip().lower()
    if mode == "0":
        return False
    if mode == "force":
        return True
    return device.type == "cuda" and os.environ.get("AUTOSPIRE_TORCH_COMPILE", "1") != "0"


def _compiled_loss_pair[**P, R](fn: Callable[P, R]) -> Callable[[bool], Callable[P, R]]:
    """Lazily build separate dynamic torch.compile wrappers for grad-enabled and eval paths."""
    compiled: list[Callable[P, R] | None] = [None, None]

    def get(training: bool) -> Callable[P, R]:
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
            cfg = torch._dynamo.config
            if getattr(cfg, "recompile_limit", 32) < 32:
                cfg.recompile_limit = 32  # ty: ignore[invalid-assignment] -- PyTorch stub types recompile_limit as Literal[8]
        slot = 1 if training else 0
        entry = compiled[slot]
        if entry is None:
            def _entry(*args: P.args, **kwargs: P.kwargs) -> R:
                return fn(*args, **kwargs)

            entry = torch.compile(_entry, dynamic=True)
            compiled[slot] = entry
        return entry

    return get


def _metric_field(
    default: Any = MISSING,
    *,
    default_factory: Any = MISSING,
    json_key: str | None = None,
    omit_none: bool = False,
    omit_empty: bool = False,
    json_skip: bool = False,
) -> Any:
    meta: dict[str, Any] = {}
    if json_key is not None:
        meta["json_key"] = json_key
    if omit_none:
        meta["omit_none"] = True
    if omit_empty:
        meta["omit_empty"] = True
    if json_skip:
        meta["json_skip"] = True
    if default_factory is not MISSING:
        return field(default_factory=default_factory, metadata=meta)
    if default is not MISSING:
        return field(default=default, metadata=meta)
    return field(metadata=meta)


@dataclass(frozen=True, slots=True)
class CurriculumObservation:
    """Verified root-episode win counts per (character, ascension) for curriculum tracking."""

    character: str
    ascension: int
    wins: int
    verified: int


class TrainingBatchLosses[Array](NamedTuple):
    """Request-ordered policy columns, optional V7 tail diagnostics, and Critic outputs."""

    log_probs: Array
    entropies: Array
    critic_output: CriticOutput | None = None
    choice_counts: Array | None = None
    tail_barrier: Array | None = None
    raw_max_gap: Array | None = None
    softcap_sat: Array | None = None
    dead_option: Array | None = None
    strat_multi_mask: Array | None = None
    all_log_probs: Array | None = None
    fork_log_probs: Array | None = None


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
    """One qualified run with binary victory, micro/macro step rewards, and Critic inputs."""

    steps: Sequence[Step]
    reward: float
    behavior_log_probabilities: Sequence[float]
    critic_inputs: Sequence[CriticInputs | None] | None = None
    critic_credit: CreditStepInput | None = None
    step_rewards: NDArray[np.float64] | Sequence[float] | None = None
    macro_step_rewards: NDArray[np.float64] | Sequence[float] | None = None
    final_floors: int | None = None
    character: str | None = None
    ascension: int | None = None
    run_id: str | None = None
    is_restart: bool = False
    fork_steps: tuple[ForkStepSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class RLOOMetrics:
    loss: float
    policy_loss: float
    max_behavior_log_probability_error: float | None
    group_count: int
    tied_group_count: int = field(metadata={"json_key": "tied_groups"})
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
    effective_gamma: float | None = _metric_field(None, omit_none=True)
    effective_gae_lambda: float | None = _metric_field(None, omit_none=True)
    monte_carlo_mix: float | None = _metric_field(None, omit_none=True)
    combat_entropy: float | None = None
    between_combat_entropy: float | None = None
    combat_normalized_entropy: float | None = None
    between_combat_normalized_entropy: float | None = None
    combat_entropy_alpha: float | None = None
    between_combat_entropy_alpha: float | None = None
    combat_mean_prob: float | None = None
    between_combat_mean_prob: float | None = None
    approx_kl: float | None = _metric_field(None, omit_none=True)
    lag_kl: float | None = _metric_field(None, omit_none=True)
    update_kl: float | None = _metric_field(None, omit_none=True)
    clip_fraction: float | None = _metric_field(None, omit_none=True)
    tail_barrier_loss: float | None = _metric_field(None, omit_none=True)
    raw_max_gap: float | None = _metric_field(None, omit_none=True)
    softcap_sat_frac: float | None = _metric_field(None, omit_none=True)
    dead_option_frac: float | None = _metric_field(None, omit_none=True)
    dead_option_by_character: dict[str, float] = _metric_field(default_factory=dict, omit_empty=True)
    optimizer_steps_performed: int = 0
    actor_steps_performed: int = 0
    kl_early_stop: bool = False
    fork_steps: int = 0
    combat_exit_value_jump: float | None = _metric_field(None, omit_none=True)
    curriculum_observations: tuple[CurriculumObservation, ...] = _metric_field((), json_skip=True)
    credit_diagnostics: JSONObject = field(default_factory=dict)

    def to_json(self) -> JSONObject:
        result: JSONObject = {}
        for f in dataclass_fields(self):
            meta = f.metadata
            if meta.get("json_skip"):
                continue
            value = getattr(self, f.name)
            if meta.get("omit_none") and value is None:
                continue
            if meta.get("omit_empty") and not value:
                continue
            key = cast(str, meta.get("json_key", f.name))
            result[key] = dict(value) if meta.get("omit_empty") and isinstance(value, dict) else value
        result["policy_active_decision_fraction"] = (
            self.policy_objective_decision_count / self.policy_decision_count
            if self.policy_decision_count else None
        )
        return result


@dataclass(frozen=True, slots=True)
class CriticEpisodeData:
    inputs: tuple[CriticInputs, ...]
    credit: InitVar[CreditStepInput]
    terminal_y: float
    step_rewards: NDArray[np.float64]
    combat_exit_hp: NDArray[np.float32]
    macro_step_rewards: NDArray[np.float64] | None = None
    step_arrays: CreditStepArrays = field(init=False, repr=False, compare=False)

    def __post_init__(self, credit: CreditStepInput) -> None:
        object.__setattr__(self, "step_arrays", ensure_credit_step_arrays(credit))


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
    fork_steps: dict[int, ForkStepSpec] = field(default_factory=dict)
    choice_mask: NDArray[np.bool_] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "choice_mask", np.asarray(self.choices, dtype=np.bool_))


@dataclass(frozen=True, slots=True)
class PolicyScales:
    policy_scale: float
    combat_entropy: float
    between_entropy: float
    tail_barrier: float = 0.0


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
                macro_rewards_arr: NDArray[np.float64] | None = None
                if run.macro_step_rewards is not None:
                    macro_rewards_arr = np.asarray(run.macro_step_rewards, dtype=np.float64)
                    if macro_rewards_arr.shape != (len(run.steps),) or not bool(np.isfinite(macro_rewards_arr).all()):
                        raise RLOOError("Rollout macro_step_rewards must have one finite reward per step")
                arrays = ensure_credit_step_arrays(run.critic_credit)
                exit_hp = combat_exit_hp_targets_numpy(arrays, victory=bool(terminal_y >= 0.5))
                critic = CriticEpisodeData(
                    inputs=inputs,
                    credit=arrays,
                    terminal_y=terminal_y,
                    step_rewards=rewards_arr,
                    combat_exit_hp=exit_hp,
                    macro_step_rewards=macro_rewards_arr,
                )
            policy_signal = choice_count > 0 and options.policy_update_enabled
            if debug_validation and not valid_behavior_logs(run.behavior_log_probabilities, choices):
                raise RLOOError("Behavior audit requires settled steps and their behavior log probabilities")
            ep_fork_steps: dict[int, ForkStepSpec] = {}
            for spec in run.fork_steps:
                if spec.step_index >= len(run.steps):
                    raise RLOOError(
                        f"Fork step index {spec.step_index} out of range for rollout of length {len(run.steps)}"
                    )
                if not choices[spec.step_index]:
                    raise RLOOError(f"Fork step {spec.step_index} must be a choice step")
                if spec.step_index in ep_fork_steps:
                    raise RLOOError(f"Duplicate fork step index {spec.step_index} in rollout")
                ep_fork_steps[spec.step_index] = spec
            episodes.append(PreparedEpisode(
                len(episodes), run.steps, choices,
                run.behavior_log_probabilities, policy_signal, critic,
                character=run.character, ascension=run.ascension,
                fork_steps=ep_fork_steps,
            ))
    return episodes, tied_groups, policy_decisions


type AdvantageSequence = Sequence[float] | NDArray[np.floating]
type ForkStepAdvantageInput = ForkStepSpec | NDArray[np.floating] | Sequence[float]


def _extract_fork_advantage_vector(entry: ForkStepAdvantageInput) -> NDArray[np.float64]:
    raw = entry.advantages if isinstance(entry, ForkStepSpec) else entry
    vec = np.asarray(raw, dtype=np.float64)
    if vec.ndim != 1 or vec.shape[0] < 2 or not bool(np.all(np.isfinite(vec))):
        raise RLOOError("Fork step advantages must be a finite 1D sequence with at least 2 branches")
    return vec


def build_policy_and_fork_advantages[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
    *,
    std_floor: float = 0.1,
    fork_steps_by_episode: Mapping[int, Mapping[int, ForkStepAdvantageInput]] | None = None,
) -> tuple[dict[int, NDArray[np.float32]], dict[int, dict[int, NDArray[np.float32]]]]:
    """Per-(character, domain) advantage standardization with fork-step mean/stat isolation.

    Fork steps are excluded from per-(character, domain) mean/variance statistics and are
    never mean-centered; their zero-sum pairwise RB-RLOO vectors are only divided by the
    domain denominator `max(std_d, std_floor)` (or `std_floor` if the domain has no normal
    choice steps).
    """
    if isinstance(std_floor, bool) or not isfinite(std_floor) or std_floor <= 0.0:
        raise RLOOError("advantage std_floor must be positive and finite")

    base: dict[int, NDArray[np.float64]] = {}
    combat_masks: dict[int, NDArray[np.bool_]] = {}
    char_keys: dict[int, str] = {}
    fork_vectors: dict[int, dict[int, NDArray[np.float64]]] = {}
    sums: dict[tuple[str, int], float] = {}
    sq_sums: dict[tuple[str, int], float] = {}
    counts: dict[tuple[str, int], int] = {}
    # Track whether each (character, domain) has any nonzero reward signal in the round.
    # If every step reward across every episode of a character is identically 0.0 (pure-terminal
    # zero-win round), zero out Actor advantages so -V(s) cannot push the policy into early suicide.
    has_reward_signal: dict[tuple[str, int], bool] = {}
    has_critic_rewards: dict[tuple[str, int], bool] = {}

    for episode in episodes:
        if not episode.policy_signal:
            continue
        advantages = raw_advantages.get(episode.index)
        if advantages is None or len(advantages) != len(episode.steps):
            raise RLOOError("Expected one policy advantage per settled step")
        values = np.asarray(advantages, dtype=np.float64)
        base[episode.index] = values
        ckey = episode.character or ""
        char_keys[episode.index] = ckey
        if episode.critic is not None:
            cmask = episode.critic.step_arrays.in_combat
            micro_r = episode.critic.step_rewards
            macro_r = episode.critic.macro_step_rewards if episode.critic.macro_step_rewards is not None else micro_r
            has_critic_rewards[(ckey, 1)] = True
            has_critic_rewards[(ckey, 0)] = True
            if micro_r.size and bool(np.any(micro_r != 0.0)):
                has_reward_signal[(ckey, 1)] = True
            if macro_r.size and bool(np.any(macro_r != 0.0)):
                has_reward_signal[(ckey, 0)] = True
        else:
            cmask = np.ones(len(episode.steps), dtype=np.bool_)
        combat_masks[episode.index] = cmask

        ep_forks = fork_steps_by_episode.get(episode.index) if fork_steps_by_episode is not None else None
        if ep_forks:
            fork_mask = np.zeros(len(episode.steps), dtype=np.bool_)
            ep_vecs: dict[int, NDArray[np.float64]] = {}
            for step_pos, entry in ep_forks.items():
                if type(step_pos) is not int or not 0 <= step_pos < len(episode.steps):
                    raise RLOOError(f"Fork step index {step_pos} out of range for episode {episode.index}")
                if not episode.choices[step_pos]:
                    raise RLOOError(f"Fork step {step_pos} in episode {episode.index} must be a choice step")
                fork_mask[step_pos] = True
                ep_vecs[step_pos] = _extract_fork_advantage_vector(entry)
            fork_vectors[episode.index] = ep_vecs
            normal_choice_mask = episode.choice_mask & (~fork_mask)
        else:
            normal_choice_mask = episode.choice_mask

        for dom_idx, mask in ((0, normal_choice_mask & (~cmask)), (1, normal_choice_mask & cmask)):
            chosen = values[mask]
            if chosen.size:
                key = (ckey, dom_idx)
                sums[key] = sums.get(key, 0.0) + float(chosen.sum())
                sq_sums[key] = sq_sums.get(key, 0.0) + float(np.dot(chosen, chosen))
                counts[key] = counts.get(key, 0) + int(chosen.size)

    means: dict[tuple[str, int], float] = {}
    denoms: dict[tuple[str, int], float] = {}
    for key, count in counts.items():
        if count > 0:
            mean = sums[key] / count
            variance = max(0.0, sq_sums[key] / count - mean * mean)
            means[key] = mean
            denoms[key] = max(sqrt(variance), std_floor)

    result: dict[int, NDArray[np.float32]] = {}
    scaled_forks: dict[int, dict[int, NDArray[np.float32]]] = {}
    for index, values in base.items():
        cmask = combat_masks[index]
        ckey = char_keys[index]
        normed = np.empty_like(values, dtype=np.float32)
        for dom_idx, dmask in ((1, cmask), (0, ~cmask)):
            key = (ckey, dom_idx)
            if has_critic_rewards.get(key, False) and not has_reward_signal.get(key, False):
                normed[dmask] = 0.0
            elif counts.get(key, 0) > 0:
                normed[dmask] = ((values[dmask] - means[key]) / denoms[key]).astype(np.float32)
            else:
                normed[dmask] = values[dmask].astype(np.float32)

        ep_fork_vecs = fork_vectors.get(index)
        if ep_fork_vecs:
            ep_scaled: dict[int, NDArray[np.float32]] = {}
            for step_pos, vec in ep_fork_vecs.items():
                dom_idx = 1 if bool(cmask[step_pos]) else 0
                denom = denoms.get((ckey, dom_idx), std_floor)
                scaled = (vec / denom).astype(np.float32)
                ep_scaled[step_pos] = scaled
                normed[step_pos] = scaled[0]
            scaled_forks[index] = ep_scaled
        result[index] = normed
    return result, scaled_forks


def build_policy_advantage_arrays[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
    *,
    std_floor: float = 0.1,
    fork_steps_by_episode: Mapping[int, Mapping[int, ForkStepAdvantageInput]] | None = None,
) -> dict[int, NDArray[np.float32]]:
    """Per-(character, domain) advantage standardization with pure-terminal zero-win Actor safety gate."""
    step_advantages, _ = build_policy_and_fork_advantages(
        episodes,
        raw_advantages,
        std_floor=std_floor,
        fork_steps_by_episode=fork_steps_by_episode,
    )
    return step_advantages


def scale_fork_advantages[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]],
    raw_advantages: Mapping[int, AdvantageSequence],
    fork_steps_by_episode: Mapping[int, Mapping[int, ForkStepAdvantageInput]],
    *,
    std_floor: float = 0.1,
) -> dict[int, dict[int, NDArray[np.float32]]]:
    """Scale K-way fork advantage vectors by per-(character, domain) denominator without mean subtraction."""
    _, scaled_forks = build_policy_and_fork_advantages(
        episodes,
        raw_advantages,
        std_floor=std_floor,
        fork_steps_by_episode=fork_steps_by_episode,
    )
    return scaled_forks


def compute_policy_scales[Step: RLOOStep](
    episodes: Sequence[PreparedEpisode[Step]], options: RLOOOptions,
) -> PolicyScales:
    """Single uniform per-choice denominator across all combat and between-combat decisions."""
    total_choices = sum(int(np.count_nonzero(ep.choice_mask)) for ep in episodes if ep.choice_mask.size)
    if total_choices <= 0:
        return PolicyScales(0.0, 0.0, 0.0, 0.0)
    inv = 1.0 / total_choices
    return PolicyScales(
        policy_scale=inv,
        combat_entropy=options.combat_entropy_weight * inv,
        between_entropy=options.between_combat_entropy_weight * inv,
        tail_barrier=options.tail_barrier_weight * inv,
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

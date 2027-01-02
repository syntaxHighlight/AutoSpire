"""General K-way without-replacement Y-Tree counterfactual RB-RLOO math and gating."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from autospire.config import ForkingConfig, RewardConfig
from autospire.training.critic_credit import CreditStepArrays, step_milestone_rewards_numpy

__all__ = [
    "MAX_FORK_BRANCHES",
    "ForkBranchTarget",
    "ForkStepSpec",
    "compute_kway_pairwise_weights",
    "compute_kway_rb_rloo_advantages",
    "compute_suffix_macro_return",
    "prefix_macro_credit_summary",
    "select_fork_branch_count",
    "wor_subset_probability",
]

MAX_FORK_BRANCHES = 4
_SCENE_KIND_NAMES: tuple[str, ...] = ("combat", "card_select", "map", "meta")
_LINEAR_MASS_THRESHOLD = 1e-60


@dataclass(frozen=True, slots=True)
class ForkBranchTarget:
    """One counterfactual branch action at a forked decision step."""

    ordinal: int
    base_logp: float
    advantage: float
    suffix_return: float

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("ForkBranchTarget.ordinal must be a nonnegative integer")
        if not isfinite(self.base_logp) or self.base_logp > 1e-6:
            raise ValueError("ForkBranchTarget.base_logp must be finite and <= 0")
        if not isfinite(self.advantage):
            raise ValueError("ForkBranchTarget.advantage must be finite")
        if not isfinite(self.suffix_return):
            raise ValueError("ForkBranchTarget.suffix_return must be finite")


@dataclass(frozen=True, slots=True)
class ForkStepSpec:
    """Complete K-way counterfactual fork target anchored to one episode step."""

    step_index: int
    ordinals: tuple[int, ...]
    base_logps: tuple[float, ...]
    advantages: tuple[float, ...]
    returns: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.step_index) is not int or self.step_index < 0:
            raise ValueError("ForkStepSpec.step_index must be a nonnegative integer")
        k = len(self.ordinals)
        if not 2 <= k <= MAX_FORK_BRANCHES:
            raise ValueError(f"ForkStepSpec requires 2..{MAX_FORK_BRANCHES} branches, got {k}")
        if (
            len(self.base_logps) != k
            or len(self.advantages) != k
            or len(self.returns) != k
        ):
            raise ValueError("ForkStepSpec tuples must all have length K")
        if any(type(o) is not int or o < 0 for o in self.ordinals) or len(set(self.ordinals)) != k:
            raise ValueError("ForkStepSpec.ordinals must contain distinct nonnegative integers")
        if any(not isfinite(lp) or lp > 1e-6 for lp in self.base_logps):
            raise ValueError("ForkStepSpec.base_logps must be finite and <= 0")
        if any(not isfinite(adv) for adv in self.advantages):
            raise ValueError("ForkStepSpec.advantages must be finite")
        if any(not isfinite(ret) for ret in self.returns):
            raise ValueError("ForkStepSpec.returns must be finite")

    @property
    def num_branches(self) -> int:
        return len(self.ordinals)

    @property
    def branches(self) -> tuple[ForkBranchTarget, ...]:
        return tuple(
            ForkBranchTarget(
                ordinal=o,
                base_logp=lp,
                advantage=adv,
                suffix_return=ret,
            )
            for o, lp, adv, ret in zip(
                self.ordinals, self.base_logps, self.advantages, self.returns, strict=True,
            )
        )

    @classmethod
    def from_branches(cls, step_index: int, branches: Sequence[ForkBranchTarget]) -> ForkStepSpec:
        return cls(
            step_index=step_index,
            ordinals=tuple(b.ordinal for b in branches),
            base_logps=tuple(b.base_logp for b in branches),
            advantages=tuple(b.advantage for b in branches),
            returns=tuple(b.suffix_return for b in branches),
        )

    def with_scaled_advantages(
        self, scaled_advantages: Sequence[float] | NDArray[np.floating],
    ) -> ForkStepSpec:
        scaled = tuple(float(x) for x in scaled_advantages)
        if len(scaled) != self.num_branches:
            raise ValueError(f"Expected {self.num_branches} scaled advantages, got {len(scaled)}")
        return ForkStepSpec(
            step_index=self.step_index,
            ordinals=self.ordinals,
            base_logps=self.base_logps,
            advantages=scaled,
            returns=self.returns,
        )


def _scene_name(scene_kind: str | int) -> str | None:
    if isinstance(scene_kind, str):
        return scene_kind
    if type(scene_kind) is int and 0 <= scene_kind < len(_SCENE_KIND_NAMES):
        return _SCENE_KIND_NAMES[scene_kind]
    return None


def _parse_probs_and_legal_count(
    probs_or_logps: Sequence[float] | NDArray[np.floating],
    *,
    is_log_probs: bool | None,
    legal_action_count: int | None,
) -> tuple[NDArray[np.float64], int]:
    arr = np.asarray(probs_or_logps, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("probs_or_logps must be a 1D sequence or array")
    if arr.size == 0:
        return arr, 0
    if bool(np.any(np.isnan(arr))) or bool(np.any(np.isposinf(arr))):
        raise ValueError("probs_or_logps must not contain NaN or +inf")

    if is_log_probs is None:
        treat_as_logps = bool(np.any(arr < 0.0))
    else:
        treat_as_logps = is_log_probs

    if treat_as_logps:
        if bool(np.any(arr > 1e-6)):
            raise ValueError("log-probabilities must be <= 0")
        finite_mask = np.isfinite(arr)
        probs = np.zeros_like(arr, dtype=np.float64)
        if bool(np.any(finite_mask)):
            probs[finite_mask] = np.exp(arr[finite_mask])
        inferred_legal = int(np.count_nonzero(finite_mask))
    else:
        if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0 + 1e-6)):
            raise ValueError("probabilities must be finite and in [0, 1]")
        probs = arr
        inferred_legal = int(arr.size)

    if legal_action_count is not None:
        if type(legal_action_count) is not int or legal_action_count < 0:
            raise ValueError("legal_action_count must be a nonnegative integer")
        legal = legal_action_count
    else:
        legal = inferred_legal
    return probs, legal


def select_fork_branch_count(
    *,
    probs_or_logps: Sequence[float] | NDArray[np.floating] | None = None,
    top1_prob: float,
    entropy: float,
    scene_kind: str | int,
    act: int,
    floor: int,
    config: ForkingConfig,
    recent_win_rate: float | None = None,
    free_fork_slots: int,
    remaining_round_fork_budget: int,
    rng_draw: float,
    is_log_probs: bool | None = None,
    legal_action_count: int | None = None,
    eligible_action_count: int | None = None,
) -> int:
    """F_{t*}-measurable pre-sampling gate returning K in [2, config.max_branches] or 0 (no fork).

    Never inspects any sampled action a_0. Enforces strict AND gating on
    `(top1_prob <= config.max_top1_prob) and (entropy >= config.min_entropy)`.
    `config.min_action_prob` only sizes K and never truncates the sampling support.
    """
    if not config.enabled:
        return 0
    if free_fork_slots < 1 or remaining_round_fork_budget < 1:
        return 0
    if floor < config.min_floor or act < 1 or act > config.max_act:
        return 0

    if recent_win_rate is None:
        if config.min_win_rate > 0.0 or config.max_win_rate < 1.0:
            return 0
    elif not isfinite(recent_win_rate) or not (config.min_win_rate <= recent_win_rate <= config.max_win_rate):
        return 0

    name = _scene_name(scene_kind)
    if name is None:
        return 0
    weight = config.scene_weights.get(name, 0.0)
    if weight <= 0.0:
        return 0

    if not isfinite(top1_prob) or not isfinite(entropy):
        return 0
    if not (top1_prob <= config.max_top1_prob and entropy >= config.min_entropy):
        return 0

    if not isfinite(rng_draw) or rng_draw < 0.0 or rng_draw >= weight:
        return 0

    if eligible_action_count is not None and (type(eligible_action_count) is not int or eligible_action_count < 0):
        raise ValueError("eligible_action_count must be a nonnegative integer")

    if probs_or_logps is not None:
        probs, legal = _parse_probs_and_legal_count(
            probs_or_logps,
            is_log_probs=is_log_probs,
            legal_action_count=legal_action_count,
        )
        support_count = (
            eligible_action_count
            if eligible_action_count is not None
            else int(np.count_nonzero(probs >= config.min_action_prob))
        )
    else:
        if legal_action_count is None or type(legal_action_count) is not int or legal_action_count < 0:
            raise ValueError("legal_action_count must be a nonnegative integer when probs_or_logps is omitted")
        if eligible_action_count is None:
            raise ValueError("eligible_action_count is required when probs_or_logps is omitted")
        legal = legal_action_count
        support_count = eligible_action_count

    desired_upper = min(config.max_branches, legal)
    if desired_upper < 2:
        return 0
    desired_k = min(desired_upper, max(2, support_count))

    if config.require_full_branches:
        if free_fork_slots < desired_k - 1 or remaining_round_fork_budget < desired_k - 1:
            return 0
        return desired_k

    upper = min(
        desired_upper,
        1 + free_fork_slots,
        1 + remaining_round_fork_budget,
    )
    if upper < 2:
        return 0

    return min(upper, desired_k)


def wor_subset_probability(
    subset_probs: Sequence[float] | NDArray[np.floating],
    total_mass: float,
) -> float:
    """Exact without-replacement probability P_WOR(U; M), with P_WOR(empty; M) == 1 (including M == 0)."""
    probs = np.asarray(subset_probs, dtype=np.float64)
    if probs.ndim != 1:
        raise ValueError("subset_probs must be 1D")
    if not isfinite(total_mass) or total_mass < 0.0:
        raise ValueError("total_mass must be finite and nonnegative")
    k = int(probs.shape[0])
    if k == 0:
        return 1.0
    if not bool(np.all(np.isfinite(probs))) or bool(np.any(probs < 0.0)):
        raise ValueError("subset_probs must be finite and nonnegative")
    subset_sum = math.fsum(float(x) for x in probs)
    if total_mass + 1e-12 < subset_sum:
        raise ValueError("total_mass cannot be smaller than sum(subset_probs)")
    rest = max(0.0, total_mass - subset_sum)
    if rest == 0.0:
        return 1.0 if bool(np.all(probs > 0.0)) else 0.0

    size = 1 << k
    dp = [0.0] * size
    dp[0] = 1.0
    for mask in range(1, size):
        m_mask = rest + math.fsum(float(probs[u]) for u in range(k) if mask & (1 << u))
        if m_mask <= 0.0:
            dp[mask] = 0.0
            continue
        acc = 0.0
        for u in range(k):
            bit = 1 << u
            if mask & bit:
                p_u = float(probs[u])
                if p_u > 0.0:
                    acc += (p_u / m_mask) * dp[mask ^ bit]
        dp[mask] = acc
    return dp[size - 1]


def _resolve_remaining_mass(
    probs: NDArray[np.float64],
    *,
    all_probs: Sequence[float] | NDArray[np.floating] | None,
    selected_ordinals: Sequence[int] | NDArray[np.integer] | None,
    remaining_mass: float | None,
) -> float:
    k = int(probs.shape[0])
    if all_probs is not None:
        if remaining_mass is not None:
            raise ValueError("Specify at most one of all_probs or remaining_mass")
        if selected_ordinals is None:
            raise ValueError("selected_ordinals is required when all_probs is provided")
        all_p = np.asarray(all_probs, dtype=np.float64)
        if all_p.ndim != 1 or not bool(np.all(np.isfinite(all_p))) or bool(np.any(all_p < 0.0)):
            raise ValueError("all_probs must be a 1D array of finite nonnegative probabilities")
        ordinals = [int(o) for o in selected_ordinals]
        if len(ordinals) != k or len(set(ordinals)) != k:
            raise ValueError("selected_ordinals must contain K distinct action indices")
        if any(o < 0 or o >= all_p.shape[0] for o in ordinals):
            raise ValueError("selected_ordinals index out of bounds for all_probs")
        total = math.fsum(float(x) for x in all_p)
        if abs(total - 1.0) > 1e-4:
            raise ValueError("all_probs must sum to 1.0")
        sel_set = set(ordinals)
        return math.fsum(float(all_p[a]) for a in range(all_p.shape[0]) if a not in sel_set)

    if selected_ordinals is not None:
        raise ValueError("selected_ordinals requires all_probs")

    if remaining_mass is not None:
        if not isfinite(remaining_mass) or remaining_mass < 0.0:
            raise ValueError("remaining_mass must be finite and nonnegative")
        return float(remaining_mass)

    selected_sum = math.fsum(float(x) for x in probs)
    if selected_sum > 1.0 + 1e-5:
        raise ValueError("base_probs sum cannot exceed 1.0")
    return max(0.0, 1.0 - selected_sum)


def compute_kway_pairwise_weights(
    base_probs: Sequence[float] | NDArray[np.floating],
    *,
    all_probs: Sequence[float] | NDArray[np.floating] | None = None,
    selected_ordinals: Sequence[int] | NDArray[np.integer] | None = None,
    remaining_mass: float | None = None,
) -> NDArray[np.float64]:
    """Compute exact symmetric pairwise RB-RLOO weights C_{ij} for K in [2, 4] branches.

    By factoring prod_{u in S} p_u out of both numerator and denominator:
      C_{ij} = Q_WOR(S \\ {i, j}; M_rest) / Q_WOR(S; M_rest)
    where M_rest is the sum of unselected action probabilities. When M_rest == 0 (full
    enumeration K == A), C_{ij} = p_i * p_j identically with zero action-sampling variance.
    """
    probs = np.asarray(base_probs, dtype=np.float64)
    if probs.ndim != 1:
        raise ValueError("base_probs must be 1D")
    k = int(probs.shape[0])
    if not 2 <= k <= MAX_FORK_BRANCHES:
        raise ValueError(f"Expected 2..{MAX_FORK_BRANCHES} branches, got {k}")
    if not bool(np.all(np.isfinite(probs))) or bool(np.any(probs < 0.0)) or bool(np.any(probs > 1.0 + 1e-6)):
        raise ValueError("base_probs must be finite and in [0, 1]")

    rest = _resolve_remaining_mass(
        probs,
        all_probs=all_probs,
        selected_ordinals=selected_ordinals,
        remaining_mass=remaining_mass,
    )

    weights = np.zeros((k, k), dtype=np.float64)
    if rest == 0.0:
        for i in range(k):
            for j in range(i + 1, k):
                c_ij = float(probs[i]) * float(probs[j])
                weights[i, j] = c_ij
                weights[j, i] = c_ij
        return weights

    size = 1 << k
    full_mask = size - 1
    masses = [rest] * size
    for mask in range(1, size):
        masses[mask] = rest + math.fsum(float(probs[u]) for u in range(k) if mask & (1 << u))

    if min(masses[1:]) >= _LINEAR_MASS_THRESHOLD:
        q = [0.0] * size
        q[0] = 1.0
        for mask in range(1, size):
            q[mask] = math.fsum(
                q[mask ^ (1 << u)] for u in range(k) if mask & (1 << u)
            ) / masses[mask]
        denom = q[full_mask]
        for i in range(k):
            for j in range(i + 1, k):
                c_ij = q[full_mask ^ (1 << i) ^ (1 << j)] / denom
                weights[i, j] = c_ij
                weights[j, i] = c_ij
    else:
        log_q = [0.0] * size
        for mask in range(1, size):
            terms = [log_q[mask ^ (1 << u)] for u in range(k) if mask & (1 << u)]
            m_max = max(terms)
            log_q[mask] = (
                m_max
                + math.log(math.fsum(math.exp(t - m_max) for t in terms))
                - math.log(masses[mask])
            )
        log_denom = log_q[full_mask]
        for i in range(k):
            for j in range(i + 1, k):
                c_ij = math.exp(log_q[full_mask ^ (1 << i) ^ (1 << j)] - log_denom)
                weights[i, j] = c_ij
                weights[j, i] = c_ij
    return weights


def compute_kway_rb_rloo_advantages(
    base_probs: Sequence[float] | NDArray[np.floating],
    returns: Sequence[float] | NDArray[np.floating],
    *,
    all_probs: Sequence[float] | NDArray[np.floating] | None = None,
    selected_ordinals: Sequence[int] | NDArray[np.integer] | None = None,
    remaining_mass: float | None = None,
) -> NDArray[np.float64]:
    """Compute exact zero-sum pairwise-symmetric RB-RLOO advantages A_i^fork in FP64."""
    ret = np.asarray(returns, dtype=np.float64)
    if ret.ndim != 1:
        raise ValueError("returns must be 1D")
    if not bool(np.all(np.isfinite(ret))):
        raise ValueError("returns must be finite")

    weights = compute_kway_pairwise_weights(
        base_probs,
        all_probs=all_probs,
        selected_ordinals=selected_ordinals,
        remaining_mass=remaining_mass,
    )
    if ret.shape[0] != weights.shape[0]:
        raise ValueError("base_probs and returns must have the same length")

    diffs = ret[:, None] - ret[None, :]
    return np.sum(weights * diffs, axis=1, dtype=np.float64)


def prefix_macro_credit_summary(
    arrays: CreditStepArrays,
    step_index: int,
    *,
    ascension: int,
    config: RewardConfig,
) -> tuple[int, int, int, float]:
    """Compute exact prefix baselines `(floors_before, act1_boss_before, act2_boss_before, prefix_progress)` before `step_index`."""
    if step_index <= 0 or len(arrays) == 0:
        return 0, 0, 0, 0.0
    k = min(step_index, len(arrays))
    floors_before = int(arrays.floors_so_far[k]) if k < len(arrays) else int(arrays.floor_delta[:k].sum())
    act1_before = int(arrays.act1_boss_delta[:k].sum())
    act2_before = int(arrays.act2_boss_delta[:k].sum())
    prefix_progress = (
        float(arrays.floor_delta[:k].astype(np.float64).sum()) * config.floor_reward
        + float(act1_before) * config.act1_boss_reward
        + float(act2_before) * config.act2_boss_reward
    )
    if ascension == 10:
        prefix_progress += float(arrays.act3_first_boss_delta[:k].astype(np.float64).sum()) * config.act3_first_boss_reward
    scale = config.progress_scale if config.macro_progress_scale is None else float(config.macro_progress_scale)
    prefix_progress *= scale
    return floors_before, act1_before, act2_before, prefix_progress


def compute_suffix_macro_return(
    floor_delta: Sequence[int] | NDArray[np.integer],
    act1_boss_delta: Sequence[int] | NDArray[np.integer],
    act2_boss_delta: Sequence[int] | NDArray[np.integer],
    act3_first_boss_delta: Sequence[int] | NDArray[np.integer],
    *,
    victory: bool,
    ascension: int,
    config: RewardConfig,
    gamma: float = 1.0,
    floors_before: int = 0,
    act1_boss_before: int = 0,
    act2_boss_before: int = 0,
    prefix_progress: float = 0.0,
) -> float:
    """Compute discounted macro suffix return strictly matching main-line step_milestone_rewards_numpy."""
    if isinstance(gamma, bool) or not isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be finite and in [0, 1]")
    fd = np.asarray(floor_delta, dtype=np.int32)
    a1 = np.asarray(act1_boss_delta, dtype=np.int32)
    a2 = np.asarray(act2_boss_delta, dtype=np.int32)
    a3 = np.asarray(act3_first_boss_delta, dtype=np.int32)
    if fd.ndim != 1 or a1.shape != fd.shape or a2.shape != fd.shape or a3.shape != fd.shape:
        raise ValueError("Suffix milestone delta arrays must be 1D and have equal length")

    n = int(fd.shape[0])
    if n == 0:
        return 0.0

    zeros_bool = np.zeros(n, dtype=np.bool_)
    zeros_i32 = np.zeros(n, dtype=np.int32)
    ones_f32 = np.ones(n, dtype=np.float32)
    arrays = CreditStepArrays(
        in_combat=zeros_bool,
        battle=zeros_i32,
        floor_delta=fd,
        act1_boss_delta=a1,
        act2_boss_delta=a2,
        act3_first_boss_delta=a3,
        floors_so_far=zeros_i32,
        hp_fraction=ones_f32,
    )
    base_config = replace(config, pbrs_scale=0.0) if config.pbrs_scale > 0.0 else config
    step_rewards = step_milestone_rewards_numpy(
        arrays,
        victory=victory,
        ascension=ascension,
        config=base_config,
        gamma=gamma,
        progress_scale_override=config.macro_progress_scale,
    )
    if config.withhold_progress_until_win and victory and prefix_progress != 0.0:
        step_rewards = step_rewards.copy()
        step_rewards[-1] += prefix_progress
    total = 0.0
    for k in range(n - 1, -1, -1):
        total = float(step_rewards[k]) + gamma * total
    if config.pbrs_scale > 0.0:
        # For any gamma in [0, 1], sum_{k=0}^{n-1} gamma^k * (gamma * Phi_{k+1} - Phi_k)
        # telescopes identically to -Phi(s_{t*}) because Phi(s_terminal) == 0 strictly.
        phi_start = config.pbrs_scale * (
            min(1.0, max(0.0, float(floors_before) / 50.0))
            + 0.15 * min(1.0, float(max(0, act1_boss_before)))
            + 0.35 * min(1.0, float(max(0, act2_boss_before)))
        )
        total -= phi_start
    return total

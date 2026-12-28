"""Full-run Monte Carlo targets, macro-step GAE, and dual-timescale credit for Route B."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from operator import attrgetter
from threading import Lock

import numpy as np
import torch
from numpy.typing import NDArray

PROGRESS_BUCKET_EDGES: tuple[float, float, float] = (0.05, 0.15, 0.50)
PROGRESS_BUCKET_LABELS: tuple[str, str, str, str] = ("0-5%", "5-15%", "15-50%", "50%+")
_PROGRESS_EDGES = np.array(PROGRESS_BUCKET_EDGES, dtype=np.float64)
_GET_SCORE = attrgetter("score_before")
_GET_IN_COMBAT = attrgetter("in_combat")
_GET_BATTLE = attrgetter("battle")
_GET_ACT = attrgetter("act")
_GET_ACT_FLOOR_FRACTION = attrgetter("act_floor_fraction")
_CREDIT_STEP_CACHE_MAX = 512
_CREDIT_STEP_CACHE_LOCK = Lock()
_CREDIT_STEP_CACHE: OrderedDict[int, tuple[tuple[CriticCreditStep, ...], CreditStepArrays]] = OrderedDict()


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    score_before: float
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0
    act: int = 0
    act_floor_fraction: float = 0.0
    decisions_so_far: int = 0


@dataclass(frozen=True, slots=True)
class CreditStepArrays:
    """Compact columnar NumPy view of an episode's CriticCreditStep sequence."""

    score_before: NDArray[np.float64]
    in_combat: NDArray[np.bool_]
    battle: NDArray[np.int32]
    act: NDArray[np.uint8]
    act_floor_fraction: NDArray[np.float64]

    def __len__(self) -> int:
        return int(self.in_combat.shape[0])


_EMPTY_CREDIT_STEP_ARRAYS = CreditStepArrays(
    score_before=np.empty(0, dtype=np.float64),
    in_combat=np.empty(0, dtype=np.bool_),
    battle=np.empty(0, dtype=np.int32),
    act=np.empty(0, dtype=np.uint8),
    act_floor_fraction=np.empty(0, dtype=np.float64),
)


def extract_credit_step_arrays(steps: Sequence[CriticCreditStep] | CreditStepArrays) -> CreditStepArrays:
    """Extract compact columnar NumPy arrays from CriticCreditStep records, with passthrough and tuple caching."""
    if isinstance(steps, CreditStepArrays):
        return steps
    count = len(steps)
    if count == 0:
        return _EMPTY_CREDIT_STEP_ARRAYS
    cacheable = type(steps) is tuple
    if cacheable:
        key = id(steps)
        with _CREDIT_STEP_CACHE_LOCK:
            cached = _CREDIT_STEP_CACHE.get(key)
            if cached is not None and cached[0] is steps:
                _CREDIT_STEP_CACHE.move_to_end(key)
                return cached[1]
    arrays = CreditStepArrays(
        score_before=np.fromiter(map(_GET_SCORE, steps), dtype=np.float64, count=count),
        in_combat=np.fromiter(map(_GET_IN_COMBAT, steps), dtype=np.bool_, count=count),
        battle=np.fromiter(map(_GET_BATTLE, steps), dtype=np.int32, count=count),
        act=np.fromiter(map(_GET_ACT, steps), dtype=np.uint8, count=count),
        act_floor_fraction=np.fromiter(map(_GET_ACT_FLOOR_FRACTION, steps), dtype=np.float64, count=count),
    )
    if cacheable:
        assert isinstance(steps, tuple)
        key = id(steps)
        with _CREDIT_STEP_CACHE_LOCK:
            _CREDIT_STEP_CACHE[key] = (steps, arrays)
            _CREDIT_STEP_CACHE.move_to_end(key)
            if len(_CREDIT_STEP_CACHE) > _CREDIT_STEP_CACHE_MAX:
                _CREDIT_STEP_CACHE.popitem(last=False)
    return arrays


@dataclass(frozen=True, slots=True)
class ValueWeights:
    boss: tuple[float, float, float] | tuple[float, float, float, float]
    floor: tuple[float, float, float]
    floor_scale: float = 0.02

    def __post_init__(self) -> None:
        if len(self.boss) not in (3, 4):
            raise ValueError(f"ValueWeights.boss must have length 3 or 4, got {len(self.boss)}")
        if len(self.floor) != 3:
            raise ValueError(f"ValueWeights.floor must have length 3, got {len(self.floor)}")


def milestone_value_weights(
    *,
    pure_victory: bool = False,
    dual_boss: bool = False,
) -> ValueWeights:
    """Stationary milestone value weights for A0-A9 single-boss or A10 dual-boss on a 4-head Critic."""
    if pure_victory:
        boss: tuple[float, float, float] | tuple[float, float, float, float] = (
            (0.0, 0.0, 0.0, 1.0) if dual_boss else (0.0, 0.0, 1.0)
        )
        return ValueWeights(boss=boss, floor=(0.0, 0.0, 0.0), floor_scale=0.0)
    boss = (0.03, 0.07, 0.18, 0.72) if dual_boss else (0.03, 0.07, 0.90)
    return ValueWeights(boss=boss, floor=(1.0, 1.0, 1.0), floor_scale=0.02)


def _boss_weights_for_4heads(
    boss_weights: tuple[float, ...],
) -> tuple[float, float, float, float]:
    if len(boss_weights) == 4:
        return (boss_weights[0], boss_weights[1], boss_weights[2], boss_weights[3])
    if len(boss_weights) == 3:
        return (boss_weights[0], boss_weights[1], 0.0, boss_weights[2])
    raise ValueError(f"Unsupported boss weights length {len(boss_weights)} for 4-head critic")


def _normalize_boss_cleared_4(
    boss_cleared: tuple[bool, bool, bool] | tuple[bool, bool, bool, bool],
) -> tuple[bool, bool, bool, bool]:
    if len(boss_cleared) == 4:
        return boss_cleared
    if len(boss_cleared) == 3:
        return (boss_cleared[0], boss_cleared[1], boss_cleared[2], boss_cleared[2])
    raise ValueError(f"boss_cleared must have length 3 or 4, got {len(boss_cleared)}")


def conditional_to_marginal_numpy(
    q_probs: NDArray[np.floating],
    acts: NDArray[np.integer],
    *,
    dual_boss: bool | NDArray[np.bool_] = True,
) -> NDArray[np.float64]:
    """Vectorized NumPy conversion from 4-head conditional (..., 4) probs to monotonic marginals."""
    q = np.asarray(q_probs, dtype=np.float64)
    num_heads = int(q.shape[-1])
    if num_heads != 4:
        raise ValueError(f"Expected 4 conditional probability heads, got {num_heads}")
    a = np.asarray(acts)
    p = np.empty(q.shape, dtype=np.float64)
    p1 = np.where(a >= 1, 1.0, q[..., 0])
    p2 = np.where(a >= 2, 1.0, p1 * q[..., 1])
    p3 = np.where(a >= 3, 1.0, p2 * q[..., 2])
    p[..., 0] = p1
    p[..., 1] = p2
    p[..., 2] = p3
    p[..., 3] = np.where(dual_boss, p3 * q[..., 3], p3)
    return p


def conditional_to_marginal_torch(
    q_probs: torch.Tensor,
    acts: torch.Tensor,
    *,
    dual_boss: bool | torch.Tensor = True,
) -> torch.Tensor:
    """Vectorized, differentiable conversion from 4-head conditional (..., 4) probs to marginals."""
    num_heads = int(q_probs.shape[-1])
    if num_heads != 4:
        raise ValueError(f"Expected 4 conditional probability heads, got {num_heads}")
    q1 = q_probs[..., 0]
    q2 = q_probs[..., 1]
    q3 = q_probs[..., 2]
    ones = torch.ones_like(q1)
    p1 = torch.where(acts >= 1, ones, q1)
    p2 = torch.where(acts >= 2, ones, p1 * q2)
    p3 = torch.where(acts >= 3, ones, p2 * q3)
    if isinstance(dual_boss, bool):
        p4 = p3 * q_probs[..., 3] if dual_boss else p3
    else:
        dual_mask = dual_boss.to(device=q_probs.device, dtype=torch.bool)
        p4 = torch.where(dual_mask, p3 * q_probs[..., 3], p3)
    return torch.stack((p1, p2, p3, p4), dim=-1)


def state_value_numpy(
    q_probs: NDArray[np.floating],
    acts: NDArray[np.integer],
    act_floor_fractions: NDArray[np.floating],
    weights: ValueWeights,
    *,
    dual_boss: bool | NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Vectorized NumPy state value strictly isomorphic to terminal_return at terminal states."""
    q = np.asarray(q_probs, dtype=np.float64)
    effective_dual: bool | NDArray[np.bool_] = (
        (len(weights.boss) == 4) if dual_boss is None else dual_boss
    )
    p = conditional_to_marginal_numpy(q, acts, dual_boss=effective_dual)
    a = np.asarray(acts)
    frac = np.asarray(act_floor_fractions, dtype=np.float64)
    p0, p1, p2, p3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    one_minus_frac = 1.0 - frac
    f0 = np.where(a > 0, 1.0, np.where(a == 0, frac + one_minus_frac * p0, p0))
    f1 = np.where(a > 1, 1.0, np.where(a == 1, frac + one_minus_frac * p1, p1))
    f2 = np.where(a > 2, 1.0, np.where(a == 2, frac + one_minus_frac * p2, p2))
    w = _boss_weights_for_4heads(weights.boss)
    u = weights.floor
    boss_term = w[0] * p0 + w[1] * p1 + w[2] * p2 + w[3] * p3
    floor_term = u[0] * f0 + u[1] * f1 + u[2] * f2
    den = 1.0 + weights.floor_scale * (u[0] + u[1] + u[2])
    return (boss_term + weights.floor_scale * floor_term) / den


def state_value_torch(
    q_probs: torch.Tensor,
    acts: torch.Tensor,
    act_floor_fractions: torch.Tensor,
    boss_weights: torch.Tensor,
    floor_weights: torch.Tensor,
    floor_scale: float = 0.02,
    *,
    dual_boss: bool | torch.Tensor = True,
) -> torch.Tensor:
    """Vectorized 4-head state value strictly differentiable through q_probs."""
    p = conditional_to_marginal_torch(q_probs, acts, dual_boss=dual_boss)
    p_acts = p[..., :3]
    act_idx = torch.arange(3, device=q_probs.device, dtype=acts.dtype)
    acts_exp = acts.unsqueeze(-1)
    frac_exp = act_floor_fractions.unsqueeze(-1).to(dtype=p.dtype)
    f_current = frac_exp + (1.0 - frac_exp) * p_acts
    f_est = torch.where(
        act_idx < acts_exp,
        torch.ones_like(p_acts),
        torch.where(act_idx == acts_exp, f_current, p_acts),
    )
    bw = boss_weights.to(dtype=p.dtype)
    if bw.shape[-1] == 3:
        zeros = torch.zeros_like(bw[..., :1])
        bw = torch.cat((bw[..., :2], zeros, bw[..., 2:3]), dim=-1)
    elif bw.shape[-1] != 4:
        raise ValueError(f"Unsupported boss_weights last dim {bw.shape[-1]} for 4-head critic")
    fw = floor_weights.to(dtype=p.dtype)
    num = (bw * p).sum(dim=-1) + floor_scale * (fw * f_est).sum(dim=-1)
    den = 1.0 + floor_scale * fw.sum(dim=-1)
    return num / den


def terminal_return(
    boss_cleared: tuple[bool, bool, bool] | tuple[bool, bool, bool, bool],
    final_floor_fractions: tuple[float, float, float],
    decisions: int,
    decision_budget: int,
    weights: ValueWeights,
    *,
    efficiency_penalty: float = 0.0,
) -> float:
    """Terminal trajectory return isomorphic to state_value with optional efficiency factor."""
    outcomes = _normalize_boss_cleared_4(boss_cleared)
    w = _boss_weights_for_4heads(weights.boss)
    u = weights.floor
    boss_term = sum(wi * float(bi) for wi, bi in zip(w, outcomes, strict=True))
    floor_term = (
        u[0] * final_floor_fractions[0]
        + u[1] * final_floor_fractions[1]
        + u[2] * final_floor_fractions[2]
    )
    den = 1.0 + weights.floor_scale * (u[0] + u[1] + u[2])
    base = (boss_term + weights.floor_scale * floor_term) / den
    if efficiency_penalty > 0.0 and decision_budget > 0:
        ratio = min(max(decisions, 0) / decision_budget, 1.0)
        return base * (1.0 - efficiency_penalty * ratio)
    return base


def macro_step_gae_targets_numpy(
    acts: NDArray[np.integer],
    in_combat: NDArray[np.bool_],
    q_frozen: NDArray[np.floating],
    boss_cleared: tuple[bool, bool, bool] | tuple[bool, bool, bool, bool],
    *,
    critic_lambda: float = 0.985,
    dual_boss: bool | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized NumPy macro-step TD(lambda) targets and per-head active masks for 4-head Critic."""
    count = int(acts.shape[0])
    if q_frozen.ndim != 2 or q_frozen.shape[0] != count or q_frozen.shape[1] != 4:
        raise ValueError("Expected one 4-head frozen Critic prediction tuple per settled step")
    if in_combat.shape != (count,):
        raise ValueError("Expected in_combat mask to match settled step count")
    outcomes = _normalize_boss_cleared_4(boss_cleared)
    if count == 0:
        return np.empty((0, 4), dtype=np.float64), np.empty((0, 4), dtype=np.bool_)

    is_dual = (len(boss_cleared) == 4) if dual_boss is None else bool(dual_boss)
    masks = np.zeros((count, 4), dtype=np.bool_)
    masks[:, 0] = acts == 0
    if outcomes[0]:
        masks[:, 1] = acts <= 1
    if outcomes[1]:
        masks[:, 2] = acts <= 2
    if outcomes[2] and is_dual:
        masks[:, 3] = True

    targets = np.empty((count, 4), dtype=np.float64)
    if critic_lambda == 1.0:
        for head in range(4):
            targets[:, head] = float(outcomes[head])
        return targets, masks

    not_combat_idx = np.flatnonzero(~in_combat)
    if not_combat_idx.size == 0:
        for head in range(4):
            targets[:, head] = float(outcomes[head])
        return targets, masks

    not_combat_acts = acts[not_combat_idx]
    q = np.asarray(q_frozen, dtype=np.float64)
    one_minus_lambda = 1.0 - critic_lambda
    in_unit_lambda = 0.0 <= critic_lambda <= 1.0
    empty_idx = not_combat_idx[:0]
    # q4 predicts P(clear Act 3 Boss 2 | cleared Act 3 Boss 1); during Act 1-3 it is
    # sparse and Boss 2 itself has no non-combat macro steps, so keep q4 on unbiased
    # pure Monte Carlo targets instead of ~100-step self-bootstrapped TD(lambda).
    head_active_indices = (
        not_combat_idx[not_combat_acts == 0],
        not_combat_idx[not_combat_acts <= 1] if outcomes[0] else empty_idx,
        not_combat_idx[not_combat_acts <= 2] if outcomes[1] else empty_idx,
        empty_idx,
    )
    scratch: NDArray[np.float64] | None = None

    for head in range(4):
        outcome = float(outcomes[head])
        active_idx = head_active_indices[head]
        k = int(active_idx.size)
        if k == 0:
            targets[:, head] = outcome
            continue
        vals = np.empty(k + 1, dtype=np.float64)
        vals[k] = outcome
        vals[k - 1] = outcome
        if k > 1:
            q_next = q[active_idx[1:], head]
            if in_unit_lambda and float(q_next.min()) >= 0.0 and float(q_next.max()) <= 1.0:
                if critic_lambda == 0.0:
                    vals[:k - 1] = q_next
                else:
                    np.multiply(q_next, one_minus_lambda, out=vals[:k - 1])
                    v_slice = vals[:k]
                    if scratch is None or scratch.size < k:
                        scratch = np.empty(k, dtype=np.float64)
                    factor = critic_lambda
                    stride = 1
                    while stride < k:
                        m = k - stride
                        tmp = scratch[:m]
                        np.multiply(v_slice[stride:], factor, out=tmp)
                        v_slice[:m] += tmp
                        factor *= factor
                        if factor == 0.0:
                            break
                        stride <<= 1
            else:
                next_t = outcome
                for j in range(k - 2, -1, -1):
                    t = one_minus_lambda * float(q_next[j]) + critic_lambda * next_t
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    vals[j] = t
                    next_t = t
        repeats = np.empty(k + 1, dtype=np.intp)
        repeats[0] = int(active_idx[0]) + 1
        if k > 1:
            repeats[1:k] = active_idx[1:] - active_idx[:-1]
        repeats[k] = count - 1 - int(active_idx[k - 1])
        targets[:, head] = np.repeat(vals, repeats)
    return targets, masks


def combat_gae_numpy(
    in_combat: NDArray[np.bool_],
    battle: NDArray[np.integer],
    v_frozen: NDArray[np.floating],
    *,
    terminal_y: float,
    combat_lambda: float = 0.985,
) -> NDArray[np.float64]:
    """Vectorized single-battle combat GAE with bounded-allocation doubling scan."""
    count = int(v_frozen.shape[0])
    if in_combat.shape != (count,) or battle.shape != (count,):
        raise ValueError("Expected one frozen Critic value per settled step")
    if count == 0:
        return np.empty(0, dtype=np.float64)

    v = np.asarray(v_frozen, dtype=np.float64)
    combat_adv = np.empty(count, dtype=np.float64)
    if count > 1:
        np.subtract(v[1:], v[:-1], out=combat_adv[:-1])
    combat_adv[-1] = terminal_y - v[-1]

    if combat_lambda > 0.0 and count > 1:
        cont = in_combat[:-1] & in_combat[1:] & (battle[:-1] == battle[1:])
        if bool(cont.any()):
            w = np.zeros(count, dtype=np.float64)
            w[:-1] = np.where(cont, combat_lambda, 0.0)
            tmp = np.empty(count, dtype=np.float64)
            stride = 1
            while stride < count:
                m = count - stride
                w_left = w[:m]
                tmp_m = tmp[:m]
                np.multiply(w_left, combat_adv[stride:], out=tmp_m)
                combat_adv[:m] += tmp_m
                np.multiply(w_left, w[stride:], out=tmp_m)
                w[:m] = tmp_m
                if not bool(tmp_m.any()):
                    break
                stride <<= 1
    return combat_adv


def between_macro_gae_numpy(
    in_combat: NDArray[np.bool_],
    v_frozen: NDArray[np.floating],
    *,
    terminal_y: float,
    macro_lambda: float = 0.985,
) -> NDArray[np.float64]:
    """Vectorized non-combat macro-step GAE across consecutive non-combat decision states."""
    count = int(v_frozen.shape[0])
    if in_combat.shape != (count,):
        raise ValueError("Expected one frozen Critic value per settled step")
    if count == 0:
        return np.empty(0, dtype=np.float64)

    v = np.asarray(v_frozen, dtype=np.float64)
    out = np.zeros(count, dtype=np.float64)
    idx = np.flatnonzero(~in_combat)
    k = int(idx.size)
    if k == 0:
        return out

    v_macro = v[idx]
    if macro_lambda >= 1.0:
        out[idx] = terminal_y - v_macro
        return out

    deltas = np.empty(k, dtype=np.float64)
    if k > 1:
        np.subtract(v_macro[1:], v_macro[:-1], out=deltas[:-1])
    deltas[-1] = terminal_y - v_macro[-1]

    if macro_lambda > 0.0 and k > 1:
        factor = float(macro_lambda)
        scratch = np.empty(k, dtype=np.float64)
        stride = 1
        while stride < k:
            m = k - stride
            tmp = scratch[:m]
            np.multiply(deltas[stride:], factor, out=tmp)
            deltas[:m] += tmp
            factor *= factor
            if factor == 0.0:
                break
            stride <<= 1
    out[idx] = deltas
    return out


def policy_advantages_numpy(
    score_before: NDArray[np.floating],
    in_combat: NDArray[np.bool_],
    battle: NDArray[np.integer],
    v_frozen: NDArray[np.floating],
    *,
    terminal_y: float,
    rloo_advantage: float,
    combat_lambda: float = 0.985,
    combat_terminal_mix: float = 0.0,
    progress_betas: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    between_critic_mix: float = 0.0,
    between_macro_lambda: float = 0.985,
) -> NDArray[np.float64]:
    """Vectorized dual-timescale Actor advantages: single-battle combat GAE blended with causal-residual MC credit."""
    count = int(score_before.shape[0])
    if v_frozen.shape != (count,) or in_combat.shape != (count,) or battle.shape != (count,):
        raise ValueError("Expected one frozen Critic value per settled step")
    if not np.isfinite(combat_terminal_mix) or not (0.0 <= combat_terminal_mix <= 1.0):
        raise ValueError("combat_terminal_mix must be finite and in [0, 1]")
    if not np.isfinite(between_critic_mix) or not (0.0 <= between_critic_mix <= 1.0):
        raise ValueError("between_critic_mix must be finite and in [0, 1]")
    if count == 0:
        return np.empty(0, dtype=np.float64)

    v = np.asarray(v_frozen, dtype=np.float64)
    mean_other_y = terminal_y - rloo_advantage
    v0 = float(v[0])

    betas_table = np.asarray(progress_betas, dtype=np.float64)
    buckets = np.searchsorted(_PROGRESS_EDGES, score_before, side="right")
    mc_adv = (terminal_y - v) - betas_table[buckets] * (mean_other_y - v0)

    if between_critic_mix > 0.0 and bool((~in_combat).any()):
        macro_adv = between_macro_gae_numpy(
            in_combat, v, terminal_y=terminal_y, macro_lambda=between_macro_lambda,
        )
        between_adv = (1.0 - between_critic_mix) * mc_adv + between_critic_mix * macro_adv
    else:
        between_adv = mc_adv

    if combat_terminal_mix == 1.0 or not bool(in_combat.any()):
        return between_adv

    combat_adv = combat_gae_numpy(
        in_combat, battle, v, terminal_y=terminal_y, combat_lambda=combat_lambda,
    )

    if combat_terminal_mix > 0.0:
        combat_adv = (1.0 - combat_terminal_mix) * combat_adv + combat_terminal_mix * mc_adv

    if bool(in_combat.all()):
        return combat_adv
    return np.where(in_combat, combat_adv, between_adv)

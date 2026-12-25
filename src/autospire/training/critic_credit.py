"""Full-run Monte Carlo targets, macro-step GAE, and dual-timescale credit for Route B."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import attrgetter

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.json_types import JSONObject

_PROGRESS_EDGES = np.array((0.05, 0.15, 0.50), dtype=np.float64)
_GET_SCORE = attrgetter("score_before")
_GET_IN_COMBAT = attrgetter("in_combat")
_GET_BATTLE = attrgetter("battle")
_GET_ACT = attrgetter("act")
_GET_ACT_FLOOR_FRACTION = attrgetter("act_floor_fraction")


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
    """Columnar NumPy view of an episode's CriticCreditStep sequence."""

    score_before: NDArray[np.float64]
    in_combat: NDArray[np.bool_]
    battle: NDArray[np.int64]
    act: NDArray[np.int64]
    act_floor_fraction: NDArray[np.float64]


def extract_credit_step_arrays(steps: Sequence[CriticCreditStep]) -> CreditStepArrays:
    """Extract columnar NumPy arrays from a sequence of CriticCreditStep records."""
    count = len(steps)
    return CreditStepArrays(
        score_before=np.fromiter(map(_GET_SCORE, steps), dtype=np.float64, count=count),
        in_combat=np.fromiter(map(_GET_IN_COMBAT, steps), dtype=np.bool_, count=count),
        battle=np.fromiter(map(_GET_BATTLE, steps), dtype=np.int64, count=count),
        act=np.fromiter(map(_GET_ACT, steps), dtype=np.int64, count=count),
        act_floor_fraction=np.fromiter(map(_GET_ACT_FLOOR_FRACTION, steps), dtype=np.float64, count=count),
    )


@dataclass(frozen=True, slots=True)
class ActClearRates:
    """Per-character rolling window of (cleared_act1, cleared_act2, victory) outcomes."""

    window: int = 128
    history: tuple[tuple[str, tuple[tuple[bool, bool, bool], ...]], ...] = ()

    @classmethod
    def initial(cls, *, window: int = 128) -> ActClearRates:
        if window <= 0:
            raise ValueError("ActClearRates window must be positive")
        return cls(window=window, history=())

    def rates(self, character: str) -> tuple[float, float, float]:
        for name, entries in self.history:
            if name == character:
                count = len(entries)
                if count == 0:
                    return (0.0, 0.0, 0.0)
                return (
                    sum(entry[0] for entry in entries) / count,
                    sum(entry[1] for entry in entries) / count,
                    sum(entry[2] for entry in entries) / count,
                )
        return (0.0, 0.0, 0.0)

    def observe(
        self,
        character: str,
        *,
        cleared_act1: bool,
        cleared_act2: bool,
        victory: bool,
    ) -> ActClearRates:
        table = dict(self.history)
        prev = table.get(character, ())
        updated = (*prev, (bool(cleared_act1), bool(cleared_act2), bool(victory)))[-self.window :]
        table[character] = updated
        return ActClearRates(
            window=self.window,
            history=tuple(sorted(table.items())),
        )

    def reset_character(self, character: str) -> ActClearRates:
        table = dict(self.history)
        table.pop(character, None)
        return ActClearRates(
            window=self.window,
            history=tuple(sorted(table.items())),
        )

    def to_json(self) -> JSONObject:
        return {
            "window": self.window,
            "history": {
                character: [[a1, a2, v] for a1, a2, v in entries]
                for character, entries in self.history
            },
        }

    @classmethod
    def from_json(cls, data: JSONObject) -> ActClearRates:
        raw_window = data.get("window", 128)
        if isinstance(raw_window, bool) or not isinstance(raw_window, int) or raw_window <= 0:
            raise ValueError("ActClearRates window must be a positive integer")
        raw_history = data.get("history", {})
        if not isinstance(raw_history, dict):
            raise ValueError("ActClearRates history must be a JSON object")
        parsed: dict[str, tuple[tuple[bool, bool, bool], ...]] = {}
        for character, raw_entries in raw_history.items():
            if not isinstance(character, str) or not character:
                raise ValueError("ActClearRates character key must be a nonempty string")
            if not isinstance(raw_entries, list):
                raise ValueError(f"ActClearRates history for {character!r} must be a list")
            entries: list[tuple[bool, bool, bool]] = []
            for item in raw_entries[-raw_window:]:
                if not isinstance(item, list) or len(item) != 3:
                    raise ValueError(
                        f"ActClearRates entry for {character!r} must be a 3-element bool list"
                    )
                a1, a2, v = item
                if not (isinstance(a1, bool) and isinstance(a2, bool) and isinstance(v, bool)):
                    raise ValueError(
                        f"ActClearRates entry for {character!r} must be a 3-element bool list"
                    )
                entries.append((a1, a2, v))
            parsed[character] = tuple(entries)
        return cls(window=raw_window, history=tuple(sorted(parsed.items())))


@dataclass(frozen=True, slots=True)
class ValueWeights:
    boss: tuple[float, float, float]
    floor: tuple[float, float, float]
    floor_scale: float = 0.15


def adaptive_value_weights(
    r1: float,
    r2: float,
    r3: float,
    *,
    floor_anneal_threshold: float = 0.45,
    floor_scale: float = 0.15,
    r3_mature_cap: float = 0.50,
) -> ValueWeights:
    """Anneal per-act floor fallback weights and interpolate boss weights from cold to mature."""
    if floor_anneal_threshold > 0.0:
        u0 = max(0.0, 1.0 - r1 / floor_anneal_threshold)
        u1 = max(0.0, 1.0 - r2 / floor_anneal_threshold)
        u2 = max(0.0, 1.0 - r3 / floor_anneal_threshold)
    else:
        u0 = u1 = u2 = 0.0
    t = min(max(r3 / r3_mature_cap, 0.0), 1.0) if r3_mature_cap > 0.0 else 1.0
    cold = (0.25, 0.30, 0.45)
    mature = (0.02, 0.03, 0.95)
    boss = (
        cold[0] + t * (mature[0] - cold[0]),
        cold[1] + t * (mature[1] - cold[1]),
        cold[2] + t * (mature[2] - cold[2]),
    )
    return ValueWeights(boss=boss, floor=(u0, u1, u2), floor_scale=floor_scale)


def conditional_to_marginal(
    q1: float, q2: float, q3: float, act: int,
) -> tuple[float, float, float]:
    """Convert conditional boss-clear probabilities into monotonic marginal probabilities."""
    p1 = 1.0 if act >= 1 else q1
    p2 = 1.0 if act >= 2 else p1 * q2
    p3 = p2 * q3
    return (p1, p2, p3)


def conditional_to_marginal_numpy(
    q_probs: NDArray[np.floating],
    acts: NDArray[np.integer],
) -> NDArray[np.float64]:
    """Vectorized NumPy conversion from conditional (..., 3) probs to monotonic marginals."""
    q = np.asarray(q_probs, dtype=np.float64)
    a = np.asarray(acts)
    p = np.empty(q.shape, dtype=np.float64)
    p1 = np.where(a >= 1, 1.0, q[..., 0])
    p2 = np.where(a >= 2, 1.0, p1 * q[..., 1])
    p3 = p2 * q[..., 2]
    p[..., 0] = p1
    p[..., 1] = p2
    p[..., 2] = p3
    return p


def conditional_to_marginal_torch(q_probs: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
    """Vectorized, differentiable conversion from conditional (..., 3) probs to marginals."""
    q1 = q_probs[..., 0]
    q2 = q_probs[..., 1]
    q3 = q_probs[..., 2]
    ones = torch.ones_like(q1)
    p1 = torch.where(acts >= 1, ones, q1)
    p2 = torch.where(acts >= 2, ones, p1 * q2)
    p3 = p2 * q3
    return torch.stack((p1, p2, p3), dim=-1)


def state_value(
    p: tuple[float, float, float],
    act: int,
    act_floor_fraction: float,
    weights: ValueWeights,
) -> float:
    """Scalar state value strictly isomorphic to terminal_return."""
    f_est = (
        1.0 if act > 0 else (act_floor_fraction + (1.0 - act_floor_fraction) * p[0] if act == 0 else p[0]),
        1.0 if act > 1 else (act_floor_fraction + (1.0 - act_floor_fraction) * p[1] if act == 1 else p[1]),
        1.0 if act > 2 else (act_floor_fraction + (1.0 - act_floor_fraction) * p[2] if act == 2 else p[2]),
    )
    w = weights.boss
    u = weights.floor
    boss_term = w[0] * p[0] + w[1] * p[1] + w[2] * p[2]
    floor_term = u[0] * f_est[0] + u[1] * f_est[1] + u[2] * f_est[2]
    den = 1.0 + weights.floor_scale * (u[0] + u[1] + u[2])
    return (boss_term + weights.floor_scale * floor_term) / den


def state_value_numpy(
    q_probs: NDArray[np.floating],
    acts: NDArray[np.integer],
    act_floor_fractions: NDArray[np.floating],
    weights: ValueWeights,
) -> NDArray[np.float64]:
    """Vectorized NumPy state value matching conditional_to_marginal + state_value."""
    p = conditional_to_marginal_numpy(q_probs, acts)
    a = np.asarray(acts)
    frac = np.asarray(act_floor_fractions, dtype=np.float64)
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    one_minus_frac = 1.0 - frac
    f0 = np.where(a > 0, 1.0, np.where(a == 0, frac + one_minus_frac * p0, p0))
    f1 = np.where(a > 1, 1.0, np.where(a == 1, frac + one_minus_frac * p1, p1))
    f2 = np.where(a > 2, 1.0, np.where(a == 2, frac + one_minus_frac * p2, p2))
    w = weights.boss
    u = weights.floor
    boss_term = w[0] * p0 + w[1] * p1 + w[2] * p2
    floor_term = u[0] * f0 + u[1] * f1 + u[2] * f2
    den = 1.0 + weights.floor_scale * (u[0] + u[1] + u[2])
    return (boss_term + weights.floor_scale * floor_term) / den


def state_value_torch(
    q_probs: torch.Tensor,
    acts: torch.Tensor,
    act_floor_fractions: torch.Tensor,
    boss_weights: torch.Tensor,
    floor_weights: torch.Tensor,
    floor_scale: float = 0.15,
) -> torch.Tensor:
    """Vectorized state value strictly differentiable through q_probs."""
    p = conditional_to_marginal_torch(q_probs, acts)
    act_idx = torch.arange(3, device=q_probs.device, dtype=acts.dtype)
    acts_exp = acts.unsqueeze(-1)
    frac_exp = act_floor_fractions.unsqueeze(-1).to(dtype=p.dtype)
    f_current = frac_exp + (1.0 - frac_exp) * p
    f_est = torch.where(
        act_idx < acts_exp,
        torch.ones_like(p),
        torch.where(act_idx == acts_exp, f_current, p),
    )
    bw = boss_weights.to(dtype=p.dtype)
    fw = floor_weights.to(dtype=p.dtype)
    num = (bw * p).sum(dim=-1) + floor_scale * (fw * f_est).sum(dim=-1)
    den = 1.0 + floor_scale * fw.sum(dim=-1)
    return num / den


def terminal_return(
    boss_cleared: tuple[bool, bool, bool],
    final_floor_fractions: tuple[float, float, float],
    decisions: int,
    decision_budget: int,
    weights: ValueWeights,
    *,
    efficiency_penalty: float = 0.03,
) -> float:
    """Terminal trajectory return isomorphic to state_value with optional efficiency factor."""
    w = weights.boss
    u = weights.floor
    boss_term = (
        w[0] * float(boss_cleared[0])
        + w[1] * float(boss_cleared[1])
        + w[2] * float(boss_cleared[2])
    )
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


def macro_step_gae_targets(
    steps: Sequence[CriticCreditStep],
    q_frozen: Sequence[tuple[float, float, float]],
    boss_cleared: tuple[bool, bool, bool],
    *,
    critic_lambda: float = 0.92,
) -> tuple[tuple[tuple[float, float, float], ...], tuple[tuple[bool, bool, bool], ...]]:
    """Macro-step TD(lambda) soft targets over between-combat steps and per-head active masks."""
    count = len(steps)
    if len(q_frozen) != count:
        raise ValueError("Expected one frozen Critic prediction tuple per settled step")
    masks: tuple[tuple[bool, bool, bool], ...] = tuple(
        (step.act == 0, step.act <= 1 and boss_cleared[0], boss_cleared[1])
        for step in steps
    )
    per_head: list[list[float]] = [[0.0] * count for _ in range(3)]
    for head in range(3):
        outcome = float(boss_cleared[head])
        next_target = outcome
        next_macro_q: float | None = None
        for i in reversed(range(count)):
            if not steps[i].in_combat and masks[i][head]:
                if next_macro_q is None:
                    target = outcome
                else:
                    target = (1.0 - critic_lambda) * next_macro_q + critic_lambda * next_target
                target = min(max(target, 0.0), 1.0)
                per_head[head][i] = target
                next_target = target
                next_macro_q = q_frozen[i][head]
            else:
                per_head[head][i] = min(max(next_target, 0.0), 1.0)
    targets = tuple((per_head[0][i], per_head[1][i], per_head[2][i]) for i in range(count))
    return targets, masks


def macro_step_gae_targets_numpy(
    acts: NDArray[np.integer],
    in_combat: NDArray[np.bool_],
    q_frozen: NDArray[np.floating],
    boss_cleared: tuple[bool, bool, bool],
    *,
    critic_lambda: float = 0.92,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized NumPy macro-step TD(lambda) targets and per-head active masks."""
    count = int(acts.shape[0])
    if q_frozen.ndim != 2 or q_frozen.shape != (count, 3):
        raise ValueError("Expected one frozen Critic prediction tuple per settled step")
    if in_combat.shape != (count,):
        raise ValueError("Expected in_combat mask to match settled step count")
    if count == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.bool_)

    masks = np.empty((count, 3), dtype=np.bool_)
    masks[:, 0] = acts == 0
    masks[:, 1] = (acts <= 1) & bool(boss_cleared[0])
    masks[:, 2] = bool(boss_cleared[1])

    targets = np.empty((count, 3), dtype=np.float64)
    not_combat = ~in_combat
    q = np.asarray(q_frozen, dtype=np.float64)
    one_minus_lambda = 1.0 - critic_lambda
    for head in range(3):
        outcome = float(boss_cleared[head])
        if critic_lambda == 1.0:
            targets[:, head] = outcome
            continue
        active_idx = np.flatnonzero(not_combat & masks[:, head])
        k = int(active_idx.size)
        if k == 0:
            targets[:, head] = outcome
            continue
        vals = np.empty(k + 1, dtype=np.float64)
        vals[k] = outcome
        vals[k - 1] = outcome
        if k > 1:
            q_col = q[active_idx, head]
            next_t = outcome
            for j in range(k - 2, -1, -1):
                t = one_minus_lambda * float(q_col[j + 1]) + critic_lambda * next_t
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                vals[j] = t
                next_t = t
        repeats = np.empty(k + 1, dtype=np.intp)
        repeats[0] = int(active_idx[0]) + 1
        if k > 1:
            repeats[1:k] = np.diff(active_idx)
        repeats[k] = count - 1 - int(active_idx[k - 1])
        targets[:, head] = np.repeat(vals, repeats)
    return targets, masks


def between_combat_beta_for_score(
    score_before: float,
    progress_betas: tuple[float, float, float, float],
) -> float:
    """Look up the between-combat causal baseline weight beta by progress bucket."""
    if score_before < 0.05:
        return progress_betas[0]
    if score_before < 0.15:
        return progress_betas[1]
    if score_before < 0.50:
        return progress_betas[2]
    return progress_betas[3]


def policy_advantages_v2(
    steps: Sequence[CriticCreditStep],
    v_frozen: Sequence[float],
    *,
    terminal_y: float,
    rloo_advantage: float,
    combat_lambda: float = 0.95,
    progress_betas: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> tuple[float, ...]:
    """Dual-timescale Actor advantages: single-battle combat GAE and causal-residual between-combat credit."""
    count = len(steps)
    if len(v_frozen) != count:
        raise ValueError("Expected one frozen Critic value per settled step")
    if count == 0:
        return ()
    mean_other_y = terminal_y - rloo_advantage
    v0 = v_frozen[0]
    advantages = [0.0] * count
    for i in reversed(range(count)):
        step = steps[i]
        if step.in_combat:
            next_v = terminal_y if i + 1 == count else v_frozen[i + 1]
            adv = next_v - v_frozen[i]
            if i + 1 < count and steps[i + 1].in_combat and steps[i + 1].battle == step.battle:
                adv += combat_lambda * advantages[i + 1]
            advantages[i] = adv
        else:
            beta = between_combat_beta_for_score(step.score_before, progress_betas)
            advantages[i] = (terminal_y - v_frozen[i]) - beta * (mean_other_y - v0)
    return tuple(advantages)


def policy_advantages_v2_numpy(
    score_before: NDArray[np.floating],
    in_combat: NDArray[np.bool_],
    battle: NDArray[np.integer],
    v_frozen: NDArray[np.floating],
    *,
    terminal_y: float,
    rloo_advantage: float,
    combat_lambda: float = 0.95,
    progress_betas: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> NDArray[np.float64]:
    """Vectorized dual-timescale Actor advantages matching policy_advantages_v2."""
    count = int(score_before.shape[0])
    if v_frozen.shape != (count,) or in_combat.shape != (count,) or battle.shape != (count,):
        raise ValueError("Expected one frozen Critic value per settled step")
    if count == 0:
        return np.empty(0, dtype=np.float64)

    v = np.asarray(v_frozen, dtype=np.float64)
    mean_other_y = terminal_y - rloo_advantage
    v0 = float(v[0])

    betas_table = np.asarray(progress_betas, dtype=np.float64)
    buckets = np.searchsorted(_PROGRESS_EDGES, score_before, side="right")
    between_adv = (terminal_y - v) - betas_table[buckets] * (mean_other_y - v0)

    if not bool(in_combat.any()):
        return between_adv

    next_v = np.empty(count, dtype=np.float64)
    if count > 1:
        next_v[:-1] = v[1:]
    next_v[-1] = terminal_y
    combat_adv = next_v - v

    if combat_lambda > 0.0 and count > 1:
        cont = in_combat[:-1] & in_combat[1:] & (battle[:-1] == battle[1:])
        if bool(cont.any()):
            w = np.zeros(count, dtype=np.float64)
            w[:-1] = np.where(cont, combat_lambda, 0.0)
            stride = 1
            while stride < count:
                w_left = w[:-stride]
                combat_adv[:-stride] = combat_adv[:-stride] + w_left * combat_adv[stride:]
                w_next = w_left * w[stride:]
                w[:-stride] = w_next
                if not bool(w_next.any()):
                    break
                stride <<= 1

    if bool(in_combat.all()):
        return combat_adv
    return np.where(in_combat, combat_adv, between_adv)

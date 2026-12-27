"""Full-run Monte Carlo targets, macro-step GAE, and dual-timescale credit for Route B."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import attrgetter

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.json_types import JSONObject

PROGRESS_BUCKET_EDGES: tuple[float, float, float] = (0.05, 0.15, 0.50)
PROGRESS_BUCKET_LABELS: tuple[str, str, str, str] = ("0-5%", "5-15%", "15-50%", "50%+")
_PROGRESS_EDGES = np.array(PROGRESS_BUCKET_EDGES, dtype=np.float64)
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
    """Per-(character, ascension) rolling window of (cleared_act1, cleared_act2, victory) outcomes."""

    window: int = 128
    history: tuple[tuple[tuple[str, int], tuple[tuple[bool, bool, bool], ...]], ...] = ()

    @classmethod
    def initial(cls, *, window: int = 128) -> ActClearRates:
        if window <= 0:
            raise ValueError("ActClearRates window must be positive")
        return cls(window=window, history=())

    def rates(self, character: str, ascension: int = 0) -> tuple[float, float, float]:
        target = (character, ascension)
        for key, entries in self.history:
            if key == target:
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
        ascension: int = 0,
        *,
        cleared_act1: bool,
        cleared_act2: bool,
        victory: bool,
    ) -> ActClearRates:
        if isinstance(ascension, bool) or not isinstance(ascension, int) or ascension < 0:
            raise ValueError("ActClearRates ascension must be a non-negative integer")
        key = (character, ascension)
        table = dict(self.history)
        prev = table.get(key, ())
        updated = (*prev, (bool(cleared_act1), bool(cleared_act2), bool(victory)))[-self.window :]
        table[key] = updated
        return ActClearRates(
            window=self.window,
            history=tuple(sorted(table.items())),
        )

    def to_json(self) -> JSONObject:
        return {
            "window": self.window,
            "history": {
                f"{character}:{ascension}": [[a1, a2, v] for a1, a2, v in entries]
                for (character, ascension), entries in self.history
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
        parsed: dict[tuple[str, int], tuple[tuple[bool, bool, bool], ...]] = {}
        for raw_key, raw_entries in raw_history.items():
            if not isinstance(raw_key, str) or ":" not in raw_key:
                raise ValueError(f"ActClearRates key must be '<character>:<ascension>', got {raw_key!r}")
            character, _, raw_asc = raw_key.rpartition(":")
            if not character or not raw_asc.isascii() or not raw_asc.isdigit():
                raise ValueError(f"ActClearRates key must be '<character>:<ascension>', got {raw_key!r}")
            key = (character, int(raw_asc))
            if not isinstance(raw_entries, list):
                raise ValueError(f"ActClearRates history for {raw_key!r} must be a list")
            entries: list[tuple[bool, bool, bool]] = []
            for item in raw_entries[-raw_window:]:
                if not isinstance(item, list) or len(item) != 3:
                    raise ValueError(
                        f"ActClearRates entry for {raw_key!r} must be a 3-element bool list"
                    )
                a1, a2, v = item
                if not (isinstance(a1, bool) and isinstance(a2, bool) and isinstance(v, bool)):
                    raise ValueError(
                        f"ActClearRates entry for {raw_key!r} must be a 3-element bool list"
                    )
                entries.append((a1, a2, v))
            parsed[key] = tuple(entries)
        return cls(window=raw_window, history=tuple(sorted(parsed.items())))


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
    """Stationary milestone value weights for 3-head (A0-A9) or 4-head (A10 dual boss)."""
    if pure_victory:
        boss: tuple[float, float, float] | tuple[float, float, float, float] = (
            (0.0, 0.0, 0.0, 1.0) if dual_boss else (0.0, 0.0, 1.0)
        )
        return ValueWeights(boss=boss, floor=(0.0, 0.0, 0.0), floor_scale=0.0)
    boss = (0.03, 0.07, 0.18, 0.72) if dual_boss else (0.03, 0.07, 0.90)
    return ValueWeights(boss=boss, floor=(1.0, 1.0, 1.0), floor_scale=0.02)


def _boss_weights_for_heads(
    boss_weights: tuple[float, ...],
    num_heads: int,
) -> tuple[float, ...]:
    if len(boss_weights) == num_heads:
        return boss_weights
    if len(boss_weights) == 3 and num_heads == 4:
        return (boss_weights[0], boss_weights[1], 0.0, boss_weights[2])
    if len(boss_weights) == 4 and num_heads == 3:
        return (boss_weights[0], boss_weights[1], boss_weights[2] + boss_weights[3])
    raise ValueError(f"Unsupported boss weights length {len(boss_weights)} for {num_heads} heads")


def _normalize_boss_cleared(
    boss_cleared: tuple[bool, bool, bool] | tuple[bool, bool, bool, bool],
    num_heads: int,
) -> tuple[bool, ...]:
    if len(boss_cleared) not in (3, 4):
        raise ValueError(f"boss_cleared must have length 3 or 4, got {len(boss_cleared)}")
    if len(boss_cleared) == num_heads:
        return boss_cleared
    if len(boss_cleared) == 3 and num_heads == 4:
        return (boss_cleared[0], boss_cleared[1], boss_cleared[2], boss_cleared[2])
    if len(boss_cleared) == 4 and num_heads == 3:
        return (boss_cleared[0], boss_cleared[1], boss_cleared[3])
    raise ValueError(f"Unsupported boss_cleared length {len(boss_cleared)} for {num_heads} heads")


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


def conditional_to_marginal_numpy(
    q_probs: NDArray[np.floating],
    acts: NDArray[np.integer],
    *,
    dual_boss: bool | NDArray[np.bool_] = True,
) -> NDArray[np.float64]:
    """Vectorized NumPy conversion from conditional (..., 3 or 4) probs to monotonic marginals."""
    q = np.asarray(q_probs, dtype=np.float64)
    num_heads = int(q.shape[-1])
    if num_heads not in (3, 4):
        raise ValueError(f"Expected 3 or 4 conditional probability heads, got {num_heads}")
    a = np.asarray(acts)
    p = np.empty(q.shape, dtype=np.float64)
    p1 = np.where(a >= 1, 1.0, q[..., 0])
    p2 = np.where(a >= 2, 1.0, p1 * q[..., 1])
    p3 = np.where(a >= 3, 1.0, p2 * q[..., 2])
    p[..., 0] = p1
    p[..., 1] = p2
    p[..., 2] = p3
    if num_heads == 4:
        p[..., 3] = np.where(dual_boss, p3 * q[..., 3], p3)
    return p


def conditional_to_marginal_torch(
    q_probs: torch.Tensor,
    acts: torch.Tensor,
    *,
    dual_boss: bool | torch.Tensor = True,
) -> torch.Tensor:
    """Vectorized, differentiable conversion from conditional (..., 3 or 4) probs to marginals."""
    num_heads = int(q_probs.shape[-1])
    if num_heads not in (3, 4):
        raise ValueError(f"Expected 3 or 4 conditional probability heads, got {num_heads}")
    q1 = q_probs[..., 0]
    q2 = q_probs[..., 1]
    q3 = q_probs[..., 2]
    ones = torch.ones_like(q1)
    p1 = torch.where(acts >= 1, ones, q1)
    p2 = torch.where(acts >= 2, ones, p1 * q2)
    p3 = torch.where(acts >= 3, ones, p2 * q3)
    if num_heads == 3:
        return torch.stack((p1, p2, p3), dim=-1)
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
    """Vectorized NumPy state value strictly isomorphic to terminal_return."""
    q = np.asarray(q_probs, dtype=np.float64)
    num_heads = int(q.shape[-1])
    effective_dual: bool | NDArray[np.bool_] = (
        (len(weights.boss) == 4) if dual_boss is None else dual_boss
    )
    p = conditional_to_marginal_numpy(q, acts, dual_boss=effective_dual)
    a = np.asarray(acts)
    frac = np.asarray(act_floor_fractions, dtype=np.float64)
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    one_minus_frac = 1.0 - frac
    f0 = np.where(a > 0, 1.0, np.where(a == 0, frac + one_minus_frac * p0, p0))
    f1 = np.where(a > 1, 1.0, np.where(a == 1, frac + one_minus_frac * p1, p1))
    f2 = np.where(a > 2, 1.0, np.where(a == 2, frac + one_minus_frac * p2, p2))
    w = _boss_weights_for_heads(weights.boss, num_heads)
    u = weights.floor
    boss_term = w[0] * p0 + w[1] * p1 + w[2] * p2
    if num_heads == 4:
        boss_term = boss_term + w[3] * p[..., 3]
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
    """Vectorized state value strictly differentiable through q_probs (3 or 4 heads)."""
    num_heads = int(q_probs.shape[-1])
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
    if bw.shape[-1] == 3 and num_heads == 4:
        zeros = torch.zeros_like(bw[..., :1])
        bw = torch.cat((bw[..., :2], zeros, bw[..., 2:3]), dim=-1)
    elif bw.shape[-1] == 4 and num_heads == 3:
        bw = torch.cat((bw[..., :2], bw[..., 2:3] + bw[..., 3:4]), dim=-1)
    elif bw.shape[-1] != num_heads:
        raise ValueError(f"Unsupported boss_weights last dim {bw.shape[-1]} for {num_heads} heads")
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
    n_boss = len(boss_cleared)
    if n_boss not in (3, 4):
        raise ValueError(f"boss_cleared must have length 3 or 4, got {n_boss}")
    w = _boss_weights_for_heads(weights.boss, n_boss)
    u = weights.floor
    boss_term = sum(wi * float(bi) for wi, bi in zip(w, boss_cleared, strict=True))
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
    """Vectorized NumPy macro-step TD(lambda) targets and per-head active masks (3 or 4 heads)."""
    count = int(acts.shape[0])
    if q_frozen.ndim != 2 or q_frozen.shape[0] != count or q_frozen.shape[1] not in (3, 4):
        raise ValueError("Expected one frozen Critic prediction tuple per settled step")
    num_heads = int(q_frozen.shape[1])
    if in_combat.shape != (count,):
        raise ValueError("Expected in_combat mask to match settled step count")
    outcomes = _normalize_boss_cleared(boss_cleared, num_heads)
    if count == 0:
        return np.empty((0, num_heads), dtype=np.float64), np.empty((0, num_heads), dtype=np.bool_)

    is_dual = (len(boss_cleared) == 4) if dual_boss is None else bool(dual_boss)
    masks = np.empty((count, num_heads), dtype=np.bool_)
    masks[:, 0] = acts == 0
    masks[:, 1] = (acts <= 1) & bool(outcomes[0])
    masks[:, 2] = (acts <= 2) & bool(outcomes[1])
    if num_heads == 4:
        masks[:, 3] = bool(outcomes[2]) & is_dual

    targets = np.empty((count, num_heads), dtype=np.float64)
    not_combat = ~in_combat
    q = np.asarray(q_frozen, dtype=np.float64)
    one_minus_lambda = 1.0 - critic_lambda
    for head in range(num_heads):
        outcome = float(outcomes[head])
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


def policy_advantages_v2_numpy(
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
) -> NDArray[np.float64]:
    """Vectorized dual-timescale Actor advantages: single-battle combat GAE blended with causal-residual MC credit."""
    count = int(score_before.shape[0])
    if v_frozen.shape != (count,) or in_combat.shape != (count,) or battle.shape != (count,):
        raise ValueError("Expected one frozen Critic value per settled step")
    if not np.isfinite(combat_terminal_mix) or not (0.0 <= combat_terminal_mix <= 1.0):
        raise ValueError("combat_terminal_mix must be finite and in [0, 1]")
    if count == 0:
        return np.empty(0, dtype=np.float64)

    v = np.asarray(v_frozen, dtype=np.float64)
    mean_other_y = terminal_y - rloo_advantage
    v0 = float(v[0])

    betas_table = np.asarray(progress_betas, dtype=np.float64)
    buckets = np.searchsorted(_PROGRESS_EDGES, score_before, side="right")
    between_adv = (terminal_y - v) - betas_table[buckets] * (mean_other_y - v0)

    if combat_terminal_mix == 1.0 or not bool(in_combat.any()):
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

    if combat_terminal_mix > 0.0:
        combat_adv = (1.0 - combat_terminal_mix) * combat_adv + combat_terminal_mix * between_adv

    if bool(in_combat.all()):
        return combat_adv
    return np.where(in_combat, combat_adv, between_adv)

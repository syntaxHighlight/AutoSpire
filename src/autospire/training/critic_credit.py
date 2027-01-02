"""Dual-timescale SMDP + continuous GAE and victory-dominant / conservative PBRS rewards."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from autospire.config import RewardConfig


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0
    floor_delta: int = 0
    act1_boss_delta: int = 0
    act2_boss_delta: int = 0
    act3_first_boss_delta: int = 0
    floors_so_far: int = 0
    hp_fraction: float = 1.0


@dataclass(frozen=True, slots=True)
class CreditStepArrays:
    """Compact columnar NumPy view of an episode's per-step credit and auxiliary data."""

    in_combat: NDArray[np.bool_]
    battle: NDArray[np.int32]
    floor_delta: NDArray[np.int32]
    act1_boss_delta: NDArray[np.int32]
    act2_boss_delta: NDArray[np.int32]
    act3_first_boss_delta: NDArray[np.int32]
    floors_so_far: NDArray[np.int32]
    hp_fraction: NDArray[np.float32]

    def __len__(self) -> int:
        return int(self.in_combat.shape[0])

    def __getitem__(self, index: int) -> CriticCreditStep:
        return CriticCreditStep(
            in_combat=bool(self.in_combat[index]),
            battle=int(self.battle[index]),
            floor_delta=int(self.floor_delta[index]),
            act1_boss_delta=int(self.act1_boss_delta[index]),
            act2_boss_delta=int(self.act2_boss_delta[index]),
            act3_first_boss_delta=int(self.act3_first_boss_delta[index]),
            floors_so_far=int(self.floors_so_far[index]),
            hp_fraction=float(self.hp_fraction[index]),
        )

    def __iter__(self) -> Iterator[CriticCreditStep]:
        for i in range(len(self)):
            yield self[i]


type CreditStepInput = CreditStepArrays | Sequence[CriticCreditStep]


def ensure_credit_step_arrays(steps: CreditStepInput) -> CreditStepArrays:
    """Return an existing columnar CreditStepArrays or materialize one from step records."""
    if isinstance(steps, CreditStepArrays):
        return steps
    return extract_credit_step_arrays(steps)


def extract_credit_step_arrays(steps: CreditStepInput) -> CreditStepArrays:
    """Materialize columnar arrays once per prepared episode."""
    if isinstance(steps, CreditStepArrays):
        return steps
    n = len(steps)
    in_combat = np.empty(n, dtype=np.bool_)
    battle = np.empty(n, dtype=np.int32)
    floor_delta = np.empty(n, dtype=np.int32)
    act1_boss_delta = np.empty(n, dtype=np.int32)
    act2_boss_delta = np.empty(n, dtype=np.int32)
    act3_first_boss_delta = np.empty(n, dtype=np.int32)
    floors_so_far = np.empty(n, dtype=np.int32)
    hp_fraction = np.empty(n, dtype=np.float32)
    for i, step in enumerate(steps):
        in_combat[i] = step.in_combat
        battle[i] = step.battle
        floor_delta[i] = step.floor_delta
        act1_boss_delta[i] = step.act1_boss_delta
        act2_boss_delta[i] = step.act2_boss_delta
        act3_first_boss_delta[i] = step.act3_first_boss_delta
        floors_so_far[i] = step.floors_so_far
        hp_fraction[i] = step.hp_fraction
    return CreditStepArrays(
        in_combat=in_combat,
        battle=battle,
        floor_delta=floor_delta,
        act1_boss_delta=act1_boss_delta,
        act2_boss_delta=act2_boss_delta,
        act3_first_boss_delta=act3_first_boss_delta,
        floors_so_far=floors_so_far,
        hp_fraction=hp_fraction,
    )


def step_milestone_rewards_numpy(
    arrays: CreditStepArrays,
    *,
    victory: bool,
    ascension: int,
    config: RewardConfig,
    gamma: float = 1.0,
    progress_scale_override: float | None = None,
) -> NDArray[np.float64]:
    """Compute victory-dominant rewards with optional milestone shaping or conservative PBRS."""
    n = len(arrays)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    progress = (
        arrays.floor_delta.astype(np.float64) * config.floor_reward
        + arrays.act1_boss_delta.astype(np.float64) * config.act1_boss_reward
        + arrays.act2_boss_delta.astype(np.float64) * config.act2_boss_reward
    )
    if ascension == 10:
        # On A10 there are two consecutive Act-3 bosses; credit the first separately from final victory.
        progress = progress + arrays.act3_first_boss_delta.astype(np.float64) * config.act3_first_boss_reward
    scale = config.progress_scale if progress_scale_override is None else float(progress_scale_override)
    progress = progress * scale
    if config.withhold_progress_until_win:
        rewards = np.zeros(n, dtype=np.float64)
        if victory:
            rewards[-1] = float(progress.sum()) + config.victory_reward
    else:
        rewards = progress
        if victory:
            rewards[-1] += config.victory_reward
    if config.pbrs_scale > 0.0:
        # Conservative Potential-Based Reward Shaping (Ng et al., 1999):
        # Phi(s_t) reflects progress BEFORE step t; Phi(s_terminal) = 0 strictly on win OR death,
        # so telescoping sum over any complete episode equals -Phi(s_0) = 0 at gamma = 1.
        b1_before = np.zeros(n, dtype=np.float64)
        b2_before = np.zeros(n, dtype=np.float64)
        if n > 1:
            b1_before[1:] = np.minimum(1.0, np.cumsum(arrays.act1_boss_delta[:-1], dtype=np.float64))
            b2_before[1:] = np.minimum(1.0, np.cumsum(arrays.act2_boss_delta[:-1], dtype=np.float64))
        phi = config.pbrs_scale * (
            np.clip(arrays.floors_so_far.astype(np.float64) / 50.0, 0.0, 1.0)
            + 0.15 * b1_before
            + 0.35 * b2_before
        )
        phi_next = np.zeros(n, dtype=np.float64)
        if n > 1:
            phi_next[:-1] = phi[1:]
        rewards = rewards + (gamma * phi_next - phi)
    return rewards


def combat_exit_hp_targets_numpy(
    arrays: CreditStepArrays,
    *,
    victory: bool,
) -> NDArray[np.float32]:
    """Compute per-step combat_exit_hp_fraction Critic auxiliary targets."""
    n = len(arrays)
    if n == 0:
        return np.empty(0, dtype=np.float32)
    exit_hp = np.zeros(n, dtype=np.float32)
    cur_exit = 0.0
    in_c = arrays.in_combat
    bat = arrays.battle
    hp = arrays.hp_fraction
    for t in range(n - 1, -1, -1):
        if not in_c[t]:
            cur_exit = 0.0
            continue
        if t == n - 1:
            cur_exit = float(hp[t]) if victory else 0.0
        elif (not in_c[t + 1]) or (bat[t + 1] != bat[t]):
            cur_exit = float(hp[t])
        exit_hp[t] = cur_exit
    return np.clip(exit_hp, 0.0, 1.0)


def continuous_gae_numpy(
    rewards: NDArray[np.floating],
    v_frozen: NDArray[np.floating],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.99,
    monte_carlo_mix: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Unified single-scale cross-battle GAE and λ-return targets R_t = A_gae_t + V_t."""
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(v_frozen, dtype=np.float64)
    if v.ndim != 1 or r.shape != v.shape:
        raise ValueError("Expected one reward and one frozen Critic value per settled step")
    n = int(v.shape[0])
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty

    deltas = np.empty(n, dtype=np.float64)
    if n > 1:
        deltas[:-1] = r[:-1] + gamma * v[1:] - v[:-1]
    deltas[-1] = r[-1] - v[-1]

    gae = np.empty(n, dtype=np.float64)
    running = 0.0
    gl = gamma * gae_lambda
    for t in range(n - 1, -1, -1):
        running = float(deltas[t]) + gl * running
        gae[t] = running

    lambda_returns = gae + v
    if monte_carlo_mix > 0.0:
        mc_returns = np.empty(n, dtype=np.float64)
        g = 0.0
        for t in range(n - 1, -1, -1):
            g = float(r[t]) + gamma * g
            mc_returns[t] = g
        advantages = (1.0 - monte_carlo_mix) * gae + monte_carlo_mix * (mc_returns - v)
    else:
        advantages = gae
    return advantages, lambda_returns


def dual_timescale_gae_numpy(
    rewards: NDArray[np.floating],
    v_micro: NDArray[np.floating],
    v_macro: NDArray[np.floating],
    in_combat: NDArray[np.bool_],
    *,
    macro_rewards: NDArray[np.floating] | None = None,
    gamma: float = 1.0,
    combat_lambda: float = 0.99,
    macro_lambda: float = 0.97,
    combat_mc_mix: float = 0.0,
    strategic_mc_mix: float = 0.15,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """V7 Dual-Timescale SMDP + Micro-Combat GAE with optional separate strategic rewards.

    - Micro chain: continuous cross-battle GAE over every step using v_micro and combat_lambda
      (never truncated at battle boundaries). Assigned to combat steps.
    - Macro SMDP chain: subsequence of strategic (non-combat) decision nodes t_0 < ... < t_{M-1},
      accumulating exact discounted interval rewards R_j = sum_{k=t_j}^{t_{j+1}-1} gamma^{k-t_j} r^M_k
      and recurring A_j^M = delta_j^M + gamma^{Delta_j} * macro_lambda * A_{j+1}^M with optional
      terminal MC blending. Assigned to strategic steps.

    Returns (combined_advantages, micro_lambda_returns, macro_lambda_returns).
    """
    r = np.asarray(rewards, dtype=np.float64)
    r_macro = r if macro_rewards is None else np.asarray(macro_rewards, dtype=np.float64)
    vm = np.asarray(v_micro, dtype=np.float64)
    vM = np.asarray(v_macro, dtype=np.float64)
    combat = np.asarray(in_combat, dtype=np.bool_)
    if vm.ndim != 1 or r.shape != vm.shape or r_macro.shape != vm.shape or vM.shape != vm.shape or combat.shape != vm.shape:
        raise ValueError("Expected aligned 1D arrays for rewards, v_micro, v_macro, and in_combat")
    n = int(vm.shape[0])
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    micro_adv, micro_returns = continuous_gae_numpy(
        r, vm, gamma=gamma, gae_lambda=combat_lambda, monte_carlo_mix=combat_mc_mix,
    )
    advantages = micro_adv.copy()
    macro_returns = micro_returns.copy()

    strat_idx = np.flatnonzero(~combat)
    m = int(strat_idx.shape[0])
    if m == 0:
        return advantages, micro_returns, macro_returns

    # Discounted cumulative returns G_t for optional strategic MC mixing.
    mc_returns = np.empty(n, dtype=np.float64)
    g = 0.0
    for t in range(n - 1, -1, -1):
        g = float(r_macro[t]) + gamma * g
        mc_returns[t] = g

    # Compute interval rewards and SMDP TD residuals over strategic nodes t_0 < ... < t_{m-1}.
    deltas_m = np.empty(m, dtype=np.float64)
    gammas_m = np.ones(m, dtype=np.float64)
    for j in range(m):
        start = int(strat_idx[j])
        end = int(strat_idx[j + 1]) if j + 1 < m else n
        interval_r = 0.0
        disc = 1.0
        for k in range(start, end):
            interval_r += disc * float(r_macro[k])
            disc *= gamma
        if j + 1 < m:
            gammas_m[j] = disc
            deltas_m[j] = interval_r + disc * float(vM[int(strat_idx[j + 1])]) - float(vM[start])
        else:
            gammas_m[j] = 0.0
            deltas_m[j] = interval_r - float(vM[start])

    macro_gae = np.empty(m, dtype=np.float64)
    running = 0.0
    for j in range(m - 1, -1, -1):
        running = float(deltas_m[j]) + float(gammas_m[j]) * macro_lambda * running
        macro_gae[j] = running

    macro_v_nodes = vM[strat_idx]
    macro_ret_nodes = macro_gae + macro_v_nodes
    if strategic_mc_mix > 0.0:
        strat_adv = (1.0 - strategic_mc_mix) * macro_gae + strategic_mc_mix * (mc_returns[strat_idx] - macro_v_nodes)
    else:
        strat_adv = macro_gae

    advantages[strat_idx] = strat_adv
    macro_returns[strat_idx] = macro_ret_nodes
    return advantages, micro_returns, macro_returns

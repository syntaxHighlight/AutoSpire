"""Unified cross-battle continuous GAE and milestone reward computation."""

from __future__ import annotations

from collections.abc import Sequence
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


def extract_credit_step_arrays(steps: Sequence[CriticCreditStep]) -> CreditStepArrays:
    """Materialize columnar arrays once per prepared episode."""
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
) -> NDArray[np.float64]:
    """Compute victory-dominant per-step milestone shaping rewards (zero HP/relic/upgrade terms)."""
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
    progress = progress * config.progress_scale
    if config.withhold_progress_until_win:
        rewards = np.zeros(n, dtype=np.float64)
        if victory:
            rewards[-1] = float(progress.sum()) + config.victory_reward
        return rewards
    if victory:
        progress[-1] += config.victory_reward
    return progress


def auxiliary_targets_numpy(
    arrays: CreditStepArrays,
    *,
    victory: bool,
    final_floors: int | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute (remaining_floors_norm, combat_exit_hp_fraction) per-step Critic auxiliary targets."""
    n = len(arrays)
    if n == 0:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty
    inferred_final = int(arrays.floors_so_far[-1] + arrays.floor_delta[-1])
    total_floors = inferred_final if final_floors is None else max(final_floors, inferred_final)
    rem_floors = np.clip((total_floors - arrays.floors_so_far).astype(np.float32) / 50.0, 0.0, 1.0)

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
    return rem_floors, np.clip(exit_hp, 0.0, 1.0)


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

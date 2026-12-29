"""Single-battle GAE and whole-run leave-one-out credit from frozen win probabilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from operator import attrgetter

import numpy as np
from numpy.typing import NDArray

_GET_IN_COMBAT = attrgetter("in_combat")
_GET_BATTLE = attrgetter("battle")


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0


@dataclass(frozen=True, slots=True)
class CreditStepArrays:
    """Compact columnar NumPy view of an episode's CriticCreditStep sequence."""

    in_combat: NDArray[np.bool_]
    battle: NDArray[np.int32]

    def __len__(self) -> int:
        return int(self.in_combat.shape[0])


def extract_credit_step_arrays(steps: Sequence[CriticCreditStep]) -> CreditStepArrays:
    """Materialize the two columns once per prepared episode."""
    return CreditStepArrays(
        in_combat=np.fromiter(map(_GET_IN_COMBAT, steps), dtype=np.bool_, count=len(steps)),
        battle=np.fromiter(map(_GET_BATTLE, steps), dtype=np.int32, count=len(steps)),
    )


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
    if v_frozen.shape != (count,) or in_combat.shape != (count,) or battle.shape != (count,):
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


def policy_advantages_numpy(
    in_combat: NDArray[np.bool_],
    battle: NDArray[np.integer],
    v_frozen: NDArray[np.floating],
    *,
    terminal_y: float,
    mean_other_y: float,
    combat_lambda: float,
    between_causal_beta: float,
) -> NDArray[np.float64]:
    """Use the opening value for the control variate, never a value after the action."""
    v = np.asarray(v_frozen, dtype=np.float64)
    advantages = combat_gae_numpy(in_combat, battle, v, terminal_y=terminal_y, combat_lambda=combat_lambda)
    if v.size:
        control = between_causal_beta * (mean_other_y - v[0])
        advantages[~in_combat] = terminal_y - v[~in_combat] - control
    return advantages

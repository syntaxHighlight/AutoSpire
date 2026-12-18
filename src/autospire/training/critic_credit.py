"""Full-run Monte Carlo targets and combat-local GAE for Route B."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    score_before: float
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0


def mc_targets(steps: Sequence[CriticCreditStep], score: float) -> tuple[float, ...]:
    """Remaining progress to the true outcome, on the Critic's [0, 1] support."""
    return tuple(min(max(score - step.score_before, 0.0), 1.0) for step in steps)


def policy_advantages(
    steps: Sequence[CriticCreditStep], values: Sequence[float], *, score: float,
    combat_lambda: float, rloo_advantage: float,
) -> tuple[float, ...]:
    """Use leave-one-out credit outside combat and a separate GAE trace per battle.

    Each battle's final delta uses the next decision's total predicted progress,
    or the observed score when the run ends on that step.
    """
    count = len(steps)
    if len(values) != count:
        raise ValueError("Expected one frozen Critic prediction per settled step")
    advantages = [rloo_advantage] * count
    next_prediction = score
    for i in reversed(range(count)):
        step = steps[i]
        prediction = step.score_before + values[i]
        if step.in_combat:
            advantages[i] = next_prediction - prediction
            if i + 1 < count and steps[i + 1].in_combat and steps[i + 1].battle == step.battle:
                advantages[i] += combat_lambda * advantages[i + 1]
        next_prediction = prediction
    return tuple(advantages)

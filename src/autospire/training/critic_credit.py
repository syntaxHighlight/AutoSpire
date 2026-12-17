"""Two-timescale GAE and TD(lambda) targets for one on-policy segment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    score_before: float
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0


@dataclass(frozen=True, slots=True)
class CriticCreditResult:
    advantages: tuple[float, ...]
    value_targets: tuple[float, ...]


def critic_credit_and_targets(
    steps: Sequence[CriticCreditStep], values: Sequence[float], *, score: float,
    combat_lambda: float, between_combat_lambda: float, bootstrap_value: float | None = None,
) -> CriticCreditResult:
    """Use the next decision for combat TD and the next noncombat decision for macro TD.

    At a cut both traces end, but both still bootstrap from the next state's remaining value.
    At a real terminal the remaining value is zero. Neither boundary adds a synthetic step.
    """
    count = len(steps)
    if len(values) != count:
        raise ValueError("Expected one frozen Critic prediction per settled step")
    advantages = [0.0] * count
    targets = [0.0] * count
    boundary = score + (bootstrap_value if bootstrap_value is not None else 0.0)
    next_return = macro_return = boundary
    macro_gae = 0.0
    for i in reversed(range(count)):
        step = steps[i]
        prediction = step.score_before + values[i]
        if step.in_combat:
            advantage = next_return - prediction
            if i + 1 < count and steps[i + 1].in_combat and steps[i + 1].battle == step.battle:
                advantage += combat_lambda * advantages[i + 1]
        else:
            advantage = macro_return - prediction + between_combat_lambda * macro_gae
            macro_return, macro_gae = prediction, advantage
        next_return = prediction
        advantages[i] = advantage
        targets[i] = min(1.0, max(0.0, values[i] + advantage))
    return CriticCreditResult(tuple(advantages), tuple(targets))

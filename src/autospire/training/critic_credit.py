"""Two-timescale policy credit from confirmed run progress and critic values."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

COMBAT_SURVIVAL_SCORE = 10 / 191


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    score_before: float
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0
    # Set on the last sampled decision of a settled battle.
    battle_survived: bool | None = None


def combat_survival_targets(steps: Sequence[CriticCreditStep]) -> tuple[float, ...]:
    """Repeat the battle outcome at each combat decision; other rows are masked."""
    targets = []
    battle = 0
    reward = 0.0
    for step in reversed(steps):
        if step.in_combat:
            if step.battle != battle:
                battle = step.battle
                assert step.battle_survived is not None
                reward = COMBAT_SURVIVAL_SCORE if step.battle_survived else 0.0
            targets.append(reward)
        else:
            targets.append(0.0)
    targets.reverse()
    return tuple(targets)


def critic_advantages(
    steps: Sequence[CriticCreditStep], values: Sequence[float], *, score: float, group_advantage: float,
    combat_lambda: float, between_combat_lambda: float, credit_weight: float,
    combat_credit_weight: float | None = None, between_combat_credit_weight: float | None = None,
) -> tuple[float, ...]:
    """Adjust episode-level RLOO credit with GAE at the two decision rates."""
    count = len(steps)
    assert len(values) == count
    combat_weight = credit_weight if combat_credit_weight is None else combat_credit_weight
    between_weight = credit_weight if between_combat_credit_weight is None else between_combat_credit_weight
    if not count or not (combat_weight or between_weight):
        return (group_advantage,) * count

    spans: list[tuple[int, int]] = []
    start = 0
    for i in range(1, count):
        step, anchor = steps[i], steps[start]
        if step.in_combat != anchor.in_combat or step.battle != anchor.battle:
            spans.append((start, i))
            start = i
    spans.append((start, count))

    advantages = [group_advantage] * count
    first_outer = next((start for start, _ in spans if not steps[start].in_combat), None)
    outer_baseline = (score - steps[first_outer].score_before - values[first_outer]
                      if first_outer is not None else 0.0)
    outer_score, outer_value, outer_gae = score, 0.0, 0.0
    for start, end in reversed(spans):
        anchor = steps[start]
        if anchor.in_combat:
            if combat_weight:
                # RLOO already includes the realized run return. Replace that term in the local correction.
                combat_baseline = score - anchor.score_before - values[start]
                next_score, next_value = (steps[end].score_before, values[end]) if end < count else (score, 0.0)
                combat_gae = 0.0
                for i in range(end - 1, start - 1, -1):
                    before, value = steps[i].score_before, values[i]
                    combat_gae = next_score - before + next_value - value + combat_lambda * combat_gae
                    advantages[i] = group_advantage + combat_weight * (combat_gae - combat_baseline)
                    next_score, next_value = before, value
        elif between_weight:
            before, value = anchor.score_before, values[start]
            outer_gae = outer_score - before + outer_value - value + between_combat_lambda * outer_gae
            credit = group_advantage + between_weight * (outer_gae - outer_baseline)
            advantages[start:end] = [credit] * (end - start)
            outer_score, outer_value = before, value
    return tuple(advantages)

"""Two-timescale policy credit from confirmed run progress and critic values."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    score_before: float
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0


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
    episode_residual = score - steps[0].score_before - values[0]
    outer_score, outer_value, outer_gae = score, 0.0, 0.0
    for span_index in range(len(spans) - 1, -1, -1):
        start, end = spans[span_index]
        anchor = steps[start]
        if anchor.in_combat:
            if combat_weight:
                next_score, next_value = (steps[end].score_before, values[end]) if end < count else (score, 0.0)
                combat_gae = 0.0
                for i in range(end - 1, start - 1, -1):
                    before, value = steps[i].score_before, values[i]
                    combat_gae = next_score - before + next_value - value + combat_lambda * combat_gae
                    advantages[i] = group_advantage + combat_weight * (combat_gae - episode_residual)
                    next_score, next_value = before, value
            if not span_index:
                continue
            previous = steps[spans[span_index - 1][0]]
            if not previous.in_combat and anchor.battle == previous.battle + 1:
                continue
            # If the previous fight had no later noncombat sample, use this
            # battle's opening as the observable outer bootstrap boundary.
        if between_weight:
            before, value = anchor.score_before, values[start]
            outer_gae = outer_score - before + outer_value - value + between_combat_lambda * outer_gae
            if not anchor.in_combat:
                credit = group_advantage + between_weight * (outer_gae - episode_residual)
                advantages[start:end] = [credit] * (end - start)
            outer_score, outer_value = before, value
    return tuple(advantages)

"""Two-timescale per-decision policy credit and TD(lambda) value targets."""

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
    steps: Sequence[CriticCreditStep], values: Sequence[float], *, score: float, group_advantage: float,
    combat_lambda: float, between_combat_lambda: float, credit_weight: float,
    combat_credit_weight: float | None = None, between_combat_credit_weight: float | None = None,
) -> CriticCreditResult:
    """Compute per-decision two-timescale GAE, TD(lambda) value targets, and convex RLOO+GAE advantages."""
    count = len(steps)
    assert len(values) == count
    if not count:
        return CriticCreditResult((), ())
    combat_weight = credit_weight if combat_credit_weight is None else combat_credit_weight
    between_weight = credit_weight if between_combat_credit_weight is None else between_combat_credit_weight

    spans: list[tuple[int, int]] = []
    start = 0
    for i in range(1, count):
        step, anchor = steps[i], steps[start]
        if step.in_combat != anchor.in_combat or step.battle != anchor.battle:
            spans.append((start, i))
            start = i
    spans.append((start, count))

    advantages = [group_advantage] * count
    value_targets = [0.0] * count
    outer_score, outer_value, outer_gae = score, 0.0, 0.0
    for start, end in reversed(spans):
        anchor = steps[start]
        if anchor.in_combat:
            next_score, next_value = (steps[end].score_before, values[end]) if end < count else (score, 0.0)
            combat_gae = 0.0
            for i in range(end - 1, start - 1, -1):
                before, value = steps[i].score_before, values[i]
                combat_gae = next_score - before + next_value - value + combat_lambda * combat_gae
                value_targets[i] = min(1.0, max(0.0, value + combat_gae))
                if combat_weight:
                    advantages[i] = (1.0 - combat_weight) * group_advantage + combat_weight * combat_gae
                next_score, next_value = before, value
        else:
            next_score, next_value = outer_score, outer_value
            span_gae = outer_gae
            for i in range(end - 1, start - 1, -1):
                before, value = steps[i].score_before, values[i]
                span_gae = next_score - before + next_value - value + between_combat_lambda * span_gae
                value_targets[i] = min(1.0, max(0.0, value + span_gae))
                if between_weight:
                    advantages[i] = (1.0 - between_weight) * group_advantage + between_weight * span_gae
                next_score, next_value = before, value
            outer_score, outer_value, outer_gae = steps[start].score_before, values[start], span_gae
    return CriticCreditResult(tuple(advantages), tuple(value_targets))


def critic_advantages(
    steps: Sequence[CriticCreditStep], values: Sequence[float], *, score: float, group_advantage: float,
    combat_lambda: float, between_combat_lambda: float, credit_weight: float,
    combat_credit_weight: float | None = None, between_combat_credit_weight: float | None = None,
) -> tuple[float, ...]:
    """Return convex-blended RLOO + two-timescale per-decision GAE advantages."""
    return critic_credit_and_targets(
        steps, values, score=score, group_advantage=group_advantage,
        combat_lambda=combat_lambda, between_combat_lambda=between_combat_lambda,
        credit_weight=credit_weight, combat_credit_weight=combat_credit_weight,
        between_combat_credit_weight=between_combat_credit_weight,
    ).advantages

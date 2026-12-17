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
    gae: tuple[float, ...]


def blend_credit_advantages(
    steps: Sequence[CriticCreditStep], group_advantage: float, gae: Sequence[float],
    *, combat_weight: float, between_combat_weight: float,
    combat_gae_factor: float = 1.0, between_combat_gae_factor: float = 1.0,
) -> tuple[float, ...]:
    """Blend whole-run RLOO and per-decision GAE with phase-matched GAE scaling."""
    assert len(steps) == len(gae)
    return tuple(
        (
            (1.0 - combat_weight) * group_advantage + combat_weight * adv * combat_gae_factor
            if combat_weight else group_advantage
        ) if step.in_combat else (
            (1.0 - between_combat_weight) * group_advantage + between_combat_weight * adv * between_combat_gae_factor
            if between_combat_weight else group_advantage
        )
        for step, adv in zip(steps, gae, strict=True)
    )


def critic_credit_and_targets(
    steps: Sequence[CriticCreditStep], values: Sequence[float], *, score: float, group_advantage: float,
    combat_lambda: float, between_combat_lambda: float, credit_weight: float,
    combat_credit_weight: float | None = None, between_combat_credit_weight: float | None = None,
    ratios: Sequence[float] | None = None, vtrace_rho_bar: float = 1.0, vtrace_c_bar: float = 1.0,
) -> CriticCreditResult:
    """Compute per-decision two-timescale GAE/V-trace, TD(lambda) value targets, and convex RLOO+GAE advantages."""
    count = len(steps)
    assert len(values) == count
    if ratios is not None:
        assert len(ratios) == count
    if not count:
        return CriticCreditResult((), (), ())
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
    gae = [0.0] * count
    outer_score, outer_value, outer_gae = score, 0.0, 0.0
    for start, end in reversed(spans):
        anchor = steps[start]
        if anchor.in_combat:
            next_score, next_value = (steps[end].score_before, values[end]) if end < count else (score, 0.0)
            combat_vtrace = 0.0
            for i in range(end - 1, start - 1, -1):
                before, value = steps[i].score_before, values[i]
                delta = next_score - before + next_value - value
                if ratios is None:
                    adv_step = delta + combat_lambda * combat_vtrace
                    combat_vtrace = adv_step
                else:
                    r = ratios[i]
                    rho = min(vtrace_rho_bar, r)
                    c = min(vtrace_c_bar, r)
                    # IMPALA Eq. 2: policy advantage does not double-count r_i at step i.
                    adv_step = delta + combat_lambda * combat_vtrace
                    # IMPALA Eq. 1: V-trace value target recursion.
                    combat_vtrace = rho * delta + combat_lambda * c * combat_vtrace
                value_targets[i] = min(1.0, max(0.0, value + combat_vtrace))
                gae[i] = adv_step
                if combat_weight:
                    advantages[i] = (1.0 - combat_weight) * group_advantage + combat_weight * adv_step
                next_score, next_value = before, value
        else:
            next_score, next_value = outer_score, outer_value
            span_gae = outer_gae
            for i in range(end - 1, start - 1, -1):
                before, value = steps[i].score_before, values[i]
                span_gae = next_score - before + next_value - value + between_combat_lambda * span_gae
                value_targets[i] = min(1.0, max(0.0, value + span_gae))
                gae[i] = span_gae
                if between_weight:
                    advantages[i] = (1.0 - between_weight) * group_advantage + between_weight * span_gae
                next_score, next_value = before, value
            outer_score, outer_value, outer_gae = steps[start].score_before, values[start], span_gae
    return CriticCreditResult(tuple(advantages), tuple(value_targets), tuple(gae))

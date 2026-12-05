from __future__ import annotations

import pytest

from autospire.training.critic_credit import (
    COMBAT_SURVIVAL_SCORE,
    CriticCreditStep,
    combat_survival_targets,
    critic_advantages,
)


def test_survival_targets_use_the_local_battle_labels() -> None:
    steps = (
        CriticCreditStep(0.0, False),
        CriticCreditStep(0.1, True, 1), CriticCreditStep(0.2, True, 1, battle_survived=True),
        CriticCreditStep(0.3, True, 2), CriticCreditStep(0.4, True, 2, battle_survived=False),
        CriticCreditStep(0.5, False, 2),
    )

    assert combat_survival_targets(steps) == (0, COMBAT_SURVIVAL_SCORE, COMBAT_SURVIVAL_SCORE, 0, 0, 0)


@pytest.mark.parametrize(("boundary_value", "expected"), [
    (0.2, (-0.25, -0.15, 0.05)), (0.5, (-0.10, 0.15, 0.05)),
])
def test_combat_credit_uses_frozen_postfight_value_at_equal_run_score(
    boundary_value: float, expected: tuple[float, ...],
) -> None:
    steps = (
        CriticCreditStep(0.1, True, 1), CriticCreditStep(0.1, True, 1, battle_survived=True),
        CriticCreditStep(0.2, False, 1),
    )

    assert critic_advantages(
        steps, (0.4, 0.3, boundary_value), score=0.7, group_advantage=0.05, combat_lambda=0.5,
        between_combat_lambda=0.75, credit_weight=1, between_combat_credit_weight=0,
    ) == pytest.approx(expected)


def test_back_to_back_battle_bootstrap_replaces_the_future_term_at_full_credit() -> None:
    steps = (CriticCreditStep(0.1, True, 1, battle_survived=True),
             CriticCreditStep(0.3, True, 2, battle_survived=False))
    values = (0.4, 0.35)

    for terminal_score in (0.5, 0.8):
        group_advantage = terminal_score - 0.4
        assert critic_advantages(
            steps, values, score=terminal_score, group_advantage=group_advantage, combat_lambda=1,
            between_combat_lambda=0.75, credit_weight=1,
        ) == pytest.approx((0.25, group_advantage))

        assert critic_advantages(
            steps, values, score=terminal_score, group_advantage=group_advantage, combat_lambda=1,
            between_combat_lambda=0.75, credit_weight=0.5,
        ) == pytest.approx(((0.25 + group_advantage) / 2, group_advantage))


def test_outside_credit_uses_the_first_outside_baseline_and_skips_combat_values() -> None:
    steps = (
        CriticCreditStep(0, True, 1, battle_survived=True), CriticCreditStep(1, False, 1),
        CriticCreditStep(2, True, 2, battle_survived=True), CriticCreditStep(3, True, 3, battle_survived=True),
        CriticCreditStep(4, False, 3), CriticCreditStep(5, False, 3),
    )

    assert critic_advantages(
        steps, (0, 2, 100, -100, 3, 5), score=8, group_advantage=1, combat_lambda=0.5,
        between_combat_lambda=0.5, credit_weight=1, combat_credit_weight=0,
    ) == pytest.approx((1, 0.5, 1, 1, -3, -3))


def test_forced_battle_separates_noncombat_groups_without_sampled_combat() -> None:
    steps = (CriticCreditStep(0, False), CriticCreditStep(1, False, 1), CriticCreditStep(2, False, 1))

    assert critic_advantages(
        steps, (0, 0, 2), score=3, group_advantage=1, combat_lambda=0.5,
        between_combat_lambda=0, credit_weight=1,
    ) == (-1, 0, 0)


@pytest.mark.parametrize(
    ("combat_weight", "between_weight", "expected"),
    [(0.0, None, (1.5, 2, 0.5)), (None, 0.0, (2, 1.5, 2)),
     (1.0, 0.0, (2, 1, 2)), (0.0, 0.0, (2, 2, 2))],
)
def test_phase_credit_weight_overrides_global_weight_including_zero(
    combat_weight: float | None, between_weight: float | None, expected: tuple[float, ...],
) -> None:
    steps = (CriticCreditStep(0, False), CriticCreditStep(1, True, 1, battle_survived=True),
             CriticCreditStep(3, False, 1))
    assert critic_advantages(
        steps, (0, 0, 0), score=4, group_advantage=2, combat_lambda=0, between_combat_lambda=0,
        credit_weight=0.5, combat_credit_weight=combat_weight, between_combat_credit_weight=between_weight,
    ) == pytest.approx(expected)

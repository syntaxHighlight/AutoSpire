from __future__ import annotations

import pytest

from autospire.training.critic_credit import CriticCreditStep, critic_advantages


def test_combat_credit_stops_at_each_battle_and_outer_credit_is_shared() -> None:
    steps = (
        CriticCreditStep(2, False), CriticCreditStep(3, False),
        CriticCreditStep(4, True, 1), CriticCreditStep(6, True, 1),
        CriticCreditStep(8, True, 2), CriticCreditStep(9, True, 2),
        CriticCreditStep(10, False, 2), CriticCreditStep(11, False, 2),
        CriticCreditStep(13, True, 3), CriticCreditStep(15, True, 3),
        CriticCreditStep(16, False, 3), CriticCreditStep(17, False, 3),
    )
    values = (7, 2, 4, 6, 3, 3, 5, 2, 2, 1, 1, 7)

    assert critic_advantages(
        steps, values, score=20, group_advantage=3, combat_lambda=0.5,
        between_combat_lambda=0.75, credit_weight=0.25,
    ) == pytest.approx((
        2.09765625, 2.09765625, 1.125, 0, 0.875, 1, 1.3125, 1.3125, 0.625, 0.5, 1, 1,
    ))


def test_forced_battle_separates_noncombat_groups_without_sampled_combat() -> None:
    steps = (
        CriticCreditStep(0, False), CriticCreditStep(1, False, 1), CriticCreditStep(2, False, 1),
    )

    assert critic_advantages(
        steps, (0, 0, 2), score=3, group_advantage=1, combat_lambda=0.5,
        between_combat_lambda=0, credit_weight=1,
    ) == (-1, 0, 0)


def test_back_to_back_battles_do_not_fold_both_fights_into_preceding_noncombat_td() -> None:
    steps = (
        CriticCreditStep(0.0, False), CriticCreditStep(0.1, True, 1),
        CriticCreditStep(0.3, True, 2), CriticCreditStep(0.8, False, 2),
    )

    assert critic_advantages(
        steps, (0, 0, 0, 0), score=0.8, group_advantage=0.8, combat_lambda=0,
        between_combat_lambda=0, credit_weight=1,
    ) == pytest.approx((0.3, 0.2, 0.5, 0))


def test_opening_combat_uses_terminal_score_and_remaining_progress_baseline() -> None:
    steps = (CriticCreditStep(2, True, 1), CriticCreditStep(3, True, 1))

    assert critic_advantages(
        steps, (0.5, 1), score=5, group_advantage=-0.1, combat_lambda=0.5,
        between_combat_lambda=0.7, credit_weight=0.5,
    ) == pytest.approx((-0.35, -0.85))
    assert critic_advantages(
        steps, (0.5, 1), score=5, group_advantage=-0.1, combat_lambda=0.5,
        between_combat_lambda=0.7, credit_weight=0,
    ) == (-0.1, -0.1)


@pytest.mark.parametrize(
    ("combat_weight", "between_weight", "expected"),
    [(0.0, None, (1.5, 2, 0.5)), (None, 0.0, (2, 1, 2)), (1.0, 0.0, (2, 0, 2))],
)
def test_phase_credit_weight_overrides_global_weight_including_zero(
    combat_weight: float | None, between_weight: float | None, expected: tuple[float, ...],
) -> None:
    steps = (CriticCreditStep(0, False), CriticCreditStep(1, True, 1), CriticCreditStep(3, False, 1))
    assert critic_advantages(
        steps, (0, 0, 0), score=4, group_advantage=2, combat_lambda=0, between_combat_lambda=0,
        credit_weight=0.5, combat_credit_weight=combat_weight, between_combat_credit_weight=between_weight,
    ) == expected

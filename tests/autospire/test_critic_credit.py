from __future__ import annotations

import pytest

from autospire.training.critic_credit import CriticCreditStep, mc_targets, policy_advantages


@pytest.mark.parametrize(("postfight_value", "expected"), [
    (0.2, (-0.10, 0.0, -0.25)),
    (0.5, (0.05, 0.30, -0.25)),
])
def test_combat_credit_bootstraps_from_postfight_value_without_following_rloo_credit(
    postfight_value: float, expected: tuple[float, ...],
) -> None:
    steps = (
        CriticCreditStep(0.1, True, 1), CriticCreditStep(0.1, True, 1),
        CriticCreditStep(0.2, False, 1),
    )
    advantages = policy_advantages(
        steps, (0.4, 0.3, postfight_value), score=0.7, combat_lambda=0.5, rloo_advantage=-0.25,
    )
    assert advantages == pytest.approx(expected)
    assert mc_targets(steps, 0.7) == pytest.approx((0.6, 0.6, 0.5))


def test_back_to_back_battles_reset_the_combat_trace() -> None:
    steps = (CriticCreditStep(0.1, True, 1), CriticCreditStep(0.3, True, 2))
    for score in (0.5, 0.8):
        advantages = policy_advantages(
            steps, (0.4, 0.35), score=score, combat_lambda=1.0, rloo_advantage=0.0,
        )
        assert advantages == pytest.approx((0.15, score - 0.65))


def test_noncombat_credit_is_constant_across_battles_and_independent_of_critic() -> None:
    steps = (
        CriticCreditStep(0.0, True, 1),
        CriticCreditStep(0.1, False, 1),
        CriticCreditStep(0.2, True, 2),
        CriticCreditStep(0.3, True, 3),
        CriticCreditStep(0.4, False, 3),
        CriticCreditStep(0.5, False, 3),
    )
    advantages = policy_advantages(
        steps, (0.9, 0.2, 0.99, 0.01, 0.3, 0.5), score=0.8, combat_lambda=0.75, rloo_advantage=0.25,
    )
    assert advantages == pytest.approx((-0.6, 0.25, -0.88, 0.39, 0.25, 0.25))
    assert mc_targets(steps, 0.8) == pytest.approx((0.8, 0.7, 0.6, 0.5, 0.4, 0.3))


@pytest.mark.parametrize(("combat_lambda", "expected"), [
    (0.0, (0.0, -0.1, 0.25, -0.15)),
    (0.5, (0.0, -0.0125, 0.175, -0.15)),
    (1.0, (0.0, 0.0, 0.1, -0.15)),
])
def test_tied_run_uses_terminal_score_and_recurses_through_final_battle(
    combat_lambda: float, expected: tuple[float, ...],
) -> None:
    steps = (
        CriticCreditStep(0.10, False), CriticCreditStep(0.20, True, 1),
        CriticCreditStep(0.20, True, 1), CriticCreditStep(0.25, True, 1),
    )
    # Predicted total progress during combat is 0.50, 0.40 and 0.65.
    advantages = policy_advantages(
        steps, (0.1, 0.3, 0.2, 0.4), score=0.5, combat_lambda=combat_lambda, rloo_advantage=0.0,
    )
    assert advantages == pytest.approx(expected)
    assert mc_targets(steps, 0.5) == pytest.approx((0.40, 0.30, 0.30, 0.25))


def test_only_mc_targets_are_clipped_to_the_value_support() -> None:
    steps = (CriticCreditStep(0.0, False), CriticCreditStep(0.1, True))
    assert mc_targets(steps, 1.2) == (1.0, 1.0)
    assert mc_targets(steps, 0.05) == (0.05, 0.0)
    assert policy_advantages(
        steps, (0.2, 0.0), score=1.2, combat_lambda=0.0, rloo_advantage=-1.1,
    ) == pytest.approx((-1.1, 1.1))


def test_each_settled_step_requires_a_frozen_critic_value() -> None:
    with pytest.raises(ValueError, match="one frozen Critic prediction"):
        policy_advantages(
            (CriticCreditStep(0.0, True),), (), score=0.6, combat_lambda=0.9, rloo_advantage=0.2,
        )

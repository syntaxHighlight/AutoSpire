from __future__ import annotations

import pytest

from autospire.training.critic_credit import CriticCreditStep, critic_credit_and_targets


@pytest.mark.parametrize(("boundary_value", "expected_adv", "expected_td"), [
    (0.2, (-0.10, 0.0, 0.30), (0.30, 0.30, 0.50)),
    (0.5, (0.05, 0.30, 0.0), (0.45, 0.60, 0.50)),
])
def test_combat_credit_bootstraps_from_postfight_value(
    boundary_value: float, expected_adv: tuple[float, ...], expected_td: tuple[float, ...],
) -> None:
    steps = (
        CriticCreditStep(0.1, True, 1), CriticCreditStep(0.1, True, 1),
        CriticCreditStep(0.2, False, 1),
    )
    result = critic_credit_and_targets(
        steps, (0.4, 0.3, boundary_value), score=0.7, combat_lambda=0.5, between_combat_lambda=0.75,
    )
    assert result.advantages == pytest.approx(expected_adv)
    assert result.value_targets == pytest.approx(expected_td)


def test_back_to_back_battles_reset_the_combat_trace() -> None:
    steps = (CriticCreditStep(0.1, True, 1), CriticCreditStep(0.3, True, 2))
    for score in (0.5, 0.8):
        result = critic_credit_and_targets(
            steps, (0.4, 0.35), score=score, combat_lambda=1.0, between_combat_lambda=0.75,
        )
        assert result.advantages == pytest.approx((0.15, score - 0.65))


def test_between_combat_uses_one_macro_step_across_combats() -> None:
    steps = (
        CriticCreditStep(0.0, True, 1),
        CriticCreditStep(0.1, False, 1),
        CriticCreditStep(0.2, True, 2),
        CriticCreditStep(0.3, True, 3),
        CriticCreditStep(0.4, False, 3),
        CriticCreditStep(0.5, False, 3),
    )
    # The shop at 1 bootstraps from 4, ignoring the very different combat values at 2 and 3.
    result = critic_credit_and_targets(
        steps, (0.9, 0.2, 0.99, 0.01, 0.3, 0.5), score=0.8, combat_lambda=0.75, between_combat_lambda=0.5,
    )
    assert result.advantages == pytest.approx((-0.6, 0.5, -0.88, 0.39, 0.2, -0.2))
    assert result.value_targets == pytest.approx((0.3, 0.7, 0.11, 0.4, 0.5, 0.3))


@pytest.mark.parametrize("bootstrap", [None, 0.0, 0.15])
def test_between_combat_gae_telescopes_to_segment_return_at_lambda_one(bootstrap: float | None) -> None:
    steps = (
        CriticCreditStep(0.0, False, 0),
        CriticCreditStep(0.05, False, 0),
        CriticCreditStep(0.1, True, 1),
        CriticCreditStep(0.2, False, 1),
        CriticCreditStep(0.25, False, 1),
    )
    values = (0.4, 0.55, 0.8, 0.3, 0.2)
    result = critic_credit_and_targets(
        steps, values, score=0.7, bootstrap_value=bootstrap, combat_lambda=0.5, between_combat_lambda=1.0,
    )
    for idx in (0, 1, 3, 4):
        remaining = 0.7 + (bootstrap or 0.0) - steps[idx].score_before
        assert result.advantages[idx] == pytest.approx(remaining - values[idx])
        assert result.value_targets[idx] == pytest.approx(remaining)


def test_cut_mid_battle_bootstraps_both_traces_without_adding_an_action() -> None:
    steps = (
        CriticCreditStep(0.25, False, 1), CriticCreditStep(0.30, False, 1),
        CriticCreditStep(0.35, True, 2), CriticCreditStep(0.40, True, 2),
    )
    values = (0.2, 0.25, 0.15, 0.1)
    cut = critic_credit_and_targets(
        steps, values, score=0.45, bootstrap_value=0.3, combat_lambda=0.5, between_combat_lambda=0.25,
    )
    terminal = critic_credit_and_targets(
        steps, values, score=0.45, combat_lambda=0.5, between_combat_lambda=0.25,
    )
    # The last noncombat and combat decisions both reach the cut. Each trace propagates
    # the boundary estimate one step further with its own lambda.
    assert cut.advantages == pytest.approx((0.15, 0.2, 0.125, 0.25))
    assert cut.value_targets == pytest.approx((0.35, 0.45, 0.275, 0.35))
    assert terminal.advantages == pytest.approx((0.075, -0.1, -0.025, -0.05))
    assert terminal.value_targets == pytest.approx((0.275, 0.15, 0.125, 0.05))


def test_only_the_td_target_is_clipped_to_the_value_support() -> None:
    steps = (CriticCreditStep(0.0, False), CriticCreditStep(0.1, False))
    result = critic_credit_and_targets(
        steps, (0.2, 0.9), score=0.8, bootstrap_value=0.5, combat_lambda=0.0, between_combat_lambda=0.0,
    )
    assert result.value_targets == pytest.approx((1.0, 1.0))
    assert result.advantages == pytest.approx((0.8, 0.3))

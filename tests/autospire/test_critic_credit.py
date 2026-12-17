from __future__ import annotations

import pytest

from autospire.training.critic_credit import (
    CriticCreditStep,
    blend_credit_advantages,
    critic_credit_and_targets,
)


@pytest.mark.parametrize(("boundary_value", "expected_adv", "expected_td"), [
    (0.2, (-0.10, 0.0, 0.05), (0.30, 0.30, 0.50)),
    (0.5, (0.05, 0.30, 0.05), (0.45, 0.60, 0.50)),
])
def test_combat_credit_bootstraps_from_postfight_value_without_mc_baseline_noise(
    boundary_value: float, expected_adv: tuple[float, ...], expected_td: tuple[float, ...],
) -> None:
    steps = (
        CriticCreditStep(0.1, True, 1), CriticCreditStep(0.1, True, 1),
        CriticCreditStep(0.2, False, 1),
    )

    result = critic_credit_and_targets(
        steps, (0.4, 0.3, boundary_value), score=0.7, group_advantage=0.05, combat_lambda=0.5,
        between_combat_lambda=0.75, credit_weight=1.0, between_combat_credit_weight=0.0,
    )
    assert result.advantages == pytest.approx(expected_adv)
    assert result.value_targets == pytest.approx(expected_td)


def test_back_to_back_battle_bootstrap_and_convex_blend() -> None:
    steps = (CriticCreditStep(0.1, True, 1), CriticCreditStep(0.3, True, 2))
    values = (0.4, 0.35)

    for terminal_score in (0.5, 0.8):
        group_advantage = terminal_score - 0.4
        # Combat 1 GAE: (0.3 - 0.1) + 0.35 - 0.4 = 0.15 (independent of terminal_score).
        # Combat 2 GAE: (terminal_score - 0.3) + 0 - 0.35 = terminal_score - 0.65.
        gae2 = terminal_score - 0.65
        assert critic_credit_and_targets(
            steps, values, score=terminal_score, group_advantage=group_advantage, combat_lambda=1.0,
            between_combat_lambda=0.75, credit_weight=1.0,
        ).advantages == pytest.approx((0.15, gae2))

        assert critic_credit_and_targets(
            steps, values, score=terminal_score, group_advantage=group_advantage, combat_lambda=1.0,
            between_combat_lambda=0.75, credit_weight=0.5,
        ).advantages == pytest.approx((0.5 * group_advantage + 0.5 * 0.15, 0.5 * group_advantage + 0.5 * gae2))


def test_between_combat_uses_per_decision_gae_and_one_macro_step_across_combats() -> None:
    # Span layout: Combat1(0) | NC(1) | Combat2(2) | Combat3(3) | NC(4, 5)
    steps = (
        CriticCreditStep(0.0, True, 1),
        CriticCreditStep(0.1, False, 1),
        CriticCreditStep(0.2, True, 2),
        CriticCreditStep(0.3, True, 3),
        CriticCreditStep(0.4, False, 3),
        CriticCreditStep(0.5, False, 3),
    )
    values = (0.9, 0.2, 0.99, 0.01, 0.3, 0.5)
    score = 0.8

    # NC(5): (0.8 - 0.5) + 0 - 0.5 = -0.20
    # NC(4): (0.5 - 0.4) + 0.5 - 0.3 + 0.5 * (-0.20) = 0.30 - 0.10 = 0.20 (distinct from NC(5)!)
    # NC(1) bridges Combat2 & Combat3 in 1 macro step to NC(4):
    #   (0.4 - 0.1) + 0.3 - 0.2 + 0.5 * 0.20 = 0.40 + 0.10 = 0.50 (completely ignores combat values 0.99, 0.01)
    result = critic_credit_and_targets(
        steps, values, score=score, group_advantage=0.1, combat_lambda=0.5,
        between_combat_lambda=0.5, credit_weight=1.0, combat_credit_weight=0.0,
    )
    assert result.advantages == pytest.approx((0.1, 0.5, 0.1, 0.1, 0.2, -0.2))
    # Value targets are clipped to [0, 1]: NC(5)=0.3, NC(4)=0.5, NC(1)=0.7
    assert result.value_targets[1] == pytest.approx(0.7)
    assert result.value_targets[4] == pytest.approx(0.5)
    assert result.value_targets[5] == pytest.approx(0.3)


def test_between_combat_gae_telescopes_exactly_to_mc_at_lambda_one() -> None:
    steps = (
        CriticCreditStep(0.0, False, 0),
        CriticCreditStep(0.05, False, 0),
        CriticCreditStep(0.1, True, 1),
        CriticCreditStep(0.2, False, 1),
        CriticCreditStep(0.25, False, 1),
    )
    values = (0.4, 0.55, 0.8, 0.3, 0.2)
    score = 0.7

    result = critic_credit_and_targets(
        steps, values, score=score, group_advantage=0.0, combat_lambda=0.5,
        between_combat_lambda=1.0, credit_weight=1.0, combat_credit_weight=0.0,
    )
    for idx in (0, 1, 3, 4):
        expected_mc_adv = (score - steps[idx].score_before) - values[idx]
        assert result.advantages[idx] == pytest.approx(expected_mc_adv)
        assert result.value_targets[idx] == pytest.approx(score - steps[idx].score_before)


def test_tied_group_receives_pure_gae_without_mc_residual_subtraction() -> None:
    steps = (CriticCreditStep(0.0, False, 0), CriticCreditStep(0.1, False, 0))
    values = (0.3, 0.6)
    result = critic_credit_and_targets(
        steps, values, score=0.5, group_advantage=0.0, combat_lambda=0.0,
        between_combat_lambda=0.0, credit_weight=0.5,
    )
    # Step 1: (0.5 - 0.1) - 0.6 = -0.2 -> blended 0.5 * (-0.2) = -0.1
    # Step 0: (0.1 - 0.0) + 0.6 - 0.3 = +0.4 -> blended 0.5 * 0.4 = +0.2
    assert result.advantages == pytest.approx((0.2, -0.1))
    assert result.value_targets == pytest.approx((0.7, 0.4))


def test_td_targets_clip_to_unit_interval() -> None:
    steps = (CriticCreditStep(0.0, False, 0), CriticCreditStep(0.0, False, 0))
    result = critic_credit_and_targets(
        steps, (0.2, 0.9), score=1.5, group_advantage=0.0, combat_lambda=0.0,
        between_combat_lambda=0.0, credit_weight=0.0,
    )
    assert result.value_targets == pytest.approx((0.9, 1.0))
    assert result.advantages == (0.0, 0.0)


@pytest.mark.parametrize(
    ("combat_weight", "between_weight", "expected"),
    [
        (0.0, None, (0.5 * 2.0 + 0.5 * 3.0, 2.0, 0.5 * 2.0 + 0.5 * 1.0)),
        (None, 0.0, (2.0, 0.5 * 2.0 + 0.5 * 2.0, 2.0)),
        (1.0, 0.0, (2.0, 2.0, 2.0)),
        (0.0, 0.0, (2.0, 2.0, 2.0)),
    ],
)
def test_phase_credit_weight_overrides_global_weight_including_zero(
    combat_weight: float | None, between_weight: float | None, expected: tuple[float, ...],
) -> None:
    steps = (CriticCreditStep(0.0, False), CriticCreditStep(1.0, True, 1), CriticCreditStep(3.0, False, 1))
    # With values=(0, 0, 0), score=4, lambdas=0:
    # NC(2): 4 - 3 = 1; Combat(1): 3 - 1 = 2; NC(0) bridges Combat(1) to NC(2): 3 - 0 = 3.
    assert critic_credit_and_targets(
        steps, (0.0, 0.0, 0.0), score=4.0, group_advantage=2.0, combat_lambda=0.0, between_combat_lambda=0.0,
        credit_weight=0.5, combat_credit_weight=combat_weight, between_combat_credit_weight=between_weight,
    ).advantages == pytest.approx(expected)


def test_within_combat_vtrace_matches_gae_on_policy_and_truncates_off_policy() -> None:
    steps = (
        CriticCreditStep(0.1, True, battle=1),
        CriticCreditStep(0.15, True, battle=1),
        CriticCreditStep(0.25, False, battle=1),
    )
    values = (0.3, 0.4, 0.5)
    baseline = critic_credit_and_targets(
        steps, values, score=0.8, group_advantage=0.2,
        combat_lambda=0.95, between_combat_lambda=0.9, credit_weight=0.5,
    )
    on_policy = critic_credit_and_targets(
        steps, values, score=0.8, group_advantage=0.2,
        combat_lambda=0.95, between_combat_lambda=0.9, credit_weight=0.5,
        ratios=(1.0, 1.0, 1.0), vtrace_rho_bar=1.0, vtrace_c_bar=1.0,
    )
    assert on_policy == baseline

    # Off-policy ratios inside combat: r0 = 0.2, r1 = 0.5.
    # Step 1: delta1 = (0.25 - 0.15) + (0.5 - 0.4) = 0.2
    #   adv1 = delta1 = 0.2 (no double-counting of r1!)
    #   vtrace1 = 0.5 * 0.2 = 0.1 -> target1 = 0.4 + 0.1 = 0.5
    # Step 0: delta0 = (0.15 - 0.1) + (0.4 - 0.3) = 0.15
    #   adv0 = delta0 + 0.95 * vtrace1 = 0.15 + 0.095 = 0.245 (no double-counting of r0!)
    #   vtrace0 = 0.2 * 0.15 + 0.95 * 0.2 * 0.1 = 0.03 + 0.019 = 0.049 -> target0 = 0.349
    off_policy = critic_credit_and_targets(
        steps, values, score=0.8, group_advantage=0.2,
        combat_lambda=0.95, between_combat_lambda=0.9, credit_weight=0.5,
        ratios=(0.2, 0.5, 0.1), vtrace_rho_bar=1.0, vtrace_c_bar=1.0,
    )
    assert off_policy.value_targets[1] == pytest.approx(0.5)
    assert off_policy.value_targets[0] == pytest.approx(0.349)
    assert off_policy.advantages[1] == pytest.approx(0.5 * 0.2 + 0.5 * 0.2)
    assert off_policy.advantages[0] == pytest.approx(0.5 * 0.2 + 0.5 * 0.245)
    # Between-combat span is untouched by V-trace ratios.
    assert off_policy.value_targets[2] == baseline.value_targets[2]
    assert off_policy.advantages[2] == baseline.advantages[2]


def test_blend_credit_advantages_applies_phase_gae_scale_factors() -> None:
    steps = (
        CriticCreditStep(0.0, True, battle=1),
        CriticCreditStep(0.1, False, battle=1),
    )
    blended = blend_credit_advantages(
        steps, group_advantage=0.2, gae=(-0.04, 0.05),
        combat_weight=0.5, between_combat_weight=0.5,
        combat_gae_factor=5.0, between_combat_gae_factor=2.0,
    )
    # Combat: 0.5 * 0.2 + 0.5 * (-0.04 * 5.0) = 0.0 (balanced sign cancellation despite 5:1 raw scale mismatch).
    # Between: 0.5 * 0.2 + 0.5 * (0.05 * 2.0) = 0.15.
    assert blended == pytest.approx((0.0, 0.15))
    # Zero credit weight keeps raw group_advantage untouched regardless of scale factors.
    assert blend_credit_advantages(
        steps, group_advantage=0.2, gae=(-0.04, 0.05),
        combat_weight=0.0, between_combat_weight=0.5,
        combat_gae_factor=5.0, between_combat_gae_factor=2.0,
    ) == pytest.approx((0.2, 0.15))

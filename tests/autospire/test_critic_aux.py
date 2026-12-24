"""Tests for short-horizon Critic auxiliary targets, HP decoding, and auxiliary heads."""

from __future__ import annotations

import pytest

from autospire.training.critic_credit import (
    CriticCreditStep,
    act_remaining_targets,
    mc_targets,
    post_battle_hp_targets,
)


def test_act_remaining_targets_stay_unbiased_and_separate_from_mc_targets() -> None:
    steps = (
        CriticCreditStep(0.0, False, battle=0, act=0, act_progress_before=0.0),
        CriticCreditStep(5 / 240, True, battle=1, act=0, act_progress_before=5 / 26),
        CriticCreditStep(26 / 240, False, battle=1, act=1, act_progress_before=0.0),
        CriticCreditStep(30 / 240, True, battle=2, act=1, act_progress_before=2 / 26),
    )
    final_act = (1.0, 10 / 26, 0.0)
    assert act_remaining_targets(steps, final_act) == (
        pytest.approx(1.0),
        pytest.approx(21 / 26),
        pytest.approx(10 / 26),
        pytest.approx(8 / 26),
    )
    # Main MC targets are completely untouched by act_remaining_targets.
    assert mc_targets(steps, 46 / 240) == (
        pytest.approx(46 / 240),
        pytest.approx(41 / 240),
        pytest.approx(20 / 240),
        pytest.approx(16 / 240),
    )


def test_post_battle_hp_targets_supervise_only_combat_steps_with_immediate_exit_hp() -> None:
    steps = (
        CriticCreditStep(0.0, False, battle=0, hp_fraction=1.0),
        CriticCreditStep(0.0, True, battle=1, hp_fraction=None),
        CriticCreditStep(0.0, True, battle=1, hp_fraction=None),
        CriticCreditStep(0.05, False, battle=1, hp_fraction=0.75),
        CriticCreditStep(0.05, True, battle=2, hp_fraction=None),
        CriticCreditStep(0.05, True, battle=2, hp_fraction=None),
    )
    assert post_battle_hp_targets(steps, terminal_hp_fraction=0.0) == (
        None, 0.75, 0.75, None, 0.0, 0.0,
    )
    assert post_battle_hp_targets(steps, terminal_hp_fraction=0.6) == (
        None, 0.75, 0.75, None, 0.6, 0.6,
    )

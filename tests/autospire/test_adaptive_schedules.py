"""Unit tests for metric-driven adaptive training schedules."""

from __future__ import annotations

import math

import pytest

from autospire.training.adaptive_schedules import AdaptiveScheduleState
from autospire.training.rloo_math import RLOOOptions


def test_initial_state() -> None:
    state = AdaptiveScheduleState.initial()
    assert state.diff_cos_ema is None
    assert state.diff_conflict_ema is None
    assert state.diff_anneal_triggered_round is None
    assert state.progress_beta_ema == (1.0, 1.0, 1.0, 1.0)
    assert state.progress_betas() == (1.0, 1.0, 1.0, 1.0)
    assert state.critic_ev_ema == 0.0
    assert state.critic_ev_peak == 0.0


def test_effective_difference_grad_cap_modes_and_annealing() -> None:
    untriggered = AdaptiveScheduleState.initial()
    assert (
        untriggered.effective_difference_grad_cap(100, base_cap=0.0, min_cold_start_rounds=10) == 0.0
    )
    assert (
        untriggered.effective_difference_grad_cap(100, base_cap=-0.5, min_cold_start_rounds=10) == 0.0
    )
    assert (
        untriggered.effective_difference_grad_cap(100, base_cap=0.25, min_cold_start_rounds=None) == 0.25
    )
    assert (
        untriggered.effective_difference_grad_cap(100, base_cap=0.25, min_cold_start_rounds=10) == 0.25
    )

    triggered = AdaptiveScheduleState(diff_anneal_triggered_round=100)
    assert triggered.effective_difference_grad_cap(150, base_cap=0.25, min_cold_start_rounds=None) == 0.25
    assert triggered.effective_difference_grad_cap(90, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=200) == 0.25
    assert triggered.effective_difference_grad_cap(100, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=200) == 0.25
    assert triggered.effective_difference_grad_cap(150, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=200) == pytest.approx(0.1875)
    assert triggered.effective_difference_grad_cap(200, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=200) == pytest.approx(0.125)
    assert triggered.effective_difference_grad_cap(250, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=200) == pytest.approx(0.0625)
    annealed_zero = triggered.effective_difference_grad_cap(300, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=200)
    assert annealed_zero == 0.0
    assert triggered.effective_difference_grad_cap(400, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=200) == 0.0

    # Regression guard: once annealed to 0.0, difference_enabled turns False.
    assert RLOOOptions(difference_grad_cap=0.25).difference_enabled is True
    assert RLOOOptions(difference_grad_cap=annealed_zero).difference_enabled is False

    # Instant cutoff when anneal_rounds <= 0
    assert triggered.effective_difference_grad_cap(99, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=0) == 0.25
    assert triggered.effective_difference_grad_cap(100, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=0) == 0.0
    assert triggered.effective_difference_grad_cap(101, base_cap=0.25, min_cold_start_rounds=10, anneal_rounds=-5) == 0.0


def test_progress_betas() -> None:
    state = AdaptiveScheduleState(progress_beta_ema=(0.95, 0.80, 0.45, 0.10))
    assert state.progress_betas() == pytest.approx((0.95, 0.80, 0.45, 0.10))
    with pytest.raises(ValueError, match="progress_beta_ema"):
        AdaptiveScheduleState(progress_beta_ema=(-0.1, 0.5, 0.5, 0.5))
    with pytest.raises(ValueError, match="progress_beta_ema"):
        AdaptiveScheduleState(progress_beta_ema=(1.1, 0.5, 0.5, 0.5))


def test_effective_critic_lambda() -> None:
    assert AdaptiveScheduleState(critic_ev_peak=0.0).effective_critic_lambda(0.95, ramp_ev=0.50) == pytest.approx(1.0)
    assert AdaptiveScheduleState(critic_ev_peak=0.25).effective_critic_lambda(0.95, ramp_ev=0.50) == pytest.approx(0.975)
    assert AdaptiveScheduleState(critic_ev_peak=0.50).effective_critic_lambda(0.95, ramp_ev=0.50) == pytest.approx(0.95)
    assert AdaptiveScheduleState(critic_ev_peak=0.90).effective_critic_lambda(0.95, ramp_ev=0.50) == pytest.approx(0.95)
    assert AdaptiveScheduleState(critic_ev_peak=0.0).effective_critic_lambda(0.95, ramp_ev=0.0) == pytest.approx(0.95)
    assert AdaptiveScheduleState(critic_ev_peak=0.0).effective_critic_lambda(0.95, ramp_ev=-0.1) == pytest.approx(0.95)


def test_update_ema_and_non_finite_handling() -> None:
    s0 = AdaptiveScheduleState.initial()
    # Non-finite samples are ignored
    s_nan = s0.update(
        0,
        diff_grad_cos=math.nan,
        diff_grad_conflict=math.inf,
        critic_ev=-math.inf,
        progress_betas=[math.nan, None, math.inf, -math.inf],
    )
    assert s_nan == s0

    # First finite sample initializes diff_cos_ema and diff_conflict_ema directly
    s1 = s0.update(
        1,
        diff_grad_cos=0.20,
        diff_grad_conflict=0.10,
        critic_ev=0.50,
        progress_betas=[0.40, None, -0.20, 1.5],
        ema_decay=0.90,
    )
    assert s1.diff_cos_ema == pytest.approx(0.20)
    assert s1.diff_conflict_ema == pytest.approx(0.10)
    assert s1.critic_ev_ema == pytest.approx(0.05)
    assert s1.critic_ev_peak == pytest.approx(0.05)
    assert s1.progress_beta_ema == pytest.approx((0.94, 1.0, 0.90, 1.0))

    # Subsequent finite sample uses EMA; critic_ev_peak is monotonic
    s2 = s1.update(
        2,
        diff_grad_cos=0.0,
        diff_grad_conflict=0.50,
        critic_ev=-0.50,
        progress_betas=[None, 0.50, None, 0.0],
        ema_decay=0.90,
    )
    assert s2.diff_cos_ema == pytest.approx(0.18)
    assert s2.diff_conflict_ema == pytest.approx(0.14)
    assert s2.critic_ev_ema == pytest.approx(0.90 * 0.05 + 0.10 * (-0.50))
    assert s2.critic_ev_peak == pytest.approx(0.05)
    assert s2.progress_beta_ema == pytest.approx((0.94, 0.95, 0.90, 0.90))

    with pytest.raises(ValueError, match="progress_betas must have length 4"):
        s2.update(3, progress_betas=[0.1, 0.2])


def test_update_anneal_trigger_conditions() -> None:
    s0 = AdaptiveScheduleState.initial()

    # Does not trigger if min_cold_start_rounds is None
    s_none = s0.update(100, diff_grad_conflict=0.90, min_cold_start_rounds=None)
    assert s_none.diff_anneal_triggered_round is None

    # Does not trigger before min_cold_start_rounds
    s_early = s0.update(9, diff_grad_conflict=0.90, min_cold_start_rounds=10)
    assert s_early.diff_anneal_triggered_round is None

    # Triggers on conflict >= conflict_threshold at round >= min_cold_start_rounds
    s_conflict = s0.update(10, diff_grad_conflict=0.45, min_cold_start_rounds=10, conflict_threshold=0.45)
    assert s_conflict.diff_anneal_triggered_round == 10

    # Sticky once triggered
    s_later = s_conflict.update(50, diff_grad_cos=-1.0, diff_grad_conflict=1.0, min_cold_start_rounds=10)
    assert s_later.diff_anneal_triggered_round == 10

    # Triggers on cos <= cos_threshold
    s_cos = s0.update(12, diff_grad_cos=5e-5, min_cold_start_rounds=10, cos_threshold=5e-5)
    assert s_cos.diff_anneal_triggered_round == 12


def test_json_roundtrip_and_validation() -> None:
    initial = AdaptiveScheduleState.initial()
    assert AdaptiveScheduleState.from_json(initial.to_json()) == initial

    populated = AdaptiveScheduleState(
        diff_cos_ema=0.012,
        diff_conflict_ema=0.31,
        diff_anneal_triggered_round=128,
        progress_beta_ema=(0.9, 0.7, 0.4, 0.2),
        critic_ev_ema=0.42,
        critic_ev_peak=0.55,
    )
    encoded = populated.to_json()
    assert AdaptiveScheduleState.from_json(encoded) == populated

    with pytest.raises(ValueError, match="Unknown adaptive schedule state keys"):
        AdaptiveScheduleState.from_json({**encoded, "extraKey": 1})

    missing = dict(encoded)
    missing.pop("criticEvPeak")
    with pytest.raises(ValueError, match="Missing adaptive schedule state keys"):
        AdaptiveScheduleState.from_json(missing)

    with pytest.raises(ValueError, match="diffCosEma"):
        AdaptiveScheduleState.from_json({**encoded, "diffCosEma": True})

    with pytest.raises(ValueError, match="diffAnnealTriggeredRound"):
        AdaptiveScheduleState.from_json({**encoded, "diffAnnealTriggeredRound": -1})

    with pytest.raises(ValueError, match="progressBetaEma"):
        AdaptiveScheduleState.from_json({**encoded, "progressBetaEma": [0.1, 0.2, 0.3]})

    with pytest.raises(ValueError, match="progress_beta_ema"):
        AdaptiveScheduleState.from_json({**encoded, "progressBetaEma": [0.1, 0.2, 0.3, 1.5]})

    with pytest.raises(ValueError, match="critic_ev_peak"):
        AdaptiveScheduleState.from_json({**encoded, "criticEvPeak": -0.1})

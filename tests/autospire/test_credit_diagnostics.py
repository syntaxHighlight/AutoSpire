from dataclasses import dataclass
from math import sqrt
from statistics import mean, pstdev

import pytest

from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import CriticCreditStep, adaptive_value_weights, policy_advantages_v2
from autospire.training.rloo_math import CriticEpisodeData, PreparedEpisode, RLOOMetrics


@dataclass(frozen=True)
class _Step:
    has_choice: bool
    targets: tuple[float, ...] = ()


def _episode(
    credit: tuple[CriticCreditStep, ...], choices: tuple[bool, ...], reward: float,
) -> PreparedEpisode[_Step]:
    data = CriticEpisodeData(
        (), credit, (False, False, False), (0.0, 0.0, 0.0),
        adaptive_value_weights(0.0, 0.0, 0.0), reward, reward,
    )
    return PreparedEpisode(
        0, tuple(_Step(choice) for choice in choices), choices, (False,) * len(choices), (), 0.0, 1.0, True, data,
    )


def test_gae_moments_pool_choices_but_critic_observes_forced_steps() -> None:
    stats = CreditDiagnostics()
    assert stats.summary() == {}
    combat = CriticCreditStep(0.2, True)
    first = _episode((combat, combat), (True, False), 0.9)
    stats.add(first, (0.8, 0.7), (0.1, 0.2))
    second = _episode((combat,), (True,), 0.8)
    stats.add(second, (1.1,), (-0.3,))

    row = stats.summary()["combat"]
    assert isinstance(row, dict)
    assert row["decision_count"] == 2
    assert row["advantage_rms"] == pytest.approx(sqrt((0.1 ** 2 + 0.3 ** 2) / 2))
    assert row["critic_count"] == 3
    assert row["critic_prediction_mean"] == pytest.approx(mean([0.8, 0.7, 1.1]))
    assert row["critic_prediction_std"] == pytest.approx(pstdev([0.8, 0.7, 1.1]))
    assert row["critic_target_mean"] == pytest.approx(mean([0.9, 0.9, 0.8]))
    assert row["critic_target_std"] == pytest.approx(pstdev([0.9, 0.9, 0.8]))
    assert row["critic_bias"] == pytest.approx(0.0)
    assert row["critic_mae"] == pytest.approx(0.2)
    empty = stats.summary()["between_combat"]
    assert isinstance(empty, dict)
    assert empty["decision_count"] == 0
    assert empty["critic_mae"] is empty["advantage_rms"] is None


def test_progress_ev_uses_terminal_y_independently_of_rloo_advantages() -> None:
    stats = CreditDiagnostics()
    for score, advantage in ((0.7, -0.1), (0.8, 0.1)):
        steps = (CriticCreditStep(0.05, False),)
        ep = _episode(steps, (True,), score)
        stats.add(ep, (score,), (advantage,))
    between = stats.summary()["between_combat"]
    assert isinstance(between, dict)
    assert between["advantage_rms"] == pytest.approx(0.1)
    assert between["critic_target_mean"] == pytest.approx(0.75)
    progress = stats.summary()["by_progress"]
    assert isinstance(progress, dict)
    assert progress["5-15%"] == {"critic_count": 2, "critic_explained_variance": 1.0}
    assert progress["0-5%"] == {"critic_count": 0, "critic_explained_variance": None}


def test_gradient_metrics_report_both_clips_and_trunk_contribution() -> None:
    metrics = RLOOMetrics(
        1.0, 0.2, 0.0, None, 1, 0, 4, 4, 0, 0, True,
        actor_gradient_norm=1.0, actor_gradient_clip_scale=1.0,
        critic_gradient_norm=6.0, critic_gradient_clip_scale=0.25,
    ).to_json()
    assert metrics["actor_gradient_norm"] == 1.0 and metrics["actor_gradient_clip_scale"] == 1.0
    assert metrics["critic_gradient_norm"] == 6.0 and metrics["critic_gradient_clip_scale"] == 0.25


def test_combat_gae_terminal_bootstrap_zero_td_under_bayes_optimal_critic() -> None:
    from autospire.training.batching import MemoryCalibrator

    steps = (CriticCreditStep(0.2, True, battle=1), CriticCreditStep(0.5, True, battle=1))
    terminal_y = 0.85
    values = (terminal_y, terminal_y)
    adv = policy_advantages_v2(steps, values, terminal_y=terminal_y, rloo_advantage=0.1, combat_lambda=0.95)
    assert adv == pytest.approx((0.0, 0.0), abs=1e-12)

    metrics_json = RLOOMetrics(
        1.0, 0.2, 0.0, None, 1, 0, 4, 4, 0, 0, True, critic_rel_loss=0.123,
    ).to_json()
    assert metrics_json["critic_rel_loss"] == pytest.approx(0.123)

    cal = MemoryCalibrator((50_000.0, 1.0, 1.0, 1.0), (50_000.0, 1.0))
    cal.observe("actor", (1000.0, 0.0, 0.0, 0.0), base_bytes=100 << 20, peak_bytes=200 << 20, total_vram_bytes=1000 << 20, device_used_bytes=950 << 20)
    # High device_used_bytes from expandable_segments pool must not trigger pressure brake.
    assert cal.pressure_events == 0
    # True peak > 90% triggers cooldown, which recovers after 8 clean observations.
    cal.observe("actor", (1000.0, 0.0, 0.0, 0.0), base_bytes=100 << 20, peak_bytes=950 << 20, total_vram_bytes=1000 << 20, device_used_bytes=950 << 20)
    assert cal.pressure_events == 1
    for _ in range(8):
        cal.observe("actor", (1000.0, 0.0, 0.0, 0.0), base_bytes=100 << 20, peak_bytes=200 << 20, total_vram_bytes=1000 << 20, device_used_bytes=950 << 20)
    assert cal._pressure_cooldown == 0

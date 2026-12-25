from dataclasses import dataclass
from math import sqrt
from statistics import mean, pstdev

import numpy as np
import pytest

from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.critic_credit import (
    CriticCreditStep,
    adaptive_value_weights,
    extract_credit_step_arrays,
    policy_advantages_v2_numpy,
)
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
    arr = extract_credit_step_arrays(steps)
    values = np.array([terminal_y, terminal_y], dtype=np.float64)
    adv = policy_advantages_v2_numpy(
        arr.score_before, arr.in_combat, arr.battle, values,
        terminal_y=terminal_y, rloo_advantage=0.1, combat_lambda=0.95,
    )
    assert adv.tolist() == pytest.approx((0.0, 0.0), abs=1e-12)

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


def test_credit_diagnostics_add_arrays_matches_episode_add() -> None:
    rng = np.random.default_rng(7)
    ep_specs = [
        (
            (
                CriticCreditStep(0.01, False),
                CriticCreditStep(0.08, True),
                CriticCreditStep(0.25, True),
                CriticCreditStep(0.65, False),
            ),
            (True, False, True, True),
            0.85,
        ),
        (
            (
                CriticCreditStep(0.02, True),
                CriticCreditStep(0.14, False),
                CriticCreditStep(0.49, True),
                CriticCreditStep(0.75, True),
            ),
            (True, True, False, True),
            0.35,
        ),
        (
            (
                CriticCreditStep(0.04, False),
                CriticCreditStep(0.50, False),
            ),
            (False, True),
            0.60,
        ),
    ]

    scalar_diag = CreditDiagnostics()
    per_ep_array_diag = CreditDiagnostics()
    batched_array_diag = CreditDiagnostics()

    all_values: list[np.ndarray] = []
    all_advs: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_combat: list[np.ndarray] = []
    all_choices: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for credit, choices, reward in ep_specs:
        n = len(credit)
        vals = rng.uniform(0.1, 0.9, size=n)
        advs = rng.normal(0.0, 0.3, size=n)
        ep = _episode(credit, choices, reward)
        scalar_diag.add(ep, tuple(vals.tolist()), tuple(advs.tolist()))

        scores_arr = np.array([s.score_before for s in credit], dtype=np.float64)
        combat_arr = np.array([s.in_combat for s in credit], dtype=np.bool_)
        choices_arr = np.array(choices, dtype=np.bool_)
        per_ep_array_diag.add_arrays(
            values=vals, advantages=advs, scores=scores_arr,
            in_combat=combat_arr, choices=choices_arr, targets=reward,
        )

        all_values.append(vals)
        all_advs.append(advs)
        all_scores.append(scores_arr)
        all_combat.append(combat_arr)
        all_choices.append(choices_arr)
        all_targets.append(np.full(n, reward, dtype=np.float64))

    # Empty add_arrays is a no-op.
    batched_array_diag.add_arrays(
        values=np.empty(0, dtype=np.float64),
        advantages=np.empty(0, dtype=np.float64),
        scores=np.empty(0, dtype=np.float64),
        in_combat=np.empty(0, dtype=np.bool_),
        choices=np.empty(0, dtype=np.bool_),
        targets=np.empty(0, dtype=np.float64),
    )
    assert batched_array_diag.summary() == {}

    batched_array_diag.add_arrays(
        values=np.concatenate(all_values),
        advantages=np.concatenate(all_advs),
        scores=np.concatenate(all_scores),
        in_combat=np.concatenate(all_combat),
        choices=np.concatenate(all_choices),
        targets=np.concatenate(all_targets),
    )

    ref = scalar_diag.summary()
    for candidate in (per_ep_array_diag.summary(), batched_array_diag.summary()):
        for phase in ("combat", "between_combat"):
            ref_phase = ref[phase]
            cand_phase = candidate[phase]
            assert isinstance(ref_phase, dict) and isinstance(cand_phase, dict)
            for key, expected in ref_phase.items():
                actual = cand_phase[key]
                if isinstance(expected, float):
                    assert actual == pytest.approx(expected, abs=1e-12)
                else:
                    assert actual == expected
        ref_prog = ref["by_progress"]
        cand_prog = candidate["by_progress"]
        assert isinstance(ref_prog, dict) and isinstance(cand_prog, dict)
        for bucket, ref_bucket in ref_prog.items():
            cand_bucket = cand_prog[bucket]
            assert isinstance(ref_bucket, dict) and isinstance(cand_bucket, dict)
            assert cand_bucket["critic_count"] == ref_bucket["critic_count"]
            if ref_bucket["critic_explained_variance"] is None:
                assert cand_bucket["critic_explained_variance"] is None
            else:
                assert cand_bucket["critic_explained_variance"] == pytest.approx(
                    ref_bucket["critic_explained_variance"], abs=1e-12,
                )

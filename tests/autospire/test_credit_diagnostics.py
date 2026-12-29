from math import sqrt
from statistics import mean, pstdev

import numpy as np
import pytest
import torch

from autospire.training.credit_diagnostics import CreditDiagnostics
from autospire.training.rloo_credit import _critic_value_report, unpack_critic_report_stats
from autospire.training.rloo_math import RLOOMetrics


def test_gae_moments_pool_choices_but_critic_observes_forced_steps() -> None:
    stats = CreditDiagnostics()
    assert stats.summary() == {}
    stats.add_arrays(
        values=np.array([0.8, 0.7]), advantages=np.array([0.1, 0.2]),
        in_combat=np.array([True, True]), choices=np.array([True, False]), targets=1.0,
    )
    stats.add_arrays(
        values=np.array([0.5]), advantages=np.array([-0.3]),
        in_combat=np.array([True]), choices=np.array([True]), targets=0.0,
    )
    row = stats.summary()["combat"]
    assert isinstance(row, dict)
    assert row["decision_count"] == 2
    assert row["advantage_rms"] == pytest.approx(sqrt((0.1 ** 2 + 0.3 ** 2) / 2))
    assert row["critic_count"] == 3
    assert row["critic_prediction_mean"] == pytest.approx(mean([0.8, 0.7, 0.5]))
    assert row["critic_prediction_std"] == pytest.approx(pstdev([0.8, 0.7, 0.5]))
    assert row["critic_target_mean"] == pytest.approx(mean([1.0, 1.0, 0.0]))
    assert row["critic_target_std"] == pytest.approx(pstdev([1.0, 1.0, 0.0]))
    assert row["critic_bias"] == pytest.approx(0.0)
    assert row["critic_mae"] == pytest.approx(1 / 3)
    empty = stats.summary()["between_combat"]
    assert isinstance(empty, dict)
    assert empty["decision_count"] == 0
    assert empty["critic_mae"] is empty["advantage_rms"] is None


def test_gradient_metrics_report_both_clips() -> None:
    metrics = RLOOMetrics(
        1.0, 0.2, None, 1, 0, 4, 4, True,
        actor_gradient_norm=1.0, actor_gradient_clip_scale=1.0,
        critic_gradient_norm=6.0, critic_gradient_clip_scale=0.25,
    ).to_json()
    assert metrics["actor_gradient_norm"] == 1.0 and metrics["actor_gradient_clip_scale"] == 1.0
    assert metrics["critic_gradient_norm"] == 6.0 and metrics["critic_gradient_clip_scale"] == 0.25


def test_bce_gradients_and_phase_metrics_include_all_rows_across_microbatches() -> None:
    probabilities = torch.tensor([0.25, 0.25, 0.5, 0.75, 0.5])
    logits = probabilities.logit().requires_grad_()
    targets = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0])
    domains = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
    rows = []
    for part in (slice(0, 1), slice(1, 5)):
        loss, stats = _critic_value_report(logits[part], torch.stack((targets[part], domains[part])), 5)
        loss.backward()
        rows.append(stats)
    torch.testing.assert_close(logits.grad, (probabilities - targets) / 5)
    overall, combat, between = unpack_critic_report_stats(torch.cat(rows).sum(0).tolist())
    assert (overall.count, combat.count, between.count) == (5, 2, 3)
    for record, part in ((overall, slice(None)), (combat, slice(0, 2)), (between, slice(2, 5))):
        p, y = probabilities[part].numpy(), targets[part].numpy()
        assert record.brier_score == pytest.approx(np.mean((p - y) ** 2))
        assert record.value_loss == pytest.approx(-np.where(y, np.log(p), np.log(1 - p)).mean())
        assert record.explained_variance == pytest.approx(1 - np.var(p - y) / np.var(y), abs=1e-6)


def test_constant_targets_have_no_ev_and_extreme_logits_use_stable_bce() -> None:
    logits = torch.tensor([-1000.0, 1000.0], requires_grad=True)
    loss, stats = _critic_value_report(logits, torch.ones(2, 2), 2)
    assert loss.item() == 500.0
    overall, combat, between = unpack_critic_report_stats(stats[0].tolist())
    assert overall == combat and overall.explained_variance is None
    assert overall.brier_score == 0.5
    assert between.value_loss is between.brier_score is between.explained_variance is None

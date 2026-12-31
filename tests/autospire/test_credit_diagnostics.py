from math import sqrt
from statistics import mean, pstdev

import numpy as np
import pytest
import torch

from autospire.config import CriticConfig
from autospire.torch_model.critic import CriticHead, CriticOutput, hl_gauss_target_probs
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


def test_hl_gauss_and_aux_losses_accumulate_equal_weight_across_microbatches() -> None:
    cfg = CriticConfig(layers=1, hl_gauss_bins=16, value_min=-0.5, value_max=7.5)
    critic = CriticHead(16, heads=2, move_count=1, feed_forward_width=32, config=cfg)
    n = 5
    value_logits = torch.randn(n, cfg.hl_gauss_bins, requires_grad=True)
    macro_value_logits = torch.randn(n, cfg.hl_gauss_bins, requires_grad=True)
    win_probs = torch.tensor([0.25, 0.25, 0.5, 0.75, 0.5])
    win_logit = win_probs.logit().requires_grad_()
    floors_logit = torch.zeros(n, requires_grad=True)
    hp_logit = torch.zeros(n, requires_grad=True)

    lambda_returns = torch.tensor([4.5, 0.2, 0.1, 5.2, 4.8])
    macro_returns = torch.tensor([4.5, 0.2, 0.2, 5.0, 4.6])
    win_targets = torch.tensor([1.0, 0.0, 0.0, 1.0, 1.0])
    rem_floors = torch.tensor([0.8, 0.6, 0.4, 0.2, 0.1])
    end_hp = torch.tensor([0.9, 0.5, 0.0, 0.0, 0.0])
    domains = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
    metadata = torch.stack((lambda_returns, macro_returns, win_targets, rem_floors, end_hp, domains))

    rows = []
    for part in (slice(0, 2), slice(2, 5)):
        out = CriticOutput(
            value_logits[part], macro_value_logits[part], win_logit[part], floors_logit[part], hp_logit[part],
        )
        loss, stats = _critic_value_report(critic, out, cfg, metadata[:, part], float(n))
        loss.backward()
        rows.append(stats)

    assert value_logits.grad is not None and torch.isfinite(value_logits.grad).all()
    assert macro_value_logits.grad is not None and macro_value_logits.grad[:2].abs().max().item() == 0.0
    assert macro_value_logits.grad[2:].abs().max().item() > 0.0
    assert win_logit.grad is not None
    torch.testing.assert_close(win_logit.grad, (win_probs - win_targets) * cfg.win_aux_weight / n, atol=1e-6, rtol=1e-5)
    assert hp_logit.grad is not None
    assert hp_logit.grad[2:].abs().max().item() == 0.0

    overall, combat, between = unpack_critic_report_stats(torch.cat(rows).sum(0).tolist())
    assert (overall.count, combat.count, between.count) == (5, 2, 3)
    assert overall.value_loss is not None and overall.value_loss > 0
    assert overall.win_loss is not None and overall.win_loss > 0
    assert overall.floors_loss is not None and overall.floors_loss > 0
    assert overall.hp_loss is not None and overall.hp_loss > 0
    target_probs = hl_gauss_target_probs(lambda_returns, critic.bin_edges, cfg.hl_gauss_sigma_ratio)
    torch.testing.assert_close(target_probs.sum(dim=-1), torch.ones(n), atol=1e-5, rtol=1e-5)
    for record, part in ((overall, slice(None)), (combat, slice(0, 2)), (between, slice(2, 5))):
        p, y = win_probs[part].numpy(), win_targets[part].numpy()
        assert record.brier_score == pytest.approx(np.mean((p - y) ** 2))
        assert record.explained_variance == pytest.approx(1 - np.var(p - y) / np.var(y), abs=1e-6)


def test_constant_targets_have_no_ev_and_extreme_win_logits_are_finite() -> None:
    cfg = CriticConfig(layers=1, hl_gauss_bins=8, value_min=-0.5, value_max=7.5)
    critic = CriticHead(16, heads=2, move_count=1, feed_forward_width=32, config=cfg)
    out = CriticOutput(
        value_logits=torch.zeros((2, 8), requires_grad=True),
        macro_value_logits=torch.zeros((2, 8), requires_grad=True),
        win_logit=torch.tensor([-1000.0, 1000.0], requires_grad=True),
        floors_logit=torch.zeros(2, requires_grad=True),
        hp_logit=torch.zeros(2, requires_grad=True),
    )
    meta = torch.stack((
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 1.0]),
        torch.tensor([0.2, 0.2]),
        torch.tensor([0.5, 0.5]),
        torch.tensor([1.0, 1.0]),
    ))
    loss, stats = _critic_value_report(critic, out, cfg, meta, 2.0)
    assert torch.isfinite(loss)
    overall, combat, between = unpack_critic_report_stats(stats[0].tolist())
    assert overall == combat and overall.explained_variance is None
    assert overall.brier_score == 0.5
    assert between.value_loss is between.brier_score is between.explained_variance is None


def test_per_act_buckets_and_exit_jump_diagnostics() -> None:
    stats = CreditDiagnostics()
    stats.add_arrays(
        values=np.array([0.8, 0.6, 0.9, 0.5]),
        advantages=np.array([0.1, 0.2, 0.3, 0.0]),
        in_combat=np.array([True, False, False, False]),
        choices=np.array([True, True, True, True]),
        targets=1.0,
        acts=np.array([1, 2, 3, 0]),
    )
    stats.add_arrays(
        values=np.array([0.2, 0.3, 0.4]),
        advantages=np.array([-0.1, -0.2, 0.0]),
        in_combat=np.array([True, False, False]),
        choices=np.array([True, True, True]),
        targets=0.0,
        acts=np.array([1, 2, -1]),
    )
    stats.add_combat_exit_jumps(np.array([0.3, 0.05]))
    summary = stats.summary()
    act1 = summary["act1"]
    act2 = summary["act2"]
    act3 = summary["act3"]
    assert isinstance(act1, dict) and isinstance(act2, dict) and isinstance(act3, dict)
    assert act1["critic_count"] == 2
    assert act1["critic_brier"] == pytest.approx((0.2**2 + 0.2**2) / 2)
    assert act1["critic_explained_variance"] == pytest.approx(1 - 0.04 / 0.25)
    assert act2["critic_count"] == 2
    assert act3["critic_count"] == 1
    assert act3["critic_explained_variance"] is None
    assert stats.combat_exit_value_jump == pytest.approx((0.3 + 0.05) / 2)

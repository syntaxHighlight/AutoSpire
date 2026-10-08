from dataclasses import replace

import pytest
import torch

from autospire.training.rl.ppo import PPOConfig, advantages, update
from autospire.training.rl.rollout import GameSession, ParallelCollector, RolloutCollector
from tests.training.rl.test_rollout import FixtureEngine, game_actor


def test_gae_bootstraps_cutoffs_but_not_terminal_or_parallel_lane():
    actor = game_actor()
    session = GameSession(FixtureEngine)
    rows = RolloutCollector(session, 42).collect(actor, 3)
    rows = [replace(rows[0], reward=1, value=2, next_value=3),
            replace(rows[1], reward=2, value=3, next_value=999, terminated=True),
            replace(rows[2], reward=4, value=1, next_value=5, truncated=True),
            replace(rows[2], reward=100, value=1, next_value=50, truncated=True)]
    advantage, returns = advantages(rows, gamma=0.5, gae_lambda=1)
    torch.testing.assert_close(advantage, torch.tensor([0.0, -1.0, 5.5, 124.0]))
    torch.testing.assert_close(returns, torch.tensor([2.0, 2.0, 6.5, 125.0]))
    session.close()


def test_parallel_ppo_updates_parameters_with_finite_metrics():
    torch.set_num_threads(2)
    actor = game_actor()
    collector = ParallelCollector(FixtureEngine, num_envs=2, seed=42)
    try:
        rows = collector.collect(actor, 6)
        assert len(rows) == 6
        assert rows[2].truncated and rows[5].truncated
        assert len(collector.episodes) == 2
        original = actor.value_head[-1].weight.detach().clone()
        metrics = update(actor, torch.optim.Adam(actor.parameters(), lr=1e-3), rows,
                         PPOConfig(epochs=2, minibatch_size=2))
        assert metrics['updates'] > 0
        assert not torch.equal(original, actor.value_head[-1].weight)
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    finally:
        collector.close()


@pytest.mark.parametrize('options', [{'gamma': 1.1}, {'learning_rate': float('nan')},
                                    {'minibatch_size': 0}])
def test_ppo_rejects_invalid_options(options):
    with pytest.raises(ValueError):
        PPOConfig(**options).validate()


def test_critic_diagnostics_omit_undefined_explained_variance():
    actor = game_actor()
    collector = ParallelCollector(FixtureEngine, num_envs=1, seed=42)
    try:
        rows = collector.collect(actor, 1)
        rows = [replace(rows[0], reward=1, value=0, terminated=True)]
        metrics = update(actor, torch.optim.Adam(actor.parameters(), lr=0), rows,
                         PPOConfig(epochs=1, minibatch_size=1))
        assert metrics['explained_variance_defined'] == 0
        assert 'explained_variance' not in metrics
        assert 'value_error_relative' not in metrics
        assert metrics['value_error_rmse'] == 1
        assert metrics['returns_mean'] == 1
    finally:
        collector.close()


def test_early_stop_reports_kl_of_rejected_minibatch():
    actor = game_actor()
    collector = ParallelCollector(FixtureEngine, num_envs=1, seed=42)
    try:
        rows = collector.collect(actor, 1)
        rows = [replace(rows[0], log_prob=rows[0].log_prob - 2)]
        metrics = update(actor, torch.optim.Adam(actor.parameters(), lr=1e-3), rows,
                         PPOConfig(epochs=1, minibatch_size=1))
        assert metrics['updates'] == 0
        assert metrics['kl_early_stop'] == 1
        assert metrics['stopping_kl'] > 0.02
        assert metrics['planned_updates'] == 1
        assert metrics['update_completion_percent'] == 0
        assert metrics['stopping_kl_ratio'] == pytest.approx(metrics['stopping_kl'] / 0.03)
    finally:
        collector.close()

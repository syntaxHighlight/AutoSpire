"""Algorithm-independent sampling, evaluation and metric regressions."""

import threading

import pytest

from autospire.training.rl.evaluation import compare
from autospire.training.rl.rollout import CHARACTERS, EpisodeResult, ParallelCollector
from tests.training.rl.test_rollout import FixtureEngine, game_actor


def test_engine_io_is_concurrent_not_sequential():
    barrier = threading.Barrier(2, timeout=5)
    class ConcurrentEngine(FixtureEngine):
        def submit(self, prefix, *, revision):
            barrier.wait()
            return super().submit(prefix, revision=revision)
    collector = ParallelCollector(ConcurrentEngine, num_envs=2, seed=3)
    try:
        rows = collector.collect(game_actor(), 2)
        assert len(rows) == 2 and all(row.truncated for row in rows)
    finally:
        collector.close()


def test_paired_evaluation_character_regression_and_improvement():
    def results(floors):
        return [EpisodeResult(c, str(i), False, floors(c), 1, 1, 2, 0)
                for c in CHARACTERS for i in range(20)]
    before = results(lambda c: 5)
    after = results(lambda c: 8)
    report = compare(before, after, seed=42, bootstrap_samples=100)
    assert report['verdict'] == 'improved'
    assert report['macro']['floors']['delta'] == 3
    after = results(lambda c: 4 if c == 'Silent' else 10)
    assert compare(before, after, seed=42, bootstrap_samples=100)['verdict'] == 'character_regression'
    with pytest.raises(ValueError, match='paired'):
        compare(before, after[:-1], seed=42)


def test_no_completed_games_does_not_log_a_false_zero_win_rate():
    from autospire.training.rl.metrics import episode_metrics
    assert episode_metrics([], 'rl/training_games') == {'rl/training_games/completed_games': 0.0}

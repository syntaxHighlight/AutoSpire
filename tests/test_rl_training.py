import json
import threading
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from test_rollout import FixtureEngine, game_actor

from autospire.ppo import PPOConfig
from autospire.rl_evaluation import compare
from autospire.rl_training import TrainConfig, read_config, run_training
from autospire.rollout import CHARACTERS, EpisodeResult, ParallelCollector


def configuration(tmp_path):
    model = tmp_path / 'imitation'
    game_actor().policy.save_pretrained(model)
    return TrainConfig(model=str(model), output=str(tmp_path / 'rl'), rounds=2, num_envs=2,
                       rollout_size=6, eval_every=1, eval_games_per_character=1,
                       bootstrap_samples=50, trackio=False,
                       ppo=PPOConfig(epochs=1, minibatch_size=2))


@pytest.mark.parametrize('guard,controller', [(False, 'disabled'), (True, 'visible-v1')])
def test_training_entrypoint_evaluation_checkpoint_resume(tmp_path, guard, controller):
    config = replace(configuration(tmp_path), rest_site_guard=guard,
                     crystal_controller=controller)
    result = run_training(config, factory=FixtureEngine)
    assert result['round'] == 2 and result['actions'] == 12
    assert result['verdict'] == 'insufficient_evidence'
    baseline = json.loads((Path(config.output) / 'baseline.json').read_text())
    assert baseline['rest_site_guard'] is guard
    assert baseline['crystal_controller'] == controller
    candidate = json.loads((Path(config.output) / 'evaluation-000002.json').read_text())
    assert candidate['crystal_controller'] == controller
    with pytest.raises(ValueError, match='resume configuration mismatch'):
        run_training(replace(config, crystal_controller=('visible-v1' if controller == 'disabled'
                                                          else 'disabled')),
                     resume=True, factory=FixtureEngine)
    with pytest.raises(ValueError, match='resume configuration mismatch'):
        run_training(replace(config, rest_site_guard=not guard), resume=True, factory=FixtureEngine)
    directory = tmp_path / 'rl'
    checkpoint = torch.load(directory / 'checkpoint.pt', weights_only=True)
    assert checkpoint['round'] == 2
    assert len(json.loads((directory / 'baseline.json').read_text())['episodes']) == 5
    original_initial = (directory / 'initial.pt').read_bytes()
    result = run_training(replace(config, rounds=3), factory=FixtureEngine, resume=True)
    assert result['actions'] == 18 and result['round'] == 3
    assert (directory / 'initial.pt').read_bytes() == original_initial
    with pytest.raises(ValueError, match='not empty'):
        run_training(config, factory=FixtureEngine)
    with pytest.raises(ValueError, match='configuration mismatch'):
        run_training(replace(config, rounds=4, num_envs=1), factory=FixtureEngine, resume=True)


def test_engine_fault_preserves_complete_checkpoint_and_records_failure(tmp_path):
    config = replace(configuration(tmp_path), eval_every=0)
    with pytest.raises(RuntimeError, match='crashed'):
        run_training(config, factory=lambda: FixtureEngine(fail_at=2))
    directory = tmp_path / 'rl'
    checkpoint = torch.load(directory / 'checkpoint.pt', weights_only=True)
    assert checkpoint['round'] == 0 and checkpoint['actions'] == 0
    failure = json.loads((directory / 'failure.json').read_text())
    assert failure['phase'] == 'sampling'
    assert failure['discarded_sampling_actions'] == 2
    result = run_training(config, factory=FixtureEngine, resume=True)
    assert result['round'] == 2
    assert result['episodes'] > 0
    metrics = json.loads((directory / 'metrics.json').read_text())
    assert all(int(game['seed'].rsplit('-', 1)[1]) >= config.rollout_size
               for metric in metrics for game in metric['completed_games'])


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


@pytest.mark.parametrize('contents', ['num_envs: 0', 'num_envs: true', 'unknown: 1',
                                     'rounds: 1\nrounds: 2', 'ppo: {gamma: .nan}',
                                     'crystal_controller: unknown'])
def test_bad_yaml_is_rejected(tmp_path, contents):
    path = tmp_path / 'config.yaml'
    path.write_text(contents)
    with pytest.raises(ValueError):
        read_config(path)


def test_config_roundtrip(tmp_path):
    import yaml
    config = configuration(tmp_path)
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(asdict(config)))
    assert read_config(path) == config


def test_failed_update_never_overwrites_complete_checkpoint(tmp_path, monkeypatch):
    import autospire.rl_training as training
    config = replace(configuration(tmp_path), eval_every=0)
    original_update = training.update
    def failed_update(actor, optimizer, batch, options):
        original_update(actor, optimizer, batch, options)
        raise RuntimeError('failed after partial optimizer work')
    monkeypatch.setattr(training, 'update', failed_update)
    with pytest.raises(RuntimeError, match='partial optimizer'):
        training.run_training(config, factory=FixtureEngine)
    checkpoint = torch.load(tmp_path / 'rl/checkpoint.pt', weights_only=True)
    assert checkpoint['round'] == 0
    initial = torch.load(tmp_path / 'rl/initial.pt', weights_only=True)
    for name, value in initial['model'].items():
        torch.testing.assert_close(value, checkpoint['actor']['policy.' + name], rtol=0, atol=0)


def test_resume_retries_evaluation_after_update_already_saved(tmp_path, monkeypatch):
    import autospire.rl_training as training
    config = replace(configuration(tmp_path), rounds=1)
    original_evaluate = training.evaluate
    calls = 0
    def broken_candidate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('candidate evaluation failed')
        return original_evaluate(*args, **kwargs)
    monkeypatch.setattr(training, 'evaluate', broken_candidate)
    with pytest.raises(RuntimeError, match='candidate evaluation'):
        training.run_training(config, factory=FixtureEngine)
    checkpoint = torch.load(tmp_path / 'rl/checkpoint.pt', weights_only=True)
    assert checkpoint['round'] == 1
    result = training.run_training(config, factory=FixtureEngine, resume=True)
    assert result['round'] == 1 and result['verdict'] == 'insufficient_evidence'
    assert calls == 3  # Cached baseline, only the interrupted candidate evaluation reruns.


def test_frozen_initial_artifact_tampering_rejected(tmp_path):
    config = replace(configuration(tmp_path), eval_every=0)
    run_training(config, factory=FixtureEngine)
    with (tmp_path / 'rl/initial.pt').open('ab') as output:
        output.write(b'tampered')
    with pytest.raises(ValueError, match='frozen initial'):
        run_training(replace(config, rounds=3), factory=FixtureEngine, resume=True)


def test_interrupt_finishes_current_update_then_stops_at_checkpoint(tmp_path, monkeypatch):
    import signal

    import autospire.rl_training as training
    config = replace(configuration(tmp_path), eval_every=0, rounds=3)
    original_update = training.update
    def stopping_update(*args, **kwargs):
        signal.raise_signal(signal.SIGINT)
        return original_update(*args, **kwargs)
    monkeypatch.setattr(training, 'update', stopping_update)
    result = training.run_training(config, factory=FixtureEngine)
    assert result['status'] == 'stopped' and result['round'] == 1
    state = torch.load(tmp_path / 'rl/checkpoint.pt', weights_only=True)
    assert state['round'] == 1 and state['actions'] == config.rollout_size
    monkeypatch.setattr(training, 'update', original_update)
    result = training.run_training(config, factory=FixtureEngine, resume=True)
    assert result['round'] == 3


def test_trackio_keeps_bounded_overview_and_diagnostics_with_full_json(tmp_path, monkeypatch):
    import autospire.rl_training as training
    monitors = []
    class RecordingMonitor:
        def __init__(self, output, config, resume=False):
            self.config, self.resume = config, resume
            self.records = []
            self.closed = False
            monitors.append(self)
        def log(self, values, step):
            self.records.append((step, values))
        def close(self):
            self.closed = True
    monkeypatch.setattr(training, 'LocalMonitor', RecordingMonitor)
    config = replace(configuration(tmp_path), rounds=1, trackio=True)
    training.run_training(config, factory=FixtureEngine)
    monitor = monitors[0]
    assert monitor.closed and not monitor.resume
    assert monitor.config['logging'] == {
        'diagnostics': True, 'dashboard': True, 'project': 'autospire-rl',
    }
    logged = {key: value for _, row in monitor.records for key, value in row.items()}
    assert set(logged) == {
        'overview/floors_initial', 'overview/floors_current',
        'overview/win_rate_initial', 'overview/win_rate_current',
        'overview/approximate_kl', 'overview/explained_variance',
        'overview/actions_per_second', 'diagnostics/update_completion_percent',
        'diagnostics/stopping_kl_ratio', 'diagnostics/value_error_relative',
    }
    assert logged['overview/actions_per_second'] > 0
    assert logged['overview/floors_initial'] == logged['overview/floors_current']
    assert logged['overview/win_rate_current'] == 0
    assert all(step == 1 for step, row in monitor.records if 'overview/approximate_kl' in row)
    history = json.loads((Path(config.output) / 'metrics.json').read_text())
    assert 'policy_loss' in history[0] and 'probe/value_drift_rms' in history[0]
    comparison = json.loads((Path(config.output) / 'comparison-000001.json').read_text())
    assert 'Silent' in comparison['characters']
    training.run_training(replace(config, rounds=2, dashboard=False), factory=FixtureEngine,
                          resume=True)
    assert monitors[1].resume and not monitors[1].config['logging']['dashboard']
    assert monitors[1].closed
    assert any(step == 2 and 'overview/floors_current' in row
               for step, row in monitors[1].records)


def test_no_completed_games_does_not_log_a_false_zero_win_rate():
    from autospire.rl_training import episode_metrics
    assert episode_metrics([], 'rl/training_games') == {'rl/training_games/completed_games': 0.0}


def test_diagnostics_do_not_change_training_and_allow_resume_toggle(tmp_path):
    config = replace(configuration(tmp_path), eval_every=0, probe_every=1, probe_samples=2)
    run_training(config, factory=FixtureEngine)
    enabled = torch.load(tmp_path / 'rl/checkpoint.pt', weights_only=True)
    original_probe = (tmp_path / 'rl/diagnostic-samples.json').read_bytes()
    no_probes = replace(config, output=str(tmp_path / 'without-probes'), diagnostics=False)
    run_training(no_probes, factory=FixtureEngine)
    disabled = torch.load(tmp_path / 'without-probes/checkpoint.pt', weights_only=True)
    for key in enabled['actor']:
        torch.testing.assert_close(enabled['actor'][key], disabled['actor'][key], rtol=0, atol=0)
    assert not (tmp_path / 'without-probes/diagnostic-samples.json').exists()
    assert enabled['history'][-1]['probe/samples'] == 2
    run_training(replace(config, rounds=3, diagnostics=False), factory=FixtureEngine, resume=True)
    assert (tmp_path / 'rl/diagnostic-samples.json').read_bytes() == original_probe
    run_training(replace(config, rounds=4), factory=FixtureEngine, resume=True)
    state = torch.load(tmp_path / 'rl/checkpoint.pt', weights_only=True)
    assert state['history'][-1]['probe/anchor_round'] == 0


def test_compile_entrypoint_checkpoint_and_eager_resume(tmp_path):
    torch.compiler.reset()
    try:
        config = replace(configuration(tmp_path), eval_every=0, rounds=1,
                         compile=True, compile_backend='aot_eager', probe_every=1)
        run_training(config, factory=FixtureEngine)
        state = torch.load(tmp_path / 'rl/checkpoint.pt', weights_only=True)
        assert state['round'] == 1 and state['updates'] > 0
        assert not any('_orig_mod' in key for key in state['actor'])
        assert 'probe/value_mean' in state['history'][0]
        run_training(replace(config, rounds=2, compile=False), factory=FixtureEngine, resume=True)
        restored = torch.load(tmp_path / 'rl/checkpoint.pt', weights_only=True)
        assert restored['round'] == 2
    finally:
        torch.compiler.reset()

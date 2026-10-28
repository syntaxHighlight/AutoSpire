"""Checkpoint phases connect real optimizer updates and resumable native evaluation."""

import argparse
import hashlib
import json
import random
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from cli import train
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun
from policy.scene_trace import PolicyStep, SceneTracePolicy, TraceStep
from training import evaluation, game_evaluation, trainer
from training.config import parse_args, resolved_config
from training.data import replay
from training.data.dataset import TraceDataset
from training.evaluation import (
    EvaluationConfig,
    EvaluationEngine,
    EvaluationPolicy,
    EvaluationReport,
)
from training.model_setup import model_config


@pytest.fixture(params=('manifest', 'prepared_sql'))
def workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
             request: pytest.FixtureRequest) -> tuple[Path, Path, list[str]]:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    step = TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    inputs = TraceDataset(((step, step), (step,)), (0, 1), (),
                          Vocabulary.from_observations([observation]), 'workflow-fixture-v1')
    source, output = tmp_path / 'data', tmp_path / 'run'
    source.mkdir()
    manifest = {'runs': [dict(
        seed_hash=hashlib.sha256(b'train-seed').hexdigest(),
        player_group=hashlib.sha256(b'train-player').hexdigest(),
    )]}
    if request.param == 'prepared_sql':
        (source / 'preprocessing.sqlite3').touch()
        monkeypatch.setattr('training.preprocessing.loading.read_manifest', lambda directory: manifest)
    else:
        (source / 'trace-manifest.json').write_text(json.dumps(manifest))

    def prepared(directory: Path, *,
                 on_progress: Callable[[int, int], None] | None = None) -> TraceDataset:
        assert directory == source
        return inputs

    def native_identity(args: argparse.Namespace) -> str:
        return 'workflow-native-runtime'

    # Source admission/continuity are tested separately. Here an in-memory
    # fixture keeps real encoding, gradient updates and optimizer/checkpoint I/O.
    monkeypatch.setattr('training.data.replay.prepare_trace_inputs', prepared)
    monkeypatch.setattr(game_evaluation, 'prepare_engine', native_identity)

    def forbidden_evaluate(*args: object, **kwargs: object) -> dict[str, Any]:
        raise AssertionError('training invoked offline validation')

    monkeypatch.setattr(trainer, 'evaluate', forbidden_evaluate)
    args = ['--set', f'data.dataset={source}',
        '--set', f'output.directory={output}',
        '--set', 'data.catalog=""',
            '--set', 'model.scene.width=8',
            '--set', 'model.scene.heads=2',
            '--set', 'model.trace.sdpa.heads=2',
            '--set', 'model.scene.layers=1',
            '--set', 'model.trace.layers=1',
            '--set', 'model.scene.summary_tokens=2',
            '--set', 'runtime.cpu_threads=2',
            '--set', 'optimizer.name=muon',
            '--set', 'training.epochs=2',
            '--set', 'training.batching.max_trajectories=2',
            '--set', 'evaluation.games_per_character=1',
            '--set', 'evaluation.engine_workers=2',
            '--set', 'logging.tensorboard=false',
            '--set', 'logging.trackio=false']
    return source, output, args


@pytest.mark.parametrize('backend', ['process', 'thread'])
def test_low_budget_prefetch_preserves_training_weights(
    workflow: tuple[Path, Path, list[str]],
    backend: str,
) -> None:
    _, output, args = workflow
    reduced = args + ['--set', 'training.epochs=1',
        '--set', 'training.batching.max_trajectories=1',
        '--set', 'evaluation.enabled=false',
                      '--set', 'runtime.scene_batching.max_scenes=2',
                      '--set', 'runtime.scene_batching.max_entity_slots=256',
                      '--set', 'runtime.scene_batching.max_attention_cells=32768',
                      '--set', 'runtime.cpu_threads=1']
    assert train.main(reduced + ['--set', 'training.loader.workers=0']) == 0
    baseline = torch.load(output / 'checkpoints/trace-latest.pt', weights_only=True)
    prefetched_output = output.with_name('prefetched')
    assert train.main(reduced + ['--set', f'output.directory={prefetched_output}',
        '--set', 'training.loader.workers=1',
        '--set', f'training.loader.backend={backend}',
                                 '--set', 'training.loader.prefetch_batches=1']) == 0
    prefetched = torch.load(prefetched_output / 'checkpoints/trace-latest.pt', weights_only=True)
    assert baseline['global_updates'] == prefetched['global_updates'] == 2
    assert baseline['position'] == prefetched['position']
    for name, parameter in baseline['model'].items():
        torch.testing.assert_close(parameter, prefetched['model'][name], rtol=0, atol=0)


class NativeGames:
    """Finished native observations, while retaining the actual resume journal."""

    def __init__(self, events: list[str], interrupt_once: bool = False) -> None:
        self.events = events
        self.interrupt_once = interrupt_once
        self.active_epoch = ''
        self.starts: list[tuple[str, str, str]] = []
        self.closed = 0
        self.expected_seed_hashes = frozenset({hashlib.sha256(b'train-seed').hexdigest()})
        self.expected_player_groups = frozenset({hashlib.sha256(b'train-player').hexdigest()})

    def factory(self, engine: Path, timeout: float) -> EvaluationEngine:
        owner = self

        class Native:
            def request(self, command: dict[str, Any]) -> dict[str, Any]:
                assert command['cmd'] == 'start_run'
                owner.starts.append((owner.active_epoch, command['character'], command['seed']))
                return dict(decision='game_over', victory=command['character'] == 'IRONCLAD',
                            context=dict(act=1, floor=1, room_type='Ancient'))

            def close(self) -> None:
                owner.closed += 1

        return Native()

    def evaluate(self, model: EvaluationPolicy, config: EvaluationConfig, *, engine: Path,
                 output_dir: Path, checkpoint_identity: str,
                 training_seed_hashes: frozenset[str], training_player_groups: frozenset[str],
                 engine_identity: str | None = None,
                 on_progress: Callable[[EvaluationReport], None] | None = None) -> EvaluationReport:
        self.active_epoch = output_dir.name.split('-')[1]
        self.events.append('games:' + self.active_epoch)
        assert training_seed_hashes == self.expected_seed_hashes
        assert training_player_groups == self.expected_player_groups

        def progress(report: EvaluationReport) -> None:
            if on_progress is not None:
                on_progress(report)
            if self.interrupt_once and report.results:
                self.interrupt_once = False
                raise KeyboardInterrupt

        return evaluation.evaluate_games(
            model, config, engine=engine, output_dir=output_dir,
            checkpoint_identity=checkpoint_identity, training_seed_hashes=training_seed_hashes,
            training_player_groups=training_player_groups, engine_identity=engine_identity,
            on_progress=progress, engine_factory=self.factory)


def test_interrupted_games_resume_before_training_and_preserve_global_update_steps(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    events: list[str] = []
    games = NativeGames(events, interrupt_once=True)
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    original_update = trainer.update
    original_log = TrackingRun.log
    logged: set[str] = set()

    def log(tracking: TrackingRun, metrics: Mapping[str, object], step: int) -> bool:
        logged.update(metrics)
        return original_log(tracking, metrics, step)

    monkeypatch.setattr(TrackingRun, 'log', log)

    def update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
               batches: Iterable[list[tuple[PolicyStep, ...]]]) -> dict[str, float | int]:
        events.append('train')
        return original_update(model, optimizers, batches)

    monkeypatch.setattr(trainer, 'update', update)
    assert train.main(args) == 130
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    interrupted = torch.load(checkpoint, weights_only=True)
    assert interrupted['phase'] == 'games'
    assert interrupted['signature']['workflow'] == 'progress-return-advantage-v1'
    assert interrupted['epoch'] == 0
    assert interrupted['position'] == 2
    assert interrupted['global_updates'] == interrupted['updates'] == 1
    assert 'validation' not in interrupted
    journals = list((output / 'evaluations').glob('*/evaluation.json'))
    assert len(journals) == 1
    partial = json.loads(journals[0].read_text())
    assert len(partial['results']) == 1
    completed = partial['results'][0]
    assert not partial['complete']
    assert events == ['train', 'games:0001']
    before_resume = len(games.starts)
    events.clear()

    assert train.main(args + ['--resume', 'latest']) == 0
    assert events == ['games:0001', 'train', 'games:0002']
    epoch_one_restarts = [(character, seed) for epoch, character, seed in games.starts[before_resume:]
                          if epoch == '0001']
    assert len(epoch_one_restarts) == 4
    assert (completed['character'], completed['seed']) not in epoch_one_restarts
    assert games.closed == len(games.starts)
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert [row['epoch'] for row in report['epochs']] == [1, 2]
    assert [row['global_updates'] for row in report['epochs']] == [1, 2]
    assert [row['optimizer_updates'] for row in report['epochs']] == [1, 1]
    assert report['train_runs'] == 2
    assert 'validation_runs' not in report
    assert all('validation' not in row and row['effective_actions'] == 3 for row in report['epochs'])
    assert all(row['autonomous_evaluation']['complete'] for row in report['epochs'])
    assert all(row['autonomous_evaluation']['metrics']['games'] == 5 for row in report['epochs'])
    assert all(row['autonomous_evaluation']['metrics']['macro_win_rate'] == 0.2
               for row in report['epochs'])
    assert any(key.startswith('evaluation/') for key in logged)
    assert not any(key.startswith('validation/') for key in logged)
    for epoch in (1, 2):
        state = torch.load(output / 'checkpoints' / f'trace-epoch-{epoch:04d}.pt', weights_only=True)
        assert state['epoch'] == state['global_updates'] == epoch
        assert state['phase'] == 'training'
        assert state['position'] == 0
        assert 'validation' not in state
        assert state['report']['epochs'] == report['epochs'][:epoch]
        assert len(state['optimizers']) == 2
        adamw = state['optimizers'][1]
        assert {int(value['step']) for value in adamw['state'].values()} == {epoch}
    completed_journal = json.loads(journals[0].read_text())
    assert completed_journal['complete']
    assert len(completed_journal['results']) == 5
    latest = torch.load(checkpoint, weights_only=True)
    epoch_two = torch.load(output / 'checkpoints' / 'trace-epoch-0002.pt', weights_only=True)
    for name, value in latest['model'].items():
        torch.testing.assert_close(value, epoch_two['model'][name], rtol=0, atol=0)


@pytest.mark.parametrize('changed,expected_games', [
    (['--set', 'evaluation.timeout_seconds=900',
        '--set', 'evaluation.request_timeout_seconds=15'], 5),
    (['--set', 'evaluation.games_per_character=2'], 10),
    (['--set', 'evaluation.every_epochs=2'], 0),
    (['--set', 'evaluation.enabled=false'], 0),
])
def test_interrupted_games_accept_new_evaluation_config_without_repeating_training(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
    changed: list[str], expected_games: int,
) -> None:
    _, output, args = workflow
    args += ['--set', 'training.epochs=1']
    games = NativeGames([], interrupt_once=True)
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    assert train.main(args) == 130
    checkpoint = output / 'checkpoints/trace-latest.pt'
    interrupted = torch.load(checkpoint, weights_only=True)
    journal, = (output / 'evaluations').glob('*/evaluation.json')
    partial = journal.read_bytes()
    starts = len(games.starts)
    # Runtime fields recorded by existing checkpoints are also ignored.
    interrupted['signature'].update(eval_games=1, eval_timeout=1800., eval_enabled=True,
                                    evaluation_engine='previous-engine')
    torch.save(interrupted, checkpoint)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('resume repeated an already completed training update')

    monkeypatch.setattr(trainer, 'update', forbidden)
    assert train.main(args + ['--resume', 'latest', *changed]) == 0
    completed = torch.load(checkpoint, weights_only=True)
    assert completed['epoch'] == completed['global_updates'] == 1
    for actual, saved in zip(completed['optimizers'], interrupted['optimizers'], strict=True):
        assert actual['param_groups'] == saved['param_groups']
        torch.testing.assert_close(actual['state'], saved['state'], rtol=0, atol=0)
    assert journal.read_bytes() == partial
    assert len(games.starts) - starts == expected_games
    epoch = completed['report']['epochs'][0]
    if expected_games:
        assert epoch['autonomous_evaluation']['complete']
        assert epoch['autonomous_evaluation']['metrics']['games'] == expected_games
        assert Path(epoch['autonomous_evaluation']['results_path']) != journal
    else:
        assert epoch['autonomous_evaluation'] is None
    assert not any(key.startswith('eval_') or key == 'evaluation_engine'
                   for key in completed['signature'])


def test_independent_evaluate_uses_requested_epoch_checkpoint_without_training(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    assert train.main(args + ['--set', 'evaluation.enabled=false']) == 0
    checkpoint = output / 'checkpoints' / 'trace-epoch-0001.pt'
    latest = output / 'checkpoints' / 'trace-latest.pt'
    original_files = {path: path.read_bytes() for path in (
        checkpoint, latest, output / 'bootstrap-metrics.json')}
    events: list[str] = []
    games = NativeGames(events)
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)

    def forbidden_train(args: argparse.Namespace, inputs: TraceDataset, ui: object) -> int:
        raise AssertionError('independent evaluation started training')

    monkeypatch.setattr(trainer, 'train', forbidden_train)
    assert train.main(args + ['--evaluate', '--checkpoint', str(checkpoint)]) == 0
    assert events == ['games:0001']
    assert len(games.starts) == games.closed == 5
    assert {character for _, character, _ in games.starts} == set(evaluation.CHARACTERS)
    assert all(path.read_bytes() == contents for path, contents in original_files.items())
    journal, = (output / 'evaluations').glob('*/evaluation.json')
    saved = json.loads(journal.read_text())
    assert saved['complete']
    assert saved['metrics']['macro_win_rate'] == 0.2
    # A second independent invocation reads persisted games without launching any engine.
    assert train.main(args + ['--evaluate', '--checkpoint', str(checkpoint)]) == 0
    assert len(games.starts) == 5
    assert not tuple((output / 'checkpoints').glob('trace-eval-*.pt'))


def test_resume_accepts_original_v6_sdpa_checkpoint_and_keeps_optimizer_progress(
    workflow: tuple[Path, Path, list[str]],
) -> None:
    _, output, args = workflow
    args += ['--set', 'evaluation.enabled=false']
    assert train.main(args + ['--set', 'training.epochs=1']) == 0
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True)
    for name in ('trace_backend', 'gdn2_heads', 'gdn2_key_dimension',
                 'gdn2_value_dimension', 'gdn2_chunk_size'):
        state['signature'].pop(name, None)
        del state['report']['config'][name]
    torch.save(state, checkpoint)

    assert train.main(args + ['--set', 'training.epochs=2', '--resume', 'latest',
                             '--set', 'training.loader.workers=1',
                             '--set', 'training.loader.prefetch_batches=1']) == 0
    resumed = torch.load(checkpoint, weights_only=True)
    assert resumed['epoch'] == resumed['global_updates'] == 2
    assert resumed['report']['epochs'][0] == state['report']['epochs'][0]
    adamw = resumed['optimizers'][1]
    assert {int(value['step']) for value in adamw['state'].values()} == {2}


def test_evaluate_accepts_original_v6_sdpa_checkpoint_without_changing_training_state(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    assert train.main(args + ['--set', 'evaluation.enabled=false',
        '--set', 'training.epochs=1']) == 0
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True)
    for name in ('trace_backend', 'gdn2_heads', 'gdn2_key_dimension',
                 'gdn2_value_dimension', 'gdn2_chunk_size'):
        state['signature'].pop(name, None)
        del state['report']['config'][name]
    torch.save(state, checkpoint)
    original = {path: path.read_bytes() for path in (
        checkpoint, output / 'bootstrap-metrics.json', output / 'run-config.json')}
    games = NativeGames([])
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('independent evaluation started a training update')

    monkeypatch.setattr(trainer, 'update', forbidden)
    assert train.main(args + ['--evaluate']) == 0
    assert len(games.starts) == games.closed == 5
    assert all(path.read_bytes() == contents for path, contents in original.items())


def test_canonical_resume_preserves_legacy_heads_and_token_accumulation(
    workflow: tuple[Path, Path, list[str]],
) -> None:
    _, output, args = workflow
    args += ['--set', 'evaluation.enabled=false',
        '--set', 'training.epochs=1',
        '--set', 'training.accumulation.mode=tokens',
        '--set', 'training.accumulation.target=128']
    assert train.main(args) == 0
    checkpoint = output / 'checkpoints/trace-latest.pt'
    saved = torch.load(checkpoint, weights_only=True)
    # Older signatures included the fixed count even when the token target was active.
    saved['signature']['accumulation_steps'] = 3
    saved['signature'].pop('action_heads', None)
    saved['report']['config'].pop('action_heads', None)
    torch.save(saved, checkpoint)
    canonical = output / 'canonical.yaml'
    canonical.write_text(yaml.safe_dump(resolved_config(parse_args(
        args + ['--set', 'model.action_head.heads=2']))))
    assert train.main(['--config', str(canonical),
        '--set', 'training.epochs=2', '--resume', 'latest']) == 0
    resumed = torch.load(checkpoint, weights_only=True)
    assert resumed['epoch'] == resumed['global_updates'] == 2
    assert resumed['report']['epochs'][0] == saved['report']['epochs'][0]
    assert 'action_heads' not in resumed['signature']
    assert 'accumulation_steps' not in resumed['signature']
    assert {int(value['step']) for value in resumed['optimizers'][1]['state'].values()} == {2}


@pytest.mark.parametrize('operation', ['resume', 'evaluate'])
def test_action_head_count_change_rejected_before_training_or_evaluation(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    _, output, args = workflow
    args += ['--set', 'evaluation.enabled=false', '--set', 'training.epochs=1']
    assert train.main(args) == 0
    checkpoint = output / 'checkpoints/trace-latest.pt'
    original = {path: path.read_bytes() for path in (
        checkpoint, output / 'run-config.json', output / 'bootstrap-metrics.json')}

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('changed query heads started training or evaluation')

    monkeypatch.setattr(trainer, 'update', forbidden)
    monkeypatch.setattr(game_evaluation, 'prepare_engine', forbidden)
    selection = ['--resume', 'latest'] if operation == 'resume' else ['--evaluate']
    error = ('incompatible trace training checkpoint' if operation == 'resume' else
             'evaluation model configuration differs from checkpoint')
    with pytest.raises(ValueError, match=error):
        train.main(args + ['--set', 'model.action_head.heads=1', *selection])
    assert all(path.read_bytes() == contents for path, contents in original.items())


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
@pytest.mark.parametrize('operation', ['resume', 'evaluate'])
def test_training_checkpoints_reject_other_trace_backend_without_writes_or_engine_launch(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
    backend: str, operation: str,
) -> None:
    _, output, args = workflow
    args += ['--set', 'evaluation.enabled=false',
        '--set', 'training.epochs=1',
        '--set', f'model.trace.backend={backend}',
             '--set', 'model.trace.gdn2.heads=2',
             '--set', 'model.trace.gdn2.key_width=3',
             '--set', 'model.trace.gdn2.value_width=4',
             '--set', 'model.trace.gdn2.chunk_size=2']
    assert train.main(args) == 0
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True)
    if backend == 'gdn2':
        assert {name: state['signature'][name] for name in (
            'trace_backend', 'gdn2_heads', 'gdn2_key_dimension', 'gdn2_value_dimension',
            'gdn2_chunk_size',
        )} == dict(trace_backend='gdn2', gdn2_heads=2, gdn2_key_dimension=3,
                  gdn2_value_dimension=4, gdn2_chunk_size=2)
    original = {path: path.read_bytes() for path in (
        checkpoint, output / 'bootstrap-metrics.json', output / 'run-config.json')}

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('backend mismatch started a training update or engine')

    monkeypatch.setattr(trainer, 'update', forbidden)
    monkeypatch.setattr(game_evaluation, 'prepare_engine', forbidden)
    other = 'gdn2' if backend == 'sdpa' else 'sdpa'
    selection = ['--resume', 'latest'] if operation == 'resume' else ['--evaluate']
    error = ('incompatible trace training checkpoint' if operation == 'resume' else
             'evaluation model configuration differs from checkpoint')
    with pytest.raises(ValueError, match=error):
        train.main(args + ['--set', f'model.trace.backend={other}', *selection])
    assert all(path.read_bytes() == contents for path, contents in original.items())


@pytest.mark.parametrize('changed', ['data', 'optimizer', 'format', 'structure'])
def test_runtime_flexibility_still_rejects_incompatible_training_state(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch, changed: str,
) -> None:
    _, output, args = workflow
    args += ['--set', 'evaluation.enabled=false', '--set', 'training.epochs=1']
    assert train.main(args) == 0
    checkpoint = output / 'checkpoints/trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True)
    if changed == 'data':
        state['fingerprint'] = 'different-training-data'
    elif changed == 'optimizer':
        state['signature']['lr'] *= 2
    elif changed == 'structure':
        state['report']['config']['trace_width'] = 96
    else:
        state['version'] = 'future-incompatible-format'
    torch.save(state, checkpoint)
    before = {path: path.read_bytes() for path in (
        checkpoint, output / 'run-config.json', output / 'bootstrap-metrics.json')}

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('incompatible checkpoint launched training or evaluation')

    monkeypatch.setattr(trainer, 'update', forbidden)
    monkeypatch.setattr(game_evaluation, 'prepare_engine', forbidden)
    with pytest.raises(ValueError, match='incompatible trace training checkpoint'):
        train.main(args + ['--resume', 'latest', '--set', 'evaluation.enabled=true'])
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize('saved_phase', ['finalize', 'training'])
def test_finalize_resume_does_not_repeat_updates_or_completed_games(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch, saved_phase: str,
) -> None:
    _, output, args = workflow
    args += ['--set', 'training.epochs=1']
    games = NativeGames([])
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    original_save = trainer._atomic_checkpoint

    def interrupt_finalize(path: Path, state: dict[str, Any]) -> None:
        original_save(path, state)
        if state['phase'] == saved_phase and (saved_phase == 'finalize' or state['epoch'] == 1):
            raise KeyboardInterrupt

    monkeypatch.setattr(trainer, '_atomic_checkpoint', interrupt_finalize)
    assert train.main(args) == 130
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True)
    assert state['phase'] == saved_phase
    if saved_phase == 'finalize':
        assert state['epoch'] == 0 and state['report']['epochs'] == []
        saved_games = state['games']
    else:
        assert state['epoch'] == 1 and len(state['report']['epochs']) == 1
        saved_games = state['report']['epochs'][0]['autonomous_evaluation']
    assert saved_games['complete']
    assert not (output / 'bootstrap-metrics.json').exists()
    assert len(games.starts) == 5

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('finalize resume repeated training or game evaluation')

    monkeypatch.setattr(trainer, '_atomic_checkpoint', original_save)
    monkeypatch.setattr(trainer, 'update', forbidden)
    monkeypatch.setattr(game_evaluation, 'run_games', forbidden)
    monkeypatch.setattr(game_evaluation, 'prepare_engine', forbidden)
    assert train.main(args + ['--resume', 'latest', '--set', 'evaluation.games_per_character=2',
                             '--set', 'evaluation.every_epochs=3',
                             '--set', 'evaluation.timeout_seconds=900']) == 0
    completed = torch.load(checkpoint, weights_only=True)
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert json.loads(json.dumps(completed['report'])) == report
    assert completed['epoch'] == completed['global_updates'] == 1
    assert len(report['epochs']) == 1
    assert report['epochs'][0]['autonomous_evaluation'] == saved_games
    assert len(games.starts) == 5


@pytest.mark.parametrize('field,value,error', [
    ('workflow', None, 'incompatible training workflow checkpoint'),
    ('workflow', 'offline-validation-v1', 'incompatible training workflow checkpoint'),
    ('workflow', 'source-holdout-policy-value-v1', 'incompatible training workflow checkpoint'),
    ('phase', 'validation', 'invalid training checkpoint phase'),
    ('phase', 'unknown', 'invalid training checkpoint phase'),
])
def test_incompatible_workflow_or_phase_is_rejected_without_writes_or_engine_launch(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
    field: str, value: str | None, error: str,
) -> None:
    _, output, args = workflow
    args += ['--set', 'evaluation.enabled=false', '--set', 'training.epochs=1']
    assert train.main(args) == 0
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    state = torch.load(checkpoint, weights_only=True)
    if field == 'workflow':
        if value is None:
            del state['signature']['workflow']
        else:
            state['signature']['workflow'] = value
    else:
        state['phase'] = value
    torch.save(state, checkpoint)
    original = {path: path.read_bytes() for path in (
        checkpoint, output / 'bootstrap-metrics.json', output / 'run-config.json')}

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('legacy resume launched an engine or optimizer update')

    monkeypatch.setattr(game_evaluation, 'prepare_engine', forbidden)
    monkeypatch.setattr(trainer, 'update', forbidden)
    with pytest.raises(ValueError, match=error):
        train.main(args + ['--set', 'evaluation.enabled=true', '--resume', 'latest'])
    assert all(path.read_bytes() == contents for path, contents in original.items())


def _game_inputs(workflow: tuple[Path, Path, list[str]], manifest: dict[str, object],
                 monkeypatch: pytest.MonkeyPatch) -> tuple[argparse.Namespace, SceneTracePolicy]:
    source, _, argv = workflow
    (source / 'trace-manifest.json').write_text(json.dumps(manifest))
    monkeypatch.setattr('training.preprocessing.loading.read_manifest', lambda directory: manifest)
    args = parse_args(argv)
    model = SceneTracePolicy(model_config(args, replay.prepare_trace_inputs(source).vocabulary))
    return args, model


def test_game_evaluation_ignores_missing_players_and_retains_all_known_identities(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed = hashlib.sha256(b'train-seed').hexdigest()
    other_seed = hashlib.sha256(b'other-seed').hexdigest()
    player = hashlib.sha256(b'train-player').hexdigest()
    args, model = _game_inputs(workflow, {'runs': [
        {'seed_hash': seed, 'player_group': None}, {'seed_hash': seed},
        {'seed_hash': other_seed, 'player_group': player},
    ]}, monkeypatch)
    games = NativeGames([])
    games.expected_seed_hashes = frozenset({seed, other_seed})
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    result = game_evaluation.run_games(args, model, TrainingUI(manage_signals=False),
                                       epoch=1, engine_identity='workflow-native-runtime')
    assert result['complete'] and result['metrics']['games'] == 5


@pytest.mark.parametrize('key,value', [
    ('player_group', ''), ('player_group', 1), ('player_group', 'g' * 64),
    ('player_group', 'a' * 63), ('seed_hash', None), ('seed_hash', ''), ('seed_hash', 1),
    ('seed_hash', 'g' * 64), ('seed_hash', 'a' * 63),
])
def test_game_evaluation_rejects_invalid_known_source_identities(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
    key: str, value: object,
) -> None:
    row: dict[str, object] = {'seed_hash': hashlib.sha256(b'train-seed').hexdigest()}
    row[key] = value
    args, model = _game_inputs(workflow, {'runs': [row]}, monkeypatch)

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError('invalid source identities reached game evaluation')

    monkeypatch.setattr(game_evaluation, 'evaluate_games', forbidden)
    with pytest.raises(ValueError, match=f'invalid training source {key}'):
        game_evaluation.run_games(args, model, TrainingUI(manage_signals=False),
                                  epoch=1, engine_identity='workflow-native-runtime')


@pytest.mark.parametrize('overlap', ['seed', 'lowercase_seed', 'player'])
def test_game_evaluation_rejects_training_overlap_even_with_unknown_players(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch, overlap: str,
) -> None:
    _, _, argv = workflow
    seed = evaluation.evaluation_games(game_evaluation.evaluation_config(parse_args(argv)))[0].seed
    if overlap == 'lowercase_seed':
        seed = seed.lower()
    row: dict[str, object] = {'seed_hash': hashlib.sha256(seed.encode()).hexdigest(),
                              'player_group': None}
    if overlap == 'player':
        row['seed_hash'] = hashlib.sha256(b'train-seed').hexdigest()
        row['player_group'] = hashlib.sha256(b'autospire-autonomous-evaluation').hexdigest()
    args, model = _game_inputs(workflow, {'runs': [row]}, monkeypatch)
    with pytest.raises(ValueError, match='evaluation seed/player overlaps training sources'):
        game_evaluation.run_games(args, model, TrainingUI(manage_signals=False),
                                  epoch=1, engine_identity='workflow-native-runtime')


@pytest.mark.parametrize('resume_rounds', [1, 2])
def test_mid_epoch_evaluation_resumes_before_next_update_and_records_both_rounds(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
    resume_rounds: int,
) -> None:
    _, output, args = workflow
    args += ['--set', 'training.epochs=1',
        '--set', 'training.batching.max_trajectories=1',
        '--set', 'evaluation.rounds_per_epoch=2']
    events: list[str] = []
    games = NativeGames(events, interrupt_once=True)
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    original_update = trainer.update

    def update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
               batches: Iterable[list[tuple[PolicyStep, ...]]]) -> dict[str, float | int]:
        assert model.training
        events.append('train')
        return original_update(model, optimizers, batches)

    monkeypatch.setattr(trainer, 'update', update)
    assert train.main(args) == 130
    checkpoint = output / 'checkpoints/trace-latest.pt'
    partial = torch.load(checkpoint, weights_only=True)
    assert partial['phase'] == 'games'
    assert partial['position'] == partial['global_updates'] == 1
    assert partial['evaluation_rounds'] == []
    snapshot = output / 'checkpoints/trace-eval-epoch-0001-round-0001-step-00000001.pt'
    first_snapshot = snapshot.read_bytes()
    assert first_snapshot == checkpoint.read_bytes()
    assert events == ['train', 'games:0001']
    journal, = (output / 'evaluations').glob('*/evaluation.json')
    completed = json.loads(journal.read_text())['results'][0]
    before_resume = len(games.starts)
    events.clear()
    assert train.main(args + ['--resume', 'latest',
                             '--set', f'evaluation.rounds_per_epoch={resume_rounds}']) == 0
    assert events == ['games:0001', 'train', 'games:0001']
    assert len(games.starts) - before_resume == 9
    assert games.closed == len(games.starts)
    assert (completed['character'], completed['seed']) not in [
        (character, seed) for _, character, seed in games.starts[before_resume:before_resume + 4]]
    state = torch.load(checkpoint, weights_only=True)
    row = state['report']['epochs'][0]
    assert [(result['round'], result['global_step'], result['position'])
            for result in row['autonomous_evaluations']] == [(1, 1, 1), (2, 2, 2)]
    assert row['autonomous_evaluation']['round'] == 2
    assert row['optimizer_updates'] == state['global_updates'] == 2
    assert len(list((output / 'evaluations').glob('*/evaluation.json'))) == 2
    assert snapshot.read_bytes() == first_snapshot
    assert sorted(path.name for path in (output / 'checkpoints').glob('trace-eval-*.pt')) == [
        'trace-eval-epoch-0001-round-0001-step-00000001.pt',
        'trace-eval-epoch-0001-round-0002-step-00000002.pt',
    ]
    final_snapshot = torch.load(
        output / 'checkpoints/trace-eval-epoch-0001-round-0002-step-00000002.pt',
        weights_only=True)
    assert (final_snapshot['epoch'], final_snapshot['evaluation_round'],
            final_snapshot['position'], final_snapshot['global_updates']) == (0, 2, 2, 2)
    assert final_snapshot['phase'] == 'games'
    for name, parameter in state['model'].items():
        torch.testing.assert_close(parameter, final_snapshot['model'][name], rtol=0, atol=0)


def test_completed_mid_epoch_round_is_not_repeated_after_checkpoint_resume(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    args += ['--set', 'training.epochs=1',
        '--set', 'training.batching.max_trajectories=1',
        '--set', 'evaluation.rounds_per_epoch=2']
    games = NativeGames([])
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    original_save = trainer._atomic_checkpoint

    def interrupt(path: Path, state: dict[str, Any]) -> None:
        original_save(path, state)
        if state['phase'] == 'training' and state['position'] == 1 and state['evaluation_rounds']:
            raise KeyboardInterrupt

    monkeypatch.setattr(trainer, '_atomic_checkpoint', interrupt)
    assert train.main(args) == 130
    assert len(games.starts) == 5
    monkeypatch.setattr(trainer, '_atomic_checkpoint', original_save)
    assert train.main(args + ['--resume', 'latest']) == 0
    assert len(games.starts) == 10
    state = torch.load(output / 'checkpoints/trace-latest.pt', weights_only=True)
    assert [result['round'] for result in state['report']['epochs'][0][
        'autonomous_evaluations']] == [1, 2]


def test_evaluation_rounds_respect_epoch_interval_and_accumulation_boundaries(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    games = NativeGames([])
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    assert train.main(args + ['--set', 'training.batching.max_trajectories=1',
        '--set', 'training.accumulation.mode=microbatches',
        '--set', 'training.accumulation.target=2',
                             '--set', 'evaluation.rounds_per_epoch=5',
                             '--set', 'evaluation.every_epochs=2']) == 0
    state = torch.load(output / 'checkpoints/trace-latest.pt', weights_only=True)
    first, second = state['report']['epochs']
    assert first['autonomous_evaluations'] == []
    assert [(result['round'], result['global_step'], result['position'])
            for result in second['autonomous_evaluations']] == [(1, 2, 2)]
    assert games.events == ['games:0002']
    assert len(games.starts) == 5


def test_mid_epoch_evaluation_preserves_training_weights_rng_and_mode(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    args += ['--set', 'training.epochs=1',
        '--set', 'training.batching.max_trajectories=1',
        '--set', 'evaluation.rounds_per_epoch=2']
    assert train.main(args + ['--set', 'evaluation.enabled=false']) == 0
    baseline = torch.load(output / 'checkpoints/trace-latest.pt', weights_only=True)
    games = NativeGames([])

    def consuming_evaluate(model: EvaluationPolicy, config: EvaluationConfig, *, engine: Path,
                          output_dir: Path, checkpoint_identity: str,
                          training_seed_hashes: frozenset[str],
                          training_player_groups: frozenset[str],
                          engine_identity: str | None = None,
                          on_progress: Callable[[EvaluationReport], None] | None = None,
                          ) -> EvaluationReport:
        torch.rand(7)
        random.random()
        model.eval()
        return games.evaluate(model, config, engine=engine, output_dir=output_dir,
                              checkpoint_identity=checkpoint_identity,
                              training_seed_hashes=training_seed_hashes,
                              training_player_groups=training_player_groups,
                              engine_identity=engine_identity, on_progress=on_progress)

    monkeypatch.setattr(game_evaluation, 'evaluate_games', consuming_evaluate)
    evaluated_output = output.with_name('evaluated')
    assert train.main(args + ['--set', f'output.directory={evaluated_output}']) == 0
    actual = torch.load(evaluated_output / 'checkpoints/trace-latest.pt', weights_only=True)
    assert actual['python_rng'] == baseline['python_rng']
    torch.testing.assert_close(actual['rng'], baseline['rng'], rtol=0, atol=0)
    assert actual['global_updates'] == baseline['global_updates'] == 2
    for name, parameter in baseline['model'].items():
        torch.testing.assert_close(parameter, actual['model'][name], rtol=0, atol=0)


def test_legacy_checkpoint_without_round_state_resumes_partial_evaluation(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    args += ['--set', 'training.epochs=1']
    games = NativeGames([], interrupt_once=True)
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    assert train.main(args) == 130
    checkpoint = output / 'checkpoints/trace-latest.pt'
    partial = torch.load(checkpoint, weights_only=True)
    del partial['evaluation_rounds'], partial['evaluation_round']
    torch.save(partial, checkpoint)
    journal, = (output / 'evaluations').glob('*/evaluation.json')
    identity, suite = journal.parent.name.split('-')[-2:]
    legacy_directory = journal.parent.with_name(f'epoch-0001-{identity}-{suite}')
    journal.parent.rename(legacy_directory)
    before_resume = len(games.starts)
    assert train.main(args + ['--resume', 'latest', '--set', 'evaluation.rounds_per_epoch=2']) == 0
    assert len(games.starts) - before_resume == 4
    state = torch.load(checkpoint, weights_only=True)
    assert state['global_updates'] == 1
    assert state['report']['epochs'][0]['autonomous_evaluation']['complete']
    assert Path(state['report']['epochs'][0]['autonomous_evaluation'][
        'results_path']).parent == legacy_directory


def test_independent_evaluation_resumes_pending_round_after_skipped_update(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, output, args = workflow
    args += ['--set', 'training.epochs=1',
        '--set', 'training.batching.max_trajectories=1',
        '--set', 'evaluation.rounds_per_epoch=2']
    games = NativeGames([])
    original_update = trainer.update
    updates = 0

    def update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
               batches: Iterable[list[tuple[PolicyStep, ...]]]) -> dict[str, float | int]:
        nonlocal updates
        updates += 1
        return original_update(model, optimizers, batches if updates == 1 else ())

    def interrupt_second_round(report: EvaluationReport) -> None:
        if games.events == ['games:0001'] and report.complete:
            games.interrupt_once = True

    original_evaluate = games.evaluate

    def evaluate(model: EvaluationPolicy, config: EvaluationConfig, *, engine: Path,
                 output_dir: Path, checkpoint_identity: str,
                 training_seed_hashes: frozenset[str], training_player_groups: frozenset[str],
                 engine_identity: str | None = None,
                 on_progress: Callable[[EvaluationReport], None] | None = None) -> EvaluationReport:
        result = original_evaluate(model, config, engine=engine, output_dir=output_dir,
                                   checkpoint_identity=checkpoint_identity,
                                   training_seed_hashes=training_seed_hashes,
                                   training_player_groups=training_player_groups,
                                   engine_identity=engine_identity, on_progress=on_progress)
        interrupt_second_round(result)
        return result

    monkeypatch.setattr(trainer, 'update', update)
    monkeypatch.setattr(game_evaluation, 'evaluate_games', evaluate)
    assert train.main(args) == 130
    checkpoint = torch.load(output / 'checkpoints/trace-latest.pt', weights_only=True)
    assert checkpoint['evaluation_round'] == 2 and checkpoint['global_updates'] == 1
    assert checkpoint['evaluation_rounds'][0]['global_step'] == 1
    before_resume = len(games.starts)
    assert train.main(args + ['--evaluate']) == 0
    assert len(games.starts) - before_resume == 4


def test_heldout_partition_is_evaluated_and_persisted_without_training_on_it(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, output, args = workflow
    original = replay.prepare_trace_inputs(source)
    from dataclasses import replace

    partition = dict(format='autospire-seed-split-v1', fingerprint='fixed-split',
                     train=[dict(run_hash='train', seed_hash='train-seed')],
                     validation=[dict(run_hash='heldout', seed_hash='validation-seed')])
    inputs = replace(original, train=(0,), validation=(1,), partition=partition)
    monkeypatch.setattr(replay, 'prepare_trace_inputs', lambda directory, **kwargs: inputs)
    evaluations: list[int] = []
    # This fixture normally forbids validation; explicitly verify only the held-out
    # trajectory reaches the evaluator while optimizer updates use the train side.
    def heldout_evaluate(model: SceneTracePolicy, trajectories: Iterable[tuple[PolicyStep, ...]],
                         **kwargs: object) -> dict[str, Any]:
        selected = tuple(trajectories)
        assert selected == (original.trajectories[1],)
        model.eval()
        evaluations.append(len(selected))
        return dict(loss=1.0, action_loss=1.0, value_loss=0.0, value_count=0,
                    effective_actions=1, value_metrics={}, by_scene={})

    monkeypatch.setattr(trainer, 'evaluate', heldout_evaluate)
    assert train.main(args + ['--set', 'evaluation.enabled=false']) == 0
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert report['train_runs'] == report['validation_runs'] == 1
    assert evaluations == [1, 1]
    assert all(epoch['optimizer_updates'] == 1 and epoch['validation']['loss'] == 1.0
               for epoch in report['epochs'])
    assert json.loads((output / 'dataset-split.json').read_text()) == partition
    checkpoint = torch.load(output / 'checkpoints/trace-latest.pt', weights_only=True)
    assert checkpoint['signature']['dataset_split'] == 'fixed-split'


def test_independent_evaluation_publishes_full_development_before_games(
    workflow: tuple[Path, Path, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from training.imitation_learning import EvaluationResult

    source, output, args = workflow
    original = replay.prepare_trace_inputs(source)
    inputs = replace(original, train=(0,), validation=(1,))
    monkeypatch.setattr(replay, 'prepare_trace_inputs', lambda directory, **kwargs: inputs)
    events: list[str] = []

    def held_out(model: SceneTracePolicy, trajectories: Iterable[tuple[PolicyStep, ...]],
                 **kwargs: object) -> EvaluationResult:
        assert tuple(trajectories) == (original.trajectories[1],)
        events.append('development')
        return EvaluationResult(
            loss=1., action_loss=1., value_loss=0., value_count=0, value_position_count=0,
            effective_actions=1, value_metrics={}, by_scene={
                'card_selection': dict(actions=4, correct=3, choices=2, correct_choices=1,
                                       loss_sum=1., effective_actions=1)})

    monkeypatch.setattr(trainer, 'evaluate', held_out)
    assert train.main(args + ['--set', 'evaluation.enabled=false',
                              '--set', 'training.epochs=1']) == 0
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    preserved = {path: path.read_bytes() for path in (
        checkpoint, output / 'bootstrap-metrics.json', output / 'training-status.json')}
    events.clear()
    games = NativeGames(events)
    monkeypatch.setattr(game_evaluation, 'evaluate_games', games.evaluate)
    assert train.main(args + ['--evaluate']) == 0
    assert events == ['development', 'games:0001']
    assert all(path.read_bytes() == content for path, content in preserved.items())
    evaluation_report = json.loads((output / 'checkpoint-evaluation.json').read_text())
    published = json.loads(Path(evaluation_report['development']).read_text())
    assert published['metrics']['decoded_action_accuracy'] == .75
    assert published['metrics']['decoded_actions'] == published['metrics']['decisions'] == 4
    assert published['metrics']['correct_actions'] == 3
    assert published['metrics']['effective_actions'] == 1
    assert published['metrics']['teacher_forced_choice_accuracy'] == .5
    assert published['report']['by_scene']['card_selection']['actions'] == 4

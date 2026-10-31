"""Independent validation modes preserve training state and report only their work."""

import argparse
from collections.abc import Callable
from pathlib import Path

import mlx.core as mx
import pytest

from encoding.vocabulary import Vocabulary
from monitoring import tracking
from monitoring.terminal import TrainingUI
from monitoring.tracking import read_json
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_model import MLXPolicy
from tests.monitoring.test_tracking import FakeTrackio
from tests.training.test_run_session import session_args
from training import game_evaluation
from training.evaluation import EvaluationReport, GameResult
from training.evaluation_workflow import (
    DevelopmentResult,
    EvaluationMode,
    _checkpoint_evaluation_identity,
    publish_development,
    run_checkpoint_evaluation,
    run_game_evaluation,
)
from training.memory_guard import GIB, MemoryGuardEvent, MemoryLimitExceeded
from training.run_session import RunSession


class JournaledGames:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.closed = 0

    def run(
        self, args: argparse.Namespace, model: MLXPolicy, ui: TrainingUI, *,
        epoch: int, engine_identity: str, round_index: int = 1, global_step: int | None = None,
        on_progress: Callable[[EvaluationReport, int], None] | None = None,
    ) -> dict[str, object]:
        self.events.append('games')
        report = EvaluationReport('fixture-identity', (
            GameResult('IRONCLAD', 'fixture', 'victory', 1, .1, 1, 1, 0),
        ), 1, ('IRONCLAD',))
        try:
            # The native executor persists a game before publishing progress.
            (args.output / 'game-journal.json').write_text('{"games": 1}')
            if on_progress is not None:
                on_progress(report, 0)
            return dict(metrics=report.metrics(), complete=report.complete,
                        suite='fixture-suite', ascension=0, epoch=epoch,
                        global_step=global_step, round=round_index)
        finally:
            self.closed += 1


def setup_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[argparse.Namespace, MLXPolicy, Path, FakeTrackio]:
    args = session_args(tmp_path / 'output')
    args.dataset = tmp_path
    args.seed, args.precision = 79, 'fp32'
    args.eval_action_limit = 64
    args.validation_fraction, args.split_seed = .1, 42
    args.device = 'cpu'
    args.iql_gamma, args.value_loss_weight = 1., 1.
    args.trackio_directory = tmp_path / 'trackio'
    policy = MLXPolicy(Vocabulary.from_observations(()), MLXPolicyConfig(
        dimension=8, scene_heads=2, summary_queries=2, query_layers=1,
        trace_dimension=16, trace_layers=1, trace_loops=1, flow_dimension=8, flow_heads=2))
    checkpoint = tmp_path / 'fixture.safetensors'
    mx.save_safetensors(checkpoint, policy.parameter_arrays())
    backend = FakeTrackio()
    monkeypatch.setattr(tracking, '_local_backend', lambda _directory: backend)
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args: 'fixture-engine')
    with RunSession(args, TrainingUI()) as session:
        session.tracking.log({'train/loss': 1.}, step=5)
    return args, policy, checkpoint, backend


@pytest.mark.parametrize('mode', ['development', 'games'])
def test_checkpoint_runs_only_selected_mode_and_preserves_training_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: EvaluationMode,
) -> None:
    args, policy, checkpoint, backend = setup_evaluation(tmp_path, monkeypatch)
    original = checkpoint.read_bytes()
    training_ui = args.output / 'training-status.json'
    training_ui.write_text('{"stage": "failed training"}')
    original_ui = training_ui.read_bytes()
    events: list[str] = []
    games = JournaledGames(events)
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)
    if mode == 'development':
        monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args:
                            pytest.fail('offline evaluation must not prepare an engine'))

    def development() -> DevelopmentResult:
        events.append('development')
        return DevelopmentResult({'decoded_action_accuracy': .5, 'decoded_actions': 2.,
                                  'development_actions': 2., 'flow_loss': 1.25},
                                 {'groups': {'all': {'correct_actions': 1}}})

    ui = TrainingUI()
    assert run_checkpoint_evaluation(
        args, ui, policy=policy, checkpoint=checkpoint, global_step=5, epoch=4,
        development=development if mode == 'development' else None, mode=mode) == 0
    assert events == [mode] and games.closed == (mode == 'games')
    assert checkpoint.read_bytes() == original and training_ui.read_bytes() == original_ui
    state = read_json(args.output / 'tracking-state.json')
    assert state['status'] == 'failed'
    run = backend.runs[str(state['backend_name'])]
    metrics = {key: value for _step, values in run.calls for key, value in values.items()}
    result = read_json(args.output / 'checkpoint-evaluation.json')
    assert result['mode'] == mode
    if mode == 'development':
        assert metrics['validation/decoded_action_accuracy'] == .5
        assert metrics['validation/decoded_actions'] == 2.
        assert metrics['validation/flow_loss'] == 1.25
        assert not any(key.startswith('evaluation/') for key in metrics)
        assert 'games' not in result
        report = read_json(Path(str(result['development'])))
        assert report['metrics'] == development().metrics
        assert report['epoch'] == 4 and report['step'] == 5
    else:
        assert metrics['evaluation/fixture-suit/a0/macro_win_rate'] == 1.
        assert not any(key.startswith('validation/') for key in metrics)
        assert 'development' not in result
        assert any(key.endswith('/games') and isinstance(value, dict)
                   for key, value in metrics.items())
        assert run.system_calls[0]['evaluation_progress/a0/checkpoint_update'] == 5
        assert run.system_calls[0]['evaluation_progress/a0/epoch'] == 4
    assert read_json(args.output / f'checkpoint-{mode}-evaluation.json') == result
    status = read_json(args.output / 'evaluation-status.json')
    assert status['status'] == 'completed' and status['mode'] == mode
    assert read_json(args.output / f'{mode}-evaluation-status.json') == status


def test_development_replay_deduplicates_but_changed_limit_retains_metrics_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, _policy, _checkpoint, backend = setup_evaluation(tmp_path, monkeypatch)
    with RunSession(args, TrainingUI(), resume=True, preserve_training_status=True) as session:
        sampled = DevelopmentResult({'sampled_decoded_action_accuracy': .5,
                                     'sampled_decoded_actions': 2.}, {'limit': 2})
        full = DevelopmentResult({'decoded_action_accuracy': .75, 'decoded_actions': 4.},
                                 {'limit': 4})
        for identity, result in [('sampled', sampled), ('sampled', sampled), ('full', full)]:
            publish_development(session, result, step=5, epoch=4, identity=identity,
                                output=args.output)
    run = backend.runs[session.tracking.backend_name]
    assert sum('validation_runs/sampled/sampled_decoded_actions' in values
               for _step, values in run.calls) == 1
    assert sum('validation_runs/full/decoded_actions' in values
               for _step, values in run.calls) == 1
    assert read_json(args.output / 'development/sampled.json')['report'] == {'limit': 2}
    assert read_json(args.output / 'development/full.json')['report'] == {'limit': 4}
    assert any(values.get('validation/decoded_action_accuracy') == .75
               for _step, values in run.calls)


def test_checkpoint_identity_is_stable_and_changes_with_decoding_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, policy, checkpoint, backend = setup_evaluation(tmp_path, monkeypatch)
    games = JournaledGames([])
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)

    def development() -> DevelopmentResult:
        return DevelopmentResult({'sampled_decoded_actions': float(args.eval_action_limit)}, {})

    identities: list[str] = []
    for limit in (1, 1, 4):
        args.eval_action_limit = limit
        assert run_checkpoint_evaluation(
            args, TrainingUI(), policy=policy, checkpoint=checkpoint, global_step=5, epoch=4,
            development=development) == 0
        identities.append(str(read_json(args.output / 'checkpoint-evaluation.json')['identity']))
    assert identities[0] == identities[1] and identities[1] != identities[2]
    assert len(list((args.output / 'development').glob('*.json'))) == 2
    state = read_json(args.output / 'tracking-state.json')
    run = backend.runs[str(state['backend_name'])]
    metrics = {key: value for _step, values in run.calls for key, value in values.items()}
    assert metrics[f'validation_runs/{identities[0]}/sampled_decoded_actions'] == 1.
    assert metrics[f'validation_runs/{identities[2]}/sampled_decoded_actions'] == 4.


def test_checkpoint_mode_identity_uses_only_relevant_validation_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, _policy, checkpoint, _backend = setup_evaluation(tmp_path, monkeypatch)
    args.eval_games = 1
    development = _checkpoint_evaluation_identity(args, checkpoint)
    games = _checkpoint_evaluation_identity(args, checkpoint, mode='games')
    assert development != games
    args.eval_games = 2
    assert _checkpoint_evaluation_identity(args, checkpoint) == development
    changed_games = _checkpoint_evaluation_identity(args, checkpoint, mode='games')
    assert changed_games != games
    args.eval_action_limit += 1
    assert _checkpoint_evaluation_identity(args, checkpoint) != development
    assert _checkpoint_evaluation_identity(args, checkpoint, mode='games') == changed_games
    args.eval_workers, args.eval_batch_size, args.eval_batch_wait_ms = 3, 32, 20.
    assert _checkpoint_evaluation_identity(args, checkpoint, mode='games') == changed_games


def test_checkpoint_validation_rejects_missing_or_unselected_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, policy, checkpoint, _backend = setup_evaluation(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='nonempty development set'):
        run_checkpoint_evaluation(args, TrainingUI(), policy=policy, checkpoint=checkpoint,
                                  global_step=5, epoch=4, development=None)
    with pytest.raises(ValueError, match='game-only'):
        run_checkpoint_evaluation(args, TrainingUI(), policy=policy, checkpoint=checkpoint,
                                  global_step=5, epoch=4, mode='games',
                                  development=lambda: DevelopmentResult({}, {}))


@pytest.mark.parametrize(('field', 'changed_value'), [
    ('iql_gamma', .5), ('value_loss_weight', 2.), ('precision', 'bf16'),
    ('device', 'gpu'), ('dataset', 'changed-fingerprint'), ('validation', (1, 2)),
    ('sidecar', 'changed-sidecar-hash'),
])
def test_diagnostic_configuration_and_source_binding_get_independent_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, changed_value: object,
) -> None:
    args, policy, checkpoint, backend = setup_evaluation(tmp_path, monkeypatch)
    monkeypatch.setattr(game_evaluation, 'run_games', JournaledGames([]).run)
    binding: dict[str, object] = dict(dataset='fixture-fingerprint', validation=(0, 1),
                                     sidecar='fixture-sidecar-hash')
    diagnostic_value = 1.

    def development() -> DevelopmentResult:
        return DevelopmentResult({'diagnostic_loss': diagnostic_value}, {'binding': binding})

    identities: list[str] = []
    for changed in (False, False, True):
        if changed:
            diagnostic_value = 2.
            if field in binding:
                binding[field] = changed_value
            else:
                setattr(args, field, changed_value)
        assert run_checkpoint_evaluation(
            args, TrainingUI(), policy=policy, checkpoint=checkpoint, global_step=5, epoch=4,
            development=development, development_binding=binding) == 0
        identities.append(str(read_json(args.output / 'checkpoint-evaluation.json')['identity']))
    assert identities[0] == identities[1] and identities[1] != identities[2]
    assert len(list((args.output / 'development').glob('*.json'))) == 2
    state = read_json(args.output / 'tracking-state.json')
    run = backend.runs[str(state['backend_name'])]
    for identity, expected in ((identities[0], 1.), (identities[2], 2.)):
        key = f'validation_runs/{identity}/diagnostic_loss'
        assert [values[key] for _step, values in run.calls if key in values] == [expected]
        report = read_json(args.output / 'development' / f'{identity}.json')
        assert report['metrics'] == {'diagnostic_loss': expected}


@pytest.mark.parametrize('boundary', ['development', 'game_evaluation_progress'])
def test_memory_stop_keeps_training_state_and_persisted_game_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, boundary: str,
) -> None:
    args, policy, checkpoint, _backend = setup_evaluation(tmp_path, monkeypatch)
    original = checkpoint.read_bytes()
    events: list[str] = []
    games = JournaledGames(events)
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)

    def check_memory(current: str) -> None:
        if current == boundary:
            raise MemoryLimitExceeded(MemoryGuardEvent(5, current, 'hard', 21 * GIB,
                                                       21 * GIB, 16 * GIB, 20 * GIB))

    def development() -> DevelopmentResult:
        check_memory('development')
        return DevelopmentResult({'decoded_actions': 1.}, {})

    assert run_checkpoint_evaluation(
        args, TrainingUI(), policy=policy, checkpoint=checkpoint, global_step=5, epoch=4,
        development=development if boundary == 'development' else None,
        mode='development' if boundary == 'development' else 'games',
        check_memory=check_memory) == 130
    assert checkpoint.read_bytes() == original
    assert read_json(args.output / 'tracking-state.json')['status'] == 'failed'
    assert read_json(args.output / 'evaluation-status.json')['status'] == 'interrupted'
    if boundary == 'game_evaluation_progress':
        assert games.closed == 1
        assert read_json(args.output / 'game-journal.json') == {'games': 1}
    else:
        assert games.closed == 0


@pytest.mark.parametrize(('error', 'status'), [
    (RuntimeError('development failed'), 'failed'), (KeyboardInterrupt(), 'interrupted'),
])
def test_checkpoint_failure_records_separate_status_and_cleans_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, status: str,
) -> None:
    args, policy, checkpoint, backend = setup_evaluation(tmp_path, monkeypatch)

    def development() -> DevelopmentResult:
        raise error

    ui = TrainingUI()
    ui.defer_interrupt = True
    with pytest.raises(type(error)):
        run_checkpoint_evaluation(args, ui, policy=policy, checkpoint=checkpoint,
                                  global_step=5, epoch=4, development=development)
    assert not ui.defer_interrupt
    assert read_json(args.output / 'evaluation-status.json')['status'] == status
    assert read_json(args.output / 'tracking-state.json')['status'] == 'failed'
    assert all(run.finished for run in backend.runs.values())


def test_game_evaluation_uses_supplied_engine_and_shared_progress_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, policy, _checkpoint, _backend = setup_evaluation(tmp_path, monkeypatch)
    games = JournaledGames([])
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)

    def forbidden_prepare(_args: argparse.Namespace) -> str:
        pytest.fail('supplied engine must not be prepared again')

    monkeypatch.setattr(game_evaluation, 'prepare_engine', forbidden_prepare)
    boundaries: list[str] = []
    with RunSession(args, TrainingUI(), resume=True) as session:
        result = run_game_evaluation(args, policy, session.ui, session, epoch=4, global_step=5,
                                     round_index=2, engine_identity='already-prepared',
                                     check_memory=boundaries.append)
    assert boundaries == ['before_game_evaluation', 'game_evaluation_progress']
    assert result['epoch'] == 4 and result['round'] == 2 and result['global_step'] == 5

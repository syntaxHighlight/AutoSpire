"""Ready games share policy calls while execution tuning remains resumable."""

import hashlib
import json
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ALL_COMPLETED, Future
from concurrent.futures import wait as wait_for_futures
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import pytest

import training.evaluation as evaluation
import training.game_evaluation as game_evaluation
from game.action_structure import GREEDY_TIE_BREAK_VERSION
from game.actions import ActionSpace
from game.observation import Observation
from monitoring.terminal import TrainingUI
from policy.mlx_model import MLXPolicy
from policy.mlx_session import PolicySession
from tests.training.test_autonomous_evaluation import Engines, Model, mlx_policy
from training.config import parse_args, resolved_config
from training.evaluation import (
    EvaluationConfig,
    EvaluationReport,
    GameResult,
    OnlineSession,
    evaluate_games,
    evaluation_config_identity,
    evaluation_games,
    evaluation_session_seed,
    resolve_evaluation_config,
)
from training.game_evaluation import evaluation_config


def _legacy_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def _legacy_config(config: EvaluationConfig) -> dict[str, object]:
    raw: dict[str, object] = asdict(config)
    for key in ('batch_size', 'batch_wait_ms', 'decision_mode', 'precision'):
        raw.pop(key)
    return raw


def _legacy_config_identity(config: EvaluationConfig) -> str:
    semantic = _legacy_config(config)
    semantic.pop('workers')
    return _legacy_digest({'version': 'autospire-autonomous-evaluation-v3', 'config': semantic})


def test_evaluation_batch_settings_roundtrip_and_cli_override(tmp_path: Path) -> None:
    source = tmp_path / 'config.yaml'
    source.write_text('evaluation:\n  inference_batch_size: 3\n  batch_wait_ms: 2.5\n'
                      '  decision_mode: sample\n  precision: bf16\n')
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(source)])
    config = evaluation_config(args)
    assert config.batch_size == 3
    assert config.batch_wait_ms == 2.5
    assert config.decision_mode == 'sample' and config.precision == 'bf16'
    assert resolved_config(args)['evaluation']['inference_batch_size'] == 3
    assert resolved_config(args)['evaluation']['batch_wait_ms'] == 2.5
    explicit = parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(source),
                           '--set', 'evaluation.inference_batch_size=2',
                           '--set', 'evaluation.batch_wait_ms=0',
                           '--set', 'evaluation.decision_mode=greedy',
                           '--set', 'evaluation.precision=inherit'])
    changed = evaluation_config(explicit)
    assert changed.batch_size == 2
    assert changed.batch_wait_ms == 0
    assert changed.decision_mode == 'greedy' and changed.precision == 'inherit'


def test_sampling_streams_are_bound_to_games_not_worker_or_batch_settings() -> None:
    config = EvaluationConfig(characters=('IRONCLAD', 'SILENT'), games_per_character=2)
    jobs = evaluation_games(config)
    seeds = {job.key: evaluation_session_seed(config, job) for job in jobs}
    resized = replace(config, workers=1, batch_size=1, batch_wait_ms=2.0)
    reordered = {job.key: evaluation_session_seed(resized, job) for job in reversed(jobs)}
    assert reordered == seeds
    assert len(set(seeds.values())) == len(jobs)
    assert evaluation_config_identity(config) == evaluation_config_identity(resized)
    assert evaluation_config_identity(config) != evaluation_config_identity(
        replace(config, decision_mode='sample'))
    assert evaluation_config_identity(config) != evaluation_config_identity(
        replace(config, precision='bf16'))


@pytest.mark.parametrize('sample,precision', [(False, 'fp32'), (True, 'bf16')])
def test_new_tie_policy_changes_only_greedy_config_identity(sample: bool, precision: str) -> None:
    config = EvaluationConfig(decision_mode='sample' if sample else 'greedy',
                              precision='bf16' if precision == 'bf16' else 'fp32',
                              batch_wait_ms=2.0)
    previous: dict[str, object] = asdict(config)
    for key in ('workers', 'batch_size', 'batch_wait_ms'):
        previous.pop(key)
    if not sample:
        previous.pop('decision_mode')
    if precision == 'fp32':
        previous.pop('precision')
    expected = _legacy_digest({'version': 'autospire-autonomous-evaluation-v3',
                               'config': previous})
    assert (evaluation_config_identity(config) == expected) == sample
    assert evaluation_config_identity(config) == evaluation_config_identity(
        replace(config, batch_wait_ms=0))


def _all_ready(futures: dict[Future[evaluation._Boundary], object], *, timeout: float,
               return_when: str) -> tuple[set[Future[evaluation._Boundary]],
                                           set[Future[evaluation._Boundary]]]:
    # Present deterministic completed waves at the scheduler's existing wait
    # seam; the production scheduler itself still requests FIRST_COMPLETED.
    assert return_when == 'FIRST_COMPLETED'
    done, pending = wait_for_futures(futures, timeout=5, return_when=ALL_COMPLETED)
    assert not pending
    return done, pending


@pytest.mark.parametrize('value', [-1.0, float('inf'), float('-inf'), float('nan'), True])
def test_batch_wait_rejects_invalid_values(value: float) -> None:
    with pytest.raises(ValueError, match='batch_wait_ms must be finite and nonnegative'):
        EvaluationConfig(batch_wait_ms=value)


@pytest.mark.parametrize('window,batch_size,first_limit,gather,empty_once', [
    (2.0, 3, 1, True, False),
    (2.0, 3, 1, True, True),
    (2.0, 3, 1, False, False),
    (0.0, 3, 1, False, False),
    (2.0, 1, 1, False, False),
    (2.0, 2, 2, False, False),
    (2.0, 4, 3, False, False),
])
def test_batch_wait_is_bounded_optional_and_processes_each_result_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    window: float, batch_size: int, first_limit: int, gather: bool, empty_once: bool,
) -> None:
    engines = Engines()
    batches: list[int] = []
    waits: list[str] = []
    additional_waits = 0
    eligible_waves = 0

    def controlled_wait(
        futures: Iterable[Future[evaluation._Boundary]], *, timeout: float, return_when: str,
    ) -> tuple[set[Future[evaluation._Boundary]], set[Future[evaluation._Boundary]]]:
        nonlocal additional_waits, eligible_waves
        completed, pending = wait_for_futures(futures, timeout=5, return_when=ALL_COMPLETED)
        assert not pending
        if return_when == 'FIRST_COMPLETED':
            if empty_once and not waits:
                waits.append(return_when)
                return set(), completed
            selected = set(list(completed)[:first_limit])
            remaining = completed - selected
            if window > 0 and remaining and len(selected) < batch_size:
                eligible_waves += 1
            waits.append(return_when)
            return selected, remaining
        assert return_when == ALL_COMPLETED
        assert waits[-1] == 'FIRST_COMPLETED'
        waits.append(return_when)
        assert timeout == window / 1000
        additional_waits += 1
        return (completed, set()) if gather else (set(), completed)

    def batch(sessions: Sequence[OnlineSession], observations: Sequence[Observation],
              spaces: Sequence[ActionSpace], sampling: bool) -> list[tuple[str, ...]]:
        batches.append(len(sessions))
        return [session.act(observation, space) for session, observation, space
                in zip(sessions, observations, spaces, strict=True)]

    monkeypatch.setattr(evaluation, 'wait', controlled_wait)
    report = evaluate_games(
        Model(), EvaluationConfig(characters=('IRONCLAD',), games_per_character=3,
                                  workers=3, batch_size=batch_size, batch_wait_ms=window),
        engine=Path('fake'), output_dir=tmp_path, checkpoint_identity='checkpoint',
        engine_identity='native', training_seed_hashes=frozenset(),
        training_player_groups=frozenset(), engine_factory=engines.create,
        session_factory=engines.session, batch_decision=batch)
    assert report.complete and len({result.key for result in report.results}) == 3
    assert all(len(session.history) == 2 for session in engines.sessions)
    assert all(client.closed for client in engines.clients)
    assert sum(batches) == 6
    assert additional_waits == eligible_waves
    if gather:
        assert batches == [3, 3]
    elif first_limit == 1:
        assert batches == [1] * 6


def test_interrupt_during_batch_wait_closes_engines_and_restores_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engines = Engines()
    model = Model().train()

    def interrupt_wait(
        futures: Iterable[Future[evaluation._Boundary]], *, timeout: float, return_when: str,
    ) -> tuple[set[Future[evaluation._Boundary]], set[Future[evaluation._Boundary]]]:
        if return_when == ALL_COMPLETED:
            raise KeyboardInterrupt
        completed, pending = wait_for_futures(futures, timeout=5, return_when=ALL_COMPLETED)
        assert not pending
        selected = {next(iter(completed))}
        return selected, completed - selected

    monkeypatch.setattr(evaluation, 'wait', interrupt_wait)
    with pytest.raises(KeyboardInterrupt):
        evaluate_games(
            model, EvaluationConfig(characters=('IRONCLAD',), games_per_character=2,
                                    workers=2, batch_wait_ms=2.0),
            engine=Path('fake'), output_dir=tmp_path, checkpoint_identity='checkpoint',
            engine_identity='native', training_seed_hashes=frozenset(),
            training_player_groups=frozenset(), engine_factory=engines.create,
            session_factory=engines.session)
    assert len(engines.clients) == 2
    assert all(client.closed for client in engines.clients)
    assert all(not session.history for session in engines.sessions)
    assert model.training


@pytest.mark.parametrize('sample', [False, True])
def test_ready_decisions_are_batched_and_commands_return_to_their_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample: bool,
) -> None:
    engines = Engines(barrier=threading.Barrier(4))
    calls: list[int] = []

    def batch(sessions: Sequence[OnlineSession], observations: Sequence[Observation],
              spaces: Sequence[ActionSpace], sampling: bool) -> list[tuple[str, ...]]:
        assert sampling == sample
        assert len({id(session) for session in sessions}) == len(sessions)
        calls.append(len(sessions))
        return [session.act(observation, space) for session, observation, space
                in zip(sessions, observations, spaces, strict=True)]

    monkeypatch.setattr(evaluation, 'wait', _all_ready)
    config = EvaluationConfig(characters=('IRONCLAD', 'SILENT'), games_per_character=2,
                              workers=4, batch_size=3,
                              decision_mode='sample' if sample else 'greedy', precision='bf16')
    model = Model().train()
    report = evaluate_games(model, config, engine=Path('fake'), output_dir=tmp_path,
                            checkpoint_identity='checkpoint', engine_identity='native',
                            training_seed_hashes=frozenset(), training_player_groups=frozenset(),
                            engine_factory=engines.create, session_factory=engines.session,
                            batch_decision=batch)
    assert report.complete
    assert calls == [3, 1, 3, 1]
    assert all(len(session.history) == 2 for session in engines.sessions)
    assert all(client.closed for client in engines.clients)
    assert model.training
    saved = json.loads((tmp_path / 'evaluation.json').read_text())
    assert saved['execution'] == {
        'precision': 'bf16', 'compile_targets': [], 'batch_size': 3,
        'batch_wait_ms': 0.0,
        'decision_mode': config.decision_mode,
        'sampling_seed_policy': 'sha256-config-seed-game-key-v1',
        **({'greedy_tie_break': GREEDY_TIE_BREAK_VERSION} if not sample else {}),
    }


def test_batch_failure_propagates_without_single_game_retry_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engines = Engines(barrier=threading.Barrier(2))
    model = Model().train()
    calls = 0

    def fail(sessions: Sequence[OnlineSession], observations: Sequence[Observation],
             spaces: Sequence[ActionSpace], sample: bool) -> list[tuple[str, ...]]:
        nonlocal calls
        calls += 1
        assert len(sessions) == 2
        raise RuntimeError('inference failed')

    monkeypatch.setattr(evaluation, 'wait', _all_ready)
    with pytest.raises(RuntimeError, match='inference failed'):
        evaluate_games(model, EvaluationConfig(characters=('IRONCLAD',),
                                               games_per_character=2, workers=2),
                       engine=Path('fake'), output_dir=tmp_path,
                       checkpoint_identity='checkpoint', engine_identity='native',
                       training_seed_hashes=frozenset(), training_player_groups=frozenset(),
                       engine_factory=engines.create, session_factory=engines.session,
                       batch_decision=fail)
    assert calls == 1
    assert all(not session.history for session in engines.sessions)
    assert all(client.closed for client in engines.clients)
    assert model.training


@pytest.mark.parametrize('sample', [False, True])
def test_native_evaluation_uses_batch_sessions_inherited_precision_and_stable_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample: bool,
) -> None:
    created: list[PolicySession] = []
    seeds: list[int] = []

    class RecordingSession(PolicySession):
        def __init__(self, model: MLXPolicy, *, seed: int = 0) -> None:
            super().__init__(model, seed=seed)
            created.append(self)
            seeds.append(seed)

    monkeypatch.setattr(evaluation, 'PolicySession', RecordingSession)
    monkeypatch.setattr(evaluation, 'wait', _all_ready)
    engines = Engines(barrier=threading.Barrier(2))
    model = mlx_policy()
    model.set_compute_dtype(mx.bfloat16)
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=2, workers=2,
                              decision_mode='sample' if sample else 'greedy')
    report = evaluate_games(model, config, engine=Path('fake'), output_dir=tmp_path,
                            checkpoint_identity='checkpoint', engine_identity='native',
                            training_seed_hashes=frozenset(), training_player_groups=frozenset(),
                            engine_factory=engines.create)
    assert report.complete
    assert len(created) == 2
    assert all(session.history_length == 2 and session.event_count == 4 for session in created)
    assert seeds == [
        evaluation_session_seed(config, job) for job in evaluation_games(config)]
    saved = json.loads((tmp_path / 'evaluation.json').read_text())
    assert saved['execution']['precision'] == 'bf16'
    if sample:
        assert 'greedy_tie_break' not in saved['execution']
    else:
        assert saved['execution']['greedy_tie_break'] == 'public-command-v1'


@pytest.mark.parametrize('sample', [False, True])
def test_mlx_game_actions_are_stable_across_worker_and_batch_settings(
    tmp_path: Path, sample: bool,
) -> None:
    model = mlx_policy()
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=2,
                              decision_mode='sample' if sample else 'greedy', workers=1,
                              batch_size=1)
    serial, concurrent = Engines(), Engines(barrier=threading.Barrier(2))
    for name, engines, settings in (
        ('serial', serial, config),
        ('concurrent', concurrent, replace(config, workers=2, batch_size=2, batch_wait_ms=2.)),
    ):
        report = evaluate_games(
            model, settings, engine=Path('fake'), output_dir=tmp_path / name,
            checkpoint_identity='checkpoint', engine_identity='fixture',
            training_seed_hashes=frozenset(), training_player_groups=frozenset(),
            engine_factory=engines.create)
        assert report.complete and all(result.actions == 2 for result in report.results)
    assert {client.seed: client.commands for client in serial.clients} == {
        client.seed: client.commands for client in concurrent.clients}


def test_resume_accepts_new_batch_capacity_and_keeps_completed_games(tmp_path: Path) -> None:
    engines = Engines()
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=3, batch_size=2)

    def interrupt(report: EvaluationReport) -> None:
        if report.results:
            raise KeyboardInterrupt

    def run(settings: EvaluationConfig,
            progress: Callable[[EvaluationReport], None] | None = None) -> EvaluationReport:
        return evaluate_games(Model(), settings, engine=Path('fake'), output_dir=tmp_path,
                              checkpoint_identity='checkpoint', engine_identity='native',
                              training_seed_hashes=frozenset(), training_player_groups=frozenset(),
                              engine_factory=engines.create, session_factory=engines.session,
                              on_progress=progress)

    with pytest.raises(KeyboardInterrupt):
        run(config, interrupt)
    saved = json.loads((tmp_path / 'evaluation.json').read_text())
    completed = {row['character'] + ':' + row['seed'] for row in saved['results']}
    engines.starts.clear()
    report = run(replace(config, batch_size=1, batch_wait_ms=2.0))
    assert report.complete
    assert len(engines.starts) == 3 - len(completed)
    assert not {character + ':' + seed for character, seed in engines.starts} & completed
    resumed = json.loads((tmp_path / 'evaluation.json').read_text())
    assert resumed['identity'] == saved['identity']
    assert resumed['execution']['batch_size'] == 1
    assert resumed['execution']['batch_wait_ms'] == 2.0


def test_resume_normalizes_inherited_and_explicit_effective_precision(tmp_path: Path) -> None:
    model = mlx_policy()
    model.set_compute_dtype(mx.bfloat16)
    engines = Engines()
    inherited = EvaluationConfig(characters=('IRONCLAD',), games_per_character=2)

    def run(config: EvaluationConfig) -> EvaluationReport:
        return evaluate_games(model, config, engine=Path('fake'), output_dir=tmp_path,
                              checkpoint_identity='checkpoint', engine_identity='native',
                              training_seed_hashes=frozenset(), training_player_groups=frozenset(),
                              engine_factory=engines.create, session_factory=engines.session)

    first = run(inherited)
    assert first.complete
    engines.starts.clear()
    explicit = run(replace(inherited, precision='bf16'))
    assert explicit.identity == first.identity
    assert not engines.starts
    saved = json.loads((tmp_path / 'evaluation.json').read_text())
    assert saved['binding']['config']['precision'] == 'bf16'
    assert saved['execution']['precision'] == 'bf16'
    assert evaluation_config_identity(resolve_evaluation_config(inherited, model)) != (
        evaluation_config_identity(resolve_evaluation_config(
            replace(inherited, precision='fp32'), model)))
    with pytest.raises(ValueError, match='identity mismatch'):
        run(replace(inherited, precision='fp32'))


def test_game_evaluation_destination_uses_resolved_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / 'trace-manifest.json').write_text(json.dumps({'runs': []}))
    args = parse_args(['--set', f'data.dataset={tmp_path}',
        '--set', f'output.directory={tmp_path}'])
    model = mlx_policy()
    model.set_compute_dtype(mx.bfloat16)
    requested: list[str] = []

    def fake_evaluate(model: MLXPolicy, config: EvaluationConfig, *, engine: Path,
                      output_dir: Path, checkpoint_identity: str,
                      training_seed_hashes: frozenset[str], training_player_groups: frozenset[str],
                      engine_identity: str | None = None,
                      on_progress: Callable[[EvaluationReport], None] | None = None,
                      ) -> EvaluationReport:
        requested.append(config.precision)
        return EvaluationReport('evaluation', (), 0, config.characters)

    monkeypatch.setattr(game_evaluation, 'evaluate_games', fake_evaluate)
    ui = TrainingUI(manage_signals=False)
    inherited = game_evaluation.run_games(args, model, ui, epoch=1, engine_identity='native')
    args.eval_precision = 'bf16'
    explicit = game_evaluation.run_games(args, model, ui, epoch=1, engine_identity='native')
    assert explicit['suite'] == inherited['suite']
    assert explicit['results_path'] == inherited['results_path']
    args.eval_precision = 'inherit'
    model.set_compute_dtype(mx.float32)
    changed = game_evaluation.run_games(args, model, ui, epoch=1, engine_identity='native')
    assert changed['suite'] != inherited['suite']
    assert changed['results_path'] != inherited['results_path']
    old_suite = hashlib.sha256((_legacy_config_identity(evaluation_config(args))
                               + 'native').encode()).hexdigest()
    assert changed['suite'] != old_suite
    assert not str(changed['results_path']).endswith(f'-{old_suite[:12]}/evaluation.json')
    assert requested == ['inherit', 'bf16', 'inherit']


@pytest.mark.parametrize('partial', [False, True])
def test_legacy_guid_greedy_journal_is_not_reused_after_tie_break_change(
    tmp_path: Path, partial: bool,
) -> None:
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=3,
                              precision='fp32', workers=2, batch_size=1)
    jobs = evaluation_games(config)
    finished = jobs[:1] if partial else jobs
    old_binding: dict[str, object] = {
        'version': 'autospire-autonomous-evaluation-v3',
        'checkpoint': 'checkpoint', 'config': _legacy_config(config), 'engine': 'native',
        'player_group': hashlib.sha256(b'autospire-autonomous-evaluation').hexdigest(),
        'training_seeds': [], 'training_players': [],
    }
    old_identity = _legacy_digest({**old_binding, 'config': _legacy_config_identity(config)})
    results = [asdict(GameResult(job.character, job.seed, 'death', 2, 0.1, None, None, 0))
               for job in finished]
    (tmp_path / 'evaluation.json').write_text(json.dumps({
        'identity': old_identity, 'binding': old_binding, 'results': results,
        'complete': not partial,
    }))
    engines = Engines()

    def run(settings: EvaluationConfig) -> EvaluationReport:
        return evaluate_games(Model(), settings, engine=Path('fake'), output_dir=tmp_path,
                              checkpoint_identity='checkpoint', engine_identity='native',
                              training_seed_hashes=frozenset(), training_player_groups=frozenset(),
                              engine_factory=engines.create, session_factory=engines.session)

    with pytest.raises(ValueError, match='identity mismatch'):
        run(replace(config, batch_wait_ms=2.0))
    assert not engines.starts
    saved = json.loads((tmp_path / 'evaluation.json').read_text())
    assert saved['identity'] == old_identity
    assert saved['results'] == results
    with pytest.raises(ValueError, match='identity mismatch'):
        run(replace(config, precision='bf16'))

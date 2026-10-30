"""Autonomous evaluation owns generated histories and survives interrupted suites."""

import hashlib
import json
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.engine import EngineError
from game.observation import Observation, ObservationAdapter
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_model import MLXPolicy
from training.evaluation import (
    EvaluationConfig,
    EvaluationEngine,
    EvaluationPolicy,
    EvaluationReport,
    GameResult,
    OnlineSession,
    evaluate_games,
    evaluation_config_identity,
    evaluation_games,
)

_FIXTURE = Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json'


def mlx_policy() -> MLXPolicy:
    raw = json.loads(_FIXTURE.read_text())['before']
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    return MLXPolicy(Vocabulary.from_observations([observation]), MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=16, trace_loops=1,
        flow_dimension=16, flow_heads=2, flow_layers=1, flow_steps=2))


def mlx_global_key() -> mx.array:
    key: object = getattr(mx.random.state, '__getitem__')(0)
    assert isinstance(key, mx.array)
    snapshot = mx.array(key)
    mx.eval(snapshot)
    return snapshot


class Model:
    def __init__(self) -> None:
        self.training = True

    def train(self, mode: bool = True) -> 'Model':
        self.training = mode
        return self

    def eval(self) -> 'Model':
        return self.train(False)


def test_public_evaluation_imports_do_not_load_torch() -> None:
    subprocess.run([sys.executable, '-c',
                    'import sys; import training.evaluation; import training.game_evaluation; '
                    'assert "torch" not in sys.modules'], check=True)


class Session:
    def __init__(self) -> None:
        self.history: list[tuple[str, ...]] = []
        self.thread_ids: set[int] = set()

    def act(self, observation: Observation, space: ActionSpace) -> tuple[str, ...]:
        self.thread_ids.add(threading.get_ident())
        # Follow a real legal multi-token path; do not use fixture teacher labels.
        cursor = space.structure.start()
        tokens: tuple[str, ...] = ()
        while options := space.structure.choices(cursor):
            selected = options[0]
            tokens += (selected,)
            cursor = space.structure.advance(cursor, selected)
        self.history.append(tokens)
        return tokens


class Engines:
    def __init__(self, *, barrier: threading.Barrier | None = None,
                 failure: str | None = None) -> None:
        self.barrier = barrier
        self.failure = failure
        self.clients: list[Client] = []
        self.sessions: list[Session] = []
        self.starts: list[tuple[str, str]] = []
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def create(self, engine: Path, timeout: float) -> EvaluationEngine:
        client = Client(self)
        with self.lock:
            self.clients.append(client)
        return client

    def session(self, model: EvaluationPolicy) -> OnlineSession:
        session = Session()
        self.sessions.append(session)
        return session


class Client:
    def __init__(self, owner: Engines) -> None:
        self.owner = owner
        self.steps = 0
        self.closed = False
        self.character = ''
        self.seed = ''
        self.commands: list[dict[str, Any]] = []

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        with self.owner.lock:
            self.owner.active += 1
            self.owner.max_active = max(self.owner.max_active, self.owner.active)
        try:
            if command['cmd'] == 'start_run':
                self.character, self.seed = command['character'], command['seed']
                self.owner.starts.append((self.character, self.seed))
                if self.owner.barrier is not None:
                    self.owner.barrier.wait(timeout=5)
                if self.owner.failure is not None:
                    raise EngineError(self.owner.failure)
            else:
                self.commands.append(deepcopy(command))
                self.steps += 1
                if self.steps == 2:
                    return dict(decision='game_over', victory=self.character == 'IRONCLAD',
                                context=dict(act=2, floor=1, room_type='Ancient'))
            time.sleep(0.01)
            return deepcopy(json.loads(_FIXTURE.read_text())['before'])
        finally:
            with self.owner.lock:
                self.owner.active -= 1

    def close(self) -> None:
        self.closed = True


def run(output: Path, engines: Engines, config: EvaluationConfig,
        *, progress: Callable[[EvaluationReport], None] | None = None,
        checkpoint: str = 'checkpoint-a', native: str = 'native-a',
        seeds: frozenset[str] = frozenset(),
        players: frozenset[str] = frozenset(), model: Model | None = None) -> EvaluationReport:
    return evaluate_games(model or Model(), config, engine=Path('fake'), output_dir=output,
                          checkpoint_identity=checkpoint, engine_identity=native,
                          training_seed_hashes=seeds, training_player_groups=players,
                          engine_factory=engines.create, session_factory=engines.session,
                          on_progress=progress)


def test_concurrent_engines_share_central_model_and_isolated_generated_history(tmp_path: Path) -> None:
    engines = Engines(barrier=threading.Barrier(4))
    model = Model().train()
    config = EvaluationConfig(characters=('IRONCLAD', 'SILENT'), games_per_character=2, workers=4)
    report = run(tmp_path, engines, config, model=model)
    assert report.complete
    assert engines.max_active == 4
    assert len(engines.sessions) == 4
    assert all(len(session.history) == 2 for session in engines.sessions)
    assert all(session.thread_ids == {threading.get_ident()} for session in engines.sessions)
    assert len({id(session.history) for session in engines.sessions}) == 4
    assert all(client.closed for client in engines.clients)
    assert model.training
    assert report.metrics()['ironclad/win_rate'] == 1
    assert report.metrics()['silent/win_rate'] == 0
    assert report.metrics()['macro_win_rate'] == 0.5
    assert {(r.act_reached, r.act_floor_reached) for r in report.results} == {(2, 1)}
    starts = list(engines.starts)
    resumed = run(tmp_path, engines, config)
    assert resumed == report
    assert engines.starts == starts


def test_mlx_policy_evaluates_fixture_games_without_changing_training_state(tmp_path: Path) -> None:
    model = mlx_policy()
    model.train()
    before = model.parameter_arrays()
    key = model.training_key
    global_key = mlx_global_key()
    engines = Engines()
    report = evaluate_games(
        model, EvaluationConfig(characters=('IRONCLAD',), games_per_character=1, workers=1),
        engine=Path('fake'), output_dir=tmp_path, checkpoint_identity='mlx-checkpoint',
        engine_identity='fixture', training_seed_hashes=frozenset(),
        training_player_groups=frozenset(), engine_factory=engines.create)
    assert report.complete and report.results[0].actions == 2
    assert report.results[0].outcome == 'victory'
    assert model.training and model.weight_version == 0
    assert model.training_key is key
    assert all(value is before[name] for name, value in model.parameter_arrays().items())
    assert bool(mx.array_equal(mlx_global_key(), global_key))
    assert all(client.closed for client in engines.clients)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_mlx_evaluation_precision_and_interruption_preserve_training_checkpoint(
    tmp_path: Path, precision: str,
) -> None:
    model = mlx_policy()
    # Switch compute precision in both directions while preserving FP32 masters.
    original_precision = mx.float32 if precision == 'bf16' else mx.bfloat16
    model.set_compute_dtype(original_precision)
    model.mark_updated()
    before = model.parameter_arrays()
    training_key = model.training_key
    python_rng = random.getstate()
    global_key = mlx_global_key()
    observed_dtypes: set[mx.Dtype] = set()

    def interrupt(report: EvaluationReport) -> None:
        random.random()
        mx.eval(mx.random.uniform())
        observed_dtypes.add(model.compute_dtype)
        assert all(value.dtype == mx.float32 for value in model.parameter_arrays().values())
        if report.results:
            assert report.results[0].actions == 2
            raise KeyboardInterrupt

    engines = Engines()
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=1,
                              precision='bf16' if precision == 'bf16' else 'fp32', workers=1)
    with pytest.raises(KeyboardInterrupt):
        evaluate_games(
            model, config, engine=Path('fake'), output_dir=tmp_path,
            checkpoint_identity='checkpoint', engine_identity='fixture',
            training_seed_hashes=frozenset(), training_player_groups=frozenset(),
            engine_factory=engines.create, on_progress=interrupt)
    assert observed_dtypes == {mx.bfloat16 if precision == 'bf16' else mx.float32}
    assert model.compute_dtype == original_precision
    assert model.training and model.weight_version == 1
    assert model.training_key is training_key
    assert all(value is before[name] for name, value in model.parameter_arrays().items())
    assert random.getstate() == python_rng
    assert bool(mx.array_equal(mlx_global_key(), global_key))
    assert all(client.closed for client in engines.clients)


def test_interrupt_persists_completed_games_and_restarts_unfinished_seeds(tmp_path: Path) -> None:
    engines = Engines()
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=3, workers=2)

    def interrupt(report: EvaluationReport) -> None:
        if report.results:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, engines, config, progress=interrupt)
    saved = json.loads((tmp_path / 'evaluation.json').read_text())
    completed = {(row['character'], row['seed']) for row in saved['results']}
    assert len(completed) == 1
    assert all(client.closed for client in engines.clients)
    engines.starts.clear()
    report = run(tmp_path, engines, config)
    assert report.complete
    expected = {(job.character, job.seed) for job in evaluation_games(config)} - completed
    assert set(engines.starts) == expected
    assert len(report.results) == len({result.key for result in report.results}) == 3


@pytest.mark.parametrize('field', ['checkpoint', 'native', 'config', 'sources'])
def test_resume_rejects_foreign_checkpoint_config_engine_or_source_split(
    tmp_path: Path, field: str,
) -> None:
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=1, workers=1)
    engines = Engines()
    run(tmp_path, engines, config)
    options: dict[str, Any] = {}
    if field == 'checkpoint':
        options['checkpoint'] = 'changed'
    elif field == 'native':
        options['native'] = 'changed'
    elif field == 'sources':
        options['seeds'] = frozenset({'different-source'})
    else:
        config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=2, workers=1)
    with pytest.raises(ValueError, match='identity mismatch'):
        run(tmp_path, engines, config, **options)
    assert len(engines.starts) == 1


def test_source_seed_overlap_rejected_before_engine_launch(tmp_path: Path) -> None:
    engines = Engines()
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=1)
    seed_hash = hashlib.sha256(evaluation_games(config)[0].seed.encode()).hexdigest()
    with pytest.raises(ValueError, match='overlaps training'):
        run(tmp_path, engines, config, seeds=frozenset({seed_hash}))
    assert not engines.clients
    assert not (tmp_path / 'evaluation.json').exists()


def test_resume_can_change_workers_without_repeating_completed_games(tmp_path: Path) -> None:
    engines = Engines()
    original = EvaluationConfig(characters=('IRONCLAD', 'SILENT'),
                                games_per_character=2, workers=4)

    def interrupt(report: EvaluationReport) -> None:
        if report.results:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, engines, original, progress=interrupt)
    partial = json.loads((tmp_path / 'evaluation.json').read_text())
    assert len(partial['results']) == 1
    completed = partial['results'][0]
    assert partial['binding']['config']['workers'] == 4
    engines.starts.clear()
    resized = replace(original, workers=2)
    assert evaluation_config_identity(resized) == evaluation_config_identity(original)
    report = run(tmp_path, engines, resized)
    assert report.complete
    assert len(engines.starts) == 3
    assert (completed['character'], completed['seed']) not in engines.starts
    saved = json.loads((tmp_path / 'evaluation.json').read_text())
    assert saved['identity'] == partial['identity']
    assert saved['binding']['config']['workers'] == 2


def test_semantic_benchmark_settings_have_different_identities() -> None:
    config = EvaluationConfig(characters=('IRONCLAD', 'SILENT'), games_per_character=2)
    changes = (
        replace(config, characters=('IRONCLAD',)), replace(config, games_per_character=3),
        replace(config, ascension=1), replace(config, seed=999),
        replace(config, max_actions=10), replace(config, max_seconds=60),
        replace(config, engine_timeout=5),
    )
    for changed in changes:
        assert evaluation_config_identity(config) != evaluation_config_identity(changed)


@pytest.mark.parametrize('failure,outcome', [
    ('engine response timed out', 'timeout'), ('native handler failed', 'engine_error'),
])
def test_native_failures_are_distinct_from_deaths_and_still_cleanup(
    tmp_path: Path, failure: str, outcome: str,
) -> None:
    engines = Engines(failure=failure)
    report = run(tmp_path, engines, EvaluationConfig(characters=('IRONCLAD',), games_per_character=1))
    assert report.results[0].outcome == outcome
    assert report.metrics()['death'] == report.metrics()['victory'] == 0
    assert report.metrics()[outcome] == 1
    assert all(client.closed for client in engines.clients)


def test_budget_timeout_is_not_a_death(tmp_path: Path) -> None:
    engines = Engines()
    report = run(tmp_path, engines, EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1, max_actions=1))
    assert report.results[0].outcome == 'timeout'
    assert report.results[0].actions == 1
    assert len(engines.sessions[0].history) == 1


def test_macro_rate_weights_characters_not_partial_game_counts() -> None:
    results = (
        GameResult('IRONCLAD', 'a', 'victory', 1, 1, None, None, None),
        GameResult('IRONCLAD', 'b', 'victory', 1, 1, None, None, None),
        GameResult('SILENT', 'a', 'death', 1, 1, None, None, None),
    )
    report = EvaluationReport('x', results, 4, ('IRONCLAD', 'SILENT'))
    assert report.metrics()['macro_win_rate'] == 0.5
    assert 'ironclad/mean_act_reached' not in report.metrics()
    assert 'ironclad/mean_bosses_defeated' not in report.metrics()


def test_interrupt_closes_active_child_processes(tmp_path: Path) -> None:
    import subprocess
    import sys

    launched: list[subprocess.Popen[bytes]] = []
    clients: list['ProcessClient'] = []
    both_launched = threading.Event()
    lock = threading.Lock()

    class ProcessClient:
        def __init__(self) -> None:
            self.closed = threading.Event()
            self.process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
            with lock:
                self.index = len(launched)
                launched.append(self.process)
                clients.append(self)
                if len(launched) == 2:
                    both_launched.set()

        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            assert both_launched.wait(timeout=5)
            if self.index == 1:
                assert self.closed.wait(timeout=5)
            return dict(decision='game_over', victory=True)

        def close(self) -> None:
            self.closed.set()
            self.process.terminate()
            self.process.wait(timeout=5)

    def engine_factory(path: Path, timeout: float) -> EvaluationEngine:
        return ProcessClient()

    def interrupt(report: EvaluationReport) -> None:
        if report.results:
            raise KeyboardInterrupt

    owner = Engines()
    with pytest.raises(KeyboardInterrupt):
        evaluate_games(Model(), EvaluationConfig(
            characters=('IRONCLAD', 'SILENT'), games_per_character=1, workers=2),
            engine=Path('fake'), output_dir=tmp_path, checkpoint_identity='test',
            training_seed_hashes=frozenset(), training_player_groups=frozenset(),
            engine_identity='test-native', engine_factory=engine_factory,
            session_factory=owner.session, on_progress=interrupt)
    assert len(launched) == 2
    assert all(process.poll() is not None for process in launched)
    assert all(client.closed.is_set() for client in clients)


def test_boss_statistics_require_survival_evidence() -> None:
    from training.evaluation import EvaluationGame, _RunningGame

    dead = _RunningGame(EvaluationGame('IRONCLAD', 'a'), Session())
    dead.observe(dict(decision='combat_play', context=dict(act=1, floor=15, room_type='Boss')))
    dead.observe(dict(decision='game_over', victory=False,
                      context=dict(act=1, floor=15, room_type='Boss')))
    assert dead.result('death').bosses_defeated == 0
    won = _RunningGame(EvaluationGame('IRONCLAD', 'a'), Session())
    won.observe(dict(decision='combat_play', context=dict(act=1, floor=15, room_type='Boss')))
    won.observe(dict(decision='card_select', context=dict(act=1, floor=15, room_type='Boss')))
    assert won.result('timeout').bosses_defeated == 0
    won.observe(dict(decision='reward_screen', context=dict(act=1, floor=15, room_type='Boss')))
    won.observe(dict(decision='reward_screen', context=dict(act=1, floor=15, room_type='Boss')))
    assert won.result('victory').bosses_defeated == 1


def _confirmation(revision: str) -> dict[str, Any]:
    # Minimal public flow input: it intentionally lacks model-observation fields,
    # proving an automatic-only frame never reaches ObservationAdapter/session.
    return dict(type='decision', decision='event_choice', autospire=dict(
        schema='autospire-observation-v1', action_ir_schema='autospire-action-ir-v1',
        revision=revision, cards=[], potions=[], enemies=[],
        choices=[dict(ref='confirm', index=0, kind='PROCEED', action='choose_option',
                      argument='option_index', enabled=True)],
        legal_actions=[dict(tokens=['choose_option', 'confirm'],
                            parameters=[dict(role='choice', ref='confirm')],
                            command=dict(cmd='action', action='choose_option',
                                         args=dict(option_index=0)))],
    ))


class AutomaticEngines(Engines):
    def __init__(self, mode: str = 'external') -> None:
        super().__init__()
        self.mode = mode
        self.commands: list[dict[str, Any]] = []
        self.current = _confirmation('auto-0')
        self.revision = 0

    def create(self, engine: Path, timeout: float) -> EvaluationEngine:
        owner = self

        class AutomaticClient(Client):
            def request(self, command: dict[str, Any]) -> dict[str, Any]:
                from game.automatic import automatic_command

                owner.commands.append(command)
                if command['cmd'] == 'start_run':
                    return deepcopy(owner.current)
                if command['cmd'] == 'action':
                    return dict(decision='game_over', victory=True)
                assert command['cmd'] == 'advance'
                if owner.mode == 'failure':
                    raise EngineError('native automatic handler failed')
                receipt: dict[str, Any] = dict(version=1, steps=[], stop='no_progress')
                if owner.mode == 'stuck':
                    return dict(deepcopy(owner.current), automatic=receipt)
                if owner.mode == 'pending':
                    receipt['stop'] = 'pending'
                    return dict(deepcopy(owner.current), automatic=receipt)
                count = command['max_steps'] if owner.mode == 'loop' else 2
                for index in range(count):
                    before = deepcopy(owner.current)
                    owner.revision += 1
                    if owner.mode in {'external', 'pending_external'} and index == count - 1:
                        after = json.loads(_FIXTURE.read_text())['before']
                    else:
                        after = _confirmation(f'auto-{owner.revision}')
                    receipt['steps'].append(dict(command=automatic_command(before), before=before,
                                                 after=deepcopy(after), executed=True,
                                                 completed=not (owner.mode == 'pending_external'
                                                                and index == count - 1)))
                    owner.current = after
                receipt['stop'] = ('pending' if owner.mode == 'pending_external' else
                                   'no_progress' if owner.mode == 'partial_stuck' else
                                   'budget' if owner.mode == 'loop' else 'external')
                return dict(deepcopy(owner.current), automatic=receipt)

        client = AutomaticClient(self)
        self.clients.append(client)
        return client


def test_automatic_confirmations_use_native_advance_without_model_history(tmp_path: Path) -> None:
    engines = AutomaticEngines()
    result = run(tmp_path, engines, EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1, max_actions=3))
    assert result.results[0].outcome == 'victory'
    assert result.results[0].actions == 1
    assert len(engines.sessions) == 1
    assert len(engines.sessions[0].history) == 1
    assert [command['cmd'] for command in engines.commands] == ['start_run', 'advance', 'action']
    assert engines.commands[1]['max_steps'] == 3
    assert engines.clients[0].closed


def test_automatic_only_chain_consumes_bounded_native_budget(tmp_path: Path) -> None:
    engines = AutomaticEngines(mode='loop')
    result = run(tmp_path, engines, EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1, max_actions=35))
    assert result.results[0].outcome == 'timeout'
    assert result.results[0].actions == 0
    assert engines.sessions[0].history == []
    assert [command['max_steps'] for command in engines.commands[1:]] == [32, 3]
    diagnostic = timeout_diagnostics(result.results[0])
    assert diagnostic['reason'] == 'action_budget'
    assert diagnostic['native_actions'] == 35
    assert len(diagnostic['recent_actions']) == 8
    assert all(row['source'] == 'automatic' for row in diagnostic['recent_actions'])
    assert engines.clients[0].closed


def test_pending_empty_advance_submits_sole_confirmation_without_policy_history(tmp_path: Path) -> None:
    engines = AutomaticEngines(mode='pending')
    report = run(tmp_path, engines, EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1, max_actions=1))
    assert report.results[0].outcome == 'victory'
    assert report.results[0].actions == 0
    assert engines.sessions[0].history == []
    assert [c['cmd'] for c in engines.commands] == ['start_run', 'advance', 'action']
    assert engines.commands[-1] == dict(cmd='action', action='choose_option', args=dict(option_index=0))
    assert engines.clients[0].closed


def test_pending_external_choice_uses_policy_without_repeating_advance(tmp_path: Path) -> None:
    engines = AutomaticEngines(mode='pending_external')
    report = run(tmp_path, engines, EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1, max_actions=3))
    assert report.results[0].outcome == 'victory'
    assert report.results[0].actions == len(engines.sessions[0].history) == 1
    assert [c['cmd'] for c in engines.commands] == ['start_run', 'advance', 'action']
    assert engines.clients[0].closed


def test_partial_automatic_no_progress_stops_immediately(tmp_path: Path) -> None:
    engines = AutomaticEngines(mode='partial_stuck')
    report = run(tmp_path, engines, EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1))
    assert report.results[0].outcome == 'engine_error'
    assert report.results[0].error == 'automatic advance made no progress'
    assert [c['cmd'] for c in engines.commands] == ['start_run', 'advance']
    assert report.results[0].actions == 0
    assert engines.sessions[0].history == []
    assert engines.clients[0].closed


@pytest.mark.parametrize('mode,error', [('failure', 'handler failed'), ('stuck', 'no progress')])
def test_failed_or_stuck_automatic_advance_reports_error_and_closes_engine(
    tmp_path: Path, mode: str, error: str,
) -> None:
    engines = AutomaticEngines(mode)
    result = run(tmp_path, engines, EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1))
    assert result.results[0].outcome == 'engine_error'
    assert error in (result.results[0].error or '')
    assert result.results[0].actions == 0
    assert engines.sessions[0].history == []
    assert engines.clients[0].closed


@pytest.mark.parametrize('stop,outcome,policy_actions', [
    ('external', 'death', 2), ('no_progress', 'engine_error', 1),
])
def test_boss_exit_inside_automatic_batch_is_counted_without_extra_policy_history(
    tmp_path: Path, stop: str, outcome: str, policy_actions: int,
) -> None:
    from game.automatic import automatic_command

    owner = Engines()
    combat = json.loads(_FIXTURE.read_text())['before']
    combat['decision'] = 'combat_play'
    combat['context'].update(act=1, floor=15, room_type='Boss')
    combat['autospire'].pop('prompt', None)
    combat['autospire']['choices'] = []
    combat['autospire']['legal_actions'] = [dict(
        tokens=['end_turn'], parameters=[], command=dict(cmd='action', action='end_turn', args={}))]
    confirmation = _confirmation('boss-confirm')
    confirmation['context'] = dict(act=1, floor=15, room_type='Boss')
    reward = _confirmation('boss-reward')
    reward['decision'] = 'reward_screen'
    reward['context'] = dict(act=1, floor=15, room_type='Boss')
    reward['autospire']['choices'] = []
    reward['autospire']['rewards'] = []
    reward['autospire']['legal_actions'] = [dict(
        tokens=['leave_rewards'], parameters=[],
        command=dict(cmd='action', action='leave_rewards', args={}))]
    external = json.loads(_FIXTURE.read_text())['before']
    external['context'].update(act=2, floor=1, room_type='Ancient')

    class BossClient(Client):
        def request(self, command: dict[str, Any]) -> dict[str, Any]:
            if command['cmd'] == 'start_run':
                return deepcopy(combat)
            if command['cmd'] == 'advance':
                steps = [dict(command=automatic_command(before), before=deepcopy(before),
                              after=deepcopy(after), executed=True, completed=True)
                         for before, after in ((confirmation, reward), (reward, external))]
                return dict(deepcopy(external), automatic=dict(version=1, stop=stop, steps=steps))
            self.steps += 1
            if self.steps == 1:
                return deepcopy(confirmation)
            return dict(decision='game_over', victory=False,
                        context=dict(act=2, floor=1, room_type='Ancient'))

    def factory(path: Path, timeout: float) -> EvaluationEngine:
        client = BossClient(owner)
        owner.clients.append(client)
        return client

    report = evaluate_games(Model(), EvaluationConfig(
        characters=('IRONCLAD',), games_per_character=1, max_actions=4),
        engine=Path('fake'), output_dir=tmp_path, checkpoint_identity='boss-test',
        training_seed_hashes=frozenset(), training_player_groups=frozenset(),
        engine_identity='fake-native', engine_factory=factory, session_factory=owner.session)
    result, = report.results
    assert result.outcome == outcome
    assert result.actions == len(owner.sessions[0].history) == policy_actions
    assert result.bosses_defeated == 1
    assert (result.act_reached, result.act_floor_reached) == (2, 1)
    assert result.floor_reached == 16
    assert owner.clients[0].closed


class LoopingClient(Client):
    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        if command['cmd'] == 'start_run':
            self.character, self.seed = command['character'], command['seed']
        else:
            self.steps += 1
        raw: dict[str, Any] = deepcopy(json.loads(_FIXTURE.read_text())['before'])
        # Native revisions change even when the public game state repeats.
        raw['autospire']['revision'] = str(self.steps)
        return raw


class LoopingEngines(Engines):
    def create(self, engine: Path, timeout: float) -> EvaluationEngine:
        client = LoopingClient(self)
        self.clients.append(client)
        return client


def timeout_diagnostics(result: GameResult) -> dict[str, Any]:
    assert result.error is not None
    value: dict[str, Any] = json.loads(result.error.split('; diagnostics=', 1)[1])
    return value


def test_action_timeout_retains_bounded_commands_and_revision_independent_repetition(
    tmp_path: Path,
) -> None:
    engines = LoopingEngines()
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=1, max_actions=12)
    report = run(tmp_path, engines, config)
    result = report.results[0]
    diagnostic = timeout_diagnostics(result)
    assert result.outcome == 'timeout' and result.actions == 12
    assert diagnostic['reason'] == 'action_budget'
    assert diagnostic['native_actions'] == 12
    assert diagnostic['last_decision'] == 'card_select'
    recent = diagnostic['recent_actions']
    assert len(recent) == 8
    assert all(row['source'] == 'policy' for row in recent)
    assert all(row['command'] == {'cmd': 'action', 'action': 'select_cards',
                                 'args': {'indices': '2,0,4,1,3'}} for row in recent)
    assert len({row['state'] for row in recent}) == 1
    assert diagnostic['recent_repeated_state_action_pairs'] == 7
    # The existing string field roundtrips through the actual resume loader.
    assert run(tmp_path, engines, config) == report


def test_wall_time_and_engine_request_timeout_have_distinct_diagnostics(tmp_path: Path) -> None:
    config = EvaluationConfig(characters=('IRONCLAD',), games_per_character=1, max_seconds=0.001)
    timed = run(tmp_path / 'time', Engines(), config).results[0]
    diagnostic = timeout_diagnostics(timed)
    assert diagnostic['reason'] == 'time_budget'
    assert diagnostic['native_actions'] == 0
    assert diagnostic['last_decision'] == 'card_select'
    failed = run(tmp_path / 'request', Engines(failure='engine response timed out'), config)
    diagnostic = timeout_diagnostics(failed.results[0])
    assert diagnostic['reason'] == 'engine_request_timeout'
    assert diagnostic['last_decision'] is None
    assert diagnostic['recent_actions'] == []


def test_timeout_state_fingerprint_tracks_authoritative_v2_progress() -> None:
    from training.evaluation import EvaluationGame, _RunningGame

    raw: dict[str, Any] = dict(type='decision', decision='presentation', energy=99,
                              autospire=dict(schema='autospire-observation-v2', revision='a',
                                             state=dict(type='decision', decision='combat_play',
                                                        player={}, context=dict(act=1, floor=1),
                                                        energy=3, round=1)))
    game = _RunningGame(EvaluationGame('IRONCLAD', 'seed'), Session())
    game.observe(raw)
    original = game.last_state
    assert game.last_decision == 'combat_play'
    raw['energy'] = 98
    raw['autospire']['revision'] = 'b'
    game.observe(raw)
    assert game.last_state == original
    raw['autospire']['state']['energy'] = 2
    game.observe(raw)
    assert game.last_state != original
    previous = game.last_state
    raw['autospire']['state']['round'] = 2
    game.observe(raw)
    assert game.last_state != previous

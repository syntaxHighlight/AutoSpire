"""Resumable autonomous games with concurrent engines and one policy owner.

Only engine I/O runs in workers. Each game owns an online policy session; all
sessions share the caller's model and are advanced by the coordinating thread.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import random
import shutil
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Literal, Protocol

import mlx.core as mx

from game.action_structure import GREEDY_TIE_BREAK_VERSION
from game.actions import ActionSpace
from game.automatic import MAX_AUTOMATIC_STEPS, AdvanceResult, advance, automatic_command
from game.engine import EngineClient, EngineError
from game.observation import Observation, ObservationAdapter
from game.runtime import RUNTIME_MANIFEST_VERSION, runtime_files
from game.wire import ProtocolError, decision_response
from policy.mlx_model import MLXPolicy
from policy.mlx_session import PolicySession

CHARACTERS = ('IRONCLAD', 'SILENT', 'REGENT', 'NECROBINDER', 'DEFECT')
_EVALUATION_VERSION = 'autospire-autonomous-evaluation-v3'
_PLAYER_GROUP = hashlib.sha256(b'autospire-autonomous-evaluation').hexdigest()
Outcome = Literal['victory', 'death', 'timeout', 'engine_error']


@dataclass(frozen=True)
class EvaluationConfig:
    characters: tuple[str, ...] = CHARACTERS
    games_per_character: int = 10
    ascension: int = 0
    seed: int = 1729
    workers: int = 4
    batch_size: int = 16
    decision_mode: Literal['greedy', 'sample'] = 'greedy'
    precision: Literal['inherit', 'fp32', 'bf16'] = 'inherit'
    # Native action budget includes automatic confirmations. GameResult.actions
    # counts policy decisions only, matching retained training history.
    max_actions: int = 10000
    max_seconds: float = 1800
    engine_timeout: float = 30
    batch_wait_ms: float = 0.0

    def __post_init__(self) -> None:
        if (not self.characters or len(set(self.characters)) != len(self.characters)
                or any(c not in CHARACTERS for c in self.characters)):
            raise ValueError('evaluation characters must be distinct supported characters')
        for name in ('games_per_character', 'workers', 'batch_size', 'max_actions'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'evaluation {name} must be a positive integer')
        if self.decision_mode not in ('greedy', 'sample'):
            raise ValueError('evaluation decision_mode must be greedy or sample')
        if self.precision not in ('inherit', 'fp32', 'bf16'):
            raise ValueError('evaluation precision must be inherit, fp32 or bf16')
        if type(self.seed) is not int:
            raise ValueError('evaluation seed must be an integer')
        if type(self.ascension) is not int or not 0 <= self.ascension <= 10:
            raise ValueError('evaluation ascension must be between 0 and 10')
        for name in ('max_seconds', 'engine_timeout'):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not 0 < value < float('inf')):
                raise ValueError(f'evaluation {name} must be finite and positive')
        if (isinstance(self.batch_wait_ms, bool)
                or not isinstance(self.batch_wait_ms, (float, int))
                or not 0 <= self.batch_wait_ms < float('inf')):
            raise ValueError('evaluation batch_wait_ms must be finite and nonnegative')


class OnlineSession(Protocol):
    def act(self, observation: Observation, space: ActionSpace) -> tuple[str, ...]: ...


BatchDecision = Callable[
    [Sequence[OnlineSession], Sequence[Observation], Sequence[ActionSpace], bool],
    Sequence[tuple[str, ...]],
]


class EvaluationPolicy(Protocol):
    @property
    def training(self) -> bool: ...

    def eval(self) -> object: ...
    def train(self, mode: bool = True) -> object: ...


class EvaluationEngine(Protocol):
    def request(self, command: dict[str, Any]) -> dict[str, Any]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class EvaluationGame:
    character: str
    seed: str

    @property
    def key(self) -> str:
        return self.character + ':' + self.seed


@dataclass(frozen=True)
class GameResult:
    character: str
    seed: str
    outcome: Outcome
    actions: int
    seconds: float
    # Native floor is act-local. Do not label this as cumulative floors reached.
    act_reached: int | None
    act_floor_reached: int | None
    bosses_defeated: int | None
    error: str | None = None
    # Optional for journals written before cumulative progress was collected.
    floor_reached: int | None = None

    @property
    def key(self) -> str:
        return self.character + ':' + self.seed


@dataclass(frozen=True)
class EvaluationReport:
    identity: str
    results: tuple[GameResult, ...]
    expected_games: int
    characters: tuple[str, ...]

    @property
    def complete(self) -> bool:
        return len(self.results) == self.expected_games

    def metrics(self) -> dict[str, float]:
        """Wins / all completed attempts; infrastructure faults remain visible."""
        metrics: dict[str, float] = {'games': float(len(self.results))}
        rates = []
        for character in self.characters:
            rows = [row for row in self.results if row.character == character]
            counts = Counter(row.outcome for row in rows)
            prefix = character.lower() + '/'
            metrics[prefix + 'games'] = float(len(rows))
            for outcome in ('victory', 'death', 'timeout', 'engine_error'):
                metrics[prefix + outcome] = float(counts[outcome])
            if rows:
                rate = counts['victory'] / len(rows)
                rates.append(rate)
                metrics[prefix + 'win_rate'] = rate
                floors = [r.floor_reached for r in rows if r.floor_reached is not None]
                if floors:
                    metrics[prefix + 'mean_floor_reached'] = sum(floors) / len(floors)
                bosses = [r.bosses_defeated for r in rows if r.bosses_defeated is not None]
                if bosses:
                    metrics[prefix + 'mean_bosses_defeated'] = sum(bosses) / len(bosses)
        if len(rates) == len(self.characters):
            metrics['macro_win_rate'] = sum(rates) / len(rates)
        floors = [r.floor_reached for r in self.results if r.floor_reached is not None]
        if floors:
            metrics['mean_floor_reached'] = sum(floors) / len(floors)
        bosses = [r.bosses_defeated for r in self.results if r.bosses_defeated is not None]
        if bosses:
            metrics['mean_bosses_defeated'] = sum(bosses) / len(bosses)
        for outcome in ('victory', 'death', 'timeout', 'engine_error'):
            metrics[outcome] = float(sum(r.outcome == outcome for r in self.results))
        return metrics


def evaluation_games(config: EvaluationConfig) -> tuple[EvaluationGame, ...]:
    """Use the same fixed seed suite for every character and checkpoint."""
    seeds = [hashlib.sha256(f'autospire-evaluation:{config.seed}:{i}'.encode()).hexdigest()[:12]
             .upper() for i in range(config.games_per_character)]
    # Interleave characters so interrupted partial reports cover them evenly.
    return tuple(EvaluationGame(character, seed) for seed in seeds for character in config.characters)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def evaluation_config_identity(config: EvaluationConfig) -> str:
    """Fingerprint the benchmark; worker concurrency does not change its games.

    Character order, seeds, game counts, difficulty and stopping budgets remain
    bound so results from different evaluation protocols cannot be mixed.
    """
    semantic = asdict(config)
    semantic.pop('workers')
    semantic.pop('batch_size')
    semantic.pop('batch_wait_ms')
    # Stable exact-tie selection changes greedy decisions without changing
    # weights. Do not reuse journals produced by the old GUID-ordered policy.
    if config.decision_mode == 'greedy':
        semantic.pop('decision_mode')
        semantic['greedy_tie_break'] = GREEDY_TIE_BREAK_VERSION
    if config.precision == 'fp32':
        semantic.pop('precision')
    return _digest({'version': _EVALUATION_VERSION, 'config': semantic})


def resolve_evaluation_config(config: EvaluationConfig, model: EvaluationPolicy) -> EvaluationConfig:
    """Resolve inherited policy settings before fingerprinting an evaluation."""
    precision: str = config.precision
    if precision == 'inherit':
        precision = 'fp32'
        if isinstance(model, MLXPolicy):
            dtypes = {value.dtype for value in model.parameter_arrays().values()
                      if mx.issubdtype(value.dtype, mx.floating)}
            if dtypes == {mx.bfloat16}:
                precision = 'bf16'
            elif dtypes != {mx.float32}:
                raise ValueError('inherited evaluation weights must be uniformly fp32 or bf16')
    if precision == 'fp32':
        return replace(config, precision='fp32')
    if precision == 'bf16':
        return replace(config, precision='bf16')
    raise ValueError('effective evaluation precision must be fp32 or bf16')


@contextmanager
def evaluation_context(model: EvaluationPolicy, *, precision: str | None = None) -> Iterator[None]:
    """Pause training mode and isolate evaluation's precision and random streams.

    Explicit precision temporarily replaces MLX arrays while the coordinating
    thread owns the paused model. Restore the original arrays, rather than cast
    back, so BF16 rounding cannot change a training checkpoint or stale sessions.
    """
    python_rng = random.getstate()
    # MLX annotates its read-only random-state sentinel as object. Validate
    # its one-key boundary rather than shadowing the sentinel during restore.
    raw_key: object = getattr(mx.random.state, '__getitem__')(0)
    if not isinstance(raw_key, mx.array) or raw_key.shape != (2,) or raw_key.dtype != mx.uint32:
        raise RuntimeError('unsupported MLX global random state')
    global_key = mx.array(raw_key)
    mx.eval(global_key)
    was_training = model.training
    weights = model.parameter_arrays() if isinstance(model, MLXPolicy) else None
    try:
        if isinstance(model, MLXPolicy) and weights is not None and precision is not None:
            dtype = mx.bfloat16 if precision == 'bf16' else mx.float32
            model.load_weights([(name, value.astype(dtype) if mx.issubdtype(value.dtype, mx.floating)
                                 and value.dtype != dtype else value)
                                for name, value in weights.items()])
        model.eval()
        yield
    finally:
        try:
            if isinstance(model, MLXPolicy) and weights is not None:
                model.load_weights(list(weights.items()))
            model.train(was_training)
        finally:
            random.setstate(python_rng)
            high, low = global_key[0].item(), global_key[1].item()
            if not isinstance(high, int) or not isinstance(low, int):
                raise RuntimeError('invalid MLX global random key')
            mx.random.seed((high << 32) | low)


def evaluation_session_seed(config: EvaluationConfig, game: EvaluationGame) -> int:
    """Give each game a stable random stream independent of scheduling."""
    payload = f'autospire-policy-sampling:{config.seed}:{game.key}'
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], 'little')


def evaluation_engine_identity(engine: Path) -> str:
    """Bind results to effective built inputs and the selected .NET executable."""
    dotnet = Path(os.environ.get('AUTOSPIRE_DOTNET') or shutil.which('dotnet') or 'dotnet')
    return _digest({
        'manifest': RUNTIME_MANIFEST_VERSION,
        'files': {name: _hash_file(path) for name, path in runtime_files(engine).items()},
        'dotnet': _hash_file(dotnet),
    })


def _atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


@contextmanager
def _exclusive(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.evaluation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('evaluation output directory is already in use') from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _load_results(path: Path, identity: str, jobs: tuple[EvaluationGame, ...]) -> list[GameResult]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or payload.get('identity') != identity:
        raise ValueError('evaluation checkpoint/config/engine/source identity mismatch')
    raw_results = payload.get('results')
    if not isinstance(raw_results, list):
        raise ValueError('invalid evaluation results')
    results = []
    available = {job.key for job in jobs}
    for raw in raw_results:
        if not isinstance(raw, dict):
            raise ValueError('invalid evaluation result')
        try:
            result = GameResult(**raw)
        except TypeError as error:
            raise ValueError('invalid evaluation result fields') from error
        if (result.key not in available or result.outcome not in (
                'victory', 'death', 'timeout', 'engine_error')
                or type(result.actions) is not int or result.actions < 0
                or isinstance(result.seconds, bool)
                or not isinstance(result.seconds, (int, float))
                or not 0 <= result.seconds < float('inf')
                or any(v is not None and (type(v) is not int or v < 0) for v in (
                    result.act_reached, result.act_floor_reached, result.bosses_defeated,
                    result.floor_reached))
                or result.error is not None and not isinstance(result.error, str)):
            raise ValueError('invalid or duplicate evaluation result')
        available.remove(result.key)
        results.append(result)
    return results


@dataclass
class _RunningGame:
    job: EvaluationGame
    session: OnlineSession
    started: float = field(default_factory=time.monotonic)
    actions: int = 0
    native_actions: int = 0
    act: int | None = None
    floor: int | None = None
    act_floors: dict[int, int] = field(default_factory=dict)
    floor_history_complete: bool = True
    # Count only public transitions past a live boss fight, never a predicted outcome.
    defeated_bosses: set[tuple[int, int]] = field(default_factory=set)
    boss_room: tuple[int, int] | None = None
    engine: EvaluationEngine | None = None
    last_decision: str | None = None
    last_state: str | None = None
    recent_actions: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=8))

    def record_command(self, command: dict[str, Any], *, source: str) -> None:
        self.recent_actions.append({'source': source, 'decision': self.last_decision,
                                    'state': self.last_state, 'command': deepcopy(command)})

    def timeout_error(self, reason: str, config: EvaluationConfig,
                      detail: str | None = None) -> str:
        # Revisions identify wire snapshots, not changed game state or actions.
        pairs = {(row['state'], _digest({key: value for key, value in row['command'].items()
                                        if key != 'revision'})) for row in self.recent_actions}
        diagnostic = dict(reason=reason, native_actions=self.native_actions,
                          last_decision=self.last_decision, last_state=self.last_state,
                          max_actions=config.max_actions, max_seconds=config.max_seconds,
                          engine_timeout=config.engine_timeout,
                          recent_actions=list(self.recent_actions),
                          recent_repeated_state_action_pairs=len(self.recent_actions) - len(pairs))
        # Keep the existing journal schema and only persist bounded details on timeout.
        message = detail or f'evaluation {reason} exhausted'
        return message + '; diagnostics=' + json.dumps(diagnostic, sort_keys=True)

    def observe(self, raw: dict[str, Any]) -> None:
        raw = decision_response(raw)
        decision = raw.get('decision')
        self.last_decision = decision if isinstance(decision, str) else None
        snapshot = {key: raw.get(key) for key in (
            'decision', 'player', 'context', 'hand', 'enemies', 'energy', 'max_energy',
            'round', 'victory', 'can_skip')}
        extension = raw.get('autospire')
        if isinstance(extension, dict):
            snapshot['autospire'] = {key: value for key, value in extension.items()
                                     if key not in ('revision', 'state')}
        self.last_state = _digest(snapshot)
        context = raw.get('context')
        if not isinstance(context, dict):
            self.floor_history_complete = False
            return
        act, floor = context.get('act'), context.get('floor')
        if type(act) is not int or type(floor) is not int or act < 1 or floor < 0:
            self.floor_history_complete = False
            return
        # Public context.floor is native ActFloor, not TotalFloor. A game is
        # observed from start_run, including every automatic before/after and
        # its terminal state. Sum the maximum actually reached in each act;
        # repeated decisions at one floor must never increase the total. Only
        # a continuous history beginning in act 1 can establish this total.
        previous_act = max(self.act_floors, default=0)
        if act > previous_act + 1 or act < previous_act:
            self.floor_history_complete = False
        self.act_floors[act] = max(floor, self.act_floors.get(act, 0))
        if self.act is None or (act, floor) > (self.act, self.floor or 0):
            self.act, self.floor = act, floor
        victory = raw.get('decision') == 'game_over' and raw.get('victory') is True
        position = (act, floor)
        # Boss death is evidenced by surviving into a reward/next room/act, or
        # native victory; disappearance of enemies alone is not sufficient.
        if self.boss_room is not None and (victory or (
                raw.get('decision') != 'game_over' and (
                    position != self.boss_room or raw.get('decision') == 'reward_screen'))):
            self.defeated_bosses.add(self.boss_room)
            self.boss_room = None
        if context.get('room_type') == 'Boss' and raw.get('decision') == 'combat_play':
            self.boss_room = position

    def result(self, outcome: Outcome, error: str | None = None) -> GameResult:
        return GameResult(self.job.character, self.job.seed, outcome, self.actions,
                          time.monotonic() - self.started, self.act, self.floor,
                          len(self.defeated_bosses) if self.act is not None else None, error,
                          sum(self.act_floors.values())
                          if self.floor_history_complete and self.act_floors else None)


class _Engines:
    """Register before startup I/O so interruption can close in-flight clients."""

    def __init__(self) -> None:
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.clients: list[EvaluationEngine] = []

    def add(self, client: EvaluationEngine) -> None:
        with self.lock:
            if self.stopping.is_set():
                client.close()
                raise EngineError('evaluation interrupted during engine launch')
            self.clients.append(client)

    def remove(self, client: EvaluationEngine) -> None:
        with self.lock:
            if client in self.clients:
                self.clients.remove(client)
        client.close()

    def close(self) -> None:
        self.stopping.set()
        with self.lock:
            clients, self.clients = self.clients, []
        failure: OSError | EngineError | None = None
        for client in clients:
            try:
                client.close()
            except (OSError, EngineError) as error:
                failure = error
        if failure is not None:
            raise failure


def _native_engine(engine: Path, timeout: float) -> EvaluationEngine:
    return EngineClient(engine, timeout=timeout)


def _native_session(model: EvaluationPolicy) -> OnlineSession:
    if not isinstance(model, MLXPolicy):
        raise TypeError('autonomous evaluation requires an MLXPolicy')
    return PolicySession(model)


def _native_batch(sessions: Sequence[OnlineSession], observations: Sequence[Observation],
                  spaces: Sequence[ActionSpace], sample: bool) -> Sequence[tuple[str, ...]]:
    owned = []
    for session in sessions:
        if not isinstance(session, PolicySession):
            raise TypeError('native batch evaluation requires PolicySession instances')
        owned.append(session)
    actions, _ = PolicySession.act_batch(owned, observations, spaces, sample=sample)
    return actions


def _custom_session_batch(sessions: Sequence[OnlineSession], observations: Sequence[Observation],
                          spaces: Sequence[ActionSpace], sample: bool) -> Sequence[tuple[str, ...]]:
    """Preserve the explicit single-session test seam, outside native execution."""
    if sample:
        raise ValueError('custom sampled evaluation requires a batch_decision callable')
    return [session.act(observation, space) for session, observation, space in
            zip(sessions, observations, spaces, strict=True)]


@dataclass(frozen=True)
class _Boundary:
    state: dict[str, Any]
    automatic: AdvanceResult | None = None


def _request(client: EvaluationEngine, command: dict[str, Any]) -> _Boundary:
    return _Boundary(client.request(command))


def _advance(client: EvaluationEngine, state: dict[str, Any], max_steps: int) -> _Boundary:
    result = advance(client, state, max_steps=max_steps)
    return _Boundary(result.state, result)


def evaluate_games(
    model: EvaluationPolicy,
    config: EvaluationConfig,
    *,
    engine: Path,
    output_dir: Path,
    checkpoint_identity: str,
    training_seed_hashes: frozenset[str],
    training_player_groups: frozenset[str],
    on_progress: Callable[[EvaluationReport], None] | None = None,
    engine_identity: str | None = None,
    engine_factory: Callable[[Path, float], EvaluationEngine] = _native_engine,
    session_factory: Callable[[EvaluationPolicy], OnlineSession] = _native_session,
    batch_decision: BatchDecision | None = None,
) -> EvaluationReport:
    """Resume a frozen checkpoint's seed suite; Ctrl+C retains completed games.

    Callers provide the hashes from the admitted training manifest, not guessed
    seeds. All in-flight engines are closed before interruption propagates. The
    caller's training/evaluation mode is restored even on failure.
    """
    effective_config = resolve_evaluation_config(config, model)
    with evaluation_context(model, precision=effective_config.precision):
        return _evaluate_games(
            model, config, engine=engine, output_dir=output_dir,
            checkpoint_identity=checkpoint_identity, training_seed_hashes=training_seed_hashes,
            training_player_groups=training_player_groups, on_progress=on_progress,
            engine_identity=engine_identity, engine_factory=engine_factory,
            session_factory=session_factory, batch_decision=batch_decision)


def _evaluate_games(
    model: EvaluationPolicy,
    config: EvaluationConfig,
    *,
    engine: Path,
    output_dir: Path,
    checkpoint_identity: str,
    training_seed_hashes: frozenset[str],
    training_player_groups: frozenset[str],
    on_progress: Callable[[EvaluationReport], None] | None,
    engine_identity: str | None,
    engine_factory: Callable[[Path, float], EvaluationEngine],
    session_factory: Callable[[EvaluationPolicy], OnlineSession],
    batch_decision: BatchDecision | None,
) -> EvaluationReport:
    if not checkpoint_identity:
        raise ValueError('evaluation requires a frozen checkpoint identity')
    effective_config = resolve_evaluation_config(config, model)
    precision = effective_config.precision
    execution: dict[str, object] = {
        'precision': precision,
        'compile_targets': [],
        'batch_size': config.batch_size,
        'batch_wait_ms': config.batch_wait_ms,
        'decision_mode': config.decision_mode,
        'sampling_seed_policy': 'sha256-config-seed-game-key-v1',
    }
    if isinstance(model, MLXPolicy):
        execution['scene_attention'] = 'mlx-sdpa'
        execution['runtime'] = 'mlx'
    if config.decision_mode == 'greedy':
        execution['greedy_tie_break'] = GREEDY_TIE_BREAK_VERSION
    decide = batch_decision or (_native_batch if session_factory is _native_session
                               else _custom_session_batch)
    jobs = evaluation_games(config)
    candidates = {hashlib.sha256(seed.encode()).hexdigest() for job in jobs
                  for seed in (job.seed, job.seed.lower())}
    if candidates & training_seed_hashes or _PLAYER_GROUP in training_player_groups:
        raise ValueError('evaluation seed/player overlaps training sources')
    engine_identity = engine_identity or evaluation_engine_identity(engine)
    binding = {'version': _EVALUATION_VERSION, 'checkpoint': checkpoint_identity,
               'config': asdict(config), 'engine': engine_identity, 'player_group': _PLAYER_GROUP,
               'training_seeds': sorted(training_seed_hashes),
               'training_players': sorted(training_player_groups),
               'effective_precision': precision}
    # Preserve actual execution settings in the journal without making a
    # different concurrency setting invalidate an interrupted benchmark.
    identity_binding = {key: value for key, value in binding.items()
                        if key != 'effective_precision'}
    identity = _digest({**identity_binding,
                        'config': evaluation_config_identity(effective_config)})
    with _exclusive(output_dir):
        path = output_dir / 'evaluation.json'
        results = _load_results(path, identity, jobs)

        def report() -> EvaluationReport:
            return EvaluationReport(identity, tuple(results), len(jobs), config.characters)

        def publish() -> None:
            current = report()
            _atomic_json(path, {'identity': identity, 'binding': binding, 'execution': execution,
                                'results': [asdict(row) for row in results],
                                'complete': current.complete, 'metrics': current.metrics()})
            if on_progress is not None:
                on_progress(current)

        publish()
        finished = {result.key for result in results}
        pending = deque(job for job in jobs if job.key not in finished)
        if not pending:
            return report()
        registry = _Engines()
        executor = ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix='evaluation')
        futures: dict[Future[_Boundary], _RunningGame] = {}

        def launch(game: _RunningGame) -> _Boundary:
            client = engine_factory(engine, config.engine_timeout)
            registry.add(client)
            game.engine = client
            return _request(client, {'cmd': 'start_run', 'character': game.job.character,
                                     'ascension': config.ascension, 'seed': game.job.seed,
                                     'lang': 'eng'})

        def session(job: EvaluationGame) -> OnlineSession:
            if session_factory is _native_session:
                if not isinstance(model, MLXPolicy):
                    raise TypeError('autonomous evaluation requires an MLXPolicy')
                return PolicySession(model, seed=evaluation_session_seed(config, job))
            return session_factory(model)

        def finish(game: _RunningGame, outcome: Outcome, error: str | None = None) -> None:
            if game.engine is not None:
                registry.remove(game.engine)
                game.engine = None
            results.append(game.result(outcome, error))
            publish()

        try:
            while pending or futures:
                while pending and len(futures) < config.workers:
                    job = pending.popleft()
                    game = _RunningGame(job, session(job))
                    futures[executor.submit(launch, game)] = game
                done, waiting = wait(futures, timeout=0.1, return_when=FIRST_COMPLETED)
                if (done and waiting and config.batch_wait_ms > 0
                        and len(done) < config.batch_size):
                    # Give other in-flight engines one bounded opportunity to
                    # join this wave; never wait for a full inference batch.
                    additional, _ = wait(waiting, timeout=config.batch_wait_ms / 1000,
                                         return_when=ALL_COMPLETED)
                    done |= additional
                ready: list[tuple[_RunningGame, Observation, ActionSpace]] = []
                for future in sorted(done, key=lambda item: futures[item].job.key):
                    game = futures.pop(future)
                    try:
                        boundary = future.result()
                    except EngineError as error:
                        outcome: Outcome = ('timeout' if 'timed out' in str(error).lower()
                                            else 'engine_error')
                        detail = (game.timeout_error('engine_request_timeout', config, str(error))
                                  if outcome == 'timeout' else str(error))
                        finish(game, outcome, detail)
                        continue
                    except (OSError, ProtocolError, ValueError) as error:
                        finish(game, 'engine_error', str(error))
                        continue
                    if boundary.automatic is not None:
                        # The collector omits automatic origins from policy
                        # history. Keep every native transition for progress
                        # statistics while exposing only external decisions
                        # to the online policy session.
                        for step in boundary.automatic.steps:
                            game.observe(step.before)
                            game.record_command(step.command, source='automatic')
                            game.observe(step.after)
                        game.native_actions += len(boundary.automatic.steps)
                        if (boundary.automatic.stop == 'no_progress'
                                or not boundary.automatic.steps
                                and boundary.automatic.stop != 'pending'):
                            finish(game, 'engine_error', 'automatic advance made no progress')
                            continue
                    raw = boundary.state
                    game.observe(raw)
                    if raw.get('decision') == 'game_over':
                        if type(raw.get('victory')) is not bool:
                            finish(game, 'engine_error', 'terminal observation lacks victory')
                        else:
                            finish(game, 'victory' if raw['victory'] else 'death')
                        continue
                    if game.native_actions >= config.max_actions:
                        finish(game, 'timeout', game.timeout_error('action_budget', config))
                        continue
                    if time.monotonic() - game.started >= config.max_seconds:
                        finish(game, 'timeout', game.timeout_error('time_budget', config))
                        continue
                    client = game.engine
                    assert client is not None
                    try:
                        automatic = automatic_command(raw)
                    except (ProtocolError, ValueError) as error:
                        finish(game, 'engine_error', str(error))
                        continue
                    if automatic is not None:
                        if (boundary.automatic is not None
                                and boundary.automatic.stop == 'pending'):
                            # A pending native operation can legitimately
                            # prevent advance from executing its sole public
                            # confirmation. Submit that confirmation through
                            # the ordinary action channel; it remains absent
                            # from retained policy history, like collection.
                            game.native_actions += 1
                            game.record_command(automatic, source='automatic')
                            futures[executor.submit(_request, client, automatic)] = game
                            continue
                        budget = min(MAX_AUTOMATIC_STEPS,
                                     config.max_actions - game.native_actions)
                        futures[executor.submit(_advance, client, raw, budget)] = game
                        continue
                    # The real observation and this game's generated actions are
                    # the only history. There is no demonstration/teacher path.
                    observation = ObservationAdapter(game_build='24724944',
                                                     ascension=config.ascension).encode(raw)
                    space = ActionSpace.from_response(raw)
                    ready.append((game, observation, space))
                for offset in range(0, len(ready), config.batch_size):
                    batch = ready[offset:offset + config.batch_size]
                    actions = decide([game.session for game, _, _ in batch],
                                     [observation for _, observation, _ in batch],
                                     [space for _, _, space in batch],
                                     config.decision_mode == 'sample')
                    if len(actions) != len(batch):
                        raise ProtocolError('batch policy result count mismatch')
                    for (game, _, space), tokens in zip(batch, actions, strict=True):
                        client = game.engine
                        assert client is not None
                        command = space.command(tokens, revision=space.revision)
                        game.actions += 1
                        game.native_actions += 1
                        game.record_command(command, source='policy')
                        futures[executor.submit(_request, client, command)] = game
        finally:
            # Closing pipes wakes transport receivers; a client still in its
            # constructor registers into a stopped registry and closes itself.
            try:
                registry.close()
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
        return report()

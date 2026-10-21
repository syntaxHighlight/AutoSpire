"""Resumable autonomous games with concurrent engines and one policy owner.

Only engine I/O runs in workers. Each game owns an online policy session; all
sessions share the caller's model and are advanced by the coordinating thread.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Literal, Protocol

import torch

from game.actions import ActionSpace
from game.automatic import MAX_AUTOMATIC_STEPS, AdvanceResult, advance, automatic_command
from game.engine import EngineClient, EngineError
from game.observation import Observation, ObservationAdapter
from game.runtime import RUNTIME_MANIFEST_VERSION, runtime_files
from game.wire import ProtocolError
from policy.scene_trace import PolicySession, SceneTracePolicy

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
    # Native action budget includes automatic confirmations. GameResult.actions
    # counts policy decisions only, matching retained training history.
    max_actions: int = 10000
    max_seconds: float = 1800
    engine_timeout: float = 30

    def __post_init__(self) -> None:
        if (not self.characters or len(set(self.characters)) != len(self.characters)
                or any(c not in CHARACTERS for c in self.characters)):
            raise ValueError('evaluation characters must be distinct supported characters')
        for name in ('games_per_character', 'workers', 'max_actions'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'evaluation {name} must be a positive integer')
        if type(self.seed) is not int:
            raise ValueError('evaluation seed must be an integer')
        if type(self.ascension) is not int or not 0 <= self.ascension <= 10:
            raise ValueError('evaluation ascension must be between 0 and 10')
        for name in ('max_seconds', 'engine_timeout'):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not 0 < value < float('inf')):
                raise ValueError(f'evaluation {name} must be finite and positive')


class OnlineSession(Protocol):
    def act(self, observation: Observation, space: ActionSpace) -> tuple[str, ...]: ...


class EvaluationPolicy(Protocol):
    training: bool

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
                # Complete native act count is meaningful across act-local floors.
                acts = [r.act_reached for r in rows if r.act_reached is not None]
                if acts:
                    metrics[prefix + 'mean_act_reached'] = sum(acts) / len(acts)
                floors = [r.act_floor_reached for r in rows if r.act_floor_reached is not None]
                if floors:
                    metrics[prefix + 'mean_act_floor_reached'] = sum(floors) / len(floors)
                bosses = [r.bosses_defeated for r in rows if r.bosses_defeated is not None]
                if bosses:
                    metrics[prefix + 'mean_bosses_defeated'] = sum(bosses) / len(bosses)
        if len(rates) == len(self.characters):
            metrics['macro_win_rate'] = sum(rates) / len(rates)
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
    return _digest({'version': _EVALUATION_VERSION, 'config': semantic})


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
                    result.act_reached, result.act_floor_reached, result.bosses_defeated))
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
    # Count only public transitions past a live boss fight, never a predicted outcome.
    defeated_bosses: set[tuple[int, int]] = field(default_factory=set)
    boss_room: tuple[int, int] | None = None
    engine: EvaluationEngine | None = None

    def observe(self, raw: dict[str, Any]) -> None:
        context = raw.get('context')
        if not isinstance(context, dict):
            return
        act, floor = context.get('act'), context.get('floor')
        if type(act) is not int or type(floor) is not int:
            return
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
                          len(self.defeated_bosses), error)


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
    if not isinstance(model, SceneTracePolicy):
        raise TypeError('autonomous evaluation requires a SceneTracePolicy')
    return PolicySession(model)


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
) -> EvaluationReport:
    """Resume a frozen checkpoint's seed suite; Ctrl+C retains completed games.

    Callers provide the hashes from the admitted training manifest, not guessed
    seeds. All in-flight engines are closed before interruption propagates. The
    caller's training/evaluation mode is restored even on failure.
    """
    if not checkpoint_identity:
        raise ValueError('evaluation requires a frozen checkpoint identity')
    jobs = evaluation_games(config)
    candidates = {hashlib.sha256(seed.encode()).hexdigest() for job in jobs
                  for seed in (job.seed, job.seed.lower())}
    if candidates & training_seed_hashes or _PLAYER_GROUP in training_player_groups:
        raise ValueError('evaluation seed/player overlaps training sources')
    engine_identity = engine_identity or evaluation_engine_identity(engine)
    binding = {'version': _EVALUATION_VERSION, 'checkpoint': checkpoint_identity,
               'config': asdict(config), 'engine': engine_identity, 'player_group': _PLAYER_GROUP,
               'training_seeds': sorted(training_seed_hashes),
               'training_players': sorted(training_player_groups)}
    # Preserve actual execution settings in the journal without making a
    # different concurrency setting invalidate an interrupted benchmark.
    identity = _digest({**binding, 'config': evaluation_config_identity(config)})
    with _exclusive(output_dir):
        path = output_dir / 'evaluation.json'
        results = _load_results(path, identity, jobs)

        def report() -> EvaluationReport:
            return EvaluationReport(identity, tuple(results), len(jobs), config.characters)

        def publish() -> None:
            current = report()
            _atomic_json(path, {'identity': identity, 'binding': binding,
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
        was_training = model.training
        model.eval()

        def launch(game: _RunningGame) -> _Boundary:
            client = engine_factory(engine, config.engine_timeout)
            registry.add(client)
            game.engine = client
            return _request(client, {'cmd': 'start_run', 'character': game.job.character,
                                     'ascension': config.ascension, 'seed': game.job.seed,
                                     'lang': 'eng'})

        def finish(game: _RunningGame, outcome: Outcome, error: str | None = None) -> None:
            if game.engine is not None:
                registry.remove(game.engine)
                game.engine = None
            results.append(game.result(outcome, error))
            publish()

        try:
            with torch.inference_mode():
                while pending or futures:
                    while pending and len(futures) < config.workers:
                        game = _RunningGame(pending.popleft(), session_factory(model))
                        futures[executor.submit(launch, game)] = game
                    done, _ = wait(futures, timeout=0.1, return_when=FIRST_COMPLETED)
                    for future in done:
                        game = futures.pop(future)
                        try:
                            boundary = future.result()
                        except EngineError as error:
                            outcome: Outcome = ('timeout' if 'timed out' in str(error).lower()
                                                else 'engine_error')
                            finish(game, outcome, str(error))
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
                        if (game.native_actions >= config.max_actions
                                or time.monotonic() - game.started >= config.max_seconds):
                            finish(game, 'timeout', 'evaluation game budget exhausted')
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
                        tokens = game.session.act(observation, space)
                        command = space.command(tokens, revision=space.revision)
                        game.actions += 1
                        game.native_actions += 1
                        futures[executor.submit(_request, client, command)] = game
        finally:
            # Closing pipes wakes transport receivers; a client still in its
            # constructor registers into a stopped registry and closes itself.
            try:
                registry.close()
            finally:
                try:
                    executor.shutdown(wait=True, cancel_futures=True)
                finally:
                    model.train(was_training)
        return report()

"""Native engine launches, starts and reusable process leases."""

from __future__ import annotations

import asyncio
import os
import shutil
from base64 import b64encode
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self, cast

from autospire import public_decision_pb as wire
from autospire.config import integer, real, string
from autospire.engine import GAME_BUILD, STANDARD_ACT_POOL, RunTarget
from autospire.engine.transport import (
    CommandTrace,
    EngineError,
    EngineReply,
    EngineTransport,
    ReplyBody,
)
from autospire.json_types import JSONObject, JSONValue, wire_integer
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION, require_rng_mode

if TYPE_CHECKING:
    from autospire.engine.native_pool import NativePool
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.representation.recipe_steps import RecipeChoiceToken

_HEADLESS_ASSEMBLY = Path("src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
DEFAULT_MAX_REUSES = 128


@dataclass(frozen=True, slots=True)
class EngineOptions:
    fork: Path
    dotnet: Path = Path("dotnet")
    repository: Path = Path(".")
    character: str = "Ironclad"
    ascension: int | None = None
    act_pool: str = STANDARD_ACT_POOL
    locale: str = "en"
    timeout: float = 120
    rng_mode: str = EXACT_RNG_MODE
    command_timing: bool = False

    def __post_init__(self) -> None:
        require_rng_mode(self.rng_mode)
        if not self.character.strip() or not self.locale.strip() or self.act_pool != STANDARD_ACT_POOL:
            raise ValueError("engine character, locale and act pool must be valid")
        if self.ascension is not None and (type(self.ascension) is not int or not 0 <= self.ascension <= 10):
            raise ValueError("engine ascension must be an integer from 0 through 10")
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("engine timeout must be positive and finite")

    @classmethod
    def from_config(cls, engine: JSONObject, *, command_timing: bool = False) -> Self:
        return cls(
            fork=Path(string(engine, "fork")), dotnet=Path(string(engine, "dotnet", "dotnet")),
            character=string(engine, "character"), act_pool=string(engine, "actPool", STANDARD_ACT_POOL),
            locale=string(engine, "locale"),
            ascension=integer(engine, "ascension", minimum=0) if engine.get("ascension") is not None else None,
            timeout=real(engine, "timeoutSeconds"),
            rng_mode=string(engine, "rngMode"),
            command_timing=command_timing,
        )

    def start_command(
        self, seed: str, *, reuse: bool = False, preflight: bool = False, target: RunTarget | None = None,
    ) -> JSONObject:
        if not seed.strip():
            raise ValueError("engine start requires a nonempty seed")
        if reuse and preflight:
            raise ValueError("preflight does not start a reused run")
        character = self.character if target is None else target.character.upper().removeprefix("CHARACTER.")
        ascension = self.ascension if target is None else target.ascension
        frame: JSONObject = {
            "cmd": "autospire_grpo_start" if preflight else "start_run",
            "seed": seed, "character": character,
            "act_pool": self.act_pool, "lang": self.locale, "rng_mode": self.rng_mode,
        }
        if ascension is not None:
            frame["ascension"] = ascension
        if reuse:
            frame["reuse_process"] = True
        return frame


@dataclass(frozen=True, slots=True)
class EngineRuntime:
    """Resolved native runtime paths and environment shared by a worker pool."""

    options: EngineOptions
    fork: Path
    host: Path
    assembly: Path
    game: Path
    environment: dict[str, str]

    @classmethod
    def resolve(cls, options: EngineOptions) -> Self:
        repository = options.repository.resolve(strict=True)
        fork = (repository / options.fork).resolve(strict=True)
        if options.dotnet == Path("dotnet"):
            local_dotnet = repository / ".local/runtime/dotnet/dotnet"
            if local_dotnet.is_file() and os.access(local_dotnet, os.X_OK):
                host = local_dotnet.resolve(strict=True)
            else:
                found = shutil.which("dotnet")
                if found is None:
                    raise EngineError("could not find executable 'dotnet' on PATH")
                host = Path(found).resolve(strict=True)
        else:
            candidate = options.dotnet if options.dotnet.is_absolute() else repository / options.dotnet
            try:
                host = candidate.resolve(strict=True)
            except OSError as error:
                raise EngineError(f"dotnet runtime not found: {candidate}") from error
        if not host.is_file() or not os.access(host, os.X_OK):
            raise EngineError(f"dotnet runtime is not executable: {host}")

        try:
            assembly = (fork / _HEADLESS_ASSEMBLY).resolve(strict=True)
        except OSError as error:
            raise EngineError(f"missing headless engine assembly: {fork / _HEADLESS_ASSEMBLY}") from error

        environment = dict(os.environ)
        lib = fork / "lib"
        game_candidate = lib / "sts2.dll"
        if not game_candidate.is_file():
            installed = environment.get("STS2_GAME_DIR", "").strip()
            if installed and (Path(installed) / "sts2.dll").is_file():
                game_candidate = Path(installed) / "sts2.dll"
            else:
                raise EngineError(f"could not locate the native game assembly: {lib / 'sts2.dll'}")
        game = game_candidate.resolve(strict=True)
        environment["STS2_LIB"] = str(lib)
        if options.command_timing:
            environment["AUTOSPIRE_COMMAND_TIMING"] = "1"
        return cls(options, fork, host, assembly, game, environment)


@dataclass(frozen=True, slots=True)
class EffectiveStart:
    seed: str
    character: str
    ascension: int
    act_pool: str
    rng_mode: str = field(kw_only=True)
    rng_implementation: str = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class StartedRecipeRun(EngineReply):
    effective: EffectiveStart
    reused: bool


@dataclass(frozen=True, slots=True)
class RecipeChoicePrefix:
    selection: tuple[int, ...]
    legal: tuple[RecipeChoiceToken, ...]


class StartFailure(EngineError):
    """Failure at an original slot's start boundary."""

    def __init__(self, reply: EngineReply, *, warm: bool, detail: str | None = None) -> None:
        frame = reply.body if isinstance(reply.body, dict) else {"type": reply.trace.response_type}
        message = frame.get("message")
        super().__init__(detail or (message if isinstance(message, str) and message else "expected initial native decision"))
        self.frame = frame
        self.trace = reply.trace
        self.may_retry_cold = (
            warm and frame.get("type") == "error"
            and frame.get("error_kind") == "fault"
            and frame.get("error_code") == "reuse_unavailable"
            and frame.get("start_attempted") is False
        )
        self.outcome_unknown = not self.may_retry_cold and not _is_rejection(frame)


def _is_rejection(frame: JSONObject) -> bool:
    return frame.get("type") == "error" and frame.get("error_kind") == "rejection"


def _prefix_coordinates(value: JSONValue) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise EngineError("native prefix did not publish a coordinate list")
    result = []
    for coordinate in value:
        number = wire_integer(coordinate)
        if number is None or number < 0:
            raise EngineError("native prefix published an invalid coordinate")
        result.append(number)
    return tuple(result)


def _invalidated_session(body: ReplyBody) -> bool:
    if isinstance(body, RecipeWireReply):
        return body.failure is not None
    return body.get("type") == "error" and not _is_rejection(body)


def _effective_start(
    options: EngineOptions, requested_seed: str, native: JSONValue, *, target: RunTarget | None = None,
) -> EffectiveStart:
    if not isinstance(native, dict):
        raise EngineError("native engine did not publish its effective start")
    if native.get("rng_mode") != options.rng_mode or native.get("rng_implementation") != NATIVE_RNG_IMPLEMENTATION:
        raise EngineError("native engine published a different RNG mode or implementation")
    character = (options.character if target is None else target.character).upper()
    if not character.startswith("CHARACTER."):
        character = "CHARACTER." + character
    seed, ascension = native.get("seed"), native.get("ascension")
    if (
        not isinstance(seed, str) or not seed or native.get("character") != character
        or native.get("act_pool") != options.act_pool
        or isinstance(ascension, bool)
        or not isinstance(ascension, (int, float)) or not 0 <= ascension <= 10
        or int(ascension) != ascension
    ):
        raise EngineError("native engine did not publish its effective start")
    requested_ascension = options.ascension if target is None else target.ascension
    if seed != requested_seed or ascension != (requested_ascension or 0):
        raise EngineError("native engine started with a different seed or ascension")
    return EffectiveStart(
        seed, character, int(ascension), options.act_pool,
        rng_mode=options.rng_mode, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
    )


class EngineSession:
    def __init__(
        self, options: EngineOptions, runtime: EngineRuntime, transport: EngineTransport
    ) -> None:
        self.options = options
        self.runtime = runtime
        self.transport = transport
        self._confirmed_run = False
        self._started_once = False
        self._reuse_count = 0
        self._recipe_binding: tuple[str, bool] | None = None
        self._critic_move_count = 0
        self._critic_move_vocabulary_id: str | None = None
        self._lock = asyncio.Lock()

    @classmethod
    async def launch(
        cls, options: EngineOptions, *, runtime: EngineRuntime | None = None,
    ) -> EngineSession:
        repository = options.repository.resolve(strict=True)
        fork = (repository / options.fork).resolve(strict=True)
        from autospire.engine.rust_session import RustEngineSession, is_rust_sim_fork
        if is_rust_sim_fork(fork):
            return cast(EngineSession, await RustEngineSession.launch(options))
        if runtime is None:
            runtime = await asyncio.to_thread(EngineRuntime.resolve, options)
        if runtime.options != options:
            raise ValueError("engine options differ from the resolved runtime")
        arguments = [str(runtime.assembly), "--protobuf", "--public-decisions"]
        transport = await EngineTransport.launch(
            runtime.host, arguments, cwd=runtime.fork,
            env=runtime.environment, timeout=options.timeout,
        )
        ready = transport.ready
        if (ready.get("automatic_advance_version") != 2 or ready.get("run_reuse_version") != 2
                or ready.get("run_progress_scope") != "per_run_v1"):
            await transport.retire()
            raise EngineError("engine did not attest automatic advance and per-run isolation for reuse")
        if ready.get("public_decisions") is not True:
            await transport.retire()
            raise EngineError("engine did not attest the typed decision publication")
        return cls(options, runtime, transport)

    @property
    def ready(self) -> JSONObject:
        return self.transport.ready

    @property
    def is_running(self) -> bool:
        return self.transport.is_running

    @property
    def can_reuse(self) -> bool:
        return self._confirmed_run and self.is_running

    @property
    def is_primed(self) -> bool:
        return not self._started_once and self.is_running

    @property
    def reuse_count(self) -> int:
        return self._reuse_count

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def _send(self, command: Mapping[str, JSONValue]) -> EngineReply:
        result = await self.transport.send_reply(command)
        if _invalidated_session(result.body):
            self._confirmed_run = False
            await self.retire()
        return result

    async def send_reply(self, command: Mapping[str, JSONValue]) -> EngineReply:
        async with self._lock:
            return await self._send(command)

    async def load_catalog(self) -> list[JSONValue]:
        async with self._lock:
            try:
                reply = await self._send({"cmd": "autospire_static_catalog"})
                frame = reply.frame
                if frame.get("type") == "error":
                    raise EngineError(str(frame.get("message", "native static catalog failed")))
                profiles = frame.get("profiles")
                if (
                    frame.get("type") != "static_catalog"
                    or frame.get("schema") != "autospire-native-static-catalog-v1"
                    or frame.get("game_build") != GAME_BUILD
                    or not isinstance(profiles, list)
                ):
                    raise EngineError("expected a current native static catalog")
                return profiles
            except EngineError:
                await self.retire()
                raise

    async def probe_start(self, seed: str, *, target: RunTarget | None = None) -> EffectiveStart:
        async with self._lock:
            try:
                reply = await self._send(self.options.start_command(seed, preflight=True, target=target))
                if reply.frame.get("type") != "grpo_start":
                    raise EngineError(str(reply.frame.get("message", "native GRPO start preflight failed")))
                return _effective_start(self.options, seed, reply.frame.get("run_start"), target=target)
            except EngineError:
                await self.retire()
                raise

    async def install_recipe_vocabulary(self, vocabulary: wire.RecipeVocabulary | InstalledVocabulary, *, critic_inputs: bool = False) -> None:
        if not isinstance(vocabulary, wire.RecipeVocabulary):
            raise EngineError("Expected a wire recipe vocabulary")
        binding = (vocabulary.vocabulary_id, critic_inputs)
        async with self._lock:
            if self._recipe_binding == binding:
                return
            command: JSONObject = {
                "cmd": "autospire_install_recipe_vocabulary",
                "vocabulary": b64encode(vocabulary.to_binary()).decode("ascii"),
            }
            if critic_inputs:
                command["critic_inputs"] = True
            reply = (await self._send(command)).frame
            if (reply.get("type") != "recipe_vocabulary_installed"
                    or reply.get("vocabulary_id") != vocabulary.vocabulary_id):
                raise EngineError("engine did not install the model recipe vocabulary")
            if critic_inputs:
                move_count = wire_integer(reply.get("critic_move_count"))
                move_id = reply.get("critic_move_vocabulary_id")
                if move_count is None or not 0 <= move_count <= 2**32:
                    raise EngineError("engine did not identify the critic move vocabulary size")
                if not isinstance(move_id, str) or not move_id:
                    raise EngineError("engine did not identify the critic move vocabulary")
                self._critic_move_count = move_count
                self._critic_move_vocabulary_id = move_id
            self._recipe_binding = binding

    @property
    def critic_move_count(self) -> int:
        return self._critic_move_count

    @property
    def critic_move_vocabulary_id(self) -> str | None:
        return self._critic_move_vocabulary_id

    async def publish_recipe_prefix(
        self, decision: DecisionRecipes, route: int, picks: tuple[int, ...], target: int | None = None,
    ) -> tuple[RecipeChoicePrefix, CommandTrace]:
        """Read the legal successors after an optional add to the unsettled choice."""
        command: JSONObject = {
            "cmd": "autospire_recipe_prefix", "revision": decision.revision,
            "recipe_route": route, "selection": list(picks),
        }
        if target is not None:
            command["target"] = target
        reply = await self.send_reply(command)
        frame = reply.body
        if not isinstance(frame, dict):
            raise EngineError("expected native recipe prefix publication")
        if frame.get("type") == "error":
            raise EngineError(str(frame.get("message", "native recipe prefix was rejected")))
        if (frame.get("type") != "recipe_prefix" or frame.get("revision") != decision.revision
                or wire_integer(frame.get("recipe_route")) != route):
            raise EngineError("native recipe prefix names a different decision or route")
        published = _prefix_coordinates(frame.get("selection"))
        expected = picks if target is None else (*picks, target)
        if published != expected:
            raise EngineError("native recipe prefix names a different selection")
        routes = decision.routes
        if routes is None or not 0 <= route <= len(routes.actions):
            raise EngineError("native recipe prefix has no decision route")
        choice = routes.actions[route].choice if route < len(routes.actions) else routes.choice
        if choice is None:
            raise EngineError("native recipe prefix names a route without a choice")
        if (any(pick >= len(choice.rows) for pick in published)
                or _prefix_coordinates(frame.get("selected_rows")) != tuple(choice.rows[pick] for pick in published)):
            raise EngineError("native recipe prefix selected rows disagree with the decision layout")
        additions = _prefix_coordinates(frame.get("legal_add_ordinals"))
        if (additions and additions[-1] >= len(choice.rows)) or any(a >= b for a, b in pairwise(additions)):
            raise EngineError("native recipe prefix published invalid add ordinals")
        can_confirm, can_cancel = frame.get("can_confirm"), frame.get("can_cancel")
        if not isinstance(can_confirm, bool) or not isinstance(can_cancel, bool):
            raise EngineError("native recipe prefix published invalid completion flags")
        legal: list[RecipeChoiceToken] = []
        if can_cancel:
            legal.append("cancel")
        if can_confirm:
            legal.append("submit")
        legal.extend(additions)
        if not legal:
            raise EngineError("native recipe prefix published no legal successor")
        return RecipeChoicePrefix(published, tuple(legal)), reply.trace

    async def send_recipe_action(
        self, revision: str, route: int, selection: Sequence[int] | None = None,
        *, max_steps: int | None = None,
    ) -> EngineReply:
        command: JSONObject = {"cmd": "action", "revision": revision, "recipe_route": route}
        if selection is not None:
            command["selection"] = list(selection)
        if max_steps is not None:
            command["advance"] = {"revision": revision, "max_steps": max_steps}
        return await self.send_reply(command)

    async def start_recipe_run(
        self, seed: str, *, reuse: bool = False, target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        async with self._lock:
            reply = await self._start_reply(seed, reuse, target=target)
            try:
                body = reply.body
                if not isinstance(body, RecipeWireReply) or body.response_type != "decision":
                    raise StartFailure(reply, warm=reuse)
                successor = body.successors[0]
                if (successor.run_start is None or successor.victory is not None
                        or successor.execution_progress is not None or successor.entity_continuity is not None):
                    raise StartFailure(reply, warm=reuse)
                native = successor.run_start
                effective = _effective_start(self.options, seed, {
                    "seed": native.seed, "character": native.character,
                    "ascension": native.ascension if native.has_field("ascension") else None,
                    "act_pool": native.act_pool, "rng_mode": native.rng_mode,
                    "rng_implementation": native.rng_implementation,
                }, target=target)
            except EngineError:
                await self.retire()
                raise
            self._confirmed_run = True
            if reuse:
                self._reuse_count += 1
            return StartedRecipeRun(reply.body, reply.payload, reply.trace, effective, reuse)

    async def _start_reply(
        self, seed: str, reuse: bool, *, target: RunTarget | None = None,
    ) -> EngineReply:
        if reuse and not self.can_reuse:
            raise EngineError("reuse requires a confirmed previous run boundary")
        if not reuse and self._started_once:
            raise EngineError("an engine that has run a slot needs an explicit reuse start")
        command = self.options.start_command(seed, reuse=reuse, target=target)
        self._confirmed_run = False
        self._started_once = True
        try:
            return await self._send(command)
        except EngineError:
            await self.retire()
            raise

    async def close(self) -> JSONObject:
        return await self.transport.close()

    async def retire(self) -> JSONObject:
        self._confirmed_run = False
        return await self.transport.retire()


class EnginePool:
    """Bound the lifetime of engines, including startup and retirement."""

    def __init__(
        self, options: EngineOptions, capacity: int, *, runtime: EngineRuntime | None = None,
        max_reuses: int | None = DEFAULT_MAX_REUSES,
    ) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("engine pool capacity must be a positive integer")
        if max_reuses is not None and (type(max_reuses) is not int or max_reuses < 0):
            raise ValueError("engine pool max_reuses must be a nonnegative integer or None")
        self.options = options
        self._runtime = runtime
        self._max_reuses = max_reuses
        self._configure = asyncio.Lock()
        self._capacity = capacity
        self._native: NativePool | None = None
        self._slots = asyncio.BoundedSemaphore(capacity)
        self._idle: list[EngineSession] = []
        self._leased: set[EngineLease] = set()
        self._closed = False
        self._occupied = 0
        self._drained = asyncio.Event()
        self._drained.set()
        self._close_task: asyncio.Task[None] | None = None

    async def acquire(self) -> EngineLease:
        if self._closed:
            raise EngineError("engine pool is closed")
        await self._slots.acquire()
        self._occupied += 1
        self._drained.clear()
        session: EngineSession | None = None
        try:
            if self._closed:
                raise EngineError("engine pool is closed")
            while self._idle:
                candidate = self._idle.pop()
                if candidate.can_reuse or candidate.is_primed:
                    session = candidate
                    break
                await candidate.retire()
            if session is None:
                session = await self._launch()
            if self._closed:
                raise EngineError("engine pool closed during launch")
            lease = EngineLease(self, session)
            self._leased.add(lease)
            return lease
        except BaseException:  # A lease was never delivered. Return its capacity on every exit.
            try:
                if session is not None:
                    await session.retire()
            finally:
                self._free_slot()
            raise

    def native_stats(self) -> dict[str, int]:
        return self._native.stats() if self._native is not None else {}

    async def _launch(self) -> EngineSession:
        repository = self.options.repository.resolve(strict=True)
        fork = (repository / self.options.fork).resolve(strict=True)
        from autospire.engine.rust_session import RustEngineSession, is_rust_sim_fork
        if is_rust_sim_fork(fork):
            async with self._configure:
                if self._closed:
                    raise EngineError("engine pool closed during launch")
                if self._native is None:
                    self._native = await RustEngineSession.create_pool(self.options, self._capacity)
                return cast(EngineSession, await RustEngineSession.launch(self.options, pool=self._native))
        async with self._configure:
            if self._runtime is None:
                self._runtime = await asyncio.to_thread(EngineRuntime.resolve, self.options)
            runtime = self._runtime
        return await EngineSession.launch(self.options, runtime=runtime)

    def _free_slot(self) -> None:
        self._occupied -= 1
        self._slots.release()
        if self._occupied == 0:
            self._drained.set()

    async def _release(self, lease: EngineLease, *, reuse: bool) -> None:
        if lease not in self._leased:
            return
        self._leased.remove(lease)
        try:
            session = lease._session
            within_reuse_limit = self._max_reuses is None or session.reuse_count < self._max_reuses
            if not self._closed and reuse and (
                (session.can_reuse and within_reuse_limit) or session.is_primed
            ):
                if self._native is not None:
                    from autospire.engine.rust_session import RustEngineSession
                    cast(RustEngineSession, session).release_run()
                self._idle.append(session)
            else:
                await session.close()
        finally:
            self._free_slot()

    async def close(self) -> None:
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        if self._native is not None:
            self._native.stop()
        idle, self._idle = self._idle, []
        async with asyncio.TaskGroup() as tasks:
            for session in idle:
                tasks.create_task(session.close())
            for lease in tuple(self._leased):
                tasks.create_task(lease._retire())
        await self._drained.wait()
        if self._native is not None:
            await self._native.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()


class EngineLease:
    """A single owner of a checked-out worker, scoped to one original slot."""

    def __init__(self, pool: EnginePool, session: EngineSession) -> None:
        self._pool = pool
        self._session = session
        self._release_task: asyncio.Task[None] | None = None
        self._start_attempted = False
        self._replace_lock = asyncio.Lock()
        self.warm_start_failure: StartFailure | None = None

    @property
    def session(self) -> EngineSession:
        if self._release_task is not None:
            raise EngineError("engine lease was released")
        return self._session

    async def start_recipe_run(
        self, seed: str, vocabulary: RecipeVocabulary, *, critic_inputs: bool = False,
        target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        async def start(session: EngineSession) -> StartedRecipeRun:
            await session.install_recipe_vocabulary(vocabulary.message, critic_inputs=critic_inputs)
            return await session.start_recipe_run(seed, reuse=session.can_reuse, target=target)
        return await self._start(start)

    async def _start[T](self, start: Callable[[EngineSession], Awaitable[T]]) -> T:
        session = self.session
        if self._start_attempted:
            raise EngineError("engine lease already attempted its original slot")
        self._start_attempted = True
        try:
            return await start(session)
        except StartFailure as failure:
            if not failure.may_retry_cold:
                raise
            self.warm_start_failure = failure
            async with self._replace_lock:
                _ = self.session
                if self._pool._closed:
                    raise EngineError("engine pool closed before the cold fallback") from failure
                self._session = await self._pool._launch()
            return await start(self.session)

    async def release(self, *, reuse: bool = False) -> None:
        if self._release_task is None:
            self._release_task = asyncio.create_task(self._release(reuse=reuse))
        await asyncio.shield(self._release_task)

    async def _release(self, *, reuse: bool) -> None:
        async with self._replace_lock:
            await self._pool._release(self, reuse=reuse)

    async def _retire(self) -> None:
        async with self._replace_lock:
            if self._release_task is None:
                await self._session.retire()
        await self.release()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.release()

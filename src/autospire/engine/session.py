"""Native Rust engine launches, starts and reusable session leases."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self

from autospire.config import integer, real, string
from autospire.engine import STANDARD_ACT_POOL, RunTarget
from autospire.engine.transport import EngineError, EngineReply
from autospire.json_types import JSONObject
from autospire.recipes import RecipeVocabulary
from autospire.rng import EXACT_RNG_MODE, require_rng_mode

if TYPE_CHECKING:
    from autospire.engine.native_pool import NativePool
    from autospire.engine.rust_session import RustEngineSession
    from autospire.representation.recipe_steps import RecipeChoiceToken

DEFAULT_MAX_REUSES = 128


@dataclass(frozen=True, slots=True)
class EngineOptions:
    fork: Path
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
            fork=Path(string(engine, "fork")),
            character=string(engine, "character"), act_pool=string(engine, "actPool", STANDARD_ACT_POOL),
            locale=string(engine, "locale"),
            ascension=integer(engine, "ascension", minimum=0) if engine.get("ascension") is not None else None,
            timeout=real(engine, "timeoutSeconds"),
            rng_mode=string(engine, "rngMode"),
            command_timing=command_timing,
        )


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
        self.outcome_unknown = not self.may_retry_cold and not (
            frame.get("type") == "error" and frame.get("error_kind") == "rejection"
        )


class EngineSession:
    """Facade launching an in-process Rust simulator session."""

    @classmethod
    async def launch(cls, options: EngineOptions) -> RustEngineSession:
        repository = options.repository.resolve(strict=True)
        fork = (repository / options.fork).resolve(strict=True)
        from autospire.engine.rust_session import RustEngineSession, is_rust_sim_fork

        if not is_rust_sim_fork(fork):
            raise EngineError(f"Engine fork must be a Rust spire-sim checkout: {fork}")
        return await RustEngineSession.launch(options)


class EnginePool:
    """Bound the lifetime of Rust simulator sessions backed by one NativePool."""

    def __init__(
        self, options: EngineOptions, capacity: int, *,
        max_reuses: int | None = DEFAULT_MAX_REUSES,
    ) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("engine pool capacity must be a positive integer")
        if max_reuses is not None and (type(max_reuses) is not int or max_reuses < 0):
            raise ValueError("engine pool max_reuses must be a nonnegative integer or None")
        self.options = options
        self._max_reuses = max_reuses
        self._configure = asyncio.Lock()
        self._capacity = capacity
        self._native: NativePool | None = None
        self._slots = asyncio.BoundedSemaphore(capacity)
        self._idle: list[RustEngineSession] = []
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
        session: RustEngineSession | None = None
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

    async def _launch(self) -> RustEngineSession:
        repository = self.options.repository.resolve(strict=True)
        fork = (repository / self.options.fork).resolve(strict=True)
        from autospire.engine.rust_session import RustEngineSession, is_rust_sim_fork

        if not is_rust_sim_fork(fork):
            raise EngineError(f"Engine fork must be a Rust spire-sim checkout: {fork}")
        async with self._configure:
            if self._closed:
                raise EngineError("engine pool closed during launch")
            if self._native is None:
                self._native = await RustEngineSession.create_pool(self.options, self._capacity)
            return await RustEngineSession.launch(self.options, pool=self._native)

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
                session.release_run()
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

    def __init__(self, pool: EnginePool, session: RustEngineSession) -> None:
        self._pool = pool
        self._session = session
        self._release_task: asyncio.Task[None] | None = None
        self._start_attempted = False
        self._replace_lock = asyncio.Lock()
        self.warm_start_failure: StartFailure | None = None

    @property
    def session(self) -> RustEngineSession:
        if self._release_task is not None:
            raise EngineError("engine lease was released")
        return self._session

    async def start_recipe_run(
        self, seed: str, vocabulary: RecipeVocabulary, *, critic_inputs: bool = False,
        target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        async def start(session: RustEngineSession) -> StartedRecipeRun:
            await session.install_recipe_vocabulary(vocabulary.message, critic_inputs=critic_inputs)
            return await session.start_recipe_run(seed, reuse=session.can_reuse, target=target)
        return await self._start(start)

    async def _start[T](self, start: Callable[[RustEngineSession], Awaitable[T]]) -> T:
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

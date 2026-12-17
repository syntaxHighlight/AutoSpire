"""In-process Rust STS2 v0.114.0 simulator session implementing the AutoSpire EngineSession contract."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
import platform
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from functools import cache
from itertools import count
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Self

from protobuf import Oneof

from autospire import public_decision_pb as wire
from autospire.critic_inputs import CriticInputs
from autospire.engine import RunTarget, native_frame, native_pool
from autospire.engine.native_frame import NativeFrame, NativeTrajectory, View
from autospire.engine.native_pool import NativeLane, NativePool
from autospire.engine.session import (
    EffectiveStart,
    EngineOptions,
    RecipeChoicePrefix,
    StartedRecipeRun,
)
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import CommandTrace, EngineError, EngineReply
from autospire.recipe_wire import (
    RecipeWireReply,
    RecipeWireSuccessor,
)
from autospire.recipes import (
    DecisionRecipes,
    RecipeChoice,
)
from autospire.representation.recipe_steps import RecipeChoiceToken, forced_recipe_action
from autospire.rng import NATIVE_RNG_IMPLEMENTATION

_revisions = count()


async def run_recipe_work[T](
    executor: ThreadPoolExecutor | None, work: Callable[[], T], *, cancel: Callable[[], None] | None = None,
) -> T:
    """Keep the session and ledger leased until their worker has actually stopped."""
    loop = asyncio.get_running_loop()
    if cancel is None:
        pending = loop.run_in_executor(executor, work)
    else:
        # ThreadPoolExecutor can enqueue work and then fail to start a thread.
        # Do not lend the native handle until we have a completion to drain.
        accepted: Future[Callable[[], T]] = Future()
        try:
            pending = loop.run_in_executor(executor, lambda: accepted.result()())
        except BaseException:
            accepted.cancel()
            raise
        accepted.set_result(work)
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        if cancel is not None:
            cancel()
        # A second cancellation must not let cleanup race the running writer.
        while not pending.done():
            with suppress(asyncio.CancelledError):
                await asyncio.wait((pending,))
        if not pending.cancelled():
            pending.exception()
        raise


def is_rust_sim_fork(fork: Path) -> bool:
    return (fork / "tools" / "build_campaign.py").is_file()


def _library_filename() -> str:
    return "libspire_native.dylib" if platform.system() == "Darwin" else "libspire_native.so"


@cache
def _load_rust_library(lib_path: str) -> ctypes.CDLL:
    from autospire.engine import native_batch, native_rollout

    lib = ctypes.CDLL(lib_path)
    native_batch.install(lib)
    lib.sim_create.argtypes = [ctypes.c_int]
    lib.sim_create.restype = ctypes.c_void_p
    lib.sim_destroy.argtypes = [ctypes.c_void_p]
    lib.sim_destroy.restype = None
    native_frame.install(lib)
    native_pool.install(lib)
    native_rollout.install(lib)
    # Initialize mimalloc on the owner thread before starting short-lived workers.
    warmup = lib.sim_create(1)
    if warmup:
        lib.sim_destroy(warmup)
    return lib


class RustEngineSession:
    """In-process Rust simulator session drop-in compatible with EngineSession."""

    native_settlement = True

    def __init__(self, options: EngineOptions, repository: Path, fork: Path, pool: NativePool, *, owns_pool: bool) -> None:
        self._pool = pool
        self._owns_pool = owns_pool
        lib = pool.lib
        self.options = options
        self._repository = repository
        self._fork = fork
        self._lib = lib
        raw_handle = lib.sim_create(1)
        if not raw_handle:
            raise EngineError("libspire_native sim_create returned null")
        self._handle: int | None = int(raw_handle)
        self._trajectory: NativeTrajectory | None = None
        self._behavior: float | None = None
        self._flight: asyncio.Future[NativeFrame] | None = None
        self._confirmed_run = False
        self._started_once = False
        self._reuse_count = 0
        self._vocab: InstalledVocabulary | None = None
        self._collect_critic = False
        self._critic_move_vocabulary_id: str | None = None
        self._critic_move_count = 0
        self._step_seq = 0
        self._frame: NativeFrame | None = None
        self._prefix: NativeFrame | None = None
        self._picks: tuple[int, ...] = ()
        self._current: DecisionRecipes | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def create_pool(cls, options: EngineOptions, capacity: int) -> NativePool:
        repository = options.repository.resolve(strict=True)
        fork = (repository / options.fork).resolve(strict=True)
        lib_path = fork / "target" / "campaign" / "release" / _library_filename()
        if not lib_path.is_file():
            raise EngineError(
                f"missing compiled Rust simulator library: {lib_path} "
                f"(build with: python3 {fork / 'tools' / 'build_campaign.py'})"
            )
        return NativePool(_load_rust_library(str(lib_path)), capacity)

    @classmethod
    async def launch(cls, options: EngineOptions, *, pool: NativePool | None = None) -> Self:
        repository = options.repository.resolve(strict=True)
        fork = (repository / options.fork).resolve(strict=True)
        return cls(options, repository, fork, pool or cls.create_pool(options, 1), owns_pool=pool is None)

    def release_run(self) -> None:
        self._trajectory = None
        self._frame = self._prefix = self._current = None
        self._behavior = None
        self._picks = ()

    def begin_trajectory(self) -> None:
        assert self._current is not None
        self._trajectory = NativeTrajectory(self._lib, self._current)

    def record_behavior(self, logp: float) -> None:
        self._behavior = logp

    def take_trajectory(self) -> NativeTrajectory:
        if self._flight is not None or not self._confirmed_run:
            raise EngineError("Cannot read a trajectory without a confirmed native boundary")
        result, self._trajectory = self._trajectory, None
        assert result is not None
        return result

    @property
    def is_running(self) -> bool:
        return self._handle is not None

    @property
    def can_reuse(self) -> bool:
        return self._confirmed_run and self.is_running

    @property
    def is_primed(self) -> bool:
        return not self._started_once and self.is_running

    @property
    def reuse_count(self) -> int:
        return self._reuse_count

    @property
    def critic_move_count(self) -> int:
        return self._critic_move_count

    @property
    def critic_move_vocabulary_id(self) -> str | None:
        return self._critic_move_vocabulary_id

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        await self.retire()

    async def retire(self) -> None:
        if self._handle is not None:
            self._pool.cancel(self._handle)
        async with self._lock:
            handle, self._handle = self._handle, None
            self._confirmed_run = False
            if handle is not None:
                # Even a repeatedly cancelled owner must not free a borrowed handle.
                if self._flight is not None:
                    await asyncio.wait([self._flight])
                    self._flight.exception()
                self.release_run()
                self._lib.sim_destroy(handle)
                if self._owns_pool:
                    await self._pool.close()

    async def load_catalog(self) -> InstalledVocabulary:
        return await asyncio.to_thread(InstalledVocabulary.load, self._lib, self._repository, self._fork)

    async def probe_start(self, seed: str, *, target: RunTarget | None = None) -> EffectiveStart:
        character = (self.options.character if target is None else target.character).upper()
        if not character.startswith("CHARACTER."):
            character = "CHARACTER." + character
        ascension = (self.options.ascension if target is None else target.ascension) or 0
        return EffectiveStart(
            seed,
            character,
            int(ascension),
            self.options.act_pool,
            rng_mode=self.options.rng_mode,
            rng_implementation=NATIVE_RNG_IMPLEMENTATION,
        )

    async def install_recipe_vocabulary(
        self, vocabulary: InstalledVocabulary | wire.RecipeVocabulary, *, critic_inputs: bool = False
    ) -> None:
        if not isinstance(vocabulary, InstalledVocabulary) or vocabulary.lib is not self._lib:
            raise EngineError("Expected a vocabulary installed in this simulator")
        async with self._lock:
            if vocabulary is not self._vocab or critic_inputs != self._collect_critic:
                self._current = None
                self._vocab = vocabulary
                self._collect_critic = critic_inputs
                self._critic_move_count = len(vocabulary.plan.moves)
                self._critic_move_vocabulary_id = hashlib.sha256("\0".join(vocabulary.plan.moves).encode()).hexdigest()

    async def _advance(self, command: int | tuple[str, str, int], *, settle: bool = True) -> NativeFrame:
        handle, vocabulary = self._handle, self._vocab
        if handle is None or vocabulary is None:
            raise EngineError("Rust session closed or missing vocabulary")
        before = (self._prefix or self._frame) if isinstance(command, int) else None
        if before is not None and self._trajectory is not None and settle and self._behavior is None:
            raise EngineError("Missing behavior probability")
        future = self._flight = self._pool.submit(
            handle, vocabulary, before, command, self._trajectory, self._behavior, privileged=self._collect_critic, settle=settle,
            timeout_ms=max(1, int(self.options.timeout * 1000)), timing=self.options.command_timing,
        )
        try:
            frame = await asyncio.shield(future)
        except asyncio.CancelledError:
            self._pool.cancel(handle)
            await asyncio.wait([future])
            future.exception()
            raise
        finally:
            if future.done():
                self._flight = None
        self._behavior = None
        return frame

    async def _publish(self, command: int | tuple[str, str, int]) -> DecisionRecipes:
        self._confirmed_run = False
        self._current = None
        self._prefix = None
        self._picks = ()
        self._trajectory = None
        self._behavior = None
        self._frame = await self._advance(command)
        self._current = await asyncio.to_thread(self._frame.decision, f"rust:{next(_revisions)}")
        self._confirmed_run = True
        return self._current

    def _critic(self, decision: DecisionRecipes) -> CriticInputs | None:
        assert self._frame is not None
        if self._collect_critic and not self._frame.view.outcome and forced_recipe_action(decision) is None:
            return self._frame.critic(decision.revision)
        return None

    async def start_recipe_run(
        self,
        seed: str,
        *,
        reuse: bool = False,
        target: RunTarget | None = None,
    ) -> StartedRecipeRun:
        async with self._lock:
            if self._vocab is None:
                raise EngineError("RustEngineSession requires install_recipe_vocabulary before start_recipe_run")
            raw_char = (self.options.character if target is None else target.character).upper().removeprefix("CHARACTER.")
            ascension = (self.options.ascension if target is None else target.ascension) or 0
            started = perf_counter()
            decision = await self._publish((raw_char, seed, ascension))
            self._step_seq = 0
            rev = decision.revision
            critic = await asyncio.to_thread(self._critic, decision)
            assert self._frame is not None
            view = self._frame.view
            char_full = f"CHARACTER.{raw_char}"
            run_start = wire.RunStart(
                seed=seed,
                character=char_full,
                ascension=int(ascension),
                act_pool=self.options.act_pool,
                rng_mode=self.options.rng_mode,
                rng_implementation=NATIVE_RNG_IMPLEMENTATION,
            )
            successor = RecipeWireSuccessor(
                _recipes=None,
                revision=rev,
                completed=None,
                run_start=run_start,
                execution_progress=_progress(view),
                native_steps=view.native_steps, native_forced_steps=view.forced_steps, native_battles=view.battles,
                entity_continuity=None,
                outcome_source=_source(view),
                victory=view.outcome == 1 if view.outcome else None,
                collection_issues=(),
                recovered_from=None,
                _direct=(self._vocab.vocabulary_id, decision, None),
            )
            reply = RecipeWireReply(
                kind=wire.RecipeReply.Kind.DECISION,
                successors=(successor,),
                start_revision=None,
                stop=None,
                failure=None,
                _critic_inputs=critic,
            )
            effective = EffectiveStart(
                seed,
                char_full,
                int(ascension),
                self.options.act_pool,
                rng_mode=self.options.rng_mode,
                rng_implementation=NATIVE_RNG_IMPLEMENTATION,
            )
            trace = CommandTrace(
                command="start_run",
                sequence=0,
                response_type="decision",
                response_bytes=self._frame.nbytes,
                round_trip_ms=(perf_counter() - started) * 1000.0,
                response_decode_ms=0.0,
                request_encode_ms=0.0,
                native=self._frame.timings,
            )
            self._confirmed_run = True
            self._started_once = True
            if reuse:
                self._reuse_count += 1
            return StartedRecipeRun(reply, b"", trace, effective, reuse)

    def _legal(self, choice: RecipeChoice) -> dict[RecipeChoiceToken, int]:
        frame = self._prefix or self._frame
        assert frame is not None
        legal: dict[RecipeChoiceToken, int] = {}
        for action in frame.actions():
            if action.operation == "select_one":
                token = choice.rows.index(int(action.operands[0].value))
                legal[token] = action.command_ordinal
            elif action.operation == "finish_selection":
                legal["submit"] = action.command_ordinal
            elif action.operation == "cancel" and not self._picks:
                legal["cancel"] = action.command_ordinal
            else:
                raise EngineError("Unexpected buffered selection action")
        return legal

    def _pick_route(self, choice: RecipeChoice, target: int) -> int:
        legal = self._legal(choice)
        if type(target) is not int or target not in legal:
            raise EngineError("Illegal selection target")
        return legal[target]

    def _accept_pick(self, choice: RecipeChoice, target: int, prefix: NativeFrame) -> None:
        self._prefix = prefix
        self._picks += (target,)
        if prefix.column(8).tolist()[5:] != [choice.rows[i] for i in self._picks]:
            raise EngineError("Native selection did not acknowledge prefix")

    async def _pick(self, choice: RecipeChoice, target: int) -> None:
        route = self._pick_route(choice, target)
        current = self._current
        self._current = None
        self._confirmed_run = False
        self._accept_pick(choice, target, await self._advance(route, settle=False))
        self._current = current
        self._confirmed_run = True

    def _prefix_choice(self, decision: DecisionRecipes, route: int, picks: tuple[int, ...]) -> RecipeChoice:
        if (
            decision is not self._current
            or type(route) is not int
            or route != 0
            or picks != self._picks
            or decision.routes is None
            or decision.routes.choice is None
        ):
            raise EngineError("Stale or invalid selection prefix")
        return decision.routes.choice

    async def publish_recipe_prefix(
        self,
        decision: DecisionRecipes,
        route: int,
        picks: tuple[int, ...],
        target: int | None = None,
    ) -> tuple[RecipeChoicePrefix, CommandTrace]:
        async with self._lock:
            started = perf_counter()
            choice = self._prefix_choice(decision, route, picks)
            if target is not None:
                await self._pick(choice, target)
            prefix = RecipeChoicePrefix(self._picks, tuple(self._legal(choice)))
            return prefix, CommandTrace(
                command="prefix",
                sequence=self._step_seq,
                response_type="prefix",
                response_bytes=self._prefix.nbytes if target is not None and self._prefix is not None else 0,
                round_trip_ms=(perf_counter() - started) * 1000,
                response_decode_ms=0,
                request_encode_ms=0,
                native=self._prefix.timings if target is not None and self._prefix is not None else None,
            )

    async def send_recipe_action(
        self,
        revision: str,
        route: int,
        selection: Sequence[int] | None = None,
        *,
        max_steps: int | None = None,
    ) -> EngineReply:
        _ = max_steps
        return await self.consume_recipe_action(revision, route, selection, lambda reply: reply, executor=None)

    def _action(
        self, revision: str, route: int, selection: Sequence[int] | None,
    ) -> tuple[DecisionRecipes, RecipeChoice | None, tuple[int, ...] | None]:
        current = self._current
        if self._vocab is None or current is None or revision != current.revision or current.routes is None:
            raise EngineError("Stale or foreign revision")
        routes = current.routes
        if type(route) is not int or not 0 <= route < len(routes.actions) + int(routes.choice is not None):
            raise EngineError("Illegal native route")
        if routes.choice is None and selection is not None:
            raise EngineError("Unexpected selection")
        picks = None if selection is None else tuple(selection)
        if picks is not None and any(type(i) is not int for i in picks):
            raise EngineError("Invalid selection index")
        return current, routes.choice, picks

    def _complete_selection(
        self, choice: RecipeChoice, picks: tuple[int, ...] | None,
    ) -> tuple[int, tuple[int, ...] | None]:
        if (picks or ()) != self._picks:
            raise EngineError("Mismatched selection prefix")
        legal = self._legal(choice)
        control = "cancel" if picks is None else "submit"
        if control not in legal:
            raise EngineError("Illegal selection completion")
        # Campaign::confirm_deck settles the entire offer in native order
        # when the root allows immediate confirmation despite requiring all rows.
        override = None
        if picks is not None and len(picks) < choice.minimum == len(choice.rows):
            assert self._frame is not None
            if self._frame.column(8)[3]:
                override = tuple(range(len(choice.rows)))
        return legal[control], override

    async def run_segment(
        self, executor: ThreadPoolExecutor, steps: int, play: Callable[[NativeLane], None],
    ) -> None:
        """Keep the lease exclusive until the segment's last actor and Rust writes have drained."""
        async with self._lock:
            if self._handle is None or self._vocab is None or not self._confirmed_run or not self._collect_critic:
                raise EngineError("GAE needs an open native game with critic inputs")
            self.begin_trajectory()
            assert self._trajectory is not None
            lane = NativeLane(
                self._pool, self._handle, self._vocab, self._trajectory, steps=steps,
                timeout_ms=max(1, int(self.options.timeout * 1000)), timing=self.options.command_timing,
            )
            self._confirmed_run = False
            with self._pool.borrow(lane):
                await run_recipe_work(executor, lambda: play(lane), cancel=lane.cancel)
            self._confirmed_run = True

    def segment_prefix(
        self, lane: NativeLane, decision: DecisionRecipes, picks: tuple[int, ...], target: int | None,
    ) -> RecipeChoicePrefix:
        choice = self._prefix_choice(decision, 0, picks)
        if target is not None:
            before = self._prefix or self._frame
            assert before is not None
            route = self._pick_route(choice, target)
            self._accept_pick(choice, target, lane.advance(before, route, None))
        return RecipeChoicePrefix(self._picks, tuple(self._legal(choice)))

    def segment_action(
        self, lane: NativeLane, revision: str, route: int, selection: Sequence[int] | None, logp: float,
    ) -> tuple[RecipeWireReply, int]:
        current, choice, picks = self._action(revision, route, selection)
        override = None
        if choice is not None:
            route, override = self._complete_selection(choice, picks)
        before = self._prefix or self._frame
        assert before is not None and self._trajectory is not None
        self._frame = lane.advance(before, route, logp)
        self._current, reply = self._decode_action(
            self._frame, current, f"rust:{next(_revisions)}", override, len(self._picks),
        )
        self._prefix = None
        self._picks = ()
        self._step_seq += 1
        self._trajectory.boundaries.append(self._current)
        return reply, self._step_seq

    async def consume_recipe_action[T](
        self, revision: str, route: int, selection: Sequence[int] | None,
        consume: Callable[[EngineReply], T], *, executor: ThreadPoolExecutor | None,
    ) -> T:
        """Decode and consume one native receipt on the same worker before publishing its boundary."""
        async with self._lock:
            started = perf_counter()
            current, choice, picks = self._action(revision, route, selection)
            implicit_picks: tuple[NativeFrame, ...] = ()
            selection_override = None
            if choice is not None:
                if not self._picks and picks and forced_recipe_action(current) == (route, picks):
                    for target in picks:
                        await self._pick(choice, target)
                        assert self._prefix is not None
                        implicit_picks += (self._prefix,)
                route, selection_override = self._complete_selection(choice, picks)
            self._current = None
            self._confirmed_run = False
            prefix_count = len(self._picks)
            self._frame = frame = await self._advance(route)
            self._prefix = None
            self._picks = ()
            self._step_seq += 1
            next_revision = f"rust:{next(_revisions)}"

            def finish() -> tuple[DecisionRecipes, T]:
                decision, reply = self._decode_action(
                    frame, current, next_revision, selection_override, prefix_count,
                )
                # Explicit picks already have their own prefix trace.
                timings = frame.timings
                if implicit_picks and timings is not None:
                    timings = timings.copy()
                    for prefix in implicit_picks:
                        assert prefix.timings is not None
                        for key, elapsed in prefix.timings.items():
                            base = timings[key]
                            assert isinstance(elapsed, float) and isinstance(base, float)
                            timings[key] = base + elapsed
                trace = CommandTrace(
                    command="action",
                    sequence=self._step_seq,
                    response_type=reply.response_type,
                    response_bytes=frame.nbytes + sum(f.nbytes for f in implicit_picks),
                    round_trip_ms=(perf_counter() - started) * 1000.0,
                    response_decode_ms=0.0,
                    request_encode_ms=0.0,
                    native=timings,
                )
                return decision, consume(EngineReply(reply, b"", trace))

            decision, result = await run_recipe_work(executor, finish)
            if self._trajectory is not None:
                self._trajectory.boundaries.append(decision)
            self._current = decision
            self._confirmed_run = True
            return result

    def _decode_action(
        self, frame: NativeFrame, current: DecisionRecipes, revision: str,
        selection_override: tuple[int, ...] | None, prefix_count: int,
    ) -> tuple[DecisionRecipes, RecipeWireReply]:
        decision = frame.decision(revision, previous=current.revision)
        successor = self._successor(current.revision, decision, frame, selection_override, prefix_count)
        reply = RecipeWireReply(
            kind=wire.RecipeReply.Kind.DECISION,
            successors=(successor,),
            start_revision=None,
            stop=None,
            failure=None,
            _critic_inputs=self._critic(decision),
        )
        return decision, reply

    def _successor(
        self, revision: str, decision: DecisionRecipes, frame: NativeFrame,
        selection_override: tuple[int, ...] | None, prefix_count: int,
    ) -> RecipeWireSuccessor:
        assert self._vocab is not None
        rev = decision.revision
        continuity = frame.continuity(revision, rev)
        view = frame.view
        return RecipeWireSuccessor(
            _recipes=None,
            revision=rev,
            completed=True,
            selection_override=selection_override,
            run_start=None,
            execution_progress=_progress(view),
            native_steps=view.native_steps + prefix_count,
            native_forced_steps=view.forced_steps,
            native_battles=view.battles,
            entity_continuity=None,
            outcome_source=_source(view),
            victory=view.outcome == 1 if view.outcome else None,
            collection_issues=(),
            recovered_from=None,
            _direct=(self._vocab.vocabulary_id, decision, continuity),
        )


def _source(view: View) -> str | None:
    if not view.outcome:
        return None
    return "run_ended_victory" if view.outcome == 1 else "run_ended_defeat"


def _progress(view: View) -> wire.ExecutionProgress:
    if any(view.floors) or any(view.bosses):
        return wire.ExecutionProgress(change=Oneof(field="delta", value=wire.ProgressByAct(
            floors_by_act=list(view.floors), bosses_by_act=list(view.bosses),
        )))
    return wire.ExecutionProgress(change=Oneof(field="zero", value=wire.EmptyFact()))

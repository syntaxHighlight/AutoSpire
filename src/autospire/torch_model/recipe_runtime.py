"""Pack ready recipe decisions in parallel and double-buffer replays on one device thread."""

from __future__ import annotations

import asyncio
import threading
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from itertools import islice
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self, cast

import torch

from autospire.config import ModelConfig
from autospire.engine.native_batch import ready_queue
from autospire.engine.native_ext import load_native_extension
from autospire.engine.transport import EngineError
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep
from autospire.representation.symbols import CATEGORIES, OPERATIONS, RELATIONS, ROLES
from kernels.torch_device import DeviceExecutor, default_device

from .actor_graph import MAX_GRAPH_MAP_EDGES, ActorGraphs, InFlight, StaticRoot
from .history import CausalCache
from .recipe_policy import PreparedRootBatch, RecipePolicy, draw_key

if TYPE_CHECKING:
    from autospire.representation.scene_layout import SceneLayout
    from autospire.rollouts.recipe_collection import PreparedRoot

    from .visible_round import VisibleRound

type BatchItem = tuple[str, DecisionRecipes, Sequence[RecipeStep], int, str]
type Choice = tuple[int, float, PreparedRecipeDecision]


def recipe_policy(
    table_size: int, config: ModelConfig, *, critic_move_count: int = 0,
    device: torch.device | str | None = None,
) -> RecipePolicy:
    model = RecipePolicy(
        table_size, config.width, operations=OPERATIONS, roles=ROLES, categories=CATEGORIES,
        relation_kinds=RELATIONS, compute_dtype=config.precision, heads=config.heads, schedule=config.scene_schedule,
        history_slots=config.history_slots, history_layers=config.history_layers, feed_forward=config.feed_forward_width,
        critic=config.critic, critic_move_count=critic_move_count,
        character_experts=config.character_experts,
        embedding_width=config.embedding_width, embedding_precision=config.embedding_precision,
        history_width=config.history_width, history_heads=config.history_heads, noncombat_map_depth=config.noncombat_map_depth,
        logit_softcap=config.logit_softcap,
    ).to(default_device() if device is None else device)
    model.configuration = config
    return model


@dataclass(frozen=True, slots=True)
class _PendingRoot:
    decision: DecisionRecipes
    history: CausalCache | None
    unsettled: tuple[RecipeStep, ...]
    layout: SceneLayout | None
    character: str | None
    slot: int | None


@dataclass(frozen=True, slots=True)
class _RootInputs:
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    unsettled: tuple[RecipeStep, ...]
    slot: int | None = None


@dataclass(frozen=True, slots=True)
class _Draw:
    ordinal: int
    logp: float
    prepared: PreparedRecipeDecision
    history: CausalCache | None = None


@dataclass(slots=True)
class _Request:
    inputs: _PendingRoot | _RootInputs
    key: int
    work: int
    queued: float
    on_result: Callable[[_Draw], object]
    on_error: Callable[[Exception], object]
    is_cancelled: Callable[[], bool]
    done: bool = False

    def deliver(self, draw: _Draw) -> None:
        if not self.done:
            self.done = True
            self.on_result(draw)

    def fail(self, error: Exception) -> None:
        if not self.done:
            self.done = True
            self.on_error(error)

    def cancelled(self) -> bool:
        return self.is_cancelled()


def _timed[Result, *Args](work: Callable[[*Args], Result], *args: *Args) -> tuple[Result, float]:
    started = perf_counter()
    result = work(*args)
    return result, perf_counter() - started


@dataclass(slots=True)
class _PreparedBatch:
    roots: list[_RootInputs]
    draws: list[int]
    root_plan: PreparedRootBatch
    root_seconds: float
    static: StaticRoot | None = None
    launched: Future[tuple[InFlight | None, float]] | None = None
    launch_started: float | None = None


@dataclass(slots=True)
class _Job[T]:
    batch: list[_Request]
    started: float
    future: Future[tuple[T, float]]


def _set_future_result(future: asyncio.Future[_Draw], draw: _Draw) -> None:
    if not future.done():
        future.set_result(draw)


def _set_future_exception(future: asyncio.Future[_Draw], error: Exception) -> None:
    if not future.done():
        future.set_exception(error)


def _never_cancelled() -> bool:
    return False


_MIN_HOST_RING_SLOTS = 4
_DEFAULT_MIN_BATCH = 48
_REPLAY_DEPTH = 2


class RecipeActor:
    """Worker threads prepare numeric batches in parallel while a single device thread executes PyTorch inference."""

    def __init__(
        self, model: RecipePolicy | Callable[[], RecipePolicy], *, width: int, wait_seconds: float, work_limit: int,
        concurrency: int | None = None, min_batch: int | None = None, greedy: bool = False,
    ) -> None:
        self.visible_round: VisibleRound | None = None
        self.graphs: ActorGraphs | None = None
        self._concurrency = concurrency
        self._greedy = greedy
        self._slots: dict[str, int] = {}
        self._free = list(reversed(range(concurrency or 0)))
        self._model_source = model
        self.model: RecipePolicy
        self._restore_uncached = False
        self._width = width
        self._min_batch = max(1, _DEFAULT_MIN_BATCH if min_batch is None else min_batch)
        self._producers = width
        self._wait_seconds = wait_seconds
        self._work_limit = work_limit
        device = model.device if isinstance(model, RecipePolicy) else default_device()
        self._executor = DeviceExecutor("autospire-torch", device, priority=-1)
        self._prepare_workers = host_workers().prepare
        self._prepare_executor = ThreadPoolExecutor(
            max_workers=self._prepare_workers, thread_name_prefix="autospire-prepare",
        )
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._ready = ready_queue()
        self._pending: dict[int, _Request] = {}
        self._stopping = False
        self._event_gen = 0
        self._histories: dict[str, tuple[int, CausalCache | None]] = {}
        self._batches: Counter[int] = Counter()
        self._triggers: Counter[str] = Counter()
        self.reset_metrics()
        self._scheduler_thread: threading.Thread | None = None

    async def __aenter__(self) -> Self:
        try:
            # Initialize the native allocator on the owner thread. A standalone
            # actor may start without an engine session, and its workers are transient.
            load_native_extension()
            source = self._model_source
            if isinstance(source, RecipePolicy):
                self.model = source
                self._restore_uncached = not source._cache_frozen
                await self.run(self.model.enable_frozen_cache)
            else:
                def build() -> RecipePolicy:
                    model = source()
                    model.enable_frozen_cache()
                    return model
                self.model = await self.run(build)
            concurrency = self._concurrency
            if concurrency is not None and self.model.device.type == "cuda":
                slots = max(_MIN_HOST_RING_SLOTS, self._prepare_workers + _REPLAY_DEPTH)
                self.graphs = await self.run(lambda: ActorGraphs(self.model, concurrency, host_slots=slots))
        except BaseException:
            try:
                self._executor.shutdown()
            finally:
                self._prepare_executor.shutdown()
            raise
        self._stopping = False
        self._scheduler_thread = threading.Thread(
            target=self._schedule_loop, name="autospire-scheduler", daemon=True,
        )
        self._scheduler_thread.start()
        return self

    async def __aexit__(
        self, _kind: type[BaseException] | None, _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        with self._cond:
            self._stopping = True
            self._event_gen += 1
            self._cond.notify_all()
        try:
            try:
                if self._scheduler_thread is not None:
                    await asyncio.to_thread(self._scheduler_thread.join)
                    self._scheduler_thread = None
            finally:
                if self._restore_uncached:
                    await self.run(self.model.disable_frozen_cache)
                elif not isinstance(self._model_source, RecipePolicy):
                    # Owned model: queue cleanup behind any cancelled executor work.
                    await self.run(self.model.scene.clear_cuda_graphs)
        finally:
            try:
                self._executor.shutdown()
            finally:
                self._prepare_executor.shutdown()

    async def run[Result](self, work: Callable[[], Result]) -> Result:
        return await asyncio.get_running_loop().run_in_executor(self._executor, work)

    def prepare_root(self, decision: DecisionRecipes, layout: SceneLayout | None, character: str | None) -> PreparedRoot:
        """CPU-only work shared by settlement workers and standalone batch packing."""
        started = perf_counter()
        prepared = self.model.prepare_decision(decision, layout=layout, character=character)
        self.model.scene_encoder.precompile(prepared.encoding)
        return prepared, perf_counter() - started

    async def __call__(
        self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        *, character: str | None = None, prepared: PreparedRoot | None = None,
    ) -> Choice:
        pending = self._enqueue_root(run_id, decision, steps, seed, character, prepared)
        if self.graphs is None:
            root = await pending
        else:
            # Resident inference writes history. Drain it before cancellation
            # can return the slot to a different game, even in a mixed batch.
            try:
                root = await asyncio.shield(pending)
            except asyncio.CancelledError:
                while not pending.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.shield(pending)
                pending.result()
                raise
        return self._complete_choice(run_id, len(steps), root)

    def _complete_choice(self, run_id: str, position: int, root: _Draw) -> Choice:
        with self._lock:
            self._histories[run_id] = position, root.history
        return root.ordinal, root.logp, root.prepared

    @property
    def batch_width(self) -> int:
        return self._width

    @property
    def producers(self) -> int:
        return self._producers

    @property
    def greedy(self) -> bool:
        return self._greedy

    @property
    def batch_wait_seconds(self) -> float:
        return self._wait_seconds

    def _build_root_inputs(
        self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep],
        character: str | None, prepared: PreparedRoot | None = None,
    ) -> tuple[_PendingRoot | _RootInputs, int]:
        with self._lock:
            position, history = self._histories.get(run_id, (0, None))
            slot = None
            if self.graphs is not None:
                if run_id not in self._slots:
                    self._slots[run_id] = self._free.pop()
                slot = self._slots[run_id]
            if prepared is not None:
                self._root_service += prepared[1]
        unsettled = tuple(steps[position:])
        if prepared is None:
            cached_layout = steps[-1].after_scene if steps and steps[-1].after is decision else None
            inputs: _PendingRoot | _RootInputs = _PendingRoot(decision, history, unsettled, cached_layout, character, slot)
            # Standalone callers need an estimate before scene preparation.
            entities = decision.entities
            work = entities.row_count + sum(part.indices.size for part in entities.parts) + 2 * len(decision.relations)
        else:
            root = prepared[0]
            inputs = _RootInputs(root, history, unsettled, slot)
            # Charge only packed rows, terms and messages. The source frame
            # also contains e.g. the entire deck and map during combat.
            layout = root.encoding
            work = layout.row_count + root.entities.indices.size + layout.message_count + len(layout.owner_tags)
            if slot is not None and layout.map_hops:
                # A burst of travel decisions can exhaust the regular graph's
                # per-hop columns before the general work limit. Charge at
                # least the fraction of that capacity consumed by this root.
                map_work = len(layout.map_edges) * self._work_limit
                work = max(work, (map_work + MAX_GRAPH_MAP_EDGES - 1) // MAX_GRAPH_MAP_EDGES)
        return inputs, work

    def _enqueue_root(
        self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        character: str | None, prepared: PreparedRoot | None = None,
    ) -> asyncio.Future[_Draw]:
        inputs, work = self._build_root_inputs(run_id, decision, steps, character, prepared)
        return self._enqueue(inputs, seed, work)

    def submit_roots(
        self,
        items: Sequence[BatchItem],
        prepared: Sequence[PreparedRoot],
        *,
        on_roots: Callable[[list[tuple[int, Choice | str]]], None],
        on_error: Callable[[Exception], None],
    ) -> None:
        """Deliver all rows once, even when the scheduler splits a submission across batches."""
        results: list[tuple[int, Choice | str]] = []
        requests: list[_Request] = []
        failure: Exception | None = None

        # Only the scheduler thread delivers queued requests. Any immediate
        # errors have already been recorded when it receives this submission.
        def complete(index: int, result: _Draw | Exception) -> None:
            nonlocal failure
            if isinstance(result, _Draw):
                name, _, steps, *_ = items[index]
                results.append((index, self._complete_choice(name, len(steps), result)))
            else:
                if failure is None and not isinstance(result, (EngineError, RecipeError)):
                    failure = result
                results.append((index, str(result)))
            if len(results) == len(items):
                if failure is not None:
                    on_error(failure)
                else:
                    on_roots(results)

        for i, ((name, decision, steps, seed, character), prep) in enumerate(zip(items, prepared, strict=True)):
            try:
                inputs, work = self._build_root_inputs(name, decision, steps, character, prep)
            except (EngineError, RecipeError) as error:
                results.append((i, str(error)))
                continue
            callback = partial(complete, i)
            requests.append(_Request(inputs, seed, work, perf_counter(), callback, callback, _never_cancelled))
        if requests:
            self._queue_requests(requests)
        else:
            on_roots(results)

    def _queue_requests(self, requests: Sequence[_Request]) -> None:
        with self._cond:
            for task in requests:
                self._pending[id(task)] = task
                if self._ready is not None:
                    self._ready.push(id(task), task.work, task.queued)
            self._peak_ready = max(self._peak_ready, len(self._pending))
            self._event_gen += 1
            self._cond.notify_all()

    def _enqueue(
        self, inputs: _PendingRoot | _RootInputs, key: int, work: int,
    ) -> asyncio.Future[_Draw]:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[_Draw] = loop.create_future()
        request = _Request(
            inputs, key, work, perf_counter(),
            lambda draw: loop.call_soon_threadsafe(_set_future_result, future, draw),
            lambda error: loop.call_soon_threadsafe(_set_future_exception, future, error),
            future.cancelled,
        )
        self._queue_requests((request,))
        return future

    def finish(self, run_id: str) -> None:
        with self._lock:
            self._histories.pop(run_id, None)
        self.release_slot(run_id)

    def release_slot(self, run_id: str) -> None:
        with self._lock:
            slot = self._slots.pop(run_id, None)
        if slot is not None:
            assert self.graphs is not None
            # The device executor serializes reset before any reuse, including
            # a retry with the same run_id. Never mutate CUDA state on caller thread.
            self._executor.submit(self._reset_slot, slot)
            with self._lock:
                self._free.append(slot)

    def _reset_slot(self, slot: int) -> None:
        assert self.graphs is not None
        self.graphs.pool.reset(slot)

    def _metrics_locked(self) -> JSONObject:
        requests = sum(width * count for width, count in self._batches.items())
        return {
            "batches": self._batches.total(), "requests": requests,
            "resident_eager_batches": self._resident_eager_batches,
            "batch_triggers": dict(self._triggers),
            "batch_widths": {str(width): count for width, count in sorted(self._batches.items())},
            "peak_ready_requests": self._peak_ready,
            "maximum_batch_width": max(self._batches, default=0),
            "mean_queue_wait_ms": self._wait_total * 1000 / requests if requests else 0.0,
            "root_prepare_service_ms": self._root_service * 1000,
            "settled_prepare_service_ms": self._settled_service * 1000,
            "settled_prepare_overlap_ms": self._settled_overlap * 1000,
            "settled_prepare_await_ms": self._settled_await * 1000,
            "sample_service_ms": self._sample_service * 1000,
            "host_prepare_service_ms": self._settled_await * 1000,
            "device_service_ms": self._device_total * 1000,
        }

    def _reset_metrics_locked(self) -> None:
        self._batches.clear()
        self._triggers.clear()
        self._resident_eager_batches = 0
        self._peak_ready = len(self._pending)
        self._root_service = self._settled_service = self._sample_service = 0.0
        self._settled_overlap = 0.0
        self._settled_await = self._wait_total = self._device_total = 0.0

    def metrics(self) -> JSONObject:
        """Host clock totals may overlap. Worker service excludes executor queueing."""
        with self._lock:
            return self._metrics_locked()

    def reset_metrics(self) -> None:
        with self._lock:
            self._reset_metrics_locked()

    def set_width(self, width: int) -> None:
        with self._cond:
            self._width = width
            self._producers = width
            self._event_gen += 1
            self._cond.notify_all()

    def set_producers(self, producers: int) -> None:
        with self._cond:
            self._producers = producers
            self._event_gen += 1
            self._cond.notify_all()

    def set_greedy(self, greedy: bool) -> None:
        with self._cond:
            self._greedy = bool(greedy)

    def _prepare_batch(self, batch: Sequence[_Request]) -> _PreparedBatch:
        root_seconds = 0.0
        roots = []
        draws = []
        active = []
        lengths = []
        flat_steps: list[RecipeStep] = []
        for item in batch:
            inputs = item.inputs
            if isinstance(inputs, _PendingRoot):
                prepared, elapsed = self.prepare_root(inputs.decision, inputs.layout, inputs.character)
                inputs = _RootInputs(prepared, inputs.history, inputs.unsettled, inputs.slot)
                root_seconds += elapsed
            if inputs.unsettled:
                active.append(len(roots))
                lengths.append(len(inputs.unsettled))
                flat_steps.extend(inputs.unsettled)
            roots.append(inputs)
            draws.append(draw_key(item.key))
        root_items = [item.prepared for item in roots]
        # The static history kernel accepts at most one new step per slot.
        if roots[0].slot is not None and max(lengths, default=0) <= 1:
            raw_settled = (active, lengths, flat_steps) if active else None
            root_plan = self.model.prepare_root_batch(root_items, draws, None, resident=True, raw_settled=raw_settled)
            assert self.graphs is not None
            slots = [item.slot for item in roots if item.slot is not None]
            assert len(slots) == len(roots)
            if self._greedy:
                root_plan.sampling.uniforms.fill(-1.0)
            static = self.graphs.prepare(root_plan, slots)
            if static is not None:
                return _PreparedBatch(roots, draws, root_plan, root_seconds, static)
        # Keep capacity misses on the packing worker too.
        settled = (active, lengths, self.model.prepare_settled_steps(flat_steps)) if active else None
        root_plan = self.model.prepare_root_batch(root_items, draws, settled, resident=False)
        return _PreparedBatch(roots, draws, root_plan, root_seconds)

    @torch.inference_mode()
    def _sample(
        self, batch: Sequence[_Request], prepared: _PreparedBatch,
        *, mark: Callable[[str], None] | None = None,
    ) -> list[_Draw]:
        roots, packed = prepared.roots, prepared.root_plan
        items = tuple(item.prepared for item in roots)
        samples = None
        if prepared.launched is not None:
            assert self.graphs is not None
            flight, service = prepared.launched.result()
            with self._lock:
                self._sample_service += service
            if flight is not None:
                samples = self.graphs.finish(flight)
        elif prepared.static is not None:
            assert self.graphs is not None
            samples = self.graphs.sample(prepared.static, items, self.visible_round)
        if samples is not None:
            if mark is not None:
                mark("whole_actor")
            return [_Draw(ordinal, logp, item) for ordinal, logp, item in samples]

        raw_histories = tuple(item.history for item in roots)
        packed = packed.bind(self.model.device)
        readouts = None
        if roots[0].slot is not None:
            assert self.graphs is not None
            # Capacity misses never reach the graph cache. Count actual
            # resident eager executions separately from cache rejections.
            with self._lock:
                self._resident_eager_batches += 1
            pool = self.graphs.pool
            slots = torch.tensor(
                [item.slot for item in roots], device=self.model.device, dtype=torch.int32,
            )
            histories = raw_histories
            if packed.settled is None:
                readouts = pool.read(slots)
            else:
                active_ids, lengths, previous = packed.settled
                vectors = self.model._encode_settled_vectors(previous, packed.history)
                readouts = pool.advance_packed(slots, vectors, active_ids, lengths)
        elif packed.settled is not None:
            active_ids, lengths, prepared_settled = packed.settled
            histories = self.model._advance_histories_prepared(
                raw_histories, active_ids, lengths, prepared_settled, packed.history,
            )
        else:
            histories = raw_histories
        if mark is not None:
            mark("history")
        decisions = self.model.decisions(items, histories, root=packed, readouts=readouts)
        if self.visible_round is not None:
            self.visible_round.append_context(
                items, decisions[0]._packed_context, [(d._out_start, d._out_stop) for d in decisions],
            )
        if mark is not None:
            mark("root")
        ordinals_arr, root_logps = self.model.sample_roots_arrays(
            decisions, prepared.draws, prepared=packed.sampling, greedy=self._greedy,
        )
        if mark is not None:
            mark("root_sample")
        # One device fence. Float32 represents every integer through 2**24.
        if ordinals_arr.is_cuda and packed.sampling.width <= 2**24:
            ordinal_values, logp_values = torch.stack((ordinals_arr.float(), root_logps)).cpu().tolist()
        else:
            ordinal_values = ordinals_arr.cpu().tolist()
            logp_values = root_logps.cpu().tolist()
        if mark is not None:
            mark("root_readback")
        return [
            _Draw(int(ordinal), float(logp), state.prepared, state.history)
            for ordinal, logp, state in zip(ordinal_values, logp_values, decisions, strict=True)
        ]

    def _take(self, width: int, cutoff: float) -> list[int]:
        if self._ready is not None:
            return self._ready.take(width, self._work_limit, cutoff)
        # Standalone policy evaluation without a simulator library.
        ids: list[int] = []
        work = 0
        for key, request in self._pending.items():
            if ids and work + request.work > self._work_limit:
                return ids
            ids.append(key)
            work += request.work
            if len(ids) == width or work >= self._work_limit:
                return ids
        return ids if self._pending[ids[0]].queued <= cutoff else []

    @staticmethod
    def _fail_batch(batch: list[_Request], error: Exception) -> None:
        for item in batch:
            item.fail(error)

    def _deliver(self, job: _Job[list[_Draw]]) -> None:
        try:
            results, service = job.future.result()
            with self._lock:
                self._sample_service += service
            for item, result in zip(job.batch, results, strict=True):
                item.deliver(result)
        except Exception as error:  # noqa: BLE001 - Propagate device failures to the originating requests.
            self._fail_batch(job.batch, error)

    def _notify(self, _future: Future[Any]) -> None:
        with self._cond:
            self._event_gen += 1
            self._cond.notify_all()

    def _submit[T, *Args](
        self, executor: ThreadPoolExecutor | DeviceExecutor, batch: list[_Request],
        work: Callable[[list[_Request], *Args], T], *args: *Args,
    ) -> _Job[T]:
        started = perf_counter()
        future = cast(Future[tuple[T, float]], executor.submit(_timed, work, batch, *args))
        future.add_done_callback(self._notify)
        return _Job(batch, started, future)

    def _dispatch_ready(
        self, ready: deque[tuple[list[_Request], _PreparedBatch, str]], *, packing: bool,
    ) -> _Job[list[_Draw]] | None:
        # Submit both replays on the owner stream before synchronizing either
        # slab. Wait only for a pack already in progress, never for new work.
        for _, packed, _trigger in islice(ready, _REPLAY_DEPTH):
            if packed.static is not None and packed.launched is None:
                assert self.graphs is not None
                packed.launch_started = perf_counter()
                packed.launched = self._executor.submit(
                    _timed, self.graphs.launch, packed.static,
                    tuple(item.prepared for item in packed.roots), self.visible_round,
                )
        while ready:
            batch, packed, trigger = ready[0]
            if packed.launched is not None and len(ready) == 1 and packing:
                return None
            ready.popleft()
            # Cancelled requests must not strand the next ready batch. Once
            # launched, a resident batch always drains to release its slab.
            if packed.launched is None and all(item.cancelled() for item in batch):
                continue
            with self._lock:
                self._batches[len(batch)] += 1
                self._triggers[trigger] += 1
            job = self._submit(self._executor, batch, self._sample, packed)
            if packed.launch_started is not None:
                job.started = packed.launch_started
            return job
        return None

    def _schedule_loop(self) -> None:
        sampling: _Job[list[_Draw]] | None = None
        packing: list[tuple[_Job[_PreparedBatch], str]] = []
        ready: deque[tuple[list[_Request], _PreparedBatch, str]] = deque()
        device_end = 0.0

        while True:
            with self._cond:
                gen = self._event_gen
            now = perf_counter()
            completed = sampling if sampling and sampling.future.done() else None
            if completed:
                with self._lock:
                    # A pair of launches shares the interval up to the first
                    # readback. Count that interval once in host wall time.
                    start = max(completed.started, device_end)
                    self._device_total += now - start
                    device_end = now
                    if packing:
                        earliest = min(job.started for job, _ in packing)
                        self._settled_overlap += now - max(start, earliest)
                sampling = None
            if packing:
                still_packing: list[tuple[_Job[_PreparedBatch], str]] = []
                for job, job_trigger in packing:
                    if not job.future.done():
                        still_packing.append((job, job_trigger))
                        continue
                    try:
                        packed, service = job.future.result()
                        with self._lock:
                            self._root_service += packed.root_seconds
                            self._settled_service += service
                            self._settled_await += now - job.started
                            if sampling is not None:
                                self._settled_overlap += now - max(sampling.started, job.started)
                        ready.append((job.batch, packed, job_trigger))
                        del packed
                    except Exception as error:  # noqa: BLE001 - Only this batch failed to pack.
                        self._fail_batch(job.batch, error)
                del job
                packing = still_packing
            if sampling is None and ready:
                sampling = self._dispatch_ready(ready, packing=bool(packing))
            if completed:
                self._deliver(completed)
                del completed

            with self._cond:
                has_pending = bool(self._pending)
                stopping = self._stopping
                if not (has_pending or sampling or packing or ready):
                    if stopping:
                        return
                    if self._event_gen == gen:
                        self._cond.wait()
                    continue

                # Give each packing worker a host plan. Only the first two
                # replays can be in flight on the device at any given time.
                max_buffered = max(_REPLAY_DEPTH, self._prepare_workers) if self.graphs is not None else 1
                if len(packing) + len(ready) >= max_buffered or not has_pending:
                    if not (stopping and not (packing or ready or sampling)) and self._event_gen == gen:
                        self._cond.wait()
                    continue

                max_width = max(1, min(self._width, self._producers))
                min_batch = min(max_width, self._min_batch)
                first = next(iter(self._pending.values()))
                deadline = first.queued + self._wait_seconds
                del first

                if (sampling is not None or ready or packing) and not stopping:
                    # GPU is busy: only prefetch once enough requests have coalesced
                    # for a healthy batch (or work_limit is hit). Never fire a narrow
                    # timeout batch while the GPU is occupied.
                    if len(self._pending) >= min_batch:
                        ids = self._take(max_width, float("inf"))
                        trigger = "full_width"
                    else:
                        ids = self._take(max_width, float("-inf"))
                        trigger = "work_limit"
                    if not ids:
                        if self._event_gen == gen:
                            self._cond.wait()
                        continue
                else:
                    # GPU is idle: single-anchor (N_min, T_max) policy.
                    remaining = deadline - perf_counter()
                    if len(self._pending) >= min_batch:
                        ids = self._take(max_width, float("inf"))
                        trigger = "full_width"
                    elif stopping or remaining <= 0:
                        ids = self._take(max_width, float("inf"))
                        trigger = "wait_timeout"
                    else:
                        ids = self._take(max_width, float("-inf"))
                        trigger = "work_limit"
                        if not ids:
                            if self._event_gen == gen:
                                self._cond.wait(timeout=remaining)
                            continue
                job, trigger = self._pack_pending_locked(ids, min_batch, trigger)
                if job is not None:
                    packing.append((job, trigger))

    def _pack_pending_locked(self, ids: list[int], min_batch: int, trigger: str) -> tuple[_Job[_PreparedBatch] | None, str]:
        batch = [self._pending.pop(key) for key in ids]
        if len(batch) >= min_batch:
            trigger = "full_width"
        elif self._pending or sum(item.work for item in batch) >= self._work_limit:
            trigger = "work_limit"
        active = [item for item in batch if not item.cancelled()]
        if len(active) != len(batch):
            self._pending = {id(item): item for item in active} | self._pending
            if self._ready is not None:
                self._ready = ready_queue()
                if self._ready is not None:
                    for key, request in self._pending.items():
                        self._ready.push(key, request.work, request.queued)
            return None, trigger
        self._wait_total += sum(perf_counter() - item.queued for item in active)
        return self._submit(self._prepare_executor, active, self._prepare_batch), trigger

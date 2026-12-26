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
from autospire.engine import EngineError
from autospire.engine.native import load_native_extension
from autospire.engine.packing import ready_queue
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep
from autospire.representation.scene_schema import OPERATIONS, ROLES
from kernels.torch_device import DeviceExecutor, default_device

from .actor_graph import ActorGraphs, InFlight, StaticRoot
from .recipe_policy import RecipePolicy
from .sampling_policy import PreparedRootBatch, SamplingPolicy, draw_key

if TYPE_CHECKING:
    from autospire.representation.scene_layout import SceneLayout
    from autospire.rollouts.recipe_collection import PreparedRoot

    from .visible_round import VisibleRound

type BatchItem = tuple[str, DecisionRecipes, Sequence[RecipeStep], int, str]
type Choice = tuple[int, float, PreparedRecipeDecision]


def sampling_policy(
    table_size: int,
    config: ModelConfig,
    *,
    device: torch.device | str | None = None,
    numeric_symbol_ids: Sequence[int] | None = None,
) -> SamplingPolicy:
    model = SamplingPolicy(
        table_size, config.width, operations=OPERATIONS, roles=ROLES,
        compute_dtype=config.precision, heads=config.heads, schedule=config.scene_schedule,
        character_experts=config.character_experts,
        noncombat_map_depth=config.noncombat_map_depth,
        logit_softcap=config.logit_softcap,
        numeric_symbol_ids=numeric_symbol_ids,
    ).to(default_device() if device is None else device)
    model.configuration = config
    return model


def recipe_policy(
    table_size: int, config: ModelConfig, *, critic_move_count: int = 0,
    device: torch.device | str | None = None,
    numeric_symbol_ids: Sequence[int] | None = None,
) -> RecipePolicy:
    model = RecipePolicy(
        table_size, config.width, operations=OPERATIONS, roles=ROLES,
        compute_dtype=config.precision, heads=config.heads, schedule=config.scene_schedule,
        critic=config.critic, critic_move_count=critic_move_count,
        character_experts=config.character_experts,
        noncombat_map_depth=config.noncombat_map_depth,
        logit_softcap=config.logit_softcap,
        numeric_symbol_ids=numeric_symbol_ids,
    ).to(default_device() if device is None else device)
    model.configuration = config
    return model


@dataclass(frozen=True, slots=True)
class _PendingRoot:
    decision: DecisionRecipes
    layout: SceneLayout | None
    character: str | None


@dataclass(frozen=True, slots=True)
class _RootInputs:
    prepared: PreparedRecipeDecision


@dataclass(frozen=True, slots=True)
class _Draw:
    ordinal: int
    logp: float
    prepared: PreparedRecipeDecision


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
        self, model: SamplingPolicy | Callable[[], SamplingPolicy], *, width: int, wait_seconds: float, work_limit: int,
        concurrency: int | None = None, min_batch: int | None = None, greedy: bool = False,
    ) -> None:
        self.visible_round: VisibleRound | None = None
        self.graphs: ActorGraphs | None = None
        self._concurrency = concurrency
        self._greedy = greedy
        self._model_source = model
        self.model: SamplingPolicy
        self._restore_uncached = False
        self._width = width
        self._min_batch = max(1, _DEFAULT_MIN_BATCH if min_batch is None else min_batch)
        self._producers = width
        self._wait_seconds = wait_seconds
        self._work_limit = work_limit
        device = model.device if isinstance(model, SamplingPolicy) else default_device()
        self._executor = DeviceExecutor("autospire-torch", device, priority=-1)
        self._prepare_workers = host_workers().prepare
        self._prepare_executor: ThreadPoolExecutor | None = None
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._ready = ready_queue()
        self._pending: dict[int, _Request] = {}
        self._stopping = False
        self._event_gen = 0
        self._batches: Counter[int] = Counter()
        self._triggers: Counter[str] = Counter()
        self._graph_replays: Counter[str] = Counter()
        self._graph_rows: Counter[str] = Counter()
        self._graph_capacity: Counter[str] = Counter()
        self.reset_metrics()
        self._scheduler_thread: threading.Thread | None = None

    async def __aenter__(self) -> Self:
        try:
            # Initialize the native allocator on the owner thread. A standalone
            # actor may start without an engine session, and its workers are transient.
            load_native_extension()
            source = self._model_source
            if isinstance(source, SamplingPolicy):
                self.model = source
                self._restore_uncached = not source._cache_frozen
                await self.run(self.model.enable_frozen_cache)
            else:
                def build() -> SamplingPolicy:
                    model = source()
                    model.enable_frozen_cache()
                    return model
                self.model = await self.run(build)
            concurrency = self._concurrency
            if concurrency is not None and self.model.device.type == "cuda":
                slots = max(_MIN_HOST_RING_SLOTS, self._prepare_workers + _REPLAY_DEPTH)
                self.graphs = await self.run(lambda: ActorGraphs(self.model, host_slots=slots))
        except BaseException:
            try:
                self._executor.shutdown()
            finally:
                if self._prepare_executor is not None:
                    self._prepare_executor.shutdown()
                    self._prepare_executor = None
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
                elif not isinstance(self._model_source, SamplingPolicy):
                    # Owned model: queue cleanup behind any cancelled executor work.
                    await self.run(self.model.scene.clear_cuda_graphs)
        finally:
            try:
                self._executor.shutdown()
            finally:
                if self._prepare_executor is not None:
                    self._prepare_executor.shutdown()
                    self._prepare_executor = None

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
        root = await pending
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
        # Once a full quorum is no longer possible, avoid paying the
        # high-concurrency collection delay on every remaining draw.
        if self._producers < self._min_batch <= min(self._width, self._concurrency or 0):
            return min(0.002, self._wait_seconds)
        return self._wait_seconds

    def _build_root_inputs_from_state(
        self, decision: DecisionRecipes, steps: Sequence[RecipeStep],
        character: str | None, prepared: PreparedRoot | None,
    ) -> tuple[_PendingRoot | _RootInputs, int]:
        if prepared is None:
            cached_layout = steps[-1].after_scene if steps and steps[-1].after is decision else None
            inputs: _PendingRoot | _RootInputs = _PendingRoot(decision, cached_layout, character)
            # Standalone callers need an estimate before scene preparation.
            entities = decision.entities
            work = entities.row_count + sum(part.indices.size for part in entities.parts) + 2 * len(decision.relations)
        else:
            root = prepared[0]
            inputs = _RootInputs(root)
            # Charge only packed rows, terms and messages. The source frame
            # also contains e.g. the entire deck and map during combat.
            layout = root.encoding
            counts = getattr(layout, "_native_counts", None)
            tag_count = counts[1] if isinstance(counts, tuple) else len(layout.owner_tags)
            work = layout.row_count + root.entities.indices.size + layout.message_count + tag_count
        return inputs, work

    def _build_root_inputs(
        self, _run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep],
        character: str | None, prepared: PreparedRoot | None = None,
    ) -> tuple[_PendingRoot | _RootInputs, int]:
        if prepared is not None:
            with self._lock:
                self._root_service += prepared[1]
        return self._build_root_inputs_from_state(decision, steps, character, prepared)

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
                results.append((index, (result.ordinal, result.logp, result.prepared)))
            else:
                if failure is None and not isinstance(result, (EngineError, RecipeError)):
                    failure = result
                results.append((index, str(result)))
            if len(results) == len(items):
                if failure is not None:
                    on_error(failure)
                else:
                    on_roots(results)

        with self._lock:
            self._root_service += sum(prep[1] for prep in prepared)

        now = perf_counter()
        for i, ((_, decision, steps, seed, character), prep) in enumerate(zip(items, prepared, strict=True)):
            try:
                inputs, work = self._build_root_inputs_from_state(decision, steps, character, prep)
            except (EngineError, RecipeError) as error:
                results.append((i, str(error)))
                continue
            callback = partial(complete, i)
            requests.append(_Request(inputs, seed, work, now, callback, callback, _never_cancelled))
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
        del run_id

    def release_slot(self, run_id: str) -> None:
        del run_id

    def _metrics_locked(self) -> JSONObject:
        requests = sum(width * count for width, count in self._batches.items())
        native = self._native_driven
        buckets: JSONObject = {}
        for bucket, count in sorted(self._graph_replays.items()):
            rows = self._graph_rows[bucket]
            capacity = self._graph_capacity[bucket]
            buckets[bucket] = {
                "replays": count, "valid_rows": rows, "capacity_rows": capacity, "fill_fraction": rows / capacity,
            }
        return {
            "batches": self._batches.total(), "requests": requests,
            "resident_eager_batches": self._resident_eager_batches,
            "graph_buckets": buckets,
            "batch_triggers": dict(self._triggers),
            "batch_widths": {str(width): count for width, count in sorted(self._batches.items())},
            "peak_ready_requests": None if native else self._peak_ready,
            "maximum_batch_width": max(self._batches, default=0),
            "mean_queue_wait_ms": self._wait_total * 1000 / requests if requests and not native else None,
            "root_prepare_service_ms": None if native else self._root_service * 1000,
            "settled_prepare_service_ms": None if native else self._settled_service * 1000,
            "settled_prepare_overlap_ms": None if native else self._settled_overlap * 1000,
            "settled_prepare_await_ms": None if native else self._settled_await * 1000,
            "sample_service_ms": self._sample_service * 1000,
            "host_prepare_service_ms": (self._settled_await + self._native_prepare) * 1000,
            "device_service_ms": None if native else self._device_total * 1000,
            "native_take_ms": self._native_take * 1000 if native else None,
            "native_wait_ms": self._native_wait * 1000 if native else None,
            "native_submit_ms": self._native_submit * 1000 if native else None,
        }

    def _reset_metrics_locked(self) -> None:
        self._batches.clear()
        self._triggers.clear()
        self._graph_replays.clear()
        self._graph_rows.clear()
        self._graph_capacity.clear()
        self._native_driven = False
        self._native_take = self._native_prepare = self._native_wait = self._native_submit = 0.0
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

    def _prepare_drawn_batch(
        self,
        roots: Sequence[_RootInputs],
        draws: Sequence[int],
        *,
        root_seconds: float = 0.0,
    ) -> _PreparedBatch:
        root_list = list(roots)
        draw_list = [int(key) for key in draws]
        root_items = [item.prepared for item in root_list]
        reused_plan = None
        if self.graphs is not None:
            root_plan = self.model.prepare_root_batch(root_items, draw_list, resident=True)
            if self._greedy:
                root_plan.sampling.uniforms.fill(-1.0)
            static = self.graphs.prepare(root_plan)
            if static is not None:
                return _PreparedBatch(root_list, draw_list, root_plan, root_seconds, static)
            reused_plan = root_plan.plan
        # Keep capacity misses on the packing worker too.
        root_plan = self.model.prepare_root_batch(root_items, draw_list, resident=False, plan=reused_plan)
        return _PreparedBatch(root_list, draw_list, root_plan, root_seconds)

    def _prepare_batch(self, batch: Sequence[_Request]) -> _PreparedBatch:
        root_seconds = 0.0
        roots = []
        draws = []
        for item in batch:
            inputs = item.inputs
            if isinstance(inputs, _PendingRoot):
                prepared, elapsed = self.prepare_root(inputs.decision, inputs.layout, inputs.character)
                inputs = _RootInputs(prepared)
                root_seconds += elapsed
            roots.append(inputs)
            draws.append(draw_key(item.key))
        return self._prepare_drawn_batch(roots, draws, root_seconds=root_seconds)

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

        if prepared.static is not None:
            packed = self.model.prepare_root_batch(
                items, prepared.draws, resident=False, plan=packed.plan,
            )

        packed = packed.bind(self.model.device)
        if self.graphs is not None:
            with self._lock:
                self._resident_eager_batches += 1
        decisions = self.model.decisions(items, root=packed, online=self.graphs is None)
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
            _Draw(int(ordinal), float(logp), state.prepared)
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
                if packed.static is not None:
                    assert self.graphs is not None
                    self.graphs.release(packed.static)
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
                remaining = None
                all_ready = False
                if not (packing or ready):
                    # The next replay keeps the head request's deadline even
                    # during sampling. Deeper buffers only take full batches.
                    deadline = next(iter(self._pending.values())).queued + self.batch_wait_seconds
                    remaining = deadline - perf_counter()
                    if self._producers > 0:
                        # A game awaiting its draw cannot enqueue another root.
                        in_device = len(sampling.batch) if sampling is not None else 0
                        all_ready = (len(self._pending) + in_device) >= self._producers

                if len(self._pending) >= min_batch or all_ready:
                    ids = self._take(max_width, float("inf"))
                    trigger = "full_width"
                elif stopping or (remaining is not None and remaining <= 0):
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

    def _ensure_prepare_executor(self) -> ThreadPoolExecutor:
        if self._prepare_executor is None:
            self._prepare_executor = ThreadPoolExecutor(
                max_workers=self._prepare_workers, thread_name_prefix="autospire-prepare",
            )
        return self._prepare_executor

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
        return self._submit(self._ensure_prepare_executor(), active, self._prepare_batch), trigger

    def _launch_native_static(
        self,
        plan: StaticRoot,
        visible_keys: Sequence[int],
        token_counts: Sequence[int],
        read_logps: bool,
    ) -> InFlight | None:
        assert self.graphs is not None
        flight = self.graphs.launch_native(plan, visible_keys, token_counts, self.visible_round, read_logps)
        if flight is not None:
            # The host cu_seqlens tail includes summaries. Read it before finish releases the slab.
            rows = int(plan.host.views[7][-1])
            label = plan.bucket_label
            with self._lock:
                self._graph_replays[label] += 1
                self._graph_rows[label] += rows
                self._graph_capacity[label] += plan.backbone_cap
        return flight

    @torch.inference_mode()
    def _sample_native_eager(
        self,
        batch_obj: Any,
        scene_depth: int,
        read_logps: bool = True,
    ) -> tuple[list[int], list[float] | None]:
        from autospire.engine.rollout import BorrowedFrame, scene_layout_from_native

        started = perf_counter()
        raw_items = batch_obj.to_eager_inputs()
        root_items: list[PreparedRecipeDecision] = []
        draw_keys_list: list[int] = []
        visible_keys: list[int] = []
        token_counts: list[int] = []

        for (
            slot, _run_id, character, _policy_seed, draw_key_val, visible_key,
            _reset_flag, py_frame, py_layout, _py_settled, _prev_action_ordinal,
        ) in raw_items:
            frame = BorrowedFrame(py_frame)
            decision = frame.decision(f"native:{slot}:{visible_key}", previous=None)
            layout = scene_layout_from_native(frame, py_layout, scene_depth)
            prepared = self.model.prepare_decision(decision, layout=layout, character=character)
            self.model.scene_encoder.precompile(prepared.encoding)
            root_items.append(prepared)
            draw_keys_list.append(int(draw_key_val))
            visible_keys.append(int(visible_key))
            token_counts.append(prepared.scene.token_count)

        packed = self.model.prepare_root_batch(root_items, draw_keys_list, resident=False)
        prepare = perf_counter() - started
        with self._lock:
            self._native_prepare += prepare
        packed = packed.bind(self.model.device)

        decisions = self.model.decisions(root_items, root=packed, online=self.graphs is None)
        if self.visible_round is not None:
            self.visible_round.append_context_keys(
                visible_keys,
                token_counts,
                decisions[0]._packed_context,
                [(d._out_start, d._out_stop) for d in decisions],
            )
        ordinals_arr, root_logps = self.model.sample_roots_arrays(
            decisions, draw_keys_list, prepared=packed.sampling, greedy=self._greedy,
        )
        if not read_logps:
            valid = (root_logps > -torch.inf) & (root_logps <= 0)
            return torch.where(valid, ordinals_arr, -1).to(torch.int32).cpu().tolist(), None
        if ordinals_arr.is_cuda and packed.sampling.width <= 2**24:
            ordinal_values, logp_values = torch.stack((ordinals_arr.float(), root_logps)).cpu().tolist()
        else:
            ordinal_values = ordinals_arr.cpu().tolist()
            logp_values = root_logps.cpu().tolist()

        return [int(o) for o in ordinal_values], [float(lp) for lp in logp_values]

    def drive_native_rollout(
        self,
        engine: Any,
        *,
        on_ended: Callable[[list[Any]], None],
        max_width: int | None = None,
        min_batch: int | None = None,
        work_limit: int | None = None,
        wait_ms: int | None = None,
        scene_depth: int = 0,
        read_logps: bool = True,
    ) -> None:
        """Pull Rust PyActorBatches, run GPU/CPU inference with 2-deep CUDA overlap, and submit_batch directly."""
        eff_max_width = self._width if max_width is None else max_width
        eff_min_batch = self._min_batch if min_batch is None else min_batch
        eff_work_limit = self._work_limit if work_limit is None else work_limit
        eff_wait_ms = max(0, int(self._wait_seconds * 1000)) if wait_ms is None else wait_ms

        # 2-deep double-buffered CUDA graph replay: (slots, batch_obj, future)
        prev_flight: tuple[
            list[int], Any, Future[tuple[InFlight | None, float]],
        ] | None = None

        def resolve[T](future: Future[tuple[T, float]]) -> T:
            # The driver may have already overlapped part of the worker service with another batch.
            (result, service), waited = _timed(future.result)
            with self._lock:
                self._sample_service += service
                self._native_wait += waited
            return result

        def submit_batch(slots: list[int], draws: tuple[list[int], list[float] | None], *, eager: bool) -> None:
            _, elapsed = _timed(engine.submit_batch, slots, *draws, None)
            with self._lock:
                self._native_submit += elapsed
                self._batches[len(slots)] += 1
                self._triggers["native"] += 1
                if eager and self.graphs is not None:
                    self._resident_eager_batches += 1

        def run_eager(slots: list[int], batch: Any) -> None:
            future = self._executor.submit(_timed, self._sample_native_eager, batch, scene_depth, read_logps)
            submit_batch(slots, resolve(future), eager=True)

        def finish(slots: list[int], flight: InFlight, *, submit: bool) -> None:
            assert self.graphs is not None
            draws, elapsed = _timed(self.graphs.finish_native, flight)
            with self._lock:
                self._native_wait += elapsed
            if submit:
                submit_batch(slots, draws, eager=False)

        def drain_prev(*, submit: bool) -> None:
            nonlocal prev_flight
            if prev_flight is None:
                return
            p_slots, p_batch, p_fut = prev_flight
            prev_flight = None
            flight = resolve(p_fut)
            if flight is not None:
                finish(p_slots, flight, submit=submit)
            elif submit:
                run_eager(p_slots, p_batch)

        try:
            while True:
                (batch, ended, done), elapsed = _timed(
                    engine.take_batch, eff_max_width, eff_min_batch, eff_work_limit, eff_wait_ms,
                )
                with self._lock:
                    self._native_driven = True
                    self._native_take += elapsed
                if ended:
                    on_ended(ended)
                if batch is None:
                    drain_prev(submit=True)
                    if done:
                        break
                    continue

                batch_slots: list[int] = batch.slots
                if self.graphs is not None:
                    started = perf_counter()
                    static = self.graphs.prepare_native_batch(batch, greedy=self._greedy)
                    elapsed = perf_counter() - started
                    with self._lock:
                        self._native_prepare += elapsed
                    if static is not None:
                        visible_keys: list[int] = batch.visible_keys
                        token_counts: list[int] = batch.token_counts

                        def _submit_static(
                            plan: Any = static,
                            v_keys: list[int] = visible_keys,
                            t_counts: list[int] = token_counts,
                        ) -> Future[tuple[InFlight | None, float]]:
                            return self._executor.submit(
                                _timed,
                                self._launch_native_static,
                                plan,
                                v_keys,
                                t_counts,
                                read_logps,
                            )

                        if prev_flight is None:
                            try:
                                fut = _submit_static()
                            except BaseException:
                                self.graphs.release(static)
                                raise
                            prev_flight = (batch_slots, batch, fut)
                            continue

                        p_slots, p_batch, p_fut = prev_flight
                        prev_flight = None
                        try:
                            flight = resolve(p_fut)
                        except BaseException:
                            self.graphs.release(static)
                            raise
                        if flight is not None:
                            try:
                                fut = _submit_static()
                            except BaseException:
                                self.graphs.release(static)
                                with suppress(BaseException):
                                    finish(p_slots, flight, submit=False)
                                raise
                            prev_flight = (batch_slots, batch, fut)
                            finish(p_slots, flight, submit=True)
                        else:
                            # Run eager fallback for prev_flight before launching the new
                            # static batch so visible_round and execution stay in order.
                            try:
                                run_eager(p_slots, p_batch)
                                fut = _submit_static()
                            except BaseException:
                                self.graphs.release(static)
                                raise
                            prev_flight = (batch_slots, batch, fut)
                        continue

                drain_prev(submit=True)
                run_eager(batch_slots, batch)
        finally:
            with suppress(BaseException):
                drain_prev(submit=False)

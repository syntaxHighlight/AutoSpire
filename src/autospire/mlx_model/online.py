"""Bounded CPU preparation and single-owner MLX policy inference."""

import asyncio
from collections import Counter, OrderedDict, deque
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Self

from autospire.actions import CompleteAction
from autospire.history import (
    DecisionRef,
    PolicyInput,
    PolicyRequestResourceError,
    PolicyResourceError,
    SampledAction,
)
from autospire.json_types import JSONObject
from autospire.mlx_model.history import CausalCache, RecurrentPrefix
from autospire.mlx_model.inputs import PreparedEntityTokens, SceneRecords
from autospire.mlx_model.policy import (
    HostPreparer,
    PreparedAction,
    ScenePolicy,
)
from autospire.mlx_model.scene_entity_cache import (
    SceneEntityCache,
    SceneInput,
)
from autospire.mlx_model.transitions import (
    PolicyTrainingStep,
    PolicyTransitionFrame,
    SettledHistoryTokens,
    prepare_settled_history,
)
from autospire.runtime import require_free_threaded_runtime
from autospire.trajectory import VerifiedLiveRun

if TYPE_CHECKING:
    from autospire.mlx_model.history_checkpoints import HistoryReadoutCheckpoints
    from autospire.mlx_model.scene import SceneActivationCache


@dataclass(frozen=True, slots=True)
class _IndexedBoundary:
    ref: DecisionRef
    frame: PolicyTransitionFrame


@dataclass(frozen=True, slots=True)
class _SettledInput:
    after: DecisionRef
    action: CompleteAction
    tokens: SettledHistoryTokens
    columns: PreparedEntityTokens | None


@dataclass(frozen=True, slots=True)
class _RetainedBoundary:
    indexed: _IndexedBoundary
    settled: _SettledInput | None = None
    decision: PreparedAction[PreparedEntityTokens | None] | None = None


@dataclass(slots=True)
class EpisodePreparation:
    boundaries: dict[DecisionRef, _RetainedBoundary]
    host: HostPreparer
    indexes_reused: int = 0
    histories_reused: int = 0
    columns_admitted: int = 0
    scene_keys_transferred: int = 0

    def boundary(self, ref: DecisionRef) -> _RetainedBoundary | None:
        match = self.boundaries.get(ref)
        # Verified live runs reuse the ledger's decision objects. A separately
        # reconstructed or mismatched revision must derive its own inputs.
        return match if match is not None and match.indexed.ref is ref else None


def prepare_episode(
    run: VerifiedLiveRun, *, debug_validation: bool = False, reuse: EpisodePreparation | None = None,
) -> tuple[PolicyTrainingStep, ...]:
    steps: list[PolicyTrainingStep] = []
    before: PolicyTransitionFrame | None = None
    before_match: _RetainedBoundary | None = None
    previous: DecisionRef | None = None

    def indexed(
        ref: DecisionRef, observation: JSONObject, scene: SceneRecords | None,
    ) -> tuple[PolicyTransitionFrame, _RetainedBoundary | None]:
        if reuse is not None and (match := reuse.boundary(ref)) is not None:
            reuse.indexes_reused += 1
            if match.decision is not None and reuse.host.cache_enabled:
                reuse.host.remember_decision(match.decision)
            return match.indexed.frame, match
        return PolicyTransitionFrame(scene if scene is not None else SceneRecords.from_observation(observation)), None

    for entry in run.settled_history:
        if debug_validation and not (
            0 <= entry.before.revision < entry.after.revision <= len(run.transitions)
            and entry.before.run_id == entry.after.run_id == run.identity.run_id
        ):
            raise ValueError("Settled history crosses its verified transition boundary")
        if before is None:
            before, before_match = indexed(entry.before, entry.observation, entry.before_scene)
        elif debug_validation and previous != entry.before:
            raise ValueError("Settled history contains a decision gap")
        after, after_match = indexed(entry.after, entry.next_observation, entry.after_scene)
        settled = None
        if reuse is not None and entry.scene_keys is not None:
            reuse.scene_keys_transferred += 1
        if reuse is not None and before_match is not None and before_match.indexed.ref is entry.before:
            candidate = before_match.settled
            if candidate is not None and candidate.after is entry.after and candidate.action == entry.action:
                settled = candidate
                reuse.histories_reused += 1
        steps.append(PolicyTrainingStep.from_transition(
            before, after, entry.action_space, entry.action, entry.continuity,
            settled=settled.tokens if settled is not None else None,
            decision_ref=entry.before,
            scene_keys=entry.scene_keys,
        ))
        if reuse is not None and settled is not None and settled.columns is not None:
            reuse.columns_admitted += reuse.host.remember_history(settled.tokens.history, settled.columns)
        before, before_match, previous = after, after_match, entry.after
    return tuple(steps)


@dataclass(frozen=True, slots=True)
class _PersistedReadout:
    cache: CausalCache | None
    boundary: DecisionRef
    indexed: _IndexedBoundary


@dataclass(frozen=True, slots=True)
class _PolicyPreparation:
    decision: PreparedAction[SceneInput]
    history: list[PreparedEntityTokens]
    cache: CausalCache | None
    indexed: _IndexedBoundary
    work: int
    retained: tuple[_RetainedBoundary, ...] = ()
    indexes_built: int = 0
    indexes_reused: int = 0


@dataclass(slots=True)
class _Attempt:
    retired: bool = False


@dataclass(slots=True)
class _Request:
    decision: PreparedAction[SceneInput]
    history: list[PreparedEntityTokens]
    cached: CausalCache | None
    boundary: DecisionRef
    seed: int
    result: asyncio.Future[SampledAction]
    enqueued: float
    ready: float
    indexed: _IndexedBoundary
    retained: tuple[_RetainedBoundary, ...]
    work: int
    attempt: _Attempt
    delivered: float | None = None
    released: bool = False


class OnlinePolicy:
    def __init__(
        self, model: ScenePolicy, *, wait_seconds: float = 0.002,
        work_limit: int = 65_536, maximum_in_flight: int = 16, preparation_workers: int = 2,
        history_cache_bytes: int = 64 * 1024 * 1024, scene_cache_bytes: int = 32 * 1024 * 1024,
        episode_preparation_cache_entries: int = 0, debug_validation: bool = False,
        target_width: int | None = None, policy_id: str | None = None,
        history_checkpoints: HistoryReadoutCheckpoints | None = None,
        scene_activations: SceneActivationCache | None = None,
    ) -> None:
        # Each policy instance owns the causal state for one frozen weight version.
        self.model = model
        self.policy_id = policy_id
        self.wait_seconds = wait_seconds
        self.work_limit = work_limit
        self.target_width = target_width if target_width is not None else maximum_in_flight
        self.history_cache_bytes = history_cache_bytes
        self.debug_validation = debug_validation
        self._device = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-mlx")
        self._cpu = (
            ThreadPoolExecutor(max_workers=preparation_workers, thread_name_prefix="autospire-cpu")
            if preparation_workers else None
        )
        self._ready: asyncio.Queue[_Request | None] = asyncio.Queue(maximum_in_flight)
        self._in_flight = asyncio.Semaphore(maximum_in_flight)
        self._wake = asyncio.Event()
        self._training_lock = asyncio.Lock()
        self._training: deque[Callable[[], Awaitable[None]]] = deque()
        self._producer_count: int | None = None
        self._draining = False
        self._attempts: dict[str, _Attempt] = {}
        self._cache: dict[str, _PersistedReadout] = {}
        self._cache_bytes = 0
        self._history_checkpoints = history_checkpoints
        if history_checkpoints is not None:
            assert policy_id is not None
            self._history_checkpoints = history_checkpoints.for_policy(policy_id)
        self._scene_activations = scene_activations
        self._episode_cache_entries = episode_preparation_cache_entries
        self._retained: OrderedDict[DecisionRef, _RetainedBoundary] = OrderedDict()
        self._reuse = Counter[str]()
        self._scene_entities = SceneEntityCache(scene_cache_bytes)
        self._worker: asyncio.Task[None] | None = None
        self._latencies: list[float] = []
        self._widths: Counter[int] = Counter()
        self._dispatch_reasons: Counter[str] = Counter()
        self._device_trace: deque[JSONObject] | None = deque(maxlen=1024) if debug_validation else None
        self._preparation_trace: deque[JSONObject] | None = deque(maxlen=1024) if debug_validation else None
        self._service_seconds = 0.0
        self._queue_seconds = 0.0
        self._queue_ages: list[float] = []
        self._preparation_seconds = 0.0
        self._device_timings = Counter[str]()
        self._early_rows = 0
        self._early_lead_seconds = 0.0

    async def __aenter__(self) -> Self:
        require_free_threaded_runtime()
        self._worker = asyncio.create_task(self._serve())
        return self

    async def __aexit__(self, *_: object) -> None:
        try:
            if self._worker is not None:
                worker, self._worker = self._worker, None
                async with self._training_lock:
                    await self._ready.put(None)
                    self._wake.set()
                    await worker
        finally:
            if self._cpu is not None:
                self._cpu.shutdown(cancel_futures=True)
            self._device.shutdown(cancel_futures=True)
            self._attempts.clear()
            self._cache.clear()
            self._cache_bytes = 0
            self._retained.clear()
            self._scene_entities.clear()

    def set_producer_count(self, count: int) -> None:
        """Report the current upper bound on actors that can submit inference."""
        if count != self._producer_count:
            self._draining = self._producer_count is not None and count < self._producer_count
        self._producer_count = count
        self._wake.set()

    async def run_training_packet[T](self, operation: Callable[[], T]) -> T:
        """Run one short device packet when no inference is ready.

        The operation finishes its device work before returning.
        """
        async with self._training_lock:
            if self._worker is None:
                raise RuntimeError("OnlinePolicy must be open while training on its device")
            loop = asyncio.get_running_loop()
            result: asyncio.Future[T] = loop.create_future()
            started = False
            trace = self._device_trace
            ready = loop.time() if trace is not None else None
            interval: tuple[float, float] | None = None

            def timed() -> T:
                nonlocal interval
                begin = loop.time()
                try:
                    return operation()
                finally:
                    interval = begin, loop.time()

            async def run() -> None:
                nonlocal started
                started = True
                try:
                    value = await loop.run_in_executor(self._device, timed if trace is not None else operation)
                except Exception as error:  # The packet's owner handles device failures.
                    result.set_exception(error)
                else:
                    result.set_result(value)
                finally:
                    if trace is not None and interval is not None:
                        trace.append({
                            "kind": "training", "ready_monotonic_s": ready,
                            "start_monotonic_s": interval[0], "end_monotonic_s": interval[1],
                        })

            self._training.append(run)
            self._wake.set()
            try:
                return await asyncio.shield(result)
            except asyncio.CancelledError:
                if started:
                    # Keep the caller's packet resources alive through device completion.
                    completion = asyncio.gather(result, return_exceptions=True)
                    while not completion.done():
                        try:
                            await asyncio.shield(completion)
                        except asyncio.CancelledError:
                            continue
                else:
                    self._training.pop()
                    result.cancel()
                raise

    def _prepare(
        self, input: PolicyInput, previous: _PersistedReadout | None,
    ) -> _PolicyPreparation:
        if input.decision.actions is None:
            raise ValueError("Cannot sample a terminal decision")
        history = input.history
        cache = previous.cache if previous is not None else None
        entries = history.entries(cache.count if cache is not None else 0)
        indexed = previous.indexed if previous is not None else None
        if self.debug_validation and previous is not None:
            boundary = entries[0].before if entries else input.decision.ref
            if previous.boundary is not boundary:
                raise ValueError("Online history does not extend its committed decision")
        encoded: list[PreparedEntityTokens] = []
        retained: list[_RetainedBoundary] = []
        built = len(entries) + int(indexed is None)
        reused = 0
        for entry in entries:
            if indexed is None:
                indexed = self._index(entry.before, entry.observation, entry.before_scene)
            elif self.debug_validation and indexed.ref != entry.before:
                raise ValueError("Online history contains a decision gap")
            else:
                reused += 1
            after = self._index(entry.after, entry.next_observation, entry.after_scene)
            tokens = prepare_settled_history(
                indexed.frame, after.frame, entry.action_space, entry.action, entry.continuity,
            )
            columns = self.model.host.shared_components(tokens.history, context="online_history")
            encoded.append(columns)
            if self._episode_cache_entries:
                packed = columns if self.model.host.can_remember_history(columns) else None
                retained.append(_RetainedBoundary(indexed, _SettledInput(entry.after, entry.action, tokens, packed)))
            indexed = after
        if indexed is None:
            indexed = self._index(input.decision.ref, input.decision.observation, input.decision.scene_records)
        elif self.debug_validation and indexed.ref != input.decision.ref:
            raise ValueError("Online history does not reach its current decision")
        prepared = self._scene_entities.prepare(self.model.host, indexed.frame.scene, input.decision.actions)
        if self._episode_cache_entries:
            tokens = prepared.scene_tokens
            columns = prepared.with_scene_tokens(tokens if isinstance(tokens, PreparedEntityTokens) else None)
            retained.append(_RetainedBoundary(indexed, decision=columns))
        scene_tokens = len(prepared.scene.entities) + self.model.history.slots + self.model.backbone.action_slot_count
        scene_work = scene_tokens + scene_tokens * scene_tokens // 32
        history_work = sum(columns.count for columns in encoded)
        work = scene_work + history_work + len(prepared.roots) + self.model.online_suffix_work(prepared)
        return _PolicyPreparation(prepared, encoded, cache, indexed, work, tuple(retained), built, reused)

    def _index(self, ref: DecisionRef, observation: JSONObject, scene: SceneRecords | None = None) -> _IndexedBoundary:
        frame = PolicyTransitionFrame(scene if scene is not None else SceneRecords.from_observation(observation))
        return _IndexedBoundary(ref, frame)

    async def choose(self, input: PolicyInput, seed: int) -> SampledAction:
        if self._worker is None:
            raise RuntimeError("OnlinePolicy must be open while sampling")
        started = perf_counter()
        boundary = input.decision.ref
        run_id = boundary.run_id
        attempt = self._attempts.get(run_id)
        if attempt is None:
            self._attempts[run_id] = attempt = _Attempt()
        await self._in_flight.acquire()
        handed_off = False
        try:
            loop = asyncio.get_running_loop()
            trace = self._preparation_trace
            if trace is not None:
                admitted = perf_counter()
            if attempt.retired:
                raise asyncio.CancelledError
            prior = self._cache.get(run_id)
            if prior is not None and prior.boundary.revision > boundary.revision:
                raise ValueError("Policy request is older than the slot's cached revision")
            if self._cpu is not None:
                work = loop.run_in_executor(self._cpu, self._prepare, input, prior)
                try:
                    prepared = await asyncio.shield(work)
                except asyncio.CancelledError:
                    await asyncio.gather(work, return_exceptions=True)
                    raise
            else:
                prepared = self._prepare(input, prior)
            if prepared.work > self.work_limit:
                raise PolicyRequestResourceError(
                    f"Online request work {prepared.work} exceeds rolloutBatchWorkLimit {self.work_limit}",
                )
            self._preparation_seconds += perf_counter() - started
            self._reuse["online_indexes_built"] += prepared.indexes_built
            self._reuse["online_indexes_reused"] += prepared.indexes_reused
            task = _Request(
                prepared.decision, prepared.history, prepared.cache, boundary, seed, loop.create_future(),
                started, loop.time(), prepared.indexed, prepared.retained, prepared.work, attempt,
            )
            if trace is not None:
                trace.append({"run_id": run_id, "revision": boundary.revision, "work": prepared.work,
                              "requested_monotonic_seconds": started, "admitted_monotonic_seconds": admitted,
                              "ready_monotonic_seconds": task.ready, "ready_depth_before_enqueue": self._ready.qsize()})
            await self._ready.put(task)
            handed_off = True
            self._wake.set()
            result = task.result
            del prior, prepared, task
            if self._cpu is not None:
                del work
            return await result
        finally:
            if not handed_off:
                self._in_flight.release()

    async def __call__(self, input: PolicyInput, seed: int) -> SampledAction:
        return await self.choose(input, seed)

    def _release_request(self, request: _Request) -> None:
        if not request.released:
            request.released = True
            self._in_flight.release()

    def _discard_inactive(self, request: _Request) -> bool:
        if request.result.cancelled() or request.attempt.retired:
            request.result.cancel()
            self._release_request(request)
            return True
        return False

    def _evaluate(
        self, batch: list[_Request], publish: Callable[[int, SampledAction, CausalCache | None], None],
    ) -> None:
        started = perf_counter()
        model = self.model
        encoded = model.encoder.encode_prepared_batches([tokens for item in batch for tokens in item.history])
        strategy = "bucketed" if model.configuration.precision == "bfloat16" else "baseline"
        vectors = model.history.encode_steps(encoded, strategy=strategy) if encoded else None
        caches = [item.cached for item in batch]
        if vectors is not None:
            updates: list[tuple[int, RecurrentPrefix]] = []
            offset = 0
            for index, item in enumerate(batch):
                if item.history:
                    count = len(item.history)
                    updates.append((index, RecurrentPrefix(item.cached, [vectors[j] for j in range(offset, offset + count)])))
                    offset += count
            if model.history.recurrent is not None:
                updated = model.history.extend_recurrent_caches([prefix for _, prefix in updates])
            else:
                updated = [model.history.extend_cache(prefix.cache, prefix.steps) for _, prefix in updates]
            for (index, _), result in zip(updates, updated, strict=True):
                caches[index] = result
        readouts = [cache.latest if cache is not None else model.history.empty_history(model.compute_dtype)
                    for cache in caches]
        scene_retention = None
        if self._scene_activations is not None:
            # Nonempty history requires the same sampled readout in the training view.
            retain_nonempty = self._history_checkpoints is not None
            keys = [item.boundary if retain_nonempty or cache is None else None
                    for item, cache in zip(batch, caches)]
            scene_retention = self._scene_activations, keys
        self._scene_entities.sample(
            model, [item.decision for item in batch], readouts, [item.seed for item in batch],
            on_sample=lambda index, action: publish(index, action, caches[index]),
            timings=self._device_timings, started=started,
            scene_retention=scene_retention,
        )

    def finish(self, run_id: str) -> None:
        attempt = self._attempts.pop(run_id, None)
        if attempt is not None:
            attempt.retired = True
        previous = self._cache.pop(run_id, None)
        if previous is not None and previous.cache is not None:
            self._cache_bytes -= previous.cache.bytes

    def detach_episode_preparation(self, run_id: str) -> AbstractContextManager[EpisodePreparation]:
        """Transfer the completed attempt's host preparation out of the live cache."""
        boundaries = {ref: self._retained.pop(ref) for ref in tuple(self._retained) if ref.run_id == run_id}
        return self._use_episode_preparation(boundaries)

    def episode_preparation(self, run_id: str) -> AbstractContextManager[EpisodePreparation]:
        return self.detach_episode_preparation(run_id)

    @contextmanager
    def _use_episode_preparation(
        self, boundaries: dict[DecisionRef, _RetainedBoundary],
    ) -> Iterator[EpisodePreparation]:
        reuse = EpisodePreparation(boundaries, self.model.host)
        try:
            yield reuse
        finally:
            boundaries.clear()
            self._reuse["episode_indexes_reused"] += reuse.indexes_reused
            self._reuse["episode_histories_reused"] += reuse.histories_reused
            self._reuse["episode_history_columns_admitted"] += reuse.columns_admitted
            self._reuse["episode_scene_keys_transferred"] += reuse.scene_keys_transferred

    def _retain(self, retained: tuple[_RetainedBoundary, ...]) -> None:
        for boundary in retained:
            ref = boundary.indexed.ref
            previous = self._retained.get(ref)
            if previous is not None and previous.indexed.ref is ref:
                if boundary.settled is None:
                    continue
                if boundary.decision is None:
                    boundary = replace(boundary, decision=previous.decision)
            self._retained[ref] = boundary
            self._retained.move_to_end(ref)
            if len(self._retained) > self._episode_cache_entries:
                self._retained.popitem(last=False)
                self._reuse["evictions"] += 1

    def _remember(self, task: _Request, cache: CausalCache | None) -> None:
        run_id = task.boundary.run_id
        previous = self._cache.get(run_id)
        if self.debug_validation and previous is not None and previous.boundary.revision > task.boundary.revision:
            raise ValueError("Policy result is older than the slot's cached revision")
        previous_bytes = previous.cache.bytes if previous is not None and previous.cache is not None else 0
        current_bytes = cache.bytes if cache is not None else 0
        if self._cache_bytes - previous_bytes + current_bytes > self.history_cache_bytes:
            raise PolicyResourceError("Online history state exceeds its budget; increase onlineHistoryCacheMiB")
        self._cache_bytes += current_bytes - previous_bytes
        self._cache[run_id] = _PersistedReadout(cache, task.boundary, task.indexed)
        self._retain(task.retained)

    def _complete(self, request: _Request, action: SampledAction, cache: CausalCache | None) -> None:
        try:
            if request.result.done():
                return
            if request.attempt.retired:
                request.result.cancel()
                return
            self._remember(request, cache)
            if self._history_checkpoints is not None and cache is not None:
                self._history_checkpoints.remember(request.boundary, cache.count, cache.latest)
        except (PolicyResourceError, ValueError) as error:
            request.result.set_exception(type(error)(str(error)))
        else:
            request.delivered = perf_counter()
            self._latencies.append((request.delivered - request.enqueued) * 1_000)
            request.result.set_result(action)
        finally:
            # The device publishes only after this row's result and state are safe to consume.
            self._release_request(request)

    async def _execute_batch(self, batch: list[_Request], reason: str) -> None:
        loop = asyncio.get_running_loop()
        started = perf_counter()
        batch_time = loop.time()
        ages = [batch_time - item.ready for item in batch]
        self._queue_seconds += sum(ages)
        self._queue_ages.extend(ages)
        trace = self._device_trace
        interval: tuple[float, float] | None = None

        def evaluate() -> tuple[float, tuple[_Request, SampledAction, CausalCache | None]]:
            nonlocal interval
            remaining = len(batch)
            final = None

            def publish(index: int, action: SampledAction, cache: CausalCache | None) -> None:
                nonlocal remaining, final
                remaining -= 1
                if remaining:
                    loop.call_soon_threadsafe(self._complete, batch[index], action, cache)
                else:
                    # Keep the last result behind the device cache commit.
                    final = batch[index], action, cache

            begin = loop.time() if trace is not None else 0.0
            try:
                self._evaluate(batch, publish)
            finally:
                if trace is not None:
                    interval = begin, loop.time()
            assert final is not None
            return perf_counter(), final

        try:
            finished, final = await loop.run_in_executor(self._device, evaluate)
            for request in batch:
                if request.delivered is not None and request.delivered < finished:
                    self._early_rows += 1
                    self._early_lead_seconds += finished - request.delivered
            self._complete(*final)
        except Exception as error:  # Deliver worker failures to their request owners.
            for item in batch:
                if not item.result.done():
                    item.result.set_exception(error)
        finally:
            for request in batch:
                self._release_request(request)
            if trace is not None and interval is not None:
                trace.append({
                    "kind": "inference", "ready_monotonic_s": batch[0].ready,
                    "start_monotonic_s": interval[0], "end_monotonic_s": interval[1],
                    "width": len(batch), "reason": reason,
                })
        self._service_seconds += perf_counter() - started
        self._widths[len(batch)] += 1

    async def _form_batch(self, first: _Request) -> tuple[list[_Request], _Request | None, str, bool]:
        loop = asyncio.get_running_loop()
        batch = [first]
        work = first.work
        deadline = first.ready + self.wait_seconds
        carry = None
        closing = False
        while len(batch) < self.target_width and work < self.work_limit:
            if self._ready.empty():
                if self._producer_count is not None and self._producer_count < self.target_width:
                    reason = "group_tail" if self._draining else "supply_shortfall"
                    break
                if loop.time() >= deadline:
                    reason = "deadline"
                    break
                self._wake.clear()
                try:
                    async with asyncio.timeout_at(deadline):
                        await self._wake.wait()
                except TimeoutError:
                    reason = "deadline"
                    break
                continue
            next_request = self._ready.get_nowait()
            if next_request is None:
                reason = "group_tail"
                closing = True
                break
            if self._discard_inactive(next_request):
                continue
            if next_request.work + work > self.work_limit:
                reason = "work_limit"
                carry = next_request
                break
            batch.append(next_request)
            work += next_request.work
        else:
            reason = "work_limit" if work >= self.work_limit else "target_width"

        ready = []
        for request in batch:
            if not self._discard_inactive(request):
                ready.append(request)
        return ready, carry, reason, closing

    async def _serve(self) -> None:
        carry = None
        while True:
            if carry is not None:
                first, carry = carry, None
            elif not self._ready.empty():
                first = self._ready.get_nowait()
            elif self._training:
                await self._training.popleft()()
                continue
            else:
                self._wake.clear()
                await self._wake.wait()
                continue
            if first is None:
                return
            if self._discard_inactive(first):
                del first
                continue
            batch, carry, reason, closing = await self._form_batch(first)
            del first
            if batch:
                self._dispatch_reasons[reason] += 1
                await self._execute_batch(batch, reason)
                batch.clear()
            if closing:
                return

    def metrics(self) -> JSONObject:
        latencies = sorted(self._latencies)
        index = max(0, (len(latencies) * 95 + 99) // 100 - 1)
        queue_ages = sorted(self._queue_ages)
        queue_index = max(0, (len(queue_ages) * 95 + 99) // 100 - 1)
        metrics: JSONObject = {
            "policy_id": self.policy_id,
            "target_width": self.target_width,
            "batch_widths": {str(width): count for width, count in self._widths.items()},
            "batch_dispatch_reasons": dict(self._dispatch_reasons),
            "device_service_ms": 1000 * self._service_seconds,
            "preparation_request_total_ms": 1000 * self._preparation_seconds,
            "queue_wait_total_ms": 1000 * self._queue_seconds,
            "queue_age_p95_ms": 1000 * queue_ages[queue_index] if queue_ages else None,
            "response_p95_ms": latencies[index] if latencies else None,
            "count": len(latencies),
            "device_timings": dict(self._device_timings),
            "early_delivery_rows": self._early_rows,
            "early_delivery_lead_ms": 1000 * self._early_lead_seconds,
            "episode_preparation_reuse": {
                **self._reuse,
                "active_endpoints": len(self._cache),
                "retained_boundaries": len(self._retained),
                "retained_boundary_capacity": self._episode_cache_entries,
            },
            "scene_entity_cache": self._scene_entities.metrics(),
        }
        if self._device_trace is not None:
            metrics["device_dispatch_trace"] = list(self._device_trace)
        if self._preparation_trace is not None:
            metrics["host_preparation_trace"] = list(self._preparation_trace)
        return metrics

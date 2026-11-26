"""Bounded CPU preparation and single-owner MLX policy inference."""

import asyncio
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from time import perf_counter
from typing import Self

from autospire.actions import CompleteAction
from autospire.history import (
    DecisionRef,
    PolicyHistoryEntry,
    PolicyInput,
    PolicyResourceError,
)
from autospire.json_types import JSONObject
from autospire.mlx_model.history import CausalCache, RecurrentPrefix
from autospire.mlx_model.inputs import PreparedEntityTokens, SceneRecords
from autospire.mlx_model.policy import (
    HostPreparer,
    PreparedAction,
    SampledAction,
    ScenePolicy,
)
from autospire.mlx_model.scene_entity_cache import (
    KeyedSceneTokens,
    SceneEntityCache,
    SceneInput,
)
from autospire.mlx_model.transitions import (
    PolicyTrainingStep,
    PolicyTransitionFrame,
    SettledHistoryTokens,
    TransitionContinuity,
    prepare_settled_history,
)
from autospire.runtime import require_free_threaded_runtime
from autospire.trajectory import VerifiedLiveRun


def _continuity(entry: PolicyHistoryEntry) -> TransitionContinuity:
    value = entry.continuity
    return TransitionContinuity(value.hand, value.play, value.enemies)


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
    decision: PreparedAction[SceneInput] | None = None


@dataclass(slots=True)
class EpisodePreparation:
    boundaries: dict[DecisionRef, _RetainedBoundary]
    host: HostPreparer
    indexes_reused: int = 0
    histories_reused: int = 0
    columns_admitted: int = 0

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
    previous: DecisionRef | None = None

    def indexed(ref: DecisionRef, observation: JSONObject, scene: SceneRecords | None) -> PolicyTransitionFrame:
        if reuse is not None and (match := reuse.boundary(ref)) is not None:
            reuse.indexes_reused += 1
            if match.decision is not None and reuse.host.cache_enabled:
                decision = match.decision
                tokens = decision.scene_tokens
                if isinstance(tokens, KeyedSceneTokens):
                    reuse.host.remember_roots(decision)
                else:
                    reuse.host.remember_decision(decision.with_scene_tokens(tokens))
            return match.indexed.frame
        return PolicyTransitionFrame(scene if scene is not None else SceneRecords.from_observation(observation))

    for entry in run.settled_history:
        if debug_validation and not (
            0 <= entry.before.revision < entry.after.revision <= len(run.transitions)
            and entry.before.run_id == entry.after.run_id == run.identity.run_id
        ):
            raise ValueError("Settled history crosses its verified transition boundary")
        if before is None:
            before = indexed(entry.before, entry.observation, entry.before_scene)
        elif debug_validation and previous != entry.before:
            raise ValueError("Settled history contains a decision gap")
        after = indexed(entry.after, entry.next_observation, entry.after_scene)
        settled = None
        if reuse is not None and (match := reuse.boundary(entry.before)) is not None:
            candidate = match.settled
            if candidate is not None and candidate.after is entry.after and candidate.action == entry.action:
                settled = candidate
                reuse.histories_reused += 1
        steps.append(PolicyTrainingStep.from_transition(
            before, after, entry.action_space, entry.action, _continuity(entry),
            settled=settled.tokens if settled is not None else None,
        ))
        if reuse is not None and settled is not None and settled.columns is not None:
            reuse.columns_admitted += reuse.host.remember_history(settled.tokens.history, settled.columns)
        before, previous = after, entry.after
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
    delivered: float | None = None


class OnlinePolicy:
    def __init__(
        self, model: ScenePolicy, *, wait_seconds: float = 0.002,
        work_limit: int = 65_536, maximum_in_flight: int = 16, preparation_workers: int = 2,
        history_cache_bytes: int = 64 * 1024 * 1024, scene_cache_bytes: int = 32 * 1024 * 1024,
        episode_preparation_cache_entries: int = 0, debug_validation: bool = False,
    ) -> None:
        self.model = model
        self.wait_seconds = wait_seconds
        self.work_limit = work_limit
        self.history_cache_bytes = history_cache_bytes
        self.debug_validation = debug_validation
        self._device = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-mlx")
        self._cpu = (
            ThreadPoolExecutor(max_workers=preparation_workers, thread_name_prefix="autospire-cpu")
            if preparation_workers else None
        )
        self._ready: asyncio.Queue[_Request | None] = asyncio.Queue(maximum_in_flight)
        self._in_flight = asyncio.Semaphore(maximum_in_flight)
        self._cache: dict[str, _PersistedReadout] = {}
        self._cache_bytes = 0
        self._episode_cache_entries = episode_preparation_cache_entries
        self._retained: OrderedDict[DecisionRef, _RetainedBoundary] = OrderedDict()
        self._reuse = Counter[str]()
        self._scene_entities = SceneEntityCache(scene_cache_bytes)
        self._worker: asyncio.Task[None] | None = None
        self._latencies: list[float] = []
        self._widths: Counter[int] = Counter()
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
                await self._ready.put(None)
                await self._worker
        finally:
            if self._cpu is not None:
                self._cpu.shutdown(cancel_futures=True)
            self._device.shutdown(cancel_futures=True)
            self._cache.clear()
            self._cache_bytes = 0
            self._retained.clear()
            self._scene_entities.clear()

    def _prepare(
        self, input: PolicyInput, previous: _PersistedReadout | None,
    ) -> _PolicyPreparation:
        if input.decision.actions is None:
            raise ValueError("Cannot sample a terminal decision")
        history = input.history
        cache = previous.cache if previous is not None else None
        if cache is not None and cache.count > len(history):
            cache = None
        entries = history.entries(cache.count if cache is not None else 0)
        indexed = None
        if previous is not None:
            boundary = entries[0].before if entries else input.decision.ref
            if previous.boundary is boundary:
                indexed = previous.indexed
            elif cache is not None:
                entries, cache = history.entries(0), None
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
                indexed.frame, after.frame, entry.action_space, entry.action, _continuity(entry),
            )
            columns = self.model.host.encoder.prepare(tokens.history)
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
            retained.append(_RetainedBoundary(indexed, decision=prepared))
        scene_tokens = len(prepared.scene.entities) + self.model.history.slots + self.model.backbone.action_slot_count
        scene_work = scene_tokens + scene_tokens * scene_tokens // 32
        history_work = sum(columns.count for columns in encoded)
        work = scene_work + history_work + len(prepared.roots)
        return _PolicyPreparation(prepared, encoded, cache, indexed, work, tuple(retained), built, reused)

    def _index(self, ref: DecisionRef, observation: JSONObject, scene: SceneRecords | None = None) -> _IndexedBoundary:
        frame = PolicyTransitionFrame(scene if scene is not None else SceneRecords.from_observation(observation))
        return _IndexedBoundary(ref, frame)

    async def choose(self, input: PolicyInput, seed: int) -> SampledAction:
        if self._worker is None:
            raise RuntimeError("OnlinePolicy must be open while sampling")
        started = perf_counter()
        await self._in_flight.acquire()
        handed_off = False
        try:
            loop = asyncio.get_running_loop()
            prior = self._cache.get(input.decision.ref.run_id)
            if prior is not None and prior.boundary.revision > input.decision.ref.revision:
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
            self._preparation_seconds += perf_counter() - started
            self._reuse["online_indexes_built"] += prepared.indexes_built
            self._reuse["online_indexes_reused"] += prepared.indexes_reused
            task = _Request(
                prepared.decision, prepared.history, prepared.cache, input.decision.ref, seed, loop.create_future(),
                started, loop.time(), prepared.indexed, prepared.retained, prepared.work,
            )
            await self._ready.put(task)
            handed_off = True
            result = task.result
            del prior, prepared, task
            if self._cpu is not None:
                del work
            return await result
        finally:
            if not handed_off:
                self._in_flight.release()

    async def __call__(self, input: PolicyInput, seed: int) -> tuple[CompleteAction, float]:
        sample = await self.choose(input, seed)
        return sample.action, sample.log_probability

    def _release_requests(self, requests: list[_Request]) -> None:
        for _ in requests:
            self._in_flight.release()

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
            if model.configuration.history_architecture == "gru":
                updated = model.history.extend_recurrent_caches([prefix for _, prefix in updates])
            else:
                updated = [model.history.extend_cache(prefix.cache, prefix.steps) for _, prefix in updates]
            for (index, _), result in zip(updates, updated, strict=True):
                caches[index] = result
        readouts = [cache.latest if cache is not None else model.history.empty_history(model.compute_dtype)
                    for cache in caches]
        self._scene_entities.sample(
            model, [item.decision for item in batch], readouts, [item.seed for item in batch],
            on_sample=lambda index, action: publish(index, action, caches[index]),
            timings=self._device_timings, started=started,
        )

    def finish(self, run_id: str) -> None:
        previous = self._cache.pop(run_id, None)
        if previous is not None and previous.cache is not None:
            self._cache_bytes -= previous.cache.bytes

    @contextmanager
    def episode_preparation(self, run_id: str) -> Iterator[EpisodePreparation]:
        boundaries = {ref: self._retained.pop(ref) for ref in tuple(self._retained) if ref.run_id == run_id}
        reuse = EpisodePreparation(boundaries, self.model.host)
        try:
            yield reuse
        finally:
            boundaries.clear()
            self._reuse["episode_indexes_reused"] += reuse.indexes_reused
            self._reuse["episode_histories_reused"] += reuse.histories_reused
            self._reuse["episode_history_columns_admitted"] += reuse.columns_admitted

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
        if previous is not None and previous.boundary.revision > task.boundary.revision:
            raise ValueError("Policy result is older than the slot's cached revision")
        previous_bytes = previous.cache.bytes if previous is not None and previous.cache is not None else 0
        current_bytes = cache.bytes if cache is not None else 0
        if self._cache_bytes - previous_bytes + current_bytes > self.history_cache_bytes:
            raise PolicyResourceError("Online history state exceeds its budget; increase onlineHistoryCacheMiB")
        self.finish(run_id)
        self._cache_bytes += current_bytes
        self._cache[run_id] = _PersistedReadout(cache, task.boundary, task.indexed)
        self._retain(task.retained)

    def _complete(self, request: _Request, action: SampledAction, cache: CausalCache | None) -> None:
        if request.result.done():
            return
        try:
            self._remember(request, cache)
        except (PolicyResourceError, ValueError) as error:
            request.result.set_exception(type(error)(str(error)))
        else:
            request.delivered = perf_counter()
            self._latencies.append((request.delivered - request.enqueued) * 1_000)
            request.result.set_result(action)

    async def _execute_batch(self, batch: list[_Request]) -> None:
        loop = asyncio.get_running_loop()
        started = perf_counter()
        batch_time = loop.time()
        ages = [batch_time - item.ready for item in batch]
        self._queue_seconds += sum(ages)
        self._queue_ages.extend(ages)

        def evaluate() -> tuple[float, tuple[_Request, SampledAction, CausalCache | None]]:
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

            self._evaluate(batch, publish)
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
            self._release_requests(batch)
        self._service_seconds += perf_counter() - started
        self._widths[len(batch)] += 1

    async def _serve(self) -> None:
        loop = asyncio.get_running_loop()
        carry: _Request | None = None
        while True:
            first = carry if carry is not None else await self._ready.get()
            carry = None
            if first is None:
                return
            if first.result.cancelled():
                self._release_requests([first])
                del first
                continue
            batch = [first]
            work = first.work
            deadline = first.ready + self.wait_seconds
            finished = False
            while work < self.work_limit:
                try:
                    if not self._ready.empty():
                        pending = self._ready.get_nowait()
                    elif loop.time() < deadline:
                        async with asyncio.timeout_at(deadline):
                            pending = await self._ready.get()
                    else:
                        break
                except TimeoutError:
                    break
                if pending is None:
                    finished = True
                    break
                if pending.result.cancelled():
                    self._release_requests([pending])
                    continue
                if pending.work + work > self.work_limit:
                    carry = pending
                    break
                batch.append(pending)
                work += pending.work
            ready, discarded = [], []
            for item in batch:
                (discarded if item.result.cancelled() else ready).append(item)
            batch = ready
            if discarded:
                self._release_requests(discarded)
                discarded.clear()
            if batch:
                await self._execute_batch(batch)
                batch.clear()
            del first, item
            pending = None
            if finished:
                return

    def metrics(self) -> JSONObject:
        latencies = sorted(self._latencies)
        index = max(0, (len(latencies) * 95 + 99) // 100 - 1)
        queue_ages = sorted(self._queue_ages)
        queue_index = max(0, (len(queue_ages) * 95 + 99) // 100 - 1)
        return {
            "batch_widths": {str(width): count for width, count in self._widths.items()},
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

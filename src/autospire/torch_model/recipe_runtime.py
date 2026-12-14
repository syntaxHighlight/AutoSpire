"""Batch ready recipe decisions on a single device thread."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Self

import torch

from autospire.config import ModelConfig
from autospire.engine.native_batch import ready_queue
from autospire.engine.transport import EngineError
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
)
from autospire.representation.symbols import CATEGORIES, OPERATIONS, RELATIONS, ROLES
from kernels.torch_device import DeviceExecutor, default_device

from .actor_graph import ActorGraphs, StaticRoot
from .history import CausalCache
from .recipe_policy import (
    PreparedPrefixes,
    PreparedRootBatch,
    RecipePolicy,
    RecipePolicyDecision,
    RecipePrefixRequest,
    split_rng_key,
)

if TYPE_CHECKING:
    from autospire.engine.session import RecipeChoicePrefix
    from autospire.representation.scene_layout import SceneLayout
    from autospire.rollouts.recipe_collection import PreparedRoot, RecipePrefixPublisher

    from .visible_round import VisibleRound

type BatchItem = tuple[
    str, DecisionRecipes, Sequence[RecipeStep], int,
    Callable[[tuple[int, ...], int | None], RecipeChoicePrefix], str,
]
type Choice = tuple[int, RecipeSelection, float, PreparedRecipeDecision]


def recipe_policy(
    table_size: int, config: ModelConfig, *, critic_move_count: int = 0,
    device: torch.device | str | None = None,
) -> RecipePolicy:
    target_device = default_device() if device is None else torch.device(device)
    model = RecipePolicy(
        table_size, config.width, operations=OPERATIONS, roles=ROLES, categories=CATEGORIES,
        relation_kinds=RELATIONS, compute_dtype=config.precision, heads=config.heads, schedule=config.scene_schedule,
        history_slots=config.history_slots, history_layers=config.history_layers, feed_forward=config.feed_forward_width,
        critic=config.critic, critic_move_count=critic_move_count,
        character_experts=config.character_experts,
        embedding_width=config.embedding_width, embedding_precision=config.embedding_precision,
        embedding_normalization=config.embedding_normalization, history_width=config.history_width,
        history_heads=config.history_heads, noncombat_map_depth=config.noncombat_map_depth,
        logit_softcap=config.logit_softcap,
    ).to(target_device)
    model.configuration = config
    return model


@dataclass(frozen=True, slots=True)
class _PendingRoot:
    decision: DecisionRecipes
    history: CausalCache | None
    unsettled: tuple[RecipeStep, ...]
    layout: SceneLayout | None
    character: str | None


@dataclass(frozen=True, slots=True)
class _RootInputs:
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    unsettled: tuple[RecipeStep, ...]
    slot: int | None = None


@dataclass(frozen=True, slots=True)
class _PrefixInputs:
    state: RecipePolicyDecision
    ordinal: int
    prefix: RecipeChoicePrefix


@dataclass(slots=True)
class _Request:
    inputs: _PendingRoot | _RootInputs | _PrefixInputs
    key: int
    work: int
    queued: float
    result: asyncio.Future[_Draw]


@dataclass(frozen=True, slots=True)
class _Draw:
    token: RecipeChoiceToken
    logp: float
    next_key: int
    state: RecipePolicyDecision


def _timed[Result, *Args](work: Callable[[*Args], Result], *args: *Args) -> tuple[Result, float]:
    started = perf_counter()
    result = work(*args)
    return result, perf_counter() - started


@dataclass(slots=True)
class _PreparedBatch:
    roots: list[tuple[int, _RootInputs, int, int]]
    prefixes: list[tuple[int, int, RecipePrefixRequest]]
    root_plan: PreparedRootBatch | None
    prefix_plan: PreparedPrefixes | None
    root_seconds: float
    prefix_error: EngineError | RecipeError | None = None
    static: StaticRoot | None = None


@dataclass(slots=True)
class _Job[T]:
    batch: list[_Request]
    started: float
    future: asyncio.Future[tuple[T, float]]


def _rolling_time(previous: float, elapsed: float) -> float:
    return 0.875 * previous + 0.125 * elapsed if previous else elapsed


class RecipeActor:
    """Worker threads prepare numeric batches while a single device thread executes PyTorch inference."""

    def __init__(
        self, model: RecipePolicy | Callable[[], RecipePolicy], *, width: int, wait_seconds: float, work_limit: int,
        concurrency: int | None = None,
    ) -> None:
        self.visible_round: VisibleRound | None = None
        self.graphs: ActorGraphs | None = None
        self._concurrency = concurrency
        self._slots: dict[str, int] = {}
        self._free = list(reversed(range(concurrency or 0)))
        self._model_source = model
        self.model: RecipePolicy
        self._restore_uncached = False
        self._width = width
        self._producers = width
        self._wait_seconds = wait_seconds
        self._work_limit = work_limit
        device = next(model.parameters()).device if isinstance(model, RecipePolicy) else default_device()
        self._executor = DeviceExecutor("autospire-torch", device, priority=-1)
        prepare_workers = host_workers().prepare
        self._prepare_executor = ThreadPoolExecutor(max_workers=prepare_workers, thread_name_prefix="autospire-prepare")
        self._ready = ready_queue()
        self._pending: dict[int, _Request] = {}
        self._wake = asyncio.Event()
        self._stopping = False
        self._histories: dict[str, tuple[int, CausalCache | None]] = {}
        self._batches: Counter[int] = Counter()
        self._triggers: Counter[str] = Counter()
        self._sample_time = self._pack_time = 0.0
        self.reset_metrics()
        self._task: asyncio.Task[None]

    async def __aenter__(self) -> Self:
        try:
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
                self.graphs = await self.run(lambda: ActorGraphs(self.model, concurrency))
        except BaseException:
            try:
                self._executor.shutdown()
            finally:
                self._prepare_executor.shutdown()
            raise
        self._task = asyncio.create_task(self._schedule())
        return self

    async def __aexit__(
        self, _kind: type[BaseException] | None, _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self._stopping = True
        self._wake.set()
        try:
            try:
                await self._task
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
        publish_prefix: RecipePrefixPublisher, *, character: str | None = None, prepared: PreparedRoot | None = None,
    ) -> Choice:
        root = await self._enqueue_root(run_id, decision, steps, seed, character, prepared)
        return await self._complete_choice(run_id, len(steps), root, publish_prefix)

    async def _complete_choice(
        self, run_id: str, position: int, root: _Draw, publish_prefix: RecipePrefixPublisher,
    ) -> Choice:
        ordinal, probability, state = root.token, root.logp, root.state
        assert isinstance(ordinal, int)
        selection: RecipeSelection = None
        if state.choices[ordinal] is not None:
            key = root.next_key
            prefix = await publish_prefix(ordinal, (), None)
            while True:
                if len(prefix.legal) == 1:
                    # Preserve the draw stream and the native publication trace.
                    self._forced_prefixes += 1
                    key, _ = split_rng_key(key)
                    token = prefix.legal[0]
                else:
                    draw = await self._draw(_PrefixInputs(state, ordinal, prefix), key, 1)
                    probability += draw.logp
                    key, token = draw.next_key, draw.token
                if token == "submit":
                    selection = prefix.selection
                    break
                if token == "cancel":
                    break
                prefix = await publish_prefix(ordinal, prefix.selection, token)
        self._histories[run_id] = position, state.history
        return ordinal, selection, probability, state.prepared

    @property
    def batch_width(self) -> int:
        return self._width

    @property
    def batch_wait_seconds(self) -> float:
        return self._wait_seconds

    def _enqueue_root(
        self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        character: str | None, prepared: PreparedRoot | None = None, *, slot: int | None = None,
    ) -> asyncio.Future[_Draw]:
        position, history = self._histories.get(run_id, (0, None))
        unsettled = tuple(steps[position:])
        if prepared is None:
            cached_layout = steps[-1].after_scene if steps and steps[-1].after is decision else None
            inputs = _PendingRoot(decision, history, unsettled, cached_layout, character)
        else:
            root_decision, elapsed = prepared
            self._root_service += elapsed
            inputs = _RootInputs(root_decision, history, unsettled, slot)
        # Estimate from column lengths without materializing the visible scene on the event loop.
        entities = decision.entities
        work = entities.row_count + sum(part.indices.size for part in entities.parts) + 2 * len(decision.relations)
        return self._enqueue(inputs, seed, work)

    async def _native_choice(self, item: BatchItem, root: _Draw) -> Choice | str:
        name, _, steps, _, publish, _ = item

        async def prefix(_ordinal: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
            publishing = asyncio.get_running_loop().run_in_executor(self._prepare_executor, publish, picks, target)
            try:
                return await asyncio.shield(publishing)
            except asyncio.CancelledError:
                # Never release a native slot while a worker still uses it.
                while not publishing.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.shield(publishing)
                publishing.result()
                raise

        try:
            return await self._complete_choice(name, len(steps), root, prefix)
        except (EngineError, RecipeError) as error:
            return str(error)

    async def sample_batch(
        self, items: Sequence[BatchItem], prepared_roots: Sequence[PreparedRoot] | None = None, *,
        submit: Callable[[list[tuple[int, Choice | str]]], None] | None = None,
    ) -> list[Choice | str]:
        """Return roots in device completion waves and each multi-pick as soon as it finishes."""
        loop = asyncio.get_running_loop()
        roots: dict[asyncio.Future[_Draw], int] = {}
        for i, (name, decision, steps, seed, _, character) in enumerate(items):
            try:
                prepared = prepared_roots[i] if prepared_roots is not None else None
                slot = None
                # Only the native rollout owns resident slots. Standalone
                # evaluation may alternate pending and precompiled decisions.
                if self.graphs is not None and prepared is not None:
                    if name not in self._slots:
                        self._slots[name] = self._free.pop()
                    slot = self._slots[name]
                future = self._enqueue_root(name, decision, steps, seed, character, prepared, slot=slot)
            except (EngineError, RecipeError) as error:
                future = loop.create_future()
                future.set_exception(error)
            roots[future] = i

        choices: dict[int, Choice | str] = {}

        async def complete(i: int, root: _Draw) -> None:
            choice = await self._native_choice(items[i], root)
            choices[i] = choice
            if submit is not None:
                submit([(i, choice)])

        # A settlement batch can straddle several device batches. Don't make an
        # earlier wave wait for the last root, or for any multi-pick continuation.
        prefixes: list[asyncio.Task[None]] = []
        try:
            while roots:
                await asyncio.wait(roots, return_when=asyncio.FIRST_COMPLETED)
                ready = []
                for future in [f for f in roots if f.done()]:
                    i = roots.pop(future)
                    try:
                        root = future.result()
                    except (EngineError, RecipeError) as error:
                        choices[i] = str(error)
                    else:
                        ordinal = root.token
                        assert isinstance(ordinal, int)
                        if root.state.choices[ordinal] is not None:
                            prefixes.append(asyncio.create_task(complete(i, root)))
                            continue
                        name, _, steps, *_ = items[i]
                        self._histories[name] = len(steps), root.state.history
                        choices[i] = ordinal, None, root.logp, root.state.prepared
                    ready.append((i, choices[i]))
                if ready and submit is not None:
                    submit(ready)
            if prefixes:
                await asyncio.gather(*prefixes)
        finally:
            for future in roots:
                if not future.cancelled() and not future.cancel():
                    future.exception()
            if any(not task.done() for task in prefixes):
                for task in prefixes:
                    task.cancel()
                await asyncio.gather(*prefixes, return_exceptions=True)
        return [choices[i] for i in range(len(items))]

    async def _draw(self, inputs: _PendingRoot | _RootInputs | _PrefixInputs, key: int, work: int) -> _Draw:
        return await self._enqueue(inputs, key, work)

    def _enqueue(
        self, inputs: _PendingRoot | _RootInputs | _PrefixInputs, key: int, work: int,
    ) -> asyncio.Future[_Draw]:
        task = _Request(inputs, key, work, perf_counter(), asyncio.get_running_loop().create_future())
        self._pending[id(task)] = task
        self._peak_ready = max(self._peak_ready, len(self._pending))
        if self._ready is not None:
            self._ready.push(id(task), work, task.queued)
        self._wake.set()
        return task.result

    def finish(self, run_id: str) -> None:
        self._histories.pop(run_id, None)
        self.release_slot(run_id)

    def release_slot(self, run_id: str) -> None:
        slot = self._slots.pop(run_id, None)
        if slot is not None:
            assert self.graphs is not None
            # The device executor serializes reset before any reuse, including
            # a retry with the same run_id. Never mutate CUDA state on asyncio.
            self._executor.submit(self.graphs.pool.reset, slot)
            self._free.append(slot)

    def metrics(self) -> JSONObject:
        """Host clock totals may overlap. Worker service excludes executor queueing.

        Root service includes settlement callbacks and in-batch fallback.
        Only fallback is also included in batch (settled) service and wait.
        The host aggregate includes batch dispatch wait. Device service
        spans sample dispatch through host readback, including scheduling. Neither
        sample timing isolates GPU execution.
        """
        requests = sum(width * count for width, count in self._batches.items())
        return {
            "prefix_requests": self._prefix_requests + self._forced_prefixes,
            "forced_prefixes": self._forced_prefixes,
            "batches": self._batches.total(), "requests": requests,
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

    def reset_metrics(self) -> None:
        self._batches.clear()
        self._triggers.clear()
        self._peak_ready = len(self._pending)
        self._prefix_requests = self._forced_prefixes = 0
        self._root_service = self._settled_service = self._sample_service = 0.0
        self._settled_overlap = 0.0
        self._settled_await = self._wait_total = self._device_total = 0.0

    def set_width(self, width: int) -> None:
        self._width = width
        self.set_producers(width)

    def set_producers(self, producers: int) -> None:
        self._producers = producers
        self._wake.set()

    def _prepare_batch(self, batch: Sequence[_Request]) -> _PreparedBatch:
        root_seconds = 0.0
        roots = []
        prefixes: list[tuple[int, int, RecipePrefixRequest]] = []
        active = []
        lengths = []
        flat_steps: list[RecipeStep] = []
        for index, item in enumerate(batch):
            inputs = item.inputs
            if isinstance(inputs, _PendingRoot):
                prepared, elapsed = self.prepare_root(inputs.decision, inputs.layout, inputs.character)
                inputs = _RootInputs(prepared, inputs.history, inputs.unsettled)
                root_seconds += elapsed
            next_key, draw = split_rng_key(item.key)
            if isinstance(inputs, _RootInputs):
                if inputs.unsettled:
                    active.append(len(roots))
                    lengths.append(len(inputs.unsettled))
                    flat_steps.extend(inputs.unsettled)
                roots.append((index, inputs, next_key, draw))
            else:
                prefix = inputs.prefix
                prefixes.append((index, next_key, (inputs.state, inputs.ordinal, prefix.selection, prefix.legal, draw)))
        root_plan = prefix_plan = static = None
        if roots:
            settled = (active, lengths, self.model.prepare_settled_steps(flat_steps)) if active else None
            resident = roots[0][1].slot is not None
            root_plan = self.model.prepare_root_batch(
                [item.prepared for _, item, _, _ in roots], [draw for _, _, _, draw in roots], settled,
                resident=resident,
            )
            if resident:
                assert self.graphs is not None
                slots = [item.slot for _, item, _, _ in roots if item.slot is not None]
                assert len(slots) == len(roots)
                static = self.graphs.prepare(root_plan, slots)
                if static is None:
                    # Keep capacity misses on the packing worker too.
                    root_plan = replace(root_plan, entities=root_plan.packed_entities())
        if prefixes:
            try:
                prefix_plan = self.model.prepare_prefixes([request for _, _, request in prefixes])
            except (EngineError, RecipeError) as error:
                if not roots:
                    raise
                # Keep the valid root plan. Fail the prefix rows after root readback.
                return _PreparedBatch(roots, prefixes, root_plan, None, root_seconds, error, static)
        return _PreparedBatch(roots, prefixes, root_plan, prefix_plan, root_seconds, static=static)

    @staticmethod
    def _publish_roots(rows: list[tuple[_Request, _Draw]]) -> None:
        for item, draw in rows:
            if not item.result.done():
                item.result.set_result(draw)

    @torch.inference_mode()
    def _sample(
        self, batch: Sequence[_Request], prepared: _PreparedBatch,
        *, mark: Callable[[str], None] | None = None,
    ) -> list[_Draw]:
        roots, prefixes, packed = prepared.roots, prepared.prefixes, prepared.root_plan
        results: dict[int, _Draw] = {}
        if roots:
            assert packed is not None
            items = tuple(item.prepared for _, item, _, _ in roots)
            samples = None
            if prepared.static is not None:
                assert self.graphs is not None
                samples = self.graphs.sample(prepared.static, packed, items, self.visible_round)
            if samples is not None:
                if mark is not None:
                    mark("whole_actor")
                for (index, _, next_key, _), (ordinal, logp, state) in zip(roots, samples, strict=True):
                    results[index] = _Draw(ordinal, logp, next_key, state)
            else:
                raw_histories = tuple(item.history for _, item, _, _ in roots)
                packed = packed.bind(self.model.device)
                readouts = None
                if roots[0][1].slot is not None:
                    assert self.graphs is not None
                    pool = self.graphs.pool
                    slots = torch.tensor([item.slot for _, item, _, _ in roots], device=self.model.device, dtype=torch.int32)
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
                    decisions, tuple(draw for _, _, _, draw in roots), prepared=packed.sampling,
                )
                if mark is not None:
                    mark("root_sample")
                # One device fence. Float32 represents every integer through 2**24.
                if ordinals_arr.device.type != "cpu" and all(len(d.choices) <= 2**24 for d in decisions):
                    ordinal_values, logp_values = torch.stack((ordinals_arr.float(), root_logps)).cpu().tolist()
                else:
                    ordinal_values = ordinals_arr.cpu().tolist()
                    logp_values = root_logps.cpu().tolist()
                if mark is not None:
                    mark("root_readback")
                for (index, _, next_key, _), ordinal_val, logp_val, state in zip(
                    roots, ordinal_values, logp_values, decisions, strict=True,
                ):
                    results[index] = _Draw(int(ordinal_val), float(logp_val), next_key, state)
        if prefixes:
            if roots:
                # Queue the materialized roots before the device job's completion
                # callback. Delivery (including failure) skips resolved requests.
                rows = [(batch[i], draw) for i, draw in results.items()]
                rows[0][0].result.get_loop().call_soon_threadsafe(self._publish_roots, rows)
            if prepared.prefix_error is not None:
                raise prepared.prefix_error
            prefix_samples = self.model.sample_prefixes(
                tuple(request for _, _, request in prefixes), prepared=prepared.prefix_plan,
            )
            if mark is not None:
                mark("prefix_sample_with_probability_readback")
            prefix_logps = torch.stack([logp for _, logp in prefix_samples]).cpu().tolist()
            if mark is not None:
                mark("prefix_logp_readback")
            for (index, next_key, request), (token, _), logp_val in zip(prefixes, prefix_samples, prefix_logps, strict=True):
                results[index] = _Draw(token, float(logp_val), next_key, request[0])
        return [results[index] for index in range(len(batch))]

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
            if not item.result.done():
                item.result.set_exception(error)

    def _deliver(self, job: _Job[list[_Draw]]) -> None:
        try:
            results, service = job.future.result()
            self._sample_service += service
            self._sample_time = _rolling_time(self._sample_time, service)
            for item, result in zip(job.batch, results, strict=True):
                if not item.result.done():
                    item.result.set_result(result)
        except Exception as error:  # noqa: BLE001 - Propagate device failures to the originating requests.
            self._fail_batch(job.batch, error)

    def _submit[T, *Args](
        self, executor: ThreadPoolExecutor, batch: list[_Request], work: Callable[[list[_Request], *Args], T], *args: *Args,
    ) -> _Job[T]:
        started = perf_counter()
        future = asyncio.get_running_loop().run_in_executor(executor, _timed, work, batch, *args)
        future.add_done_callback(lambda _: self._wake.set())
        return _Job(batch, started, future)

    async def _schedule(self) -> None:
        # At most one device job and one prepared or preparing batch. Neither
        # slow packing nor an empty input queue may delay a completed reply.
        sampling: _Job[list[_Draw]] | None = None
        packing: _Job[_PreparedBatch] | None = None
        ready: tuple[list[_Request], _PreparedBatch] | None = None
        # One packing/ready slot. Count its trigger only if dispatched to the device.
        trigger = ""
        while self._pending or sampling or packing or ready or not self._stopping:
            self._wake.clear()
            now = perf_counter()
            completed = sampling if sampling and sampling.future.done() else None
            if packing and sampling and (completed or packing.future.done()):
                self._settled_overlap += now - max(sampling.started, packing.started)
            if completed:
                self._device_total += now - completed.started
                sampling = None
            if packing and packing.future.done():
                try:
                    packed, service = packing.future.result()
                    self._root_service += packed.root_seconds
                    self._settled_service += service
                    self._pack_time = _rolling_time(self._pack_time, service)
                    self._settled_await += now - packing.started
                    ready = packing.batch, packed
                    del packed
                except Exception as error:  # noqa: BLE001 - Only this batch failed to pack.
                    self._fail_batch(packing.batch, error)
                packing = None
            if ready and not sampling:
                batch, packed = ready
                ready = None
                # Row positions are fixed once packed. Mask partial cancellations at delivery.
                if not all(item.result.cancelled() for item in batch):
                    self._batches[len(batch)] += 1
                    self._triggers[trigger] += 1
                    self._prefix_requests += sum(isinstance(item.inputs, _PrefixInputs) for item in batch)
                    sampling = self._submit(self._executor, batch, self._sample, packed)
                del batch, packed
            if completed:
                # Submit the next device call before waking any previous producers.
                self._deliver(completed)
                del completed
            if packing or ready or not self._pending:
                if not (self._stopping and not (packing or ready or sampling)):
                    await self._wake.wait()
                continue

            first = next(iter(self._pending.values()))
            width = max(1, min(self._width, self._producers))
            trigger = "wait_timeout"
            deadline = first.queued + self._wait_seconds
            if sampling:
                # A nearly exhausted producer pool can leave just one or two
                # free slots while a wide batch runs. Wait for more work or
                # device completion instead of reserving the packer for them.
                if not self._stopping and len(self._pending) * 2 < width and width >= 8:
                    await self._wake.wait()
                    continue
                available = self._producers - len(sampling.batch)
                if available > 0:
                    width = min(width, available)
                near_full = len(self._pending) * 4 >= width * 3
                if self._executor.stream is not None and self._wait_seconds:
                    # A narrow queue gets its normal wait even if the estimated
                    # overlap window is closing. A busy device can hide a longer wait.
                    refill = self._sample_time - self._pack_time - 0.0005
                    overlap_end = sampling.started + refill
                    if refill > 0 and (near_full or overlap_end > deadline):
                        deadline = overlap_end
                        trigger = "refill_deadline"
                elif near_full:
                    deadline = now
                    trigger = "refill_deadline"
            del first
            remaining = deadline - perf_counter()
            cutoff = float("inf") if self._stopping or remaining <= 0 else float("-inf")
            ids = self._take(width, cutoff)
            if not ids:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), remaining)
                continue
            packing, trigger = self._pack_pending(ids, width, trigger)

    def _pack_pending(self, ids: list[int], width: int, trigger: str) -> tuple[_Job[_PreparedBatch] | None, str]:
        # Keep request references local so an idle scheduler cannot retain a past round's arena.
        batch = [self._pending.pop(key) for key in ids]
        if len(batch) == width:
            trigger = "full_width"
        elif self._pending or sum(item.work for item in batch) >= self._work_limit:
            trigger = "work_limit"
        active = [item for item in batch if not item.result.cancelled()]
        if len(active) != len(batch):
            # A cancelled row may have triggered the width or work limit.
            # Retry the surviving FIFO against both limits and its own deadline.
            self._pending = {id(item): item for item in active} | self._pending
            if self._ready is not None:
                self._ready = ready_queue()
                if self._ready is not None:
                    for key, request in self._pending.items():
                        self._ready.push(key, request.work, request.queued)
            return None, trigger
        self._wait_total += sum(perf_counter() - item.queued for item in active)
        return self._submit(self._prepare_executor, active, self._prepare_batch), trigger

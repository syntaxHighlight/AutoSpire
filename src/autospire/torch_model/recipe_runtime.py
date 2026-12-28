"""Double-buffer native rollout batch replays on one device thread with async Critic valuation."""

from __future__ import annotations

import asyncio
import threading
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from time import perf_counter
from types import TracebackType
from typing import Any, Self

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.config import ModelConfig
from autospire.engine.native import load_native_extension
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_schema import OPERATIONS, ROLES
from kernels.torch_device import DeviceExecutor, default_device

from .actor_graph import ActorGraphs, InFlight, StaticRoot
from .recipe_policy import RecipePolicy
from .sampling_policy import SamplingPolicy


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
        scene_experts=config.scene_experts,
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
        scene_experts=config.scene_experts,
        noncombat_map_depth=config.noncombat_map_depth,
        logit_softcap=config.logit_softcap,
        numeric_symbol_ids=numeric_symbol_ids,
    ).to(default_device() if device is None else device)
    model.configuration = config
    return model


def _timed[Result, *Args](work: Callable[[*Args], Result], *args: *Args) -> tuple[Result, float]:
    started = perf_counter()
    result = work(*args)
    return result, perf_counter() - started


_MIN_HOST_RING_SLOTS = 4
_DEFAULT_MIN_BATCH = 48
_REPLAY_DEPTH = 2
_DEFAULT_CRITIC_FLUSH_BATCHES = 32
_DEFAULT_CRITIC_FLUSH_STEPS = 2048
_MAX_INFLIGHT_CRITIC_FLUSHES = 4


class RecipeActor:
    """Drive Rust native rollout batches on a dedicated device thread with 2-deep CUDA graph overlap."""

    def __init__(
        self, model: SamplingPolicy | Callable[[], SamplingPolicy], *, width: int, wait_seconds: float, work_limit: int,
        concurrency: int | None = None, min_batch: int | None = None, greedy: bool = False,
        record_critic_values: bool = False,
        critic_flush_batches: int = _DEFAULT_CRITIC_FLUSH_BATCHES,
        critic_flush_steps: int = _DEFAULT_CRITIC_FLUSH_STEPS,
    ) -> None:
        self.record_critic_values: bool = bool(record_critic_values)
        self._critic_flush_batches = max(1, int(critic_flush_batches))
        self._critic_flush_steps = max(1, int(critic_flush_steps))
        self._critic_lock = threading.Lock()
        self._critic_pending: list[tuple[Any, torch.Tensor, torch.cuda.Event | None]] = []
        self._critic_pending_steps = 0
        self._critic_inflight: deque[Future[tuple[list[int], NDArray[np.float32], float]]] = deque()
        self._critic_values: dict[int, NDArray[np.float32]] = {}
        self._critic_executor: DeviceExecutor | None = None
        self.graphs: ActorGraphs | None = None
        self._concurrency = concurrency
        self._greedy = greedy
        self._model_source = model
        self.model: SamplingPolicy
        self._restore_uncached = False
        self._width = width
        self._min_batch = max(1, _DEFAULT_MIN_BATCH if min_batch is None else min_batch)
        self._wait_seconds = wait_seconds
        self._work_limit = work_limit
        device = model.device if isinstance(model, SamplingPolicy) else default_device()
        self._executor = DeviceExecutor("autospire-torch", device, priority=-1)
        self._prepare_workers = host_workers().prepare
        self._prepare_executor: ThreadPoolExecutor | None = None
        self._lock = threading.RLock()
        self._batches: Counter[int] = Counter()
        self._triggers: Counter[str] = Counter()
        self._graph_replays: Counter[str] = Counter()
        self._graph_rows: Counter[str] = Counter()
        self._graph_capacity: Counter[str] = Counter()
        self.reset_metrics()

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
                # Size the host ring for concurrent CPU preparation plus the 2-deep replay pipeline.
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
        return self

    async def __aexit__(
        self, _kind: type[BaseException] | None, _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        try:
            try:
                await asyncio.to_thread(self.stop_critic_recording)
            finally:
                if self._restore_uncached:
                    await self.run(self.model.disable_frozen_cache)
                elif not isinstance(self._model_source, SamplingPolicy):
                    # Owned model: queue cleanup behind any cancelled executor work.
                    await self.run(self.model.scene.clear_cuda_graphs)
        finally:
            try:
                if self._critic_executor is not None:
                    self._critic_executor.shutdown()
                    self._critic_executor = None
            finally:
                try:
                    self._executor.shutdown()
                finally:
                    if self._prepare_executor is not None:
                        self._prepare_executor.shutdown()
                        self._prepare_executor = None

    async def run[Result](self, work: Callable[[], Result]) -> Result:
        return await asyncio.get_running_loop().run_in_executor(self._executor, work)

    @property
    def batch_width(self) -> int:
        return self._width

    @property
    def greedy(self) -> bool:
        return self._greedy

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
            "maximum_batch_width": max(self._batches, default=0),
            "sample_service_ms": self._sample_service * 1000,
            "host_prepare_service_ms": self._native_prepare * 1000,
            "native_take_ms": self._native_take * 1000 if native else None,
            "native_wait_ms": self._native_wait * 1000 if native else None,
            "native_submit_ms": self._native_submit * 1000 if native else None,
            "sampling_critic_batches": self._sampling_critic_batches,
            "sampling_critic_steps": self._sampling_critic_steps,
            "sampling_critic_service_ms": self._sampling_critic_service * 1000,
        }

    def _reset_metrics_locked(self) -> None:
        self._batches.clear()
        self._triggers.clear()
        self._graph_replays.clear()
        self._graph_rows.clear()
        self._graph_capacity.clear()
        self._native_driven = False
        self._native_take = self._native_prepare = self._native_wait = self._native_submit = 0.0
        self._sample_service = 0.0
        self._sampling_critic_batches = 0
        self._sampling_critic_steps = 0
        self._sampling_critic_service = 0.0
        self._resident_eager_batches = 0

    def metrics(self) -> JSONObject:
        """Host clock totals may overlap. Worker service excludes executor queueing."""
        with self._lock:
            return self._metrics_locked()

    def reset_metrics(self) -> None:
        with self._lock:
            self._reset_metrics_locked()

    def set_width(self, width: int) -> None:
        with self._lock:
            self._width = width

    def set_greedy(self, greedy: bool) -> None:
        with self._lock:
            self._greedy = bool(greedy)

    def _ensure_prepare_executor(self) -> ThreadPoolExecutor:
        if self._prepare_executor is None:
            self._prepare_executor = ThreadPoolExecutor(
                max_workers=self._prepare_workers, thread_name_prefix="autospire-prepare",
            )
        return self._prepare_executor

    def begin_critic_recording(self) -> None:
        """Enable sampling-time async batched Critic valuation on a dedicated CUDA stream."""
        if not isinstance(self.model, RecipePolicy):
            raise RuntimeError(
                f"Sampling-time Critic valuation requires a RecipePolicy actor, got {type(self.model).__name__}",
            )
        self.stop_critic_recording()
        if self.model.device.type == "cuda":
            if self._critic_executor is None:
                self._critic_executor = DeviceExecutor("autospire-critic", self.model.device, priority=0)
            weights_ready = self._executor.submit(lambda: torch.cuda.current_stream().record_event()).result()
            self._critic_executor.submit(lambda: torch.cuda.current_stream().wait_event(weights_ready))
        self.record_critic_values = True

    def stop_critic_recording(self) -> None:
        """Disable sampling-time Critic valuation and drop any pending buffers."""
        self.record_critic_values = False
        with self._critic_lock:
            self._critic_pending.clear()
            self._critic_pending_steps = 0
            inflight = list(self._critic_inflight)
            self._critic_inflight.clear()
            self._critic_values.clear()
        for fut in inflight:
            fut.cancel()
            with suppress(BaseException):
                fut.result()

    def _harvest_critic_future(
        self, future: Future[tuple[list[int], NDArray[np.float32], float]],
    ) -> None:
        visible_keys, q_probs, service = future.result()
        with self._critic_lock:
            for idx, key in enumerate(visible_keys):
                self._critic_values[key] = q_probs[idx]
        with self._lock:
            self._sampling_critic_batches += 1
            self._sampling_critic_steps += len(visible_keys)
            self._sampling_critic_service += service

    def _pack_and_eval_critic_batch(
        self, items: list[tuple[Any, torch.Tensor, torch.cuda.Event | None]],
    ) -> tuple[list[int], NDArray[np.float32], float]:
        model = self.model
        if not isinstance(model, RecipePolicy):
            raise RuntimeError(
                f"Sampling-time Critic valuation requires a RecipePolicy actor, got {type(model).__name__}",
            )
        batches: list[Any] = []
        ctx_tensors: list[torch.Tensor] = []
        ctx_events: list[torch.cuda.Event | None] = []
        output_spans: list[tuple[int, int]] = []
        visible_keys: list[int] = []
        characters: list[str] = []
        scene_kinds: list[int] = []
        cursor = 0
        for batch_obj, ctx, ctx_ready in items:
            batches.append(batch_obj)
            ctx_tensors.append(ctx)
            ctx_events.append(ctx_ready)
            t_counts = batch_obj.token_counts
            batch_rows = 0
            for tc in t_counts:
                seg_len = 1 + int(tc)
                output_spans.append((cursor, cursor + seg_len))
                cursor += seg_len
                batch_rows += seg_len
            if batch_rows != int(ctx.shape[0]):
                raise RuntimeError(
                    f"Actor context row count mismatch: expected {batch_rows}, got {int(ctx.shape[0])}",
                )
            visible_keys.extend(int(k) for k in batch_obj.visible_keys)
            characters.extend(batch_obj.characters)
            scene_kinds.extend(int(sk) for sk in batch_obj.scene_kinds)

        plan = model.plan_actor_critic_batch(
            batches,
            output_spans,
            characters=characters if model.has_character_experts else None,
            scene_kinds=scene_kinds,
        )
        critic_exec = self._critic_executor if self._critic_executor is not None else self._executor

        @torch.no_grad()
        def _run_on_device() -> tuple[NDArray[np.float32], float]:
            started = perf_counter()
            if model.device.type == "cuda" and self._critic_executor is not None:
                stream = torch.cuda.current_stream()
                for ev in ctx_events:
                    if ev is not None:
                        stream.wait_event(ev)
                for ctx_t in ctx_tensors:
                    ctx_t.record_stream(stream)
            all_ctx = ctx_tensors[0] if len(ctx_tensors) == 1 else torch.cat(ctx_tensors, dim=0)
            q_probs = model.evaluate_actor_critic_batch(plan, all_ctx)
            q_np = np.ascontiguousarray(q_probs.cpu().numpy(), dtype=np.float32)
            return q_np, perf_counter() - started

        q_np, service = critic_exec.submit(_run_on_device).result()
        return visible_keys, q_np, service

    def _submit_critic_items(self, items: list[tuple[Any, torch.Tensor, torch.cuda.Event | None]]) -> None:
        if not items:
            return
        to_harvest: list[Future[tuple[list[int], NDArray[np.float32], float]]] = []
        with self._critic_lock:
            while self._critic_inflight and self._critic_inflight[0].done():
                to_harvest.append(self._critic_inflight.popleft())
            while len(self._critic_inflight) >= _MAX_INFLIGHT_CRITIC_FLUSHES:
                to_harvest.append(self._critic_inflight.popleft())
        for fut in to_harvest:
            self._harvest_critic_future(fut)
        future = self._ensure_prepare_executor().submit(self._pack_and_eval_critic_batch, items)
        with self._critic_lock:
            self._critic_inflight.append(future)

    def _enqueue_critic_native(
        self, batch_obj: Any, ctx: torch.Tensor | None, ctx_ready: torch.cuda.Event | None = None,
    ) -> None:
        if not self.record_critic_values or ctx is None:
            return
        flush_items: list[tuple[Any, torch.Tensor, torch.cuda.Event | None]] | None = None
        done_futures: list[Future[tuple[list[int], NDArray[np.float32], float]]] = []
        with self._critic_lock:
            while self._critic_inflight and self._critic_inflight[0].done():
                done_futures.append(self._critic_inflight.popleft())
            self._critic_pending.append((batch_obj, ctx, ctx_ready))
            self._critic_pending_steps += len(batch_obj)
            if (
                len(self._critic_pending) >= self._critic_flush_batches
                or self._critic_pending_steps >= self._critic_flush_steps
            ):
                flush_items = self._critic_pending
                self._critic_pending = []
                self._critic_pending_steps = 0
        for fut in done_futures:
            self._harvest_critic_future(fut)
        if flush_items is not None:
            self._submit_critic_items(flush_items)

    def _submit_pending_critic(self) -> None:
        with self._critic_lock:
            if not self._critic_pending:
                return
            items = self._critic_pending
            self._critic_pending = []
            self._critic_pending_steps = 0
        self._submit_critic_items(items)

    def flush_critic_values(self) -> dict[int, NDArray[np.float32]]:
        """Flush any buffered sampling-time Critic batches and return visible_key -> q_probs[4]."""
        self._submit_pending_critic()
        while True:
            with self._critic_lock:
                if not self._critic_inflight:
                    values = self._critic_values
                    self._critic_values = {}
                    return values
                fut = self._critic_inflight.popleft()
            self._harvest_critic_future(fut)

    def _launch_native_static(
        self,
        plan: StaticRoot,
        token_counts: Sequence[int],
        read_logps: bool,
    ) -> InFlight | None:
        assert self.graphs is not None
        capture_rows = sum(1 + int(tc) for tc in token_counts) if self.record_critic_values else 0
        flight = self.graphs.launch_native(
            plan, len(token_counts), capture_rows=capture_rows, read_logps=read_logps,
        )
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
    ) -> tuple[list[int], list[float] | None, torch.Tensor | None]:
        from autospire.representation.scene_layout import unpack_native_eager_batch

        started = perf_counter()
        root_items: list[PreparedRecipeDecision] = []
        draw_keys_list: list[int] = []

        for item in unpack_native_eager_batch(batch_obj, scene_depth=scene_depth):
            prepared = self.model.prepare_decision(item.decision, layout=item.layout, character=item.character)
            self.model.scene_encoder.precompile(prepared.encoding)
            root_items.append(prepared)
            draw_keys_list.append(item.draw_key)

        packed = self.model.prepare_root_batch(root_items, draw_keys_list, resident=False)
        prepare = perf_counter() - started
        with self._lock:
            self._native_prepare += prepare
        packed = packed.bind(self.model.device)

        decisions = self.model.decisions(root_items, root=packed, online=self.graphs is None)
        ctx_slice: torch.Tensor | None = None
        if self.record_critic_values:
            ctx_slice = torch.cat(
                [decisions[0]._packed_context[d._out_start:d._out_stop] for d in decisions],
                dim=0,
            ).detach()
        ordinals_arr, root_logps = self.model.sample_roots_arrays(
            decisions, draw_keys_list, prepared=packed.sampling, greedy=self._greedy,
        )
        if not read_logps:
            valid = (root_logps > -torch.inf) & (root_logps <= 0)
            return torch.where(valid, ordinals_arr, -1).to(torch.int32).cpu().tolist(), None, ctx_slice
        if ordinals_arr.is_cuda and packed.sampling.width <= 2**24:
            ordinal_values, logp_values = torch.stack((ordinals_arr.float(), root_logps)).cpu().tolist()
        else:
            ordinal_values = ordinals_arr.cpu().tolist()
            logp_values = root_logps.cpu().tolist()

        return [int(o) for o in ordinal_values], [float(lp) for lp in logp_values], ctx_slice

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
            ordinals, logps, ctx = resolve(future)
            submit_batch(slots, (ordinals, logps), eager=True)
            if ctx is not None:
                self._enqueue_critic_native(batch, ctx)

        def finish(slots: list[int], batch: Any, flight: InFlight, *, submit: bool) -> None:
            assert self.graphs is not None
            draws, elapsed = _timed(self.graphs.finish_native, flight)
            with self._lock:
                self._native_wait += elapsed
            if submit:
                submit_batch(slots, draws, eager=False)
                ctx = getattr(flight, "context", None)
                if ctx is not None:
                    self._enqueue_critic_native(batch, ctx, getattr(flight, "context_ready", None))

        def drain_prev(*, submit: bool) -> None:
            nonlocal prev_flight
            if prev_flight is None:
                return
            p_slots, p_batch, p_fut = prev_flight
            prev_flight = None
            flight = resolve(p_fut)
            if flight is not None:
                finish(p_slots, p_batch, flight, submit=submit)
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
                        token_counts: list[int] = batch.token_counts

                        def _submit_static(
                            plan: Any = static,
                            t_counts: list[int] = token_counts,
                        ) -> Future[tuple[InFlight | None, float]]:
                            return self._executor.submit(
                                _timed,
                                self._launch_native_static,
                                plan,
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
                                    finish(p_slots, p_batch, flight, submit=False)
                                raise
                            prev_flight = (batch_slots, batch, fut)
                            finish(p_slots, p_batch, flight, submit=True)
                        else:
                            # Run eager fallback for prev_flight before launching the new
                            # static batch so execution order remains deterministic.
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
            if self.record_critic_values:
                self._submit_pending_critic()
        finally:
            with suppress(BaseException):
                drain_prev(submit=False)

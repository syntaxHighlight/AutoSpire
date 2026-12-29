"""Double-buffer native rollout batch replays on one device thread with async Critic valuation."""

from __future__ import annotations

import asyncio
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from time import perf_counter
from types import TracebackType
from typing import Any, Self

import torch

from autospire.config import ModelConfig
from autospire.engine.native import load_native_extension
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_schema import OPERATIONS, ROLES
from kernels.torch_device import DeviceExecutor, default_device

from .actor_graph import ActorGraphs, InFlight, StaticRoot
from .recipe_policy import RecipePolicy
from .sampling_critic import (
    DEFAULT_CRITIC_FLUSH_BATCHES,
    DEFAULT_CRITIC_FLUSH_STEPS,
    SamplingCriticRecorder,
)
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


class RecipeActor:
    """Drive Rust native rollout batches on a dedicated device thread with 2-deep CUDA graph overlap."""

    def __init__(
        self, model: SamplingPolicy | Callable[[], SamplingPolicy], *, width: int, wait_seconds: float, work_limit: int,
        concurrency: int | None = None, min_batch: int | None = None, greedy: bool = False,
        record_critic_values: bool = False,
        critic_flush_batches: int = DEFAULT_CRITIC_FLUSH_BATCHES,
        critic_flush_steps: int = DEFAULT_CRITIC_FLUSH_STEPS,
    ) -> None:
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
        self._critic = SamplingCriticRecorder(
            get_model=lambda: self.model,
            actor_executor=self._executor,
            get_prepare_executor=self._ensure_prepare_executor,
            enabled=record_critic_values,
            flush_batches=critic_flush_batches,
            flush_steps=critic_flush_steps,
        )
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
                self._critic.shutdown()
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
            **self._critic.metrics(),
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
        self._critic.reset_metrics()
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

    @property
    def record_critic_values(self) -> bool:
        return self._critic.enabled

    @record_critic_values.setter
    def record_critic_values(self, value: bool) -> None:
        self._critic.enabled = bool(value)

    def begin_critic_recording(self) -> None:
        """Enable sampling-time async batched Critic valuation on a dedicated CUDA stream."""
        self._critic.begin()

    def stop_critic_recording(self) -> None:
        """Disable sampling-time Critic valuation and drop any pending buffers."""
        self._critic.stop()

    def _enqueue_critic_native(
        self, batch_obj: Any, ctx: torch.Tensor | None, ctx_ready: torch.cuda.Event | None = None,
    ) -> None:
        self._critic.enqueue(batch_obj, ctx, ctx_ready)

    def flush_critic_values(self) -> dict[int, float]:
        """Flush any buffered sampling-time Critic batches and return visible_key -> win probability."""
        return self._critic.flush()

    def _launch_native_static(
        self,
        plan: StaticRoot,
        token_counts: Sequence[int],
        read_logps: bool,
        include_alternatives: bool = False,
    ) -> InFlight | None:
        assert self.graphs is not None
        capture_rows = sum(1 + int(tc) for tc in token_counts) if self.record_critic_values else 0
        if include_alternatives:
            flight = self.graphs.launch_native(
                plan, len(token_counts), capture_rows=capture_rows, read_logps=read_logps,
                include_alternatives=True,
            )
        else:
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
        ords, lps, ctx, _ = self._sample_native_eager_impl(
            batch_obj, scene_depth, read_logps, need_alternatives=False,
        )
        return ords, lps, ctx

    @torch.inference_mode()
    def _sample_native_eager_impl(
        self,
        batch_obj: Any,
        scene_depth: int,
        read_logps: bool = True,
        need_alternatives: bool = False,
    ) -> tuple[
        list[int],
        list[float] | None,
        torch.Tensor | None,
        tuple[list[int], list[float], list[float]] | None,
    ]:
        from autospire.representation.scene_layout import unpack_native_eager_batch
        from autospire.torch_model.action_head import sample_counterfactual_alternatives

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
            return torch.where(valid, ordinals_arr, -1).to(torch.int32).cpu().tolist(), None, ctx_slice, None

        alt_bundle: tuple[list[int], list[float], list[float]] | None = None
        if need_alternatives and decisions:
            packed_lp = decisions[0]._packed_log_probs
            if all(d._packed_log_probs is packed_lp for d in decisions):
                starts_list = [d._root_start for d in decisions] + [decisions[-1]._root_stop]
            else:
                packed_lp = torch.cat([d.root_log_probs for d in decisions], dim=0)
                starts_list = [0]
                for d in decisions:
                    starts_list.append(starts_list[-1] + len(d.command_ordinals))
            starts_t = torch.tensor(starts_list, dtype=torch.long, device=self.model.device)
            max_choices = max(len(d.command_ordinals) for d in decisions)
            # Share the exact signed-uniform conditional-residual stream with CUDA Graph static sampling.
            draws_t = torch.as_tensor(packed.sampling.uniforms, dtype=torch.float32, device=self.model.device)
            alt_ord_t, alt_lp_t, ent_t = sample_counterfactual_alternatives(
                packed_lp, starts_t, ordinals_arr, draws_t, max_choices=max_choices,
            )
            alt_bundle = (
                [int(o) for o in alt_ord_t.cpu().tolist()],
                [float(lp) for lp in alt_lp_t.cpu().tolist()],
                [float(h) for h in ent_t.cpu().tolist()],
            )

        if ordinals_arr.is_cuda and packed.sampling.width <= 2**24:
            ordinal_values, logp_values = torch.stack((ordinals_arr.float(), root_logps)).cpu().tolist()
        else:
            ordinal_values = ordinals_arr.cpu().tolist()
            logp_values = root_logps.cpu().tolist()

        return [int(o) for o in ordinal_values], [float(lp) for lp in logp_values], ctx_slice, alt_bundle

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
        fork_controller: Any | None = None,
    ) -> None:
        """Pull Rust PyActorBatches, run GPU/CPU inference with 2-deep CUDA overlap, and submit_batch directly."""
        eff_max_width = self._width if max_width is None else max_width
        eff_min_batch = self._min_batch if min_batch is None else min_batch
        eff_work_limit = self._work_limit if work_limit is None else work_limit
        eff_wait_ms = max(0, int(self._wait_seconds * 1000)) if wait_ms is None else wait_ms
        want_forks = fork_controller is not None and read_logps and not self._greedy

        # 2-deep double-buffered CUDA graph replay: (slots, batch_obj, future, batch_wants_forks)
        prev_flight: tuple[
            list[int], Any, Future[tuple[InFlight | None, float]], bool,
        ] | None = None

        def resolve[T](future: Future[tuple[T, float]]) -> T:
            # The driver may have already overlapped part of the worker service with another batch.
            (result, service), waited = _timed(future.result)
            with self._lock:
                self._sample_service += service
                self._native_wait += waited
            return result

        def submit_batch(
            slots: list[int],
            batch: Any,
            draws: tuple[list[int], list[float] | None],
            *,
            eager: bool,
            alternatives: tuple[list[int], list[float], list[float]] | None = None,
        ) -> None:
            if want_forks and fork_controller is not None and alternatives is not None and draws[1] is not None:
                alt_ords, alt_lps, ents = alternatives
                forks = fork_controller.select_forks(
                    batch,
                    ordinals=draws[0],
                    logps=draws[1],
                    alt_ordinals=alt_ords,
                    alt_logps=alt_lps,
                    entropies=ents,
                )
                if forks:
                    engine.fork_batch(batch, forks)
            _, elapsed = _timed(engine.submit_batch, slots, *draws, None)
            with self._lock:
                self._native_submit += elapsed
                self._batches[len(slots)] += 1
                self._triggers["native"] += 1
                if eager and self.graphs is not None:
                    self._resident_eager_batches += 1

        def run_eager(slots: list[int], batch: Any, *, batch_wants_forks: bool) -> None:
            if batch_wants_forks:
                future = self._executor.submit(
                    _timed, self._sample_native_eager_impl, batch, scene_depth, read_logps, True,
                )
                ordinals, logps, ctx, alt_bundle = resolve(future)
                submit_batch(slots, batch, (ordinals, logps), eager=True, alternatives=alt_bundle)
            else:
                future_plain = self._executor.submit(
                    _timed, self._sample_native_eager, batch, scene_depth, read_logps,
                )
                ordinals, logps, ctx = resolve(future_plain)
                submit_batch(slots, batch, (ordinals, logps), eager=True)
            if ctx is not None:
                self._enqueue_critic_native(batch, ctx)

        def finish(
            slots: list[int], batch: Any, flight: InFlight, *, submit: bool, batch_wants_forks: bool,
        ) -> None:
            assert self.graphs is not None
            if batch_wants_forks:
                alt_result, elapsed = _timed(self.graphs.finish_native_alternatives, flight)
                with self._lock:
                    self._native_wait += elapsed
                if submit:
                    ords, lps, alt_ords, alt_lps, ents = alt_result
                    submit_batch(slots, batch, (ords, lps), eager=False, alternatives=(alt_ords, alt_lps, ents))
                    ctx = getattr(flight, "context", None)
                    if ctx is not None:
                        self._enqueue_critic_native(batch, ctx, getattr(flight, "context_ready", None))
                return
            draws, elapsed = _timed(self.graphs.finish_native, flight)
            with self._lock:
                self._native_wait += elapsed
            if submit:
                submit_batch(slots, batch, draws, eager=False)
                ctx = getattr(flight, "context", None)
                if ctx is not None:
                    self._enqueue_critic_native(batch, ctx, getattr(flight, "context_ready", None))

        def drain_prev(*, submit: bool) -> None:
            nonlocal prev_flight
            if prev_flight is None:
                return
            p_slots, p_batch, p_fut, p_forks = prev_flight
            prev_flight = None
            flight = resolve(p_fut)
            if flight is not None:
                finish(p_slots, p_batch, flight, submit=submit, batch_wants_forks=p_forks)
            elif submit:
                run_eager(p_slots, p_batch, batch_wants_forks=p_forks)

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
                batch_wants_forks = (
                    want_forks
                    and fork_controller is not None
                    and fork_controller.has_eligible_in_batch(batch.run_ids)
                )
                if self.graphs is not None:
                    started = perf_counter()
                    static = (
                        self.graphs.prepare_native_batch(batch, greedy=self._greedy, include_alternatives=True)
                        if batch_wants_forks
                        else self.graphs.prepare_native_batch(batch, greedy=self._greedy)
                    )
                    elapsed = perf_counter() - started
                    with self._lock:
                        self._native_prepare += elapsed
                    if static is not None:
                        token_counts: list[int] = batch.token_counts

                        def _submit_static(
                            plan: Any = static,
                            t_counts: list[int] = token_counts,
                            with_forks: bool = batch_wants_forks,
                        ) -> Future[tuple[InFlight | None, float]]:
                            return self._executor.submit(
                                _timed,
                                self._launch_native_static,
                                plan,
                                t_counts,
                                read_logps,
                                with_forks,
                            )

                        if prev_flight is None:
                            try:
                                fut = _submit_static()
                            except BaseException:
                                self.graphs.release(static)
                                raise
                            prev_flight = (batch_slots, batch, fut, batch_wants_forks)
                            continue

                        p_slots, p_batch, p_fut, p_forks = prev_flight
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
                                    finish(p_slots, p_batch, flight, submit=False, batch_wants_forks=p_forks)
                                raise
                            prev_flight = (batch_slots, batch, fut, batch_wants_forks)
                            finish(p_slots, p_batch, flight, submit=True, batch_wants_forks=p_forks)
                        else:
                            # Run eager fallback for prev_flight before launching the new
                            # static batch so execution order remains deterministic.
                            try:
                                run_eager(p_slots, p_batch, batch_wants_forks=p_forks)
                                fut = _submit_static()
                            except BaseException:
                                self.graphs.release(static)
                                raise
                            prev_flight = (batch_slots, batch, fut, batch_wants_forks)
                        continue

                drain_prev(submit=True)
                run_eager(batch_slots, batch, batch_wants_forks=batch_wants_forks)
            if self.record_critic_values:
                self._critic.submit_pending()
        finally:
            with suppress(BaseException):
                drain_prev(submit=False)

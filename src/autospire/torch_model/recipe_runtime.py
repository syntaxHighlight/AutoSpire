"""Double-buffer native rollout batch replays on one device thread with async Critic valuation."""

from __future__ import annotations

import asyncio
import threading
from collections import Counter
from collections.abc import AsyncGenerator, Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from time import perf_counter
from types import TracebackType
from typing import Any, Self

import torch

from autospire.config import ModelConfig
from autospire.engine.native import load_native_extension
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.representation.recipe_steps import PreparedRecipeDecision
from kernels.token_action_ops import sample_dense_actions_kway
from kernels.torch_device import DeviceExecutor, default_device

from .action_head import branch_draw_uniforms
from .actor_graph import ActorGraphs, InFlight, KWaySampleResult, StaticRoot
from .recipe_policy import RecipePolicy
from .sampling_critic import (
    DEFAULT_CRITIC_FLUSH_BATCHES,
    DEFAULT_CRITIC_FLUSH_STEPS,
    SamplingCriticRecorder,
)
from .sampling_policy import SamplingPolicy

__all__ = [
    "KWaySampleResult",
    "RecipeActor",
    "recipe_policy",
    "sampling_policy",
]


class _FilteredCriticBatch:
    """Wrap a mixed root + fork_child PyActorBatch so only kept slots enter `_values`."""

    __slots__ = ("keep_mask", "kept_count", "raw")

    def __init__(self, raw: Any, keep_mask: tuple[bool, ...]) -> None:
        self.raw = raw
        self.keep_mask = keep_mask
        self.kept_count = sum(1 for keep in keep_mask if keep)

    def __len__(self) -> int:
        return self.kept_count


class _SlotFilteredCriticRecorder(SamplingCriticRecorder):
    """SamplingCriticRecorder that excludes fork_child slots before updating `_values`."""

    def enqueue_filtered(
        self,
        batch_obj: Any,
        ctx: torch.Tensor | None,
        ctx_ready: torch.cuda.Event | None = None,
        *,
        keep_mask: tuple[bool, ...] | None = None,
    ) -> None:
        if not self.enabled or ctx is None:
            return
        if keep_mask is None or all(keep_mask):
            self.enqueue(batch_obj, ctx, ctx_ready)
            return
        if not any(keep_mask):
            return
        self.enqueue(_FilteredCriticBatch(batch_obj, keep_mask), ctx, ctx_ready)

    def _pack_and_eval(
        self, items: list[tuple[Any, torch.Tensor, torch.cuda.Event | None]],
    ) -> tuple[list[int], list[tuple[float, float]], float]:
        has_filter = any(isinstance(batch_obj, _FilteredCriticBatch) for batch_obj, _, _ in items)
        if not has_filter:
            return super()._pack_and_eval(items)
        model = self._get_model()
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
        ascensions: list[int] = []
        acts: list[int] = []
        flat_keep: list[bool] = []
        cursor = 0
        for batch_obj, ctx, ctx_ready in items:
            if isinstance(batch_obj, _FilteredCriticBatch):
                raw = batch_obj.raw
                mask = batch_obj.keep_mask
            else:
                raw = batch_obj
                mask = None
            batches.append(raw)
            ctx_tensors.append(ctx)
            ctx_events.append(ctx_ready)
            t_counts = raw.token_counts
            batch_rows = 0
            if mask is None:
                for tc in t_counts:
                    seg_len = 1 + int(tc)
                    output_spans.append((cursor, cursor + seg_len))
                    cursor += seg_len
                    batch_rows += seg_len
                flat_keep.extend([True] * len(t_counts))
                visible_keys.extend(int(k) for k in raw.visible_keys)
                characters.extend(raw.characters)
                scene_kinds.extend(raw.scene_kinds)
                ascensions.extend(raw.ascensions)
                acts.extend(raw.acts)
            else:
                if len(mask) != len(t_counts):
                    raise RuntimeError(
                        f"Critic keep_mask length ({len(mask)}) does not match batch length ({len(t_counts)})",
                    )
                for keep, tc in zip(mask, t_counts, strict=True):
                    seg_len = 1 + int(tc)
                    if keep:
                        output_spans.append((cursor, cursor + seg_len))
                    cursor += seg_len
                    batch_rows += seg_len
                flat_keep.extend(mask)
                visible_keys.extend(int(k) for k, keep in zip(raw.visible_keys, mask, strict=True) if keep)
                characters.extend(c for c, keep in zip(raw.characters, mask, strict=True) if keep)
                scene_kinds.extend(sk for sk, keep in zip(raw.scene_kinds, mask, strict=True) if keep)
                ascensions.extend(a for a, keep in zip(raw.ascensions, mask, strict=True) if keep)
                acts.extend(act for act, keep in zip(raw.acts, mask, strict=True) if keep)
            if batch_rows != int(ctx.shape[0]):
                raise RuntimeError(
                    f"Actor context row count mismatch: expected {batch_rows}, got {int(ctx.shape[0])}",
                )

        if not visible_keys:
            return [], [], 0.0

        plan = model.plan_actor_critic_batch(
            batches,
            output_spans,
            characters=characters,
            ascensions=ascensions,
            acts=acts,
            scene_kinds=scene_kinds,
            keep_mask=flat_keep,
        )
        critic_exec = self._executor if self._executor is not None else self._actor_executor

        @torch.no_grad()
        def _run_on_device() -> tuple[list[tuple[float, float]], float]:
            started = perf_counter()
            if model.device.type == "cuda" and self._executor is not None:
                stream = torch.cuda.current_stream()
                for ev in ctx_events:
                    if ev is not None:
                        stream.wait_event(ev)
                for ctx_t in ctx_tensors:
                    ctx_t.record_stream(stream)
            all_ctx = ctx_tensors[0] if len(ctx_tensors) == 1 else torch.cat(ctx_tensors, dim=0)
            v_micro, v_macro = model.evaluate_actor_critic_batch(plan, all_ctx)
            stacked = torch.stack((v_micro, v_macro), dim=-1).cpu().tolist()
            pairs = [(float(a), float(b)) for a, b in stacked]
            return pairs, perf_counter() - started

        value_pairs, service = critic_exec.submit(_run_on_device).result()
        return visible_keys, value_pairs, service


def sampling_policy(
    table_size: int,
    config: ModelConfig,
    *,
    device: torch.device | str | None = None,
    numeric_symbol_ids: Sequence[int] | None = None,
) -> SamplingPolicy:
    return SamplingPolicy.from_config(
        table_size,
        config,
        device=default_device() if device is None else device,
        numeric_symbol_ids=numeric_symbol_ids,
    )


def recipe_policy(
    table_size: int, config: ModelConfig, *, critic_move_count: int = 0,
    device: torch.device | str | None = None,
    numeric_symbol_ids: Sequence[int] | None = None,
) -> RecipePolicy:
    return RecipePolicy.from_config(
        table_size,
        config,
        device=default_device() if device is None else device,
        numeric_symbol_ids=numeric_symbol_ids,
        critic_move_count=critic_move_count,
    )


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
        self._critic = _SlotFilteredCriticRecorder(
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
        self._track_step_epochs = False
        self._weight_epoch = 0
        self._step_epochs: dict[int, int] = {}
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

    def drain_critic_inflight(self) -> None:
        """Wait for any in-flight Critic GPU batches before mutating Actor weights."""
        if self._critic.enabled:
            self._critic.drain_inflight()

    def sync_critic_after_weight_update(self) -> None:
        """Order subsequent Critic GPU evaluations after an Actor weight refresh."""
        if self._critic.enabled:
            self._critic.sync_after_weight_update()

    def extract_critic_values(self, keys: list[int] | tuple[int, ...] | set[int]) -> dict[int, tuple[float, float]]:
        """Extract sampled Critic values for completed episodes while keeping in-flight episodes."""
        return self._critic.extract_values(keys)

    def begin_streaming_tracking(self, initial_epoch: int = 0) -> None:
        """Track exact weight_epoch per visible_key on the Actor execution thread."""
        with self._lock:
            self._track_step_epochs = True
            self._weight_epoch = int(initial_epoch)
            self._step_epochs.clear()

    def stop_streaming_tracking(self) -> None:
        with self._lock:
            self._track_step_epochs = False
            self._step_epochs.clear()

    @asynccontextmanager
    async def pause_recording(self, *, preserve_streaming_state: bool = False) -> AsyncGenerator[None]:
        """Pause critic recording and streaming step-epoch tracking during held-out evaluation."""
        if preserve_streaming_state:
            await asyncio.to_thread(self.drain_critic_inflight)
            with self._lock:
                saved_critic_recording = self.record_critic_values
                saved_epoch_tracking = self._track_step_epochs
                self.record_critic_values = False
                self._track_step_epochs = False
            try:
                yield
            finally:
                with self._lock:
                    self.record_critic_values = saved_critic_recording
                    self._track_step_epochs = saved_epoch_tracking
        else:
            self.stop_critic_recording()
            yield

    def set_weight_epoch(self, epoch: int) -> None:
        """Update active weight epoch on the Actor execution thread right after weight copy."""
        with self._lock:
            self._weight_epoch = int(epoch)

    def extract_step_epochs(self, keys: Sequence[int]) -> dict[int, int]:
        """Pop recorded weight_epoch for completed visible_keys, preserving in-flight keys."""
        out: dict[int, int] = {}
        with self._lock:
            for key in keys:
                epoch = self._step_epochs.pop(int(key), None)
                if epoch is not None:
                    out[int(key)] = epoch
        return out

    def _record_step_epochs_on_actor_thread(self, visible_keys: Sequence[int]) -> None:
        if not self._track_step_epochs:
            return
        with self._lock:
            if not self._track_step_epochs:
                return
            epoch = self._weight_epoch
            for key in visible_keys:
                self._step_epochs[int(key)] = epoch

    def _enqueue_critic_native(
        self,
        batch_obj: Any,
        ctx: torch.Tensor | None,
        ctx_ready: torch.cuda.Event | None = None,
        *,
        keep_mask: tuple[bool, ...] | None = None,
    ) -> None:
        self._critic.enqueue_filtered(batch_obj, ctx, ctx_ready, keep_mask=keep_mask)

    def flush_critic_values(self) -> dict[int, tuple[float, float]]:
        """Flush any buffered sampling-time Critic batches and return visible_key -> (v_micro, v_macro)."""
        return self._critic.flush()

    def _launch_native_static(
        self,
        plan: StaticRoot,
        token_counts: Sequence[int],
        read_logps: bool,
        visible_keys: Sequence[int] | None = None,
        capture_critic: bool | None = None,
    ) -> InFlight | None:
        assert self.graphs is not None
        if visible_keys is not None:
            self._record_step_epochs_on_actor_thread(visible_keys)
        want_critic = (
            self.record_critic_values
            if capture_critic is None
            else (self.record_critic_values and capture_critic)
        )
        capture_rows = sum(1 + int(tc) for tc in token_counts) if want_critic else 0
        flight = self.graphs.launch_native(
            plan, len(token_counts), capture_rows=capture_rows, read_logps=read_logps,
        )
        if flight is not None:
            rows = plan.valid_rows
            label = plan.bucket_label
            with self._lock:
                self._graph_replays[label] += 1
                self._graph_rows[label] += rows
                self._graph_capacity[label] += plan.backbone_cap
        return flight

    @torch.inference_mode()
    def _sample_native_eager_kway(
        self,
        batch_obj: Any,
        scene_depth: int,
        read_logps: bool = True,
        max_branches: int = 1,
        min_action_prob: float = 0.0,
        keep_critic_mask: tuple[bool, ...] | None = None,
    ) -> tuple[list[int], list[float] | None, torch.Tensor | None, KWaySampleResult | None]:
        from autospire.representation.scene_layout import unpack_native_eager_batch

        if self._track_step_epochs:
            if keep_critic_mask is None:
                self._record_step_epochs_on_actor_thread(batch_obj.visible_keys)
            elif any(keep_critic_mask):
                kept_vkeys = [
                    vk for vk, keep in zip(batch_obj.visible_keys, keep_critic_mask, strict=True) if keep
                ]
                self._record_step_epochs_on_actor_thread(kept_vkeys)

        started = perf_counter()
        root_items: list[PreparedRecipeDecision] = []
        draw_keys_list: list[int] = []

        for item in unpack_native_eager_batch(batch_obj, scene_depth=scene_depth):
            prepared = self.model.prepare_decision(item.decision, layout=item.layout, character=item.character)
            root_items.append(prepared)
            draw_keys_list.append(item.draw_key)

        prepare = perf_counter() - started
        with self._lock:
            self._native_prepare += prepare

        decisions = self.model.decisions(root_items, online=self.graphs is None)
        want_critic = self.record_critic_values and (
            keep_critic_mask is None or any(keep_critic_mask)
        )
        ctx_slice: torch.Tensor | None = None
        if want_critic and decisions:
            ctx_slice = torch.cat(
                [decisions[0]._packed_context[d._out_start:d._out_stop] for d in decisions],
                dim=0,
            ).detach()

        if max_branches == 1:
            ordinals_arr, root_logps = self.model.sample_roots_arrays(
                decisions, draw_keys_list, greedy=self._greedy,
            )
            if not read_logps:
                valid = (root_logps > -torch.inf) & (root_logps <= 0)
                return torch.where(valid, ordinals_arr, -1).to(torch.int32).cpu().tolist(), None, ctx_slice, None

            ordinal_values = ordinals_arr.cpu().tolist()
            logp_values = root_logps.cpu().tolist()
            return [int(o) for o in ordinal_values], [float(lp) for lp in logp_values], ctx_slice, None

        n = len(decisions)
        if n == 0:
            empty_kway = KWaySampleResult([], [], [], [], [])
            return [], ([] if read_logps else None), ctx_slice, empty_kway

        k_max = max(dec._action_count for dec in decisions)
        device = self.model.device
        padded = torch.full((n, k_max), -float("inf"), dtype=torch.float32, device=device)
        for i, dec in enumerate(decisions):
            k = dec._action_count
            if k > 0:
                padded[i, :k] = dec._log_probs[:k]
        uniforms_np = branch_draw_uniforms(draw_keys_list, max_branches, greedy=self._greedy)
        uniforms_t = torch.from_numpy(uniforms_np).to(device)
        kway_t = sample_dense_actions_kway(padded, uniforms_t, min_action_prob=min_action_prob)
        kway_ordinals = [[int(o) for o in row] for row in kway_t.ordinals.cpu().tolist()]
        kway_logps = [[float(lp) for lp in row] for row in kway_t.base_logps.cpu().tolist()]
        top1_probs = [float(x) for x in kway_t.top1_prob.cpu().tolist()]
        entropies = [float(x) for x in kway_t.entropy.cpu().tolist()]
        eligible_counts = [int(x) for x in kway_t.eligible_count.cpu().tolist()]
        kway = KWaySampleResult(
            ordinals=kway_ordinals,
            base_logps=kway_logps,
            top1_probs=top1_probs,
            entropies=entropies,
            eligible_counts=eligible_counts,
        )
        ordinals = [row[0] for row in kway_ordinals]
        logps = [row[0] for row in kway_logps] if read_logps else None
        return ordinals, logps, ctx_slice, kway

    @torch.inference_mode()
    def _sample_native_eager(
        self,
        batch_obj: Any,
        scene_depth: int,
        read_logps: bool = True,
    ) -> tuple[list[int], list[float] | None, torch.Tensor | None]:
        ordinals, logps, ctx_slice, _ = self._sample_native_eager_kway(
            batch_obj, scene_depth, read_logps, max_branches=1,
        )
        return ordinals, logps, ctx_slice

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
        should_pause: Callable[[], bool] | None = None,
        max_branches: int = 1,
        min_action_prob: float = 0.0,
        is_fork_child_slot: Callable[[int], bool] | None = None,
        get_fork_child_slots: Callable[[], frozenset[int]] | None = None,
        on_sampled_batch: Callable[
            [Any, list[int], list[float] | None, KWaySampleResult | None],
            None,
        ] | None = None,
    ) -> None:
        """Pull Rust PyActorBatches, run GPU/CPU inference with 2-deep CUDA overlap, and submit_batch directly."""
        if not 1 <= max_branches <= 4:
            raise ValueError(f"max_branches must be in [1, 4], got {max_branches}")
        if min_action_prob < 0.0 or min_action_prob > 1.0:
            raise ValueError(f"min_action_prob must be in [0, 1], got {min_action_prob}")

        eff_max_width = self._width if max_width is None else max_width
        eff_min_batch = self._min_batch if min_batch is None else min_batch
        eff_work_limit = self._work_limit if work_limit is None else work_limit
        eff_wait_ms = max(0, int(self._wait_seconds * 1000)) if wait_ms is None else wait_ms

        # 2-deep double-buffered CUDA graph replay: (slots, batch_obj, future, keep_critic_mask)
        prev_flight: tuple[
            list[int], Any, Future[tuple[InFlight | None, float]], tuple[bool, ...] | None,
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
        ) -> None:
            del batch
            _, elapsed = _timed(engine.submit_batch, slots, *draws, None)
            with self._lock:
                self._native_submit += elapsed
                self._batches[len(slots)] += 1
                self._triggers["native"] += 1
                if eager and self.graphs is not None:
                    self._resident_eager_batches += 1

        def enqueue_critic(
            batch: Any,
            ctx: torch.Tensor | None,
            ctx_ready: torch.cuda.Event | None,
            keep_mask: tuple[bool, ...] | None,
        ) -> None:
            if ctx is None:
                return
            if keep_mask is None or all(keep_mask):
                if ctx_ready is None:
                    self._enqueue_critic_native(batch, ctx)
                else:
                    self._enqueue_critic_native(batch, ctx, ctx_ready)
            elif any(keep_mask):
                self._enqueue_critic_native(batch, ctx, ctx_ready, keep_mask=keep_mask)

        def run_eager(slots: list[int], batch: Any, keep_mask: tuple[bool, ...] | None) -> None:
            if max_branches == 1 and keep_mask is None:
                future_plain = self._executor.submit(
                    _timed, self._sample_native_eager, batch, scene_depth, read_logps,
                )
                ordinals, logps, ctx = resolve(future_plain)
                kway: KWaySampleResult | None = None
            else:
                future_kway = self._executor.submit(
                    _timed,
                    self._sample_native_eager_kway,
                    batch,
                    scene_depth,
                    read_logps,
                    max_branches,
                    min_action_prob,
                    keep_mask,
                )
                ordinals, logps, ctx, kway = resolve(future_kway)
            if on_sampled_batch is not None:
                on_sampled_batch(batch, ordinals, logps, kway)
            submit_batch(slots, batch, (ordinals, logps), eager=True)
            enqueue_critic(batch, ctx, None, keep_mask)

        def finish(
            slots: list[int],
            batch: Any,
            flight: InFlight,
            keep_mask: tuple[bool, ...] | None,
            *,
            submit: bool,
        ) -> None:
            assert self.graphs is not None
            if max_branches == 1:
                (ordinals, logps), elapsed = _timed(self.graphs.finish_native, flight)
                kway: KWaySampleResult | None = None
            else:
                (ordinals, logps, kway), elapsed = _timed(self.graphs.finish_native_kway, flight)
            with self._lock:
                self._native_wait += elapsed
            if submit:
                if on_sampled_batch is not None:
                    on_sampled_batch(batch, ordinals, logps, kway)
                submit_batch(slots, batch, (ordinals, logps), eager=False)
                enqueue_critic(
                    batch,
                    getattr(flight, "context", None),
                    getattr(flight, "context_ready", None),
                    keep_mask,
                )

        def drain_prev(*, submit: bool) -> None:
            nonlocal prev_flight
            if prev_flight is None:
                return
            p_slots, p_batch, p_fut, p_keep = prev_flight
            prev_flight = None
            flight = resolve(p_fut)
            if flight is not None:
                finish(p_slots, p_batch, flight, p_keep, submit=submit)
            elif submit:
                run_eager(p_slots, p_batch, p_keep)

        try:
            while True:
                if should_pause is not None and should_pause():
                    drain_prev(submit=True)
                    break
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
                keep_mask: tuple[bool, ...] | None
                if get_fork_child_slots is not None:
                    child_slots = get_fork_child_slots()
                    keep_mask = tuple(slot not in child_slots for slot in batch_slots) if child_slots else None
                elif is_fork_child_slot is not None:
                    keep_mask = tuple(not is_fork_child_slot(int(slot)) for slot in batch_slots)
                else:
                    keep_mask = None
                if self.graphs is not None:
                    started = perf_counter()
                    if max_branches == 1:
                        static = self.graphs.prepare_native_batch(batch, greedy=self._greedy)
                    else:
                        static = self.graphs.prepare_native_batch(
                            batch,
                            greedy=self._greedy,
                            max_branches=max_branches,
                            min_action_prob=min_action_prob,
                        )
                    elapsed = perf_counter() - started
                    with self._lock:
                        self._native_prepare += elapsed
                    if static is not None:
                        token_counts: list[int] = batch.token_counts
                        vkeys: list[int] | None = None
                        if self._track_step_epochs:
                            if keep_mask is None:
                                vkeys = list(batch.visible_keys)
                            elif any(keep_mask):
                                vkeys = [
                                    vk for vk, keep in zip(batch.visible_keys, keep_mask, strict=True) if keep
                                ]
                        capture_critic = None if keep_mask is None else any(keep_mask)

                        def _submit_static(
                            plan: Any = static,
                            t_counts: list[int] = token_counts,
                            v_keys: list[int] | None = vkeys,
                            cap_critic: bool | None = capture_critic,
                        ) -> Future[tuple[InFlight | None, float]]:
                            return self._executor.submit(
                                _timed,
                                self._launch_native_static,
                                plan,
                                t_counts,
                                read_logps,
                                v_keys,
                                cap_critic,
                            )

                        if prev_flight is None:
                            try:
                                fut = _submit_static()
                            except BaseException:
                                self.graphs.release(static)
                                raise
                            prev_flight = (batch_slots, batch, fut, keep_mask)
                            continue

                        p_slots, p_batch, p_fut, p_keep = prev_flight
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
                                    finish(p_slots, p_batch, flight, p_keep, submit=False)
                                raise
                            prev_flight = (batch_slots, batch, fut, keep_mask)
                            finish(p_slots, p_batch, flight, p_keep, submit=True)
                        else:
                            # Run eager fallback for prev_flight before launching the new
                            # static batch so execution order remains deterministic.
                            try:
                                run_eager(p_slots, p_batch, p_keep)
                                fut = _submit_static()
                            except BaseException:
                                self.graphs.release(static)
                                raise
                            prev_flight = (batch_slots, batch, fut, keep_mask)
                        continue

                drain_prev(submit=True)
                run_eager(batch_slots, batch, keep_mask)
            if self.record_critic_values:
                self._critic.submit_pending()
        finally:
            with suppress(BaseException):
                drain_prev(submit=False)

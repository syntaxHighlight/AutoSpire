"""Sampling-time async batched Critic valuation pipeline on a dedicated CUDA stream."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from time import perf_counter
from typing import Any

import torch

from autospire.json_types import JSONObject
from kernels.torch_device import DeviceExecutor

from .recipe_policy import RecipePolicy
from .sampling_policy import SamplingPolicy

DEFAULT_CRITIC_FLUSH_BATCHES = 32
DEFAULT_CRITIC_FLUSH_STEPS = 2048
_MAX_INFLIGHT_CRITIC_FLUSHES = 4

type _PendingCriticItem = tuple[Any, torch.Tensor, torch.cuda.Event | None]
type _CriticFuture = Future[tuple[list[int], list[tuple[float, float]], float]]


class SamplingCriticRecorder:
    """Buffer sampled Actor contexts and evaluate the frozen Critic asynchronously."""

    def __init__(
        self,
        *,
        get_model: Callable[[], SamplingPolicy],
        actor_executor: DeviceExecutor,
        get_prepare_executor: Callable[[], ThreadPoolExecutor],
        enabled: bool = False,
        flush_batches: int = DEFAULT_CRITIC_FLUSH_BATCHES,
        flush_steps: int = DEFAULT_CRITIC_FLUSH_STEPS,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self._get_model = get_model
        self._actor_executor = actor_executor
        self._get_prepare_executor = get_prepare_executor
        self._flush_batches = max(1, int(flush_batches))
        self._flush_steps = max(1, int(flush_steps))
        self._lock = threading.Lock()
        self._pending: list[_PendingCriticItem] = []
        self._pending_steps = 0
        self._inflight: deque[_CriticFuture] = deque()
        self._values: dict[int, tuple[float, float]] = {}
        self._executor: DeviceExecutor | None = None
        self._batches = 0
        self._steps = 0
        self._service = 0.0

    def begin(self) -> None:
        """Enable sampling-time async batched Critic valuation on a dedicated CUDA stream."""
        model = self._get_model()
        if not isinstance(model, RecipePolicy):
            raise RuntimeError(
                f"Sampling-time Critic valuation requires a RecipePolicy actor, got {type(model).__name__}",
            )
        self.stop()
        if model.device.type == "cuda":
            if self._executor is None:
                self._executor = DeviceExecutor("autospire-critic", model.device, priority=0)
            weights_ready = self._actor_executor.submit(lambda: torch.cuda.current_stream().record_event()).result()
            self._executor.submit(lambda: torch.cuda.current_stream().wait_event(weights_ready))
        self.enabled = True

    def stop(self) -> None:
        """Disable sampling-time Critic valuation and drop any pending buffers."""
        self.enabled = False
        with self._lock:
            self._pending.clear()
            self._pending_steps = 0
            inflight = list(self._inflight)
            self._inflight.clear()
            self._values.clear()
        for fut in inflight:
            fut.cancel()
            with suppress(BaseException):
                fut.result()

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None

    def metrics(self) -> JSONObject:
        with self._lock:
            return {
                "sampling_critic_batches": self._batches,
                "sampling_critic_steps": self._steps,
                "sampling_critic_service_ms": self._service * 1000,
            }

    def reset_metrics(self) -> None:
        with self._lock:
            self._batches = 0
            self._steps = 0
            self._service = 0.0

    def _harvest(self, future: _CriticFuture) -> None:
        visible_keys, value_pairs, service = future.result()
        with self._lock:
            self._values.update(zip(visible_keys, value_pairs, strict=True))
            self._batches += 1
            self._steps += len(visible_keys)
            self._service += service

    def _pack_and_eval(
        self, items: list[_PendingCriticItem],
    ) -> tuple[list[int], list[tuple[float, float]], float]:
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
        has_filter = any(getattr(batch_obj, "_is_filtered_critic_batch", False) for batch_obj, _, _ in items)
        flat_keep: list[bool] | None = [] if has_filter else None
        cursor = 0
        for batch_obj, ctx, ctx_ready in items:
            if getattr(batch_obj, "_is_filtered_critic_batch", False):
                raw = batch_obj.raw
                mask: tuple[bool, ...] | None = batch_obj.keep_mask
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
                if flat_keep is not None:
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
                assert flat_keep is not None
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

        plan_kwargs: dict[str, Any] = {
            "characters": characters,
            "ascensions": ascensions,
            "acts": acts,
            "scene_kinds": scene_kinds,
        }
        if flat_keep is not None:
            plan_kwargs["keep_mask"] = flat_keep
        plan = model.plan_actor_critic_batch(batches, output_spans, **plan_kwargs)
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

    def _submit_items(self, items: list[_PendingCriticItem]) -> None:
        if not items:
            return
        to_harvest: list[_CriticFuture] = []
        with self._lock:
            while self._inflight and self._inflight[0].done():
                to_harvest.append(self._inflight.popleft())
            while len(self._inflight) >= _MAX_INFLIGHT_CRITIC_FLUSHES:
                to_harvest.append(self._inflight.popleft())
        for fut in to_harvest:
            self._harvest(fut)
        future = self._get_prepare_executor().submit(self._pack_and_eval, items)
        with self._lock:
            self._inflight.append(future)

    def enqueue(
        self, batch_obj: Any, ctx: torch.Tensor | None, ctx_ready: torch.cuda.Event | None = None,
    ) -> None:
        if not self.enabled or ctx is None:
            return
        flush_items: list[_PendingCriticItem] | None = None
        done_futures: list[_CriticFuture] = []
        with self._lock:
            while self._inflight and self._inflight[0].done():
                done_futures.append(self._inflight.popleft())
            self._pending.append((batch_obj, ctx, ctx_ready))
            self._pending_steps += len(batch_obj)
            if (
                len(self._pending) >= self._flush_batches
                or self._pending_steps >= self._flush_steps
            ):
                flush_items = self._pending
                self._pending = []
                self._pending_steps = 0
        for fut in done_futures:
            self._harvest(fut)
        if flush_items is not None:
            self._submit_items(flush_items)

    def submit_pending(self) -> None:
        with self._lock:
            if not self._pending:
                return
            items = self._pending
            self._pending = []
            self._pending_steps = 0
        self._submit_items(items)

    def drain_inflight(self) -> None:
        """Finish all queued/in-flight Critic GPU batches while preserving buffered `_values`."""
        self.submit_pending()
        while True:
            with self._lock:
                if not self._inflight:
                    return
                fut = self._inflight.popleft()
            self._harvest(fut)

    def sync_after_weight_update(self) -> None:
        """Order subsequent Critic GPU evaluations after an Actor weight refresh."""
        model = self._get_model()
        if model.device.type == "cuda" and self._executor is not None:
            weights_ready = self._actor_executor.submit(lambda: torch.cuda.current_stream().record_event()).result()
            self._executor.submit(lambda: torch.cuda.current_stream().wait_event(weights_ready))

    def extract_values(self, keys: list[int] | tuple[int, ...] | set[int]) -> dict[int, tuple[float, float]]:
        """Pop sampled Critic values for `keys` only, leaving still-in-flight episodes intact."""
        self.drain_inflight()
        extracted: dict[int, tuple[float, float]] = {}
        with self._lock:
            for key in keys:
                val = self._values.pop(key, None)
                if val is not None:
                    extracted[key] = val
        return extracted

    def flush(self) -> dict[int, tuple[float, float]]:
        """Flush any buffered sampling-time Critic batches and return visible_key -> (v_micro, v_macro)."""
        self.drain_inflight()
        with self._lock:
            values = self._values
            self._values = {}
            return values

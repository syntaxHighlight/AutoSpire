"""Batch ready recipe decisions on a single device thread."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from os import process_cpu_count
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Self

import mlx.core as mx

from autospire.config import ModelConfig
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeChoiceToken,
    RecipeSelection,
    RecipeStep,
)
from autospire.representation.symbols import CATEGORIES, OPERATIONS, RELATIONS, ROLES

from ._mlx_types import float_list, int_list
from .history import CausalCache
from .recipe_policy import (
    RecipePolicy,
    RecipePolicyDecision,
    RecipePrefixRequest,
)

if TYPE_CHECKING:
    from autospire.engine.session import RecipeChoicePrefix
    from autospire.representation.scene_layout import SceneLayout
    from autospire.rollouts.recipe_collection import RecipePrefixPublisher

type Choice = tuple[int, RecipeSelection, float, PreparedRecipeDecision]

def recipe_policy(table_size: int, config: ModelConfig, *, critic_move_count: int = 0) -> RecipePolicy:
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
    )
    model.configuration = config
    return model


@dataclass(frozen=True, slots=True)
class _RootInputs:
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    unsettled: tuple[RecipeStep, ...]


@dataclass(frozen=True, slots=True)
class _PrefixInputs:
    state: RecipePolicyDecision
    ordinal: int
    prefix: RecipeChoicePrefix


@dataclass(slots=True)
class _Request:
    inputs: _RootInputs | _PrefixInputs
    key: int | mx.array
    work: int
    queued: float
    result: asyncio.Future[_Draw]


@dataclass(frozen=True, slots=True)
class _Draw:
    token: RecipeChoiceToken
    logp: float
    next_key: mx.array
    state: RecipePolicyDecision


class RecipeActor:
    """Worker threads prepare numeric batches while a single device thread executes MLX."""

    def __init__(
        self, model: RecipePolicy | Callable[[], RecipePolicy], *, width: int, wait_seconds: float, work_limit: int,
    ) -> None:
        self._model_source = model
        self.model: RecipePolicy
        self._restore_uncached = False
        self._width = width
        self._producers = width
        self._wait_seconds = wait_seconds
        self._work_limit = work_limit
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-mlx")
        prepare_workers = min(4, max(2, (process_cpu_count() or 1) // 3))
        self._prepare_executor = ThreadPoolExecutor(max_workers=prepare_workers, thread_name_prefix="autospire-prepare")
        self._ready: asyncio.Queue[_Request | None] = asyncio.Queue()
        self._histories: dict[str, tuple[int, CausalCache | None]] = {}
        self._batches: Counter[int] = Counter()
        self._wait_total = 0.0
        self._preparation_total = 0.0
        self._device_total = 0.0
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
        except BaseException:
            try:
                self._executor.shutdown()
            finally:
                self._prepare_executor.shutdown()
            raise
        self._task = asyncio.create_task(self._dispatch())
        return self

    async def __aexit__(
        self, _kind: type[BaseException] | None, _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self._ready.put_nowait(None)
        try:
            await self._task
            if self._restore_uncached:
                await self.run(self.model.disable_frozen_cache)
        finally:
            try:
                self._executor.shutdown()
            finally:
                self._prepare_executor.shutdown()

    async def run[Result](self, work: Callable[[], Result]) -> Result:
        return await asyncio.get_running_loop().run_in_executor(self._executor, work)

    def _prepare_root(
        self, decision: DecisionRecipes, cached_layout: SceneLayout | None, character: str | None = None,
    ) -> tuple[PreparedRecipeDecision, int, float]:
        started = perf_counter()
        prepared = self.model.prepare_decision(decision, layout=cached_layout, character=character)
        work = prepared.entities.row_count + prepared.entities.indices.size
        root_work = work + self.model.scene_encoder.rollout_work(prepared.encoding)
        return prepared, root_work, perf_counter() - started

    async def __call__(
        self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int,
        publish_prefix: RecipePrefixPublisher, *, character: str | None = None,
    ) -> Choice:
        position, history = self._histories.get(run_id, (0, None))
        cached_layout = steps[-1].after_scene if steps and steps[-1].after is decision else None
        prepared, root_work, prep_seconds = await asyncio.get_running_loop().run_in_executor(
            self._prepare_executor, self._prepare_root, decision, cached_layout, character,
        )
        self._preparation_total += prep_seconds
        root = await self._draw(_RootInputs(prepared, history, tuple(steps[position:])), seed, root_work)
        ordinal, probability, state = root.token, root.logp, root.state
        assert isinstance(ordinal, int)
        selection: RecipeSelection = None
        if state.choices[ordinal] is not None:
            key = root.next_key
            prefix = await publish_prefix(ordinal, (), None)
            while True:
                draw = await self._draw(_PrefixInputs(state, ordinal, prefix), key, 1)
                probability += draw.logp
                key = draw.next_key
                if draw.token == "submit":
                    selection = prefix.selection
                    break
                if draw.token == "cancel":
                    break
                prefix = await publish_prefix(ordinal, prefix.selection, draw.token)
        self._histories[run_id] = len(steps), state.history
        return ordinal, selection, probability, prepared

    async def _draw(self, inputs: _RootInputs | _PrefixInputs, key: int | mx.array, work: int) -> _Draw:
        task = _Request(inputs, key, work, perf_counter(), asyncio.get_running_loop().create_future())
        self._ready.put_nowait(task)
        return await task.result

    def finish(self, run_id: str) -> None:
        self._histories.pop(run_id, None)

    def metrics(self) -> JSONObject:
        requests = sum(width * count for width, count in self._batches.items())
        return {
            "batches": self._batches.total(), "requests": requests,
            "batch_widths": {str(width): count for width, count in sorted(self._batches.items())},
            "maximum_batch_width": max(self._batches, default=0),
            "mean_queue_wait_ms": self._wait_total * 1000 / requests if requests else 0.0,
            "host_prepare_service_ms": self._preparation_total * 1000,
            "device_service_ms": self._device_total * 1000,
        }

    def reset_metrics(self) -> None:
        self._batches.clear()
        self._preparation_total = self._wait_total = self._device_total = 0.0

    def set_width(self, width: int) -> None:
        self._width = width
        self._producers = width

    def set_producers(self, producers: int) -> None:
        self._producers = producers

    def _sample(self, batch: Sequence[_Request]) -> list[_Draw]:
        roots = []
        prefixes: list[tuple[int, mx.array, RecipePrefixRequest]] = []
        for index, item in enumerate(batch):
            key = mx.random.key(item.key) if isinstance(item.key, int) else item.key
            next_key, draw = mx.random.split(key)
            inputs = item.inputs
            if isinstance(inputs, _RootInputs):
                roots.append((index, inputs, next_key, draw))
            else:
                prefix = inputs.prefix
                prefixes.append((index, next_key, (inputs.state, inputs.ordinal, prefix.selection, prefix.legal, draw)))
        results: dict[int, _Draw] = {}
        if roots:
            histories = self.model.advance_histories(
                tuple(item.history for _, item, _, _ in roots), tuple(item.unsettled for _, item, _, _ in roots),
            )
            decisions = self.model.decisions(tuple(item.prepared for _, item, _, _ in roots), histories)
            ordinals_arr, root_logps = self.model.sample_roots_arrays(
                decisions, tuple(draw for _, _, _, draw in roots),
            )
            # Single Metal sync barrier for sampled ordinals, log-probabilities, and recurrent carries.
            carries = [history.recurrent for (_, item, _, _), history in zip(roots, histories, strict=True)
                       if item.unsettled and history is not None] if len(roots) > 1 else []
            mx.eval(ordinals_arr, root_logps, carries)
            ordinal_values = int_list(ordinals_arr)
            logp_values = float_list(root_logps)
            for (index, _, next_key, _), ordinal_val, logp_val, state in zip(
                roots, ordinal_values, logp_values, decisions, strict=True,
            ):
                results[index] = _Draw(int(ordinal_val), float(logp_val), next_key, state)
        if prefixes:
            prefix_samples = self.model.sample_prefixes(tuple(request for _, _, request in prefixes))
            prefix_logps = float_list(mx.stack([logp for _, logp in prefix_samples]))
            for (index, next_key, request), (token, _), logp_val in zip(prefixes, prefix_samples, prefix_logps, strict=True):
                results[index] = _Draw(token, float(logp_val), next_key, request[0])
        return [results[index] for index in range(len(batch))]

    async def _dispatch(self) -> None:
        held: _Request | None = None
        stopping = False
        while not stopping:
            first = held if held is not None else await self._ready.get()
            if first is None:
                return
            held = None
            batch = [first]
            work = first.work
            deadline = first.queued + self._wait_seconds
            while len(batch) < min(self._width, self._producers) and work < self._work_limit:
                if not self._ready.empty():
                    next_request = self._ready.get_nowait()
                else:
                    remaining = deadline - perf_counter()
                    if remaining <= 0:
                        break
                    try:
                        next_request = await asyncio.wait_for(self._ready.get(), remaining)
                    except TimeoutError:
                        break
                if next_request is None:
                    stopping = True
                    break
                if work + next_request.work > self._work_limit:
                    held = next_request
                    break
                batch.append(next_request)
                work += next_request.work

            active = [item for item in batch if not item.result.cancelled()]
            if not active:
                continue
            started = perf_counter()
            self._wait_total += sum(started - item.queued for item in active)
            self._batches[len(active)] += 1
            try:
                results = await self.run(partial(self._sample, active))
            except Exception as error:  # noqa: BLE001 - Forward device failures to every owning request.
                for item in active:
                    if not item.result.done():
                        item.result.set_exception(error)
            else:
                for item, result in zip(active, results, strict=True):
                    if not item.result.done():
                        item.result.set_result(result)
            finally:
                self._device_total += perf_counter() - started

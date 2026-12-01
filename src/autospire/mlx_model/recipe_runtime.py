"""Batch ready recipe decisions on a single device thread."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from types import TracebackType
from typing import Self

import mlx.core as mx

from autospire.config import ModelConfig
from autospire.json_types import JSONObject
from autospire.recipes import DecisionRecipes

from .history import CausalCache
from .recipe_policy import (
    PreparedRecipeDecision,
    RecipePolicy,
    RecipeSelection,
    RecipeStep,
)

type Choice = tuple[int, RecipeSelection, float, PreparedRecipeDecision]

# The recipe protocol uses a closed alphabet for relationship types and action operands.
_OPERATIONS = ("buy", "choose", "discard", "divine", "end_turn", "leave", "open_chest",
               "skip_reward", "take_reward", "travel", "use")
_ROLES = ("bundle", "choice", "col", "leave_scope", "map_node", "reward", "reward_alternative",
          "reward_card", "row", "shop_entry", "source", "target", "target_preview", "tool", "x", "y")
_CATEGORIES = ("big", "rewards", "room", "small")
_RELATIONS = ("affliction", "alternative", "boss", "bundle_card", "candidate", "card_group", "choice_candidate",
              "choice_card", "choice_cell", "enchantment", "enchantment_preview", "event", "held_card", "hover_card", "intent",
              "map_child", "orb", "parameter", "pet", "potion", "power", "preview_target", "relic", "reward_card",
              "sly_gold_candidate", "target_damage", "target_highlight", "transform_preview", "unupgraded_preview",
              "upgrade_preview")


def recipe_policy(table_size: int, config: ModelConfig) -> RecipePolicy:
    model = RecipePolicy(
        table_size, config.width, operations=_OPERATIONS, roles=_ROLES, categories=_CATEGORIES,
        relation_kinds=_RELATIONS, compute_dtype=config.precision, heads=config.heads, layers=config.scene_layers,
        history_architecture=config.history_architecture, history_slots=config.history_slots,
        history_layers=config.history_layers, decoder_layers=config.decoder_layers,
    )
    model.configuration = config
    return model


@dataclass(slots=True)
class _Request:
    prepared: PreparedRecipeDecision
    history: CausalCache | None
    unsettled: tuple[RecipeStep, ...]
    seed: int
    work: int
    queued: float
    result: asyncio.Future[tuple[Choice, CausalCache | None]]


class RecipeActor:
    """The event loop prepares numeric batches while the device thread executes MLX."""

    def __init__(
        self, model: RecipePolicy, *, width: int, wait_seconds: float, work_limit: int,
    ) -> None:
        self.model = model
        self._width = width
        self._producers = width
        self._wait_seconds = wait_seconds
        self._work_limit = work_limit
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-mlx")
        self._ready: asyncio.Queue[_Request | None] = asyncio.Queue()
        self._histories: dict[str, tuple[int, CausalCache | None]] = {}
        self._batches: Counter[int] = Counter()
        self._wait_total = 0.0
        self._preparation_total = 0.0
        self._device_total = 0.0
        self._task: asyncio.Task[None]

    async def __aenter__(self) -> Self:
        self._task = asyncio.create_task(self._dispatch())
        return self

    async def __aexit__(
        self, _kind: type[BaseException] | None, _exception: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self._ready.put_nowait(None)
        try:
            await self._task
        finally:
            self._executor.shutdown()

    async def run[Result](self, work: Callable[[], Result]) -> Result:
        return await asyncio.get_running_loop().run_in_executor(self._executor, work)

    async def __call__(self, run_id: str, decision: DecisionRecipes, steps: Sequence[RecipeStep], seed: int) -> Choice:
        position, history = self._histories.get(run_id, (0, None))
        started = perf_counter()
        prepared = self.model.prepare_decision(decision)
        self._preparation_total += perf_counter() - started
        work = decision.entities.row_count + sum(part.indices.size for part in decision.entities.parts)
        task = _Request(prepared, history, tuple(steps[position:]), seed, work, perf_counter(),
                        asyncio.get_running_loop().create_future())
        self._ready.put_nowait(task)
        choice, history = await task.result
        self._histories[run_id] = len(steps), history
        return choice

    def finish(self, run_id: str) -> None:
        self._histories.pop(run_id, None)

    def metrics(self) -> JSONObject:
        decisions = sum(width * count for width, count in self._batches.items())
        return {
            "batches": self._batches.total(), "requests": decisions,
            "batch_widths": {str(width): count for width, count in sorted(self._batches.items())},
            "maximum_batch_width": max(self._batches, default=0),
            "mean_queue_wait_ms": self._wait_total * 1000 / decisions if decisions else 0.0,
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

    def _sample(self, batch: Sequence[_Request]) -> list[tuple[Choice, CausalCache | None]]:
        histories = self.model.advance_histories(
            tuple(item.history for item in batch), tuple(item.unsettled for item in batch),
        )
        decisions = self.model.decisions(tuple(item.prepared for item in batch), tuple(histories))
        samples = self.model.sample_batch(decisions, tuple(mx.random.key(item.seed) for item in batch))
        return [
            ((sample.command_ordinal, sample.selection, sample.logp.item(), item.prepared), history)
            for item, sample, history in zip(batch, samples, histories, strict=True)
        ]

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

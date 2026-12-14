"""Bounded whole-group admission across frozen native Actor versions."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from autospire.config import TrainingConfig, integer
from autospire.engine.native_rollout import stream_ready
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.json_types import JSONObject
from autospire.recipes import RecipeVocabulary
from autospire.rollouts.qualification import GrpoGroupPlan
from autospire.rollouts.recipe_collection import CollectionError, RecipeCollector, RecipeGroupResult
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.torch_model.visible_round import VisibleRound
from autospire.training.curriculum import CurriculumState

if TYPE_CHECKING:
    from autospire.training.online import _PolicyVersion


@dataclass(frozen=True, slots=True)
class StreamGroup:
    version: _PolicyVersion
    plan: GrpoGroupPlan
    result: RecipeGroupResult


@dataclass(slots=True)
class _Worker:
    actor: RecipeActor
    visible: VisibleRound | None
    queue: asyncio.Queue[GrpoGroupPlan | None]
    task: asyncio.Task[JSONObject]


class GroupPool:
    """One producer admits groups. Frozen workers keep running after publication."""

    def __init__(
        self, collector: RecipeCollector, vocabulary: RecipeVocabulary, config: TrainingConfig, debug: bool,
        size: int, group_size: int, concurrency: int, seed: int, opened: int,
    ) -> None:
        assert isinstance(vocabulary.message, InstalledVocabulary)
        self.lib = vocabulary.message.lib
        self.collector = collector
        self.vocabulary = vocabulary
        self.config = config
        self.debug = debug
        self.size = size
        self.group_size = group_size
        self.concurrency = concurrency
        self.seed = seed
        self.opened = opened
        self.workers: dict[int, _Worker] = {}
        # Insertion order is the opening order. A pending key remains until
        # selection, even when all its slots have already been recycled.
        self.pending: dict[str, _PolicyVersion] = {}
        self.ready: dict[str, StreamGroup] = {}
        self._free = concurrency
        self._vacancy = asyncio.Event()
        self._changed = asyncio.Event()
        self._feeder: asyncio.Task[None] | None = None
        self._stopping = False

    def _finish(self) -> None:
        self._free += 1
        if self._free >= self.group_size:
            self._vacancy.set()

    def _complete(self, plan: GrpoGroupPlan, result: RecipeGroupResult) -> None:
        key = plan.slots[0].run_id
        if result.scores is None or len(result.scores) != self.group_size:
            raise CollectionError(f"Incomplete streaming group {plan.start.seed}: {result.manifest['grpo']}")
        self.ready[key] = StreamGroup(self.pending[key], plan, result)
        self._changed.set()

    async def start(
        self, version: _PolicyVersion, actor: RecipeActor, visible: VisibleRound | None,
        curriculum: Callable[[], CurriculumState | None], through: int,
    ) -> None:
        # A group started now needs a guaranteed learner slot by its deadline.
        # Also drain completely at the final update and evaluation boundaries.
        limit = min(through, version.completed_rounds + 1 + self.config.max_policy_lag) * self.size
        if self.opened >= limit:
            return
        key = version.optimizer_updates
        if key not in self.workers:
            if visible is not None:
                await actor.run(visible.begin)
            actor.visible_round = visible
            queue: asyncio.Queue[GrpoGroupPlan | None] = asyncio.Queue()
            task = asyncio.create_task(self.collector.stream(
                queue, vocabulary=self.vocabulary, decision_budget=integer(self.config.engine, "decisionBudget"),
                policy_id=version.policy_id, choose=actor, rollout_concurrency=self.concurrency,
                on_group_ready=self._complete, on_slot_finished=self._finish, debug_validation=self.debug,
            ))
            task.add_done_callback(lambda _: self._changed.set())
            self.workers[key] = _Worker(actor, visible, queue, task)
        self._stopping = False
        self._feeder = asyncio.create_task(self._feed(self.workers[key], version, curriculum, limit))
        self._feeder.add_done_callback(lambda _: self._changed.set())

    async def _feed(
        self, worker: _Worker, version: _PolicyVersion, curriculum: Callable[[], CurriculumState | None], limit: int,
    ) -> None:
        while self.opened < limit and not self._stopping:
            self._vacancy.clear()
            count = min(limit - self.opened, self._free // self.group_size)
            if not count:
                await self._vacancy.wait()
                continue
            index, offset = divmod(self.opened, self.size)
            state = curriculum()
            targets = state.targets(index + 1, self.size) if state is not None else (None,) * self.size
            plans = await self.collector.prepare_grpo_round(
                [(f"GRP-{self.seed:X}-{index + 1}-{i + 1}", targets[i])
                 for i in range(offset, min(self.size, offset + count))],
                self.group_size, policy_id=version.policy_id, policy_seed=self.seed,
            )
            for plan in plans:
                self.pending[plan.slots[0].run_id] = version
                self.opened += 1
                self._free -= self.group_size
                worker.queue.put_nowait(plan)

    def _check_tasks(self) -> None:
        if self._feeder is not None and self._feeder.done():
            self._feeder.result()
        for worker in self.workers.values():
            if worker.task.done():
                worker.task.result()

    async def take(self, current: int) -> list[StreamGroup]:
        while True:
            self._changed.clear()
            self._check_tasks()
            if len(self.ready) >= self.size:
                starts = [v.optimizer_updates for v in self.pending.values()]
                complete = [key in self.ready for key in self.pending]
                if stream_ready(self.lib, current, self.config.max_policy_lag, self.size, starts, complete):
                    selected = [key for key in self.pending if key in self.ready][:self.size]
                    # Lag two can leave many long, partly finished groups from
                    # the previous version. Never create more expiring groups
                    # than the next update can fit.
                    if self.config.max_policy_lag == 2 and sum(
                        v.optimizer_updates < current and key not in selected for key, v in self.pending.items()
                    ) > self.size:
                        await self._changed.wait()
                        continue
                    for key in selected:
                        del self.pending[key]
                    return [self.ready.pop(key) for key in selected]
            await self._changed.wait()

    async def snapshot(self, selected: Sequence[StreamGroup]) -> VisibleRound | None:
        snapshots = []
        for key in dict.fromkeys(g.version.optimizer_updates for g in selected):
            worker = self.workers[key]
            if worker.visible is not None:
                snapshots.append(await worker.actor.run(worker.visible.snapshot))
        return VisibleRound.batch(snapshots) if snapshots else None

    async def advance(self, run_learner: Callable[[Callable[[], None]], Awaitable[None]]) -> None:
        """Called after the selected groups' Learner has released its snapshots."""
        self._stopping = True
        self._vacancy.set()
        if self._feeder is not None:
            await self._feeder
            self._feeder = None
        self._check_tasks()
        live = {v.optimizer_updates for v in self.pending.values()}
        for key in self.workers.keys() - live:
            worker = self.workers[key]
            worker.queue.put_nowait(None)
            await worker.task
            worker.actor.visible_round = None
            if worker.visible is not None:
                await run_learner(worker.visible.release)
            del self.workers[key]

    async def close(self) -> None:
        tasks: list[asyncio.Task[JSONObject] | asyncio.Task[None]] = []
        tasks.extend(worker.task for worker in self.workers.values())
        if self._feeder is not None:
            tasks.append(self._feeder)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for worker in self.workers.values():
            worker.actor.visible_round = None
        self.workers.clear()
        self.pending.clear()
        self.ready.clear()

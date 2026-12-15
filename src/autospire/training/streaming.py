"""Bounded whole-group admission on a single shared native Actor and rollout pool."""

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


class GroupPool:
    """One producer admits groups into a single shared Actor and NativeRollout pool."""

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
        self._actor: RecipeActor | None = None
        self._queue: asyncio.Queue[GrpoGroupPlan | None] | None = None
        self._task: asyncio.Task[JSONObject] | None = None
        # VisibleRound buffers keyed by optimizer_updates version, in activation order.
        self._visible_by_version: dict[int, VisibleRound] = {}
        # Insertion order is the opening order. A pending key remains until
        # selection, even when all its slots have already been recycled.
        self.pending: dict[str, _PolicyVersion] = {}
        self.ready: dict[str, StreamGroup] = {}
        self._free = concurrency
        self._vacancy = asyncio.Event()
        self._changed = asyncio.Event()
        self._feeder: asyncio.Task[None] | None = None
        self._stopping = False
        self._release_runs: Callable[[Sequence[str]], None] | None = None
        self._committed_run_ids: list[str] = []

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
        self, version: _PolicyVersion, actor: RecipeActor, visible: Sequence[VisibleRound] | VisibleRound | None,
        curriculum: Callable[[], CurriculumState | None], through: int,
    ) -> None:
        # A group started now needs a guaranteed learner slot by its deadline.
        # Also drain completely at the final update and evaluation boundaries.
        limit = min(through, version.completed_rounds + 1 + self.config.max_policy_lag) * self.size
        if self.opened >= limit:
            return
        self._actor = actor
        key = version.optimizer_updates
        if visible is not None and key not in self._visible_by_version:
            if isinstance(visible, VisibleRound):
                next_visible: VisibleRound | None = visible
            else:
                in_use = set(self._visible_by_version.values())
                next_visible = next((buf for buf in visible if buf not in in_use), None)
                if next_visible is None and visible:
                    raise RuntimeError("No free VisibleRound buffer available in streaming ring")
            if next_visible is not None:
                def activate(target: VisibleRound = next_visible) -> None:
                    target.begin()
                    actor.visible_round = target

                await actor.run(activate)
                self._visible_by_version[key] = next_visible
        if self._task is None:
            self._queue = asyncio.Queue()
            self._task = asyncio.create_task(self.collector.stream(
                self._queue, vocabulary=self.vocabulary, decision_budget=integer(self.config.engine, "decisionBudget"),
                policy_id=None, choose=actor, rollout_concurrency=self.concurrency,
                on_group_ready=self._complete, on_slot_finished=self._finish, debug_validation=self.debug,
                on_release_ready=self._bind_release_runs,
            ))
            self._task.add_done_callback(lambda _: self._changed.set())
        self._stopping = False
        self._feeder = asyncio.create_task(self._feed(version, curriculum, limit))
        self._feeder.add_done_callback(lambda _: self._changed.set())

    async def _feed(
        self, version: _PolicyVersion, curriculum: Callable[[], CurriculumState | None], limit: int,
    ) -> None:
        assert self._queue is not None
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
                self._queue.put_nowait(plan)

    def _check_tasks(self) -> None:
        if self._feeder is not None and self._feeder.done():
            self._feeder.result()
        if self._task is not None and self._task.done():
            self._task.result()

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
                    groups = [self.ready.pop(key) for key in selected]
                    self._committed_run_ids.extend(slot.run_id for g in groups for slot in g.plan.slots)
                    return groups
            await self._changed.wait()

    async def snapshot(self, selected: Sequence[StreamGroup]) -> VisibleRound | None:
        if not self._visible_by_version or self._actor is None:
            return None
        min_start = min(g.version.optimizer_updates for g in selected)
        snapshots = [
            await self._actor.run(visible.snapshot)
            for ver, visible in self._visible_by_version.items()
            if ver >= min_start
        ]
        return VisibleRound.batch(snapshots) if snapshots else None

    def _bind_release_runs(self, fn: Callable[[Sequence[str]], None]) -> None:
        self._release_runs = fn

    async def advance(self, run_learner: Callable[[Callable[[], None]], Awaitable[None]]) -> None:
        """Called after the selected groups' Learner has released its snapshots."""
        if self._committed_run_ids and self._release_runs is not None:
            run_ids = self._committed_run_ids
            self._committed_run_ids = []
            self._release_runs(run_ids)
        self._stopping = True
        self._vacancy.set()
        if self._feeder is not None:
            await self._feeder
            self._feeder = None
        self._check_tasks()
        min_live = min((v.optimizer_updates for v in self.pending.values()), default=None)
        if min_live is None:
            if self._actor is not None:
                actor = self._actor

                def clear_visible() -> None:
                    actor.visible_round = None

                await actor.run(clear_visible)
            for visible in self._visible_by_version.values():
                await run_learner(visible.release)
            self._visible_by_version.clear()
        else:
            for ver in [k for k in self._visible_by_version if k < min_live]:
                visible = self._visible_by_version.pop(ver)
                await run_learner(visible.release)

    async def close(self) -> None:
        tasks: list[asyncio.Task[JSONObject] | asyncio.Task[None]] = []
        if self._task is not None:
            tasks.append(self._task)
        if self._feeder is not None:
            tasks.append(self._feeder)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._actor is not None:
            self._actor.visible_round = None
        self._task = None
        self._queue = None
        self._feeder = None
        self._visible_by_version.clear()
        self.pending.clear()
        self.ready.clear()

"""Over-provisioned soft-lag streaming group pool on a single shared native Actor."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from autospire.config import TrainingConfig, integer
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

_VISIBLE_WINDOW = 3


@dataclass(frozen=True, slots=True)
class StreamGroup:
    version: _PolicyVersion
    plan: GrpoGroupPlan
    result: RecipeGroupResult


class GroupPool:
    """One persistent producer admits over-provisioned groups with soft-lag backpressure."""

    def __init__(
        self, collector: RecipeCollector, vocabulary: RecipeVocabulary, config: TrainingConfig, debug: bool,
        size: int, group_size: int, concurrency: int, seed: int, opened: int, *,
        microbatch_groups: int | None = None,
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
        step = microbatch_groups if microbatch_groups is not None else min(size, max(1, size // 4))
        self.high_water = min(size, 2 * step) if step < size else size
        self.low_water = step if step < size else max(0, size - 1)
        self._actor: RecipeActor | None = None
        self._queue: asyncio.Queue[GrpoGroupPlan | None] | None = None
        self._task: asyncio.Task[JSONObject] | None = None
        # Sliding window of the most recent VisibleRound buffers keyed by optimizer_updates.
        self._visible_by_version: dict[int, VisibleRound] = {}
        # Insertion order is opening order (monotonically non-decreasing optimizer_updates).
        self.pending: dict[str, _PolicyVersion] = {}
        self.ready: dict[str, StreamGroup] = {}
        self._free = concurrency
        self._paused = False
        self._waiting_want = 0
        self._vacancy = asyncio.Event()
        self._changed = asyncio.Event()
        self._feeder: asyncio.Task[None] | None = None
        self._stopping = False
        self._version: _PolicyVersion | None = None
        self._curriculum: Callable[[], CurriculumState | None] = lambda: None
        self._limit = opened
        self._release_runs: Callable[[Sequence[str]], None] | None = None
        self._committed_run_ids: list[str] = []

    def _set_paused(self, paused: bool) -> None:
        if self._paused == paused:
            return
        self._paused = paused
        if self._actor is not None:
            self._actor.set_paused(paused)
        if not paused:
            self._vacancy.set()

    def _sync_pause(self) -> None:
        if self._stopping:
            self._set_paused(False)
            return
        ready = len(self.ready)
        if self._waiting_want > ready:
            self._set_paused(False)
        elif not self._paused and ready >= max(self.high_water, self._waiting_want):
            self._set_paused(True)
        elif self._paused and ready <= self.low_water:
            self._set_paused(False)

    def _finish(self) -> None:
        self._free += 1
        if self._free >= self.group_size:
            self._vacancy.set()

    def _complete(self, plan: GrpoGroupPlan, result: RecipeGroupResult) -> None:
        key = plan.slots[0].run_id
        if result.scores is None or len(result.scores) != self.group_size:
            raise CollectionError(f"Incomplete streaming group {plan.start.seed}: {result.manifest['grpo']}")
        self.ready[key] = StreamGroup(self.pending[key], plan, result)
        self._sync_pause()
        self._changed.set()

    async def start(
        self, version: _PolicyVersion, actor: RecipeActor, visible: Sequence[VisibleRound] | VisibleRound | None,
        curriculum: Callable[[], CurriculumState | None], through: int,
    ) -> None:
        self._version = version
        self._curriculum = curriculum
        self._limit = through * self.size
        self._actor = actor
        key = version.optimizer_updates
        if visible is not None and key not in self._visible_by_version:
            capacity = 1 if isinstance(visible, VisibleRound) else len(visible)
            window = min(self.config.max_policy_lag + 1, _VISIBLE_WINDOW, capacity)
            # Keep at most (window - 1) prior versions before activating the new one.
            while len(self._visible_by_version) >= max(1, window):
                oldest_ver = min(self._visible_by_version)
                del self._visible_by_version[oldest_ver]
            if isinstance(visible, VisibleRound):
                next_visible: VisibleRound | None = None if visible.has_readers() else visible
            else:
                in_use = set(self._visible_by_version.values())
                next_visible = next((buf for buf in visible if buf not in in_use and not buf.has_readers()), None)
            if next_visible is not None:
                def activate(target: VisibleRound = next_visible) -> None:
                    target.begin()
                    actor.visible_round = target

                await actor.run(activate)
                self._visible_by_version[key] = next_visible
            else:
                def clear_writer() -> None:
                    actor.visible_round = None

                await actor.run(clear_writer)
        if self.opened >= self._limit:
            return
        if self._task is None:
            self._queue = asyncio.Queue()
            self._task = asyncio.create_task(self.collector.stream(
                self._queue, vocabulary=self.vocabulary, decision_budget=integer(self.config.engine, "decisionBudget"),
                policy_id=None, choose=actor, rollout_concurrency=self.concurrency,
                on_group_ready=self._complete, on_slot_finished=self._finish, debug_validation=self.debug,
                on_release_ready=self._bind_release_runs,
            ))
            self._task.add_done_callback(lambda _: self._changed.set())
        if self._feeder is None or self._feeder.done():
            if self._feeder is not None:
                self._feeder.result()
            self._stopping = False
            self._feeder = asyncio.create_task(self._feed())
            self._feeder.add_done_callback(lambda _: self._changed.set())
        self._vacancy.set()

    async def _feed(self) -> None:
        assert self._queue is not None
        while not self._stopping:
            self._vacancy.clear()
            version = self._version
            if version is None:
                await self._vacancy.wait()
                continue
            remaining = self._limit - self.opened
            if remaining <= 0:
                await self._vacancy.wait()
                continue
            if self._paused:
                await self._vacancy.wait()
                continue
            free_groups = self._free // self.group_size
            if free_groups <= 0:
                await self._vacancy.wait()
                continue
            wip_cap = max(self.size, self.concurrency // self.group_size)
            credit_cap = wip_cap + self.high_water
            oldest_lag = max(
                (version.optimizer_updates - v.optimizer_updates for v in self.pending.values()),
                default=0,
            )
            if oldest_lag < self.config.max_policy_lag:
                # Decouple active WIP from ready buffer: keep full slot concurrency open
                # while bounded by WIP + high_water ready headroom and hysteresis pause.
                allowed = min(free_groups, max(0, credit_cap - len(self.pending)))
            else:
                # Soft-lag backpressure: pause over-provisioning while guaranteeing enough
                # live groups to finish the current round without deadlock.
                allowed = min(free_groups, max(0, self.size - len(self.pending)))
            count = min(remaining, allowed)
            if count <= 0:
                await self._vacancy.wait()
                continue
            index, offset = divmod(self.opened, self.size)
            state = self._curriculum()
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

    async def take_microbatch(self, count: int) -> list[StreamGroup]:
        """Select up to `count` completed groups in aging-priority (oldest start version first)."""
        self._waiting_want = count
        try:
            while True:
                self._changed.clear()
                self._check_tasks()
                if len(self.ready) >= count:
                    selected = [key for key in self.pending if key in self.ready][:count]
                    for key in selected:
                        del self.pending[key]
                    groups = [self.ready.pop(key) for key in selected]
                    self._waiting_want = 0
                    self._sync_pause()
                    self._vacancy.set()
                    return groups
                self._sync_pause()
                await self._changed.wait()
        finally:
            self._waiting_want = 0

    async def take(self, current: int = 0) -> list[StreamGroup]:
        del current
        groups = await self.take_microbatch(self.size)
        self._committed_run_ids.extend(slot.run_id for g in groups for slot in g.plan.slots)
        return groups

    def release_groups(self, groups: Sequence[StreamGroup]) -> None:
        """Immediately free Rust rollout slots for consumed microbatch groups."""
        if self._release_runs is not None and groups:
            self._release_runs([slot.run_id for g in groups for slot in g.plan.slots])

    async def snapshot(self, selected: Sequence[StreamGroup]) -> VisibleRound | None:
        if not self._visible_by_version or self._actor is None or not selected:
            return None
        min_start = min(g.version.optimizer_updates for g in selected)
        targets = tuple(
            visible for ver, visible in self._visible_by_version.items()
            if ver >= min_start
        )
        if not targets:
            return None
        snapshots = await self._actor.run(lambda: tuple(visible.snapshot() for visible in targets))
        return VisibleRound.batch(snapshots)

    def _bind_release_runs(self, fn: Callable[[Sequence[str]], None]) -> None:
        self._release_runs = fn

    async def advance(self, run_learner: Callable[[Callable[[], None]], Awaitable[None]]) -> None:
        """Release any deferred slots and drain VisibleRound buffers at evaluation/end boundaries."""
        if self._committed_run_ids and self._release_runs is not None:
            run_ids = self._committed_run_ids
            self._committed_run_ids = []
            self._release_runs(run_ids)
        self._check_tasks()
        if not self.pending:
            if self._actor is not None:
                actor = self._actor

                def clear_visible() -> None:
                    actor.visible_round = None

                await actor.run(clear_visible)
            for visible in self._visible_by_version.values():
                if not visible.has_readers():
                    await run_learner(visible.release)
            self._visible_by_version.clear()

    async def close(self) -> None:
        self._stopping = True
        self._set_paused(False)
        self._vacancy.set()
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

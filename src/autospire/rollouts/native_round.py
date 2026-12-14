"""Bridge Rust rollout batches to the actor and settle each complete action exactly once."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import ceil
from time import perf_counter
from typing import TYPE_CHECKING

from autospire.engine.native_rollout import NativeRollout, Root
from autospire.engine.session import RecipeChoicePrefix
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.recipes import RecipeError, RecipeVocabulary
from autospire.representation.recipe_steps import bind_choice_prefixes

from .qualification import GrpoGroupPlan, GrpoSlot
from .recipe_collection import RecipeEpisode, RecipeSample, _Attempt, _Ledger, _milliseconds

if TYPE_CHECKING:
    from autospire.torch_model.recipe_runtime import BatchItem, Choice, RecipeActor

    from .recipe_collection import PreparedRoot


@dataclass(slots=True)
class _Lane:
    plan: GrpoGroupPlan
    slot: GrpoSlot
    ledger: _Ledger | None = None
    sample: RecipeSample | None = None
    prefixes: list[RecipeChoicePrefix] = field(default_factory=list)
    started: float = 0
    finished: bool = False

    def settle(self, root: Root, vocab: RecipeVocabulary, privileged: bool, audit: bool) -> None:
        if root.failure is not None:
            return
        receipt = root.successor()
        if not root.position:
            self.started = perf_counter()
            decision, _ = receipt._bind(vocab, None)
            self.ledger = _Ledger(
                decision, audit=audit, collect_critic_inputs=privileged, character=self.plan.start.character,
                native_opening=receipt,
            )
            self.prefixes.clear()
        else:
            assert self.ledger is not None and self.sample is not None
            decision, continuity = receipt._bind(vocab, self.ledger.current)
            prefixes = bind_choice_prefixes(self.sample[1], [v.legal for v in self.prefixes]) if self.prefixes else ()
            self.ledger.commit(decision, receipt, continuity, self.sample, root.position, None, choice_prefixes=prefixes)
            self.prefixes.clear()
        self.sample = None
        if privileged:
            self.ledger.current_critic_inputs = root.critic()

    def request(self, root: Root) -> BatchItem:
        def publish(picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
            view = root.prefix(picks, target)
            self.prefixes.append(view)
            return view

        assert self.ledger is not None
        return (
            self.slot.run_id, self.ledger.current, self.ledger.steps, self.slot.seed(self.ledger.substantive),
            publish, self.plan.start.character,
        )

    def finish(self, root: Root, critic: tuple[str, int] | None) -> _Attempt:
        start = self.plan.start
        row: JSONObject = {
            "run_id": self.slot.run_id, "seed": start.seed, "character": start.character,
            "ascension": start.ascension, "wall_ms": _milliseconds(self.started) if self.started else 0,
            "failure": root.failure, "stop": "terminal" if root.failure is None else "interrupted",
        }
        if root.failure is not None:
            if root.failure == "budget":
                row["stop"] = "budget"
            return _Attempt(row)
        ledger = self.ledger
        assert ledger is not None and ledger.outcome is not None
        row["counts"] = {
            "substantive": ledger.substantive, "trusted_successors": ledger.count,
            "native_steps": ledger.native_steps, "native_forced_steps": ledger.native_forced_steps,
        }
        row["last_verified_native_step"] = {"revision": ledger.count, "native_revision": ledger.current.revision}
        trajectory = root.trajectory(ledger.steps)
        logps = trajectory.logps(ledger.steps)
        if ledger.evidence is not None:
            ledger.audit_behavior()
            if logps != tuple(ledger.logps):
                raise RecipeError("Native trajectory disagrees with sampled behavior")
        move_id, count = critic or (None, 0)
        return _Attempt(row, RecipeEpisode(
            self.slot.run_id, tuple(ledger.steps), logps, ledger.outcome, ledger.progress.total(),
            start.ascension, self.plan.policy_id, None if ledger.critic_inputs is None else tuple(ledger.critic_inputs),
            move_id, count, None if ledger.critic_credit is None else tuple(ledger.critic_credit), trajectory,
        ))


def _starts(lanes: Sequence[_Lane]) -> list[tuple[str, str, int]]:
    return [(lane.plan.start.character, lane.plan.start.seed, lane.plan.start.ascension) for lane in lanes]


@dataclass(slots=True)
class Stream:
    refills: AsyncIterator[Sequence[GrpoGroupPlan]]
    on_slot_finished: Callable[[], None]
    on_sealed: Callable[[GrpoGroupPlan, list[tuple[_Attempt, str | None]]], None]


async def capture(
    plans: Sequence[GrpoGroupPlan], vocabulary: RecipeVocabulary, actor: RecipeActor, *,
    capacity: int, timeout: float, budget: int, critic: tuple[str, int] | None,
    audit: bool, executor: ThreadPoolExecutor, on_finished: Callable[[int], None] | None,
    on_producers: Callable[[int], None] | None, finish: Callable[[str], None] | None,
    stream: Stream | None = None,
) -> tuple[dict[str, tuple[_Attempt, str | None]], JSONObject]:
    lanes = [_Lane(plan, slot) for plan in plans for slot in plan.slots]
    assert isinstance(vocabulary.message, InstalledVocabulary)
    workers = host_workers()
    engine = NativeRollout(
        vocabulary.message, _starts(lanes), workers=workers.rust, privileged=critic is not None,
        timeout_ms=max(1, int(timeout * 1000)), max_steps=budget, retries=1, capacity=capacity,
    )
    loop = asyncio.get_running_loop()
    completed: dict[str, tuple[_Attempt, str | None]] = {}

    # Only leased nonterminal slots need feedback. A submission wakes the
    # consumer even when its originating batch still has unfinished choices.
    leased = finished = 0
    submitted = asyncio.Event()
    actor.set_producers(min(capacity, len(lanes)))
    accepting = stream is not None

    async def refill(source: Stream) -> None:
        nonlocal accepting
        async for new_plans in source.refills:
            added = [_Lane(plan, slot) for plan in new_plans for slot in plan.slots]
            engine.extend(_starts(added))
            lanes.extend(added)
            actor.set_producers(min(capacity, len(lanes) - finished))
            submitted.set()
        accepting = False
        submitted.set()

    def release(count: int) -> None:
        nonlocal leased
        leased -= count
        submitted.set()

    def settle(
        batch: list[Root],
    ) -> tuple[list[Root], list[PreparedRoot], list[tuple[Root, _Attempt]], list[tuple[Root, str]]]:
        prepared = []
        active = []
        ended = []
        failed = []
        for root in batch:
            lane = lanes[root.slot]
            try:
                lane.settle(root, vocabulary, critic is not None, audit)
                if root.failure is None and not root.view.outcome:
                    assert lane.ledger is not None
                    steps = lane.ledger.steps
                    layout = steps[-1].after_scene if steps else None
                    prepared.append(actor.prepare_root(lane.ledger.current, layout, lane.plan.start.character))
            except (EngineError, RecipeError) as error:
                if root.view.outcome:
                    # A terminal trajectory is sealed. Audit errors must abort the update.
                    raise
                failed.append((root, str(error)))
                continue
            if root.failure is not None or root.view.outcome:
                ended.append((root, lane.finish(root, critic)))
            else:
                active.append(root)
        return active, prepared, ended, failed

    async def process(batch: list[Root]) -> None:
        roots, prepared, ended, failures = await loop.run_in_executor(executor, settle, batch)
        if failures:
            engine.submit([r for r, _ in failures], [reason for _, reason in failures])
            release(len(failures))
        for root, result in ended:
            lane = lanes[root.slot]
            name = lane.slot.run_id
            completed[name] = result, root.retry_reason
            if finish is not None:
                finish(name)
            lane.finished = True
            if on_finished is not None:
                on_finished(len(completed))
            if stream is not None:
                lane.ledger = None
                plan = lane.plan
                if all(slot.run_id in completed for slot in plan.slots):
                    stream.on_sealed(plan, [completed.pop(slot.run_id) for slot in plan.slots])
        if not roots:
            return
        for root in roots:
            if not root.position and root.attempt:
                actor.finish(lanes[root.slot].slot.run_id)

        def submit(results: list[tuple[int, Choice | str]]) -> None:
            feedback: list[tuple[int, tuple[int, ...] | None, float] | str] = []
            selected = []
            for i, choice in results:
                root = roots[i]
                selected.append(root)
                if isinstance(choice, str):
                    feedback.append(choice)
                else:
                    lanes[root.slot].sample = choice
                    feedback.append(choice[:3])
            engine.submit(selected, feedback)
            release(len(selected))

        await actor.sample_batch([lanes[r.slot].request(r) for r in roots], prepared, submit=submit)

    try:
        async with asyncio.TaskGroup() as group:
            if stream is not None:
                group.create_task(refill(stream))
            while accepting or not engine.done:
                available = min(capacity, len(lanes) - finished) - leased
                if not available:
                    submitted.clear()
                    await submitted.wait()
                    continue
                width = min(actor.batch_width, available)
                # Block only until the first completion with other work in flight.
                # Keep both settlement workers available while Rust is advancing.
                batch = await asyncio.to_thread(
                    engine.take, width, 0 if leased else actor.batch_wait_seconds * 1000, wait_for_first=True,
                )
                # Rust refills terminal lanes immediately. Reclaim Actor slots
                # before a replacement can overtake slow trajectory settlement.
                terminal = 0
                for root in batch:
                    if root.failure is not None or root.view.outcome:
                        actor.release_slot(lanes[root.slot].slot.run_id)
                        terminal += 1
                        if stream is not None:
                            stream.on_slot_finished()
                leased += len(batch) - terminal
                finished += terminal
                if terminal and len(lanes) - finished < capacity:
                    actor.set_producers(len(lanes) - finished)
                    if on_producers is not None:
                        on_producers(len(lanes) - finished)
                # Split settlement only across available workers, independently
                # of device width. The actor coalesces their results.
                stride = ceil(len(batch) / workers.settle) if len(batch) == available else len(batch)
                for start in range(0, len(batch), stride):
                    group.create_task(process(batch[start:start + stride]))
        return completed, dict(engine.stats())
    finally:
        if finish is not None:
            for lane in lanes:
                if not lane.finished:
                    finish(lane.slot.run_id)
        await asyncio.to_thread(engine.close)

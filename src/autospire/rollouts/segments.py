"""Synchronous GAE collection with paused native games and bounded settled history."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from types import TracebackType
from typing import Protocol, Self

from autospire.critic_inputs import CriticInputs
from autospire.engine import RunTarget
from autospire.engine.session import EffectiveStart, EngineLease
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import DecisionRecipes, RecipeError, RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.training.critic_credit import CriticCreditStep

from .qualification import online_policy_seed
from .recipe_collection import (
    CollectionError,
    RecipeCollector,
    _identifier,
    _Ledger,
    _NativeChooser,
    _opening_ledger,
    _play_native,
)
from .trajectory import ArchiveOutcome, NativeMilestones, native_progress_score

HISTORY_PREFIX = 32


class _Actor(_NativeChooser, Protocol):
    async def prime_histories(self, histories: Sequence[tuple[str, Sequence[RecipeStep]]]) -> None: ...

    def finish(self, run_id: str) -> None: ...


@dataclass(frozen=True, slots=True)
class Segment:
    """One uninterrupted run within a slot's horizon. Only steps have training targets."""

    run_id: str
    seed: str
    character: str
    ascension: int
    steps: tuple[RecipeStep, ...]
    history_prefix: tuple[RecipeStep, ...]
    behavior_logps: tuple[float, ...]
    critic_inputs: tuple[CriticInputs, ...]
    critic_credit: tuple[CriticCreditStep, ...]
    score: float
    progress: NativeMilestones
    outcome: ArchiveOutcome | None
    next_decision: DecisionRecipes | None
    next_critic_inputs: CriticInputs | None
    budget_exhausted: bool


@dataclass(slots=True)
class _Game:
    lease: EngineLease
    run_id: str
    start: EffectiveStart
    ledger: _Ledger


class SegmentCollector:
    """Own one lease per live game on a dedicated collector, never across a restart."""

    def __init__(
        self, collector: RecipeCollector, vocabulary: RecipeVocabulary, *, concurrency: int,
        decision_budget: int, training_seed: int, debug_validation: bool = False,
    ) -> None:
        if not collector._collect_critic_inputs:
            raise CollectionError("GAE requires critic inputs")
        if not 0 < concurrency <= collector.concurrency or decision_budget < 1:
            raise CollectionError("GAE requires positive per-game budget and available slots")
        self._collector = collector
        self._vocabulary = vocabulary
        self._budget = decision_budget
        self._seed = training_seed
        self._audit = debug_validation
        self._games: list[_Game | None] = [None] * concurrency

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None,
    ) -> None:
        await self._release_games()

    async def _release_games(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            for slot, game in enumerate(self._games):
                if game is not None:
                    self._games[slot] = None
                    tasks.create_task(game.lease.release(reuse=False))

    async def collect(
        self, actor: _Actor, *, round_index: int, horizon: int, targets: Iterator[RunTarget | None],
    ) -> tuple[Segment, ...]:
        if horizon < 1 or round_index < 1:
            raise CollectionError("GAE requires a positive round and horizon")
        histories = [(game.run_id, tuple(game.ledger.steps)) for game in self._games if game is not None]
        primed: dict[int, str] = {}

        async def run(slot: int) -> list[Segment]:
            primed.pop(slot, None)  # This lane now owns finish(), including on cancellation.
            return await self._lane(actor, slot, round_index, horizon, targets)

        try:
            if histories:
                await actor.prime_histories(histories)
                primed = {slot: game.run_id for slot, game in enumerate(self._games) if game is not None}
            async with asyncio.TaskGroup() as tasks:
                lanes = [tasks.create_task(run(slot)) for slot in range(len(self._games))]
        except BaseException:
            # A partial round has no valid continuation under the next policy.
            for run_id in primed.values():
                actor.finish(run_id)
            await self._release_games()
            raise
        return tuple(piece for lane in lanes for piece in lane.result())

    async def _open(self, seed: str, target: RunTarget | None) -> _Game:
        lease = await self._collector._pool.acquire()
        try:
            opening = await lease.start_recipe_run(seed, self._vocabulary, critic_inputs=True, target=target)
            _, move_count = self._collector._register_critic_vocabulary(lease.session)
            ledger = _opening_ledger(opening, self._vocabulary, native=True, audit=self._audit, critic_inputs=True)
            assert isinstance(opening.body, RecipeWireReply)
            if issues := opening.body.successors[0].collection_issues:
                raise CollectionError(", ".join(issues))
            ledger.current_critic_inputs = opening.body.bind_critic_inputs(
                self._vocabulary, ledger.current, requested=True, move_count=move_count,
            )
            return _Game(lease, _identifier(), opening.effective, ledger)
        except BaseException:
            await lease.release(reuse=False)
            raise

    async def _lane(
        self, actor: _Actor, slot: int, round_index: int, remaining: int, targets: Iterator[RunTarget | None],
    ) -> list[Segment]:
        results: list[Segment] = []
        opened = 0
        empty = 0
        while remaining:
            game = self._games[slot]
            if game is None:
                opened += 1
                seed = f"GAE-{self._seed:X}-{round_index}-{slot}-{opened}"
                self._games[slot] = game = await self._open(seed, next(targets))
            if game.ledger.outcome is None:
                try:
                    segment = await self._piece(actor, game, slot, remaining)
                finally:
                    # The next frozen actor must encode even the prefix with its own weights.
                    actor.finish(game.run_id)
                results.append(segment)
                empty = 0
                remaining -= len(segment.steps)
                if segment.outcome is None and not segment.budget_exhausted:
                    break
            else:
                empty += 1
                if empty >= 32:
                    raise CollectionError("GAE received 32 consecutive openings without decisions")
            self._games[slot] = None
            await game.lease.release(reuse=game.lease.session.can_reuse)
        return results

    async def _piece(self, actor: _Actor, game: _Game, slot: int, remaining: int) -> Segment:
        ledger, session, start = game.ledger, game.lease.session, game.start
        prefix = tuple(ledger.steps)
        limit = min(self._budget, ledger.substantive + remaining)

        stop, detail = await _play_native(
            session, ledger, self._vocabulary, game.run_id, limit, actor,
            partial(online_policy_seed, self._seed, slot, 0, start.seed),
            character=start.character, executor=self._collector._lanes,
        )
        if stop not in ("terminal", "budget"):
            raise CollectionError(f"GAE {start.seed} stopped at {stop}: {detail}")
        steps = tuple(ledger.steps[len(prefix):])
        if not steps or ledger.pending is not None or (ledger.outcome is None and ledger.substantive != limit):
            raise CollectionError("Incomplete GAE decision boundary")
        behavior = session.take_trajectory().logps(steps)
        if self._audit:
            ledger.audit_behavior(prefix=len(prefix))
            if behavior != tuple(ledger.logps):
                raise RecipeError("Native trajectory disagrees with sampled behavior")
        progress = ledger.progress.total()
        if progress is None or ledger.critic_credit is None or ledger.critic_inputs is None:
            raise CollectionError("GAE requires known progress and critic supervision")
        inputs = tuple(item for item in ledger.critic_inputs if item is not None)
        terminal = ledger.outcome is not None
        if len(inputs) != len(steps) or len(ledger.critic_credit) != len(steps):
            raise CollectionError("GAE step and critic inputs disagree")
        if not terminal and ledger.current_critic_inputs is None:
            raise CollectionError("GAE bootstrap needs the next decision's critic inputs")
        result = Segment(
            game.run_id, start.seed, start.character, start.ascension, steps, prefix, behavior, inputs,
            tuple(ledger.critic_credit), native_progress_score(progress), progress, ledger.outcome,
            None if terminal else ledger.current, ledger.current_critic_inputs, not terminal and limit == self._budget,
        )
        # Keep absolute game progress, battle ordinal and RNG counter. The learner
        # sees only fresh decisions and a bounded, loss-free causal context.
        ledger.steps = ledger.steps[-HISTORY_PREFIX:]
        ledger.critic_inputs.clear()
        ledger.critic_credit.clear()
        ledger.logps.clear()
        if ledger.evidence is not None:
            ledger.evidence.clear()
        return result

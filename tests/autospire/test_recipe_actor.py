"""Exercise RecipeActor run-owned history isolation and concurrent choice batching."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from struct import pack
from threading import Event

import mlx.core as mx
import pytest

from autospire import public_decision_pb as wire
from autospire.config import ModelConfig
from autospire.engine.session import RecipeChoicePrefix
from autospire.mlx_model.history import CausalCache
from autospire.mlx_model.recipe_policy import RecipePrefixRequest
from autospire.mlx_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.recipes import DecisionRecipes
from autospire.representation.recipe_steps import (
    RecipeChoiceToken,
    RecipeStep,
    RecipeTargets,
    bind_choice_prefixes,
)


def _decision(vocabulary_id: str, table_size: int, revision: str, index: int) -> DecisionRecipes:
    frame = wire.DecisionRecipes(
        revision=revision, vocabulary_id=vocabulary_id,
        entities=wire.RecipeRows(row_count=1, offsets_u32=pack("<II", 0, 1), indices_u32=pack("<I", index)),
        routes=wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="end_turn", command_ordinal=0),
            wire.RecipeActionRoute(operation="leave", command_ordinal=1),
        ]),
    )
    return DecisionRecipes.from_wire(frame, revision=revision, table_size=table_size)


async def _unexpected_prefix(route: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
    raise AssertionError(f"Finite fixture requested prefix {route}, {picks}, {target}")


@pytest.mark.metal
def test_recipe_actor_keeps_history_owned_by_the_run_through_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))
    mx.eval(model.parameters())
    opening, middle, current = (_decision("test", 8, f"r{i}", i) for i in range(3))
    first = RecipeStep(opening, 0, None, RecipeTargets((0,), middle.entities, (0,)), after=middle)
    second = RecipeStep(middle, 1, None, RecipeTargets((0,), current.entities, (0,)), after=current)

    async def exercise() -> None:
        entered = asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()
        observed: list[tuple[CausalCache | None, tuple[RecipeStep, ...], CausalCache | None]] = []
        advance = model.advance_histories

        def observe(
            histories: Sequence[CausalCache | None], steps: Sequence[Sequence[RecipeStep]],
        ) -> list[CausalCache | None]:
            prior, = histories
            suffix, = steps
            if suffix == (second,) and not release.is_set():
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5), "cancelled request did not release the device thread"
            result = advance(histories, steps)
            after, = result
            observed.append((prior, tuple(suffix), after))
            return result

        monkeypatch.setattr(model, "advance_histories", observe)
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=32) as actor:
            choice = await actor("first", middle, (first,), 1, _unexpected_prefix)
            assert choice[3].decision is middle
            interrupted = asyncio.create_task(actor("first", current, (first, second), 2, _unexpected_prefix))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                interrupted.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await interrupted
                independent = asyncio.create_task(actor("second", opening, (), 3, _unexpected_prefix))
            finally:
                release.set()
            assert (await independent)[3].decision is opening
            await actor("first", current, (first, second), 2, _unexpected_prefix)
            actor.finish("first")
            await actor("first", current, (first, second), 2, _unexpected_prefix)

        initial, cancelled, independent_call, retried, restarted = observed
        assert initial[:2] == (None, (first,))
        first_cache = initial[2]
        assert first_cache is not None
        assert cancelled[0] is retried[0] is first_cache
        assert cancelled[1] == retried[1] == (second,)
        assert independent_call == (None, (), None)
        assert restarted[:2] == (None, (first, second))

    asyncio.run(exercise())


@pytest.mark.metal
def test_recipe_actor_batches_choice_lanes_while_native_publication_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))
    mx.eval(model.parameters())
    initial = _decision("test", 8, "start", 0)
    frame = wire.DecisionRecipes(
        vocabulary_id="test",
        entities=wire.RecipeRows(
            row_count=2, offsets_u32=pack("<III", 0, 1, 2), indices_u32=pack("<II", 1, 2),
        ),
        routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[0, 1], minimum=2, maximum=2, ordered=True)),
    )
    selections = []
    for revision in ("first", "second"):
        frame.revision = revision
        selections.append(DecisionRecipes.from_wire(frame, revision=revision, table_size=8))
    settled = RecipeStep(initial, 0, None, RecipeTargets((0,), selections[0].entities, (0,)), after=selections[0])
    scored: list[tuple[RecipePrefixRequest, ...]] = []
    sample_prefixes = model.sample_prefixes

    def observe(requests: Sequence[RecipePrefixRequest]) -> tuple[tuple[RecipeChoiceToken, mx.array], ...]:
        scored.append(tuple(requests))
        return sample_prefixes(requests)

    monkeypatch.setattr(model, "sample_prefixes", observe)

    async def exercise() -> None:
        waiting = asyncio.Event()
        publish = asyncio.Event()
        observed: dict[str, list[tuple[tuple[int, ...], int | None]]] = {decision.revision: [] for decision in selections}

        async def run_choice(decision: DecisionRecipes, actor: RecipeActor, seed: int) -> tuple[int, ...]:
            published: list[RecipeChoicePrefix] = []

            async def publish_prefix(route: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
                assert route == 0
                observed[decision.revision].append((picks, target))
                legal: tuple[RecipeChoiceToken, ...]
                if target is None:
                    if all(observed.values()):
                        waiting.set()
                    await publish.wait()
                    legal = (1,) if decision.revision == "first" else (0, 1)
                else:
                    picks = (*picks, target)
                    legal = (1 - picks[0],) if len(picks) == 1 else ("submit",)
                prefix = RecipeChoicePrefix(picks, legal)
                published.append(prefix)
                return prefix

            ordinal, picks, behavior, prepared = await actor(decision.revision, decision, (settled,), seed, publish_prefix)
            assert ordinal == 0 and picks in ((0, 1), (1, 0)) and prepared.decision is decision
            if decision.revision == "first":
                assert picks == (1, 0) and behavior == 0
            position, cache = actor._histories[decision.revision]
            assert position == 1 and cache is not None
            prefixes = bind_choice_prefixes(picks, [view.legal for view in published])
            expected = await actor.run(lambda: model.action_logp_and_entropy(
                model.decisions((prepared,), (cache,))[0], ordinal, picks, choice_prefixes=prefixes,
            )[0].item())
            assert behavior == pytest.approx(expected, abs=1e-6)
            assert observed[decision.revision] == [((), None), ((), picks[0]), (picks[:1], picks[1])]
            return picks

        async with RecipeActor(model, width=2, wait_seconds=0.02, work_limit=32) as actor, asyncio.TaskGroup() as tasks:
            for seed, decision in enumerate(selections, start=1):
                tasks.create_task(run_choice(decision, actor, seed))
            try:
                await asyncio.wait_for(waiting.wait(), 5)
                independent = await asyncio.wait_for(actor("finite", initial, (), 0, _unexpected_prefix), 5)
                assert independent[3].decision is initial
            finally:
                publish.set()

    asyncio.run(exercise())
    assert any(len(batch) == 2 for batch in scored)
    for decision in selections:
        requests = [request for batch in scored for request in batch if request[0].prepared.decision is decision]
        assert [len(picks) for _, _, picks, _, _ in requests] == [0, 1, 2]
        assert all(request[0] is requests[0][0] for request in requests)
        assert requests[0][3] == ((1,) if decision.revision == "first" else (0, 1))

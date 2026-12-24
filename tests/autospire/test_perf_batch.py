"""Exercise Actor batching with CPU work and simulated device handoffs."""

import asyncio
from threading import Barrier

import pytest

from autospire.config import ModelConfig
from autospire.recipes import DecisionRecipes, RecipeAction
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from tests.autospire.conftest import native_decision


def _frame() -> DecisionRecipes:
    actions = (RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))
    return native_decision("scene", [[1]], actions=actions)


def test_prepared_roots_charge_only_actor_inputs_against_the_work_limit() -> None:
    async def exercise() -> None:
        model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
        actions = (RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))
        frame = native_decision("battle", [[1], [2], [3]], sections=(("combat", 1), ("deck", 2)), actions=actions)
        async with asyncio.timeout(5), RecipeActor(model, width=4, wait_seconds=30, work_limit=4) as actor:
            # One input row and one embedding per root. The permanent deck
            # never enters the combat batch and should not force singletons.
            prepared = actor.prepare_root(frame, None, None)
            await asyncio.gather(*(actor(str(i), frame, (), i, prepared=prepared) for i in range(4)))
            assert actor.metrics()["batch_widths"] == {"2": 2}
            assert actor.metrics()["batch_triggers"] == {"work_limit": 2}

    asyncio.run(exercise())


def test_actor_coalesces_larger_roots_and_drains_remaining_producers(monkeypatch: pytest.MonkeyPatch) -> None:
    async def exercise() -> None:
        model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
        frame = _frame()
        async with asyncio.timeout(5), RecipeActor(model, width=64, wait_seconds=30, work_limit=65536) as actor:
            actor.set_producers(128)
            checked = asyncio.Event()
            loop = asyncio.get_running_loop()
            take = actor._take

            def observe(width, cutoff):
                ids = take(width, cutoff)
                loop.call_soon_threadsafe(checked.set)
                return ids

            monkeypatch.setattr(actor, "_take", observe)
            with actor._cond:
                head = [actor._enqueue_root(str(i), frame, (), i, None) for i in range(32)]
            await checked.wait()
            with actor._cond:
                assert len(actor._pending) == 32
                head.extend(actor._enqueue_root(str(i), frame, (), i, None) for i in range(32, 48))
            await asyncio.gather(*head)
            tail = [actor._enqueue_root(str(i), frame, (), i, None) for i in range(48, 51)]
            actor.set_producers(3)
            await asyncio.gather(*tail)
            assert actor.metrics()["batch_widths"] == {"3": 1, "48": 1}

    asyncio.run(exercise())


def test_parallel_host_packing_keeps_only_two_device_replays_in_flight(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_PREPARE_WORKERS", "3")
    together = Barrier(3, timeout=2)
    events = []

    class Graphs:
        def __init__(self) -> None:
            self._next = 0

        def prepare(self, plan):
            together.wait()
            slot = self._next
            self._next += 1
            return slot

        def launch(self, slot, items, visible):
            events.append(("launch", slot))
            return slot, items

        def finish(self, flight):
            slot, items = flight
            events.append(("finish", slot))
            return [(0, -0.5, item) for item in items]

    async def exercise() -> None:
        model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
        frame = _frame()
        async with asyncio.timeout(5), RecipeActor(model, width=1, wait_seconds=0, work_limit=128, concurrency=3) as actor:
            monkeypatch.setattr(actor, "graphs", Graphs())
            dispatch = actor._dispatch_ready

            def dispatch_together(ready, *, packing):
                # Force the burst where all host plans become available together.
                return None if packing else dispatch(ready, packing=packing)

            monkeypatch.setattr(actor, "_dispatch_ready", dispatch_together)
            await asyncio.gather(*(actor(str(i), frame, (), i) for i in range(3)))
            assert [kind for kind, _ in events] == ["launch", "launch", "finish", "launch", "finish", "finish"]
            assert sorted(slot for kind, slot in events if kind == "finish") == [0, 1, 2]

    asyncio.run(exercise())

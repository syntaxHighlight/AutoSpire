"""Exercise RecipeActor run-owned history isolation and concurrent choice batching."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from struct import pack
from threading import Event, current_thread

import pytest
import torch

from autospire import public_decision_pb as wire
from autospire.config import ModelConfig
from autospire.engine.session import RecipeChoicePrefix
from autospire.recipes import DecisionRecipes
from autospire.representation.recipe_steps import (
    RecipeChoiceToken,
    RecipeStep,
    RecipeTargets,
    bind_choice_prefixes,
)
from autospire.torch_model.history import CausalCache
from autospire.torch_model.recipe_policy import RecipePrefixRequest, split_rng_key
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy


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


def test_recipe_actor_keeps_history_owned_by_the_run_through_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))
    opening, middle, current = (_decision("test", 8, f"r{i}", i) for i in range(3))
    first = RecipeStep(opening, 0, None, RecipeTargets((0,), middle.entities, (0,)), after=middle)
    second = RecipeStep(middle, 1, None, RecipeTargets((0,), current.entities, (0,)), after=current)

    async def exercise() -> None:
        entered = asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()
        observed: list[tuple[CausalCache | None, tuple[RecipeStep, ...], CausalCache | None]] = []
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=32) as actor:
            sample = actor._sample

            def observe(batch, packed):
                request, = batch
                prior, suffix = request.inputs.history, request.inputs.unsettled
                if suffix == (second,) and not release.is_set():
                    loop.call_soon_threadsafe(entered.set)
                    assert release.wait(5), "cancelled request did not release the device thread"
                draws = sample(batch, packed)
                observed.append((prior, suffix, draws[0].state.history))
                return draws

            monkeypatch.setattr(actor, "_sample", observe)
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


def test_recipe_actor_batches_choice_lanes_while_native_publication_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))
    initial = _decision("test", 8, "start", 0)
    frame = wire.DecisionRecipes(
        vocabulary_id="test",
        entities=wire.RecipeRows(
            row_count=2, offsets_u32=pack("<III", 0, 1, 2), indices_u32=pack("<II", 1, 2),
        ),
        routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[0, 1], minimum=1, maximum=2, ordered=True)),
    )
    selections = []
    for revision in ("first", "second", "third"):
        frame.revision = revision
        selections.append(DecisionRecipes.from_wire(frame, revision=revision, table_size=8))
    settled = RecipeStep(initial, 0, None, RecipeTargets((0,), selections[0].entities, (0,)), after=selections[0])
    scored: list[tuple[RecipePrefixRequest, ...]] = []
    sample_prefixes = model.sample_prefixes

    def observe(requests: Sequence[RecipePrefixRequest], **kwargs) -> tuple[tuple[RecipeChoiceToken, torch.Tensor], ...]:
        scored.append(tuple(requests))
        return sample_prefixes(requests, **kwargs)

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
                    if decision.revision == "first" and len(picks) == 1:
                        legal = (0, "submit")
                prefix = RecipeChoicePrefix(picks, legal)
                published.append(prefix)
                return prefix

            ordinal, picks, behavior, prepared = await actor(decision.revision, decision, (settled,), seed, publish_prefix)
            assert ordinal == 0 and picks in ((0, 1), (1, 0), (1,)) and prepared.decision is decision
            if decision.revision == "first":
                assert picks[0] == 1
            position, cache = actor._histories[decision.revision]
            assert position == 1 and cache is not None
            prefixes = bind_choice_prefixes(picks, [view.legal for view in published])
            expected = await actor.run(lambda: model.action_logp_and_entropy(
                model.decisions((prepared,), (cache,))[0], ordinal, picks, choice_prefixes=prefixes,
            )[0].item())
            assert behavior == pytest.approx(expected, abs=1e-6)
            assert observed[decision.revision] == [((), None), *((picks[:i], pick) for i, pick in enumerate(picks))]
            return picks

        async with RecipeActor(model, width=3, wait_seconds=0.02, work_limit=32) as actor, asyncio.TaskGroup() as tasks:
            for seed, decision in enumerate(selections, start=1):
                tasks.create_task(run_choice(decision, actor, seed))
            try:
                await asyncio.wait_for(waiting.wait(), 5)
                independent = await asyncio.wait_for(actor("finite", initial, (), 0, _unexpected_prefix), 5)
                assert independent[3].decision is initial
            finally:
                publish.set()

    asyncio.run(exercise())
    assert any(len(batch) >= 2 for batch in scored)
    for seed, decision in enumerate(selections, 1):
        requests = [request for batch in scored for request in batch if request[0].prepared.decision is decision]
        (request,) = requests
        key, _ = split_rng_key(seed)  # root
        if decision.revision == "first":
            key, _ = split_rng_key(key)  # forced pick
            assert request[2:4] == ((1,), (0, "submit"))
        else:
            assert request[2:4] == ((), (0, 1))
        assert request[4] == split_rng_key(key)[1]


def test_recipe_actor_counts_overlapping_prepare_and_sample_service(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    opening = _decision("test", 8, "opening", 0)
    current = _decision("test", 8, "current", 1)
    settled = RecipeStep(opening, 0, None, RecipeTargets((0,), current.entities, (0,)), after=current)
    # Advance one shared virtual clock only inside the controlled work intervals.
    now = 0
    monkeypatch.setattr("autospire.torch_model.recipe_runtime.perf_counter", lambda: now)

    async def exercise() -> None:
        nonlocal now
        loop = asyncio.get_running_loop()
        sampling = asyncio.Event()
        overlap = Event()
        prepare = model.prepare_decision
        pack_history = model.prepare_settled_steps
        sample = model.sample_roots_arrays

        def prepare_root(decision, **kwargs):
            nonlocal now
            if decision is current:
                now += 1
            else:
                now += 5
                overlap.set()
            return prepare(decision, **kwargs)

        def prepare_history(steps):
            nonlocal now
            now += 2
            return pack_history(steps)

        def sample_roots(states, keys, **kwargs):
            nonlocal now
            if not overlap.is_set():
                loop.call_soon_threadsafe(sampling.set)
                assert overlap.wait(5), "second root did not start while the first sample was in flight"
            else:
                now += 3
            return sample(states, keys, **kwargs)

        monkeypatch.setattr(model, "prepare_decision", prepare_root)
        monkeypatch.setattr(model, "prepare_settled_steps", prepare_history)
        monkeypatch.setattr(model, "sample_roots_arrays", sample_roots)
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=32) as actor:
            submit = loop.run_in_executor
            dispatch_delays = iter((1, 2))  # first batch (root + history), sample

            def delayed_submit(executor, work, *args):
                nonlocal now
                now += next(dispatch_delays, 0)
                return submit(executor, work, *args)

            monkeypatch.setattr(loop, "run_in_executor", delayed_submit)
            empty = actor.metrics()
            started = now
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(actor("first", current, (settled,), 1, _unexpected_prefix))
                await asyncio.wait_for(sampling.wait(), 5)
                tasks.create_task(actor("second", opening, (), 2, _unexpected_prefix))
            assert now - started == 14  # 16 worker seconds + 3 dispatch seconds - 5 overlapping seconds
            metrics = actor.metrics()
            assert metrics["peak_ready_requests"] == 1
            assert metrics["root_prepare_service_ms"] == 6000
            assert metrics["settled_prepare_service_ms"] == 8000
            assert metrics["settled_prepare_await_ms"] == 9000
            assert metrics["sample_service_ms"] == 8000
            assert metrics["host_prepare_service_ms"] == 9000
            assert metrics["device_service_ms"] == 10000
            actor.reset_metrics()
            assert actor.metrics() == empty

    asyncio.run(exercise())


def test_actor_queues_only_one_prepare_job_per_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    decisions = [_decision("test", 8, str(i), i) for i in range(4)]
    submitted = 0
    workers = []
    prepare = model.prepare_decision

    def observe(decision, **kwargs):
        workers.append(current_thread().name)
        return prepare(decision, **kwargs)

    monkeypatch.setattr(model, "prepare_decision", observe)

    async def exercise() -> None:
        # Each root costs one entity and one index. The work limit triggers two half-width batches.
        async with asyncio.timeout(5), RecipeActor(model, width=4, wait_seconds=30, work_limit=4) as actor:
            submit = actor._prepare_executor.submit

            def record(*args, **kwargs):
                nonlocal submitted
                submitted += 1
                return submit(*args, **kwargs)

            monkeypatch.setattr(actor._prepare_executor, "submit", record)
            choices = await asyncio.gather(*(
                actor(str(i), decision, (), i, _unexpected_prefix) for i, decision in enumerate(decisions)
            ))
            assert [choice[3].decision for choice in choices] == decisions
            assert actor.metrics()["batch_widths"] == {"2": 2}
            # Two producers remain during sampling, so the second batch also fills the available width.
            assert actor.metrics()["batch_triggers"] == {"work_limit": 1, "full_width": 1}
            assert submitted == 2
            assert len(workers) == 4 and all(name.startswith("autospire-prepare") for name in workers)

    asyncio.run(exercise())


@pytest.mark.parametrize("wake", ["deadline", "completion", "full", "timeout", "late", "slow_pack"])
def test_actor_refills_until_pack_deadline_or_earlier_wakeup(monkeypatch: pytest.MonkeyPatch, wake: str) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    decision = _decision("test", 8, "first", 1)
    now = 0.0
    monkeypatch.setattr("autospire.torch_model.recipe_runtime.perf_counter", lambda: now)

    async def exercise() -> None:
        nonlocal now
        started, waiting, packed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()
        async with asyncio.timeout(5), RecipeActor(model, width=4, wait_seconds=30, work_limit=100) as actor:
            actor.set_producers(8)
            sample, take, prepare = actor._sample, actor._take, actor._prepare_batch

            def block_first(batch, plan):
                if not started.is_set():
                    loop.call_soon_threadsafe(started.set)
                    assert release.wait(5)
                return sample(batch, plan)

            def observe(width, cutoff):
                ids = take(width, cutoff)
                if started.is_set() and not ids:
                    waiting.set()
                return ids

            def pack_batch(batch):
                if started.is_set():
                    loop.call_soon_threadsafe(packed.set)
                return prepare(batch)

            monkeypatch.setattr(actor, "_sample", block_first)
            monkeypatch.setattr(actor, "_take", observe)
            monkeypatch.setattr(actor, "_prepare_batch", pack_batch)

            def request(key):
                return asyncio.create_task(actor(str(key), decision, (), key, _unexpected_prefix))

            first = [request(i) for i in range(4)]
            try:
                await started.wait()
                # Select CUDA scheduling on an already initialized CPU executor.
                with monkeypatch.context() as patch:
                    patch.setattr(actor._executor, "stream", object())
                    actor._sample_time, actor._pack_time = 10.0, 2.0
                    if wake == "slow_pack":
                        actor._pack_time = 11.0
                    now = 9.0 if wake == "late" else 6.0
                    narrow = wake in ("completion", "late", "slow_pack")
                    tail = [request(4)] if narrow else [request(i) for i in range(4, 7)]
                    await waiting.wait()
                    assert not packed.is_set()
                    if wake == "deadline":
                        now = 8.0
                        actor._wake.set()
                    elif wake in ("late", "slow_pack"):
                        tail.extend(request(i) for i in range(5, 8))
                    elif wake in ("completion", "timeout"):
                        release.set()
                        await asyncio.gather(*first)
                        assert len(actor._pending) == len(tail) and not packed.is_set()
                        if wake == "timeout":
                            now = 36.0
                            actor._wake.set()
                        else:
                            tail.extend(request(i) for i in range(5, 8))
                    else:
                        tail.append(request(7))
                    await packed.wait()
            finally:
                release.set()
            await asyncio.gather(*first, *tail)
            stats = actor.metrics()
            assert stats["batches"] == 2
            if narrow or wake == "full":
                assert stats["batch_widths"] == {"4": 2}
                assert stats["batch_triggers"] == {"full_width": 2}
            else:
                reason = "refill_deadline" if wake == "deadline" else "wait_timeout"
                assert stats["batch_triggers"] == {"full_width": 1, reason: 1}

    asyncio.run(exercise())


def test_actor_prepares_only_one_batch_ahead_and_drains_cancelled_work(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    before = _decision("test", 8, "before", 0)
    current = _decision("test", 8, "current", 1)
    step = RecipeStep(before, 0, None, RecipeTargets((0,), current.entities, (0,)), after=current)
    release = Event()
    packed = 0
    sampled = 0

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        started, ready = asyncio.Event(), asyncio.Event()
        pack = model.prepare_settled_steps
        sample = model.sample_roots_arrays

        def prepare(steps):
            nonlocal packed
            batch = pack(steps)
            packed += 1
            if packed == 2:
                loop.call_soon_threadsafe(ready.set)
            return batch

        def draw(states, keys, **kwargs):
            nonlocal sampled
            sampled += 1
            if sampled == 1:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(5)
            return sample(states, keys, **kwargs)

        monkeypatch.setattr(model, "prepare_settled_steps", prepare)
        monkeypatch.setattr(model, "sample_roots_arrays", draw)
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            actor.set_producers(3)
            first = asyncio.create_task(actor("one", current, (step,), 1, _unexpected_prefix))
            try:
                await asyncio.wait_for(started.wait(), 2)
                second = asyncio.create_task(actor("two", current, (step,), 2, _unexpected_prefix))
                await asyncio.wait_for(ready.wait(), 2)
                third = asyncio.create_task(actor("three", current, (step,), 3, _unexpected_prefix))
                async with asyncio.timeout(2):
                    while not actor._pending:
                        await asyncio.sleep(0)
                assert (packed, sampled) == (2, 1)
                second.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await second
            finally:
                release.set()
            await asyncio.gather(first, third)
            assert (packed, sampled) == (3, 2)
            assert actor.metrics()["requests"] == 2
            assert actor.metrics()["batch_triggers"] == {"full_width": 2}

    asyncio.run(exercise())


def test_history_wait_before_device_dispatch_is_not_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    before = _decision("test", 8, "before", 0)
    current = _decision("test", 8, "current", 1)
    step = RecipeStep(before, 0, None, RecipeTargets((0,), current.entities, (0,)), after=current)
    inputs = _RootInputs(model.prepare_decision(current), None, (step,))
    now = 0
    monkeypatch.setattr("autospire.torch_model.recipe_runtime.perf_counter", lambda: now)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            actor.set_producers(2)
            submit = loop.run_in_executor
            packs = 0

            def delayed(executor, work, *args):
                nonlocal now, packs
                if executor is actor._prepare_executor:
                    packs += 1
                    if packs == 1:
                        now += 5
                return submit(executor, work, *args)

            monkeypatch.setattr(loop, "run_in_executor", delayed)
            await asyncio.gather(actor._draw(inputs, 1, 1), actor._draw(inputs, 2, 1))
            stats = actor.metrics()
            assert stats["settled_prepare_await_ms"] == 5000
            assert stats["device_service_ms"] == 0
            assert stats["settled_prepare_overlap_ms"] == 0

    asyncio.run(exercise())


def test_actor_root_preparation_error_fails_only_its_batch() -> None:
    from dataclasses import replace

    from autospire.recipes import RecipeError

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    valid = _decision("test", 8, "valid", 1)
    invalid = replace(valid, routes=None)

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            first, second, tail = await asyncio.gather(
                actor("one", valid, (), 1, _unexpected_prefix),
                actor("two", invalid, (), 2, _unexpected_prefix),
                actor("three", valid, (), 3, _unexpected_prefix),
                return_exceptions=True,
            )
            assert isinstance(first, RecipeError) and isinstance(second, RecipeError)
            assert not isinstance(tail, BaseException) and tail[3].decision is valid
            assert actor.metrics()["batch_widths"] == {"1": 1}

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["pack", "sample"])
def test_actor_isolates_batch_failure_and_drains_tail(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    before = _decision("test", 8, "opening", 0)
    current = _decision("test", 8, "next", 1)
    step = RecipeStep(before, 0, None, RecipeTargets((0,), current.entities, (0,)), after=current)
    inputs = _RootInputs(model.prepare_decision(current), None, (step,))
    release = Event()
    pack = model.prepare_settled_steps
    sample = model.sample_roots_arrays

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        prepared = asyncio.Event()

        def prepare(steps):
            if len(steps) == 1:
                loop.call_soon_threadsafe(prepared.set)
                if failure == "pack":
                    raise ValueError("tail pack error")
            return pack(steps)

        def draw(states, keys, **kwargs):
            if len(states) == 2:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                if failure == "sample":
                    raise ValueError("first sample error")
            return sample(states, keys, **kwargs)

        monkeypatch.setattr(model, "prepare_settled_steps", prepare)
        monkeypatch.setattr(model, "sample_roots_arrays", draw)
        async with asyncio.timeout(5), RecipeActor(model, width=2, wait_seconds=1, work_limit=128) as actor:
            actor.set_producers(3)
            first = [asyncio.create_task(actor._draw(inputs, key, 1)) for key in (1, 2)]
            try:
                await entered.wait()
                tail = asyncio.create_task(actor._draw(inputs, 3, 1))
                await prepared.wait()
            finally:
                release.set()
            results = await asyncio.gather(*first, tail, return_exceptions=True)
            errors = [str(r) if isinstance(r, BaseException) else None for r in results]
            expected = [None, None, "tail pack error"] if failure == "pack" else ["first sample error"] * 2 + [None]
            assert errors == expected

    asyncio.run(exercise())


def test_owned_graph_cleanup_follows_cancelled_executor_work(monkeypatch: pytest.MonkeyPatch) -> None:
    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        resume = Event()
        order = []

        def work() -> None:
            loop.call_soon_threadsafe(started.set)
            assert resume.wait(5)
            order.append("done")

        def build():
            return recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))

        async with RecipeActor(build, width=1, wait_seconds=0, work_limit=32) as actor:
            clear = actor.model.scene.clear_cuda_graphs

            def cleanup() -> None:
                order.append("clear")
                clear()

            monkeypatch.setattr(actor.model.scene, "clear_cuda_graphs", cleanup)
            task = asyncio.create_task(actor.run(work))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            resume.set()
        assert order == ["done", "clear"]

    asyncio.run(exercise())


def test_actor_submits_ready_partial_batch_before_delivery(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model import recipe_policy as policy
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    inputs = [_RootInputs(model.prepare_decision(_decision("test", 8, str(i), i)), None, ()) for i in range(7)]
    packed_on = []
    original = policy.pack_decision_actions

    def observe_pack(*args, **kwargs):
        packed_on.append(current_thread().name)
        return original(*args, **kwargs)

    monkeypatch.setattr(policy, "pack_decision_actions", observe_pack)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered, ready = asyncio.Event(), asyncio.Event()
        release = Event()
        async with asyncio.timeout(5), RecipeActor(model, width=4, wait_seconds=30, work_limit=128) as actor:
            actor.set_producers(8)
            order = []
            submit, sample, deliver = actor._submit, actor._sample, actor._deliver

            def enqueue(executor, batch, work, *args):
                job = submit(executor, batch, work, *args)
                if executor is actor._executor:
                    order.append(("submit", len(batch)))
                elif len(batch) == 3:
                    job.future.add_done_callback(lambda _: ready.set())
                return job

            def block_first(batch, prepared):
                if len(batch) == 4:
                    loop.call_soon_threadsafe(entered.set)
                    assert release.wait(5)
                return sample(batch, prepared)

            def publish(job):
                order.append(("deliver", len(job.batch)))
                deliver(job)

            monkeypatch.setattr(actor, "_submit", enqueue)
            monkeypatch.setattr(actor, "_sample", block_first)
            monkeypatch.setattr(actor, "_deliver", publish)
            first = [asyncio.create_task(actor._draw(inputs[i], i, 1)) for i in range(4)]
            try:
                await entered.wait()
                tail = [asyncio.create_task(actor._draw(inputs[i], i, 1)) for i in range(4, 7)]
                await ready.wait()
                tail[1].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await tail[1]
            finally:
                release.set()
            results = await asyncio.gather(*first, tail[0], tail[2])
            assert order == [("submit", 4), ("submit", 3), ("deliver", 4), ("deliver", 3)]
            for result, i in zip(results, (0, 1, 2, 3, 4, 6), strict=True):
                assert result.state.prepared is inputs[i].prepared
                assert result.next_key == split_rng_key(i)[0]
            assert len(packed_on) == 2 and all(name.startswith("autospire-prepare") for name in packed_on)

    asyncio.run(exercise())


@pytest.mark.parametrize("device,slots", [
    ("cpu", 2),
    pytest.param("cuda", 2, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    pytest.param("cuda", 6, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_actor_prepares_history_and_reuses_sealed_miss_tiles(
    monkeypatch: pytest.MonkeyPatch, device: str, slots: int,
) -> None:
    model = recipe_policy(8, ModelConfig(64, 4, slots, 1, "A | B", "bfloat16"), device=device)
    before, after = (_decision("test", 8, str(i), i) for i in range(2))
    step = RecipeStep(before, 0, None, RecipeTargets((0,), after.entities, (0,)), after=after)
    prepare = model.history.prepare_steps
    history_threads = []
    tile_threads = []

    def track_history(starts, **kwargs):
        history_threads.append(current_thread().name)
        return prepare(starts, **kwargs)

    monkeypatch.setattr(model.history, "prepare_steps", track_history)
    if device == "cuda":
        from kernels import _triton_cuda

        monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
        tiles = _triton_cuda._build_tile_table

        def track_tiles(*args):
            tile_threads.append(current_thread().name)
            return tiles(*args)

        monkeypatch.setattr(_triton_cuda, "_build_tile_table", track_tiles)

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            await actor.run(model.scene.seal_cuda_graphs)
            result = await actor("one", after, (step,), 7, _unexpected_prefix)
            assert result[3].decision is after
            assert len(history_threads) == 1 and history_threads[0].startswith("autospire-prepare")
            if device == "cuda":
                stats = model.scene.cuda_graph_stats()
                assert stats["fallbacks"] == 1 and stats["captures"] == 0
                assert len(tile_threads) == (1 if slots <= 4 else 2)
                assert all(name.startswith("autospire-prepare") for name in tile_threads)

    asyncio.run(exercise())


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_actor_history_records_cover_choices_removals_and_mixed_operands(device: str) -> None:
    from dataclasses import replace

    import numpy as np

    from autospire.recipes import RecipeAction, RecipeChoice, RecipeOperand, RecipeRoutes, RecipeRows
    from autospire.representation.packing import history_records

    def rows(*terms):
        return RecipeRows(len(terms), np.arange(len(terms) + 1, dtype=np.uint32), np.array(terms, np.uint32), None)

    torch.manual_seed(713)
    model = recipe_policy(16, ModelConfig(64, 4, 4, 2, "A | B", "bfloat16"), device=device)
    action = RecipeAction("use", 0, (
        RecipeOperand("target", "row", 1), RecipeOperand("x", "scalar", -3),
        RecipeOperand("leave_scope", "category", "room"),
    ), None)
    choice = RecipeChoice((2, 0), 0, 3, True, True, True, 1, ())
    frame = DecisionRecipes("r", rows(1, 2, 3), (("hand", 3),), (), RecipeRoutes((action,), choice))
    after = replace(frame, entities=rows(4, 2), sections=(("hand", 2),), routes=None)
    empty = RecipeTargets((), frame.entities, ())
    removed = RecipeTargets((0,), after.entities, (0,), (2,))
    steps = (
        RecipeStep(frame, 0, None, empty, after=frame),
        RecipeStep(frame, 1, (1, 1, 0), removed, after=after, selection_override=(0, 1, 1)),
        RecipeStep(frame, 1, None, empty, after=frame),
        RecipeStep(frame, 1, (), empty, after=frame),
        RecipeStep(frame, 0, None, removed, after=after),
    )
    packed = model.prepare_settled_steps(steps)
    plan = history_records(packed)
    source, target, actions, operands, changes = np.split(plan.indices, np.cumsum(plan.sizes[:-1]))
    actions = actions.reshape(-1, 8)
    changes = changes.reshape(-1, 2)
    assert len(changes) == len(source) + len(target)
    assert sorted([*actions[:, 0], *changes[:, 0]]) == list(range(len(steps) + packed.boundaries[-1]))
    assert actions[:, 2].tolist() == [-1, 2, 1, 2, -1]
    assert actions[:, 6:].tolist() == [[0, 0], [3, 1], [0, 0], [0, 0], [0, 0]]
    assert operands.reshape(-1, 3)[:, 0].tolist() == [0, 1, 2, 0, 1, 2]
    assert operands.reshape(-1, 3)[:, 2].tolist() == [
        0, -3, model._category_ids["room"], packed.offsets[-3], -3, model._category_ids["room"],
    ]
    assert np.count_nonzero(changes[:, 1] == -1) == 2
    history = model.history.prepare_steps(packed.boundaries, records=plan)
    with torch.no_grad():
        reference = model._encode_settled_vectors(packed)
        model.enable_frozen_cache()
        actual = model._encode_settled_vectors(packed, history)
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=1e-5)
    # A retained Learner graph must still reach every projection even with an active frozen snapshot.
    tracked = (model.history.pooling_attention.key_proj.weight, model.history.pooling_attention.query_proj.weight,
               model.history_before.weight, model.history_after.weight, model.scalar_weight)
    differentiable = model._encode_settled_vectors(packed, history)
    torch.testing.assert_close(differentiable, reference, atol=2e-5, rtol=1e-5)
    for gradient in torch.autograd.grad(differentiable.square().sum(), tracked):
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0

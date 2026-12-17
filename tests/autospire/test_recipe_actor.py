"""Exercise RecipeActor run-owned history isolation and concurrent choice batching."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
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
from autospire.torch_model.recipe_runtime import BatchItem, Choice, RecipeActor, recipe_policy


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
    sample_prefixes = model.sample_prefixes_host

    def observe(requests: Sequence[RecipePrefixRequest], **kwargs) -> list[tuple[RecipeChoiceToken, float]]:
        scored.append(tuple(requests))
        return sample_prefixes(requests, **kwargs)

    monkeypatch.setattr(model, "sample_prefixes_host", observe)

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
            prep_submit = actor._prepare_executor.submit
            dev_submit = actor._executor.submit
            dispatch_delays = iter((1, 2))  # first batch (root + history), sample

            def delayed_prep(work, *args):
                nonlocal now
                now += next(dispatch_delays, 0)
                return prep_submit(work, *args)

            def delayed_dev(work, *args):
                nonlocal now
                now += next(dispatch_delays, 0)
                return dev_submit(work, *args)

            monkeypatch.setattr(actor._prepare_executor, "submit", delayed_prep)
            monkeypatch.setattr(actor._executor, "submit", delayed_dev)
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


def test_actor_queues_only_one_prepare_job_per_batch(record_workers, monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    decisions = [_decision("test", 8, str(i), i) for i in range(4)]
    workers = []
    prepare = model.prepare_decision

    def observe(decision, **kwargs):
        workers.append(current_thread())
        return prepare(decision, **kwargs)

    monkeypatch.setattr(model, "prepare_decision", observe)

    async def exercise() -> None:
        # Each root costs one entity and one index. The work limit triggers two half-width batches.
        async with asyncio.timeout(5), RecipeActor(model, width=4, wait_seconds=30, work_limit=4) as actor:
            prepare_jobs = record_workers(actor._prepare_executor)
            choices = await asyncio.gather(*(
                actor(str(i), decision, (), i, _unexpected_prefix) for i, decision in enumerate(decisions)
            ))
            assert [choice[3].decision for choice in choices] == decisions
            assert actor.metrics()["batch_widths"] == {"2": 2}
            # Both halves stop on work_limit without shrinking target width to remaining producers.
            assert actor.metrics()["batch_triggers"] == {"work_limit": 2}
            assert len(prepare_jobs) == 2
            assert len(workers) == 4 and set(workers) <= set(prepare_jobs)

    asyncio.run(exercise())


@pytest.mark.parametrize("wake", ["full", "timeout", "busy_timeout_ignored", "high_inflight_no_shrink"])
def test_actor_single_anchor_batching_and_no_inflight_shrink(monkeypatch: pytest.MonkeyPatch, wake: str) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    decision = _decision("test", 8, "first", 1)
    now = 0.0
    monkeypatch.setattr("autospire.torch_model.recipe_runtime.perf_counter", lambda: now)

    async def exercise() -> None:
        nonlocal now
        started, waiting, packed = asyncio.Event(), asyncio.Event(), asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()
        # producers=6 with 4 in-flight leaves only 2 idle producers; scheduler must NOT shrink min_batch to 2.
        producers = 6 if wake == "high_inflight_no_shrink" else 8
        async with asyncio.timeout(5), RecipeActor(model, width=4, wait_seconds=30, work_limit=100) as actor:
            actor.set_producers(producers)
            sample, take, prepare = actor._sample, actor._take, actor._prepare_batch

            def block_first(batch, plan):
                if not started.is_set():
                    loop.call_soon_threadsafe(started.set)
                    assert release.wait(5)
                return sample(batch, plan)

            def observe(width, cutoff):
                ids = take(width, cutoff)
                if started.is_set() and not ids:
                    loop.call_soon_threadsafe(waiting.set)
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
                now = 6.0
                tail = [request(4), request(5)]
                await waiting.wait()
                assert not packed.is_set()
                if wake == "busy_timeout_ignored":
                    # Even past wait_seconds while GPU is busy, a sub-quorum batch stays open.
                    waiting.clear()
                    now = 100.0
                    with actor._cond:
                        actor._event_gen += 1
                        actor._cond.notify_all()
                    await waiting.wait()
                    assert not packed.is_set()
                    tail.extend([request(6), request(7)])
                elif wake in ("full", "high_inflight_no_shrink"):
                    # In high_inflight_no_shrink, 2 pending with 4 in-flight & 6 producers must NOT dispatch early.
                    assert len(actor._pending) == 2 and not packed.is_set()
                    tail.extend([request(6), request(7)])
                else:
                    # Once GPU finishes (idle), crossing the head-of-queue absolute deadline flushes partial batch.
                    release.set()
                    await asyncio.gather(*first)
                    assert len(actor._pending) == 2 and not packed.is_set()
                    now = 36.0
                    with actor._cond:
                        actor._event_gen += 1
                        actor._cond.notify_all()
                await packed.wait()
            finally:
                release.set()
            await asyncio.gather(*first, *tail)
            stats = actor.metrics()
            assert stats["batches"] == 2
            if wake == "timeout":
                assert stats["batch_widths"] == {"2": 1, "4": 1}
                assert stats["batch_triggers"] == {"full_width": 1, "wait_timeout": 1}
            else:
                assert stats["batch_widths"] == {"4": 2}
                assert stats["batch_triggers"] == {"full_width": 2}

    asyncio.run(exercise())


def test_actor_graphs_small_buckets_and_dense_promotion(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.actor_graph import _ACTOR_GRAPH_BUCKETS, _BUCKET_OVERFLOW, ActorGraphs

    assert _ACTOR_GRAPH_BUCKETS[:4] == (4, 8, 16, 24)
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    model.entities.compute_dtype = torch.bfloat16
    graphs = ActorGraphs(model, concurrency=16, host_slots=2)
    monkeypatch.setattr("autospire.torch_model.actor_graph.cuda_graph_enabled", lambda: True)
    seen_buckets: list[int] = []

    def fake_layout(batch: int):
        seen_buckets.append(batch)
        return None  # Stop after bucket selection without touching CUDA buffers.

    monkeypatch.setattr(graphs, "_bucket_layout", fake_layout)

    def fake_root(size: int, span: int, row_count: int):
        from unittest.mock import Mock

        root = Mock()
        root.entities.indices.size = size
        root.entities.row_count = row_count
        root.plan.starts = (0, span)
        return root

    # Verify bucket selection stops at first valid bucket when _prepare_bucket succeeds.
    sentinel = object()
    monkeypatch.setattr(graphs, "_prepare_bucket", lambda root, slots, parts, size, batch, *, dedicated: (
        seen_buckets.append(batch) or sentinel  # type: ignore[func-returns-value]
    ))

    # Small normal batch picks bucket 4 instead of 16.
    assert graphs.prepare(fake_root(size=500, span=64, row_count=64), slots=[0, 1, 2]) is sentinel
    # Dense 3-slot batch exceeding bucket 4 span (4*64=256) promotes cleanly to bucket 8.
    assert graphs.prepare(fake_root(size=500, span=300, row_count=64), slots=[0, 1, 2]) is sentinel
    # Dense 5-slot batch exceeding bucket 8 terms (8*1536=12288) promotes to bucket 16.
    assert graphs.prepare(fake_root(size=13_000, span=100, row_count=64), slots=[0, 1, 2, 3, 4]) is sentinel
    # Folded entities exceeding bucket 4 rows (4*96=384) with tiny span promote to bucket 8.
    assert graphs.prepare(fake_root(size=500, span=16, row_count=400), slots=[0, 1, 2, 3]) is sentinel
    # If a small bucket fails internal packing (e.g. >4*16 actions), prepare() promotes to the next bucket.
    tried: list[int] = []

    def fail_bucket_4(root, slots, parts, size, batch, *, dedicated):
        tried.append(batch)
        return _BUCKET_OVERFLOW if batch == 4 else sentinel

    monkeypatch.setattr(graphs, "_prepare_bucket", fail_bucket_4)
    assert graphs.prepare(fake_root(size=500, span=64, row_count=64), slots=[0, 1, 2]) is sentinel
    assert tried == [4, 8]

    # When graph_replay_only is sealed with only bucket 16 captured, small batch skips uncaptured 4 & 8 and hits 16.
    monkeypatch.setattr(graphs, "_prepare_bucket", lambda root, slots, parts, size, batch, *, dedicated: (
        seen_buckets.append(batch) or sentinel  # type: ignore[func-returns-value]
    ))
    model.scene._cuda_graphs.put(graphs._graph_key(16), object())
    model.scene.seal_cuda_graphs()
    assert graphs.prepare(fake_root(size=500, span=64, row_count=64), slots=[0, 1, 2]) is sentinel
    assert seen_buckets == [4, 8, 16, 8, 16]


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
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            actor.set_producers(2)
            submit = actor._prepare_executor.submit
            packs = 0

            def delayed(work, *args):
                nonlocal now, packs
                packs += 1
                if packs == 1:
                    now += 5
                return submit(work, *args)

            monkeypatch.setattr(actor._prepare_executor, "submit", delayed)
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
        async with asyncio.timeout(5), RecipeActor(model, width=2, wait_seconds=0.05, work_limit=128) as actor:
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
        async with asyncio.timeout(5), RecipeActor(model, width=2, min_batch=1, wait_seconds=1, work_limit=128) as actor:
            actor.set_producers(3)
            with actor._cond:
                first = [actor._enqueue(inputs, key, 1) for key in (1, 2)]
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


def test_actor_submits_ready_partial_batch_before_delivery(record_workers, monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model import recipe_policy as policy
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    inputs = [_RootInputs(model.prepare_decision(_decision("test", 8, str(i), i)), None, ()) for i in range(7)]
    packed_on = []
    original = policy.pack_decision_actions

    def observe_pack(*args, **kwargs):
        packed_on.append(current_thread())
        return original(*args, **kwargs)

    monkeypatch.setattr(policy, "pack_decision_actions", observe_pack)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered, ready = asyncio.Event(), asyncio.Event()
        release = Event()
        async with asyncio.timeout(5), RecipeActor(model, width=4, min_batch=3, wait_seconds=30, work_limit=128) as actor:
            prepare_jobs = record_workers(actor._prepare_executor)
            order = []
            submit, sample, deliver = actor._submit, actor._sample, actor._deliver

            def enqueue(executor, batch, work, *args):
                job = submit(executor, batch, work, *args)
                if executor is actor._executor:
                    order.append(("submit", len(batch)))
                elif len(batch) == 3:
                    job.future.add_done_callback(lambda _: loop.call_soon_threadsafe(ready.set))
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
            actor.set_producers(8)
            with actor._cond:
                first = [actor._enqueue(inputs[i], i, 1) for i in range(4)]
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
            assert len(packed_on) == 2 and set(packed_on) <= set(prepare_jobs)

    asyncio.run(exercise())


@pytest.mark.parametrize("device,slots", [
    ("cpu", 2),
    pytest.param("cuda", 2, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    pytest.param("cuda", 6, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_actor_prepares_history_and_reuses_sealed_miss_tiles(
    record_workers, monkeypatch: pytest.MonkeyPatch, device: str, slots: int,
) -> None:
    model = recipe_policy(8, ModelConfig(64, 4, slots, 1, "A | B", "bfloat16"), device=device)
    before, after = (_decision("test", 8, str(i), i) for i in range(2))
    step = RecipeStep(before, 0, None, RecipeTargets((0,), after.entities, (0,)), after=after)
    prepare = model.history.prepare_steps
    history_threads = []
    tile_threads = []

    def track_history(starts, **kwargs):
        history_threads.append(current_thread())
        return prepare(starts, **kwargs)

    monkeypatch.setattr(model.history, "prepare_steps", track_history)
    if device == "cuda":
        from kernels import _triton_cuda

        monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
        tiles = _triton_cuda._build_tile_table

        def track_tiles(*args):
            tile_threads.append(current_thread())
            return tiles(*args)

        monkeypatch.setattr(_triton_cuda, "_build_tile_table", track_tiles)

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            prepare_jobs = record_workers(actor._prepare_executor)
            await actor.run(model.scene.seal_cuda_graphs)
            result = await actor("one", after, (step,), 7, _unexpected_prefix)
            assert result[3].decision is after
            assert len(history_threads) == 1 and history_threads[0] in prepare_jobs
            if device == "cuda":
                assert len(tile_threads) >= 1
                assert set(tile_threads) <= set(prepare_jobs)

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


def _native_choice() -> DecisionRecipes:
    frame = wire.DecisionRecipes(
        revision="choice", vocabulary_id="test",
        entities=wire.RecipeRows(
            row_count=2, offsets_u32=pack("<III", 0, 1, 2), indices_u32=pack("<II", 1, 2),
        ),
        routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[0, 1], minimum=1, maximum=2, ordered=True)),
    )
    return DecisionRecipes.from_wire(frame, revision="choice", table_size=8)


async def _submit_native(
    actor: RecipeActor, items: Sequence[BatchItem],
    *, submit: Callable[[list[tuple[int, Choice | str]]], None] | None = None,
) -> list[Choice | str]:
    """Wait for both callback stages of a native submission."""
    results: dict[int, Choice | str] = {}
    errors: list[Exception] = []
    done = Event()

    def receive(rows: list[tuple[int, Choice | str]]) -> None:
        results.update(rows)
        if submit is not None:
            submit(rows)

    def complete(rows: list[tuple[int, Choice | str]]) -> None:
        receive(rows)
        done.set()

    actor.submit_roots(
        items, [actor.prepare_root(d, None, c) for _, d, _, _, _, c in items],
        on_roots=receive, on_prefixes_done=complete, on_error=errors.append,
    )
    assert await asyncio.to_thread(done.wait, 5)
    if errors:
        raise errors[0]
    return [results[i] for i in range(len(items))]


def test_actor_native_batch_matches_single_runs_with_forced_and_scored_prefixes(record_workers) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    choice = _native_choice()
    settled = RecipeStep(finite, 0, None, RecipeTargets((0,), choice.entities, (0,)), after=choice)

    prefix_workers = []

    def prefix(picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
        prefix_workers.append(current_thread())
        return publish(picks, target)

    def publish(picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
        if target is None:
            return RecipeChoicePrefix((), (1,))
        return RecipeChoicePrefix((*picks, target), ("submit",) if picks else (0, "submit"))

    async def single(route: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
        assert route == 0
        return publish(picks, target)

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=4, wait_seconds=0.05, work_limit=128) as actor:
            prefix_jobs = record_workers(actor._prefix_executor)
            items: list[BatchItem] = [("a", choice, (settled,), 1, prefix, "ironclad"),
                     ("b", finite, (), 2, prefix, "ironclad"),
                     ("c", choice, (settled,), 3, prefix, "ironclad")]
            first, second = await asyncio.gather(_submit_native(actor, items[:1]), _submit_native(actor, items[1:]))
            results = first + second
            assert prefix_workers and set(prefix_workers) <= set(prefix_jobs)
            actor.set_width(1)
            assert actor.metrics()["batch_widths"] == {"3": 1, "2": 1}
            forced = actor.metrics()["forced_prefixes"]
            assert isinstance(forced, int) and forced >= 2
            for result, (name, decision, steps, seed, _, character) in zip(results, items, strict=True):
                expected = await actor(f"single-{name}", decision, steps, seed, single, character=character)
                assert not isinstance(result, str)
                assert result[:2] == expected[:2]
                assert result[2] == pytest.approx(expected[2], abs=1e-6)
                assert result[3].decision is decision
                assert actor._histories[name][0] == len(steps)

    asyncio.run(exercise())


def test_queued_cancellation_cannot_fill_a_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    inputs = _RootInputs(model.prepare_decision(_decision("test", 8, "first", 1)), None, ())

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=2, wait_seconds=30, work_limit=32) as actor:
            loop = asyncio.get_running_loop()
            observed = asyncio.Event()
            pack_pending = actor._pack_pending_locked

            def observe(*args):
                result = pack_pending(*args)
                if result[0] is None:
                    loop.call_soon_threadsafe(observed.set)
                return result

            monkeypatch.setattr(actor, "_pack_pending_locked", observe)
            first = actor._enqueue(inputs, 1, 1)
            cancelled = loop.create_future()
            cancelled.cancel()
            actor._enqueue_callback(inputs, 2, 1, lambda _: None, lambda _: None, cancelled.cancelled)
            await observed.wait()
            with actor._lock:
                assert len(actor._pending) == 1
            second = actor._enqueue(inputs, 3, 1)
            draws = await asyncio.gather(first, second)
            assert [draw.next_key for draw in draws] == [split_rng_key(i)[0] for i in (1, 3)]
            assert actor.metrics()["batch_widths"] == {"2": 1}

    asyncio.run(exercise())


def test_recipe_actor_requests_high_priority_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from autospire.torch_model import recipe_runtime

    owner = Mock(wraps=recipe_runtime.DeviceExecutor)
    monkeypatch.setattr(recipe_runtime, "DeviceExecutor", owner)
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128):
            assert owner.call_args.kwargs["priority"] == -1

    asyncio.run(exercise())


def test_native_batch_isolates_slot_errors_and_propagates_resource_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.engine.transport import EngineError
    from autospire.recipes import RecipeError
    from autospire.rollouts.recipe_collection import PolicyResourceError

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    choice = _native_choice()

    def broken(picks, target):
        raise EngineError("bad publication")

    def score(picks, target):
        return RecipeChoicePrefix((), (0, 1))

    def prepare(requests):
        raise RecipeError("bad prefix")

    def fatal(picks, target):
        raise PolicyResourceError("limit")

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=5, wait_seconds=0, work_limit=128) as actor:
            enqueue = actor._build_root_inputs

            def root(name, *args, **kwargs):
                if name == "root":
                    raise EngineError("bad root")
                return enqueue(name, *args, **kwargs)

            monkeypatch.setattr(actor, "_build_root_inputs", root)
            monkeypatch.setattr(model, "prepare_prefixes", prepare)
            result = await _submit_native(actor, [
                ("root", finite, (), 1, broken, "ironclad"),
                ("publish", choice, (), 2, broken, "ironclad"),
                ("score", choice, (), 3, score, "ironclad"),
                ("ok", finite, (), 4, broken, "ironclad"),
            ])
            assert result[:3] == ["bad root", "bad publication", "bad prefix"]
            assert not isinstance(result[3], str) and result[3][3].decision is finite
            assert list(actor._histories) == ["ok"]
            with pytest.raises(PolicyResourceError, match="limit"):
                await _submit_native(actor, [("fatal", choice, (), 5, fatal, "ironclad")])

    asyncio.run(exercise())


def test_native_submission_completes_only_after_prefix_publication() -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    choice = _native_choice()

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release, finished = Event(), Event()

        def publish(picks, target):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            finished.set()
            return RecipeChoicePrefix((), ("cancel",))

        async with asyncio.timeout(5), RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            task = asyncio.create_task(_submit_native(actor, [("a", choice, (), 1, publish, "ironclad")]))
            try:
                await entered.wait()
                assert not task.done()
            finally:
                release.set()
            result, = await task
            assert not isinstance(result, str) and result[1] is None
            assert finished.is_set() and "a" in actor._histories

    asyncio.run(exercise())


def test_idle_actor_releases_last_batch() -> None:
    import gc
    from weakref import ref

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            future = actor._enqueue_root("a", _decision("test", 8, "start", 0), (), 1, None)
            last = ref(future)
            await future
            del future
            # Give the event loop a turn to drop the wakeup callback. Free-threaded
            # Python can defer cross-thread reference counting until collection.
            async with asyncio.timeout(2):
                while last() is not None:
                    await asyncio.sleep(0)
                    gc.collect()

    asyncio.run(exercise())


def test_native_batch_submits_plain_and_failed_roots_before_independent_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.engine.transport import EngineError

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    choice = _native_choice()

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=3, wait_seconds=0, work_limit=128) as actor:
            enqueue = actor._build_root_inputs
            submitted = []

            def root(name, *args, **kwargs):
                if name == "failure":
                    raise EngineError("bad root")
                return enqueue(name, *args, **kwargs)

            def submit(results):
                submitted.append([i for i, _ in results])
                for i, result in results:
                    if i == 1:
                        assert result == "bad root"
                    else:
                        assert items[i][0] in actor._histories

            def publish(picks, target):
                assert {0, 1}.issubset(i for batch in submitted for i in batch)
                return RecipeChoicePrefix((), ("cancel",))

            monkeypatch.setattr(actor, "_build_root_inputs", root)
            items: list[BatchItem] = [
                ("plain", finite, (), 1, publish, "ironclad"),
                ("failure", finite, (), 2, publish, "ironclad"),
                ("a", choice, (), 3, publish, "ironclad"),
                ("b", choice, (), 4, publish, "ironclad"),
            ]
            results = await _submit_native(actor, items, submit=submit)
            assert results[1] == "bad root"
            assert sorted(submitted[-1]) == [2, 3]
            assert sorted(i for batch in submitted for i in batch) == [0, 1, 2, 3]

    asyncio.run(exercise())


def test_busy_actor_keeps_expired_narrow_batch_open(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    decision = _decision("test", 8, "first", 1)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = Event()
        async with asyncio.timeout(5), RecipeActor(model, width=8, wait_seconds=0.05, work_limit=65536) as actor:
            actor.set_producers(16)
            sample = actor._sample

            def block(batch, plan):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                return sample(batch, plan)

            def enqueue(i):
                return actor._enqueue_root(str(i), decision, (), i, None)

            monkeypatch.setattr(actor, "_sample", block)
            first = [enqueue(i) for i in range(8)]
            try:
                await entered.wait()
                tail = [enqueue(8)]
                await asyncio.sleep(0)
                assert len(actor._pending) == 1
                with actor._cond:
                    tail.extend(enqueue(i) for i in range(9, 16))
            finally:
                release.set()
            await asyncio.gather(*first, *tail)
            assert actor.metrics()["batch_widths"] == {"8": 2}

    asyncio.run(exercise())


@pytest.mark.parametrize("stage", ["prepare_prefixes", "sample_prefixes_host"])
def test_mixed_batch_delivers_readback_before_prefix_failure(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    from autospire.recipes import RecipeError
    from autospire.torch_model.recipe_runtime import _PrefixInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    release = Event()

    def fail(*args, **kwargs):
        if stage == "sample_prefixes_host":
            assert release.wait(5)
        raise RecipeError("bad choice")

    async def exercise() -> None:
        async with asyncio.timeout(4), RecipeActor(model, width=2, wait_seconds=0.05, work_limit=65536) as actor:
            choice = await actor._enqueue_root("choice", _native_choice(), (), 1, None)
            monkeypatch.setattr(model, stage, fail)
            prefix = actor._enqueue(_PrefixInputs(choice.state, 0, RecipeChoicePrefix((), (0, 1))), 2, 1)
            root = actor._enqueue_root("plain", finite, (), 3, None)
            try:
                assert (await root).state.prepared.decision is finite
                if stage == "sample_prefixes_host":
                    assert not prefix.done()
            finally:
                release.set()
            with pytest.raises(RecipeError, match="bad choice"):
                await prefix
            assert actor.metrics()["batch_widths"] == {"1": 1, "2": 1}

    asyncio.run(exercise())


@pytest.mark.parametrize("reverse", [False, True])
def test_evaluation_keeps_per_run_history_with_precompiled_and_new_roots(reverse: bool) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    async def exercise() -> None:
        model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
        first, second = (_decision("test", 8, f"r{i}", i) for i in range(2))
        step = RecipeStep(first, 0, None, RecipeTargets((0,), second.entities, (0,)), after=second)
        async with RecipeActor(model, width=2, concurrency=2, wait_seconds=.01, work_limit=65536) as actor:
            actor.graphs = ActorGraphs(model, 2)
            prepared = actor.prepare_root(second, None, None)
            calls = [
                actor("continued", second, (step,), 7, _unexpected_prefix, prepared=prepared),
                actor("opening", first, (), 8, _unexpected_prefix),
            ]
            await asyncio.gather(*(calls[::-1] if reverse else calls))
            assert actor.metrics()["batch_widths"] == {"2": 1}
            assert set(actor._slots) == {"continued", "opening"}
            latest = actor.graphs.pool.latest
            assert latest[actor._slots["continued"]].count_nonzero()
            assert not latest[actor._slots["opening"]].count_nonzero()
            actor.finish("continued")
            actor.finish("opening")
            assert not actor._slots

    asyncio.run(exercise())


def test_segment_rebuilds_history_once_then_reuses_its_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    frames = [_decision("test", 8, str(i), i % 8) for i in range(34)]
    steps = [
        RecipeStep(before, i % 2, None, RecipeTargets((0,), after.entities, (0,)), after=after)
        for i, (before, after) in enumerate(zip(frames[:-1], frames[1:], strict=True))
    ]
    expected = model.training_history_readouts([(steps, len(steps))])[0].detach()

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=1, concurrency=1, wait_seconds=0, work_limit=128) as actor:
            graphs = ActorGraphs(model, 1)
            actor.graphs = graphs
            static_slots = []

            def probe(_plan, slots):
                static_slots.append(slots)
                return None  # Exercise the resident fallback on CPU.

            monkeypatch.setattr(graphs, "prepare", probe)
            await actor.prime_histories([("run", steps[:32])])
            assert actor._histories["run"] == (32, None)
            await actor("run", frames[32], steps[:32], 7, _unexpected_prefix)
            torch.testing.assert_close(graphs.pool.latest[0], expected[32], atol=1e-5, rtol=1e-5)
            assert static_slots == [[0]]
            prepared = actor.prepare_root(frames[33], None, None)
            await actor("run", frames[33], steps, 8, _unexpected_prefix, prepared=prepared)
            torch.testing.assert_close(graphs.pool.latest[0], expected[33], atol=1e-5, rtol=1e-5)
            assert static_slots == [[0], [0]]
            actor.finish("run")

            # A fresh game on the same slot must see only its opening.
            actor.set_greedy(True)
            ordinal, _, logp, _ = await actor("next", frames[0], (), 9, _unexpected_prefix)
            assert not graphs.pool.latest.count_nonzero()
            scores = model.decisions((model.prepare_decision(frames[0]),), (None,))[0].root_log_probs
            assert ordinal == int(scores.argmax()) and logp == pytest.approx(float(scores.detach().max()), abs=1e-6)
            assert static_slots == [[0], [0], [0]]
            actor.finish("next")

    asyncio.run(exercise())


def test_cancelled_resident_segment_drains_before_slot_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    before, after = (_decision("test", 8, str(i), i) for i in range(2))
    step = RecipeStep(before, 0, None, RecipeTargets((0,), after.entities, (0,)), after=after)

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=1, concurrency=1, wait_seconds=0, work_limit=128) as actor:
            actor.graphs = ActorGraphs(model, 1)
            loop, entered, release = asyncio.get_running_loop(), asyncio.Event(), Event()
            pack = actor._prepare_batch

            def blocked(batch):
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                return pack(batch)

            monkeypatch.setattr(actor, "_prepare_batch", blocked)
            pending = asyncio.create_task(actor("old", after, (step,), 5, _unexpected_prefix))
            try:
                await entered.wait()
                pending.cancel()
                await asyncio.sleep(0)
                assert not pending.done()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await pending
            actor.finish("old")
            await actor("new", before, (), 6, _unexpected_prefix)
            assert not actor.graphs.pool.latest.count_nonzero()
            actor.finish("new")

    asyncio.run(exercise())


@pytest.mark.parametrize("fail_prefix", [False, True])
def test_recipe_actor_submit_roots_pure_thread_and_prefixes(fail_prefix: bool) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    plain = _decision("test", 8, "plain", 1)
    choice_decision = _native_choice()

    def publish_plain(picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
        raise AssertionError("plain decision should not publish prefixes")

    def publish_choice(picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
        if fail_prefix:
            raise RuntimeError("prefix publication failed")
        if target is None:
            return RecipeChoicePrefix((), (0, 1))
        next_picks = (*picks, target)
        return RecipeChoicePrefix(next_picks, ("submit",))

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=2, wait_seconds=0.02, work_limit=65536) as actor:
            roots_done = Event()
            prefixes_done = Event()
            root_results: list[tuple[int, Choice | str]] = []
            prefix_results: list[tuple[int, Choice | str]] = []
            errors: list[Exception] = []

            def on_roots(rows):
                root_results.extend(rows)
                roots_done.set()

            def on_prefixes(rows):
                prefix_results.extend(rows)
                prefixes_done.set()

            items = [
                ("run-plain", plain, (), 11, publish_plain, "IRONCLAD"),
                ("run-choice", choice_decision, (), 22, publish_choice, "IRONCLAD"),
            ]
            prepared = [actor.prepare_root(d, None, c) for _, d, _, _, _, c in items]
            actor.submit_roots(
                items, prepared, on_roots=on_roots, on_prefixes_done=on_prefixes, on_error=errors.append,
            )
            assert await asyncio.to_thread(roots_done.wait, 5)
            assert await asyncio.to_thread(prefixes_done.wait, 5)
            assert len(root_results) == 1 and root_results[0][0] == 0
            if fail_prefix:
                assert [str(error) for error in errors] == ["prefix publication failed"]
                assert not prefix_results
                return
            assert not errors
            assert len(prefix_results) == 1 and prefix_results[0][0] == 1
            result = prefix_results[0][1]
            assert not isinstance(result, str)
            ordinal, selection, _, _ = result
            assert ordinal == 0 and selection in ((0,), (1,))

    asyncio.run(exercise())


def test_recipe_actor_submits_second_replay_before_first_readback_and_drains_before_run(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    d1 = _decision("test", 8, "d1", 1)
    d2 = _decision("test", 8, "d2", 2)

    events: list[str] = []

    class FakeGraphs:
        def __init__(self) -> None:
            self.turn = 0
            self.pool = None

        def prepare(self, root_plan, slots, *, dedicated=False):
            slot = self.turn
            self.turn = 1 - self.turn
            return (slot, len(slots))

        def launch(self, plan, packed, items, visible_round):
            tag = "A" if plan[0] == 0 else "B"
            events.append(f"launch:{tag}")
            return tag, items

        def finish(self, flight):
            tag, items = flight
            events.append(f"finish:{tag}")
            return [
                (0, -0.5, model.decisions((item,), (None,))[0])
                for item in items
            ]

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=1, wait_seconds=0, work_limit=65536, concurrency=4) as actor:
            monkeypatch.setattr(actor, "graphs", FakeGraphs())
            p1 = actor.prepare_root(d1, None, None)
            p2 = actor.prepare_root(d2, None, None)

            # Both roots are ready but cannot share the width-one slab.
            queued = Event()
            original = actor._prepare_batch
            def prepare(batch):
                assert queued.wait(3)
                return original(batch)
            monkeypatch.setattr(actor, "_prepare_batch", prepare)
            submit = actor._pack_pending_locked
            def pack(ids, minimum, trigger):
                if not actor._pending.keys() - set(ids):
                    queued.set()
                return submit(ids, minimum, trigger)
            monkeypatch.setattr(actor, "_pack_pending_locked", pack)
            with actor._lock:
                f1 = actor._enqueue_root("r1", d1, (), 1, None, p1)
                f2 = actor._enqueue_root("r2", d2, (), 2, None, p2)
            await asyncio.gather(f1, f2)
            await actor.run(lambda: events.append("run_work"))

        assert set(events[:2]) == {"launch:A", "launch:B"}
        assert set(events[2:4]) == {"finish:A", "finish:B"}
        assert events[4:] == ["run_work"]

    asyncio.run(exercise())


def test_high_concurrency_coalesces_full_batches_after_width_changes() -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=32, concurrency=96, wait_seconds=1, work_limit=65536) as actor:
            actor.set_width(16)
            actor.set_width(32)
            actor.set_producers(96)
            frame = _decision("test", 8, "opening", 1)
            pending = [actor._enqueue_root(str(i), frame, (), i, None, None) for i in range(16)]
            await asyncio.sleep(0.02)
            assert not any(item.done() for item in pending)
            pending += [actor._enqueue_root(str(i), frame, (), i, None, None) for i in range(16, 32)]
            await asyncio.gather(*pending)
            assert actor.metrics()["batch_widths"] == {"32": 1}

    asyncio.run(exercise())


def test_cancelled_packed_prefix_does_not_strand_ready_root() -> None:
    from collections import deque
    from time import perf_counter

    from autospire.torch_model.recipe_runtime import _PrefixInputs, _Request, _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=65536) as actor:
            state = await actor._enqueue_root("choice", _native_choice(), (), 1, None)
            prefix = _PrefixInputs(state.state, 0, RecipeChoicePrefix((), (0, 1)))
            decision = _decision("test", 8, "plain", 1)
            root = _RootInputs(model.prepare_decision(decision), None, ())
            delivered = []
            batch = [_Request(prefix, 2, 1, perf_counter(), delivered.append, pytest.fail, lambda: True)]
            live = [_Request(root, 3, 1, perf_counter(), delivered.append, pytest.fail, lambda: False)]
            ready = deque((requests, actor._prepare_batch(requests), "full_width") for requests in (batch, live))
            job = actor._dispatch_ready(ready, packing=False)
            assert job is not None and not ready
            actor._deliver(job)
            assert len(delivered) == 1 and delivered[0].state.prepared.decision is decision

    asyncio.run(exercise())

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
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeOperand, RecipeRoutes
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.torch_model.history import CausalCache
from autospire.torch_model.recipe_policy import draw_key
from autospire.torch_model.recipe_runtime import BatchItem, Choice, RecipeActor, recipe_policy


def _decision(vocabulary_id: str, table_size: int, revision: str, index: int) -> DecisionRecipes:
    frame = wire.DecisionRecipes(
        revision=revision, vocabulary_id=vocabulary_id,
        entities=wire.RecipeRows(row_count=1, offsets_u32=pack("<II", 0, 1), indices_u32=pack("<I", index)),
        routes=wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="end_turn", command_ordinal=0),
            wire.RecipeActionRoute(operation="leave_room", command_ordinal=1),
        ]),
    )
    return DecisionRecipes.from_wire(frame, revision=revision, table_size=table_size)


def _selection() -> DecisionRecipes:
    from dataclasses import replace

    frame = _decision("test", 8, "selection", 1)
    return replace(frame, routes=RecipeRoutes((
        RecipeAction("select_one", 0, (RecipeOperand("target", "row", 0),)),
        RecipeAction("finish_selection", 1, ()),
        RecipeAction("cancel", 2, ()),
    )))


def test_recipe_actor_keeps_history_owned_by_the_run_through_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))
    opening, middle, current = (_decision("test", 8, f"r{i}", i) for i in range(3))
    first = RecipeStep(opening, 0, RecipeTargets((0,), middle.entities, (0,)), after=middle)
    second = RecipeStep(middle, 1, RecipeTargets((0,), current.entities, (0,)), after=current)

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
                observed.append((prior, suffix, draws[0].history))
                return draws

            monkeypatch.setattr(actor, "_sample", observe)
            choice = await actor("first", middle, (first,), 1)
            assert choice[2].decision is middle
            interrupted = asyncio.create_task(actor("first", current, (first, second), 2))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                interrupted.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await interrupted
                independent = asyncio.create_task(actor("second", opening, (), 3))
            finally:
                release.set()
            assert (await independent)[2].decision is opening
            await actor("first", current, (first, second), 2)
            actor.finish("first")
            await actor("first", current, (first, second), 2)

        initial, cancelled, independent_call, retried, restarted = observed
        assert initial[:2] == (None, (first,))
        first_cache = initial[2]
        assert first_cache is not None
        assert cancelled[0] is retried[0] is first_cache
        assert cancelled[1] == retried[1] == (second,)
        assert independent_call == (None, (), None)
        assert restarted[:2] == (None, (first, second))

    asyncio.run(exercise())


def test_actor_selection_steps_use_independent_draws_and_visible_rows() -> None:
    from autospire.torch_model.visible_round import VisibleRound

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    first, second = _selection(), _selection()

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            visible = VisibleRound(model.device, 16, 2, 8)
            actor.visible_round = visible
            ordinal, logp, prepared = await actor("run", first, (), 7)
            settled = RecipeStep(first, ordinal, RecipeTargets((0,), second.entities, (0,)), prepared, after=second)
            next_ordinal, next_logp, next_prepared = await actor("run", second, (settled,), 8)
            assert actor.metrics()["requests"] == 2
            assert actor._histories["run"][0] == 1
            with torch.no_grad():
                history = model.training_history_readouts([((settled,), 1)])[0]
                states = model.decisions((prepared, next_prepared), (None, None), readouts=history.flatten(0, 1))
                expected, probs = model.sample_roots_arrays(states, [draw_key(i) for i in (7, 8)])
            assert [ordinal, next_ordinal] == expected.tolist()
            assert [logp, next_logp] == pytest.approx(probs.tolist(), abs=1e-6)
            assert visible.has_step(settled)
            assert visible.used == 4
            assert visible.rows.dtype == torch.bfloat16
            for i, state in enumerate(states):
                expected_rows = state._packed_context[[state._out_start, state._out_start + 1 + model.history.slots]]
                torch.testing.assert_close(visible.rows[i * 2:i * 2 + 2].float(), expected_rows.float(), atol=0.015, rtol=0.01)

    asyncio.run(exercise())


def test_recipe_actor_counts_overlapping_prepare_and_sample_service(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    opening = _decision("test", 8, "opening", 0)
    current = _decision("test", 8, "current", 1)
    settled = RecipeStep(opening, 0, RecipeTargets((0,), current.entities, (0,)), after=current)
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
                tasks.create_task(actor("first", current, (settled,), 1))
                await asyncio.wait_for(sampling.wait(), 5)
                tasks.create_task(actor("second", opening, (), 2))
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
                actor(str(i), decision, (), i) for i, decision in enumerate(decisions)
            ))
            assert [choice[2].decision for choice in choices] == decisions
            assert actor.metrics()["batch_widths"] == {"2": 2}
            # Both halves stop on work_limit without shrinking target width to remaining producers.
            assert actor.metrics()["batch_triggers"] == {"work_limit": 2}
            assert len(prepare_jobs) == 2
            assert len(workers) == 4 and set(workers) <= set(prepare_jobs)

    asyncio.run(exercise())


@pytest.mark.parametrize("wake", ["full", "timeout", "busy_timeout", "drain"])
def test_actor_prefetches_on_quorum_deadline_or_producer_drain(monkeypatch: pytest.MonkeyPatch, wake: str) -> None:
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
                return actor._enqueue_root(str(key), decision, (), key, None)

            first = [request(i) for i in range(4)]
            try:
                await started.wait()
                now = 6.0
                with actor._cond:
                    tail = [request(4), request(5)]
                await waiting.wait()
                assert len(actor._pending) == 2 and not packed.is_set()
                if wake == "drain":
                    # Two games have ended. The other four are still sampling,
                    # so both remaining producers are ready without a timeout.
                    actor.set_producers(6)
                elif wake == "full":
                    tail.extend([request(6), request(7)])
                else:
                    if wake == "timeout":
                        release.set()
                        await asyncio.gather(*first)
                        assert len(actor._pending) == 2 and not packed.is_set()
                    now = 36.0
                    with actor._cond:
                        actor._event_gen += 1
                        actor._cond.notify_all()
                await asyncio.wait_for(packed.wait(), 2)
            finally:
                release.set()
            await asyncio.gather(*first, *tail)
            stats = actor.metrics()
            assert stats["batches"] == 2
            assert stats["batch_widths"] == ({"4": 2} if wake == "full" else {"2": 1, "4": 1})
            if wake in ("timeout", "busy_timeout"):
                assert stats["batch_triggers"] == {"full_width": 1, "wait_timeout": 1}
            else:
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

    # The L4 run had dense batches below the 64-request limit that passed
    # the span/row checks but overflowed a packed column in bucket 64.
    tried.clear()

    def dense_columns(root, slots, parts, size, batch, *, dedicated):
        tried.append(batch)
        return _BUCKET_OVERFLOW if batch == 64 else sentinel

    monkeypatch.setattr(graphs, "_prepare_bucket", dense_columns)
    dense = fake_root(size=40_000, span=3184, row_count=3851)
    assert graphs.prepare(dense, slots=list(range(56))) is sentinel
    assert tried == [64, 128]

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
    step = RecipeStep(before, 0, RecipeTargets((0,), current.entities, (0,)), after=current)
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
            first = asyncio.create_task(actor("one", current, (step,), 1))
            try:
                await asyncio.wait_for(started.wait(), 2)
                second = asyncio.create_task(actor("two", current, (step,), 2))
                await asyncio.wait_for(ready.wait(), 2)
                third = asyncio.create_task(actor("three", current, (step,), 3))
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
    step = RecipeStep(before, 0, RecipeTargets((0,), current.entities, (0,)), after=current)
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
            await asyncio.gather(actor._enqueue(inputs, 1, 1), actor._enqueue(inputs, 2, 1))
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
                actor("one", valid, (), 1),
                actor("two", invalid, (), 2),
                actor("three", valid, (), 3),
                return_exceptions=True,
            )
            assert isinstance(first, RecipeError) and isinstance(second, RecipeError)
            assert not isinstance(tail, BaseException) and tail[2].decision is valid
            assert actor.metrics()["batch_widths"] == {"1": 1}

    asyncio.run(exercise())


@pytest.mark.parametrize("failure", ["pack", "sample"])
def test_actor_isolates_batch_failure_and_drains_tail(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    before = _decision("test", 8, "opening", 0)
    current = _decision("test", 8, "next", 1)
    step = RecipeStep(before, 0, RecipeTargets((0,), current.entities, (0,)), after=current)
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
                tail = actor._enqueue(inputs, 3, 1)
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
                tail = [actor._enqueue(inputs[i], i, 1) for i in range(4, 7)]
                await ready.wait()
                tail[1].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await tail[1]
            finally:
                release.set()
            results = await asyncio.gather(*first, tail[0], tail[2])
            assert order == [("submit", 4), ("submit", 3), ("deliver", 4), ("deliver", 3)]
            for result, i in zip(results, (0, 1, 2, 3, 4, 6), strict=True):
                assert result.prepared is inputs[i].prepared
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
    step = RecipeStep(before, 0, RecipeTargets((0,), after.entities, (0,)), after=after)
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
            result = await actor("one", after, (step,), 7)
            assert result[2].decision is after
            assert len(history_threads) == 1 and history_threads[0] in prepare_jobs
            if device == "cuda":
                assert len(tile_threads) >= 1
                assert set(tile_threads) <= set(prepare_jobs)

    asyncio.run(exercise())


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_actor_history_records_cover_selection_removals_and_mixed_operands(device: str) -> None:
    from dataclasses import replace

    import numpy as np

    from autospire.recipes import RecipeRows
    from autospire.representation.packing import history_records

    def rows(*terms):
        return RecipeRows(len(terms), np.arange(len(terms) + 1, dtype=np.uint32), np.array(terms, np.uint32), None)

    from autospire.torch_model.recipe_policy import RecipePolicy

    torch.manual_seed(713)
    model = RecipePolicy(
        16, 64,
        operations=("play_card", "select_one", "cancel", "finish_selection"),
        roles=("target", "row", "col"),
        categories=("room",),
        compute_dtype="bfloat16", heads=4, schedule="A | B", history_slots=4, history_layers=2,
    ).to(device)
    action = RecipeAction("play_card", 0, (
        RecipeOperand("target", "row", 1), RecipeOperand("row", "scalar", -3),
        RecipeOperand("col", "category", "room"),
    ))
    routes = RecipeRoutes((
        action, RecipeAction("select_one", 1, (RecipeOperand("target", "row", 0),)),
        RecipeAction("cancel", 2, ()), RecipeAction("finish_selection", 3, ()),
    ))
    frame = DecisionRecipes("r", rows(1, 2, 3), (("hand", 3),), (), routes)
    after = replace(frame, entities=rows(4, 2), sections=(("hand", 2),), routes=None)
    empty = RecipeTargets((), frame.entities, ())
    removed = RecipeTargets((0,), after.entities, (0,), (2,))
    steps = (
        RecipeStep(frame, 0, empty, after=frame),
        RecipeStep(frame, 1, removed, after=after),
        RecipeStep(frame, 2, empty, after=frame),
        RecipeStep(frame, 3, empty, after=frame),
        RecipeStep(frame, 0, removed, after=after),
    )
    packed = model.prepare_settled_steps(steps)
    plan = history_records(packed)
    source, target, actions, operands, changes = np.split(plan.indices, np.cumsum(plan.sizes[:-1]))
    actions = actions.reshape(-1, 4)
    changes = changes.reshape(-1, 2)
    assert len(changes) == len(source) + len(target)
    assert sorted([*actions[:, 0], *changes[:, 0]]) == list(range(len(steps) + packed.boundaries[-1]))
    assert actions[:, 1].tolist() == [model._operation_ids[routes.actions[i].operation] for i in (0, 1, 2, 3, 0)]
    assert actions[:, 2:].tolist() == [[0, 3], [3, 4], [4, 4], [4, 4], [4, 7]]
    assert operands.reshape(-1, 3)[:, 0].tolist() == [0, 1, 2, 0, 0, 1, 2]
    assert operands.reshape(-1, 3)[:, 2].tolist() == [
        0, -3, model._category_ids["room"], packed.offsets[2], packed.offsets[-3], -3, model._category_ids["room"],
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


async def _submit_native(
    actor: RecipeActor, items: Sequence[BatchItem],
    *, submit: Callable[[list[tuple[int, Choice | str]]], None] | None = None,
) -> list[Choice | str]:
    """Collect the indexed results of one native submission."""
    results: dict[int, Choice | str] = {}
    errors: list[Exception] = []
    done = Event()

    def receive(rows: list[tuple[int, Choice | str]]) -> None:
        results.update(rows)
        if submit is not None:
            submit(rows)
        done.set()

    def fail(error: Exception) -> None:
        errors.append(error)
        done.set()

    actor.submit_roots(
        items, [actor.prepare_root(d, None, c) for _, d, _, _, c in items],
        on_roots=receive, on_error=fail,
    )
    assert await asyncio.to_thread(done.wait, 5)
    if errors:
        raise errors[0]
    return [results[i] for i in range(len(items))]


def test_actor_native_batch_matches_single_runs_with_selection_actions() -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    choice = _selection()
    settled = RecipeStep(finite, 0, RecipeTargets((0,), choice.entities, (0,)), after=choice)

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=3, wait_seconds=0.05, work_limit=128) as actor:
            items: list[BatchItem] = [
                ("a", choice, (settled,), 1, "ironclad"),
                ("b", finite, (), 2, "ironclad"),
                ("c", choice, (settled,), 3, "ironclad"),
            ]
            first, second = await asyncio.gather(_submit_native(actor, items[:1]), _submit_native(actor, items[1:]))
            assert actor.metrics()["batch_widths"] == {"3": 1}
            actor.set_width(1)
            for result, (name, decision, steps, seed, character) in zip(first + second, items, strict=True):
                expected = await actor(f"single-{name}", decision, steps, seed, character=character)
                assert not isinstance(result, str)
                assert result[0] == expected[0]
                assert result[1] == pytest.approx(expected[1], abs=1e-6)
                assert result[2].decision is decision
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
            with actor._cond:
                first = actor._enqueue(inputs, 1, 1)
                cancelled = actor._enqueue(inputs, 2, 1)
                cancelled.cancel()
            await observed.wait()
            with actor._lock:
                assert len(actor._pending) == 1
            second = actor._enqueue(inputs, 3, 1)
            draws = await asyncio.gather(first, second)
            with torch.no_grad():
                states = model.decisions((inputs.prepared,) * 2, (None, None))
                expected, _ = model.sample_roots_arrays(states, [draw_key(i) for i in (1, 3)])
            assert [draw.ordinal for draw in draws] == expected.tolist()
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

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            enqueue = actor._build_root_inputs

            def root(name, *args, **kwargs):
                if name == "root":
                    raise EngineError("bad root")
                if name == "bad":
                    raise RecipeError("bad recipe")
                return enqueue(name, *args, **kwargs)

            monkeypatch.setattr(actor, "_build_root_inputs", root)
            result = await _submit_native(actor, [
                ("root", finite, (), 1, "ironclad"),
                ("bad", finite, (), 2, "ironclad"),
                ("ok", finite, (), 3, "ironclad"),
            ])
            assert result[:2] == ["bad root", "bad recipe"]
            assert not isinstance(result[2], str) and result[2][2].decision is finite
            assert list(actor._histories) == ["ok"]
            assert await _submit_native(actor, [("root", finite, (), 4, "ironclad")]) == ["bad root"]

            def fatal(*args, **kwargs):
                raise PolicyResourceError("limit")

            monkeypatch.setattr(actor, "_sample", fatal)
            with pytest.raises(PolicyResourceError, match="limit"):
                await _submit_native(actor, [("fatal", finite, (), 5, "ironclad")])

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


def test_native_batch_delivers_one_complete_submission_after_scheduler_split(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.engine.transport import EngineError

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    choice = _selection()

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

            monkeypatch.setattr(actor, "_build_root_inputs", root)
            actor.set_width(2)
            items: list[BatchItem] = [
                ("plain", finite, (), 1, "ironclad"),
                ("failure", finite, (), 2, "ironclad"),
                ("a", choice, (), 3, "ironclad"),
                ("b", choice, (), 4, "ironclad"),
            ]
            results = await _submit_native(actor, items, submit=submit)
            assert results[1] == "bad root"
            assert actor.metrics()["batch_widths"] == {"1": 1, "2": 1}
            assert len(submitted) == 1 and sorted(submitted[0]) == [0, 1, 2, 3]

    asyncio.run(exercise())


@pytest.mark.parametrize("wait_seconds", [0.0, 0.05])
def test_busy_actor_prefetches_only_one_timeout_batch(monkeypatch: pytest.MonkeyPatch, wait_seconds: float) -> None:
    from types import SimpleNamespace

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    decision = _decision("test", 8, "first", 1)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered, prefetched, checked = asyncio.Event(), asyncio.Event(), asyncio.Event()
        release = Event()

        def prepare(plan, slots):
            if len(slots) == 1:
                loop.call_soon_threadsafe(prefetched.set)
            return slots

        def finish(items):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            return [(0, -0.5, item) for item in items]

        graphs = SimpleNamespace(prepare=prepare, launch=lambda slots, items, visible: items, finish=finish)
        async with asyncio.timeout(5), RecipeActor(model, width=4, concurrency=12, wait_seconds=wait_seconds, work_limit=128) as actor:
            actor.set_producers(12)
            monkeypatch.setattr(actor, "graphs", graphs)
            take = actor._take

            def observe(width, cutoff):
                ids = take(width, cutoff)
                if prefetched.is_set():
                    loop.call_soon_threadsafe(checked.set)
                return ids

            def enqueue(i):
                return actor._enqueue_root(str(i), decision, (), i, None)

            monkeypatch.setattr(actor, "_take", observe)
            with actor._cond:
                requests = [enqueue(i) for i in range(4)]
            try:
                await entered.wait()
                requests.append(enqueue(4))
                # The deadline must wake the scheduler even without new arrivals.
                await asyncio.wait_for(prefetched.wait(), 2)
                # Once the next replay is covered, allow a full batch to form
                # behind it, even if the configured timeout is zero.
                requests.append(enqueue(5))
                await checked.wait()
                with actor._cond:
                    assert len(actor._pending) == 1
                    requests.extend(enqueue(i) for i in range(6, 9))
            finally:
                release.set()
            await asyncio.gather(*requests)
            stats = actor.metrics()
            assert stats["batch_widths"] == {"1": 1, "4": 2}
            assert stats["batch_triggers"] == {"full_width": 2, "wait_timeout": 1}
            assert stats["settled_prepare_overlap_ms"] > 0

    asyncio.run(exercise())


@pytest.mark.parametrize("reverse", [False, True])
def test_evaluation_keeps_per_run_history_with_precompiled_and_new_roots(reverse: bool) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    async def exercise() -> None:
        model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
        first, second = (_decision("test", 8, f"r{i}", i) for i in range(2))
        step = RecipeStep(first, 0, RecipeTargets((0,), second.entities, (0,)), after=second)
        async with RecipeActor(model, width=2, concurrency=2, wait_seconds=.01, work_limit=65536) as actor:
            actor.graphs = ActorGraphs(model, 2)
            prepared = actor.prepare_root(second, None, None)
            calls = [
                actor("continued", second, (step,), 7, prepared=prepared),
                actor("opening", first, (), 8),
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


def test_resident_actor_advances_once_per_step_and_reuses_its_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    frames = [_decision("test", 8, str(i), i % 8) for i in range(3)]
    steps = [
        RecipeStep(before, i % 2, RecipeTargets((0,), after.entities, (0,)), after=after)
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
            await actor("run", frames[1], steps[:1], 7)
            torch.testing.assert_close(graphs.pool.latest[0], expected[1], atol=1e-5, rtol=1e-5)
            assert static_slots == [[0]]
            prepared = actor.prepare_root(frames[2], None, None)
            await actor("run", frames[2], steps, 8, prepared=prepared)
            torch.testing.assert_close(graphs.pool.latest[0], expected[2], atol=1e-5, rtol=1e-5)
            assert static_slots == [[0], [0]]
            actor.finish("run")

            # A fresh game on the same slot must see only its opening.
            actor.set_greedy(True)
            ordinal, logp, _ = await actor("next", frames[0], (), 9)
            assert not graphs.pool.latest.count_nonzero()
            scores = model.decisions((model.prepare_decision(frames[0]),), (None,))[0].root_log_probs
            assert ordinal == int(scores.argmax()) and logp == pytest.approx(float(scores.detach().max()), abs=1e-6)
            assert static_slots == [[0], [0], [0]]
            assert actor.metrics()["resident_eager_batches"] == 3
            actor.reset_metrics()
            assert actor.metrics()["resident_eager_batches"] == 0
            actor.finish("next")

    asyncio.run(exercise())


def test_cancelled_resident_inference_drains_before_slot_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    before, after = (_decision("test", 8, str(i), i) for i in range(2))
    step = RecipeStep(before, 0, RecipeTargets((0,), after.entities, (0,)), after=after)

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
            pending = asyncio.create_task(actor("old", after, (step,), 5))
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
            await actor("new", before, (), 6)
            assert not actor.graphs.pool.latest.count_nonzero()
            actor.finish("new")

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

        def launch(self, plan, items, visible_round):
            tag = "A" if plan[0] == 0 else "B"
            events.append(f"launch:{tag}")
            return tag, items

        def finish(self, flight):
            tag, items = flight
            events.append(f"finish:{tag}")
            return [(0, -0.5, item) for item in items]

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


@pytest.mark.parametrize("wait,tail", [(0.004, 0.002), (0.001, 0.001), (0.0, 0.0)])
def test_high_concurrency_wait_shrinks_only_when_quorum_is_unreachable(wait: float, tail: float) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=64, concurrency=128, wait_seconds=wait, work_limit=65536) as actor:
            actor.set_producers(48)
            assert actor.batch_wait_seconds == wait
            actor.set_producers(47)
            assert actor.batch_wait_seconds == tail
            actor.set_producers(128)
            assert actor.batch_wait_seconds == wait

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


def test_cancelled_packed_batch_does_not_strand_ready_root() -> None:
    from collections import deque
    from time import perf_counter

    from autospire.torch_model.recipe_runtime import _Request, _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=65536) as actor:
            decision = _decision("test", 8, "plain", 1)
            root = _RootInputs(model.prepare_decision(decision), None, ())
            delivered = []

            def fail(error: Exception) -> None:
                raise error

            batch = [_Request(root, 2, 1, perf_counter(), delivered.append, fail, lambda: True)]
            live = [_Request(root, 3, 1, perf_counter(), delivered.append, fail, lambda: False)]
            ready = deque((requests, actor._prepare_batch(requests), "full_width") for requests in (batch, live))
            job = actor._dispatch_ready(ready, packing=False)
            assert job is not None and not ready
            actor._deliver(job)
            assert len(delivered) == 1 and delivered[0].prepared.decision is decision

    asyncio.run(exercise())

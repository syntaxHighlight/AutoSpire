"""Exercise RecipeActor run-owned history isolation and concurrent choice batching."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeOperand
from autospire.representation.recipe_steps import RecipeStep
from autospire.torch_model.recipe_policy import draw_key
from autospire.torch_model.recipe_runtime import BatchItem, Choice, RecipeActor, recipe_policy


def _decision(vocabulary_id: str, table_size: int, revision: str, index: int) -> DecisionRecipes:
    from tests.autospire.conftest import native_decision

    del vocabulary_id, table_size
    return native_decision(
        revision,
        [[index]],
        sections=(("hand", 1),),
        actions=(
            RecipeAction("end_turn", 0, ()),
            RecipeAction("leave_room", 1, ()),
        ),
    )


def _step(
    before: DecisionRecipes,
    after: DecisionRecipes,
    ordinal: int = 0,
    *,
    pairs: tuple[tuple[int, int], ...] = ((0, 0),),
    removed: tuple[int, ...] = (),
    prepared: object | None = None,
) -> RecipeStep:
    from tests.autospire.conftest import native_decision, native_step

    linked = native_decision(
        after.revision,
        after.entities,
        sections=after.sections,
        relations=tuple(after.relations),
        actions=after.routes.actions if after.routes is not None else (),
        previous=before,
        pairs=pairs,
        removed=removed,
    )
    return native_step(before, linked, ordinal, prepared=prepared)  # type: ignore[arg-type]


def _selection() -> DecisionRecipes:
    from tests.autospire.conftest import native_decision

    return native_decision(
        "selection",
        [[1]],
        sections=(("hand", 1),),
        actions=(
            RecipeAction("select_one", 0, (RecipeOperand("target", "row", 0),)),
            RecipeAction("finish_selection", 1, ()),
            RecipeAction("cancel", 2, ()),
        ),
    )


def test_actor_selection_steps_use_independent_draws_and_visible_rows() -> None:
    from autospire.torch_model.visible_round import VisibleRound

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    first, second = _selection(), _selection()

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            visible = VisibleRound(model.device, 16, 8)
            actor.visible_round = visible
            ordinal, logp, prepared = await actor("run", first, (), 7)
            settled = _step(first, second, ordinal, prepared=prepared)
            next_ordinal, next_logp, next_prepared = await actor("run", second, (settled,), 8)
            assert actor.metrics()["requests"] == 2
            with torch.no_grad():
                states = model.decisions((prepared, next_prepared))
                expected, probs = model.sample_roots_arrays(states, [draw_key(i) for i in (7, 8)])
            assert [ordinal, next_ordinal] == expected.tolist()
            assert [logp, next_logp] == pytest.approx(probs.tolist(), abs=1e-6)
            assert visible.has_step(settled)
            assert visible.used == 4
            assert visible.rows.dtype == torch.bfloat16
            for i, state in enumerate(states):
                expected_rows = state._packed_context[[state._out_start, state._out_start + 1]]
                torch.testing.assert_close(visible.rows[i * 2:i * 2 + 2].float(), expected_rows.float(), atol=0.015, rtol=0.01)

    asyncio.run(exercise())


def test_recipe_actor_counts_overlapping_prepare_and_sample_service(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    opening = _decision("test", 8, "opening", 0)
    current = _decision("test", 8, "current", 1)
    settled = _step(opening, current, 0)
    # Advance one shared virtual clock only inside the controlled work intervals.
    now = 0
    monkeypatch.setattr("autospire.torch_model.recipe_runtime.perf_counter", lambda: now)

    async def exercise() -> None:
        nonlocal now
        loop = asyncio.get_running_loop()
        sampling = asyncio.Event()
        overlap = Event()
        prepare = model.prepare_decision
        sample = model.sample_roots_arrays

        def prepare_root(decision, **kwargs):
            nonlocal now
            if decision is current:
                now += 1
            else:
                now += 5
                overlap.set()
            return prepare(decision, **kwargs)

        def sample_roots(states, keys, **kwargs):
            nonlocal now
            if not overlap.is_set():
                loop.call_soon_threadsafe(sampling.set)
                assert overlap.wait(5), "second root did not start while the first sample was in flight"
            else:
                now += 3
            return sample(states, keys, **kwargs)

        monkeypatch.setattr(model, "prepare_decision", prepare_root)
        monkeypatch.setattr(model, "sample_roots_arrays", sample_roots)
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=32) as actor:
            prep_submit = actor._ensure_prepare_executor().submit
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
            assert now - started == 12
            metrics = actor.metrics()
            assert metrics["peak_ready_requests"] == 1
            assert metrics["root_prepare_service_ms"] == 6000
            assert metrics["settled_prepare_service_ms"] == 6000
            assert metrics["settled_prepare_await_ms"] == 7000
            assert metrics["sample_service_ms"] == 8000
            assert metrics["host_prepare_service_ms"] == 7000
            assert metrics["device_service_ms"] == 10000
            actor.reset_metrics()
            assert actor.metrics() == empty

    asyncio.run(exercise())


@pytest.mark.parametrize("read_logps", [False, True])
def test_native_eager_host_timing_includes_packing_and_final_pull(
    monkeypatch: pytest.MonkeyPatch, read_logps: bool,
) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    frame = _decision("test", 8, "opening", 1).native_frame
    assert frame is not None
    depth = model.noncombat_map_depth
    raw = frame._raw
    now = 0
    monkeypatch.setattr("autospire.torch_model.recipe_runtime.perf_counter", lambda: now)

    def inputs():
        nonlocal now
        now += 2
        return [(0, "run", "ironclad", 0, 19, 11, False, raw, raw.scene(depth), None, None)]

    batches = iter([SimpleNamespace(slots=[0], to_eager_inputs=inputs), None])
    sample = model.sample_roots_arrays

    def sample_roots(*args, **kwargs):
        nonlocal now
        now += 3
        return sample(*args, **kwargs)

    def take(*args):
        nonlocal now
        now += 1
        batch = next(batches)
        return batch, [], batch is None

    def submit(slots, ordinals, logps, errors):
        nonlocal now
        now += 4
        assert slots == [0] and ordinals[0] in (0, 1) and errors is None
        if read_logps:
            assert len(logps) == 1 and logps[0] <= 0
        else:
            assert logps is None

    def deferred(work, *args):
        def result():
            nonlocal now
            now += 1  # Queue delay is visible to the waiting driver only.
            return work(*args)

        return SimpleNamespace(result=result)

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            empty = actor.metrics()
            engine = SimpleNamespace(take_batch=take, submit_batch=submit)
            with monkeypatch.context() as patch:
                patch.setattr(model, "sample_roots_arrays", sample_roots)
                patch.setattr(actor._executor, "submit", deferred)
                actor.drive_native_rollout(engine, on_ended=lambda _: None, scene_depth=depth, read_logps=read_logps)
            metrics = actor.metrics()
            assert metrics["requests"] == metrics["batches"] == 1
            assert metrics["sample_service_ms"] == 5000
            assert metrics["host_prepare_service_ms"] == 2000
            assert metrics["native_take_ms"] == 2000
            assert metrics["native_wait_ms"] == 6000
            assert metrics["native_submit_ms"] == 4000
            assert metrics["mean_queue_wait_ms"] is metrics["device_service_ms"] is None
            assert metrics["root_prepare_service_ms"] is metrics["settled_prepare_service_ms"] is None
            assert metrics["graph_buckets"] == {} and metrics["resident_eager_batches"] == 0
            actor.reset_metrics()
            assert actor.metrics() == empty

    asyncio.run(exercise())


def test_native_replays_count_only_launched_rows_and_time_fallbacks_and_drains(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    now = 0
    monkeypatch.setattr("autospire.torch_model.recipe_runtime.perf_counter", lambda: now)
    events = []
    # A prepare miss (3), launch misses (1, 5), and a poll between the two tail batches.
    pulls = iter([0, 1, 2, 3, 4, None, 5, None])
    buckets = (4, 16, 8, 4, 4, 8)
    rows = (64, 700, 97, 55, 33, 99)

    def take(*args):
        nonlocal now
        now += 1
        i = next(pulls)
        if i is None:
            return None, [], ("submit", 4) in events
        slots = [0, 6] if i == 0 else [i]
        return SimpleNamespace(slots=slots, visible_keys=slots, token_counts=[1] * len(slots)), [], False

    def submit(slots, ordinals, logps, errors):
        nonlocal now
        now += 13
        events.append(("submit", slots[0]))
        assert ordinals == slots and len(logps) == len(slots) and errors is None

    def prepare(batch, *, greedy):
        nonlocal now
        now += 2
        i = batch.slots[0]
        if i == 3:
            return None
        starts = np.full(buckets[i] + 1, rows[i], dtype=np.int32)
        host = SimpleNamespace(views=(None,) * 7 + (starts,))
        return SimpleNamespace(
            batch=buckets[i], backbone_cap=buckets[i] * 64, bucket_label=str(buckets[i]),
            host=host, slots=batch.slots,
        )

    def launch(plan, keys, counts, visible, read_logps):
        assert read_logps
        nonlocal now
        now += 3
        i = plan.slots[0]
        events.append(("launch", i))
        return None if i in (1, 5) else plan

    def finish(plan):
        nonlocal now
        now += 11
        events.append(("finish", plan.slots[0]))
        plan.host.views[7].fill(0)  # This slab can be reused immediately after finish.
        return plan.slots, [-0.5] * len(plan.slots)

    def eager(batch, depth, read_logps):
        assert read_logps
        nonlocal now
        now += 5
        events.append(("eager", batch.slots[0]))
        return batch.slots, [-0.5] * len(batch.slots)

    def dispatch(work, *args):
        value = work(*args)

        def result():
            nonlocal now
            now += 7
            return value

        return SimpleNamespace(result=result)

    async def exercise() -> None:
        async with RecipeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            empty = actor.metrics()
            engine = SimpleNamespace(take_batch=take, submit_batch=submit)
            graphs = SimpleNamespace(prepare_native_batch=prepare, launch_native=launch, finish_native=finish)
            with monkeypatch.context() as patch:
                patch.setattr(actor, "graphs", graphs)
                patch.setattr(actor, "_sample_native_eager", eager)
                patch.setattr(actor._executor, "submit", dispatch)
                actor.drive_native_rollout(engine, on_ended=lambda _: None)
            assert [i for name, i in events if name == "submit"] == list(range(6))
            assert events.index(("launch", 1)) < events.index(("finish", 0))
            assert events.index(("eager", 1)) < events.index(("launch", 2))
            metrics = actor.metrics()
            assert metrics["requests"] == 7 and metrics["batch_triggers"] == {"native": 6}
            assert metrics["batch_widths"] == {"1": 5, "2": 1}
            assert metrics["resident_eager_batches"] == 3
            assert metrics["sample_service_ms"] == (5 * 3 + 3 * 5) * 1000
            assert metrics["host_prepare_service_ms"] == 6 * 2000
            assert metrics["native_take_ms"] == 8 * 1000
            assert metrics["native_wait_ms"] == (8 * 7 + 3 * 11) * 1000
            assert metrics["native_submit_ms"] == 6 * 13000
            assert metrics["graph_buckets"] == {
                "4": {"replays": 2, "valid_rows": 97, "capacity_rows": 512, "fill_fraction": 97 / 512},
                "8": {"replays": 1, "valid_rows": 97, "capacity_rows": 512, "fill_fraction": 97 / 512},
            }
            actor.reset_metrics()
            assert actor.metrics() == empty

    asyncio.run(exercise())


def test_actor_queues_only_one_prepare_job_per_batch(record_workers, monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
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
            prepare_jobs = record_workers(actor._ensure_prepare_executor())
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
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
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
    from autospire.torch_model.actor_graph import _BUCKET_OVERFLOW, ActorGraphs
    from autospire.torch_model.static_buckets import ACTOR_GRAPH_BUCKETS, default_actor_bucket

    assert tuple(b.label for b in ACTOR_GRAPH_BUCKETS[:4]) == ("4", "8", "16", "24")
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    model.entities.compute_dtype = torch.bfloat16
    model._frozen_cache_valid = True
    graphs = ActorGraphs(model, host_slots=2)
    monkeypatch.setattr("autospire.torch_model.actor_graph.cuda_graph_enabled", lambda: True)
    seen_buckets: list[str] = []

    def fake_layout(bucket):
        seen_buckets.append(bucket.label)
        return None  # Stop after bucket selection without touching CUDA buffers.

    monkeypatch.setattr(graphs, "_bucket_layout", fake_layout)

    def fake_root(size: int, span: int, row_count: int):
        from unittest.mock import Mock

        root = Mock()
        root.entities.indices.size = size
        root.entities.row_count = row_count
        root.plan.starts = (0, span)
        root.raw_settled = None
        root.settled = None
        return root

    # Verify bucket selection stops at first valid bucket when _prepare_bucket succeeds.
    sentinel = object()
    monkeypatch.setattr(graphs, "_prepare_bucket", lambda root, parts, bucket: (
        seen_buckets.append(bucket.label) or sentinel  # type: ignore[func-returns-value]
    ))

    def fake_root_n(size: int, span: int, row_count: int, count: int):
        r = fake_root(size=size, span=span, row_count=row_count)
        r.plan.output_spans = [(0, 1)] * count
        r.sampling.uniforms = np.zeros(count, dtype=np.float32)
        return r

    # Small normal batch picks bucket 4 instead of 16.
    assert graphs.prepare(fake_root_n(size=500, span=64, row_count=64, count=3)) is sentinel
    # Dense 3-slot batch exceeding bucket 4 span (4*64=256) promotes cleanly to bucket 8.
    assert graphs.prepare(fake_root_n(size=500, span=300, row_count=64, count=3)) is sentinel
    # Dense 5-slot batch exceeding bucket 8 terms (8*1536=12288) promotes to bucket 16.
    assert graphs.prepare(fake_root_n(size=13_000, span=100, row_count=64, count=5)) is sentinel
    # Folded entities exceeding bucket 4 rows (4*144=576) with tiny span promote to bucket 8.
    assert graphs.prepare(fake_root_n(size=500, span=16, row_count=600, count=4)) is sentinel
    # Late-game 64-slot batch with dense raw rows (8500) and compact span (2600) hits 64@3072, not 128.
    assert graphs.prepare(fake_root_n(size=75_000, span=2600, row_count=8500, count=64)) is sentinel
    # If a small bucket fails internal packing (e.g. >4*16 actions), prepare() promotes to the next bucket.
    tried: list[str] = []

    def fail_bucket_4(root, parts, bucket):
        tried.append(bucket.label)
        return _BUCKET_OVERFLOW if bucket.label == "4" else sentinel

    monkeypatch.setattr(graphs, "_prepare_bucket", fail_bucket_4)
    assert graphs.prepare(fake_root_n(size=500, span=64, row_count=64, count=3)) is sentinel
    assert tried == ["4", "8"]

    # Dense batch exceeding bucket 64@3072 span (3184) tries 64 before falling back to 128.
    tried.clear()

    def dense_columns(root, parts, bucket):
        tried.append(bucket.label)
        return _BUCKET_OVERFLOW if bucket.label == "64" else sentinel

    monkeypatch.setattr(graphs, "_prepare_bucket", dense_columns)
    dense = fake_root_n(size=40_000, span=3184, row_count=3851, count=56)
    assert graphs.prepare(dense) is sentinel
    assert tried == ["64", "128"]

    # When graph_replay_only is sealed with only bucket 16 captured, small batch skips uncaptured 4 & 8 and hits 16.
    monkeypatch.setattr(graphs, "_prepare_bucket", lambda root, parts, bucket: (
        seen_buckets.append(bucket.label) or sentinel  # type: ignore[func-returns-value]
    ))
    model.scene._cuda_graphs.put(graphs._graph_key(default_actor_bucket(16)), object())
    model.scene.seal_cuda_graphs()
    assert graphs.prepare(fake_root_n(size=500, span=64, row_count=64, count=3)) is sentinel
    assert seen_buckets == ["4", "8", "16", "8", "64@3072", "16"]


def test_actor_prepares_only_one_batch_ahead_and_drains_cancelled_work(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    before = _decision("test", 8, "before", 0)
    current = _decision("test", 8, "current", 1)
    step = _step(before, current, 0)
    release = Event()
    packed = 0
    sampled = 0

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        started, ready = asyncio.Event(), asyncio.Event()
        pack = model.prepare_root_batch
        sample = model.sample_roots_arrays

        def prepare(items, keys, **kwargs):
            nonlocal packed
            batch = pack(items, keys, **kwargs)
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

        monkeypatch.setattr(model, "prepare_root_batch", prepare)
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


def test_actor_root_preparation_error_fails_only_its_batch() -> None:
    from dataclasses import replace

    from autospire.recipes import RecipeError

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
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

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    current = _decision("test", 8, "next", 1)
    inputs = _RootInputs(model.prepare_decision(current))
    release = Event()
    pack = model.prepare_root_batch
    sample = model.sample_roots_arrays

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        prepared = asyncio.Event()

        def prepare(items, keys, **kwargs):
            if len(items) == 1:
                loop.call_soon_threadsafe(prepared.set)
                if failure == "pack":
                    raise ValueError("tail pack error")
            return pack(items, keys, **kwargs)

        def draw(states, keys, **kwargs):
            if len(states) == 2:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
                if failure == "sample":
                    raise ValueError("first sample error")
            return sample(states, keys, **kwargs)

        monkeypatch.setattr(model, "prepare_root_batch", prepare)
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
            return recipe_policy(8, ModelConfig(16, 2, "A | B"))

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
    from autospire.torch_model import sampling_policy as policy
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    inputs = [_RootInputs(model.prepare_decision(_decision("test", 8, str(i), i))) for i in range(7)]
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
            prepare_jobs = record_workers(actor._ensure_prepare_executor())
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
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    choice = _selection()
    settled = _step(finite, choice, 0)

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

    asyncio.run(exercise())


def test_queued_cancellation_cannot_fill_a_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.recipe_runtime import _RootInputs

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    inputs = _RootInputs(model.prepare_decision(_decision("test", 8, "first", 1)))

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
                states = model.decisions((inputs.prepared,) * 2)
                expected, _ = model.sample_roots_arrays(states, [draw_key(i) for i in (1, 3)])
            assert [draw.ordinal for draw in draws] == expected.tolist()
            assert actor.metrics()["batch_widths"] == {"2": 1}

    asyncio.run(exercise())


def test_recipe_actor_requests_high_priority_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from autospire.torch_model import recipe_runtime

    owner = Mock(wraps=recipe_runtime.DeviceExecutor)
    monkeypatch.setattr(recipe_runtime, "DeviceExecutor", owner)
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128):
            assert owner.call_args.kwargs["priority"] == -1

    asyncio.run(exercise())


def test_native_batch_isolates_slot_errors_and_propagates_resource_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.engine import EngineError
    from autospire.recipes import RecipeError
    from autospire.rollouts.recipe_collection import PolicyResourceError

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            enqueue = actor._build_root_inputs_from_state
            bad_root = _decision("test", 8, "bad_root", 0)
            bad_recipe = _decision("test", 8, "bad_recipe", 0)

            def root(decision, *args, **kwargs):
                if decision is bad_root:
                    raise EngineError("bad root")
                if decision is bad_recipe:
                    raise RecipeError("bad recipe")
                return enqueue(decision, *args, **kwargs)

            monkeypatch.setattr(actor, "_build_root_inputs_from_state", root)
            result = await _submit_native(actor, [
                ("root", bad_root, (), 1, "ironclad"),
                ("bad", bad_recipe, (), 2, "ironclad"),
                ("ok", finite, (), 3, "ironclad"),
            ])
            assert result[:2] == ["bad root", "bad recipe"]
            assert not isinstance(result[2], str) and result[2][2].decision is finite
            assert await _submit_native(actor, [("root", bad_root, (), 4, "ironclad")]) == ["bad root"]

            def fatal(*args, **kwargs):
                raise PolicyResourceError("limit")

            monkeypatch.setattr(actor, "_sample", fatal)
            with pytest.raises(PolicyResourceError, match="limit"):
                await _submit_native(actor, [("fatal", finite, (), 5, "ironclad")])

    asyncio.run(exercise())


def test_idle_actor_releases_last_batch() -> None:
    import gc
    from weakref import ref

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")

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
    from autospire.engine import EngineError

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    finite = _decision("test", 8, "start", 0)
    choice = _selection()

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(model, width=3, wait_seconds=0, work_limit=128) as actor:
            enqueue = actor._build_root_inputs_from_state
            bad_root = _decision("test", 8, "bad_root", 0)
            submitted = []

            def root(decision, *args, **kwargs):
                if decision is bad_root:
                    raise EngineError("bad root")
                return enqueue(decision, *args, **kwargs)

            def submit(results):
                submitted.append([i for i, _ in results])
                for i, result in results:
                    if i == 1:
                        assert result == "bad root"
                    else:
                        assert not isinstance(result, str)

            monkeypatch.setattr(actor, "_build_root_inputs_from_state", root)
            actor.set_width(2)
            items: list[BatchItem] = [
                ("plain", finite, (), 1, "ironclad"),
                ("failure", bad_root, (), 2, "ironclad"),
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

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    decision = _decision("test", 8, "first", 1)

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        entered, prefetched, checked = asyncio.Event(), asyncio.Event(), asyncio.Event()
        release = Event()

        def prepare(plan):
            if len(plan.sampling.uniforms) == 1:
                loop.call_soon_threadsafe(prefetched.set)
            return plan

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


def test_recipe_actor_submits_second_replay_before_first_readback_and_drains_before_run(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    d1 = _decision("test", 8, "d1", 1)
    d2 = _decision("test", 8, "d2", 2)

    events: list[str] = []

    class FakeGraphs:
        def __init__(self) -> None:
            self.turn = 0
            self.pool = None

        def prepare(self, root_plan, *, dedicated=False):
            slot = self.turn
            self.turn = 1 - self.turn
            return (slot, len(root_plan.sampling.uniforms))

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
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")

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
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")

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

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=65536) as actor:
            decision = _decision("test", 8, "plain", 1)
            root = _RootInputs(model.prepare_decision(decision))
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


def test_prepare_drawn_batch_matches_native_eager_without_rederiving_key() -> None:
    from autospire.torch_model.recipe_runtime import _RootInputs
    from autospire.torch_model.sampling_policy import uniform_from_key

    final_key = draw_key(0)
    assert uniform_from_key(final_key) < 0.5 < uniform_from_key(draw_key(final_key))

    torch.manual_seed(0)
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()

    decision = _decision("test", 8, "drawn-key", 1)
    frame = decision.native_frame
    assert frame is not None
    raw = frame._raw
    depth = model.noncombat_map_depth
    raw_item = (0, "run", None, 0, final_key, 11, False, raw, raw.scene(depth), None, None)
    native_batch = SimpleNamespace(to_eager_inputs=lambda: [raw_item])

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=65536) as actor:
            ordinals, logps = await actor.run(
                lambda: actor._sample_native_eager(native_batch, depth, read_logps=True),
            )
            assert logps is not None
            prepared = model.prepare_decision(decision)
            model.scene_encoder.precompile(prepared.encoding)
            packed = actor._prepare_drawn_batch([_RootInputs(prepared)], [final_key])
            assert packed.draws == [final_key]
            draws = await actor.run(lambda: actor._sample((), packed))
            assert len(draws) == 1
            assert draws[0].ordinal == ordinals[0] == 0
            assert draws[0].logp == pytest.approx(logps[0], abs=1e-6)
            assert actor._scheduler_thread is None
            assert actor._ready is None

    asyncio.run(exercise())


def test_actor_context_starts_without_scheduler_thread_and_native_wait_ignores_producers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    seen_waits: list[int] = []

    class _EmptyEngine:
        def take_batch(self, _max_w: int, _min_b: int, _work: int, wait_ms: int) -> tuple[None, list[object], bool]:
            seen_waits.append(wait_ms)
            return None, [], True

    async def exercise() -> None:
        async with RecipeActor(model, width=64, concurrency=128, wait_seconds=0.004, work_limit=65536) as actor:
            assert actor._scheduler_thread is None
            assert actor._ready is None
            assert all(t.name != "autospire-scheduler" for t in threading.enumerate())
            for prod in (48, 47, 1):
                actor.set_producers(prod)
                actor.drive_native_rollout(_EmptyEngine(), on_ended=lambda _: None)
            assert seen_waits == [4, 4, 4]
            assert actor._scheduler_thread is None
            assert actor._ready is None

    asyncio.run(exercise())


@pytest.mark.parametrize("failure_mode", ["launch_error", "take_interrupt", "submit_error", "eager_fallback_error"])
def test_drive_native_rollout_drains_inflight_and_releases_static_slabs_on_failure(
    monkeypatch: pytest.MonkeyPatch, failure_mode: str,
) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
    released: list[int] = []
    finished: list[int] = []
    submitted: list[list[int]] = []
    pulls_made = 0

    def take(*_args: object) -> tuple[object | None, list[object], bool]:
        nonlocal pulls_made
        idx = pulls_made
        pulls_made += 1
        if failure_mode == "take_interrupt" and idx == 1:
            raise InterruptedError("interrupted while batch 0 is in flight")
        if idx >= 2:
            return None, [], True
        return SimpleNamespace(slots=[idx], visible_keys=[idx + 10], token_counts=[1]), [], False

    def submit(slots: list[int], _ordinals: list[int], _logps: list[float] | None, _errors: object) -> None:
        submitted.append(list(slots))
        if failure_mode == "submit_error" and slots == [0]:
            raise RuntimeError("submit failed for batch 0")

    def prepare(batch: SimpleNamespace, *, greedy: bool) -> SimpleNamespace:
        del greedy
        slot = batch.slots[0]
        starts = np.full(5, 16, dtype=np.int32)
        return SimpleNamespace(
            batch=4,
            backbone_cap=256,
            bucket_label="4",
            host=SimpleNamespace(views=(None,) * 7 + (starts,)),
            slots=batch.slots,
            tag=slot,
        )

    def launch(plan: SimpleNamespace, _keys: object, _counts: object, _visible: object, _read_logps: bool) -> object:
        if failure_mode == "launch_error" and plan.tag == 1:
            raise RuntimeError("launch boom on batch 1")
        if failure_mode == "eager_fallback_error" and plan.tag == 0:
            return None  # Trigger eager fallback for batch 0 while batch 1 is already prepared.
        return plan

    def finish(plan: SimpleNamespace) -> tuple[list[int], list[float]]:
        finished.append(plan.tag)
        return plan.slots, [-0.5]

    def release(plan: SimpleNamespace) -> None:
        released.append(plan.tag)

    def eager(batch: SimpleNamespace, _depth: int, _read_logps: bool) -> tuple[list[int], list[float]]:
        if failure_mode == "eager_fallback_error":
            raise RuntimeError("eager fallback boom")
        return batch.slots, [-0.5]

    async def exercise() -> None:
        async with RecipeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            engine = SimpleNamespace(take_batch=take, submit_batch=submit)
            graphs = SimpleNamespace(
                prepare_native_batch=prepare,
                launch_native=launch,
                finish_native=finish,
                release=release,
            )
            monkeypatch.setattr(actor, "graphs", graphs)
            monkeypatch.setattr(actor, "_sample_native_eager", eager)
            expected_exc = InterruptedError if failure_mode == "take_interrupt" else RuntimeError
            with pytest.raises(expected_exc):
                actor.drive_native_rollout(engine, on_ended=lambda _: None)
            assert actor._scheduler_thread is None
            if failure_mode == "launch_error":
                # Batch 0 finished (draining its slab) and batch 1's launch failed (batch 1 slab handled cleanly).
                assert finished == [0]
                assert submitted == [[0]]
            elif failure_mode == "take_interrupt":
                # Batch 0 was drained via finally without submitting after interruption.
                assert finished == [0]
                assert submitted == []
            elif failure_mode == "submit_error":
                # Batch 0 submit raised after batch 1 was already launched; finally drained batch 1 without submitting.
                assert finished == [0, 1]
                assert submitted == [[0]]
            elif failure_mode == "eager_fallback_error":
                # Batch 0 eager fallback failed before batch 1 could launch, so batch 1's static slab was released.
                assert released == [1]
                assert finished == []
                assert submitted == []

    asyncio.run(exercise())


def test_cuda_host_ring_slot_sizing_respects_prepare_workers_and_minimum(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.host_workers import HostWorkers
    from autospire.torch_model import recipe_runtime

    recorded_slots: list[int] = []

    class _FakeGraphs:
        def __init__(self, _model: object, *, host_slots: int) -> None:
            recorded_slots.append(host_slots)

    monkeypatch.setattr(recipe_runtime, "ActorGraphs", _FakeGraphs)

    async def run_case(prepare_workers: int, concurrency: int | None) -> None:
        monkeypatch.setattr(recipe_runtime, "host_workers", lambda: HostWorkers(2, 2, prepare_workers))
        model = recipe_policy(8, ModelConfig(16, 2, "A | B"), device="cpu")
        monkeypatch.setattr(model, "_device_override", None, raising=False)
        monkeypatch.setattr(type(model), "device", property(lambda _self: torch.device("cuda")), raising=False)
        # Bypass CUDA DeviceExecutor creation by replacing DeviceExecutor with CPU executor.
        real_de = recipe_runtime.DeviceExecutor
        monkeypatch.setattr(
            recipe_runtime,
            "DeviceExecutor",
            lambda name, _dev, priority=0: real_de(name, torch.device("cpu"), priority=priority),
        )
        async with RecipeActor(model, width=4, wait_seconds=0, work_limit=128, concurrency=concurrency) as actor:
            assert actor._scheduler_thread is None
            assert (actor.graphs is not None) == (concurrency is not None)

    asyncio.run(run_case(1, 16))
    asyncio.run(run_case(4, 16))
    asyncio.run(run_case(4, None))
    assert recorded_slots == [4, 6]

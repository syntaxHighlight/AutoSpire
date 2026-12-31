"""Exercise RecipeActor native rollout driving, static graph replay, and error handling."""

from __future__ import annotations

import asyncio
import threading
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig
from autospire.recipes import DecisionRecipes, RecipeAction
from autospire.torch_model.recipe_policy import draw_key
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy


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


@pytest.mark.parametrize("read_logps", [False, True])
def test_native_eager_host_timing_includes_packing_and_final_pull(
    monkeypatch: pytest.MonkeyPatch, read_logps: bool,
) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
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
            for legacy_key in (
                "peak_ready_requests", "mean_queue_wait_ms", "root_prepare_service_ms",
                "settled_prepare_service_ms", "settled_prepare_overlap_ms",
                "settled_prepare_await_ms", "device_service_ms",
            ):
                assert legacy_key not in metrics
            assert metrics["graph_buckets"] == {} and metrics["resident_eager_batches"] == 0
            actor.reset_metrics()
            assert actor.metrics() == empty

    asyncio.run(exercise())


def test_native_replays_count_only_launched_rows_and_time_fallbacks_and_drains(monkeypatch: pytest.MonkeyPatch) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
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

    def prepare(batch, *, greedy, run_styles=None):
        del run_styles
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

    def launch(plan, count, *, capture_rows=0, read_logps=True):
        del count, capture_rows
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
        return batch.slots, [-0.5] * len(batch.slots), None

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


def test_actor_graphs_small_buckets_and_dense_promotion(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.actor_graph import _BUCKET_OVERFLOW, ActorGraphs
    from autospire.torch_model.static_buckets import ACTOR_GRAPH_BUCKETS, default_actor_bucket

    assert tuple(b.batch for b in ACTOR_GRAPH_BUCKETS[:4]) == (4, 8, 16, 24)
    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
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

    # The last row fits, including summaries. One extra row promotes the entire batch.
    assert graphs.prepare(fake_root_n(size=500, span=128, row_count=128, count=3)) is sentinel
    assert graphs.prepare(fake_root_n(size=500, span=129, row_count=129, count=3)) is sentinel
    # Dense 5-slot batch exceeding bucket 8 terms (8*1536=12288) promotes to bucket 16.
    assert graphs.prepare(fake_root_n(size=13_000, span=100, row_count=64, count=5)) is sentinel
    # Folded entities exceeding bucket 4 rows (4*144=576) with tiny span promote to bucket 8.
    assert graphs.prepare(fake_root_n(size=500, span=16, row_count=600, count=4)) is sentinel
    # Late-game 64-slot batch with dense raw rows (8500) and compact span (2600) hits 64@3072, not 128.
    assert graphs.prepare(fake_root_n(size=75_000, span=2600, row_count=8500, count=64)) is sentinel
    # Wide 96/128-slot batches route directly into compact 128@4096 / 128@6144 buckets instead of eager fallback.
    assert graphs.prepare(fake_root_n(size=100_000, span=3800, row_count=10_000, count=96)) is sentinel
    assert graphs.prepare(fake_root_n(size=150_000, span=5600, row_count=15_000, count=128)) is sentinel
    assert seen_buckets == ["4@128", "8@256", "16@512", "8@256", "64@3072", "128@4096", "128@6144"]
    # Large raw scenes can stay in the compact batch. A longer backbone promotes by actual span.
    seen_buckets.clear()
    for span in (1536, 1537, 2049, 3073, 4097, 6145):
        assert graphs.prepare(fake_root_n(size=40_000, span=span, row_count=5100, count=48)) is sentinel
    assert seen_buckets == ["48@1536", "64@2048", "64@3072", "64", "128@6144", "128"]
    seen_buckets.clear()
    # If a small bucket fails internal packing (e.g. >4*16 actions), prepare() promotes to the next bucket.
    tried: list[str] = []

    def fail_bucket_4(root, parts, bucket):
        tried.append(bucket.label)
        return _BUCKET_OVERFLOW if bucket.batch == 4 else sentinel

    monkeypatch.setattr(graphs, "_prepare_bucket", fail_bucket_4)
    assert graphs.prepare(fake_root_n(size=500, span=64, row_count=64, count=3)) is sentinel
    assert tried == ["4@128", "8@256"]

    # Dense batch exceeding bucket 64@3072 span (3184) tries 64 before falling back to 128@4096.
    tried.clear()

    def dense_columns(root, parts, bucket):
        tried.append(bucket.label)
        return _BUCKET_OVERFLOW if bucket.label == "64" else sentinel

    monkeypatch.setattr(graphs, "_prepare_bucket", dense_columns)
    dense = fake_root_n(size=40_000, span=3184, row_count=3851, count=56)
    assert graphs.prepare(dense) is sentinel
    assert tried == ["64", "128@4096"]

    # When graph_replay_only is sealed with only bucket 16 captured, small batch skips uncaptured 4 & 8 and hits 16.
    monkeypatch.setattr(graphs, "_prepare_bucket", lambda root, parts, bucket: (
        seen_buckets.append(bucket.label) or sentinel  # type: ignore[func-returns-value]
    ))
    model.scene._cuda_graphs.put(graphs._graph_key(default_actor_bucket(16)), object())
    model.scene.seal_cuda_graphs()
    assert graphs.prepare(fake_root_n(size=500, span=64, row_count=64, count=3)) is sentinel
    assert seen_buckets == ["16@512"]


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
            return recipe_policy(8, ModelConfig(16, 2, "A"))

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


def test_recipe_actor_requests_high_priority_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from autospire.torch_model import recipe_runtime

    owner = Mock(wraps=recipe_runtime.DeviceExecutor)
    monkeypatch.setattr(recipe_runtime, "DeviceExecutor", owner)
    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128):
            assert owner.call_args.kwargs["priority"] == -1

    asyncio.run(exercise())


def test_native_eager_uses_draw_key_directly_without_rederiving() -> None:
    from autospire.torch_model.sampling_policy import uniform_from_key

    final_key = draw_key(0)
    assert uniform_from_key(final_key) < 0.5 < uniform_from_key(draw_key(final_key))

    torch.manual_seed(0)
    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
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
            ordinals, logps, _ = await actor.run(
                lambda: actor._sample_native_eager(native_batch, depth, read_logps=True),
            )
            assert logps is not None
            prepared = model.prepare_decision(decision)
            with torch.inference_mode():
                decisions = model.decisions((prepared,))
                expected_ord, expected_lp = model.sample_roots_arrays(decisions, [final_key])
            assert ordinals[0] == int(expected_ord[0].item()) == 0
            assert logps[0] == pytest.approx(float(expected_lp[0].item()), abs=1e-6)

    asyncio.run(exercise())


def test_actor_context_starts_without_scheduler_thread_and_forwards_wait_ms() -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
    seen_waits: list[int] = []

    class _EmptyEngine:
        def take_batch(self, _max_w: int, _min_b: int, _work: int, wait_ms: int) -> tuple[None, list[object], bool]:
            seen_waits.append(wait_ms)
            return None, [], True

    async def exercise() -> None:
        async with RecipeActor(model, width=64, concurrency=128, wait_seconds=0.004, work_limit=65536) as actor:
            assert not hasattr(actor, "_scheduler_thread")
            assert not hasattr(actor, "_ready")
            assert not hasattr(actor, "set_producers")
            assert all(t.name != "autospire-scheduler" for t in threading.enumerate())
            actor.drive_native_rollout(_EmptyEngine(), on_ended=lambda _: None)
            assert seen_waits == [4]

    asyncio.run(exercise())


@pytest.mark.parametrize("failure_mode", ["launch_error", "take_interrupt", "submit_error", "eager_fallback_error"])
def test_drive_native_rollout_drains_inflight_and_releases_static_slabs_on_failure(
    monkeypatch: pytest.MonkeyPatch, failure_mode: str,
) -> None:
    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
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

    def prepare(batch: SimpleNamespace, *, greedy: bool, run_styles: object = None) -> SimpleNamespace:
        del greedy, run_styles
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

    def launch(
        plan: SimpleNamespace, _count: int, *, capture_rows: int = 0, read_logps: bool = True,
    ) -> object:
        del capture_rows, read_logps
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

    def eager(batch: SimpleNamespace, _depth: int, _read_logps: bool) -> tuple[list[int], list[float], None]:
        if failure_mode == "eager_fallback_error":
            raise RuntimeError("eager fallback boom")
        return batch.slots, [-0.5], None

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
        model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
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
            assert (actor.graphs is not None) == (concurrency is not None)

    asyncio.run(run_case(1, 16))
    asyncio.run(run_case(4, 16))
    asyncio.run(run_case(4, None))
    assert recorded_slots == [4, 6]

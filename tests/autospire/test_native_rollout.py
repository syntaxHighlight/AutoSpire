"""Exercise the round scheduler and its borrowed data with the real simulator."""

from pathlib import Path

import pytest

from autospire.engine.native_rollout import NativeRollout
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets, bind_choice_prefixes

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"


@pytest.fixture(scope="module")
def vocabulary() -> InstalledVocabulary:
    library = FORK / "target" / "campaign" / "release" / _library_filename()
    if not library.is_file():
        pytest.skip("compiled libspire_native not present")
    return InstalledVocabulary.load(_load_rust_library(str(library)), ROOT, FORK)


def test_atomic_feedback_retry_refill_and_lifetime(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("CHARACTER.IRONCLAD", f"rollout{i}", 0) for i in range(3)],
        workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000,
    )
    a, b = run.take(3, 5000)
    assert {a.slot, b.slot} == {0, 1}
    assert not run.take(1) and not run.done
    assert run.stats()["submissions"] == 1 and run.stats()["peak_jobs"] == 2
    assert a.critic() is None
    frame = a.decision().native_frame
    assert frame is not None
    retained = frame.column(1)[:]
    del frame
    saved = retained.tolist()
    with pytest.raises(EngineError, match="Duplicate"):
        run.submit([a, a], ["retry", "retry"])
    with pytest.raises(EngineError, match="probability"):
        run.submit([a, b], ["retry", (0, None, float("nan"))])
    run.submit([a], ["policy_failure"])
    (retry,) = run.take(1, 5000)
    assert (retry.slot, retry.attempt, retry.position, retry.retry_reason) == (a.slot, 1, 0, "policy_failure")
    retry_frame = retry.decision().native_frame
    assert retry_frame is not None and retry_frame.column(1).tolist() == saved
    del retry_frame
    with pytest.raises(EngineError, match="Stale"):
        run.submit([a], ["stale"])
    run.submit([retry], ["exhausted"])
    (failure,) = run.take(1)
    assert failure.failure == "exhausted"
    (refill,) = run.take(1, 5000)
    assert refill.slot == 2 and refill.position == 0
    run.submit([b, refill], ["retry", "retry"])
    run.close()
    run.close()
    with pytest.raises(EngineError, match="closed"):
        run.take(1)
    del a, b, retry, failure, refill, run
    assert saved and retained.tolist() == saved and not retained.flags.writeable


def test_budget_does_not_publish_terminal(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("SILENT", "test2", 0)], workers=1, capacity=1, privileged=True,
        max_steps=1, timeout_ms=5000, retries=1,
    )
    for attempt in range(2):
        (root,) = run.take(1)
        assert root.attempt == attempt and not root.position
        run.submit([root], [(0, None, -0.3)])
    (failed,) = run.take(1)
    assert failed.failure == failed.retry_reason == "budget"
    assert not failed.view.outcome and run.done
    with pytest.raises(EngineError, match="Incomplete"):
        failed.trajectory([])
    run.close()


def test_buffered_picks_forced_steps_terminal_and_trajectory(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("SILENT", "test2", 0)], workers=1, capacity=1, privileged=True,
        max_steps=500, timeout_ms=5000, retries=0,
    )
    steps = []
    probabilities = []
    (root,) = run.take(1)
    assert root.critic() is not None
    total = root.view.native_steps
    while not run.done:
        decision = root.decision()
        assert decision.routes is not None
        domains = []
        picks = None
        if decision.routes.choice is not None:
            prefix = root.prefix(())
            domains.append(prefix.legal)
            while "submit" not in prefix.legal and "cancel" not in prefix.legal:
                token = prefix.legal[0]
                assert isinstance(token, int)
                old = prefix.selection
                prefix = root.prefix(old, token)
                with pytest.raises(EngineError, match="Stale"):
                    root.prefix(old)
                domains.append(prefix.legal)
            if "submit" in prefix.legal:
                picks = prefix.selection
        probabilities.append(-0.01 * len(steps))
        run.submit([root], [(0, picks, probabilities[-1])])
        (root,) = run.take(1)
        assert not root.failure
        receipt = root.successor()
        assert receipt._direct is not None
        _, after, continuity = receipt._direct
        assert continuity is not None and after is root.decision()
        assert after.native_observed is not None and after.native_observed[0] == decision.revision
        total += receipt.native_steps
        steps.append(RecipeStep(
            decision, 0, picks, RecipeTargets((), after.entities, ()), after=after,
            choice_prefixes=bind_choice_prefixes(picks, domains) if domains else (),
            selection_override=receipt.selection_override,
        ))
    run.close()
    assert root.view.outcome in (1, 2) and root.critic() is None
    assert root.position == len(steps)
    assert root.trajectory(steps).logps(steps) == tuple(probabilities)
    stats = run.stats()
    assert stats["steps"] == total
    assert stats["forced"] > 0 and stats["prefixes"] > 0
    assert stats["boundaries"] == len(steps) + 1


def test_failed_native_open_retries_only_its_slot(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("NONEXISTENT", "bad", 0), ("SILENT", "good", 0)],
        workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000,
    )
    failed, live = sorted(run.take(2, 5000), key=lambda root: root.slot)
    assert failed.attempt == 1 and failed.failure == failed.retry_reason
    assert failed.failure and "Unknown character" in failed.failure
    assert not failed.view.owner and not live.attempt and live.view.owner
    assert not run.done
    run.close()


def test_online_round_isolates_failed_slot_and_releases_arena(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import gc
    from threading import get_ident
    from weakref import ref

    from autospire.config import ModelConfig
    from autospire.engine.native_rollout import Root
    from autospire.engine.session import EngineOptions
    from autospire.recipes import RecipeError, RecipeVocabulary
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    async def exercise() -> None:
        loop_thread = get_ident()
        original = Root.successor
        visits = []
        owners = []

        def observe(root: Root):
            assert get_ident() != loop_thread
            visits.append((root.slot, root.attempt, root.position))
            owners.append(ref(root._run))
            if (root.slot, root.attempt, root.position) == (0, 0, 0):
                raise RecipeError("bad opening")
            return original(root)

        monkeypatch.setattr(Root, "successor", observe)
        options = EngineOptions(repository=ROOT, fork=FORK)
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
        async with (
            RecipeCollector(options, 2) as collector,
            RecipeActor(model, width=2, wait_seconds=.002, work_limit=65536) as actor,
        ):
            plan = await collector.prepare_grpo("native-retry", 2, policy_id="test")
            group, = await collector.collect_recipe_round(
                [(tmp_path / "sample", plan)], vocabulary=vocab, decision_budget=2,
                policy_id="test", choose=actor, finish=actor.finish,
            )
            assert (0, 1, 0) in visits and (1, 0, 1) in visits
            assert [report.stop for report in group.reports] == ["budget", "budget"]
            assert not actor._histories
            await asyncio.sleep(0)
            gc.collect()
            assert owners and all(owner() is None for owner in owners)

    asyncio.run(exercise())


def test_online_actor_can_receive_all_slots_before_any_feedback(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from threading import Lock, get_ident

    from autospire.config import ModelConfig
    from autospire.engine.session import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    async def exercise() -> None:
        options = EngineOptions(repository=ROOT, fork=FORK)
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
        loop_thread = get_ident()
        lock = Lock()
        pending = []
        waiting = set()
        async with (
            asyncio.timeout(10),
            RecipeCollector(options, 4) as collector,
            RecipeActor(model, width=2, wait_seconds=.01, work_limit=65536) as actor,
        ):
            prepare = actor.prepare_root
            submit = actor.submit_roots

            def prepare_off_loop(*args):
                assert get_ident() != loop_thread
                return prepare(*args)

            def hold_feedback(items, prepared, **callbacks):
                assert get_ident() != loop_thread
                assert len(prepared) == len(items)
                with lock:
                    waiting.update(item[0] for item in items)
                    pending.append((items, prepared, callbacks))
                    if len(waiting) < 4:
                        return
                    batches = pending.copy()
                    pending.clear()
                for batch, roots, handlers in batches:
                    submit(batch, roots, **handlers)

            monkeypatch.setattr(actor, "prepare_root", prepare_off_loop)
            monkeypatch.setattr(actor, "submit_roots", hold_feedback)
            plan = await collector.prepare_grpo("native-pipeline", 4, policy_id="test")
            group, = await collector.collect_recipe_round(
                [(tmp_path / "pipeline", plan)], vocabulary=vocab, decision_budget=1,
                policy_id="test", choose=actor, finish=actor.finish,
            )
            assert len(waiting) == len(group.reports) == 4
            assert actor._producers == 0

    asyncio.run(exercise())


def test_replenishment_reuses_slot_before_terminal_settlement(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from threading import Event

    from autospire.config import ModelConfig
    from autospire.engine.session import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.native_round import _Lane
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.actor_graph import ActorGraphs
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    monkeypatch.setenv("AUTOSPIRE_SETTLE_WORKERS", "2")
    refill = Event()
    finish = _Lane.finish

    def delay_first(lane, root, critic):
        if root.slot == 0:
            assert refill.wait(5)
        return finish(lane, root, critic)

    monkeypatch.setattr(_Lane, "finish", delay_first)

    async def exercise() -> None:
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
        options = EngineOptions(repository=ROOT, fork=FORK)
        async with (
            RecipeCollector(options, 1) as collector,
            RecipeActor(model, width=1, concurrency=1, wait_seconds=0, work_limit=65536) as actor,
        ):
            # Drive the resident eager fallback on CPU with a single History slot.
            actor.graphs = ActorGraphs(model, 1)
            plan = await collector.prepare_grpo("refill", 2, policy_id="test")
            submit = actor.submit_roots

            def observe(items, *args, **kwargs):
                if items[0][0] == plan.slots[1].run_id:
                    try:
                        assert actor._free == [0]
                    finally:
                        refill.set()
                return submit(items, *args, **kwargs)

            monkeypatch.setattr(actor, "submit_roots", observe)
            group, = await collector.collect_recipe_round(
                [(tmp_path / "refill", plan)], vocabulary=vocab, decision_budget=1,
                policy_id="test", choose=actor, finish=actor.finish, rollout_concurrency=1,
            )
            assert len(group.reports) == 2 and refill.is_set()
            assert actor._free == [0] and not actor._slots

    asyncio.run(exercise())


def test_append_can_fill_capacity_while_root_is_leased_and_after_idle(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("SILENT", "first", 0)], workers=2, capacity=2, privileged=False,
        max_steps=2, timeout_ms=5000, retries=0,
    )
    try:
        first, = run.take(2)
        original = first.decision().native_frame
        assert original is not None
        saved = original.column(1).tolist()
        run.extend([("IRONCLAD", "second", 0)])
        second, = run.take(2, wait_for_first=True)
        assert (first.slot, second.slot) == (0, 1)
        run.submit([second, first], ["second", "first"])
        assert {r.failure for r in run.take(2)} == {"first", "second"}
        assert run.done
        run.extend([("SILENT", "third", 0)])
        assert not run.done
        third, = run.take(2)
        assert third.slot == 2 and original.column(1).tolist() == saved
        run.submit([third], ["third"])
        assert run.take(1)[0].failure == "third" and run.done
    finally:
        run.close()


def test_stream_delivers_terminal_group_before_idle_refill_and_drains(vocabulary: InstalledVocabulary) -> None:
    import asyncio

    from autospire.config import ModelConfig
    from autospire.engine.session import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.qualification import GrpoGroupPlan
    from autospire.rollouts.recipe_collection import RecipeCollector, RecipeGroupResult
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    async def exercise() -> None:
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
        options = EngineOptions(repository=ROOT, fork=FORK)
        plans: asyncio.Queue[GrpoGroupPlan | None] = asyncio.Queue()
        delivered: list[RecipeGroupResult] = []
        slots = []

        async with (
            asyncio.timeout(30),
            RecipeCollector(options, 2) as collector,
            RecipeActor(model, width=2, concurrency=2, wait_seconds=.001, work_limit=65536) as actor,
        ):
            first, second = await collector.prepare_grpo_round(
                [("stream-A", None), ("stream-B", None)], 2, policy_id="frozen",
            )

            def completed(plan: GrpoGroupPlan, result: RecipeGroupResult) -> None:
                delivered.append(result)
                assert len(slots) == len(delivered) * 2
                assert tuple(r.slot for r in result.reports) == plan.slots
                assert all(r.stop == "terminal" for r in result.reports)
                assert all(e and e.policy_id == "frozen" and len(e.behavior_logps) == len(e.steps) for e in result.episodes)
                if plan == first:
                    plans.put_nowait(second)
                    plans.put_nowait(None)

            plans.put_nowait(first)
            stats = await collector.stream(
                plans, vocabulary=vocab, decision_budget=500, policy_id="frozen", choose=actor, rollout_concurrency=2,
                on_group_ready=completed, on_slot_finished=lambda: slots.append(True),
            )
            assert len(delivered) == 2 and not actor._histories
            assert stats["boundaries"] == sum(len(e.steps) + 1 for g in delivered for e in g.episodes if e)

    asyncio.run(exercise())


@pytest.mark.parametrize("lag", [1, 2])
def test_stream_pool_refills_during_fence_and_commits_every_opening_once(
    vocabulary: InstalledVocabulary, lag: int,
) -> None:
    import asyncio
    import json
    from unittest.mock import Mock

    import torch

    from autospire.config import TrainingConfig
    from autospire.engine.session import EffectiveStart
    from autospire.recipes import RecipeVocabulary
    from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
    from autospire.rollouts.qualification import GrpoGroupPlan
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.torch_model.visible_round import VisibleRound
    from autospire.training.online import _PolicyVersion
    from autospire.training.streaming import GroupPool

    class ControlledCollector:
        def __init__(self):
            self.admitted = asyncio.Queue()
            self.live = {}
            self.stream_calls = 0

        async def prepare_grpo_round(self, openings, group_size, *, policy_id, policy_seed):
            return [GrpoGroupPlan.create(EffectiveStart(
                seed, "IRONCLAD", 0, "standard_unlocked", rng_mode=EXACT_RNG_MODE, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
            ), group_size=group_size, policy_id=policy_id, policy_seed=policy_seed) for seed, _ in openings]

        async def stream(self, queue, *, on_group_ready, on_slot_finished, policy_id=None, **kwargs):
            assert policy_id is None
            self.stream_calls += 1
            while (plan := await queue.get()) is not None:
                self.live[plan.start.seed] = plan, on_group_ready, on_slot_finished
                self.admitted.put_nowait(plan.start.seed)
            return {}

        def finish(self, name):
            plan, done, free = self.live.pop(name)
            for _ in plan.slots:
                free()
            done(plan, RecipeGroupResult({}, (), (), (1., 2.)))

    run_calls = 0

    async def run(work):
        nonlocal run_calls
        run_calls += 1
        return work()

    async def exercise():
        # Over-provisioned concurrency (6 slots = 3 groups > groupsPerRound=2) with soft-lag backpressure,
        # aging-priority microbatch selection, and sliding-window VisibleRound (ring=4, window=min(lag+1, 3)).
        config = TrainingConfig.from_json({
            **json.loads((ROOT / "tests/autospire/fixtures/rloo.json").read_text()),
            "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 6, "maxPolicyLag": lag,
            "rolloutSchedule": "streaming", "ppoClipEpsilon": 0.2,
        })
        collector = ControlledCollector()
        pool = GroupPool(collector, RecipeVocabulary(vocabulary, vocabulary.plan.table_size), config, False, 2, 2, 6, 10, 0)
        shared_actor = Mock(run=run, visible_round=None)
        ring = [VisibleRound(torch.device("cpu"), 16, 1, 8, dtype=torch.bfloat16) for _ in range(4)]
        starts = [f"GRP-A-{r}-{i}" for r in range(1, 5) for i in (1, 2)]
        opened = []
        committed = []

        async def admit():
            name = await collector.admitted.get()
            opened.append(name)
            return name

        async def start(v):
            await pool.start(_PolicyVersion(v, v, str(v)), shared_actor, ring, lambda: None, 4)

        async def commit(groups):
            batch = await pool.snapshot(groups)
            if batch is not None:
                batch.release()
            committed.extend(g.plan.start.seed for g in groups)
            pool.release_groups(groups)
            await pool.advance(run)

        try:
            async with asyncio.timeout(5):
                await start(0)
                assert shared_actor.visible_round is ring[0]
                oldest = await admit()
                g2 = await admit()
                g3 = await admit()
                # Round 0: finish g2, g3 (leaving oldest straggler in flight), consume via microbatch=1 + 1.
                collector.finish(g2)
                mb1 = await pool.take_microbatch(1)
                assert [g.plan.start.seed for g in mb1] == [g2]
                await commit(mb1)
                collector.finish(g3)
                mb2 = await pool.take_microbatch(1)
                assert [g.plan.start.seed for g in mb2] == [g3]
                await commit(mb2)

                # Advance to version 1: sliding window keeps {0, 1}.
                await start(1)
                assert shared_actor.visible_round is ring[1]
                assert sorted(pool._visible_by_version) == [0, 1]
                g4 = await admit()
                if lag == 1:
                    # Soft-lag backpressure: oldest_lag == 1 == max_policy_lag, so pending is held at size=2.
                    await asyncio.sleep(0)
                    assert collector.admitted.empty()
                    collector.finish(oldest)
                    collector.finish(g4)
                    r1 = await pool.take(1)
                    assert [g.plan.start.seed for g in r1] == [oldest, g4]
                    await commit(r1)
                    await start(2)
                    assert shared_actor.visible_round is ring[0]
                    assert sorted(pool._visible_by_version) == [2]
                    g5, g6, g7 = await admit(), await admit(), await admit()
                    collector.finish(g5)
                    collector.finish(g6)
                    await commit(await pool.take(2))
                    await start(3)
                    g8 = await admit()
                    collector.finish(g7)
                    collector.finish(g8)
                    await commit(await pool.take(3))
                else:
                    # lag == 2: oldest_lag == 1 < 2, so full over-provisioning admits g5 as well!
                    g5 = await admit()
                    collector.finish(g4)
                    collector.finish(g5)
                    # Straggler `oldest` does NOT stall ready groups!
                    r1 = await pool.take(1)
                    assert [g.plan.start.seed for g in r1] == [g4, g5]
                    await commit(r1)

                    # Advance to version 2: window=3 keeps {0, 1, 2} (ring[2]) so lag-2 straggler stays cached.
                    await start(2)
                    assert shared_actor.visible_round is ring[2]
                    assert sorted(pool._visible_by_version) == [0, 1, 2]
                    g6 = await admit()
                    # Finish both g6 and the long straggler `oldest`: aging-priority picks `oldest` FIRST!
                    collector.finish(g6)
                    collector.finish(oldest)
                    r2 = await pool.take(2)
                    assert [g.plan.start.seed for g in r2] == [oldest, g6]
                    before_snapshot_calls = run_calls
                    batch_r2 = await pool.snapshot(r2)
                    # Snapshot all 3 active versions in one atomic actor.run call.
                    assert run_calls - before_snapshot_calls == 1
                    assert batch_r2 is not None and len(batch_r2._snapshots) == 3
                    batch_r2.release()
                    committed.extend(g.plan.start.seed for g in r2)
                    pool.release_groups(r2)
                    await pool.advance(run)

                    # All pending groups drained on r2, so pool.advance cleared the window; start(3) starts fresh.
                    await start(3)
                    assert shared_actor.visible_round is ring[0]
                    assert sorted(pool._visible_by_version) == [3]
                    g7 = await admit()
                    g8 = await admit()
                    collector.finish(g7)
                    collector.finish(g8)
                    r3 = await pool.take(3)
                    assert [g.plan.start.seed for g in r3] == [g7, g8]
                    await commit(r3)
                assert opened == starts and sorted(committed) == starts
                assert collector.stream_calls == 1
                assert not collector.live and not pool.pending and not pool._visible_by_version
                assert shared_actor.visible_round is None
        finally:
            await pool.close()

    asyncio.run(exercise())


def test_stream_pool_visible_window_evicts_after_three_and_uses_spare_buffer_when_reader_busy(
    vocabulary: InstalledVocabulary,
) -> None:
    import asyncio
    import json
    from unittest.mock import Mock

    import torch

    from autospire.config import TrainingConfig
    from autospire.recipes import RecipeVocabulary
    from autospire.torch_model.visible_round import VisibleRound
    from autospire.training.online import _PolicyVersion
    from autospire.training.streaming import GroupPool

    async def run(work):
        return work()

    async def exercise():
        config = TrainingConfig.from_json({
            **json.loads((ROOT / "tests/autospire/fixtures/rloo.json").read_text()),
            "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 6, "maxPolicyLag": 4,
            "rolloutSchedule": "streaming", "ppoClipEpsilon": 0.2,
        })
        # Use opened == limit so start() exercises VisibleRound rotation without launching stream workers.
        pool = GroupPool(Mock(), RecipeVocabulary(vocabulary, vocabulary.plan.table_size), config, False, 2, 2, 6, 10, 0)
        actor = Mock(run=run, visible_round=None)
        ring = [VisibleRound(torch.device("cpu"), 16, 1, 8, dtype=torch.bfloat16) for _ in range(4)]

        await pool.start(_PolicyVersion(0, 0, "0"), actor, ring, lambda: None, 0)
        await pool.start(_PolicyVersion(1, 1, "1"), actor, ring, lambda: None, 0)
        await pool.start(_PolicyVersion(2, 2, "2"), actor, ring, lambda: None, 0)
        assert sorted(pool._visible_by_version) == [0, 1, 2]
        assert actor.visible_round is ring[2]

        # Hold an active reader on ring[0] (the soon-to-be-evicted version 0):
        # version 3 evicts version 0 and seamlessly selects spare ring[3] instead of stalling.
        pinned = VisibleRound.batch((ring[0].snapshot(),))
        try:
            await pool.start(_PolicyVersion(3, 3, "3"), actor, ring, lambda: None, 0)
            assert sorted(pool._visible_by_version) == [1, 2, 3]
            assert actor.visible_round is ring[3]
        finally:
            pinned.release()

        # Once ring[0] has no readers, version 4 evicts version 1 and recycles ring[0].
        await pool.start(_PolicyVersion(4, 4, "4"), actor, ring, lambda: None, 0)
        assert sorted(pool._visible_by_version) == [2, 3, 4]
        assert actor.visible_round is ring[0]

    asyncio.run(exercise())


def test_stream_pool_caps_unconsumed_ready_groups_to_concurrency_window(
    vocabulary: InstalledVocabulary,
) -> None:
    import asyncio
    import json
    from unittest.mock import Mock

    from autospire.config import TrainingConfig
    from autospire.engine.session import EffectiveStart
    from autospire.recipes import RecipeVocabulary
    from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
    from autospire.rollouts.qualification import GrpoGroupPlan
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.training.online import _PolicyVersion
    from autospire.training.streaming import GroupPool

    class FastCollector:
        def __init__(self) -> None:
            self.admitted: asyncio.Queue[str] = asyncio.Queue()
            self.live: dict[str, tuple[GrpoGroupPlan, object, object]] = {}

        async def prepare_grpo_round(self, openings, group_size, *, policy_id, policy_seed):
            return [
                GrpoGroupPlan.create(
                    EffectiveStart(
                        seed, "IRONCLAD", 0, "standard_unlocked",
                        rng_mode=EXACT_RNG_MODE, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
                    ),
                    group_size=group_size, policy_id=policy_id, policy_seed=policy_seed,
                )
                for seed, _ in openings
            ]

        async def stream(self, queue, *, on_group_ready, on_slot_finished, policy_id=None, **kwargs):
            while (plan := await queue.get()) is not None:
                self.live[plan.start.seed] = plan, on_group_ready, on_slot_finished
                self.admitted.put_nowait(plan.start.seed)
            return {}

        def finish(self, name: str) -> None:
            plan, done, free = self.live.pop(name)
            for _ in plan.slots:
                free()
            done(plan, RecipeGroupResult({}, (), (), (1., 2.)))

    async def exercise() -> None:
        config = TrainingConfig.from_json({
            **json.loads((ROOT / "tests/autospire/fixtures/rloo.json").read_text()),
            "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 6, "maxPolicyLag": 4,
            "rolloutSchedule": "streaming", "ppoClipEpsilon": 0.2,
        })
        collector = FastCollector()
        pool = GroupPool(
            collector, RecipeVocabulary(vocabulary, vocabulary.plan.table_size), config, False,
            2, 2, 6, 10, 0, microbatch_groups=1,
        )
        assert (pool.low_water, pool.high_water) == (1, 2)
        paused_events: list[bool] = []
        actor = Mock(visible_round=None)
        actor.set_paused.side_effect = paused_events.append
        try:
            async with asyncio.timeout(5):
                # WIP concurrency = 6//2 = 3 groups; high_water = 2 pauses Actor & feeder cleanly.
                await pool.start(_PolicyVersion(0, 0, "policy:0"), actor, None, lambda: None, 10)
                first_three = [await collector.admitted.get() for _ in range(3)]
                # Completing 1 group keeps WIP full (admits #4), completing 2 reaches high_water=2 and pauses.
                collector.finish(first_three[0])
                fourth = await collector.admitted.get()
                assert paused_events == []
                collector.finish(first_three[1])
                assert paused_events == [True]
                # Even if an in-flight group finishes while paused, feeder stays paused and opens no new groups.
                collector.finish(first_three[2])
                await asyncio.sleep(0.05)
                assert pool.opened == 4
                assert len(pool.ready) == 3
                assert collector.admitted.empty()

                # Advance to policy:1 and consume down to low_water=1: Actor unpauses and feeder admits on policy:1.
                await pool.start(_PolicyVersion(1, 1, "policy:1"), actor, None, lambda: None, 10)
                first_batch = await pool.take_microbatch(1)
                assert first_batch[0].version.optimizer_updates == 0
                assert paused_events == [True]  # ready=2 > low_water=1, stays paused
                second_batch = await pool.take_microbatch(1)
                assert second_batch[0].version.optimizer_updates == 0
                assert paused_events == [True, False]  # ready=1 <= low_water=1, resumes cleanly
                fifth = await collector.admitted.get()
                fifth_plan, _, _ = collector.live[fifth]
                assert pool.pending[fifth_plan.slots[0].run_id].optimizer_updates == 1
                assert fourth in collector.live

                # Requesting more than currently ready must always unpause (deadlock prevention).
                collector.finish(fourth)
                assert paused_events == [True, False, True]  # ready=2 >= high_water=2
                take_task = asyncio.create_task(pool.take_microbatch(3))
                await asyncio.sleep(0.02)
                assert paused_events[-1] is False
                collector.finish(fifth)
                drained = await take_task
                assert len(drained) == 3
        finally:
            await pool.close()
        assert paused_events[-1] is False

    asyncio.run(exercise())


def test_stream_pool_accepts_partial_and_ineligible_groups_without_failing(
    vocabulary: InstalledVocabulary,
) -> None:
    import asyncio
    import json
    from unittest.mock import Mock

    from autospire.config import TrainingConfig
    from autospire.engine.session import EffectiveStart
    from autospire.recipes import RecipeVocabulary
    from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
    from autospire.rollouts.qualification import GrpoGroupPlan
    from autospire.rollouts.recipe_collection import RecipeGroupResult
    from autospire.training.online import _PolicyVersion
    from autospire.training.streaming import GroupPool

    config = TrainingConfig.from_json({
        **json.loads((ROOT / "tests/autospire/fixtures/rloo.json").read_text()),
        "groupsPerRound": 2, "groupSize": 4, "rolloutConcurrency": 8, "maxPolicyLag": 4,
        "rolloutSchedule": "streaming", "ppoClipEpsilon": 0.2,
    })
    pool = GroupPool(Mock(), RecipeVocabulary(vocabulary, vocabulary.plan.table_size), config, False, 2, 4, 8, 10, 0)
    version = _PolicyVersion(0, 0, "policy:0")

    def make_plan(seed: str) -> GrpoGroupPlan:
        return GrpoGroupPlan.create(
            EffectiveStart(
                seed, "IRONCLAD", 0, "standard_unlocked",
                rng_mode=EXACT_RNG_MODE, rng_implementation=NATIVE_RNG_IMPLEMENTATION,
            ),
            group_size=4, policy_id="policy:0", policy_seed=10,
        )

    partial_plan = make_plan("PARTIAL-1")
    ineligible_plan = make_plan("INELIGIBLE-1")
    pool.pending[partial_plan.slots[0].run_id] = version
    pool.pending[ineligible_plan.slots[0].run_id] = version

    # 3/4 valid slots (e.g. 1 slot hit decisionBudget) and 0-1/4 ineligible group both enqueue cleanly.
    pool._complete(partial_plan, RecipeGroupResult({"grpo": {"valid_slots": 3}}, (), (), (0.1, 0.2, 0.3)))
    pool._complete(ineligible_plan, RecipeGroupResult({"grpo": {"valid_slots": 1}}, (), (), None))

    taken = asyncio.run(pool.take_microbatch(2))
    assert [group.result.scores for group in taken] == [(0.1, 0.2, 0.3), None]


def test_capture_propagates_actor_failure(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from autospire.config import ModelConfig
    from autospire.engine.session import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    def fail_sampling(*args, **kwargs):
        raise RuntimeError("device failure")

    async def exercise() -> None:
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
        monkeypatch.setattr(model, "sample_roots_arrays", fail_sampling)
        options = EngineOptions(repository=ROOT, fork=FORK)
        async with (
            asyncio.timeout(10),
            RecipeCollector(options, 2) as collector,
            RecipeActor(model, width=2, wait_seconds=.001, work_limit=65536) as actor,
        ):
            plan = await collector.prepare_grpo("actor-failure", 2, policy_id="test")
            with pytest.raises(RuntimeError, match="device failure"):
                await collector.collect_recipe_round(
                    [(tmp_path / "failed", plan)], vocabulary=vocab, decision_budget=2,
                    policy_id="test", choose=actor, finish=actor.finish,
                )

    asyncio.run(exercise())

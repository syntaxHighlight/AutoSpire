"""Exercise the round scheduler and its borrowed data."""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine import EngineError
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.representation.scene_layout import unpack_native_eager_batch

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"


@pytest.fixture(scope="module")
def vocabulary() -> InstalledVocabulary:
    if not default_extension_path(FORK).is_file():
        pytest.skip("compiled _spire_native extension not present")
    return InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)


@pytest.mark.parametrize("failed", [False, True])
def test_close_wakes_take_before_draining_borrows(failed: bool) -> None:
    entered, stopped, awakened, resume = Event(), Event(), Event(), Event()

    def take_batch(*args: object) -> tuple[object, list[object], bool]:
        entered.set()
        assert stopped.wait(5)
        awakened.set()
        assert resume.wait(5)
        if failed:
            raise RuntimeError("take failed")
        return (None, [], True)

    raw_rollout = Mock()
    raw_rollout.take_batch.side_effect = take_batch
    raw_rollout.stop.side_effect = lambda: stopped.set()
    ext = Mock()
    ext.PyRollout.new_batched.return_value = raw_rollout
    run = NativeRollout.new_batched(
        Mock(_ext=ext, _raw=Mock()),
        [("SILENT", "blocked", 0, "r0", 0, 101, True, False)],
        workers=1, capacity=1, privileged=False, max_steps=1, timeout_ms=5000,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(run.take_batch, 1, 1, 65536, 5000)
        try:
            assert entered.wait(2)
            close = executor.submit(run.close)
            assert awakened.wait(2), "close must signal stop before waiting for take_batch"
            assert not close.done()
            raw_rollout.close.assert_not_called()
            with pytest.raises(EngineError, match="closed"):
                run.take_batch(1, 1, 65536, 0)
        finally:
            stopped.set()
            resume.set()
        if failed:
            with pytest.raises(EngineError, match="take failed"):
                pending.result(timeout=2)
        else:
            assert pending.result(timeout=2) == (None, [], True)
        close.result(timeout=2)
    raw_rollout.stop.assert_called_once_with()
    raw_rollout.close.assert_called_once_with()


def test_atomic_feedback_retry_refill_and_lifetime(vocabulary: InstalledVocabulary) -> None:
    starts = [
        ("CHARACTER.IRONCLAD", f"rollout{i}", 0, f"r{i}", i, 100 + i, True, False)
        for i in range(3)
    ]
    run = NativeRollout.new_batched(
        vocabulary, starts, workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000,
    )
    batch, ended, done = run.take_batch(3, 2, 65536, 5000)
    assert batch is not None and not ended and not done
    assert set(batch.slots) == {0, 1}
    empty_batch, empty_ended, empty_done = run.take_batch(1, 1, 65536, 0)
    assert empty_batch is None and not empty_ended and not empty_done and not run.done
    assert run.stats()["submissions"] == 1 and run.stats()["peak_jobs"] == 2
    items = {it.slot: it for it in unpack_native_eager_batch(batch, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH)}
    a = items[0]
    assert not a.frame._raw.has_critic
    retained = a.frame.column(1)[:]
    saved = retained.tolist()
    with pytest.raises(RuntimeError, match="Duplicate"):
        run._raw.submit_batch(
            batch.rollout_id, [0, 0], [a.visible_key, a.visible_key], [0, 0], [-0.5, -0.5], ["retry", "retry"],
        )
    with pytest.raises(EngineError, match="probability"):
        run.submit_batch(
            batch, [0, 0],
            [0.0 if s == 0 else float("nan") for s in batch.slots],
            ["retry" if s == 0 else None for s in batch.slots],
        )
    # Fail slot 0 (which retries cleanly) while advancing slot 1.
    run.submit_batch(
        batch, [0, 0], [-0.5, -0.5],
        ["policy_failure" if s == 0 else None for s in batch.slots],
    )
    batch2, ended2, done2 = run.take_batch(2, 2, 65536, 5000)
    assert batch2 is not None and not ended2 and not done2
    items2 = {it.slot: it for it in unpack_native_eager_batch(batch2, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH)}
    retry = items2[0]
    assert retry.reset_flag is True
    assert retry.frame.column(1).tolist() == saved
    with pytest.raises(EngineError, match="Stale"):
        run.submit_batch(batch, [0, 0], [-0.5, -0.5], ["stale", "stale"])
    # Exhaust slot 0's retries; slot 2 should refill the freed capacity.
    run.submit_batch(
        batch2, [0, 0], [-0.5, -0.5],
        ["exhausted" if s == 0 else None for s in batch2.slots],
    )
    batch3, ended3, done3 = run.take_batch(2, 2, 65536, 5000)
    assert len(ended3) == 1
    failure = ended3[0]
    assert (failure.slot, failure.attempt, failure.failure, failure.retry_reason) == (
        0, 1, "exhausted", "policy_failure",
    )
    assert batch3 is not None and not done3 and set(batch3.slots) == {1, 2}
    run.submit_batch(batch3, [0, 0], [-0.5, -0.5], ["retry", "retry"])
    run.close()
    run.close()
    with pytest.raises(EngineError, match="closed"):
        run.take_batch(1, 1, 65536, 0)
    del batch, items, a, batch2, items2, retry, batch3, ended3, failure, run
    assert saved and retained.tolist() == saved and not retained.flags.writeable


def test_budget_does_not_publish_terminal(vocabulary: InstalledVocabulary) -> None:
    starts = [
        ("SILENT", "test2", 0, "r0", 0, 101, True, False),
        ("IRONCLAD", "test3", 0, "r1", 1, 202, True, False),
    ]
    run = NativeRollout.new_batched(
        vocabulary, starts, workers=1, capacity=1,
        privileged=True, max_steps=1, timeout_ms=5000, retries=1,
    )
    batch1, ended1, done1 = run.take_batch(1, 1, 65536, 5000)
    assert batch1 is not None and not ended1 and not done1
    assert list(batch1.slots) == [0]
    (first_item,) = unpack_native_eager_batch(batch1, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH)
    retained = first_item.frame.column(1)[:]
    saved = retained.tolist()
    run.submit_batch(batch1, [0], [-0.3], None)
    # Budget exhaustion is deterministic: settles immediately without retry, freeing slot capacity for slot 1.
    batch2, ended2, done2 = run.take_batch(1, 1, 65536, 5000)
    assert len(ended2) == 1
    failed = ended2[0]
    assert failed.slot == 0 and failed.attempt == 0
    assert failed.failure == "budget" and failed.retry_reason is None
    assert failed.victory is None and failed.trajectory is None and not run.done
    assert batch2 is not None and not done2 and list(batch2.slots) == [1]
    assert run.stats()["boundaries"] == 3
    run.submit_batch(batch2, [0], [-0.3], None)
    batch3, ended3, done3 = run.take_batch(1, 1, 65536, 5000)
    assert batch3 is None and done3 and len(ended3) == 1
    second_failed = ended3[0]
    assert second_failed.slot == 1 and second_failed.attempt == 0
    assert second_failed.failure == "budget" and second_failed.retry_reason is None
    assert run.done
    run.close()
    del batch1, first_item, batch2, ended2, failed, batch3, ended3, second_failed, run
    assert saved and retained.tolist() == saved and not retained.flags.writeable


def test_budget_exhausted_recorded_slot_releases_steps_before_refill(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout.new_batched(
        vocabulary, [("SILENT", "test2", 0, "r0", 0, 101, True, True)],
        workers=1, capacity=1, privileged=True, max_steps=3, timeout_ms=5000, retries=0,
    )
    ended_all = []
    try:
        while True:
            batch, ended, done = run.take_batch(1, 1, 65536, 5000)
            ended_all.extend(ended)
            if batch is None:
                if done:
                    break
                continue
            run.submit_batch(batch, [0], [-0.3], None)
        assert len(ended_all) == 1
        failed = ended_all[0]
        assert failed.failure == "budget" and failed.trajectory is None
        assert failed.step_count == 0
        # Even while CompletedSlot is still referenced, failed slot steps must already be freed.
        assert run.stats()["live_frame_bytes"] == 0
    finally:
        run.close()


def test_single_step_selection_forced_steps_terminal_and_trajectory(vocabulary: InstalledVocabulary) -> None:
    import torch

    from autospire.config import ModelConfig
    from autospire.rollouts.native_steps import materialize_completed_slot
    from autospire.torch_model.recipe_runtime import recipe_policy

    torch.manual_seed(37)
    model = recipe_policy(vocabulary.plan.table_size, ModelConfig(16, 2, "A"), device="cpu")
    run = NativeRollout.new_batched(
        vocabulary, [("SILENT", "test2", 0, "r0", 0, 101, True, True)],
        workers=1, capacity=1, privileged=True, max_steps=500, timeout_ms=5000, retries=0,
        scene_depth=model.noncombat_map_depth,
    )
    probabilities: list[float] = []
    selection_positions: list[int] = []
    completed_slots = []
    try:
        while True:
            batch, ended, done = run.take_batch(1, 1, 65536, 5000)
            completed_slots.extend(ended)
            if batch is None:
                if done:
                    break
                continue
            (eager,) = unpack_native_eager_batch(batch, scene_depth=model.noncombat_map_depth)
            decision = eager.decision
            assert decision.routes is not None
            assert len(decision.routes.actions) > 1
            assert eager.frame._raw.has_critic
            # Follow a fixed route into the real multi-card prompt. Score each
            # selection there as a root using only previously settled history.
            if ("selection", 1) in decision.sections:
                with torch.no_grad():
                    state, = model.decisions((model.prepare_decision(decision),))
                    assert len(state.root_log_probs) == len(decision.routes.actions)
                    probabilities.append(state.root_log_probs[0].item())
                    selection_positions.append(len(probabilities) - 1)
            else:
                probabilities.append(-0.01 * len(probabilities))
            run.submit_batch(batch, [0], [probabilities[-1]], None)
        assert len(completed_slots) == 1
        completed = completed_slots[0]
        assert completed.failure is None
        assert completed.victory in (True, False)
        attempt = materialize_completed_slot(
            completed,
            engine=run,
            policy_id="test",
            privileged=True,
            audit=True,
            diagnostic=False,
            scene_depth=model.noncombat_map_depth,
        )
        episode = attempt.run
        assert episode is not None
        steps = episode.steps
        # An optional two-card selection produces two independent policy observations.
        first, second = next(
            (before, after) for before, after in pairwise(steps)
            if before.action.operation == after.action.operation == "select_one"
        )
        assert first.after is second.decision and first.decision.revision != second.decision.revision
        assert first.decision.routes is not None and second.decision.routes is not None
        assert [a.operation for a in first.decision.routes.actions] == ["select_one"] * 6 + ["finish_selection"]
        assert [a.operation for a in second.decision.routes.actions] == ["select_one"] * 5 + ["finish_selection"]
        assert ("selection", 1) in second.decision.sections
        edge, = (edge for edge in second.decision.relations if edge.kind == "selected")
        assert edge.position == 0
        assert all(edge.target != arg.value for action in second.decision.routes.actions for arg in action.operands)
        assert completed.substantive == len(steps)
        assert episode.native_trajectory is not None
        recorded = episode.native_trajectory.logps(steps)
        assert recorded == tuple(probabilities)
        with torch.no_grad():
            request = (steps, tuple(selection_positions), (True,) * len(selection_positions))
            replay = model.training_batch_losses((request,)).log_probs
        assert replay.tolist() == pytest.approx([recorded[i] for i in selection_positions], abs=1e-5)
        stats = run.stats()
        assert stats["steps"] == completed.native_steps
        assert stats["forced"] > 0 and completed.native_steps == len(steps) + stats["forced"]
        assert stats["boundaries"] == len(steps) + 1
    finally:
        run.close()


def test_failed_native_open_settles_without_retry_and_refills_capacity(vocabulary: InstalledVocabulary) -> None:
    starts = [
        ("NONEXISTENT", "bad", 0, "r0", 0, 101, True, False),
        ("SILENT", "good", 0, "r1", 1, 202, True, False),
        ("IRONCLAD", "refill", 0, "r2", 2, 303, True, False),
    ]
    run = NativeRollout.new_batched(
        vocabulary, starts, workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000, retries=1,
    )
    try:
        batch, ended, done = run.take_batch(2, 2, 65536, 5000)
        assert len(ended) == 1
        failed = ended[0]
        assert failed.slot == 0 and failed.attempt == 0 and failed.retry_reason is None
        assert failed.failure and "Unknown character" in failed.failure
        # Freed slot capacity immediately opens the third start alongside slot 1.
        assert batch is not None and not done and set(batch.slots) == {1, 2}
        assert not run.done
    finally:
        run.close()


def test_online_round_isolates_failed_slot_and_releases_arena(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import gc
    from threading import get_ident
    from weakref import ref

    from autospire.config import ModelConfig
    from autospire.engine import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    async def exercise() -> None:
        loop_thread = get_ident()
        original_submit = NativeRollout.submit_batch
        original_take = NativeRollout.take_batch
        owners = []
        failed_once = False
        saw_retry_reset = False

        def observe_take(self: NativeRollout, *args, **kwargs):
            nonlocal saw_retry_reset
            assert get_ident() != loop_thread
            owners.append(ref(self))
            batch, ended, done = original_take(self, *args, **kwargs)
            if batch is not None and any(batch.reset_flags):
                saw_retry_reset = True
            return batch, ended, done

        def fail_first_slot(self: NativeRollout, slots, ordinals, logps, errors=None):
            nonlocal failed_once
            if not failed_once and 0 in slots:
                failed_once = True
                err_list = ["bad opening" if s == 0 else None for s in slots]
                return original_submit(self, slots, ordinals, logps, err_list)
            return original_submit(self, slots, ordinals, logps, errors)

        monkeypatch.setattr(NativeRollout, "take_batch", observe_take)
        monkeypatch.setattr(NativeRollout, "submit_batch", fail_first_slot)
        options = EngineOptions(repository=ROOT, fork=FORK)
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A"), device="cpu")
        async with (
            RecipeCollector(options, 2) as collector,
            RecipeActor(model, width=2, wait_seconds=.002, work_limit=65536) as actor,
        ):
            plan, = await collector.prepare_round([("native-retry", None)], 2, policy_id="test")
            collection = await collector.collect_recipe_round(
                tmp_path / "sample", [plan], vocabulary=vocab, decision_budget=2,
                policy_id="test", actor=actor,
            )
            group, = collection.groups
            assert failed_once and saw_retry_reset
            assert [report.stop for report in group.reports] == ["budget", "budget"]
            await asyncio.sleep(0)
            gc.collect()
            assert owners and all(owner() is None for owner in owners)

    asyncio.run(exercise())


def test_online_actor_can_receive_all_slots_before_any_feedback(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from threading import get_ident

    from autospire.config import ModelConfig
    from autospire.engine import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    async def exercise() -> None:
        options = EngineOptions(repository=ROOT, fork=FORK)
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A"), device="cpu")
        loop_thread = get_ident()
        seen: set[str] = set()
        original_take = NativeRollout.take_batch

        def observe_take(self: NativeRollout, *args, **kwargs):
            assert get_ident() != loop_thread
            batch, ended, done = original_take(self, *args, **kwargs)
            if batch is not None:
                seen.update(batch.run_ids)
            return batch, ended, done

        monkeypatch.setattr(NativeRollout, "take_batch", observe_take)
        async with (
            asyncio.timeout(10),
            RecipeCollector(options, 4) as collector,
            RecipeActor(model, width=4, wait_seconds=.01, work_limit=65536) as actor,
        ):
            plan, = await collector.prepare_round([("native-pipeline", None)], 4, policy_id="test")
            collection = await collector.collect_recipe_round(
                tmp_path / "pipeline", [plan], vocabulary=vocab, decision_budget=1,
                policy_id="test", actor=actor,
            )
            group, = collection.groups
            assert len(seen) == len(group.reports) == 4

    asyncio.run(exercise())


def test_replenishment_reuses_slot_before_terminal_settlement(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from autospire.config import ModelConfig
    from autospire.engine import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.actor_graph import ActorGraphs
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    refill = Event()

    async def exercise() -> None:
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A"), device="cpu")
        options = EngineOptions(repository=ROOT, fork=FORK)
        async with (
            RecipeCollector(options, 1) as collector,
            RecipeActor(model, width=1, concurrency=1, wait_seconds=0, work_limit=65536) as actor,
        ):
            actor.graphs = ActorGraphs(model)
            plan, = await collector.prepare_round([("refill", None)], 2, policy_id="test")
            orig_eager = actor._sample_native_eager

            def observe(batch_obj, *args, **kwargs):
                if plan.slots[1].run_id in batch_obj.run_ids:
                    refill.set()
                return orig_eager(batch_obj, *args, **kwargs)

            monkeypatch.setattr(actor, "_sample_native_eager", observe)
            collection = await collector.collect_recipe_round(
                tmp_path / "refill", [plan], vocabulary=vocab, decision_budget=1,
                policy_id="test", actor=actor, rollout_concurrency=1,
            )
            group, = collection.groups
            assert len(group.reports) == 2 and refill.is_set()

    asyncio.run(exercise())


def test_capture_propagates_actor_failure(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from autospire.config import ModelConfig
    from autospire.engine import EngineOptions
    from autospire.recipes import RecipeVocabulary
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    def fail_sampling(*args, **kwargs):
        raise RuntimeError("device failure")

    async def exercise() -> None:
        vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A"), device="cpu")
        monkeypatch.setattr(model, "sample_roots_arrays", fail_sampling)
        options = EngineOptions(repository=ROOT, fork=FORK)
        async with (
            asyncio.timeout(10),
            RecipeCollector(options, 2) as collector,
            RecipeActor(model, width=2, wait_seconds=.001, work_limit=65536) as actor,
        ):
            plan, = await collector.prepare_round([("actor-failure", None)], 2, policy_id="test")
            with pytest.raises(RuntimeError, match="device failure"):
                await collector.collect_recipe_round(
                    tmp_path / "failed", [plan], vocabulary=vocab, decision_budget=2,
                    policy_id="test", actor=actor,
                )

    asyncio.run(exercise())


def test_settled_episode_planning_counts_visible_successors_boundaries_and_release(
    vocabulary: InstalledVocabulary, tmp_path: Path,
) -> None:
    import gc

    import torch

    from autospire.config import CriticConfig, ModelConfig
    from autospire.representation.planning import PlanningCounts
    from autospire.rollouts.native_steps import materialize_completed_slot
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import PolicyVersion
    from autospire.training.online_runtime import _OnlineBatch
    from autospire.training.rloo_math import RLOOOptions, Rollout, prepare_episodes
    from autospire.training.rloo_plan import round_work

    torch.manual_seed(909)
    model = recipe_policy(
        vocabulary.plan.table_size,
        ModelConfig(16, 2, "A", critic=CriticConfig(layers=1)),
        critic_move_count=len(vocabulary.moves),
        device="cpu",
    )
    run = NativeRollout.new_batched(
        vocabulary,
        [("Ironclad", "batch009-1212-fixed", 0, "r0", 0, 101, True, False)],
        workers=1, capacity=1, privileged=True, max_steps=500, timeout_ms=5000,
        scene_depth=model.noncombat_map_depth,
    )
    completed_slots = []
    try:
        while True:
            batch_obj, completed, done = run.take_batch(1, 1, 65536, 50)
            completed_slots.extend(completed)
            if batch_obj is not None:
                run.submit_batch(batch_obj, [0] * len(batch_obj), [-0.5] * len(batch_obj), None)
            if done and not batch_obj:
                break
        assert len(completed_slots) == 1
        attempt = materialize_completed_slot(
            completed_slots[0],
            engine=run,
            policy_id="test",
            privileged=True,
            audit=True,
            diagnostic=False,
            scene_depth=model.noncombat_map_depth,
            summary_only=False,
        )
        episode = attempt.run
        assert episode is not None
        assert isinstance(episode.steps, tuple)
        n = len(episode.steps)
        assert n > 0 and len(episode.behavior_logps) == n
        assert episode.critic_inputs is not None and len(episode.critic_inputs) == n
        assert episode.critic_credit is not None and len(episode.critic_credit) == n

        # Boundary identity and trajectory log-probability parity.
        revisions = [episode.steps[0].decision.revision]
        for before, after in pairwise(episode.steps):
            assert before.after is after.decision
            revisions.append(after.decision.revision)
        assert len(set(revisions)) == len(revisions)
        assert episode.native_trajectory is not None
        assert episode.native_trajectory.logps(episode.steps) == episode.behavior_logps

        # Planning counts & visible successors match real settled steps.
        rollout_a = Rollout(
            episode.steps, 1.0, episode.behavior_logps,
            episode.critic_inputs, episode.critic_credit, character="Ironclad",
        )
        rollout_b = Rollout(
            episode.steps, 0.0, episode.behavior_logps,
            episode.critic_inputs, episode.critic_credit, character="Ironclad",
        )
        options = RLOOOptions()
        planned, tied, policy_decisions = prepare_episodes(
            [[rollout_a, rollout_b]], options, debug_validation=True,
        )
        assert tied == 0 and policy_decisions == 2 * sum(s.has_choice for s in episode.steps)

        memory = model.training_memory(0, 0)
        work = round_work(model, planned, memory)
        assert len(work.episodes) == 2
        cols = PlanningCounts.columns([s.planning for s in episode.steps])
        assert cols.public_rows.size == n and int(cols.public_rows.min()) > 0
        assert int(cols.roots.min()) > 0

        # Model training batch preparation & evaluation run cleanly on the settled tuple.
        positions = tuple(range(n))
        choices = tuple(s.has_choice for s in episode.steps)
        req = ((episode.steps, positions, choices),)
        with torch.no_grad():
            prep = model.prepare_training_batch(req)
            out = model.training_batch_losses(req, prepared=prep)
        assert torch.isfinite(out.log_probs).all()
        assert torch.isfinite(out.entropies).all()

        # Borrowed native storage survives batch.release() and rollout close.
        first_frame = episode.steps[0].decision.native_frame
        assert first_frame is not None
        retained = first_frame.column(1)[:]
        saved = retained.tolist()
        del first_frame

        batch = _OnlineBatch(
            behavior=PolicyVersion(0, 0, "test"),
            attempt=tmp_path,
            started=0.0,
            ready=0.1,
            summary={},
            batching={},
            scene_compile={},
            groups=[[rollout_a, rollout_b]],
            sources=["r0", "r0"],
            precomputed=work,
        )
        batch.release()
        assert batch.groups == [] and batch.precomputed is None
        del rollout_a, rollout_b, planned, work, req, prep, out, episode, attempt, completed_slots
    finally:
        run.close()
    del run
    gc.collect()
    assert saved and retained.tolist() == saved and not retained.flags.writeable


def test_summary_only_settlement_skips_trajectory_materialization(vocabulary: InstalledVocabulary) -> None:
    from autospire.rollouts.native_steps import materialize_completed_slot

    class _SummaryOnlySlot:
        def __init__(self, inner: object) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def materialize_steps(self) -> object:
            raise AssertionError("summary_only settlement must not materialize steps")

    run = NativeRollout.new_batched(
        vocabulary,
        [("Ironclad", "batch009-1212-fixed", 0, "r0", 0, 101, False, False)],
        workers=1, capacity=1, privileged=False, max_steps=500, timeout_ms=5000,
    )
    completed_slots = []
    try:
        while True:
            batch_obj, completed, done = run.take_batch(1, 1, 65536, 50)
            completed_slots.extend(completed)
            if batch_obj is not None:
                run.submit_batch(batch_obj, [0] * len(batch_obj), None, None)
            if done and not batch_obj:
                break
        assert len(completed_slots) == 1
        attempt = materialize_completed_slot(
            _SummaryOnlySlot(completed_slots[0]),
            engine=run,
            policy_id="test",
            privileged=False,
            audit=False,
            diagnostic=False,
            scene_depth=0,
            summary_only=True,
        )
        assert attempt.run is None
        assert attempt.summary is not None
        assert attempt.summary.outcome.result in ("victory", "defeat")
        assert attempt.row["stop"] == "terminal"
        counts = attempt.row["counts"]
        assert isinstance(counts, dict) and isinstance(counts["substantive"], int) and counts["substantive"] > 0
    finally:
        run.close()


def test_submit_batch_binds_identity_rejects_stale_foreign_and_partial_invalid(
    vocabulary: InstalledVocabulary,
) -> None:
    starts = [
        ("Ironclad", "batch-id-0", 0, "r0", 0, 101, True, False),
        ("Silent", "batch-id-1", 0, "r1", 1, 202, True, False),
    ]
    run_a = NativeRollout.new_batched(
        vocabulary, starts, workers=1, capacity=2, privileged=False, max_steps=6, timeout_ms=5000, retries=0,
    )
    run_b = NativeRollout.new_batched(
        vocabulary, starts, workers=1, capacity=2, privileged=False, max_steps=6, timeout_ms=5000, retries=0,
    )
    try:
        batch1, ended1, done1 = run_a.take_batch(2, 2, 65536, 500)
        assert batch1 is not None and not ended1 and not done1
        other_batch, _, _ = run_b.take_batch(2, 2, 65536, 500)
        assert other_batch is not None

        # Unbound raw list of slot indices must be rejected.
        with pytest.raises(EngineError, match="batch handle"):
            run_a.submit_batch([0, 1], [0, 0], [-0.5, -0.5], None)

        # Foreign batch from another rollout engine must be rejected.
        with pytest.raises(EngineError, match="Foreign"):
            run_a.submit_batch(other_batch, [0, 0], [-0.5, -0.5], None)
        with pytest.raises(EngineError, match="Foreign"):
            run_a.submit_batch(other_batch.slots, [0, 0], [-0.5, -0.5], None)

        # Submit batch1 validly and take batch2.
        run_a.submit_batch(batch1, [0, 0], [-0.5, -0.5], None)
        batch2, ended2, done2 = run_a.take_batch(2, 2, 65536, 500)
        assert batch2 is not None and not ended2 and not done2
        assert batch2.visible_keys != batch1.visible_keys

        # Stale batch1 (both handle and .slots) must be rejected without advancing batch2.
        with pytest.raises(EngineError, match="Stale"):
            run_a.submit_batch(batch1, [0, 0], [-0.5, -0.5], None)
        with pytest.raises(EngineError, match="Stale"):
            run_a.submit_batch(batch1.slots, [0, 0], [-0.5, -0.5], None)

        # Partial invalid action in batch2 must reject the whole batch without mutating slot 0.
        with pytest.raises(EngineError, match="Invalid native action"):
            run_a.submit_batch(batch2, [0, 9999], [-0.5, -0.5], None)

        # After all rejections, the current valid batch2 must still submit cleanly.
        run_a.submit_batch(batch2.slots, [0, 0], [-0.5, -0.5], None)
        batch3, _, _ = run_a.take_batch(2, 2, 65536, 500)
        assert batch3 is not None
        assert batch3.visible_keys != batch2.visible_keys
    finally:
        run_a.close()
        run_b.close()

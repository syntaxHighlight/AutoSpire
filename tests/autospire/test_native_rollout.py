"""Exercise the round scheduler and its borrowed data."""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from autospire.engine import EngineError
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets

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

    def take(*args: object) -> list[object]:
        entered.set()
        assert stopped.wait(5)
        awakened.set()
        assert resume.wait(5)
        if failed:
            raise RuntimeError("take failed")
        return []

    raw_rollout = Mock()
    raw_rollout.take.side_effect = take
    raw_rollout.stop.side_effect = lambda: stopped.set()
    ext = Mock()
    ext.PyRollout.return_value = raw_rollout
    run = NativeRollout(
        Mock(_ext=ext, _raw=Mock()), [("SILENT", "blocked", 0)], workers=1, capacity=1,
        privileged=False, max_steps=1, timeout_ms=5000,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(run.take, 1, wait_for_first=True)
        try:
            assert entered.wait(2)
            close = executor.submit(run.close)
            assert awakened.wait(2), "close must signal stop before waiting for take"
            assert not close.done()
            raw_rollout.close.assert_not_called()
            with pytest.raises(EngineError, match="closed"):
                run.take(1)
        finally:
            stopped.set()
            resume.set()
        if failed:
            with pytest.raises(EngineError, match="take failed"):
                pending.result(timeout=2)
        else:
            assert pending.result(timeout=2) == []
        close.result(timeout=2)
    raw_rollout.stop.assert_called_once_with()
    raw_rollout.close.assert_called_once_with()


def test_atomic_feedback_retry_refill_and_lifetime(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("CHARACTER.IRONCLAD", f"rollout{i}", 0) for i in range(3)],
        workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000,
    )
    a, b = run.take(3, 5000)
    assert {a.slot, b.slot} == {0, 1}
    assert not run.take(1) and not run.done
    assert run.stats()["submissions"] == 1 and run.stats()["peak_jobs"] == 2
    assert not a.view.has_critic
    frame = a.decision().native_frame
    assert frame is not None
    retained = frame.column(1)[:]
    del frame
    saved = retained.tolist()
    with pytest.raises(EngineError, match="Duplicate"):
        run.submit([a, a], ["retry", "retry"])
    with pytest.raises(EngineError, match="probability"):
        run.submit([a, b], ["retry", (0, float("nan"))])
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
        run.submit([root], [(0, -0.3)])
    (failed,) = run.take(1)
    assert failed.failure == failed.retry_reason == "budget"
    assert not failed.view.outcome and run.done
    with pytest.raises(EngineError, match="Incomplete"):
        failed.trajectory([])
    run.close()


def test_single_step_selection_forced_steps_terminal_and_trajectory(vocabulary: InstalledVocabulary) -> None:
    import torch

    from autospire.config import ModelConfig
    from autospire.torch_model.recipe_runtime import recipe_policy

    torch.manual_seed(37)
    model = recipe_policy(vocabulary.plan.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
    run = NativeRollout(
        vocabulary, [("SILENT", "test2", 0)], workers=1, capacity=1, privileged=True,
        max_steps=500, timeout_ms=5000, retries=0,
    )
    steps = []
    probabilities = []
    selection_positions = []
    (root,) = run.take(1)
    total = root.view.native_steps
    while not run.done:
        decision = root.decision()
        assert decision.routes is not None
        assert len(decision.routes.actions) > 1
        assert root.view.has_critic
        # Follow a fixed route into the real multi-card prompt. Score each
        # selection there as a root using only previously settled history.
        if ("selection", 1) in decision.sections:
            with torch.no_grad():
                state, = model.decisions((model.prepare_decision(decision),))
                assert len(state.root_log_probs) == len(decision.routes.actions)
                probabilities.append(state.root_log_probs[0].item())
                selection_positions.append(len(steps))
        else:
            probabilities.append(-0.01 * len(steps))
        run.submit([root], [(0, probabilities[-1])])
        (root,) = run.take(1)
        assert not root.failure
        after = root.decision()
        assert after.native_frame is not None
        continuity = after.native_frame.continuity(decision.revision, after.revision)
        total += root.view.native_steps
        targets = RecipeTargets(
            tuple(a for a, _ in continuity.pairs), after.entities,
            tuple(b for _, b in continuity.pairs), continuity.removed_rows, _from_native=True,
        )
        steps.append(RecipeStep(decision, 0, targets, after=after))
    run.close()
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
    pairs = dict(zip(first.targets.before_rows, first.targets.target_rows, strict=True))
    assert pairs[0] == 0  # Stable player row.
    assert all(edge.target != arg.value for action in second.decision.routes.actions for arg in action.operands)
    assert root.view.outcome in (1, 2) and not root.view.has_critic
    assert root.position == len(steps)
    recorded = root.trajectory(steps).logps(steps)
    assert recorded == tuple(probabilities)
    with torch.no_grad():
        request = (steps, tuple(selection_positions), (True,) * len(selection_positions), False)
        replay = model.training_batch_losses((request,)).log_probs
    assert replay.tolist() == pytest.approx([recorded[i] for i in selection_positions], abs=1e-5)
    stats = run.stats()
    assert stats["steps"] == total
    assert stats["forced"] > 0 and total == len(steps) + stats["forced"]
    assert stats["boundaries"] == len(steps) + 1


def test_failed_native_open_retries_only_its_slot(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("NONEXISTENT", "bad", 0), ("SILENT", "good", 0)],
        workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000,
    )
    failed, live = sorted(run.take(2, 5000), key=lambda root: root.slot)
    assert failed.attempt == 1 and failed.failure == failed.retry_reason
    assert failed.failure and "Unknown character" in failed.failure
    assert failed._frame is None and not live.attempt and live._frame is not None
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
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
        async with (
            RecipeCollector(options, 2) as collector,
            RecipeActor(model, width=2, wait_seconds=.002, work_limit=65536) as actor,
        ):
            plan, = await collector.prepare_round([("native-retry", None)], 2, policy_id="test")
            collection = await collector.collect_recipe_round(
                [(tmp_path / "sample", plan)], vocabulary=vocab, decision_budget=2,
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
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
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
                [(tmp_path / "pipeline", plan)], vocabulary=vocab, decision_budget=1,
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
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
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
                [(tmp_path / "refill", plan)], vocabulary=vocab, decision_budget=1,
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
        model = recipe_policy(vocab.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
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
                    [(tmp_path / "failed", plan)], vocabulary=vocab, decision_budget=2,
                    policy_id="test", actor=actor,
                )

    asyncio.run(exercise())


def test_native_episode_steps_lazy_parity_with_materialized_list(vocabulary: InstalledVocabulary) -> None:
    import torch

    from autospire.config import ModelConfig
    from autospire.representation.planning import PlanningCounts
    from autospire.rollouts.recipe_collection import NativeEpisodeSteps
    from autospire.torch_model.recipe_runtime import recipe_policy

    torch.manual_seed(909)
    model = recipe_policy(vocabulary.plan.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
    run = NativeRollout.new_batched(
        vocabulary,
        [("Ironclad", "batch009-1212-fixed", 0, "r0", 0, 101, True, False)],
        workers=1, capacity=1, privileged=False, max_steps=8, timeout_ms=5000,
        scene_depth=model.noncombat_map_depth,
    )
    completed_slots = []
    try:
        while True:
            batch_obj, completed, done = run.take_batch(1, 65536, 5000, 50)
            completed_slots.extend(completed)
            if batch_obj is not None:
                run.submit_batch(batch_obj.slots, [0] * len(batch_obj), [-0.5] * len(batch_obj), None)
            if done and not batch_obj:
                break
        assert len(completed_slots) == 1
        slot = completed_slots[0]
        lazy = NativeEpisodeSteps(
            slot, engine=run, key_prefix="r0", character="Ironclad", scene_depth=model.noncombat_map_depth,
        )
        n = len(lazy)
        assert n > 0
        # Truly lazy before any __getitem__
        assert len(lazy._cache) == 0
        assert lazy.planning_counts.shape == (n, 4) and lazy.planning_counts.dtype == np.int32

        # Materialize via negative index, slice, and full list
        last_step = lazy[-1]
        assert len(lazy._cache) == 1
        assert lazy[n - 1] is last_step
        materialized = list(lazy)
        assert len(lazy._cache) == n
        assert lazy[0:2] == (materialized[0], materialized[1])

        # Planning counts, has_choice, has_visible_targets parity
        cols = PlanningCounts.columns([s.planning for s in materialized])
        expected_counts = np.column_stack((
            cols.public_rows, cols.roots, cols.successor_suffix_rows, cols.successor_readout_rows,
        )).astype(np.int32)
        np.testing.assert_array_equal(lazy.planning_counts, expected_counts)
        assert lazy.has_choice_tuple == tuple(s.has_choice for s in materialized)
        assert lazy.has_visible_targets_tuple == tuple(len(s.visible_target_rows) > 0 for s in materialized)

        # RecipePolicy.prepare_training_batch & training_batch_losses parity
        positions = tuple(range(n))
        choices = lazy.has_choice_tuple
        lazy_req = ((lazy, positions, choices, True),)
        mat_req = ((materialized, positions, choices, True),)
        with torch.no_grad():
            lazy_prep = model.prepare_training_batch(lazy_req)
            mat_prep = model.prepare_training_batch(mat_req)
            lazy_out = model.training_batch_losses(lazy_req, prepared=lazy_prep)
            mat_out = model.training_batch_losses(mat_req, prepared=mat_prep)
        torch.testing.assert_close(lazy_out.log_probs, mat_out.log_probs, rtol=0, atol=0)
        torch.testing.assert_close(lazy_out.differences, mat_out.differences, rtol=0, atol=0)
        torch.testing.assert_close(lazy_out.entropies, mat_out.entropies, rtol=0, atol=0)
    finally:
        run.close()

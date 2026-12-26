"""Exercise the round scheduler and its borrowed data."""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from threading import Event
from unittest.mock import Mock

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
        vocabulary, [("SILENT", "test2", 0), ("IRONCLAD", "test3", 0)], workers=1, capacity=1,
        privileged=True, max_steps=1, timeout_ms=5000, retries=1,
    )
    (root,) = run.take(1)
    assert root.slot == 0 and root.attempt == 0 and not root.position
    first_frame = root.decision().native_frame
    assert first_frame is not None
    retained = first_frame.column(1)
    saved = retained.tolist()
    del first_frame
    run.submit([root], [(0, -0.3)])
    # Budget exhaustion is deterministic: settles immediately without retry, freeing slot capacity.
    (failed,) = run.take(1)
    assert failed.slot == 0 and failed.attempt == 0
    assert failed.failure == "budget" and failed.retry_reason is None
    assert not failed.view.outcome and not run.done
    with pytest.raises(EngineError, match="Incomplete"):
        failed.trajectory([])
    assert run.stats()["boundaries"] == 2
    # Next slot immediately reuses the freed capacity.
    (second,) = run.take(1, 5000)
    assert second.slot == 1 and second.attempt == 0 and not second.position
    run.submit([second], [(0, -0.3)])
    (second_failed,) = run.take(1)
    assert second_failed.slot == 1 and second_failed.attempt == 0
    assert second_failed.failure == "budget" and second_failed.retry_reason is None
    assert run.done
    run.close()
    del root, failed, second, second_failed, run
    assert saved and retained.tolist() == saved and not retained.flags.writeable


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


def test_failed_native_open_settles_without_retry_and_refills_capacity(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("NONEXISTENT", "bad", 0), ("SILENT", "good", 0), ("IRONCLAD", "refill", 0)],
        workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000, retries=1,
    )
    failed, live = sorted(run.take(2, 5000), key=lambda root: root.slot)
    assert failed.slot == 0 and failed.attempt == 0 and failed.retry_reason is None
    assert failed.failure and "Unknown character" in failed.failure
    assert failed._frame is None and not live.attempt and live._frame is not None
    # Freed slot capacity immediately opens the third start.
    (refill,) = run.take(1, 5000)
    assert refill.slot == 2 and refill.attempt == 0 and refill._frame is not None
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
    from autospire.torch_model.visible_round import VisibleRound
    from autospire.training._support import PolicyVersion
    from autospire.training.online_runtime import _OnlineBatch
    from autospire.training.rloo_math import RLOOOptions, Rollout, prepare_episodes
    from autospire.training.rloo_plan import round_work

    torch.manual_seed(909)
    model = recipe_policy(
        vocabulary.plan.table_size,
        ModelConfig(16, 2, "A | B", critic=CriticConfig(layers=1)),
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
            episode.critic_inputs, episode.critic_credit, episode.boss_cleared, character="Ironclad",
        )
        rollout_b = Rollout(
            episode.steps, 0.0, episode.behavior_logps,
            episode.critic_inputs, episode.critic_credit, episode.boss_cleared, character="Ironclad",
        )
        options = RLOOOptions()
        assert options.difference_enabled
        planned, tied, policy_decisions = prepare_episodes(
            [[rollout_a, rollout_b]], [episode.steps], options, debug_validation=True,
        )
        assert tied == 0 and policy_decisions == 2 * sum(s.has_choice for s in episode.steps)
        expected_covered = tuple(len(s.visible_target_rows) > 0 for s in episode.steps)
        assert planned[0].covered == expected_covered
        assert planned[2].covered == expected_covered
        assert tuple(s.has_visible_targets for s in episode.steps) == expected_covered

        memory = model.training_memory(0, 0)
        work = round_work(model, planned, memory)
        assert len(work.episodes) == 3
        cols = PlanningCounts.columns([s.planning for s in episode.steps])
        assert cols.public_rows.size == n and int(cols.public_rows.min()) > 0
        assert int(cols.roots.min()) > 0

        # Model training batch preparation & evaluation run cleanly on the settled tuple.
        positions = tuple(range(n))
        choices = tuple(s.has_choice for s in episode.steps)
        req = ((episode.steps, positions, choices, True),)
        with torch.no_grad():
            prep = model.prepare_training_batch(req)
            out = model.training_batch_losses(req, prepared=prep)
        assert torch.isfinite(out.log_probs).all()
        assert torch.isfinite(out.differences).all()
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
            auxiliary=[episode.steps],
            sources=["r0", "r0"],
            curriculum_observations=[],
            act_clear_observations=[],
            visible_round=VisibleRound(model.device, 16, 8),
            precomputed=work,
        )
        batch.release()
        assert batch.groups == [] and batch.auxiliary == [] and batch.precomputed is None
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


def test_map_travel_preserves_visible_node_continuity_and_combat_hides_map_targets(
    vocabulary: InstalledVocabulary,
) -> None:
    from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
    from autospire.rollouts.native_steps import _materialize_raw_steps

    run = NativeRollout.new_batched(
        vocabulary,
        [("Ironclad", "quality-visible-map", 0, "r0", 0, 101, True, False)],
        workers=1, capacity=1, privileged=False, max_steps=60, timeout_ms=5000, retries=0,
        scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH,
    )
    completed_slots = []
    try:
        while True:
            batch_obj, completed, done = run.take_batch(1, 1, 65536, 50)
            completed_slots.extend(completed)
            if batch_obj is not None:
                # In combat prefer first play_card, otherwise pick ordinal 0 (reproduces audit #18).
                item = batch_obj.to_eager_inputs()[0]
                raw_frame = item[7]
                ordinal = 0
                if raw_frame.in_combat:
                    from autospire.engine.rollout import BorrowedFrame

                    routes = BorrowedFrame(raw_frame).decision("probe").routes
                    assert routes is not None
                    for i, act in enumerate(routes.actions):
                        if act.operation == "play_card":
                            ordinal = i
                            break
                run.submit_batch(batch_obj, [ordinal], [-0.5], None)
            if done and not batch_obj:
                break
        assert len(completed_slots) == 1
        steps = _materialize_raw_steps(
            completed_slots[0].materialize_steps(),
            engine=run,
            key_prefix="r0:",
            character="Ironclad",
            ascension=0,
            privileged=False,
            audit=False,
            scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH,
        ).steps
        noncombat_travel_map_pairs = []
        combat_travel_map_targets = []
        for step in steps:
            if step.action.operation != "travel" or step.after is None:
                continue
            after_sec_ranges: dict[str, range] = {}
            pos = 0
            for name, cnt in step.after.sections:
                after_sec_ranges[name] = range(pos, pos + cnt)
                pos += cnt
            map_range = after_sec_ranges.get("map_nodes", range(0, 0))
            paired_map_rows = [r for r in step.visible_target_rows if r in map_range]
            if "combat" in after_sec_ranges:
                combat_travel_map_targets.append(len(paired_map_rows))
            else:
                noncombat_travel_map_pairs.append(len(paired_map_rows))
        assert noncombat_travel_map_pairs, "expected at least one non-combat travel step"
        assert max(noncombat_travel_map_pairs) >= 1, (
            f"expected continuously visible map nodes to pair across non-combat travel, got {noncombat_travel_map_pairs}"
        )
        assert combat_travel_map_targets, "expected at least one travel-into-combat step"
        assert all(cnt == 0 for cnt in combat_travel_map_targets), (
            f"expected zero visible map targets when entering combat, got {combat_travel_map_targets}"
        )
    finally:
        run.close()

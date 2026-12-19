"""Exercise the round scheduler and its borrowed data."""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from autospire.engine.native_rollout import NativeRollout
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets, _observed_sections, selected_rows

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"


@pytest.fixture(scope="module")
def vocabulary() -> InstalledVocabulary:
    library = FORK / "target" / "campaign" / "release" / _library_filename()
    if not library.is_file():
        pytest.skip("compiled libspire_native not present")
    return InstalledVocabulary.load(_load_rust_library(str(library)), ROOT, FORK)


@pytest.mark.parametrize("failed", [False, True])
def test_close_wakes_take_before_draining_borrows(failed: bool) -> None:
    entered, stopped, awakened, resume = Event(), Event(), Event(), Event()

    def take(*args: object) -> int:
        entered.set()
        assert stopped.wait(5)
        awakened.set()
        assert resume.wait(5)
        return -1 if failed else 0

    lib = Mock()
    lib.training_rollout_new.return_value = 42
    lib.training_rollout_take.side_effect = take
    lib.training_rollout_stop.side_effect = lambda _: stopped.set()
    lib.training_error.return_value = b"take failed"
    run = NativeRollout(
        Mock(lib=lib), [("SILENT", "blocked", 0)], workers=1, capacity=1,
        privileged=False, max_steps=1, timeout_ms=5000,
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(run.take, 1, wait_for_first=True)
        try:
            assert entered.wait(2)
            close = executor.submit(run.close)
            assert awakened.wait(2), "close must signal stop before waiting for take"
            assert not close.done()
            lib.training_rollout_close.assert_not_called()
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
    lib.training_rollout_stop.assert_called_once_with(42)
    lib.training_rollout_close.assert_called_once_with(42)


def test_atomic_feedback_retry_refill_and_lifetime(vocabulary: InstalledVocabulary) -> None:
    run = NativeRollout(
        vocabulary, [("CHARACTER.IRONCLAD", f"rollout{i}", 0) for i in range(3)],
        workers=2, capacity=2, privileged=False, max_steps=10, timeout_ms=5000,
    )
    a, b = run.take(3, 5000)
    assert {a.slot, b.slot} == {0, 1}
    assert not run.take(1) and not run.done
    assert run.stats()["submissions"] == 1 and run.stats()["peak_jobs"] == 2
    assert a.successor().critic_inputs is None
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
    from autospire.recipes import RecipeVocabulary
    from autospire.torch_model.recipe_runtime import recipe_policy

    torch.manual_seed(37)
    model = recipe_policy(vocabulary.plan.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    run = NativeRollout(
        vocabulary, [("SILENT", "test2", 0)], workers=1, capacity=1, privileged=True,
        max_steps=500, timeout_ms=5000, retries=0,
    )
    steps = []
    probabilities = []
    selection_positions = []
    history = None
    settled = 0
    (root,) = run.take(1)
    vocab = RecipeVocabulary(vocabulary, vocabulary.plan.table_size)
    receipt = root.successor()
    assert receipt.bind(vocab, privileged=True) is root.decision()
    total = root.view.native_steps
    while not run.done:
        decision = root.decision()
        assert decision.routes is not None
        assert len(decision.routes.actions) > 1
        assert receipt.critic_inputs is not None
        # Follow a fixed route into the real multi-card prompt. Score each
        # selection there as a root using only previously settled history.
        if ("selection", 1) in decision.sections:
            with torch.no_grad():
                history, = model.advance_histories((history,), (steps[settled:],))
                settled = len(steps)
                state, = model.decisions((model.prepare_decision(decision),), (history,))
                assert len(state.root_log_probs) == len(decision.routes.actions)
                probabilities.append(state.root_log_probs[0].item())
                selection_positions.append(settled)
        else:
            probabilities.append(-0.01 * len(steps))
        run.submit([root], [(0, probabilities[-1])])
        (root,) = run.take(1)
        assert not root.failure
        receipt = root.successor()
        after = receipt.bind(vocab, decision, privileged=True)
        continuity = receipt.continuity
        assert continuity is not None and after is root.decision()
        assert after.native_observed is not None and after.native_observed[0] == decision.revision
        total += receipt.native_steps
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
    assert first.history.operands == second.history.operands == 1
    assert first.decision.routes is not None and second.decision.routes is not None
    assert [a.operation for a in first.decision.routes.actions] == ["select_one"] * 6 + ["finish_selection"]
    assert [a.operation for a in second.decision.routes.actions] == ["select_one"] * 5 + ["finish_selection"]
    assert ("selection", 1) in second.decision.sections
    edge, = (edge for edge in second.decision.relations if edge.kind == "selected")
    assert edge.position == 0
    pairs = dict(zip(first.targets.before_rows, first.targets.target_rows, strict=True))
    assert pairs[0] == 0  # Stable player row.
    # Public card features agree, without assuming cross-step instance identity.
    card, = selected_rows(second.decision.entities, (edge.target,)).parts
    submitted, = selected_rows(first.history_before, (0,)).parts
    np.testing.assert_array_equal(card.indices, submitted.indices)
    np.testing.assert_array_equal(card.coefficients, submitted.coefficients)
    assert first.observed == _observed_sections(first.decision, second.decision)
    assert tuple(first.observed.after) == (edge.source,)
    assert all(edge.target != arg.value for action in second.decision.routes.actions for arg in action.operands)
    assert root.view.outcome in (1, 2) and receipt.critic_inputs is None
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
            plan, = await collector.prepare_round([("native-retry", None)], 2, policy_id="test")
            collection = await collector.collect_recipe_round(
                [(tmp_path / "sample", plan)], vocabulary=vocab, decision_budget=2,
                policy_id="test", actor=actor,
            )
            group, = collection.groups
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
            plan, = await collector.prepare_round([("native-pipeline", None)], 4, policy_id="test")
            collection = await collector.collect_recipe_round(
                [(tmp_path / "pipeline", plan)], vocabulary=vocab, decision_budget=1,
                policy_id="test", actor=actor,
            )
            group, = collection.groups
            assert len(waiting) == len(group.reports) == 4
            assert actor._producers == 0

    asyncio.run(exercise())


def test_replenishment_reuses_slot_before_terminal_settlement(
    vocabulary: InstalledVocabulary, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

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

    def delay_first(lane, root):
        if root.slot == 0:
            assert refill.wait(5)
        return finish(lane, root)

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
            plan, = await collector.prepare_round([("refill", None)], 2, policy_id="test")
            submit = actor.submit_roots

            def observe(items, *args, **kwargs):
                if items[0][0] == plan.slots[1].run_id:
                    try:
                        assert actor._free == [0]
                    finally:
                        refill.set()
                return submit(items, *args, **kwargs)

            monkeypatch.setattr(actor, "submit_roots", observe)
            collection = await collector.collect_recipe_round(
                [(tmp_path / "refill", plan)], vocabulary=vocab, decision_budget=1,
                policy_id="test", actor=actor, rollout_concurrency=1,
            )
            group, = collection.groups
            assert len(group.reports) == 2 and refill.is_set()
            assert actor._free == [0] and not actor._slots

    asyncio.run(exercise())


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
            plan, = await collector.prepare_round([("actor-failure", None)], 2, policy_id="test")
            with pytest.raises(RuntimeError, match="device failure"):
                await collector.collect_recipe_round(
                    [(tmp_path / "failed", plan)], vocabulary=vocab, decision_budget=2,
                    policy_id="test", actor=actor,
                )

    asyncio.run(exercise())

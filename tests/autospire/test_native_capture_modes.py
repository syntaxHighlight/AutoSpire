"""Native lifetime, audit, and successor contracts for batched rollout consumers."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from math import log
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autospire.engine import EffectiveStart, EngineError, load_catalog
from autospire.engine.native import default_extension_path
from autospire.engine.rollout import BorrowedTrajectory, NativeRollout
from autospire.recipes import RecipeError, RecipeVocabulary
from autospire.rollouts import native_steps
from autospire.rollouts.native_round import _UniformActor, capture
from autospire.rollouts.qualification import GroupSlot
from autospire.rollouts.recipe_collection import SinglePlan, recipe_vocabulary
from autospire.rollouts.trajectory import ArchiveOutcome, NativeMilestones


@pytest.fixture(scope="module")
def vocabulary() -> RecipeVocabulary:
    root = Path(__file__).resolve().parents[2]
    fork = root / "vendor" / "spire-sim"
    if not default_extension_path(fork).is_file():
        pytest.skip("compiled _spire_native extension not present")
    return recipe_vocabulary(load_catalog(fork, root))


def _capture(
    vocabulary: RecipeVocabulary, seed: str, *, summary_only: bool, audit: bool = False, diagnostic: bool = False,
):
    plan = SinglePlan(EffectiveStart(seed, "Silent", 2), "test", (GroupSlot(0, "run", 101),))
    with ThreadPoolExecutor(max_workers=1) as executor:
        results, stats = asyncio.run(capture(
            [plan], vocabulary, _UniformActor(1), capacity=1, timeout=5, budget=2048,
            privileged=not (summary_only or diagnostic), audit=audit, executor=executor, on_finished=None,
            retries=0, diagnostic=diagnostic, summary_only=summary_only, need_successor=False,
        ))
    attempt, reason = results["run"]
    assert reason is None and attempt.row["failure"] is None, attempt.row
    return attempt, stats


def test_evaluation_releases_frames_and_only_reads_terminal_evidence(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("summary-only evaluation must not decode a trajectory")

    monkeypatch.setattr(native_steps, "_materialize_raw_steps", unexpected)
    monkeypatch.setattr(BorrowedTrajectory, "logps", unexpected)
    attempt, stats = _capture(vocabulary, "summary-only", summary_only=True)
    assert attempt.run is None
    summary = attempt.summary
    assert summary is not None and summary.run_id == "run" and summary.ascension == 2
    assert summary.outcome.source == "native" and summary.outcome.result in ("victory", "defeat")
    assert summary.progress is not None and summary.progress.floors_by_act[0] > 0
    assert attempt.row["counts"] == {
        "substantive": stats["boundaries"] - 1,
        "trusted_successors": stats["steps"],
        "native_steps": stats["steps"],
        "native_forced_steps": stats["forced"],
    }
    assert stats["peak_frame_bytes"] > 0
    assert stats["live_frame_bytes"] == 0


def test_training_without_successors_keeps_actions_continuity_and_critic(vocabulary: RecipeVocabulary) -> None:
    attempt, stats = _capture(vocabulary, "training-no-targets", summary_only=False)
    episode = attempt.run
    assert episode is not None and attempt.summary is None
    steps = episode.steps
    assert len(steps) == stats["boundaries"] - 1
    assert episode.critic_inputs and len(episode.critic_inputs) == len(steps)
    assert episode.critic_credit and len(episode.critic_credit) == len(steps)
    assert any(step.targets for step in steps)
    for step, logp in zip(steps, episode.behavior_logps, strict=True):
        assert step.decision.routes is not None
        assert logp == -log(len(step.decision.routes.actions))
        assert step.planning.roots == len(step.decision.routes.actions)
        assert step.planning.public_rows == step.scene.token_count + 1
        assert step.planning.successor_suffix_rows == step.planning.successor_readout_rows == 0
        assert not step.has_visible_targets and step.target_recipes is None and step.target_encoding is None
        assert step.targets.after is step.after.entities
    for step, following in pairwise(steps):
        assert step.after is following.decision
        assert step.after_scene is following.scene


def test_v3_empty_successor_columns_share_readonly_arrays_and_skip_continuity_wrappers(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from autospire.engine.rollout import BorrowedFrame

    def unexpected_continuity(*_args, **_kwargs):
        pytest.fail("non-audit materialization must not allocate RecipeContinuity/NativePairs wrappers")

    monkeypatch.setattr(BorrowedFrame, "continuity", unexpected_continuity)
    attempt, _ = _capture(vocabulary, "v3-zero-alloc-empty", summary_only=False, audit=False)
    episode = attempt.run
    assert episode is not None
    steps = episode.steps
    assert len(steps) >= 2
    shared = steps[0].visible_before_rows
    assert shared.size == 0 and shared.dtype == np.int64 and not shared.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        shared[...] = 0
    for step in steps:
        assert step.visible_before_rows is shared
        assert step.visible_target_rows is shared
        assert step.visible_removed_rows is shared
        if len(step.targets.before_rows) == 0:
            assert step.targets.before_rows is native_steps._EMPTY_U32
            assert step.targets.target_rows is native_steps._EMPTY_U32
            assert not step.targets.before_rows.flags.writeable


@pytest.mark.parametrize("corrupt", [False, True])
def test_audited_evaluation_requires_successors_and_checks_sampled_logps(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch, corrupt: bool,
) -> None:
    logps = BorrowedTrajectory.logps
    checked = False

    def inspect(self, steps):
        nonlocal checked
        assert any(step.target_encoding is not None and step.target_recipes is not None for step in steps)
        recorded = logps(self, steps)
        checked = True
        return (1.0, *recorded[1:]) if corrupt else recorded

    monkeypatch.setattr(BorrowedTrajectory, "logps", inspect)
    if corrupt:
        with pytest.raises(RecipeError, match="disagrees with sampled behavior"):
            _capture(vocabulary, "audit-bad", summary_only=True, audit=True)
    else:
        attempt, _ = _capture(vocabulary, "audit-ok", summary_only=True, audit=True)
        assert attempt.run is None and attempt.summary is not None
    assert checked


@pytest.mark.parametrize("corrupt", [False, True])
def test_audited_diagnostic_checks_sampled_logps_and_rejects_corrupt_probabilities(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch, corrupt: bool,
) -> None:
    logps = BorrowedTrajectory.logps
    checked = False

    def inspect(self, steps):
        nonlocal checked
        assert steps
        recorded = logps(self, steps)
        checked = True
        return (1.0, *recorded[1:]) if corrupt else recorded

    monkeypatch.setattr(BorrowedTrajectory, "logps", inspect)
    if corrupt:
        with pytest.raises(RecipeError, match="disagrees with sampled behavior"):
            _capture(vocabulary, "diag-audit-bad", summary_only=False, audit=True, diagnostic=True)
    else:
        attempt, stats = _capture(vocabulary, "diag-audit-ok", summary_only=False, audit=True, diagnostic=True)
        assert attempt.run is None and attempt.summary is None
        assert attempt.row["counts"] == {
            "substantive": stats["boundaries"] - 1,
            "trusted_successors": stats["steps"],
            "native_steps": stats["steps"],
            "native_forced_steps": stats["forced"],
        }
    assert checked


def test_unaudited_diagnostic_keeps_non_materializing_fast_path(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*args, **kwargs):
        pytest.fail("unaudited diagnostic must not materialize steps or check logps")

    monkeypatch.setattr(native_steps, "_materialize_raw_steps", unexpected)
    monkeypatch.setattr(BorrowedTrajectory, "logps", unexpected)
    attempt, stats = _capture(vocabulary, "diag-fast", summary_only=False, audit=False, diagnostic=True)
    assert attempt.run is None and attempt.summary is None
    assert stats["live_frame_bytes"] == 0
    assert attempt.row["counts"] == {
        "substantive": stats["boundaries"] - 1,
        "trusted_successors": stats["steps"],
        "native_steps": stats["steps"],
        "native_forced_steps": stats["forced"],
    }


def test_summary_evidence_does_not_require_a_materializable_slot() -> None:
    slot = SimpleNamespace(
        run_id="run", seed="summary", character="SILENT", ascension=3, wall_ms=1, failure=None,
        substantive=4, native_steps=7, native_forced_steps=3, slot=0, attempt=0,
        victory=True, outcome_source="native", cleared_act3_first_boss=True,
        floors=(10, 12, 14), bosses=(1, 1, 1),
    )

    def materialize():
        return native_steps.materialize_completed_slot(
            slot, engine=Mock(spec=NativeRollout, number=2), policy_id="test", privileged=False,
            audit=False, diagnostic=False, summary_only=True, scene_depth=5,
        )

    assert materialize().summary == native_steps.EvaluationRun(
        "run", ArchiveOutcome("victory", "native", cleared_act3_first_boss=True),
        NativeMilestones(slot.floors, slot.bosses), 3,
    )
    slot.substantive = 0
    empty = materialize()
    assert empty.summary is None and empty.row["failure"] == "empty_trajectory"
    slot.failure = "budget"
    failed = materialize()
    assert failed.summary is None and failed.row["failure"] == failed.row["stop"] == "budget"


@pytest.mark.parametrize(("record", "audit"), [(True, False), (False, True), (False, False)])
def test_only_summary_slots_accept_ordinal_without_probability(
    vocabulary: RecipeVocabulary, record: bool, audit: bool,
) -> None:
    engine = NativeRollout.new_batched(
        vocabulary.message, [("Silent", "ordinal-check", 0, "run", 0, 101, record, audit)],
        workers=1, capacity=1, privileged=False, max_steps=1, timeout_ms=5000, retries=0,
    )
    try:
        batch, _, _ = engine.take_batch(1, 1, 65536, 0)
        assert batch is not None
        with pytest.raises(EngineError, match="Invalid behavior probability"):
            engine.submit_batch(batch.slots, [0], [float("nan")])
        if record or audit:
            with pytest.raises(EngineError, match="Invalid behavior probability"):
                engine.submit_batch(batch.slots, [0], None)
            engine.submit_batch(batch.slots, [0], [-0.5])
        else:
            with pytest.raises(EngineError, match="Invalid native action"):
                engine.submit_batch(batch.slots, [-1], None)
            engine.submit_batch(batch.slots, [0], None)
    finally:
        engine.close()


def test_summary_retry_drops_history_but_keeps_borrowed_arrays(vocabulary: RecipeVocabulary) -> None:
    engine = NativeRollout.new_batched(
        vocabulary.message, [("Silent", "summary-retry", 0, "run", 0, 101, False, False)],
        workers=1, capacity=1, privileged=False, max_steps=2, timeout_ms=5000, retries=1,
    )
    try:
        first, _, _ = engine.take_batch(1, 1, 65536, 0)
        assert first is not None
        indices = first.to_eager_inputs()[0][7].column(1)
        saved = indices.tolist()
        engine.submit_batch(first.slots, [0], [0.0], ["retry"])
        del first
        for position in range(2):
            batch, ended, _ = engine.take_batch(1, 1, 65536, 0)
            assert batch is not None and not ended
            assert batch.reset_flags == [position == 0]
            assert batch.to_eager_inputs()[0][9] is None
            engine.submit_batch(batch.slots, [0], [-0.5])
        batch, (failed,), done = engine.take_batch(1, 1, 65536, 0)
        assert batch is None and done
        assert failed.failure == "budget" and failed.retry_reason == "retry"
        assert failed.trajectory is None and failed.step_count == 0
    finally:
        engine.close()
    del engine
    assert saved and indices.tolist() == saved and not indices.flags.writeable


def test_rejected_native_charge_returns_slot_failure(
    vocabulary: RecipeVocabulary, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("autospire.engine.rollout.rust_frame_budget_bytes", lambda: 1)
    engine = NativeRollout.new_batched(
        vocabulary.message, [("Silent", "quota", 0, "run", 0, 101, False, False)],
        workers=1, capacity=1, privileged=False, max_steps=2, timeout_ms=5000, retries=0,
    )
    try:
        batch, (failed,), done = engine.take_batch(1, 1, 65536, 0)
        assert batch is None and done
        assert "Native frame budget exhausted" in failed.failure
        assert failed.trajectory is None and engine.stats()["live_frame_bytes"] == 0
    finally:
        engine.close()

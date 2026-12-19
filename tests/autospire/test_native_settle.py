"""Bit-for-bit equivalence tests between PyO3 native_settle and Python RecipeStep."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from autospire.engine.native_rollout import NativeRollout
from autospire.engine.native_scene import NativePairs, _IntSeq
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.rollouts.recipe_collection import _Ledger


def _installed_vocabulary() -> RecipeVocabulary:
    root = Path(__file__).resolve().parents[2]
    fork = root / "vendor" / "spire-sim"
    lib_path = fork / "target" / "campaign" / "release" / _library_filename()
    lib = _load_rust_library(str(lib_path))
    vocab = InstalledVocabulary.load(lib, root, fork)
    return RecipeVocabulary(vocab, vocab.plan.table_size)


def test_native_ledger_borrows_continuity_without_iterating_and_matches_audit() -> None:
    vocab = _installed_vocabulary()
    assert isinstance(vocab.message, InstalledVocabulary)
    rollout = NativeRollout(
        vocab.message, [("Ironclad", "batch009-1212-fixed", 0)], workers=1, capacity=1,
        privileged=False, timeout_ms=5000, max_steps=3,
    )
    try:
        opening, = rollout.take(1, wait_for_first=True)
        before = opening.decision()
        initial = opening.successor()
        rollout.submit([opening], [(0, -0.5)])
        root, = rollout.take(1, wait_for_first=True)
        receipt = root.successor()
        after, proof = receipt._bind(vocab, before)
        assert proof is not None and isinstance(proof.pairs, NativePairs)
        compact = _Ledger(before, native_opening=initial)
        with patch.object(NativePairs, "__iter__", side_effect=AssertionError):
            compact.commit(after, receipt, proof, (0, -0.5), 1, None)
        audit = _Ledger(before, audit=True, native_opening=initial)
        audit.commit(after, receipt, proof, (0, -0.5), 1, None)
        audit.audit_behavior()
    finally:
        rollout.close()
    step, = compact.steps
    reference, = audit.steps
    assert step.planning == reference.planning and step.history_record == reference.history_record
    assert step.after_scene == reference.after_scene and step.target_encoding == reference.target_encoding
    for actual, expected, source in (
        (step.targets.before_rows, reference.targets.before_rows, proof.pairs.first),
        (step.targets.target_rows, reference.targets.target_rows, proof.pairs.second),
    ):
        assert isinstance(actual, _IntSeq) and isinstance(expected, tuple)
        assert actual == expected and np.shares_memory(actual.array, source)
        assert not actual.array.flags.writeable
    # Unlike borrowed continuity, the visible row getters return independent arrays.
    for actual, expected in (
        (step.visible_before_rows, reference.visible_before_rows),
        (step.visible_target_rows, reference.visible_target_rows),
        (step.visible_removed_rows, reference.visible_removed_rows),
    ):
        assert isinstance(actual, _IntSeq) and isinstance(expected, _IntSeq)
        assert actual == expected and not np.shares_memory(actual.array, expected.array)
    assert after.entities.parts[0].row_count == after.entities.row_count


def test_native_settle_matches_python_reference_bit_for_bit() -> None:
    vocab = _installed_vocabulary()
    assert isinstance(vocab.message, InstalledVocabulary)
    rollout = NativeRollout(
        vocab.message,
        [("CHARACTER.IRONCLAD", "SETTLE-EQ-1", 0), ("CHARACTER.IRONCLAD", "SETTLE-EQ-2", 0)],
        workers=2,
        privileged=False,
        timeout_ms=5000,
        max_steps=40,
        retries=0,
        capacity=2,
    )
    compared = 0
    try:
        # Exercise dynamic backpressure permit throttling and expansion mid-rollout.
        rollout.set_active_workers(1)
        prev_by_slot: dict[int, DecisionRecipes] = {}
        while compared < 20 and not rollout.done:
            batch = rollout.take(2, 1000, wait_for_first=True)
            if not batch:
                break
            if compared == 5:
                rollout.set_active_workers(2)
            active = []
            feedback = []
            for root in batch:
                if root.failure is not None:
                    continue
                receipt = root.successor()
                if root.position == 0:
                    decision, _ = receipt._bind(vocab, None)
                    prev_by_slot[root.slot] = decision
                else:
                    before = prev_by_slot[root.slot]
                    after, continuity = receipt._bind(vocab, before)
                    pairs = continuity.pairs if continuity is not None else ()
                    removed = continuity.removed_rows if continuity is not None else ()
                    native_targets = RecipeTargets(
                        tuple(i for i, _ in pairs), after.entities, tuple(j for _, j in pairs), removed,
                        _from_native=True,
                    )
                    ref_targets = RecipeTargets(
                        tuple(i for i, _ in pairs), after.entities, tuple(j for _, j in pairs), removed,
                        _from_native=False,
                    )
                    with patch("autospire.representation.recipe_steps.planning_record", side_effect=AssertionError):
                        fused = RecipeStep(before, 0, native_targets, after=after, character="IRONCLAD")
                    ref = RecipeStep(before, 0, ref_targets, after=after, character="IRONCLAD")

                    assert fused.after_scene.row_count == ref.after_scene.row_count
                    assert fused.after_scene.retained == ref.after_scene.retained
                    assert fused.after_scene.positions == ref.after_scene.positions
                    assert fused.after_scene.action_rows == ref.after_scene.action_rows
                    assert fused.visible_before_rows == ref.visible_before_rows
                    assert fused.visible_target_rows == ref.visible_target_rows
                    assert fused.visible_removed_rows == ref.visible_removed_rows
                    assert (fused.target_encoding is None) == (ref.target_encoding is None)
                    if fused.target_encoding is not None and ref.target_encoding is not None:
                        assert fused.target_encoding.row_count == ref.target_encoding.row_count
                        assert fused.target_encoding.input_rows == ref.target_encoding.input_rows
                        assert fused.target_encoding.output_rows == ref.target_encoding.output_rows
                        assert fused.target_encoding.message_count == ref.target_encoding.message_count
                    assert (fused.target_recipes is None) == (ref.target_recipes is None)
                    if fused.target_recipes is not None and ref.target_recipes is not None:
                        assert fused.target_recipes.row_count == ref.target_recipes.row_count
                        assert np.array_equal(fused.target_recipes.parts[0].offsets, ref.target_recipes.parts[0].offsets)
                        assert np.array_equal(fused.target_recipes.parts[0].indices, ref.target_recipes.parts[0].indices)
                    assert fused.observed == ref.observed
                    assert fused.history_record == ref.history_record
                    assert fused.planning == ref.planning
                    assert fused.history_csr is not None and ref.history_csr is not None
                    assert np.array_equal(fused.history_csr.offsets, ref.history_csr.offsets)
                    assert np.array_equal(fused.history_csr.indices, ref.history_csr.indices)
                    if fused.history_csr.coefficients is None:
                        assert ref.history_csr.coefficients is None
                    else:
                        assert ref.history_csr.coefficients is not None
                        np.testing.assert_array_equal(fused.history_csr.coefficients, ref.history_csr.coefficients)

                    prev_by_slot[root.slot] = after
                    compared += 1
                if not root.view.outcome:
                    active.append(root)
                    feedback.append((0, -0.5))
            if active:
                rollout.submit(active, feedback)
        assert compared >= 10
    finally:
        rollout.close()

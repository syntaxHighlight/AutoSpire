"""Field-level parity for legal, settled and history columns on real frame boundaries."""

import asyncio
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_native_scene import check_native_scene

from autospire.engine import RunTarget
from autospire.engine.native_frame import BorrowedFrame
from autospire.engine.rust_session import RustEngineSession, _library_filename, _load_rust_library
from autospire.engine.session import EngineOptions
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.recipes import DecisionRecipes, RecipeRoutes, RecipeRows, RecipeVocabulary
from autospire.representation.packing import prepare_decision, prepare_recipe_batch, settled_action
from autospire.representation.recipe_steps import (
    ActionRoutes,
    PreparedRecipeDecision,
    RecipeSelection,
    RecipeStep,
    RecipeTargets,
    bind_choice_prefixes,
)
from autospire.representation.symbols import CATEGORIES, OPERATIONS, ROLES, validate_symbols

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"


def _prepared(decision: DecisionRecipes) -> PreparedRecipeDecision:
    return prepare_decision(
        decision, operation_ids=validate_symbols(OPERATIONS), role_ids=validate_symbols(ROLES),
        category_ids=validate_symbols(CATEGORIES),
    )


def _routes(actual: ActionRoutes, reference: ActionRoutes) -> None:
    assert isinstance(actual.operations, np.ndarray) and not actual.operations.flags.writeable
    np.testing.assert_array_equal(actual.operations, reference.operations)
    for name in ("row", "scalar", "category", "position", "preview"):
        for column in ("owners", "roles", "values"):
            actual_column = getattr(getattr(actual, name), column)
            expected_column = getattr(getattr(reference, name), column)
            np.testing.assert_array_equal(actual_column, expected_column, err_msg=f"{name}.{column}")


def _check_step(
    decision: DecisionRecipes, after: DecisionRecipes, targets: RecipeTargets, selection: RecipeSelection,
) -> RecipeStep:
    prepared = _prepared(decision)
    reference = _prepared(replace(decision, native_frame=None))
    _routes(prepared.actions, reference.actions)
    _routes(settled_action(prepared, 0), settled_action(reference, 0))
    step = RecipeStep(decision, 0, selection, targets, prepared, after=after)
    other = RecipeStep(
        reference.decision, 0, selection, targets, reference, after=replace(after, native_frame=None, native_observed=None),
    )
    assert step.history == other.history
    assert step.observed == other.observed
    assert isinstance(step.history_before, RecipeRows) and isinstance(step.history_after, RecipeRows)
    assert np.shares_memory(step.history_before.offsets, step.history_after.offsets)
    full = step.history_csr
    assert full is not None and other.history_csr is None and full.coefficients is not None
    assert full.row_count == step.history_before.row_count + step.history_after.row_count
    assert full.indices.ctypes.data == full.offsets.ctypes.data + full.offsets.nbytes
    assert full.coefficients.ctypes.data == full.indices.ctypes.data + full.indices.nbytes
    for actual, expected in ((step.history_before, other.history_before), (step.history_after, other.history_after)):
        assert not actual.offsets.flags.writeable and not actual.indices.flags.writeable
        packed = prepare_recipe_batch((expected,))
        assert actual.row_count == packed.row_count
        np.testing.assert_array_equal(actual.offsets - actual.offsets[0], packed.offsets)
        np.testing.assert_array_equal(actual.indices, packed.indices)
        assert actual.coefficients is not None and not actual.coefficients.flags.writeable
        if packed.coefficients is None:
            assert not actual.coefficients.size
        else:
            np.testing.assert_array_equal(actual.coefficients.view(np.uint32), packed.coefficients.view(np.uint32))
    return step


def _ordered_prefix(decision: DecisionRecipes, after: DecisionRecipes, targets: RecipeTargets) -> None:
    # Exercise an ordered two-pick domain on the same real columns without replaying a game.
    assert decision.routes is not None and decision.routes.choice is not None
    choice = decision.routes.choice
    assert len(choice.rows) >= 2
    frame = decision.native_frame
    assert frame is not None
    # Also exercise arena ownership, borrowing the standalone frame as the lifetime anchor.
    root = replace(
        decision, routes=RecipeRoutes((), replace(choice, minimum=2, maximum=2)),
        native_frame=BorrowedFrame(frame._lib, frame.view, frame),
    )
    prefixes = bind_choice_prefixes((1, 0), ((0, 1), (0,), ("submit",)))
    step = replace(_check_step(root, after, targets, (1, 0)), choice_prefixes=prefixes)
    assert step.history.ordered and step.history.picks == 2
    assert step.choice_prefixes[-1][0] == (1, 0)


def test_native_scene_routes_and_history_six_characters() -> None:
    library = FORK / "target" / "campaign" / "release" / _library_filename()
    if not library.is_file():
        pytest.skip("compiled libspire_native not present")

    async def exercise() -> None:
        installed = InstalledVocabulary.load(_load_rust_library(str(library)), ROOT, FORK)
        vocabulary = RecipeVocabulary(installed, installed.plan.table_size)
        seen = set()
        async with await RustEngineSession.launch(EngineOptions(repository=ROOT, fork=FORK)) as session:
            await session.install_recipe_vocabulary(installed)
            for character in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"):
                seed = "batch009-1212-fixed" if character == "Ironclad" else f"native-routes-{character}"
                start = await session.start_recipe_run(seed, target=RunTarget(character, 0))
                assert not isinstance(start.body, dict)
                decision, = start.body.bind(vocabulary)
                for _ in range(9):
                    check_native_scene(decision)
                    assert decision.routes is not None
                    seen.add("combat" if "combat" in dict(decision.sections) else "noncombat")
                    if any(a.operation == "travel" for a in decision.routes.actions):
                        seen.add("travel")
                    picks = None
                    if decision.routes.choice is not None:
                        prefix, _ = await session.publish_recipe_prefix(decision, 0, ())
                        while "submit" not in prefix.legal or (not prefix.selection and 0 in prefix.legal):
                            pick = prefix.legal[0]
                            assert isinstance(pick, int)
                            prefix, _ = await session.publish_recipe_prefix(decision, 0, prefix.selection, pick)
                        picks = prefix.selection
                    reply = (await session.send_recipe_action(decision.revision, 0, picks)).body
                    assert not isinstance(reply, dict)
                    ((after, proof),) = reply.bind_with_continuity(vocabulary, decision)
                    assert proof is not None
                    targets = RecipeTargets(
                        tuple(a for a, _ in proof.pairs), after.entities, tuple(b for _, b in proof.pairs), proof.removed_rows,
                    )
                    _check_step(decision, after, targets, picks)
                    if picks and decision.routes.choice is not None and len(decision.routes.choice.rows) >= 2:
                        _ordered_prefix(decision, after, targets)
                        seen.add("prefix")
                    if reply.successors[0].native_forced_steps:
                        seen.add("forced")
                    if reply.successors[0].victory is not None:
                        break
                    decision = after
        assert seen == {"combat", "noncombat", "travel", "forced", "prefix"}

    asyncio.run(exercise())

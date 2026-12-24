"""Field-level parity for legal action routes on real frame boundaries."""

import asyncio
from pathlib import Path

import numpy as np
import pytest
from test_native_scene import check_native_scene

from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.recipes import DecisionRecipes
from autospire.representation.packing import prepare_decision
from autospire.representation.recipe_steps import (
    ActionRoutes,
    PreparedRecipeDecision,
    RecipeStep,
    RecipeTargets,
)
from autospire.representation.scene_schema import OPERATIONS, ROLES, validate_symbols

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"


def _prepared(decision: DecisionRecipes) -> PreparedRecipeDecision:
    return prepare_decision(decision, operation_ids=validate_symbols(OPERATIONS), role_ids=validate_symbols(ROLES))


def _check_routes(actual: ActionRoutes) -> None:
    assert isinstance(actual.operations, np.ndarray) and not actual.operations.flags.writeable


def _check_step(
    decision: DecisionRecipes, after: DecisionRecipes, targets: RecipeTargets,
) -> RecipeStep:
    prepared = _prepared(decision)
    _check_routes(prepared.actions)
    return RecipeStep(decision, 0, targets, prepared, after=after)


def test_native_scene_routes_six_characters() -> None:
    if not default_extension_path(FORK).is_file():
        pytest.skip("compiled _spire_native extension not present")

    async def exercise() -> None:
        installed = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
        seen = set()
        for character in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"):
            seed = "batch009-1212-fixed" if character == "Ironclad" else f"native-routes-{character}"
            rollout = NativeRollout(
                installed, [(f"CHARACTER.{character.upper()}", seed, 0)],
                workers=1, capacity=1, privileged=False, max_steps=10, timeout_ms=30_000, retries=0,
            )
            try:
                (root,) = rollout.take(1, wait_for_first=True)
                decision = root.decision()
                for _ in range(9):
                    check_native_scene(decision)
                    assert decision.routes is not None
                    seen.add("combat" if "combat" in dict(decision.sections) else "noncombat")
                    if any(a.operation == "travel" for a in decision.routes.actions):
                        seen.add("travel")
                    rollout.submit([root], [(0, 0.0)])
                    (root,) = rollout.take(1, wait_for_first=True)
                    if root.failure is not None:
                        break
                    after = root.decision()
                    assert after.native_frame is not None
                    proof = after.native_frame.continuity(decision.revision, after.revision)
                    targets = RecipeTargets(
                        tuple(a for a, _ in proof.pairs), after.entities, tuple(b for _, b in proof.pairs), proof.removed_rows,
                        _from_native=True,
                    )
                    step = _check_step(decision, after, targets)
                    if step.action.operation == "select_one":
                        seen.add("select_one")
                    if root.view.forced_steps:
                        seen.add("forced")
                    if root.view.outcome:
                        break
                    decision = after
            finally:
                rollout.close()
        assert seen == {"combat", "noncombat", "travel", "forced", "select_one"}

    asyncio.run(exercise())

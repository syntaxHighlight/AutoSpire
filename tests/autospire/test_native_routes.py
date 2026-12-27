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
        characters = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")
        seen: set[str] = set()
        steps_by_char: dict[str, int] = dict.fromkeys(characters, 0)
        combat_by_char: dict[str, int] = dict.fromkeys(characters, 0)
        end_reason_by_char: dict[str, str] = {}
        for character in characters:
            seed = "batch009-1212-fixed" if character == "Ironclad" else f"native-routes-{character}"
            rollout = NativeRollout(
                installed, [(f"CHARACTER.{character.upper()}", seed, 0)],
                workers=1, capacity=1, privileged=False, max_steps=10, timeout_ms=30_000, retries=0,
            )
            try:
                roots = rollout.take(1, wait_for_first=True)
                assert len(roots) == 1, f"{character}: initial take() returned empty batch"
                (root,) = roots
                assert root.failure is None, f"{character}: initial failure {root.failure!r}"
                assert not root.view.outcome, f"{character}: ended immediately before any decision"
                decision = root.decision()
                for _ in range(9):
                    check_native_scene(decision)
                    assert decision.routes is not None and len(decision.routes.actions) > 0
                    in_combat = "combat" in dict(decision.sections)
                    assert decision.native_frame is not None
                    sk = decision.native_frame.scene_kind
                    assert sk in (0, 1, 2, 3)
                    seen.add("combat" if in_combat else "noncombat")
                    if in_combat:
                        assert sk == 0
                        combat_by_char[character] += 1
                        end_turns = [a for a in decision.routes.actions if a.operation == "end_turn"]
                        for et in end_turns:
                            et_roles = {op.role for op in et.operands if op.kind == "scalar"}
                            assert {
                                "incoming_total_damage",
                                "incoming_unblocked_hp_loss",
                                "hp_after_end_turn",
                                "lethal_if_end_turn",
                            } <= et_roles
                    if any(a.operation == "travel" for a in decision.routes.actions):
                        assert sk == 2
                        seen.add("travel")
                    rollout.submit([root], [(0, 0.0)])
                    roots = rollout.take(1, wait_for_first=True)
                    assert len(roots) == 1, f"{character}: take() returned empty batch after submit"
                    (root,) = roots
                    if root.failure is not None:
                        assert root.failure == "budget", f"{character}: unexpected failure {root.failure!r}"
                        end_reason_by_char[character] = "budget"
                        break
                    after = root.decision()
                    assert after.native_frame is not None
                    proof = after.native_frame.continuity(decision.revision, after.revision)
                    targets = RecipeTargets(
                        tuple(a for a, _ in proof.pairs), after.entities, tuple(b for _, b in proof.pairs), proof.removed_rows,
                        _from_native=True,
                    )
                    step = _check_step(decision, after, targets)
                    assert step.scene_kind == sk
                    steps_by_char[character] += 1
                    if step.action.operation == "select_one":
                        seen.add("select_one")
                    if root.view.forced_steps:
                        seen.add("forced")
                    if root.view.outcome:
                        end_reason_by_char[character] = "terminal"
                        break
                    decision = after
                else:
                    end_reason_by_char[character] = "step_limit"
            finally:
                rollout.close()

        for character in characters:
            assert steps_by_char[character] >= 1, f"{character} completed zero checked transitions"
            assert end_reason_by_char[character] in {"terminal", "budget", "step_limit"}, (
                character, end_reason_by_char[character],
            )
            assert combat_by_char[character] >= 1, f"{character} never entered a combat section"
        assert seen == {"combat", "noncombat", "travel", "forced", "select_one"}

    asyncio.run(exercise())

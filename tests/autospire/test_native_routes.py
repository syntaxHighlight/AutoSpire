"""Field-level parity for legal action routes on real frame boundaries."""

import asyncio
import json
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

_COMBAT_VAL_EDGES = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 28.0, 45.0, 75.0, 130.0, 250.0, 500.0)
_SMALL_COST_EDGES = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0)


def _vocab_ids(installed: InstalledVocabulary) -> dict[str, int]:
    return json.loads(installed.plan.payload)["ids"]


def _decode_two_hot(
    decision: DecisionRecipes,
    vocab_ids: dict[str, int],
    row: int,
    field: str,
    edges: tuple[float, ...],
) -> int:
    part = decision.entities.parts[0]
    lo = int(part.offsets[row])
    hi = int(part.offsets[row + 1])
    indices = part.indices[lo:hi].tolist()
    coeffs = part.coefficients[lo:hi].tolist() if part.coefficients is not None else [1.0] * (hi - lo)
    bin_ids = {vocab_ids[f"num:{field}:bin:{i}"]: edge for i, edge in enumerate(edges)}
    total = 0.0
    found = False
    for idx, coeff in zip(indices, coeffs, strict=True):
        edge = bin_ids.get(int(idx))
        if edge is not None:
            total += float(coeff) * edge
            found = True
    return round(total) if found else 0


def _action_scalars(action: object) -> dict[str, int]:
    return {op.role: int(op.value) for op in action.operands if op.kind == "scalar"}  # type: ignore[attr-defined]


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
        vocab_ids = _vocab_ids(installed)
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
                    # Cross-check deterministic preview scalars against the actual settled successor frame.
                    after_sections = dict(after.sections)
                    if in_combat and "combat" in after_sections and "selection" not in after_sections:
                        scalars = _action_scalars(step.action)
                        if step.action.operation == "end_turn" and "hp_after_end_turn" in scalars:
                            actual_hp = _decode_two_hot(after, vocab_ids, 0, "hp", _COMBAT_VAL_EDGES)
                            assert actual_hp == scalars["hp_after_end_turn"], (
                                f"{character} end_turn preview mismatch: predicted={scalars['hp_after_end_turn']} actual={actual_hp}"
                            )
                        elif step.action.operation == "play_card" and not root.view.forced_steps:
                            if "net_energy_delta" in scalars:
                                e_before = _decode_two_hot(decision, vocab_ids, 0, "energy", _SMALL_COST_EDGES)
                                e_after = _decode_two_hot(after, vocab_ids, 0, "energy", _SMALL_COST_EDGES)
                                assert e_after - e_before == scalars["net_energy_delta"], (
                                    f"{character} energy preview mismatch: before={e_before} after={e_after} delta={scalars['net_energy_delta']}"
                                )
                            if "player_hp_delta" in scalars:
                                hp_before = _decode_two_hot(decision, vocab_ids, 0, "hp", _COMBAT_VAL_EDGES)
                                hp_after = _decode_two_hot(after, vocab_ids, 0, "hp", _COMBAT_VAL_EDGES)
                                assert hp_after - hp_before == scalars["player_hp_delta"], (
                                    f"{character} hp preview mismatch: before={hp_before} after={hp_after} delta={scalars['player_hp_delta']}"
                                )
                            if "cards_drawn" in scalars:
                                h_before = dict(decision.sections).get("hand", 0)
                                h_after = after_sections.get("hand", 0)
                                assert h_after - (h_before - 1) == scalars["cards_drawn"], (
                                    f"{character} draw preview mismatch: before={h_before} after={h_after} drawn={scalars['cards_drawn']}"
                                )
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


def test_necrobinder_end_turn_preview_matches_settled_hp() -> None:
    """Reproduces #07: Necrobinder END_TURN preview must include Osty DieForYou absorption."""
    if not default_extension_path(FORK).is_file():
        pytest.skip("compiled _spire_native extension not present")

    installed = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    vocab_ids = _vocab_ids(installed)
    rollout = NativeRollout(
        installed,
        [("CHARACTER.NECROBINDER", "native-routes-Necrobinder", 0)],
        workers=1,
        capacity=1,
        privileged=False,
        max_steps=16,
        timeout_ms=30_000,
        retries=0,
    )
    checked_end_turns = 0
    saw_damage_absorbed = False
    try:
        (root,) = rollout.take(1, wait_for_first=True)
        assert root.failure is None
        decision = root.decision()
        for _ in range(15):
            assert decision.routes is not None and len(decision.routes.actions) > 0
            in_combat = "combat" in dict(decision.sections)
            end_idx = next(
                (i for i, a in enumerate(decision.routes.actions) if a.operation == "end_turn"),
                None,
            )
            chosen_idx = end_idx if end_idx is not None else 0
            chosen_action = decision.routes.actions[chosen_idx]
            hp_before = _decode_two_hot(decision, vocab_ids, 0, "hp", _COMBAT_VAL_EDGES)
            scalars = _action_scalars(chosen_action)

            rollout.submit([root], [(chosen_idx, 0.0)])
            (root,) = rollout.take(1, wait_for_first=True)
            if root.failure is not None or root.view.outcome:
                break
            after = root.decision()
            if in_combat and chosen_action.operation == "end_turn" and "combat" in dict(after.sections):
                assert {
                    "incoming_total_damage",
                    "incoming_unblocked_hp_loss",
                    "hp_after_end_turn",
                    "lethal_if_end_turn",
                } <= set(scalars)
                hp_after = _decode_two_hot(after, vocab_ids, 0, "hp", _COMBAT_VAL_EDGES)
                assert hp_after == scalars["hp_after_end_turn"], (
                    f"Necrobinder END_TURN mismatch: before={hp_before} "
                    f"incoming={scalars['incoming_total_damage']} "
                    f"predicted_hp={scalars['hp_after_end_turn']} actual_hp={hp_after}"
                )
                checked_end_turns += 1
                if scalars["incoming_total_damage"] > scalars["incoming_unblocked_hp_loss"]:
                    saw_damage_absorbed = True
                if checked_end_turns >= 3 and saw_damage_absorbed:
                    break
            decision = after
    finally:
        rollout.close()

    assert checked_end_turns >= 3, f"Expected >= 3 settled Necrobinder end_turn checks, got {checked_end_turns}"
    assert saw_damage_absorbed, "Expected Osty to absorb part of incoming Necrobinder damage"

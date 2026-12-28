"""Native Rust test-frame builders, loaded lazily so pure-Python test collection stays decoupled."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.recipes import (
        DecisionRecipes,
        RecipeAction,
        RecipeRelation,
        RecipeRowGroup,
    )
    from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep

_ROOT = Path(__file__).resolve().parents[2]
_FORK = _ROOT / "vendor" / "spire-sim"


@lru_cache(maxsize=1)
def _schema_maps() -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    from autospire.engine.training_vocabulary import SECTIONS
    from autospire.representation.scene_schema import OPERATIONS, RELATIONS, ROLES

    return (
        {name: i for i, name in enumerate(SECTIONS)},
        {name: i for i, name in enumerate(RELATIONS)},
        {name: i for i, name in enumerate(OPERATIONS)},
        {name: i for i, name in enumerate(ROLES)},
    )


@lru_cache(maxsize=1)
def test_vocab() -> InstalledVocabulary:
    from autospire.engine.native import load_native_extension
    from autospire.engine.training_vocabulary import InstalledVocabulary

    return InstalledVocabulary.load(load_native_extension(_FORK), _ROOT, _FORK)


def native_frame(
    entities: Sequence[Sequence[int]] | RecipeRowGroup = (),
    *,
    coefficients: Sequence[float] | None = None,
    sections: Sequence[tuple[str, int]] = (),
    relations: Sequence[RecipeRelation] = (),
    actions: Sequence[RecipeAction] = (),
    critic: Sequence[tuple[int, int, int]] | None = None,
    act: int = 0,
    floor: int = 0,
    outcome: int = 0,
    in_combat: int = 0,
    player_hp_fraction: float = -1.0,
) -> BorrowedFrame:
    """Build a real Rust PyFrame via `ext.make_test_frame` wrapped in `BorrowedFrame`."""
    from autospire.engine.native import load_native_extension
    from autospire.engine.native_frame import BorrowedFrame

    section_ids, relation_ids, operation_ids, role_ids = _schema_maps()
    vocab = test_vocab()
    ext = load_native_extension(_FORK)

    if hasattr(entities, "parts"):
        offsets_list: list[int] = [0]
        indices_list: list[int] = []
        coeffs_list: list[float] | None = None
        has_coeffs = any(p.coefficients is not None for p in entities.parts)  # type: ignore[union-attr]
        if has_coeffs:
            coeffs_list = []
        for part in entities.parts:  # type: ignore[union-attr]
            base = int(part.offsets[0])
            cur = offsets_list[-1]
            for end in part.offsets[1:].tolist():
                offsets_list.append(cur + int(end) - base)
            indices_list.extend(int(x) for x in part.indices.tolist())
            if coeffs_list is not None:
                if part.coefficients is not None:
                    coeffs_list.extend(float(x) for x in part.coefficients.tolist())
                else:
                    coeffs_list.extend([1.0] * int(part.indices.size))
        coeffs_arg = coeffs_list if coefficients is None else list(coefficients)
    else:
        offsets_list = [0]
        indices_list = []
        for row in entities:
            indices_list.extend(int(x) for x in row)
            offsets_list.append(len(indices_list))
        coeffs_arg = None if coefficients is None else [float(x) for x in coefficients]

    sec_arg = [(section_ids[name], int(count)) for name, count in sections]
    edges_arg = (
        [
            (int(e.source), int(e.target), relation_ids[e.kind], -1 if e.position is None else int(e.position))
            for e in relations
        ]
        if relations
        else None
    )
    ops_arg = [operation_ids[a.operation] for a in actions] if actions else None
    opnds_arg: list[tuple[int, int, int, int]] | None = None
    if actions:
        opnds_arg = []
        for owner, action in enumerate(actions):
            for arg in action.operands:
                kind = 0 if arg.kind == "row" else 1
                opnds_arg.append((owner, role_ids[arg.role], kind, int(arg.value)))

    raw = ext.make_test_frame(
        vocab._raw,
        sections=sec_arg,
        offsets=offsets_list,
        indices=indices_list,
        coefficients=coeffs_arg,
        edges=edges_arg,
        operations=ops_arg,
        operands=opnds_arg,
        critic=list(critic) if critic is not None else None,
        act=act,
        floor=floor,
        outcome=outcome,
        in_combat=in_combat,
        player_hp_fraction=player_hp_fraction,
    )
    return BorrowedFrame(raw, ext=ext)


def native_decision(
    revision: str = "r0",
    entities: Sequence[Sequence[int]] | RecipeRowGroup = (),
    *,
    coefficients: Sequence[float] | None = None,
    sections: Sequence[tuple[str, int]] = (),
    relations: Sequence[RecipeRelation] = (),
    actions: Sequence[RecipeAction] = (),
    critic: Sequence[tuple[int, int, int]] | None = None,
    act: int = 0,
    floor: int = 0,
    outcome: int = 0,
    in_combat: int = 0,
    player_hp_fraction: float = -1.0,
) -> DecisionRecipes:
    """Build a Rust-backed `DecisionRecipes` via `ext.make_test_frame`."""
    frame = native_frame(
        entities,
        coefficients=coefficients,
        sections=sections,
        relations=relations,
        actions=actions,
        critic=critic,
        act=act,
        floor=floor,
        outcome=outcome,
        in_combat=in_combat,
        player_hp_fraction=player_hp_fraction,
    )
    return frame.decision(revision)


def native_step(
    decision: DecisionRecipes,
    after: DecisionRecipes,
    command_ordinal: int = 0,
    *,
    prepared: PreparedRecipeDecision | None = None,
    character: str | None = None,
) -> RecipeStep:
    """Build a Rust-settled `RecipeStep` from two native `DecisionRecipes`."""
    from autospire.representation.recipe_steps import RecipeStep

    return RecipeStep(
        decision,
        command_ordinal,
        prepared,
        after=after,
        character=character,
    )

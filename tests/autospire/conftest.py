import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Thread, current_thread

import numpy as np
import pytest

from autospire import launcher
from autospire.engine.native import load_native_extension
from autospire.engine.rollout import BorrowedFrame
from autospire.engine.training_vocabulary import SECTIONS, InstalledVocabulary
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeRelation,
    RecipeRowGroup,
)
from autospire.representation.recipe_steps import (
    PreparedRecipeDecision,
    RecipeStep,
    RecipeTargets,
)
from autospire.representation.scene_schema import OPERATIONS, RELATIONS, ROLES

_ROOT = Path(__file__).resolve().parents[2]
_FORK = _ROOT / "vendor" / "spire-sim"
_SECTION_IDS = {name: i for i, name in enumerate(SECTIONS)}
_RELATION_IDS = {name: i for i, name in enumerate(RELATIONS)}
_OPERATION_IDS = {name: i for i, name in enumerate(OPERATIONS)}
_ROLE_IDS = {name: i for i, name in enumerate(ROLES)}


@lru_cache(maxsize=1)
def test_vocab() -> InstalledVocabulary:
    return InstalledVocabulary.load(load_native_extension(_FORK), _ROOT, _FORK)


@pytest.fixture(scope="session")
def installed_vocab() -> InstalledVocabulary:
    return test_vocab()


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
    previous: DecisionRecipes | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
    removed: Sequence[int] | None = None,
) -> BorrowedFrame:
    """Build a real Rust PyFrame via `ext.make_test_frame` wrapped in `BorrowedFrame`."""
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

    sec_arg = [(_SECTION_IDS[name], int(count)) for name, count in sections]
    edges_arg = (
        [
            (int(e.source), int(e.target), _RELATION_IDS[e.kind], -1 if e.position is None else int(e.position))
            for e in relations
        ]
        if relations
        else None
    )
    ops_arg = [_OPERATION_IDS[a.operation] for a in actions] if actions else None
    opnds_arg: list[tuple[int, int, int, int]] | None = None
    if actions:
        opnds_arg = []
        for owner, action in enumerate(actions):
            for arg in action.operands:
                kind = 0 if arg.kind == "row" else 1
                opnds_arg.append((owner, _ROLE_IDS[arg.role], kind, int(arg.value)))

    prev_raw = previous.native_frame._raw if previous is not None and previous.native_frame is not None else None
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
        previous=prev_raw,
        pairs=[(int(a), int(b)) for a, b in pairs] if pairs is not None else None,
        removed=[int(r) for r in removed] if removed is not None else None,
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
    previous: DecisionRecipes | None = None,
    pairs: Sequence[tuple[int, int]] | None = None,
    removed: Sequence[int] | None = None,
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
        previous=previous,
        pairs=pairs,
        removed=removed,
    )
    return frame.decision(revision, previous.revision if previous is not None else None)


def native_step(
    decision: DecisionRecipes,
    after: DecisionRecipes,
    command_ordinal: int = 0,
    *,
    prepared: PreparedRecipeDecision | None = None,
    character: str | None = None,
) -> RecipeStep:
    """Build a Rust-settled `RecipeStep` from two native `DecisionRecipes` (with `after` built with `previous=decision`)."""
    assert after.native_frame is not None
    cont = after.native_frame.continuity(decision.revision, after.revision)
    pairs = cont.pairs
    if hasattr(pairs, "first"):
        before_rows = pairs.first  # type: ignore[union-attr]
        target_rows = pairs.second  # type: ignore[union-attr]
    else:
        before_rows = np.asarray([a for a, _ in pairs], dtype=np.uint32)
        target_rows = np.asarray([b for _, b in pairs], dtype=np.uint32)
    targets = RecipeTargets(before_rows, after.entities, target_rows, cont.removed_rows, _from_native=True)
    return RecipeStep(
        decision,
        command_ordinal,
        targets,
        prepared,
        after=after,
        character=character,
    )


@pytest.fixture(autouse=True)
def _isolate_remote_storage_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> None:
    """Prevent a developer's real .env or shell R2 credentials from leaking into unit tests."""
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    for key in list(os.environ):
        if key.startswith("AUTOSPIRE_S3_"):
            monkeypatch.delenv(key, raising=False)

    load_dotenv = launcher.load_dotenv

    def load_test_dotenv(path: Path) -> None:
        if path.resolve().is_relative_to(tmp_path_factory.getbasetemp()):
            load_dotenv(path)

    monkeypatch.setattr(launcher, "load_dotenv", load_test_dotenv)


@pytest.fixture
def record_workers(monkeypatch: pytest.MonkeyPatch) -> Callable[[ThreadPoolExecutor], list[Thread]]:
    """Record the worker running each job submitted to a specific pool."""
    def record(executor: ThreadPoolExecutor) -> list[Thread]:
        workers: list[Thread] = []
        submit = executor.submit

        def tracked(work, /, *args, **kwargs):
            def run():
                workers.append(current_thread())
                return work(*args, **kwargs)

            return submit(run)

        monkeypatch.setattr(executor, "submit", tracked)
        return workers

    return record

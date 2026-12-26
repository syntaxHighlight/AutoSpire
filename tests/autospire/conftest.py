from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread, current_thread
from typing import TYPE_CHECKING

import pytest

from autospire import launcher

if TYPE_CHECKING:
    from autospire.engine.rollout import BorrowedFrame
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.recipes import (
        DecisionRecipes,
        RecipeAction,
        RecipeRelation,
        RecipeRowGroup,
    )
    from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep


def test_vocab() -> InstalledVocabulary:
    from tests.autospire._native_support import test_vocab as _test_vocab

    return _test_vocab()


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
    from tests.autospire._native_support import native_frame as _native_frame

    return _native_frame(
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
    from tests.autospire._native_support import native_decision as _native_decision

    return _native_decision(
        revision,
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


def native_step(
    decision: DecisionRecipes,
    after: DecisionRecipes,
    command_ordinal: int = 0,
    *,
    prepared: PreparedRecipeDecision | None = None,
    character: str | None = None,
) -> RecipeStep:
    from tests.autospire._native_support import native_step as _native_step

    return _native_step(decision, after, command_ordinal, prepared=prepared, character=character)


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

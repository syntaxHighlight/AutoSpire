"""Unit tests for Longest-Job-First (LJF) intra-round launch ordering."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from autospire.engine import EngineOptions
from autospire.rollouts import native_round
from autospire.rollouts.recipe_collection import (
    GroupPlan,
    GroupSlot,
    RecipeCollector,
    _Attempt,
)


def _plan(name: str, character: str, ascension: int, policy_id: str = "p:1") -> GroupPlan:
    start = SimpleNamespace(
        character=character,
        seed=f"SEED-{name}",
        ascension=ascension,
    )
    slots = (
        GroupSlot(group_slot=0, run_id=f"run-{name}-0", policy_seed=1),
        GroupSlot(group_slot=1, run_id=f"run-{name}-1", policy_seed=2),
    )
    return GroupPlan(policy_id=policy_id, start=start, slots=slots)


def test_collect_recipe_round_launches_longest_openings_first_while_preserving_group_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    launched: list[str] = []

    async def fake_capture(plans, vocabulary, actor, **kwargs):
        launched.extend(p.start.seed for p in plans)
        results = {
            slot.run_id: (_Attempt({"run_id": slot.run_id, "stop": "budget", "counts": {"substantive": 10, "trusted_successors": 9}}), None)
            for p in plans
            for slot in p.slots
        }
        return results, {"jobs": len(results)}

    monkeypatch.setattr(native_round, "capture", fake_capture)

    collector = RecipeCollector(EngineOptions(fork=Path("vendor/spire-sim")), concurrency=4)
    catalog = SimpleNamespace(vocabulary_id="v1", plan=SimpleNamespace(table_size=10))
    monkeypatch.setattr(collector, "load_catalog", AsyncMock(return_value=catalog))
    vocab = SimpleNamespace(message=SimpleNamespace(vocabulary_id="v1"), table_size=10)

    plans = [
        (tmp_path / "group-1", _plan("g1", "CHARACTER.SILENT", 0)),
        (tmp_path / "group-2", _plan("g2", "CHARACTER.DEFECT", 0)),
        (tmp_path / "group-3", _plan("g3", "CHARACTER.IRONCLAD", 0)),
        (tmp_path / "group-4", _plan("g4", "CHARACTER.SILENT", 0)),
    ]
    priority = {
        ("CHARACTER.SILENT", 0): 120.0,
        ("CHARACTER.DEFECT", 0): 350.0,
        ("CHARACTER.IRONCLAD", 0): 240.0,
    }

    written: list[Path] = []
    result = asyncio.run(collector.collect_recipe_round(
        plans,
        vocabulary=vocab,  # type: ignore[arg-type]
        decision_budget=100,
        policy_id="p:1",
        actor=SimpleNamespace(),  # type: ignore[arg-type]
        write_summary=lambda path, manifest: written.append(path),
        opening_priority=priority,
    ))

    # Launch order is strictly descending by priority, with stable tie-breaking for g1/g4.
    assert launched == ["SEED-g2", "SEED-g3", "SEED-g1", "SEED-g4"]
    # Returned groups & summary paths preserve exact original round_plans order.
    assert [p.parent.name for p in written] == ["group-1", "group-2", "group-3", "group-4"]
    assert [g.reports[0].slot.run_id for g in result.groups] == ["run-g1-0", "run-g2-0", "run-g3-0", "run-g4-0"]

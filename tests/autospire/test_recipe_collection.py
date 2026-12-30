"""Settle sampled recipe actions in native execution order, including their forced suffix."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from autospire.engine import EffectiveStart, EngineOptions
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.recipes import RecipeAction, RecipeVocabulary
from autospire.representation.recipe_steps import forced_recipe_action
from autospire.rollouts import native_round, recipe_collection
from autospire.rollouts.qualification import GroupPlan, qualified_scores
from autospire.rollouts.recipe_collection import (
    CollectionError,
    RecipeCollector,
    RecipeEpisode,
    _Attempt,
    _report,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    LiveArchiveError,
    NativeMilestones,
    native_progress_score,
)
from tests.autospire.conftest import native_decision, native_step


def _empty_catalog(vocabulary_id: str = "TEST-VOCAB") -> InstalledVocabulary:
    stub = object.__new__(InstalledVocabulary)
    stub.plan = FrozenVocabulary(vocabulary_id, b"{}", 1, (), ())
    return stub


def _vocab(vocabulary_id: str = "VOCAB", table_size: int = 1) -> RecipeVocabulary:
    return RecipeVocabulary(_empty_catalog(vocabulary_id), table_size)


def test_collect_recipes_reports_finished_attempts_across_lanes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocabulary = _vocab("VOCAB")
    outcome = ArchiveOutcome("defeat", "run_ended_defeat")
    progress: list[int] = []

    async def fake_capture(plans, vocab, actor, *, on_attempt, retries, **kwargs):
        assert retries == 0 and kwargs["summary_only"] and not kwargs["privileged"]
        for idx, plan in enumerate(plans, 1):
            slot = plan.slots[0]
            run = recipe_collection.EvaluationRun(slot.run_id, outcome, NativeMilestones((idx, 0, 0), (0, 0, 0)), 0)
            row = {"run_id": slot.run_id, "seed": plan.start.seed, "stop": "terminal", "counts": {"substantive": 1}}
            on_attempt(_Attempt(row, summary=run))
        return {}, {}

    monkeypatch.setattr(RecipeCollector, "load_catalog", AsyncMock(return_value=vocabulary.message))
    monkeypatch.setattr(native_round, "capture", fake_capture)

    async def run() -> None:
        async with RecipeCollector(EngineOptions(tmp_path), concurrency=2) as collector:
            with pytest.raises(CollectionError):
                await collector.collect_recipes(
                    [(tmp_path / "invalid", None)], ["S1"], vocabulary=vocabulary, decision_budget=1,
                    policy_id="policy", choose=Mock(), rollout_concurrency=0,
                )
            panels = []
            await collector.collect_recipes(
                [(tmp_path / "eval", None)], ["S1", "S2", "S3"], vocabulary=vocabulary, decision_budget=5,
                policy_id="policy", choose=Mock(), on_run_finished=lambda _, count: progress.append(count),
                on_panel_finished=lambda _, result: panels.append(result),
            )
        assert progress == [1, 2, 3]
        evaluation, = panels
        assert len(evaluation.runs) == 3
        assert all(run is not None and run.outcome == outcome for run in evaluation.runs)

    asyncio.run(run())


def test_uniform_diagnostic_runs_smoke_without_native_archive_or_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocabulary = _vocab("VOCAB")

    async def fake_capture(plans, vocab, actor, *, retries, diagnostic, **kwargs):
        del vocab, kwargs
        assert retries == 0 and diagnostic is True
        assert isinstance(actor, native_round._UniformActor)
        results = {
            plan.slots[0].run_id: (
                _Attempt({"run_id": plan.slots[0].run_id, "seed": plan.start.seed, "stop": "terminal", "counts": {"substantive": 2}}),
                None,
            )
            for plan in plans
        }
        return results, {}

    monkeypatch.setattr(RecipeCollector, "load_catalog", AsyncMock(return_value=vocabulary.message))
    monkeypatch.setattr(native_round, "capture", fake_capture)
    manifest = asyncio.run(recipe_collection.collect_recipe_diagnostic(
        EngineOptions(tmp_path), output=tmp_path / "diag", seeds=["S1"], lanes=1, decision_budget=2,
    ))
    assert manifest["verified_training_eligible_runs"] == 1
    assert manifest["verified_training_eligible_decisions"] == 2
    assert (tmp_path / "diag" / "summary.json").is_file()


@pytest.mark.parametrize(("ascension", "final_floors", "bosses", "expected"), [
    (9, 15, 0, 95 / 115), (9, 15, 1, 1.0),
    (10, 16, 1, 117 / 137), (10, 16, 2, 1.0),
])
def test_diagnostic_progress_uses_ascension_boss_count(
    ascension: int, final_floors: int, bosses: int, expected: float,
) -> None:
    progress = NativeMilestones((16, 16, final_floors), (1, 1, bosses))
    assert native_progress_score(progress, ascension) == pytest.approx(expected)


@pytest.mark.parametrize(("ascension", "bosses"), [(9, 2), (10, 3)])
def test_duplicate_final_boss_progress_is_rejected(ascension: int, bosses: int) -> None:
    progress = NativeMilestones((16, 16, 16), (1, 1, bosses))
    with pytest.raises(LiveArchiveError, match="boss victories"):
        native_progress_score(progress, ascension)


def test_recipe_qualification_retains_partial_scores_in_original_slot_order() -> None:
    start = EffectiveStart("TEST", "CHARACTER.IRONCLAD", 10)
    plan = GroupPlan.create(start, policy_id="frozen", group_size=3, policy_seed=17)
    outcome = ArchiveOutcome("defeat", "run_ended_defeat")
    attempts = [
        _Attempt({"stop": "terminal"}, RecipeEpisode(
            plan.slots[0].run_id, (), (), ArchiveOutcome("victory", "native"), None, 10, plan.policy_id,
        )),
        _Attempt({"stop": "budget", "failure": "budget"}),
        _Attempt({"stop": "terminal"}, RecipeEpisode(
            plan.slots[2].run_id, (), (), outcome, NativeMilestones((16, 16, 15), (1, 1, 1)), 10, plan.policy_id,
        )),
    ]
    reports = tuple(_report(slot, attempt) for slot, attempt in zip(plan.slots, attempts, strict=True))
    assert qualified_scores(plan, reports) == (1.0, 0.0)
    assert reports[1].failure_code == "collection_failure" and reports[1].outcome is None
    # A truncated slot is excluded, while remaining qualified slots still qualify.
    assert qualified_scores(plan, (replace(reports[0], stop="budget"), *reports[1:])) == (0.0,)
    unavailable = replace(reports[0], score=None, failure_code="unknown_score")
    assert qualified_scores(plan, (unavailable, reports[1], replace(reports[2], stop="budget"))) is None
    with pytest.raises(LiveArchiveError, match="original group slot in order"):
        qualified_scores(plan, reports[::-1])
    with pytest.raises(LiveArchiveError, match="original group slot in order"):
        qualified_scores(plan, reports[:-1])


def test_round_aggregates_native_results_in_plan_order_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocabulary = _vocab()
    plans = [
        GroupPlan.create(
            EffectiveStart(seed, "CHARACTER.IRONCLAD", 0),
            policy_id="policy", group_size=3, policy_seed=42,
        )
        for seed in ("FIRST", "SECOND")
    ]
    output = tmp_path / "attempt-1"
    results = {}
    for plan in reversed(plans):
        for slot in reversed(plan.slots):
            failed = plan is plans[1] and slot.group_slot > 0
            row = {"run_id": slot.run_id, "stop": "budget" if failed else "terminal"}
            run = RecipeEpisode(
                slot.run_id, (), (), ArchiveOutcome("defeat", "run_ended_defeat"),
                NativeMilestones((slot.group_slot, 0, 0), (0, 0, 0)), 0, plan.policy_id,
            )
            if failed and slot.group_slot == 2:
                row.update(stop="terminal", failure="failed_verification")
            results[slot.run_id] = _Attempt(row, run), "budget" if failed else None
    capture = AsyncMock(return_value=(results, {"jobs": 12}))
    monkeypatch.setattr(native_round, "capture", capture)
    monkeypatch.setattr(RecipeCollector, "load_catalog", AsyncMock(return_value=vocabulary.message))

    async def collect() -> None:
        async with RecipeCollector(EngineOptions(tmp_path), concurrency=3) as collector:
            with pytest.raises(CollectionError, match="different vocabulary"):
                await collector.collect_recipe_round(
                    output, plans, vocabulary=_vocab("foreign"), decision_budget=1, policy_id="policy", actor=Mock(),
                )
            collection = await collector.collect_recipe_round(
                output, plans, vocabulary=vocabulary, decision_budget=1, policy_id="policy", actor=Mock(),
            )
        capture.assert_awaited_once()
        assert capture.await_args.args[0] == plans and capture.await_args.kwargs["capacity"] == 3
        assert collection.native_stats == {"jobs": 12}
        first, second = collection.groups
        assert first.scores == (0.0, 0.0, 0.0) and second.scores == (0.0,)
        assert list(output.iterdir()) == [output / "groups.json"]
        summaries = json.loads((output / "groups.json").read_bytes())["groups"]
        for plan, group, summary in zip(plans, collection.groups, summaries, strict=True):
            assert summary == group.manifest
            assert "wall_ms" not in summary and "batching" not in summary
            assert [lane["run_id"] for lane in summary["lanes"]] == [slot.run_id for slot in plan.slots]
            assert [row["run_id"] for row in summary["group"]["slots"]] == [slot.run_id for slot in plan.slots]
            assert summary["group"]["defeats"] == (3 if group is first else 1)
            assert summary["group"]["retry_reasons"] == ({} if group is first else {"budget": 2})
            assert summary["group"]["failures"] == ({} if group is first else {"collection_failure": 2})

    asyncio.run(collect())


def test_interrupted_round_preserves_finished_groups_at_original_indices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocabulary = _vocab()
    plans = [GroupPlan.create(EffectiveStart(seed, "CHARACTER.IRONCLAD", 0), policy_id="policy", group_size=2, policy_seed=42)
             for seed in ("FIRST", "SECOND")]

    async def interrupted(plans, *_args, completed, **kwargs):
        for slot in plans[1].slots:
            completed[slot.run_id] = _Attempt({"run_id": slot.run_id, "stop": "budget"}), "budget"
        raise asyncio.CancelledError

    monkeypatch.setattr(native_round, "capture", interrupted)
    monkeypatch.setattr(RecipeCollector, "load_catalog", AsyncMock(return_value=vocabulary.message))

    async def collect() -> None:
        async with RecipeCollector(EngineOptions(tmp_path), concurrency=2) as collector:
            with pytest.raises(asyncio.CancelledError):
                await collector.collect_recipe_round(
                    tmp_path, plans, vocabulary=vocabulary, decision_budget=3, policy_id="policy", actor=Mock(),
                )
            with pytest.raises(CollectionError, match="already exists"):
                await collector.collect_recipe_round(
                    tmp_path, plans, vocabulary=vocabulary, decision_budget=3, policy_id="policy", actor=Mock(),
                )

    asyncio.run(collect())
    first, second = json.loads((tmp_path / "groups.json").read_bytes())["groups"]
    assert first is None
    assert second["group"]["retry_reasons"] == {"budget": 2}
    assert [slot["run_id"] for slot in second["group"]["slots"]] == [slot.run_id for slot in plans[1].slots]


def test_single_candidate_is_forced_even_for_selection_operations() -> None:
    finish = RecipeAction("finish_selection", 0, ())
    forced = native_decision("forced", [[0]], actions=(finish,))
    forced_after = native_decision("forced_after", [[0]], actions=(finish,))
    assert forced_recipe_action(forced) == 0
    assert not native_step(forced, forced_after, 0).has_choice
    cancel = RecipeAction("cancel", 1, ())
    decision = native_decision("decision", [[0]], actions=(finish, cancel))
    decision_after = native_decision("decision_after", [[0]], actions=(finish,))
    assert forced_recipe_action(decision) is None
    assert native_step(decision, decision_after, 1).has_choice


def test_prepare_round_accepts_group_size_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocabulary = _vocab()
    monkeypatch.setattr(RecipeCollector, "load_catalog", AsyncMock(return_value=vocabulary.message))

    async def prepare() -> list[GroupPlan]:
        async with RecipeCollector(EngineOptions(tmp_path), concurrency=1) as collector:
            return await collector.prepare_round([("SEED1", None)], group_size=1, policy_id="policy:0", policy_seed=7)

    plans = asyncio.run(prepare())
    assert len(plans) == 1 and len(plans[0].slots) == 1

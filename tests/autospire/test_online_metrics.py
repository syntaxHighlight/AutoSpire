import asyncio
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from autospire.config import TrainingConfig, read_config
from autospire.engine import RunTarget
from autospire.json_types import JSONValue, load_json
from autospire.publication import NativeMilestones
from autospire.recipes import RecipeVocabulary
from autospire.rollouts.qualification import (
    GrpoGroupPlan,
    GrpoSlotReport,
    qualified_scores,
)
from autospire.rollouts.recipe_collection import (
    RecipeCollector,
    RecipeEpisode,
    RecipeEvaluation,
    RecipeGroupResult,
)
from autospire.rollouts.trajectory import ArchiveOutcome, LiveArchiveIdentity
from autospire.training.curriculum import CurriculumObservation


def _collection(
    seed: str, character: str, ascension: int,
    runs: list[tuple[str, NativeMilestones | None, str | None]],
) -> tuple[GrpoGroupPlan, RecipeGroupResult]:
    identity = LiveArchiveIdentity(
        seed, "b" * 64, "c" * 64, seed, character, ascension, "standard_unlocked", "en",
        {"source": "isolated_default"}, policy_id="policy",
    )
    plan = GrpoGroupPlan.create(identity, "a" * 64, group_size=len(runs), policy_seed=0)
    episodes = []
    reports = []
    for slot, (result, progress, failure_code) in zip(plan.slots, runs, strict=True):
        outcome = ArchiveOutcome(result, "native")
        episode = RecipeEpisode(slot.run_id, (), (), outcome, progress, ascension, plan.policy_id, plan.catalog_id)
        episodes.append(episode)
        reports.append(GrpoSlotReport(
            plan.plan_id, slot, "terminal", 1, 1, outcome, episode.score(plan.score_target), failure_code,
        ))
    return plan, RecipeGroupResult({}, tuple(reports), tuple(episodes), qualified_scores(plan, reports))


@pytest.mark.metal
def test_round_floor_metrics_weight_valid_runs_and_split_opening_ascensions(tmp_path: Path) -> None:
    from autospire.training.online import _round_objectives

    zero = NativeMilestones((0, 0, 0), (0, 0, 0))
    deep = NativeMilestones((16, 16, 14), (1, 1, 1))
    inputs = [
        _collection("ONE", "Ironclad", 1, [("death", zero, None), ("victory", deep, None)]),
        _collection("TWO", "Ironclad", 2, [("death", zero, None), ("victory", deep, "rejected")]),
        _collection("THREE", "Ironclad", 1, [
            ("death", NativeMilestones((7, 0, 0), (0, 0, 0)), None), ("death", None, "unknown_score"),
        ]),
        _collection("FOUR", "Silent", 1, [("death", None, "unknown_score"), ("death", None, "unknown_score")]),
    ]
    events: list[JSONValue] = []
    _, _, _, summary, observations = _round_objectives(
        [collection for _, collection in inputs], [(tmp_path / plan.start.seed, plan) for plan, _ in inputs],
        round_index=1, batching={}, emit=events.append, track_curriculum=True,
    )
    assert observations == [
        CurriculumObservation(RunTarget("Ironclad", 1), 1, 2, 23.0),
        CurriculumObservation(RunTarget("Ironclad", 2), 0, 1, 0.0),
        CurriculumObservation(RunTarget("Ironclad", 1), 0, 1, 7.0),
        CurriculumObservation(RunTarget("Silent", 1), 0, 0, None),
    ]
    assert [event["mean_floors_reached"] for event in events if isinstance(event, dict)] == [23.0, 0.0, 7.0, None]
    assert summary["mean_floors_reached"] == 13.25
    assert summary["max_floors_reached"] == 46
    assert summary["by_opening"] == [
        {"character": "Ironclad", "ascension": 1, "planned_runs": 4, "valid_runs": 3, "wins": 1,
         "act1_boss_wins": 1, "mean_floors_reached": 53 / 3, "max_floors_reached": 46},
        {"character": "Ironclad", "ascension": 2, "planned_runs": 2, "valid_runs": 1, "wins": 0,
         "act1_boss_wins": 0, "mean_floors_reached": 0.0, "max_floors_reached": 0},
        {"character": "Silent", "ascension": 1, "planned_runs": 2, "valid_runs": 0, "wins": 0,
         "act1_boss_wins": 0, "mean_floors_reached": None, "max_floors_reached": None},
    ]


@pytest.mark.metal
@pytest.mark.parametrize(
    "reached, stale_report", [(18, None), (None, None), (18, "policy_id"), (18, "target_ascension")],
)
def test_evaluation_floor_metrics_use_known_verified_runs_and_persist_receipt(
    tmp_path: Path, reached: int | None, stale_report: str | None,
) -> None:
    from autospire.mlx_model.recipe_runtime import RecipeActor
    from autospire.training.online import _evaluate_panel, _PolicyVersion

    configuration = TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "evaluation": {"everyRounds": 2, "seeds": ["EVAL01", "EVAL02", "EVAL03"]},
    })
    version = _PolicyVersion(2, 2, "policy", "catalog")
    progress = NativeMilestones((15, 3, 0), (1, 0, 0)) if reached is not None else None
    evaluation = RecipeEvaluation(
        {"lanes": [{"episodes": [{"seed": "EVAL01"}, {"seed": "EVAL02"}, {"seed": "EVAL03"}]}]},
        (
            RecipeEpisode("known", (), (), ArchiveOutcome("death", "native"), progress, 1, "policy", "catalog"),
            RecipeEpisode("unknown", (), (), ArchiveOutcome("victory", "native"), None, 1, "policy", "catalog"),
            None,
        ),
    )
    collector = Mock(spec=RecipeCollector)

    async def collect_recipes(directory: Path, _seeds: list[str], **_options: object) -> RecipeEvaluation:
        directory.mkdir()
        return evaluation

    collector.collect_recipes.side_effect = collect_recipes

    async def open_collector() -> RecipeCollector:
        return collector

    events: list[JSONValue] = []
    args = (tmp_path, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary), configuration,
            events.append, RunTarget("Ironclad", 1), open_collector)
    receipt = tmp_path / "evaluation/round-2-Ironclad/metrics.json"
    if stale_report is not None:
        stale = {
            "type": "rloo_evaluation", "round": 2, "status": "completed", "policy_id": "policy",
            "character": "Ironclad", "target_ascension": 1,
        }
        stale[stale_report] = "discarded-policy" if stale_report == "policy_id" else 0
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(stale))
    report = asyncio.run(_evaluate_panel(*args))
    assert report["verified_terminal_runs"] == 2
    assert report["wins"] == 1
    assert report["known_scores"] == int(reached is not None)
    assert report["mean_floors_reached"] == (float(reached) if reached is not None else None)
    assert report["max_floors_reached"] == reached
    if stale_report is not None:
        assert load_json(receipt.read_bytes()) == stale
        receipt = receipt.parent.with_name("round-2-Ironclad-capture-2") / "metrics.json"
    assert events[-1] == report == load_json(receipt.read_bytes())
    num_events = len(events)
    assert asyncio.run(_evaluate_panel(*args)) == report
    assert events[num_events:] == [{**report, "type": "rloo_evaluation_restored"}]
    collector.collect_recipes.assert_awaited_once()


@pytest.mark.metal
def test_evaluate_panel_validates_multi_lane_seed_multiset_and_rejects_mismatch(tmp_path: Path) -> None:
    from autospire.mlx_model.recipe_runtime import RecipeActor
    from autospire.training.online import _evaluate_panel, _PolicyVersion

    seeds = ["EVAL01", "EVAL02", "EVAL03", "EVAL04"]
    configuration = TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "evaluation": {"everyRounds": 2, "seeds": seeds},
    })
    version = _PolicyVersion(2, 2, "policy", "catalog")
    progress = NativeMilestones((10, 0, 0), (1, 0, 0))
    episodes = tuple(
        RecipeEpisode(f"run-{index}", (), (), ArchiveOutcome("victory" if index == 0 else "defeat", "native"),
                      progress, 0, "policy", "catalog")
        for index in range(len(seeds))
    )
    multi_lane = RecipeEvaluation(
        {
            "seeds": seeds,
            "lanes": [
                {"lane": 1, "episodes": [{"seed": "EVAL01"}, {"seed": "EVAL04"}]},
                {"lane": 2, "episodes": [{"seed": "EVAL02"}]},
                {"lane": 3, "episodes": [{"seed": "EVAL03"}]},
            ],
        },
        episodes,
    )
    collector = Mock(spec=RecipeCollector)

    async def collect_ok(directory: Path, _seeds: list[str], **_options: object) -> RecipeEvaluation:
        directory.mkdir()
        return multi_lane

    collector.collect_recipes.side_effect = collect_ok

    async def open_collector() -> RecipeCollector:
        return collector

    events: list[JSONValue] = []
    report = asyncio.run(_evaluate_panel(
        tmp_path, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary),
        configuration, events.append, None, open_collector,
    ))
    assert report["verified_terminal_runs"] == 4
    assert report["wins"] == 1

    bad_evaluations = (
        RecipeEvaluation(
            {"seeds": seeds, "lanes": [
                {"lane": 1, "episodes": [{"seed": "EVAL01"}, {"seed": "EVAL01"}]},
                {"lane": 2, "episodes": [{"seed": "EVAL03"}, {"seed": "EVAL04"}]},
            ]},
            episodes,
        ),
        RecipeEvaluation(
            {"seeds": ["EVAL04", "EVAL03", "EVAL02", "EVAL01"], "lanes": [
                {"lane": 1, "episodes": [{"seed": "EVAL01"}, {"seed": "EVAL02"}]},
                {"lane": 2, "episodes": [{"seed": "EVAL03"}, {"seed": "EVAL04"}]},
            ]},
            episodes,
        ),
        RecipeEvaluation(
            {"seeds": seeds, "lanes": [
                {"lane": 1, "episodes": [{"seed": "EVAL01"}, {"seed": "EVAL02"}]},
                {"lane": 2, "episodes": [{"seed": "EVAL03"}, {"seed": "EVAL04"}]},
            ]},
            episodes[:-1],
        ),
    )
    for index, bad in enumerate(bad_evaluations):
        bad_dir = tmp_path / f"bad-{index}"
        bad_dir.mkdir()

        async def collect_bad(
            directory: Path, _seeds: list[str], *, _bad: RecipeEvaluation = bad, **_options: object,
        ) -> RecipeEvaluation:
            directory.mkdir()
            return _bad

        collector.collect_recipes.side_effect = collect_bad
        with pytest.raises(ValueError, match="different seeds from the configured held-out seeds"):
            asyncio.run(_evaluate_panel(
                bad_dir, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary),
                configuration, events.append, None, open_collector,
            ))

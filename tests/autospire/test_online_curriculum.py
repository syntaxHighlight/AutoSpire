import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from autospire import public_decision_pb as wire
from autospire.config import TrainingConfig, read_config
from autospire.engine import RunTarget
from autospire.engine.catalog import DefinitionCatalog
from autospire.engine.session import EngineOptions
from autospire.json_types import JSONValue, load_json
from autospire.publication import NativeMilestones
from autospire.recipes import RecipeVocabulary
from autospire.rng import EXACT_RNG_MODE
from autospire.rollouts import recipe_collection
from autospire.rollouts.recipe_collection import (
    RecipeCollector,
    RecipeEpisode,
    _Attempt,
)
from autospire.rollouts.trajectory import ArchiveOutcome
from autospire.training.checkpoint import CheckpointMetadata
from autospire.training.curriculum import CurriculumObservation, CurriculumState


@pytest.mark.metal
@pytest.mark.parametrize("adaptive_roles", [False, True])
def test_resume_curriculum_recovers_observations_and_the_current_promotion(tmp_path: Path, adaptive_roles: bool) -> None:
    pytest.importorskip("mlx.core")
    from autospire.training import online

    configuration = TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "rolloutCharacters": ["Ironclad", "Silent"],
        "curriculum": {"promotionWinRate": 0.5, "consecutivePasses": 1,
                       "roleSampling": {"groupsPerWindow": 2} if adaptive_roles else None},
        "evaluation": {"everyRounds": 2, "seeds": ["EVAL01"]},
    })
    observed = CurriculumState.initial(configuration).observe([
        CurriculumObservation(RunTarget("CHARACTER.IRONCLAD", 0), 2, 8, 16.0),
        CurriculumObservation(RunTarget("CHARACTER.SILENT", 0), 0, 8, 7.0),
    ])
    evaluated = CheckpointMetadata(
        directory=tmp_path / "checkpoints" / "round-2", completed_rounds=2, experiment_id="experiment",
        policy_id="policy-2", optimizer_id="optimizer-2", catalog_id="catalog", model_configuration={},
        vocabulary={}, optimizer_configuration={}, weights_sha256="weights", optimizer_sha256="optimizer",
        optimizer_updates=2, curriculum_state=observed.to_json(),
    )
    assert online._resume_curriculum(tmp_path, evaluated, configuration) == (observed, 0)
    advanced = observed.advance({"Ironclad": (1, 1, 1), "Silent": (0, 1, 1)})
    record = online._curriculum_record(tmp_path, 2)
    record.parent.mkdir()
    online._write_json(record, {**online._curriculum_checkpoint(evaluated), "progress": advanced.progress_json()})

    resumed, round_number = online._resume_curriculum(tmp_path, evaluated, configuration)
    assert round_number == 2
    assert resumed == advanced
    assert resumed.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))
    with pytest.raises(ValueError, match="disagrees with the evaluated checkpoint"):
        online._resume_curriculum(tmp_path, replace(evaluated, policy_id="other-policy"), configuration)

    later = advanced.observe([CurriculumObservation(RunTarget("CHARACTER.IRONCLAD", 1), 3, 8, 13.0)])
    pending = replace(evaluated, completed_rounds=4, directory=evaluated.directory.with_name("round-4"),
                      curriculum_state=later.to_json())
    assert online._resume_curriculum(tmp_path, pending, configuration) == (later, 0)


@pytest.mark.metal
def test_evaluate_recipes_reuses_warm_exact_collector_and_runs_panels_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.recipe_runtime import RecipeActor
    from autospire.training.online import _evaluate_recipes, _PolicyVersion

    seeds = ["EVAL01", "EVAL02", "EVAL03", "EVAL04"]
    configuration = TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "rolloutConcurrency": 6,
        "rolloutBatchSize": 3,
        "rolloutCharacters": ["Ironclad", "Silent"],
        "evaluation": {"everyRounds": 2, "seeds": seeds},
    })
    version = _PolicyVersion(2, 2, "policy-2", "catalog")
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    targets = (RunTarget("Ironclad", 1), RunTarget("Silent", 2))

    active = 0
    peak_active = 0
    active_characters: set[str] = set()
    both_panels_overlap = False
    wave_ready = asyncio.Event()
    silent_done = asyncio.Event()
    silent_finished = 0
    ironclad_waiter_released = False

    class WarmCollector(RecipeCollector):
        def __init__(self) -> None:
            super().__init__(EngineOptions.from_config(configuration.engine), concurrency=6)
            self._catalog = DefinitionCatalog("catalog", {}, {})
            self.load_catalog_calls = 0

        async def load_catalog(self) -> DefinitionCatalog:
            self.load_catalog_calls += 1
            return await super().load_catalog()

        async def _capture_recipe(
            self, *, seed: str, run_id: str, policy_id: str, catalog_id: str,
            target: RunTarget | None = None, **kwargs: object,
        ) -> _Attempt:
            nonlocal active, peak_active, both_panels_overlap, silent_finished, ironclad_waiter_released
            assert target is not None
            active += 1
            peak_active = max(peak_active, active)
            active_characters.add(target.character)
            if active == 4:
                wave_ready.set()
            try:
                if target.character == "Ironclad" and seed == "EVAL01" and not ironclad_waiter_released:
                    # Hold one Ironclad run until Silent finishes to verify target order and concurrency sharing.
                    await asyncio.wait_for(wave_ready.wait(), timeout=2)
                    await asyncio.wait_for(silent_done.wait(), timeout=2)
                    ironclad_waiter_released = True
                else:
                    await asyncio.sleep(0.01)
                if len(active_characters) == 2:
                    both_panels_overlap = True
            finally:
                active -= 1
                if target.character == "Silent":
                    silent_finished += 1
                    if silent_finished == len(seeds):
                        silent_done.set()
            won = target.character == "Silent" and seed == "EVAL01"
            progress = NativeMilestones((10, 0, 0), (1, 0, 0)) if won else NativeMilestones((5, 0, 0), (0, 0, 0))
            outcome = ArchiveOutcome("victory" if won else "defeat", "native")
            episode = RecipeEpisode(run_id, (), (), outcome, progress, target.ascension, policy_id, catalog_id)
            return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    warm = WarmCollector()
    monkeypatch.setattr(
        recipe_collection, "RecipeCollector",
        Mock(side_effect=AssertionError("Warm exact collector should be reused without creating a cold pool")),
    )
    widths: list[int] = []
    producers: list[int] = []
    actor = Mock(spec=RecipeActor)
    actor.set_width.side_effect = widths.append
    actor.set_producers.side_effect = producers.append
    events: list[JSONValue] = []

    reports = asyncio.run(_evaluate_recipes(
        tmp_path, version, actor, vocabulary, configuration, events.append,
        targets=targets, collector=warm, concurrency=4,
    ))

    assert not warm._pool._closed
    assert peak_active == 4
    assert both_panels_overlap
    assert widths == [3]
    assert producers == [4, 3, 2, 1, 0]
    assert [report["character"] for report in reports] == ["Ironclad", "Silent"]
    assert [report["wins"] for report in reports] == [0, 1]
    assert [report["ascension"] for report in reports] == [1, 2]
    for target, report in zip(targets, reports, strict=True):
        panel_dir = tmp_path / "evaluation" / f"round-2-{target.character}"
        assert load_json((panel_dir / "metrics.json").read_bytes()) == report
        summary = load_json((panel_dir / "summary.json").read_bytes())
        assert isinstance(summary, dict)
        lanes = summary["lanes"]
        assert isinstance(lanes, list) and len(lanes) == 4
    started_chars = [e["character"] for e in events if isinstance(e, dict) and e["type"] == "rloo_evaluation_started"]
    assert set(started_chars) == {"Ironclad", "Silent"}
    for character in ("Ironclad", "Silent"):
        counts = [
            e["completed_runs"] for e in events
            if isinstance(e, dict) and e["type"] == "rloo_evaluation_progress" and e.get("character") == character
        ]
        assert counts == [1, 2, 3, 4]


@pytest.mark.metal
def test_evaluate_recipes_opens_concurrent_exact_collector_only_when_training_is_not_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("mlx.core")
    from autospire.mlx_model.recipe_runtime import RecipeActor
    from autospire.training.online import _evaluate_recipes, _PolicyVersion

    seeds = ["EVAL01", "EVAL02", "EVAL03"]
    configuration = TrainingConfig.from_json({
        **read_config(Path(__file__).with_name("fixtures") / "rloo.json"),
        "rolloutConcurrency": 6,
        "rolloutBatchSize": 4,
        "rolloutCharacters": ["Ironclad", "Silent"],
        "evaluation": {"everyRounds": 2, "seeds": seeds},
    })
    version = _PolicyVersion(2, 2, "policy-2", "catalog")
    vocabulary = RecipeVocabulary(wire.RecipeVocabulary(vocabulary_id="VOCAB"), 1)
    targets = (RunTarget("Ironclad", 0), RunTarget("Silent", 1))
    non_exact_options = EngineOptions.from_config(configuration.engine)
    object.__setattr__(non_exact_options, "rng_mode", "non_exact")
    training_collector = RecipeCollector(non_exact_options, concurrency=6)

    created: list[tuple[EngineOptions, int]] = []
    closed_count = 0

    class ColdCollector(RecipeCollector):
        def __init__(self, options: EngineOptions, concurrency: int, *, critic_inputs: bool = False) -> None:
            assert not critic_inputs
            created.append((options, concurrency))
            super().__init__(options, concurrency)
            self._catalog = DefinitionCatalog("catalog", {}, {})

        async def __aexit__(self, exc_type: object, error: object, traceback: object) -> None:
            nonlocal closed_count
            closed_count += 1
            await super().__aexit__(None, None, None)

        async def _capture_recipe(
            self, *, seed: str, run_id: str, policy_id: str, catalog_id: str,
            target: RunTarget | None = None, **kwargs: object,
        ) -> _Attempt:
            assert target is not None
            outcome = ArchiveOutcome("defeat", "native")
            episode = RecipeEpisode(
                run_id, (), (), outcome, NativeMilestones((3, 0, 0), (0, 0, 0)), target.ascension, policy_id, catalog_id,
            )
            return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    monkeypatch.setattr(recipe_collection, "RecipeCollector", ColdCollector)
    actor = Mock(spec=RecipeActor)
    events: list[JSONValue] = []
    reports = asyncio.run(_evaluate_recipes(
        tmp_path, version, actor, vocabulary, configuration, events.append,
        targets=targets, collector=training_collector, concurrency=3,
    ))

    assert len(created) == 1
    assert created[0][0].rng_mode == EXACT_RNG_MODE
    assert created[0][1] == 3
    assert closed_count == 1
    assert not training_collector._pool._closed
    assert [report["character"] for report in reports] == ["Ironclad", "Silent"]
    actor.set_width.assert_called_once_with(3)

    # Restoring all completed panels does not open any collector or touch the actor.
    actor.reset_mock()
    restored_events: list[JSONValue] = []
    restored = asyncio.run(_evaluate_recipes(
        tmp_path, version, actor, vocabulary, configuration, restored_events.append,
        targets=targets, collector=training_collector, concurrency=3,
    ))
    assert restored == reports
    assert len(created) == 1
    actor.set_width.assert_not_called()
    actor.set_producers.assert_not_called()
    assert [event["type"] for event in restored_events if isinstance(event, dict)] == [
        "rloo_evaluation_restored", "rloo_evaluation_restored",
    ]


"""Tests for online evaluation panels, warm collector reuse, receipts, and validation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from autospire.config import (
    TrainingConfig,
    read_config,
)
from autospire.engine import EngineOptions, RunTarget
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.recipes import RecipeVocabulary
from autospire.rollouts import recipe_collection
from autospire.rollouts.recipe_collection import (
    EvaluationRun,
    RecipeCollector,
    RecipeEpisode,
    RecipeEvaluation,
    _Attempt,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    NativeMilestones,
)
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.training.checkpoint import (
    CheckpointError,
)
from tests.autospire._online_helpers import (
    _DEFEAT,
    _EMPTY_CATALOG,
    _FIXTURE_RLOO,
    _VICTORY,
    _base_fields,
    _default_model_config,
    _events_of_type,
    _install_stub_collector,
)


@pytest.mark.parametrize("audit", [False, True])
def test_evaluate_recipes_reuses_warm_collector_runs_panels_concurrently_and_restores_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, audit: bool,
) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes

    seeds: list[JSONValue] = ["EVAL01", "EVAL02", "EVAL03", "EVAL04"]
    configuration = TrainingConfig.from_json({
        **read_config(_FIXTURE_RLOO),
        "rolloutConcurrency": 6,
        "rolloutBatchSize": 3,
        "rolloutCharacters": ["Ironclad", "Silent"],
        "evaluation": {"everyRounds": 2, "seeds": seeds},
    })
    version = PolicyVersion(2, 2, "session:2")
    vocabulary = RecipeVocabulary(_EMPTY_CATALOG, 1)
    targets = (RunTarget("Ironclad", 1), RunTarget("Silent", 2))

    from autospire.rollouts import native_round
    from autospire.rollouts.qualification import online_policy_seed

    capture_calls = 0
    completed = []

    async def capture(plans, vocab, actor, *, capacity, on_attempt, **opts):
        nonlocal capture_calls
        capture_calls += 1
        assert capacity == 4 and opts["summary_only"] and not opts["privileged"]
        assert opts["audit"] is audit
        assert opts["retries"] == 0
        assert [(plan.start.character, plan.start.seed) for plan in plans] == [
            (f"CHARACTER.{target.character.upper()}", seed) for target in targets for seed in seeds
        ]
        for index, plan in reversed(list(enumerate(plans))):
            slot, = plan.slots
            seed = plan.start.seed
            assert slot.policy_seed == online_policy_seed(configuration.training_seed, 1, index % len(seeds), seed, 0)
            won = plan.start.character == "CHARACTER.SILENT" and seed == "EVAL01"
            run = EvaluationRun(slot.run_id, _VICTORY if won else _DEFEAT, None, plan.start.ascension)
            row = {"run_id": slot.run_id, "seed": seed, "stop": "terminal"}
            on_attempt(_Attempt(row, summary=run))
            completed.append(slot.run_id)
            if len(completed) == len(seeds):
                assert (tmp_path / "evaluation/round-2-Silent-a2/metrics.json").exists()
                assert not (tmp_path / "evaluation/round-2-Ironclad-a1/metrics.json").exists()
        return {}, {}

    warm = RecipeCollector(EngineOptions.from_config(configuration.engine), concurrency=6)
    warm._catalog = _EMPTY_CATALOG
    monkeypatch.setattr(native_round, "capture", capture)
    monkeypatch.setattr(
        recipe_collection, "RecipeCollector",
        Mock(side_effect=AssertionError("Warm collector should be reused without creating a cold pool")),
    )
    actor = Mock(spec=RecipeActor)
    events: list[JSONValue] = []

    reports = asyncio.run(evaluate_recipes(
        tmp_path, version, actor, vocabulary, configuration, events.append,
        targets=targets, collector=warm, concurrency=4, debug_validation=audit,
    ))

    assert len(completed) == len(targets) * len(seeds)
    assert capture_calls == 1
    assert [report["character"] for report in reports] == ["Ironclad", "Silent"]
    assert [report["wins"] for report in reports] == [0, 1]
    assert [report["ascension"] for report in reports] == [1, 2]
    for target, report in zip(targets, reports, strict=True):
        panel_dir = tmp_path / "evaluation" / f"round-2-{target.character}-a{target.ascension}"
        assert load_json((panel_dir / "metrics.json").read_bytes()) == report
        summary = load_json((panel_dir / "summary.json").read_bytes())
        assert isinstance(summary, dict)
        lanes = summary["lanes"]
        assert [row["seed"] for lane in lanes for row in lane["episodes"]] == seeds
    started_chars = [e["character"] for e in _events_of_type(events, "rloo_evaluation_started")]
    assert set(started_chars) == {"Ironclad", "Silent"}
    for character in ("Ironclad", "Silent"):
        counts = [
            e["completed_runs"] for e in _events_of_type(events, "rloo_evaluation_progress")
            if e.get("character") == character
        ]
        assert counts == [1, 2, 3, 4]

    # Restoring all completed panels launches no new runs and emits restoration receipts.
    restored_events: list[JSONValue] = []
    restored = asyncio.run(evaluate_recipes(
        tmp_path, version, actor, vocabulary, configuration, restored_events.append,
        targets=targets, collector=warm, concurrency=4,
    ))
    assert restored == reports
    assert capture_calls == 1
    assert [event["type"] for event in restored_events if isinstance(event, dict)] == [
        "rloo_evaluation_restored", "rloo_evaluation_restored",
    ]


class _TrackingActor(RecipeActor):
    def __init__(self, width: int) -> None:
        self._width = width
        self._greedy = False
        self.width_history: list[int] = []
        self.greedy_history: list[bool] = []

    def set_width(self, width: int) -> None:
        self._width = width
        self.width_history.append(width)

    def set_greedy(self, greedy: bool) -> None:
        self._greedy = greedy
        self.greedy_history.append(greedy)


def test_evaluate_recipes_restores_actor_width_and_greedy(tmp_path: Path) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes

    configuration = TrainingConfig.from_json({
        **read_config(_FIXTURE_RLOO),
        "rolloutConcurrency": 6,
        "rolloutBatchSize": 3,
        "rolloutCharacters": ["Ironclad", "Silent"],
        "evaluation": {"everyRounds": 2, "seeds": ["EVAL01", "EVAL02"]},
    })
    version = PolicyVersion(2, 2, "session:2")
    vocabulary = RecipeVocabulary(_EMPTY_CATALOG, 1)
    targets = (RunTarget("Ironclad", 0), RunTarget("Silent", 0))

    class StubCollector(RecipeCollector):
        def __init__(self) -> None:
            super().__init__(EngineOptions.from_config(configuration.engine), concurrency=6)
            self._catalog = _EMPTY_CATALOG

        async def collect_recipes(
            self, panels, seeds, *, on_run_finished, on_panel_finished, **kwargs,
        ) -> None:
            for panel, (directory, target) in enumerate(panels):
                directory.mkdir()
                rows, runs = [], []
                for idx, seed in enumerate(seeds, 1):
                    rows.append({"seed": seed, "stop": "terminal"})
                    runs.append(EvaluationRun(f"stub-{idx}", _DEFEAT, None, target.ascension))
                    on_run_finished(panel, idx)
                on_panel_finished(panel, RecipeEvaluation({"lanes": [{"episodes": rows}]}, tuple(runs)))

    actor = _TrackingActor(width=32)
    reports = asyncio.run(evaluate_recipes(
        tmp_path, version, actor, vocabulary, configuration, lambda _event: None,
        targets=targets, collector=StubCollector(), concurrency=4,
    ))

    # Evaluation sets width and greedy, then restores caller's actor state.
    assert actor.width_history == [3, 32]
    assert actor.greedy_history == [True, False]
    assert actor.greedy is False
    assert actor.batch_width == 32
    assert all(report["greedy"] is True for report in reports)

    stochastic_cfg = TrainingConfig.from_json({
        **read_config(_FIXTURE_RLOO),
        "rolloutConcurrency": 6,
        "rolloutBatchSize": 3,
        "rolloutCharacters": ["Ironclad", "Silent"],
        "evaluation": {"everyRounds": 2, "greedy": False, "seeds": ["EVAL01", "EVAL02"]},
    })
    stochastic_dir = tmp_path / "stochastic"
    stochastic_dir.mkdir()
    stochastic_reports = asyncio.run(evaluate_recipes(
        stochastic_dir, version, actor, vocabulary, stochastic_cfg, lambda _event: None,
        targets=targets, collector=StubCollector(), concurrency=4,
    ))
    assert actor.greedy_history == [True, False, False, False]
    assert all(report["greedy"] is False for report in stochastic_reports)


@pytest.mark.parametrize("cancel", [False, True])
def test_partial_evaluation_restores_actor_and_only_retries_missing_character(tmp_path: Path, cancel: bool) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes

    configuration = TrainingConfig.from_json(_base_fields(
        rolloutCharacters=["Ironclad", "Silent"], evaluation={"everyRounds": 1, "seeds": ["eval01"]},
    ))
    actor = _TrackingActor(width=8)
    collector = Mock(spec=RecipeCollector, concurrency=2)
    finished = asyncio.Event()
    calls: list[str] = []

    def emit(event: JSONValue) -> None:
        if isinstance(event, dict) and event.get("type") == "rloo_evaluation" and event["character"] == "Ironclad":
            finished.set()

    async def collect(panels, seeds, *, on_panel_finished, **kwargs) -> None:
        assert seeds == ["EVAL01"]
        for panel, (directory, target) in reversed(list(enumerate(panels))):
            calls.append(target.character)
            directory.mkdir()
            if target.character == "Silent" and calls.count("Silent") == 1:
                assert finished.is_set()
                if cancel:
                    raise asyncio.CancelledError
                raise RuntimeError("evaluation failed")
            on_panel_finished(panel, RecipeEvaluation({"lanes": [{"episodes": [{"seed": "EVAL01"}]}]}, (None,)))

    collector.collect_recipes.side_effect = collect

    async def run() -> list[JSONObject]:
        return await evaluate_recipes(
            tmp_path, PolicyVersion(1, 1, "policy"), actor, Mock(spec=RecipeVocabulary), configuration,
            emit, targets=(RunTarget("Silent", 0), RunTarget("Ironclad", 0)), collector=collector,
        )

    if cancel:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(run())
    else:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            asyncio.run(run())
    assert (actor.batch_width, actor.greedy) == (8, False)
    reports = asyncio.run(run())
    assert [report["character"] for report in reports] == ["Silent", "Ironclad"]
    assert calls.count("Silent") == 2 and calls.count("Ironclad") == 1
    assert (actor.batch_width, actor.greedy) == (8, False)


@pytest.mark.parametrize(
    "reached, stale_report", [(18, None), (None, None), (18, "policy_id"), (18, "target_ascension"), (18, "greedy")],
)
def test_evaluation_floor_metrics_use_known_verified_runs_and_persist_receipt(
    tmp_path: Path, reached: int | None, stale_report: str | None,
) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes

    configuration = TrainingConfig.from_json({
        **read_config(_FIXTURE_RLOO),
        "evaluation": {"everyRounds": 2, "seeds": ["EVAL01", "EVAL02", "EVAL03"]},
    })
    version = PolicyVersion(2, 2, "policy")
    progress = NativeMilestones((15, 3, 0), (1, 0, 0)) if reached is not None else None
    evaluation = RecipeEvaluation(
        {"lanes": [{"episodes": [{"seed": "EVAL01"}, {"seed": "EVAL02"}, {"seed": "EVAL03"}]}]},
        (
            EvaluationRun("known", ArchiveOutcome("defeat", "native"), progress, 1),
            EvaluationRun("unknown", _VICTORY, None, 1),
            None,
        ),
    )
    collector = Mock(spec=RecipeCollector, concurrency=4)

    async def collect_recipes(panels, _seeds, *, on_panel_finished, **_options) -> None:
        panels[0][0].mkdir()
        on_panel_finished(0, evaluation)

    collector.collect_recipes.side_effect = collect_recipes

    events: list[JSONValue] = []
    def evaluate() -> JSONObject:
        report, = asyncio.run(evaluate_recipes(
            tmp_path, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary), configuration,
            events.append, targets=[RunTarget("Ironclad", 1)], collector=collector,
        ))
        return report

    receipt = tmp_path / "evaluation/round-2-Ironclad-a1/metrics.json"
    if stale_report is not None:
        stale = evaluate()
        if stale_report == "greedy":
            configuration = TrainingConfig.from_json(_base_fields(
                evaluation={"everyRounds": 2, "seeds": ["EVAL01", "EVAL02", "EVAL03"], "greedy": False},
            ))
        else:
            stale[stale_report] = "discarded-policy" if stale_report == "policy_id" else 0
            receipt.write_text(json.dumps(stale))
        collector.collect_recipes.reset_mock()
    report = evaluate()
    assert report["verified_terminal_runs"] == 2
    assert report["wins"] == 1
    assert report["known_scores"] == int(reached is not None)
    assert report["mean_floors_reached"] == (float(reached) if reached is not None else None)
    assert report["max_floors_reached"] == reached
    if stale_report is not None:
        assert load_json(receipt.read_bytes()) == stale
        receipt = receipt.parent.with_name("round-2-Ironclad-a1-capture-2") / "metrics.json"
    assert events[-1] == report == load_json(receipt.read_bytes())
    num_events = len(events)
    assert evaluate() == report
    assert events[num_events:] == [{**report, "type": "rloo_evaluation_restored"}]
    collector.collect_recipes.assert_awaited_once()


def test_evaluate_panel_validates_multi_lane_seed_multiset_and_rejects_mismatch(tmp_path: Path) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes

    seeds: list[JSONValue] = ["EVAL01", "EVAL02", "EVAL03", "EVAL04"]
    configuration = TrainingConfig.from_json({
        **read_config(_FIXTURE_RLOO),
        "evaluation": {"everyRounds": 2, "seeds": seeds},
    })
    version = PolicyVersion(2, 2, "policy")
    progress = NativeMilestones((10, 0, 0), (1, 0, 0))
    episodes = tuple(
        EvaluationRun(f"run-{index}", _VICTORY if index == 0 else _DEFEAT, progress, 9)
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
    collector = Mock(spec=RecipeCollector, concurrency=4)

    async def collect_ok(panels, _seeds, *, on_panel_finished, **_options) -> None:
        panels[0][0].mkdir()
        on_panel_finished(0, multi_lane)

    collector.collect_recipes.side_effect = collect_ok

    events: list[JSONValue] = []
    report, = asyncio.run(evaluate_recipes(
        tmp_path, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary),
        configuration, events.append, collector=collector,
    ))
    assert report["verified_terminal_runs"] == 4
    assert report["wins"] == 1

    # The native result can have the right seed and a different difficulty.
    wrong_difficulty = replace(multi_lane, runs=(*episodes[:-1], replace(episodes[-1], ascension=10)))

    async def collect_wrong_level(panels, _seeds, *, on_panel_finished, **_options) -> None:
        panels[0][0].mkdir()
        on_panel_finished(0, wrong_difficulty)

    collector.collect_recipes.side_effect = collect_wrong_level
    mismatch = tmp_path / "wrong-level"
    mismatch.mkdir()
    with pytest.raises(ValueError, match="ascension"):
        asyncio.run(evaluate_recipes(
            mismatch, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary),
            configuration, events.append, collector=collector,
        ))
    assert not list(mismatch.rglob("metrics.json"))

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

        async def collect_bad(panels, _seeds, *, on_panel_finished, _bad=bad, **_options) -> None:
            panels[0][0].mkdir()
            on_panel_finished(0, _bad)

        collector.collect_recipes.side_effect = collect_bad
        with pytest.raises(ValueError, match="different seeds from the configured held-out seeds"):
            asyncio.run(evaluate_recipes(
                bad_dir, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary),
                configuration, events.append, collector=collector,
            ))


def test_single_character_evaluation_matches_resolved_opening_and_reevaluates_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes
    from autospire.training.online import train_configured_online

    # 1. Standalone panel identity follows the configured role difficulty.
    base_fields = _base_fields(
        rounds=2,
        evaluation={"everyRounds": 2, "seeds": ["EVAL01", "EVAL02"]},
    )
    cfg_iron_a0 = TrainingConfig.from_json({**base_fields, "rolloutAscensions": {"Ironclad": 0}})
    engine_fields = json_object(base_fields["engine"], "engine")
    cfg_iron_default_asc = TrainingConfig.from_json({
        **base_fields,
        "rolloutAscensions": {"Ironclad": 0},
        "engine": {key: value for key, value in engine_fields.items() if key != "ascension"},
    })
    cfg_iron_a6 = TrainingConfig.from_json({
        **base_fields,
        "rolloutAscensions": {"Ironclad": 6},
    })
    cfg_silent_a0 = TrainingConfig.from_json({
        **base_fields,
        "engine": {**engine_fields, "character": "Silent", "ascension": 0},
        "rolloutAscensions": {"Silent": 0},
    })
    version = PolicyVersion(2, 2, "session:2")
    collected_targets: list[RunTarget | None] = []
    collector = Mock(spec=RecipeCollector, concurrency=2)

    async def collect(panels, seeds, *, on_panel_finished, **_kwargs) -> None:
        assert seeds == ["EVAL01", "EVAL02"]
        directory, target = panels[0]
        collected_targets.append(target)
        directory.mkdir()
        asc = 0 if target is None or target.ascension is None else target.ascension
        runs = tuple(
            EvaluationRun(f"run-{i}", _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), asc)
            for i in range(len(seeds))
        )
        on_panel_finished(0, RecipeEvaluation({"lanes": [{"episodes": [{"seed": s} for s in seeds]}]}, runs))

    collector.collect_recipes.side_effect = collect
    actor = Mock(spec=RecipeActor)
    vocab = Mock(spec=RecipeVocabulary)
    direct_dir = tmp_path / "direct"
    direct_dir.mkdir()

    # Initial Ironclad A0 run records resolved opening.
    events: list[JSONValue] = []
    receipts: JSONObject = {}
    first, = asyncio.run(evaluate_recipes(
        direct_dir, version, actor, vocab, cfg_iron_a0, events.append, collector=collector, receipts=receipts,
    ))
    assert collected_targets == [RunTarget("Ironclad", 0)]
    assert first["character"] == "Ironclad" and first["target_ascension"] == 0 and first["ascension"] == 0
    assert list(receipts) == ["round-2-Ironclad-a0"]

    # Same opening (via disk and via receipt, including omitted engine ascension) reuses with 0 new runs.
    for cfg_same, passed_receipts in (
        (cfg_iron_a0, None),
        (cfg_iron_a0, dict(receipts)),
        (cfg_iron_default_asc, None),
        (cfg_iron_default_asc, dict(receipts)),
    ):
        reuse_events: list[JSONValue] = []
        reused, = asyncio.run(evaluate_recipes(
            direct_dir, version, actor, vocab, cfg_same, reuse_events.append,
            collector=collector, receipts=passed_receipts,
        ))
        assert reused == first
        assert [e["type"] for e in reuse_events if isinstance(e, dict)] == ["rloo_evaluation_restored"]
    assert len(collected_targets) == 1

    # Changing ascension (A0 -> A6) must re-evaluate even when disk metrics.json AND A0 receipt exist.
    a6_events: list[JSONValue] = []
    a6_receipts = dict(receipts)
    a6_report, = asyncio.run(evaluate_recipes(
        direct_dir, version, actor, vocab, cfg_iron_a6, a6_events.append, collector=collector, receipts=a6_receipts,
    ))
    assert collected_targets == [RunTarget("Ironclad", 0), RunTarget("Ironclad", 6)]
    assert a6_report["character"] == "Ironclad" and a6_report["target_ascension"] == 6 and a6_report["ascension"] == 6
    assert not _events_of_type(a6_events, "rloo_evaluation_restored")

    # Resuming again at A6 reuses the A6 result without running again.
    a6_reuse_events: list[JSONValue] = []
    a6_reused, = asyncio.run(evaluate_recipes(
        direct_dir, version, actor, vocab, cfg_iron_a6, a6_reuse_events.append, collector=collector,
    ))
    assert a6_reused == a6_report
    assert [e["type"] for e in a6_reuse_events if isinstance(e, dict)] == ["rloo_evaluation_restored"]
    assert len(collected_targets) == 2

    # Changing character (Ironclad -> Silent) must re-evaluate even when Ironclad receipt & disk file exist.
    silent_events: list[JSONValue] = []
    silent_receipts = dict(receipts)
    silent_report, = asyncio.run(evaluate_recipes(
        direct_dir, version, actor, vocab, cfg_silent_a0, silent_events.append,
        collector=collector, receipts=silent_receipts,
    ))
    assert collected_targets == [RunTarget("Ironclad", 0), RunTarget("Ironclad", 6), RunTarget("Silent", 0)]
    assert silent_report["character"] == "Silent" and silent_report["target_ascension"] == 0
    assert list(silent_receipts) == ["round-2-Silent-a0"]
    assert not _events_of_type(silent_events, "rloo_evaluation_restored")

    # 2. End-to-end online resume: single-character training re-evaluates when character or ascension changes,
    #    both after normal completion (evaluated_round=1 + evaluated_openings) and after mid-evaluation interruption.
    for resume_mode in ("completed", "interrupted"):
        for variant, override_engine in (
            ("same", {"character": "Ironclad", "ascension": 0}),
            ("ascension-changed", {"character": "Ironclad", "ascension": 6}),
            ("character-changed", {"character": "Silent", "ascension": 0}),
        ):
            exp = tmp_path / f"online-{resume_mode}-{variant}"
            checkpoints = exp / "checkpoints"
            initial_fields = _base_fields(rounds=1, evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]})
            initial_fields["rolloutAscensions"] = {"Ironclad": 0}
            initial_cfg = TrainingConfig.from_json(initial_fields)
            eval_calls: list[tuple[str, int | None, str]] = []

            async def eval_attempt(
                seed: str, run_id: str, policy_id: str, target: RunTarget | None,
                _calls: list[tuple[str, int | None, str]] = eval_calls,
            ) -> _Attempt:
                assert target is not None
                _calls.append((target.character, target.ascension, seed))
                episode = RecipeEpisode(
                    run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), target.ascension or 0, policy_id,
                )
                return _Attempt({"seed": seed, "stop": "terminal"}, episode)

            _install_stub_collector(monkeypatch, checkpoints=checkpoints, eval_attempt=eval_attempt)
            asyncio.run(train_configured_online(_default_model_config(), initial_cfg, exp, emit=lambda _: None))
            assert eval_calls == [("Ironclad", 0, "EVAL01"), ("Ironclad", 0, "EVAL02")]

            manifest_path = checkpoints / "round-1" / "checkpoint.json"
            if resume_mode == "interrupted":
                # Simulate interruption after panel persisted on disk and in checkpoint evaluation_receipts
                # before evaluated_round was finalized.
                saved_report = json_object(load_json((exp / "evaluation/round-1-Ironclad-a0/metrics.json").read_bytes()), "metrics")
                raw_manifest = json.loads(manifest_path.read_bytes())
                raw_manifest.pop("evaluated_round", None)
                raw_manifest.pop("evaluated_openings", None)
                raw_manifest["evaluation_receipts"] = {"round-1-Ironclad-a0": saved_report}
                manifest_path.write_text(json.dumps(raw_manifest), encoding="utf-8")
            else:
                raw_manifest = json.loads(manifest_path.read_bytes())
                assert raw_manifest["evaluated_round"] == 1
                assert raw_manifest["evaluated_openings"] == [{"character": "Ironclad", "ascension": 0}]

            # Re-read with modified engine config and resume to round 2.
            resumed_cfg = TrainingConfig.from_json({
                **initial_fields,
                "rounds": 2,
                "engine": {**json_object(initial_fields["engine"], "engine"), **override_engine},
                "rolloutAscensions": {str(override_engine["character"]): override_engine["ascension"]},
            })
            eval_calls.clear()
            resume_events: list[JSONValue] = []
            asyncio.run(train_configured_online(_default_model_config(), resumed_cfg, exp, emit=resume_events.append))
            r1_evals = [e for e in _events_of_type(resume_events, "rloo_evaluation") if e["round"] == 1]
            r1_restored = [e for e in _events_of_type(resume_events, "rloo_evaluation_restored") if e["round"] == 1]
            if variant == "same":
                assert not r1_evals
                if resume_mode == "interrupted":
                    assert len(r1_restored) == 1
                else:
                    assert not r1_restored
            else:
                expected_char = str(override_engine["character"])
                expected_asc = int(override_engine["ascension"])
                assert len(r1_evals) == 1
                assert r1_evals[0]["character"] == expected_char
                assert r1_evals[0]["target_ascension"] == expected_asc
                assert not r1_restored
                assert (expected_char, expected_asc, "EVAL01") in eval_calls[:2]
                assert (expected_char, expected_asc, "EVAL02") in eval_calls[:2]


@pytest.mark.parametrize("bad_counts", [
    {"wins": 3, "verified_terminal_runs": 2, "attempts": 2},
    {"wins": 1, "verified_terminal_runs": 3, "attempts": 2},
    {"wins": -1, "verified_terminal_runs": 2, "attempts": 2},
    {"wins": 0, "verified_terminal_runs": 0, "attempts": 0},
    {"wins": True, "verified_terminal_runs": 2, "attempts": 2},
    {"wins": 1, "verified_terminal_runs": 1, "attempts": 1},
])
def test_evaluation_rejects_impossible_count_summaries_before_reporting_win_rate(
    tmp_path: Path, bad_counts: JSONObject,
) -> None:
    from hashlib import sha256

    from autospire.training._support import PolicyVersion
    from autospire.training.checkpoint import (
        read_checkpoint_metadata,
        save_checkpoint,
        update_checkpoint_progress,
        validate_evaluation_counts,
    )
    from autospire.training.evaluate import evaluate_recipes

    fields = _base_fields(
        rounds=2,
        rolloutCharacters=["Ironclad"],
        evaluation={"everyRounds": 2, "seeds": ["EVAL01", "EVAL02"]},
    )
    configuration = TrainingConfig.from_json(fields)
    version = PolicyVersion(2, 2, "session:2")
    settings_id = sha256(
        json.dumps([["EVAL01", "EVAL02"], True, configuration.training_seed, configuration.engine.decision_budget]).encode()
    ).hexdigest()
    bad_report: JSONObject = {
        "type": "rloo_evaluation",
        "policy_id": version.policy_id,
        "status": "completed",
        "round": 2,
        "character": "Ironclad",
        "target_ascension": 0,
        "ascension": 0,
        "settings_id": settings_id,
        **bad_counts,
    }

    # 1. Shared validator rejects every invalid count relation against configured seed count = 2.
    with pytest.raises(CheckpointError):
        validate_evaluation_counts(bad_report, expected_attempts=2)

    # 2. Checkpoint receipt validation rejects intrinsically invalid counts (wins > verified, verified > attempts, etc.).
    ckpt_dir = tmp_path / "checkpoints"
    save_checkpoint(
        ckpt_dir, 2,
        model_configuration=_default_model_config().to_json(),
        vocabulary={"tableSize": 8},
        optimizer_configuration=configuration.optimizer_configuration(),
        weights={}, optimizer_state={}, optimizer_updates=2, online_policy_id=version.policy_id,
    )
    if bad_counts["attempts"] != 1:
        with pytest.raises(CheckpointError):
            update_checkpoint_progress(
                ckpt_dir, 2,
                online_policy_id=version.policy_id,
                optimizer_updates=2,
                evaluated_round=0,
                evaluation_receipts={"round-2-Ironclad-a0": bad_report},
            )
        # Tampered manifest on disk is also rejected on read.
        manifest_path = ckpt_dir / "round-2" / "checkpoint.json"
        raw = json.loads(manifest_path.read_bytes())
        raw["evaluation_receipts"] = {"round-2-Ironclad-a0": bad_report}
        manifest_path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(CheckpointError):
            read_checkpoint_metadata(ckpt_dir, 2)

    # 3. evaluate_recipes rejects matching invalid receipt AND matching invalid disk metrics.json.
    collector = Mock(spec=RecipeCollector, concurrency=2)
    receipt_exp = tmp_path / "via-receipt"
    receipt_exp.mkdir()
    with pytest.raises(CheckpointError):
        asyncio.run(evaluate_recipes(
            receipt_exp, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary),
            configuration, lambda _: None,
            targets=(RunTarget("Ironclad", 0),),
            collector=collector,
            receipts={"round-2-Ironclad-a0": bad_report},
        ))
    collector.collect_recipes.assert_not_called()

    disk_exp = tmp_path / "via-disk"
    metrics_dir = disk_exp / "evaluation" / "round-2-Ironclad-a0"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "metrics.json").write_text(json.dumps(bad_report), encoding="utf-8")
    with pytest.raises(CheckpointError):
        asyncio.run(evaluate_recipes(
            disk_exp, version, Mock(spec=RecipeActor), Mock(spec=RecipeVocabulary),
            configuration, lambda _: None,
            targets=(RunTarget("Ironclad", 0),),
            collector=collector,
        ))
    collector.collect_recipes.assert_not_called()

    from autospire.training.evaluate import evaluation_summary

    with pytest.raises(CheckpointError):
        evaluation_summary(version, (RunTarget("Ironclad", 0),), [bad_report], greedy=True, expected_attempts=2)


def test_partial_evaluation_resumes_missing_character_and_withholds_incomplete_win_rate(
    tmp_path: Path,
) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.checkpoint import read_checkpoint_metadata, save_checkpoint, update_checkpoint_progress
    from autospire.training.evaluate import evaluate_recipes

    fields = _base_fields(
        rounds=2,
        rolloutCharacters=["Ironclad", "Silent"],
        evaluation={"everyRounds": 2, "seeds": ["EVAL01", "EVAL02"]},
    )
    configuration = TrainingConfig.from_json(fields)
    version = PolicyVersion(2, 2, "session:2")
    targets = (RunTarget("Ironclad", 0), RunTarget("Silent", 0))
    collector = Mock(spec=RecipeCollector, concurrency=2)
    collected_chars: list[str] = []

    async def collect(panels, seeds, *, on_panel_finished, **_kwargs) -> None:
        for panel, (directory, target) in enumerate(panels):
            assert target is not None
            collected_chars.append(target.character)
            directory.mkdir()
            if target.character == "Ironclad":
                # Valid partial report: 1 verified victory out of 2 attempts (1 failed run).
                runs = (
                    EvaluationRun("iron-1", _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), 0),
                    None,
                )
                on_panel_finished(panel, RecipeEvaluation({"lanes": [{"episodes": [{"seed": s} for s in seeds]}]}, runs))
            elif collected_chars.count("Silent") == 1:
                raise RuntimeError("silent interrupted")
            else:
                runs = (
                    EvaluationRun("sil-1", _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), 0),
                    EvaluationRun("sil-2", _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), 0),
                )
                on_panel_finished(panel, RecipeEvaluation({"lanes": [{"episodes": [{"seed": s} for s in seeds]}]}, runs))

    collector.collect_recipes.side_effect = collect
    receipts: JSONObject = {}
    with pytest.raises(RuntimeError, match="silent interrupted"):
        asyncio.run(evaluate_recipes(
            tmp_path, version, _TrackingActor(4), Mock(spec=RecipeVocabulary),
            configuration, lambda _: None, targets=targets, collector=collector, receipts=receipts,
        ))
    assert list(receipts) == ["round-2-Ironclad-a0"]
    iron_receipt = json_object(receipts["round-2-Ironclad-a0"], "Ironclad receipt")
    assert iron_receipt["wins"] == 1 and iron_receipt["verified_terminal_runs"] == 1 and iron_receipt["attempts"] == 2

    # Valid partial receipt persists cleanly in checkpoint metadata.
    ckpt_dir = tmp_path / "checkpoints"
    save_checkpoint(
        ckpt_dir, 2,
        model_configuration=_default_model_config().to_json(),
        vocabulary={"tableSize": 8},
        optimizer_configuration=configuration.optimizer_configuration(),
        weights={}, optimizer_state={}, optimizer_updates=2, online_policy_id=version.policy_id,
    )
    update_checkpoint_progress(
        ckpt_dir, 2,
        online_policy_id=version.policy_id,
        optimizer_updates=2,
        evaluated_round=0,
        evaluation_receipts=receipts,
    )
    loaded_meta = read_checkpoint_metadata(ckpt_dir, 2)
    assert loaded_meta.evaluation_receipts == receipts

    # Resuming restores Ironclad's partial report and only evaluates missing Silent.
    resume_events: list[JSONValue] = []
    reports = asyncio.run(evaluate_recipes(
        tmp_path, version, _TrackingActor(4), Mock(spec=RecipeVocabulary),
        configuration, resume_events.append, targets=targets, collector=collector,
        receipts=dict(loaded_meta.evaluation_receipts or {}),
    ))
    assert collected_chars == ["Ironclad", "Silent", "Silent"]
    assert [e["character"] for e in _events_of_type(resume_events, "rloo_evaluation_restored")] == ["Ironclad"]

    from autospire.training.evaluate import evaluation_summary

    summary = evaluation_summary(version, targets, reports, greedy=True, expected_attempts=2)
    assert summary["mean_win_rate"] is None

"""Tests for the core online RLOO training loop, round batching, diagnostics, pipeline lag, and native runs."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from math import inf
from pathlib import Path
from threading import Event, Thread, current_thread, get_ident
from typing import Any
from unittest.mock import Mock

import pytest

from autospire.config import (
    TrainingConfig,
    integer,
    read_config,
)
from autospire.engine import RunTarget
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.rollouts.qualification import (
    GroupPlan,
    SlotReport,
    qualified_scores,
)
from autospire.rollouts.recipe_collection import (
    RecipeEpisode,
    _Attempt,
)
from autospire.rollouts.trajectory import (
    NativeMilestones,
)
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.training.checkpoint import (
    load_checkpoint,
)
from tests.autospire._builders import require_native_ext
from tests.autospire._online_helpers import (
    _DEFEAT,
    _EMPTY_CATALOG,
    _VICTORY,
    _assert_journal_matches,
    _assert_local_checkpoint,
    _base_fields,
    _collection,
    _default_model_config,
    _events_of_type,
    _install_stub_collector,
    _write_configs,
)


def test_online_training_batches_openings_and_drains_evidence_after_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training import online, online_runtime

    model, training, _ = _write_configs(tmp_path, _base_fields(trainingSeed=42))
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    acquire = _install_stub_collector(monkeypatch, checkpoints=checkpoints)
    committed = Event()
    writes: list[tuple[str, int]] = []
    write_json = online_runtime.write_json

    def delayed_write(path: Path, payload: JSONValue, *, durable: bool = False) -> None:
        if path.name in {"groups.json", "metrics.json"}:
            writes.append((path.name, get_ident()))
            assert committed.wait(timeout=10)
        write_json(path, payload, durable=durable)

    def notify(event: JSONValue) -> None:
        if isinstance(event, dict) and event["type"] == "rloo_round_committed":
            assert (checkpoints / "round-1").is_dir()
            committed.set()

    monkeypatch.setattr(online_runtime, "write_json", delayed_write)
    asyncio.run(online.train_online(model, training, experiment, emit=notify))

    assert acquire.await_count == 0
    assert [name for name, _ in writes] == ["groups.json", "metrics.json"]
    writer, = {thread for _, thread in writes}
    assert writer != get_ident()
    attempt = experiment / "rollouts" / "attempt-1"
    assert read_config(attempt / "metrics.json")["round"] == 1
    groups = read_config(attempt / "groups.json")["groups"]
    assert [group["seed"] for group in groups] == ["GRP-2A-1-1", "GRP-2A-1-2"]


def test_round_writer_propagates_last_write_failure(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from autospire.training.online_runtime import _round_json_writer

    path = tmp_path / "metrics.json"
    path.touch()
    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-housekeeper") as executor,
        pytest.raises(FileExistsError),
        _round_json_writer(executor) as write,
    ):
        write(path, {})


def test_online_training_commits_qualified_round_and_runs_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_online

    fields = _base_fields(evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]})
    model_path, training_path, model_config = _write_configs(tmp_path, fields)
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"

    async def eval_attempt(seed: str, run_id: str, policy_id: str, _target: RunTarget | None) -> _Attempt:
        if seed == "EVAL01":
            return _Attempt({"seed": seed, "failure": "failed"})
        episode = RecipeEpisode(run_id, (), (), _DEFEAT, NativeMilestones((1, 0, 0), (0, 0, 0)), 9, policy_id)
        return _Attempt({"seed": seed}, episode)

    _install_stub_collector(monkeypatch, checkpoints=checkpoints, eval_attempt=eval_attempt)
    events: list[JSONValue] = []
    asyncio.run(train_online(model_path, training_path, experiment, emit=events.append))

    journal = _assert_journal_matches(experiment, events)
    started = _events_of_type(journal, "rloo_started")
    assert len(started) == 1 and started[0]["model_configuration"] == model_config.to_json()
    published = _events_of_type(journal, "rloo_round_committed")
    assert len(published) == 1
    assert [(e["round"], e["reason"]) for e in _events_of_type(journal, "rloo_checkpoint_saved")] == [
        (0, "initial"), (1, "final"),
    ]
    _assert_local_checkpoint(checkpoints, 1)
    assert read_config(checkpoints / "model.json") == model_config.to_json()
    assert read_config(checkpoints / "training.json") == TrainingConfig.from_json(fields).fields
    updated = load_checkpoint(checkpoints, 1)
    assert updated.metadata.online_policy_id == published[0]["policy_id"] != started[0]["policy_id"]
    assert updated.metadata.evaluated_round == 1
    assert updated.optimizer_state["optimizer.step"].item() == 1

    progress = _events_of_type(events, "rloo_evaluation_progress")
    assert progress == [
        {
            "type": "rloo_evaluation_progress", "round": 1, "completed_runs": count,
            "attempts": 2, "character": "Ironclad", "target_ascension": 9,
        }
        for count in (1, 2)
    ]
    eval_event, = _events_of_type(journal, "rloo_evaluation")
    assert eval_event["verified_terminal_runs"] == 1
    assert eval_event["character"] == "Ironclad"
    assert eval_event["target_ascension"] == 9
    assert eval_event["ascension"] == 9
    summary_event, = _events_of_type(journal, "rloo_evaluation_summary")
    assert summary_event["mean_win_rate"] is None

    report, = experiment.glob("rollouts/attempt-*/metrics.json")
    data = read_config(report)
    batching = json_object(data["onlineRecipeBatching"], "round batching")
    assert batching["native_pool_cumulative"] == {"jobs": 4}
    assert 0 <= data["summary"]["qualification_seconds"] <= data["captureAndQualificationWallSeconds"]
    groups = _events_of_type(journal, "rloo_group")
    assert groups == []
    row = json_object(data["summary"], "RLOO update")
    assert row["did_update"] is True
    assert row["policy_objective_decision_count"] == 2
    summary = json_object(published[0]["summary"], "RLOO round summary")
    assert summary["planned_runs"] == 4 and summary["valid_runs"] == 2
    assert summary["nonzero_advantage_fraction"] == 1.0


def test_online_training_rejects_ineligible_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_online

    ineligible_dir = tmp_path / "ineligible"
    ineligible_dir.mkdir()
    model_path, training_path, _ = _write_configs(ineligible_dir, _base_fields())
    ineligible_experiment = ineligible_dir / "experiment"
    _install_stub_collector(monkeypatch, checkpoints=ineligible_experiment / "checkpoints", qualified_groups=set())
    ineligible_events: list[JSONValue] = []
    with pytest.raises(ValueError, match="No eligible RLOO group"):
        asyncio.run(train_online(model_path, training_path, ineligible_experiment, emit=ineligible_events.append))

    ineligible_journal = _assert_journal_matches(ineligible_experiment, ineligible_events)
    assert not _events_of_type(ineligible_journal, "rloo_round_committed")
    assert [(e["round"], e["reason"]) for e in _events_of_type(ineligible_journal, "rloo_checkpoint_saved")] == [
        (0, "initial"),
    ]
    _assert_local_checkpoint(ineligible_experiment / "checkpoints", 0)
    assert load_checkpoint(ineligible_experiment / "checkpoints", 0).metadata.optimizer_updates == 0
    assert not list(ineligible_experiment.glob("rollouts/attempt-*/metrics.json"))


@pytest.mark.parametrize("nonfinite", [False, True])
def test_online_training_writes_behavior_audit_report_on_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nonfinite: bool,
) -> None:
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from autospire.training.online import train_online
    from autospire.training.rloo import RLOOBehaviorAuditError

    model_path, training_path, _ = _write_configs(tmp_path, _base_fields())
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    qualified_ids: list[str] = []

    _install_stub_collector(
        monkeypatch, checkpoints=checkpoints, expected_debug_validation=True,
        qualified_ids=qualified_ids,
        logp_bias=(lambda _r, _g, slot: -1.0 if slot == 0 else 0.0) if not nonfinite else None,
    )
    if nonfinite:
        training_losses = RecipePolicy.training_batch_losses

        def nonfinite_score(model, requests, **kwargs):
            losses = training_losses(model, requests, **kwargs)
            return losses._replace(log_probs=torch.full_like(losses.log_probs, -inf))

        monkeypatch.setattr(RecipePolicy, "training_batch_losses", nonfinite_score)

    events: list[JSONValue] = []
    with pytest.raises(RLOOBehaviorAuditError) as caught:
        asyncio.run(train_online(model_path, training_path, experiment, emit=events.append, debug_validation=True))

    audit, = experiment.glob("rollouts/attempt-*/behavior-audit.json")
    report = read_config(audit)
    assert report["run_id"] == qualified_ids[0]
    assert report["settled_step"] == report["choice_index"] == 0
    if nonfinite:
        assert caught.value.error == inf
        assert report["absolute_logp_error"] is None
    else:
        assert report["absolute_logp_error"] == pytest.approx(1)
    _assert_local_checkpoint(checkpoints, 0)


def test_online_training_releases_trajectories_on_learner_and_scans_only_between_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc

    from autospire.training import online, online_runtime

    fields = _base_fields(rounds=3)
    model, training, _ = _write_configs(tmp_path, fields)
    experiment = tmp_path / "experiment"
    learned: list[Thread] = []
    assembled: list[Thread] = []
    released: list[Thread] = []
    scans: list[tuple[int, int]] = []
    captured = 0
    release = online_runtime._OnlineBatch.release

    monkeypatch.setattr(online, "_GC_INTERVAL", 1)
    train = online.train_rloo
    objectives = online._round_objectives
    event_thread = current_thread()

    def observe_objectives(*args, **kwargs):
        assembled.append(current_thread())
        return objectives(*args, **kwargs)

    def observe_train(*args, **kwargs):
        learned.append(current_thread())
        return train(*args, **kwargs)

    def observe_release(batch: online_runtime._OnlineBatch) -> None:
        assert batch.groups
        release(batch)
        assert not batch.groups
        released.append(current_thread())

    def observe_event(event: JSONValue) -> None:
        nonlocal captured
        if isinstance(event, dict) and event.get("type") == "rloo_group" and event.get("group") == 2:
            assert current_thread() is event_thread
            captured += 1

    def collect() -> int:
        if gc.get_freeze_count():
            scans.append((len(released), captured))
        return gc.collect()

    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints", expected_debug_validation=True)
    monkeypatch.setattr(online, "_round_objectives", observe_objectives)
    monkeypatch.setattr(online, "train_rloo", observe_train)
    monkeypatch.setattr(online, "gc", Mock(wraps=gc, collect=collect))
    monkeypatch.setattr(online_runtime._OnlineBatch, "release", observe_release)
    asyncio.run(online.train_online(model, training, experiment, emit=observe_event, debug_validation=True))
    assert len(released) == 3 and len(learned) == 3
    assert all(t.name.startswith("autospire-housekeeper") for t in released)
    assert len(assembled) == 3 and all(t is not event_thread for t in assembled)
    assert current_thread() not in released
    assert scans == [(0, 1), (1, 2)]


def test_next_capture_can_start_while_previous_trajectories_are_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training import online, online_runtime

    model, training, _ = _write_configs(tmp_path, _base_fields(rounds=2))
    experiment = tmp_path / "experiment"
    release = online_runtime._OnlineBatch.release
    started, collecting = Event(), Event()
    released: list[int] = []

    def slow_release(batch: online_runtime._OnlineBatch) -> None:
        started.set()
        assert collecting.wait(10)
        release(batch)
        released.append(batch.behavior.completed_rounds)

    async def observe(round_index: int, group: int, plan: GroupPlan) -> None:
        if round_index == 2 and group == 0:
            assert await asyncio.to_thread(started.wait, 10)
            collecting.set()

    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints", before_group=observe)
    monkeypatch.setattr(online_runtime._OnlineBatch, "release", slow_release)
    asyncio.run(online.train_online(model, training, experiment, emit=lambda _: None))
    assert released == [0, 0]


def test_rloo_terminal_rewards_ignore_intermediate_bosses_and_floor_progress(tmp_path: Path) -> None:
    from autospire.training.online_outcomes import _round_objectives

    plan, result = _collection("ONE", "Defect", 10, [
        ("defeat", NativeMilestones((16, 16, 13), (1, 1, 1)), None),
        ("defeat", NativeMilestones((1, 0, 0), (0, 0, 0)), None),
        ("victory", NativeMilestones((16, 16, 14), (1, 1, 2)), None),
    ])
    groups, _, summary = _round_objectives(
        [result], [plan], evidence=tmp_path / "groups.json", round_index=1, emit=lambda _: None,
    )
    assert [episode.reward for episode in groups[0]] == [0.0, 0.0, 1.0]
    assert summary["mean_return"] == pytest.approx(4.0 / 3)
    assert summary["act1_boss_wins"] == summary["act2_boss_wins"] == 2


@pytest.mark.parametrize("has_prefix", [False, True])
def test_rloo_reports_budget_exhaustion_without_losing_qualified_siblings(tmp_path: Path, has_prefix: bool) -> None:
    from autospire.training.online_outcomes import _round_objectives

    zero = NativeMilestones((0, 0, 0), (0, 0, 0))
    plan, result = _collection("ONE", "Ironclad", 1, [
        ("defeat", zero, None), ("defeat", zero, None), ("defeat", None, "collection_failure"),
    ])
    exhausted = (
        replace(result.reports[-1], stop="budget", failure_code=None)
        if has_prefix else SlotReport(plan.slots[-1], "budget", None, None, None, None, "collection_failure")
    )
    reports = (*result.reports[:2], exhausted)
    episodes = result.episodes if has_prefix else (*result.episodes[:2], None)
    result = replace(result, reports=reports, episodes=episodes, scores=qualified_scores(plan, reports))
    groups, _, summary = _round_objectives(
        [result], [plan], evidence=tmp_path / "groups.json", round_index=1, emit=lambda _: None,
    )
    assert [len(group) for group in groups] == [2]
    assert summary["planned_runs"] == 3
    assert summary["valid_runs"] == summary["terminal_runs"] == 2
    assert summary["budget_exhausted"] == 1


def test_round_floor_metrics_weight_valid_runs_and_split_opening_ascensions(tmp_path: Path) -> None:
    from autospire.training.online_outcomes import _round_objectives

    zero = NativeMilestones((0, 0, 0), (0, 0, 0))
    deep = NativeMilestones((16, 16, 14), (1, 1, 1))
    inputs = [
        _collection("ONE", "Ironclad", 1, [("defeat", zero, None), ("victory", deep, None)]),
        _collection("TWO", "Ironclad", 2, [("defeat", zero, None), ("victory", deep, "rejected")]),
        _collection("THREE", "Ironclad", 1, [
            ("defeat", NativeMilestones((7, 0, 0), (0, 0, 0)), None), ("defeat", None, "unknown_score"),
        ]),
        _collection("FOUR", "Silent", 1, [("defeat", None, "unknown_score"), ("defeat", None, "unknown_score")]),
    ]
    events: list[JSONValue] = []
    _, _, summary = _round_objectives(
        [collection for _, collection in inputs], [plan for plan, _ in inputs], evidence=tmp_path / "groups.json",
        round_index=1, emit=events.append, emit_groups=True,
    )
    assert [event["mean_floors_reached"] for event in events if isinstance(event, dict)] == [23.0, 0.0, 7.0, None]
    assert summary["mean_floors_reached"] == 13.25
    assert summary["max_floors_reached"] == 46
    assert summary["by_opening"] == [
        {"character": "Ironclad", "ascension": 1, "planned_runs": 4, "valid_runs": 3, "wins": 1,
         "act1_boss_wins": 1, "act2_boss_wins": 1, "mean_floors_reached": 53 / 3, "max_floors_reached": 46},
        {"character": "Ironclad", "ascension": 2, "planned_runs": 2, "valid_runs": 1, "wins": 0,
         "act1_boss_wins": 0, "act2_boss_wins": 0, "mean_floors_reached": 0.0, "max_floors_reached": 0},
        {"character": "Silent", "ascension": 1, "planned_runs": 2, "valid_runs": 0, "wins": 0,
         "act1_boss_wins": 0, "act2_boss_wins": 0, "mean_floors_reached": None, "max_floors_reached": None},
    ]


def test_round_gc_restores_caller_policy_on_cancellation() -> None:
    import gc
    from weakref import ref

    from autospire.training.online_runtime import _round_gc

    class Cycle:
        def __init__(self) -> None:
            self.owner = self

    async def exercise() -> None:
        thresholds = gc.get_threshold()
        with pytest.raises(asyncio.CancelledError):
            async with _round_gc() as owner:
                assert owner and not gc.isenabled() and gc.get_freeze_count() > 0
                async with _round_gc() as nested:
                    assert not nested
                assert not gc.isenabled() and gc.get_freeze_count() > 0
                retained = ref(Cycle())
                assert retained() is not None
                raise asyncio.CancelledError
        assert gc.isenabled() and gc.get_freeze_count() == 0
        assert thresholds == gc.get_threshold()
        assert retained() is None

    asyncio.run(exercise())


def test_round_gc_respects_existing_freeze() -> None:
    import gc

    from autospire.training.online_runtime import _round_gc

    async def exercise() -> None:
        gc.freeze()
        try:
            async with _round_gc() as owner:
                assert not owner and gc.isenabled()
            assert gc.get_freeze_count() > 0
        finally:
            gc.unfreeze()

    asyncio.run(exercise())


def test_online_round_diagnostics_reach_journal_and_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    from autospire import gpu_telemetry as bench_gpu
    from autospire.training.online import train_online

    samples = {"fields": ["utilization.gpu", "memory.used"], "samples": [[1, 25, 100], [2, 75, None]]}
    monkeypatch.setenv("AUTOSPIRE_GPU_TELEMETRY", "1")
    monkeypatch.setattr(bench_gpu, "monitor_gpu", lambda: nullcontext(samples))
    fields = _base_fields()
    model, training, _ = _write_configs(tmp_path, fields)
    experiment = tmp_path / "experiment"
    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints")
    events = []
    asyncio.run(train_online(model, training, experiment, emit=events.append))
    journal = _assert_journal_matches(experiment, events)
    event, = _events_of_type(journal, "rloo_round_committed")
    report, = experiment.glob("rollouts/attempt-*/metrics.json")
    data = json.loads(report.read_bytes())
    summary = data["summary"]
    assert summary == event["summary"]
    assert summary["gpu"] == {"samples": 2, "utilization.gpu": 50, "memory.used": 100}
    assert json.loads((experiment / "gpu-summary.json").read_bytes())["window"] == summary["gpu"]
    started, = _events_of_type(journal, "rloo_started")
    assert started["max_grad_norm"] == 1.2
    assert started["critic_max_grad_norm"] == 1.5
    assert started["gamma"] == 1.0
    assert started["gae_lambda"] == 0.99
    assert started["macro_gae_lambda"] == 0.97
    assert started["combat_entropy_weight"] == 0.005
    assert started["between_combat_entropy_weight"] == 0.003
    assert started["tail_barrier_weight"] == 0.005
    assert started["ema_decay"] == 0.999
    assert started["ppo_clip_eps"] == 0.2
    assert "critic_visible" not in summary
    assert "selection_action_counts" not in summary
    assert summary["max_behavior_log_probability_error"] is None
    # One-step combat defeats have advantage Y - V = 0 - 0.25.
    assert summary["credit_diagnostics"]["combat"]["advantage_rms"] == pytest.approx(0.25)
    assert summary["credit_diagnostics"]["combat"]["critic_count"] == summary["critic_combat_decisions"] == 2
    assert summary["credit_diagnostics"]["between_combat"]["critic_count"] == 0
    assert "metrics" not in data
    assert summary["actor_gradient_norm"] > 0
    assert summary["critic_gradient_norm"] > 0


def test_native_full_rounds_rotate_characters_and_resume_after_interrupted_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    repo = Path(__file__).resolve().parents[2]
    require_native_ext(repo / "vendor/spire-sim")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    fields = read_config(repo / "configs/training/ppo-256x1-g4-v8.yaml")
    fields.update(
        criticWarmupRounds=0, trainingSeed=4771, groupsPerRound=1, groupSize=2, rolloutConcurrency=2, rolloutBatchSize=2,
        rolloutCharacters=["Ironclad", "Silent"], rolloutAscensions={"Ironclad": 9, "Silent": 9},
        evaluation={"everyRounds": 2, "seeds": ["TESTPANEL"], "greedy": True},
    )
    experiment = tmp_path / "full-runs"
    events: list[JSONValue] = []
    for rounds in (1, 3):
        if rounds == 3:
            # An uncommitted capture occupies an attempt number without advancing the rotation.
            (experiment / "rollouts/attempt-2").mkdir()
        fields["rounds"] = rounds
        config = TrainingConfig.from_json(fields)
        asyncio.run(train_configured_online(
            _default_model_config(), config, experiment, emit=events.append, debug_validation=True,
        ))

    commits = _events_of_type(events, "rloo_round_committed")
    assert [e["optimizer_updates"] for e in commits] == [1, 2, 3]
    assert [e["round"] for e in _events_of_type(events, "rloo_evaluation")] == [0, 0, 2, 2]
    groups = _events_of_type(events, "rloo_group")
    assert [str(group["character"]).split(".")[-1] for group in groups] == ["IRONCLAD", "SILENT", "IRONCLAD"]
    assert [group["game_seed"] for group in groups] == [f"GRP-{4771:X}-{i}-1" for i in range(1, 4)]
    checkpoint = load_checkpoint(experiment / "checkpoints", 3)
    assert checkpoint.metadata.optimizer_updates == 3
    selections = 0
    for update in commits:
        metrics_path = Path(str(update["metrics"]))
        report = json.loads(metrics_path.read_bytes())
        attempt = json.loads((metrics_path.parent / "attempt.json").read_bytes())
        assert attempt["round"] == update["round"]
        assert report["behaviorOptimizerUpdates"] == report["learnerOptimizerUpdatesBefore"] == integer(update, "round") - 1
        assert "policy_lag" not in update
        assert update["eligible_groups"] == 1
        summary = report["summary"]
        assert summary["terminal_runs"] == summary["valid_runs"] == 2
        assert 0.0 <= summary["critic_brier_score"] <= 1.0
        assert "critic_visible" not in summary
        assert report["onlineRecipeBatching"]["sampling_critic_steps"] > 0
        assert summary["max_behavior_log_probability_error"] <= config.rloo_options.behavior_log_probability_tolerance
        assert set(summary["selection_action_counts"]) == {"select_one", "finish_selection", "cancel"}
        selections += summary["selection_action_counts"]["select_one"]
    assert selections > 0
    assert not list((experiment / "rollouts/attempt-2").iterdir())
    assert Path(str(commits[-1]["metrics"])).parent.name == "attempt-4"


def test_native_six_character_experts_train_and_evaluate_with_fool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.config import CharacterExpertsConfig
    from autospire.training.online import train_configured_online
    from autospire.training.run_metrics import RunStore

    repo = Path(__file__).resolve().parents[2]
    require_native_ext(repo / "vendor/spire-sim")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    fields = read_config(repo / "configs/training/ppo-256x1-g4-v8.yaml")
    # Use fixed rotation to exercise every expert in both rounds, independent of the sampling seed.
    fields.update(
        rounds=2, criticWarmupRounds=1, trainingSeed=61782786, groupsPerRound=6, groupSize=2, rolloutConcurrency=6, rolloutBatchSize=6,
        evaluation={"everyRounds": 2, "seeds": ["TEST6PANEL"], "greedy": True},
    )
    config = TrainingConfig.from_json(fields)
    model = replace(
        _default_model_config(),
        character_experts=CharacterExpertsConfig(layers="A", shared_width=16, expert_width=32),
    )
    experiment = tmp_path / "six"
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model, config, experiment, emit=events.append, debug_validation=True))

    commits = _events_of_type(events, "rloo_round_committed")
    assert [event["eligible_groups"] for event in commits] == [6, 6]
    for event in commits:
        openings = json_object(event["summary"], "summary")["by_opening"]
        assert isinstance(openings, list)
        assert {json_object(row, "opening")["character"] for row in openings} == {
            f"CHARACTER.{name.upper()}" for name in config.rollout_characters
        }
    panels = _events_of_type(events, "rloo_evaluation")
    assert {panel["character"] for panel in panels if panel["verified_terminal_runs"] == 1} == set(config.rollout_characters)
    checkpoint = load_checkpoint(experiment / "checkpoints", 2)
    assert checkpoint.metadata.optimizer_updates == 2 * config.rloo_options.update_minibatches
    r0_gates, r2_gates = _events_of_type(events, "rloo_curriculum")
    assert r0_gates["round"] == 0 and r2_gates["round"] == 2
    rows = r2_gates["characters"]
    assert isinstance(rows, list) and len(rows) == 6
    for item in rows:
        row = json_object(item, "promotion decision")
        assert row["ascension"] == 0 and row["verified_terminal_runs"] == 1
    fool_idx = model.character_experts.characters.index("Fool")
    assert checkpoint.weights["scene.blocks.0.character_experts.w_out"][fool_idx].count_nonzero().item() > 0
    series = RunStore(experiment).get_series(["six"])["six"]
    assert "愚者" in series["train_chars"]["floors"]
    assert series["eval_chars"]["愚者"]["steps"] == [0, 2]


def test_lagged_first_minibatch_kl_stop_keeps_policy_and_next_round_uses_new_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    experiment = tmp_path / "lagged-stop"
    _install_stub_collector(
        monkeypatch, checkpoints=experiment / "checkpoints",
        qualified_groups=frozenset({0, 1}),
        logp_bias=lambda round_index, *_: -2.0 if round_index == 2 else 0.0,
        frozen_value=lambda round_index: round_index / 4,
    )
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(
        _default_model_config(),
        TrainingConfig.from_json(_base_fields(rounds=3, updateMinibatches=2, learningRate=0.05, targetKl=1e-6)),
        experiment, emit=events.append, debug_validation=False,
    ))
    first, stopped, resumed = _events_of_type(events, "rloo_round_committed")
    # V7 decoupled PPO: round 2's sampling lag (-2.0) goes into lag_kl + w_t without spurious MB0
    # early stop; MB0 steps Actor once, then MB1's intra-round update_kl > targetKl stops Actor
    # while Critic still completes all 2 minibatches (updates: 2 -> 4 -> 6).
    assert [event["optimizer_updates"] for event in (first, stopped, resumed)] == [2, 4, 6]
    stopped_summary = json_object(stopped["summary"], "stopped")
    assert stopped_summary["lag_kl"] is not None and float(stopped_summary["lag_kl"]) > 0.01
    assert stopped_summary["kl_early_stop"] is True and stopped_summary["did_update"] is True
    assert stopped_summary["actor_steps_performed"] == 1
    assert stopped_summary["optimizer_steps_performed"] == 2
    resumed_summary = json_object(resumed["summary"], "resumed")
    assert resumed_summary["did_update"] is True
    assert resumed_summary["credit_diagnostics"]["combat"]["advantage_rms"] == pytest.approx(0.75)
    checkpoint = load_checkpoint(experiment / "checkpoints", 3)
    assert checkpoint.metadata.optimizer_updates == 6
    assert checkpoint.optimizer_state["optimizer.critic_step"].item() == 6


def test_online_training_lag1_policy_alignment_and_eval_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    repo = Path(__file__).resolve().parents[2]
    require_native_ext(repo / "vendor/spire-sim")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    fields = read_config(repo / "configs/training/ppo-256x1-g4-v8.yaml")
    fields.update(
        rounds=3,
        criticWarmupRounds=0,
        trainingSeed=20261220,
        groupsPerRound=2,
        groupSize=2,
        rolloutConcurrency=2,
        rolloutBatchSize=2,
        evaluation={"everyRounds": 2, "seeds": ["LAG1EVAL"], "greedy": True},
    )
    config = TrainingConfig.from_json(fields)
    model = _default_model_config()
    experiment = tmp_path / "lag1"
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model, config, experiment, emit=events.append, debug_validation=True))

    commits = _events_of_type(events, "rloo_round_committed")
    assert len(commits) == 3
    steps_per_round = min(config.rloo_options.update_minibatches, config.groups_per_round)
    # Round 1: cold start on-policy (behavior update 0 -> steps_per_round)
    assert commits[0]["behavior_optimizer_updates"] == 0
    assert commits[0]["optimizer_updates"] == steps_per_round
    # Round 2: lagged by 1 round (captured with behavior update 0 while round 1 committed)
    assert commits[1]["behavior_optimizer_updates"] == 0
    assert commits[1]["optimizer_updates"] == 2 * steps_per_round
    r2_summary = json_object(commits[1]["summary"], "summary")
    assert r2_summary["approx_kl"] is not None and r2_summary["approx_kl"] >= 0.0
    assert r2_summary["clip_fraction"] is not None
    # Round 3: after Round 2 evaluation drain, starts freshly on-policy
    assert commits[2]["behavior_optimizer_updates"] == 2 * steps_per_round
    assert commits[2]["optimizer_updates"] == 3 * steps_per_round
    panels = _events_of_type(events, "rloo_evaluation")
    assert any(panel["round"] == 2 for panel in panels)


def test_derive_owner_tag_perm_is_stateless_deterministic_across_rounds_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from autospire.training import online
    from autospire.training.online import train_online
    from autospire.training.online_runtime import _derive_owner_tag_perm

    seed = 20261225
    size = 128
    p1 = _derive_owner_tag_perm(seed, 1, size)
    p2 = _derive_owner_tag_perm(seed, 2, size)
    p3 = _derive_owner_tag_perm(seed, 3, size)

    # Valid permutations of 0..size-1 with deterministic stateless derivation.
    expected_sorted = torch.arange(size, dtype=torch.long)
    for perm in (p1, p2, p3):
        assert perm.dtype == torch.long and perm.shape == (size,)
        assert torch.equal(torch.sort(perm).values, expected_sorted)
    assert torch.equal(_derive_owner_tag_perm(seed, 1, size), p1)
    assert torch.equal(_derive_owner_tag_perm(seed, 2, size), p2)
    assert torch.equal(_derive_owner_tag_perm(seed, 3, size), p3)

    # Distinct across rounds and seeds.
    assert not torch.equal(p1, p2)
    assert not torch.equal(p2, p3)
    assert not torch.equal(p1, p3)
    assert not torch.equal(_derive_owner_tag_perm(seed + 1, 1, size), p1)

    # End-to-end resume regression guard: resuming at round 2 uses round 2's perm, never replaying round 1.
    from autospire.torch_model.recipe_policy import RecipePolicy

    seen_perms: list[torch.Tensor] = []
    real_install = online.install_actor_weights

    def record_install(actor_model, learner_model, *, owner_tag_perm=None):
        # The training actor carries RecipePolicy (with Critic) for sampling-time async Critic valuation.
        assert isinstance(actor_model, RecipePolicy)
        assert hasattr(actor_model, "critic")
        assert not hasattr(actor_model, "successor_head")
        assert isinstance(learner_model, RecipePolicy)
        if owner_tag_perm is not None:
            seen_perms.append(owner_tag_perm.detach().cpu().clone())
        return real_install(actor_model, learner_model, owner_tag_perm=owner_tag_perm)

    monkeypatch.setattr(online, "install_actor_weights", record_install)
    fields = _base_fields(rounds=1, trainingSeed=seed)
    model_path, training_path, _ = _write_configs(tmp_path, fields)
    experiment = tmp_path / "resume-perm"
    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints")

    asyncio.run(train_online(model_path, training_path, experiment, emit=lambda _: None))
    assert len(seen_perms) == 1
    assert torch.equal(seen_perms[0], _derive_owner_tag_perm(seed, 1, seen_perms[0].numel()))

    fields["rounds"] = 2
    training_path.write_text(json.dumps(fields))
    asyncio.run(train_online(model_path, training_path, experiment, emit=lambda _: None))
    assert len(seen_perms) == 2
    perm_size = seen_perms[1].numel()
    assert torch.equal(seen_perms[1], _derive_owner_tag_perm(seed, 2, perm_size))
    assert not torch.equal(seen_perms[1], seen_perms[0])


def test_online_training_async_pipeline_lag_zero_is_strictly_on_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    exp = tmp_path / "lag-zero"

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        asc = 0 if target is None or target.ascension is None else target.ascension
        return _Attempt({"seed": seed, "stop": "terminal"}, RecipeEpisode(run_id, (), (), _VICTORY, None, asc, policy_id))

    _install_stub_collector(monkeypatch, checkpoints=exp / "checkpoints", eval_attempt=eval_attempt)
    model_cfg = _default_model_config()
    cfg = TrainingConfig.from_json(_base_fields(
        rounds=3,
        asyncPipelineLag=0,
        evaluation={"everyRounds": 1, "seeds": ["EV1"]},
    ))
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_cfg, cfg, exp, emit=events.append))

    started = _events_of_type(events, "rloo_started")[0]
    assert started["async_pipeline_lag"] == 0
    commits = _events_of_type(events, "rloo_round_committed")
    assert len(commits) == 3
    assert [c["behavior_optimizer_updates"] for c in commits] == [0, 1, 2]
    assert [c["optimizer_updates"] for c in commits] == [1, 2, 3]
    eval_rounds = [e["round"] for e in _events_of_type(events, "rloo_evaluation_summary")]
    assert eval_rounds == [1, 2, 3]


def test_online_training_jit_proximal_mode_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    exp = tmp_path / "jit-proximal"
    _install_stub_collector(monkeypatch, checkpoints=exp / "checkpoints")

    model_cfg = _default_model_config()
    cfg = TrainingConfig.from_json(_base_fields(rounds=3, asyncPipelineLag=1, updateMinibatches=2))
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_cfg, cfg, exp, emit=events.append))

    commits = _events_of_type(events, "rloo_round_committed")
    assert [c["round"] for c in commits] == [1, 2, 3]


def test_actor_pause_recording_and_weight_bridge_eval_mode_restore_state() -> None:
    import torch

    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training._support import PolicyVersion
    from autospire.training.online import ActorWeightBridge
    from autospire.training.publication import TrainingState
    from kernels.torch_device import DeviceExecutor

    model_cfg = _default_model_config()

    async def _run() -> None:
        with DeviceExecutor("test-learner", torch.device("cpu")) as learner:
            learner_model = recipe_policy(_EMPTY_CATALOG.plan.table_size, model_cfg, critic_move_count=2, device="cpu")
            actor_model = recipe_policy(_EMPTY_CATALOG.plan.table_size, model_cfg, critic_move_count=2, device="cpu")
            async with RecipeActor(
                actor_model, width=2, concurrency=2, wait_seconds=0.001, work_limit=4096,
            ) as actor:
                bridge = ActorWeightBridge(
                    actor=actor,
                    learner_model=learner_model,
                    learner=learner,
                    ema=None,
                    training_seed=7,
                )
                state = TrainingState(
                    version=PolicyVersion(1, 2, "sess:2"), curriculum=None, ready=None, evaluated_round=0,
                )
                await bridge.install(state, perm_round=3)
                expected_perm = bridge.current_perm.clone()
                assert not torch.equal(expected_perm, bridge.identity_perm)

                actor.begin_critic_recording()
                actor.begin_streaming_tracking(initial_epoch=5)
                assert actor.record_critic_values is True
                assert actor._track_step_epochs is True

                async with bridge.eval_mode(state, preserve_streaming_state=True):
                    assert actor.record_critic_values is False
                    assert actor._track_step_epochs is False
                    assert torch.equal(actor.model.entities.owner_tag_perm, bridge.identity_perm)

                assert actor.record_critic_values is True
                assert actor._track_step_epochs is True
                assert torch.equal(actor.model.entities.owner_tag_perm, expected_perm)
                actor.stop_critic_recording()
                actor.stop_streaming_tracking()

    asyncio.run(_run())


@pytest.mark.parametrize("lag", [0, 1])
def test_non_streaming_forking_enabled_fails_fast(tmp_path: Path, lag: int) -> None:
    """Enabling Y-Tree forking with asyncPipelineLag < 2 must fail fast instead of silently ignoring config."""
    from autospire.training.online import train_configured_online

    fields = _base_fields(
        asyncPipelineLag=lag,
        groupSize=1,
        forking={"enabled": True, "maxBranches": 2},
    )
    cfg = TrainingConfig.from_json(fields)
    with pytest.raises(ValueError, match="asyncPipelineLag >= 2"):
        asyncio.run(train_configured_online(_default_model_config(), cfg, tmp_path / f"lag-{lag}", emit=lambda _: None))


def test_streaming_ytree_fork_children_never_pollute_failure_bank_curriculum_or_win_rates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fork children are strictly isolated from FailureBank, curriculum observations, and root win-rate stats."""
    from autospire.config import ModelConfig
    from autospire.training.failure_bank import FailureBank
    from autospire.training.online import train_configured_online

    recorded_episode_kinds: list[str] = []
    recorded_group_counts: list[int] = []
    orig_record_round = FailureBank.record_round

    def _spy_record_round(self: FailureBank, plans: Any, groups: Any) -> int:
        recorded_group_counts.append(len(groups))
        for grp in groups:
            for ep in grp.episodes:
                if ep is not None:
                    recorded_episode_kinds.append(ep.episode_kind)
        return orig_record_round(self, plans, groups)

    monkeypatch.setattr(FailureBank, "record_round", _spy_record_round)

    model_cfg = ModelConfig.from_json({
        "width": 16,
        "heads": 2,
        "sceneLayers": "A",
        "precision": "float32",
        "critic": {"layers": 1, "valueMax": 9.5},
    })
    fields: JSONObject = {
        "rounds": 2,
        "groupsPerRound": 4,
        "groupSize": 1,
        "trainingSeed": 777,
        "checkpointEveryRounds": 2,
        "asyncPipelineLag": 3,
        "restartFraction": 0.25,
        "rolloutConcurrency": 4,
        "rolloutBatchSize": 4,
        "rolloutCharacters": ["Ironclad"],
        "rolloutAscensions": {"Ironclad": 0},
        "learningRate": 0.001,
        "updateMinibatches": 2,
        "ppoEpochs": 1,
        "trainingMemoryBudgetMiB": 512,
        "forking": {
            "enabled": True,
            "maxBranches": 2,
            "minActionProb": 0.01,
            "maxTop1Prob": 0.99,
            "minEntropy": 0.0,
            "minFloor": 0,
            "maxAct": 3,
            "sceneWeights": {"combat": 0.6, "card_select": 0.9, "map": 0.9, "meta": 0.6},
            "maxForkBudgetFraction": 0.5,
            "maxFamilyLagRounds": 4,
        },
        "curriculum": {
            "initialAscension": 0,
            "frontierFraction": 1.0,
            "previousFraction": 0.0,
            "previewFraction": 0.0,
            "retentionFraction": 0.0,
            "promotionWinRate": 0.5,
            "cooldownRounds": 0,
        },
        "evaluation": {
            "everyRounds": 2,
            "greedy": True,
            "seeds": ["EV-ISO-1"],
        },
        "engine": {
            "fork": "vendor/spire-sim",
            "character": "Ironclad",
            "decisionBudget": 400,
            "timeoutSeconds": 15.0,
        },
    }
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(
        model_cfg, TrainingConfig.from_json(fields), tmp_path / "iso-exp", emit=events.append,
    ))

    # FailureBank saw exactly 4 root/restart groups per round and zero fork_child episodes.
    assert recorded_group_counts == [4, 4]
    assert recorded_episode_kinds and all(k in ("root", "restart") for k in recorded_episode_kinds)

    commits = _events_of_type(events, "rloo_round_committed")
    assert len(commits) == 2
    assert sum(int(json_object(c["summary"], "summary")["fork_steps"]) for c in commits) > 0  # type: ignore[arg-type]
    for c in commits:
        summary = json_object(c["summary"], "summary")
        openings = summary["by_opening"]
        assert isinstance(openings, list)
        total_opening_valid = sum(int(o["valid_runs"]) for o in openings if isinstance(o, dict))  # type: ignore[arg-type]
        restart_runs = int(summary["restart_runs"])  # type: ignore[arg-type]
        assert total_opening_valid + restart_runs == 4

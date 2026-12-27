"""Exercise online RLOO training lifecycles, curriculum progression, metrics, and store sync."""

from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import replace
from math import inf
from pathlib import Path
from threading import Event, Thread, current_thread, get_ident
from unittest.mock import AsyncMock, Mock

import pytest

from autospire.config import (
    CriticConfig,
    ModelConfig,
    TrainingConfig,
    integer,
    read_config,
    real,
    scene_feed_forward_width,
)
from autospire.critic_inputs import CriticInputs
from autospire.engine import EffectiveStart, EngineOptions, RunTarget
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeVocabulary
from autospire.rollouts import recipe_collection
from autospire.rollouts.qualification import (
    GroupPlan,
    SlotReport,
    qualified_scores,
)
from autospire.rollouts.recipe_collection import (
    EvaluationRun,
    RecipeCollector,
    RecipeEpisode,
    RecipeEvaluation,
    RecipeGroupResult,
    RecipeRoundResult,
    _Attempt,
)
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    NativeMilestones,
    native_score,
)
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointMetadata,
    load_checkpoint,
)
from autospire.training.checkpoint_store import restore_checkpoint
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.curriculum import CurriculumObservation, CurriculumState


def _empty_catalog() -> InstalledVocabulary:
    stub = object.__new__(InstalledVocabulary)
    stub.plan = FrozenVocabulary("TEST-VOCAB", b"{}", 8, (), ())
    return stub


_FIXTURE_RLOO = Path(__file__).with_name("fixtures") / "rloo.json"
_EMPTY_CATALOG = _empty_catalog()
_DEFEAT = ArchiveOutcome("defeat", "run_ended_defeat")
_VICTORY = ArchiveOutcome("victory", "native")


def _decision(
    vocabulary_id: str, table_size: int, revision: str, index: int,
    *, previous: DecisionRecipes | None = None, pairs: tuple[tuple[int, int], ...] | None = None,
) -> DecisionRecipes:
    from tests.autospire.conftest import native_decision

    del vocabulary_id, table_size
    return native_decision(
        revision,
        [[index]],
        sections=(("hand", 1),),
        actions=(
            RecipeAction("end_turn", 0, ()),
            RecipeAction("leave_room", 1, ()),
        ),
        previous=previous,
        pairs=pairs,
    )


def _base_fields(**overrides: JSONValue) -> JSONObject:
    fields = read_config(_FIXTURE_RLOO)
    fields.update({
        "rounds": 1, "groupsPerRound": 2, "groupSize": 2, "rolloutConcurrency": 1,
        "differenceGradCap": 0.2, "evaluation": None,
        **overrides,
    })
    return fields


def _default_model_config() -> ModelConfig:
    return ModelConfig(16, 2, "A | B", critic=CriticConfig(layers=1, act_boss_heads=4))


def _write_configs(
    tmp_path: Path, fields: JSONObject, model_config: ModelConfig | None = None,
) -> tuple[Path, Path, ModelConfig]:
    config = _default_model_config() if model_config is None else model_config
    model_path = tmp_path / "model.json"
    training_path = tmp_path / "training.json"
    model_path.write_text(json.dumps(config.to_json()))
    training_path.write_text(json.dumps(fields))
    return model_path, training_path, config


def _assert_local_checkpoint(directory: Path, current: int) -> None:
    assert sorted(path.name for path in directory.iterdir()) == ["model.json", f"round-{current}", "training.json"]
    assert (directory / f"round-{current}" / "checkpoint.json").is_file()


def _assert_journal_matches(experiment: Path, events: Sequence[JSONValue]) -> list[JSONObject]:
    journal = [json_object(json.loads(line), "journal event")
               for line in (experiment / "events.jsonl").read_text().splitlines()]
    assert journal == [
        event for event in events if isinstance(event, dict)
        and event["type"] not in ("rloo_rollout_progress", "rloo_evaluation_progress")
    ]
    assert all(isinstance(event["timestamp"], str) and event["timestamp"].endswith("+00:00") for event in journal)
    return journal


def _events_of_type(events: Sequence[JSONValue], event_type: str) -> list[JSONObject]:
    return [event for event in events if isinstance(event, dict) and event.get("type") == event_type]


def _install_stub_collector(
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkpoints: Path,
    critic_move_id: Callable[[], str] = lambda: "f" * 64,
    expected_debug_validation: bool = False,
    expected_successor: bool | None = None,
    qualified_groups: Collection[int] = frozenset({1}),
    no_update_rounds: Collection[int] = frozenset(),
    before_group: Callable[[int, int, GroupPlan], Awaitable[None]] | None = None,
    logp_bias: Callable[[int, int, int], float] | None = None,
    eval_attempt: Callable[[str, str, str, RunTarget | None], Awaitable[_Attempt]] | None = None,
    qualified_ids: list[str] | None = None,
) -> AsyncMock:
    acquire = AsyncMock()

    class StubCollector(RecipeCollector):
        async def load_catalog(self) -> InstalledVocabulary:
            return _EMPTY_CATALOG

        async def bind_critic_vocabulary(self, vocabulary: RecipeVocabulary) -> tuple[str, int]:
            assert self._collect_critic_inputs
            return critic_move_id(), 2

        async def collect_recipes(
            self, panels, seeds, *, vocabulary, policy_id, on_run_finished, on_panel_finished, **kwargs,
        ) -> None:
            assert eval_attempt is not None
            assert kwargs["debug_validation"] == expected_debug_validation
            for panel, (output, target) in enumerate(panels):
                output.mkdir(parents=True, exist_ok=True)
                rows = []
                runs = []
                for index, seed in enumerate(seeds, 1):
                    attempt = await eval_attempt(seed, f"eval-{index}", policy_id, target)
                    rows.append(attempt.row)
                    run = attempt.run
                    runs.append(EvaluationRun(run.run_id, run.outcome, run.progress, run.ascension) if run else None)
                    on_run_finished(panel, index)
                manifest = recipe_collection._manifest(rows, 0.0, policy_id, vocabulary)
                manifest.update(seeds=list(seeds), lanes=[{"lane": 1, "episodes": rows}])
                recipe_collection.write_json(output / "summary.json", manifest)
                on_panel_finished(panel, RecipeEvaluation(manifest, tuple(runs)))

        async def collect_recipe_round(
            self, output: Path, plans: Sequence[GroupPlan], *, vocabulary: RecipeVocabulary,
            decision_budget: int, policy_id: str, actor: RecipeActor,
            rollout_concurrency: int | None = None, debug_validation: bool = False,
            on_slot_finished: Callable[[int], None] | None = None,
            write_summary: Callable[[Path, JSONObject], None] = recipe_collection.write_json,
            opening_priority: object = None, need_successor: bool,
        ) -> RecipeRoundResult:
            assert rollout_concurrency is not None
            assert debug_validation == expected_debug_validation
            if expected_successor is not None:
                assert need_successor is expected_successor
            assert self._collect_critic_inputs
            results: list[RecipeGroupResult] = []
            completed = 0
            actor.set_producers(rollout_concurrency)
            evidence: list[JSONValue] = [None] * len(plans)
            for index, plan in enumerate(plans):
                assert plan.policy_id == policy_id and decision_budget >= 1
                round_index = int(plan.start.seed.split("-")[2])
                assert not (checkpoints / f"round-{round_index}").exists()
                if before_group is not None:
                    try:
                        await before_group(round_index, index, plan)
                    except asyncio.CancelledError:
                        write_summary(output / "groups.json", {"groups": evidence})
                        raise
                has_scores = index in qualified_groups
                no_update = round_index in no_update_rounds
                episodes: list[RecipeEpisode] = []
                reports: list[SlotReport] = []
                for slot in plan.slots:
                    from tests.autospire.conftest import native_step

                    before = _decision(vocabulary.message.vocabulary_id, vocabulary.table_size, "before", 0)
                    after = _decision(
                        vocabulary.message.vocabulary_id, vocabulary.table_size, "after", 1,
                        previous=before, pairs=((0, 0),),
                    )
                    sample = await actor(slot.run_id, before, (), slot.seed(0))
                    assert len(sample) == 3
                    ordinal, logp, prepared = sample
                    step = native_step(before, after, ordinal, prepared=prepared)
                    progress_rank = 1 if no_update else slot.group_slot + 1
                    progress = NativeMilestones((progress_rank, 0, 0), (0, 0, 0)) if has_scores else None
                    if has_scores:
                        if qualified_ids is not None:
                            qualified_ids.append(slot.run_id)
                        if logp_bias is not None:
                            logp += logp_bias(round_index, index, slot.group_slot)
                    episode = RecipeEpisode(
                        slot.run_id, () if no_update else (step,), () if no_update else (logp,),
                        _DEFEAT, progress, plan.start.ascension, policy_id,
                        critic_inputs=() if no_update else (CriticInputs(before.revision, None, None, None, None, None),),
                        critic_credit=() if no_update else (CriticCreditStep(0.0, True, 1),),
                    )
                    episodes.append(episode)
                    reports.append(SlotReport(
                        slot, "terminal", 1, 1, _DEFEAT, native_score(progress, plan.start.ascension),
                        None if has_scores else "unknown_score",
                    ))
                    completed += 1
                    assert on_slot_finished is not None
                    on_slot_finished(completed)
                evidence[index] = {"seed": plan.start.seed}
                group = RecipeGroupResult({}, tuple(reports), tuple(episodes), qualified_scores(plan, reports))
                results.append(group)
            write_summary(output / "groups.json", {"groups": evidence})
            return RecipeRoundResult(tuple(results), {"jobs": completed})

    monkeypatch.setattr(recipe_collection, "RecipeCollector", StubCollector)
    return acquire


def _collection(
    seed: str, character: str, ascension: int,
    runs: list[tuple[str, NativeMilestones | None, str | None]],
) -> tuple[GroupPlan, RecipeGroupResult]:
    start = EffectiveStart(seed, character, ascension)
    plan = GroupPlan.create(start, policy_id="policy", group_size=len(runs), policy_seed=0)
    episodes: list[RecipeEpisode] = []
    reports: list[SlotReport] = []
    for slot, (result, progress, failure_code) in zip(plan.slots, runs, strict=True):
        outcome = ArchiveOutcome(result, "native")
        episode = RecipeEpisode(slot.run_id, (), (), outcome, progress, ascension, plan.policy_id)
        episodes.append(episode)
        reports.append(SlotReport(
            slot, "terminal", 1, 1, outcome, native_score(progress, ascension), failure_code,
        ))
    return plan, RecipeGroupResult({}, tuple(reports), tuple(episodes), qualified_scores(plan, reports))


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
        episode = RecipeEpisode(run_id, (), (), _DEFEAT, NativeMilestones((1, 0, 0), (0, 0, 0)), 0, policy_id)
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
            "attempts": 2, "character": "Ironclad", "target_ascension": 0,
        }
        for count in (1, 2)
    ]
    eval_event, = _events_of_type(journal, "rloo_evaluation")
    assert eval_event["verified_terminal_runs"] == 1
    assert eval_event["character"] == "Ironclad"
    assert eval_event["target_ascension"] == 0
    assert eval_event["ascension"] == 0

    report, = experiment.glob("rollouts/attempt-*/metrics.json")
    data = read_config(report)
    batching = json_object(data["onlineRecipeBatching"], "round batching")
    assert batching["native_pool_cumulative"] == {"jobs": 4}
    assert 0 <= data["summary"]["qualification_seconds"] <= data["captureAndQualificationWallSeconds"]
    groups = _events_of_type(journal, "rloo_group")
    assert len(groups) == 2 and all("batching" not in group for group in groups)
    assert [group["group"] for group in groups] == [1, 2]
    assert all(group["path"] == str(report.parent / "groups.json") for group in groups)
    row = json_object(data["summary"], "RLOO update")
    assert row["did_update"] is True
    assert row["policy_objective_decision_count"] == 2
    assert row["difference_decision_count"] == 4
    assert row["difference_only_decision_count"] == 2
    summary = json_object(published[0]["summary"], "RLOO round summary")
    assert summary["planned_runs"] == 4 and summary["valid_runs"] == 2
    assert summary["nonzero_advantage_fraction"] == 1.0


def test_lagged_capture_keeps_successors_until_annealing_is_known_to_be_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training import online

    model, training, _ = _write_configs(
        tmp_path, _base_fields(rounds=3, differenceMinColdStartRounds=1, differenceAnnealRounds=1),
    )
    experiment = tmp_path / "anneal"
    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints")
    collect = recipe_collection.RecipeCollector.collect_recipe_round
    committed = online._committed_state
    requested = []

    async def record(self, *args, **kwargs):
        requested.append(kwargs["need_successor"])
        return await collect(self, *args, **kwargs)

    def trigger(*args, **kwargs):
        state = committed(*args, **kwargs)
        return replace(state, adaptive_schedules=replace(state.adaptive_schedules, diff_anneal_triggered_round=1))

    monkeypatch.setattr(recipe_collection.RecipeCollector, "collect_recipe_round", record)
    monkeypatch.setattr(online, "_committed_state", trigger)
    events = []
    asyncio.run(online.train_online(model, training, experiment, emit=events.append))
    assert requested == [True, True, False]
    updates = _events_of_type(events, "rloo_round_committed")
    assert [event["summary"]["difference_decision_count"] for event in updates] == [4, 0, 0]


def test_online_training_commits_auxiliary_only_round_and_rejects_ineligible_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_online

    aux_dir = tmp_path / "auxiliary"
    aux_dir.mkdir()
    model_path, training_path, _ = _write_configs(aux_dir, _base_fields(differenceGradCap=0.2))
    aux_experiment = aux_dir / "experiment"
    _install_stub_collector(monkeypatch, checkpoints=aux_experiment / "checkpoints", qualified_groups=set(), expected_successor=True)
    aux_events: list[JSONValue] = []
    asyncio.run(train_online(model_path, training_path, aux_experiment, emit=aux_events.append))

    aux_journal = _assert_journal_matches(aux_experiment, aux_events)
    published = _events_of_type(aux_journal, "rloo_round_committed")
    assert len(published) == 1
    _assert_local_checkpoint(aux_experiment / "checkpoints", 1)
    report, = aux_experiment.glob("rollouts/attempt-*/metrics.json")
    row = json_object(read_config(report)["summary"], "RLOO update")
    assert row["did_update"] is True
    assert row["policy_objective_decision_count"] == 0
    assert row["difference_decision_count"] == row["difference_only_decision_count"] == 4
    summary = json_object(published[0]["summary"], "RLOO round summary")
    assert summary["valid_runs"] == 0 and summary["nonzero_advantage_fraction"] is None

    ineligible_dir = tmp_path / "ineligible"
    ineligible_dir.mkdir()
    model_path, training_path, _ = _write_configs(ineligible_dir, _base_fields(differenceGradCap=0.0))
    ineligible_experiment = ineligible_dir / "experiment"
    _install_stub_collector(monkeypatch, checkpoints=ineligible_experiment / "checkpoints", qualified_groups=set(), expected_successor=False)
    ineligible_events: list[JSONValue] = []
    with pytest.raises(ValueError, match="No eligible RLOO group or usable successor targets"):
        asyncio.run(train_online(model_path, training_path, ineligible_experiment, emit=ineligible_events.append))

    ineligible_journal = _assert_journal_matches(ineligible_experiment, ineligible_events)
    assert not _events_of_type(ineligible_journal, "rloo_round_committed")
    assert [(e["round"], e["reason"]) for e in _events_of_type(ineligible_journal, "rloo_checkpoint_saved")] == [
        (0, "initial"),
    ]
    _assert_local_checkpoint(ineligible_experiment / "checkpoints", 0)
    assert load_checkpoint(ineligible_experiment / "checkpoints", 0).metadata.optimizer_updates == 0
    assert not list(ineligible_experiment.glob("rollouts/attempt-*/metrics.json"))


def test_online_training_cancellation_during_collection_keeps_initial_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_online

    model_path, training_path, _ = _write_configs(tmp_path, _base_fields())
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"

    async def cancel_second_group(_round_index: int, group_index: int, _plan: GroupPlan) -> None:
        if group_index == 1:
            raise asyncio.CancelledError

    _install_stub_collector(
        monkeypatch, checkpoints=checkpoints, qualified_groups=set(), before_group=cancel_second_group,
    )
    events: list[JSONValue] = []
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(train_online(model_path, training_path, experiment, emit=events.append))

    journal = _assert_journal_matches(experiment, events)
    assert len(_events_of_type(journal, "rloo_stopping")) == 1
    assert not _events_of_type(journal, "rloo_round_committed")
    assert [(e["round"], e["reason"]) for e in _events_of_type(journal, "rloo_checkpoint_saved")] == [(0, "initial")]
    _assert_local_checkpoint(checkpoints, 0)
    assert load_checkpoint(checkpoints, 0).metadata.optimizer_updates == 0
    first, second = read_config(experiment / "rollouts/attempt-1/groups.json")["groups"]
    assert first["seed"].endswith("-1-1") and second is None
    assert not list(experiment.glob("rollouts/attempt-*/metrics.json"))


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


def test_online_training_updates_critic_weights_and_enforces_vocabulary_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from autospire.training.online import train_online

    model_config = _default_model_config()
    model_path, training_path, _ = _write_configs(tmp_path, _base_fields(), model_config)
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    move_id = "f" * 64
    initial_weights: torch.Tensor | None = None

    async def snapshot_initial(_round_index: int, group_index: int, _plan: GroupPlan) -> None:
        nonlocal initial_weights
        if group_index == 0:
            initial_weights = load_checkpoint(checkpoints, 0).weights["critic.readout.weight"]

    _install_stub_collector(
        monkeypatch, checkpoints=checkpoints, critic_move_id=lambda: move_id, before_group=snapshot_initial,
    )
    events: list[JSONValue] = []
    asyncio.run(train_online(model_path, training_path, experiment, emit=events.append))

    journal = _assert_journal_matches(experiment, events)
    published, = _events_of_type(journal, "rloo_round_committed")
    report, = experiment.glob("rollouts/attempt-*/metrics.json")
    report_fields = read_config(report)
    assert "sceneCompile" in report_fields and "sceneCompileAfterCapture" not in report_fields
    updated = load_checkpoint(checkpoints, 1)
    assert updated.metadata.model_configuration == model_config.to_json()
    assert updated.metadata.vocabulary["criticMoveVocabularyID"] == move_id
    assert updated.metadata.vocabulary["criticMoveCount"] == 2
    assert updated.weights["critic.enemy_move.weight"].shape == (2, model_config.width)
    assert initial_weights is not None
    assert not torch.equal(initial_weights, updated.weights["critic.readout.weight"])
    assert updated.weights["scene.blocks.0.feed_forward_out.weight"].shape == (16, scene_feed_forward_width(16))

    summary = json_object(published["summary"], "RLOO round summary")
    assert summary["critic_decisions"] == 2
    value_loss = summary["critic_value_loss"]
    assert isinstance(value_loss, float) and value_loss > 0
    combat_loss = summary["critic_combat_value_loss"]
    assert isinstance(combat_loss, float) and combat_loss > 0
    assert summary["critic_combat_decisions"] == 2
    assert summary["critic_between_combat_value_loss"] is None
    assert summary["critic_between_combat_decisions"] == 0

    resume_events: list[JSONValue] = []
    asyncio.run(train_online(model_path, training_path, experiment, emit=resume_events.append))
    resumed, completed = resume_events
    assert isinstance(resumed, dict)
    assert isinstance(completed, dict) and completed["type"] == "rloo_completed"
    assert resumed["completed_rounds"] == 1
    assert resumed["critic_move_vocabulary_id"] == move_id
    assert resumed["combat_policy_share"] == 0.65
    assert resumed["difference_grad_cap"] == 0.2

    # Changing critic move vocabulary ID without embedded moves for migration must reject resume.
    move_id = "0" * 64
    resume_events.clear()
    with pytest.raises(CheckpointError, match="critic move vocabulary mismatch"):
        asyncio.run(train_online(model_path, training_path, experiment, emit=resume_events.append))


def test_online_training_preserves_lr_schedule_across_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_online

    fields = _base_fields(
        rounds=2, differenceGradCap=0.0, learningRateSchedule="linear", warmupUpdates=2, decayUpdates=3,
    )
    model_path, training_path, _ = _write_configs(tmp_path, fields)
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    monkeypatch.setattr("autospire.training.publication._DEFAULT_CHECKPOINT_EVERY_ROUNDS", 1)

    async def check_periodic_checkpoint(round_index: int, _group_index: int, _plan: GroupPlan) -> None:
        if round_index == 2:
            # Under lag=1, round 1 commits concurrently with round 2 capture; round-0 is still latest at start.
            assert (checkpoints / "round-0").is_dir() or (checkpoints / "round-1").is_dir()

    _install_stub_collector(
        monkeypatch, checkpoints=checkpoints, no_update_rounds={1}, before_group=check_periodic_checkpoint,
    )
    events: list[JSONValue] = []
    asyncio.run(train_online(model_path, training_path, experiment, emit=events.append))

    fields["rounds"] = 3
    training_path.write_text(json.dumps(fields))
    asyncio.run(train_online(model_path, training_path, experiment, emit=events.append))

    journal = _assert_journal_matches(experiment, events)
    started = _events_of_type(journal, "rloo_started")
    published = _events_of_type(journal, "rloo_round_committed")
    summaries = [json_object(event["summary"], "RLOO round summary") for event in published]
    assert [event["round"] for event in published] == [1, 2, 3]
    assert [(e["round"], e["reason"]) for e in _events_of_type(journal, "rloo_checkpoint_saved")] == [
        (0, "initial"), (1, "periodic"), (2, "final"), (3, "final"),
    ]
    assert started[1]["policy_id"] == published[1]["policy_id"]
    assert published[0]["policy_id"] == started[0]["policy_id"]
    assert published[0]["optimizer_updates"] == 0
    assert summaries[0]["did_update"] is False and "learning_rate" not in summaries[0]

    resumed = load_checkpoint(checkpoints, 3)
    rate = real(fields, "learningRate")
    assert resumed.optimizer_state["optimizer.step"].item() == 2
    assert resumed.metadata.optimizer_updates == 2
    assert [summary["learning_rate"] for summary in summaries[1:]] == pytest.approx([rate / 2, rate])
    assert resumed.metadata.optimizer_configuration["learningRateSchedule"] == "linear"
    assert resumed.metadata.optimizer_configuration["warmupUpdates"] == 2
    assert resumed.metadata.optimizer_configuration["decayUpdates"] == 3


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
        assert batch.groups and batch.auxiliary
        release(batch)
        assert not batch.groups and not batch.auxiliary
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

    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints")
    monkeypatch.setattr(online, "_round_objectives", observe_objectives)
    monkeypatch.setattr(online, "train_rloo", observe_train)
    monkeypatch.setattr(online, "gc", Mock(wraps=gc, collect=collect))
    monkeypatch.setattr(online_runtime._OnlineBatch, "release", observe_release)
    asyncio.run(online.train_online(model, training, experiment, emit=observe_event))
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


def test_online_training_saves_interrupt_checkpoint_after_committed_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_online

    model_path, training_path, _ = _write_configs(tmp_path, _base_fields(rounds=3, differenceGradCap=0.0))
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    operation_task: asyncio.Task[object] | None = None

    async def interrupt_round_2(round_index: int, _group_index: int, _plan: GroupPlan) -> None:
        if round_index != 2:
            return
        assert operation_task is not None
        _assert_local_checkpoint(checkpoints, 0)
        operation_task.cancel()
        await asyncio.sleep(0)

    _install_stub_collector(monkeypatch, checkpoints=checkpoints, before_group=interrupt_round_2)
    events: list[JSONValue] = []

    async def operation() -> None:
        nonlocal operation_task
        operation_task = asyncio.current_task()
        await train_online(model_path, training_path, experiment, emit=events.append)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(operation())

    journal = _assert_journal_matches(experiment, events)
    assert len(_events_of_type(journal, "rloo_stopping")) == 1
    published = _events_of_type(journal, "rloo_round_committed")
    assert [event["round"] for event in published] == [1]
    assert published[0]["checkpoint"] is None
    assert [(e["round"], e["reason"]) for e in _events_of_type(journal, "rloo_checkpoint_saved")] == [
        (0, "initial"), (1, "interrupt"),
    ]
    _assert_local_checkpoint(checkpoints, 1)
    saved = load_checkpoint(checkpoints, 1)
    assert saved.metadata.online_policy_id == published[0]["policy_id"]
    assert saved.metadata.optimizer_updates == 1
    assert saved.optimizer_state["optimizer.step"].item() == 1
    assert [read_config(path)["round"] for path in sorted(experiment.glob("rollouts/attempt-*/attempt.json"))] == [1, 2]


@pytest.mark.parametrize("throttled", [True, False])
def test_interrupt_syncs_only_the_unconfirmed_local_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, throttled: bool,
) -> None:
    from autospire.training import online

    experiment = tmp_path / "run"
    checkpoints = experiment / "checkpoints"
    monkeypatch.setattr("autospire.training.publication._DEFAULT_CHECKPOINT_EVERY_ROUNDS", 1)
    uploads: list[tuple[int, str]] = []

    class Store:
        directory = "s3://example/checkpoints"

        def sync(self, checkpoint: CheckpointMetadata, *, reason: str) -> bool:
            uploads.append((checkpoint.completed_rounds, reason))
            return reason != "initial" and not (throttled and reason == "periodic" and checkpoint.completed_rounds == 2)

    async def interrupt(round_index: int, _group: int, _plan: GroupPlan) -> None:
        if round_index == 3:
            raise asyncio.CancelledError

    _install_stub_collector(monkeypatch, checkpoints=checkpoints, before_group=interrupt)
    events: list[JSONValue] = []
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(online.train_configured_online(
            _default_model_config(), TrainingConfig.from_json(_base_fields(rounds=3)), experiment,
            checkpoint_store=Store(), emit=events.append,
        ))

    assert uploads == [(0, "initial"), (1, "periodic"), (2, "periodic")] + ([(2, "interrupt")] if throttled else [])
    assert [e["round"] for e in _events_of_type(events, "rloo_checkpoint_saved")] == [0, 1, 2]
    assert [e["round"] for e in _events_of_type(events, "rloo_checkpoint_synced")] == [1, 2]


def test_periodic_mirror_sync_runs_asynchronously_and_protects_local_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from autospire.training import online

    experiment = tmp_path / "async-mirror"
    checkpoints = experiment / "checkpoints"
    monkeypatch.setattr("autospire.training.publication._DEFAULT_CHECKPOINT_EVERY_ROUNDS", 1)

    round1_started = threading.Event()
    allow_round1_finish = threading.Event()
    round1_dir_existed_at_finish: list[bool] = []
    round2_started_while_round1_uploading: list[bool] = []

    class SlowStore:
        directory = "s3://example/checkpoints"

        def sync(self, checkpoint: CheckpointMetadata, *, reason: str) -> bool:
            if checkpoint.completed_rounds == 1 and reason == "periodic":
                round1_started.set()
                assert allow_round1_finish.wait(timeout=10.0)
                round1_dir_existed_at_finish.append(checkpoint.directory.is_dir())
            return reason != "initial"

    async def before_group(round_index: int, _group: int, _plan: GroupPlan) -> None:
        if round_index == 2:
            # Round 2 must start without waiting for round 1's slow S3 upload.
            round2_started_while_round1_uploading.append(not allow_round1_finish.is_set())
        if round_index == 3 and _group == 0:
            # Under lag=1, round 1 has saved locally and is still uploading while round 2 commits concurrently.
            assert await asyncio.to_thread(round1_started.wait, 5.0)
            assert (checkpoints / "round-1").is_dir()
            allow_round1_finish.set()

    _install_stub_collector(monkeypatch, checkpoints=checkpoints, before_group=before_group)
    events: list[JSONValue] = []
    asyncio.run(online.train_configured_online(
        _default_model_config(), TrainingConfig.from_json(_base_fields(rounds=3)), experiment,
        checkpoint_store=SlowStore(), emit=events.append,
    ))

    assert round2_started_while_round1_uploading and all(round2_started_while_round1_uploading)
    assert round1_dir_existed_at_finish == [True]
    assert not (checkpoints / "round-1").exists()
    assert (checkpoints / "round-3").is_dir()
    assert [e["round"] for e in _events_of_type(events, "rloo_checkpoint_synced")] == [1, 2, 3]


def test_online_training_evaluation_round_advances_curriculum_and_skips_reevaluation_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    fields = _base_fields(
        rounds=1,
        rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"promotionWinRate": 0.5, "consecutivePasses": 1},
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    )
    model_config = _default_model_config()
    configuration = TrainingConfig.from_json(fields)
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    eval_calls: list[tuple[str, int, str]] = []

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None
        # Curriculum evaluation defers publishing round-1 until evaluation advances curriculum state.
        assert not (checkpoints / "round-1").exists()
        ascension = target.ascension or 0
        eval_calls.append((target.character, ascension, seed))
        won = target.character == "Ironclad"
        progress = NativeMilestones((16, 16, 14), (1, 1, 1)) if won else NativeMilestones((5, 0, 0), (0, 0, 0))
        episode = RecipeEpisode(run_id, (), (), _VICTORY if won else _DEFEAT, progress, ascension, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(monkeypatch, checkpoints=checkpoints, eval_attempt=eval_attempt)
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_config, configuration, experiment, emit=events.append))

    journal = _assert_journal_matches(experiment, events)
    committed, = _events_of_type(journal, "rloo_round_committed")
    assert committed["checkpoint"] is None
    promoted = _events_of_type(journal, "rloo_curriculum_promoted")
    assert len(promoted) == 1
    assert promoted[0]["character"] == "Ironclad"
    assert promoted[0]["previous_ascension"] == 0 and promoted[0]["ascension"] == 1
    assert [(e["round"], e["reason"]) for e in _events_of_type(journal, "rloo_checkpoint_saved")] == [
        (0, "initial"), (1, "final"),
    ]
    assert len(eval_calls) == 4

    saved = load_checkpoint(checkpoints, 1).metadata
    assert saved.evaluated_round == 1
    assert saved.curriculum_state is not None
    progress = json_object(saved.curriculum_state["progress"], "curriculum progress")
    assert json_object(progress["Ironclad"], "Ironclad")["ascension"] == 1
    assert json_object(progress["Silent"], "Silent")["ascension"] == 0

    # Remove disk evaluation receipts to prove resume skips evaluation via checkpoint evaluated_round.
    shutil.rmtree(experiment / "evaluation")
    resume_events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_config, configuration, experiment, emit=resume_events.append))

    assert len(eval_calls) == 4
    assert not _events_of_type(resume_events, "rloo_evaluation")
    assert not _events_of_type(resume_events, "rloo_evaluation_restored")
    assert not _events_of_type(resume_events, "rloo_curriculum_promoted")
    resumed = load_checkpoint(checkpoints, 1).metadata
    assert resumed == saved


def test_failed_final_evaluation_keeps_committed_policy_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training import online

    run = tmp_path / "run"
    checkpoints = run / "checkpoints"
    configuration = TrainingConfig.from_json(_base_fields(evaluation={"everyRounds": 1, "seeds": ["EVAL01"]}))
    _install_stub_collector(monkeypatch, checkpoints=checkpoints)
    evaluate = AsyncMock(side_effect=RuntimeError("evaluation failed"))
    monkeypatch.setattr(online, "evaluate_recipes", evaluate)
    events: list[JSONValue] = []
    with pytest.raises(RuntimeError, match="evaluation failed"):
        asyncio.run(online.train_configured_online(_default_model_config(), configuration, run, emit=events.append))

    before = load_checkpoint(checkpoints, 1).metadata
    assert before.evaluated_round == 0 and before.optimizer_updates == 1
    assert before.online_policy_id == _events_of_type(events, "rloo_round_committed")[0]["policy_id"]
    evaluate.side_effect = None
    evaluate.return_value = []
    events.clear()
    asyncio.run(online.train_configured_online(_default_model_config(), configuration, run, emit=events.append))
    assert evaluate.await_count == 2
    assert not _events_of_type(events, "rloo_round_committed")
    after = load_checkpoint(checkpoints, 1).metadata
    assert after.evaluated_round == 1
    assert after.online_policy_id == before.online_policy_id and after.optimizer_updates == before.optimizer_updates


def test_interrupt_during_final_evaluation_sync_keeps_the_confirmed_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    run = tmp_path / "run"
    configuration = TrainingConfig.from_json(_base_fields(evaluation={"everyRounds": 1, "seeds": ["EVAL01"]}))
    uploads: list[tuple[int, int, str]] = []
    started = asyncio.Event()
    resume = Event()
    events: list[JSONValue] = []

    async def evaluate(seed: str, run_id: str, policy_id: str, _target: RunTarget | None) -> _Attempt:
        episode = RecipeEpisode(run_id, (), (), _DEFEAT, NativeMilestones((1, 0, 0), (0, 0, 0)), 0, policy_id)
        return _Attempt({"seed": seed}, episode)

    _install_stub_collector(monkeypatch, checkpoints=run / "checkpoints", eval_attempt=evaluate)

    async def interrupt() -> None:
        loop = asyncio.get_running_loop()

        class Store:
            directory = "s3://example/checkpoints"

            def sync(self, checkpoint: CheckpointMetadata, *, reason: str) -> bool:
                uploads.append((checkpoint.completed_rounds, checkpoint.evaluated_round, reason))
                if reason == "final":
                    loop.call_soon_threadsafe(started.set)
                    assert resume.wait(5)
                return reason != "initial"

        task = asyncio.create_task(train_configured_online(
            _default_model_config(), configuration, run, checkpoint_store=Store(), emit=events.append,
        ))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
        finally:
            resume.set()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(interrupt())
    assert uploads == [(0, 0, "initial"), (1, 1, "final")]
    assert load_checkpoint(run / "checkpoints", 1).metadata.evaluated_round == 1
    assert [e["round"] for e in _events_of_type(events, "rloo_checkpoint_synced")] == [1]


def test_online_training_resumes_interrupted_evaluation_and_overwrites_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    fields = _base_fields(
        rounds=1,
        rolloutCharacters=["Ironclad"],
        curriculum={"promotionWinRate": 0.5, "consecutivePasses": 1},
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    )
    model_config = _default_model_config()
    configuration = TrainingConfig.from_json(fields)
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    operation_task: asyncio.Task[object] | None = None
    should_cancel = True
    cancelled_once = False
    completed_evals: list[str] = []

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        nonlocal cancelled_once
        assert target is not None
        if should_cancel and not cancelled_once:
            cancelled_once = True
            assert operation_task is not None
            operation_task.cancel()
            await asyncio.Future[None]()
        completed_evals.append(seed)
        episode = RecipeEpisode(
            run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), target.ascension or 0, policy_id,
        )
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(monkeypatch, checkpoints=checkpoints, eval_attempt=eval_attempt)
    first_events: list[JSONValue] = []

    async def first_run() -> None:
        nonlocal operation_task
        operation_task = asyncio.current_task()
        await train_configured_online(model_config, configuration, experiment, emit=first_events.append)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(first_run())

    before_resume = load_checkpoint(checkpoints, 1).metadata
    assert before_resume.completed_rounds == 1
    assert before_resume.evaluated_round == 0
    assert before_resume.curriculum_state is not None
    before_progress = json_object(before_resume.curriculum_state["progress"], "curriculum progress")
    assert json_object(before_progress["Ironclad"], "Ironclad")["ascension"] == 0
    assert not completed_evals

    should_cancel = False
    resume_events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_config, configuration, experiment, emit=resume_events.append))

    assert completed_evals == ["EVAL01", "EVAL02"]
    promoted = _events_of_type(resume_events, "rloo_curriculum_promoted")
    assert len(promoted) == 1
    assert promoted[0]["character"] == "Ironclad" and promoted[0]["ascension"] == 1
    assert [(e["round"], e["reason"]) for e in _events_of_type(resume_events, "rloo_checkpoint_saved")] == [
        (1, "final"),
    ]
    after_resume = load_checkpoint(checkpoints, 1).metadata
    assert after_resume.completed_rounds == 1
    assert after_resume.evaluated_round == 1
    assert after_resume.online_policy_id == before_resume.online_policy_id
    assert after_resume.curriculum_state is not None
    after_progress = json_object(after_resume.curriculum_state["progress"], "curriculum progress")
    assert json_object(after_progress["Ironclad"], "Ironclad")["ascension"] == 1


def test_online_training_syncs_checkpoints_to_store_including_same_round_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    fields = _base_fields(
        rounds=1,
        rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"promotionWinRate": 0.5, "consecutivePasses": 1},
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    )
    model_config = _default_model_config()
    configuration = TrainingConfig.from_json(fields)
    experiment = tmp_path / "experiment"
    store_dir = tmp_path / "store"
    operation_task: asyncio.Task[object] | None = None
    should_cancel = True
    cancelled_once = False
    completed: list[str] = []
    first_receipt = asyncio.Event()

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        nonlocal cancelled_once
        assert target is not None
        if should_cancel and target.character == "Silent" and not cancelled_once:
            await first_receipt.wait()
            cancelled_once = True
            assert operation_task is not None
            operation_task.cancel()
            await asyncio.Future[None]()
        completed.append(target.character)
        episode = RecipeEpisode(
            run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), target.ascension or 0, policy_id,
        )
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints", eval_attempt=eval_attempt)
    first_events: list[JSONValue] = []

    def record(event: JSONValue) -> None:
        first_events.append(event)
        if isinstance(event, dict) and event.get("type") == "rloo_evaluation" and event["character"] == "Ironclad":
            first_receipt.set()

    async def first_run() -> None:
        nonlocal operation_task
        operation_task = asyncio.current_task()
        await train_configured_online(
            model_config, configuration, experiment, emit=record, checkpoint_store=store_dir,
        )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(first_run())

    assert completed == ["Ironclad", "Ironclad"]
    first_synced = _events_of_type(first_events, "rloo_checkpoint_synced")
    assert [event["round"] for event in first_synced] == [0, 1]
    assert all(event["checkpoint_store"] == str(store_dir) for event in first_synced)
    assert all(isinstance(event["checkpoint_store_wall_seconds"], float)
               and event["checkpoint_store_wall_seconds"] >= 0 for event in first_synced)
    restored_before = restore_checkpoint(store_dir, tmp_path / "recovered-before")
    assert restored_before.completed_rounds == 1
    assert restored_before.evaluated_round == 0
    assert restored_before.evaluation_receipts is not None
    assert list(restored_before.evaluation_receipts) == ["round-1-Ironclad"]

    should_cancel = False
    resume_events: list[JSONValue] = []
    # The restore has already selected and validated the manifest under the store lock.
    def unexpected_lookup(*args: object, **kwargs: object) -> None:
        pytest.fail("resume selected a second checkpoint after restore")

    monkeypatch.setattr("autospire.training.online_runtime.load_latest_checkpoint", unexpected_lookup)
    recovered = tmp_path / "recovered-before"
    asyncio.run(train_configured_online(
        model_config, configuration, recovered, emit=resume_events.append, checkpoint_store=store_dir,
        restored=restored_before,
    ))

    assert completed == ["Ironclad", "Ironclad", "Silent", "Silent"]
    assert [e["character"] for e in _events_of_type(resume_events, "rloo_evaluation_restored")] == ["Ironclad"]
    resume_synced = _events_of_type(resume_events, "rloo_checkpoint_synced")
    assert [event["round"] for event in resume_synced] == [1]
    assert resume_synced[0]["checkpoint_store"] == str(store_dir)
    restored_after = restore_checkpoint(store_dir, tmp_path / "recovered-after")
    assert restored_after.completed_rounds == 1
    assert restored_after.evaluated_round == 1
    assert restored_after.curriculum_state is not None
    assert restored_after.evaluation_receipts is None
    progress = json_object(restored_after.curriculum_state["progress"], "curriculum progress")
    assert json_object(progress["Ironclad"], "Ironclad")["ascension"] == 1
    assert json_object(progress["Silent"], "Silent")["ascension"] == 1
    assert restored_after == replace(load_checkpoint(recovered / "checkpoints", 1).metadata,
                                     directory=restored_after.directory)
    assert load_checkpoint(experiment / "checkpoints", 1).metadata.evaluated_round == 0


@pytest.mark.parametrize("adaptive_roles", [False, True])
def test_resume_curriculum_recovers_state_from_checkpoint_metadata(tmp_path: Path, adaptive_roles: bool) -> None:
    from autospire.training import online_outcomes

    configuration = TrainingConfig.from_json({
        **read_config(_FIXTURE_RLOO),
        "rolloutCharacters": ["Ironclad", "Silent"],
        "curriculum": {"promotionWinRate": 0.5, "consecutivePasses": 1,
                       "roleExplorationFraction": 0.25 if adaptive_roles else None},
        "evaluation": {"everyRounds": 2, "seeds": ["EVAL01"]},
    })
    observed = CurriculumState.initial(configuration).observe([
        CurriculumObservation(RunTarget("CHARACTER.IRONCLAD", 0), 2, 8, 16.0),
        CurriculumObservation(RunTarget("CHARACTER.SILENT", 0), 0, 8, 7.0),
    ])
    advanced = observed.advance({"Ironclad": (1, 1, 1), "Silent": (0, 1, 1)})
    saved = CheckpointMetadata(
        directory=tmp_path / "checkpoints" / "round-2", completed_rounds=2,
        model_configuration={}, vocabulary={},
        optimizer_configuration={}, optimizer_updates=2, curriculum_state=advanced.to_json(),
        online_policy_id="session:2",
    )
    resumed = online_outcomes._resume_curriculum(saved, configuration)
    assert resumed == advanced
    assert resumed.evaluation_targets() == (RunTarget("Ironclad", 1), RunTarget("Silent", 0))

    missing = CheckpointMetadata(
        directory=tmp_path / "checkpoints" / "round-2", completed_rounds=2,
        model_configuration={}, vocabulary={},
        optimizer_configuration={}, optimizer_updates=2, curriculum_state=None,
    )
    with pytest.raises(ValueError, match="missing curriculum sampling state"):
        online_outcomes._resume_curriculum(missing, configuration)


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
        assert not opts["need_successor"] and opts["retries"] == 0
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
                assert (tmp_path / "evaluation/round-2-Silent/metrics.json").exists()
                assert not (tmp_path / "evaluation/round-2-Ironclad/metrics.json").exists()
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
        panel_dir = tmp_path / "evaluation" / f"round-2-{target.character}"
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
    def __init__(self, width: int, producers: int) -> None:
        self._width = width
        self._producers = producers
        self._greedy = False
        self.width_history: list[int] = []
        self.producer_history: list[int] = []
        self.greedy_history: list[bool] = []

    def set_width(self, width: int) -> None:
        self._width = width
        self.width_history.append(width)

    def set_producers(self, producers: int) -> None:
        self._producers = producers
        self.producer_history.append(producers)

    def set_greedy(self, greedy: bool) -> None:
        self._greedy = greedy
        self.greedy_history.append(greedy)

def test_evaluate_recipes_restores_actor_width_and_greedy_without_writing_producers(tmp_path: Path) -> None:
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

    actor = _TrackingActor(width=32, producers=96)
    reports = asyncio.run(evaluate_recipes(
        tmp_path, version, actor, vocabulary, configuration, lambda _event: None,
        targets=targets, collector=StubCollector(), concurrency=4,
    ))

    # Evaluation sets width and greedy without mutating legacy producers, then restores caller's actor state.
    assert actor.producer_history == []
    assert actor.width_history == [3, 32]
    assert actor.greedy_history == [True, False]
    assert actor.greedy is False
    assert actor.batch_width == 32
    assert actor.producers == 96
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
    assert actor.producer_history == []
    assert actor.greedy_history == [True, False, False, False]
    assert all(report["greedy"] is False for report in stochastic_reports)


@pytest.mark.parametrize("cancel", [False, True])
def test_partial_evaluation_restores_actor_and_only_retries_missing_character(tmp_path: Path, cancel: bool) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes

    configuration = TrainingConfig.from_json(_base_fields(
        rolloutCharacters=["Ironclad", "Silent"], evaluation={"everyRounds": 1, "seeds": ["eval01"]},
    ))
    actor = _TrackingActor(width=8, producers=16)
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
    assert (actor.batch_width, actor.producers, actor.greedy) == (8, 16, False)
    reports = asyncio.run(run())
    assert [report["character"] for report in reports] == ["Silent", "Ironclad"]
    assert calls.count("Silent") == 2 and calls.count("Ironclad") == 1
    assert (actor.batch_width, actor.producers, actor.greedy) == (8, 16, False)


def test_rloo_reports_budget_exhaustion_without_losing_qualified_siblings(tmp_path: Path) -> None:
    from autospire.training.online_outcomes import _round_objectives

    zero = NativeMilestones((0, 0, 0), (0, 0, 0))
    plan, result = _collection("ONE", "Ironclad", 1, [
        ("death", zero, None), ("death", zero, None), ("death", None, "collection_failure"),
    ])
    exhausted = SlotReport(plan.slots[-1], "budget", None, None, None, None, "collection_failure")
    result = replace(result, reports=(*result.reports[:2], exhausted), episodes=(*result.episodes[:2], None))
    groups, _, _, summary, _ = _round_objectives(
        [result], [plan], evidence=tmp_path / "groups.json", round_index=1, emit=lambda _: None, track_curriculum=False,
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
        _collection("ONE", "Ironclad", 1, [("death", zero, None), ("victory", deep, None)]),
        _collection("TWO", "Ironclad", 2, [("death", zero, None), ("victory", deep, "rejected")]),
        _collection("THREE", "Ironclad", 1, [
            ("death", NativeMilestones((7, 0, 0), (0, 0, 0)), None), ("death", None, "unknown_score"),
        ]),
        _collection("FOUR", "Silent", 1, [("death", None, "unknown_score"), ("death", None, "unknown_score")]),
    ]
    events: list[JSONValue] = []
    _, _, _, summary, observations = _round_objectives(
        [collection for _, collection in inputs], [plan for plan, _ in inputs], evidence=tmp_path / "groups.json",
        round_index=1, emit=events.append, track_curriculum=True,
    )
    assert observations == [
        CurriculumObservation(RunTarget("Ironclad", 1), 1, 2, 0.0),
        CurriculumObservation(RunTarget("Ironclad", 2), 0, 1, 0.0),
        CurriculumObservation(RunTarget("Ironclad", 1), 0, 1, 0.0),
        CurriculumObservation(RunTarget("Silent", 1), 0, 0, None),
    ]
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
            EvaluationRun("known", ArchiveOutcome("death", "native"), progress, 1),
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

    receipt = tmp_path / "evaluation/round-2-Ironclad/metrics.json"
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
        receipt = receipt.parent.with_name("round-2-Ironclad-capture-2") / "metrics.json"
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
        EvaluationRun(f"run-{index}", _VICTORY if index == 0 else _DEFEAT, progress, 0)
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


def test_cancel_during_serial_warmup_drains_before_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.layers import TransformerStack
    from autospire.training.online import train_online

    model, training, _ = _write_configs(tmp_path, _base_fields(rounds=2))
    experiment = tmp_path / "experiment"
    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints")
    order = []
    resident = False
    release = Event()
    sample = RecipeActor._sample
    seal = TransformerStack.seal_cuda_graphs

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def blocked(actor, *args, **kwargs):
            nonlocal resident
            resident = actor.graphs is not None
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            value = sample(actor, *args, **kwargs)
            order.append("sample")
            return value

        def close_window(scene):
            seal(scene)
            order.append("sealed")

        def emit(event):
            if event["type"] == "rloo_stopping":
                order.append("stop")
                release.set()

        monkeypatch.setattr(RecipeActor, "_sample", blocked)
        monkeypatch.setattr(TransformerStack, "seal_cuda_graphs", close_window)
        task = asyncio.create_task(train_online(model, training, experiment, emit=emit))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        # Stateless Markov actor has no resident history slot to drain before stop.
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(exercise())
    assert order == ["stop", "sample", "sealed"]
    assert load_checkpoint(experiment / "checkpoints", 0).metadata.optimizer_updates == 0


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
    assert started["critic_lambda"] == 0.985
    assert summary["critic_visible"]["reused_rows"] > 0
    assert "selection_action_counts" not in summary
    assert summary["max_behavior_log_probability_error"] is None
    assert summary["credit_diagnostics"]["combat"]["advantage_rms"] > 0
    assert summary["credit_diagnostics"]["combat"]["critic_count"] == summary["critic_combat_decisions"] == 2
    assert summary["credit_diagnostics"]["between_combat"]["critic_count"] == 0
    assert "metrics" not in data
    assert summary["actor_gradient_norm"] > 0
    assert summary["critic_gradient_norm"] > 0


def test_native_full_rounds_rotate_characters_and_resume_after_interrupted_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.engine.native import default_extension_path
    from autospire.training.online import train_configured_online

    repo = Path(__file__).resolve().parents[2]
    if not default_extension_path(repo / "vendor/spire-sim").is_file():
        pytest.skip("compiled Rust simulator not present")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    fields = read_config(repo / "configs/training/rloo-48x4-g4-v2.yaml")
    fields.update(
        trainingSeed=4771, groupsPerRound=1, groupSize=2, rolloutConcurrency=2, rolloutBatchSize=2,
        rolloutCharacters=["Ironclad", "Silent"], curriculum=None,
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
    assert [e["round"] for e in _events_of_type(events, "rloo_evaluation")] == [2, 2]
    groups = _events_of_type(events, "rloo_group")
    assert [str(group["character"]).split(".")[-1] for group in groups] == ["IRONCLAD", "SILENT", "IRONCLAD"]
    assert [group["game_seed"] for group in groups] == [f"GRP-{4771:X}-{i}-1" for i in range(1, 4)]
    checkpoint = load_checkpoint(experiment / "checkpoints", 3)
    assert checkpoint.metadata.optimizer_updates == 3
    assert checkpoint.metadata.curriculum_state is None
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
        assert summary["credit_diagnostics"]["by_progress"]
        visible = summary["critic_visible"]
        assert visible["stored_rows"] == visible["reused_rows"] == visible["compared_rows"] > 0
        assert 0 <= summary["difference_grad_effective_ratio"] <= real(fields, "differenceGradCap") + 1e-5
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
    from autospire.engine.native import default_extension_path
    from autospire.training.dashboard import RunStore
    from autospire.training.online import train_configured_online

    repo = Path(__file__).resolve().parents[2]
    if not default_extension_path(repo / "vendor/spire-sim").is_file():
        pytest.skip("compiled Rust simulator not present")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    fields = read_config(repo / "configs/training/rloo-48x4-g4-v2.yaml")
    # Use fixed rotation to exercise every expert in both rounds, independent of the sampling seed.
    fields.update(
        rounds=2, trainingSeed=61782786, groupsPerRound=6, groupSize=2, rolloutConcurrency=6, rolloutBatchSize=6,
        curriculum={**json_object(fields["curriculum"], "curriculum"), "roleExplorationFraction": None},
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
    assert checkpoint.metadata.optimizer_updates == 2
    assert checkpoint.weights["scene.blocks.0.character_experts.Fool.feed_forward_out.weight"].count_nonzero().item() > 0
    series = RunStore(experiment).get_series(["six"])["six"]
    assert "愚者" in series["train_chars"]["floors"]
    assert series["eval_chars"]["愚者"]["steps"] == [2]


def test_online_training_lag1_policy_alignment_and_eval_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.engine.native import default_extension_path
    from autospire.training.online import train_configured_online

    repo = Path(__file__).resolve().parents[2]
    if not default_extension_path(repo / "vendor/spire-sim").is_file():
        pytest.skip("compiled Rust simulator not present")
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    fields = read_config(repo / "configs/training/rloo-48x4-g4-v2.yaml")
    fields.update(
        rounds=3,
        trainingSeed=20261220,
        groupsPerRound=2,
        groupSize=2,
        rolloutConcurrency=2,
        rolloutBatchSize=2,
        curriculum={**json_object(fields["curriculum"], "curriculum"), "roleExplorationFraction": None},
        evaluation={"everyRounds": 2, "seeds": ["LAG1EVAL"], "greedy": True},
    )
    config = TrainingConfig.from_json(fields)
    model = _default_model_config()
    experiment = tmp_path / "lag1"
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(model, config, experiment, emit=events.append, debug_validation=True))

    commits = _events_of_type(events, "rloo_round_committed")
    assert len(commits) == 3
    # Round 1: cold start on-policy (behavior update 0 -> update 1)
    assert commits[0]["behavior_optimizer_updates"] == 0
    assert commits[0]["optimizer_updates"] == 1
    # Round 2: lagged by 1 (captured with behavior update 0 while update 1 ran -> update 2)
    assert commits[1]["behavior_optimizer_updates"] == 0
    assert commits[1]["optimizer_updates"] == 2
    r2_summary = json_object(commits[1]["summary"], "summary")
    assert r2_summary["approx_kl"] is not None and r2_summary["approx_kl"] >= 0.0
    assert r2_summary["clip_fraction"] is not None
    # Round 3: after Round 2 evaluation drain, starts freshly on-policy (behavior update 2 -> update 3)
    assert commits[2]["behavior_optimizer_updates"] == 2
    assert commits[2]["optimizer_updates"] == 3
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
    from autospire.torch_model.sampling_policy import SamplingPolicy

    seen_perms: list[torch.Tensor] = []
    real_install = online.install_actor_weights

    def record_install(actor_model, learner_model, *, owner_tag_perm=None):
        assert type(actor_model) is SamplingPolicy
        assert not hasattr(actor_model, "critic")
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


def test_single_character_evaluation_matches_resolved_opening_and_reevaluates_on_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.evaluate import evaluate_recipes
    from autospire.training.online import train_configured_online

    # 1. Direct evaluate_recipes with default target=(None,) resolves engine (character, ascension).
    base_fields = _base_fields(
        rounds=2,
        evaluation={"everyRounds": 2, "seeds": ["EVAL01", "EVAL02"]},
    )
    cfg_iron_a0 = TrainingConfig.from_json(base_fields)
    engine_fields = json_object(base_fields["engine"], "engine")
    cfg_iron_default_asc = TrainingConfig.from_json({
        **base_fields,
        "engine": {key: value for key, value in engine_fields.items() if key != "ascension"},
    })
    cfg_iron_a6 = TrainingConfig.from_json({
        **base_fields,
        "engine": {**engine_fields, "ascension": 6},
    })
    cfg_silent_a0 = TrainingConfig.from_json({
        **base_fields,
        "engine": {**engine_fields, "character": "Silent", "ascension": 0},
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
    assert list(receipts) == ["round-2-Ironclad"]

    # Same opening (via disk and via receipt, including omitted ascension -> 0) reuses with 0 new runs.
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
    assert list(silent_receipts) == ["round-2-Silent"]
    assert not _events_of_type(silent_events, "rloo_evaluation_restored")

    # 2. End-to-end online resume: single-character without curriculum re-evaluates when character or ascension changes,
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
                saved_report = json_object(load_json((exp / "evaluation/round-1-Ironclad/metrics.json").read_bytes()), "metrics")
                raw_manifest = json.loads(manifest_path.read_bytes())
                raw_manifest.pop("evaluated_round", None)
                raw_manifest.pop("evaluated_openings", None)
                raw_manifest["evaluation_receipts"] = {"round-1-Ironclad": saved_report}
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

    # 3. Curriculum promotion already completed at round 1 must NOT re-evaluate or double-promote on resume.
    cur_exp = tmp_path / "online-curriculum-promoted"
    cur_fields = _base_fields(
        rounds=1,
        curriculum={"maxAscension": 5, "promotionWinRate": 0.5, "consecutivePasses": 1},
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    )
    cur_cfg = TrainingConfig.from_json(cur_fields)
    cur_eval_calls: list[tuple[str, int | None, str]] = []

    async def cur_eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None
        cur_eval_calls.append((target.character, target.ascension, seed))
        ep = RecipeEpisode(
            run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), target.ascension or 0, policy_id,
        )
        return _Attempt({"seed": seed, "stop": "terminal"}, ep)

    _install_stub_collector(monkeypatch, checkpoints=cur_exp / "checkpoints", eval_attempt=cur_eval_attempt)
    asyncio.run(train_configured_online(_default_model_config(), cur_cfg, cur_exp, emit=lambda _: None))
    assert cur_eval_calls == [("Ironclad", 0, "EVAL01"), ("Ironclad", 0, "EVAL02")]
    cur_eval_calls.clear()
    cur_resume_events: list[JSONValue] = []
    asyncio.run(train_configured_online(_default_model_config(), cur_cfg, cur_exp, emit=cur_resume_events.append))
    assert cur_eval_calls == []
    assert not _events_of_type(cur_resume_events, "rloo_curriculum_promoted")
    assert load_checkpoint(cur_exp / "checkpoints", 1).metadata.curriculum_state is not None
    restored_cur = CurriculumState.from_json(cur_cfg, load_checkpoint(cur_exp / "checkpoints", 1).metadata.curriculum_state or {})
    assert restored_cur.evaluation_targets() == (RunTarget("Ironclad", 1),)


@pytest.mark.parametrize("bad_counts", [
    {"wins": 3, "verified_terminal_runs": 2, "attempts": 2},
    {"wins": 1, "verified_terminal_runs": 3, "attempts": 2},
    {"wins": -1, "verified_terminal_runs": 2, "attempts": 2},
    {"wins": 0, "verified_terminal_runs": 0, "attempts": 0},
    {"wins": True, "verified_terminal_runs": 2, "attempts": 2},
    {"wins": 1, "verified_terminal_runs": 1, "attempts": 1},
])
def test_evaluation_rejects_impossible_count_summaries_and_blocks_promotion(
    tmp_path: Path, bad_counts: JSONObject,
) -> None:
    from hashlib import sha256

    from autospire.training import online_outcomes
    from autospire.training._support import PolicyVersion
    from autospire.training.checkpoint import (
        read_checkpoint_metadata,
        save_checkpoint,
        update_checkpoint_progress,
        validate_evaluation_counts,
    )
    from autospire.training.evaluate import evaluate_recipes
    from autospire.training.publication import TrainingState

    fields = _base_fields(
        rounds=2,
        rolloutCharacters=["Ironclad"],
        curriculum={"promotionWinRate": 0.5, "consecutivePasses": 1},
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
                curriculum_state=None,
                evaluated_round=0,
                evaluation_receipts={"round-2-Ironclad": bad_report},
            )
        # Tampered manifest on disk is also rejected on read.
        manifest_path = ckpt_dir / "round-2" / "checkpoint.json"
        raw = json.loads(manifest_path.read_bytes())
        raw["evaluation_receipts"] = {"round-2-Ironclad": bad_report}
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
            receipts={"round-2-Ironclad": bad_report},
        ))
    collector.collect_recipes.assert_not_called()

    disk_exp = tmp_path / "via-disk"
    metrics_dir = disk_exp / "evaluation" / "round-2-Ironclad"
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

    # 4. _evaluated_state rejects the bad summary and cannot promote the curriculum.
    state = TrainingState(version, CurriculumState.initial(configuration), ready=None, evaluated_round=0)
    events: list[JSONValue] = []
    with pytest.raises(CheckpointError):
        online_outcomes._evaluated_state(state, [bad_report], events.append, curriculum_enabled=True)
    assert not _events_of_type(events, "rloo_curriculum_promoted")
    assert state.curriculum.evaluation_targets() == (RunTarget("Ironclad", 0),)


def test_valid_partial_evaluation_is_recorded_resumes_missing_character_and_blocks_promotion(
    tmp_path: Path,
) -> None:
    from autospire.training import online_outcomes
    from autospire.training._support import PolicyVersion
    from autospire.training.checkpoint import read_checkpoint_metadata, save_checkpoint, update_checkpoint_progress
    from autospire.training.evaluate import evaluate_recipes
    from autospire.training.publication import TrainingState

    fields = _base_fields(
        rounds=2,
        rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"promotionWinRate": 0.5, "consecutivePasses": 1},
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
            tmp_path, version, _TrackingActor(4, 4), Mock(spec=RecipeVocabulary),
            configuration, lambda _: None, targets=targets, collector=collector, receipts=receipts,
        ))
    assert list(receipts) == ["round-2-Ironclad"]
    iron_receipt = json_object(receipts["round-2-Ironclad"], "Ironclad receipt")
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
        curriculum_state=CurriculumState.initial(configuration).to_json(),
        evaluated_round=0,
        evaluation_receipts=receipts,
    )
    loaded_meta = read_checkpoint_metadata(ckpt_dir, 2)
    assert loaded_meta.evaluation_receipts == receipts

    # Resuming restores Ironclad's partial report and only evaluates missing Silent.
    resume_events: list[JSONValue] = []
    reports = asyncio.run(evaluate_recipes(
        tmp_path, version, _TrackingActor(4, 4), Mock(spec=RecipeVocabulary),
        configuration, resume_events.append, targets=targets, collector=collector,
        receipts=dict(loaded_meta.evaluation_receipts or {}),
    ))
    assert collected_chars == ["Ironclad", "Silent", "Silent"]
    assert [e["character"] for e in _events_of_type(resume_events, "rloo_evaluation_restored")] == ["Ironclad"]

    # Partial report (1/1 verified out of 2 attempts) is recorded but blocked from curriculum promotion,
    # whereas fully verified Silent (2/2) promotes cleanly.
    state = TrainingState(version, CurriculumState.initial(configuration), ready=None, evaluated_round=0)
    eval_events: list[JSONValue] = []
    updated, promoted = online_outcomes._evaluated_state(state, reports, eval_events.append, curriculum_enabled=True)
    assert promoted is True
    assert updated.curriculum.evaluation_targets() == (RunTarget("Ironclad", 0), RunTarget("Silent", 1))
    blocked = _events_of_type(eval_events, "rloo_curriculum_promotion_blocked")
    assert len(blocked) == 1 and blocked[0]["character"] == "Ironclad"
    assert blocked[0]["wins"] == 1 and blocked[0]["verified"] == 1 and blocked[0]["attempts"] == 2
    promoted_events = _events_of_type(eval_events, "rloo_curriculum_promoted")
    assert len(promoted_events) == 1 and promoted_events[0]["character"] == "Silent"


def test_online_training_adaptive_lr_entropy_cooldown_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.checkpoint import read_checkpoint_metadata
    from autospire.training.online import train_online

    experiment = tmp_path / "exp-adaptive-lr"
    eval_calls = 0

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        nonlocal eval_calls
        del policy_id
        eval_calls += 1
        # Round 1 (calls 1..2): 1 win, 1 defeat -> wr=0.5 (sets best_eval_score=0.5)
        # Round 2 (calls 3..4): 0 wins -> wr=0.0 (hits plateauPatience=1 -> cooldown!)
        # Round 3 (calls 5..6): 2 wins -> wr=1.0 (promotes curriculum -> resets best_eval_score/plateauEvals)
        is_win = eval_calls in (1, 5, 6)
        outcome = _VICTORY if is_win else _DEFEAT
        progress = NativeMilestones((16, 16, 14), (1, 1, 1)) if is_win else NativeMilestones((5, 0, 0), (0, 0, 0))
        asc = 0 if target is None or target.ascension is None else target.ascension
        episode = RecipeEpisode(run_id, (), (), outcome, progress, asc, "eval")
        row: JSONObject = {
            "run_id": run_id, "seed": seed, "stop": "terminal", "failure": None,
            "counts": {"substantive": 1, "trusted_successors": 0},
        }
        return _Attempt(row, episode)

    _install_stub_collector(
        monkeypatch,
        checkpoints=experiment / "checkpoints",
        eval_attempt=eval_attempt,
    )
    fields = _base_fields(
        rounds=2,
        groupsPerRound=2,
        groupSize=2,
        ppoEpochs=2,
        checkpointEveryRounds=1,
        checkpointArchiveEveryRounds=0,
        adaptiveLr={
            "enabled": True,
            "desiredKl": 0.004,
            "plateauPatience": 1,
            "plateauMinDelta": 0.01,
            "plateauLrDecay": 0.5,
            "plateauKlDecay": 0.75,
            "minLrRatio": 0.2,
        },
        adaptiveEntropy={
            "combatTarget": [0.40, 0.20],
            "betweenCombatTarget": [0.35, 0.15],
        },
        criticLambda=None,
        combatLambda=None,
        pureVictory=False,
        curriculum={"promotionWinRate": 0.9, "consecutivePasses": 1},
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    )
    model_path, training_path, _ = _write_configs(tmp_path, fields)
    events: list[JSONValue] = []
    asyncio.run(train_online(model_path, training_path, experiment, emit=events.append))

    started, = _events_of_type(events, "rloo_started")
    assert isinstance(started["adaptive_lr"], dict)
    assert started["pure_victory"] is False
    assert started["scene_action_heads"] is False
    assert started["critic_act_boss_heads"] == 4
    assert started["critic_domain_readouts"] is False

    r2_meta = read_checkpoint_metadata(experiment / "checkpoints", 2)
    assert r2_meta.adaptive_lr_state is not None
    assert r2_meta.adaptive_lr_state["lrCap"] == pytest.approx(0.5)
    assert r2_meta.adaptive_lr_state["cooldownCount"] == 1
    assert r2_meta.adaptive_lr_state["desiredKl"] == pytest.approx(0.004 * 0.75)

    # Resume for round 3: verify cooled-down lr_cap and dynamically lowered entropy targets!
    fields_r3 = {**fields, "rounds": 3}
    training_path.write_text(json.dumps(fields_r3))
    resume_events: list[JSONValue] = []
    asyncio.run(train_online(model_path, training_path, experiment, emit=resume_events.append, restored=r2_meta))

    r3_commit, = _events_of_type(resume_events, "rloo_round_committed")
    r3_summary = json_object(r3_commit["summary"], "r3 summary")
    assert r3_summary["lr_cap"] == pytest.approx(0.5)
    assert float(r3_summary["lr_scale"]) <= 0.5 + 1e-9  # type: ignore[arg-type]
    assert r3_summary["desired_kl"] == pytest.approx(0.004 * 0.75)
    # cooldown_progress = (1.0 - 0.5) / (1.0 - 0.2) = 0.625 -> combat target = 0.40 - 0.625 * 0.20 = 0.275
    assert r3_summary["combat_entropy_target"] == pytest.approx(0.275)
    assert r3_summary["between_combat_entropy_target"] == pytest.approx(0.225)

    # Round 3 eval achieved 2/2 wins -> promoted curriculum -> adaptive LR plateau tracking reset!
    r3_meta = read_checkpoint_metadata(experiment / "checkpoints", 3)
    assert r3_meta.adaptive_lr_state is not None
    assert r3_meta.adaptive_lr_state["bestEvalScore"] is None
    assert r3_meta.adaptive_lr_state["plateauEvals"] == 0


def test_online_training_init_from_relays_weights_and_curriculum_with_fresh_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.torch_model.recipe_runtime import recipe_policy
    from autospire.training.checkpoint import read_checkpoint_metadata, save_checkpoint
    from autospire.training.online import train_online

    model_cfg = _default_model_config()
    src_model = recipe_policy(8, model_cfg, critic_move_count=2, device="cpu")
    fields = _base_fields(
        rounds=1,
        groupsPerRound=2,
        groupSize=2,
        checkpointEveryRounds=1,
        checkpointArchiveEveryRounds=0,
        adaptiveLr=True,
        curriculum={"promotionWinRate": 0.5, "consecutivePasses": 2},
        evaluation={"everyRounds": 2, "seeds": ["EVAL01", "EVAL02"]},
    )
    cfg = TrainingConfig.from_json(fields)
    src_ckpts = tmp_path / "source-exp" / "checkpoints"
    src_curriculum: JSONObject = {
        "progress": {"Ironclad": {"ascension": 3, "evalHistory": []}},
        "observations": {"Ironclad": {}},
        "roleSampling": {"Ironclad": {"assignedGroups": 0, "lastGroup": 0, "decisionHistory": {}}},
    }
    src_meta = save_checkpoint(
        src_ckpts,
        5,
        model_configuration=model_cfg.to_json(),
        vocabulary={
            "recipeVocabularyID": "TEST-VOCAB",
            "tableSize": 8,
            "criticMoveVocabularyID": "f" * 64,
            "criticMoveCount": 2,
        },
        optimizer_configuration=cfg.optimizer_configuration(),
        weights=src_model.state_dict(),
        optimizer_state={},
        optimizer_updates=5,
        curriculum_state=src_curriculum,
        adaptive_lr_state={
            "lrScale": 0.4,
            "lrCap": 0.5,
            "desiredKl": 0.002,
            "klEma": 0.005,
            "bestEvalScore": 0.7,
            "plateauEvals": 3,
            "cooldownCount": 2,
        },
        online_policy_id="src:5",
    )
    # Remove optimizer.pt to confirm --init-from never touches source optimizer state.
    (src_meta.directory / "optimizer.pt").unlink()

    experiment = tmp_path / "rl-from-init"
    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints")
    model_path, training_path, _ = _write_configs(tmp_path, fields, model_cfg)
    events: list[JSONValue] = []
    asyncio.run(train_online(
        model_path, training_path, experiment, emit=events.append,
        init_from=src_meta, init_from_source="source-exp/round-5",
    ))

    started, = _events_of_type(events, "rloo_started")
    assert started["completed_rounds"] == 0
    assert started["optimizer_updates"] == 0
    assert started["init_from"] == "source-exp/round-5"

    r1_meta = read_checkpoint_metadata(experiment / "checkpoints", 1)
    assert r1_meta.completed_rounds == 1
    assert r1_meta.curriculum_state is not None
    restored_cur = CurriculumState.from_json(cfg, r1_meta.curriculum_state)
    assert restored_cur.evaluation_targets() == (RunTarget("Ironclad", 3),)
    # Adaptive LR started fresh (cooldownCount=0, lrCap=1.0), NOT copied from source (cooldownCount=2, lrCap=0.5).
    assert r1_meta.adaptive_lr_state is not None
    assert r1_meta.adaptive_lr_state["lrCap"] == pytest.approx(1.0)
    assert r1_meta.adaptive_lr_state["cooldownCount"] == 0

    # Combining restored + init_from is rejected, and init_from on an existing experiment is rejected.
    with pytest.raises(ValueError, match="Cannot combine"):
        asyncio.run(train_online(
            model_path, training_path, experiment, emit=lambda _: None,
            restored=r1_meta, init_from=src_meta,
        ))
    with pytest.raises(ValueError, match="already has checkpoints"):
        asyncio.run(train_online(
            model_path, training_path, experiment, emit=lambda _: None,
            init_from=src_meta,
        ))


def test_online_training_rejects_invalid_model_and_option_combos_before_collector_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.config import RLOOError
    from autospire.training.online import train_configured_online

    collector_started = False

    class _ForbidCollector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            nonlocal collector_started
            collector_started = True
            raise AssertionError("RecipeCollector must not start on invalid static configuration")

    monkeypatch.setattr(recipe_collection, "RecipeCollector", _ForbidCollector)

    # 1. Three-head V2 model rejected before collector startup.
    v2_model = ModelConfig(16, 2, "A | B", critic=CriticConfig(layers=1, act_boss_heads=3))
    cfg = TrainingConfig.from_json(_base_fields(rounds=1, differenceGradCap=0.2))
    with pytest.raises(RLOOError, match="4-head V3 critic"):
        asyncio.run(train_configured_online(v2_model, cfg, tmp_path / "v2-rejected", emit=lambda _: None))
    assert not collector_started

    # 2. Successor-free 4-head model with differenceGradCap > 0 rejected before collector startup.
    no_succ_model = ModelConfig(16, 2, "AB", critic=CriticConfig(layers=1, act_boss_heads=4))
    with pytest.raises(RLOOError, match="SuccessorHead"):
        asyncio.run(train_configured_online(no_succ_model, cfg, tmp_path / "nosucc-rejected", emit=lambda _: None))
    assert not collector_started


def test_online_training_causal_commit_lambdas_match_across_orders_and_explicit_lambda_applies_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training import online
    from autospire.training.online import train_configured_online

    # Deterministic stub collector producing episodes with 10 combat steps (battle=1) and 15 act-0 macro steps
    # (boss1 cleared) so round 1 updates actMacroStepsEma=15.0 and battleStepsEma=10.0.
    def make_stub_credit() -> tuple[CriticCreditStep, ...]:
        return (
            *(CriticCreditStep(0.05, False, battle=0, act=0) for _ in range(15)),
            *(CriticCreditStep(0.10, True, battle=1, act=0) for _ in range(10)),
        )

    def install_step_collector(exp_dir: Path) -> None:
        credit = make_stub_credit()

        async def collect_round(
            self, attempt, plans, *, vocabulary, write_summary, decision_budget, policy_id, actor, **kwargs,
        ):
            del self, attempt, vocabulary, write_summary, decision_budget, kwargs
            from tests.autospire.conftest import native_step

            groups = []
            for plan in plans:
                eps = []
                reports = []
                for idx, slot in enumerate(plan.slots):
                    dec = _decision("TEST-VOCAB", 8, f"rev:{slot.run_id}", 1)
                    ordinal, logp, prepared = await actor(slot.run_id, dec, (), slot.seed(0))
                    step = native_step(dec, dec, ordinal, prepared=prepared)
                    steps = (step,) * len(credit)
                    private = CriticInputs(dec.revision, None, None, None, None, None)
                    is_win = idx == 0
                    outcome = _VICTORY if is_win else _DEFEAT
                    prog = NativeMilestones((16, 16, 14), (1, 1, 1)) if is_win else NativeMilestones((16, 4, 0), (1, 0, 0))
                    ep = RecipeEpisode(
                        slot.run_id, steps, (logp,) * len(steps), outcome, prog,
                        plan.start.ascension, policy_id,
                        critic_inputs=(private,) * len(steps),
                        critic_credit=credit,
                    )
                    eps.append(ep)
                    reports.append(SlotReport(slot, "terminal", len(steps), len(steps), outcome, 1.0 if is_win else 0.2))
                groups.append(RecipeGroupResult(manifest={}, reports=tuple(reports), episodes=tuple(eps), scores=(1.0, 0.2)))
            return RecipeRoundResult(tuple(groups), {})

        async def eval_stub(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
            asc = 0 if target is None or target.ascension is None else target.ascension
            ep = RecipeEpisode(run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), asc, policy_id)
            return _Attempt({"seed": seed, "stop": "terminal"}, ep)

        _install_stub_collector(monkeypatch, checkpoints=exp_dir / "checkpoints", eval_attempt=eval_stub)
        monkeypatch.setattr(recipe_collection.RecipeCollector, "collect_recipe_round", collect_round)

    # Run 3 orders with identical history: continuous 2 rounds, eval-drained between R1 & R2, and resume at R2.
    observed: dict[str, list[tuple[float | None, float | None]]] = {}
    for mode in ("continuous", "eval_drain", "resume"):
        exp = tmp_path / f"lambda-{mode}"
        install_step_collector(exp)
        base = _base_fields(
            rounds=2 if mode != "resume" else 1,
            groupsPerRound=1,
            groupSize=2,
            checkpointEveryRounds=1,
            checkpointArchiveEveryRounds=0,
            criticLambda=None,
            combatLambda=None,
            differenceGradCap=0.0,
            evaluation=(
                {"everyRounds": 1, "seeds": ["E1"]} if mode == "eval_drain" else None
            ),
        )
        model_cfg = ModelConfig(16, 2, "AB", critic=CriticConfig(layers=1, act_boss_heads=4))
        ev1: list[JSONValue] = []
        asyncio.run(train_configured_online(model_cfg, TrainingConfig.from_json(base), exp, emit=ev1.append))
        commits = _events_of_type(ev1, "rloo_round_committed")
        if mode == "resume":
            ev2: list[JSONValue] = []
            asyncio.run(train_configured_online(
                model_cfg, TrainingConfig.from_json({**base, "rounds": 2}), exp, emit=ev2.append,
            ))
            commits.extend(_events_of_type(ev2, "rloo_round_committed"))
        assert len(commits) == 2
        observed[mode] = [
            (
                json_object(c["summary"], "s")["effective_critic_lambda"],  # type: ignore[misc]
                json_object(c["summary"], "s")["effective_combat_lambda"],  # type: ignore[misc]
            )
            for c in commits
        ]

    # Round 1 uses initial cold-start horizons (H=45, 2*30=60); Round 2 MUST use R1's committed EMAs (15, 2*10=20)!
    expected_r1_critic = 0.5 ** (1.0 / 45.0)
    expected_r1_combat = 0.5 ** (1.0 / 60.0)
    expected_r2_critic = 0.5 ** (1.0 / 15.0)
    expected_r2_combat = 0.5 ** (1.0 / 20.0)
    for mode, series in observed.items():
        assert series[0][0] == pytest.approx(expected_r1_critic, rel=1e-6), mode
        assert series[0][1] == pytest.approx(expected_r1_combat, rel=1e-6), mode
        assert series[1][0] == pytest.approx(expected_r2_critic, rel=1e-6), mode
        assert series[1][1] == pytest.approx(expected_r2_combat, rel=1e-6), mode

    # Explicit criticLambda=0.8 and combatLambda=0.75 must take effect as-is on round 1 (no EV ramp to 1.0).
    exp_explicit = tmp_path / "lambda-explicit"
    install_step_collector(exp_explicit)
    explicit_cfg = TrainingConfig.from_json(_base_fields(
        rounds=1, groupsPerRound=1, groupSize=2,
        criticLambda=0.8, combatLambda=0.75, differenceGradCap=0.0,
    ))
    ev_exp: list[JSONValue] = []
    model_cfg = ModelConfig(16, 2, "AB", critic=CriticConfig(layers=1, act_boss_heads=4))
    asyncio.run(train_configured_online(model_cfg, explicit_cfg, exp_explicit, emit=ev_exp.append))
    r1_summary = json_object(_events_of_type(ev_exp, "rloo_round_committed")[0]["summary"], "summary")
    assert r1_summary["effective_critic_lambda"] == pytest.approx(0.8)
    assert r1_summary["effective_combat_lambda"] == pytest.approx(0.75)

    # Also verify _mean_eval_win_rate returns None on partial evaluations (#15).
    partial_reports: list[JSONObject] = [
        {"wins": 1, "verified_terminal_runs": 1, "attempts": 256},
        {"wins": 0, "verified_terminal_runs": 256, "attempts": 256},
    ]
    assert online._mean_eval_win_rate(partial_reports, expected_attempts=256) is None
    complete_reports: list[JSONObject] = [
        {"wins": 128, "verified_terminal_runs": 256, "attempts": 256},
        {"wins": 64, "verified_terminal_runs": 256, "attempts": 256},
    ]
    assert online._mean_eval_win_rate(complete_reports, expected_attempts=256) == pytest.approx(0.375)


def test_online_training_adaptive_lr_summary_records_actual_applied_scale_across_high_kl_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training import online
    from autospire.training.online import train_configured_online

    exp = tmp_path / "lr-scale-timing"
    _install_stub_collector(monkeypatch, checkpoints=exp / "checkpoints")

    real_train = online.train_rloo
    observed_optimizer_lrs: list[float] = []

    def spy_train_rloo(model, optimizer, groups, *, options, **kwargs):
        observed_optimizer_lrs.append(optimizer.learning_rate)
        metrics = real_train(model, optimizer, groups, options=options, **kwargs)
        # Inject high approx_kl so AdaptiveLrState scales lr_scale down by 0.90 after each round.
        return replace(metrics, approx_kl=0.05)

    monkeypatch.setattr(online, "train_rloo", spy_train_rloo)
    base_lr = 0.0006
    cfg = TrainingConfig.from_json(_base_fields(
        rounds=2,
        groupsPerRound=1,
        groupSize=2,
        learningRate=base_lr,
        adaptiveLr={
            "enabled": True,
            "desiredKl": 0.004,
            "klHighRatio": 2.0,
            "scaleDown": 0.90,
            "minLrRatio": 0.15,
        },
        evaluation=None,
    ))
    events: list[JSONValue] = []
    asyncio.run(train_configured_online(_default_model_config(), cfg, exp, emit=events.append))
    commits = _events_of_type(events, "rloo_round_committed")
    assert len(commits) == 2 and len(observed_optimizer_lrs) == 2

    s1 = json_object(commits[0]["summary"], "r1")
    s2 = json_object(commits[1]["summary"], "r2")
    # Round 1 ran with lr_scale=1.0 -> summary MUST report lr_scale=1.0 and learning_rate=0.0006.
    assert observed_optimizer_lrs[0] == pytest.approx(base_lr * 1.0)
    assert s1["lr_scale"] == pytest.approx(1.0)
    assert s1["learning_rate"] == pytest.approx(base_lr * 1.0)
    # Round 2 ran with lr_scale=0.90 -> summary MUST report lr_scale=0.90 and learning_rate=0.00054.
    assert observed_optimizer_lrs[1] == pytest.approx(base_lr * 0.90)
    assert s2["lr_scale"] == pytest.approx(0.90)
    assert s2["learning_rate"] == pytest.approx(base_lr * 0.90)
    # Persisted state after Round 2 holds the scaled-down 0.81 ready for Round 3.
    r2_meta = load_checkpoint(exp / "checkpoints", 2).metadata
    assert r2_meta.adaptive_lr_state is not None
    assert r2_meta.adaptive_lr_state["lrScale"] == pytest.approx(0.81)


def test_online_training_partial_evaluation_does_not_drive_lr_plateau_but_preserves_promotion_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    # Scenario A: 2 characters, attempts=2 each; Ironclad has 1 win / 1 verified / 2 attempts (incomplete),
    # Silent has 0 wins / 2 verified / 2 attempts -> incomplete eval must NOT set best_eval_score or plateau.
    exp_a = tmp_path / "partial-no-promote"
    eval_round = 0

    async def eval_a(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None
        if target.character == "Ironclad":
            if seed == "EVAL01":
                ep = RecipeEpisode(run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), 0, policy_id)
                return _Attempt({"seed": seed, "stop": "terminal"}, ep)
            # Second seed fails to reach terminal -> verified=1 != attempts=2
            return _Attempt({"seed": seed, "stop": "budget", "failure": "budget"}, None)
        ep = RecipeEpisode(run_id, (), (), _DEFEAT, NativeMilestones((5, 0, 0), (0, 0, 0)), 0, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, ep)

    _install_stub_collector(monkeypatch, checkpoints=exp_a / "checkpoints", eval_attempt=eval_a)
    cfg_a = TrainingConfig.from_json(_base_fields(
        rounds=1,
        rolloutCharacters=["Ironclad", "Silent"],
        checkpointEveryRounds=1,
        checkpointArchiveEveryRounds=0,
        adaptiveLr={"enabled": True, "plateauPatience": 1, "plateauMinDelta": 0.01},
        curriculum={"maxAscension": 3, "promotionWinRate": 0.9, "consecutivePasses": 1},
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    ))
    asyncio.run(train_configured_online(_default_model_config(), cfg_a, exp_a, emit=lambda _: None))
    meta_a = load_checkpoint(exp_a / "checkpoints", 1).metadata
    assert meta_a.evaluated_round == 1
    assert meta_a.adaptive_lr_state is not None
    assert meta_a.adaptive_lr_state["bestEvalScore"] is None
    assert meta_a.adaptive_lr_state["plateauEvals"] == 0
    assert meta_a.adaptive_lr_state["cooldownCount"] == 0

    # Scenario B: R1 complete eval sets best_eval_score=0.25; R2 partial Ironclad + complete winning Silent
    # promotes Silent -> promotion reset MUST still clear best_eval_score and plateauEvals despite partial Ironclad.
    exp_b = tmp_path / "partial-with-promote"

    async def eval_b(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        nonlocal eval_round
        assert target is not None
        eval_round += 1
        # First 4 calls are Round 1 (Ironclad: 1/2, Silent: 0/2 -> complete mean WR = 0.25, no promotion).
        if eval_round <= 4:
            win = target.character == "Ironclad" and seed == "EVAL01"
            ep = RecipeEpisode(
                run_id, (), (), _VICTORY if win else _DEFEAT,
                NativeMilestones((16, 16, 14), (1, 1, 1)) if win else NativeMilestones((5, 0, 0), (0, 0, 0)),
                0, policy_id,
            )
            return _Attempt({"seed": seed, "stop": "terminal"}, ep)
        # Round 2 (calls 5..8): Ironclad partial (1/1 of 2), Silent complete 2/2 -> Silent promotes!
        if target.character == "Ironclad":
            if seed == "EVAL01":
                ep = RecipeEpisode(run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), 0, policy_id)
                return _Attempt({"seed": seed, "stop": "terminal"}, ep)
            return _Attempt({"seed": seed, "stop": "budget", "failure": "budget"}, None)
        ep = RecipeEpisode(run_id, (), (), _VICTORY, NativeMilestones((16, 16, 14), (1, 1, 1)), 0, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, ep)

    _install_stub_collector(monkeypatch, checkpoints=exp_b / "checkpoints", eval_attempt=eval_b)
    cfg_b = TrainingConfig.from_json(_base_fields(
        rounds=2,
        rolloutCharacters=["Ironclad", "Silent"],
        checkpointEveryRounds=1,
        checkpointArchiveEveryRounds=0,
        adaptiveLr={"enabled": True, "plateauPatience": 3, "plateauMinDelta": 0.01},
        curriculum={"maxAscension": 3, "promotionWinRate": 0.9, "consecutivePasses": 1},
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    ))
    events_b: list[JSONValue] = []
    asyncio.run(train_configured_online(_default_model_config(), cfg_b, exp_b, emit=events_b.append))
    assert any(
        isinstance(e, dict) and e.get("type") == "rloo_curriculum_promoted" and e.get("character") == "Silent"
        for e in events_b
    )
    meta_b = load_checkpoint(exp_b / "checkpoints", 2).metadata
    assert meta_b.adaptive_lr_state is not None
    assert meta_b.adaptive_lr_state["bestEvalScore"] is None
    assert meta_b.adaptive_lr_state["plateauEvals"] == 0

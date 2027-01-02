"""Tests for online curriculum progression, placement, fixed openings rotation, init-from, and resume."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from autospire.config import (
    TrainingConfig,
    read_config,
    real,
    scene_feed_forward_width,
)
from autospire.engine import RunTarget
from autospire.json_types import JSONValue, json_object
from autospire.rollouts.qualification import (
    GroupPlan,
)
from autospire.rollouts.recipe_collection import (
    RecipeEpisode,
    _Attempt,
)
from autospire.rollouts.trajectory import (
    NativeMilestones,
)
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointMetadata,
    load_checkpoint,
)
from tests.autospire._online_helpers import (
    _DEFEAT,
    _VICTORY,
    _assert_journal_matches,
    _base_fields,
    _default_model_config,
    _events_of_type,
    _install_stub_collector,
    _write_configs,
)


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
    assert resumed["gamma"] == 1.0
    assert resumed["gae_lambda"] == 0.99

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
        rounds=2, learningRateSchedule="linear", warmupUpdates=2, decayUpdates=3,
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


def test_online_training_evaluates_fixed_difficulty_equally_and_skips_completed_panel_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    fields = _base_fields(
        rounds=1,
        rolloutCharacters=["Ironclad", "Silent"],
        evaluation={"everyRounds": 1, "seeds": ["EVAL01", "EVAL02"]},
    )
    model_config = _default_model_config()
    configuration = TrainingConfig.from_json(fields)
    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    eval_calls: list[tuple[str, int, str]] = []

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None
        # Final publication includes the evaluation receipt.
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
    summary, = _events_of_type(journal, "rloo_evaluation_summary")
    assert summary["mean_win_rate"] == 0.5
    assert summary["greedy"] is True
    assert summary["rollout_ascensions"] == {"Ironclad": 9, "Silent": 9}
    assert {call[1] for call in eval_calls} == {9}
    assert [(e["round"], e["reason"]) for e in _events_of_type(journal, "rloo_checkpoint_saved")] == [
        (0, "initial"), (1, "final"),
    ]
    assert len(eval_calls) == 4

    saved = load_checkpoint(checkpoints, 1).metadata
    assert saved.evaluated_round == 1
    assert saved.evaluated_openings == (("Ironclad", 9), ("Silent", 9))

    # Remove disk evaluation receipts to prove resume skips evaluation via checkpoint evaluated_round.
    shutil.rmtree(experiment / "evaluation")
    resume_events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_config, configuration, experiment, emit=resume_events.append))

    assert len(eval_calls) == 4
    assert not _events_of_type(resume_events, "rloo_evaluation")
    assert not _events_of_type(resume_events, "rloo_evaluation_restored")
    resumed = load_checkpoint(checkpoints, 1).metadata
    assert resumed == saved


def test_curriculum_uses_frozen_predictions_and_advances_exactly_once_across_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online

    experiment = tmp_path / "experiment"
    checkpoints = experiment / "checkpoints"
    model = _default_model_config()
    events: list[JSONValue] = []
    captures: list[int] = []
    evaluations: list[int] = []

    async def record_target(_round: int, _group: int, plan: GroupPlan) -> None:
        captures.append(plan.start.ascension)

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        assert target is not None and target.ascension is not None
        evaluations.append(target.ascension)
        outcome = _VICTORY if seed == "EV1" else _DEFEAT
        episode = RecipeEpisode(run_id, (), (), outcome, None, target.ascension, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(
        monkeypatch, checkpoints=checkpoints, before_group=record_target, eval_attempt=eval_attempt,
        qualified_groups={0}, alternate_wins=True, frozen_value=lambda r: 0.5 if r == 1 else 0.25,
    )

    def train_until(rounds: int) -> None:
        config = TrainingConfig.from_json(_base_fields(
            rounds=rounds, groupsPerRound=1, rolloutCharacters=["Ironclad"],
            curriculum={
                "initialAscension": 8,
                "frontierFraction": 1.0, "previousFraction": 0.0, "previewFraction": 0.0, "retentionFraction": 0.0,
                "promotionWinRate": 0.5,
                "cooldownRounds": 0,
            },
            evaluation={"everyRounds": 1, "seeds": ["EV1", "EV2"]},
        ))
        asyncio.run(train_configured_online(model, config, experiment, emit=events.append))

    train_until(2)
    train_until(3)
    saved = load_checkpoint(checkpoints, 3).metadata
    assert saved.evaluated_openings == (("Ironclad", 9),)
    assert saved.curriculum_state is not None
    shutil.rmtree(experiment / "evaluation")
    train_until(4)
    # Round 0 eval passes (pass 1), Round 1 eval promotes to A9, Round 2 passes A9 (pass 1),
    # Round 3 promotes to A10, and Round 4 captures on A10 without re-promoting across resume.
    assert captures == [8, 9, 9, 10]
    summaries = _events_of_type(events, "rloo_evaluation_summary")
    assert len(summaries) == 5 and all(event["panel"] == "curriculum" for event in summaries)
    assert [s["round"] for s in summaries] == [0, 1, 2, 3, 4]
    gates = []
    for event in _events_of_type(events, "rloo_curriculum"):
        rows = event["characters"]
        assert isinstance(rows, list) and len(rows) == 1
        gates.append(json_object(rows[0], "promotion decision"))
    assert [g["promoted"] for g in gates] == [False, True, False, True, False]


def test_round_zero_cascading_placement_and_mid_cascade_receipt_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_configured_online
    from autospire.training.run_metrics import RunStore

    experiment = tmp_path / "cascade-exp"
    checkpoints = experiment / "checkpoints"
    model = _default_model_config()
    captures: list[tuple[str, int]] = []
    eval_calls: list[tuple[str, int, str]] = []
    fail_ironclad_a1_once = True

    async def record_target(_round: int, _group: int, plan: GroupPlan) -> None:
        captures.append((plan.start.character.split(".")[-1].title(), plan.start.ascension))

    async def eval_attempt(seed: str, run_id: str, policy_id: str, target: RunTarget | None) -> _Attempt:
        nonlocal fail_ironclad_a1_once
        assert target is not None and target.ascension is not None
        eval_calls.append((target.character, target.ascension, seed))
        if target.character == "Ironclad" and target.ascension == 1 and fail_ironclad_a1_once:
            fail_ironclad_a1_once = False
            raise RuntimeError("mid-cascade boom")
        # Ironclad clears A0 and A1 at 100%, lands at A2 (50%).
        # Silent gets 50% at A0 and stops immediately without re-evaluation during Ironclad's cascade.
        won = (
            (target.character == "Ironclad" and target.ascension < 2)
            or seed == "EV1"
        )
        episode = RecipeEpisode(run_id, (), (), _VICTORY if won else _DEFEAT, None, target.ascension, policy_id)
        return _Attempt({"seed": seed, "stop": "terminal"}, episode)

    _install_stub_collector(
        monkeypatch, checkpoints=checkpoints, before_group=record_target, eval_attempt=eval_attempt,
        qualified_groups={0, 1}, alternate_wins=True, frozen_value=lambda _: 0.5,
    )
    config = TrainingConfig.from_json(_base_fields(
        rounds=1, groupsPerRound=2, rolloutCharacters=["Ironclad", "Silent"],
        curriculum={"initialAscension": 0, "maxAscension": 4, "forcePromotionWinRate": 0.85},
        evaluation={"everyRounds": 64, "seeds": ["EV1", "EV2"]},
    ))
    first_events: list[JSONValue] = []
    with pytest.raises(RuntimeError, match="mid-cascade boom"):
        asyncio.run(train_configured_online(model, config, experiment, emit=first_events.append))
    # Pass 1 (A0 for both) completed and was persisted in round-0 evaluation_receipts.
    interrupted = load_checkpoint(checkpoints, 0).metadata
    assert interrupted.evaluation_receipts is not None
    assert set(interrupted.evaluation_receipts) == {"round-0-Ironclad-a0", "round-0-Silent-a0"}

    # Resume finishes Ironclad A1->A2 without re-running A0 for either character, then runs Round 1 at (A2, A0).
    eval_calls.clear()
    resume_events: list[JSONValue] = []
    asyncio.run(train_configured_online(model, config, experiment, emit=resume_events.append))
    assert eval_calls == [
        ("Ironclad", 1, "EV1"), ("Ironclad", 1, "EV2"),
        ("Ironclad", 2, "EV1"), ("Ironclad", 2, "EV2"),
    ]
    assert ("Ironclad", 2) in captures and ("Silent", 0) in captures
    summary, = _events_of_type(resume_events, "rloo_evaluation_summary")
    assert summary["round"] == 0
    assert summary["rollout_ascensions"] == {"Ironclad": 2, "Silent": 0}
    assert summary["mean_win_rate"] == pytest.approx(0.5)
    curriculum_ev, = _events_of_type(resume_events, "rloo_curriculum")
    rows = {str(r["character"]): r for r in curriculum_ev["characters"]}  # type: ignore[union-attr]
    assert rows["Ironclad"]["ascension"] == 0 and rows["Ironclad"]["next_ascension"] == 2
    assert rows["Ironclad"]["promoted"] is True and rows["Ironclad"]["forced_by_win_rate"] is True
    assert len(rows["Ironclad"]["cascade"]) == 3  # type: ignore[arg-type]
    assert rows["Silent"]["ascension"] == 0 and rows["Silent"]["next_ascension"] == 0
    assert "cascade" not in rows["Silent"]

    # Dashboard RunStore records only the final landing ascension (A2 / A0) at round 0.
    series = RunStore(experiment).get_series([experiment.name])[experiment.name]
    assert series["eval_steps"] == [0]
    assert series["eval_chars"]["铁甲战士"]["ascension"] == [2.0]
    assert series["eval_chars"]["静默猎手"]["ascension"] == [0.0]
    assert series["eval_curriculum"]["0"]["铁甲战士"]["forced_by_win_rate"] is True
    assert len(series["eval_curriculum"]["0"]["铁甲战士"]["cascade"]) == 3


def test_curriculum_resume_never_silently_resets_missing_progress(tmp_path: Path) -> None:
    from autospire.training._support import PolicyVersion
    from autospire.training.online_runtime import _initial_training_state

    config = TrainingConfig.from_json(_base_fields(
        curriculum={"initialAscension": 8}, evaluation={"everyRounds": 64, "seeds": ["EV1"]},
    ))
    version = PolicyVersion(64, 256, "session:256")
    metadata = CheckpointMetadata(
        tmp_path, 64, {}, {}, {}, 256, training_configuration=config.fields,
    )
    with pytest.raises(CheckpointError, match="curriculum"):
        _initial_training_state(version, metadata, None, config)


def test_fixed_openings_balance_96_groups_and_rotate_partial_rounds_across_resume() -> None:
    from collections import Counter

    from autospire.training.evaluate import fixed_targets
    from autospire.training.online import _round_targets

    characters = ["Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"]
    config = TrainingConfig.from_json(_base_fields(rolloutCharacters=characters, groupsPerRound=96))
    expected = (
        RunTarget("Ironclad", 9), RunTarget("Silent", 9), RunTarget("Defect", 10),
        RunTarget("Regent", 10), RunTarget("Necrobinder", 9), RunTarget("Fool", 9),
    )
    targets = fixed_targets(config)
    assert targets == expected
    assert Counter(_round_targets(targets, 47, 96)) == dict.fromkeys(expected, 16)
    assert _round_targets(targets, 2, 4) == expected[4:] + expected[:2]


def test_online_training_init_from_relays_weights_with_fresh_state(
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
        evaluation={"everyRounds": 2, "seeds": ["EVAL01", "EVAL02"]},
    )
    cfg = TrainingConfig.from_json(fields)
    src_ckpts = tmp_path / "source-exp" / "checkpoints"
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
    assert r1_meta.optimizer_updates == 1
    assert r1_meta.evaluated_round == 0
    assert r1_meta.online_policy_id != src_meta.online_policy_id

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


def test_online_training_critic_warmup_freezes_actor_then_unfreezes_and_resumes_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from autospire.training.checkpoint import load_checkpoint_weights
    from autospire.training.online import train_configured_online

    exp = tmp_path / "critic-warmup"
    _install_stub_collector(monkeypatch, checkpoints=exp / "checkpoints")
    model_cfg = _default_model_config()
    base = _base_fields(
        rounds=1,
        criticWarmupRounds=1,
        warmupUpdates=32,
        checkpointEveryRounds=1,
        checkpointArchiveEveryRounds=0,
    )

    ev1: list[JSONValue] = []
    w0: dict[str, torch.Tensor] = {}

    def _capture_ev1(event: JSONValue) -> None:
        ev1.append(event)
        if not w0 and (exp / "checkpoints" / "round-0" / "checkpoint.json").is_file():
            w0.update(load_checkpoint_weights(load_checkpoint(exp / "checkpoints", 0).metadata))

    asyncio.run(train_configured_online(model_cfg, TrainingConfig.from_json(base), exp, emit=_capture_ev1))
    assert w0
    w1 = load_checkpoint_weights(load_checkpoint(exp / "checkpoints", 1).metadata)

    # Round 1 is Critic-only warmup: Actor & shared trunk weights must be bit-for-bit unchanged, Critic must update.
    actor_keys = [k for k in w0 if not k.startswith("critic.")]
    critic_keys = [k for k in w0 if k.startswith("critic.")]
    assert all(torch.equal(w0[k], w1[k]) for k in actor_keys)
    assert any(not torch.equal(w0[k], w1[k]) for k in critic_keys)
    started = _events_of_type(ev1, "rloo_started")[0]
    assert started["critic_warmup_rounds"] == 1
    r1_commit = _events_of_type(ev1, "rloo_round_committed")[0]
    assert r1_commit["committed_policy_decisions"] == 0
    optimizer1 = load_checkpoint(exp / "checkpoints", 1).optimizer_state
    assert optimizer1["optimizer.actor_step"].item() == 0
    assert optimizer1["optimizer.critic_step"].item() == 1

    # Resume into Round 2 (post-warmup): checkpoint loads cleanly and Actor unfreezes and updates.
    restored = load_checkpoint(exp / "checkpoints", 1).metadata
    ev2: list[JSONValue] = []
    asyncio.run(train_configured_online(
        model_cfg, TrainingConfig.from_json({**base, "rounds": 2}), exp,
        emit=ev2.append, restored=restored,
    ))
    w2 = load_checkpoint_weights(load_checkpoint(exp / "checkpoints", 2).metadata)
    assert any(not torch.equal(w1[k], w2[k]) for k in actor_keys)
    r2_commit = _events_of_type(ev2, "rloo_round_committed")[0]
    assert int(r2_commit["committed_policy_decisions"]) > 0  # type: ignore[arg-type]
    optimizer2 = load_checkpoint(exp / "checkpoints", 2).optimizer_state
    assert optimizer2["optimizer.actor_step"].item() == 1
    assert optimizer2["optimizer.critic_step"].item() == 2
    assert json_object(r2_commit["summary"], "summary")["learning_rate"] == pytest.approx(real(base, "learningRate") / 32)


def test_checkpoint_v10_seamless_resume_toggling_ytree_forking_false_true_false(tmp_path: Path) -> None:
    """autospire-checkpoint-v10 resumes seamlessly across forking.enabled False -> True -> False without persisting FamilyBuffer."""
    from autospire.config import ModelConfig
    from autospire.json_types import JSONObject
    from autospire.training.online import train_configured_online

    model_cfg = ModelConfig.from_json({
        "width": 16,
        "heads": 2,
        "sceneLayers": "A",
        "precision": "float32",
        "critic": {"layers": 1, "valueMax": 9.5},
    })
    exp = tmp_path / "fork-toggle-resume"
    checkpoints = exp / "checkpoints"

    def _cfg(rounds: int, *, forking_enabled: bool) -> TrainingConfig:
        fields: JSONObject = {
            "rounds": rounds,
            "groupsPerRound": 4,
            "groupSize": 1,
            "trainingSeed": 31415,
            "checkpointEveryRounds": 1,
            "asyncPipelineLag": 3,
            "rolloutConcurrency": 4,
            "rolloutBatchSize": 4,
            "rolloutCharacters": ["Ironclad"],
            "rolloutAscensions": {"Ironclad": 0},
            "learningRate": 0.001,
            "updateMinibatches": 2,
            "ppoEpochs": 1,
            "trainingMemoryBudgetMiB": 512,
            "forking": {
                "enabled": forking_enabled,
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
            "engine": {
                "fork": "vendor/spire-sim",
                "character": "Ironclad",
                "decisionBudget": 400,
                "timeoutSeconds": 15.0,
            },
        }
        return TrainingConfig.from_json(fields)

    # Segment 1: forking=False (round 1)
    ev1: list[JSONValue] = []
    asyncio.run(train_configured_online(model_cfg, _cfg(1, forking_enabled=False), exp, emit=ev1.append))
    ckpt1 = load_checkpoint(checkpoints, 1)
    assert ckpt1.metadata.format == "autospire-checkpoint-v10"
    r1_summary = json_object(_events_of_type(ev1, "rloo_round_committed")[0]["summary"], "r1 summary")
    assert r1_summary["fork_steps"] == 0
    assert "fork_trigger_rate" not in r1_summary

    # Segment 2: resume with forking=True (round 2)
    ev2: list[JSONValue] = []
    asyncio.run(train_configured_online(
        model_cfg, _cfg(2, forking_enabled=True), exp, emit=ev2.append, restored=ckpt1.metadata,
    ))
    ckpt2 = load_checkpoint(checkpoints, 2)
    assert ckpt2.metadata.format == "autospire-checkpoint-v10"
    assert ckpt2.metadata.optimizer_updates > ckpt1.metadata.optimizer_updates
    r2_summary = json_object(_events_of_type(ev2, "rloo_round_committed")[0]["summary"], "r2 summary")
    assert "fork_trigger_rate" in r2_summary
    assert int(r2_summary["fork_steps"]) > 0  # type: ignore[arg-type]

    # Segment 3: resume with forking=False (round 3)
    ev3: list[JSONValue] = []
    asyncio.run(train_configured_online(
        model_cfg, _cfg(3, forking_enabled=False), exp, emit=ev3.append, restored=ckpt2.metadata,
    ))
    ckpt3 = load_checkpoint(checkpoints, 3)
    assert ckpt3.metadata.format == "autospire-checkpoint-v10"
    assert ckpt3.metadata.optimizer_updates > ckpt2.metadata.optimizer_updates
    r3_summary = json_object(_events_of_type(ev3, "rloo_round_committed")[0]["summary"], "r3 summary")
    assert r3_summary["fork_steps"] == 0
    assert "fork_trigger_rate" not in r3_summary

"""Tests for online training cancellation, interrupt checkpoints, and periodic/final mirror sync."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock

import pytest

from autospire.config import (
    TrainingConfig,
    read_config,
)
from autospire.engine import RunTarget
from autospire.json_types import JSONValue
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
    CheckpointMetadata,
    load_checkpoint,
)
from autospire.training.checkpoint_store import restore_checkpoint
from tests.autospire._online_helpers import (
    _DEFEAT,
    _VICTORY,
    _assert_journal_matches,
    _assert_local_checkpoint,
    _base_fields,
    _default_model_config,
    _events_of_type,
    _install_stub_collector,
    _write_configs,
)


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


def test_online_training_saves_interrupt_checkpoint_after_committed_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire.training.online import train_online

    model_path, training_path, _ = _write_configs(tmp_path, _base_fields(rounds=3))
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
    evaluate.return_value = [{"wins": 1, "verified_terminal_runs": 1, "attempts": 1}]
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
        episode = RecipeEpisode(run_id, (), (), _DEFEAT, NativeMilestones((1, 0, 0), (0, 0, 0)), 9, policy_id)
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
    assert before_resume.evaluated_openings is None
    assert not completed_evals

    should_cancel = False
    resume_events: list[JSONValue] = []
    asyncio.run(train_configured_online(model_config, configuration, experiment, emit=resume_events.append))

    assert completed_evals == ["EVAL01", "EVAL02"]
    summary, = _events_of_type(resume_events, "rloo_evaluation_summary")
    assert summary["mean_win_rate"] == 1.0
    assert [(e["round"], e["reason"]) for e in _events_of_type(resume_events, "rloo_checkpoint_saved")] == [
        (1, "final"),
    ]
    after_resume = load_checkpoint(checkpoints, 1).metadata
    assert after_resume.completed_rounds == 1
    assert after_resume.evaluated_round == 1
    assert after_resume.online_policy_id == before_resume.online_policy_id
    assert after_resume.evaluated_openings == (("Ironclad", 9),)


def test_online_training_syncs_checkpoints_to_store_including_same_round_overwrite(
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
    assert list(restored_before.evaluation_receipts) == ["round-1-Ironclad-a9"]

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
    assert restored_after.evaluated_openings == (("Ironclad", 9), ("Silent", 9))
    assert restored_after.evaluation_receipts is None
    assert restored_after == replace(load_checkpoint(recovered / "checkpoints", 1).metadata,
                                     directory=restored_after.directory)
    assert load_checkpoint(experiment / "checkpoints", 1).metadata.evaluated_round == 0


def test_cancel_during_serial_warmup_drains_before_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.layers import TransformerStack
    from autospire.torch_model.sampling_policy import SamplingPolicy
    from autospire.training.online import train_online

    model, training, _ = _write_configs(tmp_path, _base_fields(rounds=2))
    experiment = tmp_path / "experiment"
    _install_stub_collector(monkeypatch, checkpoints=experiment / "checkpoints")
    order = []
    release = Event()
    sample = SamplingPolicy.sample_roots_arrays
    seal = TransformerStack.seal_cuda_graphs

    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def blocked(policy, *args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
            value = sample(policy, *args, **kwargs)
            order.append("sample")
            return value

        def close_window(scene):
            seal(scene)
            order.append("sealed")

        def emit(event):
            if event["type"] == "rloo_stopping":
                order.append("stop")
                release.set()

        monkeypatch.setattr(SamplingPolicy, "sample_roots_arrays", blocked)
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

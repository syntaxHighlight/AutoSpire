"""Unit tests for checkpoint publication concurrency, archive state machine, and retention pruning."""

from __future__ import annotations

import asyncio
import errno
import json
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import boto3.exceptions
import pytest
import torch

from autospire.json_types import JSONObject, JSONValue
from autospire.storage import S3Backend, parse_storage
from autospire.training import checkpoint, checkpoint_store, publication
from autospire.training._support import PolicyVersion
from autospire.training.checkpoint import CheckpointError, CheckpointMetadata
from autospire.training.checkpoint_store import CheckpointStore
from autospire.training.curriculum import CurriculumState
from autospire.training.optimizing import make_optimizer
from autospire.training.publication import CheckpointPublisher, TrainingState
from autospire.training.rloo_math import CurriculumObservation
from tests.autospire._builders import (
    InMemoryS3Client,
    make_local_checkpoint,
    make_model_config,
    make_policy,
    make_s3_backend,
    make_training_config,
)

_TRAINING: JSONObject = {"trainingSeed": 2**64 - 1}
_OPTIMIZER: JSONObject = {"learningRate": 0.0003}
_VOCAB: JSONObject = {"recipeVocabularyID": "vocab-1", "tableSize": 100}


def _save(
    experiment: Path,
    completed_rounds: int,
    *,
    archived: bool = False,
    training_configuration: JSONObject | None = None,
) -> CheckpointMetadata:
    return make_local_checkpoint(
        experiment / "checkpoints",
        completed_rounds,
        model_configuration={"width": 16},
        vocabulary=_VOCAB,
        optimizer_configuration=_OPTIMIZER,
        optimizer_updates=completed_rounds,
        online_policy_id=f"sess:{completed_rounds}",
        archived=archived,
        training_configuration=training_configuration,
    )


def test_checkpoint_publisher_serializes_concurrent_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    max_active = 0
    guard = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def slow_prune(ckpt: CheckpointMetadata, *, keep_rounds: frozenset[int] = frozenset()) -> None:
        nonlocal active, max_active
        del ckpt, keep_rounds
        with guard:
            active += 1
            max_active = max(max_active, active)
        entered.set()
        release.wait(timeout=1.0)
        with guard:
            active -= 1

    monkeypatch.setattr(publication, "prune_checkpoints", slow_prune)
    config = make_training_config()
    opt_cfg = config.optimizer_configuration()
    model = torch.nn.Linear(1, 1)
    with ThreadPoolExecutor(max_workers=1) as learner:
        pub = CheckpointPublisher(
            directory=tmp_path, mirror=None, learner=learner, emit=lambda _: None,
            model=model, optimizer=make_optimizer(model, opt_cfg), model_configuration={"width": 1},
            vocabulary=_VOCAB, optimizer_configuration=opt_cfg, configuration=config, local=None, confirmed=None,
        )
        meta = CheckpointMetadata(
            directory=tmp_path, completed_rounds=1, optimizer_updates=1,
            online_policy_id="policy:1", model_configuration={}, vocabulary={},
            optimizer_configuration={}, evaluated_round=0,
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(pub._prune_locked, meta, keep_rounds=frozenset())
            assert entered.wait(timeout=1.0)
            f2 = pool.submit(pub._prune_locked, meta, keep_rounds=frozenset())
            release.set()
            f1.result(timeout=2.0)
            f2.result(timeout=2.0)
    assert max_active == 1


def test_prune_rounds_preserves_archived_and_unknown_and_prunes_unarchived() -> None:
    complete = {0, 64, 512, 576, 1024, 1088, 1152, 1216}
    archived = {512, 1024}
    unknown = {256}
    # 1536 is an incomplete newer directory; 256 has unknown eligibility; 512 & 1024 are archived; 1152 & 1216 are rolling last 2.
    rounds = sorted([0, 64, 256, 512, 576, 1024, 1088, 1152, 1216, 1536], reverse=True)
    removed: list[int] = []
    reported_unknown: list[int] = []
    checkpoint_store._prune_rounds(
        rounds,
        1216,
        is_complete=lambda index: index in complete,
        archive_status=lambda index: (
            "archived" if index in archived else ("unknown" if index in unknown else "unarchived")
        ),
        remove=removed.append,
        on_unknown=reported_unknown.append,
    )
    assert set(removed) == {0, 64, 576, 1088}
    assert reported_unknown == [256]

    # An incomplete unarchived round older than keep_from is pruned, while archived or unknown ones are preserved.
    removed_incomplete: list[int] = []
    checkpoint_store._prune_rounds(
        sorted([512, 1024, 1536, 1600, 1664], reverse=True),
        1664,
        is_complete=lambda index: index in {512, 1600, 1664},
        archive_status=lambda index: "archived" if index == 512 else "unarchived",
        remove=removed_incomplete.append,
    )
    assert set(removed_incomplete) == {1024, 1536}


@pytest.mark.usefixtures("stub_tensor_io")
def test_s3_checkpoint_store_retains_complete_milestones_and_validates_interval(tmp_path: Path) -> None:
    backend, client = make_s3_backend("s3://bucket")
    local = tmp_path / "local"
    store = checkpoint_store.S3CheckpointStore(backend, "exp", _TRAINING)

    # Sync complete rounds: 512 (archived=True), 576 (unarchived), 1088, 1152; plus an incomplete round-1024.
    client.objects[("bucket", "experiments/exp/checkpoints/round-1024/model.pt")] = b"partial"
    for r, is_arch in ((512, True), (576, False), (1088, False), (1152, False)):
        assert store.sync(_save(local, r, archived=is_arch))

    remaining = set(backend.list_prefixes("experiments/exp/checkpoints"))
    assert remaining == {"round-512", "round-1088", "round-1152"}


def test_checkpoint_publisher_publish_if_due_emits_milestone_and_does_not_coalesce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    published: list[tuple[int, str]] = []
    config = make_training_config()
    opt_cfg = config.optimizer_configuration()
    model = torch.nn.Linear(1, 1)

    async def fake_publish(self: CheckpointPublisher, state: TrainingState, reason: str) -> tuple[Path | None, float]:
        del self
        published.append((state.version.completed_rounds, reason))
        return tmp_path / f"round-{state.version.completed_rounds}", 0.0

    monkeypatch.setattr(CheckpointPublisher, "publish", fake_publish)

    def _state(completed: int) -> TrainingState:
        return TrainingState(
            version=PolicyVersion(policy_id=f"p:{completed}", completed_rounds=completed, optimizer_updates=completed),
            ready=None,
            evaluated_round=0,
        )

    async def _run() -> None:
        with ThreadPoolExecutor(max_workers=1) as learner:
            pub = CheckpointPublisher(
                directory=tmp_path, mirror=None, learner=learner, emit=lambda _: None,
                model=model, optimizer=make_optimizer(model, opt_cfg), model_configuration={"width": 1},
                vocabulary=_VOCAB, optimizer_configuration=opt_cfg, configuration=config, local=None, confirmed=None,
                checkpoint_every_rounds=64, checkpoint_archive_every_rounds=512,
            )
            await pub.publish_if_due(_state(64), final=False)
            await pub.publish_if_due(_state(512), final=False)
            await pub.publish_if_due(_state(100), final=False)
            await pub.publish_if_due(_state(101), final=False, promoted=True)

            # Verify _enqueue_mirror preserves milestone entries while queueing periodic rounds.
            class _RunningTask:
                def done(self) -> bool:
                    return False

            pub._mirror_queue = deque()
            pub._mirror_task = _RunningTask()  # type: ignore[assignment]
            m1 = CheckpointMetadata(
                directory=tmp_path / "r1", completed_rounds=64, optimizer_updates=64,
                online_policy_id="p:64", model_configuration={}, vocabulary={},
                optimizer_configuration={}, evaluated_round=0,
            )
            m2 = replace(m1, completed_rounds=128)
            m3 = replace(m1, completed_rounds=512)
            m4 = replace(m1, completed_rounds=576)
            pub._enqueue_mirror(m1, "periodic")
            pub._enqueue_mirror(m2, "periodic")
            pub._enqueue_mirror(m3, "milestone")
            pub._enqueue_mirror(m4, "periodic")
            assert [(m.completed_rounds, r) for m, r in pub._mirror_queue] == [
                (64, "periodic"),
                (128, "periodic"),
                (512, "milestone"),
                (576, "periodic"),
            ]
            assert 512 in pub.protected_archive_rounds

    asyncio.run(_run())
    assert published == [(64, "periodic"), (512, "milestone"), (101, "curriculum")]


def test_publisher_mirrors_same_round_curriculum_change_without_another_tensor_upload(tmp_path: Path) -> None:
    config = make_training_config(curriculum={"initialAscension": 8, "consecutivePasses": 1})
    before = CurriculumState.initial(config)
    before = before.observe([CurriculumObservation("Ironclad", 8, 2, 4)])
    after, decisions = before.advance([{
        "character": "Ironclad", "target_ascension": 8, "greedy": True, "wins": 2,
        "verified_terminal_runs": 2, "attempts": 2,
    }])
    assert decisions[0]["promoted"] is True
    model = torch.nn.Linear(1, 1)
    opt_cfg = config.optimizer_configuration()
    backend, client = make_s3_backend("s3://bucket")
    prefix = "experiments/exp/checkpoints/round-2"
    store = checkpoint_store.S3CheckpointStore(backend, "exp", config.fields)

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as learner:
            publisher = CheckpointPublisher(
                directory=tmp_path / "checkpoints", mirror=store, learner=learner, emit=lambda _: None,
                model=model, optimizer=make_optimizer(model, opt_cfg), model_configuration={"width": 1},
                vocabulary=_VOCAB, optimizer_configuration=opt_cfg, configuration=config, local=None, confirmed=None,
            )
            state = TrainingState(PolicyVersion(2, 0, "policy:2"), None, 2, curriculum=before)
            try:
                await publisher.publish(state, "periodic")
                await publisher.flush()
                assert json.loads(client.objects[("bucket", f"{prefix}/checkpoint.json")])["curriculum_state"] == before.to_json()
                client.fail_upload_keys.update({f"{prefix}/model.pt", f"{prefix}/optimizer.pt"})
                await publisher.publish_if_due(replace(state, curriculum=after), final=False, promoted=True)
                await publisher.flush()
                assert publisher.confirmed is publisher.local
                restored = json.loads(client.objects[("bucket", f"{prefix}/checkpoint.json")])["curriculum_state"]
                assert CurriculumState.from_json(config, restored) == after
                assert checkpoint.read_checkpoint_metadata(publisher.directory, 2).curriculum_state == after.to_json()
            finally:
                await publisher.close()

    asyncio.run(exercise())


@pytest.mark.usefixtures("stub_tensor_io")
def test_changing_archive_interval_respects_persisted_archive_identity_only(tmp_path: Path) -> None:
    backend, _ = make_s3_backend("s3://bucket")
    local = tmp_path / "local"
    store_initial = checkpoint_store.S3CheckpointStore(backend, "exp", _TRAINING)
    for r, archived in ((512, True), (576, False), (1024, True)):
        assert store_initial.sync(_save(local, r, archived=archived))

    # Reopening a fresh store preserves persisted archived=True rounds during prune.
    store_next = checkpoint_store.S3CheckpointStore(backend, "exp", _TRAINING)
    for r in (1088, 1152):
        assert store_next.sync(_save(local, r, archived=False))

    remaining = set(backend.list_prefixes("experiments/exp/checkpoints"))
    assert remaining == {"round-512", "round-1024", "round-1088", "round-1152"}

    # Rounds explicitly marked archived=False are pruned even on milestone-numbered rounds.
    store_explicit = checkpoint_store.S3CheckpointStore(backend, "explicit", _TRAINING)
    for r in (4096, 6144, 6208, 6272):
        assert store_explicit.sync(_save(local / "explicit", r, archived=False))
    assert set(backend.list_prefixes("experiments/explicit/checkpoints")) == {"round-6208", "round-6272"}

    # Local durable CheckpointStore also preserves archived=True rounds.
    durable = tmp_path / "durable"
    local_store = CheckpointStore(durable, local, _TRAINING)
    for r, archived in ((512, True), (576, False), (640, False), (704, False)):
        assert local_store.sync(_save(local / "mirror", r, archived=archived))
    assert {p.name for p in durable.iterdir() if p.is_dir()} == {"round-512", "round-640", "round-704"}


def test_archive_upload_failure_keeps_local_copy_protected_and_reports_on_final(tmp_path: Path) -> None:
    backend, client = make_s3_backend("s3://bucket")
    model_cfg = make_model_config()
    training_cfg = make_training_config(rounds=576, checkpointArchiveEveryRounds=512, evaluation=None)
    opt_cfg = training_cfg.optimizer_configuration()
    model = make_policy(8, model_cfg)
    optimizer = make_optimizer(model, opt_cfg)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()

    store = checkpoint_store.S3CheckpointStore(backend, "exp", training_cfg.fields)
    client.fail_upload_keys.add("experiments/exp/checkpoints/round-512/checkpoint.json")
    events: list[JSONValue] = []

    def make_state(completed: int) -> TrainingState:
        return TrainingState(
            version=PolicyVersion(completed_rounds=completed, optimizer_updates=1, policy_id=f"p:{completed}"),
            ready=None,
            evaluated_round=0,
        )

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner") as learner:
            pub = CheckpointPublisher(
                directory=tmp_path / "checkpoints",
                mirror=store,
                learner=learner,
                emit=events.append,
                model=model,
                optimizer=optimizer,
                model_configuration=model_cfg.to_json(),
                vocabulary={"tableSize": 8},
                optimizer_configuration=opt_cfg,
                configuration=training_cfg,
                local=None,
                confirmed=None,
                checkpoint_every_rounds=64,
                checkpoint_archive_every_rounds=512,
            )
            try:
                # Persist the archive flag before the remote upload.
                await pub.publish_if_due(make_state(512), final=False)
                await pub.flush()
                assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                assert json.loads((tmp_path / "checkpoints/round-512/checkpoint.json").read_bytes())["archived"] is True
                assert 512 in pub.failed_archive_rounds
                assert 512 in pub.protected_archive_rounds

                # Round 576 periodic succeeds locally & remotely; local round-512 must remain protected!
                await pub.publish_if_due(make_state(576), final=False)
                await pub.flush()
                assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                assert (tmp_path / "checkpoints/round-576/checkpoint.json").is_file()
                assert ("bucket", "experiments/exp/checkpoints/round-576/checkpoint.json") in client.objects
                assert ("bucket", "experiments/exp/checkpoints/round-512/checkpoint.json") not in client.objects

                # Final drain while round 512 still fails must explicitly raise and keep local round-512 intact.
                with pytest.raises(CheckpointError, match="round-512"):
                    await pub.publish_if_due(make_state(576), final=True)
                assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                assert any(isinstance(e, dict) and e.get("type") == "rloo_checkpoint_archive_incomplete" for e in events)

                # Once remote recovers, final drain retries and uploads round-512 cleanly.
                client.fail_upload_keys.clear()
                await pub.publish_if_due(make_state(576), final=True)
                assert not pub.failed_archive_rounds
                assert ("bucket", "experiments/exp/checkpoints/round-512/checkpoint.json") in client.objects
            finally:
                await pub.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("injected_error", ["boto3_s3_upload_failed", "unexpected_runtime"])
def test_real_s3_backend_archive_upload_failure_and_unexpected_mirror_error_preserve_local_archive(
    tmp_path: Path, injected_error: str,
) -> None:
    mirror_failed = asyncio.Event()

    class FaultyS3Client(InMemoryS3Client):
        def __init__(self) -> None:
            super().__init__()
            self.fail_key: str | None = "experiments/exp/checkpoints/round-512/checkpoint.json"

        def upload_file(self, Filename: str, Bucket: str, Key: str, Config: object = None) -> None:
            if Key == self.fail_key:
                if injected_error == "boto3_s3_upload_failed":
                    raise boto3.exceptions.S3UploadFailedError(f"Failed to upload {Filename} to {Bucket}/{Key}")
                raise RuntimeError("unexpected non-SDK mirror failure")
            super().upload_file(Filename, Bucket, Key, Config=Config)

    client = FaultyS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=client)

    model_cfg = make_model_config()
    training_cfg = make_training_config(rounds=576, checkpointArchiveEveryRounds=512, evaluation=None)
    opt_cfg = training_cfg.optimizer_configuration()
    model = make_policy(8, model_cfg)
    optimizer = make_optimizer(model, opt_cfg)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    optimizer.step()

    store = checkpoint_store.S3CheckpointStore(backend, "exp", training_cfg.fields)
    events: list[JSONValue] = []

    def emit(event: JSONValue) -> None:
        events.append(event)
        if isinstance(event, dict) and event.get("type") == "rloo_checkpoint_mirror_failed":
            mirror_failed.set()

    def make_state(completed: int) -> TrainingState:
        return TrainingState(
            version=PolicyVersion(completed_rounds=completed, optimizer_updates=1, policy_id=f"p:{completed}"),
            ready=None,
            evaluated_round=0,
        )

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner") as learner:
            pub = CheckpointPublisher(
                directory=tmp_path / "checkpoints",
                mirror=store,
                learner=learner,
                emit=emit,
                model=model,
                optimizer=optimizer,
                model_configuration=model_cfg.to_json(),
                vocabulary={"tableSize": 8},
                optimizer_configuration=opt_cfg,
                configuration=training_cfg,
                local=None,
                confirmed=None,
                checkpoint_every_rounds=64,
                checkpoint_archive_every_rounds=512,
            )
            try:
                await pub.publish_if_due(make_state(512), final=False)
                if injected_error == "boto3_s3_upload_failed":
                    await pub.flush()
                    assert 512 in pub.failed_archive_rounds
                    assert 512 in pub.protected_archive_rounds
                    assert any(isinstance(e, dict) and e.get("type") == "rloo_checkpoint_mirror_failed" for e in events)
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()

                    # Publish round 576 and flush: local round-512 must remain protected and intact.
                    await pub.publish_if_due(make_state(576), final=False)
                    await pub.flush()
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                    assert ("bucket", "experiments/exp/checkpoints/round-512/checkpoint.json") not in client.objects

                    # Final drain while still failing raises and keeps local round-512 intact.
                    with pytest.raises(CheckpointError, match="round-512"):
                        await pub.publish_if_due(make_state(576), final=True)
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()

                    # Once remote recovers, retry succeeds, protection lifts, and local round-512 can be pruned.
                    client.fail_key = None
                    await pub.publish_if_due(make_state(576), final=True)
                    assert not pub.failed_archive_rounds
                    assert not pub.protected_archive_rounds
                    assert ("bucket", "experiments/exp/checkpoints/round-512/checkpoint.json") in client.objects
                    assert not (tmp_path / "checkpoints/round-512").exists()
                else:
                    # Wait for background mirror task to emit failure and finish without calling flush first.
                    await asyncio.wait_for(mirror_failed.wait(), timeout=5.0)
                    await asyncio.sleep(0.02)
                    assert 512 in pub.failed_archive_rounds
                    assert 512 in pub.protected_archive_rounds
                    assert any(isinstance(e, dict) and e.get("type") == "rloo_checkpoint_mirror_failed" for e in events)
                    # Enqueueing the next round must reap and surface the unexpected error, never deleting round-512.
                    with pytest.raises(RuntimeError, match="unexpected non-SDK mirror failure"):
                        await pub.publish_if_due(make_state(576), final=False)
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
                    with pytest.raises(RuntimeError, match="unexpected non-SDK mirror failure"):
                        await pub.flush()
                    assert (tmp_path / "checkpoints/round-512/checkpoint.json").is_file()
            finally:
                await pub.close()

    asyncio.run(exercise())


@pytest.mark.usefixtures("stub_tensor_io")
@pytest.mark.parametrize("backend_kind", ["local", "s3"])
@pytest.mark.parametrize(
    ("scenario", "expect_512_kept"),
    [
        ("corrupt_negative_updates", True),
        ("corrupt_json", True),
        ("read_error", True),
        ("incomplete_no_manifest", False),
        ("archived_interval_zero", True),
        ("unarchived_matching_interval", False),
    ],
)
def test_archive_eligibility_three_state_matrix_for_local_and_s3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend_kind: str,
    scenario: str,
    expect_512_kept: bool,
) -> None:
    local_src = tmp_path / "src"
    is_archived_512 = scenario != "unarchived_matching_interval"
    ckpt_512 = _save(local_src, 512, archived=is_archived_512)
    ckpt_576 = _save(local_src, 576, archived=False)
    ckpt_640 = _save(local_src, 640, archived=False)

    if backend_kind == "local":
        durable = tmp_path / "durable"
        store_init = CheckpointStore(durable, local_src, _TRAINING)
        assert store_init.sync(ckpt_512)
        assert store_init.sync(ckpt_576)

        r512_dir = durable / "round-512"
        if scenario == "corrupt_negative_updates":
            doc = json.loads((r512_dir / "checkpoint.json").read_bytes())
            doc["optimizer"]["updates"] = -1
            (r512_dir / "checkpoint.json").write_text(json.dumps(doc), encoding="utf-8")
        elif scenario == "corrupt_json":
            (r512_dir / "checkpoint.json").write_bytes(b"{corrupt")
        elif scenario == "incomplete_no_manifest":
            (r512_dir / "checkpoint.json").unlink()
            (r512_dir / "optimizer.pt").unlink()

        before_512 = {p.name: p.read_bytes() for p in r512_dir.iterdir() if p.is_file()}
        store_next = CheckpointStore(durable, local_src, _TRAINING)

        if scenario == "read_error":
            real_open = checkpoint._open_regular

            def fail_open(path: Path):
                if path == r512_dir / "checkpoint.json":
                    raise OSError(errno.EIO, "simulated local manifest read error")
                return real_open(path)

            monkeypatch.setattr(checkpoint, "_open_regular", fail_open)
            with pytest.raises(OSError, match="simulated local manifest read error"):
                store_next.sync(ckpt_640)
        else:
            assert store_next.sync(ckpt_640)

        if expect_512_kept:
            assert r512_dir.is_dir()
            after_512 = {p.name: p.read_bytes() for p in r512_dir.iterdir() if p.is_file()}
            assert after_512 == before_512
            if scenario in ("corrupt_negative_updates", "corrupt_json"):
                assert "round-512" in capsys.readouterr().err
        else:
            assert not r512_dir.exists()
        return

    # S3 path with real S3Backend + InMemoryS3Client.
    backend, client = make_s3_backend("s3://bucket")

    store_init_s3 = checkpoint_store.S3CheckpointStore(backend, "exp", _TRAINING)
    assert store_init_s3.sync(ckpt_512)
    assert store_init_s3.sync(ckpt_576)

    prefix_512 = "experiments/exp/checkpoints/round-512"
    manifest_key = ("bucket", f"{prefix_512}/checkpoint.json")
    if scenario == "corrupt_negative_updates":
        doc = json.loads(client.objects[manifest_key].decode("utf-8"))
        doc["optimizer"]["updates"] = -1
        client.objects[manifest_key] = json.dumps(doc).encode("utf-8")
    elif scenario == "corrupt_json":
        client.objects[manifest_key] = b"{corrupt"
    elif scenario == "read_error":
        client.fail_get_keys.add(manifest_key[1])
    elif scenario == "incomplete_no_manifest":
        del client.objects[manifest_key]
        del client.objects[("bucket", f"{prefix_512}/optimizer.pt")]

    before_s3 = {k: v for k, v in client.objects.items() if k[1].startswith(f"{prefix_512}/")}
    store_next_s3 = checkpoint_store.S3CheckpointStore(backend, "exp", _TRAINING)
    assert store_next_s3.sync(ckpt_640)

    after_s3 = {k: v for k, v in client.objects.items() if k[1].startswith(f"{prefix_512}/")}
    if expect_512_kept:
        assert after_s3 == before_s3
        if scenario in ("corrupt_negative_updates", "corrupt_json", "read_error"):
            assert "round-512" in capsys.readouterr().err
    else:
        assert not after_s3

"""Unit tests for remote experiment watching and status inspection (`autospire.storage_watch`)."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autospire.storage import S3Backend, StorageError, dashboard_run_key, parse_storage
from autospire.storage_watch import archive_run_to_remote, inspect_remote_experiment, watch_remote_experiment
from autospire.training import checkpoint as checkpoint_mod
from autospire.training.checkpoint import _MANIFEST, _OPTIMIZER, _WEIGHTS, EMA_WEIGHTS_NAME, save_checkpoint
from tests.autospire._builders import InMemoryS3Client


def _put_watch_meta(
    fake: InMemoryS3Client,
    experiment: str,
    *,
    run_id: str,
    latest_round: int,
    target_rounds: int = 128,
    synced_round: int = 0,
    updated_at: float = 1000.0,
    file_bytes: int = 100,
) -> None:
    meta = {
        "id": experiment,
        "name": experiment,
        "experiment": experiment,
        "path": f"s3://bucket/experiments/{experiment}/runs/{run_id}",
        "latest_round": latest_round,
        "synced_round": synced_round,
        "target_rounds": target_rounds,
        "eval_count": 0,
        "updated_at": updated_at,
        "file_bytes": file_bytes,
        "kpi": {"round": latest_round, "mean_floors": 25.0, "win_rate": 0.05, "throughput_dec_s": 6000.0},
    }
    fake.objects[("bucket", f"dashboard/meta/{dashboard_run_key(experiment)}.json")] = json.dumps(meta).encode("utf-8")


def _put_complete_ckpt(
    fake: InMemoryS3Client,
    experiment: str,
    round_number: int,
    *,
    tmp_dir: Path | None = None,
    policy_id: str | None = None,
    training_configuration: dict[str, Any] | None = None,
) -> None:
    if tmp_dir is not None:
        meta = save_checkpoint(
            tmp_dir / f"ckpt-{experiment}-{round_number}-{policy_id or 'none'}",
            round_number,
            model_configuration={"width": 16},
            vocabulary={"recipeVocabularyID": "vocab-1", "tableSize": 100},
            optimizer_configuration={"learningRate": 0.0003},
            weights={},
            optimizer_state={},
            optimizer_updates=round_number,
            online_policy_id=policy_id or f"sess:{round_number}",
            training_configuration=training_configuration,
        )
        for name in (_WEIGHTS, _OPTIMIZER, _MANIFEST):
            fake.objects[("bucket", f"experiments/{experiment}/checkpoints/round-{round_number}/{name}")] = (
                meta.directory / name
            ).read_bytes()
        return
    manifest: dict[str, Any] = {
        "format": "autospire-checkpoint-v7",
        "completed_rounds": round_number,
        "model": {"width": 16},
        "vocabulary": {"recipeVocabularyID": "vocab-1", "tableSize": 100},
        "optimizer": {"configuration": {"learningRate": 0.0003}, "updates": round_number},
        "archived": False,
        "online_policy_id": policy_id or f"sess:{round_number}",
    }
    if training_configuration is not None:
        manifest["trainingConfiguration"] = training_configuration
    fake.objects[("bucket", f"experiments/{experiment}/checkpoints/round-{round_number}/{_WEIGHTS}")] = b"w"
    fake.objects[("bucket", f"experiments/{experiment}/checkpoints/round-{round_number}/{_OPTIMIZER}")] = b"o"
    fake.objects[("bucket", f"experiments/{experiment}/checkpoints/round-{round_number}/{_MANIFEST}")] = (
        json.dumps(manifest).encode("utf-8")
    )


def _write_gz_events(fake: InMemoryS3Client, key: str, events: list[dict[str, Any]]) -> None:
    raw = ("\n".join(json.dumps(e) for e in events) + "\n").encode("utf-8")
    fake.objects[("bucket", key)] = gzip.compress(raw)


def test_watch_remote_experiment_completed_stopped_early_and_stalled(tmp_path: Path) -> None:
    fake = InMemoryS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=fake)

    # 1. Older run archive must NOT trigger stopped_early for a newer resumed run_id.
    _write_gz_events(
        fake,
        "experiments/exp1/runs/train-old/events.jsonl.gz",
        [
            {"type": "rloo_started", "run_id": "train-old", "rounds": 64, "completed_rounds": 0, "policy_id": "old:0"},
            {"type": "rloo_completed", "run_id": "train-old", "round": 64, "target_rounds": 64, "policy_id": "old:64"},
        ],
    )
    _put_watch_meta(fake, "exp1", run_id="resume-new", latest_round=64, target_rounds=128, updated_at=1000.0)
    _put_complete_ckpt(fake, "exp1", 64, tmp_dir=tmp_path, policy_id="new:64")

    once_res = watch_remote_experiment(
        location, "exp1", once=True, stall_timeout_seconds=300.0,
        backend=backend, wall_time=lambda: 1050.0,
    )
    assert once_res["status"] == "running"
    assert once_res["exit_code"] == 0
    assert once_res["latest_checkpoint_round"] == 64

    # 2. Progresses to target_rounds + checkpoint + current run archive with explicit rloo_completed -> completed (0).
    now = [1000.0]

    def fake_sleep(dt: float) -> None:
        now[0] += dt
        _put_watch_meta(
            fake, "exp1", run_id="resume-new", latest_round=128, target_rounds=128,
            synced_round=128, updated_at=now[0], file_bytes=200,
        )
        _put_complete_ckpt(fake, "exp1", 128, tmp_dir=tmp_path, policy_id="new:128")
        run_dir = tmp_path / "resume-new"
        run_dir.mkdir(exist_ok=True)
        (run_dir / "events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in [
                {"type": "rloo_started", "run_id": "resume-new", "rounds": 128, "completed_rounds": 64, "policy_id": "new:64"},
                {"type": "rloo_round_committed", "round": 128, "policy_id": "new:128"},
                {"type": "rloo_completed", "run_id": "resume-new", "round": 128, "target_rounds": 128, "policy_id": "new:128"},
            ]) + "\n",
            encoding="utf-8",
        )
        archive_run_to_remote(backend, "exp1", "resume-new", run_dir)

    done_res = watch_remote_experiment(
        location, "exp1", interval_seconds=30.0, stall_timeout_seconds=300.0,
        backend=backend, sleep=fake_sleep, monotonic=lambda: now[0], wall_time=lambda: now[0],
    )
    assert done_res["status"] == "completed"
    assert done_res["exit_code"] == 0
    assert done_res["latest_round"] == 128
    assert done_res["latest_checkpoint_round"] == 128
    assert done_res["run_archived"] is True

    # 3. Current run archived before target_rounds -> stopped_early (2).
    fake2 = InMemoryS3Client()
    backend2 = S3Backend(location, client=fake2)
    _put_watch_meta(fake2, "exp2", run_id="train-1", latest_round=80, target_rounds=128, updated_at=1000.0)
    _put_complete_ckpt(fake2, "exp2", 64, tmp_dir=tmp_path, policy_id="exp2:64")
    _write_gz_events(
        fake2,
        "experiments/exp2/runs/train-1/events.jsonl.gz",
        [
            {"type": "rloo_started", "run_id": "train-1", "rounds": 128, "completed_rounds": 0},
            {"type": "rloo_round_committed", "round": 80, "policy_id": "exp2:80"},
            {"type": "rloo_stopping"},
        ],
    )
    early_res = watch_remote_experiment(
        location, "exp2", interval_seconds=30.0, stall_timeout_seconds=300.0,
        backend=backend2, wall_time=lambda: 1010.0,
    )
    assert early_res["status"] == "stopped_early"
    assert early_res["exit_code"] == 2

    # 4. Unchanged fingerprint past stall_timeout -> stalled (3).
    fake3 = InMemoryS3Client()
    backend3 = S3Backend(location, client=fake3)
    _put_watch_meta(fake3, "exp3", run_id="train-1", latest_round=32, target_rounds=128, updated_at=1000.0)
    t3 = [1000.0]
    stall_res = watch_remote_experiment(
        location, "exp3", interval_seconds=60.0, stall_timeout_seconds=180.0,
        backend=backend3,
        sleep=lambda dt: t3.__setitem__(0, t3[0] + dt),
        monotonic=lambda: t3[0],
        wall_time=lambda: t3[0],
    )
    assert stall_res["status"] == "stalled"
    assert stall_res["exit_code"] == 3


def test_watch_remote_experiment_transient_and_persistent_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire import storage_watch as storage_watch_mod

    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=InMemoryS3Client())
    calls = [0]

    def flaky_inspect(_backend: S3Backend, exp: str, **_kwargs: Any) -> dict[str, Any]:
        calls[0] += 1
        if calls[0] <= 2:
            raise StorageError("transient network blip")
        return {
            "experiment": exp, "meta_present": True, "run_id": "r1",
            "latest_round": 64, "synced_round": 64, "target_rounds": 64,
            "latest_checkpoint_round": 64, "checkpoint_policy_id": "p:64",
            "run_archived": True, "archive_explicit_completed": True,
            "archive_interrupted": False, "archive_error": False,
            "archive_policy_id": "p:64", "archive_latest_round": 64,
            "updated_at": 1000.0, "file_bytes": 10, "eval_count": 0, "kpi": None, "latest_eval": None,
        }

    monkeypatch.setattr(storage_watch_mod, "inspect_remote_experiment", flaky_inspect)
    res = watch_remote_experiment(
        location, "exp1", interval_seconds=1.0, max_consecutive_errors=3,
        backend=backend, sleep=lambda _dt: None,
    )
    assert res["status"] == "completed"
    assert res["exit_code"] == 0

    def always_fail(_backend: S3Backend, _exp: str, **_kwargs: Any) -> dict[str, Any]:
        raise StorageError("s3 down")

    monkeypatch.setattr(storage_watch_mod, "inspect_remote_experiment", always_fail)
    err = watch_remote_experiment(
        location, "exp1", interval_seconds=1.0, max_consecutive_errors=2,
        backend=backend, sleep=lambda _dt: None,
    )
    assert err["status"] == "error"
    assert err["exit_code"] == 1


def test_watch_without_dashboard_detects_completed_from_archive_and_checkpoint(tmp_path: Path) -> None:
    fake = InMemoryS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=fake)

    # 1. archive_run_to_remote emits explicit status.json alongside events.jsonl.gz.
    run_dir = tmp_path / "run-128"
    run_dir.mkdir()
    events = [
        {"type": "rloo_started", "run_id": "train-128", "rounds": 128, "completed_rounds": 0, "policy_id": "sessA:0"},
        {"type": "rloo_round_committed", "round": 128, "policy_id": "sessA:128", "summary": {"valid_runs": 8}},
        {"type": "rloo_completed", "run_id": "train-128", "round": 128, "target_rounds": 128, "policy_id": "sessA:128"},
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    archive_run_to_remote(backend, "exp-nodash", "train-128", run_dir)

    status_key = ("bucket", "experiments/exp-nodash/runs/train-128/status.json")
    assert status_key in fake.objects
    status_doc = json.loads(fake.objects[status_key].decode("utf-8"))
    assert status_doc["completed"] is True
    assert status_doc["explicit_completed"] is True
    assert status_doc["error"] is False
    assert status_doc["latest_round"] == 128
    assert status_doc["target_rounds"] == 128
    assert status_doc["policy_id"] == "sessA:128"

    fake.objects[("bucket", "experiments/exp-nodash/checkpoints/training.json")] = json.dumps({"rounds": 128}).encode()
    _put_complete_ckpt(fake, "exp-nodash", 128, policy_id="sessA:128", tmp_dir=tmp_path)

    # Dashboard is disabled/split-bucket (no dashboard/meta object), yet watch detects completed.
    snap = inspect_remote_experiment(backend, "exp-nodash")
    assert snap["meta_present"] is False
    assert snap["latest_checkpoint_round"] == 128
    assert snap["latest_round"] == 128
    assert snap["checkpoint_policy_id"] == "sessA:128"
    assert snap["run_archived"] is True

    once_res = watch_remote_experiment(location, "exp-nodash", once=True, backend=backend)
    assert once_res["status"] == "completed"
    assert once_res["exit_code"] == 0

    cont_res = watch_remote_experiment(location, "exp-nodash", once=False, backend=backend, sleep=lambda _dt: None)
    assert cont_res["status"] == "completed"
    assert cont_res["exit_code"] == 0

    # 2. Events-only archive WITHOUT rloo_completed is insufficient evidence (unknown), while WITH rloo_completed succeeds.
    fake2 = InMemoryS3Client()
    backend2 = S3Backend(location, client=fake2)
    _put_complete_ckpt(fake2, "exp-events-only", 128, policy_id="sessB:128", tmp_dir=tmp_path)
    _write_gz_events(
        fake2,
        "experiments/exp-events-only/runs/train-1/events.jsonl.gz",
        [
            {"type": "rloo_started", "rounds": 128, "completed_rounds": 0, "policy_id": "sessB:0"},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "sessB:128", "summary": {"valid_runs": 4}},
        ],
    )
    res2_incomplete = watch_remote_experiment(location, "exp-events-only", target_rounds=128, once=True, backend=backend2)
    assert res2_incomplete["status"] == "unknown"
    assert res2_incomplete["exit_code"] == 3

    _write_gz_events(
        fake2,
        "experiments/exp-events-only/runs/train-1/events.jsonl.gz",
        [
            {"type": "rloo_started", "rounds": 128, "completed_rounds": 0, "policy_id": "sessB:0"},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "sessB:128", "summary": {"valid_runs": 4}},
            {"type": "rloo_completed", "round": 128, "target_rounds": 128, "policy_id": "sessB:128"},
        ],
    )
    res2_complete = watch_remote_experiment(location, "exp-events-only", target_rounds=128, once=True, backend=backend2)
    assert res2_complete["status"] == "completed"
    assert res2_complete["exit_code"] == 0


def test_watch_without_dashboard_returns_unknown_and_prevents_old_run_misclassification(tmp_path: Path) -> None:
    location = parse_storage("s3://bucket")
    assert location is not None

    # A. Complete checkpoint at 128 without dashboard or archive -> unknown (not running, not stalled).
    fake_a = InMemoryS3Client()
    backend_a = S3Backend(location, client=fake_a)
    _put_complete_ckpt(fake_a, "exp-a", 128, policy_id="sess:128", tmp_dir=tmp_path)
    once_a = watch_remote_experiment(location, "exp-a", target_rounds=128, once=True, backend=backend_a)
    assert once_a["status"] == "unknown"
    assert once_a["exit_code"] == 3

    t = [0.0]
    cont_a = watch_remote_experiment(
        location, "exp-a", target_rounds=128, interval_seconds=60.0, stall_timeout_seconds=120.0,
        backend=backend_a, sleep=lambda dt: t.__setitem__(0, t[0] + dt), monotonic=lambda: t[0], wall_time=lambda: t[0],
    )
    assert cont_a["status"] == "unknown"
    assert cont_a["exit_code"] == 3

    # B. Old archived run at round 64 must not satisfy target 128 or trigger stopped_early when checkpoint is 64 or 128.
    fake_b = InMemoryS3Client()
    backend_b = S3Backend(location, client=fake_b)
    fake_b.objects[("bucket", "experiments/exp-b/checkpoints/training.json")] = json.dumps({"rounds": 128}).encode()
    _put_complete_ckpt(fake_b, "exp-b", 64, policy_id="old:64", tmp_dir=tmp_path)
    fake_b.objects[("bucket", "experiments/exp-b/runs/train-old/status.json")] = json.dumps({
        "run_id": "train-old", "completed": True, "explicit_completed": True, "interrupted": False, "error": False,
        "latest_round": 64, "target_rounds": 64, "policy_id": "old:64",
    }).encode()
    res_b1 = watch_remote_experiment(location, "exp-b", target_rounds=128, once=True, backend=backend_b)
    assert res_b1["status"] == "unknown"
    assert res_b1["exit_code"] == 3

    _put_complete_ckpt(fake_b, "exp-b", 128, policy_id="new:128", tmp_dir=tmp_path)
    res_b2 = watch_remote_experiment(location, "exp-b", target_rounds=128, once=True, backend=backend_b)
    assert res_b2["status"] == "unknown"
    assert res_b2["exit_code"] == 3

    # C. Old archived run reaching round 128 with a DIFFERENT policy_id must not match new round-128 checkpoint.
    fake_c = InMemoryS3Client()
    backend_c = S3Backend(location, client=fake_c)
    _put_complete_ckpt(fake_c, "exp-c", 128, policy_id="new-sess:128", tmp_dir=tmp_path)
    fake_c.objects[("bucket", "experiments/exp-c/runs/train-old/status.json")] = json.dumps({
        "run_id": "train-old", "completed": True, "explicit_completed": True, "interrupted": False, "error": False,
        "latest_round": 128, "target_rounds": 128, "policy_id": "old-sess:128",
    }).encode()
    res_c = watch_remote_experiment(location, "exp-c", target_rounds=128, once=True, backend=backend_c)
    assert res_c["status"] == "unknown"
    assert res_c["exit_code"] == 3

    # D. Interrupted run archive at round 128 for current policy reports stopped_early (exit 2), not completed.
    fake_d = InMemoryS3Client()
    backend_d = S3Backend(location, client=fake_d)
    _put_complete_ckpt(fake_d, "exp-d", 128, policy_id="sess:128", tmp_dir=tmp_path)
    _write_gz_events(
        fake_d,
        "experiments/exp-d/runs/train-int/events.jsonl.gz",
        [
            {"type": "rloo_started", "rounds": 128, "completed_rounds": 0},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "sess:128"},
            {"type": "rloo_stopping"},
        ],
    )
    res_d = watch_remote_experiment(location, "exp-d", target_rounds=128, once=True, backend=backend_d)
    assert res_d["status"] == "stopped_early"
    assert res_d["exit_code"] == 2

    # E. Stale dashboard metadata from completed 64-round run + resumed run without dashboard completing 128.
    fake_e = InMemoryS3Client()
    backend_e = S3Backend(location, client=fake_e)
    _put_watch_meta(fake_e, "exp-e", run_id="train-old", latest_round=64, target_rounds=64, updated_at=100.0)
    fake_e.objects[("bucket", "experiments/exp-e/runs/train-old/status.json")] = json.dumps({
        "run_id": "train-old", "completed": True, "explicit_completed": True, "interrupted": False, "error": False,
        "latest_round": 64, "target_rounds": 64, "policy_id": "old:64",
    }).encode()
    _put_complete_ckpt(fake_e, "exp-e", 64, policy_id="old:64", tmp_dir=tmp_path)

    # Watching for a higher target (128) while only old 64-round run finished must report unknown, not stopped_early.
    res_e_wait = watch_remote_experiment(
        location, "exp-e", target_rounds=128, once=True, backend=backend_e, wall_time=lambda: 200.0,
    )
    assert res_e_wait["status"] == "unknown"
    assert res_e_wait["exit_code"] == 3

    # Once resumed run without dashboard publishes round 128 checkpoint + archive, watch reports completed.
    _put_complete_ckpt(fake_e, "exp-e", 128, policy_id="new:128", tmp_dir=tmp_path)
    fake_e.objects[("bucket", "experiments/exp-e/runs/resume-new/status.json")] = json.dumps({
        "run_id": "resume-new", "completed": True, "explicit_completed": True, "interrupted": False, "error": False,
        "latest_round": 128, "target_rounds": 128, "policy_id": "new:128",
    }).encode()
    res_e_done = watch_remote_experiment(
        location, "exp-e", target_rounds=128, once=True, backend=backend_e, wall_time=lambda: 200.0,
    )
    assert res_e_done["status"] == "completed"
    assert res_e_done["exit_code"] == 0
    assert res_e_done["run_id"] == "resume-new"

    # F. Continuous watch without dashboard observes checkpoint progress and finishes as completed.
    fake_f = InMemoryS3Client()
    backend_f = S3Backend(location, client=fake_f)
    _put_complete_ckpt(fake_f, "exp-f", 64, policy_id="sess:64", tmp_dir=tmp_path)
    t_f = [0.0]

    def sleep_advance(dt: float) -> None:
        t_f[0] += dt
        _put_complete_ckpt(fake_f, "exp-f", 128, policy_id="sess:128", tmp_dir=tmp_path)
        fake_f.objects[("bucket", "experiments/exp-f/runs/train-f/status.json")] = json.dumps({
            "run_id": "train-f", "completed": True, "explicit_completed": True, "interrupted": False, "error": False,
            "latest_round": 128, "target_rounds": 128, "policy_id": "sess:128",
        }).encode()

    res_f = watch_remote_experiment(
        location, "exp-f", target_rounds=128, interval_seconds=30.0, stall_timeout_seconds=300.0,
        backend=backend_f, sleep=sleep_advance, monotonic=lambda: t_f[0], wall_time=lambda: t_f[0],
    )
    assert res_f["status"] == "completed"
    assert res_f["exit_code"] == 0


def test_watch_caches_immutable_archive_events_and_prefers_status_json() -> None:
    location = parse_storage("s3://bucket")
    assert location is not None

    # 1. Across repeated watch polls with missing meta, legacy events.jsonl.gz is read & decompressed at most once.
    fake = InMemoryS3Client()
    backend = S3Backend(location, client=fake)
    _put_complete_ckpt(fake, "exp-cache", 64, policy_id="sess:64")
    _write_gz_events(
        fake,
        "experiments/exp-cache/runs/train-old/events.jsonl.gz",
        [
            {"type": "rloo_started", "rounds": 64, "completed_rounds": 0},
            {"type": "rloo_round_committed", "round": 64, "policy_id": "sess:64"},
        ],
    )

    read_counts: dict[str, int] = {}
    orig_read = backend.read_bytes_optional

    def counting_read(key: str) -> bytes | None:
        read_counts[key] = read_counts.get(key, 0) + 1
        return orig_read(key)

    backend.read_bytes_optional = counting_read  # type: ignore[method-assign]

    t = [0.0]
    res = watch_remote_experiment(
        location, "exp-cache", target_rounds=128, interval_seconds=30.0, stall_timeout_seconds=120.0,
        backend=backend, sleep=lambda dt: t.__setitem__(0, t[0] + dt), monotonic=lambda: t[0], wall_time=lambda: t[0],
    )
    assert res["status"] == "unknown"
    # 5 polls (t = 0, 30, 60, 90, 120), but the immutable events.jsonl.gz was fetched only once.
    assert read_counts["experiments/exp-cache/runs/train-old/events.jsonl.gz"] == 1

    # 2. When a newer status.json archive already proves completion, older events.jsonl.gz-only runs are never downloaded.
    fake2 = InMemoryS3Client()
    backend2 = S3Backend(location, client=fake2)
    _put_complete_ckpt(fake2, "exp-pref", 128, policy_id="new:128")
    _write_gz_events(
        fake2,
        "experiments/exp-pref/runs/train-001/events.jsonl.gz",
        [{"type": "rloo_round_committed", "round": 64, "policy_id": "old:64"}],
    )
    fake2.objects[("bucket", "experiments/exp-pref/runs/resume-002/status.json")] = json.dumps({
        "run_id": "resume-002", "completed": True, "explicit_completed": True, "interrupted": False,
        "latest_round": 128, "target_rounds": 128, "policy_id": "new:128",
    }).encode()

    read_counts2: dict[str, int] = {}
    orig_read2 = backend2.read_bytes_optional

    def counting_read2(key: str) -> bytes | None:
        read_counts2[key] = read_counts2.get(key, 0) + 1
        return orig_read2(key)

    backend2.read_bytes_optional = counting_read2  # type: ignore[method-assign]

    res2 = watch_remote_experiment(location, "exp-pref", target_rounds=128, once=True, backend=backend2)
    assert res2["status"] == "completed"
    assert res2["run_id"] == "resume-002"
    assert "experiments/exp-pref/runs/train-001/events.jsonl.gz" not in read_counts2


@pytest.mark.parametrize("with_dashboard", [False, True])
@pytest.mark.parametrize(
    ("case", "expected_status", "expected_exit"),
    [
        ("different_policy_completed", "unknown", 3),
        ("final_eval_error", "stopped_early", 2),
        ("interrupted_at_target", "stopped_early", 2),
        ("intermediate_target_reached", "target_reached", 0),
        ("explicit_completed", "completed", 0),
    ],
)
def test_watch_completion_semantics_with_production_manifests_and_events(
    tmp_path: Path, with_dashboard: bool, case: str, expected_status: str, expected_exit: int,
) -> None:
    from autospire.training import DASHBOARD_EVENT_TYPES

    assert "rloo_completed" in DASHBOARD_EVENT_TYPES

    fake = InMemoryS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=fake)

    exp = f"exp-{case}-{int(with_dashboard)}"
    own_target = 4096 if case == "intermediate_target_reached" else 128
    watch_target = 128 if case == "intermediate_target_reached" else None

    _put_complete_ckpt(
        fake, exp, 128, policy_id="cur-sess:128", tmp_dir=tmp_path,
        training_configuration={"rounds": own_target},
    )
    fake.objects[("bucket", f"experiments/{exp}/checkpoints/training.json")] = json.dumps(
        {"rounds": own_target},
    ).encode("utf-8")

    run_id = "run-current"
    if with_dashboard:
        _put_watch_meta(
            fake, exp, run_id=run_id, latest_round=128, target_rounds=own_target,
            synced_round=128, updated_at=1000.0,
        )

    events: list[dict[str, Any]] | None = None
    if case == "different_policy_completed":
        events = [
            {"type": "rloo_started", "run_id": run_id, "rounds": 128, "completed_rounds": 0, "policy_id": "old-sess:0"},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "old-sess:128"},
            {"type": "rloo_completed", "run_id": run_id, "round": 128, "target_rounds": 128, "policy_id": "old-sess:128"},
        ]
    elif case == "final_eval_error":
        events = [
            {"type": "rloo_started", "run_id": run_id, "rounds": 128, "completed_rounds": 0, "policy_id": "cur-sess:0"},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "cur-sess:128"},
            {"type": "rloo_checkpoint_saved", "round": 128, "reason": "evaluation_error", "policy_id": "cur-sess:128"},
        ]
    elif case == "interrupted_at_target":
        events = [
            {"type": "rloo_started", "run_id": run_id, "rounds": 128, "completed_rounds": 0, "policy_id": "cur-sess:0"},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "cur-sess:128"},
            {"type": "rloo_stopping"},
            {"type": "rloo_checkpoint_saved", "round": 128, "reason": "interrupt", "policy_id": "cur-sess:128"},
        ]
    elif case == "explicit_completed":
        events = [
            {"type": "rloo_started", "run_id": run_id, "rounds": 128, "completed_rounds": 0, "policy_id": "cur-sess:0"},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "cur-sess:128"},
            {"type": "rloo_completed", "run_id": run_id, "round": 128, "target_rounds": 128, "policy_id": "cur-sess:128"},
        ]

    if events is not None:
        run_dir = tmp_path / f"dir-{exp}"
        run_dir.mkdir()
        (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        archive_run_to_remote(backend, exp, run_id, run_dir)

    res = watch_remote_experiment(
        location, exp, target_rounds=watch_target, once=True, backend=backend, wall_time=lambda: 1010.0,
    )
    assert res["status"] == expected_status, res
    assert res["exit_code"] == expected_exit


@pytest.mark.parametrize("manifest_mode", ["production_ema", "has_ema_flag"])
def test_watch_remote_experiment_ignores_checkpoint_missing_required_ema_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest_mode: str,
) -> None:
    def write_arrays(path: Path, arrays: Mapping[str, object]) -> None:
        assert not arrays
        path.write_bytes(path.name.encode())

    monkeypatch.setattr(checkpoint_mod, "_write_arrays", write_arrays)

    fake = InMemoryS3Client()
    location = parse_storage("s3://bucket")
    assert location is not None
    backend = S3Backend(location, client=fake)
    exp = f"exp-watch-ema-{manifest_mode}"

    # Complete round-64 without EMA, plus round-128 declaring EMA but missing ema_model.pt.
    _put_complete_ckpt(fake, exp, 64, policy_id="sess:64", tmp_dir=tmp_path)
    if manifest_mode == "production_ema":
        ckpt128 = save_checkpoint(
            tmp_path / f"ckpt128-{manifest_mode}",
            128,
            model_configuration={"width": 16},
            vocabulary={"recipeVocabularyID": "vocab-1", "tableSize": 100},
            optimizer_configuration={"learningRate": 0.0003},
            weights={},
            optimizer_state={},
            ema_weights={},
            ema_step=128,
            optimizer_updates=128,
            online_policy_id="sess:128",
            training_configuration={"rounds": 128},
        )
        for fname in (_WEIGHTS, _OPTIMIZER, _MANIFEST):
            fake.objects[("bucket", f"experiments/{exp}/checkpoints/round-128/{fname}")] = (
                ckpt128.directory / fname
            ).read_bytes()
    else:
        fake.objects[("bucket", f"experiments/{exp}/checkpoints/round-128/{_WEIGHTS}")] = b"w"
        fake.objects[("bucket", f"experiments/{exp}/checkpoints/round-128/{_OPTIMIZER}")] = b"o"
        fake.objects[("bucket", f"experiments/{exp}/checkpoints/round-128/{_MANIFEST}")] = json.dumps({
            "online_policy_id": "sess:128",
            "trainingConfiguration": {"rounds": 128},
            "has_ema": True,
        }).encode("utf-8")

    run_dir = tmp_path / f"run-{manifest_mode}"
    run_dir.mkdir()
    (run_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [
            {"type": "rloo_started", "run_id": "train-128", "rounds": 128, "completed_rounds": 0, "policy_id": "sess:0"},
            {"type": "rloo_round_committed", "round": 128, "policy_id": "sess:128"},
            {"type": "rloo_completed", "run_id": "train-128", "round": 128, "target_rounds": 128, "policy_id": "sess:128"},
        ]) + "\n",
        encoding="utf-8",
    )
    archive_run_to_remote(backend, exp, "train-128", run_dir)

    snap_incomplete = inspect_remote_experiment(backend, exp)
    assert snap_incomplete["latest_checkpoint_round"] == 64
    res_incomplete = watch_remote_experiment(location, exp, target_rounds=128, once=True, backend=backend)
    assert res_incomplete["status"] == "unknown"
    assert res_incomplete["exit_code"] == 3

    # Upload ema_model.pt -> round-128 becomes complete and watch confirms completed.
    fake.objects[("bucket", f"experiments/{exp}/checkpoints/round-128/{EMA_WEIGHTS_NAME}")] = b"ema"
    snap_complete = inspect_remote_experiment(backend, exp)
    assert snap_complete["latest_checkpoint_round"] == 128
    assert snap_complete["checkpoint_policy_id"] == "sess:128"
    res_complete = watch_remote_experiment(location, exp, target_rounds=128, once=True, backend=backend)
    assert res_complete["status"] == "completed"
    assert res_complete["exit_code"] == 0

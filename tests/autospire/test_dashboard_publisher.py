"""Unit tests for live dashboard snapshot publishing (`autospire.training.dashboard_publish`)."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

import pytest

from autospire.storage import StorageError, dashboard_run_key, parse_storage, resolve_dashboard_storage
from autospire.storage_watch import archive_run_to_remote
from autospire.training.dashboard_publish import DashboardPublisher, publish_benchmark_snapshot
from tests.autospire._builders import make_s3_backend


def test_dashboard_publisher_and_archive_to_s3(tmp_path: Path) -> None:
    backend, fake = make_s3_backend("s3://autospire")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events = [
        {"type": "rloo_started", "rounds": 64, "optimizer": "muon"},
        {
            "type": "rloo_round_committed",
            "round": 1,
            "committed_policy_decisions": 1000,
            "committed_policy_decisions_per_second": 500.0,
            "commit_interval_seconds": 2.0,
            "summary": {"mean_floors_reached": 12.5, "max_floors_reached": 20, "valid_runs": 8, "wins": 0, "act1_boss_wins": 2},
        },
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    (run_dir / "gpu-summary.json").write_text(json.dumps({"utilization_pct": 85.0}), encoding="utf-8")

    pub = DashboardPublisher(backend, "R1", "train-01", run_dir)
    assert pub.every_rounds == 32
    pub.close()

    key = dashboard_run_key("R1")
    meta = json.loads(fake.objects[("autospire", f"dashboard/meta/{key}.json")])
    assert meta["id"] == key and meta["latest_round"] == 1 and meta["experiment"] == "R1"
    series = json.loads(gzip.decompress(fake.objects[("autospire", f"dashboard/runs/{key}.json.gz")]))
    assert series["round_steps"] == [1]
    assert series["round_metrics"]["core/mean_floors"] == [12.5]
    assert series["round_metrics"]["sys/decisions"] == [1000]

    # Resuming the same experiment reuses the exact same key and continues one unified series.
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    resume_events = [
        {"type": "rloo_started", "rounds": 100, "completed_rounds": 1, "learning_rate": 0.0005, "optimizer": "muon"},
        {
            "type": "rloo_round_committed",
            "round": 2,
            "committed_policy_decisions": 1200,
            "committed_policy_decisions_per_second": 600.0,
            "commit_interval_seconds": 2.0,
            "summary": {"mean_floors_reached": 15.0, "max_floors_reached": 22, "valid_runs": 8, "wins": 1, "act1_boss_wins": 3},
        },
    ]
    (resume_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in resume_events) + "\n", encoding="utf-8")
    pub2 = DashboardPublisher(backend, "R1", "resume-02", resume_dir)
    pub2.close()
    resumed_series = json.loads(gzip.decompress(fake.objects[("autospire", f"dashboard/runs/{key}.json.gz")]))
    assert resumed_series["round_steps"] == [1, 2]
    assert resumed_series["round_metrics"]["core/mean_floors"] == [12.5, 15.0]

    archive_run_to_remote(backend, "R1", "train-01", run_dir)
    archived_gz = fake.objects[("autospire", "experiments/R1/runs/train-01/events.jsonl.gz")]
    assert len(gzip.decompress(archived_gz).decode().splitlines()) == 2

    publish_benchmark_snapshot(backend, "trial-01", run_dir)
    bench_key = dashboard_run_key("bench", "trial-01")
    assert ("autospire", f"dashboard/meta/{bench_key}.json") in fake.objects
    assert ("autospire", f"dashboard/runs/{bench_key}.json.gz") in fake.objects


def test_dashboard_publisher_debounces_burst_force_skips_unchanged_and_throttles(tmp_path: Path) -> None:
    backend, fake = make_s3_backend("s3://autospire")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    events_path = run_dir / "events.jsonl"

    def append_event(ev: dict[str, Any]) -> None:
        with events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(ev) + "\n")

    append_event({"type": "rloo_started", "rounds": 64, "optimizer": "muon"})

    pub = DashboardPublisher(backend, "R1", "burst-01", run_dir, every_rounds=32, debounce_seconds=0.06)
    pub.start()
    try:
        # Simulate 6 back-to-back per-character evaluation events with force=True.
        for idx, char in enumerate(("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")):
            ev = {
                "type": "rloo_evaluation", "round": 128, "character": char,
                "verified_terminal_runs": 16, "wins": idx, "mean_floors_reached": 20.0 + idx,
            }
            append_event(ev)
            pub.notify_event(ev)
            time.sleep(0.005)

        # Wait past debounce window: all 6 events should coalesce into ONE publish (2 PUTs).
        deadline = time.monotonic() + 2.0
        while len(fake.uploads) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.08)
        assert len(fake.uploads) == 2

        # Another force notify with NO new bytes in events.jsonl must skip re-upload.
        pub.notify(force=True)
        time.sleep(0.10)
        assert len(fake.uploads) == 2

        # Round 129 is not divisible by 32 -> must not trigger a periodic upload.
        ev129 = {
            "type": "rloo_round_committed", "round": 129, "committed_policy_decisions": 1000,
            "summary": {"mean_floors_reached": 25.0, "max_floors_reached": 35, "valid_runs": 8, "wins": 1},
        }
        append_event(ev129)
        pub.notify_event(ev129)
        time.sleep(0.10)
        assert len(fake.uploads) == 2

        # Round 160 is divisible by 32 -> must upload immediately on the background thread.
        ev160 = {
            "type": "rloo_round_committed", "round": 160, "committed_policy_decisions": 1000,
            "summary": {"mean_floors_reached": 26.0, "max_floors_reached": 36, "valid_runs": 8, "wins": 1},
        }
        append_event(ev160)
        pub.notify_event(ev160)
        deadline = time.monotonic() + 1.0
        while len(fake.uploads) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(fake.uploads) == 4
    finally:
        pub.close()
    # close() after already up-to-date publish must not re-upload unchanged data.
    assert len(fake.uploads) == 4


def test_resolve_dashboard_storage_decouples_from_checkpoint_storage() -> None:
    local = parse_storage("/tmp/local-runs")
    remote = parse_storage("s3://autospire/team")
    other = parse_storage("s3://panel-bucket/live")
    assert local is not None and remote is not None and other is not None

    assert resolve_dashboard_storage(None, None) is None
    assert resolve_dashboard_storage(None, local) is None
    assert resolve_dashboard_storage(None, remote) == remote
    assert resolve_dashboard_storage("s3://panel-bucket/live", local) == other
    assert resolve_dashboard_storage("s3://panel-bucket/live", None) == other
    assert resolve_dashboard_storage("none", remote) is None
    assert resolve_dashboard_storage("OFF", remote) is None

    for bad in ("", "   ", "/local/dir", "s3://", "s3:///prefix"):
        with pytest.raises(ValueError, match="dashboard-storage|Invalid S3"):
            resolve_dashboard_storage(bad, local)


def test_dashboard_publisher_preserves_custom_display_path(tmp_path: Path) -> None:
    backend, fake = make_s3_backend("s3://autospire")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "events.jsonl").write_text(
        json.dumps({"type": "rloo_round_committed", "round": 1, "summary": {"valid_runs": 4}}) + "\n",
        encoding="utf-8",
    )
    pub = DashboardPublisher(backend, "R1", "train-local", run_dir, display_path="/data/AutoSpire/R1")
    pub.close()
    meta = json.loads(fake.objects[("autospire", "dashboard/meta/R1.json")].decode("utf-8"))
    assert meta["path"] == "/data/AutoSpire/R1"


def test_dashboard_publisher_preserves_history_on_transient_seed_error(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({"type": "rloo_round_committed", "round": 2, "summary": {"mean_floors_reached": 10.0}}) + "\n",
        encoding="utf-8",
    )

    prior_series = {
        "round_steps": [1],
        "round_elapsed": [1.0],
        "round_metrics": {"core/mean_floors": [5.0]},
    }
    prior_gz = gzip.compress(json.dumps(prior_series).encode("utf-8"))

    backend, fake = make_s3_backend("s3://bucket")
    fake.objects[("bucket", "dashboard/runs/exp1.json.gz")] = prior_gz
    fake.fail_get_keys.add("dashboard/runs/exp1.json.gz")

    pub = DashboardPublisher(backend, "exp1", "run-2", tmp_path, seed_existing=True)
    with pytest.raises(StorageError, match="injected get failure"):
        pub._publish_once()
    assert pub._cache is None
    assert not fake.uploads

    fake.fail_get_keys.clear()
    pub._publish_once()
    assert pub._cache is not None
    uploaded_series = json.loads(gzip.decompress(fake.objects[("bucket", "dashboard/runs/exp1.json.gz")]))
    assert uploaded_series["round_steps"] == [1, 2]

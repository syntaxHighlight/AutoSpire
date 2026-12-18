"""Smoke-test the P0 command against the built release simulator."""


import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]


def test_native_benchmark_reports_truncated_games_and_disjoint_seeds(tmp_path: Path) -> None:
    if not (ROOT / "vendor/spire-sim/target/campaign/release/libspire_native.rlib").exists() or not shutil.which("rustc"):
        pytest.skip("requires built Rust engine and rustc")
    output = tmp_path / "p0.json"
    command = [
        sys.executable,
        str(ROOT / "scripts/bench_native.py"),
        "--seed",
        "30300",
        "--threads",
        "1",
        "2",
        "--games",
        "2",
        "--warmup",
        "1",
        "--max-steps",
        "1",
        "--output",
        str(output),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode != 0 and "Incomplete benchmark" in result.stderr
    report = json.loads(output.read_text())
    assert not report["complete"]
    assert [entry["measured"]["threads"] for entry in report["results"]] == [1, 2]
    seeds = set()
    for entry in report["results"]:
        for label, games in (("warmup", 1), ("measured", 2)):
            batch = entry[label]
            assert batch["native_steps"] == batch["truncated"] == games
            assert batch["terminal"] == batch["failed"] == 0
            assert batch["substantive"] + batch["forced"] == games
            seeds.update(run["seed"] for run in batch["runs"])
    assert seeds == {f"P0-{i}" for i in range(30300, 30306)}
    duplicate = subprocess.run(command, check=False, capture_output=True, text=True)
    assert duplicate.returncode != 0 and "Output already exists" in duplicate.stderr
    assert json.loads(output.read_text()) == report


def test_native_supply_grid(tmp_path: Path) -> None:
    if not (ROOT / "vendor/spire-sim/target/campaign/release/libspire_native.rlib").exists() or not shutil.which("rustc"):
        pytest.skip("requires built Rust engine and rustc")
    output = tmp_path / "supply.json"
    subprocess.run([
        sys.executable, str(ROOT / "scripts/bench_native.py"),
        "--seed", "30700", "--threads", "1", "2", "--instances", "2", "4",
        "--games", "4", "--warmup", "0", "--modes", "raw", "encoded", "--output", str(output),
    ], check=True)
    report = json.loads(output.read_text())
    assert report["complete"] and report["vocabulary_id"]
    assert len(report["results"]) == 8
    seeds = set()
    for entry in report["results"]:
        batch = entry["measured"]
        assert batch["terminal"] == 4
        assert batch["substantive"] > 0 and batch["forced"] > 0
        assert batch["substantive"] + batch["forced"] == batch["native_steps"]
        assert batch["steady_substantive"] + batch["tail_substantive"] == batch["substantive"]
        assert (batch["steady_substantive_per_s"] is None) == (batch["instances"] == 4)
        assert batch["tail_substantive_per_s"] > 0
        if entry["mode"] == "encoded":
            assert batch["service_ns"]["encode"] > 0
        else:
            assert batch["service_ns"]["encode"] is None
        seeds.update(run["seed"] for run in batch["runs"])
    assert seeds == {f"P0-{i}" for i in range(30700, 30732)}

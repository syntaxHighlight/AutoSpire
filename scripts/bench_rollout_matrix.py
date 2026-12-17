"""Measure the synchronous credit schedules on an already provisioned L4. Never allocates a VM."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

type Trial = dict[str, Any]
type Schedule = tuple[str, int]
SEEDS = (76314831, 76314832, 76314833)
POINTS = (("rloo", 1), ("gae", 0), ("hybrid", 8))
CURVES = ("policy_loss", "critic_explained_variance", "critic_value_loss", "mean_progress")


def trial(output: Path, point: Schedule, groups: int, seed: int, rounds: int = 10) -> Trial:
    schedule, period = point
    path = output / f"{schedule}-{period}-{groups}-{seed}-{rounds}"
    print(path, flush=True)
    command = [
        sys.executable, str(Path(__file__).with_name("bench_gpu.py")), "online", str(path),
        "--bootstrap-rounds", "0", "--rloo-every-rounds", str(period),
        "--groups", str(groups), "--concurrency", str(4 * groups),
        "--batch", "32", "--seed", str(seed), "--rounds", str(rounds), "--warmup", "3", "--drain", "1", "--fixed-openings",
    ]
    log = path.with_suffix(".log")
    with log.open("x") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
    messages = log.read_text()
    data = json.loads((path / "benchmark.json").read_bytes())
    env = json.loads((path / "setup.json").read_bytes())["environment"]
    telemetry = json.loads((path / "gpu.json").read_bytes())
    gpu = json.loads((path / "gpu-summary.json").read_bytes())["window"]
    if ("L4" not in env["accelerator"] or data["configuration"]["precision"] != "bfloat16"
            or telemetry["keys"] or telemetry["updates"] or not gpu["samples"] or gpu["utilization.gpu"] is None
            or set(data["by_credit_mode"]) != ({"rloo", "gae"} if schedule == "hybrid" else {schedule})
            or "Traceback" in messages or "RecursionError" in messages):
        raise ValueError(f"Invalid run or missing telemetry in {path}")
    for row, memory in zip(data["rounds"], telemetry["memory"], strict=True):
        if not row["did_update"] or not all(math.isfinite(row[key]) for key in CURVES if row[key] is not None):
            raise ValueError(f"Skipped update or nonfinite metrics in {path} round {row['round']}")
        del row["slots"]
        row["rss_mib"] = memory["rss_mib"]
    data.update(environment=env, gpu=gpu)
    (path / "result.json").write_text(json.dumps(data, allow_nan=False))
    print(data["committed_policy_decisions_per_second"], flush=True)
    return data


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    # Credit schedules consume different games. Report throughput separately
    # without treating equal training seeds as paired openings.
    trials: dict[Schedule, list[Trial]] = {point: [] for point in POINTS}
    for index, seed in enumerate(SEEDS):
        for point in POINTS[index:] + POINTS[:index]:
            trials[point].append(trial(output, point, 16, seed))
    for point, rows in trials.items():
        rate = sum(t["committed_policy_decisions"] for t in rows) / sum(t["commit_interval_seconds"] for t in rows)
        print(f"{point[0]} {rate:.1f} dec/s", flush=True)
        trial(output, point, 16, 76314850, 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh directory for nine short and three 50-round runs")
    run(parser.parse_args().output)

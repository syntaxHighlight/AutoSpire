"""Measure the Actor batch widths on an already provisioned L4. Never allocates a VM."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

type Trial = dict[str, Any]
SEEDS = (76314831, 76314832, 76314833)
WIDTHS = (16, 32, 64)
CURVES = ("policy_loss", "critic_explained_variance", "critic_value_loss", "mean_progress")


def trial(output: Path, width: int, groups: int, seed: int, rounds: int = 10) -> Trial:
    path = output / f"batch-{width}-{groups}-{seed}-{rounds}"
    print(path, flush=True)
    command = [
        sys.executable, str(Path(__file__).with_name("bench_gpu.py")), "online", str(path),
        "--groups", str(groups), "--concurrency", str(4 * groups),
        "--batch", str(width), "--seed", str(seed), "--rounds", str(rounds), "--warmup", "3", "--drain", "1", "--fixed-openings",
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
            or data["verification"]["terminal_runs"] != rounds * groups * 4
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
    trials: dict[int, list[Trial]] = {width: [] for width in WIDTHS}
    for index, seed in enumerate(SEEDS):
        for width in WIDTHS[index:] + WIDTHS[:index]:
            trials[width].append(trial(output, width, 32, seed))
        if len({rows[-1]["opening_sha256"] for rows in trials.values()}) != 1:
            raise ValueError(f"Actor batch widths used different openings for seed {seed}")
    openings = set()
    for width, rows in trials.items():
        rate = sum(t["committed_policy_decisions"] for t in rows) / sum(t["commit_interval_seconds"] for t in rows)
        print(f"batch={width} {rate:.1f} dec/s", flush=True)
        openings.add(trial(output, width, 32, 76314850, 50)["opening_sha256"])
    if len(openings) != 1:
        raise ValueError("Actor batch widths used different openings for the 50-round trials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh directory for nine short and three 50-round runs")
    run(parser.parse_args().output)

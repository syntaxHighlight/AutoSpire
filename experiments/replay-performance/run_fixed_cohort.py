"""Frozen per-source requests, capped lanes, followed by fresh independent verification.

The output is new evidence, never a replacement for frozen packages. No package reuse.
"""

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

from replay.jobs.lane import WorkerLane
from replay.runtime import compile_identity, identities
from replay.snapshot import atomic_json

parser = argparse.ArgumentParser()
parser.add_argument("--cohort", choices=["40", "24"], required=True)
parser.add_argument("--mode", choices=["fresh", "optimized"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--python-source", type=Path)
args = parser.parse_args()
root = Path.cwd()
baseline = root / ".local/data/replay/process-reuse-baseline-2026-10-16"
engine = root / "vendor/sts2-cli"
versions = identities(engine)
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=False)
name = (
    "screening-treasure-regression40-2026-10-16"
    if args.cohort == "40"
    else "screening-treasure-2026-10-16"
)
reference = json.loads((baseline / "inputs" / name / "status.json").read_text())
requests = []
if args.cohort == "24":
    for path in sorted((baseline / "job-requests").glob("*/job.json")):
        requests.append(json.loads(path.read_text()))
else:
    options = json.loads((baseline / "inputs" / name / "run.json").read_text())["options"]
    for source in json.loads((root / "data/replay-regression-40.json").read_text())["runs"]:
        requests.append(dict(source=source, options=dict(options)))
assert len(requests) == int(args.cohort)
for job in requests:
    source = job["source"]
    source["path"] = str(baseline / "sources" / (source["run_hash"] + ".jsonl.gz"))
    if not Path(source["path"]).exists():
        raise ValueError(source["path"])
    job.update(engine=str(engine), identities=versions, job_id=uuid4().hex)
    job["options"]["verify"] = False
    if args.mode == "optimized":
        job["options"].update(
            cache_adjacent=True,
            replay_evidence_profile="core_v1",
            probe_cache=str(output / "probe-cache"),
        )
    job["compile_key"] = compile_identity(source, versions, job["options"])
atomic_json(output / "requests.json", requests)
atomic_json(output / "identity.json", versions)
local = threading.local()
lanes = []
lock = threading.Lock()
environment = dict(
    os.environ,
    PYTHONPATH=str(args.python_source.resolve() if args.python_source else root / "src"),
    DOTNET_PROCESSOR_COUNT="1",
)


def lane(verify=False):
    if not hasattr(local, "lane"):
        # Fresh mode uses a verification lane for verification only; build jobs
        # use a disposable worker so no replay host can retain state.
        flag = "--verification-lane" if verify else "--lane"
        local.lane = WorkerLane(
            [sys.executable, "-m", "replay.jobs.worker", flag],
            environment,
            output / "logs" / (uuid4().hex + ".log"),
        )
        with lock:
            lanes.append(local.lane)
    return local.lane


def run(job, verify=False):
    work = output / ("verify" if verify else "build") / job["source"]["run_hash"]
    work.mkdir(parents=True)
    atomic_json(work / "job.json", job)
    started = time.monotonic()
    try:
        if args.mode == "fresh" and not verify:
            with WorkerLane(
                [sys.executable, "-m", "replay.jobs.worker", str(work / "job.json")],
                environment,
                work / "stderr.log",
            ) as disposable:
                # Disposable entry point writes files and does not speak lane protocol.
                process = disposable._start()
                try:
                    process.wait(timeout=240)
                except BaseException:
                    disposable.close(abort=True)
                    raise
                if process.returncode:
                    raise RuntimeError("fresh worker failed")
        else:
            lane(verify).run(
                work / "job.json", job["job_id"], timeout=job.get("hard_remaining", 240)
            )
        row = json.loads((work / "result.json").read_text())
        row["wall_seconds"] = time.monotonic() - started
        return row
    except Exception as error:
        return dict(
            run_hash=job["source"]["run_hash"],
            error=str(error),
            failed=True,
            wall_seconds=time.monotonic() - started,
        )


def phase(jobs, verify=False):
    rows = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(run, job, verify) for job in jobs]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                rows.append(row)
                atomic_json(
                    output / ("verification-progress.json" if verify else "build-progress.json"),
                    rows,
                )
                print(json.dumps(row), flush=True)
    finally:
        for worker in lanes:
            worker.close()
        lanes.clear()
    return rows


started = time.monotonic()
rows = phase(requests)
build_seconds = time.monotonic() - started
checks = []
for job in requests:
    path = output / "build" / job["source"]["run_hash"] / "package.json"
    row = next(row for row in rows if row["run_hash"] == job["source"]["run_hash"])
    if path.exists() and not row.get("failed"):
        checks.append(
            dict(
                job,
                job_id=uuid4().hex,
                operation="verify",
                candidate=str(path),
                hard_remaining=max(0.001, 240 - row["wall_seconds"]),
            )
        )
verified = phase(checks, True)
atomic_json(
    output / "result.json",
    dict(
        mode=args.mode,
        cohort=args.cohort,
        rows=rows,
        verified=verified,
        build_wall_seconds=build_seconds,
        wall_seconds=time.monotonic() - started,
        worker_seconds=sum(row["wall_seconds"] for row in rows + verified),
        reference=reference,
    ),
)

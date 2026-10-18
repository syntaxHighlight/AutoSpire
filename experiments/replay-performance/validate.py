"""Prepare frozen old/new replay jobs; run only through an explicit execute command.

All native work is serial, CPU=1. A timed-out job is retained and never retried.
Each emitted package receives the existing fresh, source-denying isolated audit.
"""

import argparse
import ast
import gzip
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / ".local/data/replay/process-reuse-baseline-2026-10-16"
FREEZE = ROOT / ".scratch/replay-performance-next/evidence/baseline/freeze.json"
MEASURE = ROOT / "scripts/benchmarks/replay_build.py"


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen(path: Path) -> dict[str, Any]:
    value = read(path)
    snapshot = Path(value["snapshot"]).resolve()
    runtime = Path(value["runtime"]).resolve()
    if not runtime.is_file() or not (snapshot / "snapshot/src").is_dir():
        raise ValueError(f"missing frozen runtime/source: {path}")
    manifest = read(snapshot / "snapshot.json")
    for relative, expected in manifest.items():
        target = snapshot / relative
        if not target.resolve().is_relative_to(snapshot) or sha(target) != expected:
            raise ValueError(f"frozen snapshot mismatch: {target}")
    return dict(
        value,
        snapshot=str(snapshot),
        runtime=str(runtime),
        freeze_path=str(path.resolve()),
        freeze_sha256=sha(path),
        runtime_launcher_sha256=sha(runtime),
        snapshot_manifest_sha256=sha(snapshot / "snapshot.json"),
        runtime_files={
            str(p.relative_to(runtime.parent)): sha(p)
            for p in sorted(runtime.parent.rglob("*"))
            if p.is_file()
        },
    )


def inputs(cohort: str) -> list[dict[str, Any]]:
    if cohort == "small":
        path = ROOT / ".scratch/replay-performance-next/evidence/baseline/requests.json"
        return list(json.loads(path.read_text()))[:4]
    if cohort == "hard24":
        jobs = [read(p) for p in sorted((BASE / "job-requests").glob("*/job.json"))]
        if len(jobs) != 24:
            raise ValueError("hard24 requires all 24 frozen jobs")
        return jobs
    runs = read(ROOT / "data/replay-regression-40.json")["runs"]
    options = read(BASE / "inputs/screening-treasure-regression40-2026-10-16/run.json")["options"]
    if len(runs) != 40:
        raise ValueError("fixed40 requires all 40 sources")
    return [dict(source=source, options=dict(options)) for source in runs]


def prepare(args: argparse.Namespace) -> None:
    from replay.runtime import compile_identity

    if args.output.exists():
        raise ValueError("output already exists; never overwrite or resume a measured plan")
    if args.hard_timeout < 240:
        raise ValueError(
            "hard timeout must allow 180s logical budget plus publication margin (>=240s)"
        )
    old, new = frozen(FREEZE), frozen(args.candidate_freeze)
    overrides = read(args.candidate_options) if args.candidate_options else {}
    if set(overrides) - {"replay_wire_profile", "search_reuse"}:
        raise ValueError("candidate overrides may only select wire/search reuse capabilities")
    rounds = args.rounds or (3 if args.cohort == "small" else 1)
    if rounds < 1 or args.cohort == "small" and rounds < 3:
        raise ValueError("small cohort requires at least three interleaved rounds")
    rows: list[dict[str, Any]] = []
    for iteration in range(rounds):
        for source_job in inputs(args.cohort):
            source = dict(source_job["source"])
            source_path = BASE / "sources" / (source["run_hash"] + ".jsonl.gz")
            if not source_path.exists():
                source_path = Path(source["path"])
            with gzip.open(source_path, "rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != source["sha256"]:
                    raise ValueError("source hash mismatch: " + str(source_path))
            source["path"] = str(source_path.resolve())
            for side in ("old", "new") if iteration % 2 == 0 else ("new", "old"):
                version = old if side == "old" else new
                work = args.output.resolve() / f"round-{iteration + 1}" / source["run_hash"] / side
                options = dict(source_job["options"])
                options.update(
                    verify=False,
                    cache_adjacent=True,
                    replay_evidence_profile="core_v1",
                    probe_cache=str(work / "cold-probe-cache"),
                )
                options.pop("session_reuse", None)
                if options.get("time_budget") != 180 or options.get("timeout") != 30:
                    raise ValueError(
                        "source logical time_budget/timeout differs from fixed 180/30 conditions"
                    )
                if side == "new":
                    options.update(overrides)
                module = ast.parse(
                    (
                        Path(version["snapshot"]) / "snapshot/src/replay/compilation/compiler.py"
                    ).read_text()
                )
                signature = next(
                    node.args
                    for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "compile_replay"
                )
                supported = {arg.arg for arg in signature.kwonlyargs}
                if set(options) - supported:
                    raise ValueError(
                        f"frozen {side} does not support options: {set(options) - supported}"
                    )
                job = dict(
                    source=source,
                    options=options,
                    engine=str(Path(version["snapshot"]) / "engine"),
                    identities=version["identities"],
                    job_id=f"{iteration + 1}-{source['run_hash']}-{side}",
                )
                job["compile_key"] = compile_identity(source, job["identities"], options)
                write(work / "job.json", job)
                rows.append(
                    dict(
                        side=side,
                        round=iteration + 1,
                        run_hash=source["run_hash"],
                        job=str(work / "job.json"),
                        job_sha256=sha(work / "job.json"),
                    )
                )
    plan = dict(
        cohort=args.cohort,
        rounds=rounds,
        versions=dict(old=old, new=new),
        jobs=rows,
        native_concurrency=1,
        native_cpu=1,
        package_reuse=False,
        instrumentation_version=2,
        probe_condition="empty per-build cache; within-build warming only",
        hard_timeout=args.hard_timeout,
        candidate_overrides=overrides,
        measurement_script=str(MEASURE),
        measurement_sha256=sha(MEASURE),
        harness_sha256=sha(Path(__file__)),
        audit_sha256=sha(ROOT / "src/replay/playback/isolated.py"),
        normalizer_sha256=sha(ROOT / "src/replay/playback/verification.py"),
        validation_only=args.validation_only,
    )
    write(args.output / "plan.json", plan)
    print(
        json.dumps(
            dict(
                plan=str((args.output / "plan.json").resolve()),
                jobs=len(rows),
                validation_only=args.validation_only,
            )
        )
    )


def run_job(job: Path, version: dict[str, Any], timeout: float) -> dict[str, Any]:
    started = time.perf_counter()
    environment = dict(
        os.environ,
        PYTHONPATH=version["snapshot"] + "/snapshot/src",
        AUTOSPIRE_DOTNET=version["runtime"],
        DOTNET_PROCESSOR_COUNT="1",
    )
    with (job.parent / "measurement.log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, str(MEASURE), str(job)],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return dict(
                status="timeout",
                error="hard deadline; no restart",
                hard_timeout=timeout,
                elapsed_seconds=time.perf_counter() - started,
            )
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    return dict(
        status="finished" if code == 0 else "failed",
        returncode=code,
        elapsed_seconds=time.perf_counter() - started,
    )


def compare(plan: dict[str, Any]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str], dict[str, Path]] = {}
    for row in plan["jobs"]:
        groups.setdefault((row["round"], row["run_hash"]), {})[row["side"]] = Path(
            row["job"]
        ).parent
    comparisons = []
    for (iteration, key), sides in groups.items():
        paths = {side: work / "package.json" for side, work in sides.items()}
        if not all(path.is_file() for path in paths.values()):
            comparisons.append(
                dict(round=iteration, run_hash=key, comparable=False, reason="missing package")
            )
            continue
        old, new = read(paths["old"]), read(paths["new"])
        same_work = all(
            old["program"][field] == new["program"][field] for field in ("start", "instructions")
        )
        same_digest = old["verification"]["digest"] == new["verification"]["digest"]
        record_paths = [sides[side] / "record-digests.json" for side in ("old", "new")]
        same_records = (
            json.loads(record_paths[0].read_text()) == json.loads(record_paths[1].read_text())
            if all(path.is_file() for path in record_paths)
            else None
        )
        fields = (
            "status",
            "failure_at",
            "failure_kind",
            "error",
            "search_attempts",
            "reload_attempts",
            "search_backtracks",
        )
        comparisons.append(
            dict(
                round=iteration,
                run_hash=key,
                same_work=same_work,
                same_digest=same_digest,
                same_record_digests=same_records,
                fixed_work_timing_eligible=same_work and same_digest and same_records is True,
                semantic_fault=same_work and (not same_digest or same_records is False),
                workload={
                    side: {
                        field: package["verification"].get(field)
                        for field in (
                            "actions",
                            "completed_combats",
                            "native_result",
                            "external_actions",
                            "automatic_actions",
                        )
                    }
                    for side, package in [("old", old), ("new", new)]
                },
                compilation={
                    side: {field: package["compilation"].get(field) for field in fields}
                    for side, package in [("old", old), ("new", new)]
                },
            )
        )
    return comparisons


def execute(args: argparse.Namespace) -> None:
    from replay.playback.isolated import run_isolated_replay
    from replay.playback.verification import canonical_state

    batch_started = time.perf_counter()
    batch_started_at = datetime.now(UTC).isoformat()
    worker_seconds = 0.0
    plan = read(args.plan)
    if plan["validation_only"]:
        raise ValueError("validation-only plan cannot execute")
    expected_files = {
        MEASURE: plan["measurement_sha256"],
        Path(__file__): plan["harness_sha256"],
        ROOT / "src/replay/playback/isolated.py": plan["audit_sha256"],
        ROOT / "src/replay/playback/verification.py": plan["normalizer_sha256"],
    }
    if any(sha(path) != expected for path, expected in expected_files.items()):
        raise ValueError("measurement implementation changed; prepare a new plan")
    for version in plan["versions"].values():
        if frozen(Path(version["freeze_path"])) != version:
            raise ValueError("frozen input metadata changed")
    marker = args.plan.parent / "execution-started.json"
    if marker.exists():
        raise ValueError("plan already started; failed or timed-out jobs must not silently restart")
    for row in plan["jobs"]:
        if sha(Path(row["job"])) != row["job_sha256"]:
            raise ValueError("job changed after preparation")
    write(marker, dict(pid=os.getpid(), started_at=batch_started_at))
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"
    for row in plan["jobs"]:
        job = Path(row["job"])
        version = plan["versions"][row["side"]]
        result = run_job(job, version, plan["hard_timeout"])
        worker_seconds += result["elapsed_seconds"]
        write(job.parent / "execution.json", result)
        package = job.parent / "package.json"
        if result["status"] == "finished" and package.is_file():
            audit = run_isolated_replay(
                package,
                Path(version["snapshot"]),
                dotnet=version["runtime"],
                timeout=plan["hard_timeout"],
            )
            records = audit.pop("records", [])
            for record in records:
                for field in ("observation", "after"):
                    if field in record:
                        record[field] = canonical_state(record[field])
            write(
                job.parent / "record-digests.json",
                [
                    hashlib.sha256(
                        json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
                    for record in records
                ],
            )
            audit.pop("actions", None)
            audit.pop("boundaries", None)
            write(job.parent / "isolated-audit.json", audit)
        print(
            json.dumps(
                dict(run_hash=row["run_hash"], side=row["side"], round=row["round"], **result)
            ),
            flush=True,
        )
    comparison = compare(plan)
    write(args.plan.parent / "comparison.json", comparison)
    failures = []
    for row in plan["jobs"]:
        work = Path(row["job"]).parent
        audit_path = work / "isolated-audit.json"
        if not audit_path.is_file() or read(audit_path).get("status") != "passed":
            failures.append(row["job"])
    semantic_faults = [row for row in comparison if row.get("semantic_fault")]
    write(
        args.plan.parent / "summary.json",
        dict(
            status="failed" if failures or semantic_faults else "passed",
            started_at=batch_started_at,
            finished_at=datetime.now(UTC).isoformat(),
            batch_elapsed_seconds=time.perf_counter() - batch_started,
            cumulative_worker_seconds=worker_seconds,
            timing_scope="execute including validation/build/audit/comparison; worker includes build subprocess only (excludes audit); never add nested timings",
            isolated_failures=failures,
            semantic_faults=semantic_faults,
            fixed_work_timing_pairs=sum(
                row.get("fixed_work_timing_eligible", False) for row in comparison
            ),
            workload_changed_pairs=sum(row.get("same_work") is False for row in comparison),
        ),
    )
    if failures or semantic_faults:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--cohort", choices=("small", "fixed40", "hard24"), required=True)
    prep.add_argument("--candidate-freeze", type=Path, required=True)
    prep.add_argument("--candidate-options", type=Path)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--rounds", type=int)
    prep.add_argument("--hard-timeout", type=float, default=240)
    prep.add_argument("--validation-only", action="store_true")
    run = commands.add_parser("execute")
    run.add_argument("plan", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        execute(args)


if __name__ == "__main__":
    main()

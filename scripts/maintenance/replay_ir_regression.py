"""Audit a completed IR cohort against its pinned legacy baseline (ticket 05)."""

import argparse
import concurrent.futures
import gzip
import hashlib
import importlib.abc
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


def isolated_replay(package_path, engine):
    # Install guards before importing playback. The subprocess receives only IR,
    # engine and frozen Python code; source logs and search are forbidden.
    class NoCompiler(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.startswith(("autospire.replay.execution", "autospire.replay_next.compiler",
                                    "autospire.replay_next.budget")):
                raise RuntimeError("forbidden playback import: " + fullname)

    def deny_sources(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if os.fsdecode(args[0]).endswith((".jsonl", ".jsonl.gz")):
                raise RuntimeError("source log access during isolated playback")

    sys.meta_path.insert(0, NoCompiler())
    sys.addaudithook(deny_sources)
    from autospire.replay_next.artifacts import read_package, replay_package

    package = read_package(package_path)
    result = replay_package(package_path, engine)
    instructions = package["program"]["instructions"]
    return dict(status=result["replay_status"], seconds=result["replay_seconds"],
                digest=result["digest"], completed_combats=result["completed_combats"],
                actions=[dict(at=r["at"], command=r["command"],
                              guard=instructions[r["order"]]["guard"])
                         for r in result["records"] if r.get("supervised")],
                boundaries=[dict(at=r["at"], facts={k: r["facts"][k] for k in (
                    "act", "floor", "hp", "max_hp", "gold", "decision", "combat_result", "victory")},
                    compared=list(instructions[r["order"]]["expected"]),
                    uncompared=instructions[r["order"]]["uncompared"])
                            for r in result["records"]
                            if r["kind"] == "checkpoint" and not r.get("abandoned")])


def failure_category(error):
    if "budget_exhausted" in error or "worker_timeout" in error:
        return "budget"
    if error in {"source_insufficient: final snapshot", "source_insufficient: outcome decision type"}:
        return "source_evidence_missing"
    if error.startswith(("source checkpoint mismatch", "source terminal result mismatch")):
        return "checkpoint_mismatch"
    if "Exception" in error or error.startswith(("worker_error", "independent verification failed")):
        return "execution_error"
    # Binding failures do not establish that the source itself is invalid.
    return "unsupported_or_unresolved_binding"


def compare_legacy(path, baseline, actions):
    from autospire.game.actions import ActionSpace
    from autospire.replay.snapshot import file_hash
    from autospire.replay_next.runtime import action_guard

    if file_hash(path) != baseline["samples_sha256"]:
        raise ValueError("legacy samples changed: " + str(path))
    pending = defaultdict(list)
    for action in actions:
        pending[(action["at"]["sequence"], action["command"]["action"])].append(action)
    counts = Counter()
    first_difference = None
    with gzip.open(path, "rt") as stream:
        for line in stream:
            sample = json.loads(line)
            counts["legacy_actions"] += 1
            frame = sample["observation"]
            space = ActionSpace.from_response(frame)
            command = space.command(tuple(sample["action"]), revision=space.revision)
            # Legacy recovery compacts its event list; source_index is local to
            # that list. Only the recorded sequence identifies the same event.
            candidates = pending.get((sample["sequence"], command["action"]), [])
            if not candidates:
                counts["legacy_unaligned"] += 1
                continue
            guard = action_guard(frame, command, baseline["ascension"])
            match = next((c for c in candidates if c["guard"] == guard), candidates[0])
            candidates.remove(match)
            same = match["guard"] == guard
            counts["same_action_and_observation" if same else "different_action_or_observation"] += 1
            if not same and first_difference is None:
                first_difference = dict(at=match["at"], legacy_command=command,
                                        ir_command=match["command"], legacy_guard=guard,
                                        ir_guard=match["guard"])
    counts["ir_unaligned"] = sum(map(len, pending.values()))
    if counts["legacy_actions"] != baseline["samples"]:
        raise ValueError("legacy action count differs from baseline")
    return dict(counts, ir_supervised_actions=len(actions), first_difference=first_difference)


def audit(args):
    from autospire.replay.snapshot import file_hash
    from autospire.replay_next.artifacts import atomic_json, read_package

    run = json.loads((args.run / "run.json").read_text())
    status = json.loads((args.run / "status.json").read_text())
    baseline = json.loads(args.baseline.read_text())
    manifest = json.loads(args.manifest.read_text())
    old = {r["run_hash"]: r for r in baseline["runs"]}
    sources = {r["run_hash"]: r for r in manifest["runs"]}
    ids = [r["run_hash"] for r in status["rows"]]
    if (len(ids) != 135 or len(ids) != len(set(ids))
            or set(ids) != old.keys() or set(ids) != sources.keys()):
        raise ValueError("run, manifest and baseline cohorts differ")
    if sum(r["success"] for r in old.values()) != 13:
        raise ValueError("legacy full-victory baseline changed")
    snapshot = Path(run["snapshot"])
    environment = dict(os.environ, PYTHONPATH=str(snapshot / "snapshot/src"),
                       AUTOSPIRE_DOTNET=run["config"]["dotnet"])
    legacy = Path(baseline["origin"]) / "datasets/v7/converted"
    started = time.monotonic()

    def one(row):
        run_hash = row["run_hash"]
        source, previous = sources[run_hash], old[run_hash]
        raw = gzip.decompress(Path(source["path"]).read_bytes())
        sha = hashlib.sha256(raw).hexdigest()
        if sha != source["sha256"] or sha != previous["source_sha256"]:
            raise ValueError("source changed: " + run_hash)
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        replay = dict(status="not_published", seconds=0, process_seconds=0, actions=[], boundaries=[])
        package = None
        if row.get("package"):
            package_path = Path(row["package"])
            package = read_package(package_path)
            if (package["program"]["source"]["sha256"] != sha
                    or package["program"]["source"]["id"] != run_hash):
                raise ValueError("foreign package source")
            process_started = time.monotonic()
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--play", str(package_path),
                 "--engine", str(snapshot / "engine")],
                env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True)
            try:
                stdout, stderr = process.communicate(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                raise RuntimeError("isolated replay timeout: " + run_hash) from None
            if process.returncode:
                raise RuntimeError("isolated replay failed: " + run_hash + ": " + stderr[-1000:])
            replay = json.loads(stdout)
            replay["process_seconds"] = time.monotonic() - process_started
            if replay["completed_combats"] != row["completed_combats"]:
                raise ValueError("isolated replay coverage differs from reported coverage")
        comparison = compare_legacy(legacy / (run_hash + ".samples.jsonl.gz"), previous,
                                    replay.pop("actions"))
        at = row.get("failure_at")
        # The first (pre-fix) run did not yet expose failed compilation locations.
        if at is None and package:
            at = package["compilation"]["failure_at"]
        if row["compile_status"] == "complete":
            at = None
        excerpt = []
        if at:
            for i in range(max(0, at["index"] - 1), min(len(events), at["index"] + 2)):
                event = events[i]
                excerpt.append(dict(index=i, **{k: event[k] for k in (
                    "t", "s", "act", "floor", "id", "c", "decision_type", "option_id", "kind",
                    "combat_id", "attempt_id", "reward_kind", "selector", "n_picked", "target_cid",
                    "encounter", "event_id", "option_index", "coord", "result")
                    if k in event}))
                if event["t"] == "pick":
                    excerpt[-1]["cards"] = event["cards"][:4]
        return dict(run_hash=run_hash, source_sha256=sha, source_events=len(events),
            ir_sha256=package["ir_sha256"] if package else None,
            legacy={k: previous.get(k) for k in (
            "success", "samples", "completed_combats", "last_sequence", "error", "samples_sha256")},
            current={k: row.get(k) for k in (
                "compile_status", "verification_status", "native_result", "end", "coverage",
                "completed_combats", "actions", "error", "search_attempts", "compile_seconds",
                "verification_seconds", "elapsed_seconds")},
            failure_at=at, failure_category=(None if row["compile_status"] == "complete" else
                                            failure_category(row.get("error", ""))),
            source_excerpt=excerpt, comparison=comparison, isolated_replay=replay)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one, status["rows"]))
    initial = json.loads((args.initial / "status.json").read_text()) if args.initial else None
    if initial:
        before = {r["run_hash"]: r for r in initial["rows"]}
        for row in rows:
            row["initial_combats"] = before[row["run_hash"]]["completed_combats"]
    report = dict(
        format="autospire-ir-regression-05-v1", conditions=dict(
            run=str(args.run), baseline=str(args.baseline), manifest=str(args.manifest),
            baseline_sha256=file_hash(args.baseline), manifest_sha256=file_hash(args.manifest),
            status_sha256=file_hash(args.run / "status.json"), run_sha256=file_hash(args.run / "run.json"),
            config=run["config"], identities=run["identities"], snapshot=str(snapshot),
            audit_sha256=file_hash(Path(__file__)), audit_workers=args.workers,
            audit_timeout=args.timeout),
        summary=status["summary"], initial_summary=initial["summary"] if initial else None,
        isolated_replay_statuses=dict(Counter(r["isolated_replay"]["status"] for r in rows)),
        costs=dict(first_batch_wall_seconds=status["elapsed_seconds"],
                   first_worker_seconds=sum(r["elapsed_seconds"] for r in status["rows"]),
                   compile_seconds=sum(r["compile_seconds"] for r in status["rows"]),
                   first_verification_seconds=sum(r["verification_seconds"] for r in status["rows"]),
                   isolated_replay_seconds=sum(r["isolated_replay"]["seconds"] for r in rows),
                   isolated_process_seconds=sum(r["isolated_replay"]["process_seconds"] for r in rows),
                   audit_wall_seconds=time.monotonic() - started),
        failure_categories=dict(Counter(r["failure_category"] for r in rows
                                        if r["failure_category"] is not None)), rows=rows)
    atomic_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"rows", "conditions"}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--engine", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=Path(".local/data/replay-regression-victories-v1/manifest.json"))
    parser.add_argument("--baseline", type=Path,
                        default=Path(".local/data/replay-regression-victories-v1/baseline.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=240)
    args = parser.parse_args()
    if args.play:
        if not args.engine:
            parser.error("--play requires --engine")
        print(json.dumps(isolated_replay(args.play, args.engine)))
    else:
        if not args.run or not args.output or args.workers < 1 or args.timeout <= 0:
            parser.error("--run, --output and positive workers/timeout are required")
        audit(args)


if __name__ == "__main__":
    main()

"""Independently replay any pinned IR batch, with optional historical comparison."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from autospire.replay_next.audit_playback import run_isolated_replay


def failure_category(error: str) -> str:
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


def compare_legacy(path: Path, baseline: dict[str, Any],
                   actions: list[dict[str, Any]]) -> dict[str, Any]:
    from autospire.game.actions import ActionSpace
    from autospire.replay.snapshot import file_hash
    from autospire.replay_next.projection import sample_projection

    def action_guard(frame: dict[str, Any], command: dict[str, Any], ascension: int) -> str:
        space = ActionSpace.from_response(frame)
        return sample_projection([dict(sequence=0, observation=frame,
            action=list(space.tokens(command, revision=space.revision)))], ascension=ascension)

    if file_hash(path) != baseline["samples_sha256"]:
        raise ValueError("legacy samples changed: " + str(path))
    pending: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for action in actions:
        pending[(action["at"]["sequence"], action["command"]["action"])].append(action)
    counts: Counter[str] = Counter()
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


def audit(args: argparse.Namespace, *,
          on_progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    from autospire.replay.snapshot import file_hash
    from autospire.replay_next.artifacts import atomic_json

    run = json.loads((args.run / "run.json").read_text())
    status = json.loads((args.run / "status.json").read_text())
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    manifest = (json.loads(args.manifest.read_text()) if args.manifest else
                dict(runs=[row for source in run['inputs']['manifests'].values()
                           for row in source['runs']]))
    old = {r["run_hash"]: r for r in baseline["runs"]} if baseline else {}
    sources = {r["run_hash"]: r for r in manifest["runs"]}
    ids = [r["run_hash"] for r in status["rows"]]
    if (len(ids) != len(set(ids)) or len(sources) != len(manifest['runs'])
            or set(ids) != sources.keys() or baseline and set(ids) != old.keys()):
        raise ValueError("run, manifest and baseline cohorts differ")
    snapshot = Path(run["snapshot"])
    legacy = Path(baseline["origin"]) / "datasets/v7/converted" if baseline else None
    started = time.monotonic()

    def one(row: dict[str, Any]) -> dict[str, Any]:
        run_hash = row["run_hash"]
        source, previous = sources[run_hash], old.get(run_hash, {})
        sha = source['sha256']
        events = []
        if baseline:
            source_path = Path(source['path'])
            if not source_path.is_absolute():
                source_path = Path(__file__).resolve().parents[3] / source_path
            raw = gzip.decompress(source_path.read_bytes())
            if hashlib.sha256(raw).hexdigest() != sha or sha != previous['source_sha256']:
                raise ValueError('source changed: ' + run_hash)
            events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        replay: dict[str, Any] = dict(status="not_published", seconds=0, process_seconds=0,
                                     actions=[], boundaries=[])
        package = None
        if row.get("package"):
            package_path = Path(row["package"])
            package = json.loads(package_path.read_text())
            metadata = package["program"].get("metadata", package["program"])
            if (metadata["source"]["sha256"] != sha
                    or metadata["source"]["id"] != run_hash):
                raise ValueError("foreign package source")
            replay = run_isolated_replay(package_path, snapshot,
                                         dotnet=run['config']['dotnet'], timeout=args.timeout)
            if (replay['status'] == 'passed'
                    and replay['completed_combats'] != row['completed_combats']):
                replay.update(status='failed', error='isolated replay coverage differs from reported coverage')
        supervised_actions = replay.pop('actions', [])
        portable = package is not None and package.get('format') in {'autospire-verified-ir-v2', 'autospire-executed-ir-v3'}
        replay.pop('records', None)
        comparison = (dict(status='not_applicable', reason='v5 accepts executable paths, not historical state equality')
                      if portable and legacy is not None else
                      dict(status='not_requested', ir_supervised_actions=len(supervised_actions))
                      if legacy is None else
                      dict(status='not_run', reason='isolated replay failed')
                      if replay['status'] == 'failed' else
                      compare_legacy(legacy / (run_hash + '.samples.jsonl.gz'), previous,
                                     supervised_actions))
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
        return dict(run_hash=run_hash, source_sha256=sha, source_events=len(events) if baseline else None,
            ir_sha256=package["ir_sha256"] if package else None,
            legacy={k: previous.get(k) for k in (
            "success", "samples", "completed_combats", "last_sequence", "error", "samples_sha256")},
            current={k: row.get(k) for k in (
                "compile_status", "verification_status", "native_result", "end", "coverage",
                "completed_combats", "actions", "error", "search_attempts", "compile_seconds",
                "verification_seconds", "elapsed_seconds")},
            failure_at=at, failure_category=(None if row["compile_status"] == "complete" else
                                            row.get("failure_kind") or failure_category(row.get("error", ""))),
            source_excerpt=excerpt, comparison=comparison, isolated_replay=replay)

    rows: list[dict[str, Any]] = []

    def publish_progress(phase: str) -> None:
        if on_progress:
            on_progress(dict(phase=phase, total=len(ids), completed=len(rows),
                verified=sum(r["isolated_replay"]["status"] == "passed" for r in rows),
                victories=sum(r["current"].get("native_result") == "victory" for r in rows
                              if r["isolated_replay"]["status"] == "passed"),
                prefixes=sum(r["current"].get("end") == "prefix" for r in rows
                             if r["isolated_replay"]["status"] == "passed"),
                unpublished=sum(r["isolated_replay"]["status"] == "not_published" for r in rows),
                failed=sum(r["isolated_replay"]["status"] == "failed" for r in rows),
                combats=sum(r["current"]["completed_combats"] for r in rows
                            if r["isolated_replay"]["status"] == "passed")))

    initial = json.loads((args.initial / 'status.json').read_text()) if args.initial else None
    before = {r['run_hash']: r for r in initial['rows']} if initial else {}
    order = {run_hash: index for index, run_hash in enumerate(ids)}

    report: dict[str, Any] = dict(
        format="autospire-ir-audit-v1", conditions=dict(
            run=str(args.run), baseline=str(args.baseline) if args.baseline else None,
            manifest=str(args.manifest) if args.manifest else None,
            baseline_sha256=file_hash(args.baseline) if args.baseline else None,
            manifest_sha256=file_hash(args.manifest) if args.manifest else None,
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

    def save(complete: bool = False) -> None:
        rows.sort(key=lambda row: order[row['run_hash']])
        report.update(audit_complete=complete,
                      audit_errors=sum(r['isolated_replay']['status'] == 'failed' for r in rows),
                      isolated_replay_statuses=dict(Counter(r['isolated_replay']['status'] for r in rows)),
                      failure_categories=dict(Counter(r['failure_category'] for r in rows
                                                      if r['failure_category'] is not None)))
        report['costs'].update(
            isolated_replay_seconds=sum(r['isolated_replay']['seconds'] for r in rows),
            isolated_process_seconds=sum(r['isolated_replay']['process_seconds'] for r in rows),
            audit_wall_seconds=time.monotonic() - started)
        atomic_json(args.output, report)

    save()
    publish_progress('auditing')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, row): row for row in status['rows']}
        for future in concurrent.futures.as_completed(futures):
            source_row = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                # Input/package/legacy comparison errors are explicit failed
                # rows too; retain the rest of the cohort's diagnostic evidence.
                result = dict(run_hash=source_row['run_hash'], current=source_row,
                              ir_sha256=None, failure_category='audit_error',
                              comparison=dict(status='not_run', reason='audit error'),
                              isolated_replay=dict(status='failed', seconds=0, process_seconds=0,
                                                   error=f'{type(exc).__name__}: {exc}'))
            if before:
                result['initial_combats'] = before.get(result['run_hash'], {}).get('completed_combats')
            rows.append(result)
            save()
            publish_progress('auditing')
    save(complete=True)
    publish_progress('complete')
    return report

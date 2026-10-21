"""Independently replay any pinned IR batch, with optional historical comparison."""

import argparse
import concurrent.futures
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from replay.artifacts import content_hash, read_json, write_json
from replay.playback.isolated import run_isolated_replay
from replay.source.storage import is_database, manifest_fingerprint, read_manifest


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


def audit(args: argparse.Namespace, *,
          on_progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    from replay.snapshot import file_hash

    run = read_json(args.run / "run.json")
    status = read_json(args.run / "status.json")
    manifest = (read_manifest(args.manifest) if args.manifest else
                dict(runs=[row for source in run['inputs']['manifests'].values()
                           for row in source['runs']]))
    sources = {r["run_hash"]: r for r in manifest["runs"]}
    ids = [r["run_hash"] for r in status["rows"]]
    if (len(ids) != len(set(ids)) or len(sources) != len(manifest['runs'])
            or set(ids) != sources.keys()):
        raise ValueError("run and manifest cohorts differ")
    snapshot = Path(run["snapshot"])
    started = time.monotonic()

    def one(row: dict[str, Any]) -> dict[str, Any]:
        run_hash = row["run_hash"]
        source = sources[run_hash]
        sha = source['sha256']
        replay: dict[str, Any] = dict(status="not_published", seconds=0, process_seconds=0,
                                     actions=[], boundaries=[])
        package = None
        if row.get("package"):
            package_path = Path(row["package"])
            package = read_json(package_path)
            metadata = package["program"]["metadata"]
            if (metadata["source"]["sha256"] != sha
                    or metadata["source"]["id"] != run_hash):
                raise ValueError("foreign package source")
            replay = run_isolated_replay(package_path, snapshot,
                                         dotnet=run['config']['dotnet'], timeout=args.timeout)
            if (replay['status'] == 'passed'
                    and replay['completed_combats'] != row['completed_combats']):
                replay.update(status='failed', error='isolated replay coverage differs from reported coverage')
        replay.pop('actions', None)
        replay.pop('records', None)
        at = row.get("failure_at")
        if row["compile_status"] == "complete":
            at = None
        return dict(run_hash=run_hash, source_sha256=sha,
            ir_sha256=package["ir_sha256"] if package else None,
            current={k: row.get(k) for k in (
                "compile_status", "verification_status", "native_result", "end", "coverage",
                "completed_combats", "actions", "error", "search_attempts", "compile_seconds",
                "verification_seconds", "elapsed_seconds")},
            failure_at=at, failure_category=(None if row["compile_status"] == "complete" else
                                            row.get("failure_kind") or failure_category(row.get("error", ""))),
            isolated_replay=replay)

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

    initial = read_json(args.initial / 'status.json') if args.initial else None
    before = {r['run_hash']: r for r in initial['rows']} if initial else {}
    order = {run_hash: index for index, run_hash in enumerate(ids)}

    report: dict[str, Any] = dict(
        format="autospire-ir-audit-v1", conditions=dict(
            run=str(args.run),
            manifest=str(args.manifest) if args.manifest else None,
            manifest_sha256=(manifest_fingerprint(manifest) if is_database(args.manifest)
                             else file_hash(args.manifest)) if args.manifest else None,
            status_sha256=content_hash(args.run / "status.json"), run_sha256=content_hash(args.run / "run.json"),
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
        write_json(args.output, report)

    save()
    publish_progress('auditing')
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, row): row for row in status['rows']}
        for future in concurrent.futures.as_completed(futures):
            source_row = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                # Input/package errors are explicit failed
                # rows too; retain the rest of the cohort's diagnostic evidence.
                result = dict(run_hash=source_row['run_hash'], current=source_row,
                              ir_sha256=None, failure_category='audit_error',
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

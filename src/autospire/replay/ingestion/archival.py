"""Resumable raw archival; archive evidence never grants training admission."""

import fcntl
import gzip
import json
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from autospire.replay.ingestion import acquisition, journal


def source_metadata(checker):
    return {
        "header": checker.header,
        "events": checker.events,
        "console_events": checker.console_events,
        "has_end": bool(checker.last and checker.last["t"] == "end"),
        "capture_status": checker.last.get("capture_status") if checker.last else None,
        "training_eligible": False,
        "eligibility_assessed": False,
    }


def verify_archived(state, game_version):
    for value in state.values():
        if value.get("status") != "archived":
            continue
        try:
            checker = journal.cached_journal(
                Path(value["path"]),
                value["sha256"],
                game_version,
                journal_factory=journal.ArchiveJournal,
            )
            if checker.reason:
                raise ValueError(checker.reason)
        except (KeyError, ValueError, OSError, zlib.error, EOFError) as error:
            value.update(status="pending", reason=f"archive_integrity: {error}")


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def apply_time_window(index, state, since):
    cutoff = timestamp(since) if since else None
    for key, row in index["runs"].items():
        previous = state.get(key, {})
        if previous.get("status") in {"archived", "out_of_scope", "unavailable"}:
            continue
        submitted = row.get("submitted_at")
        # Missing dates must still be inspected, never inferred from list position.
        if cutoff and submitted and timestamp(submitted) < cutoff:
            state[key] = {
                "status": "outside_time_window",
                "reason": "before_submitted_since",
                "submitted_at": submitted,
                "submitted_since": since,
                "body_bytes": previous.get("body_bytes", 0),
            }
        elif previous.get("status") == "outside_time_window":
            state[key] = {
                "status": "pending",
                "reason": "time_window_expanded",
                "body_bytes": previous.get("body_bytes", 0),
            }


def collect_archive(args):
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "archive.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (args.output / "raw").mkdir(exist_ok=True)
    index_path = args.output / "index.json"
    state_path = args.output / "archive-state.json"
    if not index_path.exists() and args.source_index:
        acquisition.save(index_path, json.loads(args.source_index.read_text()))
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {
            "filters": {"build_id": args.game_version, "players": 1},
            "runs": {},
            "pass": 0,
            "page": 1,
            "complete": False,
            "started_at": datetime.now(UTC).isoformat(),
        }
    )
    if index["filters"] != {"build_id": args.game_version, "players": 1}:
        raise ValueError("archive_index_scope_mismatch")
    if len(index["runs"]) > args.max_candidates:
        raise ValueError("candidate_budget_exceeded")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    cache = {}
    for path in args.cache_manifest:
        for row in json.loads(path.read_text())["runs"]:
            if row.get("path") and row.get("sha256"):
                cache[row["run_hash"]] = row
    client = acquisition.Client(
        args.output,
        requests_per_minute=args.requests_per_minute,
        journal_factory=journal.ArchiveJournal,
    )

    def checkpoint(phase):
        acquisition.save(index_path, index)
        acquisition.save(state_path, state)
        acquisition.save(
            args.output / "archive-manifest.json",
            {
                "purpose": "raw_archive_only",
                "game_version": args.game_version,
                "recorder_versions": [6, 7],
                "submitted_since": args.submitted_since,
                "training_eligible": False,
                "runs": [
                    dict(index["runs"][key], **value)
                    for key, value in state.items()
                    if value["status"] == "archived"
                ],
            },
        )
        acquisition.save(
            args.output / "progress.json",
            {
                "updated_at": datetime.now(UTC).isoformat(),
                "phase": phase,
                "indexed": len(index["runs"]),
                "processed": sum(v["status"] != "outside_time_window" for v in state.values()),
                "resolved": len(state),
                "index_complete": index["complete"],
                "submitted_since": args.submitted_since,
                "requests_per_minute": client.rate,
                "counts": dict(Counter(v["status"] for v in state.values())),
                "reasons": dict(Counter(v.get("reason", "archived") for v in state.values())),
                "response_body_bytes_read": sum(v.get("body_bytes", 0) for v in state.values()),
            },
        )

    acquisition.enumerate_index(client, index, args.max_candidates, lambda: checkpoint("indexing"))
    verify_archived(state, args.game_version)
    apply_time_window(index, state, args.submitted_since)
    checkpoint("downloading")

    def archive(item):
        key, row = item
        previous = state.get(key, {})
        value = {"status": "pending", "body_bytes": previous.get("body_bytes", 0)}
        try:
            cached = cache.get(key)
            checker = None
            if cached and Path(cached["path"]).is_file():
                try:
                    checker = journal.cached_journal(
                        Path(cached["path"]),
                        cached["sha256"],
                        row["build_id"],
                        journal_factory=journal.ArchiveJournal,
                    )
                    path = Path(cached["path"])
                    value["cache_hit"] = True
                except (ValueError, OSError, zlib.error, EOFError) as error:
                    value["cache_error"] = str(error)
            if checker is None:
                body, checker, _, early = client.request(
                    f"/api/runs/{key}/replay",
                    journal=True,
                    listed_build=row["build_id"],
                )
                value["body_bytes"] += len(body)
                value["early_stop"] = early
                path = args.output / "raw" / f"{key}.jsonl.gz"
                if not checker.reason:
                    temp = path.with_suffix(".part")
                    temp.write_bytes(
                        body if body.startswith(b"\x1f\x8b") else gzip.compress(body, mtime=0)
                    )
                    temp.replace(path)
            value.update(source_metadata(checker))
            if checker.reason:
                value.update(status="out_of_scope", reason=checker.reason)
            else:
                value.update(
                    status="archived",
                    path=str(path.resolve()),
                    sha256=checker.digest.hexdigest(),
                    bytes=checker.size,
                )
        except (ValueError, OSError, zlib.error, EOFError) as error:
            value["reason"] = str(error)
            if str(error) in {"http_404_curl_0", "http_410_curl_0"}:
                value["status"] = "unavailable"
        return key, value

    work = [
        (k, v)
        for k, v in index["runs"].items()
        if state.get(k, {}).get("status")
        not in {"archived", "out_of_scope", "unavailable", "outside_time_window"}
    ]
    errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(work), args.workers):
            if sum(v.get("body_bytes", 0) for v in state.values()) >= args.max_body_bytes:
                checkpoint("transfer_budget_reached")
                return
            for key, value in pool.map(archive, work[offset : offset + args.workers]):
                state[key] = value
                errors = errors + 1 if value["status"] == "pending" else 0
                if len(state) % 100 == 0 or value["status"] == "pending":
                    print(
                        f"Processed {len(state)}/{len(index['runs'])}: "
                        f"{dict(Counter(v['status'] for v in state.values()))}",
                        flush=True,
                    )
                if errors >= 5:
                    checkpoint("paused_after_errors")
                    raise RuntimeError("Five consecutive archive errors; inspect before resuming")
            checkpoint("downloading")
    checkpoint(
        "finished_with_pending"
        if any(v["status"] == "pending" for v in state.values())
        else "finished"
    )
    print((args.output / "progress.json").read_text(), flush=True)

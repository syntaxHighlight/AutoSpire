"""Resumable conservative screening into a conversion candidate manifest."""

import fcntl
import gzip
import json
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from autospire.replay.ingestion import acquisition, journal


def collect_candidates(args):
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "download.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (args.output / "raw").mkdir(exist_ok=True)
    index_path = args.output / "index.json"
    state_path = args.output / "screening.json"
    index = (
        json.loads(index_path.read_text())
        if index_path.exists()
        else {
            "filters": {"build_id": "v0.111.0", "players": 1},
            "runs": {},
            "pass": 0,
            "page": 1,
            "complete": False,
            "started_at": datetime.now(UTC).isoformat(),
        }
    )
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if args.refresh_index:
        index.update(
            {"pass": 0, "page": 1, "complete": False, "refreshed_at": datetime.now(UTC).isoformat()}
        )
        acquisition.save(index_path, index)
    cache = {r["run_hash"]: r for r in json.loads(args.cache_manifest.read_text())["runs"]}
    client = acquisition.Client(
        args.output,
        api_key=args.api_key_file.read_text().strip() if args.api_key_file else None,
        requests_per_minute=args.requests_per_minute,
        journal_factory=journal.TrainingJournal,
    )

    def checkpoint(phase):
        acquisition.save(state_path, state)
        ready = [
            dict(index["runs"][key], **{k: value[k] for k in ("path", "sha256", "bytes")})
            for key, value in state.items()
            if value["status"] == "ready"
        ]
        acquisition.save(
            args.output / "manifest.json",
            {
                "build_id": "v0.111.0",
                "sampling": "All discovered single-player candidates; "
                "source screening only, engine validation required",
                "runs": ready,
            },
        )
        counts = dict(Counter(v["status"] for v in state.values()))
        acquisition.save(
            args.output / "progress.json",
            {
                "updated_at": datetime.now(UTC).isoformat(),
                "phase": phase,
                "authentication": "api_key" if client.api_key else "anonymous",
                "requests_per_minute": client.rate,
                "indexed": len(index["runs"]),
                "index_complete": index["complete"],
                "total_is_lower_bound": index.get("total_is_lower_bound", False),
                "screened": len(state),
                "counts": counts,
                "reasons": dict(Counter(v.get("reason", "eligible") for v in state.values())),
                "response_body_bytes_read": sum(v.get("body_bytes", 0) for v in state.values()),
            },
        )

    def index_checkpoint():
        acquisition.save(index_path, index)
        checkpoint("indexing")

    acquisition.enumerate_index(client, index, args.max_candidates, index_checkpoint)

    work = []
    for key, row in index["runs"].items():
        previous = state.get(key, {})
        version_recheck = (
            previous.get("reason") == "unsupported_version"
            and previous.get("replay_version") == 7
            and previous.get("screening_version", 1) < 2
        )
        if previous.get("status") in {"ready", "rejected", "unavailable"} and not version_recheck:
            continue
        work.append((key, row))

    def screen(item):
        key, row = item
        value = {"status": "pending", "screening_version": 2}
        try:
            cached = cache.get(key)
            if cached and Path(cached["path"]).is_file():
                checker = journal.cached_journal(
                    Path(cached["path"]),
                    cached["sha256"],
                    row["build_id"],
                    journal_factory=journal.TrainingJournal,
                )
                value["cache_hit"] = True
                path = Path(cached["path"])
            else:
                body, checker, _, early = client.request(
                    f"/api/runs/{key}/replay", journal=True, listed_build=row["build_id"]
                )
                value.update(body_bytes=len(body), early_stop=early)
                path = args.output / "raw" / f"{key}.jsonl.gz"
                if not checker.reason:
                    temporary = path.with_suffix(".part")
                    temporary.write_bytes(
                        body if body.startswith(b"\x1f\x8b") else gzip.compress(body, mtime=0)
                    )
                    temporary.replace(path)
            value.update(
                status="rejected" if checker.reason else "ready",
                build_id_full=checker.header.get("build_id_full"),
                replay_version=checker.header.get("replay_version"),
                build_id=checker.header.get("build_id"),
                mods=checker.header.get("mods"),
                modifiers=checker.header.get("modifiers"),
            )
            if checker.last and checker.last.get("t") == "end":
                value["capture_status"] = checker.last.get("capture_status")
            if checker.reason:
                value["reason"] = checker.reason
            else:
                value.update(
                    path=str(path.resolve()), bytes=checker.size, sha256=checker.digest.hexdigest()
                )
        except (ValueError, OSError, zlib.error, EOFError) as error:
            value.update(reason=str(error), status="pending")
            if str(error) in {"http_404_curl_0", "http_410_curl_0"}:
                # Listed metadata may outlive a removed/private replay. Preserve
                # this distinction rather than treating it as invalid training data.
                value["status"] = "unavailable"
        return key, value

    downloads = 0
    consecutive_errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(work), args.workers):
            if sum(v.get("body_bytes", 0) for v in state.values()) >= args.max_body_bytes:
                checkpoint("transfer_budget_reached")
                return
            batch = []
            for item in work[offset : offset + args.workers]:
                cached = cache.get(item[0])
                if not (cached and Path(cached["path"]).is_file()):
                    if downloads >= args.max_downloads:
                        break
                    downloads += 1
                batch.append(item)
            if not batch:
                break
            for key, value in pool.map(screen, batch):
                state[key] = value
                checkpoint("downloading")
                consecutive_errors = consecutive_errors + 1 if value["status"] == "pending" else 0
                if consecutive_errors >= 5:
                    checkpoint("paused_after_errors")
                    raise RuntimeError(
                        "Five consecutive errors; inspect pending records before resuming"
                    )
                if len(state) % 25 == 0 or value["status"] == "pending":
                    print(
                        f"Screened {len(state)}/{len(index['runs'])}: "
                        f"{dict(Counter(v['status'] for v in state.values()))}",
                        flush=True,
                    )
    phase = "download_budget_reached"
    if len(state) == len(index["runs"]):
        phase = (
            "finished_with_pending"
            if any(v["status"] == "pending" for v in state.values())
            else "finished"
        )
    checkpoint(phase)
    print((args.output / "progress.json").read_text(), flush=True)

"""One resumable acquisition lifecycle, with explicit candidate/archive policies.

State is authoritative; manifests are rebuilt on resume, progress stays in memory.
Only the coordinator writes state. Workers publish complete, checked raw files
before their result can appear in a manifest.
"""

import fcntl
import gzip
import json
import threading
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

from autospire.replay.ingestion import acquisition, journal
from autospire.replay.ingestion.progress import DownloadProgress

SOURCE_ERRORS = (ValueError, OSError, zlib.error, EOFError)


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
        if cutoff and submitted and timestamp(submitted) < cutoff:
            state[key] = dict(
                status="outside_time_window",
                reason="before_submitted_since",
                submitted_at=submitted,
                submitted_since=since,
                body_bytes=previous.get("body_bytes", 0),
            )
        elif previous.get("status") == "outside_time_window":
            state[key] = dict(
                status="pending",
                reason="time_window_expanded",
                body_bytes=previous.get("body_bytes", 0),
            )


class Dataset:
    def __init__(self, args, policy):
        self.args = args
        self.policy = policy
        self.output = args.output
        self.state = {}
        self.cache = {}
        self.downloads = 0
        self.download_lock = threading.Lock()
        self.phase = "starting"
        self.summary = {}
        self.early_stop = None

    def run(self):
        args, policy = self.args, self.policy
        for name in ("max_candidates", "max_body_bytes", "max_downloads"):
            value = getattr(args, name, None)
            if value is not None and value < 0:
                raise ValueError(f"invalid_{name}")
        if args.workers not in (1, 2, 4):
            raise ValueError("invalid_workers")
        since = getattr(args, "submitted_since", None)
        if since:
            timestamp(since)  # Validate before creating or modifying a dataset.
        self.output.mkdir(parents=True, exist_ok=True)
        with ExitStack() as locks:
            # Retain the legacy lock too, so an older collector cannot race us.
            for name in ("ingestion.lock", policy.lock_name):
                lock = locks.enter_context((self.output / name).open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            other_state = "archive-state.json" if policy.success == "ready" else "screening.json"
            if (self.output / other_state).exists():
                raise ValueError("dataset_policy_mismatch_use_separate_output")
            (self.output / "raw").mkdir(exist_ok=True)
            self._load()
            api_key_file = getattr(args, "api_key_file", None)
            self.client = acquisition.Client(
                self.output,
                api_key=api_key_file.read_text().strip() if api_key_file else None,
                requests_per_minute=args.requests_per_minute,
                journal_factory=policy.journal_factory,
            )
            self.display = locks.enter_context(
                DownloadProgress(
                    self.client,
                    enabled=not getattr(args, "no_progress", False),
                )
            )
            try:
                self._verify()
                self.checkpoint("indexing")
                acquisition.enumerate_index(
                    self.client, self.index, args.max_candidates, self._index_checkpoint
                )
                if policy.success == "archived":
                    apply_time_window(self.index, self.state, since)
                self.checkpoint("downloading")
                self._download()
            except BaseException:
                self.checkpoint(
                    "paused_after_errors" if self.phase == "paused_after_errors" else "interrupted"
                )
                raise
            print(json.dumps(self.summary, indent=2), flush=True)

    def _load(self):
        args, policy = self.args, self.policy
        index_path = self.output / "index.json"
        source_index = getattr(args, "source_index", None)
        path = index_path if index_path.exists() else source_index
        self.index = (
            json.loads(path.read_text())
            if path
            else dict(
                filters={"build_id": policy.game_version, "players": 1},
                runs={},
                page=1,
                complete=False,
                started_at=datetime.now(UTC).isoformat(),
                **{"pass": 0},
            )
        )
        if self.index["filters"] != {"build_id": policy.game_version, "players": 1}:
            raise ValueError("index_scope_mismatch")
        if len(self.index["runs"]) > args.max_candidates:
            raise ValueError("candidate_budget_exceeded")
        # Validate even imported/completed indexes before using a hash as a path.
        for key, row in self.index["runs"].items():
            acquisition.validate_source(key, row)
        if getattr(args, "refresh_index", False):
            self.index.update(page=1, complete=False, refreshed_at=datetime.now(UTC).isoformat())
            self.index["pass"] = 0
        state_path = self.output / policy.state_name
        self.state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if self.state.keys() - self.index["runs"].keys():
            raise ValueError("state_sources_missing_from_index")
        paths = args.cache_manifest
        if isinstance(paths, Path):
            paths = [paths]
        for path in paths or []:
            for row in json.loads(path.read_text())["runs"]:
                if row.get("path") and row.get("sha256"):
                    self.cache[row["run_hash"]] = row
        acquisition.save(index_path, self.index)

    def _verify(self):
        for key, value in self.state.items():
            if self.policy.recheck(value):
                if value.get("path") and value.get("sha256"):
                    self.cache.setdefault(key, dict(value))
                value.update(status="pending", reason="screening_policy_changed")
            if value.get("status") != self.policy.success:
                continue
            try:
                checker = journal.cached_journal(
                    Path(value["path"]),
                    value["sha256"],
                    self.policy.game_version,
                    journal_factory=self.policy.journal_factory,
                )
                if checker.reason:
                    value.update(self.policy.metadata(checker))
                    value.update(status=self.policy.rejected, reason=checker.reason)
                else:
                    value["bytes"] = checker.size
                    if getattr(self.policy, "refresh_metadata", False):
                        value.update(self.policy.metadata(checker))
            except (KeyError, *SOURCE_ERRORS) as error:
                value.update(status="pending", reason=f"source_integrity: {error}")

    def _index_checkpoint(self):
        acquisition.save(self.output / "index.json", self.index)
        self.checkpoint("indexing")

    def checkpoint(self, phase):
        self.phase = phase
        policy = self.policy
        acquisition.save(self.output / policy.state_name, self.state)
        rows = [
            policy.manifest_row(self.index["runs"][key], value)
            for key, value in self.state.items()
            if value["status"] == policy.success
        ]
        acquisition.save(
            self.output / policy.manifest_name,
            dict(
                policy.manifest,
                runs=rows,
                acquisition_stop=self.early_stop,
            ),
        )
        for name, manifest in getattr(policy, "additional_manifests", lambda rows: {})(
            rows
        ).items():
            acquisition.save(self.output / name, dict(manifest, acquisition_stop=self.early_stop))
        progress = dict(
            updated_at=datetime.now(UTC).isoformat(),
            phase=phase,
            authentication="api_key" if self.client.api_key else "anonymous",
            requests_per_minute=self.client.rate,
            indexed=len(self.index["runs"]),
            index_complete=self.index["complete"],
            total_is_lower_bound=self.index.get("total_is_lower_bound", False),
            screened=len(self.state),
            resolved=len(self.state),
            processed=sum(v["status"] != "outside_time_window" for v in self.state.values()),
            submitted_since=getattr(self.args, "submitted_since", None),
            counts=dict(Counter(v["status"] for v in self.state.values())),
            reasons=dict(
                Counter(v.get("reason", policy.default_reason) for v in self.state.values())
            ),
            response_body_bytes_read=sum(v.get("body_bytes", 0) for v in self.state.values()),
            cache_hits=sum(bool(v.get("cache_hit")) for v in self.state.values()),
            early_stop=self.early_stop,
            source_screening=dict(
                Counter(row["screening"]["status"] for row in rows if "screening" in row)
            ),
        )
        self.summary = progress
        self.display.update(progress)

    def _acquire(self, item):
        key, row = item
        value = dict(status="pending", body_bytes=self.state.get(key, {}).get("body_bytes", 0))
        try:
            checker = None
            cached = self.cache.get(key)
            if cached:
                try:
                    path = Path(cached["path"])
                    checker = journal.cached_journal(
                        path,
                        cached["sha256"],
                        row["build_id"],
                        journal_factory=self.policy.journal_factory,
                    )
                    value["cache_hit"] = True
                except SOURCE_ERRORS as error:
                    value["cache_error"] = str(error)
            if checker is None:
                with self.download_lock:
                    limit = getattr(self.args, "max_downloads", None)
                    if limit is not None and self.downloads >= limit:
                        return key, None
                    self.downloads += 1
                body, checker, _, early = self.client.request(
                    f"/api/runs/{key}/replay", journal=True, listed_build=row["build_id"]
                )
                value["body_bytes"] += getattr(checker, "response_body_bytes_read", len(body))
                value["early_stop"] = early
                path = self.output / "raw" / f"{key}.jsonl.gz"
                if not checker.reason:
                    temporary = path.with_suffix(".part")
                    try:
                        temporary.write_bytes(
                            body if body.startswith(b"\x1f\x8b") else gzip.compress(body, mtime=0)
                        )
                        temporary.replace(path)
                    finally:
                        temporary.unlink(missing_ok=True)
            value.update(self.policy.metadata(checker))
            if checker.reason:
                value.update(status=self.policy.rejected, reason=checker.reason)
            else:
                value.update(
                    status=self.policy.success,
                    path=str(path.resolve()),
                    sha256=checker.digest.hexdigest(),
                    bytes=checker.size,
                )
        except SOURCE_ERRORS as error:
            value["body_bytes"] += getattr(error, "body_bytes", 0)
            value["reason"] = str(error)
            if str(error) in {"http_404_curl_0", "http_410_curl_0"}:
                value["status"] = "unavailable"
        return key, value

    def _download(self):
        limit = getattr(self.policy, "old_version_limit", 0)
        work = [
            (k, v)
            for k, v in self.index["runs"].items()
            if (
                self.state.get(k, {}).get("status") not in self.policy.terminal
                or (limit and self.state.get(k, {}).get("status") != "outside_time_window")
            )
        ]
        dates = {}
        if limit:
            for key, row in work:
                try:
                    dates[key] = timestamp(row.get("submitted_at"))
                except (ValueError, TypeError, AttributeError):
                    dates[key] = None
            # Unknown dates are inspected first, never silently left behind a cutoff.
            work.sort(
                key=lambda item: dates[item[0]] or datetime.max.replace(tzinfo=UTC), reverse=True
            )
        streak = 0
        errors = 0
        limited = False
        with ThreadPoolExecutor(max_workers=self.args.workers) as pool:
            for offset in range(0, len(work), self.args.workers):
                batch = work[offset : offset + self.args.workers]
                if (
                    sum(v.get("body_bytes", 0) for v in self.state.values())
                    >= self.args.max_body_bytes
                ):
                    self.checkpoint("transfer_budget_reached")
                    return
                futures = [
                    pool.submit(self._acquire, item)
                    for item in batch
                    if self.state.get(item[0], {}).get("status") not in self.policy.terminal
                ]
                pause = False
                for future in as_completed(futures):
                    key, value = future.result()
                    if value is None:
                        limited = True
                        continue
                    self.state[key] = value
                    errors = errors + 1 if value["status"] == "pending" else 0
                    pause = pause or errors >= 5
                    self.checkpoint("downloading")
                # Drain and checkpoint the whole batch before stopping.
                if pause:
                    self.phase = "paused_after_errors"
                    raise RuntimeError(
                        "Five consecutive acquisition errors; inspect before resuming"
                    )
                if limit:
                    # Count source order, not nondeterministic request completion order.
                    # Finish the bounded in-flight batch before applying the stop.
                    for key, row in batch:
                        old = dates[key] is not None and self.policy.is_older(
                            self.state.get(key, {})
                        )
                        streak = streak + 1 if old else 0
                    if streak >= limit:
                        self.early_stop = dict(
                            reason="consecutive_older_recorder_versions",
                            count=streak,
                            submitted_at=batch[-1][1]["submitted_at"],
                            unprocessed=len(self.index["runs"]) - len(self.state),
                            exhaustive=False,
                        )
                        self.checkpoint("old_version_boundary_reached")
                        return
        self.checkpoint(
            "download_budget_reached"
            if limited
            else (
                "finished_with_pending"
                if any(v["status"] == "pending" for v in self.state.values())
                else "finished"
            )
        )

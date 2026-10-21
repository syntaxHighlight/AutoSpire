"""One resumable acquisition lifecycle, with explicit candidate/archive policies.

SQLite stores the index, source states and compressed journals.
Only the coordinator commits state and journal BLOBs; progress stays in memory.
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

from replay.ingestion import acquisition, journal
from replay.ingestion.progress import DownloadProgress
from replay.ingestion.store import DATABASE_NAME, Store

SOURCE_ERRORS = (ValueError, OSError, zlib.error, EOFError)


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def apply_time_window(index, state, since):
    changed = set()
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
            changed.add(key)
        elif previous.get("status") == "outside_time_window":
            state[key] = dict(
                status="pending",
                reason="time_window_expanded",
                body_bytes=previous.get("body_bytes", 0),
            )
            changed.add(key)
    return changed


class Dataset:
    def __init__(self, args, policy):
        self.args = args
        self.policy = policy
        self.output = args.output
        self.state = {}
        self.downloads = 0
        self.download_lock = threading.Lock()
        self.phase = "starting"
        self.summary = {}
        self.early_stop = None
        self._state_dirty: set[str] = set()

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
            self.store = Store(self.output / DATABASE_NAME)
            locks.callback(self.store.close)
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
                    self._state_dirty.update(apply_time_window(self.index, self.state, since))
                self.checkpoint("downloading")
                self._download()
            except BaseException:
                self.checkpoint(
                    "paused_after_errors" if self.phase == "paused_after_errors" else "interrupted"
                )
                raise
            print(json.dumps(self.summary, indent=2), flush=True)

    def _load(self) -> None:
        args, policy = self.args, self.policy
        if self.store.initialized:
            self.index, self.state = self.store.load(policy.state_name)
        else:
            legacy_names = (
                "index.json",
                "screening.json",
                "archive-state.json",
                "manifest.json",
                "archive-manifest.json",
                "candidates-manifest.json",
            )
            if any((self.output / name).exists() for name in legacy_names):
                raise ValueError("legacy_dataset_migration_required")
            self.index = dict(
                filters={"build_id": policy.game_version, "players": 1},
                runs={},
                page=1,
                complete=False,
                started_at=datetime.now(UTC).isoformat(),
                **{"pass": 0},
            )
            self.state = {}
        if self.index["filters"] != {"build_id": policy.game_version, "players": 1}:
            raise ValueError("index_scope_mismatch")
        runs = self.index["runs"]
        if not isinstance(runs, dict):
            raise ValueError("invalid_acquisition_runs")
        self.runs = runs
        if len(self.runs) > args.max_candidates:
            raise ValueError("candidate_budget_exceeded")
        # Validate imported/completed indexes before constructing request routes.
        for key, row in self.runs.items():
            acquisition.validate_source(key, row)
        if self.state.keys() - self.runs.keys():
            raise ValueError("state_sources_missing_from_index")
        if not self.store.initialized:
            self.store.initialize(self.index, self.state, policy.state_name)
        if getattr(args, "refresh_index", False):
            # Only a completed census can establish a new baseline. On interrupted
            # refreshes keep its original known set, including an explicitly empty one.
            if self.index["complete"]:
                self.index["refresh_known"] = list(self.runs)
            self.index.update(page=1, complete=False, refreshed_at=datetime.now(UTC).isoformat())
            self.index["pass"] = 0
            self.store.commit(self.index)

    def _verify(self) -> None:
        for key, value in self.state.items():
            reconsider = self.policy.recheck(value)
            if value.get("status") != self.policy.success and not reconsider:
                continue
            try:
                if not self.store.has_journal(key):
                    raise ValueError("missing_stored_journal")
                reason = getattr(self.policy, "retained_reason", lambda value: None)(value)
                if reason:
                    value.update(status=self.policy.rejected, reason=reason)
                    self._state_dirty.add(key)
                    continue
                parse = (
                    reconsider
                    or "bytes" not in value
                    or getattr(self.policy, "needs_metadata", lambda value: False)(value)
                )
                if not parse:
                    continue
                # Scope expansion and legacy screening need a parse, never an
                # integrity sweep. Legacy path fields are never consulted.
                checker = journal.stored_journal(
                    self.store.read_journal(key),
                    self.policy.game_version,
                    journal_factory=self.policy.journal_factory,
                )
                value.update(self.policy.metadata(checker))
                if checker.reason:
                    value.update(status=self.policy.rejected, reason=checker.reason)
                else:
                    value["bytes"] = checker.size
                    value["status"] = self.policy.success
                    value.pop("reason", None)
                self._state_dirty.add(key)
            except (KeyError, *SOURCE_ERRORS) as error:
                value.update(status="pending", reason=f"source_integrity: {error}")
                self._state_dirty.add(key)

    def _index_checkpoint(self) -> None:
        if self.index["complete"]:
            self.index.pop("refresh_known", None)
        self.checkpoint("indexing")

    def checkpoint(self, phase: str) -> None:
        self.phase = phase
        acquisition_state: dict[str, object] = dict(
            phase=phase,
            early_stop=self.early_stop,
            submitted_since=getattr(self.args, "submitted_since", None),
        )
        if self.policy.success == "archived":
            acquisition_state["recorder_versions"] = list(self.policy.versions)
        self.index["acquisition"] = acquisition_state
        index_keys = self.index.get("_updated_keys", ())
        if not isinstance(index_keys, (list, tuple)) or any(
            not isinstance(key, str) for key in index_keys
        ):
            raise ValueError("invalid_acquisition_updated_keys")
        self.store.commit(
            self.index,
            index_keys=index_keys,
            state=self.state if self._state_dirty else None,
            state_keys=self._state_dirty,
        )
        self.index.pop("_updated_keys", None)
        self._state_dirty.clear()
        self._progress(phase)

    def _progress(self, phase: str) -> None:
        policy = self.policy
        progress = dict(
            updated_at=datetime.now(UTC).isoformat(),
            phase=phase,
            authentication="api_key" if self.client.api_key else "anonymous",
            requests_per_minute=self.client.rate,
            indexed=len(self.runs),
            index_complete=self.index["complete"],
            index_page=self.index.get("page", 1),
            index_pass=self.index.get("pass", 0),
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
            early_stop=self.early_stop,
            source_screening=dict(
                Counter(
                    value["screening"]["status"]
                    for value in self.state.values()
                    if value["status"] == policy.success and "screening" in value
                )
            ),
        )
        self.summary = progress
        self.display.update(progress)

    def _acquire(self, item):
        key, row = item
        value = dict(status="pending", body_bytes=self.state.get(key, {}).get("body_bytes", 0))
        try:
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
            value.update(self.policy.metadata(checker))
            if checker.reason:
                value.update(status=self.policy.rejected, reason=checker.reason)
            else:
                compressed = body if body.startswith(b"\x1f\x8b") else gzip.compress(body, mtime=0)
                value.update(
                    status=self.policy.success,
                    sha256=checker.digest.hexdigest(),
                    bytes=checker.size,
                )
                value["_compressed"] = compressed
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
            for k, v in self.runs.items()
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
                    compressed = value.pop("_compressed", None)
                    self.store.commit(
                        self.index,
                        state={key: value},
                        state_keys=(key,),
                        journals={key: compressed} if compressed is not None else None,
                    )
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
                            unprocessed=len(self.runs) - len(self.state),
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

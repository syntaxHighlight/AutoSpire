"""Remote S3/R2 experiment run archiving, inspection, and watch polling state machine."""

from __future__ import annotations

import gzip
import json
import math
import tempfile
import time
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from autospire.storage import (
    S3Backend,
    StorageError,
    StorageLocation,
    _latest_complete_checkpoint_round,
    _s3_sdk_errors,
    dashboard_run_key,
    validate_experiment_name,
)
from autospire.training.checkpoint import MANIFEST_NAME, ROUND_DIR_RE

_RUN_STATUS_FILE = "status.json"
_RUN_EVENTS_FILE = "events.jsonl.gz"
_RUN_EVENT_MARKERS = (
    b'"rloo_started"',
    b'"rloo_round_committed"',
    b'"rloo_completed"',
    b'"rloo_stopping"',
    b'"rloo_checkpoint_saved"',
    b'"rloo_checkpoint_archive_incomplete"',
)


def _summarize_run_events(lines: Iterable[bytes]) -> dict[str, Any]:
    started_round: int | None = None
    target_rounds: int | None = None
    latest_round: int | None = None
    policy_id: str | None = None
    run_id: str | None = None
    explicit_completed = False
    interrupted = False
    error_event = False
    for line in lines:
        if not any(marker in line for marker in _RUN_EVENT_MARKERS):
            continue
        try:
            event = json.loads(line)
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "rloo_started":
            raw_completed = event.get("completed_rounds")
            if type(raw_completed) is int and raw_completed >= 0:
                started_round = raw_completed
                latest_round = raw_completed if latest_round is None else max(latest_round, raw_completed)
            raw_rounds = event.get("rounds")
            if type(raw_rounds) is int and raw_rounds > 0:
                target_rounds = raw_rounds
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
            raw_rid = event.get("run_id")
            if isinstance(raw_rid, str) and raw_rid:
                run_id = raw_rid
        elif kind == "rloo_round_committed":
            raw_round = event.get("round")
            if type(raw_round) is int and raw_round >= 0:
                latest_round = raw_round if latest_round is None else max(latest_round, raw_round)
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
        elif kind == "rloo_completed":
            explicit_completed = True
            raw_round = event.get("round")
            if type(raw_round) is int and raw_round >= 0:
                latest_round = raw_round if latest_round is None else max(latest_round, raw_round)
            raw_target = event.get("target_rounds")
            if type(raw_target) is int and raw_target > 0:
                target_rounds = raw_target
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
            raw_rid = event.get("run_id")
            if isinstance(raw_rid, str) and raw_rid:
                run_id = raw_rid
        elif kind == "rloo_stopping":
            interrupted = True
        elif kind == "rloo_checkpoint_saved":
            reason = event.get("reason")
            raw_round = event.get("round")
            if type(raw_round) is int and raw_round >= 0:
                latest_round = raw_round if latest_round is None else max(latest_round, raw_round)
            raw_pid = event.get("policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                policy_id = raw_pid
            if reason == "interrupt":
                interrupted = True
            elif reason == "evaluation_error":
                error_event = True
        elif kind == "rloo_checkpoint_archive_incomplete":
            error_event = True
    completed = explicit_completed and not interrupted and not error_event
    return {
        "run_id": run_id,
        "completed": completed,
        "explicit_completed": explicit_completed,
        "interrupted": interrupted,
        "error": error_event,
        "started_round": started_round,
        "latest_round": latest_round,
        "target_rounds": target_rounds,
        "policy_id": policy_id,
    }


def archive_run_to_remote(backend: S3Backend, experiment: str, run_id: str, directory: Path) -> None:
    """Compress full events.jsonl and archive run artifacts + completion status to S3/R2."""
    archive_prefix = f"experiments/{experiment}/runs/{run_id}"
    events = directory / "events.jsonl"
    tmp_path: Path | None = None
    uploads: list[tuple[Path, str]] = []
    status_payload: dict[str, Any] | None = None
    try:
        if events.is_file():
            with tempfile.NamedTemporaryFile(prefix="autospire-events-", suffix=".jsonl.gz", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            def _compress_and_iter(src_stream: Any, dst_stream: Any) -> Iterator[bytes]:
                for line in src_stream:
                    dst_stream.write(line)
                    yield line

            with events.open("rb") as src, gzip.open(tmp_path, "wb", compresslevel=6) as dst:
                summary = _summarize_run_events(_compress_and_iter(src, dst))
            status_payload = {
                "schema_version": 1,
                "experiment": experiment,
                "run_id": run_id,
                "completed": bool(summary["completed"]),
                "explicit_completed": bool(summary["explicit_completed"]),
                "interrupted": bool(summary["interrupted"]),
                "error": bool(summary["error"]),
                "started_round": summary["started_round"],
                "latest_round": summary["latest_round"],
                "target_rounds": summary["target_rounds"],
                "policy_id": summary["policy_id"],
                "archived_at": time.time(),
            }
            uploads.append((tmp_path, f"{archive_prefix}/{_RUN_EVENTS_FILE}"))
        for filename in ("gpu-summary.json", "version.json"):
            path = directory / filename
            if path.is_file():
                uploads.append((path, f"{archive_prefix}/{filename}"))
        backend.upload_files(uploads)
        if status_payload is not None:
            backend.upload_json(status_payload, f"{archive_prefix}/{_RUN_STATUS_FILE}")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _extract_run_id(path_value: Any) -> str | None:
    if not isinstance(path_value, str) or "/runs/" not in path_value:
        return None
    tail = path_value.rsplit("/runs/", 1)[1].strip("/")
    if not tail or "/" in tail or ".." in tail:
        return None
    return tail


def _read_optional_json_dict(backend: S3Backend, relpath: str) -> dict[str, Any] | None:
    raw = backend.read_bytes_optional(relpath)
    if raw is None:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _read_run_archive_status(
    backend: S3Backend,
    experiment: str,
    run_id: str,
    files: set[str],
    *,
    parse_events: bool = True,
) -> dict[str, Any]:
    prefix = f"experiments/{experiment}/runs/{run_id}"
    if _RUN_STATUS_FILE in files:
        parsed = _read_optional_json_dict(backend, f"{prefix}/{_RUN_STATUS_FILE}")
        if parsed is not None:
            raw_latest = parsed.get("latest_round")
            raw_target = parsed.get("target_rounds")
            raw_pid = parsed.get("policy_id")
            raw_archived_at = parsed.get("archived_at")
            archived_at = (
                float(raw_archived_at)
                if isinstance(raw_archived_at, (int, float))
                and not isinstance(raw_archived_at, bool)
                and math.isfinite(float(raw_archived_at))
                else None
            )
            explicit_completed = bool(parsed.get("explicit_completed", False))
            interrupted = bool(parsed.get("interrupted", False))
            error_event = bool(parsed.get("error", False))
            return {
                "run_id": run_id,
                "completed": explicit_completed and not interrupted and not error_event,
                "explicit_completed": explicit_completed,
                "interrupted": interrupted,
                "error": error_event,
                "latest_round": raw_latest if type(raw_latest) is int and raw_latest >= 0 else None,
                "target_rounds": raw_target if type(raw_target) is int and raw_target > 0 else None,
                "policy_id": raw_pid if isinstance(raw_pid, str) and raw_pid else None,
                "archived_at": archived_at,
                "source": "status",
            }
    if parse_events and _RUN_EVENTS_FILE in files:
        raw = backend.read_bytes_optional(f"{prefix}/{_RUN_EVENTS_FILE}")
        if raw is not None:
            try:
                decompressed = gzip.decompress(raw)
            except (gzip.BadGzipFile, EOFError, OSError, zlib.error):
                decompressed = None
            if decompressed is not None:
                summary = _summarize_run_events(decompressed.splitlines())
                return {
                    "run_id": run_id,
                    "completed": bool(summary["completed"]),
                    "explicit_completed": bool(summary["explicit_completed"]),
                    "interrupted": bool(summary["interrupted"]),
                    "error": bool(summary["error"]),
                    "latest_round": summary["latest_round"],
                    "target_rounds": summary["target_rounds"],
                    "policy_id": summary["policy_id"],
                    "archived_at": None,
                    "source": "events",
                }
    return {
        "run_id": run_id,
        "completed": False,
        "explicit_completed": False,
        "interrupted": False,
        "error": False,
        "latest_round": None,
        "target_rounds": None,
        "policy_id": None,
        "archived_at": None,
        "source": "present",
    }


def _read_run_archive_status_cached(
    backend: S3Backend,
    experiment: str,
    run_id: str,
    files: set[str],
    *,
    parse_events: bool,
    cache: dict[tuple[str, frozenset[str]], dict[str, Any]] | None,
) -> dict[str, Any]:
    cache_key = (run_id, frozenset(files))
    if cache is not None and cache_key in cache:
        cached = cache[cache_key]
        if not parse_events or cached["source"] != "present":
            return cached
    info = _read_run_archive_status(backend, experiment, run_id, files, parse_events=parse_events)
    if cache is not None and (info["source"] != "present" or not parse_events):
        cache[cache_key] = info
    return info


def _archive_matches_checkpoint(
    info: dict[str, Any],
    *,
    latest_checkpoint_round: int | None,
    checkpoint_policy_id: str | None,
) -> bool:
    archive_pid = info["policy_id"]
    if checkpoint_policy_id is not None and archive_pid != checkpoint_policy_id:
        return False
    archive_round = info["latest_round"]
    return not (
        latest_checkpoint_round is not None
        and archive_round is not None
        and archive_round < latest_checkpoint_round
    )


def _select_matching_archive(
    archives: Sequence[dict[str, Any]],
    *,
    latest_checkpoint_round: int | None,
    checkpoint_policy_id: str | None,
) -> dict[str, Any] | None:
    compatible = [
        info for info in archives
        if _archive_matches_checkpoint(
            info,
            latest_checkpoint_round=latest_checkpoint_round,
            checkpoint_policy_id=checkpoint_policy_id,
        )
    ]
    if not compatible:
        return None
    return max(
        compatible,
        key=lambda info: (
            1 if (info["explicit_completed"] and not info["interrupted"] and not info["error"]) else 0,
            1 if (info["interrupted"] or info["error"]) else 0,
            info["latest_round"] if info["latest_round"] is not None else -1,
            info["archived_at"] if info["archived_at"] is not None else -1.0,
            info["run_id"],
        ),
    )


def inspect_remote_experiment(
    backend: S3Backend,
    experiment: str,
    *,
    archive_cache: dict[tuple[str, frozenset[str]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read live S3 dashboard metadata, complete checkpoints, and archived run completion evidence."""
    cleaned = validate_experiment_name(experiment)
    key = dashboard_run_key(cleaned)
    raw_meta = backend.read_bytes_optional(f"dashboard/meta/{key}.json")
    meta: dict[str, Any] | None = None
    if raw_meta is not None:
        try:
            parsed = json.loads(raw_meta.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise StorageError(f"Malformed dashboard metadata for {cleaned}: {error}") from error
        if not isinstance(parsed, dict):
            raise StorageError(f"Expected JSON object in dashboard metadata for {cleaned}")
        meta = parsed

    sdk_errors = _s3_sdk_errors()

    exp_prefix = backend.key(f"experiments/{cleaned}")
    scan_prefix = f"{exp_prefix}/" if exp_prefix else ""
    round_files: dict[int, set[str]] = {}
    run_files: dict[str, set[str]] = {}
    has_training_json = False
    try:
        paginator = backend.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=backend.bucket, Prefix=scan_prefix):
            for obj in page.get("Contents", ()):
                rel = str(obj.get("Key", "")).removeprefix(scan_prefix)
                parts = rel.split("/")
                if len(parts) == 2 and parts[0] == "checkpoints" and parts[1] == "training.json":
                    has_training_json = True
                elif len(parts) == 3 and parts[0] == "checkpoints" and (m := ROUND_DIR_RE.fullmatch(parts[1])):
                    round_files.setdefault(int(m.group(1)), set()).add(parts[2])
                elif len(parts) == 3 and parts[0] == "runs" and parts[1]:
                    run_files.setdefault(parts[1], set()).add(parts[2])
    except sdk_errors as error:
        raise StorageError(f"S3 list failed for {backend.target(f'experiments/{cleaned}')}: {error}") from error

    manifests: dict[int, dict[str, Any] | None] = {}

    def _read_round_manifest(round_number: int) -> dict[str, Any] | None:
        if round_number not in manifests:
            manifests[round_number] = _read_optional_json_dict(
                backend, f"experiments/{cleaned}/checkpoints/round-{round_number}/{MANIFEST_NAME}",
            )
        return manifests[round_number]

    latest_checkpoint_round = _latest_complete_checkpoint_round(
        round_files, read_manifest=_read_round_manifest,
    )
    archived_run_ids = sorted(
        rid for rid, files in run_files.items() if _RUN_STATUS_FILE in files or _RUN_EVENTS_FILE in files
    )

    checkpoint_policy_id: str | None = None
    checkpoint_target_rounds: int | None = None
    if latest_checkpoint_round is not None:
        manifest = _read_round_manifest(latest_checkpoint_round)
        if manifest is not None:
            raw_pid = manifest.get("online_policy_id")
            if isinstance(raw_pid, str) and raw_pid:
                checkpoint_policy_id = raw_pid
            raw_training_cfg = manifest.get("trainingConfiguration")
            if isinstance(raw_training_cfg, dict):
                raw_cfg_rounds = raw_training_cfg.get("rounds")
                if type(raw_cfg_rounds) is int and raw_cfg_rounds > 0:
                    checkpoint_target_rounds = raw_cfg_rounds

    training_target_rounds: int | None = checkpoint_target_rounds
    if training_target_rounds is None and has_training_json:
        training_cfg = _read_optional_json_dict(backend, f"experiments/{cleaned}/checkpoints/training.json")
        if training_cfg is not None:
            raw_rounds = training_cfg.get("rounds")
            if type(raw_rounds) is int and raw_rounds > 0:
                training_target_rounds = raw_rounds

    meta_run_id = _extract_run_id(meta.get("path")) if meta is not None else None
    meta_run_files = run_files.get(meta_run_id, set()) if meta_run_id is not None else set()
    meta_run_archived = (
        _RUN_STATUS_FILE in meta_run_files or _RUN_EVENTS_FILE in meta_run_files
    ) if meta_run_id is not None else False

    meta_stale = False
    meta_archive: dict[str, Any] | None = None
    if meta is not None and meta_run_id is not None and meta_run_archived:
        meta_latest = meta.get("latest_round") if isinstance(meta.get("latest_round"), int) else None
        meta_archive = _read_run_archive_status_cached(
            backend,
            cleaned,
            meta_run_id,
            meta_run_files,
            parse_events=(_RUN_STATUS_FILE not in meta_run_files),
            cache=archive_cache,
        )
        if latest_checkpoint_round is not None:
            archive_round = meta_archive["latest_round"]
            archive_pid = meta_archive["policy_id"]
            if (
                (meta_latest is not None and latest_checkpoint_round > meta_latest)
                or (archive_round is not None and latest_checkpoint_round > archive_round)
                or (
                    checkpoint_policy_id is not None
                    and archive_pid is not None
                    and (archive_round is None or archive_round == latest_checkpoint_round)
                    and checkpoint_policy_id != archive_pid
                )
            ):
                meta_stale = True

    if meta is not None and not meta_stale:
        raw_meta_target = meta.get("target_rounds")
        resolved_target = (
            raw_meta_target
            if isinstance(raw_meta_target, int) and raw_meta_target > 0
            else training_target_rounds
        )
        return {
            "experiment": cleaned,
            "meta_present": True,
            "meta_stale": False,
            "run_id": meta_run_id,
            "latest_round": meta.get("latest_round"),
            "synced_round": meta.get("synced_round"),
            "target_rounds": resolved_target,
            "latest_checkpoint_round": latest_checkpoint_round,
            "checkpoint_policy_id": checkpoint_policy_id,
            "run_archived": meta_run_archived,
            "archive_completed": bool(meta_archive["completed"]) if meta_archive is not None else False,
            "archive_explicit_completed": (
                bool(meta_archive["explicit_completed"]) if meta_archive is not None else False
            ),
            "archive_interrupted": bool(meta_archive["interrupted"]) if meta_archive is not None else False,
            "archive_error": bool(meta_archive["error"]) if meta_archive is not None else False,
            "archive_policy_id": meta_archive["policy_id"] if meta_archive is not None else None,
            "archive_latest_round": meta_archive["latest_round"] if meta_archive is not None else None,
            "archived_runs": archived_run_ids,
            "training_config_present": has_training_json or checkpoint_target_rounds is not None,
            "updated_at": meta.get("updated_at"),
            "file_bytes": meta.get("file_bytes"),
            "eval_count": meta.get("eval_count"),
            "kpi": meta.get("kpi"),
            "latest_eval": meta.get("latest_eval"),
        }

    status_run_ids = [rid for rid in reversed(archived_run_ids) if _RUN_STATUS_FILE in run_files[rid]]
    events_only_run_ids = [rid for rid in reversed(archived_run_ids) if _RUN_STATUS_FILE not in run_files[rid]]

    archived_infos = [
        _read_run_archive_status_cached(
            backend, cleaned, rid, run_files[rid], parse_events=False, cache=archive_cache,
        )
        for rid in status_run_ids
    ]
    matched_archive = _select_matching_archive(
        archived_infos,
        latest_checkpoint_round=latest_checkpoint_round,
        checkpoint_policy_id=checkpoint_policy_id,
    )
    need_events_scan = matched_archive is None or not (
        matched_archive["completed"]
        and (
            latest_checkpoint_round is None
            or (
                matched_archive["latest_round"] is not None
                and matched_archive["latest_round"] >= latest_checkpoint_round
            )
        )
    )
    if need_events_scan and events_only_run_ids:
        for rid in events_only_run_ids:
            info = _read_run_archive_status_cached(
                backend, cleaned, rid, run_files[rid], parse_events=True, cache=archive_cache,
            )
            archived_infos.append(info)
            if (
                info["completed"]
                and info["explicit_completed"]
                and _archive_matches_checkpoint(
                    info,
                    latest_checkpoint_round=latest_checkpoint_round,
                    checkpoint_policy_id=checkpoint_policy_id,
                )
                and (
                    latest_checkpoint_round is None
                    or (info["latest_round"] is not None and info["latest_round"] >= latest_checkpoint_round)
                )
            ):
                break
        matched_archive = _select_matching_archive(
            archived_infos,
            latest_checkpoint_round=latest_checkpoint_round,
            checkpoint_policy_id=checkpoint_policy_id,
        )
    resolved_target = training_target_rounds
    if resolved_target is None and matched_archive is not None:
        resolved_target = matched_archive["target_rounds"]

    return {
        "experiment": cleaned,
        "meta_present": meta is not None,
        "meta_stale": meta_stale,
        "run_id": matched_archive["run_id"] if matched_archive is not None else None,
        "latest_round": matched_archive["latest_round"] if matched_archive is not None else None,
        "synced_round": None,
        "target_rounds": resolved_target,
        "latest_checkpoint_round": latest_checkpoint_round,
        "checkpoint_policy_id": checkpoint_policy_id,
        "run_archived": matched_archive is not None,
        "archive_completed": bool(matched_archive["completed"]) if matched_archive is not None else False,
        "archive_explicit_completed": (
            bool(matched_archive["explicit_completed"]) if matched_archive is not None else False
        ),
        "archive_interrupted": bool(matched_archive["interrupted"]) if matched_archive is not None else False,
        "archive_error": bool(matched_archive["error"]) if matched_archive is not None else False,
        "archive_policy_id": matched_archive["policy_id"] if matched_archive is not None else None,
        "archive_latest_round": matched_archive["latest_round"] if matched_archive is not None else None,
        "archived_runs": archived_run_ids,
        "training_config_present": has_training_json or checkpoint_target_rounds is not None,
        "updated_at": None,
        "file_bytes": None,
        "eval_count": None,
        "kpi": None,
        "latest_eval": None,
    }


def watch_remote_experiment(
    location: StorageLocation,
    experiment: str,
    *,
    target_rounds: int | None = None,
    interval_seconds: float = 60.0,
    stall_timeout_seconds: float = 900.0,
    once: bool = False,
    max_consecutive_errors: int = 5,
    backend: S3Backend | None = None,
    on_poll: Callable[[dict[str, Any]], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    wall_time: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Poll remote S3 storage until an experiment completes, exits early, stalls, or remains unknown."""
    if not location.is_remote:
        raise ValueError("watch is only applicable to remote storage (e.g. s3://autospire)")
    cleaned = validate_experiment_name(experiment)
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("--interval must be a finite number > 0")
    if not math.isfinite(stall_timeout_seconds) or stall_timeout_seconds <= 0:
        raise ValueError("--stall-timeout must be a finite number > 0")
    if max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be >= 1")
    if target_rounds is not None and target_rounds <= 0:
        raise ValueError("--target-rounds must be > 0")

    s3 = backend or S3Backend(location)
    start_mono = monotonic()
    last_change_mono = start_mono
    last_fp: tuple[Any, ...] | None = None
    initial_stale = False
    consecutive_errors = 0
    archive_cache: dict[tuple[str, frozenset[str]], dict[str, Any]] = {}

    def _result(
        status: str,
        exit_code: int,
        reason: str,
        snap: dict[str, Any] | None = None,
        goal: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "exit_code": exit_code,
            "reason": reason,
            "experiment": cleaned,
            "elapsed_seconds": max(0.0, monotonic() - start_mono),
        }
        if snap is not None:
            payload.update(snap)
        payload["target_rounds"] = goal if goal is not None else (snap.get("target_rounds") if snap else target_rounds)
        return payload

    while True:
        try:
            snap = inspect_remote_experiment(s3, cleaned, archive_cache=archive_cache)
        except (StorageError, OSError) as error:
            consecutive_errors += 1
            if on_poll is not None:
                on_poll({"event": "error", "error": str(error), "consecutive_errors": consecutive_errors})
            if once or consecutive_errors >= max_consecutive_errors:
                return _result("error", 1, f"S3 inspection failed ({consecutive_errors}x): {error}")
            sleep(interval_seconds)
            continue

        consecutive_errors = 0
        now_mono = monotonic()
        meta_present = bool(snap["meta_present"])
        meta_stale = bool(snap.get("meta_stale", False))
        meta_effective = meta_present and not meta_stale

        snap_target = snap.get("target_rounds")
        own_goal = int(snap_target) if isinstance(snap_target, int) and snap_target > 0 else None
        raw_goal = target_rounds if target_rounds is not None else own_goal
        goal = int(raw_goal) if isinstance(raw_goal, int) and raw_goal > 0 else None
        latest_round = snap["latest_round"] if isinstance(snap["latest_round"], int) else None
        latest_ckpt = snap["latest_checkpoint_round"] if isinstance(snap["latest_checkpoint_round"], int) else None
        run_archived = bool(snap["run_archived"])
        archive_explicit_completed = bool(snap.get("archive_explicit_completed", False))
        archive_interrupted = bool(snap.get("archive_interrupted", False))
        archive_error = bool(snap.get("archive_error", False))
        raw_archive_round = snap.get("archive_latest_round")
        archive_latest_round = raw_archive_round if isinstance(raw_archive_round, int) else None
        checkpoint_policy_id = snap.get("checkpoint_policy_id")
        archive_policy_id = snap.get("archive_policy_id")
        policy_matched = checkpoint_policy_id is None or archive_policy_id == checkpoint_policy_id
        is_intermediate_goal = target_rounds is not None and own_goal is not None and target_rounds < own_goal

        archive_proves_completion = (
            run_archived
            and archive_explicit_completed
            and not archive_interrupted
            and not archive_error
            and policy_matched
            and (archive_latest_round is None or (goal is not None and archive_latest_round >= goal))
        )

        if (
            goal is not None
            and latest_ckpt is not None
            and latest_ckpt >= goal
            and archive_proves_completion
            and (not meta_effective or (latest_round is not None and latest_round >= goal))
        ):
            return _result(
                "completed",
                0,
                f"Reached target {goal} rounds with complete checkpoint and explicit rloo_completed archive",
                snap,
                goal,
            )

        if meta_effective and run_archived:
            completed_earlier_goal = (
                own_goal is not None
                and goal is not None
                and goal > own_goal
                and archive_explicit_completed
                and not archive_interrupted
                and not archive_error
                and latest_round is not None
                and latest_ckpt is not None
                and latest_round >= own_goal
                and latest_ckpt >= own_goal
            )
            if not completed_earlier_goal:
                if archive_error:
                    detail = "error event recorded in archive"
                elif archive_interrupted:
                    detail = "interrupted before completion"
                else:
                    detail = "archive uploaded without explicit rloo_completed event"
                return _result(
                    "stopped_early",
                    2,
                    f"Run exited without completion ({detail}; round={latest_round or 0}, ckpt={latest_ckpt or 0}, target={goal})",
                    snap,
                    goal,
                )
            meta_effective = False

        if not meta_effective and run_archived and policy_matched and (archive_interrupted or archive_error):
            detail = "error event recorded in archive" if archive_error else "interrupted before completion"
            return _result(
                "stopped_early",
                2,
                f"Current policy run exited without completion ({detail}; ckpt={latest_ckpt or 0}, target={goal})",
                snap,
                goal,
            )

        if (
            is_intermediate_goal
            and goal is not None
            and latest_ckpt is not None
            and latest_ckpt >= goal
            and (not meta_effective or (latest_round is not None and latest_round >= goal))
        ):
            return _result(
                "target_reached",
                0,
                f"Reached intermediate target {goal} rounds (run target={own_goal}) with complete checkpoint",
                snap,
                goal,
            )

        nothing_present = (
            not meta_present
            and latest_ckpt is None
            and not snap.get("archived_runs")
            and not snap.get("training_config_present", False)
        )
        updated_at = snap["updated_at"] if meta_effective else None
        is_wall_stale = (
            isinstance(updated_at, (int, float))
            and (wall_time() - float(updated_at)) >= stall_timeout_seconds
        )

        if once:
            if nothing_present:
                return _result("missing", 3, "Experiment metadata and checkpoints not found in storage", snap, goal)
            if not meta_effective:
                return _result(
                    "unknown",
                    3,
                    "Dashboard metadata unavailable or stale; insufficient archive evidence to confirm completion",
                    snap,
                    goal,
                )
            if is_wall_stale:
                return _result("stalled", 3, f"No dashboard update for >= {stall_timeout_seconds:.0f}s", snap, goal)
            return _result("running", 0, "Experiment is actively running", snap, goal)

        fp = (
            meta_effective,
            snap["run_id"],
            snap["latest_round"],
            snap["synced_round"],
            snap["latest_checkpoint_round"],
            snap["eval_count"],
            snap["updated_at"],
            snap["file_bytes"],
            tuple(snap.get("archived_runs") or ()),
            archive_latest_round,
            archive_explicit_completed,
            archive_interrupted,
            archive_error,
            checkpoint_policy_id,
            archive_policy_id,
        )
        if last_fp is None:
            last_fp = fp
            last_change_mono = now_mono
            initial_stale = is_wall_stale
            if on_poll is not None:
                on_poll({"event": "progress", **snap, "target_rounds": goal})
        elif fp != last_fp:
            last_fp = fp
            last_change_mono = now_mono
            initial_stale = False
            if on_poll is not None:
                on_poll({"event": "progress", **snap, "target_rounds": goal})
        elif initial_stale or (now_mono - last_change_mono) >= stall_timeout_seconds:
            if nothing_present:
                return _result("missing", 3, f"Experiment did not appear within {stall_timeout_seconds:.0f}s", snap, goal)
            if not meta_effective:
                return _result(
                    "unknown",
                    3,
                    f"Dashboard metadata unavailable or stale and no completion archive confirmed within {stall_timeout_seconds:.0f}s (ckpt={latest_ckpt}, target={goal})",
                    snap,
                    goal,
                )
            return _result(
                "stalled",
                3,
                f"No S3 progress for >= {stall_timeout_seconds:.0f}s (round={latest_round or 0}, ckpt={latest_ckpt or 0})",
                snap,
                goal,
            )

        sleep(interval_seconds)

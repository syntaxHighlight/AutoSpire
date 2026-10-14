"""Best-effort replay diagnostics isolated from conversion results.

Every retained event is flushed before returning. Failure mode aggregates source
boundaries and samples stages once per second, and keeps two latest wire frames
on disk; full mode additionally archives every request and response. Snapshots
contain only structured values, never native object reprs.
"""

import json
import math
import time
import traceback
from collections import Counter, deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4

_sink: ContextVar["DiagnosticSink | None"] = ContextVar("replay_diagnostic_sink", default=None)
_context: ContextVar[dict[str, Any]] = ContextVar("replay_diagnostic_context", default={})

AUDIT_SCHEMA_VERSION = 1
AUDIT_EVENTS = frozenset({
    "attempt_started", "attempt_finished", "search_started", "search_finished",
    "candidate_assessed", "recovery_point", "restore_reserved", "restore_started",
    "restore_returned", "restore_validated", "reward_plan_rejected", "strategy_selected",
    "execution_failure", "worker_outcome", "source_provenance", "validated_branch_reused",
})
_COUNT_READ_LIMIT = 65536


def structured(value: Any, *, depth: int = 0) -> Any:
    """Bound containers and omit opaque native objects without invoking repr."""
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value[:100000]
    if depth >= 24:
        return {"diagnostic_truncated": "depth"}
    if isinstance(value, Mapping):
        items = list(value.items())
        result = {
            str(k): structured(v, depth=depth + 1)
            for k, v in items[:20000] if type(k) in (str, int, float, bool)
        }
        if len(items) > 20000:
            result["diagnostic_truncated"] = len(items) - 20000
        return result
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        values = list(value)
        kept = values if len(values) <= 20000 else values[:10000] + values[-10000:]
        array = [structured(v, depth=depth + 1) for v in kept]
        if len(values) > 20000:
            array.insert(10000, {"diagnostic_truncated_middle": len(values) - 20000})
        return array
    return {"diagnostic_opaque_type": type(value).__name__}


class DiagnosticSink:
    def __init__(self, directory: Path, mode: str):
        self.directory = Path(directory)
        self.mode = mode
        self.errors: list[str] = []
        self.events = 0
        self.failures = 0
        self._counter = 0
        self._request_counter = 0
        self._session_id = uuid4().hex[:12]
        self._stream: TextIO | None = None
        self._audit_stream: TextIO | None = None
        self._audit_valid = False
        self._counts_exact = True
        self._stage_written_ns: int | None = None
        self._source_progress: dict[str, Any] | None = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            events_path = self.directory / "events.jsonl"
            previous_size = events_path.stat().st_size if events_path.exists() else 0
            self._restore_counts(events_path, previous_size)
            needs_newline = False
            if events_path.exists() and events_path.stat().st_size:
                with events_path.open("rb") as existing:
                    existing.seek(-1, 2)
                    needs_newline = existing.read(1) != b"\n"
            self._stream = events_path.open("a", encoding="utf-8")
            if needs_newline:
                self._stream.write("\n")
                self._stream.flush()
            self._open_audit(previous_size)
        except Exception as exc:
            self._error(exc)

    def _restore_counts(self, events_path: Path, size: int) -> None:
        if not size:
            return
        try:
            counts = json.loads((self.directory / "counts.json").read_text(encoding="utf-8"))
            if isinstance(counts, dict) and counts.get("events_size") == size:
                self.events = int(counts["events"])
                self.failures = int(counts["failures"])
                self._counts_exact = counts.get("counts_exact") is True
                return
        except (OSError, ValueError, TypeError, KeyError):
            pass
        # Legacy/interrupted sessions have no trusted counter checkpoint. Read
        # only a bounded tail, and explicitly expose lower-bound counts.
        self._counts_exact = size <= _COUNT_READ_LIMIT
        with events_path.open("rb") as previous:
            previous.seek(max(0, size - _COUNT_READ_LIMIT))
            if size > _COUNT_READ_LIMIT:
                previous.readline()
            for line in previous:
                try:
                    record = json.loads(line.decode("utf-8", errors="replace"))
                    self.events += 1
                    self.failures += record.get("event") == "execution_failure"
                except (ValueError, AttributeError):
                    continue

    def _open_audit(self, previous_size: int) -> None:
        audit_path = self.directory / "audit.jsonl"
        if previous_size:
            try:
                manifest = json.loads(
                    (self.directory / "audit-manifest.json").read_text(encoding="utf-8")
                )
                if (not isinstance(manifest, dict)
                        or manifest.get("schema_version") != AUDIT_SCHEMA_VERSION
                        or manifest.get("complete") is not True
                        or manifest.get("events_size") != previous_size
                        or manifest.get("audit_size") != audit_path.stat().st_size):
                    return
                with audit_path.open(encoding="utf-8") as previous:
                    header = json.loads(previous.readline())
                if header != {"event": "audit_header", "schema_version": AUDIT_SCHEMA_VERSION}:
                    return
            except (OSError, ValueError):
                return
        self._audit_stream = audit_path.open("a" if previous_size else "w", encoding="utf-8")
        if not previous_size:
            self._audit_stream.write(json.dumps(
                {"event": "audit_header", "schema_version": AUDIT_SCHEMA_VERSION}
            ) + "\n")
            self._audit_stream.flush()
        self._audit_valid = True

    def _invalidate_audit(self) -> None:
        self._audit_valid = False
        try:
            (self.directory / "audit-manifest.json").unlink(missing_ok=True)
        except OSError as exc:
            self._error(exc)

    def _error(self, exc: Exception) -> None:
        if len(self.errors) < 50:
            self.errors.append(f"{type(exc).__name__}: {exc}")

    def emit(self, kind: str, **fields: Any) -> None:
        try:
            now = time.monotonic_ns()
            context = _context.get()
            scope = {k: v for k, v in context.items()
                     if k not in {"source_sequence", "source_index"}}
            progress = self._source_progress
            if progress is not None and (scope != progress["context"]
                                         or now - progress["started_ns"] >= 10**9
                                         or kind in AUDIT_EVENTS
                                         or kind in {"segment_start", "segment_end", "engine_error"}):
                self._flush_source_progress(now)
            if self.mode == "failures" and kind in {"source_start", "source_end"}:
                if self._source_progress is None:
                    self._source_progress = {"context": dict(scope), "started_ns": now,
                                             "counts": Counter(), "source_types": Counter(),
                                             "first": None, "last": None}
                progress = self._source_progress
                progress["counts"][kind] += 1
                if kind == "source_start":
                    progress["source_types"][fields.get("source_type") or "unknown"] += 1
                boundary = {"event": kind, "monotonic_ns": now,
                            **{k: context[k] for k in ("source_sequence", "source_index")
                               if k in context}, **fields}
                if progress["first"] is None:
                    progress["first"] = boundary
                progress["last"] = boundary
                return
            # Progress preserves source coordinates; failure snapshots carry
            # the exact execution stage. Writing each
            # of the 16 stages on every replayed source adds millions of flushed
            # lines to long reconstruction runs without extra failure evidence.
            if self.mode == "failures" and kind == "source_stage":
                if self._stage_written_ns is not None and now - self._stage_written_ns < 10**9:
                    return
                self._stage_written_ns = now
            record = {"event": kind, "monotonic_ns": now,
                      **context, **fields}
            self._record(record)
        except Exception as exc:
            self._error(exc)
            self._invalidate_audit()

    def _record(self, record: dict[str, Any]) -> None:
        if self._stream is not None:
            line = json.dumps(structured(record), ensure_ascii=False) + "\n"
            self._stream.write(line)
            self._stream.flush()
            self.events += 1
            if self._audit_valid and self._audit_stream is not None and record["event"] in AUDIT_EVENTS:
                self._audit_stream.write(line)
                self._audit_stream.flush()

    def _flush_source_progress(self, now: int) -> None:
        progress = self._source_progress
        if progress is None:
            return
        self._source_progress = None
        self._record({"event": "source_progress", "monotonic_ns": now,
                      **progress["context"], "counts": dict(progress["counts"]),
                      "source_types": dict(progress["source_types"]),
                      "first": progress["first"], "last": progress["last"]})

    def snapshot(self, name: str, payload: Any) -> str | None:
        self._counter += 1
        safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in name)[:80]
        filename = f"{self._session_id}-{self._counter:06d}-{safe}.json"
        try:
            self._write(filename, {"context": _context.get(), "payload": payload})
            return filename
        except Exception as exc:
            self._error(exc)
            return None

    def _write(self, filename: str, payload: Any) -> None:
        target = self.directory / filename
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(structured(payload), ensure_ascii=False), encoding="utf-8")
        temporary.replace(target)

    def wire(self, kind: str, request_id: int, payload: Any) -> str | None:
        frame = {"context": _context.get(), "request_id": request_id, "kind": kind,
                 "monotonic_ns": time.monotonic_ns(), "payload": payload}
        try:
            self._write(f"latest-{kind}.json", frame)
            if self.mode == "full":
                return self.snapshot(f"wire-{request_id}-{kind}", frame)
            return f"latest-{kind}.json"
        except Exception as exc:
            self._error(exc)
            return None

    def summary(self) -> dict[str, Any]:
        return {"mode": self.mode, "directory": str(self.directory), "events": self.events,
                "failures": self.failures, "counts_exact": self._counts_exact,
                "capture_errors": list(self.errors)}

    def close(self) -> None:
        try:
            self._flush_source_progress(time.monotonic_ns())
        except Exception as exc:
            self._error(exc)
            self._invalidate_audit()
        if self._audit_stream is not None:
            try:
                self._audit_stream.close()
            except Exception as exc:
                self._error(exc)
                self._invalidate_audit()
        if self._stream is not None:
            try:
                self._stream.close()
                events_size = (self.directory / "events.jsonl").stat().st_size
                self._write("counts.json", {"events_size": events_size, "events": self.events,
                                           "failures": self.failures,
                                           "counts_exact": self._counts_exact})
                if self._audit_valid:
                    self._write("audit-manifest.json", {
                        "schema_version": AUDIT_SCHEMA_VERSION, "complete": True,
                        "events_size": events_size,
                        "audit_size": (self.directory / "audit.jsonl").stat().st_size,
                    })
            except Exception as exc:
                self._error(exc)
                self._invalidate_audit()


@contextmanager
def diagnostic_session(directory: Path, mode: str = "failures", **context: Any
                       ) -> Iterator[DiagnosticSink | None]:
    if mode not in {"off", "failures", "full"}:
        raise ValueError(f"unsupported diagnostic mode: {mode}")
    sink = DiagnosticSink(directory, mode) if mode != "off" else None
    token = _sink.set(sink)
    context_token = _context.set(context)
    try:
        yield sink
    finally:
        if sink is not None:
            sink.close()
        _context.reset(context_token)
        _sink.reset(token)


@contextmanager
def diagnostic_scope(**context: Any) -> Iterator[None]:
    token = _context.set({**_context.get(), **context})
    try:
        yield
    finally:
        _context.reset(token)


def enabled() -> bool:
    return _sink.get() is not None


def emit(kind: str, **fields: Any) -> None:
    if (sink := _sink.get()) is not None:
        sink.emit(kind, **fields)


def snapshot(name: str, payload: Any) -> str | None:
    sink = _sink.get()
    return sink.snapshot(name, payload) if sink is not None else None


def request_started(command: dict[str, Any]) -> tuple[int, int] | None:
    sink = _sink.get()
    if sink is None:
        return None
    sink._request_counter += 1
    request_id = sink._request_counter
    reference = sink.wire("request", request_id, command)
    sink.emit("engine_request", request_id=request_id, command=command, frame=reference)
    return request_id, time.monotonic_ns()


def request_finished(token: tuple[int, int] | None, *, response: Any = None,
                     error: BaseException | None = None, stderr: Any = None) -> None:
    sink = _sink.get()
    if token is None or sink is None:
        return
    request_id, started = token
    completed = time.monotonic_ns()
    reference = sink.wire("response", request_id, response) if error is None else None
    sink.emit("engine_error" if error else "engine_response", request_id=request_id,
              duration_ns=completed - started,
              capture_duration_ns=time.monotonic_ns() - completed, frame=reference,
              error_type=type(error).__name__ if error else None,
              error=str(error) if error else None, stderr=stderr if error else None)


def execution_snapshot(execution: Any) -> dict[str, Any]:
    """Capture public structured lifecycle state without walking clients or samples."""
    attributes = vars(execution)
    index = attributes.get("index", 0)
    raw = attributes.get("raw_logs", [])
    logs = attributes.get("logs", [])
    start = max(0, index - 5)
    end = index + 6
    selected = {k: v for k, v in attributes.items()
                if k.endswith("cursor") or k.startswith("pending_")
                or k in {"seq", "index", "cm", "em", "expected_hand", "selection_offers",
                         "checks", "current_room", "current_coord", "result"}}
    for name in ("deck", "resources", "input_order", "combat_inputs", "noncombat_inputs",
                 "potion_inputs", "inputs", "turn_end_cards", "blocked_auto", "event_effects",
                 "effect_potion", "passive_turn", "passive_hp", "potions"):
        obj = attributes.get(name)
        if obj is not None and hasattr(obj, "__dict__"):
            selected[name] = {k: v for k, v in vars(obj).items()
                              if k not in {"logs", "input_order", "plan"}}
            for nested in ("timeline", "gold_ledger", "energy_ledger"):
                ledger = getattr(obj, nested, None)
                if ledger is not None and hasattr(ledger, "__dict__"):
                    selected[name][nested] = dict(vars(ledger))
    client = attributes.get("client")
    return {"execution": selected, "state": attributes.get("state"),
            "engine_current": getattr(client, "current", None),
            "stderr": list(getattr(client, "stderr", ())),
            "source_window_start_index": start, "raw_source_window": raw[start:end],
            "normalized_source_window": logs[start:end]}


def failure(exc: BaseException, *, execution: Any = None, **fields: Any) -> str | None:
    sink = _sink.get()
    if sink is None:
        return None
    sink.failures += 1
    try:
        payload = {"error_type": type(exc).__name__, "error": str(exc),
                   "traceback": "".join(traceback.format_exception(exc)), **fields}
        if execution is not None:
            payload.update(execution_snapshot(execution))
        reference = sink.snapshot("failure", payload)
        sink.emit("execution_failure", snapshot=reference, error_type=type(exc).__name__,
                  error=str(exc))
        return reference
    except Exception as capture_error:
        sink._error(capture_error)
        return None


# Short spellings used by recovery/search instrumentation.
event = emit
scope = diagnostic_scope

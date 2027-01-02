"""Shared timestamped JSONL event journal writer for online training, evaluation, and bootstrap."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from autospire.json_types import JSONObject, JSONValue

__all__ = ["open_event_journal"]


@contextmanager
def open_event_journal(
    path: Path,
    *,
    emit: Callable[[JSONValue], None] | None = None,
    exclusive: bool = False,
    skip_types: Collection[str] = (),
    forward_skipped: bool = True,
) -> Generator[Callable[[JSONValue], None]]:
    """Open an append/exclusive unbuffered JSONL event journal and yield a timestamping emitter."""
    mode = "xb" if exclusive else "ab"
    skipped = frozenset(skip_types)
    with path.open(mode, buffering=0) as stream:
        def record(event: JSONValue) -> None:
            if isinstance(event, dict):
                event_type = event.get("type")
                if isinstance(event_type, str) and event_type in skipped:
                    if forward_skipped and emit is not None:
                        emit(event)
                    return
                row: JSONObject = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                line = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
                stream.write(line + b"\n")
                if emit is not None:
                    emit(row)
            elif emit is not None:
                emit(event)

        yield record

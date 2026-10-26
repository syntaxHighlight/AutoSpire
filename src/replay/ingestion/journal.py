"""Streaming journal framing with distinct training and archive scope policies."""

import gzip
import hashlib
import json
from collections.abc import Callable
from io import BytesIO
from typing import Protocol

from replay.source.version import game_version_matches

LIMIT = 16 * 1024 * 1024
BUILD = "v0.111.0+41cef1ea"


def header_reason(header, listed_build=None):
    if header.get("t") != "header":
        raise ValueError("missing_header")
    if not game_version_matches(header, listed_build):
        return "unsupported_version"
    if "replay_version" in header and header["replay_version"] != 7:
        return "unsupported_version"
    required = (
        "build_id_full",
        "replay_version",
        "player_count",
        "mods",
        "modifiers",
        "game_mode",
        "floor",
    )
    if header.get("t") != "header" or any(k not in header for k in required):
        raise ValueError("missing_header_fields")
    if any(type(header[k]) is not int for k in ("replay_version", "player_count", "floor")):
        raise ValueError("invalid_header_numbers")
    if not isinstance(header["build_id_full"], str) or not isinstance(header["game_mode"], str):
        raise ValueError("invalid_header_strings")
    if not isinstance(header["mods"], list) or not isinstance(header["modifiers"], list):
        raise ValueError("invalid_mod_fields")
    if any(
        not isinstance(m, dict) or type(m.get("affects_gameplay")) is not bool
        for m in header["mods"]
    ):
        raise ValueError("unknown_mod_gameplay_status")
    if header["replay_version"] != 7:
        return "unsupported_version"
    if header["player_count"] != 1:
        return "multiplayer"
    if any(m["affects_gameplay"] for m in header["mods"]):
        return "declared_gameplay_mod"
    if header["modifiers"] or header["game_mode"] == "daily":
        return "unsupported_run_modifiers"
    if header["floor"] > 0:
        return "excluded_missing_run_start"
    return None


class JournalScanner:
    def __init__(self, listed_build=None):
        self.listed_build = listed_build
        self.buffer = b""
        self.size = 0
        self.header = None
        self.first_event = None
        self.last = None
        self.reason: str | None = None
        self.digest = hashlib.sha256()

    def feed(self, data):
        self.size += len(data)
        if self.size > LIMIT:
            raise ValueError("uncompressed_size_limit")
        self.digest.update(data)
        self.buffer += data
        # Split once: repeatedly copying the remaining chunk is quadratic for
        # journals containing many small event lines.
        lines = self.buffer.split(b"\n")
        self.buffer = lines.pop()
        for line in lines:
            self.line(line)
            if self.reason:
                return

    def line(self, line):
        raise NotImplementedError

    def finish(self):
        raise NotImplementedError


class TrainingJournal(JournalScanner):
    def line(self, line):
        if not line.strip():
            return
        event = json.loads(line)
        self.accept(event)

    def accept(self, event):
        if not isinstance(event, dict) or "t" not in event:
            raise ValueError("invalid_event")
        if self.header is None:
            self.header = event
            self.reason = header_reason(event, self.listed_build)
        else:
            if self.first_event is None and event["t"] not in {"deck", "map"}:
                self.first_event = event
                if event["t"] == "resume":
                    self.reason = "excluded_missing_run_start"
            if event["t"] == "console":
                self.reason = "excluded_console_commands"
        self.last = event

    def finish(self):
        self.line(self.buffer)
        return self.finish_events()

    def finish_events(self):
        if self.reason:
            return self.reason
        if self.header is None or self.last.get("t") != "end":
            raise ValueError("missing_end")
        if "capture_status" not in self.last:
            raise ValueError("missing_capture_status")
        if self.last["capture_status"] != "complete":
            return "incomplete_capture"
        return None


class ArchiveJournal(JournalScanner):
    def __init__(self, listed_build=None, *, recorder_versions=(6, 7)):
        super().__init__(listed_build)
        self.console_events = 0
        self.events = 0
        self.line_number = 0
        self.invalid_json_lines = 0
        self.recorder_versions = recorder_versions
        self.candidate = TrainingJournal(listed_build)
        self.screening = {"status": "not_assessed", "screening_version": 2}

    def screen(self, event=None):
        if self.screening["status"] != "not_assessed":
            return
        try:
            if event is not None:
                self.candidate.accept(event)
                reason = self.candidate.reason
            else:
                reason = self.candidate.finish_events()
            if reason:
                self.screening.update(status="rejected", reason=reason)
            elif event is None:
                self.screening.update(status="ready")
        except ValueError as error:
            self.screening.update(status="pending", reason=str(error))

    def line(self, line: bytes) -> None:
        self.line_number += 1
        if not line.strip():
            return
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Archive the original bytes, but never admit a damaged journal to
            # training. Continue consuming so transport/gzip integrity is still
            # checked; a malformed first line cannot establish archive scope.
            if self.header is None:
                raise
            self.screening.update(status="rejected", reason="invalid_journal_json")
            self.invalid_json_lines += 1
            self.screening["invalid_json_lines"] = self.invalid_json_lines
            self.screening.setdefault("first_invalid_json_line", self.line_number)
            return
        if not isinstance(event, dict) or not isinstance(event.get("t"), str):
            raise ValueError("invalid_event")
        if self.header is None:
            if event["t"] != "header":
                raise ValueError("missing_header")
            self.header = event
            versions = [
                v.split("+", 1)[0]
                for v in (event.get("build_id"), event.get("build_id_full"))
                if isinstance(v, str) and v
            ]
            matches = bool(versions) and all(v == self.listed_build for v in versions)
            if self.listed_build == "v0.111.0":
                matches = game_version_matches(event, self.listed_build)
            if not matches:
                self.reason = "outside_game_version"
            elif (
                type(event.get("replay_version")) is not int
                or event["replay_version"] not in self.recorder_versions
            ):
                self.reason = "outside_recorder_versions"
            elif event.get("player_count") != 1:
                self.reason = "outside_single_player_scope"
        self.console_events += event["t"] == "console"
        self.events += 1
        self.last = event
        if not self.reason:
            self.screen(event)

    def finish(self):
        self.line(self.buffer)
        if self.header is None:
            raise ValueError("missing_header")
        if not self.reason:
            self.screen()
        return self.reason


class _StoredScanner(Protocol):
    reason: str | None

    def feed(self, data: bytes) -> None: ...

    def finish(self) -> str | None: ...


def stored_journal[Scanner: _StoredScanner](
    compressed: bytes,
    listed_build: str | None = None,
    *,
    journal_factory: Callable[[str | None], Scanner],
) -> Scanner:
    """Parse a stored gzip body when scope or screening metadata needs updating."""
    checker = journal_factory(listed_build)
    with gzip.GzipFile(fileobj=BytesIO(compressed), mode="rb") as source:
        size = 0
        while chunk := source.read(8192):
            size += len(chunk)
            if size > LIMIT:
                raise ValueError("stored_size_limit")
            if not checker.reason:
                checker.feed(chunk)
    if not checker.reason:
        checker.reason = checker.finish()
    return checker

"""Read a recorder source and check its content identity and version."""

import json
import re
from pathlib import Path
from typing import Any

from replay.source.admission import admit_replay
from replay.source.storage import is_database, read_source


def _has_rune_identifier(value: Any) -> bool:
    if isinstance(value, str):
        return re.fullmatch(r"[A-Z][A-Z0-9_]*_RUNE", value.rsplit(".", 1)[-1]) is not None
    if isinstance(value, dict):
        return any(_has_rune_identifier(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_rune_identifier(child) for child in value)
    return False


def load_source(source: dict[str, Any]) -> list[dict[str, Any]]:
    data = read_source(source)
    logs = [json.loads(line) for line in data.splitlines() if line.strip()]
    if any(not isinstance(event, dict) for event in logs):
        raise ValueError("invalid source event")
    if any(e.get("replay_version") != 7 for e in logs if e.get("t") == "header"):
        raise ValueError("unsupported_recorder_version: v7 required")
    if _has_rune_identifier(logs):
        raise ValueError("unsupported_mod_identifier: _RUNE")
    if source.get("storage") == "sqlite" or is_database(Path(source["path"])):
        admission = admit_replay(logs, source.get("build_id"))
        if admission.reason:
            raise ValueError("source screening rejected: " + admission.reason)
    return logs

"""Read a recorder source and check its content identity and version."""

import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def _has_rune_identifier(value: Any) -> bool:
    if isinstance(value, str):
        return re.fullmatch(r"[A-Z][A-Z0-9_]*_RUNE", value.rsplit(".", 1)[-1]) is not None
    if isinstance(value, dict):
        return any(_has_rune_identifier(child) for child in value.values())
    if isinstance(value, list):
        return any(_has_rune_identifier(child) for child in value)
    return False


def load_source(source: dict[str, Any]) -> list[dict[str, Any]]:
    data = gzip.decompress(Path(source["path"]).read_bytes())
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError("source hash mismatch")
    logs = [json.loads(line) for line in data.splitlines() if line.strip()]
    if any(e.get("replay_version") != 7 for e in logs if e.get("t") == "header"):
        raise ValueError("unsupported_recorder_version: v7 required")
    if _has_rune_identifier(logs):
        raise ValueError("unsupported_mod_identifier: _RUNE")
    return logs

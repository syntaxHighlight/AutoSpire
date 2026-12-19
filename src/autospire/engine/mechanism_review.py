"""Publish adjudicated public effects only. Missing IDs have no review verdict."""

from __future__ import annotations

import json
import re
from pathlib import Path

_REVIEW = Path("data/static/v114-mechanisms.json")
_REQUIRED = frozenset(("operation", "trigger", "target"))
_OPTIONAL = frozenset(("parameter", "object", "condition"))
_FIELDS = _REQUIRED | _OPTIONAL
_TAG_FIELDS = frozenset(("operation", "trigger", "target", "condition"))
_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


def reviewed_effects(repository: Path, review_path: Path = _REVIEW) -> dict[str, list[dict[str, str]]]:
    """Keep native effect order and reviewed empty sets. Never import candidate metadata."""
    resolved = review_path if review_path.is_absolute() else repository / review_path
    data = json.loads(resolved.read_bytes())
    source = (repository / "vendor/spire-sim/spire_native/src/sim/mod.rs").read_text()
    for identity in ("game", "adapter"):
        if f'pub const {identity.upper()}: &str = "{data[identity]}";' not in source:
            raise ValueError(f"Mechanism review {identity} does not match the Rust simulator")

    result: dict[str, list[dict[str, str]]] = {}
    for key, review in data["reviews"].items():
        status = review["status"]
        if status == "unreviewed":
            continue
        effects = review["effects"]
        if status not in {"partial", "reviewed"} or not review["rule"] or (status == "partial" and not effects):
            raise ValueError(f"{key}: incomplete mechanism review")
        for effect in effects:
            if not isinstance(effect, dict) or not _REQUIRED <= effect.keys() <= _FIELDS:
                raise ValueError(f"{key}: invalid public effect")
            for field, value in effect.items():
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{key}: invalid public effect field {field!r}")
                if field in _TAG_FIELDS and not _IDENTIFIER.fullmatch(value):
                    raise ValueError(f"{key}: invalid mechanism tag {field}={value!r}")
        result[key] = effects
    return result

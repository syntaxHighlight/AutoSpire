"""Publish adjudicated public effects only. Missing IDs have no review verdict."""

import json
from pathlib import Path

_REVIEW = Path("data/static/v114-mechanisms.json")
_REQUIRED = {"operation", "trigger", "target", "parameter"}
_FIELDS = _REQUIRED | {"condition", "object"}


def reviewed_effects(repository: Path) -> dict[str, list[dict[str, str]]]:
    """Keep native effect order and reviewed empty sets. Never import candidate metadata."""
    data = json.loads((repository / _REVIEW).read_bytes())
    source = (repository / "vendor/spire-sim/spire_native/src/sim/mod.rs").read_text()
    for identity in ("game", "adapter"):
        if f'pub const {identity.upper()}: &str = "{data[identity]}";' not in source:
            raise ValueError(f"Mechanism review {identity} does not match the Rust simulator")

    result = {}
    for key, review in data["reviews"].items():
        status = review["status"]
        if status == "unreviewed":
            continue
        effects = review["effects"]
        if status not in {"partial", "reviewed"} or not review["rule"] or (status == "partial" and not effects):
            raise ValueError(f"{key}: incomplete mechanism review")
        for effect in effects:
            if not _REQUIRED <= effect.keys() <= _FIELDS or not all(isinstance(v, str) and v for v in effect.values()):
                raise ValueError(f"{key}: invalid public effect")
            if effect.get("condition") not in {None, "boss_and_alive"}:
                raise ValueError(f"{key}: unreviewed condition")
        result[key] = effects
    return result

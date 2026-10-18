"""Select the authoritative decision snapshot at the engine protocol boundary.

Wire v1 fixtures retain their original layout. Wire v2 carries a self-contained
snapshot inside the extension; top-level CLI presentation fields are ignored.
Both versions feed the same model observation and action encoding.
"""

from enum import IntEnum
from typing import Any


class Availability(IntEnum):
    """Numeric field state shared by observations and tensor encoding."""

    KNOWN = 0
    UNKNOWN = 1
    NOT_APPLICABLE = 2


class ProtocolError(ValueError):
    pass


class BudgetExceeded(ValueError):
    """A shared operation deadline or logical work allowance was exhausted."""


def decision_response(raw: dict[str, Any]) -> dict[str, Any]:
    extension = raw.get("autospire")
    if not isinstance(extension, dict):
        return raw  # Handshakes, catalog responses and missing-extension validation.
    schema = extension.get("schema")
    if schema == "autospire-observation-v1":
        return raw
    if schema != "autospire-observation-v2":
        raise ProtocolError("unsupported observation extension schema")
    state = extension.get("state")
    allowed = {
        "type",
        "decision",
        "player",
        "context",
        "hand",
        "enemies",
        "energy",
        "max_energy",
        "round",
        "victory",
        "can_skip",
    }
    if (
        not isinstance(state, dict)
        or not {"type", "decision", "player", "context"} <= state.keys()
        or state.keys() - allowed
        or state["type"] != "decision"
    ):
        raise ProtocolError("missing or invalid authoritative decision snapshot")
    # Retain unrelated CLI fields for existing transport clients. Model/action
    # consumers only read the snapshot fields and the extension.
    presentation = {key: value for key, value in raw.items() if key not in allowed}
    return {**presentation, **state, "autospire": extension}

"""Native session results and measured command costs."""

from __future__ import annotations

from dataclasses import dataclass

from autospire.json_types import JSONObject
from autospire.recipe_wire import RecipeWireSuccessor


class EngineError(RuntimeError):
    """The native channel cannot make the requested transition."""


@dataclass(frozen=True, slots=True)
class CommandTrace:
    sequence: int
    response_bytes: int
    round_trip_ms: float
    native: JSONObject | None


@dataclass(frozen=True, slots=True)
class EngineReply:
    successor: RecipeWireSuccessor
    trace: CommandTrace

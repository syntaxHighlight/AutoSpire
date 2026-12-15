"""Shared engine error and reply receipt types."""

from __future__ import annotations

from dataclasses import dataclass

from autospire.json_types import JSONObject
from autospire.recipe_wire import RecipeWireReply

type ReplyBody = JSONObject | RecipeWireReply


class EngineError(RuntimeError):
    """The native channel cannot make the requested transition."""


@dataclass(frozen=True, slots=True)
class CommandTrace:
    command: str
    sequence: int
    response_type: str
    response_bytes: int
    round_trip_ms: float
    response_decode_ms: float
    request_encode_ms: float
    native: JSONObject | None
    response_decode_queue_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class EngineReply:
    body: ReplyBody
    payload: bytes
    trace: CommandTrace

    @property
    def frame(self) -> JSONObject:
        if not isinstance(self.body, dict):
            raise EngineError(f"expected a control reply, got {self.trace.response_type}")
        return self.body

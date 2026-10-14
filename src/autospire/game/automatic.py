"""Versioned native flow confirmations shared by replay and policy collection."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from autospire.game.actions import ActionSpace
from autospire.game.wire import ProtocolError, decision_response

AUTOMATIC_POLICY_VERSION = 1
MAX_AUTOMATIC_STEPS = 32
STOPS = frozenset({"external", "pending", "terminal", "empty", "budget", "no_progress"})


class RequestTransport(Protocol):
    def request(self, command: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class AutomaticStep:
    command: dict[str, Any]
    before: dict[str, Any]
    after: dict[str, Any]
    executed: bool
    completed: bool


@dataclass(frozen=True)
class AdvanceResult:
    state: dict[str, Any]
    steps: tuple[AutomaticStep, ...]
    stop: str


def automatic_command(frame: dict[str, Any]) -> dict[str, Any] | None:
    """Recognize bounded flow actions in the complete native legal action set.

    Native execution also checks pending operation ownership. This public test
    never removes potion, cancellation, skip or other candidates from the set.
    """
    state = decision_response(frame)
    decision = state.get("decision")
    if decision not in {"event_choice", "map_select", "reward_screen"}:
        return None
    space = ActionSpace.from_response(state)
    if space.selection is not None or len(space.commands) != 1:
        return None
    tokens, command = next(iter(space.commands.items()))
    if decision == "map_select":
        return deepcopy(command) if tokens[0] == "select_map_node" else None
    if decision == "reward_screen":
        return (deepcopy(command) if tokens == ("leave_rewards",)
                and state["autospire"].get("rewards") == [] else None)
    if len(tokens) != 2 or tokens[0] != "choose_option":
        return None
    choices = [choice for choice in state["autospire"].get("choices", [])
               if choice.get("enabled") is True]
    if (len(choices) != 1 or choices[0].get("kind") != "PROCEED"
            or choices[0].get("ref") != tokens[1]):
        return None
    return deepcopy(command)


def _state(frame: dict[str, Any]) -> dict[str, Any]:
    return decision_response({key: value for key, value in frame.items() if key != "automatic"})


def advance(client: RequestTransport, frame: dict[str, Any], *, max_steps: int = 1) -> AdvanceResult:
    """Execute bounded native confirmations and check their ordered wire receipts."""
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_AUTOMATIC_STEPS:
        raise ProtocolError("automatic step budget must be an integer from 1 to 32")
    before = _state(frame)
    revision = ActionSpace.from_response(before).revision
    response = client.request(dict(cmd="advance", version=AUTOMATIC_POLICY_VERSION,
                                   revision=revision, max_steps=max_steps))
    receipt = response.get("automatic")
    if (not isinstance(receipt, dict) or receipt.keys() != {"version", "steps", "stop"}
            or type(receipt.get("version")) is not int
            or receipt["version"] != AUTOMATIC_POLICY_VERSION
            or not isinstance(receipt.get("steps"), list)
            or len(receipt["steps"]) > max_steps
            or not isinstance(receipt.get("stop"), str) or receipt["stop"] not in STOPS):
        raise ProtocolError("invalid automatic advance receipt")
    steps: list[AutomaticStep] = []
    for raw in receipt["steps"]:
        if (not isinstance(raw, dict)
                or raw.keys() != {"command", "before", "after", "executed", "completed"}
                or not isinstance(raw["command"], dict)
                or not isinstance(raw["before"], dict) or not isinstance(raw["after"], dict)
                or raw["executed"] is not True or type(raw["completed"]) is not bool):
            raise ProtocolError("invalid automatic step receipt")
        actual_before, after = _state(raw["before"]), _state(raw["after"])
        if actual_before != before or raw["command"] != automatic_command(before):
            raise ProtocolError("automatic step does not match the current sole legal confirmation")
        space = ActionSpace.from_response(after)
        if space.revision == revision:
            raise ProtocolError("automatic step did not publish a new revision")
        if steps and not steps[-1].completed:
            raise ProtocolError("automatic advance crossed an incomplete native operation")
        steps.append(AutomaticStep(deepcopy(raw["command"]), actual_before, after,
                                   True, raw["completed"]))
        before, revision = after, space.revision
    state = _state(response)
    if before != state:
        raise ProtocolError("automatic final boundary does not match its receipts")
    if steps and not steps[-1].completed and receipt["stop"] != "pending":
        raise ProtocolError("incomplete automatic operation requires a pending boundary")
    if receipt["stop"] == "budget" and len(steps) != max_steps:
        raise ProtocolError("automatic budget boundary has the wrong step count")
    if receipt["stop"] == "terminal" and state.get("decision") != "game_over":
        raise ProtocolError("automatic terminal boundary is not terminal")
    return AdvanceResult(state, tuple(steps), receipt["stop"])

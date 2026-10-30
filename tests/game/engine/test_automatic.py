"""Public flow policy and ordered native receipt validation."""

from copy import deepcopy
from typing import Any

import pytest

from game.automatic import advance, automatic_command
from game.wire import ProtocolError


def event(revision: str = "before") -> dict[str, Any]:
    return dict(type="decision", decision="event_choice", autospire=dict(
        schema="autospire-observation-v1", revision=revision, cards=[], potions=[], enemies=[],
        action_ir_schema="autospire-action-ir-v1",
        choices=[dict(ref="confirm", index=0, kind="PROCEED", action="choose_option",
                      argument="option_index", enabled=True)],
        legal_actions=[dict(tokens=["choose_option", "confirm"],
                            parameters=[dict(role="choice", ref="confirm")],
                            command=dict(cmd="action", action="choose_option",
                                         args=dict(option_index=0)))],
    ))


class Transport:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.commands: list[dict[str, Any]] = []

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        self.commands.append(command)
        return self.response


def response() -> dict[str, Any]:
    before, after = event(), event("after")
    after["decision"] = "map_select"
    after["autospire"]["choices"] = []
    after["autospire"]["legal_actions"] = []
    return dict(after, automatic=dict(version=1, stop="external", steps=[dict(
        command=dict(cmd="action", action="choose_option", args=dict(option_index=0)),
        before=before, after=deepcopy(after), executed=True, completed=True,
    )]))


def test_sole_confirmation_uses_native_advance_without_policy_submission() -> None:
    client = Transport(response())
    result = advance(client, event())
    assert client.commands == [dict(cmd="advance", version=1, revision="before", max_steps=1)]
    assert result.state["decision"] == "map_select"
    assert "automatic" not in result.state
    assert len(result.steps) == 1 and result.steps[0].completed


@pytest.mark.parametrize("extra", ["option", "discard_potion", "use_potion"])
def test_full_legal_set_prevents_automatic_choice(extra: str) -> None:
    frame = event()
    extension = frame["autospire"]
    if extra == "option":
        extension["choices"].append(dict(extension["choices"][0], ref="second", index=1))
        extension["legal_actions"].append(dict(tokens=["choose_option", "second"],
            parameters=[dict(role="choice", ref="second")],
            command=dict(cmd="action", action="choose_option", args=dict(option_index=1))))
    else:
        extension["potions"] = [dict(ref="potion", index=0)]
        extension["legal_actions"].append(dict(tokens=[extra, "potion"],
            parameters=[dict(role="source", ref="potion")],
            command=dict(cmd="action", action=extra, args=dict(potion_index=0))))
    assert automatic_command(frame) is None


@pytest.mark.parametrize("kind", ["SMITH", "PROCEED_OTHER", "proceed"])
def test_other_unique_choices_remain_external(kind: str) -> None:
    frame = event()
    frame["autospire"]["choices"][0]["kind"] = kind
    assert automatic_command(frame) is None


def test_unique_map_node_and_empty_reward_exit_are_flow_actions() -> None:
    frame = event()
    frame["decision"] = "map_select"
    frame["autospire"]["map"] = [dict(ref="node", col=2, row=0)]
    frame["autospire"]["legal_actions"] = [dict(tokens=["select_map_node", "node"],
        parameters=[dict(role="map_node", ref="node")],
        command=dict(cmd="action", action="select_map_node", args=dict(col=2, row=0)))]
    assert automatic_command(frame) == dict(cmd="action", action="select_map_node",
                                             args=dict(col=2, row=0))
    frame["decision"] = "reward_screen"
    frame["autospire"]["rewards"] = []
    frame["autospire"]["legal_actions"] = [dict(tokens=["leave_rewards"],
        parameters=[],
        command=dict(cmd="action", action="leave_rewards", args={}))]
    assert automatic_command(frame) == dict(cmd="action", action="leave_rewards", args={})
    frame["autospire"]["rewards"] = [dict(ref="unconsumed", enabled=False)]
    assert automatic_command(frame) is None


def test_unconsumed_rewards_do_not_become_unique_by_ignoring_skip() -> None:
    frame = event()
    frame["decision"] = "reward_screen"
    frame["autospire"]["rewards"] = [dict(ref="gold", index=0, enabled=True)]
    frame["autospire"]["legal_actions"] = [dict(tokens=[kind, "gold"],
        parameters=[dict(role="reward", ref="gold")],
        command=dict(cmd="action", action=kind, args=dict(reward_index=0)))
        for kind in ("take_reward", "skip_reward")]
    assert automatic_command(frame) is None


@pytest.mark.parametrize("mutation", ["version", "before", "action", "executed", "completed",
                                      "after", "revision", "budget", "terminal", "unknown"])
def test_tampered_receipts_are_rejected(mutation: str) -> None:
    raw = response()
    receipt, step = raw["automatic"], raw["automatic"]["steps"][0]
    if mutation == "version":
        receipt["version"] = True
    elif mutation == "before":
        step["before"]["autospire"]["revision"] = "stale"
    elif mutation == "action":
        step["command"]["args"]["option_index"] = 9
    elif mutation == "executed":
        step["executed"] = False
    elif mutation == "completed":
        step["completed"] = False
    elif mutation == "after":
        raw["decision"] = "event_choice"
    elif mutation == "revision":
        step["after"]["autospire"]["revision"] = "before"
    elif mutation == "budget":
        receipt["steps"] = []
        receipt["stop"] = "budget"
    elif mutation == "terminal":
        receipt["stop"] = "terminal"
    else:
        step["expected_from_source"] = True
    with pytest.raises(ProtocolError):
        advance(Transport(raw), event())


@pytest.mark.parametrize("budget", [True, 0, -1, 33, "1"])
def test_invalid_budget_never_touches_transport(budget: Any) -> None:
    client = Transport(response())
    with pytest.raises(ProtocolError, match="budget"):
        advance(client, event(), max_steps=budget)
    assert client.commands == []


def test_pending_child_distinguishes_execution_and_effect_completion() -> None:
    raw = response()
    raw["automatic"]["steps"][0]["completed"] = False
    raw["automatic"]["stop"] = "pending"
    result = advance(Transport(raw), event())
    assert result.steps[0].executed and not result.steps[0].completed
    assert result.stop == "pending"

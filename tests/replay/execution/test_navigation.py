"""Native navigation references follow identity changes and legal exit choices."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.replay.execution.input_order import InputOrder
from autospire.replay.execution.navigation import NavigationExecution
from autospire.replay.execution.noncombat_inputs import NoncombatInput, NoncombatInputs


def require(ok, message):
    if not ok:
        raise ValueError(message)


@pytest.mark.parametrize("fault", [None, "missing", "duplicate"])
def test_map_selection_resolves_after_identity_change_and_updates_coordinate_last(fault):
    calls = []
    node = {"ref": "fresh-map-node", "col": 1, "row": 2}
    run = SimpleNamespace(
        index=7, state={"autospire": {"map": []}}, current_coord="0,1", check=require
    )

    def before_navigation(index, coord):
        calls.append(("plan", index, coord))
        return "transition", "origin"

    def consume_identity(actual, *entry):
        assert actual is run and entry == ("transition", "origin")
        calls.append(("identity",))
        actual.state["autospire"]["map"] = (
            []
            if fault == "missing"
            else [node, {**node, "ref": "other-map-node"}]
            if fault == "duplicate"
            else [node]
        )

    def act(actual, prefix, *, source_input):
        assert actual.current_coord == "0,1"
        actual.input_order.mark_submitted(source_input, at_index=actual.index)
        calls.append(("act", prefix))

    run.deck = SimpleNamespace(
        plan=SimpleNamespace(before_navigation=before_navigation),
        consume_deck_identity=consume_identity,
    )
    run.inputs = SimpleNamespace(act=act)
    row = dict(t="outcome", s=7, decision_type="map_node", outcome="chosen", option_id="1,2")
    run.logs = [dict(t="header", s=0), *[dict(t="diagnostic", s=i) for i in range(1, 7)], row]
    run.e, run.seq, run.t, run.event_choice = row, 7, "outcome", None
    run.input_order = InputOrder(run.logs)
    run.noncombat_inputs = NoncombatInputs(run.logs, run.input_order)
    plan = NoncombatInput("outcome", 7, 7, 7)
    if fault:
        with pytest.raises(ValueError, match="ambiguous map node"):
            run.noncombat_inputs.execute(run, plan, NavigationExecution.map_input(run, "01, 02"))
        assert run.current_coord == "0,1" and len(calls) == 2
    else:
        run.noncombat_inputs.execute(run, plan, NavigationExecution.map_input(run, "01, 02"))
        assert run.current_coord == "1,2"
        assert calls == [
            ("plan", 7, "1,2"),
            ("identity",),
            ("act", ("select_map_node", "fresh-map-node")),
        ]


@pytest.mark.parametrize("fault", [None, "missing", "duplicate"])
def test_shop_exit_uses_the_unique_legal_native_reference(fault):
    steps = json.loads(
        (Path(__file__).parents[2] / "fixtures/protocol/noncombat.json").read_text()
    )["steps"]
    state = deepcopy(steps[8]["before"])
    legal = state["autospire"]["legal_actions"]
    exit_action = next(action for action in legal if action["tokens"][0] == "leave_room")
    expected = tuple(exit_action["tokens"])
    if fault == "missing":
        legal.remove(exit_action)
    elif fault == "duplicate":
        choice = next(c for c in state["autospire"]["choices"] if c["ref"] == expected[1])
        state["autospire"]["choices"].append({**choice, "ref": "second-legal-exit"})
        legal.append({**deepcopy(exit_action), "tokens": ["leave_room", "second-legal-exit"]})
    run = SimpleNamespace(state=state, check=require)
    row = dict(t="room", s=0, coord="1,2")
    run.logs, run.e, run.index, run.seq, run.t, run.event_choice = [row], row, 0, 0, "room", None
    run.input_order = InputOrder(run.logs)
    run.noncombat_inputs = NoncombatInputs(run.logs, run.input_order)
    plan = NoncombatInput("room", 0, 0, 0)
    submitted = []

    def act(actual, prefix, *, source_input):
        actual.input_order.mark_submitted(source_input, at_index=actual.index)
        assert source_input.mechanical
        submitted.append(prefix)
        actual.state["decision"] = "map_select"

    run.inputs = SimpleNamespace(act=act)
    if fault:
        with pytest.raises(ValueError, match="ambiguous shop exit"):
            run.noncombat_inputs.execute(run, plan, run.noncombat_inputs.leave_to_map(run))
        assert submitted == []
    else:
        run.noncombat_inputs.execute(run, plan, run.noncombat_inputs.leave_to_map(run))
        assert submitted == [expected]


def test_singleton_event_proceed_uses_the_command_key():
    steps = json.loads(
        (Path(__file__).parents[2] / "fixtures/protocol/noncombat.json").read_text()
    )["steps"]
    state = deepcopy(steps[0]["before"])
    state["autospire"]["choices"] = state["autospire"]["choices"][:1]
    choice = state["autospire"]["choices"][0]
    state["autospire"]["legal_actions"] = [{
        "tokens": ["choose_option", choice["ref"]],
        "command": {"cmd": "action", "action": "choose_option", "args": {"option_index": choice["index"]}},
    }]
    row = dict(t="room", s=0, coord="1,2")
    run = SimpleNamespace(
        state=state, check=require, logs=[row], e=row, index=0, seq=0, t="room", event_choice=None,
        input_order=InputOrder([row]),
    )
    run.noncombat_inputs = NoncombatInputs(run.logs, run.input_order)
    submitted = []

    def act(actual, prefix, *, source_input):
        actual.input_order.mark_submitted(source_input, at_index=0)
        assert source_input.mechanical
        submitted.append(prefix)
        actual.state["decision"] = "map_select"

    run.inputs = SimpleNamespace(act=act)
    run.noncombat_inputs.execute(
        run, NoncombatInput("room", 0, 0, 0), run.noncombat_inputs.leave_to_map(run)
    )
    assert submitted == [("choose_option", choice["ref"])]

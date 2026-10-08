"""Capture room entry from the native map action, not its source row alone."""

from copy import deepcopy

import pytest

from autospire.game.actions import ActionSpace
from autospire.replay.recovery.in_process_checkpoint import frozen
from tests.replay.recovery.test_external_combat_checkpoint import armed


def reward_departure(map_frame):
    before = deepcopy(map_frame)
    before["decision"] = "reward_screen"
    before["autospire"]["state"]["decision"] = "reward_screen"
    before["autospire"]["legal_actions"] = [{
        "tokens": ["leave_rewards"],
        "command": {"cmd": "action", "action": "leave_rewards", "args": {}},
    }]
    return before


@pytest.mark.parametrize("external", [False, True])
def test_same_source_row_can_prepare_map_then_capture_actual_entry(external):
    value, chain, client, frames = armed()
    map_frame = frames["map-1913-before-room1915"]
    entry = frames["map-1913-after-room1915-entry"]
    record = value.record_input if external else value.lifecycle.record_input
    client.current = map_frame
    record(value.entry_input_sequence, ("leave_rewards",), reward_departure(map_frame), map_frame)
    assert value.lifecycle.capture is None and value.lifecycle.entry_json is None and value.lifecycle.noncombat_json is None
    if external:
        assert value.actual_inputs[-1]["command"]["action"] == "leave_rewards"

    client.current = entry
    record(value.entry_input_sequence, ("select_map_node", "map:1:6:4"), map_frame, entry)
    assert value.lifecycle.capture == entry["replay_evidence"]["checkpoint"]
    assert value.lifecycle.entry_json == frozen(entry)
    if external:
        assert [row["command"]["action"] for row in value.actual_inputs] == ["leave_rewards", "select_map_node"]


def test_preparatory_action_cannot_seal_a_prior_capture():
    value, chain, client, frames = armed()
    map_frame = frames["map-1913-before-room1915"]
    map_frame["replay_evidence"]["checkpoint"] = deepcopy(value.prior_capture)
    assert map_frame["replay_evidence"]["checkpoint"] is not None
    client.current = map_frame
    value.record_input(value.entry_input_sequence, ("leave_rewards",), reward_departure(map_frame), map_frame)
    value.enter(map_frame, [], {}, {}, client, source_deck=[], source_deck_sequence=0)
    assert value.lifecycle.capture is None and value.lifecycle.entry_json is None and value.lifecycle.noncombat_json is None


def test_preparation_does_not_allow_wrong_actual_map_coordinate():
    value, chain, client, frames = armed()
    map_frame = frames["map-1913-before-room1915"]
    client.current = map_frame
    value.record_input(value.entry_input_sequence, ("leave_rewards",), reward_departure(map_frame), map_frame)
    wrong = next(tokens for tokens in ActionSpace.from_response(map_frame).commands
                 if tokens[0] == "select_map_node" and tokens != ("select_map_node", "map:1:6:4"))
    entry = frames["map-1913-after-room1915-entry"]
    client.current = entry
    with pytest.raises(ValueError, match="entry is not actual map input"):
        value.record_input(value.entry_input_sequence, wrong, map_frame, entry)
    assert value.lifecycle.capture is None

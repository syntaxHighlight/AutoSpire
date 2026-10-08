import copy
import random

import pytest
import torch

from autospire.game.actions import ActionSpace
from autospire.game.crystal_controller import (
    CONTROLLER_VERSION,
    choose_crystal_action,
    count_revealed,
    is_crystal_decision,
)
from autospire.game.wire import ProtocolError


def grid_state(hidden=None, rewards=None, curses=None, legal=None, remaining=6):
    hidden = set((x, y) for y in range(11) for x in range(11)) if hidden is None else hidden
    rewards, curses = rewards or {}, curses or set()
    choices, actions = [], []
    for y in range(11):
        for x in range(11):
            stats = {
                "grid_x": str(x),
                "grid_y": str(y),
                "grid_width": "11",
                "grid_height": "11",
                "divinations_remaining": str(remaining),
                "hidden": str(int((x, y) in hidden)),
            }
            if (x, y) in rewards:
                stats["visible_" + rewards[x, y]] = "1"
            if (x, y) in curses:
                stats["visible_curse"] = "1"
            for tool in ("small", "big"):
                ref = f"cell:{x}:{y}:{tool}"
                index = 2 * (11 * y + x) + (tool == "big")
                choices.append(
                    {
                        "ref": ref,
                        "kind": "crystal_sphere_" + tool,
                        "context": "EVENT.CRYSTAL_SPHERE:minigame",
                        "stats": stats.copy(),
                        "enabled": (x, y) in hidden,
                        "action": "choose_option",
                        "argument": "option_index",
                        "index": index,
                    }
                )
                if (x, y) in hidden and (legal is None or (x, y, tool) in legal):
                    actions.append(
                        {
                            "tokens": ["choose_option", ref],
                            "command": {
                                "cmd": "action",
                                "action": "choose_option",
                                "args": {"option_index": index},
                            },
                        }
                    )
    return {
        "type": "decision",
        "decision": "event_choice",
        "minigame": "ignored",
        "autospire": {
            "schema": "autospire-observation-v2",
            "revision": "grid",
            "state": {"type": "decision", "decision": "event_choice", "player": {}, "context": {}},
            "choices": choices,
            "legal_actions": actions,
            "cards": [],
            "potions": [],
            "enemies": [],
        },
    }


def test_exploration_uses_more_hidden_cells_then_row_column_ties_without_rng_or_mutation():
    state = grid_state()
    before = copy.deepcopy(state)
    python_rng, torch_rng = random.getstate(), torch.random.get_rng_state()
    prefix, trace = choose_crystal_action(state)
    assert prefix in ActionSpace.from_response(state).commands
    assert trace == {
        "version": CONTROLLER_VERSION,
        "x": 1,
        "y": 1,
        "tool": "big",
        "reason": "explore_hidden_cells",
        "expected_new_cells": 9,
        "known_curse_contacts": 0,
    }
    assert random.getstate() == python_rng
    assert torch.equal(torch.random.get_rng_state(), torch_rng)
    assert state == before
    state["autospire"]["choices"].reverse()
    state["autospire"]["legal_actions"].reverse()
    assert choose_crystal_action(state) == (prefix, trace)


def test_hidden_item_and_spoofed_visible_reward_fields_cannot_change_the_choice():
    state = grid_state()
    original = choose_crystal_action(state)
    state["hidden_items"] = {"best_reward": [10, 10]}
    for choice in state["autospire"]["choices"]:
        choice["hidden_item"] = {"model": "secret", "rarity": "rare"}
        choice["stats"]["visible_curse"] = "not-visible-and-not-a-valid-number"
        choice["stats"]["visible_relic"] = "1"
        choice["stats"]["secret_layout"] = [choice["index"] // 2]
    assert choose_crystal_action(state) == original


def test_small_tool_avoids_known_curse_contact_even_when_big_covers_more():
    hidden = {(5, 5), (6, 5)}
    state = grid_state(hidden, curses={(5, 4), (6, 4)})
    _, trace = choose_crystal_action(state)
    assert trace["tool"] == "small" and (trace["x"], trace["y"]) == (5, 5)
    assert trace["reason"] == "avoid_known_curse"
    assert trace["known_curse_contacts"] == 0 and trace["expected_new_cells"] == 1


@pytest.mark.parametrize("kind", ["gold", "card", "potion", "relic"])
def test_visible_reward_neighbors_take_priority_over_more_exploration(kind):
    hidden = {(5, 5)} | {(x, y) for x in range(1, 4) for y in range(1, 4)}
    _, trace = choose_crystal_action(grid_state(hidden, rewards={(5, 4): kind}))
    assert (trace["x"], trace["y"], trace["tool"]) == (5, 5, "small")
    assert trace["reason"] == "follow_visible_reward" and trace["expected_new_cells"] == 1


def test_distant_reward_without_an_edge_to_new_fog_does_not_attract_action():
    hidden = {(3, 3)} | {(x, y) for x in range(7, 10) for y in range(7, 10)}
    # The only new cell near this reward is (3,3), two cells away.
    # A reward elsewhere in the revealed region is not a local uncovering clue.
    _, trace = choose_crystal_action(grid_state(hidden, rewards={(1, 1): "relic"}))
    assert (trace["x"], trace["y"]) == (8, 8)
    assert trace["reason"] == "explore_hidden_cells"


def test_legal_action_list_is_authoritative_and_empty_list_is_an_error():
    state = grid_state(legal={(10, 10, "small")})
    _, trace = choose_crystal_action(state)
    assert (trace["x"], trace["y"], trace["tool"]) == (10, 10, "small")
    state["autospire"]["legal_actions"] = []
    with pytest.raises(ProtocolError, match="no legal"):
        choose_crystal_action(state)


def test_reveal_count_is_observed_before_completion_and_unknown_after_grid_disappears():
    before = grid_state()
    after = grid_state(
        {(x, y) for x in range(11) for y in range(11)} - {(5, 5), (5, 6)}, remaining=5
    )
    assert count_revealed(before, after) == 2
    terminal = copy.deepcopy(after)
    terminal["autospire"]["state"]["decision"] = "reward_screen"
    terminal["autospire"]["choices"] = []
    assert count_revealed(after, terminal) is None
    with pytest.raises(ProtocolError, match="fog unexpectedly returned"):
        count_revealed(after, before)


def test_detection_uses_authoritative_phase_and_grid_context():
    state = grid_state()
    state["decision"] = "shop"
    assert is_crystal_decision(state)
    state["autospire"]["state"]["decision"] = "shop"
    assert not is_crystal_decision(state)
    with pytest.raises(ProtocolError, match="not a crystal"):
        choose_crystal_action(state)


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("grid_width", "12", "dimensions"),
        ("grid_x", "11", "coordinates"),
        ("hidden", "2", "0 or 1"),
        ("hidden", True, "exact"),
        ("divinations_remaining", "0", "budget"),
        ("grid_y", "1.5", "exact"),
    ],
)
def test_malformed_grid_numeric_values_raise_protocol_errors(key, value, match):
    state = grid_state()
    for choice in state["autospire"]["choices"][:2]:
        choice["stats"][key] = value
    with pytest.raises(ProtocolError, match=match):
        choose_crystal_action(state)


def test_missing_grid_and_disagreeing_tools_are_rejected():
    state = grid_state()
    state["autospire"]["choices"].pop()
    with pytest.raises(ProtocolError, match="both tools"):
        choose_crystal_action(state)
    state = grid_state()
    state["autospire"]["choices"][0]["stats"]["divinations_remaining"] = "5"
    with pytest.raises(ProtocolError, match="budget"):
        choose_crystal_action(state)
    state = grid_state()
    state["autospire"]["choices"][0]["stats"]["hidden"] = "0"
    state["autospire"]["choices"][0]["enabled"] = False
    with pytest.raises(ProtocolError, match="disagree"):
        choose_crystal_action(state)

"""Native crystal sphere decisions and reward continuation, using visible cells only."""

import json
import os
from pathlib import Path

import pytest

from game.actions import ActionSpace
from game.engine import EngineClient, EngineError
from game.observation import ObservationAdapter

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured"
    ),
]

BASE_STATS = {"grid_x", "grid_y", "grid_width", "grid_height", "divinations_remaining", "hidden"}


def start_sphere(client, seed, branch):
    client.request({"cmd": "start_run", "character": "Defect", "seed": seed, "ascension": 0})
    client.request({"cmd": "set_player", "gold": 1000})
    state = client.request({"cmd": "enter_room", "type": "event", "event": "CRYSTAL_SPHERE"})
    option = next(c for c in state["autospire"]["choices"] if c["kind"].endswith("." + branch))
    return client.submit(
        ("choose_option", option["ref"]), revision=ActionSpace.from_response(state).revision
    )


def cells(state):
    return {
        (int(c["stats"]["grid_x"]), int(c["stats"]["grid_y"])): c
        for c in state["autospire"]["choices"]
        if c["kind"] == "crystal_sphere_big"
    }


def visible_choice(state, *, tool="crystal_sphere_big"):
    grid = cells(state)

    def score(choice):
        x, y = int(choice["stats"]["grid_x"]), int(choice["stats"]["grid_y"])
        adjacent = [
            grid[(x + dx, y + dy)]["stats"]
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (x + dx, y + dy) in grid
        ]
        # Test control chooses only from the same visible fields offered to the model.
        return (
            sum(int(s.get("visible_card", "0")) for s in adjacent),
            sum(int(s["hidden"]) for s in adjacent),
        )

    return max(
        (c for c in state["autospire"]["choices"] if c["kind"] == tool and c["enabled"]), key=score
    )


def assert_visible_contract(state, remaining):
    assert state["decision"] == "event_choice" and state["minigame"] == "crystal_sphere"
    choices = state["autospire"]["choices"]
    assert len(choices) == 242
    assert len({c["ref"] for c in choices}) == 242
    assert {c["kind"] for c in choices} == {"crystal_sphere_small", "crystal_sphere_big"}
    assert {c["context"] for c in choices} == {"EVENT.CRYSTAL_SPHERE:minigame"}
    for c in choices:
        assert c["stats"]["divinations_remaining"] == str(remaining)
        assert c["enabled"] == (c["stats"]["hidden"] == "1")
        assert c["index"] == 2 * (11 * int(c["stats"]["grid_y"]) + int(c["stats"]["grid_x"])) + (
            c["kind"] == "crystal_sphere_big"
        )
        if c["stats"]["hidden"] == "1":
            assert set(c["stats"]) == BASE_STATS, "hidden cell leaked item data"
    by_ref = {choice['ref']: choice for choice in choices}
    for action in state['autospire']['legal_actions']:
        choice = by_ref[action['tokens'][1]]
        assert action['parameters'] == [
            {'role': 'choice', 'ref': choice['ref']},
            {'role': 'tool', 'value': 'small' if choice['kind'].endswith('small') else 'big'},
            {'role': 'x', 'value': int(choice['stats']['grid_x'])},
            {'role': 'y', 'value': int(choice['stats']['grid_y'])},
        ]
    assert len(ObservationAdapter(game_build="24724944", ascension=0).encode(state).entities) < 4096


def finish_rewards(client, state):
    card_selections = 0
    for _ in range(40):
        if state["decision"] == "map_select":
            return state, card_selections
        space = ActionSpace.from_response(state)
        if state["decision"] == "card_reward":
            card_selections += 1
        preferred = (
            "select_card_reward",
            "take_reward",
            "leave_rewards",
            "choose_option",
            "leave_room",
        )
        action = next((a for name in preferred for a in space.commands if a[0] == name), None)
        assert action is not None, state
        state = client.submit(action, revision=space.revision)
    pytest.fail("native crystal sphere rewards did not resume the event and return to map")


@pytest.mark.parametrize("seed", ["rl-eval-42-1", "crystal-cards"])
@pytest.mark.parametrize("branch,divinations", [("UNCOVER_FUTURE", 3), ("PAYMENT_PLAN", 6)])
def test_native_sphere_decisions_decrease_budget_then_resume_rewards_and_map(
    seed, branch, divinations
):
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        state = start_sphere(client, seed, branch)
        if branch == "PAYMENT_PLAN":
            assert sum(c["kind"] == "CARD.DEBT" for c in state["autospire"]["cards"]) == 1
            assert state["player"]["gold"] == 1000
        else:
            assert 900 < state["player"]["gold"] < 950
        catalog = client.request({"cmd": "autospire_catalog"})
        # Catalog commands don't produce a game decision; retain the current one.
        client.current = state
        for remaining in range(divinations, 0, -1):
            assert_visible_contract(state, remaining)
            for c in state["autospire"]["choices"]:
                assert c["kind"] in catalog["categories"]["choice:kind"]
                assert set(c["stats"]) <= set(catalog["categories"]["attribute:kind"])
            old = cells(state)
            choice = visible_choice(state)
            x, y = int(choice["stats"]["grid_x"]), int(choice["stats"]["grid_y"])
            state = client.submit(
                ("choose_option", choice["ref"]), revision=ActionSpace.from_response(state).revision
            )
            if remaining > 1:
                new = cells(state)
                assert {
                    k
                    for k, c in old.items()
                    if c["stats"]["hidden"] == "1" and new[k]["stats"]["hidden"] == "0"
                } == {
                    (x + dx, y + dy)
                    for dx in (-1, 0, 1)
                    for dy in (-1, 0, 1)
                    if (x + dx, y + dy) in old and old[(x + dx, y + dy)]["stats"]["hidden"] == "1"
                }
        assert state["decision"] in {"reward_screen", "map_select"}
        state, card_selections = finish_rewards(client, state)
        if seed == "crystal-cards" and branch == "PAYMENT_PLAN":
            assert card_selections >= 2, (
                "fixture must exercise multiple nested card reward continuations"
            )
        assert state["decision"] == "map_select"
        assert not any("Exception" in line for line in client.stderr)


def test_sphere_small_tool_clears_one_cell_and_native_boundary_rejects_invalid_indices():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        state = start_sphere(client, "crystal-invalid", "UNCOVER_FUTURE")
        choice = visible_choice(state, tool="crystal_sphere_small")
        old = cells(state)
        for index in (
            -1,
            242,
            next(c["index"] for c in state["autospire"]["choices"] if not c["enabled"]),
        ):
            # Bypass Python's legal-action validation to exercise the C# boundary.
            command = {"cmd": "action", "action": "choose_option", "args": {"option_index": index}}
            client._process.stdin.write(json.dumps(command) + "\n")
            client._process.stdin.flush()
            with pytest.raises(EngineError, match="Invalid crystal sphere|already uncovered"):
                client._receive()
        state = client.submit(
            ("choose_option", choice["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert_visible_contract(state, 2)
        new = cells(state)
        assert {
            k for k in old if old[k]["stats"]["hidden"] == "1" and new[k]["stats"]["hidden"] == "0"
        } == {(int(choice["stats"]["grid_x"]), int(choice["stats"]["grid_y"]))}

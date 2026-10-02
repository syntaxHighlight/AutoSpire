import os
from pathlib import Path

import pytest

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ProtocolError


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_shop_potion_purchase_becomes_available_after_freeing_a_slot():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-probe-01",
                "ascension": 0,
            }
        )
        client.request({"cmd": "action", "action": "choose_option", "args": {"option_index": 0}})
        client.request({"cmd": "set_player", "gold": 1000, "potions": ["FIRE_POTION"] * 3})
        state = client.request({"cmd": "enter_room", "type": "shop"})
        space = ActionSpace.from_response(state)
        assert not any(p[0] == "buy_potion" for p in space.commands)
        assert not any(p[0] == "use_potion" for p in space.commands)
        discard = next(p for p in space.commands if p[0] == "discard_potion")
        state = client.submit(discard, revision=space.revision)
        space = ActionSpace.from_response(state)
        purchase = next(p for p in space.commands if p[0] == "buy_potion")
        before_gold = state["player"]["gold"]
        price = next(c["price"] for c in state["autospire"]["choices"] if c["ref"] == purchase[1])
        state = client.submit(purchase, revision=space.revision)
        assert len(state["autospire"]["potions"]) == 3
        assert before_gold - state["player"]["gold"] == price


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_real_engine_card_potions_end_turn_and_new_prompt():
    # Potion injection creates a controlled test scenario, never a policy operation.
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-probe-01",
                "ascension": 0,
            }
        )
        state = client.request(
            {"cmd": "action", "action": "choose_option", "args": {"option_index": 0}}
        )
        client.request(
            {"cmd": "set_player", "potions": ["FIRE_POTION", "BLOCK_POTION", "ATTACK_POTION"]}
        )
        node = state["choices"][0]
        state = client.request(
            {
                "cmd": "action",
                "action": "select_map_node",
                "args": {"col": node["col"], "row": node["row"]},
            }
        )
        assert state["decision"] == "combat_play"

        space = ActionSpace.from_response(state)
        defend = next(
            c
            for c in state["autospire"]["cards"]
            if c["zone"] == "hand" and c["kind"] == "CARD.DEFEND_IRONCLAD"
        )
        old_revision = space.revision
        state = client.submit(("play_card", defend["ref"]), revision=space.revision)
        assert state["player"]["block"] == 5
        assert state["energy"] == 2
        with pytest.raises(ProtocolError, match="stale"):
            client.submit(("end_turn",), revision=old_revision)

        space = ActionSpace.from_response(state)
        fire = next(p for p in state["autospire"]["potions"] if p["kind"] == "POTION.FIRE_POTION")
        target = state["autospire"]["enemies"][0]
        enemies_before = len(state["enemies"])
        state = client.submit(("use_potion", fire["ref"], target["ref"]), revision=space.revision)
        assert len(state["enemies"]) == enemies_before - 1
        assert all(p["ref"] != fire["ref"] for p in state["autospire"]["potions"])

        space = ActionSpace.from_response(state)
        block = next(p for p in state["autospire"]["potions"] if p["kind"] == "POTION.BLOCK_POTION")
        block_before = state["player"]["block"]
        state = client.submit(("use_potion", block["ref"]), revision=space.revision)
        assert state["player"]["block"] > block_before

        space = ActionSpace.from_response(state)
        old_round = state["round"]
        state = client.submit(("end_turn",), revision=space.revision)
        assert state["round"] == old_round + 1

        space = ActionSpace.from_response(state)
        attack = next(
            p for p in state["autospire"]["potions"] if p["kind"] == "POTION.ATTACK_POTION"
        )
        state = client.submit(("use_potion", attack["ref"]), revision=space.revision)
        assert state["decision"] in {"card_reward", "card_select"}
        with pytest.raises(ProtocolError):
            client.submit(("end_turn",), revision=state["autospire"]["revision"])


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_winged_boots_allows_nonadjacent_next_row_node():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-probe-01",
                "ascension": 0,
            }
        )
        state = client.request(
            {"cmd": "action", "action": "choose_option", "args": {"option_index": 0}}
        )
        space = ActionSpace.from_response(state)
        client.submit(next(iter(space.commands)), revision=space.revision)
        # Controlled exit from the first room isolates route legality without playing a full fight.
        client.request({"cmd": "set_player", "relics": ["WINGED_BOOTS"]})
        state = client.request({"cmd": "enter_room", "type": "rest"})
        choice = next(c for c in state["autospire"]["choices"] if c["kind"] == "HEAL")
        space = ActionSpace.from_response(state)
        state = client.submit(("choose_option", choice["ref"]), revision=space.revision)
        if state["decision"] == "rest_site":
            state = client.request({"cmd": "action", "action": "leave_room", "args": {}})
        assert state["decision"] == "map_select"
        nodes = state["autospire"]["map"]
        current = next(n for n in nodes if n["current"])
        next_row = {n["ref"] for n in nodes if n["row"] == current["row"] + 1}
        space = ActionSpace.from_response(state)
        assert set(space.options(("select_map_node",))) == next_row
        nonadjacent = next(ref for ref in next_row if ref not in current["children"])
        state = client.submit(("select_map_node", nonadjacent), revision=space.revision)
        assert any(n["ref"] == nonadjacent and n["current"] for n in state["autospire"]["map"])


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_map_query_preserves_decision_and_raw_actions_require_legal_state():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"])) as client:
        with pytest.raises(ProtocolError, match="no current decision"):
            client.request({"cmd": "action", "action": "end_turn", "args": {}})
        state = client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-probe-01",
                "ascension": 0,
            }
        )
        space = ActionSpace.from_response(state)
        client.request({"cmd": "get_map"})
        assert client.current is state
        with pytest.raises(ProtocolError, match="illegal decision command"):
            client.request({"cmd": "action", "action": "end_turn", "args": {}})
        result = client.submit(next(iter(space.commands)), revision=space.revision)
        assert result["decision"] == "map_select"


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_unplayable_card_cost_remains_distinct_from_zero():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {"cmd": "start_run", "character": "Ironclad", "seed": "cost-review", "ascension": 0}
        )
        client.request({"cmd": "set_player", "deck": ["WOUND", "ANGER"]})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        cards = {c["kind"]: c for c in state["autospire"]["cards"] if c["zone"] == "hand"}
        assert cards["CARD.WOUND"]["cost"] is None
        assert cards["CARD.WOUND"]["cost_kind"] == "unplayable"
        assert cards["CARD.ANGER"]["cost"] == 0
        assert cards["CARD.ANGER"]["cost_kind"] == "fixed"

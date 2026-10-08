import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ProtocolError


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_forced_draw_pile_selection_retains_native_choice_evidence():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Necrobinder",
                "seed": "forced-cleanse",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "set_player", "deck": ["CLEANSE"] * 6})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        remaining = next(c for c in state["autospire"]["cards"] if c["zone"] == "draw")
        space = ActionSpace.from_response(state)
        state = client.submit(
            next(p for p in space.commands if p[0] == "play_card"), revision=space.revision
        )
        assert state["decision"] == "combat_play"
        assert state["replay_evidence"]["selections"] == [
            [{"ref": remaining["ref"], "kind": "CARD.CLEANSE", "upgrade": 0, "zone": "draw"}]
        ]
        assert (
            next(c for c in state["autospire"]["cards"] if c["ref"] == remaining["ref"])["zone"]
            == "exhaust"
        )


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_start_turn_exhaust_prompt_is_not_treated_as_a_stuck_turn():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "turn-selection"})
        client.request({"cmd": "set_player", "deck": ["TYRANNY"] * 10})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        space = ActionSpace.from_response(state)
        state = client.submit(
            next(p for p in space.commands if p[0] == "play_card"), revision=space.revision
        )
        state = client.submit(("end_turn",), revision=ActionSpace.from_response(state).revision)
        assert state["decision"] == "card_select"
        assert state["round"] == 2
        space = ActionSpace.from_response(state)
        assert space.selection is not None
        assert space.selection.cancelable is False
        selected = next(iter(space.selection.candidates))
        state = client.submit(("select_cards", selected, "finish"), revision=space.revision)
        assert state["decision"] == "combat_play"
        assert state["round"] == 2
        assert not any("cancelling and retrying" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_smith_can_cancel_even_with_only_one_candidate_then_rest():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "smith-cancel"})
        client.request({"cmd": "set_player", "hp": 20, "deck": ["STRIKE_IRONCLAD"]})
        state = client.request({"cmd": "enter_room", "type": "rest"})
        smith = next(c for c in state["autospire"]["choices"] if c["kind"].lower() == "smith")
        state = client.submit(
            ("choose_option", smith["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "card_select"
        assert state["autospire"]["prompt"]["cancelable"] is True
        state = client.submit(
            ("select_cards", "finish"), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "rest_site"
        assert state["player"]["hp"] == 20
        assert all(c["upgrade"] == 0 for c in state["autospire"]["cards"] if c["zone"] == "deck")
        heal = next(c for c in state["autospire"]["choices"] if c["kind"].lower() == "heal")
        state = client.submit(
            ("choose_option", heal["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["player"]["hp"] == 44


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_between_act_heal_runs_once_at_the_ancient_event():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Necrobinder",
                "ascension": 10,
                "seed": "autospire-ancient-heal",
            }
        )
        client.request(
            {
                "cmd": "set_player",
                "hp": 1000,
                "max_hp": 1000,
                "deck": ["BLUDGEON"] * 5,
                "relics": [],
            }
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "WATERFALL_GIANT_BOSS"}
        )
        for _ in range(150):
            if state["decision"] == "reward_screen":
                break
            space = ActionSpace.from_response(state)
            action = next((p for p in space.commands if p[0] == "play_card"), ("end_turn",))
            state = client.submit(action, revision=space.revision)
        assert state["decision"] == "reward_screen"
        state = client.request({"cmd": "set_player", "hp": 14, "max_hp": 66})
        state = client.submit(
            ("leave_rewards",), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "map_select"
        assert state["player"]["hp"] == 14
        space = ActionSpace.from_response(state)
        state = client.submit(
            next(p for p in space.commands if p[0] == "select_map_node"), revision=space.revision
        )
        assert state["decision"] == "event_choice"
        # The original engine truncates 80% of 52 missing HP to 41.
        assert state["player"]["hp"] == 55


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("first_act, name", [(None, "Overgrowth"), ("UNDERDOCKS", "Underdocks")])
def test_run_initialization_selects_recorded_first_act(first_act, name):
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"])) as client:
        command = {"cmd": "start_run", "character": "Ironclad", "seed": "underdocks-regression"}
        if first_act is not None:
            command["first_act"] = first_act
        state = client.request(command)
        assert state["context"]["act"] == 1
        assert state["context"]["act_name"] == name
        assert "replay_evidence" not in state


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_native_potion_prices_consume_normal_shops_rng():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {"cmd": "start_run", "character": "Ironclad", "seed": "autospire-price-regression"}
        )
        state = client.request({"cmd": "enter_room", "type": "shop"})
        offers = [
            (c["kind"], c["price"])
            for c in state["autospire"]["choices"]
            if c["action"] == "buy_potion"
        ]
        assert offers == [
            ("POTION.ENERGY_POTION", 50),
            ("POTION.BLOOD_POTION", 51),
            ("POTION.SPEED_POTION", 52),
        ]


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_opt_in_replay_evidence_identifies_native_duplicate_generations():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-generation-history",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "set_player", "deck": ["BLADE_DANCE"] * 5})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        assert state["replay_evidence"]["generated_cards"] == []
        drawn = state["replay_evidence"]["drawn_cards"]
        opening_hand = [c for c in state["autospire"]["cards"] if c["zone"] == "hand"]
        assert drawn == [
            {"ref": c["ref"], "kind": c["kind"], "turn_start": True} for c in opening_hand
        ]
        opening = state["replay_evidence"]["opening_draw_order"]
        assert [c["ref"] for c in opening] == [c["ref"] for c in opening_hand]
        assert all(c["kind"] == "CARD.BLADE_DANCE" and c["upgrade"] == 0 for c in opening)
        space = ActionSpace.from_response(state)
        after = client.submit(
            next(p for p in space.commands if p[0] == "play_card"), revision=space.revision
        )
        generated = after["replay_evidence"]["generated_cards"]
        shivs = [
            c
            for c in after["autospire"]["cards"]
            if c["zone"] == "hand" and c["kind"] == "CARD.SHIV"
        ]
        assert len(shivs) == 3
        assert generated == [{"ref": c["ref"], "kind": c["kind"]} for c in shivs]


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


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_high_ascension_requires_both_final_act_bosses():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {"cmd": "start_run", "character": "Ironclad", "ascension": 10, "seed": "second-boss"}
        )
        client.request(
            {"cmd": "set_player", "hp": 10000, "max_hp": 10000, "deck": ["WHIRLWIND"] * 5}
        )

        def finish_combat(state):
            for _ in range(40):
                if state["decision"] in {"map_select", "game_over"}:
                    return state
                if state["decision"] == "reward_screen":
                    return client.submit(
                        ("leave_rewards",), revision=ActionSpace.from_response(state).revision
                    )
                assert state["decision"] == "combat_play"
                state = client.request({"cmd": "set_player", "potions": ["ENERGY_POTION"] * 3})
                for _ in range(3):
                    space = ActionSpace.from_response(state)
                    action = next((p for p in space.commands if p[0] == "use_potion"), None)
                    if action is None:
                        break
                    state = client.submit(action, revision=space.revision)
                space = ActionSpace.from_response(state)
                action = next((p for p in space.commands if p[0] == "play_card"), None)
                if action is not None:
                    state = client.submit(action, revision=space.revision)
                if state["decision"] == "combat_play":
                    state = client.submit(
                        ("end_turn",), revision=ActionSpace.from_response(state).revision
                    )
            pytest.fail("boss did not finish")

        # Native debug rooms advance the first two acts without unrelated route play.
        for _ in range(2):
            state = client.request(
                {"cmd": "enter_room", "type": "combat", "encounter": "WATERFALL_GIANT_BOSS"}
            )
            state = finish_combat(state)
        assert state["context"]["act"] == 3
        # Travel along actual coordinates; replace intermediate rooms with a shop
        # so this regression exercises only the two native final boss transitions.
        for _ in range(20):
            state = client.request({"cmd": "enter_room", "type": "shop"})
            space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "leave_room"), revision=space.revision
            )
            space = ActionSpace.from_response(state)
            action = next(p for p in space.commands if p[0] == "select_map_node")
            destination = next(n for n in state["autospire"]["map"] if n["ref"] == action[1])
            state = client.submit(action, revision=space.revision)
            if destination["kind"] == "Boss":
                break
        else:
            pytest.fail("first final boss was not reached")
        state = finish_combat(state)
        assert state["decision"] == "map_select"
        space = ActionSpace.from_response(state)
        choices = [p for p in space.commands if p[0] == "select_map_node"]
        assert len(choices) == 1
        state = client.submit(choices[0], revision=space.revision)
        assert state["decision"] == "combat_play"
        state = finish_combat(state)
        assert state["decision"] == "event_choice"
        for _ in range(6):
            if state["decision"] == "game_over":
                break
            space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "choose_option"), revision=space.revision
            )
        assert state["decision"] == "game_over"
        assert state["victory"] is True


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_architect_native_victory_preserves_hp_before_cleanup():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "architect-outcome"})
        client.request({"cmd": "set_player", "hp": 45, "max_hp": 105})
        state = client.request({"cmd": "enter_room", "type": "event", "event": "THE_ARCHITECT"})
        for _ in range(6):
            if state["decision"] == "game_over":
                break
            assert state["decision"] == "event_choice"
            space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "choose_option"), revision=space.revision
            )
        assert state["decision"] == "game_over"
        assert state["victory"] is True
        assert state["player"]["hp"] == 45
        assert state["player"]["max_hp"] == 105


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize(
    "profile,character", [("typo", "Ironclad"), ("ironclad3_locked", "Silent")]
)
def test_invalid_unlock_profiles_fail_at_start(profile, character):
    from autospire.game.engine import EngineError

    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"])) as client:
        with pytest.raises(EngineError, match="[Uu]nlock profile"):
            client.request(
                {
                    "cmd": "start_run",
                    "character": character,
                    "seed": "profile-validation",
                    "unlock_profile": profile,
                }
            )

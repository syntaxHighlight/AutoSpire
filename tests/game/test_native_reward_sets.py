
import os
from decimal import Decimal
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_fake_merchant_uses_native_inventory_and_purchase():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Defect", "seed": "fake-merchant-test"})
        client.request({"cmd": "set_player", "gold": 300})
        state = client.request({"cmd": "enter_room", "type": "event", "event": "FAKE_MERCHANT"})
        assert state["decision"] == "shop"
        anchor = next(c for c in state["autospire"]["choices"] if c["kind"] == "RELIC.FAKE_ANCHOR")
        assert anchor["enabled"] and anchor["price"] == 50
        state = client.submit(
            ("buy_relic", anchor["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "shop"
        assert state["player"]["gold"] == 250
        assert any(r["kind"] == "RELIC.FAKE_ANCHOR" for r in state["autospire"]["relics"])
        assert not any(c["kind"] == "RELIC.FAKE_ANCHOR" for c in state["autospire"]["choices"])
        space = ActionSpace.from_response(state)
        state = client.submit(
            next(p for p in space.commands if p[0] == "leave_room"), revision=space.revision
        )
        assert state["decision"] == "map_select"
        assert not any("Exception" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_treasure_gold_precedes_its_new_gold_modifier_relic():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        state = client.request(
            {"cmd": "start_run", "character": "Defect", "seed": "treasure-order-179",
             "replay_evidence": True}
        )
        assert state["player"]["gold"] == 99
        state = client.request({"cmd": "enter_room", "type": "treasure"})
        assert any(r["kind"] == "RELIC.BOWLER_HAT" for r in state["autospire"]["relics"])
        # This seed's native DoNormalRewards returns 51. Bowler Hat is awarded
        # after the gold, so it must not increase this receipt to 63.
        assert state["player"]["gold"] == 150
        receipt = state["replay_evidence"]["treasure_receipt"]
        assert receipt["offered"] == receipt["awarded"] == ["RELIC.BOWLER_HAT"]
        assert receipt["phases"] == ["generated", "normal_rewards_completed",
                                     "extra_rewards_completed", "relics_obtained"]
        # A second chest must open a fresh picking session and grant only once.
        before = len(state["autospire"]["relics"])
        state = client.request({"cmd": "enter_room", "type": "treasure"})
        assert state["decision"] == "map_select"
        assert len(state["autospire"]["relics"]) == before + 1
        receipt = state["replay_evidence"]["treasure_receipt"]
        assert receipt["offered"] == receipt["awarded"]
        assert not any("Exception" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_empty_treasure_completes_without_inventing_a_relic():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Defect", "seed": "empty-treasure",
                        "replay_evidence": True})
        state = client.request({"cmd": "autospire_debug_obtain_relic", "relic": "SILVER_CRUCIBLE"})
        before = len(state["autospire"]["relics"])
        state = client.request({"cmd": "enter_room", "type": "treasure"})
        assert state["decision"] == "map_select"
        assert len(state["autospire"]["relics"]) == before
        receipt = state["replay_evidence"]["treasure_receipt"]
        assert receipt["offered"] == receipt["awarded"] == []
        assert receipt["phases"] == ["generated", "normal_rewards_completed",
                                     "extra_rewards_completed"]
        state = client.request({"cmd": "enter_room", "type": "treasure"})
        assert state["decision"] == "map_select"
        assert len(state["autospire"]["relics"]) == before + 1


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_combat_rewards_advance_native_lasting_candy_counter():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Regent",
                "seed": "candy-regression",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "autospire_debug_obtain_relic", "relic": "LASTING_CANDY"})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        for fight, expected_cards in enumerate([3, 4]):
            for _ in range(20):
                if state["decision"] != "combat_play":
                    break
                state = client.request({"cmd": "set_player", "potions": ["FIRE_POTION"] * 3})
                space = ActionSpace.from_response(state)
                state = client.submit(
                    next(p for p in space.commands if p[0] == "use_potion"),
                    revision=space.revision,
                )
            assert state["decision"] == "reward_screen"
            offers = state["replay_evidence"]["reward_offers"]
            assert len(offers) == 1
            assert len(offers[0]["cards"]) == expected_cards
            if fight == 0:
                candy = next(
                    r for r in state["autospire"]["relics"] if r["kind"] == "RELIC.LASTING_CANDY"
                )
                assert candy["counter"] == 1
                state = client.submit(
                    ("leave_rewards",), revision=ActionSpace.from_response(state).revision
                )
                space = ActionSpace.from_response(state)
                state = client.submit(
                    next(p for p in space.commands if p[0] == "select_map_node"),
                    revision=space.revision,
                )
        assert not any("Exception" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("relic", ["NEOWS_BONES", "KALEIDOSCOPE"])
def test_native_reward_set_waits_for_explicit_choices_and_resumes(relic):
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "native-rewards-test",
                "ascension": 0,
            }
        )
        state = client.request({"cmd": "autospire_debug_obtain_relic", "relic": relic})
        assert state["decision"] == "reward_screen", state
        rewards = state["autospire"]["rewards"]
        assert len(rewards) >= 2
        space = ActionSpace.from_response(state)
        if relic == "NEOWS_BONES":
            assert not any(p[0] in ("leave_rewards", "skip_reward") for p in space.commands)
        initial = {r["ref"] for r in rewards}
        taken = set()
        for _ in range(30):
            space = ActionSpace.from_response(state)
            if state["decision"] == "reward_screen":
                prefix = next(p for p in space.commands if p[0] == "take_reward")
                taken.add(prefix[1])
            elif state["decision"] == "card_reward":
                prefix = next(p for p in space.commands if p[0] == "select_card_reward")
            elif state["decision"] == "card_select":
                prefix = (
                    "select_cards",
                    *list(space.selection.candidates)[: space.selection.minimum],
                    "finish",
                )
            else:
                break
            state = client.submit(prefix, revision=space.revision)
        assert state["decision"] == "event_choice", state
        assert initial <= taken
        assert not any("Exception" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_nested_native_rewards_restore_parent_and_skip_only_child():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "native-nested-17"})
        state = client.request({"cmd": "autospire_debug_obtain_relic", "relic": "NEOWS_BONES"})
        parent = state["autospire"]["rewards"]
        kaleidoscope = next(r for r in parent if r["model_id"] == "RELIC.KALEIDOSCOPE")
        other = next(r for r in parent if r is not kaleidoscope)
        state = client.submit(
            ("take_reward", kaleidoscope["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "reward_screen"
        assert all(r["kind"] == "card" for r in state["autospire"]["rewards"])
        state = client.submit(
            ("leave_rewards",), revision=ActionSpace.from_response(state).revision
        )
        assert [r["ref"] for r in state["autospire"]["rewards"]] == [other["ref"]]
        assert not any(p[0] == "leave_rewards" for p in ActionSpace.from_response(state).commands)
        state = client.submit(
            ("take_reward", other["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "card_select"
        space = ActionSpace.from_response(state)
        state = client.submit(
            (
                "select_cards",
                *list(space.selection.candidates)[: space.selection.minimum],
                "finish",
            ),
            revision=space.revision,
        )
        assert state["decision"] == "event_choice"
        assert not any("Exception" in line for line in client.stderr)












@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_jungle_maze_join_forces_keeps_native_gold_effect_without_audio_scene():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "jungle-audio"})
        state = client.request(
            {"cmd": "enter_room", "type": "event", "event": "JUNGLE_MAZE_ADVENTURE"}
        )
        choice = next(
            c for c in state["autospire"]["choices"] if c["kind"].endswith(".JOIN_FORCES")
        )
        expected_gold = state["player"]["gold"] + int(Decimal(choice["stats"]["joinforcesgold"]))
        expected_hp = state["player"]["hp"]
        state = client.submit(
            ("choose_option", choice["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["player"]["gold"] == expected_gold
        assert state["player"]["hp"] == expected_hp
        assert state["decision"] in {"event_choice", "map_select"}

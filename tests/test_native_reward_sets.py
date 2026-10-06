import os
from decimal import Decimal
from pathlib import Path

import pytest

from autospire.actions import ActionSpace
from autospire.engine import EngineClient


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
            {"cmd": "start_run", "character": "Defect", "seed": "treasure-order-179"}
        )
        assert state["player"]["gold"] == 99
        state = client.request({"cmd": "enter_room", "type": "treasure"})
        assert any(r["kind"] == "RELIC.BOWLER_HAT" for r in state["autospire"]["relics"])
        # This seed's native DoNormalRewards returns 51. Bowler Hat is awarded
        # after the gold, so it must not increase this receipt to 63.
        assert state["player"]["gold"] == 150
        assert not any("Exception" in line for line in client.stderr)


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
@pytest.mark.parametrize("corrupt_offer", [False, True])
def test_replay_matches_reward_groups_and_unlinked_acquisition(monkeypatch, corrupt_offer):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_native_rewards", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
    )
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "native-rewards-test",
                "replay_evidence": True,
            }
        )
        state = client.request({"cmd": "autospire_debug_obtain_relic", "relic": "KALEIDOSCOPE"})
        offers = state["replay_evidence"]["reward_offers"]
        assert len(offers) == 2
        events = [
            {"t": "header", "s": 0, "character": "IRONCLAD", "seed": "fixture", "ascension": 0}
        ]
        for i, offer in enumerate(offers):
            events.append(
                {
                    "t": "decision",
                    "s": i + 1,
                    "decision_id": i + 1,
                    "decision_type": "card_reward",
                    "options": [
                        {
                            "option_index": j,
                            "option_kind": "card",
                            "option_id": c["kind"].split(".", 1)[1],
                            "up": c["upgrade"],
                            "instance_id": i * 10 + j + 1,
                        }
                        for j, c in enumerate(offer["cards"])
                    ],
                }
            )
        for seq, i in [(3, 1), (5, 0)]:
            events += [
                {
                    "t": "acquire",
                    "s": seq,
                    "source": "reward" if i else "event",
                    "c": i * 10 + 1,
                    "id": offers[i]["cards"][0]["kind"].split(".", 1)[1],
                    **({"decision_id": 2, "option_index": 0} if i else {}),
                },
                {"t": "resolve", "s": seq + 1, "reward_kind": "CardReward"},
            ]
        if corrupt_offer:
            events[2]["options"][1]["option_id"] = "STRIKE_IRONCLAD"

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                return client.submit(action, revision=revision)

        monkeypatch.setattr(converter, "EngineClient", ReplayClient)
        result, samples = converter.convert(events, Path("."))
        assert samples == []
        if corrupt_offer:
            assert result["error"] == "card reward offer mismatch or ambiguity", result
            assert result["actions"] == []
        else:
            assert result["error"] == "missing terminal", result
            assert [a["action"] for a in result["actions"]] == [
                "take_reward",
                "select_card_reward",
            ] * 2
            assert client.current["decision"] == "event_choice"


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_replay_rest_opens_rewards_before_recorded_completion(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_rest_rewards", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
    )
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "native-rest-reward"})
        client.request({"cmd": "autospire_debug_obtain_relic", "relic": "TINY_MAILBOX"})
        client.request(
            {
                "cmd": "set_player",
                "hp": 50,
                "max_hp": 80,
                "potions": ["FIRE_POTION", "ATTACK_POTION", "BLOCK_POTION"],
            }
        )
        state = client.request({"cmd": "enter_room", "type": "rest"})

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                return client.submit(action, revision=revision)

        monkeypatch.setattr(converter, "EngineClient", ReplayClient)
        result, _ = converter.convert(
            [
                {
                    "t": "header",
                    "s": 0,
                    "character": "IRONCLAD",
                    "seed": "fixture",
                    "ascension": 0,
                    "potions": [
                        {"id": p} for p in ("FIRE_POTION", "ATTACK_POTION", "BLOCK_POTION")
                    ],
                },
                {"t": "decision", "s": 1, "decision_type": "rest", "decision_id": 1},
                {"t": "hp", "s": 2, "dst": "player", "src": "heal", "hp": 74, "d": 24},
                {"t": "potion_dropped", "s": 3, "id": "FIRE_POTION"},
                {"t": "potion_got", "s": 4, "id": "SPEED_POTION"},
                {"t": "resolve", "s": 5, "reward_kind": "PotionReward", "id": "SPEED_POTION"},
                {"t": "rest", "s": 6, "decision_id": 1, "option": "heal", "mimicked": False},
            ],
            Path("."),
        )
        assert result["error"] == "missing terminal", result
        assert result["checks"]["rest_before_effects"] == 1
        assert [a["action"] for a in result["actions"]] == [
            "choose_option",
            "discard_potion",
            "take_reward",
        ]
        assert client.current["player"]["hp"] == 74
        state = client.submit(
            ("leave_rewards",), revision=ActionSpace.from_response(client.current).revision
        )
        assert state["decision"] == "map_select"


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("fault", [None, "different_usage", "unverified_kind"])
def test_replay_duplicate_dexterity_potions_require_verified_equivalence(monkeypatch, fault):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_duplicate_potion", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
    )
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    kind = "WEAK_POTION" if fault == "unverified_kind" else "DEXTERITY_POTION"
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "duplicate-dex"})
        client.request({"cmd": "set_player", "potions": [kind, kind]})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        if fault == "different_usage":
            state["autospire"]["potions"][1]["usage"] = "AnyTime"

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                return client.submit(action, revision=revision)

        monkeypatch.setattr(converter, "EngineClient", ReplayClient)
        result, _ = converter.convert(
            [
                {
                    "t": "header",
                    "s": 0,
                    "character": "IRONCLAD",
                    "seed": "fixture",
                    "ascension": 0,
                    "potions": [{"id": kind}, {"id": kind}],
                },
                {"t": "potion_start", "s": 1, "id": kind},
            ],
            Path("."),
        )
        if fault:
            assert result["error"] == "ambiguous potion instance", result
            assert result["actions"] == []
        else:
            assert result["error"] == "missing terminal", result
            assert result["checks"]["equivalent_potion_use"] == 1
            assert result["actions"][0]["action_origin"] == "equivalent_potion_instance"
            assert len(client.current["autospire"]["potions"]) == 1
            assert any(
                e["kind"] == "POWER.DEXTERITY_POWER" and e["amount"] == 2
                for e in client.current["autospire"]["effects"]
            )


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("wrong_hp", [False, True])
def test_replay_restarts_neow_from_verified_entry(monkeypatch, wrong_hp):
    import copy
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_restart_neow", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
    )
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    engine = Path(os.environ["AUTOSPIRE_ENGINE"])
    with EngineClient(engine) as client:
        state = client.request(
            {"cmd": "start_run", "character": "Ironclad", "seed": "restart-neow"}
        )
    choices = [c for c in state["autospire"]["choices"] if c["enabled"]]
    old_choice, new_choice = choices[:2]
    deck = [
        {"c": i + 1, "id": c["kind"].split(".", 1)[1], "up": c["upgrade"]}
        for i, c in enumerate(c for c in state["autospire"]["cards"] if c["zone"] == "deck")
    ]
    header = {
        "t": "header",
        "s": 0,
        "floor": 0,
        "act": 1,
        "seed": "restart-neow",
        "character": "IRONCLAD",
        "ascension": 0,
        "starting_deck": deck,
        "starting_relics": [r["kind"].split(".", 1)[1] for r in state["autospire"]["relics"]],
        "potions": [],
    }
    room = {
        "t": "room",
        "s": 2,
        "floor": 1,
        "act": 1,
        "depth": 1,
        "coord": "3,0",
        "id": "NEOW",
        "kind": "event",
        "room_type": "event",
    }
    saved_deck = [{**c, "c": c["c"] + 100} for c in deck]
    events = [
        header,
        {"t": "deck", "s": 1, "floor": 0, "act": 1, "cards": deck},
        room,
        {
            "t": "outcome",
            "s": 3,
            "floor": 1,
            "act": 1,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": old_choice["kind"],
        },
        {"t": "end", "s": 4, "is_game_over": False, "terminal_reason": "left_run"},
        {**header, "s": 5, "floor": 1, "starting_deck": saved_deck},
        {
            "t": "resume",
            "s": 6,
            "floor": 1,
            "act": 1,
            "hp": state["player"]["hp"],
            "gold": state["player"]["gold"],
            "deck_size": len(deck),
        },
        {
            "t": "remap",
            "s": 7,
            "exact": True,
            "cards": [{"from": c["c"], "to": c["c"] + 100} for c in deck],
        },
        {"t": "deck", "s": 8, "floor": 1, "act": 1, "cards": saved_deck},
        {**room, "s": 9},
        {
            "t": "outcome",
            "s": 10,
            "floor": 1,
            "act": 1,
            "decision_type": "event",
            "outcome": "chosen",
            "option_id": new_choice["kind"],
        },
    ]
    endings = []

    class CaptureClient(EngineClient):
        def close(self):
            if self.current:
                endings.append(copy.deepcopy(self.current))
            super().close()

    monkeypatch.setattr(converter, "EngineClient", CaptureClient)
    if wrong_hp:
        events[6]["hp"] -= 1
    result, _ = converter.convert(events, engine)
    if wrong_hp:
        assert result["error"].startswith("player HP mismatch"), result
        assert result["actions"] == []
        return
    assert result["error"] == "missing terminal", result
    assert result["restarts"][0]["abandoned_actions"] == 1
    assert result["checks"]["restarted_room_checkpoint"] == 1
    assert [a["sequence"] for a in result["actions"]] == [10]
    assert len(endings) == 2
    old_relic = "RELIC." + old_choice["kind"].rsplit(".", 1)[1]
    new_relic = "RELIC." + new_choice["kind"].rsplit(".", 1)[1]
    first_relics = {r["kind"] for r in endings[0]["autospire"]["relics"]}
    final_relics = {r["kind"] for r in endings[1]["autospire"]["relics"]}
    assert old_relic in first_relics
    assert old_relic not in final_relics
    assert new_relic in final_relics


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_resumed_checkpoint_waits_for_recorded_room_entry(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_resume_entry", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
    )
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    engine = Path(os.environ["AUTOSPIRE_ENGINE"])

    def map_state(client):
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "resume-entry"})
        client.request({"cmd": "set_player", "potions": ["DEXTERITY_POTION"]})
        state = client.request({"cmd": "enter_room", "type": "shop"})
        space = ActionSpace.from_response(state)
        return client.submit(
            next(p for p in space.commands if p[0] == "leave_room"), revision=space.revision
        )

    with EngineClient(engine, allow_debug=True) as client:
        before = map_state(client)
        space = ActionSpace.from_response(before)
        action = next(p for p in space.commands if p[0] == "select_map_node")
        node = next(n for n in before["autospire"]["map"] if n["ref"] == action[1])
        combat = client.submit(action, revision=space.revision)
        assert combat["decision"] == "combat_play"
    with EngineClient(engine, allow_debug=True) as client:
        state = map_state(client)

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                return client.submit(action, revision=revision)

        monkeypatch.setattr(converter, "EngineClient", ReplayClient)
        header = {
            "t": "header",
            "s": 0,
            "seed": "fixture",
            "character": "IRONCLAD",
            "ascension": 0,
            "potions": [{"id": "DEXTERITY_POTION"}],
            "starting_relics": [r["kind"].split(".", 1)[1] for r in state["autospire"]["relics"]],
        }
        events = [
            header,
            {
                "t": "replay_resume",
                "s": 1,
                "room_kind": "combat",
                "header": header,
                "hp": state["player"]["hp"],
                "gold": state["player"]["gold"],
            },
            {"t": "room", "s": 2, "coord": f"{node['col']},{node['row']}"},
            {
                "t": "combat_start",
                "s": 3,
                "enemies": [
                    {
                        "cid": i,
                        "id": e["kind"].split(".", 1)[1],
                        "hp": stats["hp"],
                        "max_hp": stats["max_hp"],
                    }
                    for i, (e, stats) in enumerate(
                        zip(combat["autospire"]["enemies"], combat["enemies"])
                    )
                ],
            },
            {"t": "potion_start", "s": 4, "id": "DEXTERITY_POTION"},
        ]
        result, _ = converter._convert_segment(events, engine)
        assert result["error"] == "missing terminal", result
        assert result["checks"]["restarted_room_checkpoint"] == 1
        assert [a["action"] for a in result["actions"]] == ["select_map_node", "use_potion"]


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


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("intervening_input", [False, True])
def test_void_form_native_turn_end_is_not_submitted_twice(monkeypatch, intervening_input):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "convert_void_turn", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
    )
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    engine = Path(os.environ["AUTOSPIRE_ENGINE"])
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Regent",
                "seed": "void-turn",
                "replay_evidence": True,
            }
        )
        client.request(
            {
                "cmd": "set_player",
                "hp": 1000,
                "max_hp": 1000,
                "deck": [
                    "VOID_FORM",
                    "STRIKE_REGENT",
                    "DEFEND_REGENT",
                    "WROUGHT_IN_WAR",
                    "PROPHESIZE",
                ],
            }
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        drawn = state["replay_evidence"]["drawn_cards"]
        void_cid = next(i for i, c in enumerate(drawn) if c["kind"] == "CARD.VOID_FORM")
        events = [
            {"t": "header", "character": "REGENT", "ascension": 0, "seed": "fixture"},
            {
                "t": "combat_start",
                "enemies": [
                    {
                        "cid": i,
                        "id": e["kind"].split(".", 1)[1],
                        "hp": stats["hp"],
                        "max_hp": stats["max_hp"],
                    }
                    for i, (e, stats) in enumerate(
                        zip(state["autospire"]["enemies"], state["enemies"])
                    )
                ],
            },
            *[{"t": "draw", "c": i, "id": c["kind"].split(".", 1)[1]} for i, c in enumerate(drawn)],
            {"t": "energy", "d": -3, "energy": state["energy"] - 3},
            {"t": "play", "c": void_cid, "id": "VOID_FORM", "up": 0, "cost_paid": 3},
            {"t": "power", "id": "VOID_FORM_POWER", "n": 2, "amount": 2, "tgt": "REGENT"},
            {
                "t": "flush",
                "flushed_c": [i for i in range(len(drawn)) if i != void_cid],
                "retained_c": [],
            },
            *([{"t": "outcome", "outcome": "cancelled"}] if intervening_input else []),
            {"t": "end_turn", "side": "player"},
        ]
        events = [{**e, "s": i} for i, e in enumerate(events)]
        submitted = []

        class ReplayClient:
            def __init__(self, engine):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def request(self, command):
                return state

            def submit(self, action, *, revision):
                submitted.append(action)
                return client.submit(action, revision=revision)

        monkeypatch.setattr(converter, "EngineClient", ReplayClient)
        result, _ = converter._convert_segment(events, engine)
        assert result["error"] == (
            "native turn advance without recorded end turn"
            if intervening_input
            else "missing terminal"
        ), result
        assert [a[0] for a in submitted] == ["play_card"]
        assert client.current["round"] == state["round"] + 1
        if not intervening_input:
            assert result["checks"]["native_card_turn_end"] == 1

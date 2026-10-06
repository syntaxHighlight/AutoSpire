import os
from pathlib import Path

import pytest

from autospire.actions import ActionSpace
from autospire.engine import EngineClient


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_dense_vegetation_rest_heals_then_offers_the_native_fight(monkeypatch):
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {"cmd": "start_run", "character": "Ironclad", "seed": "headless-rest", "ascension": 0}
        )
        client.request({"cmd": "set_player", "hp": 50, "max_hp": 80})
        state = client.request({"cmd": "enter_room", "type": "event", "event": "DENSE_VEGETATION"})
        rest = next(c for c in state["autospire"]["choices"] if c["kind"].endswith(".REST"))
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "convert_rest", Path(__file__).parents[1] / "scripts/replays/convert_replays.py"
        )
        converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(converter)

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
                {"t": "header", "s": 0, "seed": "fixture", "character": "IRONCLAD", "ascension": 0},
                {
                    "t": "outcome",
                    "s": 1,
                    "outcome": "chosen",
                    "decision_type": "event",
                    "option_id": rest["kind"],
                },
                {"t": "hp", "s": 2, "dst": "player", "hp": 74},
                {"t": "rest", "s": 3, "option": "heal", "mimicked": True},
            ],
            Path(os.environ["AUTOSPIRE_ENGINE"]),
        )
        assert result["error"] == "missing terminal", result
        assert result["checks"]["native_mimicked_rest"] == 1
        assert len(result["actions"]) == 1
        state = client.current
        assert state["player"]["hp"] == 74
        fight = next(c for c in state["autospire"]["choices"] if c["kind"].endswith(".FIGHT"))
        state = client.submit(
            ("choose_option", fight["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "combat_play"
        state = client.submit(("end_turn",), revision=ActionSpace.from_response(state).revision)
        assert state["autospire"]["player_turn"] == 2
        assert sum(c["kind"] == "CARD.INFECTION" for c in state["autospire"]["cards"]) == 2
        assert not any("Exception" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_kaiser_crab_starts_combat_without_visibility_stub_failure():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {"cmd": "start_run", "character": "Ironclad", "seed": "godot-kaiser", "ascension": 10}
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "KAISER_CRAB_BOSS"}
        )
        assert state["decision"] == "combat_play"
        assert len(state["enemies"]) == 2
        assert not any("MissingMethodException" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("encounter", ["KAISER_CRAB_BOSS", "SOUL_NEXUS_ELITE", "TEST_SUBJECT_BOSS"])
def test_monster_deaths_complete_without_an_audio_manager(encounter):
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "godot-kaiser-death",
                "ascension": 0,
            }
        )
        client.request(
            {"cmd": "set_player", "hp": 10000, "max_hp": 10000, "deck": ["WHIRLWIND"] * 5}
        )
        state = client.request({"cmd": "enter_room", "type": "combat", "encounter": encounter})
        for _ in range(40):
            state = client.request({"cmd": "set_player", "potions": ["ENERGY_POTION"] * 3})
            for _ in range(3):
                space = ActionSpace.from_response(state)
                state = client.submit(
                    next(a for a in space.commands if a[0] == "use_potion"), revision=space.revision
                )
            space = ActionSpace.from_response(state)
            action = next((a for a in space.commands if a[0] == "play_card"), None)
            if action is not None:
                state = client.submit(action, revision=space.revision)
            assert not any("NullReferenceException" in line for line in client.stderr)
            if state["decision"] == "reward_screen":
                break
            state = client.submit(("end_turn",), revision=ActionSpace.from_response(state).revision)
        assert state["decision"] == "reward_screen"


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_phantasmal_gardener_enlarge_finishes_one_enemy_turn():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {"cmd": "start_run", "character": "Silent", "seed": "godot-gardener", "ascension": 10}
        )
        client.request({"cmd": "set_player", "hp": 1000, "max_hp": 1000})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "PHANTASMAL_GARDENERS_ELITE"}
        )
        state = client.submit(("end_turn",), revision=ActionSpace.from_response(state).revision)
        assert state["decision"] == "combat_play"
        assert state["round"] == 2
        assert state["player"]["hp"] > 950
        assert not any("MissingMethodException" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_reattach_segments_death_reaches_native_reward_screen():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {"cmd": "start_run", "character": "Ironclad", "seed": "godot-segments", "ascension": 0}
        )
        client.request(
            {"cmd": "set_player", "deck": ["WHIRLWIND"] * 5, "potions": ["ENERGY_POTION"] * 3}
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "DECIMILLIPEDE_ELITE"}
        )
        assert len(state["enemies"]) == 3
        for _ in range(3):
            space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "use_potion"), revision=space.revision
            )
        space = ActionSpace.from_response(state)
        state = client.submit(
            next(p for p in space.commands if p[0] == "play_card"), revision=space.revision
        )
        assert state["decision"] == "reward_screen", "all segments died but combat did not finish"
        assert not any("MissingMethodException" in line for line in client.stderr)


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
def test_crystal_sphere_reaches_a_decision_without_vector_stub_failure():
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Defect", "seed": "rl-eval-42-1"})
        state = client.request({"cmd": "enter_room", "type": "event", "event": "CRYSTAL_SPHERE"})
        choice = next(c for c in state["autospire"]["choices"]
                      if c["kind"].endswith(".UNCOVER_FUTURE"))
        state = client.submit(("choose_option", choice["ref"]),
                              revision=ActionSpace.from_response(state).revision)
        assert ActionSpace.from_response(state).commands
        assert not any("MissingMethodException" in line for line in client.stderr)

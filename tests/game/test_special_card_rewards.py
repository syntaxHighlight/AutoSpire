import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.encoding.tensors import Vocabulary, collate
from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter, ProtocolError


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured")
@pytest.mark.parametrize("action", ["take_reward", "skip_reward", "leave_rewards", "replay"])
def test_special_card_reward_preserves_instance_and_native_action(action, monkeypatch):
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-reward-06",
                "ascension": 0,
            }
        )
        client.request({"cmd": "set_player", "potions": ["FIRE_POTION"] * 3})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        for _ in range(3):
            space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "use_potion"), revision=space.revision
            )
            if state["decision"] != "combat_play":
                break
        assert state["decision"] == "reward_screen"
        state = client.request(
            {
                "cmd": "autospire_debug_special_card_reward",
                "card": "STRIKE_IRONCLAD",
                "upgraded": True,
                "enchantment": "SHARP",
            }
        )
        reward = state["autospire"]["rewards"][0]
        assert reward["kind"] == "special_card"
        offered = next(c for c in state["autospire"]["cards"] if c["ref"] == reward["card"])
        assert offered["zone"] == "offer"
        assert offered["upgrade"] == 1
        assert offered["enchantment"]["kind"] == "ENCHANTMENT.SHARP"
        before = adapter.encode(state)
        assert any(
            r.source == offered["ref"] and r.kind == "offered_by" and r.target == reward["ref"]
            for r in before.relations
        )
        # A vocabulary built without any special reward samples still encodes this offer.
        catalog = json.loads(Path("data/catalog-24724944.json").read_text())
        vocabulary = Vocabulary.from_observations([]).with_catalog(catalog)
        collate([before], vocabulary)
        invalid = deepcopy(state)
        invalid["autospire"]["rewards"][0]["card"] = "missing"
        with pytest.raises(ProtocolError, match="special card reward instance"):
            adapter.encode(invalid)
        deck = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
        space = ActionSpace.from_response(state)
        prefix = (action,) if action == "leave_rewards" else (action, reward["ref"])
        if action == "replay":
            from autospire.replay.execution import converter as module
            from autospire.replay.execution import segment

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

            monkeypatch.setattr(segment, "EngineClient", ReplayClient)
            result, _ = module.convert(
                [
                    {
                        "t": "header",
                        "s": 0,
                        "character": "IRONCLAD",
                        "ascension": 0,
                        "seed": "fixture",
                    },
                    {
                        "t": "room",
                        "s": 1,
                        "act": 1,
                        "floor": 1,
                        "kind": "combat",
                        "id": "SHRINKER_BEETLE_WEAK",
                    },
                    {
                        "t": "acquire",
                        "s": 2,
                        "act": 1,
                        "floor": 1,
                        "source": "granted",
                        "c": 1,
                        "id": "STRIKE_IRONCLAD",
                        "up": 1,
                    },
                    {"t": "resolve", "s": 3, "act": 1, "floor": 1,
                     "reward_kind": "SpecialCardReward"},
                ],
                Path(os.environ["AUTOSPIRE_ENGINE"]),
            )
            assert result["error"] == "missing terminal", result
            assert result["checks"]["special_card_reward"] == 1
            assert [a["action"] for a in result["actions"]] == ["take_reward"]
            after = client.current
        else:
            after = client.submit(prefix, revision=space.revision)
        adapter.encode(after)
        assert after["decision"] == ("map_select" if action == "leave_rewards" else "reward_screen")
        assert not after["autospire"].get("rewards")
        after_deck = [c for c in after["autospire"]["cards"] if c["zone"] == "deck"]
        if action in ("take_reward", "replay"):
            assert len(after_deck) == len(deck) + 1
            received = next(c for c in after_deck if c["ref"] == offered["ref"])
            assert received == {**offered, "zone": "deck"}
        else:
            assert after_deck == deck
        if action != "leave_rewards":
            space = ActionSpace.from_response(after)
            with pytest.raises(ProtocolError):
                space.command(prefix, revision=space.revision)
            assert (
                client.submit(("leave_rewards",), revision=space.revision)["decision"]
                == "map_select"
            )

import copy
import json
from pathlib import Path

import mlx.core as mx
import pytest

from encoding.mlx_fields import EntityFieldEncoder
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, ProtocolError


def steps():
    return json.loads((Path(__file__).parents[2] / "fixtures/protocol/noncombat.json").read_text())["steps"]


def test_native_shop_purchases_charge_displayed_price_and_removal_is_used_once() -> None:
    for step in steps():
        before, after, action = step["before"], step["after"], step["action"]
        if action[0].startswith("buy_"):
            choice = next(c for c in before["autospire"]["choices"] if c["ref"] == action[1])
            assert before["player"]["gold"] - after["player"]["gold"] == choice["price"]
        if step["scenario"] == "shop" and action[0] == "select_cards":
            selected = action[1]
            assert selected not in {c["ref"] for c in after["autospire"]["cards"]}
            assert not any(p[0] == "remove_card" for p in ActionSpace.from_response(after).commands)
        if step["scenario"] == "empty_wallet":
            assert before["player"]["gold"] == 0
            assert not any(
                p[0].startswith("buy_") for p in ActionSpace.from_response(before).commands
            )


def test_smith_and_event_transform_resume_after_native_selection_effects_finish() -> None:
    for step in steps():
        before, after, action = step["before"], step["after"], step["action"]
        if action[0] != "select_cards":
            continue
        assert after["decision"] in {"map_select", "shop"}
        if step["scenario"] == "smith":
            original = next(c for c in before["autospire"]["cards"] if c["ref"] == action[1])
            upgraded = next(c for c in after["autospire"]["cards"] if c["ref"] == action[1])
            assert upgraded["upgrade"] == original["upgrade"] + 1
        if step["scenario"] == "morphic_grove":
            assert len(action[1:-1]) == 2
            assert not set(action[1:-1]) & {c["ref"] for c in after["autospire"]["cards"]}
            assert after["player"]["gold"] == 0


def test_visible_options_encode_and_hidden_raw_event_fields_have_no_effect() -> None:
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    states = [step["before"] for step in steps()]
    observations = [adapter.encode(state) for state in states]
    vocabulary = Vocabulary.from_observations(observations)
    encoder = EntityFieldEncoder(vocabulary)
    assert all(bool(mx.all(mx.isfinite(encoder(observation.entities)))) for observation in observations)
    event = next(s for s in states if s["decision"] == "event_choice")
    altered = copy.deepcopy(event)
    altered["future_outcome"] = {"rng": 999, "reward": "secret"}
    altered["options"][0]["vars"] = {"HiddenReward": 123}
    assert adapter.encode(altered) == adapter.encode(event)
    illegal = copy.deepcopy(event)
    ref = illegal["autospire"]["legal_actions"][0]["tokens"][1]
    next(c for c in illegal["autospire"]["choices"] if c["ref"] == ref)["enabled"] = False
    with pytest.raises(ProtocolError, match="disabled"):
        ActionSpace.from_response(illegal)
    altered["decision"] = "unknown_critical_phase"
    with pytest.raises(ProtocolError, match="unsupported decision"):
        adapter.encode(altered)

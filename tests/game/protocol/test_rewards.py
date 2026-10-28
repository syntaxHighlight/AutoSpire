import json
from copy import deepcopy
from pathlib import Path

import mlx.core as mx
import pytest

from encoding.mlx_fields import EntityFieldEncoder
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, ProtocolError


def test_native_reward_choices_preserve_full_slot_and_nested_pickup_semantics() -> None:
    fixture = json.loads((Path(__file__).parents[2] / "fixtures/protocol/reward-screen.json").read_text())
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    observations = []
    for step in fixture["steps"]:
        before, after = step["before"], step["after"]
        space = ActionSpace.from_response(before)
        command = space.command(tuple(step["action"]), revision=space.revision)
        space.validate_command(command)
        observations.extend([adapter.encode(before), adapter.encode(after)])
    first = fixture["steps"][0]["before"]
    potion = next(r for r in first["autospire"]["rewards"] if r["kind"] == "potion")
    assert potion["enabled"] is False
    space = ActionSpace.from_response(first)
    with pytest.raises(ProtocolError):
        space.command(("take_reward", potion["ref"]), revision=space.revision)
    invalid = deepcopy(first)
    invalid["autospire"]["legal_actions"].append(
        {
            "tokens": ["take_reward", potion["ref"]],
            "command": {
                "cmd": "action",
                "action": "take_reward",
                "args": {"reward_index": potion["index"]},
            },
        }
    )
    with pytest.raises(ProtocolError, match="disabled reward"):
        ActionSpace.from_response(invalid)
    discard = next(s for s in fixture["steps"] if s["action"][0] == "discard_potion")
    assert next(r for r in discard["after"]["autospire"]["rewards"] if r["kind"] == "potion")[
        "enabled"
    ]
    skip = next(s for s in fixture["steps"] if s["action"][0] == "skip_reward")
    assert not any(r["kind"] == "RELIC.ANCHOR" for r in skip["after"]["autospire"]["relics"])
    bundle = next(s for s in fixture["steps"] if s["action"][0] == "select_bundle")
    assert bundle["after"]["decision"] == "reward_screen"
    assert all(r["kind"] != "relic" for r in bundle["after"]["autospire"]["rewards"])
    assert fixture["steps"][-1]["after"]["decision"] == "map_select"
    vocabulary = Vocabulary.from_observations(observations)
    encoder = EntityFieldEncoder(vocabulary)
    assert all(bool(mx.all(mx.isfinite(encoder(observation.entities)))) for observation in observations)

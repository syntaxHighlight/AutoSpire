import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter, ProtocolError
from autospire.game.wire import decision_response


def responses():
    raw = json.loads((Path(__file__).parents[1] / "fixtures/protocol/combat-extended.json").read_text())[
        "before"
    ]
    modern = deepcopy(raw)
    keys = {
        "type",
        "decision",
        "player",
        "context",
        "hand",
        "enemies",
        "energy",
        "max_energy",
        "round",
        "victory",
        "can_skip",
    }
    modern["autospire"]["schema"] = "autospire-observation-v2"
    modern["autospire"]["state"] = {k: deepcopy(v) for k, v in raw.items() if k in keys}
    return raw, modern


def test_authoritative_snapshot_preserves_encoding_and_actions_without_cli_fields():
    legacy, modern = responses()
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    # CLI output can be absent, stale or contradictory without changing the policy input.
    modern = {"autospire": modern["autospire"], "decision": "game_over", "hand": []}
    assert adapter.encode(modern) == adapter.encode(legacy)
    assert ActionSpace.from_response(modern).commands == ActionSpace.from_response(legacy).commands
    assert decision_response(modern)["decision"] == "combat_play"
    assert decision_response(decision_response(modern)) == decision_response(modern)
    modern["autospire"]["state"]["player"]["hp"] -= 1
    assert adapter.encode(modern) != adapter.encode(legacy)


def test_modern_response_never_falls_back_to_cli_state():
    _, modern = responses()
    del modern["autospire"]["state"]
    with pytest.raises(ProtocolError, match="snapshot"):
        decision_response(modern)
    with pytest.raises(ProtocolError, match="snapshot"):
        ActionSpace.from_response(modern)

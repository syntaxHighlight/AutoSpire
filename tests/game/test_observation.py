import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.game.observation import CombatAdapter, ProtocolError


def sample():
    return json.loads((Path(__file__).parents[1] / "fixtures/protocol/combat-extended.json").read_text())


def test_real_instances_survive_play_and_hidden_order_does_not_change_observation():
    fixture = sample()
    adapter = CombatAdapter(game_build="24724944", ascension=0)
    before = adapter.encode(fixture["before"])
    after = adapter.encode(fixture["after"])
    played = next(
        e
        for e in before.entities
        if e.categories.get("zone") == "hand" and e.numbers["position"].value == 0
    )
    moved = next(e for e in after.entities if e.ref == played.ref)
    assert moved.categories["zone"] == "discard"
    reordered = deepcopy(fixture["before"])
    reordered["autospire"]["cards"].reverse()
    reordered["secret_rng"] = 123456
    reordered["seed"] = "hidden"
    assert adapter.encode(reordered) == before
    assert len({e.ref for e in before.entities}) == len(before.entities)


def test_adapter_refuses_missing_extension_and_stale_versions():
    fixture = sample()["before"]
    del fixture["autospire"]
    with pytest.raises(ProtocolError, match="extension"):
        CombatAdapter(game_build="24724944", ascension=0).encode(fixture)
    with pytest.raises(ProtocolError, match="build"):
        CombatAdapter(game_build="future", ascension=0)


def test_identical_card_kinds_keep_distinct_instance_costs():
    raw = sample()["before"]
    cards = [c for c in raw["autospire"]["cards"] if c["zone"] == "hand"]
    assert cards[0]["kind"] == cards[1]["kind"]
    cards[1]["cost"] = 0
    raw["hand"][1]["cost"] = 0
    observation = CombatAdapter(game_build="24724944", ascension=0).encode(raw)
    first = next(e for e in observation.entities if e.ref == cards[0]["ref"])
    second = next(e for e in observation.entities if e.ref == cards[1]["ref"])
    assert first.categories["kind"] == second.categories["kind"]
    assert first.ref != second.ref
    assert first.numbers["cost"].value == 1
    assert second.numbers["cost"].value == 0

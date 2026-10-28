import json
from pathlib import Path

import pytest

from encoding.arrays import ArraySceneInput
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import CombatAdapter, ProtocolError


def samples():
    return json.loads((Path(__file__).parents[2] / "fixtures/protocol/characters.json").read_text())[
        "characters"
    ]


@pytest.mark.parametrize("role", ["Ironclad", "Silent", "Defect", "Regent", "Necrobinder"])
def test_character_resources_and_visible_effects_reach_array_input(role: str) -> None:
    raw = samples()[role]["before"]
    observation = CombatAdapter(game_build="24724944", ascension=10).encode(raw)
    refs = {e.ref for e in observation.entities}
    for collection in ("effects", "relics", "orbs", "pets"):
        for entity in raw["autospire"][collection] or []:
            assert entity["ref"] in refs
    player = next(e for e in observation.entities if e.ref == "player")
    if role == "Regent":
        assert player.numbers["stars"].value == raw["autospire"]["stars"]
    if role == "Defect":
        assert player.numbers["orb_slots"].value == raw["autospire"]["orb_slots"]
    vocabulary = Vocabulary.from_observations([observation])
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(observation), vocabulary)
    assert len(arrays.references) == len(observation.entities)


def test_changed_effect_amount_changes_numeric_input_and_keeps_owner_reference() -> None:
    raw = samples()["Necrobinder"]["before"]
    effect = raw["autospire"]["effects"][0]
    before = CombatAdapter(game_build="24724944", ascension=10).encode(raw)
    effect["amount"] += 1
    after = CombatAdapter(game_build="24724944", ascension=10).encode(raw)
    a = next(e for e in before.entities if e.ref == effect["ref"])
    b = next(e for e in after.entities if e.ref == effect["ref"])
    assert b.numbers["amount"].value == a.numbers["amount"].value + 1
    assert any(r.source == effect["ref"] and r.target == effect["owner"] for r in after.relations)


def test_real_neutralize_adds_visible_enemy_effect() -> None:
    rows = samples()["Silent"]
    adapter = CombatAdapter(game_build="24724944", ascension=10)
    before = adapter.encode(rows["before"])
    after = adapter.encode(rows["after"])
    assert not any(e.categories.get("kind") == "POWER.WEAK_POWER" for e in before.entities)
    weak = next(e for e in after.entities if e.categories.get("kind") == "POWER.WEAK_POWER")
    assert weak.numbers["amount"].value == 1
    enemy_refs = {e.ref for e in after.entities if e.entity_type == "enemy"}
    assert any(r.source == weak.ref and r.target in enemy_refs for r in after.relations)
    expired = adapter.encode(rows["after_turn"])
    assert not any(e.ref == weak.ref for e in expired.entities)


def test_card_attachment_contract_and_incomplete_mechanisms_fail_closed() -> None:
    # Synthetic attachment on a real observation tests the encoding contract only.
    raw = samples()["Ironclad"]["before"]
    card = next(c for c in raw["autospire"]["cards"] if c["zone"] == "hand")
    card["enchantment"] = {"ref": "test-attachment", "kind": "ENCHANTMENT.SHARP", "amount": 3}
    adapter = CombatAdapter(game_build="24724944", ascension=10)
    observation = adapter.encode(raw)
    effect = next(e for e in observation.entities if e.ref == "test-attachment")
    assert effect.numbers["amount"].value == 3
    assert any(r.source == effect.ref and r.target == card["ref"] for r in observation.relations)
    del raw["autospire"]["effects"]
    with pytest.raises(ProtocolError, match="incomplete"):
        adapter.encode(raw)

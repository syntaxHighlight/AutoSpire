import json
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from encoding.scene_input import (
    BLOCK_ORDER,
    SCENE_TYPES,
    BlockStatus,
    SceneInput,
    SceneInputAdapter,
    collate_scene_inputs,
)
from game.observation import Entity, Number, ObservationAdapter, ProtocolError, Relation

FIXTURES = Path(__file__).parents[1] / "fixtures/protocol"


def snapshots(value: object) -> Iterator[dict[str, object]]:
    if isinstance(value, dict):
        if value.get("type") == "decision" and "autospire" in value:
            yield value
        else:
            for child in value.values():
                yield from snapshots(child)
    elif isinstance(value, list):
        for child in value:
            yield from snapshots(child)


def observation():
    raw = json.loads((FIXTURES / "combat-extended.json").read_text())["before"]
    return ObservationAdapter(game_build="24724944", ascension=0).encode(raw)


def test_all_supported_fixture_phases_preserve_entities_relations_and_cache():
    seen = set()
    count = 0
    for path in sorted(FIXTURES.glob("*.json")):
        # Legacy command-only fixture is not supported by the current adapter.
        if path.name == "combat-actions.json":
            continue
        for raw in snapshots(json.loads(path.read_text())):
            source = ObservationAdapter(game_build="24724944", ascension=0).encode(raw)
            scene = SceneInputAdapter().encode(source)
            assert tuple(b.kind for b in scene.blocks) == BLOCK_ORDER
            assert {e.ref: e for e in scene.all_entities} == {e.ref: e for e in source.entities}
            assert len(scene.all_entities) == len(source.entities)
            assert scene.relations == source.relations
            assert {r.entity.ref for r in scene.map_block.records} == {
                e.ref for e in source.entities if e.entity_type == "map_node"
            }
            assert all(r.entity.entity_type != "map_node" for r in scene.records)
            cached = json.loads(json.dumps(scene.to_dict()))
            assert SceneInput.from_dict(cached) == scene
            seen.add(scene.scene_type)
            count += 1
    assert seen == set(SCENE_TYPES)
    assert count >= 60


def test_nested_attributes_keep_source_and_exact_decimal():
    source = observation()
    power = Entity("test-power", "power", {}, {})
    attributes = tuple(
        Entity(f"test-{kind}", "attribute", {"kind": "damage", "source": kind},
               {"amount": Number(Decimal("123456789.123456789"))})
        for kind in ("instance", "preview")
    )
    source = replace(source, entities=(*source.entities, power, *attributes),
                     relations=(*source.relations, Relation(power.ref, "effect_of", "player"),
                                *(Relation(e.ref, "attribute_of", power.ref) for e in attributes)))
    scene = SceneInputAdapter().encode(source)
    tree = next(r for r in scene.block("player").records[0].attachments if r.entity.ref == power.ref)
    assert [a.entity.categories["source"] for a in tree.attachments] == ["instance", "preview"]
    assert tree.attachments[0].entity.numbers["amount"].value == Decimal("123456789.123456789")
    assert SceneInput.from_dict(json.loads(json.dumps(scene.to_dict()))) == scene


def test_nested_selection_keeps_combat_blocks_and_distinguishes_empty():
    source = observation()
    source = replace(source, entities=tuple(
        replace(e, categories={**e.categories, "phase": "card_select"})
        if e.entity_type == "context" else e for e in source.entities
    ) + (Entity("selection", "prompt", {}, {}),))
    scene = SceneInputAdapter().encode(source)
    assert scene.block("enemy").status == BlockStatus.PRESENT
    assert scene.block("prompt").status == BlockStatus.PRESENT
    assert scene.block("choice").status == BlockStatus.NOT_APPLICABLE
    empty = replace(source, entities=tuple(e for e in source.entities if e.entity_type != "orb"),
                    relations=tuple(edge for edge in source.relations
                                    if edge.source not in {e.ref for e in source.entities if e.entity_type == "orb"}))
    assert SceneInputAdapter().encode(empty).block("orb").status == BlockStatus.EMPTY


@pytest.mark.parametrize("case", ["orphan", "multiple", "cycle", "wrong_kind"])
def test_ambiguous_or_invalid_attachment_ownership_rejected(case):
    source = observation()
    extra = (Entity("a", "attribute", {}, {}), Entity("b", "attribute", {}, {}))
    edges = {
        "orphan": (Relation("b", "attribute_of", "player"),),
        "multiple": (Relation("a", "attribute_of", "player"), Relation("a", "attribute_of", "context"),
                     Relation("b", "attribute_of", "player")),
        "cycle": (Relation("a", "attribute_of", "b"), Relation("b", "attribute_of", "a")),
        "wrong_kind": (Relation("a", "intent_of", "player"), Relation("b", "attribute_of", "player")),
    }[case]
    with pytest.raises(ProtocolError, match="owner|cycle"):
        SceneInputAdapter().encode(replace(source, entities=(*source.entities, *extra),
                                          relations=(*source.relations, *edges)))


def test_large_collection_is_not_truncated_and_batch_refs_are_qualified():
    source = observation()
    cards = tuple(Entity(f"extra-{i}", "card", {"zone": "deck"}, {}) for i in range(300))
    scene = SceneInputAdapter().encode(replace(source, entities=(*source.entities, *cards)))
    assert len(scene.block("card").records) >= 300
    batch = collate_scene_inputs([scene, scene])
    assert batch.record_offsets == (0, len(scene.records), 2 * len(scene.records))
    assert (0, "extra-299") in batch.record_refs and (1, "extra-299") in batch.record_refs


@pytest.mark.parametrize("change", ["scene_type", "block_status", "ownership"])
def test_cached_scene_metadata_and_ownership_must_match_canonical_grouping(change: str) -> None:
    cache = SceneInputAdapter().encode(observation()).to_dict()
    if change == "scene_type":
        cache["scene_type"] = "shop"
    elif change == "block_status":
        cache["blocks"][0]["status"] = "empty"
    else:
        edge = next(edge for edge in cache["relations"] if edge["kind"] == "attribute_of")
        edge["target"] = "context" if edge["target"] != "context" else "player"
    with pytest.raises(ProtocolError, match="canonical"):
        SceneInput.from_dict(cache)


@pytest.mark.parametrize("value", [None, [], {"schema": "wrong"},
                                   {"schema": "autospire-scene-input-v1", "blocks": None}])
def test_malformed_cache_rejected(value):
    with pytest.raises(ProtocolError):
        SceneInput.from_dict(value)


def test_absent_map_is_unknown_and_nonownership_attachment_relations_survive():
    source = observation()
    map_refs = {e.ref for e in source.entities if e.entity_type == "map_node"}
    source = replace(source, entities=tuple(e for e in source.entities if e.ref not in map_refs),
                     relations=tuple(e for e in source.relations
                                     if e.source not in map_refs and e.target not in map_refs))
    child = next(e for e in source.entities if e.entity_type == "attribute")
    extra = Relation(child.ref, "visible_in", "context")
    scene = SceneInputAdapter().encode(replace(source, relations=(*source.relations, extra)))
    assert scene.map_block.status == BlockStatus.UNKNOWN
    assert extra in scene.relations

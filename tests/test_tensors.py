import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from autospire.observation import CombatAdapter, ProtocolError
from autospire.tensors import EntityEncoder, Vocabulary, collate


def test_mixed_length_batch_encodes_entities_with_relations_and_backpropagates():
    fixture = json.loads((Path(__file__).parent / "fixtures/combat-extended.json").read_text())
    adapter = CombatAdapter(game_build="24724944", ascension=0)
    observations = [adapter.encode(fixture[k]) for k in ("before", "after")]
    vocab = Vocabulary.from_observations(observations)
    batch = collate(observations, vocab)
    encoder = EntityEncoder(vocab, dimension=32)
    vectors = encoder(batch)
    assert vectors.shape == (2, max(len(o.entities) for o in observations), 32)
    assert torch.isfinite(vectors).all()
    assert torch.count_nonzero(vectors[~batch.mask]) == 0
    assert batch.mask.sum(dim=1).tolist() == [len(o.entities) for o in observations]
    assert batch.relations.shape[1] == 4  # batch, source, relation kind, target
    vectors.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters() if p.grad is not None)
    with pytest.raises(ProtocolError, match="limit"):
        collate(observations, vocab, max_entities=1)


def test_entity_reordering_is_equivariant_and_unknown_categories_fail_closed():
    fixture = json.loads((Path(__file__).parent / "fixtures/combat-extended.json").read_text())
    original = CombatAdapter(game_build="24724944", ascension=0).encode(fixture["before"])
    vocabulary = Vocabulary.from_observations([original])
    reordered = replace(original, entities=tuple(reversed(original.entities)))
    encoder = EntityEncoder(vocabulary, dimension=32).eval()
    a = encoder(collate([original], vocabulary))
    b = encoder(collate([reordered], vocabulary))
    torch.testing.assert_close(a, b.flip(1))
    entity = original.entities[0]
    categories = dict(entity.categories)
    categories[next(iter(categories))] = "UNSUPPORTED_NEW_VALUE"
    unsupported = replace(
        original, entities=(replace(entity, categories=categories), *original.entities[1:])
    )
    with pytest.raises(ProtocolError, match="unknown category"):
        collate([unsupported], vocabulary)


def test_nested_relation_vectors_preserve_attribute_binding_and_multiplicity():
    from autospire.observation import Entity, Number, Observation, Relation

    torch.manual_seed(29)
    # Equal candidate shapes; only nested observable attributes differ.
    entities = (
        Entity("left", "bundle", {}, {"size": Number(1)}),
        Entity("right", "bundle", {}, {"size": Number(1)}),
        Entity("a", "bundle", {}, {"size": Number(1)}),
        Entity("b", "bundle", {}, {"size": Number(1)}),
        Entity(
            "a_damage", "attribute", {"kind": "damage", "source": "instance"}, {"amount": Number(5)}
        ),
        Entity(
            "a_block", "attribute", {"kind": "block", "source": "instance"}, {"amount": Number(50)}
        ),
        Entity(
            "b_damage",
            "attribute",
            {"kind": "damage", "source": "instance"},
            {"amount": Number(50)},
        ),
        Entity(
            "b_block", "attribute", {"kind": "block", "source": "instance"}, {"amount": Number(5)}
        ),
    )
    edges = (
        Relation("a", "member_of", "left"),
        Relation("b", "member_of", "right"),
        Relation("a_damage", "attribute_of", "a"),
        Relation("a_block", "attribute_of", "a"),
        Relation("b_damage", "attribute_of", "b"),
        Relation("b_block", "attribute_of", "b"),
    )
    original = Observation("24724944", "autospire-v1", entities, edges)
    swapped = replace(
        original,
        relations=tuple(
            replace(r, target={"a": "b", "b": "a"}.get(r.target, r.target)) for r in edges
        ),
    )
    duplicated = replace(original, relations=(*edges, edges[2]))
    vocabulary = Vocabulary.from_observations([original])
    encoder = EntityEncoder(vocabulary, dimension=32).eval()
    vectors = encoder(collate([original, swapped, duplicated], vocabulary))
    assert not torch.allclose(vectors[0, 0], vectors[0, 1], atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(vectors[0, 0], vectors[1, 1])
    torch.testing.assert_close(vectors[0, 1], vectors[1, 0])
    assert not torch.allclose(vectors[0, 0], vectors[2, 0])


@pytest.mark.parametrize(
    "entity_type,field,value",
    [("card", "retain_this_turn", "true"), ("context", "boss", "VANTOM_BOSS")],
)
def test_catalog_covers_legal_values_absent_from_training(entity_type, field, value):
    fixture = json.loads((Path(__file__).parent / "fixtures/combat-extended.json").read_text())
    original = CombatAdapter(game_build="24724944", ascension=0).encode(fixture["before"])
    original = replace(
        original,
        entities=(next(e for e in original.entities if e.entity_type == entity_type),),
        relations=(),
    )
    catalog = json.loads((Path(__file__).parents[1] / "data/catalog-24724944.json").read_text())
    vocabulary = Vocabulary.from_observations([original]).with_catalog(catalog)
    entity = next(e for e in original.entities if e.entity_type == entity_type)
    unseen = replace(entity, categories={**entity.categories, field: value})
    observation = replace(
        original, entities=tuple(unseen if e.ref == entity.ref else e for e in original.entities)
    )
    collate([observation], vocabulary)

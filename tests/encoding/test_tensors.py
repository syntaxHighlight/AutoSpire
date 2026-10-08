import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from autospire.encoding.tensors import EntityEncoder, Vocabulary, collate
from autospire.game.observation import CombatAdapter, ProtocolError


def test_mixed_length_batch_encodes_entities_with_relations_and_backpropagates():
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/protocol/combat-extended.json").read_text())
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


def test_player_ratios_reach_entity_projection_without_changing_observation_fields():
    from autospire.game.observation import Entity, Number, Observation

    player = Entity("player", "player", {"kind": "CHARACTER.IRONCLAD"}, {
        "hp": Number(40), "max_hp": Number(80), "block": Number(0), "gold": Number(100),
        "energy": Number(2), "max_energy": Number(3), "stars": Number(0),
        "orb_slots": Number(0), "player_turn": Number(1),
    })
    obs = Observation("24724944", "autospire-v1", (player,), ())
    vocab = Vocabulary.from_observations([obs])
    encoder = EntityEncoder(vocab, dimension=32)
    inputs = []
    handle = encoder.projections["player"].register_forward_pre_hook(
        lambda module, args: inputs.append(args[0].detach())
    )
    try:
        vectors = encoder(collate([obs], vocab))
    finally:
        handle.remove()
    torch.testing.assert_close(inputs[0][0, -4:], torch.tensor([.5, 1., 2/3, 1.]))
    assert vectors.shape == (1, 1, 32)


def test_entity_reordering_is_equivariant_and_unknown_categories_fail_closed():
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/protocol/combat-extended.json").read_text())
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
    from autospire.game.observation import Entity, Number, Observation, Relation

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
    isolated = encoder(collate([replace(original, relations=())], vocabulary))
    # Attributes have no incoming edges, so propagation must leave them unchanged.
    torch.testing.assert_close(vectors[0, 4:], isolated[0, 4:])


@pytest.mark.parametrize(
    "entity_type,field,value",
    [("card", "retain_this_turn", "true"), ("context", "boss", "VANTOM_BOSS")],
)
def test_catalog_covers_legal_values_absent_from_training(entity_type, field, value):
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/protocol/combat-extended.json").read_text())
    original = CombatAdapter(game_build="24724944", ascension=0).encode(fixture["before"])
    original = replace(
        original,
        entities=(next(e for e in original.entities if e.entity_type == entity_type),),
        relations=(),
    )
    catalog = json.loads((Path(__file__).parents[2] / "data/catalog-24724944.json").read_text())
    vocabulary = Vocabulary.from_observations([original]).with_catalog(catalog)
    entity = next(e for e in original.entities if e.entity_type == entity_type)
    unseen = replace(entity, categories={**entity.categories, field: value})
    observation = replace(
        original, entities=tuple(unseen if e.ref == entity.ref else e for e in original.entities)
    )
    collate([observation], vocabulary)


@pytest.mark.parametrize(
    "identity", ["RELIC.PRECISE_SCISSORS", "DARV.pages.INITIAL.options.EMPTY_CAGE"]
)
def test_identity_learned_as_choice_transfers_to_prompt(identity):
    from autospire.game.observation import Entity, Number, Observation

    choice = Observation(
        "24724944",
        "autospire-v1",
        (
            Entity(
                "choice",
                "choice",
                {"kind": identity, "action": "choose_option", "context": "event_choice"},
                {"enabled": Number(1), "price": Number(0)},
            ),
        ),
        (),
    )
    prompt = Observation(
        "24724944",
        "autospire-v1",
        (
            Entity(
                "prompt",
                "prompt",
                {"kind": "card_select", "source": identity},
                {"min_select": Number(1), "max_select": Number(1), "cancelable": Number(0)},
            ),
        ),
        (),
    )
    vocabulary = Vocabulary.from_observations([choice])
    choice_batch, prompt_batch = collate([choice], vocabulary), collate([prompt], vocabulary)
    assert (
        choice_batch.groups["choice"].categories[0, 0]
        == prompt_batch.groups["prompt"].categories[0, 1]
    )
    encoder = EntityEncoder(vocabulary, dimension=16)
    shared = encoder.category_embeddings["identity"]
    optimizer = torch.optim.SGD(shared.parameters(), lr=0.1)
    before = encoder(prompt_batch).detach().clone()
    encoder(choice_batch).square().sum().backward()
    optimizer.step()
    assert not torch.allclose(before, encoder(prompt_batch))
    assert "choice:kind" not in encoder.category_embeddings
    assert "prompt:source" not in encoder.category_embeddings
    assert identity not in vocabulary.categories.get("card:kind", ())


def test_role_local_labels_are_not_shared_and_all_unknowns_are_reported():
    from autospire.game.observation import Entity, Observation

    vocabulary = Vocabulary({"choice:kind": ("unknown",), "prompt:source": ("unknown",)}, ())
    assert (
        vocabulary.category_indices["choice:kind"]["unknown"]
        != vocabulary.category_indices["prompt:source"]["unknown"]
    )
    obs = Observation(
        "24724944",
        "autospire-v1",
        (
            Entity(
                "choice",
                "choice",
                {"kind": "missing", "context": "missing_page"},
                {},
            ),
        ),
        (),
    )
    assert vocabulary.missing_categories(obs) == (
        ("choice:context", "missing_page"),
        ("choice:kind", "missing"),
    )


def test_static_catalog_covers_event_declarations_without_demonstrations():
    catalog = json.loads((Path(__file__).parents[2] / "data/catalog-24724944.json").read_text())
    vocabulary = Vocabulary.from_observations([]).with_catalog(catalog)
    expected = {
        "prompt:source": [
            "RELIC.PRECISE_SCISSORS",
            "RELIC.PRECARIOUS_SHEARS",
            "PAEL.pages.INITIAL.options.PAELS_TOOTH",
        ],
        "choice:kind": [
            "DARV.pages.INITIAL.options.EMPTY_CAGE",
            "TANX.pages.INITIAL.options.TRI_BOOMERANG",
            "ROUND_TEA_PARTY.pages.PICK_FIGHT.options.CONTINUE_FIGHT",
        ],
        "choice:context": ["EVENT.BATTLEWORN_DUMMY:BATTLEWORN_DUMMY.pages.INITIAL.description"],
        "attribute:kind": ["foulpotions", "setting1hp", "setting2hp", "setting3hp"],
    }
    for field, values in expected.items():
        assert set(values) <= set(vocabulary.categories[field])

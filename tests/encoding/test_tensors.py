import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.tensors import EntityEncoder, Vocabulary, collate
from game.observation import CombatAdapter, ProtocolError


def test_mixed_length_batch_projects_fields_and_backpropagates():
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
    from game.observation import Entity, Number, Observation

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
    from game.observation import Entity, Number, Observation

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
    from game.observation import Entity, Observation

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


def test_hand_preview_attributes_encode_without_preview_demonstrations() -> None:
    fixture = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/combat-extended.json').read_text())
    raw = fixture['before']
    adapter = CombatAdapter(game_build='24724944', ascension=0)
    for card in raw['hand']:
        card['stats'] = {}
    training = adapter.encode(raw)
    assert not any(e.categories.get('source') == 'preview' for e in training.entities)
    vocabulary = Vocabulary.from_observations([training])
    frozen_identity = vocabulary.fingerprint()
    # The native hand view can later expose a contextual damage preview while
    # instance stats remain unchanged. Its protocol source is not a new corpus ID.
    raw['hand'][0]['stats'] = {'damage': 8}
    current = adapter.encode(raw)
    preview = next(e for e in current.entities if e.categories.get('source') == 'preview')
    assert preview.categories['kind'] == 'damage'
    assert preview.numbers['amount'].value == 8
    assert any(r.source == preview.ref and r.kind == 'attribute_of' for r in current.relations)
    encoder = EntityEncoder(vocabulary, dimension=16)
    vectors = encoder(collate([current], vocabulary))
    row = next(i for i, entity in enumerate(current.entities) if entity.ref == preview.ref)
    assert torch.isfinite(vectors[0, row]).all()
    vectors[0, row].square().sum().backward()
    gradient = encoder.category_embeddings['attribute:source'].weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient[vocabulary.category_indices['attribute:source']['preview']]) > 0
    assert vocabulary.fingerprint() == frozen_identity

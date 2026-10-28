"""Frozen vocabulary coverage and shared identity survive the MLX boundary."""

import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest

from encoding.mlx_fields import EntityFieldEncoder
from encoding.vocabulary import Vocabulary
from game.observation import CombatAdapter


@pytest.mark.parametrize(
    "entity_type,field,value",
    [("card", "retain_this_turn", "true"), ("context", "boss", "VANTOM_BOSS")],
)
def test_catalog_covers_legal_values_absent_from_training(entity_type: str, field: str, value: str) -> None:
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
    EntityFieldEncoder(vocabulary, dimension=16)(observation.entities)


@pytest.mark.parametrize(
    "identity", ["RELIC.PRECISE_SCISSORS", "DARV.pages.INITIAL.options.EMPTY_CAGE"]
)
def test_identity_learned_as_choice_transfers_to_prompt(identity: str) -> None:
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
    encoder = EntityFieldEncoder(vocabulary, dimension=16)
    encoder.freeze()
    encoder.identity.unfreeze()
    optimizer = optim.SGD(learning_rate=0.1)
    before = np.asarray(encoder(prompt.entities)).copy()
    loss, gradients = nn.value_and_grad(encoder, lambda m: mx.sum(m(choice.entities).square()))(encoder)
    optimizer.update(encoder, gradients)
    mx.eval(encoder.parameters(), optimizer.state, loss)
    assert not np.allclose(before, np.asarray(encoder(prompt.entities)))
    assert identity not in vocabulary.categories.get("card:kind", ())


def test_role_local_labels_are_not_shared_and_all_unknowns_are_reported() -> None:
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


def test_static_catalog_covers_event_declarations_without_demonstrations() -> None:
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
    encoder = EntityFieldEncoder(vocabulary, dimension=16)
    row = next(i for i, entity in enumerate(current.entities) if entity.ref == preview.ref)
    vectors = encoder(current.entities)
    assert bool(mx.all(mx.isfinite(vectors[row])))
    _, gradients = nn.value_and_grad(encoder, lambda m: mx.sum(m(current.entities)[row].square()))(encoder)
    index = vocabulary.category_indices['attribute:source']['preview']
    gradient = gradients['categories']['attribute:source']['weight'][index]
    assert bool(mx.any(gradient != 0))
    assert vocabulary.fingerprint() == frozen_identity

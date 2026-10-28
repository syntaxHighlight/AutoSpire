"""Relationships retain their game meaning without pairwise attention bias."""

import json
from dataclasses import replace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import prepare_owner_layout
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import Observation, ObservationAdapter, Relation
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_scene import QuerySceneEncoder
from tests.encoding.test_scene_input import FIXTURES, snapshots


def _with_relation(kind: str) -> Observation:
    for path in sorted(FIXTURES.glob('*.json')):
        if path.name == 'combat-actions.json':
            continue
        for raw in snapshots(json.loads(path.read_text())):
            observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
            if any(edge.kind == kind for edge in observation.relations):
                return observation
    raise AssertionError(f'missing fixture relation {kind}')


def _model(*observations: Observation) -> QuerySceneEncoder:
    mx.random.seed(47)
    return QuerySceneEncoder(Vocabulary.from_observations(list(observations)), MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=2))


def test_choice_context_edges_are_redundant_in_learned_input() -> None:
    observation = _with_relation('choice_in')
    without = replace(observation, relations=tuple(
        edge for edge in observation.relations if edge.kind != 'choice_in'))
    model = _model(observation)
    adapter = SceneInputAdapter()
    left, right = model(adapter.encode(observation)), model(adapter.encode(without))
    # Batched reductions preserve semantic redundancy within FP32 roundoff.
    np.testing.assert_allclose(np.asarray(left.objects), np.asarray(right.objects), atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(np.asarray(left.summary), np.asarray(right.summary), atol=2e-6, rtol=2e-6)


def test_active_candidate_membership_affects_object_inputs() -> None:
    observation = _with_relation('candidate_for')
    edge = next(edge for edge in observation.relations if edge.kind == 'candidate_for')
    without = replace(observation, relations=tuple(
        old for old in observation.relations if old != edge))
    model = _model(observation)
    adapter = SceneInputAdapter()
    left, right = model(adapter.encode(observation)), model(adapter.encode(without))
    index = left.references.index(edge.source)
    assert not mx.allclose(left.objects[index], right.objects[index])
    assert not mx.allclose(left.summary, right.summary)


@pytest.mark.parametrize('kind', ['offered_by', 'member_of'])
def test_content_is_folded_into_selectable_subject_and_keeps_legal_rows(kind: str) -> None:
    observation = _with_relation(kind)
    edge = next(edge for edge in observation.relations if edge.kind == kind)
    scene = SceneInputAdapter().encode(observation)
    model = _model(observation)
    arrays = ArraySceneInput.from_scene(scene, model.vocabulary)
    folded = prepare_owner_layout(arrays, model.vocabulary)
    addressed = prepare_owner_layout(arrays, model.vocabulary, referenced_refs=[edge.source])
    assert edge.source not in folded.record_references
    assert edge.target in folded.record_references
    assert edge.source in addressed.record_references
    assert folded.interaction_count < addressed.interaction_count
    # Transport arrays remain complete; folding never changes observation data.
    assert edge.source in arrays.references
    assert len(arrays.relations) == len(observation.relations)
    changed_card = next(entity for entity in observation.entities if entity.ref == edge.source)
    numbers = dict(changed_card.numbers)
    upgrade = numbers['upgrade'].value
    assert isinstance(upgrade, int)
    numbers['upgrade'] = replace(numbers['upgrade'], value=upgrade + 1)
    changed = replace(observation, entities=tuple(
        replace(entity, numbers=numbers) if entity.ref == edge.source else entity
        for entity in observation.entities))
    left, right = model(scene), model(SceneInputAdapter().encode(changed))
    index = left.references.index(edge.target)
    assert not mx.allclose(left.objects[index], right.objects[index])


def test_bundle_membership_distinguishes_equal_size_bundles() -> None:
    observation = _with_relation('member_of')
    edges = [edge for edge in observation.relations if edge.kind == 'member_of']
    left = edges[0]
    right = next(edge for edge in edges if edge.target != left.target)
    changed = replace(observation, relations=tuple(
        replace(edge, target=right.target) if edge == left else
        replace(edge, target=left.target) if edge == right else edge
        for edge in observation.relations))
    model = _model(observation)
    original = model(SceneInputAdapter().encode(observation))
    swapped = model(SceneInputAdapter().encode(changed))
    for ref in (left.target, right.target):
        index = original.references.index(ref)
        assert not mx.allclose(original.objects[index], swapped.objects[index])


def test_map_coordinates_alone_do_not_hide_changed_directed_topology() -> None:
    observation = _with_relation('map_edge')
    edge = next(edge for edge in observation.relations if edge.kind == 'map_edge')
    changed = replace(observation, relations=tuple(
        replace(old, source=edge.target, target=edge.source) if old == edge else old
        for old in observation.relations))
    model = _model(observation)
    adapter = SceneInputAdapter()
    left, right = model(adapter.encode(observation)), model(adapter.encode(changed))
    map_rows = [left.references.index(entity.ref) for entity in observation.entities
                if entity.entity_type == 'map_node']
    assert not mx.allclose(left.objects[mx.array(map_rows)], right.objects[mx.array(map_rows)])
    assert not mx.allclose(left.summary, right.summary)
    arrays = ArraySceneInput.from_scene(adapter.encode(observation), model.vocabulary)
    layout = prepare_owner_layout(arrays, model.vocabulary)
    map_edges = [old for old in observation.relations if old.kind == 'map_edge']
    entities = {entity.ref: entity for entity in observation.entities}
    assert layout.subject_relations.map_coordinates.tolist() == [
        [entities[old.target].numbers['row'].value,
         entities[old.target].numbers['col'].value]
        for old in map_edges
    ]
    assert len(layout.subject_relations.map_sources) == len(map_edges)


def test_subject_relationship_inputs_are_invariant_to_reference_renaming() -> None:
    observation = _with_relation('member_of')
    names = {entity.ref: f'opaque-{i}' for i, entity in enumerate(observation.entities)}
    renamed = replace(observation, entities=tuple(
        replace(entity, ref=names[entity.ref]) for entity in reversed(observation.entities)),
        relations=tuple(Relation(names[edge.source], edge.kind, names[edge.target])
                        for edge in reversed(observation.relations)))
    model = _model(observation)
    left = model(SceneInputAdapter().encode(observation))
    right = model(SceneInputAdapter().encode(renamed))
    order = [right.references.index(names[ref]) for ref in left.references]
    np.testing.assert_allclose(np.asarray(left.objects), np.asarray(right.objects[mx.array(order)]), rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(np.asarray(left.summary), np.asarray(right.summary), rtol=2e-5, atol=2e-6)


def test_content_aggregation_backpropagates_into_member_card_fields() -> None:
    observation = _with_relation('member_of')
    model = _model(observation)
    scene = SceneInputAdapter().encode(observation)
    _, gradients = nn.value_and_grad(model, lambda m: m(scene).summary[0].square())(model)
    assert bool(mx.any(gradients['fields']['projections']['card']['weight'] != 0))
    assert bool(mx.any(gradients['subjects']['content']['member_of']['input']['weight'] != 0))


@pytest.mark.parametrize('kind', ['offered_by', 'member_of'])
def test_folded_card_attachments_reach_the_selectable_subject(kind: str) -> None:
    observation = _with_relation(kind)
    content = next(edge for edge in observation.relations if edge.kind == kind)
    attribute = next(edge for edge in observation.relations
                     if edge.kind == 'attribute_of' and edge.target == content.source)
    entity = next(entity for entity in observation.entities if entity.ref == attribute.source)
    amount = entity.numbers['amount'].value
    assert amount is not None
    changed = replace(observation, entities=tuple(
        replace(old, numbers={**old.numbers, 'amount': replace(old.numbers['amount'],
                                                              value=amount + 7)})
        if old.ref == attribute.source else old for old in observation.entities))
    model = _model(observation)
    adapter = SceneInputAdapter()
    left, right = model(adapter.encode(observation)), model(adapter.encode(changed))
    index = left.references.index(content.target)
    assert not mx.allclose(left.objects[index], right.objects[index])

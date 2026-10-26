"""Relationships retain their game meaning without pairwise attention bias."""

import json
from dataclasses import replace

import pytest
import torch

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import prepare_owner_layout
from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from game.observation import Observation, ObservationAdapter, Relation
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


def _model(*observations: Observation) -> SceneInputEncoder:
    torch.manual_seed(47)
    return SceneInputEncoder(Vocabulary.from_observations(list(observations)), dimension=16,
                             heads=2, layers=2).eval()


def test_choice_context_edges_are_redundant_in_learned_input() -> None:
    observation = _with_relation('choice_in')
    without = replace(observation, relations=tuple(
        edge for edge in observation.relations if edge.kind != 'choice_in'))
    model = _model(observation)
    adapter = SceneInputAdapter()
    with torch.no_grad():
        left, right = model([adapter.encode(observation)]), model([adapter.encode(without)])
    torch.testing.assert_close(left.records, right.records, rtol=0, atol=0)
    torch.testing.assert_close(left.summaries, right.summaries, rtol=0, atol=0)


def test_active_candidate_membership_affects_object_inputs() -> None:
    observation = _with_relation('candidate_for')
    edge = next(edge for edge in observation.relations if edge.kind == 'candidate_for')
    without = replace(observation, relations=tuple(
        old for old in observation.relations if old != edge))
    model = _model(observation)
    adapter = SceneInputAdapter()
    with torch.no_grad():
        left, right = model([adapter.encode(observation)]), model([adapter.encode(without)])
    index = left.references[0].index(edge.source)
    assert not torch.allclose(left.records[0, index], right.records[0, index])
    assert not torch.allclose(left.summaries, right.summaries)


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
    with torch.no_grad():
        left, right = model([scene]), model([SceneInputAdapter().encode(changed)])
    index = left.references[0].index(edge.target)
    assert not torch.allclose(left.records[0, index], right.records[0, index])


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
    with torch.no_grad():
        original = model([SceneInputAdapter().encode(observation)])
        swapped = model([SceneInputAdapter().encode(changed)])
    for ref in (left.target, right.target):
        index = original.references[0].index(ref)
        assert not torch.allclose(original.records[0, index], swapped.records[0, index])


def test_map_coordinates_alone_do_not_hide_changed_directed_topology() -> None:
    observation = _with_relation('map_edge')
    edge = next(edge for edge in observation.relations if edge.kind == 'map_edge')
    changed = replace(observation, relations=tuple(
        replace(old, source=edge.target, target=edge.source) if old == edge else old
        for old in observation.relations))
    model = _model(observation)
    adapter = SceneInputAdapter()
    with torch.no_grad():
        left, right = model([adapter.encode(observation)]), model([adapter.encode(changed)])
    assert not torch.allclose(left.maps, right.maps)
    assert not torch.allclose(left.summaries, right.summaries)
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
    with torch.no_grad():
        left = model([SceneInputAdapter().encode(observation)])
        right = model([SceneInputAdapter().encode(renamed)])
    order = [right.references[0].index(names[ref]) for ref in left.references[0]]
    torch.testing.assert_close(left.records[0], right.records[0, order], rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(left.summaries, right.summaries, rtol=2e-5, atol=2e-6)


def test_content_aggregation_backpropagates_into_member_card_fields() -> None:
    observation = _with_relation('member_of')
    model = _model(observation).train()
    result = model([SceneInputAdapter().encode(observation)])
    result.summaries[..., 0].square().sum().backward()
    card_gradient = model.fields.projections['card'].get_parameter('weight').grad
    content_gradient = next(model.subject_relations.content['member_of'].parameters()).grad
    assert card_gradient is not None and card_gradient.abs().sum() > 0
    assert content_gradient is not None and content_gradient.abs().sum() > 0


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
    with torch.no_grad():
        left, right = model([adapter.encode(observation)]), model([adapter.encode(changed)])
    index = left.references[0].index(content.target)
    assert not torch.allclose(left.records[0, index], right.records[0, index])

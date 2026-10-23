"""Owner fields keep public semantics while reducing global Scene positions."""

from dataclasses import replace
from decimal import Decimal

import pytest
import torch

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import prepare_owner_layout
from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from game.observation import Entity, Number, ProtocolError, Relation
from game.wire import Availability
from tests.encoding.test_scene_encoder import observations


def test_folded_attributes_affect_owner_without_global_pointer_rows() -> None:
    torch.manual_seed(81)
    original = observations()[0]
    attribute = next(entity for entity in original.entities if entity.entity_type == 'attribute')
    changed = replace(original, entities=tuple(
        replace(entity, numbers={'amount': Number(179, Availability.KNOWN)})
        if entity.ref == attribute.ref else entity for entity in original.entities))
    model = SceneInputEncoder(Vocabulary.from_observations([original, changed]),
                              dimension=16, heads=2)
    adapter = SceneInputAdapter()
    before = model([adapter.encode(original)])
    after = model([adapter.encode(changed)])
    attributes = {entity.ref for entity in original.entities if entity.entity_type == 'attribute'}
    assert not attributes.intersection(before.attachment_references[0])
    assert not torch.allclose(before.records, after.records)
    after.summaries[..., 0].square().sum().backward()
    gradient = model.fields.projections['attribute'].weight.grad
    assert isinstance(gradient, torch.Tensor) and gradient.abs().sum() > 0


def test_legal_targets_and_cross_edges_preserve_independent_attributes() -> None:
    original = observations()[0]
    attrs = [entity for entity in original.entities if entity.entity_type == 'attribute']
    targeted, linked = attrs[:2]
    changed = replace(original, relations=(*original.relations,
                                          Relation(linked.ref, 'owned_by', 'context')))
    vocabulary = Vocabulary.from_observations([changed])
    scene = SceneInputAdapter().encode(changed)
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    layout = prepare_owner_layout(arrays, vocabulary, referenced_refs=(targeted.ref,))
    output = model.forward_arrays([arrays], layouts=[layout])
    assert targeted.ref in output.attachment_references[0]
    assert linked.ref in output.attachment_references[0]
    assert all(entity.ref not in output.attachment_references[0] for entity in attrs[2:])
    assert output.attachment_references[0] == model(
        [scene], referenced_refs=[(targeted.ref,)]).attachment_references[0]


@pytest.mark.parametrize('slots', [1, 2])
def test_owner_slots_preserve_pointers_budgets_and_saved_outputs(slots: int) -> None:
    original = observations()[0]
    vocabulary = Vocabulary.from_observations([original])
    scene = SceneInputAdapter().encode(original)
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    layout = prepare_owner_layout(arrays, vocabulary, owner_slots=slots)
    attributes = [entity for entity in original.entities if entity.entity_type == 'attribute']
    owners = {edge.target for edge in original.relations
              if edge.kind == 'attribute_of'}
    expected = len(original.entities) - len(attributes) + (len(owners) if slots == 2 else 0)
    assert layout.interaction_count == expected
    # An exact interaction budget accepts the lossless source arrays even when
    # their raw entity count is larger; extra summary slots consume capacity.
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, owner_slots=slots,
                              field_dimension=8, max_entities=expected)
    result = model.forward_arrays([arrays], layouts=[layout])
    assert result.references == (tuple(root.entity.ref for root in scene.records),)
    assert result.mask.sum().item() == len(scene.records)
    assert layout.token_owners[:len(layout.main_indices)].tolist() == list(
        range(len(layout.main_indices)))
    assert len(layout.summary_owners) == (len(owners) if slots == 2 else 0)
    restored = SceneInputEncoder(vocabulary, dimension=16, heads=2, owner_slots=slots,
                                 field_dimension=8, max_entities=expected)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored([scene]).records, result.records)
    torch.testing.assert_close(restored([scene]).summaries, result.summaries)
    limited = SceneInputEncoder(vocabulary, dimension=16, heads=2, owner_slots=slots,
                               max_entities=expected - 1)
    with pytest.raises(ProtocolError, match='resource limit'):
        limited([scene])


@pytest.mark.parametrize('change', ['source', 'availability', 'decimal', 'duplicate', 'owner'])
def test_owner_field_semantics_change_public_outputs(change: str) -> None:
    torch.manual_seed(88)
    original = observations()[0]
    attribute = next(entity for entity in original.entities if entity.entity_type == 'attribute')
    if change == 'duplicate':
        extra = replace(attribute, ref='same-kind-new-instance')
        parent = next(edge.target for edge in original.relations if edge.source == attribute.ref)
        changed = replace(original, entities=(*original.entities, extra), relations=(
            *original.relations, Relation(extra.ref, 'attribute_of', parent)))
    elif change == 'owner':
        changed = replace(original, relations=tuple(
            replace(edge, target='player') if edge.source == attribute.ref else edge
            for edge in original.relations))
    else:
        transformed = {
            'source': replace(attribute, categories={**attribute.categories, 'source': 'preview'}),
            'availability': replace(attribute, numbers={
                'amount': Number(None, Availability.UNKNOWN)}),
            'decimal': replace(attribute, numbers={
                'amount': Number(Decimal('1.2300'), Availability.KNOWN)}),
        }[change]
        changed = replace(original, entities=tuple(transformed if entity.ref == attribute.ref
                                                  else entity for entity in original.entities))
    vocabulary = Vocabulary.from_observations([original, changed])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    adapter = SceneInputAdapter()
    baseline, altered = model([adapter.encode(original)]), model([adapter.encode(changed)])
    assert not torch.allclose(baseline.records, altered.records)
    assert not torch.allclose(baseline.summaries, altered.summaries)


def test_power_intent_effect_and_direct_owner_stay_independent() -> None:
    original = observations()[0]
    attribute = next(entity for entity in original.entities if entity.entity_type == 'attribute')
    additions = (
        Entity('power', 'power', {'kind': 'POWER.Test', 'stack_type': 'counter',
                                 'power_type': 'buff'}, {'amount': Number(2, Availability.KNOWN)}),
        Entity('effect', 'card_effect', {'kind': 'ENCHANTMENT.Test', 'effect_type': 'enchantment'},
               {'amount': Number(3, Availability.KNOWN)}),
        replace(attribute, ref='power-field'),
    )
    card = next(entity.ref for entity in original.entities if entity.entity_type == 'card')
    changed = replace(original, entities=(*original.entities, *additions), relations=(
        *original.relations, Relation('power', 'effect_of', 'player'),
        Relation('effect', 'effect_of', card), Relation('power-field', 'attribute_of', 'power')))
    scene = SceneInputAdapter().encode(changed)
    vocabulary = Vocabulary.from_observations([changed])
    arrays = ArraySceneInput.from_scene(scene, vocabulary)
    layout = prepare_owner_layout(arrays, vocabulary, owner_slots=2)
    raw_field = arrays.references.index('power-field')
    field_row = layout.field_indices.tolist().index(raw_field)
    owner = int(layout.main_indices[layout.field_owners[field_row]].item())
    assert arrays.references[owner] == 'power'
    result = SceneInputEncoder(vocabulary, dimension=16, heads=2, owner_slots=2)([scene])
    assert {'power', 'effect'}.issubset(result.attachment_references[0])
    assert 'power-field' not in result.attachment_references[0]
    assert all(entity.ref in result.attachment_references[0] for entity in changed.entities
               if entity.entity_type == 'intent')


def test_invalid_owner_configuration_and_unknown_legal_refs_fail() -> None:
    original = observations()[0]
    vocabulary = Vocabulary.from_observations([original])
    for slots in (0, 3):
        with pytest.raises(ValueError, match='owner_slots'):
            SceneInputEncoder(vocabulary, owner_slots=slots)
    with pytest.raises(ValueError, match='field_dimension'):
        SceneInputEncoder(vocabulary, field_dimension=-1)
    with pytest.raises(ProtocolError, match='legal action reference'):
        SceneInputEncoder(vocabulary)([SceneInputAdapter().encode(original)],
                                        referenced_refs=[('unknown-target',)])


def test_reordered_instances_and_opaque_refs_preserve_corresponding_outputs() -> None:
    original = observations()[0]
    refs = {entity.ref: f'opaque-{index}' for index, entity in enumerate(original.entities)}
    changed = replace(original, entities=tuple(replace(entity, ref=refs[entity.ref])
                                              for entity in reversed(original.entities)),
                      relations=tuple(replace(edge, source=refs[edge.source], target=refs[edge.target])
                                      for edge in reversed(original.relations)))
    vocabulary = Vocabulary.from_observations([original])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, owner_slots=2).eval()
    adapter = SceneInputAdapter()
    with torch.no_grad():
        baseline = model([adapter.encode(original)])
        reordered = model([adapter.encode(changed)])
    positions = {ref: index for index, ref in enumerate(reordered.references[0])}
    order = [positions[refs[ref]] for ref in baseline.references[0]]
    torch.testing.assert_close(baseline.records[0], reordered.records[0, order],
                               rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(baseline.summaries, reordered.summaries, rtol=3e-5, atol=3e-6)


def test_map_attribute_legal_target_and_no_field_owner_slots() -> None:
    from tests.encoding.test_array_inputs import observation

    original = observation('map')
    attribute = next(entity for entity in observations()[0].entities
                     if entity.entity_type == 'attribute')
    node = next(entity for entity in original.entities if entity.entity_type == 'map_node')
    changed = replace(original, entities=(*original.entities, attribute), relations=(
        *original.relations, Relation(attribute.ref, 'attribute_of', node.ref)))
    vocabulary = Vocabulary.from_observations([changed])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, owner_slots=2)
    output = model([SceneInputAdapter().encode(changed)], referenced_refs=[(attribute.ref,)])
    assert output.attachment_references == ((attribute.ref,),)
    empty = replace(original, entities=tuple(entity for entity in original.entities
                                            if entity.entity_type in {'context', 'player'}),
                    relations=())
    base = ArraySceneInput.from_scene(SceneInputAdapter().encode(empty), vocabulary)
    layout = prepare_owner_layout(base, vocabulary, owner_slots=2)
    assert layout.interaction_count == 2
    assert not len(layout.summary_owners)

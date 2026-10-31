"""A real ordinary engine decision learns and generates through public boundaries."""

import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import Entity, Number, Observation, ObservationAdapter, Relation, integer
from game.wire import Availability, ProtocolError
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_model import MLXPolicy, RawDecision
from policy.mlx_session import PolicySession
from training.mlx_learning import update_bc as update


def decision() -> RawDecision:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/characters.json').read_text())['characters']['Silent']
    observation = ObservationAdapter(game_build='24724944', ascension=10).encode(raw['before'])
    space = ActionSpace.from_response(raw['before'])
    action = tuple(raw['action'])
    return RawDecision(observation, space, action)


def model_for(step: RawDecision) -> MLXPolicy:
    mx.random.seed(19)
    return MLXPolicy(Vocabulary.from_observations([step.observation]), MLXPolicyConfig(
        dimension=32, scene_heads=4, trace_dimension=64, trace_loops=1,
        flow_dimension=32, flow_heads=4, flow_layers=1, flow_steps=3))


def test_real_ordinary_bc_update_and_session_commit_a_legal_complete_action() -> None:
    step = decision()
    model = model_for(step)
    before = {name: np.array(value) for name, value in model.parameter_arrays().items()}
    optimizer = optim.AdamW(learning_rate=1e-3, bias_correction=True)
    result = update(model, [optimizer], [[(step,)]])
    assert result['updated'] and result['effective_actions'] == 1
    assert np.isfinite(result['loss']) and result['loss'] > 0
    changed = {name for name, value in model.parameter_arrays().items()
               if not np.array_equal(np.array(value), before[name])}
    assert any(name.startswith('scene.') for name in changed)
    assert any(name.startswith('trace.') for name in changed)
    assert any(name.startswith('flow.') for name in changed)
    session = PolicySession(model, seed=9)
    action, score = session.sample(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    assert bool(mx.isfinite(score))
    assert session.history_length == 1 and session.event_count == 2


def test_model_roundtrip_preserves_endpoint_scores_and_rejects_old_identity(tmp_path: Path) -> None:
    step = decision()
    model = model_for(step)
    features = model.decision_features(step.observation, step.space)
    noise = mx.zeros((len(features.layout.roles),), dtype=mx.int32)
    expected = model.flow_endpoint_logits(features, noise, mx.array(.5))
    model.save_pretrained(tmp_path)
    restored = MLXPolicy.from_pretrained(tmp_path)
    assert restored.policy_config == model.policy_config
    assert restored.policy_config.scene_repeats == 2
    actual = restored.flow_endpoint_logits(restored.decision_features(step.observation, step.space),
                                           noise, mx.array(.5))
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=1e-6, rtol=1e-6)
    config = json.loads((tmp_path / 'config.json').read_text())
    del config['config']['scene_repeats']
    (tmp_path / 'config.json').write_text(json.dumps(config))
    with pytest.raises(ProtocolError, match='model configuration'):
        MLXPolicy.from_pretrained(tmp_path)
    config['model_version'] = 'query-scene-contextual-entities-mlx-v5'
    (tmp_path / 'config.json').write_text(json.dumps(config))
    with pytest.raises(ProtocolError, match='model identity'):
        MLXPolicy.from_pretrained(tmp_path)


def test_entity_reordering_keeps_endpoint_scores_but_public_field_changes_are_visible() -> None:
    step = decision()
    model = model_for(step)
    first = model.decision_features(step.observation, step.space)
    noise = mx.zeros((len(first.layout.roles),), dtype=mx.int32)
    expected = model.flow_endpoint_logits(first, noise, mx.array(.2))
    reordered = replace(step.observation, entities=tuple(reversed(step.observation.entities)))
    actual = model.flow_endpoint_logits(model.decision_features(reordered, step.space), noise, mx.array(.2))
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=2e-5, rtol=2e-5)
    changed = replace(step.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'hp': Number(None, Availability.UNKNOWN)})
        if entity.entity_type == 'enemy' else entity for entity in step.observation.entities))
    different = model.flow_endpoint_logits(model.decision_features(changed, step.space), noise, mx.array(.2))
    finite = np.isfinite(np.array(expected))
    assert not np.allclose(np.array(different)[finite], np.array(expected)[finite], atol=1e-5, rtol=1e-5)


def test_nested_attachments_stay_local_before_final_scene_writeback() -> None:
    step = decision()
    player = next(entity.ref for entity in step.observation.entities if entity.entity_type == 'player')
    power = Entity('nested-power', 'power',
                   {'kind': 'POWER.TEST', 'stack_type': 'counter', 'power_type': 'buff'},
                   {'amount': integer(2)})
    attribute = Entity('nested-attribute', 'attribute', {'kind': 'damage', 'source': 'instance'},
                       {'amount': integer(11)})
    observation = replace(step.observation, entities=(*step.observation.entities, power, attribute),
                          relations=(*step.observation.relations,
                                     Relation(power.ref, 'effect_of', player),
                                     Relation(attribute.ref, 'attribute_of', power.ref)))
    labelled = replace(step, observation=observation)
    model = model_for(labelled)
    first = model.decision_features(observation, step.space).scene
    assert power.ref not in first.references and attribute.ref not in first.references
    changed = replace(observation, entities=tuple(
        replace(entity, numbers={'amount': integer(99)}) if entity.ref == attribute.ref else entity
        for entity in observation.entities))
    second = model.decision_features(changed, step.space).scene
    assert not np.allclose(np.array(first.objects[first.references.index(player)]),
                           np.array(second.objects[second.references.index(player)]))
    card = next(entity.ref for entity in observation.entities if entity.entity_type == 'card')

    def local_card(observed: Observation) -> mx.array:
        group = model.scene.prepare_many([SceneInputAdapter().encode(observed)],
                                          [first.references])[0]
        fields, subjects = group.inputs[:2]
        return model.scene.forward_subjects(fields, subjects)[group.references[0].index(card)]

    # The sparse attachment encoder still updates only its local subject;
    # final writeback then exposes that public context to other action objects.
    np.testing.assert_allclose(np.array(local_card(observation)), np.array(local_card(changed)),
                               atol=2e-6, rtol=2e-6)
    assert not np.allclose(np.array(first.objects[first.references.index(card)]),
                           np.array(second.objects[second.references.index(card)]), atol=2e-6, rtol=2e-6)
    without_ownership = replace(observation, relations=tuple(
        edge for edge in observation.relations if edge.kind != 'owned_by'))
    third = model.decision_features(without_ownership, step.space).scene
    np.testing.assert_allclose(np.array(first.summary), np.array(third.summary), atol=2e-6, rtol=2e-6)

"""Special commands learn and commit through the complete-action public boundary."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace, CardSelection
from game.observation import Entity, ObservationAdapter, ProtocolError, Relation, integer
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_model import MLXPolicy, RawDecision
from policy.mlx_session import PolicySession
from training.mlx_learning import update_bc as update


def selection_decision(order: str = 'unknown') -> RawDecision:
    fixture = json.loads((Path(__file__).parents[1]
                          / 'fixtures/protocol/card-selection.json').read_text())
    raw = deepcopy(fixture['before'])
    if order != 'unknown':
        raw['autospire']['prompt'].update(selection_order_schema='autospire-selection-order-v1',
                                            selection_order=order)
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    return RawDecision(observation, ActionSpace.from_response(raw), tuple(fixture['action']))


def crystal_decision() -> RawDecision:
    step = native_crystal_decision()
    potion = Entity('mixed-potion', 'potion', {'kind': 'POTION.FIRE_POTION',
                    'target_type': 'AnyEnemy', 'usage': 'Combat'}, {'position': integer(0)})
    observation = replace(step.observation, entities=(*step.observation.entities, potion))
    commands = {**step.space.commands, ('discard_potion', potion.ref):
                {'cmd': 'action', 'action': 'discard_potion', 'args': {'potion_index': 0}}}
    return RawDecision(observation, ActionSpace('mixed-crystal', commands,
                        parameters=step.space.parameters), step.action)


def native_crystal_decision() -> RawDecision:
    fixture = json.loads((Path(__file__).parents[1]
                          / 'fixtures/protocol/crystal-sphere.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(fixture['before'])
    return RawDecision(observation, ActionSpace.from_response(fixture['before']), tuple(fixture['action']))


def special_model(steps: tuple[RawDecision, ...]) -> MLXPolicy:
    mx.random.seed(31)
    return MLXPolicy(Vocabulary.from_observations([step.observation for step in steps]),
                     MLXPolicyConfig(dimension=16, scene_heads=2, trace_dimension=16,
                                     trace_loops=1, flow_dimension=16, flow_heads=2,
                                     flow_layers=1, flow_steps=2))


@pytest.mark.parametrize('order', ['ordered', 'unknown'])
def test_ordered_selection_preserves_stop_padding_roles_and_history(order: str) -> None:
    step = selection_decision(order)
    assert step.action is not None
    model = special_model((step,))
    first = model.decision_features(step.observation, step.space)
    target = first.layout.target(step.action)
    reverse = (step.action[0], *reversed(step.action[1:-1]), 'finish')
    assert target != first.layout.target(reverse)
    assert first.layout.roles[1:] == ('selected',) * (step.space.structure.maximum + 1)
    cancelled = first.layout.target(('select_cards', 'finish'))
    assert cancelled[1] != cancelled[2]  # STOP and PAD are distinct supervised states.
    memory = model.trajectory_features([(step, step)], include_last_action=True)
    changed = model.trajectory_features([(replace(step, action=reverse), step)])
    np.testing.assert_allclose(np.array(memory.decisions[0].state),
                               np.array(changed.decisions[0].state), atol=2e-5, rtol=2e-4)
    assert not np.allclose(np.array(memory.decisions[1].state),
                           np.array(changed.decisions[1].state))
    before = {name: np.array(value) for name, value in model.parameter_arrays().items()}
    result = update(model, [optim.SGD(learning_rate=1e-3)], [[(step, step)]])
    assert result['updated'] and result['effective_actions'] == 2
    assert np.isfinite(result['loss'])
    assert any(not np.array_equal(np.array(value), before[name])
               for name, value in model.parameter_arrays().items()
               if name.startswith('action_encoder.'))
    session = PolicySession(model, seed=11)
    action, score = session.sample(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    assert action[0] == 'select_cards' and action[-1] == 'finish'
    assert bool(mx.isfinite(score)) and session.event_count == 2
    with pytest.raises(ProtocolError):
        first.layout.target(('select_cards', step.action[1], step.action[1], 'finish'))


def test_crystal_coordinates_and_resources_share_flow_and_complete_history() -> None:
    step = crystal_decision()
    model = special_model((step,))
    features = model.decision_features(step.observation, step.space)
    assert {'tool', 'x', 'y'}.issubset(features.layout.roles)
    assert set(step.space.structure.references).issubset(features.scene.references)
    assert step.action is not None
    target = features.layout.target(step.action)
    potion = next(action for action in step.space.commands if action[0] == 'discard_potion')
    assert target != features.layout.target(potion)
    result = update(model, [optim.SGD(learning_rate=1e-3)], [[(step, step)]])
    assert result['updated'] and np.isfinite(result['loss'])
    session = PolicySession(model, seed=17)
    action, score = session.sample(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    assert bool(mx.isfinite(score)) and session.history_length == 1


def test_crystal_action_ir_works_without_coordinate_scene_attributes() -> None:
    fixture = json.loads((Path(__file__).parents[1]
                          / 'fixtures/protocol/crystal-sphere.json').read_text())
    raw = fixture['before']
    space = ActionSpace.from_response(raw)
    for choice in raw['autospire']['choices']:
        for field in ('grid_x', 'grid_y', 'grid_width', 'grid_height'):
            choice['stats'].pop(field)
    observed = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    step = RawDecision(observed, space, tuple(fixture['action']))
    model = special_model((step,))
    features = model.decision_features(observed, space)
    assert features.layout.crystal is not None
    assert step.action is not None
    assert features.layout.semantics(step.action).coordinates == (1, 4, 1)
    action = PolicySession(model, seed=7).act(observed, space)
    assert action in space.commands
    assert features.layout.semantics(action).coordinates is not None


def test_native_crystal_board_learns_without_losing_disabled_cells_or_public_resources() -> None:
    step = native_crystal_decision()
    model = special_model((step,))
    features = model.decision_features(step.observation, step.space)
    assert features.layout.crystal is not None
    assert len(features.layout.crystal.clicks) == len(step.space.commands)
    assert set(features.layout.crystal.clicks).issubset(features.scene.references)
    result = update(model, [optim.AdamW(learning_rate=1e-3, bias_correction=True)],
                    [[(step,)]])
    assert result['effective_actions'] == 1 and result['trace_positions'] == 1
    assert np.isfinite(result['loss']) and result['grad_norm'] > 0
    session = PolicySession(model, seed=5)
    action, score = session.sample(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    assert action[0] == 'choose_option' and bool(mx.isfinite(score))
    assert session.history_length == 1 and session.event_count == 2
    # Board resource and disabled-cell changes remain visible to the shared scene.
    owned = next(entity.ref for entity in step.observation.entities
                 if entity.entity_type == 'choice' and entity.numbers['enabled'].value == 0)
    changed = replace(step.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'enabled': integer(1)})
        if entity.ref == owned else entity for entity in step.observation.entities))
    altered = model.decision_features(changed, step.space)
    current = model.decision_features(step.observation, step.space)
    assert not np.allclose(np.array(current.scene.summary), np.array(altered.scene.summary))


def test_selection_projection_handles_empty_cancel_and_count_boundaries() -> None:
    base = selection_decision()
    candidates = dict(base.space.structure.candidates or ())
    for minimum, maximum, cancelable, selected in ((0, 0, False, {}), (2, 2, False, candidates),
                                                  (2, 3, True, candidates)):
        space = ActionSpace('selection-boundary', {}, CardSelection(selected, minimum, maximum, cancelable))
        model = special_model((base,))
        features = model.decision_features(base.observation, space)
        scores = mx.zeros((len(features.layout.roles), max(map(len, features.layout.domains))))
        action, score = features.layout.project(scores)
        command = space.command(action, revision=space.revision)
        count = len(action) - 2
        assert minimum <= count <= maximum or cancelable and count == 0
        assert bool(mx.isfinite(score)) and len(set(action[1:-1])) == count
        if maximum == 0:
            assert action == ('select_cards', 'finish')
            assert command['args']['indices'] == ''
        else:
            refs = tuple(selected)
            with pytest.raises(ProtocolError):
                features.layout.target(('select_cards', refs[0], 'finish'))
            with pytest.raises(ProtocolError):
                features.layout.target(('select_cards', *refs[:maximum + 1], 'finish'))


def test_large_selection_keeps_all_candidates_and_original_attachment_ownership() -> None:
    base = selection_decision()
    card = next(entity for entity in base.observation.entities if entity.entity_type == 'card')
    attachment = next(entity for entity in base.observation.entities if entity.entity_type == 'attribute')
    entities = list(base.observation.entities)
    relations = list(base.observation.relations)
    candidates = {}
    for index in range(160):
        ref = f'large-card-{index}'
        child = f'large-attribute-{index}'
        entities.extend((replace(card, ref=ref), replace(attachment, ref=child)))
        relations.extend((Relation(child, 'attribute_of', ref), Relation(ref, 'candidate_for', 'prompt')))
        candidates[ref] = index
    observation = replace(base.observation, entities=tuple(entities), relations=tuple(relations))
    space = ActionSpace('large-selection', {}, CardSelection(candidates, 2, 2, False))
    step = RawDecision(observation, space, ('select_cards', 'large-card-159', 'large-card-0', 'finish'))
    model = special_model((step,))
    features = model.decision_features(observation, space)
    assert set(candidates).issubset(features.scene.references)
    assert not any(ref.startswith('large-attribute-') for ref in features.scene.references)
    assert step.action is not None
    target = features.layout.target(step.action)
    scores = mx.full((len(features.layout.roles), max(map(len, features.layout.domains))), -100.)
    scores = scores.at[mx.arange(len(target)), mx.array(target)].add(200.)
    action, _ = features.layout.project(scores)
    assert space.command(action, revision=space.revision)['args']['indices'] == '159,0'


def test_selection_history_resolves_repeated_references_in_the_original_scene() -> None:
    step = selection_decision('ordered')
    assert step.action is not None
    later = replace(step, observation=replace(step.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'cost': integer(99)})
        if entity.entity_type == 'card' else entity for entity in step.observation.entities)))
    model = special_model((step, later))
    packed = model.trajectory_features([(step, later)])
    first = model.decision_features(step.observation, step.space)
    history = model.commit_action(first, step.action)
    current = model.decision_features(later.observation, later.space, history=history,
                                      map_version=first.map_version)
    np.testing.assert_allclose(np.array(packed.decisions[1].state), np.array(current.state),
                               atol=2e-5, rtol=2e-4)
    # Same refs still address different public fields at the next decision.
    assert not np.allclose(np.array(model.action_event(first.scene, step.action, first.layout)),
                           np.array(model.action_event(current.scene, step.action, current.layout)))

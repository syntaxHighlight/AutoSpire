"""Explicit unordered protocol capabilities; multi-item fixtures are not native evidence."""

import json
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from game.actions import ActionSpace, CardSelection
from game.observation import ObservationAdapter, ProtocolError, Relation
from monitoring.set_metrics import SetMetrics
from policy.mlx_flow import ActionLayout, FlowNoise, endpoint_loss, training_noise
from policy.mlx_model import MLXPolicy, RawDecision
from policy.mlx_session import PolicySession, generate
from tests.policy.test_mlx_special_actions import selection_decision, special_model
from training.imitation_learning import update
from training.mlx_learning import evaluate_bc


def unordered_decision() -> RawDecision:
    base = selection_decision()
    candidates = dict(base.space.structure.candidates or ())
    space = ActionSpace('unordered-capability', {}, CardSelection(candidates, 0, 2, True, 'unordered'))
    return replace(base, space=space)


def large_unordered_decision(count: int) -> RawDecision:
    base = unordered_decision()
    card = next(entity for entity in base.observation.entities if entity.entity_type == 'card')
    attribute = next(entity for entity in base.observation.entities if entity.entity_type == 'attribute')
    entities = list(base.observation.entities)
    relations = list(base.observation.relations)
    candidates = {}
    for index in range(count):
        ref, child = f'large-set-card-{index}', f'large-set-attribute-{index}'
        candidates[ref] = index
        entities.extend((replace(card, ref=ref), replace(attribute, ref=child)))
        relations.extend((Relation(child, 'attribute_of', ref), Relation(ref, 'candidate_for', 'prompt')))
    space = ActionSpace('large-unordered-capability', {}, CardSelection(candidates, 2, 2, False, 'unordered'))
    return RawDecision(replace(base.observation, entities=tuple(entities), relations=tuple(relations)),
        space, ('select_cards', f'large-set-card-{count - 1}', 'large-set-card-0', 'finish'))


def test_unordered_complete_action_learns_and_keeps_permutation_invariant_history() -> None:
    step = unordered_decision()
    assert step.action is not None
    reverse = (step.action[0], *reversed(step.action[1:-1]), 'finish')
    model = special_model((step,))
    first = model.decision_features(step.observation, step.space)
    assert first.layout.target(step.action) == first.layout.target(reverse)
    assert step.space.selection is not None
    assert len(first.layout.roles) == len(step.space.selection.candidates) + 1
    original = model.trajectory_features([(step, step)])
    changed = model.trajectory_features([(replace(step, action=reverse), step)])
    np.testing.assert_allclose(np.array(original.decisions[1].state),
                               np.array(changed.decisions[1].state), atol=2e-5, rtol=2e-4)
    result = update(model, [optim.SGD(learning_rate=1e-3)], [[(step, step)]], value_loss_weight=0.)
    assert result['effective_actions'] == 2 and np.isfinite(result['loss'])
    session = PolicySession(model, seed=13)
    action, score = session.sample(step.observation, step.space)
    step.space.command(action, revision=step.space.revision)
    assert bool(mx.isfinite(score)) and session.event_count == 2


def test_candidate_and_noise_permutation_preserves_endpoints_loss_and_action_semantics() -> None:
    step = unordered_decision()
    model = special_model((step,))
    first = model.decision_features(step.observation, step.space)
    candidates = first.layout.structure.candidates
    assert candidates is not None and step.action is not None
    order = [0, *range(len(candidates), 0, -1)]
    second = replace(first, layout=ActionLayout.from_structure(
        replace(first.layout.structure, candidates=tuple(reversed(candidates)))))
    noise = training_noise(first.layout, step.action, mx.random.key(44))
    changed = FlowNoise(noise.categories[mx.array(order)], noise.time, noise.target[mx.array(order)])
    logits = model.flow_endpoint_logits(first, noise.categories, noise.time)
    permuted = model.flow_endpoint_logits(second, changed.categories, changed.time)
    np.testing.assert_allclose(np.array(logits)[order], np.array(permuted), atol=2e-6, rtol=2e-5)
    np.testing.assert_allclose(np.array(endpoint_loss(logits, noise.target, first.layout)),
                               np.array(endpoint_loss(permuted, changed.target, second.layout)), atol=2e-6)
    reordered_step = replace(step, space=ActionSpace.from_structure(second.layout.structure))
    np.testing.assert_allclose(np.array(model.bc_loss([step], [noise])),
                               np.array(model.bc_loss([reordered_step], [changed])), atol=2e-6)
    np.testing.assert_allclose(np.array(model.action_features(first.scene, step.action, first.layout)),
                               np.array(model.action_features(second.scene, step.action, second.layout)), atol=2e-6)
    # This changes the noisy whole set while retaining the queried candidate's
    # own state, so an independent static candidate ranking cannot pass.
    altered = noise.categories.at[2:].add(1 - 2 * noise.categories[2:])
    different = model.flow_endpoint_logits(first, altered, noise.time)
    assert not np.allclose(np.array(logits[1]), np.array(different[1]))
    empty = training_noise(first.layout, ('select_cards', 'finish'), mx.random.key(44))
    assert empty.target.shape == noise.target.shape


def test_grouped_endpoint_padding_preserves_outputs_and_full_gradients() -> None:
    step = unordered_decision()
    model = special_model((step,))
    assert step.action is not None
    layout = model.action_layout(model.prepare_trajectories([(step,)])[0][0])
    noise = training_noise(layout, step.action, mx.random.key(5))

    def objective(online: MLXPolicy, padding: int) -> mx.array:
        memory = online.trajectory_features([(step,), (step,)])
        logits = online.flow_endpoint_logits_batch(memory.decisions,
            [noise.categories, noise.categories], [noise.time, noise.time], padding=padding)
        return mx.stack([endpoint_loss(row, noise.target, item.layout)
                         for row, item in zip(logits, memory.decisions, strict=True)]).mean()

    value, gradients = value_and_grad(model, lambda online: objective(online, 0))(model)
    padded, padded_gradients = value_and_grad(model, lambda online: objective(online, 7))(model)
    np.testing.assert_allclose(np.array(value), np.array(padded), atol=2e-6, rtol=2e-5)
    first: list[tuple[str, mx.array]] = []
    second: list[tuple[str, mx.array]] = []
    tree_flatten(gradients, destination=first)
    tree_flatten(padded_gradients, destination=second)
    for (name, gradient), (other, changed) in zip(first, second, strict=True):
        assert name == other
        np.testing.assert_allclose(np.array(gradient), np.array(changed), atol=3e-6, rtol=3e-4, err_msg=name)


def test_set_sampling_can_add_remove_and_swap_before_one_legal_commit() -> None:
    step = unordered_decision()
    model = special_model((step,))
    model.policy_config = replace(model.policy_config, flow_steps=32)
    features = model.decision_features(step.observation, step.space)
    states: list[mx.array] = []
    action, score, _ = generate(model, features, mx.random.key(3), sample=False,
                                on_iteration=states.append)
    path = [np.array(state)[1:] for state in states]
    additions = [bool(np.any((before == 0) & (after == 1)))
                 for before, after in zip(path, path[1:])]
    removals = [bool(np.any((before == 1) & (after == 0)))
                for before, after in zip(path, path[1:])]
    assert any(additions) and any(removals)
    assert any(addition and removal for addition, removal in zip(additions, removals, strict=True))
    step.space.command(action, revision=step.space.revision)
    assert bool(mx.isfinite(score))


def test_set_projection_obeys_counts_cancel_empty_and_numeric_ties() -> None:
    base = unordered_decision()
    assert base.space.selection is not None
    references = tuple(base.space.selection.candidates)
    candidates = {references[0]: 10, references[1]: 2, references[2]: 7, references[3]: 1}
    for minimum, maximum, cancelable in ((0, 0, False), (2, 2, False), (1, 3, False), (2, 4, True)):
        space = ActionSpace('boundary', {}, CardSelection(candidates, minimum, maximum, cancelable, 'unordered'))
        layout = ActionLayout.from_structure(space.structure)
        scores = mx.zeros((len(layout.roles), 2))
        if minimum > 0:
            scores = scores.at[1:, 1].add(1.)
        action, score = layout.project(scores)
        command = space.command(action, revision=space.revision)
        assert bool(mx.isfinite(score))
        if maximum == 0:
            assert action == ('select_cards', 'finish') and command['args']['indices'] == ''
        elif minimum == maximum:
            assert command['args']['indices'] == '1,2'
        else:
            assert len(action) - 2 == maximum
        with pytest.raises(ProtocolError):
            layout.target(('select_cards', references[0], references[0], 'finish'))
        if minimum > 0:
            with pytest.raises(ProtocolError):
                layout.target(('select_cards', references[0], 'finish')) if minimum > 1 else layout.target(
                    ('select_cards', 'missing', 'finish'))
        if cancelable:
            cancelled = scores.at[0, 1].add(100.)
            assert layout.project(cancelled)[0] == ('select_cards', 'finish')
            assert layout.semantics(('select_cards', 'finish')).cancelled
    empty = ActionLayout.from_structure(ActionSpace('empty', {}, CardSelection({}, 0, 0, False, 'unordered')).structure)
    assert empty.project(mx.zeros((1, 1)))[0] == ('select_cards', 'finish')


def test_set_metrics_distinguish_noisy_endpoint_and_real_generated_denominators() -> None:
    step = unordered_decision()
    model = special_model((step,))
    result = evaluate_bc(model, [(step,)], decoded_action_limit=1)
    assert result['endpoint_set_count'] == result['decoded_set_count'] == 1
    assert 0 <= result['endpoint_set_exact_match'] <= 1
    assert 0 <= result['decoded_set_exact_match'] <= 1
    assert result['decoded_set_precision_count'] in (0, 1)
    assert result['decoded_set_recall_count'] == 1
    assert result['decoded_set_fallback_count'] == 0
    assert result['decoded_set_exact_projection_count'] == 1
    assert model.decision_features(step.observation, step.space).layout.projection_method == 'exact_set_cardinality'
    ordered = selection_decision('unknown')
    absent = evaluate_bc(model, [(ordered,)], decoded_action_limit=0)
    assert absent['endpoint_set_count'] == absent['decoded_set_count'] == 0
    assert 'endpoint_set_exact_match' not in absent and 'decoded_set_f1' not in absent


def test_set_metrics_report_worked_overlap_and_undefined_empty_denominators() -> None:
    metrics = SetMetrics()
    metrics.add(frozenset({'a', 'b'}), frozenset({'b', 'c', 'd'}), fallback=True)
    result = metrics.result('decoded_set')
    assert result['decoded_set_precision'] == pytest.approx(1 / 3)
    assert result['decoded_set_recall'] == .5
    assert result['decoded_set_f1'] == .4
    assert result['decoded_set_count_error'] == 1
    assert result['decoded_set_fallback_rate'] == 1
    empty = SetMetrics()
    empty.add(frozenset(), frozenset())
    assert empty.result('endpoint_set')['endpoint_set_exact_match'] == 1
    assert empty.result('endpoint_set')['endpoint_set_precision_count'] == 0
    assert 'endpoint_set_precision' not in empty.result('endpoint_set')


def test_native_single_selection_fixture_learns_and_commits_the_unordered_protocol() -> None:
    fixture = json.loads((Path(__file__).parents[1]
        / 'fixtures/protocol/unordered-single-selection.json').read_text())
    before = fixture['before']
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(before)
    space = ActionSpace.from_response(before)
    assert space.structure.selection_order == 'unordered' and space.structure.maximum == 1
    step = RawDecision(observation, space, tuple(fixture['action']))
    model = special_model((step,))
    result = update(model, [optim.AdamW(learning_rate=1e-3, bias_correction=True)],
                     [[(step,)]], value_loss_weight=0.)
    assert result['updated'] == 1 and result['grad_norm'] > 0
    assert result['endpoint_set_count'] == 1 and result['decoded_set_count'] == 0
    assert 'decoded_set_exact_match' not in result
    session = PolicySession(model, seed=7)
    action = session.act(observation, space)
    command = space.command(action, revision=space.revision)
    assert command['args']['indices'] in {str(index) for _, index in space.structure.candidates or ()}
    assert session.history_length == 1


def test_large_set_uses_all_candidate_noise_states_and_keeps_numeric_wire_order() -> None:
    step = large_unordered_decision(160)
    model = special_model((step,))
    features = model.decision_features(step.observation, step.space)
    assert step.action is not None
    target = features.layout.target(step.action)
    assert len(target) == 161
    assert set(features.layout.candidate_references).issubset(features.scene.references)
    assert not any(ref.startswith('large-set-attribute-') for ref in features.scene.references)
    noise = training_noise(features.layout, step.action, mx.random.key(3))
    assert noise.categories.shape == (161,)
    assert int(noise.categories[1:].sum()) > 2  # Noise spans all candidates, not demo-selected capacity.
    scores = mx.full((161, 2), -100.)
    scores = scores.at[mx.arange(161), mx.array(target)].add(200.)
    action, _ = features.layout.project(scores)
    assert step.space.command(action, revision=step.space.revision)['args']['indices'] == '0,159'
    result = update(model, [optim.SGD(learning_rate=1e-3)], [[(step,)]], value_loss_weight=0.)
    assert result['updated'] == 1 and np.isfinite(result['loss'])


def test_complete_action_batch_matches_individual_unordered_and_ordered_semantics() -> None:
    first, second = unordered_decision(), selection_decision('ordered')
    assert first.action is not None and second.action is not None
    model = special_model((first, second))
    features = model.decision_features_batch([first.observation, second.observation],
        [first.space, second.space], histories=[None, None], map_versions=[None, None])
    batched = model.action_features_batch([item.scene for item in features],
        [first.action, second.action], [item.layout for item in features])
    individual = mx.stack([model.action_features(item.scene, action, item.layout)
        for item, action in zip(features, [first.action, second.action], strict=True)])
    np.testing.assert_allclose(np.array(batched), np.array(individual), atol=2e-6, rtol=2e-5)

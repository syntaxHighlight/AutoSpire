"""Factory ownership is stable through updates and stage freezes."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear
from mlx.optimizers.optimizers import AdamW, MultiOptimizer, Muon

from training.optimizers import build_optimizers


class RoleModel(Module):
    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # Upstream lacks annotations.
        self.embedding = Embedding(3, 2)
        self.hidden = Linear(2, 2)
        self.output = Linear(2, 2)
        self.other_matrix = mx.ones((2, 2))


def options(**changes: object) -> argparse.Namespace:
    values: dict[str, object] = dict(optimizer='muon', lr=.01, muon_lr=.03,
                                  muon_momentum=.9,
                                  weight_decay=.2, lr_schedule='cosine',
                                  warmup_ratio=.25, min_lr_ratio=.1)
    values.update(changes)
    return argparse.Namespace(**values)


def test_aggregate_updates_each_role_once_and_keeps_roles_after_array_replacement() -> None:
    model = RoleModel()
    optimizers = build_optimizers(model, options(), output_heads=[model.output])
    assert len(optimizers) == 1
    optimizer = optimizers[0]
    assert isinstance(optimizer, MultiOptimizer)
    assert type(optimizer.optimizers[0]) is Muon
    assert type(optimizer.optimizers[1]) is AdamW
    expected_muon = Muon(.03, momentum=.9, weight_decay=.2)
    expected_adamw = AdamW(.01, weight_decay=.2)
    for _ in range(2):
        hidden = model.hidden.weight
        output = model.output.weight
        embedding = model.embedding.weight
        other = model.other_matrix
        expected_hidden = expected_muon.apply_gradients({'weight': mx.ones_like(hidden)},
                                                       {'weight': hidden})['weight']
        expected_other = expected_adamw.apply_gradients(
            {'output': mx.ones_like(output), 'embedding': mx.ones_like(embedding),
             'other': mx.ones_like(other)},
            {'output': output, 'embedding': embedding, 'other': other})
        optimizer.update(model, {'hidden': {'weight': mx.ones_like(hidden)},
                                 'output': {'weight': mx.ones_like(output)},
                                 'embedding': {'weight': mx.ones_like(embedding)},
                                 'other_matrix': mx.ones_like(other)})
        np.testing.assert_array_equal(np.asarray(model.hidden.weight), np.asarray(expected_hidden))
        np.testing.assert_array_equal(np.asarray(model.output.weight),
                                      np.asarray(expected_other['output']))
        np.testing.assert_array_equal(np.asarray(model.embedding.weight),
                                      np.asarray(expected_other['embedding']))
        np.testing.assert_array_equal(np.asarray(model.other_matrix),
                                      np.asarray(expected_other['other']))


def test_native_schedule_preserves_warmup_cosine_boundaries_and_distinct_rates() -> None:
    from dataclasses import asdict

    from training.optimizers import LearningRateSchedule, build_schedulers

    model = RoleModel()
    optimizers = build_optimizers(model, options(), output_heads=[model.output], total_steps=4)
    schedules = build_schedulers(optimizers, options(), total_steps=4)
    assert len(schedules) == 2
    # Previous scheduler: warmup=ceil(4*.25)=1; first update uses half peak.
    expected_muon = [.015, .03, .02325, .00975, .003]
    expected_adamw = [.005, .01, .00775, .00325, .001]
    for schedule, rates in zip(schedules, [expected_muon, expected_adamw], strict=True):
        for step, rate in enumerate(rates):
            assert float(schedule(mx.array(step))) == pytest.approx(rate, rel=1e-6)
        restored = LearningRateSchedule(**asdict(schedule))
        assert float(restored(mx.array(2))) == pytest.approx(rates[2], rel=1e-6)
    optimizer = optimizers[0]
    assert isinstance(optimizer, MultiOptimizer)
    for step in range(4):
        optimizer.update(model, {'hidden': {'weight': mx.ones((2, 2))}})
        for child, rates in zip(optimizer.optimizers, [expected_muon, expected_adamw], strict=True):
            assert float(child.learning_rate) == pytest.approx(rates[step], rel=1e-6)
            assert int(child.step) == step + 1


def test_schedule_without_warmup_reaches_floor_and_constant_ignores_warmup() -> None:
    from training.optimizers import build_schedulers

    model = RoleModel()
    for schedule_name in ['cosine', 'constant']:
        args = options(optimizer='adamw', lr_schedule=schedule_name, warmup_ratio=0.)
        optimizers = build_optimizers(model, args, total_steps=1)
        schedule = build_schedulers(optimizers, args, total_steps=1)[0]
        assert float(schedule(mx.array(0))) == pytest.approx(.01)
        expected = .001 if schedule_name == 'cosine' else .01
        assert float(schedule(mx.array(1))) == pytest.approx(expected)
        assert float(schedule(mx.array(10))) == pytest.approx(expected)
    args = options(optimizer='adamw', lr_schedule='constant', warmup_ratio=1.)
    schedule = build_schedulers(build_optimizers(model, args, total_steps=4), args, total_steps=4)[0]
    assert float(schedule(mx.array(0))) == pytest.approx(.01)


def test_group_report_counts_trainable_ownership_without_initializing_state() -> None:
    from training.optimizers import optimizer_groups

    model = RoleModel()
    optimizers = build_optimizers(model, options(), output_heads=[model.output])
    report = optimizer_groups(model, optimizers)
    assert [(group['name'], group['parameters'], group['tensors']) for group in report] == [
        ('muon', 4, 1), ('adamw', 18, 5)]
    assert report[0]['parameter_names'] == ('hidden.weight',)
    model.hidden.freeze()
    report = optimizer_groups(model, optimizers)
    assert [(group['parameters'], group['tensors']) for group in report] == [(0, 0), (16, 4)]
    assert optimizers[0].state['states'][0].keys() == {'step', 'learning_rate'}


def test_restored_aggregate_next_update_matches_after_sparse_stages(tmp_path: Path) -> None:
    from mlx.utils import tree_flatten, tree_unflatten

    from training.optimizers import build_schedulers

    model = RoleModel()
    args = options()
    optimizers = build_optimizers(model, args, output_heads=[model.output], total_steps=8)
    build_schedulers(optimizers, args, total_steps=8)
    optimizer = optimizers[0]
    optimizer.init(model.trainable_parameters())  # type: ignore[no-untyped-call]
    optimizer.update(model, {'hidden': {'weight': mx.ones((2, 2))}})
    for _ in range(2):
        optimizer.update(model, {'output': {'weight': mx.full((2, 2), .1)}})
    state_path = tmp_path / 'optimizer.npz'
    mx.savez(str(state_path), **dict(tree_flatten(optimizer.state)))
    restored_model = RoleModel()
    restored_model.update(model.parameters())  # type: ignore[no-untyped-call]
    restored = build_optimizers(restored_model, args, output_heads=[restored_model.output],
                                total_steps=8)
    build_schedulers(restored, args, total_steps=8)
    saved = mx.load(str(state_path))
    assert isinstance(saved, dict)
    restored[0].state = tree_unflatten(list(saved.items()))
    gradients = {'hidden': {'weight': mx.full((2, 2), .4)},
                 'embedding': {'weight': mx.full((3, 2), -.2)}}
    frozen_output = np.asarray(model.output.weight).copy()
    optimizer.update(model, gradients)
    restored[0].update(restored_model, gradients)
    expected_parameters = model.parameters()  # type: ignore[no-untyped-call]
    actual_parameters = restored_model.parameters()  # type: ignore[no-untyped-call]
    for (name, value), (other, actual) in zip(tree_flatten(expected_parameters),
                                            tree_flatten(actual_parameters), strict=True):
        assert name == other
        np.testing.assert_array_equal(np.asarray(value), np.asarray(actual))
    expected_state: dict[str, mx.array] = dict(tree_flatten(optimizer.state))
    actual_state: dict[str, mx.array] = dict(tree_flatten(restored[0].state))
    assert expected_state.keys() == actual_state.keys()
    for name, value in expected_state.items():
        np.testing.assert_array_equal(np.asarray(value), np.asarray(actual_state[name]))
    np.testing.assert_array_equal(np.asarray(model.output.weight), frozen_output)
    assert int(optimizer.state['states'][0]['step']) == 4
    assert int(optimizer.state['states'][1]['step']) == 4
    assert set(optimizer.state['states'][1]['output']['weight']) == {'m', 'v'}


def test_real_policy_embeddings_and_explicit_flow_output_are_adamw_owned() -> None:
    from encoding.vocabulary import Vocabulary
    from policy.mlx_config import MLXPolicyConfig
    from policy.mlx_model import MLXPolicy
    from training.optimizers import optimizer_groups

    policy = MLXPolicy(Vocabulary({}, (), 'test', 'test'), MLXPolicyConfig(
        dimension=32, scene_heads=4, trace_dimension=64, trace_loops=1,
        flow_dimension=32, flow_heads=4, flow_layers=1))
    optimizers = build_optimizers(policy, options(), output_heads=[policy.flow.output])
    groups = optimizer_groups(policy, optimizers)
    muon_paths = groups[0]['parameter_names']
    adamw_paths = groups[1]['parameter_names']
    assert isinstance(muon_paths, tuple) and isinstance(adamw_paths, tuple)
    assert 'flow.output.weight' in adamw_paths
    assert 'flow.context.weight' in muon_paths
    assert 'event_types.weight' in adamw_paths
    assert 'flow.fixed.weight' in adamw_paths
    assert 'flow.mask.weight' in adamw_paths
    assert sum(group['parameters'] for group in groups if isinstance(group['parameters'], int)) == sum(
        value.size for value in policy.parameter_arrays().values())


def test_model_output_head_provider_is_used_when_heads_are_omitted() -> None:
    from training.optimizers import optimizer_groups

    class ModelWithHeads(RoleModel):
        def optimizer_output_heads(self) -> tuple[Module, ...]:
            return (self.output,)

    model = ModelWithHeads()
    groups = optimizer_groups(model, build_optimizers(model, options()))
    assert groups[0]['parameter_names'] == ('hidden.weight',)


@pytest.mark.parametrize('change', [dict(optimizer='sgd'), dict(lr=-1.), dict(lr=float('nan')),
                                    dict(weight_decay=-.1), dict(muon_lr=-.1),
                                    dict(muon_momentum=1.)])
def test_invalid_optimizer_options_fail_explicitly(change: dict[str, object]) -> None:
    model = RoleModel()
    with pytest.raises(ValueError):
        build_optimizers(model, options(**change), output_heads=[model.output])


@pytest.mark.parametrize('change,total', [(dict(lr_schedule='unknown'), 4),
                                         (dict(warmup_ratio=-.1), 4),
                                         (dict(warmup_ratio=1.1), 4),
                                         (dict(min_lr_ratio=-.1), 4),
                                         (dict(min_lr_ratio=1.1), 4),
                                         (dict(min_lr_ratio=float('nan')), 4),
                                         ({}, 0), ({}, -1)])
def test_invalid_schedule_options_fail_explicitly(change: dict[str, object], total: int) -> None:
    from training.optimizers import build_schedulers

    model = RoleModel()
    args = options(**change)
    optimizers = build_optimizers(model, args, output_heads=[model.output])
    with pytest.raises(ValueError):
        build_schedulers(optimizers, args, total_steps=total)


def test_custom_muon_model_requires_its_actual_output_linear_and_rejects_shared_leaves() -> None:
    model = RoleModel()
    with pytest.raises(TypeError, match='explicit optimizer output heads'):
        build_optimizers(model, options())
    with pytest.raises(ValueError, match='belong to the model'):
        build_optimizers(model, options(), output_heads=[Linear(2, 2)])
    with pytest.raises(TypeError, match='Linear modules'):
        build_optimizers(model, options(), output_heads=[model.embedding])
    model.alias = model.hidden.weight
    for algorithm in ['adamw', 'muon']:
        with pytest.raises(ValueError, match='duplicate paths'):
            build_optimizers(model, options(optimizer=algorithm), output_heads=[model.output])


def test_schedule_metadata_does_not_reset_saved_native_progress() -> None:
    from training.optimizers import build_schedulers

    model = RoleModel()
    args = options(optimizer='adamw')
    optimizer = build_optimizers(model, args, total_steps=4)
    optimizer[0].update(model, {'other_matrix': mx.ones((2, 2))})
    before = float(optimizer[0].learning_rate)
    build_schedulers(optimizer, args, total_steps=4)
    assert int(optimizer[0].step) == 1
    assert float(optimizer[0].learning_rate) == before

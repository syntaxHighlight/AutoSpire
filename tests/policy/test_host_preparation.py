"""CPU preparation can run independently of MLX and learned model state."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter


def test_flow_uses_37_shared_symbols_and_only_current_legal_instances() -> None:
    from policy.action_layout import ActionLayout
    from policy.host_flow_inputs import OBJECT_OFFSET, prepare_flow_layout

    layout = ActionLayout.from_structure(ActionSpace('packed', {
        ('end_turn',): {'end': 0}, ('play_card', 'card-b', 'enemy-a'): {'card': 0},
    }).structure)
    inputs = prepare_flow_layout([('context', 'card-a', 'card-b', 'enemy-a')], [layout])
    assert OBJECT_OFFSET == 37
    # Source indices address the original Scene table; only legally referenced
    # instances cross the numerical Flow boundary.
    np.testing.assert_array_equal(inputs[0][inputs[5]], [2, 3])
    assert inputs[2].ndim == 2
    assert inputs[4].shape == (1, 4)


def test_crystal_xy_share_values_but_keep_role_specific_legal_projection() -> None:
    from policy.action_layout import ActionLayout
    from policy.host_flow_inputs import flow_category_indices, prepare_flow_layout
    from tests.policy.test_mlx_special_actions import crystal_decision

    step = crystal_decision()
    layout = ActionLayout.from_structure(step.space.structure)
    refs = step.space.structure.references
    inputs = prepare_flow_layout([refs], [layout])
    indices = flow_category_indices([refs], [layout], inputs[9].size)[0]
    for value in range(11):
        x = layout.domains[1].index(f'<flow:x:{value}>')
        y = layout.domains[2].index(f'<flow:y:{value}>')
        assert indices[1][x] == indices[2][y]
    assert layout.roles == ('operation', 'x', 'y')


def _assert_numpy_tree(left: object, right: object) -> None:
    if isinstance(left, tuple):
        assert isinstance(right, tuple)
        for a, b in zip(left, right, strict=True):
            _assert_numpy_tree(a, b)
    else:
        assert isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
        np.testing.assert_array_equal(left, right)


def test_host_reuses_matching_prepared_map_without_repacking_stable_scene() -> None:
    from policy.host_preparation import HostBatchPreparer
    from policy.trace_input import TraceStep, array_trace_step, prepare_array_trajectory

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    vocabulary = Vocabulary.from_observations([observation])
    source = array_trace_step(TraceStep(observation, ActionSpace.from_response(raw['before']),
                                       tuple(raw['action'])), vocabulary)
    cached = prepare_array_trajectory((source, source), vocabulary)
    prepared = HostBatchPreparer(vocabulary).prepare_trajectories((cached,))[0]
    assert cached[1].prepared_map is not None
    assert prepared[1].array_scene is cached[1].prepared_map.scene
    assert prepared[1].map_version is cached[1].prepared_map.version
    preparer = HostBatchPreparer(vocabulary)
    actual = preparer.prepare_array_trajectory((cached,))
    direct = preparer.prepare_array_trajectory(((source, source),))
    _assert_numpy_tree(actual.inputs, direct.inputs)
    _assert_numpy_tree(actual.flow_inputs, direct.flow_inputs)


@pytest.mark.parametrize('mismatch', ['history', 'source', 'required_refs'])
def test_host_prepared_map_rechecks_source_legal_references_and_actual_history(mismatch: str) -> None:
    from policy.host_preparation import HostBatchPreparer
    from policy.trace_input import (
        ArrayTraceStep,
        TraceStep,
        array_trace_step,
        prepare_array_trajectory,
    )

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    vocabulary = Vocabulary.from_observations([observation])
    source = array_trace_step(TraceStep(observation, ActionSpace.from_response(raw['before']),
                                       tuple(raw['action'])), vocabulary)
    cached = prepare_array_trajectory((source, source), vocabulary)
    second = cached[1]
    assert second.prepared_map is not None
    stale: tuple[ArrayTraceStep, ...]
    direct: tuple[ArrayTraceStep, ...]
    if mismatch == 'history':
        stale = (second,)
        direct = (source,)
    else:
        proposed = (replace(second.prepared_map, source=replace(source.array_scene))
                    if mismatch == 'source' else replace(second.prepared_map, required_refs=()))
        stale = (cached[0], replace(second, prepared_map=proposed))
        direct = (source, source)
    preparer = HostBatchPreparer(vocabulary)
    actual = preparer.prepare_array_trajectory((stale,))
    expected = preparer.prepare_array_trajectory((direct,))

    _assert_numpy_tree(actual.inputs, expected.inputs)
    _assert_numpy_tree(actual.flow_inputs, expected.flow_inputs)
    assert actual.metadata.references == expected.metadata.references
    assert actual.metadata.steps[-1].map_version == expected.metadata.steps[-1].map_version


def test_host_trajectory_has_only_numpy_inputs_and_explicit_history_metadata() -> None:
    from policy.host_preparation import HostBatchPreparer, HostPreparationConfig, RawDecision

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/characters.json').read_text())['characters']['Silent']
    observation = ObservationAdapter(game_build='24724944', ascension=10).encode(raw['before'])
    step = RawDecision(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    prepare = HostBatchPreparer(Vocabulary.from_observations([observation]), HostPreparationConfig())
    batch = prepare.prepare_array_trajectory([(step, step), (step,)], padding=2)

    def check_tree(value: object) -> None:
        if isinstance(value, tuple):
            for child in value:
                check_tree(child)
        else:
            assert isinstance(value, np.ndarray)
            assert value.dtype in (np.dtype('int32'), np.dtype('float32'), np.dtype('bool'))
            assert value.flags.c_contiguous

    check_tree(batch.inputs)
    check_tree(batch.flow_inputs)
    assert sum(len(group.indices) for group in batch.metadata.flow_groups) == 3
    assert batch.metadata.scene_positions == (0, 2, 3)
    assert batch.metadata.action_positions == (1, None, None)
    assert batch.metadata.successors == (1, None, None)
    assert batch.metadata.slices == ((0, 2), (2, 3))
    np.testing.assert_array_equal(batch.inputs[3][0], [0, 3, 1, 2, 0, 0])
    np.testing.assert_array_equal(batch.inputs[3][2], [[True, False, False, True, False, False]])
    np.testing.assert_array_equal(batch.inputs[3][3], [[True, True, True, True, False, False]])
    cpu_program = '''
import json
import sys
from pathlib import Path
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.host_preparation import HostBatchPreparer, RawDecision
raw = json.loads(Path(sys.argv[1]).read_text())['characters']['Silent']
observed = ObservationAdapter(game_build='24724944', ascension=10).encode(raw['before'])
step = RawDecision(observed, ActionSpace.from_response(raw['before']), tuple(raw['action']))
HostBatchPreparer(Vocabulary.from_observations([observed])).prepare_array_trajectory([(step, step)])
assert not any(name == 'mlx' or name.startswith('mlx.') for name in sys.modules)
'''
    completed = subprocess.run([sys.executable, '-c', cpu_program,
        str(Path(__file__).parents[1] / 'fixtures/protocol/characters.json')],
        check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_host_batch_is_consumed_without_changing_parameters_or_random_state() -> None:
    import mlx.core as mx

    from policy.host_preparation import HostBatchPreparer, HostPreparationConfig
    from tests.policy.test_mlx_policy import decision, model_for

    step = decision()
    vocabulary = Vocabulary.from_observations([step.observation])
    host = HostBatchPreparer(vocabulary, HostPreparationConfig()).prepare_array_trajectory([(step,)])
    model = model_for(step)
    before = {name: np.array(value) for name, value in model.parameter_arrays().items()}
    key = np.array(model.training_key)
    prepared = model.consume_host_trajectory(host)
    actual = model.trajectory_arrays(prepared.inputs)
    expected = model.decision_features(step.observation, step.space)
    np.testing.assert_allclose(np.array(actual[0][0]), np.array(expected.state), atol=2e-5, rtol=2e-4)
    assert prepared.references[0] == expected.scene.references
    np.testing.assert_array_equal(np.array(model.training_key), key)
    assert model.weight_version == 0
    for name, value in model.parameter_arrays().items():
        np.testing.assert_array_equal(np.array(value), before[name])
    assert all(isinstance(leaf, mx.array) for leaf in prepared.inputs[2])


def test_rebuilt_scene_cache_and_direct_host_preparation_have_identical_inputs() -> None:
    from encoding.arrays import ArraySceneInput
    from encoding.prepared import PreparedSceneInput
    from encoding.scene_input import SceneInputAdapter
    from policy.host_preparation import HostBatchPreparer, PreparedDecision, RawDecision

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/characters.json').read_text())['characters']['Silent']
    observation = ObservationAdapter(game_build='24724944', ascension=10).encode(raw['before'])
    space, action = ActionSpace.from_response(raw['before']), tuple(raw['action'])
    vocabulary = Vocabulary.from_observations([observation])
    scene = SceneInputAdapter().encode(observation)
    cache = PreparedSceneInput.from_dict(PreparedSceneInput.from_scene(scene, vocabulary).to_dict(),
                                         scene=scene)
    archived = PreparedDecision(ArraySceneInput.from_prepared(scene, cache), space, action, None)
    prepare = HostBatchPreparer(vocabulary)
    direct = prepare.prepare_array_trajectory([(RawDecision(observation, space, action),)])
    rebuilt = prepare.prepare_array_trajectory([(archived,)])

    def equal(left: object, right: object) -> None:
        if isinstance(left, tuple):
            assert isinstance(right, tuple)
            for a, b in zip(left, right, strict=True):
                equal(a, b)
        else:
            assert isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
            np.testing.assert_array_equal(left, right)

    equal(direct.inputs, rebuilt.inputs)
    equal(direct.flow_inputs, rebuilt.flow_inputs)
    assert direct.metadata.references == rebuilt.metadata.references


def test_prepared_features_preserve_eager_readouts_and_parameter_gradients() -> None:
    import mlx.core as mx
    from mlx.nn.utils import value_and_grad
    from mlx.utils import tree_flatten

    from policy.flow_iql import FlowIQLModel
    from tests.policy.test_mlx_policy import decision, model_for

    step = decision()
    base = model_for(step)
    model = FlowIQLModel(base.vocabulary, base.policy_config)
    batch = [(step, step), (step,)]
    prepared = model.policy.consume_host_trajectory(model.policy.host_preparer().prepare_array_trajectory(
        batch, include_last_action=True, padding=2))
    actual = model.features_prepared(prepared, recompute=False)
    expected = model.policy.trajectory_features(batch, include_last_action=True, padding=2)
    assert actual.physical_positions == expected.physical_positions == 8
    assert actual.action_positions == expected.action_positions == (1, 3, 5)
    np.testing.assert_allclose(np.array(model.predict_q(actual).q1),
                               np.array(model.predict_q(expected).q1), atol=2e-5, rtol=2e-4)
    np.testing.assert_allclose(np.array(model.predict_v(actual)),
                               np.array(model.predict_v(expected)), atol=2e-5, rtol=2e-4)

    def objective(online: FlowIQLModel, use_prepared: bool) -> mx.array:
        features = (online.features_prepared(prepared, recompute=False) if use_prepared else
                    online.policy.trajectory_features(batch, include_last_action=True, padding=2))
        return online.predict_q(features).q1.sum() + online.predict_v(features).sum()

    _, direct = value_and_grad(model, lambda online: objective(online, False))(model)
    _, consumed = value_and_grad(model, lambda online: objective(online, True))(model)
    for (name, left), (other, right) in zip(tree_flatten(direct), tree_flatten(consumed), strict=True):
        assert name == other
        np.testing.assert_allclose(np.array(left), np.array(right), atol=3e-5, rtol=3e-4, err_msg=name)


def test_legal_large_candidate_scenes_split_groups_without_losing_instances() -> None:
    from game.actions import CardSelection
    from policy.action_layout import ActionLayout
    from policy.host_trajectory_inputs import prepare_flow_templates

    # Each scene fits the supported total capacity. Their combined candidates
    # exceed it, so preparation must split work rather than reject legal scenes.
    refs = tuple(f'card-{index}' for index in range(33000))
    layout = ActionLayout.from_structure(ActionSpace('large-ordered', {}, CardSelection(
        dict(zip(refs, range(len(refs)), strict=True)), 0, 1, False, 'ordered')).structure)
    templates, metadata = prepare_flow_templates([refs, refs], [layout, layout],
        [0, len(refs)], 2 * len(refs), [None, None])
    assert tuple(index for group in metadata for index in group.indices) == (0, 1)
    assert sum(int(group[2][5].sum()) for group in templates) == 2 * len(refs)

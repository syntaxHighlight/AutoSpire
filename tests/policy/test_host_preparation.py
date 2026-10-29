"""CPU preparation can run independently of MLX and learned model state."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter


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
    completed = subprocess.run([sys.executable, '-c',
        'import policy.host_preparation; import sys; assert "mlx.core" not in sys.modules'],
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

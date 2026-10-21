"""Training forwards consume prepared map layouts without rehashing or filtering."""

from unittest.mock import patch

import torch

from encoding.tensors import Vocabulary
from policy.scene_trace import array_trace_step
from tests.policy.test_array_trace import _assert_memory, _policy, _trajectories
from training.data.binary_cache import decode_binary_trajectory, encode_binary_trajectory


def test_frozen_vocabulary_identity_is_computed_at_construction() -> None:
    vocabulary = Vocabulary.from_observations(())
    expected = vocabulary.fingerprint()
    with patch('encoding.tensors.hashlib.sha256', side_effect=AssertionError('hot-path SHA')):
        assert vocabulary.fingerprint() == expected


def test_loaded_trajectory_forward_reuses_prepared_map_layouts() -> None:
    trajectory = _trajectories()[0]
    model = _policy([trajectory])
    arrays = tuple(array_trace_step(step, model.vocabulary) for step in trajectory)
    restored = decode_binary_trajectory(encode_binary_trajectory(
        arrays, range(len(arrays)), model.vocabulary), model.vocabulary)
    expected = model.encode([arrays])
    with (patch('encoding.map_input.map_version', side_effect=AssertionError('map rebuild')),
          patch('encoding.tensors.hashlib.sha256', side_effect=AssertionError('hot-path SHA'))):
        for _ in range(2):
            actual = model.encode([restored])
            _assert_memory(actual, expected)
            torch.testing.assert_close(model.loss(actual), model.loss(expected), rtol=0, atol=0)


def test_prepared_layouts_remain_correct_after_slicing_reordering_or_replacing_source() -> None:
    from dataclasses import replace

    trajectory = _trajectories()[0]
    model = _policy([trajectory])
    arrays = tuple(array_trace_step(step, model.vocabulary) for step in trajectory)
    restored = decode_binary_trajectory(encode_binary_trajectory(
        arrays, range(len(arrays)), model.vocabulary), model.vocabulary)
    for indices in ((1, 2, 3, 4), (4, 1, 3), (3,), (0, 4, 1)):
        actual = model.encode([[restored[i] for i in indices]])
        expected = model.encode([[arrays[i] for i in indices]])
        _assert_memory(actual, expected)
    altered = replace(restored[0], array_scene=arrays[4].array_scene)
    _assert_memory(model.encode([[altered]]), model.encode([[replace(
        arrays[0], array_scene=arrays[4].array_scene)]]))


def test_prepared_layout_cannot_bypass_vocabulary_binding() -> None:
    from dataclasses import replace

    import pytest

    from game.observation import ProtocolError
    from policy.scene_trace import SceneTracePolicy

    trajectory = _trajectories()[0]
    model = _policy([trajectory])
    arrays = tuple(array_trace_step(step, model.vocabulary) for step in trajectory)
    restored = decode_binary_trajectory(encode_binary_trajectory(
        arrays, range(len(arrays)), model.vocabulary), model.vocabulary)
    vocabulary = replace(model.vocabulary, catalog_fingerprint='different-catalog')
    other = SceneTracePolicy(replace(model.policy_config, vocabulary=vocabulary))
    with pytest.raises(ProtocolError, match='vocabulary fingerprint mismatch'):
        other.encode([restored])

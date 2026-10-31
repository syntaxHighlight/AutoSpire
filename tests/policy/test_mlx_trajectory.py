"""Full histories preserve causal outputs, gradients and transaction boundaries."""

import mlx.core as mx
import numpy as np
import numpy.typing as npt
import pytest

from policy.mlx_gdn import GDNTrace


def test_packed_chunked_and_padded_histories_match_independent_gradients() -> None:
    mx.random.seed(29)
    trace = GDNTrace(8, layers=2, loops=2)
    first = mx.random.normal((1, 3, 8))
    second = mx.random.normal((1, 5, 8))
    events = mx.concatenate([first, second, mx.zeros((1, 2, 8))], axis=1)
    reset = mx.array([[True, False, False, True, False, False, False, False, False, False]])
    valid = mx.array([[True] * 8 + [False] * 2])
    expected_first, _ = trace(first)
    expected_second, expected_state = trace(second)
    actual, state = trace(events, reset=reset, valid=valid, chunk_size=4)
    np.testing.assert_allclose(np.array(actual[:, :3]), np.array(expected_first), atol=2e-5, rtol=2e-4)
    np.testing.assert_allclose(np.array(actual[:, 3:8]), np.array(expected_second), atol=2e-5, rtol=2e-4)
    np.testing.assert_array_equal(np.array(actual[:, 8:]), 0)
    for actual_layer, expected_layer in zip(state, expected_state, strict=True):
        np.testing.assert_allclose(np.array(actual_layer.memory), np.array(expected_layer.memory), atol=2e-5, rtol=2e-4)
        np.testing.assert_allclose(np.array(actual_layer.convolution), np.array(expected_layer.convolution), atol=2e-5, rtol=2e-4)
    def loss(values: mx.array) -> mx.array:
        return trace(values, reset=reset, valid=valid, chunk_size=4, recompute=True)[0][:, 3:8, 0].sum()
    gradient = mx.grad(loss)(events)
    reference = mx.grad(lambda values: trace(values)[0][:, :, 0].sum())(second)
    np.testing.assert_array_equal(np.array(gradient[:, :3]), 0)
    np.testing.assert_array_equal(np.array(gradient[:, 8:]), 0)
    np.testing.assert_allclose(np.array(gradient[:, 3:8]), np.array(reference), atol=5e-5, rtol=5e-4)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_full_trajectory_is_causal_matches_incremental_and_array_inputs(precision: str) -> None:
    from dataclasses import replace

    from encoding.arrays import ArraySceneInput
    from encoding.scene_input import SceneInputAdapter
    from policy.mlx_model import RawDecision
    from policy.mlx_session import generate
    from policy.trace_input import ArrayTraceStep
    from tests.policy.test_mlx_policy import decision, model_for
    from tests.policy.test_mlx_precision import runtime_options
    from training.model_setup import configure_model_runtime

    def host(value: mx.array) -> npt.NDArray[np.float32]:
        return np.asarray(value.astype(mx.float32), dtype=np.float32)

    step = decision()
    model = model_for(step)
    configure_model_runtime(model, runtime_options(precision))
    absolute, relative = (2e-5, 2e-4) if precision == 'fp32' else (.025, .03)
    scene = SceneInputAdapter().encode(step.observation)
    arrays = ArraySceneInput.from_scene(scene, model.vocabulary)
    archived = ArrayTraceStep(step.space, step.action, step.space.structure, None,
                              arrays.references, arrays, None)
    memory = model.trajectory_features([(archived, archived), (step,)], chunk_size=3, padding=2, include_last_action=True)
    assert memory.decision_count == 3 and memory.event_count == 6
    assert memory.physical_positions == 8 and memory.successors == (1, None, None)
    first = model.decision_features(step.observation, step.space)
    assert step.action is not None
    history = model.commit_action(first, step.action)
    second = model.decision_features(step.observation, step.space, history=history)
    for actual, expected in zip(memory.decisions, (first, second, first), strict=True):
        np.testing.assert_allclose(host(actual.state), host(expected.state), atol=absolute, rtol=relative)
        np.testing.assert_allclose(host(actual.scene.objects), host(expected.scene.objects),
                                   atol=absolute, rtol=relative)
        actual_action, _, _ = generate(model, actual, mx.random.key(31), sample=False)
        expected_action, _, _ = generate(model, expected, mx.random.key(31), sample=False)
        assert actual_action == expected_action
    alternative = next(action for action in step.space.commands if action != step.action)
    changed = model.trajectory_features([(replace(step, action=alternative), step)])
    np.testing.assert_allclose(host(changed.decisions[0].state), host(first.state),
                               atol=absolute, rtol=relative)
    assert not np.allclose(host(changed.decisions[1].state), host(second.state))
    from game.observation import integer
    future = replace(step, observation=replace(step.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'hp': integer(999)})
        if entity.entity_type == 'enemy' else entity for entity in step.observation.entities)))
    prefix = model.trajectory_features([(RawDecision(step.observation, step.space, step.action), future)])
    np.testing.assert_allclose(host(prefix.decisions[0].state), host(first.state),
                               atol=absolute, rtol=relative)
    assert not np.allclose(host(prefix.decisions[1].state), host(second.state))


def test_trajectory_update_keeps_tail_actions_and_microbatch_denominator() -> None:
    from unittest.mock import patch

    import mlx.optimizers as optim

    from encoding.arrays import ArraySceneInput
    from encoding.scene_input import SceneInputAdapter
    from policy.trace_input import ArrayTraceStep
    from tests.policy.test_mlx_policy import decision, model_for
    from training.mlx_learning import update_bc as update

    step = decision()
    first = model_for(step)
    second = model_for(step)
    before = {name: np.array(value) for name, value in first.parameter_arrays().items()}
    arrays = ArraySceneInput.from_scene(SceneInputAdapter().encode(step.observation), first.vocabulary)
    archived = ArrayTraceStep(step.space, step.action, step.space.structure, None,
                              arrays.references, arrays, None)
    with patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('reconstructed scene tree')):
        together = update(first, [optim.SGD(learning_rate=1e-3)], [[(archived, archived), (archived,)]])
        separate = update(second, [optim.SGD(learning_rate=1e-3)], [[(archived, archived)], [(archived,)]])
    assert together['effective_actions'] == 3 and separate['effective_actions'] == 3
    assert together['trace_positions'] == 4 and together['trajectories'] == 2
    np.testing.assert_allclose(together['loss'], separate['loss'], atol=2e-5, rtol=2e-4)
    for name, value in first.parameter_arrays().items():
        np.testing.assert_allclose(np.array(value), np.array(second.parameter_arrays()[name]), atol=2e-5, rtol=2e-4)
    assert any(not np.array_equal(np.array(value), before[name])
               for name, value in first.parameter_arrays().items() if name.startswith('action_encoder.'))


def test_session_batch_crop_branch_failure_and_weight_version_are_atomic() -> None:
    from dataclasses import replace
    from unittest.mock import patch

    import pytest

    from game.wire import ProtocolError
    from policy.mlx_session import PolicySession
    from tests.policy.test_mlx_policy import decision, model_for

    step = decision()
    model = model_for(step)
    left, right = PolicySession(model, seed=8), PolicySession(model, seed=17)
    independent = PolicySession(model, seed=8)
    actions, scores = PolicySession.act_batch([left, right], [step.observation] * 2, [step.space] * 2, sample=True)
    assert actions[0] == independent.sample(step.observation, step.space)[0]
    assert bool(mx.all(mx.isfinite(scores))) and left.event_count == right.event_count == 2
    key = np.array(left.key)
    with left.branch():
        left.sample(step.observation, step.space)
        assert left.history_length == 2
    assert left.history_length == 1
    np.testing.assert_array_equal(np.array(left.key), key)
    with patch.object(model, 'generate_online_batch', side_effect=ProtocolError('injected failure')):
        with pytest.raises(ProtocolError, match='injected failure'):
            PolicySession.act_batch([left, right], [step.observation] * 2, [step.space] * 2)
    assert left.history_length == right.history_length == 1
    np.testing.assert_array_equal(np.array(left.key), key)
    left.sample(step.observation, step.space)
    left.crop(1)
    # Explicit crop branches from the retained history, preserving current RNG.
    independent.key = left.key
    assert left.sample(step.observation, step.space)[0] == independent.sample(step.observation, step.space)[0]
    left.reset()
    assert left.event_count == 0 and left.map_version is None
    terminal = replace(step.space, terminal=True)
    left.act(step.observation, terminal)
    with pytest.raises(ProtocolError, match='terminal'):
        left.act(step.observation, step.space)
    right.model.mark_updated()
    with pytest.raises(ProtocolError, match='stale'):
        right.crop(1)
    right.reset()
    right.act(step.observation, step.space)
    model.set_compute_dtype(mx.bfloat16)
    with pytest.raises(ProtocolError, match='stale'):
        right.crop(1)
    model.set_compute_dtype(mx.float32)
    with pytest.raises(ProtocolError, match='once'):
        PolicySession.act_batch([right, right], [step.observation] * 2, [step.space] * 2)
    limited = model_for(step)
    limited.policy_config = replace(limited.policy_config, max_decisions=1)
    with pytest.raises(ProtocolError, match='not truncated'):
        limited.trajectory_features([(step, step)])
    session = PolicySession(limited)
    session.act(step.observation, step.space)
    with pytest.raises(ProtocolError, match='budget'):
        session.act(step.observation, step.space)
    assert session.history_length == 1


def test_recomputed_chunks_preserve_parameter_and_cross_chunk_gradients() -> None:
    from mlx.nn.utils import value_and_grad
    from mlx.utils import tree_flatten

    mx.random.seed(37)
    trace = GDNTrace(8, layers=1, loops=2)
    events = mx.random.normal((1, 7, 8))
    def plain(online: GDNTrace) -> mx.array:
        return online(events)[0][:, -1, 0].sum()

    def recomputed(online: GDNTrace) -> mx.array:
        return online(events, chunk_size=3, recompute=True)[0][:, -1, 0].sum()
    expected, expected_gradients = value_and_grad(trace, plain)(trace)
    actual, gradients = value_and_grad(trace, recomputed)(trace)
    np.testing.assert_allclose(np.array(actual), np.array(expected), atol=2e-5, rtol=2e-4)
    leaves: list[tuple[str, mx.array]] = []
    expected_leaves: list[tuple[str, mx.array]] = []
    tree_flatten(gradients, destination=leaves)
    tree_flatten(expected_gradients, destination=expected_leaves)
    for (name, gradient), (_, expected_gradient) in zip(leaves, expected_leaves, strict=True):
        assert bool(mx.all(mx.isfinite(gradient))), name
        np.testing.assert_allclose(np.array(gradient), np.array(expected_gradient), atol=5e-5, rtol=1e-3, err_msg=name)
    input_gradient = mx.grad(lambda values: trace(values, chunk_size=3, recompute=True)[0][:, -1, 0].sum())(events)
    expected_input = mx.grad(lambda values: trace(values)[0][:, -1, 0].sum())(events)
    assert bool(mx.any(mx.abs(input_gradient[:, 0]) > 1e-6))
    np.testing.assert_allclose(np.array(input_gradient), np.array(expected_input), atol=5e-5, rtol=1e-3)


def test_session_map_branch_and_late_batch_failure_restore_next_decision() -> None:
    import json
    from pathlib import Path
    from unittest.mock import patch

    import pytest

    from game.actions import ActionSpace
    from game.observation import ObservationAdapter
    from game.wire import ProtocolError
    from policy.mlx_model import RawDecision
    from policy.mlx_session import PolicySession
    from tests.policy.test_mlx_policy import model_for

    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/map.json').read_text())['before']
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw)
    space = ActionSpace.from_response(raw)
    model = model_for(RawDecision(observation, space))
    left, right = PolicySession(model, seed=11), PolicySession(model, seed=12)
    reference = PolicySession(model, seed=11)
    first = left.sample(observation, space)
    expected = reference.sample(observation, space)
    assert first[0] == expected[0] and left.map_version is not None
    version, key = left.map_version, np.array(left.key)
    with patch.object(model, 'commit_actions', side_effect=ProtocolError('late failure')):
        with pytest.raises(ProtocolError, match='late failure'):
            PolicySession.act_batch([left, right], [observation] * 2, [space] * 2, sample=True)
    assert left.history_length == 1 and right.history_length == 0
    assert left.map_version == version and right.map_version is None
    np.testing.assert_array_equal(np.array(left.key), key)
    actual = left.sample(observation, space)
    expected = reference.sample(observation, space)
    assert actual[0] == expected[0]
    np.testing.assert_allclose(np.array(actual[1]), np.array(expected[1]), atol=2e-5, rtol=2e-4)
    with left.branch():
        left.reset()
        assert left.map_version is None
        left.sample(observation, space)
    assert left.history_length == 2 and left.map_version == version
    left.crop(1)
    reference.crop(1)
    reference.key = left.key
    actual = left.sample(observation, space)
    expected = reference.sample(observation, space)
    assert actual[0] == expected[0]
    np.testing.assert_allclose(np.array(actual[1]), np.array(expected[1]), atol=2e-5, rtol=2e-4)

"""Flow compilation receives changing layouts, conditions and noise as arrays."""

from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from game.action_ir import ActionParameter
from game.actions import ActionSpace, CardSelection
from game.observation import ProtocolError
from policy.host_flow_inputs import flow_category_indices
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_execution import configure_execution
from policy.mlx_flow import ActionLayout, FlowHead, endpoint_loss, training_noise
from policy.mlx_flow_inputs import (
    FLOW_CAPACITIES,
    encode_flow_categories,
    flow_capacity,
    pack_flow_noise,
    pack_flow_objects,
    prepare_flow_layout,
    unpack_flow_scores,
)
from policy.mlx_precision import configure_compute_layers


@dataclass(frozen=True)
class FlowCase:
    head: FlowHead
    layout: ActionLayout
    state: mx.array
    objects: mx.array
    references: tuple[str, ...]
    action: tuple[str, ...]


def flow_case(kind: str, precision: str = 'fp32') -> FlowCase:
    action: tuple[str, ...]
    if kind in ('ordered', 'unordered'):
        structure = ActionSpace('compile-selection', {}, CardSelection(
            {'card-a': 0, 'card-b': 1, 'card-c': 2}, 1, 2, True,
            'unordered' if kind == 'unordered' else 'ordered')).structure
        action = ('select_cards', 'card-b', 'card-a', 'finish')
    elif kind == 'crystal':
        structure = ActionSpace('compile-crystal', {
            ('choose_option', 'crystal-a'): {'choice': 0},
            ('choose_option', 'crystal-b'): {'choice': 1},
            ('discard_potion', 'potion-a'): {'potion': 0}}, parameters={
                ('choose_option', ref): (ActionParameter('choice', ref),
                    ActionParameter('tool', value=tool), ActionParameter('x', value=x),
                    ActionParameter('y', value=y))
                for ref, tool, x, y in [('crystal-a', 'small', 2, 3),
                                        ('crystal-b', 'big', 3, 4)]}).structure
        action = ('choose_option', 'crystal-b')
    else:
        structure = ActionSpace('compile-ordinary', {
            ('end_turn',): {'end': 0},
            ('play_card', 'card-a', 'enemy-a'): {'card': 0},
            ('play_card', 'card-b', 'enemy-b'): {'card': 1}}).structure
        action = ('play_card', 'card-b', 'enemy-b')
    layout = ActionLayout.from_structure(structure)
    references = (*structure.references, 'context-entity')
    mx.random.seed(43)
    head = FlowHead(MLXPolicyConfig(dimension=8, scene_heads=2, trace_dimension=8,
                                  flow_dimension=16, flow_heads=2, flow_layers=1))
    configure_compute_layers(head, mx.bfloat16 if precision == 'bf16' else mx.float32)
    return FlowCase(head, layout, mx.random.normal((8,)),
                    mx.random.normal((len(references), 8)), references, action)


def reference_endpoint(case: FlowCase, head: FlowHead, noisy: mx.array,
                       time: mx.array, *, padding: int = 0) -> mx.array:
    """Eager array boundary compared with the compiled public endpoint."""
    inputs = prepare_flow_layout([case.references], [case.layout], padding=padding)
    current, times = pack_flow_noise([noisy], [time], [len(case.layout.roles)], inputs[4].shape[1])
    categories = flow_category_indices([case.references], [case.layout], inputs[9].size)
    current = encode_flow_categories(current, categories)
    result = head.forward_arrays(case.state[None],
        pack_flow_objects([case.objects], inputs), inputs, current, times)
    return unpack_flow_scores(result, categories[0])


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('kind', ['ordinary', 'ordered', 'unordered', 'crystal'])
def test_compiled_flow_matches_reference_outputs_and_gradients(kind: str, precision: str) -> None:
    case = flow_case(kind, precision)
    head, layout = case.head, case.layout
    noise = training_noise(layout, case.action, mx.random.key(7))
    expected = reference_endpoint(case, head, noise.categories, noise.time)
    _, expected_gradients = value_and_grad(head, lambda online: endpoint_loss(
        reference_endpoint(case, online, noise.categories, noise.time), noise.target, layout))(head)
    execution = configure_execution(head, 'modules', ('flow',))

    def objective(online: FlowHead) -> mx.array:
        logits = online(case.state, case.objects, case.references, layout,
                        noise.categories, noise.time)
        return endpoint_loss(logits, noise.target, layout)

    value, actual_gradients = value_and_grad(head, objective)(head)
    actual = head(case.state, case.objects, case.references, layout, noise.categories, noise.time)
    tolerance = .03 if precision == 'bf16' else 3e-6
    relative = .05 if precision == 'bf16' else 3e-5
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected),
                               atol=tolerance, rtol=relative)
    assert bool(mx.isfinite(value))
    gradients: list[tuple[str, mx.array]] = []
    reference: list[tuple[str, mx.array]] = []
    tree_flatten(actual_gradients, destination=gradients)
    tree_flatten(expected_gradients, destination=reference)
    for (name, gradient), (other, expected_gradient) in zip(gradients, reference, strict=True):
        assert name == other
        np.testing.assert_allclose(np.asarray(gradient), np.asarray(expected_gradient),
                                   atol=tolerance, rtol=relative, err_msg=name)
    action, score = layout.project(actual)
    layout.structure.complete_command(layout.structure.cursor(action), revision=layout.structure.revision)
    assert bool(mx.isfinite(score))
    assert {key[2] for key in execution._kernels} == {
        'prepare_arrays', 'endpoint_arrays'}


def test_same_bucket_layout_noise_time_and_live_weights_remain_dynamic() -> None:
    case = flow_case('unordered')
    head, layout = case.head, case.layout
    execution = configure_execution(head, 'modules', ('flow',))
    noise = training_noise(layout, case.action, mx.random.key(4))
    original = head(case.state, case.objects, case.references, layout, noise.categories, noise.time)
    mx.eval(original)
    initial_traces = [kernel.traces for kernel in execution._kernels.values()]
    changed = replace(layout, structure=replace(layout.structure,
        candidates=tuple(reversed(layout.structure.candidates or ()))))
    for current_layout, current, time in (
            (changed, noise.categories, noise.time),
            (layout, mx.where(noise.categories == -1, noise.target, -1), noise.time),
            (layout, noise.categories, mx.array(.99))):
        actual = head(case.state, case.objects, case.references, current_layout, current, time)
        expected = reference_endpoint(replace(case, layout=current_layout), head, current, time)
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=3e-6, rtol=3e-5)
        assert not np.allclose(np.asarray(actual), np.asarray(original))
    # A real count change stays in the same capacity and updates the slot mask.
    smaller = replace(layout, structure=replace(layout.structure,
        candidates=(layout.structure.candidates or ())[:2]), roles=layout.roles[:3],
        domains=layout.domains[:3])
    short_noise = noise.categories[:3]
    actual = head.forward_batch([case.state], [case.objects], [case.references], [smaller],
        [short_noise], [noise.time], padding=1)[0, :len(smaller.roles)]
    expected = reference_endpoint(replace(case, layout=smaller), head, short_noise, noise.time, padding=1)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=3e-6, rtol=3e-5)
    head.output.weight = head.output.weight * 1.3
    updated = head(case.state, case.objects, case.references, layout, noise.categories, noise.time)
    expected = reference_endpoint(case, head, noise.categories, noise.time)
    np.testing.assert_allclose(np.asarray(updated), np.asarray(expected), atol=3e-6, rtol=3e-5)
    assert not np.allclose(np.asarray(updated), np.asarray(original))
    assert [kernel.traces for kernel in execution._kernels.values()] == initial_traces


def test_array_only_forward_and_cpu_layout_keep_finite_masked_capacities() -> None:
    case = flow_case('crystal')
    inputs = prepare_flow_layout([case.references], [case.layout])
    assert isinstance(inputs, tuple) and all(isinstance(value, mx.array) for value in inputs)
    slots, entities = inputs[4].shape[1], inputs[0].size
    assert {slots, entities}.issubset(FLOW_CAPACITIES)
    assert inputs[2].ndim == 2  # total candidate rows by slots, no per-domain C axis
    noise = training_noise(case.layout, case.action, mx.random.key(9))
    current, times = pack_flow_noise([noise.categories], [noise.time],
                                     [len(case.layout.roles)], slots)
    categories = flow_category_indices([case.references], [case.layout], inputs[9].size)
    result = case.head.forward_arrays(case.state[None], pack_flow_objects([case.objects], inputs),
                                      inputs, encode_flow_categories(current, categories), times)
    expected = reference_endpoint(case, case.head, noise.categories, noise.time)
    np.testing.assert_allclose(np.asarray(unpack_flow_scores(result, categories[0])),
                               np.asarray(expected), atol=3e-6, rtol=3e-5)
    assert np.all(np.isneginf(np.asarray(result)[~np.asarray(inputs[2])]))
    with pytest.raises(ProtocolError, match='exceeds supported capacity'):
        flow_capacity(FLOW_CAPACITIES[-1] + 1)
    with pytest.raises(ProtocolError, match='lacks an encoded current entity'):
        prepare_flow_layout([('missing',)], [case.layout])


def test_mixed_semantic_batch_preserves_each_row_and_ignores_padding() -> None:
    cases = [flow_case(kind) for kind in ('ordinary', 'ordered', 'unordered', 'crystal')]
    head = cases[0].head
    noises = [training_noise(case.layout, case.action, mx.random.key(index))
              for index, case in enumerate(cases)]
    configure_execution(head, 'modules', ('flow',))
    actual = head.forward_batch([case.state for case in cases], [case.objects for case in cases],
        [case.references for case in cases], [case.layout for case in cases],
        [noise.categories for noise in noises], [noise.time for noise in noises], padding=3)
    for index, (case, noise) in enumerate(zip(cases, noises, strict=True)):
        expected = reference_endpoint(case, head, noise.categories, noise.time)
        length, count = expected.shape
        np.testing.assert_allclose(np.asarray(actual[index, :length, :count]),
                                   np.asarray(expected), atol=3e-6, rtol=3e-5)

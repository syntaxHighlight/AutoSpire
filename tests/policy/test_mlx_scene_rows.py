"""Small masked row buckets preserve Scene values and native gradients."""

from collections.abc import Sequence
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten
from numpy.typing import NDArray

import encoding.host_field_inputs as field_inputs
import policy.host_scene_inputs as host_scene_inputs
import policy.mlx_scene_inputs as scene_inputs
from encoding.owner_layout import AttachmentLevel
from encoding.packed_layout import PackedOwnerLayout, pack_owner_layouts
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_precision import configure_compute_layers
from policy.mlx_scene import QuerySceneEncoder
from policy.mlx_subjects import SubjectEncoder
from tests.policy.test_mlx_scene_packed import _inputs


def _assert_close(actual: mx.array, expected: mx.array, dtype: mx.Dtype) -> None:
    np.testing.assert_allclose(np.asarray(actual.astype(mx.float32)),
                               np.asarray(expected.astype(mx.float32)),
                               atol=0.003 if dtype == mx.bfloat16 else 3e-5,
                               rtol=0.02 if dtype == mx.bfloat16 else 3e-5)


def _weighted(values: mx.array) -> mx.array:
    weights = mx.cos(mx.arange(values.size, dtype=mx.float32) * 0.13).reshape(values.shape)
    return (values.astype(mx.float32) * weights).sum() / values.shape[0]


def _assert_bf16_rounding(actual: Sequence[mx.array], legacy: Sequence[mx.array],
                          reference: Sequence[mx.array]) -> None:
    def flatten(values: Sequence[mx.array]) -> NDArray[np.float64]:
        return np.concatenate([np.asarray(value.astype(mx.float32)).reshape(-1)
                               for value in values]).astype(np.float64)

    left, right, full = map(flatten, (actual, legacy, reference))
    scale = np.linalg.norm(full)
    assert scale > 1  # The weighted readout must exercise nonzero numerical paths.
    old_error, new_error = right - full, left - full
    assert np.linalg.norm(old_error) < 0.0075 * scale
    assert np.linalg.norm(new_error) < max(1.15 * np.linalg.norm(old_error), 0.001 * scale)
    assert np.linalg.norm(left - right) < 0.005 * scale
    assert np.max(np.abs(new_error)) < max(1.5 * np.max(np.abs(old_error)), 0.003)


def _limited_relations(packed: PackedOwnerLayout, count: int) -> PackedOwnerLayout:
    levels = []
    for level in packed.levels:
        children = tuple(indices[:count] for indices in level.child_indices)
        owners = tuple(indices[:count] for indices in level.child_owners)
        quantities = np.zeros_like(level.counts)
        for kind, indices in enumerate(owners):
            np.add.at(quantities[:, kind], indices, 1)
        levels.append(AttachmentLevel(level.indices, children, owners, quantities, level.applicable))
    relation = packed.subject_relations
    return replace(packed, levels=tuple(levels), subject_relations=replace(relation,
        content_sources=tuple(indices[:count] for indices in relation.content_sources),
        content_targets=tuple(indices[:count] for indices in relation.content_targets),
        map_sources=relation.map_sources[:count], map_coordinates=relation.map_coordinates[:count]))


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
@pytest.mark.parametrize('count', [0, 1, 3])
def test_small_relation_rows_preserve_parameter_and_field_gradients(
    dtype: mx.Dtype, count: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, layouts, _ = _inputs()
    packed = _limited_relations(pack_owner_layouts(layouts), count)
    entities = field_inputs.capacity(int(packed.entity_offsets[-1]))
    subjects = field_inputs.capacity(len(packed.main_indices))
    actual = scene_inputs.prepare_subject_inputs(packed, entity_capacity=entities,
                                                 subject_capacity=subjects)
    with monkeypatch.context() as legacy:
        legacy.setattr(host_scene_inputs, 'row_capacity', field_inputs.capacity)
        expected = scene_inputs.prepare_subject_inputs(packed, entity_capacity=entities,
                                                       subject_capacity=subjects)
    assert len(actual[0]) == len(expected[0]) == field_inputs.capacity(len(packed.levels))
    for indices, children, quantities in actual[0]:
        assert indices.shape[0] >= 2
        assert quantities.shape[0] == indices.shape[0]
        assert all(sources.shape[0] >= 2 for sources, _, _ in children)
    assert all(group[0].shape[0] >= 2 and group[3].shape[0] >= 2
               for group in (*actual[2], actual[3]))
    mx.random.seed(619)
    encoder = SubjectEncoder(16)
    configure_compute_layers(encoder, dtype)
    fields = mx.concatenate((mx.random.normal((entities, 16)).astype(dtype),
                             mx.zeros((1, 16), dtype=dtype)))
    _assert_close(encoder.forward_prepared(fields, actual),
                  encoder.forward_prepared(fields, expected), dtype)
    _, actual_parameters = value_and_grad(encoder, lambda model:
        _weighted(model.forward_prepared(fields, actual)))(encoder)
    _, expected_parameters = value_and_grad(encoder, lambda model:
        _weighted(model.forward_prepared(fields, expected)))(encoder)
    for (name, left), (other, right) in zip(tree_flatten(actual_parameters),
                                          tree_flatten(expected_parameters), strict=True):
        assert name == other
        _assert_close(left, right, dtype)
    actual_fields = mx.grad(lambda value: _weighted(encoder.forward_prepared(value, actual)))(fields)
    expected_fields = mx.grad(lambda value: _weighted(encoder.forward_prepared(value, expected)))(fields)
    _assert_close(actual_fields, expected_fields, dtype)
    assert float(mx.linalg.norm(expected_fields[:-1])) > 0
    np.testing.assert_array_equal(np.asarray(actual_fields[-1].astype(mx.float32)), 0)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_small_field_rows_preserve_complete_scene_outputs_and_gradients(
    dtype: mx.Dtype, monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocabulary, arrays, _, references = _inputs()
    mx.random.seed(620)
    encoder = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=2))
    configure_compute_layers(encoder, dtype)
    actual = encoder.prepare_many(arrays, references, max_scenes=1)
    with monkeypatch.context() as legacy:
        legacy.setattr(field_inputs, 'row_capacity', field_inputs.capacity)
        legacy.setattr(host_scene_inputs, 'row_capacity', field_inputs.capacity)
        expected = encoder.prepare_many(arrays, references, max_scenes=1)
    assert len(actual) == len(expected)
    actual_outputs, expected_outputs = [], []
    for left, right in zip(actual, expected, strict=True):
        assert left.scene_indices == right.scene_indices
        assert left.references == right.references
        assert len(left.inputs[1][0]) == len(right.inputs[1][0])
        assert all(group[0].shape[0] >= 2 for group in left.inputs[0][0])
        for output, reference in zip(encoder.forward_prepared(left.inputs),
                                      encoder.forward_prepared(right.inputs), strict=True):
            actual_outputs.append(output)
            expected_outputs.append(reference)
            if dtype == mx.float32:
                _assert_close(output, reference, dtype)
    def objective(model: QuerySceneEncoder, groups: tuple[scene_inputs.PreparedSceneGroup, ...]) -> mx.array:
        return sum((_weighted(value) for group in groups
                    for value in model.forward_prepared(group.inputs)), mx.array(0.))
    _, actual_parameters = value_and_grad(encoder, lambda model: objective(model, actual))(encoder)
    _, expected_parameters = value_and_grad(encoder, lambda model: objective(model, expected))(encoder)
    actual_gradients, expected_gradients = [], []
    for (name, left), (other, right) in zip(tree_flatten(actual_parameters),
                                          tree_flatten(expected_parameters), strict=True):
        assert name == other
        actual_gradients.append(left)
        expected_gradients.append(right)
        if dtype == mx.float32:
            _assert_close(left, right, dtype)
    if dtype == mx.bfloat16:
        # Padding changes GEMV/GEMM choices. Compare both BF16 executions with
        # the same FP32 master weights, rather than magnifying near-zero ratios.
        mx.eval(actual_outputs, expected_outputs, actual_gradients, expected_gradients)
        configure_compute_layers(encoder, mx.float32)
        reference_outputs = [value for group in expected
                             for value in encoder.forward_prepared(group.inputs)]
        _, reference_parameters = value_and_grad(encoder, lambda model:
                                                objective(model, expected))(encoder)
        reference_gradients = [value for _, value in tree_flatten(reference_parameters)]
        _assert_bf16_rounding(actual_outputs, expected_outputs, reference_outputs)
        _assert_bf16_rounding(actual_gradients, expected_gradients, reference_gradients)

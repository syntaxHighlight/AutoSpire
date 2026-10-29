"""Packed Scene reductions preserve isolated outputs and differentiable parameter paths."""

from collections.abc import Sequence
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.utils import value_and_grad
from mlx.utils import tree_flatten

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import OwnerLayout, prepare_owner_layout
from encoding.packed_layout import pack_owner_layouts
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.observation import Observation, Relation
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_precision import configure_compute_layers
from policy.mlx_scene import EncodedScene, QuerySceneEncoder
from policy.mlx_subjects import SubjectEncoder
from tests.encoding.test_array_inputs import observation
from tests.encoding.test_packed_layout import content_observation


def _inputs() -> tuple[Vocabulary, list[ArraySceneInput], list[OwnerLayout], list[tuple[str, ...]]]:
    combat = observation('combat-extended')
    parent = next(entity for entity in combat.entities if entity.entity_type == 'attribute')
    child = replace(parent, ref='nested-attribute')
    nested = replace(combat, entities=(*combat.entities, child), relations=(
        *combat.relations, Relation(child.ref, 'attribute_of', parent.ref)))
    minimal = observation('map')
    minimal = replace(minimal, entities=tuple(entity for entity in minimal.entities
                      if entity.entity_type in {'context', 'player'}), relations=())
    observed: list[Observation] = [observation('map'), combat, nested,
                                   observation('card-selection'), observation('crystal-sphere'),
                                   content_observation('offered_by'), content_observation('member_of'), minimal]
    vocabulary = Vocabulary.from_observations(observed)
    arrays = [ArraySceneInput.from_scene(SceneInputAdapter().encode(item), vocabulary)
              for item in observed]
    # Preserve an independently addressable content source in one scene, while
    # other scenes fold it into its selectable subject.
    refs: list[tuple[str, ...]] = [next(((edge.source,) for edge in item.relations
                   if edge.kind in {'offered_by', 'member_of'}), ()) for item in observed]
    layouts = [prepare_owner_layout(item, vocabulary, referenced_refs=required)
               for item, required in zip(arrays, refs, strict=True)]
    return vocabulary, arrays, layouts, refs


def _assert_arrays(left: mx.array, right: mx.array, dtype: mx.Dtype, *, gradients: bool = False) -> None:
    absolute = (0.006 if gradients else 0.025) if dtype == mx.bfloat16 else 5e-5
    relative = 0.04 if dtype == mx.bfloat16 else 3e-4
    np.testing.assert_allclose(np.asarray(left.astype(mx.float32)),
                               np.asarray(right.astype(mx.float32)), atol=absolute, rtol=relative)


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_subject_batch_matches_individual_outputs_and_gradients(dtype: mx.Dtype) -> None:
    _, arrays, layouts, _ = _inputs()
    packed = pack_owner_layouts(layouts)
    mx.random.seed(118)
    encoder = SubjectEncoder(16)
    configure_compute_layers(encoder, dtype)
    fields = mx.random.normal((int(packed.entity_offsets[-1]), 16)).astype(dtype)

    def individual(model: SubjectEncoder, inputs: mx.array) -> mx.array:
        return mx.concatenate([model.encode_layout(scene, inputs[int(start):int(stop)], layout)[0]
                               for scene, layout, start, stop in zip(
                                   arrays, layouts, packed.entity_offsets[:-1],
                                   packed.entity_offsets[1:], strict=True)])

    expected = individual(encoder, fields)
    actual = encoder.encode_packed(fields, packed)
    assert actual.dtype == dtype
    _assert_arrays(actual, expected, dtype)
    _, direct = value_and_grad(encoder, lambda model:
                              individual(model, fields).astype(mx.float32).square().mean())(encoder)
    _, batched = value_and_grad(encoder, lambda model:
                               model.encode_packed(fields, packed).astype(mx.float32).square().mean())(encoder)
    for (name, left), (other, right) in zip(tree_flatten(direct), tree_flatten(batched), strict=True):
        assert name == other
        assert isinstance(left, mx.array) and isinstance(right, mx.array)
        _assert_arrays(left, right, dtype, gradients=True)
    direct_fields = mx.grad(lambda value: individual(encoder, value).astype(mx.float32).square().mean())(fields)
    packed_fields = mx.grad(lambda value: encoder.encode_packed(value, packed).astype(mx.float32).square().mean())(fields)
    _assert_arrays(direct_fields, packed_fields, dtype, gradients=True)


def _loss(scenes: Sequence[EncodedScene]) -> mx.array:
    return mx.stack([scene.summary.astype(mx.float32).square().mean()
                     + scene.objects.astype(mx.float32).square().mean() for scene in scenes]).mean()


@pytest.mark.parametrize('dtype', [mx.float32, mx.bfloat16])
def test_scene_batch_matches_individual_outputs_and_all_parameter_gradients(dtype: mx.Dtype) -> None:
    vocabulary, arrays, _, refs = _inputs()
    mx.random.seed(117)
    encoder = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=2))
    configure_compute_layers(encoder, dtype)
    expected = [encoder.encode_many([scene], [required])[0]
                for scene, required in zip(arrays, refs, strict=True)]
    actual = encoder.encode_many(arrays, refs)
    for scene, reference in zip(actual, expected, strict=True):
        assert scene.references == reference.references
        assert scene.objects.dtype == scene.summary.dtype == dtype
        _assert_arrays(scene.objects, reference.objects, dtype)
        _assert_arrays(scene.summary, reference.summary, dtype)
    _, direct = value_and_grad(encoder, lambda model: _loss([
        model.encode_many([scene], [required])[0]
        for scene, required in zip(arrays, refs, strict=True)]))(encoder)
    _, batched = value_and_grad(encoder, lambda model: _loss(model.encode_many(arrays, refs)))(encoder)
    for (name, left), (other, right) in zip(tree_flatten(direct), tree_flatten(batched), strict=True):
        assert name == other
        assert isinstance(left, mx.array) and isinstance(right, mx.array)
        _assert_arrays(left, right, dtype, gradients=True)


def test_scene_empty_batch_and_checkpoint_replay() -> None:
    vocabulary, arrays, _, refs = _inputs()
    mx.random.seed(119)
    encoder = QuerySceneEncoder(vocabulary, MLXPolicyConfig(
        dimension=16, scene_heads=2, trace_dimension=64, query_layers=1))
    assert encoder.encode_many([], []) == ()
    _, direct = value_and_grad(encoder, lambda model: _loss(model.encode_many(arrays, refs)))(encoder)
    _, replayed = value_and_grad(encoder, lambda model:
                                _loss(model.encode_many(arrays, refs, recompute=True)))(encoder)
    for (name, left), (other, right) in zip(tree_flatten(direct), tree_flatten(replayed), strict=True):
        assert name == other
        assert isinstance(left, mx.array) and isinstance(right, mx.array)
        _assert_arrays(left, right, mx.float32, gradients=True)

"""Scene numbers are batched once, with sparse real relation counts."""

import pytest
import torch
from torch import Tensor, nn

from encoding.arrays import ArraySceneInput
from encoding.attachment_fusion import prepare_attachment_routing
from encoding.owner_layout import prepare_owner_layout
from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary, batch_arrays
from game.numbers import SHARED_NUMBER_SCALE, DecimalFeatures
from tests.encoding.test_subject_relations import _with_relation


@pytest.mark.parametrize('kind', ['member_of', 'offered_by', 'map_edge'])
def test_relation_numbers_join_field_encoding_once_and_only_real_counts(kind: str) -> None:
    observation = _with_relation(kind)
    vocabulary = Vocabulary.from_observations([observation])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, layers=1)
    array = ArraySceneInput.from_scene(SceneInputAdapter().encode(observation), vocabulary)
    layout = prepare_owner_layout(array, vocabulary)
    routing = prepare_attachment_routing([layout], len(array.references))
    relation_numbers = routing.relations.numbers.quantity[:, 0] * SHARED_NUMBER_SCALE
    for item in (*routing.relations.content, routing.relations.maps):
        if len(item.sources):
            assert len(item.owners) == len(item.number_indices)
            assert (relation_numbers[item.number_indices] > 0).all()
            assert len(item.owners) <= len(item.sources)
    calls: list[int] = []

    def capture(_module: nn.Module, inputs: tuple[object, ...]) -> None:
        packed = inputs[0]
        assert isinstance(packed, DecimalFeatures)
        calls.append(len(packed.status))

    handle = model.fields.number_embedding.register_forward_pre_hook(capture)
    try:
        result = model.forward_arrays([array], layouts=[layout])
    finally:
        handle.remove()
    assert len(calls) == 1
    batch = batch_arrays([array], vocabulary)
    field_count = sum(len(group.locations) * len(group.numbers) for group in batch.groups.values())
    assert calls == [field_count + len(relation_numbers)]
    torch.autograd.backward(result.summaries[..., 0].square().sum())
    gradient = model.fields.number_embedding.projection.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_shared_numbers_recompute_after_weight_update() -> None:
    observation = _with_relation('map_edge')
    vocabulary = Vocabulary.from_observations([observation])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, layers=1)
    scene = SceneInputAdapter().encode(observation)
    values: list[Tensor] = []

    def capture(_module: nn.Module, _inputs: tuple[object, ...], output: Tensor) -> None:
        values.append(output.detach().clone())

    handle = model.fields.number_embedding.register_forward_hook(capture)
    try:
        with torch.no_grad():
            model([scene])
            model.fields.number_embedding.projection.bias.add_(0.5)
            model([scene])
    finally:
        handle.remove()
    assert len(values) == 2
    torch.testing.assert_close(values[1], values[0] + 0.5)

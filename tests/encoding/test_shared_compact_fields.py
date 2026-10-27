"""Shared scalar meaning and compact attributes retain field semantics."""

from dataclasses import replace
from decimal import Decimal

import torch
from torch import Tensor, nn

from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import EntityEncoder, Vocabulary, collate
from game.numbers import DecimalCodec, NumberCodec, SharedNumberEmbedding, shared_number_features
from game.observation import Relation
from game.wire import Availability
from tests.encoding.test_scene_encoder import observations


def test_shared_scalar_coordinates_agree_across_field_scales_and_integer_decimal() -> None:
    statuses = [Availability.KNOWN] * 3 + [Availability.UNKNOWN, Availability.NOT_APPLICABLE]
    integers = [-3, 0, 12, None, None]
    decimal = [Decimal('-3'), Decimal('0'), Decimal('12'), None, None]
    packed = [shared_number_features(NumberCodec(scale).features(integers, statuses),
                                     source_scale=scale) for scale in (10.0, 100.0)]
    packed.append(shared_number_features(DecimalCodec(100.0).features(decimal, statuses),
                                         source_scale=100.0))
    model = SharedNumberEmbedding(13)
    outputs = [model(value) for value in packed]
    for value, output in zip(packed[1:], outputs[1:], strict=True):
        torch.testing.assert_close(value.quantity, packed[0].quantity)
        torch.testing.assert_close(output, outputs[0])
    # Real zero, unknown and inapplicable remain separate semantic states.
    assert not torch.allclose(outputs[0][1], outputs[0][3])
    assert not torch.allclose(outputs[0][3], outputs[0][4])
    nearby = shared_number_features(NumberCodec(10).features(
        [31, 32, 1000, 1001], [Availability.KNOWN] * 4), source_scale=10)
    adjacent = model(nearby)
    assert not torch.equal(adjacent[0], adjacent[1])
    assert not torch.equal(adjacent[2], adjacent[3])
    adjacent.square().sum().backward()
    first = model.projection
    assert isinstance(first, nn.Linear)
    assert first.weight.grad is not None and first.weight.grad.abs().sum() > 0


def test_attribute_identity_amount_binding_survives_compact_set_aggregation() -> None:
    torch.manual_seed(225)
    original = observations()[0]
    attribute = next(entity for entity in original.entities if entity.entity_type == 'attribute')
    context = next(entity.ref for entity in original.entities if entity.entity_type == 'context')
    retained = tuple(entity for entity in original.entities if entity.entity_type != 'attribute')
    refs = {entity.ref for entity in retained}
    edges = tuple(edge for edge in original.relations if edge.source in refs and edge.target in refs)
    first = replace(attribute, ref='a', numbers={'amount': replace(attribute.numbers['amount'], value=5)})
    second = replace(attribute, ref='b', categories={**attribute.categories, 'kind': 'other-attribute'},
                     numbers={'amount': replace(attribute.numbers['amount'], value=19)})
    left = replace(original, entities=(*retained, first, second), relations=(
        *edges, Relation('a', 'attribute_of', context), Relation('b', 'attribute_of', context)))
    right = replace(left, entities=(*retained, replace(first, numbers=second.numbers),
                                    replace(second, numbers=first.numbers)))
    permuted = replace(left, entities=(*retained, second, first))
    vocabulary = Vocabulary.from_observations([left, right])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, layers=1,
                              attribute_dimension=7, identity_embedding_dim=5,
                              category_embedding_dim=3, number_embedding_dim=6).eval()
    adapter = SceneInputAdapter()
    actual = model([adapter.encode(left)])
    swapped = model([adapter.encode(right)])
    reordered = model([adapter.encode(permuted)])
    assert not torch.allclose(actual.summaries, swapped.summaries, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(actual.summaries, reordered.summaries)
    actual.summaries[..., 0].square().sum().backward()
    projection = model.fields.projections['attribute']
    assert isinstance(projection, nn.Linear)
    assert projection.out_features == 7
    assert projection.weight.grad is not None and projection.weight.grad.abs().sum() > 0
    assert model.attribute_projection.weight.grad is not None
    assert len([module for module in model.modules()
                if isinstance(module, SharedNumberEmbedding)]) == 1


def test_attributes_do_not_enter_full_width_object_storage() -> None:
    observation = observations()[0]
    vocabulary = Vocabulary.from_observations([observation])
    model = SceneInputEncoder(vocabulary, dimension=128, heads=4, layers=1, attribute_dimension=19)
    attribute_shapes: list[tuple[int, ...]] = []
    object_shapes: list[tuple[int, ...]] = []

    def attribute(_module: nn.Module, _inputs: tuple[object, ...], output: Tensor) -> None:
        attribute_shapes.append(tuple(output.shape))

    def objects(_module: nn.Module, _inputs: tuple[object, ...], output: Tensor) -> None:
        object_shapes.append(tuple(output.shape))

    handles = (model.fields.projections['attribute'].register_forward_hook(attribute),
               model.main_projection.register_forward_hook(objects))
    try:
        model([SceneInputAdapter().encode(observation)])
    finally:
        for handle in handles:
            handle.remove()
    attribute_count = sum(entity.entity_type == 'attribute' for entity in observation.entities)
    assert attribute_shapes == [(attribute_count, 19)]
    assert object_shapes == [(len(observation.entities) - attribute_count, 128)]
    fields = EntityEncoder(vocabulary, dimension=16, attribute_dimension=9)
    groups = fields.forward_groups(collate([observation], vocabulary))
    assert groups['attribute'].shape == (attribute_count, 9)


def test_bf16_multiscale_inputs_retain_adjacent_common_integers() -> None:
    torch.manual_seed(42)
    values = list(range(-256, 257))
    packed = shared_number_features(NumberCodec(100).features(
        values, [Availability.KNOWN] * len(values)), source_scale=100)
    model = SharedNumberEmbedding(8)
    projected_inputs: list[Tensor] = []

    def capture(_module: nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, Tensor)
        # Linear's autocast conversion is performed after its prehook. Inspect
        # that actual representation, rather than only the FP32 feature tensor.
        projected_inputs.append(value.detach().to(torch.bfloat16))

    hook = model.projection.register_forward_pre_hook(capture)
    try:
        with torch.autocast('cpu', dtype=torch.bfloat16):
            model(packed)
    finally:
        hook.remove()
    numeric = projected_inputs[0][:, -3:]
    assert numeric.shape == (513, 3)
    assert torch.any(numeric[1:] != numeric[:-1], dim=-1).all()
    # These pairs collided independently of weights with the previous clipped
    # raw/10 + BF16 log representation. Input information is preserved now;
    # arbitrary learned projections may still map different inputs to one output.
    for left, right in ((0, 1), (1, 2), (67, 68), (99, 100), (149, 150)):
        assert not torch.equal(numeric[left + 256], numeric[right + 256]), (left, right)

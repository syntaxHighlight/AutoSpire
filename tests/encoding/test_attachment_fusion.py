"""Gated sums preserve ownership, multiplicity and compact attachment storage."""

from dataclasses import replace

import pytest
import torch
from torch import Tensor, nn

from encoding.arrays import ArraySceneInput
from encoding.attachment_fusion import AttachmentGates
from encoding.owner_layout import ATTACHMENT_TYPES, prepare_owner_layout
from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from game.observation import Observation, Relation
from tests.encoding.test_scene_encoder import observations


@pytest.mark.parametrize('dimension,attribute', [(8, 5), (8, 8)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_self_gate_matches_formula_and_backpropagates(
    dimension: int, attribute: int, dtype: torch.dtype,
) -> None:
    torch.manual_seed(611)
    gates = AttachmentGates(dimension, attribute)
    values = torch.randn(9, attribute, dtype=dtype, requires_grad=True)
    module = gates.gates[str(attribute)]
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        actual = gates(values)
        expected = values * module(values).sigmoid()
    torch.testing.assert_close(actual, expected)
    value_gradient, weight_gradient = torch.autograd.grad(
        actual.float().square().sum(), (values, module.get_parameter('weight')))
    assert torch.isfinite(value_gradient).all() and value_gradient.abs().sum() > 0
    assert torch.isfinite(weight_gradient).all() and weight_gradient.abs().sum() > 0
    assert len(gates.gates) == len({dimension, attribute})


def _without_attachments(observation: Observation) -> Observation:
    kept = tuple(entity for entity in observation.entities if entity.entity_type not in ATTACHMENT_TYPES)
    refs = {entity.ref for entity in kept}
    return replace(observation, entities=kept, relations=tuple(
        edge for edge in observation.relations if edge.source in refs and edge.target in refs))


def test_empty_subjects_are_identity_and_skip_gates_and_adapter() -> None:
    observation = _without_attachments(observations()[0])
    model = SceneInputEncoder(Vocabulary.from_observations([observation]), dimension=16, heads=2)
    encoded: list[Tensor] = []
    completed: list[Tensor] = []

    def forbidden(_module: nn.Module, _inputs: tuple[object, ...]) -> None:
        raise AssertionError('empty owner entered attachment computation')

    def fields(_module: nn.Module, _inputs: tuple[object, ...], output: Tensor) -> None:
        encoded.append(output)

    def capture(_module: nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, Tensor)
        completed.append(value)

    handles = (model.attachment_gates.register_forward_pre_hook(forbidden),
               model.attribute_projection.register_forward_pre_hook(forbidden),
               model.main_projection.register_forward_hook(fields),
               model.subject_relations.register_forward_pre_hook(capture))
    try:
        model([SceneInputAdapter().encode(observation)])
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(completed[0], encoded[0], rtol=0, atol=0)
    gradient, = torch.autograd.grad(completed[0].sum(), encoded[0])
    torch.testing.assert_close(gradient, torch.ones_like(gradient), rtol=0, atol=0)


@pytest.mark.parametrize('attribute_dimension', [7, 16])
def test_duplicate_children_double_owner_update_without_affecting_other_owners(
    attribute_dimension: int,
) -> None:
    original = observations()[0]
    attribute = next(entity for entity in original.entities if entity.entity_type == 'attribute')
    context = next(entity.ref for entity in original.entities if entity.entity_type == 'context')
    clean = _without_attachments(original)
    one = replace(clean, entities=(*clean.entities, attribute), relations=(
        *clean.relations, Relation(attribute.ref, 'attribute_of', context)))
    repeated = replace(one, entities=(*one.entities, replace(attribute, ref='duplicate')),
                       relations=(*one.relations, Relation('duplicate', 'attribute_of', context)))
    model = SceneInputEncoder(Vocabulary.from_observations([one]), dimension=16, heads=2,
                              attribute_dimension=attribute_dimension)
    base: list[Tensor] = []
    completed: list[Tensor] = []

    def before(_module: nn.Module, _inputs: tuple[object, ...], output: Tensor) -> None:
        base.append(output)

    def after(_module: nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, Tensor)
        completed.append(value)

    handles = (model.main_projection.register_forward_hook(before),
               model.subject_relations.register_forward_pre_hook(after))
    try:
        model([SceneInputAdapter().encode(one)])
        model([SceneInputAdapter().encode(repeated)])
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(completed[1] - base[1], 2 * (completed[0] - base[0]),
                               rtol=2e-5, atol=5e-7)
    assert (completed[0] - base[0]).abs().sum() > 0
    if attribute_dimension == 16:
        assert isinstance(model.attribute_projection, nn.Identity)


def test_nested_attribute_updates_reach_parent_without_full_width_attribute_storage() -> None:
    observation = observations()[0]
    attribute = next(entity for entity in observation.entities if entity.entity_type == 'attribute')
    child = replace(attribute, ref='nested-child')
    nested = replace(observation, entities=(*observation.entities, child), relations=(
        *observation.relations, Relation(child.ref, 'attribute_of', attribute.ref)))
    vocabulary = Vocabulary.from_observations([nested])
    scene = SceneInputAdapter().encode(nested)
    array = ArraySceneInput.from_scene(scene, vocabulary)
    layout = prepare_owner_layout(array, vocabulary)
    model = SceneInputEncoder(vocabulary, dimension=128, heads=4, layers=1, attribute_dimension=11)
    completed: list[Tensor] = []
    mapped_inputs: list[Tensor] = []

    def capture_completed(_module: nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, Tensor)
        completed.append(value)

    def capture_mapping(_module: nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, Tensor)
        mapped_inputs.append(value)

    handles = (model.subject_relations.register_forward_pre_hook(capture_completed),
               model.attribute_projection.register_forward_pre_hook(capture_mapping))
    try:
        output = model.forward_arrays([array], layouts=[layout])
        torch.autograd.backward(output.summaries[..., 0].square().sum())
    finally:
        for handle in handles:
            handle.remove()
    assert mapped_inputs and all(value.shape[-1] == 11 for value in mapped_inputs)
    assert completed[0].shape == (sum(entity.entity_type != 'attribute' for entity in nested.entities), 128)
    gate = model.attachment_gates.gates['11'].get_parameter('weight')
    assert gate.grad is not None and gate.grad.abs().sum() > 0
    projection = model.fields.projections['attribute'].get_parameter('weight')
    assert projection.grad is not None and projection.grad.abs().sum() > 0


@pytest.mark.parametrize('attribute_dimension', [7, 16])
def test_scene_batches_same_depth_attachment_kinds_by_actual_width(attribute_dimension: int) -> None:
    observation = observations()[0]
    model = SceneInputEncoder(Vocabulary.from_observations([observation]), dimension=16,
                              heads=2, layers=1, attribute_dimension=attribute_dimension)
    widths: list[int] = []

    def capture(_module: nn.Module, inputs: tuple[object, ...]) -> None:
        value = inputs[0]
        assert isinstance(value, Tensor)
        widths.append(value.shape[-1])

    handle = model.attachment_gates.register_forward_pre_hook(capture)
    try:
        model([SceneInputAdapter().encode(observation)])
    finally:
        handle.remove()
    # This fixture has attributes and intents at a single attachment depth.
    # Equal widths share the complete gate execution, including its parameters.
    assert sorted(widths) == sorted({16, attribute_dimension})

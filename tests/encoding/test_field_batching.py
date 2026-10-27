"""Shared field calls preserve the former Scene outputs and parameter gradients."""

import json
from collections.abc import Callable, Sequence
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn

from encoding.scene_encoder import (
    SceneInputEncoder,
    SceneVectors,
    _gather_scene_row_groups,
    _gather_scene_rows,
)
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import (
    IDENTITY_FIELDS,
    LAYOUTS,
    RATIO_FIELDS,
    SCALES,
    EntityBatch,
    EntityEncoder,
    Vocabulary,
)
from game.numbers import NumberFeatures, ratio_features, shared_number_features
from game.observation import Observation, ObservationAdapter, ProtocolError


def _observations(names: tuple[str, ...]) -> list[Observation]:
    adapter = ObservationAdapter(game_build='24724944', ascension=0)
    fixtures = Path(__file__).parents[1] / 'fixtures/protocol'
    return [adapter.encode(json.loads((fixtures / f'{name}.json').read_text())['before'])
            for name in names]


def _legacy_fields(model: EntityEncoder, batch: EntityBatch) -> dict[str, Tensor]:
    device = model.map_act_projection.weight.device
    output: dict[str, Tensor] = {}
    for kind, group in batch.groups.items():
        layout = LAYOUTS[kind]
        categories = group.categories.to(device)
        components = [model.category_embeddings[
            'identity' if f'{kind}:{field}' in IDENTITY_FIELDS else f'{kind}:{field}'
        ](categories[:, i]) for i, field in enumerate(layout.categories)]
        for field in layout.numbers:
            components.append(model.number_embedding(shared_number_features(
                group.numbers[field].to(device), source_scale=SCALES.get(field, 10.0))))
        for numerator, denominator in RATIO_FIELDS.get(kind, ()):
            num, denom = group.numbers[numerator], group.numbers[denominator]
            assert isinstance(num, NumberFeatures) and isinstance(denom, NumberFeatures)
            components.append(ratio_features(num.to(device), denom.to(device)))
        vectors = model.projections[kind](torch.cat(components, dim=-1))
        if kind == 'attribute':
            vectors = torch.nn.functional.silu(vectors)
        locations = group.locations.to(device)
        if kind == 'map_node':
            context = batch.groups.get('context')
            if context is None:
                raise ProtocolError('map coordinates require current Act context')
            act_vectors = model.number_embedding(shared_number_features(
                context.numbers['act'].to(device), source_scale=10.0))
            by_scene = vectors.new_zeros((batch.mask.shape[0], act_vectors.shape[-1]))
            by_scene[context.locations[:, 0].to(device)] = act_vectors.to(by_scene.dtype)
            vectors = vectors + model.map_act_projection(by_scene[locations[:, 0]])
        output[kind] = vectors
    return output


def _legacy_groups(values: Tensor, groups: Sequence[Sequence[Tensor]]) -> tuple[
    tuple[Tensor, Tensor], ...,
]:
    return tuple(_gather_scene_rows(values, indices) for indices in groups)


def _loss(vectors: SceneVectors) -> Tensor:
    return sum((value[..., 0].square().sum() for value in (
        vectors.records, vectors.maps, vectors.attachments, vectors.block_headers, vectors.summaries,
    )), start=vectors.summaries.new_zeros(()))


@pytest.mark.parametrize('checkpointing', [False, True])
@pytest.mark.parametrize('names', [('combat-extended',), ('map',),
                                  ('map', 'combat-extended', 'card-selection')])
def test_combined_fields_and_gather_preserve_full_scene_outputs_and_gradients(
    names: tuple[str, ...], checkpointing: bool,
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(191)
    observations = _observations(names)
    scenes = [SceneInputAdapter().encode(observation) for observation in observations]
    actual_model = SceneInputEncoder(Vocabulary.from_observations(observations), dimension=16,
                                     heads=2, layers=2, loops=2)
    actual_model.activation_checkpointing = checkpointing
    expected_model = deepcopy(actual_model)
    with (
        patch.object(expected_model.fields, 'forward_groups',
                     side_effect=lambda batch: _legacy_fields(expected_model.fields, batch)),
        patch('encoding.scene_encoder._gather_scene_row_groups', side_effect=_legacy_groups),
    ):
        expected = expected_model(scenes)
        torch.autograd.backward(_loss(expected))
    actual = actual_model(scenes)
    torch.autograd.backward(_loss(actual))
    for name in ('records', 'maps', 'attachments', 'block_headers', 'summaries', 'mask', 'map_mask'):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=3e-5, atol=3e-6)
    for (name, parameter), (expected_name, reference) in zip(
        actual_model.named_parameters(), expected_model.named_parameters(), strict=True,
    ):
        assert name == expected_name
        if reference.grad is None:
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None, name
            # Shared lookups and summing owner fields change floating-point
            # reduction order. The longer subject aggregation/SDPA path adds
            # several FP32 ulps; retain a tight absolute gradient tolerance.
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=3e-5, atol=6e-6,
                                       msg=lambda message: f'{name}: {message}')


def test_identity_and_act_modules_run_once_per_scene_batch_and_do_not_cache_values() -> None:
    observations = _observations(('map', 'combat-extended', 'card-selection'))
    scenes = [SceneInputAdapter().encode(observation) for observation in observations]
    model = SceneInputEncoder(Vocabulary.from_observations(observations), dimension=16, heads=2)
    calls: dict[str, int] = {'identity': 0, 'act': 0}

    def capture(name: str) -> Callable[[nn.Module, tuple[object, ...], Tensor], None]:
        def record(_module: nn.Module, _inputs: tuple[object, ...], _output: Tensor) -> None:
            calls[name] += 1
        return record

    def capture_numbers(_module: nn.Module, inputs: tuple[object, ...], _output: Tensor) -> None:
        # Entity fields are concatenated into DecimalFeatures; counts and map
        # relations keep NumberFeatures. Count only the field-level invocation.
        from game.numbers import DecimalFeatures
        if isinstance(inputs[0], DecimalFeatures):
            calls['act'] += 1

    handles = [model.fields.category_embeddings['identity'].register_forward_hook(capture('identity')),
               model.fields.number_embedding.register_forward_hook(capture_numbers)]
    try:
        first = model(scenes)
        torch.autograd.backward(_loss(first))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        second = model(scenes)
        torch.autograd.backward(_loss(second))
    finally:
        for handle in handles:
            handle.remove()
    assert calls == {'identity': 2, 'act': 2}
    assert not torch.equal(first.summaries, second.summaries)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_combined_gather_preserves_padding_duplicates_and_all_empty_groups(dtype: torch.dtype) -> None:
    expected_input = torch.randn(3, 5, 8, dtype=dtype, requires_grad=True)
    actual_input = expected_input.detach().clone().requires_grad_()
    selections: tuple[list[list[int]], ...] = (
        [[4, 1, 4], [], [2]], [[], [3, 1], []], [[], [], []],
    )
    groups = [[torch.tensor(row, dtype=torch.int64) for row in rows] for rows in selections]
    expected = _legacy_groups(expected_input, groups)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = _gather_scene_row_groups(actual_input, groups)
    assert sum(event.count for event in profile.key_averages() if event.key == 'aten::gather') == 1
    for (vectors, mask), (reference, reference_mask) in zip(actual, expected, strict=True):
        torch.testing.assert_close(vectors, reference, rtol=0, atol=0)
        torch.testing.assert_close(mask, reference_mask, rtol=0, atol=0)
    gradients = [torch.randn_like(vectors) for vectors, _ in actual]
    torch.autograd.backward([vectors for vectors, _ in actual], gradients)
    torch.autograd.backward([vectors for vectors, _ in expected], gradients)
    torch.testing.assert_close(actual_input.grad, expected_input.grad)

"""Device batching preserves exact fields and encoder gradients."""

import json
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from torch import Tensor

from encoding.tensors import EntityBatch, EntityEncoder, Vocabulary, collate
from game.observation import CombatAdapter


def _tensors(batch: EntityBatch) -> list[Tensor]:
    tensors = [batch.mask, batch.relations]
    for group in batch.groups.values():
        tensors.extend((group.locations, group.categories))
        for number in group.numbers.values():
            for field in fields(number):
                tensor = getattr(number, field.name)
                assert isinstance(tensor, Tensor)
                tensors.append(tensor)
    return tensors


@pytest.mark.parametrize('device', ['mps', 'cuda'])
def test_device_transfer_preserves_fields_and_encoder_gradients(device: str) -> None:
    available = torch.backends.mps.is_available() if device == 'mps' else torch.cuda.is_available()
    if not available:
        pytest.skip(f'{device} unavailable')
    torch.set_num_threads(2)
    torch.manual_seed(17)
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/combat-extended.json').read_text())
    adapter = CombatAdapter(game_build='24724944', ascension=0)
    observations = [adapter.encode(raw[key]) for key in ('before', 'after')]
    vocabulary = Vocabulary.from_observations(observations)
    source = collate(observations, vocabulary)
    moved = source.to(device)
    assert moved.references == source.references
    assert moved.vocabulary_fingerprint == source.vocabulary_fingerprint
    originals = _tensors(source)
    for expected, actual in zip(originals, _tensors(moved), strict=True):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape
        assert actual.device.type == device
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    # Compare against the CPU reference with identical weights, including
    # gradients through every used integer/decimal field embedding.
    cpu = EntityEncoder(vocabulary, dimension=16)
    accelerated = EntityEncoder(vocabulary, dimension=16).to(device)
    accelerated.load_state_dict(cpu.state_dict())
    expected = cpu(source)
    actual = accelerated(moved)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-4, atol=2e-5)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for first, second in zip(cpu.parameters(), accelerated.parameters(), strict=True):
        if first.grad is None:
            assert second.grad is None
        else:
            assert second.grad is not None
            torch.testing.assert_close(second.grad.cpu(), first.grad, rtol=2e-3, atol=2e-5)

"""Shared field storage retains logical leaves and optimizer update semantics."""

from collections.abc import Callable
from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from encoding.field_storage import FieldParameterStorage
from encoding.number_batching import forward_many
from encoding.number_reference import forward_many as reference_forward
from game.numbers import NumberCodec, SemanticNumberEmbedding
from game.wire import Availability


def test_shared_storage_preserves_leaf_objects_and_only_updates_used_fields() -> None:
    torch.manual_seed(123)
    fields = [SemanticNumberEmbedding(8) for _ in range(4)]
    modules = nn.ModuleList(fields)
    reference = deepcopy(modules)
    identities = [id(parameter) for parameter in modules.parameters()]
    storage = FieldParameterStorage(fields)
    assert identities == [id(parameter) for parameter in modules.parameters()]
    assert len({parameter.untyped_storage().data_ptr() for parameter in modules.parameters()}) == 1
    assert all(parameter.is_leaf for parameter in modules.parameters())
    assert all(parameter.ndim <= 2 for parameter in modules.parameters())
    assert sum(parameter.numel() for parameter in modules.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters())
    packed = NumberCodec(10.).features([1, 5], [Availability.KNOWN] * 2)
    optimizer = torch.optim.AdamW(modules.parameters(), lr=.01, weight_decay=.1)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=.01, weight_decay=.1)
    unused = [parameter.detach().clone() for parameter in modules[3].parameters()]
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        actual = forward_many([(fields[index], packed) for index in (2, 0, 1)])
        expected_fields = [module for module in reference if isinstance(module, SemanticNumberEmbedding)]
        expected = reference_forward([(expected_fields[index], packed) for index in (2, 0, 1)])
        for value, other in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, other)
        torch.autograd.backward([value.square().sum() for value in actual])
        torch.autograd.backward([value.square().sum() for value in expected])
        assert all(parameter.grad is None for parameter in modules[3].parameters())
        optimizer.step()
        reference_optimizer.step()
        for parameter, other in zip(modules.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(parameter, other)
    for parameter, original in zip(modules[3].parameters(), unused, strict=True):
        torch.testing.assert_close(parameter, original, rtol=0, atol=0)
    assert not any(parameter in optimizer.state for parameter in modules[3].parameters())
    assert storage.banks[0].values.untyped_storage().data_ptr() == next(
        modules.parameters()).untyped_storage().data_ptr()


def _optimizers(fields: list[SemanticNumberEmbedding]) -> tuple[torch.optim.Optimizer, ...]:
    matrices = [module.weight for field in fields for module in field.projection
                if isinstance(module, nn.Linear)]
    matrix_ids = {id(parameter) for parameter in matrices}
    others = [parameter for field in fields for parameter in field.parameters()
              if id(parameter) not in matrix_ids]
    return (torch.optim.Muon(matrices, lr=.01, momentum=.95, adjust_lr_fn='original',
                             weight_decay=.01),
            torch.optim.AdamW(others, lr=.0003, weight_decay=.01))


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_multiple_muon_adamw_updates_and_checkpoint_match_independent_reference(
    precision: str, checkpointed: bool,
) -> None:
    torch.manual_seed(552)
    fields = [SemanticNumberEmbedding(8) for _ in range(4)]
    independent = deepcopy(fields)
    storage = FieldParameterStorage(fields)
    actual_optimizers, expected_optimizers = _optimizers(fields), _optimizers(independent)
    packed = NumberCodec(10.).features([0, 3, 2, -4], [Availability.KNOWN] * 4)
    for update in range(3):
        # Field 3 is never active; field 1 becomes unused after its first step.
        active = [2, 0, 1] if update == 0 else [2, 0]
        for optimizer in (*actual_optimizers, *expected_optimizers):
            optimizer.zero_grad(set_to_none=True)

        def encode() -> tuple[torch.Tensor, ...]:
            return forward_many([(fields[index], packed) for index in active])

        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            actual = checkpoint(encode, use_reentrant=False) if checkpointed else encode()
            expected = reference_forward([(independent[index], packed) for index in active])
        gradients = [torch.randn_like(value) for value in actual]
        rtol, atol = (3e-2, 3e-3) if precision == 'bf16' else (3e-6, 3e-7)
        for value, other in zip(actual, expected, strict=True):
            torch.testing.assert_close(value, other, rtol=rtol, atol=atol)
        torch.autograd.backward(actual, gradients)
        torch.autograd.backward(expected, gradients)
        for field, independent_field in zip(fields, independent, strict=True):
            for parameter, reference in zip(field.parameters(), independent_field.parameters(), strict=True):
                assert (parameter.grad is None) == (reference.grad is None)
                if reference.grad is not None:
                    torch.testing.assert_close(parameter.grad, reference.grad, rtol=rtol, atol=atol)
        for optimizer, reference_optimizer in zip(actual_optimizers, expected_optimizers, strict=True):
            optimizer.step()
            reference_optimizer.step()
            actual_state, expected_state = optimizer.state_dict(), reference_optimizer.state_dict()
            assert actual_state['param_groups'] == expected_state['param_groups']
            assert actual_state['state'].keys() == expected_state['state'].keys()
            for index, state in actual_state['state'].items():
                for name, value in state.items():
                    other = expected_state['state'][index][name]
                    if isinstance(value, torch.Tensor):
                        torch.testing.assert_close(value, other, rtol=rtol, atol=atol)
                    else:
                        assert value == other
        for field, independent_field in zip(fields, independent, strict=True):
            for parameter, reference in zip(field.parameters(), independent_field.parameters(), strict=True):
                torch.testing.assert_close(parameter, reference, rtol=rtol, atol=atol)
        assert all(parameter.grad is None for parameter in fields[3].parameters())
        assert all(parameter not in optimizer.state for optimizer in actual_optimizers
                   for parameter in fields[3].parameters())
        assert len(storage.banks) == 1


@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_field_owner_restores_aliases_after_save_load_dtype_and_deepcopy(device: str) -> None:
    import io

    from encoding.tensors import EntityEncoder, Vocabulary
    from tests.encoding.test_scene_encoder import observations

    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('requires MPS')
    dtype = torch.float32 if device == 'mps' else torch.float64
    vocabulary = Vocabulary.from_observations(observations())
    owner = EntityEncoder(vocabulary, dimension=8)
    # Conversion preserves original leaf identities and rebuilds one bank per
    # compatible field layout. Copying and loading then rebuild their own banks.
    identities = [id(parameter) for parameter in owner.parameters()]
    owner.to(device=device, dtype=dtype)
    assert identities == [id(parameter) for parameter in owner.parameters()]
    owner = deepcopy(owner)
    selected = list(owner.field_storage.banks[0].modules[:3])
    expected = [SemanticNumberEmbedding(8).to(device=device, dtype=dtype) for _ in selected]
    for field, reference in zip(selected, expected, strict=True):
        reference.load_state_dict(field.state_dict())
    actual_optimizers, reference_optimizers = _optimizers(selected), _optimizers(expected)
    packed = NumberCodec(10.).features([1, 7], [Availability.KNOWN] * 2)

    def update(fields: list[SemanticNumberEmbedding], optimizers: tuple[torch.optim.Optimizer, ...],
               *, shared: bool) -> None:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        requests = [(field, packed) for field in fields]
        output = forward_many(requests) if shared else reference_forward(requests)
        torch.autograd.backward([value.square().sum() for value in output])
        for optimizer in optimizers:
            optimizer.step()

    update(selected, actual_optimizers, shared=True)
    update(expected, reference_optimizers, shared=False)
    archive = io.BytesIO()
    torch.save({'model': owner.state_dict(),
                'optimizers': [optimizer.state_dict() for optimizer in actual_optimizers]}, archive)
    archive.seek(0)
    saved = torch.load(archive, weights_only=True)
    restored = EntityEncoder(vocabulary, dimension=8).to(device=device, dtype=dtype)
    restored.load_state_dict(saved['model'])
    fields = list(restored.field_storage.banks[0].modules[:3])
    optimizers = _optimizers(fields)
    for optimizer, state in zip(optimizers, saved['optimizers'], strict=True):
        optimizer.load_state_dict(state)
    update(fields, optimizers, shared=True)
    update(expected, reference_optimizers, shared=False)
    for field, reference in zip(fields, expected, strict=True):
        for parameter, other in zip(field.parameters(), reference.parameters(), strict=True):
            rtol, atol = (1e-5, 1e-6) if device == 'mps' else (1e-10, 1e-11)
            torch.testing.assert_close(parameter, other, rtol=rtol, atol=atol)
    for bank in restored.field_storage.banks:
        pointers = {parameter.untyped_storage().data_ptr()
                    for field in bank.modules for parameter in field.parameters()}
        assert pointers == {bank.values.untyped_storage().data_ptr()}
        intervals = sorted((parameter.storage_offset(), parameter.storage_offset() + parameter.numel())
                           for field in bank.modules for parameter in field.parameters())
        assert all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))


class _NoParameterCopies(TorchDispatchMode):
    def __init__(self, pointers: set[int]) -> None:
        # TorchDispatchMode's public initializer is untyped in PyTorch.
        super().__init__()  # type: ignore[no-untyped-call]
        self.pointers = pointers

    def __torch_dispatch__(self, func: Callable[..., object], types: tuple[type[object], ...],
                           args: tuple[object, ...] = (),
                           kwargs: dict[str, object] | None = None) -> object:
        if func == torch.ops.aten.clone.default:
            value = args[0]
            assert isinstance(value, torch.Tensor)
            assert value.untyped_storage().data_ptr() not in self.pointers, 'parameter copy'
        if func in (torch.ops.aten.cat.default, torch.ops.aten.stack.default):
            tensors = args[0]
            assert isinstance(tensors, (list, tuple))
            for value in tensors:
                assert isinstance(value, torch.Tensor)
                assert value.untyped_storage().data_ptr() not in self.pointers, 'parameter assembly'
        return func(*args, **(kwargs or {}))


def test_repeated_numeric_forwards_do_not_copy_or_assemble_parameter_tensors() -> None:
    fields = [SemanticNumberEmbedding(8) for _ in range(3)]
    storage = FieldParameterStorage(fields)
    packed = NumberCodec(10.).features([1, 2], [Availability.KNOWN] * 2)
    bank_pointers = {bank.values.untyped_storage().data_ptr() for bank in storage.banks}
    identities = [id(parameter) for field in fields for parameter in field.parameters()]
    with _NoParameterCopies(bank_pointers):
        requests = [(field, packed) for field in fields]
        for _ in range(2):
            output = forward_many(requests)
            torch.autograd.backward([value.sum() for value in output])
        # The independent reference deliberately assembles weights; the guard
        # catches that baseline as well as implicit vmap embedding clones.
        with pytest.raises(AssertionError, match='parameter assembly'):
            reference_forward(requests)
    assert identities == [id(parameter) for field in fields for parameter in field.parameters()]

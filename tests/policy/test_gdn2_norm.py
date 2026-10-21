"""GDN-2 output fusion preserves head-local RMSNorm and native cast boundaries."""

from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from copy import deepcopy
from types import MethodType
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

import policy.gdn2_trace as gdn2_trace
from policy.gdn2_norm import gdn2_output_norm_gate
from policy.gdn2_trace import GDN2TraceBackbone, GDN2TraceConfig


def _reference(output: Tensor, gate: Tensor, norm: LlamaRMSNorm) -> Tensor:
    normalized = norm(output)
    assert isinstance(normalized, Tensor)
    return normalized * torch.nn.functional.silu(gate)


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('dtype,gate_dtype', [
    (torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16),
    (torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32),
])
@pytest.mark.parametrize('dimension', [3, 32, 96])
def test_fused_norm_gate_matches_native_outputs_and_all_gradients(
    device: str, dtype: torch.dtype, gate_dtype: torch.dtype, dimension: int,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(571)
    output = torch.randn(2, 7, 3, dimension, dtype=dtype, device=device)
    output[0, 0] = 0
    output[1, 0] *= 1e-4
    output.requires_grad_()
    gate = (torch.randn(output.shape, dtype=gate_dtype, device=device) * 4).requires_grad_()
    original, original_gate = output.detach().clone().requires_grad_(), gate.detach().clone().requires_grad_()
    norm = LlamaRMSNorm(dimension, eps=1e-5).to(device)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(-1.3, 1.7, dimension, device=device))
    reference_norm = deepcopy(norm)
    actual = gdn2_output_norm_gate(output, gate, norm, 1e-5)
    expected = _reference(original, original_gate, reference_norm)
    assert actual.dtype == expected.dtype == torch.float32
    coefficients = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * coefficients).sum(), (output, gate, norm.weight))
    expected_grads = torch.autograd.grad((expected * coefficients).sum(),
                                         (original, original_gate, reference_norm.weight))
    atol, rtol = (0.0, 0.0) if device == 'cpu' else (2e-5, 2e-5)
    if device == 'mps' and torch.bfloat16 in (dtype, gate_dtype):
        atol, rtol = 0.02, 0.02
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    for name, left, right in zip(('output', 'gate', 'weight'), actual_grads, expected_grads, strict=True):
        assert left.dtype == right.dtype
        torch.testing.assert_close(left, right, atol=atol, rtol=rtol,
                                   msg=lambda message: f'{name}: {message}')


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('mode', ['empty', 'strided', 'weight-bf16', 'hook'])
def test_unsupported_fusion_paths_preserve_native_rmsnorm(device: str, mode: str) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    output = torch.randn(2, 3, 32, device=device, requires_grad=True)
    gate = torch.randn_like(output, requires_grad=True)
    norm = LlamaRMSNorm(32, eps=1e-5).to(device)
    calls: list[bool] = []
    if mode == 'empty':
        output, gate = output[:, :0], gate[:, :0]
    elif mode == 'strided':
        output, gate = output.transpose(0, 1), gate.transpose(0, 1)
    elif mode == 'weight-bf16':
        norm.to(dtype=torch.bfloat16)
    else:
        norm.register_forward_hook(lambda *_: calls.append(True))
    expected = _reference(output, gate, norm)
    actual = gdn2_output_norm_gate(output, gate, norm, 1e-5)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if mode == 'hook':
        assert calls == [True, True]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='MPS is unavailable')
@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('compiled', [False, True])
def test_norm_gate_compile_and_checkpoint_match_native(amp: bool, compiled: bool) -> None:
    torch.manual_seed(517)
    dtype = torch.bfloat16 if amp else torch.float32
    output = torch.randn(2, 9, 2, 32, device='mps', dtype=dtype, requires_grad=True)
    gate = torch.randn_like(output, requires_grad=True)
    norm = LlamaRMSNorm(32, eps=1e-5).to('mps')

    def operation(value: Tensor, selected: Tensor) -> Tensor:
        return gdn2_output_norm_gate(value, selected, norm, 1e-5)

    function: Callable[[Tensor, Tensor], Tensor] = operation
    if compiled:
        function = torch.compile(function, backend='aot_eager', fullgraph=True)
    actual = checkpoint(function, output, gate, use_reentrant=False)
    expected = _reference(output, gate, norm)
    actual_grads = torch.autograd.grad(actual.square().mean(), (output, gate, norm.weight))
    expected_grads = torch.autograd.grad(expected.square().mean(), (output, gate, norm.weight))
    tolerance = 0.02 if amp else 2e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for left, right in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(left, right, rtol=tolerance, atol=tolerance)


def test_gdn2_ffn_fusion_preserves_modules_weights_and_cpu_behavior() -> None:
    torch.manual_seed(151)
    model = GDN2TraceBackbone(dimension=16, heads=2, layers=1, loops=1, max_tokens=32,
                              key_dimension=3, value_dimension=5)
    layer = model.layers[0]
    mlp = layer.get_submodule('mlp')
    constructor: Callable[[GDN2TraceConfig], torch.nn.Module] = LlamaMLP
    reference = constructor(model.config)
    reference.load_state_dict(mlp.state_dict())
    assert mlp.state_dict().keys() == reference.state_dict().keys()
    assert dict(mlp.named_modules()).keys() == dict(reference.named_modules()).keys()
    values = torch.randn(2, 3, 16, requires_grad=True)
    expected = reference(values)
    actual = mlp(values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert 'layers.0.mixer.o_norm.weight' in model.state_dict()
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('mode', ['hook', 'replacement', 'inplace'])
def test_gdn2_ffn_preserves_activation_hooks_replacements_and_inplace(
    device: str, mode: str,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(1138)
    model = GDN2TraceBackbone(dimension=16, heads=2, layers=1, loops=1, max_tokens=32,
                              key_dimension=3, value_dimension=5).to(device)
    mlp = model.layers[0].get_submodule('mlp')
    calls: list[bool] = []

    def hook(module: torch.nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> Tensor:
        calls.append(True)
        return output * 0.5 + 1

    if mode == 'hook':
        mlp.get_submodule('act_fn').register_forward_hook(hook)
    else:
        mlp.set_submodule('act_fn', torch.nn.Tanh() if mode == 'replacement'
                          else torch.nn.SiLU(inplace=True))
    original = deepcopy(mlp)
    values = torch.randn(2, 3, 16, device=device, requires_grad=True)
    expected_values = values.detach().clone().requires_grad_()
    actual = mlp(values)
    with patch.object(original, 'forward', MethodType(LlamaMLP.forward, original)):
        expected = original(expected_values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradients = torch.autograd.grad(actual.square().mean(), (values, *mlp.parameters()))
    references = torch.autograd.grad(expected.square().mean(), (expected_values, *original.parameters()))
    for left, right in zip(gradients, references, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    if mode == 'hook':
        assert calls == [True, True]


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('amp', [False, True])
@pytest.mark.parametrize('checkpointed', [False, True])
def test_fused_trace_matches_native_outputs_all_parameters_and_input_gradients(
    device: str, amp: bool, checkpointed: bool,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(138)
    torch.set_num_threads(2)
    model = GDN2TraceBackbone(dimension=16, heads=2, layers=1, loops=2, max_tokens=32,
                              key_dimension=3, value_dimension=5, chunk_size=4).to(device)
    model.activation_checkpointing = checkpointed
    reference = deepcopy(model)
    inputs = torch.randn(2, 9, 16, device=device, requires_grad=True)
    original = inputs.detach().clone().requires_grad_()
    padding = torch.zeros(2, 9, dtype=torch.bool, device=device)
    padding[0, -2:] = True
    with torch.autocast(device, dtype=torch.bfloat16) if amp else nullcontext():
        actual = model(inputs, padding)
        loss = actual.square().mean() + actual[..., 0].mean()
    gradients = torch.autograd.grad(loss, (inputs, *model.parameters()))

    def original_norm(value: Tensor, gate: Tensor, norm: torch.nn.Module, epsilon: float) -> Tensor:
        normalized = norm(value)
        assert isinstance(normalized, Tensor)
        return normalized * torch.nn.functional.silu(gate)

    with ExitStack() as stack:
        stack.enter_context(patch.object(gdn2_trace, 'gdn2_output_norm_gate', original_norm))
        for layer in reference.layers:
            stack.enter_context(patch.object(layer.mlp, 'forward', MethodType(LlamaMLP.forward,
                                                                            layer.mlp)))
        with torch.autocast(device, dtype=torch.bfloat16) if amp else nullcontext():
            expected = reference(original, padding)
            expected_loss = expected.square().mean() + expected[..., 0].mean()
        reference_gradients = torch.autograd.grad(expected_loss, (original, *reference.parameters()))
    atol, rtol = (0.0, 0.0) if device == 'cpu' else ((0.003, 0.03) if amp else (2e-5, 2e-4))
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(loss, expected_loss, atol=atol, rtol=rtol)
    names = ('input', *(name for name, _ in model.named_parameters()))
    for name, gradient, expected_gradient in zip(names, gradients, reference_gradients, strict=True):
        torch.testing.assert_close(gradient, expected_gradient, atol=atol, rtol=rtol,
                                   msg=lambda message: f'{name}: {message}')

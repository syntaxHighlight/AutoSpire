"""Trace keeps BF16 activations and FP32 training/state precision boundaries."""

import pytest
import torch
from torch import Tensor, nn
from transformers.cache_utils import DynamicLayer
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from policy.gdn2_trace import GDN2TraceBackbone, GDN2TraceCache
from policy.trace_backbone import TraceBackbone, TraceCache, TraceRMSNorm, trace_compute_input


def _model(backend: str) -> TraceBackbone | GDN2TraceBackbone:
    torch.set_num_threads(2)
    if backend == 'gdn2':
        return GDN2TraceBackbone(dimension=16, heads=2, layers=2, loops=2,
                                 max_tokens=32, key_dimension=5, value_dimension=7,
                                 chunk_size=4)
    return TraceBackbone(dimension=16, heads=2, layers=2, loops=2, max_tokens=32)


def test_trace_norm_preserves_master_weight_keys_and_fp32_statistics() -> None:
    norm, reference = TraceRMSNorm(16), LlamaRMSNorm(16)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.7, 1.3, 16))
    reference.load_state_dict(norm.state_dict(), strict=True)
    assert tuple(norm.state_dict()) == ('weight',)
    # Large activations exercise the statistics path without changing the
    # expected result's explicit BF16 rounding boundaries.
    inputs = (torch.randn(2, 16) * 1e10).bfloat16().requires_grad_()
    actual = norm(inputs)
    expected = reference(inputs).to(inputs.dtype)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert norm.weight.grad is not None and norm.weight.grad.dtype == torch.float32


def test_fp16_norm_and_autocast_input_preserve_existing_behavior() -> None:
    norm, reference = TraceRMSNorm(16), LlamaRMSNorm(16)
    reference.load_state_dict(norm.state_dict())
    inputs = torch.randn(2, 16).half()
    torch.testing.assert_close(norm(inputs), reference(inputs), rtol=0, atol=0)
    master = inputs.float()
    with torch.autocast('cpu', dtype=torch.float16):
        assert trace_compute_input(master) is master


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_bf16_trace_keeps_layer_activations_low_precision_and_finite_gradients(
    backend: str, device: str,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(829)
    model = _model(backend).to(device)
    inputs = torch.randn(2, 7, 16, device=device, requires_grad=True)
    padding = torch.zeros(2, 7, device=device, dtype=torch.bool)
    padding[0, 4:] = True
    layer_dtypes: list[torch.dtype] = []

    def capture(module: nn.Module, args: tuple[object, ...], output: object) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        assert isinstance(hidden, Tensor)
        layer_dtypes.append(hidden.dtype)

    hooks = [layer.register_forward_hook(capture) for layer in model.layers]
    try:
        with torch.autocast(device, dtype=torch.bfloat16):
            output = model(inputs, padding)
            loss = (output.float() * torch.randn_like(inputs)).sum()
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    assert output.dtype == torch.bfloat16
    assert layer_dtypes == [torch.bfloat16] * (len(model.layers) * model.loops)
    assert torch.count_nonzero(output[padding]) == 0
    assert inputs.grad is not None and inputs.grad.dtype == torch.float32
    assert torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad[padding]) == 0
    for parameter in model.parameters():
        assert parameter.dtype == torch.float32
        assert parameter.grad is not None and parameter.grad.dtype == torch.float32
        assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize('backend', ['sdpa', 'gdn2'])
@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_bf16_trace_online_chunks_and_crop_match_full_history(
    backend: str, device: str,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(831)
    model = _model(backend).to(device).eval()
    inputs = torch.randn(1, 7, 16, device=device)
    padding = torch.zeros(1, 7, device=device, dtype=torch.bool)
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        expected = model(inputs, padding)
        cache = model.new_cache()
        first = model.incremental(inputs[:, :3], cache)
        second = model.incremental(inputs[:, 3:].bfloat16(), cache)
        actual = torch.cat((first, second), dim=1)
        assert actual.dtype == expected.dtype == torch.bfloat16
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.03)
        cache.crop(4)
        replayed = model.incremental(inputs[:, 4:], cache)
        torch.testing.assert_close(replayed, expected[:, 4:], atol=0.03, rtol=0.03)
        if isinstance(cache, GDN2TraceCache):
            assert cache._states is not None
            assert all(state.dtype == torch.float32 for loop in cache._states for state in loop)
        else:
            assert isinstance(cache, TraceCache)
            for loop in cache._loops:
                for layer in loop.layers:
                    assert isinstance(layer, DynamicLayer)
                    assert isinstance(layer.keys, Tensor)
                    assert layer.keys.dtype == torch.bfloat16

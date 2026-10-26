"""Scene and Trace share the HF RMSNorm statistics and rounding contract."""

import pytest
import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from encoding.normalization import RMSNorm
from encoding.scene_encoder import SceneInputEncoder, SceneTransformerLayer
from encoding.tensors import Vocabulary
from policy.trace_backbone import TraceRMSNorm


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('affine', [False, True])
def test_shared_rmsnorm_matches_hf_values_and_gradients(dtype: torch.dtype, affine: bool) -> None:
    torch.manual_seed(193)
    norm = RMSNorm(16, elementwise_affine=affine)
    reference = LlamaRMSNorm(16, eps=1e-6)
    if affine:
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(0.7, 1.3, 16))
            reference.weight.copy_(norm.weight)
    else:
        reference.weight.requires_grad_(False)
        assert not tuple(norm.parameters())
        assert not norm.state_dict()
    # A nonzero mean distinguishes RMS normalization from LayerNorm.
    inputs = (torch.randn(2, 3, 16) + 4).to(dtype).requires_grad_()
    other = inputs.detach().clone().requires_grad_()
    actual = norm(inputs)
    expected = reference(other).to(dtype)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    gradient = torch.randn_like(actual)
    torch.autograd.backward(actual, gradient)
    torch.autograd.backward(expected, gradient)
    torch.testing.assert_close(inputs.grad, other.grad, rtol=0, atol=0)
    if affine:
        torch.testing.assert_close(norm.weight.grad, reference.weight.grad, rtol=0, atol=0)


def test_scene_and_trace_use_one_rmsnorm_implementation() -> None:
    assert TraceRMSNorm is RMSNorm
    model = SceneInputEncoder(Vocabulary({}, ()), dimension=16, heads=2, layers=2)
    norms: list[nn.Module] = [model.input_norm, model.output_norm]
    for layer in model.interaction.layers:
        assert isinstance(layer, SceneTransformerLayer)
        norms.extend((layer.norm1, layer.norm2))
    assert all(isinstance(norm, RMSNorm) and norm.variance_epsilon == 1e-6 for norm in norms)

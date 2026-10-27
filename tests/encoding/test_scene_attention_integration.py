"""The new backend seam retains the established Transformer layer mathematics."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from encoding.scene_encoder import SceneTransformerLayer


@pytest.mark.parametrize('amp', [False, True])
def test_explicit_qkv_path_matches_transformer_layer_and_gradients(amp: bool) -> None:
    torch.manual_seed(731)
    layer = SceneTransformerLayer(16, 2, 48).train()
    reference = deepcopy(layer)
    x = torch.randn(2, 9, 16, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    valid = torch.ones(2, 9, dtype=torch.bool)
    valid[0, 5:] = False
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        actual = layer(x, src_key_padding_mask=~valid)
        expected: torch.Tensor = nn.TransformerEncoderLayer.forward(
            reference, other, src_key_padding_mask=~valid)
    tol = 0.015 if amp else 3e-6
    torch.testing.assert_close(actual[valid], expected[valid], rtol=tol, atol=tol)
    dy = torch.randn_like(actual).masked_fill(~valid[..., None], 0)
    torch.autograd.backward(actual, dy)
    torch.autograd.backward(expected, dy)
    torch.testing.assert_close(x.grad, other.grad, rtol=tol * 3, atol=tol * 3)
    for left, right in zip(layer.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=tol * 3, atol=tol * 3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires native MPS')
@pytest.mark.parametrize('backend', ['sdpa', 'tilelang'])
@pytest.mark.parametrize('advantage_strength', [0.0, 1.0])
def test_mps_bf16_public_update_and_batched_decoding(
    backend: str, advantage_strength: float,
) -> None:
    from encoding.tensors import Vocabulary
    from policy.scene_trace import PolicySession, SceneTraceConfig, SceneTracePolicy
    from tests.training.test_value_training import _step
    from training.trainer import update

    if backend == 'tilelang':
        pytest.importorskip('tilelang')
    steps = (_step('card-selection'), _step('card-bundles'), _step('terminal', victory=True))
    vocabulary = Vocabulary.from_observations(step.observation for step in steps)
    model = SceneTracePolicy(SceneTraceConfig(
        vocabulary, dimension=32, heads=2, scene_layers=2, scene_loops=2,
        trace_layers=1, trace_heads=2, summary_tokens=2)).to('mps')
    model.set_scene_attention_backend(backend)
    model.set_activation_checkpointing(True)
    model.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    before = model.scene.interaction.layers[0].self_attn.in_proj_weight.detach().clone()
    report = update(model, [torch.optim.SGD(model.parameters(), lr=0.001)],
                    [[steps]], precision='bf16', advantage_strength=advantage_strength)
    assert report['effective_actions'] > 0
    assert torch.isfinite(torch.tensor(report['loss']))
    assert not torch.equal(before, model.scene.interaction.layers[0].self_attn.in_proj_weight)
    model.eval()
    sessions = [PolicySession(model, precision='bf16', seed=i) for i in range(2)]
    actions, probabilities = PolicySession.act_batch(
        sessions, [step.observation for step in steps[:2]], [step.space for step in steps[:2]])
    assert len(actions) == 2 and torch.isfinite(probabilities).all()
    for action, step in zip(actions, steps[:2], strict=True):
        step.space.command(action, revision=step.space.revision)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires native MPS')
def test_mps_compiled_scene_separates_equal_batch_and_token_axes() -> None:
    """Equal runtime axes must not alias before SDPA's reshape/reduction lowering."""
    from torch.utils.checkpoint import checkpoint

    from encoding.scene_encoder import SceneInputEncoder
    from encoding.tensors import Vocabulary

    torch.manual_seed(183)
    reference = SceneInputEncoder(Vocabulary({}, ()), dimension=128, heads=4,
                                 layers=1, summary_tokens=4).to('mps')
    compiled = deepcopy(reference)
    compiled.set_compilation(True)
    try:
        for batch, length in ((32, 32), (32, 64), (1, 64), (6, 10)):
            reference.zero_grad(set_to_none=True)
            compiled.zero_grad(set_to_none=True)
            inputs = torch.randn(batch, length, 128, device='mps', dtype=torch.bfloat16,
                                 requires_grad=True)
            other = inputs.detach().clone().requires_grad_()
            valid = torch.ones(batch, length, device='mps', dtype=torch.bool)
            valid[0, length // 2:] = False
            with torch.autocast('mps', dtype=torch.bfloat16):
                expected = reference._interaction_stack(inputs, valid)
                actual = checkpoint(compiled._interaction_stack, other, valid,
                                    use_reentrant=False)
            torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.025)
            dy = torch.randn_like(actual)
            torch.autograd.backward(expected, dy)
            torch.autograd.backward(actual, dy)
            torch.testing.assert_close(other.grad, inputs.grad, rtol=0.04, atol=0.04)
            left = reference.interaction.layers[0].self_attn.in_proj_weight.grad
            right = compiled.interaction.layers[0].self_attn.in_proj_weight.grad
            assert left is not None and right is not None
            torch.testing.assert_close(right, left, rtol=0.04, atol=0.3)
    finally:
        torch._dynamo.reset()

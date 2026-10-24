"""BF16 Scene activation boundaries retain FP32 training state."""

import pytest
import torch

from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInputAdapter
from encoding.tensors import Vocabulary
from tests.encoding.test_scene_encoder import observations


@pytest.mark.parametrize('checkpointed', [False, True])
@pytest.mark.parametrize('injected', [False, True])
def test_bf16_scene_keeps_low_precision_stream_and_fp32_gradients(
    checkpointed: bool, injected: bool,
) -> None:
    torch.manual_seed(17)
    obs = observations()
    model = SceneInputEncoder(Vocabulary.from_observations(obs), dimension=16, heads=2,
                              layers=2, loops=2)
    model.activation_checkpointing = checkpointed
    with torch.autocast('cpu', dtype=torch.bfloat16):
        if injected:
            summaries, records = model.forward_tokens(torch.randn(2, 3, 16))
        else:
            result = model([SceneInputAdapter().encode(item) for item in obs])
            summaries, records = result.summaries, result.records
        assert summaries.dtype == records.dtype == torch.bfloat16
        loss = ((summaries.float() * torch.randn_like(summaries.float())).mean()
                + (records.float() * torch.randn_like(records.float())).mean())
    torch.autograd.backward(loss)
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(gradient.dtype == torch.float32 and torch.isfinite(gradient).all()
               for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0

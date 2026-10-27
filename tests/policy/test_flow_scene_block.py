"""Flow's Scene block contract and checkpoint architecture boundary."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.normalization import RMSNorm
from encoding.scene_encoder import SceneTransformerLayer
from game.observation import ProtocolError
from policy.discrete_flow import FlowActionHead
from policy.scene_trace import SceneTracePolicy
from tests.policy.test_complete_actions import ordinary_target_step
from tests.policy.test_scene_trace import policy


def test_flow_owns_independently_initialized_scene_blocks_at_production_width() -> None:
    step, *_ = ordinary_target_step()
    model = SceneTracePolicy(replace(policy(step).policy_config, action_mode='flow',
                                     action_head_dimension=192, action_heads=8, flow_layers=2))
    assert model.flow_head is not None
    layers = tuple(model.flow_head.layers)
    assert len(layers) == 2
    scene_parameters = {id(parameter) for parameter in model.scene.parameters()}
    for layer in layers:
        assert isinstance(layer, SceneTransformerLayer)
        assert layer.attention_backend == 'sdpa'
        assert layer.self_attn.num_heads == 8
        assert layer.linear1.weight.shape == (512, 192)
        assert layer.value.weight.shape == (512, 192)
        assert isinstance(layer.norm1, RMSNorm) and isinstance(layer.norm2, RMSNorm)
        assert layer.residual_scale == 1.0
        assert not scene_parameters & {id(parameter) for parameter in layer.parameters()}
    for left, right in zip(layers[0].parameters(), layers[1].parameters(), strict=True):
        assert left.data_ptr() != right.data_ptr()
    assert not torch.equal(layers[0].linear1.weight, layers[1].linear1.weight)


def test_flow_valid_slots_ignore_padded_noisy_slots_with_finite_backward() -> None:
    torch.manual_seed(17)
    head = FlowActionHead(192, 16, 32, 8, 2)
    contexts = torch.randn(1, 32, requires_grad=True)
    candidates = torch.randn(1, 5, 192, requires_grad=True)
    objects = torch.randn(1, 2, 192, requires_grad=True)
    times = torch.tensor([0.4])
    roles = torch.tensor([[0, 1, 2, 3]])
    valid = torch.tensor([[True, True, False, False]])
    categories = torch.ones((1, 4, 5), dtype=torch.bool)
    category_valid = categories.clone()
    category_valid[:, :, -1] = False
    object_valid = torch.tensor([[True, False]])
    noisy = torch.tensor([[0, 1, 2, 3]])
    left = head(contexts, candidates, category_valid, roles, valid, noisy, times,
                objects, object_valid)
    changed = torch.tensor([[0, 1, 4, 0]])
    right = head(contexts, candidates, category_valid, roles, valid, changed, times,
                 objects, object_valid)
    # Batch padding is external to the scene. Changing it cannot change real slots.
    torch.testing.assert_close(left[:, :2], right[:, :2], rtol=0, atol=0)
    assert torch.isneginf(left[:, :, -1]).all()
    left[:, :2, :-1].square().mean().backward()
    for value in (contexts, candidates, objects):
        assert value.grad is not None and torch.isfinite(value.grad).all()
    assert objects.grad is not None
    torch.testing.assert_close(objects.grad[:, 1], torch.zeros_like(objects.grad[:, 1]))
    for parameter in head.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize('architecture', ['scene-trace-flow-v1', None])
def test_flow_rejects_previous_or_missing_architecture_before_loading_weights(
    tmp_path: Path, architecture: str | None,
) -> None:
    step, *_ = ordinary_target_step()
    model = SceneTracePolicy(replace(policy(step).policy_config, action_mode='flow'))
    model.save_pretrained(tmp_path)
    path = tmp_path / 'config.json'
    config = json.loads(path.read_text())
    if architecture is None:
        del config['architecture']
    else:
        config['architecture'] = architecture
    path.write_text(json.dumps(config))
    (tmp_path / 'model.pt').unlink()
    with pytest.raises(ProtocolError, match='incompatible Scene/Trace checkpoint'):
        SceneTracePolicy.from_pretrained(tmp_path)

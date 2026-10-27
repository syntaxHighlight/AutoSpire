"""Scene interaction retains object-specific inputs through contextual mixing."""

import math

import pytest
import torch
from torch import Tensor, nn

from encoding.scene_encoder import SceneInputEncoder, SceneTransformerLayer
from encoding.tensors import Vocabulary


def test_scene_layers_have_independent_initial_values_and_depth_scaled_updates() -> None:
    torch.manual_seed(461)
    model = SceneInputEncoder(Vocabulary({}, ()), dimension=16, heads=2, layers=3, loops=2)
    layers = model.interaction.layers
    for left, right in zip(layers, layers[1:]):
        assert isinstance(left, SceneTransformerLayer) and isinstance(right, SceneTransformerLayer)
        assert left.self_attn.in_proj_weight is not right.self_attn.in_proj_weight
        assert not torch.equal(left.self_attn.in_proj_weight, right.self_attn.in_proj_weight)
        assert not torch.equal(left.linear1.weight, right.linear1.weight)
    assert all(layer.norm_first for layer in layers)
    assert all(layer.residual_scale == pytest.approx(1 / math.sqrt(12)) for layer in layers)


class _CollapsedContext(SceneTransformerLayer):
    """A stack whose contextual output deliberately loses all row identity."""

    def __init__(self) -> None:
        super().__init__(8, 2, 24)

    def forward(self, src: Tensor, src_mask: Tensor | None = None,
                src_key_padding_mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        return src.mean(dim=1, keepdim=True).expand_as(src)


def test_direct_input_path_retains_distinct_rows_and_gradients_when_context_collapses() -> None:
    model = SceneInputEncoder(Vocabulary({}, ()), dimension=8, heads=2, layers=1)
    model.interaction.layers = nn.ModuleList([_CollapsedContext()])
    inputs = torch.tensor([[[1., 0., 0., 0., 0., 0., 0., 0.],
                            [0., 1., 0., 0., 0., 0., 0., 0.]]], requires_grad=True)
    actual = model._tensor_interaction(inputs, None, None)
    expected_difference = (model.input_norm(inputs[:, 0])
                           - model.input_norm(inputs[:, 1])) / math.sqrt(2)
    torch.testing.assert_close(actual[:, 0] - actual[:, 1], expected_difference)
    assert not torch.equal(actual[:, 0], actual[:, 1])
    torch.autograd.backward((actual[:, 0, 0] - actual[:, 1, 0]).sum())
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert inputs.grad[:, 0].abs().sum() > 0
    assert inputs.grad[:, 1].abs().sum() > 0


@pytest.mark.parametrize('amp', [False, True])
def test_deep_scene_preserves_distinct_tokens_and_isolates_padding(amp: bool) -> None:
    torch.manual_seed(537)
    model = SceneInputEncoder(Vocabulary({}, ()), dimension=16, heads=2, layers=8, loops=4)
    inputs = torch.randn(2, 12, 16, requires_grad=True)
    valid = torch.ones(2, 12, dtype=torch.bool)
    valid[0, 8:] = False
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
        output = model._run_interaction(inputs, ~valid, valid)
    assert output.dtype == (torch.bfloat16 if amp else torch.float32)
    assert torch.isfinite(output).all()
    assert torch.count_nonzero(output[~valid]) == 0
    distinct = output[0, :8].float()
    distances = torch.pdist(distinct)
    assert distances.min() > 0.1
    # Both independently normalized paths start with unit affine scale.
    assert output[valid].float().square().mean(-1).sqrt().max() <= math.sqrt(2) + 0.02
    torch.autograd.backward(output[..., 0].sum())
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert inputs.grad[valid].abs().sum() > 0
    assert torch.count_nonzero(inputs.grad[~valid]) == 0

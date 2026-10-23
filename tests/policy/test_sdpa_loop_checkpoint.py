"""SDPA Trace recomputes whole shared stack passes while preserving inference state."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from policy.trace_backbone import TraceBackbone


@pytest.mark.parametrize('autocast', [False, True])
def test_loop_boundary_count_and_all_gradients(autocast: bool) -> None:
    torch.manual_seed(714)
    torch.set_num_threads(2)
    reference = TraceBackbone(dimension=16, heads=2, layers=3, loops=2, max_tokens=32)
    model = deepcopy(reference)
    model.activation_checkpointing = True
    inputs = torch.randn(2, 7, 16, requires_grad=True)
    expected_inputs = inputs.detach().clone().requires_grad_()
    padding = torch.tensor([[False] * 7, [False] * 4 + [True] * 3])
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        expected = reference(expected_inputs, padding)
        with patch('policy.trace_backbone.checkpoint', wraps=checkpoint) as regions:
            actual = model(inputs, padding)
            assert regions.call_count == model.loops
            assert all(call.args[0].func == model._forward_loop for call in regions.call_args_list)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual[1, 4:].count_nonzero() == 0
    gradients = torch.autograd.grad(actual.square().sum(), (inputs, *model.parameters()))
    targets = torch.autograd.grad(expected.square().sum(),
                                  (expected_inputs, *reference.parameters()))
    for gradient, target in zip(gradients, targets, strict=True):
        torch.testing.assert_close(gradient, target, atol=2e-6, rtol=2e-5)
    assert model.state_dict().keys() == reference.state_dict().keys()


def test_enabled_loop_checkpoint_does_not_change_initial_or_incremental_cache() -> None:
    torch.manual_seed(715)
    model = TraceBackbone(dimension=16, heads=2, layers=2, loops=3, max_tokens=32).eval()
    model.activation_checkpointing = True
    inputs = torch.randn(1, 7, 16)
    padding = torch.zeros(1, 7, dtype=torch.bool)
    with torch.no_grad(), patch('policy.trace_backbone.checkpoint',
                               side_effect=AssertionError('inference checkpoint')):
        cache = model.new_cache()
        assert cache.length == 0
        expected = model(inputs, padding)
        first = model.incremental(inputs[:, :3], cache)
        second = model.incremental(inputs[:, 3:], cache)
        torch.testing.assert_close(torch.cat((first, second), dim=1), expected,
                                   atol=2e-6, rtol=2e-5)
        assert cache.length == inputs.shape[1]
        cache.crop(0)
        assert cache.length == 0
        restarted = model.incremental(inputs, cache)
        torch.testing.assert_close(restarted, expected, atol=2e-6, rtol=2e-5)

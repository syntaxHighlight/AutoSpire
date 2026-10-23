"""Joint public policy supervision keeps the packed and dense Trace semantics."""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import Tensor

from encoding.tensors import Vocabulary
from policy.packed_trace import PackedTraceLayout, pack_trace
from policy.scene_trace import SceneTracePolicy
from tests.policy.test_crystal_policy import crystal_step, model_for
from tests.policy.test_scene_trace import example


def test_mixed_policy_packed_trace_matches_dense_loss_and_all_gradients() -> None:
    ordinary, crystal = example(), crystal_step()
    config = replace(model_for(crystal).policy_config,
                     vocabulary=Vocabulary.from_observations([ordinary.observation, crystal.observation]),
                     trace_backend='gdn2', gdn2_heads=2, gdn2_key_dimension=4,
                     gdn2_value_dimension=3, gdn2_chunk_size=2)
    actual = SceneTracePolicy(config)
    reference = deepcopy(actual)
    actual.set_activation_checkpointing(True)
    reference.set_activation_checkpointing(True)
    rows = [[ordinary, crystal, ordinary], [crystal]]

    def dense(inputs: Tensor, layout: PackedTraceLayout) -> Tensor:
        output = reference.trace(layout.restore(inputs), layout.padding)
        packed, _ = pack_trace(output, layout.padding, chunk_size=layout.chunk_size,
                               token_capacity=layout.token_capacity,
                               sequence_capacity=layout.sequence_capacity,
                               chunk_capacity=layout.chunk_capacity)
        return packed

    left = actual.supervise(actual.encode(rows))
    with patch.object(reference.trace, 'forward_packed', side_effect=dense):
        right = reference.supervise(reference.encode(rows))
    torch.testing.assert_close(left.choice_log_probs, right.choice_log_probs, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(left.loss, right.loss, rtol=2e-4, atol=2e-5)
    left.loss.backward()
    right.loss.backward()
    for (name, parameter), (other_name, other) in zip(
        actual.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == other_name
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, rtol=3e-3, atol=3e-5,
                                       msg=lambda message: f'{name}: {message}')

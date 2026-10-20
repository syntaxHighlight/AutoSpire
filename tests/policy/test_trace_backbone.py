"""Trace's HF Llama stack, position semantics and shared-loop gradients."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn
from transformers.models.llama.modeling_llama import LlamaModel

from encoding.scene_encoder import swiglu_dimension
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, ProtocolError
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep
from policy.trace_backbone import TraceBackbone, trace_backbone_config


def _backbone(loops: int = 1) -> TraceBackbone:
    torch.set_num_threads(2)
    return TraceBackbone(dimension=16, heads=2, layers=2, loops=loops, max_tokens=128)


@pytest.mark.parametrize('padded', [False, True])
def test_single_loop_matches_hf_llama_with_identical_layer_weights(padded: bool) -> None:
    torch.manual_seed(31)
    backbone = _backbone().eval()
    config = backbone.config
    config.vocab_size = 1  # The reference model's unused table is test-only.
    reference = LlamaModel(config)
    nn.Module.train(reference, False)
    reference.layers.load_state_dict(backbone.layers.state_dict())
    reference.norm.load_state_dict(backbone.norm.state_dict())
    inputs = torch.randn(2, 9, 16)
    padding = torch.zeros(2, 9, dtype=torch.bool)
    if padded:
        padding[0, 5:] = True
    with torch.no_grad():
        actual = backbone(inputs, padding)
        expected = reference(inputs_embeds=inputs, attention_mask=~padding,
                             use_cache=False).last_hidden_state
    assert isinstance(expected, Tensor)
    torch.testing.assert_close(actual[~padding], expected[~padding], atol=0, rtol=0)
    assert torch.count_nonzero(actual[padding]) == 0
    assert not any(isinstance(module, nn.Embedding) for module in backbone.modules())
    spec = trace_backbone_config()
    assert config.num_key_value_heads == config.num_attention_heads == 2
    assert config.intermediate_size == swiglu_dimension(config.hidden_size)
    assert config.rope_parameters is not None
    assert config.rope_parameters['rope_theta'] == spec['rope_theta']
    assert config.rms_norm_eps == spec['rms_norm_eps']
    assert config.hidden_act == spec['hidden_act']
    assert config.attention_dropout == spec['attention_dropout']


def test_shared_loops_keep_every_pass_in_graph_and_apply_final_norm_once() -> None:
    torch.manual_seed(43)
    single, looped = _backbone(), _backbone(3)
    looped.load_state_dict(single.state_dict())
    assert tuple(single.state_dict()) == tuple(looped.state_dict())
    assert sum(p.numel() for p in single.parameters()) == sum(p.numel() for p in looped.parameters())
    inputs = torch.randn(2, 7, 16, requires_grad=True)
    padding = torch.zeros(2, 7, dtype=torch.bool)
    padding[0, 4:] = True
    outputs: list[Tensor] = []

    def capture(module: nn.Module, args: tuple[object, ...], output: object) -> None:
        assert isinstance(output, Tensor)
        outputs.append(output)

    hooks = [layer.register_forward_hook(capture) for layer in looped.layers]
    with patch.object(looped.norm, 'forward', wraps=looped.norm.forward) as norm:
        actual = looped(inputs, padding)
    for hook in hooks:
        hook.remove()
    assert norm.call_count == 1
    assert len(outputs) == 2 * 3
    assert not torch.allclose(actual, single(inputs, padding))
    loss = actual[..., 0].square().sum()
    gradients = torch.autograd.grad(loss, outputs, retain_graph=True)
    assert all(torch.isfinite(g).all() and torch.count_nonzero(g) > 0 for g in gradients)
    torch.autograd.backward(loss)
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad[padding]) == 0
    for parameter in looped.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert torch.count_nonzero(actual[padding]) == 0


def test_rope_tracks_distance_while_future_padding_and_other_rows_stay_isolated() -> None:
    torch.manual_seed(47)
    backbone = _backbone(3).eval()
    inputs = torch.randn(2, 6, 16)
    padding = torch.zeros(2, 6, dtype=torch.bool)
    changed = inputs.clone()
    changed[0, 4:] = torch.randn(2, 16) * 10
    changed[1] = torch.randn(6, 16) * 10
    with torch.no_grad():
        baseline = backbone(inputs, padding)
        other = backbone(changed, padding)
        torch.testing.assert_close(baseline[0, :4], other[0, :4], atol=0, rtol=0)
        # A masked gap preserves visible contents but changes relative RoPE
        # distances. It would not change the result of position-free attention.
        spaced = torch.cat((inputs[:, :2], inputs.new_zeros((2, 3, 16)), inputs[:, 2:]), dim=1)
        spaced_padding = torch.zeros(2, 9, dtype=torch.bool)
        spaced_padding[:, 2:5] = True
        spaced_output = backbone(spaced, spaced_padding)
    torch.testing.assert_close(baseline[:, :2], spaced_output[:, :2], atol=1e-6, rtol=1e-5)
    assert not torch.allclose(baseline[:, 2:], spaced_output[:, 5:], atol=1e-6, rtol=1e-6)


def _step() -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    return TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))


def test_policy_uses_rope_stack_and_rejects_odd_head_dimensions() -> None:
    step = _step()
    config = SceneTraceConfig(Vocabulary.from_observations([step.observation]), dimension=16,
                              heads=2, trace_heads=2, trace_layers=2, trace_loops=3, summary_tokens=2)
    with pytest.raises(ProtocolError, match='head dimension must be even'):
        replace(config, dimension=6, summary_tokens=1)
    policy = SceneTracePolicy(config)
    assert isinstance(policy.trace, TraceBackbone)
    assert not any(name.startswith('positions.') for name, _ in policy.named_parameters())
    memory = policy.encode([[step, step], [step]])
    result = policy.supervise(memory)
    torch.autograd.backward(result.loss)
    for parameter in policy.trace.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert torch.isfinite(result.loss)
    scores = policy.score(memory, [(), ()], [step.space, step.space])
    alone = policy.score(memory.prefix(0, 2), [()], [step.space])
    assert scores.tokens[0] == alone.tokens[0]
    torch.testing.assert_close(scores.logits[0], alone.logits[0])


def test_backbone_metadata_is_a_fresh_value() -> None:
    changed = trace_backbone_config()
    changed['rope_theta'] = 20000.0
    assert trace_backbone_config()['rope_theta'] == 10000.0

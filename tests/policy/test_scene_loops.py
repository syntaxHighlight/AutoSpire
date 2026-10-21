"""Shared Scene depth through the public policy boundary."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep


@pytest.fixture
def step() -> TraceStep:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/card-selection.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
    return TraceStep(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))


@pytest.mark.parametrize('component', ['scene', 'trace'])
def test_loops_share_parameters_but_change_policy_computation(
    step: TraceStep, component: str,
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(7)
    config = SceneTraceConfig(Vocabulary.from_observations([step.observation]), dimension=16,
                              heads=2, scene_layers=2, trace_layers=1, scene_loops=1)
    single = SceneTracePolicy(config)
    looped = SceneTracePolicy(replace(config, scene_loops=3) if component == 'scene'
                              else replace(config, trace_loops=3))
    looped.load_state_dict(single.state_dict())
    assert sum(p.numel() for p in single.parameters()) == sum(p.numel() for p in looped.parameters())
    with torch.no_grad():
        one = single.score(single.encode([[step]]), [('select_cards',)], [step.space])
        three = looped.score(looped.encode([[step]]), [('select_cards',)], [step.space])
    assert not torch.allclose(one.logits, three.logits)
    loss = looped.loss(looped.encode([[step, step]]))
    # PyTorch's Tensor.backward currently lacks a typed signature.
    loss.backward()  # type: ignore[no-untyped-call]
    gradients = [p.grad for p in looped.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert any(torch.count_nonzero(g) > 0 for g in gradients)
    # Training must reach the input encoder through every shared Scene pass,
    # rather than merely updating an action head downstream of a detach.
    field_gradients = [p.grad for p in looped.scene.fields.parameters() if p.grad is not None]
    assert field_gradients and any(torch.count_nonzero(g) > 0 for g in field_gradients)
    action = looped.act(looped.encode([[step]]), [step.space])[0]
    step.space.command(action, revision=step.space.revision)


@pytest.mark.parametrize('loops', [1, 3])
@pytest.mark.parametrize('trace_loops', [1, 3])
def test_looped_policy_roundtrips(
    step: TraceStep, tmp_path: Path, loops: int, trace_loops: int,
) -> None:
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        scene_loops=loops, trace_loops=trace_loops,
    )).eval()
    model.save_pretrained(tmp_path)
    restored = SceneTracePolicy.from_pretrained(tmp_path).eval()
    assert restored.policy_config.scene_loops == loops
    assert restored.policy_config.trace_loops == trace_loops
    with torch.no_grad():
        expected = model.score(model.encode([[step]]), [('select_cards',)], [step.space])
        actual = restored.score(restored.encode([[step]]), [('select_cards',)], [step.space])
    torch.testing.assert_close(expected.logits, actual.logits, rtol=0, atol=0)


def test_looped_policy_preserves_causality_and_batch_isolation(step: TraceStep) -> None:
    assert step.space.selection is not None
    assert step.action is not None
    alternative = next(ref for ref in step.space.selection.candidates if ref != step.action[1])
    changed = replace(step, action=('select_cards', alternative, 'finish'))
    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
        scene_loops=3, trace_loops=3,
    )).eval()
    with torch.no_grad():
        baseline = model.supervise(model.encode([[step, step]]))
        future = model.supervise(model.encode([[step, changed], [changed]]))
        own = model.supervise(model.encode([[changed, step]]))
    torch.testing.assert_close(baseline.scores.logits[:2], own.scores.logits[:2])
    assert step.action is not None
    torch.testing.assert_close(baseline.scores.logits[:len(step.action)],
                               future.scores.logits[:len(step.action)])


@pytest.mark.parametrize('field', ['scene_layers', 'trace_layers', 'scene_loops', 'trace_loops',
                                   'architecture', 'v2', 'v3', 'v4', 'trace_heads',
                                   'scene_ffn_dimension', 'trace_ffn_dimension',
                                   'trace_backbone', 'rope_theta', 'old_layers'])
def test_old_model_configuration_is_rejected(step: TraceStep, tmp_path: Path, field: str) -> None:
    from game.observation import ProtocolError

    model = SceneTracePolicy(SceneTraceConfig(
        Vocabulary.from_observations([step.observation]), dimension=16, heads=2,
    ))
    model.save_pretrained(tmp_path)
    path = tmp_path / 'config.json'
    config = json.loads(path.read_text())
    if field == 'architecture':
        config[field] = 'scene-trace-v1'
    elif field == 'v2':
        config['architecture'] = 'scene-trace-v2'
    elif field == 'v3':
        config['architecture'] = 'scene-trace-v3'
    elif field == 'v4':
        config['architecture'] = 'scene-trace-v4'
    elif field == 'rope_theta':
        config['trace_backbone']['rope_theta'] = 20000.0
    elif field == 'old_layers':
        config['encoder_layers'] = config.pop('scene_layers')
        config['decoder_layers'] = config.pop('trace_layers')
    else:
        config.pop(field)
    path.write_text(json.dumps(config))
    with pytest.raises(ProtocolError, match='incompatible Scene/Trace'):
        SceneTracePolicy.from_pretrained(tmp_path)

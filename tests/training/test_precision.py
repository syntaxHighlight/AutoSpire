"""BF16 autocast preserves FP32 master parameters and the joint objective."""

import json
import math
from pathlib import Path

import pytest
import torch

from policy.scene_trace import SceneTracePolicy
from tests.training.test_value_training import _case
from training.config import parse_args, resolved_config
from training.trainer import evaluate, update


def test_precision_configuration_defaults_and_yaml_override(tmp_path: Path) -> None:
    assert parse_args(['--set', f'data.dataset={tmp_path}']).precision == 'fp32'
    config = tmp_path / 'training.yaml'
    config.write_text('training:\n  precision: bf16\n')
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(config)])
    assert args.precision == 'bf16'
    saved = tmp_path / 'resolved.yaml'
    saved.write_text(json.dumps(resolved_config(args)))
    assert resolved_config(parse_args(['--config', str(saved)])) == resolved_config(args)
    assert parse_args([]).precision == 'bf16'
    assert resolved_config(args)['runtime']['precision'] == 'bf16'
    assert parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(config),
                       '--set', 'runtime.precision=fp32']).precision == 'fp32'
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', 'runtime.precision=fp16'])
    config.write_text('training:\n  precision: fp16\n')
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--config', str(config)])


@pytest.mark.parametrize('checkpointing', [False, True])
def test_bf16_joint_update_keeps_master_weights_and_optimizer_state_fp32(checkpointing: bool) -> None:
    model, traces = _case()
    model.set_activation_checkpointing(checkpointing)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    details = update(model, [optimizer], [list(traces)], precision='bf16')
    assert details['updated'] == 1
    assert details['effective_actions'] == 6 and details['value_count'] == 2
    assert details['grad_norm'] > 0
    assert all(math.isfinite(details[key]) for key in ('loss', 'action_loss', 'value_loss', 'grad_norm'))
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert all(parameter.grad is None or parameter.grad.dtype == torch.float32
               for parameter in model.parameters())
    assert any(not torch.equal(value, before[name]) for name, value in model.state_dict().items())
    assert all(state['exp_avg'].dtype == state['exp_avg_sq'].dtype == torch.float32
               for state in optimizer.state.values())
    for use_cache in (False, True):
        report = evaluate(model, traces, precision='bf16', use_cache=use_cache)
        assert math.isfinite(report['loss']) and math.isfinite(report['value_loss'])
        assert report['effective_actions'] == 6 and report['value_count'] == 2


def test_bf16_joint_update_preserves_microbatch_normalisation() -> None:
    model, traces = _case()
    divided = SceneTracePolicy(model.policy_config)
    divided.load_state_dict(model.state_dict())
    before = {name: value.clone() for name, value in model.state_dict().items()}
    whole = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)], [list(traces)],
                   precision='bf16')
    partitioned = update(divided, [torch.optim.SGD(divided.parameters(), lr=0.01)],
                         ([trace] for trace in traces), precision='bf16')
    assert partitioned['effective_actions'] == whole['effective_actions'] == 6
    assert partitioned['value_count'] == whole['value_count'] == 2
    for key in ('action_loss', 'value_loss', 'loss', 'grad_norm'):
        assert partitioned[key] == pytest.approx(whole[key], rel=0.02, abs=0.002)
    delta = torch.cat([(value - before[name]).flatten()
                       for name, value in model.state_dict().items()])
    error = torch.cat([(value - divided.state_dict()[name]).flatten()
                       for name, value in model.state_dict().items()])
    assert error.norm() < 0.05 * delta.norm()

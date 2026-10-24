"""Real Inductor/MPS compiled-vs-eager public policy gradient check."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch._functorch import config as aot_config

from policy.scene_trace import SceneTracePolicy
from tests.training.test_value_training import _case

ROOT = Path('/Users/unlikely/projects/AutoSpire')
TARGETS = ['scene', 'action_encoder', 'query_head']


def source_hashes() -> dict[str, str]:
    names = ('src/encoding/compilation.py', 'src/encoding/scene_encoder.py',
             'src/policy/complete_action.py', 'src/policy/scene_trace.py')
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def compare_gradients(eager: SceneTracePolicy, compiled: SceneTracePolicy,
                      precision: str) -> tuple[int, float, float]:
    eager_parameters = dict(eager.named_parameters())
    compiled_parameters = dict(compiled.named_parameters())
    if eager_parameters.keys() != compiled_parameters.keys():
        raise AssertionError('eager/compiled parameter keys differ')
    tolerance = (2e-3, 2e-5) if precision == 'fp32' else (3e-2, 3e-3)
    compared = 0
    maximum_absolute = 0.0
    maximum_relative = 0.0
    for name, reference in eager_parameters.items():
        actual = compiled_parameters[name]
        if (reference.grad is None) != (actual.grad is None):
            raise AssertionError(f'{precision} gradient presence differs: {name}')
        if reference.grad is None:
            continue
        assert actual.grad is not None
        if not torch.isfinite(reference.grad).all() or not torch.isfinite(actual.grad).all():
            raise AssertionError(f'{precision} nonfinite gradient: {name}')
        diff = (actual.grad.float() - reference.grad.float()).abs()
        maximum_absolute = max(maximum_absolute, float(diff.max().cpu()))
        scale = reference.grad.float().abs().clamp_min(1e-8)
        maximum_relative = max(maximum_relative, float((diff / scale).max().cpu()))
        try:
            torch.testing.assert_close(actual.grad, reference.grad, rtol=tolerance[0],
                                       atol=tolerance[1], msg=lambda msg: f'{name}: {msg}')
        except AssertionError as exc:
            raise AssertionError(f'{precision} full-gradient mismatch at {name}: {exc}') from exc
        compared += 1
    if not compared:
        raise AssertionError('no gradients were compared')
    return compared, maximum_absolute, maximum_relative


def run_precision(precision: str) -> dict[str, Any]:
    torch._dynamo.reset()
    eager_cpu, traces = _case()
    eager = eager_cpu.to('mps').train()
    eager.set_activation_checkpointing(True)
    compiled = SceneTracePolicy(eager.policy_config).to('mps').train()
    compiled.load_state_dict(eager.state_dict())
    compiled.set_activation_checkpointing(True)
    compiled.set_compilation_targets(TARGETS)
    reference_settings = {
        'donated_buffer': aot_config.donated_buffer,
        'backward_pass_autocast': aot_config.backward_pass_autocast,
    }
    eager.zero_grad(set_to_none=True)
    compiled.zero_grad(set_to_none=True)
    amp = torch.autocast('mps', dtype=torch.bfloat16, enabled=precision == 'bf16')
    with amp:
        expected = eager.supervise(eager.encode(traces[:1]))
        actual = compiled.supervise(compiled.encode(traces[:1]))
        expected_loss = expected.loss + expected.value_loss
        actual_loss = actual.loss + actual.value_loss
        if not torch.isfinite(expected_loss) or not torch.isfinite(actual_loss):
            raise AssertionError(f'{precision} nonfinite public policy loss')
        torch.testing.assert_close(actual.loss, expected.loss,
                                   rtol=2e-3 if precision == 'fp32' else 3e-2,
                                   atol=2e-5 if precision == 'fp32' else 3e-3)
        torch.testing.assert_close(actual.value_loss, expected.value_loss,
                                   rtol=2e-3 if precision == 'fp32' else 3e-2,
                                   atol=2e-5 if precision == 'fp32' else 3e-3)
    # Production training exits autocast before traversing either graph.
    expected_loss.backward()
    actual_loss.backward()
    torch.mps.synchronize()
    compared, max_abs, max_rel = compare_gradients(eager, compiled, precision)
    final_settings = {
        'donated_buffer': aot_config.donated_buffer,
        'backward_pass_autocast': aot_config.backward_pass_autocast,
    }
    if final_settings != reference_settings:
        raise AssertionError(f'AOT settings leaked: {reference_settings!r} -> {final_settings!r}')
    if compiled.scene._compiled_interaction is None:
        raise AssertionError('scene target did not install compiled function')
    if compiled.action_encoder._compiled_stack is None:
        raise AssertionError('action_encoder target did not install compiled function')
    if compiled._compiled_query_logits is None:
        raise AssertionError('query_head target did not install compiled function')
    result = {
        'precision': precision,
        'device': str(next(compiled.parameters()).device),
        'backend': 'inductor',
        'targets': TARGETS,
        'activation_checkpointing': True,
        'loss': float(actual.loss.detach().float().cpu()),
        'value_loss': float(actual.value_loss.detach().float().cpu()),
        'gradient_parameters_compared': compared,
        'gradient_rtol_atol': {'fp32': [2e-3, 2e-5], 'bf16': [3e-2, 3e-3]}[precision],
        'max_gradient_absolute_difference': max_abs,
        'max_gradient_relative_difference': max_rel,
        'aot_settings_restored': final_settings,
        'mps_current_allocated_bytes': torch.mps.current_allocated_memory(),
        'mps_driver_allocated_bytes': torch.mps.driver_allocated_memory(),
        'source_sha256': source_hashes(),
    }
    del eager, compiled, expected, actual, expected_loss, actual_loss
    torch.mps.synchronize()
    torch.mps.empty_cache()
    torch._dynamo.reset()
    return result


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable in this process')
    torch.set_num_threads(1)
    results = []
    path = Path('/tmp/autospire-scene-token-validation/mps-inductor-equivalence.json')
    for precision in ('fp32', 'bf16'):
        results.append(run_precision(precision))
        path.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

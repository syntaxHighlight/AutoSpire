"""Public-policy MPS checks for Scene aggregation, crystal, width, and artifacts."""
from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from encoding.tensors import Vocabulary
from policy.scene_trace import PolicySession, SceneTraceConfig, SceneTracePolicy
from tests.policy.test_crystal_policy import crystal_step
from tests.policy.test_scene_attachment_contract import nested_step


def assert_finite_gradients(model: SceneTracePolicy) -> dict[str, float]:
    norms: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all():
                raise AssertionError(f'nonfinite gradient in {name}')
            norms[name] = float(parameter.grad.float().norm().cpu())
    if not norms:
        raise AssertionError('no parameter received gradients')
    return norms


def run_precision(precision: str) -> dict[str, Any]:
    ordinary, crystal = nested_step(), crystal_step()
    vocabulary = Vocabulary.from_observations([ordinary.observation, crystal.observation])
    torch.manual_seed(427)
    torch.set_num_threads(2)
    config = SceneTraceConfig(
        vocabulary=vocabulary, dimension=16, heads=2, scene_layers=1, trace_layers=1,
        summary_tokens=2, max_entities=4096, max_action_tokens=512, max_trace_tokens=512,
        scene_loops=1, trace_loops=1, trace_heads=2, trace_width=24,
    )
    model = SceneTracePolicy(config).to('mps').train()
    model.set_activation_checkpointing(True)
    batch = model.encode([[ordinary], [crystal]])
    with torch.autocast('mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        supervised = model.supervise(batch)
        loss = supervised.loss + supervised.value_loss
        if not torch.isfinite(loss):
            raise AssertionError(f'nonfinite {precision} loss')
        loss_value = float(loss.detach().float().cpu())
        loss.backward()
    gradient_norms = assert_finite_gradients(model)
    torch.mps.synchronize()
    del batch, supervised, loss
    model.eval()
    online: list[dict[str, Any]] = []
    expected_scores = []
    with torch.no_grad(), torch.autocast('mps', dtype=torch.bfloat16,
                                         enabled=precision == 'bf16'):
        for step in (ordinary, crystal):
            memory = model.encode([[replace(step, action=None)]])
            expected = model.act(memory, [step.space], use_cache=False)[0]
            cached = model.act(memory, [step.space], use_cache=True)[0]
            session = PolicySession(model)
            actual = session.act(step.observation, step.space)
            if actual != expected or cached != expected:
                raise AssertionError(f'{precision} online/cache decode differs for {step.observation.entities[0].entity_type}')
            expected_scores.append(model.score(memory, [()], [step.space]).logits.detach().float().cpu())
            online.append({'action': actual, 'cache_action': cached,
                           'history_length': session.history_length})
        torch.mps.synchronize()
        with tempfile.TemporaryDirectory(prefix='autospire-mps-width-') as directory:
            model.save_pretrained(directory)
            restored = SceneTracePolicy.from_pretrained(directory).to('mps').eval()
            for index, step in enumerate((ordinary, crystal)):
                memory = restored.encode([[replace(step, action=None)]])
                logits = restored.score(memory, [()], [step.space]).logits.detach().float().cpu()
                torch.testing.assert_close(logits, expected_scores[index], rtol=0.02, atol=0.02)
    if not any(name.startswith('scene.attachment') or name.startswith('scene.fields')
               for name in gradient_norms):
        raise AssertionError('attachment or field encoder had no gradients')
    torch.mps.synchronize()
    return {
        'precision': precision,
        'device': str(next(model.parameters()).device),
        'trace_width': config.trace_dimension,
        'scene_to_trace': type(model.scene_to_trace).__name__,
        'loss': loss_value,
        'finite_gradients': len(gradient_norms),
        'gradient_norms_sample': {key: value for key, value in gradient_norms.items()
                                  if key.startswith('scene.fields') or key.startswith('scene.attachment')},
        'online_and_cache': online,
        'save_load_logits': 'close within rtol=0.02, atol=0.02',
        'mps_current_allocated_bytes': torch.mps.current_allocated_memory(),
        'mps_driver_allocated_bytes': torch.mps.driver_allocated_memory(),
    }


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    results = [run_precision(value) for value in ('fp32', 'bf16')]
    result_path = Path('/tmp/autospire-scene-token-validation/mps-policy-validation.json')
    result_path.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

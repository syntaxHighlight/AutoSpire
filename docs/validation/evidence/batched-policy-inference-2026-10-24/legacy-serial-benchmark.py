from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch


def add_frozen_baseline(root: Path) -> None:
    source = root / 'src'
    if not source.is_dir():
        raise FileNotFoundError(f'frozen baseline source directory not found: {source}')
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(source))


def state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline-root', type=Path,
                        default=Path('/tmp/autospire-batch-inference-baseline'))
    args = parser.parse_args()
    add_frozen_baseline(args.baseline_root)

    import policy.scene_trace as scene_trace_module
    from policy.scene_trace import PolicySession, SceneTracePolicy
    from tests.policy.test_policy_session import _policy, _step

    def sync() -> None:
        torch.mps.synchronize()

    def build(backend: str, precision: str):
        steps = [_step('map'), _step('card-selection')]
        source = _policy(steps)
        config = replace(source.policy_config, trace_backend=backend)
        torch.manual_seed(83)
        model = SceneTracePolicy(config).eval()
        model = model.to('mps').eval()
        return model, steps

    def setup(model, steps, size: int, precision: str):
        sessions = [PolicySession(model) for _ in range(size)]
        prefix_actions = []
        for index, session in enumerate(sessions):
            prefix = steps[(index + 1) % 2]
            with torch.inference_mode(), torch.autocast(
                    'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                prefix_actions.append(session.act(prefix.observation, prefix.space))
        inputs = [steps[index % 2].observation for index in range(size)]
        spaces = [steps[index % 2].space for index in range(size)]
        return sessions, inputs, spaces, prefix_actions

    def measure(size: int, backend: str, precision: str):
        model, steps = build(backend, precision)
        digest = state_hash(model)
        source_digest = hashlib.sha256(Path(scene_trace_module.__file__).read_bytes()).hexdigest()
        samples = []
        prefix_actions = []
        measured_actions = []
        first_decision_ms = 0.0
        for iteration in range(10):
            sessions, observations, spaces, prefix_actions = setup(model, steps, size, precision)
            if iteration == 0:
                sync()
                started = time.perf_counter()
                with torch.inference_mode(), torch.autocast(
                        'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                    measured_actions = [session.act(observation, space)
                                        for session, observation, space
                                        in zip(sessions, observations, spaces, strict=True)]
                sync()
                first_decision_ms = (time.perf_counter() - started) * 1000
                del sessions
                continue
            if iteration <= 2:
                with torch.inference_mode(), torch.autocast(
                        'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                    [session.act(observation, space)
                     for session, observation, space
                     in zip(sessions, observations, spaces, strict=True)]
                sync()
                del sessions
                continue
            sync()
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast(
                    'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                measured_actions = [session.act(observation, space)
                                    for session, observation, space
                                    in zip(sessions, observations, spaces, strict=True)]
            sync()
            samples.append((time.perf_counter() - started) * 1000)
            del sessions
        del model
        ordered = sorted(samples)
        return {
            'source': 'pre-batch frozen workspace snapshot',
            'backend': backend,
            'precision': precision,
            'mode': 'original-single-session-loop',
            'weight_sha256': digest,
            'source_file': scene_trace_module.__file__,
            'source_file_sha256': source_digest,
            'allocator_policy': 'do not clear MPS cache between samples',
            'inference_context': 'torch.inference_mode + autocast(mps,bf16 if selected)',
            'batch_size': size,
            'fixture': 'map and card-selection policy session test observations',
            'model_config': {
                'dimension': 16, 'heads': 2, 'trace_heads': 4,
                'summary_tokens': 2, 'scene_layers': 2, 'trace_layers': 2,
                'scene_loops': 2, 'trace_loops': 2,
            },
            'input_sequence': {
                'history_prefix_decisions_per_session': 1,
                'history_prefix_observations': 'session i uses card-selection when i is even, map when odd',
                'history_prefix_action_tokens': [list(action) for action in prefix_actions],
                'measured_decisions_per_session': 1,
                'measured_observations': 'session i uses map when i is even, card-selection when odd',
                'measured_action_space_lengths': [
                    len(space.commands) + (len(space.selection.candidates) if space.selection else 0)
                    for space in spaces
                ],
                'last_measured_action_tokens': [list(action) for action in measured_actions],
            },
            'first_decision_after_history_ms': first_decision_ms,
            'warmup_calls': 2,
            'steady_total_ms': samples,
            'median_total_ms': statistics.median(samples),
            'amortized_ms_per_decision': statistics.median(samples) / size,
            'p95_total_ms': ordered[-1],
        }

    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(2)
    rows = [measure(size, backend, precision)
            for backend in ('sdpa', 'gdn2') for precision in ('fp32', 'bf16')
            for size in (1, 4, 8)]
    path = Path('/tmp/autospire-legacy-serial-mps.json')
    path.write_text(json.dumps({
        'torch': torch.__version__, 'device': 'mps', 'warmup': 2,
        'repeat': 7, 'rows': rows,
    }, indent=2) + '\n')
    print(json.dumps(rows, indent=2))
    print(path)


if __name__ == '__main__':
    main()

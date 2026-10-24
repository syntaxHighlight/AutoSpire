from __future__ import annotations

import hashlib
import json
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch

import policy.scene_trace as scene_trace_module
from policy.scene_trace import PolicySession, SceneTracePolicy
from tests.policy.test_policy_session import _policy, _step


def sync() -> None:
    torch.mps.synchronize()


def build_model(backend: str, precision: str, compiled: bool):
    steps = [_step('map'), _step('card-selection')]
    source = _policy(steps)
    config = replace(source.policy_config, trace_backend=backend)
    torch.manual_seed(83)
    model = SceneTracePolicy(config).eval()
    model = model.to('mps').eval()
    model.inference_precision = precision
    if compiled:
        model.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    return model, steps


def state_hash(model: SceneTracePolicy) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def source_hash() -> str:
    return hashlib.sha256(Path(scene_trace_module.__file__).read_bytes()).hexdigest()


def make_sessions(model, steps, size: int, precision: str):
    sessions = [PolicySession(model, seed=100 + index) for index in range(size)]
    observations = [steps[index % 2].observation for index in range(size)]
    spaces = [steps[index % 2].space for index in range(size)]
    prefix_actions = []
    for index, session in enumerate(sessions):
        warm = steps[(index + 1) % 2]
        with torch.inference_mode(), torch.autocast(
                'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            prefix_actions.append(session.act(warm.observation, warm.space))
    return sessions, observations, spaces, prefix_actions


def measure(size: int, backend: str, precision: str, compiled: bool = False):
    model, steps = build_model(backend, precision, compiled)
    sessions, observations, spaces, prefix_actions = make_sessions(
        model, steps, size, precision)
    # Finish setup and the one-decision history prefix before timing the next
    # decision. This excludes asynchronous setup work from the first-call row.
    sync()
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
            'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        first_actions, _ = PolicySession.act_batch(sessions, observations, spaces)
    sync()
    first_decision_ms = (time.perf_counter() - started) * 1000
    del sessions
    durations = []
    live_deltas = []
    last_actions = first_actions
    for iteration in range(9):
        sessions, observations, spaces, prefix_actions = make_sessions(
            model, steps, size, precision)
        if iteration < 2:
            with torch.inference_mode(), torch.autocast(
                    'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                last_actions, _ = PolicySession.act_batch(sessions, observations, spaces)
            sync()
        else:
            before = torch.mps.current_allocated_memory()
            sync()
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast(
                    'mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
                last_actions, _ = PolicySession.act_batch(sessions, observations, spaces)
            sync()
            durations.append((time.perf_counter() - started) * 1000)
            live_deltas.append(torch.mps.current_allocated_memory() - before)
        del sessions
    ordered = sorted(durations)
    return {
        'source': 'new batch session API', 'backend': backend, 'precision': precision,
        'compile_targets': ['scene', 'action_encoder', 'query_head'] if compiled else [],
        'mode': 'compiled_batch_call' if compiled else 'eager_batch_call',
        'batch_size': size, 'fixture': 'map and card-selection policy session test observations',
        'weight_sha256': state_hash(model),
        'source_file': scene_trace_module.__file__,
        'source_file_sha256': source_hash(),
        'allocator_policy': 'do not clear MPS cache between samples',
        'inference_context': 'torch.inference_mode + autocast(mps,bf16 if selected)',
        'input_sequence': {
            'history_prefix_decisions_per_session': 1,
            'history_prefix_action_tokens': [list(action) for action in prefix_actions],
            'history_prefix_observations': 'session i uses card-selection when i is even, map when odd',
            'measured_decisions_per_session': 1,
            'measured_observations': 'session i uses map when i is even, card-selection when odd',
            'measured_action_space_lengths': [
                len(space.commands) + (len(space.selection.candidates) if space.selection else 0)
                for space in spaces
            ],
            'last_measured_action_tokens': [list(action) for action in last_actions],
        },
        'model_config': {'dimension': model.policy_config.dimension,
                         'heads': model.policy_config.heads,
                         'trace_heads': model.policy_config.trace_heads,
                         'summary_tokens': model.policy_config.summary_tokens,
                         'scene_layers': model.policy_config.scene_layers,
                         'trace_layers': model.policy_config.trace_layers,
                         'scene_loops': model.policy_config.scene_loops,
                         'trace_loops': model.policy_config.trace_loops},
        'first_decision_after_history_ms': first_decision_ms,
        'steady_batch_total_ms': durations,
        'median_batch_total_ms': statistics.median(durations),
        'amortized_ms_per_decision': statistics.median(durations) / size,
        'p95_batch_total_ms': ordered[-1],
        'warmup_calls': 2,
        'repeat': 7,
        'post_call_live_allocated_delta_bytes': max(live_deltas),
    }


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(2)
    rows = []
    for backend in ('sdpa', 'gdn2'):
        for precision in ('fp32', 'bf16'):
            for size in (1, 4, 8):
                rows.append(measure(size, backend, precision))
            rows.append(measure(4, backend, precision, compiled=True))
    path = Path('/tmp/autospire-batched-inference-mps.json')
    path.write_text(json.dumps({'torch': torch.__version__, 'device': 'mps',
                                'machine': platform.machine(), 'warmup': 2,
                                'repeat': 7, 'rows': rows}, indent=2) + '\n')
    print(json.dumps(rows, indent=2))
    print(f'evidence: {path}')


if __name__ == '__main__':
    main()

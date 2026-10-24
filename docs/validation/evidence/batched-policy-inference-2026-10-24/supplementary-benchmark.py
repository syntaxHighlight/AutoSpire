from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch._inductor.codecache import cache_dir as inductor_cache_dir

import policy.scene_trace as scene_trace_module
from policy.scene_trace import PolicySession, SceneTracePolicy
from tests.policy.test_policy_session import _policy, _step


def _state_hash(model: SceneTracePolicy) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _sync() -> None:
    torch.mps.synchronize()


def _create_model(backend: str, compile_targets: bool) -> tuple[SceneTracePolicy, list]:
    steps = [_step('map'), _step('card-selection')]
    fixture = _policy(steps)
    config = replace(fixture.policy_config, trace_backend=backend)
    torch.manual_seed(83)
    model = SceneTracePolicy(config).to('mps').eval()
    model.inference_precision = 'bf16'
    if compile_targets:
        model.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    return model, steps


def _prepare_sessions(model: SceneTracePolicy, steps: list, batch_size: int,
                      history_decisions: int):
    sessions = [PolicySession(model, seed=100 + index) for index in range(batch_size)]
    for session_index, session in enumerate(sessions):
        for history_index in range(history_decisions):
            step = steps[(session_index + history_index) % 2]
            with torch.inference_mode(), torch.autocast('mps', dtype=torch.bfloat16):
                session.act(step.observation, step.space)
    observations = [steps[index % 2].observation for index in range(batch_size)]
    spaces = [steps[index % 2].space for index in range(batch_size)]
    return sessions, observations, spaces


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Bounded scene/history and first-call measurements; one config per process.'
    )
    parser.add_argument('--backend', choices=('sdpa', 'gdn2'), required=True)
    parser.add_argument('--batch-size', choices=(1, 4), type=int, required=True)
    parser.add_argument('--history-decisions', choices=(0, 3), type=int, required=True)
    parser.add_argument('--compiled', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    torch.set_num_threads(2)
    model, steps = _create_model(args.backend, args.compiled)
    cache_dir = Path(inductor_cache_dir())
    cache_exists_before = cache_dir.exists()
    cached_files_before = sum(1 for path in cache_dir.rglob('*') if path.is_file()) \
        if cache_exists_before else 0

    if args.compiled:
        if args.history_decisions != 0:
            raise ValueError('cold compiled measurement requires zero history prefix')
        env_cache = os.environ.get('TORCHINDUCTOR_CACHE_DIR')
        if not env_cache:
            raise RuntimeError('set TORCHINDUCTOR_CACHE_DIR to a fresh empty directory')
        if cached_files_before:
            raise RuntimeError(f'compile cache is not empty: {cache_dir}')
        observations = [steps[index % 2].observation for index in range(args.batch_size)]
        spaces = [steps[index % 2].space for index in range(args.batch_size)]
        _sync()
        started = time.perf_counter()
        sessions = [PolicySession(model, seed=100 + index)
                    for index in range(args.batch_size)]
        with torch.inference_mode(), torch.autocast('mps', dtype=torch.bfloat16):
            actions, _ = PolicySession.act_batch(sessions, observations, spaces)
        _sync()
        first_decision_ms = (time.perf_counter() - started) * 1000
        steady_samples: list[float] = []
    else:
        first_decision_ms = None
        warmups, repeats = 2, 7
        steady_samples = []
        final_actions: list[tuple[str, ...]] = []
        for iteration in range(warmups + repeats):
            sessions, observations, spaces = _prepare_sessions(
                model, steps, args.batch_size, args.history_decisions)
            if iteration < warmups:
                with torch.inference_mode(), torch.autocast('mps', dtype=torch.bfloat16):
                    PolicySession.act_batch(sessions, observations, spaces)
                _sync()
                del sessions
                continue
            _sync()
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast('mps', dtype=torch.bfloat16):
                final_actions, _ = PolicySession.act_batch(sessions, observations, spaces)
            _sync()
            steady_samples.append((time.perf_counter() - started) * 1000)
            del sessions
        actions = final_actions

    cache_files_after = sum(1 for path in cache_dir.rglob('*') if path.is_file()) \
        if cache_dir.exists() else 0
    result = {
        'device': 'mps', 'torch': torch.__version__, 'machine': platform.machine(),
        'backend': args.backend, 'precision': 'bf16', 'batch_size': args.batch_size,
        'mode': 'compiled_first_decision' if args.compiled else 'eager_history_probe',
        'weight_sha256': _state_hash(model),
        'source_file': scene_trace_module.__file__,
        'source_file_sha256': hashlib.sha256(
            Path(scene_trace_module.__file__).read_bytes()).hexdigest(),
        'history_prefix_decisions': args.history_decisions,
        'history_prefix_sequence': [
            'map' if (session_index + history_index) % 2 == 0 else 'card-selection'
            for session_index in range(args.batch_size)
            for history_index in range(args.history_decisions)
        ],
        'measured_scene_sequence': [
            'map' if index % 2 == 0 else 'card-selection'
            for index in range(args.batch_size)
        ],
        'measured_action_tokens': [list(action) for action in actions],
        'first_decision_including_session_creation_ms': first_decision_ms,
        'steady_batch_total_ms': steady_samples,
        'median_batch_total_ms': statistics.median(steady_samples)
        if steady_samples else None,
        'p95_batch_total_ms': max(steady_samples) if steady_samples else None,
        'warmup_calls': 0 if args.compiled else 2,
        'repeat': 1 if args.compiled else 7,
        'compile_targets': ['scene', 'action_encoder', 'query_head'] if args.compiled else [],
        'compile_cache': {
            'directory': str(cache_dir),
            'environment_override': os.environ.get('TORCHINDUCTOR_CACHE_DIR'),
            'directory_existed_before': cache_exists_before,
            'files_before': cached_files_before,
            'files_after': cache_files_after,
        },
        'limitations': [
            'Weights/model construction and process startup are outside the first-decision timer.',
            'Compiled timing starts at session creation and includes the first complete decision; '
            'it uses a fresh empty inductor cache when the command sets a new cache directory.',
            'History probes use the two protocol fixtures and do not represent production '
            'history distributions or full-game scene-size tails.',
        ],
    }
    target = args.output or Path(
        f'/tmp/autospire-supplement-{args.backend}-bf16-b{args.batch_size}'
        f'-h{args.history_decisions}-compiled{int(args.compiled)}.json'
    )
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    print(f'evidence: {target}')


if __name__ == '__main__':
    main()

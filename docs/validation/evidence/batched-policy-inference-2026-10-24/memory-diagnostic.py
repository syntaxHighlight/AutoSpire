from __future__ import annotations

import argparse
import json
import platform
import resource
import threading
import time
from dataclasses import replace
from pathlib import Path

import torch

from policy.scene_trace import PolicySession, SceneTracePolicy
from tests.policy.test_policy_session import _policy, _step


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB. The requested run is local macOS.
    return int(value if platform.system() == 'Darwin' else value * 1024)


def _mps_memory_sample() -> dict[str, int | None]:
    return {
        'current_allocated_bytes': int(torch.mps.current_allocated_memory()),
        'driver_allocated_bytes': int(torch.mps.driver_allocated_memory())
        if hasattr(torch.mps, 'driver_allocated_memory') else None,
    }


def _poll_memory(stop: threading.Event, interval_seconds: float,
                 samples: list[dict[str, int | None]]) -> None:
    while not stop.is_set():
        samples.append(_mps_memory_sample())
        stop.wait(interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Bounded MPS peak-memory sampling; performs no timing benchmark.'
    )
    parser.add_argument('--backend', choices=('sdpa', 'gdn2'), required=True)
    parser.add_argument('--batch-size', type=int, choices=(1, 8), required=True)
    parser.add_argument('--calls', type=int, default=5)
    parser.add_argument('--sample-interval-ms', type=float, default=2.0)
    parser.add_argument('--max-seconds', type=float, default=60.0)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.calls < 1 or args.sample_interval_ms <= 0 or args.max_seconds <= 0:
        parser.error('calls and sampling/time bounds must be positive')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')

    steps = [_step('map'), _step('card-selection')]
    source = _policy(steps)
    model = (source if args.backend == 'sdpa' else SceneTracePolicy(
        replace(source.policy_config, trace_backend=args.backend)
    )).to('mps').eval()
    model.inference_precision = 'bf16'
    sessions = [PolicySession(model, seed=100 + index) for index in range(args.batch_size)]
    observations = [steps[index % 2].observation for index in range(args.batch_size)]
    spaces = [steps[index % 2].space for index in range(args.batch_size)]
    for index, session in enumerate(sessions):
        prefix = steps[(index + 1) % 2]
        session.act(prefix.observation, prefix.space)
    torch.mps.synchronize()

    samples: list[dict[str, int | None]] = []
    before_rss_max = _rss_bytes()
    before_mps = _mps_memory_sample()
    started = time.monotonic()
    stop = threading.Event()
    poller = threading.Thread(
        target=_poll_memory,
        args=(stop, args.sample_interval_ms / 1000.0, samples),
        name='mps-memory-sampler',
        daemon=True,
    )
    poller.start()
    completed_calls = 0
    try:
        for _ in range(args.calls):
            if time.monotonic() - started >= args.max_seconds:
                break
            PolicySession.act_batch(sessions, observations, spaces, sample=False)
            completed_calls += 1
        torch.mps.synchronize()
    finally:
        stop.set()
        poller.join(timeout=1.0)
    elapsed = time.monotonic() - started
    after_rss_max = _rss_bytes()
    after_mps = _mps_memory_sample()
    peaks = {
        key: max((int(row[key]) for row in samples if row[key] is not None), default=None)
        for key in ('current_allocated_bytes', 'driver_allocated_bytes')
    }
    result = {
        'device': 'mps',
        'torch': torch.__version__,
        'machine': platform.machine(),
        'backend': args.backend,
        'precision': 'bf16',
        'batch_size': args.batch_size,
        'fixture': 'map and card-selection policy session test observations',
        'model_config': {
            'dimension': model.policy_config.dimension,
            'scene_layers': model.policy_config.scene_layers,
            'trace_layers': model.policy_config.trace_layers,
            'scene_loops': model.policy_config.scene_loops,
            'trace_loops': model.policy_config.trace_loops,
        },
        'history_prefix_decisions': 1,
        'calls_requested': args.calls,
        'calls_completed': completed_calls,
        'sampling_interval_ms': args.sample_interval_ms,
        'sample_count': len(samples),
        'elapsed_seconds_unrelated_to_latency_benchmark': elapsed,
        'process_peak_rss_bytes_before_batch_window': before_rss_max,
        'process_peak_rss_bytes_after_batch_window': after_rss_max,
        'process_peak_rss_delta_bytes': max(0, after_rss_max - before_rss_max),
        'mps_memory_before_window': before_mps,
        'mps_sampled_peaks_bytes': peaks,
        'mps_memory_after_window': after_mps,
        'limitations': [
            'This is a separate-process memory diagnostic; it does not report latency.',
            'ru_maxrss is process lifetime peak RSS, not device-only memory.',
            'MPS values are bounded-interval samples and their maxima are lower bounds '
            'on transient peaks, not exact GPU peak allocation.',
            'Sampling is bounded by calls and max-seconds; sub-interval peaks may be missed.',
        ],
    }
    output = args.output or Path(
        f'/tmp/autospire-batch-memory-{args.backend}-bf16-b{args.batch_size}.json'
    )
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    print(f'evidence: {output}')


if __name__ == '__main__':
    main()

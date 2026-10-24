"""Bounded fixed-fixture policy forward/backward measurement for old/new source."""
import argparse
import json
import platform
import resource
import statistics
import time

import torch
from tests.policy.test_scene_trace import example, policy


def sync(device: str) -> None:
    if device == 'mps':
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        raise ValueError('use nonnegative warmup and positive repeat')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is not available')
    torch.manual_seed(7)
    torch.set_num_threads(2)
    step = example()
    model = policy(step).to(args.device).train()
    timings = []
    for index in range(args.warmup + args.repeat):
        model.zero_grad(set_to_none=True)
        sync(args.device)
        started = time.perf_counter()
        with torch.autocast(args.device, dtype=torch.bfloat16,
                            enabled=args.precision == 'bf16'):
            memory = model.encode([[step, step]])
            result = model.supervise(memory)
            result.loss.backward()
        sync(args.device)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if index >= args.warmup:
            timings.append(elapsed_ms)
    result_data = {
        'device': args.device,
        'precision': args.precision,
        'torch': torch.__version__,
        'platform': platform.platform(),
        'fixture': 'tests/fixtures/protocol/card-selection.json',
        'config': model.policy_config.to_dict() | {'vocabulary': 'fixture-derived'},
        'history_slots': 2,
        'warmup': args.warmup,
        'repeat': args.repeat,
        'forward_loss_backward_ms': timings,
        'median_ms': statistics.median(timings),
        'max_ms': max(timings),
        'max_rss_platform_units': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'mps_available': torch.backends.mps.is_available(),
    }
    if args.device == 'mps':
        result_data['mps_current_allocated_bytes_after_last_iteration'] = torch.mps.current_allocated_memory()
        result_data['mps_driver_allocated_bytes_after_last_iteration'] = torch.mps.driver_allocated_memory()
    with open(args.out, 'w') as output:
        json.dump(result_data, output, indent=2, default=str)
        output.write('\n')
    print(json.dumps(result_data, indent=2, default=str))


if __name__ == '__main__':
    main()

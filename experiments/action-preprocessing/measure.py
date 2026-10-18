"""Bounded real-trajectory comparison; run each revision in a fresh process.

Use PYTHONPATH=<frozen revision>/src for the baseline. Timing runs exclude
profiling; a separate diagnostic pass synchronizes named stage boundaries.
"""

import argparse
import hashlib
import inspect
import json
import resource
import statistics
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any
from unittest.mock import patch

import torch

from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from replay.playback.projection import boundary_projection
from training.data.dataset import TraceDataset
from training.trainer import evaluate, update


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--repetitions', type=int, default=2)
    parser.add_argument('--loops', type=int, default=1)
    parser.add_argument('--evaluation-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(7)

    def synchronize() -> None:
        if args.device == 'mps':
            torch.mps.synchronize()

    def timed(function: Callable[[], Any]) -> tuple[Any, float]:
        synchronize()
        started = time.perf_counter()
        result = function()
        synchronize()
        return result, time.perf_counter() - started

    report: dict[str, Any] = dict(
        torch=torch.__version__, device=args.device, threads=2, seed=7,
        index=args.index, repetitions=args.repetitions, warmup=1,
        dimension=16, heads=2, summary_tokens=1, scene_layers=1, trace_layers=1,
        trace_loops=args.loops, synchronization='MPS before and after timed region',
        memory_method='RSS process high-water; MPS driver sampled every 50 ms; not additive',
    )
    report['rss_before_prepare'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    inputs, report['prepare_seconds'] = timed(lambda: TraceDataset.prepare(
        args.dataset, boundary=lambda raw, a: boundary_projection(raw, ascension=a),
        measurement_only=True))
    report['rss_after_prepare'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    trajectory, report['trajectory_read_seconds'] = timed(lambda: inputs.trajectories[args.index])
    report['source_fingerprint'] = inputs.fingerprint
    report['scenes'] = len(trajectory)
    report['action_tokens'] = sum(len(step.action or ()) for step in trajectory)
    print(json.dumps(dict(stage='prepared', scenes=len(trajectory),
                          prepare_seconds=report['prepare_seconds'],
                          read_seconds=report['trajectory_read_seconds'])), flush=True)
    report['scene_types'] = sorted({step.observation.scene_type for step in trajectory}) if (
        hasattr(trajectory[0].observation, 'scene_type')) else []
    del trajectory
    report['iteration_loading'] = 'Each update and evaluation reads through the dataset index'
    model = SceneTracePolicy(SceneTraceConfig(
        inputs.vocabulary, dimension=16, heads=2, scene_layers=1, trace_layers=1,
        summary_tokens=1, trace_loops=args.loops,
    )).to(args.device)
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    peak = [0]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(.05):
            if args.device == 'mps':
                peak[0] = max(peak[0], torch.mps.driver_allocated_memory())

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        durations = []
        if not args.evaluation_only:
            for repetition in range(args.repetitions + 1):
                model.load_state_dict(initial)
                model.train()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
                details, duration = timed(lambda: update(
                    model, [optimizer], ([inputs.trajectories[args.index]] for _ in range(1))))
                if repetition:
                    durations.append(duration)
                print(json.dumps(dict(stage='training', repetition=repetition,
                                      seconds=duration, **details)), flush=True)
            report['training_seconds'] = durations
            report['training_median_seconds'] = statistics.median(durations)
            report['training'] = details
        model.load_state_dict(initial)
        model.eval()
        # One untimed warmup followed by complete public evaluation repetitions.
        _, warmup = timed(lambda: evaluate(
            model, (inputs.trajectories[args.index] for _ in range(1))))
        print(json.dumps(dict(stage='evaluation_warmup', seconds=warmup)), flush=True)
        evaluation_times = []
        for repetition in range(args.repetitions):
            metrics, duration = timed(lambda: evaluate(
                model, (inputs.trajectories[args.index] for _ in range(1))))
            evaluation_times.append(duration)
            print(json.dumps(dict(stage='evaluation', seconds=duration)), flush=True)
        report['evaluation_seconds'] = evaluation_times
        report['evaluation'] = metrics

        # Separate intrusive diagnostic: timings are sums of synchronized regions,
        # not a decomposition of the uninstrumented throughput result above.
        stages: dict[str, float] = defaultdict(float)

        @contextmanager
        def measure_method(owner: Any, name: str, label: str) -> Iterator[None]:
            original = getattr(owner, name)

            def measured(*values: Any, **keywords: Any) -> Any:
                value, seconds = timed(lambda: original(*values, **keywords))
                stages[label] += seconds
                return value

            with patch.object(owner, name, measured):
                yield

        decode = model.act_trajectory

        def decoded(*values: Any, **keywords: Any) -> Any:
            result = decode(*values, **keywords)
            report['decoded_actions_sha256'] = hashlib.sha256(
                json.dumps(result, separators=(',', ':')).encode()).hexdigest()
            return result

        source, first_line = inspect.getsourcelines(inspect.unwrap(evaluate))
        starts = [first_line + i for i, line in enumerate(source)
                  if 'statistics = ' in line or 'per_action: dict' in line]
        finishes = [first_line + i for i, line in enumerate(source) if 'decoded_actions = ' in line]
        metric_start = [0.0]
        evaluator_code = inspect.unwrap(evaluate).__code__

        def trace(frame: FrameType, event: str, arg: object) -> Any:
            if frame.f_code is not evaluator_code:
                return None
            if event == 'line' and frame.f_lineno in starts:
                synchronize()
                metric_start[0] = time.perf_counter()
            if event == 'line' and frame.f_lineno in finishes and metric_start[0]:
                synchronize()
                stages['metric_device_reduction_and_readback'] += (
                    time.perf_counter() - metric_start[0])
                metric_start[0] = 0
            return trace

        with measure_method(model, 'encode', 'scene_encode_and_binding'), \
                measure_method(model.trace, 'forward', 'trace_full_forward'), \
                measure_method(model.trace, 'incremental', 'trace_incremental'), \
                measure_method(model, '_scores', 'action_head'), \
                patch.object(model, 'act_trajectory', decoded):
            sys.settrace(trace)
            try:
                evaluate(model, (inputs.trajectories[args.index] for _ in range(1)))
            finally:
                sys.settrace(None)
        report['diagnostic_synchronized_seconds'] = dict(stages)
        report['metric_region_available'] = bool(starts)
    finally:
        stop.set()
        thread.join()
    report['sampled_mps_driver_peak_bytes'] = peak[0]
    report['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report['limitations'] = [
        'Two fixed real regression paths; measurement_only, not training or generalization evidence',
        'Single-trajectory parsing and full-history model activation are not bounded independently of length',
        'Diagnostic synchronization/line tracing changes scheduling; compare throughput separately',
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

"""Bounded real-data updates, using the production config, planner and update.

Run each comparison in a fresh process. Use --set runtime.mps.prefer_metal=false to override
YAML for the native default (the environment value '0' still enables Metal).
No replay or dataset rebuild.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from training.config import parse_args, resolved_config
from training.process_memory import current_process_memory
from training.runtime import apply_mps_environment

if TYPE_CHECKING:
    import torch
    from torch import Tensor


def synchronize(device: torch.device) -> None:
    import torch

    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def memory(device: torch.device) -> dict[str, int]:
    import torch

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = dict(current_process_memory(), process_lifetime_peak_rss_bytes=int(
        peak if sys.platform == 'darwin' else peak * 1024))
    if device.type == 'mps':
        result.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_bytes=torch.mps.driver_allocated_memory())
    return result


def source_identity() -> dict[str, str]:
    from training.trainer import update

    root = Path(update.__code__.co_filename).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(str(path.relative_to(root)).encode() + b'\0')
        digest.update(path.read_bytes())
    return dict(source_root=str(root), source_sha256=digest.hexdigest(),
                invocation_git_head=subprocess.check_output(
                    ['git', 'rev-parse', 'HEAD'], text=True).strip())


class Stages:
    def __init__(self, device: torch.device, max_footprint_bytes: int = 0) -> None:
        self.device = device
        self.max_footprint_bytes = max_footprint_bytes
        self.seconds: dict[str, float] = defaultdict(float)
        self.current = 'setup'
        synchronize(device)
        self.previous = time.perf_counter()

    def __call__(self, stage: str) -> None:
        synchronize(self.device)
        now = time.perf_counter()
        self.seconds[self.current] += now - self.previous
        self.previous, self.current = now, stage
        if self.max_footprint_bytes and current_process_memory().get(
                'physical_footprint_bytes', 0) > self.max_footprint_bytes:
            raise MemoryError('diagnostic footprint budget exceeded at a stage boundary')


class MemoryWindow:
    """Bounded, diagnostic-only sampling; never synchronizes the device."""

    def __init__(self, device: torch.device, interval_ms: float) -> None:
        self.device = device
        self.interval = interval_ms / 1000
        self.stop_event = threading.Event()
        self.peaks: dict[str, int] = {}
        self.samples = 0
        self.errors: list[str] = []
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self) -> None:
        while not self.stop_event.is_set():
            try:
                for key, value in memory(self.device).items():
                    self.peaks[key] = max(self.peaks.get(key, 0), value)
                self.samples += 1
            except RuntimeError as error:
                self.errors.append(str(error))
                return
            self.stop_event.wait(self.interval)

    def finish(self) -> dict[str, object]:
        self.stop_event.set()
        self.thread.join()
        return dict(interval_ms=self.interval * 1000, samples=self.samples,
                    sampled_maxima=self.peaks, errors=self.errors,
                    note='Separate diagnostic run; sampled maxima are lower bounds. '
                         'Short-lived peaks may fall between samples; no device synchronization.')


def selective_checkpoint(function: Callable[..., object], *args: Tensor,
                         use_reentrant: bool = False) -> object:
    import torch
    from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

    # Shared loops can hit autocast's weight cache only in the original forward.
    # SAC requires the same cast sequence during recomputation. Preserve BF16
    # execution but disable that cache within Trace checkpoints in this experiment.
    with torch.autocast('mps', enabled=torch.is_autocast_enabled('mps'),
                        dtype=torch.get_autocast_dtype('mps'), cache_enabled=False):
        return checkpoint(function, *args, use_reentrant=use_reentrant, context_fn=partial(
            create_selective_checkpoint_contexts,
            [torch.ops.autospire.gdn2_wy_bucket_forward.default]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/train/scene-trace.yaml'))
    parser.add_argument('--set', dest='overrides', action='append', default=[],
                        metavar='PATH=VALUE', help='override a canonical training config path; repeatable')
    parser.add_argument('--sequence', default='0,0,0,1,2',
                        help='production optimizer-update indices; repeated indices measure warm shapes')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', choices=('on', 'off', 'selective'),
                        help='override activation checkpointing after --set; selective saves '
                             'GDN2 WY outputs/workspaces inside Trace checkpoints')
    parser.add_argument('--shapes', action='store_true', help='separate diagnostic run, not throughput')
    parser.add_argument('--memory-sample-ms', type=float, default=0,
                        help='separate diagnostic run; 0 disables background memory sampling')
    parser.add_argument('--max-footprint-gib', type=float, default=0,
                        help='optional diagnostic stop budget checked at stage boundaries')
    parser.add_argument('--save-state', type=Path, help='optional final parameters and gradients')
    args = parser.parse_args()
    sequence = tuple(int(item) for item in args.sequence.split(','))
    if not sequence or any(index < 0 for index in sequence):
        parser.error('sequence requires nonnegative update indices')
    if not math.isfinite(args.memory_sample_ms) or args.memory_sample_ms < 0:
        parser.error('memory sample interval must be finite and nonnegative')
    if not math.isfinite(args.max_footprint_gib) or args.max_footprint_gib < 0:
        parser.error('footprint budget must be finite and nonnegative')
    overrides = [argument for value in args.overrides for argument in ('--set', value)]
    if args.checkpoint is not None:
        overrides.extend(('--set', 'training.activation_checkpointing='
                          + ('false' if args.checkpoint == 'off' else 'true')))
    config = parse_args(['--config', str(args.config), *overrides])
    apply_mps_environment(config)

    import torch
    from torch import Tensor, nn

    from policy.scene_trace import SceneTracePolicy
    from training.batching import plan_epoch
    from training.data.loading import load_microbatches
    from training.model_setup import configure_model_runtime, model_config, parameter_report
    from training.optimizers import build_optimizers, build_schedulers
    from training.preprocessing.loading import load_dataset
    from training.trainer import update
    if args.checkpoint == 'selective' and (config.device != 'mps' or config.trace_backend != 'gdn2'):
        parser.error('selective checkpoint diagnostic requires MPS with the GDN2 backend')
    if config.data_workers:
        parser.error('this baseline measures synchronous loading; use data_workers: 0')
    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    started = time.perf_counter()
    inputs = load_dataset(config.dataset)
    if inputs.trace_lengths is None:
        raise ValueError('benchmark requires existing length metadata; do not rebuild here')
    plan = plan_epoch(inputs.train, dict(enumerate(inputs.trace_lengths)), seed=config.seed,
                      batch_size=config.batch_size, bucket_size=config.bucket_size,
                      batch_tokens=config.batch_tokens, accumulation_steps=config.accumulation_steps,
                      accumulation_tokens=config.accumulation_tokens)
    if max(sequence) >= len(plan):
        raise ValueError('requested update exceeds the training plan')
    selected = [plan[index] for index in sequence]
    data_setup = time.perf_counter() - started
    model = SceneTracePolicy(model_config(config, inputs.vocabulary)).to(device).train()
    configure_model_runtime(model, config)
    optimizers = build_optimizers(model, config)
    total_steps = sum(len(plan_epoch(
        inputs.train, dict(enumerate(inputs.trace_lengths)), seed=config.seed + epoch,
        batch_size=config.batch_size, bucket_size=config.bucket_size,
        batch_tokens=config.batch_tokens, accumulation_steps=config.accumulation_steps,
        accumulation_tokens=config.accumulation_tokens)) for epoch in range(config.epochs))
    schedulers = build_schedulers(optimizers, config, total_steps)
    shape_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    handles = []
    if args.shapes:
        def observe(name: str, module: nn.Module, values: tuple[object, ...]) -> None:
            if values and isinstance(values[0], Tensor):
                value = values[0]
                key = f'{tuple(value.shape)}:{value.dtype}'
                shape_counts[name][key] += 1
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                handles.append(module.register_forward_pre_hook(partial(observe, name)))
    report: dict[str, Any] = dict(
        format='autospire-training-performance-v1', status='running',
        config=resolved_config(config),
        versions={name: version(name) for name in ('torch', 'numpy', 'tilelang')},
        system=platform.platform(), machine=platform.machine(), cpu_count=os.cpu_count(),
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        **source_identity(),
        environment={key: value for key, value in os.environ.items()
                     if key.startswith(('PYTORCH_', 'OMP_', 'VECLIB_', 'TILELANG_'))},
        dataset_fingerprint=inputs.fingerprint, vocabulary=inputs.vocabulary.fingerprint(),
        data_setup_seconds=data_setup, parameter_report=parameter_report(model, optimizers),
        sequence=sequence, selected=selected,
        trace_lengths={str(i): inputs.trace_lengths[i]
                       for batches in selected for batch in batches for i in batch},
        timing='synchronized stage boundaries; no profiler; loading included in end_to_end',
        shapes_diagnostic=args.shapes, samples=[], initial_memory=memory(device),
        checkpoint_strategy=args.checkpoint or 'config',
        checkpoint_saved_operator=('autospire::gdn2_wy_bucket_forward'
                                   if args.checkpoint == 'selective' else None),
        trace_checkpoint_autocast_cache=False if args.checkpoint == 'selective' else 'unchanged',
        memory_diagnostic=args.memory_sample_ms > 0,
        max_footprint_gib=args.max_footprint_gib,
        limitations='Boundary memory is not sampled peak; RSS/footprint/MPS are not additive. '
                    'Finite window does not establish long-term convergence or absence of leaks.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for number, (index, batches) in enumerate(zip(sequence, selected, strict=True)):
        synchronize(device)
        start = time.perf_counter()
        with load_microbatches(inputs.trajectories, batches, workers=0,
                               prefetch_factor=config.prefetch_factor, seed=config.seed,
                               data_jit=config.data_jit) as stream:
            loaded = list(stream)
        loading = time.perf_counter() - start
        stages = Stages(device, int(args.max_footprint_gib * 2**30))
        learning_rates = [[group['lr'] for group in optimizer.param_groups]
                          for optimizer in optimizers]
        sampler = MemoryWindow(device, args.memory_sample_ms) if args.memory_sample_ms else None
        sampling: dict[str, object] | None = None
        if sampler is not None:
            sampler.thread.start()
        try:
            # Diagnostic only: each Trace checkpoint gets fresh SAC contexts.
            # Save all seven custom-op outputs, including the five WY workspaces;
            # keep Scene/action checkpointing and mutation checks unchanged.
            selective = patch('policy.gdn2_trace.checkpoint', selective_checkpoint)
            with selective if args.checkpoint == 'selective' else nullcontext():
                details = update(model, optimizers, loaded, precision=config.precision,
                                 value_loss_weight=config.value_loss_weight, stage_callback=stages)
        except MemoryError as error:
            if sampler is not None:
                sampling = sampler.finish()
                sampler = None
            report.update(status='memory_budget_exceeded', aborted_update=dict(
                number=number, plan_index=index, stage=stages.current, error=str(error),
                stages_seconds=dict(stages.seconds), memory=memory(device),
                memory_sampling=sampling))
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            raise
        finally:
            if sampler is not None:
                sampling = sampler.finish()
        if details['updated']:
            for scheduler in schedulers:
                scheduler.step()
        synchronize(device)
        elapsed = time.perf_counter() - start
        if any(not math.isfinite(value) for value in details.values()):
            raise RuntimeError('nonfinite update result')
        sample = dict(number=number, plan_index=index, learning_rates=learning_rates,
                      loading_seconds=loading,
                      stages_seconds=dict(stages.seconds), end_to_end_seconds=elapsed,
                      details=details, memory=memory(device), memory_sampling=sampling)
        report['samples'].append(sample)
        del loaded
        report['released_memory'] = memory(device)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(sample), flush=True)
    for handle in handles:
        handle.remove()
    report['linear_shapes'] = dict(shape_counts)
    report['summary'] = {str(index): dict(
        samples=len(values := [s['end_to_end_seconds'] for s in report['samples']
                               if s['plan_index'] == index and s['number'] > 0]),
        median=statistics.median(values), minimum=min(values), maximum=max(values))
        for index in set(sequence) if any(s['plan_index'] == index and s['number'] > 0
                                          for s in report['samples'])}
    if args.save_state:
        args.save_state.parent.mkdir(parents=True, exist_ok=True)
        state = dict(parameters={name: p.detach().cpu() for name, p in model.named_parameters()},
                     gradients={name: p.grad.detach().cpu() for name, p in model.named_parameters()
                                if p.grad is not None})
        if any(not bool(torch.isfinite(value).all())
               for group in state.values() for value in group.values()):
            raise RuntimeError('nonfinite final parameter or gradient')
        torch.save(state, args.save_state)
        report['final_state_sha256'] = hashlib.sha256(args.save_state.read_bytes()).hexdigest()
    report['status'] = 'complete'
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()

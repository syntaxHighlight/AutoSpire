"""Replay a bounded checkpoint continuation with host/GC/GPU timelines.

This diagnostic never calls train(), writes a checkpoint, or logs to the source
experiment. --output must be a new directory outside that experiment. Host
stage timestamps describe Python submission boundaries, not GPU completion.
Run comparisons in fresh processes; restoring RNG cannot restore driver caches.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from training.config import compilation_signature, parse_args, resolved_config
from training.runtime import apply_mps_environment

if TYPE_CHECKING:
    import torch


GPU_SAMPLER = r'''
import json
import re
import signal
import subprocess
import sys
import time

origin, destination = int(sys.argv[1]), sys.argv[2]
running = True
def stop(signum, frame):
    global running
    running = False
signal.signal(signal.SIGTERM, stop)
with open(destination, 'w') as output:
    for _ in range(7200):
        if not running:
            break
        started = time.perf_counter_ns()
        row = {'t_ns': started - origin}
        try:
            result = subprocess.run(
                ['ioreg', '-r', '-c', 'AGXAccelerator', '-l'],
                check=True, capture_output=True, text=True, timeout=3)
            values = {key: int(value) for key, value in re.findall(
                r'"(Device Utilization %|Renderer Utilization %|Tiler Utilization %)"=(\d+)',
                result.stdout)}
            if not values:
                raise ValueError('ioreg returned no GPU utilization counters')
            row.update(values)
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            row['error'] = str(error)
        row['read_end_ns'] = time.perf_counter_ns() - origin
        output.write(json.dumps(row) + '\n')
        output.flush()
        time.sleep(max(0, 0.5 - (time.perf_counter_ns() - started) / 1e9))
'''


class Timeline:
    """Keep bounded metadata; callbacks do no device reads or synchronization."""

    def __init__(self, directory: Path) -> None:
        self.origin_ns = time.perf_counter_ns()
        self.unix_origin_ns = time.time_ns()
        self.events: list[dict[str, object]] = []
        self.samples: list[dict[str, object]] = []
        self.errors: list[str] = []
        self.dropped_events = 0
        self.update_number: int | None = None
        self.microbatch = -1
        self.gpu_path = directory / 'gpu-samples.jsonl'
        self.gpu_process: subprocess.Popen[bytes] | None = None

    def stamp(self) -> int:
        return time.perf_counter_ns() - self.origin_ns

    def mark(self, event: str, **values: object) -> None:
        if len(self.events) >= 50_000:
            self.dropped_events += 1
            return
        self.events.append(dict(t_ns=self.stamp(), event=event,
                                update=self.update_number, **values))

    def stage(self, name: str) -> None:
        if name == 'forward':
            self.microbatch += 1
        self.mark('stage', stage=name, microbatch=self.microbatch)

    def collection(self, phase: str, info: dict[str, int]) -> None:
        self.mark('gc', phase=phase, **info)

    def start(self) -> None:
        if platform.system() != 'Darwin':
            self.errors.append('ioreg GPU utilization is available only on macOS')
            return
        self.gpu_process = subprocess.Popen(
            [sys.executable, '-c', GPU_SAMPLER, str(self.origin_ns), str(self.gpu_path)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def finish(self) -> None:
        if self.gpu_process is None:
            return
        if self.gpu_process.poll() is None:
            self.gpu_process.terminate()
            try:
                self.gpu_process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.gpu_process.kill()
                self.gpu_process.wait()
        if self.gpu_path.exists():
            for line in self.gpu_path.read_text().splitlines():
                row = json.loads(line)
                if 'error' in row:
                    if len(self.errors) < 10:
                        self.errors.append(str(row['error']))
                else:
                    self.samples.append(row)
            self.gpu_path.unlink()
        if not self.samples:
            self.errors.append('independent GPU sampler produced no valid samples')


def synchronize(device: torch.device) -> None:
    import torch

    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def memory(device: torch.device) -> dict[str, int]:
    import torch

    from training.process_memory import current_process_memory

    result = current_process_memory()
    if device.type == 'mps':
        result.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_bytes=torch.mps.driver_allocated_memory())
    return result


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f'{path} must contain a JSON object')
    return value


def reject_conversion(*args: object, **kwargs: object) -> None:
    raise ValueError('dataset requires a conversion sidecar write; diagnostic requires prepared inputs')


def verify_signature(config: argparse.Namespace, state: dict[str, Any],
                     saved_signature: dict[str, Any], fingerprint: str,
                     vocabulary: str, trace_metadata: dict[str, str | int | float | bool]) -> None:
    from policy.contracts import schema_fingerprint

    if state['version'] != 'scene-trace-training-v6' or state['signature'] != saved_signature:
        raise ValueError('checkpoint version/signature differs from resolved-config.json')
    if state['phase'] != 'training':
        raise ValueError('checkpoint must be in training phase; evaluation/finalization is not replayed')
    if state['fingerprint'] != fingerprint:
        raise ValueError('checkpoint dataset fingerprint differs from prepared inputs')
    expected: dict[str, object] = dict(
        workflow='all-trajectories-policy-value-v1', schema=schema_fingerprint(),
        vocabulary=vocabulary, trace_backbone=trace_metadata,
        batching=dict(version=1, bucket_size=config.bucket_size, batch_tokens=config.batch_tokens,
                      accumulation_tokens=config.accumulation_tokens),
    )
    expected.update(compilation_signature(config))
    if saved_signature.get('compile_targets') != expected['compile_targets']:
        raise ValueError('run configuration differs at signature.compile_targets')
    for key, value in saved_signature.items():
        # Engine evaluation is not executed; its historical identity is already
        # checked by checkpoint/signature equality above.
        if key == 'evaluation_engine':
            continue
        current = expected[key] if key in expected else getattr(config, key)
        if current != value:
            raise ValueError(f'run configuration/current implementation differs at signature.{key}')


def replay(args: argparse.Namespace, timeline: Timeline,
           report: dict[str, Any], save: Callable[[], None]) -> None:
    run_directory = args.run_directory.resolve()
    run_config_path = run_directory / 'run-config.json'
    config = parse_args(['--config', str(run_config_path)])
    # Accept legacy and canonical config layouts. The checkpoint signature below
    # checks effective training semantics rather than the serialized field names.
    if config.output.resolve() != run_directory:
        raise ValueError('run configuration output does not match --run-directory')
    original_environment = read_object(run_directory / 'runtime-environment.json')['mps']
    if not isinstance(original_environment, dict):
        raise ValueError('invalid saved MPS launch environment')
    for key, value in original_environment.items():
        if not isinstance(key, str) or not key.startswith('PYTORCH_'):
            raise ValueError('unexpected saved MPS environment key')
        if value is None:
            os.environ.pop(key, None)
        elif isinstance(value, str):
            os.environ[key] = value
        else:
            raise ValueError('invalid saved MPS environment value')
    environment = apply_mps_environment(config)
    if config.device == 'mps' and environment != original_environment:
        raise ValueError('saved run configuration differs from original MPS launch environment')

    import torch

    from policy.scene_trace import SceneTracePolicy
    from training.batching import plan_epoch
    from training.data.loading import load_microbatches
    from training.model_setup import configure_model_runtime, model_config, parameter_report
    from training.optimizers import build_optimizers, build_schedulers
    from training.preprocessing.loading import load_dataset
    from training.trainer import update

    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    device = torch.device(config.device)
    checkpoint = run_directory / 'checkpoints' / 'trace-latest.pt'
    timeline.mark('checkpoint_load_start')
    stat_before = checkpoint.stat()
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if (checkpoint.stat().st_mtime_ns, checkpoint.stat().st_size) != (
            stat_before.st_mtime_ns, stat_before.st_size):
        raise ValueError('checkpoint changed while loading')
    timeline.mark('checkpoint_load_end')
    timeline.mark('dataset_load_start')
    # load_dataset normally reads only; refuse legacy conversion publishing so
    # this diagnostic also guarantees that its inputs remain unchanged.
    with patch('training.preprocessing.loading._publish', reject_conversion):
        inputs = load_dataset(config.dataset)
    if config.catalog:
        catalog = read_object(Path(config.catalog))
        vocabulary = inputs.vocabulary.with_catalog(catalog)
        if vocabulary.fingerprint() != inputs.vocabulary.fingerprint():
            raise ValueError('prepared input vocabulary differs from training catalog')
        fingerprint = hashlib.sha256(
            (inputs.fingerprint + vocabulary.fingerprint()).encode()).hexdigest()
        inputs = replace(inputs, vocabulary=vocabulary, fingerprint=fingerprint)
    timeline.mark('dataset_load_end')
    if inputs.validation or inputs.trace_lengths is None:
        raise ValueError('diagnostic requires full prepared inputs with existing Trace lengths')
    policy_config = model_config(config, inputs.vocabulary)
    verify_signature(config, state, read_object(run_directory / 'resolved-config.json'),
                     inputs.fingerprint, inputs.vocabulary.fingerprint(), policy_config.trace_metadata())
    if state['report']['config'] != policy_config.to_dict():
        raise ValueError('model configuration differs from checkpoint report')
    dynamic = bool(config.bucket_size or config.batch_tokens or config.accumulation_tokens)
    lengths = {i: inputs.trace_lengths[i] if dynamic else 1 for i in inputs.train}
    if dynamic and max(lengths.values()) > config.max_trace_tokens:
        raise ValueError('prepared trajectory exceeds configured max_trace_tokens')

    def epoch_plan(epoch: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
        return plan_epoch(
            inputs.train, lengths, seed=config.seed + epoch, batch_size=config.batch_size,
            bucket_size=config.bucket_size, batch_tokens=config.batch_tokens,
            accumulation_steps=config.accumulation_steps, accumulation_tokens=config.accumulation_tokens)

    epoch, position = state['epoch'], state['position']
    if type(epoch) is not int or not 0 <= epoch < config.epochs or type(position) is not int:
        raise ValueError('checkpoint epoch/position is outside configured training')
    plan = epoch_plan(epoch)
    boundaries = [0]
    for group in plan:
        boundaries.append(boundaries[-1] + sum(len(batch) for batch in group))
    if position not in boundaries:
        raise ValueError('checkpoint position is not an optimizer-update boundary')
    start_index = boundaries.index(position)
    selected = plan[start_index:start_index + args.updates]
    if not selected:
        raise ValueError('checkpoint has no remaining training updates in current epoch')
    model = SceneTracePolicy(policy_config).to(device)
    configure_model_runtime(model, config)
    optimizers = build_optimizers(model, config)
    total_steps = (sum(len(epoch_plan(number)) for number in range(config.epochs))
                   if config.lr_schedule != 'constant' else 0)
    schedulers = build_schedulers(optimizers, config, total_steps)

    def restore(saved: dict[str, Any]) -> None:
        model.load_state_dict(saved['model'])
        for optimizer, optimizer_state in zip(optimizers, saved['optimizers'], strict=True):
            optimizer.load_state_dict(optimizer_state)
        for scheduler, scheduler_state in zip(schedulers, saved['schedulers'], strict=True):
            scheduler.load_state_dict(scheduler_state)
        torch.set_rng_state(saved['rng'])
        random.setstate(saved['python_rng'])
        if device.type == 'mps':
            torch.mps.set_rng_state(saved['device_rng'])
        elif device.type == 'cuda':
            torch.cuda.set_rng_state_all(saved['device_rng'])

    restore(state)
    global_updates = state['global_updates']
    report.update(
        config=resolved_config(config), mps_environment=environment,
        torch_version=torch.__version__, dataset_fingerprint=inputs.fingerprint,
        vocabulary_fingerprint=inputs.vocabulary.fingerprint(),
        checkpoint=dict(path=str(checkpoint), bytes=stat_before.st_size,
                        mtime_ns=stat_before.st_mtime_ns, epoch=epoch, position=position,
                        global_updates=global_updates, phase=state['phase']),
        parameters=parameter_report(model, optimizers),
        plan=dict(origin='deterministically regenerated from seed+epoch; checkpoint stores no plan',
                  epoch=epoch, first_update_index=start_index, epoch_update_count=len(plan),
                  requested_updates=args.updates, selected=selected,
                  trace_lengths={str(i): inputs.trace_lengths[i]
                                 for group in selected for batch in group for i in batch}),
        source_sha256=hashlib.sha256(b''.join(
            str(path.relative_to(Path('src'))).encode() + b'\0' + path.read_bytes()
            for path in sorted(Path('src').rglob('*.py')))).hexdigest(),
    )
    del state
    model.train()
    timeline.mark('initial_synchronize_start')
    synchronize(device)
    timeline.mark('initial_synchronize_end', memory=memory(device))
    save()
    if args.warmup_updates:
        warmup_groups = selected[:args.warmup_updates]
        warmup_batches = tuple(batch for group in warmup_groups for batch in group)
        timeline.mark('warmup_start', updates=len(warmup_groups))
        with load_microbatches(inputs.trajectories, warmup_batches, workers=config.data_workers,
                               prefetch_factor=config.prefetch_factor,
                               seed=config.seed + epoch, data_jit=config.data_jit) as warmup_stream:
            for number, group in enumerate(warmup_groups):
                timeline.update_number = -number - 1
                start_ns = timeline.stamp()
                timeline.mark('warmup_update_start', plan_index=start_index + number)
                batches = tuple(next(warmup_stream) for _ in group)
                details = update(model, optimizers, batches, precision=config.precision,
                                 value_loss_weight=config.value_loss_weight)
                del batches
                if details['updated']:
                    for scheduler in schedulers:
                        scheduler.step()
                elapsed = (timeline.stamp() - start_ns) / 1e9
                timeline.mark('warmup_update_end')
                report['warmup'].append(dict(number=number, plan_index=start_index + number,
                                             host_seconds=elapsed, details=details))
                print(f'warmup {number + 1}/{len(warmup_groups)} '
                      f'plan={start_index + number} seconds={elapsed:.3f}', flush=True)
        del warmup_stream, warmup_batches, warmup_groups, details
        timeline.update_number = None
        timeline.mark('warmup_restore_start')
        if (checkpoint.stat().st_mtime_ns, checkpoint.stat().st_size) != (
                stat_before.st_mtime_ns, stat_before.st_size):
            raise ValueError('checkpoint changed during warmup')
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        restore(state)
        del state
        timeline.mark('warmup_restore_synchronize_start')
        synchronize(device)
        timeline.mark('warmup_restore_end', memory=memory(device))
        save()
    print(f'ready pid={os.getpid()} epoch={epoch} position={position} '
          f'plan_index={start_index} updates={len(selected)}', flush=True)
    if args.gc_mode == 'disabled':
        gc.disable()
        timeline.mark('gc_disabled_for_replay')
    microbatches = tuple(batch for group in selected for batch in group)
    timeline.mark('loader_open_start')
    with load_microbatches(inputs.trajectories, microbatches, workers=config.data_workers,
                           prefetch_factor=config.prefetch_factor,
                           seed=config.seed + epoch, data_jit=config.data_jit) as stream:
        timeline.mark('loader_open_end')
        for number, group in enumerate(selected):
            timeline.update_number, timeline.microbatch = number, -1
            start_ns = timeline.stamp()
            timeline.mark('update_start', plan_index=start_index + number, memory=memory(device))
            timeline.mark('loading_start')
            batches = tuple(next(stream) for _ in group)
            timeline.mark('loading_end')
            details = update(model, optimizers, batches, precision=config.precision,
                             value_loss_weight=config.value_loss_weight, stage_callback=timeline.stage)
            del batches
            if details['updated']:
                global_updates += 1
                for scheduler in schedulers:
                    scheduler.step()
            position += sum(len(batch) for batch in group)
            elapsed = (timeline.stamp() - start_ns) / 1e9
            timeline.mark('update_end', memory=memory(device))
            sample = dict(number=number, plan_index=start_index + number, host_seconds=elapsed,
                          position=position, global_updates=global_updates, details=details,
                          learning_rates=[[g['lr'] for g in o.param_groups] for o in optimizers])
            report['updates'].append(sample)
            print(f'update {number + 1}/{len(selected)} plan={start_index + number} '
                  f'seconds={elapsed:.3f} microbatches={len(group)} loss={details["loss"]:.6f}',
                  flush=True)
    timeline.mark('final_synchronize_start')
    synchronize(device)
    timeline.mark('final_synchronize_end', memory=memory(device))
    report['status'] = 'complete'
    report['stop_reason'] = ('requested_updates' if len(selected) == args.updates else 'epoch_boundary')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new diagnostic directory')
    parser.add_argument('--updates', type=int, default=3)
    parser.add_argument('--warmup-updates', type=int, default=0,
                        help='pre-execute the first N selected updates, then restore checkpoint/RNG')
    parser.add_argument('--gc-mode', choices=('default', 'disabled'), default='default')
    args = parser.parse_args()
    if not 1 <= args.updates <= 100:
        parser.error('updates must be in [1, 100]')
    if not 0 <= args.warmup_updates <= args.updates:
        parser.error('warmup-updates must be in [0, updates]')
    if args.output.resolve().is_relative_to(args.run_directory.resolve()):
        parser.error('output must be outside the source experiment')
    args.output.mkdir(parents=True, exist_ok=False)
    timeline = Timeline(args.output)
    report: dict[str, Any] = dict(
        format='autospire-training-gpu-dips-v1', status='running',
        run_directory=str(args.run_directory.resolve()), gc_mode=args.gc_mode,
        requested_warmup_updates=args.warmup_updates, warmup=[],
        pid=os.getpid(),
        origin_perf_counter_ns=timeline.origin_ns, origin_unix_ns=timeline.unix_origin_ns,
        gc_thresholds=gc.get_threshold(), gc_initially_enabled=gc.isenabled(),
        gpu_interval_seconds=0.5, gpu_sampler='independent stdlib-only Python subprocess', updates=[],
        timing='Host submission boundaries only; no per-stage or per-update synchronization. '
               'Initial/final synchronization is explicitly marked. Production device reads remain.',
        limitations='ioreg is whole-device utilization, not process attribution. Driver/JIT caches, '
                    'memory pressure and other processes cannot be restored from a checkpoint. '
                    'Without warmup, the first update is cold in this new process. Warmup restores '
                    'checkpoint weights/optimizers/schedulers/RNG but retains driver/kernel caches. '
                    'Memory is boundary-only and not additive. '
                    'Capture caps: 50000 host events and 7200 GPU samples; no full profiler. '
                    'Per-update logging and final report serialization can perturb timing.',
    )

    def save() -> None:
        report.update(events=timeline.events, gpu_samples=timeline.samples,
                      gpu_errors=timeline.errors, dropped_events=timeline.dropped_events)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    enabled = gc.isenabled()
    gc.callbacks.append(timeline.collection)
    try:
        timeline.start()
        timeline.mark('initialization_start')
        replay(args, timeline, report, save)
    except BaseException as error:
        report.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=f'{type(error).__name__}: {error}')
        raise
    finally:
        timeline.finish()
        gc.callbacks.remove(timeline.collection)
        if enabled:
            gc.enable()
        else:
            gc.disable()
        save()
        print(f'diagnostic report: {args.output / "report.json"}', flush=True)


if __name__ == '__main__':
    main()

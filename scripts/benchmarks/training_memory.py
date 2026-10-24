"""Bounded MPS memory attribution, not a throughput benchmark.

Observe real updates, then release CPU inputs, allocator cache, model state and
Python-held kernel caches separately. vmmap summaries classify VM regions, not
individual allocation call sites. No dataset rebuild or native replay.
"""
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import gc
import hashlib
import json
import os
import random
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from training.config import parse_args, resolved_config
from training.process_memory import current_process_memory
from training.runtime import apply_mps_environment, mps_environment


def tensor_storage_inventory(value: object) -> dict[str, object]:
    """Count unique reachable Tensor storages; not arbitrary native allocations."""
    import torch

    seen: set[int] = set()
    storages: dict[tuple[str, int], int] = {}
    tensors = 0

    def walk(item: object) -> None:
        nonlocal tensors
        if id(item) in seen:
            return
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            tensors += 1
            storage = item.untyped_storage()
            storages[(str(item.device), storage.data_ptr())] = storage.nbytes()
        elif isinstance(item, Mapping):
            for key, child in item.items():
                walk(key)
                walk(child)
        elif isinstance(item, (list, tuple, set, frozenset)):
            for child in item:
                walk(child)
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            for field in dataclasses.fields(item):
                walk(getattr(item, field.name))

    walk(value)
    by_device: dict[str, int] = {}
    for (device, _), size in storages.items():
        by_device[device] = by_device.get(device, 0) + size
    return dict(tensors=tensors, unique_storages=len(storages), storage_bytes=by_device)


class Recorder:
    def __init__(self, output: Path, limit_gib: float) -> None:
        self.output = output
        self.limit = int(limit_gib * 2**30)
        self.report: dict[str, Any] = dict(
            status='running', pid=os.getpid(), records=[], updates=[],
            limitation='Diagnostic synchronization, storage traversal and vmmap overhead; '
                        'not throughput evidence. Memory counters overlap. No full epoch.')
        output.mkdir(parents=True, exist_ok=False)
        self.save()

    def save(self) -> None:
        (self.output / 'report.json').write_text(json.dumps(self.report, indent=2) + '\n')

    def record(self, label: str, *, vmmap: bool = False,
               inventory: dict[str, object] | None = None, check_limit: bool = True) -> None:
        values = current_process_memory()
        if 'torch' in sys.modules:
            import torch

            torch.mps.synchronize()
            values = current_process_memory()
            values.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                          mps_driver_bytes=torch.mps.driver_allocated_memory())
        row: dict[str, object] = dict(label=label, memory=values)
        if inventory is not None:
            row['tensor_inventory'] = inventory
        self.report['records'].append(row)
        self.save()
        print(json.dumps(row), flush=True)
        if vmmap:
            try:
                result = subprocess.run(['/usr/bin/vmmap', '-summary', str(os.getpid())],
                                        capture_output=True, text=True, timeout=30, check=False)
                path = self.output / f'{label}.vmmap.txt'
                path.write_text(result.stdout + result.stderr)
                row['vmmap'] = dict(file=path.name, returncode=result.returncode)
            except subprocess.TimeoutExpired:
                row['vmmap'] = dict(error='vmmap exceeded 30 seconds')
            self.save()
        if check_limit and values.get('physical_footprint_bytes', 0) > self.limit:
            self.report.update(status='memory_budget_exceeded', stopped_at=label)
            self.save()
            raise MemoryError(f'footprint exceeded diagnostic budget at {label}')


def clear_kernel_caches() -> dict[str, object]:
    """Clear only Python LRU factories in the three owned native-kernel modules."""
    report: dict[str, object] = {}
    for name in ('policy.gdn2_tilelang', 'policy.gdn2_norm', 'policy.gdn2_swiglu'):
        module = sys.modules.get(name)
        if module is None:
            continue
        for key, value in vars(module).items():
            info = getattr(value, 'cache_info', None)
            clear = getattr(value, 'cache_clear', None)
            if callable(info) and callable(clear):
                report[f'{name}.{key}'] = str(info())
                clear()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/train/scene-trace.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sequence', default='0,0,0,1,2')
    parser.add_argument('--max-footprint-gib', type=float, default=20)
    args = parser.parse_args()
    sequence = tuple(int(i) for i in args.sequence.split(','))
    if not sequence or len(sequence) > 5 or min(sequence) < 0:
        parser.error('use one to five nonnegative update indices')
    if not 0 < args.max_footprint_gib <= 24:
        parser.error('footprint budget must be in (0, 24] GiB on this diagnostic machine')
    config = parse_args(['--config', str(args.config)])
    if config.device != 'mps' or config.data_workers:
        parser.error('requires MPS and synchronous loading (data_workers: 0)')
    apply_mps_environment(config)
    rec = Recorder(args.output, args.max_footprint_gib)
    rec.report.update(config=resolved_config(config), environment=mps_environment(),
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      sequence=sequence)
    rec.record('python_before_torch', vmmap=True)

    import torch
    from training_performance import MemoryWindow, source_identity

    from policy.scene_trace import SceneTracePolicy
    from training.batching import plan_epoch
    from training.data.loading import load_microbatches
    from training.model_setup import configure_model_runtime, model_config
    from training.optimizers import build_optimizers, build_schedulers
    from training.preprocessing.loading import load_dataset
    from training.trainer import update

    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    rec.report.update(source_identity(), torch_version=torch.__version__)
    rec.record('imports_and_mps_init', vmmap=True)
    inputs = load_dataset(config.dataset)
    if inputs.trace_lengths is None:
        raise ValueError('existing length metadata is required; no rebuild')
    lengths = dict(enumerate(inputs.trace_lengths))
    plan = plan_epoch(inputs.train, lengths, seed=config.seed, batch_size=config.batch_size,
                      bucket_size=config.bucket_size, batch_tokens=config.batch_tokens,
                      accumulation_steps=config.accumulation_steps,
                      accumulation_tokens=config.accumulation_tokens)
    if max(sequence) >= len(plan):
        parser.error('update index exceeds available plan')
    rec.report.update(dataset_fingerprint=inputs.fingerprint,
                      selected=[plan[i] for i in sequence])
    rec.record('dataset_metadata', vmmap=True)
    model = SceneTracePolicy(model_config(config, inputs.vocabulary)).to('mps').train()
    configure_model_runtime(model, config)
    optimizers = build_optimizers(model, config)
    total_steps = sum(len(plan_epoch(
        inputs.train, lengths, seed=config.seed + epoch, batch_size=config.batch_size,
        bucket_size=config.bucket_size, batch_tokens=config.batch_tokens,
        accumulation_steps=config.accumulation_steps,
        accumulation_tokens=config.accumulation_tokens)) for epoch in range(config.epochs))
    schedulers = build_schedulers(optimizers, config, total_steps)
    rec.record('model_before_update', vmmap=True,
               inventory=tensor_storage_inventory(list(model.parameters())))
    scheduler = None
    for number, index in enumerate(sequence):
        with load_microbatches(inputs.trajectories, plan[index], workers=0,
                               prefetch_factor=config.prefetch_factor, seed=config.seed,
                               data_jit=config.data_jit) as stream:
            loaded = list(stream)
        rec.record(f'update_{number}_inputs', vmmap=number == 0,
                   inventory=tensor_storage_inventory(loaded))
        stages: dict[str, int] = {}

        def stage(label: str) -> None:
            stages[label] = stages.get(label, 0) + 1
            rec.record(f'update_{number}_{label}_{stages[label]}')

        sampler = MemoryWindow(torch.device('mps'), 100)
        sampler.thread.start()
        try:
            details = update(model, optimizers, loaded, precision=config.precision,
                             value_loss_weight=config.value_loss_weight, stage_callback=stage)
        finally:
            sampling = sampler.finish()
        for scheduler in schedulers:
            scheduler.step()
        rec.report['updates'].append(dict(index=index, details=details, sampled_memory=sampling))
        rec.record(f'update_{number}_finished', vmmap=number in (0, len(sequence) - 1),
                   inventory={
                       'parameters': tensor_storage_inventory(list(model.parameters())),
                       'gradients': tensor_storage_inventory([p.grad for p in model.parameters()]),
                       'optimizer_state': tensor_storage_inventory([list(o.state.values()) for o in optimizers]),
                   })
        del loaded
        rec.record(f'update_{number}_inputs_deleted')
    gc.collect()
    rec.record('after_cpu_gc', vmmap=True)
    torch.mps.empty_cache()
    rec.record('after_empty_cache', vmmap=True)
    del model, optimizers, schedulers, scheduler
    gc.collect()
    torch.mps.empty_cache()
    rec.record('after_model_deleted', vmmap=True)
    del inputs
    gc.collect()
    rec.record('after_dataset_deleted', vmmap=True)
    rec.report['kernel_caches_before_clear'] = clear_kernel_caches()
    gc.collect()
    torch.mps.empty_cache()
    rec.record('after_kernel_lru_clear', vmmap=True)
    library = ctypes.CDLL('/usr/lib/libSystem.B.dylib')
    relief = library.malloc_zone_pressure_relief
    relief.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    relief.restype = ctypes.c_size_t
    rec.report['malloc_pressure_relief_returned_bytes'] = relief(None, 0)
    rec.record('after_malloc_pressure_relief', vmmap=True)
    rec.report['status'] = 'complete'
    rec.save()


if __name__ == '__main__':
    main()

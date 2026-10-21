"""Reproducible GDN-2 operator, complete-update and bounded-quality comparisons.

Run from the project root with ``PYTHONPATH=src uv run --project . --extra gdn2 python
scripts/benchmarks/gdn2.py --mode operator --device mps --output /tmp/gdn2.json``.
Model/quality modes read a bounded selection of whole admitted trajectories. They
never replay games, truncate histories or materialize the complete dataset.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import resource
import statistics
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from encoding.tensors import Vocabulary
from policy.gdn2 import gdn2, gdn2_execution_path
from policy.gdn2_layout import workspace_shapes
from policy.gdn2_reference import gdn2_chunked_reference, gdn2_recurrent_reference
from policy.scene_trace import PolicyStep, SceneTraceConfig, SceneTracePolicy
from training.batching import trajectory_length
from training.data.cache import read_trajectory
from training.data.splitting import split_runs
from training.model_setup import parameter_report
from training.optimizers import build_optimizers
from training.preprocessing import store
from training.preprocessing.loading import _vocabulary, read_manifest
from training.trainer import evaluate, update

type Report = dict[str, Any]
type Operator = Callable[..., tuple[Tensor, Tensor]]
type Backend = Literal['sdpa', 'gdn2']


@dataclass(frozen=True)
class Inputs:
    vocabulary: Vocabulary
    train: tuple[tuple[PolicyStep, ...], ...]
    validation: tuple[tuple[PolicyStep, ...], ...]
    identity: Report


def synchronize(device: torch.device) -> None:
    if device.type == 'mps':
        torch.mps.synchronize()


def memory(device: torch.device) -> Report:
    # ru_maxrss is a process-lifetime high-water mark, bytes on macOS, KiB on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result: Report = {'process_lifetime_peak_rss_bytes': int(
        peak if sys.platform == 'darwin' else peak * 1024)}
    if device.type == 'mps':
        result.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_bytes=torch.mps.driver_allocated_memory())
    return result


def memory_diagnostic(operation: Callable[[], object], device: torch.device,
                      interval_ms: float) -> Report:
    """Sample one extra operation without putting a sampler in timing groups.

    Neither the sampler nor its native allocation queries synchronize MPS. Only
    the owning thread synchronizes at the diagnostic window's two boundaries.
    """
    synchronize(device)
    started = time.perf_counter()
    initial = memory(device)
    points: list[tuple[float, Report]] = [(started, initial)]
    errors: list[str] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(interval_ms / 1000):
            try:
                snapshot = memory(device)
            except RuntimeError as error:
                errors.append(f'{type(error).__name__}: {error}')
                stop.set()
                return
            points.append((time.perf_counter(), snapshot))

    sampler = threading.Thread(target=sample, name='gdn2-memory-diagnostic', daemon=True)
    sampler.start()
    try:
        operation()
        synchronize(device)
    finally:
        stop.set()
        sampler.join()
    stopped = time.perf_counter()
    final = memory(device)
    points.append((stopped, final))
    gaps_ms = [(right[0] - left[0]) * 1000 for left, right in zip(points, points[1:])]
    result: Report = dict(
        status='complete' if not errors else 'sampling_error',
        requested_interval_ms=interval_ms, sample_count=len(points),
        background_sample_count=len(points) - 2,
        observed_sample_gap_ms=summarize(gaps_ms),
        diagnostic_wall_seconds=stopped - started,
        initial=initial, final=final,
        sampled_maxima={key: max(point[key] for _, point in points) for key in initial},
        process_lifetime_peak_rss_growth_bytes=(final['process_lifetime_peak_rss_bytes'] -
                                              initial['process_lifetime_peak_rss_bytes']),
        sampling_errors=errors,
        note='Separate extra operation after timed samples; diagnostic wall time is not a '
             'throughput result. MPS sampled maxima remain peak lower bounds: short-lived '
             'allocations between samples may be missed and thread scheduling may exceed the '
             'requested interval. RSS is the process-lifetime high-water mark, not a resettable '
             'per-backend peak. Sampler queries do not synchronize devices.')
    return result


def summarize(values: Sequence[float]) -> Report:
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = fraction * (len(ordered) - 1)
        low = math.floor(index)
        high = math.ceil(index)
        return ordered[low] + (ordered[high] - ordered[low]) * (index - low)

    return dict(samples=len(values), median=statistics.median(values), p10=percentile(0.1),
                p90=percentile(0.9), minimum=min(values), maximum=max(values))


def aggregate(groups: list[Report], names: Sequence[str]) -> Report:
    result: Report = {}
    for name in names:
        selected = [group for group in groups if group['backend'] == name]
        stages = selected[0]['samples_seconds'][0].keys()
        group_medians = [statistics.median(sample['total'] for sample in
                                          group['samples_seconds']) for group in selected]
        result[name] = dict(
            seconds={stage: summarize([sample[stage] for group in selected
                                       for sample in group['samples_seconds']]) for stage in stages},
            group_total_medians_seconds=group_medians,
            relative_group_median_range=(max(group_medians) - min(group_medians)) /
            statistics.median(group_medians),
            boundary_memory_maxima={key: max(point[key] for group in selected
                                             for point in group['memory_boundaries'])
                                    for key in selected[0]['memory_boundaries'][0]},
            memory_diagnostic=next((group['memory_diagnostic'] for group in selected
                                    if group.get('memory_diagnostic') is not None), None),
        )
    return result


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == 'mps':
        synchronize(device)
        torch.mps.empty_cache()


def load_inputs(args: argparse.Namespace) -> Inputs:
    directory: Path = args.data
    manifest = read_manifest(directory)  # Public admission/version/content validation.
    rows = manifest['runs']
    held_out, _ = split_runs(rows, seed=42, validation_fraction=0.2)
    train_indices = tuple(i for i, row in enumerate(rows) if row['run_hash'] not in held_out)
    validation_indices = tuple(i for i, row in enumerate(rows) if row['run_hash'] in held_out)
    if len(train_indices) < args.train_trajectories:
        raise ValueError('not enough training trajectories for the requested bounded selection')
    if len(validation_indices) < args.validation_trajectories:
        raise ValueError('not enough independent held-out trajectories')
    rng = random.Random(args.seed)
    training_candidates = list(train_indices)
    validation_candidates = list(validation_indices)
    rng.shuffle(training_candidates)
    rng.shuffle(validation_candidates)
    with store.connect(directory) as connection:
        connection.execute('BEGIN')
        meta, records = store.metadata(connection), store.records(connection)
    if meta['identity'] != manifest['fingerprint']:
        raise ValueError('prepared dataset changed during benchmark input selection')
    # _vocabulary is the existing validated packing adapter; the public loader
    # also converts lengths for *all* legacy trajectories, so it is unsuitable
    # for this intentionally bounded standalone tool.
    vocabulary = _vocabulary(meta['vocabulary'])
    if vocabulary.fingerprint() != meta['vocabulary_fingerprint']:
        raise ValueError('prepared vocabulary fingerprint mismatch')
    successes = {item['run_hash']: item for item in records if item['state'] == 'succeeded'}
    selected: dict[int, tuple[PolicyStep, ...]] = {}
    identities: list[Report] = []
    skipped: list[Report] = []
    partitions: dict[str, list[int]] = {'train': [], 'validation': []}
    for partition, indices, required in (
            ('train', training_candidates, args.train_trajectories),
            ('validation', validation_candidates, args.validation_trajectories)):
        for index in indices[:args.max_candidates]:
            row = rows[index]
            entry = store.entry_from_item(successes[row['run_hash']])
            if entry.vocabulary_fingerprint != vocabulary.fingerprint():
                raise ValueError('selected trajectory vocabulary mismatch')
            trajectory = read_trajectory(directory, entry)
            length = trajectory_length(trajectory)
            if length < 2 or not trajectory[-1].space.terminal:
                skipped.append(dict(partition=partition, run_hash=row['run_hash'],
                                    reason='no nonempty whole trajectory with terminal evidence'))
                continue
            selected[index] = trajectory
            partitions[partition].append(index)
            identities.append(dict(partition=partition, row=row, entry=entry.to_dict(),
                                   trace_tokens=length, complete_actions=length // 2,
                                   effective_actions=sum(bool(step.demonstration and
                                       step.demonstration.branching_positions)
                                       for step in trajectory if not step.space.terminal)))
            if len(partitions[partition]) == required:
                break
        if len(partitions[partition]) < required:
            raise ValueError(f'found only {len(partitions[partition])} whole {partition} trajectories '
                             f'among at most {args.max_candidates} candidates; increase '
                             '--max-candidates explicitly to extend the bounded source scan')
    binding = dict(dataset_identity=manifest['fingerprint'],
                   vocabulary=vocabulary.fingerprint(), selected=identities)
    return Inputs(vocabulary, tuple(selected[i] for i in partitions['train']),
                  tuple(selected[i] for i in partitions['validation']),
                  dict(**binding, sha256=hashlib.sha256(store.encode(binding).encode()).hexdigest(),
                       partition='explicit benchmark holdout: fixed seed 42; shared player/seed disjoint',
                       skipped_candidates=skipped,
                       selection='seeded candidate permutation; bounded terminal-evidence filter; '
                                 'whole trajectories, no length filtering'))


def operator_inputs(args: argparse.Namespace, device: torch.device) -> tuple[Tensor, ...]:
    dtype = torch.bfloat16 if args.precision == 'bf16' else torch.float32
    shape = (args.batch_size, args.length, args.gdn2_heads, args.key_dimension)
    value_shape = (*shape[:-1], args.value_dimension)
    # Generate on CPU so both candidates get bit-identical inputs and upstream gradients.
    q, k = (F.normalize(torch.randn(shape), dim=-1).to(device=device, dtype=dtype)
            .detach().requires_grad_() for _ in range(2))
    v = torch.randn(value_shape).to(device=device, dtype=dtype).requires_grad_()
    decay = (-torch.rand(shape) * 0.1).to(device).requires_grad_()
    erase = torch.rand(shape).to(device).requires_grad_()
    write = torch.rand(value_shape).to(device).requires_grad_()
    initial = (torch.randn((shape[0], shape[2], shape[3], args.value_dimension)) * 0.1
               ).to(device).requires_grad_()
    return q, k, v, decay, erase, write, initial


def select_reference(device: torch.device, chunk_size: int) -> tuple[Operator, str]:
    if device.type != 'mps':
        return gdn2_chunked_reference, 'torch-chunked-triangular-reference'
    tiny = torch.ones((1, 2, 1, 2), device=device)
    try:
        output, state = gdn2_chunked_reference(tiny, tiny, tiny, -tiny, tiny, tiny,
                                               chunk_size=chunk_size)
        synchronize(device)
        del output, state
    except (NotImplementedError, RuntimeError) as error:
        if 'linalg_solve_triangular' not in str(error) and 'solve_triangular' not in str(error):
            raise
        return gdn2_recurrent_reference, 'torch-recurrent-reference-on-mps; triangular unavailable'
    return gdn2_chunked_reference, 'torch-chunked-triangular-reference-on-mps'


def workspace(args: argparse.Namespace) -> Report:
    b, t, h, k, v, c = (args.batch_size, args.length, args.gdn2_heads,
                        args.key_dimension, args.value_dimension, args.chunk_size)
    n = math.ceil(t / c)
    sizes = dict(zip(('prefix', 'inverse', 'scores', 'residual', 'boundaries'),
                     (math.prod(shape) * 4 for shape in workspace_shapes(b, t, h, k, v, c)),
                     strict=True))
    return dict(chunk_size=c, chunks=n, saved_workspace_bytes=sizes,
                forward_saved_workspace_bytes=sum(sizes.values()),
                matrix_state_bytes=b * h * k * v * 4,
                per_token_state_baseline_bytes=b * h * t * k * v * 4,
                note='Analytic saved FP32 TileLang WY buffers including physical tile padding; '
                     'excludes original inputs, outputs, input gradients, packing/derived '
                     'temporaries, backward temporaries, allocator overhead, and shader storage. '
                     'Reference autograd workspace differs; this is not measured peak memory.')


def operator_sample(function: Operator, tensors: tuple[Tensor, ...], device: torch.device,
                    chunk_size: int, recurrent: bool) -> Report:
    for tensor in tensors:
        tensor.grad = None
    synchronize(device)
    started = time.perf_counter()
    output, state = (function(*tensors) if recurrent else
                     function(*tensors, chunk_size=chunk_size))
    # The scalar objective is part of forward time, includes final-state adjoints.
    loss = output.float().square().mean() + state.square().mean()
    synchronize(device)
    forward_done = time.perf_counter()
    torch.autograd.backward(loss)
    synchronize(device)
    done = time.perf_counter()
    return dict(forward=forward_done - started, backward=done - forward_done, total=done - started)


def operator_benchmark(args: argparse.Namespace, device: torch.device) -> Report:
    reference, reference_path = select_reference(device, args.chunk_size)
    functions = {'gdn2': gdn2, 'reference': reference}
    groups: list[Report] = []
    input_hash: str | None = None
    for group in range(args.groups):
        order = ('gdn2', 'reference') if group % 2 == 0 else ('reference', 'gdn2')
        for backend in order:
            seed_all(args.seed)
            tensors = operator_inputs(args, device)
            digest = hashlib.sha256()
            for tensor in tensors:
                digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            if input_hash is not None and digest.hexdigest() != input_hash:
                raise RuntimeError('operator comparison inputs changed between groups')
            input_hash = digest.hexdigest()
            function = functions[backend]
            recurrent = function is gdn2_recurrent_reference
            cold = operator_sample(function, tensors, device, args.chunk_size, recurrent)
            for _ in range(args.warmup):
                operator_sample(function, tensors, device, args.chunk_size, recurrent)
            points = [memory(device)]
            samples = []
            for _ in range(args.iterations):
                samples.append(operator_sample(function, tensors, device, args.chunk_size, recurrent))
                points.append(memory(device))
            diagnostic = (memory_diagnostic(
                partial(operator_sample, function, tensors, device, args.chunk_size, recurrent),
                device, args.memory_sampling_interval_ms) if args.memory_sampling and group == 0
                else None)
            groups.append(dict(group=group, backend=backend, cold_seconds=cold,
                               samples_seconds=samples, memory_boundaries=points,
                               memory_diagnostic=diagnostic))
            print(f'group {group + 1}/{args.groups} {backend}: '
                  f'{statistics.median(sample["total"] for sample in samples):.6f}s', flush=True)
            del tensors
            cleanup(device)
    return dict(paths=dict(gdn2=gdn2_execution_path(device), reference=reference_path),
                input_sha256=input_hash,
                dimensions=dict(batch=args.batch_size, tokens=args.length, heads=args.gdn2_heads,
                                key=args.key_dimension, value=args.value_dimension),
                workspace=workspace(args), groups=groups,
                summary=aggregate(groups, ('gdn2', 'reference')),
                objective='mean(output**2) + mean(final_state**2); all seven input gradients',
                compile='cold includes first operator call/backward and lazy shader compilation')


def create_model(args: argparse.Namespace, inputs: Inputs, backend: Backend,
                 device: torch.device) -> tuple[SceneTracePolicy, list[torch.optim.Optimizer]]:
    seed_all(args.seed)
    config = SceneTraceConfig(inputs.vocabulary, trace_backend=backend,
                              gdn2_heads=args.gdn2_heads, gdn2_key_dimension=args.key_dimension,
                              gdn2_value_dimension=args.value_dimension,
                              gdn2_chunk_size=args.chunk_size)
    model = SceneTracePolicy(config).to(device)
    model.set_activation_checkpointing(args.checkpoint)
    return model, build_optimizers(model, args)


def microbatches(inputs: Inputs, batch_size: int) -> tuple[list[tuple[PolicyStep, ...]], ...]:
    return tuple(list(inputs.train[start:start + batch_size])
                 for start in range(0, len(inputs.train), batch_size))


def tensor_bytes(value: object) -> int:
    if isinstance(value, Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def capacities(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
               args: argparse.Namespace, inputs: Inputs) -> Report:
    config = model.policy_config
    d = config.trace_dimension
    t = max(trajectory_length(trajectory) for trajectory in inputs.train)
    b = min(args.batch_size, len(inputs.train))
    copies = config.trace_layers * config.trace_loops
    return dict(
        parameter_report=parameter_report(model, optimizers),
        optimizer_state_tensor_bytes=sum(tensor_bytes(optimizer.state) for optimizer in optimizers),
        online_gdn2_matrix_state_bytes=b * copies * args.gdn2_heads * args.key_dimension *
        args.value_dimension * 4 if config.trace_backend == 'gdn2' else None,
        gdn2_transaction_snapshot_capacity_bytes=b * copies * args.gdn2_heads *
        args.key_dimension * args.value_dimension * 4 if config.trace_backend == 'gdn2' else None,
        online_sdpa_kv_bytes_fp32=b * copies * t * 2 * d * 4
        if config.trace_backend == 'sdpa' else None,
        gdn2_replay_input_capacity_bytes_fp32=b * t * d * 4
        if config.trace_backend == 'gdn2' else None,
        note='Analytic online capacity at selected maximum Trace length; GDN2 keeps one '
             'raw input history shared across layers/loops. Excludes shared encoded Scene '
             'memory, condition-query cache, Python objects, temporary rollback replay and '
             'allocator overhead. FP32 formula is stated separately from model autocast dtype.')


def timed_update(model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
                 batches: tuple[list[tuple[PolicyStep, ...]], ...], args: argparse.Namespace,
                 device: torch.device) -> tuple[Report, Report]:
    model.train()
    synchronize(device)
    started = time.perf_counter()
    details = update(model, optimizers, batches, precision=args.precision)
    synchronize(device)
    elapsed = time.perf_counter() - started
    if details['updated'] != 1:
        raise RuntimeError('selected data did not produce an optimizer update')
    return dict(total=elapsed), details


def model_benchmark(args: argparse.Namespace, device: torch.device, inputs: Inputs) -> Report:
    groups: list[Report] = []
    batches = microbatches(inputs, args.batch_size)
    for group in range(args.groups):
        order: tuple[Backend, ...] = ('sdpa', 'gdn2') if group % 2 == 0 else ('gdn2', 'sdpa')
        for backend in order:
            started = time.perf_counter()
            model, optimizers = create_model(args, inputs, backend, device)
            synchronize(device)
            construction = time.perf_counter() - started
            cold, _ = timed_update(model, optimizers, batches, args, device)
            for _ in range(args.warmup):
                timed_update(model, optimizers, batches, args, device)
            points = [memory(device)]
            samples = []
            for _ in range(args.iterations):
                timing, details = timed_update(model, optimizers, batches, args, device)
                samples.append(timing)
                points.append(memory(device))
            diagnostic = (memory_diagnostic(
                partial(timed_update, model, optimizers, batches, args, device), device,
                args.memory_sampling_interval_ms) if args.memory_sampling and group == 0 else None)
            groups.append(dict(group=group, backend=backend, construction_seconds=construction,
                               cold_seconds=cold, samples_seconds=samples,
                               last_update=details, capacities=capacities(model, optimizers,
                                                                         args, inputs),
                               architecture={key: value for key, value in
                                             asdict(model.policy_config).items()
                                             if key != 'vocabulary'}, memory_boundaries=points,
                               memory_diagnostic=diagnostic))
            print(f'group {group + 1}/{args.groups} {backend}: '
                  f'{statistics.median(sample["total"] for sample in samples):.3f}s/update',
                  flush=True)
            del model, optimizers
            cleanup(device)
    summary = aggregate(groups, ('sdpa', 'gdn2'))
    tokens_per_update = sum(trajectory_length(trajectory) for trajectory in inputs.train)
    for backend in ('sdpa', 'gdn2'):
        seconds = summary[backend]['seconds']['total']['median']
        last_update = next(group['last_update'] for group in groups if group['backend'] == backend)
        summary[backend].update(trace_tokens_per_update=tokens_per_update,
                                trace_tokens_per_second=tokens_per_update / seconds,
                                effective_actions_per_update=last_update['effective_actions'],
                                effective_actions_per_second=last_update['effective_actions'] / seconds)
    baseline = summary['sdpa']['seconds']['total']['median']
    candidate = summary['gdn2']['seconds']['total']['median']
    improvement = 1 - candidate / baseline
    noise = max(summary[name]['relative_group_median_range'] for name in ('sdpa', 'gdn2'))
    return dict(data=inputs.identity, groups=groups, summary=summary,
                paths=dict(sdpa='torch-scaled-dot-product-attention',
                           gdn2=gdn2_execution_path(device)),
                median_update_reduction_fraction=improvement,
                observed_group_noise_fraction=noise,
                timing_performance_gate_passed=not args.smoke and improvement >= 0.15 and
                improvement > noise,
                default_replacement_approved=False,
                scope='default external dimensions/layers/loops; encoding + action/value loss + '
                      'backward + clipping + optimizer, including production update guards; '
                      'prepared trajectory file I/O excluded',
                optimizer_note='Existing project parameter grouping and weight decay; '
                               'not the upstream no-weight-decay A_log/dt_bias policy.')


def quality_metrics(model: SceneTracePolicy, inputs: Inputs, args: argparse.Namespace) -> Report:
    metrics = evaluate(model, inputs.validation, precision=args.precision)
    scenes = metrics['by_scene'].values()
    actions = sum(row['actions'] for row in scenes)
    correct = sum(row['correct'] for row in scenes)
    if metrics['value_count'] == 0:
        raise ValueError('held-out trajectories lack terminal labels required for value BCE')
    return dict(action_nll=metrics['action_loss'],
                complete_action_accuracy=correct / max(1, actions),
                complete_actions=actions, correct_complete_actions=correct,
                value_bce=metrics['value_loss'], value_trajectories=metrics['value_count'],
                effective_actions=metrics['effective_actions'], details=metrics)


def quality_benchmark(args: argparse.Namespace, device: torch.device, inputs: Inputs) -> Report:
    results: Report = {}
    batches = microbatches(inputs, args.batch_size)
    for backend in ('sdpa', 'gdn2'):
        model, optimizers = create_model(args, inputs, backend, device)
        before = quality_metrics(model, inputs, args)
        updates = []
        for _ in range(args.quality_steps):
            timing, details = timed_update(model, optimizers, batches, args, device)
            updates.append(dict(seconds=timing, metrics=details))
        after = quality_metrics(model, inputs, args)
        results[backend] = dict(before=before, after=after, updates=updates,
                               capacities=capacities(model, optimizers, args, inputs),
                               architecture={key: value for key, value in
                                             asdict(model.policy_config).items()
                                             if key != 'vocabulary'})
        print(f'{backend}: NLL {after["action_nll"]:.5f}, '
              f'complete-action accuracy {after["complete_action_accuracy"]:.5f}, '
              f'value BCE {after["value_bce"]:.5f}', flush=True)
        del model, optimizers
        cleanup(device)
    return dict(data=inputs.identity, results=results, optimizer_updates_per_backend=args.quality_steps,
                default_replacement_approved=False, quality_acceptance_threshold=None,
                memory_diagnostic='Disabled in quality mode to preserve the fixed update budget.',
                interpretation='Bounded feasibility comparison, not final policy quality. '
                               'No post-hoc acceptance threshold and no default-backend switch. '
                               'Complete-action accuracy greedily decodes against demonstrated '
                               'history, using the existing public evaluation boundary.')


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('operator', 'model', 'quality'), required=True)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('.local/data/replay-traces-all'))
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32')
    parser.add_argument('--checkpoint', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--memory-sampling', action=argparse.BooleanOptionalAction, default=True,
                        help='sample one separate extra operation per backend (operator/model only)')
    parser.add_argument('--memory-sampling-interval-ms', type=float, default=10.0)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--length', type=int, default=1024, help='operator sequence length only')
    parser.add_argument('--gdn2-heads', type=int, default=8)
    parser.add_argument('--key-dimension', type=int, default=32)
    parser.add_argument('--value-dimension', type=int, default=32)
    parser.add_argument('--chunk-size', type=int, default=32)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--groups', type=int, default=3)
    parser.add_argument('--train-trajectories', type=int, default=1)
    parser.add_argument('--validation-trajectories', type=int, default=2)
    parser.add_argument('--max-candidates', type=int, default=32,
                        help='maximum whole-trajectory reads per source partition')
    parser.add_argument('--quality-steps', type=int, default=3)
    parser.add_argument('--smoke', action='store_true',
                        help='allow smaller timing counts; marks report nonqualifying')
    parser.add_argument('--load-note', default='Other system load was not measured.',
                        help='record concurrent heavy load or explicitly observed idle conditions')
    parser.add_argument('--optimizer', choices=('adamw', 'muon'), default='adamw')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--muon-lr', type=float, default=0.02)
    parser.add_argument('--muon-momentum', type=float, default=0.95)
    parser.add_argument('--muon-adjust-lr-fn', choices=('original', 'match_rms_adamw'),
                        default='match_rms_adamw')
    args = parser.parse_args()
    positive = ('batch_size', 'length', 'gdn2_heads', 'key_dimension', 'value_dimension',
                'chunk_size', 'iterations', 'groups', 'train_trajectories',
                'validation_trajectories', 'quality_steps', 'max_candidates')
    if any(getattr(args, name) < 1 for name in positive) or args.warmup < 0:
        parser.error('dimensions/counts must be positive and warmup nonnegative')
    if args.mode != 'quality' and not args.smoke and (
            args.warmup < 10 or args.iterations < 10 or args.groups < 3):
        parser.error('qualifying timing requires warmup>=10, iterations>=10, groups>=3; '
                     'use --smoke for bounded plumbing checks')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable; CPU must be selected explicitly')
    if args.device == 'mps' and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        parser.error('unset PYTORCH_ENABLE_MPS_FALLBACK to forbid silent CPU reference fallback')
    if (any(not math.isfinite(rate) or rate <= 0 for rate in (args.lr, args.muon_lr)) or
            not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error('learning rates must be finite/positive and weight decay finite/nonnegative')
    if not 0 <= args.muon_momentum < 1:
        parser.error('muon momentum must be in [0,1)')
    if not math.isfinite(args.memory_sampling_interval_ms) or args.memory_sampling_interval_ms <= 0:
        parser.error('memory sampling interval must be finite and positive')
    return args


def main() -> None:
    args = arguments()
    device = torch.device(args.device)
    started = time.perf_counter()
    try:
        tilelang_version = version('tilelang')
    except PackageNotFoundError:
        tilelang_version = None
    report: Report = dict(
        schema='autospire-gdn2-comparison-v1', mode=args.mode,
        timing_qualifying=not args.smoke and args.mode != 'quality',
        config={key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()},
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         tilelang=tilelang_version,
                         platform=platform.platform(), processor=platform.processor(),
                         device=str(device), mps_available=torch.backends.mps.is_available(),
                         mps_fallback=os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK'),
                         system_load_note=args.load_note),
        measurement_notes=[
            'Timing synchronizes only at explicit benchmark boundaries. No profiler/trace capture.',
            'MPS allocation/driver memory is sampled after updates, outside timed intervals; '
            'maximum samples are peak lower bounds, not allocator peak measurements.',
            'RSS is process-lifetime high-water mark and cannot isolate a backend or group.',
            'Optional memory diagnostics run one separate extra operation per backend after '
            'the first timing group; their sampler never runs during timing samples. Sampled '
            'MPS peaks can miss allocations shorter than the actual sampling gap.',
            'Each group starts from the same seed and receives the same input/update budget. '
            'Candidate order alternates; models are deleted between runs to avoid double residency.',
        ])
    try:
        if args.mode == 'operator':
            report['comparison'] = operator_benchmark(args, device)
        else:
            inputs = load_inputs(args)
            report['comparison'] = (model_benchmark(args, device, inputs) if args.mode == 'model'
                                    else quality_benchmark(args, device, inputs))
        report['status'] = 'complete'
    except (ValueError, RuntimeError, NotImplementedError) as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['wall_seconds'] = time.perf_counter() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
        print(f'{report["mode"]}: {report.get("status", "interrupted")} -> {args.output}', flush=True)


if __name__ == '__main__':
    main()

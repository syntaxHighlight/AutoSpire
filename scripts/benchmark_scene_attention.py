"""Bounded Scene attention and six-layer/four-repeat stack comparisons.

Example, from the project root::

    PYTHONPATH=src uv run --project . --extra gdn2 python \
        scripts/benchmark_scene_attention.py --mode all --output /tmp/scene-attention.json

Each round recreates the same seeded case, reversing backend order on alternate
rounds. First-call timing includes lazy compilation/dispatch for that prepared
case, but retains process and disk compiler caches. It excludes input/model
initialization. Numerical checks follow each case's timing. This measures tensor
execution and backward, not optimizer updates or game-engine throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from encoding.scene_attention import AttentionBackend, scene_attention
from encoding.scene_encoder import SceneInputEncoder
from encoding.tensors import Vocabulary

type Backend = Literal['sdpa', 'tilelang']


@dataclass(frozen=True)
class Options:
    mode: str
    backends: tuple[Backend, ...]
    lengths: tuple[int, ...]
    batch: int
    warmup: int
    steps: int
    device: torch.device
    compile_scene: bool
    checkpoint_scene: bool
    output: Path | None
    rounds: int
    min_scene_speedup: float | None


@dataclass(frozen=True)
class Snapshot:
    output: Tensor
    gradients: dict[str, Tensor]


def _synchronize(device: torch.device) -> None:
    if device.type == 'mps':
        torch.mps.synchronize()


def _measure(operation: Callable[[], Tensor], options: Options) -> dict[str, object]:
    _synchronize(options.device)
    started = time.perf_counter()
    first = operation()
    _synchronize(options.device)
    cold_ms = (time.perf_counter() - started) * 1000
    dtype = str(first.dtype)
    del first
    for _ in range(options.warmup):
        operation()
    _synchronize(options.device)
    samples = []
    for _ in range(options.steps):
        _synchronize(options.device)
        started = time.perf_counter()
        operation()
        _synchronize(options.device)
        samples.append((time.perf_counter() - started) * 1000)
    return {'first_call_ms': cold_ms, 'warm_median_ms': statistics.median(samples),
            'warm_min_ms': min(samples), 'warm_samples_ms': samples, 'return_dtype': dtype}


def _errors(actual: Tensor, expected: Tensor) -> dict[str, object]:
    delta = actual.float() - expected.float()
    norm = expected.float().square().mean().sqrt()
    return {'max_abs': delta.abs().max().item(),
            'relative_rms': (delta.square().mean().sqrt() / norm.clamp_min(1e-12)).item(),
            'finite': bool(torch.isfinite(actual).all())}


def _comparison(actual: Snapshot, expected: Snapshot) -> dict[str, object]:
    result: dict[str, object] = {'output': _errors(actual.output, expected.output)}
    if actual.gradients:
        if actual.gradients.keys() != expected.gradients.keys():
            raise RuntimeError('backends produced different gradient sets')
        errors = {name: _errors(value, expected.gradients[name])
                  for name, value in actual.gradients.items()}
        result['gradients'] = errors
    return result


def _validity(batch: int, length: int, device: torch.device) -> Tensor:
    # Keep one full row and vary the other rows deterministically, retaining at
    # least four real tokens (the Scene summary count in stack mode).
    lengths = torch.tensor([max(4, length - (row % 4) * max(1, length // 8))
                            for row in range(batch)], device=device)
    return torch.arange(length, device=device)[None, :] < lengths[:, None]


def _snapshot(operation: Callable[[], Tensor], named: Sequence[tuple[str, Tensor]]) -> Snapshot:
    output = operation().detach().float().cpu()
    gradients = {name: value.grad.detach().float().cpu()
                 for name, value in named if value.grad is not None}
    return Snapshot(output, gradients)


def _operator_case(options: Options, length: int) -> list[dict[str, object]]:
    torch.manual_seed(20261024 + length)
    shape = (options.batch, 4, length, 32)
    inputs = tuple(torch.randn(shape, device=options.device, dtype=torch.bfloat16)
                   .requires_grad_() for _ in range(3))
    dy = torch.randn(shape, device=options.device, dtype=torch.bfloat16)
    valid = _validity(options.batch, length, options.device)
    named = tuple(zip(('q', 'k', 'v'), inputs, strict=True))
    results: list[dict[str, object]] = []
    for training in (False, True):
        def operation(backend: AttentionBackend) -> Tensor:
            for tensor in inputs:
                tensor.grad = None
            with torch.set_grad_enabled(training):
                output = scene_attention(inputs[0], inputs[1], inputs[2], valid, backend=backend)
                if training:
                    torch.autograd.backward(output, dy)
            return output

        snapshots: dict[Backend, Snapshot] = {}
        rows: list[dict[str, object]] = []
        for backend in options.backends:
            def run(selected: Backend = backend) -> Tensor:
                return operation(selected)
            row: dict[str, object] = {
                'mode': 'attention', 'backend': backend, 'shape': list(shape),
                'phase': 'forward_backward' if training else 'inference',
                'valid_lengths': valid.sum(1).cpu().tolist(),
            }
            row.update(_measure(run, options))
            snapshots[backend] = _snapshot(run, named if training else ())
            rows.append(row)
        reference = (snapshots['sdpa'] if 'sdpa' in snapshots else
                     _snapshot(lambda: operation('sdpa'), named if training else ()))
        for row, backend in zip(rows, options.backends, strict=True):
            row['difference_from_sdpa'] = _comparison(snapshots[backend], reference)
        results.extend(rows)
    return results


def _scene_case(options: Options, length: int) -> list[dict[str, object]]:
    # Every backend gets the same state and inputs; no construction/load time is
    # included. Explicitly exercise the production parameter-owning stack.
    torch.manual_seed(20271024 + length)
    reference_model = SceneInputEncoder(Vocabulary({}, ()), dimension=128, heads=4,
                                        layers=6, loops=4, summary_tokens=4)
    weights = reference_model.state_dict()
    inputs = torch.randn(options.batch, length, 128, device=options.device,
                         dtype=torch.bfloat16).requires_grad_()
    dy = torch.randn_like(inputs)
    valid = _validity(options.batch, length, options.device)
    padding = ~valid
    results: list[dict[str, object]] = []
    for training in (False, True):
        snapshots: dict[Backend, Snapshot] = {}
        rows: list[dict[str, object]] = []

        def prepare(backend: Backend, *, compile_model: bool) -> tuple[
            Callable[[], Tensor], tuple[tuple[str, Tensor], ...],
        ]:
            model = SceneInputEncoder(Vocabulary({}, ()), dimension=128, heads=4,
                                      layers=6, loops=4, summary_tokens=4)
            model.load_state_dict(weights)
            model.to(options.device).train(training)
            model.set_attention_backend(backend)
            model.set_compilation(compile_model)

            def operation() -> Tensor:
                model.zero_grad(set_to_none=True)
                inputs.grad = None
                with (torch.set_grad_enabled(training),
                      torch.autocast(options.device.type, dtype=torch.bfloat16)):
                    if training and options.checkpoint_scene:
                        output = checkpoint(model._run_interaction, inputs, padding, valid,
                                            use_reentrant=False)
                    else:
                        output = model._run_interaction(inputs, padding, valid)
                if training:
                    torch.autograd.backward(output, dy)
                return output

            named = (('inputs', inputs), *tuple(model.interaction.named_parameters()))
            return operation, named

        for backend in options.backends:
            run, named = prepare(backend, compile_model=options.compile_scene)
            row: dict[str, object] = {
                'mode': 'scene', 'backend': backend, 'shape': list(inputs.shape),
                'layers': 6, 'repeats': 4, 'heads': 4,
                'phase': 'forward_backward' if training else 'inference',
                'compile_scene': options.compile_scene,
                'checkpoint_scene': options.checkpoint_scene if training else False,
                'valid_lengths': valid.sum(1).cpu().tolist(),
            }
            row.update(_measure(run, options))
            snapshots[backend] = _snapshot(run, named if training else ())
            rows.append(row)
            del run, named
        if 'sdpa' in snapshots:
            reference = snapshots['sdpa']
        else:
            reference_run, reference_named = prepare('sdpa', compile_model=False)
            reference = _snapshot(reference_run, reference_named if training else ())
        for row, backend in zip(rows, options.backends, strict=True):
            row['difference_from_sdpa'] = _comparison(snapshots[backend], reference)
        results.extend(rows)
    return results


def _parse() -> Options:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('attention', 'scene', 'all'), default='attention')
    parser.add_argument('--backend', choices=('sdpa', 'tilelang', 'all'), default='all')
    parser.add_argument('--lengths', nargs='+', type=int, default=[32, 128, 256, 512])
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--steps', type=int, default=7)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--rounds', type=int, default=3,
                        help='repeat comparisons, reversing backend order on alternate rounds')
    parser.add_argument('--min-scene-speedup', type=float,
                        help='fail if any Scene training case has median SDPA/TileLang below this ratio')
    parser.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    parser.add_argument('--compile-scene', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--checkpoint-scene', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 1 <= args.batch <= 64 or not 1 <= args.steps <= 30 or not 1 <= args.warmup <= 10:
        parser.error('batch must be 1..64, steps 1..30 and warmup 1..10')
    if not 1 <= args.rounds <= 5:
        parser.error('rounds must be 1..5')
    if args.min_scene_speedup is not None and (
            not 0 < args.min_scene_speedup < float('inf') or args.backend != 'all'
            or args.mode == 'attention'):
        parser.error('min-scene-speedup requires a positive finite ratio, both backends and Scene mode')
    if not args.lengths or any(length < 4 or length > 4096 for length in args.lengths):
        parser.error('lengths must be in 4..4096')
    if args.device == 'cpu' and args.backend != 'sdpa':
        parser.error('CPU supports only --backend sdpa')
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('MPS is unavailable in this process')
    backends: tuple[Backend, ...] = (('sdpa', 'tilelang') if args.backend == 'all' else
                                    ('tilelang',) if args.backend == 'tilelang' else ('sdpa',))
    return Options(args.mode, backends, tuple(args.lengths), args.batch, args.warmup,
                   args.steps, torch.device(args.device), args.compile_scene,
                   args.checkpoint_scene, args.output, args.rounds, args.min_scene_speedup)


def _speedups(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    descriptors: dict[str, dict[str, object]] = {}
    for row in rows:
        descriptor = {name: row[name] for name in ('mode', 'shape', 'phase')}
        key = json.dumps(descriptor, sort_keys=True)
        backend, milliseconds = row['backend'], row['warm_median_ms']
        if not isinstance(backend, str) or not isinstance(milliseconds, (int, float)):
            raise TypeError('invalid benchmark timing row')
        grouped.setdefault(key, {}).setdefault(backend, []).append(float(milliseconds))
        descriptors[key] = descriptor
    summaries: list[dict[str, object]] = []
    for key, samples in grouped.items():
        if 'sdpa' not in samples or 'tilelang' not in samples:
            continue
        paired = [left / right for left, right in zip(
            samples['sdpa'], samples['tilelang'], strict=True)]
        summaries.append(dict(descriptors[key],
                              sdpa_median_ms=statistics.median(samples['sdpa']),
                              tilelang_median_ms=statistics.median(samples['tilelang']),
                              paired_speedups=paired, median_speedup=statistics.median(paired)))
    return summaries


def main() -> None:
    options = _parse()
    torch.set_num_threads(4)
    torch.manual_seed(20261024)
    try:
        tilelang_version: str | None = version('tilelang')
    except PackageNotFoundError:
        tilelang_version = None
    rows: list[dict[str, object]] = []
    for round_index in range(options.rounds):
        current = replace(options, backends=tuple(reversed(options.backends))
                          if round_index % 2 else options.backends)
        for length in options.lengths:
            collected: list[dict[str, object]] = []
            if options.mode in ('attention', 'all'):
                print(f'round={round_index + 1} attention length={length}', file=sys.stderr, flush=True)
                collected.extend(_operator_case(current, length))
            if options.mode in ('scene', 'all'):
                print(f'round={round_index + 1} scene length={length}', file=sys.stderr, flush=True)
                collected.extend(_scene_case(current, length))
            rows.extend(dict(row, round=round_index + 1, backend_order=list(current.backends))
                        for row in collected)
    speedups = _speedups(rows)
    report = {
        'device': str(options.device), 'machine': platform.machine(),
        'platform': platform.platform(), 'torch': torch.__version__, 'tilelang': tilelang_version,
        'mps_environment': {name: os.environ.get(name) for name in (
            'PYTORCH_MPS_PREFER_METAL', 'PYTORCH_MPS_FAST_MATH',
            'PYTORCH_ENABLE_MPS_FALLBACK')},
        'dtype': 'torch.bfloat16', 'seed': 20261024,
        'case_seed_policy': 'attention: seed + length; scene: seed + 10000 + length',
        'warmup': options.warmup,
        'steps': options.steps, 'rounds': options.rounds,
        'order_policy': 'reverse backend order on alternate rounds', 'cold_definition':
            'first call of each prepared case/round; process and disk compiler caches retained; '
            'input/model initialization and correctness checks excluded',
        'rows': rows, 'comparisons': speedups,
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if options.output is None:
        print(payload, end='')
    else:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(payload)
        print(str(options.output), file=sys.stderr)
    if options.min_scene_speedup is not None:
        for comparison in speedups:
            speedup = comparison['median_speedup']
            if (comparison['mode'] == 'scene' and comparison['phase'] == 'forward_backward'
                    and isinstance(speedup, float) and speedup < options.min_scene_speedup):
                raise SystemExit(f'Scene training speedup {speedup:.3f} '
                                 f'< required {options.min_scene_speedup:.3f}')


if __name__ == '__main__':
    main()

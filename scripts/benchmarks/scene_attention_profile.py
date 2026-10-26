"""Bounded MPS diagnosis; run each environment comparison in a fresh process.

Formal timings use batched submission and one final synchronize, without events
or profiling. Host submission wall/CPU times are not pure framework overhead:
MPS may block or encode work on another thread. Optional MPS Events measure
listener completion intervals and change coalescing; they are not hardware
kernel durations. CPU profiling and bounded Instruments capture run separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from torch import Tensor

Operation = Callable[[], 'Tensor']
Backend = Literal['sdpa', 'tilelang']


@dataclass(frozen=True)
class Workload:
    name: str
    batch: int
    length: int
    valid_lengths: tuple[int, ...]


@dataclass(frozen=True)
class Case:
    name: str
    phase: str
    operation: Operation
    detail: dict[str, object]


@dataclass(frozen=True)
class Options:
    mode: str
    prefer_metal: str
    batch: int
    lengths: tuple[int, ...]
    manifest: Path | None
    ids: tuple[str, ...]
    compiled: str
    names: tuple[str, ...]
    warmup: int
    samples: int
    burst: int
    rounds: int
    seed: int
    threads: int
    low_precision_math: bool
    output: Path
    trace_ready: Path | None
    trace_gate: Path | None


def _integer(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError('workload metadata requires integers')
    return value


def _workloads(options: Options) -> list[Workload]:
    if options.manifest is None:
        return [Workload(f'b{options.batch}-n{n}-full', options.batch, n,
                         (n,) * options.batch) for n in options.lengths]
    data: object = json.loads(options.manifest.read_text())
    if not isinstance(data, dict):
        raise ValueError('workload manifest must contain representatives')
    entries: object = data.get('representatives')
    if not isinstance(entries, list):
        raise ValueError('workload manifest must contain representatives')
    result = []
    for raw in entries:
        if not isinstance(raw, dict):
            raise ValueError('invalid representative')
        name: object = raw.get('id')
        if not isinstance(name, str):
            raise ValueError('representative requires an id')
        if options.ids and name not in options.ids:
            continue
        batch, length = _integer(raw.get('batch')), _integer(raw.get('tokens'))
        values: object = raw.get('valid_lengths')
        if not isinstance(values, list):
            raise ValueError('representative requires valid_lengths')
        lengths = tuple(_integer(value) for value in values)
        if len(lengths) != batch or any(not 0 <= n <= length for n in lengths):
            raise ValueError('invalid representative lengths')
        result.append(Workload(name, batch, length, lengths))
    if not result or options.ids and {r.name for r in result} != set(options.ids):
        raise ValueError('requested representatives are absent')
    return result


def _metadata(options: Options) -> dict[str, object]:
    import torch

    paths = ('src/encoding/scene_attention.py', 'src/encoding/scene_attention_tilelang.py',
             'src/encoding/scene_encoder.py', 'src/encoding/compilation.py',
             'scripts/benchmarks/scene_attention_profile.py')
    reduction_allowed: Callable[[], bool] = (
        torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed)
    chip = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True,
                          text=True, check=False).stdout.strip()
    return {
        'chip': chip or 'unavailable', 'machine': platform.machine(), 'pid': os.getpid(),
        'platform': platform.platform(), 'torch': torch.__version__,
        'tilelang': version('tilelang'), 'seed': options.seed, 'cpu_threads': options.threads,
        'environment': {key: os.environ.get(key) for key in (
            'PYTORCH_MPS_PREFER_METAL', 'PYTORCH_MPS_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK',
            'PYTORCH_MPS_LOG_PROFILE_INFO', 'PYTORCH_MPS_TRACE_SIGNPOSTS')},
        'fp16_bf16_reduction_math_sdp_allowed': reduction_allowed(),
        'source_sha256': {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                          for name in paths},
        'invocation': list(sys.argv),
        'timing': 'formal modes: uninstrumented batched wall; submitting-thread CPU and wall recorded; '
                  'not additive stage proportions and not pure GPU durations',
        'mps_event_limitation': 'optional completion intervals use host listener timestamps '
                                'and record() ends kernel coalescing; not GPU hardware duration',
    }


def _measure(operation: Operation, options: Options, *, events: bool = False) -> dict[str, object]:
    import torch

    for _ in range(options.warmup):
        operation()
    torch.mps.synchronize()
    wall, submit, cpu, completion = [], [], [], []
    for _ in range(options.samples):
        start = torch.mps.Event(enable_timing=True) if events else None
        end = torch.mps.Event(enable_timing=True) if events else None
        if start is not None:
            start.record()
        began = time.perf_counter()
        cpu_began = time.thread_time()
        for _ in range(options.burst):
            output = operation()
        cpu.append((time.thread_time() - cpu_began) * 1000 / options.burst)
        submit.append((time.perf_counter() - began) * 1000 / options.burst)
        if end is not None:
            end.record()
            end.synchronize()
        else:
            torch.mps.synchronize()
        wall.append((time.perf_counter() - began) * 1000 / options.burst)
        if start is not None and end is not None:
            completion.append(start.elapsed_time(end) / options.burst)
        del output
    result: dict[str, object] = {
        'wall_median_ms': statistics.median(wall), 'wall_samples_ms': wall,
        'submission_wall_median_ms': statistics.median(submit),
        'submitting_thread_cpu_median_ms': statistics.median(cpu),
        'burst': options.burst, 'samples': options.samples,
    }
    if completion:
        result['listener_completion_interval_median_ms'] = statistics.median(completion)
    return result


def _validity(workload: Workload) -> Tensor:
    import torch

    return (torch.arange(workload.length, device='mps')[None, :]
            < torch.tensor(workload.valid_lengths, device='mps')[:, None])


def _micro(workload: Workload, options: Options) -> list[Case]:
    import torch
    from torch.nn import functional as F

    result = []
    b, n = workload.batch, workload.length
    for dtype in (torch.float32, torch.bfloat16):
        q = torch.randn(b * 4, n, 32, device='mps', dtype=dtype)
        k = torch.randn(b * 4, 32, n, device='mps', dtype=dtype)
        p = torch.randn(b * 4, n, n, device='mps', dtype=dtype)
        v = torch.randn(b * 4, n, 32, device='mps', dtype=dtype)
        for label, left, right in (('qk_bmm', q, k), ('pv_bmm', p, v)):
            def mm(a: Tensor = left, c: Tensor = right) -> Tensor:
                return torch.bmm(a, c)
            result.append(Case(label, 'forward', mm, {'dtype': str(dtype),
                                                     'operands': [list(left.shape), list(right.shape)]}))
        for label, dim_in, dim_out in (('qkv_linear', 128, 384), ('ffn_up', 128, 344),
                                       ('ffn_down', 344, 128)):
            x = torch.randn(b, n, dim_in, device='mps', dtype=dtype)
            w = torch.randn(dim_out, dim_in, device='mps', dtype=dtype)
            def linear(a: Tensor = x, weight: Tensor = w) -> Tensor:
                return F.linear(a, weight)
            result.append(Case(label, 'forward', linear, {'dtype': str(dtype),
                                                         'operands': [list(x.shape), list(w.shape)]}))
        x2 = torch.randn(b * n, 128, device='mps', dtype=dtype)
        weight = torch.randn(384, 128, device='mps', dtype=dtype)
        for label, rhs in (('qkv_mm_nt', weight.t()), ('qkv_mm_nn', weight.t().contiguous())):
            def matrix(a: Tensor = x2, right: Tensor = rhs) -> Tensor:
                return torch.mm(a, right)
            result.append(Case(label, 'forward', matrix,
                               {'dtype': str(dtype), 'strides': [list(x2.stride()), list(rhs.stride())],
                                'operands': [list(x2.shape), list(rhs.shape)]}))
        left = torch.randn(b * n, 384, device='mps', dtype=dtype).t()
        def weight_gradient(a: Tensor = left, right: Tensor = x2) -> Tensor:
            return torch.mm(a, right)
        result.append(Case('qkv_weight_gradient_mm', 'forward', weight_gradient,
                           {'dtype': str(dtype), 'strides': [list(left.stride()), list(x2.stride())],
                            'operands': [list(left.shape), list(x2.shape)]}))
    for label, dim_in, dim_out in (('qkv_master_autocast', 128, 384),
                                   ('ffn_up_master_autocast', 128, 344),
                                   ('ffn_down_master_autocast', 344, 128)):
        inputs = torch.randn(b, n, dim_in, device='mps', dtype=torch.bfloat16, requires_grad=True)
        master = torch.randn(dim_out, dim_in, device='mps', dtype=torch.float32, requires_grad=True)
        def master_linear(a: Tensor = inputs, weight: Tensor = master) -> Tensor:
            with torch.autocast('mps', dtype=torch.bfloat16):
                return F.linear(a, weight)
        result.append(Case(label, 'training_forward', master_linear,
                           {'dtype': 'torch.bfloat16', 'master_dtype': 'torch.float32',
                            'operands': [list(inputs.shape), list(master.shape)]}))
    selected = []
    for case in result:
        if options.compiled in ('eager', 'all'):
            selected.append(Case(case.name, case.phase, case.operation,
                                 {**case.detail, 'compiled': False}))
        if options.compiled in ('compiled', 'all'):
            compiled_operation: Operation = torch.compile(
                case.operation, fullgraph=True, dynamic=True,
                options={'comprehensive_padding': False})
            selected.append(Case(case.name, case.phase, compiled_operation,
                                 {**case.detail, 'compiled': True}))
    return selected


def _attention(workload: Workload, backend: Backend, compiled: bool, training: bool,
               seed: int) -> Case:
    import torch

    from encoding.compilation import compile_training_function
    from encoding.scene_attention import scene_attention

    torch.manual_seed(seed)
    b, n, h, d = workload.batch, workload.length, 4, 32
    packed = torch.randn(b, n, 3 * h * d, device='mps', dtype=torch.bfloat16)
    views = [p.reshape(b, n, h, d).transpose(1, 2).requires_grad_() for p in packed.chunk(3, -1)]
    q, k, v = views
    # Architecture dimensions are fixed in the production Scene too; allowing
    # D to become symbolic hits Metal's unsupported symbolic FloatPow scale.
    for tensor in (q, k, v):
        torch._dynamo.mark_static(tensor, [1, 3])
    valid = _validity(workload)
    dy = torch.randn_like(q)
    def function(a: Tensor, c: Tensor, e: Tensor) -> Tensor:
        return scene_attention(a, c, e, valid, backend=backend)
    run = (compile_training_function(function, device=q.device) if training else
           torch.compile(function, fullgraph=True, dynamic=True,
                         options={'comprehensive_padding': False})) if compiled else function
    def operation() -> Tensor:
        with torch.set_grad_enabled(training):
            output = run(q, k, v)
            if training:
                torch.autograd.grad(output, (q, k, v), dy)
            return output
    return Case(f'attention_{backend}', 'forward_backward' if training else 'inference', operation,
                {'compiled': compiled, 'dtype': 'torch.bfloat16', 'qkv_layout': 'packed strided'})


def _stack(workload: Workload, backend: Backend, compiled: bool, training: bool, seed: int) -> Case:
    import torch
    from torch.utils.checkpoint import checkpoint

    from encoding.scene_encoder import SceneInputEncoder
    from encoding.tensors import Vocabulary

    torch.manual_seed(seed)
    model = SceneInputEncoder(Vocabulary({}, ()), dimension=128, heads=4,
                              layers=6, loops=4, summary_tokens=4).to('mps').train(training)
    model.set_attention_backend(backend)
    model.set_compilation(compiled)
    x = torch.randn(workload.batch, workload.length, 128, device='mps',
                    dtype=torch.bfloat16, requires_grad=True)
    dy, valid = torch.randn_like(x), _validity(workload)
    padding = ~valid
    def operation() -> Tensor:
        model.zero_grad(set_to_none=True)
        x.grad = None
        with torch.set_grad_enabled(training), torch.autocast('mps', dtype=torch.bfloat16):
            output = (checkpoint(model._run_interaction, x, padding, valid, use_reentrant=False)
                      if training else model._run_interaction(x, padding, valid))
        if training:
            torch.autograd.backward(output, dy)
        return output
    return Case(f'stack_{backend}', 'forward_backward' if training else 'inference', operation,
                {'compiled': compiled, 'layers': 6, 'repeats': 4, 'checkpoint': training,
                 'dtype': 'torch.bfloat16'})


def _stages(workload: Workload, seed: int) -> list[Case]:
    import torch

    from encoding.scene_attention import _metal_backward, _metal_forward
    from encoding.scene_attention_tilelang import _backward, _forward, backward, forward

    torch.manual_seed(seed)
    b, n, h, d = workload.batch, workload.length, 4, 32
    shape = (b * h, n, d)
    q, k, v = (torch.randn(shape, device='mps', dtype=torch.bfloat16) for _ in range(3))
    valid = _validity(workload)[:, None, :].expand(b, h, n).reshape(b * h, n).contiguous()
    out, stats = forward(q, k, v, valid)
    dy = torch.randn_like(out)
    dq, dk, dv = (torch.empty_like(q) for _ in range(3))
    fwd_kernel, bwd_kernel = _forward(d, 'bfloat16'), _backward(d, 'bfloat16')
    def shader_forward() -> Tensor:
        fwd_kernel(q, k, v, valid, out, stats)
        return out
    def shader_backward() -> Tensor:
        bwd_kernel(q, k, v, valid, out, stats, dy, dq, dk, dv)
        return dq
    def native_forward() -> Tensor:
        return forward(q, k, v, valid)[0]
    def native_backward() -> Tensor:
        return backward(q, k, v, valid, out, stats, dy)[0]
    def custom_forward() -> Tensor:
        result: tuple[Tensor, Tensor] = _metal_forward(q, k, v, valid)
        return result[0]
    def custom_backward() -> Tensor:
        result: tuple[Tensor, Tensor, Tensor] = _metal_backward(q, k, v, valid, out, stats, dy)
        return result[0]
    tracked = (q.detach().requires_grad_(), k.detach().requires_grad_(), v.detach().requires_grad_())
    def custom_training_forward() -> Tensor:
        result: tuple[Tensor, Tensor] = _metal_forward(*tracked, valid)
        return result[0]
    return [Case(name, phase, fn, {'prepacked': True, 'dtype': 'torch.bfloat16'})
            for name, phase, fn in (
                ('preallocated_shader', 'forward', shader_forward),
                ('allocating_native_wrapper', 'forward', native_forward),
                ('torch_custom_op', 'forward', custom_forward),
                ('torch_custom_op_training', 'forward', custom_training_forward),
                ('preallocated_shader', 'backward', shader_backward),
                ('allocating_native_wrapper', 'backward', native_backward),
                ('torch_custom_op', 'backward', custom_backward))]


def _cases(workload: Workload, options: Options) -> list[Case]:
    import torch

    torch.manual_seed(options.seed + workload.length)
    if options.mode in ('micro', 'native-stats'):
        return _micro(workload, options)
    if options.mode in ('stages', 'events', 'cpu-profile', 'trace'):
        return _stages(workload, options.seed + workload.length)
    constructor = _stack if options.mode == 'stack' else _attention
    compiled_modes = (False, True) if options.compiled == 'all' else (options.compiled == 'compiled',)
    return [constructor(workload, backend, compiled, training, options.seed + workload.length)
            for training in (False, True) for compiled in compiled_modes
            for backend in ('sdpa', 'tilelang')]


def _profile_cpu(case: Case) -> dict[str, object]:
    import torch

    for _ in range(3):
        case.operation()
    torch.mps.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=False, with_stack=False) as profiler:
        for _ in range(3):
            case.operation()
        torch.mps.synchronize()
    return {'name': case.name, 'phase': case.phase,
            'cpu_events': [{'name': event.key, 'count': event.count,
                            'self_cpu_total_us': event.self_cpu_time_total,
                            'inclusive_cpu_total_us': event.cpu_time_total}
                           for event in sorted(profiler.key_averages(),
                                               key=lambda e: e.self_cpu_time_total,
                                               reverse=True)[:25]],
            'limitation': 'instrumented CPU operator timings, not GPU durations'}


def _trace(case: Case, options: Options) -> dict[str, object]:
    import torch

    if options.trace_ready is None or options.trace_gate is None:
        raise ValueError('trace requires --trace-ready and --trace-gate')
    for _ in range(3):
        case.operation()
    torch.mps.synchronize()
    options.trace_ready.write_text(str(os.getpid()))
    deadline = time.monotonic() + 15
    while not options.trace_gate.exists():
        if time.monotonic() > deadline:
            raise TimeoutError('trace gate was not opened within 15 seconds')
        time.sleep(0.05)
    started = time.monotonic()
    iterations = 0
    with torch.mps.profiler.profile(mode='interval,event', wait_until_completed=False):
        while time.monotonic() - started < 1.5 and iterations < 256:
            case.operation()
            iterations += 1
        torch.mps.synchronize()
    return {'name': case.name, 'iterations': iterations, 'maximum_window_seconds': 1.5,
            'actual_window_seconds': time.monotonic() - started,
            'limitation': 'separate instrumented capture, excluded from formal timings'}


def _parse() -> Options:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('micro', 'native-stats', 'attention', 'stack', 'stages', 'events',
                                           'cpu-profile', 'trace'), default='micro')
    parser.add_argument('--prefer-metal', choices=('unset', '1'), default='unset')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--lengths', nargs='+', type=int, default=[64, 96])
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--ids', nargs='*', default=[])
    parser.add_argument('--compiled', choices=('eager', 'compiled', 'all'), default='all')
    parser.add_argument('--names', nargs='*', default=[])
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--samples', type=int, default=5)
    parser.add_argument('--burst', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261024)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--low-precision-math', action='store_true')
    parser.add_argument('--trace-ready', type=Path)
    parser.add_argument('--trace-gate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.batch <= 32 and all(4 <= n <= 512 for n in args.lengths)
            and 1 <= args.samples <= 10 and 1 <= args.burst <= 30 and 1 <= args.rounds <= 3
            and 1 <= args.warmup <= 5 and 1 <= args.threads <= 8):
        parser.error('bounded batch/length/sample/burst/round/thread limits exceeded')
    return Options(args.mode, args.prefer_metal, args.batch, tuple(args.lengths), args.manifest,
                   tuple(args.ids), args.compiled, tuple(args.names), args.warmup, args.samples, args.burst,
                   args.rounds, args.seed, args.threads, args.low_precision_math, args.output,
                   args.trace_ready, args.trace_gate)


def main() -> None:
    options = _parse()
    for key in ('PYTORCH_MPS_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK'):
        os.environ.pop(key, None)
    if options.prefer_metal == 'unset':
        os.environ.pop('PYTORCH_MPS_PREFER_METAL', None)
    else:
        os.environ['PYTORCH_MPS_PREFER_METAL'] = '1'
    import torch
    torch.set_num_threads(options.threads)
    if not torch.backends.mps.is_available():
        raise RuntimeError('native MPS is unavailable')
    if options.low_precision_math:
        torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
    metadata = _metadata(options)
    rows: list[dict[str, object]] = []
    for workload in _workloads(options):
        cases = _cases(workload, options)
        if options.names:
            cases = [case for case in cases if case.name in options.names]
            if not cases:
                raise ValueError('requested case names are absent')
        if options.mode == 'native-stats':
            for case in cases:
                for _ in range(3):
                    case.operation()
                torch.mps.synchronize()
                rows.append({'workload': workload.name, 'name': case.name,
                             'phase': case.phase, **case.detail, 'iterations': 3,
                             'instrumented': True, 'no_formal_timing': True})
            continue
        if options.mode == 'trace':
            rows.append(_trace(cases[0], options))
            break
        if options.mode == 'cpu-profile':
            rows.extend(_profile_cpu(case) for case in cases)
            continue
        for round_index in range(options.rounds):
            for case in cases if round_index % 2 == 0 else list(reversed(cases)):
                row: dict[str, object] = {
                    'workload': workload.name, 'batch': workload.batch, 'length': workload.length,
                    'valid_lengths': list(workload.valid_lengths), 'round': round_index,
                    'name': case.name, 'phase': case.phase, **case.detail,
                }
                row.update(_measure(case.operation, options, events=options.mode == 'events'))
                rows.append(row)
                print(workload.name, case.name, case.phase, case.detail,
                      row['wall_median_ms'], flush=True)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps({'metadata': metadata, 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()

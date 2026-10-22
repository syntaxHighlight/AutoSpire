"""Compare bounded hot GDN-2 layout/operator execution with a saved source baseline.

Run from the project root with ``uv run --project . python
scripts/benchmarks/gdn2_layout.py --baseline-ref <commit> --output /tmp/gdn2-layout.json``.
This measures complete operator forward/backward, not a complete model update.
The baseline imports the current layout module, whose workspace ABI must match.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Protocol, cast

import torch
from torch import Tensor

from policy import gdn2_tilelang
from policy.gdn2 import ForwardResult, Gradients


class _Baseline(Protocol):
    def forward(self, q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                write: Tensor, initial: Tensor, padding: Tensor, scale: float,
                chunk: int) -> ForwardResult: ...

    def backward(self, q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
                 write: Tensor, padding: Tensor, g: Tensor, a: Tensor, m: Tensor,
                 r: Tensor, s: Tensor, dy: Tensor, dfinal: Tensor, scale: float,
                 chunk: int) -> Gradients: ...


    def _pack(self, x: Tensor, chunk: int, dimension: int, padding: Tensor) -> Tensor: ...

    def _unpack(self, x: Tensor, shape: torch.Size, chunk: int) -> Tensor: ...


def _load_baseline(path: Path) -> _Baseline:
    spec = importlib.util.spec_from_file_location('autospire_gdn2_layout_baseline', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'cannot load baseline source: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Only the existing forward/backward and layout interface is used below.
    return cast(_Baseline, module)


def _measure(operation: Callable[[], object], repeats: int, loops: int) -> dict[str, object]:
    for _ in range(2):
        operation()
    torch.mps.synchronize()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        for _ in range(loops):
            operation()
        torch.mps.synchronize()
        samples.append((time.perf_counter() - started) * 1000 / loops)
    return {'median_ms': statistics.median(samples), 'min_ms': min(samples),
            'max_ms': max(samples), 'samples_ms': samples}


def _case(before: _Baseline, time_length: int, heads: int,
          repeats: int, loops: int, layout_loops: int) -> dict[str, object]:
    torch.manual_seed(1234 + time_length)
    q = torch.nn.functional.normalize(torch.randn(1, time_length, heads, 32), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(1, time_length, heads, 32), dim=-1)
    q, k = q.bfloat16().to('mps'), k.bfloat16().to('mps')
    v = torch.randn_like(q)
    decay = -torch.rand_like(q, dtype=torch.float32) * 0.2
    erase, write = torch.rand_like(decay), torch.rand_like(decay)
    initial = torch.randn(1, heads, 32, 32, device='mps') * 0.2
    padding = torch.zeros((1, time_length), device='mps', dtype=torch.bool)
    padding[:, 2::7] = True
    scale = 32**-0.5
    args = (q, k, v, decay, erase, write, initial, padding)
    expected = before.forward(*args, scale, 32)
    actual = gdn2_tilelang.forward(*args, scale, 32)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    dy, dfinal = torch.randn_like(actual[0]), torch.randn_like(initial)

    def run_before() -> Gradients:
        output = before.forward(*args, scale, 32)
        return before.backward(q, k, v, decay, erase, write, padding,
                               *output[2:], dy, dfinal, scale, 32)

    def run_after() -> Gradients:
        output = gdn2_tilelang.forward(*args, scale, 32)
        return gdn2_tilelang.backward(q, k, v, erase, write, padding,
                                      *output[2:], dy, dfinal, scale, 32)

    expected_gradients = run_before()
    actual_gradients = run_after()
    for got, want in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    native = {
        'before': _measure(run_before, repeats, loops),
        'after': _measure(run_after, repeats, loops),
    }
    expected_pack = before._pack(q, 32, 32, padding)
    actual_pack = gdn2_tilelang._pack(q, 32, 32, padding)
    torch.testing.assert_close(actual_pack, expected_pack, rtol=0, atol=0)
    layout = {
        'pack_before': _measure(lambda: before._pack(q, 32, 32, padding),
                                repeats, layout_loops),
        'pack_after': _measure(lambda: gdn2_tilelang._pack(q, 32, 32, padding),
                               repeats, layout_loops),
        'unpack_before': _measure(
            lambda: before._unpack(expected_pack, q.shape, 32).masked_fill(
                padding[:, :, None, None], 0), repeats, layout_loops),
        'unpack_after': _measure(
            lambda: gdn2_tilelang._unpack(actual_pack, q.shape, 32, padding, mask=True),
            repeats, layout_loops),
    }
    return {'time': time_length, 'heads': heads, 'dtype': 'BF16 projection / FP32 gates',
            'bitwise_equal': True, 'native': native, 'layout': layout}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument('--baseline-ref', help='git revision containing the original wrapper')
    baseline.add_argument('--baseline-source', type=Path, help='saved original gdn2_tilelang.py')
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--loops', type=int, default=5)
    parser.add_argument('--layout-loops', type=int, default=50)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.repeats, args.loops, args.layout_loops) < 1:
        parser.error('repeat and loop counts must be positive')
    if not torch.backends.mps.is_available():
        parser.error('MPS is required; run outside a sandbox that disables Metal')
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='autospire-gdn2-layout-') as directory:
        source: Path
        if args.baseline_source is not None:
            source = args.baseline_source
        else:
            source = Path(directory) / 'gdn2_tilelang_baseline.py'
            result = subprocess.run(
                ['git', 'show', f'{args.baseline_ref}:src/policy/gdn2_tilelang.py'],
                check=True, capture_output=True, text=True)
            source.write_text(result.stdout)
        original = _load_baseline(source)
        cases = [_case(original, length, heads, args.repeats, args.loops, args.layout_loops)
                 for length, heads in ((128, 4), (129, 4), (513, 8), (768, 8), (1025, 8))]
    report = {
        'platform': platform.platform(), 'machine': platform.machine(),
        'python': platform.python_version(), 'torch': torch.__version__,
        'tilelang': version('tilelang'), 'baseline_ref': args.baseline_ref,
        'baseline_source': str(args.baseline_source) if args.baseline_source else None,
        'torch_threads': 1, 'warmup_calls': 2, 'repeats': args.repeats,
        'operator_loops': args.loops, 'layout_loops': args.layout_loops,
        'order': 'before then after, each timed group ends with MPS synchronization',
        'scope': 'hot layout and complete operator forward/backward; no model or optimizer',
        'cases': cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

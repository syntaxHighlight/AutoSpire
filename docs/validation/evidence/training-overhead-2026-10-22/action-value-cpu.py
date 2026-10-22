"""Bounded isolated ValueHead comparison, separate from full-update timing.

Run from the repository root with the project's Python environment. This compares
the former per-trajectory head calls with one concatenated head call followed by
the same per-trajectory BCE means. It does not measure a full training update.
"""

import copy
import json
import statistics
import time
from collections.abc import Callable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from policy.value import ValueHead

LENGTHS = (64, 96, 128, 192, 256, 384, 512, 32)


def scalar(head: ValueHead, rows: Sequence[Tensor]) -> Tensor:
    logits = [head(row).float() for row in rows]
    return torch.stack([
        F.binary_cross_entropy_with_logits(value, torch.full_like(value, float(i % 2)))
        for i, value in enumerate(logits)
    ]).sum()


def batched(head: ValueHead, rows: Sequence[Tensor]) -> Tensor:
    logits = head(torch.cat(tuple(rows))).float().split(LENGTHS)
    return torch.stack([
        F.binary_cross_entropy_with_logits(value, torch.full_like(value, float(i % 2)))
        for i, value in enumerate(logits)
    ]).sum()


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(43)
    head = ValueHead(256)
    reference = copy.deepcopy(head)
    inputs = [torch.randn(length, 256, requires_grad=True) for length in LENGTHS]
    originals = [row.detach().clone().requires_grad_() for row in inputs]
    actual, expected = batched(head, inputs), scalar(reference, originals)
    gradients = torch.autograd.grad(actual, (*head.parameters(), *inputs))
    original_gradients = torch.autograd.grad(expected, (*reference.parameters(), *originals))
    loss_error = abs((actual - expected).item())
    gradient_error = max((left - right).abs().max().item() for left, right in zip(
        gradients, original_gradients, strict=True))
    torch.testing.assert_close(actual, expected)
    for left, right in zip(gradients, original_gradients, strict=True):
        torch.testing.assert_close(left, right, atol=3e-7, rtol=3e-5)
    elapsed: dict[str, list[float]] = {'scalar': [], 'batched': []}
    functions: tuple[Callable[[ValueHead, Sequence[Tensor]], Tensor], ...] = (scalar, batched)
    for repetition in range(24):
        for function in functions if repetition % 2 == 0 else functions[::-1]:
            started = time.perf_counter()
            torch.autograd.grad(function(head, inputs), (*head.parameters(), *inputs))
            duration = (time.perf_counter() - started) * 1000
            if repetition >= 4:
                elapsed[function.__name__].append(duration)
    print(json.dumps({
        'device': 'cpu', 'dtype': 'float32', 'threads': 2, 'dimension': 256,
        'trajectory_lengths': LENGTHS, 'warmup': 4, 'repetitions': 20,
        'timing': 'forward plus backward, interleaved path order',
        'loss_abs_error': loss_error, 'max_gradient_abs_error': gradient_error,
        'milliseconds': {
            name: {'median': statistics.median(values), 'min': min(values), 'max': max(values)}
            for name, values in elapsed.items()
        },
        'scope': 'isolated ValueHead only; combined input copy is included',
    }, indent=2))


if __name__ == '__main__':
    main()

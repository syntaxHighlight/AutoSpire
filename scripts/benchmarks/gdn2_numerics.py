"""Summarize GDN-2 Metal errors against independent FP32 and FP64 recursion.

Run the complete MPS report with ``PYTHONPATH=src uv run --project . python
scripts/benchmarks/gdn2_numerics.py --output /tmp/gdn2-numerics.json``. Use
``--device cpu --quick`` only to check report generation; it does not validate
Metal numerics.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from policy.gdn2 import gdn2
from policy.gdn2_reference import gdn2_recurrent_reference

type Report = dict[str, object]
type DTypeName = Literal["fp32", "bf16"]
type InputTensors = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    time: int
    key_dimension: int
    value_dimension: int
    dtype: DTypeName
    normalize_qk: bool
    decay_mode: Literal["random", "strong", "near_zero"]
    gate_mode: Literal["random", "boundary"]


def case_set(seed: int, quick: bool) -> tuple[Case, ...]:
    if quick:
        return (
            Case("quick_fp32_non_aligned", seed, 5, 7, 11, "fp32", True, "random", "random"),
            Case("quick_bf16_non_aligned", seed + 1, 5, 7, 11, "bf16", True, "random", "random"),
            Case(
                "quick_decay_and_gate_boundaries",
                seed + 2,
                5,
                7,
                11,
                "fp32",
                True,
                "strong",
                "boundary",
            ),
        )

    cases: list[Case] = []
    dimensions = ((32, 64), (64, 32), (96, 96), (128, 96), (7, 11))
    dtypes: tuple[DTypeName, ...] = ("fp32", "bf16")
    for dtype_index, dtype in enumerate(dtypes):
        for shape_index, (key_dimension, value_dimension) in enumerate(dimensions):
            case_seed = seed + dtype_index * len(dimensions) + shape_index
            cases.append(
                Case(
                    f"normalized_{dtype}_dk{key_dimension}_dv{value_dimension}",
                    case_seed,
                    33,
                    key_dimension,
                    value_dimension,
                    dtype,
                    True,
                    "random",
                    "random",
                )
            )
    cases.extend(
        (
            Case("normalized_fp32_t1024", seed + 20, 1024, 7, 11, "fp32", True, "random", "random"),
            Case("normalized_fp32_t4096", seed + 21, 4096, 3, 5, "fp32", True, "random", "random"),
            Case("strong_decay_gate_0_1", seed + 22, 33, 7, 11, "fp32", True, "strong", "boundary"),
            Case(
                "near_zero_decay_gate_0_1",
                seed + 23,
                33,
                7,
                11,
                "fp32",
                True,
                "near_zero",
                "boundary",
            ),
            # Seed 2261 reproduces the fixed unnormalized T=1024 pressure sample
            # from test_gdn2_metal.py (seed base 1234 + T 1024 + Dk 3).
            Case(
                "unnormalized_fp32_t1024_pressure",
                2261,
                1024,
                3,
                5,
                "fp32",
                False,
                "random",
                "random",
            ),
        )
    )
    return tuple(cases)


def make_inputs(case: Case, device: torch.device) -> InputTensors:
    generator = torch.Generator(device="cpu").manual_seed(case.seed)
    shape = (1, case.time, 1, case.key_dimension)
    value_shape = (1, case.time, 1, case.value_dimension)
    state_shape = (1, 1, case.key_dimension, case.value_dimension)
    dtype = torch.float32 if case.dtype == "fp32" else torch.bfloat16
    q = torch.randn(shape, generator=generator, dtype=torch.float32)
    k = torch.randn(shape, generator=generator, dtype=torch.float32)
    v = torch.randn(value_shape, generator=generator, dtype=torch.float32)
    if case.normalize_qk:
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
    decay = -torch.rand(shape, generator=generator, dtype=torch.float32) * 0.2
    if case.decay_mode == "strong":
        decay.fill_(-80.0)
    elif case.decay_mode == "near_zero":
        decay.fill_(-1e-8)

    erase = torch.rand(shape, generator=generator, dtype=torch.float32)
    write = torch.rand(value_shape, generator=generator, dtype=torch.float32)
    if case.gate_mode == "boundary":
        erase.copy_(torch.arange(case.key_dimension).remainder(2).float().view(1, 1, 1, -1))
        write.copy_(torch.arange(case.value_dimension).remainder(2).float().view(1, 1, 1, -1))
    initial = torch.randn(state_shape, generator=generator, dtype=torch.float32) * 0.2
    inputs = [
        tensor.to(device=device, dtype=dtype if index < 3 else torch.float32).requires_grad_()
        for index, tensor in enumerate((q, k, v, decay, erase, write, initial))
    ]
    return inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6]


def loss_for(
    output: Tensor,
    final: Tensor,
    output_weight: Tensor,
    final_weight: Tensor,
    *,
    precision: torch.dtype,
) -> Tensor:
    return (output.to(precision) * output_weight.to(precision)).sum() + (
        final.to(precision) * final_weight.to(precision)
    ).sum()


def error_summary(actual: Tensor, reference: Tensor, *, rtol: float, atol: float) -> Report:
    actual64 = actual.detach().cpu().to(torch.float64).flatten()
    reference64 = reference.detach().cpu().to(torch.float64).flatten()
    finite = torch.isfinite(actual64) & torch.isfinite(reference64)
    actual_finite = actual64[finite]
    reference_finite = reference64[finite]
    absolute_error = (actual_finite - reference_finite).abs()
    near_zero = reference_finite.abs() < 1e-3
    threshold = atol + rtol * reference_finite.abs()
    return {
        "element_count": actual64.numel(),
        "nonfinite_actual_count": int((~torch.isfinite(actual64)).sum().item()),
        "nonfinite_reference_count": int((~torch.isfinite(reference64)).sum().item()),
        "max_abs_error": float(absolute_error.max().item()) if absolute_error.numel() else None,
        "p50_abs_error": float(torch.quantile(absolute_error, 0.50).item())
        if absolute_error.numel()
        else None,
        "p95_abs_error": float(torch.quantile(absolute_error, 0.95).item())
        if absolute_error.numel()
        else None,
        "p99_abs_error": float(torch.quantile(absolute_error, 0.99).item())
        if absolute_error.numel()
        else None,
        "actual_l2_norm": float(torch.linalg.vector_norm(actual_finite).item())
        if actual_finite.numel()
        else None,
        "reference_l2_norm": float(torch.linalg.vector_norm(reference_finite).item())
        if reference_finite.numel()
        else None,
        "near_zero_reference_threshold": 1e-3,
        "near_zero_max_abs_error": float(absolute_error[near_zero].max().item())
        if near_zero.any()
        else None,
        "tolerance_exceedance_count": int((absolute_error > threshold).sum().item())
        + int((~finite).sum().item()),
    }


def comparison_for_reference(
    actual_outputs: tuple[Tensor, Tensor],
    actual_gradients: tuple[Tensor, ...],
    inputs: InputTensors,
    output_weight: Tensor,
    final_weight: Tensor,
    *,
    precision: Literal["fp32", "fp64"],
    rtol: float,
    atol: float,
) -> Report:
    reference_values = [
        tensor.detach()
        .cpu()
        .to(torch.float64 if precision == "fp64" else tensor.dtype)
        .requires_grad_()
        for tensor in inputs
    ]
    reference_inputs: InputTensors = (
        reference_values[0],
        reference_values[1],
        reference_values[2],
        reference_values[3],
        reference_values[4],
        reference_values[5],
        reference_values[6],
    )
    reference_outputs = gdn2_recurrent_reference(*reference_inputs)
    loss_precision = torch.float64 if precision == "fp64" else torch.float32
    reference_loss = loss_for(
        reference_outputs[0],
        reference_outputs[1],
        output_weight.cpu(),
        final_weight.cpu(),
        precision=loss_precision,
    )
    reference_gradients = torch.autograd.grad(reference_loss, reference_inputs)
    labels = ("q", "k", "v", "log_decay", "erase", "write", "initial_state")
    summaries: dict[str, object] = {
        "output": error_summary(
            actual_outputs[0],
            reference_outputs[0],
            rtol=rtol,
            atol=atol,
        ),
        "final_state": error_summary(
            actual_outputs[1],
            reference_outputs[1],
            rtol=rtol,
            atol=atol,
        ),
    }
    for label, got, expected in zip(labels, actual_gradients, reference_gradients, strict=True):
        summaries[f"gradient_{label}"] = error_summary(got, expected, rtol=rtol, atol=atol)
    return {
        "reference_precision": precision,
        "tolerance": {"rtol": rtol, "atol": atol},
        "metrics": summaries,
        "total_tolerance_exceedances": sum(
            int(metric["tolerance_exceedance_count"])
            for metric in summaries.values()
            if isinstance(metric, dict)
        ),
    }


def run_case(case: Case, device: torch.device) -> Report:
    inputs = make_inputs(case, device)
    output, final = gdn2(*inputs, chunk_size=32)
    output_weight = torch.linspace(
        -0.7,
        0.9,
        output.numel(),
        device=device,
        dtype=torch.float32,
    ).reshape(output.shape)
    final_weight = torch.linspace(
        0.8,
        -0.6,
        final.numel(),
        device=device,
        dtype=torch.float32,
    ).reshape(final.shape)
    actual_loss = loss_for(output, final, output_weight, final_weight, precision=torch.float32)
    actual_gradients = torch.autograd.grad(actual_loss, inputs)
    rtol, atol = (1e-4, 1e-5) if case.dtype == "fp32" else (2e-2, 3e-3)
    comparisons = {
        precision: comparison_for_reference(
            (output, final),
            actual_gradients,
            inputs,
            output_weight,
            final_weight,
            precision=precision,
            rtol=rtol,
            atol=atol,
        )
        for precision in ("fp32", "fp64")
    }
    return {
        **asdict(case),
        "device": str(device),
        "input_dtype": str(inputs[0].dtype),
        "gate_and_state_dtype": str(inputs[3].dtype),
        "output_dtype": str(output.dtype),
        "final_state_dtype": str(final.dtype),
        "chunk_size": 32,
        "tolerance_rule": "abs(actual-reference) <= atol + rtol * abs(reference)",
        "comparisons": comparisons,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument(
        "--quick", action="store_true", help="run a short CPU report-generation smoke set"
    )
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.quick and args.device != "cpu":
        parser.error("--quick is a CPU-only smoke mode")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable; choose --device cpu for a report smoke check")
    if args.device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        parser.error("unset PYTORCH_ENABLE_MPS_FALLBACK to prevent silent CPU fallback")
    return args


def main() -> None:
    args = parse_arguments()
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    cases = case_set(args.seed, args.quick)
    results = [run_case(case, device) for case in cases]
    report: Report = {
        "schema": "autospire-gdn2-numerics-v1",
        "status": "complete",
        "scope": "cpu_smoke_only" if args.quick else "full_numerics",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": str(device),
        "seed": args.seed,
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "reference": "policy.gdn2_reference.gdn2_recurrent_reference",
        "cases": results,
        "notes": [
            "Each case compares the same actual tensors against independent CPU FP32 and FP64 recurrence.",
            "Norms are L2 norms; error percentiles use absolute elementwise error.",
            "Near-zero error uses |reference| < 1e-3 and reports maximum absolute error.",
            "Tolerance exceedances count elements where abs(error) > atol + rtol*abs(reference), "
            "plus any nonfinite comparison element.",
            "The unnormalized T=1024 pressure case is retained even when its strict tolerance count is nonzero.",
            "CPU smoke checks JSON generation only and does not establish Metal correctness.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "device": str(device),
                "case_count": len(results),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()

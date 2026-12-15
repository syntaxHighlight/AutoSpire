"""FP32 minGRU recurrence with CUDA Triton kernel and portable parallel prefix scan."""

from __future__ import annotations

import os
from typing import Any

import torch


def _affine_prefix(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    span = 1
    length = a.shape[1]
    while span < length:
        right_a = a[:, span:]
        a = torch.cat([a[:, :span], right_a * a[:, :-span]], dim=1)
        b = torch.cat([b[:, :span], b[:, span:] + right_a * b[:, :-span]], dim=1)
        span *= 2
    return a, b


class _PortableAffineScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
    ) -> torch.Tensor:
        positive = torch.where(candidate >= 0, candidate + 0.5, torch.sigmoid(candidate))
        a = torch.sigmoid(-gate)
        b = torch.sigmoid(gate) * positive
        pa, pb = _affine_prefix(a, b)
        hidden = pb + pa * state[:, None]
        ctx.save_for_backward(gate, candidate, state, hidden)
        return hidden

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (grad_output,) = grad_outputs
        gate, candidate, state, hidden = ctx.saved_tensors
        cotangent = grad_output.to(torch.float32)
        a = torch.sigmoid(-gate)
        z = torch.sigmoid(gate)
        s = torch.sigmoid(candidate)
        positive = torch.where(candidate >= 0, candidate + 0.5, s)
        next_carry = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1)
        _, adjoint = _affine_prefix(next_carry.flip(1), cotangent.flip(1))
        adjoint = adjoint.flip(1)
        previous = torch.cat([state[:, None], hidden[:, :-1]], dim=1)
        dg = adjoint * z * a * (positive - previous)
        dc = adjoint * z * torch.where(candidate >= 0, 1.0, s * (1.0 - s))
        ds = adjoint[:, 0] * a[:, 0]
        return dg, dc, ds


def affine_scan(gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """Return FP32 hidden ``[batch, time, width]`` from FP32 projected inputs."""
    if gate.ndim != 3 or any(size < 1 for size in gate.shape):
        raise ValueError("affine scan requires nonempty [batch, time, width] projections")
    if candidate.shape != gate.shape or state.shape != (gate.shape[0], gate.shape[2]):
        raise ValueError("affine scan candidate/state shapes must match projections")
    if any(value.dtype != torch.float32 for value in (gate, candidate, state)):
        raise ValueError("affine scan projections and state must be FP32")
    if gate.device.type == "cuda" and os.environ.get("AUTOSPIRE_CUDA_TRITON_KERNELS", "1") != "0":
        from kernels._triton_cuda import triton_affine_scan
        return triton_affine_scan(gate, candidate, state)
    result = _PortableAffineScan.apply(gate, candidate, state)
    assert isinstance(result, torch.Tensor)
    return result

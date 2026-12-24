"""MinGRU recurrence with FP32 carry and projection-precision sequence storage."""

from __future__ import annotations

from typing import Any

import torch

from kernels.actor import cuda_triton_enabled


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
        keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        positive = torch.where(candidate >= 0, candidate + 0.5, torch.sigmoid(candidate))
        a = torch.sigmoid(-gate)
        b = torch.sigmoid(gate) * positive
        if keep is not None:
            k = keep.unsqueeze(-1)
            a = a * k
            b = b * k
        pa, pb = _affine_prefix(a, b)
        hidden = pb + pa * state[:, None]
        ctx.save_for_backward(gate, candidate, state, hidden, keep)
        return hidden

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        (grad_output,) = grad_outputs
        gate, candidate, state, hidden, keep = ctx.saved_tensors
        cotangent = grad_output.to(torch.float32)
        a_raw = torch.sigmoid(-gate)
        z = torch.sigmoid(gate)
        s = torch.sigmoid(candidate)
        positive = torch.where(candidate >= 0, candidate + 0.5, s)
        a = a_raw if keep is None else a_raw * keep.unsqueeze(-1)
        next_carry = torch.cat([a[:, 1:], torch.zeros_like(a[:, :1])], dim=1)
        _, adjoint = _affine_prefix(next_carry.flip(1), cotangent.flip(1))
        adjoint = adjoint.flip(1)
        adj_eff = adjoint if keep is None else adjoint * keep.unsqueeze(-1)
        previous = torch.cat([state[:, None], hidden[:, :-1]], dim=1)
        dg = adj_eff * z * a_raw * (positive - previous)
        dc = adj_eff * z * torch.where(candidate >= 0, 1.0, s * (1.0 - s))
        ds = adjoint[:, 0] * a[:, 0]
        return dg, dc, ds, None


def affine_scan(
    gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
    keep: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return hidden [batch, time, width] in the projection dtype."""
    return affine_scan_with_carry(gate, candidate, state, keep=keep)[0]


def affine_scan_with_carry(
    gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor,
    *, keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the sequence and the unrounded final carry for the next online step."""
    if gate.ndim != 3 or any(size < 1 for size in gate.shape):
        raise ValueError("affine scan requires nonempty [batch, time, width] projections")
    if candidate.shape != gate.shape or state.shape != (gate.shape[0], gate.shape[2]):
        raise ValueError("affine scan candidate/state shapes must match projections")
    if gate.dtype not in (torch.float32, torch.bfloat16) or candidate.dtype != gate.dtype or state.dtype != torch.float32:
        raise ValueError("affine scan requires matching FP32 or BF16 projections and an FP32 state")
    if keep is not None and keep.shape != (gate.shape[0], gate.shape[1]):
        raise ValueError("affine scan keep mask must match [batch, time]")
    keep_f32 = None if keep is None else keep.to(device=gate.device, dtype=torch.float32)
    if gate.device.type == "cuda" and cuda_triton_enabled():
        from kernels._triton_cuda import triton_affine_scan
        return triton_affine_scan(gate, candidate, state, keep=keep_f32)
    hidden = _PortableAffineScan.apply(gate.float(), candidate.float(), state, keep_f32)
    return hidden.to(gate.dtype), hidden[:, -1]

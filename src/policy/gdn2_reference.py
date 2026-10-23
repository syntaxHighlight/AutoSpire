"""Differentiable GDN-2 mathematics, independent of the production kernels.

The recurrent implementation follows the state update directly. The chunked
implementation solves for write residuals using a causal triangular system.
Queries and keys are already normalized by the caller, if desired.
"""

import math

import torch
from torch import Tensor

from policy.packed_trace import PackedTraceLayout


def validate_gdn2_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    erase: Tensor,
    write: Tensor,
    initial_state: Tensor | None = None,
    padding: Tensor | None = None,
    scale: float | None = None,
    *,
    allow_float64: bool = False,
) -> None:
    """Validate metadata without reading tensor contents or synchronizing devices."""
    if q.ndim != 4:
        raise ValueError('q must have shape [B,T,H,Dk]')
    batch, time, heads, key_dimension = q.shape
    if batch <= 0 or heads <= 0 or key_dimension <= 0:
        raise ValueError('B, H and Dk must be positive')
    if k.shape != q.shape:
        raise ValueError('k must have the same shape as q')
    if v.ndim != 4 or v.shape[:3] != q.shape[:3] or v.shape[-1] <= 0:
        raise ValueError('v must have shape [B,T,H,Dv] with positive Dv')
    if log_decay.shape != q.shape or erase.shape != q.shape:
        raise ValueError('log_decay and erase must have shape [B,T,H,Dk]')
    if write.shape != v.shape:
        raise ValueError('write must have the same shape as v')
    supported = (torch.float32, torch.bfloat16, torch.float64) if allow_float64 else (
        torch.float32, torch.bfloat16,
    )
    if q.dtype not in supported or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('q, k and v must share a supported floating-point dtype')
    accumulator_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    if any(t.dtype != accumulator_dtype for t in (log_decay, erase, write)):
        raise ValueError('log_decay, erase and write must use the accumulator dtype')
    tensors = [k, v, log_decay, erase, write]
    if initial_state is not None:
        if initial_state.shape != (batch, heads, key_dimension, v.shape[-1]):
            raise ValueError('initial_state must have shape [B,H,Dk,Dv]')
        if initial_state.dtype != accumulator_dtype:
            raise ValueError('initial_state must use the accumulator dtype')
        tensors.append(initial_state)
    if padding is not None:
        if padding.shape != (batch, time) or padding.dtype != torch.bool:
            raise ValueError('padding must be bool with shape [B,T]')
        tensors.append(padding)
    if any(t.device != q.device for t in tensors):
        raise ValueError('all GDN-2 inputs must use the same device')
    if scale is not None and not math.isfinite(scale):
        raise ValueError('scale must be finite')


def _reference_state(q: Tensor, v: Tensor, initial_state: Tensor | None) -> Tensor:
    if initial_state is not None:
        return initial_state.clone()
    return torch.zeros(
        (q.shape[0], q.shape[2], q.shape[3], v.shape[3]),
        dtype=torch.float64 if q.dtype == torch.float64 else torch.float32,
        device=q.device,
    )


def _empty_result(
    q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, erase: Tensor, write: Tensor,
    state: Tensor,
) -> tuple[Tensor, Tensor]:
    # An empty sequence is still a differentiable operator for *every* input.
    zero = q.sum() * 0.0
    for tensor in (k, v, log_decay, erase, write):
        zero = zero + tensor.sum() * 0.0
    return v.clone() + zero.to(v.dtype) + state.sum().to(v.dtype) * 0.0, state + zero


def gdn2_recurrent_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    erase: Tensor,
    write: Tensor,
    initial_state: Tensor | None = None,
    padding: Tensor | None = None,
    scale: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Apply direct state recursion; FP64 is supported explicitly for gradcheck."""
    validate_gdn2_inputs(
        q, k, v, log_decay, erase, write, initial_state, padding, scale, allow_float64=True,
    )
    state = _reference_state(q, v, initial_state)
    if q.shape[1] == 0:
        return _empty_result(q, k, v, log_decay, erase, write, state)
    output_scale = q.shape[-1] ** -0.5 if scale is None else scale
    q_acc, k_acc, v_acc = (t.to(state.dtype) for t in (q, k, v))
    outputs: list[Tensor] = []
    for index in range(q.shape[1]):
        decayed = state * log_decay[:, index].exp().unsqueeze(-1)
        read = torch.einsum('bhk,bhkv->bhv', erase[:, index] * k_acc[:, index], decayed)
        residual = write[:, index] * v_acc[:, index] - read
        updated = decayed + k_acc[:, index].unsqueeze(-1) * residual.unsqueeze(-2)
        if padding is not None:
            valid = ~padding[:, index, None, None, None]
            state = torch.where(valid, updated, state)
        else:
            state = updated
        output = torch.einsum('bhk,bhkv->bhv', q_acc[:, index], state) * output_scale
        if padding is not None:
            output = torch.where(padding[:, index, None, None], 0.0, output)
        outputs.append(output.to(q.dtype))
    return torch.stack(outputs, dim=1), state + q_acc.sum() * 0.0


def gdn2_chunked_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    erase: Tensor,
    write: Tensor,
    initial_state: Tensor | None = None,
    padding: Tensor | None = None,
    scale: float | None = None,
    *,
    chunk_size: int = 32,
) -> tuple[Tensor, Tensor]:
    """Solve causal write residuals in chunks without detaching state boundaries.

    Pairwise decay differences are exponentiated only on the causal triangle.
    This avoids inverse prefix decays, which overflow under strong forgetting.
    The dense triangular system is a mathematical reference, not a Metal kernel.
    """
    validate_gdn2_inputs(
        q, k, v, log_decay, erase, write, initial_state, padding, scale, allow_float64=True,
    )
    if chunk_size <= 0:
        raise ValueError('chunk_size must be positive')
    state = _reference_state(q, v, initial_state)
    if q.shape[1] == 0:
        return _empty_result(q, k, v, log_decay, erase, write, state)
    output_scale = q.shape[-1] ** -0.5 if scale is None else scale
    outputs: list[Tensor] = []
    for start in range(0, q.shape[1], chunk_size):
        end = min(start + chunk_size, q.shape[1])
        query, key, value, decay, erasing, writing = (
            t[:, start:end].transpose(1, 2).to(state.dtype)
            for t in (q, k, v, log_decay, erase, write)
        )
        if padding is not None:
            valid = ~padding[:, None, start:end, None]
            query, key, value, decay = (
                torch.where(valid, t, 0.0) for t in (query, key, value, decay)
            )
        prefix = decay.cumsum(dim=-2)
        length = end - start
        causal = torch.ones((length, length), device=q.device, dtype=torch.bool).tril()
        difference = prefix.unsqueeze(-2) - prefix.unsqueeze(-3)
        transition = torch.where(causal[..., None], difference, 0.0).exp()
        transition = torch.where(causal[..., None], transition, 0.0)
        erased_key = erasing * key
        interactions = (
            erased_key.unsqueeze(-2) * key.unsqueeze(-3) * transition
        ).sum(dim=-1).tril(diagonal=-1)
        identity = torch.eye(length, device=q.device, dtype=state.dtype)
        incoming = (erased_key * prefix.exp()) @ state
        residual = torch.linalg.solve_triangular(
            interactions + identity, writing * value - incoming,
            upper=False, unitriangular=True,
        )
        read_weights = (
            query.unsqueeze(-2) * key.unsqueeze(-3) * transition
        ).sum(dim=-1)
        output = ((query * prefix.exp()) @ state + read_weights @ residual) * output_scale
        outputs.append(output.transpose(1, 2).to(q.dtype))
        final_decay = prefix[..., -1, :]
        outgoing_keys = key * (final_decay.unsqueeze(-2) - prefix).exp()
        state = state * final_decay.exp().unsqueeze(-1) + outgoing_keys.transpose(-1, -2) @ residual
    return torch.cat(outputs, dim=1), state + q.to(state.dtype).sum() * 0.0


def gdn2_packed_reference(
    q: Tensor, k: Tensor, v: Tensor, log_decay: Tensor, erase: Tensor, write: Tensor,
    layout: PackedTraceLayout, initial_state: Tensor, scale: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Independent CPU segmented oracle; never used as an MPS fallback."""
    if q.device.type != 'cpu':
        raise ValueError('packed mathematical reference requires CPU inputs')
    boundaries: list[int] = layout.cu_seqlens.tolist()
    outputs, states = [], []
    for index in range(layout.padding.shape[0]):
        start, stop = boundaries[index:index + 2]
        query, key, value, decay, erasing, writing = (
            x[:, start:stop] for x in (q, k, v, log_decay, erase, write))
        output, state = gdn2_chunked_reference(
            query, key, value, decay, erasing, writing, initial_state[index:index + 1],
            scale=scale, chunk_size=layout.chunk_size)
        outputs.append(output)
        states.append(state)
    end = boundaries[-1]
    zero = sum(x.float().sum() * 0 for x in (q, k, v, log_decay, erase, write))
    outputs.append(v[:, end:] * 0 + initial_state.sum().to(v.dtype) * 0)
    states.append(initial_state[layout.padding.shape[0]:] * 0)
    return torch.cat(outputs, dim=1), torch.cat(states, dim=0) + zero

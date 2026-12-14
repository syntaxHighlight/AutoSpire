"""CUDA inference assembly of settled actions and changes directly into pooling order."""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore
from triton.language.extra.cuda import libdevice  # type: ignore


@triton.jit
def _records(
    Encoded, Operations, Roles, Categories, Controls, Scalar, Position, Actions, Operands,
    Changes, Before, After, Removed, Values, Out, N, N_BEFORE,
    ADD: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    i = tl.program_id(0)
    if i < N:
        dst = tl.load(Actions + 8 * i)
    else:
        dst = tl.load(Changes + 2 * (i - N))
    if dst < 0:
        return
    d = tl.arange(0, BLOCK)
    mask = d < D
    scale = tl.load(Scalar + d, mask, 0.).to(tl.float32)
    if i < N:
        action = Actions + 8 * i
        operation = tl.load(action + 1)
        control = tl.load(action + 2)
        first = tl.load(action + 3)
        stop = tl.load(action + 4)
        pick = tl.load(action + 5)
        count = tl.load(action + 6)
        ordered = tl.load(action + 7)
        out = tl.load(Operations + operation * D + d, mask, 0.).to(tl.float32)
        for j in range(first, stop):
            kind = tl.load(Operands + 3 * j)
            role = tl.load(Operands + 3 * j + 1)
            value = tl.load(Operands + 3 * j + 2)
            if kind == 0:
                operand = tl.load(Encoded + value * D + d, mask, 0.).to(tl.float32)
            elif kind == 1:
                operand = value.to(tl.float32) * scale
            else:
                operand = tl.load(Categories + value * D + d, mask, 0.).to(tl.float32)
            out += libdevice.tanh(tl.load(Roles + role * D + d, mask, 0.).to(tl.float32) + operand)
        if count > 0:
            offset = tl.load(Controls + ADD * D + d, mask, 0.).to(tl.float32)
            total = tl.full((BLOCK,), 0., tl.float32)
            for j in range(count):
                token = tl.load(Encoded + (pick + j) * D + d, mask, 0.).to(tl.float32) + offset
                if ordered != 0:
                    # Ordered picks are zero-based within the submitted selection.
                    angle = j * tl.exp((d // 2).to(tl.float32) * (-18.420680743952367 / D))
                    token *= 1. + tl.where(d % 2 == 0, tl.sin(angle), tl.cos(angle))
                total += token
            out += total / count.to(tl.float32)
            out += count.to(tl.float32) * scale
        if control >= 0:
            out += tl.load(Controls + control * D + d, mask, 0.).to(tl.float32)
    else:
        row = i - N
        pair = tl.load(Changes + 2 * row + 1)
        if row < N_BEFORE:
            projected = tl.load(Before + row * D + d, mask, 0.)
        else:
            projected = tl.load(After + (row - N_BEFORE) * D + d, mask, 0.)
        if pair >= 0:
            section = tl.load(Values + 2 * pair)
            index = tl.load(Values + 2 * pair + 1)
            extra = section * scale + index * tl.load(Position + d, mask, 0.).to(tl.float32)
        else:
            extra = tl.load(Removed + d, mask, 0.).to(tl.float32)
        out = libdevice.tanh(projected.to(tl.float32) + extra)
    tl.store(Out + dst * D + d, out, mask)


def settled_records(
    encoded: torch.Tensor, operations: torch.Tensor, roles: torch.Tensor, categories: torch.Tensor,
    controls: torch.Tensor, scalar: torch.Tensor, position: torch.Tensor,
    actions: torch.Tensor, operands: torch.Tensor, changes: torch.Tensor,
    before: torch.Tensor, after: torch.Tensor, removed: torch.Tensor, values: torch.Tensor,
    add_control: int, *, padded: bool = False,
) -> torch.Tensor:
    count = actions.numel() // 8
    rows = count + changes.numel() // 2
    width = encoded.shape[-1]
    # Even the unused tail is consumed by the fixed-size K/V projection.
    allocate = encoded.new_zeros if padded else encoded.new_empty
    out = allocate((rows, width), dtype=torch.float32)
    if out.numel():
        _records[(rows,)](
            encoded.contiguous(), operations.contiguous(), roles.contiguous(), categories.contiguous(),
            controls.contiguous(), scalar.contiguous(), position.contiguous(),
            actions.contiguous(), operands.contiguous(), changes.contiguous(),
            before.contiguous(), after.contiguous(), removed.contiguous(), values.contiguous(),
            out, count, len(before), add_control, width, triton.next_power_of_2(width),
        )
    return out


@triton.jit
def _step(
    Projected, Initial, State, Weight, Normalized, Eps, D: tl.constexpr, BLOCK: tl.constexpr,
    Ids, Advance, SLOTS: tl.constexpr, STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    active = d < D
    offset = row * D + d
    gate = tl.load(Projected + row * (2 * D) + d, active, 0.)
    value = tl.load(Projected + row * (2 * D) + D + d, active, 0.)
    candidate = tl.where(value >= 0., value + 0.5, tl.sigmoid(value))
    state = tl.sigmoid(gate) * candidate
    if Ids is not None:
        item = row // SLOTS
        slot = tl.load(Ids + item)
        update = slot >= 0
        if Advance is not None:
            update &= tl.load(Advance + item) != 0
        # Initial points to a layer slice of [concurrency, layers, slots, width].
        addr = Initial + slot * STRIDE + (row % SLOTS) * D + d
        state += tl.sigmoid(-gate) * tl.load(addr, active & update, 0.)
        tl.store(addr, state, active & update)
    elif Initial is not None:
        state += tl.sigmoid(-gate) * tl.load(Initial + offset, active, 0.)
    if State is not None:
        tl.store(State + offset, state, active)
    if Weight is not None:
        squares = tl.where(active, state * state, 0.)
        scale = tl.rsqrt(tl.sum(squares, axis=0) / D + Eps)
        weight = tl.load(Weight + d, active, 0.)
        tl.store(Normalized + offset, state * scale * weight, active)


def advance_step(
    projected: torch.Tensor, initial: torch.Tensor | None, norm: torch.nn.RMSNorm | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the FP32 carry, producing normalized readout inputs only on the last layer."""
    rows, twice = projected.shape
    width = twice // 2
    if projected.dtype != torch.float32 or twice % 2 or (
        initial is not None and (initial.dtype != torch.float32 or initial.shape != (rows, width))
    ):
        raise ValueError("Expected FP32 gate/candidate pairs and matching FP32 carry")
    state = projected.new_empty((rows, width))
    readout = torch.empty_like(state) if norm is not None else state
    if state.numel():
        _step[(rows,)](
            projected.contiguous(), initial.contiguous() if initial is not None else None, state,
            norm.weight.contiguous() if norm is not None else None, readout,
            norm.eps if norm is not None and norm.eps is not None else torch.finfo(torch.float32).eps,
            width, triton.next_power_of_2(width), None, None, 1, 0,
        )
    return state, readout


def advance_slots(
    projected: torch.Tensor, layer: torch.Tensor, ids: torch.Tensor,
    advance: torch.Tensor | None, norm: torch.nn.RMSNorm | None,
) -> torch.Tensor:
    """Advance the selected carries in place, writing only the next layer's input."""
    rows, twice = projected.shape
    width = twice // 2
    out = projected.new_empty((rows, width))
    _step[(rows,)](
        projected, layer, out if norm is None else None, norm.weight if norm is not None else None,
        out, norm.eps if norm is not None else 0., width, triton.next_power_of_2(width),
        ids, advance, layer.shape[1], layer.stride(0),
    )
    return out


@triton.jit
def _readout(Rows, Latest, Ids, Advance, SLOTS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    item = row // SLOTS
    slot = tl.load(Ids + item)
    update = slot >= 0
    if Advance is not None:
        update &= tl.load(Advance + item) != 0
    d = tl.arange(0, BLOCK)
    addr = Latest + (slot * SLOTS + row % SLOTS) * D + d
    new = tl.load(Rows + row * D + d, d < D, 0.)
    old = tl.load(addr, (d < D) & (slot >= 0) & ~update, 0.)
    tl.store(addr, new, (d < D) & update)
    tl.store(Rows + row * D + d, tl.where(update, new, old), d < D)


def commit_readout(
    rows: torch.Tensor, latest: torch.Tensor, ids: torch.Tensor, advance: torch.Tensor | None,
) -> None:
    """Keep a fresh readout for active roots, the prior one for idle roots and zero for padding."""
    width = rows.shape[1]
    _readout[(len(rows),)](rows, latest, ids, advance, latest.shape[1], width, triton.next_power_of_2(width))

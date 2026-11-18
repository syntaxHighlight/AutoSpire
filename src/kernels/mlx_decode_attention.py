"""Inference-only attention over independently addressed, persistent KV slots.

The FP32 online softmax is derived from ``mlx_causal_generic``. A query is
``[batch, head, width]`` and each cache is ``[slot, head, capacity, width]``.
The sequence coordinate is the absolute event position, beginning at zero.
Strided views are addressed directly without making the KV history contiguous.
"""

from collections.abc import Sequence
from typing import Protocol, cast

import mlx.core as mx


class _MetalKernel(Protocol):
    def __call__(self, *, inputs: list[mx.array], template: list[tuple[str, int | mx.Dtype]],
                 grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
                 output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype]
                 ) -> list[mx.array]: ...


_FORWARD = cast(_MetalKernel, mx.fast.metal_kernel(
    name='trace_decode_attention_forward',
    input_names=['q', 'k', 'v', 'slot_ids', 'valid_lengths', 'query_positions', 'key_mask'],
    output_names=['out', 'lse'], ensure_row_contiguous=False, source=r'''
    uint lane = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint partition = thread_position_in_grid.z;
    uint output_row = partition * B * H + row;
    uint batch = row / H, head = row % H;
    uint slot = uint(slot_ids[batch * slot_ids_strides[0]]);
    uint length = uint(valid_lengths[batch * valid_lengths_strides[0]]);
    int position = query_positions[batch * query_positions_strides[0]];
    uint start = partition * CHUNK;
    uint visible_end = HAS_MASK ? C : min(length, uint(position) + 1u);
    uint end = min(visible_end, start + CHUNK);
    size_t query_base = batch * q_strides[0] + head * q_strides[1];
    size_t key_base = slot * k_strides[0] + head * k_strides[1];
    size_t value_base = slot * v_strides[0] + head * v_strides[1];
    float accum[(D + 31) / 32];
    for (uint t = 0; t < (D + 31) / 32; ++t) accum[t] = 0.0f;
    float maximum = -INFINITY, denominator = 0.0f;
    if (D == 32) {
        // Four independent 8-lane dot products share one online-softmax update.
        uint group = lane / 8, coordinate = lane % 8;
        float query_values[4];
        for (uint t = 0; t < 4; ++t)
            query_values[t] = float(q[query_base + (coordinate + t * 8) * q_strides[2]]);
        for (uint base = start; base < end; base += 4) {
            uint key = base + group;
            bool visible = key < end;
            if (HAS_MASK && visible)
                visible = key_mask[batch * key_mask_strides[0] + key * key_mask_strides[1]];
            float dot = 0.0f;
            if (visible) {
                for (uint t = 0; t < 4; ++t)
                    dot += query_values[t] * float(k[key_base + key * k_strides[2]
                        + (coordinate + t * 8) * k_strides[3]]);
            }
            dot += simd_shuffle_xor(dot, 1);
            dot += simd_shuffle_xor(dot, 2);
            dot += simd_shuffle_xor(dot, 4);
            float score = visible ? dot * rsqrt(32.0f) : -INFINITY;
            float next = max(maximum, simd_max(score));
            if (next == -INFINITY) continue;
            float carry = exp(maximum - next);
            float weight = visible ? exp(score - next) : 0.0f;
            denominator = carry * denominator + simd_sum(coordinate == 0 ? weight : 0.0f);
            float value = 0.0f;
            for (uint t = 0; t < 4; ++t) {
                float key_weight = simd_shuffle(weight, t * 8);
                if (key_weight > 0.0f)
                    value += key_weight * float(v[value_base + (base + t) * v_strides[2]
                        + lane * v_strides[3]]);
            }
            accum[0] = carry * accum[0] + value;
            maximum = next;
        }
    } else {
        for (uint key = start; key < end; ++key) {
            if (HAS_MASK && !key_mask[batch * key_mask_strides[0] + key * key_mask_strides[1]])
                continue;
            float dot = 0.0f;
            for (uint d = lane; d < D; d += 32)
                dot += float(q[query_base + d * q_strides[2]])
                    * float(k[key_base + key * k_strides[2] + d * k_strides[3]]);
            float score = simd_sum(dot) * rsqrt(float(D));
            float next = max(maximum, score);
            float carry = exp(maximum - next), weight = exp(score - next);
            denominator = carry * denominator + weight;
            for (uint d = lane; d < D; d += 32)
                accum[d / 32] = carry * accum[d / 32]
                    + weight * float(v[value_base + key * v_strides[2] + d * v_strides[3]]);
            maximum = next;
        }
    }
    for (uint d = lane; d < D; d += 32)
        out[output_row * D + d] = O(denominator > 0.0f ? accum[d / 32] / denominator : 0.0f);
    if (lane == 0)
        lse[output_row] = denominator > 0.0f ? maximum + log(denominator) : -INFINITY;
'''))


_MERGE = cast(_MetalKernel, mx.fast.metal_kernel(
    name='trace_decode_attention_merge', input_names=['partial_out', 'partial_lse'],
    output_names=['out', 'lse'], source=r'''
    uint lane = thread_position_in_grid.x, row = thread_position_in_grid.y;
    float maximum = -INFINITY;
    for (uint part = lane; part < P; part += 32)
        maximum = max(maximum, partial_lse[part * B * H + row]);
    maximum = simd_max(maximum);
    float denominator = 0.0f;
    if (maximum != -INFINITY) {
        for (uint part = lane; part < P; part += 32)
            denominator += exp(partial_lse[part * B * H + row] - maximum);
    }
    denominator = simd_sum(denominator);
    for (uint d = lane; d < D; d += 32) {
        float accum = 0.0f;
        if (denominator > 0.0f) {
            for (uint part = 0; part < P; ++part) {
                uint partial_row = part * B * H + row;
                accum += exp(partial_lse[partial_row] - maximum)
                    * partial_out[partial_row * D + d];
            }
        }
        out[row * D + d] = O(denominator > 0.0f ? accum / denominator : 0.0f);
    }
    if (lane == 0)
        lse[row] = denominator > 0.0f ? maximum + log(denominator) : -INFINITY;
'''))


def validate_decode_metadata(slot_ids: Sequence[int], valid_lengths: Sequence[int],
                             query_positions: Sequence[int], *, slots: int,
                             capacity: int) -> None:
    """Validate Host-owned addressing values before staging device metadata.

    Device entry points check array shapes and dtypes only. Their caller owns
    these value invariants, avoiding a GPU-to-Host synchronization per event.
    A query position of -1 intentionally makes all keys invisible.
    """
    if slots < 0 or capacity < 0:
        raise ValueError('decode slots and capacity must be nonnegative')
    if len(slot_ids) != len(valid_lengths) or len(slot_ids) != len(query_positions):
        raise ValueError('decode metadata must have matching batch lengths')
    for slot, length, position in zip(slot_ids, valid_lengths, query_positions, strict=True):
        if any(type(value) is not int for value in (slot, length, position)):
            raise ValueError('decode metadata values must be Python integers')
        if not 0 <= slot < min(slots, 2**31):
            raise ValueError('decode slot id is outside cache storage')
        if not 0 <= length <= min(capacity, 2**31 - 1):
            raise ValueError('decode valid length is outside cache capacity')
        if not -1 <= position < 2**31:
            raise ValueError('decode query position must fit int32 and be at least -1')


def decode_attention_with_lse(q: mx.array, k: mx.array, v: mx.array,
                              slot_ids: mx.array, valid_lengths: mx.array,
                              query_positions: mx.array, *, key_mask: mx.array | None = None
                              ) -> tuple[mx.array, mx.array]:
    """Return attention and FP32 LSE for Host-validated device metadata.

    Each query reads only its slot's first ``valid_lengths`` events, further
    restricted to events at or before ``query_positions``. Current-event KV
    must already have been written and included in the valid length. Metadata
    values must satisfy :func:`validate_decode_metadata`'s Host contract.
    When supplied, boolean ``key_mask[B,C]`` fully determines visibility,
    including causality, and replaces the length and query-position mask.
    All floating inputs share FP32, BF16 or FP16 dtype. Empty rows return zero
    and negative-infinity LSE. This operator supplies no training VJP.
    """
    if (q.ndim != 3 or k.ndim != 4 or k.shape != v.shape
            or q.shape[1:] != (k.shape[1], k.shape[3])
            or q.shape[1] == 0 or q.shape[2] == 0):
        raise ValueError('decode requires Q [B,H,D] and matching K/V [S,H,C,D]')
    if (q.dtype not in (mx.float16, mx.bfloat16, mx.float32)
            or k.dtype != q.dtype or v.dtype != q.dtype):
        raise ValueError('decode requires matching floating Q/K/V dtypes')
    metadata = (slot_ids, valid_lengths, query_positions)
    if any(value.shape != (q.shape[0],) for value in metadata):
        raise ValueError('decode metadata must be vectors matching query batch')
    if any(value.dtype != mx.int32 for value in metadata):
        raise ValueError('decode metadata must have int32 dtype')
    if key_mask is not None and (key_mask.shape != (q.shape[0], k.shape[2])
                                 or key_mask.dtype != mx.bool_):
        raise ValueError('decode key mask must be bool [B,C]')
    if q.shape[0] and k.shape[0] == 0:
        raise ValueError('decode requires cache slots for a nonempty query batch')
    if q.shape[0] == 0 or k.shape[2] == 0:
        return mx.zeros_like(q), mx.full(q.shape[:-1], -mx.inf, dtype=mx.float32)
    # Independent SIMD groups use the same online-softmax mathematics on
    # bounded history chunks, then combine their FP32 normalized states.
    chunk = 64 if q.shape[2] == 32 else 256
    partitions = (k.shape[2] + chunk - 1) // chunk
    template: list[tuple[str, int | mx.Dtype]] = [
        ('B', q.shape[0]), ('H', q.shape[1]), ('D', q.shape[2])]
    mask_input = valid_lengths[:, None] if key_mask is None else key_mask
    out, lse = _FORWARD(inputs=[q, k, v, *metadata, mask_input],
        template=[*template, ('CHUNK', chunk), ('C', k.shape[2]),
                  ('HAS_MASK', int(key_mask is not None)),
                  ('O', mx.float32 if partitions > 1 else q.dtype)],
        grid=(32, q.shape[0] * q.shape[1], partitions), threadgroup=(32, 1, 1),
        output_shapes=[(partitions, *q.shape), (partitions, *q.shape[:-1])],
        output_dtypes=[mx.float32 if partitions > 1 else q.dtype, mx.float32])
    if partitions > 1:
        out, lse = _MERGE(inputs=[out, lse],
            template=[*template, ('P', partitions), ('O', q.dtype)],
            grid=(32, q.shape[0] * q.shape[1], 1), threadgroup=(32, 1, 1),
            output_shapes=[q.shape, q.shape[:-1]], output_dtypes=[q.dtype, mx.float32])
    else:
        out, lse = out[0], lse[0]
    return out.astype(q.dtype), lse


def decode_attention(q: mx.array, k: mx.array, v: mx.array,
                     slot_ids: mx.array, valid_lengths: mx.array,
                     query_positions: mx.array, *, key_mask: mx.array | None = None) -> mx.array:
    """Attend one event per active query directly to a persistent KV slot."""
    return decode_attention_with_lse(q, k, v, slot_ids, valid_lengths, query_positions,
                                     key_mask=key_mask)[0]

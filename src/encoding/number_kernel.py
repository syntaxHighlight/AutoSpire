"""TileLang ragged field-local numeric MLPs, including analytical training gradients.

Rows carry a field id; only workspace bucket sizes specialize compiled kernels.
Parameters are shared views of the caller's independent leaves, never copied
or registered a second time. FP32 embeddings and BF16 affine/activation rounding match the reference.
"""

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Protocol, cast

import tilelang  # type: ignore[import-untyped]
import tilelang.language as T  # type: ignore[import-untyped]
import torch
from torch import Tensor, nn

from encoding.field_storage import ensure_field_storage, field_binding, numeric_layout
from game.numbers import DecimalFeatures, NumberFeatures, SemanticNumberEmbedding

type NumberRequest = tuple[SemanticNumberEmbedding, NumberFeatures | DecimalFeatures]
type Kernel = Callable[..., object]


class _Context(Protocol):
    saved_tensors: tuple[Tensor, ...]
    width: int
    buckets: int
    discrete: bool

    def save_for_backward(self, *tensors: Tensor) -> None: ...
    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...


def _bucket(value: int) -> int:
    return 1 << (max(1, value) - 1).bit_length()


def _layout(width: int, buckets: int) -> tuple[int, int, int, int, int, int, int]:
    return numeric_layout(width, buckets)


def _compile(function: object) -> Kernel:
    # Position-prefixed buffers preserve Metal adapter argument order (0.1.15).
    # Offsets/field ids are constructed here and all row loops have explicit
    # bounds. 0.1.15's safe-load legalization emits invalid Metal statements
    # inside expressions for these indirect parameter loads.
    return cast(Kernel, tilelang.compile(function, target='metal', execution_backend='torch',
                                       pass_configs={'tirx.disable_vectorize': True,
                                                     'tl.disable_safe_memory_legalize': True}))


@lru_cache(maxsize=128)
def _forward_kernel(rows: int, fields: int, width: int, buckets: int,
                    discrete: bool, dtype: str) -> Kernel:
    bucket, boundaries, first, first_bias, last, last_bias, parameters = _layout(width, buckets)

    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_meta: T.Tensor((rows, 3), 'int64'),  # type: ignore[valid-type]
               p01_quantity: T.Tensor((rows, 2), 'float32'),  # type: ignore[valid-type]
               p02_params: T.Tensor((fields * parameters,), 'float32'),  # type: ignore[valid-type]
               p03_output: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p04_features: T.Tensor((rows, 14), dtype),  # type: ignore[valid-type]
               p05_pre: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p06_hidden: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p07_indices: T.Tensor((rows,), 'int32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as block:
            for lane in T.Parallel(128):
                row = block * 128 + lane
                if row < rows:
                    field = T.cast(p00_meta[row, 0], 'int32')
                    if field >= 0:
                        status = T.cast(p00_meta[row, 1], 'int32')
                        known = status == 0
                        q0 = T.if_then_else(known, p01_quantity[row, 0], 0.0)
                        q1 = T.if_then_else(known, p01_quantity[row, 1], 0.0)
                        index = T.alloc_var('int32')
                        index = 0
                        if discrete:
                            index = T.cast(T.min(T.max(p00_meta[row, 2], -1), buckets - 2),
                                           'int32') + 1
                        else:
                            for i in T.serial(22):
                                if q0 > p02_params[boundaries * fields + field * 22 + i]:
                                    index += 1
                            if q0 != q0:
                                index = 22
                        p07_indices[row] = index
                        features = T.alloc_local((14,), dtype)
                        hidden = T.alloc_local((width,), dtype)
                        for i in T.serial(14):
                            if i < 4:
                                features[i] = T.cast(p02_params[field * 12 + status * 4 + i], dtype)
                            elif i < 12:
                                features[i] = T.cast(T.if_then_else(
                                    known, p02_params[bucket * fields + field * buckets * 8 + index * 8 + i - 4], 0.0),
                                    dtype)
                            elif i == 12:
                                features[i] = T.cast(T.min(T.max(q0, -4.0), 4.0), dtype)
                            else:
                                features[i] = T.cast(q1 / 4.0, dtype)
                            p04_features[row, i] = features[i]
                        for i in T.serial(width):
                            value = T.alloc_var('float32')
                            value = p02_params[first_bias * fields + field * width + i]
                            # Autocast rounds parameters before GEMM; the affine
                            # result rounds once after adding the rounded bias.
                            value = T.cast(T.cast(value, dtype), 'float32')
                            for j in T.serial(14):
                                value += T.cast(features[j], 'float32') * T.cast(T.cast(
                                    p02_params[first * fields + field * width * 14 + i * 14 + j], dtype), 'float32')
                            pre = T.cast(T.cast(value, dtype), 'float32')
                            p05_pre[row, i] = T.cast(pre, dtype)
                            hidden[i] = T.cast(pre / (1.0 + T.exp(-pre)), dtype)
                            p06_hidden[row, i] = hidden[i]
                        for i in T.serial(width):
                            value = T.alloc_var('float32')
                            value = T.cast(T.cast(p02_params[last_bias * fields + field * width + i], dtype),
                                           'float32')
                            for j in T.serial(width):
                                value += T.cast(hidden[j], 'float32') * T.cast(T.cast(
                                    p02_params[last * fields + field * width * width + i * width + j], dtype), 'float32')
                            p03_output[row, i] = T.cast(value, dtype)
                    else:
                        p07_indices[row] = 0
                        for i in T.serial(width):
                            p03_output[row, i] = T.cast(p01_quantity[row, 0], dtype)
                            p05_pre[row, i] = T.cast(p01_quantity[row, 0], dtype)
                            p06_hidden[row, i] = T.cast(p01_quantity[row, 0], dtype)
                        for i in T.serial(14):
                            p04_features[row, i] = T.cast(p01_quantity[row, 0], dtype)
    return _compile(kernel)


@lru_cache(maxsize=128)
def _backward_rows_kernel(rows: int, fields: int, width: int, buckets: int,
                          dtype: str) -> Kernel:
    _, _, first, _, last, _, parameters = _layout(width, buckets)

    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_meta: T.Tensor((rows, 3), 'int64'),  # type: ignore[valid-type]
               p01_quantity: T.Tensor((rows, 2), 'float32'),  # type: ignore[valid-type]
               p02_params: T.Tensor((fields * parameters,), 'float32'),  # type: ignore[valid-type]
               p03_pre: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p04_dy: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p05_delta: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p06_features: T.Tensor((rows, 14), dtype),  # type: ignore[valid-type]
               p07_dquantity: T.Tensor((rows, 2), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(T.ceildiv(rows, 128), threads=128) as block:
            for lane in T.Parallel(128):
                row = block * 128 + lane
                if row < rows:
                    field = T.cast(p00_meta[row, 0], 'int32')
                    if field >= 0:
                        delta = T.alloc_local((width,), dtype)
                        for j in T.serial(width):
                            value = T.alloc_var('float32')
                            value = 0.0
                            for i in T.serial(width):
                                value += T.cast(p04_dy[row, i], 'float32') * T.cast(T.cast(
                                    p02_params[last * fields + field * width * width + i * width + j], dtype), 'float32')
                            dh = T.cast(T.cast(value, dtype), 'float32')
                            pre = T.cast(p03_pre[row, j], 'float32')
                            sigmoid = 1.0 / (1.0 + T.exp(-pre))
                            delta[j] = T.cast(dh * sigmoid * (1.0 + pre * (1.0 - sigmoid)),
                                              dtype)
                            p05_delta[row, j] = delta[j]
                        for j in T.serial(14):
                            value = T.alloc_var('float32')
                            value = 0.0
                            for i in T.serial(width):
                                value += T.cast(delta[i], 'float32') * T.cast(T.cast(
                                    p02_params[first * fields + field * width * 14 + i * 14 + j], dtype), 'float32')
                            p06_features[row, j] = T.cast(value, dtype)
                            if j == 12:
                                p07_dquantity[row, 0] = T.if_then_else(
                                    p00_meta[row, 1] == 0 and p01_quantity[row, 0] >= -4.0
                                    and p01_quantity[row, 0] <= 4.0,
                                    T.cast(T.cast(value, dtype), 'float32'), 0.0)
                            if j == 13:
                                p07_dquantity[row, 1] = T.if_then_else(p00_meta[row, 1] == 0,
                                    T.cast(T.cast(value, dtype), 'float32') / 4.0, 0.0)
                    else:
                        for j in T.serial(width):
                            p05_delta[row, j] = T.cast(p01_quantity[row, 0], dtype)
                        for j in T.serial(14):
                            p06_features[row, j] = T.cast(p01_quantity[row, 0], dtype)
                        p07_dquantity[row, 0] = 0.0
                        p07_dquantity[row, 1] = 0.0
    return _compile(kernel)


@lru_cache(maxsize=128)
def _backward_parameters_kernel(rows: int, fields: int, width: int, buckets: int,
                                dtype: str) -> Kernel:
    bucket, boundaries, first, first_bias, last, last_bias, parameters = _layout(width, buckets)

    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_meta: T.Tensor((rows, 3), 'int64'),  # type: ignore[valid-type]
               p01_offsets: T.Tensor((fields, 2), 'int32'),  # type: ignore[valid-type]
               p02_indices: T.Tensor((rows,), 'int32'),  # type: ignore[valid-type]
               p03_features: T.Tensor((rows, 14), dtype),  # type: ignore[valid-type]
               p04_hidden: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p05_delta: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p06_dfeatures: T.Tensor((rows, 14), dtype),  # type: ignore[valid-type]
               p07_dy: T.Tensor((rows, width), dtype),  # type: ignore[valid-type]
               p08_dparams: T.Tensor((fields * parameters,), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(fields, threads=128) as field:
            for parameter in T.Parallel(parameters):
                value = T.alloc_var('float32')
                value = 0.0
                destination = T.alloc_var('int32')
                destination = 0
                if parameter < bucket:
                    destination = field * 12 + parameter
                elif parameter < boundaries:
                    destination = bucket * fields + field * buckets * 8 + parameter - bucket
                elif parameter < first:
                    destination = boundaries * fields + field * 22 + parameter - boundaries
                elif parameter < first_bias:
                    destination = first * fields + field * width * 14 + parameter - first
                elif parameter < last:
                    destination = first_bias * fields + field * width + parameter - first_bias
                elif parameter < last_bias:
                    destination = last * fields + field * width * width + parameter - last
                else:
                    destination = last_bias * fields + field * width + parameter - last_bias
                for local in T.serial(p01_offsets[field, 1]):
                    row = p01_offsets[field, 0] + local
                    if parameter < bucket:
                        if p00_meta[row, 1] == parameter // 4:
                            value += T.cast(p06_dfeatures[row, parameter % 4], 'float32')
                    elif parameter < boundaries:
                        if p00_meta[row, 1] == 0 and p02_indices[row] == (parameter - bucket) // 8:
                            value += T.cast(p06_dfeatures[row, 4 + (parameter - bucket) % 8],
                                            'float32')
                    elif parameter < first:
                        value += 0.0
                    elif parameter < first_bias:
                        value += T.cast(p05_delta[row, (parameter - first) // 14], 'float32') * (
                            T.cast(p03_features[row, (parameter - first) % 14], 'float32'))
                    elif parameter < last:
                        value += T.cast(p05_delta[row, parameter - first_bias], 'float32')
                    elif parameter < last_bias:
                        value += T.cast(p07_dy[row, (parameter - last) // width], 'float32') * (
                            T.cast(p04_hidden[row, (parameter - last) % width], 'float32'))
                    else:
                        value += T.cast(p07_dy[row, parameter - last_bias], 'float32')
                if parameter >= first:
                    value = T.cast(T.cast(value, dtype), 'float32')
                p08_dparams[destination] = value
    return _compile(kernel)


@torch.library.custom_op('autospire::number_ragged_forward', mutates_args=())
def _forward(meta: Tensor, quantity: Tensor, parameters: Tensor, offsets: Tensor,
             width: int, buckets: int, discrete: bool, bf16: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    dtype = torch.bfloat16 if bf16 else torch.float32
    rows, fields = len(meta), len(parameters) // _layout(width, buckets)[-1]
    output = quantity.new_empty((rows, width), dtype=dtype)
    features = quantity.new_empty((rows, 14), dtype=dtype)
    pre = torch.empty_like(output)
    hidden = torch.empty_like(output)
    indices = meta.new_empty((rows,), dtype=torch.int32)
    _forward_kernel(rows, fields, width, buckets, discrete, str(dtype).removeprefix('torch.'))(
        meta, quantity, parameters, output, features, pre, hidden, indices)
    return output, features, pre, hidden, indices


@_forward.register_fake
def _forward_fake(meta: Tensor, quantity: Tensor, parameters: Tensor, offsets: Tensor,
                  width: int, buckets: int, discrete: bool, bf16: bool) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    dtype = torch.bfloat16 if bf16 else torch.float32
    rows = len(meta)
    return (quantity.new_empty((rows, width), dtype=dtype),
            quantity.new_empty((rows, 14), dtype=dtype),
            quantity.new_empty((rows, width), dtype=dtype),
            quantity.new_empty((rows, width), dtype=dtype),
            meta.new_empty((rows,), dtype=torch.int32))


@torch.library.custom_op('autospire::number_ragged_backward', mutates_args=())
def _backward_kernel(meta: Tensor, quantity: Tensor, parameters: Tensor, offsets: Tensor,
                     features: Tensor, pre: Tensor, hidden: Tensor, indices: Tensor,
                     dy: Tensor, width: int, buckets: int) -> tuple[Tensor, Tensor]:
    rows, fields = len(meta), len(parameters) // _layout(width, buckets)[-1]
    delta = torch.empty_like(pre)
    dfeatures = torch.empty_like(features)
    dquantity = torch.empty_like(quantity)
    dparameters = torch.empty_like(parameters)
    dtype = str(dy.dtype).removeprefix('torch.')
    _backward_rows_kernel(rows, fields, width, buckets, dtype)(
        meta, quantity, parameters, pre, dy.contiguous(), delta, dfeatures, dquantity)
    _backward_parameters_kernel(rows, fields, width, buckets, dtype)(
        meta, offsets, indices, features, hidden, delta, dfeatures, dy.contiguous(), dparameters)
    return dquantity, dparameters


@_backward_kernel.register_fake
def _backward_fake(meta: Tensor, quantity: Tensor, parameters: Tensor, offsets: Tensor,
                   features: Tensor, pre: Tensor, hidden: Tensor, indices: Tensor,
                   dy: Tensor, width: int, buckets: int) -> tuple[Tensor, Tensor]:
    return torch.empty_like(quantity), torch.empty_like(parameters)


def _setup_context(ctx: _Context,
                   inputs: tuple[Tensor, Tensor, Tensor, Tensor, int, int, bool, bool],
                   output: tuple[Tensor, Tensor, Tensor, Tensor, Tensor]) -> None:
    meta, quantity, parameters, offsets, ctx.width, ctx.buckets, ctx.discrete, _ = inputs
    ctx.save_for_backward(meta, quantity, parameters, offsets, *output[1:])
    ctx.mark_non_differentiable(*output[1:])


def _backward(ctx: _Context, dy: Tensor, dfeatures: Tensor | None, dpre: Tensor | None,
              dhidden: Tensor | None, dindices: Tensor | None) -> tuple[None, Tensor, Tensor, None,
                                                         None, None, None, None]:
    meta, quantity, parameters, offsets, features, pre, hidden, indices = ctx.saved_tensors
    dq, dp = _backward_kernel(meta, quantity, parameters, offsets, features, pre, hidden,
                              indices, dy, ctx.width, ctx.buckets)
    return None, dq, dp, None, None, None, None, None


_forward.register_autograd(_backward, setup_context=_setup_context)


def project_fields(requests: Sequence[NumberRequest]) -> tuple[Tensor, ...]:
    """Pack only row metadata; learned weights remain in their shared bank."""
    ensure_field_storage([source for source, _ in requests])
    order = sorted(range(len(requests)), key=lambda index: field_binding(requests[index][0]).row)
    selected = [requests[index] for index in order]
    module = selected[0][0]
    bank = field_binding(module).bank
    if any(field_binding(source).bank is not bank for source, _ in selected):
        raise ValueError('fused numeric group must share a field bank')
    device = module.buckets.weight.device
    first = module.projection[0]
    assert isinstance(first, nn.Linear)
    width = first.out_features
    buckets = module.buckets.num_embeddings
    lengths = [len(packed.status) for _, packed in selected]
    rows = sum(lengths)
    row_capacity = _bucket(rows)
    field_capacity = bank.capacity
    packed_device = selected[0][1].status.device
    metadata: list[Tensor] = []
    quantities: list[Tensor] = []
    offsets = [(0, 0)] * field_capacity
    start = 0
    for (source, packed), count in zip(selected, lengths, strict=True):
        field = field_binding(source).row
        status = packed.status.to(packed_device)
        values = packed.values if isinstance(packed, NumberFeatures) else torch.zeros_like(
            packed.status)
        metadata.append(torch.stack((torch.full_like(status, field), status,
                                     values.to(packed_device)), -1))
        quantities.append(packed.quantity.to(packed_device))
        previous_start, previous_count = offsets[field]
        offsets[field] = (previous_start if previous_count else start, previous_count + count)
        start += count
    meta = torch.cat(metadata)
    quantity = torch.cat(quantities)
    if rows < row_capacity:
        meta = torch.cat((meta, meta.new_full((row_capacity - rows, 3), -1)))
        quantity = torch.cat((quantity, quantity.new_zeros((row_capacity - rows, 2))))
    parameters = bank.active_values([source for source, _ in selected])
    offsets_tensor = torch.tensor(offsets, dtype=torch.int32, device=device)
    bf16 = torch.is_autocast_enabled('mps') and torch.get_autocast_dtype('mps') == torch.bfloat16
    output = _forward(meta.to(device), quantity.to(device), parameters, offsets_tensor,
                      width, buckets, module.discrete_max is not None, bf16)[0]
    pieces = dict(zip(order, output[:rows].split(lengths), strict=True))
    return tuple(pieces[index] for index in range(len(requests)))

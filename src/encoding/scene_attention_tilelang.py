"""Online-softmax Scene attention and race-free tiled VJP for Apple Metal.

Each forward program owns sixteen query rows. Backward programs own either
query rows (dQ) or key rows (dK/dV); no atomics or quadratic global workspaces
are used. Heads up to 64 channels fit the 32 KiB threadgroup budget. Matrix
operands retain the input dtype, with FP32 softmax and accumulation.
"""

from collections.abc import Callable
from functools import lru_cache

import tilelang.language as T  # type: ignore[import-untyped]
import torch
from torch import Tensor

from encoding.tilelang_metal import compile_metal

Kernel = Callable[..., object]
_Q = 16
_K = 16


@lru_cache(maxsize=32)
def _forward(width: int, dtype: str) -> Kernel:
    batch, length = T.dynamic('batch'), T.dynamic('length')
    padded = ((width + 15) // 16) * 16
    scale = width ** -0.5

    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(q: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               k: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               v: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               valid: T.Tensor((batch, length), 'bool'),  # type: ignore[valid-type]
               out: T.Tensor((batch, length, width), 'float32'),  # type: ignore[valid-type]
               statistics: T.Tensor((batch, length, 2), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, T.ceildiv(length, _Q), threads=128) as (bh, qi):
            T.import_source('inline float scene_row_max(float x) { return simd_max(x); }\n'
                            'inline float scene_row_sum(float x) { return simd_sum(x); }\n')
            tx = T.get_thread_binding()
            qs = T.alloc_shared((_Q, padded), dtype)
            ks = T.alloc_shared((_K, padded), dtype)
            vs = T.alloc_shared((_K, padded), dtype)
            scores = T.alloc_fragment((_Q, _K), 'float32')
            ss = T.alloc_shared((_Q, _K), 'float32')
            prob = T.alloc_shared((_Q, _K), dtype)
            acc = T.alloc_fragment((_Q, padded), 'float32')
            accum = T.alloc_shared((_Q, padded), 'float32')
            contribution = T.alloc_shared((_Q, padded), 'float32')
            maximum = T.alloc_shared((_Q,), 'float32')
            denominator = T.alloc_shared((_Q,), 'float32')
            rescale = T.alloc_shared((_Q,), 'float32')
            for i, d in T.Parallel(_Q, padded):
                qs[i, d] = T.if_then_else(qi * _Q + i < length and d < width,
                                         q[bh, qi * _Q + i, d].astype('float32'), 0.0)
                accum[i, d] = 0.0
            for i in T.Parallel(_Q):
                maximum[i] = -3.4028234663852886e38
                denominator[i] = 0.0
            for block in T.serial(T.ceildiv(length, _K)):
                for j, d in T.Parallel(_K, padded):
                    ks[j, d] = T.if_then_else(block * _K + j < length and d < width,
                                             k[bh, block * _K + j, d].astype('float32'), 0.0)
                    vs[j, d] = T.if_then_else(block * _K + j < length and d < width,
                                             v[bh, block * _K + j, d].astype('float32'), 0.0)
                T.sync_threads()
                T.gemm(qs, ks, scores, transpose_B=True, clear_accum=True)
                T.sync_threads()
                T.copy(scores, ss)
                T.sync_threads()
                # Materialize FP32 scaling before max/subtraction: Metal FMA
                # contraction otherwise changes cancellation for huge scores.
                for i, j in T.Parallel(_Q, _K):
                    ss[i, j] *= scale
                T.sync_threads()
                # Every row is owned by a complete SIMD group. The sixteen
                # inactive key lanes still participate with neutral values.
                for row_round in T.serial(4):
                    row = tx // 32 + row_round * 4
                    lane = tx % 32
                    value = T.alloc_var('float32')
                    rowmax = T.alloc_var('float32')
                    newmax = T.alloc_var('float32')
                    alpha = T.alloc_var('float32')
                    total = T.alloc_var('float32')
                    probability = T.alloc_var('float32')
                    value = -3.4028234663852886e38
                    if lane < _K:
                        if block * _K + lane < length:
                            if valid[bh, block * _K + lane]:
                                value = ss[row, lane]
                    rowmax = T.call_extern('float32', 'scene_row_max', value)
                    newmax = T.max(maximum[row], rowmax)
                    alpha = T.exp(maximum[row] - newmax)
                    probability = 0.0
                    if lane < _K:
                        if qi * _Q + row < length and block * _K + lane < length:
                            if valid[bh, qi * _Q + row] and valid[bh, block * _K + lane]:
                                probability = T.exp(ss[row, lane] - newmax)
                        prob[row, lane] = probability
                    total = T.call_extern('float32', 'scene_row_sum', probability)
                    if lane == 0:
                        rescale[row] = alpha
                        denominator[row] = denominator[row] * alpha + total
                        maximum[row] = newmax
                T.sync_threads()
                for i, d in T.Parallel(_Q, padded):
                    accum[i, d] *= rescale[i]
                T.gemm(prob, vs, acc, clear_accum=True)
                T.sync_threads()
                T.copy(acc, contribution)
                T.sync_threads()
                for i, d in T.Parallel(_Q, padded):
                    accum[i, d] += contribution[i, d]
                T.sync_threads()
            for i, d in T.Parallel(_Q, width):
                if qi * _Q + i < length:
                    out[bh, qi * _Q + i, d] = accum[i, d] / T.max(denominator[i], 1.0e-30)
            for i in T.Parallel(_Q):
                if qi * _Q + i < length:
                    # Keep these separately: max + log(sum) loses log(sum)
                    # when the finite max has a huge absolute magnitude.
                    statistics[bh, qi * _Q + i, 0] = maximum[i]
                    statistics[bh, qi * _Q + i, 1] = denominator[i]
    # Each row reduction uses a complete SIMD group. Keep explicit whole-group
    # phase barriers around the lane-predicated stores and GEMM operands;
    # automatic insertion can put a barrier inside a divergent region.
    # Global accesses already have explicit source predicates. The duplicate
    # safe-memory pass emits invalid half literals for predicated BF16 loads.
    return compile_metal(kernel, pass_configs={'tirx.disable_vectorize': True,
                                               'tl.disable_thread_storage_sync': True,
                                               'tl.disable_safe_memory_legalize': True})


@lru_cache(maxsize=64)
def _backward(width: int, dtype: str) -> Kernel:
    batch, length = T.dynamic('batch'), T.dynamic('length')
    padded = ((width + 15) // 16) * 16
    scale = width ** -0.5

    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(q: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               k: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               v: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               valid: T.Tensor((batch, length), 'bool'),  # type: ignore[valid-type]
               out: T.Tensor((batch, length, width), 'float32'),  # type: ignore[valid-type]
               statistics: T.Tensor((batch, length, 2), 'float32'),  # type: ignore[valid-type]
               dy: T.Tensor((batch, length, width), 'float32'),  # type: ignore[valid-type]
               first: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               second: T.Tensor((batch, length, width), dtype),  # type: ignore[valid-type]
               third: T.Tensor((batch, length, width), dtype)) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, T.ceildiv(length, _Q) * 2, threads=128) as (bh, program):
            owner = T.alloc_var('int32')
            key_mode = T.alloc_var('bool')
            owner = program
            key_mode = program >= T.ceildiv(length, _Q)
            if key_mode:
                owner = program - T.ceildiv(length, _Q)
            qs = T.alloc_shared((_Q, padded), dtype)
            ks = T.alloc_shared((_K, padded), dtype)
            vs = T.alloc_shared((_K, padded), dtype)
            dos = T.alloc_shared((_Q, padded), dtype)
            os = T.alloc_shared((_Q, padded), 'float32')
            ls = T.alloc_shared((_Q, 2), 'float32')
            delta_rows = T.alloc_shared((_Q,), 'float32')
            scores = T.alloc_fragment((_Q, _K), 'float32')
            dp = T.alloc_fragment((_Q, _K), 'float32')
            ss = T.alloc_shared((_Q, _K), 'float32')
            dps = T.alloc_shared((_Q, _K), 'float32')
            prob = T.alloc_shared((_Q, _K), dtype)
            ds = T.alloc_shared((_Q, _K), dtype)
            acc = T.alloc_fragment((_Q, padded), 'float32')
            acc2 = T.alloc_fragment((_Q, padded), 'float32')
            results = T.alloc_shared((_Q, padded), 'float32')
            results2 = T.alloc_shared((_Q, padded), 'float32')
            T.clear(acc)
            if key_mode:
                T.clear(acc2)
            # Each program owns one gradient tile; keep its fixed operands
            # resident throughout the opposite-axis sweep (FlashAttention VJP).
            if not key_mode:
                for i, d in T.Parallel(_Q, padded):
                    qs[i, d] = T.if_then_else(owner * _Q + i < length and d < width,
                                             q[bh, owner * _Q + i, d].astype('float32'), 0.0)
                    dos[i, d] = T.if_then_else(owner * _Q + i < length and d < width,
                                              dy[bh, owner * _Q + i, d], 0.0)
                    os[i, d] = T.if_then_else(owner * _Q + i < length and d < width,
                                             out[bh, owner * _Q + i, d], 0.0)
                for i, column in T.Parallel(_Q, 2):
                    ls[i, column] = T.if_then_else(owner * _Q + i < length,
                                                  statistics[bh, owner * _Q + i, column], 0.0)
            else:
                for j, d in T.Parallel(_K, padded):
                    ks[j, d] = T.if_then_else(owner * _K + j < length and d < width,
                                             k[bh, owner * _K + j, d].astype('float32'), 0.0)
                    vs[j, d] = T.if_then_else(owner * _K + j < length and d < width,
                                             v[bh, owner * _K + j, d].astype('float32'), 0.0)
            T.sync_threads()
            if not key_mode:
                for i in T.Parallel(_Q):
                    total_delta = T.alloc_var('float32')
                    total_delta = 0.0
                    for d in T.serial(width):
                        total_delta += os[i, d] * dos[i, d]
                    delta_rows[i] = total_delta
            T.sync_threads()
            for block in T.serial(T.ceildiv(length, _K)):
                qi = T.alloc_var('int32')
                ki = T.alloc_var('int32')
                if key_mode:
                    qi = block
                    ki = owner
                else:
                    qi = owner
                    ki = block
                if key_mode:
                    for i, d in T.Parallel(_Q, padded):
                        qs[i, d] = T.if_then_else(qi * _Q + i < length and d < width,
                                                 q[bh, qi * _Q + i, d].astype('float32'), 0.0)
                        dos[i, d] = T.if_then_else(qi * _Q + i < length and d < width,
                                                  dy[bh, qi * _Q + i, d], 0.0)
                        os[i, d] = T.if_then_else(qi * _Q + i < length and d < width,
                                                 out[bh, qi * _Q + i, d], 0.0)
                    for i, column in T.Parallel(_Q, 2):
                        ls[i, column] = T.if_then_else(qi * _Q + i < length,
                                                      statistics[bh, qi * _Q + i, column], 0.0)
                else:
                    for j, d in T.Parallel(_K, padded):
                        ks[j, d] = T.if_then_else(ki * _K + j < length and d < width,
                                                 k[bh, ki * _K + j, d].astype('float32'), 0.0)
                        vs[j, d] = T.if_then_else(ki * _K + j < length and d < width,
                                                 v[bh, ki * _K + j, d].astype('float32'), 0.0)
                T.sync_threads()
                T.gemm(qs, ks, scores, transpose_B=True, clear_accum=True)
                T.gemm(dos, vs, dp, transpose_B=True, clear_accum=True)
                T.sync_threads()
                T.copy(scores, ss)
                T.copy(dp, dps)
                T.sync_threads()
                # Materialize FP32 scaling before max/subtraction: Metal FMA
                # contraction otherwise changes cancellation for huge scores.
                for i, j in T.Parallel(_Q, _K):
                    ss[i, j] *= scale
                T.sync_threads()
                for i in T.Parallel(_Q):
                    delta = T.alloc_var('float32')
                    probability = T.alloc_var('float32')
                    delta = 0.0
                    if key_mode:
                        for d in T.serial(width):
                            delta += os[i, d] * dos[i, d]
                    else:
                        delta = delta_rows[i]
                    for j in T.serial(_K):
                        probability = 0.0
                        if qi * _Q + i < length and ki * _K + j < length:
                            if valid[bh, qi * _Q + i] and valid[bh, ki * _K + j]:
                                probability = T.exp(ss[i, j] - ls[i, 0]) / T.max(ls[i, 1], 1.0e-30)
                        prob[i, j] = probability
                        ds[i, j] = probability * (dps[i, j] - delta) * scale
                T.sync_threads()
                if key_mode:
                    T.gemm(ds, qs, acc, transpose_A=True)
                    T.gemm(prob, dos, acc2, transpose_A=True)
                else:
                    T.gemm(ds, ks, acc)
                T.sync_threads()
            T.copy(acc, results)
            if key_mode:
                T.copy(acc2, results2)
            T.sync_threads()
            for i, d in T.Parallel(_Q, width):
                if owner * _Q + i < length:
                    if key_mode:
                        second[bh, owner * _Q + i, d] = results[i, d]
                        third[bh, owner * _Q + i, d] = results2[i, d]
                    else:
                        first[bh, owner * _Q + i, d] = results[i, d]
    # Row reductions run on sixteen threads. Automatic barrier insertion can
    # place a threadgroup barrier inside that divergent region; all phase
    # transitions above therefore use explicit whole-threadgroup barriers.
    # Global accesses already have explicit source predicates. The duplicate
    # safe-memory pass emits invalid half literals for predicated BF16 loads.
    return compile_metal(kernel, pass_configs={'tirx.disable_vectorize': True,
                                               'tl.disable_thread_storage_sync': True,
                                               'tl.disable_safe_memory_legalize': True})


def forward(q: Tensor, k: Tensor, v: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    output = q.new_empty(q.shape, dtype=torch.float32)
    statistics = q.new_empty((*q.shape[:-1], 2), dtype=torch.float32)
    _forward(q.shape[-1], str(q.dtype).removeprefix('torch.'))(q, k, v, valid, output, statistics)
    return output, statistics


def backward(q: Tensor, k: Tensor, v: Tensor, valid: Tensor, output: Tensor,
             statistics: Tensor, dy: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    dq, dk, dv = (x.new_empty(x.shape) for x in (q, k, v))
    dy = dy.float().contiguous()
    dtype = str(q.dtype).removeprefix('torch.')
    _backward(q.shape[-1], dtype)(q, k, v, valid, output, statistics, dy, dq, dk, dv)
    return dq, dk, dv

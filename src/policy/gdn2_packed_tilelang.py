"""Segmented WY kernels: contiguous tokens, runtime chunk table, isolated states.

The local WY algebra and analytic VJP are shared with the dense implementation.
No segment lengths are read by Python and no padded batch is reconstructed.
Only chunk boundary matrices are retained for backward (two per descriptor).
"""

from functools import lru_cache
from typing import Callable

import tilelang.language as T  # type: ignore[import-untyped]
import torch
import torch.nn.functional as F
from torch import Tensor

from policy.gdn2_layout import tile_dimensions
from policy.gdn2_tilelang import (
    Kernel,
    _compile,
    _derived,
    _derived_keys,
    _gradient,
    _inverse,
    _LayoutLibrary,
    _mm,
    _prefix,
    _scores,
)


@lru_cache(maxsize=64)
def _state_scan(bh: int, n: int, c: int, k: int, v: int, sequences: int) -> Kernel:
    # Shared memory scales with K, never with the logical chunk length C.
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_w: T.Tensor((bh, n, c, k), 'float32'),  # type: ignore[valid-type]
               p01_v: T.Tensor((bh, n, c, v), 'float32'),  # type: ignore[valid-type]
               p02_z: T.Tensor((bh, n, c, k), 'float32'),  # type: ignore[valid-type]
               p03_g: T.Tensor((bh, n, c, k), 'float32'),  # type: ignore[valid-type]
               p04_initial: T.Tensor((sequences, bh, k, v), 'float32'),  # type: ignore[valid-type]
               p05_r: T.Tensor((bh, n, c, v), 'float32'),  # type: ignore[valid-type]
               p06_s: T.Tensor((bh, n, 2, k, v), 'float32'),  # type: ignore[valid-type]
               p07_desc: T.Tensor((n, 3), 'int32'),  # type: ignore[valid-type]
               p08_final: T.Tensor((sequences, bh, k, v), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(sequences, bh, v // 16, threads=128) as (segment, head, vi):
            state = T.alloc_shared((k, 16), 'float32')
            next_state = T.alloc_shared((k, 16), 'float32')
            left = T.alloc_shared((16, 16), 'float32')
            right = T.alloc_shared((16, 16), 'float32')
            residual = T.alloc_shared((16, 16), 'float32')
            product = T.alloc_fragment((16, 16), 'float32')
            product_shared = T.alloc_shared((16, 16), 'float32')
            previous = T.alloc_var('int32')
            previous = -1
            for block in T.serial(n):
                if p07_desc[block, 0] == segment:
                    if previous != segment:
                        for i, j in T.Parallel(k, 16):
                            state[i, j] = p04_initial[segment, head, i, vi * 16 + j]
                        T.sync_threads()
                    previous = segment
                    for i, j in T.Parallel(k, 16):
                        p06_s[head, block, 0, i, vi * 16 + j] = state[i, j]
                    for i, j in T.Parallel(k, 16):
                        next_state[i, j] = T.exp(p03_g[head, block, c - 1, i]) * state[i, j]
                    for ci in T.serial(c // 16):
                        for ki in T.serial(k // 16):
                            for i, j in T.Parallel(16, 16):
                                left[i, j] = p00_w[head, block, ci * 16 + i, ki * 16 + j]
                                right[i, j] = state[ki * 16 + i, j]
                            T.sync_threads()
                            if ki == 0:
                                T.gemm(left, right, product, clear_accum=True)
                            else:
                                T.gemm(left, right, product)
                            T.sync_threads()
                        T.copy(product, product_shared)
                        T.sync_threads()
                        for i, j in T.Parallel(16, 16):
                            residual[i, j] = p01_v[head, block, ci * 16 + i, vi * 16 + j] - product_shared[i, j]
                            p05_r[head, block, ci * 16 + i, vi * 16 + j] = residual[i, j]
                        for ki in T.serial(k // 16):
                            for i, j in T.Parallel(16, 16):
                                left[i, j] = p02_z[head, block, ci * 16 + i, ki * 16 + j]
                            T.sync_threads()
                            T.gemm(left, residual, product, transpose_A=True, clear_accum=True)
                            T.sync_threads()
                            T.copy(product, product_shared)
                            T.sync_threads()
                            for i, j in T.Parallel(16, 16):
                                next_state[ki * 16 + i, j] += product_shared[i, j]
                    T.sync_threads()
                    T.copy(next_state, state)
                    T.sync_threads()
                    for i, j in T.Parallel(k, 16):
                        p06_s[head, block, 1, i, vi * 16 + j] = state[i, j]
                        p08_final[segment, head, i, vi * 16 + j] = state[i, j]
    return _compile(kernel)



@lru_cache(maxsize=64)
def _reverse_scan(bh: int, n: int, k: int, v: int, sequences: int) -> Kernel:
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_f: T.Tensor((bh, n, k, k), 'float32'),  # type: ignore[valid-type]
               p01_j: T.Tensor((bh, n, k, v), 'float32'),  # type: ignore[valid-type]
               p02_last: T.Tensor((sequences, bh, k, v), 'float32'),  # type: ignore[valid-type]
               p03_adj: T.Tensor((bh, n, 2, k, v), 'float32'),  # type: ignore[valid-type]
               p04_desc: T.Tensor((n, 3), 'int32'),  # type: ignore[valid-type]
               p05_initial: T.Tensor((sequences, bh, k, v), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(sequences, bh, v // 16, threads=128) as (segment, head, vi):
            state = T.alloc_shared((k, 16), 'float32')
            next_state = T.alloc_shared((k, 16), 'float32')
            f = T.alloc_shared((16, 16), 'float32')
            state_tile = T.alloc_shared((16, 16), 'float32')
            update = T.alloc_fragment((16, 16), 'float32')
            update_shared = T.alloc_shared((16, 16), 'float32')
            previous = T.alloc_var('int32')
            previous = -1
            for index in T.serial(n):
                block = n - index - 1
                if p04_desc[block, 0] == segment:
                    if previous != segment:
                        for i, j in T.Parallel(k, 16):
                            state[i, j] = p02_last[segment, head, i, vi * 16 + j]
                        T.sync_threads()
                    previous = segment
                    for i, j in T.Parallel(k, 16):
                        p03_adj[head, block, 1, i, vi * 16 + j] = state[i, j]
                    for ko in T.serial(k // 16):
                        for ki in T.serial(k // 16):
                            for i, j in T.Parallel(16, 16):
                                f[i, j] = p00_f[head, block, ki * 16 + i, ko * 16 + j]
                                state_tile[i, j] = state[ki * 16 + i, j]
                            if ki == 0:
                                T.sync_threads()
                                T.gemm(f, state_tile, update, transpose_A=True, clear_accum=True)
                                T.sync_threads()
                            else:
                                T.sync_threads()
                                T.gemm(f, state_tile, update, transpose_A=True)
                                T.sync_threads()
                        T.sync_threads()
                        T.copy(update, update_shared)
                        T.sync_threads()
                        for i, j in T.Parallel(16, 16):
                            next_state[ko * 16 + i, j] = update_shared[i, j] + p01_j[head, block, ko * 16 + i, vi * 16 + j]
                    T.sync_threads()
                    T.copy(next_state, state)
                    T.sync_threads()
                    for i, j in T.Parallel(k, 16):
                        p03_adj[head, block, 0, i, vi * 16 + j] = state[i, j]
                        p05_initial[segment, head, i, vi * 16 + j] = state[i, j]
    return _compile(kernel)


@lru_cache(maxsize=2)
def _layout_library(dtype: str) -> _LayoutLibrary:
    scalar = 'bfloat' if dtype == 'bfloat16' else 'float'
    source = r'''
#include <metal_stdlib>
using namespace metal;
kernel void pack(device const SCALAR* x, device const int* desc,
                 device float* out, constant uint& heads, constant uint& dimension,
                 constant uint& chunks, constant uint& tile,
                 constant uint& physical_dimension,
                 uint index [[thread_position_in_grid]]) {
    const uint channel = index % physical_dimension;
    const uint local = index / physical_dimension % tile;
    const uint block = index / physical_dimension / tile % chunks;
    const uint head = index / physical_dimension / tile / chunks;
    float value = 0.0f;
    if (desc[block * 3] >= 0 && local < uint(desc[block * 3 + 2]) && channel < dimension) {
        const uint token = uint(desc[block * 3 + 1]) + local;
        value = float(x[(token * heads + head) * dimension + channel]);
    }
    out[index] = value;
}
kernel void unpack(device const float* x, device const int* desc,
                   device float* out, constant uint& heads, constant uint& dimension,
                   constant uint& chunks, constant uint& tile,
                   constant uint& physical_dimension,
                   uint index [[thread_position_in_grid]]) {
    const uint channel = index % dimension;
    const uint local = index / dimension % tile;
    const uint block = index / dimension / tile % chunks;
    const uint head = index / dimension / tile / chunks;
    if (desc[block * 3] >= 0 && local < uint(desc[block * 3 + 2])) {
        const uint token = uint(desc[block * 3 + 1]) + local;
        const uint row = (head * chunks + block) * tile + local;
        out[(token * heads + head) * dimension + channel] = x[row * physical_dimension + channel];
    }
}
'''.replace('SCALAR', scalar)
    compile_shader: Callable[[str], _LayoutLibrary] = torch.mps.compile_shader
    return compile_shader(source)


def _pack(x: Tensor, descriptors: Tensor, tile: int, dimension: int) -> Tensor:
    _, _, h, d = x.shape
    n = descriptors.shape[0]
    out = x.new_empty((h, n, tile, dimension), dtype=torch.float32)
    dtype = str(x.dtype).removeprefix('torch.')
    _layout_library(dtype).pack(x.contiguous(), descriptors, out, h, d, n, tile, dimension,
                                threads=out.numel(), group_size=256)
    return out


def _unpack(x: Tensor, shape: torch.Size, descriptors: Tensor) -> Tensor:
    _, _, h, d = shape
    _, n, c, physical = x.shape
    out = x.new_zeros(shape)
    _layout_library('float32').unpack(x.contiguous(), descriptors, out, h, d, n, c, physical,
                                     threads=h * n * c * d, group_size=256)
    return out


def forward(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
            write: Tensor, initial: Tensor, descriptors: Tensor, valid_sequences: Tensor,
            scale: float, chunk: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run WY blocks in parallel, then scan each runtime segment independently."""
    _, t, h, dk = q.shape
    dv, n, sequences = v.shape[-1], descriptors.shape[0], initial.shape[0]
    _, c, kp, vp = tile_dimensions(t, dk, dv, chunk)
    bn = h * n
    pq, pk, pv, pd, pe, pw = (
        _pack(x, descriptors, c, dim) for x, dim in
        ((q, kp), (k, kp), (v, vp), (decay, kp), (erase, kp), (write, vp)))
    g = torch.empty_like(pq)
    a = q.new_empty((h, n, c, c), dtype=torch.float32)
    m, lower = torch.empty_like(a), torch.empty_like(a)
    r = torch.zeros_like(pv)
    s = q.new_zeros((h, n, 2, kp, vp), dtype=torch.float32)
    _prefix(bn, c, kp)(pd.reshape(bn, c, kp), g.reshape(bn, c, kp))
    del pd
    _scores(bn, c, kp)(*(x.reshape(bn, *x.shape[-2:]) for x in (pq, pk, pe, g, lower, m)))
    _inverse(bn, c)(lower.reshape(bn, c, c), a.reshape(bn, c, c))
    del lower
    qg, u, z, val = _derived(pq, pk, pv, pe, pw, g)
    del pq, pk, pv, pe, pw
    wy, vv = _mm(a, u), _mm(a, val)
    del u, val
    initial_pad = F.pad(initial, (0, vp - dv, 0, kp - dk)).contiguous()
    final = initial_pad * valid_sequences[:, None, None, None]
    if kp <= 128:
        _state_scan(h, n, c, kp, vp, sequences)(wy, vv, z, g, initial_pad, r, s,
                                               descriptors, final)
    else:
        # As in the dense implementation, large key tiles use a fixed host
        # chunk schedule to stay below the device's shared-memory limit. The
        # segment selection and all matrices stay on MPS; no lengths are read.
        for block in range(n):
            segment = descriptors[block, :1].long().clamp_min(0)
            incoming = final.index_select(0, segment)[0]
            residual = vv[:, block] - _mm(wy[:, block], incoming)
            outgoing = g[:, block, -1].exp().unsqueeze(-1) * incoming + _mm(
                z[:, block], residual, ta=True)
            outgoing = torch.where(descriptors[block, 0] >= 0, outgoing, incoming)
            r[:, block].copy_(residual)
            s[:, block, 0].copy_(incoming)
            s[:, block, 1].copy_(outgoing)
            final.index_copy_(0, segment, outgoing[None])
    del wy, vv, z, initial_pad
    output = (_mm(qg, s[:, :, 0].contiguous()) + _mm(m, r)) * scale
    return (_unpack(output, v.shape, descriptors), final[:, :, :dk, :dv].contiguous(),
            g, a, m, r, s)


def backward(q: Tensor, k: Tensor, v: Tensor, erase: Tensor, write: Tensor,
             descriptors: Tensor, valid_sequences: Tensor, g: Tensor, a: Tensor, m: Tensor,
             r: Tensor, s: Tensor, dy: Tensor, dfinal: Tensor, scale: float,
             chunk: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Analytic WY VJP with segment resets in the reverse boundary scan."""
    _, _, h, dk = q.shape
    dv, sequences = v.shape[-1], dfinal.shape[0]
    _, n, c, kp = g.shape
    vp, bn = r.shape[-1], h * n
    pq, pk, pv, pe, pw, po = (
        _pack(x, descriptors, c, dim) for x, dim in
        ((q, kp), (k, kp), (v, vp), (erase, kp), (write, vp), (dy, vp)))
    po = po * scale
    qg, u, z = _derived_keys(pq, pk, pe, g)
    wy = _mm(a, u)
    mr = _mm(m, po, ta=True)
    local = _mm(qg, po, ta=True) - _mm(wy, mr, ta=True)
    f = -_mm(z, wy, ta=True)
    diagonal = torch.arange(kp, device=q.device)
    f[:, :, diagonal, diagonal] += g[:, :, -1].exp()
    last = F.pad(dfinal, (0, vp - dv, 0, kp - dk)).contiguous()
    dinitial = last * valid_sequences[:, None, None, None]
    adj = torch.zeros_like(s)
    if kp <= 128:
        _reverse_scan(h, n, kp, vp, sequences)(f, local, last, adj, descriptors, dinitial)
    else:
        for block in reversed(range(n)):
            segment = descriptors[block, :1].long().clamp_min(0)
            outgoing = dinitial.index_select(0, segment)[0]
            incoming = _mm(f[:, block], outgoing, ta=True) + local[:, block]
            incoming = torch.where(descriptors[block, 0] >= 0, incoming, outgoing)
            adj[:, block, 1].copy_(outgoing)
            adj[:, block, 0].copy_(incoming)
            dinitial.index_copy_(0, segment, incoming[None])
    del qg, u, wy, local, f, last
    incoming, outgoing = s[:, :, 0].contiguous(), adj[:, :, 1].contiguous()
    dqg = _mm(po, incoming, tb=True)
    dm = _mm(po, r, tb=True)
    dr = mr + _mm(z, outgoing)
    del mr, z, po
    x = _mm(a, dr, ta=True)
    del dr
    du = -_mm(x, incoming, tb=True)
    dl = -_mm(x, r, tb=True)
    dz = _mm(r, outgoing, tb=True)
    grads = tuple(torch.empty_like(tensor) for tensor in (pq, pk, pv, pq, pe, pw))
    args = (pq, pk, pv, pe, pw, g, dqg, du, dz, dl, dm, x, incoming, outgoing, *grads)
    _gradient(bn, c, kp, vp)(*(tensor.reshape(bn, *tensor.shape[-2:]) for tensor in args))
    del args, dqg, du, dz, dl, dm, x, incoming, outgoing
    decay_grad = torch.empty_like(grads[3])
    _prefix(bn, c, kp, True)(grads[3].reshape(bn, c, kp), decay_grad.reshape(bn, c, kp))
    gradients = (grads[0], grads[1], grads[2], decay_grad, grads[4], grads[5])
    result = tuple(_unpack(grad, original.shape, descriptors)
                   for grad, original in zip(gradients, (q, k, v, q, erase, write), strict=True))
    return (result[0], result[1], result[2], result[3], result[4], result[5],
            dinitial[:, :, :dk, :dv].contiguous())

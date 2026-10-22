"""Stable TileLang WY chunks and runtime-length layout kernels for Apple Metal.

Algebra follows NVlabs/GatedDeltaNet-2 e3580edec6b12d788572cbda3a7b326451df5ed1
(lit_gpt/gdn2_ops/chunk_gdn2.py). Its license is retained under docs/licenses.
Pairwise decays are evaluated directly; inverse cumulative decays are never used.
"""

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Callable, Protocol, cast

import tilelang  # type: ignore[import-untyped]
import tilelang.language as T  # type: ignore[import-untyped]
import torch
import torch.nn.functional as F
from torch import Tensor

from policy.gdn2_layout import tile_dimensions, workspace_shapes

Kernel = Callable[..., object]


class _LayoutKernel(Protocol):
    def __call__(self, *args: Tensor | int, threads: int, group_size: int) -> None: ...


class _LayoutLibrary(Protocol):
    pack: _LayoutKernel
    unpack: _LayoutKernel


@lru_cache(maxsize=2)
def _layout_library(dtype: str) -> _LayoutLibrary:
    # Length and all strides are runtime scalars: layout kernels never specialize
    # on logical lengths, while the WY kernels retain their existing shape buckets.
    # Packing preserves each source BF16 value exactly in FP32; WY accumulation,
    # outputs and analytic input gradients remain FP32 as in the original path.
    scalar = 'bfloat' if dtype == 'bfloat16' else 'float'
    source = r'''
#include <metal_stdlib>
using namespace metal;
typedef SCALAR scalar_t;

kernel void pack(device const scalar_t* x, device const bool* padding,
                 device float* out, constant uint& time, constant uint& heads,
                 constant uint& dimension, constant uint& chunks,
                 constant uint& chunk, constant uint& tile,
                 constant uint& physical_dimension,
                 uint index [[thread_position_in_grid]]) {
    const uint channel = index % physical_dimension;
    const uint row = index / physical_dimension;
    const uint local = row % tile;
    const uint block = row / tile % chunks;
    const uint head = row / tile / chunks % heads;
    const uint batch = row / tile / chunks / heads;
    const uint token = block * chunk + local;
    float value = 0.0f;
    if (local < chunk && token < time && channel < dimension) {
        if (!padding[batch * time + token]) {
            value = float(x[((batch * time + token) * heads + head) * dimension + channel]);
        }
    }
    out[index] = value;
}

kernel void unpack(device const float* x, device const bool* padding,
                   device float* out, constant uint& time, constant uint& heads,
                   constant uint& dimension, constant uint& chunks,
                   constant uint& chunk, constant uint& tile,
                   constant uint& physical_dimension, constant uint& mask,
                   uint index [[thread_position_in_grid]]) {
    const uint channel = index % dimension;
    const uint head = index / dimension % heads;
    const uint token = index / dimension / heads % time;
    const uint batch = index / dimension / heads / time;
    float value = 0.0f;
    if (!mask || !padding[batch * time + token]) {
        const uint row = ((batch * heads + head) * chunks + token / chunk) * tile + token % chunk;
        value = x[row * physical_dimension + channel];
    }
    out[index] = value;
}
'''.replace('SCALAR', scalar)
    compile_shader: Callable[[str], _LayoutLibrary] = torch.mps.compile_shader
    return compile_shader(source)


def _pack(x: Tensor, chunk: int, dimension: int, padding: Tensor) -> Tensor:
    b, t, h, d = x.shape
    n, c, _, _ = tile_dimensions(t, d, d, chunk)
    dtype = str(x.dtype).removeprefix('torch.')
    if dtype not in ('float32', 'bfloat16'):
        raise ValueError('TileLang GDN-2 packing requires FP32 or BF16')
    result = x.new_empty((b * h, n, c, dimension), dtype=torch.float32)
    _layout_library(dtype).pack(
        x.contiguous(), padding.contiguous(), result, t, h, d, n, chunk, c, dimension,
        threads=result.numel(), group_size=256)
    return result


def _unpack(x: Tensor, shape: torch.Size, chunk: int, padding: Tensor,
            *, mask: bool = False) -> Tensor:
    b, t, h, d = shape
    result = x.new_empty(shape)
    _layout_library('float32').unpack(
        x.contiguous(), padding.contiguous(), result, t, h, d, x.shape[1], chunk,
        x.shape[2], x.shape[3], int(mask), threads=result.numel(), group_size=256)
    return result


class _Buffer(Protocol):
    name: str


class _PrimFunc(Protocol):
    params: Sequence[object]
    buffer_map: Mapping[object, _Buffer]


class _Compiled(Protocol):
    def __call__(self, *args: Tensor) -> object: ...
    def get_kernel_source(self) -> str: ...


def _compile(function: object) -> Kernel:
    prim = cast(_PrimFunc, function)
    names = tuple(prim.buffer_map[param].name for param in prim.params)
    if names != tuple(sorted(names)):
        raise RuntimeError('Metal kernel parameters require ordered position prefixes')
    # TileLang 0.1.15's Metal torch adapter forwards positional buffers without
    # applying the lowerer's alphabetical buffer permutation. Position prefixes
    # make both orders identical; the structured metadata check fails fast.
    return cast(_Compiled, tilelang.compile(
        function, target='metal', execution_backend='torch',
        # This is the validated M4 FP32 SIMD-matrix configuration.
        pass_configs={'tirx.disable_vectorize': True}))


@lru_cache(maxsize=64)
def _prefix(batch: int, c: int, k: int, reverse: bool = False) -> Kernel:
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_d: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p01_g: T.Tensor((batch, c, k), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, threads=128) as block:
            for j in T.Parallel(k):
                total = T.alloc_var('float32')
                total = 0.0
                for index in T.serial(c):
                    if reverse:
                        total += p00_d[block, c - 1 - index, j]
                        p01_g[block, c - 1 - index, j] = total
                    else:
                        total += p00_d[block, index, j]
                        p01_g[block, index, j] = total
    return _compile(kernel)


@lru_cache(maxsize=64)
def _scores(batch: int, c: int, k: int) -> Kernel:
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_q: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p01_k: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p02_e: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p03_g: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p04_l: T.Tensor((batch, c, c), 'float32'),  # type: ignore[valid-type]
               p05_m: T.Tensor((batch, c, c), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, threads=128) as block:
            for i, j in T.Parallel(c, c):
                lower = T.alloc_var('float32')
                m = T.alloc_var('float32')
                lower = 0.0
                m = 0.0
                if i >= j:
                    for d in T.serial(k):
                        transition = T.exp(p03_g[block, i, d] - p03_g[block, j, d])
                        common = p01_k[block, j, d] * transition
                        lower += p02_e[block, i, d] * p01_k[block, i, d] * common
                        m += p00_q[block, i, d] * common
                p04_l[block, i, j] = T.if_then_else(i > j, lower, 0.0)
                p05_m[block, i, j] = m
    return _compile(kernel)


@lru_cache(maxsize=64)
def _inverse(batch: int, c: int) -> Kernel:
    # Forward substitution is more stable than a finite matrix-power expansion
    # for the legal, unnormalized-key stress cases. Each column has one owner;
    # its scalar prefix is private and requires no C*C shared allocation.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_l: T.Tensor((batch, c, c), 'float32'),  # type: ignore[valid-type]
               p01_a: T.Tensor((batch, c, c), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, threads=128) as block:
            for j in T.Parallel(c):
                column = T.alloc_local((c,), 'float32')
                for index in T.serial(c):
                    column[index] = 0.0
                total = T.alloc_var('float32')
                entry = T.alloc_var('float32')
                for i in T.serial(c):
                    entry = 0.0
                    if i == j:
                        entry = 1.0
                    if i > j:
                        total = 0.0
                        for index in T.serial(c):
                            if index < i:
                                total += p00_l[block, i, index] * column[index]
                        entry = -total
                    column[i] = entry
                    p01_a[block, i, j] = entry
    return _compile(kernel)


@lru_cache(maxsize=128)
def _matmul(batch: int, m: int, n: int, k: int, ta: bool, tb: bool) -> Kernel:
    ashape, bshape = ((k, m) if ta else (m, k)), ((n, k) if tb else (k, n))

    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_a: T.Tensor((batch, *ashape), 'float32'),  # type: ignore[valid-type]
               p01_b: T.Tensor((batch, *bshape), 'float32'),  # type: ignore[valid-type]
               p02_c: T.Tensor((batch, m, n), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, m // 16, n // 16, threads=128) as (block, mi, ni):
            a = T.alloc_shared((16, 16), 'float32')
            b = T.alloc_shared((16, 16), 'float32')
            result = T.alloc_fragment((16, 16), 'float32')
            result_shared = T.alloc_shared((16, 16), 'float32')
            for ki in T.serial(k // 16):
                for i, j in T.Parallel(16, 16):
                    if ta:
                        a[i, j] = p00_a[block, ki * 16 + j, mi * 16 + i]
                    else:
                        a[i, j] = p00_a[block, mi * 16 + i, ki * 16 + j]
                    if tb:
                        b[i, j] = p01_b[block, ni * 16 + j, ki * 16 + i]
                    else:
                        b[i, j] = p01_b[block, ki * 16 + i, ni * 16 + j]
                if ki == 0:
                    T.sync_threads()
                    T.gemm(a, b, result, clear_accum=True)
                    T.sync_threads()
                else:
                    T.sync_threads()
                    T.gemm(a, b, result)
                    T.sync_threads()
            T.sync_threads()
            T.copy(result, result_shared)
            T.sync_threads()
            for i, j in T.Parallel(16, 16):
                p02_c[block, mi * 16 + i, ni * 16 + j] = result_shared[i, j]
    return _compile(kernel)


def _mm(a: Tensor, b: Tensor, *, ta: bool = False, tb: bool = False) -> Tensor:
    leading = a.shape[:-2]
    m, k = (a.shape[-1], a.shape[-2]) if ta else (a.shape[-2], a.shape[-1])
    n = b.shape[-2] if tb else b.shape[-1]
    batch = a.numel() // (m * k)
    result = a.new_empty((*leading, m, n))
    _matmul(batch, m, n, k, ta, tb)(
        a.contiguous().reshape(batch, *a.shape[-2:]),
        b.contiguous().reshape(batch, *b.shape[-2:]), result.reshape(batch, m, n))
    return result


@lru_cache(maxsize=64)
def _transforms(batch: int, c: int, k: int, v: int) -> Kernel:
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_q: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p01_k: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p02_v: T.Tensor((batch, c, v), 'float32'),  # type: ignore[valid-type]
               p03_e: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p04_w: T.Tensor((batch, c, v), 'float32'),  # type: ignore[valid-type]
               p05_g: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p06_qg: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p07_u: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p08_z: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p09_b: T.Tensor((batch, c, v), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, threads=128) as block:
            for i, j in T.Parallel(c, k):
                p = T.exp(p05_g[block, i, j])
                p06_qg[block, i, j] = p00_q[block, i, j] * p
                p07_u[block, i, j] = p03_e[block, i, j] * p01_k[block, i, j] * p
                p08_z[block, i, j] = p01_k[block, i, j] * T.exp(
                    p05_g[block, c - 1, j] - p05_g[block, i, j])
            for i, j in T.Parallel(c, v):
                p09_b[block, i, j] = p04_w[block, i, j] * p02_v[block, i, j]
    return _compile(kernel)


def _derived(q: Tensor, k: Tensor, v: Tensor, erase: Tensor, write: Tensor,
             prefix: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    bh, n, c, kd = q.shape
    vd = v.shape[-1]
    qg, u, z, b = (torch.empty_like(x) for x in (q, k, k, v))
    _transforms(bh * n, c, kd, vd)(*(x.reshape(bh * n, *x.shape[-2:]) for x in
                                   (q, k, v, erase, write, prefix, qg, u, z, b)))
    return qg, u, z, b


@lru_cache(maxsize=64)
def _key_transforms(batch: int, c: int, k: int) -> Kernel:
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_q: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p01_k: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p02_e: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p03_g: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p04_qg: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p05_u: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p06_z: T.Tensor((batch, c, k), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, threads=128) as block:
            for i, j in T.Parallel(c, k):
                prefix = T.exp(p03_g[block, i, j])
                p04_qg[block, i, j] = p00_q[block, i, j] * prefix
                p05_u[block, i, j] = p02_e[block, i, j] * p01_k[block, i, j] * prefix
                p06_z[block, i, j] = p01_k[block, i, j] * T.exp(
                    p03_g[block, c - 1, j] - p03_g[block, i, j])
    return _compile(kernel)


def _derived_keys(q: Tensor, k: Tensor, erase: Tensor,
                  prefix: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    bh, n, c, kd = q.shape
    qg, u, z = (torch.empty_like(x) for x in (q, k, k))
    _key_transforms(bh * n, c, kd)(*(x.reshape(bh * n, c, kd) for x in
                                    (q, k, erase, prefix, qg, u, z)))
    return qg, u, z


@lru_cache(maxsize=64)
def _state_scan(bh: int, n: int, c: int, k: int, v: int) -> Kernel:
    # Shared memory scales with K, never with the logical chunk length C.
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_w: T.Tensor((bh, n, c, k), 'float32'),  # type: ignore[valid-type]
               p01_v: T.Tensor((bh, n, c, v), 'float32'),  # type: ignore[valid-type]
               p02_z: T.Tensor((bh, n, c, k), 'float32'),  # type: ignore[valid-type]
               p03_g: T.Tensor((bh, n, c, k), 'float32'),  # type: ignore[valid-type]
               p04_initial: T.Tensor((bh, k, v), 'float32'),  # type: ignore[valid-type]
               p05_r: T.Tensor((bh, n, c, v), 'float32'),  # type: ignore[valid-type]
               p06_s: T.Tensor((bh, n + 1, k, v), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(bh, v // 16, threads=128) as (head, vi):
            state = T.alloc_shared((k, 16), 'float32')
            next_state = T.alloc_shared((k, 16), 'float32')
            left = T.alloc_shared((16, 16), 'float32')
            right = T.alloc_shared((16, 16), 'float32')
            residual = T.alloc_shared((16, 16), 'float32')
            product = T.alloc_fragment((16, 16), 'float32')
            product_shared = T.alloc_shared((16, 16), 'float32')
            for i, j in T.Parallel(k, 16):
                state[i, j] = p04_initial[head, i, vi * 16 + j]
                p06_s[head, 0, i, vi * 16 + j] = p04_initial[head, i, vi * 16 + j]
            for block in T.serial(n):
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
                    p06_s[head, block + 1, i, vi * 16 + j] = state[i, j]
    return _compile(kernel)


@lru_cache(maxsize=64)
def _reverse_scan(bh: int, n: int, k: int, v: int) -> Kernel:
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_f: T.Tensor((bh, n, k, k), 'float32'),  # type: ignore[valid-type]
               p01_j: T.Tensor((bh, n, k, v), 'float32'),  # type: ignore[valid-type]
               p02_last: T.Tensor((bh, k, v), 'float32'),  # type: ignore[valid-type]
               p03_adj: T.Tensor((bh, n + 1, k, v), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(bh, v // 16, threads=128) as (head, vi):
            state = T.alloc_shared((k, 16), 'float32')
            next_state = T.alloc_shared((k, 16), 'float32')
            f = T.alloc_shared((16, 16), 'float32')
            state_tile = T.alloc_shared((16, 16), 'float32')
            update = T.alloc_fragment((16, 16), 'float32')
            update_shared = T.alloc_shared((16, 16), 'float32')
            for i, j in T.Parallel(k, 16):
                state[i, j] = p02_last[head, i, vi * 16 + j]
                p03_adj[head, n, i, vi * 16 + j] = p02_last[head, i, vi * 16 + j]
            for index in T.serial(n):
                block = n - index - 1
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
                    p03_adj[head, block, i, vi * 16 + j] = state[i, j]
    return _compile(kernel)


@lru_cache(maxsize=64)
def _gradient(batch: int, c: int, k: int, v: int) -> Kernel:
    # TileLang parses these shape expressions as DSL buffer declarations.
    @T.prim_func  # type: ignore[untyped-decorator]
    def kernel(p00_q: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p01_k: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p02_v: T.Tensor((batch, c, v), 'float32'),  # type: ignore[valid-type]
               p03_e: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p04_w: T.Tensor((batch, c, v), 'float32'),  # type: ignore[valid-type]
               p05_g: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p06_dq: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p07_du: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p08_dz: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p09_dl: T.Tensor((batch, c, c), 'float32'),  # type: ignore[valid-type]
               p10_dm: T.Tensor((batch, c, c), 'float32'),  # type: ignore[valid-type]
               p11_x: T.Tensor((batch, c, v), 'float32'),  # type: ignore[valid-type]
               p12_sin: T.Tensor((batch, k, v), 'float32'),  # type: ignore[valid-type]
               p13_h: T.Tensor((batch, k, v), 'float32'),  # type: ignore[valid-type]
               p14_qgrad: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p15_kgrad: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p16_vgrad: T.Tensor((batch, c, v), 'float32'),  # type: ignore[valid-type]
               p17_ggrad: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p18_egrad: T.Tensor((batch, c, k), 'float32'),  # type: ignore[valid-type]
               p19_wgrad: T.Tensor((batch, c, v), 'float32')) -> None:  # type: ignore[valid-type]
        with T.Kernel(batch, threads=128) as block:
            for i, d in T.Parallel(c, k):
                p = T.exp(p05_g[block, i, d])
                end = T.exp(p05_g[block, c - 1, d] - p05_g[block, i, d])
                q = p00_q[block, i, d]
                key = p01_k[block, i, d]
                a = p03_e[block, i, d] * key
                dq = T.alloc_var('float32')
                da = T.alloc_var('float32')
                dk = T.alloc_var('float32')
                gg = T.alloc_var('float32')
                dq = p06_dq[block, i, d] * p
                da = p07_du[block, i, d] * p
                dk = p08_dz[block, i, d] * end
                gg = p06_dq[block, i, d] * q * p + p07_du[block, i, d] * a * p - dk * key
                for j in T.serial(c):
                    if i >= j:
                        transition = T.exp(p05_g[block, i, d] - p05_g[block, j, d])
                        ml = T.alloc_var('float32')
                        ml = 0.0
                        if i > j:
                            ml = p09_dl[block, i, j]
                        mm = p10_dm[block, i, j]
                        common = p01_k[block, j, d] * transition
                        dq += mm * common
                        da += ml * common
                        gg += (ml * a + mm * q) * common
                    if j >= i:
                        transition = T.exp(p05_g[block, j, d] - p05_g[block, i, d])
                        ml = T.alloc_var('float32')
                        ml = 0.0
                        if j > i:
                            ml = p09_dl[block, j, i]
                        mm = p10_dm[block, j, i]
                        pair = (ml * p03_e[block, j, d] * p01_k[block, j, d]
                                + mm * p00_q[block, j, d]) * transition
                        dk += pair
                        gg -= pair * key
                if i == c - 1:
                    for j in T.serial(c):
                        gg += p08_dz[block, j, d] * p01_k[block, j, d] * T.exp(
                            p05_g[block, c - 1, d] - p05_g[block, j, d])
                    for j in T.serial(v):
                        gg += p13_h[block, d, j] * p12_sin[block, d, j] * p
                p14_qgrad[block, i, d] = dq
                p15_kgrad[block, i, d] = dk + da * p03_e[block, i, d]
                p18_egrad[block, i, d] = da * key
                p17_ggrad[block, i, d] = gg
            for i, j in T.Parallel(c, v):
                p16_vgrad[block, i, j] = p11_x[block, i, j] * p04_w[block, i, j]
                p19_wgrad[block, i, j] = p11_x[block, i, j] * p02_v[block, i, j]
    return _compile(kernel)


def forward(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
            write: Tensor, initial: Tensor, padding: Tensor, scale: float,
            chunk: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run chunk-parallel WY preparation, matrix state scan, and output GEMMs."""
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    n, c, kp, vp = tile_dimensions(t, dk, dv, chunk)
    bh, bn = b * h, b * h * n
    pq, pk, pv, pd, pe, pw = (
        _pack(x, chunk, dim, padding) for x, dim in
        ((q, kp), (k, kp), (v, vp), (decay, kp), (erase, kp), (write, vp)))
    g, a, m, r, s = (q.new_empty(shape, dtype=torch.float32)
                     for shape in workspace_shapes(b, t, h, dk, dv, chunk))
    _prefix(bn, c, kp)(pd.reshape(bn, c, kp), g.reshape(bn, c, kp))
    lower = torch.empty_like(a)
    _scores(bn, c, kp)(*(x.reshape(bn, *x.shape[-2:]) for x in (pq, pk, pe, g, lower, m)))
    _inverse(bn, c)(lower.reshape(bn, c, c), a.reshape(bn, c, c))
    qg, u, z, val = _derived(pq, pk, pv, pe, pw, g)
    wy, vv = _mm(a, u), _mm(a, val)
    initial_pad = F.pad(initial, (0, vp - dv, 0, kp - dk)).reshape(bh, kp, vp)
    if kp <= 128:
        _state_scan(bh, n, c, kp, vp)(wy, vv, z, g, initial_pad, r, s)
    else:
        # Large legal key dimensions use the identical GPU GEMMs with a host
        # chunk schedule, keeping each threadgroup below M4 shared-memory limits.
        # This schedules chunks, never individual tokens, and reads no GPU data.
        state = initial_pad
        s[:, 0].copy_(state)
        for block in range(n):
            residual = vv[:, block] - _mm(wy[:, block], state)
            state = g[:, block, -1].exp().unsqueeze(-1) * state + _mm(
                z[:, block], residual, ta=True)
            r[:, block].copy_(residual)
            s[:, block + 1].copy_(state)
    output = (_mm(qg, s[:, :-1]) + _mm(m, r)) * scale
    final = s[:, -1, :dk, :dv].reshape(b, h, dk, dv).clone()
    return _unpack(output, v.shape, chunk, padding), final, g, a, m, r, s


def backward(q: Tensor, k: Tensor, v: Tensor, decay: Tensor, erase: Tensor,
             write: Tensor, padding: Tensor, g: Tensor, a: Tensor, m: Tensor,
             r: Tensor, s: Tensor, dy: Tensor, dfinal: Tensor, scale: float,
             chunk: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Reverse block state scan and analytic WY VJP without token state replay."""
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    bh, n, c, kp = g.shape
    vp, bn = r.shape[-1], bh * n
    pq, pk, pv, pe, pw, po = (
        _pack(x, chunk, dim, padding) for x, dim in
        ((q, kp), (k, kp), (v, vp), (erase, kp), (write, vp), (dy, vp)))
    po = po * scale
    qg, u, z = _derived_keys(pq, pk, pe, g)
    wy = _mm(a, u)
    mr = _mm(m, po, ta=True)
    local = _mm(qg, po, ta=True) - _mm(wy, mr, ta=True)
    f = -_mm(z, wy, ta=True)
    diagonal = torch.arange(kp, device=q.device)
    f[:, :, diagonal, diagonal] += g[:, :, -1].exp()
    last = F.pad(dfinal, (0, vp - dv, 0, kp - dk)).reshape(bh, kp, vp)
    adj = torch.empty_like(s)
    if kp <= 128:
        _reverse_scan(bh, n, kp, vp)(f, local, last, adj)
    else:
        state = last
        adj[:, n].copy_(state)
        for block in reversed(range(n)):
            state = _mm(f[:, block], state, ta=True) + local[:, block]
            adj[:, block].copy_(state)
    incoming, outgoing = s[:, :-1].contiguous(), adj[:, 1:].contiguous()
    dqg = _mm(po, incoming, tb=True)
    dm = _mm(po, r, tb=True)
    dr = mr + _mm(z, outgoing)
    x = _mm(a, dr, ta=True)
    du = -_mm(x, incoming, tb=True)
    dl = -_mm(x, r, tb=True)
    dz = _mm(r, outgoing, tb=True)
    grads = tuple(torch.empty_like(tensor) for tensor in (pq, pk, pv, pq, pe, pw))
    args = (pq, pk, pv, pe, pw, g, dqg, du, dz, dl, dm, x, incoming, outgoing, *grads)
    _gradient(bn, c, kp, vp)(*(tensor.reshape(bn, *tensor.shape[-2:]) for tensor in args))
    decay_grad = torch.empty_like(grads[3])
    _prefix(bn, c, kp, True)(grads[3].reshape(bn, c, kp), decay_grad.reshape(bn, c, kp))
    grads = (grads[0], grads[1], grads[2], decay_grad, grads[4], grads[5])
    result = tuple(
        _unpack(grad, original.shape, chunk, padding, mask=True)
        for grad, original in zip(grads, (q, k, v, decay, erase, write), strict=True))
    dinitial = adj[:, 0, :dk, :dv].reshape(b, h, dk, dv).contiguous()
    return (result[0], result[1], result[2], result[3], result[4], result[5], dinitial)

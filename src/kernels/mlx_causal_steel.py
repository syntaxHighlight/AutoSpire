"""Reuse installed MLX 0.32.4 Steel forward with packed causal addressing.

The upstream tile algorithm, loaders, MMA fragments and online softmax are used
verbatim. Only dispatch/addressing, compile constants and FP32 output storage
are adapted. Headers come from the pinned installed wheel, not a private copy.
Upstream is Copyright Apple Inc., MIT licensed (see mlx's distribution license).
Exposes FP32 O and natural LSE for the packed first-order custom backward.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import re
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx


class Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, int | bool | mx.Dtype]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
    ) -> list[mx.array]: ...


_DIST = importlib.metadata.distribution('mlx')
if _DIST.version != '0.32.4':
    raise RuntimeError('Packed causal attention requires the inspected MLX 0.32.4 headers')
_INCLUDE = Path(str(_DIST.locate_file('mlx/include')))
_BASE = 'mlx/backend/metal/kernels/steel/'
_VISITED: set[str] = set()
SOURCE_HASHES: dict[str, str] = {}


def _inline(relative: str) -> str:
    if relative in _VISITED:
        return ''
    _VISITED.add(relative)
    source = (_INCLUDE / relative).read_text()
    SOURCE_HASHES[relative] = hashlib.sha256(source.encode()).hexdigest()
    lines = []
    for line in source.splitlines():
        match = re.fullmatch(r'#include "([^"]+)"', line)
        if match:
            lines.append(_inline(match.group(1)))
        elif line != '#pragma once':
            lines.append(line)
    return '\n'.join(lines)


def _replace(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f'Upstream Steel source changed at {old!r}')
    return source.replace(old, new, 1)


_HEADER = '\n'.join(_inline(_BASE + path) for path in (
    'attn/loader.h', 'attn/mma.h', 'attn/params.h'))
_UPSTREAM_PATH = _BASE + 'attn/kernels/steel_attention.h'
_UPSTREAM = (_INCLUDE / _UPSTREAM_PATH).read_text()
SOURCE_HASHES[_UPSTREAM_PATH] = hashlib.sha256(_UPSTREAM.encode()).hexdigest()
_HEADER += '\nusing namespace mlx::steel;\n' + _UPSTREAM[
    _UPSTREAM.index('struct MaxOp'): _UPSTREAM.index('// clang-format off')]
_BODY = _UPSTREAM[_UPSTREAM.index('  // Pacifying compiler'):].rstrip()
if not _BODY.endswith('}'):
    raise RuntimeError('Unexpected Steel kernel ending')
_BODY = _BODY[:-1]
_BODY = _replace(_BODY, '''    lse += tidl.z * params->H * params->qL + // Batch
        tidl.y * params->qL + // Head
        tidl.x * BQ; // Sequence''',
    '    lse += start * H + head + local_tile * BQ * H;')
_BODY = _replace(_BODY, 'lse[r] =', 'lse[r * H] =')
_BODY = _replace(_BODY, 'Otile.template store_safe<T, 1, 1>',
                 'Otile.template store_safe<float, 1, 1>')
_BODY = _replace(_BODY, 'Otile.template store<T, 1, 1>',
                 'Otile.template store<float, 1, 1>')

_PREFIX = r'''
    uint group = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    uint3 lid = thread_position_in_threadgroup;
    uint simd_lane_id = lid.x % 32, simd_group_id = lid.x / 32;
    if (group >= uint(tiles[B + 1])) return;
    uint lower = 0, upper = B + 1;
    while (lower < upper) {
        uint middle = (lower + upper) / 2;
        if (group >= uint(tiles[middle + 1])) lower = middle + 1;
        else upper = middle;
    }
    uint seg = lower, start = uint(offsets[seg]);
    uint end = seg < B ? uint(offsets[seg + 1]) : CAP;
    uint length = end - start, local_tile = group - uint(tiles[seg]);
    if (seg == B) {
        for (uint i = lid.x; i < 32 * D; i += 128 * N_WARPS) {
            uint row = local_tile * 32 + i / D;
            if (row < length) out[((start + row) * H + head) * D + i % D] = 0;
        }
        if (lid.x < 32 && local_tile * 32 + lid.x < length)
            lse[(start + local_tile * 32 + lid.x) * H + head] = -INFINITY;
        return;
    }
    constexpr int BQ = 32, BK = 32, BD = D, BV = D, WM = 4, WN = N_WARPS;
    using MaskType = float;
    using AccumType = float;
    const bool align_Q = length % BQ == 0, align_K = length % BK == 0;
    constexpr bool has_mask = false, has_sinks = false, save_lse = true;
    constexpr bool do_causal = CAUSAL;
    const uint3 tid(local_tile, head, 0);
    const device T* Q = q + start * H * D;
    const device T* K = k + start * H * D;
    const device T* V = v + start * H * D;
    device float* O = out + start * H * D;
    const device T* sinks = q;
    const device float* mask = lse;
    AttnMaskParams mask_storage{};
    auto mask_params = &mask_storage;
    AttnParams storage{1, H, D, int(length), int(length), 1, rsqrt(float(D)),
        int((length + 31) / 32), int((length + 31) / 32),
        int(length / 32), int(length / 32), int(length % 32), int(length % 32), 0,
        {0, D, H * D}, {0, D, H * D}, {0, D, H * D}, {0, D, H * D}};
    auto params = &storage;
'''

_FORWARD = cast(Kernel, mx.fast.metal_kernel(
    name='packed_causal_steel_forward', input_names=['q', 'k', 'v', 'offsets', 'tiles'],
    output_names=['out', 'lse'], header=_HEADER, source=_PREFIX + _BODY))


def forward(q: mx.array, k: mx.array, v: mx.array, offsets: mx.array,
            tiles: mx.array) -> tuple[mx.array, mx.array]:
    """Forward-only primitive, packed [T,H,D], caller owns valid routing arrays."""
    capacity, heads, width = q.shape
    out, lse = _FORWARD(
        inputs=[q, k, v, offsets, tiles],
        template=[('T', q.dtype), ('CAP', capacity), ('H', heads), ('D', width),
                  ('B', offsets.size - 1), ('CAUSAL', True), ('N_WARPS', 1)],
        grid=(128 * ((capacity + 31) // 32 + offsets.size - 1), heads, 1),
        threadgroup=(128, 1, 1), output_shapes=[q.shape, q.shape[:-1]],
        output_dtypes=[mx.float32, mx.float32])
    return out, lse

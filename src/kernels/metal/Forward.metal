    const uint T = uint(q_shape[0]);
    const uint B = uint(offsets_shape[0] - 1);

    uint lid = thread_position_in_threadgroup.x;
    uint lane = lid % 32, sg = lid / 32;
    uint tile = threadgroup_position_in_grid.x;
    uint head = threadgroup_position_in_grid.y;
    if (tile >= uint(tiles[B + 1])) return;
    uint lower = 0, upper = B + 1;
    while (lower < upper) {
        uint middle = (lower + upper) / 2;
        if (tile >= uint(tiles[middle + 1])) lower = middle + 1;
        else upper = middle;
    }
    uint seg = lower;
    uint start = uint(offsets[seg]);
    uint end = seg < B ? uint(offsets[seg + 1]) : T;
    uint length = end - start;
    uint primary = (tile - uint(tiles[seg])) * 32 + sg * 8;
    uint2 coord = fragment_coord(lane);

    if (seg == B) {
        for (uint i = lane; i < 8 * D; i += 32)
            if (primary + i / D < length)
                out[((start + primary + i / D) * H + head) * D + i % D] = 0;
        if (lane < 8 && primary + lane < length)
            lse[(start + primary + lane) * H + head] = -INFINITY;
        return;
    }
    // Four SIMD groups share K/V. Fixed Q and running O stay in registers.
    threadgroup float bk[32 * D], bv[32 * D], probabilities[4 * 8 * 32];
    threadgroup float* probability = probabilities + sg * 8 * 32;
    simdgroup_float8x8 aq[D / 8], accum[D / 8];
    for (uint d = 0; d < D / 8; ++d) {
        aq[d] = load_fragment<H, D>(q, start + primary, head, d * 8, end, coord);
        accum[d] = zero_fragment();
    }
    float maximum = -INFINITY, denominator = 0;
    for (uint key = 0; key < length; key += 32) {
        for (uint i = lid; i < 32 * D; i += 128) {
            uint r = key + i / D;
            uint p = ((start + r) * H + head) * D + i % D;
            bk[i] = r < length ? float(k[p]) : 0;
            bv[i] = r < length ? float(v[p]) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scores[4];
        float local_maximum = -INFINITY;
        for (uint j = 0; j < 4; ++j) {
            scores[j] = zero_fragment();
            for (uint d = 0; d < D / 8; ++d) {
                simdgroup_float8x8 right;
                simdgroup_load(right, bk + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(scores[j], aq[d], right, scores[j]);
            }
            for (uint u = 0; u < 2; ++u) {
                uint qr = primary + coord.y, kr = key + j * 8 + coord.x + u;
                float s = -INFINITY;
                if (qr < length && kr < length) {
                    s = scores[j].thread_elements()[u] * rsqrt(float(D));
#ifndef AUTOSPIRE_SCENE_NO_BIAS
                    uint row = uint(bias_offsets[seg]) + qr * length + kr;
#ifdef AUTOSPIRE_INDEXED_SCENE_BIAS
                    row = uint(pair_rows[row]);
#endif
                    s += float(bias[row * H + head]);
#endif
                }
                scores[j].thread_elements()[u] = s;
                local_maximum = max(local_maximum, s);
            }
        }
        local_maximum = max(local_maximum, simd_shuffle_xor(local_maximum, ushort(1)));
        local_maximum = max(local_maximum, simd_shuffle_xor(local_maximum, ushort(8)));
        float next = max(maximum, local_maximum);
        float carry = isfinite(next) ? exp(maximum - next) : 0;
        float local_sum = 0;
        for (uint j = 0; j < 4; ++j) {
            for (uint u = 0; u < 2; ++u) {
                float p = isfinite(next) ? exp(scores[j].thread_elements()[u] - next) : 0;
                scores[j].thread_elements()[u] = p;
                local_sum += p;
            }
            simdgroup_store(scores[j], probability + j * 8, 32);
        }
        local_sum += simd_shuffle_xor(local_sum, ushort(1));
        local_sum += simd_shuffle_xor(local_sum, ushort(8));
        denominator = denominator * carry + local_sum;
        maximum = next;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 0; d < D / 8; ++d) {
            for (uint u = 0; u < 2; ++u) accum[d].thread_elements()[u] *= carry;
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 left, right;
                simdgroup_load(left, probability + j * 8, 32);
                simdgroup_load(right, bv + j * 8 * D + d * 8, D);
                simdgroup_multiply_accumulate(accum[d], left, right, accum[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = primary + coord.y;
    if (row < length) {
        for (uint d = 0; d < D / 8; ++d)
            for (uint u = 0; u < 2; ++u)
                out[((start + row) * H + head) * D + d * 8 + coord.x + u]
                    = denominator > 0 ? accum[d].thread_elements()[u] / denominator : 0;
        if (coord.x == 0)
            lse[(start + row) * H + head]
                = denominator > 0 ? maximum + log(denominator) : -INFINITY;
    }

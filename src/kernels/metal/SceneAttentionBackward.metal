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
        for (uint i = lane; i < 8 * D; i += 32) if (primary + i / D < length) {
            uint p = ((start + primary + i / D) * H + head) * D + i % D;
            grad1[p] = 0;
            if (KV) grad2[p] = 0;
        }
        return;
    }
    // Stage Q/K at their input precision; dO and the matrix fragments stay FP32.
    threadgroup Grad b[32 * D];
    threadgroup float e[32 * D];
    threadgroup float secondary_lse[KV ? 32 : 1], secondary_delta[KV ? 32 : 1];
    simdgroup_float8x8 a[D / 8], c[D / 8], acc1[D / 8], acc2[D / 8];
    // Inactive SIMD groups still stage rows and reach both barriers.
    const bool active_primary = primary < length;
    const uint query_row = primary + coord.y;
    float query_lse = -INFINITY, query_delta = 0;
    if (!KV && query_row < length) {
        const uint index = (start + query_row) * H + head;
        query_lse = lse[index];
        query_delta = delta[index];
    }
    for (uint d = 0; active_primary && d < D / 8; ++d) {
        if (KV) {
            a[d] = load_fragment<H, D>(k, start + primary, head, d * 8, end, coord);
            c[d] = load_fragment<H, D>(v, start + primary, head, d * 8, end, coord);
        } else {
            a[d] = load_fragment<H, D>(q, start + primary, head, d * 8, end, coord);
            c[d] = load_fragment<H, D>(dout, start + primary, head, d * 8, end, coord);
        }
        acc1[d] = zero_fragment();
        acc2[d] = zero_fragment();
    }
    for (uint secondary = 0; secondary < length; secondary += 32) {
        const uint secondary_blocks = min((length - secondary + 7) / 8, 4u);
        for (uint i = lid; i < secondary_blocks * 8 * D; i += 128) {
            uint r = secondary + i / D;
            uint p = ((start + r) * H + head) * D + i % D;
            b[i] = r < length ? (KV ? q[p] : k[p]) : Grad(0);
            e[i] = r < length ? (KV ? float(dout[p]) : float(v[p])) : 0;
        }
        // The key/value pass shares each query's softmax state across SIMD groups.
        if (KV && lid < 32 && secondary + lid < length) {
            const uint index = (start + secondary + lid) * H + head;
            secondary_lse[lid] = lse[index];
            secondary_delta[lid] = delta[index];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; active_primary && j < secondary_blocks; ++j) {
            simdgroup_float8x8 score = zero_fragment(), dp = zero_fragment();
            for (uint d = 0; d < D / 8; ++d) {
                const auto right1 = load_staged_fragment<true>(b + j * 8 * D + d * 8, D, coord);
                simdgroup_float8x8 right2;
                simdgroup_load(right2, e + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(score, a[d], right1, score);
                simdgroup_multiply_accumulate(dp, c[d], right2, dp);
            }
            for (uint u = 0; u < 2; ++u) {
                uint qr = KV ? secondary + j * 8 + coord.x + u : primary + coord.y;
                uint kr = KV ? primary + coord.y : secondary + j * 8 + coord.x + u;
                float p = 0, dz = 0;
                if (qr < length && kr < length) {
                    float z = score.thread_elements()[u] * rsqrt(float(D));
                    const uint local_query = j * 8 + coord.x + u;
                    const float normalizer = KV ? secondary_lse[local_query] : query_lse;
                    const float correction = KV ? secondary_delta[local_query] : query_delta;
                    p = isfinite(normalizer) ? exp(z - normalizer) : 0;
                    dz = p * (dp.thread_elements()[u] - correction);
                }
                score.thread_elements()[u] = dz;
                dp.thread_elements()[u] = p;
            }
            // Consume dS and P in the same SIMD group that produced them.
            for (uint d = 0; d < D / 8; ++d) {
                const auto right = load_staged_fragment<false>(b + j * 8 * D + d * 8, D, coord);
                simdgroup_multiply_accumulate(acc1[d], score, right, acc1[d]);
                if (KV) {
                    simdgroup_float8x8 cotangent;
                    simdgroup_load(cotangent, e + j * 8 * D + d * 8, D);
                    simdgroup_multiply_accumulate(acc2[d], dp, cotangent, acc2[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint row = primary + coord.y;
    if (row < length) {
        for (uint d = 0; d < D / 8; ++d)
            for (uint u = 0; u < 2; ++u) {
                uint p = ((start + row) * H + head) * D + d * 8 + coord.x + u;
                grad1[p] = Grad(acc1[d].thread_elements()[u] * rsqrt(float(D)));
                if (KV) grad2[p] = Grad(acc2[d].thread_elements()[u]);
            }
    }

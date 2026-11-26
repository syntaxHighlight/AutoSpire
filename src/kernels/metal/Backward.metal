    const uint T = uint(q_shape[0]);
    const uint B = uint(offsets_shape[0] - 1);
    const uint P = uint(bias_shape[0]);

    // Compact bias buckets have an unused tail. Initialize it before tile
    // location can return, using each head's complete launched thread range.
    if (!KV && !SPARSE) {
        for (uint pair = uint(bias_offsets[B]) + thread_position_in_grid.x;
             pair < P; pair += 128 * ((T + 31) / 32 + B))
            dbias[pair * H + threadgroup_position_in_grid.y] = 0;
    }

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
    threadgroup float b[32 * D], e[32 * D];
    threadgroup float derivative[4 * 8 * 32], probabilities[4 * 8 * 32];
    threadgroup float* ds = derivative + sg * 8 * 32;
    threadgroup float* prob = probabilities + sg * 8 * 32;
    simdgroup_float8x8 a[D / 8], c[D / 8], acc1[D / 8], acc2[D / 8];
    for (uint d = 0; d < D / 8; ++d) {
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
        for (uint i = lid; i < 32 * D; i += 128) {
            uint r = secondary + i / D;
            uint p = ((start + r) * H + head) * D + i % D;
            b[i] = r < length ? (KV ? float(q[p]) : float(k[p])) : 0;
            e[i] = r < length ? (KV ? float(dout[p]) : float(v[p])) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 score = zero_fragment(), dp = zero_fragment();
            for (uint d = 0; d < D / 8; ++d) {
                simdgroup_float8x8 right1, right2;
                simdgroup_load(right1, b + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_load(right2, e + j * 8 * D + d * 8, D, ulong2(0), true);
                simdgroup_multiply_accumulate(score, a[d], right1, score);
                simdgroup_multiply_accumulate(dp, c[d], right2, dp);
            }
            for (uint u = 0; u < 2; ++u) {
                uint qr = KV ? secondary + j * 8 + coord.x + u : primary + coord.y;
                uint kr = KV ? primary + coord.y : secondary + j * 8 + coord.x + u;
                float p = 0, dz = 0;
                if (qr < length && kr < length) {
                    uint pair = uint(bias_offsets[seg]) + qr * length + kr;
                    uint row = pair;
#ifdef AUTOSPIRE_INDEXED_SCENE_BIAS
                    row = uint(pair_rows[pair]);
#endif
                    uint qi = (start + qr) * H + head;
                    float z = score.thread_elements()[u] * rsqrt(float(D)) + float(bias[row * H + head]);
                    p = isfinite(lse[qi]) ? exp(z - lse[qi]) : 0;
                    dz = p * (dp.thread_elements()[u] - delta[qi]);
                    if (!KV && !SPARSE) dbias[pair * H + head] = dz;
                }
                score.thread_elements()[u] = dz;
                dp.thread_elements()[u] = p;
            }
            simdgroup_store(score, ds + j * 8, 32);
            if (KV) simdgroup_store(dp, prob + j * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = 0; d < D / 8; ++d) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_float8x8 left, right;
                simdgroup_load(left, ds + j * 8, 32);
                simdgroup_load(right, b + j * 8 * D + d * 8, D);
                simdgroup_multiply_accumulate(acc1[d], left, right, acc1[d]);
                if (KV) {
                    simdgroup_load(left, prob + j * 8, 32);
                    simdgroup_load(right, e + j * 8 * D + d * 8, D);
                    simdgroup_multiply_accumulate(acc2[d], left, right, acc2[d]);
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

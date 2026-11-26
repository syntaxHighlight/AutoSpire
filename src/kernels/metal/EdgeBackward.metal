    const uint E = uint(edge_positions_shape[0]);

    uint edge = thread_position_in_grid.x / 32;
    uint lane = thread_position_in_grid.x % 32;
    uint head = thread_position_in_grid.y;
    if (edge >= E) return;
    if (!edge_valid[edge]) {
        if (lane == 0) dedge[edge * H + head] = Edge(0);
        return;
    }
    uint seg = uint(edge_scenes[edge]);
    uint length = uint(offsets[seg + 1] - offsets[seg]);
    uint pair = uint(edge_positions[edge]);
    uint local = pair - uint(bias_offsets[seg]);
    uint qi = (uint(offsets[seg]) + local / length) * H + head;
    uint ki = (uint(offsets[seg]) + local % length) * H + head;
    float score = 0, dp = 0;
    for (uint d = lane; d < D; d += 32) {
        score += float(q[qi * D + d]) * float(k[ki * D + d]);
        dp += float(dout[qi * D + d]) * float(v[ki * D + d]);
    }
    score = simd_sum(score);
    dp = simd_sum(dp);
    if (lane == 0) {
        uint row = pair;
#ifdef AUTOSPIRE_INDEXED_SCENE_BIAS
        row = uint(pair_rows[pair]);
#endif
        float z = score * rsqrt(float(D)) + float(bias[row * H + head]);
        float probability = isfinite(lse[qi]) ? exp(z - lse[qi]) : 0;
        // Preserve the former dense dBias's compute-dtype rounding before its
        // FP32 cast back through the shared forward bias and edge scatter.
        dedge[edge * H + head] = Edge(float(Bias(probability * (dp - delta[qi]))));
    }

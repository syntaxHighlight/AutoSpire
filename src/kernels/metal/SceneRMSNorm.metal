constexpr uint Reads = 4;
uint row = threadgroup_position_in_grid.x * Width;
uint col = thread_position_in_threadgroup.x * Reads;
float values[Reads];
float sum = 0.0f;
for (uint i = 0; i < Reads; ++i) {
    values[i] = col + i < Width ? x[row + col + i] : 0.0f;
    sum += values[i] * values[i];
}
sum = metal::simd_sum(sum);

// Match the grouping of MLX's FP32 RMSNorm reduction.
if constexpr (Groups > 1) {
    threadgroup float sums[Groups];
    if (thread_index_in_simdgroup == 0) {
        sums[simdgroup_index_in_threadgroup] = sum;
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if constexpr (Groups == 2) {
        sum = sums[0] + sums[1];
    } else {
        threadgroup float row_sum;
        if (simdgroup_index_in_threadgroup == 0) {
            uint lane = thread_index_in_simdgroup;
            sum = metal::simd_sum(lane < Groups ? sums[lane] : 0.0f);
            if (lane == 0) {
                row_sum = sum;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        sum = row_sum;
    }
}
float inv_rms = metal::precise::rsqrt(sum / Width + eps);
for (uint i = 0; i < Reads; ++i) {
    if (col + i < Width) {
        out[row + col + i] = bfloat16_t((values[i] * inv_rms) * float(weights[col + i]));
    }
}

// Experimental register-fragment SIMD-group attention helpers.
// fragment_coord adapts BaseMMAFrag<float,8,8>::get_coord from MLX Steel:
// mlx/backend/metal/kernels/steel/attn/mma.h, Copyright © 2024 Apple Inc.
//
// MIT License (MLX, Copyright © 2023 Apple Inc.)
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <metal_simdgroup_matrix>
#include <metal_simdgroup>
#include <metal_stdlib>
using namespace metal;

inline uint2 fragment_coord(uint lane) {
    uint qid = lane / 4;
    return uint2((qid & 2) * 2 + (lane % 2) * 2,
                 (qid & 4) + ((lane / 2) % 4));
}

inline simdgroup_float8x8 zero_fragment() {
    simdgroup_float8x8 result;
    result.thread_elements()[0] = 0;
    result.thread_elements()[1] = 0;
    return result;
}

template <uint H, uint D, typename T>
inline simdgroup_float8x8 load_fragment(device const T* x, uint token,
                                      uint head, uint column, uint end,
                                      uint2 coord) {
    simdgroup_float8x8 result;
    for (uint j = 0; j < 2; ++j)
        result.thread_elements()[j] = token + coord.y < end
            ? float(x[((token + coord.y) * H + head) * D + column + coord.x + j]) : 0;
    return result;
}

template <bool Transposed, typename T>
inline simdgroup_float8x8 load_staged_fragment(threadgroup const T* x,
                                             uint stride, uint2 coord) {
    simdgroup_float8x8 result;
    for (uint j = 0; j < 2; ++j) {
        const uint row = Transposed ? coord.x + j : coord.y;
        const uint column = Transposed ? coord.y : coord.x + j;
        result.thread_elements()[j] = float(x[row * stride + column]);
    }
    return result;
}

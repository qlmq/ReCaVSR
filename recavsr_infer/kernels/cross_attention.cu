// Added in this fork (2027-01-01). Licensed under the Apache License, Version 2.0,
// like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
// refvsr_inference/kernels/wan.cu and wan_attention.cu (Apache License 2.0).

// The weights that cross-attention gives the tokens of the prompt, which is always the same and mostly padding: the
// padding tokens have the same key and value, so that KEYS keys are enough, the last one with the weight of all
// these. The linear layer after the attention has the values in it (PromptKV in dit_attention.py).
//   FROM [rows][HEADS][D] in BF16: the output of the queries' linear layer, SQUARES [rows][HEADS] the sums of its
//   squares, for the RMSNorm. K [HEADS][2][KEYS][D / 2] in BF16, in the lanes' order, has that norm's weight in it and
//   the scale of the softmax. BIAS: log2 of how many keys each one stands for.
//   OUT: the weights times SIZES [HEADS][KEYS], INT8 rows with a scale for each head; key 8 g + 2 j + e is at
//   16 j + 2 g + e.
// A block has one head and a part of the rows, a warp 16 of them at a time.
INLINE void multiply_bf16(float* sum, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

extern "C" __global__ __launch_bounds__(8 * 32, 2) void cross_attend(
       const uint4* __restrict__ FROM, const float2* __restrict__ SQUARES, const char* __restrict__ K, const float* __restrict__ BIAS, const float* __restrict__ SIZES,
       char* __restrict__ OUT, float* __restrict__ OUT_SCALE, float eps, int rows) {
    __shared__ __align__(128) char keys[2 * KEYS * D];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3, r8 = lane >> 2, head = blockIdx.y;
    const int strips = (rows + 15) / 16, first = blockIdx.x * strips / gridDim.x, last = (blockIdx.x + 1) * strips / gridDim.x;
    const unsigned mine = place((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1), k_at = shared_address(keys);
    UNROLL for (int at = 0; at < 2 * KEYS * D; at += 8 * 32 * 16) copy16(k_at + at + tid * 16, K + (size_t)head * 2 * KEYS * D + at + tid * 16);
    COMMIT_COPIES;
    float bias[KEYS / 8][2], size[KEYS / 8][2];
    UNROLL for (int g = 0; g < KEYS / 8; ++g) UNROLL for (int e = 0; e < 2; ++e) {
        bias[g][e] = BIAS[8 * g + 2 * j + e];
        size[g][e] = SIZES[head * KEYS + 8 * g + 2 * j + e];
    }
    WAIT_FOR_COPIES;
    __syncthreads();
    for (int strip = first + warp; strip < last; strip += 8) {
        const int row = strip * 16 + r8;
        const bool inside[2] = {row < rows, row + 8 < rows};
        uint4 q[2][4];
        float inverse[2];
        UNROLL for (int h = 0; h < 2; ++h) {
            UNROLL for (int g = 0; g < 4; ++g) q[h][g] = inside[h] ? FROM[((size_t)(row + 8 * h) * HEADS + head) * (D / 8) + 4 * g + j] : make_uint4(0, 0, 0, 0);
            float all = 0.f;
            UNROLL for (int i = 0; i < HEADS / 8; ++i) {  // each lane has a quarter of the heads
                const float2 two = inside[h] ? SQUARES[(size_t)(row + 8 * h) * (HEADS / 2) + i * 4 + j] : make_float2(0.f, 0.f);
                all += two.x + two.y;
            }
            inverse[h] = rsqrtf(sum_lanes(all, 4) / (HEADS * D) + eps);
        }
        float score[KEYS / 8][4];
        UNROLL for (int g = 0; g < KEYS / 8; ++g) UNROLL for (int i = 0; i < 4; ++i) score[g][i] = 0.f;
        UNROLL for (int part = 0; part < D / 16; ++part) {
            const uint4 low = q[0][part / 2], high = q[1][part / 2];
            const unsigned a[4] = {part % 2 ? low.z : low.x, part % 2 ? high.z : high.x, part % 2 ? low.w : low.y, part % 2 ? high.w : high.y};
            UNROLL for (int g = 0; g < KEYS / 16; ++g) {
                unsigned b[4];
                load_matrix(k_at + (mine ^ (part % 4 << 5)) + part / 4 * KEYS * D + g * 2048, b);
                multiply_bf16(score[2 * g], a, b);
                multiply_bf16(score[2 * g + 1], a, b + 2);
            }
        }
        UNROLL for (int h = 0; h < 2; ++h) {
            float top = -1e30f, all = 0.f, largest = 1e-20f, p[KEYS / 8][2];
            UNROLL for (int g = 0; g < KEYS / 8; ++g) UNROLL for (int e = 0; e < 2; ++e) {
                p[g][e] = fmaf(score[g][2 * h + e], inverse[h], bias[g][e]);
                top = fmaxf(top, p[g][e]);
            }
            top = over_lanes(top, 1, 4);
            UNROLL for (int g = 0; g < KEYS / 8; ++g) UNROLL for (int e = 0; e < 2; ++e) {
                const float weight = exp2_(p[g][e] - top);
                all += weight;
                p[g][e] = weight * size[g][e];
                largest = fmaxf(largest, p[g][e]);
            }
            all = sum_lanes(all, 4);
            largest = over_lanes(largest, 1, 4);
            const float by = 127.f / largest;
            const size_t to = (size_t)(row + 8 * h) * HEADS + head;
            unsigned w[4];
            UNROLL for (int m = 0; m < 4; ++m)
                w[m] = bytes4(rounded(p[2 * m][0], by), rounded(p[2 * m][1], by), rounded(p[2 * m + 1][0], by), rounded(p[2 * m + 1][1], by));
            if (inside[h]) ((uint4*)OUT)[to * (KEYS / 16) + j] = make_uint4(w[0], w[1], w[2], w[3]);
            if (inside[h] && j == 0) OUT_SCALE[to] = largest / (127.f * all);
        }
    }
}

// Added in this fork (2027-01-01). Licensed under the Apache License, Version 2.0,
// like the rest of ReCaVSR (see LICENSE). Adapted from the RelayVSR fork's
// refvsr_inference/kernels/wan.cu and wan_attention.cu (Apache License 2.0).

// Attention within windows in INT8, for the DiT and for FlashDecoder. Rows of tokens (from and to the linear
// layers) are in the order of the frames, [frames * H * W][channels]; the attention itself takes strips of 4 x 4
// tokens (count of them in a frame), whose tokens outside the frame are zeros.
//   Q [frames][HEADS][count][G][32 lanes]: the registers of a product's A (common.cu), with a scale for each
//   token, Q_SCALE [frames][HEADS][count][16].
//   A KV plane, the keys and values of a frame: keys [KV_HEADS][count][16 tokens][D], values
//   [KV_HEADS][count][D][16 tokens], and for each strip [KV_HEADS][count] the scale of its keys, that of its values
//   as an exponent of 2, and the inverse of that. Byte 4 j + b of a row of values belongs to token
//   b / 2 * 8 + 2 j + b % 2: lane j of the softmax has its weight in byte b.
// Macros: HEADS of queries, which share KV_HEADS of keys and values, with D channels each. JOINT: the queries and
// keys have an RMSNorm of all heads together, the values none; else each head of the keys and values has its own,
// and the queries none.
#define STRIP_BYTES (16 * D)  // of one head
#define G (D / 32)            // groups of 32 channels, the depth of a product
// What a warp of prepare does: a head of the queries, keys and values, or where several heads of queries share
// keys and values, a head of either.
#define PARTS (KV_HEADS == HEADS ? HEADS : HEADS + KV_HEADS)

struct Planes { const char* at[MOST_PLANES]; };

INLINE const char* keys_of(const char* plane, int count, int head) { return plane + (size_t)head * count * STRIP_BYTES; }
INLINE const char* values_of(const char* plane, int count, int head) { return plane + (size_t)(KV_HEADS + head) * count * STRIP_BYTES; }
INLINE const float4* scales_of(const char* plane, int count, int head) { return (const float4*)(plane + (size_t)2 * KV_HEADS * count * STRIP_BYTES) + head * count; }

// Q and the KV planes, PLANES, of the new frames from the output of the three linear layers, FROM
// [frames * H * W][Q, K, V][their heads][D] in BF16. JOINT: SQUARES [frames * H * W][Q, K, V][HEADS] has the sums of its
// squares, for the norms. The rotary embedding turns the pairs of channels by ANGLES [frames * H * W][D / 2][cos, sin],
// in FP16. The weights are those of the norms, and may balance the channels of queries and keys. K_MEAN [KV_HEADS][D],
// a part that all turned keys share, comes off them: it adds the same to every score of a query. So does (not JOINT)
// V_MEAN off the values: the attention's output lacks it then.
// A lane has the channels 32 g + 8 j ... 32 g + 8 j + 7 of the tokens r and r + 8: of Q and K, the bytes 4 j ...
// 4 j + 3 and 16 + 4 j ... 16 + 4 j + 3 of each 32. A warp has a strip of one of the PARTS.
extern "C" __global__ PER_PROCESSOR void prepare(
       const uint4* __restrict__ FROM, const float2* __restrict__ SQUARES, const float4* __restrict__ Q_WEIGHT, const float4* __restrict__ K_WEIGHT,
       const float4* __restrict__ K_MEAN, const float4* __restrict__ V_MEAN, float q_eps, float k_eps, float v_eps, const uint4* __restrict__ ANGLES, uint4* __restrict__ Q, float* __restrict__ Q_SCALE,
       const Planes PLANES, int frames, int H, int W) {
    const int lane = threadIdx.x & 31, j = lane & 3, r = lane >> 2, columns = (W + 3) / 4, count = (H + 3) / 4 * columns;
    for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < frames * count * PARTS; unit += gridDim.x * WARPS) {
        const int part = unit % PARTS, strips = unit / PARTS, strip = strips % count, frame = strips / count;
        const int y = strip / columns * 4 + r / 4, x = strip % columns * 4 + r % 4;
        const bool inside[2] = {x < W && y < H, x < W && y + 2 < H};
        const int token[2] = {(frame * H + y) * W + x, (frame * H + y + 2) * W + x};
        char* plane = (char*)PLANES.at[frame];
        auto read = [&](uint4 (&v)[2][G], int head) {  // of the queries, then the keys, then the values
            UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int g = 0; g < G; ++g)
                v[h][g] = inside[h] ? FROM[((size_t)token[h] * (HEADS + 2 * KV_HEADS) + head) * (D / 8) + 4 * g + j] : make_uint4(0, 0, 0, 0);
        };
        auto channel = [](const uint4& v, int k) {
            const unsigned two = k < 2 ? v.x : k < 4 ? v.y : k < 6 ? v.z : v.w;
            return k % 2 ? __uint_as_float(two & 0xFFFF0000) : to_float(two & 0xFFFF);
        };
        // The inverse of the RMS of a head's channels.
        auto norm = [&](const uint4 (&v)[G], float eps) {
            float all = 0.f;
            UNROLL for (int g = 0; g < G; ++g) UNROLL for (int k = 0; k < 8; ++k) all = fmaf(channel(v[g], k), channel(v[g], k), all);
            return rsqrtf(sum_lanes(all, 4) / D + eps);
        };
        // The normalized and turned rows of the queries or keys as whole numbers, with one scale for each token (Q) or
        // for all 16 (K). words[h][g][b]: the bytes 16 b + 4 j ... of each 32.
        auto turn = [&](int which, int head, const float4* weight, float eps, unsigned (&words)[2][G][2], float (&scale)[2]) {
            uint4 v[2][G];
            float in[2][G][8], high[2] = {1e-20f, 1e-20f};
            read(v, which * HEADS + head);
            UNROLL for (int h = 0; h < 2; ++h) {
#if JOINT
                float all = 0.f;
                UNROLL for (int i = 0; i < HEADS / 8; ++i) {  // each lane adds up a quarter of the heads
                    const float2 two = inside[h] ? SQUARES[((size_t)token[h] * 3 + which) * (HEADS / 2) + i * 4 + j] : make_float2(0.f, 0.f);
                    all += two.x + two.y;
                }
                const float inverse = rsqrtf(sum_lanes(all, 4) / (HEADS * D) + eps);
#else
                const float inverse = which ? norm(v[h], eps) : 1.f;
#endif
                UNROLL for (int g = 0; g < G; ++g) {
                    const int first = (head * D + 32 * g) / 4 + 2 * j;
                    const float4 low = weight[first], up = weight[first + 1];
                    const float w[8] = {low.x, low.y, low.z, low.w, up.x, up.y, up.z, up.w};
                    const uint4 turns = inside[h] ? ANGLES[(size_t)token[h] * (D / 8) + 4 * g + j] : make_uint4(0, 0, 0, 0);
                    const unsigned by[4] = {turns.x, turns.y, turns.z, turns.w};
                    float mean[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if (which && inside[h]) {
                        const float4 a = K_MEAN[first], b = K_MEAN[first + 1];
                        mean[0] = a.x; mean[1] = a.y; mean[2] = a.z; mean[3] = a.w; mean[4] = b.x; mean[5] = b.y; mean[6] = b.z; mean[7] = b.w;
                    }
                    UNROLL for (int e = 0; e < 4; ++e) {
                        const float2 t = from_pair16(by[e]);
                        const float a = channel(v[h][g], 2 * e) * (w[2 * e] * inverse), b = channel(v[h][g], 2 * e + 1) * (w[2 * e + 1] * inverse);
                        in[h][g][2 * e] = fmaf(a, t.x, fmaf(-b, t.y, -mean[2 * e]));
                        in[h][g][2 * e + 1] = fmaf(a, t.y, fmaf(b, t.x, -mean[2 * e + 1]));
                        high[h] = fmaxf(high[h], fmaxf(fabsf(in[h][g][2 * e]), fabsf(in[h][g][2 * e + 1])));
                    }
                }
                high[h] = over_lanes(high[h], 1, 4);
            }
            if (which) high[0] = high[1] = over_lanes(fmaxf(high[0], high[1]), 4, 32);
            UNROLL for (int h = 0; h < 2; ++h) {
                const float by = 127.f / high[h];
                scale[h] = high[h] / 127.f;
                UNROLL for (int g = 0; g < G; ++g) UNROLL for (int b = 0; b < 2; ++b)
                    words[h][g][b] = bytes4(rounded(in[h][g][4 * b], by), rounded(in[h][g][4 * b + 1], by), rounded(in[h][g][4 * b + 2], by), rounded(in[h][g][4 * b + 3], by));
            }
        };
        unsigned words[2][G][2];
        float scale[2];
        if (part < HEADS) {
            const size_t at = ((size_t)frame * HEADS + part) * count + strip;
            turn(0, part, Q_WEIGHT, q_eps, words, scale);
            UNROLL for (int g = 0; g < G; ++g) Q[(at * G + g) * 32 + lane] = make_uint4(words[0][g][0], words[1][g][0], words[0][g][1], words[1][g][1]);
            if (j == 0) UNROLL for (int h = 0; h < 2; ++h) Q_SCALE[at * 16 + r + 8 * h] = scale[h];
        }
        if (PARTS != HEADS && part < HEADS) continue;
        const int head = part % HEADS;
        turn(1, head, K_WEIGHT, k_eps, words, scale);
        unsigned* keys = (unsigned*)(keys_of(plane, count, head) + (size_t)strip * STRIP_BYTES);
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int g = 0; g < G; ++g) UNROLL for (int b = 0; b < 2; ++b)
            keys[((r + 8 * h) * D + 32 * g + 16 * b) / 4 + j] = words[h][g][b];

        uint4 v[2][G];
        read(v, HEADS + KV_HEADS + head);
        // Normalized values that hardly differ from their mean get a scale that is not much below that of others: the
        // weights of the keys are multiplied by it before they are rounded.
        float high = JOINT ? 1e-20f : 0.1f, by[2] = {1.f, 1.f};
        UNROLL for (int h = 0; h < 2; ++h) {
#if !JOINT
            by[h] = norm(v[h], v_eps);
#endif
        }
        float mean[G][8];
        UNROLL for (int g = 0; g < G; ++g) {
#if JOINT
            UNROLL for (int k = 0; k < 8; ++k) mean[g][k] = 0.f;
#else
            const float4 a = V_MEAN[(head * D + 32 * g) / 4 + 2 * j], b = V_MEAN[(head * D + 32 * g) / 4 + 2 * j + 1];
            mean[g][0] = a.x; mean[g][1] = a.y; mean[g][2] = a.z; mean[g][3] = a.w; mean[g][4] = b.x; mean[g][5] = b.y; mean[g][6] = b.z; mean[g][7] = b.w;
#endif
        }
        auto value = [&](int h, int g, int k) { return inside[h] ? fmaf(channel(v[h][g], k), by[h], -mean[g][k]) : 0.f; };
        UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int g = 0; g < G; ++g) UNROLL for (int k = 0; k < 8; ++k) high = fmaxf(high, fabsf(value(h, g, k)));
        high = over_lanes(high, 1, 32);
        if (lane == 0) ((float4*)scales_of(plane, count, head))[strip] = make_float4(scale[0], log2f(high / 127.f), 127.f / high, 0.f);
        const float inverse = 127.f / high;
        unsigned* values = (unsigned*)(values_of(plane, count, head) + (size_t)strip * STRIP_BYTES);
        UNROLL for (int g = 0; g < G; ++g) UNROLL for (int half = 0; half < 2; ++half) {
            unsigned q[2];  // four channels of this lane's tokens
            UNROLL for (int h = 0; h < 2; ++h)
                q[h] = bytes4(rounded(value(h, g, 4 * half), inverse), rounded(value(h, g, 4 * half + 1), inverse), rounded(value(h, g, 4 * half + 2), inverse), rounded(value(h, g, 4 * half + 3), inverse));
            // The lanes of tokens 2 i and 2 i + 1 share the work: one takes channels 0 and 2, the other 1 and 3.
            const unsigned other[2] = {__shfl_xor_sync(ALL_LANES, q[0], 4), __shfl_xor_sync(ALL_LANES, q[1], 4)};
            const int odd = r & 1;
            UNROLL for (int e = 0; e < 2; ++e) {
                const int c = 2 * e + odd;
                const unsigned near = __byte_perm(q[0], q[1], c | (c + 4) << 4) & 0xFFFF, far = __byte_perm(other[0], other[1], c | (c + 4) << 4) & 0xFFFF;
                const unsigned even = odd ? far : near, uneven = odd ? near : far;  // tokens (2 i, 2 i + 8), (2 i + 1, 2 i + 9)
                values[(32 * g + 8 * j + 4 * half + c) * 4 + r / 2] = __byte_perm(even, uneven, 0x5140);
            }
        }
    }
}

#define SLOT (2 * UNIT * STRIP_BYTES)
#define SLOTS 3
#define TILE_WARPS (TILE * HEADS_TOGETHER * FRAMES_TOGETHER)
#define COPIES (UNIT * D / (32 * TILE_WARPS))  // of keys, for each thread
#define HEADER (TILE + 2)    // of a tile's part of TILES
#define LOG2_252 7.9772799f  // the highest weight: 255 could reach 256 with the rounding errors and become 0

// The queries of TILE strips read the same strips of keys, up to STRIPS, in every plane of PLANES. A query sees
// those of them that are inside the frame and in its own window, WINDOW_ROWS x WINDOW_COLUMNS tokens around it. At
// the frame's edges that window moves inwards (WHOLE) or is cut.
// OUT [frames * H * W][HEADS][D] in INT8 with a scale for each token and head, OUT_SCALE [frames * H * W][HEADS].
// TILES [tile][HEADER + STRIPS]: the strips of the queries (or -1), the row << 16 | column of the first strip of keys,
// how many of these to read (a multiple of UNIT), and these, pairs of neighbours in a row. A pair is its first strip |
// its row among those of the tile << 16 | the column of the pair << 24, and its second strip | a bit << 16 for each
// strip of queries, whether one of these does not see all of the pair.
//
// Two blocks stay on each processor and take a tile after another, for HEADS_TOGETHER heads that share their keys
// and FRAMES_TOGETHER frames (``sets`` of these); NEXT counts them (0 before and after). A warp has 16 queries, a
// strip. While the warps work on a unit, UNIT strips of a plane, the next one arrives; they do not wait at barriers,
// but for how many of them have copied or finished a unit. Shared memory works in the order of the instructions, so
// these counters need no fences, which would wait for all copies under way.
//
// The weighted sums stay in INT32: a weight is 2^(score + base), and when a score would give more than a byte
// holds, base and the sums go down by a power of 2: weights are finer before the highest ones have come. A pattern
// added before the rounding, another one for every query of a column, keeps the many small weights from vanishing.
extern "C" __global__ __launch_bounds__(TILE_WARPS * 32, 2) void attend(
       const uint4* __restrict__ Q, const float* __restrict__ Q_SCALE, const Planes PLANES, uint4* __restrict__ OUT, float* __restrict__ OUT_SCALE,
       const int* __restrict__ TILES, int* NEXT, int tiles, int sets, int H, int W) {
    extern __shared__ __align__(128) char slots[];
    float4* scales = (float4*)(slots + SLOTS * SLOT);  // [slot][strip]
    int* list = (int*)(scales + SLOTS * UNIT);         // [HEADER + STRIPS]
    const char** plane_ = (const char**)(list + (HEADER + STRIPS + 1) / 2 * 2);
    int* item_ = (int*)(plane_ + MOST_PLANES), *arrived = item_ + 1, *done = arrived + SLOTS;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3, r = lane >> 2, piece = tid % D, part_of_unit = tid / D;
    const unsigned slots_at = shared_address(slots), scales_at = shared_address(scales);
    // For load_matrix: 16 keys with 32 bytes of their channels, and 16 channels with the 32 keys of two strips.
    // The values stay in lines of 128 bytes, as in the plane: scattered over the rows they arrive 2 times slower.
    const unsigned mine = place((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1), mine_values = SLOT / 2 + (lane >> 3 & 1) * STRIP_BYTES + ((lane & 7) + (lane >> 4) * 8) * 16;
    const unsigned to_values = SLOT / 2 + piece * 16 + part_of_unit * COPIES * STRIP_BYTES;
    // Lines of 128 bytes: a key of 128 channels, or with 64 channels keys of the unit's first and second half.
    auto to_keys = [&](int s) { return D == 128 ? s * STRIP_BYTES + place(piece >> 3, piece & 7) : s % (UNIT / 2) * 2048 + place(piece >> 2, s / (UNIT / 2) * 4 + (piece & 3)); };
    const int rows = (H + 3) / 4, columns = (W + 3) / 4, count = rows * columns;
    int planes = 0;
    UNROLL for (int i = 0; i < MOST_PLANES; ++i) {
        planes += PLANES.at[i] != nullptr;
        if (tid == i) plane_[i] = PLANES.at[i];
    }
    const int seen_rows = min(H, WINDOW_ROWS), seen_columns = min(W, WINDOW_COLUMNS);
    auto within = [](int v, int high) { return max(min(v, high), 0); };
    auto count_up = [&](int* counter) { KEEP_ORDER; if (lane == 0) atomicAdd(counter, 1); };
    auto wait_for = [&](const int* counter, int target) { while (*(const volatile int*)counter < target) {} KEEP_ORDER; };
    const Start start = start_of_sums();
    // Weights become bytes by adding this: then byte 1 of the bits is the weight, rounded after adding an
    // ordered dither over the strip's tokens (0 to 15 16ths, less 7.5 16ths), turned by an even number for the query.
    float pattern[4];
    UNROLL for (int i = 0; i < 4; ++i) {
        const int token = i / 2 * 8 + 2 * j + i % 2, turned = (int)(0x5D7F91B36E4CA280ull >> token * 4) + 2 * (0x37152640 >> r * 4);
        pattern[i] = 49152.f + ((turned & 15) + 0.5f) / 16.f;
    }
    for (;;) {
        if (tid == 0) {
            *item_ = atomicAdd(NEXT, 1);
            for (int i = 0; i < SLOTS; ++i) arrived[i] = done[i] = 0;
        }
        __syncthreads();
        const int item = *item_, items = tiles * sets * (HEADS / HEADS_TOGETHER);
        if (item >= items) {
            if (tid == 0 && item == items + (int)gridDim.x - 1) *NEXT = 0;  // the last one: for the next launch
            break;
        }
        const int first_head = item / (tiles * sets) * HEADS_TOGETHER, tile = item % (tiles * sets) / sets, kv_head = first_head / (HEADS / KV_HEADS);
        const int head = first_head + warp / TILE % HEADS_TOGETHER, frame = item % sets * FRAMES_TOGETHER + warp / TILE / HEADS_TOGETHER;
        for (int i = tid; i < HEADER + STRIPS; i += TILE_WARPS * 32) list[i] = TILES[tile * (HEADER + STRIPS) + i];
        __syncthreads();
        const int strip = list[warp % TILE], groups = list[TILE + 1] / UNIT;
        const bool busy = strip >= 0;
        const unsigned keys_from = kv_head * count * STRIP_BYTES + piece * 16, values_from = keys_from + KV_HEADS * count * STRIP_BYTES;
        const unsigned scales_from = 2 * KV_HEADS * count * STRIP_BYTES + kv_head * count * 16;
        auto load = [&](int plane, int group, int slot) {
            const char* from = plane_[plane];
            const unsigned to = slots_at + slot * SLOT;
            UNROLL for (int i = 0; i < COPIES; ++i) {
                const unsigned s = list[HEADER + group * UNIT + part_of_unit * COPIES + i] & 0xFFFF;
                copy16(to + to_keys(part_of_unit * COPIES + i), from + (keys_from + s * STRIP_BYTES));
                copy16(to + to_values + i * STRIP_BYTES, from + (values_from + s * STRIP_BYTES));
                if (piece == 0) copy16(scales_at + (slot * UNIT + part_of_unit * COPIES + i) * 16, from + (scales_from + s * 16));
            }
        };
        __syncthreads();
        load(0, 0, 0);
        COMMIT_COPIES;
        unsigned a[G][4];  // the queries
        int total[D / 8][4];
        float q_scale[2], weight[2] = {0.f, 0.f}, base[2] = {1e6f, 1e6f};
        // Where this lane's keys of the first strips are in the windows of its two queries.
        int below[2] = {0, 0}, beside = 0, high[2] = {0, 0}, broad = 0;
        if (busy) {
            const int y = strip / columns * 4 + r / 4, x = strip % columns * 4 + r % 4, y0 = list[TILE] >> 16, x0 = list[TILE] & 0xFFFF;
            UNROLL for (int h = 0; h < 2; ++h) {
                const int low = within(y + 2 * h - WINDOW_ROWS / 2, WHOLE ? H - seen_rows : H);
                below[h] = 4 * y0 + (j >> 1) - low;
                high[h] = WHOLE ? seen_rows : min(y + 2 * h + WINDOW_ROWS / 2, H) - low;
            }
            const int low = within(x - WINDOW_COLUMNS / 2, WHOLE ? W - seen_columns : W);
            beside = 4 * x0 + 2 * (j & 1) - low;
            broad = WHOLE ? seen_columns : min(x + WINDOW_COLUMNS / 2, W) - low;
            const size_t at = ((size_t)frame * HEADS + head) * count + strip;
            UNROLL for (int part = 0; part < G; ++part) {
                const uint4 q = Q[(at * G + part) * 32 + lane];
                a[part][0] = q.x; a[part][1] = q.y; a[part][2] = q.z; a[part][3] = q.w;
            }
            UNROLL for (int h = 0; h < 2; ++h) q_scale[h] = Q_SCALE[at * 16 + r + 8 * h] * SOFTMAX_SCALE;
        }
        UNROLL for (int n = 0; n < D / 8; ++n) UNROLL for (int i = 0; i < 4; ++i) total[n][i] = 0;

        // Half a unit: products with the 32 keys of two strips, softmax, products with their values.
        auto attend_half = [&](int group, int slot, int half) {
            const unsigned at = slots_at + slot * SLOT, from = at + half * 2 * STRIP_BYTES;
            int sum[4][4];  // [8 keys][row][2]
            UNROLL for (int q = 0; q < 2; ++q) UNROLL for (int part = 0; part < G; ++part) {
                unsigned b[4];
                load_matrix((D == 128 ? from : at) + (mine ^ (D == 128 ? part : half * 2 + part) << 5) + q * 2048, b);
                multiply_signed(sum[2 * q], a[part], b, part ? nullptr : &start);
                multiply_signed(sum[2 * q + 1], a[part], b + 2, part ? nullptr : &start);
            }
            // Keys that are not in a query's window do not count: MAGIC + the product becomes 0, whose weight is 0.
            if (list[HEADER + group * UNIT + half * 2 + 1] >> (16 + warp % TILE) & 1) {
                const unsigned where = list[HEADER + group * UNIT + half * 2], row = where >> 16 & 255, column = where >> 24;
                unsigned y[4], x[4];
                UNROLL for (int i = 0; i < 4; ++i) {
                    y[i] = (unsigned)(4 * row + below[i / 2] + 2 * (i % 2)) < (unsigned)(WHOLE ? seen_rows : high[i / 2]) ? ~0u : 0u;
                    x[i] = (unsigned)(8 * column + beside + 4 * (i / 2) + i % 2) < (unsigned)(WHOLE ? seen_columns : broad) ? ~0u : 0u;
                }
                UNROLL for (int i = 0; i < 4; ++i) UNROLL for (int k = 0; k < 4; ++k)  // keys 2 j + k % 2 + 8 (i % 2) of the strip i / 2
                    sum[i][k] &= y[k / 2 * 2 + i % 2] & x[i / 2 * 2 + k % 2];
            }
            float scale[2][2], offset[2][2], power[2], inverse[2];  // [h][q], [q]
            float top[2] = {-1e30f, -1e30f};
            UNROLL for (int q = 0; q < 2; ++q) {
                const float4 s = scales[slot * UNIT + half * 2 + q];
                power[q] = s.y;
                inverse[q] = s.z;
                UNROLL for (int h = 0; h < 2; ++h) {
                    const int* v = &sum[2 * q][2 * h], *w = &sum[2 * q + 1][2 * h];
                    const float most = fmaxf(fmaxf(__int_as_float(v[0]), __int_as_float(v[1])), fmaxf(__int_as_float(w[0]), __int_as_float(w[1])));
                    scale[h][q] = s.x * q_scale[h];
                    offset[h][q] = power[q] + base[h];
                    top[h] = fmaxf(top[h], fmaf(most - MAGIC, scale[h][q], offset[h][q]));
                }
            }
            if (__any_sync(ALL_LANES, top[0] > LOG2_252 || top[1] > LOG2_252)) {
                UNROLL for (int h = 0; h < 2; ++h) {
                    const float over = over_lanes(top[h], 1, 4) - LOG2_252;
                    if (__any_sync(ALL_LANES, over > 0.f)) {
                        const float down = over <= 0.f ? 0.f : base[h] > 1e5f ? over + 0.1f : ceilf(over);
                        const int shift = (int)fminf(down, 31.f);
                        base[h] -= down;
                        weight[h] *= exp2_(-down);
                        UNROLL for (int q = 0; q < 2; ++q) offset[h][q] = power[q] + base[h];
                        UNROLL for (int n = 0; n < D / 8; ++n) UNROLL for (int e = 0; e < 2; ++e) total[n][2 * h + e] >>= shift;
                    }
                }
            }
            unsigned p[2][2];
            UNROLL for (int q = 0; q < 2; ++q) {
                UNROLL for (int h = 0; h < 2; ++h) {
                    unsigned v[4];
                    UNROLL for (int i = 0; i < 4; ++i) v[i] = __float_as_uint(exp2_(fmaf(__int_as_float(sum[2 * q + i / 2][2 * h + i % 2]) - MAGIC, scale[h][q], offset[h][q])) + pattern[i]);
                    p[h][q] = __byte_perm(__byte_perm(v[0], v[1], 0x0051), __byte_perm(v[2], v[3], 0x0051), 0x5410);
                    weight[h] = fmaf((float)byte_sum(p[h][q], 0), inverse[q], weight[h]);
                }
            }
            const unsigned w[4] = {p[0][0], p[1][0], p[0][1], p[1][1]};
            UNROLL for (int c = 0; c < D / 16; ++c) {  // 16 channels
                unsigned b[4];
                load_matrix(from + mine_values + c * 256, b);
                multiply_unsigned(total[2 * c], w, b, nullptr);
                multiply_unsigned(total[2 * c + 1], w, b + 2, nullptr);
            }
        };
        WAIT_FOR_COPIES;
        count_up(arrived);
        // The units: of each group of strips all planes. ``target``: how many warps have been at the slot when
        // all are done with its unit.
        int plane = 0, group = 0, slot = 0, target = TILE_WARPS;
        for (int left = groups * planes; left > 0; --left) {
            const int next_slot = slot == SLOTS - 1 ? 0 : slot + 1, next_target = next_slot ? target : target + TILE_WARPS;
            const int next_plane = plane == planes - 1 ? 0 : plane + 1, next_group = next_plane ? group : group + 1;
            wait_for(arrived + slot, target);
            if (left > 1) { wait_for(done + next_slot, next_target - TILE_WARPS); load(next_plane, next_group, next_slot); }
            COMMIT_COPIES;
            if (busy) attend_half(group, slot, 0);
            WAIT_FOR_COPIES;
            count_up(arrived + next_slot);
            if (busy) attend_half(group, slot, 1);
            count_up(done + slot);
            plane = next_plane; group = next_group; slot = next_slot; target = next_target;
        }
        if (busy) UNROLL for (int h = 0; h < 2; ++h) {
            const int y = strip / columns * 4 + r / 4 + 2 * h, x = strip % columns * 4 + r % 4;
            const float all = sum_lanes(weight[h], 4);
            int most = 1;
            UNROLL for (int n = 0; n < D / 8; ++n) UNROLL for (int e = 0; e < 2; ++e) most = max(most, abs(total[n][2 * h + e]));
            const float largest = over_lanes((float)most, 1, 4), inverse = 127.f / largest;
            // From channels 8 n + 2 j + e to D / 4 of them in a row: every lane has 4 * R bytes for each of the 4.
            constexpr int R = D / 64;
            unsigned have[4][R], got[4][R];
            UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < R; ++i) {
                const int n = 2 * (R * k + i);
                have[k][i] = bytes4(rounded((float)total[n][2 * h], inverse), rounded((float)total[n][2 * h + 1], inverse),
                                    rounded((float)total[n + 1][2 * h], inverse), rounded((float)total[n + 1][2 * h + 1], inverse));
            }
            auto pick = [&](const unsigned (&v)[4][R], int k, int i) { return k & 2 ? (k & 1 ? v[3][i] : v[2][i]) : (k & 1 ? v[1][i] : v[0][i]); };
            unsigned from[4][R];  // [distance]
            UNROLL for (int d = 0; d < 4; ++d) UNROLL for (int i = 0; i < R; ++i) {
                const unsigned v = pick(have, j ^ d, i);
                from[d][i] = d ? __shfl_xor_sync(ALL_LANES, v, d) : v;
            }
            UNROLL for (int k = 0; k < 4; ++k) UNROLL for (int i = 0; i < R; ++i) got[k][i] = pick(from, j ^ k, i);
            if (x < W && y < H) {
                const size_t token = ((size_t)frame * H + y) * W + x;
                UNROLL for (int i = 0; i < R; ++i)
                    OUT[(token * HEADS + head) * (D / 16) + R * j + i] = make_uint4(
                        __byte_perm(got[0][i], got[1][i], 0x5410), __byte_perm(got[2][i], got[3][i], 0x5410),
                        __byte_perm(got[0][i], got[1][i], 0x7632), __byte_perm(got[2][i], got[3][i], 0x7632));
                if (j == 0) OUT_SCALE[token * HEADS + head] = largest / (127.f * all);
            }
        }
        __syncthreads();  // before the counters start again
    }
}


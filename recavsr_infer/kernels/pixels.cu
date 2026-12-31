// Added in this fork (2027-01-01). Licensed under the Apache License, Version 2.0,
// like the rest of ReCaVSR (see LICENSE).

// Between frames [H][W][3] and tokens [rows][columns][3][16][16], the pixels of 16x16 squares, color by color. The last
// rows and columns of squares may reach beyond the frame. A thread has a pixel of one token after another.
template <class Work> INLINE void share_tokens(int count, int rows, int columns, Work work) {
    for (int token = blockIdx.x; token < count; token += gridDim.x)
        work((size_t)token, token / columns % rows * 16 + (int)threadIdx.x / 16, token % columns * 16 + (int)threadIdx.x % 16);
}

// OUT: value - 128, in INT8 or as HALVES in FP16. Beyond the frame's edge come the pixels before it, mirrored, or where
// those are too few the edge itself.
extern "C" __global__ __launch_bounds__(256) void tokens(const unsigned char* __restrict__ FRAME, void* __restrict__ OUT, int rows, int columns, int H, int W, int halves) {
    const int below = rows * 16 - H < H ? 2 * H - 2 : -1, beside = columns * 16 - W < W ? 2 * W - 2 : -1;
    share_tokens(rows * columns, rows, columns, [&](size_t token, int y, int x) {
        if (y >= H) y = below < 0 ? H - 1 : below - y;
        if (x >= W) x = beside < 0 ? W - 1 : beside - x;
        const unsigned char* pixel = FRAME + ((size_t)y * W + x) * 3;
        UNROLL for (int color = 0; color < 3; ++color) {
            const int value = pixel[color] - 128;
            const size_t at = token * 768 + color * 256 + threadIdx.x;
            if (halves) ((u16*)OUT)[at] = (u16)pair16((float)value, 0.f);
            else ((signed char*)OUT)[at] = (signed char)value;
        }
    });
}

// From the last layer's FP16, -1 to 1, to finished frames with 1 at ``white``: in uint8, or DEEP in uint16.
extern "C" __global__ __launch_bounds__(256) void frames(const u16* __restrict__ TOKENS, void* __restrict__ OUT, int count, int rows, int columns, int H, int W, float white, int deep) {
    share_tokens(count * rows * columns, rows, columns, [&](size_t token, int y, int x) {
        if (y >= H || x >= W) return;
        const size_t at = ((token / (rows * columns) * H + y) * W + x) * 3;
        UNROLL for (int color = 0; color < 3; ++color) {
            const float v = from_pair16(TOKENS[token * 768 + color * 256 + threadIdx.x]).x;
            const unsigned value = __float2uint_rn((fminf(fmaxf(v, -1.f), 1.f) + 1.f) * (white / 2.f));
            if (deep) ((u16*)OUT)[at + color] = (u16)value;
            else ((unsigned char*)OUT)[at + color] = (unsigned char)value;
        }
    });
}

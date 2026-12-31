// Added in this fork (2026-12-31). Licensed under the Apache License, Version 2.0,
// like the rest of ReCaVSR (see LICENSE). From the RelayVSR fork's
// refvsr_inference/kernels/common.cu (Apache License 2.0).

typedef unsigned short u16;
#define WARPS 16  // of the kernels whose blocks have a whole processor
#define PER_PROCESSOR __launch_bounds__(WARPS * 32)
#define INLINE __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define ALL_LANES 0xFFFFFFFFu
#define MAGIC 12582912.f  // 1.5 * 2^23: for |n| < 2^22 the bits of MAGIC + n are MAGIC_BITS + n
#define MAGIC_BITS 0x4B400000
#define LOG2_255 7.9943534f
#define NEVER ((int)0xFF800000)  // -infinity
#define KEEP_ORDER asm volatile("" ::: "memory")

INLINE float to_float(unsigned bf16) { return __uint_as_float(bf16 << 16); }
INLINE unsigned pair(float low, float high) {  // two BF16
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(high), "f"(low));
    return r;
}
INLINE unsigned pair16(float low, float high) {  // two FP16
    unsigned r;
    asm("{ .reg .f16 a, b; cvt.rn.f16.f32 a, %1; cvt.rn.f16.f32 b, %2; mov.b32 %0, {a, b}; }" : "=r"(r) : "f"(low), "f"(high));
    return r;
}
INLINE float2 from_pair16(unsigned v) {
    float2 r;
    asm("{ .reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(r.x), "=f"(r.y) : "r"(v));
    return r;
}
INLINE float exp2_(float v) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
INLINE float tanh_(float v) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
INLINE float over_lanes(float v, int from, int to) {  // the highest of the lanes that differ in these bits
    for (int i = from; i < to; i *= 2) v = fmaxf(v, __shfl_xor_sync(ALL_LANES, v, i));
    return v;
}
INLINE float sum_lanes(float v, int to) {
    for (int i = 1; i < to; i *= 2) v += __shfl_xor_sync(ALL_LANES, v, i);
    return v;
}
// To whole numbers: their low bytes (two's complement) are those of the bits.
INLINE unsigned rounded(float v, float by) { return __float_as_uint(fmaf(v, by, MAGIC)); }
INLINE unsigned bytes4(unsigned a, unsigned b, unsigned c, unsigned d) {
    return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}

INLINE unsigned to_byte(float v) {  // rounded, 0...255
    unsigned r;
    asm("cvt.rni.u8.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}
INLINE unsigned byte_sum(unsigned v, unsigned sum) {
    unsigned r;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(v), "r"(0x01010101), "r"(sum));
    return r;
}

INLINE unsigned shared_address(const void* p) {
    unsigned address;
    asm volatile("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(address) : "l"(p));
    return address;
}
INLINE void copy16(unsigned to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to), "l"(from));
}
#define COMMIT_COPIES asm volatile("cp.async.commit_group;")
#define WAIT_FOR_COPIES asm volatile("cp.async.wait_group 0;")
// Where 16 bytes of a row are. Shuffled, so that ldmatrix, which reads 8 rows at once, finds them
// in different banks of the shared memory.
INLINE int place(int row, int piece) { return row * 128 + ((piece ^ (row & 7)) << 4); }
INLINE void load_matrix(unsigned address, unsigned* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
// A[16, 32] * B[32, 8]. Lane 4 r + j has the bytes 4 j ... 4 j + 3 of A's rows r (a[0]) and r + 8 (a[1]),
// and 16 bytes further those of a[2] and a[3]; of the product, the columns 2 j and 2 j + 1 of row r
// (sum[0], sum[1]) and of row r + 8 (sum[2], sum[3]). load_matrix gives it two B at once, from the
// address of row (lane & 7) + (lane >> 4) * 8 and byte ((lane >> 3) & 1) * 16.
// The sums start at MAGIC_BITS: they are the bits of MAGIC + the product. ``start``: these bits four times,
// from start_of_sums(), so that the compiler keeps them in registers instead of making them for each product.
struct Start { int v[4]; };
INLINE Start start_of_sums() {
    Start start;
    UNROLL for (int i = 0; i < 4; ++i) asm volatile("mov.b32 %0, 0x4B400000;" : "=r"(start.v[i]));
    return start;
}
#define MULTIPLY(NAME, TYPE)                                                                            \
INLINE void NAME(int* sum, const unsigned* a, const unsigned* b, const Start* start) {                  \
    if (start)                                                                                          \
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." TYPE ".s8.s32 "                           \
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"                        \
                     : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])                           \
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),                \
                       "r"(start->v[0]), "r"(start->v[1]), "r"(start->v[2]), "r"(start->v[3]));         \
    else                                                                                                \
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." TYPE ".s8.s32 "                           \
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"                            \
                     : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])                           \
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));               \
}
MULTIPLY(multiply_signed, "s8")
MULTIPLY(multiply_unsigned, "u8")

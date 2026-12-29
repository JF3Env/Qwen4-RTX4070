#pragma once

// x86-64 AVX2 / AVX-VNNI multi-token and dual-row K-quant dot products for ggml_cpu_moe_fast.
//
// Two-phase optimization history (i5-12600K, cpumoe3, 10 threads):
//   Baseline (scalar per-pair vec_dot in quants.c):
//     15 exp, 19 pairs: q4_K 0.474 ms (56.0 GB/s), q5_K 0.597 ms (54.3 GB/s), q6_K 0.686 ms (56.4 GB/s)
//     15 exp, 40 pairs: q4_K 0.648 ms (41.0 GB/s), q5_K 0.905 ms (35.8 GB/s), q6_K 0.847 ms (45.7 GB/s)
//      6 exp,  8 pairs: q4_K 0.211 ms (50.3 GB/s), q5_K 0.250 ms (52.0 GB/s), q6_K 0.284 ms (54.6 GB/s)
//
//   Phase 1 (high-level C++ AVX2 + AVX-VNNI intrinsics, commented below; GCC emitted 104 YMM + 87 XMM spills):
//     15 exp, 19 pairs: q4_K 0.470 ms (56.5 GB/s), q5_K 0.564 ms (57.5 GB/s), q6_K 0.684 ms (56.6 GB/s)
//     15 exp, 40 pairs: q4_K 0.524 ms (50.7 GB/s), q5_K 0.687 ms (47.2 GB/s), q6_K 0.698 ms (55.4 GB/s)
//      6 exp,  8 pairs: q4_K 0.191 ms (55.7 GB/s), q5_K 0.233 ms (55.8 GB/s), q6_K 0.279 ms (55.5 GB/s)
//
//   Phase 2 (active below): hand-scheduled x86-64 inline assembly (AVX2 + AVX-VNNI + F16C),
//     0 inner-loop YMM/XMM spills, single weight load per 32 bytes, .rodata constexpr constants,
//     direct memory-operand shuffles/broadcasts, and hoisted type dispatch:
//     15 exp, 19 pairs: q4_K 0.449 ms (59.2 GB/s), q5_K 0.550 ms (59.0 GB/s), q6_K 0.666 ms (58.1 GB/s)
//     15 exp, 40 pairs: q4_K 0.490 ms (54.2 GB/s), q5_K 0.586 ms (55.4 GB/s), q6_K 0.676 ms (57.2 GB/s)
//      6 exp,  8 pairs: q4_K 0.190 ms (56.0 GB/s), q5_K 0.229 ms (56.6 GB/s), q6_K 0.276 ms (56.2 GB/s)

#if defined(__x86_64__) && defined(__AVX2__)

#include "ggml-common.h"
#include "ggml-impl.h"

#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Verify struct layouts assumed by the x86-64 assembly offsets below.
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");
static_assert(offsetof(block_q4_K, scales) == 4,  "block_q4_K::scales offset mismatch");
static_assert(offsetof(block_q4_K, qs)     == 16, "block_q4_K::qs offset mismatch");

static_assert(sizeof(block_q5_K) == 176, "block_q5_K size mismatch");
static_assert(offsetof(block_q5_K, scales) == 4,  "block_q5_K::scales offset mismatch");
static_assert(offsetof(block_q5_K, qh)     == 16, "block_q5_K::qh offset mismatch");
static_assert(offsetof(block_q5_K, qs)     == 48, "block_q5_K::qs offset mismatch");

static_assert(sizeof(block_q6_K) == 210, "block_q6_K size mismatch");
static_assert(offsetof(block_q6_K, ql)     == 0,   "block_q6_K::ql offset mismatch");
static_assert(offsetof(block_q6_K, qh)     == 128, "block_q6_K::qh offset mismatch");
static_assert(offsetof(block_q6_K, scales) == 192, "block_q6_K::scales offset mismatch");
static_assert(offsetof(block_q6_K, d)      == 208, "block_q6_K::d offset mismatch");

static_assert(sizeof(block_q8_K) == 292, "block_q8_K size mismatch");
static_assert(offsetof(block_q8_K, d)     == 0,   "block_q8_K::d offset mismatch");
static_assert(offsetof(block_q8_K, qs)    == 4,   "block_q8_K::qs offset mismatch");
static_assert(offsetof(block_q8_K, bsums) == 260, "block_q8_K::bsums offset mismatch");

static inline float moe_fast_f16_to_f32(ggml_half h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return GGML_FP16_TO_FP32(h);
#endif
}

static inline void moe_fast_load_dm(const void * dm_ptr, float & d_out, float & dmin_out) {
    uint32_t raw;
    memcpy(&raw, dm_ptr, sizeof(raw));
#if defined(__F16C__)
    const __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128((int) raw));
    d_out    = _mm_cvtss_f32(f);
    dmin_out = _mm_cvtss_f32(_mm_movehdup_ps(f));
#else
    d_out    = GGML_FP16_TO_FP32((ggml_half) (raw & 0xFFFFu));
    dmin_out = GGML_FP16_TO_FP32((ggml_half) (raw >> 16));
#endif
}

static inline __m256i moe_fast_dpwssd(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
    return _mm256_dpwssd_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}

static inline float moe_fast_hsum_f32_8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline float moe_fast_hsum_f32_4(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline int32_t moe_fast_hsum_i32_4(__m128i v) {
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0x4E));
    v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0xB1));
    return _mm_cvtsi128_si32(v);
}

static inline void moe_fast_unpack_k4_scales(const uint8_t * scales_raw, uint32_t utmp[4]) {
    constexpr uint32_t kmask1 = 0x3f3f3f3f;
    constexpr uint32_t kmask2 = 0x0f0f0f0f;
    constexpr uint32_t kmask3 = 0x03030303;
    memcpy(utmp, scales_raw, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
}

static inline __m128i moe_fast_q6_scale_shuf(int i) {
    alignas(16) static constexpr uint8_t k_shuf[8][16] = {
        {  0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1 },
        {  2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3 },
        {  4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5 },
        {  6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7 },
        {  8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9 },
        { 10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11 },
        { 12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13 },
        { 14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15 },
    };
    return _mm_load_si128((const __m128i *) k_shuf[i]);
}

// ============================================================================
// Phase 1 C++ reference (commented out after Phase 2 x86-64 assembly rewrite;
// measured on i5-12600K cpumoe3:
//   15/19: q4_K 0.470 ms (56.5 GB/s), q5_K 0.564 ms (57.5 GB/s), q6_K 0.684 ms (56.6 GB/s)
//   15/40: q4_K 0.524 ms (50.7 GB/s), q5_K 0.687 ms (47.2 GB/s), q6_K 0.698 ms (55.4 GB/s)
//    6/ 8: q4_K 0.191 ms (55.7 GB/s), q5_K 0.233 ms (55.8 GB/s), q6_K 0.279 ms (55.5 GB/s))
//
// template <int NT>
// static inline void moe_fast_dot_q4_K_q8_K_n_cpp(int nb, const block_q4_K * x, const block_q8_K * const * ys, float * out) {
//     const __m256i m4 = _mm256_set1_epi8(0x0F);
//     __m256 acc[NT]; __m128 acc_m[NT];
//     for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
//     for (int i = 0; i < nb; ++i) {
//         float dx, dmin_raw; moe_fast_load_dm(&x[i], dx, dmin_raw); const float dmin = -dmin_raw;
//         uint32_t utmp[4]; moe_fast_unpack_k4_scales(x[i].scales, utmp);
//         const uint8_t * sc_bytes = (const uint8_t *) utmp;
//         const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
//         __m256i sumi[NT];
//         for (int t = 0; t < NT; ++t) {
//             const __m256i q8sums = _mm256_loadu_si256((const __m256i *) ys[t][i].bsums);
//             const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
//             acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(ys[t][i].d * dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), acc_m[t]);
//             sumi[t] = _mm256_setzero_si256();
//         }
//         for (int j = 0; j < QK_K/64; ++j) {
//             const __m256i sl = _mm256_set1_epi16((int16_t) sc_bytes[2*j+0]), sh = _mm256_set1_epi16((int16_t) sc_bytes[2*j+1]);
//             const __m256i b = _mm256_loadu_si256((const __m256i *) (x[i].qs + j*32));
//             const __m256i ql = _mm256_and_si256(b, m4), qh = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
//             for (int t = 0; t < NT; ++t) {
//                 sumi[t] = moe_fast_dpwssd(sumi[t], sl, _mm256_maddubs_epi16(ql, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64))));
//                 sumi[t] = moe_fast_dpwssd(sumi[t], sh, _mm256_maddubs_epi16(qh, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64 + 32))));
//             }
//         }
//         for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ys[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
//     }
//     for (int t = 0; t < NT; ++t) out[t] = moe_fast_hsum_f32_8(acc[t]) + moe_fast_hsum_f32_4(acc_m[t]);
// }
// (Same structure for Phase 1 q5_K_n_cpp, q6_K_n_cpp, and dot2_q{4,5,6}_K_cpp.)
// ============================================================================

#if defined(__AVXVNNI__) && defined(__F16C__)

// Aligned constant tables shared by the x86-64 inline assembly kernels.
struct moe_fast_x86_consts {
    alignas(32) uint8_t m0f[32];
    alignas(32) uint8_t m10[32];
    alignas(32) uint8_t m03[32];
    alignas(32) uint8_t m0c[32];
    alignas(32) uint8_t m30[32];
    alignas(32) uint8_t mc0[32];
    alignas(32) uint32_t neg_mask[8];
    alignas(32) uint8_t k4_shuf[8][32];
    alignas(16) uint8_t q6_shuf[8][16];
};

static constexpr moe_fast_x86_consts moe_fast_make_consts() {
    moe_fast_x86_consts v{};
    for (int i = 0; i < 32; ++i) {
        v.m0f[i] = 0x0F;
        v.m10[i] = 0x10;
        v.m03[i] = 0x03;
        v.m0c[i] = 0x0C;
        v.m30[i] = 0x30;
        v.mc0[i] = 0xC0;
    }
    for (int i = 0; i < 8; ++i) {
        v.neg_mask[i] = 0x80000000u;
    }
    for (int s = 0; s < 8; ++s) {
        for (int b = 0; b < 32; b += 2) {
            v.k4_shuf[s][b + 0] = (uint8_t) (2*s + 0);
            v.k4_shuf[s][b + 1] = (uint8_t) (2*s + 1);
        }
        for (int b = 0; b < 8; ++b) {
            v.q6_shuf[s][b + 0] = (uint8_t) (2*s + 0);
            v.q6_shuf[s][b + 8] = (uint8_t) (2*s + 1);
        }
    }
    return v;
}

alignas(32) static constexpr moe_fast_x86_consts k_moe_fast_consts = moe_fast_make_consts();

static inline const moe_fast_x86_consts & moe_fast_consts() {
    return k_moe_fast_consts;
}

// Offsets inside moe_fast_x86_consts for assembly memory operands.
static_assert(offsetof(moe_fast_x86_consts, m0f)      == 0,   "m0f offset");
static_assert(offsetof(moe_fast_x86_consts, m10)      == 32,  "m10 offset");
static_assert(offsetof(moe_fast_x86_consts, m03)      == 64,  "m03 offset");
static_assert(offsetof(moe_fast_x86_consts, m0c)      == 96,  "m0c offset");
static_assert(offsetof(moe_fast_x86_consts, m30)      == 128, "m30 offset");
static_assert(offsetof(moe_fast_x86_consts, mc0)      == 160, "mc0 offset");
static_assert(offsetof(moe_fast_x86_consts, neg_mask) == 192, "neg_mask offset");
static_assert(offsetof(moe_fast_x86_consts, k4_shuf)  == 224, "k4_shuf offset");
static_assert(offsetof(moe_fast_x86_consts, q6_shuf)  == 480, "q6_shuf offset");

// ---- Q4_K x86-64 AVX2 + AVX-VNNI assembly (zero inner-loop spills) ----
// Accumulates one superblock of Q4_K against NT in {1,2,3,4} Q8_K tokens.
// Register map (NT=4):
//   ymm0..ymm3 : sumi[0..3]
//   ymm4, ymm5 : q4_lo, q4_hi (loaded once per 32B)
//   ymm6       : duplicated 8x uint16_t scales
//   ymm7, ymm14: broadcast scale_l, scale_h
//   ymm8       : m0f (0x0F)
//   ymm9..ymm12: acc[0..3] (F32, pinned across all superblocks)
//   ymm13,ymm15: p16_l, p16_h scratch (dual-port VNNI ILP)
template <int NT>
static inline void moe_fast_dot_q4_K_q8_K_n(
        int nb, const block_q4_K * __restrict__ x,
        const block_q8_K * const * __restrict__ ys,
        float * __restrict__ out) {
    static_assert(NT >= 1 && NT <= 4, "NT must be 1..4");
    const moe_fast_x86_consts * c = &moe_fast_consts();
    const block_q8_K * y0 = ys[0];
    const block_q8_K * y1 = NT > 1 ? ys[1] : ys[0];
    const block_q8_K * y2 = NT > 2 ? ys[2] : ys[0];
    const block_q8_K * y3 = NT > 3 ? ys[3] : ys[0];

    alignas(32) float acc_out[4][8];
    alignas(16) float accm_out[4][4];
    for (int t = 0; t < NT; ++t) {
        accm_out[t][0] = accm_out[t][1] = accm_out[t][2] = accm_out[t][3] = 0.0f;
    }

    // Inline assembly runs the entire nb-superblock loop with acc[0..3] pinned in ymm9..ymm12.
    const int64_t nblocks = nb;
    int64_t cnt = nblocks;
    const block_q4_K * xp = x;

    // Emit one Q4_K 64-element group j in {0,1,2,3} for NT tokens.
    #define MOE_Q4_STEP(J, QS_OFF, Q8_LO, Q8_HI, SH_LO, SH_HI) \
        "vmovdqu " #QS_OFF "(%[x]), %%ymm4\n\t" \
        "vpshufb " #SH_LO "(%[c]), %%ymm6, %%ymm7\n\t" \
        "vpshufb " #SH_HI "(%[c]), %%ymm6, %%ymm14\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw " #Q8_LO "(%[y0]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y0]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm0\n\t"

    #define MOE_Q4_T1(Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[y1]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y1]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm1\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm1\n\t"

    #define MOE_Q4_T2(Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[y2]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y2]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm2\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm2\n\t"

    #define MOE_Q4_T3(Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[y3]), %%ymm4, %%ymm13\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y3]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm7, %%ymm3\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm3\n\t"

    // Unpack 12 bytes at 4(%[x]) into:
    //   ymm6  = duplicated 8x uint16_t scales
    //   xmm14 = 8x uint16_t mins
    // Clobbers eax, edx, ecx, r10d (allocated via temp inputs/outputs).
    uint32_t t0, t1, t2;

    if constexpr (NT == 1) {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            "vxorps %%xmm10, %%xmm10, %%xmm10\n\t"
            "1:\n\t"
            "prefetcht0 288(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"             // xmm5 = [dx, dmin_raw, ...]
            // unpack scales/mins
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"                    // eax = utmp[1]
            "andl $0x3f3f3f3f, %[t0]\n\t"              // t0  = utmp[0]
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t" // ymm6 = [sc, sc]
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"                    // t2  = utmp[3]
            "andl $0x3f3f3f3f, %[t1]\n\t"              // t1  = utmp[2]
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"           // xmm14 = mins16
            // acc_m[0] += (-dmin_raw * y0.d) * (mins16 . hadd(bsums))
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"   // xmm13 = -dmin_raw (all 4 lanes)
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm13\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd231ps %%xmm13, %%xmm0, %%xmm10\n\t"
            // inner 4 x 64
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448)
            // acc[0] += (dx * y0.d) * float(sumi0)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm5\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm5, %%ymm0, %%ymm9\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9, 0(%[acc])\n\t"
            "vmovaps %%xmm10, 0(%[accm])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10",
              "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 2) {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
            "vxorps %%xmm12, %%xmm12, %%xmm12\n\t"
            "1:\n\t"
            "prefetcht0 288(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"
            "andl $0x3f3f3f3f, %[t0]\n\t"
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"
            "andl $0x3f3f3f3f, %[t1]\n\t"
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
            // acc_m[0..1]
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd231ps %%xmm15, %%xmm0, %%xmm11\n\t"
            "vbroadcastss 0(%[y1]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y1]), %%xmm1\n\t"
            "vphaddw 276(%[y1]), %%xmm1, %%xmm1\n\t"
            "vpmaddwd %%xmm1, %%xmm14, %%xmm1\n\t"
            "vcvtdq2ps %%xmm1, %%xmm1\n\t"
            "vfmadd231ps %%xmm15, %%xmm1, %%xmm12\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256) MOE_Q4_T1(  4,  36)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320) MOE_Q4_T1( 68, 100)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384) MOE_Q4_T1(132, 164)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448) MOE_Q4_T1(196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,  0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%xmm11, 0(%[accm])\n\t"
            "vmovaps %%xmm12, 16(%[accm])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
              "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 3) {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "1:\n\t"
            "prefetcht0 288(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"
            "andl $0x3f3f3f3f, %[t0]\n\t"
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"
            "andl $0x3f3f3f3f, %[t1]\n\t"
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
            // acc_m[0..2] in memory
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd213ps 0(%[accm]), %%xmm15, %%xmm0\n\t"
            "vmovaps %%xmm0, 0(%[accm])\n\t"
            "vbroadcastss 0(%[y1]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y1]), %%xmm1\n\t"
            "vphaddw 276(%[y1]), %%xmm1, %%xmm1\n\t"
            "vpmaddwd %%xmm1, %%xmm14, %%xmm1\n\t"
            "vcvtdq2ps %%xmm1, %%xmm1\n\t"
            "vfmadd213ps 16(%[accm]), %%xmm15, %%xmm1\n\t"
            "vmovaps %%xmm1, 16(%[accm])\n\t"
            "vbroadcastss 0(%[y2]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y2]), %%xmm2\n\t"
            "vphaddw 276(%[y2]), %%xmm2, %%xmm2\n\t"
            "vpmaddwd %%xmm2, %%xmm14, %%xmm2\n\t"
            "vcvtdq2ps %%xmm2, %%xmm2\n\t"
            "vfmadd213ps 32(%[accm]), %%xmm15, %%xmm2\n\t"
            "vmovaps %%xmm2, 32(%[accm])\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256) MOE_Q4_T1(  4,  36) MOE_Q4_T2(  4,  36)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320) MOE_Q4_T1( 68, 100) MOE_Q4_T2( 68, 100)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384) MOE_Q4_T1(132, 164) MOE_Q4_T2(132, 164)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448) MOE_Q4_T1(196, 228) MOE_Q4_T2(196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%ymm11, 64(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm13", "ymm14", "ymm15"
        );
    } else {
        __asm__ __volatile__(
            "vmovdqa 0(%[c]), %%ymm8\n\t"
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
            "1:\n\t"
            "prefetcht0 288(%[x])\n\t"
            "movl 4(%[x]), %[t0]\n\t"
            "movl 8(%[x]), %[t1]\n\t"
            "movl 12(%[x]), %[t2]\n\t"
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "movl %[t0], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "movl %[t2], %%edx\n\t"
            "andl $0x0f0f0f0f, %%edx\n\t"
            "orl  %%edx, %%eax\n\t"
            "andl $0x3f3f3f3f, %[t0]\n\t"
            "vmovd %[t0], %%xmm6\n\t"
            "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
            "vpmovzxbw %%xmm6, %%xmm6\n\t"
            "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
            "movl %[t1], %%eax\n\t"
            "shrl $2, %%eax\n\t"
            "andl $0x30303030, %%eax\n\t"
            "shrl $4, %[t2]\n\t"
            "andl $0x0f0f0f0f, %[t2]\n\t"
            "orl  %%eax, %[t2]\n\t"
            "andl $0x3f3f3f3f, %[t1]\n\t"
            "vmovd %[t1], %%xmm14\n\t"
            "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
            "vpmovzxbw %%xmm14, %%xmm14\n\t"
            "vpshufd $0x55, %%xmm5, %%xmm13\n\t"
            "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
            // acc_m[0..3] in aligned stack array
            "vbroadcastss 0(%[y0]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y0]), %%xmm0\n\t"
            "vphaddw 276(%[y0]), %%xmm0, %%xmm0\n\t"
            "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t"
            "vcvtdq2ps %%xmm0, %%xmm0\n\t"
            "vfmadd213ps 0(%[accm]), %%xmm15, %%xmm0\n\t"
            "vmovaps %%xmm0, 0(%[accm])\n\t"
            "vbroadcastss 0(%[y1]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y1]), %%xmm1\n\t"
            "vphaddw 276(%[y1]), %%xmm1, %%xmm1\n\t"
            "vpmaddwd %%xmm1, %%xmm14, %%xmm1\n\t"
            "vcvtdq2ps %%xmm1, %%xmm1\n\t"
            "vfmadd213ps 16(%[accm]), %%xmm15, %%xmm1\n\t"
            "vmovaps %%xmm1, 16(%[accm])\n\t"
            "vbroadcastss 0(%[y2]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y2]), %%xmm2\n\t"
            "vphaddw 276(%[y2]), %%xmm2, %%xmm2\n\t"
            "vpmaddwd %%xmm2, %%xmm14, %%xmm2\n\t"
            "vcvtdq2ps %%xmm2, %%xmm2\n\t"
            "vfmadd213ps 32(%[accm]), %%xmm15, %%xmm2\n\t"
            "vmovaps %%xmm2, 32(%[accm])\n\t"
            "vbroadcastss 0(%[y3]), %%xmm15\n\t"
            "vmulps %%xmm15, %%xmm13, %%xmm15\n\t"
            "vmovdqu 260(%[y3]), %%xmm3\n\t"
            "vphaddw 276(%[y3]), %%xmm3, %%xmm3\n\t"
            "vpmaddwd %%xmm3, %%xmm14, %%xmm3\n\t"
            "vcvtdq2ps %%xmm3, %%xmm3\n\t"
            "vfmadd213ps 48(%[accm]), %%xmm15, %%xmm3\n\t"
            "vmovaps %%xmm3, 48(%[accm])\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
            "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
            MOE_Q4_STEP(0,  16,   4,  36, 224, 256) MOE_Q4_T1(  4,  36) MOE_Q4_T2(  4,  36) MOE_Q4_T3(  4,  36)
            MOE_Q4_STEP(1,  48,  68, 100, 288, 320) MOE_Q4_T1( 68, 100) MOE_Q4_T2( 68, 100) MOE_Q4_T3( 68, 100)
            MOE_Q4_STEP(2,  80, 132, 164, 352, 384) MOE_Q4_T1(132, 164) MOE_Q4_T2(132, 164) MOE_Q4_T3(132, 164)
            MOE_Q4_STEP(3, 112, 196, 228, 416, 448) MOE_Q4_T1(196, 228) MOE_Q4_T2(196, 228) MOE_Q4_T3(196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "vbroadcastss 0(%[y3]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm3, %%ymm3\n\t"
            "vfmadd231ps %%ymm4, %%ymm3, %%ymm12\n\t"
            "addq $144, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "addq $292, %[y3]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%ymm11, 64(%[acc])\n\t"
            "vmovaps %%ymm12, 96(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [y3] "+r"(y3), [cnt] "+r"(cnt),
              [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
            : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
            : "rax", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    }

    #undef MOE_Q4_STEP
    #undef MOE_Q4_T1
    #undef MOE_Q4_T2
    #undef MOE_Q4_T3

    for (int t = 0; t < NT; ++t) {
        out[t] = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[t])) + moe_fast_hsum_f32_4(_mm_load_ps(accm_out[t]));
    }
}

// ---- Q4_K dual-row (na == 1) x86-64 AVX2 + AVX-VNNI assembly ----
// Pins acc0/acc1 in ymm9/ymm10, accm0/accm1 in xmm11/xmm12, scales0/1 in ymm6/ymm7.
static inline void moe_fast_dot2_q4_K_q8_K(
        int nb,
        const block_q4_K * __restrict__ x0,
        const block_q4_K * __restrict__ x1,
        const block_q8_K * __restrict__ y,
        float * __restrict__ out0,
        float * __restrict__ out1) {
    const moe_fast_x86_consts * c = &moe_fast_consts();
    alignas(32) float acc_out[2][8];
    alignas(16) float accm_out[2][4];
    int64_t cnt = nb;
    const block_q4_K * xp0 = x0;
    const block_q4_K * xp1 = x1;
    const block_q8_K * yp  = y;
    uint32_t t0, t1, t2;

    #define MOE_Q4_DUAL_STEP(QS_OFF, Q8_LO, Q8_HI, SH_LO, SH_HI) \
        "vmovdqu " #Q8_LO "(%[y]), %%ymm2\n\t" \
        "vmovdqu " #Q8_HI "(%[y]), %%ymm3\n\t" \
        "vmovdqu " #QS_OFF "(%[x0]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpshufb " #SH_LO "(%[c]), %%ymm6, %%ymm13\n\t" \
        "vpshufb " #SH_HI "(%[c]), %%ymm6, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm14, %%ymm0\n\t" \
        "vmovdqu " #QS_OFF "(%[x1]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpshufb " #SH_LO "(%[c]), %%ymm7, %%ymm13\n\t" \
        "vpshufb " #SH_HI "(%[c]), %%ymm7, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm13, %%ymm1\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm14, %%ymm1\n\t"

    __asm__ __volatile__(
        "vmovdqa 0(%[c]), %%ymm8\n\t"
        "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "vxorps %%xmm11, %%xmm11, %%xmm11\n\t"
        "vxorps %%xmm12, %%xmm12, %%xmm12\n\t"
        "1:\n\t"
        "prefetcht0 288(%[x0])\n\t"
        "prefetcht0 288(%[x1])\n\t"
        // q8s = hadd(y.bsums) in xmm15
        "vmovdqu 260(%[y]), %%xmm15\n\t"
        "vphaddw 276(%[y]), %%xmm15, %%xmm15\n\t"
        // unpack x0 scales -> ymm6, mins -> xmm14
        "movl 4(%[x0]), %[t0]\n\t"
        "movl 8(%[x0]), %[t1]\n\t"
        "movl 12(%[x0]), %[t2]\n\t"
        "movl %[t0], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "movl %[t2], %%edx\n\t"
        "andl $0x0f0f0f0f, %%edx\n\t"
        "orl  %%edx, %%eax\n\t"
        "andl $0x3f3f3f3f, %[t0]\n\t"
        "vmovd %[t0], %%xmm6\n\t"
        "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t"
        "vpmovzxbw %%xmm6, %%xmm6\n\t"
        "vinserti128 $1, %%xmm6, %%ymm6, %%ymm6\n\t"
        "movl %[t1], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "shrl $4, %[t2]\n\t"
        "andl $0x0f0f0f0f, %[t2]\n\t"
        "orl  %%eax, %[t2]\n\t"
        "andl $0x3f3f3f3f, %[t1]\n\t"
        "vmovd %[t1], %%xmm14\n\t"
        "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vmovd 0(%[x0]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vpshufd $0x55, %%xmm4, %%xmm13\n\t"
        "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
        "vbroadcastss 0(%[y]), %%xmm5\n\t"
        "vmulps %%xmm5, %%xmm13, %%xmm13\n\t"
        "vpmaddwd %%xmm15, %%xmm14, %%xmm0\n\t"
        "vcvtdq2ps %%xmm0, %%xmm0\n\t"
        "vfmadd231ps %%xmm13, %%xmm0, %%xmm11\n\t"
        // unpack x1 scales -> ymm7, mins -> xmm14
        "movl 4(%[x1]), %[t0]\n\t"
        "movl 8(%[x1]), %[t1]\n\t"
        "movl 12(%[x1]), %[t2]\n\t"
        "movl %[t0], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "movl %[t2], %%edx\n\t"
        "andl $0x0f0f0f0f, %%edx\n\t"
        "orl  %%edx, %%eax\n\t"
        "andl $0x3f3f3f3f, %[t0]\n\t"
        "vmovd %[t0], %%xmm7\n\t"
        "vpinsrd $1, %%eax, %%xmm7, %%xmm7\n\t"
        "vpmovzxbw %%xmm7, %%xmm7\n\t"
        "vinserti128 $1, %%xmm7, %%ymm7, %%ymm7\n\t"
        "movl %[t1], %%eax\n\t"
        "shrl $2, %%eax\n\t"
        "andl $0x30303030, %%eax\n\t"
        "shrl $4, %[t2]\n\t"
        "andl $0x0f0f0f0f, %[t2]\n\t"
        "orl  %%eax, %[t2]\n\t"
        "andl $0x3f3f3f3f, %[t1]\n\t"
        "vmovd %[t1], %%xmm14\n\t"
        "vpinsrd $1, %[t2], %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vmovd 0(%[x1]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vpshufd $0x55, %%xmm4, %%xmm13\n\t"
        "vxorps 192(%[c]), %%xmm13, %%xmm13\n\t"
        "vmulps %%xmm5, %%xmm13, %%xmm13\n\t"
        "vpmaddwd %%xmm15, %%xmm14, %%xmm1\n\t"
        "vcvtdq2ps %%xmm1, %%xmm1\n\t"
        "vfmadd231ps %%xmm13, %%xmm1, %%xmm12\n\t"
        // inner 4 x 64
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        MOE_Q4_DUAL_STEP( 16,   4,  36, 224, 256)
        MOE_Q4_DUAL_STEP( 48,  68, 100, 288, 320)
        MOE_Q4_DUAL_STEP( 80, 132, 164, 352, 384)
        MOE_Q4_DUAL_STEP(112, 196, 228, 416, 448)
        // scale and accumulate into ymm9, ymm10
        "vbroadcastss 0(%[y]), %%ymm5\n\t"
        "vmovd 0(%[x0]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t"
        "vcvtdq2ps %%ymm0, %%ymm0\n\t"
        "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
        "vmovd 0(%[x1]), %%xmm4\n\t"
        "vcvtph2ps %%xmm4, %%xmm4\n\t"
        "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t"
        "vcvtdq2ps %%ymm1, %%ymm1\n\t"
        "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
        "addq $144, %[x0]\n\t"
        "addq $144, %[x1]\n\t"
        "addq $292, %[y]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vmovaps %%ymm9,   0(%[acc])\n\t"
        "vmovaps %%ymm10, 32(%[acc])\n\t"
        "vmovaps %%xmm11,  0(%[accm])\n\t"
        "vmovaps %%xmm12, 16(%[accm])\n\t"
        : [x0] "+r"(xp0), [x1] "+r"(xp1), [y] "+r"(yp), [cnt] "+r"(cnt),
          [t0] "=&r"(t0), [t1] "=&r"(t1), [t2] "=&r"(t2)
        : [c] "r"(c), [acc] "r"(acc_out), [accm] "r"(accm_out)
        : "rax", "rdx", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
          "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
    );

    #undef MOE_Q4_DUAL_STEP

    *out0 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[0])) + moe_fast_hsum_f32_4(_mm_load_ps(accm_out[0]));
    *out1 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[1])) + moe_fast_hsum_f32_4(_mm_load_ps(accm_out[1]));
}

// ---- Q5_K x86-64 AVX2 + AVX-VNNI assembly (zero inner-loop spills) ----
// Register map (NT=4):
//   ymm0..ymm3 : sumi[0..3]
//   ymm4, ymm5 : q5_0, q5_1 (loaded ONCE from qs, high bits from hbits)
//   ymm6       : hbits (32B loaded ONCE per superblock)
//   ymm7, ymm14: scale_0, scale_1 (vpbroadcastw from aligned sc16[8])
//   ymm8       : m0f (0x0F)
//   ymm9..ymm12: acc[0..3] (F32, pinned across all superblocks)
//   ymm13      : m10 (0x10)
//   ymm15      : p16 scratch
template <int NT>
static inline void moe_fast_dot_q5_K_q8_K_n(
        int nb, const block_q5_K * __restrict__ x,
        const block_q8_K * const * __restrict__ ys,
        float * __restrict__ out) {
    static_assert(NT >= 1 && NT <= 4, "NT must be 1..4");
    const moe_fast_x86_consts * c = &moe_fast_consts();
    const block_q8_K * y0 = ys[0];
    const block_q8_K * y1 = NT > 1 ? ys[1] : ys[0];
    const block_q8_K * y2 = NT > 2 ? ys[2] : ys[0];
    const block_q8_K * y3 = NT > 3 ? ys[3] : ys[0];

    struct alignas(32) q5_buf_t {
        float acc[4][8];
        float summs[4];
        uint16_t sc16[8];
    } buf;
    static_assert(offsetof(q5_buf_t, acc)   == 0,   "acc offset");
    static_assert(offsetof(q5_buf_t, summs) == 128, "summs offset");
    static_assert(offsetof(q5_buf_t, sc16)  == 144, "sc16 offset");
    buf.summs[0] = 0.0f; buf.summs[1] = 0.0f; buf.summs[2] = 0.0f; buf.summs[3] = 0.0f;
    int64_t cnt = nb;
    const block_q5_K * xp = x;

    // Unpack 64 5-bit weights (single load of 32B qs), load scale_0 & scale_1 via vpbroadcastw, run token 0.
    #define MOE_Q5_UNPACK_AND_T0(QS_OFF, Q8_LO, Q8_HI, SC0_OFF, SC1_OFF, HI0_OP, HI1_OP) \
        "vmovdqu " #QS_OFF "(%[x]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        HI0_OP \
        "vpand %%ymm13, %%ymm7, %%ymm7\n\t" \
        "vpor  %%ymm7, %%ymm4, %%ymm4\n\t" \
        HI1_OP \
        "vpand %%ymm13, %%ymm14, %%ymm14\n\t" \
        "vpor  %%ymm14, %%ymm5, %%ymm5\n\t" \
        "vpbroadcastw " #SC0_OFF "(%[buf]), %%ymm7\n\t" \
        "vpbroadcastw " #SC1_OFF "(%[buf]), %%ymm14\n\t" \
        "vpmaddubsw " #Q8_LO "(%[y0]), %%ymm4, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm7, %%ymm0\n\t" \
        "vpmaddubsw " #Q8_HI "(%[y0]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%ymm0\n\t"

    #define MOE_Q5_T(YREG, ACCREG, Q8_LO, Q8_HI) \
        "vpmaddubsw " #Q8_LO "(%[" #YREG "]), %%ymm4, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm7, %%" #ACCREG "\n\t" \
        "vpmaddubsw " #Q8_HI "(%[" #YREG "]), %%ymm5, %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm14, %%" #ACCREG "\n\t"

    #define MOE_Q5_MIN_T(YREG, SUM_OFF) \
        "vmovdqu 260(%[" #YREG "]), %%xmm0\n\t" \
        "vphaddw 276(%[" #YREG "]), %%xmm0, %%xmm0\n\t" \
        "vpmaddwd %%xmm0, %%xmm14, %%xmm0\n\t" \
        "vpshufd $0x4e, %%xmm0, %%xmm4\n\t" \
        "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t" \
        "vpshufd $0xb1, %%xmm0, %%xmm4\n\t" \
        "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t" \
        "vcvtdq2ps %%xmm0, %%xmm0\n\t" \
        "vmulss 0(%[" #YREG "]), %%xmm15, %%xmm4\n\t" \
        "vfmadd213ss " #SUM_OFF "(%[buf]), %%xmm4, %%xmm0\n\t" \
        "vmovss %%xmm0, " #SUM_OFF "(%[buf])\n\t"

    #define MOE_Q5_PREAMBLE \
        "prefetcht0 352(%[x])\n\t" \
        "movl 4(%[x]), %%eax\n\t" \
        "movl %%eax, %%ecx\n\t" \
        "andl $0x3f3f3f3f, %%ecx\n\t" \
        "shrl $2, %%eax\n\t" \
        "andl $0x30303030, %%eax\n\t" \
        "movl 12(%[x]), %%edx\n\t" \
        "andl $0x0f0f0f0f, %%edx\n\t" \
        "orl  %%edx, %%eax\n\t" \
        "vmovd %%ecx, %%xmm6\n\t" \
        "vpinsrd $1, %%eax, %%xmm6, %%xmm6\n\t" \
        "vpmovzxbw %%xmm6, %%xmm6\n\t" \
        "vmovdqa %%xmm6, 144(%[buf])\n\t" \
        "movl 8(%[x]), %%eax\n\t" \
        "movl %%eax, %%ecx\n\t" \
        "andl $0x3f3f3f3f, %%ecx\n\t" \
        "shrl $2, %%eax\n\t" \
        "andl $0x30303030, %%eax\n\t" \
        "movl 12(%[x]), %%edx\n\t" \
        "shrl $4, %%edx\n\t" \
        "andl $0x0f0f0f0f, %%edx\n\t" \
        "orl  %%eax, %%edx\n\t" \
        "vmovd %%ecx, %%xmm14\n\t" \
        "vpinsrd $1, %%edx, %%xmm14, %%xmm14\n\t" \
        "vpmovzxbw %%xmm14, %%xmm14\n\t" \
        "vmovd 0(%[x]), %%xmm5\n\t" \
        "vcvtph2ps %%xmm5, %%xmm5\n\t" \
        "vpshufd $0x55, %%xmm5, %%xmm15\n\t" \
        "vxorps 192(%[c]), %%xmm15, %%xmm15\n\t"

    if constexpr (NT == 1) {
        __asm__ __volatile__(
            "vmovdqa  0(%[c]), %%ymm8\n\t"
            "vmovdqa 32(%[c]), %%ymm13\n\t"
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            "1:\n\t"
            MOE_Q5_PREAMBLE
            MOE_Q5_MIN_T(y0, 128)
            "vmovdqu 16(%[x]), %%ymm6\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t")
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t")
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t")
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t")
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "addq $176, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9, 0(%[buf])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [cnt] "+r"(cnt)
            : [c] "r"(c), [buf] "r"(&buf)
            : "rax", "rcx", "rdx", "cc", "memory",
              "ymm0", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
              "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 2) {
        __asm__ __volatile__(
            "vmovdqa  0(%[c]), %%ymm8\n\t"
            "vmovdqa 32(%[c]), %%ymm13\n\t"
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "1:\n\t"
            MOE_Q5_PREAMBLE
            MOE_Q5_MIN_T(y0, 128)
            MOE_Q5_MIN_T(y1, 132)
            "vmovdqu 16(%[x]), %%ymm6\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,   4,  36)
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,  68, 100)
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 132, 164)
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "addq $176, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[buf])\n\t"
            "vmovaps %%ymm10, 32(%[buf])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [cnt] "+r"(cnt)
            : [c] "r"(c), [buf] "r"(&buf)
            : "rax", "rcx", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 3) {
        __asm__ __volatile__(
            "vmovdqa  0(%[c]), %%ymm8\n\t"
            "vmovdqa 32(%[c]), %%ymm13\n\t"
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "1:\n\t"
            MOE_Q5_PREAMBLE
            MOE_Q5_MIN_T(y0, 128)
            MOE_Q5_MIN_T(y1, 132)
            MOE_Q5_MIN_T(y2, 136)
            "vmovdqu 16(%[x]), %%ymm6\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,   4,  36) MOE_Q5_T(y2, ymm2,   4,  36)
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,  68, 100) MOE_Q5_T(y2, ymm2,  68, 100)
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 132, 164) MOE_Q5_T(y2, ymm2, 132, 164)
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 196, 228) MOE_Q5_T(y2, ymm2, 196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "addq $176, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[buf])\n\t"
            "vmovaps %%ymm10, 32(%[buf])\n\t"
            "vmovaps %%ymm11, 64(%[buf])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [cnt] "+r"(cnt)
            : [c] "r"(c), [buf] "r"(&buf)
            : "rax", "rcx", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm13", "ymm14", "ymm15"
        );
    } else {
        __asm__ __volatile__(
            "vmovdqa  0(%[c]), %%ymm8\n\t"
            "vmovdqa 32(%[c]), %%ymm13\n\t"
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
            "1:\n\t"
            MOE_Q5_PREAMBLE
            MOE_Q5_MIN_T(y0, 128)
            MOE_Q5_MIN_T(y1, 132)
            MOE_Q5_MIN_T(y2, 136)
            MOE_Q5_MIN_T(y3, 140)
            "vmovdqu 16(%[x]), %%ymm6\n\t"
            "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
            "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
            "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
            "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
            MOE_Q5_UNPACK_AND_T0( 48,   4,  36, 144, 146, "vpsllw $4, %%ymm6, %%ymm7\n\t", "vpsllw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,   4,  36) MOE_Q5_T(y2, ymm2,   4,  36) MOE_Q5_T(y3, ymm3,   4,  36)
            MOE_Q5_UNPACK_AND_T0( 80,  68, 100, 148, 150, "vpsllw $2, %%ymm6, %%ymm7\n\t", "vpsllw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1,  68, 100) MOE_Q5_T(y2, ymm2,  68, 100) MOE_Q5_T(y3, ymm3,  68, 100)
            MOE_Q5_UNPACK_AND_T0(112, 132, 164, 152, 154, "vmovdqa %%ymm6, %%ymm7\n\t",    "vpsrlw $1, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 132, 164) MOE_Q5_T(y2, ymm2, 132, 164) MOE_Q5_T(y3, ymm3, 132, 164)
            MOE_Q5_UNPACK_AND_T0(144, 196, 228, 156, 158, "vpsrlw $2, %%ymm6, %%ymm7\n\t", "vpsrlw $3, %%ymm6, %%ymm14\n\t") MOE_Q5_T(y1, ymm1, 196, 228) MOE_Q5_T(y2, ymm2, 196, 228) MOE_Q5_T(y3, ymm3, 196, 228)
            "vmovd 0(%[x]), %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "vbroadcastss 0(%[y3]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm3, %%ymm3\n\t"
            "vfmadd231ps %%ymm4, %%ymm3, %%ymm12\n\t"
            "addq $176, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "addq $292, %[y3]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[buf])\n\t"
            "vmovaps %%ymm10, 32(%[buf])\n\t"
            "vmovaps %%ymm11, 64(%[buf])\n\t"
            "vmovaps %%ymm12, 96(%[buf])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [y3] "+r"(y3), [cnt] "+r"(cnt)
            : [c] "r"(c), [buf] "r"(&buf)
            : "rax", "rcx", "rdx", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    }

    #undef MOE_Q5_UNPACK_AND_T0
    #undef MOE_Q5_T
    #undef MOE_Q5_MIN_T
    #undef MOE_Q5_PREAMBLE

    for (int t = 0; t < NT; ++t) {
        out[t] = moe_fast_hsum_f32_8(_mm256_load_ps(buf.acc[t])) + buf.summs[t];
    }
}

// ---- Q5_K dual-row (na == 1) x86-64 AVX2 + AVX-VNNI assembly ----
// Shares Q8_K loads (ymm2, ymm3) across two weight rows; zero YMM spills.
static inline void moe_fast_dot2_q5_K_q8_K(
        int nb,
        const block_q5_K * __restrict__ x0,
        const block_q5_K * __restrict__ x1,
        const block_q8_K * __restrict__ y,
        float * __restrict__ out0,
        float * __restrict__ out1) {
    const moe_fast_x86_consts * c = &moe_fast_consts();
    struct alignas(32) q5_dual_buf_t {
        float acc[2][8];
        float summs[2];
        uint16_t pad[4];
        uint16_t sc0[8];
        uint16_t sc1[8];
    } buf;
    static_assert(offsetof(q5_dual_buf_t, acc)   == 0,  "acc offset");
    static_assert(offsetof(q5_dual_buf_t, summs) == 64, "summs offset");
    static_assert(offsetof(q5_dual_buf_t, sc0)   == 80, "sc0 offset");
    static_assert(offsetof(q5_dual_buf_t, sc1)   == 96, "sc1 offset");
    buf.summs[0] = 0.0f; buf.summs[1] = 0.0f;
    int64_t cnt = nb;
    const block_q5_K * xp0 = x0;
    const block_q5_K * xp1 = x1;
    const block_q8_K * yp  = y;

    #define MOE_Q5_DUAL_STEP(QS_OFF, Q8_LO, Q8_HI, SC0_OFF, SC1_OFF, SC0B_OFF, SC1B_OFF, HI0_A, HI1_A, HI0_B, HI1_B) \
        "vmovdqu " #Q8_LO "(%[y]), %%ymm2\n\t" \
        "vmovdqu " #Q8_HI "(%[y]), %%ymm3\n\t" \
        "vmovdqu " #QS_OFF "(%[x0]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        HI0_A "vpand %%ymm13, %%ymm14, %%ymm14\n\t" "vpor %%ymm14, %%ymm4, %%ymm4\n\t" \
        HI1_A "vpand %%ymm13, %%ymm15, %%ymm15\n\t" "vpor %%ymm15, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpbroadcastw " #SC0_OFF "(%[buf]), %%ymm14\n\t" \
        "vpbroadcastw " #SC1_OFF "(%[buf]), %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm14, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm15, %%ymm0\n\t" \
        "vmovdqu " #QS_OFF "(%[x1]), %%ymm4\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm5\n\t" \
        "vpand %%ymm8, %%ymm4, %%ymm4\n\t" \
        "vpand %%ymm8, %%ymm5, %%ymm5\n\t" \
        HI0_B "vpand %%ymm13, %%ymm14, %%ymm14\n\t" "vpor %%ymm14, %%ymm4, %%ymm4\n\t" \
        HI1_B "vpand %%ymm13, %%ymm15, %%ymm15\n\t" "vpor %%ymm15, %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm2, %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3, %%ymm5, %%ymm5\n\t" \
        "vpbroadcastw " #SC0B_OFF "(%[buf]), %%ymm14\n\t" \
        "vpbroadcastw " #SC1B_OFF "(%[buf]), %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm14, %%ymm1\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm15, %%ymm1\n\t"

    __asm__ __volatile__(
        "vmovdqa  0(%[c]), %%ymm8\n\t"
        "vmovdqa 32(%[c]), %%ymm13\n\t"
        "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "1:\n\t"
        "prefetcht0 352(%[x0])\n\t"
        "prefetcht0 352(%[x1])\n\t"
        "vmovdqu 260(%[y]), %%xmm12\n\t"
        "vphaddw 276(%[y]), %%xmm12, %%xmm12\n\t"
        // x0 scales + min
        "movl 4(%[x0]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x0]), %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%edx, %%eax\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%eax, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t" "vmovdqa %%xmm14, 80(%[buf])\n\t"
        "movl 8(%[x0]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x0]), %%edx\n\t" "shrl $4, %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%eax, %%edx\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%edx, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vpmaddwd %%xmm12, %%xmm14, %%xmm0\n\t"
        "vpshufd $0x4e, %%xmm0, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t"
        "vpshufd $0xb1, %%xmm0, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm0, %%xmm0\n\t"
        "vcvtdq2ps %%xmm0, %%xmm0\n\t"
        "vmovd 0(%[x0]), %%xmm15\n\t" "vcvtph2ps %%xmm15, %%xmm15\n\t"
        "vpshufd $0x55, %%xmm15, %%xmm4\n\t" "vxorps 192(%[c]), %%xmm4, %%xmm4\n\t"
        "vmulss 0(%[y]), %%xmm4, %%xmm4\n\t"
        "vfmadd213ss 64(%[buf]), %%xmm4, %%xmm0\n\t" "vmovss %%xmm0, 64(%[buf])\n\t"
        // x1 scales + min
        "movl 4(%[x1]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x1]), %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%edx, %%eax\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%eax, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t" "vmovdqa %%xmm14, 96(%[buf])\n\t"
        "movl 8(%[x1]), %%eax\n\t" "movl %%eax, %%ecx\n\t" "andl $0x3f3f3f3f, %%ecx\n\t"
        "shrl $2, %%eax\n\t" "andl $0x30303030, %%eax\n\t"
        "movl 12(%[x1]), %%edx\n\t" "shrl $4, %%edx\n\t" "andl $0x0f0f0f0f, %%edx\n\t" "orl %%eax, %%edx\n\t"
        "vmovd %%ecx, %%xmm14\n\t" "vpinsrd $1, %%edx, %%xmm14, %%xmm14\n\t"
        "vpmovzxbw %%xmm14, %%xmm14\n\t"
        "vpmaddwd %%xmm12, %%xmm14, %%xmm1\n\t"
        "vpshufd $0x4e, %%xmm1, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm1, %%xmm1\n\t"
        "vpshufd $0xb1, %%xmm1, %%xmm4\n\t" "vpaddd %%xmm4, %%xmm1, %%xmm1\n\t"
        "vcvtdq2ps %%xmm1, %%xmm1\n\t"
        "vmovd 0(%[x1]), %%xmm15\n\t" "vcvtph2ps %%xmm15, %%xmm15\n\t"
        "vpshufd $0x55, %%xmm15, %%xmm4\n\t" "vxorps 192(%[c]), %%xmm4, %%xmm4\n\t"
        "vmulss 0(%[y]), %%xmm4, %%xmm4\n\t"
        "vfmadd213ss 68(%[buf]), %%xmm4, %%xmm1\n\t" "vmovss %%xmm1, 68(%[buf])\n\t"
        // load hbits for x0 (ymm6) and x1 (ymm7)
        "vmovdqu 16(%[x0]), %%ymm6\n\t"
        "vmovdqu 16(%[x1]), %%ymm7\n\t"
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        MOE_Q5_DUAL_STEP( 48,   4,  36, 80, 82,  96,  98, "vpsllw $4, %%ymm6, %%ymm14\n\t", "vpsllw $3, %%ymm6, %%ymm15\n\t", "vpsllw $4, %%ymm7, %%ymm14\n\t", "vpsllw $3, %%ymm7, %%ymm15\n\t")
        MOE_Q5_DUAL_STEP( 80,  68, 100, 84, 86, 100, 102, "vpsllw $2, %%ymm6, %%ymm14\n\t", "vpsllw $1, %%ymm6, %%ymm15\n\t", "vpsllw $2, %%ymm7, %%ymm14\n\t", "vpsllw $1, %%ymm7, %%ymm15\n\t")
        MOE_Q5_DUAL_STEP(112, 132, 164, 88, 90, 104, 106, "vmovdqa %%ymm6, %%ymm14\n\t",    "vpsrlw $1, %%ymm6, %%ymm15\n\t", "vmovdqa %%ymm7, %%ymm14\n\t",    "vpsrlw $1, %%ymm7, %%ymm15\n\t")
        MOE_Q5_DUAL_STEP(144, 196, 228, 92, 94, 108, 110, "vpsrlw $2, %%ymm6, %%ymm14\n\t", "vpsrlw $3, %%ymm6, %%ymm15\n\t", "vpsrlw $2, %%ymm7, %%ymm14\n\t", "vpsrlw $3, %%ymm7, %%ymm15\n\t")
        "vbroadcastss 0(%[y]), %%ymm5\n\t"
        "vmovd 0(%[x0]), %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm0, %%ymm0\n\t" "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
        "vmovd 0(%[x1]), %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm1, %%ymm1\n\t" "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
        "addq $176, %[x0]\n\t"
        "addq $176, %[x1]\n\t"
        "addq $292, %[y]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vmovaps %%ymm9,   0(%[buf])\n\t"
        "vmovaps %%ymm10, 32(%[buf])\n\t"
        : [x0] "+r"(xp0), [x1] "+r"(xp1), [y] "+r"(yp), [cnt] "+r"(cnt)
        : [c] "r"(c), [buf] "r"(&buf)
        : "rax", "rcx", "rdx", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
          "ymm9", "ymm10", "ymm12", "ymm13", "ymm14", "ymm15"
    );

    #undef MOE_Q5_DUAL_STEP

    *out0 = moe_fast_hsum_f32_8(_mm256_load_ps(buf.acc[0])) + buf.summs[0];
    *out1 = moe_fast_hsum_f32_8(_mm256_load_ps(buf.acc[1])) + buf.summs[1];
}

// ---- Q6_K x86-64 AVX2 + AVX-VNNI assembly (zero inner-loop spills) ----
// Register map (NT=4):
//   ymm0..ymm3 : sumi[0..3] (initialized to -q8sclsub)
//   ymm4..ymm7 : q6_0, q6_1, q6_2, q6_3 (all 4 unpacked simultaneously per half-superblock!)
//   xmm8       : scales[16] (int8_t)
//   ymm9..ymm12: acc[0..3] (F32, pinned across all superblocks)
//   ymm13      : sc_k (sign-extended int16_t scales for current quarter)
//   ymm14,ymm15: p16 scratch (dual-token interleaved ILP!)
template <int NT>
static inline void moe_fast_dot_q6_K_q8_K_n(
        int nb, const block_q6_K * __restrict__ x,
        const block_q8_K * const * __restrict__ ys,
        float * __restrict__ out) {
    static_assert(NT >= 1 && NT <= 4, "NT must be 1..4");
    const moe_fast_x86_consts * c = &moe_fast_consts();
    const block_q8_K * y0 = ys[0];
    const block_q8_K * y1 = NT > 1 ? ys[1] : ys[0];
    const block_q8_K * y2 = NT > 2 ? ys[2] : ys[0];
    const block_q8_K * y3 = NT > 3 ? ys[3] : ys[0];

    alignas(32) float acc_out[4][8];
    int64_t cnt = nb;
    const block_q6_K * xp = x;

    // Unpack 128 6-bit weights from ql (64B) + qh (32B) into ymm4, ymm5, ymm6, ymm7 using memory-operand masks.
    #define MOE_Q6_UNPACK_HALF(QL0, QL1, QH) \
        "vmovdqu " #QL0 "(%[x]), %%ymm4\n\t" \
        "vmovdqu " #QL1 "(%[x]), %%ymm5\n\t" \
        "vmovdqu " #QH  "(%[x]), %%ymm15\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm6\n\t" \
        "vpsrlw $4, %%ymm5, %%ymm7\n\t" \
        "vpand 0(%[c]), %%ymm4, %%ymm4\n\t" \
        "vpand 0(%[c]), %%ymm5, %%ymm5\n\t" \
        "vpand 0(%[c]), %%ymm6, %%ymm6\n\t" \
        "vpand 0(%[c]), %%ymm7, %%ymm7\n\t" \
        "vpand 64(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpsllw $4, %%ymm13, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm4, %%ymm4\n\t" \
        "vpand 96(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsllw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm5, %%ymm5\n\t" \
        "vpand 128(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm6, %%ymm6\n\t" \
        "vpand 160(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsrlw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm7, %%ymm7\n\t"

    #define MOE_Q6_SCALE(SHUF_OFF) \
        "vpshufb " #SHUF_OFF "(%[c]), %%xmm8, %%xmm13\n\t" \
        "vpmovsxbw %%xmm13, %%ymm13\n\t"

    #define MOE_Q6_APPLY1(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t"

    #define MOE_Q6_APPLY2(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y1]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm1\n\t"

    #define MOE_Q6_APPLY3(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y1]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm1\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y2]), %%" #QREG ", %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm2\n\t"

    #define MOE_Q6_APPLY4(QREG, Q8_OFF, SHUF_OFF) \
        MOE_Q6_SCALE(SHUF_OFF) \
        "vpmaddubsw " #Q8_OFF "(%[y0]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y1]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm0\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm1\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y2]), %%" #QREG ", %%ymm14\n\t" \
        "vpmaddubsw " #Q8_OFF "(%[y3]), %%" #QREG ", %%ymm15\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm13, %%ymm2\n\t" \
        "%{vex%} vpdpwssd %%ymm15, %%ymm13, %%ymm3\n\t"

    #define MOE_Q6_SUB(YREG, DST) \
        "vpmaddwd 260(%[" #YREG "]), %%ymm13, %%" #DST "\n\t" \
        "vpslld $5, %%" #DST ", %%" #DST "\n\t" \
        "vpsubd %%" #DST ", %%ymm14, %%" #DST "\n\t"

    if constexpr (NT == 1) {
        __asm__ __volatile__(
            "vxorps %%ymm9, %%ymm9, %%ymm9\n\t"
            "1:\n\t"
            "prefetcht0 420(%[x])\n\t"
            "vmovdqu 192(%[x]), %%xmm8\n\t"
            "vpmovsxbw %%xmm8, %%ymm13\n\t"
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
            MOE_Q6_SUB(y0, ymm0)
            MOE_Q6_UNPACK_HALF(0, 32, 128)
            MOE_Q6_APPLY1(ymm4,   4, 480)
            MOE_Q6_APPLY1(ymm5,  36, 496)
            MOE_Q6_APPLY1(ymm6,  68, 512)
            MOE_Q6_APPLY1(ymm7, 100, 528)
            MOE_Q6_UNPACK_HALF(64, 96, 160)
            MOE_Q6_APPLY1(ymm4, 132, 544)
            MOE_Q6_APPLY1(ymm5, 164, 560)
            MOE_Q6_APPLY1(ymm6, 196, 576)
            MOE_Q6_APPLY1(ymm7, 228, 592)
            "movzwl 208(%[x]), %%eax\n\t"
            "vmovd %%eax, %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "addq $210, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9, 0(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [cnt] "+r"(cnt)
            : [c] "r"(c), [acc] "r"(acc_out)
            : "rax", "cc", "memory",
              "ymm0", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9",
              "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 2) {
        __asm__ __volatile__(
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "1:\n\t"
            "prefetcht0 420(%[x])\n\t"
            "vmovdqu 192(%[x]), %%xmm8\n\t"
            "vpmovsxbw %%xmm8, %%ymm13\n\t"
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
            MOE_Q6_SUB(y0, ymm0)
            MOE_Q6_SUB(y1, ymm1)
            MOE_Q6_UNPACK_HALF(0, 32, 128)
            MOE_Q6_APPLY2(ymm4,   4, 480)
            MOE_Q6_APPLY2(ymm5,  36, 496)
            MOE_Q6_APPLY2(ymm6,  68, 512)
            MOE_Q6_APPLY2(ymm7, 100, 528)
            MOE_Q6_UNPACK_HALF(64, 96, 160)
            MOE_Q6_APPLY2(ymm4, 132, 544)
            MOE_Q6_APPLY2(ymm5, 164, 560)
            MOE_Q6_APPLY2(ymm6, 196, 576)
            MOE_Q6_APPLY2(ymm7, 228, 592)
            "movzwl 208(%[x]), %%eax\n\t"
            "vmovd %%eax, %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "addq $210, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [cnt] "+r"(cnt)
            : [c] "r"(c), [acc] "r"(acc_out)
            : "rax", "cc", "memory",
              "ymm0", "ymm1", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm13", "ymm14", "ymm15"
        );
    } else if constexpr (NT == 3) {
        __asm__ __volatile__(
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "1:\n\t"
            "prefetcht0 420(%[x])\n\t"
            "vmovdqu 192(%[x]), %%xmm8\n\t"
            "vpmovsxbw %%xmm8, %%ymm13\n\t"
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
            MOE_Q6_SUB(y0, ymm0)
            MOE_Q6_SUB(y1, ymm1)
            MOE_Q6_SUB(y2, ymm2)
            MOE_Q6_UNPACK_HALF(0, 32, 128)
            MOE_Q6_APPLY3(ymm4,   4, 480)
            MOE_Q6_APPLY3(ymm5,  36, 496)
            MOE_Q6_APPLY3(ymm6,  68, 512)
            MOE_Q6_APPLY3(ymm7, 100, 528)
            MOE_Q6_UNPACK_HALF(64, 96, 160)
            MOE_Q6_APPLY3(ymm4, 132, 544)
            MOE_Q6_APPLY3(ymm5, 164, 560)
            MOE_Q6_APPLY3(ymm6, 196, 576)
            MOE_Q6_APPLY3(ymm7, 228, 592)
            "movzwl 208(%[x]), %%eax\n\t"
            "vmovd %%eax, %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "addq $210, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%ymm11, 64(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [cnt] "+r"(cnt)
            : [c] "r"(c), [acc] "r"(acc_out)
            : "rax", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm13", "ymm14", "ymm15"
        );
    } else {
        __asm__ __volatile__(
            "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
            "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
            "vxorps %%ymm11, %%ymm11, %%ymm11\n\t"
            "vxorps %%ymm12, %%ymm12, %%ymm12\n\t"
            "1:\n\t"
            "prefetcht0 420(%[x])\n\t"
            "vmovdqu 192(%[x]), %%xmm8\n\t"
            "vpmovsxbw %%xmm8, %%ymm13\n\t"
            "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
            MOE_Q6_SUB(y0, ymm0)
            MOE_Q6_SUB(y1, ymm1)
            MOE_Q6_SUB(y2, ymm2)
            MOE_Q6_SUB(y3, ymm3)
            MOE_Q6_UNPACK_HALF(0, 32, 128)
            MOE_Q6_APPLY4(ymm4,   4, 480)
            MOE_Q6_APPLY4(ymm5,  36, 496)
            MOE_Q6_APPLY4(ymm6,  68, 512)
            MOE_Q6_APPLY4(ymm7, 100, 528)
            MOE_Q6_UNPACK_HALF(64, 96, 160)
            MOE_Q6_APPLY4(ymm4, 132, 544)
            MOE_Q6_APPLY4(ymm5, 164, 560)
            MOE_Q6_APPLY4(ymm6, 196, 576)
            MOE_Q6_APPLY4(ymm7, 228, 592)
            "movzwl 208(%[x]), %%eax\n\t"
            "vmovd %%eax, %%xmm5\n\t"
            "vcvtph2ps %%xmm5, %%xmm5\n\t"
            "vbroadcastss %%xmm5, %%ymm5\n\t"
            "vbroadcastss 0(%[y0]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm0, %%ymm0\n\t"
            "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
            "vbroadcastss 0(%[y1]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm1, %%ymm1\n\t"
            "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
            "vbroadcastss 0(%[y2]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm2, %%ymm2\n\t"
            "vfmadd231ps %%ymm4, %%ymm2, %%ymm11\n\t"
            "vbroadcastss 0(%[y3]), %%ymm4\n\t"
            "vmulps %%ymm4, %%ymm5, %%ymm4\n\t"
            "vcvtdq2ps %%ymm3, %%ymm3\n\t"
            "vfmadd231ps %%ymm4, %%ymm3, %%ymm12\n\t"
            "addq $210, %[x]\n\t"
            "addq $292, %[y0]\n\t"
            "addq $292, %[y1]\n\t"
            "addq $292, %[y2]\n\t"
            "addq $292, %[y3]\n\t"
            "decq %[cnt]\n\t"
            "jnz 1b\n\t"
            "vmovaps %%ymm9,   0(%[acc])\n\t"
            "vmovaps %%ymm10, 32(%[acc])\n\t"
            "vmovaps %%ymm11, 64(%[acc])\n\t"
            "vmovaps %%ymm12, 96(%[acc])\n\t"
            : [x] "+r"(xp), [y0] "+r"(y0), [y1] "+r"(y1), [y2] "+r"(y2), [y3] "+r"(y3), [cnt] "+r"(cnt)
            : [c] "r"(c), [acc] "r"(acc_out)
            : "rax", "cc", "memory",
              "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
              "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
        );
    }

    #undef MOE_Q6_UNPACK_HALF
    #undef MOE_Q6_SCALE
    #undef MOE_Q6_APPLY1
    #undef MOE_Q6_APPLY2
    #undef MOE_Q6_APPLY3
    #undef MOE_Q6_APPLY4
    #undef MOE_Q6_SUB

    for (int t = 0; t < NT; ++t) {
        out[t] = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[t]));
    }
}

// ---- Q6_K dual-row (na == 1) x86-64 AVX2 + AVX-VNNI assembly ----
// Shares all 4 Q8_K loads (ymm2, ymm3, ymm11, ymm12) across x0 and x1 with zero spills.
static inline void moe_fast_dot2_q6_K_q8_K(
        int nb,
        const block_q6_K * __restrict__ x0,
        const block_q6_K * __restrict__ x1,
        const block_q8_K * __restrict__ y,
        float * __restrict__ out0,
        float * __restrict__ out1) {
    const moe_fast_x86_consts * c = &moe_fast_consts();
    alignas(32) float acc_out[2][8];
    int64_t cnt = nb;
    const block_q6_K * xp0 = x0;
    const block_q6_K * xp1 = x1;
    const block_q8_K * yp  = y;

    // Process one half-superblock (128 elements) for row XREG into ACCREG using Q8 loads already in ymm2, ymm3, ymm11, ymm12.
    #define MOE_Q6_DUAL_ROW(XREG, SCREG, ACCREG, QL0, QL1, QH, SH0, SH1, SH2, SH3) \
        "vmovdqu " #QL0 "(%[" #XREG "]), %%ymm4\n\t" \
        "vmovdqu " #QL1 "(%[" #XREG "]), %%ymm5\n\t" \
        "vmovdqu " #QH  "(%[" #XREG "]), %%ymm15\n\t" \
        "vpsrlw $4, %%ymm4, %%ymm6\n\t" \
        "vpsrlw $4, %%ymm5, %%ymm7\n\t" \
        "vpand 0(%[c]), %%ymm4, %%ymm4\n\t" \
        "vpand 0(%[c]), %%ymm5, %%ymm5\n\t" \
        "vpand 0(%[c]), %%ymm6, %%ymm6\n\t" \
        "vpand 0(%[c]), %%ymm7, %%ymm7\n\t" \
        "vpand 64(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpsllw $4, %%ymm13, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm4, %%ymm4\n\t" \
        "vpand 96(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsllw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm5, %%ymm5\n\t" \
        "vpand 128(%[c]), %%ymm15, %%ymm13\n\t" \
        "vpor %%ymm13, %%ymm6, %%ymm6\n\t" \
        "vpand 160(%[c]), %%ymm15, %%ymm14\n\t" \
        "vpsrlw $2, %%ymm14, %%ymm14\n\t" \
        "vpor %%ymm14, %%ymm7, %%ymm7\n\t" \
        "vpmaddubsw %%ymm2,  %%ymm4, %%ymm4\n\t" \
        "vpmaddubsw %%ymm3,  %%ymm5, %%ymm5\n\t" \
        "vpmaddubsw %%ymm11, %%ymm6, %%ymm6\n\t" \
        "vpmaddubsw %%ymm12, %%ymm7, %%ymm7\n\t" \
        "vpshufb " #SH0 "(%[c]), %%" #SCREG ", %%xmm13\n\t" "vpmovsxbw %%xmm13, %%ymm13\n\t" \
        "vpshufb " #SH1 "(%[c]), %%" #SCREG ", %%xmm14\n\t" "vpmovsxbw %%xmm14, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm4, %%ymm13, %%" #ACCREG "\n\t" \
        "%{vex%} vpdpwssd %%ymm5, %%ymm14, %%" #ACCREG "\n\t" \
        "vpshufb " #SH2 "(%[c]), %%" #SCREG ", %%xmm13\n\t" "vpmovsxbw %%xmm13, %%ymm13\n\t" \
        "vpshufb " #SH3 "(%[c]), %%" #SCREG ", %%xmm14\n\t" "vpmovsxbw %%xmm14, %%ymm14\n\t" \
        "%{vex%} vpdpwssd %%ymm6, %%ymm13, %%" #ACCREG "\n\t" \
        "%{vex%} vpdpwssd %%ymm7, %%ymm14, %%" #ACCREG "\n\t"

    __asm__ __volatile__(
        "vxorps %%ymm9,  %%ymm9,  %%ymm9\n\t"
        "vxorps %%ymm10, %%ymm10, %%ymm10\n\t"
        "1:\n\t"
        "prefetcht0 420(%[x0])\n\t"
        "prefetcht0 420(%[x1])\n\t"
        "vmovdqu 260(%[y]), %%ymm15\n\t"
        "vpxor %%ymm14, %%ymm14, %%ymm14\n\t"
        "vmovdqu 192(%[x0]), %%xmm8\n\t"
        "vpmovsxbw %%xmm8, %%ymm13\n\t"
        "vpmaddwd %%ymm15, %%ymm13, %%ymm0\n\t"
        "vpslld $5, %%ymm0, %%ymm0\n\t"
        "vpsubd %%ymm0, %%ymm14, %%ymm0\n\t"
        // x1 scales stay at 192(%[x1]) until second row, save in ymm1 via bsums first
        "vmovdqu 192(%[x1]), %%xmm13\n\t"
        "vpmovsxbw %%xmm13, %%ymm13\n\t"
        "vpmaddwd %%ymm15, %%ymm13, %%ymm1\n\t"
        "vpslld $5, %%ymm1, %%ymm1\n\t"
        "vpsubd %%ymm1, %%ymm14, %%ymm1\n\t"
        // half 0: load 128B of Q8_K once into ymm2, ymm3, ymm11, ymm12
        "vmovdqu   4(%[y]), %%ymm2\n\t"
        "vmovdqu  36(%[y]), %%ymm3\n\t"
        "vmovdqu  68(%[y]), %%ymm11\n\t"
        "vmovdqu 100(%[y]), %%ymm12\n\t"
        MOE_Q6_DUAL_ROW(x0, xmm8, ymm0, 0, 32, 128, 480, 496, 512, 528)
        "vmovdqu 192(%[x1]), %%xmm8\n\t"
        MOE_Q6_DUAL_ROW(x1, xmm8, ymm1, 0, 32, 128, 480, 496, 512, 528)
        // half 1: load next 128B of Q8_K once into ymm2, ymm3, ymm11, ymm12
        "vmovdqu 132(%[y]), %%ymm2\n\t"
        "vmovdqu 164(%[y]), %%ymm3\n\t"
        "vmovdqu 196(%[y]), %%ymm11\n\t"
        "vmovdqu 228(%[y]), %%ymm12\n\t"
        MOE_Q6_DUAL_ROW(x1, xmm8, ymm1, 64, 96, 160, 544, 560, 576, 592)
        "vmovdqu 192(%[x0]), %%xmm8\n\t"
        MOE_Q6_DUAL_ROW(x0, xmm8, ymm0, 64, 96, 160, 544, 560, 576, 592)
        // scale & accumulate
        "vbroadcastss 0(%[y]), %%ymm5\n\t"
        "movzwl 208(%[x0]), %%eax\n\t"
        "vmovd %%eax, %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm0, %%ymm0\n\t" "vfmadd231ps %%ymm4, %%ymm0, %%ymm9\n\t"
        "movzwl 208(%[x1]), %%eax\n\t"
        "vmovd %%eax, %%xmm4\n\t" "vcvtph2ps %%xmm4, %%xmm4\n\t" "vbroadcastss %%xmm4, %%ymm4\n\t"
        "vmulps %%ymm5, %%ymm4, %%ymm4\n\t" "vcvtdq2ps %%ymm1, %%ymm1\n\t" "vfmadd231ps %%ymm4, %%ymm1, %%ymm10\n\t"
        "addq $210, %[x0]\n\t"
        "addq $210, %[x1]\n\t"
        "addq $292, %[y]\n\t"
        "decq %[cnt]\n\t"
        "jnz 1b\n\t"
        "vmovaps %%ymm9,   0(%[acc])\n\t"
        "vmovaps %%ymm10, 32(%[acc])\n\t"
        : [x0] "+r"(xp0), [x1] "+r"(xp1), [y] "+r"(yp), [cnt] "+r"(cnt)
        : [c] "r"(c), [acc] "r"(acc_out)
        : "rax", "cc", "memory",
          "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8",
          "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
    );

    #undef MOE_Q6_DUAL_ROW

    *out0 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[0]));
    *out1 = moe_fast_hsum_f32_8(_mm256_load_ps(acc_out[1]));
}

#else // Fallback when compiling on AVX2 without AVX-VNNI / F16C

static inline __m256i moe_fast_k4_scale_bcast(const uint8_t * sc_bytes, int idx) {
    return _mm256_set1_epi16((int16_t) sc_bytes[idx]);
}

static inline __m256i moe_fast_q5_high_bit(__m256i hbits, __m256i m10, int bit) {
    switch (bit) {
        case 0: return _mm256_and_si256(_mm256_slli_epi16(hbits, 4), m10);
        case 1: return _mm256_and_si256(_mm256_slli_epi16(hbits, 3), m10);
        case 2: return _mm256_and_si256(_mm256_slli_epi16(hbits, 2), m10);
        case 3: return _mm256_and_si256(_mm256_slli_epi16(hbits, 1), m10);
        case 4: return _mm256_and_si256(hbits, m10);
        case 5: return _mm256_and_si256(_mm256_srli_epi16(hbits, 1), m10);
        case 6: return _mm256_and_si256(_mm256_srli_epi16(hbits, 2), m10);
        default: return _mm256_and_si256(_mm256_srli_epi16(hbits, 3), m10);
    }
}

template <int NT>
static inline void moe_fast_dot_q4_K_q8_K_n(int nb, const block_q4_K * __restrict__ x, const block_q8_K * const * __restrict__ ys, float * __restrict__ out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m256 acc[NT]; __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); acc_m[t] = _mm_setzero_ps(); }
    for (int i = 0; i < nb; ++i) {
        float dx, dmin_raw; moe_fast_load_dm(&x[i], dx, dmin_raw); const float dmin = -dmin_raw;
        uint32_t utmp[4]; moe_fast_unpack_k4_scales(x[i].scales, utmp);
        const uint8_t * sc_bytes = (const uint8_t *) utmp;
        const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) ys[t][i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(ys[t][i].d * dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins16, q8s)), acc_m[t]);
            sumi[t] = _mm256_setzero_si256();
        }
        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i sl = moe_fast_k4_scale_bcast(sc_bytes, 2*j + 0), sh = moe_fast_k4_scale_bcast(sc_bytes, 2*j + 1);
            const __m256i b = _mm256_loadu_si256((const __m256i *) (x[i].qs + j*32));
            const __m256i ql = _mm256_and_si256(b, m4), qh = _mm256_and_si256(_mm256_srli_epi16(b, 4), m4);
            for (int t = 0; t < NT; ++t) {
                sumi[t] = moe_fast_dpwssd(sumi[t], sl, _mm256_maddubs_epi16(ql, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64))));
                sumi[t] = moe_fast_dpwssd(sumi[t], sh, _mm256_maddubs_epi16(qh, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64 + 32))));
            }
        }
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ys[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) out[t] = moe_fast_hsum_f32_8(acc[t]) + moe_fast_hsum_f32_4(acc_m[t]);
}

static inline void moe_fast_dot2_q4_K_q8_K(int nb, const block_q4_K * x0, const block_q4_K * x1, const block_q8_K * y, float * o0, float * o1) {
    const block_q8_K * ys[1] = { y };
    moe_fast_dot_q4_K_q8_K_n<1>(nb, x0, ys, o0);
    moe_fast_dot_q4_K_q8_K_n<1>(nb, x1, ys, o1);
}

template <int NT>
static inline void moe_fast_dot_q5_K_q8_K_n(int nb, const block_q5_K * __restrict__ x, const block_q8_K * const * __restrict__ ys, float * __restrict__ out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m10 = _mm256_set1_epi8(0x10);
    __m256 acc[NT]; float summs[NT];
    for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); summs[t] = 0.0f; }
    for (int i = 0; i < nb; ++i) {
        float dx, dmin_raw; moe_fast_load_dm(&x[i], dx, dmin_raw); const float dmin = -dmin_raw;
        uint32_t utmp[4]; moe_fast_unpack_k4_scales(x[i].scales, utmp);
        const uint8_t * sc_bytes = (const uint8_t *) utmp;
        const __m128i mins16 = _mm_cvtepu8_epi16(_mm_set_epi32(0, 0, utmp[3], utmp[2]));
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *) ys[t][i].bsums);
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums), _mm256_extracti128_si256(q8sums, 1));
            summs[t] += (ys[t][i].d * dmin) * (float) moe_fast_hsum_i32_4(_mm_madd_epi16(mins16, q8s));
            sumi[t] = _mm256_setzero_si256();
        }
        const __m256i hbits = _mm256_loadu_si256((const __m256i *) x[i].qh);
        for (int j = 0; j < QK_K/64; ++j) {
            const __m256i s0 = moe_fast_k4_scale_bcast(sc_bytes, 2*j + 0), s1 = moe_fast_k4_scale_bcast(sc_bytes, 2*j + 1);
            const __m256i b = _mm256_loadu_si256((const __m256i *) (x[i].qs + j*32));
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(b, m4), moe_fast_q5_high_bit(hbits, m10, 2*j + 0));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), moe_fast_q5_high_bit(hbits, m10, 2*j + 1));
            for (int t = 0; t < NT; ++t) {
                sumi[t] = moe_fast_dpwssd(sumi[t], s0, _mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64))));
                sumi[t] = moe_fast_dpwssd(sumi[t], s1, _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *) (ys[t][i].qs + j*64 + 32))));
            }
        }
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ys[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) out[t] = moe_fast_hsum_f32_8(acc[t]) + summs[t];
}

static inline void moe_fast_dot2_q5_K_q8_K(int nb, const block_q5_K * x0, const block_q5_K * x1, const block_q8_K * y, float * o0, float * o1) {
    const block_q8_K * ys[1] = { y };
    moe_fast_dot_q5_K_q8_K_n<1>(nb, x0, ys, o0);
    moe_fast_dot_q5_K_q8_K_n<1>(nb, x1, ys, o1);
}

template <int NT>
static inline void moe_fast_dot_q6_K_q8_K_n(int nb, const block_q6_K * __restrict__ x, const block_q8_K * const * __restrict__ ys, float * __restrict__ out) {
    const __m256i m3 = _mm256_set1_epi8(3), m12 = _mm256_set1_epi8(12), m48 = _mm256_set1_epi8(48), mc0 = _mm256_set1_epi8((char) 0xC0), m15 = _mm256_set1_epi8(15);
    __m256 acc[NT]; for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float dx = moe_fast_f16_to_f32(x[i].d);
        const __m128i scales = _mm_loadu_si128((const __m128i *) x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        __m256i sumi[NT];
        for (int t = 0; t < NT; ++t) sumi[t] = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *) ys[t][i].bsums), scales_16), 5));
        for (int j = 0; j < QK_K/128; ++j) {
            const __m256i ql1 = _mm256_loadu_si256((const __m256i *) (x[i].ql + j*64)), ql2 = _mm256_loadu_si256((const __m256i *) (x[i].ql + j*64 + 32)), qh = _mm256_loadu_si256((const __m256i *) (x[i].qh + j*32));
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql1, m15), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql2, m15), _mm256_slli_epi16(_mm256_and_si256(qh, m12), 2));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m15), _mm256_and_si256(qh, m48));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql2, 4), m15), _mm256_srli_epi16(_mm256_and_si256(qh, mc0), 2));
            const __m256i s0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, moe_fast_q6_scale_shuf(4*j + 0)));
            const __m256i s1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, moe_fast_q6_scale_shuf(4*j + 1)));
            const __m256i s2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, moe_fast_q6_scale_shuf(4*j + 2)));
            const __m256i s3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, moe_fast_q6_scale_shuf(4*j + 3)));
            for (int t = 0; t < NT; ++t) {
                const int8_t * q8 = ys[t][i].qs + j*128;
                sumi[t] = moe_fast_dpwssd(sumi[t], s0, _mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i *) (q8 +  0))));
                sumi[t] = moe_fast_dpwssd(sumi[t], s1, _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *) (q8 + 32))));
                sumi[t] = moe_fast_dpwssd(sumi[t], s2, _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *) (q8 + 64))));
                sumi[t] = moe_fast_dpwssd(sumi[t], s3, _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *) (q8 + 96))));
            }
        }
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ys[t][i].d * dx), _mm256_cvtepi32_ps(sumi[t]), acc[t]);
    }
    for (int t = 0; t < NT; ++t) out[t] = moe_fast_hsum_f32_8(acc[t]);
}

static inline void moe_fast_dot2_q6_K_q8_K(int nb, const block_q6_K * x0, const block_q6_K * x1, const block_q8_K * y, float * o0, float * o1) {
    const block_q8_K * ys[1] = { y };
    moe_fast_dot_q6_K_q8_K_n<1>(nb, x0, ys, o0);
    moe_fast_dot_q6_K_q8_K_n<1>(nb, x1, ys, o1);
}

#endif // defined(__AVXVNNI__) && defined(__F16C__)

// Hoisted row-block runners (zero per-row type switch or indirect call).
template <typename Block,
          void (*Dot1)(int, const Block *, const block_q8_K * const *, float *),
          void (*Dot2)(int, const Block *, const block_q8_K * const *, float *),
          void (*Dot3)(int, const Block *, const block_q8_K * const *, float *),
          void (*Dot4)(int, const Block *, const block_q8_K * const *, float *),
          void (*Dual)(int, const Block *, const Block *, const block_q8_K *, float *, float *)>
static inline void moe_fast_run_rows_k(
        int nb, int n_rows,
        const uint8_t * w_base, size_t w_nb1,
        const block_q8_K * const * ys, int na,
        float * const * dsts) {
    if (na == 1) {
        float * dst = dsts[0];
        const block_q8_K * y0 = ys[0];
        int k = 0;
        for (; k + 1 < n_rows; k += 2) {
            const uint8_t * r0 = w_base + (size_t) k * w_nb1;
            const uint8_t * r1 = r0 + w_nb1;
            Dual(nb, (const Block *) r0, (const Block *) r1, y0, dst + k, dst + k + 1);
        }
        if (k < n_rows) {
            Dot1(nb, (const Block *) (w_base + (size_t) k * w_nb1), ys, dst + k);
        }
    } else if (na == 2) {
        float tmp[2];
        for (int k = 0; k < n_rows; ++k) {
            Dot2(nb, (const Block *) (w_base + (size_t) k * w_nb1), ys, tmp);
            dsts[0][k] = tmp[0]; dsts[1][k] = tmp[1];
        }
    } else if (na == 3) {
        float tmp[3];
        for (int k = 0; k < n_rows; ++k) {
            Dot3(nb, (const Block *) (w_base + (size_t) k * w_nb1), ys, tmp);
            dsts[0][k] = tmp[0]; dsts[1][k] = tmp[1]; dsts[2][k] = tmp[2];
        }
    } else if (na == 4) {
        float tmp[4];
        for (int k = 0; k < n_rows; ++k) {
            Dot4(nb, (const Block *) (w_base + (size_t) k * w_nb1), ys, tmp);
            dsts[0][k] = tmp[0]; dsts[1][k] = tmp[1]; dsts[2][k] = tmp[2]; dsts[3][k] = tmp[3];
        }
    } else {
        float tmp[8];
        for (int k = 0; k < n_rows; ++k) {
            const auto * row = (const Block *) (w_base + (size_t) k * w_nb1);
            int t = 0;
            while (na - t >= 4) {
                Dot4(nb, row, ys + t, tmp + t);
                t += 4;
            }
            switch (na - t) {
                case 3: Dot3(nb, row, ys + t, tmp + t); break;
                case 2: Dot2(nb, row, ys + t, tmp + t); break;
                case 1: Dot1(nb, row, ys + t, tmp + t); break;
                default: break;
            }
            for (int a = 0; a < na; ++a) {
                dsts[a][k] = tmp[a];
            }
        }
    }
}

static inline bool moe_fast_is_k_quant(ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K;
}

static inline void moe_fast_dot_rows_k(
        ggml_type type, int n, int n_rows,
        const uint8_t * w_base, size_t w_nb1,
        const block_q8_K * const * ys, int na,
        float * const * dsts) {
    const int nb = n / QK_K;
    switch (type) {
        case GGML_TYPE_Q4_K:
            moe_fast_run_rows_k<block_q4_K,
                moe_fast_dot_q4_K_q8_K_n<1>, moe_fast_dot_q4_K_q8_K_n<2>,
                moe_fast_dot_q4_K_q8_K_n<3>, moe_fast_dot_q4_K_q8_K_n<4>,
                moe_fast_dot2_q4_K_q8_K>(nb, n_rows, w_base, w_nb1, ys, na, dsts);
            break;
        case GGML_TYPE_Q5_K:
            moe_fast_run_rows_k<block_q5_K,
                moe_fast_dot_q5_K_q8_K_n<1>, moe_fast_dot_q5_K_q8_K_n<2>,
                moe_fast_dot_q5_K_q8_K_n<3>, moe_fast_dot_q5_K_q8_K_n<4>,
                moe_fast_dot2_q5_K_q8_K>(nb, n_rows, w_base, w_nb1, ys, na, dsts);
            break;
        case GGML_TYPE_Q6_K:
            moe_fast_run_rows_k<block_q6_K,
                moe_fast_dot_q6_K_q8_K_n<1>, moe_fast_dot_q6_K_q8_K_n<2>,
                moe_fast_dot_q6_K_q8_K_n<3>, moe_fast_dot_q6_K_q8_K_n<4>,
                moe_fast_dot2_q6_K_q8_K>(nb, n_rows, w_base, w_nb1, ys, na, dsts);
            break;
        default:
            GGML_ABORT("unsupported k-quant type");
    }
}

static inline void moe_fast_dot2_row_k(ggml_type type, int n, const uint8_t * w0, const uint8_t * w1, const block_q8_K * y, float * out0, float * out1) {
    const int nb = n / QK_K;
    switch (type) {
        case GGML_TYPE_Q4_K:
            moe_fast_dot2_q4_K_q8_K(nb, (const block_q4_K *) w0, (const block_q4_K *) w1, y, out0, out1);
            break;
        case GGML_TYPE_Q5_K:
            moe_fast_dot2_q5_K_q8_K(nb, (const block_q5_K *) w0, (const block_q5_K *) w1, y, out0, out1);
            break;
        case GGML_TYPE_Q6_K:
            moe_fast_dot2_q6_K_q8_K(nb, (const block_q6_K *) w0, (const block_q6_K *) w1, y, out0, out1);
            break;
        default:
            GGML_ABORT("unsupported k-quant type");
    }
}

/*
// Phase 1 C++ weighted row reduction baseline (DEF-053):
// Measured on i5-12600K (6 P-cores, n_embd=2048, Q5_K 15e/22p):
//   Phase 1 C++:             3.63 us (multi-pass dst load/store)
//   Phase 2 x86-64 AVX2 ASM: 1.86 us (1.95x, single-pass register-accumulated, diff=0.0e+00)
//
// static inline void moe_fast_weighted_reduce_p1(float * dst, const float * const * srcs, const float * ws, int cnt, int n) {
//     const float w0 = ws[0];
//     const float * s0 = srcs[0];
//     for (int i = 0; i < n; ++i) {
//         dst[i] = w0 * s0[i];
//     }
//     for (int m = 1; m < cnt; ++m) {
//         const float wm = ws[m];
//         const float * sm = srcs[m];
//         for (int i = 0; i < n; ++i) {
//             dst[i] += wm * sm[i];
//         }
//     }
// }
*/

// Phase 2 x86-64 AVX2 inline assembly: single-pass register-accumulated weighted sum of cnt rows into dst.
// Keeps 32 floats (ymm0..ymm3) in registers across up to 4 inputs and writes dst once per chunk.
static inline void moe_fast_weighted_reduce_avx2(float * dst, const float * const * srcs, const float * ws, int cnt, int n) {
    int i = 0;
    if (n >= 32) {
        const int n32 = n & ~31;
        if (cnt == 1) {
            int cnt32 = n32 >> 5;
            float * d = dst;
            const float * s0 = srcs[0];
            const float w0 = ws[0];
            __asm__ __volatile__(
                "vbroadcastss %[w0], %%ymm4\n\t"
                "1:\n\t"
                "vmulps   0(%[s0]), %%ymm4, %%ymm0\n\t"
                "vmulps  32(%[s0]), %%ymm4, %%ymm1\n\t"
                "vmulps  64(%[s0]), %%ymm4, %%ymm2\n\t"
                "vmulps  96(%[s0]), %%ymm4, %%ymm3\n\t"
                "vmovups %%ymm0,   0(%[d])\n\t"
                "vmovups %%ymm1,  32(%[d])\n\t"
                "vmovups %%ymm2,  64(%[d])\n\t"
                "vmovups %%ymm3,  96(%[d])\n\t"
                "addq $128, %[s0]\n\t"
                "addq $128, %[d]\n\t"
                "decl %[cnt]\n\t"
                "jnz 1b\n\t"
                : [d] "+r"(d), [s0] "+r"(s0), [cnt] "+r"(cnt32)
                : [w0] "m"(w0)
                : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4"
            );
        } else if (cnt == 2) {
            int cnt32 = n32 >> 5;
            float * d = dst;
            const float * s0 = srcs[0], * s1 = srcs[1];
            const float w0 = ws[0], w1 = ws[1];
            __asm__ __volatile__(
                "vbroadcastss %[w0], %%ymm4\n\t"
                "vbroadcastss %[w1], %%ymm5\n\t"
                "1:\n\t"
                "vmulps   0(%[s0]), %%ymm4, %%ymm0\n\t"
                "vmulps  32(%[s0]), %%ymm4, %%ymm1\n\t"
                "vmulps  64(%[s0]), %%ymm4, %%ymm2\n\t"
                "vmulps  96(%[s0]), %%ymm4, %%ymm3\n\t"
                "vfmadd231ps   0(%[s1]), %%ymm5, %%ymm0\n\t"
                "vfmadd231ps  32(%[s1]), %%ymm5, %%ymm1\n\t"
                "vfmadd231ps  64(%[s1]), %%ymm5, %%ymm2\n\t"
                "vfmadd231ps  96(%[s1]), %%ymm5, %%ymm3\n\t"
                "vmovups %%ymm0,   0(%[d])\n\t"
                "vmovups %%ymm1,  32(%[d])\n\t"
                "vmovups %%ymm2,  64(%[d])\n\t"
                "vmovups %%ymm3,  96(%[d])\n\t"
                "addq $128, %[s0]\n\t"
                "addq $128, %[s1]\n\t"
                "addq $128, %[d]\n\t"
                "decl %[cnt]\n\t"
                "jnz 1b\n\t"
                : [d] "+r"(d), [s0] "+r"(s0), [s1] "+r"(s1), [cnt] "+r"(cnt32)
                : [w0] "m"(w0), [w1] "m"(w1)
                : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5"
            );
        } else if (cnt == 3) {
            int cnt32 = n32 >> 5;
            float * d = dst;
            const float * s0 = srcs[0], * s1 = srcs[1], * s2 = srcs[2];
            const float w0 = ws[0], w1 = ws[1], w2 = ws[2];
            __asm__ __volatile__(
                "vbroadcastss %[w0], %%ymm4\n\t"
                "vbroadcastss %[w1], %%ymm5\n\t"
                "vbroadcastss %[w2], %%ymm6\n\t"
                "1:\n\t"
                "vmulps   0(%[s0]), %%ymm4, %%ymm0\n\t"
                "vmulps  32(%[s0]), %%ymm4, %%ymm1\n\t"
                "vmulps  64(%[s0]), %%ymm4, %%ymm2\n\t"
                "vmulps  96(%[s0]), %%ymm4, %%ymm3\n\t"
                "vfmadd231ps   0(%[s1]), %%ymm5, %%ymm0\n\t"
                "vfmadd231ps  32(%[s1]), %%ymm5, %%ymm1\n\t"
                "vfmadd231ps  64(%[s1]), %%ymm5, %%ymm2\n\t"
                "vfmadd231ps  96(%[s1]), %%ymm5, %%ymm3\n\t"
                "vfmadd231ps   0(%[s2]), %%ymm6, %%ymm0\n\t"
                "vfmadd231ps  32(%[s2]), %%ymm6, %%ymm1\n\t"
                "vfmadd231ps  64(%[s2]), %%ymm6, %%ymm2\n\t"
                "vfmadd231ps  96(%[s2]), %%ymm6, %%ymm3\n\t"
                "vmovups %%ymm0,   0(%[d])\n\t"
                "vmovups %%ymm1,  32(%[d])\n\t"
                "vmovups %%ymm2,  64(%[d])\n\t"
                "vmovups %%ymm3,  96(%[d])\n\t"
                "addq $128, %[s0]\n\t"
                "addq $128, %[s1]\n\t"
                "addq $128, %[s2]\n\t"
                "addq $128, %[d]\n\t"
                "decl %[cnt]\n\t"
                "jnz 1b\n\t"
                : [d] "+r"(d), [s0] "+r"(s0), [s1] "+r"(s1), [s2] "+r"(s2), [cnt] "+r"(cnt32)
                : [w0] "m"(w0), [w1] "m"(w1), [w2] "m"(w2)
                : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6"
            );
        } else if (cnt == 4) {
            int cnt32 = n32 >> 5;
            float * d = dst;
            const float * s0 = srcs[0], * s1 = srcs[1], * s2 = srcs[2], * s3 = srcs[3];
            const float w0 = ws[0], w1 = ws[1], w2 = ws[2], w3 = ws[3];
            __asm__ __volatile__(
                "vbroadcastss %[w0], %%ymm4\n\t"
                "vbroadcastss %[w1], %%ymm5\n\t"
                "vbroadcastss %[w2], %%ymm6\n\t"
                "vbroadcastss %[w3], %%ymm7\n\t"
                "1:\n\t"
                "vmulps   0(%[s0]), %%ymm4, %%ymm0\n\t"
                "vmulps  32(%[s0]), %%ymm4, %%ymm1\n\t"
                "vmulps  64(%[s0]), %%ymm4, %%ymm2\n\t"
                "vmulps  96(%[s0]), %%ymm4, %%ymm3\n\t"
                "vfmadd231ps   0(%[s1]), %%ymm5, %%ymm0\n\t"
                "vfmadd231ps  32(%[s1]), %%ymm5, %%ymm1\n\t"
                "vfmadd231ps  64(%[s1]), %%ymm5, %%ymm2\n\t"
                "vfmadd231ps  96(%[s1]), %%ymm5, %%ymm3\n\t"
                "vfmadd231ps   0(%[s2]), %%ymm6, %%ymm0\n\t"
                "vfmadd231ps  32(%[s2]), %%ymm6, %%ymm1\n\t"
                "vfmadd231ps  64(%[s2]), %%ymm6, %%ymm2\n\t"
                "vfmadd231ps  96(%[s2]), %%ymm6, %%ymm3\n\t"
                "vfmadd231ps   0(%[s3]), %%ymm7, %%ymm0\n\t"
                "vfmadd231ps  32(%[s3]), %%ymm7, %%ymm1\n\t"
                "vfmadd231ps  64(%[s3]), %%ymm7, %%ymm2\n\t"
                "vfmadd231ps  96(%[s3]), %%ymm7, %%ymm3\n\t"
                "vmovups %%ymm0,   0(%[d])\n\t"
                "vmovups %%ymm1,  32(%[d])\n\t"
                "vmovups %%ymm2,  64(%[d])\n\t"
                "vmovups %%ymm3,  96(%[d])\n\t"
                "addq $128, %[s0]\n\t"
                "addq $128, %[s1]\n\t"
                "addq $128, %[s2]\n\t"
                "addq $128, %[s3]\n\t"
                "addq $128, %[d]\n\t"
                "decl %[cnt]\n\t"
                "jnz 1b\n\t"
                : [d] "+r"(d), [s0] "+r"(s0), [s1] "+r"(s1), [s2] "+r"(s2), [s3] "+r"(s3), [cnt] "+r"(cnt32)
                : [w0] "m"(w0), [w1] "m"(w1), [w2] "m"(w2), [w3] "m"(w3)
                : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7"
            );
        } else {
            moe_fast_weighted_reduce_avx2(dst, srcs, ws, 4, n32);
            for (int m = 4; m < cnt; ++m) {
                int cnt32 = n32 >> 5;
                float * d = dst;
                const float * sm = srcs[m];
                const float wm = ws[m];
                __asm__ __volatile__(
                    "vbroadcastss %[wm], %%ymm4\n\t"
                    "1:\n\t"
                    "vmovups   0(%[d]), %%ymm0\n\t"
                    "vmovups  32(%[d]), %%ymm1\n\t"
                    "vmovups  64(%[d]), %%ymm2\n\t"
                    "vmovups  96(%[d]), %%ymm3\n\t"
                    "vfmadd231ps   0(%[sm]), %%ymm4, %%ymm0\n\t"
                    "vfmadd231ps  32(%[sm]), %%ymm4, %%ymm1\n\t"
                    "vfmadd231ps  64(%[sm]), %%ymm4, %%ymm2\n\t"
                    "vfmadd231ps  96(%[sm]), %%ymm4, %%ymm3\n\t"
                    "vmovups %%ymm0,   0(%[d])\n\t"
                    "vmovups %%ymm1,  32(%[d])\n\t"
                    "vmovups %%ymm2,  64(%[d])\n\t"
                    "vmovups %%ymm3,  96(%[d])\n\t"
                    "addq $128, %[sm]\n\t"
                    "addq $128, %[d]\n\t"
                    "decl %[cnt]\n\t"
                    "jnz 1b\n\t"
                    : [d] "+r"(d), [sm] "+r"(sm), [cnt] "+r"(cnt32)
                    : [wm] "m"(wm)
                    : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4"
                );
            }
        }
        i = n32;
    }
    for (; i < n; ++i) {
        float s = ws[0] * srcs[0][i];
        for (int m = 1; m < cnt; ++m) {
            s = fmaf(ws[m], srcs[m][i], s);
        }
        dst[i] = s;
    }
}

#endif // defined(__x86_64__) && defined(__AVX2__)

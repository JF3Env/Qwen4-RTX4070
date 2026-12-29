#pragma once
#include "moe-fast-common.h"
#include "moe-fast-q4k-asm.h"
#include "moe-fast-q5k-asm.h"
#include "moe-fast-q6k-asm.h"

#if defined(__x86_64__) && defined(__AVX2__)
#if !(defined(__AVXVNNI__) && defined(__F16C__))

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

#endif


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

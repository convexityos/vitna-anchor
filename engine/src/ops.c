/**
 * ops.c - Float32 operations for the forward pass.
 *
 * Block-format dequantization products (d * q) - m must never contract into
 * fmsub so fused AVX2 matvec kernels stay bit-for-bit identical to quant.c
 * and gguf-py; explicit _mm256_fmadd_ps intrinsics still use hardware FMA
 * for the dot-product accumulators.
 */

#if defined(__clang__)
  #pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
  #pragma GCC optimize("fp-contract=off")
#elif defined(_MSC_VER)
  #pragma fp_contract(off)
#endif

#include "ops.h"
#include "kernels.h"
#include "quant.h"
#include <math.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
  #define VITNA_OPS_X86 1
  #include <immintrin.h>
  #if defined(_MSC_VER)
    #include <intrin.h>
  #elif defined(__GNUC__) || defined(__clang__)
    #include <cpuid.h>
  #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define VITNA_OPS_NEON 1
  #include <arm_neon.h>
#endif

#if defined(VITNA_OPS_X86) && (defined(__GNUC__) || defined(__clang__))
  #define VITNA_OPS_AVX2 __attribute__((target("avx2,fma")))
  #define VITNA_OPS_AVX2_F16C __attribute__((target("avx2,fma,f16c")))
#else
  #define VITNA_OPS_AVX2
  #define VITNA_OPS_AVX2_F16C
#endif

float vitna_bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

float vitna_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            /* Subnormal: normalize the mantissa. */
            int e = -1;
            do { e++; mant <<= 1; } while ((mant & 0x400) == 0);
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((mant & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void vitna_to_f32(const void* src, vitna_dtype_t dtype, float* dst, size_t n) {
    if (dtype == VITNA_DTYPE_F32) {
        memcpy(dst, src, n * sizeof(float));
    } else if (dtype == VITNA_DTYPE_BF16) {
        const uint16_t* s = (const uint16_t*)src;
        for (size_t i = 0; i < n; i++) dst[i] = vitna_bf16_to_f32(s[i]);
    } else if (dtype == VITNA_DTYPE_F16) {
        const uint16_t* s = (const uint16_t*)src;
        for (size_t i = 0; i < n; i++) dst[i] = vitna_f16_to_f32(s[i]);
    } else if (vitna_dtype_is_block(dtype)) {
        vitna_dequant(src, dtype, dst, n);
    }
}

/* The most weights in a block of any format quant.h widens. */
#define BLOCK_MAX 256

static float add_dot_f32_scalar(float sum, const float* w, const float* x, size_t n) {
    for (size_t i = 0; i < n; i++) sum += w[i] * x[i];
    return sum;
}

/* y = W x for a block format, the scalar way: each block of a row widened,
   then its products added one at a time, in order along the row. */
static void matvec_blocks_scalar(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols) {
    const size_t be = vitna_dtype_block_elems(dtype), bb = vitna_dtype_block_bytes(dtype);
    const size_t row_bytes = (size_t)vitna_row_bytes(dtype, cols);
    float buf[BLOCK_MAX];
    for (size_t r = 0; r < rows; r++) {
        const uint8_t* row = (const uint8_t*)w + r * row_bytes;
        float sum = 0.0f;
        for (size_t c = 0; c < cols; c += be) {
            vitna_dequant(row + c / be * bb, dtype, buf, be);
            sum = add_dot_f32_scalar(sum, buf, x + c, be);
        }
        y[r] = sum;
    }
}

static float load_w(const void* w, vitna_dtype_t dtype, size_t i) {
    if (dtype == VITNA_DTYPE_F32) return ((const float*)w)[i];
    if (dtype == VITNA_DTYPE_BF16) return vitna_bf16_to_f32(((const uint16_t*)w)[i]);
    return vitna_f16_to_f32(((const uint16_t*)w)[i]);
}

void vitna_matvec_scalar(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols) {
    if (vitna_dtype_is_block(dtype)) {
        matvec_blocks_scalar(w, dtype, x, y, rows, cols);
        return;
    }
    if (dtype == VITNA_DTYPE_F32) {
        const float* wf = (const float*)w;
        for (size_t r = 0; r < rows; r++) {
            y[r] = add_dot_f32_scalar(0.0f, wf + r * cols, x, cols);
        }
        return;
    }
    for (size_t r = 0; r < rows; r++) {
        float sum = 0.0f;
        size_t base = r * cols;
        for (size_t c = 0; c < cols; c++) sum += load_w(w, dtype, base + c) * x[c];
        y[r] = sum;
    }
}

#if defined(VITNA_OPS_NEON)
static void matvec_bf16_neon(const uint16_t* w, const float* x, float* y, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        const uint16_t* row = w + r * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        size_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            uint16x8_t lo = vld1q_u16(row + c);
            uint16x8_t hi = vld1q_u16(row + c + 8);
            float32x4_t w0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(lo)), 16));
            float32x4_t w1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(lo)), 16));
            float32x4_t w2 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(hi)), 16));
            float32x4_t w3 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(hi)), 16));
            a0 = vfmaq_f32(a0, w0, vld1q_f32(x + c));
            a1 = vfmaq_f32(a1, w1, vld1q_f32(x + c + 4));
            a2 = vfmaq_f32(a2, w2, vld1q_f32(x + c + 8));
            a3 = vfmaq_f32(a3, w3, vld1q_f32(x + c + 12));
        }
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; c < cols; c++) sum += vitna_bf16_to_f32(row[c]) * x[c];
        y[r] = sum;
    }
}

static void matvec_f32_neon(const float* w, const float* x, float* y, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        const float* row = w + r * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        size_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(row + c), vld1q_f32(x + c));
            a1 = vfmaq_f32(a1, vld1q_f32(row + c + 4), vld1q_f32(x + c + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(row + c + 8), vld1q_f32(x + c + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(row + c + 12), vld1q_f32(x + c + 12));
        }
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; c < cols; c++) sum += row[c] * x[c];
        y[r] = sum;
    }
}
#endif

#if defined(VITNA_OPS_X86)
VITNA_OPS_AVX2
static float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

VITNA_OPS_AVX2
static void matvec_bf16_avx2(const uint16_t* w, const float* x, float* y, size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; r++) {
        const uint16_t* row = w + r * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        size_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            __m128i lo = _mm_loadu_si128((const __m128i*)(row + c));
            __m128i hi = _mm_loadu_si128((const __m128i*)(row + c + 8));
            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo), 16));
            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hi), 16));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + c), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + c + 8), a1);
        }
        float sum = hsum256(_mm256_add_ps(a0, a1));
        for (; c < cols; c++) sum += vitna_bf16_to_f32(row[c]) * x[c];
        y[r] = sum;
    }
}

VITNA_OPS_AVX2
static void matvec_f32_avx2(const float* w, const float* x, float* y, size_t rows, size_t cols) {
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const float* r0 = w + (r + 0) * cols;
        const float* r1 = w + (r + 1) * cols;
        const float* r2 = w + (r + 2) * cols;
        const float* r3 = w + (r + 3) * cols;
        __m256 a00 = _mm256_setzero_ps(), a01 = a00;
        __m256 a10 = a00, a11 = a00;
        __m256 a20 = a00, a21 = a00;
        __m256 a30 = a00, a31 = a00;
        size_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            const __m256 x0 = _mm256_loadu_ps(x + c);
            const __m256 x1 = _mm256_loadu_ps(x + c + 8);
            a00 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c), x0, a00);
            a01 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + c + 8), x1, a01);
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c), x0, a10);
            a11 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + c + 8), x1, a11);
            a20 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c), x0, a20);
            a21 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + c + 8), x1, a21);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c), x0, a30);
            a31 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + c + 8), x1, a31);
        }
        float s0 = hsum256(_mm256_add_ps(a00, a01));
        float s1 = hsum256(_mm256_add_ps(a10, a11));
        float s2 = hsum256(_mm256_add_ps(a20, a21));
        float s3 = hsum256(_mm256_add_ps(a30, a31));
        for (; c < cols; c++) {
            const float xc = x[c];
            s0 += r0[c] * xc;
            s1 += r1[c] * xc;
            s2 += r2[c] * xc;
            s3 += r3[c] * xc;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < rows; r++) {
        const float* row = w + r * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        size_t c = 0;
        for (; c + 16 <= cols; c += 16) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + c + 8), _mm256_loadu_ps(x + c + 8), a1);
        }
        float sum = hsum256(_mm256_add_ps(a0, a1));
        for (; c < cols; c++) sum += row[c] * x[c];
        y[r] = sum;
    }
}

static inline uint16_t ops_u16le(const uint8_t* p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

static inline float ops_f16_to_f32(uint16_t h) {
    const uint32_t exp = (h >> 10) & 0x1Fu;
    if (exp != 0 && exp != 0x1Fu) {
        const uint32_t bits = ((uint32_t)(h & 0x8000u) << 16) | ((exp + 112u) << 23) | ((uint32_t)(h & 0x3FFu) << 13);
        float f;
        memcpy(&f, &bits, sizeof(f));
        return f;
    }
    return vitna_f16_to_f32(h);
}

static inline void ops_q4k_scales(const uint8_t* s, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t utmp[4];
    memcpy(utmp, s, 12);
    const uint32_t kmask1 = 0x3f3f3f3fu, kmask2 = 0x0f0f0f0fu, kmask3 = 0x03030303u;
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    memcpy(sc, &utmp[0], 8);
    memcpy(mn, &utmp[2], 8);
}

/* Fused bit-exact AVX2+FMA Q8_0 matvec: 4 output rows share each load of x,
 * with exact per-weight mul_ps and the same a0/a1 FMA accumulator order as
 * matvec_blocks_avx2. */
VITNA_OPS_AVX2
static void matvec_q8_0_avx2(const void* w, const float* x, float* y, size_t rows, size_t cols) {
    const size_t n_blocks = cols / 32;
    const size_t row_bytes = n_blocks * 34;
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t* p0 = (const uint8_t*)w + (r + 0) * row_bytes;
        const uint8_t* p1 = (const uint8_t*)w + (r + 1) * row_bytes;
        const uint8_t* p2 = (const uint8_t*)w + (r + 2) * row_bytes;
        const uint8_t* p3 = (const uint8_t*)w + (r + 3) * row_bytes;
        __m256 a00 = _mm256_setzero_ps(), a01 = a00;
        __m256 a10 = a00, a11 = a00;
        __m256 a20 = a00, a21 = a00;
        __m256 a30 = a00, a31 = a00;
        for (size_t b = 0; b < n_blocks; b++, p0 += 34, p1 += 34, p2 += 34, p3 += 34) {
            const __m256 d0 = _mm256_set1_ps(ops_f16_to_f32(ops_u16le(p0)));
            const __m256 d1 = _mm256_set1_ps(ops_f16_to_f32(ops_u16le(p1)));
            const __m256 d2 = _mm256_set1_ps(ops_f16_to_f32(ops_u16le(p2)));
            const __m256 d3 = _mm256_set1_ps(ops_f16_to_f32(ops_u16le(p3)));
            const float* xp = x + b * 32;
            for (int l = 0; l < 32; l += 16) {
                const __m256 x0 = _mm256_loadu_ps(xp + l);
                const __m256 x1 = _mm256_loadu_ps(xp + l + 8);
                __m128i q = _mm_loadu_si128((const __m128i*)(p0 + 2 + l));
                a00 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d0), x0, a00);
                a01 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), d0), x1, a01);
                q = _mm_loadu_si128((const __m128i*)(p1 + 2 + l));
                a10 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d1), x0, a10);
                a11 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), d1), x1, a11);
                q = _mm_loadu_si128((const __m128i*)(p2 + 2 + l));
                a20 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d2), x0, a20);
                a21 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), d2), x1, a21);
                q = _mm_loadu_si128((const __m128i*)(p3 + 2 + l));
                a30 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d3), x0, a30);
                a31 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), d3), x1, a31);
            }
        }
        y[r + 0] = hsum256(_mm256_add_ps(a00, a01));
        y[r + 1] = hsum256(_mm256_add_ps(a10, a11));
        y[r + 2] = hsum256(_mm256_add_ps(a20, a21));
        y[r + 3] = hsum256(_mm256_add_ps(a30, a31));
    }
    for (; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (size_t b = 0; b < n_blocks; b++, p += 34) {
            const __m256 d = _mm256_set1_ps(ops_f16_to_f32(ops_u16le(p)));
            const float* xp = x + b * 32;
            for (int l = 0; l < 32; l += 16) {
                const __m128i q = _mm_loadu_si128((const __m128i*)(p + 2 + l));
                a0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d), _mm256_loadu_ps(xp + l), a0);
                a1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), d), _mm256_loadu_ps(xp + l + 8), a1);
            }
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}

/* Fused bit-exact AVX2+FMA Q4_K matvec: 2 output rows share each load of x
 * without register spilling, zero stack buffer, exact non-contracted (d1 * q) - m1. */
VITNA_OPS_AVX2
static void matvec_q4_k_avx2(const void* w, const float* x, float* y, size_t rows, size_t cols) {
    const size_t n_blocks = cols / 256;
    const size_t row_bytes = n_blocks * 144;
    const __m128i low4 = _mm_set1_epi8(0x0F);
    size_t r = 0;
    for (; r + 2 <= rows; r += 2) {
        const uint8_t* p0 = (const uint8_t*)w + (r + 0) * row_bytes;
        const uint8_t* p1 = (const uint8_t*)w + (r + 1) * row_bytes;
        __m256 a00 = _mm256_setzero_ps(), a01 = a00;
        __m256 a10 = a00, a11 = a00;
        for (size_t b = 0; b < n_blocks; b++, p0 += 144, p1 += 144) {
            const float d0 = ops_f16_to_f32(ops_u16le(p0)), dm0 = ops_f16_to_f32(ops_u16le(p0 + 2));
            const float d1 = ops_f16_to_f32(ops_u16le(p1)), dm1 = ops_f16_to_f32(ops_u16le(p1 + 2));
            uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
            ops_q4k_scales(p0 + 4, sc0, mn0);
            ops_q4k_scales(p1 + 4, sc1, mn1);
            const float* xb = x + b * 256;
            for (int g = 0; g < 8; g++) {
                const __m256 s0v = _mm256_set1_ps(d0 * (float)sc0[g]), m0v = _mm256_set1_ps(dm0 * (float)mn0[g]);
                const __m256 s1v = _mm256_set1_ps(d1 * (float)sc1[g]), m1v = _mm256_set1_ps(dm1 * (float)mn1[g]);
                const int qoff = 16 + 32 * (g >> 1);
                const int odd = g & 1;
                const float* xg = xb + 32 * g;
                for (int l = 0; l < 32; l += 16) {
                    const __m256 x0 = _mm256_loadu_ps(xg + l);
                    const __m256 x1 = _mm256_loadu_ps(xg + l + 8);
                    __m128i v = _mm_loadu_si128((const __m128i*)(p0 + qoff + l));
                    if (odd) v = _mm_srli_epi16(v, 4);
                    v = _mm_and_si128(v, low4);
                    a00 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s0v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v))), m0v), x0, a00);
                    a01 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s0v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)))), m0v), x1, a01);
                    v = _mm_loadu_si128((const __m128i*)(p1 + qoff + l));
                    if (odd) v = _mm_srli_epi16(v, 4);
                    v = _mm_and_si128(v, low4);
                    a10 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s1v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v))), m1v), x0, a10);
                    a11 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s1v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)))), m1v), x1, a11);
                }
            }
        }
        y[r + 0] = hsum256(_mm256_add_ps(a00, a01));
        y[r + 1] = hsum256(_mm256_add_ps(a10, a11));
    }
    for (; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (size_t b = 0; b < n_blocks; b++, p += 144) {
            const float d = ops_f16_to_f32(ops_u16le(p)), dm = ops_f16_to_f32(ops_u16le(p + 2));
            uint8_t sc[8], mn[8];
            ops_q4k_scales(p + 4, sc, mn);
            const float* xb = x + b * 256;
            for (int g = 0; g < 8; g++) {
                const __m256 sv = _mm256_set1_ps(d * (float)sc[g]), mv = _mm256_set1_ps(dm * (float)mn[g]);
                const uint8_t* q = p + 16 + 32 * (g >> 1);
                const int odd = g & 1;
                const float* xg = xb + 32 * g;
                for (int l = 0; l < 32; l += 16) {
                    __m128i v = _mm_loadu_si128((const __m128i*)(q + l));
                    if (odd) v = _mm_srli_epi16(v, 4);
                    v = _mm_and_si128(v, low4);
                    a0 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(sv, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v))), mv), _mm256_loadu_ps(xg + l), a0);
                    a1 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(sv, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)))), mv), _mm256_loadu_ps(xg + l + 8), a1);
                }
            }
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}

/* Fused bit-exact AVX2+FMA Q5_K matvec (2 rows simultaneously). */
VITNA_OPS_AVX2
static void matvec_q5_k_avx2(const void* w, const float* x, float* y, size_t rows, size_t cols) {
    const size_t n_blocks = cols / 256;
    const size_t row_bytes = n_blocks * 176;
    const __m128i low4 = _mm_set1_epi8(0x0F);
    const __m128i bit4 = _mm_set1_epi8(0x10);
    size_t r = 0;
    for (; r + 2 <= rows; r += 2) {
        const uint8_t* p0 = (const uint8_t*)w + (r + 0) * row_bytes;
        const uint8_t* p1 = (const uint8_t*)w + (r + 1) * row_bytes;
        __m256 a00 = _mm256_setzero_ps(), a01 = a00;
        __m256 a10 = a00, a11 = a00;
        for (size_t b = 0; b < n_blocks; b++, p0 += 176, p1 += 176) {
            const float d0 = ops_f16_to_f32(ops_u16le(p0)), dm0 = ops_f16_to_f32(ops_u16le(p0 + 2));
            const float d1 = ops_f16_to_f32(ops_u16le(p1)), dm1 = ops_f16_to_f32(ops_u16le(p1 + 2));
            uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
            ops_q4k_scales(p0 + 4, sc0, mn0);
            ops_q4k_scales(p1 + 4, sc1, mn1);
            const __m128i qh0_a = _mm_loadu_si128((const __m128i*)(p0 + 16));
            const __m128i qh0_b = _mm_loadu_si128((const __m128i*)(p0 + 32));
            const __m128i qh1_a = _mm_loadu_si128((const __m128i*)(p1 + 16));
            const __m128i qh1_b = _mm_loadu_si128((const __m128i*)(p1 + 32));
            const float* xb = x + b * 256;
            for (int g = 0; g < 8; g++) {
                const __m256 s0v = _mm256_set1_ps(d0 * (float)sc0[g]), m0v = _mm256_set1_ps(dm0 * (float)mn0[g]);
                const __m256 s1v = _mm256_set1_ps(d1 * (float)sc1[g]), m1v = _mm256_set1_ps(dm1 * (float)mn1[g]);
                const __m128i hmask = _mm_set1_epi8((char)(1u << g));
                const int qoff = 48 + 32 * (g >> 1);
                const int odd = g & 1;
                const float* xg = xb + 32 * g;
                for (int l = 0; l < 32; l += 16) {
                    const __m256 x0 = _mm256_loadu_ps(xg + l);
                    const __m256 x1 = _mm256_loadu_ps(xg + l + 8);
                    const __m128i qh0 = l ? qh0_b : qh0_a;
                    const __m128i qh1 = l ? qh1_b : qh1_a;

                    __m128i v = _mm_loadu_si128((const __m128i*)(p0 + qoff + l));
                    if (odd) v = _mm_srli_epi16(v, 4);
                    v = _mm_or_si128(_mm_and_si128(v, low4), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh0, hmask), hmask), bit4));
                    a00 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s0v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v))), m0v), x0, a00);
                    a01 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s0v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)))), m0v), x1, a01);

                    v = _mm_loadu_si128((const __m128i*)(p1 + qoff + l));
                    if (odd) v = _mm_srli_epi16(v, 4);
                    v = _mm_or_si128(_mm_and_si128(v, low4), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh1, hmask), hmask), bit4));
                    a10 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s1v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v))), m1v), x0, a10);
                    a11 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(s1v, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)))), m1v), x1, a11);
                }
            }
        }
        y[r + 0] = hsum256(_mm256_add_ps(a00, a01));
        y[r + 1] = hsum256(_mm256_add_ps(a10, a11));
    }
    for (; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (size_t b = 0; b < n_blocks; b++, p += 176) {
            const float d = ops_f16_to_f32(ops_u16le(p)), dm = ops_f16_to_f32(ops_u16le(p + 2));
            uint8_t sc[8], mn[8];
            ops_q4k_scales(p + 4, sc, mn);
            const __m128i qh_a = _mm_loadu_si128((const __m128i*)(p + 16));
            const __m128i qh_b = _mm_loadu_si128((const __m128i*)(p + 32));
            const float* xb = x + b * 256;
            for (int g = 0; g < 8; g++) {
                const __m256 sv = _mm256_set1_ps(d * (float)sc[g]), mv = _mm256_set1_ps(dm * (float)mn[g]);
                const __m128i hmask = _mm_set1_epi8((char)(1u << g));
                const uint8_t* q = p + 48 + 32 * (g >> 1);
                const int odd = g & 1;
                const float* xg = xb + 32 * g;
                for (int l = 0; l < 32; l += 16) {
                    const __m128i qh = l ? qh_b : qh_a;
                    __m128i v = _mm_loadu_si128((const __m128i*)(q + l));
                    if (odd) v = _mm_srli_epi16(v, 4);
                    v = _mm_or_si128(_mm_and_si128(v, low4), _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh, hmask), hmask), bit4));
                    a0 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(sv, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v))), mv), _mm256_loadu_ps(xg + l), a0);
                    a1 = _mm256_fmadd_ps(_mm256_sub_ps(_mm256_mul_ps(sv, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(v, 8)))), mv), _mm256_loadu_ps(xg + l + 8), a1);
                }
            }
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}

/* Fused bit-exact AVX2+FMA Q6_K matvec (2 rows simultaneously, immediate shifts,
 * zero stack buffer). */
VITNA_OPS_AVX2
static inline void q6k_acc16(__m128i q, __m256 ds, const __m256i bias, __m256 x0, __m256 x1, __m256* a0, __m256* a1) {
    const __m256 w0 = _mm256_mul_ps(ds, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q), bias)));
    const __m256 w1 = _mm256_mul_ps(ds, _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(q, 8)), bias)));
    *a0 = _mm256_fmadd_ps(w0, x0, *a0);
    *a1 = _mm256_fmadd_ps(w1, x1, *a1);
}

VITNA_OPS_AVX2
static void matvec_q6_k_avx2(const void* w, const float* x, float* y, size_t rows, size_t cols) {
    const size_t n_blocks = cols / 256;
    const size_t row_bytes = n_blocks * 210;
    const __m128i low4 = _mm_set1_epi8(0x0F), low2 = _mm_set1_epi8(0x03);
    const __m256i bias = _mm256_set1_epi32(32);
    size_t r = 0;
    for (; r + 2 <= rows; r += 2) {
        const uint8_t* p0 = (const uint8_t*)w + (r + 0) * row_bytes;
        const uint8_t* p1 = (const uint8_t*)w + (r + 1) * row_bytes;
        __m256 a00 = _mm256_setzero_ps(), a01 = a00;
        __m256 a10 = a00, a11 = a00;
        for (size_t b = 0; b < n_blocks; b++, p0 += 210, p1 += 210) {
            const float d0 = ops_f16_to_f32(ops_u16le(p0 + 208));
            const float d1 = ops_f16_to_f32(ops_u16le(p1 + 208));
            const int8_t* sc0 = (const int8_t*)(p0 + 192);
            const int8_t* sc1 = (const int8_t*)(p1 + 192);
            const float* xb = x + b * 256;
            for (int h = 0; h < 2; h++) {
                const uint8_t* ql0 = p0 + 64 * h;
                const uint8_t* qh0 = p0 + 128 + 32 * h;
                const uint8_t* ql1 = p1 + 64 * h;
                const uint8_t* qh1 = p1 + 128 + 32 * h;
                const float* xh = xb + 128 * h;
                const int sb = 8 * h;

                /* r = 0: lo from ql+0 (shift 0), hi from qh (shift 0) */
                for (int l = 0; l < 32; l += 16) {
                    const __m256 x0 = _mm256_loadu_ps(xh + l), x1 = _mm256_loadu_ps(xh + l + 8);
                    const int si = sb + (l >> 4);
                    const __m128i q0 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128((const __m128i*)(ql0 + l)), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128((const __m128i*)(qh0 + l)), low2), 4));
                    q6k_acc16(q0, _mm256_set1_ps(d0 * (float)sc0[si]), bias, x0, x1, &a00, &a01);
                    const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128((const __m128i*)(ql1 + l)), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128((const __m128i*)(qh1 + l)), low2), 4));
                    q6k_acc16(q1, _mm256_set1_ps(d1 * (float)sc1[si]), bias, x0, x1, &a10, &a11);
                }
                /* r = 1: lo from ql+32 (shift 0), hi from qh (shift 2) */
                for (int l = 0; l < 32; l += 16) {
                    const __m256 x0 = _mm256_loadu_ps(xh + 32 + l), x1 = _mm256_loadu_ps(xh + 32 + l + 8);
                    const int si = sb + 2 + (l >> 4);
                    const __m128i q0 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128((const __m128i*)(ql0 + 32 + l)), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh0 + l)), 2), low2), 4));
                    q6k_acc16(q0, _mm256_set1_ps(d0 * (float)sc0[si]), bias, x0, x1, &a00, &a01);
                    const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_loadu_si128((const __m128i*)(ql1 + 32 + l)), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh1 + l)), 2), low2), 4));
                    q6k_acc16(q1, _mm256_set1_ps(d1 * (float)sc1[si]), bias, x0, x1, &a10, &a11);
                }
                /* r = 2: lo from ql+0 (shift 4), hi from qh (shift 4) */
                for (int l = 0; l < 32; l += 16) {
                    const __m256 x0 = _mm256_loadu_ps(xh + 64 + l), x1 = _mm256_loadu_ps(xh + 64 + l + 8);
                    const int si = sb + 4 + (l >> 4);
                    const __m128i q0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(ql0 + l)), 4), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh0 + l)), 4), low2), 4));
                    q6k_acc16(q0, _mm256_set1_ps(d0 * (float)sc0[si]), bias, x0, x1, &a00, &a01);
                    const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(ql1 + l)), 4), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh1 + l)), 4), low2), 4));
                    q6k_acc16(q1, _mm256_set1_ps(d1 * (float)sc1[si]), bias, x0, x1, &a10, &a11);
                }
                /* r = 3: lo from ql+32 (shift 4), hi from qh (shift 6) */
                for (int l = 0; l < 32; l += 16) {
                    const __m256 x0 = _mm256_loadu_ps(xh + 96 + l), x1 = _mm256_loadu_ps(xh + 96 + l + 8);
                    const int si = sb + 6 + (l >> 4);
                    const __m128i q0 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(ql0 + 32 + l)), 4), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh0 + l)), 6), low2), 4));
                    q6k_acc16(q0, _mm256_set1_ps(d0 * (float)sc0[si]), bias, x0, x1, &a00, &a01);
                    const __m128i q1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(ql1 + 32 + l)), 4), low4),
                                                    _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh1 + l)), 6), low2), 4));
                    q6k_acc16(q1, _mm256_set1_ps(d1 * (float)sc1[si]), bias, x0, x1, &a10, &a11);
                }
            }
        }
        y[r + 0] = hsum256(_mm256_add_ps(a00, a01));
        y[r + 1] = hsum256(_mm256_add_ps(a10, a11));
    }
    for (; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (size_t b = 0; b < n_blocks; b++, p += 210) {
            const float d = ops_f16_to_f32(ops_u16le(p + 208));
            const int8_t* sc = (const int8_t*)(p + 192);
            const float* xb = x + b * 256;
            for (int h = 0; h < 2; h++) {
                const uint8_t* ql = p + 64 * h;
                const uint8_t* qh = p + 128 + 32 * h;
                const float* xh = xb + 128 * h;
                const int sb = 8 * h;
                for (int l = 0; l < 32; l += 16) {
                    const __m128i q = _mm_or_si128(_mm_and_si128(_mm_loadu_si128((const __m128i*)(ql + l)), low4),
                                                   _mm_slli_epi16(_mm_and_si128(_mm_loadu_si128((const __m128i*)(qh + l)), low2), 4));
                    q6k_acc16(q, _mm256_set1_ps(d * (float)sc[sb + (l >> 4)]), bias, _mm256_loadu_ps(xh + l), _mm256_loadu_ps(xh + l + 8), &a0, &a1);
                }
                for (int l = 0; l < 32; l += 16) {
                    const __m128i q = _mm_or_si128(_mm_and_si128(_mm_loadu_si128((const __m128i*)(ql + 32 + l)), low4),
                                                   _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh + l)), 2), low2), 4));
                    q6k_acc16(q, _mm256_set1_ps(d * (float)sc[sb + 2 + (l >> 4)]), bias, _mm256_loadu_ps(xh + 32 + l), _mm256_loadu_ps(xh + 32 + l + 8), &a0, &a1);
                }
                for (int l = 0; l < 32; l += 16) {
                    const __m128i q = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(ql + l)), 4), low4),
                                                   _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh + l)), 4), low2), 4));
                    q6k_acc16(q, _mm256_set1_ps(d * (float)sc[sb + 4 + (l >> 4)]), bias, _mm256_loadu_ps(xh + 64 + l), _mm256_loadu_ps(xh + 64 + l + 8), &a0, &a1);
                }
                for (int l = 0; l < 32; l += 16) {
                    const __m128i q = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(ql + 32 + l)), 4), low4),
                                                   _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(qh + l)), 6), low2), 4));
                    q6k_acc16(q, _mm256_set1_ps(d * (float)sc[sb + 6 + (l >> 4)]), bias, _mm256_loadu_ps(xh + 96 + l), _mm256_loadu_ps(xh + 96 + l + 8), &a0, &a1);
                }
            }
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}

/* Fallback for remaining block formats (Q2_K, Q3_K): each block of a row
   widened into buf, then multiplied in the same two accumulators. */
VITNA_OPS_AVX2
static void matvec_blocks_avx2(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols) {
    const size_t be = vitna_dtype_block_elems(dtype), bb = vitna_dtype_block_bytes(dtype);
    const size_t row_bytes = (size_t)vitna_row_bytes(dtype, cols);
    float buf[BLOCK_MAX];
    for (size_t r = 0; r < rows; r++) {
        const uint8_t* row = (const uint8_t*)w + r * row_bytes;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (size_t c = 0; c < cols; c += be) {
            vitna_dequant(row + c / be * bb, dtype, buf, be);
            for (size_t i = 0; i < be; i += 16) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(buf + i), _mm256_loadu_ps(x + c + i), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(buf + i + 8), _mm256_loadu_ps(x + c + i + 8), a1);
            }
        }
        y[r] = hsum256(_mm256_add_ps(a0, a1));
    }
}
#endif

static int simd_path(void) {
    static int path = -1; /* 0 scalar, 1 avx2+fma, 2 neon */
    if (path < 0) {
        vitna_simd_capabilities_t caps = vitna_detect_simd_capabilities();
#if defined(VITNA_OPS_X86)
        path = (caps.has_avx2 && caps.has_fma) ? 1 : 0;
#elif defined(VITNA_OPS_NEON)
        path = caps.has_neon ? 2 : 0;
#else
        (void)caps;
        path = 0;
#endif
    }
    return path;
}

const char* vitna_matvec_path(void) {
    switch (simd_path()) {
        case 1: return "avx2+fma";
        case 2: return "neon";
        default: return "scalar";
    }
}

void vitna_matvec(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols) {
    int path = simd_path();
#if defined(VITNA_OPS_X86)
    if (path == 1) {
        if (dtype == VITNA_DTYPE_BF16) { matvec_bf16_avx2((const uint16_t*)w, x, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_F32) { matvec_f32_avx2((const float*)w, x, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_Q4_K) { matvec_q4_k_avx2(w, x, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_Q6_K) { matvec_q6_k_avx2(w, x, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_Q5_K) { matvec_q5_k_avx2(w, x, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_Q8_0) { matvec_q8_0_avx2(w, x, y, rows, cols); return; }
        if (vitna_dtype_is_block(dtype)) { matvec_blocks_avx2(w, dtype, x, y, rows, cols); return; }
    }
#elif defined(VITNA_OPS_NEON)
    if (path == 2) {
        if (dtype == VITNA_DTYPE_BF16) { matvec_bf16_neon((const uint16_t*)w, x, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_F32) { matvec_f32_neon((const float*)w, x, y, rows, cols); return; }
    }
#endif
    (void)path;
    vitna_matvec_scalar(w, dtype, x, y, rows, cols);
}

/* Fewest weight elements worth waking worker threads for. Below this, running
 * inline on the caller avoids thread wakeup latency. */
#define MATVEC_MT_MIN_WORK ((size_t)16384)
#define MATVEC_MULTI_MAX 4

typedef struct {
    const void* w;
    vitna_dtype_t dtype;
    const float* x;
    float* y;
    size_t rows;
    size_t cols;
    size_t row_bytes;
    size_t chunk;
} matvec_job_t;

static void matvec_pool_task(void* arg, size_t task, size_t worker) {
    (void)worker;
    const matvec_job_t* j = (const matvec_job_t*)arg;
    const size_t r0 = task * j->chunk;
    const size_t r1 = r0 + j->chunk < j->rows ? r0 + j->chunk : j->rows;
    const uint8_t* w_slice = (const uint8_t*)j->w + r0 * j->row_bytes;
    vitna_matvec(w_slice, j->dtype, j->x, j->y + r0, r1 - r0, j->cols);
}

static size_t matvec_chunk_size(size_t rows, size_t threads) {
    const size_t target = threads * 4;
    size_t chunk = (rows + target - 1) / target;
    if (chunk < 16 && rows >= threads * 16) chunk = 16;
    if (chunk == 0) chunk = 1;
    return chunk;
}

void vitna_matvec_pool(vitna_pool_t* pool, const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols) {
    const size_t threads = vitna_pool_threads(pool);
    if (!pool || threads <= 1 || rows <= 1 || rows * cols < MATVEC_MT_MIN_WORK) {
        vitna_matvec(w, dtype, x, y, rows, cols);
        return;
    }
    /* Prime lazy SIMD dispatch flags on the caller before worker threads run. */
    (void)simd_path();
    if (vitna_dtype_is_block(dtype)) vitna_dequant(NULL, dtype, NULL, 0);
    const size_t chunk = matvec_chunk_size(rows, threads);
    const size_t tasks = (rows + chunk - 1) / chunk;
    if (tasks <= 1) {
        vitna_matvec(w, dtype, x, y, rows, cols);
        return;
    }
    matvec_job_t job;
    job.w = w;
    job.dtype = dtype;
    job.x = x;
    job.y = y;
    job.rows = rows;
    job.cols = cols;
    job.row_bytes = (size_t)vitna_row_bytes(dtype, cols);
    job.chunk = chunk;
    vitna_pool_run(pool, tasks, matvec_pool_task, &job);
}

typedef struct {
    const vitna_matvec_out_t* outs;
    size_t n_out;
    const float* x;
    size_t cols;
    size_t row_bytes[MATVEC_MULTI_MAX];
    size_t task_base[MATVEC_MULTI_MAX + 1];
    size_t chunk;
} matvec_multi_job_t;

static void matvec_multi_task(void* arg, size_t task, size_t worker) {
    (void)worker;
    const matvec_multi_job_t* j = (const matvec_multi_job_t*)arg;
    size_t m = 0;
    while (m + 1 < j->n_out && task >= j->task_base[m + 1]) m++;
    const size_t local = task - j->task_base[m];
    const vitna_matvec_out_t* o = &j->outs[m];
    const size_t r0 = local * j->chunk;
    const size_t r1 = r0 + j->chunk < o->rows ? r0 + j->chunk : o->rows;
    const uint8_t* w_slice = (const uint8_t*)o->w + r0 * j->row_bytes[m];
    vitna_matvec(w_slice, o->dtype, j->x, o->y + r0, r1 - r0, j->cols);
}

void vitna_matvec_multi_pool(vitna_pool_t* pool, const vitna_matvec_out_t* outs, size_t n_out, const float* x, size_t cols) {
    if (n_out == 0) return;
    if (n_out == 1) {
        vitna_matvec_pool(pool, outs[0].w, outs[0].dtype, x, outs[0].y, outs[0].rows, cols);
        return;
    }
    const size_t threads = vitna_pool_threads(pool);
    size_t total_rows = 0;
    for (size_t m = 0; m < n_out; m++) total_rows += outs[m].rows;
    if (!pool || threads <= 1 || total_rows <= 1 || total_rows * cols < MATVEC_MT_MIN_WORK || n_out > MATVEC_MULTI_MAX) {
        for (size_t m = 0; m < n_out; m++) {
            vitna_matvec_pool(pool, outs[m].w, outs[m].dtype, x, outs[m].y, outs[m].rows, cols);
        }
        return;
    }
    (void)simd_path();
    bool any_block = false;
    for (size_t m = 0; m < n_out; m++) any_block = any_block || vitna_dtype_is_block(outs[m].dtype);
    if (any_block) vitna_dequant(NULL, VITNA_DTYPE_Q8_0, NULL, 0);

    matvec_multi_job_t job;
    job.outs = outs;
    job.n_out = n_out;
    job.x = x;
    job.cols = cols;
    job.chunk = matvec_chunk_size(total_rows, threads);
    size_t total_tasks = 0;
    for (size_t m = 0; m < n_out; m++) {
        job.row_bytes[m] = (size_t)vitna_row_bytes(outs[m].dtype, cols);
        job.task_base[m] = total_tasks;
        total_tasks += outs[m].rows ? (outs[m].rows + job.chunk - 1) / job.chunk : 0;
    }
    job.task_base[n_out] = total_tasks;
    vitna_pool_run(pool, total_tasks, matvec_multi_task, &job);
}

/* --- --precision fast: quantized-activation AVX2 integer dot products --- */

static bool simd_f16c(void) {
#if defined(VITNA_OPS_X86)
    static int has = -1;
    if (has < 0) {
  #if defined(_MSC_VER)
        int info[4];
        __cpuid(info, 1);
        has = (info[2] & (1 << 29)) ? 1 : 0;
  #elif defined(__GNUC__) || defined(__clang__)
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        has = (__get_cpuid(1, &eax, &ebx, &ecx, &edx) && (ecx & (1u << 29))) ? 1 : 0;
  #else
        has = 0;
  #endif
    }
    return has == 1;
#else
    return false;
#endif
}

static bool simd_fast_avx2(void) {
    return simd_path() == 1 && simd_f16c();
}

bool vitna_dtype_has_fast_cpu(vitna_dtype_t dtype) {
    return dtype == VITNA_DTYPE_Q4_K || dtype == VITNA_DTYPE_Q5_K || dtype == VITNA_DTYPE_Q6_K || dtype == VITNA_DTYPE_Q8_0;
}

#if defined(VITNA_OPS_X86)
VITNA_OPS_AVX2
static inline float hsum128(__m128 v) {
    __m128 s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

VITNA_OPS_AVX2
static inline float hmax256(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

VITNA_OPS_AVX2
static void quantize_q8k_avx2(const float* x, vitna_q8k_block_t* dst, size_t n) {
    const size_t nb = n / 256;
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    for (size_t b = 0; b < nb; b++) {
        const float* xb = x + b * 256;
        __m256 m0 = _mm256_setzero_ps(), m1 = m0, m2 = m0, m3 = m0;
        for (int i = 0; i < 256; i += 32) {
            m0 = _mm256_max_ps(m0, _mm256_andnot_ps(sign, _mm256_loadu_ps(xb + i)));
            m1 = _mm256_max_ps(m1, _mm256_andnot_ps(sign, _mm256_loadu_ps(xb + i + 8)));
            m2 = _mm256_max_ps(m2, _mm256_andnot_ps(sign, _mm256_loadu_ps(xb + i + 16)));
            m3 = _mm256_max_ps(m3, _mm256_andnot_ps(sign, _mm256_loadu_ps(xb + i + 24)));
        }
        const float amax = hmax256(_mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3)));
        if (amax == 0.0f) {
            memset(&dst[b], 0, sizeof(dst[b]));
            continue;
        }
        const float iscale = 127.0f / amax;
        const __m256 vis = _mm256_set1_ps(iscale);
        dst[b].d = amax / 127.0f;
        for (int g = 0; g < 16; g++) {
            const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(
                _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 16 * g), vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                vmin), vmax);
            const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(
                _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 16 * g + 8), vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)),
                vmin), vmax);
            const __m128i i16_0 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
            const __m128i i16_1 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
            _mm_storeu_si128((__m128i*)(dst[b].qs + 16 * g), _mm_packs_epi16(i16_0, i16_1));
            __m128i s = _mm_add_epi16(i16_0, i16_1);
            s = _mm_add_epi16(s, _mm_srli_si128(s, 8));
            s = _mm_add_epi16(s, _mm_srli_si128(s, 4));
            s = _mm_add_epi16(s, _mm_srli_si128(s, 2));
            dst[b].bsums[g] = (int16_t)_mm_extract_epi16(s, 0);
        }
        for (int g = 0; g < 8; g++) {
            dst[b].bsums32[g] = (int16_t)(dst[b].bsums[2 * g] + dst[b].bsums[2 * g + 1]);
        }
    }
}

VITNA_OPS_AVX2
static void quantize_q8_0_avx2(const float* x, vitna_q8_0_block_t* dst, size_t n) {
    const size_t nb = n / 32;
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    for (size_t b = 0; b < nb; b++) {
        const float* xb = x + b * 32;
        const __m256 v0 = _mm256_loadu_ps(xb + 0);
        const __m256 v1 = _mm256_loadu_ps(xb + 8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);
        const __m256 m = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3)));
        const float amax = hmax256(m);
        if (amax == 0.0f) {
            memset(&dst[b], 0, sizeof(dst[b]));
            continue;
        }
        const float iscale = 127.0f / amax;
        const __m256 vis = _mm256_set1_ps(iscale);
        dst[b].d = amax / 127.0f;
        const __m256i q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)), vmin), vmax);
        const __m256i q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)), vmin), vmax);
        const __m256i q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)), vmin), vmax);
        const __m256i q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vis), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)), vmin), vmax);
        const __m128i p0 = _mm_packs_epi16(_mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1)),
                                           _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1)));
        const __m128i p1 = _mm_packs_epi16(_mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1)),
                                           _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1)));
        _mm_storeu_si128((__m128i*)(dst[b].qs + 0), p0);
        _mm_storeu_si128((__m128i*)(dst[b].qs + 16), p1);
    }
}
#endif

void vitna_quantize_q8k(const float* x, vitna_q8k_block_t* dst, size_t n) {
#if defined(VITNA_OPS_X86)
    if (simd_path() == 1) { quantize_q8k_avx2(x, dst, n); return; }
#endif
    const size_t nb = n / 256;
    for (size_t b = 0; b < nb; b++) {
        const float* xb = x + b * 256;
        float amax = 0.0f;
        for (int i = 0; i < 256; i++) {
            const float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            memset(&dst[b], 0, sizeof(dst[b]));
            continue;
        }
        const float iscale = 127.0f / amax;
        dst[b].d = amax / 127.0f;
        for (int g = 0; g < 16; g++) {
            int s = 0;
            for (int l = 0; l < 16; l++) {
                int v = (int)lrintf(xb[16 * g + l] * iscale);
                if (v > 127) v = 127;
                else if (v < -127) v = -127;
                dst[b].qs[16 * g + l] = (int8_t)v;
                s += v;
            }
            dst[b].bsums[g] = (int16_t)s;
        }
        for (int g = 0; g < 8; g++) {
            dst[b].bsums32[g] = (int16_t)(dst[b].bsums[2 * g] + dst[b].bsums[2 * g + 1]);
        }
    }
}

void vitna_quantize_q8_0(const float* x, vitna_q8_0_block_t* dst, size_t n) {
#if defined(VITNA_OPS_X86)
    if (simd_path() == 1) { quantize_q8_0_avx2(x, dst, n); return; }
#endif
    const size_t nb = n / 32;
    for (size_t b = 0; b < nb; b++) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            const float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            memset(&dst[b], 0, sizeof(dst[b]));
            continue;
        }
        const float iscale = 127.0f / amax;
        dst[b].d = amax / 127.0f;
        for (int i = 0; i < 32; i++) {
            int v = (int)lrintf(xb[i] * iscale);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            dst[b].qs[i] = (int8_t)v;
        }
    }
}

#if defined(VITNA_OPS_X86)
static inline uint32_t ops_u32le(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

VITNA_OPS_AVX2_F16C
static void matvec_q4_k_q8k_avx2(const void* w, const vitna_q8k_block_t* xk, float* y, size_t rows, size_t cols) {
    const size_t nb = cols / 256;
    const size_t row_bytes = nb * 144;
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        __m128 acc_m = _mm_setzero_ps();
        for (size_t b = 0; b < nb; b++, p += 144) {
            uint32_t u0, u1, u2;
            memcpy(&u0, p + 4, 4);
            memcpy(&u1, p + 8, 4);
            memcpy(&u2, p + 12, 4);
            const uint32_t km1 = 0x3f3f3f3fu, km2 = 0x0f0f0f0fu, km3 = 0x03030303u;
            const uint64_t sc_packed = (uint64_t)(u0 & km1) |
                                       ((uint64_t)((u2 & km2) | (((u0 >> 6) & km3) << 4)) << 32);
            const uint64_t mn_packed = (uint64_t)(u1 & km1) |
                                       ((uint64_t)(((u2 >> 4) & km2) | (((u1 >> 6) & km3) << 4)) << 32);
            __m128i sc_cur = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)sc_packed));
            const __m128i mn16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)mn_packed));

            const __m128 dm_vec = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((int)ops_u32le(p))),
                                             _mm_broadcast_ss(&xk[b].d));
            const __m128i prod_m = _mm_madd_epi16(mn16, _mm_loadu_si128((const __m128i*)xk[b].bsums32));
            acc_m = _mm_fnmadd_ps(_mm_shuffle_ps(dm_vec, dm_vec, _MM_SHUFFLE(1, 1, 1, 1)),
                                  _mm_cvtepi32_ps(prod_m), acc_m);

            __m256i sumi = _mm256_setzero_si256();
            const int8_t* xq = xk[b].qs;
            const uint8_t* qs = p + 16;
            for (int j = 0; j < 4; j++) {
                const __m256i q = _mm256_loadu_si256((const __m256i*)(qs + 32 * j));
                const __m256i p_lo = _mm256_maddubs_epi16(_mm256_and_si256(q, low4),
                                                          _mm256_loadu_si256((const __m256i*)(xq + 64 * j)));
                const __m256i p_hi = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(q, 4), low4),
                                                          _mm256_loadu_si256((const __m256i*)(xq + 64 * j + 32)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p_lo, _mm256_broadcastw_epi16(sc_cur)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p_hi, _mm256_broadcastw_epi16(_mm_srli_si128(sc_cur, 2))));
                sc_cur = _mm_srli_si128(sc_cur, 4);
            }
            acc = _mm256_fmadd_ps(_mm256_broadcastss_ps(dm_vec), _mm256_cvtepi32_ps(sumi), acc);
        }
        y[r] = hsum256(acc) + hsum128(acc_m);
    }
}

VITNA_OPS_AVX2_F16C
static void matvec_q5_k_q8k_avx2(const void* w, const vitna_q8k_block_t* xk, float* y, size_t rows, size_t cols) {
    const size_t nb = cols / 256;
    const size_t row_bytes = nb * 176;
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    const __m256i bit4 = _mm256_set1_epi8(0x10);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        __m128 acc_m = _mm_setzero_ps();
        for (size_t b = 0; b < nb; b++, p += 176) {
            uint32_t u0, u1, u2;
            memcpy(&u0, p + 4, 4);
            memcpy(&u1, p + 8, 4);
            memcpy(&u2, p + 12, 4);
            const uint32_t km1 = 0x3f3f3f3fu, km2 = 0x0f0f0f0fu, km3 = 0x03030303u;
            const uint64_t sc_packed = (uint64_t)(u0 & km1) |
                                       ((uint64_t)((u2 & km2) | (((u0 >> 6) & km3) << 4)) << 32);
            const uint64_t mn_packed = (uint64_t)(u1 & km1) |
                                       ((uint64_t)(((u2 >> 4) & km2) | (((u1 >> 6) & km3) << 4)) << 32);
            __m128i sc_cur = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)sc_packed));
            const __m128i mn16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)mn_packed));

            const __m128 dm_vec = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((int)ops_u32le(p))),
                                             _mm_broadcast_ss(&xk[b].d));
            const __m128i prod_m = _mm_madd_epi16(mn16, _mm_loadu_si128((const __m128i*)xk[b].bsums32));
            acc_m = _mm_fnmadd_ps(_mm_shuffle_ps(dm_vec, dm_vec, _MM_SHUFFLE(1, 1, 1, 1)),
                                  _mm_cvtepi32_ps(prod_m), acc_m);

            const __m256i qh = _mm256_loadu_si256((const __m256i*)(p + 16));
            __m256i sumi = _mm256_setzero_si256();
            const int8_t* xq = xk[b].qs;
            const uint8_t* qs = p + 48;
            for (int j = 0; j < 4; j++) {
                const __m256i q = _mm256_loadu_si256((const __m256i*)(qs + 32 * j));
                const __m256i hm0 = _mm256_set1_epi8((char)(1u << (2 * j)));
                const __m256i hm1 = _mm256_set1_epi8((char)(1u << (2 * j + 1)));
                const __m256i q_lo = _mm256_or_si256(_mm256_and_si256(q, low4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, hm0), hm0), bit4));
                const __m256i q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), low4), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, hm1), hm1), bit4));
                const __m256i p_lo = _mm256_maddubs_epi16(q_lo, _mm256_loadu_si256((const __m256i*)(xq + 64 * j)));
                const __m256i p_hi = _mm256_maddubs_epi16(q_hi, _mm256_loadu_si256((const __m256i*)(xq + 64 * j + 32)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p_lo, _mm256_broadcastw_epi16(sc_cur)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p_hi, _mm256_broadcastw_epi16(_mm_srli_si128(sc_cur, 2))));
                sc_cur = _mm_srli_si128(sc_cur, 4);
            }
            acc = _mm256_fmadd_ps(_mm256_broadcastss_ps(dm_vec), _mm256_cvtepi32_ps(sumi), acc);
        }
        y[r] = hsum256(acc) + hsum128(acc_m);
    }
}

VITNA_OPS_AVX2_F16C
static void matvec_q6_k_q8k_avx2(const void* w, const vitna_q8k_block_t* xk, float* y, size_t rows, size_t cols) {
    const size_t nb = cols / 256;
    const size_t row_bytes = nb * 210;
    const __m256i low4 = _mm256_set1_epi8(0x0F);
    const __m256i mask30 = _mm256_set1_epi8(0x30);
    const __m256i shuf01 = _mm256_setr_epi8(
        0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,  2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    const __m256i shuf23 = _mm256_setr_epi8(
        4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,  6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7);
    const __m256i shuf45 = _mm256_setr_epi8(
        8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,  10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11);
    const __m256i shuf67 = _mm256_setr_epi8(
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,  14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15);
    for (size_t r = 0; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; b++, p += 210) {
            const int8_t* xq = xk[b].qs;
            const __m256i sc_all = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(p + 192)));
            __m256i sumi = _mm256_sub_epi32(
                _mm256_setzero_si256(),
                _mm256_slli_epi32(_mm256_madd_epi16(sc_all, _mm256_loadu_si256((const __m256i*)xk[b].bsums)), 5));
            for (int h = 0; h < 2; h++) {
                const __m128i sc_h = (h == 0) ? _mm256_castsi256_si128(sc_all) : _mm256_extracti128_si256(sc_all, 1);
                const __m256i sc_dup = _mm256_broadcastsi128_si256(sc_h);
                const __m256i la = _mm256_loadu_si256((const __m256i*)(p + 64 * h));
                const __m256i lb = _mm256_loadu_si256((const __m256i*)(p + 64 * h + 32));
                const __m256i hv = _mm256_loadu_si256((const __m256i*)(p + 128 + 32 * h));
                const __m256i q0 = _mm256_or_si256(_mm256_and_si256(la, low4), _mm256_and_si256(_mm256_slli_epi16(hv, 4), mask30));
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(lb, low4), _mm256_and_si256(_mm256_slli_epi16(hv, 2), mask30));
                const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), low4), _mm256_and_si256(hv, mask30));
                const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), low4), _mm256_and_si256(_mm256_srli_epi16(hv, 2), mask30));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i*)(xq + 128 * h + 0))), _mm256_shuffle_epi8(sc_dup, shuf01)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i*)(xq + 128 * h + 32))), _mm256_shuffle_epi8(sc_dup, shuf23)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i*)(xq + 128 * h + 64))), _mm256_shuffle_epi8(sc_dup, shuf45)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i*)(xq + 128 * h + 96))), _mm256_shuffle_epi8(sc_dup, shuf67)));
            }
            const __m128 dv = _mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128((int)ops_u16le(p + 208))), _mm_load_ss(&xk[b].d));
            acc = _mm256_fmadd_ps(_mm256_broadcastss_ps(dv), _mm256_cvtepi32_ps(sumi), acc);
        }
        y[r] = hsum256(acc);
    }
}

VITNA_OPS_AVX2_F16C
static void matvec_q8_0_q8_0_avx2(const void* w, const vitna_q8_0_block_t* x8, float* y, size_t rows, size_t cols) {
    const size_t nb = cols / 32;
    const size_t row_bytes = nb * 34;
    const __m256i ones = _mm256_set1_epi16(1);
    size_t r = 0;
    for (; r + 2 <= rows; r += 2) {
        const uint8_t* p0 = (const uint8_t*)w + (r + 0) * row_bytes;
        const uint8_t* p1 = (const uint8_t*)w + (r + 1) * row_bytes;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0;
        for (size_t b = 0; b < nb; b++, p0 += 34, p1 += 34) {
            const __m128 dx = _mm_load_ss(&x8[b].d);
            const __m256i xv = _mm256_loadu_si256((const __m256i*)x8[b].qs);
            const __m256i q0 = _mm256_loadu_si256((const __m256i*)(p0 + 2));
            const __m256i dp0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q0, q0), _mm256_sign_epi8(xv, q0)), ones);
            acc0 = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128((int)ops_u16le(p0))), dx)), _mm256_cvtepi32_ps(dp0), acc0);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*)(p1 + 2));
            const __m256i dp1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q1, q1), _mm256_sign_epi8(xv, q1)), ones);
            acc1 = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128((int)ops_u16le(p1))), dx)), _mm256_cvtepi32_ps(dp1), acc1);
        }
        y[r + 0] = hsum256(acc0);
        y[r + 1] = hsum256(acc1);
    }
    for (; r < rows; r++) {
        const uint8_t* p = (const uint8_t*)w + r * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        for (size_t b = 0; b < nb; b++, p += 34) {
            const __m256i xv = _mm256_loadu_si256((const __m256i*)x8[b].qs);
            const __m256i q = _mm256_loadu_si256((const __m256i*)(p + 2));
            const __m256i dp = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q, q), _mm256_sign_epi8(xv, q)), ones);
            acc = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128((int)ops_u16le(p))), _mm_load_ss(&x8[b].d))), _mm256_cvtepi32_ps(dp), acc);
        }
        y[r] = hsum256(acc);
    }
}
#endif

void vitna_matvec_q8(const void* w, vitna_dtype_t dtype, const vitna_q8k_block_t* xk, const vitna_q8_0_block_t* x8,
                     const float* xf, float* y, size_t rows, size_t cols) {
#if defined(VITNA_OPS_X86)
    if (simd_fast_avx2()) {
        if (dtype == VITNA_DTYPE_Q4_K && xk && (cols & 255) == 0) { matvec_q4_k_q8k_avx2(w, xk, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_Q6_K && xk && (cols & 255) == 0) { matvec_q6_k_q8k_avx2(w, xk, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_Q5_K && xk && (cols & 255) == 0) { matvec_q5_k_q8k_avx2(w, xk, y, rows, cols); return; }
        if (dtype == VITNA_DTYPE_Q8_0 && x8 && (cols & 31) == 0) { matvec_q8_0_q8_0_avx2(w, x8, y, rows, cols); return; }
    }
#else
    (void)xk;
    (void)x8;
#endif
    vitna_matvec(w, dtype, xf, y, rows, cols);
}

void vitna_matvec_fast(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols) {
#if defined(VITNA_OPS_X86)
    if (simd_fast_avx2() && vitna_dtype_has_fast_cpu(dtype)) {
        if (dtype == VITNA_DTYPE_Q8_0 && (cols & 31) == 0) {
            vitna_q8_0_block_t stack8[256];
            const size_t nb = cols / 32;
            vitna_q8_0_block_t* x8 = nb <= 256 ? stack8 : (vitna_q8_0_block_t*)malloc(nb * sizeof(vitna_q8_0_block_t));
            if (x8) {
                vitna_quantize_q8_0(x, x8, cols);
                matvec_q8_0_q8_0_avx2(w, x8, y, rows, cols);
                if (x8 != stack8) free(x8);
                return;
            }
        } else if (dtype != VITNA_DTYPE_Q8_0 && (cols & 255) == 0) {
            vitna_q8k_block_t stackk[64];
            const size_t nb = cols / 256;
            vitna_q8k_block_t* xk = nb <= 64 ? stackk : (vitna_q8k_block_t*)malloc(nb * sizeof(vitna_q8k_block_t));
            if (xk) {
                vitna_quantize_q8k(x, xk, cols);
                vitna_matvec_q8(w, dtype, xk, NULL, x, y, rows, cols);
                if (xk != stackk) free(xk);
                return;
            }
        }
    }
#endif
    vitna_matvec(w, dtype, x, y, rows, cols);
}

typedef struct {
    const void* w;
    vitna_dtype_t dtype;
    const vitna_q8k_block_t* xk;
    const vitna_q8_0_block_t* x8;
    const float* xf;
    float* y;
    size_t rows;
    size_t cols;
    size_t row_bytes;
    size_t chunk;
} matvec_fast_job_t;

static void matvec_pool_fast_task(void* arg, size_t task, size_t worker) {
    (void)worker;
    const matvec_fast_job_t* j = (const matvec_fast_job_t*)arg;
    const size_t r0 = task * j->chunk;
    const size_t r1 = r0 + j->chunk < j->rows ? r0 + j->chunk : j->rows;
    const uint8_t* w_slice = (const uint8_t*)j->w + r0 * j->row_bytes;
    vitna_matvec_q8(w_slice, j->dtype, j->xk, j->x8, j->xf, j->y + r0, r1 - r0, j->cols);
}

void vitna_matvec_pool_fast(vitna_pool_t* pool, const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols) {
    if (!vitna_dtype_has_fast_cpu(dtype) || !simd_fast_avx2()) {
        vitna_matvec_pool(pool, w, dtype, x, y, rows, cols);
        return;
    }
    const size_t threads = vitna_pool_threads(pool);
    if (!pool || threads <= 1 || rows <= 1 || rows * cols < MATVEC_MT_MIN_WORK) {
        vitna_matvec_fast(w, dtype, x, y, rows, cols);
        return;
    }
    vitna_q8k_block_t stackk[64];
    vitna_q8_0_block_t stack8[256];
    vitna_q8k_block_t* xk = NULL;
    vitna_q8_0_block_t* x8 = NULL;
    if (dtype == VITNA_DTYPE_Q8_0 && (cols & 31) == 0) {
        const size_t nb = cols / 32;
        x8 = nb <= 256 ? stack8 : (vitna_q8_0_block_t*)malloc(nb * sizeof(vitna_q8_0_block_t));
        if (x8) vitna_quantize_q8_0(x, x8, cols);
    } else if (dtype != VITNA_DTYPE_Q8_0 && (cols & 255) == 0) {
        const size_t nb = cols / 256;
        xk = nb <= 64 ? stackk : (vitna_q8k_block_t*)malloc(nb * sizeof(vitna_q8k_block_t));
        if (xk) vitna_quantize_q8k(x, xk, cols);
    }
    const size_t chunk = matvec_chunk_size(rows, threads);
    const size_t tasks = (rows + chunk - 1) / chunk;
    if (tasks <= 1) {
        vitna_matvec_q8(w, dtype, xk, x8, x, y, rows, cols);
    } else {
        matvec_fast_job_t job = { w, dtype, xk, x8, x, y, rows, cols, (size_t)vitna_row_bytes(dtype, cols), chunk };
        vitna_pool_run(pool, tasks, matvec_pool_fast_task, &job);
    }
    if (xk && xk != stackk) free(xk);
    if (x8 && x8 != stack8) free(x8);
}

typedef struct {
    const vitna_matvec_out_t* outs;
    size_t n_out;
    const vitna_q8k_block_t* xk;
    const vitna_q8_0_block_t* x8;
    const float* xf;
    size_t cols;
    size_t row_bytes[MATVEC_MULTI_MAX];
    size_t task_base[MATVEC_MULTI_MAX + 1];
    size_t chunk;
} matvec_multi_fast_job_t;

static void matvec_multi_fast_task(void* arg, size_t task, size_t worker) {
    (void)worker;
    const matvec_multi_fast_job_t* j = (const matvec_multi_fast_job_t*)arg;
    size_t m = 0;
    while (m + 1 < j->n_out && task >= j->task_base[m + 1]) m++;
    const size_t local = task - j->task_base[m];
    const vitna_matvec_out_t* o = &j->outs[m];
    const size_t r0 = local * j->chunk;
    const size_t r1 = r0 + j->chunk < o->rows ? r0 + j->chunk : o->rows;
    const uint8_t* w_slice = (const uint8_t*)o->w + r0 * j->row_bytes[m];
    vitna_matvec_q8(w_slice, o->dtype, j->xk, j->x8, j->xf, o->y + r0, r1 - r0, j->cols);
}

void vitna_matvec_multi_pool_fast(vitna_pool_t* pool, const vitna_matvec_out_t* outs, size_t n_out, const float* x, size_t cols) {
    if (n_out == 0) return;
    if (n_out == 1) {
        vitna_matvec_pool_fast(pool, outs[0].w, outs[0].dtype, x, outs[0].y, outs[0].rows, cols);
        return;
    }
    if (!simd_fast_avx2()) {
        vitna_matvec_multi_pool(pool, outs, n_out, x, cols);
        return;
    }
    bool need_k = false, need_8 = false;
    size_t total_rows = 0;
    for (size_t m = 0; m < n_out; m++) {
        total_rows += outs[m].rows;
        if (outs[m].dtype == VITNA_DTYPE_Q8_0) need_8 = true;
        else if (vitna_dtype_has_fast_cpu(outs[m].dtype)) need_k = true;
    }
    if (!need_k && !need_8) {
        vitna_matvec_multi_pool(pool, outs, n_out, x, cols);
        return;
    }
    vitna_q8k_block_t stackk[64];
    vitna_q8_0_block_t stack8[256];
    vitna_q8k_block_t* xk = NULL;
    vitna_q8_0_block_t* x8 = NULL;
    if (need_k && (cols & 255) == 0) {
        const size_t nb = cols / 256;
        xk = nb <= 64 ? stackk : (vitna_q8k_block_t*)malloc(nb * sizeof(vitna_q8k_block_t));
        if (xk) vitna_quantize_q8k(x, xk, cols);
    }
    if (need_8 && (cols & 31) == 0) {
        const size_t nb = cols / 32;
        x8 = nb <= 256 ? stack8 : (vitna_q8_0_block_t*)malloc(nb * sizeof(vitna_q8_0_block_t));
        if (x8) vitna_quantize_q8_0(x, x8, cols);
    }
    const size_t threads = vitna_pool_threads(pool);
    if (!pool || threads <= 1 || total_rows <= 1 || total_rows * cols < MATVEC_MT_MIN_WORK || n_out > MATVEC_MULTI_MAX) {
        for (size_t m = 0; m < n_out; m++) {
            vitna_matvec_q8(outs[m].w, outs[m].dtype, xk, x8, x, outs[m].y, outs[m].rows, cols);
        }
    } else {
        matvec_multi_fast_job_t job;
        job.outs = outs;
        job.n_out = n_out;
        job.xk = xk;
        job.x8 = x8;
        job.xf = x;
        job.cols = cols;
        job.chunk = matvec_chunk_size(total_rows, threads);
        size_t total_tasks = 0;
        for (size_t m = 0; m < n_out; m++) {
            job.row_bytes[m] = (size_t)vitna_row_bytes(outs[m].dtype, cols);
            job.task_base[m] = total_tasks;
            total_tasks += outs[m].rows ? (outs[m].rows + job.chunk - 1) / job.chunk : 0;
        }
        job.task_base[n_out] = total_tasks;
        vitna_pool_run(pool, total_tasks, matvec_multi_fast_task, &job);
    }
    if (xk && xk != stackk) free(xk);
    if (x8 && x8 != stack8) free(x8);
}

void vitna_rope_half(float* v, size_t head_dim, const float* cos_t, const float* sin_t) {
    size_t half = head_dim / 2;
    for (size_t j = 0; j < half; j++) {
        float a = v[j];
        float b = v[j + half];
        v[j] = a * cos_t[j] - b * sin_t[j];
        v[j + half] = b * cos_t[j] + a * sin_t[j];
    }
}

void vitna_silu_mul(const float* gate, const float* up, float* out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

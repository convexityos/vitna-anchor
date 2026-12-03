/**
 * ops.c - Float32 operations for the forward pass.
 */

#include "ops.h"
#include "kernels.h"
#include "quant.h"
#include <math.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
  #define VITNA_OPS_X86 1
  #include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define VITNA_OPS_NEON 1
  #include <arm_neon.h>
#endif

#if defined(VITNA_OPS_X86) && (defined(__GNUC__) || defined(__clang__))
  #define VITNA_OPS_AVX2 __attribute__((target("avx2,fma")))
#else
  #define VITNA_OPS_AVX2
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
    for (size_t r = 0; r < rows; r++) {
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

/* A block format: each block of a row widened into buf, then multiplied in
   the same two accumulators matvec_f32_avx2 keeps, across the whole row.
   Every block holds a multiple of 16 weights. */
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

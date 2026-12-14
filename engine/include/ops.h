/**
 * ops.h - Float32 operations for the forward pass.
 *
 * Weights are read in their stored dtype (F32, BF16 or F16) and widened to
 * float32 as they are used, so a BF16 checkpoint is computed exactly as if
 * it had been converted to float32 first. Arithmetic is float32 throughout.
 */

#ifndef VITNA_OPS_H
#define VITNA_OPS_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "pool.h"
#include "safetensors.h"

#ifdef __cplusplus
extern "C" {
#endif

float vitna_bf16_to_f32(uint16_t h);
float vitna_f16_to_f32(uint16_t h);

/** Widen n values of dtype to float32. dtype is F32, BF16 or F16, or a block
    format (quant.h), for which n is whole blocks starting at a block. */
void vitna_to_f32(const void* src, vitna_dtype_t dtype, float* dst, size_t n);

/**
 * y = W x, for W of rows x cols in row-major order, stored as dtype. Uses
 * NEON or AVX2 with FMA when the CPU has them, else the scalar loop. A block
 * format's rows are widened a block at a time, then multiplied as float32
 * rows are (AVX2), or by the scalar loop (elsewhere).
 */
void vitna_matvec(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols);

/**
 * y = W x, parallelized across output rows on pool (NULL or 1 thread runs on
 * the caller). Each row accumulates in the exact same order as vitna_matvec,
 * so outputs are bit-for-bit identical at any thread count across F32, BF16,
 * F16, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and Q6_K.
 */
void vitna_matvec_pool(vitna_pool_t* pool, const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols);

/** One output projection in a shared-input group (vitna_matvec_multi_pool). */
typedef struct {
    const void* w;
    vitna_dtype_t dtype;
    float* y;
    size_t rows;
} vitna_matvec_out_t;

/**
 * Run n_out projections y_m = W_m x sharing the same input vector x (length
 * cols) across pool in a single barrier. Each output row is bit-for-bit
 * identical to calling vitna_matvec separately.
 */
void vitna_matvec_multi_pool(vitna_pool_t* pool, const vitna_matvec_out_t* outs, size_t n_out, const float* x, size_t cols);

/** The scalar loop alone, one row at a time: the reference the SIMD paths are tested against. */
void vitna_matvec_scalar(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols);

/** Pre-quantized activation block (256 elements) for --precision fast CPU K-quant dot products. */
typedef struct {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
    int16_t bsums32[8];
} vitna_q8k_block_t;

/** Pre-quantized activation block (32 elements) for --precision fast CPU Q8_0 dot products. */
typedef struct {
    float d;
    int8_t qs[32];
} vitna_q8_0_block_t;

/** True when dtype has a fused quantized-activation CPU fast path (Q4_K, Q5_K, Q6_K, Q8_0). */
bool vitna_dtype_has_fast_cpu(vitna_dtype_t dtype);

/** Quantize n float32 activations (multiple of 256) into n/256 Q8_K blocks. */
void vitna_quantize_q8k(const float* x, vitna_q8k_block_t* dst, size_t n);

/** Quantize n float32 activations (multiple of 32) into n/32 Q8_0 blocks. */
void vitna_quantize_q8_0(const float* x, vitna_q8_0_block_t* dst, size_t n);

/**
 * --precision fast quantized-activation matvec using pre-quantized xk (for K-quants)
 * or x8 (for Q8_0), falling back to exact vitna_matvec on xf for other dtypes or non-AVX2 CPUs.
 */
void vitna_matvec_q8(const void* w, vitna_dtype_t dtype, const vitna_q8k_block_t* xk, const vitna_q8_0_block_t* x8,
                     const float* xf, float* y, size_t rows, size_t cols);

/** --precision fast single-threaded and pooled matvec helpers (deterministic at any thread count). */
void vitna_matvec_fast(const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols);
void vitna_matvec_pool_fast(vitna_pool_t* pool, const void* w, vitna_dtype_t dtype, const float* x, float* y, size_t rows, size_t cols);
void vitna_matvec_multi_pool_fast(vitna_pool_t* pool, const vitna_matvec_out_t* outs, size_t n_out, const float* x, size_t cols);

/** Which matvec path runs on this CPU: "avx2+fma", "neon" or "scalar". */
const char* vitna_matvec_path(void);

/**
 * Rotary position embedding in the half-split form Hugging Face's Llama uses
 * (rotate_half): element j pairs with element j + head_dim / 2. cos_t and
 * sin_t hold head_dim / 2 values for the position.
 */
void vitna_rope_half(float* v, size_t head_dim, const float* cos_t, const float* sin_t);

/** out[i] = silu(gate[i]) * up[i], where silu(g) = g / (1 + exp(-g)). */
void vitna_silu_mul(const float* gate, const float* up, float* out, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* VITNA_OPS_H */

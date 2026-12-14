/**
 * exact.h - exp and SiLU in arithmetic every device does the same way.
 *
 * CUDA's expf finishes with ex2.approx, the GPU's hardware approximation of
 * 2^x, whose bits the CPU cannot reproduce. The experts of a mixture run on
 * either device (gate A8: the CPU computes the experts the GPU's cache
 * lacks), and their outputs must be the same bits wherever they run, so
 * their activation uses this exp instead, on both: Cephes' expf, its range
 * reduced by Cody and Waite's two-part ln 2 and its polynomial in fused
 * multiply-adds, then scaled by a power of two in two exact steps. Every
 * operation is a correctly rounded IEEE one (fmaf, a product, a sum, a
 * quotient, a rounding to an integer), so the CPU and model_cuda.cu, which
 * repeats it operation for operation, agree bit for bit. It is within about
 * two units in the last place of the true exp, as libm's and CUDA's are.
 *
 * The dense path and the CPU-only path keep the C library's expf.
 */

#ifndef VITNA_EXACT_H
#define VITNA_EXACT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** e^x: +inf above 88.7228, 0 below -87.3365, NaN for NaN. */
float vitna_exp_exact(float x);

/** 1 / (1 + vitna_exp_exact(-x)), identical bit-for-bit on CPU and GPU. */
float vitna_sigmoid_exact(float x);

/** out[i] = (g[i] / (1 + vitna_exp_exact(-g[i]))) * u[i]: SiLU of the gate
    times the up projection, as the GPU's experts compute it. out may be g. */
void vitna_silu_mul_exact(const float* g, const float* u, float* out, size_t n);

/**
 * Router softmax weights for the k selected experts order[0..k-1] over n
 * router logits, using vitna_exp_exact and non-contracted IEEE float32 ops so
 * CPU host routing and GPU on-device static-resident routing agree bit for bit.
 */
void vitna_route_softmax_exact(const float* logits, size_t n, const int32_t* order, size_t k, bool renormalize, float* weights);

/**
 * Router sigmoid weights for the k selected experts order[0..k-1] over n
 * router logits, with optional renormalization and routed_scaling_factor,
 * matching GPU on-device static-resident sigmoid routing bit for bit.
 */
void vitna_route_sigmoid_exact(const float* logits, size_t n, const int32_t* order, size_t k, bool renormalize, float scaling_factor, float* weights);

#ifdef __cplusplus
}
#endif

#endif /* VITNA_EXACT_H */

/**
 * encoder_cuda.h - CUDA/HIP GPU backend for BERT and XLM-RoBERTa text encoders
 * and sequence-classification cross-encoder rerankers.
 *
 * Compiled only when VITNA_CUDA is defined (including VITNA_HIP via gpu_compat.h),
 * and called only from encoder.c.
 */

#ifndef VITNA_ENCODER_CUDA_H
#define VITNA_ENCODER_CUDA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "encoder.h"

#ifdef __cplusplus
extern "C" {
#endif

struct vitna_encoder_cuda;

/** Upload encoder weights (and optional reranker head) to CUDA/HIP device_id. */
struct vitna_encoder_cuda* vitna_encoder_cuda_create(const vitna_encoder_t* e, int device_id, char* err, size_t err_len);

void vitna_encoder_cuda_free(struct vitna_encoder_cuda* g);

/** Device description string (e.g. "NVIDIA L4 (cuda 8.9)"). */
const char* vitna_encoder_cuda_device_name(const struct vitna_encoder_cuda* g);

/** Run one pass of n texts on the GPU, writing n x hidden pooled/normalized embeddings to out. */
bool vitna_encoder_cuda_embed(struct vitna_encoder_cuda* g, const int32_t* const* ids, const int32_t* const* type_ids,
                              const size_t* lens, size_t n, vitna_pooling_t pooling, bool normalize, float* out, float* norms);

/** Run one pass of n (query, doc) pairs through the cross-encoder classification head, writing n raw logits. */
bool vitna_encoder_cuda_rerank(struct vitna_encoder_cuda* g, const int32_t* const* ids, const int32_t* const* type_ids,
                               const size_t* lens, size_t n, float* logits_out);

#ifdef __cplusplus
}
#endif

#endif /* VITNA_ENCODER_CUDA_H */

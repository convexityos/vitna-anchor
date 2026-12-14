/**
 * encoder_cuda.cu - CUDA and AMD HIP GPU backend for BERT / XLM-RoBERTa encoders
 * and sequence-classification cross-encoder rerankers.
 *
 * Runs exact IEEE-754 float32 kernels (no fast-math):
 *   - Embedding lookup (word + token_type + position[pos + pos_offset]) + LayerNorm
 *   - Tiled 16x16 shared-memory SGEMM + bias for Q/K/V/O/Up/Down
 *   - Bidirectional multi-head self-attention supporting sequences up to 8192+ tokens
 *   - Fused residual add + LayerNorm and exact erf GELU
 *   - [CLS] / mean pooling + L2 normalization and optional tanh+linear reranker head
 */

#define NOMINMAX
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_compat.h"
#include "encoder_cuda.h"

#define ENC_THREADS 256
#define ENC_TILE 16
#define ENC_MAX_PASS_ROWS 8192

typedef struct {
    const float* w;
    const float* b;
    int out;
    int in;
} d_enc_dense_t;

typedef struct {
    d_enc_dense_t q, k, v, o, up, down;
    const float *attn_ln_w, *attn_ln_b;
    const float *out_ln_w, *out_ln_b;
} d_enc_layer_t;

struct vitna_encoder_cuda {
    int device;
    char name[256];
    cudaStream_t stream;

    int n_layers, hidden, n_heads, head_dim, intermediate;
    int vocab, max_positions, type_vocab, max_tokens, pos_offset;
    float ln_eps;
    bool is_reranker;
    bool has_cls_dense;

    void* arena;
    const float *word, *position, *token_type;
    const float *emb_ln_w, *emb_ln_b;
    d_enc_layer_t* layers;
    d_enc_dense_t cls_dense;
    d_enc_dense_t cls_out;

    /* Dynamic scratch buffers grown as needed up to pass row count. */
    size_t scratch_rows;
    size_t scratch_texts;
    int32_t *d_ids, *d_tids, *d_pos;
    int32_t *d_offs, *d_lens;
    float *d_x, *d_q, *d_k, *d_v, *d_ctx, *d_tmp, *d_up;
    float *d_out, *d_norms, *d_cls_hid, *d_logits;

    /* Host staging buffers for pass launch. */
    int32_t *h_ids, *h_tids, *h_pos, *h_offs, *h_lens;
};

static bool fail(char* err, size_t err_len, const char* fmt, ...) {
    if (err && err_len > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, err_len, fmt, ap);
        va_end(ap);
    }
    return false;
}

static size_t align256(size_t n) {
    return (n + 255u) & ~(size_t)255u;
}

/* --- Device kernels --- */

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ double warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double block_sum_d(double v, double* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0;
    if (warp == 0) v = warp_sum_d(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

/* One block per token row: word + token_type + position[pos + pos_offset], then LayerNorm in double. */
__global__ void enc_embed_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ tids, const int32_t* __restrict__ pos,
                                 const float* __restrict__ word, const float* __restrict__ token_type, const float* __restrict__ position,
                                 const float* __restrict__ ln_w, const float* __restrict__ ln_b, float* __restrict__ x,
                                 int H, int pos_offset, float eps) {
    __shared__ double smem[32];
    const int r = blockIdx.x;
    const int id = ids[r];
    const int tid = tids ? tids[r] : 0;
    const int p = pos[r] + pos_offset;
    const float* wrow = word + (size_t)id * H;
    const float* trow = token_type ? (token_type + (size_t)tid * H) : NULL;
    const float* prow = position + (size_t)p * H;
    float* dst = x + (size_t)r * H;

    double sum = 0.0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = (wrow[i] + (trow ? trow[i] : 0.0f)) + prow[i];
        dst[i] = v;
        sum += (double)v;
    }
    const double mean = block_sum_d(sum, smem) / (double)H;
    double var = 0.0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const double d = (double)dst[i] - mean;
        var += d * d;
    }
    const double rstd = 1.0 / sqrt(block_sum_d(var, smem) / (double)H + (double)eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = (float)(((double)dst[i] - mean) * rstd) * ln_w[i] + ln_b[i];
    }
}

/* Tiled 16x16 SGEMM + bias with coalesced W loads: Y[M, N] = X[M, K] * W[N, K]^T + b[N]. */
__global__ void enc_sgemm_bias_kernel(const float* __restrict__ X, const float* __restrict__ W, const float* __restrict__ b,
                                      float* __restrict__ Y, int M, int N, int K) {
    __shared__ float As[ENC_TILE][ENC_TILE + 1];
    __shared__ float Bs[ENC_TILE][ENC_TILE + 1];
    const int row = blockIdx.y * ENC_TILE + threadIdx.y;
    const int col = blockIdx.x * ENC_TILE + threadIdx.x;
    const int w_col = blockIdx.x * ENC_TILE + threadIdx.y;
    float acc = 0.0f;
    const int tiles = (K + ENC_TILE - 1) / ENC_TILE;
    for (int t = 0; t < tiles; t++) {
        const int k_idx = t * ENC_TILE + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < M && k_idx < K) ? X[(size_t)row * K + k_idx] : 0.0f;
        Bs[threadIdx.x][threadIdx.y] = (w_col < N && k_idx < K) ? W[(size_t)w_col * K + k_idx] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < ENC_TILE; k++) {
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        Y[(size_t)row * N + col] = acc + (b ? b[col] : 0.0f);
    }
}

/* Single-pass online-softmax bidirectional multi-head self-attention for arbitrary sequence length (up to 8192+):
 * Grid: x = max_len_in_pass (query position i), y = n_heads, z = n_texts.
 * Block: 32 threads (one warp) cooperatively computing dot products and online softmax. */
__global__ void enc_attention_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                     float* __restrict__ ctx, const int32_t* __restrict__ offs, const int32_t* __restrict__ lens,
                                     int H, int dh, float scale) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    const int L = lens[t];
    if (i >= L) return;
    const int off = offs[t];
    const int lane = threadIdx.x;

    const float* qi = Q + (size_t)(off + i) * H + h * dh;
    float* out = ctx + (size_t)(off + i) * H + h * dh;

    float max_s = -INFINITY;
    float sum_exp = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; /* head_dim <= 128 in registers */
    if (dh > 128) {
        for (int d = lane; d < dh; d += 32) out[d] = 0.0f;
    }

    for (int j = 0; j < L; j++) {
        const float* kj = K + (size_t)(off + j) * H + h * dh;
        const float* vj = V + (size_t)(off + j) * H + h * dh;
        float dot = 0.0f;
        for (int d = lane; d < dh; d += 32) dot = fmaf(qi[d], kj[d], dot);
        const float s = warp_sum(dot) * scale;
        const float new_max = fmaxf(max_s, s);
        const float alpha = (j == 0) ? 0.0f : expf(max_s - new_max);
        const float w = expf(s - new_max);
        sum_exp = sum_exp * alpha + w;
        max_s = new_max;
        if (dh <= 128) {
            if (lane < dh) acc0 = fmaf(w, vj[lane], acc0 * alpha);
            if (lane + 32 < dh) acc1 = fmaf(w, vj[lane + 32], acc1 * alpha);
            if (lane + 64 < dh) acc2 = fmaf(w, vj[lane + 64], acc2 * alpha);
            if (lane + 96 < dh) acc3 = fmaf(w, vj[lane + 96], acc3 * alpha);
        } else {
            for (int d = lane; d < dh; d += 32) out[d] = fmaf(w, vj[d], out[d] * alpha);
        }
    }
    const float inv = 1.0f / sum_exp;
    if (dh <= 128) {
        if (lane < dh) out[lane] = acc0 * inv;
        if (lane + 32 < dh) out[lane + 32] = acc1 * inv;
        if (lane + 64 < dh) out[lane + 64] = acc2 * inv;
        if (lane + 96 < dh) out[lane + 96] = acc3 * inv;
    } else {
        for (int d = lane; d < dh; d += 32) out[d] *= inv;
    }
}

/* Fused residual add + LayerNorm in double: x = LayerNorm(x + tmp). */
__global__ void enc_add_layernorm_kernel(float* __restrict__ x, const float* __restrict__ tmp,
                                         const float* __restrict__ ln_w, const float* __restrict__ ln_b,
                                         int H, float eps) {
    __shared__ double smem[32];
    const int r = blockIdx.x;
    float* xr = x + (size_t)r * H;
    const float* tr = tmp + (size_t)r * H;
    double sum = 0.0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = xr[i] + tr[i];
        xr[i] = v;
        sum += (double)v;
    }
    const double mean = block_sum_d(sum, smem) / (double)H;
    double var = 0.0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const double d = (double)xr[i] - mean;
        var += d * d;
    }
    const double rstd = 1.0 / sqrt(block_sum_d(var, smem) / (double)H + (double)eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        xr[i] = (float)(((double)xr[i] - mean) * rstd) * ln_w[i] + ln_b[i];
    }
}

/* Exact erf GELU matching PyTorch torch.nn.functional.gelu default. */
__global__ void enc_gelu_kernel(float* __restrict__ up, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float u = up[i];
        up[i] = u * 0.5f * (1.0f + erff(u * 0.70710678118654752440f));
    }
}

/* Pool ([CLS] or mean) + optional L2 normalize in double, one block per text. */
__global__ void enc_pool_norm_kernel(const float* __restrict__ x, const int32_t* __restrict__ offs, const int32_t* __restrict__ lens,
                                     float* __restrict__ out, float* __restrict__ norms, int H, int mean_pool, int normalize) {
    __shared__ double smem[32];
    const int t = blockIdx.x;
    const int off = offs[t];
    const int L = lens[t];
    float* dst = out + (size_t)t * H;
    double ss = 0.0;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v;
        if (!mean_pool) {
            v = x[(size_t)off * H + i];
        } else {
            double s = 0.0;
            for (int r = 0; r < L; r++) s += (double)x[(size_t)(off + r) * H + i];
            v = (float)(s / (double)L);
        }
        dst[i] = v;
        ss += (double)v * (double)v;
    }
    const double norm = sqrt(block_sum_d(ss, smem));
    if (norms && threadIdx.x == 0) norms[t] = (float)norm;
    if (normalize) {
        const float d = (float)(norm > 1e-12 ? norm : 1e-12);
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] /= d;
    }
}

/* Elementwise tanh for sequence-classification dense projection. */
__global__ void enc_tanh_kernel(float* __restrict__ data, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = tanhf(data[i]);
}

/* --- Host management --- */

static void free_scratch(struct vitna_encoder_cuda* g) {
    if (g->d_ids) cudaFree(g->d_ids);
    if (g->d_tids) cudaFree(g->d_tids);
    if (g->d_pos) cudaFree(g->d_pos);
    if (g->d_offs) cudaFree(g->d_offs);
    if (g->d_lens) cudaFree(g->d_lens);
    if (g->d_x) cudaFree(g->d_x);
    if (g->d_q) cudaFree(g->d_q);
    if (g->d_k) cudaFree(g->d_k);
    if (g->d_v) cudaFree(g->d_v);
    if (g->d_ctx) cudaFree(g->d_ctx);
    if (g->d_tmp) cudaFree(g->d_tmp);
    if (g->d_up) cudaFree(g->d_up);
    if (g->d_out) cudaFree(g->d_out);
    if (g->d_norms) cudaFree(g->d_norms);
    if (g->d_cls_hid) cudaFree(g->d_cls_hid);
    if (g->d_logits) cudaFree(g->d_logits);
    free(g->h_ids);
    free(g->h_tids);
    free(g->h_pos);
    free(g->h_offs);
    free(g->h_lens);
    g->d_ids = g->d_tids = g->d_pos = g->d_offs = g->d_lens = NULL;
    g->d_x = g->d_q = g->d_k = g->d_v = g->d_ctx = g->d_tmp = g->d_up = NULL;
    g->d_out = g->d_norms = g->d_cls_hid = g->d_logits = NULL;
    g->h_ids = g->h_tids = g->h_pos = g->h_offs = g->h_lens = NULL;
    g->scratch_rows = 0;
    g->scratch_texts = 0;
}

static bool ensure_scratch(struct vitna_encoder_cuda* g, size_t rows, size_t texts) {
    if (rows <= g->scratch_rows && texts <= g->scratch_texts) return true;
    free_scratch(g);
    const size_t H = (size_t)g->hidden, I = (size_t)g->intermediate;
    cudaError_t e = cudaMalloc((void**)&g->d_ids, rows * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_tids, rows * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_pos, rows * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_offs, texts * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_lens, texts * sizeof(int32_t));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_x, rows * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_q, rows * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_k, rows * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_v, rows * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_ctx, rows * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_tmp, rows * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_up, rows * I * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_out, texts * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_norms, texts * sizeof(float));
    if (e == cudaSuccess && g->is_reranker) {
        e = cudaMalloc((void**)&g->d_cls_hid, texts * H * sizeof(float));
        if (e == cudaSuccess) e = cudaMalloc((void**)&g->d_logits, texts * sizeof(float));
    }
    g->h_ids = (int32_t*)malloc(rows * sizeof(int32_t));
    g->h_tids = (int32_t*)malloc(rows * sizeof(int32_t));
    g->h_pos = (int32_t*)malloc(rows * sizeof(int32_t));
    g->h_offs = (int32_t*)malloc(texts * sizeof(int32_t));
    g->h_lens = (int32_t*)malloc(texts * sizeof(int32_t));
    if (e != cudaSuccess || !g->h_ids || !g->h_tids || !g->h_pos || !g->h_offs || !g->h_lens) {
        free_scratch(g);
        return false;
    }
    g->scratch_rows = rows;
    g->scratch_texts = texts;
    return true;
}

static void launch_sgemm(struct vitna_encoder_cuda* g, const float* X, const d_enc_dense_t* d, float* Y, int M) {
    const dim3 block(ENC_TILE, ENC_TILE);
    const dim3 grid((unsigned int)((d->out + ENC_TILE - 1) / ENC_TILE), (unsigned int)((M + ENC_TILE - 1) / ENC_TILE));
    enc_sgemm_bias_kernel<<<grid, block, 0, g->stream>>>(X, d->w, d->b, Y, M, d->out, d->in);
}

static bool run_transformer(struct vitna_encoder_cuda* g, const int32_t* const* ids, const int32_t* const* type_ids,
                            const size_t* lens, size_t n, size_t* out_rows) {
    size_t rows = 0;
    int max_len = 0;
    for (size_t t = 0; t < n; t++) {
        if ((int)lens[t] > max_len) max_len = (int)lens[t];
        rows += lens[t];
    }
    if (rows == 0 || !ensure_scratch(g, rows, n)) return false;

    size_t cursor = 0;
    for (size_t t = 0; t < n; t++) {
        g->h_offs[t] = (int32_t)cursor;
        g->h_lens[t] = (int32_t)lens[t];
        for (size_t i = 0; i < lens[t]; i++) {
            g->h_ids[cursor] = ids[t][i];
            g->h_tids[cursor] = (type_ids && type_ids[t]) ? type_ids[t][i] : 0;
            g->h_pos[cursor] = (int32_t)i;
            cursor++;
        }
    }

    const cudaStream_t s = g->stream;
    cudaError_t e = cudaMemcpyAsync(g->d_ids, g->h_ids, rows * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(g->d_tids, g->h_tids, rows * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(g->d_pos, g->h_pos, rows * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(g->d_offs, g->h_offs, n * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(g->d_lens, g->h_lens, n * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return false;

    const int M = (int)rows;
    const int H = g->hidden;
    const float scale = 1.0f / sqrtf((float)g->head_dim);

    enc_embed_kernel<<<(unsigned int)M, ENC_THREADS, 0, s>>>(
        g->d_ids, g->d_tids, g->d_pos, g->word, g->token_type, g->position, g->emb_ln_w, g->emb_ln_b,
        g->d_x, H, g->pos_offset, g->ln_eps);

    for (int l = 0; l < g->n_layers; l++) {
        const d_enc_layer_t* L = &g->layers[l];
        launch_sgemm(g, g->d_x, &L->q, g->d_q, M);
        launch_sgemm(g, g->d_x, &L->k, g->d_k, M);
        launch_sgemm(g, g->d_x, &L->v, g->d_v, M);
        enc_attention_kernel<<<dim3((unsigned int)max_len, (unsigned int)g->n_heads, (unsigned int)n), 32, 0, s>>>(
            g->d_q, g->d_k, g->d_v, g->d_ctx, g->d_offs, g->d_lens, H, g->head_dim, scale);
        launch_sgemm(g, g->d_ctx, &L->o, g->d_tmp, M);
        enc_add_layernorm_kernel<<<(unsigned int)M, ENC_THREADS, 0, s>>>(g->d_x, g->d_tmp, L->attn_ln_w, L->attn_ln_b, H, g->ln_eps);
        launch_sgemm(g, g->d_x, &L->up, g->d_up, M);
        const size_t up_n = rows * (size_t)g->intermediate;
        enc_gelu_kernel<<<(unsigned int)((up_n + ENC_THREADS - 1) / ENC_THREADS), ENC_THREADS, 0, s>>>(g->d_up, up_n);
        launch_sgemm(g, g->d_up, &L->down, g->d_tmp, M);
        enc_add_layernorm_kernel<<<(unsigned int)M, ENC_THREADS, 0, s>>>(g->d_x, g->d_tmp, L->out_ln_w, L->out_ln_b, H, g->ln_eps);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    *out_rows = rows;
    return true;
}

struct vitna_encoder_cuda* vitna_encoder_cuda_create(const vitna_encoder_t* e, int device_id, char* err, size_t err_len) {
    int count = 0;
    cudaError_t ce = cudaGetDeviceCount(&count);
    if (ce != cudaSuccess || count < 1) {
        fail(err, err_len, "no usable CUDA device");
        return NULL;
    }
    if (device_id < 0 || device_id >= count) {
        fail(err, err_len, "GPU device %d does not exist (found %d)", device_id, count);
        return NULL;
    }

    struct vitna_encoder_cuda* g = (struct vitna_encoder_cuda*)calloc(1, sizeof(*g));
    if (!g) {
        fail(err, err_len, "out of memory");
        return NULL;
    }
    g->device = device_id;
    g->n_layers = (int)e->cfg.n_layers;
    g->hidden = (int)e->cfg.hidden;
    g->n_heads = (int)e->cfg.n_heads;
    g->head_dim = (int)e->cfg.head_dim;
    g->intermediate = (int)e->cfg.intermediate;
    g->vocab = (int)e->cfg.vocab;
    g->max_positions = (int)e->cfg.max_positions;
    g->type_vocab = (int)e->cfg.type_vocab;
    g->max_tokens = (int)e->cfg.max_tokens;
    g->pos_offset = (int)e->cfg.position_offset;
    g->ln_eps = e->cfg.ln_eps;
    g->is_reranker = e->cfg.is_reranker;
    g->has_cls_dense = e->has_cls_dense;

    ce = cudaSetDevice(g->device);
    cudaDeviceProp prop;
    if (ce == cudaSuccess) ce = cudaGetDeviceProperties(&prop, g->device);
    if (ce == cudaSuccess) ce = cudaStreamCreateWithFlags(&g->stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        fail(err, err_len, "cannot use GPU device %d: %s", g->device, cudaGetErrorString(ce));
        vitna_encoder_cuda_free(g);
        return NULL;
    }
    snprintf(g->name, sizeof(g->name), "%s (%s %d.%d)", prop.name, VITNA_GPU_BACKEND_NAME, prop.major, prop.minor);

    g->layers = (d_enc_layer_t*)calloc((size_t)g->n_layers, sizeof(d_enc_layer_t));
    if (!g->layers) {
        fail(err, err_len, "out of memory");
        vitna_encoder_cuda_free(g);
        return NULL;
    }

    const size_t H = (size_t)g->hidden, I = (size_t)g->intermediate;
    size_t total = 0;
    total += align256((size_t)g->vocab * H * sizeof(float));
    total += align256((size_t)g->max_positions * H * sizeof(float));
    if (e->token_type) total += align256((size_t)g->type_vocab * H * sizeof(float));
    total += 2 * align256(H * sizeof(float));
    for (int l = 0; l < g->n_layers; l++) {
        total += 4 * (align256(H * H * sizeof(float)) + align256(H * sizeof(float)));
        total += align256(I * H * sizeof(float)) + align256(I * sizeof(float));
        total += align256(H * I * sizeof(float)) + align256(H * sizeof(float));
        total += 4 * align256(H * sizeof(float));
    }
    if (g->is_reranker) {
        if (g->has_cls_dense) total += align256(H * H * sizeof(float)) + align256(H * sizeof(float));
        total += align256(H * sizeof(float)) + align256(sizeof(float));
    }

    ce = cudaMalloc(&g->arena, total);
    if (ce != cudaSuccess) {
        fail(err, err_len, "GPU memory allocation failed (%.1f MiB needed on %s: %s)",
             (double)total / 1048576.0, g->name, cudaGetErrorString(ce));
        vitna_encoder_cuda_free(g);
        return NULL;
    }

    unsigned char* p = (unsigned char*)g->arena;
    bool ok = true;
#define UP_F(dst, src, count_)                                                                      \
    do {                                                                                            \
        const size_t _b = (size_t)(count_) * sizeof(float);                                         \
        float* _d = (float*)p;                                                                      \
        p += align256(_b);                                                                          \
        (dst) = _d;                                                                                 \
        if (ok) ok = (cudaMemcpy(_d, (src), _b, cudaMemcpyHostToDevice) == cudaSuccess);            \
    } while (0)
#define UP_DENSE(dst, src)                                                                          \
    do {                                                                                            \
        (dst).out = (int)(src).out;                                                                 \
        (dst).in = (int)(src).in;                                                                   \
        UP_F((dst).w, (src).w, (src).out * (src).in);                                               \
        UP_F((dst).b, (src).b, (src).out);                                                          \
    } while (0)

    UP_F(g->word, e->word, (size_t)g->vocab * H);
    UP_F(g->position, e->position, (size_t)g->max_positions * H);
    if (e->token_type) UP_F(g->token_type, e->token_type, (size_t)g->type_vocab * H);
    UP_F(g->emb_ln_w, e->emb_ln_w, H);
    UP_F(g->emb_ln_b, e->emb_ln_b, H);
    for (int l = 0; ok && l < g->n_layers; l++) {
        const vitna_encoder_layer_t* SL = &e->layers[l];
        d_enc_layer_t* DL = &g->layers[l];
        UP_DENSE(DL->q, SL->q);
        UP_DENSE(DL->k, SL->k);
        UP_DENSE(DL->v, SL->v);
        UP_DENSE(DL->o, SL->o);
        UP_F(DL->attn_ln_w, SL->attn_ln_w, H);
        UP_F(DL->attn_ln_b, SL->attn_ln_b, H);
        UP_DENSE(DL->up, SL->up);
        UP_DENSE(DL->down, SL->down);
        UP_F(DL->out_ln_w, SL->out_ln_w, H);
        UP_F(DL->out_ln_b, SL->out_ln_b, H);
    }
    if (ok && g->is_reranker) {
        if (g->has_cls_dense) UP_DENSE(g->cls_dense, e->cls_dense);
        UP_DENSE(g->cls_out, e->cls_out);
    }
#undef UP_DENSE
#undef UP_F

    if (ok) ok = (cudaDeviceSynchronize() == cudaSuccess);
    if (!ok) {
        fail(err, err_len, "uploading encoder weights to %s failed", g->name);
        vitna_encoder_cuda_free(g);
        return NULL;
    }
    return g;
}

void vitna_encoder_cuda_free(struct vitna_encoder_cuda* g) {
    if (!g) return;
    cudaSetDevice(g->device);
    if (g->stream) cudaStreamSynchronize(g->stream);
    free_scratch(g);
    if (g->stream) cudaStreamDestroy(g->stream);
    if (g->arena) cudaFree(g->arena);
    free(g->layers);
    free(g);
}

const char* vitna_encoder_cuda_device_name(const struct vitna_encoder_cuda* g) {
    return g ? g->name : "";
}

bool vitna_encoder_cuda_embed(struct vitna_encoder_cuda* g, const int32_t* const* ids, const int32_t* const* type_ids,
                              const size_t* lens, size_t n, vitna_pooling_t pooling, bool normalize, float* out, float* norms) {
    if (cudaSetDevice(g->device) != cudaSuccess) return false;
    size_t rows = 0;
    if (!run_transformer(g, ids, type_ids, lens, n, &rows)) return false;

    enc_pool_norm_kernel<<<(unsigned int)n, ENC_THREADS, 0, g->stream>>>(
        g->d_x, g->d_offs, g->d_lens, g->d_out, norms ? g->d_norms : NULL, g->hidden,
        pooling == VITNA_POOL_MEAN ? 1 : 0, normalize ? 1 : 0);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpyAsync(out, g->d_out, n * (size_t)g->hidden * sizeof(float), cudaMemcpyDeviceToHost, g->stream);
    if (e == cudaSuccess && norms) e = cudaMemcpyAsync(norms, g->d_norms, n * sizeof(float), cudaMemcpyDeviceToHost, g->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(g->stream);
    return e == cudaSuccess;
}

bool vitna_encoder_cuda_rerank(struct vitna_encoder_cuda* g, const int32_t* const* ids, const int32_t* const* type_ids,
                               const size_t* lens, size_t n, float* logits_out) {
    if (!g->is_reranker || cudaSetDevice(g->device) != cudaSuccess) return false;
    size_t rows = 0;
    if (!run_transformer(g, ids, type_ids, lens, n, &rows)) return false;

    /* Extract [CLS] (position 0) for each pair into d_out [n, hidden]. */
    enc_pool_norm_kernel<<<(unsigned int)n, ENC_THREADS, 0, g->stream>>>(
        g->d_x, g->d_offs, g->d_lens, g->d_out, NULL, g->hidden, 0, 0);

    const float* head_in = g->d_out;
    if (g->has_cls_dense) {
        launch_sgemm(g, g->d_out, &g->cls_dense, g->d_cls_hid, (int)n);
        const size_t total = n * (size_t)g->hidden;
        enc_tanh_kernel<<<(unsigned int)((total + ENC_THREADS - 1) / ENC_THREADS), ENC_THREADS, 0, g->stream>>>(g->d_cls_hid, total);
        head_in = g->d_cls_hid;
    }
    launch_sgemm(g, head_in, &g->cls_out, g->d_logits, (int)n);

    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaMemcpyAsync(logits_out, g->d_logits, n * sizeof(float), cudaMemcpyDeviceToHost, g->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(g->stream);
    return e == cudaSuccess;
}

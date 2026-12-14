/**
 * model_cuda.cu - The forward pass of model.c on an NVIDIA GPU, in float32.
 *
 * The computation is model.c's vitna_llama_step: the token's embedding row,
 * then per layer RMSNorm, the query, key and value projections, the
 * half-split rotary embedding, attention over the key-value cache, the output
 * projection added to the residual, RMSNorm, the gate and up projections,
 * SiLU(gate) * up and the down projection added to the residual; then the
 * final RMSNorm and the output projection.
 *
 * Kernels are fused where one of those steps feeds the next, so a layer is
 * five kernels:
 *   - RMSNorm into shared memory, then the query, key and value projections,
 *     with the rotary embedding applied as the query and key rows are written;
 *   - attention, its positions split into slices across blocks, the slices
 *     combined by the last block to finish;
 *   - the output projection, added to the residual;
 *   - RMSNorm into shared memory, then the gate and up projections, with
 *     SiLU(gate) * up formed as their rows are;
 *   - the down projection, added to the residual.
 * The final RMSNorm and the output projection are one more. Fusing changes
 * where intermediate vectors live and the order in which a row's products are
 * summed, and nothing else: each step computes what model.c computes.
 *
 * Weights are uploaded once, in their stored dtype, and widened to float32 as
 * they are read, as ops.c does: F32, BF16 or F16 sixteen bytes at a time, and
 * ggml's block formats (quant.h) a block's scales and eight weights at a
 * time, to the bits quant.c gives. Each kernel is instantiated for the dtype
 * of each matrix it reads, so a quantized file that keeps some matrices at
 * more bits than others (a Q4_K_M file's Q6_K value and down projections)
 * runs as stored. Widths must be multiples of eight; a model that is not so,
 * or that pairs dtypes no kernel is instantiated for, is refused on load,
 * with the reason (check_shapes). The
 * key-value cache is float32 on the device, in model.c's layout, [layer]
 * [position][key-value head * head_dim], and a token's keys and values are
 * written straight into their slot. The rotary cos and sin of every position
 * come from model.c, computed on the host the way the CPU path computes them.
 *
 * Arithmetic is float32 on CUDA cores. Nothing here uses tensor cores, so
 * TF32 never applies, and the build does not pass --use_fast_math, so
 * division, square root and expf keep their accurate forms. nvcc's default
 * fused multiply-add stays on; the CPU path's AVX2 matvec uses FMA too.
 *
 * A token is a replay of CUDA graphs, not a launch of every kernel. After the
 * upload, the kernels for the embedding and every layer are captured into one
 * graph, and the head into a second. The token and its position reach the
 * kernels through a small struct on the device, which one kernel writes
 * before each replay, so the same graphs serve every position. Everything
 * runs in order on the model's stream. A step that returns no logits does not
 * wait for the device; one that does waits for the copy back.
 *
 * A prompt runs up to PREFILL_MAX tokens at a time instead (vitna_cuda_steps), each
 * layer taking all of them together. The projections become matrix-matrix
 * products, which read each weight once for the whole chunk rather than once
 * a token, and RMSNorm, the rotary embedding, attention and SiLU(gate) * up
 * are kernels of their own. A token's attention reads the cache up to its own
 * position, which holds the chunk's earlier tokens by then, so it is causal as
 * a step is. This is the same computation again, its sums in other orders.
 * The next token's logits come from the head a step uses; when every
 * position's are asked for, a matrix-matrix product computes them.
 *
 * Several steps at once (vitna_cuda_rows) are the step's kernels for up to
 * MULTI_MAX rows, each a token at a position of a sequence: each weight is
 * read once for all of them, and each row's arithmetic is its step's, in its
 * step's order, so every logit is the one those steps would give, bit for
 * bit. It is how drafted tokens are checked together, and how requests to a
 * server run together, without changing a reply (--speculate, serve
 * --parallel). The key-value cache holds several sequences, each ctx
 * positions, one per request a server runs at once.
 *
 * A mixture of experts (OLMoE) runs a token a layer at a time instead, with
 * the host between the layers' halves, because which experts a layer needs
 * is known only once its router has run. Everything but the experts is
 * uploaded once. A layer's attention ends in the router, whose logits over
 * every expert are copied back; model.c routes from them, as it does on the
 * CPU, and names the experts and their weights; the experts' gate and up
 * projections run in one kernel, and their down projections, each scaled by
 * its weight and added up in the order given, in a second, which adds the
 * sum to the residual. The query and key projections pass through QK-norm
 * before their rotary embedding, in a kernel of its own.
 *
 * The experts live in memory, and the device keeps a cache of them: slots
 * of one expert each, its gate, up and down matrices, given up least used
 * first, least recently used between equals, as the expert stream's are
 * (expert_stream.h). An expert the cache lacks is copied into it on a stream
 * of its own, and the layer's kernels wait for that copy alone. The copies
 * come from the expert stream's slots when the experts are read from the
 * drive (--expert-cache), or else from the mapped checkpoint. Either is
 * registered with the device, page-locked, so a copy runs at the bus's full
 * speed; a mapped file is registered read-only, and the pages a copy needs
 * are read in as it runs. Where registering fails, copies go from pageable
 * memory, slower. With the router's logits, the next layer's router scores
 * the same residual, as the CPU path's lookahead does, and the half of the
 * experts it names that it ranks highest start being copied behind the
 * layer's own: a guess, which costs a copy when it is wrong and decides
 * nothing (vitna_cuda_moe_experts says why half). An expert's arithmetic does not
 * depend on where it came from or which slot holds it, so neither the size
 * of the cache nor where the copies come from changes any logit.
 *
 * Several tokens of a mixture run together as rows (vitna_cuda_moe_rows_*):
 * a prompt's, up to MOE_ROWS at a time, and drafted tokens and requests at
 * once. Every row goes through each layer's attention and router with the
 * multi-row kernels, the host routes every row, and each expert wanted runs
 * once for all the rows routed to it, copied to the device once a layer for
 * them rather than once a token. Each row's arithmetic is its step's, in its
 * step's order, the experts' outputs added in the order a step adds them, so
 * rows give the values steps give, bit for bit, however they are grouped.
 */

#define NOMINMAX
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_compat.h"
#include "gpu_plan.h"
#include "expert_stream.h"
#include "model_cuda.h"
#include "pool.h"
#include "warp.h"

#include <chrono>

/* Threads per block for every kernel but set_row_kernel: eight warps. */
#define THREADS 256
#define WARPS (THREADS / 32)

/* Attention splits each key-value head's positions into at most this many
 * slices, of at least ATTENTION_MIN_SLICE positions each. */
#define ATTENTION_SPLITS 32
#define ATTENTION_MIN_SLICE 32

/* A prompt runs in chunks of g->prefill tokens: as many as PREFILL_BYTES of
 * scratch holds, at most PREFILL_MAX and the cache, at least PREFILL_MIN.
 * Larger chunks give each kernel more blocks; past 2048 tokens SmolLM2-135M
 * gained nothing measurable. The logits of every position, when they are
 * asked for, come LOGIT_ROWS rows at a time. */
#define PREFILL_MAX 2048
#define PREFILL_MIN 256
#define PREFILL_BYTES ((size_t)64 << 20)
#define LOGIT_ROWS 32

/* The fewest tokens that run together; fewer are faster a step at a time. */
#define PROMPT_MIN 2

/* The most rows a pass of vitna_cuda_rows takes: several steps at once, each
 * row computed exactly as its step would be. A power of two, at
 * most 32: its kernels leave token t's sums in the MULTI_LANES lanes from
 * t * MULTI_LANES (warp_sum_multi). */
#define MULTI_MAX 8
#define MULTI_LANES (32 / MULTI_MAX)

/* The matrix-matrix product takes a tile of GEMM_BM tokens by GEMM_BN
 * outputs at a time, over the inner dimension GEMM_BK at a time. */
#define GEMM_BM 64
#define GEMM_BN 64
#define GEMM_BK 16

/* Up to FEW_TOKENS tokens take gemm_few_kernel instead: a block FEW_TB tokens
 * by WARPS * FEW_MR outputs, a warp FEW_MR outputs. */
#define FEW_TOKENS 32
#define FEW_TB 16
#define FEW_MR 4

/* Minus infinity, from its bits: MSVC's INFINITY macro overflows a constant to get it. */
#define NEG_INF __uint_as_float(0xff800000u)

/* A mixture of experts: the most experts a token may go through on the GPU,
 * the copies whose source the expert stream holds for them until they
 * finish, and the device memory left free when the expert cache takes what
 * the device has (for the desktop, and whatever else shares the GPU). */
#define EXPERTS_MAX 16
#define PENDING_MAX 64
#define EXPERT_MARGIN ((size_t)512 << 20)

/* Gate A10: what a mixture's key-value cache leaves free on the device
 * besides the least expert cache and EXPERT_MARGIN, in deciding how many of
 * its layers the device holds. On this machine's Windows driver the device
 * had 373 MiB less free after the weights were copied in whenever the cache
 * had left about a GiB or less, and none less with 2 GiB left, so a plan
 * without this left the expert cache nothing. Measured on one machine; a
 * margin, not a model of the driver. */
#define KV_HEADROOM ((size_t)512 << 20)

/* --cpu-experts (moe_experts_split): the layers with misses after which a
 * side the split has left out is given one expert, to measure it again. A
 * probe that loses costs a layer one expert's difference, about a
 * millisecond on OLMoE; 64 layers are four of its tokens. */
#define SPLIT_PROBE 64

/* The most rows a mixture of experts runs a layer at a time: a prompt goes
 * in chunks of this many. A chunk's experts are copied to the device once
 * a layer, so a larger chunk copies less a token, and costs about 70 KB a
 * row of the device's memory. */
#define MOE_ROWS 1024

/* --precision fast: a pass of at least FAST_ROWS rows, a prompt's chunk, runs
 * its projections and experts as tiled matrix products (gemm), whose sums
 * run in another order than a step's, so its logits are close to a token at
 * a time's but not its bits. Smaller passes, and every step, run as in the
 * exact mode. */
#define FAST_ROWS 64

typedef struct {
    const void* w;
    int rows, cols;
    vitna_dtype_t dtype;  /* as stored, which the kernels that read it are instantiated for */
} dmat_t;

typedef struct {
    dmat_t q, k, v, o, gate, up, down;  /* gate, up and down for dense layers */
    const float* attn_norm;
    const float* mlp_norm;
    const float* q_norm;  /* QK-norm, or NULL */
    const float* k_norm;
    bool is_moe;          /* true for MoE layers, false for dense layers */
    bool has_shared_expert;
    bool has_shared_gate;
    dmat_t router;        /* a mixture of experts */
    const float* router_bias; /* optional e_score_correction_bias [n_experts] */
    dmat_t sh_gate, sh_up, sh_down, sh_gate_inp; /* optional shared expert + sigmoid gate */
    vitna_dtype_t e_gu, e_down; /* its experts' gate and up, and their down: one dtype each for the whole layer */
} dlayer_t;

/* The experts a kernel runs, and their weights, passed by value: their
 * gate, up and down matrices on the device, in the order their outputs are
 * added. */
typedef struct {
    const void* gate[EXPERTS_MAX];
    const void* up[EXPERTS_MAX];
    const void* down[EXPERTS_MAX];
    float weight[EXPERTS_MAX];
    int k;
} experts_t;

/* A slot of the device's expert cache. */
typedef struct {
    int64_t place;        /* the expert it holds, layer * n_experts + expert; -1 when empty */
    uint64_t last_use;
    bool held;            /* wanted by the layer being run, or just copied for its guess: not to be given up now */
    bool filling;         /* a copy into it was queued and is not known to have finished */
    bool guessed;         /* copied for a guess, and not wanted since */
    cudaEvent_t filled;   /* recorded after the latest copy into it */
} eslot_t;

/* A copy whose source the expert stream holds until it finishes. */
typedef struct {
    cudaEvent_t done;
    uint32_t place;
} pending_t;

typedef struct {
    unsigned char* mem;   /* n_slots slots of slot_bytes */
    size_t slot_bytes;    /* the largest of any layer's three parts, each padded */
    /* [n_layers][3]: the bytes of an expert's gate, up and down in each layer,
     * and where each starts in a slot, one after another, each at a multiple
     * of 256. A quantized file may keep one layer's down projections at more
     * bits than another's, so a layer's experts may be larger than another's. */
    size_t* part_bytes;
    size_t* part_off;
    int n_layers;
    int n_slots;
    uint32_t place_base;  /* global place offset = layer_begin * n_experts (for expert_stream) */
    eslot_t* slots;
    size_t n_places;
    int32_t* where;       /* [n_places]: the slot holding each, or -1 */
    uint32_t* uses;       /* [n_places]: times each was wanted, halved every 65,536 */
    uint64_t clock, acquired;
    cudaStream_t copy;    /* the copies run here, beside the kernels */

    /* Where the experts are in memory: the expert stream's slots, or the
     * mapped checkpoint, whose parts are in parts, [n_places][3]. */
    vitna_expert_stream_t* stream;
    const void** parts;
    pending_t pending[PENDING_MAX]; /* a ring, finishing in order, as the copy stream runs them */
    int* held_list;       /* [n_slots]: the slots a pass of rows holds */
    int p_head, p_len;
    int p_max;            /* the most the stream may hold for copies, leaving room for a layer's reads */
    void** registered;    /* host memory registered with the device, to unregister */
    int n_registered;
    bool pinned;          /* whether the copies come from page-locked memory */

    /* Static-resident mode: every expert pre-uploaded into VRAM once on load,
     * indexed directly by [layer][expert] with zero LRU bookkeeping or runtime copies. */
    bool static_resident;
    size_t static_bytes;
    unsigned char** layer_base; /* [n_layers]: base device pointer for layer l's experts */
    size_t* layer_stride;       /* [n_layers]: padded bytes per expert in layer l */

    uint64_t hits, in_flight, misses, prefetched, prefetch_used;
    uint64_t copies, bytes_copied;
    /* Gate A8's split (moe_experts_split): the experts run on the CPU and
     * the time it spent on them, and what a byte of expert has cost the CPU
     * and a copy, in ms, averaged as measured, 0 until first measured. */
    uint64_t on_cpu;
    double cpu_ms;
    double cpu_ms_b, copy_ms_b;
    int cpu_idle, copy_idle;  /* layers with misses since the CPU, and a copy, last took one */
    cudaEvent_t copy_t0, copy_t1; /* timing a layer's copies for the device */
    size_t copy_timed;        /* the bytes between them, until read; 0 for none */
} expert_cache_t;

/* A token the graphs run, its position, and the sequence whose cache it
 * reads and writes: vitna_cuda_row_t, which the host fills. A step's is the
 * first; a pass over several reads one a token. */
typedef vitna_cuda_row_t row_t;

struct vitna_cuda_model {
    int device;
    char name[320];
    int max_blocks;         /* a grid's cap: eight blocks per multiprocessor */

    int n_layers, hidden, intermediate, dense_intermediate, shared_intermediate, max_intermediate;
    int n_heads, n_kv_heads, head_dim, vocab, ctx;
    float eps, scale;

    void* arena;            /* one allocation, carved into everything below */
    dlayer_t* layers;       /* host array of device pointers */
    dmat_t embed, lm_head;
    const float* final_norm;
    const float* cos_t;     /* [ctx][head_dim / 2] */
    const float* sin_t;
    int seqs;               /* sequences the cache holds */
    float* k_cache;         /* [kv_layers][seqs][ctx][n_kv_heads * head_dim]: the layers whose cache the device holds */
    float* v_cache;
    /* Gate A10: the key-value cache of layers kv_layers on, which the device
     * did not have room for, in page-locked host memory, [n_layers -
     * kv_layers][seqs][ctx][n_kv_heads * head_dim]. Such a layer's attention
     * runs on a copy in k_stage and v_stage, [seqs][ctx][n_kv_heads *
     * head_dim]: what its rows read is copied in first (stage_kv), and what
     * they wrote is copied back after. */
    int kv_layers;
    float *k_host, *v_host;
    float *k_stage, *v_stage;
    int *s_lo, *s_hi, *s_n; /* host [seqs]: a step's or pass's lowest and highest position in each sequence, and its rows there */
    /* A long context's attention (attention_long_kernel): rows attending to
     * more than long_from positions; its chunks' states, [MULTI_MAX][n_heads]
     * [chunks_max] for lpart_m and lpart_l and [.][.][.][head_dim] for lpart_o;
     * whether attention_long_rows_kernel runs here (it asks for more shared
     * memory than a block gets unasked), and the fewest rows of a run it takes. */
    int long_from;
    int chunks_max;
    float *lpart_m, *lpart_l, *lpart_o;
    bool long_rows;
    int long_run;
    float *x, *q, *att, *act, *logits;
    float *part_m, *part_l, *part_o; /* attention's slices: [n_heads][splits], and [.][.][head_dim] */
    unsigned int* done;              /* per key-value head, the slices finished in this layer */
    row_t* rows;            /* [MULTI_MAX]: what the graphs run (row_t) */

    /* A prompt's chunk: [prefill][hidden] for p_x and p_xn, [prefill][n_heads
     * * head_dim] for p_q and p_att, [prefill][intermediate] for p_gate and
     * p_up, and [LOGIT_ROWS][vocab] for p_logits; p_tokens holds the whole
     * prompt, [ctx] at most. */
    float *p_x, *p_xn, *p_q, *p_att, *p_gate, *p_up, *p_logits;
    int32_t* p_tokens;
    size_t prefill;         /* the tokens in a prompt's chunk */
    bool prompt;            /* whether a prompt runs many tokens at once (prompt_batches) */

    cudaStream_t stream;
    cudaGraphExec_t body;   /* the embedding and every layer */
    cudaGraphExec_t head;   /* the final RMSNorm and the output projection */
    cudaGraphExec_t multi[MULTI_MAX + 1]; /* vitna_cuda_rows for that many rows, captured on first use */
    int multi_max;          /* the most tokens a pass of it takes for this model, 0 for none */
    int capture_T;          /* the tokens enqueue_multi is capturing */
    float* host_multi;      /* pinned, MULTI_MAX x vocab, for its logits */
    float* host_logits;     /* pinned, for the copy back */

    /* A mixture of experts (moe): the layers' gate, up and down go unused,
     * and the experts are in the cache below. */
    bool moe;
    bool qk_norm;
    bool qk_head_norm;      /* QK-norm a head at a time (Qwen3), else across the heads (OLMoE) */
    bool renormalize;       /* norm_topk_prob, for on-device static routing */
    bool sigmoid_routing;   /* scoring_func "sigmoid", for on-device static routing */
    float routed_scaling_factor;
    int n_experts, n_used;
    float* k_raw;           /* QK-norm: a token's keys before it, n_kv_heads * head_dim */
    float* router_out;      /* [2][n_experts]: a layer's router logits, then the next layer's guess */
    float* host_router;     /* pinned, the same */
    float* moe_act;         /* [n_used][intermediate]: silu(gate) * up, expert by expert */
    float* sh_gate_buf;     /* [MOE_ROWS]: per-row sigmoid scale for shared_expert_gate */
    int32_t* d_sel_ids;     /* [EXPERTS_MAX]: on-device selected experts for static-resident step */
    float* d_sel_w;         /* [EXPERTS_MAX]: on-device selected expert weights for static-resident step */
    unsigned char* d_q8_vec; /* pre-quantized Q8_1 activation vector for --precision fast static decode */
    unsigned char* d_q8_act; /* [n_used] pre-quantized Q8_1 expert activations for --precision fast static decode */
    expert_cache_t ec;

    /* Gate A8, vitna_cuda_cpu_experts: a step runs the experts the device
     * lacks on the CPU, in the GPU's arithmetic (warp.h), while the device
     * runs those it holds. */
    vitna_pool_t* cpu;      /* NULL: the experts it lacks are copied in and run here */
    float* moe_xs;          /* [hidden]: the layer's normalized residual, which the CPU's experts take */
    float* host_xs;         /* pinned, the same */
    float* moe_y;           /* [n_used][hidden]: the experts' outputs, the device's then the CPU's */
    float* host_y;          /* pinned, [n_used][hidden]: the CPU's */
    float* cpu_act;         /* [n_used][2][intermediate], the CPU's experts' activations */
    float* cpu_scratch;     /* vitna_warp_scratch_floats for each of the pool's threads */

    /* A mixture's rows (vitna_cuda_moe_rows_*): up to MOE_ROWS rows of a
     * pass, a layer at a time. r_x, r_xn, r_xn2, r_xg and r_proj hold
     * [MOE_ROWS][hidden], r_q and r_att [MOE_ROWS][n_heads * head_dim],
     * r_kraw [MOE_ROWS][n_kv_heads * head_dim], r_act [MOE_ROWS][intermediate],
     * r_router [2][MOE_ROWS][n_experts], r_logits [LOGIT_ROWS][vocab]; r_idx
     * and r_w each expert's rows and their weights, expert after expert. */
    int rows_g;             /* rows in a group that is normalized into shared memory */
    /* --precision fast (FAST_ROWS): whether it is on, the fewest rows of a pass
     * it takes, and its scratch: r_vraw [MOE_ROWS][n_kv_heads * head_dim], a
     * pass's values; r_tact [MOE_ROWS * n_used][intermediate] and r_tout
     * [MOE_ROWS * n_used][hidden], each expert row's activations and output,
     * in the order of r_idx; and r_slots (h_slots pinned on the host)
     * [MOE_ROWS][n_used], each row's places in that order, ascending. */
    bool fast;
    bool tc_att;            /* whether tc_attention_rows_kernel runs here (it asks for more shared memory than a block gets unasked) */
    int fast_rows;
    float *r_vraw, *r_tact, *r_tout;
    int32_t *r_slots, *h_slots;
    int r_n;                /* rows in the pass under way */
    row_t* r_rows;
    row_t* h_rows;          /* host [MOE_ROWS]: the pass's rows, as given for its first layer */
    float *r_x, *r_xn, *r_xn2, *r_xg, *r_proj, *r_q, *r_att, *r_kraw, *r_act, *r_router, *r_logits;
    int32_t* r_idx;
    float* r_w;
    int32_t* h_idx;         /* pinned, as r_idx and r_w */
    float* h_w;
    float* h_rrouter;       /* pinned, as r_router */
    float* h_rlogits;       /* pinned, as r_logits */
    int32_t *e_count, *e_at, *e_fill; /* host [n_experts]: each expert's rows this layer, where its list starts, and a cursor */
    int32_t *e_list, *e_slot;           /* host [n_experts]: the experts wanted, in order, and the slot holding each */
    unsigned char* e_mark;              /* host [n_experts]: experts already in the guess */

    /* Gate A13: pipeline-parallel shard state. For single-GPU runs, n_shards == 1,
     * shards[0] == this, layer_begin == 0, layer_end == n_layers, holds_embed == true,
     * holds_head == true. For multi-GPU runs, shards[0..n_shards-1] each own a
     * contiguous [layer_begin, layer_end) range on their own CUDA/HIP device. */
    int layer_begin;
    int layer_end;
    int total_layers;
    bool holds_embed;
    bool holds_head;
    int n_shards;
    struct vitna_cuda_model* shards[VITNA_MAX_GPUS];
    bool peer_ok[VITNA_MAX_GPUS];
    cudaEvent_t xfer_ready;
    float* xfer_host;
    size_t xfer_bytes;
    vitna_gpu_split_plan_t split_plan;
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

static bool fail_cuda(char* err, size_t err_len, const char* what, cudaError_t e) {
    return fail(err, err_len, "%s: %s (%s)", what, cudaGetErrorString(e), cudaGetErrorName(e));
}

/* --- Device code --- */

/* Every half is exactly a float32; the conversion keeps subnormals, as vitna_f16_to_f32 does. */
__device__ __forceinline__ float half_to_float(unsigned short h) {
    return vitna_half_bits_to_float(h);
}

/* bfloat16 is the high half of a float32, as in vitna_bf16_to_f32. In a
 * 32-bit word the lower-addressed of two 16-bit values is the low half. */
__device__ __forceinline__ float bf16_low(unsigned int u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_high(unsigned int u) { return __uint_as_float(u & 0xffff0000u); }

/* --- Weights ---
 *
 * A matrix is rows of weights in one dtype: F32, BF16 or F16, a weight a
 * value, or one of ggml's block formats (quant.h), a row being whole blocks
 * of a scale or two and small integers. Every read below widens to float32
 * exactly what quant.c widens on the CPU, in the same arithmetic: each
 * product rounded on its own (__fmul_rn), never fused with the subtraction
 * after it (__fsub_rn), which nvcc would otherwise do. So a block widens to
 * the same bits on either device, and to gguf-py's. */

/* Bytes in a row of cols weights. A block format's cols is whole blocks. */
template <vitna_dtype_t DT>
__host__ __device__ __forceinline__ size_t row_bytes(int cols) {
    switch (DT) {
        case VITNA_DTYPE_F32: return (size_t)cols * 4;
        case VITNA_DTYPE_Q8_0: return (size_t)(cols / 32) * 34;
        case VITNA_DTYPE_Q2_K: return (size_t)(cols / 256) * 84;
        case VITNA_DTYPE_Q3_K: return (size_t)(cols / 256) * 110;
        case VITNA_DTYPE_Q4_K: return (size_t)(cols / 256) * 144;
        case VITNA_DTYPE_Q5_K: return (size_t)(cols / 256) * 176;
        case VITNA_DTYPE_Q6_K: return (size_t)(cols / 256) * 210;
        default: return (size_t)cols * 2;
    }
}

/* The address of row r of a matrix cols wide. */
template <vitna_dtype_t DT>
__device__ __forceinline__ const void* row_at(const void* w, int r, int cols) {
    return static_cast<const char*>(w) + (size_t)r * row_bytes<DT>(cols);
}

__device__ __forceinline__ float half_at(const unsigned char* p) {
    return half_to_float(*reinterpret_cast<const unsigned short*>(p));
}

/* Q3_K's signed 6-bit scale (-32..31) for group g, from its 12 packed bytes s. */
__device__ __forceinline__ float q3k_scale(const unsigned char* s, int g) {
    int sc;
    if (g < 4) {
        sc = (s[g] & 0x0F) | (((s[g + 8] >> 0) & 0x03) << 4);
    } else if (g < 8) {
        sc = (s[g] & 0x0F) | (((s[g + 4] >> 2) & 0x03) << 4);
    } else if (g < 12) {
        sc = (s[g - 8] >> 4) | (((s[g] >> 4) & 0x03) << 4);
    } else {
        sc = (s[g - 8] >> 4) | (((s[g - 4] >> 6) & 0x03) << 4);
    }
    return (float)(sc - 32);
}

/* Q4_K / Q5_K scale and min for group g of a block, from its 12 packed bytes s,
 * as quant.c's scale_min_k4. */
__device__ __forceinline__ void q4k_scale_min(const unsigned char* s, int g, float* scale, float* min) {
    int sc, mn;
    if (g < 4) {
        sc = s[g] & 63;
        mn = s[g + 4] & 63;
    } else {
        sc = (s[g + 4] & 0x0F) | ((s[g - 4] >> 6) << 4);
        mn = (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    }
    *scale = (float)sc;
    *min = (float)mn;
}

/* Element i of a row, widened to float32 exactly. */
template <vitna_dtype_t DT>
__device__ __forceinline__ float widen_at(const void* row, int i) {
    const unsigned char* p = static_cast<const unsigned char*>(row);
    if (DT == VITNA_DTYPE_F32) return static_cast<const float*>(row)[i];
    if (DT == VITNA_DTYPE_BF16) return bf16_low(static_cast<const unsigned short*>(row)[i]);
    if (DT == VITNA_DTYPE_F16) return half_to_float(static_cast<const unsigned short*>(row)[i]);
    if (DT == VITNA_DTYPE_Q8_0) {
        const unsigned char* b = p + (i >> 5) * 34;
        return __fmul_rn((float)(signed char)b[2 + (i & 31)], half_at(b));
    }
    if (DT == VITNA_DTYPE_Q2_K) {
        const unsigned char* b = p + (i >> 8) * 84;
        const int j = i & 255, h = j >> 7, r = (j >> 5) & 3, l = j & 31, g = j >> 4;
        const unsigned char sm = b[g];
        const float dl = __fmul_rn(half_at(b + 80), (float)(sm & 0x0F));
        const float ml = __fmul_rn(half_at(b + 82), (float)(sm >> 4));
        const int q = (b[16 + 32 * h + l] >> (2 * r)) & 0x03;
        return __fsub_rn(__fmul_rn(dl, (float)q), ml);
    }
    if (DT == VITNA_DTYPE_Q3_K) {
        const unsigned char* b = p + (i >> 8) * 110;
        const int j = i & 255, h = j >> 7, r = (j >> 5) & 3, l = j & 31, g = j >> 4;
        const float dl = __fmul_rn(half_at(b + 108), q3k_scale(b + 96, g));
        const int low = (b[32 + 32 * h + l] >> (2 * r)) & 0x03;
        const int high = (b[l] >> (4 * h + r)) & 0x01;
        return __fmul_rn(dl, (float)((low | (high << 2)) - 4));
    }
    if (DT == VITNA_DTYPE_Q4_K) {
        const unsigned char* b = p + (i >> 8) * 144;
        const int j = i & 255, g = j >> 5, l = j & 31;
        float sc, mn;
        q4k_scale_min(b + 4, g, &sc, &mn);
        const float d1 = __fmul_rn(half_at(b), sc), m1 = __fmul_rn(half_at(b + 2), mn);
        const int q = (b[16 + 32 * (g >> 1) + l] >> ((g & 1) * 4)) & 0x0F;
        return __fsub_rn(__fmul_rn(d1, (float)q), m1);
    }
    if (DT == VITNA_DTYPE_Q5_K) {
        const unsigned char* b = p + (i >> 8) * 176;
        const int j = i & 255, g = j >> 5, l = j & 31;
        float sc, mn;
        q4k_scale_min(b + 4, g, &sc, &mn);
        const float d1 = __fmul_rn(half_at(b), sc), m1 = __fmul_rn(half_at(b + 2), mn);
        const int low = (b[48 + 32 * (g >> 1) + l] >> ((g & 1) * 4)) & 0x0F;
        const int high = (b[16 + l] >> g) & 0x01;
        return __fsub_rn(__fmul_rn(d1, (float)(low | (high << 4))), m1);
    }
    /* Q6_K */
    const unsigned char* b = p + (i >> 8) * 210;
    const int j = i & 255, h = j >> 7, r = (j >> 5) & 3, l = j & 31;
    const int low = (b[64 * h + l + 32 * (r & 1)] >> (4 * (r >> 1))) & 0x0F;
    const int high = (b[128 + 32 * h + l] >> (2 * r)) & 0x03;
    const float ds = __fmul_rn(half_at(b + 208), (float)(signed char)b[192 + j / 16]);
    return __fmul_rn(ds, (float)((low | (high << 4)) - 32));
}

/* Weights 8c to 8c + 7 of a row, widened to float32 exactly. */
template <vitna_dtype_t DT>
__device__ __forceinline__ void load8(const void* row, int c, float w[8]);

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_F32>(const void* row, int c, float w[8]) {
    const float4* p = static_cast<const float4*>(row) + 2 * c;
    const float4 a = p[0], b = p[1];
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_BF16>(const void* row, int c, float w[8]) {
    const uint4 p = static_cast<const uint4*>(row)[c];
    w[0] = bf16_low(p.x); w[1] = bf16_high(p.x);
    w[2] = bf16_low(p.y); w[3] = bf16_high(p.y);
    w[4] = bf16_low(p.z); w[5] = bf16_high(p.z);
    w[6] = bf16_low(p.w); w[7] = bf16_high(p.w);
}

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_F16>(const void* row, int c, float w[8]) {
    const uint4 p = static_cast<const uint4*>(row)[c];
    w[0] = half_to_float((unsigned short)(p.x & 0xffffu)); w[1] = half_to_float((unsigned short)(p.x >> 16));
    w[2] = half_to_float((unsigned short)(p.y & 0xffffu)); w[3] = half_to_float((unsigned short)(p.y >> 16));
    w[4] = half_to_float((unsigned short)(p.z & 0xffffu)); w[5] = half_to_float((unsigned short)(p.z >> 16));
    w[6] = half_to_float((unsigned short)(p.w & 0xffffu)); w[7] = half_to_float((unsigned short)(p.w >> 16));
}

/* A block format's chunk lies inside one block: Q8_0's block holds four
 * chunks, K-quant blocks hold thirty-two. 34/110/210-byte blocks keep 2-byte
 * alignment (read 16 bits at a time), 84-byte blocks keep 4-byte alignment,
 * and 144/176-byte blocks keep 16-byte alignment (read 8 bytes at a time). */
template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_Q8_0>(const void* row, int c, float w[8]) {
    const unsigned char* b = static_cast<const unsigned char*>(row) + (c >> 2) * 34;
    const float d = half_at(b);
    const unsigned short* q = reinterpret_cast<const unsigned short*>(b + 2 + (c & 3) * 8);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned short two = q[i];
        w[2 * i] = __fmul_rn((float)(signed char)(two & 0xff), d);
        w[2 * i + 1] = __fmul_rn((float)(signed char)(two >> 8), d);
    }
}

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_Q2_K>(const void* row, int c, float w[8]) {
    const unsigned char* b = static_cast<const unsigned char*>(row) + (c >> 5) * 84;
    const int e0 = (c & 31) * 8, h = e0 >> 7, r = (e0 >> 5) & 3, l0 = e0 & 31, g = e0 >> 4;
    const unsigned char sm = b[g];
    const float dl = __fmul_rn(half_at(b + 80), (float)(sm & 0x0F));
    const float ml = __fmul_rn(half_at(b + 82), (float)(sm >> 4));
    const unsigned int* q = reinterpret_cast<const unsigned int*>(b + 16 + 32 * h + l0);
    const unsigned int w0 = q[0], w1 = q[1];
    const int shift = 2 * r;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned int word = i < 4 ? w0 : w1;
        const int qv = (word >> (8 * (i & 3) + shift)) & 0x03;
        w[i] = __fsub_rn(__fmul_rn(dl, (float)qv), ml);
    }
}

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_Q3_K>(const void* row, int c, float w[8]) {
    const unsigned char* b = static_cast<const unsigned char*>(row) + (c >> 5) * 110;
    const int e0 = (c & 31) * 8, h = e0 >> 7, r = (e0 >> 5) & 3, l0 = e0 & 31, g = e0 >> 4;
    const float dl = __fmul_rn(half_at(b + 108), q3k_scale(b + 96, g));
    const unsigned short* lo = reinterpret_cast<const unsigned short*>(b + 32 + 32 * h + l0);
    const unsigned short* hi = reinterpret_cast<const unsigned short*>(b + l0);
    const int lshift = 2 * r, hshift = 4 * h + r;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned short l2 = lo[i], h2 = hi[i];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int low = ((l2 >> (8 * k)) >> lshift) & 0x03;
            const int high = ((h2 >> (8 * k)) >> hshift) & 0x01;
            w[2 * i + k] = __fmul_rn(dl, (float)((low | (high << 2)) - 4));
        }
    }
}

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_Q4_K>(const void* row, int c, float w[8]) {
    const unsigned char* b = static_cast<const unsigned char*>(row) + (c >> 5) * 144;
    const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
    float sc, mn;
    q4k_scale_min(b + 4, g, &sc, &mn);
    const float d1 = __fmul_rn(half_at(b), sc), m1 = __fmul_rn(half_at(b + 2), mn);
    const uint2 qq = *reinterpret_cast<const uint2*>(b + 16 + 32 * (g >> 1) + l0);
    const int shift = (g & 1) * 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned int word = i < 4 ? qq.x : qq.y;
        const int q = (word >> (8 * (i & 3) + shift)) & 0x0F;
        w[i] = __fsub_rn(__fmul_rn(d1, (float)q), m1);
    }
}

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_Q5_K>(const void* row, int c, float w[8]) {
    const unsigned char* b = static_cast<const unsigned char*>(row) + (c >> 5) * 176;
    const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
    float sc, mn;
    q4k_scale_min(b + 4, g, &sc, &mn);
    const float d1 = __fmul_rn(half_at(b), sc), m1 = __fmul_rn(half_at(b + 2), mn);
    const uint2 qh = *reinterpret_cast<const uint2*>(b + 16 + l0);
    const uint2 qq = *reinterpret_cast<const uint2*>(b + 48 + 32 * (g >> 1) + l0);
    const int shift = (g & 1) * 4;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned int qw = i < 4 ? qq.x : qq.y;
        const unsigned int hw = i < 4 ? qh.x : qh.y;
        const int low = (qw >> (8 * (i & 3) + shift)) & 0x0F;
        const int high = (hw >> (8 * (i & 3) + g)) & 0x01;
        w[i] = __fsub_rn(__fmul_rn(d1, (float)(low | (high << 4))), m1);
    }
}

template <>
__device__ __forceinline__ void load8<VITNA_DTYPE_Q6_K>(const void* row, int c, float w[8]) {
    const unsigned char* b = static_cast<const unsigned char*>(row) + (c >> 5) * 210;
    const int e0 = (c & 31) * 8, h = e0 >> 7, r = (e0 >> 5) & 3, l0 = e0 & 31;
    const unsigned short* lo = reinterpret_cast<const unsigned short*>(b + 64 * h + l0 + 32 * (r & 1));
    const unsigned short* hi = reinterpret_cast<const unsigned short*>(b + 128 + 32 * h + l0);
    const float ds = __fmul_rn(half_at(b + 208), (float)(signed char)b[192 + 8 * h + 2 * r + (l0 >> 4)]);
    const int lshift = 4 * (r >> 1), hshift = 2 * r;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const unsigned short l2 = lo[i], h2 = hi[i];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int low = ((l2 >> (8 * k)) >> lshift) & 0x0F;
            const int high = ((h2 >> (8 * k)) >> hshift) & 0x03;
            w[2 * i + k] = __fmul_rn(ds, (float)((low | (high << 4)) - 32));
        }
    }
}

/* e^x as exact.c's vitna_exp_exact computes it, operation for operation, so
 * the experts' activation is the same bits here as on the CPU (gate A8).
 * CUDA's expf finishes in ex2.approx, the hardware's approximation, which
 * the CPU cannot reproduce. */
__device__ __forceinline__ float vitna_exp_dev(float x) {
    if (x != x) return x;
    if (x > 88.72283935546875f) return __uint_as_float(0x7f800000u);
    if (x < -87.3365478515625f) return 0.0f;
    const float t = __fmul_rn(x, 1.44269502162933349609375f);
    const float n = rintf(t);
    float r = __fmaf_rn(n, -0.693359375f, x);
    r = __fmaf_rn(n, 2.12194440e-4f, r);
    const float z = __fmul_rn(r, r);
    float p = 1.9875691500e-4f;
    p = __fmaf_rn(p, r, 1.3981999507e-3f);
    p = __fmaf_rn(p, r, 8.3334519073e-3f);
    p = __fmaf_rn(p, r, 4.1665795894e-2f);
    p = __fmaf_rn(p, r, 1.6666665459e-1f);
    p = __fmaf_rn(p, r, 5.0000001201e-1f);
    p = __fmaf_rn(p, z, r);
    p = __fadd_rn(p, 1.0f);
    const int ni = (int)n;
    const int h = ni / 2;
    const float a = __fmul_rn(p, __uint_as_float((unsigned int)(h + 127) << 23));
    return __fmul_rn(a, __uint_as_float((unsigned int)(ni - h + 127) << 23));
}

/* An expert's activation, silu(g) * u, as exact.c's vitna_silu_mul_exact. */
__device__ __forceinline__ float expert_act(float g, float u) {
    const float e = vitna_exp_dev(-g);
    const float d = __fadd_rn(1.0f, e);
    const float s = __fdiv_rn(g, d);
    return __fmul_rn(s, u);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* Where element i of a row of n (a multiple of 8) goes in a split row: the
 * first four of each chunk of eight in the first half, the other four in the
 * second. A pass over several tokens keeps the rows it multiplies by weights
 * this way, so a warp reading chunks lane, lane + 32, ... reads 512
 * contiguous bytes at a time (x_chunk). */
__device__ __forceinline__ int split_at(int i, int n) {
    return ((i & 4) ? n / 2 : 0) + ((i >> 3) << 2) + (i & 3);
}

/* The sum over a block of THREADS threads, returned to every thread. red holds WARPS floats. */
__device__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads(); /* red may still be read from the reduction before */
    if (lane == 0) red[warp] = v;
    __syncthreads();
    return warp_sum(lane < WARPS ? red[lane] : 0.0f);
}

__device__ float block_max(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    return warp_max(lane < WARPS ? red[lane] : NEG_INF);
}

/* Row r of a matrix of the given width, times x, summed across the warp:
 * lane l takes chunks l, l + 32, ... of eight weights. Every lane gets the
 * sum. x may be in shared or global memory; it is 16-byte aligned. */
template <vitna_dtype_t DT>
__device__ __forceinline__ float row_dot(const void* w, int r, int cols, const float* x, int lane) {
    const void* row = row_at<DT>(w, r, cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        float v[8];
        load8<DT>(row, c, v);
        const float4 a = x4[2 * c];
        const float4 b = x4[2 * c + 1];
        s = fmaf(v[0], a.x, s);
        s = fmaf(v[1], a.y, s);
        s = fmaf(v[2], a.z, s);
        s = fmaf(v[3], a.w, s);
        s = fmaf(v[4], b.x, s);
        s = fmaf(v[5], b.y, s);
        s = fmaf(v[6], b.z, s);
        s = fmaf(v[7], b.w, s);
    }
    return warp_sum(s);
}

/* --precision fast: single-token quantized row dot product factoring out per-group
 * scales/mins across each 8-weight chunk and using hardware FMA without forced
 * per-element rounding barriers. Non-specialized dtypes fall back to row_dot. */
template <vitna_dtype_t DT>
__device__ __forceinline__ float row_dot_fast(const void* w, int r, int cols, const float* x, int lane) {
    return row_dot<DT>(w, r, cols, x, lane);
}

template <>
__device__ __forceinline__ float row_dot_fast<VITNA_DTYPE_Q8_0>(const void* w, int r, int cols, const float* x, int lane) {
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q8_0>(w, r, cols));
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const unsigned char* b = row + (c >> 2) * 34;
        const float d = half_at(b);
        const unsigned short* q = reinterpret_cast<const unsigned short*>(b + 2 + (c & 3) * 8);
        const float4 a = x4[2 * c], b4 = x4[2 * c + 1];
        const unsigned short q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        float sq = (float)(signed char)(q0 & 0xff) * a.x;
        sq = fmaf((float)(signed char)(q0 >> 8), a.y, sq);
        sq = fmaf((float)(signed char)(q1 & 0xff), a.z, sq);
        sq = fmaf((float)(signed char)(q1 >> 8), a.w, sq);
        sq = fmaf((float)(signed char)(q2 & 0xff), b4.x, sq);
        sq = fmaf((float)(signed char)(q2 >> 8), b4.y, sq);
        sq = fmaf((float)(signed char)(q3 & 0xff), b4.z, sq);
        sq = fmaf((float)(signed char)(q3 >> 8), b4.w, sq);
        s = fmaf(d, sq, s);
    }
    return warp_sum(s);
}

template <>
__device__ __forceinline__ float row_dot_fast<VITNA_DTYPE_Q4_K>(const void* w, int r, int cols, const float* x, int lane) {
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(w, r, cols));
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const unsigned char* b = row + (c >> 5) * 144;
        const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
        float sc, mn;
        q4k_scale_min(b + 4, g, &sc, &mn);
        const float d1 = half_at(b) * sc;
        const float m1 = half_at(b + 2) * mn;
        const uint2 qq = *reinterpret_cast<const uint2*>(b + 16 + 32 * (g >> 1) + l0);
        const int shift = (g & 1) * 4;
        const float4 a = x4[2 * c], b4 = x4[2 * c + 1];
        const float sx = ((a.x + a.y) + (a.z + a.w)) + ((b4.x + b4.y) + (b4.z + b4.w));
        const unsigned int w0 = qq.x >> shift;
        const unsigned int w1 = qq.y >> shift;
        float sq = (float)(w0 & 0x0Fu) * a.x;
        sq = fmaf((float)((w0 >> 8) & 0x0Fu), a.y, sq);
        sq = fmaf((float)((w0 >> 16) & 0x0Fu), a.z, sq);
        sq = fmaf((float)((w0 >> 24) & 0x0Fu), a.w, sq);
        sq = fmaf((float)(w1 & 0x0Fu), b4.x, sq);
        sq = fmaf((float)((w1 >> 8) & 0x0Fu), b4.y, sq);
        sq = fmaf((float)((w1 >> 16) & 0x0Fu), b4.z, sq);
        sq = fmaf((float)((w1 >> 24) & 0x0Fu), b4.w, sq);
        s = fmaf(d1, sq, fmaf(-m1, sx, s));
    }
    return warp_sum(s);
}

template <>
__device__ __forceinline__ float row_dot_fast<VITNA_DTYPE_Q5_K>(const void* w, int r, int cols, const float* x, int lane) {
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q5_K>(w, r, cols));
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const unsigned char* b = row + (c >> 5) * 176;
        const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
        float sc, mn;
        q4k_scale_min(b + 4, g, &sc, &mn);
        const float d1 = half_at(b) * sc;
        const float m1 = half_at(b + 2) * mn;
        const uint2 qh = *reinterpret_cast<const uint2*>(b + 16 + l0);
        const uint2 qq = *reinterpret_cast<const uint2*>(b + 48 + 32 * (g >> 1) + l0);
        const int shift = (g & 1) * 4;
        const float4 a = x4[2 * c], b4 = x4[2 * c + 1];
        const float sx = ((a.x + a.y) + (a.z + a.w)) + ((b4.x + b4.y) + (b4.z + b4.w));
        const unsigned int q0 = qq.x >> shift, q1 = qq.y >> shift;
        const unsigned int h0 = qh.x >> g, h1 = qh.y >> g;
        float sq = (float)((q0 & 0x0Fu) | ((h0 & 1u) << 4)) * a.x;
        sq = fmaf((float)(((q0 >> 8) & 0x0Fu) | (((h0 >> 8) & 1u) << 4)), a.y, sq);
        sq = fmaf((float)(((q0 >> 16) & 0x0Fu) | (((h0 >> 16) & 1u) << 4)), a.z, sq);
        sq = fmaf((float)(((q0 >> 24) & 0x0Fu) | (((h0 >> 24) & 1u) << 4)), a.w, sq);
        sq = fmaf((float)((q1 & 0x0Fu) | ((h1 & 1u) << 4)), b4.x, sq);
        sq = fmaf((float)(((q1 >> 8) & 0x0Fu) | (((h1 >> 8) & 1u) << 4)), b4.y, sq);
        sq = fmaf((float)(((q1 >> 16) & 0x0Fu) | (((h1 >> 16) & 1u) << 4)), b4.z, sq);
        sq = fmaf((float)(((q1 >> 24) & 0x0Fu) | (((h1 >> 24) & 1u) << 4)), b4.w, sq);
        s = fmaf(d1, sq, fmaf(-m1, sx, s));
    }
    return warp_sum(s);
}

template <>
__device__ __forceinline__ float row_dot_fast<VITNA_DTYPE_Q6_K>(const void* w, int r, int cols, const float* x, int lane) {
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q6_K>(w, r, cols));
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const unsigned char* b = row + (c >> 5) * 210;
        const int e0 = (c & 31) * 8, h = e0 >> 7, rr = (e0 >> 5) & 3, l0 = e0 & 31;
        const unsigned short* lo = reinterpret_cast<const unsigned short*>(b + 64 * h + l0 + 32 * (rr & 1));
        const unsigned short* hi = reinterpret_cast<const unsigned short*>(b + 128 + 32 * h + l0);
        const float ds = half_at(b + 208) * (float)(signed char)b[192 + 8 * h + 2 * rr + (l0 >> 4)];
        const int lshift = 4 * (rr >> 1), hshift = 2 * rr;
        const float4 a = x4[2 * c], b4 = x4[2 * c + 1];
        const float xs[8] = { a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w };
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned short l2 = lo[i], h2 = hi[i];
            const int q0 = (((l2 >> lshift) & 0x0F) | (((h2 >> hshift) & 0x03) << 4)) - 32;
            const int q1 = ((((l2 >> 8) >> lshift) & 0x0F) | ((((h2 >> 8) >> hshift) & 0x03) << 4)) - 32;
            sq = fmaf((float)q0, xs[2 * i], sq);
            sq = fmaf((float)q1, xs[2 * i + 1], sq);
        }
        s = fmaf(ds, sq, s);
    }
    return warp_sum(s);
}

/* Dual row dot product sharing input loads for paired gate/up projections in --precision fast. */
template <vitna_dtype_t DT>
__device__ __forceinline__ void row_dot_fast_dual(const void* wg, const void* wu, int r, int cols, const float* x, int lane,
                                                  float* out_g, float* out_u) {
    *out_g = row_dot_fast<DT>(wg, r, cols, x, lane);
    *out_u = row_dot_fast<DT>(wu, r, cols, x, lane);
}

template <>
__device__ __forceinline__ void row_dot_fast_dual<VITNA_DTYPE_Q4_K>(const void* wg, const void* wu, int r, int cols, const float* x,
                                                                    int lane, float* out_g, float* out_u) {
    const unsigned char* rg = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(wg, r, cols));
    const unsigned char* ru = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(wu, r, cols));
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sg = 0.0f, su = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const int blk_off = (c >> 5) * 144;
        const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
        const int q_off = 16 + 32 * (g >> 1) + l0;
        const int shift = (g & 1) * 4;
        const float4 a = x4[2 * c], b4 = x4[2 * c + 1];
        const float sx = ((a.x + a.y) + (a.z + a.w)) + ((b4.x + b4.y) + (b4.z + b4.w));

        const unsigned char* bg = rg + blk_off;
        float scg, mng;
        q4k_scale_min(bg + 4, g, &scg, &mng);
        const float dg = half_at(bg) * scg, mg = half_at(bg + 2) * mng;
        const uint2 qg = *reinterpret_cast<const uint2*>(bg + q_off);
        const unsigned int wg0 = qg.x >> shift, wg1 = qg.y >> shift;
        float sqg = (float)(wg0 & 0x0Fu) * a.x;
        sqg = fmaf((float)((wg0 >> 8) & 0x0Fu), a.y, sqg);
        sqg = fmaf((float)((wg0 >> 16) & 0x0Fu), a.z, sqg);
        sqg = fmaf((float)((wg0 >> 24) & 0x0Fu), a.w, sqg);
        sqg = fmaf((float)(wg1 & 0x0Fu), b4.x, sqg);
        sqg = fmaf((float)((wg1 >> 8) & 0x0Fu), b4.y, sqg);
        sqg = fmaf((float)((wg1 >> 16) & 0x0Fu), b4.z, sqg);
        sqg = fmaf((float)((wg1 >> 24) & 0x0Fu), b4.w, sqg);
        sg = fmaf(dg, sqg, fmaf(-mg, sx, sg));

        const unsigned char* bu = ru + blk_off;
        float scu, mnu;
        q4k_scale_min(bu + 4, g, &scu, &mnu);
        const float du = half_at(bu) * scu, mu = half_at(bu + 2) * mnu;
        const uint2 qu = *reinterpret_cast<const uint2*>(bu + q_off);
        const unsigned int wu0 = qu.x >> shift, wu1 = qu.y >> shift;
        float squ = (float)(wu0 & 0x0Fu) * a.x;
        squ = fmaf((float)((wu0 >> 8) & 0x0Fu), a.y, squ);
        squ = fmaf((float)((wu0 >> 16) & 0x0Fu), a.z, squ);
        squ = fmaf((float)((wu0 >> 24) & 0x0Fu), a.w, squ);
        squ = fmaf((float)(wu1 & 0x0Fu), b4.x, squ);
        squ = fmaf((float)((wu1 >> 8) & 0x0Fu), b4.y, squ);
        squ = fmaf((float)((wu1 >> 16) & 0x0Fu), b4.z, squ);
        squ = fmaf((float)((wu1 >> 24) & 0x0Fu), b4.w, squ);
        su = fmaf(du, squ, fmaf(-mu, sx, su));
    }
    *out_g = warp_sum(sg);
    *out_u = warp_sum(su);
}

/* The most elements of a vector norm_to_shared keeps in each thread's registers. */
#define NORM_REGS 8

/* xs = x / sqrt(mean(x^2) + eps) * w, as kernels.c's vitna_rmsnorm, written
 * to shared memory by the whole block. Every block computes the same values.
 * A vector of up to NORM_REGS * THREADS elements is read once, x and w
 * together, and kept in registers, so the block makes one trip to memory
 * where reading w only after the sum of squares made two, one after the
 * other; wider vectors take the loops at the end. The arithmetic is the same
 * either way, in the same order. */
__device__ void norm_to_shared(const float* __restrict__ x, const float* __restrict__ w, float* xs, int n, float eps, float* red) {
    if (n <= NORM_REGS * THREADS) {
        float xv[NORM_REGS], wv[NORM_REGS];
#pragma unroll
        for (int j = 0; j < NORM_REGS; j++) {
            const int i = threadIdx.x + j * THREADS;
            if (i < n) {
                xv[j] = x[i];
                wv[j] = w[i];
            }
        }
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < NORM_REGS; j++) {
            if (threadIdx.x + j * THREADS < n) ss = fmaf(xv[j], xv[j], ss);
        }
        ss = block_sum(ss, red);
        const float inv = 1.0f / sqrtf(ss / (float)n + eps);
#pragma unroll
        for (int j = 0; j < NORM_REGS; j++) {
            const int i = threadIdx.x + j * THREADS;
            if (i < n) xs[i] = xv[j] * inv * wv[j];
        }
        __syncthreads();
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += THREADS) ss = fmaf(x[i], x[i], ss);
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += THREADS) xs[i] = x[i] * inv * w[i];
    __syncthreads();
}

/* --precision fast Q8_1 shared-memory quantization and hardware dp4a dot products.
 * Each 32-element group g stores 32 signed int8 values in xq[8*g..8*g+7], the
 * group scale dx[g] = max(|v|) / 127, and the exact FP32 group sum sx[g] = sum(v)
 * so quantized K-quant min terms pay zero quantization error. */
__device__ __forceinline__ void q8_1_ptrs_bytes(unsigned char* base, int n, int32_t** xq, float** dx, float** sx) {
    const size_t n_q = ((size_t)n + 15) & ~(size_t)15;
    *xq = reinterpret_cast<int32_t*>(base);
    *dx = reinterpret_cast<float*>(base + n_q);
    *sx = *dx + (n >> 5);
}

__device__ __forceinline__ void q8_1_ptrs(float4* shared4, int n, int32_t** xq, float** dx, float** sx) {
    q8_1_ptrs_bytes(reinterpret_cast<unsigned char*>(shared4), n, xq, dx, sx);
}

__device__ __forceinline__ void q8_1_quant_group(float v, int g, int lane, int32_t* xq, float* dx, float* sx) {
    const float sum_v = warp_sum(v);
    const float amax = warp_max(fabsf(v));
    const float d = amax * (1.0f / 127.0f);
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int qi = __float2int_rn(v * id);
    if (qi > 127) qi = 127;
    else if (qi < -127) qi = -127;
    const unsigned int b0 = (unsigned int)(unsigned char)(signed char)qi;
    const unsigned int b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
    const unsigned int b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
    const unsigned int b3 = __shfl_xor_sync(0xffffffffu, b1, 2);
    if ((lane & 3) == 0) xq[(g << 3) + (lane >> 2)] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    if (lane == 0) {
        dx[g] = d;
        sx[g] = sum_v;
    }
}

__device__ __forceinline__ void vec_to_q8_1_shared(const float* __restrict__ x, int n, int32_t* xq, float* dx, float* sx) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ng = n >> 5;
    for (int g = warp; g < ng; g += WARPS) {
        q8_1_quant_group(x[(g << 5) + lane], g, lane, xq, dx, sx);
    }
    __syncthreads();
}

__device__ __forceinline__ void norm_to_q8_1_shared(const float* __restrict__ x, const float* __restrict__ w, int n, float eps,
                                                    float* red, int32_t* xq, float* dx, float* sx) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ng = n >> 5;
    if (n <= NORM_REGS * THREADS) {
        float xv[NORM_REGS], wv[NORM_REGS];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < NORM_REGS; j++) {
            const int g = warp + j * WARPS;
            if (g < ng) {
                const int i = (g << 5) + lane;
                xv[j] = x[i];
                wv[j] = w[i];
                ss = fmaf(xv[j], xv[j], ss);
            }
        }
        ss = block_sum(ss, red);
        const float inv = rsqrtf(ss / (float)n + eps);
#pragma unroll
        for (int j = 0; j < NORM_REGS; j++) {
            const int g = warp + j * WARPS;
            if (g < ng) q8_1_quant_group(xv[j] * inv * wv[j], g, lane, xq, dx, sx);
        }
        __syncthreads();
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += THREADS) {
        const float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)n + eps);
    for (int g = warp; g < ng; g += WARPS) {
        const int i = (g << 5) + lane;
        q8_1_quant_group(x[i] * inv * w[i], g, lane, xq, dx, sx);
    }
    __syncthreads();
}

template <vitna_dtype_t DT>
__device__ __forceinline__ float row_dot_dp4a(const void* w, int r, int cols, const int32_t* xq, const float* dx, const float* sx, int lane);

template <>
__device__ __forceinline__ float row_dot_dp4a<VITNA_DTYPE_Q8_0>(const void* w, int r, int cols, const int32_t* xq, const float* dx,
                                                                const float* sx, int lane) {
    (void)sx;
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q8_0>(w, r, cols));
    const int2* x2 = reinterpret_cast<const int2*>(xq);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const int blk = c >> 2;
        const unsigned char* b = row + blk * 34;
        const float d = half_at(b);
        const unsigned short* q = reinterpret_cast<const unsigned short*>(b + 2 + (c & 3) * 8);
        const int q0 = (int)((unsigned int)q[0] | ((unsigned int)q[1] << 16));
        const int q1 = (int)((unsigned int)q[2] | ((unsigned int)q[3] << 16));
        const int2 xv = x2[c];
        int dp = vitna_dp4a(q0, xv.x, 0);
        dp = vitna_dp4a(q1, xv.y, dp);
        s = fmaf(d * dx[blk], (float)dp, s);
    }
    return warp_sum(s);
}

template <>
__device__ __forceinline__ float row_dot_dp4a<VITNA_DTYPE_Q4_K>(const void* w, int r, int cols, const int32_t* xq, const float* dx,
                                                                const float* sx, int lane) {
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(w, r, cols));
    const int2* x2 = reinterpret_cast<const int2*>(xq);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const unsigned char* b = row + (c >> 5) * 144;
        const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
        float sc, mn;
        q4k_scale_min(b + 4, g, &sc, &mn);
        const float d1 = half_at(b) * sc;
        const float m1 = half_at(b + 2) * mn;
        const uint2 qq = *reinterpret_cast<const uint2*>(b + 16 + 32 * (g >> 1) + l0);
        const int shift = (g & 1) * 4;
        const int q0 = (int)((qq.x >> shift) & 0x0F0F0F0Fu);
        const int q1 = (int)((qq.y >> shift) & 0x0F0F0F0Fu);
        const int2 xv = x2[c];
        int dp = vitna_dp4a(q0, xv.x, 0);
        dp = vitna_dp4a(q1, xv.y, dp);
        const int sub = c >> 2;
        s = fmaf(d1 * dx[sub], (float)dp, s);
        if ((lane & 3) == 0) s = fmaf(-m1, sx[sub], s);
    }
    return warp_sum(s);
}

template <>
__device__ __forceinline__ float row_dot_dp4a<VITNA_DTYPE_Q5_K>(const void* w, int r, int cols, const int32_t* xq, const float* dx,
                                                                const float* sx, int lane) {
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q5_K>(w, r, cols));
    const int2* x2 = reinterpret_cast<const int2*>(xq);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const unsigned char* b = row + (c >> 5) * 176;
        const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
        float sc, mn;
        q4k_scale_min(b + 4, g, &sc, &mn);
        const float d1 = half_at(b) * sc;
        const float m1 = half_at(b + 2) * mn;
        const uint2 qh = *reinterpret_cast<const uint2*>(b + 16 + l0);
        const uint2 qq = *reinterpret_cast<const uint2*>(b + 48 + 32 * (g >> 1) + l0);
        const int shift = (g & 1) * 4;
        const int q0 = (int)(((qq.x >> shift) & 0x0F0F0F0Fu) | (((qh.x >> g) & 0x01010101u) << 4));
        const int q1 = (int)(((qq.y >> shift) & 0x0F0F0F0Fu) | (((qh.y >> g) & 0x01010101u) << 4));
        const int2 xv = x2[c];
        int dp = vitna_dp4a(q0, xv.x, 0);
        dp = vitna_dp4a(q1, xv.y, dp);
        const int sub = c >> 2;
        s = fmaf(d1 * dx[sub], (float)dp, s);
        if ((lane & 3) == 0) s = fmaf(-m1, sx[sub], s);
    }
    return warp_sum(s);
}

template <>
__device__ __forceinline__ float row_dot_dp4a<VITNA_DTYPE_Q6_K>(const void* w, int r, int cols, const int32_t* xq, const float* dx,
                                                                const float* sx, int lane) {
    (void)sx;
    const unsigned char* row = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q6_K>(w, r, cols));
    const int2* x2 = reinterpret_cast<const int2*>(xq);
    float s = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const unsigned char* b = row + (c >> 5) * 210;
        const int e0 = (c & 31) * 8, h = e0 >> 7, rr = (e0 >> 5) & 3, l0 = e0 & 31;
        const unsigned short* lo = reinterpret_cast<const unsigned short*>(b + 64 * h + l0 + 32 * (rr & 1));
        const unsigned short* hi = reinterpret_cast<const unsigned short*>(b + 128 + 32 * h + l0);
        const float ds = half_at(b + 208) * (float)(signed char)b[192 + 8 * h + 2 * rr + (l0 >> 4)];
        const int lshift = 4 * (rr >> 1), hshift = 2 * rr;

        const unsigned int lo0 = (unsigned int)lo[0] | ((unsigned int)lo[1] << 16);
        const unsigned int hi0 = (unsigned int)hi[0] | ((unsigned int)hi[1] << 16);
        const unsigned int u0 = ((lo0 >> lshift) & 0x0F0F0F0Fu) | (((hi0 >> hshift) & 0x03030303u) << 4);
        const unsigned int x0 = u0 ^ 0x20202020u;
        const unsigned int s0 = x0 & 0x20202020u;
        const int q0 = (int)(x0 | (s0 << 1) | (s0 << 2));

        const unsigned int lo1 = (unsigned int)lo[2] | ((unsigned int)lo[3] << 16);
        const unsigned int hi1 = (unsigned int)hi[2] | ((unsigned int)hi[3] << 16);
        const unsigned int u1 = ((lo1 >> lshift) & 0x0F0F0F0Fu) | (((hi1 >> hshift) & 0x03030303u) << 4);
        const unsigned int x1 = u1 ^ 0x20202020u;
        const unsigned int s1 = x1 & 0x20202020u;
        const int q1 = (int)(x1 | (s1 << 1) | (s1 << 2));

        const int2 xv = x2[c];
        int dp = vitna_dp4a(q0, xv.x, 0);
        dp = vitna_dp4a(q1, xv.y, dp);
        s = fmaf(ds * dx[c >> 2], (float)dp, s);
    }
    return warp_sum(s);
}

template <vitna_dtype_t DT>
__device__ __forceinline__ void row_dot_dp4a_dual(const void* wg, const void* wu, int r, int cols, const int32_t* xq,
                                                  const float* dx, const float* sx, int lane, float* out_g, float* out_u) {
    *out_g = row_dot_dp4a<DT>(wg, r, cols, xq, dx, sx, lane);
    *out_u = row_dot_dp4a<DT>(wu, r, cols, xq, dx, sx, lane);
}

template <>
__device__ __forceinline__ void row_dot_dp4a_dual<VITNA_DTYPE_Q4_K>(const void* wg, const void* wu, int r, int cols, const int32_t* xq,
                                                                    const float* dx, const float* sx, int lane, float* out_g, float* out_u) {
    const unsigned char* rg = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(wg, r, cols));
    const unsigned char* ru = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(wu, r, cols));
    const int2* x2 = reinterpret_cast<const int2*>(xq);
    float sg = 0.0f, su = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const int blk_off = (c >> 5) * 144;
        const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
        const int q_off = 16 + 32 * (g >> 1) + l0;
        const int shift = (g & 1) * 4;
        const int sub = c >> 2;
        const int2 xv = x2[c];
        const float d_x = dx[sub];
        const float s_x = sx[sub];

        const unsigned char* bg = rg + blk_off;
        float scg, mng;
        q4k_scale_min(bg + 4, g, &scg, &mng);
        const float dg = half_at(bg) * scg, mg = half_at(bg + 2) * mng;
        const uint2 qg = *reinterpret_cast<const uint2*>(bg + q_off);
        int dpg = vitna_dp4a((int)((qg.x >> shift) & 0x0F0F0F0Fu), xv.x, 0);
        dpg = vitna_dp4a((int)((qg.y >> shift) & 0x0F0F0F0Fu), xv.y, dpg);
        sg = fmaf(dg * d_x, (float)dpg, sg);
        if ((lane & 3) == 0) sg = fmaf(-mg, s_x, sg);

        const unsigned char* bu = ru + blk_off;
        float scu, mnu;
        q4k_scale_min(bu + 4, g, &scu, &mnu);
        const float du = half_at(bu) * scu, mu = half_at(bu + 2) * mnu;
        const uint2 qu = *reinterpret_cast<const uint2*>(bu + q_off);
        int dpu = vitna_dp4a((int)((qu.x >> shift) & 0x0F0F0F0Fu), xv.x, 0);
        dpu = vitna_dp4a((int)((qu.y >> shift) & 0x0F0F0F0Fu), xv.y, dpu);
        su = fmaf(du * d_x, (float)dpu, su);
        if ((lane & 3) == 0) su = fmaf(-mu, s_x, su);
    }
    *out_g = warp_sum(sg);
    *out_u = warp_sum(su);
}

/* Paired two-row dp4a dot product on one matrix, sharing Q8_1 shared-memory loads. */
template <vitna_dtype_t DT>
__device__ __forceinline__ void row_dot_dp4a_pair(const void* w, int r0, int r1, int cols, const int32_t* xq,
                                                  const float* dx, const float* sx, int lane, float* out0, float* out1) {
    *out0 = row_dot_dp4a<DT>(w, r0, cols, xq, dx, sx, lane);
    *out1 = row_dot_dp4a<DT>(w, r1, cols, xq, dx, sx, lane);
}

template <>
__device__ __forceinline__ void row_dot_dp4a_pair<VITNA_DTYPE_Q4_K>(const void* w, int r0, int r1, int cols, const int32_t* xq,
                                                                    const float* dx, const float* sx, int lane, float* out0, float* out1) {
    const unsigned char* rw0 = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(w, r0, cols));
    const unsigned char* rw1 = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q4_K>(w, r1, cols));
    const int2* x2 = reinterpret_cast<const int2*>(xq);
    float s0 = 0.0f, s1 = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const int blk_off = (c >> 5) * 144;
        const int e0 = (c & 31) * 8, g = e0 >> 5, l0 = e0 & 31;
        const int q_off = 16 + 32 * (g >> 1) + l0;
        const int shift = (g & 1) * 4;
        const int sub = c >> 2;
        const int2 xv = x2[c];
        const float d_x = dx[sub];
        const float s_x = sx[sub];

        const unsigned char* b0 = rw0 + blk_off;
        float sc0, mn0;
        q4k_scale_min(b0 + 4, g, &sc0, &mn0);
        const float d0 = half_at(b0) * sc0, m0 = half_at(b0 + 2) * mn0;
        const uint2 q0 = *reinterpret_cast<const uint2*>(b0 + q_off);
        int dp0 = vitna_dp4a((int)((q0.x >> shift) & 0x0F0F0F0Fu), xv.x, 0);
        dp0 = vitna_dp4a((int)((q0.y >> shift) & 0x0F0F0F0Fu), xv.y, dp0);
        s0 = fmaf(d0 * d_x, (float)dp0, s0);
        if ((lane & 3) == 0) s0 = fmaf(-m0, s_x, s0);

        const unsigned char* b1 = rw1 + blk_off;
        float sc1, mn1;
        q4k_scale_min(b1 + 4, g, &sc1, &mn1);
        const float d1 = half_at(b1) * sc1, m1 = half_at(b1 + 2) * mn1;
        const uint2 q1 = *reinterpret_cast<const uint2*>(b1 + q_off);
        int dp1 = vitna_dp4a((int)((q1.x >> shift) & 0x0F0F0F0Fu), xv.x, 0);
        dp1 = vitna_dp4a((int)((q1.y >> shift) & 0x0F0F0F0Fu), xv.y, dp1);
        s1 = fmaf(d1 * d_x, (float)dp1, s1);
        if ((lane & 3) == 0) s1 = fmaf(-m1, s_x, s1);
    }
    *out0 = warp_sum(s0);
    *out1 = warp_sum(s1);
}

template <>
__device__ __forceinline__ void row_dot_dp4a_pair<VITNA_DTYPE_Q6_K>(const void* w, int r0, int r1, int cols, const int32_t* xq,
                                                                    const float* dx, const float* sx, int lane, float* out0, float* out1) {
    (void)sx;
    const unsigned char* rw0 = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q6_K>(w, r0, cols));
    const unsigned char* rw1 = static_cast<const unsigned char*>(row_at<VITNA_DTYPE_Q6_K>(w, r1, cols));
    const int2* x2 = reinterpret_cast<const int2*>(xq);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = lane; c < cols / 8; c += 32) {
        const int blk_off = (c >> 5) * 210;
        const int e0 = (c & 31) * 8, h = e0 >> 7, rr = (e0 >> 5) & 3, l0 = e0 & 31;
        const int lo_off = 64 * h + l0 + 32 * (rr & 1);
        const int hi_off = 128 + 32 * h + l0;
        const int sc_off = 192 + 8 * h + 2 * rr + (l0 >> 4);
        const int lshift = 4 * (rr >> 1), hshift = 2 * rr;
        const int2 xv = x2[c];
        const float d_x = dx[c >> 2];

        const unsigned char* b0 = rw0 + blk_off;
        const unsigned short* lo0p = reinterpret_cast<const unsigned short*>(b0 + lo_off);
        const unsigned short* hi0p = reinterpret_cast<const unsigned short*>(b0 + hi_off);
        const float ds0 = half_at(b0 + 208) * (float)(signed char)b0[sc_off];
        const unsigned int u00 = ((((unsigned int)lo0p[0] | ((unsigned int)lo0p[1] << 16)) >> lshift) & 0x0F0F0F0Fu) |
                                 (((((unsigned int)hi0p[0] | ((unsigned int)hi0p[1] << 16)) >> hshift) & 0x03030303u) << 4);
        const unsigned int x00 = u00 ^ 0x20202020u, sg00 = x00 & 0x20202020u;
        const unsigned int u01 = ((((unsigned int)lo0p[2] | ((unsigned int)lo0p[3] << 16)) >> lshift) & 0x0F0F0F0Fu) |
                                 (((((unsigned int)hi0p[2] | ((unsigned int)hi0p[3] << 16)) >> hshift) & 0x03030303u) << 4);
        const unsigned int x01 = u01 ^ 0x20202020u, sg01 = x01 & 0x20202020u;
        int dp0 = vitna_dp4a((int)(x00 | (sg00 << 1) | (sg00 << 2)), xv.x, 0);
        dp0 = vitna_dp4a((int)(x01 | (sg01 << 1) | (sg01 << 2)), xv.y, dp0);
        acc0 = fmaf(ds0 * d_x, (float)dp0, acc0);

        const unsigned char* b1 = rw1 + blk_off;
        const unsigned short* lo1p = reinterpret_cast<const unsigned short*>(b1 + lo_off);
        const unsigned short* hi1p = reinterpret_cast<const unsigned short*>(b1 + hi_off);
        const float ds1 = half_at(b1 + 208) * (float)(signed char)b1[sc_off];
        const unsigned int u10 = ((((unsigned int)lo1p[0] | ((unsigned int)lo1p[1] << 16)) >> lshift) & 0x0F0F0F0Fu) |
                                 (((((unsigned int)hi1p[0] | ((unsigned int)hi1p[1] << 16)) >> hshift) & 0x03030303u) << 4);
        const unsigned int x10 = u10 ^ 0x20202020u, sg10 = x10 & 0x20202020u;
        const unsigned int u11 = ((((unsigned int)lo1p[2] | ((unsigned int)lo1p[3] << 16)) >> lshift) & 0x0F0F0F0Fu) |
                                 (((((unsigned int)hi1p[2] | ((unsigned int)hi1p[3] << 16)) >> hshift) & 0x03030303u) << 4);
        const unsigned int x11 = u11 ^ 0x20202020u, sg11 = x11 & 0x20202020u;
        int dp1 = vitna_dp4a((int)(x10 | (sg10 << 1) | (sg10 << 2)), xv.x, 0);
        dp1 = vitna_dp4a((int)(x11 | (sg11 << 1) | (sg11 << 2)), xv.y, dp1);
        acc1 = fmaf(ds1 * d_x, (float)dp1, acc1);
    }
    *out0 = warp_sum(acc0);
    *out1 = warp_sum(acc1);
}

/* The one kernel a step launches outside the graphs: it says which token to
 * run, where, and in which sequence. Its arguments are copied at launch, so
 * the host can move on. */
__global__ void set_row_kernel(row_t* rows, int token, int pos, int seq) {
    rows[0].token = token;
    rows[0].pos = pos;
    rows[0].seq = seq;
}

template <vitna_dtype_t DT>
__global__ void embed_kernel(const void* __restrict__ table, const row_t* __restrict__ rows, int hidden, float* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) x[i] = widen_at<DT>(row_at<DT>(table, rows[0].token, hidden), i);
}

/* RMSNorm, then the query, key and value projections of one layer. The
 * half-split rotary embedding of ops.c's vitna_rope_half pairs element j of a
 * head with element j + head_dim / 2, so a warp computes those two rows
 * together and writes them rotated. Keys and values go straight to the
 * position's slot in the cache; value rows are taken two at a time, unrotated.
 * With k_raw, for QK-norm, which comes before the rotary embedding, the
 * queries and keys are written as projected, the keys to k_raw, and
 * qk_norm_rope_kernel finishes them. The query and key projections share
 * the dtype DT; the value projection's is DTV, which a quantized file may
 * keep at more bits than the others (Q6_K beside Q4_K). */
template <vitna_dtype_t DT, vitna_dtype_t DTV>
__global__ void attn_in_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                               const void* __restrict__ wq, const void* __restrict__ wk, const void* __restrict__ wv,
                               float* __restrict__ q, float* __restrict__ kc, float* __restrict__ vc,
                               const float* __restrict__ cos_all, const float* __restrict__ sin_all,
                               const row_t* __restrict__ rows, size_t seq_stride, int hidden, int n_heads, int n_kv_heads, int head_dim,
                               float* __restrict__ k_raw) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, norm_w, xs, hidden, eps, red);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int half = head_dim / 2;
    const int kv_dim = n_kv_heads * head_dim;
    const size_t pos = (size_t)rows[0].pos;
    const float* cos_t = cos_all + pos * half;
    const float* sin_t = sin_all + pos * half;
    float* k = kc + (size_t)rows[0].seq * seq_stride + pos * kv_dim;
    float* v = vc + (size_t)rows[0].seq * seq_stride + pos * kv_dim;
    const int units_q = n_heads * half, units_qk = units_q + n_kv_heads * half;
    const int units = units_qk + kv_dim / 2;
    for (int u = blockIdx.x * WARPS + warp; u < units; u += gridDim.x * WARPS) {
        if (u < units_qk) {
            const bool is_q = u < units_q;
            const int uu = is_q ? u : u - units_q;
            const int j = uu % half;
            const int ra = (uu / half) * head_dim + j, rb = ra + half;
            const void* w = is_q ? wq : wk;
            const float a = row_dot<DT>(w, ra, hidden, xs, lane);
            const float b = row_dot<DT>(w, rb, hidden, xs, lane);
            if (lane == 0 && k_raw) {
                float* out = is_q ? q : k_raw;
                out[ra] = a;
                out[rb] = b;
            } else if (lane == 0) {
                float* out = is_q ? q : k;
                out[ra] = a * cos_t[j] - b * sin_t[j];
                out[rb] = b * cos_t[j] + a * sin_t[j];
            }
        } else {
            const int ra = 2 * (u - units_qk);
            const float a = row_dot<DTV>(wv, ra, hidden, xs, lane);
            const float b = row_dot<DTV>(wv, ra + 1, hidden, xs, lane);
            if (lane == 0) {
                v[ra] = a;
                v[ra + 1] = b;
            }
        }
    }
}

/* Attention over positions 0 to pos, split across blocks by position
 * (flash-decoding). Block (split, kvh) takes key-value head kvh with the
 * query heads that read it (repeat_kv: query head h reads key-value head
 * h / group), and one slice of the positions: their scores, a softmax over
 * the slice alone, and the slice's weighted sum of values, unnormalized.
 * Only as many slices as the positions need at ATTENTION_MIN_SLICE each are
 * used, and the other blocks return at once. The last block of a key-value
 * head to finish combines the slices, in split order, into the softmax over
 * every position: a slice's sums are scaled by exp(its max - the overall
 * max). That is model.c's softmax, summed in another order. Dynamic shared
 * memory holds the group's queries, then the slice's scores: group *
 * (head_dim + per) floats.
 *
 * The grid is (tokens, key-value heads, ATTENTION_SPLITS): the split varies
 * slowest, so every block with a slice goes out before any without. Four
 * blocks fit a multiprocessor where, at the 128 registers the kernel takes
 * unbounded, two did; a pass over eight tokens at position 160 has 144
 * blocks with slices, and a step past about 1,000 positions 96, which then
 * ran in two rounds on the RTX 3070's 46 multiprocessors. With split_out,
 * each token's output is written as a split row, as a pass's output
 * projection reads it. */
__global__ void __launch_bounds__(THREADS, 4)
    attention_kernel(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc, float* __restrict__ att,
                     float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ part_o, unsigned int* __restrict__ done,
                     const row_t* __restrict__ rows, size_t seq_stride, int head_dim, int kv_dim, int group, float scale, int split_out,
                     int reach) {
    extern __shared__ float4 shared4[];
    __shared__ int last;
    const int split = blockIdx.z, kvh = blockIdx.y;
    /* Row blockIdx.x of a pass over several (vitna_cuda_rows) has a query, an
     * output, slices and a count of its own, and runs exactly as a step at
     * its position in its sequence would; a step is row 0 of a grid one wide. */
    const int tz = blockIdx.x;
    const int n = rows[tz].pos + 1;
    /* A row that attends to more than reach positions is a long context's
     * (attention_long_kernel), and another kernel takes it. */
    if (n > reach) return;
    const size_t n_heads = (size_t)gridDim.y * group;
    q += (size_t)tz * n_heads * head_dim;
    att += (size_t)tz * n_heads * head_dim;
    part_m += (size_t)tz * n_heads * ATTENTION_SPLITS;
    part_l += (size_t)tz * n_heads * ATTENTION_SPLITS;
    part_o += (size_t)tz * n_heads * ATTENTION_SPLITS * head_dim;
    done += (size_t)tz * gridDim.y;
    const size_t seq_at = (size_t)rows[tz].seq * seq_stride;
    /* As many slices as n needs at ATTENTION_MIN_SLICE positions each, up
     * to the grid's depth; the blocks past them have nothing to do. */
    const int splits = min((int)gridDim.z, (n + ATTENTION_MIN_SLICE - 1) / ATTENTION_MIN_SLICE);
    if (split >= splits) return;
    const int per = (n + splits - 1) / splits;
    const int t0 = split * per;
    const int len = max(0, min(n, t0 + per) - t0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int h0 = kvh * group; /* the first query head that reads this key-value head */
    const int gd = group * head_dim;
    const float* kh = kc + seq_at + (size_t)kvh * head_dim;
    const float* vh = vc + seq_at + (size_t)kvh * head_dim;
    float* qs = reinterpret_cast<float*>(shared4);
    float* s = qs + gd; /* s[h * per + t] */

    for (int i = threadIdx.x; i < gd; i += THREADS) qs[i] = q[(size_t)h0 * head_dim + i];
    __syncthreads();

    /* Scores, a warp per query head, its lanes across the positions: lane l
     * takes positions l, l + 32, ..., each a whole dot product of its own,
     * read sixteen bytes at a time. Then, in the same warp, the slice's
     * softmax left unnormalized: its max, exp(score - max) and their sum. */
    for (int h = warp; h < group; h += WARPS) {
        const float4* q4 = reinterpret_cast<const float4*>(qs + h * head_dim);
        float* sh = s + h * per;
        float mx = NEG_INF;
        for (int t = lane; t < len; t += 32) {
            const float4* k4 = reinterpret_cast<const float4*>(kh + (size_t)(t0 + t) * kv_dim);
            float d = 0.0f;
#pragma unroll 8
            for (int i = 0; i < head_dim / 4; i++) {
                const float4 kv = k4[i];
                const float4 qv = q4[i];
                d = fmaf(qv.x, kv.x, d);
                d = fmaf(qv.y, kv.y, d);
                d = fmaf(qv.z, kv.z, d);
                d = fmaf(qv.w, kv.w, d);
            }
            d *= scale;
            sh[t] = d;
            mx = fmaxf(mx, d);
        }
        mx = warp_max(mx);
        float sum = 0.0f;
        for (int t = lane; t < len; t += 32) {
            const float e = expf(sh[t] - mx);
            sh[t] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            part_m[(size_t)(h0 + h) * ATTENTION_SPLITS + split] = mx;  /* minus infinity for an empty slice */
            part_l[(size_t)(h0 + h) * ATTENTION_SPLITS + split] = sum; /* and 0 */
        }
    }
    __syncthreads();

    /* The slice's sum of exp-weighted values, thread (h, i) for dimension i
     * of head h, its loads issued sixteen positions at a time. */
    for (int hi = threadIdx.x; hi < gd; hi += THREADS) {
        const int h = hi / head_dim, i = hi % head_dim;
        const float* p = s + h * per;
        const float* vcol = vh + (size_t)t0 * kv_dim + i;
        float acc = 0.0f;
        for (int tb = 0; tb < len; tb += 16) {
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; j++) {
                if (tb + j < len) v[j] = vcol[(size_t)(tb + j) * kv_dim];
            }
#pragma unroll
            for (int j = 0; j < 16; j++) {
                if (tb + j < len) acc = fmaf(p[tb + j], v[j], acc);
            }
        }
        part_o[((size_t)(h0 + h) * ATTENTION_SPLITS + split) * head_dim + i] = acc;
    }

    /* Every block publishes its slice; the last of this key-value head's blocks to do so combines. */
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&done[kvh], 1u) == (unsigned int)splits - 1;
    __syncthreads();
    if (!last) return;
    for (int hi = threadIdx.x; hi < gd; hi += THREADS) {
        const size_t h = (size_t)h0 + hi / head_dim;
        const int i = hi % head_dim;
        /* Other blocks wrote these: read them from L2, past this SM's L1. */
        const size_t row = h * ATTENTION_SPLITS;
        float mx = NEG_INF;
        for (int k = 0; k < splits; k++) mx = fmaxf(mx, __ldcg(&part_m[row + k]));
        float sum = 0.0f, o = 0.0f;
        for (int k = 0; k < splits; k++) {
            const float w = expf(__ldcg(&part_m[row + k]) - mx); /* 0 for an empty slice */
            sum = fmaf(__ldcg(&part_l[row + k]), w, sum);
            o = fmaf(__ldcg(&part_o[(row + k) * head_dim + i]), w, o);
        }
        const size_t at = h * head_dim + i;
        att[split_out ? (size_t)split_at((int)at, (int)(n_heads * head_dim)) : at] = o / sum;
    }
    if (threadIdx.x == 0) done[kvh] = 0; /* ready for the next layer */
}

/* --- A long context (gate A10) ---
 *
 * attention_kernel holds a slice's scores in shared memory, and a pass of a
 * prompt's rows reads the whole cache again for every MULTI_MAX of them: at
 * 32K positions that is hours. A row that attends to more than g->long_from
 * positions runs in another arithmetic instead, one that rows can share the
 * cache's tiles in. Its positions go LONG_TILE at a time from position 0,
 * each tile folded into a running max, sum and weighted sum of the values
 * (long_tile_softmax, then the values in order); every LONG_CHUNK positions
 * that running state, a chunk's, starts again, and the chunks are merged
 * into the row's in order (long_merge). attention_long_kernel computes a
 * step's chunks at once, a block each, and the last block merges them;
 * attention_long_rows_kernel takes a run of a prompt's rows through every
 * tile in order, each tile staged once for all of them. Both compute a row
 * with the same operations in the same order, so its output is the same
 * bits whichever ran it. In both, a row and a head are sixteen lanes of a
 * warp: lane x scores the tile's positions 2x and 2x + 1, and keeps the
 * weighted values of dimensions 4x to 4x + 3 of every 64 (long_dim). */
#define LONG_TILE 32
#define LONG_CHUNK 256
#define LONG_FROM 1024 /* the positions a row attends to past which it takes this arithmetic */
#define LONG_BQ 64     /* the rows a block of attention_long_rows_kernel takes */
#define LONG_RUN 16    /* the fewest rows of a run that it takes; fewer go a step at a time */
static_assert(LONG_TILE == 32 && LONG_CHUNK % LONG_TILE == 0 && THREADS == 256 && LONG_BQ == 64,
              "a tile is two positions for each of sixteen lanes; 16 by 16 threads take 64 rows, four each");

/* Dimension k of a lane's head_dim / 16. */
__device__ __forceinline__ int long_dim(int lane16, int k) { return 4 * lane16 + 64 * (k >> 2) + (k & 3); }

/* A tile's softmax for one row and head, from this lane's two scores
 * (NEG_INF for a position the row does not attend to): the running max m
 * moves to take the tile's in, the running sum l is scaled by alpha =
 * exp(old max - new max) and the tile's weights added, and the lane's two
 * weights come back in p0 and p1. The sixteen lanes of the row call it
 * together, and the whole warp with them. A tile with nothing to attend to
 * leaves the state as it was, as if it were not there. */
__device__ __forceinline__ void long_tile_softmax(float s0, float s1, float& m, float& l, float& alpha, float& p0, float& p1) {
    float mt = fmaxf(s0, s1);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
    const float mn = fmaxf(m, mt);
    alpha = mn == NEG_INF ? 1.0f : expf(m - mn);
    p0 = s0 == NEG_INF ? 0.0f : expf(s0 - mn);
    p1 = s1 == NEG_INF ? 0.0f : expf(s1 - mn);
    float ts = p0 + p1;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) ts += __shfl_xor_sync(0xffffffffu, ts, off);
    l = fmaf(l, alpha, ts);
    m = mn;
}

/* A chunk's state (m, l, o) merged into the row's (M, L, O), whose max moves
 * to take the chunk's in. A chunk with nothing in it changes nothing. */
template <int ND>
__device__ __forceinline__ void long_merge(float& M, float& L, float O[ND], float m, float l, const float o[ND]) {
    const float mn = fmaxf(M, m);
    const float a = mn == NEG_INF ? 1.0f : expf(M - mn);
    const float b = mn == NEG_INF ? 0.0f : expf(m - mn);
    L = fmaf(l, b, L * a);
#pragma unroll
    for (int k = 0; k < ND; k++) O[k] = fmaf(o[k], b, O[k] * a);
    M = mn;
}

/* A step's attention, or several rows' as steps, for rows attending to more
 * than LONG_FROM positions: block (row, key-value head, chunk), sixteen
 * lanes for each query head of the group (a group of one has a second,
 * idle). Each block stages its chunk's tiles in shared memory, keeps its
 * heads' running state through them, and writes it out; the last block of
 * the row and key-value head merges the chunks in order, as
 * attention_long_rows_kernel does as it goes. part_m and part_l hold
 * [n_heads][chunks_max] a row, part_o [n_heads][chunks_max][head_dim]. */
template <int D>
__global__ void __launch_bounds__(THREADS) attention_long_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                                                 const float* __restrict__ vc, float* __restrict__ att, float* __restrict__ part_m,
                                                                 float* __restrict__ part_l, float* __restrict__ part_o,
                                                                 unsigned int* __restrict__ done, const row_t* __restrict__ rows,
                                                                 size_t seq_stride, int kv_dim, int group, int chunks_max, float scale,
                                                                 int split_out) {
    constexpr int ND = D / 16;
    constexpr int KS = D + 1; /* a tile's keys a position a row, one float apart in banks */
    __shared__ __align__(16) float ks[LONG_TILE * KS];
    __shared__ __align__(16) float vs[LONG_TILE * D];
    __shared__ __align__(16) float qs[16 * D]; /* up to sixteen query heads of a group */
    __shared__ float ps[16 * LONG_TILE];
    __shared__ int last;
    const int tz = blockIdx.x, kvh = blockIdx.y, c = blockIdx.z;
    const int n = rows[tz].pos + 1;
    const int chunks = (n + LONG_CHUNK - 1) / LONG_CHUNK;
    if (c >= chunks) return;
    const int n_heads = gridDim.y * group;
    q += (size_t)tz * n_heads * D;
    att += (size_t)tz * n_heads * D;
    part_m += (size_t)tz * n_heads * chunks_max;
    part_l += (size_t)tz * n_heads * chunks_max;
    part_o += (size_t)tz * n_heads * chunks_max * D;
    done += (size_t)tz * gridDim.y;
    const float* kh = kc + (size_t)rows[tz].seq * seq_stride + (size_t)kvh * D;
    const float* vh = vc + (size_t)rows[tz].seq * seq_stride + (size_t)kvh * D;
    const int hh = threadIdx.x >> 4, x = threadIdx.x & 15;
    const bool live = hh < group;
    const int h = kvh * group + hh;
    const int heads = blockDim.x >> 4; /* the group's heads, and an idle one to make a whole warp */

    for (int i = threadIdx.x; i < heads * D; i += blockDim.x) qs[i] = i < group * D ? q[(size_t)kvh * group * D + i] : 0.0f;

    float m = NEG_INF, l = 0.0f, o[ND];
#pragma unroll
    for (int k = 0; k < ND; k++) o[k] = 0.0f;
    const int end = min(n, (c + 1) * LONG_CHUNK);
    for (int k0 = c * LONG_CHUNK; k0 < end; k0 += LONG_TILE) {
        __syncthreads(); /* the queries are written, and the tile before has been read */
        for (int i = threadIdx.x; i < LONG_TILE * (D / 4); i += blockDim.x) {
            const int j = i / (D / 4), c4 = i % (D / 4);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = kv;
            if (k0 + j < n) {
                kv = *reinterpret_cast<const float4*>(kh + (size_t)(k0 + j) * kv_dim + 4 * c4);
                vv = *reinterpret_cast<const float4*>(vh + (size_t)(k0 + j) * kv_dim + 4 * c4);
            }
            float* kr = ks + j * KS + 4 * c4;
            kr[0] = kv.x;
            kr[1] = kv.y;
            kr[2] = kv.z;
            kr[3] = kv.w;
            *reinterpret_cast<float4*>(vs + j * D + 4 * c4) = vv;
        }
        __syncthreads();
        float s[2];
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * x + jj;
            s[jj] = NEG_INF;
            if (k0 + j < n) {
                const float* qh = qs + hh * D;
                const float* kr = ks + j * KS;
                float acc = 0.0f;
#pragma unroll 8
                for (int d = 0; d < D; d++) acc = fmaf(qh[d], kr[d], acc);
                s[jj] = acc * scale;
            }
        }
        float alpha, p0, p1;
        long_tile_softmax(s[0], s[1], m, l, alpha, p0, p1);
        ps[hh * LONG_TILE + 2 * x] = p0;
        ps[hh * LONG_TILE + 2 * x + 1] = p1;
        __syncwarp();
        const int lim = min(LONG_TILE, n - k0);
#pragma unroll
        for (int k = 0; k < ND; k++) o[k] = o[k] * alpha;
        for (int j = 0; j < LONG_TILE; j++) {
            if (j < lim) {
                const float p = ps[hh * LONG_TILE + j];
#pragma unroll
                for (int k = 0; k < ND; k++) o[k] = fmaf(p, vs[j * D + long_dim(x, k)], o[k]);
            }
        }
    }

    if (live) {
        const size_t at = (size_t)h * chunks_max + c;
        if (x == 0) {
            part_m[at] = m;
            part_l[at] = l;
        }
#pragma unroll
        for (int k = 0; k < ND; k++) part_o[at * D + long_dim(x, k)] = o[k];
    }
    /* Every block publishes its chunk; the last of this key-value head's merges. */
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&done[kvh], 1u) == (unsigned int)chunks - 1;
    __syncthreads();
    if (!last) return;
    if (live) {
        float M = NEG_INF, L = 0.0f, O[ND];
#pragma unroll
        for (int k = 0; k < ND; k++) O[k] = 0.0f;
        for (int cc = 0; cc < chunks; cc++) {
            /* Other blocks wrote these: read them from L2, past this SM's L1. */
            const size_t at = (size_t)h * chunks_max + cc;
            float oc[ND];
#pragma unroll
            for (int k = 0; k < ND; k++) oc[k] = __ldcg(&part_o[at * D + long_dim(x, k)]);
            long_merge<ND>(M, L, O, __ldcg(&part_m[at]), __ldcg(&part_l[at]), oc);
        }
#pragma unroll
        for (int k = 0; k < ND; k++) {
            const int i = h * D + long_dim(x, k);
            att[split_out ? split_at(i, n_heads * D) : i] = O[k] / L;
        }
    }
    if (threadIdx.x == 0) done[kvh] = 0; /* ready for the next layer */
}

/* The dynamic shared memory of attention_long_rows_kernel: the queries,
 * transposed, D rows of LONG_BQ + 4; a tile's keys, transposed, D rows of
 * LONG_TILE + 4; its values, LONG_TILE rows of D + 4; and its weights,
 * LONG_BQ rows of LONG_TILE + 4. */
#define LONG_ROWS_SHARED(D) \
    ((size_t)((D) * (LONG_BQ + 4) + (D) * (LONG_TILE + 4) + LONG_TILE * ((D) + 4) + LONG_BQ * (LONG_TILE + 4)) * sizeof(float))

/* A run of a prompt's rows, of one sequence at consecutive positions from
 * p_first, each attending to more than LONG_FROM positions: block (x, h)
 * takes query head h of LONG_BQ of the rows, the last first, since they
 * read the most. It goes through the positions LONG_TILE at a time,
 * staging each tile's keys (transposed) and values in shared memory once
 * for every row, and reads the next tile into registers while this one
 * computes. Thread (y, x) scores rows 4y to 4y + 3 against the tile's
 * positions 2x and 2x + 1, so the sixteen lanes that share a row hold its
 * tile as attention_long_kernel's do, and keeps those rows' weighted values
 * of the dimensions long_dim gives lane x. Each row runs exactly as
 * attention_long_kernel runs it: a tile past the row's own position leaves
 * its state as it was, and so does merging a chunk it has nothing in. */
template <int D>
__global__ void __launch_bounds__(THREADS, 1) attention_long_rows_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                                                         const float* __restrict__ vc, float* __restrict__ att, int p_first,
                                                                         int nr, int kv_dim, int q_dim, int group, float scale, int split_out) {
    constexpr int ND = D / 16, RM = LONG_BQ / 16;
    constexpr int QS = LONG_BQ + 4, KS = LONG_TILE + 4, VS = D + 4, SLOTS = LONG_TILE * (D / 4) / THREADS;
    static_assert(LONG_TILE * (D / 4) % THREADS == 0, "a tile's float4s divide among the threads");
    extern __shared__ float4 shared4[];
    float* qs = reinterpret_cast<float*>(shared4); /* [D][QS] */
    float* ks = qs + D * QS;                       /* [D][KS] */
    float* vs = ks + D * KS;                       /* [LONG_TILE][VS] */
    float* ps = vs + LONG_TILE * VS;               /* [LONG_BQ][KS] */
    const int h = blockIdx.y, kvh = h / group;
    const int t0 = (gridDim.x - 1 - blockIdx.x) * LONG_BQ; /* the block's first row in the run */
    const int rows = min(LONG_BQ, nr - t0);
    const int tid = threadIdx.x, y = tid >> 4, x = tid & 15;
    const int r0 = y * RM;
    const int end = p_first + t0 + rows; /* the positions the block reads: 0 to end - 1 */
    int n[RM];                           /* the positions each of the thread's rows attends to, 0 past the run */
#pragma unroll
    for (int i = 0; i < RM; i++) n[i] = r0 + i < rows ? p_first + t0 + r0 + i + 1 : 0;

    float4 kr[SLOTS], vr[SLOTS];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int u = 0; u < SLOTS; u++) {
            const int i = tid + u * THREADS;
            const int j = i / (D / 4), c4 = i % (D / 4);
            kr[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            vr[u] = kr[u];
            if (k0 + j < end) {
                const size_t src = (size_t)(k0 + j) * kv_dim + (size_t)kvh * D + 4 * c4;
                kr[u] = *reinterpret_cast<const float4*>(kc + src);
                vr[u] = *reinterpret_cast<const float4*>(vc + src);
            }
        }
    };
    fetch(0); /* the first tile, read while the queries are staged */

    for (int i = tid; i < LONG_BQ * (D / 4); i += THREADS) {
        const int r = i / (D / 4), c4 = i % (D / 4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < rows) v = *reinterpret_cast<const float4*>(q + (size_t)(t0 + r) * q_dim + (size_t)h * D + 4 * c4);
        qs[(4 * c4) * QS + r] = v.x;
        qs[(4 * c4 + 1) * QS + r] = v.y;
        qs[(4 * c4 + 2) * QS + r] = v.z;
        qs[(4 * c4 + 3) * QS + r] = v.w;
    }

    float m[RM], l[RM], o[RM][ND], M[RM], L[RM], O[RM][ND];
#pragma unroll
    for (int i = 0; i < RM; i++) {
        m[i] = M[i] = NEG_INF;
        l[i] = L[i] = 0.0f;
#pragma unroll
        for (int k = 0; k < ND; k++) o[i][k] = O[i][k] = 0.0f;
    }
    for (int k0 = 0; k0 < end; k0 += LONG_TILE) {
        __syncthreads(); /* the tile before has been read, and the queries written */
#pragma unroll
        for (int u = 0; u < SLOTS; u++) {
            const int i = tid + u * THREADS;
            const int j = i / (D / 4), c4 = i % (D / 4);
            ks[(4 * c4) * KS + j] = kr[u].x;
            ks[(4 * c4 + 1) * KS + j] = kr[u].y;
            ks[(4 * c4 + 2) * KS + j] = kr[u].z;
            ks[(4 * c4 + 3) * KS + j] = kr[u].w;
            *reinterpret_cast<float4*>(vs + j * VS + 4 * c4) = vr[u];
        }
        __syncthreads();
        if (k0 + LONG_TILE < end) fetch(k0 + LONG_TILE); /* the next tile, in flight while this one computes */

        float s[RM][2];
#pragma unroll
        for (int i = 0; i < RM; i++) s[i][0] = s[i][1] = 0.0f;
#pragma unroll 8
        for (int d = 0; d < D; d++) {
            const float2 b = *reinterpret_cast<const float2*>(ks + d * KS + 2 * x);
            const float4 a = *reinterpret_cast<const float4*>(qs + d * QS + r0);
            const float av[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
            for (int i = 0; i < RM; i++) {
                s[i][0] = fmaf(av[i], b.x, s[i][0]);
                s[i][1] = fmaf(av[i], b.y, s[i][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < RM; i++) {
            float sc[2];
#pragma unroll
            for (int jj = 0; jj < 2; jj++) sc[jj] = k0 + 2 * x + jj < n[i] ? s[i][jj] * scale : NEG_INF;
            float alpha, p0, p1;
            long_tile_softmax(sc[0], sc[1], m[i], l[i], alpha, p0, p1);
            ps[(r0 + i) * KS + 2 * x] = p0;
            ps[(r0 + i) * KS + 2 * x + 1] = p1;
#pragma unroll
            for (int k = 0; k < ND; k++) o[i][k] = o[i][k] * alpha;
        }
        __syncwarp(); /* a row's weights are its own sixteen lanes' */
        int lim[RM];
#pragma unroll
        for (int i = 0; i < RM; i++) lim[i] = n[i] - k0;
        for (int j = 0; j < LONG_TILE; j++) {
            float v[ND];
#pragma unroll
            for (int k4 = 0; k4 < ND; k4 += 4) {
                const float4 w = *reinterpret_cast<const float4*>(vs + j * VS + long_dim(x, k4));
                v[k4] = w.x;
                v[k4 + 1] = w.y;
                v[k4 + 2] = w.z;
                v[k4 + 3] = w.w;
            }
#pragma unroll
            for (int i = 0; i < RM; i++) {
                if (j < lim[i]) {
                    const float p = ps[(r0 + i) * KS + j];
#pragma unroll
                    for (int k = 0; k < ND; k++) o[i][k] = fmaf(p, v[k], o[i][k]);
                }
            }
        }
        /* The end of a chunk, or of the positions: each row's chunk merges into it, and the next starts empty. */
        if ((k0 + LONG_TILE) % LONG_CHUNK == 0 || k0 + LONG_TILE >= end) {
#pragma unroll
            for (int i = 0; i < RM; i++) {
                long_merge<ND>(M[i], L[i], O[i], m[i], l[i], o[i]);
                m[i] = NEG_INF;
                l[i] = 0.0f;
#pragma unroll
                for (int k = 0; k < ND; k++) o[i][k] = 0.0f;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RM; i++) {
        if (r0 + i < rows) {
            float* out = att + (size_t)(t0 + r0 + i) * q_dim;
#pragma unroll
            for (int k = 0; k < ND; k++) {
                const int at = h * D + long_dim(x, k);
                out[split_out ? split_at(at, q_dim) : at] = O[i][k] / L[i];
            }
        }
    }
}

/* y += W x, a warp per row: the output and down projections, added to the residual. */
template <vitna_dtype_t DT>
__global__ void matvec_add_kernel(const void* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < rows; r += gridDim.x * WARPS) {
        const float s = row_dot<DT>(w, r, cols, x, lane);
        if (lane == 0) y[r] = y[r] + s;
    }
}

/* RMSNorm, then the gate and up projections of one layer. A warp computes
 * row r of both and writes silu(gate) * up, with silu(g) = g / (1 + exp(-g)),
 * as ops.c's vitna_silu_mul. */
template <vitna_dtype_t DT>
__global__ void mlp_in_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                              const void* __restrict__ wg, const void* __restrict__ wu, float* __restrict__ act,
                              int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < intermediate; r += gridDim.x * WARPS) {
        const float g = row_dot<DT>(wg, r, hidden, xs, lane);
        const float u = row_dot<DT>(wu, r, hidden, xs, lane);
        if (lane == 0) act[r] = (g / (1.0f + expf(-g))) * u;
    }
}

/* The final RMSNorm and the output projection: logits = W rmsnorm(x). */
template <vitna_dtype_t DT>
__global__ void head_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                            const void* __restrict__ w, float* __restrict__ logits, int hidden, int vocab) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < vocab; r += gridDim.x * WARPS) {
        const float s = row_dot<DT>(w, r, hidden, xs, lane);
        if (lane == 0) logits[r] = s;
    }
}

/* --- A mixture of experts (vitna_cuda_moe_route and vitna_cuda_moe_experts) --- */

/* QK-norm, then the rotary embedding: OLMoE normalizes the query projection
 * with an RMSNorm over all of its values at once, across the heads, and the
 * key projection the same way, as model.c does, then rotates each head as
 * attn_in_kernel would have. Block 0 takes the queries, in place; block 1
 * the keys, from k_raw into the position's slot in the cache. blockIdx.y is
 * the row, of q and k_raw's rows and of rows: 0 for a step. */
__global__ void qk_norm_rope_kernel(float* __restrict__ q, const float* __restrict__ k_raw, float* __restrict__ kc,
                                    const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
                                    const float* __restrict__ cos_all, const float* __restrict__ sin_all, const row_t* __restrict__ rows,
                                    size_t seq_stride, int n_heads, int n_kv_heads, int head_dim) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* vs = reinterpret_cast<float*>(shared4);
    const int t = blockIdx.y;
    q += (size_t)t * n_heads * head_dim;
    k_raw += (size_t)t * n_kv_heads * head_dim;
    const bool keys = blockIdx.x == 1;
    const int n = (keys ? n_kv_heads : n_heads) * head_dim;
    norm_to_shared(keys ? k_raw : q, keys ? k_norm : q_norm, vs, n, eps, red);
    const int half = head_dim / 2;
    const size_t pos = (size_t)rows[t].pos;
    const float* cos_t = cos_all + pos * half;
    const float* sin_t = sin_all + pos * half;
    float* out = keys ? kc + (size_t)rows[t].seq * seq_stride + pos * n : q;
    for (int u = threadIdx.x; u < n / 2; u += THREADS) {
        const int j = u % half;
        const int ra = (u / half) * head_dim + j, rb = ra + half;
        const float a = vs[ra], b = vs[rb];
        out[ra] = a * cos_t[j] - b * sin_t[j];
        out[rb] = b * cos_t[j] + a * sin_t[j];
    }
}

/* The same for Qwen3, whose QK-norm normalizes each head alone, every head
 * of the queries with the same head_dim weights and every head of the keys
 * with theirs, as Qwen3MoeAttention normalizes q and k viewed as
 * [heads][head_dim], as model.c does: a block a head. Block b < n_heads
 * takes query head b, in place; the rest key head b - n_heads, from k_raw
 * into the position's slot in the cache. Each head is rotated as
 * qk_norm_rope_kernel rotates it. blockIdx.y is the row. */
__global__ void qk_head_norm_rope_kernel(float* __restrict__ q, const float* __restrict__ k_raw, float* __restrict__ kc,
                                         const float* __restrict__ q_norm, const float* __restrict__ k_norm, float eps,
                                         const float* __restrict__ cos_all, const float* __restrict__ sin_all, const row_t* __restrict__ rows,
                                         size_t seq_stride, int n_heads, int n_kv_heads, int head_dim) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* vs = reinterpret_cast<float*>(shared4);
    const int t = blockIdx.y;
    const bool keys = (int)blockIdx.x >= n_heads;
    const int h = keys ? (int)blockIdx.x - n_heads : (int)blockIdx.x;
    const float* src = keys ? k_raw + ((size_t)t * n_kv_heads + h) * head_dim : q + ((size_t)t * n_heads + h) * head_dim;
    norm_to_shared(src, keys ? k_norm : q_norm, vs, head_dim, eps, red);
    const int half = head_dim / 2;
    const size_t pos = (size_t)rows[t].pos;
    const float* cos_t = cos_all + pos * half;
    const float* sin_t = sin_all + pos * half;
    float* out = keys ? kc + (size_t)rows[t].seq * seq_stride + pos * ((size_t)n_kv_heads * head_dim) + (size_t)h * head_dim
                      : q + ((size_t)t * n_heads + h) * head_dim;
    for (int j = threadIdx.x; j < half; j += THREADS) {
        const float a = vs[j], b = vs[j + half];
        out[j] = a * cos_t[j] - b * sin_t[j];
        out[j + half] = b * cos_t[j] + a * sin_t[j];
    }
}

/* RMSNorm with the layer's MLP norm, then its router: a logit for every
 * expert, into out. The blocks with blockIdx.y 1 do the same with the next
 * layer's norm and router, on the same residual, into out + n_experts: the
 * guess of the CPU path's lookahead. */
template <vitna_dtype_t DT>
__global__ void router_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, const void* __restrict__ w,
                              const float* __restrict__ next_norm_w, const void* __restrict__ next_w, float eps, float* __restrict__ out,
                              int hidden, int n_experts) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    const bool next = blockIdx.y == 1;
    norm_to_shared(x, next ? next_norm_w : norm_w, xs, hidden, eps, red);
    const void* router = next ? next_w : w;
    float* o = out + (next ? n_experts : 0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < n_experts; r += gridDim.x * WARPS) {
        const float s = row_dot<DT>(router, r, hidden, xs, lane);
        if (lane == 0) o[r] = s;
    }
}

/* RMSNorm with the layer's MLP norm, then the gate and up projections of
 * each expert, as mlp_in_kernel computes a dense layer's: unit u is row
 * u % intermediate of expert u / intermediate, and silu(gate) * up goes to
 * act[u]. */
template <vitna_dtype_t DT>
__global__ void experts_in_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps, experts_t e,
                                  float* __restrict__ act, int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int units = e.k * intermediate;
    for (int u = blockIdx.x * WARPS + warp; u < units; u += gridDim.x * WARPS) {
        const int k = u / intermediate, r = u % intermediate;
        const float g = row_dot<DT>(e.gate[k], r, hidden, xs, lane);
        const float v = row_dot<DT>(e.up[k], r, hidden, xs, lane);
        if (lane == 0) act[u] = expert_act(g, v);
    }
}

/* The experts' down projections, added to the residual: a warp takes row r
 * of every expert, and its output there is each expert's, multiplied by the
 * expert's weight and rounded, added to the sum so far and rounded, from
 * zero, expert after expert in the order given; then the sum is added to
 * the residual. That is transformers' eager experts, which scale each
 * expert's output and index_add_ it in order of expert, then the decoder
 * layer's residual add; model.c's mixture_of_experts adds the same way. The
 * activations of every expert are read into shared memory first. */
template <vitna_dtype_t DT>
__global__ void experts_down_kernel(const float* __restrict__ act, experts_t e, float* __restrict__ x, int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    float* as = reinterpret_cast<float*>(shared4);
    const int n4 = e.k * intermediate / 4;
    for (int i = threadIdx.x; i < n4; i += THREADS) shared4[i] = reinterpret_cast<const float4*>(act)[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < hidden; r += gridDim.x * WARPS) {
        float sum = 0.0f;
        for (int k = 0; k < e.k; k++) {
            const float y = row_dot<DT>(e.down[k], r, intermediate, as + (size_t)k * intermediate, lane);
            sum = __fadd_rn(sum, __fmul_rn(y, e.weight[k]));
        }
        if (lane == 0) x[r] = x[r] + sum;
    }
}

/* The experts' down projections as experts_down_kernel computes them, each
 * expert's output kept apart rather than weighted and added: y holds k rows
 * of hidden, row j expert j's. The sum experts_down_kernel would form from
 * them, in the same order, is its own, bit for bit (gate A8, where some of
 * the outputs come from the CPU). */
template <vitna_dtype_t DT>
__global__ void experts_parts_kernel(const float* __restrict__ act, experts_t e, float* __restrict__ y, int hidden, int intermediate) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int u = blockIdx.x * WARPS + warp; u < e.k * hidden; u += gridDim.x * WARPS) {
        const int k = u / hidden, r = u % hidden;
        const float s = row_dot<DT>(e.down[k], r, intermediate, act + (size_t)k * intermediate, lane);
        if (lane == 0) y[u] = s;
    }
}

/* RMSNorm of x into xs in global memory, by one block, as norm_to_shared
 * computes it for every kernel that normalizes a token. */
__global__ void norm_out_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, float* __restrict__ xs, int n) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* s = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, w, s, n, eps, red);
    for (int i = threadIdx.x; i < n; i += THREADS) xs[i] = s[i];
}

/* The experts a step ran, on the device and on the CPU, mixed: output i, in
 * the order the experts are added, is row at[i] of y, weighted by weight[i]. */
typedef struct {
    int at[EXPERTS_MAX];
    float weight[EXPERTS_MAX];
    int k;
} mix_t;

/* The outputs in y, each multiplied by its weight and rounded, added to the
 * sum so far and rounded, from zero, in the order given, and the sum added
 * to the residual: what experts_down_kernel does with the outputs it
 * computes itself, so the residual is the bits it would be (gate A8). */
__global__ void experts_mix_kernel(const float* __restrict__ y, mix_t m, float* __restrict__ x, int hidden) {
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < hidden; r += gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int i = 0; i < m.k; i++) sum = __fadd_rn(sum, __fmul_rn(y[(size_t)m.at[i] * hidden + r], m.weight[i]));
        x[r] = x[r] + sum;
    }
}

/* --- Static-resident MoE decode kernels (zero host-sync, CUDA-graph capturable) --- */

/* Exact-activation MLP gate + up + SiLU (using expert_act / vitna_exp_dev) for
 * dense layers and shared experts inside MoE models, matching multi-row bit for bit. */
template <vitna_dtype_t DT>
__global__ void mlp_in_exact_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                    const void* __restrict__ wg, const void* __restrict__ wu, float* __restrict__ act,
                                    int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < intermediate; r += gridDim.x * WARPS) {
        const float g = row_dot<DT>(wg, r, hidden, xs, lane);
        const float u = row_dot<DT>(wu, r, hidden, xs, lane);
        if (lane == 0) act[r] = expert_act(g, u);
    }
}

/* Single-token shared_expert_gate scalar: out[0] = sigmoid(dot(w_gate[0], rmsnorm(x))). */
template <vitna_dtype_t DT>
__global__ void shared_gate_scalar_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                          const void* __restrict__ wg, float* __restrict__ out_scale, int hidden) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (warp == 0) {
        const float dot = row_dot<DT>(wg, 0, hidden, xs, lane);
        if (lane == 0) out_scale[0] = __fdiv_rn(1.0f, __fadd_rn(1.0f, vitna_exp_dev(-dot)));
    }
}

/* y[r] += (scale_ptr ? *scale_ptr : 1.0f) * dot(w[r], x), matching matvec_add_kernel. */
template <vitna_dtype_t DT>
__global__ void matvec_add_scaled_kernel(const void* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                                         const float* __restrict__ scale_ptr, int rows, int cols) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float sc = scale_ptr ? scale_ptr[0] : 1.0f;
    for (int r = blockIdx.x * WARPS + warp; r < rows; r += gridDim.x * WARPS) {
        const float s = row_dot<DT>(w, r, cols, x, lane);
        if (lane == 0) y[r] = __fadd_rn(y[r], scale_ptr ? __fmul_rn(s, sc) : s);
    }
}

/* On-device top-k + exact softmax or sigmoid routing matching model.c's route()
 * and exact.c's vitna_route_softmax_exact / vitna_route_sigmoid_exact bit for bit. */
__global__ void moe_route_select_kernel(const float* __restrict__ logits, const float* __restrict__ router_bias,
                                        int32_t* __restrict__ out_ids, float* __restrict__ out_w, int E, int K,
                                        int renormalize, int sigmoid_routing, float scaling_factor) {
    __shared__ float s_prob[THREADS];
    __shared__ float s_sel[THREADS];
    __shared__ float s_red[WARPS];
    const int tid = (int)threadIdx.x;
    if (E <= THREADS) {
        const float lv = tid < E ? logits[tid] : NEG_INF;
        if (sigmoid_routing) {
            if (tid < E) {
                const float p = __fdiv_rn(1.0f, __fadd_rn(1.0f, vitna_exp_dev(-lv)));
                s_prob[tid] = p;
                s_sel[tid] = router_bias ? __fadd_rn(p, router_bias[tid]) : p;
            }
        } else {
            const float mx = block_max(lv, s_red);
            if (tid < E) {
                s_prob[tid] = vitna_exp_dev(__fsub_rn(lv, mx));
                s_sel[tid] = lv;
            }
        }
        __syncthreads();
        if (tid != 0) return;

        unsigned int taken[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        int32_t order[EXPERTS_MAX];
        for (int i = 0; i < K; i++) {
            int32_t best = -1;
            float best_v = NEG_INF;
            for (int e = 0; e < E; e++) {
                if (taken[e >> 5] & (1u << (e & 31))) continue;
                const float v = s_sel[e];
                if (best < 0 || v > best_v) {
                    best = e;
                    best_v = v;
                }
            }
            order[i] = best;
            taken[best >> 5] |= (1u << (best & 31));
        }
        for (int i = 1; i < K; i++) {
            const int32_t v = order[i];
            int j = i;
            for (; j > 0 && order[j - 1] > v; j--) order[j] = order[j - 1];
            order[j] = v;
        }
        float w[EXPERTS_MAX];
        if (sigmoid_routing) {
            for (int k = 0; k < K; k++) w[k] = s_prob[order[k]];
        } else {
            float sum = 0.0f;
            for (int e = 0; e < E; e++) sum = __fadd_rn(sum, s_prob[e]);
            for (int k = 0; k < K; k++) w[k] = __fdiv_rn(s_prob[order[k]], sum);
        }
        if (renormalize) {
            float share[EXPERTS_MAX];
            for (int k = 0; k < K; k++) share[k] = w[k];
            for (int i = 1; i < K; i++) {
                const float s = share[i];
                int j = i;
                for (; j > 0 && share[j - 1] < s; j--) share[j] = share[j - 1];
                share[j] = s;
            }
            float total = 0.0f;
            for (int k = 0; k < K; k++) total = __fadd_rn(total, share[k]);
            if (total > 0.0f) {
                for (int k = 0; k < K; k++) w[k] = __fdiv_rn(w[k], total);
            }
        }
        if (scaling_factor != 1.0f) {
            for (int k = 0; k < K; k++) w[k] = __fmul_rn(w[k], scaling_factor);
        }
        for (int k = 0; k < K; k++) {
            out_ids[k] = order[k];
            out_w[k] = w[k];
        }
        return;
    }

    if (tid != 0) return;
    int32_t order[EXPERTS_MAX];
    for (int i = 0; i < K; i++) {
        int32_t best = -1;
        float best_v = NEG_INF;
        for (int e = 0; e < E; e++) {
            bool is_taken = false;
            for (int j = 0; j < i && !is_taken; j++) is_taken = (order[j] == e);
            if (is_taken) continue;
            float v = logits[e];
            if (sigmoid_routing) {
                const float p = __fdiv_rn(1.0f, __fadd_rn(1.0f, vitna_exp_dev(-v)));
                v = router_bias ? __fadd_rn(p, router_bias[e]) : p;
            }
            if (best < 0 || v > best_v) {
                best = e;
                best_v = v;
            }
        }
        order[i] = best;
    }
    for (int i = 1; i < K; i++) {
        const int32_t v = order[i];
        int j = i;
        for (; j > 0 && order[j - 1] > v; j--) order[j] = order[j - 1];
        order[j] = v;
    }
    float w[EXPERTS_MAX];
    if (sigmoid_routing) {
        for (int k = 0; k < K; k++) w[k] = __fdiv_rn(1.0f, __fadd_rn(1.0f, vitna_exp_dev(-logits[order[k]])));
    } else {
        float mx = logits[0];
        for (int e = 1; e < E; e++) if (logits[e] > mx) mx = logits[e];
        float sum = 0.0f;
        for (int e = 0; e < E; e++) sum = __fadd_rn(sum, vitna_exp_dev(__fsub_rn(logits[e], mx)));
        for (int k = 0; k < K; k++) w[k] = __fdiv_rn(vitna_exp_dev(__fsub_rn(logits[order[k]], mx)), sum);
    }
    if (renormalize) {
        float share[EXPERTS_MAX];
        for (int k = 0; k < K; k++) share[k] = w[k];
        for (int i = 1; i < K; i++) {
            const float s = share[i];
            int j = i;
            for (; j > 0 && share[j - 1] < s; j--) share[j] = share[j - 1];
            share[j] = s;
        }
        float total = 0.0f;
        for (int k = 0; k < K; k++) total = __fadd_rn(total, share[k]);
        if (total > 0.0f) {
            for (int k = 0; k < K; k++) w[k] = __fdiv_rn(w[k], total);
        }
    }
    if (scaling_factor != 1.0f) {
        for (int k = 0; k < K; k++) w[k] = __fmul_rn(w[k], scaling_factor);
    }
    for (int k = 0; k < K; k++) {
        out_ids[k] = order[k];
        out_w[k] = w[k];
    }
}

/* Exact static-resident gate + up + SiLU: bit-for-bit identical to experts_in_kernel. */
template <vitna_dtype_t DT>
__global__ void experts_in_static_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                         const unsigned char* __restrict__ layer_base, size_t expert_stride, size_t off_up,
                                         const int32_t* __restrict__ sel_ids, int k_used, float* __restrict__ act,
                                         int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    __shared__ int32_t s_ids[EXPERTS_MAX];
    float* xs = reinterpret_cast<float*>(shared4);
    if ((int)threadIdx.x < k_used) s_ids[threadIdx.x] = sel_ids[threadIdx.x];
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int units = k_used * intermediate;
    for (int u = blockIdx.x * WARPS + warp; u < units; u += gridDim.x * WARPS) {
        const int k = u / intermediate, r = u % intermediate;
        const unsigned char* base = layer_base + (size_t)s_ids[k] * expert_stride;
        const float g = row_dot<DT>(base, r, hidden, xs, lane);
        const float v = row_dot<DT>(base + off_up, r, hidden, xs, lane);
        if (lane == 0) act[u] = expert_act(g, v);
    }
}

/* Exact static-resident down projection + weighted sum into residual: bit-for-bit
 * identical to experts_down_kernel, staging one expert's activation (intermediate
 * floats, 4 KB for OLMoE vs 32 KB in experts_down_kernel) into shared memory at
 * a time for full SM occupancy without L1 cache thrashing. */
template <vitna_dtype_t DT>
__global__ void experts_down_static_kernel(const float* __restrict__ act, const unsigned char* __restrict__ layer_base,
                                           size_t expert_stride, size_t off_down, const int32_t* __restrict__ sel_ids,
                                           const float* __restrict__ sel_w, int k_used, float* __restrict__ x,
                                           int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ int32_t s_ids[EXPERTS_MAX];
    __shared__ float s_w[EXPERTS_MAX];
    float* as = reinterpret_cast<float*>(shared4);
    if ((int)threadIdx.x < k_used) {
        s_ids[threadIdx.x] = sel_ids[threadIdx.x];
        s_w[threadIdx.x] = sel_w[threadIdx.x];
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n4 = intermediate / 4;
    for (int r_base = blockIdx.x * WARPS; r_base < hidden; r_base += gridDim.x * WARPS) {
        const int r = r_base + warp;
        float sum = 0.0f;
        for (int k = 0; k < k_used; k++) {
            __syncthreads();
            const float4* src = reinterpret_cast<const float4*>(act + (size_t)k * intermediate);
            for (int i = threadIdx.x; i < n4; i += THREADS) shared4[i] = src[i];
            __syncthreads();
            if (r < hidden) {
                const void* down = layer_base + (size_t)s_ids[k] * expert_stride + off_down;
                const float y = row_dot<DT>(down, r, intermediate, as, lane);
                sum = __fadd_rn(sum, __fmul_rn(y, s_w[k]));
            }
        }
        if (r < hidden && lane == 0) x[r] = x[r] + sum;
    }
}

/* --precision fast static-resident gate + up + SiLU (FP32 fallback for non-dp4a dtypes). */
template <vitna_dtype_t DT>
__global__ void experts_in_static_fast_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                              const unsigned char* __restrict__ layer_base, size_t expert_stride, size_t off_up,
                                              const int32_t* __restrict__ sel_ids, int k_used, float* __restrict__ act,
                                              int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    __shared__ int32_t s_ids[EXPERTS_MAX];
    float* xs = reinterpret_cast<float*>(shared4);
    if ((int)threadIdx.x < k_used) s_ids[threadIdx.x] = sel_ids[threadIdx.x];
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int units = k_used * intermediate;
    for (int u = blockIdx.x * WARPS + warp; u < units; u += gridDim.x * WARPS) {
        const int k = u / intermediate, r = u % intermediate;
        const unsigned char* base = layer_base + (size_t)s_ids[k] * expert_stride;
        float g, v;
        row_dot_fast_dual<DT>(base, base + off_up, r, hidden, xs, lane, &g, &v);
        if (lane == 0) act[u] = __fdividef(g, 1.0f + __expf(-g)) * v;
    }
}

/* --precision fast static-resident down projection (FP32 fallback for non-dp4a dtypes). */
template <vitna_dtype_t DT>
__global__ void experts_down_static_fast_kernel(const float* __restrict__ act, const unsigned char* __restrict__ layer_base,
                                                size_t expert_stride, size_t off_down, const int32_t* __restrict__ sel_ids,
                                                const float* __restrict__ sel_w, int k_used, float* __restrict__ x,
                                                int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ int32_t s_ids[EXPERTS_MAX];
    __shared__ float s_w[EXPERTS_MAX];
    float* as = reinterpret_cast<float*>(shared4);
    if ((int)threadIdx.x < k_used) {
        s_ids[threadIdx.x] = sel_ids[threadIdx.x];
        s_w[threadIdx.x] = sel_w[threadIdx.x];
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n4 = intermediate / 4;
    for (int r_base = blockIdx.x * WARPS; r_base < hidden; r_base += gridDim.x * WARPS) {
        const int r = r_base + warp;
        float sum = 0.0f;
        for (int k = 0; k < k_used; k++) {
            __syncthreads();
            const float4* src = reinterpret_cast<const float4*>(act + (size_t)k * intermediate);
            for (int i = threadIdx.x; i < n4; i += THREADS) shared4[i] = src[i];
            __syncthreads();
            if (r < hidden) {
                const void* down = layer_base + (size_t)s_ids[k] * expert_stride + off_down;
                const float y = row_dot_fast<DT>(down, r, intermediate, as, lane);
                sum = fmaf(y, s_w[k], sum);
            }
        }
        if (r < hidden && lane == 0) x[r] = x[r] + sum;
    }
}

/* --precision fast matvec_add and head kernels (FP32 fallback for non-dp4a dtypes). */
template <vitna_dtype_t DT>
__global__ void matvec_add_fast_kernel(const void* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < rows; r += gridDim.x * WARPS) {
        const float s = row_dot_fast<DT>(w, r, cols, x, lane);
        if (lane == 0) y[r] = y[r] + s;
    }
}

template <vitna_dtype_t DT>
__global__ void head_fast_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                 const void* __restrict__ w, float* __restrict__ logits, int hidden, int vocab) {
    extern __shared__ float4 shared4[];
    __shared__ float red[WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_to_shared(x, norm_w, xs, hidden, eps, red);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = blockIdx.x * WARPS + warp; r < vocab; r += gridDim.x * WARPS) {
        const float s = row_dot_fast<DT>(w, r, hidden, xs, lane);
        if (lane == 0) logits[r] = s;
    }
}

/* --precision fast Q8_1 pre-quantization kernels (1 launch per activation vector,
 * staying hot in L2 cache so matvec blocks skip redundant RMSNorm and quantization). */
__global__ void norm_to_q8_1_global_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, int n, float eps,
                                           unsigned char* __restrict__ dst_q8) {
    __shared__ float red[WARPS];
    int32_t* xq;
    float *dx, *sx;
    q8_1_ptrs_bytes(dst_q8, n, &xq, &dx, &sx);
    norm_to_q8_1_shared(x, norm_w, n, eps, red, xq, dx, sx);
}

__global__ void vec_to_q8_1_global_kernel(const float* __restrict__ x, int n, unsigned char* __restrict__ dst_q8) {
    int32_t* xq;
    float *dx, *sx;
    q8_1_ptrs_bytes(dst_q8, n, &xq, &dx, &sx);
    vec_to_q8_1_shared(x, n, xq, dx, sx);
}

__global__ void vec_to_q8_1_batch_kernel(const float* __restrict__ act, int n, unsigned char* __restrict__ dst_q8, size_t q8_stride) {
    const int k = (int)blockIdx.x;
    int32_t* xq;
    float *dx, *sx;
    q8_1_ptrs_bytes(dst_q8 + (size_t)k * q8_stride, n, &xq, &dx, &sx);
    vec_to_q8_1_shared(act + (size_t)k * n, n, xq, dx, sx);
}

/* --precision fast Q8_1 x quantized hardware dp4a kernels for static-resident decode. */
template <vitna_dtype_t DT, vitna_dtype_t DTV>
__global__ void attn_in_dp4a_kernel(const unsigned char* __restrict__ src_q8, int q8_n4,
                                    const void* __restrict__ wq, const void* __restrict__ wk, const void* __restrict__ wv,
                                    float* __restrict__ q, float* __restrict__ kc, float* __restrict__ vc,
                                    const float* __restrict__ cos_all, const float* __restrict__ sin_all,
                                    const row_t* __restrict__ rows, size_t seq_stride, int hidden, int n_heads, int n_kv_heads, int head_dim,
                                    float* __restrict__ k_raw) {
    extern __shared__ float4 shared4[];
    const float4* src4 = reinterpret_cast<const float4*>(src_q8);
    for (int i = threadIdx.x; i < q8_n4; i += THREADS) shared4[i] = src4[i];
    __syncthreads();
    int32_t* xq;
    float *dx, *sx;
    q8_1_ptrs(shared4, hidden, &xq, &dx, &sx);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int half = head_dim / 2;
    const int kv_dim = n_kv_heads * head_dim;
    const size_t pos = (size_t)rows[0].pos;
    const float* cos_t = cos_all + pos * half;
    const float* sin_t = sin_all + pos * half;
    float* k = kc + (size_t)rows[0].seq * seq_stride + pos * kv_dim;
    float* v = vc + (size_t)rows[0].seq * seq_stride + pos * kv_dim;
    const int units_q = n_heads * half, units_qk = units_q + n_kv_heads * half;
    const int units = units_qk + kv_dim / 2;
    for (int u = blockIdx.x * WARPS + warp; u < units; u += gridDim.x * WARPS) {
        if (u < units_qk) {
            const bool is_q = u < units_q;
            const int uu = is_q ? u : u - units_q;
            const int j = uu % half;
            const int ra = (uu / half) * head_dim + j, rb = ra + half;
            const void* w = is_q ? wq : wk;
            float a, b;
            row_dot_dp4a_pair<DT>(w, ra, rb, hidden, xq, dx, sx, lane, &a, &b);
            if (lane == 0 && k_raw) {
                float* out = is_q ? q : k_raw;
                out[ra] = a;
                out[rb] = b;
            } else if (lane == 0) {
                float* out = is_q ? q : k;
                out[ra] = a * cos_t[j] - b * sin_t[j];
                out[rb] = b * cos_t[j] + a * sin_t[j];
            }
        } else {
            const int ra = 2 * (u - units_qk);
            float a, b;
            row_dot_dp4a_pair<DTV>(wv, ra, ra + 1, hidden, xq, dx, sx, lane, &a, &b);
            if (lane == 0) {
                v[ra] = a;
                v[ra + 1] = b;
            }
        }
    }
}

template <vitna_dtype_t DT>
__global__ void matvec_add_dp4a_kernel(const void* __restrict__ w, const unsigned char* __restrict__ src_q8, int q8_n4,
                                       float* __restrict__ y, int rows, int cols) {
    extern __shared__ float4 shared4[];
    const float4* src4 = reinterpret_cast<const float4*>(src_q8);
    for (int i = threadIdx.x; i < q8_n4; i += THREADS) shared4[i] = src4[i];
    __syncthreads();
    int32_t* xq;
    float *dx, *sx;
    q8_1_ptrs(shared4, cols, &xq, &dx, &sx);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pairs = (rows + 1) / 2;
    for (int u = blockIdx.x * WARPS + warp; u < pairs; u += gridDim.x * WARPS) {
        const int r0 = 2 * u, r1 = r0 + 1;
        if (r1 < rows) {
            float s0, s1;
            row_dot_dp4a_pair<DT>(w, r0, r1, cols, xq, dx, sx, lane, &s0, &s1);
            if (lane == 0) {
                y[r0] = y[r0] + s0;
                y[r1] = y[r1] + s1;
            }
        } else {
            const float s0 = row_dot_dp4a<DT>(w, r0, cols, xq, dx, sx, lane);
            if (lane == 0) y[r0] = y[r0] + s0;
        }
    }
}

template <vitna_dtype_t DT>
__global__ void experts_in_static_dp4a_kernel(const unsigned char* __restrict__ src_q8, int q8_n4,
                                              const unsigned char* __restrict__ layer_base, size_t expert_stride, size_t off_up,
                                              const int32_t* __restrict__ sel_ids, int k_used, float* __restrict__ act,
                                              int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ int32_t s_ids[EXPERTS_MAX];
    const float4* src4 = reinterpret_cast<const float4*>(src_q8);
    for (int i = threadIdx.x; i < q8_n4; i += THREADS) shared4[i] = src4[i];
    if ((int)threadIdx.x < k_used) s_ids[threadIdx.x] = sel_ids[threadIdx.x];
    __syncthreads();
    int32_t* xq;
    float *dx, *sx;
    q8_1_ptrs(shared4, hidden, &xq, &dx, &sx);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int units = k_used * intermediate;
    for (int u = blockIdx.x * WARPS + warp; u < units; u += gridDim.x * WARPS) {
        const int k = u / intermediate, r = u % intermediate;
        const unsigned char* base = layer_base + (size_t)s_ids[k] * expert_stride;
        float g, v;
        row_dot_dp4a_dual<DT>(base, base + off_up, r, hidden, xq, dx, sx, lane, &g, &v);
        if (lane == 0) act[u] = __fdividef(g, 1.0f + __expf(-g)) * v;
    }
}

template <vitna_dtype_t DT>
__global__ void experts_down_static_dp4a_kernel(const unsigned char* __restrict__ src_q8_act, size_t q8_stride,
                                                const unsigned char* __restrict__ layer_base, size_t expert_stride, size_t off_down,
                                                const int32_t* __restrict__ sel_ids, const float* __restrict__ sel_w, int k_used,
                                                float* __restrict__ x, int hidden, int intermediate) {
    extern __shared__ float4 shared4[];
    __shared__ int32_t s_ids[EXPERTS_MAX];
    __shared__ float s_w[EXPERTS_MAX];
    const int total_n4 = (int)((size_t)k_used * q8_stride / sizeof(float4));
    const float4* src4 = reinterpret_cast<const float4*>(src_q8_act);
    for (int i = threadIdx.x; i < total_n4; i += THREADS) shared4[i] = src4[i];
    if ((int)threadIdx.x < k_used) {
        s_ids[threadIdx.x] = sel_ids[threadIdx.x];
        s_w[threadIdx.x] = sel_w[threadIdx.x];
    }
    __syncthreads();
    unsigned char* smem = reinterpret_cast<unsigned char*>(shared4);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pairs = (hidden + 1) / 2;
    for (int u = blockIdx.x * WARPS + warp; u < pairs; u += gridDim.x * WARPS) {
        const int r0 = 2 * u, r1 = r0 + 1;
        if (r1 < hidden) {
            float sum0 = 0.0f, sum1 = 0.0f;
            for (int k = 0; k < k_used; k++) {
                int32_t* xq;
                float *dx, *sx;
                q8_1_ptrs_bytes(smem + (size_t)k * q8_stride, intermediate, &xq, &dx, &sx);
                const void* down = layer_base + (size_t)s_ids[k] * expert_stride + off_down;
                float y0, y1;
                row_dot_dp4a_pair<DT>(down, r0, r1, intermediate, xq, dx, sx, lane, &y0, &y1);
                sum0 = fmaf(y0, s_w[k], sum0);
                sum1 = fmaf(y1, s_w[k], sum1);
            }
            if (lane == 0) {
                x[r0] = x[r0] + sum0;
                x[r1] = x[r1] + sum1;
            }
        } else {
            float sum0 = 0.0f;
            for (int k = 0; k < k_used; k++) {
                int32_t* xq;
                float *dx, *sx;
                q8_1_ptrs_bytes(smem + (size_t)k * q8_stride, intermediate, &xq, &dx, &sx);
                const void* down = layer_base + (size_t)s_ids[k] * expert_stride + off_down;
                const float y0 = row_dot_dp4a<DT>(down, r0, intermediate, xq, dx, sx, lane);
                sum0 = fmaf(y0, s_w[k], sum0);
            }
            if (lane == 0) x[r0] = x[r0] + sum0;
        }
    }
}

template <vitna_dtype_t DT>
__global__ void head_dp4a_kernel(const unsigned char* __restrict__ src_q8, int q8_n4,
                                 const void* __restrict__ w, float* __restrict__ logits, int hidden, int vocab) {
    extern __shared__ float4 shared4[];
    const float4* src4 = reinterpret_cast<const float4*>(src_q8);
    for (int i = threadIdx.x; i < q8_n4; i += THREADS) shared4[i] = src4[i];
    __syncthreads();
    int32_t* xq;
    float *dx, *sx;
    q8_1_ptrs(shared4, hidden, &xq, &dx, &sx);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pairs = (vocab + 1) / 2;
    for (int u = blockIdx.x * WARPS + warp; u < pairs; u += gridDim.x * WARPS) {
        const int r0 = 2 * u, r1 = r0 + 1;
        if (r1 < vocab) {
            float s0, s1;
            row_dot_dp4a_pair<DT>(w, r0, r1, hidden, xq, dx, sx, lane, &s0, &s1);
            if (lane == 0) {
                logits[r0] = s0;
                logits[r1] = s1;
            }
        } else {
            const float s0 = row_dot_dp4a<DT>(w, r0, hidden, xq, dx, sx, lane);
            if (lane == 0) logits[r0] = s0;
        }
    }
}

/* --- Several steps at once, exactly (vitna_cuda_rows) ---
 *
 * The decode kernels above for up to MULTI_MAX tokens, each at its position
 * in its sequence: a warp reads a row of weights once and applies it to
 * every token. Each token's arithmetic is a step's, in a step's order: the RMSNorm
 * sums its squares as norm_to_shared does and reduces them in block_sum's
 * tree, and each row's product with a token runs row_dot's chunks and lanes
 * in row_dot's order, then warp_sum's. So every value is the one that many
 * steps would compute, bit for bit, which is what lets several drafted
 * tokens be checked in one pass without changing any reply. */

static_assert(MULTI_MAX >= 1 && MULTI_MAX <= 32 && (MULTI_MAX & (MULTI_MAX - 1)) == 0, "MULTI_MAX is a power of two, at most 32");

/* warp_sum of N values a lane holds, N a power of two, all at once. At the
 * level with offset o a lane keeps half of its values and gives the other
 * half to lane ^ o, which keeps those: the lane with bit o clear keeps the
 * lower half. Each value's partial still adds lane ^ o's at each level, as
 * warp_sum adds it, so each sum is warp_sum's bit for bit, and N values cost
 * N - 1 shuffles down to one a lane, then one a level left, where warp_sum
 * would spend five each. Value i ends in the lanes l with l / (32 / N) == i. */
template <int N>
struct warp_halving {
    static __device__ __forceinline__ float sum(float* v, int lane, int o) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < N / 2; i++) {
            const float keep = upper ? v[i + N / 2] : v[i];
            const float give = upper ? v[i] : v[i + N / 2];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, give, o);
        }
        return warp_halving<N / 2>::sum(v, lane, o >> 1);
    }
};

template <>
struct warp_halving<1> {
    static __device__ __forceinline__ float sum(float* v, int, int o) {
        float s = v[0];
        for (; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        return s;
    }
};

/* The warp sums of a token's partials for each of MULTI_MAX tokens (9
 * shuffles for 8, where warp_sum would spend 40): returns token
 * lane / MULTI_LANES's, bit for bit warp_sum's. v is spent. */
__device__ __forceinline__ float warp_sum_multi(float v[MULTI_MAX], int lane) {
    return warp_halving<MULTI_MAX>::sum(v, lane, 16);
}

/* block_sum's total from its warps' sums r[0] to r[WARPS - 1], in one
 * thread: the tree of block_sum's second warp_sum. The lanes past WARPS hold
 * zeros there, and adding a zero leaves a sum of squares as it was, so the
 * tree is warp_sum's butterfly over r[0] to r[WARPS - 1] alone. */
static_assert(WARPS <= 32 && (WARPS & (WARPS - 1)) == 0, "WARPS is a power of two, at most 32");
__device__ __forceinline__ float sum_warps(const float* r) {
    float v[WARPS];
#pragma unroll
    for (int i = 0; i < WARPS; i++) v[i] = r[i];
#pragma unroll
    for (int o = WARPS / 2; o > 0; o >>= 1) {
#pragma unroll
        for (int i = 0; i < o; i++) v[i] = v[i] + v[i + o];
    }
    return v[0];
}

/* The most elements of a row norm_multi_to_shared keeps in registers. */
#define NORM_MULTI_REGS 4

/* x's T rows (stride n) through RMSNorm into xs (T split rows, stride n),
 * each as norm_to_shared computes its one. red holds MULTI_MAX * WARPS
 * floats. Rows of up to NORM_MULTI_REGS * THREADS elements are read once,
 * every row and the weights together, and kept in registers, one trip to
 * memory where the loops make two. A warp's sums of squares go through
 * warp_sum_multi, and lane t of each warp finishes token t's total and its
 * scale, which the warp then shares: the arithmetic is the same, in the same
 * order, for a fraction of the shuffles, and no thread works out all T scales. */
__device__ void norm_multi_to_shared(const float* __restrict__ x, const float* __restrict__ w, float* xs, int n, float eps, float* red,
                                     int T) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool in_regs = n <= NORM_MULTI_REGS * THREADS;
    float ss[MULTI_MAX];
    float xv[MULTI_MAX][NORM_MULTI_REGS], wv[NORM_MULTI_REGS];
    if (in_regs) {
#pragma unroll
        for (int j = 0; j < NORM_MULTI_REGS; j++) {
            const int i = threadIdx.x + j * THREADS;
            if (i < n) {
                wv[j] = w[i];
#pragma unroll
                for (int t = 0; t < MULTI_MAX; t++) {
                    if (t < T) xv[t][j] = x[(size_t)t * n + i];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < MULTI_MAX; t++) {
            ss[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < NORM_MULTI_REGS; j++) {
                if (t < T && threadIdx.x + j * THREADS < n) ss[t] = fmaf(xv[t][j], xv[t][j], ss[t]);
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < MULTI_MAX; t++) {
            ss[t] = 0.0f;
            if (t < T) {
                for (int i = threadIdx.x; i < n; i += THREADS) ss[t] = fmaf(x[(size_t)t * n + i], x[(size_t)t * n + i], ss[t]);
            }
        }
    }
    __syncthreads(); /* red may still be read from the reduction before */
    const float part = warp_sum_multi(ss, lane);
    if (lane % MULTI_LANES == 0 && lane / MULTI_LANES < T) red[(lane / MULTI_LANES) * WARPS + warp] = part;
    __syncthreads();
    float scale = 0.0f;
    if (lane < T) scale = 1.0f / sqrtf(sum_warps(red + lane * WARPS) / (float)n + eps);
    float inv[MULTI_MAX];
#pragma unroll
    for (int t = 0; t < MULTI_MAX; t++) {
        if (t < T) inv[t] = __shfl_sync(0xffffffffu, scale, t);
    }
    if (in_regs) {
#pragma unroll
        for (int t = 0; t < MULTI_MAX; t++) {
            if (t < T) {
#pragma unroll
                for (int j = 0; j < NORM_MULTI_REGS; j++) {
                    const int i = threadIdx.x + j * THREADS;
                    if (i < n) xs[(size_t)t * n + split_at(i, n)] = xv[t][j] * inv[t] * wv[j];
                }
            }
        }
    } else {
#pragma unroll
        for (int t = 0; t < MULTI_MAX; t++) {
            if (t < T) {
                for (int i = threadIdx.x; i < n; i += THREADS) xs[(size_t)t * n + split_at(i, n)] = x[(size_t)t * n + i] * inv[t] * w[i];
            }
        }
    }
    __syncthreads();
}

/* x's chunk c of row t (stride ld): its elements 8c to 8c + 7, as a and b.
 * A SPLIT row (split_at's layout, where ld is the row's length) keeps the
 * first four at 4c and the rest at ld / 2 + 4c: a warp reading chunks lane,
 * lane + 32, ... then reads 512 contiguous bytes at once, which shared
 * memory serves in four wavefronts, and L1 in four lines. In a plain row the
 * lanes' reads are 32 bytes apart and take eight. */
template <bool SPLIT>
__device__ __forceinline__ void x_chunk(const float* x, size_t ld, int t, int c, float4& a, float4& b) {
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)t * ld);
    if (SPLIT) {
        a = x4[c];
        b = x4[ld / 8 + c];
    } else {
        a = x4[2 * c];
        b = x4[2 * c + 1];
    }
}

/* R rows of weights, row[k] each, cols wide, times x's T rows (stride ld,
 * SPLIT as x_chunk reads them), each product summed across the warp as
 * row_dot sums it: out[k] is row k's for token lane / MULTI_LANES (zero past
 * T). A lane takes row_dot's chunks lane, lane + 32, ..., and each chunk's
 * eight fused multiply-adds in order, for every row and token. It reads each
 * chunk of x once for all R rows: the weights are read once in all and x
 * once a token, so x is where a pass over several tokens spends its reads,
 * and R rows at a time divide them by R. */
template <vitna_dtype_t DT, bool SPLIT, int R>
__device__ __forceinline__ void rows_dot_multi(const void* const (&row)[R], int cols, const float* x, size_t ld, int T, int lane,
                                               float (&out)[R]) {
    float s[R][MULTI_MAX];
#pragma unroll
    for (int k = 0; k < R; k++) {
#pragma unroll
        for (int t = 0; t < MULTI_MAX; t++) s[k][t] = 0.0f;
    }
    for (int c = lane; c < cols / 8; c += 32) {
        float v[R][8];
#pragma unroll
        for (int k = 0; k < R; k++) load8<DT>(row[k], c, v[k]);
#pragma unroll
        for (int t = 0; t < MULTI_MAX; t++) {
            if (t < T) {
                float4 lo, hi;
                x_chunk<SPLIT>(x, ld, t, c, lo, hi);
                const float xv[8] = { lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w };
#pragma unroll
                for (int e = 0; e < 8; e++) {
#pragma unroll
                    for (int k = 0; k < R; k++) s[k][t] = fmaf(v[k][e], xv[e], s[k][t]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < R; k++) out[k] = warp_sum_multi(s[k], lane);
}

/* The embedding rows of a pass's T tokens: embed_rows_kernel, the tokens read from rows. */
template <vitna_dtype_t DT>
__global__ void embed_multi_kernel(const void* __restrict__ table, const row_t* __restrict__ rows, int hidden, float* __restrict__ x) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) x[(size_t)t * hidden + i] = widen_at<DT>(row_at<DT>(table, rows[t].token, hidden), i);
}

/* attn_in_kernel for T rows, each at its position in its sequence: x and q
 * hold T rows. Each token's two sums land in lanes of their own, and the first of
 * those lanes writes the token: T tokens' writes, and their reads of the
 * rotation, go out together. Of n_rows rows, blockIdx.y takes the group of
 * up to T from blockIdx.y * T: a pass of vitna_cuda_rows is one group. With
 * k_raw, for QK-norm, the queries and keys are written as projected, as
 * attn_in_kernel writes them then. DT and DTV as attn_in_kernel's. */
template <vitna_dtype_t DT, vitna_dtype_t DTV>
__global__ void attn_in_multi_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                     const void* __restrict__ wq, const void* __restrict__ wk, const void* __restrict__ wv,
                                     float* __restrict__ q, float* __restrict__ kc, float* __restrict__ vc,
                                     const float* __restrict__ cos_all, const float* __restrict__ sin_all,
                                     const row_t* __restrict__ rows, size_t seq_stride, int hidden, int n_heads, int n_kv_heads, int head_dim,
                                     int T, int n_rows, float* __restrict__ k_raw) {
    extern __shared__ float4 shared4[];
    __shared__ float red[MULTI_MAX * WARPS];
    float* xs = reinterpret_cast<float*>(shared4); /* [T][hidden] */
    const int r0 = blockIdx.y * T;
    T = min(T, n_rows - r0);
    x += (size_t)r0 * hidden;
    q += (size_t)r0 * n_heads * head_dim;
    if (k_raw) k_raw += (size_t)r0 * n_kv_heads * head_dim;
    rows += r0;
    norm_multi_to_shared(x, norm_w, xs, hidden, eps, red, T);

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    const int half = head_dim / 2;
    const int q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;
    const row_t row = rows[t < T ? t : 0];
    const size_t pos = (size_t)row.pos;
    kc += (size_t)row.seq * seq_stride;
    vc += (size_t)row.seq * seq_stride;
    const int units_q = n_heads * half, units_qk = units_q + n_kv_heads * half;
    const int units = units_qk + kv_dim / 2;
    for (int u = blockIdx.x * WARPS + warp; u < units; u += gridDim.x * WARPS) {
        if (u < units_qk) {
            const bool is_q = u < units_q;
            const int uu = is_q ? u : u - units_q;
            const int j = uu % half;
            const int ra = (uu / half) * head_dim + j, rb = ra + half;
            const void* w = is_q ? wq : wk;
            const void* rows[2] = { row_at<DT>(w, ra, hidden), row_at<DT>(w, rb, hidden) };
            float ab[2];
            rows_dot_multi<DT, true, 2>(rows, hidden, xs, hidden, T, lane, ab);
            const float a = ab[0], b = ab[1];
            if (writes && k_raw) {
                float* out = is_q ? q + (size_t)t * q_dim : k_raw + (size_t)t * kv_dim;
                out[ra] = a;
                out[rb] = b;
            } else if (writes) {
                const float c = cos_all[pos * half + j], s = sin_all[pos * half + j];
                float* out = is_q ? q + (size_t)t * q_dim : kc + pos * kv_dim;
                out[ra] = a * c - b * s;
                out[rb] = b * c + a * s;
            }
        } else {
            const int ra = 2 * (u - units_qk);
            const void* rows[2] = { row_at<DTV>(wv, ra, hidden), row_at<DTV>(wv, ra + 1, hidden) };
            float ab[2];
            rows_dot_multi<DTV, true, 2>(rows, hidden, xs, hidden, T, lane, ab);
            if (writes) {
                float* v = vc + pos * kv_dim;
                v[ra] = ab[0];
                v[ra + 1] = ab[1];
            }
        }
    }
}

/* matvec_add_kernel for T tokens: y's T rows (stride rows) += W x's T split rows (stride cols).
 * Of n_rows rows, blockIdx.y takes the group of up to T from blockIdx.y * T. */
template <vitna_dtype_t DT>
__global__ void matvec_add_multi_kernel(const void* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows,
                                        int cols, int T, int n_rows) {
    const int r0 = blockIdx.y * T;
    T = min(T, n_rows - r0);
    x += (size_t)r0 * cols;
    y += (size_t)r0 * rows;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    for (int r = blockIdx.x * WARPS + warp; r < rows; r += gridDim.x * WARPS) {
        const void* row[1] = { row_at<DT>(w, r, cols) };
        float s[1];
        rows_dot_multi<DT, true, 1>(row, cols, x, cols, T, lane, s);
        if (writes) y[(size_t)t * rows + r] = y[(size_t)t * rows + r] + s[0];
    }
}

/* mlp_in_kernel for T tokens: x holds T rows, act T split rows. A warp takes
 * rows r and r + 1 of both matrices, four rows to each read of x, and each
 * block's norm serves twice the rows. Held to three blocks a multiprocessor
 * (unbounded it takes 113 registers and two fit), SmolLM2-135M's 96 blocks
 * run in one wave on the RTX 3070's 46 multiprocessors. */
template <vitna_dtype_t DT>
__global__ void __launch_bounds__(THREADS, 3) mlp_in_multi_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                                                  const void* __restrict__ wg, const void* __restrict__ wu,
                                                                  float* __restrict__ act, int hidden, int intermediate, int T) {
    extern __shared__ float4 shared4[];
    __shared__ float red[MULTI_MAX * WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    norm_multi_to_shared(x, norm_w, xs, hidden, eps, red, T);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    for (int r = 2 * (blockIdx.x * WARPS + warp); r < intermediate; r += 2 * gridDim.x * WARPS) {
        const void* rows[4] = { row_at<DT>(wg, r, hidden), row_at<DT>(wu, r, hidden), row_at<DT>(wg, r + 1, hidden),
                                row_at<DT>(wu, r + 1, hidden) };
        float gu[4];
        rows_dot_multi<DT, true, 4>(rows, hidden, xs, hidden, T, lane, gu);
        if (writes) {
            float* a = act + (size_t)t * intermediate;
            a[split_at(r, intermediate)] = (gu[0] / (1.0f + expf(-gu[0]))) * gu[1];
            a[split_at(r + 1, intermediate)] = (gu[2] / (1.0f + expf(-gu[2]))) * gu[3];
        }
    }
}

/* head_kernel for T tokens: x and logits hold T rows. Of n_rows rows,
 * blockIdx.y takes the group of up to T from blockIdx.y * T. */
template <vitna_dtype_t DT>
__global__ void head_multi_kernel(const float* __restrict__ x, const float* __restrict__ norm_w, float eps,
                                  const void* __restrict__ w, float* __restrict__ logits, int hidden, int vocab, int T, int n_rows) {
    extern __shared__ float4 shared4[];
    __shared__ float red[MULTI_MAX * WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    const int r0 = blockIdx.y * T;
    T = min(T, n_rows - r0);
    x += (size_t)r0 * hidden;
    logits += (size_t)r0 * vocab;
    norm_multi_to_shared(x, norm_w, xs, hidden, eps, red, T);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    for (int r = blockIdx.x * WARPS + warp; r < vocab; r += gridDim.x * WARPS) {
        const void* row[1] = { row_at<DT>(w, r, hidden) };
        float s[1];
        rows_dot_multi<DT, true, 1>(row, hidden, xs, hidden, T, lane, s);
        if (writes) logits[(size_t)t * vocab + r] = s[0];
    }
}

/* --- A mixture's rows (vitna_cuda_moe_rows_*) ---
 *
 * Many rows of a mixture of experts, a layer at a time, each row's
 * arithmetic its step's, in its step's order, so that every value is the one
 * those steps would give, bit for bit: the multi-row kernels above for the
 * attention, and those below for the router and the experts. An expert runs
 * once for all the rows routed to it, so it is copied to the device once a
 * layer for all of them, where steps would want it once a token. */

/* RMSNorm of x's n_rows rows (stride hidden) into out, as split rows, each
 * as norm_to_shared computes its one: block b takes the group of up to T
 * rows from b * T, through shared memory. */
__global__ void norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, float* __restrict__ out, int hidden,
                                 int T, int n_rows) {
    extern __shared__ float4 shared4[];
    __shared__ float red[MULTI_MAX * WARPS];
    float* xs = reinterpret_cast<float*>(shared4);
    const int r0 = blockIdx.x * T;
    T = min(T, n_rows - r0);
    norm_multi_to_shared(x + (size_t)r0 * hidden, w, xs, hidden, eps, red, T);
    float4* o = reinterpret_cast<float4*>(out + (size_t)r0 * hidden);
    for (int i = threadIdx.x; i < T * hidden / 4; i += THREADS) o[i] = shared4[i];
}

/* The router's logits for n_rows rows, from their normalized split rows xn
 * (stride hidden): row_dot's sums, as router_kernel's, for groups of up to
 * MULTI_MAX rows, blockIdx.y the group. Blocks with blockIdx.z 1 do the same
 * for the next layer's router from xn_next, into out + stride_rows *
 * n_experts: the guess. */
template <vitna_dtype_t DT>
__global__ void router_rows_kernel(const float* __restrict__ xn, const float* __restrict__ xn_next, const void* __restrict__ w,
                                   const void* __restrict__ next_w, float* __restrict__ out, int hidden, int n_experts, int n_rows,
                                   int stride_rows) {
    const bool next = blockIdx.z == 1;
    const int r0 = blockIdx.y * MULTI_MAX;
    const int T = min(MULTI_MAX, n_rows - r0);
    const float* x = (next ? xn_next : xn) + (size_t)r0 * hidden;
    const void* router = next ? next_w : w;
    float* o = out + ((size_t)(next ? stride_rows : 0) + r0) * n_experts;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    for (int r = blockIdx.x * WARPS + warp; r < n_experts; r += gridDim.x * WARPS) {
        const void* row[1] = { row_at<DT>(router, r, hidden) };
        float s[1];
        rows_dot_multi<DT, true, 1>(row, hidden, x, hidden, T, lane, s);
        if (writes) o[(size_t)t * n_experts + r] = s[0];
    }
}

/* Rows idx[0] to idx[n - 1] of src (stride hidden) into dst, one after another: blockIdx.y the row. */
__global__ void gather_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx, int hidden, float* __restrict__ dst) {
    const float4* s = reinterpret_cast<const float4*>(src + (size_t)idx[blockIdx.y] * hidden);
    float4* d = reinterpret_cast<float4*>(dst + (size_t)blockIdx.y * hidden);
    for (int i = blockIdx.x * THREADS + threadIdx.x; i < hidden / 4; i += gridDim.x * THREADS) d[i] = s[i];
}

/* An expert's gate and up projections for the n_rows rows routed to it,
 * from their normalized split rows x (stride hidden), as experts_in_kernel
 * computes a token's: groups of up to MULTI_MAX rows, blockIdx.y the group.
 * A warp takes rows r and r + 1 of both matrices, as mlp_in_multi_kernel
 * does, and act gets silu(gate) * up, as split rows (stride intermediate). */
template <vitna_dtype_t DT>
__global__ void __launch_bounds__(THREADS, 3) experts_in_rows_kernel(const float* __restrict__ x, const void* __restrict__ wg,
                                                                     const void* __restrict__ wu, float* __restrict__ act, int hidden,
                                                                     int intermediate, int n_rows) {
    const int r0 = blockIdx.y * MULTI_MAX;
    const int T = min(MULTI_MAX, n_rows - r0);
    x += (size_t)r0 * hidden;
    act += (size_t)r0 * intermediate;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    for (int r = 2 * (blockIdx.x * WARPS + warp); r < intermediate; r += 2 * gridDim.x * WARPS) {
        const void* rows[4] = { row_at<DT>(wg, r, hidden), row_at<DT>(wu, r, hidden), row_at<DT>(wg, r + 1, hidden),
                                row_at<DT>(wu, r + 1, hidden) };
        float gu[4];
        rows_dot_multi<DT, true, 4>(rows, hidden, x, hidden, T, lane, gu);
        if (writes) {
            float* a = act + (size_t)t * intermediate;
            a[split_at(r, intermediate)] = expert_act(gu[0], gu[1]);
            a[split_at(r + 1, intermediate)] = expert_act(gu[2], gu[3]);
        }
    }
}

/* An expert's down projection for the n_rows rows routed to it (act, split,
 * stride intermediate), each output multiplied by that row's weight w[t] and
 * rounded, then added to row idx[t] of proj and rounded, as
 * experts_down_kernel adds an expert into a token's sum: proj starts at
 * zero, and the experts come in the order the step adds them, so each row's
 * sum is its step's. Groups of up to MULTI_MAX rows, blockIdx.y the group. */
template <vitna_dtype_t DT>
__global__ void experts_down_rows_kernel(const float* __restrict__ act, const void* __restrict__ wd, const int32_t* __restrict__ idx,
                                         const float* __restrict__ w, float* __restrict__ proj, int hidden, int intermediate, int n_rows) {
    const int r0 = blockIdx.y * MULTI_MAX;
    const int T = min(MULTI_MAX, n_rows - r0);
    act += (size_t)r0 * intermediate;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    float* out = writes ? proj + (size_t)idx[r0 + t] * hidden : proj;
    const float wt = writes ? w[r0 + t] : 0.0f;
    for (int r = blockIdx.x * WARPS + warp; r < hidden; r += gridDim.x * WARPS) {
        const void* row[1] = { row_at<DT>(wd, r, intermediate) };
        float s[1];
        rows_dot_multi<DT, true, 1>(row, intermediate, act, intermediate, T, lane, s);
        if (writes) out[r] = __fadd_rn(out[r], __fmul_rn(s[0], wt));
    }
}

/* Multi-row shared_expert_gate sigmoid scalar per row, over split r_xn. */
template <vitna_dtype_t DT>
__global__ void shared_gate_rows_kernel(const float* __restrict__ r_xn, const void* __restrict__ wg,
                                        float* __restrict__ out_scales, int hidden, int n_rows) {
    const int r0 = blockIdx.y * MULTI_MAX;
    const int T = min(MULTI_MAX, n_rows - r0);
    r_xn += (size_t)r0 * hidden;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (warp != 0 || blockIdx.x != 0) return;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    const void* row[1] = { row_at<DT>(wg, 0, hidden) };
    float s[1];
    rows_dot_multi<DT, true, 1>(row, hidden, r_xn, hidden, T, lane, s);
    if (writes) out_scales[r0 + t] = __fdiv_rn(1.0f, __fadd_rn(1.0f, vitna_exp_dev(-s[0])));
}

/* Multi-row dense/shared down projection adding directly into r_x, with optional per-row scale. */
template <vitna_dtype_t DT>
__global__ void dense_down_add_rows_kernel(const float* __restrict__ act, const void* __restrict__ wd,
                                           float* __restrict__ r_x, const float* __restrict__ scales,
                                           int hidden, int intermediate, int n_rows) {
    const int r0 = blockIdx.y * MULTI_MAX;
    const int T = min(MULTI_MAX, n_rows - r0);
    act += (size_t)r0 * intermediate;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t = lane / MULTI_LANES;
    const bool writes = lane % MULTI_LANES == 0 && t < T;
    float* out = writes ? r_x + (size_t)(r0 + t) * hidden : r_x;
    const float sc = (writes && scales) ? scales[r0 + t] : 1.0f;
    for (int r = blockIdx.x * WARPS + warp; r < hidden; r += gridDim.x * WARPS) {
        const void* row[1] = { row_at<DT>(wd, r, intermediate) };
        float s[1];
        rows_dot_multi<DT, true, 1>(row, intermediate, act, intermediate, T, lane, s);
        if (writes) out[r] = __fadd_rn(out[r], scales ? __fmul_rn(s[0], sc) : s[0]);
    }
}

/* x += proj over n floats: the experts' sums added to the residual, as experts_down_kernel adds a token's. */
__global__ void add_rows_kernel(float* __restrict__ x, const float* __restrict__ proj, size_t n) {
    const size_t i = (size_t)blockIdx.x * THREADS + threadIdx.x;
    if (i < n) x[i] = x[i] + proj[i];
}

/* --precision fast: row t's values, v[t], into the cache at its position in
 * its sequence, as attn_in_multi_kernel writes them. Block (x, t). */
__global__ void scatter_v_rows_kernel(const float* __restrict__ v, float* __restrict__ vc, const row_t* __restrict__ rows,
                                      size_t seq_stride, int kv_dim) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i < kv_dim) vc[(size_t)rows[t].seq * seq_stride + (size_t)rows[t].pos * kv_dim + i] = v[(size_t)t * kv_dim + i];
}

/* --- --precision fast: tensor cores ---
 *
 * A prompt's chunk of FAST_ROWS rows or more takes its projections and its
 * experts through the tensor cores: inputs rounded to float16, products
 * summed in float32 by the hardware, in its own order. Weights widen as
 * everywhere else (load8), then round to float16 for the product. A block
 * computes TC_BM rows by TC_BN outputs of Y = X W^T, TC_BK of the inner
 * dimension at a time through shared memory, its eight warps 32 by 32 each.
 * The experts of a layer go TC_JOBS to a launch, blockIdx.z the expert,
 * gate and up in one kernel (silu(gate) * up taken on the accumulators,
 * whose elements line up between fragments of one shape), down in another,
 * and each row's experts then added to its residual in order of expert, as
 * the exact path adds them, by experts_reduce_kernel. */
#define TC_BM 64
#define TC_BN 128
#define TC_BK 32
#define TC_LDA (TC_BK + 8) /* halves in a staged row: a multiple of 8, and rows apart in banks */
#define TC_LDC (TC_BN + 4) /* floats in a row of the staged result */
#define TC_JOBS 16
static_assert(THREADS == 256 && TC_BM == 64 && TC_BN == 128 && TC_BK == 32, "eight warps, 2 by 4, each 32 by 32 of the tile");

/* The experts of one launch: each one's weights (gate, and up for the fused
 * kernel), its first row among the layer's expert rows, and its rows. */
typedef struct {
    const void* w[TC_JOBS];
    const void* w2[TC_JOBS];
    int off[TC_JOBS];
    int cnt[TC_JOBS];
} tc_jobs_t;

/* A tile's shared memory: the inputs, float16, while the products run, and
 * the result, float32, after. Halves are kept as their bits. */
union __align__(32) tc_smem_t {
    struct {
        unsigned short a[TC_BM][TC_LDA];
        unsigned short b[2][TC_BN][TC_LDA];
    } in;
    float c[TC_BM][TC_LDC];
};

#if VITNA_HAS_WMMA
typedef nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> tc_acc_t;

/* The products of a tile, for NW weight matrices at once over the same rows
 * of X: rows m0 to m0 + rows - 1 of X, row m at X + m * ldx, or with SPLIT at
 * X + xidx[m] * ldx in split_at's layout; outputs n0 on of N, K inner. */
template <vitna_dtype_t DT, int NW, bool SPLIT>
__device__ __forceinline__ void tc_products(tc_smem_t& sm, const float* __restrict__ X, int ldx, const int32_t* __restrict__ xidx, int m0,
                                            int rows, const void* W0, const void* W1, int n0, int N, int K, tc_acc_t (&acc)[NW][2][2]) {
    using namespace nvcuda;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wm = (warp >> 2) * 32, wn = (warp & 3) * 32;
#pragma unroll
    for (int w = 0; w < NW; w++) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[w][i][j], 0.0f);
        }
    }
    for (int k0 = 0; k0 < K; k0 += TC_BK) {
        __syncthreads(); /* the tile before has been read */
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int i = threadIdx.x + u * THREADS;
            const int r = i >> 3, c4 = i & 7;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (r < rows) {
                const int k = k0 + 4 * c4;
                const float* src = SPLIT ? X + (size_t)xidx[m0 + r] * ldx + split_at(k, ldx) : X + (size_t)(m0 + r) * ldx + k;
                v = *reinterpret_cast<const float4*>(src);
            }
            __half2* d = reinterpret_cast<__half2*>(&sm.in.a[r][4 * c4]);
            d[0] = __floats2half2_rn(v.x, v.y);
            d[1] = __floats2half2_rn(v.z, v.w);
        }
#pragma unroll
        for (int w = 0; w < NW; w++) {
            const void* W = w ? W1 : W0;
#pragma unroll
            for (int u = 0; u < 2; u++) {
                const int i = threadIdx.x + u * THREADS;
                const int r = i >> 2, c8 = i & 3;
                float wv[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                if (n0 + r < N) load8<DT>(row_at<DT>(W, n0 + r, K), (k0 >> 3) + c8, wv);
                __half2* d = reinterpret_cast<__half2*>(&sm.in.b[w][r][8 * c8]);
#pragma unroll
                for (int q = 0; q < 4; q++) d[q] = __floats2half2_rn(wv[2 * q], wv[2 * q + 1]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
#pragma unroll
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], reinterpret_cast<const __half*>(&sm.in.a[wm + 16 * i][kk]), TC_LDA);
#pragma unroll
            for (int w = 0; w < NW; w++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], reinterpret_cast<const __half*>(&sm.in.b[w][wn + 16 * j][kk]), TC_LDA);
#pragma unroll
                for (int i = 0; i < 2; i++) {
#pragma unroll
                    for (int j = 0; j < 2; j++) wmma::mma_sync(acc[w][i][j], a[i], b[j], acc[w][i][j]);
                }
            }
        }
    }
    __syncthreads(); /* the inputs are read; sm.c may take their place */
}

/* acc[0] into sm.c, for the caller to write out row by row. */
template <int NW>
__device__ __forceinline__ void tc_stage(tc_smem_t& sm, tc_acc_t (&acc)[NW][2][2]) {
    const int warp = threadIdx.x >> 5;
    const int wm = (warp >> 2) * 32, wn = (warp & 3) * 32;
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) nvcuda::wmma::store_matrix_sync(&sm.c[wm + 16 * i][wn + 16 * j], acc[0][i][j], TC_LDC, nvcuda::wmma::mem_row_major);
    }
    __syncthreads();
}
#endif

/* Y = X W^T for M rows of X (plain, stride ldx), or with add Y += it: a
 * projection's tiled product on the tensor cores. Block (x, y): outputs from
 * x * TC_BN, rows from y * TC_BM. K is a multiple of TC_BK. */
template <vitna_dtype_t DT>
__global__ void __launch_bounds__(THREADS) tc_gemm_kernel(const float* __restrict__ X, int ldx, const void* __restrict__ W, float* __restrict__ Y,
                                                          int ldy, int M, int N, int K, int add) {
#if VITNA_HAS_WMMA && defined(__CUDA_ARCH__)
    __shared__ tc_smem_t sm;
    const int m0 = blockIdx.y * TC_BM, n0 = blockIdx.x * TC_BN;
    const int rows = min(TC_BM, M - m0);
    tc_acc_t acc[1][2][2];
    tc_products<DT, 1, false>(sm, X, ldx, nullptr, m0, rows, W, nullptr, n0, N, K, acc);
    tc_stage<1>(sm, acc);
    for (int e = threadIdx.x; e < TC_BM * TC_BN; e += THREADS) {
        const int r = e / TC_BN, c = e % TC_BN;
        if (r < rows && n0 + c < N) {
            float* y = Y + (size_t)(m0 + r) * ldy + n0 + c;
            *y = add ? *y + sm.c[r][c] : sm.c[r][c];
        }
    }
#endif
}

/* An expert's gate and up for its rows, silu(gate) * up into act: job
 * blockIdx.z's rows are xn's rows idx[off] to idx[off + cnt - 1] (split,
 * stride hidden), and its activations go to act's rows off on (plain, stride
 * intermediate). Block (x, y, z): outputs from x * TC_BN, rows from y * TC_BM. */
template <vitna_dtype_t DT>
__global__ void __launch_bounds__(THREADS) tc_experts_gu_kernel(const float* __restrict__ xn, const int32_t* __restrict__ idx, tc_jobs_t jobs,
                                                                float* __restrict__ act, int hidden, int intermediate) {
#if VITNA_HAS_WMMA && defined(__CUDA_ARCH__)
    __shared__ tc_smem_t sm;
    const int z = blockIdx.z, m0 = blockIdx.y * TC_BM, n0 = blockIdx.x * TC_BN;
    const int cnt = jobs.cnt[z], off = jobs.off[z];
    if (m0 >= cnt) return;
    const int rows = min(TC_BM, cnt - m0);
    tc_acc_t acc[2][2][2];
    tc_products<DT, 2, true>(sm, xn, hidden, idx + off, m0, rows, jobs.w[z], jobs.w2[z], n0, intermediate, hidden, acc);
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
#pragma unroll
            for (int e = 0; e < acc[0][i][j].num_elements; e++) {
                const float g = acc[0][i][j].x[e], u = acc[1][i][j].x[e];
                acc[0][i][j].x[e] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
    tc_stage<2>(sm, acc);
    for (int e = threadIdx.x; e < TC_BM * TC_BN; e += THREADS) {
        const int r = e / TC_BN, c = e % TC_BN;
        if (r < rows && n0 + c < intermediate) act[(size_t)(off + m0 + r) * intermediate + n0 + c] = sm.c[r][c];
    }
#endif
}

/* An expert's down projection for its rows: job blockIdx.z's rows are act's
 * rows off to off + cnt - 1 (plain, stride intermediate), and their outputs
 * go to the same rows of out (stride hidden). */
template <vitna_dtype_t DT>
__global__ void __launch_bounds__(THREADS) tc_experts_down_kernel(const float* __restrict__ act, tc_jobs_t jobs, float* __restrict__ out,
                                                                  int hidden, int intermediate) {
#if VITNA_HAS_WMMA && defined(__CUDA_ARCH__)
    __shared__ tc_smem_t sm;
    const int z = blockIdx.z, m0 = blockIdx.y * TC_BM, n0 = blockIdx.x * TC_BN;
    const int cnt = jobs.cnt[z], off = jobs.off[z];
    if (m0 >= cnt) return;
    const int rows = min(TC_BM, cnt - m0);
    tc_acc_t acc[1][2][2];
    tc_products<DT, 1, false>(sm, act + (size_t)off * intermediate, intermediate, nullptr, m0, rows, jobs.w[z], nullptr, n0, hidden, intermediate,
                              acc);
    tc_stage<1>(sm, acc);
    for (int e = threadIdx.x; e < TC_BM * TC_BN; e += THREADS) {
        const int r = e / TC_BN, c = e % TC_BN;
        if (r < rows && n0 + c < hidden) out[(size_t)(off + m0 + r) * hidden + n0 + c] = sm.c[r][c];
    }
#endif
}

/* Row t of x gets its experts' outputs, out's rows slots[t * k] to
 * slots[t * k + k - 1] (in order of expert), each times its weight w and
 * added in that order, as the exact path adds them into r_proj and then x. */
__global__ void experts_reduce_kernel(const float* __restrict__ out, const float* __restrict__ w, const int32_t* __restrict__ slots, int k,
                                      float* __restrict__ x, int hidden) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= hidden) return;
    float s = 0.0f;
    for (int j = 0; j < k; j++) {
        const int p = slots[(size_t)t * k + j];
        s = __fadd_rn(s, __fmul_rn(out[(size_t)p * hidden + i], w[p]));
    }
    float* xi = x + (size_t)t * hidden + i;
    *xi = *xi + s;
}

/* --precision fast: a prompt's attention on the tensor cores. A pass of rows
 * of one sequence at consecutive positions from p_first, block (x, h): query
 * head h of TC_AQ rows (the last first, since they read the most), the
 * cache's positions TC_AK at a time. S = Q K^T and O += P V are float16
 * products summed in float32; between them each row's running softmax, in
 * float32, masked past the row's own position. A row's running max moves as
 * tiles come, and O is rescaled by exp(old max - new max) row by row: a tile
 * of those factors, each row's repeated across its 16 columns, loaded as an
 * accumulator fragment, lines up element for element with O's fragments. */
#define TC_AQ 64
#define TC_AK 32

template <int D>
struct tc_att_smem_t {
    unsigned short q[TC_AQ][D + 8];
    union {
        struct {
            unsigned short k[TC_AK][D + 8];
            unsigned short v[TC_AK][D + 8];
            float s[TC_AQ][TC_AK + 4];
            unsigned short p[TC_AQ][TC_AK + 8];
            float scale[TC_AQ][16];
        } t;
        float o[TC_AQ][D + 4];
    } u;
    float m[TC_AQ], l[TC_AQ];
};

template <int D>
__global__ void __launch_bounds__(THREADS) tc_attention_rows_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                                                    const float* __restrict__ vc, float* __restrict__ att, int p_first, int nr,
                                                                    int kv_dim, int q_dim, int group, float scale) {
#if VITNA_HAS_WMMA && defined(__CUDA_ARCH__)
    using namespace nvcuda;
    constexpr int CB = D / 16 / 2; /* the column blocks of O each warp keeps: two warps share a row block */
    extern __shared__ __align__(32) unsigned char tc_att_raw[];
    tc_att_smem_t<D>& sm = *reinterpret_cast<tc_att_smem_t<D>*>(tc_att_raw);
    const int h = blockIdx.y, kvh = h / group;
    const int t0 = (gridDim.x - 1 - blockIdx.x) * TC_AQ;
    const int rows = min(TC_AQ, nr - t0);
    const int end = p_first + t0 + rows; /* the positions the block reads: 0 to end - 1 */
    const int tid = threadIdx.x, warp = tid >> 5;
    const int rb = warp >> 1; /* the warp's row block, of S and of O */

    for (int i = tid; i < TC_AQ * (D / 4); i += THREADS) {
        const int r = i / (D / 4), c4 = i % (D / 4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < rows) v = *reinterpret_cast<const float4*>(q + (size_t)(t0 + r) * q_dim + (size_t)h * D + 4 * c4);
        __half2* d = reinterpret_cast<__half2*>(&sm.q[r][4 * c4]);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
    for (int r = tid; r < TC_AQ; r += THREADS) {
        sm.m[r] = NEG_INF;
        sm.l[r] = 0.0f;
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[CB];
#pragma unroll
    for (int c = 0; c < CB; c++) wmma::fill_fragment(o[c], 0.0f);

    for (int k0 = 0; k0 < end; k0 += TC_AK) {
        __syncthreads(); /* the tile before is done with, and the queries are staged */
        for (int i = tid; i < TC_AK * (D / 4); i += THREADS) {
            const int j = i / (D / 4), c4 = i % (D / 4);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = kv;
            if (k0 + j < end) {
                const size_t src = (size_t)(k0 + j) * kv_dim + (size_t)kvh * D + 4 * c4;
                kv = *reinterpret_cast<const float4*>(kc + src);
                vv = *reinterpret_cast<const float4*>(vc + src);
            }
            __half2* dk = reinterpret_cast<__half2*>(&sm.u.t.k[j][4 * c4]);
            __half2* dv = reinterpret_cast<__half2*>(&sm.u.t.v[j][4 * c4]);
            dk[0] = __floats2half2_rn(kv.x, kv.y);
            dk[1] = __floats2half2_rn(kv.z, kv.w);
            dv[0] = __floats2half2_rn(vv.x, vv.y);
            dv[1] = __floats2half2_rn(vv.z, vv.w);
        }
        __syncthreads();
        {   /* S, a 16 by 16 block a warp: rows 16 rb, columns 16 (warp & 1) */
            const int cb = warp & 1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s;
            wmma::fill_fragment(s, 0.0f);
#pragma unroll
            for (int kk = 0; kk < D; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, reinterpret_cast<const __half*>(&sm.q[16 * rb][kk]), D + 8);
                wmma::load_matrix_sync(b, reinterpret_cast<const __half*>(&sm.u.t.k[16 * cb][kk]), D + 8);
                wmma::mma_sync(s, a, b, s);
            }
            wmma::store_matrix_sync(&sm.u.t.s[16 * rb][16 * cb], s, TC_AK + 4, wmma::mem_row_major);
        }
        __syncthreads();
        {   /* The softmax, four threads a row, eight columns each. */
            const int r = tid >> 2, qd = tid & 3;
            const int pos = p_first + t0 + r; /* the row's own position */
            const bool live = r < rows;
            float sv[8];
            float mt = NEG_INF;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const int j = 8 * qd + c;
                sv[c] = live && k0 + j <= pos ? sm.u.t.s[r][j] * scale : NEG_INF;
                mt = fmaxf(mt, sv[c]);
            }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            const float m_old = sm.m[r];
            const float mn = fmaxf(m_old, mt);
            const float alpha = mn == NEG_INF ? 1.0f : expf(m_old - mn);
            float ps = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; c++) {
                const float p = sv[c] == NEG_INF ? 0.0f : expf(sv[c] - mn);
                ps += p;
                reinterpret_cast<__half*>(&sm.u.t.p[r][8 * qd])[c] = __float2half_rn(p);
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 1);
            ps += __shfl_xor_sync(0xffffffffu, ps, 2);
#pragma unroll
            for (int c = 0; c < 4; c++) sm.u.t.scale[r][4 * qd + c] = alpha;
            __syncwarp();
            if (qd == 0) {
                sm.l[r] = sm.l[r] * alpha + ps;
                sm.m[r] = mn;
            }
        }
        __syncthreads();
        {   /* O = O * alpha + P V, the warp's row block and its CB column blocks */
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> f;
            wmma::load_matrix_sync(f, &sm.u.t.scale[16 * rb][0], 16, wmma::mem_row_major);
#pragma unroll
            for (int c = 0; c < CB; c++) {
#pragma unroll
                for (int e = 0; e < f.num_elements; e++) o[c].x[e] *= f.x[e];
            }
#pragma unroll
            for (int kk = 0; kk < TC_AK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, reinterpret_cast<const __half*>(&sm.u.t.p[16 * rb][kk]), TC_AK + 8);
#pragma unroll
                for (int c = 0; c < CB; c++) {
                    const int cb = (warp & 1) * CB + c;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                    wmma::load_matrix_sync(b, reinterpret_cast<const __half*>(&sm.u.t.v[kk][16 * cb]), D + 8);
                    wmma::mma_sync(o[c], a, b, o[c]);
                }
            }
        }
    }
    __syncthreads(); /* the last tile is done with: O may take its place */
#pragma unroll
    for (int c = 0; c < CB; c++) {
        const int cb = (warp & 1) * CB + c;
        wmma::store_matrix_sync(&sm.u.o[16 * rb][16 * cb], o[c], D + 4, wmma::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < TC_AQ * D; i += THREADS) {
        const int r = i / D, d = i % D;
        if (r < rows) att[(size_t)(t0 + r) * q_dim + (size_t)h * D + d] = sm.u.o[r][d] / sm.l[r];
    }
#endif
}

/* --- A prompt, many tokens at once --- */

/* Row t of x is token t's embedding row, widened to float32. */
template <vitna_dtype_t DT>
__global__ void embed_rows_kernel(const void* __restrict__ table, const int32_t* __restrict__ tokens, int hidden, float* __restrict__ x) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) x[(size_t)t * hidden + i] = widen_at<DT>(row_at<DT>(table, tokens[t], hidden), i);
}

/* Row t of y is x's row t through RMSNorm, as kernels.c's vitna_rmsnorm: a block a row. */
__global__ void rmsnorm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps) {
    __shared__ float red[WARPS];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += THREADS) ss = fmaf(xr[i], xr[i], ss);
    ss = block_sum(ss, red);
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += THREADS) yr[i] = xr[i] * inv * w[i];
}

/* Weights i to i + 3 of a row, widened to float32 exactly; i is a multiple
 * of 4. A block format's four come from widen_at, one at a time. */
template <vitna_dtype_t DT>
__device__ __forceinline__ void load4(const void* row, int i, float out[4]) {
#pragma unroll
    for (int k = 0; k < 4; k++) out[k] = widen_at<DT>(row, i + k);
}

template <>
__device__ __forceinline__ void load4<VITNA_DTYPE_F32>(const void* row, int i, float out[4]) {
    const float4 p = static_cast<const float4*>(row)[i / 4];
    out[0] = p.x; out[1] = p.y; out[2] = p.z; out[3] = p.w;
}

template <>
__device__ __forceinline__ void load4<VITNA_DTYPE_BF16>(const void* row, int i, float out[4]) {
    const uint2 p = static_cast<const uint2*>(row)[i / 4];
    out[0] = bf16_low(p.x); out[1] = bf16_high(p.x);
    out[2] = bf16_low(p.y); out[3] = bf16_high(p.y);
}

template <>
__device__ __forceinline__ void load4<VITNA_DTYPE_F16>(const void* row, int i, float out[4]) {
    const uint2 p = static_cast<const uint2*>(row)[i / 4];
    out[0] = half_to_float((unsigned short)(p.x & 0xffffu)); out[1] = half_to_float((unsigned short)(p.x >> 16));
    out[2] = half_to_float((unsigned short)(p.y & 0xffffu)); out[3] = half_to_float((unsigned short)(p.y >> 16));
}

/* Y = X W^T for T rows of X: y[t][n] is the sum over k of x[t][k] * W[n][k],
 * W's rows being its outputs, as the checkpoint stores it. With add, the sums
 * are added to Y instead: the residual add after a projection. Row t of X is
 * at X + t * ldx and of Y at Y + t * ldy. A block computes a GEMM_BM x
 * GEMM_BN tile of Y, each of its 256 threads 4 x 4 of it, taking GEMM_BK of
 * the inner dimension at a time through shared memory, and loading the next
 * GEMM_BK into registers while it multiplies the last. Every output sums its
 * products in order of k, whatever T is. K is a multiple of GEMM_BK. */
template <vitna_dtype_t DT>
__global__ void gemm_kernel(const float* __restrict__ X, int ldx, const void* __restrict__ W, float* __restrict__ Y, int ldy,
                            int T, int N, int K, int add) {
    __shared__ __align__(16) float xs[GEMM_BK][GEMM_BM + 4];
    __shared__ __align__(16) float ws[GEMM_BK][GEMM_BN + 4];
    const int tid = threadIdx.x;
    const int tx = tid & 15, ty = tid >> 4;
    const int t0 = blockIdx.y * GEMM_BM, n0 = blockIdx.x * GEMM_BN;
    const int lr = tid >> 2, lk = (tid & 3) * 4; /* the row and the four k this thread loads */
    const bool xrow = t0 + lr < T, wrow = n0 + lr < N;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    }
    float4 xv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float wv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const void* wr = wrow ? row_at<DT>(W, n0 + lr, K) : W;
    if (xrow) xv = *reinterpret_cast<const float4*>(X + (size_t)(t0 + lr) * ldx + lk);
    if (wrow) load4<DT>(wr, lk, wv);
    for (int k0 = 0; k0 < K; k0 += GEMM_BK) {
        xs[lk][lr] = xv.x;
        xs[lk + 1][lr] = xv.y;
        xs[lk + 2][lr] = xv.z;
        xs[lk + 3][lr] = xv.w;
        ws[lk][lr] = wv[0];
        ws[lk + 1][lr] = wv[1];
        ws[lk + 2][lr] = wv[2];
        ws[lk + 3][lr] = wv[3];
        __syncthreads();
        if (k0 + GEMM_BK < K) {
            if (xrow) xv = *reinterpret_cast<const float4*>(X + (size_t)(t0 + lr) * ldx + k0 + GEMM_BK + lk);
            if (wrow) load4<DT>(wr, k0 + GEMM_BK + lk, wv);
        }
#pragma unroll
        for (int kk = 0; kk < GEMM_BK; kk++) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[kk][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[kk][tx * 4]);
            const float av[4] = { a.x, a.y, a.z, a.w };
            const float bv[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int t = t0 + ty * 4 + i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int n = n0 + tx * 4 + j;
            if (n < N) {
                float* y = Y + (size_t)t * ldy + n;
                *y = add ? *y + acc[i][j] : acc[i][j];
            }
        }
    }
}

/* Y = X W^T for a few tokens, each output summed exactly as row_dot sums it
 * for one token: lane l takes chunks l, l + 32, ... of eight weights, and the
 * warp adds its lanes in warp_sum's tree. So each output is, bit for bit,
 * the one a step's projection gives for the same input row. Block (x, y) takes TB tokens from x * TB and warp w
 * the MR outputs from (y * WARPS + w) * MR. X comes through shared memory 32
 * chunks at a time, in two planes of float4 so that the lanes read
 * consecutive addresses, and each lane keeps MR * TB partial sums, reduced at
 * the end 32 at a time by a transposing butterfly: after it, lane l holds sum
 * l of the group, added in warp_sum's order. add = 1 adds into Y. */
template <vitna_dtype_t DT, int MR, int TB>
__global__ void gemm_few_kernel(const float* __restrict__ X, int ldx, const void* __restrict__ W, float* __restrict__ Y, int ldy,
                                int T, int N, int K, int add) {
    __shared__ float4 lo[TB][32], hi[TB][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t0 = blockIdx.x * TB, n0 = (blockIdx.y * WARPS + warp) * MR;
    const int chunks = K / 8;
    float acc[MR * TB];
#pragma unroll
    for (int i = 0; i < MR * TB; i++) acc[i] = 0.0f;
    for (int c0 = 0; c0 < chunks; c0 += 32) {
        __syncthreads(); /* the previous chunks have been read */
        for (int i = threadIdx.x; i < TB * 32; i += THREADS) {
            const int t = i / 32, c = i % 32;
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
            if (t0 + t < T && c0 + c < chunks) {
                const float4* xp = reinterpret_cast<const float4*>(X + (size_t)(t0 + t) * ldx) + 2 * (c0 + c);
                a = xp[0];
                b = xp[1];
            }
            lo[t][c] = a;
            hi[t][c] = b;
        }
        __syncthreads();
        const int c = c0 + lane;
        if (c < chunks) {
#pragma unroll
            for (int r = 0; r < MR; r++) {
                float wv[8];
                const int n = min(n0 + r, N - 1);
                load8<DT>(row_at<DT>(W, n, K), c, wv);
#pragma unroll
                for (int t = 0; t < TB; t++) {
                    const float4 a = lo[t][lane], b = hi[t][lane];
                    float s = acc[r * TB + t];
                    s = fmaf(wv[0], a.x, s);
                    s = fmaf(wv[1], a.y, s);
                    s = fmaf(wv[2], a.z, s);
                    s = fmaf(wv[3], a.w, s);
                    s = fmaf(wv[4], b.x, s);
                    s = fmaf(wv[5], b.y, s);
                    s = fmaf(wv[6], b.z, s);
                    s = fmaf(wv[7], b.w, s);
                    acc[r * TB + t] = s;
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < MR * TB; g += 32) {
        float v[32];
#pragma unroll
        for (int i = 0; i < 32; i++) v[i] = g + i < MR * TB ? acc[g + i] : 0.0f;
#pragma unroll
        for (int s = 16, cnt = 32; s > 0; s >>= 1, cnt >>= 1) {
            const bool upper = lane & s;
#pragma unroll
            for (int i = 0; i < cnt / 2; i++) {
                const float send = upper ? v[i] : v[i + cnt / 2];
                const float keep = upper ? v[i + cnt / 2] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, s);
            }
        }
        const int idx = g + lane;
        if (idx < MR * TB) {
            const int r = idx / TB, t = idx % TB;
            if (t0 + t < T && n0 + r < N) {
                float* y = Y + (size_t)(t0 + t) * ldy + n0 + r;
                *y = add ? *y + v[0] : v[0];
            }
        }
    }
}

/* The half-split rotary embedding for T tokens at positions p0 onwards, as
 * rope in attn_in_kernel: every query head of row t of q, and every key head
 * of the cache's row p0 + t. */
__global__ void rope_rows_kernel(float* __restrict__ q, float* __restrict__ kc, const float* __restrict__ cos_all,
                                 const float* __restrict__ sin_all, int p0, int T, int n_heads, int n_kv_heads, int head_dim) {
    const int half = head_dim / 2;
    const int per_token = (n_heads + n_kv_heads) * half;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * per_token) return;
    const int t = idx / per_token, i = idx % per_token;
    const int h = i / half, j = i % half;
    const size_t pos = (size_t)p0 + t;
    const float c = cos_all[pos * half + j];
    const float s = sin_all[pos * half + j];
    float* v = h < n_heads ? q + (size_t)t * n_heads * head_dim + (size_t)h * head_dim
                           : kc + pos * n_kv_heads * head_dim + (size_t)(h - n_heads) * head_dim;
    const float a = v[j];
    const float b = v[j + half];
    v[j] = a * c - b * s;
    v[j + half] = b * c + a * s;
}

/* gate[i] = silu(gate[i]) * up[i] over n elements, as ops.c's vitna_silu_mul. */
__global__ void silu_mul_rows_kernel(float* __restrict__ gate, const float* __restrict__ up, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/* Causal attention for a prompt's tokens, tiled as a matrix product is, for
 * head_dim ATT_D. Block (x, h) takes query head h and ATT_BQ of the chunk's
 * tokens, the last tokens first, since they read the most positions. It goes
 * through the positions ATT_BK at a time, staging each tile's keys
 * (transposed) and values in shared memory once for all its rows, and reads
 * the next tile into registers while this one computes. Thread
 * (ty, tx) scores the ATT_RM rows from ATT_RM ty against the ATT_PX
 * positions from ATT_PX tx, masked after each row's own position, and keeps
 * dimensions 4 tx to 4 tx + 3 of those rows' weighted values. Each row keeps
 * its softmax as it goes, a running max and sum across the 16 threads that
 * share it, with the sum and the weighted values scaled by exp(old max - new
 * max) when the max moves, and the tile's weights go through shared memory to
 * the values' product. That is model.c's softmax, summed in another order,
 * and a row's sums run the same way whatever chunk it came in. */
#define ATT_D 64
#define ATT_RM 4
#define ATT_PX 2
#define ATT_BQ (16 * ATT_RM)
#define ATT_BK (16 * ATT_PX)
static_assert(THREADS == 256 && ATT_D == 64 && ATT_RM % 4 == 0 && (ATT_PX == 2 || ATT_PX == 4),
              "16 by 16 threads, each 4 dimensions, rows four at a time, positions two or four at a time");

/* The dynamic shared memory: the queries, transposed, ATT_D rows of ATT_BQ +
 * 4; a tile's keys, transposed, ATT_D rows of ATT_BK + 4; its values, ATT_BK
 * rows of ATT_D + 4; and its weights, ATT_BQ rows of ATT_BK + 4. */
#define ATT_SHARED \
    ((size_t)(ATT_D * (ATT_BQ + 4) + ATT_D * (ATT_BK + 4) + ATT_BK * (ATT_D + 4) + ATT_BQ * (ATT_BK + 4)) * sizeof(float))
static_assert(ATT_SHARED <= 48 * 1024, "within what a block gets without asking for more");

/* ATT_PX floats from shared memory, in one load. */
__device__ __forceinline__ void load_px(const float* p, float out[ATT_PX]) {
#if ATT_PX == 4
    const float4 v = *reinterpret_cast<const float4*>(p);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
#else
    const float2 v = *reinterpret_cast<const float2*>(p);
    out[0] = v.x;
    out[1] = v.y;
#endif
}

__device__ __forceinline__ void store_px(float* p, const float in[ATT_PX]) {
#if ATT_PX == 4
    *reinterpret_cast<float4*>(p) = make_float4(in[0], in[1], in[2], in[3]);
#else
    *reinterpret_cast<float2*>(p) = make_float2(in[0], in[1]);
#endif
}

/* A tile's keys and values come ATT_SLOTS float4s of each to a thread. */
#define ATT_SLOTS (ATT_BK * (ATT_D / 4) / THREADS)
static_assert(ATT_BK * (ATT_D / 4) % THREADS == 0, "a tile's float4s divide among the threads");

/* This thread's share of the tile at position k0, zeros past end: masked, and a weight of 0. */
__device__ __forceinline__ void fetch_tile(const float* __restrict__ kc, const float* __restrict__ vc, int k0, int end, int kv_dim,
                                           int kvh, int tid, float4 kr[ATT_SLOTS], float4 vr[ATT_SLOTS]) {
#pragma unroll
    for (int u = 0; u < ATT_SLOTS; u++) {
        const int i = tid + u * THREADS;
        const int j = i / (ATT_D / 4), c = i % (ATT_D / 4);
        kr[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        vr[u] = kr[u];
        if (k0 + j < end) {
            const size_t src = (size_t)(k0 + j) * kv_dim + (size_t)kvh * ATT_D + 4 * c;
            kr[u] = *reinterpret_cast<const float4*>(kc + src);
            vr[u] = *reinterpret_cast<const float4*>(vc + src);
        }
    }
}

__global__ void __launch_bounds__(THREADS) attention_tiled_kernel(const float* __restrict__ q, const float* __restrict__ kc,
                                                                  const float* __restrict__ vc, float* __restrict__ att, int p0,
                                                                  int T, int kv_dim, int q_dim, int group, float scale) {
    extern __shared__ float4 shared4[];
    const int QS = ATT_BQ + 4, KS = ATT_BK + 4, VS = ATT_D + 4;
    float* qs = reinterpret_cast<float*>(shared4); /* [ATT_D][QS] */
    float* ks = qs + ATT_D * QS;                   /* [ATT_D][KS] */
    float* vs = ks + ATT_D * KS;                   /* [ATT_BK][VS] */
    float* ps = vs + ATT_BK * VS;                  /* [ATT_BQ][KS] */
    const int h = blockIdx.y, kvh = h / group;
    const int t0 = (gridDim.x - 1 - blockIdx.x) * ATT_BQ; /* the block's first token in the chunk */
    const int rows = min(ATT_BQ, T - t0);
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int r0 = ty * ATT_RM;     /* the thread's first row */
    const int end = p0 + t0 + rows; /* the positions the block reads: 0 to end - 1 */

    float4 kr[ATT_SLOTS], vr[ATT_SLOTS];
    fetch_tile(kc, vc, 0, end, kv_dim, kvh, tid, kr, vr); /* the first tile, read while the queries are staged */

    for (int i = tid; i < ATT_BQ * (ATT_D / 4); i += THREADS) {
        const int r = i / (ATT_D / 4), c = i % (ATT_D / 4);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < rows) v = *reinterpret_cast<const float4*>(q + (size_t)(t0 + r) * q_dim + (size_t)h * ATT_D + 4 * c);
        qs[(4 * c) * QS + r] = v.x;
        qs[(4 * c + 1) * QS + r] = v.y;
        qs[(4 * c + 2) * QS + r] = v.z;
        qs[(4 * c + 3) * QS + r] = v.w;
    }

    float m[ATT_RM], l[ATT_RM], o[ATT_RM][4];
#pragma unroll
    for (int i = 0; i < ATT_RM; i++) {
        m[i] = NEG_INF;
        l[i] = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) o[i][k] = 0.0f;
    }
    for (int k0 = 0; k0 < end; k0 += ATT_BK) {
        __syncthreads(); /* the previous tile has been read, and the queries written */
#pragma unroll
        for (int u = 0; u < ATT_SLOTS; u++) {
            const int i = tid + u * THREADS;
            const int j = i / (ATT_D / 4), c = i % (ATT_D / 4);
            ks[(4 * c) * KS + j] = kr[u].x;
            ks[(4 * c + 1) * KS + j] = kr[u].y;
            ks[(4 * c + 2) * KS + j] = kr[u].z;
            ks[(4 * c + 3) * KS + j] = kr[u].w;
            *reinterpret_cast<float4*>(vs + j * VS + 4 * c) = vr[u];
        }
        __syncthreads();
        /* The next tile, in flight while this one computes. */
        if (k0 + ATT_BK < end) fetch_tile(kc, vc, k0 + ATT_BK, end, kv_dim, kvh, tid, kr, vr);

        float s[ATT_RM][ATT_PX];
#pragma unroll
        for (int i = 0; i < ATT_RM; i++) {
#pragma unroll
            for (int jj = 0; jj < ATT_PX; jj++) s[i][jj] = 0.0f;
        }
#pragma unroll 8
        for (int d = 0; d < ATT_D; d++) {
            float b[ATT_PX];
            load_px(ks + d * KS + ATT_PX * tx, b);
#pragma unroll
            for (int i4 = 0; i4 < ATT_RM; i4 += 4) {
                const float4 a = *reinterpret_cast<const float4*>(qs + d * QS + r0 + i4);
                const float av[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
                for (int i = 0; i < 4; i++) {
#pragma unroll
                    for (int jj = 0; jj < ATT_PX; jj++) s[i4 + i][jj] = fmaf(av[i], b[jj], s[i4 + i][jj]);
                }
            }
        }

        /* The running softmax of each row. A row with nothing valid yet keeps
         * a max of minus infinity, and its scale is then 1, not exp(nan). */
#pragma unroll
        for (int i = 0; i < ATT_RM; i++) {
            const int r = r0 + i;
            const int pos = p0 + t0 + r; /* the row's own position */
            float sc[ATT_PX];
            float mt = NEG_INF;
#pragma unroll
            for (int jj = 0; jj < ATT_PX; jj++) {
                const int kp = k0 + ATT_PX * tx + jj;
                sc[jj] = (r < rows && kp <= pos) ? s[i][jj] * scale : NEG_INF;
                mt = fmaxf(mt, sc[jj]);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
            const float mnew = fmaxf(m[i], mt);
            float e[ATT_PX], sum = 0.0f;
#pragma unroll
            for (int jj = 0; jj < ATT_PX; jj++) {
                e[jj] = sc[jj] == NEG_INF ? 0.0f : expf(sc[jj] - mnew);
                sum += e[jj];
            }
            store_px(ps + r * KS + ATT_PX * tx, e);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            const float a = mnew == m[i] ? 1.0f : expf(m[i] - mnew); /* 1 while the max stays, 0 at a row's first valid tile */
            l[i] = l[i] * a + sum;
            m[i] = mnew;
#pragma unroll
            for (int k = 0; k < 4; k++) o[i][k] *= a;
        }
        __syncthreads();

        /* The weighted values, four positions at a time: each row's four
         * weights in one load, the same for all 16 threads of the row. */
#pragma unroll 2
        for (int j = 0; j < ATT_BK; j += 4) {
            float4 v[4];
#pragma unroll
            for (int jj = 0; jj < 4; jj++) v[jj] = *reinterpret_cast<const float4*>(vs + (j + jj) * VS + tx * 4);
#pragma unroll
            for (int i = 0; i < ATT_RM; i++) {
                const float4 p = *reinterpret_cast<const float4*>(ps + (r0 + i) * KS + j);
                const float pv[4] = { p.x, p.y, p.z, p.w };
#pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    o[i][0] = fmaf(pv[jj], v[jj].x, o[i][0]);
                    o[i][1] = fmaf(pv[jj], v[jj].y, o[i][1]);
                    o[i][2] = fmaf(pv[jj], v[jj].z, o[i][2]);
                    o[i][3] = fmaf(pv[jj], v[jj].w, o[i][3]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < ATT_RM; i++) {
        const int r = r0 + i;
        if (r < rows) {
            const float4 out = make_float4(o[i][0] / l[i], o[i][1] / l[i], o[i][2] / l[i], o[i][3] / l[i]);
            *reinterpret_cast<float4*>(att + (size_t)(t0 + r) * q_dim + (size_t)h * ATT_D + tx * 4) = out;
        }
    }
}

/* --- Launches --- */

/* KERNEL<DT><<<...>>>(...), for the dtype of the matrix the kernel reads.
 * check_shapes refuses on load a model with a matrix in any other dtype, so
 * the last case is never reached; it stops the process rather than run
 * nothing and leave the output unwritten. */
#define LAUNCH(dtype, KERNEL, grid, shared, stream, ...)                                          \
    do {                                                                                          \
        switch (dtype) {                                                                          \
            case VITNA_DTYPE_F32: KERNEL<VITNA_DTYPE_F32><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break;   \
            case VITNA_DTYPE_BF16: KERNEL<VITNA_DTYPE_BF16><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_F16: KERNEL<VITNA_DTYPE_F16><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break;   \
            case VITNA_DTYPE_Q8_0: KERNEL<VITNA_DTYPE_Q8_0><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q2_K: KERNEL<VITNA_DTYPE_Q2_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q3_K: KERNEL<VITNA_DTYPE_Q3_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q4_K: KERNEL<VITNA_DTYPE_Q4_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q5_K: KERNEL<VITNA_DTYPE_Q5_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q6_K: KERNEL<VITNA_DTYPE_Q6_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            default: unreachable_dtype(dtype, #KERNEL);                                           \
        }                                                                                         \
    } while (0)

/* KERNEL<DT, DTV> for a layer's query and key dtype qk and value dtype v:
 * the two equal and a plain dtype, or each a block format. check_shapes
 * refuses any other pairing on load. */
#define LAUNCH_QKV_Q(KERNEL, A, v, grid, shared, stream, ...)                                     \
    switch (v) {                                                                                  \
        case VITNA_DTYPE_Q8_0: KERNEL<A, VITNA_DTYPE_Q8_0><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q2_K: KERNEL<A, VITNA_DTYPE_Q2_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q3_K: KERNEL<A, VITNA_DTYPE_Q3_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q4_K: KERNEL<A, VITNA_DTYPE_Q4_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q5_K: KERNEL<A, VITNA_DTYPE_Q5_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q6_K: KERNEL<A, VITNA_DTYPE_Q6_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        default: unreachable_dtype(v, #KERNEL);                                                   \
    }
#define LAUNCH_QKV(qk, v, KERNEL, grid, shared, stream, ...)                                      \
    do {                                                                                          \
        if ((qk) == (v) && (qk) == VITNA_DTYPE_F32) {                                             \
            KERNEL<VITNA_DTYPE_F32, VITNA_DTYPE_F32><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); \
        } else if ((qk) == (v) && (qk) == VITNA_DTYPE_BF16) {                                     \
            KERNEL<VITNA_DTYPE_BF16, VITNA_DTYPE_BF16><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); \
        } else if ((qk) == (v) && (qk) == VITNA_DTYPE_F16) {                                      \
            KERNEL<VITNA_DTYPE_F16, VITNA_DTYPE_F16><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); \
        } else {                                                                                  \
            switch (qk) {                                                                         \
                case VITNA_DTYPE_Q8_0: LAUNCH_QKV_Q(KERNEL, VITNA_DTYPE_Q8_0, v, grid, shared, stream, __VA_ARGS__) break; \
                case VITNA_DTYPE_Q2_K: LAUNCH_QKV_Q(KERNEL, VITNA_DTYPE_Q2_K, v, grid, shared, stream, __VA_ARGS__) break; \
                case VITNA_DTYPE_Q3_K: LAUNCH_QKV_Q(KERNEL, VITNA_DTYPE_Q3_K, v, grid, shared, stream, __VA_ARGS__) break; \
                case VITNA_DTYPE_Q4_K: LAUNCH_QKV_Q(KERNEL, VITNA_DTYPE_Q4_K, v, grid, shared, stream, __VA_ARGS__) break; \
                case VITNA_DTYPE_Q5_K: LAUNCH_QKV_Q(KERNEL, VITNA_DTYPE_Q5_K, v, grid, shared, stream, __VA_ARGS__) break; \
                case VITNA_DTYPE_Q6_K: LAUNCH_QKV_Q(KERNEL, VITNA_DTYPE_Q6_K, v, grid, shared, stream, __VA_ARGS__) break; \
                default: unreachable_dtype(qk, #KERNEL);                                          \
            }                                                                                     \
        }                                                                                         \
    } while (0)

static void unreachable_dtype(vitna_dtype_t dtype, const char* kernel) {
    fprintf(stderr, "%s has no instance for weights in %s, which loading should have refused\n", kernel, vitna_dtype_name(dtype));
    abort();
}

static inline bool dtype_uses_dp4a(vitna_dtype_t dtype) {
    return dtype == VITNA_DTYPE_Q8_0 || dtype == VITNA_DTYPE_Q4_K || dtype == VITNA_DTYPE_Q5_K || dtype == VITNA_DTYPE_Q6_K;
}

static inline size_t q8_1_shared_bytes(int n) {
    const size_t n_q = ((size_t)n + 15) & ~(size_t)15;
    const size_t n_g = (size_t)(n / 32);
    return (n_q + 2 * n_g * sizeof(float) + 15) & ~(size_t)15;
}

#define LAUNCH_DP4A(dtype, KERNEL, grid, shared, stream, ...)                                                 \
    do {                                                                                                      \
        switch (dtype) {                                                                                      \
            case VITNA_DTYPE_Q8_0: KERNEL<VITNA_DTYPE_Q8_0><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q4_K: KERNEL<VITNA_DTYPE_Q4_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q5_K: KERNEL<VITNA_DTYPE_Q5_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            case VITNA_DTYPE_Q6_K: KERNEL<VITNA_DTYPE_Q6_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
            default: unreachable_dtype(dtype, #KERNEL);                                                       \
        }                                                                                                     \
    } while (0)

#define LAUNCH_QKV_DP4A_V(KERNEL, A, v, grid, shared, stream, ...)                                            \
    switch (v) {                                                                                              \
        case VITNA_DTYPE_Q8_0: KERNEL<A, VITNA_DTYPE_Q8_0><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q4_K: KERNEL<A, VITNA_DTYPE_Q4_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q5_K: KERNEL<A, VITNA_DTYPE_Q5_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        case VITNA_DTYPE_Q6_K: KERNEL<A, VITNA_DTYPE_Q6_K><<<grid, THREADS, shared, stream>>>(__VA_ARGS__); break; \
        default: unreachable_dtype(v, #KERNEL);                                                               \
    }

#define LAUNCH_QKV_DP4A(qk, v, KERNEL, grid, shared, stream, ...)                                             \
    do {                                                                                                      \
        switch (qk) {                                                                                         \
            case VITNA_DTYPE_Q8_0: LAUNCH_QKV_DP4A_V(KERNEL, VITNA_DTYPE_Q8_0, v, grid, shared, stream, __VA_ARGS__) break; \
            case VITNA_DTYPE_Q4_K: LAUNCH_QKV_DP4A_V(KERNEL, VITNA_DTYPE_Q4_K, v, grid, shared, stream, __VA_ARGS__) break; \
            case VITNA_DTYPE_Q5_K: LAUNCH_QKV_DP4A_V(KERNEL, VITNA_DTYPE_Q5_K, v, grid, shared, stream, __VA_ARGS__) break; \
            case VITNA_DTYPE_Q6_K: LAUNCH_QKV_DP4A_V(KERNEL, VITNA_DTYPE_Q6_K, v, grid, shared, stream, __VA_ARGS__) break; \
            default: unreachable_dtype(qk, #KERNEL);                                                          \
        }                                                                                                     \
    } while (0)

/* Whether a layer's query and key dtype and its value dtype pair as
 * LAUNCH_QKV instantiates them. */
static bool qkv_pairs(vitna_dtype_t qk, vitna_dtype_t v) {
    if (vitna_dtype_is_block(qk) && vitna_dtype_is_block(v)) return true;
    return qk == v && (qk == VITNA_DTYPE_F32 || qk == VITNA_DTYPE_BF16 || qk == VITNA_DTYPE_F16);
}

/* Whether the kernels have an instance for a matrix in dtype. */
static bool known_dtype(vitna_dtype_t dtype) {
    return dtype == VITNA_DTYPE_F32 || dtype == VITNA_DTYPE_BF16 || dtype == VITNA_DTYPE_F16 || vitna_dtype_is_block(dtype);
}

static unsigned int blocks_for(size_t n, size_t per_block) {
    return (unsigned int)((n + per_block - 1) / per_block);
}

/* Blocks for work done a warp per unit: one unit per warp, up to the cap,
 * past which each warp takes several. */
static unsigned int grid_for(const struct vitna_cuda_model* g, int units) {
    const unsigned int blocks = blocks_for((size_t)units, WARPS);
    return blocks < (unsigned int)g->max_blocks ? blocks : (unsigned int)g->max_blocks;
}

/* Attention's dynamic shared memory: the group's queries, and a slice's
 * scores at the longest. A slice is at most ATTENTION_MIN_SLICE positions
 * until every split is in use, and ctx / ATTENTION_SPLITS after. */
/* Whether a long context runs in its own arithmetic here (attention_long_kernel):
 * for a mixture of experts, whose head size and group its kernels take. */
static bool long_capable(const struct vitna_cuda_model* g) {
    return g->moe && (g->head_dim == 64 || g->head_dim == 128) && g->n_heads / g->n_kv_heads <= 16;
}

/* The most positions a row attention_kernel takes attends to. */
static int attention_reach(const struct vitna_cuda_model* g) {
    return long_capable(g) && g->long_from < g->ctx ? g->long_from : g->ctx;
}

static size_t attention_shared(const struct vitna_cuda_model* g) {
    const size_t group = (size_t)(g->n_heads / g->n_kv_heads);
    size_t per = ((size_t)attention_reach(g) + ATTENTION_SPLITS - 1) / ATTENTION_SPLITS;
    if (per < ATTENTION_MIN_SLICE) per = ATTENTION_MIN_SLICE;
    return group * ((size_t)g->head_dim + per) * sizeof(float);
}

/* Layer l's key-value cache, where its attention reads and writes it: the
 * device's own, or for a layer kept in host memory the staging copy, which
 * stage_kv fills first. */
static void layer_cache(const struct vitna_cuda_model* g, int l, float** kc, float** vc) {
    const size_t layer = (size_t)g->seqs * g->ctx * g->n_kv_heads * g->head_dim;
    if (l < g->kv_layers) {
        *kc = g->k_cache + (size_t)l * layer;
        *vc = g->v_cache + (size_t)l * layer;
    } else {
        *kc = g->k_stage;
        *vc = g->v_stage;
    }
}

/* For a layer whose cache is in host memory, the copies around its
 * attention, on the model's stream: in, what the n rows will read, which in
 * each sequence is every position before the rows' first, or when the rows
 * are not one apart, every position to their last; out, the positions from
 * their first to their last, which they wrote. A position they write is
 * copied in only when it lies between two of them, and then back unchanged
 * or as written. */
static cudaError_t stage_kv(const struct vitna_cuda_model* g, int l, const row_t* rows, int n, bool in) {
    if (l < g->kv_layers) return cudaSuccess;
    const size_t kv_dim = (size_t)g->n_kv_heads * g->head_dim, seq_stride = (size_t)g->ctx * kv_dim;
    const size_t hl = (size_t)(l - g->kv_layers);
    float* hk = g->k_host + hl * g->seqs * seq_stride;
    float* hv = g->v_host + hl * g->seqs * seq_stride;
    for (int s = 0; s < g->seqs; s++) {
        g->s_lo[s] = INT_MAX;
        g->s_hi[s] = -1;
        g->s_n[s] = 0;
    }
    for (int i = 0; i < n; i++) {
        const int s = rows[i].seq;
        if (rows[i].pos < g->s_lo[s]) g->s_lo[s] = rows[i].pos;
        if (rows[i].pos > g->s_hi[s]) g->s_hi[s] = rows[i].pos;
        g->s_n[s]++;
    }
    cudaError_t e = cudaSuccess;
    for (int s = 0; e == cudaSuccess && s < g->seqs; s++) {
        if (g->s_n[s] == 0) continue;
        const bool apart = g->s_n[s] != g->s_hi[s] - g->s_lo[s] + 1;
        const size_t from = in ? 0 : (size_t)g->s_lo[s];
        const size_t to = in ? (size_t)(apart ? g->s_hi[s] + 1 : g->s_lo[s]) : (size_t)g->s_hi[s] + 1;
        if (to <= from) continue;
        const size_t off = (size_t)s * seq_stride + from * kv_dim, bytes = (to - from) * kv_dim * sizeof(float);
        const cudaMemcpyKind kind = in ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        e = cudaMemcpyAsync(in ? g->k_stage + off : hk + off, in ? hk + off : g->k_stage + off, bytes, kind, g->stream);
        if (e == cudaSuccess) e = cudaMemcpyAsync(in ? g->v_stage + off : hv + off, in ? hv + off : g->v_stage + off, bytes, kind, g->stream);
    }
    return e;
}

/* attention_long_kernel for k rows, at most MULTI_MAX, of which the most
 * positions any attends to is n_max: rows and q, att from the first. */
static void launch_attention_long(const struct vitna_cuda_model* g, int k, int n_max, const float* q, const float* kc, const float* vc,
                                  float* att, const row_t* rows, int split_out) {
    const int group = g->n_heads / g->n_kv_heads, kv_dim = g->n_kv_heads * g->head_dim;
    const dim3 grid(k, g->n_kv_heads, (n_max + LONG_CHUNK - 1) / LONG_CHUNK);
    const unsigned int threads = 16 * (group + (group & 1));
    const size_t seq_stride = (size_t)g->ctx * kv_dim;
    if (g->head_dim == 128) {
        attention_long_kernel<128><<<grid, threads, 0, g->stream>>>(q, kc, vc, att, g->lpart_m, g->lpart_l, g->lpart_o, g->done, rows, seq_stride,
                                                                    kv_dim, group, g->chunks_max, g->scale, split_out);
    } else {
        attention_long_kernel<64><<<grid, threads, 0, g->stream>>>(q, kc, vc, att, g->lpart_m, g->lpart_l, g->lpart_o, g->done, rows, seq_stride,
                                                                   kv_dim, group, g->chunks_max, g->scale, split_out);
    }
}

/* --precision fast: tc_attention_rows_kernel for a run of nr rows of
 * sequence seq from position p_first, q and att from the run's first row. */
static void launch_tc_attention_rows(const struct vitna_cuda_model* g, int nr, int seq, int p_first, const float* q, const float* kc,
                                     const float* vc, float* att) {
    const int group = g->n_heads / g->n_kv_heads, kv_dim = g->n_kv_heads * g->head_dim, q_dim = g->n_heads * g->head_dim;
    const size_t at = (size_t)seq * g->ctx * kv_dim;
    const dim3 grid(blocks_for((size_t)nr, TC_AQ), g->n_heads);
    if (g->head_dim == 128) {
        tc_attention_rows_kernel<128><<<grid, THREADS, sizeof(tc_att_smem_t<128>), g->stream>>>(q, kc + at, vc + at, att, p_first, nr, kv_dim,
                                                                                               q_dim, group, g->scale);
    } else {
        tc_attention_rows_kernel<64><<<grid, THREADS, sizeof(tc_att_smem_t<64>), g->stream>>>(q, kc + at, vc + at, att, p_first, nr, kv_dim,
                                                                                             q_dim, group, g->scale);
    }
}

/* attention_long_rows_kernel for a run of nr rows of sequence seq from
 * position p_first: q and att from the run's first row. */
static void launch_attention_long_rows(const struct vitna_cuda_model* g, int nr, int seq, int p_first, const float* q, const float* kc,
                                       const float* vc, float* att, int split_out) {
    const int group = g->n_heads / g->n_kv_heads, kv_dim = g->n_kv_heads * g->head_dim, q_dim = g->n_heads * g->head_dim;
    const size_t at = (size_t)seq * g->ctx * kv_dim;
    const dim3 grid((nr + LONG_BQ - 1) / LONG_BQ, g->n_heads);
    if (g->head_dim == 128) {
        attention_long_rows_kernel<128><<<grid, THREADS, LONG_ROWS_SHARED(128), g->stream>>>(q, kc + at, vc + at, att, p_first, nr, kv_dim, q_dim,
                                                                                             group, g->scale, split_out);
    } else {
        attention_long_rows_kernel<64><<<grid, THREADS, LONG_ROWS_SHARED(64), g->stream>>>(q, kc + at, vc + at, att, p_first, nr, kv_dim, q_dim,
                                                                                           group, g->scale, split_out);
    }
}

/* Layer l's attention for the token g->rows names, in model.c's order: RMSNorm
 * and the query, key and value projections, QK-norm where the model has it,
 * the rotary embedding, attention over the cache, and the output projection
 * added to the residual. */
/* Layer L's QK-norm and rotation for n rows of q and k_raw, the keys into
 * the cache: across the heads (qk_norm_rope_kernel) or a head at a time
 * (qk_head_norm_rope_kernel), as the model normalizes them. */
static void enqueue_qk_norm(const struct vitna_cuda_model* g, cudaStream_t s, const dlayer_t* L, float* q, const float* k_raw, float* kc,
                            const row_t* rows, size_t seq_stride, int n) {
    const int hd = g->head_dim;
    const size_t q_dim = (size_t)g->n_heads * hd, kv_dim = (size_t)g->n_kv_heads * hd;
    if (g->qk_head_norm) {
        qk_head_norm_rope_kernel<<<dim3(g->n_heads + g->n_kv_heads, n), THREADS, (size_t)hd * sizeof(float), s>>>(
            q, k_raw, kc, L->q_norm, L->k_norm, g->eps, g->cos_t, g->sin_t, rows, seq_stride, g->n_heads, g->n_kv_heads, hd);
    } else {
        qk_norm_rope_kernel<<<dim3(2, n), THREADS, (q_dim > kv_dim ? q_dim : kv_dim) * sizeof(float), s>>>(
            q, k_raw, kc, L->q_norm, L->k_norm, g->eps, g->cos_t, g->sin_t, rows, seq_stride, g->n_heads, g->n_kv_heads, hd);
    }
}

/* n is the positions the token attends to, its position plus one, or 0
 * where the host does not know it (a dense model's captured graph, whose
 * rows never take a long context's arithmetic). */
static void enqueue_attention(const struct vitna_cuda_model* g, int l, int n) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden, hd = g->head_dim, half = hd / 2;
    const int q_dim = g->n_heads * hd, kv_dim = g->n_kv_heads * hd;
    const int group = g->n_heads / g->n_kv_heads;
    const size_t seq_stride = (size_t)g->ctx * kv_dim;
    const dlayer_t* L = &g->layers[l];
    float *kc, *vc;
    layer_cache(g, l, &kc, &vc);

    LAUNCH_QKV(L->q.dtype, L->v.dtype, attn_in_kernel, grid_for(g, (g->n_heads + g->n_kv_heads) * half + kv_dim / 2), (size_t)H * sizeof(float),
               s, g->x, L->attn_norm, g->eps, L->q.w, L->k.w, L->v.w, g->q, kc, vc, g->cos_t, g->sin_t, g->rows, seq_stride, H, g->n_heads,
               g->n_kv_heads, hd, L->q_norm ? g->k_raw : (float*)NULL);
    if (L->q_norm) enqueue_qk_norm(g, s, L, g->q, g->k_raw, kc, g->rows, seq_stride, 1);
    if (n > attention_reach(g)) {
        launch_attention_long(g, 1, n, g->q, kc, vc, g->att, g->rows, 0);
    } else {
        attention_kernel<<<dim3(1, g->n_kv_heads, ATTENTION_SPLITS), THREADS, attention_shared(g), s>>>(
            g->q, kc, vc, g->att, g->part_m, g->part_l, g->part_o, g->done, g->rows, seq_stride, hd, kv_dim, group, g->scale, 0, attention_reach(g));
    }
    LAUNCH(L->o.dtype, matvec_add_kernel, grid_for(g, H), 0, s, L->o.w, g->att, g->x, H, q_dim);
}

/* The embedding and every layer, in model.c's order. Captured once, into g->body. */
static void enqueue_body(const struct vitna_cuda_model* g) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden;
    const size_t norm_shared = (size_t)H * sizeof(float);
    const unsigned int mlp_in_blocks = grid_for(g, g->intermediate);
    const unsigned int out_blocks = grid_for(g, H);
    const unsigned int embed_blocks = blocks_for((size_t)H, THREADS);

    if (g->holds_embed) {
        LAUNCH(g->embed.dtype, embed_kernel, embed_blocks, 0, s, g->embed.w, g->rows, H, g->x);
    }
    for (int l = 0; l < g->n_layers; l++) {
        const dlayer_t* L = &g->layers[l];
        enqueue_attention(g, l, 0);
        LAUNCH(L->gate.dtype, mlp_in_kernel, mlp_in_blocks, norm_shared, s, g->x, L->mlp_norm, g->eps, L->gate.w, L->up.w, g->act, H, g->intermediate);
        LAUNCH(L->down.dtype, matvec_add_kernel, out_blocks, 0, s, L->down.w, g->act, g->x, H, g->intermediate);
    }
}

/* The final RMSNorm and the output projection of the row at x, into g->logits. */
static void enqueue_head_of(const struct vitna_cuda_model* g, const float* x) {
    LAUNCH(g->lm_head.dtype, head_kernel, grid_for(g, g->vocab), (size_t)g->hidden * sizeof(float), g->stream,
           x, g->final_norm, g->eps, g->lm_head.w, g->logits, g->hidden, g->vocab);
}

/* The head of a step. Captured once, into g->head. */
static void enqueue_head(const struct vitna_cuda_model* g) {
    enqueue_head_of(g, g->x);
}

/* The head of a static-resident MoE step: hardware dp4a quantized matvec when
 * --precision fast and the output dtype supports Q8_1 x quantized dp4a, fast
 * factored FP32 otherwise, and exact in --precision exact. */
static void enqueue_moe_static_head(const struct vitna_cuda_model* g) {
    if (g->fast) {
        if (dtype_uses_dp4a(g->lm_head.dtype) && g->hidden % 32 == 0) {
            const size_t q8_bytes = q8_1_shared_bytes(g->hidden);
            norm_to_q8_1_global_kernel<<<1, THREADS, 0, g->stream>>>(g->x, g->final_norm, g->hidden, g->eps, g->d_q8_vec);
            LAUNCH_DP4A(g->lm_head.dtype, head_dp4a_kernel, grid_for(g, (g->vocab + 1) / 2), q8_bytes, g->stream,
                        g->d_q8_vec, (int)(q8_bytes / sizeof(float4)), g->lm_head.w, g->logits, g->hidden, g->vocab);
        } else {
            LAUNCH(g->lm_head.dtype, head_fast_kernel, grid_for(g, g->vocab), (size_t)g->hidden * sizeof(float), g->stream,
                   g->x, g->final_norm, g->eps, g->lm_head.w, g->logits, g->hidden, g->vocab);
        }
    } else {
        enqueue_head_of(g, g->x);
    }
}

/* Single-token dense MLP inside a mixed MoE model (bit-exact with multi-row). */
static void enqueue_dense_mlp_step(const struct vitna_cuda_model* g, const dlayer_t* L) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden, I_d = L->gate.rows;
    LAUNCH(L->gate.dtype, mlp_in_exact_kernel, grid_for(g, I_d), (size_t)H * sizeof(float), s, g->x, L->mlp_norm, g->eps,
           L->gate.w, L->up.w, g->act, H, I_d);
    LAUNCH(L->down.dtype, matvec_add_scaled_kernel, grid_for(g, H), 0, s, L->down.w, g->act, g->x, (const float*)NULL, H, I_d);
}

/* Pre-routed shared expert gate/up (and optional scalar gate) while g->x is still pre-MLP. */
static void enqueue_shared_expert_step_pre(const struct vitna_cuda_model* g, const dlayer_t* L) {
    if (!L->has_shared_expert) return;
    const cudaStream_t s = g->stream;
    const int H = g->hidden, I_sh = L->sh_gate.rows;
    LAUNCH(L->sh_gate.dtype, mlp_in_exact_kernel, grid_for(g, I_sh), (size_t)H * sizeof(float), s, g->x, L->mlp_norm, g->eps,
           L->sh_gate.w, L->sh_up.w, g->act, H, I_sh);
    if (L->has_shared_gate) {
        LAUNCH(L->sh_gate_inp.dtype, shared_gate_scalar_kernel, 1, (size_t)H * sizeof(float), s, g->x, L->mlp_norm, g->eps,
               L->sh_gate_inp.w, g->sh_gate_buf, H);
    }
}

/* Post-routed shared expert down projection added into g->x after routed experts finish. */
static void enqueue_shared_expert_step_post(const struct vitna_cuda_model* g, const dlayer_t* L) {
    if (!L->has_shared_expert) return;
    const cudaStream_t s = g->stream;
    const int H = g->hidden, I_sh = L->sh_gate.rows;
    LAUNCH(L->sh_down.dtype, matvec_add_scaled_kernel, grid_for(g, H), 0, s, L->sh_down.w, g->act, g->x,
           L->has_shared_gate ? g->sh_gate_buf : (const float*)NULL, H, I_sh);
}

/* Multi-row dense MLP or shared expert from split r_xn, adding directly into r_x. */
static void enqueue_dense_mlp_rows(const struct vitna_cuda_model* g, const dlayer_t* L, int nn, bool is_shared) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden;
    const dmat_t* gm = is_shared ? &L->sh_gate : &L->gate;
    const dmat_t* um = is_shared ? &L->sh_up : &L->up;
    const dmat_t* dm = is_shared ? &L->sh_down : &L->down;
    const int I_m = gm->rows;
    const unsigned int row_groups = blocks_for((size_t)nn, MULTI_MAX);
    LAUNCH(gm->dtype, experts_in_rows_kernel, dim3(grid_for(g, I_m / 2), row_groups), 0, s, g->r_xn, gm->w, um->w, g->r_act, H, I_m, nn);
    const float* scales = NULL;
    if (is_shared && L->has_shared_gate) {
        LAUNCH(L->sh_gate_inp.dtype, shared_gate_rows_kernel, dim3(1, row_groups), 0, s, g->r_xn, L->sh_gate_inp.w, g->sh_gate_buf, H, nn);
        scales = g->sh_gate_buf;
    }
    LAUNCH(dm->dtype, dense_down_add_rows_kernel, dim3(grid_for(g, H), row_groups), 0, s, g->r_act, dm->w, g->r_x, scales, H, I_m, nn);
}

/* One layer of a static-resident MoE step: attention, router, on-device expert
 * selection, and static-resident expert MLP (plus optional shared expert, or dense MLP) with zero host synchronization. */
static void enqueue_moe_static_layer(const struct vitna_cuda_model* g, int l, int attn_n) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden, I = g->intermediate, E = g->n_experts, K = g->n_used;
    const int hd = g->head_dim, half = hd / 2;
    const int q_dim = g->n_heads * hd, kv_dim = g->n_kv_heads * hd;
    const int group = g->n_heads / g->n_kv_heads;
    const size_t seq_stride = (size_t)g->ctx * kv_dim;
    const dlayer_t* L = &g->layers[l];
    float *kc, *vc;
    layer_cache(g, l, &kc, &vc);

    const unsigned int attn_units = (unsigned int)((g->n_heads + g->n_kv_heads) * half + kv_dim / 2);
    if (g->fast && dtype_uses_dp4a(L->q.dtype) && dtype_uses_dp4a(L->v.dtype) && H % 32 == 0) {
        const size_t q8_h = q8_1_shared_bytes(H);
        norm_to_q8_1_global_kernel<<<1, THREADS, 0, s>>>(g->x, L->attn_norm, H, g->eps, g->d_q8_vec);
        LAUNCH_QKV_DP4A(L->q.dtype, L->v.dtype, attn_in_dp4a_kernel, grid_for(g, (int)attn_units), q8_h, s,
                        g->d_q8_vec, (int)(q8_h / sizeof(float4)), L->q.w, L->k.w, L->v.w, g->q, kc, vc, g->cos_t, g->sin_t, g->rows,
                        seq_stride, H, g->n_heads, g->n_kv_heads, hd, L->q_norm ? g->k_raw : (float*)NULL);
    } else {
        LAUNCH_QKV(L->q.dtype, L->v.dtype, attn_in_kernel, grid_for(g, (int)attn_units), (size_t)H * sizeof(float),
                   s, g->x, L->attn_norm, g->eps, L->q.w, L->k.w, L->v.w, g->q, kc, vc, g->cos_t, g->sin_t, g->rows, seq_stride, H, g->n_heads,
                   g->n_kv_heads, hd, L->q_norm ? g->k_raw : (float*)NULL);
    }
    if (L->q_norm) enqueue_qk_norm(g, s, L, g->q, g->k_raw, kc, g->rows, seq_stride, 1);
    if (attn_n > attention_reach(g)) {
        launch_attention_long(g, 1, attn_n, g->q, kc, vc, g->att, g->rows, 0);
    } else {
        attention_kernel<<<dim3(1, g->n_kv_heads, ATTENTION_SPLITS), THREADS, attention_shared(g), s>>>(
            g->q, kc, vc, g->att, g->part_m, g->part_l, g->part_o, g->done, g->rows, seq_stride, hd, kv_dim, group, g->scale, 0, attention_reach(g));
    }
    if (g->fast && dtype_uses_dp4a(L->o.dtype) && q_dim % 32 == 0) {
        const size_t q8_q = q8_1_shared_bytes(q_dim);
        vec_to_q8_1_global_kernel<<<1, THREADS, 0, s>>>(g->att, q_dim, g->d_q8_vec);
        LAUNCH_DP4A(L->o.dtype, matvec_add_dp4a_kernel, grid_for(g, (H + 1) / 2), q8_q, s, L->o.w, g->d_q8_vec,
                    (int)(q8_q / sizeof(float4)), g->x, H, q_dim);
    } else if (g->fast) {
        LAUNCH(L->o.dtype, matvec_add_fast_kernel, grid_for(g, H), 0, s, L->o.w, g->att, g->x, H, q_dim);
    } else {
        LAUNCH(L->o.dtype, matvec_add_kernel, grid_for(g, H), 0, s, L->o.w, g->att, g->x, H, q_dim);
    }

    if (!L->is_moe) {
        enqueue_dense_mlp_step(g, L);
        return;
    }

    LAUNCH(L->router.dtype, router_kernel, dim3(blocks_for((size_t)E, WARPS), 1), (size_t)H * sizeof(float), s, g->x, L->mlp_norm,
           L->router.w, L->mlp_norm, L->router.w, g->eps, g->router_out, H, E);
    moe_route_select_kernel<<<1, THREADS, 0, s>>>(g->router_out, L->router_bias, g->d_sel_ids, g->d_sel_w, E, K,
                                                  g->renormalize ? 1 : 0, g->sigmoid_routing ? 1 : 0, g->routed_scaling_factor);

    enqueue_shared_expert_step_pre(g, L);

    const expert_cache_t* ec = &g->ec;
    const unsigned char* base = ec->layer_base[l];
    const size_t stride = ec->layer_stride[l];
    const size_t* off = ec->part_off + 3 * (size_t)l;
    if (g->fast) {
        if (dtype_uses_dp4a(L->e_gu) && H % 32 == 0) {
            const size_t q8_h = q8_1_shared_bytes(H);
            norm_to_q8_1_global_kernel<<<1, THREADS, 0, s>>>(g->x, L->mlp_norm, H, g->eps, g->d_q8_vec);
            LAUNCH_DP4A(L->e_gu, experts_in_static_dp4a_kernel, grid_for(g, K * I), q8_h, s, g->d_q8_vec,
                        (int)(q8_h / sizeof(float4)), base, stride, off[1], g->d_sel_ids, K, g->moe_act, H, I);
        } else {
            LAUNCH(L->e_gu, experts_in_static_fast_kernel, grid_for(g, K * I), (size_t)H * sizeof(float), s, g->x, L->mlp_norm, g->eps,
                   base, stride, off[1], g->d_sel_ids, K, g->moe_act, H, I);
        }
        if (dtype_uses_dp4a(L->e_down) && I % 32 == 0) {
            const size_t q8_i = q8_1_shared_bytes(I);
            vec_to_q8_1_batch_kernel<<<K, THREADS, 0, s>>>(g->moe_act, I, g->d_q8_act, q8_i);
            LAUNCH_DP4A(L->e_down, experts_down_static_dp4a_kernel, grid_for(g, (H + 1) / 2), (size_t)K * q8_i, s,
                        g->d_q8_act, q8_i, base, stride, off[2], g->d_sel_ids, g->d_sel_w, K, g->x, H, I);
        } else {
            LAUNCH(L->e_down, experts_down_static_fast_kernel, grid_for(g, H), (size_t)I * sizeof(float), s, g->moe_act, base, stride, off[2],
                   g->d_sel_ids, g->d_sel_w, K, g->x, H, I);
        }
    } else {
        LAUNCH(L->e_gu, experts_in_static_kernel, grid_for(g, K * I), (size_t)H * sizeof(float), s, g->x, L->mlp_norm, g->eps,
               base, stride, off[1], g->d_sel_ids, K, g->moe_act, H, I);
        LAUNCH(L->e_down, experts_down_static_kernel, grid_for(g, H), (size_t)I * sizeof(float), s, g->moe_act, base, stride, off[2],
               g->d_sel_ids, g->d_sel_w, K, g->x, H, I);
    }

    enqueue_shared_expert_step_post(g, L);
}

/* Full static-resident MoE body (embedding + every local layer), capturable into g->body. */
static void enqueue_moe_static_body(const struct vitna_cuda_model* g) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden;
    if (g->holds_embed) {
        LAUNCH(g->embed.dtype, embed_kernel, blocks_for((size_t)H, THREADS), 0, s, g->embed.w, g->rows, H, g->x);
    }
    for (int l = 0; l < g->n_layers; l++) enqueue_moe_static_layer(g, l, 0);
}

/* g->capture_T rows at once, as g->rows name them: the embedding, every
 * layer and the head, as enqueue_body and enqueue_head run one token, with
 * the kernels for several (vitna_cuda_rows). Rows go in the prompt's
 * scratch: p_x, p_q, p_att, p_gate for the activations and p_logits for the
 * logits. Captured once for each count. */
static void enqueue_multi(const struct vitna_cuda_model* g) {
    const cudaStream_t s = g->stream;
    const int T = g->capture_T;
    const int H = g->hidden, hd = g->head_dim, half = hd / 2;
    const int q_dim = g->n_heads * hd, kv_dim = g->n_kv_heads * hd;
    const int group = g->n_heads / g->n_kv_heads;
    const size_t rows_shared = (size_t)T * H * sizeof(float);
    const unsigned int attn_in_blocks = grid_for(g, (g->n_heads + g->n_kv_heads) * half + kv_dim / 2);
    const unsigned int mlp_in_multi_blocks = grid_for(g, g->intermediate / 2); /* a warp takes two rows */
    const unsigned int out_blocks = grid_for(g, H);

    const size_t seq_stride = (size_t)g->ctx * kv_dim;

    if (g->holds_embed) {
        LAUNCH(g->embed.dtype, embed_multi_kernel, dim3(blocks_for((size_t)H, THREADS), T), 0, s, g->embed.w, g->rows, H, g->p_x);
    }
    for (int l = 0; l < g->n_layers; l++) {
        const dlayer_t* L = &g->layers[l];
        float* kc = g->k_cache + (size_t)l * g->seqs * seq_stride;
        float* vc = g->v_cache + (size_t)l * g->seqs * seq_stride;
        LAUNCH_QKV(L->q.dtype, L->v.dtype, attn_in_multi_kernel, attn_in_blocks, rows_shared, s, g->p_x, L->attn_norm, g->eps, L->q.w, L->k.w,
                   L->v.w, g->p_q, kc, vc, g->cos_t, g->sin_t, g->rows, seq_stride, H, g->n_heads, g->n_kv_heads, hd, T, T, (float*)NULL);
        attention_kernel<<<dim3(T, g->n_kv_heads, ATTENTION_SPLITS), THREADS, attention_shared(g), s>>>(
            g->p_q, kc, vc, g->p_att, g->part_m, g->part_l, g->part_o, g->done, g->rows, seq_stride, hd, kv_dim, group, g->scale, 1, g->ctx);
        LAUNCH(L->o.dtype, matvec_add_multi_kernel, out_blocks, 0, s, L->o.w, g->p_att, g->p_x, H, q_dim, T, T);
        LAUNCH(L->gate.dtype, mlp_in_multi_kernel, mlp_in_multi_blocks, rows_shared, s, g->p_x, L->mlp_norm, g->eps, L->gate.w, L->up.w, g->p_gate,
               H, g->intermediate, T);
        LAUNCH(L->down.dtype, matvec_add_multi_kernel, out_blocks, 0, s, L->down.w, g->p_gate, g->p_x, H, g->intermediate, T, T);
    }
    if (g->holds_head) {
        LAUNCH(g->lm_head.dtype, head_multi_kernel, grid_for(g, g->vocab), rows_shared, s, g->p_x, g->final_norm, g->eps, g->lm_head.w, g->p_logits,
               H, g->vocab, T, T);
    }
}

/* gemm_few_kernel<DT, FEW_MR, FEW_TB>, whose template takes two more arguments than LAUNCH passes. */
template <vitna_dtype_t DT>
static void launch_gemm_few(dim3 grid, cudaStream_t s, const float* X, int ldx, const void* W, float* Y, int ldy, int T, int N, int K, int add) {
    gemm_few_kernel<DT, FEW_MR, FEW_TB><<<grid, THREADS, 0, s>>>(X, ldx, W, Y, ldy, T, N, K, add);
}

/* Y = X W^T for T rows, on the model's stream: gemm_few_kernel for up to
 * FEW_TOKENS rows, which a tile of GEMM_BM would mostly leave empty, and
 * gemm_kernel for more. */
static void gemm(const struct vitna_cuda_model* g, const float* X, int ldx, const dmat_t* W, float* Y, int ldy, int T, int N, int K,
                 int add) {
    if (T <= FEW_TOKENS) {
        const dim3 few(blocks_for((size_t)T, FEW_TB), blocks_for((size_t)N, WARPS * FEW_MR));
        switch (W->dtype) {
            case VITNA_DTYPE_F32: launch_gemm_few<VITNA_DTYPE_F32>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_BF16: launch_gemm_few<VITNA_DTYPE_BF16>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_F16: launch_gemm_few<VITNA_DTYPE_F16>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_Q8_0: launch_gemm_few<VITNA_DTYPE_Q8_0>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_Q2_K: launch_gemm_few<VITNA_DTYPE_Q2_K>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_Q3_K: launch_gemm_few<VITNA_DTYPE_Q3_K>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_Q4_K: launch_gemm_few<VITNA_DTYPE_Q4_K>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_Q5_K: launch_gemm_few<VITNA_DTYPE_Q5_K>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            case VITNA_DTYPE_Q6_K: launch_gemm_few<VITNA_DTYPE_Q6_K>(few, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add); break;
            default: unreachable_dtype(W->dtype, "gemm_few_kernel");
        }
        return;
    }
    const dim3 grid(blocks_for((size_t)N, GEMM_BN), blocks_for((size_t)T, GEMM_BM));
    LAUNCH(W->dtype, gemm_kernel, grid, 0, g->stream, X, ldx, W->w, Y, ldy, T, N, K, add);
}

/* --precision fast: Y = X W^T for M rows, or Y += it with add, on the tensor cores. */
static void tc_gemm(const struct vitna_cuda_model* g, const float* X, int ldx, const dmat_t* W, float* Y, int ldy, int M, int N, int K,
                    int add) {
    const dim3 grid(blocks_for((size_t)N, TC_BN), blocks_for((size_t)M, TC_BM));
    LAUNCH(W->dtype, tc_gemm_kernel, grid, 0, g->stream, X, ldx, W->w, Y, ldy, M, N, K, add);
}

/* Whether a prompt can run many tokens at once: widths the matrix-matrix
 * product's GEMM_BK divides, and head_dim ATT_D, the attention kernel's. A
 * model that fails runs its prompts a token at a time. */
static bool prompt_batches(const struct vitna_cuda_model* g) {
    return g->hidden % GEMM_BK == 0 && g->intermediate % GEMM_BK == 0 && (g->n_heads * g->head_dim) % GEMM_BK == 0 &&
           g->head_dim == ATT_D;
}

/* A prompt's attention, for T tokens at positions p0 onwards. */
static void enqueue_prompt_attention(const struct vitna_cuda_model* g, const float* kc, const float* vc, int p0, int T) {
    const int group = g->n_heads / g->n_kv_heads;
    const int q_dim = g->n_heads * g->head_dim, kv_dim = g->n_kv_heads * g->head_dim;
    const dim3 tiles(blocks_for((size_t)T, ATT_BQ), g->n_heads);
    attention_tiled_kernel<<<tiles, THREADS, ATT_SHARED, g->stream>>>(g->p_q, kc, vc, g->p_att, p0, T, kv_dim, q_dim, group, g->scale);
}

/* The embedding and every layer for T tokens of a prompt, g->p_tokens[c0]
 * onwards, at positions p0 onwards of sequence seq, in model.c's order,
 * leaving the last layer's output in g->p_x. Their keys and values go into
 * that sequence's cache. */
static void enqueue_chunk(const struct vitna_cuda_model* g, int seq, size_t c0, int p0, int T) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden, I = g->intermediate, hd = g->head_dim;
    const int q_dim = g->n_heads * hd, kv_dim = g->n_kv_heads * hd;
    const unsigned int rope_blocks = blocks_for((size_t)T * (g->n_heads + g->n_kv_heads) * (hd / 2), THREADS);
    const unsigned int silu_blocks = blocks_for((size_t)T * I, THREADS);

    if (g->holds_embed) {
        LAUNCH(g->embed.dtype, embed_rows_kernel, dim3(blocks_for((size_t)H, THREADS), T), 0, s, g->embed.w, g->p_tokens + c0, H, g->p_x);
    }
    for (int l = 0; l < g->n_layers; l++) {
        const dlayer_t* L = &g->layers[l];
        float* kc = g->k_cache + ((size_t)l * g->seqs + seq) * g->ctx * kv_dim;
        float* vc = g->v_cache + ((size_t)l * g->seqs + seq) * g->ctx * kv_dim;

        rmsnorm_rows_kernel<<<T, THREADS, 0, s>>>(g->p_x, L->attn_norm, g->p_xn, H, g->eps);
        gemm(g, g->p_xn, H, &L->q, g->p_q, q_dim, T, q_dim, H, 0);
        gemm(g, g->p_xn, H, &L->k, kc + (size_t)p0 * kv_dim, kv_dim, T, kv_dim, H, 0);
        gemm(g, g->p_xn, H, &L->v, vc + (size_t)p0 * kv_dim, kv_dim, T, kv_dim, H, 0);
        rope_rows_kernel<<<rope_blocks, THREADS, 0, s>>>(g->p_q, kc, g->cos_t, g->sin_t, p0, T, g->n_heads, g->n_kv_heads, hd);
        enqueue_prompt_attention(g, kc, vc, p0, T);
        gemm(g, g->p_att, q_dim, &L->o, g->p_x, H, T, H, q_dim, 1);
        rmsnorm_rows_kernel<<<T, THREADS, 0, s>>>(g->p_x, L->mlp_norm, g->p_xn, H, g->eps);
        gemm(g, g->p_xn, H, &L->gate, g->p_gate, I, T, I, H, 0);
        gemm(g, g->p_xn, H, &L->up, g->p_up, I, T, I, H, 0);
        silu_mul_rows_kernel<<<silu_blocks, THREADS, 0, s>>>(g->p_gate, g->p_up, (size_t)T * I);
        gemm(g, g->p_gate, I, &L->down, g->p_x, H, T, H, I, 1);
    }
}

static cudaError_t capture(struct vitna_cuda_model* g, void (*enqueue)(const struct vitna_cuda_model*), cudaGraphExec_t* out) {
    cudaGraph_t graph = NULL;
    cudaError_t e = cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) return e;
    enqueue(g);
    e = cudaStreamEndCapture(g->stream, &graph);
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaGraphInstantiate(out, graph, 0);
    if (graph) cudaGraphDestroy(graph);
    return e;
}

/* --- Host side --- */

/* Every piece of the arena starts on a 256-byte boundary, as cudaMalloc's own blocks do. */
static size_t padded(size_t bytes) {
    return (bytes + 255) & ~(size_t)255;
}

typedef struct {
    unsigned char* next;
} carver_t;

static void* carve(carver_t* c, size_t bytes) {
    void* p = c->next;
    c->next += padded(bytes);
    return p;
}

static size_t matrix_bytes(const vitna_matrix_t* m) {
    return m->rows * (size_t)vitna_row_bytes(m->dtype, m->cols);
}

static bool fits_int(size_t v) {
    return v <= (size_t)INT_MAX;
}

bool vitna_cuda_probe(char* err, size_t err_len) {
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "no usable CUDA device; cudaGetDeviceCount reports", e);
    if (count < 1) return fail(err, err_len, "the CUDA runtime found no device");
    return true;
}

int vitna_cuda_devices(vitna_cuda_device_t* out, int max) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    int n = 0;
    for (int i = 0; i < count && n < max; i++) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
        vitna_cuda_device_t* d = &out[n++];
        snprintf(d->name, sizeof(d->name), "%s", p.name);
        d->total_bytes = p.totalGlobalMem;
        d->major = p.major;
        d->minor = p.minor;
        /* What is free needs a context on the device, which asking makes. */
        size_t free_b = 0, total_b = 0;
        d->free_bytes = cudaSetDevice(i) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess ? free_b : 0;
    }
    return n;
}

/* The expert cache's part of vitna_cuda_free: the copies finished and their
 * sources released to the expert stream, which the model closes after
 * this, and the memory registered for them unregistered. */
static void free_experts(struct vitna_cuda_model* g) {
    expert_cache_t* c = &g->ec;
    if (c->copy) cudaStreamSynchronize(c->copy);
    while (c->p_len > 0) {
        vitna_expert_stream_release(c->stream, &c->pending[c->p_head].place, 1);
        c->p_head = (c->p_head + 1) % PENDING_MAX;
        c->p_len--;
    }
    for (int i = 0; i < PENDING_MAX; i++) {
        if (c->pending[i].done) cudaEventDestroy(c->pending[i].done);
    }
    for (int i = 0; c->slots && i < c->n_slots; i++) {
        if (c->slots[i].filled) cudaEventDestroy(c->slots[i].filled);
    }
    for (int i = 0; i < c->n_registered; i++) cudaHostUnregister(c->registered[i]);
    if (c->copy) cudaStreamDestroy(c->copy);
    if (c->mem) cudaFree(c->mem);
    free(c->registered);
    free(c->slots);
    free(c->where);
    free(c->uses);
    free(c->part_bytes);
    free(c->part_off);
    free(c->layer_base);
    free(c->layer_stride);
    free((void*)c->parts);
    if (g->host_router) cudaFreeHost(g->host_router);
    if (g->h_idx) cudaFreeHost(g->h_idx);
    if (g->h_w) cudaFreeHost(g->h_w);
    if (g->h_rrouter) cudaFreeHost(g->h_rrouter);
    if (g->h_rlogits) cudaFreeHost(g->h_rlogits);
    vitna_pool_free(g->cpu);
    if (c->copy_t0) cudaEventDestroy(c->copy_t0);
    if (c->copy_t1) cudaEventDestroy(c->copy_t1);
    if (g->moe_xs) cudaFree(g->moe_xs);
    if (g->moe_y) cudaFree(g->moe_y);
    if (g->host_xs) cudaFreeHost(g->host_xs);
    if (g->host_y) cudaFreeHost(g->host_y);
    free(g->cpu_act);
    free(g->cpu_scratch);
    free(g->e_count);
    free(g->e_at);
    free(g->e_fill);
    free(g->e_list);
    free(g->e_slot);
    free(g->e_mark);
    free(c->held_list);
}

static void free_one_shard(struct vitna_cuda_model* g) {
    if (!g) return;
    cudaSetDevice(g->device);
    if (g->stream) cudaStreamSynchronize(g->stream);
    free_experts(g);
    if (g->body) cudaGraphExecDestroy(g->body);
    if (g->head) cudaGraphExecDestroy(g->head);
    for (int t = 0; t <= MULTI_MAX; t++) {
        if (g->multi[t]) cudaGraphExecDestroy(g->multi[t]);
    }
    if (g->xfer_ready) cudaEventDestroy(g->xfer_ready);
    if (g->xfer_host) cudaFreeHost(g->xfer_host);
    if (g->host_multi) cudaFreeHost(g->host_multi);
    if (g->stream) cudaStreamDestroy(g->stream);
    if (g->host_logits) cudaFreeHost(g->host_logits);
    if (g->h_slots) cudaFreeHost(g->h_slots);
    if (g->k_host) cudaFreeHost(g->k_host);
    if (g->v_host) cudaFreeHost(g->v_host);
    if (g->arena) cudaFree(g->arena);
    free(g->h_rows);
    free(g->s_lo);
    free(g->s_hi);
    free(g->s_n);
    free(g->layers);
    free(g);
}

void vitna_cuda_free(struct vitna_cuda_model* g) {
    if (!g) return;
    const int n = g->n_shards > 1 ? g->n_shards : 1;
    for (int s = n - 1; s >= 1; s--) {
        free_one_shard(g->shards[s]);
        g->shards[s] = NULL;
    }
    free_one_shard(g);
}

static int shard_index_for_layer(const struct vitna_cuda_model* g, size_t global_layer) {
    const int n = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < n; s++) {
        const struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        if ((int)global_layer >= sh->layer_begin && (int)global_layer < sh->layer_end) return s;
    }
    return -1;
}

static struct vitna_cuda_model* last_shard(struct vitna_cuda_model* g) {
    return (g && g->n_shards > 1) ? g->shards[g->n_shards - 1] : g;
}

/* Copy hidden state from shards[dst_s - 1] to shards[dst_s] preserving stream order. */
static cudaError_t transfer_hidden(struct vitna_cuda_model* root, int dst_s, void* dst_ptr, const void* src_ptr, size_t bytes) {
    struct vitna_cuda_model* src = root->shards[dst_s - 1];
    struct vitna_cuda_model* dst = root->shards[dst_s];
    cudaError_t e = cudaSetDevice(src->device);
    if (e != cudaSuccess) return e;
    if (root->peer_ok[dst_s - 1]) {
        e = cudaEventRecord(src->xfer_ready, src->stream);
        if (e != cudaSuccess) return e;
        e = cudaSetDevice(dst->device);
        if (e != cudaSuccess) return e;
        e = cudaStreamWaitEvent(dst->stream, src->xfer_ready, 0);
        if (e != cudaSuccess) return e;
        if (src->device == dst->device) {
            return cudaMemcpyAsync(dst_ptr, src_ptr, bytes, cudaMemcpyDeviceToDevice, dst->stream);
        }
        return cudaMemcpyPeerAsync(dst_ptr, dst->device, src_ptr, src->device, bytes, dst->stream);
    }
    if (!root->xfer_host || bytes > root->xfer_bytes) {
        if (root->xfer_host) {
            cudaFreeHost(root->xfer_host);
            root->xfer_host = NULL;
            root->xfer_bytes = 0;
        }
        e = cudaMallocHost((void**)&root->xfer_host, bytes);
        if (e != cudaSuccess) return e;
        root->xfer_bytes = bytes;
    }
    e = cudaMemcpyAsync(root->xfer_host, src_ptr, bytes, cudaMemcpyDeviceToHost, src->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(src->stream);
    if (e != cudaSuccess) return e;
    e = cudaSetDevice(dst->device);
    if (e != cudaSuccess) return e;
    return cudaMemcpyAsync(dst_ptr, root->xfer_host, bytes, cudaMemcpyHostToDevice, dst->stream);
}

int vitna_cuda_shard_count(const struct vitna_cuda_model* g) {
    return g ? (g->n_shards > 0 ? g->n_shards : 1) : 0;
}

const char* vitna_cuda_plan_summary(const struct vitna_cuda_model* g, char* buf, size_t len) {
    if (!buf || len == 0) return buf;
    buf[0] = '\0';
    if (!g || g->n_shards <= 1) return buf;
    return vitna_gpu_plan_format(&g->split_plan, buf, len);
}

int vitna_cuda_kv_layers(const struct vitna_cuda_model* g) {
    if (!g) return 0;
    const int n = g->n_shards > 0 ? g->n_shards : 1;
    int sum = 0;
    for (int s = 0; s < n; s++) {
        const struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        sum += sh->kv_layers;
    }
    return sum;
}

void vitna_cuda_test_fast_rows(struct vitna_cuda_model* g, size_t n) {
    if (!g) return;
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < ns; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        if (sh->fast && n >= 1 && n < (size_t)sh->fast_rows) sh->fast_rows = (int)n;
    }
}

void vitna_cuda_test_long_from(struct vitna_cuda_model* g, size_t n) {
    if (!g) return;
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < ns; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        if (!long_capable(sh)) continue;
        if (n < (size_t)sh->long_from) {
            sh->long_from = (int)n;
            if (sh->moe && sh->body) {
                cudaSetDevice(sh->device);
                if (sh->stream) cudaStreamSynchronize(sh->stream);
                cudaGraphExecDestroy(sh->body);
                sh->body = NULL;
            }
        }
        sh->long_run = 1;
    }
}

const char* vitna_cuda_device_name(const struct vitna_cuda_model* g) {
    return g ? g->name : "";
}

void vitna_cuda_wait(struct vitna_cuda_model* g) {
    if (!g) return;
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < ns; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        cudaSetDevice(sh->device);
        if (sh->stream) cudaStreamSynchronize(sh->stream);
    }
}

bool vitna_cuda_copy_prefix(struct vitna_cuda_model* g, size_t dst_seq, size_t src_seq, size_t n_tokens, char* err, size_t err_len) {
    if (!g || dst_seq >= (size_t)g->seqs || src_seq >= (size_t)g->seqs || n_tokens > (size_t)g->ctx) {
        return fail(err, err_len, "invalid sequence or token count for KV prefix copy");
    }
    if (dst_seq == src_seq || n_tokens == 0) return true;
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < ns; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        cudaError_t e = cudaSetDevice(sh->device);
        if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
        const size_t kv_dim = (size_t)sh->n_kv_heads * (size_t)sh->head_dim;
        const size_t seq_stride = (size_t)sh->ctx * kv_dim;
        const size_t copy_bytes = n_tokens * kv_dim * sizeof(float);
        for (int l = 0; l < sh->kv_layers; l++) {
            const size_t layer_off = (size_t)l * (size_t)sh->seqs * seq_stride;
            float* dst_k = sh->k_cache + layer_off + dst_seq * seq_stride;
            const float* src_k = sh->k_cache + layer_off + src_seq * seq_stride;
            float* dst_v = sh->v_cache + layer_off + dst_seq * seq_stride;
            const float* src_v = sh->v_cache + layer_off + src_seq * seq_stride;
            e = cudaMemcpyAsync(dst_k, src_k, copy_bytes, cudaMemcpyDeviceToDevice, sh->stream);
            if (e == cudaSuccess) e = cudaMemcpyAsync(dst_v, src_v, copy_bytes, cudaMemcpyDeviceToDevice, sh->stream);
            if (e != cudaSuccess) return fail_cuda(err, err_len, "copying key-value prefix on the device failed", e);
        }
        if (sh->kv_layers < sh->n_layers) {
            e = cudaStreamSynchronize(sh->stream);
            if (e != cudaSuccess) return fail_cuda(err, err_len, "waiting for device before host KV prefix copy failed", e);
            for (int l = sh->kv_layers; l < sh->n_layers; l++) {
                const size_t hl = (size_t)(l - sh->kv_layers);
                const size_t layer_off = hl * (size_t)sh->seqs * seq_stride;
                float* dst_k = sh->k_host + layer_off + dst_seq * seq_stride;
                const float* src_k = sh->k_host + layer_off + src_seq * seq_stride;
                float* dst_v = sh->v_host + layer_off + dst_seq * seq_stride;
                const float* src_v = sh->v_host + layer_off + src_seq * seq_stride;
                memcpy(dst_k, src_k, copy_bytes);
                memcpy(dst_v, src_v, copy_bytes);
            }
        }
    }
    return true;
}

bool vitna_cuda_lost(struct vitna_cuda_model* g, char* err, size_t err_len) {
    /* An error that is not sticky, as a launch refused for its shape, ends
     * here. cudaGetLastError cannot tell the two apart itself: after an
     * illegal address it answers cudaSuccess the second time it is asked,
     * while every launch, copy and wait still fails. */
    cudaGetLastError();
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < ns; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        cudaError_t e = cudaSetDevice(sh->device);
        if (e == cudaSuccess) e = cudaStreamSynchronize(sh->stream);
        if (e != cudaSuccess) {
            fail(err, err_len, "%s (%s)", cudaGetErrorString(e), cudaGetErrorName(e));
            return true;
        }
    }
    return false;
}

/* Whether the GPU kernels can take the model: every matrix in a dtype they
 * have an instance for, the matrices one kernel reads in dtypes it pairs (a
 * layer's query and key in one, and its value in the same or, for block
 * formats, any block format; a dense layer's gate and up in one; a layer's
 * experts' gate and up in one, and their down in one; every router in one),
 * widths the 16-byte reads divide, and, for a mixture of experts, experts
 * all of one shape, few enough for a kernel's arguments, whose activations
 * fit in shared memory together. */
static bool check_shapes(const vitna_llama_t* m, char* err, size_t err_len) {
    const vitna_llama_config_t* c = &m->cfg;
    if (c->hidden % 8 != 0 || c->intermediate % 8 != 0 || (c->n_heads * c->head_dim) % 8 != 0) {
        return fail(err, err_len, "the GPU path needs the hidden, intermediate and attention widths to be multiples of 8");
    }
    if (c->hidden * sizeof(float) > 48 * 1024) {
        return fail(err, err_len, "the GPU path needs hidden to be at most 12288");
    }
    if (c->qk_norm && !c->qk_norm_per_head && (c->n_heads * c->head_dim * sizeof(float) > 48 * 1024 || c->n_kv_heads * c->head_dim * sizeof(float) > 48 * 1024)) {
        return fail(err, err_len, "the GPU path's QK-norm needs n_heads * head_dim to be at most 12288");
    }
    if (c->n_experts && c->n_experts_used > EXPERTS_MAX) {
        return fail(err, err_len, "the GPU path takes a mixture whose tokens go through at most %d experts, and this one's go through %zu",
                    EXPERTS_MAX, c->n_experts_used);
    }
    if (c->n_experts && c->n_experts_used * c->intermediate * sizeof(float) > 48 * 1024) {
        return fail(err, err_len, "the GPU path needs the experts a token goes through times their intermediate width to be at most 12288");
    }
#define KNOWN(mat, what)                                                                                         \
    do {                                                                                                          \
        if (!known_dtype((mat).dtype)) {                                                                          \
            return fail(err, err_len, "the GPU path does not compute with %s in %s", what, vitna_dtype_name((mat).dtype)); \
        }                                                                                                         \
    } while (0)
    KNOWN(m->embed, "the embedding");
    KNOWN(m->lm_head, "the output layer");
    const vitna_llama_layer_t* first_moe = NULL;
    for (size_t l = 0; l < c->n_layers; l++) {
        const vitna_llama_layer_t* L = &m->layers[l];
        KNOWN(L->q, "a query projection");
        KNOWN(L->v, "a value projection");
        KNOWN(L->o, "an output projection");
        if (L->k.dtype != L->q.dtype) {
            return fail(err, err_len, "the GPU path needs layer %zu's query and key projections in one dtype, and they are %s and %s", l,
                        vitna_dtype_name(L->q.dtype), vitna_dtype_name(L->k.dtype));
        }
        if (!qkv_pairs(L->q.dtype, L->v.dtype)) {
            return fail(err, err_len, "the GPU path does not pair layer %zu's query and key projections in %s with its value projection in %s", l,
                        vitna_dtype_name(L->q.dtype), vitna_dtype_name(L->v.dtype));
        }
        if (!L->is_moe) {
            KNOWN(L->gate, "an MLP's gate");
            KNOWN(L->down, "an MLP's down projection");
            if (L->up.dtype != L->gate.dtype) {
                return fail(err, err_len, "the GPU path needs layer %zu's gate and up projections in one dtype", l);
            }
            continue;
        }
        if (!first_moe) first_moe = L;
        KNOWN(L->router, "a router");
        if (L->router.dtype != first_moe->router.dtype) {
            return fail(err, err_len, "the GPU path needs every MoE layer's router in one dtype");
        }
        const vitna_expert_t* x0 = &first_moe->experts[0];
        const vitna_expert_t* l0 = &L->experts[0];
        KNOWN(l0->gate, "an expert's gate");
        KNOWN(l0->down, "an expert's down projection");
        for (size_t e = 0; e < c->n_experts; e++) {
            const vitna_expert_t* x = &L->experts[e];
            if (x->gate.dtype != l0->gate.dtype || x->up.dtype != l0->gate.dtype || x->down.dtype != l0->down.dtype) {
                return fail(err, err_len, "the GPU path needs a layer's experts' gate and up projections in one dtype, and their down projections in one");
            }
            if (x->gate.rows != x0->gate.rows || x->gate.cols != x0->gate.cols || x->up.rows != x0->up.rows ||
                x->up.cols != x0->up.cols || x->down.rows != x0->down.rows || x->down.cols != x0->down.cols) {
                return fail(err, err_len, "the GPU path needs every expert to have the same shape");
            }
        }
        if (L->has_shared_expert) {
            KNOWN(L->shared_expert.gate, "a shared expert's gate");
            KNOWN(L->shared_expert.down, "a shared expert's down projection");
            if (L->shared_expert.up.dtype != L->shared_expert.gate.dtype) {
                return fail(err, err_len, "the GPU path needs layer %zu's shared expert gate and up projections in one dtype", l);
            }
            if (L->has_shared_gate) KNOWN(L->shared_gate, "a shared expert gate");
        }
    }
#undef KNOWN
    return true;
}

/* A mixture of experts' cache on the device: as many slots as
 * expert_cache_bytes holds, or for 0 as the device has free less
 * EXPERT_MARGIN, and no more than one for every expert; the stream the
 * copies run on and the events that mark them; and the memory they come
 * from, registered with the device so they run at the bus's full speed. */
static bool create_experts(struct vitna_cuda_model* g, const vitna_llama_t* m, size_t expert_cache_bytes, bool register_host,
                           size_t same_dev_rem, char* err, size_t err_len) {
    const vitna_llama_config_t* c = &m->cfg;
    const size_t n_local = (size_t)g->n_layers;
    const size_t l0 = (size_t)g->layer_begin;
    expert_cache_t* ec = &g->ec;
    ec->n_layers = (int)n_local;
    ec->place_base = (uint32_t)(l0 * c->n_experts);
    ec->part_bytes = (size_t*)calloc(n_local * 3, sizeof(size_t));
    ec->part_off = (size_t*)calloc(n_local * 3, sizeof(size_t));
    ec->layer_base = (unsigned char**)calloc(n_local, sizeof(unsigned char*));
    ec->layer_stride = (size_t*)calloc(n_local, sizeof(size_t));
    if (!ec->part_bytes || !ec->part_off || !ec->layer_base || !ec->layer_stride) return fail(err, err_len, "out of memory");
    ec->slot_bytes = 0;
    size_t total_static_bytes = 0;
    for (size_t ll = 0; ll < n_local; ll++) {
        if (!m->layers[l0 + ll].is_moe) continue;
        const vitna_expert_t* x0 = &m->layers[l0 + ll].experts[0];
        size_t* bytes = ec->part_bytes + 3 * ll;
        size_t* off = ec->part_off + 3 * ll;
        bytes[0] = matrix_bytes(&x0->gate);
        bytes[1] = matrix_bytes(&x0->up);
        bytes[2] = matrix_bytes(&x0->down);
        off[0] = 0;
        off[1] = padded(bytes[0]);
        off[2] = off[1] + padded(bytes[1]);
        const size_t end = off[2] + padded(bytes[2]);
        ec->layer_stride[ll] = end;
        total_static_bytes += c->n_experts * end;
        if (end > ec->slot_bytes) ec->slot_bytes = end;
    }
    ec->n_places = n_local * c->n_experts;
    if (total_static_bytes == 0) {
        /* This pipeline shard owns only dense layers of a mixed MoE model. */
        ec->static_resident = true;
        ec->pinned = true;
        return true;
    }
    const size_t need = 2 * c->n_experts_used; /* a layer's experts, and its guess at the next layer's */

    if (m->gpu_experts_static && m->stream) {
        return fail(err, err_len, "--gpu-experts-static holds all experts in GPU memory and cannot be combined with --expert-cache");
    }

    size_t free_b = 0, total_b = 0;
    cudaError_t e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot ask the device what memory it has free", e);
    const size_t eff_free = (same_dev_rem > 1 && free_b > EXPERT_MARGIN) ? (free_b - EXPERT_MARGIN) / same_dev_rem + EXPERT_MARGIN : free_b;
    const size_t budget_b = expert_cache_bytes ? expert_cache_bytes : (eff_free > EXPERT_MARGIN ? eff_free - EXPERT_MARGIN : 0);

    if (m->gpu_experts_static && total_static_bytes > budget_b) {
        return fail(err, err_len,
                    "--gpu-experts-static needs %.1f MiB for all %zu experts, and only %.1f MiB are available (%.0f MiB of %.0f MiB free)",
                    (double)total_static_bytes / 1048576.0, ec->n_places, (double)budget_b / 1048576.0,
                    free_b / 1048576.0, total_b / 1048576.0);
    }

    /* Static-resident fast path: when all mapped experts fit in VRAM budget
     * (or explicitly requested via --gpu-experts-static), pre-upload every
     * expert once into tightly packed per-layer device buffers so decode pays
     * zero LRU bookkeeping, zero PCIe copies, and zero host syncs. */
    if (!m->stream && fits_int(ec->n_places) && (m->gpu_experts_static || total_static_bytes <= budget_b)) {
        e = cudaMalloc((void**)&ec->mem, total_static_bytes);
        if (e == cudaSuccess) {
            size_t run_off = 0;
            for (size_t ll = 0; ll < n_local; ll++) {
                if (!m->layers[l0 + ll].is_moe) continue;
                ec->layer_base[ll] = ec->mem + run_off;
                run_off += c->n_experts * ec->layer_stride[ll];
            }
            /* Stage through a small reusable pinned host buffer for full PCIe H2D speed
             * without locking the entire mapped checkpoint with cudaHostRegister. */
            const size_t stage_cap = ec->slot_bytes > ((size_t)16 << 20) ? ec->slot_bytes : ((size_t)16 << 20);
            unsigned char* stage = NULL;
            if (cudaMallocHost((void**)&stage, stage_cap) != cudaSuccess) {
                cudaGetLastError();
                stage = NULL;
            }
            for (size_t ll = 0; e == cudaSuccess && ll < n_local; ll++) {
                if (!m->layers[l0 + ll].is_moe) continue;
                const size_t stride = ec->layer_stride[ll];
                const size_t* bytes = ec->part_bytes + 3 * ll;
                const size_t* off = ec->part_off + 3 * ll;
                if (stage && stride <= stage_cap) {
                    const size_t per_batch = stage_cap / stride;
                    for (size_t x0 = 0; e == cudaSuccess && x0 < c->n_experts; x0 += per_batch) {
                        const size_t cnt = c->n_experts - x0 < per_batch ? c->n_experts - x0 : per_batch;
                        for (size_t j = 0; j < cnt; j++) {
                            const vitna_expert_t* ex = &m->layers[l0 + ll].experts[x0 + j];
                            unsigned char* dst = stage + j * stride;
                            memcpy(dst + off[0], ex->gate.data, bytes[0]);
                            memcpy(dst + off[1], ex->up.data, bytes[1]);
                            memcpy(dst + off[2], ex->down.data, bytes[2]);
                        }
                        e = cudaMemcpy(ec->layer_base[ll] + x0 * stride, stage, cnt * stride, cudaMemcpyHostToDevice);
                    }
                } else {
                    for (size_t x = 0; e == cudaSuccess && x < c->n_experts; x++) {
                        const vitna_expert_t* ex = &m->layers[l0 + ll].experts[x];
                        unsigned char* dst = ec->layer_base[ll] + x * stride;
                        e = cudaMemcpy(dst + off[0], ex->gate.data, bytes[0], cudaMemcpyHostToDevice);
                        if (e == cudaSuccess) e = cudaMemcpy(dst + off[1], ex->up.data, bytes[1], cudaMemcpyHostToDevice);
                        if (e == cudaSuccess) e = cudaMemcpy(dst + off[2], ex->down.data, bytes[2], cudaMemcpyHostToDevice);
                    }
                }
            }
            if (stage) cudaFreeHost(stage);
            if (e == cudaSuccess) e = cudaDeviceSynchronize();
            if (e != cudaSuccess) return fail_cuda(err, err_len, "uploading static-resident experts to the GPU failed", e);
            ec->static_resident = true;
            ec->static_bytes = total_static_bytes;
            ec->n_slots = (int)ec->n_places;
            ec->pinned = true;
            return true;
        }
        ec->mem = NULL;
        cudaGetLastError();
        if (m->gpu_experts_static) {
            return fail(err, err_len,
                        "--gpu-experts-static could not allocate %.1f MiB for all %zu experts (%.0f MiB of %.0f MiB free, %s)",
                        (double)total_static_bytes / 1048576.0, ec->n_places, free_b / 1048576.0, total_b / 1048576.0, cudaGetErrorName(e));
        }
    }

    size_t slots = expert_cache_bytes ? expert_cache_bytes / ec->slot_bytes
                                      : (eff_free > EXPERT_MARGIN ? (eff_free - EXPERT_MARGIN) / ec->slot_bytes : 0);
    if (slots > ec->n_places) slots = ec->n_places; /* a slot for every expert holds them all */
    if (slots < need || !fits_int(slots)) {
        return fail(err, err_len,
                    "the GPU's expert cache must hold twice the experts a token goes through: %zu MiB or more, with %.0f MiB of the device's %.0f MiB free",
                    (need * ec->slot_bytes + ((size_t)1 << 20) - 1) >> 20, free_b / 1048576.0, total_b / 1048576.0);
    }
    e = cudaMalloc((void**)&ec->mem, slots * ec->slot_bytes);
    if (e != cudaSuccess) {
        ec->mem = NULL;
        cudaGetLastError(); /* clear the allocation error */
        return fail(err, err_len, "the GPU's expert cache of %zu MiB does not fit, with %.0f MiB of the device's %.0f MiB free (%s); --gpu-expert-cache asks for less",
                    (slots * ec->slot_bytes) >> 20, free_b / 1048576.0, total_b / 1048576.0, cudaGetErrorName(e));
    }
    ec->n_slots = (int)slots;
    ec->slots = (eslot_t*)calloc(slots, sizeof(eslot_t));
    ec->where = (int32_t*)malloc(ec->n_places * sizeof(int32_t));
    ec->uses = (uint32_t*)calloc(ec->n_places, sizeof(uint32_t));
    ec->registered = (void**)calloc(m->n_shards + 1, sizeof(void*));
    ec->held_list = (int*)calloc(slots, sizeof(int));
    if (!ec->slots || !ec->where || !ec->uses || !ec->registered || !ec->held_list) return fail(err, err_len, "out of memory");
    for (size_t p = 0; p < ec->n_places; p++) ec->where[p] = -1;
    e = cudaStreamCreateWithFlags(&ec->copy, cudaStreamNonBlocking);
    for (int i = 0; e == cudaSuccess && i < ec->n_slots; i++) {
        ec->slots[i].place = -1;
        e = cudaEventCreateWithFlags(&ec->slots[i].filled, cudaEventDisableTiming);
    }
    for (int i = 0; e == cudaSuccess && i < PENDING_MAX; i++) e = cudaEventCreateWithFlags(&ec->pending[i].done, cudaEventDisableTiming);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot set up the GPU's expert cache", e);

    ec->pinned = true;
    if (m->stream) {
        /* The expert stream's slots. Each copy holds its source there until
         * it finishes, and no more are held than leave a layer's reads room. */
        ec->stream = m->stream;
        const size_t host_slots = vitna_expert_stream_slots(m->stream);
        ec->p_max = host_slots >= need + PENDING_MAX ? PENDING_MAX : (host_slots > need ? (int)(host_slots - need) : 0);
        if (register_host) {
            size_t bytes = 0;
            void* mem = vitna_expert_stream_memory(m->stream, &bytes);
            if (cudaHostRegister(mem, bytes, cudaHostRegisterDefault) == cudaSuccess) {
                ec->registered[ec->n_registered++] = mem;
            } else {
                cudaGetLastError();
                ec->pinned = false;
            }
        }
    } else {
        /* The mapped checkpoint, registered read-only: its pages are read in
         * as the copies need them, and stay the operating system's. */
        ec->parts = (const void**)malloc(ec->n_places * 3 * sizeof(void*));
        if (!ec->parts) return fail(err, err_len, "out of memory");
        for (size_t ll = 0; ll < n_local; ll++) {
            if (!m->layers[l0 + ll].is_moe) continue;
            for (size_t x = 0; x < c->n_experts; x++) {
                const vitna_expert_t* ex = &m->layers[l0 + ll].experts[x];
                const void** p = ec->parts + (ll * c->n_experts + x) * 3;
                p[0] = ex->gate.data;
                p[1] = ex->up.data;
                p[2] = ex->down.data;
            }
        }
        if (register_host) {
            int read_only = 0;
            if (cudaDeviceGetAttribute(&read_only, cudaDevAttrHostRegisterReadOnlySupported, g->device) != cudaSuccess) read_only = 0;
            for (size_t i = 0; i < m->n_shards; i++) {
                void* base = m->shards[i].mmap.data;
                const size_t bytes = (m->shards[i].mmap.size + 4095) / 4096 * 4096;
                if (read_only && cudaHostRegister(base, bytes, cudaHostRegisterReadOnly) == cudaSuccess) {
                    ec->registered[ec->n_registered++] = base;
                } else {
                    cudaGetLastError();
                    ec->pinned = false;
                }
            }
        }
    }
    /* Registered memory is made resident for the device at the first work
     * submitted after it, which locks every page, reading in those not in
     * memory: seconds for a whole checkpoint. Submit that now, so loading
     * pays for it rather than the first token. */
    set_row_kernel<<<1, 1, 0, g->stream>>>(g->rows, 0, 0, 0);
    e = cudaGetLastError();
    if (e == cudaSuccess) e = cudaStreamSynchronize(g->stream);
    if (e != cudaSuccess) {
        return fail(err, err_len,
                    "the memory the experts are copied from cannot be locked for the device: %s (%s); --expert-cache <MiB> copies them from "
                    "a cache that size in memory instead of the whole checkpoint",
                    cudaGetErrorString(e), cudaGetErrorName(e));
    }
    return true;
}

/* The bytes of a slot of the expert cache, as create_experts lays it out:
 * the largest of any layer's gate, up and down, each padded. */
static size_t expert_slot_bytes_range(const vitna_llama_t* m, size_t l_begin, size_t l_end) {
    size_t slot = 0;
    for (size_t l = l_begin; l < l_end; l++) {
        if (!m->layers[l].is_moe) continue;
        const vitna_expert_t* x0 = &m->layers[l].experts[0];
        const size_t bytes = padded(matrix_bytes(&x0->gate)) + padded(matrix_bytes(&x0->up)) + padded(matrix_bytes(&x0->down));
        if (bytes > slot) slot = bytes;
    }
    return slot;
}

static struct vitna_cuda_model* create_shard(const vitna_llama_t* m, const float* cos_tab, const float* sin_tab, int device_id,
                                             size_t layer_begin, size_t layer_end, bool holds_embed, bool holds_head,
                                             size_t expert_cache_bytes, int kv_layers_override, bool register_host, size_t same_dev_rem,
                                             char* err, size_t err_len) {
    const vitna_llama_config_t* c = &m->cfg;
    const size_t n_local = layer_end - layer_begin;
    const size_t q_dim = c->n_heads * c->head_dim;
    const size_t kv_dim = c->n_kv_heads * c->head_dim;
    const size_t half = c->head_dim / 2;
    const size_t layer_floats = m->seqs * m->ctx * kv_dim; /* a layer's keys, or its values */

    struct vitna_cuda_model* g = (struct vitna_cuda_model*)calloc(1, sizeof(*g));
    if (g) g->layers = (dlayer_t*)calloc(n_local, sizeof(dlayer_t));
    if (!g || !g->layers) {
        free(g);
        fail(err, err_len, "out of memory");
        return NULL;
    }
    g->device = device_id;
    g->layer_begin = (int)layer_begin;
    g->layer_end = (int)layer_end;
    g->total_layers = (int)c->n_layers;
    g->holds_embed = holds_embed;
    g->holds_head = holds_head;
    g->n_shards = 1;
    g->shards[0] = g;
    g->n_layers = (int)n_local;
    g->hidden = (int)c->hidden;
    g->intermediate = (int)c->intermediate;
    g->dense_intermediate = (int)(c->dense_intermediate ? c->dense_intermediate : c->intermediate);
    g->shared_intermediate = (int)c->shared_intermediate;
    size_t max_inter = c->intermediate;
    if (c->dense_intermediate > max_inter) max_inter = c->dense_intermediate;
    if (c->shared_intermediate > max_inter) max_inter = c->shared_intermediate;
    g->max_intermediate = (int)max_inter;
    g->n_heads = (int)c->n_heads;
    g->n_kv_heads = (int)c->n_kv_heads;
    g->head_dim = (int)c->head_dim;
    g->vocab = (int)c->vocab;
    g->ctx = (int)m->ctx;
    g->seqs = (int)m->seqs;
    g->eps = c->rms_eps;
    g->scale = 1.0f / sqrtf((float)c->head_dim); /* as model.c */
    g->moe = c->n_experts > 0;
    g->qk_norm = c->qk_norm;
    g->qk_head_norm = c->qk_norm_per_head;
    g->renormalize = c->renormalize;
    g->sigmoid_routing = c->sigmoid_routing;
    g->routed_scaling_factor = c->routed_scaling_factor ? c->routed_scaling_factor : 1.0f;
    g->n_experts = (int)c->n_experts;
    g->n_used = (int)c->n_experts_used;
    g->prompt = !g->moe && prompt_batches(g);
    g->long_from = LONG_FROM;
    g->fast = m->gpu_fast && g->moe;
    g->fast_rows = FAST_ROWS;
    g->long_run = LONG_RUN;
    g->chunks_max = (int)((m->ctx + LONG_CHUNK - 1) / LONG_CHUNK);

    cudaError_t e = cudaSetDevice(g->device);
    cudaDeviceProp prop;
    if (e == cudaSuccess) e = cudaGetDeviceProperties(&prop, g->device);
    if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&g->stream, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&g->xfer_ready, cudaEventDisableTiming);
    if (e == cudaSuccess && holds_head) e = cudaMallocHost((void**)&g->host_logits, c->vocab * sizeof(float));
    if (e == cudaSuccess && g->moe) e = cudaMallocHost((void**)&g->host_router, 2 * c->n_experts * sizeof(float));
    if (e == cudaSuccess && g->moe) e = cudaMallocHost((void**)&g->h_idx, (size_t)MOE_ROWS * c->n_experts_used * sizeof(int32_t));
    if (e == cudaSuccess && g->moe) e = cudaMallocHost((void**)&g->h_w, (size_t)MOE_ROWS * c->n_experts_used * sizeof(float));
    if (e == cudaSuccess && g->fast) e = cudaMallocHost((void**)&g->h_slots, (size_t)MOE_ROWS * c->n_experts_used * sizeof(int32_t));
    if (e == cudaSuccess && g->moe) e = cudaMallocHost((void**)&g->h_rrouter, (size_t)2 * MOE_ROWS * c->n_experts * sizeof(float));
    if (e == cudaSuccess && g->moe && holds_head) e = cudaMallocHost((void**)&g->h_rlogits, (size_t)LOGIT_ROWS * c->vocab * sizeof(float));
    if (g->moe) {
        g->e_count = (int32_t*)calloc(c->n_experts, sizeof(int32_t));
        g->e_at = (int32_t*)calloc(c->n_experts, sizeof(int32_t));
        g->e_fill = (int32_t*)calloc(c->n_experts, sizeof(int32_t));
        g->e_list = (int32_t*)calloc(c->n_experts, sizeof(int32_t));
        g->e_slot = (int32_t*)calloc(c->n_experts, sizeof(int32_t));
        g->e_mark = (unsigned char*)calloc(c->n_experts, 1);
        if (e == cudaSuccess && (!g->e_count || !g->e_at || !g->e_fill || !g->e_list || !g->e_slot || !g->e_mark)) e = cudaErrorMemoryAllocation;
        g->rows_g = (int)((48 * 1024 - 1024) / (c->hidden * sizeof(float)));
        if (g->rows_g > MULTI_MAX) g->rows_g = MULTI_MAX;
    }
    g->multi_max = g->prompt ? (int)(48 * 1024 / (c->hidden * sizeof(float))) : 0;
    if (g->multi_max > MULTI_MAX) g->multi_max = MULTI_MAX;
    if (g->multi_max < 2) g->multi_max = 0;
    if (e == cudaSuccess && g->multi_max && holds_head) e = cudaMallocHost((void**)&g->host_multi, (size_t)MULTI_MAX * c->vocab * sizeof(float));
    if (e != cudaSuccess) {
        char msg[64];
        snprintf(msg, sizeof(msg), "cannot use CUDA device %d", g->device);
        fail_cuda(err, err_len, msg, e);
        free_one_shard(g);
        return NULL;
    }
    snprintf(g->name, sizeof(g->name), "%s (%s %d.%d)", prop.name, VITNA_GPU_BACKEND_NAME, prop.major, prop.minor);
#if defined(VITNA_HIP)
    if (g->fast) {
        fail(err, err_len, "--precision fast uses NVIDIA WMMA tensor cores and is not yet implemented on AMD HIP (%s)", g->name);
        free_one_shard(g);
        return NULL;
    }
#else
    if (g->fast && prop.major < 7) {
        fail(err, err_len, "--precision fast runs on tensor cores, which %s does not have: it needs compute capability 7.0 or later", g->name);
        free_one_shard(g);
        return NULL;
    }
#endif
    g->max_blocks = 8 * prop.multiProcessorCount;
    if (attention_shared(g) > 48 * 1024) {
        fail(err, err_len, "the GPU path's attention needs --ctx at most %d for this model", (int)(((48 * 1024 / sizeof(float)) / (g->n_heads / g->n_kv_heads) - g->head_dim) * ATTENTION_SPLITS));
        free_one_shard(g);
        return NULL;
    }

    const bool tied = m->lm_head.data == m->embed.data;
    size_t total = 0;
    for (size_t ll = 0; ll < n_local; ll++) {
        const vitna_llama_layer_t* L = &m->layers[layer_begin + ll];
        const vitna_matrix_t* mats[12] = {
            &L->q, &L->k, &L->v, &L->o,
            &L->gate, &L->up, &L->down, &L->router,
            &L->shared_expert.gate, &L->shared_expert.up, &L->shared_expert.down, &L->shared_gate
        };
        for (int i = 0; i < 12; i++) total += padded(matrix_bytes(mats[i]));
        total += 2 * padded(c->hidden * sizeof(float));
        if (L->router_bias) total += padded(c->n_experts * sizeof(float));
        if (c->qk_norm) {
            total += c->qk_norm_per_head ? 2 * padded(c->head_dim * sizeof(float)) : padded(q_dim * sizeof(float)) + padded(kv_dim * sizeof(float));
        }
    }
    if (g->moe) {
        total += padded(kv_dim * sizeof(float)) + padded(2 * c->n_experts * sizeof(float)) +
                 padded(c->n_experts_used * c->intermediate * sizeof(float)) +
                 padded(MOE_ROWS * sizeof(float)) +
                 padded(EXPERTS_MAX * sizeof(int32_t)) + padded(EXPERTS_MAX * sizeof(float));
        total += padded(MOE_ROWS * sizeof(row_t)) + 5 * padded((size_t)MOE_ROWS * c->hidden * sizeof(float)) +
                 2 * padded((size_t)MOE_ROWS * q_dim * sizeof(float)) + padded((size_t)MOE_ROWS * kv_dim * sizeof(float)) +
                 padded((size_t)MOE_ROWS * max_inter * sizeof(float)) + padded((size_t)2 * MOE_ROWS * c->n_experts * sizeof(float)) +
                 padded((size_t)MOE_ROWS * c->n_experts_used * sizeof(int32_t)) +
                 padded((size_t)MOE_ROWS * c->n_experts_used * sizeof(float));
        if (holds_head) total += padded((size_t)LOGIT_ROWS * c->vocab * sizeof(float));
        if (g->fast) {
            const size_t er = (size_t)MOE_ROWS * c->n_experts_used;
            const size_t q8_vec_n = c->hidden > q_dim ? c->hidden : q_dim;
            total += padded((size_t)MOE_ROWS * kv_dim * sizeof(float)) + padded(er * c->intermediate * sizeof(float)) +
                     padded(er * c->hidden * sizeof(float)) + padded(er * sizeof(int32_t)) +
                     padded(q8_1_shared_bytes((int)q8_vec_n)) +
                     padded(c->n_experts_used * q8_1_shared_bytes((int)c->intermediate));
        }
    }
    if (holds_embed) total += padded(matrix_bytes(&m->embed));
    if (holds_head && !(tied && holds_embed)) total += padded(matrix_bytes(&m->lm_head));
    if (holds_head) total += padded(c->hidden * sizeof(float));
    total += 2 * padded(m->ctx * half * sizeof(float));
    const size_t slices = MULTI_MAX * c->n_heads * ATTENTION_SPLITS;
    total += padded(c->hidden * sizeof(float)) + 2 * padded(q_dim * sizeof(float)) + padded(max_inter * sizeof(float)) +
             2 * padded(slices * sizeof(float)) + padded(slices * c->head_dim * sizeof(float)) +
             padded(MULTI_MAX * c->n_kv_heads * sizeof(unsigned int)) + padded(MULTI_MAX * sizeof(row_t));
    if (holds_head) total += padded(c->vocab * sizeof(float));
    size_t P = 0;
    if (g->prompt) {
        const size_t per_token = (2 * c->hidden + 2 * q_dim + 2 * c->intermediate) * sizeof(float);
        P = PREFILL_BYTES / per_token;
        if (P > PREFILL_MAX) P = PREFILL_MAX;
        if (P < PREFILL_MIN) P = PREFILL_MIN;
        if (P > m->ctx) P = m->ctx;
    }
    g->prefill = P;
    if (g->prompt) {
        total += 2 * padded(P * c->hidden * sizeof(float)) + 2 * padded(P * q_dim * sizeof(float)) +
                 2 * padded(P * c->intermediate * sizeof(float));
        if (holds_head) total += padded((size_t)LOGIT_ROWS * c->vocab * sizeof(float));
        if (holds_embed) total += padded(m->ctx * sizeof(int32_t));
    }
    const size_t lslices = (size_t)MULTI_MAX * c->n_heads * g->chunks_max;
    if (long_capable(g)) total += 2 * padded(lslices * sizeof(float)) + padded(lslices * c->head_dim * sizeof(float));

    size_t kv_layers = n_local;
    if (g->moe) {
        size_t free_b = 0, total_b = 0;
        e = cudaMemGetInfo(&free_b, &total_b);
        if (e != cudaSuccess) {
            fail_cuda(err, err_len, "cannot ask the device what memory it has free", e);
            free_one_shard(g);
            return NULL;
        }
        const size_t eff_free = (same_dev_rem > 1 && free_b > EXPERT_MARGIN) ? (free_b - EXPERT_MARGIN) / same_dev_rem + EXPERT_MARGIN : free_b;
        const size_t experts = (expert_cache_bytes ? expert_cache_bytes : 2 * c->n_experts_used * expert_slot_bytes_range(m, layer_begin, layer_end)) + EXPERT_MARGIN + KV_HEADROOM;
        const size_t layer = padded(layer_floats * sizeof(float));
        if (kv_layers_override >= 0) {
            kv_layers = (size_t)kv_layers_override < n_local ? (size_t)kv_layers_override : n_local;
        } else {
            while (kv_layers > 0 && total + 2 * kv_layers * layer + (kv_layers < n_local ? 2 * layer : 0) + experts > eff_free) kv_layers--;
        }
    }
    g->kv_layers = (int)kv_layers;
    const size_t cache_floats = kv_layers * layer_floats;
    const bool staged = kv_layers < n_local;
    total += 2 * padded(cache_floats * sizeof(float));
    if (staged) total += 2 * padded(layer_floats * sizeof(float));

    e = cudaMalloc(&g->arena, total);
    if (e != cudaSuccess) {
        size_t free_b = 0, total_b = 0;
        cudaGetLastError();
        cudaMemGetInfo(&free_b, &total_b);
        fail(err, err_len, "the model needs %.1f MiB on %s, and %.1f MiB of its %.1f MiB are free (%s); a smaller --ctx or --parallel needs less",
             total / 1048576.0, g->name, free_b / 1048576.0, total_b / 1048576.0, cudaGetErrorName(e));
        g->arena = NULL;
        free_one_shard(g);
        return NULL;
    }

    carver_t cv = { (unsigned char*)g->arena };
    bool ok = true;
#define UPLOAD(dst, src, bytes) \
    (ok && (e = cudaMemcpy((void*)(dst), (src), (bytes), cudaMemcpyHostToDevice)) == cudaSuccess)
#define UPLOAD_MATRIX(dm, hm)                                                                   \
    do {                                                                                        \
        (dm).rows = (int)(hm).rows;                                                             \
        (dm).cols = (int)(hm).cols;                                                             \
        (dm).dtype = (hm).dtype;                                                                \
        (dm).w = carve(&cv, matrix_bytes(&(hm)));                                               \
        ok = UPLOAD((dm).w, (hm).data, matrix_bytes(&(hm)));                                    \
    } while (0)
#define UPLOAD_FLOATS(dst, src, n)                                                              \
    do {                                                                                        \
        float* d_ = (float*)carve(&cv, (n) * sizeof(float));                                    \
        (dst) = d_;                                                                             \
        ok = UPLOAD(d_, (src), (n) * sizeof(float));                                            \
    } while (0)

    for (size_t ll = 0; ok && ll < n_local; ll++) {
        const vitna_llama_layer_t* L = &m->layers[layer_begin + ll];
        dlayer_t* D = &g->layers[ll];
        D->is_moe = L->is_moe;
        D->has_shared_expert = L->has_shared_expert;
        D->has_shared_gate = L->has_shared_gate;
        UPLOAD_MATRIX(D->q, L->q);
        UPLOAD_MATRIX(D->k, L->k);
        UPLOAD_MATRIX(D->v, L->v);
        UPLOAD_MATRIX(D->o, L->o);
        if (L->is_moe) {
            UPLOAD_MATRIX(D->router, L->router);
            if (L->router_bias) UPLOAD_FLOATS(D->router_bias, L->router_bias, c->n_experts);
            D->e_gu = L->experts[0].gate.dtype;
            D->e_down = L->experts[0].down.dtype;
            if (L->has_shared_expert) {
                UPLOAD_MATRIX(D->sh_gate, L->shared_expert.gate);
                UPLOAD_MATRIX(D->sh_up, L->shared_expert.up);
                UPLOAD_MATRIX(D->sh_down, L->shared_expert.down);
                if (L->has_shared_gate) UPLOAD_MATRIX(D->sh_gate_inp, L->shared_gate);
            }
        } else {
            UPLOAD_MATRIX(D->gate, L->gate);
            UPLOAD_MATRIX(D->up, L->up);
            UPLOAD_MATRIX(D->down, L->down);
        }
        UPLOAD_FLOATS(D->attn_norm, L->attn_norm, c->hidden);
        UPLOAD_FLOATS(D->mlp_norm, L->mlp_norm, c->hidden);
        if (c->qk_norm) {
            UPLOAD_FLOATS(D->q_norm, L->q_norm, c->qk_norm_per_head ? c->head_dim : q_dim);
            UPLOAD_FLOATS(D->k_norm, L->k_norm, c->qk_norm_per_head ? c->head_dim : kv_dim);
        }
    }
    if (holds_embed) UPLOAD_MATRIX(g->embed, m->embed);
    if (holds_head) {
        if (tied && holds_embed) {
            g->lm_head = g->embed;
        } else {
            UPLOAD_MATRIX(g->lm_head, m->lm_head);
        }
        UPLOAD_FLOATS(g->final_norm, m->final_norm, c->hidden);
    }
    UPLOAD_FLOATS(g->cos_t, cos_tab, m->ctx * half);
    UPLOAD_FLOATS(g->sin_t, sin_tab, m->ctx * half);
#undef UPLOAD_FLOATS
#undef UPLOAD_MATRIX
#undef UPLOAD

    if (ok) {
        g->k_cache = (float*)carve(&cv, cache_floats * sizeof(float));
        g->v_cache = (float*)carve(&cv, cache_floats * sizeof(float));
        if (staged) {
            g->k_stage = (float*)carve(&cv, layer_floats * sizeof(float));
            g->v_stage = (float*)carve(&cv, layer_floats * sizeof(float));
        }
        if (long_capable(g)) {
            g->lpart_m = (float*)carve(&cv, lslices * sizeof(float));
            g->lpart_l = (float*)carve(&cv, lslices * sizeof(float));
            g->lpart_o = (float*)carve(&cv, lslices * c->head_dim * sizeof(float));
        }
        g->x = (float*)carve(&cv, c->hidden * sizeof(float));
        g->q = (float*)carve(&cv, q_dim * sizeof(float));
        g->att = (float*)carve(&cv, q_dim * sizeof(float));
        g->act = (float*)carve(&cv, max_inter * sizeof(float));
        if (holds_head) g->logits = (float*)carve(&cv, c->vocab * sizeof(float));
        g->part_m = (float*)carve(&cv, slices * sizeof(float));
        g->part_l = (float*)carve(&cv, slices * sizeof(float));
        g->part_o = (float*)carve(&cv, slices * c->head_dim * sizeof(float));
        g->done = (unsigned int*)carve(&cv, MULTI_MAX * c->n_kv_heads * sizeof(unsigned int));
        g->rows = (row_t*)carve(&cv, MULTI_MAX * sizeof(row_t));
        if (g->prompt) {
            g->p_x = (float*)carve(&cv, P * c->hidden * sizeof(float));
            g->p_xn = (float*)carve(&cv, P * c->hidden * sizeof(float));
            g->p_q = (float*)carve(&cv, P * q_dim * sizeof(float));
            g->p_att = (float*)carve(&cv, P * q_dim * sizeof(float));
            g->p_gate = (float*)carve(&cv, P * c->intermediate * sizeof(float));
            g->p_up = (float*)carve(&cv, P * c->intermediate * sizeof(float));
            if (holds_head) g->p_logits = (float*)carve(&cv, (size_t)LOGIT_ROWS * c->vocab * sizeof(float));
            if (holds_embed) g->p_tokens = (int32_t*)carve(&cv, m->ctx * sizeof(int32_t));
        }
        if (g->moe) {
            g->k_raw = (float*)carve(&cv, kv_dim * sizeof(float));
            g->router_out = (float*)carve(&cv, 2 * c->n_experts * sizeof(float));
            g->moe_act = (float*)carve(&cv, c->n_experts_used * c->intermediate * sizeof(float));
            g->sh_gate_buf = (float*)carve(&cv, MOE_ROWS * sizeof(float));
            g->d_sel_ids = (int32_t*)carve(&cv, EXPERTS_MAX * sizeof(int32_t));
            g->d_sel_w = (float*)carve(&cv, EXPERTS_MAX * sizeof(float));
            g->r_rows = (row_t*)carve(&cv, MOE_ROWS * sizeof(row_t));
            g->r_x = (float*)carve(&cv, (size_t)MOE_ROWS * c->hidden * sizeof(float));
            g->r_xn = (float*)carve(&cv, (size_t)MOE_ROWS * c->hidden * sizeof(float));
            g->r_xn2 = (float*)carve(&cv, (size_t)MOE_ROWS * c->hidden * sizeof(float));
            g->r_xg = (float*)carve(&cv, (size_t)MOE_ROWS * c->hidden * sizeof(float));
            g->r_proj = (float*)carve(&cv, (size_t)MOE_ROWS * c->hidden * sizeof(float));
            g->r_q = (float*)carve(&cv, (size_t)MOE_ROWS * q_dim * sizeof(float));
            g->r_att = (float*)carve(&cv, (size_t)MOE_ROWS * q_dim * sizeof(float));
            g->r_kraw = (float*)carve(&cv, (size_t)MOE_ROWS * kv_dim * sizeof(float));
            g->r_act = (float*)carve(&cv, (size_t)MOE_ROWS * max_inter * sizeof(float));
            g->r_router = (float*)carve(&cv, (size_t)2 * MOE_ROWS * c->n_experts * sizeof(float));
            if (holds_head) g->r_logits = (float*)carve(&cv, (size_t)LOGIT_ROWS * c->vocab * sizeof(float));
            g->r_idx = (int32_t*)carve(&cv, (size_t)MOE_ROWS * c->n_experts_used * sizeof(int32_t));
            g->r_w = (float*)carve(&cv, (size_t)MOE_ROWS * c->n_experts_used * sizeof(float));
            if (g->fast) {
                const size_t er = (size_t)MOE_ROWS * c->n_experts_used;
                const size_t q8_vec_n = c->hidden > q_dim ? c->hidden : q_dim;
                g->r_vraw = (float*)carve(&cv, (size_t)MOE_ROWS * kv_dim * sizeof(float));
                g->r_tact = (float*)carve(&cv, er * c->intermediate * sizeof(float));
                g->r_tout = (float*)carve(&cv, er * c->hidden * sizeof(float));
                g->r_slots = (int32_t*)carve(&cv, er * sizeof(int32_t));
                g->d_q8_vec = (unsigned char*)carve(&cv, q8_1_shared_bytes((int)q8_vec_n));
                g->d_q8_act = (unsigned char*)carve(&cv, c->n_experts_used * q8_1_shared_bytes((int)c->intermediate));
            }
        }
        e = cudaMemset(g->k_cache, 0, 2 * padded(cache_floats * sizeof(float)));
        if (e == cudaSuccess) e = cudaMemset(g->x, 0, c->hidden * sizeof(float));
        if (e == cudaSuccess) e = cudaMemset(g->done, 0, MULTI_MAX * c->n_kv_heads * sizeof(unsigned int));
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        ok = e == cudaSuccess;
    }
    if (!ok) {
        fail_cuda(err, err_len, "copying the model to the device failed", e);
        free_one_shard(g);
        return NULL;
    }

    if (g->moe) {
        g->h_rows = (row_t*)malloc(MOE_ROWS * sizeof(row_t));
        g->s_lo = (int*)malloc(m->seqs * sizeof(int));
        g->s_hi = (int*)malloc(m->seqs * sizeof(int));
        g->s_n = (int*)malloc(m->seqs * sizeof(int));
        if (!g->h_rows || !g->s_lo || !g->s_hi || !g->s_n) {
            fail(err, err_len, "out of memory");
            free_one_shard(g);
            return NULL;
        }
    }
    if (staged) {
        const size_t host_bytes = (n_local - kv_layers) * layer_floats * sizeof(float);
        e = cudaHostAlloc((void**)&g->k_host, host_bytes, cudaHostAllocDefault);
        if (e == cudaSuccess) e = cudaHostAlloc((void**)&g->v_host, host_bytes, cudaHostAllocDefault);
        if (e != cudaSuccess) {
            fail(err, err_len, "the key-value cache of %zu layers the GPU has no room for needs %.0f MiB of page-locked memory, which cannot be had (%s)",
                 n_local - kv_layers, 2.0 * (double)host_bytes / 1048576.0, cudaGetErrorName(e));
            free_one_shard(g);
            return NULL;
        }
        memset(g->k_host, 0, host_bytes);
        memset(g->v_host, 0, host_bytes);
    }
    if (g->fast && (c->head_dim == 128 || c->head_dim == 64)) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, g->device) != cudaSuccess) optin = 0;
        const size_t want = c->head_dim == 128 ? sizeof(tc_att_smem_t<128>) : sizeof(tc_att_smem_t<64>);
        if ((size_t)optin >= want) {
            e = c->head_dim == 128 ? cudaFuncSetAttribute(tc_attention_rows_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)want)
                                   : cudaFuncSetAttribute(tc_attention_rows_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)want);
            g->tc_att = e == cudaSuccess;
        }
        cudaGetLastError();
    }
    if (long_capable(g)) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, g->device) != cudaSuccess) optin = 0;
        const size_t want = LONG_ROWS_SHARED(c->head_dim == 128 ? 128 : 64);
        if ((size_t)optin >= want) {
            e = c->head_dim == 128 ? cudaFuncSetAttribute(attention_long_rows_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)want)
                                   : cudaFuncSetAttribute(attention_long_rows_kernel<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)want);
            g->long_rows = e == cudaSuccess;
        }
        cudaGetLastError();
    }

    if (!g->moe) {
        e = capture(g, enqueue_body, &g->body);
        if (e == cudaSuccess && holds_head) e = capture(g, enqueue_head, &g->head);
        if (e != cudaSuccess) {
            fail_cuda(err, err_len, "capturing the forward pass as a CUDA graph failed", e);
            free_one_shard(g);
            return NULL;
        }
    }

    set_row_kernel<<<1, 1, 0, g->stream>>>(g->rows, 0, 0, 0);
    e = cudaGetLastError();
    if (e == cudaSuccess && g->moe) {
        if (holds_embed) LAUNCH(g->embed.dtype, embed_kernel, blocks_for(c->hidden, THREADS), 0, g->stream, g->embed.w, g->rows, g->hidden, g->x);
        if (holds_head) enqueue_head(g);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess && !g->moe) e = cudaGraphLaunch(g->body, g->stream);
    if (e == cudaSuccess && !g->moe && holds_head) e = cudaGraphLaunch(g->head, g->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(g->stream);
    if (e != cudaSuccess) {
        if (e == cudaErrorNoKernelImageForDevice || e == cudaErrorUnsupportedPtxVersion) {
            fail(err, err_len, "this engine has no code for %s; rebuild it for that architecture (%s)", g->name, cudaGetErrorName(e));
        } else {
            fail_cuda(err, err_len, "a first run on the device failed", e);
        }
        free_one_shard(g);
        return NULL;
    }
    if (g->moe && !create_experts(g, m, expert_cache_bytes, register_host, same_dev_rem, err, err_len)) {
        free_one_shard(g);
        return NULL;
    }
    return g;
}

struct vitna_cuda_model* vitna_cuda_create(const vitna_llama_t* m, const float* cos_tab, const float* sin_tab, size_t expert_cache_bytes,
                                           char* err, size_t err_len) {
    return vitna_cuda_create_plan(m, cos_tab, sin_tab, expert_cache_bytes, NULL, 0, NULL, err, err_len);
}

struct vitna_cuda_model* vitna_cuda_create_plan(const vitna_llama_t* m, const float* cos_tab, const float* sin_tab,
                                                size_t expert_cache_bytes, const int* device_ids, size_t n_devices,
                                                const double* split_ratios, char* err, size_t err_len) {
    const vitna_llama_config_t* c = &m->cfg;
    if (!vitna_cuda_probe(err, err_len)) return NULL;
    if (c->head_dim > THREADS || c->head_dim % 4 != 0) {
        fail(err, err_len, "head_dim %zu is not supported on the GPU: it must be a multiple of 4 and at most %d", c->head_dim, THREADS);
        return NULL;
    }
    if (!check_shapes(m, err, err_len)) return NULL;
    const size_t q_dim = c->n_heads * c->head_dim;
    const size_t kv_dim = c->n_kv_heads * c->head_dim;
    if (!fits_int(c->vocab) || !fits_int(c->hidden) || !fits_int(c->intermediate) || !fits_int(q_dim) ||
        !fits_int(m->ctx) || !fits_int(c->n_layers) || !fits_int(m->seqs)) {
        fail(err, err_len, "the model's dimensions are too large for the GPU path");
        return NULL;
    }

    int dev_count = 0;
    cudaError_t e = cudaGetDeviceCount(&dev_count);
    if (e != cudaSuccess || dev_count < 1) {
        fail_cuda(err, err_len, "no usable CUDA device", e);
        return NULL;
    }

    int ids[VITNA_MAX_GPUS];
    size_t nd = 0;
    if (!device_ids || n_devices == 0) {
        ids[0] = 0;
        nd = 1;
    } else {
        if (n_devices > VITNA_MAX_GPUS) {
            fail(err, err_len, "too many GPU devices requested (%zu, max %d)", n_devices, VITNA_MAX_GPUS);
            return NULL;
        }
        for (size_t i = 0; i < n_devices; i++) {
            if (device_ids[i] < 0 || device_ids[i] >= dev_count) {
                fail(err, err_len, "GPU device %d does not exist (found %d device%s)", device_ids[i], dev_count, dev_count == 1 ? "" : "s");
                return NULL;
            }
            ids[i] = device_ids[i];
        }
        nd = n_devices;
    }

    if (nd == 1) {
        return create_shard(m, cos_tab, sin_tab, ids[0], 0, c->n_layers, true, true, expert_cache_bytes, m->gpu_kv_layers, true, 1, err, err_len);
    }

    /* Multi-GPU / multi-shard pipeline-parallel plan (Gate A13). */
    vitna_gpu_device_spec_t devs[VITNA_MAX_GPUS];
    memset(devs, 0, sizeof(devs));
    size_t same_dev_total[VITNA_MAX_GPUS];
    for (size_t i = 0; i < nd; i++) {
        size_t cnt = 0;
        for (size_t j = 0; j < nd; j++) {
            if (ids[j] == ids[i]) cnt++;
        }
        same_dev_total[i] = cnt;
    }
    for (size_t i = 0; i < nd; i++) {
        cudaDeviceProp p;
        size_t free_b = 0, total_b = 0;
        e = cudaSetDevice(ids[i]);
        if (e == cudaSuccess) e = cudaGetDeviceProperties(&p, ids[i]);
        if (e == cudaSuccess) e = cudaMemGetInfo(&free_b, &total_b);
        if (e != cudaSuccess) {
            char msg[64];
            snprintf(msg, sizeof(msg), "cannot query GPU device %d", ids[i]);
            fail_cuda(err, err_len, msg, e);
            return NULL;
        }
        devs[i].index = ids[i];
        snprintf(devs[i].name, sizeof(devs[i].name), "%s", p.name);
        devs[i].total_bytes = total_b / same_dev_total[i];
        devs[i].free_bytes = free_b / same_dev_total[i];
    }

    vitna_gpu_model_budget_t budget;
    memset(&budget, 0, sizeof(budget));
    budget.n_layers = c->n_layers;
    budget.embed_bytes = padded(matrix_bytes(&m->embed));
    budget.head_bytes = padded(matrix_bytes(&m->lm_head)) + padded(c->hidden * sizeof(float));
    {
        const vitna_llama_layer_t* L0 = &m->layers[0];
        const vitna_matrix_t* mats[8] = { &L0->q, &L0->k, &L0->v, &L0->o, &L0->gate, &L0->up, &L0->down, &L0->router };
        for (int i = 0; i < 8; i++) budget.layer_weights_bytes += padded(matrix_bytes(mats[i]));
        budget.layer_weights_bytes += 2 * padded(c->hidden * sizeof(float));
        if (c->qk_norm) {
            budget.layer_weights_bytes += c->qk_norm_per_head ? 2 * padded(c->head_dim * sizeof(float))
                                                              : padded(q_dim * sizeof(float)) + padded(kv_dim * sizeof(float));
        }
    }
    budget.layer_kv_bytes = 2 * padded(m->seqs * m->ctx * kv_dim * sizeof(float));
    if (c->n_experts) {
        budget.expert_bytes_per_layer = c->n_experts * expert_slot_bytes_range(m, 0, c->n_layers);
    }
    budget.reserve_bytes = EXPERT_MARGIN;

    vitna_gpu_split_plan_t plan;
    if (!vitna_gpu_plan_split(devs, nd, &budget, split_ratios, &plan)) {
        if (c->n_experts && plan.n_shards > 0) {
            /* MoE supports Gate A10 host KV staging: retry planning with KV staged as needed. */
            budget.layer_kv_bytes = 0;
            if (!vitna_gpu_plan_split(devs, nd, &budget, split_ratios, &plan)) {
                fail(err, err_len, "%s", plan.reason);
                return NULL;
            }
        } else {
            fail(err, err_len, "%s", plan.reason);
            return NULL;
        }
    }

    struct vitna_cuda_model* root = NULL;
    for (size_t s = 0; s < plan.n_shards; s++) {
        const vitna_gpu_shard_t* sh_plan = &plan.shards[s];
        const size_t sh_layers = sh_plan->layer_end - sh_plan->layer_begin;
        int sh_kv_override = -1;
        if (m->gpu_kv_layers >= 0) {
            if ((size_t)m->gpu_kv_layers <= sh_plan->layer_begin) sh_kv_override = 0;
            else if ((size_t)m->gpu_kv_layers >= sh_plan->layer_end) sh_kv_override = (int)sh_layers;
            else sh_kv_override = (int)((size_t)m->gpu_kv_layers - sh_plan->layer_begin);
        }
        size_t sh_ec_bytes = 0;
        if (expert_cache_bytes > 0) {
            sh_ec_bytes = (expert_cache_bytes * sh_layers + c->n_layers - 1) / c->n_layers;
        }
        size_t same_dev_rem = 0;
        for (size_t j = s; j < plan.n_shards; j++) {
            if (plan.shards[j].device_index == sh_plan->device_index) same_dev_rem++;
        }
        struct vitna_cuda_model* sh = create_shard(m, cos_tab, sin_tab, sh_plan->device_index, sh_plan->layer_begin, sh_plan->layer_end,
                                                   sh_plan->holds_embed, sh_plan->holds_head, sh_ec_bytes, sh_kv_override, s == 0, same_dev_rem,
                                                   err, err_len);
        if (!sh) {
            vitna_cuda_free(root);
            return NULL;
        }
        if (s == 0) {
            root = sh;
            root->n_shards = (int)plan.n_shards;
            root->split_plan = plan;
        }
        root->shards[s] = sh;
        if (s > 0 && root->moe && !sh->ec.static_resident) {
            sh->ec.pinned = root->ec.pinned;
        }
    }

    /* Probe P2P between adjacent shards; same physical device uses direct D2D copy. */
    for (int s = 0; s + 1 < root->n_shards; s++) {
        const int a = root->shards[s]->device;
        const int b = root->shards[s + 1]->device;
        if (a == b) {
            root->peer_ok[s] = true;
            continue;
        }
        int can_ab = 0, can_ba = 0;
        if (cudaDeviceCanAccessPeer(&can_ab, a, b) == cudaSuccess && can_ab &&
            cudaDeviceCanAccessPeer(&can_ba, b, a) == cudaSuccess && can_ba) {
            cudaError_t ea = cudaSetDevice(a);
            if (ea == cudaSuccess) ea = cudaDeviceEnablePeerAccess(b, 0);
            if (ea == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); ea = cudaSuccess; }
            cudaError_t eb = cudaSetDevice(b);
            if (eb == cudaSuccess) eb = cudaDeviceEnablePeerAccess(a, 0);
            if (eb == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); eb = cudaSuccess; }
            root->peer_ok[s] = (ea == cudaSuccess && eb == cudaSuccess);
        } else {
            cudaGetLastError();
            root->peer_ok[s] = false;
        }
    }
    vitna_gpu_plan_format(&plan, root->name, sizeof(root->name));
    return root;
}

bool vitna_cuda_step(struct vitna_cuda_model* g, size_t seq, int32_t token, size_t pos, float* logits, char* err, size_t err_len) {
    if (g->moe) return fail(err, err_len, "a mixture of experts runs a layer at a time, routed in between (vitna_cuda_moe_route)");
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    cudaError_t e = cudaSuccess;
    for (int s = 0; s < ns && e == cudaSuccess; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        if (s > 0) {
            e = transfer_hidden(g, s, sh->x, g->shards[s - 1]->x, (size_t)sh->hidden * sizeof(float));
            if (e != cudaSuccess) break;
        } else {
            e = cudaSetDevice(sh->device);
            if (e != cudaSuccess) break;
        }
        set_row_kernel<<<1, 1, 0, sh->stream>>>(sh->rows, token, (int)pos, (int)seq);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaGraphLaunch(sh->body, sh->stream);
        if (e == cudaSuccess && s == ns - 1 && logits) e = cudaGraphLaunch(sh->head, sh->stream);
    }
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass could not be launched", e);
    if (logits) {
        struct vitna_cuda_model* tail = last_shard(g);
        const size_t bytes = (size_t)tail->vocab * sizeof(float);
        e = cudaSetDevice(tail->device);
        if (e == cudaSuccess) e = cudaMemcpyAsync(tail->host_logits, tail->logits, bytes, cudaMemcpyDeviceToHost, tail->stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(tail->stream);
        if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
        memcpy(logits, tail->host_logits, bytes);
    }
    return true;
}

/* The logits of the n rows at x (n at most LOGIT_ROWS), copied to out, n x vocab. */
static cudaError_t logits_rows(struct vitna_cuda_model* g, const float* x, int n, float* out) {
    rmsnorm_rows_kernel<<<n, THREADS, 0, g->stream>>>(x, g->final_norm, g->p_xn, g->hidden, g->eps);
    gemm(g, g->p_xn, g->hidden, &g->lm_head, g->p_logits, g->vocab, n, g->vocab, g->hidden, 0);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) {
        e = cudaMemcpyAsync(out, g->p_logits, (size_t)n * g->vocab * sizeof(float), cudaMemcpyDeviceToHost, g->stream);
    }
    if (e == cudaSuccess) e = cudaStreamSynchronize(g->stream);
    return e;
}

size_t vitna_cuda_prompt_piece_min(const struct vitna_cuda_model* g) {
    return g->prompt ? FEW_TOKENS + 1 : 1;
}

size_t vitna_cuda_prompt_min(const struct vitna_cuda_model* g) {
    return g->prompt ? PROMPT_MIN : SIZE_MAX;
}

bool vitna_cuda_steps(struct vitna_cuda_model* g, size_t seq, const int32_t* tokens, size_t count, size_t pos, float* logits, size_t rows,
                      char* err, size_t err_len) {
    if (!g->prompt) return fail(err, err_len, "this model's prompts cannot run many tokens at once on the GPU");
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    struct vitna_cuda_model* tail = last_shard(g);
    cudaError_t e = cudaSetDevice(g->device);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    if (!logits) rows = 0;
    const size_t first = count - rows; /* the first position whose logits are wanted */

    /* From pageable memory, so tokens may change as soon as this returns. */
    e = cudaMemcpyAsync(g->p_tokens, tokens, count * sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
    int T = 0;
    for (size_t c0 = 0; e == cudaSuccess && c0 < count; c0 += (size_t)T) {
        const size_t rest = count - c0;
        size_t t = rest < g->prefill ? rest : g->prefill;
        if (rest > t && rest - t <= FEW_TOKENS) t = rest - (FEW_TOKENS + 1);
        T = (int)t;
        for (int s = 0; e == cudaSuccess && s < ns; s++) {
            struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
            if (s > 0) {
                e = transfer_hidden(g, s, sh->p_x, g->shards[s - 1]->p_x, (size_t)T * (size_t)sh->hidden * sizeof(float));
                if (e != cudaSuccess) break;
            } else {
                e = cudaSetDevice(sh->device);
                if (e != cudaSuccess) break;
            }
            enqueue_chunk(sh, (int)seq, c0, (int)(pos + c0), T);
            e = cudaGetLastError();
        }
        /* The wanted logits among this chunk's rows, when more than the last are wanted. */
        if (e == cudaSuccess && rows > 1) {
            e = cudaSetDevice(tail->device);
            for (size_t r = first > c0 ? first : c0; e == cudaSuccess && r < c0 + T; r += LOGIT_ROWS) {
                const size_t n = c0 + T - r < LOGIT_ROWS ? c0 + T - r : LOGIT_ROWS;
                e = logits_rows(tail, tail->p_x + (r - c0) * tail->hidden, (int)n, logits + (r - first) * tail->vocab);
            }
        }
    }
    /* The next token's logits alone come from the head a step uses, on the last row. */
    if (e == cudaSuccess && rows == 1) {
        const size_t bytes = (size_t)tail->vocab * sizeof(float);
        e = cudaSetDevice(tail->device);
        if (e == cudaSuccess) {
            enqueue_head_of(tail, tail->p_x + (size_t)(T - 1) * tail->hidden);
            e = cudaGetLastError();
        }
        if (e == cudaSuccess) e = cudaMemcpyAsync(tail->host_logits, tail->logits, bytes, cudaMemcpyDeviceToHost, tail->stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(tail->stream);
        if (e == cudaSuccess) memcpy(logits, tail->host_logits, bytes);
    }
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
    return true;
}

size_t vitna_cuda_exact_max(const struct vitna_cuda_model* g) {
    if (!g) return 0;
    /* A mixture's rows go through vitna_cuda_moe_rows_*, which model.c drives. */
    return g->moe ? MOE_ROWS : (size_t)g->multi_max;
}

bool vitna_cuda_rows(struct vitna_cuda_model* g, const vitna_cuda_row_t* rows, size_t count, float* const* logits, char* err,
                     size_t err_len) {
    if (count < 1 || count > (size_t)g->multi_max) return fail(err, err_len, "%zu rows at once is more than this model takes (%d)", count, g->multi_max);
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    cudaError_t e = cudaSuccess;
    for (int s = 0; s < ns && e == cudaSuccess; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        e = cudaSetDevice(sh->device);
        if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
        if (!sh->multi[count]) {
            sh->capture_T = (int)count;
            e = capture(sh, enqueue_multi, &sh->multi[count]);
            if (e != cudaSuccess) return fail_cuda(err, err_len, "capturing several steps as a CUDA graph failed", e);
        }
        if (s > 0) {
            e = transfer_hidden(g, s, sh->p_x, g->shards[s - 1]->p_x, count * (size_t)sh->hidden * sizeof(float));
            if (e != cudaSuccess) break;
        }
        e = cudaMemcpyAsync(sh->rows, rows, count * sizeof(row_t), cudaMemcpyHostToDevice, sh->stream);
        if (e == cudaSuccess) e = cudaGraphLaunch(sh->multi[count], sh->stream);
    }
    struct vitna_cuda_model* tail = last_shard(g);
    const size_t bytes = count * tail->vocab * sizeof(float);
    if (e == cudaSuccess) e = cudaSetDevice(tail->device);
    if (e == cudaSuccess) e = cudaMemcpyAsync(tail->host_multi, tail->p_logits, bytes, cudaMemcpyDeviceToHost, tail->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(tail->stream);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
    for (size_t i = 0; i < count; i++) {
        if (logits[i]) memcpy(logits[i], tail->host_multi + i * tail->vocab, tail->vocab * sizeof(float));
    }
    return true;
}

/* --- A mixture of experts, layer by layer --- */

/* The copies that have finished, oldest first, their sources released to
 * the expert stream. */
static void settle(expert_cache_t* c) {
    while (c->p_len > 0) {
        const cudaError_t e = cudaEventQuery(c->pending[c->p_head].done);
        if (e != cudaSuccess) {
            if (e == cudaErrorNotReady) cudaGetLastError(); /* not an error: the copy is still running */
            return;
        }
        vitna_expert_stream_release(c->stream, &c->pending[c->p_head].place, 1);
        c->p_head = (c->p_head + 1) % PENDING_MAX;
        c->p_len--;
    }
}

/* Wait for the oldest copies until at most n are left, releasing their sources. */
static cudaError_t drain(expert_cache_t* c, int n) {
    while (c->p_len > n) {
        const cudaError_t e = cudaEventSynchronize(c->pending[c->p_head].done);
        if (e != cudaSuccess) return e;
        vitna_expert_stream_release(c->stream, &c->pending[c->p_head].place, 1);
        c->p_head = (c->p_head + 1) % PENDING_MAX;
        c->p_len--;
    }
    return cudaSuccess;
}

/* A slot to give an expert: an empty one, or else the least used of those
 * not held, the least recently used between equals, as the expert stream
 * chooses (expert_stream.c). -1 if every slot is held. */
static int free_slot(const expert_cache_t* c) {
    int best = -1;
    for (int i = 0; i < c->n_slots; i++) {
        const eslot_t* x = &c->slots[i];
        if (x->held) continue;
        if (x->place < 0) return i;
        if (best < 0) {
            best = i;
            continue;
        }
        const eslot_t* b = &c->slots[best];
        const uint32_t cx = c->uses[x->place], cb = c->uses[b->place];
        if (cx < cb || (cx == cb && x->last_use < b->last_use)) best = i;
    }
    return best;
}

/* Give slot s to the expert at place and queue the copy of its gate, up and
 * down matrices from data into it, on the copy stream, then the event that
 * marks the copy done. The slot is held. A source the expert stream holds
 * stays held until the copy has finished (settle, drain). */
static cudaError_t fill(expert_cache_t* c, int s, uint32_t place, const vitna_expert_data_t* data, bool guessed) {
    eslot_t* x = &c->slots[s];
    if (x->place >= 0) c->where[x->place] = -1;
    x->place = (int64_t)place;
    c->where[place] = s;
    x->held = true;
    x->guessed = guessed;
    x->last_use = ++c->clock;
    x->filling = true;
    unsigned char* dst = c->mem + (size_t)s * c->slot_bytes;
    const size_t layer = place / (c->n_places / (size_t)c->n_layers);
    const size_t* bytes = c->part_bytes + 3 * layer;
    const size_t* off = c->part_off + 3 * layer;
    cudaError_t e = cudaSuccess;
    for (int p = 0; p < 3 && e == cudaSuccess; p++) {
        e = cudaMemcpyAsync(dst + off[p], data->part[p], bytes[p], cudaMemcpyHostToDevice, c->copy);
        c->bytes_copied += bytes[p];
    }
    if (e == cudaSuccess) e = cudaEventRecord(x->filled, c->copy);
    c->copies++;
    if (c->stream) {
        uint32_t gplace = place + c->place_base;
        if (e == cudaSuccess && c->p_len == PENDING_MAX) e = drain(c, PENDING_MAX - 1);
        pending_t* p = &c->pending[(c->p_head + c->p_len) % PENDING_MAX];
        if (e == cudaSuccess) e = cudaEventRecord(p->done, c->copy);
        if (e == cudaSuccess) {
            p->place = gplace;
            c->p_len++;
        } else {
            vitna_expert_stream_release(c->stream, &gplace, 1);
        }
    }
    if (e != cudaSuccess) {
        /* The slot cannot be trusted: let it be empty. */
        c->where[place] = -1;
        x->place = -1;
    }
    return e;
}

bool vitna_cuda_moe_route(struct vitna_cuda_model* g, size_t seq, int32_t token, size_t pos, size_t layer, float* logits, float* next,
                          char* err, size_t err_len) {
    if (!g->moe || layer >= (size_t)g->total_layers || (next && layer + 1 >= (size_t)g->total_layers)) {
        return fail(err, err_len, "layer %zu of this model cannot be routed", layer);
    }
    const int si = shard_index_for_layer(g, layer);
    if (si < 0) return fail(err, err_len, "layer %zu is not mapped to a GPU shard", layer);
    struct vitna_cuda_model* sh = g->shards[si] ? g->shards[si] : g;
    const int l = (int)layer - sh->layer_begin;
    cudaError_t e = cudaSuccess;
    if (l == 0 && si > 0) {
        e = transfer_hidden(g, si, sh->x, g->shards[si - 1]->x, (size_t)sh->hidden * sizeof(float));
        if (e != cudaSuccess) return fail_cuda(err, err_len, "transferring hidden state between GPUs failed", e);
    } else {
        e = cudaSetDevice(sh->device);
        if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    }
    const cudaStream_t s = sh->stream;
    const int H = sh->hidden, E = sh->n_experts;
    if (l == 0) {
        set_row_kernel<<<1, 1, 0, s>>>(sh->rows, token, (int)pos, (int)seq);
        if (sh->holds_embed) {
            LAUNCH(sh->embed.dtype, embed_kernel, blocks_for((size_t)H, THREADS), 0, s, sh->embed.w, sh->rows, H, sh->x);
        }
    }
    const row_t row = { token, (int32_t)pos, (int32_t)seq };
    e = stage_kv(sh, l, &row, 1, true);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the key-value cache could not be copied to the device", e);
    enqueue_attention(sh, l, (int)pos + 1);
    e = stage_kv(sh, l, &row, 1, false);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the key-value cache could not be copied back from the device", e);
    const dlayer_t* L = &sh->layers[l];
    const bool local_next = next != NULL && (l + 1 < sh->n_layers) && sh->layers[l + 1].is_moe;
    const dlayer_t* N = local_next ? &sh->layers[l + 1] : L;
    if (!L->is_moe) {
        enqueue_dense_mlp_step(sh, L);
        if (local_next) {
            LAUNCH(N->router.dtype, router_kernel, dim3(blocks_for((size_t)E, WARPS), 1), (size_t)H * sizeof(float), s, sh->x, N->mlp_norm,
                   N->router.w, N->mlp_norm, N->router.w, sh->eps, sh->router_out, H, E);
            e = cudaGetLastError();
            if (e == cudaSuccess) e = cudaMemcpyAsync(sh->host_router, sh->router_out, (size_t)E * sizeof(float), cudaMemcpyDeviceToHost, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
            memcpy(next, sh->host_router, (size_t)E * sizeof(float));
        } else {
            e = cudaGetLastError();
            if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
            if (next) memset(next, 0, (size_t)E * sizeof(float));
        }
        return true;
    }
    LAUNCH(L->router.dtype, router_kernel, dim3(blocks_for((size_t)E, WARPS), local_next ? 2 : 1), (size_t)H * sizeof(float), s, sh->x, L->mlp_norm,
           L->router.w, N->mlp_norm, N->router.w, sh->eps, sh->router_out, H, E);
    if (sh->cpu) norm_out_kernel<<<1, THREADS, (size_t)H * sizeof(float), s>>>(sh->x, L->mlp_norm, sh->eps, sh->moe_xs, H);
    e = cudaGetLastError();
    const size_t n = (local_next ? 2 : 1) * (size_t)E;
    if (e == cudaSuccess) e = cudaMemcpyAsync(sh->host_router, sh->router_out, n * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess && sh->cpu) e = cudaMemcpyAsync(sh->host_xs, sh->moe_xs, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
    if (logits) memcpy(logits, sh->host_router, (size_t)E * sizeof(float));
    if (local_next) memcpy(next, sh->host_router + E, (size_t)E * sizeof(float));
    else if (next) memset(next, 0, (size_t)E * sizeof(float));
    return true;
}

/* A cost a byte, averaged as it is measured: the latest counts a tenth. */
static void average(double* v, double x) {
    *v = *v > 0 ? 0.9 * *v + 0.1 * x : x;
}

/* Gate A8: layer's experts, those the device lacks shared between the CPU
 * and the bus (vitna_cuda_cpu_experts). The device runs those it holds, as
 * vitna_cuda_moe_experts does, and of those it lacks it has some copied in
 * and runs them too, while the CPU runs the rest from memory in the GPU's
 * arithmetic (warp.h), so each of its outputs is the bits the device's would
 * be. The device keeps each output apart (experts_parts_kernel), the CPU's
 * are copied up beside them, and experts_mix_kernel weights and adds them
 * all in the order given, as experts_down_kernel does: the residual is the
 * one vitna_cuda_moe_experts leaves, bit for bit, whichever experts ran where.
 *
 * The split follows what each costs, measured as they run. Of the experts a
 * layer lacks, the CPU takes as many as let the layer finish soonest, given
 * what an expert has cost each lately, the least used first, and none when
 * the copies alone finish sooner; the rest are copied in, where they stay
 * for the tokens after. A side left out for SPLIT_PROBE layers is given one
 * expert, so that neither cost goes stale. The CPU's outputs leave host_y
 * on the device's stream, which the next layer's vitna_cuda_moe_route waits
 * for before this runs again. */
static bool moe_experts_split(struct vitna_cuda_model* g, size_t layer, const int32_t* ids, const float* weights, size_t k,
                              const int32_t* guess, char* err, size_t err_len) {
    expert_cache_t* c = &g->ec;
    const size_t E = (size_t)g->n_experts, H = (size_t)g->hidden, I = (size_t)g->intermediate;
    const dlayer_t* L = &g->layers[layer];
    const size_t* part = c->part_bytes + 3 * layer;
    const size_t expert_bytes = part[0] + part[1] + part[2];

    /* What the copies made for the layer before cost, now that they are done. */
    if (c->copy_timed) {
        float ms = 0.0f;
        const cudaError_t q = cudaEventQuery(c->copy_t1);
        if (q == cudaSuccess) {
            if (cudaEventElapsedTime(&ms, c->copy_t0, c->copy_t1) == cudaSuccess && ms > 0.0f) average(&c->copy_ms_b, ms / (double)c->copy_timed);
            c->copy_timed = 0;
        }
        cudaGetLastError(); /* not ready is not an error */
    }

    /* The experts the device holds, finished (ready) or still being copied
     * (waited for), and those it lacks. Each held is held until this
     * returns, so neither a copy for another nor the guess takes its slot. */
    int ready_at[EXPERTS_MAX], ready_slot[EXPERTS_MAX], n_ready = 0;
    int wait_at[EXPERTS_MAX], wait_slot[EXPERTS_MAX], n_wait = 0;
    int miss_at[EXPERTS_MAX], n_miss = 0;
    uint32_t miss_place[EXPERTS_MAX];
    int held[3 * EXPERTS_MAX], n_held = 0;
    for (size_t i = 0; i < k; i++) {
        const uint32_t place = (uint32_t)(layer * E + (size_t)ids[i]);
        c->uses[place]++;
        if (++c->acquired % 65536 == 0) {
            for (size_t p = 0; p < c->n_places; p++) c->uses[p] /= 2;
        }
        const int s = c->where[place];
        if (s < 0) {
            c->misses++;
            miss_place[n_miss] = place;
            miss_at[n_miss++] = (int)i;
            continue;
        }
        eslot_t* x = &c->slots[s];
        x->held = true;
        held[n_held++] = s;
        x->last_use = ++c->clock;
        if (x->filling) {
            const cudaError_t q = cudaEventQuery(x->filled);
            if (q == cudaSuccess) x->filling = false;
            else if (q == cudaErrorNotReady) cudaGetLastError();
        }
        if (x->filling) {
            c->in_flight++;
            wait_slot[n_wait] = s;
            wait_at[n_wait++] = (int)i;
        } else {
            c->hits++;
            ready_slot[n_ready] = s;
            ready_at[n_ready++] = (int)i;
        }
        if (x->guessed) {
            c->prefetch_used++;
            x->guessed = false;
        }
    }

    /* The CPU's share of those it lacks, the least used of them: as many
     * as let the layer finish soonest, the CPU running its share while the
     * rest are copied, by what an expert has cost each lately. Until both
     * costs are known, both sides take some. Every SPLIT_PROBE layers with
     * misses that one side has not been given any, it is given one, so that
     * its cost is never long out of date: the box's load changes it. */
    bool on_cpu[EXPERTS_MAX] = { false };
    int n_cpu = 0;
    if (n_miss) {
        const double cpu_e = c->cpu_ms_b * (double)expert_bytes, copy_e = c->copy_ms_b * (double)expert_bytes;
        if (cpu_e <= 0) {
            n_cpu = (n_miss + 1) / 2;
        } else if (copy_e <= 0) {
            n_cpu = n_miss / 2;
        } else {
            double best = copy_e * (double)n_miss;
            for (int n = 1; n <= n_miss; n++) {
                const double t = fmax(cpu_e * (double)n, copy_e * (double)(n_miss - n));
                if (t < best) {
                    best = t;
                    n_cpu = n;
                }
            }
        }
        c->cpu_idle = n_cpu > 0 ? 0 : c->cpu_idle + 1;
        c->copy_idle = n_cpu < n_miss ? 0 : c->copy_idle + 1;
        if (c->cpu_idle >= SPLIT_PROBE) {
            n_cpu = 1;
            c->cpu_idle = 0;
        } else if (c->copy_idle >= SPLIT_PROBE) {
            n_cpu--;
            c->copy_idle = 0;
        }
        int order[EXPERTS_MAX];
        for (int j = 0; j < n_miss; j++) {
            int at = j;
            while (at > 0 && c->uses[miss_place[order[at - 1]]] > c->uses[miss_place[j]]) {
                order[at] = order[at - 1];
                at--;
            }
            order[at] = j;
        }
        for (int j = 0; j < n_cpu; j++) on_cpu[order[j]] = true;
    }

    /* The device's finished experts' gate and up, started first, so that
     * they run while the rest are found, copied and run. */
    cudaError_t e = cudaSuccess;
    bool ok = true;
    experts_t ex;
    memset(&ex, 0, sizeof(ex));
    const size_t* off = c->part_off + 3 * layer;
    const auto put = [&](int d, int s, int at) {
        const unsigned char* base = c->mem + (size_t)s * c->slot_bytes;
        ex.gate[d] = base + off[0];
        ex.up[d] = base + off[1];
        ex.down[d] = base + off[2];
        ex.weight[d] = weights[at];
    };
    for (int d = 0; d < n_ready; d++) put(d, ready_slot[d], ready_at[d]);
    ex.k = n_ready;
    if (n_ready) {
        LAUNCH(L->e_gu, experts_in_kernel, grid_for(g, n_ready * (int)I), H * sizeof(float), g->stream, g->x, L->mlp_norm, g->eps, ex,
               g->moe_act, (int)H, (int)I);
        e = cudaGetLastError();
        ok = e == cudaSuccess;
    }

    /* The guess's places, in the next layer, and those of them the device lacks. */
    uint32_t next_places[EXPERTS_MAX], lacking[EXPERTS_MAX];
    size_t n_lacking = 0;
    for (size_t j = 0; guess && j < k; j++) {
        next_places[j] = (uint32_t)((layer + 1) * E + (size_t)guess[j]);
        if (c->where[next_places[j]] < 0) lacking[n_lacking++] = next_places[j];
    }

    /* Where those it lacks are: held in the expert stream, read from the
     * drive where it lacks them too, or in the mapped checkpoint. */
    vitna_expert_data_t data[EXPERTS_MAX];
    uint32_t g_miss[EXPERTS_MAX], g_lacking[EXPERTS_MAX];
    for (int j = 0; j < n_miss; j++) g_miss[j] = miss_place[j] + c->place_base;
    for (size_t j = 0; j < n_lacking; j++) g_lacking[j] = lacking[j] + c->place_base;
    if (ok && n_miss && c->stream) {
        e = drain(c, c->p_max);
        ok = e == cudaSuccess;
        if (ok) {
            vitna_expert_stream_hold(c->stream, g_miss, (size_t)n_miss);
            if (n_lacking) vitna_expert_stream_prefetch(c->stream, g_lacking, n_lacking);
            if (!vitna_expert_stream_wait(c->stream, g_miss, (size_t)n_miss, data)) {
                for (int i = 0; i < n_held; i++) c->slots[held[i]].held = false;
                return fail(err, err_len, "reading an expert from the drive failed");
            }
        }
    } else if (ok && n_miss) {
        for (int j = 0; j < n_miss; j++) {
            for (int p = 0; p < 3; p++) data[j].part[p] = c->parts[(size_t)miss_place[j] * 3 + p];
        }
    } else if (ok && c->stream && n_lacking) {
        vitna_expert_stream_prefetch(c->stream, g_lacking, n_lacking);
    }
    const bool stream_held = ok && n_miss && c->stream;

    /* The bus's share, copied in, timed; each fill takes over its source's
     * hold in the expert stream, which the copy lets go of when done. One
     * there is no slot for goes to the CPU instead. */
    size_t copied = 0;
    int j = 0;
    for (; ok && j < n_miss; j++) {
        if (on_cpu[j]) continue;
        const int s = free_slot(c);
        if (s < 0) {
            on_cpu[j] = true;
            n_cpu++;
            continue;
        }
        if (copied == 0 && !c->copy_timed) {
            e = cudaEventRecord(c->copy_t0, c->copy);
            ok = e == cudaSuccess;
            if (!ok) break;
        }
        e = fill(c, s, miss_place[j], &data[j], false);
        ok = e == cudaSuccess;
        held[n_held++] = s;
        wait_slot[n_wait] = s;
        wait_at[n_wait++] = miss_at[j];
        copied += expert_bytes;
    }
    /* After a failure, the bus's share not yet given to a copy (a fill that
     * fails lets go of its own) is held for nothing. */
    for (int r = j; !ok && stream_held && r < n_miss; r++) {
        if (!on_cpu[r]) vitna_expert_stream_release(c->stream, &g_miss[r], 1);
    }
    if (ok && copied && !c->copy_timed) {
        e = cudaEventRecord(c->copy_t1, c->copy);
        ok = e == cudaSuccess;
        if (ok) c->copy_timed = copied;
    }

    /* Those being copied, once they are there, then every device expert's
     * output apart; or, with all of them finished and none on the CPU,
     * experts_down_kernel adds them as vitna_cuda_moe_experts does. */
    for (int w = 0; ok && w < n_wait; w++) {
        e = cudaStreamWaitEvent(g->stream, c->slots[wait_slot[w]].filled, 0);
        ok = e == cudaSuccess;
    }
    const int n_dev = n_ready + n_wait;
    if (ok && n_wait) {
        experts_t wx;
        memset(&wx, 0, sizeof(wx));
        for (int w = 0; w < n_wait; w++) put(n_ready + w, wait_slot[w], wait_at[w]);
        for (int w = 0; w < n_wait; w++) {
            wx.gate[w] = ex.gate[n_ready + w];
            wx.up[w] = ex.up[n_ready + w];
        }
        wx.k = n_wait;
        LAUNCH(L->e_gu, experts_in_kernel, grid_for(g, n_wait * (int)I), H * sizeof(float), g->stream, g->x, L->mlp_norm, g->eps, wx,
               g->moe_act + (size_t)n_ready * I, (int)H, (int)I);
        e = cudaGetLastError();
        ok = e == cudaSuccess;
    }
    ex.k = n_dev;
    const bool mixed = n_cpu > 0 || n_wait > 0;
    if (ok && n_dev) {
        if (mixed) {
            LAUNCH(L->e_down, experts_parts_kernel, grid_for(g, n_dev * (int)H), 0, g->stream, g->moe_act, ex, g->moe_y, (int)H, (int)I);
        } else {
            LAUNCH(L->e_down, experts_down_kernel, grid_for(g, (int)H), (size_t)n_dev * I * sizeof(float), g->stream, g->moe_act, ex, g->x,
                   (int)H, (int)I);
        }
        e = cudaGetLastError();
        ok = e == cudaSuccess;
    }

    /* The guess, copied as vitna_cuda_moe_experts copies it, behind this layer's copies. */
    for (size_t j = 0; ok && guess && j < (k + 1) / 2; j++) {
        uint32_t place = next_places[j];
        uint32_t gplace = place + c->place_base;
        if (c->where[place] >= 0) continue;
        vitna_expert_data_t d;
        if (c->stream) {
            if (c->p_len >= c->p_max || !vitna_expert_stream_hold_ready(c->stream, gplace, &d)) continue;
        } else {
            for (int p = 0; p < 3; p++) d.part[p] = c->parts[(size_t)place * 3 + p];
        }
        const int s = free_slot(c);
        if (s < 0) {
            if (c->stream) vitna_expert_stream_release(c->stream, &gplace, 1);
            break;
        }
        e = fill(c, s, place, &d, true);
        ok = e == cudaSuccess;
        held[n_held++] = s;
        c->prefetched++;
    }

    /* The CPU's share, timed, its holds let go of, and its outputs copied up
     * and mixed with the device's in the order given. */
    uint32_t cpu_place[EXPERTS_MAX];
    int cpu_at[EXPERTS_MAX], n_run = 0;
    vitna_warp_expert_t jobs[EXPERTS_MAX];
    for (int j = 0; j < n_miss; j++) {
        if (!on_cpu[j]) continue;
        jobs[n_run].gate = data[j].part[0];
        jobs[n_run].up = data[j].part[1];
        jobs[n_run].down = data[j].part[2];
        jobs[n_run].y = g->host_y + (size_t)n_run * H;
        cpu_place[n_run] = g_miss[j];
        cpu_at[n_run++] = miss_at[j];
    }
    if (ok && n_run) {
        const auto t0 = std::chrono::steady_clock::now();
        vitna_warp_experts(g->cpu, jobs, (size_t)n_run, L->e_gu, L->e_down, H, I, g->host_xs, g->cpu_act, g->cpu_scratch);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        c->cpu_ms += ms;
        c->on_cpu += (uint64_t)n_run;
        average(&c->cpu_ms_b, ms / ((double)n_run * (double)expert_bytes));
    }
    if (stream_held && n_run) vitna_expert_stream_release(c->stream, cpu_place, (size_t)n_run);
    if (ok && mixed) {
        mix_t m;
        memset(&m, 0, sizeof(m));
        m.k = (int)k;
        for (int d = 0; d < n_ready; d++) m.at[ready_at[d]] = d;
        for (int w = 0; w < n_wait; w++) m.at[wait_at[w]] = n_ready + w;
        for (int j = 0; j < n_run; j++) m.at[cpu_at[j]] = n_dev + j;
        for (size_t i = 0; i < k; i++) m.weight[i] = weights[i];
        if (n_run) {
            e = cudaMemcpyAsync(g->moe_y + (size_t)n_dev * H, g->host_y, (size_t)n_run * H * sizeof(float), cudaMemcpyHostToDevice, g->stream);
        }
        if (e == cudaSuccess) {
            experts_mix_kernel<<<blocks_for(H, THREADS), THREADS, 0, g->stream>>>(g->moe_y, m, g->x, (int)H);
            e = cudaGetLastError();
        }
        ok = e == cudaSuccess;
    }
    for (int i = 0; i < n_held; i++) c->slots[held[i]].held = false;
    if (!ok) return fail_cuda(err, err_len, "the experts could not be run", e);
    return true;
}

bool vitna_cuda_moe_experts(struct vitna_cuda_model* root, size_t global_layer, const int32_t* ids, const float* weights, size_t k,
                            const int32_t* guess, char* err, size_t err_len) {
    if (!root->moe || global_layer >= (size_t)root->total_layers || k < 1 || k > (size_t)root->n_used ||
        (guess && global_layer + 1 >= (size_t)root->total_layers)) {
        return fail(err, err_len, "%zu experts of layer %zu cannot be run", k, global_layer);
    }
    const int si = shard_index_for_layer(root, global_layer);
    if (si < 0) return fail(err, err_len, "layer %zu is not mapped to a GPU shard", global_layer);
    struct vitna_cuda_model* g = root->shards[si] ? root->shards[si] : root;
    const size_t layer = global_layer - (size_t)g->layer_begin;
    if (guess && (layer + 1 >= (size_t)g->n_layers || !g->layers[layer + 1].is_moe)) guess = NULL;
    expert_cache_t* c = &g->ec;
    const size_t E = (size_t)g->n_experts;
    cudaError_t e = cudaSetDevice(g->device);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    const dlayer_t* L_cur = &g->layers[layer];
    if (c->static_resident) {
        experts_t ex;
        memset(&ex, 0, sizeof(ex));
        ex.k = (int)k;
        const size_t* off = c->part_off + 3 * layer;
        const unsigned char* lbase = c->layer_base[layer];
        const size_t stride = c->layer_stride[layer];
        for (size_t i = 0; i < k; i++) {
            const unsigned char* base = lbase + (size_t)ids[i] * stride;
            ex.gate[i] = base + off[0];
            ex.up[i] = base + off[1];
            ex.down[i] = base + off[2];
            ex.weight[i] = weights[i];
        }
        c->acquired += (uint64_t)k;
        c->hits += (uint64_t)k;
        enqueue_shared_expert_step_pre(g, L_cur);
        LAUNCH(L_cur->e_gu, experts_in_kernel, grid_for(g, (int)k * g->intermediate), (size_t)g->hidden * sizeof(float), g->stream, g->x,
               L_cur->mlp_norm, g->eps, ex, g->moe_act, g->hidden, g->intermediate);
        LAUNCH(L_cur->e_down, experts_down_kernel, grid_for(g, g->hidden), k * (size_t)g->intermediate * sizeof(float), g->stream, g->moe_act, ex,
               g->x, g->hidden, g->intermediate);
        enqueue_shared_expert_step_post(g, L_cur);
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail_cuda(err, err_len, "the experts could not be run on the device", e);
        return true;
    }
    if (c->stream) settle(c);
    if (g->cpu) {
        enqueue_shared_expert_step_pre(g, L_cur);
        if (!moe_experts_split(g, layer, ids, weights, k, guess, err, err_len)) return false;
        enqueue_shared_expert_step_post(g, L_cur);
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail_cuda(err, err_len, "shared expert failed on the device", e);
        return true;
    }

    /* The experts the device holds already, and those it lacks. Each is held
     * until this returns, so neither a copy for another nor the guess can
     * take its slot. Before this call the device finished every earlier
     * layer (vitna_cuda_moe_route waited for this layer's router), so a
     * slot nobody holds is read by nothing queued. */
    int slot_of[EXPERTS_MAX], held[2 * EXPERTS_MAX], n_held = 0;
    uint32_t missing[EXPERTS_MAX];
    int miss_at[EXPERTS_MAX], n_missing = 0;
    for (size_t i = 0; i < k; i++) {
        const uint32_t place = (uint32_t)(layer * E + (size_t)ids[i]);
        c->uses[place]++;
        if (++c->acquired % 65536 == 0) {
            for (size_t p = 0; p < c->n_places; p++) c->uses[p] /= 2;
        }
        const int s = c->where[place];
        slot_of[i] = s;
        if (s < 0) {
            missing[n_missing] = place;
            miss_at[n_missing++] = (int)i;
            c->misses++;
            continue;
        }
        eslot_t* x = &c->slots[s];
        x->held = true;
        held[n_held++] = s;
        x->last_use = ++c->clock;
        if (x->filling) {
            const cudaError_t q = cudaEventQuery(x->filled);
            if (q == cudaSuccess) x->filling = false;
            else if (q == cudaErrorNotReady) cudaGetLastError();
        }
        if (x->filling) c->in_flight++;
        else c->hits++;
        if (x->guessed) {
            c->prefetch_used++;
            x->guessed = false;
        }
    }

    /* The guess's places, in the next layer, and those of them the device
     * lacks: only those will be wanted from memory, so only those are
     * worth reading from the drive ahead. */
    uint32_t next_places[EXPERTS_MAX], lacking[EXPERTS_MAX];
    size_t n_lacking = 0;
    for (size_t j = 0; guess && j < k; j++) {
        next_places[j] = (uint32_t)((layer + 1) * E + (size_t)guess[j]);
        if (c->where[next_places[j]] < 0) lacking[n_lacking++] = next_places[j];
    }

    /* Those it lacks, copied in. Read from the drive where the expert
     * stream lacks them too: hold, start reading the guess there as the
     * CPU path does, then wait. */
    bool ok = true;
    uint32_t g_missing[EXPERTS_MAX], g_lacking[EXPERTS_MAX];
    for (int j = 0; j < n_missing; j++) g_missing[j] = missing[j] + c->place_base;
    for (size_t j = 0; j < n_lacking; j++) g_lacking[j] = lacking[j] + c->place_base;
    if (n_missing) {
        vitna_expert_data_t data[EXPERTS_MAX];
        if (c->stream) {
            e = drain(c, c->p_max);
            ok = e == cudaSuccess;
            if (ok) {
                vitna_expert_stream_hold(c->stream, g_missing, (size_t)n_missing);
                if (n_lacking) vitna_expert_stream_prefetch(c->stream, g_lacking, n_lacking);
                if (!vitna_expert_stream_wait(c->stream, g_missing, (size_t)n_missing, data)) {
                    for (int i = 0; i < n_held; i++) c->slots[held[i]].held = false;
                    return fail(err, err_len, "reading an expert from the drive failed");
                }
            }
        } else {
            for (int j = 0; j < n_missing; j++) {
                for (int p = 0; p < 3; p++) data[j].part[p] = c->parts[(size_t)missing[j] * 3 + p];
            }
        }
        for (int j = 0; ok && j < n_missing; j++) {
            /* At most k slots are held, and there are at least twice k. */
            const int s = free_slot(c);
            e = fill(c, s, missing[j], &data[j], false);
            ok = e == cudaSuccess;
            held[n_held++] = s;
            slot_of[miss_at[j]] = s;
            if (!ok && c->stream) vitna_expert_stream_release(c->stream, g_missing + j + 1, (size_t)(n_missing - j - 1));
        }
    } else if (c->stream && n_lacking) {
        vitna_expert_stream_prefetch(c->stream, g_lacking, n_lacking);
    }

    /* The layer's kernels, after the copies into their slots. */
    experts_t ex;
    memset(&ex, 0, sizeof(ex));
    ex.k = (int)k;
    for (size_t i = 0; ok && i < k; i++) {
        const eslot_t* x = &c->slots[slot_of[i]];
        if (x->filling) {
            e = cudaStreamWaitEvent(g->stream, x->filled, 0);
            ok = e == cudaSuccess;
        }
        const unsigned char* base = c->mem + (size_t)slot_of[i] * c->slot_bytes;
        const size_t* off = c->part_off + 3 * layer;
        ex.gate[i] = base + off[0];
        ex.up[i] = base + off[1];
        ex.down[i] = base + off[2];
        ex.weight[i] = weights[i];
    }
    if (ok) {
        const dlayer_t* L = &g->layers[layer];
        enqueue_shared_expert_step_pre(g, L);
        LAUNCH(L->e_gu, experts_in_kernel, grid_for(g, (int)k * g->intermediate), (size_t)g->hidden * sizeof(float), g->stream, g->x,
               L->mlp_norm, g->eps, ex, g->moe_act, g->hidden, g->intermediate);
        LAUNCH(L->e_down, experts_down_kernel, grid_for(g, g->hidden), k * (size_t)g->intermediate * sizeof(float), g->stream, g->moe_act, ex,
               g->x, g->hidden, g->intermediate);
        enqueue_shared_expert_step_post(g, L);
        e = cudaGetLastError();
        ok = e == cudaSuccess;
    }

    /* The guess: experts of the next layer the device lacks, copied behind
     * this layer's, from memory that has them now; one the expert stream is
     * still reading is left to be copied when it is wanted. Only the half
     * the next layer's router ranks highest are copied. A token's time goes
     * to copies, so a wrong one costs what a right one saves, and the lower
     * half is wrong too often: on OLMoE with an RTX 3070 (PCIe 4.0 x16,
     * 2026-10-01), of the copies made for each rank of the guess, the layer
     * then wanted 98% of the first two's, 90% of the third and fourth's,
     * 74% of the fifth and sixth's and 48% of the last two's. Copying the
     * first four decoded at 16.1 ms a token with the cache the device
     * allowed and 38.5 ms with 2 GiB, against 17.1 and 45.6 copying all
     * eight, 16.0 and 39.9 copying six, and 18.0 and 43.5 copying none. */
    for (size_t j = 0; ok && guess && j < (k + 1) / 2; j++) {
        uint32_t place = next_places[j];
        uint32_t gplace = place + c->place_base;
        if (c->where[place] >= 0) continue;
        vitna_expert_data_t d;
        if (c->stream) {
            if (c->p_len >= c->p_max || !vitna_expert_stream_hold_ready(c->stream, gplace, &d)) continue;
        } else {
            for (int p = 0; p < 3; p++) d.part[p] = c->parts[(size_t)place * 3 + p];
        }
        const int s = free_slot(c);
        if (s < 0) {
            if (c->stream) vitna_expert_stream_release(c->stream, &gplace, 1);
            break;
        }
        e = fill(c, s, place, &d, true);
        ok = e == cudaSuccess;
        held[n_held++] = s;
        c->prefetched++;
    }
    for (int i = 0; i < n_held; i++) c->slots[held[i]].held = false;
    if (!ok) return fail_cuda(err, err_len, "the experts could not be run on the device", e);
    return true;
}

bool vitna_cuda_moe_head(struct vitna_cuda_model* g, float* logits, char* err, size_t err_len) {
    struct vitna_cuda_model* tail = last_shard(g);
    cudaError_t e = cudaSetDevice(tail->device);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    enqueue_head(tail);
    e = cudaGetLastError();
    const size_t bytes = (size_t)tail->vocab * sizeof(float);
    if (e == cudaSuccess) e = cudaMemcpyAsync(tail->host_logits, tail->logits, bytes, cudaMemcpyDeviceToHost, tail->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(tail->stream);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
    memcpy(logits, tail->host_logits, bytes);
    return true;
}

bool vitna_cuda_moe_static_resident(const struct vitna_cuda_model* g) {
    if (!g || !g->moe) return false;
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < ns; s++) {
        const struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        if (!sh->ec.static_resident) return false;
    }
    return true;
}

bool vitna_cuda_moe_step_static(struct vitna_cuda_model* g, size_t seq, int32_t token, size_t pos, float* logits, char* err, size_t err_len) {
    if (!vitna_cuda_moe_static_resident(g)) {
        return fail(err, err_len, "static-resident MoE step requires all experts resident on the GPU");
    }
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    cudaError_t e = cudaSuccess;
    for (int si = 0; si < ns && e == cudaSuccess; si++) {
        struct vitna_cuda_model* sh = g->shards[si] ? g->shards[si] : g;
        if (si > 0) {
            e = transfer_hidden(g, si, sh->x, g->shards[si - 1]->x, (size_t)sh->hidden * sizeof(float));
            if (e != cudaSuccess) break;
        } else {
            e = cudaSetDevice(sh->device);
            if (e != cudaSuccess) break;
        }
        const cudaStream_t s = sh->stream;
        const bool use_graph = sh->kv_layers == sh->n_layers && pos + 1 <= (size_t)attention_reach(sh);
        if (use_graph) {
            if (!sh->body) {
                e = capture(sh, enqueue_moe_static_body, &sh->body);
                if (e != cudaSuccess) return fail_cuda(err, err_len, "capturing the static-resident MoE forward pass failed", e);
            }
            if (sh->holds_head && logits && !sh->head) {
                e = capture(sh, enqueue_moe_static_head, &sh->head);
                if (e != cudaSuccess) return fail_cuda(err, err_len, "capturing the static-resident MoE head failed", e);
            }
            set_row_kernel<<<1, 1, 0, s>>>(sh->rows, token, (int)pos, (int)seq);
            e = cudaGetLastError();
            if (e == cudaSuccess) e = cudaGraphLaunch(sh->body, s);
            if (e == cudaSuccess && sh->holds_head && logits) e = cudaGraphLaunch(sh->head, s);
        } else {
            set_row_kernel<<<1, 1, 0, s>>>(sh->rows, token, (int)pos, (int)seq);
            if (sh->holds_embed) {
                LAUNCH(sh->embed.dtype, embed_kernel, blocks_for((size_t)sh->hidden, THREADS), 0, s, sh->embed.w, sh->rows, sh->hidden, sh->x);
            }
            e = cudaGetLastError();
            const row_t row = { token, (int32_t)pos, (int32_t)seq };
            for (int l = 0; e == cudaSuccess && l < sh->n_layers; l++) {
                e = stage_kv(sh, l, &row, 1, true);
                if (e != cudaSuccess) break;
                enqueue_moe_static_layer(sh, l, (int)pos + 1);
                e = cudaGetLastError();
                if (e != cudaSuccess) break;
                e = stage_kv(sh, l, &row, 1, false);
            }
            if (e == cudaSuccess && sh->holds_head && logits) {
                enqueue_moe_static_head(sh);
                e = cudaGetLastError();
            }
        }
        const uint64_t step_experts = (uint64_t)sh->n_layers * (uint64_t)sh->n_used;
        sh->ec.acquired += step_experts;
        sh->ec.hits += step_experts;
    }

    if (e == cudaSuccess && logits) {
        struct vitna_cuda_model* tail = last_shard(g);
        const size_t bytes = (size_t)tail->vocab * sizeof(float);
        e = cudaSetDevice(tail->device);
        if (e == cudaSuccess) e = cudaMemcpyAsync(tail->host_logits, tail->logits, bytes, cudaMemcpyDeviceToHost, tail->stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(tail->stream);
        if (e == cudaSuccess) memcpy(logits, tail->host_logits, bytes);
    }
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
    return true;
}

const char* vitna_cuda_moe_report(const struct vitna_cuda_model* g, char* buf, size_t len) {
    if (len == 0) return buf;
    buf[0] = '\0';
    if (!g || !g->moe) return buf;
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    int total_kv = 0, total_slots = 0;
    double cache_mib = 0.0;
    bool all_static = true, all_pinned = true;
    uint64_t acquired = 0, hits = 0, in_flight = 0, misses = 0, prefetched = 0, prefetch_used = 0;
    uint64_t copies = 0, bytes_copied = 0, on_cpu = 0;
    double cpu_ms = 0.0;
    for (int s = 0; s < ns; s++) {
        const struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        const expert_cache_t* c = &sh->ec;
        total_kv += sh->kv_layers;
        total_slots += c->n_slots;
        cache_mib += c->static_resident ? (double)c->static_bytes / 1048576.0
                                        : (double)c->n_slots * (double)c->slot_bytes / 1048576.0;
        if (!c->static_resident) all_static = false;
        if (!c->pinned) all_pinned = false;
        acquired += c->acquired;
        hits += c->hits;
        in_flight += c->in_flight;
        misses += c->misses;
        prefetched += c->prefetched;
        prefetch_used += c->prefetch_used;
        copies += c->copies;
        bytes_copied += c->bytes_copied;
        on_cpu += c->on_cpu;
        cpu_ms += c->cpu_ms;
    }
    size_t lead = 0;
    if (total_kv < g->total_layers) {
        const double host = 2.0 * (double)(g->total_layers - total_kv) * g->seqs * g->ctx * g->n_kv_heads * g->head_dim * sizeof(float);
        lead = (size_t)snprintf(buf, len, "the key-value cache: %d of %d layers on the GPU, %d in page-locked host memory (%.0f MiB). ", total_kv,
                              g->total_layers, g->total_layers - total_kv, host / 1048576.0);
        if (lead >= len) return buf;
    }
    const char* residency = all_static ? "static-resident" : (all_pinned ? "page-locked" : "pageable");
    snprintf(buf + lead, len - lead,
             "experts on the GPU: %d slots, %.0f MiB, copied from %s, %s. %llu acquired: %llu already on the GPU, %llu still being copied "
             "for a guess, %llu copied when asked for. %llu copied for a guess, %llu of those used. %.1f MiB copied in %llu copies",
             total_slots, cache_mib, g->ec.stream ? "the expert cache in memory" : "the mapped checkpoint",
             residency, (unsigned long long)acquired, (unsigned long long)hits,
             (unsigned long long)in_flight, (unsigned long long)misses, (unsigned long long)prefetched,
             (unsigned long long)prefetch_used, (double)bytes_copied / 1048576.0, (unsigned long long)copies);
    if (g->cpu) {
        const size_t at = strlen(buf);
        snprintf(buf + at, len - at,
                 ". In steps, %llu of those the GPU lacked ran on the CPU, on %zu threads, in %.0f ms; lately a GiB of experts cost the "
                 "CPU %.0f ms and a copy %.0f ms",
                 (unsigned long long)on_cpu, vitna_pool_threads(g->cpu), cpu_ms, g->ec.cpu_ms_b * 1073741824.0, g->ec.copy_ms_b * 1073741824.0);
    }
    return buf;
}

static bool enable_cpu_experts_one(struct vitna_cuda_model* g, size_t threads, char* err, size_t err_len) {
    if (!g->moe) return fail(err, err_len, "this model has no experts to run on the CPU");
    if (g->cpu) return fail(err, err_len, "the CPU runs experts already");
    if (threads == 0) return fail(err, err_len, "the CPU needs a thread or more to run experts on");
    cudaError_t e = cudaSetDevice(g->device);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    const size_t H = (size_t)g->hidden, I = (size_t)g->intermediate, K = (size_t)g->n_used;
    e = cudaMalloc((void**)&g->moe_xs, H * sizeof(float));
    if (e == cudaSuccess) e = cudaMalloc((void**)&g->moe_y, K * H * sizeof(float));
    if (e == cudaSuccess) e = cudaMallocHost((void**)&g->host_xs, H * sizeof(float));
    if (e == cudaSuccess) e = cudaMallocHost((void**)&g->host_y, K * H * sizeof(float));
    if (e == cudaSuccess && !g->ec.copy_t0) e = cudaEventCreate(&g->ec.copy_t0);
    if (e == cudaSuccess && !g->ec.copy_t1) e = cudaEventCreate(&g->ec.copy_t1);
    if (e == cudaSuccess) {
        g->cpu_act = (float*)malloc(K * 2 * I * sizeof(float));
        g->cpu_scratch = (float*)malloc(threads * vitna_warp_scratch_floats(H, I) * sizeof(float));
        if (g->cpu_act && g->cpu_scratch) g->cpu = vitna_pool_create(threads);
    }
    if (g->cpu) return true;
    if (g->moe_xs) cudaFree(g->moe_xs);
    if (g->moe_y) cudaFree(g->moe_y);
    if (g->host_xs) cudaFreeHost(g->host_xs);
    if (g->host_y) cudaFreeHost(g->host_y);
    free(g->cpu_act);
    free(g->cpu_scratch);
    g->moe_xs = g->moe_y = g->host_xs = g->host_y = g->cpu_act = g->cpu_scratch = NULL;
    if (e != cudaSuccess) {
        cudaGetLastError();
        return fail_cuda(err, err_len, "cannot set the CPU up to run experts", e);
    }
    return fail(err, err_len, "cannot start %zu threads to run experts on", threads);
}

bool vitna_cuda_cpu_experts(struct vitna_cuda_model* g, size_t threads, char* err, size_t err_len) {
    const int ns = g->n_shards > 0 ? g->n_shards : 1;
    for (int s = 0; s < ns; s++) {
        struct vitna_cuda_model* sh = g->shards[s] ? g->shards[s] : g;
        if (!enable_cpu_experts_one(sh, threads, err, err_len)) return false;
    }
    return true;
}

/* --- A mixture's rows, layer by layer --- */

size_t vitna_cuda_moe_rows_max(const struct vitna_cuda_model* g) {
    return g && g->moe ? MOE_ROWS : 0;
}

/* Layer l's attention for the pass's n rows, as enqueue_attention runs one,
 * with the multi-row kernels, each row's arithmetic its step's. */
/* Whether a pass of n rows runs --precision fast's tiled products: a long
 * enough pass, of a model whose keys are QK-normed, since the fast path hands
 * the keys to the same kernel the exact one does (every mixture the engine
 * runs is). */
static bool rows_fast(const struct vitna_cuda_model* g, int n) {
    return g->fast && n >= g->fast_rows && g->layers[0].q_norm;
}

static void enqueue_rows_attention(const struct vitna_cuda_model* g, int l, int n) {
    const cudaStream_t s = g->stream;
    const int H = g->hidden, hd = g->head_dim, half = hd / 2;
    const int q_dim = g->n_heads * hd, kv_dim = g->n_kv_heads * hd;
    const int group = g->n_heads / g->n_kv_heads;
    const int G = g->rows_g;
    const size_t seq_stride = (size_t)g->ctx * kv_dim;
    const dlayer_t* L = &g->layers[l];
    float *kc, *vc;
    layer_cache(g, l, &kc, &vc);
    const row_t* hr = g->h_rows;
    const int reach = attention_reach(g);
    const bool fast = rows_fast(g, n);
    /* The exact path writes attention's output in split_at's layout, which
     * matvec_add_multi_kernel reads; the fast path's gemm reads it plain. */
    const int split = fast ? 0 : 1;

    if (fast) {
        /* The same values the exact path hands on, each a sum in another
         * order: queries and keys as projected, for the QK-norm and rotation
         * after, and the values into the cache. */
        rmsnorm_rows_kernel<<<n, THREADS, 0, s>>>(g->r_x, L->attn_norm, g->r_xn, H, g->eps);
        tc_gemm(g, g->r_xn, H, &L->q, g->r_q, q_dim, n, q_dim, H, 0);
        tc_gemm(g, g->r_xn, H, &L->k, g->r_kraw, kv_dim, n, kv_dim, H, 0);
        tc_gemm(g, g->r_xn, H, &L->v, g->r_vraw, kv_dim, n, kv_dim, H, 0);
        scatter_v_rows_kernel<<<dim3(blocks_for((size_t)kv_dim, THREADS), n), THREADS, 0, s>>>(g->r_vraw, vc, g->r_rows, seq_stride, kv_dim);
    } else {
        LAUNCH_QKV(L->q.dtype, L->v.dtype, attn_in_multi_kernel,
                   dim3(grid_for(g, (g->n_heads + g->n_kv_heads) * half + kv_dim / 2), blocks_for((size_t)n, (size_t)G)),
                   (size_t)G * H * sizeof(float), s, g->r_x, L->attn_norm, g->eps, L->q.w, L->k.w, L->v.w, g->r_q, kc, vc, g->cos_t, g->sin_t,
                   g->r_rows, seq_stride, H, g->n_heads, g->n_kv_heads, hd, G, n, L->q_norm ? g->r_kraw : (float*)NULL);
    }
    if (L->q_norm) enqueue_qk_norm(g, s, L, g->r_q, g->r_kraw, kc, g->r_rows, seq_stride, n);
    /* --precision fast: a pass that is one run, rows of one sequence one
     * position apart, as a prompt's chunk is, takes the tensor cores' attention whole. */
    bool one_run = fast && g->tc_att;
    for (int i = 1; one_run && i < n; i++) one_run = hr[i].seq == hr[0].seq && hr[i].pos == hr[i - 1].pos + 1;
    if (one_run) launch_tc_attention_rows(g, n, hr[0].seq, hr[0].pos, g->r_q, kc, vc, g->r_att);
    /* Attention keeps its slices for MULTI_MAX rows, so the rows go that
     * many at a time; a row past reach leaves at once, and a group of only
     * such rows is not launched. */
    for (int r0 = 0; !one_run && r0 < n; r0 += MULTI_MAX) {
        const int t = n - r0 < MULTI_MAX ? n - r0 : MULTI_MAX;
        bool any = false;
        for (int i = r0; i < r0 + t; i++) any = any || hr[i].pos + 1 <= reach;
        if (!any) continue;
        attention_kernel<<<dim3(t, g->n_kv_heads, ATTENTION_SPLITS), THREADS, attention_shared(g), s>>>(
            g->r_q + (size_t)r0 * q_dim, kc, vc, g->r_att + (size_t)r0 * q_dim, g->part_m, g->part_l, g->part_o, g->done, g->r_rows + r0,
            seq_stride, hd, kv_dim, group, g->scale, split, reach);
    }
    /* The rows past reach, a long context's, by runs: rows of one sequence,
     * one position apart. A run of long_run rows or more shares the cache's
     * tiles (attention_long_rows_kernel); others go MULTI_MAX at a time, each
     * as its step would. */
    for (int i = 0; !one_run && i < n;) {
        if (hr[i].pos + 1 <= reach) {
            i++;
            continue;
        }
        int j = i + 1;
        while (j < n && hr[j].seq == hr[i].seq && hr[j].pos == hr[j - 1].pos + 1) j++;
        if (g->long_rows && j - i >= g->long_run) {
            launch_attention_long_rows(g, j - i, hr[i].seq, hr[i].pos, g->r_q + (size_t)i * q_dim, kc, vc, g->r_att + (size_t)i * q_dim, split);
        } else {
            for (int a = i; a < j; a += MULTI_MAX) {
                const int t = j - a < MULTI_MAX ? j - a : MULTI_MAX;
                int n_max = 0;
                for (int b = a; b < a + t; b++) n_max = hr[b].pos + 1 > n_max ? hr[b].pos + 1 : n_max;
                launch_attention_long(g, t, n_max, g->r_q + (size_t)a * q_dim, kc, vc, g->r_att + (size_t)a * q_dim, g->r_rows + a, split);
            }
        }
        i = j;
    }
    if (fast) {
        tc_gemm(g, g->r_att, q_dim, &L->o, g->r_x, H, n, H, q_dim, 1);
    } else {
        LAUNCH(L->o.dtype, matvec_add_multi_kernel, dim3(grid_for(g, H), blocks_for((size_t)n, MULTI_MAX)), 0, s, L->o.w, g->r_att, g->r_x, H,
               q_dim, MULTI_MAX, n);
    }
}

bool vitna_cuda_moe_rows_route(struct vitna_cuda_model* g, const vitna_cuda_row_t* rows, size_t n, size_t layer, float* logits, float* next,
                               char* err, size_t err_len) {
    if (!g->moe || n < 1 || n > MOE_ROWS || layer >= (size_t)g->total_layers || (next && layer + 1 >= (size_t)g->total_layers)) {
        return fail(err, err_len, "%zu rows at layer %zu of this model cannot be routed", n, layer);
    }
    if (layer > 0 && n != (size_t)g->r_n) return fail(err, err_len, "a pass's rows changed between its layers");
    const int si = shard_index_for_layer(g, layer);
    if (si < 0) return fail(err, err_len, "layer %zu is not mapped to a GPU shard", layer);
    struct vitna_cuda_model* sh = g->shards[si] ? g->shards[si] : g;
    const int l = (int)layer - sh->layer_begin;
    const int H = sh->hidden, E = sh->n_experts, G = sh->rows_g, nn = (int)n;
    cudaError_t e = cudaSuccess;
    if (l == 0 && si > 0) {
        e = transfer_hidden(g, si, sh->r_x, g->shards[si - 1]->r_x, n * (size_t)H * sizeof(float));
        if (e != cudaSuccess) return fail_cuda(err, err_len, "transferring row hidden states between GPUs failed", e);
    } else {
        e = cudaSetDevice(sh->device);
        if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    }
    const cudaStream_t s = sh->stream;
    if (layer == 0) g->r_n = nn;
    if (l == 0) {
        sh->r_n = nn;
        const row_t* src_rows = (si == 0) ? rows : g->h_rows;
        memcpy(sh->h_rows, src_rows, n * sizeof(row_t));
        e = cudaMemcpyAsync(sh->r_rows, src_rows, n * sizeof(row_t), cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return fail_cuda(err, err_len, "the rows could not be given to the device", e);
        if (sh->holds_embed) {
            LAUNCH(sh->embed.dtype, embed_multi_kernel, dim3(blocks_for((size_t)H, THREADS), nn), 0, s, sh->embed.w, sh->r_rows, H, sh->r_x);
        }
    }
    e = stage_kv(sh, l, sh->h_rows, nn, true);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the key-value cache could not be copied to the device", e);
    enqueue_rows_attention(sh, l, nn);
    e = stage_kv(sh, l, sh->h_rows, nn, false);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the key-value cache could not be copied back from the device", e);
    const dlayer_t* L = &sh->layers[l];
    const bool local_next = next != NULL && (l + 1 < sh->n_layers) && sh->layers[l + 1].is_moe;
    const dlayer_t* N = local_next ? &sh->layers[l + 1] : L;
    const size_t norm_shared = (size_t)G * H * sizeof(float);
    norm_rows_kernel<<<blocks_for(n, (size_t)G), THREADS, norm_shared, s>>>(sh->r_x, L->mlp_norm, sh->eps, sh->r_xn, H, G, nn);
    if (!L->is_moe) {
        enqueue_dense_mlp_rows(sh, L, nn, false);
        const size_t bytes = n * (size_t)E * sizeof(float);
        if (local_next) {
            norm_rows_kernel<<<blocks_for(n, (size_t)G), THREADS, norm_shared, s>>>(sh->r_x, N->mlp_norm, sh->eps, sh->r_xn, H, G, nn);
            LAUNCH(N->router.dtype, router_rows_kernel, dim3(blocks_for((size_t)E, WARPS), blocks_for(n, MULTI_MAX), 1), 0, s, sh->r_xn,
                   sh->r_xn, N->router.w, N->router.w, sh->r_router, H, E, nn, MOE_ROWS);
            e = cudaGetLastError();
            if (e == cudaSuccess) e = cudaMemcpyAsync(sh->h_rrouter, sh->r_router, bytes, cudaMemcpyDeviceToHost, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
            memcpy(next, sh->h_rrouter, bytes);
        } else {
            e = cudaGetLastError();
            if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
            if (next) memset(next, 0, bytes);
        }
        return true;
    }
    if (local_next) norm_rows_kernel<<<blocks_for(n, (size_t)G), THREADS, norm_shared, s>>>(sh->r_x, N->mlp_norm, sh->eps, sh->r_xn2, H, G, nn);
    LAUNCH(L->router.dtype, router_rows_kernel, dim3(blocks_for((size_t)E, WARPS), blocks_for(n, MULTI_MAX), local_next ? 2 : 1), 0, s, sh->r_xn,
           sh->r_xn2, L->router.w, N->router.w, sh->r_router, H, E, nn, MOE_ROWS);
    e = cudaGetLastError();
    const size_t bytes = n * (size_t)E * sizeof(float);
    const size_t half = (size_t)MOE_ROWS * E;
    if (e == cudaSuccess) e = cudaMemcpyAsync(sh->h_rrouter, sh->r_router, bytes, cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess && local_next) e = cudaMemcpyAsync(sh->h_rrouter + half, sh->r_router + half, bytes, cudaMemcpyDeviceToHost, s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
    if (logits) memcpy(logits, sh->h_rrouter, bytes);
    if (local_next) memcpy(next, sh->h_rrouter + half, bytes);
    else if (next) memset(next, 0, bytes);
    return true;
}

bool vitna_cuda_moe_rows_experts(struct vitna_cuda_model* root, size_t global_layer, size_t n, const int32_t* ids, const float* weights, size_t k,
                                 const int32_t* guess, char* err, size_t err_len) {
    if (!root->moe || n < 1 || n != (size_t)root->r_n || global_layer >= (size_t)root->total_layers || k < 1 || k > (size_t)root->n_used ||
        (guess && global_layer + 1 >= (size_t)root->total_layers)) {
        return fail(err, err_len, "%zu rows' experts at layer %zu cannot be run", n, global_layer);
    }
    const int si = shard_index_for_layer(root, global_layer);
    if (si < 0) return fail(err, err_len, "layer %zu is not mapped to a GPU shard", global_layer);
    struct vitna_cuda_model* g = root->shards[si] ? root->shards[si] : root;
    const size_t layer = global_layer - (size_t)g->layer_begin;
    if (guess && (layer + 1 >= (size_t)g->n_layers || !g->layers[layer + 1].is_moe)) guess = NULL;
    expert_cache_t* c = &g->ec;
    const size_t E = (size_t)g->n_experts;
    cudaError_t e = cudaSetDevice(g->device);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    const cudaStream_t s = g->stream;
    const int H = g->hidden, I = g->intermediate;
    const bool fast = rows_fast(g, (int)n);
    if (c->stream) settle(c);

    /* Each expert's rows, in order of row, expert after expert in order of
     * expert, with each row's weight for it. */
    memset(g->e_count, 0, E * sizeof(int32_t));
    for (size_t i = 0; i < n * k; i++) g->e_count[ids[i]]++;
    int32_t at = 0;
    for (size_t x = 0; x < E; x++) {
        g->e_at[x] = at;
        g->e_fill[x] = at;
        at += g->e_count[x];
    }
    for (size_t t = 0; t < n; t++) {
        for (size_t j = 0; j < k; j++) {
            const int32_t x = ids[t * k + j];
            if (fast) g->h_slots[t * k + j] = g->e_fill[x];
            g->h_idx[g->e_fill[x]] = (int32_t)t;
            g->h_w[g->e_fill[x]++] = weights[t * k + j];
        }
        if (fast) {
            /* In order of place, which is the order of expert. */
            int32_t* p = g->h_slots + t * k;
            for (size_t a = 1; a < k; a++) {
                const int32_t v = p[a];
                size_t b = a;
                for (; b > 0 && p[b - 1] > v; b--) p[b] = p[b - 1];
                p[b] = v;
            }
        }
    }
    e = cudaMemcpyAsync(g->r_idx, g->h_idx, n * k * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess && fast) e = cudaMemcpyAsync(g->r_slots, g->h_slots, n * k * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess) e = cudaMemcpyAsync(g->r_w, g->h_w, n * k * sizeof(float), cudaMemcpyHostToDevice, s);
    if (e == cudaSuccess) e = cudaMemsetAsync(g->r_proj, 0, n * (size_t)H * sizeof(float), s);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "the rows' experts could not be given to the device", e);

    /* The experts wanted, in order of expert, each counted once for each row
     * that wants it, as steps would count it. */
    size_t n_want = 0;
    if (c->static_resident) {
        for (size_t x = 0; x < E; x++) {
            if (!g->e_count[x]) continue;
            g->e_list[n_want++] = (int32_t)x;
        }
        c->acquired += (uint64_t)(n * k);
        c->hits += (uint64_t)(n * k);
        const dlayer_t* L = &g->layers[layer];
        const unsigned char* lbase = c->layer_base[layer];
        const size_t stride = c->layer_stride[layer];
        const size_t* part = c->part_off + 3 * layer;
        if (fast) {
            for (size_t b0 = 0; b0 < n_want; b0 += TC_JOBS) {
                const size_t b1 = b0 + TC_JOBS < n_want ? b0 + TC_JOBS : n_want;
                tc_jobs_t gu, dn;
                int most = 0;
                for (size_t i = b0; i < b1; i++) {
                    const int32_t x = g->e_list[i];
                    const unsigned char* base = lbase + (size_t)x * stride;
                    const size_t j = i - b0;
                    gu.w[j] = base + part[0];
                    gu.w2[j] = base + part[1];
                    dn.w[j] = base + part[2];
                    dn.w2[j] = nullptr;
                    gu.off[j] = dn.off[j] = g->e_at[x];
                    gu.cnt[j] = dn.cnt[j] = g->e_count[x];
                    if (g->e_count[x] > most) most = g->e_count[x];
                }
                const unsigned int nj = (unsigned int)(b1 - b0), mt = blocks_for((size_t)most, TC_BM);
                LAUNCH(L->e_gu, tc_experts_gu_kernel, dim3(blocks_for((size_t)I, TC_BN), mt, nj), 0, s, g->r_xn, g->r_idx, gu, g->r_tact, H, I);
                LAUNCH(L->e_down, tc_experts_down_kernel, dim3(blocks_for((size_t)H, TC_BN), mt, nj), 0, s, g->r_tact, dn, g->r_tout, H, I);
            }
            experts_reduce_kernel<<<dim3(blocks_for((size_t)H, THREADS), (unsigned int)n), THREADS, 0, s>>>(g->r_tout, g->r_w, g->r_slots, (int)k,
                                                                                                           g->r_x, H);
        } else {
            for (size_t i = 0; i < n_want; i++) {
                const int32_t x = g->e_list[i];
                const unsigned char* base = lbase + (size_t)x * stride;
                const int cnt = g->e_count[x], off = g->e_at[x];
                gather_rows_kernel<<<dim3(blocks_for((size_t)H / 4, THREADS), cnt), THREADS, 0, s>>>(g->r_xn, g->r_idx + off, H, g->r_xg);
                LAUNCH(L->e_gu, experts_in_rows_kernel, dim3(grid_for(g, I / 2), blocks_for((size_t)cnt, MULTI_MAX)), 0, s, g->r_xg, base + part[0],
                       base + part[1], g->r_act, H, I, cnt);
                LAUNCH(L->e_down, experts_down_rows_kernel, dim3(grid_for(g, H), blocks_for((size_t)cnt, MULTI_MAX)), 0, s, g->r_act,
                       base + part[2], g->r_idx + off, g->r_w + off, g->r_proj, H, I, cnt);
            }
            add_rows_kernel<<<blocks_for(n * (size_t)H, THREADS), THREADS, 0, s>>>(g->r_x, g->r_proj, n * (size_t)H);
        }
        if (L->has_shared_expert) enqueue_dense_mlp_rows(g, L, (int)n, true);
        e = cudaGetLastError();
        if (e != cudaSuccess) return fail_cuda(err, err_len, "the rows' experts could not be run on the device", e);
        return true;
    }

    for (size_t x = 0; x < E; x++) {
        if (!g->e_count[x]) continue;
        g->e_list[n_want++] = (int32_t)x;
        c->uses[layer * E + x] += (uint32_t)g->e_count[x];
        const uint64_t before = c->acquired;
        c->acquired += (uint64_t)g->e_count[x];
        if (before / 65536 != c->acquired / 65536) {
            for (size_t p = 0; p < c->n_places; p++) c->uses[p] /= 2;
        }
    }

    /* The experts in waves the cache can hold, in order of expert. A wave
     * holds its experts' slots, those the device lacks copied in n_used at a
     * time, then runs them; before the next wave can give a slot up, the
     * device finishes the wave. The last wave's slots stay held through the
     * guess, whose copies run while its kernels may still be reading them. */
    const size_t W = (size_t)(c->n_slots - g->n_used); /* at least n_used: the cache holds twice that */
    bool ok = true;
    int n_held = 0;
    for (size_t w0 = 0; ok && w0 < n_want; w0 += W) {
        const size_t w1 = w0 + W < n_want ? w0 + W : n_want;
        if (w0 > 0) {
            e = cudaStreamSynchronize(s);
            ok = e == cudaSuccess;
            for (int i = 0; i < n_held; i++) c->slots[c->held_list[i]].held = false;
            n_held = 0;
        }
        uint32_t batch[EXPERTS_MAX];
        int32_t batch_x[EXPERTS_MAX];
        size_t n_batch = 0;
        for (size_t i = w0; ok && i <= w1; i++) {
            if (i < w1) {
                const int32_t x = g->e_list[i];
                const uint32_t place = (uint32_t)(layer * E + (size_t)x);
                const int sl = c->where[place];
                if (sl >= 0) {
                    eslot_t* xs = &c->slots[sl];
                    xs->held = true;
                    c->held_list[n_held++] = sl;
                    xs->last_use = ++c->clock;
                    if (xs->filling) {
                        const cudaError_t q = cudaEventQuery(xs->filled);
                        if (q == cudaSuccess) xs->filling = false;
                        else if (q == cudaErrorNotReady) cudaGetLastError();
                    }
                    if (xs->filling) c->in_flight += (uint64_t)g->e_count[x];
                    else c->hits += (uint64_t)g->e_count[x];
                    if (xs->guessed) {
                        c->prefetch_used++;
                        xs->guessed = false;
                    }
                    g->e_slot[x] = sl;
                    continue;
                }
                /* Copied once for all its rows: the first row's copy, the others' a hit. */
                c->misses++;
                c->hits += (uint64_t)g->e_count[x] - 1;
                batch[n_batch] = place;
                batch_x[n_batch++] = x;
                if (n_batch < (size_t)g->n_used) continue;
            }
            if (n_batch == 0) continue;
            vitna_expert_data_t data[EXPERTS_MAX];
            uint32_t g_batch[EXPERTS_MAX];
            for (size_t j = 0; j < n_batch; j++) g_batch[j] = batch[j] + c->place_base;
            if (c->stream) {
                e = drain(c, c->p_max);
                ok = e == cudaSuccess;
                if (ok) {
                    vitna_expert_stream_hold(c->stream, g_batch, n_batch);
                    if (!vitna_expert_stream_wait(c->stream, g_batch, n_batch, data)) {
                        for (int h = 0; h < n_held; h++) c->slots[c->held_list[h]].held = false;
                        return fail(err, err_len, "reading an expert from the drive failed");
                    }
                }
            } else {
                for (size_t j = 0; j < n_batch; j++) {
                    for (int p = 0; p < 3; p++) data[j].part[p] = c->parts[(size_t)batch[j] * 3 + p];
                }
            }
            for (size_t j = 0; ok && j < n_batch; j++) {
                /* At most W slots are held, and there are n_used more. */
                const int sl = free_slot(c);
                e = fill(c, sl, batch[j], &data[j], false);
                ok = e == cudaSuccess;
                c->held_list[n_held++] = sl;
                g->e_slot[batch_x[j]] = sl;
                if (!ok && c->stream) vitna_expert_stream_release(c->stream, g_batch + j + 1, n_batch - j - 1);
            }
            n_batch = 0;
        }
        /* --precision fast: the wave's experts TC_JOBS to a launch, after the
         * copies into their slots; gate and up, then down. */
        for (size_t b0 = w0; fast && ok && b0 < w1; b0 += TC_JOBS) {
            const size_t b1 = b0 + TC_JOBS < w1 ? b0 + TC_JOBS : w1;
            const dlayer_t* L = &g->layers[layer];
            const size_t* part = c->part_off + 3 * layer;
            tc_jobs_t gu, dn;
            int most = 0;
            for (size_t i = b0; ok && i < b1; i++) {
                const int32_t x = g->e_list[i];
                const eslot_t* xs = &c->slots[g->e_slot[x]];
                if (xs->filling) {
                    e = cudaStreamWaitEvent(s, xs->filled, 0);
                    ok = e == cudaSuccess;
                }
                const unsigned char* base = c->mem + (size_t)g->e_slot[x] * c->slot_bytes;
                const size_t j = i - b0;
                gu.w[j] = base + part[0];
                gu.w2[j] = base + part[1];
                dn.w[j] = base + part[2];
                dn.w2[j] = nullptr;
                gu.off[j] = dn.off[j] = g->e_at[x];
                gu.cnt[j] = dn.cnt[j] = g->e_count[x];
                if (g->e_count[x] > most) most = g->e_count[x];
            }
            if (!ok) break;
            const unsigned int nj = (unsigned int)(b1 - b0), mt = blocks_for((size_t)most, TC_BM);
            LAUNCH(L->e_gu, tc_experts_gu_kernel, dim3(blocks_for((size_t)I, TC_BN), mt, nj), 0, s, g->r_xn, g->r_idx, gu, g->r_tact, H, I);
            LAUNCH(L->e_down, tc_experts_down_kernel, dim3(blocks_for((size_t)H, TC_BN), mt, nj), 0, s, g->r_tact, dn, g->r_tout, H, I);
        }
        /* The wave's kernels, in order of expert, each after the copy into its slot. */
        for (size_t i = w0; !fast && ok && i < w1; i++) {
            const int32_t x = g->e_list[i];
            const eslot_t* xs = &c->slots[g->e_slot[x]];
            if (xs->filling) {
                e = cudaStreamWaitEvent(s, xs->filled, 0);
                ok = e == cudaSuccess;
                if (!ok) break;
            }
            const unsigned char* base = c->mem + (size_t)g->e_slot[x] * c->slot_bytes;
            const size_t* part = c->part_off + 3 * layer;
            const dlayer_t* L = &g->layers[layer];
            const int cnt = g->e_count[x], off = g->e_at[x];
            gather_rows_kernel<<<dim3(blocks_for((size_t)H / 4, THREADS), cnt), THREADS, 0, s>>>(g->r_xn, g->r_idx + off, H, g->r_xg);
            LAUNCH(L->e_gu, experts_in_rows_kernel, dim3(grid_for(g, I / 2), blocks_for((size_t)cnt, MULTI_MAX)), 0, s, g->r_xg, base + part[0],
                   base + part[1], g->r_act, H, I, cnt);
            LAUNCH(L->e_down, experts_down_rows_kernel, dim3(grid_for(g, H), blocks_for((size_t)cnt, MULTI_MAX)), 0, s, g->r_act,
                   base + part[2], g->r_idx + off, g->r_w + off, g->r_proj, H, I, cnt);
        }
        if (ok) {
            e = cudaGetLastError();
            ok = e == cudaSuccess;
        }
    }
    if (ok && fast) {
        experts_reduce_kernel<<<dim3(blocks_for((size_t)H, THREADS), (unsigned int)n), THREADS, 0, s>>>(g->r_tout, g->r_w, g->r_slots, (int)k,
                                                                                                       g->r_x, H);
        e = cudaGetLastError();
        ok = e == cudaSuccess;
    } else if (ok) {
        add_rows_kernel<<<blocks_for(n * (size_t)H, THREADS), THREADS, 0, s>>>(g->r_x, g->r_proj, n * (size_t)H);
        e = cudaGetLastError();
        ok = e == cudaSuccess;
    }
    if (ok && g->layers[layer].has_shared_expert) {
        enqueue_dense_mlp_rows(g, &g->layers[layer], (int)n, true);
        e = cudaGetLastError();
        ok = e == cudaSuccess;
    }

    /* The guess: of each row's guess at the next layer, the half the router
     * ranks highest, copied behind, as for a step; and every guessed expert
     * the device lacks, read from the drive where the expert stream lacks it. */
    if (ok && guess) {
        memset(g->e_mark, 0, E);
        size_t n_lacking = 0;
        for (size_t t = 0; t < n; t++) {
            for (size_t j = 0; j < k; j++) {
                const int32_t x = guess[t * k + j];
                if (g->e_mark[x]) continue;
                g->e_mark[x] = 1;
                const uint32_t place = (uint32_t)((layer + 1) * E + (size_t)x);
                if (c->where[place] < 0) g->e_list[n_lacking++] = (int32_t)(place + c->place_base);
            }
        }
        if (c->stream && n_lacking) vitna_expert_stream_prefetch(c->stream, (const uint32_t*)g->e_list, n_lacking);
        memset(g->e_mark, 0, E);
        bool room = true;
        for (size_t t = 0; ok && room && t < n; t++) {
            for (size_t j = 0; ok && j < (k + 1) / 2; j++) {
                const int32_t x = guess[t * k + j];
                if (g->e_mark[x]) continue;
                g->e_mark[x] = 1;
                uint32_t place = (uint32_t)((layer + 1) * E + (size_t)x);
                uint32_t gplace = place + c->place_base;
                if (c->where[place] >= 0) continue;
                vitna_expert_data_t d;
                if (c->stream) {
                    if (c->p_len >= c->p_max || !vitna_expert_stream_hold_ready(c->stream, gplace, &d)) continue;
                } else {
                    for (int p = 0; p < 3; p++) d.part[p] = c->parts[(size_t)place * 3 + p];
                }
                const int sl = free_slot(c);
                if (sl < 0) {
                    if (c->stream) vitna_expert_stream_release(c->stream, &gplace, 1);
                    room = false;
                    break;
                }
                e = fill(c, sl, place, &d, true);
                ok = e == cudaSuccess;
                c->held_list[n_held++] = sl;
                c->prefetched++;
            }
        }
    }
    for (int i = 0; i < n_held; i++) c->slots[c->held_list[i]].held = false;
    if (!ok) return fail_cuda(err, err_len, "the rows' experts could not be run on the device", e);
    return true;
}

bool vitna_cuda_moe_rows_head(struct vitna_cuda_model* g, size_t n, float* const* logits, char* err, size_t err_len) {
    if (!g->moe || n < 1 || n != (size_t)g->r_n) return fail(err, err_len, "the head of %zu rows cannot be run", n);
    size_t first = 0;
    while (first < n && !logits[first]) first++;
    if (first == n) return true;
    struct vitna_cuda_model* tail = last_shard(g);
    cudaError_t e = cudaSetDevice(tail->device);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot use the CUDA device", e);
    const int H = tail->hidden, V = tail->vocab, G = tail->rows_g;
    for (size_t r0 = first; r0 < n; r0 += LOGIT_ROWS) {
        const size_t m = n - r0 < LOGIT_ROWS ? n - r0 : LOGIT_ROWS;
        LAUNCH(tail->lm_head.dtype, head_multi_kernel, dim3(grid_for(tail, V), blocks_for(m, (size_t)G)), (size_t)G * H * sizeof(float), tail->stream,
               tail->r_x + r0 * H, tail->final_norm, tail->eps, tail->lm_head.w, tail->r_logits, H, V, G, (int)m);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaMemcpyAsync(tail->h_rlogits, tail->r_logits, m * (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, tail->stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(tail->stream);
        if (e != cudaSuccess) return fail_cuda(err, err_len, "the forward pass failed on the device", e);
        for (size_t i = 0; i < m; i++) {
            if (logits[r0 + i]) memcpy(logits[r0 + i], tail->h_rlogits + i * (size_t)V, (size_t)V * sizeof(float));
        }
    }
    return true;
}

/* --- Widening a matrix, for checking (vitna_cuda_widen) --- */

/* Every row of a matrix widened into out, a block a row, as one of the
 * kernels above reads it: how 0 a chunk of eight at a time (load8, the
 * projections), 1 four at a time (load4, gemm_kernel), 2 one at a time
 * (widen_at, the embedding). */
template <vitna_dtype_t DT>
__global__ void widen_rows_kernel(const void* __restrict__ w, int cols, int how, float* __restrict__ out) {
    const void* row = row_at<DT>(w, blockIdx.x, cols);
    float* o = out + (size_t)blockIdx.x * cols;
    if (how == 0) {
        for (int c = threadIdx.x; c < cols / 8; c += THREADS) {
            float v[8];
            load8<DT>(row, c, v);
#pragma unroll
            for (int i = 0; i < 8; i++) o[8 * c + i] = v[i];
        }
    } else if (how == 1) {
        for (int c = threadIdx.x; c < cols / 4; c += THREADS) {
            float v[4];
            load4<DT>(row, 4 * c, v);
#pragma unroll
            for (int i = 0; i < 4; i++) o[4 * c + i] = v[i];
        }
    } else {
        for (int i = threadIdx.x; i < cols; i += THREADS) o[i] = widen_at<DT>(row, i);
    }
}

bool vitna_cuda_widen(const vitna_matrix_t* m, float* out, char* err, size_t err_len) {
    /* Kept between calls: a model's thousands of experts are widened one after another. */
    static void* d_w = NULL;
    static float* d_out = NULL;
    static size_t w_cap = 0, out_cap = 0;
    static float* again = NULL;
    static size_t again_cap = 0;

    if (!known_dtype(m->dtype) || m->cols % 8 != 0) {
        return fail(err, err_len, "a matrix in %s, %zu wide, is not one the GPU's kernels read", vitna_dtype_name(m->dtype), m->cols);
    }
    if (m->rows > (size_t)INT_MAX || m->cols > (size_t)INT_MAX) return fail(err, err_len, "the matrix is too large");
    const size_t bytes = matrix_bytes(m);
    const size_t n = m->rows * m->cols;
    cudaError_t e = cudaSuccess;
    if (bytes > w_cap) {
        if (d_w) cudaFree(d_w);
        e = cudaMalloc(&d_w, bytes);
        w_cap = e == cudaSuccess ? bytes : 0;
    }
    if (e == cudaSuccess && n * sizeof(float) > out_cap) {
        if (d_out) cudaFree(d_out);
        e = cudaMalloc((void**)&d_out, n * sizeof(float));
        out_cap = e == cudaSuccess ? n * sizeof(float) : 0;
    }
    if (e != cudaSuccess) return fail_cuda(err, err_len, "cannot allocate device memory to widen a matrix", e);
    if (n > again_cap) {
        free(again);
        again = (float*)malloc(n * sizeof(float));
        again_cap = again ? n : 0;
        if (!again) return fail(err, err_len, "out of memory");
    }
    e = cudaMemcpy(d_w, m->data, bytes, cudaMemcpyHostToDevice);
    for (int how = 0; e == cudaSuccess && how < 3; how++) {
        /* Bits no widening gives, so a weight left unwritten cannot pass. */
        e = cudaMemset(d_out, 0xff, n * sizeof(float));
        if (e == cudaSuccess) {
            LAUNCH(m->dtype, widen_rows_kernel, (unsigned int)m->rows, 0, 0, d_w, (int)m->cols, how, d_out);
            e = cudaGetLastError();
        }
        if (e == cudaSuccess) e = cudaMemcpy(how == 0 ? out : again, d_out, n * sizeof(float), cudaMemcpyDeviceToHost);
        if (e == cudaSuccess && how > 0 && memcmp(out, again, n * sizeof(float)) != 0) {
            static const char* ways[] = { "eight", "four", "one" };
            return fail(err, err_len, "the GPU widens a matrix in %s differently %s at a time than eight at a time", vitna_dtype_name(m->dtype),
                        ways[how]);
        }
    }
    if (e != cudaSuccess) return fail_cuda(err, err_len, "widening a matrix on the device failed", e);
    return true;
}

bool vitna_cuda_expert_check(const vitna_matrix_t* gate, const vitna_matrix_t* up, const vitna_matrix_t* down, const float* norm_w,
                             const float* x, float eps, float* xs, float* act, float* y, char* err, size_t err_len) {
    const int H = (int)gate->cols, I = (int)gate->rows;
    if (!known_dtype(gate->dtype) || up->dtype != gate->dtype || !known_dtype(down->dtype) || up->rows != gate->rows || up->cols != gate->cols ||
        down->rows != gate->cols || down->cols != gate->rows || H % 8 != 0 || I % 8 != 0) {
        return fail(err, err_len, "an expert the GPU's kernels do not take");
    }
    const size_t gb = matrix_bytes(gate), ub = matrix_bytes(up), db = matrix_bytes(down);
    const size_t floats = (size_t)H * 4 + (size_t)I;
    unsigned char* d_w = NULL;
    float* d_f = NULL;
    cudaError_t e = cudaMalloc((void**)&d_w, padded(gb) + padded(ub) + padded(db));
    if (e == cudaSuccess) e = cudaMalloc((void**)&d_f, floats * sizeof(float));
    float* d_x = d_f;
    float* d_norm = d_f + H;
    float* d_xs = d_f + 2 * (size_t)H;
    float* d_y = d_f + 3 * (size_t)H;
    float* d_act = d_f + 4 * (size_t)H;
    experts_t ex;
    memset(&ex, 0, sizeof(ex));
    ex.k = 1;
    ex.gate[0] = d_w;
    ex.up[0] = d_w + padded(gb);
    ex.down[0] = d_w + padded(gb) + padded(ub);
    ex.weight[0] = 1.0f;
    if (e == cudaSuccess) e = cudaMemcpy((void*)ex.gate[0], gate->data, gb, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy((void*)ex.up[0], up->data, ub, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy((void*)ex.down[0], down->data, db, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(d_x, x, (size_t)H * sizeof(float), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy(d_norm, norm_w, (size_t)H * sizeof(float), cudaMemcpyHostToDevice);
    if (e == cudaSuccess) {
        const size_t shared = (size_t)H * sizeof(float);
        norm_out_kernel<<<1, THREADS, shared>>>(d_x, d_norm, eps, d_xs, H);
        LAUNCH(gate->dtype, experts_in_kernel, blocks_for((size_t)I, WARPS), shared, 0, d_x, d_norm, eps, ex, d_act, H, I);
        LAUNCH(down->dtype, experts_parts_kernel, blocks_for((size_t)H, WARPS), 0, 0, d_act, ex, d_y, H, I);
        e = cudaGetLastError();
    }
    if (e == cudaSuccess) e = cudaMemcpy(xs, d_xs, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(act, d_act, (size_t)I * sizeof(float), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess) e = cudaMemcpy(y, d_y, (size_t)H * sizeof(float), cudaMemcpyDeviceToHost);
    if (d_w) cudaFree(d_w);
    if (d_f) cudaFree(d_f);
    if (e != cudaSuccess) return fail_cuda(err, err_len, "running an expert on the device failed", e);
    return true;
}

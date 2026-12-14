/**
 * main.c - CLI entry point for vitna-engine.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compat.h"
#include "crypto.h"
#include "encoder.h"
#include "gpu_plan.h"
#include "install.h"
#include "json.h"
#include "kernels.h"
#include "model.h"
#include "ops.h"
#include "api.h"
#include "chat.h"
#include "safetensors.h"
#include "sampler.h"
#include "server.h"
#include "strbuf.h"
#include "tokenizer.h"
#include "warp.h"

#if defined(VITNA_OS_WINDOWS)
  #include <fcntl.h>
#endif

/* The most requests serve --parallel runs at once. */
#define PARALLEL_MAX 64

/* What serve exits with once the GPU can run nothing more in its process
 * (vitna_api_lost): EX_TEMPFAIL in sysexits.h, a failure that running it
 * again can cure, and a status the engine exits with for nothing else (not
 * 3, which is what abort() exits with on Windows). */
#define EXIT_DEVICE_LOST 75

static void print_usage(const char* prog) {
    if (vitna_llama_cuda_built()) {
        printf("vitna-anchor engine: a Llama-architecture model in float32, dense or a mixture of experts (OLMoE's, Qwen3's), on the CPU\n");
        printf("or, with --device cuda, on an NVIDIA GPU.\n\n");
    } else {
        printf("vitna-anchor engine: a Llama-architecture model in float32, dense or a mixture of experts (OLMoE's, Qwen3's), on the CPU.\n");
        printf("This build has no CUDA path.\n\n");
    }
    printf("Usage:\n");
    printf("  %s run      --model <dir> --prompt <text> [--max-new <n>] [sampling]\n", prog);
    printf("  %s generate --model <dir> (--prompt <text> | --ids <a,b,...>) [--max-new <n>] [sampling]\n", prog);
    printf("               [--logits-out <file>] [--stop-at-special] [--timing] [--speculate <k>]\n");
    printf("               [--router-out <file>] [--experts-out <file>] [--experts-in <file>]\n");
    printf("  %s logits   --model <dir> (--prompt <text> | --ids <a,b,...>) --out <file>\n", prog);
    printf("               [--router-out <file>] [--experts-out <file>] [--experts-in <file>]\n");
    printf("  %s tokenize --model <dir> [--text <text>]\n", prog);
    printf("  %s normalize --model <dir> [--text <text>]\n", prog);
    printf("  %s chat-prompt (a JSON request on each line of stdin)\n", prog);
    printf("  %s embed    --model <dir> [--text <text>] [--pooling cls|mean] [--device cpu|cuda] [--threads <n>] [--timing]\n", prog);
    printf("  %s rerank   --model <dir> --query <text> [--text <doc>] [--top-n <n>] [--raw-scores] [--device cpu|cuda] [--threads <n>] [--timing]\n", prog);
    printf("  %s serve    [--model <dir>] [--model-id <id>] [--host <ip>] [--port <port>] [--no-prefix-cache]\n", prog);
    printf("               [--speculate <k>] [--parallel <n>] [--threads <n>]\n");
    printf("  %s info     --model <file.safetensors>\n", prog);
    printf("  %s bench    [--iterations <n>]\n", prog);
    printf("  %s read-experts --model <dir> [--expert-cache <MiB>]\n", prog);
    printf("  %s weights-sha256 --model <dir> [--weights <file.gguf>]\n", prog);
    printf("  %s expert-check --model <dir> [--weights <file.gguf>] --device cuda [--count <n>]\n", prog);
    printf("  %s hardware [--dir <dir>]\n", prog);
    printf("  %s plan --dir <dir> [--model <id>]\n", prog);
    printf("  %s verify --dir <dir> --model <id>\n\n", prog);
    printf("Sampling: --greedy (the default), or --temperature <t> [--top-k <k>] [--top-p <p>] [--seed <s>].\n");
    printf("--ctx <n> sets how many positions the key-value cache holds (default: the model's maximum, at most 4096).\n");
    printf("--weights <file.gguf> reads the weights from a GGUF file, which may be quantized (Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K), rather\n");
    printf("than from the model directory's SafeTensors files; --model still gives config.json, which the file must\n");
    printf("agree with, and the tokenizer. Quantized weights run on the CPU, and with --device cuda on the GPU.\n");
    printf("--expert-cache <MiB> reads a mixture of experts' experts from the drive as they are needed, with direct I/O,\n");
    printf("into a cache in memory of that size, rather than mapping them; the logits are the same, bit for bit. With\n");
    printf("--timing, generate also says how the cache did.\n");
    printf("--device cpu|cuda|cuda:<ids> runs the model on the CPU (the default), on GPU 0, or split across\n");
    printf("multiple GPUs (for example --device cuda:0,1), which needs an engine built with the CUDA or HIP path.\n");
    printf("Asked for a device it cannot use, the engine says why and stops.\n");
    printf("--gpu-split <w0,w1,...>, with --device cuda:<ids>, apportions model layers across those GPUs by\n");
    printf("positive weights (default: proportional to each GPU's free VRAM after fixed embed/head and reserve).\n");
    printf("--threads <n> sets the CPU thread count for CPU decode and embeddings (default: sensible core count for\n");
    printf("decode, all processors for embeddings). Output logits and embeddings are bit-for-bit identical on any count.\n");
    printf("--gpu-expert-cache <MiB>, with --device cuda, is how much of the GPU holds a mixture of experts' experts, each\n");
    printf("copied in when a layer wants it, from --expert-cache's cache or else the mapped checkpoint (default: what\n");
    printf("the GPU has free once the rest of the model is there, less 512 MiB); the logits are the same, bit for bit,\n");
    printf("whatever its size.\n");
    printf("--gpu-experts-static, with --device cuda, requires every expert of a mixture of experts to be pre-uploaded\n");
    printf("and pinned statically in GPU VRAM without LRU cache management (auto-engaged whenever all mapped experts fit;\n");
    printf("exits non-zero if they do not fit or if combined with --expert-cache).\n");
    printf("--cpu-experts <threads>, with --device cuda, shares a step's experts that the GPU lacks between that many CPU\n");
    printf("threads and copies to the GPU, as many to the CPU as let a layer finish soonest by what each has cost\n");
    printf("lately, and none when copying is sooner, while the GPU runs those it holds. The CPU computes in the GPU's\n");
    printf("order, so the logits are the same, bit for bit.\n");
    printf("--gpu-kv-layers <n>, with --device cuda, keeps the key-value cache of a mixture of experts' first n layers on\n");
    printf("the GPU and the others' in page-locked host memory (default: as many on the GPU as it has room for beside\n");
    printf("the rest of the model and the least expert cache); the logits are the same, bit for bit, whatever n is.\n");
    printf("--precision exact|fast selects arithmetic precision (default: exact). On CPU, fast uses quantized-activation\n");
    printf("integer dot products for quantized weights (Q4_K/Q5_K/Q6_K/Q8_0). With --device cuda on a mixture of experts,\n");
    printf("fast runs prompt chunks through tiled Tensor Core products and static-resident decode through dp4a kernels,\n");
    printf("whose sums run in another order, so its logits are close to exact's and not the same bits.\n");
    printf("--ids-file <file> and --prompt-file <file> read --ids or --prompt from a file, for a prompt longer than\n");
    printf("a command line holds.\n\n");
    printf("run       prints the prompt's continuation as it is generated\n");
    printf("generate  prints JSON: the prompt's ids, the new ids and their text. --logits-out writes each\n");
    printf("          step's logits as float32, little-endian, steps x vocab. --timing prints to stderr how\n");
    printf("          long the prompt and the new tokens took, measured on this machine. --speculate k drafts up\n");
    printf("          to k tokens where the text's last two or three tokens occur earlier in it, and checks them\n");
    printf("          together: the same tokens and logits as without it. On a GPU they run in one pass (k at\n");
    printf("          most 7, or 63 for a mixture of experts); on the CPU a step at a time, which is no faster\n");
    printf("logits    writes the logits at every position of the prompt, positions x vocab, float32 LE\n");
    printf("          --router-out, --experts-out and --experts-in, with logits or generate, are for tests of a\n");
    printf("          mixture of experts: for each position run, positions x layers x n, little-endian, they write\n");
    printf("          the router's logits (float32) and the experts it chose (int32), and read experts to send the\n");
    printf("          token through instead of those, for the positions the file holds\n");
    printf("tokenize  prints the ids of --text as a JSON array; without --text it reads one JSON string\n");
    printf("          per line from stdin and prints one array per line\n");
    printf("normalize prints, as a JSON string, the text the tokenizer's normalizer makes of --text (NFC, or\n");
    printf("          the text as it is when there is none); without --text, of each JSON string on a line of stdin\n");
    printf("chat-prompt prints, as a JSON string, the prompt Qwen3's chat template writes for each line of stdin, a\n");
    printf("          JSON object with messages in OpenAI's shape and optionally tools, enable_thinking and\n");
    printf("          add_generation_prompt (true unless given), as transformers' apply_chat_template would\n");
    printf("embed     with an embedding model (a BERT-architecture sentence-transformers model, such as\n");
    printf("          BAAI/bge-small-en-v1.5), prints for --text, or for each JSON string on a line of stdin, a\n");
    printf("          line of JSON: its token ids, the pooled vector's norm, and its embedding, pooled and\n");
    printf("          normalized as the model's sentence-transformers files say. --pooling mean takes the mean\n");
    printf("          over every position in place of the model's pooling. --threads n runs on n threads\n");
    printf("          (default: every processor); the embeddings are the same, bit for bit, on any number.\n");
    printf("          --timing prints to stderr how long it took, measured on this machine\n");
    printf("serve     serves the model over an OpenAI-compatible HTTP API at /v1, on 127.0.0.1:8765 unless told\n");
    printf("          otherwise, under the model directory's name unless --model-id says another. Without\n");
    printf("          --model its generation endpoints answer 501. --speculate k drafts and checks tokens as\n");
    printf("          generate --speculate does; no response changes. --parallel n runs up to n requests at\n");
    printf("          once (default 1, at most %d), each with a key-value cache of its own, their tokens\n", PARALLEL_MAX);
    printf("          together in each pass on a GPU; every response is the one it gets alone. After a GPU\n");
    printf("          error that leaves the device unable to run anything more in the process, it answers\n");
    printf("          each request open with an error and exits with status %d, to be started again.\n", EXIT_DEVICE_LOST);
    printf("          With an embedding model it serves /v1/embeddings instead of generation, on the CPU,\n");
    printf("          on --threads threads. --attest-checkpoint hashes the model weights (SHA-256) at startup\n");
    printf("          and advertises checkpoint_sha256 on /health and x-vitna-checkpoint-sha256 on responses\n");
    printf("info      lists the tensors in a SafeTensors file\n");
    printf("bench     times the int4 matrix-vector kernel on synthetic data\n");
    printf("hardware  prints, as JSON, what the installer sizes a model by: the CPU, the memory, the drive's free\n");
    printf("          space where --dir is, and the NVIDIA GPUs an engine built with the CUDA path finds\n");
    printf("plan      prints the installer's plan for this machine, as lines of tab-separated fields: the first\n");
    printf("          model of the built-in catalogue whose needs it meets (or --model's), why, every file to\n");
    printf("          fetch into --dir with its URL, size and SHA-256, and the arguments to serve it with\n");
    printf("verify    checks --model's files in --dir against the catalogue's sizes and SHA-256s, a line\n");
    printf("          each, and exits 1 if any differs or is missing\n");
    printf("read-experts reads every expert of a mixture once from the drive, as --expert-cache does (512 MiB unless\n");
    printf("          given), computing nothing, and says how fast: what this drive can feed the cache\n");
}

typedef struct {
    const char* model;
    const char* weights;  /* --weights: a GGUF file the weights come from */
    const char* prompt;
    const char* ids;
    const char* out;
    const char* logits_out;
    const char* text;
    const char* query;      /* rerank: query text */
    const char* model_id;
    const char* host;
    const char* device;
    const char* gpu_split;
    const char* router_out;   /* tests of a mixture of experts: see routing_begin */
    const char* experts_out;
    const char* experts_in;
    size_t max_new;
    size_t ctx;
    size_t expert_cache_mib; /* read a mixture of experts' experts from the drive into a cache this large */
    size_t gpu_expert_cache_mib; /* --device cuda: the GPU memory that holds a mixture of experts' experts */
    bool gpu_experts_static; /* --device cuda: require static VRAM residency for all experts */
    size_t cpu_experts;  /* --device cuda: CPU threads that run the experts the GPU lacks; 0, they are copied in */
    int gpu_kv_layers;   /* --device cuda: the layers whose key-value cache the GPU holds; -1 for as many as fit */
    bool fast;           /* --precision fast */
    int iterations;
    size_t count;        /* --count: experts expert-check runs */
    uint16_t port;
    bool stop_at_special;
    bool no_prefix_cache;
    bool timing;
    bool attest_checkpoint;
    size_t speculate;
    size_t parallel;        /* serve: the requests it runs at once, each with a sequence of its own */
    size_t threads;         /* CPU thread count for decode and embeddings; 0 for default */
    size_t top_n;           /* rerank: max ranked results to return (0 for all) */
    bool raw_scores;        /* rerank: emit raw cross-encoder logits instead of sigmoid */
    const char* pooling;    /* embed: cls or mean in place of the model's pooling */
    vitna_sampling_t sampling;
} args_t;

/* A file's bytes, NUL-terminated, for --ids-file and --prompt-file; NULL, said on stderr, if it cannot be read. */
static char* read_whole_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return NULL;
    }
    size_t len = 0, cap = 1 << 16;
    char* buf = (char*)malloc(cap);
    for (size_t got; buf && (got = fread(buf + len, 1, cap - 1 - len, f)) > 0;) {
        len += got;
        if (len + 1 == cap) {
            char* grown = (char*)realloc(buf, cap * 2);
            if (!grown) {
                free(buf);
                buf = NULL;
                break;
            }
            buf = grown;
            cap *= 2;
        }
    }
    const bool failed = !buf || ferror(f);
    fclose(f);
    if (failed) {
        free(buf);
        fprintf(stderr, "cannot read %s\n", path);
        return NULL;
    }
    buf[len] = '\0';
    return buf;
}

static bool parse_args(int argc, char** argv, args_t* a) {
    memset(a, 0, sizeof(*a));
    a->gpu_kv_layers = -1;
    a->max_new = 64;
    a->iterations = 100;
    a->port = 8765;
    a->sampling.top_p = 1.0f;
    for (int i = 2; i < argc; i++) {
        const char* k = argv[i];
        const char* v = (i + 1 < argc) ? argv[i + 1] : NULL;
#define TAKE(name) (strcmp(k, name) == 0 && v && (++i, true))
        if (TAKE("--model")) a->model = v;
        else if (TAKE("--weights")) a->weights = v;
        else if (TAKE("--prompt")) a->prompt = v;
        else if (TAKE("--ids")) a->ids = v;
        else if (TAKE("--ids-file")) {
            if (!(a->ids = read_whole_file(v))) return false;
        }
        else if (TAKE("--prompt-file")) {
            if (!(a->prompt = read_whole_file(v))) return false;
        }
        else if (TAKE("--precision")) {
            if (strcmp(v, "exact") != 0 && strcmp(v, "fast") != 0) {
                fprintf(stderr, "--precision is exact or fast, not %s\n", v);
                return false;
            }
            a->fast = strcmp(v, "fast") == 0;
        }
        else if (TAKE("--gpu-kv-layers")) {
            char* end = NULL;
            const long n = strtol(v, &end, 10);
            if (!*v || *end || n < 0 || n > 1000000) {
                fprintf(stderr, "--gpu-kv-layers takes the layers whose key-value cache the GPU holds, 0 or more\n");
                return false;
            }
            a->gpu_kv_layers = (int)n;
        }
        else if (TAKE("--out")) a->out = v;
        else if (TAKE("--logits-out")) a->logits_out = v;
        else if (TAKE("--text")) a->text = v;
        else if (TAKE("--query")) a->query = v;
        else if (TAKE("--top-n")) a->top_n = (size_t)strtoull(v, NULL, 10);
        else if (TAKE("--model-id")) a->model_id = v;
        else if (TAKE("--host")) a->host = v;
        else if (TAKE("--device")) a->device = v;
        else if (TAKE("--gpu-split")) a->gpu_split = v;
        else if (TAKE("--router-out")) a->router_out = v;
        else if (TAKE("--experts-out")) a->experts_out = v;
        else if (TAKE("--experts-in")) a->experts_in = v;
        else if (TAKE("--max-new")) a->max_new = (size_t)strtoull(v, NULL, 10);
        else if (TAKE("--speculate")) a->speculate = (size_t)strtoull(v, NULL, 10);
        else if (TAKE("--parallel")) {
            a->parallel = (size_t)strtoull(v, NULL, 10);
            if (a->parallel == 0) a->parallel = SIZE_MAX; /* refused in cmd_serve, as too many would be */
        }
        else if (TAKE("--ctx")) a->ctx = (size_t)strtoull(v, NULL, 10);
        else if (TAKE("--expert-cache")) {
            a->expert_cache_mib = (size_t)strtoull(v, NULL, 10);
            if (a->expert_cache_mib == 0) a->expert_cache_mib = 1; /* refused on load as too small, not taken as off */
        }
        else if (TAKE("--gpu-expert-cache")) {
            a->gpu_expert_cache_mib = (size_t)strtoull(v, NULL, 10);
            if (a->gpu_expert_cache_mib == 0) a->gpu_expert_cache_mib = 1; /* refused on load as too small, not taken as the default */
        }
        else if (TAKE("--cpu-experts")) {
            a->cpu_experts = (size_t)strtoull(v, NULL, 10);
            if (a->cpu_experts == 0) {
                fprintf(stderr, "--cpu-experts takes the threads to run experts on, 1 or more\n");
                return false;
            }
        }
        else if (TAKE("--threads")) {
            a->threads = (size_t)strtoull(v, NULL, 10);
            if (a->threads == 0) a->threads = SIZE_MAX; /* refused where it is used, not taken as the default */
        }
        else if (TAKE("--pooling")) a->pooling = v;
        else if (TAKE("--iterations")) a->iterations = atoi(v);
        else if (TAKE("--count")) a->count = (size_t)strtoull(v, NULL, 10);
        else if (TAKE("--port")) a->port = (uint16_t)atoi(v);
        else if (TAKE("--temperature")) a->sampling.temperature = (float)atof(v);
        else if (TAKE("--top-k")) a->sampling.top_k = (size_t)strtoull(v, NULL, 10);
        else if (TAKE("--top-p")) a->sampling.top_p = (float)atof(v);
        else if (TAKE("--seed")) a->sampling.seed = strtoull(v, NULL, 10);
        else if (strcmp(k, "--greedy") == 0) a->sampling.temperature = 0.0f;
        else if (strcmp(k, "--gpu-experts-static") == 0) a->gpu_experts_static = true;
        else if (strcmp(k, "--stop-at-special") == 0) a->stop_at_special = true;
        else if (strcmp(k, "--no-prefix-cache") == 0) a->no_prefix_cache = true;
        else if (strcmp(k, "--timing") == 0) a->timing = true;
        else if (strcmp(k, "--attest-checkpoint") == 0) a->attest_checkpoint = true;
        else if (strcmp(k, "--raw-scores") == 0) a->raw_scores = true;
        else {
            fprintf(stderr, "Unknown or incomplete option: %s\n", k);
            return false;
        }
#undef TAKE
    }
    return true;
}

static void binary_stdio(void) {
#if defined(VITNA_OS_WINDOWS)
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

/* JSON string output. Invalid UTF-8 becomes U+FFFD, as a lossy decoder would. */
static void print_json_string(FILE* f, const unsigned char* s, size_t n) {
    vitna_strbuf_t sb;
    vitna_sb_init(&sb);
    vitna_sb_json_string(&sb, s, n);
    if (sb.ok) fwrite(sb.data, 1, sb.len, f);
    vitna_sb_free(&sb);
}

static void print_ids(FILE* f, const int32_t* ids, size_t n) {
    fputc('[', f);
    for (size_t i = 0; i < n; i++) fprintf(f, i ? ",%d" : "%d", ids[i]);
    fputc(']', f);
}

static char* join_path(const char* dir, const char* name) {
    size_t n = strlen(dir) + strlen(name) + 2;
    char* p = (char*)malloc(n);
    if (p) snprintf(p, n, "%s/%s", dir, name);
    return p;
}

static vitna_tokenizer_t* load_tokenizer(const char* dir) {
    char* path = join_path(dir, "tokenizer.json");
    char err[512];
    vitna_tokenizer_t* tok = path ? vitna_tokenizer_load(path, err, sizeof(err)) : NULL;
    if (!tok) fprintf(stderr, "%s\n", path ? err : "out of memory");
    free(path);
    return tok;
}

static bool parse_id_list(const char* s, vitna_token_list_t* out) {
    const char* p = s;
    while (*p) {
        char* end;
        long v = strtol(p, &end, 10);
        if (end == p || v < 0 || v > 0x7FFFFFFF) return false;
        if (!vitna_token_list_push(out, (int32_t)v)) return false;
        p = end;
        if (*p == ',') p++;
        else if (*p) return false;
    }
    return true;
}

/* The prompt's ids, from --ids or by tokenizing --prompt. */
static bool prompt_ids(const args_t* a, const vitna_tokenizer_t* tok, vitna_token_list_t* out) {
    if (a->ids) {
        if (!parse_id_list(a->ids, out)) {
            fprintf(stderr, "--ids must be a comma-separated list of token ids\n");
            return false;
        }
    } else if (a->prompt) {
        if (!vitna_tokenizer_encode(tok, a->prompt, strlen(a->prompt), out)) {
            fprintf(stderr, "out of memory\n");
            return false;
        }
    } else {
        fprintf(stderr, "--prompt or --ids is required\n");
        return false;
    }
    if (out->count == 0) {
        fprintf(stderr, "the prompt has no tokens\n");
        return false;
    }
    return true;
}

/* What tokenize and normalize do with one text: print a line for it. False if memory runs out. */
typedef bool (*text_fn)(const vitna_tokenizer_t* tok, const char* s, size_t n);

static bool print_encoding(const vitna_tokenizer_t* tok, const char* s, size_t n) {
    vitna_token_list_t ids = {0};
    bool ok = vitna_tokenizer_encode(tok, s, n, &ids);
    print_ids(stdout, ids.ids, ids.count);
    fputc('\n', stdout);
    vitna_token_list_free(&ids);
    return ok;
}

static bool print_normalized(const vitna_tokenizer_t* tok, const char* s, size_t n) {
    size_t len = 0;
    unsigned char* norm = vitna_tokenizer_normalize(tok, s, n, &len);
    if (!norm) return false;
    print_json_string(stdout, norm, len);
    fputc('\n', stdout);
    free(norm);
    return true;
}

/* Run fn on --text, or on each line of stdin, each a JSON string. */
static int each_text(const args_t* a, text_fn fn) {
    if (!a->model) { fprintf(stderr, "--model <dir> is required\n"); return 1; }
    vitna_tokenizer_t* tok = load_tokenizer(a->model);
    if (!tok) return 1;
    binary_stdio();
    int rc = 0;
    if (a->text) {
        if (!fn(tok, a->text, strlen(a->text))) rc = 1;
    } else {
        /* One JSON string per line in, one line out for each. */
        size_t cap = 1 << 16, len = 0;
        char* buf = (char*)malloc(cap);
        for (size_t got; buf && (got = fread(buf + len, 1, cap - len, stdin)) > 0;) {
            len += got;
            if (len == cap) {
                char* grown = (char*)realloc(buf, cap *= 2);
                if (!grown) { free(buf); buf = NULL; }
                buf = grown;
            }
        }
        if (!buf) { fprintf(stderr, "out of memory\n"); vitna_tokenizer_free(tok); return 1; }
        size_t start = 0;
        for (size_t i = 0; i <= len && rc == 0; i++) {
            if (i < len && buf[i] != '\n') continue;
            size_t end = i;
            if (end > start && buf[end - 1] == '\r') end--;
            if (end > start) {
                char err[160];
                vitna_json_doc_t* doc = vitna_json_parse(buf + start, end - start, err, sizeof(err));
                const vitna_json_value_t* v = doc ? vitna_json_root(doc) : NULL;
                if (!v || v->type != VITNA_JSON_STRING) {
                    fprintf(stderr, "line is not a JSON string: %s\n", doc ? "wrong type" : err);
                    rc = 1;
                } else if (!fn(tok, v->u.string.ptr, v->u.string.len)) {
                    rc = 1;
                }
                vitna_json_free(doc);
            }
            start = i + 1;
        }
        free(buf);
    }
    vitna_tokenizer_free(tok);
    fflush(stdout);
    return rc;
}

static int cmd_tokenize(const args_t* a) {
    return each_text(a, print_encoding);
}

/* chat-prompt: each line of stdin a JSON object, {"messages": [...],
 * "tools": [...], "enable_thinking": false, "add_generation_prompt": true},
 * the last three optional, and for each the prompt Qwen3's chat template
 * renders, as a JSON string on a line (gate A11, chat.h). No model is read:
 * the template is the engine's own. */
static int cmd_chat_prompt(void) {
    binary_stdio();
    size_t cap = 1 << 16, len = 0;
    char* buf = (char*)malloc(cap);
    for (size_t got; buf && (got = fread(buf + len, 1, cap - len, stdin)) > 0;) {
        len += got;
        if (len == cap) {
            char* grown = (char*)realloc(buf, cap *= 2);
            if (!grown) free(buf);
            buf = grown;
        }
    }
    if (!buf) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    int rc = 0;
    size_t start = 0;
    for (size_t i = 0; i <= len && rc == 0; i++) {
        if (i < len && buf[i] != '\n') continue;
        size_t end = i;
        if (end > start && buf[end - 1] == '\r') end--;
        if (end > start) {
            char err[200];
            vitna_json_doc_t* doc = vitna_json_parse(buf + start, end - start, err, sizeof(err));
            const vitna_json_value_t* req = doc ? vitna_json_root(doc) : NULL;
            if (!req || req->type != VITNA_JSON_OBJECT) {
                fprintf(stderr, "line is not a JSON object: %s\n", doc ? "wrong type" : err);
                rc = 1;
            } else {
                bool b;
                int think = -1;
                if (vitna_json_as_bool(vitna_json_get(req, "enable_thinking"), &b)) think = b ? 1 : 0;
                bool gen = true;
                if (vitna_json_as_bool(vitna_json_get(req, "add_generation_prompt"), &b)) gen = b;
                vitna_strbuf_t prompt, line;
                vitna_sb_init(&prompt);
                vitna_sb_init(&line);
                if (!vitna_chat_qwen3(&prompt, vitna_json_get(req, "messages"), vitna_json_get(req, "tools"), think, gen, err, sizeof(err))) {
                    fprintf(stderr, "chat-prompt: %s\n", err);
                    rc = 1;
                } else {
                    vitna_sb_json_string(&line, (const unsigned char*)prompt.data, prompt.len);
                    vitna_sb_puts(&line, "\n");
                    fwrite(line.data, 1, line.len, stdout);
                }
                vitna_sb_free(&prompt);
                vitna_sb_free(&line);
            }
            vitna_json_free(doc);
        }
        start = i + 1;
    }
    free(buf);
    fflush(stdout);
    return rc;
}

static int cmd_normalize(const args_t* a) {
    return each_text(a, print_normalized);
}

/* --text, or every line of stdin, each a JSON string, as texts. */
typedef struct {
    char** text;
    size_t* len;
    size_t n, cap;
} texts_t;

static bool texts_push(texts_t* t, const char* s, size_t n) {
    if (t->n == t->cap) {
        size_t cap = t->cap ? t->cap * 2 : 64;
        char** text = (char**)realloc(t->text, cap * sizeof(char*));
        if (!text) return false;
        t->text = text;
        size_t* len = (size_t*)realloc(t->len, cap * sizeof(size_t));
        if (!len) return false;
        t->len = len;
        t->cap = cap;
    }
    char* copy = (char*)malloc(n ? n : 1);
    if (!copy) return false;
    memcpy(copy, s, n);
    t->text[t->n] = copy;
    t->len[t->n++] = n;
    return true;
}

static void texts_free(texts_t* t) {
    for (size_t i = 0; i < t->n; i++) free(t->text[i]);
    free(t->text);
    free(t->len);
}

static bool read_texts(const args_t* a, texts_t* out) {
    if (a->text) return texts_push(out, a->text, strlen(a->text));
    size_t cap = 1 << 16, len = 0;
    char* buf = (char*)malloc(cap);
    for (size_t got; buf && (got = fread(buf + len, 1, cap - len, stdin)) > 0;) {
        len += got;
        if (len == cap) {
            char* grown = (char*)realloc(buf, cap *= 2);
            if (!grown) free(buf);
            buf = grown;
        }
    }
    if (!buf) { fprintf(stderr, "out of memory\n"); return false; }
    bool ok = true;
    for (size_t i = 0, start = 0; i <= len && ok; i++) {
        if (i < len && buf[i] != '\n') continue;
        size_t end = i;
        if (end > start && buf[end - 1] == '\r') end--;
        if (end > start) {
            char err[160];
            vitna_json_doc_t* doc = vitna_json_parse(buf + start, end - start, err, sizeof(err));
            const vitna_json_value_t* v = doc ? vitna_json_root(doc) : NULL;
            if (!v || v->type != VITNA_JSON_STRING) {
                fprintf(stderr, "line is not a JSON string: %s\n", doc ? "wrong type" : err);
                ok = false;
            } else if (!texts_push(out, v->u.string.ptr, v->u.string.len)) {
                fprintf(stderr, "out of memory\n");
                ok = false;
            }
            vitna_json_free(doc);
        }
        start = i + 1;
    }
    free(buf);
    return ok;
}

/* A float32 written with the fewest digits that read back as it: at most 9. */
static void print_floats(FILE* f, const float* v, size_t n) {
    fputc('[', f);
    for (size_t i = 0; i < n; i++) fprintf(f, i ? ",%.9g" : "%.9g", (double)v[i]);
    fputc(']', f);
}

static bool wants_cuda(const args_t* a);
static bool parse_gpu_selection(const args_t* a, int* out_ids, size_t* out_count, double* out_ratios, bool* out_has_ratios,
                                char* err, size_t err_len);

static bool attach_encoder_gpu(const args_t* a, vitna_encoder_t* e) {
    if (!wants_cuda(a)) return true;
    int dev_ids[VITNA_MAX_GPUS];
    double split_ratios[VITNA_MAX_GPUS];
    size_t n_devs = 0;
    bool has_ratios = false;
    char err[512];
    if (!parse_gpu_selection(a, dev_ids, &n_devs, split_ratios, &has_ratios, err, sizeof(err))) {
        fprintf(stderr, "--device %s: %s\n", a->device, err);
        return false;
    }
    if (n_devs != 1 || has_ratios) {
        fprintf(stderr, "encoder and reranker models run on a single GPU; pass --device cuda or --device cuda:<id>\n");
        return false;
    }
    if (!vitna_encoder_use_cuda(e, dev_ids[0], err, sizeof(err))) {
        fprintf(stderr, "--device %s: %s\n", a->device, err);
        return false;
    }
    return true;
}

static bool encoder_tokenizer_ok(const vitna_tokenizer_t* tok) {
    return vitna_tokenizer_is_wordpiece(tok) || vitna_tokenizer_is_unigram(tok);
}

static int cmd_embed(const args_t* a) {
    if (!a->model) { fprintf(stderr, "--model <dir> is required\n"); return 1; }
    if (a->threads == SIZE_MAX) { fprintf(stderr, "--threads takes a number of threads from 1\n"); return 1; }
    if (a->pooling && strcmp(a->pooling, "cls") != 0 && strcmp(a->pooling, "mean") != 0) {
        fprintf(stderr, "--pooling must be cls or mean, not %s\n", a->pooling);
        return 1;
    }
    vitna_tokenizer_t* tok = load_tokenizer(a->model);
    if (!tok) return 1;
    if (!encoder_tokenizer_ok(tok)) {
        fprintf(stderr, "embed needs an embedding model: %s has no WordPiece or Unigram tokenizer\n", a->model);
        vitna_tokenizer_free(tok);
        return 1;
    }
    vitna_encoder_t e;
    char err[512];
    if (!vitna_encoder_load(&e, a->model, a->threads, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        vitna_tokenizer_free(tok);
        return 1;
    }
    if (!attach_encoder_gpu(a, &e)) {
        vitna_encoder_free(&e);
        vitna_tokenizer_free(tok);
        return 1;
    }
    binary_stdio();
    texts_t texts = {0};
    vitna_token_list_t* ids = NULL;
    const int32_t** rows = NULL;
    size_t* lens = NULL;
    float *out = NULL, *norms = NULL;
    int rc = 1;
    if (!read_texts(a, &texts)) goto done;
    ids = (vitna_token_list_t*)calloc(texts.n ? texts.n : 1, sizeof(vitna_token_list_t));
    rows = (const int32_t**)malloc((texts.n ? texts.n : 1) * sizeof(int32_t*));
    lens = (size_t*)malloc((texts.n ? texts.n : 1) * sizeof(size_t));
    out = (float*)malloc((texts.n ? texts.n : 1) * e.cfg.hidden * sizeof(float));
    norms = (float*)malloc((texts.n ? texts.n : 1) * sizeof(float));
    if (!ids || !rows || !lens || !out || !norms) { fprintf(stderr, "out of memory\n"); goto done; }
    size_t tokens = 0;
    for (size_t i = 0; i < texts.n; i++) {
        if (!vitna_tokenizer_encode(tok, texts.text[i], texts.len[i], &ids[i])) { fprintf(stderr, "out of memory\n"); goto done; }
        if (ids[i].count > e.cfg.max_tokens) {
            fprintf(stderr, "text %zu has %zu tokens, and the model reads at most %zu\n", i + 1, ids[i].count, e.cfg.max_tokens);
            goto done;
        }
        rows[i] = ids[i].ids;
        lens[i] = ids[i].count;
        tokens += ids[i].count;
    }
    const vitna_pooling_t pooling = a->pooling ? (strcmp(a->pooling, "mean") == 0 ? VITNA_POOL_MEAN : VITNA_POOL_CLS) : e.cfg.pooling;
    const double t0 = vitna_time_ms();
    if (!vitna_encoder_embed(&e, rows, lens, texts.n, pooling, e.cfg.normalize, out, norms)) { fprintf(stderr, "encoder forward failed\n"); goto done; }
    const double ms = vitna_time_ms() - t0;
    for (size_t i = 0; i < texts.n; i++) {
        fputs("{\"ids\":", stdout);
        print_ids(stdout, ids[i].ids, ids[i].count);
        fprintf(stdout, ",\"norm\":%.9g,\"embedding\":", (double)norms[i]);
        print_floats(stdout, out + i * e.cfg.hidden, e.cfg.hidden);
        fputs("}\n", stdout);
    }
    fflush(stdout);
    if (a->timing) {
        if (vitna_encoder_on_gpu(&e)) {
            fprintf(stderr, "embedded %zu texts, %zu tokens, in %.1f ms: %.0f tokens a second, on %s\n", texts.n, tokens, ms,
                    ms > 0 ? tokens / (ms / 1000.0) : 0.0, vitna_encoder_device(&e));
        } else {
            fprintf(stderr, "embedded %zu texts, %zu tokens, in %.1f ms: %.0f tokens a second, on %zu threads (%s)\n", texts.n, tokens, ms,
                    ms > 0 ? tokens / (ms / 1000.0) : 0.0, e.threads, vitna_encoder_path());
        }
    }
    rc = 0;

done:
    for (size_t i = 0; ids && i < texts.n; i++) vitna_token_list_free(&ids[i]);
    free(ids);
    free(rows);
    free(lens);
    free(out);
    free(norms);
    texts_free(&texts);
    vitna_encoder_free(&e);
    vitna_tokenizer_free(tok);
    return rc;
}

typedef struct {
    size_t index;
    double score;
    size_t tokens;
} cli_rerank_item_t;

static int cmp_cli_rerank(const void* a, const void* b) {
    const cli_rerank_item_t* x = (const cli_rerank_item_t*)a;
    const cli_rerank_item_t* y = (const cli_rerank_item_t*)b;
    if (x->score > y->score) return -1;
    if (x->score < y->score) return 1;
    return x->index < y->index ? -1 : x->index > y->index ? 1 : 0;
}

static int cmd_rerank(const args_t* a) {
    if (!a->model || !a->query) { fprintf(stderr, "--model <dir> and --query <text> are required\n"); return 1; }
    if (a->threads == SIZE_MAX) { fprintf(stderr, "--threads takes a number of threads from 1\n"); return 1; }
    vitna_tokenizer_t* tok = load_tokenizer(a->model);
    if (!tok) return 1;
    if (!encoder_tokenizer_ok(tok)) {
        fprintf(stderr, "rerank needs an encoder or reranker model: %s has no WordPiece or Unigram tokenizer\n", a->model);
        vitna_tokenizer_free(tok);
        return 1;
    }
    vitna_encoder_t e;
    char err[512];
    if (!vitna_encoder_load(&e, a->model, a->threads, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        vitna_tokenizer_free(tok);
        return 1;
    }
    if (!attach_encoder_gpu(a, &e)) {
        vitna_encoder_free(&e);
        vitna_tokenizer_free(tok);
        return 1;
    }
    binary_stdio();
    texts_t docs = {0};
    vitna_token_list_t* ids = NULL;
    vitna_token_list_t* tids = NULL;
    size_t n_tok = 0;
    const int32_t** rows = NULL;
    const int32_t** type_rows = NULL;
    size_t* lens = NULL;
    float* scores = NULL;
    float* vecs = NULL;
    cli_rerank_item_t* order = NULL;
    int rc = 1;
    if (!read_texts(a, &docs)) goto done;
    if (docs.n == 0) { fprintf(stderr, "rerank needs at least one document via --text or stdin\n"); goto done; }
    order = (cli_rerank_item_t*)malloc(docs.n * sizeof(cli_rerank_item_t));
    if (!order) { fprintf(stderr, "out of memory\n"); goto done; }
    const size_t qlen = strlen(a->query);
    size_t tokens = 0;
    const double t0 = vitna_time_ms();
    if (e.cfg.is_reranker) {
        n_tok = docs.n;
        ids = (vitna_token_list_t*)calloc(n_tok, sizeof(vitna_token_list_t));
        tids = (vitna_token_list_t*)calloc(n_tok, sizeof(vitna_token_list_t));
        rows = (const int32_t**)malloc(n_tok * sizeof(int32_t*));
        type_rows = (const int32_t**)malloc(n_tok * sizeof(int32_t*));
        lens = (size_t*)malloc(n_tok * sizeof(size_t));
        scores = (float*)malloc(n_tok * sizeof(float));
        if (!ids || !tids || !rows || !type_rows || !lens || !scores) { fprintf(stderr, "out of memory\n"); goto done; }
        for (size_t i = 0; i < docs.n; i++) {
            if (!vitna_tokenizer_encode_pair(tok, a->query, qlen, docs.text[i], docs.len[i], &ids[i], &tids[i])) {
                fprintf(stderr, "out of memory\n");
                goto done;
            }
            if (ids[i].count > e.cfg.max_tokens) {
                fprintf(stderr, "document %zu pair has %zu tokens, and the model reads at most %zu\n", i + 1, ids[i].count, e.cfg.max_tokens);
                goto done;
            }
            rows[i] = ids[i].ids;
            type_rows[i] = e.cfg.type_vocab > 1 ? tids[i].ids : NULL;
            lens[i] = ids[i].count;
            tokens += ids[i].count;
        }
        if (!vitna_encoder_rerank(&e, rows, e.cfg.type_vocab > 1 ? type_rows : NULL, lens, docs.n, scores)) {
            fprintf(stderr, "rerank forward failed\n");
            goto done;
        }
        for (size_t i = 0; i < docs.n; i++) {
            order[i].index = i;
            order[i].tokens = ids[i].count;
            order[i].score = a->raw_scores ? (double)scores[i] : (1.0 / (1.0 + exp(-(double)scores[i])));
        }
    } else {
        n_tok = docs.n + 1;
        ids = (vitna_token_list_t*)calloc(n_tok, sizeof(vitna_token_list_t));
        rows = (const int32_t**)malloc(n_tok * sizeof(int32_t*));
        lens = (size_t*)malloc(n_tok * sizeof(size_t));
        vecs = (float*)malloc(n_tok * e.cfg.hidden * sizeof(float));
        if (!ids || !rows || !lens || !vecs) { fprintf(stderr, "out of memory\n"); goto done; }
        if (!vitna_tokenizer_encode(tok, a->query, qlen, &ids[0])) { fprintf(stderr, "out of memory\n"); goto done; }
        if (ids[0].count > e.cfg.max_tokens) {
            fprintf(stderr, "query has %zu tokens, and the model reads at most %zu\n", ids[0].count, e.cfg.max_tokens);
            goto done;
        }
        rows[0] = ids[0].ids;
        lens[0] = ids[0].count;
        tokens += ids[0].count;
        for (size_t i = 0; i < docs.n; i++) {
            if (!vitna_tokenizer_encode(tok, docs.text[i], docs.len[i], &ids[i + 1])) { fprintf(stderr, "out of memory\n"); goto done; }
            if (ids[i + 1].count > e.cfg.max_tokens) {
                fprintf(stderr, "document %zu has %zu tokens, and the model reads at most %zu\n", i + 1, ids[i + 1].count, e.cfg.max_tokens);
                goto done;
            }
            rows[i + 1] = ids[i + 1].ids;
            lens[i + 1] = ids[i + 1].count;
            tokens += ids[i + 1].count;
        }
        if (!vitna_encoder_embed(&e, rows, lens, n_tok, e.cfg.pooling, true, vecs, NULL)) {
            fprintf(stderr, "encoder forward failed\n");
            goto done;
        }
        const float* qv = vecs;
        for (size_t i = 0; i < docs.n; i++) {
            const float* dv = vecs + (i + 1) * e.cfg.hidden;
            double dot = 0.0;
            for (size_t k = 0; k < e.cfg.hidden; k++) dot += (double)qv[k] * (double)dv[k];
            order[i].index = i;
            order[i].tokens = ids[i + 1].count;
            order[i].score = dot;
        }
    }
    const double ms = vitna_time_ms() - t0;
    qsort(order, docs.n, sizeof(cli_rerank_item_t), cmp_cli_rerank);
    const size_t k_out = (a->top_n && a->top_n < docs.n) ? a->top_n : docs.n;
    fputs("{\"results\":[", stdout);
    for (size_t i = 0; i < k_out; i++) {
        fprintf(stdout, "%s{\"index\":%zu,\"relevance_score\":%.9g,\"tokens\":%zu}", i ? "," : "", order[i].index, order[i].score, order[i].tokens);
    }
    fprintf(stdout, "],\"total_tokens\":%zu}\n", tokens);
    fflush(stdout);
    if (a->timing) {
        if (vitna_encoder_on_gpu(&e)) {
            fprintf(stderr, "reranked %zu documents, %zu tokens, in %.1f ms: %.0f tokens a second, on %s\n", docs.n, tokens, ms,
                    ms > 0 ? tokens / (ms / 1000.0) : 0.0, vitna_encoder_device(&e));
        } else {
            fprintf(stderr, "reranked %zu documents, %zu tokens, in %.1f ms: %.0f tokens a second, on %zu threads (%s)\n", docs.n, tokens, ms,
                    ms > 0 ? tokens / (ms / 1000.0) : 0.0, e.threads, vitna_encoder_path());
        }
    }
    rc = 0;

done:
    for (size_t i = 0; ids && i < n_tok; i++) vitna_token_list_free(&ids[i]);
    for (size_t i = 0; tids && i < n_tok; i++) vitna_token_list_free(&tids[i]);
    free(ids);
    free(tids);
    free(rows);
    free(type_rows);
    free(lens);
    free(scores);
    free(vecs);
    free(order);
    texts_free(&docs);
    vitna_encoder_free(&e);
    vitna_tokenizer_free(tok);
    return rc;
}

static bool wants_cuda(const args_t* a) {
    if (!a->device) return false;
    return strcmp(a->device, "cuda") == 0 || strncmp(a->device, "cuda:", 5) == 0 ||
           strcmp(a->device, "hip") == 0 || strncmp(a->device, "hip:", 4) == 0;
}

static bool parse_gpu_selection(const args_t* a, int* out_ids, size_t* out_count, double* out_ratios, bool* out_has_ratios,
                                char* err, size_t err_len) {
    *out_count = 0;
    *out_has_ratios = false;
    if (!wants_cuda(a)) return true;
    if (strcmp(a->device, "cuda") == 0 || strcmp(a->device, "hip") == 0) {
        out_ids[0] = 0;
        *out_count = 1;
    } else {
        if (!vitna_gpu_parse_device_list(a->device, out_ids, VITNA_MAX_GPUS, out_count, err, err_len)) return false;
    }
    /* For tests on a single-GPU box: VITNA_TEST_GPU_SHARDS=N splits layers across N
     * logical pipeline shards on out_ids[0] using the same multi-shard execution path. */
    const char* test_shards = getenv("VITNA_TEST_GPU_SHARDS");
    if (test_shards && *test_shards && *out_count == 1) {
        char* end = NULL;
        const unsigned long k = strtoul(test_shards, &end, 10);
        if (*end || k < 2 || k > VITNA_MAX_GPUS) {
            snprintf(err, err_len, "VITNA_TEST_GPU_SHARDS must be an integer between 2 and %d, not %s", VITNA_MAX_GPUS, test_shards);
            return false;
        }
        const int base_id = out_ids[0];
        for (unsigned long i = 0; i < k; i++) out_ids[i] = base_id;
        *out_count = (size_t)k;
    }
    if (a->gpu_split) {
        if (!vitna_gpu_parse_ratios(a->gpu_split, *out_count, out_ratios, err, err_len)) return false;
        *out_has_ratios = true;
    }
    return true;
}

/* For tests only: VITNA_TEST_FAIL_STEP=<position> makes the step at that
 * position fail once, so the tests can check what a command does when a step
 * fails, with no GPU error to cause one: tests/step-failure.test.mjs what a
 * client of serve sees, and tests/step-failure-cli.test.mjs what run,
 * generate and logits say. With VITNA_TEST_LOSE_DEVICE=1 too, the device is
 * lost with that step, as with a GPU error CUDA calls sticky. Arms the hook in
 * the model and says so on stderr; false, having said why, for a value that is
 * not a position, or VITNA_TEST_LOSE_DEVICE without one. */
static bool arm_test_failure(vitna_llama_t* m) {
    const char* fail = getenv("VITNA_TEST_FAIL_STEP");
    const char* lose = getenv("VITNA_TEST_LOSE_DEVICE");
    const bool losing = lose && *lose;
    if (losing && !(fail && *fail)) {
        fprintf(stderr, "VITNA_TEST_LOSE_DEVICE needs VITNA_TEST_FAIL_STEP, the position of the step that loses the device\n");
        return false;
    }
    if (!(fail && *fail)) return true;
    char* end;
    unsigned long long pos = strtoull(fail, &end, 10);
    if (fail[0] < '0' || fail[0] > '9' || *end) {
        fprintf(stderr, "VITNA_TEST_FAIL_STEP must be a position, a whole number, not %s\n", fail);
        return false;
    }
    vitna_llama_fail_step_once(m, (size_t)pos, losing);
    fprintf(stderr, "VITNA_TEST_FAIL_STEP is set, for a test: the step at position %llu will fail once.\n", pos);
    if (losing) fprintf(stderr, "VITNA_TEST_LOSE_DEVICE is set, for a test: the device is lost with that step.\n");
    return true;
}

static bool load_model(const args_t* a, vitna_llama_t* m) {
    char err[512];
    if (!vitna_llama_load_ex(m, a->model, a->weights, a->ctx, a->parallel ? a->parallel : 1, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        return false;
    }
    if (a->threads && !vitna_llama_set_threads(m, a->threads, err, sizeof(err))) {
        fprintf(stderr, "--threads: %s\n", err);
        vitna_llama_free(m);
        return false;
    }
    if (a->expert_cache_mib && !vitna_llama_stream_experts(m, a->expert_cache_mib << 20, err, sizeof(err))) {
        fprintf(stderr, "--expert-cache: %s\n", err);
        vitna_llama_free(m);
        return false;
    }
    if (a->gpu_expert_cache_mib && !m->cfg.n_experts) {
        fprintf(stderr, "--gpu-expert-cache: this model has no experts\n");
        vitna_llama_free(m);
        return false;
    }
    if (a->gpu_experts_static) {
        if (!m->cfg.n_experts) {
            fprintf(stderr, "--gpu-experts-static: this model has no experts\n");
            vitna_llama_free(m);
            return false;
        }
        m->gpu_experts_static = true;
    }
    if (a->gpu_kv_layers >= 0) {
        if (!m->cfg.n_experts) {
            fprintf(stderr, "--gpu-kv-layers: this model has no experts, and its key-value cache stays on the GPU\n");
            vitna_llama_free(m);
            return false;
        }
        m->gpu_kv_layers = a->gpu_kv_layers;
    }
    if (a->fast) {
        if (wants_cuda(a) && !m->cfg.n_experts) {
            fprintf(stderr, "--precision fast: this model has no experts, and its prompts run as tiled products already\n");
            vitna_llama_free(m);
            return false;
        }
        m->gpu_fast = wants_cuda(a);
        m->cpu_fast = !wants_cuda(a);
    }
    /* Asked for the GPU, the model runs there or not at all. A mixture of
     * experts copies its experts there from the cache above, if there is one. */
    if (wants_cuda(a)) {
        int dev_ids[VITNA_MAX_GPUS];
        double split_ratios[VITNA_MAX_GPUS];
        size_t n_devs = 0;
        bool has_ratios = false;
        if (!parse_gpu_selection(a, dev_ids, &n_devs, split_ratios, &has_ratios, err, sizeof(err))) {
            fprintf(stderr, "--device %s: %s\n", a->device, err);
            vitna_llama_free(m);
            return false;
        }
        const char* test_shards = getenv("VITNA_TEST_GPU_SHARDS");
        if (test_shards && *test_shards && n_devs > 1 && (strcmp(a->device, "cuda") == 0 || strcmp(a->device, "hip") == 0)) {
            fprintf(stderr, "VITNA_TEST_GPU_SHARDS is set, for a test: splitting across %zu logical shards on GPU %d.\n", n_devs, dev_ids[0]);
        }
        if (!vitna_llama_use_cuda_plan(m, a->gpu_expert_cache_mib << 20, dev_ids, n_devs, has_ratios ? split_ratios : NULL, err, sizeof(err))) {
            fprintf(stderr, "--device %s: %s\n", a->device, err);
            vitna_llama_free(m);
            return false;
        }
    }
    if (wants_cuda(a) && m->cfg.n_experts && a->gpu_kv_layers < 0 && vitna_llama_gpu_kv_layers(m) < m->cfg.n_layers) {
        fprintf(stderr, "The GPU has room for the key-value cache of %zu of the model's %zu layers at --ctx %zu; the others' is in page-locked "
                "host memory.\n", vitna_llama_gpu_kv_layers(m), m->cfg.n_layers, m->ctx);
    }
    if (a->cpu_experts && !vitna_llama_cpu_experts(m, a->cpu_experts, err, sizeof(err))) {
        fprintf(stderr, "--cpu-experts: %s\n", err);
        vitna_llama_free(m);
        return false;
    }
    /* For tests only: VITNA_TEST_NO_ROWS=1 makes a mixture of experts on the
     * GPU run every token alone, where it would run several together as rows
     * (a prompt's tokens, drafted tokens, requests at once), so that a test
     * can compare the two byte for byte. */
    const char* no_rows = getenv("VITNA_TEST_NO_ROWS");
    if (no_rows && strcmp(no_rows, "1") == 0) {
        vitna_llama_no_rows(m);
        fprintf(stderr, "VITNA_TEST_NO_ROWS is set, for a test: a mixture of experts on the GPU runs every token alone.\n");
    }
    /* For tests only: VITNA_TEST_LONG_FROM=n gives rows attending to more
     * than n positions a long context's attention (gate A10), so that short
     * prompts can check it against the reference, and rows against steps. */
    /* For tests only: VITNA_TEST_FAST_ROWS=n, with --precision fast, takes
     * passes of n rows or more through its tiled products. */
    const char* fast_rows = getenv("VITNA_TEST_FAST_ROWS");
    if (fast_rows && *fast_rows && a->fast) {
        vitna_llama_test_fast_rows(m, (size_t)strtoull(fast_rows, NULL, 10));
        fprintf(stderr, "VITNA_TEST_FAST_ROWS is set, for a test: passes of %s rows or more take --precision fast's tiled products.\n",
                fast_rows);
    }
    const char* long_from = getenv("VITNA_TEST_LONG_FROM");
    if (long_from && *long_from && wants_cuda(a) && m->cfg.n_experts) {
        vitna_llama_test_long_from(m, (size_t)strtoull(long_from, NULL, 10));
        fprintf(stderr, "VITNA_TEST_LONG_FROM is set, for a test: rows attending to more than %s positions take a long context's attention.\n",
                long_from);
    }
    if (!arm_test_failure(m)) {
        vitna_llama_free(m);
        return false;
    }
    return true;
}

/* For tests of a mixture of experts (vitna_llama_trace_routing). Each file
 * holds positions x layers x n rows, little-endian, for the positions a
 * command runs from the first: --router-out writes every layer's router
 * logits (n = experts, float32), --experts-out the experts the router chose
 * (n = experts per token, int32, the highest scoring first), and
 * --experts-in reads experts to send the tokens through instead, for as
 * many positions as it holds (int32, each row distinct experts in range). */
typedef struct {
    float* logits;
    int32_t* chosen;
    int32_t* pin;
    size_t positions;
} routing_io_t;

static void routing_free(routing_io_t* r) {
    free(r->logits);
    free(r->chosen);
    free(r->pin);
    memset(r, 0, sizeof(*r));
}

static bool routing_begin(const args_t* a, vitna_llama_t* m, size_t positions, routing_io_t* r) {
    memset(r, 0, sizeof(*r));
    if (!a->router_out && !a->experts_out && !a->experts_in) return true;
    const vitna_llama_config_t* c = &m->cfg;
    if (!c->n_experts) {
        fprintf(stderr, "--router-out, --experts-out and --experts-in need a model with a mixture of experts\n");
        return false;
    }
    const size_t row = c->n_layers * c->n_experts_used; /* experts per position */
    r->positions = positions;
    if ((a->router_out && !(r->logits = (float*)calloc(positions * c->n_layers * c->n_experts, sizeof(float)))) ||
        (a->experts_out && !(r->chosen = (int32_t*)calloc(positions * row, sizeof(int32_t))))) {
        fprintf(stderr, "out of memory\n");
        routing_free(r);
        return false;
    }
    size_t pinned = 0;
    if (a->experts_in) {
        size_t len = 0;
        unsigned char* bytes = (unsigned char*)vitna_read_file(a->experts_in, &len);
        if (!bytes || len == 0 || len % (row * 4) != 0) {
            fprintf(stderr, "--experts-in: %s is not positions x %zu layers x %zu experts of int32\n", a->experts_in, c->n_layers,
                    c->n_experts_used);
            free(bytes);
            return false;
        }
        pinned = len / (row * 4);
        r->pin = (int32_t*)malloc(pinned * row * sizeof(int32_t));
        bool ok = r->pin != NULL;
        for (size_t i = 0; ok && i < pinned * row; i++) {
            const unsigned char* b = bytes + i * 4;
            r->pin[i] = (int32_t)((uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 | (uint32_t)b[3] << 24);
            ok = r->pin[i] >= 0 && (size_t)r->pin[i] < c->n_experts;
            /* Distinct within the experts of one layer at one position. */
            for (size_t j = i - i % c->n_experts_used; ok && j < i; j++) ok = r->pin[j] != r->pin[i];
            if (!ok) fprintf(stderr, "--experts-in: value %zu is out of range or repeats an expert of its layer\n", i);
        }
        free(bytes);
        if (!ok) {
            routing_free(r);
            return false;
        }
    }
    vitna_llama_trace_routing(m, r->logits, r->chosen, positions, r->pin, pinned);
    return true;
}

/* Write the routing of the first ran positions, and free the buffers. */
static bool routing_end(const args_t* a, vitna_llama_t* m, routing_io_t* r, size_t ran) {
    vitna_llama_trace_routing(m, NULL, NULL, 0, NULL, 0);
    const vitna_llama_config_t* c = &m->cfg;
    if (ran > r->positions) ran = r->positions;
    bool ok = true;
    const struct { const char* path; const void* data; size_t n; } outs[] = {
        { a->router_out, r->logits, ran * c->n_layers * c->n_experts },
        { a->experts_out, r->chosen, ran * c->n_layers * c->n_experts_used },
    };
    for (size_t i = 0; i < 2; i++) {
        if (!outs[i].path || !outs[i].data) continue;
        FILE* f = fopen(outs[i].path, "wb");
        if (!f || fwrite(outs[i].data, 4, outs[i].n, f) != outs[i].n) {
            fprintf(stderr, "cannot write %s\n", outs[i].path);
            ok = false;
        }
        if (f) fclose(f);
    }
    routing_free(r);
    return ok;
}

/* Say why the step for token at position pos did not run, naming only what
 * the engine knows: the token is outside the vocabulary, as --ids allows; the
 * position is past the key-value cache; or else the forward pass failed
 * there, for the reason the model printed first (a GPU error, an expert the
 * drive did not give, VITNA_TEST_FAIL_STEP). After a GPU error CUDA calls
 * sticky, the device can run nothing more in this process (device_lost), and
 * the line says that too. */
static void step_failed(const vitna_llama_t* m, int32_t token, size_t pos) {
    if (token < 0 || (size_t)token >= m->cfg.vocab) {
        fprintf(stderr, "token %d at position %zu is outside the model's vocabulary, ids 0 to %zu\n", token, pos, m->cfg.vocab - 1);
    } else if (pos >= m->ctx) {
        fprintf(stderr, "the key-value cache is full at %zu positions; --ctx sets how many it holds, up to the model's maximum of %zu\n",
                m->ctx, m->cfg.max_positions);
    } else if (m->device_lost) {
        fprintf(stderr, "the forward pass failed at position %zu, and the GPU can run nothing more in this process after this error: %s\n",
                pos, m->device_error);
    } else {
        fprintf(stderr, "the forward pass failed at position %zu\n", pos);
    }
}

static int cmd_logits(const args_t* a) {
    if (!a->model || !a->out) { fprintf(stderr, "--model <dir> and --out <file> are required\n"); return 1; }
    vitna_tokenizer_t* tok = a->ids ? NULL : load_tokenizer(a->model);
    if (!a->ids && !tok) return 1;
    vitna_token_list_t ids = {0};
    int rc = 1;
    vitna_llama_t m;
    routing_io_t routing;
    if (prompt_ids(a, tok, &ids) && load_model(a, &m)) {
        /* Every position's logits, up to 256 positions at a time. */
        const size_t chunk = 256, V = m.cfg.vocab;
        FILE* f = fopen(a->out, "wb");
        float* rows = (float*)malloc(chunk * V * sizeof(float));
        if (!f || !rows) {
            fprintf(stderr, "cannot write %s\n", a->out);
        } else if (routing_begin(a, &m, ids.count, &routing)) {
            rc = 0;
            for (size_t t = 0; t < ids.count && rc == 0; t += chunk) {
                const size_t n = ids.count - t < chunk ? ids.count - t : chunk;
                const size_t ran = vitna_llama_steps(&m, 0, ids.ids + t, n, rows, n);
                if (ran < n) {
                    step_failed(&m, ids.ids[t + ran], t + ran);
                    rc = 1;
                } else if (fwrite(rows, sizeof(float), n * V, f) != n * V) {
                    fprintf(stderr, "cannot write %s\n", a->out);
                    rc = 1;
                }
            }
            if (!routing_end(a, &m, &routing, m.past[0])) rc = 1;
        }
        if (f) fclose(f);
        free(rows);
        vitna_llama_free(&m);
    }
    vitna_token_list_free(&ids);
    vitna_tokenizer_free(tok);
    return rc;
}

/* One new token from a row of logits, as generate takes every one: the row
 * to --logits-out, the choice, the list, the callback. Returns 1 to go on, 0
 * to stop (a special token under --stop-at-special), -1 on an error. */
static int take_token(const args_t* a, const vitna_tokenizer_t* tok, vitna_sampler_t* sampler, const float* row, size_t V, FILE* logits_out,
                      vitna_token_list_t* out, void (*on_token)(const vitna_tokenizer_t*, int32_t), int32_t* chosen) {
    if (logits_out && fwrite(row, sizeof(float), V, logits_out) != V) {
        fprintf(stderr, "cannot write the logits\n");
        return -1;
    }
    const int32_t next = vitna_sample(sampler, row, &a->sampling);
    if (!vitna_token_list_push(out, next)) return -1;
    if (on_token) on_token(tok, next);
    *chosen = next;
    return a->stop_at_special && tok && vitna_tokenizer_is_special(tok, next) ? 0 : 1;
}

/* Prefill the prompt, then choose max_new tokens one at a time. Calls
 * on_token after each, and writes each step's logits to logits_out. */
static int generate(const args_t* a, vitna_llama_t* m, const vitna_tokenizer_t* tok, const vitna_token_list_t* prompt,
                    vitna_token_list_t* out, FILE* logits_out, void (*on_token)(const vitna_tokenizer_t*, int32_t)) {
    const size_t V = m->cfg.vocab;
    /* With --speculate k, each token taken is followed by up to k drafted
     * ones, checked in one call of vitna_llama_steps_exact: as many as a pass
     * takes on a GPU; on the CPU as asked, a step at a time. */
    size_t k = a->speculate;
    const size_t pass_max = vitna_llama_exact_max(m);
    if (k && pass_max > 1 && k > pass_max - 1) k = pass_max - 1;
    float* row = (float*)malloc(V * sizeof(float));
    float* rows = k ? (float*)malloc((k + 1) * V * sizeof(float)) : NULL;
    int32_t* pass = k ? (int32_t*)malloc((k + 1) * sizeof(int32_t)) : NULL;
    int32_t* text = k ? (int32_t*)malloc((prompt->count + a->max_new + 1) * sizeof(int32_t)) : NULL;
    vitna_sampler_t sampler;
    if (!row || (k && (!rows || !pass || !text)) || !vitna_sampler_init(&sampler, V, a->sampling.seed)) {
        free(row);
        free(rows);
        free(pass);
        free(text);
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    size_t text_len = 0;
    if (k) {
        memcpy(text, prompt->ids, prompt->count * sizeof(int32_t));
        text_len = prompt->count;
    }
    size_t passes = 0, drafted = 0, accepted = 0; /* for --timing */
    vitna_drafter_t drafter; /* drafts as the API does (vitna_drafter_t) */
    vitna_drafter_init(&drafter, k);
    int rc = 0;
    const double t_prompt = vitna_time_ms();
    const size_t ran = vitna_llama_steps(m, 0, prompt->ids, prompt->count, row, 1);
    if (ran < prompt->count) {
        step_failed(m, prompt->ids[ran], ran);
        rc = 1;
    }
    const double t_first = vitna_time_ms();
    double t_after_first = t_first;

    /* The first new token, from the prompt's logits. */
    int32_t t = 0;
    int go = rc == 0 && a->max_new > 0 ? take_token(a, tok, &sampler, row, V, logits_out, out, on_token, &t) : 0;
    t_after_first = vitna_time_ms();
    if (go < 0) rc = 1;
    if (k && go >= 0) text[text_len++] = t;

    /* Then each token t taken needs the logits after it: from a step, or from
     * a pass over t and the tokens drafted after it, whose rows serve while
     * the choices agree with the drafts. Every row is the one a step would
     * give, and every choice is taken from it in turn, so the reply is the
     * same with or without drafts. */
    while (go > 0 && out->count < a->max_new) {
        size_t d = 0;
        if (k) {
            d = vitna_drafter_draft(&drafter, text, text_len, pass + 1);
            const size_t left = a->max_new - out->count; /* choices still to take, 1 or more */
            if (d > left - 1) d = left - 1;
            if (m->past[0] + d + 1 > m->ctx) d = m->past[0] + 1 < m->ctx ? m->ctx - m->past[0] - 1 : 0;
        }
        if (d == 0) {
            if (!vitna_llama_step(m, 0, t, row)) {
                step_failed(m, t, m->past[0]);
                rc = 1;
                break;
            }
            go = take_token(a, tok, &sampler, row, V, logits_out, out, on_token, &t);
            if (go < 0) rc = 1;
            if (k && go >= 0) text[text_len++] = t;
            continue;
        }
        pass[0] = t;
        passes++;
        drafted += d;
        const size_t start = m->past[0];
        if (vitna_llama_steps_exact(m, 0, pass, d + 1, rows) < d + 1) {
            /* The rows before m->past[0] ran; the one there did not. */
            step_failed(m, pass[m->past[0] - start], m->past[0]);
            rc = 1;
            break;
        }
        for (size_t i = 0; i <= d; i++) {
            int32_t u = 0;
            go = take_token(a, tok, &sampler, rows + i * V, V, logits_out, out, on_token, &u);
            if (go < 0) {
                rc = 1;
                break;
            }
            text[text_len++] = u;
            /* The next row is ready while u is the next draft. Otherwise the
             * pass's positions after pass[i] held drafts not taken: forget them. */
            if (go > 0 && out->count < a->max_new && i < d && u == pass[i + 1]) {
                accepted++;
                continue;
            }
            vitna_drafter_taken(&drafter, i);
            vitna_llama_truncate(m, 0, start + i + 1);
            t = u;
            break;
        }
    }
    /* Each token after the first new one cost one forward step and one choice. */
    if (a->timing && rc == 0 && out->count > 1) {
        const double ms = vitna_time_ms() - t_after_first;
        fprintf(stderr, "timing: %zu prompt tokens in %.3f ms; %zu tokens after the first new one in %.3f ms, %.4f ms each\n",
                prompt->count, t_first - t_prompt, out->count - 1, ms, ms / (double)(out->count - 1));
        if (k) fprintf(stderr, "speculation: %zu passes, %zu tokens drafted, %zu of them taken\n", passes, drafted, accepted);
        char report[768];
        if (*vitna_llama_stream_report(m, report, sizeof(report))) fprintf(stderr, "%s\n", report);
        if (*vitna_llama_gpu_report(m, report, sizeof(report))) fprintf(stderr, "%s\n", report);
    }
    vitna_sampler_free(&sampler);
    free(row);
    free(rows);
    free(pass);
    free(text);
    return rc;
}

static void append_bytes(unsigned char** buf, size_t* len, size_t* cap, const unsigned char* p, size_t n) {
    if (*len + n > *cap) {
        size_t c = *cap ? *cap : 256;
        while (c < *len + n) c *= 2;
        unsigned char* g = (unsigned char*)realloc(*buf, c);
        if (!g) return;
        *buf = g;
        *cap = c;
    }
    memcpy(*buf + *len, p, n);
    *len += n;
}

static int cmd_generate(const args_t* a) {
    if (!a->model) { fprintf(stderr, "--model <dir> is required\n"); return 1; }
    vitna_tokenizer_t* tok = load_tokenizer(a->model);
    if (!tok) return 1;
    binary_stdio();
    vitna_token_list_t prompt = {0}, out = {0};
    int rc = 1;
    vitna_llama_t m;
    routing_io_t routing;
    if (prompt_ids(a, tok, &prompt) && load_model(a, &m)) {
        FILE* lf = a->logits_out ? fopen(a->logits_out, "wb") : NULL;
        if (a->logits_out && !lf) {
            fprintf(stderr, "cannot write %s\n", a->logits_out);
        } else if (routing_begin(a, &m, prompt.count + a->max_new, &routing)) {
            rc = generate(a, &m, tok, &prompt, &out, lf, NULL);
            /* The prompt's positions, then those of the new tokens that went back through the model. */
            if (!routing_end(a, &m, &routing, m.past[0])) rc = 1;
        }
        if (lf) fclose(lf);
        vitna_llama_free(&m);
    }
    if (rc == 0) {
        unsigned char* text = NULL;
        size_t len = 0, cap = 0;
        for (size_t i = 0; i < out.count; i++) {
            size_t n;
            const unsigned char* b = vitna_tokenizer_token_bytes(tok, out.ids[i], &n);
            if (b) append_bytes(&text, &len, &cap, b, n);
        }
        printf("{\"prompt_ids\":");
        print_ids(stdout, prompt.ids, prompt.count);
        printf(",\"ids\":");
        print_ids(stdout, out.ids, out.count);
        printf(",\"text\":");
        print_json_string(stdout, text ? text : (const unsigned char*)"", len);
        printf("}\n");
        free(text);
    }
    vitna_token_list_free(&prompt);
    vitna_token_list_free(&out);
    vitna_tokenizer_free(tok);
    fflush(stdout);
    return rc;
}

static void print_token(const vitna_tokenizer_t* tok, int32_t id) {
    size_t n;
    const unsigned char* b = vitna_tokenizer_token_bytes(tok, id, &n);
    if (b && !vitna_tokenizer_is_special(tok, id)) {
        fwrite(b, 1, n, stdout);
        fflush(stdout);
    }
}

static int cmd_run(args_t* a) {
    if (!a->model || !a->prompt) { fprintf(stderr, "--model <dir> and --prompt <text> are required\n"); return 1; }
    vitna_tokenizer_t* tok = load_tokenizer(a->model);
    if (!tok) return 1;
#if defined(VITNA_OS_WINDOWS)
    SetConsoleOutputCP(65001); /* UTF-8 */
#endif
    a->stop_at_special = true;
    vitna_token_list_t prompt = {0}, out = {0};
    int rc = 1;
    vitna_llama_t m;
    if (prompt_ids(a, tok, &prompt) && load_model(a, &m)) {
        fputs(a->prompt, stdout);
        rc = generate(a, &m, tok, &prompt, &out, NULL, print_token);
        fputc('\n', stdout);
        vitna_llama_free(&m);
    }
    vitna_token_list_free(&prompt);
    vitna_token_list_free(&out);
    vitna_tokenizer_free(tok);
    return rc;
}

static int cmd_info(const char* model_path) {
    if (!model_path) {
        fprintf(stderr, "Error: --model <path> is required\n");
        return 1;
    }

    vitna_safetensors_t st;
    char err[256];
    if (!vitna_safetensors_open_ex(model_path, &st, err, sizeof(err))) {
        fprintf(stderr, "Failed to open safetensors file: %s\n", err);
        return 1;
    }

    printf("Safetensors model: %s\n", model_path);
    printf("Header size: %llu bytes\n", (unsigned long long)st.header_len);
    printf("Tensor count: %zu\n\n", st.tensor_count);

    for (size_t i = 0; i < st.tensor_count && i < 25; i++) {
        const vitna_tensor_desc_t* t = &st.tensors[i];
        printf("  [%3zu] %-50s %-4s shape: [", i, t->name, vitna_dtype_name(t->dtype));
        for (size_t d = 0; d < t->ndim; d++) {
            printf("%zu%s", t->shape[d], (d + 1 < t->ndim) ? ", " : "");
        }
        printf("] offsets: [%llu..%llu]\n",
            (unsigned long long)t->offset_begin,
            (unsigned long long)t->offset_end
        );
    }
    if (st.tensor_count > 25) {
        printf("  ... and %zu more tensors\n", st.tensor_count - 25);
    }

    vitna_safetensors_close(&st);
    return 0;
}

/* weights-sha256: the SHA-256 of each tensor's values as the engine widens
 * them to float32, little-endian and row-major, under the Hugging Face name;
 * a layer's experts one after another under the name of their stack
 * (model.layers.<l>.mlp.experts.gate_proj.weight). reference/record_gguf.py
 * writes the same digests for gguf-py's widening, so equal digests mean the
 * engine computes with the bits the reference was recorded on. With
 * --device cuda the matrices are widened by the GPU's kernels instead, every
 * way they read weights (vitna_llama_widen_on_gpu), and the model is loaded
 * on the CPU, since only its matrices are wanted. */
typedef struct {
    bool gpu;
    float* row;          /* a row, on the CPU */
    float* whole;        /* a whole matrix, from the GPU */
    size_t whole_cap;
    bool failed;
} widener_t;

static void hash_rows(vitna_sha256_ctx_t* h, const vitna_matrix_t* w, widener_t* x) {
    if (x->failed) return;
    if (x->gpu) {
        const size_t n = w->rows * w->cols;
        if (n > x->whole_cap) {
            free(x->whole);
            x->whole = (float*)malloc(n * sizeof(float));
            x->whole_cap = x->whole ? n : 0;
        }
        char err[512];
        if (!x->whole) {
            fprintf(stderr, "out of memory\n");
            x->failed = true;
        } else if (!vitna_llama_widen_on_gpu(w, x->whole, err, sizeof(err))) {
            fprintf(stderr, "--device cuda: %s\n", err);
            x->failed = true;
        } else {
            vitna_sha256_update(h, x->whole, n * sizeof(float));
        }
        return;
    }
    const size_t rb = (size_t)vitna_row_bytes(w->dtype, w->cols);
    for (size_t r = 0; r < w->rows; r++) {
        vitna_to_f32((const char*)w->data + r * rb, w->dtype, x->row, w->cols);
        vitna_sha256_update(h, x->row, w->cols * sizeof(float));
    }
}

/* The digests so far, printed only once every one is known, so a run that
 * fails part way prints none. */
static vitna_strbuf_t digests_out;

static void print_digest(bool* first, const char* name, vitna_sha256_ctx_t* h) {
    char hex[65];
    vitna_sha256_final_hex(h, hex);
    vitna_sb_printf(&digests_out, "%s\n  \"%s\": \"%s\"", *first ? "{" : ",", name, hex);
    *first = false;
}

static void print_matrix(bool* first, const char* name, const vitna_matrix_t* w, widener_t* x) {
    vitna_sha256_ctx_t h;
    vitna_sha256_init(&h);
    hash_rows(&h, w, x);
    print_digest(first, name, &h);
}

static void print_digest_floats(bool* first, const char* name, const float* v, size_t n) {
    vitna_sha256_ctx_t h;
    vitna_sha256_init(&h);
    vitna_sha256_update(&h, v, n * sizeof(float));
    print_digest(first, name, &h);
}

static int cmd_weights_sha256(const args_t* a) {
    if (!a->model) { fprintf(stderr, "--model <dir> is required\n"); return 1; }
    widener_t x = { 0 };
    args_t on_cpu = *a;
    if (a->device && strcmp(a->device, "cuda") == 0) {
        x.gpu = true;
        on_cpu.device = NULL;
    }
    vitna_llama_t m;
    if (!load_model(&on_cpu, &m)) return 1;
    const vitna_llama_config_t* c = &m.cfg;
    size_t widest = c->hidden;
    if (c->intermediate > widest) widest = c->intermediate;
    if (c->dense_intermediate > widest) widest = c->dense_intermediate;
    if (c->shared_intermediate > widest) widest = c->shared_intermediate;
    if (c->n_heads * c->head_dim > widest) widest = c->n_heads * c->head_dim;
    float* row = (float*)malloc(widest * sizeof(float));
    if (!row) { vitna_llama_free(&m); fprintf(stderr, "out of memory\n"); return 1; }
    x.row = row;
    vitna_sb_init(&digests_out);
    bool first = true;
    char name[256];
    print_matrix(&first, "model.embed_tokens.weight", &m.embed, &x);
    if (m.lm_head.data != m.embed.data) print_matrix(&first, "lm_head.weight", &m.lm_head, &x);
    print_digest_floats(&first, "model.norm.weight", m.final_norm, c->hidden);
    for (size_t l = 0; l < c->n_layers; l++) {
        const vitna_llama_layer_t* L = &m.layers[l];
#define NAMED(suffix) (snprintf(name, sizeof(name), "model.layers.%zu.%s", l, suffix), name)
        print_digest_floats(&first, NAMED("input_layernorm.weight"), L->attn_norm, c->hidden);
        print_digest_floats(&first, NAMED("post_attention_layernorm.weight"), L->mlp_norm, c->hidden);
        print_matrix(&first, NAMED("self_attn.q_proj.weight"), &L->q, &x);
        print_matrix(&first, NAMED("self_attn.k_proj.weight"), &L->k, &x);
        print_matrix(&first, NAMED("self_attn.v_proj.weight"), &L->v, &x);
        print_matrix(&first, NAMED("self_attn.o_proj.weight"), &L->o, &x);
        if (c->qk_norm) {
            /* A head's weights, shared by every head, or all the heads' (model.h). */
            print_digest_floats(&first, NAMED("self_attn.q_norm.weight"), L->q_norm, c->qk_norm_per_head ? c->head_dim : c->n_heads * c->head_dim);
            print_digest_floats(&first, NAMED("self_attn.k_norm.weight"), L->k_norm, c->qk_norm_per_head ? c->head_dim : c->n_kv_heads * c->head_dim);
        }
        if (L->is_moe) {
            print_matrix(&first, NAMED("mlp.gate.weight"), &L->router, &x);
            static const char* parts[] = { "gate_proj", "up_proj", "down_proj" };
            for (int p = 0; p < 3; p++) {
                vitna_sha256_ctx_t h;
                vitna_sha256_init(&h);
                for (size_t e = 0; e < c->n_experts; e++) {
                    const vitna_expert_t* ex = &L->experts[e];
                    hash_rows(&h, p == 0 ? &ex->gate : p == 1 ? &ex->up : &ex->down, &x);
                }
                snprintf(name, sizeof(name), "model.layers.%zu.mlp.experts.%s.weight", l, parts[p]);
                print_digest(&first, name, &h);
            }
            if (L->has_shared_expert) {
                print_matrix(&first, NAMED("mlp.shared_expert.gate_proj.weight"), &L->shared_expert.gate, &x);
                print_matrix(&first, NAMED("mlp.shared_expert.up_proj.weight"), &L->shared_expert.up, &x);
                print_matrix(&first, NAMED("mlp.shared_expert.down_proj.weight"), &L->shared_expert.down, &x);
                if (L->has_shared_gate) print_matrix(&first, NAMED("mlp.shared_expert_gate.weight"), &L->shared_gate, &x);
            }
        } else {
            print_matrix(&first, NAMED("mlp.gate_proj.weight"), &L->gate, &x);
            print_matrix(&first, NAMED("mlp.up_proj.weight"), &L->up, &x);
            print_matrix(&first, NAMED("mlp.down_proj.weight"), &L->down, &x);
        }
#undef NAMED
    }
    if (!x.failed) printf("%s\n}\n", digests_out.data);
    vitna_sb_free(&digests_out);
    free(row);
    free(x.whole);
    vitna_llama_free(&m);
    return x.failed ? 1 : 0;
}

/* expert-check: experts of a mixture run on the GPU as a step runs them and
 * on the CPU in the GPU's order (warp.h), for residuals made up here, with
 * the normalized input the GPU computed; the activations and the outputs
 * must be the same bits. --count experts (64 by default), spread over the
 * layers; layers times experts takes every one. Prints JSON, and exits 1 if
 * any differs. */
static int cmd_expert_check(const args_t* a) {
    if (!a->model) { fprintf(stderr, "--model <dir> is required\n"); return 1; }
    if (!a->device || strcmp(a->device, "cuda") != 0) { fprintf(stderr, "expert-check compares the CPU with the GPU: --device cuda is required\n"); return 1; }
    args_t on_cpu = *a;
    on_cpu.device = NULL;
    vitna_llama_t m;
    if (!load_model(&on_cpu, &m)) return 1;
    const vitna_llama_config_t* c = &m.cfg;
    if (!c->n_experts) { vitna_llama_free(&m); fprintf(stderr, "this model has no experts\n"); return 1; }
    const size_t H = c->hidden, I = c->intermediate, n = a->count ? a->count : 64;
    float* x = (float*)malloc(H * sizeof(float));
    float* xs = (float*)malloc(H * sizeof(float));
    float* act = (float*)malloc(I * sizeof(float));
    float* y = (float*)malloc(H * sizeof(float));
    float* mine = (float*)malloc((H + 2 * I) * sizeof(float));
    int status = 0;
    size_t act_equal = 0, y_equal = 0;
    if (!x || !xs || !act || !y || !mine) { fprintf(stderr, "out of memory\n"); status = 1; }
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; status == 0 && i < n; i++) {
        /* Layer after layer, and in each an odd stride through the experts,
         * so that layers times experts checks take every expert once. */
        const size_t l = i % c->n_layers, e = ((i / c->n_layers) * 37) % c->n_experts;
        /* A residual of a plausible size, the same every run. */
        for (size_t j = 0; j < H; j++) {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            x[j] = (float)((double)(rng >> 40) / (double)(1ull << 24) * 4.0 - 2.0);
        }
        char err[512];
        if (!vitna_llama_expert_on_gpu(&m, l, e, x, xs, act, y, err, sizeof(err))) {
            fprintf(stderr, "--device cuda: %s\n", err);
            status = 1;
            break;
        }
        const vitna_expert_t* ex = &m.layers[l].experts[e];
        if (!vitna_warp_expert(ex->gate.data, ex->up.data, ex->down.data, ex->gate.dtype, ex->down.dtype, H, I, xs, mine, mine + H)) {
            fprintf(stderr, "out of memory\n");
            status = 1;
            break;
        }
        const bool a_ok = memcmp(mine + H, act, I * sizeof(float)) == 0;
        const bool y_ok = memcmp(mine, y, H * sizeof(float)) == 0;
        act_equal += a_ok;
        y_equal += y_ok;
        if (!a_ok || !y_ok) {
            size_t at = 0;
            while (at < H && mine[at] == y[at]) at++;
            fprintf(stderr, "layer %zu expert %zu: the CPU's %s differs from the GPU's%s\n", l, e, a_ok ? "output" : "activation",
                    a_ok ? "" : " (and so its output)");
            if (a_ok && at < H) fprintf(stderr, "  first at %zu: %.9g on the CPU, %.9g on the GPU\n", at, mine[at], y[at]);
        }
    }
    if (status == 0) {
        printf("{\"experts\": %zu, \"activations_equal\": %zu, \"outputs_equal\": %zu, \"cpu_path\": \"%s\"}\n", n, act_equal, y_equal,
               vitna_warp_path(H));
        if (act_equal != n || y_equal != n) status = 1;
    }
    free(x);
    free(xs);
    free(act);
    free(y);
    free(mine);
    vitna_llama_free(&m);
    return status;
}

/* read-experts: every expert of a mixture read once through the expert
 * cache, with nothing computed: how fast this drive feeds --expert-cache. */
static int cmd_read_experts(const args_t* a) {
    if (!a->model) { fprintf(stderr, "--model <dir> is required\n"); return 1; }
    args_t b = *a;
    if (!b.expert_cache_mib) b.expert_cache_mib = 512;
    vitna_llama_t m;
    if (!load_model(&b, &m)) return 1;
    double mib = 0, ms = 0;
    const bool ok = vitna_llama_read_experts(&m, &mib, &ms);
    if (ok) {
        printf("read %.1f MiB of experts in %.0f ms: %.0f MB/s, through a cache of %zu MiB\n", mib, ms, mib * 1.048576 / (ms / 1000.0),
               b.expert_cache_mib);
    } else {
        fprintf(stderr, "reading the experts failed\n");
    }
    vitna_llama_free(&m);
    return ok ? 0 : 1;
}

static int cmd_bench(int iterations) {
    vitna_simd_capabilities_t caps = vitna_detect_simd_capabilities();
    printf("int4 matrix-vector kernel, 2048 x 2048, synthetic weights, %d iterations\n", iterations);
    printf("CPU features detected: AVX2 %s, AVX-512F %s, NEON %s, FMA %s\n",
        caps.has_avx2 ? "yes" : "no",
        caps.has_avx512 ? "yes" : "no",
        caps.has_neon ? "yes" : "no",
        caps.has_fma ? "yes" : "no"
    );
    double t0 = vitna_time_ms();

    /* Time the int4 GEMV kernel on constant synthetic weights. This measures
     * one kernel on this machine; it says nothing about running a model. */
    const size_t rows = 2048;
    const size_t cols = 2048;
    size_t packed_bytes = (rows * cols) / 2;
    uint8_t* packed_w = (uint8_t*)vitna_aligned_alloc(64, packed_bytes);
    float* scales = (float*)vitna_aligned_alloc(64, (rows * cols / 128) * sizeof(float));
    float* x = (float*)vitna_aligned_alloc(64, cols * sizeof(float));
    float* y = (float*)vitna_aligned_alloc(64, rows * sizeof(float));

    if (packed_w && scales && x && y) {
        memset(packed_w, 0x88, packed_bytes);
        for (size_t i = 0; i < cols; i++) x[i] = 1.0f;
        for (size_t i = 0; i < (rows * cols / 128); i++) scales[i] = 0.05f;

        for (int it = 0; it < iterations; it++) {
            vitna_gemv_int4(packed_w, scales, 128, x, y, rows, cols);
        }
    }

    vitna_aligned_free(packed_w);
    vitna_aligned_free(scales);
    vitna_aligned_free(x);
    vitna_aligned_free(y);

    double t1 = vitna_time_ms();
    printf("%d int4 matrix-vector products in %.2f ms (%.2f per second)\n",
        iterations, t1 - t0, (iterations / ((t1 - t0) / 1000.0))
    );
    return 0;
}

/* The last path component of dir, without trailing slashes: the default model id. */
static void dir_basename(const char* dir, char* out, size_t n) {
    size_t end = strlen(dir);
    while (end > 0 && (dir[end - 1] == '/' || dir[end - 1] == '\\')) end--;
    size_t start = end;
    while (start > 0 && dir[start - 1] != '/' && dir[start - 1] != '\\') start--;
    size_t len = end - start < n - 1 ? end - start : n - 1;
    memcpy(out, dir + start, len);
    out[len] = '\0';
}

/* serve with an embedding or reranker model: /v1/embeddings and /v1/rerank, on CPU or GPU. */
static int serve_encoder(const args_t* a, vitna_server_config_t* cfg) {
    if (a->threads == SIZE_MAX) { fprintf(stderr, "--threads takes a number of threads from 1\n"); return 1; }
    if (a->speculate || a->parallel || a->ctx || a->expert_cache_mib) {
        fprintf(stderr, "an encoder or reranker model takes none of --speculate, --parallel, --ctx or --expert-cache\n");
        return 1;
    }
    vitna_tokenizer_t* tok = load_tokenizer(a->model);
    if (!tok) return 1;
    if (!encoder_tokenizer_ok(tok)) {
        fprintf(stderr, "%s: an encoder or reranker model needs a WordPiece or Unigram tokenizer\n", a->model);
        vitna_tokenizer_free(tok);
        return 1;
    }
    vitna_encoder_t e;
    char err[512];
    if (!vitna_encoder_load(&e, a->model, a->threads, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        vitna_tokenizer_free(tok);
        return 1;
    }
    if (!attach_encoder_gpu(a, &e)) {
        vitna_encoder_free(&e);
        vitna_tokenizer_free(tok);
        return 1;
    }
    /* One pass before serving reads every weight once, so the first request
     * is not the one that waits for the checkpoint to come in from the drive. */
    vitna_token_list_t warm = {0}, warm_tids = {0};
    if (e.cfg.is_reranker) {
        float warm_score = 0.0f;
        if (vitna_tokenizer_encode_pair(tok, "", 0, "", 0, &warm, &warm_tids) && warm.count > 0 && warm.count <= e.cfg.max_tokens) {
            const int32_t* row = warm.ids;
            const int32_t* trow = warm_tids.ids;
            vitna_encoder_rerank(&e, &row, e.cfg.type_vocab > 1 ? &trow : NULL, &warm.count, 1, &warm_score);
        }
    } else {
        float* warm_out = (float*)malloc(e.cfg.hidden * sizeof(float));
        if (warm_out && vitna_tokenizer_encode(tok, "", 0, &warm) && warm.count > 0 && warm.count <= e.cfg.max_tokens) {
            const int32_t* row = warm.ids;
            vitna_encoder_embed(&e, &row, &warm.count, 1, e.cfg.pooling, e.cfg.normalize, warm_out, NULL);
        }
        free(warm_out);
    }
    vitna_token_list_free(&warm);
    vitna_token_list_free(&warm_tids);
    char id[128];
    if (a->model_id) snprintf(id, sizeof(id), "%s", a->model_id);
    else dir_basename(a->model, id, sizeof(id));
    vitna_api_t* api = vitna_api_create_encoder(&e, tok, id[0] ? id : "model");
    int rc = 1;
    if (!api) {
        fprintf(stderr, "out of memory\n");
    } else {
        if (a->attest_checkpoint) {
            char sha[65], sha_err[512];
            const char* target = a->weights ? a->weights : a->model;
            if (!vitna_checkpoint_sha256(target, sha, sha_err, sizeof(sha_err)) ||
                !vitna_api_set_checkpoint_sha256(api, sha)) {
                fprintf(stderr, "checkpoint attestation failed: %s\n", sha_err);
                vitna_api_free(api);
                vitna_encoder_free(&e);
                vitna_tokenizer_free(tok);
                return 1;
            }
            printf("Attested checkpoint sha256: %s\n", sha);
        }
        if (e.cfg.is_reranker) {
            if (vitna_encoder_on_gpu(&e)) {
                printf("Loaded %s: a cross-encoder reranker, %zu layers, %zu dimensions, up to %zu tokens a pair, on %s.\n",
                       vitna_api_model_id(api), e.cfg.n_layers, e.cfg.hidden, e.cfg.max_tokens, vitna_encoder_device(&e));
            } else {
                printf("Loaded %s: a cross-encoder reranker, %zu layers, %zu dimensions, up to %zu tokens a pair, on %zu CPU threads (%s).\n",
                       vitna_api_model_id(api), e.cfg.n_layers, e.cfg.hidden, e.cfg.max_tokens, e.threads, vitna_encoder_path());
            }
        } else if (vitna_encoder_on_gpu(&e)) {
            printf("Loaded %s: an embedding model, %zu layers, %zu dimensions, %s pooling%s, up to %zu tokens a text, on %s.\n",
                   vitna_api_model_id(api), e.cfg.n_layers, e.cfg.hidden, e.cfg.pooling == VITNA_POOL_CLS ? "[CLS]" : "mean",
                   e.cfg.normalize ? ", normalized" : "", e.cfg.max_tokens, vitna_encoder_device(&e));
        } else {
            printf("Loaded %s: an embedding model, %zu layers, %zu dimensions, %s pooling%s, up to %zu tokens a text, on %zu CPU threads (%s).\n",
                   vitna_api_model_id(api), e.cfg.n_layers, e.cfg.hidden, e.cfg.pooling == VITNA_POOL_CLS ? "[CLS]" : "mean",
                   e.cfg.normalize ? ", normalized" : "", e.cfg.max_tokens, e.threads, vitna_encoder_path());
        }
        fflush(stdout);
        cfg->engine_ctx = api;
        rc = vitna_server_run(cfg);
        vitna_api_free(api);
    }
    vitna_encoder_free(&e);
    vitna_tokenizer_free(tok);
    return rc;
}

static int cmd_serve(const args_t* a) {
    if (a->parallel > PARALLEL_MAX) {
        fprintf(stderr, "--parallel takes a number of requests from 1 to %d\n", PARALLEL_MAX);
        return 1;
    }
    vitna_server_config_t cfg;
    cfg.port = a->port;
    cfg.bind_addr = a->host ? a->host : "127.0.0.1";
    cfg.engine_ctx = NULL;
    if (!a->model) return vitna_server_run(&cfg);
    if (vitna_encoder_wanted(a->model)) return serve_encoder(a, &cfg);

    vitna_tokenizer_t* tok = load_tokenizer(a->model);
    if (!tok) return 1;
    vitna_llama_t m;
    if (!load_model(a, &m)) {
        vitna_tokenizer_free(tok);
        return 1;
    }
    char id[128];
    if (a->model_id) snprintf(id, sizeof(id), "%s", a->model_id);
    else dir_basename(a->model, id, sizeof(id));
    vitna_api_t* api = vitna_api_create(&m, tok, id[0] ? id : "model");
    int rc = 1;
    if (!api) {
        fprintf(stderr, "out of memory\n");
    } else {
        if (a->attest_checkpoint) {
            char sha[65], sha_err[512];
            const char* target = a->weights ? a->weights : a->model;
            if (!vitna_checkpoint_sha256(target, sha, sha_err, sizeof(sha_err)) ||
                !vitna_api_set_checkpoint_sha256(api, sha)) {
                fprintf(stderr, "checkpoint attestation failed: %s\n", sha_err);
                vitna_api_free(api);
                vitna_llama_free(&m);
                vitna_tokenizer_free(tok);
                return 1;
            }
            printf("Attested checkpoint sha256: %s\n", sha);
        }
        vitna_api_set_prefix_cache(api, !a->no_prefix_cache);
        if (a->speculate && !vitna_api_set_speculate(api, a->speculate)) fprintf(stderr, "out of memory for --speculate; serving without it\n");
        /* For tests only: VITNA_TEST_NO_MASK_CACHE=1 makes JSON mode find
         * every mask anew, so tests/reuse-and-json.test.mjs can check that a
         * kept mask gives the same responses. */
        const char* no_mask_cache = getenv("VITNA_TEST_NO_MASK_CACHE");
        if (no_mask_cache && *no_mask_cache) {
            vitna_api_set_mask_cache(api, false);
            fprintf(stderr, "VITNA_TEST_NO_MASK_CACHE is set, for a test: JSON mode finds every mask anew.\n");
        }
        /* For tests only: VITNA_TEST_LOGITS=1 makes each response that is
         * not streamed name a hash of the logits its tokens were taken from,
         * so tests/parallel-serve.test.mjs can check that requests at once
         * leave every logit as it is alone, where the replies would hide a
         * change too small to move a token. */
        const char* test_logits = getenv("VITNA_TEST_LOGITS");
        if (test_logits && *test_logits) {
            vitna_api_set_test_logits(api, true);
            fprintf(stderr, "VITNA_TEST_LOGITS is set, for a test: each response names a hash of its logits.\n");
        }
        /* For tests only: VITNA_TEST_TEMPLATE=qwen3 writes conversations in
         * Qwen3's chat template and reads replies back as Qwen3's, whatever
         * the model, and VITNA_TEST_REPLY=1 takes a request's own
         * vitna_test_reply as its reply, so tests/api-surface.test.mjs can
         * drive tool calls and reasoning through every API on a model too
         * small to write them. */
        const char* test_template = getenv("VITNA_TEST_TEMPLATE");
        if (test_template && *test_template) {
            if (strcmp(test_template, "qwen3") != 0) {
                fprintf(stderr, "VITNA_TEST_TEMPLATE must be qwen3, not %s\n", test_template);
                vitna_api_free(api);
                vitna_llama_free(&m);
                vitna_tokenizer_free(tok);
                return 1;
            }
            vitna_api_set_qwen3_template(api, true);
            fprintf(stderr, "VITNA_TEST_TEMPLATE is set, for a test: conversations are written in Qwen3's chat template.\n");
        }
        const char* test_reply = getenv("VITNA_TEST_REPLY");
        if (test_reply && *test_reply) {
            vitna_api_set_test_reply(api, true);
            fprintf(stderr, "VITNA_TEST_REPLY is set, for a test: a request's vitna_test_reply is its reply.\n");
        }
        char device[400];
        printf("Loaded %s: %zu layers, %zu-token context, %s.\n", vitna_api_model_id(api), m.cfg.n_layers, m.ctx, vitna_llama_device(&m, device, sizeof(device)));
        cfg.engine_ctx = api;
        rc = vitna_server_run(&cfg);
        /* Only a new process can use the device again: say so to whatever
         * started this one. */
        if (vitna_api_lost(api)) rc = EXIT_DEVICE_LOST;
        vitna_api_free(api);
    }
    vitna_llama_free(&m);
    vitna_tokenizer_free(tok);
    return rc;
}

/* hardware, plan and verify, the installer's commands (install.h), with
 * options of their own: --dir, where the models go; --model, a model of the
 * catalogue; and for tests, --hardware, a file describing a machine to plan
 * for in place of this one (as hardware prints it), and --catalog, a
 * catalogue in place of the one built in. */
static int cmd_install(const char* cmd, int argc, char** argv) {
    binary_stdio(); /* a plan's lines end in a line feed alone, as the scripts that read them want */
    const char* dir = NULL;
    const char* model = NULL;
    const char* hardware = NULL;
    const char* catalog = NULL;
    for (int i = 2; i < argc; i++) {
        const char* o = argv[i];
        const char** slot = strcmp(o, "--dir") == 0        ? &dir
                            : strcmp(o, "--model") == 0    ? &model
                            : strcmp(o, "--hardware") == 0 ? &hardware
                            : strcmp(o, "--catalog") == 0  ? &catalog
                                                           : NULL;
        if (!slot || i + 1 >= argc) {
            fprintf(stderr, "%s takes --dir <dir>, --model <id>, --hardware <file> and --catalog <file>, not %s\n", cmd, o);
            return 1;
        }
        *slot = argv[++i];
    }
    const bool is_hardware = strcmp(cmd, "hardware") == 0, is_verify = strcmp(cmd, "verify") == 0;
    if (!dir && !is_hardware) {
        fprintf(stderr, "%s needs --dir, the directory the models go in\n", cmd);
        return 1;
    }
    if (is_verify && !model) {
        fprintf(stderr, "verify needs --model, the catalogue's model to check\n");
        return 1;
    }
    char err[1024];
    vitna_hardware_t hw;
    vitna_strbuf_t out;
    vitna_sb_init(&out);
    int rc = 1;
    char* hw_text = NULL;
    char* cat_text = NULL;
    vitna_json_doc_t* hw_doc = NULL;
    vitna_json_doc_t* cat_doc = NULL;

    if (is_hardware || (!is_verify && !hardware)) {
        if (!vitna_hardware_detect(dir ? dir : ".", &hw, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            goto done;
        }
    } else if (!is_verify) {
        if (!(hw_text = read_whole_file(hardware))) goto done;
        hw_doc = vitna_json_parse(hw_text, strlen(hw_text), err, sizeof(err));
        if (!hw_doc || !vitna_hardware_read(vitna_json_root(hw_doc), &hw, err, sizeof(err))) {
            fprintf(stderr, "%s: %s\n", hardware, err);
            goto done;
        }
    }
    if (is_hardware) {
        vitna_hardware_json(&hw, &out);
        printf("%s\n", out.data);
        rc = 0;
        goto done;
    }
    if (catalog && !(cat_text = read_whole_file(catalog))) goto done;
    const char* text = cat_text ? cat_text : vitna_catalog_text();
    cat_doc = vitna_json_parse(text, strlen(text), err, sizeof(err));
    if (!cat_doc) {
        fprintf(stderr, "the catalogue: %s\n", err);
        goto done;
    }
    if (is_verify) {
        bool all_ok = false;
        if (!vitna_verify(vitna_json_root(cat_doc), dir, model, &out, &all_ok, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            goto done;
        }
        fwrite(out.data ? out.data : "", 1, out.len, stdout);
        rc = all_ok ? 0 : 1;
        goto done;
    }
    if (!vitna_plan(vitna_json_root(cat_doc), &hw, dir, model, &out, err, sizeof(err))) {
        fprintf(stderr, "%s\n", err);
        goto done;
    }
    fwrite(out.data, 1, out.len, stdout);
    rc = 0;
done:
    vitna_sb_free(&out);
    vitna_json_free(hw_doc);
    vitna_json_free(cat_doc);
    free(hw_text);
    free(cat_text);
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char* cmd = argv[1];
    if (strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0 || strcmp(cmd, "help") == 0) {
        print_usage(argv[0]);
        return 0;
    }
    if (strcmp(cmd, "hardware") == 0 || strcmp(cmd, "plan") == 0 || strcmp(cmd, "verify") == 0) return cmd_install(cmd, argc, argv);
    args_t a;
    if (!parse_args(argc, argv, &a)) return 1;
    /* A device the engine cannot use is refused before anything is loaded,
     * and nothing falls back to the CPU in its place. */
    if (a.threads == SIZE_MAX) {
        fprintf(stderr, "--threads takes a number of threads from 1\n");
        return 1;
    }
    if (a.gpu_expert_cache_mib && !wants_cuda(&a)) {
        fprintf(stderr, "--gpu-expert-cache needs --device cuda\n");
        return 1;
    }
    if (a.gpu_experts_static && !wants_cuda(&a)) {
        fprintf(stderr, "--gpu-experts-static needs --device cuda\n");
        return 1;
    }
    if (a.gpu_experts_static && a.expert_cache_mib) {
        fprintf(stderr, "--gpu-experts-static holds all experts in GPU memory and cannot be combined with --expert-cache\n");
        return 1;
    }
    if (a.cpu_experts && !wants_cuda(&a)) {
        fprintf(stderr, "--cpu-experts runs experts on the CPU beside the GPU, and needs --device cuda\n");
        return 1;
    }
    if (a.gpu_kv_layers >= 0 && !wants_cuda(&a)) {
        fprintf(stderr, "--gpu-kv-layers needs --device cuda\n");
        return 1;
    }
    if (a.gpu_split && !wants_cuda(&a)) {
        fprintf(stderr, "--gpu-split needs --device cuda\n");
        return 1;
    }
    if (a.device && strcmp(a.device, "cpu") != 0) {
        char err[512];
        if (!wants_cuda(&a)) {
            fprintf(stderr, "--device must be cpu or cuda, not %s\n", a.device);
            return 1;
        }
        int dev_ids[VITNA_MAX_GPUS];
        double split_ratios[VITNA_MAX_GPUS];
        size_t n_devs = 0;
        bool has_ratios = false;
        if (!parse_gpu_selection(&a, dev_ids, &n_devs, split_ratios, &has_ratios, err, sizeof(err))) {
            fprintf(stderr, "--device %s: %s\n", a.device, err);
            return 1;
        }
        if (!vitna_llama_cuda_probe(err, sizeof(err))) {
            fprintf(stderr, "--device cuda: %s\n", err);
            return 1;
        }
    }

    if (strcmp(cmd, "run") == 0) return cmd_run(&a);
    if (strcmp(cmd, "generate") == 0) return cmd_generate(&a);
    if (strcmp(cmd, "logits") == 0) return cmd_logits(&a);
    if (strcmp(cmd, "tokenize") == 0) return cmd_tokenize(&a);
    if (strcmp(cmd, "chat-prompt") == 0) return cmd_chat_prompt();
    if (strcmp(cmd, "normalize") == 0) return cmd_normalize(&a);
    if (strcmp(cmd, "embed") == 0) return cmd_embed(&a);
    if (strcmp(cmd, "rerank") == 0) return cmd_rerank(&a);
    if (strcmp(cmd, "info") == 0) return cmd_info(a.model);
    if (strcmp(cmd, "bench") == 0) return cmd_bench(a.iterations);
    if (strcmp(cmd, "read-experts") == 0) return cmd_read_experts(&a);
    if (strcmp(cmd, "weights-sha256") == 0) return cmd_weights_sha256(&a);
    if (strcmp(cmd, "expert-check") == 0) return cmd_expert_check(&a);
    if (strcmp(cmd, "serve") == 0) return cmd_serve(&a);
    print_usage(argv[0]);
    return 1;
}

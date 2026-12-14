/**
 * unigram.c - SentencePiece Unigram tokenizer read from Hugging Face tokenizer.json.
 *
 * Implements SentencePiece Precompiled Double-Array Trie normalization,
 * space-collapse Replace, Metaspace pre-tokenization, Viterbi Unigram DP,
 * and TemplateProcessing for both single texts and query/document pairs.
 */

#include "unigram.h"
#include "unicode.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define UG_EDGE_MAX 8

typedef struct {
    unsigned char* bytes;
    size_t len;
    int32_t id;
    bool special;
    bool normalized;
} ug_added_t;

struct vitna_unigram {
    size_t vocab_size;
    unsigned char** text;
    uint32_t* text_len;
    double* scores;
    unsigned char* special;
    int32_t unk_id;
    double unk_score;

    /* Open-addressing hash map: piece bytes -> id (-1 empty). */
    int32_t* map;
    size_t map_cap;
    size_t max_len_by_byte[256];

    /* Normalizer pipeline: Precompiled, Strip, Replace(" {2,}", content). */
    uint8_t* precompiled_blob;
    const uint32_t* trie;
    size_t trie_len;
    const char* norm_pool;
    size_t norm_pool_len;
    bool strip_left;
    bool strip_right;
    bool replace_spaces;
    unsigned char replace_spaces_with[16];
    size_t replace_spaces_len;

    /* Metaspace pre-tokenizer. */
    bool use_metaspace;
    bool add_prefix_space;
    bool split_metaspace;
    unsigned char metaspace[8];
    size_t metaspace_len;

    /* Added tokens matched before normalization. */
    ug_added_t* added;
    size_t n_added;

    /* Single template: before A after. */
    int32_t s_before[UG_EDGE_MAX], s_after[UG_EDGE_MAX];
    int32_t s_before_tid[UG_EDGE_MAX], s_after_tid[UG_EDGE_MAX];
    size_t s_n_before, s_n_after;
    int32_t s_a_tid;

    /* Pair template: before A mid B after. */
    int32_t p_before[UG_EDGE_MAX], p_mid[UG_EDGE_MAX], p_after[UG_EDGE_MAX];
    int32_t p_before_tid[UG_EDGE_MAX], p_mid_tid[UG_EDGE_MAX], p_after_tid[UG_EDGE_MAX];
    size_t p_n_before, p_n_mid, p_n_after;
    int32_t p_a_tid, p_b_tid;
    bool has_pair_template;
};

static bool errf(char* err, size_t err_len, const char* msg, const char* detail) {
    if (err && err_len > 0) {
        if (detail) snprintf(err, err_len, "tokenizer.json: %s (%s)", msg, detail);
        else snprintf(err, err_len, "tokenizer.json: %s", msg);
    }
    return false;
}

static const char* type_of(const vitna_json_value_t* v) {
    return v && v->type == VITNA_JSON_OBJECT ? vitna_json_as_string(vitna_json_get(v, "type")) : NULL;
}

static bool absent(const vitna_json_value_t* v) {
    return !v || vitna_json_is_null(v);
}

static uint64_t fnv1a_bytes(const unsigned char* p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static size_t pow2_at_least(size_t n) {
    size_t c = 16;
    while (c < n) c <<= 1;
    return c;
}

static int32_t map_find_hash(const vitna_unigram_t* t, const unsigned char* p, size_t n, uint64_t h) {
    const size_t mask = t->map_cap - 1;
    for (size_t slot = (size_t)h & mask;; slot = (slot + 1) & mask) {
        const int32_t id = t->map[slot];
        if (id < 0) return -1;
        if (t->text_len[id] == n && memcmp(t->text[id], p, n) == 0) return id;
    }
}

static void map_insert(vitna_unigram_t* t, int32_t id) {
    const unsigned char* p = t->text[id];
    const size_t n = t->text_len[id];
    const size_t mask = t->map_cap - 1;
    for (size_t slot = (size_t)fnv1a_bytes(p, n) & mask;; slot = (slot + 1) & mask) {
        const int32_t cur = t->map[slot];
        if (cur < 0) {
            t->map[slot] = id;
            return;
        }
        if (t->text_len[cur] == n && memcmp(t->text[cur], p, n) == 0) {
            /* Keep higher-scoring duplicate if any (rare). */
            if (t->scores[id] > t->scores[cur]) t->map[slot] = id;
            return;
        }
    }
}

/* Standard base64 decoder for SentencePiece precompiled_charsmap. */
static uint8_t* base64_decode(const char* src, size_t src_len, size_t* out_len) {
    static const int8_t dec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    uint8_t* out = (uint8_t*)malloc((src_len / 4 + 1) * 3 + 4);
    if (!out) return NULL;
    size_t n = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < src_len; i++) {
        const unsigned char c = (unsigned char)src[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        const int8_t v = dec[c];
        if (v < 0) {
            free(out);
            return NULL;
        }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[n++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    *out_len = n;
    return out;
}

static bool load_precompiled(vitna_unigram_t* t, const char* b64, size_t b64_len, char* err, size_t err_len) {
    size_t blen = 0;
    uint8_t* blob = base64_decode(b64, b64_len, &blen);
    if (!blob || blen < 4) {
        free(blob);
        return errf(err, err_len, "invalid base64 in Precompiled normalizer", NULL);
    }
    const uint32_t trie_bytes = (uint32_t)blob[0] | ((uint32_t)blob[1] << 8) | ((uint32_t)blob[2] << 16) | ((uint32_t)blob[3] << 24);
    if (trie_bytes % 4 != 0 || (size_t)trie_bytes + 4 > blen) {
        free(blob);
        return errf(err, err_len, "corrupt Precompiled charsmap header", NULL);
    }
    t->precompiled_blob = blob;
    t->trie = (const uint32_t*)(blob + 4);
    t->trie_len = trie_bytes / 4;
    t->norm_pool = (const char*)(blob + 4 + trie_bytes);
    t->norm_pool_len = blen - 4 - trie_bytes;
    return true;
}

/* Darts Double-Array Trie helper matching SentencePiece Normalizer::NormalizePrefix. */
static inline uint32_t darts_offset(uint32_t u) {
    return (u >> 10) << ((u & (1u << 9)) >> 6);
}

static bool buf_append(unsigned char** buf, size_t* len, size_t* cap, const void* data, size_t n) {
    if (n == 0) return true;
    if (*len + n + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 128;
        while (nc < *len + n + 1) nc *= 2;
        unsigned char* g = (unsigned char*)realloc(*buf, nc);
        if (!g) return false;
        *buf = g;
        *cap = nc;
    }
    memcpy(*buf + *len, data, n);
    *len += n;
    (*buf)[*len] = '\0';
    return true;
}

/* Apply SentencePiece Precompiled charsmap + optional " {2,}" space collapse. */
unsigned char* vitna_unigram_normalize(const vitna_unigram_t* t, const char* text, size_t len, size_t* out_len) {
    const unsigned char* s = (const unsigned char*)text;
    unsigned char* out = NULL;
    size_t n = 0, cap = 0;
    if (!buf_append(&out, &n, &cap, "", 0)) {
        out = (unsigned char*)calloc(1, 1);
        *out_len = 0;
        return out;
    }
    if (t->trie && t->trie_len > 0) {
        size_t i = 0;
        while (i < len) {
            size_t node_pos = 0;
            uint32_t unit = t->trie[0];
            size_t best_in = 0;
            int32_t best_val = -1;
            for (size_t k = i; k < len; k++) {
                const uint8_t ch = s[k];
                if (ch == 0) break;
                node_pos ^= darts_offset(unit);
                node_pos ^= (size_t)ch;
                if (node_pos >= t->trie_len) break;
                unit = t->trie[node_pos];
                if ((unit & ((1u << 31) | 0xFFu)) != (uint32_t)ch) break;
                if ((unit >> 8) & 1u) {
                    const size_t leaf_pos = node_pos ^ darts_offset(unit);
                    if (leaf_pos < t->trie_len) {
                        best_val = (int32_t)(t->trie[leaf_pos] & 0x7FFFFFFFu);
                        best_in = k - i + 1;
                    }
                }
            }
            if (best_in > 0 && best_val >= 0 && (size_t)best_val < t->norm_pool_len) {
                const char* rep = t->norm_pool + best_val;
                const size_t max_rem = t->norm_pool_len - (size_t)best_val;
                size_t rlen = 0;
                while (rlen < max_rem && rep[rlen] != '\0') rlen++;
                if (!buf_append(&out, &n, &cap, rep, rlen)) {
                    free(out);
                    return NULL;
                }
                i += best_in;
            } else {
                uint32_t cp;
                const size_t cl = vitna_utf8_decode(s + i, len - i, &cp);
                if (!buf_append(&out, &n, &cap, s + i, cl)) {
                    free(out);
                    return NULL;
                }
                i += cl;
            }
        }
    } else {
        if (!buf_append(&out, &n, &cap, s, len)) {
            free(out);
            return NULL;
        }
    }

    if ((t->strip_left || t->strip_right) && n > 0) {
        size_t lo = 0, hi = n;
        if (t->strip_left) {
            while (lo < hi) {
                uint32_t cp;
                const size_t cl = vitna_utf8_decode(out + lo, hi - lo, &cp);
                if (!vitna_uni_is_space(cp)) break;
                lo += cl;
            }
        }
        if (t->strip_right && hi > lo) {
            /* Walk codepoints to track last non-space boundary. */
            size_t last_end = lo;
            for (size_t p = lo; p < hi;) {
                uint32_t cp;
                const size_t cl = vitna_utf8_decode(out + p, hi - p, &cp);
                p += cl;
                if (!vitna_uni_is_space(cp)) last_end = p;
            }
            hi = last_end;
        }
        if (lo > 0 && hi > lo) memmove(out, out + lo, hi - lo);
        n = hi - lo;
        out[n] = '\0';
    }

    if (t->replace_spaces && n > 1) {
        unsigned char* rep_out = NULL;
        size_t rn = 0, rcap = 0;
        if (!buf_append(&rep_out, &rn, &rcap, "", 0)) {
            free(out);
            return NULL;
        }
        for (size_t r = 0; r < n;) {
            if (out[r] == ' ') {
                size_t run = r + 1;
                while (run < n && out[run] == ' ') run++;
                if (run - r >= 2) {
                    if (!buf_append(&rep_out, &rn, &rcap, t->replace_spaces_with, t->replace_spaces_len)) {
                        free(rep_out);
                        free(out);
                        return NULL;
                    }
                } else {
                    if (!buf_append(&rep_out, &rn, &rcap, " ", 1)) {
                        free(rep_out);
                        free(out);
                        return NULL;
                    }
                }
                r = run;
            } else {
                if (!buf_append(&rep_out, &rn, &rcap, &out[r], 1)) {
                    free(rep_out);
                    free(out);
                    return NULL;
                }
                r++;
            }
        }
        free(out);
        out = rep_out ? rep_out : (unsigned char*)calloc(1, 1);
        n = rn;
    }
    *out_len = n;
    return out;
}

/* Viterbi DP over one UTF-8 piece (already Metaspace-transformed if enabled). */
static bool viterbi_encode(const vitna_unigram_t* t, const unsigned char* s, size_t n, vitna_token_list_t* out) {
    if (n == 0) return true;
    /* Map each byte offset to whether it starts a UTF-8 codepoint, plus next boundary. */
    size_t* next_cp = (size_t*)malloc((n + 1) * sizeof(size_t));
    double* best = (double*)malloc((n + 1) * sizeof(double));
    int32_t* tok_id = (int32_t*)malloc((n + 1) * sizeof(int32_t));
    size_t* prev = (size_t*)malloc((n + 1) * sizeof(size_t));
    int32_t* rev = (int32_t*)malloc((n + 1) * sizeof(int32_t));
    if (!next_cp || !best || !tok_id || !prev || !rev) {
        free(next_cp);
        free(best);
        free(tok_id);
        free(prev);
        free(rev);
        return false;
    }

    for (size_t i = 0; i <= n; i++) {
        next_cp[i] = 0;
        best[i] = -INFINITY;
        tok_id[i] = -1;
        prev[i] = 0;
    }
    for (size_t i = 0; i < n;) {
        uint32_t cp;
        const size_t cl = vitna_utf8_decode(s + i, n - i, &cp);
        next_cp[i] = i + cl;
        i += cl;
    }

    best[0] = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(best[i]) || next_cp[i] == 0) continue;
        const size_t max_len = t->max_len_by_byte[s[i]];
        const size_t limit = (i + max_len < n) ? (i + max_len) : n;
        bool matched_single_cp = false;
        uint64_t h = 1469598103934665603ULL;
        size_t pos = i;
        while (pos < limit) {
            const size_t end = next_cp[pos];
            if (end == 0 || end > limit) break;
            for (size_t b = pos; b < end; b++) {
                h ^= s[b];
                h *= 1099511628211ULL;
            }
            const int32_t id = map_find_hash(t, s + i, end - i, h);
            if (id >= 0 && id != t->unk_id) {
                const double cand = best[i] + t->scores[id];
                if (cand > best[end]) {
                    best[end] = cand;
                    tok_id[end] = id;
                    prev[end] = i;
                }
                if (end == next_cp[i]) matched_single_cp = true;
            }
            pos = end;
        }
        /* Always allow fallback to unk_id for a single codepoint if unmatched. */
        if (!matched_single_cp) {
            const size_t end = next_cp[i];
            const double cand = best[i] + t->unk_score;
            if (cand > best[end]) {
                best[end] = cand;
                tok_id[end] = t->unk_id;
                prev[end] = i;
            }
        }
    }

    size_t count = 0;
    for (size_t cur = n; cur > 0; cur = prev[cur]) {
        rev[count++] = tok_id[cur];
    }
    bool ok = true;
    int32_t last_emitted = -1;
    for (size_t k = count; k > 0 && ok; k--) {
        const int32_t id = rev[k - 1];
        /* Fuse consecutive unk tokens, matching tokenizers' Unigram fuse_unk=true. */
        if (id == t->unk_id && last_emitted == t->unk_id) continue;
        ok = vitna_token_list_push(out, id);
        last_emitted = id;
    }

    free(next_cp);
    free(best);
    free(tok_id);
    free(prev);
    free(rev);
    return ok;
}

static bool encode_segment(const vitna_unigram_t* t, const unsigned char* s, size_t len, vitna_token_list_t* out) {
    if (len == 0) return true;
    size_t nlen = 0;
    unsigned char* norm = vitna_unigram_normalize(t, (const char*)s, len, &nlen);
    if (!norm) return false;
    if (nlen == 0) {
        free(norm);
        return true;
    }
    if (!t->use_metaspace) {
        const bool ok = viterbi_encode(t, norm, nlen, out);
        free(norm);
        return ok;
    }

    /* Metaspace: replace ASCII space with metaspace (U+2581), prepend if add_prefix_space,
     * and split before each metaspace when split_metaspace is enabled. */
    unsigned char* ms = NULL;
    size_t mlen = 0, mcap = 0;
    bool ok = true;
    if (t->add_prefix_space && !(nlen >= t->metaspace_len && memcmp(norm, t->metaspace, t->metaspace_len) == 0) && norm[0] != ' ') {
        ok = buf_append(&ms, &mlen, &mcap, t->metaspace, t->metaspace_len);
    }
    for (size_t i = 0; ok && i < nlen; i++) {
        if (norm[i] == ' ') {
            ok = buf_append(&ms, &mlen, &mcap, t->metaspace, t->metaspace_len);
        } else {
            ok = buf_append(&ms, &mlen, &mcap, &norm[i], 1);
        }
    }
    free(norm);
    if (!ok) {
        free(ms);
        return false;
    }

    if (!t->split_metaspace) {
        ok = viterbi_encode(t, ms, mlen, out);
        free(ms);
        return ok;
    }

    size_t start = 0;
    for (size_t i = 0; ok && i < mlen;) {
        if (i > start && i + t->metaspace_len <= mlen && memcmp(ms + i, t->metaspace, t->metaspace_len) == 0) {
            ok = viterbi_encode(t, ms + start, i - start, out);
            start = i;
            i += t->metaspace_len;
        } else {
            i++;
        }
    }
    if (ok && start < mlen) ok = viterbi_encode(t, ms + start, mlen - start, out);
    free(ms);
    return ok;
}

static bool encode_body(const vitna_unigram_t* t, const unsigned char* s, size_t len, vitna_token_list_t* out) {
    size_t seg = 0, i = 0;
    while (i < len) {
        const ug_added_t* best = NULL;
        for (size_t k = 0; k < t->n_added; k++) {
            const ug_added_t* a = &t->added[k];
            if (a->len > 0 && a->len <= len - i && a->bytes[0] == s[i] && memcmp(a->bytes, s + i, a->len) == 0 &&
                (!best || a->len > best->len)) {
                best = a;
            }
        }
        if (!best) {
            i++;
            continue;
        }
        if (!encode_segment(t, s + seg, i - seg, out) || !vitna_token_list_push(out, best->id)) return false;
        i += best->len;
        seg = i;
    }
    return encode_segment(t, s + seg, len - seg, out);
}

static bool push_with_tid(vitna_token_list_t* ids, vitna_token_list_t* tids, int32_t id, int32_t tid) {
    if (!vitna_token_list_push(ids, id)) return false;
    if (tids && !vitna_token_list_push(tids, tid)) return false;
    return true;
}

bool vitna_unigram_encode(const vitna_unigram_t* t, const char* text, size_t len, vitna_token_list_t* out) {
    for (size_t i = 0; i < t->s_n_before; i++) {
        if (!vitna_token_list_push(out, t->s_before[i])) return false;
    }
    if (!encode_body(t, (const unsigned char*)text, len, out)) return false;
    for (size_t i = 0; i < t->s_n_after; i++) {
        if (!vitna_token_list_push(out, t->s_after[i])) return false;
    }
    return true;
}

bool vitna_unigram_encode_pair(const vitna_unigram_t* t, const char* a, size_t a_len, const char* b, size_t b_len,
                               vitna_token_list_t* out, vitna_token_list_t* type_ids_out) {
    if (t->has_pair_template) {
        for (size_t i = 0; i < t->p_n_before; i++) {
            if (!push_with_tid(out, type_ids_out, t->p_before[i], t->p_before_tid[i])) return false;
        }
        const size_t a_start = out->count;
        if (!encode_body(t, (const unsigned char*)a, a_len, out)) return false;
        if (type_ids_out) {
            for (size_t i = a_start; i < out->count; i++) {
                if (!vitna_token_list_push(type_ids_out, t->p_a_tid)) return false;
            }
        }
        for (size_t i = 0; i < t->p_n_mid; i++) {
            if (!push_with_tid(out, type_ids_out, t->p_mid[i], t->p_mid_tid[i])) return false;
        }
        const size_t b_start = out->count;
        if (!encode_body(t, (const unsigned char*)b, b_len, out)) return false;
        if (type_ids_out) {
            for (size_t i = b_start; i < out->count; i++) {
                if (!vitna_token_list_push(type_ids_out, t->p_b_tid)) return false;
            }
        }
        for (size_t i = 0; i < t->p_n_after; i++) {
            if (!push_with_tid(out, type_ids_out, t->p_after[i], t->p_after_tid[i])) return false;
        }
        return true;
    }
    /* Fallback: single template around A, then single-after + B + single-after. */
    const size_t mark = out->count;
    if (!vitna_unigram_encode(t, a, a_len, out)) return false;
    if (type_ids_out) {
        for (size_t i = mark; i < out->count; i++) {
            if (!vitna_token_list_push(type_ids_out, 0)) return false;
        }
    }
    const size_t b_mark = out->count;
    if (!encode_body(t, (const unsigned char*)b, b_len, out)) return false;
    for (size_t i = 0; i < t->s_n_after; i++) {
        if (!vitna_token_list_push(out, t->s_after[i])) return false;
    }
    if (type_ids_out) {
        for (size_t i = b_mark; i < out->count; i++) {
            if (!vitna_token_list_push(type_ids_out, 0)) return false;
        }
    }
    return true;
}

/* --- Loading from tokenizer.json --- */

static bool parse_normalizer_node(vitna_unigram_t* t, const vitna_json_value_t* node, char* err, size_t err_len) {
    if (absent(node)) return true;
    const char* ty = type_of(node);
    if (!ty) return errf(err, err_len, "normalizer missing type", NULL);
    if (strcmp(ty, "Sequence") == 0) {
        const vitna_json_value_t* list = vitna_json_get(node, "normalizers");
        if (!list || list->type != VITNA_JSON_ARRAY) return errf(err, err_len, "Sequence normalizer missing normalizers", NULL);
        for (size_t i = 0; i < list->u.array.count; i++) {
            if (!parse_normalizer_node(t, list->u.array.items[i], err, err_len)) return false;
        }
        return true;
    }
    if (strcmp(ty, "Precompiled") == 0) {
        const vitna_json_value_t* cm = vitna_json_get(node, "precompiled_charsmap");
        if (!cm || cm->type != VITNA_JSON_STRING) return errf(err, err_len, "Precompiled normalizer missing precompiled_charsmap", NULL);
        return load_precompiled(t, cm->u.string.ptr, cm->u.string.len, err, err_len);
    }
    if (strcmp(ty, "Strip") == 0) {
        bool sl = false, sr = false;
        vitna_json_as_bool(vitna_json_get(node, "strip_left"), &sl);
        vitna_json_as_bool(vitna_json_get(node, "strip_right"), &sr);
        if (sl) t->strip_left = true;
        if (sr) t->strip_right = true;
        return true;
    }
    if (strcmp(ty, "Replace") == 0) {
        const vitna_json_value_t* pat = vitna_json_get(node, "pattern");
        const vitna_json_value_t* cv = vitna_json_get(node, "content");
        const char* rx = pat ? vitna_json_as_string(vitna_json_get(pat, "Regex")) : NULL;
        if (rx && strcmp(rx, " {2,}") == 0 && cv && cv->type == VITNA_JSON_STRING && cv->u.string.len < sizeof(t->replace_spaces_with)) {
            t->replace_spaces = true;
            t->replace_spaces_len = cv->u.string.len;
            memcpy(t->replace_spaces_with, cv->u.string.ptr, cv->u.string.len);
            return true;
        }
        /* Fail closed on unsupported Replace patterns. */
        return errf(err, err_len, "unsupported Replace normalizer pattern in Unigram tokenizer", rx);
    }
    return errf(err, err_len, "unsupported normalizer in Unigram tokenizer", ty);
}

static bool append_template_special(const vitna_json_value_t* specials, const char* name, int32_t tid,
                                    int32_t* out_ids, int32_t* out_tids, size_t* count, char* err, size_t err_len) {
    const vitna_json_value_t* entry = vitna_json_get(specials, name);
    const vitna_json_value_t* ids = entry ? vitna_json_get(entry, "ids") : NULL;
    if (!ids || ids->type != VITNA_JSON_ARRAY || ids->u.array.count == 0) {
        return errf(err, err_len, "TemplateProcessing special_tokens entry missing ids", name);
    }
    for (size_t i = 0; i < ids->u.array.count; i++) {
        double d;
        if (!vitna_json_as_number(ids->u.array.items[i], &d) || d < 0 || d > 1e7) {
            return errf(err, err_len, "invalid special token id in TemplateProcessing", name);
        }
        if (*count >= UG_EDGE_MAX) return errf(err, err_len, "too many special tokens in TemplateProcessing", name);
        out_ids[*count] = (int32_t)d;
        out_tids[*count] = tid;
        (*count)++;
    }
    return true;
}

static bool configure_post(vitna_unigram_t* t, const vitna_json_value_t* post, char* err, size_t err_len) {
    if (absent(post)) return true;
    const char* ty = type_of(post);
    if (!ty || strcmp(ty, "TemplateProcessing") != 0) {
        return errf(err, err_len, "post_processors other than TemplateProcessing are not supported with Unigram", ty);
    }
    const vitna_json_value_t* specials = vitna_json_get(post, "special_tokens");
    const vitna_json_value_t* single = vitna_json_get(post, "single");
    if (single && single->type == VITNA_JSON_ARRAY) {
        bool seen_a = false;
        for (size_t i = 0; i < single->u.array.count; i++) {
            const vitna_json_value_t* item = single->u.array.items[i];
            const vitna_json_value_t* seq = vitna_json_get(item, "Sequence");
            const vitna_json_value_t* sp = vitna_json_get(item, "SpecialToken");
            double td = 0;
            const vitna_json_value_t* part = seq ? seq : sp;
            if (part && vitna_json_get(part, "type_id")) vitna_json_as_number(vitna_json_get(part, "type_id"), &td);
            if (seq) {
                seen_a = true;
                t->s_a_tid = (int32_t)td;
            } else if (sp) {
                const char* name = vitna_json_as_string(vitna_json_get(sp, "id"));
                if (!name) return errf(err, err_len, "SpecialToken missing id", NULL);
                if (!append_template_special(specials, name, (int32_t)td, seen_a ? t->s_after : t->s_before,
                                             seen_a ? t->s_after_tid : t->s_before_tid,
                                             seen_a ? &t->s_n_after : &t->s_n_before, err, err_len)) return false;
            }
        }
    }
    const vitna_json_value_t* pair = vitna_json_get(post, "pair");
    if (pair && pair->type == VITNA_JSON_ARRAY) {
        int stage = 0; /* 0 before A, 1 between A and B, 2 after B */
        for (size_t i = 0; i < pair->u.array.count; i++) {
            const vitna_json_value_t* item = pair->u.array.items[i];
            const vitna_json_value_t* seq = vitna_json_get(item, "Sequence");
            const vitna_json_value_t* sp = vitna_json_get(item, "SpecialToken");
            double td = 0;
            const vitna_json_value_t* part = seq ? seq : sp;
            if (part && vitna_json_get(part, "type_id")) vitna_json_as_number(vitna_json_get(part, "type_id"), &td);
            if (seq) {
                const char* sid = vitna_json_as_string(vitna_json_get(seq, "id"));
                if (sid && strcmp(sid, "A") == 0) {
                    stage = 1;
                    t->p_a_tid = (int32_t)td;
                } else if (sid && strcmp(sid, "B") == 0) {
                    stage = 2;
                    t->p_b_tid = (int32_t)td;
                }
            } else if (sp) {
                const char* name = vitna_json_as_string(vitna_json_get(sp, "id"));
                if (!name) return errf(err, err_len, "pair SpecialToken missing id", NULL);
                int32_t* ids_arr = stage == 0 ? t->p_before : (stage == 1 ? t->p_mid : t->p_after);
                int32_t* tid_arr = stage == 0 ? t->p_before_tid : (stage == 1 ? t->p_mid_tid : t->p_after_tid);
                size_t* cnt = stage == 0 ? &t->p_n_before : (stage == 1 ? &t->p_n_mid : &t->p_n_after);
                if (!append_template_special(specials, name, (int32_t)td, ids_arr, tid_arr, cnt, err, err_len)) return false;
            }
        }
        t->has_pair_template = (stage == 2);
    }
    return true;
}

bool vitna_unigram_wanted(const vitna_json_value_t* root) {
    const char* ty = type_of(vitna_json_get(root, "model"));
    return ty && strcmp(ty, "Unigram") == 0;
}

vitna_unigram_t* vitna_unigram_from_json(const vitna_json_value_t* root, char* err, size_t err_len) {
    vitna_unigram_t* t = (vitna_unigram_t*)calloc(1, sizeof(*t));
    if (!t) {
        errf(err, err_len, "out of memory", NULL);
        return NULL;
    }
    bool ok = false;
    const vitna_json_value_t* norm = vitna_json_get(root, "normalizer");
    const vitna_json_value_t* pre = vitna_json_get(root, "pre_tokenizer");
    const vitna_json_value_t* model = vitna_json_get(root, "model");
    const vitna_json_value_t* post = vitna_json_get(root, "post_processor");
    const vitna_json_value_t* added = vitna_json_get(root, "added_tokens");

    if (!parse_normalizer_node(t, norm, err, err_len)) goto done;

    if (!absent(pre)) {
        const char* pty = type_of(pre);
        if (!pty || strcmp(pty, "Metaspace") != 0) {
            errf(err, err_len, "pre_tokenizers other than Metaspace are not supported with Unigram", pty);
            goto done;
        }
        t->use_metaspace = true;
        t->add_prefix_space = true;
        t->split_metaspace = true;
        const char* rep = vitna_json_as_string(vitna_json_get(pre, "replacement"));
        if (rep && *rep && strlen(rep) < sizeof(t->metaspace)) {
            t->metaspace_len = strlen(rep);
            memcpy(t->metaspace, rep, t->metaspace_len);
        } else {
            /* Default U+2581 LOWER ONE EIGHTH BLOCK. */
            t->metaspace[0] = 0xE2;
            t->metaspace[1] = 0x96;
            t->metaspace[2] = 0x81;
            t->metaspace_len = 3;
        }
        bool b;
        if (vitna_json_as_bool(vitna_json_get(pre, "add_prefix_space"), &b)) t->add_prefix_space = b;
        const char* scheme = vitna_json_as_string(vitna_json_get(pre, "prepend_scheme"));
        if (scheme && strcmp(scheme, "never") == 0) t->add_prefix_space = false;
        if (vitna_json_as_bool(vitna_json_get(pre, "split"), &b)) t->split_metaspace = b;
    }

    if (!configure_post(t, post, err, err_len)) goto done;

    const vitna_json_value_t* vocab = vitna_json_get(model, "vocab");
    if (!vocab || vocab->type != VITNA_JSON_ARRAY || vocab->u.array.count == 0) {
        errf(err, err_len, "Unigram model.vocab is missing or empty", NULL);
        goto done;
    }
    double unk_d = 0;
    if (!vitna_json_as_number(vitna_json_get(model, "unk_id"), &unk_d) || unk_d < 0 || unk_d >= (double)vocab->u.array.count) {
        errf(err, err_len, "Unigram model.unk_id is missing or out of range", NULL);
        goto done;
    }
    t->unk_id = (int32_t)unk_d;

    size_t max_id = vocab->u.array.count - 1;
    if (added && added->type == VITNA_JSON_ARRAY) {
        for (size_t i = 0; i < added->u.array.count; i++) {
            double d;
            if (vitna_json_as_number(vitna_json_get(added->u.array.items[i], "id"), &d) && d >= 0 && (size_t)d > max_id) {
                max_id = (size_t)d;
            }
        }
    }
    t->vocab_size = max_id + 1;
    t->text = (unsigned char**)calloc(t->vocab_size, sizeof(unsigned char*));
    t->text_len = (uint32_t*)calloc(t->vocab_size, sizeof(uint32_t));
    t->scores = (double*)calloc(t->vocab_size, sizeof(double));
    t->special = (unsigned char*)calloc(t->vocab_size, 1);
    t->map_cap = pow2_at_least(t->vocab_size * 2 + 1);
    t->map = (int32_t*)malloc(t->map_cap * sizeof(int32_t));
    if (!t->text || !t->text_len || !t->scores || !t->special || !t->map) {
        errf(err, err_len, "out of memory", NULL);
        goto done;
    }
    for (size_t i = 0; i < t->map_cap; i++) t->map[i] = -1;

    double min_score = 0.0;
    bool have_score = false;
    for (size_t i = 0; i < vocab->u.array.count; i++) {
        const vitna_json_value_t* pair = vocab->u.array.items[i];
        if (!pair || pair->type != VITNA_JSON_ARRAY || pair->u.array.count != 2 ||
            pair->u.array.items[0]->type != VITNA_JSON_STRING) {
            errf(err, err_len, "Unigram vocab entry is not [piece, score]", NULL);
            goto done;
        }
        double sc = 0.0;
        if (!vitna_json_as_number(pair->u.array.items[1], &sc)) {
            errf(err, err_len, "Unigram vocab score is not a number", NULL);
            goto done;
        }
        const char* p = pair->u.array.items[0]->u.string.ptr;
        const size_t plen = pair->u.array.items[0]->u.string.len;
        t->text[i] = (unsigned char*)malloc(plen + 1);
        if (!t->text[i]) {
            errf(err, err_len, "out of memory", NULL);
            goto done;
        }
        memcpy(t->text[i], p, plen);
        t->text[i][plen] = '\0';
        t->text_len[i] = (uint32_t)plen;
        t->scores[i] = sc;
        if (plen > 0) {
            map_insert(t, (int32_t)i);
            const unsigned char b0 = (unsigned char)p[0];
            if (plen > t->max_len_by_byte[b0]) t->max_len_by_byte[b0] = plen;
        }
        if ((int32_t)i != t->unk_id && (!have_score || sc < min_score)) {
            min_score = sc;
            have_score = true;
        }
    }
    /* tokenizers Unigram kUnkPenalty = 10.0 below minimum vocab score. */
    t->unk_score = (have_score ? min_score : 0.0) - 10.0;

    if (added && added->type == VITNA_JSON_ARRAY && added->u.array.count > 0) {
        t->added = (ug_added_t*)calloc(added->u.array.count, sizeof(ug_added_t));
        if (!t->added) {
            errf(err, err_len, "out of memory", NULL);
            goto done;
        }
        for (size_t i = 0; i < added->u.array.count; i++) {
            const vitna_json_value_t* a = added->u.array.items[i];
            const vitna_json_value_t* content = vitna_json_get(a, "content");
            double id_d = -1;
            bool sp = false, norm_b = false;
            if (!content || content->type != VITNA_JSON_STRING || !vitna_json_as_number(vitna_json_get(a, "id"), &id_d) ||
                id_d < 0 || (size_t)id_d >= t->vocab_size) {
                continue;
            }
            vitna_json_as_bool(vitna_json_get(a, "special"), &sp);
            vitna_json_as_bool(vitna_json_get(a, "normalized"), &norm_b);
            const int32_t id = (int32_t)id_d;
            t->special[id] = sp ? 1 : 0;
            ug_added_t* dst = &t->added[t->n_added++];
            dst->len = content->u.string.len;
            dst->bytes = (unsigned char*)malloc(dst->len + 1);
            if (!dst->bytes) {
                errf(err, err_len, "out of memory", NULL);
                goto done;
            }
            memcpy(dst->bytes, content->u.string.ptr, dst->len);
            dst->bytes[dst->len] = '\0';
            dst->id = id;
            dst->special = sp;
            dst->normalized = norm_b;
            if (!t->text[id]) {
                t->text[id] = (unsigned char*)malloc(dst->len + 1);
                if (!t->text[id]) {
                    errf(err, err_len, "out of memory", NULL);
                    goto done;
                }
                memcpy(t->text[id], dst->bytes, dst->len + 1);
                t->text_len[id] = (uint32_t)dst->len;
            }
        }
    }
    ok = true;

done:
    if (!ok) {
        vitna_unigram_free(t);
        return NULL;
    }
    return t;
}

void vitna_unigram_free(vitna_unigram_t* t) {
    if (!t) return;
    if (t->text) {
        for (size_t i = 0; i < t->vocab_size; i++) free(t->text[i]);
    }
    if (t->added) {
        for (size_t i = 0; i < t->n_added; i++) free(t->added[i].bytes);
    }
    free(t->added);
    free(t->text);
    free(t->text_len);
    free(t->scores);
    free(t->special);
    free(t->map);
    free(t->precompiled_blob);
    free(t);
}

size_t vitna_unigram_vocab_size(const vitna_unigram_t* t) {
    return t ? t->vocab_size : 0;
}

const unsigned char* vitna_unigram_token_bytes(const vitna_unigram_t* t, int32_t id, size_t* len) {
    if (!t || id < 0 || (size_t)id >= t->vocab_size || !t->text[id]) return NULL;
    *len = t->text_len[id];
    return t->text[id];
}

bool vitna_unigram_is_special(const vitna_unigram_t* t, int32_t id) {
    return t && id >= 0 && (size_t)id < t->vocab_size && t->special[id];
}

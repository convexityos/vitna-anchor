/**
 * unigram.h - SentencePiece Unigram tokenizer read from Hugging Face tokenizer.json.
 *
 * Supports XLM-RoBERTa / BGE-M3 / BGE-Reranker-v2-M3 tokenizer pipelines:
 *   - Precompiled SentencePiece Double-Array Trie normalizer + Replace(" {2,}", " ")
 *   - Metaspace pre-tokenizer (add_prefix_space + U+2581 replacement)
 *   - Unigram Viterbi lattice segmentation with unk coalescing
 *   - TemplateProcessing single (<s> A </s>) and pair (<s> A </s> </s> B </s>) templates
 */

#ifndef VITNA_UNIGRAM_H
#define VITNA_UNIGRAM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "json.h"
#include "tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vitna_unigram vitna_unigram_t;

/** Whether a parsed tokenizer.json's model is Unigram. */
bool vitna_unigram_wanted(const vitna_json_value_t* root);

/** Build a Unigram tokenizer from a parsed tokenizer.json. Returns NULL on failure. */
vitna_unigram_t* vitna_unigram_from_json(const vitna_json_value_t* root, char* err, size_t err_len);

void vitna_unigram_free(vitna_unigram_t* t);

size_t vitna_unigram_vocab_size(const vitna_unigram_t* t);

/** Encode a single text with the single post-processor template (e.g. <s> A </s>). */
bool vitna_unigram_encode(const vitna_unigram_t* t, const char* text, size_t len, vitna_token_list_t* out);

/**
 * Encode a text pair (query, document) with the pair post-processor template
 * (e.g. <s> A </s> </s> B </s>). When type_ids_out is non-NULL, appends one
 * segment type_id per emitted token.
 */
bool vitna_unigram_encode_pair(const vitna_unigram_t* t, const char* a, size_t a_len, const char* b, size_t b_len,
                               vitna_token_list_t* out, vitna_token_list_t* type_ids_out);

/** Normalize text according to the tokenizer's normalizer pipeline. Caller frees result. */
unsigned char* vitna_unigram_normalize(const vitna_unigram_t* t, const char* text, size_t len, size_t* out_len);

const unsigned char* vitna_unigram_token_bytes(const vitna_unigram_t* t, int32_t id, size_t* len);

bool vitna_unigram_is_special(const vitna_unigram_t* t, int32_t id);

#ifdef __cplusplus
}
#endif

#endif /* VITNA_UNIGRAM_H */

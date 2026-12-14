/**
 * jsonschema.h - Native C11 JSON Schema constrained decoding automaton.
 *
 * Compiles a JSON Schema (Draft 7 / 2020-12 subset used by OpenAI Structured
 * Outputs) into an immutable node graph, then validates output bytes
 * incrementally against that graph. Every token whose bytes cannot lead to a
 * schema-valid JSON document is masked out before sampling.
 *
 * Supported keywords:
 * - type (string or array of: object, array, string, integer, number, boolean, null)
 * - properties (up to 64 per object), required, additionalProperties (bool or schema)
 * - minProperties, maxProperties
 * - items (schema), minItems, maxItems
 * - minLength, maxLength (UTF-8 characters)
 * - enum (up to 256 literal values), const
 * - $ref (local JSON Pointer into #/$defs/... or #/definitions/...)
 * - anyOf / oneOf when branches have disjoint JSON types (such as T | null)
 *   or when all branches are enum/const literals
 *
 * Unsupported validation keywords (such as pattern, format, minimum, maximum,
 * allOf, not, or overlapping anyOf/oneOf branches) fail closed at compile time
 * with a descriptive error rather than being silently ignored.
 */

#ifndef VITNA_JSONSCHEMA_H
#define VITNA_JSONSCHEMA_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "json.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VITNA_JSCHEMA_MAX_DEPTH 24
#define VITNA_JSCHEMA_MAX_PROPS 64
#define VITNA_JSCHEMA_MAX_ENUM 256
#define VITNA_JSCHEMA_MAX_WS 16

typedef struct vitna_jschema vitna_jschema_t;

typedef struct {
    uint16_t node;       /* schema node for this container */
    uint8_t kind;        /* 'O' for object, 'A' for array */
    uint8_t _pad;
    uint16_t count;      /* properties emitted (object) or items emitted (array) */
    uint16_t cur_child;  /* object: schema node for current property's value */
    uint64_t seen_props; /* object: bit i set once declared property i is emitted */
} vitna_jschema_frame_t;

typedef struct {
    vitna_jschema_frame_t stack[VITNA_JSCHEMA_MAX_DEPTH];
    uint16_t cur_node;     /* schema node of the value currently being parsed */
    uint16_t str_chars;    /* decoded char count in current string value */
    uint16_t key_pos;      /* byte offset inside current object key */
    uint16_t enum_pos;     /* byte offset inside current enum/const literal */
    uint64_t key_cand;     /* object key: bitmask of declared props matching so far */
    uint64_t enum_mask[4]; /* enum/const: bitmask of candidates matching so far */
    uint8_t depth;
    uint8_t state;
    uint8_t sub;           /* sub-state within number, literal, or string escape */
    uint8_t lit;           /* 't', 'f', or 'n' */
    uint8_t utf8_left;
    uint8_t utf8_lo;
    uint8_t utf8_hi;
    uint8_t ws;
    bool in_key;
    bool key_strict;       /* true while matching a key with additionalProperties: false */
    bool done;
    bool failed;
} vitna_jschema_state_t;

/**
 * Compile a parsed JSON Schema root value. Returns NULL with a reason in err
 * if the schema is malformed, unsatisfiable, or uses an unsupported keyword.
 */
vitna_jschema_t* vitna_jschema_compile(const vitna_json_value_t* root, char* err, size_t err_len);

void vitna_jschema_free(vitna_jschema_t* s);

/** Initialize incremental parser state for schema s. */
void vitna_jschema_init(const vitna_jschema_t* s, vitna_jschema_state_t* st);

/** Feed n bytes. Returns false and marks st failed if the bytes violate s. */
bool vitna_jschema_feed(const vitna_jschema_t* s, vitna_jschema_state_t* st, const unsigned char* bytes, size_t n);

/** Whether feeding these bytes keeps st valid. st is not modified. */
bool vitna_jschema_accepts(const vitna_jschema_t* s, const vitna_jschema_state_t* st, const unsigned char* bytes, size_t n);

/** 256-bit set of bytes that may immediately follow st. */
void vitna_jschema_next_bytes(const vitna_jschema_t* s, const vitna_jschema_state_t* st, uint8_t allowed[32]);

/** True once the top-level JSON value has deterministically closed. */
bool vitna_jschema_complete(const vitna_jschema_t* s, const vitna_jschema_state_t* st);

/**
 * True if stopping generation right now (for example via EOS) produces a valid
 * complete document (true whenever complete() is true, and also for a valid
 * top-level number or prefix-overlapping numeric enum).
 */
bool vitna_jschema_can_end(const vitna_jschema_t* s, const vitna_jschema_state_t* st);

/** Normalize unused fields of st into out for exact byte-wise state caching. */
void vitna_jschema_normalize(const vitna_jschema_state_t* st, vitna_jschema_state_t* out);

#ifdef __cplusplus
}
#endif

#endif /* VITNA_JSONSCHEMA_H */

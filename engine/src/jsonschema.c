/**
 * jsonschema.c - Native C11 JSON Schema compiler and incremental byte-level PDA.
 *
 * Compiles a JSON Schema into a compact node graph and validates candidate
 * output bytes incrementally so constrained decoding masks out every token
 * that cannot extend to a schema-valid JSON document.
 */

#include "jsonschema.h"
#include "strbuf.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    JS_T_NULL   = 1u << 0,
    JS_T_BOOL   = 1u << 1,
    JS_T_INT    = 1u << 2,
    JS_T_NUMBER = 1u << 3,
    JS_T_STRING = 1u << 4,
    JS_T_ARRAY  = 1u << 5,
    JS_T_OBJECT = 1u << 6,
    JS_T_ALL    = 0x7Fu
};

/* Disjoint first-byte slots for union (anyOf / oneOf) dispatch. */
enum {
    JS_SLOT_NULL = 0,
    JS_SLOT_BOOL = 1,
    JS_SLOT_NUM  = 2,
    JS_SLOT_STR  = 3,
    JS_SLOT_ARR  = 4,
    JS_SLOT_OBJ  = 5,
    JS_SLOT_COUNT = 6
};

#define JS_NODE_NONE 0xFFFFu
#define JS_MAX_NODES 1024
#define JS_MAX_REF_HOPS 32

enum {
    S_VALUE = 0,
    S_OBJ_OPEN,
    S_OBJ_KEY,
    S_COLON,
    S_ARR_OPEN,
    S_AFTER,
    S_STRING,
    S_NUMBER,
    S_LITERAL,
    S_ENUM,
    S_DONE
};

enum { N_MINUS, N_ZERO, N_INT, N_DOT, N_FRAC, N_EXP, N_EXP_SIGN, N_EXP_DIGITS };
enum { STR_NORMAL, STR_ESCAPE, STR_U1, STR_U2, STR_U3, STR_U4 };

typedef struct {
    char* key;            /* decoded UTF-8 key */
    size_t key_len;
    char* json_key;       /* canonical JSON-escaped key bytes (without quotes) */
    size_t json_key_len;
    uint16_t node;        /* schema node for this property's value */
} js_prop_t;

typedef struct {
    char* bytes;          /* canonical compact JSON literal bytes */
    size_t len;
} js_enum_val_t;

typedef struct {
    uint8_t types;        /* bitmask of JS_T_* */
    bool is_union;
    uint16_t union_branch[JS_SLOT_COUNT];

    /* Object constraints */
    js_prop_t* props;
    uint8_t n_props;
    uint64_t required_mask;
    bool additional_allowed;
    uint16_t additional_node;
    uint16_t min_props;
    uint16_t max_props;
    bool has_max_props;

    /* Array constraints */
    uint16_t items_node;
    uint16_t min_items;
    uint16_t max_items;
    bool has_max_items;

    /* String constraints */
    uint16_t min_len;
    uint16_t max_len;
    bool has_max_len;

    /* Enum / const constraints */
    js_enum_val_t* enums;
    uint16_t n_enums;
} js_node_t;

struct vitna_jschema {
    js_node_t* nodes;
    uint16_t n_nodes;
    uint16_t cap_nodes;
    uint16_t root_node;
};

/* --- Compiler helpers --- */

typedef struct {
    const vitna_json_value_t* src;
    uint16_t node_idx;
} memo_entry_t;

typedef struct {
    const vitna_json_value_t* root;
    vitna_jschema_t* s;
    memo_entry_t* memo;
    size_t n_memo;
    size_t cap_memo;
    char* err;
    size_t err_len;
} compiler_t;

static bool set_err(compiler_t* c, const char* fmt, ...) {
    if (c->err && c->err_len > 0 && c->err[0] == '\0') {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(c->err, c->err_len, fmt, ap);
        va_end(ap);
    }
    return false;
}

static unsigned popcount64(uint64_t x) {
    unsigned n = 0;
    while (x) {
        x &= x - 1;
        n++;
    }
    return n;
}

static uint64_t mask_for_n(uint8_t n) {
    if (n == 0) return 0ULL;
    if (n >= 64) return ~0ULL;
    return (1ULL << n) - 1ULL;
}

static bool is_nonneg_int(const vitna_json_value_t* v, uint16_t* out) {
    double d = 0.0;
    if (!vitna_json_as_number(v, &d)) return false;
    if (!isfinite(d) || d < 0.0 || d > 65535.0) return false;
    uint16_t u = (uint16_t)d;
    if ((double)u != d) return false;
    *out = u;
    return true;
}

/* Append JSON-escaped string bytes WITHOUT surrounding quotes. */
static bool escape_json_inner(vitna_strbuf_t* sb, const char* s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char ch = (unsigned char)s[i];
        switch (ch) {
            case '"':  vitna_sb_puts(sb, "\\\""); break;
            case '\\': vitna_sb_puts(sb, "\\\\"); break;
            case '\b': vitna_sb_puts(sb, "\\b"); break;
            case '\f': vitna_sb_puts(sb, "\\f"); break;
            case '\n': vitna_sb_puts(sb, "\\n"); break;
            case '\r': vitna_sb_puts(sb, "\\r"); break;
            case '\t': vitna_sb_puts(sb, "\\t"); break;
            default:
                if (ch < 0x20) {
                    vitna_sb_printf(sb, "\\u%04x", (unsigned)ch);
                } else {
                    vitna_sb_append(sb, &s[i], 1);
                }
                break;
        }
    }
    return sb->ok;
}

/* Serialize any parsed vitna_json_value_t into canonical compact JSON bytes. */
static bool serialize_canonical(const vitna_json_value_t* v, vitna_strbuf_t* sb) {
    if (!v) return false;
    switch (v->type) {
        case VITNA_JSON_NULL:
            vitna_sb_puts(sb, "null");
            return sb->ok;
        case VITNA_JSON_FALSE:
            vitna_sb_puts(sb, "false");
            return sb->ok;
        case VITNA_JSON_TRUE:
            vitna_sb_puts(sb, "true");
            return sb->ok;
        case VITNA_JSON_NUMBER:
            if (v->lit && v->lit_len > 0) {
                vitna_sb_append(sb, v->lit, v->lit_len);
            } else {
                vitna_sb_printf(sb, "%.17g", v->u.number);
            }
            return sb->ok;
        case VITNA_JSON_STRING:
            vitna_sb_puts(sb, "\"");
            if (!escape_json_inner(sb, v->u.string.ptr, v->u.string.len)) return false;
            vitna_sb_puts(sb, "\"");
            return sb->ok;
        case VITNA_JSON_ARRAY:
            vitna_sb_puts(sb, "[");
            for (size_t i = 0; i < v->u.array.count; i++) {
                if (i > 0) vitna_sb_puts(sb, ",");
                if (!serialize_canonical(v->u.array.items[i], sb)) return false;
            }
            vitna_sb_puts(sb, "]");
            return sb->ok;
        case VITNA_JSON_OBJECT:
            vitna_sb_puts(sb, "{");
            for (size_t i = 0; i < v->u.object.count; i++) {
                if (i > 0) vitna_sb_puts(sb, ",");
                vitna_sb_puts(sb, "\"");
                if (!escape_json_inner(sb, v->u.object.members[i].key, v->u.object.members[i].key_len)) return false;
                vitna_sb_puts(sb, "\":");
                if (!serialize_canonical(v->u.object.members[i].value, sb)) return false;
            }
            vitna_sb_puts(sb, "}");
            return sb->ok;
    }
    return false;
}

static bool value_matches_types(const vitna_json_value_t* v, uint8_t types) {
    switch (v->type) {
        case VITNA_JSON_NULL:   return (types & JS_T_NULL) != 0;
        case VITNA_JSON_FALSE:
        case VITNA_JSON_TRUE:   return (types & JS_T_BOOL) != 0;
        case VITNA_JSON_STRING: return (types & JS_T_STRING) != 0;
        case VITNA_JSON_ARRAY:  return (types & JS_T_ARRAY) != 0;
        case VITNA_JSON_OBJECT: return (types & JS_T_OBJECT) != 0;
        case VITNA_JSON_NUMBER:
            if (types & JS_T_NUMBER) return true;
            if (types & JS_T_INT) {
                /* Integer literals have no decimal point or exponent. */
                if (v->lit && v->lit_len > 0) {
                    for (size_t i = 0; i < v->lit_len; i++) {
                        char ch = v->lit[i];
                        if (ch == '.' || ch == 'e' || ch == 'E') return false;
                    }
                    return true;
                }
                return isfinite(v->u.number) && floor(v->u.number) == v->u.number;
            }
            return false;
    }
    return false;
}

static uint16_t alloc_node(compiler_t* c) {
    vitna_jschema_t* s = c->s;
    if (s->n_nodes >= JS_MAX_NODES) {
        set_err(c, "schema exceeds maximum of %d nodes", JS_MAX_NODES);
        return JS_NODE_NONE;
    }
    if (s->n_nodes >= s->cap_nodes) {
        uint16_t new_cap = s->cap_nodes ? (uint16_t)(s->cap_nodes * 2) : 16;
        if (new_cap > JS_MAX_NODES) new_cap = JS_MAX_NODES;
        js_node_t* next = (js_node_t*)realloc(s->nodes, (size_t)new_cap * sizeof(js_node_t));
        if (!next) {
            set_err(c, "out of memory");
            return JS_NODE_NONE;
        }
        s->nodes = next;
        s->cap_nodes = new_cap;
    }
    uint16_t idx = s->n_nodes++;
    js_node_t* n = &s->nodes[idx];
    memset(n, 0, sizeof(*n));
    n->types = JS_T_ALL;
    n->additional_allowed = true;
    n->additional_node = 0;
    n->items_node = 0;
    for (int i = 0; i < JS_SLOT_COUNT; i++) n->union_branch[i] = JS_NODE_NONE;
    return idx;
}

static bool memo_find(const compiler_t* c, const vitna_json_value_t* src, uint16_t* out_idx) {
    for (size_t i = 0; i < c->n_memo; i++) {
        if (c->memo[i].src == src) {
            *out_idx = c->memo[i].node_idx;
            return true;
        }
    }
    return false;
}

static bool memo_put(compiler_t* c, const vitna_json_value_t* src, uint16_t node_idx) {
    for (size_t i = 0; i < c->n_memo; i++) {
        if (c->memo[i].src == src) {
            c->memo[i].node_idx = node_idx;
            return true;
        }
    }
    if (c->n_memo >= c->cap_memo) {
        size_t new_cap = c->cap_memo ? c->cap_memo * 2 : 16;
        memo_entry_t* next = (memo_entry_t*)realloc(c->memo, new_cap * sizeof(memo_entry_t));
        if (!next) return set_err(c, "out of memory");
        c->memo = next;
        c->cap_memo = new_cap;
    }
    c->memo[c->n_memo].src = src;
    c->memo[c->n_memo].node_idx = node_idx;
    c->n_memo++;
    return true;
}

/* Resolve a local JSON Pointer (# or #/a/b/c) against root. */
static const vitna_json_value_t* resolve_pointer(compiler_t* c, const char* ref) {
    if (!ref || ref[0] != '#') {
        set_err(c, "only local JSON Pointer `$ref` values starting with `#` are supported");
        return NULL;
    }
    if (ref[1] == '\0') return c->root;
    if (ref[1] != '/') {
        set_err(c, "invalid `$ref` pointer `%s`", ref);
        return NULL;
    }
    const vitna_json_value_t* cur = c->root;
    const char* p = ref + 2;
    vitna_strbuf_t seg;
    vitna_sb_init(&seg);
    for (;;) {
        vitna_sb_clear(&seg);
        while (*p && *p != '/') {
            if (*p == '~') {
                if (p[1] == '0') {
                    vitna_sb_puts(&seg, "~");
                    p += 2;
                } else if (p[1] == '1') {
                    vitna_sb_puts(&seg, "/");
                    p += 2;
                } else {
                    vitna_sb_free(&seg);
                    set_err(c, "invalid escape in `$ref` pointer `%s`", ref);
                    return NULL;
                }
            } else {
                vitna_sb_append(&seg, p, 1);
                p++;
            }
        }
        if (!seg.ok) {
            vitna_sb_free(&seg);
            set_err(c, "out of memory");
            return NULL;
        }
        if (cur->type == VITNA_JSON_OBJECT) {
            const vitna_json_value_t* next = NULL;
            for (size_t i = 0; i < cur->u.object.count; i++) {
                if (cur->u.object.members[i].key_len == seg.len &&
                    memcmp(cur->u.object.members[i].key, seg.data, seg.len) == 0) {
                    next = cur->u.object.members[i].value;
                    break;
                }
            }
            if (!next) {
                vitna_sb_free(&seg);
                set_err(c, "`$ref` target `%s` was not found in the schema", ref);
                return NULL;
            }
            cur = next;
        } else if (cur->type == VITNA_JSON_ARRAY) {
            if (seg.len == 0) {
                vitna_sb_free(&seg);
                set_err(c, "`$ref` array segment is empty in `%s`", ref);
                return NULL;
            }
            size_t idx = 0;
            for (size_t i = 0; i < seg.len; i++) {
                if (seg.data[i] < '0' || seg.data[i] > '9') {
                    vitna_sb_free(&seg);
                    set_err(c, "`$ref` target `%s` uses non-numeric array index", ref);
                    return NULL;
                }
                idx = idx * 10 + (size_t)(seg.data[i] - '0');
            }
            if (idx >= cur->u.array.count) {
                vitna_sb_free(&seg);
                set_err(c, "`$ref` target `%s` is out of array bounds", ref);
                return NULL;
            }
            cur = cur->u.array.items[idx];
        } else {
            vitna_sb_free(&seg);
            set_err(c, "`$ref` target `%s` traverses a non-container value", ref);
            return NULL;
        }
        if (*p == '\0') break;
        p++; /* skip '/' */
    }
    vitna_sb_free(&seg);
    return cur;
}

static bool is_annotation_keyword(const char* k) {
    static const char* const ok[] = {
        "$schema", "$id", "id", "$comment", "$defs", "definitions",
        "title", "description", "default", "examples", "deprecated",
        "readOnly", "writeOnly", NULL
    };
    for (size_t i = 0; ok[i]; i++) {
        if (strcmp(k, ok[i]) == 0) return true;
    }
    return false;
}

static bool is_supported_keyword(const char* k) {
    static const char* const ok[] = {
        "type", "properties", "required", "additionalProperties",
        "minProperties", "maxProperties", "items", "minItems", "maxItems",
        "minLength", "maxLength", "enum", "const", "$ref", "anyOf", "oneOf", NULL
    };
    for (size_t i = 0; ok[i]; i++) {
        if (strcmp(k, ok[i]) == 0) return true;
    }
    return is_annotation_keyword(k);
}

static bool parse_type_name(const char* name, uint8_t* mask) {
    if (strcmp(name, "null") == 0) { *mask |= JS_T_NULL; return true; }
    if (strcmp(name, "boolean") == 0) { *mask |= JS_T_BOOL; return true; }
    if (strcmp(name, "integer") == 0) { *mask |= JS_T_INT; return true; }
    if (strcmp(name, "number") == 0) { *mask |= (JS_T_NUMBER | JS_T_INT); return true; }
    if (strcmp(name, "string") == 0) { *mask |= JS_T_STRING; return true; }
    if (strcmp(name, "array") == 0) { *mask |= JS_T_ARRAY; return true; }
    if (strcmp(name, "object") == 0) { *mask |= JS_T_OBJECT; return true; }
    return false;
}

static uint8_t node_slots(const vitna_jschema_t* s, uint16_t idx) {
    const js_node_t* n = &s->nodes[idx];
    uint8_t slots = 0;
    if (n->is_union) {
        for (int i = 0; i < JS_SLOT_COUNT; i++) {
            if (n->union_branch[i] != JS_NODE_NONE) slots |= (uint8_t)(1u << i);
        }
        return slots;
    }
    if (n->n_enums > 0) {
        for (uint16_t i = 0; i < n->n_enums; i++) {
            unsigned char b = (unsigned char)n->enums[i].bytes[0];
            if (b == 'n') slots |= (1u << JS_SLOT_NULL);
            else if (b == 't' || b == 'f') slots |= (1u << JS_SLOT_BOOL);
            else if (b == '"' ) slots |= (1u << JS_SLOT_STR);
            else if (b == '[') slots |= (1u << JS_SLOT_ARR);
            else if (b == '{') slots |= (1u << JS_SLOT_OBJ);
            else slots |= (1u << JS_SLOT_NUM);
        }
        return slots;
    }
    if (n->types & JS_T_NULL) slots |= (1u << JS_SLOT_NULL);
    if (n->types & JS_T_BOOL) slots |= (1u << JS_SLOT_BOOL);
    if (n->types & (JS_T_INT | JS_T_NUMBER)) slots |= (1u << JS_SLOT_NUM);
    if (n->types & JS_T_STRING) slots |= (1u << JS_SLOT_STR);
    if (n->types & JS_T_ARRAY) slots |= (1u << JS_SLOT_ARR);
    if (n->types & JS_T_OBJECT) slots |= (1u << JS_SLOT_OBJ);
    return slots;
}

static bool add_enum_bytes(compiler_t* c, uint16_t node_idx, const char* bytes, size_t len, bool reject_dup) {
    js_node_t* n = &c->s->nodes[node_idx];
    for (uint16_t i = 0; i < n->n_enums; i++) {
        if (n->enums[i].len == len && memcmp(n->enums[i].bytes, bytes, len) == 0) {
            if (reject_dup) return set_err(c, "`oneOf` branches overlap on identical literal `%.*s`", (int)len, bytes);
            return true; /* deduplicate for anyOf / enum */
        }
    }
    if (n->n_enums >= VITNA_JSCHEMA_MAX_ENUM) {
        return set_err(c, "`enum` supports at most %d values", VITNA_JSCHEMA_MAX_ENUM);
    }
    js_enum_val_t* next = (js_enum_val_t*)realloc(n->enums, (size_t)(n->n_enums + 1) * sizeof(js_enum_val_t));
    if (!next) return set_err(c, "out of memory");
    n->enums = next;
    char* copy = (char*)malloc(len + 1);
    if (!copy) return set_err(c, "out of memory");
    memcpy(copy, bytes, len);
    copy[len] = '\0';
    n->enums[n->n_enums].bytes = copy;
    n->enums[n->n_enums].len = len;
    n->n_enums++;
    return true;
}

static bool add_prop(compiler_t* c, uint16_t node_idx, const char* key, size_t key_len, uint16_t child_idx, uint8_t* out_prop_idx) {
    js_node_t* n = &c->s->nodes[node_idx];
    if (n->n_props >= VITNA_JSCHEMA_MAX_PROPS) {
        return set_err(c, "object schema exceeds maximum of %d properties", VITNA_JSCHEMA_MAX_PROPS);
    }
    vitna_strbuf_t esc;
    vitna_sb_init(&esc);
    if (!escape_json_inner(&esc, key, key_len)) {
        vitna_sb_free(&esc);
        return set_err(c, "out of memory");
    }
    char* kcopy = (char*)malloc(key_len + 1);
    char* jcopy = (char*)malloc(esc.len + 1);
    js_prop_t* next = (js_prop_t*)realloc(n->props, (size_t)(n->n_props + 1) * sizeof(js_prop_t));
    if (!kcopy || !jcopy || !next) {
        free(kcopy);
        free(jcopy);
        vitna_sb_free(&esc);
        return set_err(c, "out of memory");
    }
    const size_t jlen = esc.len;
    memcpy(kcopy, key, key_len);
    kcopy[key_len] = '\0';
    memcpy(jcopy, esc.data ? esc.data : "", jlen);
    jcopy[jlen] = '\0';
    vitna_sb_free(&esc);

    n->props = next;
    uint8_t pidx = n->n_props++;
    n->props[pidx].key = kcopy;
    n->props[pidx].key_len = key_len;
    n->props[pidx].json_key = jcopy;
    n->props[pidx].json_key_len = jlen;
    n->props[pidx].node = child_idx;
    if (out_prop_idx) *out_prop_idx = pidx;
    return true;
}

static uint16_t compile_value(compiler_t* c, const vitna_json_value_t* v, int ref_hops);

static uint16_t compile_union(compiler_t* c, uint16_t node_idx, const vitna_json_value_t* arr, bool is_one_of, int ref_hops) {
    if (arr->type != VITNA_JSON_ARRAY || arr->u.array.count == 0) {
        set_err(c, "`%s` must be a non-empty array of schemas", is_one_of ? "oneOf" : "anyOf");
        return JS_NODE_NONE;
    }
    size_t nb = arr->u.array.count;
    uint16_t* branches = (uint16_t*)malloc(nb * sizeof(uint16_t));
    if (!branches) {
        set_err(c, "out of memory");
        return JS_NODE_NONE;
    }
    bool all_enums = true;
    for (size_t i = 0; i < nb; i++) {
        branches[i] = compile_value(c, arr->u.array.items[i], ref_hops);
        if (branches[i] == JS_NODE_NONE) {
            free(branches);
            return JS_NODE_NONE;
        }
        const js_node_t* b = &c->s->nodes[branches[i]];
        if (b->is_union || b->n_enums == 0) all_enums = false;
    }

    if (all_enums) {
        /* Combine enum/const branches into one enum node. */
        for (size_t i = 0; i < nb; i++) {
            uint16_t bidx = branches[i];
            uint16_t ne = c->s->nodes[bidx].n_enums;
            for (uint16_t j = 0; j < ne; j++) {
                const char* bytes = c->s->nodes[bidx].enums[j].bytes;
                size_t len = c->s->nodes[bidx].enums[j].len;
                if (!add_enum_bytes(c, node_idx, bytes, len, is_one_of)) {
                    free(branches);
                    return JS_NODE_NONE;
                }
            }
        }
        free(branches);
        return node_idx;
    }

    /* Otherwise require pairwise disjoint JSON type slots across branches. */
    uint16_t map[JS_SLOT_COUNT];
    for (int s = 0; s < JS_SLOT_COUNT; s++) map[s] = JS_NODE_NONE;

    for (size_t i = 0; i < nb; i++) {
        uint16_t bidx = branches[i];
        const js_node_t* b = &c->s->nodes[bidx];
        if (b->is_union) {
            for (int s = 0; s < JS_SLOT_COUNT; s++) {
                if (b->union_branch[s] == JS_NODE_NONE) continue;
                if (map[s] != JS_NODE_NONE) {
                    free(branches);
                    set_err(c, "`%s` branches with overlapping JSON types are not supported", is_one_of ? "oneOf" : "anyOf");
                    return JS_NODE_NONE;
                }
                map[s] = b->union_branch[s];
            }
        } else {
            uint8_t slots = node_slots(c->s, bidx);
            for (int s = 0; s < JS_SLOT_COUNT; s++) {
                if (!(slots & (1u << s))) continue;
                if (map[s] != JS_NODE_NONE) {
                    free(branches);
                    set_err(c, "`%s` branches with overlapping JSON types are not supported", is_one_of ? "oneOf" : "anyOf");
                    return JS_NODE_NONE;
                }
                map[s] = bidx;
            }
        }
    }
    free(branches);

    js_node_t* n = &c->s->nodes[node_idx];
    n->is_union = true;
    for (int s = 0; s < JS_SLOT_COUNT; s++) n->union_branch[s] = map[s];
    return node_idx;
}

static uint16_t compile_value(compiler_t* c, const vitna_json_value_t* v, int ref_hops) {
    if (!v || v->type != VITNA_JSON_OBJECT) {
        set_err(c, "JSON Schema must be an object");
        return JS_NODE_NONE;
    }

    uint16_t existing = JS_NODE_NONE;
    if (memo_find(c, v, &existing)) return existing;

    /* Validate all keywords first so unsupported constraints always fail closed. */
    const vitna_json_value_t* v_ref = NULL;
    const vitna_json_value_t* v_type = NULL;
    const vitna_json_value_t* v_props = NULL;
    const vitna_json_value_t* v_req = NULL;
    const vitna_json_value_t* v_addl = NULL;
    const vitna_json_value_t* v_minp = NULL;
    const vitna_json_value_t* v_maxp = NULL;
    const vitna_json_value_t* v_items = NULL;
    const vitna_json_value_t* v_mini = NULL;
    const vitna_json_value_t* v_maxi = NULL;
    const vitna_json_value_t* v_minl = NULL;
    const vitna_json_value_t* v_maxl = NULL;
    const vitna_json_value_t* v_enum = NULL;
    const vitna_json_value_t* v_const = NULL;
    const vitna_json_value_t* v_anyof = NULL;
    const vitna_json_value_t* v_oneof = NULL;
    size_t non_ref_constraints = 0;

    for (size_t i = 0; i < v->u.object.count; i++) {
        const char* k = v->u.object.members[i].key;
        const vitna_json_value_t* val = v->u.object.members[i].value;
        if (!is_supported_keyword(k)) {
            set_err(c, "unsupported JSON Schema keyword `%s`", k);
            return JS_NODE_NONE;
        }
        if (is_annotation_keyword(k)) continue;
        if (strcmp(k, "$ref") == 0) {
            v_ref = val;
            continue;
        }
        non_ref_constraints++;
        if (strcmp(k, "type") == 0) v_type = val;
        else if (strcmp(k, "properties") == 0) v_props = val;
        else if (strcmp(k, "required") == 0) v_req = val;
        else if (strcmp(k, "additionalProperties") == 0) v_addl = val;
        else if (strcmp(k, "minProperties") == 0) v_minp = val;
        else if (strcmp(k, "maxProperties") == 0) v_maxp = val;
        else if (strcmp(k, "items") == 0) v_items = val;
        else if (strcmp(k, "minItems") == 0) v_mini = val;
        else if (strcmp(k, "maxItems") == 0) v_maxi = val;
        else if (strcmp(k, "minLength") == 0) v_minl = val;
        else if (strcmp(k, "maxLength") == 0) v_maxl = val;
        else if (strcmp(k, "enum") == 0) v_enum = val;
        else if (strcmp(k, "const") == 0) v_const = val;
        else if (strcmp(k, "anyOf") == 0) v_anyof = val;
        else if (strcmp(k, "oneOf") == 0) v_oneof = val;
    }

    if (v_ref) {
        if (non_ref_constraints > 0) {
            set_err(c, "sibling validation keywords alongside `$ref` are not supported");
            return JS_NODE_NONE;
        }
        if (ref_hops >= JS_MAX_REF_HOPS) {
            set_err(c, "cyclic `$ref` detected in schema");
            return JS_NODE_NONE;
        }
        const char* ref_str = vitna_json_as_string(v_ref);
        if (!ref_str) {
            set_err(c, "`$ref` must be a string");
            return JS_NODE_NONE;
        }
        const vitna_json_value_t* target = resolve_pointer(c, ref_str);
        if (!target) return JS_NODE_NONE;
        return compile_value(c, target, ref_hops + 1);
    }

    if (v_anyof && v_oneof) {
        set_err(c, "combining `anyOf` and `oneOf` in the same schema object is not supported");
        return JS_NODE_NONE;
    }
    if ((v_anyof || v_oneof) && non_ref_constraints > 1) {
        set_err(c, "combining `%s` with sibling validation keywords is not supported", v_anyof ? "anyOf" : "oneOf");
        return JS_NODE_NONE;
    }

    uint16_t idx = alloc_node(c);
    if (idx == JS_NODE_NONE) return JS_NODE_NONE;
    /* Memoize before descending so recursive $ref cycles reuse this node. */
    if (!memo_put(c, v, idx)) return JS_NODE_NONE;

    if (v_anyof || v_oneof) {
        return compile_union(c, idx, v_anyof ? v_anyof : v_oneof, v_oneof != NULL, 0);
    }

    /* type */
    uint8_t types = JS_T_ALL;
    if (v_type) {
        types = 0;
        if (v_type->type == VITNA_JSON_STRING) {
            if (!parse_type_name(v_type->u.string.ptr, &types)) {
                set_err(c, "unknown JSON Schema type `%s`", v_type->u.string.ptr);
                return JS_NODE_NONE;
            }
        } else if (v_type->type == VITNA_JSON_ARRAY && v_type->u.array.count > 0) {
            for (size_t i = 0; i < v_type->u.array.count; i++) {
                const char* tn = vitna_json_as_string(v_type->u.array.items[i]);
                if (!tn || !parse_type_name(tn, &types)) {
                    set_err(c, "invalid entry in JSON Schema `type` array");
                    return JS_NODE_NONE;
                }
            }
        } else {
            set_err(c, "`type` must be a type name or non-empty array of type names");
            return JS_NODE_NONE;
        }
    }
    c->s->nodes[idx].types = types;

    /* const / enum */
    if (v_const && v_enum) {
        set_err(c, "combining `const` and `enum` on the same schema is not supported");
        return JS_NODE_NONE;
    }
    if (v_const) {
        if (!value_matches_types(v_const, types)) {
            set_err(c, "`const` value does not match `type`");
            return JS_NODE_NONE;
        }
        vitna_strbuf_t sb;
        vitna_sb_init(&sb);
        bool ok = serialize_canonical(v_const, &sb);
        if (!ok) {
            vitna_sb_free(&sb);
            set_err(c, "out of memory");
            return JS_NODE_NONE;
        }
        ok = add_enum_bytes(c, idx, sb.data, sb.len, false);
        vitna_sb_free(&sb);
        if (!ok) return JS_NODE_NONE;
    } else if (v_enum) {
        if (v_enum->type != VITNA_JSON_ARRAY || v_enum->u.array.count == 0) {
            set_err(c, "`enum` must be a non-empty array");
            return JS_NODE_NONE;
        }
        vitna_strbuf_t sb;
        vitna_sb_init(&sb);
        size_t added = 0;
        for (size_t i = 0; i < v_enum->u.array.count; i++) {
            const vitna_json_value_t* item = v_enum->u.array.items[i];
            if (!value_matches_types(item, types)) continue;
            vitna_sb_clear(&sb);
            if (!serialize_canonical(item, &sb) || !add_enum_bytes(c, idx, sb.data, sb.len, false)) {
                vitna_sb_free(&sb);
                return JS_NODE_NONE;
            }
            added++;
        }
        vitna_sb_free(&sb);
        if (added == 0) {
            set_err(c, "`enum` contains no values matching `type`");
            return JS_NODE_NONE;
        }
    }

    /* String bounds */
    if (v_minl) {
        uint16_t ml = 0;
        if (!is_nonneg_int(v_minl, &ml)) {
            set_err(c, "`minLength` must be a non-negative integer");
            return JS_NODE_NONE;
        }
        c->s->nodes[idx].min_len = ml;
    }
    if (v_maxl) {
        uint16_t ml = 0;
        if (!is_nonneg_int(v_maxl, &ml)) {
            set_err(c, "`maxLength` must be a non-negative integer");
            return JS_NODE_NONE;
        }
        c->s->nodes[idx].max_len = ml;
        c->s->nodes[idx].has_max_len = true;
    }
    if (c->s->nodes[idx].has_max_len && c->s->nodes[idx].min_len > c->s->nodes[idx].max_len) {
        set_err(c, "`minLength` exceeds `maxLength`");
        return JS_NODE_NONE;
    }

    /* Array constraints */
    if (v_items) {
        if (v_items->type != VITNA_JSON_OBJECT) {
            set_err(c, "`items` must be a schema object (tuple schemas are not supported)");
            return JS_NODE_NONE;
        }
        uint16_t item_idx = compile_value(c, v_items, 0);
        if (item_idx == JS_NODE_NONE) return JS_NODE_NONE;
        c->s->nodes[idx].items_node = item_idx;
    }
    if (v_mini) {
        uint16_t mi = 0;
        if (!is_nonneg_int(v_mini, &mi)) {
            set_err(c, "`minItems` must be a non-negative integer");
            return JS_NODE_NONE;
        }
        c->s->nodes[idx].min_items = mi;
    }
    if (v_maxi) {
        uint16_t ma = 0;
        if (!is_nonneg_int(v_maxi, &ma)) {
            set_err(c, "`maxItems` must be a non-negative integer");
            return JS_NODE_NONE;
        }
        c->s->nodes[idx].max_items = ma;
        c->s->nodes[idx].has_max_items = true;
    }
    if (c->s->nodes[idx].has_max_items && c->s->nodes[idx].min_items > c->s->nodes[idx].max_items) {
        set_err(c, "`minItems` exceeds `maxItems`");
        return JS_NODE_NONE;
    }

    /* Object constraints */
    if (v_addl) {
        bool allow = true;
        if (vitna_json_as_bool(v_addl, &allow)) {
            c->s->nodes[idx].additional_allowed = allow;
            c->s->nodes[idx].additional_node = allow ? 0 : JS_NODE_NONE;
        } else if (v_addl->type == VITNA_JSON_OBJECT) {
            uint16_t addl_idx = compile_value(c, v_addl, 0);
            if (addl_idx == JS_NODE_NONE) return JS_NODE_NONE;
            c->s->nodes[idx].additional_allowed = true;
            c->s->nodes[idx].additional_node = addl_idx;
        } else {
            set_err(c, "`additionalProperties` must be a boolean or schema object");
            return JS_NODE_NONE;
        }
    }

    if (v_props) {
        if (v_props->type != VITNA_JSON_OBJECT) {
            set_err(c, "`properties` must be an object");
            return JS_NODE_NONE;
        }
        for (size_t i = 0; i < v_props->u.object.count; i++) {
            const vitna_json_member_t* m = &v_props->u.object.members[i];
            uint16_t child_idx = compile_value(c, m->value, 0);
            if (child_idx == JS_NODE_NONE) return JS_NODE_NONE;
            if (!add_prop(c, idx, m->key, m->key_len, child_idx, NULL)) return JS_NODE_NONE;
        }
    }

    if (v_req) {
        if (v_req->type != VITNA_JSON_ARRAY) {
            set_err(c, "`required` must be an array of property names");
            return JS_NODE_NONE;
        }
        for (size_t i = 0; i < v_req->u.array.count; i++) {
            const vitna_json_value_t* rk = v_req->u.array.items[i];
            if (rk->type != VITNA_JSON_STRING) {
                set_err(c, "each entry of `required` must be a string");
                return JS_NODE_NONE;
            }
            js_node_t* n = &c->s->nodes[idx];
            int found = -1;
            for (uint8_t p = 0; p < n->n_props; p++) {
                if (n->props[p].key_len == rk->u.string.len &&
                    memcmp(n->props[p].key, rk->u.string.ptr, rk->u.string.len) == 0) {
                    found = (int)p;
                    break;
                }
            }
            if (found < 0) {
                if (!n->additional_allowed) {
                    set_err(c, "required property `%s` is not declared in `properties` and `additionalProperties` is false", rk->u.string.ptr);
                    return JS_NODE_NONE;
                }
                uint8_t pidx = 0;
                uint16_t addl = n->additional_node;
                if (!add_prop(c, idx, rk->u.string.ptr, rk->u.string.len, addl, &pidx)) return JS_NODE_NONE;
                found = (int)pidx;
            }
            c->s->nodes[idx].required_mask |= (1ULL << found);
        }
    }

    if (v_minp) {
        uint16_t mp = 0;
        if (!is_nonneg_int(v_minp, &mp)) {
            set_err(c, "`minProperties` must be a non-negative integer");
            return JS_NODE_NONE;
        }
        c->s->nodes[idx].min_props = mp;
    }
    if (v_maxp) {
        uint16_t mp = 0;
        if (!is_nonneg_int(v_maxp, &mp)) {
            set_err(c, "`maxProperties` must be a non-negative integer");
            return JS_NODE_NONE;
        }
        c->s->nodes[idx].max_props = mp;
        c->s->nodes[idx].has_max_props = true;
    }

    const js_node_t* fn = &c->s->nodes[idx];
    unsigned req_cnt = popcount64(fn->required_mask);
    if (fn->has_max_props && fn->max_props < req_cnt) {
        set_err(c, "`maxProperties` (%u) is smaller than `required` count (%u)", (unsigned)fn->max_props, req_cnt);
        return JS_NODE_NONE;
    }
    if (fn->has_max_props && fn->min_props > fn->max_props) {
        set_err(c, "`minProperties` exceeds `maxProperties`");
        return JS_NODE_NONE;
    }
    if (!fn->additional_allowed && fn->min_props > fn->n_props) {
        set_err(c, "`minProperties` (%u) exceeds declared properties (%u) with `additionalProperties: false`",
                (unsigned)fn->min_props, (unsigned)fn->n_props);
        return JS_NODE_NONE;
    }

    return idx;
}

vitna_jschema_t* vitna_jschema_compile(const vitna_json_value_t* root, char* err, size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    vitna_jschema_t* s = (vitna_jschema_t*)calloc(1, sizeof(vitna_jschema_t));
    if (!s) {
        if (err && err_len > 0) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    compiler_t c;
    memset(&c, 0, sizeof(c));
    c.root = root;
    c.s = s;
    c.err = err;
    c.err_len = err_len;

    /* Node 0 is always the unconstrained `any` schema. */
    uint16_t any_idx = alloc_node(&c);
    if (any_idx != 0) {
        vitna_jschema_free(s);
        free(c.memo);
        return NULL;
    }

    uint16_t root_idx = compile_value(&c, root, 0);
    free(c.memo);
    if (root_idx == JS_NODE_NONE) {
        vitna_jschema_free(s);
        return NULL;
    }
    s->root_node = root_idx;
    return s;
}

void vitna_jschema_free(vitna_jschema_t* s) {
    if (!s) return;
    for (uint16_t i = 0; i < s->n_nodes; i++) {
        js_node_t* n = &s->nodes[i];
        for (uint8_t p = 0; p < n->n_props; p++) {
            free(n->props[p].key);
            free(n->props[p].json_key);
        }
        free(n->props);
        for (uint16_t e = 0; e < n->n_enums; e++) {
            free(n->enums[e].bytes);
        }
        free(n->enums);
    }
    free(s->nodes);
    free(s);
}

/* --- Incremental PDA runtime --- */

static bool fail_state(vitna_jschema_state_t* st) {
    st->failed = true;
    return false;
}

static bool is_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static bool is_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

static bool is_hex(unsigned char c) {
    return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static bool enum_bit(const uint64_t mask[4], uint16_t idx) {
    return (mask[idx >> 6] & (1ULL << (idx & 63))) != 0;
}

static void enum_set(uint64_t mask[4], uint16_t idx) {
    mask[idx >> 6] |= (1ULL << (idx & 63));
}

static bool enum_empty(const uint64_t mask[4]) {
    return (mask[0] | mask[1] | mask[2] | mask[3]) == 0;
}

static void clear_leaf(vitna_jschema_state_t* st) {
    st->sub = 0;
    st->lit = 0;
    st->str_chars = 0;
    st->key_pos = 0;
    st->key_cand = 0;
    st->enum_pos = 0;
    memset(st->enum_mask, 0, sizeof(st->enum_mask));
    st->utf8_left = 0;
    st->utf8_lo = 0x80;
    st->utf8_hi = 0xBF;
    st->in_key = false;
    st->key_strict = false;
}

static void value_done(vitna_jschema_state_t* st) {
    clear_leaf(st);
    if (st->depth == 0) {
        st->done = true;
        st->state = S_DONE;
    } else {
        vitna_jschema_frame_t* f = &st->stack[st->depth - 1];
        if (f->kind == 'A' && f->count < 0xFFFFu) f->count++;
        st->state = S_AFTER;
    }
}

static bool push_container(vitna_jschema_state_t* st, uint16_t node_idx, uint8_t kind, uint8_t next_state) {
    if (st->depth >= VITNA_JSCHEMA_MAX_DEPTH) return fail_state(st);
    vitna_jschema_frame_t* f = &st->stack[st->depth++];
    memset(f, 0, sizeof(*f));
    f->node = node_idx;
    f->kind = kind;
    st->state = next_state;
    return true;
}

static bool close_container(vitna_jschema_state_t* st) {
    st->depth--;
    value_done(st);
    return true;
}

static bool obj_can_close(const js_node_t* n, const vitna_jschema_frame_t* f) {
    return (f->seen_props & n->required_mask) == n->required_mask && f->count >= n->min_props;
}

static bool obj_can_add_prop(const js_node_t* n, const vitna_jschema_frame_t* f) {
    if (n->has_max_props && f->count >= n->max_props) return false;
    if (n->additional_allowed) return true;
    return (f->seen_props & mask_for_n(n->n_props)) != mask_for_n(n->n_props);
}

static bool start_object_key(const vitna_jschema_t* s, vitna_jschema_state_t* st) {
    const vitna_jschema_frame_t* f = &st->stack[st->depth - 1];
    const js_node_t* n = &s->nodes[f->node];
    if (!obj_can_add_prop(n, f)) return fail_state(st);

    const uint64_t all_mask = mask_for_n(n->n_props);
    const uint64_t unseen_req = n->required_mask & ~f->seen_props;
    const unsigned req_left = popcount64(unseen_req);
    const bool must_be_req = n->has_max_props && ((unsigned)f->count + req_left >= (unsigned)n->max_props);

    clear_leaf(st);
    st->in_key = true;
    st->state = S_STRING;
    st->sub = STR_NORMAL;
    st->key_pos = 0;
    if (must_be_req) {
        st->key_strict = true;
        st->key_cand = unseen_req;
    } else if (!n->additional_allowed) {
        st->key_strict = true;
        st->key_cand = all_mask & ~f->seen_props;
    } else {
        st->key_strict = false;
        st->key_cand = all_mask;
    }
    return true;
}

static bool start_value(const vitna_jschema_t* s, vitna_jschema_state_t* st, unsigned char c) {
    uint16_t node_idx = st->cur_node;
    const js_node_t* n = &s->nodes[node_idx];

    /* Resolve union dispatch on first byte. */
    if (n->is_union) {
        int slot = -1;
        if (c == 'n') slot = JS_SLOT_NULL;
        else if (c == 't' || c == 'f') slot = JS_SLOT_BOOL;
        else if (c == '-' || is_digit(c)) slot = JS_SLOT_NUM;
        else if (c == '"') slot = JS_SLOT_STR;
        else if (c == '[') slot = JS_SLOT_ARR;
        else if (c == '{') slot = JS_SLOT_OBJ;
        if (slot < 0 || n->union_branch[slot] == JS_NODE_NONE) return fail_state(st);
        node_idx = n->union_branch[slot];
        st->cur_node = node_idx;
        n = &s->nodes[node_idx];
    }

    /* Enum / const literal prefix matching. */
    if (n->n_enums > 0) {
        uint64_t next_mask[4] = {0, 0, 0, 0};
        bool any_longer = false;
        for (uint16_t i = 0; i < n->n_enums; i++) {
            if (n->enums[i].len > 0 && (unsigned char)n->enums[i].bytes[0] == c) {
                enum_set(next_mask, i);
                if (n->enums[i].len > 1) any_longer = true;
            }
        }
        if (enum_empty(next_mask)) return fail_state(st);
        if (!any_longer) {
            value_done(st);
            return true;
        }
        clear_leaf(st);
        memcpy(st->enum_mask, next_mask, sizeof(next_mask));
        st->enum_pos = 1;
        st->state = S_ENUM;
        return true;
    }

    switch (c) {
        case '{':
            if (!(n->types & JS_T_OBJECT)) return fail_state(st);
            return push_container(st, node_idx, 'O', S_OBJ_OPEN);
        case '[':
            if (!(n->types & JS_T_ARRAY)) return fail_state(st);
            return push_container(st, node_idx, 'A', S_ARR_OPEN);
        case '"':
            if (!(n->types & JS_T_STRING)) return fail_state(st);
            clear_leaf(st);
            st->in_key = false;
            st->state = S_STRING;
            st->sub = STR_NORMAL;
            return true;
        case '-':
            if (!(n->types & (JS_T_INT | JS_T_NUMBER))) return fail_state(st);
            clear_leaf(st);
            st->state = S_NUMBER;
            st->sub = N_MINUS;
            return true;
        case '0':
            if (!(n->types & (JS_T_INT | JS_T_NUMBER))) return fail_state(st);
            clear_leaf(st);
            st->state = S_NUMBER;
            st->sub = N_ZERO;
            return true;
        case 't':
        case 'f':
            if (!(n->types & JS_T_BOOL)) return fail_state(st);
            clear_leaf(st);
            st->state = S_LITERAL;
            st->lit = c;
            st->sub = 1;
            return true;
        case 'n':
            if (!(n->types & JS_T_NULL)) return fail_state(st);
            clear_leaf(st);
            st->state = S_LITERAL;
            st->lit = c;
            st->sub = 1;
            return true;
        default:
            if (c >= '1' && c <= '9') {
                if (!(n->types & (JS_T_INT | JS_T_NUMBER))) return fail_state(st);
                clear_leaf(st);
                st->state = S_NUMBER;
                st->sub = N_INT;
                return true;
            }
            return fail_state(st);
    }
}

static bool number_continue(vitna_jschema_state_t* st, bool allow_float, unsigned char c) {
    switch (st->sub) {
        case N_MINUS:
            if (c == '0') { st->sub = N_ZERO; return true; }
            if (c >= '1' && c <= '9') { st->sub = N_INT; return true; }
            return false;
        case N_ZERO:
            if (allow_float && c == '.') { st->sub = N_DOT; return true; }
            if (allow_float && (c == 'e' || c == 'E')) { st->sub = N_EXP; return true; }
            return false;
        case N_INT:
            if (is_digit(c)) return true;
            if (allow_float && c == '.') { st->sub = N_DOT; return true; }
            if (allow_float && (c == 'e' || c == 'E')) { st->sub = N_EXP; return true; }
            return false;
        case N_DOT:
            if (is_digit(c)) { st->sub = N_FRAC; return true; }
            return false;
        case N_FRAC:
            if (is_digit(c)) return true;
            if (allow_float && (c == 'e' || c == 'E')) { st->sub = N_EXP; return true; }
            return false;
        case N_EXP:
            if (c == '+' || c == '-') { st->sub = N_EXP_SIGN; return true; }
            if (is_digit(c)) { st->sub = N_EXP_DIGITS; return true; }
            return false;
        case N_EXP_SIGN:
            if (is_digit(c)) { st->sub = N_EXP_DIGITS; return true; }
            return false;
        default:
            return is_digit(c);
    }
}

static bool number_complete(uint8_t sub) {
    return sub == N_ZERO || sub == N_INT || sub == N_FRAC || sub == N_EXP_DIGITS;
}

static uint64_t filter_key_cand(const js_node_t* n, uint64_t cand, uint16_t pos, unsigned char c) {
    uint64_t next = 0;
    uint64_t m = cand;
    while (m) {
        uint64_t lsb = m & (~m + 1);
        unsigned idx = popcount64(lsb - 1);
        m ^= lsb;
        if (n->props[idx].json_key_len > pos && (unsigned char)n->props[idx].json_key[pos] == c) {
            next |= lsb;
        }
    }
    return next;
}

static int find_exact_key(const js_node_t* n, uint64_t cand, uint16_t pos) {
    uint64_t m = cand;
    while (m) {
        uint64_t lsb = m & (~m + 1);
        unsigned idx = popcount64(lsb - 1);
        m ^= lsb;
        if (n->props[idx].json_key_len == pos) return (int)idx;
    }
    return -1;
}

static bool string_byte(const vitna_jschema_t* s, vitna_jschema_state_t* st, unsigned char c) {
    /* Strict object key matching (additionalProperties: false or remaining slots must be required keys). */
    if (st->in_key && st->key_strict) {
        vitna_jschema_frame_t* f = &st->stack[st->depth - 1];
        const js_node_t* n = &s->nodes[f->node];
        if (c == '"') {
            int idx = find_exact_key(n, st->key_cand, st->key_pos);
            if (idx < 0) return fail_state(st);
            f->seen_props |= (1ULL << idx);
            if (f->count < 0xFFFFu) f->count++;
            f->cur_child = n->props[idx].node;
            clear_leaf(st);
            st->state = S_COLON;
            return true;
        }
        uint64_t next = filter_key_cand(n, st->key_cand, st->key_pos, c);
        if (next == 0) return fail_state(st);
        st->key_cand = next;
        if (st->key_pos < 0xFFFFu) st->key_pos++;
        return true;
    }

    /* Non-strict object key or string value: validate RFC 8259 UTF-8 & escapes. */
    if (st->utf8_left) {
        if (c < st->utf8_lo || c > st->utf8_hi) return fail_state(st);
        st->utf8_left--;
        st->utf8_lo = 0x80;
        st->utf8_hi = 0xBF;
        if (st->in_key && st->key_cand) {
            const js_node_t* n = &s->nodes[st->stack[st->depth - 1].node];
            st->key_cand = filter_key_cand(n, st->key_cand, st->key_pos, c);
            if (st->key_pos < 0xFFFFu) st->key_pos++;
        }
        return true;
    }
    switch (st->sub) {
        case STR_ESCAPE:
            if (c == 'u') {
                st->sub = STR_U1;
            } else if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                st->sub = STR_NORMAL;
            } else {
                return fail_state(st);
            }
            if (st->in_key && st->key_cand) {
                const js_node_t* n = &s->nodes[st->stack[st->depth - 1].node];
                st->key_cand = filter_key_cand(n, st->key_cand, st->key_pos, c);
                if (st->key_pos < 0xFFFFu) st->key_pos++;
            }
            return true;
        case STR_U1:
        case STR_U2:
        case STR_U3:
        case STR_U4:
            if (!is_hex(c)) return fail_state(st);
            st->sub = (st->sub == STR_U4) ? STR_NORMAL : (uint8_t)(st->sub + 1);
            if (st->in_key && st->key_cand) {
                const js_node_t* n = &s->nodes[st->stack[st->depth - 1].node];
                st->key_cand = filter_key_cand(n, st->key_cand, st->key_pos, c);
                if (st->key_pos < 0xFFFFu) st->key_pos++;
            }
            return true;
        default:
            break;
    }

    if (c == '"') {
        if (st->in_key) {
            vitna_jschema_frame_t* f = &st->stack[st->depth - 1];
            const js_node_t* n = &s->nodes[f->node];
            int idx = find_exact_key(n, st->key_cand, st->key_pos);
            if (idx >= 0) {
                if (f->seen_props & (1ULL << idx)) return fail_state(st); /* duplicate declared key */
                f->seen_props |= (1ULL << idx);
                f->cur_child = n->props[idx].node;
            } else {
                f->cur_child = n->additional_node;
            }
            if (f->count < 0xFFFFu) f->count++;
            clear_leaf(st);
            st->state = S_COLON;
            return true;
        }
        const js_node_t* n = &s->nodes[st->cur_node];
        if (st->str_chars < n->min_len) return fail_state(st);
        value_done(st);
        return true;
    }

    /* Enforce maxLength before starting a new character in a string value. */
    if (!st->in_key) {
        const js_node_t* n = &s->nodes[st->cur_node];
        if (n->has_max_len && st->str_chars >= n->max_len) return fail_state(st);
    }

    if (c == '\\') {
        st->sub = STR_ESCAPE;
        if (!st->in_key && st->str_chars < 0xFFFFu) st->str_chars++;
        if (st->in_key && st->key_cand) {
            const js_node_t* n = &s->nodes[st->stack[st->depth - 1].node];
            st->key_cand = filter_key_cand(n, st->key_cand, st->key_pos, c);
            if (st->key_pos < 0xFFFFu) st->key_pos++;
        }
        return true;
    }
    if (c < 0x20) return fail_state(st);
    if (c < 0x80) {
        if (!st->in_key && st->str_chars < 0xFFFFu) st->str_chars++;
        if (st->in_key && st->key_cand) {
            const js_node_t* n = &s->nodes[st->stack[st->depth - 1].node];
            st->key_cand = filter_key_cand(n, st->key_cand, st->key_pos, c);
            if (st->key_pos < 0xFFFFu) st->key_pos++;
        }
        return true;
    }

    /* UTF-8 lead byte validation. */
    st->utf8_lo = 0x80;
    st->utf8_hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) st->utf8_left = 1;
    else if (c == 0xE0) { st->utf8_left = 2; st->utf8_lo = 0xA0; }
    else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) st->utf8_left = 2;
    else if (c == 0xED) { st->utf8_left = 2; st->utf8_hi = 0x9F; }
    else if (c == 0xF0) { st->utf8_left = 3; st->utf8_lo = 0x90; }
    else if (c >= 0xF1 && c <= 0xF3) st->utf8_left = 3;
    else if (c == 0xF4) { st->utf8_left = 3; st->utf8_hi = 0x8F; }
    else return fail_state(st);

    if (!st->in_key && st->str_chars < 0xFFFFu) st->str_chars++;
    if (st->in_key && st->key_cand) {
        const js_node_t* n = &s->nodes[st->stack[st->depth - 1].node];
        st->key_cand = filter_key_cand(n, st->key_cand, st->key_pos, c);
        if (st->key_pos < 0xFFFFu) st->key_pos++;
    }
    return true;
}

static bool enum_has_exact_match(const vitna_jschema_t* s, const vitna_jschema_state_t* st) {
    const js_node_t* n = &s->nodes[st->cur_node];
    for (uint16_t i = 0; i < n->n_enums; i++) {
        if (enum_bit(st->enum_mask, i) && n->enums[i].len == st->enum_pos) return true;
    }
    return false;
}

static bool feed_byte(const vitna_jschema_t* s, vitna_jschema_state_t* st, unsigned char c) {
    if (st->failed) return false;
    switch (st->state) {
        case S_STRING:
            return string_byte(s, st, c);
        case S_NUMBER: {
            const js_node_t* n = &s->nodes[st->cur_node];
            const bool allow_float = (n->types & JS_T_NUMBER) != 0;
            if (number_continue(st, allow_float, c)) return true;
            if (!number_complete(st->sub)) return fail_state(st);
            value_done(st);
            return feed_byte(s, st, c);
        }
        case S_LITERAL: {
            const char* word = st->lit == 't' ? "true" : st->lit == 'f' ? "false" : "null";
            if (c != (unsigned char)word[st->sub]) return fail_state(st);
            st->sub++;
            if (word[st->sub] == '\0') value_done(st);
            return true;
        }
        case S_ENUM: {
            const js_node_t* n = &s->nodes[st->cur_node];
            uint64_t next_mask[4] = {0, 0, 0, 0};
            bool any_longer = false;
            for (uint16_t i = 0; i < n->n_enums; i++) {
                if (!enum_bit(st->enum_mask, i)) continue;
                if (n->enums[i].len > st->enum_pos && (unsigned char)n->enums[i].bytes[st->enum_pos] == c) {
                    enum_set(next_mask, i);
                    if (n->enums[i].len > (size_t)st->enum_pos + 1) any_longer = true;
                }
            }
            if (!enum_empty(next_mask)) {
                memcpy(st->enum_mask, next_mask, sizeof(next_mask));
                st->enum_pos++;
                if (!any_longer) value_done(st);
                return true;
            }
            /* No candidate extends with c; if an active candidate ended here, finish value and re-feed c. */
            if (enum_has_exact_match(s, st)) {
                value_done(st);
                return feed_byte(s, st, c);
            }
            return fail_state(st);
        }
        default:
            break;
    }

    if (is_ws(c)) {
        if (++st->ws > VITNA_JSCHEMA_MAX_WS) return fail_state(st);
        return true;
    }
    st->ws = 0;

    switch (st->state) {
        case S_VALUE:
            return start_value(s, st, c);
        case S_OBJ_OPEN: {
            const vitna_jschema_frame_t* f = &st->stack[st->depth - 1];
            const js_node_t* n = &s->nodes[f->node];
            if (c == '}') {
                if (!obj_can_close(n, f)) return fail_state(st);
                return close_container(st);
            }
            if (c == '"') return start_object_key(s, st);
            return fail_state(st);
        }
        case S_OBJ_KEY:
            if (c == '"') return start_object_key(s, st);
            return fail_state(st);
        case S_COLON:
            if (c == ':') {
                st->cur_node = st->stack[st->depth - 1].cur_child;
                st->state = S_VALUE;
                return true;
            }
            return fail_state(st);
        case S_ARR_OPEN: {
            const vitna_jschema_frame_t* f = &st->stack[st->depth - 1];
            const js_node_t* n = &s->nodes[f->node];
            if (c == ']') {
                if (n->min_items > 0) return fail_state(st);
                return close_container(st);
            }
            if (n->has_max_items && n->max_items == 0) return fail_state(st);
            st->cur_node = n->items_node;
            return start_value(s, st, c);
        }
        case S_AFTER: {
            const vitna_jschema_frame_t* f = &st->stack[st->depth - 1];
            const js_node_t* n = &s->nodes[f->node];
            if (f->kind == 'O') {
                if (c == ',') {
                    if (!obj_can_add_prop(n, f)) return fail_state(st);
                    st->state = S_OBJ_KEY;
                    return true;
                }
                if (c == '}') {
                    if (!obj_can_close(n, f)) return fail_state(st);
                    return close_container(st);
                }
                return fail_state(st);
            } else {
                if (c == ',') {
                    if (n->has_max_items && f->count >= n->max_items) return fail_state(st);
                    st->cur_node = n->items_node;
                    st->state = S_VALUE;
                    return true;
                }
                if (c == ']') {
                    if (f->count < n->min_items) return fail_state(st);
                    return close_container(st);
                }
                return fail_state(st);
            }
        }
        default: /* S_DONE */
            return fail_state(st);
    }
}

void vitna_jschema_init(const vitna_jschema_t* s, vitna_jschema_state_t* st) {
    memset(st, 0, sizeof(*st));
    st->cur_node = s ? s->root_node : 0;
    st->state = S_VALUE;
    st->utf8_lo = 0x80;
    st->utf8_hi = 0xBF;
}

bool vitna_jschema_feed(const vitna_jschema_t* s, vitna_jschema_state_t* st, const unsigned char* bytes, size_t n) {
    if (!s || !st) return false;
    for (size_t i = 0; i < n; i++) {
        if (!feed_byte(s, st, bytes[i])) return false;
    }
    return !st->failed;
}

bool vitna_jschema_accepts(const vitna_jschema_t* s, const vitna_jschema_state_t* st, const unsigned char* bytes, size_t n) {
    if (!s || !st) return false;
    vitna_jschema_state_t copy = *st;
    return vitna_jschema_feed(s, &copy, bytes, n);
}

void vitna_jschema_next_bytes(const vitna_jschema_t* s, const vitna_jschema_state_t* st, uint8_t allowed[32]) {
    memset(allowed, 0, 32);
    if (!s || !st || st->failed) return;
    for (int b = 0; b < 256; b++) {
        vitna_jschema_state_t copy = *st;
        if (feed_byte(s, &copy, (unsigned char)b)) allowed[b >> 3] |= (uint8_t)(1u << (b & 7));
    }
}

bool vitna_jschema_complete(const vitna_jschema_t* s, const vitna_jschema_state_t* st) {
    (void)s;
    return st && st->done && !st->failed;
}

bool vitna_jschema_can_end(const vitna_jschema_t* s, const vitna_jschema_state_t* st) {
    if (!s || !st || st->failed) return false;
    if (st->done) return true;
    if (st->depth == 0) {
        if (st->state == S_NUMBER && number_complete(st->sub)) return true;
        if (st->state == S_ENUM && enum_has_exact_match(s, st)) return true;
    }
    return false;
}

void vitna_jschema_normalize(const vitna_jschema_state_t* st, vitna_jschema_state_t* out) {
    *out = *st;
    if (out->depth < VITNA_JSCHEMA_MAX_DEPTH) {
        memset(out->stack + out->depth, 0, (VITNA_JSCHEMA_MAX_DEPTH - out->depth) * sizeof(out->stack[0]));
    }
    if (out->state != S_ENUM) {
        memset(out->enum_mask, 0, sizeof(out->enum_mask));
        out->enum_pos = 0;
    }
    if (!out->in_key) {
        out->key_cand = 0;
        out->key_pos = 0;
        out->key_strict = false;
    }
    if (out->state != S_STRING || out->in_key) {
        out->str_chars = 0;
    }
    if (out->state == S_OBJ_OPEN || out->state == S_OBJ_KEY || out->state == S_COLON ||
        out->state == S_ARR_OPEN || out->state == S_AFTER || out->state == S_DONE ||
        out->state == S_LITERAL || (out->state == S_STRING && out->in_key)) {
        out->cur_node = 0;
    }
    if (out->depth > 0 && out->state != S_COLON) {
        out->stack[out->depth - 1].cur_child = 0;
    }
}

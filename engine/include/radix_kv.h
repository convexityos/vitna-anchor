/**
 * radix_kv.h - Radix Tree Attention for paged KV cache and cross-sequence prefix sharing.
 *
 * Rules:
 * - Pure C11 zero external runtime dependencies
 * - No em-dashes anywhere in comments or code
 * - Compressed Radix tree with edge splitting, reference-counted leaf pruning,
 *   and sequence ownership tracking for concurrent prefix KV reuse
 */

#ifndef VITNA_RADIX_KV_H
#define VITNA_RADIX_KV_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vitna_radix_node {
    uint32_t* token_ids;
    size_t num_tokens;
    uint32_t* physical_blocks;
    size_t num_blocks;
    size_t ref_count;
    uint64_t seq_mask;       /* bit s set while sequence s (< 64) caches this prefix */
    uint32_t owner_seq;      /* most recently attached sequence id, or UINT32_MAX */
    struct vitna_radix_node** children;
    size_t num_children;
    size_t capacity_children;
    struct vitna_radix_node* parent;
} vitna_radix_node_t;

typedef struct {
    vitna_radix_node_t* root;
    size_t total_nodes;
    size_t total_tokens_cached;
} vitna_radix_tree_t;

/**
 * Initialize an empty Radix Tree.
 */
bool vitna_radix_tree_init(vitna_radix_tree_t* tree);

/**
 * Recursively free all nodes in the Radix Tree.
 */
void vitna_radix_tree_free(vitna_radix_tree_t* tree);

/**
 * Search the tree for the longest common prefix of incoming prompt tokens.
 * Returns the number of prefix tokens matched and copies only the physical
 * block IDs covered by the matched prefix.
 */
size_t vitna_radix_tree_match(
    vitna_radix_tree_t* tree,
    const uint32_t* prompt_tokens,
    size_t num_tokens,
    uint32_t* out_block_ids,
    size_t max_blocks,
    vitna_radix_node_t** out_matched_node
);

/**
 * Insert a sequence branch into the Radix Tree under parent node.
 * Splits existing edges on partial prefix overlap instead of creating duplicate siblings.
 * Acquires +1 reference count along the path from the returned node to root.
 */
vitna_radix_node_t* vitna_radix_tree_insert(
    vitna_radix_tree_t* tree,
    vitna_radix_node_t* parent,
    const uint32_t* token_ids,
    size_t num_tokens,
    const uint32_t* block_ids,
    size_t num_blocks
);

/**
 * Increment reference count on a node and its ancestors.
 */
void vitna_radix_node_incref(vitna_radix_node_t* node);

/**
 * Decrement reference count on a node and its ancestors, pruning unreferenced leaves.
 */
void vitna_radix_node_decref(vitna_radix_tree_t* tree, vitna_radix_node_t* node);

/**
 * Sequence-level Radix prefix indexing for serving:
 * Register sequence seq_id as holding tokens[0..num_tokens), returning its leaf node.
 */
vitna_radix_node_t* vitna_radix_tree_attach_seq(
    vitna_radix_tree_t* tree,
    const int32_t* tokens,
    size_t num_tokens,
    uint32_t seq_id
);

/**
 * Release sequence seq_id's ownership of node and its ancestors, pruning zero-ref leaves.
 */
void vitna_radix_tree_detach_seq(
    vitna_radix_tree_t* tree,
    vitna_radix_node_t* node,
    uint32_t seq_id
);

/**
 * Find the longest cached prefix of tokens[0..num_tokens) held by any sequence.
 * Prefers prefer_seq when it owns the longest matched node; sets *out_src_seq
 * to the owning sequence ID (or UINT32_MAX if none matched).
 */
size_t vitna_radix_tree_match_seq(
    const vitna_radix_tree_t* tree,
    const int32_t* tokens,
    size_t num_tokens,
    uint32_t prefer_seq,
    uint32_t* out_src_seq
);

#ifdef __cplusplus
}
#endif

#endif /* VITNA_RADIX_KV_H */

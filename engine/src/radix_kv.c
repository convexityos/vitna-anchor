/**
 * radix_kv.c - Compressed Radix Tree implementation for paged KV and cross-sequence prefix sharing.
 *
 * Rules:
 * - Pure C11 zero external dependencies
 * - No em-dashes anywhere in comments or code
 * - Edge splitting on partial prefix overlap and automatic zero-ref leaf pruning
 */

#include "radix_kv.h"
#include <stdlib.h>
#include <string.h>

static uint32_t first_set_bit64(uint64_t mask) {
    if (mask == 0) return UINT32_MAX;
    uint32_t bit = 0;
    while ((mask & 1ULL) == 0) {
        mask >>= 1;
        bit++;
    }
    return bit;
}

static vitna_radix_node_t* create_node(
    const uint32_t* token_ids,
    size_t num_tokens,
    const uint32_t* block_ids,
    size_t num_blocks,
    vitna_radix_node_t* parent
) {
    vitna_radix_node_t* node = (vitna_radix_node_t*)calloc(1, sizeof(vitna_radix_node_t));
    if (!node) return NULL;

    if (num_tokens > 0 && token_ids) {
        node->token_ids = (uint32_t*)malloc(num_tokens * sizeof(uint32_t));
        if (!node->token_ids) {
            free(node);
            return NULL;
        }
        memcpy(node->token_ids, token_ids, num_tokens * sizeof(uint32_t));
        node->num_tokens = num_tokens;
    }

    if (num_blocks > 0 && block_ids) {
        node->physical_blocks = (uint32_t*)malloc(num_blocks * sizeof(uint32_t));
        if (!node->physical_blocks) {
            free(node->token_ids);
            free(node);
            return NULL;
        }
        memcpy(node->physical_blocks, block_ids, num_blocks * sizeof(uint32_t));
        node->num_blocks = num_blocks;
    }

    node->capacity_children = 4;
    node->children = (vitna_radix_node_t**)calloc(node->capacity_children, sizeof(vitna_radix_node_t*));
    if (!node->children) {
        free(node->physical_blocks);
        free(node->token_ids);
        free(node);
        return NULL;
    }

    node->ref_count = 1;
    node->owner_seq = UINT32_MAX;
    node->parent = parent;
    return node;
}

static bool add_child(vitna_radix_node_t* parent, vitna_radix_node_t* child) {
    if (parent->num_children >= parent->capacity_children) {
        size_t new_cap = parent->capacity_children ? parent->capacity_children * 2 : 4;
        vitna_radix_node_t** next = (vitna_radix_node_t**)realloc(
            parent->children,
            new_cap * sizeof(vitna_radix_node_t*)
        );
        if (!next) return false;
        parent->children = next;
        parent->capacity_children = new_cap;
    }
    parent->children[parent->num_children++] = child;
    child->parent = parent;
    return true;
}

static void remove_child(vitna_radix_node_t* parent, vitna_radix_node_t* child) {
    if (!parent || !child) return;
    for (size_t i = 0; i < parent->num_children; i++) {
        if (parent->children[i] == child) {
            parent->children[i] = parent->children[parent->num_children - 1];
            parent->children[parent->num_children - 1] = NULL;
            parent->num_children--;
            return;
        }
    }
}

static void free_node_single(vitna_radix_node_t* node) {
    if (!node) return;
    free(node->children);
    free(node->token_ids);
    free(node->physical_blocks);
    free(node);
}

static void free_node_recursive(vitna_radix_node_t* node) {
    if (!node) return;
    for (size_t i = 0; i < node->num_children; i++) {
        free_node_recursive(node->children[i]);
    }
    free_node_single(node);
}

/* Split child at split_pos (0 < split_pos < child->num_tokens), returning the new upper node. */
static vitna_radix_node_t* split_child_edge(
    vitna_radix_tree_t* tree,
    vitna_radix_node_t* parent,
    size_t child_idx,
    size_t split_pos
) {
    vitna_radix_node_t* old = parent->children[child_idx];
    size_t old_prefix_blocks = 0;
    size_t old_suffix_blocks = 0;
    if (old->num_blocks > 0 && old->num_tokens > 0) {
        old_prefix_blocks = (old->num_blocks * split_pos) / old->num_tokens;
        old_suffix_blocks = old->num_blocks - old_prefix_blocks;
    }

    vitna_radix_node_t* upper = create_node(
        old->token_ids,
        split_pos,
        old_prefix_blocks > 0 ? old->physical_blocks : NULL,
        old_prefix_blocks,
        parent
    );
    if (!upper) return NULL;

    size_t suffix_tokens = old->num_tokens - split_pos;
    uint32_t* new_toks = (uint32_t*)malloc(suffix_tokens * sizeof(uint32_t));
    uint32_t* new_blks = NULL;
    if (old_suffix_blocks > 0) {
        new_blks = (uint32_t*)malloc(old_suffix_blocks * sizeof(uint32_t));
    }
    if (!new_toks || (old_suffix_blocks > 0 && !new_blks)) {
        free(new_toks);
        free(new_blks);
        free_node_single(upper);
        return NULL;
    }
    memcpy(new_toks, old->token_ids + split_pos, suffix_tokens * sizeof(uint32_t));
    if (old_suffix_blocks > 0) {
        memcpy(new_blks, old->physical_blocks + old_prefix_blocks, old_suffix_blocks * sizeof(uint32_t));
    }

    /* Transfer ownership metadata & existing ref_count to upper before reparenting old. */
    upper->ref_count = old->ref_count;
    upper->seq_mask = old->seq_mask;
    upper->owner_seq = old->owner_seq;

    free(old->token_ids);
    free(old->physical_blocks);
    old->token_ids = new_toks;
    old->num_tokens = suffix_tokens;
    old->physical_blocks = new_blks;
    old->num_blocks = old_suffix_blocks;

    upper->children[0] = old;
    upper->num_children = 1;
    old->parent = upper;
    parent->children[child_idx] = upper;
    tree->total_nodes++;
    return upper;
}

bool vitna_radix_tree_init(vitna_radix_tree_t* tree) {
    if (!tree) return false;

    tree->root = create_node(NULL, 0, NULL, 0, NULL);
    if (!tree->root) return false;

    tree->total_nodes = 1;
    tree->total_tokens_cached = 0;
    return true;
}

void vitna_radix_tree_free(vitna_radix_tree_t* tree) {
    if (!tree) return;
    if (tree->root) {
        free_node_recursive(tree->root);
        tree->root = NULL;
    }
    tree->total_nodes = 0;
    tree->total_tokens_cached = 0;
}

size_t vitna_radix_tree_match(
    vitna_radix_tree_t* tree,
    const uint32_t* prompt_tokens,
    size_t num_tokens,
    uint32_t* out_block_ids,
    size_t max_blocks,
    vitna_radix_node_t** out_matched_node
) {
    if (!tree || !tree->root) {
        if (out_matched_node) *out_matched_node = NULL;
        return 0;
    }
    if (!prompt_tokens || num_tokens == 0) {
        if (out_matched_node) *out_matched_node = tree->root;
        return 0;
    }

    vitna_radix_node_t* current = tree->root;
    size_t matched_tokens = 0;
    size_t copied_blocks = 0;
    size_t offset = 0;

    while (offset < num_tokens) {
        vitna_radix_node_t* next_child = NULL;
        uint32_t target_tok = prompt_tokens[offset];

        for (size_t i = 0; i < current->num_children; i++) {
            vitna_radix_node_t* child = current->children[i];
            if (child && child->num_tokens > 0 && child->token_ids[0] == target_tok) {
                next_child = child;
                break;
            }
        }

        if (!next_child) break;

        size_t edge_match = 0;
        while (edge_match < next_child->num_tokens &&
               (offset + edge_match) < num_tokens &&
               next_child->token_ids[edge_match] == prompt_tokens[offset + edge_match]) {
            edge_match++;
        }

        matched_tokens += edge_match;
        offset += edge_match;

        /* Copy only physical block IDs covered by edge_match tokens. */
        if (out_block_ids && next_child->physical_blocks && next_child->num_blocks > 0) {
            size_t cover_blocks = (edge_match == next_child->num_tokens)
                ? next_child->num_blocks
                : (edge_match * next_child->num_blocks) / next_child->num_tokens;
            if (copied_blocks + cover_blocks > max_blocks) {
                cover_blocks = max_blocks > copied_blocks ? (max_blocks - copied_blocks) : 0;
            }
            if (cover_blocks > 0) {
                memcpy(&out_block_ids[copied_blocks], next_child->physical_blocks, cover_blocks * sizeof(uint32_t));
                copied_blocks += cover_blocks;
            }
        }

        current = next_child;

        if (edge_match < next_child->num_tokens) {
            break;
        }
    }

    if (out_matched_node) {
        *out_matched_node = current;
    }

    return matched_tokens;
}

vitna_radix_node_t* vitna_radix_tree_insert(
    vitna_radix_tree_t* tree,
    vitna_radix_node_t* parent,
    const uint32_t* token_ids,
    size_t num_tokens,
    const uint32_t* block_ids,
    size_t num_blocks
) {
    if (!tree || !tree->root || !token_ids || num_tokens == 0) {
        return NULL;
    }

    vitna_radix_node_t* curr = parent ? parent : tree->root;
    size_t offset = 0;
    size_t blk_offset = 0;

    while (offset < num_tokens) {
        size_t rem_tokens = num_tokens - offset;
        size_t rem_blocks = blk_offset < num_blocks ? (num_blocks - blk_offset) : 0;
        uint32_t first_tok = token_ids[offset];

        /* Check if an existing child starts with first_tok. */
        size_t match_idx = SIZE_MAX;
        for (size_t i = 0; i < curr->num_children; i++) {
            vitna_radix_node_t* ch = curr->children[i];
            if (ch && ch->num_tokens > 0 && ch->token_ids[0] == first_tok) {
                match_idx = i;
                break;
            }
        }

        if (match_idx == SIZE_MAX) {
            vitna_radix_node_t* leaf = create_node(
                token_ids + offset,
                rem_tokens,
                (block_ids && rem_blocks > 0) ? (block_ids + blk_offset) : NULL,
                rem_blocks,
                curr
            );
            if (!leaf) return NULL;
            if (!add_child(curr, leaf)) {
                free_node_single(leaf);
                return NULL;
            }
            /* Increment ancestors so subtree ref_count stays consistent. */
            vitna_radix_node_incref(curr);
            tree->total_nodes++;
            tree->total_tokens_cached += rem_tokens;
            return leaf;
        }

        vitna_radix_node_t* child = curr->children[match_idx];
        size_t lcp = 0;
        while (lcp < child->num_tokens && lcp < rem_tokens && child->token_ids[lcp] == token_ids[offset + lcp]) {
            lcp++;
        }

        size_t step_blocks = (rem_blocks > 0 && rem_tokens > 0) ? (rem_blocks * lcp) / rem_tokens : 0;

        if (lcp < child->num_tokens) {
            vitna_radix_node_t* upper = split_child_edge(tree, curr, match_idx, lcp);
            if (!upper) return NULL;
            child = upper;
        }

        offset += lcp;
        blk_offset += step_blocks;
        curr = child;

        if (offset == num_tokens) {
            /* Exact match with existing (or freshly split) node: acquire a new ref. */
            vitna_radix_node_incref(curr);
            return curr;
        }
    }

    return curr;
}

void vitna_radix_node_incref(vitna_radix_node_t* node) {
    vitna_radix_node_t* curr = node;
    while (curr) {
        curr->ref_count++;
        curr = curr->parent;
    }
}

void vitna_radix_node_decref(vitna_radix_tree_t* tree, vitna_radix_node_t* node) {
    if (!tree || !node) return;

    vitna_radix_node_t* curr = node;
    while (curr && curr != tree->root) {
        vitna_radix_node_t* parent = curr->parent;
        if (curr->ref_count > 0) {
            curr->ref_count--;
        }
        if (curr->ref_count == 0 && curr->num_children == 0) {
            remove_child(parent, curr);
            if (tree->total_nodes > 0) tree->total_nodes--;
            if (tree->total_tokens_cached >= curr->num_tokens) {
                tree->total_tokens_cached -= curr->num_tokens;
            } else {
                tree->total_tokens_cached = 0;
            }
            free_node_single(curr);
        }
        curr = parent;
    }
    if (curr == tree->root && curr->ref_count > 1) {
        curr->ref_count--;
    }
}

vitna_radix_node_t* vitna_radix_tree_attach_seq(
    vitna_radix_tree_t* tree,
    const int32_t* tokens,
    size_t num_tokens,
    uint32_t seq_id
) {
    if (!tree || !tree->root || !tokens || num_tokens == 0) return NULL;
    vitna_radix_node_t* leaf = vitna_radix_tree_insert(
        tree,
        tree->root,
        (const uint32_t*)tokens,
        num_tokens,
        NULL,
        0
    );
    if (!leaf) return NULL;
    vitna_radix_node_t* curr = leaf;
    while (curr && curr != tree->root) {
        if (seq_id < 64) curr->seq_mask |= (1ULL << seq_id);
        curr->owner_seq = seq_id;
        curr = curr->parent;
    }
    return leaf;
}

void vitna_radix_tree_detach_seq(
    vitna_radix_tree_t* tree,
    vitna_radix_node_t* node,
    uint32_t seq_id
) {
    if (!tree || !node || node == tree->root) return;
    vitna_radix_node_t* curr = node;
    while (curr && curr != tree->root) {
        if (seq_id < 64) curr->seq_mask &= ~(1ULL << seq_id);
        if (curr->owner_seq == seq_id) {
            curr->owner_seq = first_set_bit64(curr->seq_mask);
        }
        curr = curr->parent;
    }
    vitna_radix_node_decref(tree, node);
}

size_t vitna_radix_tree_match_seq(
    const vitna_radix_tree_t* tree,
    const int32_t* tokens,
    size_t num_tokens,
    uint32_t prefer_seq,
    uint32_t* out_src_seq
) {
    if (out_src_seq) *out_src_seq = UINT32_MAX;
    if (!tree || !tree->root || !tokens || num_tokens == 0) return 0;

    const vitna_radix_node_t* current = tree->root;
    size_t matched = 0;
    size_t offset = 0;

    while (offset < num_tokens) {
        const vitna_radix_node_t* next_child = NULL;
        uint32_t target = (uint32_t)tokens[offset];
        for (size_t i = 0; i < current->num_children; i++) {
            const vitna_radix_node_t* ch = current->children[i];
            if (ch && ch->num_tokens > 0 && ch->token_ids[0] == target) {
                next_child = ch;
                break;
            }
        }
        if (!next_child) break;

        size_t edge = 0;
        while (edge < next_child->num_tokens &&
               (offset + edge) < num_tokens &&
               next_child->token_ids[edge] == (uint32_t)tokens[offset + edge]) {
            edge++;
        }
        matched += edge;
        offset += edge;
        current = next_child;
        if (edge < next_child->num_tokens) break;
    }

    if (matched > 0 && out_src_seq) {
        if (prefer_seq < 64 && (current->seq_mask & (1ULL << prefer_seq))) {
            *out_src_seq = prefer_seq;
        } else if (current->owner_seq != UINT32_MAX) {
            *out_src_seq = current->owner_seq;
        } else {
            *out_src_seq = first_set_bit64(current->seq_mask);
        }
    }
    return matched;
}

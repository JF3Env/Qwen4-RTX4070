#pragma once

// this is a staging header for new Nano Inference API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "nano.h"
#include "../model/nano-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// nano architecture queries
//

// all the LLM architectures known to the library
NANO_API llm_arch nano_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "nano.context_length"
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a nano_batch_ext_add() error code or -4 (allocation failed)
NANO_API int32_t nano_batch_ext_add_embd_tensor(
        nano_batch_ext * batch,
        nano_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
NANO_API bool nano_uses_kv_rows(const struct nano_context * ctx);

// Make the layer inputs enabled with nano_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
NANO_API bool nano_set_embeddings_layer_inp_attn(struct nano_context * ctx, bool value);

// Keep the input of the output layer, so that nano_get_all_logits_ith() also works for the outputs of a backend sampler.
// Returns false if the output layer of the model is more than one matrix product.
NANO_API bool nano_set_logits_on_demand(struct nano_context * ctx, bool value);

// The logits of all tokens for the ith output. A backend sampler leaves most of them on the device, then they are computed again, which costs about as much as the output layer. Returns NULL if they are not available.
NANO_API const float * nano_get_all_logits_ith(struct nano_context * ctx, int32_t i);

// Reserve a new compute graph. It is valid until the next call to nano_graph_reserve.
NANO_API ggml_type nano_ftype_get_default_type(nano_ftype ftype);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct nano_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct nano_device_memory_data {
    int64_t total;
    int64_t free;
    nano_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see nano_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see nano_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see nano_get_compute_shareable
};

// TODO: convert to C-style data structure
using nano_memory_breakdown = std::map<ggml_backend_buffer_type_t, nano_memory_breakdown_data>;

NANO_API uint32_t nano_model_n_layer_offload(const struct nano_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
NANO_API size_t nano_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
// for a model that is loaded without allocations: of those that it would keep there
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
// Useful for testing purposes.
struct nano_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

NANO_API nano_test_moe_cache_borrow_info nano_test_get_moe_cache_borrow_info(const struct nano_context * ctx, ggml_backend_dev_t dev);

// callers must also check the model weights and adapters
// Useful for testing purposes.
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span

// role of a span, read by a decision head (clef, vllm-decision2)
// See upstream PR #29831 for details
// An option belongs to the last question before it
enum nano_pool_span_type {
    NANO_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    NANO_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    NANO_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    NANO_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    NANO_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
#define NANO_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
// returns the number of elements written or 0 on error

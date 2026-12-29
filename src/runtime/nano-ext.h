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
NANO_API std::vector<llm_arch> nano_arch_all();

// the canonical name of an architecture (e.g. "nano"), or "unknown"
NANO_API const char * nano_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
NANO_API llm_arch nano_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "nano.context_length"
NANO_API std::string nano_arch_kv_name(llm_arch arch, llm_kv key);

NANO_API bool nano_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libnano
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
NANO_API bool nano_arch_supports_save(llm_arch arch);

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
NANO_API struct ggml_cgraph * nano_graph_reserve(
        struct nano_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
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

NANO_API int32_t nano_model_n_expert (const struct nano_model * model);
NANO_API int32_t nano_model_n_devices(const struct nano_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
NANO_API uint32_t nano_model_n_layer_offload(const struct nano_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
NANO_API size_t nano_model_lazy_size(const struct nano_model * model);

NANO_API ggml_backend_dev_t nano_model_get_device(const struct nano_model * model, int i);

NANO_API nano_memory_breakdown nano_get_memory_breakdown(const struct nano_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
NANO_API size_t nano_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
NANO_API uint32_t nano_model_moe_cache_borrow_n_tokens(const struct nano_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
NANO_API size_t nano_get_moe_cache_borrow_size(const struct nano_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (nano_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
NANO_API bool nano_get_compute_shareable(const struct nano_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct nano_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

NANO_API nano_test_moe_cache_borrow_info nano_test_get_moe_cache_borrow_info(const struct nano_context * ctx, ggml_backend_dev_t dev);

NANO_API std::vector<ggml_tensor *> nano_memory_get_tensors(const nano_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
NANO_API std::vector<ggml_backend_buffer_t> nano_memory_get_buffers(const nano_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
NANO_API uint64_t nano_state_seq_compat_id(const nano_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
NANO_API void nano_model_set_attn_rot(struct nano_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
NANO_API bool nano_batch_ext_set_pool_span(struct nano_batch_ext * batch, int32_t idx, int32_t span);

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
NANO_API bool nano_batch_ext_set_pool_span_type(struct nano_batch_ext * batch, int32_t span, enum nano_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
NANO_API float * nano_get_embeddings_pool_span(struct nano_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
NANO_API uint32_t nano_n_spans_max(const struct nano_context * ctx);

// max number of spans pooled in one batch
#define NANO_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
NANO_API bool nano_batch_ext_set_attn_scope(struct nano_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
NANO_API const char * nano_model_decision_label(const struct nano_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
NANO_API std::vector<float> nano_model_decision_calibration(const struct nano_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
NANO_API uint32_t nano_model_get_tok_embd(const struct nano_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
NANO_API uint32_t nano_model_get_tok_embd_rows(const struct nano_model * model, const nano_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
NANO_API uint32_t nano_model_n_tokens_delay(const struct nano_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
NANO_API bool nano_model_classifier_free_guidance(const struct nano_model * model);

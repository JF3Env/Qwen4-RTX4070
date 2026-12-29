#pragma once

#include "nano-batch.h"
#include "nano-graph.h"
#include "nano-kv-cache.h"
#include "nano-memory.h"
#include "nano-memory-recurrent.h"

#include <memory>
#include <vector>

//
// nano_memory_hybrid
//

// utilizes instances of nano_memory_recurrent and nano_kv_cache to
//   support models where each layer may be either attention-based or recurrent

class nano_memory_hybrid : public nano_memory_i {
public:
    nano_memory_hybrid(
        const nano_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           nano_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn = nullptr,
    const layer_filter_cb & filter_recr = nullptr,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr);

    ~nano_memory_hybrid() = default;

    //
    // nano_memory_i
    //

    nano_memory_context_ptr init_batch(
            nano_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    nano_memory_context_ptr init_full() override;

    nano_memory_context_ptr init_update(nano_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1) override;
    void seq_cp  (nano_seq_id seq_id_src, nano_seq_id seq_id_dst, nano_pos p0, nano_pos p1) override;
    void seq_keep(nano_seq_id seq_id)                                                          override;
    void seq_add (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1, nano_pos shift) override;
    void seq_div (nano_seq_id seq_id,                              nano_pos p0, nano_pos p1, int d) override;

    nano_pos seq_pos_min(nano_seq_id seq_id) const override;
    nano_pos seq_pos_max(nano_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    uint32_t n_layers_in_file() const override;

    // state write/load

    void state_write(nano_io_write_i & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0) const override;
    void state_read (nano_io_read_i  & io, nano_seq_id seq_id = -1, nano_state_seq_flags flags = 0)       override;

    //
    // nano_memory_hybrid specific API
    //

    nano_kv_cache * get_mem_attn() const;
    nano_memory_recurrent * get_mem_recr() const;

private:
    const nano_hparams & hparams;

    const std::unique_ptr<nano_kv_cache> mem_attn;
    const std::unique_ptr<nano_memory_recurrent> mem_recr;
};

class nano_memory_hybrid_context : public nano_memory_context_i {
public:
    using slot_info_vec_t = nano_kv_cache::slot_info_vec_t;

    // init failure
    explicit nano_memory_hybrid_context(nano_memory_status status);

    // init full
    explicit nano_memory_hybrid_context(nano_memory_hybrid * mem);

    // init update
    explicit nano_memory_hybrid_context(
        nano_memory_hybrid * mem,
              nano_context * lctx,
                       bool   optimize);

    // init success
    nano_memory_hybrid_context(
              nano_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<nano_ubatch>   ubatches);

    ~nano_memory_hybrid_context() = default;

    bool next()  override;
    bool apply() override;

    nano_memory_status  get_status() const override;
    const nano_ubatch & get_ubatch() const override;

    //
    // nano_memory_hybrid_context
    //

    const nano_kv_cache_context * get_attn() const;
    const nano_memory_recurrent_context * get_recr() const;

private:
    // the index of the next ubatch to process
    size_t i_next = 0;

    std::vector<nano_ubatch> ubatches;

    const nano_memory_context_ptr ctx_attn;
    const nano_memory_context_ptr ctx_recr;

    const nano_memory_status status;
};

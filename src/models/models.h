#pragma once

#include "llama-model.h"
#include "llama-graph.h"
#include "llama-model-loader.h"

// note: almost all graphs require at least sqrtf, so include cmath globally
#include <cmath>
#include <map>

class llama_memory_hybrid_idx_context;

// ref: https://github.com/ggml-org/llama.cpp/pull/28068
static inline ggml_tensor * build_gdn_l2_norm(ggml_context * ctx, ggml_tensor * x, float eps) {
    const float n = x->ne[0];

    return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps/n), 1.0f/sqrtf(n));
}

//
// base classes
//

struct llm_build_delta_net_base : public llm_graph_context {
    llm_build_delta_net_base(const llm_graph_params & params);

    virtual ~llm_build_delta_net_base() = default;

    // returns pair of output and new state
    std::pair<ggml_tensor *, ggml_tensor *> build_delta_net(
                ggml_tensor * q,
                ggml_tensor * k,
                ggml_tensor * v,
                ggml_tensor * g,
                ggml_tensor * b,
                ggml_tensor * s);

    // read conv state from cache, concat with qkv_mixed, write back (single slot or per-token)
    // qkv_mixed: (qkv_dim, n_seq_tokens, n_seqs); returns conv_input: (kernel_size + n_seq_tokens - 1, channels, n_seqs)
    ggml_tensor * build_conv_state(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        qkv_mixed,
            int64_t              conv_kernel_size,
            int64_t              conv_channels,
            int                  il);

    // run delta-net attention and write the new recurrent state(s) back to ssm_states_all
    // s: (head_v_dim, head_v_dim, num_v_heads, n_seqs); returns output: (head_v_dim, num_v_heads, n_seq_tokens, n_seqs)
    ggml_tensor * build_recurrent_attn(
            llm_graph_input_rs * inp,
            ggml_tensor *        ssm_states_all,
            ggml_tensor *        q,
            ggml_tensor *        k,
            ggml_tensor *        v,
            ggml_tensor *        g,
            ggml_tensor *        b,
            ggml_tensor *        s,
            int                  il);

    // rs_replay variants: replay the kept pending tokens, then keep or commit the new ones [TAG_RECURRENT_REPLAY]
    // x: [channels, n_seq_tokens, n_seqs] new conv inputs; returns [n_conv + n_seq_tokens, channels, n_seqs]
    // a row of conv_states_all can hold several histories [channels, n_conv + n_pend] one after the other (KDA: q, k, v):
    // blk picks one, and hist_rows are the rows of the ubatch cells (build_rs) shared by the blocks, nullptr gathers them
    ggml_tensor * build_conv_state_replay(
            llm_graph_input_rs * inp,
            ggml_tensor *        conv_states_all,
            ggml_tensor *        x,
            int64_t              n_conv,
            int64_t              channels,
            int                  il,
            ggml_tensor *        hist_rows = nullptr,
            int64_t              blk       = 0);

    ggml_tensor * build_recurrent_attn_replay(
            llm_graph_input_rs * inp,
            ggml_tensor *        ssm_states_all,
            ggml_tensor *        q,
            ggml_tensor *        k,
            ggml_tensor *        v,
            ggml_tensor *        g,
            ggml_tensor *        b,
            ggml_tensor *        s,
            int                  il);
};

//
// models
//

struct llama_model_dflash : public llama_model_base {
    llama_model_dflash(const struct llama_model_params & params) : llama_model_base(params) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override;

    enum variant_type {
        VARIANT_DFLASH,
        VARIANT_DFLASH2,
        VARIANT_DSPARK,
        VARIANT_LILICORR,
    };

    variant_type variant = VARIANT_DFLASH;

    void load_hparams_lilicorr(llama_model_loader & ml);
    void load_tensors_dflash2();
    void load_tensors_dflash2_conv();
    void load_tensors_dspark(int64_t n_vocab_draft);
    void load_tensors_lilicorr();
    void load_tensors_layers_base();

    template <bool is_enc>
    struct graph : public llm_graph_context {
        graph(const llm_graph_params & params);

        ggml_tensor * build_inp_embd_enc() const;
    };

    // inputs and stages shared by the decoder graphs of the heads
    struct graph_base : public llm_graph_context {
        int64_t n_embd_head;
        bool    use_iswa;
        int     sections[4];

        ggml_tensor * inp_pos;

        llm_graph_input_attn_kv      * inp_attn      = nullptr;
        llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;

        graph_base(const llm_graph_params & params);

        ggml_tensor * build_inject();
        void          build_inject_ctx_mix();
        void          store_inject_kv(ggml_tensor * Kcur, ggml_tensor * Vcur, int il);
        ggml_tensor * build_inp_tokens();
        ggml_tensor * build_layers(ggml_tensor * inp_tokens);
        ggml_tensor * build_logits(ggml_tensor * cur);
        ggml_tensor * build_rope(ggml_tensor * cur, ggml_tensor * pos, int il);
    };

    struct graph_dflash : public graph_base {
        graph_dflash(const llm_graph_params & params);
    };

    struct graph_dflash2 : public graph_base {
        graph_dflash2(const llm_graph_params & params);
    };

    struct graph_dspark : public graph_base {
        graph_dspark(const llm_graph_params & params);
    };

    struct graph_lilicorr : public graph_base {
        graph_lilicorr(const llm_graph_params & params);
    };

    // graph helpers shared by the backbones
    static ggml_tensor * build_inject_inp(llm_graph_context & g, const llama_model & model);
    static ggml_tensor * get_tok_embd(const llm_graph_context & g, const llama_model & model);
    static ggml_tensor * get_lm_head(const llm_graph_context & g, const llama_model & model);

    // DFlash2 local conv, run by the base layers of DFlash2 and LiliCorr drafts
    static ggml_tensor * build_dflash2_conv(llm_graph_context & g, ggml_tensor * hidden, ggml_tensor * dynamic, ggml_tensor * base, int side, int il);

    // DSpark block input from mask_embd, run by the base layers and the Mistral Large 4 graph
    static ggml_tensor * build_dspark_inp_block(const llm_graph_context & g, const llama_model & model, ggml_tensor * inp_tokens);

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

struct llama_model_qwen4exp : public llama_model_base {
    llama_model_qwen4exp(const struct llama_model_params & params) : llama_model_base(params) {}

    class llm_graph_input_kpool;

    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    uint32_t graph_nodes_per_tensor() const override { return 32; }
    memory_layers get_memory_layers(const llama_memory_params & params, const llama_cparams & cparams) const override;

    // if false, the derived model does not use the LM head and builds its own output
    virtual bool has_lm_head() const { return true; }

    struct graph : public llm_build_delta_net_base {
        graph(const llm_graph_params & params);
    protected:
        // the helpers alone, graph_mtp builds its own body
        struct no_build {};
        graph(const llm_graph_params & params, no_build) :
            llm_build_delta_net_base(params) {}

        // HC replaces every layer norm: residual is [n_embd, hc, n_tokens]
        struct hc_mix {
            ggml_tensor * cur;     // the mixed [n_embd, T] stream
            ggml_tensor * inject;  // [hc, T] scatter weights, null when the inject weights are null
        };

        hc_mix build_hc_mix(
                    ggml_tensor * x,
                    ggml_tensor * w_norm,
                    ggml_tensor * w_down,
                    ggml_tensor * w_up,
                    ggml_tensor * w_inject,
                    ggml_tensor * w_down_inject, // [w_down | w_inject] in one weight, can be null
                            int   il);

        ggml_tensor * build_hc_combine(
                    ggml_tensor * residual,
                    ggml_tensor * block_out,
                    ggml_tensor * inject,
                            int   il);

        ggml_tensor * build_layer_attn(
              llm_graph_input_attn_kv * inp_attn,
  const llama_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int   il);

        // dense self-attention over the cells the QSA mask keeps, or over the per-token lists of sel_rows
        ggml_tensor * build_attn_qsa(
        llm_graph_input_attn_kv * inp,
                    ggml_tensor * q_cur,
                    ggml_tensor * k_cur,
                    ggml_tensor * v_cur,
                    ggml_tensor * sel,
                    ggml_tensor * sel_rows,
                        int64_t   n_sel,
                          float   kq_scale,
                            int   il);

        // the QSA layers share one set of k-pool inputs, see llama_memory_hybrid_idx
        llm_graph_input_kpool * build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb);

        // without memory: the ubatch holds the whole sequence, the cells are its tokens
        llm_graph_input_kpool * build_inp_kpool_no_mem();

        // QSA: the additive mask [n_kv, n_tokens] of the top blocks and the tail
        // with inp_kpool->n_group > 0: the selected cells per group of n_group tokens in sel_rows [n_res, n_groups]
        // and each token's mask over its group's list [n_res, n_groups*n_group], the last group padded with -inf rows
        ggml_tensor * build_qsa_sel(
  const llama_memory_hybrid_idx_context * mctx_hyb,
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor ** sel_rows,
                            int   il);

        ggml_tensor * build_qsa_sel_no_mem(
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                            int   il);

        ggml_tensor * build_qsa_mask(
          llm_graph_input_kpool * inp_kpool,
                    ggml_tensor * pooled,
                    ggml_tensor * cur,
                    ggml_tensor * inp_pos,
                    ggml_tensor ** sel_rows,
                            int   il);

        ggml_tensor * build_layer_attn_linear(
             llm_graph_input_rs * inp,
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_layer_ffn(
                    ggml_tensor * cur,
                            int   il);

        ggml_tensor * build_norm_gated(
                    ggml_tensor * input,
                    ggml_tensor * weights,
                    ggml_tensor * gate,
                            int   layer);

        // build_rs writes the state tensor in place, so one gather per cache tensor is reused
        std::map<ggml_tensor *, ggml_tensor *> rs_rows;
        ggml_tensor *                          qsa_idx_weights = nullptr;

        // the selection of all visible blocks and its row lists, the same ones for every QSA layer
        ggml_tensor * qsa_all_sel  = nullptr;
        ggml_tensor * qsa_all_rows = nullptr;

        // one conv history per cache tensor: delta-net and PLE each have their own
        ggml_tensor * build_conv_state_at(
             llm_graph_input_rs * inp,
                    ggml_tensor * conv_states_all,
                    ggml_tensor * x,
                        int64_t   state_cols,
                        int64_t   channels,
                            int   il);

        ggml_tensor * build_inp_ple(
  const llama_memory_hybrid_idx_context * mctx_hyb);

        void build_inp_ple_async(
  const llama_memory_hybrid_idx_context * mctx_hyb,
                                 size_t   row_sz);

        ggml_tensor * build_ple(
             llm_graph_input_rs * inp,
                    ggml_tensor * emb,
                    ggml_tensor * hidden,
                            int   il);

        // returns pair of qkv, z
        std::pair<ggml_tensor *, ggml_tensor *> build_qkvz(
                    ggml_tensor * input,
                        int64_t   n_seq_tokens,
                        int64_t   n_seqs,
                            int   il);
    };

    // MTP draft head: one QSA block after the trunk, fed by the trunk's hc-wide residual
    struct graph_mtp : public graph {
        graph_mtp(const llm_graph_params & params);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override;
};

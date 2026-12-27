#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"

// DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
void llama_model_dflash::load_tensors_dspark(int64_t n_vocab_draft) {
    LLAMA_LOAD_LOCALS;

    const int64_t dspark_markov_rank = ml->get_tensor_meta("markov_w1.weight")->ne[0];

    dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);
    dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab_draft }, 0);
    dspark_markov_w2_b = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "bias"),   { n_vocab_draft }, TENSOR_NOT_REQUIRED);

    dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + dspark_markov_rank, 1 }, TENSOR_NOT_REQUIRED);
    dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

    // f_rnn: the rnn head also reads a mix of the target features of the last committed token
    const int64_t n_joint = (hparams.dspark_f_rnn ? 2*n_embd : n_embd) + 2*dspark_markov_rank;

    dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { n_joint, 3*dspark_markov_rank }, TENSOR_NOT_REQUIRED);
    dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3*dspark_markov_rank }, dspark_joint_proj ? 0 : TENSOR_NOT_REQUIRED);

    if (hparams.dspark_f_rnn) {
        dspark_markov_ctx_mix  = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_MIX,  "weight"), { (int64_t) target_layer_ids.size() }, 0);
        dspark_markov_ctx_norm = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_CTX_NORM, "weight"), { n_embd }, 0);
    }

    dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, TENSOR_NOT_REQUIRED);

    LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld)\n", __func__, (long long) dspark_markov_rank);
}

// DSpark block [anchor, mask_1, ..., mask_k] per sequence: slot k > 0 uses mask row k - 1, the anchor uses its (normed) token embedding
ggml_tensor * llama_model_dflash::build_dspark_inp_block(const llm_graph_context & g, const llama_model & model, ggml_tensor * inp_tokens) {
    ggml_context * ctx0 = g.ctx0;

    const int64_t n_embd   = g.n_embd;
    const int64_t n_tokens = g.n_tokens;

    ggml_tensor * tok_embd = get_tok_embd(g, model);

    const int64_t n_blocks     = g.ubatch.n_seqs_unq;
    const int64_t block_drafts = n_blocks > 0 ? n_tokens / n_blocks : 0;

    if (block_drafts == 0 || n_tokens % n_blocks != 0 || block_drafts > (int64_t) g.hparams.dflash_block_size) {
        // not a draft block (e.g. graph reserve)
        return ggml_get_rows(ctx0, tok_embd, inp_tokens);
    }

    // look up the whole block and view the anchor rows
    ggml_tensor * embd = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    ggml_tensor * cur  = ggml_view_3d(ctx0, embd, n_embd, 1, n_blocks, embd->nb[1], (size_t) block_drafts * embd->nb[1], 0);
    if (model.tok_norm) {
        cur = g.build_norm(cur, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }

    if (block_drafts > 1) {
        ggml_tensor * masks = ggml_view_3d(ctx0, model.dspark_mask_embd, n_embd, block_drafts - 1, 1,
                model.dspark_mask_embd->nb[1], model.dspark_mask_embd->nb[2], 0);
        masks = ggml_repeat_4d(ctx0, ggml_cast(ctx0, masks, GGML_TYPE_F32), n_embd, block_drafts - 1, n_blocks, 1);
        cur = ggml_concat(ctx0, cur, masks, 1);
    }

    return ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
}

// true when every draft row of the ubatch draws at 1/temp 0, i.e. argmax (the anchor rows hold f_rnn)
static bool dspark_draws_greedy(const llama_ubatch & ubatch, int64_t n_embd_state) {
    const int64_t n_blocks = ubatch.n_seqs_unq;
    if (!ubatch.embd_state || n_blocks == 0 || ubatch.n_tokens % n_blocks != 0) {
        return false;
    }
    const int64_t block_drafts = ubatch.n_tokens / n_blocks;
    for (int64_t r = 0; r < ubatch.n_tokens; ++r) {
        if (r % block_drafts != 0 && ubatch.embd_state[r*n_embd_state + 1] != 0.0f) {
            return false;
        }
    }
    return true;
}

// the rnn state input: a greedy graph has no draw chain, so it is reused only when the ubatch's greediness matches
class llm_graph_input_dspark_state final : public llm_graph_input_embd_h {
public:
    llm_graph_input_dspark_state(int64_t n_embd, bool greedy) : llm_graph_input_embd_h(n_embd, n_embd), greedy(greedy) {}

    bool can_reuse(const llm_graph_params & params) override {
        return llm_graph_input_embd_h::can_reuse(params) && dspark_draws_greedy(params.ubatch, n_embd_state) == greedy;
    }

    const bool greedy;
};

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position
// rnn_state: [n_embd, n_tokens] per-token state of the Inkling2 rnn head (see llama_batch_ext_select_n_embd_state)
//   anchor row: f_rnn, an extra rnn input; draft row i: [uniform | 1/temp | 0...] of its draw
//   each step draws its token at 1/temp (0: argmax) and packs [token, k, ids, probs] into h_nextn
// softcap_after_bias: softcap(base + bias) instead of leaving the logits uncapped
// greedy: every draw is argmax, h_nextn packs only [token]
static void build_dspark_markov_head(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden = nullptr,
        ggml_tensor * rnn_state = nullptr, bool softcap_after_bias = false, bool greedy = false) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");

    // confidence head is optional
    const bool has_conf = model.dspark_conf_proj != nullptr;

    // rnn head: gated state carried across block positions
    const bool is_rnn = model.dspark_joint_proj != nullptr;
    GGML_ASSERT(!is_rnn || hidden != nullptr);

    ggml_tensor * base = res->t_logits; // [n_vocab, n_tokens]
    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    const auto it = model.gguf_kv.find("dflash.block_size");
    GGML_ASSERT(it != model.gguf_kv.end() && "DSpark draft requires 'dflash.block_size' in GGUF metadata");
    const int64_t block_size = std::stoi(it->second);
    GGML_ASSERT(block_size > 0);

    // bonus anchor (SpecForge exports): slot 0 is a bonus token, not a prediction slot
    const auto it_anchor          = model.gguf_kv.find("dflash.sample_from_anchor");
    const bool sample_from_anchor = it_anchor == model.gguf_kv.end() || it_anchor->second == "true";
    const int64_t i_draft_beg    = sample_from_anchor ? 0 : 1;

    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tok % n_blocks == 0 && "DSpark markov head requires equal-size blocks");
    // runtime tokens per block in this ubatch (anchor + drafted positions), bounded by training block_size
    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return;
    }

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    const int64_t n_embd = g.hparams.n_embd;

    // n_rows values from offset off of the state at block position i, [n_rows, n_blocks]
    const auto state_rows = [&](int64_t n_rows, int64_t off, int64_t i) {
        return ggml_cont(ctx0, ggml_view_2d(ctx0, rnn_state, n_rows, n_blocks, (size_t) block_drafts * rnn_state->nb[1],
                i*rnn_state->nb[1] + off*ggml_element_size(rnn_state)));
    };

    ggml_tensor * f_rnn     = nullptr; // [n_embd, n_blocks]
    ggml_tensor * inv_temp  = nullptr; // [1, n_blocks]
    ggml_tensor * is_greedy = nullptr; // [1, n_blocks], 1 when inv_temp is 0
    if (rnn_state) {
        // the anchor row holds f_rnn, so it cannot be a draft row
        GGML_ASSERT(!has_conf && !sample_from_anchor && rnn_state->ne[0] == n_embd);
        f_rnn = state_rows(n_embd, 0, 0);
        if (block_drafts > i_draft_beg && !greedy) {
            inv_temp  = state_rows(1, 1, i_draft_beg);
            is_greedy = ggml_scale_bias(ctx0, ggml_step(ctx0, inv_temp), -1.0f, 1.0f);
        }
    }

    // the draws keep the top n_cand candidates, q of the verifier is their distribution
    const int64_t n_cand = std::min<int64_t>(64, n_vocab);
    GGML_ASSERT(!rnn_state || 2 + 2*n_cand <= n_embd);

    // draw the token of block position i from softmax(top_k(col) * inv_temp), like the backend dist sampler
    // returns [n_embd, n_blocks] packed rows [token, n_cand, ids, probs] and sets the next prev
    const auto draw = [&](ggml_tensor * col, int64_t i, ggml_tensor *& next) {
        ggml_tensor * ids   = ggml_top_k(ctx0, col, n_cand); // [n_cand, n_blocks], unordered
        ggml_tensor * vals  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, col, 1, n_vocab, n_blocks), ids), n_cand, n_blocks);

        // the top-k order can change between runs, sort by logit so a seed draws the same tokens
        ggml_tensor * order = ggml_argsort(ctx0, vals, GGML_SORT_ORDER_DESC);
        ids  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids,  1, n_cand, n_blocks), order), n_cand, n_blocks);
        vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, vals, 1, n_cand, n_blocks), order), n_cand, n_blocks);

        ggml_tensor * probs = ggml_soft_max(ctx0, ggml_mul(ctx0, vals, inv_temp));

        // index of the first candidate whose cumulative probability passes the uniform
        ggml_tensor * n_over = ggml_sum_rows(ctx0, ggml_step(ctx0, ggml_sub(ctx0, ggml_cumsum(ctx0, probs), state_rows(1, 0, i))));
        ggml_tensor * idx    = ggml_cast(ctx0, ggml_scale_bias(ctx0, ggml_clamp(ctx0, n_over, 1.0f, (float) n_cand), -1.0f, (float) n_cand), GGML_TYPE_I32);

        ggml_tensor * ids_f  = ggml_cast(ctx0, ids, GGML_TYPE_F32);
        ggml_tensor * drawn  = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids_f, 1, n_cand, n_blocks), idx), 1, n_blocks);
        ggml_tensor * argmax = ggml_reshape_2d(ctx0, ggml_cast(ctx0, ggml_argmax(ctx0, col), GGML_TYPE_F32), 1, n_blocks);

        // greedy keeps the exact argmax
        ggml_tensor * tok = ggml_add(ctx0, drawn, ggml_mul(ctx0, is_greedy, ggml_sub(ctx0, argmax, drawn)));
        next = ggml_cast(ctx0, ggml_reshape_1d(ctx0, tok, n_blocks), GGML_TYPE_I32);

        ggml_tensor * k_col = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_blocks), (float) n_cand);
        ggml_tensor * row   = ggml_concat(ctx0, ggml_concat(ctx0, ggml_concat(ctx0, tok, k_col, 0), ids_f, 0), probs, 0);
        return ggml_pad(ctx0, row, n_embd - row->ne[0], 0, 0, 0);
    };

    const float softcap = softcap_after_bias ? g.hparams.f_final_logit_softcapping : 0.0f;

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;
    ggml_tensor * cat_draw = nullptr;

    // the rnn head returns its tokens in h_nextn: build the block logits only when the ubatch has output rows
    const bool out_logits = !rnn_state || g.n_outputs > 0;

    if (!sample_from_anchor) {
        // bonus anchor slot: pass the logits through unbiased, pad the (unread) confidence column
        cat = out_logits ? ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0)) : nullptr;
        if (has_conf) {
            cat_conf = ggml_sigmoid(ctx0, ggml_view_2d(ctx0, base, 1, n_blocks, base_stride, 0));
        }
        if (rnn_state) {
            cat_draw = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_blocks), 0.0f);
        }
    }

    ggml_tensor * state = nullptr; // [R, n_blocks]

    // TODO: without rnn_state the in-graph chain is greedy (argmax); sampling params affect only the final
    //       token pick, not the Markov conditioning path
    for (int64_t i = i_draft_beg; i < block_drafts; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev); // [R, n_blocks]
        ggml_tensor * markov  = w1_prev;

        if (is_rnn) {
            const int64_t rank = w1_prev->ne[0];
            if (state == nullptr) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);
            }

            ggml_tensor * hidden_i = ggml_view_2d(ctx0, hidden, hidden->ne[0], n_blocks,
                                                  (size_t) block_drafts * hidden->nb[1], i*hidden->nb[1]);
            ggml_tensor * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, w1_prev, 0), ggml_cont(ctx0, hidden_i), 0);
            if (f_rnn) {
                joint = ggml_concat(ctx0, joint, f_rnn, 0);
            }
            joint = ggml_add(ctx0, g.build_lora_mm(model.dspark_joint_proj, joint), model.dspark_joint_proj_b); // [3R, n_blocks]

            const auto chunk = [&](int64_t k) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, n_blocks, joint->nb[1], k*rank*ggml_element_size(joint)));
            };
            ggml_tensor * gate = ggml_sigmoid(ctx0, chunk(0));
            ggml_tensor * cand = ggml_tanh(ctx0, chunk(1));

            // state = gate * state + (1 - gate) * cand
            state  = ggml_add(ctx0, cand, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, cand)));
            markov = ggml_tanh(ctx0, chunk(2));
        }

        ggml_tensor * bias = g.build_lora_mm(w2, markov); // [n_vocab_draft, n_blocks]
        if (model.dspark_markov_w2_b) {
            bias = ggml_add(ctx0, bias, model.dspark_markov_w2_b);
        }
        if (model.d2t) {
            // reduced draft vocab: scatter the bias to the target rows (base is -inf on the others)
            const int64_t n_draft_vocab = bias->ne[0];
            ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_blocks), 0.0f);
            bias = ggml_set_rows(ctx0, full,
                    ggml_reshape_3d(ctx0, bias,      1,             n_draft_vocab, n_blocks),
                    ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
            bias = ggml_reshape_2d(ctx0, bias, n_vocab, n_blocks);
        }

        // position i of every block: strided view [n_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);
        if (softcap > 0.0f) {
            col = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, col, 1.0f/softcap)), softcap);
        }

        if (out_logits) {
            cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;
        }

        if (has_conf) {
            // confidence head input: predicts per-position acceptance
            ggml_tensor * conf_inp   = res->t_embd; // [n_embd, n_tok]
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b)  -- [1, n_blocks]
            ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                    (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), markov, 0);
            ggml_tensor * conf = g.build_lora_mm(model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf = ggml_sigmoid(ctx0, conf);

            cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;
        }

        if (rnn_state) {
            ggml_tensor * packed = nullptr;
            if (greedy) {
                prev   = ggml_argmax(ctx0, col);
                packed = ggml_pad(ctx0, ggml_reshape_2d(ctx0, ggml_cast(ctx0, prev, GGML_TYPE_F32), 1, n_blocks), n_embd - 1, 0, 0, 0);
            } else {
                packed = draw(col, i, prev);
            }
            cat_draw = cat_draw ? ggml_concat(ctx0, cat_draw, packed, 1) : packed;
        } else if (i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }
    }

    if (cat_draw) {
        // position-major like cat; restore ubatch block-major order
        ggml_tensor * draws = ggml_reshape_3d(ctx0, cat_draw, n_embd, n_blocks, block_drafts);
        draws = ggml_cont(ctx0, ggml_permute(ctx0, draws, 0, 2, 1, 3));
        res->t_h_nextn = ggml_reshape_2d(ctx0, draws, n_embd, n_tok);
        ggml_build_forward_expand(g.gf, res->t_h_nextn);
    }

    // no output rows: nothing reads the block logits (the rnn head has no confidence head)
    if (!out_logits) {
        return;
    }

    // cat is position-major; restore ubatch block-major order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3)); // [n_vocab, block_drafts, n_blocks]
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    if (has_conf) {
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);

        // note: broadcast the [1, n_tok] confidences to n_embd-wide rows to be able to reuse `llama_get_embeddings_nextn`
        conf = ggml_repeat(ctx0, conf, res->t_embd);
        res->t_h_nextn = conf;
        ggml_build_forward_expand(g.gf, conf);
    }

    res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

llama_model_dflash::graph_dspark::graph_dspark(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.has_embd() || ubatch.embd_row) {
        build_inject();
        return;
    }

    // the Inkling2 rnn head state arrives as the state embedding of the block tokens
    ggml_tensor * inp_tokens = nullptr;
    ggml_tensor * rnn_state  = nullptr;
    bool          greedy     = false;
    if (hparams.dspark_f_rnn && ubatch.embd_state) {
        inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_tokens);
        res->t_inp_tokens = inp_tokens;

        greedy = dspark_draws_greedy(ubatch, n_embd);

        auto inp = std::make_unique<llm_graph_input_dspark_state>(n_embd, greedy);
        inp->tokens = inp_tokens;
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        rnn_state = inp->h;
        res->add_input(std::move(inp));
    } else {
        inp_tokens = build_inp_tokens();
    }

    // the whole block shares the mask row of its first query (the anchor)
    if (model.dspark_mask_embd && use_iswa) {
        inp_attn_iswa->self_attn_mask_swa.block_uniform = true;
    }

    ggml_tensor * cur = build_layers(inp_tokens);

    build_logits(cur);

    // bias the draft logits with the Markov head
    if (!hparams.dspark_f_rnn) {
        build_dspark_markov_head(*this, model, inp_tokens);
    } else if (rnn_state) {
        build_dspark_markov_head(*this, model, inp_tokens, cur, rnn_state, true, greedy);
    }
}

// DeepSeek-V4.1 DSpark decoder (mtp.0..2), dual-mode by batch type like graph_dsv4:
//   * embd batch  -> writes every stage's kv_norm(wkv(main_proj(target features))) into its window ring
//   * token batch -> [anchor, noise...] block through the stages, single-pass mHC, no per-head q norm
// window of a block = window of its first query, see n_swa

#pragma once

#include "server-slot.h"

struct server_context_impl {
    friend struct server_context;
    friend struct server_routes;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    const llama_vocab * vocab = nullptr;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_context_impl() = default;

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    bool logits_on_demand = false; // see llama_set_logits_on_demand()

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // true if one of the contexts cannot take back n_draft tokens, then both go back to the checkpoint
    bool needs_spec_ckpt(size_t n_draft) const {
        const auto needs_ckpt = [&](const llama_context * ctx, common_context_seq_rm_type type) {
            return type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL || (type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx));
        };
        return needs_ckpt(ctx_tgt, ctx_tgt_seq_rm_type) || (ctx_dft != nullptr && needs_ckpt(ctx_dft, ctx_dft_seq_rm_type));
    }

    // a new task can wait for a busy slot with the same prompt prefix and copy it, see find_donor()
    bool can_share_prompt = false;

    // the memory has no partial copy: the donor splits its prompt at the end of the shared tokens, see n_tokens_split
    bool share_prompt_exact = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    // KV preemption: number of released slots, a paused request retries only after this changes
    uint64_t n_slot_release = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;



    // lifecycle, tasks & checkpoints (server-context.cpp)
    void destroy();
    void handle_sleeping_state(bool new_state);
    bool load_model(common_params & params);
    bool init();

    server_slot * get_slot_by_id(int id_slot);
    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id);
    std::vector<server_slot_info> get_slot_infos() const;
    static bool can_share_task(const server_task & task);
    server_slot_donor find_donor(const server_slot & slot, const server_task & task);
    void start_waiting_slots();
    void cache_idle_slots(int32_t id_slot_keep = -1);
    void update_prompt_cache(server_slot & slot, const server_task & task);
    bool try_clear_idle_slots();
    bool launch_slot_with_task(server_slot & slot, server_task && task);
    bool process_token(completion_token_output & result, server_slot & slot);
    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const;

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);
    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER);
    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0);
    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false);
    void send_final_response(server_slot & slot);

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot);
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task);
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max);

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read);
    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n_elem = 0;
        if (!ckpt_read(ifs, &n_elem, sizeof(n_elem), n_read)) { return false; }
        if (n_elem > n_avail / sizeof(typename Buf::value_type)) { return false; }
        buf.resize(n_elem);
        return ckpt_read(ifs, buf.data(), buf.size() * sizeof(typename Buf::value_type), n_read);
    }
    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written);
    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n_elem = buf.size();
        ckpt_write(ofs, &n_elem, sizeof(n_elem), n_written);
        ckpt_write(ofs, buf.data(), buf.size() * sizeof(typename Buf::value_type), n_written);
    }

    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const;
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const;
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const;
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const;
    bool process_single_task(server_task && task, bool is_yielding);

    // core inference decode loop (server-loop.cpp)
    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback);
    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback);
    void abort_all_slots(const std::string & reason);
    void update_slots();
    void pre_decode();
    bool preempt_slot(int32_t off);
    bool decode(int32_t & n_batch, int32_t off);
    void post_decode(int32_t n_batch_tokens, int32_t off);

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

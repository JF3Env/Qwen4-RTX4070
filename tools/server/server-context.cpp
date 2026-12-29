#include "server-context-impl.h"

void server_context_impl::destroy() {
    spec.reset();
    spec_init.reset();

    ctx_dft   = nullptr;
    model_dft = nullptr;

    llama_init.reset();

    ctx_tgt = nullptr;
    model_tgt = nullptr;
}

void server_context_impl::handle_sleeping_state(bool new_state) {
    GGML_ASSERT(sleeping != new_state);
    if (new_state) {
        SRV_INF("%s", "server is entering sleeping state\n");
        destroy();
    } else {
        SRV_INF("%s", "server is exiting sleeping state\n");
        if (!load_model(params_base)) {
            GGML_ABORT("failed to reload model after sleeping");
        }
    }
    sleeping = new_state;
}

// load the model and initialize llama_context
// this may also be called to resume from sleeping state
bool server_context_impl::load_model(common_params & params) {
    const bool is_resume = sleeping;

    params_base = params;
    const auto output_limits = server_output_limits(params_base);
    params_base.n_outputs_max = output_limits.total;
    params_base.n_outputs_max_per_seq = output_limits.per_seq;

    const bool has_draft = params.speculative.has_dft();
    const bool has_spec  = has_draft;

    SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
    SRV_TRC("local path '%s'\n", params.model.path.c_str());

    // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model
    // it is created with the target context as its ctx_other below (common_speculative_init_from_params)
    params_base.speculative.draft.ctx_paired = true;

    llama_init = common_init_from_params(params_base);

    model_tgt = llama_init->model();
    ctx_tgt   = llama_init->context();

    if (model_tgt == nullptr) {
        SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
        return false;
    }

    if (ctx_tgt == nullptr) {
        SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
        return false;
    }

    logits_on_demand = llama_set_logits_on_demand(ctx_tgt, true);

    vocab = llama_model_get_vocab(model_tgt);

    n_ctx = llama_n_ctx(ctx_tgt);

    add_bos_token = llama_vocab_get_add_bos(vocab);

    if (has_spec) {

        {
            common_params params_dft = common_base_params_to_speculative(params_base);

            spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
            model_dft = spec_init->model();
            ctx_dft   = spec_init->context();

            if (has_draft && model_dft == nullptr) {
                SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                return false;
            }

            if (ctx_dft == nullptr) {
                SRV_ERR("%s", "failed to create MTP context\n");
                return false;
            }

            params_base.speculative.draft.ctx_tgt = ctx_tgt;
            params_base.speculative.draft.ctx_dft = ctx_dft;
        }

    }

    if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
        }

        if (params_base.n_cache_reuse) {
            params_base.n_cache_reuse = 0;
            SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
        }
    }

    if (llama_model_n_swa(model_tgt) == 0) {
        if (params_base.swa_full) {
            params_base.swa_full = false;
            SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
        }
    }

    n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

    // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
    n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

    // Necessary similarity of prompt for slot selection
    slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

    const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

    {
        // note: the capping itself is done in n_ctx_slot(), here we only report it
        const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            if (n_ctx_seq > params_base.kv_unified_per_slot) {
                SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                        n_ctx_seq, params_base.kv_unified_per_slot);
            } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                // cap is above the per-slot pool capacity, so it can never bind
                SRV_WRN(
                    "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                    "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                    "n_parallel * kv_unified_per_slot)\n",
                    params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
            }
        }

        const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
            std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

        if (n_ctx_capped > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                    n_ctx_capped, n_ctx_train);
        }
    }

    slots.clear();

    ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
        SRV_WRN("%s", "speculative decoding not supported by this context\n");
    }

    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
        SRV_TRC("%s", "speculative decoding will use checkpoints\n");
    }

    // setup slots
    SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
            params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

    // initialize slots
    for (int i = 0; i < params_base.n_parallel; i++) {
        slots.emplace_back();
    }

    // try speculative decoding
    if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
        try {
            spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
        } catch (const std::exception & e) {
            SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
            if (params_base.speculative.has_synth()) {
                return false;
            }
        }
    }

    if (ctx_dft) {
        ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
    }

    if (spec) {
        SRV_TRC("%s", "speculative decoding context initialized\n");
    } else {
        spec_init.reset();
        ctx_dft   = nullptr;
        model_dft = nullptr;
    }

    if (!spec && params_base.speculative.has_synth()) {
        SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
        return false;
    }

    // the copy shares the KV cells between 2 slots, and shifting a shared cell would move it for both
    {
        // a part of a sequence can be copied only if all of its cells are kept
        const auto is_exact = [](common_context_seq_rm_type type) {
            return type != COMMON_CONTEXT_SEQ_RM_TYPE_PART;
        };
        share_prompt_exact = is_exact(ctx_tgt_seq_rm_type) || (ctx_dft && is_exact(ctx_dft_seq_rm_type));

        // TODO: test the memory with a bounded rollback (RS), then enable it
        const auto is_supported = [](common_context_seq_rm_type type) {
            return type == COMMON_CONTEXT_SEQ_RM_TYPE_PART || type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        };

        const char * reason = nullptr;
        if (params_base.n_parallel < 2) {
            reason = "single slot";
        } else if (!params_base.kv_unified) {
            reason = "it needs --kv-unified";
        } else if (params_base.ctx_shift) {
            reason = "not compatible with --context-shift";
        } else if (params_base.n_cache_reuse > 0) {
            reason = "not compatible with --cache-reuse";
        } else if (n_swa > 0) {
            // TODO: the SWA cache reuses a cell only if it has 1 sequence, so the shared cells fill it up
            reason = "not supported with a sliding window, it needs --swa-full";
        } else if (!is_supported(ctx_tgt_seq_rm_type)) {
            reason = "not supported by the memory of this model";
        } else if (ctx_dft && !is_supported(ctx_dft_seq_rm_type)) {
            reason = "not supported by the memory of the draft model";
        } else if (!llama_uses_kv_rows(ctx_tgt)) {
            reason = "the model does not use KV rows";
        } else if (ctx_dft && !llama_uses_kv_rows(ctx_dft)) {
            reason = "the draft model does not use KV rows";
        }

        can_share_prompt = reason == nullptr;
        slot_sched.donor_exact = share_prompt_exact;

        if (can_share_prompt) {
            SRV_INF("prompt sharing between slots is enabled%s\n", share_prompt_exact ? " (copy at the end of the shared tokens only)" : "");
        } else {
            SRV_INF("prompt sharing between slots is disabled: %s\n", reason);
        }
    }

    for (int i = 0; i < params_base.n_parallel; i++) {
        server_slot & slot = slots[i];

        slot.id      = i;
        slot.ctx_tgt = ctx_tgt;
        slot.ctx_dft = ctx_dft;
        slot.mem.init(ctx_tgt, ctx_dft);
        slot.spec    = spec.get();
        slot.n_ctx   = n_ctx_slot();

        SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

        slot.callback_on_release = [this](int id_slot) {
            n_slot_release++;
            queue_tasks.pop_deferred_tasks(id_slot);
        };

        slot.callback_on_reset = [this](const server_slot & slot) {
            // flush the generated token stats before reset()
            if (slot.stats.n_gen > 0) {
                metrics_on_prediction(slot);
            }
        };

        slot.reset();
    }

    {
        const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
        trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

        if (trace) {
            SRV_WRN("LLAMA_TRACE = %d\n", trace);
        }
    }

    {
        const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
        slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

        if (slots_debug) {
            SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
        }
    }

    {
        const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
        slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

        if (slots_n_diff) {
            SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
        }
    }

    // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
    {
        const int32_t n_batch = llama_n_batch(ctx_tgt);
        batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel));
    }

    if (params_base.cache_ram_mib != 0) {
        if (params_base.cache_ram_mib < 0) {
            SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
        } else {
            SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
        }
        SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

        prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
    } else {
        SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
    }
    SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

    if (params_base.n_ctx_checkpoints > 0) {
        SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
    } else {
        SRV_TRC("%s", "context checkpoints disabled\n");
    }

    model_name = server_get_model_name(params_base);

    model_aliases = params_base.model_alias;
    model_tags    = params_base.model_tags;

    // propagate new defaults back to caller
    params = params_base;

    if (!is_resume) {
        return init();
    }

    return true;
}

// unlike load_model(), this is only called once during initialization
bool server_context_impl::init() {
    GGML_ASSERT(ctx_tgt   != nullptr);
    GGML_ASSERT(model_tgt != nullptr);

    GGML_ASSERT(!sleeping);

    // wiring up server queues
    queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
        return process_single_task(std::move(task), is_yielding);
    });
    queue_tasks.on_update_slots([this]() {
        update_slots();
    });
    queue_tasks.on_sleeping_state([this](bool sleeping) {
        handle_sleeping_state(sleeping);
    });

    metrics.init();

    if (params_base.cache_idle_slots) {
        if (params_base.cache_ram_mib == 0) {
            SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
            params_base.cache_idle_slots = false;
        } else {
            if (params_base.kv_unified) {
                SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
            } else {
                // without a unified KV cache, clearing a slot frees no reusable room, so we only
                // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
            }
            SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
        }
    }

    // populate chat template params
    {
        common_chat_templates_ptr chat_templates;
        bool enable_thinking = false;

        try {
            chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

            SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

            // thinking is enabled if:
            // 1. It's not explicitly disabled via --reasoning off
            // 2. The chat template supports it
            const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
            enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
            SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
        } catch (const std::exception & e) {
            SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
            SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
            SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
            return false;
        }

        // IMPORTANT: chat_params is reused across sleeping / resuming states,
        //            never store llama_context/llama_model pointers in chat_params,
        //            as they may be invalidated after sleeping
        chat_params = {
            /* use_jinja             */ params_base.use_jinja,
            /* prefill_assistant     */ params_base.prefill_assistant,
            /* reasoning_format      */ params_base.reasoning_format,
            /* chat_template_kwargs  */ params_base.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* enable_thinking       */ enable_thinking,
            /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
            /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
            /* force_pure_content    */ params_base.force_pure_content_parser,
            /* json_schema           */ params_base.sampling.json_schema,
            /* prompt_hints          */ params_base.prompt_hints,
        };

        {
            auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
            auto it = params_base.default_template_kwargs.find("preserve_reasoning");
            bool supported = caps.at("supports_preserve_reasoning").get<bool>();
            bool specified = params_base.preserve_reasoning_specified;
            // note: the kwarg is enabled by default if not specified explicitly, so check the value
            bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
            if (supported) {
                SRV_TRC("preserve_reasoning kwarg: %s\n",
                        it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
            } else {
                SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
            }
            if (supported && !specified) {
                SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
            }
            if (supported && !enabled) {
                SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
            }
            if (!supported && specified && enabled) {
                SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
            }
        }
    }

    return true;
}

server_slot * server_context_impl::get_slot_by_id(int id_slot) {
    for (server_slot & slot : slots) {
        if (slot.id == id_slot) {
            return &slot;
        }
    }

    return nullptr;
}

server_slot * server_context_impl::get_slot_by_cmpl_id(const std::string & cmpl_id) {
    if (cmpl_id.empty()) {
        return nullptr;
    }

    for (server_slot & slot : slots) {
        if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
            return &slot;
        }
    }

    return nullptr;
}

std::vector<server_slot_info> server_context_impl::get_slot_infos() const {
    std::vector<server_slot_info> res;
    for (const server_slot & slot : slots) {
        server_slot_info info = { slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt, slot.n_ctx };

        info.is_running = slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT || slot.state == SLOT_STATE_GENERATING;
        info.is_paused = slot.state == SLOT_STATE_PREEMPTED;
        info.preempt_epoch = slot.preempt_epoch;
        info.n_preempt_tokens = (int32_t) slot.preempt_tokens.size();

        res.push_back(info);
    }
    return res;
}

// the tasks that can give or take the start of a prompt
bool server_context_impl::can_share_task(const server_task & task) {
    return task.type == SERVER_TASK_TYPE_COMPLETION
        && !task.is_parent()
        && !task.is_child()
        && task.params.cache_prompt
        && task.n_tokens_shared == 0;
}

// a busy slot that the task can copy the start of its prompt from, call after the prompt cache update
server_slot_donor server_context_impl::find_donor(const server_slot & slot, const server_task & task) {
    if (!can_share_prompt || !can_share_task(task)) {
        return {};
    }

    auto infos = get_slot_infos();
    for (size_t i = 0; i < infos.size(); i++) {
        const server_slot & other = slots[i];
        infos[i].can_donate = other.is_processing()
            && other.task->type == task.type
            && can_share_task(*other.task);

        const bool is_started = other.state != SLOT_STATE_IDLE && other.state != SLOT_STATE_WAIT_OTHER && other.state != SLOT_STATE_STARTED;
        infos[i].n_task_done = is_started ? other.prompt.n_tokens() : -1;
    }

    const int32_t n_have = slot.prompt.get_shareable_prefix(task.tokens, share_prompt_exact);

    return slot_sched.select_donor(infos, task, slot.id, n_have);
}

// start the slots that wait for a donor, with the start of the prompt copied from it if possible
// call only when no token is pending in the batch: the copy takes the cells that exist now
void server_context_impl::start_waiting_slots() {
    for (auto & slot : slots) {
        slot.n_tokens_split = -1;
    }

    for (auto & slot : slots) {
        if (slot.state != SLOT_STATE_WAIT_OTHER || slot.id_slot_donor == -1) {
            continue;
        }

        server_slot & donor = *get_slot_by_id(slot.id_slot_donor);

        const bool same_task = donor.is_processing() && donor.task->id == slot.id_task_donor;
        const bool is_pending = same_task &&
            (donor.state == SLOT_STATE_WAIT_OTHER || donor.state == SLOT_STATE_STARTED || donor.state == SLOT_STATE_PROCESSING_PROMPT);

        const int32_t n_donor = same_task
            ? donor.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact) : 0;

        const bool past_split = donor.state == SLOT_STATE_PROCESSING_PROMPT && donor.prompt.n_tokens() > slot.n_tokens_donor;
        if (is_pending && n_donor < slot.n_tokens_donor && !past_split) {
            // the nearest split first, the donor goes on to the next one after the copy
            if (share_prompt_exact && (donor.n_tokens_split == -1 || donor.n_tokens_split > slot.n_tokens_donor)) {
                donor.n_tokens_split = slot.n_tokens_donor;
            }
            continue;
        }

        const int32_t n_have = slot.prompt.get_shareable_prefix(slot.task->tokens, share_prompt_exact);

        if (n_donor > n_have) {
            SLT_INF(slot, "copying the first %d tokens of the prompt from slot %d (n_have = %d, n_wait = %d)\n", n_donor, donor.id, n_have, slot.n_tokens_donor);
            SLT_DBG(slot, "%s", "__TEST_TAG_SHARE_PROMPT__\n");

            donor.copy_prefix_to(slot, n_donor, share_prompt_exact);
        } else {
            SLT_WRN(slot, "nothing to copy from slot %d (n_donor = %d, n_have = %d, n_wait = %d)\n", donor.id, n_donor, n_have, slot.n_tokens_donor);
        }

        slot.id_slot_donor  = -1;
        slot.id_task_donor  = -1;
        slot.n_tokens_donor = 0;

        slot.state = SLOT_STATE_STARTED;
    }
}

// save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
void server_context_impl::cache_idle_slots(int32_t id_slot_keep) {
    if (!params_base.cache_idle_slots) {
        return;
    }

    for (auto & slot : slots) {
        if (slot.id != id_slot_keep && !slot.is_processing()) {
            SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

            if (slot.prompt_save(*prompt_cache)) {
                SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                prompt_cache->update();
            }

            if (params_base.kv_unified) {
                // [TAG_IDLE_SLOT_CLEAR]
                slot.prompt_clear();
            }
        }
    }
}

// call only when the task is sure to launch on the slot
void server_context_impl::update_prompt_cache(server_slot & slot, const server_task & task) {
    SRV_TRC("%s", "updating prompt cache\n");

    const int64_t t_start = ggml_time_us();

    slot.prompt_save(*prompt_cache);

    if (!slot.prompt_load(*prompt_cache, task.tokens)) {
        slot.prompt_clear();

        // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
        // the cache entry is kept on failure, so free those slots and retry once
        if (params_base.kv_unified && params_base.cache_idle_slots) {
            cache_idle_slots(slot.id);

            SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

            if (!slot.prompt_load(*prompt_cache, task.tokens)) {
                slot.prompt_clear();
            }
        }
    }

    prompt_cache->update();

    SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
}

// return true if at least one slot has been cleared
// TODO: improve logic
//       - smarter decision which slot to clear (LRU or longest prompt?)
//       - move slot to level 2 cache instead of removing?
//       - instead of purging, try to store and resume later?
bool server_context_impl::try_clear_idle_slots() {
    bool res = false;

    if (!params_base.kv_unified) {
        return res;
    }

    for (auto & slot : slots) {
        if (slot.is_processing()) {
            continue;
        }

        if (slot.prompt.n_tokens() > 0) {
            SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

            slot.prompt_clear();

            res = true;

            // clear slots one by one
            break;
        }
    }

    return res;
}

bool server_context_impl::launch_slot_with_task(server_slot & slot, server_task && task) {
    slot.prompt.n_system = -1;
    slot.prompt.last_user_pos = task.params.message_spans.last_user_message_pos();
    for (const auto & span : task.params.message_spans.spans) {
        if (span.role == COMMON_CHAT_ROLE_USER) {
            slot.prompt.n_system = (int32_t) span.pos;
            break;
        }
    }

    if (!task.tokens.validate(ctx_tgt)) {
        send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
        return false;
    }

    SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

    // initialize samplers
    if (task.need_sampling()) {
        try {
            slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
        } catch (std::exception & e) {
            std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
            send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

        bool use_backend_sampling = task.params.sampling.backend_sampling;

        // TODO: getting pre sampling logits is not yet supported with backend sampling
        use_backend_sampling &= !need_pre_sample_logits;

        // TODO: tmp until backend sampling is fully implemented
        if (use_backend_sampling) {
            slot.set_n_best(0);
            llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
        } else {
            slot.set_n_best(common_sampler_n_best(slot.smpl.get(), logits_on_demand));
        }

        SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
        SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

        if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
            const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                ? std::random_device{}()
                : task.params.sampling.seed;
            slot.spec_synth_rng.seed(seed);
        }
    } else {
        slot.smpl.reset();
        slot.set_n_best(0);
    }

    // the per-request limit takes priority over the global one
    slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

    slot.task = std::make_unique<const server_task>(std::move(task));

    slot.state = slot.task->is_child()
        ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
        : SLOT_STATE_STARTED;

    // reset server kill-switch counter
    n_empty_consecutive = 0;

    SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
    return true;
}

bool server_context_impl::process_token(completion_token_output & result, server_slot & slot) {
    // remember which tokens were sampled - used for repetition penalties during sampling
    const std::string token_str = result.text_to_send;
    slot.sampled = result.tok;

    slot.generated.append(token_str, result.tok);
    if (slot.task->params.return_tokens) {
        slot.generated_tokens.push_back(result.tok);
    }
    slot.has_next_token = true;

    // check if there is incomplete UTF-8 character at the end
    bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

    // search stop word and delete it
    if (!incomplete) {
        size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

        const std::string str_test = slot.generated.text.substr(pos);
        bool send_text = true;

        size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
        if (stop_pos != std::string::npos) {
            slot.generated.truncate(pos + stop_pos);
            pos = std::min(slot.n_sent_text, slot.generated.text.size());
        } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
            stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
            send_text = stop_pos == std::string::npos;
        }

        // check if there is any token to predict
        if (send_text) {
            // no send the stop word in the response
            result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
            slot.n_sent_text += result.text_to_send.size();
            // add the token to slot queue and cache
        } else {
            result.text_to_send = "";
        }

        slot.add_token(result);
        if (slot.task->params.stream) {
            send_partial_response(slot, result, false);
        }
    }

    if (incomplete) {
        slot.has_next_token = true;
    }

    // if context shifting is disabled, make sure that we don't run out of context
    if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
        slot.truncated      = true;
        slot.stop           = STOP_TYPE_LIMIT_CONTEXT;
        slot.has_next_token = false;

        SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
    }

    // check the limits
    if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
        slot.stop           = STOP_TYPE_LIMIT_TOKEN;
        slot.has_next_token = false;

        SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
    }

    const bool hit_token_or_context_limit = slot.stop == STOP_TYPE_LIMIT_TOKEN || slot.stop == STOP_TYPE_LIMIT_CONTEXT;

    if (slot.has_new_line) {
        // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
        if (slot.task->params.n_indent > 0) {
            // check the current indentation
            // TODO: improve by not doing it more than once for each new line
            if (slot.last_nl_pos > 0) {
                size_t pos = slot.last_nl_pos;

                int n_indent = 0;
                while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                    n_indent++;
                    pos++;
                }

                if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                    // Still trim the line if the token or context limit stopped generation.
                    if (!hit_token_or_context_limit) {
                        slot.stop = STOP_TYPE_LIMIT_INDENTATION;
                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                    slot.has_next_token = false;

                    // cut the last line
                    slot.generated.truncate(pos);
                }
            }

            // find the next new line
            {
                const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                if (pos != std::string::npos) {
                    slot.last_nl_pos = pos + 1;
                }
            }
        }
    }

    // check if there is a new line in the generated text
    if (result.text_to_send.find('\n') != std::string::npos) {
        slot.has_new_line = true;

        // if we have seen a new line, we stop after a certain time limit, but only upon another new line
        if (slot.stop == STOP_TYPE_NONE && slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
            slot.stop           = STOP_TYPE_LIMIT_TIME;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
        }
    }

    if (llama_vocab_is_eog(vocab, result.tok)) {
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;

        SLT_DBG(slot, "%s", "stopped by EOS\n");
    }

    SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

    return slot.has_next_token; // continue
}

void server_context_impl::populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
    const size_t n_probs_request = slot.task->params.sampling.n_probs;

    if (post_sampling) {
        const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
        const size_t max_probs = cur_p->size;
        const size_t n_probs = std::min(max_probs, n_probs_request);

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            if (cur_p->data[i].id == result.tok) {
                result.prob = cur_p->data[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < n_probs; i++) {
            // Some samplers do return 0.0 probabilities, others don't.
            // Filter 0.0 probailities, to ensure the behavior is consistent.
            if (cur_p->data[i].p == 0.0) {
                break;
            }

            result.probs.push_back({
                cur_p->data[i].id,
                common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                cur_p->data[i].p
            });
        }
    } else {
        std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
        const size_t max_probs = cur.size();
        const size_t n_probs = std::min(max_probs, n_probs_request);

        // set probability for sampled token
        for (size_t i = 0; i < max_probs; i++) {
            // set probability for sampled token
            if (cur[i].id == result.tok) {
                result.prob = cur[i].p;
                break;
            }
        }

        // set probability for top n_probs tokens
        result.probs.reserve(n_probs);
        for (size_t i = 0; i < n_probs; i++) {
            result.probs.push_back({
                cur[i].id,
                common_token_to_piece(ctx_tgt, cur[i].id, special),
                cur[i].p
            });
        }
    }
}

void server_context_impl::send_error(const server_task & task, const std::string & error, const enum error_type type) {
    send_error(task.id, error, type);
}

void server_context_impl::send_error(const server_slot & slot, const std::string & error, const enum error_type type) {
    send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
}

void server_context_impl::send_error(const int id_task, const std::string & error, const enum error_type type, const int32_t n_prompt_tokens, const int32_t n_ctx) {
    SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

    if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
    }

    auto res = std::make_unique<server_task_result_error>();
    res->id              = id_task;
    res->err_type        = type;
    res->err_msg         = error;
    res->n_prompt_tokens = n_prompt_tokens;
    res->n_ctx           = n_ctx;

    queue_results.send(std::move(res));
}

void server_context_impl::send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin) {
    auto res = std::make_unique<server_task_result_cmpl_partial>();

    res->id    = slot.task->id;
    res->index = slot.task->index;

    if (is_progress) {
        res->is_progress        = true;
        res->progress.total     = slot.task->n_tokens();
        res->progress.cache     = slot.stats.n_prompt_cached;
        res->progress.processed = slot.prompt.tokens.size();
        res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
    }
    if (is_begin) {
        res->is_begin = true;
    } else {
        res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
        res->tokens.assign(1, tkn.tok);
    }

    res->n_decoded             = slot.stats.n_gen;
    res->n_prompt_tokens       = slot.task->n_tokens();
    res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
    res->post_sampling_probs   = slot.task->params.post_sampling_probs;

    res->verbose           = slot.task->params.verbose;
    res->res_type          = slot.task->params.res_type;
    res->oaicompat_model   = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

    // populate res.probs_output
    if (slot.task->params.sampling.n_probs > 0) {
        res->prob_output = tkn; // copy the token probs
    }

    // populate timings if this is final response or timings_per_token is enabled
    if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
        res->stats = slot.stats;
    }

    queue_results.send(std::move(res));
}

void server_context_impl::send_final_response(server_slot & slot) {
    auto res = std::make_unique<server_task_result_cmpl_final>();

    res->id      = slot.task->id;
    res->id_slot = slot.id;

    res->index = slot.task->index;

    // keep copy of last generated text for debugging purposes
    if (slots_debug) {
        slot.debug_generated_text = slot.generated.text;
    }

    // in stream mode, content and tokens are already in last partial chunk
    if (slot.task->params.stream) {
        res->content     = {};
        res->tokens      = llama_tokens{};
    } else {
        res->content     = std::move(slot.generated);
        res->tokens      = std::move(slot.generated_tokens);
    }
    res->stats           = slot.stats;
    res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
    res->response_fields = std::move(slot.task->params.response_fields);

    res->truncated             = slot.truncated;
    res->n_decoded             = slot.stats.n_gen;
    res->n_prompt_tokens       = slot.task->n_tokens();
    res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
    res->n_tokens_cached       = slot.prompt.n_tokens();
    res->has_new_line          = slot.has_new_line;
    res->stopping_word         = slot.stopping_word;
    res->stop                  = slot.stop;
    res->post_sampling_probs   = slot.task->params.post_sampling_probs;

    res->verbose           = slot.task->params.verbose;
    res->stream            = slot.task->params.stream;
    res->include_usage     = slot.task->params.include_usage;
    res->res_type          = slot.task->params.res_type;
    res->oaicompat_model   = slot.task->params.oaicompat_model;
    res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

    // populate res.probs_output
    if (slot.task->params.sampling.n_probs > 0) {
        if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
            const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

            size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
            res->probs_output = std::vector<completion_token_output>(
                    slot.generated_token_probs.begin(),
                    slot.generated_token_probs.end() - safe_offset);
        } else {
            res->probs_output = std::vector<completion_token_output>(
                    slot.generated_token_probs.begin(),
                    slot.generated_token_probs.end());
        }
    }

    res->generation_params = slot.task->params; // copy the parameters

    queue_results.send(std::move(res));
}

//
// Functions to process the task
//

std::vector<server_slot *> server_context_impl::get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
    std::vector<server_slot *> free_slots;
    for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
        free_slots.push_back(get_slot_by_id(id));
    }
    return free_slots;
}

// launch multiple slots for parent + child tasks
bool server_context_impl::launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
    GGML_ASSERT(!parent_slot.is_processing());
    GGML_ASSERT(parent_task.is_parent());
    GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

    int id_parent = parent_task.id;

    SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

    // to be called in case of failure to release all launched slots
    auto release_slots = [this, id_parent]() {
        for (auto & slot : slots) {
            if (slot.is_processing() && (
                    slot.task->id == id_parent ||
                    slot.task->id_parent == id_parent
            )) {
                slot.release();
            }
        }
    };

    // launch all child tasks first
    size_t idx = 0;
    GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
    for (auto * slot : child_slots) {
        // keep the state that the child task is about to overwrite
        if (prompt_cache && slot->prompt_save(*prompt_cache)) {
            prompt_cache->update();
        }

        int id_child = parent_task.child_tasks[idx].id;
        if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
            SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
            release_slots();
            return false;
        }
        idx++;
    }

    // finally, launch the parent task
    if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
        release_slots();
        return false;
    }

    return true;
}

// n_tokens_cur: the number of tokens added to the batch for the current slot
void server_context_impl::create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
    const int id_task = slot.task->id;

    // the checkpoints of the current task, of the last min-step tokens and the oldest one are kept
    // before the last min-step tokens, only the newest checkpoint of every min-step span is kept
    {
        const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;

        int64_t next = n_tokens_new;
        for (auto it = slot.prompt.checkpoints.end(); it != slot.prompt.checkpoints.begin(); ) {
            --it;
            const auto & cur = **it;

            const bool keep =
                cur.id_task == id_task ||
                it == slot.prompt.checkpoints.begin() ||
                cur.n_tokens + params_base.checkpoint_min_step >= n_tokens_new ||
                cur.n_tokens + params_base.checkpoint_min_step <= next;

            if (!keep) {
                SLT_TRC(slot, "erasing context checkpoint too close to a later one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            next = cur.n_tokens;
        }
    }

    while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
        // make room for the new checkpoint, if needed
        const auto & cur = *slot.prompt.checkpoints.front();

        SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

        slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
    }

    // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
    {
        const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
        for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
            if ((*it)->n_tokens == n_tokens_new) {
                SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                it = slot.prompt.checkpoints.erase(it);
            } else {
                ++it;
            }
        }
    }

    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    auto & cur = *ckpt;

    cur.id_task = id_task;

    // [TAG_CHECKPOINTS_FIX_POS_MIN]
    // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
    //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
    cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

    cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    // stash the draft's speculative state with the checkpoint
    common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

    slot.prompt.checkpoints.push_back(std::move(ckpt));

    SLT_TRC(slot,
            "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
            (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
            cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
}

// checkpoints are appended to the slot save file, after the llama state payload
// they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
static constexpr uint32_t SLOT_CKPT_VERSION = 1;

bool server_context_impl::ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
    if (!ifs.read((char *) dst, size)) {
        return false;
    }
    n_read += size;
    return true;
}

void server_context_impl::ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
    ofs.write((const char *) src, size);
    n_written += size;
}


bool server_context_impl::save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
    n_written = 0;
    if (slot.prompt.checkpoints.empty()) {
        return true;
    }
    std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
    if (!ofs) {
        SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
        return false;
    }
    const uint32_t magic   = SLOT_CKPT_MAGIC;
    const uint32_t version = SLOT_CKPT_VERSION;
    const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
    ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
    ckpt_write(ofs, &version, sizeof(version), n_written);
    ckpt_write(ofs, &count,   sizeof(count),   n_written);
    for (const auto & ckpt : slot.prompt.checkpoints) {
        const auto & cur = *ckpt;
        ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
        ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
        ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
        ckpt_write_buf(ofs, cur.data_tgt,  n_written);
        ckpt_write_buf(ofs, cur.data_dft,  n_written);
        ckpt_write_buf(ofs, cur.data_spec, n_written);
    }
    ofs.flush();
    if (!ofs) {
        SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
        return false;
    }
    SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
            count, (float) n_written / 1024 / 1024, filepath.c_str());
    return true;
}

// returns the number of bytes consumed, 0 if there is no usable appendix
size_t server_context_impl::load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
    std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
    const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
    if (!ifs || file_size < offset || !ifs.seekg(offset)) {
        return 0;
    }
    const size_t n_avail = file_size - offset; // bytes after the llama state payload
    size_t n_read = 0;
    uint32_t magic   = 0;
    uint32_t version = 0;
    uint32_t count   = 0;
    if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
        return 0;
    }
    if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
        !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
        SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
        return 0;
    }
    std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
    for (uint32_t i = 0; i < count; ++i) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;
        cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
        if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
            !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
            !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
            !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
        if (cur.data_tgt.empty()) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        checkpoints.push_back(std::move(ckpt));
        if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
            checkpoints.pop_front();
        }
    }
    // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
    if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
        const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        if (!ok) {
            SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
            for (auto & cur : checkpoints) {
                cur->clear_dft();
            }
        }
    }
    slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
    SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
    return n_read;
}

// the live draft state follows the checkpoints: the full draft context and the speculative state
// the llama state payload holds the target context only
static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

// returns false if the draft state could not be written completely
bool server_context_impl::save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
    n_written = 0;
    std::vector<uint8_t> data_dft;
    std::vector<uint8_t> data_spec;
    if (ctx_dft != nullptr) {
        data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
        llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
    }
    common_speculative_get_state(spec.get(), slot.id, data_spec);
    if (data_dft.empty() && data_spec.empty()) {
        return true;
    }
    std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
    if (!ofs) {
        SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
        return false;
    }
    const uint32_t magic   = SLOT_DRAFT_MAGIC;
    const uint32_t version = SLOT_DRAFT_VERSION;
    ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
    ckpt_write(ofs, &version, sizeof(version), n_written);
    ckpt_write_buf(ofs, data_dft,  n_written);
    ckpt_write_buf(ofs, data_spec, n_written);
    ofs.flush();
    if (!ofs) {
        SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
        return false;
    }
    SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
    return true;
}

// returns the number of bytes consumed, 0 if there is no usable draft state
// the draft starts empty unless the file holds a draft state that fits the draft context
size_t server_context_impl::load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
    if (ctx_dft != nullptr) {
        llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
    }
    std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
    const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
    if (!ifs || file_size < offset || !ifs.seekg(offset)) {
        return 0;
    }
    const size_t n_avail = file_size - offset;
    size_t n_read = 0;
    uint32_t magic   = 0;
    uint32_t version = 0;
    if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
        return 0;
    }
    std::vector<uint8_t> data_dft;
    std::vector<uint8_t> data_spec;
    if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
        !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
        !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
        SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
        return 0;
    }
    if (!data_dft.empty()) {
        if (ctx_dft == nullptr ||
            llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
            if (ctx_dft != nullptr) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            }
            SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
            return n_read;
        }
    }
    if (!data_spec.empty()) {
        common_speculative_set_state(spec.get(), slot.id, data_spec);
    }
    SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
    return n_read;
}

// returns false to decline the task, it is offered again after the decode is done
bool server_context_impl::process_single_task(server_task && task, bool is_yielding) {
    // while yielding, an encode / decode is running and only reading the server state is safe
    if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
        SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
        return false;
    }

    switch (task.type) {
        case SERVER_TASK_TYPE_COMPLETION:
            {
                const int id_task = task.id;

                const auto plan = slot_sched.select(get_slot_infos(), task, prompt_cache.get());

                server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                //
                // slot scheduling logic
                //

                if (slot == nullptr) {
                    // if no slot is available, we defer this task for processing later
                    SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                std::vector<server_slot *> child_slots;
                if (task.is_parent()) {
                    // try getting free slots for all child tasks
                    size_t n_child_tasks = task.child_tasks.size();
                    child_slots = get_free_slots(n_child_tasks, slot->id);
                    if (child_slots.size() < n_child_tasks) {
                        SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                }

                // the task is not deferred past this point
                if (plan.update_cache && prompt_cache) {
                    update_prompt_cache(*slot, task);
                }

                const auto donor = find_donor(*slot, task);

                if (task.is_parent()) {
                    if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                        SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                        break; // drop the task
                    }
                } else if (!launch_slot_with_task(*slot, std::move(task))) {
                    SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                    break; // drop the task
                }

                if (donor.id_slot != -1) {
                    const server_slot & slot_donor = *get_slot_by_id(donor.id_slot);

                    SLT_INF(*slot, "waiting for slot %d to process the first %d tokens of the prompt\n", donor.id_slot, donor.n_tokens);
                    SLT_DBG(*slot, "%s", "__TEST_TAG_WAIT_DONOR_SLOT__\n");

                    slot->id_slot_donor  = donor.id_slot;
                    slot->id_task_donor  = slot_donor.task->id;
                    slot->n_tokens_donor = donor.n_tokens;

                    slot->state = SLOT_STATE_WAIT_OTHER;
                }

                cache_idle_slots();
            } break;
        case SERVER_TASK_TYPE_CANCEL:
            {
                // release slot linked with the task id
                for (auto & slot : slots) {
                    if (slot.task && slot.task->id == task.id_target) {
                        slot.release();
                        break;
                    }
                }
            } break;
        case SERVER_TASK_TYPE_CONTROL:
            {
                auto res = std::make_unique<server_task_result_control>();
                res->id = task.id;

                server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                if (slot == nullptr) {
                    SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                            (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                    res->success = false;
                    res->message = "no active completion for this id";
                    queue_results.send(std::move(res));
                    break;
                }

                if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                    // the budget sampler only exists when reasoning control was armed
                    if (!slot->task->params.sampling.reasoning_control) {
                        res->success = false;
                        res->message = "reasoning control not enabled for this completion";
                        queue_results.send(std::move(res));
                        break;
                    }
                    // act on the live slot mid generation, never defer
                    common_sampler_reasoning_budget_force(slot->smpl.get());
                    res->success = true;
                } else {
                    res->success = false;
                    res->message = "unknown control action";
                }

                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_NEXT_RESPONSE:
            {
                // do nothing
            } break;
        case SERVER_TASK_TYPE_METRICS:
            {
                int n_processing_slots = 0;

                for (server_slot & slot : slots) {
                    if (slot.is_processing()) {
                        n_processing_slots++;
                    }
                }
                SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                auto res = std::make_unique<server_task_result_metrics>();
                res->id                  = task.id;
                res->n_processing_slots  = n_processing_slots;
                res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                res->metrics             = metrics;

                if (task.metrics_reset_bucket) {
                    metrics.reset_bucket();
                }
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SLOT_GET:
            {
                json slots_data = json::array();

                int n_idle_slots = 0;

                for (server_slot & slot : slots) {
                    if (!slot.is_processing()) {
                        n_idle_slots++;
                    }

                    slots_data.push_back(slot.to_json(slots_debug == 0));
                }
                SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                auto res = std::make_unique<server_task_result_slots>();
                res->id           = task.id;
                res->slots_data   = std::move(slots_data);
                res->n_idle_slots = n_idle_slots;

                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SLOT_SAVE:
            {
                const int id_slot = task.slot_action.id_slot;
                server_slot * slot = get_slot_by_id(id_slot);
                if (slot == nullptr) {
                    send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                    break;
                }
                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                const int64_t t_start = ggml_time_us();

                std::string filename = task.slot_action.filename;
                std::string filepath = task.slot_action.filepath;

                std::vector<char> packed;
                try {
                    packed = slot->prompt.tokens.serialize();
                } catch (const std::exception & err) {
                    send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                    break;
                }

                GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                const size_t nwrite = llama_state_seq_save_file(
                    ctx_tgt, filepath.c_str(), slot->id,
                    reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                if (nwrite == 0) {
                    send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                    break;
                }

                size_t nwrite_ckpt = 0;
                if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                    send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                    break;
                }

                size_t nwrite_dft = 0;
                if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                    send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                    break;
                }

                const int64_t t_end = ggml_time_us();
                const double t_save_ms = (t_end - t_start) / 1000.0;

                auto res = std::make_unique<server_task_result_slot_save_load>();
                res->id       = task.id;
                res->id_slot  = id_slot;
                res->filename = filename;
                res->is_save  = true;
                res->n_tokens = slot->prompt.tokens.size();
                res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                res->t_ms     = t_save_ms;
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SLOT_RESTORE:
            {
                const int id_slot = task.slot_action.id_slot;
                server_slot * slot = get_slot_by_id(id_slot);
                if (slot == nullptr) {
                    send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                    break;
                }
                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                const int64_t t_start = ggml_time_us();

                std::string filename = task.slot_action.filename;
                std::string filepath = task.slot_action.filepath;

                size_t nread = 0;
                try {
                    size_t n_packed = 0;
                    llama_tokens packed;
                    nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                    if (nread != 0) {
                        packed.resize(std::max<size_t>(1, n_packed));
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                    }
                    if (nread == 0) {
                        throw std::runtime_error("No available space in KV cache or invalid slot save file");
                    }
                    packed.resize(n_packed);

                    server_tokens restored = server_tokens::deserialize(packed);

                    if (restored.size() > (size_t) slot->n_ctx) {
                        throw std::runtime_error("Restored prompt does not fit in the slot context");
                    }

                    if (!restored.validate(ctx_tgt)) {
                        throw std::runtime_error("Invalid tokens in slot save file");
                    }

                    slot->prompt.clear();
                    slot->prompt.tokens = std::move(restored);
                } catch (const std::exception & err) {
                    slot->prompt_clear();
                    send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                    break;
                }

                // nread is the end offset of the llama state payload within the file
                const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                const int64_t t_end = ggml_time_us();
                const double t_restore_ms = (t_end - t_start) / 1000.0;

                auto res = std::make_unique<server_task_result_slot_save_load>();
                res->id       = task.id;
                res->id_slot  = id_slot;
                res->filename = filename;
                res->is_save  = false;
                res->n_tokens = slot->prompt.tokens.size();
                res->n_bytes  = nread + nread_ckpt + nread_dft;
                res->t_ms     = t_restore_ms;
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SLOT_ERASE:
            {
                const int id_slot = task.slot_action.id_slot;
                server_slot * slot = get_slot_by_id(id_slot);
                if (slot == nullptr) {
                    send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                    break;
                }
                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                // Erase token cache
                const size_t n_erased = slot->prompt.tokens.size();

                slot->prompt_clear();

                auto res = std::make_unique<server_task_result_slot_erase>();
                res->id       = task.id;
                res->id_slot  = id_slot;
                res->n_erased = n_erased;
                queue_results.send(std::move(res));
            } break;
    }

    return true;
}


//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* n_ubatch                */ (int) llama_n_ubatch(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}


#include "mtmd-subcontext.h"
#include "mtmd-graph.h"
#include "models/models.h"
#include "mtmd-audio.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cfloat>
#include <cinttypes>
#include <climits>
#include <limits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

// ggml_backend_cpu_set_n_threads(backend_cpu, n_threads);
static void mtmd_backend_cpu_set_n_threads(ggml_backend_t backend_cpu, int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend_cpu);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg) {
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(backend_cpu, n_threads);
        }
    }
}

static std::shared_ptr<ggml_threadpool> mtmd_threadpool_init(int n_threads) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg || n_threads < 2) {
        return nullptr;
    }
    auto * new_fn  = (decltype(ggml_threadpool_new) *)  ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    auto * free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
    if (!new_fn || !free_fn) {
        return nullptr;
    }
    ggml_threadpool_params tpp = ggml_threadpool_params_default(n_threads);
    tpp.poll = 0; // the pool is idle most of the time, don't take CPU away from the text model
    ggml_threadpool_t threadpool = new_fn(&tpp);
    if (!threadpool) {
        throw std::runtime_error("failed to create threadpool");
    }
    return std::shared_ptr<ggml_threadpool>(threadpool, free_fn);
}

ggml_backend_dev_t mtmd_select_device(bool use_gpu, ggml_backend_dev_t device) {
    if (!use_gpu) {
        return nullptr;
    }
    if (device != nullptr) {
        return device;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

mtmd_backends::mtmd_backends(ggml_backend_dev_t device, int n_threads, int max_nodes,
                             ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data) {
    threadpool = mtmd_threadpool_init(n_threads);

    backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) {
        throw std::runtime_error("failed to initialize CPU backend");
    }
    if (threadpool) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, threadpool.get());
        }
    }
    if (device != nullptr) {
        backend = ggml_backend_dev_init(device, nullptr);
        if (!backend) {
            ggml_backend_free(backend_cpu);
            throw std::runtime_error(mtmd_format("%s: failed to initialize \"%s\" backend\n",
                                                   __func__, ggml_backend_dev_name(device)));
        }
    }

    if (backend) {
        LOG_INF("%s: using %s backend\n", __func__, ggml_backend_name(backend));
        ptrs.push_back(backend);
        bufts.push_back(ggml_backend_get_default_buffer_type(backend));
    } else {
        backend = backend_cpu;
        LOG_INF("%s: using CPU backend\n", __func__);
    }

    ptrs.push_back(backend_cpu);
    bufts.push_back(ggml_backend_get_default_buffer_type(backend_cpu));

    sched.reset(ggml_backend_sched_new(ptrs.data(), bufts.data(), ptrs.size(), max_nodes, false, true));
    ggml_backend_sched_set_realloc_callback(sched.get(), [](ggml_backend_sched_t, ggml_cgraph *, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
        if (!backend_ids_changed && !graph_size_changed) {
            static_cast<mtmd_backends *>(user_data)->n_reallocs_unexpected++;
        }
    }, this);
    if (cb_eval != nullptr) {
        ggml_backend_sched_set_eval_callback(sched.get(), cb_eval, cb_eval_user_data);
    }
}

// hash of the op, type and shape of every node and its sources
// TODO: this is a stopgap: no single input is the worst case of every node (e.g. wide vs tall images),
//       so a graph with the same node count can need another layout than the last one
//       remove it once gallocr keeps the per-node max size over several reserved graphs of the same topology,
//       then the warmup can reserve a few extreme shapes (see also the n_seqs > 1 TODO in llama_context::sched_reserve)
static uint64_t mtmd_graph_signature(ggml_cgraph * gf) {
    uint64_t sig = 0xcbf29ce484222325ull; // FNV-1a
    auto mix = [&sig](uint64_t v) {
        sig = (sig ^ v) * 1099511628211ull;
    };
    auto mix_tensor = [&mix](const ggml_tensor * t) {
        mix((uint64_t) t->op);
        mix((uint64_t) t->type);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            mix((uint64_t) t->ne[i]);
        }
    };
    const int n_nodes = ggml_graph_n_nodes(gf);
    mix((uint64_t) n_nodes);
    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        mix_tensor(node);
        for (int j = 0; j < GGML_MAX_SRC && node->src[j]; j++) {
            mix_tensor(node->src[j]);
        }
    }
    return sig;
}

ggml_cgraph * mtmd_backends::alloc_graph(const std::function<ggml_cgraph * ()> & build) {
    ggml_cgraph * gf = build();
    const uint64_t sig = mtmd_graph_signature(gf);
    if (sig != last_graph_sig) {
        if (!ggml_backend_sched_reserve(sched.get(), gf)) {
            return nullptr;
        }
        last_graph_sig = sig;
        gf = build();
    }
    return ggml_backend_sched_alloc_graph(sched.get(), gf) ? gf : nullptr;
}

mtmd_backends::~mtmd_backends() {
    // before the backends it uses
    output_buf.reset();
    sched.reset();
    ggml_backend_free(backend);
    if (backend != backend_cpu) {
        ggml_backend_free(backend_cpu);
    }
}

void mtmd_backends::reserve_output() {
    if (!output_size || output_buf || backend == backend_cpu) {
        return;
    }
    const auto buft = bufts.front();
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    if (output_size > SIZE_MAX - (alignment - 1) || GGML_PAD(output_size, alignment) > ggml_backend_buft_get_max_size(buft)) {
        LOG_WRN("%s: output buffer too large, using host memory\n", __func__);
        return;
    }
    output_size = GGML_PAD(output_size, alignment);
    output_buf = ggml_backend_buffer_ptr(ggml_backend_buft_alloc_buffer(buft, output_size));
    if (output_buf) {
        LOG_INF("%s: %10s output buffer size = %8.2f MiB\n", __func__, ggml_backend_buft_name(buft), output_size / 1024.0 / 1024.0);
    } else {
        LOG_WRN("%s: failed to reserve output buffer, using host memory\n", __func__);
    }
}

std::map<ggml_backend_dev_t, size_t> mtmd_backends::get_mem_compute() const {
    std::map<ggml_backend_dev_t, size_t> res;
    for (ggml_backend_t b : ptrs) {
        res[ggml_backend_get_device(b)] += ggml_backend_sched_get_buffer_size(sched.get(), b);
    }
    return res;
}

mtmd_subcontext::mtmd_subcontext(const mtmd_model & model, mtmd_backends & backends, const mtmd_subctx_params & params) :
        model(model),
        backends(backends),
        max_nodes(model.max_nodes),
        flash_attn_type(params.flash_attn_type) {
    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_AUTO && !model.flash_attn_auto) {
        flash_attn_type = MTMD_FLASH_ATTN_TYPE_DISABLED;
    }

    debug_output_embeddings = std::getenv("MTMD_DEBUG_EMBEDDINGS") != nullptr;

    buf_compute_meta.resize(max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false));

    auto batch = get_dummy_batch();
    if (model.modality != MTMD_MODALITY_GEN_AUDIO) {
        // check batching support
        support_batch = mtmd_get_graph_builder(this, batch)->support_batch();
    }
    if (params.warmup) {
        warmup(batch);
    }
}

mtmd_image_f32_batch mtmd_subcontext::get_dummy_batch() const {
    // create a fake batch
    const auto & hparams = model.hparams;
    mtmd_image_f32_batch batch;
    mtmd_image_f32 img;
    if (model.modality == MTMD_MODALITY_VISION) {
        mtmd_image_size size = {hparams.warmup_image_size, hparams.warmup_image_size};
        img.set_size(size, false, false);
        LOG_INF("%s: warmup with image size = %d x %d\n", __func__, size.width, size.height);
    } else if (model.modality == MTMD_MODALITY_GEN_AUDIO) {
        // TODO: improve this, move to per-model impl
        const int n_embd = model.n_mmproj_embd();
        img.set_size({n_embd, 1}, false, true);
        LOG_INF("%s: warmup with one gen-audio step\n", __func__);
    } else {
        // GEMMA4UA uses n_mel_bins as a raw-waveform frame size (640), not a mel-bin count,
        // so the [1, 256] bound only applies to FFT-based models.
        const bool fft_based = true;
        if (hparams.n_mel_bins <= 0 || (fft_based && hparams.n_mel_bins > 256)) {
            throw std::runtime_error(mtmd_format("%s: invalid n_mel_bins (%d), must be in [1, 256]\n", __func__, hparams.n_mel_bins));
        }
        img.set_size({hparams.warmup_audio_size, hparams.n_mel_bins}, false, false);
        LOG_INF("%s: warmup with audio size = %d\n", __func__, hparams.warmup_audio_size);
    }
    batch.entries.push_back(img);
    return batch;
}

void mtmd_subcontext::warmup(const mtmd_image_f32_batch & batch) {
    support_info_graph info;

    if (flash_attn_type == MTMD_FLASH_ATTN_TYPE_AUTO) {
        // try to enable flash attention to see if it's supported
        flash_attn_type = MTMD_FLASH_ATTN_TYPE_ENABLED;
        info = reserve_compute_meta(batch);
        if (!info.fattn && !info.fattn_op.empty()) {
            LOG_WRN("%s: *****************************************************************\n", __func__);
            LOG_WRN("%s: WARNING: flash attention not supported by %s, memory usage will increase\n", __func__, ggml_backend_name(backends.backend));
            LOG_WRN("%s: op params: \n", __func__);
            static const char * names[] = { " dst", "src0", "src1", "src2" };
            for (size_t i = 0; i < info.fattn_op.size(); i++) {
                const auto & t = info.fattn_op[i];
                LOG_WRN("%s:   %s: type = %s, ne = [%" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "], nb = [%zu %zu %zu %zu]\n", __func__,
                        names[i], ggml_type_name(t.type),
                        t.ne[0], t.ne[1], t.ne[2], t.ne[3],
                        t.nb[0], t.nb[1], t.nb[2], t.nb[3]);
            }
            LOG_WRN("%s: please report this on github as an issue\n", __func__);
            LOG_WRN("%s: *****************************************************************\n", __func__);
            flash_attn_type = MTMD_FLASH_ATTN_TYPE_DISABLED;
            info = reserve_compute_meta(batch);
        }
    } else {
        info = reserve_compute_meta(batch);
        if (!info.fattn && flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) {
            LOG_WRN("%s: flash attention is not supported by the current backend; falling back to CPU (performance will be degraded)\n", __func__);
        }
    }

    warmup_steps();

    is_allocated = true; // mark buffers as allocated

    LOG_INF("%s: flash attention is %s\n", __func__,
        (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) ? "enabled" : "disabled");

    // print ops that are not supported by the GPU backend (if there is one)
    if (backends.backend != backends.backend_cpu) {
        std::vector<support_info_op> unsupported_ops;
        for (const auto & op : info.ops) {
            if (!op.is_accel) {
                unsupported_ops.push_back(op);
            }
        }
        if (!unsupported_ops.empty()) {
            LOG_WRN("%s: *****************************************************************\n", __func__);
            LOG_WRN("%s: WARNING: the mmproj graph uses unsupported operators by the backend\n", __func__);
            LOG_WRN("%s:          the performance will be suboptimal                      \n", __func__);
            LOG_WRN("%s:          list of unsupported ops (backend=%s):\n", __func__, ggml_backend_name(backends.backend));
            for (const auto & op : unsupported_ops) {
                LOG_WRN("%s: %16s: type = %s, ne = [%" PRId64 " %" PRId64 " %" PRId64 " %" PRId64 "]\n", __func__,
                        ggml_op_name(op.op),
                        ggml_type_name(op.type),
                        op.ne[0], op.ne[1], op.ne[2], op.ne[3]);
            }
            LOG_WRN("%s: flash attention is %s\n", __func__,
                (flash_attn_type == MTMD_FLASH_ATTN_TYPE_ENABLED) ? "enabled" : "disabled");
            LOG_WRN("%s: please report this on github as an issue\n", __func__);
            LOG_WRN("%s: ref: https://github.com/ggml-org/llama.cpp/pull/16837#issuecomment-3461676118\n", __func__);
            LOG_WRN("%s: *****************************************************************\n", __func__);
        }
    }
}

void mtmd_subcontext::reserve_step(const mtmd_image_f32_batch & imgs, const mtmd_subctx_encode_params & params) {
    ggml_backend_sched_reserve(backends.sched.get(), mtmd_get_graph_builder(this, imgs, &params)->build());
    backends.last_graph_sig = 0;
}

void mtmd_subcontext::warmup_steps() {
    // the graphs only read the sizes of the inputs, so they can be zeros
    auto make_batch = [](int nx, int ny) {
        mtmd_image_f32 img;
        img.set_size({nx, ny}, false, true);
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(img));
        return batch;
    };
    const auto batch1 = make_batch(1, 1);

    switch (model.proj_type) {
        default:
            break;
    }
}

mtmd_subcontext::support_info_graph mtmd_subcontext::reserve_compute_meta(const mtmd_image_f32_batch & batch) {
    ggml_cgraph * gf = mtmd_get_graph_builder(this, batch)->build();
    if (model.modality != MTMD_MODALITY_GEN_AUDIO && backends.backend != backends.backend_cpu && !backends.output_buf) {
        const auto * out = ggml_graph_node(gf, -1);
        if (out->type == GGML_TYPE_F32 && ggml_is_contiguous(out)) {
            backends.output_size = std::max(backends.output_size, ggml_backend_buft_get_alloc_size(backends.bufts.front(), out));
        }
    }
    ggml_backend_sched_reserve(backends.sched.get(), gf);
    backends.last_graph_sig = 0;

    const int n_splits = ggml_backend_sched_get_n_splits(backends.sched.get());
    const int n_nodes  = ggml_graph_n_nodes(gf);

    LOG_INF("%s: graph splits = %d, nodes = %d\n", __func__,  n_splits, n_nodes);

    support_info_graph res {
        /*.fattn    = */ true,
        /*.fattn_op = */ {},
        /*.ops      = */ {},
    };

    // check op support
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        res.ops.push_back({node->op, node->type, {node->ne[0], node->ne[1], node->ne[2], node->ne[3]}, true});
        if (!ggml_backend_supports_op(backends.backend, node)) {
            res.ops.back().is_accel = false;
            if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                res.fattn = false;
                res.fattn_op.clear();
                for (const ggml_tensor * t : { node, node->src[0], node->src[1], node->src[2] }) {
                    res.fattn_op.push_back({t->type, {t->ne[0], t->ne[1], t->ne[2], t->ne[3]}, {t->nb[0], t->nb[1], t->nb[2], t->nb[3]}});
                }
            }
        }
    }

    return res;
}

// the log-mel graph always has this many frames, so its compute buffer does not depend on the audio length
static const int64_t MTMD_LOG_MEL_N_FRAMES = 2048;

struct mtmd_log_mel_graph {
    ggml_context_ptr ctx;
    ggml_cgraph * gf          = nullptr;
    ggml_tensor * inp_samples = nullptr;
    ggml_tensor * inp_dft     = nullptr;
    ggml_tensor * inp_filters = nullptr;
    ggml_tensor * out         = nullptr; // [MTMD_LOG_MEL_N_FRAMES, n_mel]
};

static mtmd_log_mel_graph mtmd_log_mel_build(const mtmd_audio_mel_config & config) {
    const int64_t n_fft_bins = config.n_fft_bins;
    const int64_t frame_size = (n_fft_bins - 1) * 2;
    const int64_t n_mel      = config.n_mel;
    const int64_t n_frames   = MTMD_LOG_MEL_N_FRAMES;

    mtmd_log_mel_graph g;
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    g.ctx.reset(ggml_init(params));
    ggml_context * ctx0 = g.ctx.get();

    g.inp_samples = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, (n_frames - 1) * config.hop_length + frame_size);
    g.inp_dft     = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, frame_size, 2 * n_fft_bins);
    g.inp_filters = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_fft_bins, n_mel);
    ggml_set_input(g.inp_samples);
    ggml_set_input(g.inp_dft);
    ggml_set_input(g.inp_filters);

    ggml_tensor * cur = ggml_cont(ctx0, ggml_view_2d(ctx0, g.inp_samples, frame_size, n_frames, config.hop_length * ggml_element_size(g.inp_samples), 0));
    cur = ggml_mul_mat(ctx0, g.inp_dft, cur); // [2 * n_fft_bins, n_frames]
    ggml_prec_set_src(cur, GGML_PREC_F32, 1);

    cur = ggml_sqr(ctx0, cur);
    cur = ggml_add(ctx0,
            ggml_view_2d(ctx0, cur, n_fft_bins, n_frames, cur->nb[1], 0),
            ggml_view_2d(ctx0, cur, n_fft_bins, n_frames, cur->nb[1], n_fft_bins * ggml_element_size(cur)));
    if (config.use_magnitude) {
        cur = ggml_sqrt(ctx0, cur);
    }

    cur = ggml_mul_mat(ctx0, cur, g.inp_filters); // [n_frames, n_mel]
    ggml_prec_set_src(cur, GGML_PREC_F32, 1);
    cur = config.mel_floor_add
        ? ggml_scale_bias(ctx0, cur, 1.0f, config.mel_floor)
        : ggml_clamp(ctx0, cur, config.mel_floor, FLT_MAX);
    cur = ggml_log(ctx0, cur);
    if (!config.use_natural_log) {
        cur = ggml_scale(ctx0, cur, 1.0f / logf(10.0f));
    }
    ggml_set_output(cur);
    g.out = cur;

    g.gf = ggml_new_graph(ctx0);
    ggml_build_forward_expand(g.gf, cur);
    return g;
}

void mtmd_audio_log_mel_reserve(const mtmd_audio_mel_config & config) {
    GGML_ASSERT(config.sched != nullptr && config.n_fft_bins > 0 && config.n_mel > 0 && config.hop_length > 0);
    auto g = mtmd_log_mel_build(config);
    ggml_backend_sched_reserve(config.sched, g.gf);
}

bool mtmd_audio_log_mel(const mtmd_audio_mel_config & config, const float * samples, const float * window, int64_t n_frames, float * out) {
    ggml_backend_sched_t sched = config.sched;
    ggml_backend_t backend_cpu = ggml_backend_sched_get_backend(sched, ggml_backend_sched_get_n_backends(sched) - 1);
    mtmd_backend_cpu_set_n_threads(backend_cpu, std::max(1, config.n_threads));

    const auto &  cache      = *config.cache;
    const auto &  filters    = cache.filters.data;
    const int64_t n_fft_bins = config.n_fft_bins;
    const int64_t frame_size = (n_fft_bins - 1) * 2;
    const int64_t n_mel      = config.n_mel;
    GGML_ASSERT(filters.size() == (size_t) (n_mel * n_fft_bins));
    GGML_ASSERT(cache.cos_vals.size() == (size_t) frame_size && cache.sin_vals.size() == (size_t) frame_size);

    // DFT matrix with the window folded in, the first n_fft_bins rows give the real part
    std::vector<float> dft((size_t) 2 * n_fft_bins * frame_size);
    for (int64_t k = 0; k < n_fft_bins; k++) {
        for (int64_t j = 0; j < frame_size; j++) {
            const int64_t q = (j * k) % frame_size;
            dft[k * frame_size + j]                = window[j] * cache.cos_vals[q];
            dft[(k + n_fft_bins) * frame_size + j] = window[j] * cache.sin_vals[q];
        }
    }

    // the graph is small, plan its layout every time: the last graph on the shared scheduler can have the same size
    // the reserve splits the graph in place, so the graph to allocate is built again
    if (!ggml_backend_sched_reserve(sched, mtmd_log_mel_build(config).gf)) {
        LOG_ERR("%s: failed to reserve compute graph\n", __func__);
        return false;
    }
    auto g = mtmd_log_mel_build(config);
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
        LOG_ERR("%s: failed to allocate compute graph\n", __func__);
        return false;
    }

    // the last block is zero-padded, only its first n_cur frames are read back
    std::vector<float> block(ggml_nelements(g.inp_samples));
    for (int64_t off = 0; off < n_frames; off += MTMD_LOG_MEL_N_FRAMES) {
        const int64_t n_cur     = std::min(MTMD_LOG_MEL_N_FRAMES, n_frames - off);
        const size_t  n_samples = (size_t) ((n_cur - 1) * config.hop_length + frame_size);
        std::fill(block.begin(), block.end(), 0.0f);
        std::copy(samples + off * config.hop_length, samples + off * config.hop_length + n_samples, block.begin());
        ggml_backend_tensor_set(g.inp_samples, block.data(), 0, ggml_nbytes(g.inp_samples));
        // the input buffers may be reused by later nodes, so set all the inputs for each block
        ggml_backend_tensor_set(g.inp_dft,     dft.data(),     0, ggml_nbytes(g.inp_dft));
        ggml_backend_tensor_set(g.inp_filters, filters.data(), 0, ggml_nbytes(g.inp_filters));

        auto status = ggml_backend_sched_graph_compute(sched, g.gf);
        if (status != GGML_STATUS_SUCCESS) {
            LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
            return false;
        }

        for (int64_t j = 0; j < n_mel; j++) {
            ggml_backend_tensor_get(g.out, out + j * n_frames + off, j * g.out->nb[1], n_cur * ggml_element_size(g.out));
        }
    }

    return true;
}

bool mtmd_subcontext::encode_image(int n_threads, const mtmd_image_f32 * img, std::vector<float> & out_vec) {
    mtmd_image_f32_batch imgs;
    imgs.is_audio = model.modality == MTMD_MODALITY_AUDIO;
    mtmd_image_f32 img_copy = *img;
    imgs.entries.push_back(std::move(img_copy));

    return encode_batch(n_threads, &imgs, out_vec);
}

bool mtmd_output::store(mtmd_backends & backends, ggml_tensor * src) {
    auto * buft = ggml_backend_buffer_get_type(src->buffer);
    if (!backends.output_buf || buft != backends.bufts.front() || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src)) {
        return false;
    }

    // reset only after all batches have released their output
    auto & alloc = backends.output_alloc;
    if (backends.output_buf.use_count() == 1) {
        ggml_backend_buffer_reset(backends.output_buf.get());
        alloc = ggml_tallocr_new(backends.output_buf.get());
    }
    if (!ctx) {
        ctx.reset(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    } else {
        ggml_reset(ctx.get());
    }
    auto * dst = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, src->ne[0], ggml_nrows(src));
    const size_t size = ggml_backend_buft_get_alloc_size(buft, dst);
    const size_t capacity = ggml_backend_buffer_get_size(alloc.buffer);
    // fall back to host memory instead of growing the buffer
    if (alloc.offset > capacity || size > backends.output_size || GGML_PAD(size, alloc.alignment) > capacity - alloc.offset ||
            ggml_tallocr_alloc(&alloc, dst) != GGML_STATUS_SUCCESS) {
        return false;
    }
    if (!ggml_is_matrix(src)) {
        src = ggml_reshape_2d(ctx.get(), src, dst->ne[0], dst->ne[1]);
        if (ggml_backend_view_init(src) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    ggml_backend_tensor_copy(src, dst);
    buf = backends.output_buf;
    tensor = dst;
    host.clear();
    return true;
}

float * mtmd_output::data() {
    if (tensor && host.empty()) {
        host.resize(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, host.data(), 0, ggml_nbytes(tensor));
    }
    return host.data();
}

bool mtmd_subcontext::encode_batch(int n_threads, const mtmd_image_f32_batch * imgs_c_ptr, std::vector<float> & out_batch_embd, mtmd_output * output) {
    mtmd_subctx_encode_params params;
    params.imgs = imgs_c_ptr;
    params.n_threads = n_threads;
    params.out_embd = &out_batch_embd;

    params.output = output;
    return encode(&params);
}

// persisted state slots of the gen-audio decoders and the streaming audio encoders
static std::vector<c2w_state_slot> list_gen_state_slots(const mtmd_hparams & hparams, const mtmd_model & model) {
    switch (model.proj_type) {
        default:                           return {};
    }
}

// state slots of the streaming audio encoders
static std::vector<c2w_state_slot> list_enc_state_slots(const mtmd_hparams & hparams, const mtmd_model & model) {
    switch (model.proj_type) {
        default:                     return {};
    }
}

// state_out can have another shape than its slot, only the byte size must match
static void copy_gen_state_out(ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_nbytes(src) == ggml_nbytes(dst));
    if (src->type == dst->type && ggml_are_same_shape(src, dst) && ggml_is_contiguous(src)) {
        ggml_backend_tensor_copy(src, dst);
        return;
    }
    std::vector<uint8_t> tmp(ggml_nbytes(src));
    ggml_backend_tensor_get(src, tmp.data(), 0, tmp.size());
    ggml_backend_tensor_set(dst, tmp.data(), 0, tmp.size());
}

mtmd_subctx_gen_state * mtmd_subcontext::gen_state_init(uint32_t seed) {
    auto st = std::make_unique<mtmd_subctx_gen_state>();
    st->rng.seed(seed == UINT32_MAX ? std::random_device{}() : seed);

    const auto slots = list_gen_state_slots(model.hparams, model);
    if (slots.empty()) {
        return st.release();
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * slots.size(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    st->ctx_data.reset(ggml_init(params));
    for (const auto & slot : slots) {
        ggml_tensor * t = ggml_new_tensor_2d(st->ctx_data.get(), GGML_TYPE_F32, slot.ne0, slot.ne1);
        ggml_format_name(t, "gen_state_%s", slot.name.c_str());
        st->slots.push_back(t);
    }
    st->buf.reset(ggml_backend_alloc_ctx_tensors(st->ctx_data.get(), backends.backend));
    if (!st->buf) {
        LOG_ERR("%s: failed to allocate the gen state\n", __func__);
        return nullptr;
    }
    // a zero state is the cold start
    ggml_backend_buffer_clear(st->buf.get(), 0);

    return st.release();
}

bool mtmd_subcontext::encode_audio_pieces(mtmd_subctx_encode_params * params, int64_t max_frames) {
    GGML_ASSERT(params->imgs->entries.size() == 1 && params->out_embd != nullptr);
    const mtmd_image_f32 & clip = params->imgs->entries[0];
    const auto &  buf      = clip.get_ro_buf();
    const int64_t n_frames = clip.nx();
    const int64_t n_mel    = clip.ny();
    const int64_t n_embd   = model.n_mmproj_embd();
    GGML_ASSERT((int64_t) buf.size() == n_frames * n_mel);

    auto & out = *params->out_embd;
    if (params->output) {
        out.resize(params->output->n_elements);
    }
    GGML_ASSERT(out.size() == (size_t) n_embd * model.n_output_tokens(&clip));

    // without a stream, a zero state encodes the clip from its start
    std::unique_ptr<mtmd_subctx_enc_state> own;
    mtmd_subctx_enc_state * st = params->enc_state;
    if (st == nullptr) {
        own.reset(enc_state_init(0));
        if (!own) {
            return false;
        }
        st = own.get();
    }

    size_t n_out = 0;
    for (int64_t off = 0; off < n_frames; off += max_frames) {
        const int64_t n_cur = std::min<int64_t>(max_frames, n_frames - off);

        std::vector<float> data((size_t) n_cur * n_mel);
        for (int64_t r = 0; r < n_mel; r++) {
            std::copy_n(buf.data() + r * n_frames + off, n_cur, data.data() + r * n_cur);
        }
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.emplace_back();
        batch.entries[0].set_size({(int) n_cur, (int) n_mel}, false, true);
        batch.entries[0].cpy_buf(data);

        std::vector<float> embd((size_t) n_embd * model.n_output_tokens(&batch.entries[0]));
        mtmd_subctx_encode_params pp = *params;
        pp.imgs      = &batch;
        pp.out_embd  = &embd;
        pp.output    = nullptr;
        pp.enc_state = st;
        if (!encode(&pp)) {
            return false;
        }
        GGML_ASSERT(n_out + embd.size() <= out.size());
        std::copy(embd.begin(), embd.end(), out.begin() + n_out);
        n_out += embd.size();
    }
    GGML_ASSERT(n_out == out.size());
    return true;
}

mtmd_subctx_enc_state * mtmd_subcontext::enc_state_init(int32_t n_frames_max) {
    const auto & hparams = model.hparams;
    LOG_ERR("%s: the encoder does not support streaming input\n", __func__);
    return nullptr;
    if (n_frames_max <= 0) {
        LOG_ERR("%s: invalid n_frames_max %d\n", __func__, n_frames_max);
        return nullptr;
    }

    const int n_layer   = hparams.n_layer;
    const int d_head    = hparams.n_embd_head > 0 ? hparams.n_embd_head : hparams.n_embd / hparams.n_head;
    const int n_embd_kv = hparams.n_head_kv * d_head;

    auto st = std::make_unique<mtmd_subctx_enc_state>();
    st->n_ctx = hparams.attn_window_size + n_frames_max;
    st->slot_pos.assign(st->n_ctx, -1);

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 2 * n_layer,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    st->ctx_data.reset(ggml_init(params));
    for (int il = 0; il < n_layer; il++) {
        ggml_tensor * k = ggml_new_tensor_2d(st->ctx_data.get(), GGML_TYPE_F16, n_embd_kv, st->n_ctx);
        ggml_tensor * v = ggml_new_tensor_2d(st->ctx_data.get(), GGML_TYPE_F16, n_embd_kv, st->n_ctx);
        ggml_format_name(k, "enc_state_k_%d", il);
        ggml_format_name(v, "enc_state_v_%d", il);
        st->k.push_back(k);
        st->v.push_back(v);
    }
    st->buf.reset(ggml_backend_alloc_ctx_tensors(st->ctx_data.get(), backends.backend));
    if (!st->buf) {
        LOG_ERR("%s: failed to allocate the encoder state\n", __func__);
        return nullptr;
    }
    // empty slots are masked out, but they must not hold NaN
    ggml_backend_buffer_clear(st->buf.get(), 0);

    LOG_INF("%s: encoder state: %d slots, %.2f MiB\n", __func__, st->n_ctx, ggml_backend_buffer_get_size(st->buf.get()) / 1024.0 / 1024.0);

    return st.release();
}

bool mtmd_subcontext::encode_kokoro(mtmd_subctx_encode_params * params) {
    const int n_embd  = model.n_mmproj_embd();
    const int n_style = mtmd_graph_kokoro::n_style;
    if (params->gen_process != MTMD_SUBCTX_GEN_PROCESS_GEN_WAV || !params->codes || !params->feats || !params->gen_state || !params->out_audio) {
        LOG_ERR("%s: kokoro takes the phoneme tokens and their backbone states\n", __func__);
        return false;
    }
    const auto & tokens = *params->codes;
    const auto & feats  = *params->feats;
    const int n_tok = (int) tokens.size();
    if (n_tok < 2 || feats.size() != (size_t) 2 * n_style + (size_t) n_tok * n_embd) {
        LOG_ERR("%s: expected a voice row of %d values, then %d values for each of the %d tokens\n", __func__, 2 * n_style, n_embd, n_tok);
        return false;
    }
    if (n_tok > mtmd_graph_kokoro::n_tok_max) {
        LOG_ERR("%s: %d tokens, at most %d are allowed, split the text\n", __func__, n_tok, mtmd_graph_kokoro::n_tok_max);
        return false;
    }
    const int64_t n_vocab = model.cbx_tensors.at("a.gen.text.embedding.weight")->ne[1];
    for (int32_t t : tokens) {
        if (t < 0 || t >= n_vocab) {
            LOG_ERR("%s: phoneme token out of range (%d, vocabulary size %lld)\n", __func__, t, (long long) n_vocab);
            return false;
        }
    }
    const std::vector<float> style_dec(feats.begin(), feats.begin() + n_style);
    const std::vector<float> style_pred(feats.begin() + n_style, feats.begin() + 2 * n_style);
    const float * bert = feats.data() + 2 * n_style;

    auto run = [&](mtmd_subctx_kokoro_io & io) {
        mtmd_subctx_encode_params p = *params;
        p.kokoro    = &io;
        p.out_audio = nullptr;
        return encode(&p);
    };

    std::vector<float> text_cnn;
    {
        mtmd_subctx_kokoro_io io;
        io.stage  = mtmd_graph_kokoro::STAGE_TEXT;
        io.n_tok  = n_tok;
        io.tokens = &tokens;
        io.out0   = &text_cnn;
        if (!run(io)) {
            return false;
        }
    }

    std::vector<float> shared, asr;
    const int n_frames = mtmd_graph_kokoro::prosody(model, bert, n_embd, text_cnn.data(), n_tok, style_pred.data(), params->speed, shared, asr);
    if (n_frames > mtmd_graph_kokoro::n_frames_max) {
        LOG_ERR("%s: the utterance has %d frames, at most %d are allowed, split the text or raise the speed\n", __func__, n_frames, mtmd_graph_kokoro::n_frames_max);
        return false;
    }

    std::vector<float> f0, en;
    {
        mtmd_subctx_kokoro_io io;
        io.stage    = mtmd_graph_kokoro::STAGE_F0N;
        io.n_frames = n_frames;
        io.x        = &shared;
        io.style    = &style_pred;
        io.out0     = &f0;
        io.out1     = &en;
        if (!run(io)) {
            return false;
        }
    }

    std::vector<float> har, spec;
    {
        mtmd_subctx_kokoro_io io;
        io.stage    = mtmd_graph_kokoro::STAGE_DEC;
        io.n_frames = n_frames;
        io.n_har    = mtmd_graph_kokoro::har_source(model, f0, params->gen_state->rng, har);
        io.x        = &asr;
        io.style    = &style_dec;
        io.f0       = &f0;
        io.en       = &en;
        io.har      = &har;
        io.out0     = &spec;
        if (!run(io)) {
            return false;
        }
    }
    mtmd_graph_kokoro::istft(spec, *params->out_audio);
    return true;
}

// max number of input values (codes or feats) of one GEN_WAV graph, 0 = no bound
static size_t gen_wav_piece_size(const mtmd_model & model) {
    switch (model.proj_type) {
        default:                           return 0;
    }
}

// the decoder is streaming, so the gen state carries over between the pieces
bool mtmd_subcontext::encode_gen_wav_pieces(mtmd_subctx_encode_params * params, size_t n_piece) {
    const size_t n_in = params->feats ? params->feats->size() : params->codes->size();
    std::vector<float> audio;
    std::vector<float> feats;
    for (size_t off = 0; off < n_in; off += n_piece) {
        const size_t n = std::min(n_piece, n_in - off);
        std::vector<float>   in_feats;
        std::vector<int32_t> in_codes;
        std::vector<float>   out_audio;
        std::vector<float>   out_feats;
        mtmd_subctx_encode_params p = *params;
        if (params->feats) {
            in_feats.assign(params->feats->begin() + off, params->feats->begin() + off + n);
            p.feats = &in_feats;
        } else {
            in_codes.assign(params->codes->begin() + off, params->codes->begin() + off + n);
            p.codes = &in_codes;
        }
        p.out_audio = params->out_audio ? &out_audio : nullptr;
        p.out_feats = params->out_feats ? &out_feats : nullptr;
        if (!encode(&p)) {
            return false;
        }
        audio.insert(audio.end(), out_audio.begin(), out_audio.end());
        feats.insert(feats.end(), out_feats.begin(), out_feats.end());
    }
    if (params->out_audio) {
        *params->out_audio = std::move(audio);
    }
    if (params->out_feats) {
        *params->out_feats = std::move(feats);
    }
    return true;
}

bool mtmd_subcontext::encode(mtmd_subctx_encode_params * params) {
    const mtmd_image_f32_batch & imgs = *params->imgs;
    int n_batch_cur = imgs.entries.size();

    // [QWEN_VIDEO] for video models, the batch dimension is used as temporal dimension for merged frames
    if (!support_batch && n_batch_cur > model.n_temporal_merge()) {
        LOG_ERR("%s: batch size %d exceeds maximum supported batch/temporal-merge size %d\n", __func__, n_batch_cur, model.n_temporal_merge());
        return false;
    }

    // if buffers are not allocated, we need to do a warmup run to allocate them
    if (!is_allocated) {
        warmup(*params->imgs);
        backends.reserve_output();
    }


    if (params->gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV) {
        const size_t n_piece = gen_wav_piece_size(model);
        const size_t n_in    = params->feats ? params->feats->size() : params->codes ? params->codes->size() : 0;
        if (n_piece > 0 && n_in > n_piece) {
            return encode_gen_wav_pieces(params, n_piece);
        }
    }

    const bool needs_gen_state = params->gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_CODE ||
                                 params->gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV ||
                                 params->gen_process == MTMD_SUBCTX_GEN_PROCESS_TTS;
    if (needs_gen_state && params->gen_state == nullptr) {
        LOG_ERR("%s: audio gen requires a gen state\n", __func__);
        return false;
    }

    // build the inference graph
    // the last node is the embedding tensor, code2wav has no out_embd
    // read it before scheduling: backends may reorder the nodes of graphs with several outputs (Metal)
    ggml_tensor * embeddings = nullptr;
    ggml_backend_sched_reset(backends.sched.get());
    ggml_cgraph * gf = backends.alloc_graph([&]() {
        ggml_cgraph * g = mtmd_get_graph_builder(this, imgs, params)->build();
        embeddings = params->out_embd ? ggml_graph_node(g, -1) : nullptr;
        return g;
    });
    if (!gf) {
        LOG_ERR("%s: failed to allocate compute graph\n", __func__);
        return false;
    }

    // set inputs
    const auto & hparams = model.hparams;

    const int image_size_width  = imgs.entries[0].nx();
    const int image_size_height = imgs.entries[0].ny();

    const int patch_size    = hparams.patch_size;
    const int num_patches   = ((image_size_width / patch_size) * (image_size_height / patch_size));
    const int n_pos = num_patches + (model.class_embedding ? 1 : 0);
    const int pos_w = image_size_width  / patch_size;
    const int pos_h = image_size_height / patch_size;


    auto get_inp_tensor = [&gf](const char * name) {
        ggml_tensor * inp = ggml_graph_get_tensor(gf, name);
        if (inp == nullptr) {
            GGML_ABORT("Failed to get tensor %s", name);
        }
        if (!(inp->flags & GGML_TENSOR_FLAG_INPUT)) {
            GGML_ABORT("Tensor %s is not an input tensor", name);
        }
        return inp;
    };

    auto set_input_f32 = [&get_inp_tensor](const char * name, const std::vector<float> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    // mask from build_inp_attn_mask(), f16 if flash attn is enabled
    auto set_input_attn_mask = [&get_inp_tensor](const std::vector<float> & values, int idx = 0) {
        ggml_tensor * cur = get_inp_tensor(get_attn_mask_name(idx).c_str());
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        if (cur->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> values_f16(values.size());
            ggml_fp32_to_fp16_row(values.data(), values_f16.data(), values.size());
            ggml_backend_tensor_set(cur, values_f16.data(), 0, ggml_nbytes(cur));
        } else {
            GGML_ASSERT(cur->type == GGML_TYPE_F32);
            ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
        }
    };

    auto set_input_i32 = [&get_inp_tensor](const char * name, std::vector<int32_t> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    // state of the previous call, zero on a cold start
    auto set_gen_state_in = [&]() {
        const auto & slots = params->gen_state->slots;
        size_t i = 0;
        for (const auto & slot : list_gen_state_slots(hparams, model)) {
            GGML_ASSERT(i < slots.size());
            if (slot.in_place) {
                i++;
                continue;
            }
            ggml_backend_tensor_copy(slots[i++], get_inp_tensor(("state_in_" + slot.name).c_str()));
        }
    };

    // returns the "pos" slot; without a stream, the state is zero
    auto set_enc_state_in = [&]() -> int {
        const auto state_slots = list_enc_state_slots(hparams, model);
        GGML_ASSERT(!state_slots.empty() && state_slots[0].name == "pos");
        if (params->enc_state == nullptr) {
            for (const auto & slot : state_slots) {
                ggml_tensor * t = get_inp_tensor(("state_in_" + slot.name).c_str());
                ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
            }
            return 0;
        }
        const auto & slots = params->enc_state->slots;
        GGML_ASSERT(slots.size() == state_slots.size());
        float base_f = 0.0f;
        ggml_backend_tensor_get(slots[0], &base_f, 0, sizeof(float));
        size_t i = 0;
        for (const auto & slot : state_slots) {
            ggml_backend_tensor_copy(slots[i++], get_inp_tensor(("state_in_" + slot.name).c_str()));
        }
        return (int) base_f;
    };

    // lfm3a encoder and codec: causal sliding window over [cached window | this call]
    auto set_lfm3a_window_inputs = [&](int base, int n_pos, int window) {
        std::vector<int32_t> positions(n_pos);
        for (int i = 0; i < n_pos; i++) {
            positions[i] = base + i;
        }
        set_input_i32("positions", positions);

        // key j holds position base - prefix + j
        const int prefix = window - 1;
        const int n_kv   = prefix + n_pos;
        std::vector<float> mask((size_t) n_kv * n_pos, -INFINITY);
        for (int q = 0; q < n_pos; q++) {
            for (int j = std::max(0, q + prefix - window + 1); j <= q + prefix; j++) {
                if (base - prefix + j >= 0) {
                    mask[(size_t) q * n_kv + j] = 0.0f;
                }
            }
        }
        set_input_attn_mask(mask);
    };

    // rope positions and attention mask of the mimi encoder transformer (pocket-tts, qwen3tts reference encoder).
    // the mask is causal with a sliding window, see _build_attention_mask() in the reference
    auto set_mimi_tfm_inputs = [&](int64_t max_samples) {
        const int64_t n_pos = ggml_nelements(get_inp_tensor("inp_pos"));
        GGML_ASSERT(n_pos > 0);
        std::vector<int32_t> positions((size_t) n_pos);
        for (int64_t i = 0; i < n_pos; i++) {
            positions[(size_t) i] = (int32_t) i;
        }
        set_input_i32("inp_pos", positions);

        // the caller truncates the waveform to keep this mask bounded
        int64_t hop = 1;
        for (int32_t ratio : hparams.seanet_ratios) {
            hop *= ratio;
        }
        const int64_t max_pos = (max_samples + hop - 1) / hop;
        GGML_ASSERT(n_pos <= max_pos && "speaker reference too long for a dense mask");

        const int64_t context = hparams.mimi_tfm_context;
        std::vector<float> mask((size_t) n_pos * n_pos, -INFINITY);
        for (int64_t q = 0; q < n_pos; q++) {
            for (int64_t k = 0; k < n_pos; k++) {
                const int64_t delta = q - k;
                if (delta >= 0 && delta < context) {
                    mask[(size_t) q * n_pos + k] = 0.0f;
                }
            }
        }
        set_input_attn_mask(mask);
    };

    // set input pixel values
    if (!imgs.is_audio) {
        size_t nelem = 0;
        for (const auto & img : imgs.entries) {
            nelem += img.nx() * img.ny() * 3;
        }
        std::vector<float> inp_raw(nelem);

        // layout of data (note: the channel dim is unrolled to better visualize the layout):
        //
        // ┌──W──┐
        // │     H │  channel = R
        // ├─────┤ │
        // │     H │  channel = G
        // ├─────┤ │
        // │     H │  channel = B
        // └─────┘ │
        //   ──────┘ x B

        // IMPORTANT: [QWEN_VIDEO] the batch dim is currently used for temporal dim in Qwen-VL models
        // All entries must have the same spatial size (enforced by can_batch_with() during merging)
        {
            const int nx = imgs.entries[0].nx();
            const int ny = imgs.entries[0].ny();
            const int n  = nx * ny;

            for (int b = 0; b < n_batch_cur; b++) {
                LOG_DBG("%s: copying image %d/%d to input buffer (nx=%d, ny=%d)\n", __func__, b+1, n_batch_cur, nx, ny);
                const auto & buf = imgs.entries[b].get_ro_buf();
                float * batch_entry = inp_raw.data() + b * (3*n);
                for (int y = 0; y < ny; y++) {
                    for (int x = 0; x < nx; x++) {
                        size_t base_src = 3*(y * nx + x);
                        size_t base_dst =    y * nx + x;
                        batch_entry[      base_dst] = buf[base_src    ];
                        batch_entry[1*n + base_dst] = buf[base_src + 1];
                        batch_entry[2*n + base_dst] = buf[base_src + 2];
                    }
                }
            }
        }
        set_input_f32("inp_raw", inp_raw);

    } else if (params->gen_process != MTMD_SUBCTX_GEN_PROCESS_GEN_WAV &&
               params->gen_process != MTMD_SUBCTX_GEN_PROCESS_TTS &&
               params->gen_process != MTMD_SUBCTX_GEN_PROCESS_TTS_VOCODE &&
               ggml_graph_get_tensor(gf, "inp_raw") != nullptr) {
        // audio input. GEN_WAV and the chatterbox TTS stages are not here: they take codes or feats, set in the switch below.
        // a GEN_CODE graph may have no hidden-state input (lfm3a_gen feedback embedding)
        GGML_ASSERT(imgs.entries.size() == 1);

        const auto & mel_inp = imgs.entries[0];
        const auto & buf = mel_inp.get_ro_buf();
        const int n_step = mel_inp.nx();
        const int n_mel  = mel_inp.ny();
        GGML_ASSERT((size_t)n_step * n_mel == buf.size());

        set_input_f32("inp_raw", buf);
    }

    // set input per projector
    switch (model.proj_type) {
        case PROJECTOR_TYPE_QWEN3VL:
            {
                const int merge_ratio = hparams.n_merge;
                const int pw = image_size_width  / patch_size / merge_ratio;
                const int ph = image_size_height / patch_size / merge_ratio;
                std::vector<int> positions(n_pos * 4);
                int ptr = 0;
                for (int ty = 0; ty < ph; ty++) {
                    for (int tx = 0; tx < pw; tx++) {
                        for (int dy = 0; dy < merge_ratio; dy++) {
                            for (int dx = 0; dx < merge_ratio; dx++) {
                                const int y = ty * merge_ratio + dy;
                                const int x = tx * merge_ratio + dx;
                                positions[                  ptr] = y;
                                positions[    num_patches + ptr] = x;
                                positions[2 * num_patches + ptr] = y;
                                positions[3 * num_patches + ptr] = x;
                                ptr++;
                            }
                        }
                    }
                }

                set_input_i32("positions", positions);
            } break;
        default:
            GGML_ABORT("Unknown projector type");
    }

    mtmd_backend_cpu_set_n_threads(backends.backend_cpu, params->n_threads);

    auto status = ggml_backend_sched_graph_compute(backends.sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }


    if (embeddings != nullptr) {
        // sanity check (assuming that all images in batch have the same number of tokens, so we only check the first one)
        const int n_tokens_out = embeddings->ne[1];
        const int expected_n_tokens_out = model.n_output_tokens(&imgs.entries[0], imgs.is_video);
        if (n_tokens_out != expected_n_tokens_out) {
            LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected_n_tokens_out, n_tokens_out);
            GGML_ABORT("Invalid number of output tokens");
        }

        LOG_DBG("%s: output embedding shape [%d, %d, %d]\n", __func__,
            (int)embeddings->ne[0], (int)embeddings->ne[1], (int)embeddings->ne[2]);

        // copy output to user buffer if provided
        // if output is empty, skip the copy
        auto & out_batch_embd = *params->out_embd;
        const size_t n_elements = params->output ? params->output->n_elements : out_batch_embd.size();
        if (n_elements > 0) {
            if (n_elements != (size_t)ggml_nelements(embeddings)) {
                LOG_ERR("%s: output buffer has %zu elements but expected %zu\n", __func__, n_elements, (size_t)ggml_nelements(embeddings));
                GGML_ABORT("Output buffer size mismatch");
            }
            if (!params->output || !params->output->store(backends, embeddings)) {
                out_batch_embd.resize(n_elements);
                ggml_backend_tensor_get(embeddings, out_batch_embd.data(), 0, ggml_nbytes(embeddings));
            }
        } else {
            LOG_WRN("%s: output buffer is empty, skipping copy\n", __func__);
        }
    }

    //
    // for audio gen models
    //

    // reference clip codes, one out_ref_code_<g> tensor per codebook, read back frame-major (the layout of GEN_WAV's input)
    auto read_ref_codes = [&gf](std::vector<int32_t> & out) -> size_t {
        std::vector<std::vector<int32_t>> groups;
        for (int g = 0; ; g++) {
            ggml_tensor * t = ggml_graph_get_tensor(gf, ("out_ref_code_" + std::to_string(g)).c_str());
            if (!t) {
                break;
            }
            groups.emplace_back((size_t) ggml_nelements(t));
            ggml_backend_tensor_get(t, groups.back().data(), 0, ggml_nbytes(t));
        }
        GGML_ASSERT(!groups.empty());
        const size_t n_frames = groups[0].size();
        out.resize(n_frames * groups.size());
        for (size_t f = 0; f < n_frames; f++) {
            for (size_t g = 0; g < groups.size(); g++) {
                out[f * groups.size() + g] = groups[g][f];
            }
        }
        return n_frames;
    };






    // optional outputs: a pipeline yields codes or feats, and not all have an eos head
    if (params->out_codes != nullptr) {
        ggml_tensor * codes = ggml_graph_get_tensor(gf, "out_codes");
        if (codes != nullptr) {
            auto & out_codes = *params->out_codes;
            out_codes.resize(ggml_nelements(codes));
            ggml_backend_tensor_get(codes, out_codes.data(), 0, ggml_nbytes(codes));
        }
    }
    if (params->out_feats != nullptr) {
        ggml_tensor * feats = ggml_graph_get_tensor(gf, "out_feats");
        if (feats != nullptr) {
            auto & out_feats = *params->out_feats;
            out_feats.resize(ggml_nelements(feats));
            ggml_backend_tensor_get(feats, out_feats.data(), 0, ggml_nbytes(feats));
        }
    }
    if (params->out_is_eos != nullptr) {
        ggml_tensor * eos = ggml_graph_get_tensor(gf, "out_eos_score");
        if (eos != nullptr) {
            GGML_ASSERT(ggml_nelements(eos) == 1);
            float score = 0.0f;
            ggml_backend_tensor_get(eos, &score, 0, sizeof(float));
            *params->out_is_eos = score > hparams.gen_eos_threshold;
        }
    }
    if (params->out_audio != nullptr) {
        ggml_tensor * audio = ggml_graph_get_tensor(gf, "out_audio");
        if (audio == nullptr) {
            GGML_ABORT("out_audio requested but graph has no \"out_audio\" tensor");
        }
        auto & out_audio = *params->out_audio;
        out_audio.resize(ggml_nelements(audio));
        ggml_backend_tensor_get(audio, out_audio.data(), 0, ggml_nbytes(audio));

        // drop the tail audio that comes from the code-0 rear padding, drama3, fish_s2, yue2 and minimax_music3 have no padding
        const int64_t n_codes    = params->codes ? model.gen_code_head_w->ne[2] + 1 : 0;
        const int64_t n_frames_w = hparams.wav_tfm_swa;
        const int64_t n_frames   = params->codes ? (int64_t) params->codes->size() / n_codes : n_frames_w;
        if (n_frames < n_frames_w) {
            const size_t hop = out_audio.size() / n_frames_w;
            out_audio.resize((size_t) n_frames * hop);
        }
    }
    if (params->enc_state != nullptr) {
        mtmd_subctx_enc_state * st = params->enc_state;
        ggml_tensor * tail = ggml_graph_get_tensor(gf, "out_stem_tail");
        GGML_ASSERT(tail != nullptr);
        st->stem_tail.resize(ggml_nelements(tail));
        ggml_backend_tensor_get(tail, st->stem_tail.data(), 0, ggml_nbytes(tail));

        const int n_new = (imgs.entries[0].nx() - 2) / 2;
        for (int i = 0; i < n_new; i++) {
            st->slot_pos[(st->n_past + i) % st->n_ctx] = st->n_past + i;
        }
        st->n_past += n_new;
    }

    if (params->gen_process == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV) {
        const auto & slots = params->gen_state->slots;
        size_t i = 0;
        for (const auto & slot : list_gen_state_slots(hparams, model)) {
            if (slot.in_place) {
                i++;
                continue;
            }
            ggml_tensor * t = ggml_graph_get_tensor(gf, ("state_out_" + slot.name).c_str());
            if (t == nullptr) {
                GGML_ABORT("graph has no \"state_out_%s\" tensor", slot.name.c_str());
            }
            GGML_ASSERT(i < slots.size());
            copy_gen_state_out(t, slots[i++]);
        }
    }

    //
    // Debug: dump final embeddings if MTMD_DEBUG_EMBEDDINGS is set
    //

    if (debug_output_embeddings && embeddings != nullptr) {
        const int64_t n_embd = embeddings->ne[0];
        const int64_t n_tokens = embeddings->ne[1];
        std::vector<float> emb_data(ggml_nelements(embeddings));
        ggml_backend_tensor_get(embeddings, emb_data.data(), 0, ggml_nbytes(embeddings));

        LOG_INF("\n=== MTMD_DEBUG_EMBEDDINGS ===\n");
        LOG_INF("Shape: [%lld, %lld]\n", (long long)n_embd, (long long)n_tokens);

        // TEMP debugging (parity validation), will be removed before merge
        // when the env var holds a path, dump the raw data: [int32 n_tokens][int32 n_embd][f32 data]
        const char * dump_path = std::getenv("MTMD_DEBUG_EMBEDDINGS");
        if (dump_path && strcmp(dump_path, "1") != 0) {
            FILE * f = fopen(dump_path, "wb");
            if (f) {
                const int32_t hdr[2] = { (int32_t)n_tokens, (int32_t)n_embd };
                fwrite(hdr, sizeof(hdr), 1, f);
                fwrite(emb_data.data(), sizeof(float), emb_data.size(), f);
                fclose(f);
            }
        }

        // Print first few values of first token
        LOG_INF("Token 0 (first 16 values): ");
        for (int i = 0; i < std::min((int64_t)16, n_embd); i++) {
            LOG_INF("%.6f ", emb_data[i]);
        }
        LOG_INF("\n");

        // Print last few values of first token
        if (n_embd > 16) {
            LOG_INF("Token 0 (last 16 values):  ");
            for (int64_t i = n_embd - 16; i < n_embd; i++) {
                LOG_INF("%.6f ", emb_data[i]);
            }
            LOG_INF("\n");
        }

        // Compute and print statistics
        float sum = 0.0f, sum_sq = 0.0f, min_val = emb_data[0], max_val = emb_data[0];
        for (size_t i = 0; i < emb_data.size(); i++) {
            sum += emb_data[i];
            sum_sq += emb_data[i] * emb_data[i];
            min_val = std::min(min_val, emb_data[i]);
            max_val = std::max(max_val, emb_data[i]);
        }
        float mean = sum / emb_data.size();
        float variance = (sum_sq / emb_data.size()) - (mean * mean);
        LOG_INF("Stats: mean=%.6f, std=%.6f, min=%.6f, max=%.6f, sum=%.6f\n",
                mean, sqrtf(variance), min_val, max_val, sum);
        LOG_INF("=== END MTMD_DEBUG_EMBEDDINGS ===\n\n");
    }

    return true;
}

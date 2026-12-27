#include "mtmd-subcontext.h"
#include "mtmd-graph.h"
#include "models/models.h"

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
    debug_output_embeddings = std::getenv("MTMD_DEBUG_EMBEDDINGS") != nullptr;

    buf_compute_meta.resize(max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false));

    auto batch = get_dummy_batch();
    support_batch = mtmd_get_graph_builder(this, batch)->support_batch();
    if (params.warmup) {
        warmup(batch);
    }
}

mtmd_image_f32_batch mtmd_subcontext::get_dummy_batch() const {
    const mtmd_image_size size = { model.hparams.warmup_image_size, model.hparams.warmup_image_size };
    mtmd_image_f32_batch batch;
    mtmd_image_f32 img;
    img.set_size(size, false);
    LOG_INF("%s: warmup with image size = %d x %d\n", __func__, size.width, size.height);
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

mtmd_subcontext::support_info_graph mtmd_subcontext::reserve_compute_meta(const mtmd_image_f32_batch & batch) {
    ggml_cgraph * gf = mtmd_get_graph_builder(this, batch)->build();
    if (backends.backend != backends.backend_cpu && !backends.output_buf) {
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

bool mtmd_subcontext::encode_image(int n_threads, const mtmd_image_f32 * img, std::vector<float> & out_vec) {
    mtmd_image_f32_batch imgs;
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

bool mtmd_subcontext::encode(mtmd_subctx_encode_params * params) {
    const mtmd_image_f32_batch & imgs = *params->imgs;
    int n_batch_cur = imgs.entries.size();

    // [QWEN_VIDEO] for video models, the batch dimension is used as temporal dimension for merged frames
    if (!support_batch && n_batch_cur > model.n_temporal_merge) {
        LOG_ERR("%s: batch size %d exceeds maximum supported batch/temporal-merge size %d\n", __func__, n_batch_cur, model.n_temporal_merge);
        return false;
    }

    // if buffers are not allocated, we need to do a warmup run to allocate them
    if (!is_allocated) {
        warmup(*params->imgs);
        backends.reserve_output();
    }

    // build the inference graph
    // the last node is the embedding tensor
    ggml_tensor * embeddings = nullptr;
    ggml_backend_sched_reset(backends.sched.get());
    ggml_cgraph * gf = backends.alloc_graph([&]() {
        ggml_cgraph * g = mtmd_get_graph_builder(this, imgs)->build();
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

    auto set_input_i32 = [&get_inp_tensor](const char * name, std::vector<int32_t> & values) {
        ggml_tensor * cur = get_inp_tensor(name);
        GGML_ASSERT(cur->type == GGML_TYPE_I32);
        GGML_ASSERT(ggml_nelements(cur) == (int64_t)values.size());
        ggml_backend_tensor_set(cur, values.data(), 0, ggml_nbytes(cur));
    };

    // set input pixel values, one plane per channel
    {
        size_t nelem = 0;
        for (const auto & img : imgs.entries) {
            nelem += img.nx() * img.ny() * 3;
        }
        std::vector<float> inp_raw(nelem);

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

    }

    // M-RoPE positions, the patches are ordered by merged block
    {
        const int merge_ratio = hparams.n_merge;
        const int pw = image_size_width  / patch_size / merge_ratio;
        const int ph = image_size_height / patch_size / merge_ratio;
        std::vector<int> positions(num_patches * 4);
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
        const int expected_n_tokens_out = model.n_output_tokens(&imgs.entries[0]);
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
    // Debug: dump final embeddings if MTMD_DEBUG_EMBEDDINGS is set
    //

    if (debug_output_embeddings && embeddings != nullptr) {
        const int64_t n_embd = embeddings->ne[0];
        const int64_t n_tokens = embeddings->ne[1];
        std::vector<float> emb_data(ggml_nelements(embeddings));
        ggml_backend_tensor_get(embeddings, emb_data.data(), 0, ggml_nbytes(embeddings));

        LOG_INF("\n=== MTMD_DEBUG_EMBEDDINGS ===\n");
        LOG_INF("Shape: [%lld, %lld]\n", (long long)n_embd, (long long)n_tokens);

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

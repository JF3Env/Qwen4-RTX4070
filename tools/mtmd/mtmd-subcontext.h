#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"

#include <stddef.h>
#include <stdint.h>

#include <map>
#include <memory>
#include <functional>
#include <vector>

// !!! Internal header, to be used by mtmd only !!!

// runs the graphs of one mtmd_model on the shared backends and scheduler

enum mtmd_flash_attn_type {
    MTMD_FLASH_ATTN_TYPE_AUTO     = -1,
    MTMD_FLASH_ATTN_TYPE_DISABLED = 0,
    MTMD_FLASH_ATTN_TYPE_ENABLED  = 1,
};

struct mtmd_subctx_params {
    enum mtmd_flash_attn_type flash_attn_type;
    bool warmup;
};

// the device the weights and the graphs are placed on, nullptr means CPU
ggml_backend_dev_t mtmd_select_device(bool use_gpu, ggml_backend_dev_t device);

// shared by the subcontexts, not thread-safe
struct mtmd_backends {
    ggml_backend_t backend     = nullptr; // backend_cpu if no accelerator
    ggml_backend_t backend_cpu = nullptr;

    // for ggml_backend_sched_new(), backend_cpu last
    std::vector<ggml_backend_t>             ptrs;
    std::vector<ggml_backend_buffer_type_t> bufts;

    std::shared_ptr<ggml_threadpool> threadpool; // can be nullptr

    // its buffers fit the largest graph reserved by the subcontexts
    ggml_backend_sched_ptr sched;

    size_t output_size = 0;
    std::shared_ptr<ggml_backend_buffer> output_buf;
    ggml_tallocr output_alloc = {};

    void reserve_output();

    // reallocations of a graph with the same size as the previous one, the GGML_SCHED_NO_REALLOC builds abort on them
    int32_t n_reallocs_unexpected = 0;

    // shapes of the last allocated graph, see alloc_graph()
    uint64_t last_graph_sig = 0;

    // build a graph and allocate it in the buffers reserved by the warmup
    // the graphs change shape with the input, so a graph can need another layout than the last graph with the same size:
    // in that case its layout is planned first, the buffers only grow if the graph is bigger than the warmup graphs
    // the reserve splits the graph in place, so the graph to allocate is built again after it
    ggml_cgraph * alloc_graph(const std::function<ggml_cgraph * ()> & build);

    // device nullptr means CPU
    mtmd_backends(ggml_backend_dev_t device, int n_threads, int max_nodes,
                  ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data);
    ~mtmd_backends();

    std::map<ggml_backend_dev_t, size_t> get_mem_compute() const;

    mtmd_backends(const mtmd_backends &) = delete;
    mtmd_backends & operator=(const mtmd_backends &) = delete;
};

struct mtmd_output {
    std::vector<float> host;
    size_t n_elements = 0;
    ggml_context_ptr ctx;
    std::shared_ptr<ggml_backend_buffer> buf;
    ggml_tensor * tensor = nullptr;

    void release_buffer() {
        tensor = nullptr;
        buf.reset();
    }

    bool store(mtmd_backends & backends, ggml_tensor * src);
    float * data();
};

struct mtmd_subctx_encode_params {
    int n_threads = 1;
    const mtmd_image_f32_batch * imgs = nullptr;
    std::vector<float> * out_embd = nullptr;
    mtmd_output * output = nullptr;

};

struct mtmd_subcontext {
    const mtmd_model & model;
    mtmd_backends & backends;

    std::vector<uint8_t> buf_compute_meta;

    int max_nodes = 8192;
    mtmd_flash_attn_type flash_attn_type = MTMD_FLASH_ATTN_TYPE_AUTO;
    bool is_allocated = false;

    bool debug_output_embeddings = false;

    bool support_batch = false;

    // model and backends must outlive the subcontext
    mtmd_subcontext(const mtmd_model & model, mtmd_backends & backends, const mtmd_subctx_params & params);

    bool encode(mtmd_subctx_encode_params * params);

    // reserve the compute buffers for the given batch
    void warmup(const mtmd_image_f32_batch & batch);

    // TODO: remove encode_image() and always use batched version
    bool encode_image(int n_threads, const mtmd_image_f32 * img, std::vector<float> & out_vec);
    bool encode_batch(int n_threads, const mtmd_image_f32_batch * imgs, std::vector<float> & out_batch_embd, mtmd_output * output = nullptr);

private:
    // a copy of the node, as later graph builds reuse the memory of its tensor
    struct support_info_op {
        ggml_op   op;
        ggml_type type;
        int64_t   ne[GGML_MAX_DIMS];

        // true if the op runs on the accelerated backend
        bool is_accel = true;
    };

    struct support_info_tensor {
        ggml_type type;
        int64_t   ne[GGML_MAX_DIMS];
        size_t    nb[GGML_MAX_DIMS];
    };

    struct support_info_graph {
        // whether the backend supports flash attention
        bool fattn = true;
        // copies of the unsupported flash attention node and its q, k, v, for debugging
        std::vector<support_info_tensor> fattn_op;

        std::vector<support_info_op> ops;
    };

    mtmd_image_f32_batch get_dummy_batch() const;

    // only initialize backend buffers, but do not allocate them yet
    support_info_graph reserve_compute_meta(const mtmd_image_f32_batch & batch);

};

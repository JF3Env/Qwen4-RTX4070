#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd-impl.h"

#include <algorithm>
#include <array>
#include <map>
#include <vector>
#include <unordered_set>
#include <cstdint>
#include <cmath>

enum ffn_op_type {
    FFN_GELU,
    FFN_SILU,
    FFN_GELU_QUICK,
};

struct mtmd_hparams {
    int32_t image_size = 0;
    int32_t patch_size = 0;
    int32_t n_embd = 0;
    int32_t n_ff = 0;
    int32_t projection_dim = 0;
    int32_t n_head = 0;
    int32_t n_layer = 0;
    int32_t n_merge = 2; // number of patch merges **per-side**

    int32_t image_min_pixels = -1;
    int32_t image_max_pixels = -1;
    float image_mean[3];
    float image_std[3];

    // the image size is dynamic, warmup reserves the largest one
    int32_t warmup_image_size = 0;

    ffn_op_type ffn_op = FFN_GELU;
    float eps = 1e-6;

    int32_t video_max_frame_tokens = 0;
    int32_t video_max_frames       = 0;

    // custom value provided by user, can be undefined if not set
    int32_t custom_image_min_tokens = -1;
    int32_t custom_image_max_tokens = -1;

    // max image tokens of the model, set if set_default_max_tokens() lowered it, -1 otherwise
    int32_t model_image_max_tokens = -1;

    void set_limit_image_tokens(int n_tokens_min, int n_tokens_max) {
        const int patch_area = patch_size * patch_size * n_merge * n_merge;
        image_min_pixels = (custom_image_min_tokens > 0 ? custom_image_min_tokens : n_tokens_min) * patch_area;
        image_max_pixels = (custom_image_max_tokens > 0 ? custom_image_max_tokens : n_tokens_max) * patch_area;
        warmup_image_size = static_cast<int>(std::sqrt(image_max_pixels));
    }

    // cap the max image tokens to n_tokens, unless the user sets a custom max
    // warmup reserves the final max, so no image needs a bigger compute buffer than the warmup
    void set_default_max_tokens(int n_tokens) {
        GGML_ASSERT(n_tokens > 0);
        const int merge      = std::max(1, n_merge);
        const int patch_area = patch_size * patch_size * merge * merge;
        if (custom_image_max_tokens <= 0 && (image_max_pixels <= 0 || image_max_pixels > n_tokens * patch_area)) {
            if (image_max_pixels > 0) {
                model_image_max_tokens = image_max_pixels / patch_area;
            }
            image_max_pixels = n_tokens * patch_area;
        }
        image_min_pixels = std::min(image_min_pixels, image_max_pixels);
        const int n_max_tokens   = image_max_pixels > 0 ? image_max_pixels / patch_area : n_tokens;
        const int n_tok_per_side = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n_max_tokens))));
        warmup_image_size = n_tok_per_side * patch_size * merge;
    }
};

struct mtmd_layer {
    // layernorm 1, attention
    ggml_tensor * ln_1_w = nullptr;
    ggml_tensor * ln_1_b = nullptr;
    ggml_tensor * qkv_w = nullptr;
    ggml_tensor * qkv_b = nullptr;
    ggml_tensor * o_w = nullptr;
    ggml_tensor * o_b = nullptr;

    // layernorm 2, ffn
    ggml_tensor * ln_2_w = nullptr;
    ggml_tensor * ln_2_b = nullptr;
    ggml_tensor * ff_up_w = nullptr;
    ggml_tensor * ff_up_b = nullptr;
    ggml_tensor * ff_down_w = nullptr;
    ggml_tensor * ff_down_b = nullptr;

    // deepstack merger, only in some layers
    ggml_tensor * deepstack_norm_w = nullptr;
    ggml_tensor * deepstack_norm_b = nullptr;
    ggml_tensor * deepstack_fc1_w = nullptr;
    ggml_tensor * deepstack_fc1_b = nullptr;
    ggml_tensor * deepstack_fc2_w = nullptr;
    ggml_tensor * deepstack_fc2_b = nullptr;

    bool has_deepstack() const {
        return deepstack_fc1_w != nullptr;
    }
};

// the weights and hparams of an mmproj file, read-only once loaded
struct mtmd_model {
    mtmd_hparams hparams;

    // runtime requirements declared by the model, applied by mtmd_subcontext
    int max_nodes = 8192;

    // weights
    ggml_context_ptr        ctx_data;
    ggml_backend_buffer_ptr buf;
    std::map<ggml_backend_dev_t, size_t> mem_weights;

    // embeddings, the two patch kernels take the two frames of a temporal pair
    ggml_tensor * patch_embeddings_0  = nullptr;
    ggml_tensor * patch_embeddings_1  = nullptr;
    ggml_tensor * patch_bias          = nullptr;
    ggml_tensor * position_embeddings = nullptr;

    std::vector<mtmd_layer> layers;
    int32_t n_deepstack_layers = 0; // calculated from mtmd_layer

    ggml_tensor * post_ln_w = nullptr;
    ggml_tensor * post_ln_b = nullptr;

    // patch merger
    ggml_tensor * mm_0_w = nullptr;
    ggml_tensor * mm_0_b = nullptr;
    ggml_tensor * mm_1_w = nullptr;
    ggml_tensor * mm_1_b = nullptr;

    // this should be equal to the embedding dimension of the text model
    int n_mmproj_embd() const;

    // the M-RoPE token grid of an image, and its number of tokens
    int n_output_tokens_x(const mtmd_image_f32 * img) const;
    int n_output_tokens_y(const mtmd_image_f32 * img) const;
    int n_output_tokens  (const mtmd_image_f32 * img) const;

    // max number of output tokens per image
    int image_max_tokens() const;

    // number of images that share their tokens
    static constexpr int n_temporal_merge = 2;
};

struct mtmd_model_params {
    // custom value provided by user, -1 if not set
    int32_t image_min_tokens = -1;
    int32_t image_max_tokens = -1;
    bool no_alloc = false; // only create the tensors, do not read their data
    mtmd_progress_callback progress_callback = nullptr;
    void * progress_callback_user_data = nullptr;
};

// the weights are allocated in buft, throws on error
std::unique_ptr<mtmd_model> mtmd_model_load(const char * fname, const mtmd_model_params & params, ggml_backend_buffer_type_t buft);

// read the metadata of an mmproj file without loading its tensors
bool mtmd_model_has_vision(const char * fname);

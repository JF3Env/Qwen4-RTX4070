#pragma once

#include "ggml.h"
#include "mtmd-model.h"

#include <vector>
#include <string>

#define MTMD_INTERNAL_HEADER

struct mtmd_image_preproc_out {
    std::vector<mtmd_image_f32> entries;
    void append(const mtmd_hparams & hparams, const mtmd_image_u8 & img);
};

// base class, models must inherit from this class
struct mtmd_image_preprocessor {
    const mtmd_hparams & hparams;

    mtmd_image_preprocessor(const mtmd_model * model): hparams(model->hparams) {}
    mtmd_image_preprocessor(const mtmd_hparams & hparams): hparams(hparams) {}

    virtual ~mtmd_image_preprocessor() = default;
    virtual mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const = 0;
    // frames of a video, which the video helper may have already sized
    virtual mtmd_image_preproc_out preprocess_video_frame(const mtmd_image_u8 & img) const { return preprocess(img); }
    // frame size of a video with n_frames sampled frames, as the reference video processor; false if none
    virtual bool get_video_frame_size(int /*n_frames*/, int /*width*/, int /*height*/, mtmd_image_size & /*out*/) const { return false; }
    // model-specific max sampled video frames (0 = use template default)
    virtual int get_video_max_frames() const { return 0; }
};

// resize image to multiple of patch_size*n_merge, while preserving aspect ratio
struct mtmd_image_preprocessor_dyn_size : mtmd_image_preprocessor {
    mtmd_image_preprocessor_dyn_size(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preprocessor_dyn_size(const mtmd_hparams & hparams) : mtmd_image_preprocessor(hparams) {}
    static mtmd_image_size get_target_size(const mtmd_hparams & hparams, const mtmd_image_size & original_size);
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    virtual mtmd_image_size target_size(const mtmd_image_size & original_size) const { return get_target_size(hparams, original_size); }
};

// Qwen3-VL, same as dyn_size for images, video frames are sized as Qwen3VLVideoProcessor
struct mtmd_image_preprocessor_qwen3vl : mtmd_image_preprocessor_dyn_size {
    using mtmd_image_preprocessor_dyn_size::mtmd_image_preprocessor_dyn_size;
    // the video helper sizes the frames (get_video_frame_size), they are only snapped to the grid
    mtmd_image_preproc_out preprocess_video_frame(const mtmd_image_u8 & img) const override;
    bool get_video_frame_size(int n_frames, int width, int height, mtmd_image_size & out) const override;
    int get_video_max_frames() const override;

    mtmd_image_preproc_out resize_to(const mtmd_image_u8 & img, const mtmd_image_size & size) const;
    // with temporal_factor > 1 it is the Qwen3-VL video variant over n_frames
    static mtmd_image_size smart_resize(int width, int height, int factor, int64_t min_pixels, int64_t max_pixels,
                                        int n_frames = 1, int temporal_factor = 1);
};

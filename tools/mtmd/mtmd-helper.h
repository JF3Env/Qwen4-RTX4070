#ifndef MTMD_HELPER_H
#define MTMD_HELPER_H

#include "ggml.h"
#include "llama.h"
#include "mtmd.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// libmtmd helper functions
//
// Please note that these helpers are not guaranteed to be stable.
// BREAKING CHANGES are expected.
//

struct mtmd_helper_video;
typedef struct mtmd_helper_video mtmd_helper_video;

struct mtmd_helper_video_stream_info {
    uint32_t width;    // as displayed (rotation and pixel aspect ratio applied)
    uint32_t height;
    float    fps;
    int32_t  n_frames; // -1 if unknown
    float    duration; // in seconds, -1 if unknown
    uint32_t stored_width;  // as stored (rotation applied, pixel aspect ratio not), 0 if unknown
    uint32_t stored_height;
};

// Video decoder: the built-in one runs ffmpeg/ffprobe (MTMD_VIDEO), an application can provide its own.
// Call order: open, start, read_frame..., close
struct mtmd_helper_video_decoder {
    // path and/or buf is set; buf is only valid during the call
    // returns the decoder state, NULL on failure
    void * (*open)(void * user_data, const char * path, const unsigned char * buf, size_t len,
                   struct mtmd_helper_video_stream_info * info);
    // optional: called once with the size read_frame() will ask for
    // if fps > 0, a decoder that resamples to fps itself sets *fps_picked; otherwise the helper picks frames by index
    bool (*start)(void * state, uint32_t width, uint32_t height, float fps, bool * fps_picked);
    // next frame in presentation order, as RGB24 scaled to width x height (same on every call)
    // rgb == NULL skips the frame; returns false at the end of the stream or on error
    bool (*read_frame)(void * state, unsigned char * rgb, uint32_t width, uint32_t height);
    void (*close)(void * state);
    void * user_data;
};

struct mtmd_helper_video_init_params {
    float fps_target;            // desired output fps; <= 0 means use the video's native fps, defaulted to 4.0f
    const char * ffmpeg_bin_dir; // directory containing ffmpeg/ffprobe binaries; NULL means search PATH
    int64_t timestamp_interval_ms; // interval for adding timestamp as text chunk (example: "[10m50.5s]"); <= 0 means no timestamp, defaulted to 5000ms
    const struct mtmd_helper_video_decoder * decoder; // NULL means ffmpeg (requires MTMD_VIDEO)
    bool no_pixel_aspect;        // size the frames from the stored size, without the pixel aspect ratio (as torchcodec decodes them)
    // TODO @ngxson : allow "placeholder" bitmap output for counting tokens
};

MTMD_API struct mtmd_helper_video_init_params mtmd_helper_video_init_params_default(void);

// opt for mtmd_helper_bitmap_init_from_*()
struct mtmd_helper_init_opt {
    struct mtmd_helper_video_init_params video_params;
};
typedef struct mtmd_helper_init_opt mtmd_helper_init_opt;

MTMD_API struct mtmd_helper_init_opt mtmd_helper_init_opt_default(void);

// Set callback for all future logging events.
// If this is not called, or NULL is supplied, everything is output on stderr.
// Note: this also call mtmd_log_set() internally
MTMD_API void mtmd_helper_log_set(ggml_log_callback log_callback, void * user_data);

struct mtmd_helper_bitmap_wrapper {
    mtmd_bitmap * bitmap;
    mtmd_helper_video * video_ctx;
};

// helper function to construct a mtmd_bitmap from a file
// it calls mtmd_helper_bitmap_init_from_buf() internally
// returns nullptr on failure
// this function is thread-safe
MTMD_API struct mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_file(
                    const mtmd_context * ctx,
                    const char * fname,
                    bool placeholder,
                    struct mtmd_helper_init_opt opt);

// helper function to construct a mtmd_bitmap from a buffer containing a file
// supported formats:
//     image: jpg, png, gif, bmp, tga, pnm (decoded by Wuffs)
//            webp is decoded via ffmpeg (MTMD_VIDEO build with ffmpeg in PATH), or via opt.video_params.decoder if ffmpeg is not built in
// note:
//   - for now, video input is only supported via C++ helper functions
//   - output bitmap will have SHA-256 hash (hex string) as the ID
// returns nullptr on failure
// this function is thread-safe
MTMD_API struct mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_buf(
                    const mtmd_context * ctx,
                    const unsigned char * buf, size_t len,
                    bool placeholder,
                    struct mtmd_helper_init_opt opt);

enum mtmd_helper_media_type {
    MTMD_HELPER_MEDIA_TYPE_UNKNOWN,
    MTMD_HELPER_MEDIA_TYPE_IMAGE,
    MTMD_HELPER_MEDIA_TYPE_VIDEO,
};

struct mtmd_helper_media_meta {
    enum mtmd_helper_media_type type;
    uint32_t width;       // image, video (frame size)
    uint32_t height;
    float    duration;    // video: in seconds, -1 if unknown
    int32_t  n_frames;    // video: -1 if unknown
};
typedef struct mtmd_helper_media_meta mtmd_helper_media_meta;

// metadata of a media file in a buffer, the same formats as mtmd_helper_bitmap_init_from_buf()
// only the headers are read (ffprobe or opt.video_params.decoder for video), nothing is decoded
// returns 0 on success, 1 if the format is not recognized
// this function is thread-safe
MTMD_API int32_t mtmd_helper_get_media_meta(
                    const unsigned char * buf, size_t len,
                    struct mtmd_helper_init_opt opt,
                    struct mtmd_helper_media_meta * out);

// helper to count the total number of tokens from a list of chunks, useful to keep track of KV cache
MTMD_API size_t mtmd_helper_get_n_tokens(const mtmd_input_chunks * chunks);

// helper to count the total position of tokens from a list of chunks, useful to keep track of n_past
// normally, n_pos is equal to n_tokens, but for M-RoPE it is different
MTMD_API llama_pos mtmd_helper_get_n_pos(const mtmd_input_chunks * chunks);

// helper to get the list of relative positions corresponding to the embedding tokens, to be used by M-RoPE
// out_pos must have length == mtmd_helper_get_n_tokens(image)
MTMD_API void mtmd_helper_image_get_decoder_pos(const mtmd_image_tokens * image, llama_pos pos_0, struct mtmd_decoder_pos * out_pos);

// helper function that automatically:
// 1. decode text chunks
// 2. encode media chunks, then decode the embeddings
// if any encode or decode call returns non-zero, stop and forward the error
// otherwise, returns 0 on success
// this function is NOT thread-safe
MTMD_API int32_t mtmd_helper_eval_chunks(mtmd_context * ctx,
                                         struct llama_context * lctx,
                                         const mtmd_input_chunks * chunks,
                                         llama_pos n_past,
                                         llama_seq_id seq_id,
                                         int32_t n_batch,
                                         bool logits_last,
                                         llama_pos * new_n_past);

// works like mtmd_helper_eval_chunks(), but only for a single chunk
// this function is NOT thread-safe
MTMD_API int32_t mtmd_helper_eval_chunk_single(mtmd_context * ctx,
                                               struct llama_context * lctx,
                                               const mtmd_input_chunk * chunk,
                                               llama_pos n_past,
                                               llama_seq_id seq_id,
                                               int32_t n_batch,
                                               bool logits_last,
                                               llama_pos * new_n_past);

// one decoded sub-batch of embeddings, passed to mtmd_helper_post_decode_callback
struct mtmd_helper_embd_batch {
    int32_t n_tokens;
    const float     * embd;   // [n_tokens, n_embd]
    int32_t           n_embd;
    const llama_pos * pos;    // [n_pos, n_tokens], section-major
    int32_t           n_pos;  // 4 for M-RoPE models, 1 otherwise
    llama_seq_id      seq_id;
};

typedef int32_t (*mtmd_helper_post_decode_callback)(const struct mtmd_helper_embd_batch * batch, void * user_data);
typedef int32_t (*mtmd_helper_post_decode_range_callback)(int32_t offset, int32_t n_tokens, void * user_data);

// decode one chunk from an encoded mtmd batch
MTMD_API int32_t mtmd_helper_decode_batch_chunk(mtmd_context * ctx,
                                                struct llama_context * lctx,
                                                const mtmd_input_chunk * chunk,
                                                mtmd_batch * batch,
                                                llama_pos n_past,
                                                llama_seq_id seq_id,
                                                int32_t n_batch,
                                                llama_pos * new_n_past,
                                                mtmd_helper_post_decode_range_callback callback,
                                                void * user_data);

// helper function to decode an image whose embeddings have already been calculated
// this helper will handle batching and pre/post decoding setup
// ret 0 on success, -1 on chunk not being a valid image chunk, 1 on decode failure
MTMD_API int32_t mtmd_helper_decode_image_chunk(mtmd_context * ctx,
                                                struct llama_context * lctx,
                                                const mtmd_input_chunk * chunk,
                                                float * encoded_embd,
                                                llama_pos n_past,
                                                llama_seq_id seq_id,
                                                int32_t n_batch,
                                                llama_pos * new_n_past,
                                                mtmd_helper_post_decode_callback callback,
                                                void * user_data);

//
// video input helpers (requires ffmpeg/ffprobe installed on the system, or a mtmd_helper_video_decoder)
// the notion of video only exists at the helper level, it is not visible to the core mtmd library
//
//

struct mtmd_helper_video_info {
    uint32_t width;
    uint32_t height;
    float    fps;      // effective fps (fps_target if set, else original video fps)
    int32_t  n_frames; // estimated total frames at effective fps (-1 if unknown)
};

// note: mtmd_helper_video_init_params is defined at the top, as it is part of mtmd_helper_init_opt

// returns NULL on failure (no decoder, ffprobe not found, file unreadable, etc.)
MTMD_API mtmd_helper_video * mtmd_helper_video_init(
                    const struct mtmd_context * mctx,
                    const char * path,
                    struct mtmd_helper_video_init_params params);

// Same as mtmd_helper_video_init(), but reads from an in-memory buffer.
// The caller does not need to keep the buffer alive.
MTMD_API mtmd_helper_video * mtmd_helper_video_init_from_buf(
                    const struct mtmd_context * mctx,
                    const unsigned char * buf, size_t len,
                    struct mtmd_helper_video_init_params params);
MTMD_API void mtmd_helper_video_free(mtmd_helper_video * ctx);
MTMD_API struct mtmd_helper_video_info mtmd_helper_video_get_info(const mtmd_helper_video * ctx);

// Read the next item from the video stream; exactly one of out_bitmap or out_text is set per call.
// *out_bitmap - heap-allocated; caller must free with mtmd_bitmap_free()
// *out_text   - heap-allocated (always via strdup/malloc); caller must free with free()
// returns 0 on success, -1 on EOF, -2 on error
MTMD_API int32_t mtmd_helper_video_read_next(mtmd_helper_video * ctx,
            mtmd_bitmap ** out_bitmap,
            char ** out_text);

struct mtmd_helper_cap {
    bool vision;
    bool video; // built-in decoder only (MTMD_VIDEO), a custom decoder is not counted
};
typedef struct mtmd_helper_cap mtmd_helper_cap;

// mctx can be NULL (text-only model)
MTMD_API struct mtmd_helper_cap mtmd_helper_get_capabilities(const struct mtmd_context * mctx);

#ifdef __cplusplus
} // extern "C"
#endif

#ifdef __cplusplus
#include <set>
#include <memory>
#include <string>
#include <vector>

namespace mtmd_helper {

//
// C++ wrappers
//

// video-related C++ wrappers
struct mtmd_helper_video_deleter {
    void operator()(mtmd_helper_video * val) { mtmd_helper_video_free(val); }
};
using video_ptr = std::unique_ptr<mtmd_helper_video, mtmd_helper_video_deleter>;

} // namespace mtmd_helper

//
// test API (C++ only)
// internals of mtmd_helper_video, do not use in applications
//

struct mtmd_helper_video_seq {
    float fps_target = 0.0f;
    mtmd_helper_video_info info = {};
    std::string id;

    bool    src_alive     = false;
    int32_t current_frame = 0;

    std::string prompt_start         = "Video:";
    int32_t     timestamp_interval_ms = 5000;
    float       next_timestamp_ms     = 0.0f;

    mtmd_video_template tmpl = MTMD_VIDEO_TEMPLATE_DEFAULT;

    int32_t     target_frames = 0;
    int32_t     out_width     = 0;
    int32_t     out_height    = 0;

    std::vector<int32_t> frame_indices;
    size_t      next_index = 0;
    int32_t     src_frame  = 0;
    double      src_fps    = 0.0;

    std::vector<uint8_t> frame_buf;
    std::string   pending_text;
    mtmd_bitmap * pending_frame = nullptr;

    int32_t            n_src_frames = 0;
    bool          start_emitted = false;

    mtmd_helper_video_seq() = default;
    mtmd_helper_video_seq(const mtmd_helper_video_seq &) = delete;
    mtmd_helper_video_seq & operator=(const mtmd_helper_video_seq &) = delete;
    virtual ~mtmd_helper_video_seq();

    virtual bool read_raw_frame() = 0;
    virtual bool skip_raw_frame() { return read_raw_frame(); }

    void configure(const mtmd_video_config & cfg, const mtmd_helper_video_stream_info & src, float fps_target_arg);

    // pick the frames of fps_target by index, for a source that yields every frame
    void sample_by_index(const mtmd_helper_video_stream_info & src);

    int32_t ts_per_n_frames() const;

    mtmd_bitmap * read_next_frame();
    int32_t read_next(mtmd_bitmap ** out_bitmap, char ** out_text);
};
#endif

#endif

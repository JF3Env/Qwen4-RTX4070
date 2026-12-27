// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-helper-common.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include "hash/hash.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <numeric>
#include <cinttypes>
#include <vector>

#include "wuffs/wuffs-image.h"

#ifdef MTMD_INTERNAL_HEADER
#error "mtmd-helper is a public library outside of mtmd. it must not include internal headers"
#endif

//
// internal logging functions
//

void mtmd_helper_log_set(ggml_log_callback log_callback, void * user_data) {
    if (log_callback == nullptr) {
        log_callback = g_logger.default_callback;
    }
    g_logger.log_callback = log_callback;
    g_logger.log_callback_user_data = user_data;
    mtmd_log_set(log_callback, user_data);
}

//
// helper functions
//

size_t mtmd_helper_get_n_tokens(const mtmd_input_chunks * chunks) {
    size_t n_tokens = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        auto chunk = mtmd_input_chunks_get(chunks, i);
        n_tokens += mtmd_input_chunk_get_n_tokens(chunk);
    }
    return n_tokens;
}

llama_pos mtmd_helper_get_n_pos(const mtmd_input_chunks * chunks) {
    llama_pos n_pos = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        auto chunk = mtmd_input_chunks_get(chunks, i);
        n_pos += mtmd_input_chunk_get_n_pos(chunk);
    }
    return n_pos;
}

void mtmd_helper_image_get_decoder_pos(const mtmd_image_tokens * chunks, llama_pos pos_0, mtmd_decoder_pos * out_pos) {
    size_t n_tokens = mtmd_image_tokens_get_n_tokens(chunks);
    for (size_t i = 0; i < n_tokens; i++) {
        out_pos[i] = mtmd_image_tokens_get_decoder_pos(chunks, pos_0, i);
    }
}

// Helper class to set non-causal attention via RAII
// Helper function for decoding an image whose embeddings have already been calculated
static int32_t decode_chunk(
        mtmd_context * ctx,
        struct llama_context * lctx,
        const mtmd_input_chunk * chunk,
        mtmd_batch * mbatch,
        float * encoded_embd,
        llama_pos n_past,
        llama_seq_id seq_id,
        int32_t n_batch,
        llama_pos * new_n_past,
        mtmd_helper_post_decode_callback callback,
        mtmd_helper_post_decode_range_callback range_callback,
        void * user_data) {
    GGML_ASSERT(n_batch > 0);
    auto chunk_type = mtmd_input_chunk_get_type(chunk);
    if (chunk_type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        LOG_ERR("failed to decode chunk: input chunk not of image type\n");
        return -1;
    }

    const llama_model * model = llama_get_model(lctx);
    int n_mmproj_embd = llama_model_n_embd_inp(model);
    int n_pos_per_embd = mtmd_decode_use_mrope(ctx) ? 4 : 1;

    int32_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    int32_t i_batch = 0;
    int32_t n_img_batches = (n_tokens + n_batch - 1) / n_batch;
    std::unique_ptr<decode_embd_batch> batch_embd;
    llama_batch_ext_ptr batch;
    if (encoded_embd) {
        batch_embd = std::make_unique<decode_embd_batch>(encoded_embd, n_tokens, n_pos_per_embd, n_mmproj_embd);
    } else {
        batch.reset(llama_batch_ext_init(lctx));
    }

    if (batch_embd && mtmd_decode_use_mrope(ctx)) {
        const auto image_tokens = mtmd_input_chunk_get_tokens_image(chunk);
        if (!image_tokens) {
            LOG_ERR("failed to decode chunk: image tokens are null\n");
            return -1;
        }
        std::vector<mtmd_decoder_pos> rel_pos(mtmd_image_tokens_get_n_tokens(image_tokens));
        mtmd_helper_image_get_decoder_pos(image_tokens, n_past, rel_pos.data());
        batch_embd->set_position_mrope_2d(rel_pos, seq_id);
    } else if (batch_embd) {
        batch_embd->set_position_normal(n_past, seq_id);
    }

    auto process = [&](llama_process_type type, int offset, int n) {
        if (batch_embd) {
            return llama_process(lctx, type, batch_embd->render(lctx, offset, n));
        }
        llama_batch_ext_clear(batch.get());
        const int32_t ret = mtmd_batch_transfer_output(mbatch, chunk, batch.get(), seq_id, n_past, offset, n);
        return ret < 0 ? ret : llama_process(lctx, type, batch.get());
    };

    while (i_batch < n_img_batches) { // split into batches
        int pos_offset = i_batch*n_batch;
        int n_tokens_batch = std::min(n_batch, n_tokens - pos_offset);

        LOG_INF("decoding image batch %d/%d, n_tokens_batch = %d\n", i_batch+1, n_img_batches, n_tokens_batch);

        int64_t t1 = ggml_time_ms();
        int32_t ret = process(LLAMA_PROCESS_TYPE_DECODE, pos_offset, n_tokens_batch);
        if (ret != 0) {
            LOG_ERR("failed to decode image\n");
            return ret;
        }

        if (callback != nullptr) {
            const mtmd_helper_embd_batch view = batch_embd->get_view(pos_offset, n_tokens_batch);
            ret = callback(&view, user_data);
        } else if (range_callback) {
            ret = range_callback(pos_offset, n_tokens_batch, user_data);
        }
        if (ret != 0) {
            LOG_ERR("post-decode callback failed\n");
            return ret;
        }

        LOG_INF("image decoded (batch %d/%d) in %" PRId64 " ms\n", i_batch+1, n_img_batches, ggml_time_ms() - t1);

        i_batch++;
    }

    n_past += mtmd_input_chunk_get_n_pos(chunk);
    *new_n_past = n_past;

    return 0;
}

int32_t mtmd_helper_decode_image_chunk(mtmd_context * ctx, llama_context * lctx, const mtmd_input_chunk * chunk,
        float * encoded_embd, llama_pos n_past, llama_seq_id seq_id, int32_t n_batch, llama_pos * new_n_past,
        mtmd_helper_post_decode_callback callback, void * user_data) {
    if (!encoded_embd) {
        return -1;
    }
    return decode_chunk(ctx, lctx, chunk, nullptr, encoded_embd, n_past, seq_id, n_batch, new_n_past, callback, nullptr, user_data);
}

int32_t mtmd_helper_decode_batch_chunk(mtmd_context * ctx, llama_context * lctx, const mtmd_input_chunk * chunk,
        mtmd_batch * batch, llama_pos n_past, llama_seq_id seq_id, int32_t n_batch, llama_pos * new_n_past,
        mtmd_helper_post_decode_range_callback callback, void * user_data) {
    return decode_chunk(ctx, lctx, chunk, batch, nullptr, n_past, seq_id, n_batch, new_n_past, nullptr, callback, user_data);
}

int32_t mtmd_helper_eval_chunk_single(mtmd_context * ctx,
        struct llama_context * lctx,
        const mtmd_input_chunk * chunk,
        llama_pos n_past,
        llama_seq_id seq_id,
        int32_t n_batch,
        bool logits_last,
        llama_pos * new_n_past) {
    GGML_ASSERT(n_batch > 0);
    int32_t ret;
    auto chunk_type = mtmd_input_chunk_get_type(chunk);

    if (chunk_type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        size_t n_tokens;
        const auto tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
        // LOG_INF("decoding text chunk, n_tokens = %zu\n", n_tokens);
        llama_batch_ext_ptr text_batch(llama_batch_ext_init(lctx));
        size_t i = 0;
        while (i < n_tokens) { // split into batches
            llama_batch_ext_clear(text_batch.get());
            int32_t n_added = 0;
            int32_t idx     = -1;
            for (; i < n_tokens && n_added < n_batch; i++) {
                idx = llama_batch_ext_add_token(text_batch.get(), seq_id, tokens[i]);
                GGML_ASSERT(idx >= 0);
                llama_pos pos = n_past++;
                llama_batch_ext_set_pos(text_batch.get(), idx, &pos);
                n_added++;
            }
            bool is_last_token = (i == n_tokens);
            if (logits_last && is_last_token) {
                llama_batch_ext_set_output_logits(text_batch.get(), idx, true);
            }
            ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, text_batch.get());
            if (ret != 0) {
                LOG_ERR("failed to decode text\n");
                return ret;
            }
            *new_n_past += n_added;
        }

    } else if (chunk_type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        int64_t t0 = ggml_time_ms();

        LOG_INF("encoding image slice...\n");

        mtmd::batch_ptr batch(mtmd_batch_init(ctx));
        ret = mtmd_batch_add_chunk(batch.get(), chunk);
        if (ret == 0) {
            ret = mtmd_batch_encode(batch.get());
        }
        if (ret != 0) {
            LOG_ERR("failed to encode image slice\n");
            return ret;
        }

        LOG_INF("image slice encoded in %" PRId64 " ms\n", ggml_time_ms() - t0);

        ret = mtmd_helper_decode_batch_chunk(ctx, lctx, chunk, batch.get(), n_past, seq_id, n_batch, new_n_past, nullptr, nullptr);
        if (ret != 0) {
            LOG_ERR("failed to decode image\n");
            return ret;
        }
    } else {
        GGML_ABORT("chunk type not supported");
    }

    return 0;
}

int32_t mtmd_helper_eval_chunks(mtmd_context * ctx,
                                struct llama_context * lctx,
                                const mtmd_input_chunks * chunks,
                                llama_pos n_past,
                                llama_seq_id seq_id,
                                int32_t n_batch,
                                bool logits_last,
                                llama_pos * new_n_past) {
    size_t n_chunks = mtmd_input_chunks_size(chunks);
    if (n_chunks == 0) {
        LOG_WRN("no chunks to eval\n");
        return 0;
    }

    for (size_t i = 0; i < n_chunks; i++) {
        bool chunk_logits_last = (i == n_chunks - 1) && logits_last;
        auto chunk = mtmd_input_chunks_get(chunks, i);

        int32_t res = mtmd_helper_eval_chunk_single(ctx, lctx, chunk, n_past, seq_id, n_batch, chunk_logits_last, &n_past);
        if (res != 0) {
            LOG_ERR("failed to eval chunk %zu\n", i);
            return res;
        }
        *new_n_past = n_past;
    }

    return 0;
}

static bool is_webp_file(const unsigned char * buf, size_t len) {
    // WEBP ref: https://developers.google.com/speed/webp/docs/riff_container
    return len >= 12 && memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "WEBP", 4) == 0;
}

static mtmd_bitmap * decode_still_image(const char * path, const unsigned char * buf, size_t len, bool placeholder,
                                        const mtmd_helper_video_init_params & params);
static mtmd_helper_video * video_init(const mtmd_context * mctx, const char * path, const unsigned char * buf, size_t len,
                                      const mtmd_helper_video_init_params & params);
static void mtmd_helper_video_set_id(mtmd_helper_video * vctx, const std::string & id);

static mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_impl(const mtmd_context * ctx, const char * fname,
                                                               const unsigned char * buf, size_t len, bool placeholder,
                                                               mtmd_helper_init_opt opt) {
    // calculate the hash if needed
    std::string id;

    if (!placeholder) {
        // use sha256 to prevent cache poisoning
        id = hash_sha256_hex(buf, len);
    }

    int nx, ny;
    auto * data = wuffs_image_load_rgb_from_memory(buf, len, &nx, &ny);
    if (data) {
        auto * result = mtmd_bitmap_init(nx, ny, placeholder ? nullptr : data);
        mtmd_bitmap_set_id(result, id.empty() ? nullptr : id.c_str());
        wuffs_image_free(data);
        return {result, nullptr};
    }

    // Wuffs is built without webp; decode it with the video decoder as a single frame
    if (is_webp_file(buf, len)) {
        auto * result = decode_still_image(fname, buf, len, placeholder, opt.video_params);
        if (!result) {
            LOG_ERR("%s: failed to decode webp buffer\n", __func__);
            return {nullptr, nullptr};
        }
        mtmd_bitmap_set_id(result, id.empty() ? nullptr : id.c_str());
        return {result, nullptr};
    }

    // last try: load as video
    auto video_ctx = video_init(ctx, fname, buf, len, opt.video_params);
    if (!video_ctx) {
        LOG_ERR("%s: failed to decode buffer as either image or video\n", __func__);
        return {nullptr, nullptr};
    }
    mtmd_helper_video_set_id(video_ctx, id); // propagate the hash to the frames
    auto * result = mtmd_bitmap_init_lazy(ctx,
        id.empty() ? nullptr : id.c_str(),
        video_ctx,
        [](size_t, void * user_data, mtmd_bitmap ** out_bitmap, char ** out_text) -> int {
            auto * vctx = static_cast<mtmd_helper_video *>(user_data);
            char * text = nullptr;
            int ret = mtmd_helper_video_read_next(vctx, out_bitmap, &text);
            *out_text = text; // heap-allocated by read_next; freed automatically by mtmd
            return ret;
        });
    mtmd_bitmap_set_is_video(result, true);
    return {result, video_ctx};
}

mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_buf(const mtmd_context * ctx, const unsigned char * buf, size_t len, bool placeholder,
                                                            mtmd_helper_init_opt opt) {
    return mtmd_helper_bitmap_init_impl(ctx, nullptr, buf, len, placeholder, opt);
}

mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_file(const mtmd_context * ctx, const char * fname, bool placeholder,
                                                             mtmd_helper_init_opt opt) {
#ifdef _WIN32
    int wlen = MultiByteToWideChar(CP_UTF8, 0, fname, -1, NULL, 0);
    if (!wlen) {
        LOG_ERR("Unable to convert filename to UTF-16: %s\n", fname);
        return {nullptr, nullptr};
    }
    std::vector<wchar_t> wfname(wlen);
    wlen = MultiByteToWideChar(CP_UTF8, 0, fname, -1, wfname.data(), wlen);
    if (!wlen) {
        LOG_ERR("Unable to convert filename to UTF-16: %s\n", fname);
        return {nullptr, nullptr};
    }
    FILE * f = _wfopen(wfname.data(), L"rb");
#else
    FILE * f = fopen(fname, "rb");
#endif
    if (!f) {
        LOG_ERR("Unable to open file %s: %s\n", fname, strerror(errno));
        return {nullptr, nullptr};
    }

    std::vector<unsigned char> buf;

    fseek(f, 0, SEEK_END);
    long file_size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (file_size < 0) {
        LOG_ERR("Failed to get file size of %s\n", fname);
        fclose(f);
        return {nullptr, nullptr};
    }
    buf.resize(file_size);

    size_t n_read = fread(buf.data(), 1, file_size, f);
    fclose(f);
    if (n_read != (size_t)file_size) {
        LOG_ERR("Failed to read entire file %s", fname);
        return {nullptr, nullptr};
    }

    return mtmd_helper_bitmap_init_impl(ctx, fname, buf.data(), buf.size(), placeholder, opt);
}

//
// Video input helpers
//

// MSVC deprecates strdup(), use a std::string version directly
static char * mtmd_strdup(const std::string & s) {
    size_t n = s.size() + 1;
    char * p = (char *) malloc(n);
    if (p) {
        memcpy(p, s.c_str(), n);
    }
    return p;
}

mtmd_helper_video_seq::~mtmd_helper_video_seq() {
    mtmd_bitmap_free(pending_frame);
}

int32_t mtmd_helper_video_seq::ts_per_n_frames() const {
    return tmpl == MTMD_VIDEO_TEMPLATE_QWEN3VL ? 2 : 0;
}

void mtmd_helper_video_seq::configure(const mtmd_video_config & cfg, const mtmd_helper_video_stream_info & src, float fps_target_arg) {
    tmpl = cfg.tmpl;
    uint32_t width  = src.width;
    uint32_t height = src.height;
    float duration  = src.duration;
    if (duration < 0.0f && src.n_frames > 0) {
        duration = (float)src.n_frames / src.fps;
    }

    // the model's recommended sampling rate wins over the generic default
    fps_target = cfg.fps > 0.0f ? cfg.fps
               : fps_target_arg > 0.0f ? fps_target_arg : src.fps;

    if (cfg.n_frames > 0 && duration > 0.0f) {
        const int32_t n = cfg.n_frames;
        target_frames = n;
        fps_target    = (float) n / duration;

        const int32_t last = n > 1 && src.n_frames > 1 ? src.n_frames - 1 : 0;
        frame_indices.resize(n);
        const double step = n > 1 ? (double) last / (n - 1) : 0.0;
        for (int32_t i = 0; i < n; i++) {
            frame_indices[i] = (int32_t) std::nearbyint(i * step);
        }
        src_fps      = src.fps;
        n_src_frames = src.n_frames;

        if (cfg.frame_width > 0 && cfg.frame_height > 0 &&
                (cfg.frame_width != (int32_t) width || cfg.frame_height != (int32_t) height)) {
            out_width  = cfg.frame_width;
            out_height = cfg.frame_height;
        }
    }

    if (out_width > 0 && out_height > 0) {
        width  = (uint32_t) out_width;
        height = (uint32_t) out_height;
    }

    info.width    = width;
    info.height   = height;
    info.fps      = fps_target;
    LOG_DBG("%s: %ux%u fps=%.2f duration=%.2fs n_frames=%d target_frames=%d\n",
            __func__, width, height, fps_target, duration, src.n_frames, target_frames);
    info.n_frames = target_frames > 0 ? target_frames
                  : duration > 0.0f ? (int32_t)(duration * fps_target + 0.5f) : -1;
    frame_buf.resize((size_t)width * height * 3);
}

void mtmd_helper_video_seq::sample_by_index(const mtmd_helper_video_stream_info & src) {
    if (!frame_indices.empty() || src.fps <= 0.0f) {
        return;
    }
    const int32_t n_src = src.n_frames > 0 ? src.n_frames
                        : src.duration > 0.0f ? (int32_t) std::nearbyint(src.duration * src.fps) : 0;
    if (info.n_frames <= 0 || n_src <= 0) {
        // unknown length: keep every frame
        fps_target = src.fps;
        info.fps   = src.fps;
        return;
    }
    frame_indices.resize(info.n_frames);
    for (int32_t i = 0; i < info.n_frames; i++) {
        frame_indices[i] = std::min(n_src - 1, (int32_t) ((double) i * src.fps / fps_target));
    }
    src_fps      = src.fps;
    n_src_frames = n_src;
}

mtmd_bitmap * mtmd_helper_video_seq::read_next_frame() {
    if (!src_alive) return nullptr;

    if (!frame_indices.empty()) {
        if (next_index >= frame_indices.size()) {
            return nullptr;
        }
        // skip to the wanted source frame; a repeated index reuses the frame in frame_buf
        const int32_t want = frame_indices[next_index];
        while (src_frame <= want) {
            if (!(src_frame < want ? skip_raw_frame() : read_raw_frame())) {
                src_alive = false;
                return nullptr;
            }
            src_frame++;
        }
        next_index++;
    } else if (!read_raw_frame()) {
        src_alive = false;
        return nullptr;
    }

    LOG_DBG("%s: frame %d read OK\n", __func__, current_frame);
    mtmd_bitmap * frame = mtmd_bitmap_init(info.width, info.height, frame_buf.data());
    mtmd_bitmap_set_mergeable(frame, true);
    mtmd_bitmap_set_is_video(frame, true);
    if (!id.empty()) {
        // each frame gets a unique id in the form of {hash}+{frame}, so that it can be identified in cache
        std::string frame_id = id + "+" + std::to_string(current_frame);
        mtmd_bitmap_set_id(frame, frame_id.c_str());
    }
    current_frame++;
    return frame;
}

int32_t mtmd_helper_video_seq::read_next(mtmd_bitmap ** out_bitmap, char ** out_text) {
    *out_bitmap = nullptr;
    *out_text   = nullptr;

    if (!pending_text.empty()) {
        *out_text = mtmd_strdup(pending_text);
        pending_text.clear();
        return *out_text ? 0 : -2;
    }

    if (pending_frame) {
        *out_bitmap  = pending_frame;
        pending_frame = nullptr;
        return 0;
    }

    LOG_DBG("%s: proc_alive=%d start_emitted=%d current_frame=%d\n",
            __func__, (int)src_alive, (int)start_emitted, current_frame);

    if (!src_alive) {
        return (current_frame == 0) ? -2 : -1;
    }

    if (!start_emitted) {
        start_emitted = true;
        // model templates have no prompt prefix, the video begin/end tokens are added by mtmd_tokenize
        if (tmpl == MTMD_VIDEO_TEMPLATE_DEFAULT && !prompt_start.empty()) {
            *out_text = mtmd_strdup(prompt_start);
            return *out_text ? 0 : -2;
        }
    }

    mtmd_bitmap * frame = read_next_frame();
    if (!frame) {
        return -1;
    }

    const int32_t ts_per_n_frames = this->ts_per_n_frames();
    if (ts_per_n_frames > 0) {
        // emit the group timestamp before the group's first frame; the value is the
        // midpoint time of the group, matching HF processors that stamp each temporal group
        const int32_t idx = current_frame - 1; // read_next_frame() already incremented
        if (idx % ts_per_n_frames == 0) {
            char ts_buf[64];
            double ts_s = ((double)idx + 0.5*(double)(ts_per_n_frames - 1)) / info.fps;
            if (!frame_indices.empty()) {
                // stamp from the source frames; a short last group repeats its last frame
                const size_t first = idx;
                const size_t last  = std::min(first + ts_per_n_frames - 1, frame_indices.size() - 1);
                ts_s = (frame_indices[first] / src_fps + frame_indices[last] / src_fps) / 2.0;
            }
            snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", ts_s);
            pending_frame = frame;
            *out_text = mtmd_strdup(ts_buf);
            return *out_text ? 0 : -2;
        }
        *out_bitmap = frame;
        return 0;
    }

    *out_bitmap = frame;

    if (timestamp_interval_ms > 0) {
        // current_frame was already incremented by read_next_frame(); undo for elapsed calc
        float elapsed_ms = (float)(current_frame - 1) / info.fps * 1000.0f;
        if (elapsed_ms >= next_timestamp_ms) {
            char ts_buf[32];
            float elapsed_s = elapsed_ms / 1000.0f;
            int   minutes   = (int)(elapsed_s / 60);
            float seconds   = elapsed_s - minutes * 60.0f;
            snprintf(ts_buf, sizeof(ts_buf), "[%dm%.2fs]", minutes, seconds);
            pending_text = ts_buf;
            next_timestamp_ms += (float)timestamp_interval_ms;
        }
    }

    return 0;
}

struct mtmd_helper_video : mtmd_helper_video_seq {
    mtmd_helper_video_decoder dec   = {};
    void *                    state = nullptr;

    ~mtmd_helper_video() override {
        if (state) {
            dec.close(state);
        }
    }

    bool read_raw_frame() override {
        return dec.read_frame(state, frame_buf.data(), info.width, info.height);
    }

    bool skip_raw_frame() override {
        return dec.read_frame(state, nullptr, info.width, info.height);
    }

    bool start(const mtmd_helper_video_stream_info & src, float fps) {
        bool fps_picked = false;
        if (dec.start && !dec.start(state, info.width, info.height, fps, &fps_picked)) {
            LOG_ERR("%s: the video decoder failed to start\n", __func__);
            return false;
        }
        if (fps > 0.0f && !fps_picked) {
            sample_by_index(src);
        }
        return true;
    }

};

static const mtmd_helper_video_decoder * video_builtin_decoder() {
#ifdef MTMD_VIDEO
    return mtmd_helper_video_decoder_ffmpeg();
#else
    return nullptr;
#endif
}

static std::unique_ptr<mtmd_helper_video> video_open(const char * path, const unsigned char * buf, size_t len,
                                                     const mtmd_helper_video_init_params & params,
                                                     mtmd_helper_video_stream_info & src) {
    const mtmd_helper_video_decoder * dec = params.decoder;
    void * user_data = dec ? dec->user_data : nullptr;
    if (!dec) {
        dec = video_builtin_decoder();
        if (!dec) {
            LOG_ERR("%s: video is not supported in this build (MTMD_VIDEO is set to OFF) and no decoder is given\n", __func__);
            return nullptr;
        }
        user_data = const_cast<char *>(params.ffmpeg_bin_dir);
    }

    if (!dec->open || !dec->read_frame || !dec->close) {
        LOG_ERR("%s: the video decoder must have open, read_frame and close\n", __func__);
        return nullptr;
    }

    auto ctx = std::make_unique<mtmd_helper_video>();
    ctx->dec = *dec;

    src = {0, 0, 0.0f, -1, -1.0f, 0, 0};
    ctx->state = ctx->dec.open(user_data, path, buf, len, &src);
    if (!ctx->state || src.width == 0 || src.height == 0 || src.fps <= 0.0f) {
        LOG_ERR("%s: the video decoder failed to open the video\n", __func__);
        return nullptr;
    }
    if (params.no_pixel_aspect && src.stored_width > 0 && src.stored_height > 0) {
        src.width  = src.stored_width;
        src.height = src.stored_height;
    }
    return ctx;
}

static mtmd_helper_video * video_init(const mtmd_context * mctx, const char * path, const unsigned char * buf, size_t len,
                                      const mtmd_helper_video_init_params & params) {
    mtmd_helper_video_stream_info src;
    auto ctx = video_open(path, buf, len, params, src);
    if (!ctx) {
        return nullptr;
    }

    if (src.n_frames <= 0 && src.duration > 0.0f && src.fps > 0.0f) {
        // containers like WebM/VP9-in-MP4 may omit nb_frames while providing stream/format duration
        src.n_frames = (int32_t) std::nearbyint((double) src.duration * (double) src.fps);
    }
    ctx->timestamp_interval_ms = params.timestamp_interval_ms;
    ctx->configure(mtmd_get_video_config(mctx, src.width, src.height, src.n_frames, src.fps), src, params.fps_target);
    if (!ctx->start(src, ctx->frame_indices.empty() ? ctx->fps_target : 0.0f)) {
        return nullptr;
    }
    ctx->src_alive = true;
    return ctx.release();
}

static mtmd_bitmap * decode_still_image(const char * path, const unsigned char * buf, size_t len, bool placeholder,
                                        const mtmd_helper_video_init_params & params) {
    // an application's decoder may not read images, prefer the built-in one
    mtmd_helper_video_init_params still_params = params;
    if (video_builtin_decoder()) {
        still_params.decoder = nullptr;
    }
    mtmd_helper_video_stream_info src;
    auto vctx = video_open(path, buf, len, still_params, src);
    if (!vctx) {
        return nullptr;
    }
    if (placeholder) {
        return mtmd_bitmap_init(src.width, src.height, nullptr);
    }
    // still image: the fps filter would output no frame, so disable it
    vctx->configure({MTMD_VIDEO_TEMPLATE_DEFAULT, 0.0f, 0, 0, 0}, src, 0.0f);
    if (!vctx->start(src, 0.0f)) {
        return nullptr;
    }
    vctx->src_alive = true;
    mtmd_bitmap * frame = vctx->read_next_frame();
    if (frame) {
        mtmd_bitmap_set_mergeable(frame, false);
        mtmd_bitmap_set_is_video(frame, false);
    }
    return frame;
}

static void mtmd_helper_video_set_id(mtmd_helper_video * vctx, const std::string & id) {
    vctx->id = id;
}

int32_t mtmd_helper_get_media_meta(const unsigned char * buf, size_t len, mtmd_helper_init_opt opt, mtmd_helper_media_meta * out) {
    *out = {MTMD_HELPER_MEDIA_TYPE_UNKNOWN, 0, 0, -1.0f, -1};

    int nx, ny;
    if (wuffs_image_info_from_memory(buf, len, &nx, &ny)) {
        out->type   = MTMD_HELPER_MEDIA_TYPE_IMAGE;
        out->width  = (uint32_t) nx;
        out->height = (uint32_t) ny;
        return 0;
    }

    // webp (not read by Wuffs) and video go through the video decoder
    mtmd_helper_video_init_params params = opt.video_params;
    const bool is_webp = is_webp_file(buf, len);
    if (is_webp && video_builtin_decoder()) {
        params.decoder = nullptr; // see decode_still_image()
    }
    mtmd_helper_video_stream_info src;
    if (!video_open(nullptr, buf, len, params, src)) {
        return 1;
    }
    out->type   = is_webp ? MTMD_HELPER_MEDIA_TYPE_IMAGE : MTMD_HELPER_MEDIA_TYPE_VIDEO;
    out->width  = src.width;
    out->height = src.height;
    if (!is_webp) {
        out->duration = src.duration;
        out->n_frames = src.n_frames;
    }
    return 0;
}

mtmd_helper_video_init_params mtmd_helper_video_init_params_default() {
    return {
        /* fps_target             */ 4.0f,
        /* ffmpeg_bin_dir         */ nullptr,
        /* timestamp_interval_ms  */ 5000,
        /* decoder                */ nullptr,
        /* no_pixel_aspect        */ false,
    };
}

mtmd_helper_init_opt mtmd_helper_init_opt_default() {
    return {
        /* video_params        */ mtmd_helper_video_init_params_default(),
    };
}

mtmd_helper_video * mtmd_helper_video_init(
        const mtmd_context * mctx,
        const char * path,
        mtmd_helper_video_init_params params) {
    return video_init(mctx, path, nullptr, 0, params);
}

mtmd_helper_video * mtmd_helper_video_init_from_buf(
        const mtmd_context * mctx,
        const unsigned char * buf, size_t len,
        mtmd_helper_video_init_params params) {
    return video_init(mctx, nullptr, buf, len, params);
}

void mtmd_helper_video_free(mtmd_helper_video * ctx) {
    delete ctx;
}

mtmd_helper_video_info mtmd_helper_video_get_info(const mtmd_helper_video * ctx) {
    return ctx->info;
}

int32_t mtmd_helper_video_read_next(mtmd_helper_video * ctx,
        mtmd_bitmap ** out_bitmap, char ** out_text) {
    if (!ctx) return -2;
    return ctx->read_next(out_bitmap, out_text);
}

mtmd_helper_cap mtmd_helper_get_capabilities(const mtmd_context * mctx) {
    const bool vision = mctx && mtmd_support_vision(mctx);
    return { vision, vision && video_builtin_decoder() != nullptr };
}

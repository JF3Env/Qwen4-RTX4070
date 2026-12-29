#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    const char * path() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);

// Batched asynchronous page-cache row reader (Linux io_uring) for large read-only
// file-backed embedding tables (e.g. per_layer_tok_embd). Avoids private anonymous RAM
// duplication, mmap_lock contention, and per-page minor fault traps while preserving
// high queue-depth parallel reads on cold pages.
struct llama_file_row_reader {
    static constexpr size_t ASYNC_HEADER_BYTES = 64;
    static constexpr size_t ASYNC_SLOT_BYTES   = 16384; // up to 128 * 128 bytes (8 tokens x 16 PLE heads)
    static constexpr size_t ASYNC_BUF_BYTES    = ASYNC_HEADER_BYTES + 2 * ASYNC_SLOT_BYTES;

    llama_file_row_reader(const char * path, size_t base_offs);
    ~llama_file_row_reader();

    llama_file_row_reader(const llama_file_row_reader &) = delete;
    llama_file_row_reader & operator=(const llama_file_row_reader &) = delete;

    bool valid() const;
    bool read_rows(void * dst, size_t row_bytes, size_t row_stride, const int32_t * rows, size_t n_rows) const;

    // Async overlap path: submit non-blocking io_uring reads into a 2-slot pinned
    // device-mapped staging buffer and reap completions on a background thread while
    // layer 0 runs on the GPU.
    bool   init_async(void * mapped_host_buf, size_t buf_size);
    void * async_host_base() const;
    bool   submit_async(size_t row_bytes, size_t row_stride, const int32_t * rows, size_t n_rows) const;
    void   wait_async() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

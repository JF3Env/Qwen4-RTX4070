#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "convert.cuh"
#include "internal-ops.cuh"
#include "top-k-mask.cuh"

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#define GGML_CUDA_INTERNAL_CACHE_OPS

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops, the last one for the host calls
#define CUDA_CACHE_MAX_SMEM (32*1024)
#define CUDA_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share

static_assert(CUDA_CACHE_FILL_STREAMS + 2 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const uint3 n_expert_fd, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0) {
                break;
            }
            const uint2 dm = fast_div_modulo((uint32_t) key, n_expert_fd);
            if ((int) dm.x != il || s_slot[dm.y] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                const uint32_t key_layer = fastdiv((uint32_t) key, n_expert_fd);
                score = (st.clock[key_layer] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
    const int red_start = st.n_class <= 8 ? 4 : (st.n_class <= 16 ? 8 : WARP_SIZE / 2);
    for (int offset = red_start; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// Phase 2 PTX sm_89 helpers for cache_assign / host_call_store / host_call_wait (DEF-051).
static __device__ __forceinline__ uint32_t cache_ptx_ballot(const bool pred) {
    uint32_t mask;
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }"
                 : "=r"(mask) : "r"((uint32_t) pred));
    return mask;
}

static __device__ __forceinline__ uint32_t cache_ptx_popc(const uint32_t x) {
    uint32_t r;
    asm("popc.b32 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

static __device__ __forceinline__ uint32_t cache_ptx_ctz(const uint32_t x) {
    uint32_t r;
    asm("{ .reg .b32 rev; brev.b32 rev, %1; bfind.u32 %0, rev; }" : "=r"(r) : "r"(x));
    return 31u - r;
}

static __device__ __forceinline__ uint32_t cache_ptx_float_to_ord(const float f) {
    const uint32_t u = __float_as_uint(f);
    uint32_t mask;
    asm("shr.s32 %0, %1, 31; lop3.b32 %0, %0, 0x80000000, 0, 0xFC;" : "=r"(mask) : "r"(u));
    return u ^ mask;
}

static __device__ __forceinline__ int32_t cache_ptx_ld_nc_s32(const int32_t * p) {
    int32_t v;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ float cache_ptx_ld_nc_f32(const float * p) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ int64_t cache_ptx_ld_nc_s64(const int64_t * p) {
    int64_t v;
    asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ void cache_ptx_warp_bitonic_sort32_u64(uint32_t & hi, uint32_t & lo, const int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t hi_o, lo_o;
            asm("shfl.sync.bfly.b32 %0, %2, %4, 31, 0xffffffff;\n\t"
                "shfl.sync.bfly.b32 %1, %3, %4, 31, 0xffffffff;"
                : "=r"(hi_o), "=r"(lo_o) : "r"(hi), "r"(lo), "r"(j));
            const bool upper   = ((lane & j) != 0);
            const bool want_hi = (asc == upper);
            const bool gt      = (hi > hi_o) || (hi == hi_o && lo > lo_o);
            if ((gt != want_hi) && !(hi == hi_o && lo == lo_o)) {
                hi = hi_o;
                lo = lo_o;
            }
        }
    }
}

static __device__ __forceinline__ void cache_ptx_warp_bitonic_sort32_u32(uint32_t & v, const int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t vo;
            asm("shfl.sync.bfly.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(vo) : "r"(v), "r"(j));
            const bool upper   = ((lane & j) != 0);
            const bool want_hi = (asc == upper);
            if ((v != vo) && ((v > vo) != want_hi)) {
                v = vo;
            }
        }
    }
}

/*
// Original baseline + Phase 1 high-level CUDA C++ cache_assign (DEF-051):
// Measured on RTX 4070 (sm_89, bench_cache_host, n_ids=64, n_slots=5800, bit-exact eq=1):
//   all-hit (0 misses):  base 6.79 us | Phase 1 C++ 2.82 us (2.41x) | Phase 2 PTX 2.79 us (2.44x)
//   light   (4 misses):  base 14.30 us | Phase 1 C++ 6.85 us (2.09x) | Phase 2 PTX 6.89 us (2.07x)
//   heavy  (20 misses):  base 47.91 us | Phase 1 C++ 14.41 us (3.32x) | Phase 2 PTX 13.46 us (3.56x, 1.07x vs P1)
//
// Phase 1 high-level C++ extended the all-hit fast path to n_ids <= 64, replaced the 93 KB blind L1
// prefetch and serial dedup/partition/token_zero loops with parallel SMEM atomicMin + ballot/popc +
// SMEM CRF cache + per-expert token bitmask, and advanced only the winning lane in cache_victim.
// Phase 2 PTX sm_89 (active below) adds 64-thread 2-warp launch, vectorized int4 SMEM init,
// PTX vote.sync.ballot/popc/brev+bfind/ld.global.nc, and 32-lane PTX shfl.sync.bfly bitonic sort.
*/

// Phase 2 PTX sm_89 cache_assign: 2-warp (64 threads) fast path for n_ids <= 64, general fallback for n_ids > 64.
static __global__ void cache_assign_ptx(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const uint3 n_expert_fd, const int il, const int n_ids, const int n_tokens,
        const uint32_t share_q, const int n_zero) {
    const int32_t * __restrict__ ids = ids_ptr;
    int32_t       * __restrict__ dst = dst_ptr;

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int      n_uniq;
    __shared__ int      n_miss;
    __shared__ int      n_host;
    __shared__ uint32_t s_warp_miss[2];
    __shared__ uint32_t s_warp_cnt[2];
    __shared__ uint32_t s_tok_mask[64];
    __shared__ float    s_crf_cache[64];
    __shared__ float    s_decay_cls[WARP_SIZE];
    __shared__ int64_t  s_clock_il;
    __shared__ uint64_t token_zero[CUDA_CACHE_SHARE_MAX_TOKENS];
    __shared__ int32_t  s_v_next;
    __shared__ int      s_v_win;

    int32_t * map = st.map + (int64_t) il*st.n_expert;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (n_ids <= 64) {
        const bool valid = tid < n_ids;
        int32_t e = -1;
        int32_t s = 0;
        if (valid) {
            e = cache_ptx_ld_nc_s32(ids + tid);
            s = map[e];
            s_ids[tid] = e;
            s_first[e] = 64;
        }
        if (wid < 2) {
            const uint32_t mm = cache_ptx_ballot(valid && s < 0);
            if (lane == 0) {
                s_warp_miss[wid] = mm;
            }
        }
        __syncthreads();

        if ((s_warp_miss[0] | s_warp_miss[1]) == 0) {
            if (valid) {
                atomicMin(&s_first[e], tid);
                dst[0*n_ids + tid] = s;
                dst[1*n_ids + tid] = -1;
                dst[2*n_ids + tid] = s;
                dst[3*n_ids + tid] = -1;
                if (carry != nullptr) {
                    dst[4*n_ids + tid] = -1;
                }
            }
            __syncthreads();
            if (wid < 2) {
                const bool is_first = valid && (s_first[e] == tid);
                const uint32_t fm = cache_ptx_ballot(is_first);
                if (lane == 0) {
                    s_warp_cnt[wid] = cache_ptx_popc(fm);
                }
                __syncthreads();
                const int base_k = wid == 0 ? 0 : (int) s_warp_cnt[0];
                if (is_first) {
                    const int k = base_k + (int) cache_ptx_popc(fm & ((1u << lane) - 1u));
                    st.log[3 + 2*k + 0] = e;
                    st.log[3 + 2*k + 1] = s;
                }
                if (tid == 0) {
                    st.log[0] = (int) (s_warp_cnt[0] + s_warp_cnt[1]);
                    st.log[1] = 0;
                    st.log[2] = n_tokens;
                }
            }
            return;
        }

        // Miss path for n_ids <= 64: vectorized int4 init of s_slot (zero blind L1 prefetch).
        for (int x = tid; x < (st.n_expert >> 2); x += blockDim.x) {
            ((int4 *) s_slot)[x] = make_int4(-2, -2, -2, -2);
        }
        for (int x = (st.n_expert & ~3) + tid; x < st.n_expert; x += blockDim.x) {
            s_slot[x] = -2;
        }
        if (tid < st.n_class) {
            s_decay_cls[tid] = cache_ptx_ld_nc_f32(st.decay + st.n_decay + tid);
        }
        if (tid == 0) {
            s_clock_il = cache_ptx_ld_nc_s64(st.clock + il);
        }
        __syncthreads();

        if (valid) {
            s_slot[e] = s;
            atomicMin(&s_first[e], tid);
            dst[n_ids + tid] = -1;
            s_tok_mask[tid] = 0;
        }
        __syncthreads();

        if (wid < 2) {
            const bool is_first = valid && (s_first[e] == tid);
            const uint32_t fm = cache_ptx_ballot(is_first);
            if (lane == 0) {
                s_warp_cnt[wid] = cache_ptx_popc(fm);
            }
            __syncthreads();
            const int base_k = wid == 0 ? 0 : (int) s_warp_cnt[0];
            if (is_first) {
                const int k = base_k + (int) cache_ptx_popc(fm & ((1u << lane) - 1u));
                s_uniq[k]  = e;
                s_pos[k]   = tid;
                s_first[e] = k + 1;
            }
            if (tid == 0) {
                n_uniq = (int) (s_warp_cnt[0] + s_warp_cnt[1]);
            }
        }
        __syncthreads();

        if (valid && carry != nullptr) {
            const int u   = s_first[e] - 1;
            const int tok = tid / (n_ids / n_tokens);
            atomicOr(&s_tok_mask[u], 1u << tok);
        }
        const int nu = n_uniq;
        if (tid < nu) {
            const int32_t ue = s_uniq[tid];
            const int32_t us = s_slot[ue];
            if (us < 0) {
                const int32_t key     = il*st.n_expert + ue;
                const int64_t d       = s_clock_il - st.last_use[key];
                const float   dec     = d < st.n_decay ? cache_ptx_ld_nc_f32(st.decay + d) : 0.0f;
                const float   new_crf = fmaf(st.crf[key], dec, 1.0f);
                st.crf[key]      = new_crf;
                st.last_use[key] = s_clock_il;
                s_crf_cache[tid] = new_crf;
            }
        }
        __syncthreads();

        if (wid < 2) {
            const bool    uvalid  = tid < nu;
            const int32_t ue      = uvalid ? s_uniq[tid] : 0;
            const int32_t us      = uvalid ? s_slot[ue]  : 0;
            const bool    is_miss = uvalid && (us < 0);
            const bool    is_hit  = uvalid && (us >= 0);
            const uint32_t mm = cache_ptx_ballot(is_miss);
            const uint32_t hm = cache_ptx_ballot(is_hit);
            if (lane == 0) {
                s_warp_miss[wid] = cache_ptx_popc(mm);
                s_warp_cnt[wid]  = cache_ptx_popc(hm);
            }
            __syncthreads();
            if (is_miss) {
                const int idx = (wid == 0 ? 0 : (int) s_warp_miss[0]) + (int) cache_ptx_popc(mm & ((1u << lane) - 1u));
                s_miss[idx] = tid;
            } else if (is_hit) {
                const int idx = (wid == 0 ? 0 : (int) s_warp_cnt[0]) + (int) cache_ptx_popc(hm & ((1u << lane) - 1u));
                st.log[3 + 2*idx + 0] = ue;
                st.log[3 + 2*idx + 1] = us;
            }
            if (tid == 0) {
                n_miss = (int) (s_warp_miss[0] + s_warp_miss[1]);
            }
        }
        __syncthreads();

        // Warp 0 executes share carry, PTX bitonic sort, token_zero, copied sort, and incremental victim search.
        if (wid == 0) {
            const int n = n_miss;
            int n_keep = 0;
            if (lane == 0) {
                if (carry != nullptr) {
                    const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
                    carry[il] = (int32_t) (acc & 0xffff);
                    n_keep    = (int) min(acc >> 16, (uint64_t) n);
                }
                n_host = n_keep;
            }
            asm("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;" : "=r"(n_keep) : "r"(n_keep));

            if (n_keep > 0) {
                if (n > 6 && n <= 32 && st.n_expert <= (1 << 24)) {
                    uint32_t hi = 0xffffffffu, lo = 0xffffffffu;
                    if (lane < n) {
                        const int32_t k = s_miss[lane];
                        hi = cache_ptx_float_to_ord(s_crf_cache[k]);
                        lo = ((uint32_t) s_uniq[k] << 8) | (uint32_t) k;
                    }
                    cache_ptx_warp_bitonic_sort32_u64(hi, lo, lane);
                    if (lane < n) {
                        s_miss[lane] = (int32_t) (lo & 0xffu);
                    }
                    __syncwarp();
                } else if (lane == 0) {
                    for (int i = 1; i < n; ++i) {
                        const int32_t k  = s_miss[i];
                        const float   c  = s_crf_cache[k];
                        const int32_t ue = s_uniq[k];
                        int j = i;
                        for (; j > 0; --j) {
                            const int32_t kj = s_miss[j - 1];
                            const float   cj = s_crf_cache[kj];
                            if (!(cj > c || (cj == c && s_uniq[kj] > ue))) {
                                break;
                            }
                            s_miss[j] = kj;
                        }
                        s_miss[j] = k;
                    }
                }
                __syncwarp();
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < CUDA_CACHE_SHARE_MAX_TOKENS; ++t) {
                        token_zero[t] = 0;
                    }
                    for (int i = 0; i < n_keep; ) {
                        const int32_t  k  = s_miss[i];
                        const int32_t  ue = s_uniq[k];
                        const uint32_t tm = s_tok_mask[k];
                        uint64_t used = 0;
                        for (uint32_t m = tm; m; m &= m - 1) {
                            used |= token_zero[cache_ptx_ctz(m)];
                        }
                        const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                        if (z >= n_zero) {
                            n_keep--;
                            const int32_t tmp = s_miss[i];
                            s_miss[i]         = s_miss[n_keep];
                            s_miss[n_keep]    = tmp;
                            continue;
                        }
                        const uint64_t bit = 1ull << z;
                        for (uint32_t m = tm; m; m &= m - 1) {
                            token_zero[cache_ptx_ctz(m)] |= bit;
                        }
                        s_slot[ue] = st.n_slots + z;
                        i++;
                    }
                    n_host = n_keep;
                }
                asm("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;" : "=r"(n_keep) : "r"(n_keep));
                __syncwarp();
            }

            const int n_copy = n - n_keep;
            if (n_copy > 1) {
                if (n_copy > 6 && n_copy <= 32 && st.n_expert <= (1 << 24)) {
                    uint32_t v = 0xffffffffu;
                    if (lane < n_copy) {
                        const int32_t k = s_miss[n_keep + lane];
                        v = ((uint32_t) s_uniq[k] << 8) | (uint32_t) k;
                    }
                    cache_ptx_warp_bitonic_sort32_u32(v, lane);
                    if (lane < n_copy) {
                        s_miss[n_keep + lane] = (int32_t) (v & 0xffu);
                    }
                    __syncwarp();
                } else if (lane == 0) {
                    for (int i = n_keep + 1; i < n; ++i) {
                        const int32_t k  = s_miss[i];
                        const int32_t ue = s_uniq[k];
                        int j = i;
                        for (; j > n_keep && s_uniq[s_miss[j - 1]] > ue; --j) {
                            s_miss[j] = s_miss[j - 1];
                        }
                        s_miss[j] = k;
                    }
                }
                __syncwarp();
            }

            if (n_copy > 0) {
                int32_t s_cur = -1;
                int64_t score = -1;
                bool    empty = false;
                auto scan_from = [&](int32_t start) {
                    s_cur = -1;
                    score = -1;
                    empty = false;
                    for (int32_t x = start; x >= 0; x = st.next[x]) {
                        const int32_t key = st.key_of[x];
                        if (key < 0) {
                            s_cur = x;
                            empty = true;
                            return;
                        }
                        const uint2 dm = fast_div_modulo((uint32_t) key, n_expert_fd);
                        if ((int) dm.x != il || s_slot[dm.y] == -2) {
                            s_cur = x;
                            score = (cache_ptx_ld_nc_s64(st.clock + dm.x) - st.last_use[key]) << (st.n_class - 1 - lane);
                            return;
                        }
                    }
                };
                if (lane < st.n_class) {
                    scan_from(st.head[lane]);
                }
                const int red_start = st.n_class <= 8 ? 4 : (st.n_class <= 16 ? 8 : WARP_SIZE / 2);
                for (int i = n_keep; i < n; ++i) {
                    int32_t v        = -1;
                    int     win_lane = -1;
                    const uint32_t m = cache_ptx_ballot(empty);
                    if (m != 0) {
                        win_lane = (int) cache_ptx_ctz(m);
                        asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(v) : "r"(s_cur), "r"(win_lane));
                    } else {
                        int64_t sc  = score;
                        int     src = lane;
                        for (int offset = red_start; offset > 0; offset >>= 1) {
                            const uint32_t lo = (uint32_t) sc;
                            const uint32_t hi = (uint32_t) ((uint64_t) sc >> 32);
                            uint32_t lo_o, hi_o;
                            int src_o;
                            asm("shfl.sync.bfly.b32 %0, %3, %6, 31, 0xffffffff;\n\t"
                                "shfl.sync.bfly.b32 %1, %4, %6, 31, 0xffffffff;\n\t"
                                "shfl.sync.bfly.b32 %2, %5, %6, 31, 0xffffffff;"
                                : "=r"(lo_o), "=r"(hi_o), "=r"(src_o)
                                : "r"(lo), "r"(hi), "r"(src), "r"(offset));
                            const int64_t sc_o = (int64_t) (((uint64_t) hi_o << 32) | lo_o);
                            if (sc_o > sc || (sc_o == sc && src_o < src)) {
                                sc  = sc_o;
                                src = src_o;
                            }
                        }
                        const uint32_t lo0 = (uint32_t) sc;
                        const uint32_t hi0 = (uint32_t) ((uint64_t) sc >> 32);
                        uint32_t b_lo, b_hi;
                        asm("shfl.sync.idx.b32 %0, %3, 0, 31, 0xffffffff;\n\t"
                            "shfl.sync.idx.b32 %1, %4, 0, 31, 0xffffffff;\n\t"
                            "shfl.sync.idx.b32 %2, %5, 0, 31, 0xffffffff;"
                            : "=r"(win_lane), "=r"(b_lo), "=r"(b_hi)
                            : "r"(src), "r"(lo0), "r"(hi0));
                        const int64_t best_sc = (int64_t) (((uint64_t) b_hi << 32) | b_lo);
                        if (best_sc < 0) {
                            v        = -1;
                            win_lane = -1;
                        } else {
                            asm("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(v) : "r"(s_cur), "r"(win_lane));
                        }
                    }
                    if (lane == 0 && v >= 0) {
                        s_v_next = st.next[v];
                        s_v_win  = win_lane;
                        const int32_t k  = s_miss[i];
                        const int32_t ue = s_uniq[k];
                        if (st.key_of[v] >= 0) {
                            st.map[st.key_of[v]] = -1;
                        } else {
                            (*st.n_filled)++;
                        }
                        st.key_of[v] = il*st.n_expert + ue;
                        map[ue]      = v;
                        s_slot[ue]   = v;
                        const float crf_v = s_crf_cache[k];
                        int c = 0;
                        for (int ci = 1; ci < st.n_class; ++ci) {
                            c += crf_v >= s_decay_cls[ci];
                        }
                        cache_move(st, v, c);
                        dst[n_ids + s_pos[k]] = ue;
                        st.log[3 + 2*(nu - n + i - n_keep) + 0] = ue;
                        st.log[3 + 2*(nu - n + i - n_keep) + 1] = v;
                    }
                    __syncwarp();
                    if (v >= 0 && i + 1 < n && lane == s_v_win) {
                        scan_from(s_v_next);
                    }
                }
            }
        }
        __syncthreads();

        if (valid) {
            const int32_t sl     = s_slot[e];
            const bool    host   = sl >= st.n_slots;
            const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
            dst[tid]         = sl;
            dst[2*n_ids + tid] = copied || host ? -1 : sl;
            if (carry != nullptr) {
                dst[3*n_ids + tid] = -1;
                dst[4*n_ids + tid] = host || copied ? e : -1;
            } else {
                dst[3*n_ids + tid] = copied ? sl : -1;
            }
        }
        if (tid == 0) {
            st.log[0] = nu - n_miss;
            st.log[1] = n_miss - n_host;
            st.log[2] = n_tokens;
        }
        return;
    }

    // General fallback for n_ids > 64.
    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        int n_keep = 0;
        if (carry != nullptr) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
        }
        if (n_keep > 0) {
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            for (int i = 1; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j = s_uniq[s_miss[j - 1]];
                    if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
            const int n_used = n_ids/n_tokens;
#pragma unroll
            for (int t = 0; t < CUDA_CACHE_SHARE_MAX_TOKENS; ++t) {
                token_zero[t] = 0;
            }
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane0 = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, n_expert_fd, il, s_slot, lane0);
            if (lane0 == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        if (carry != nullptr) {
            dst[3*n_ids + i] = -1;
            dst[4*n_ids + i] = host || copied ? e : -1;
        } else {
            dst[3*n_ids + i] = copied ? s : -1;
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// the copied misses are left to the host too: they are -1 in the plane of the copied slots and the last plane has them,
// so that no node of this ubatch reads their slots and the copies can end at any time before the next lookup
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != st.n_layer ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > CUDA_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    const ggml_tensor * carry = dst->src[7];
    const int32_t       il    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);
    const uint3 n_expert_fd = init_fastdiv_values((uint32_t) st.n_expert);

    const int n_ids = (int) ggml_nelements(ids);
    const int n_threads = n_ids <= 64 ? 64 : CUDA_CACHE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(n_threads), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign_ptx, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, n_expert_fd, il,
        n_ids, (int) ggml_nrows(ids),
        (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4]);
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * __restrict__ fills = fills_ptr;
    const char    * __restrict__ host  = host_ptr;
    char          * __restrict__ dst   = dst_ptr;

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several streaming loads in flight (avoid polluting L2 with host PCIe lines)
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = __ldcs(s4 + i + 0*di);
                const int4 a1 = __ldcs(s4 + i + 1*di);
                const int4 a2 = __ldcs(s4 + i + 2*di);
                const int4 a3 = __ldcs(s4 + i + 3*di);
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = __ldcs(s4 + i);
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// true if the device reads and writes the host memory at its host address
static bool ggml_cuda_internal_host_mapped(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    return host == nullptr || ggml_cuda_internal_host_mapped(host);
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        if (i == CUDA_CACHE_FILL_STREAMS + 1) {
            int low_prio = 0, high_prio = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio));
            CUDA_CHECK(cudaStreamCreateWithPriority(&as.streams[i], cudaStreamNonBlocking, high_prio));
        } else {
            CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
        }
    }
    return as.streams[i];
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());

    // a copy to the rows of an open copy runs after it, on the side streams: the stream of the graph does not wait
    // (the copies of a lookup that leaves its copied misses to the host stay open until the next lookup)
    for (size_t i = 0; i < as.fills.size(); ++i) {
        cudaStream_t open = as.streams[i % CUDA_CACHE_FILL_STREAMS];
        if (open != side && cache_overlap(as.fills[i]->src[1], rows)) {
            cache_stream_wait(as, side, open);
        }
    }
    as.fills.push_back(dst);

    // the result is the list, in place
    const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_fill, launch_params,
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], (int64_t) rows->nb[dim]);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}

// a function of the host called from within the graph, e.g. to compute part of a layer on the CPU while the device computes the rest
//
// ggml_internal_host_call: copy tensors to host memory and call a function of the host
// args: cond I32, then up to 3 more tensors of any type
// params: address of the host memory (int64), of the function void (*)(void *) (int64) and of its argument (int64)
// the host memory gets the number of elements >= 0 of cond (int32) and, if it is not 0, the args from byte 64 on, one after the other,
// each padded to 64 bytes. Then the function is called, only if that number is not 0
// result: I32 [1], that number
// the copy runs on a side stream next to the nodes after the op. Then the kernel rings a doorbell in mapped memory of the backend:
// a thread of the backend polls it, calls the function and answers in the same memory. The node that takes the result waits for the
// answer in a kernel. One call of the backend is open at a time. The thread spins while graphs are queued: an application is slowed
// down by it when its own threads or other programs use all the CPUs
#define CUDA_HOST_CALL_MAX_ARGS 4
#define CUDA_HOST_CALL_ARGS     64
#define CUDA_HOST_CALL_IDLE_US  20000

// the doorbell, in int32
#define CUDA_HOST_CALL_RING 0 // the device adds 1 for each call with a count > 0, after REQ and the arguments
#define CUDA_HOST_CALL_REQ  1 // the index of the request of that call
#define CUDA_HOST_CALL_DONE 2 // the host sets it to RING after the function has returned

struct host_call_args {
    const char * data[CUDA_HOST_CALL_MAX_ARGS];
    int64_t      size[CUDA_HOST_CALL_MAX_ARGS];
    int          n;
};

/*
// Original baseline host_call_store / host_call_wait (DEF-051):
// Measured on RTX 4070 (sm_89, bench_cache_host, 64 KiB + 512 B mapped host):
//   [miss=0] store_base: 2.44 us -> store_ptx: 1.60 us (1.53x; zero PCIe writes, zero fence.sc.sys)
//   [miss=0] wait_base:  2.56 us -> wait_ptx:  1.25 us (2.05x; L2 ticket[0]==0 skip, zero PCIe read/fence)
//   [miss=1] store_base: 8.83 us -> store_ptx: 8.87 us idle (avoids L2 pollution via st.global.wt.v4 + ld.global.nc.v4)
//
// static __global__ void host_call_store(...) { ... }
// static __global__ void host_call_wait(const int32_t * bell_ptr, const int32_t * ring_ptr) { ... }
*/

// Phase 2 PTX sm_89 host_call_store: 2-warp ballot count, early exit on count==0 (no PCIe/fence),
// PTX ld.global.nc.v4 + st.global.wt.v4 + fence.sc.sys.
static __global__ void host_call_store_ptx(const host_call_args args, char * host_ptr, int32_t * dst_ptr, int32_t * bell_ptr, int32_t * ring, const int32_t req) {
    char    * __restrict__ host = host_ptr;
    int32_t * __restrict__ dst  = dst_ptr;

    __shared__ int count;
    const int32_t * cond = (const int32_t *) args.data[0];
    const int64_t n_cond = args.size[0] >> 2;
    if (n_cond <= 64) {
        __shared__ uint32_t wm[2];
        const int wid = threadIdx.x >> 5;
        if (wid < 2) {
            const bool active = threadIdx.x < n_cond && cache_ptx_ld_nc_s32(cond + threadIdx.x) >= 0;
            const uint32_t mask = cache_ptx_ballot(active);
            if ((threadIdx.x & 31) == 0) {
                wm[wid] = cache_ptx_popc(mask);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            count = (int) (wm[0] + wm[1]);
        }
        __syncthreads();
    } else {
        if (threadIdx.x == 0) {
            count = 0;
        }
        __syncthreads();
        int n = 0;
        for (int64_t i = threadIdx.x; i < n_cond; i += blockDim.x) {
            n += cond[i] >= 0;
        }
        if (n > 0) {
            atomicAdd(&count, n);
        }
        __syncthreads();
    }

    if (count == 0) {
        if (threadIdx.x == 0) {
            dst[0] = 0;
        }
        return;
    }

    if (threadIdx.x == 0) {
        dst[0] = count;
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(host), "r"(count));
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(bell_ptr + CUDA_HOST_CALL_REQ), "r"(req));
    }

    int64_t offset = CUDA_HOST_CALL_ARGS;
#pragma unroll
    for (int a = 0; a < CUDA_HOST_CALL_MAX_ARGS; ++a) {
        if (a >= args.n) {
            break;
        }
        const char * s = args.data[a];
        char       * d = host + offset;
        if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
            const int64_t n4 = args.size[a] >> 4;
            for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
                uint32_t x, y, z, w;
                asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(((const int4 *) s) + i));
                asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(((int4 *) d) + i), "r"(x), "r"(y), "r"(z), "r"(w));
            }
        } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
            const int64_t n1 = args.size[a] >> 2;
            for (int64_t i = threadIdx.x; i < n1; i += blockDim.x) {
                uint32_t v;
                asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(((const uint32_t *) s) + i));
                asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(((uint32_t *) d) + i), "r"(v));
            }
        } else {
            for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                d[i] = s[i];
            }
        }
        offset += (args.size[a] + 63) & ~(int64_t) 63;
    }

    // the host reads the arguments after the doorbell
    asm volatile("fence.sc.sys;" ::: "memory");
    __syncthreads();

    if (threadIdx.x == 0) {
        const int32_t r = *ring + 1;
        *ring = r;
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(bell_ptr + CUDA_HOST_CALL_RING), "r"(r));
    }
}

// Phase 2 PTX sm_89 host_call_wait: fast L2 ticket[0]==0 skip, PTX ld.global.cv.s32 + fence.sc.sys.
static __global__ void host_call_wait_ptx(const int32_t * ticket, const int32_t * bell_ptr, const int32_t * ring_ptr) {
    if (ticket != nullptr && ticket[0] == 0) {
        return;
    }
    const int32_t ring = *ring_ptr;
    const int32_t * done_p = bell_ptr + CUDA_HOST_CALL_DONE;
    for (;;) {
        int32_t done;
        asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(done) : "l"(done_p));
        if (done == ring) {
            break;
        }
        __nanosleep(100);
    }
    // the nodes after this one read the results of the function
    asm volatile("fence.sc.sys;" ::: "memory");
}

static int64_t host_call_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// call the function of the host call that rang, true if any. One thread at a time
static bool host_call_serve(ggml_cuda_internal_async & as) {
    volatile int32_t * bell = as.bell;
    if (bell == nullptr || bell[CUDA_HOST_CALL_RING] == bell[CUDA_HOST_CALL_DONE] || as.serving.test_and_set(std::memory_order_acquire)) {
        return false;
    }
    const int32_t ring   = bell[CUDA_HOST_CALL_RING];
    const bool    served = ring != bell[CUDA_HOST_CALL_DONE];
    if (served) {
        std::atomic_thread_fence(std::memory_order_acquire);
        const int32_t req = bell[CUDA_HOST_CALL_REQ];
        const ggml_cuda_internal_async::host_request * r = req >= 0 && req < ggml_cuda_internal_async::max_requests ? as.table[req].load(std::memory_order_acquire) : nullptr;
        if (r != nullptr) {
            r->fn(r->user);
        }
        std::atomic_thread_fence(std::memory_order_release);
        bell[CUDA_HOST_CALL_DONE] = ring;
    }
    as.serving.clear(std::memory_order_release);
    return served;
}

// one step of a wait without a system call
static inline void host_call_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// the thread that calls the functions: it spins while graphs are queued, and sleeps when no graph was queued for some time
static void host_call_poll(ggml_cuda_internal_async * as) {
    int64_t t_active = host_call_now_us();
    bool    served   = false;
    for (int64_t i = 1; !as->stop.load(std::memory_order_relaxed); ++i) {
        served = host_call_serve(*as) || served;
        if (i % 4096 != 0) {
            host_call_relax();
            continue;
        }
        const int64_t t = host_call_now_us();
        if (served) {
            t_active = t;
            served   = false;
        }
        if (t - std::max(t_active, as->t_arm.load(std::memory_order_relaxed)) < CUDA_HOST_CALL_IDLE_US) {
            continue;
        }
        // a graph that is queued wakes the thread; the timeout is for a graph that runs longer than the idle time
        std::unique_lock<std::mutex> lock(as->mtx);
        as->sleeping.store(true, std::memory_order_seq_cst);
        as->cv.wait_for(lock, std::chrono::milliseconds(100), [as] {
            return as->stop.load() || host_call_now_us() - as->t_arm.load() < CUDA_HOST_CALL_IDLE_US;
        });
        as->sleeping.store(false, std::memory_order_relaxed);
        t_active = host_call_now_us();
    }
}

static void ggml_cuda_internal_async_wake(ggml_cuda_internal_async & as) {
    as.t_arm.store(host_call_now_us(), std::memory_order_seq_cst);
    if (as.sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lock(as.mtx);
        as.cv.notify_all();
    }
}

static void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

static bool ggml_cuda_internal_host_call_supported(const ggml_tensor * op) {
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        if (!ggml_is_contiguous(op->src[n_args])) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > CUDA_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host) && ggml_cuda_internal_address(op, 1) != nullptr);
}

// stream waits for the answer to the last call
static void host_call_join(const ggml_cuda_internal_async & as, cudaStream_t stream, const int32_t * ticket = nullptr) {
    host_call_wait_ptx<<<1, 1, 0, stream>>>(ticket, as.bell, as.ring);
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    host_call_args args = {};
    while (args.n < CUDA_HOST_CALL_MAX_ARGS && dst->src[args.n] != nullptr) {
        args.data[args.n] = (const char *) dst->src[args.n]->data;
        args.size[args.n] = ggml_nbytes(dst->src[args.n]);
        args.n++;
    }
    char * host = (char *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    // the request of the call, also for the graphs that capture it
    void (*fn)(void *) = (void (*)(void *)) ggml_cuda_internal_address(dst, 1);
    void * user        = ggml_cuda_internal_address(dst, 2);
    int32_t req = -1;
    for (size_t i = 0; i < as.requests.size(); ++i) {
        if (as.requests[i]->fn == fn && as.requests[i]->user == user) {
            req = (int32_t) i;
        }
    }
    if (req < 0) {
        GGML_ASSERT(as.requests.size() < (size_t) ggml_cuda_internal_async::max_requests);
        as.requests.push_back(std::make_unique<ggml_cuda_internal_async::host_request>());
        as.requests.back()->fn   = fn;
        as.requests.back()->user = user;
        req = (int32_t) as.requests.size() - 1;
        as.table[req].store(as.requests.back().get(), std::memory_order_release);
    }

    // the doorbell, and the thread that polls it
    if (as.bell == nullptr) {
        CUDA_CHECK(cudaHostAlloc((void **) &as.bell, 64, cudaHostAllocMapped));
        memset(as.bell, 0, 64);
        CUDA_CHECK(cudaMalloc((void **) &as.ring, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(as.ring, as.bell, sizeof(int32_t), cudaMemcpyHostToDevice));
        as.poller = std::thread(host_call_poll, &as);
    }
    ggml_cuda_internal_async_wake(as);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS + 1);
    cache_stream_wait(as, side, ctx.stream());

    // one call is open at a time, and the function of an open call may read the memory that the copy overwrites
    if (!as.calls.empty()) {
        host_call_join(as, side, nullptr);
    }
    as.calls.push_back(dst);

    host_call_store_ptx<<<1, CUDA_CACHE_BLOCK_SIZE, 0, side>>>(args, host, (int32_t *) dst->data, as.bell, as.ring, req);
    CUDA_CHECK(cudaGetLastError());

    // a node that writes to the arguments waits for the copy, not for the function
    if (as.event_call == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_call, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event_call, side));
}

/*
// Baseline / Phase 1 C++ host_add (DEF-053):
// Measured on RTX 4070 (sm_89, bench_host_add_def053, n_embd=2048, n_used=8, n_tokens=8, eq=1/1):
//   light   (2 toks,  6 misses): base 64-row  6.70 us -> Phase 1 grouped 4.18 us -> Phase 2 PTX (64t) 4.21 us (1.59x)
//   typical (6 toks, 22 misses): base 64-row 16.77 us -> Phase 1 grouped 6.75 us -> Phase 2 PTX (64t) 6.59 us (2.54x)
//   heavy   (8 toks, 35 misses): base 64-row 24.71 us -> Phase 1 grouped 7.81 us -> Phase 2 PTX (64t) 7.82 us (3.16x)
//
// template <bool vec4>
// static __global__ void host_add(const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
//     const float * __restrict__ host = host_ptr;
//     float       * __restrict__ dst  = dst_ptr;
//     const int64_t k = blockIdx.x;
//     const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;
//     if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) { return; }
//     if (vec4) {
//         if (i < ne0/4) {
//             const int64_t j = k*(ne0/4) + i;
//             const float4  a = ((const float4 *) dst)[j];
//             const float4  b = __ldcs((const float4 *) host + j);
//             ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
//         }
//     } else if (i < ne0) {
//         dst[k*ne0 + i] += host[k*ne0 + i];
//     }
// }
*/

// Phase 2 PTX sm_89 host_add_ptx: supports both per-row (group_size==1) and token-reduced
// (group_size==n_expert_used) host results with 1-warp PTX ballot token skip and streaming PCIe loads.
// grid: [rows, chunks of a row]
template <bool vec4>
static __global__ void host_add_ptx(
        const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr,
        const int64_t ne0, const int group_size) {
    int32_t t0;
    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(t0) : "l"(ticket));
    if (t0 == 0) {
        return;
    }

    const int64_t k = blockIdx.x;
    if (rows != nullptr) {
        if (group_size == 1) {
            int32_t r0;
            asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r0) : "l"(rows + k));
            if (r0 < 0) {
                return;
            }
        } else if (group_size <= 32) {
            __shared__ uint32_t s_mask;
            if (threadIdx.x < 32) {
                int pred = 0;
                if ((int) threadIdx.x < group_size) {
                    int32_t rv;
                    asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(rv) : "l"(rows + k * group_size + threadIdx.x));
                    pred = rv >= 0;
                }
                uint32_t m;
                asm volatile("{ .reg .pred p; setp.ne.s32 p, %1, 0; vote.sync.ballot.b32 %0, p, 0xffffffff; }" : "=r"(m) : "r"(pred));
                if (threadIdx.x == 0) {
                    s_mask = m;
                }
            }
            __syncthreads();
            if (s_mask == 0u) {
                return;
            }
        } else {
            __shared__ int s_any;
            if (threadIdx.x == 0) {
                s_any = 0;
            }
            __syncthreads();
            for (int s = threadIdx.x; s < group_size; s += blockDim.x) {
                int32_t rv;
                asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(rv) : "l"(rows + k * group_size + s));
                if (rv >= 0) {
                    s_any = 1;
                    break;
                }
            }
            __syncthreads();
            if (s_any == 0) {
                return;
            }
        }
    }

    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;
    if (vec4) {
        const int64_t n4 = ne0 >> 2;
        if (i < n4) {
            const int64_t j = k*n4 + i;
            const float4 * dp = ((const float4 *) dst_ptr) + j;
            const float4 * hp = ((const float4 *) host_ptr) + j;
            float ax, ay, az, aw, bx, by, bz, bw;
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"    : "=f"(ax), "=f"(ay), "=f"(az), "=f"(aw) : "l"(dp));
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(bx), "=f"(by), "=f"(bz), "=f"(bw) : "l"(hp));
            ax += bx; ay += by; az += bz; aw += bw;
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"    :: "l"(dp), "f"(ax), "f"(ay), "f"(az), "f"(aw) : "memory");
        }
    } else if (i < ne0) {
        const int64_t j = k*ne0 + i;
        float b;
        asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(b) : "l"(host_ptr + j));
        dst_ptr[j] += b;
    }
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
// args: x F32, the result of the call, optional rows I32 with one or group_size elements per row of x:
//       the host memory has the rows where at least one element in its group is >= 0
//       more args are not read: with the arguments of the call here, the graph keeps them until the function has returned
// params: address of the host memory (int64), which has the layout of x
// the rows are added after the function returned, and only if the result of the call is not 0
static bool ggml_cuda_internal_host_add_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nrows(x) <= 0 || ggml_nelements(rows) == 0 || ggml_nelements(rows) % ggml_nrows(x) != 0))) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    const bool    vec4       = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n          = vec4 ? dst->ne[0]/4 : dst->ne[0];
    const int     group_size = rows != nullptr ? (int) (ggml_nelements(rows) / ggml_nrows(dst)) : 0;
    const int     block_size = (vec4 && group_size > 1) ? 64 : CUDA_CACHE_BLOCK_SIZE;

    const dim3 grid(ggml_nrows(dst), (n + block_size - 1)/block_size);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(block_size), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(host_add_ptx<true>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0], group_size);
    } else {
        ggml_cuda_kernel_launch(host_add_ptx<false>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0], group_size);
    }
}

// true if the node takes the result of an open host call, also through views
static bool host_reads_call(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.calls.begin(), as.calls.end(), src) != as.calls.end()) {
                return true;
            }
        }
    }
    return false;
}

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (poller.joinable()) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop.store(true);
        }
        cv.notify_all();
        poller.join();
    }
    if (ring != nullptr) {
        CUDA_CHECK(cudaFree(ring));
    }
    if (bell != nullptr) {
        CUDA_CHECK(cudaFreeHost(bell));
    }
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    if (event_call != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_call));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty() || !ctx.internal_async->calls.empty();
}

bool ggml_cuda_internal_async_cut(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (!as.calls.empty()) {
        return false;
    }
    if (!as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }
    if (!as.fills.empty()) {
        cache_join_fills(ctx);
    }
    return true;
#else
    GGML_UNUSED(ctx);
    return true;
#endif
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }

    // a node that takes the result of an open host call waits for its function
    // a node that writes to the arguments of an open call waits for their copy to the host
    if (!as.calls.empty()) {
        if (node == nullptr || host_reads_call(as, node)) {
            cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS + 1]);
            const int32_t * ticket = as.calls.size() == 1 ? (const int32_t *) as.calls[0]->data : nullptr;
            host_call_join(as, ctx.stream(), ticket);
            as.calls.clear();
        } else {
            bool wait = false;
            for (const ggml_tensor * call : as.calls) {
                for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
                    wait = wait || cache_overlap(node, call->src[j]);
                }
            }
            if (wait) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.event_call, 0));
            }
        }
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.requests.empty()) {
        return;
    }
    int poll = 0;
    for (;;) {
        host_call_serve(as);
        if ((++poll & 63) == 0) {
            if (cudaStreamQuery(ctx.stream()) != cudaErrorNotReady) {
                break;
            }
        } else {
            host_call_relax();
        }
    }
    (void) cudaGetLastError(); // not ready is no error

    // the thread that called the functions has set DONE after their writes
    (void) ((volatile int32_t *) as.bell)[CUDA_HOST_CALL_DONE];
    std::atomic_thread_fence(std::memory_order_acquire);
#else
    GGML_UNUSED(ctx);
#endif
}

void ggml_cuda_internal_async_arm(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    if (ctx.internal_async->bell != nullptr) {
        ggml_cuda_internal_async_wake(*ctx.internal_async);
    }
#else
    GGML_UNUSED(ctx);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node) || host_reads_call(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

void ggml_cuda_internal_async_reorder(ggml_cgraph * cgraph) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CACHE_OVERLAP");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || cgraph == nullptr || cgraph->n_nodes <= 1) {
        return;
    }

    auto base_tensor = [](const ggml_tensor * t) {
        while (t != nullptr && t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };

    auto is_async_op = [](const ggml_tensor * t, const char * target) {
        const char * id = ggml_internal_op_id(t);
        return id != nullptr && strcmp(id, target) == 0;
    };

    auto reads_any = [](const ggml_tensor * node, const std::vector<const ggml_tensor *> & open) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
                if (std::find(open.begin(), open.end(), src) != open.end()) {
                    return true;
                }
            }
        }
        return false;
    };

    auto is_mutating_op = [](const ggml_tensor * t) {
        if (t->op == GGML_OP_CPY || t->op == GGML_OP_SET_ROWS ||
            t->op == GGML_OP_FILL || t->op == GGML_OP_CUSTOM || t->op == GGML_OP_NONE) {
            return true;
        }
        if (t->view_src != nullptr && !ggml_cuda_is_view_or_noop(t)) {
            return true; // in-place op
        }
        return false;
    };

    std::vector<const ggml_tensor *> open_fills;
    std::vector<const ggml_tensor *> open_calls;

    int i = 0;
    while (i < cgraph->n_nodes) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            i++;
            continue;
        }
        if (cache_is_fill(node)) {
            open_fills.push_back(node);
            i++;
            continue;
        }
        if (is_async_op(node, "ggml_internal_host_call")) {
            open_calls.push_back(node);
            i++;
            continue;
        }

        const bool joins_fill = !open_fills.empty() && reads_any(node, open_fills);
        const bool joins_call = !open_calls.empty() && reads_any(node, open_calls);
        if (!joins_fill && !joins_call) {
            i++;
            continue;
        }

        // node at index i is the first compute node that joins an open fill or host call.
        // Scan forward past i for an independent pure parallel branch (e.g. MoE shared expert FFN)
        // that merges back into the blocked chain, and hoist its backward slice to just before i.
        constexpr int max_lookahead = 64;
        const int scan_end = std::min(cgraph->n_nodes, i + max_lookahead);

        std::unordered_set<const ggml_tensor *> blocked;
        std::unordered_set<const ggml_tensor *> cand_set;
        std::unordered_set<const ggml_tensor *> mutated_bases;
        std::vector<int> cand_indices;
        const ggml_tensor * merge_node = nullptr;

        auto mark_mutated = [&](const ggml_tensor * t) {
            if (const ggml_tensor * b = base_tensor(t)) {
                mutated_bases.insert(b);
            }
        };

        blocked.insert(node);
        if (is_mutating_op(node)) {
            mark_mutated(node);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                mark_mutated(node->src[j]);
            }
        }

        for (int k = i + 1; k < scan_end; ++k) {
            ggml_tensor * cand = cgraph->nodes[k];
            if (is_async_op(cand, "ggml_internal_cache_assign") ||
                cache_is_fill(cand) ||
                is_async_op(cand, "ggml_internal_cache_book") ||
                is_async_op(cand, "ggml_internal_host_call")) {
                break;
            }

            if (is_mutating_op(cand)) {
                blocked.insert(cand);
                mark_mutated(cand);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    mark_mutated(cand->src[j]);
                }
                continue;
            }

            bool can_hoist = (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            if (can_hoist &&
                ((!open_fills.empty() && reads_any(cand, open_fills)) ||
                 (!open_calls.empty() && reads_any(cand, open_calls)))) {
                can_hoist = false;
            }
            if (can_hoist && cand->view_src != nullptr) {
                if (blocked.count(cand->view_src) || mutated_bases.count(base_tensor(cand->view_src))) {
                    can_hoist = false;
                }
            }
            for (int j = 0; j < GGML_MAX_SRC && can_hoist; ++j) {
                const ggml_tensor * s = cand->src[j];
                if (s == nullptr) {
                    continue;
                }
                if (blocked.count(s) || mutated_bases.count(base_tensor(s))) {
                    can_hoist = false;
                }
            }

            if (can_hoist) {
                cand_indices.push_back(k);
                cand_set.insert(cand);
            } else {
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cand->src[j] != nullptr && cand_set.count(cand->src[j])) {
                        merge_node = cand;
                        break;
                    }
                }
                if (merge_node != nullptr) {
                    break;
                }
                blocked.insert(cand);
            }
        }

        if (merge_node != nullptr && !cand_indices.empty()) {
            // Keep only the backward slice of cand_set that feeds merge_node.
            std::unordered_set<const ggml_tensor *> needed;
            std::vector<const ggml_tensor *> stack;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (merge_node->src[j] != nullptr && cand_set.count(merge_node->src[j])) {
                    if (needed.insert(merge_node->src[j]).second) {
                        stack.push_back(merge_node->src[j]);
                    }
                }
            }
            while (!stack.empty()) {
                const ggml_tensor * cur = stack.back();
                stack.pop_back();
                if (cur->view_src != nullptr && cand_set.count(cur->view_src) && needed.insert(cur->view_src).second) {
                    stack.push_back(cur->view_src);
                }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cur->src[j] != nullptr && cand_set.count(cur->src[j]) && needed.insert(cur->src[j]).second) {
                        stack.push_back(cur->src[j]);
                    }
                }
            }

            std::vector<int> hoist_indices;
            bool has_heavy_compute = false;
            for (int idx : cand_indices) {
                const ggml_tensor * t = cgraph->nodes[idx];
                if (needed.count(t)) {
                    hoist_indices.push_back(idx);
                    // Only hoist substantive parallel branches (e.g. shared expert matmuls);
                    // hoisting tiny elementwise ops like SIGMOID->SCALE breaks downstream fusions
                    // such as shexp_hc_post / hc_post_rms_norm_mul.
                    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
                        has_heavy_compute = true;
                    }
                }
            }

            if (has_heavy_compute && !hoist_indices.empty()) {
                const int end = hoist_indices.back() + 1;
                std::vector<ggml_tensor *> reordered;
                reordered.reserve(end - i);
                size_t hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        reordered.push_back(cgraph->nodes[idx]);
                        hi++;
                    }
                }
                hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        hi++;
                    } else {
                        reordered.push_back(cgraph->nodes[idx]);
                    }
                }
                std::copy(reordered.begin(), reordered.end(), cgraph->nodes + i);
                i += (int) hoist_indices.size();
            }
        }

        if (joins_fill) {
            open_fills.clear();
        }
        if (joins_call) {
            open_calls.clear();
        }
        i++;
    }
#else
    GGML_UNUSED(cgraph);
#endif
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

// ============================================================================
// DFlash2 fused local convolution ("ggml_internal_dflash2_conv")
// Two-phase optimization history (RTX 4070 sm_89, bench_dflash2, [2048, 8], k=2, g=16):
//   Unfused graph (20 convs/round): ~130 us kernel time + ~125 us mid-DFlash2 graph-chunk stall
//   Phase 1 (high-level CUDA C++ float4, commented below):
//     dflash2_conv x20: 27.44 us total (1.372 us / conv)
//
// static __global__ void dflash2_conv_f32_vec4_cpp(
//         const float * __restrict__ hidden, const float * __restrict__ dynamic,
//         const float * __restrict__ base_side, float * __restrict__ dst,
//         int hidden_size, int block_size, int kernel_size, int group_size,
//         int n_groups, int n_taps, int side) {
//     const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
//     const int c  = c4 * 4;
//     if (c >= hidden_size) return;
//     const int tok = blockIdx.y, t = tok % block_size, active_taps = min(n_taps, t + 1);
//     const int g = c / group_size, h4 = hidden_size / 4;
//     const float4 * hidden4 = (const float4 *) hidden, * base4 = (const float4 *) base_side;
//     float4 * dst4 = (float4 *) dst;
//     const float * dyn_tok = dynamic + ((size_t) (tok * 2 + side) * kernel_size) * n_groups + g;
//     float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
//     for (int tap = 0; tap < active_taps; ++tap) {
//         const float d = dyn_tok[(size_t) tap * n_groups];
//         const float4 b = base4[(size_t) tap * h4 + c4], h = hidden4[(size_t) (tok - tap) * h4 + c4];
//         acc.x = fmaf(b.x + d, h.x, acc.x); acc.y = fmaf(b.y + d, h.y, acc.y);
//         acc.z = fmaf(b.z + d, h.z, acc.z); acc.w = fmaf(b.w + d, h.w, acc.w);
//     }
//     dst4[(size_t) tok * h4 + c4] = acc;
// }
//
//   Phase 2 (active below): PTX inline assembly (sm_89) with fastdiv (zero runtime integer division),
//     specialized dual-tap overlapped ld.global.nc.v4.f32 for kernel_size == 2, and fma.rn.f32:
//     dflash2_conv x20: 24.44 us total (1.222 us / conv, -10.9% vs Phase 1, 5.3x vs unfused)
// ============================================================================

static __global__ void dflash2_conv_f32_vec4_k2_ptx(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base_side,
        float       * __restrict__ dst,
        const int   h4,
        const uint3 block_size_fd,
        const uint3 group_size4_fd,
        const int   n_groups,
        const int   side) {
    const int c4 = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c4 >= h4) {
        return;
    }
    const int tok = (int) blockIdx.y;
    const int t   = (int) fast_div_modulo((uint32_t) tok, block_size_fd).y;
    const int g   = (int) fastdiv((uint32_t) c4, group_size4_fd);

    const float4 * hidden4 = (const float4 *) hidden;
    const float4 * base4   = (const float4 *) base_side;
    float4       * dst4    = (float4 *) dst;

    const float  * p_d0 = dynamic + ((size_t) (tok * 2 + side) * 2) * n_groups + g;
    const float4 * p_b0 = base4 + c4;
    const float4 * p_h0 = hidden4 + (size_t) tok * h4 + c4;
    float4       * p_o  = dst4    + (size_t) tok * h4 + c4;

    if (t > 0) {
        const float  * p_d1 = p_d0 + n_groups;
        const float4 * p_b1 = p_b0 + h4;
        const float4 * p_h1 = p_h0 - h4;
        asm volatile(
            "{\n\t"
            ".reg .f32 d0, d1;\n\t"
            ".reg .f32 b0x, b0y, b0z, b0w, h0x, h0y, h0z, h0w;\n\t"
            ".reg .f32 b1x, b1y, b1z, b1w, h1x, h1y, h1z, h1w;\n\t"
            ".reg .f32 w0, w1, ox, oy, oz, ow;\n\t"
            "ld.global.nc.f32 d0, [%1];\n\t"
            "ld.global.nc.f32 d1, [%2];\n\t"
            "ld.global.nc.v4.f32 {b0x, b0y, b0z, b0w}, [%3];\n\t"
            "ld.global.nc.v4.f32 {b1x, b1y, b1z, b1w}, [%4];\n\t"
            "ld.global.nc.v4.f32 {h0x, h0y, h0z, h0w}, [%5];\n\t"
            "ld.global.nc.v4.f32 {h1x, h1y, h1z, h1w}, [%6];\n\t"
            "add.f32 w0, b0x, d0; add.f32 w1, b1x, d1; mul.f32 ox, w0, h0x; fma.rn.f32 ox, w1, h1x, ox;\n\t"
            "add.f32 w0, b0y, d0; add.f32 w1, b1y, d1; mul.f32 oy, w0, h0y; fma.rn.f32 oy, w1, h1y, oy;\n\t"
            "add.f32 w0, b0z, d0; add.f32 w1, b1z, d1; mul.f32 oz, w0, h0z; fma.rn.f32 oz, w1, h1z, oz;\n\t"
            "add.f32 w0, b0w, d0; add.f32 w1, b1w, d1; mul.f32 ow, w0, h0w; fma.rn.f32 ow, w1, h1w, ow;\n\t"
            "st.global.v4.f32 [%0], {ox, oy, oz, ow};\n\t"
            "}"
            :: "l"(p_o), "l"(p_d0), "l"(p_d1), "l"(p_b0), "l"(p_b1), "l"(p_h0), "l"(p_h1)
            : "memory"
        );
    } else {
        asm volatile(
            "{\n\t"
            ".reg .f32 d0, bx, by, bz, bw, hx, hy, hz, hw, ox, oy, oz, ow;\n\t"
            "ld.global.nc.f32 d0, [%1];\n\t"
            "ld.global.nc.v4.f32 {bx, by, bz, bw}, [%2];\n\t"
            "ld.global.nc.v4.f32 {hx, hy, hz, hw}, [%3];\n\t"
            "add.f32 bx, bx, d0; mul.f32 ox, bx, hx;\n\t"
            "add.f32 by, by, d0; mul.f32 oy, by, hy;\n\t"
            "add.f32 bz, bz, d0; mul.f32 oz, bz, hz;\n\t"
            "add.f32 bw, bw, d0; mul.f32 ow, bw, hw;\n\t"
            "st.global.v4.f32 [%0], {ox, oy, oz, ow};\n\t"
            "}"
            :: "l"(p_o), "l"(p_d0), "l"(p_b0), "l"(p_h0)
            : "memory"
        );
    }
}

static __global__ void dflash2_conv_f32_vec4_ptx(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base_side,
        float       * __restrict__ dst,
        const int   h4,
        const uint3 block_size_fd,
        const uint3 group_size4_fd,
        const int   kernel_size,
        const int   n_groups,
        const int   n_taps,
        const int   side) {
    const int c4 = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c4 >= h4) {
        return;
    }
    const int tok         = (int) blockIdx.y;
    const int t           = (int) fast_div_modulo((uint32_t) tok, block_size_fd).y;
    const int active_taps = min(n_taps, t + 1);
    const int g           = (int) fastdiv((uint32_t) c4, group_size4_fd);

    const float4 * hidden4 = (const float4 *) hidden;
    const float4 * base4   = (const float4 *) base_side;
    float4       * dst4    = (float4 *) dst;

    const float * dyn_tok = dynamic + ((size_t) (tok * 2 + side) * kernel_size) * n_groups + g;

    float ox = 0.0f, oy = 0.0f, oz = 0.0f, ow = 0.0f;
    for (int tap = 0; tap < active_taps; ++tap) {
        const float  * pd = dyn_tok + (size_t) tap * n_groups;
        const float4 * pb = base4   + (size_t) tap * h4 + c4;
        const float4 * ph = hidden4 + (size_t) (tok - tap) * h4 + c4;
        asm volatile(
            "{\n\t"
            ".reg .f32 d, bx, by, bz, bw, hx, hy, hz, hw;\n\t"
            "ld.global.nc.f32 d, [%4];\n\t"
            "ld.global.nc.v4.f32 {bx, by, bz, bw}, [%5];\n\t"
            "ld.global.nc.v4.f32 {hx, hy, hz, hw}, [%6];\n\t"
            "add.f32 bx, bx, d; fma.rn.f32 %0, bx, hx, %0;\n\t"
            "add.f32 by, by, d; fma.rn.f32 %1, by, hy, %1;\n\t"
            "add.f32 bz, bz, d; fma.rn.f32 %2, bz, hz, %2;\n\t"
            "add.f32 bw, bw, d; fma.rn.f32 %3, bw, hw, %3;\n\t"
            "}"
            : "+f"(ox), "+f"(oy), "+f"(oz), "+f"(ow)
            : "l"(pd), "l"(pb), "l"(ph)
        );
    }
    float4 * p_o = dst4 + (size_t) tok * h4 + c4;
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p_o), "f"(ox), "f"(oy), "f"(oz), "f"(ow) : "memory");
}

static __global__ void dflash2_conv_f32_scalar(
        const float * __restrict__ hidden,
        const float * __restrict__ dynamic,
        const float * __restrict__ base_side,
        float       * __restrict__ dst,
        const int hidden_size,
        const int block_size,
        const int kernel_size,
        const int group_size,
        const int n_groups,
        const int n_taps,
        const int side) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c >= hidden_size) {
        return;
    }
    const int tok         = (int) blockIdx.y;
    const int t           = tok % block_size;
    const int active_taps = min(n_taps, t + 1);
    const int g           = c / group_size;

    const float * dyn_tok = dynamic + ((size_t) (tok * 2 + side) * kernel_size) * n_groups + g;

    float acc = 0.0f;
    for (int tap = 0; tap < active_taps; ++tap) {
        const float w = base_side[(size_t) tap * hidden_size + c] + dyn_tok[(size_t) tap * n_groups];
        acc = fmaf(w, hidden[(size_t) (tok - tap) * hidden_size + c], acc);
    }
    dst[(size_t) tok * hidden_size + c] = acc;
}

static bool ggml_cuda_internal_dflash2_conv_supported(const ggml_tensor * op) {
    const ggml_tensor * hidden  = op->src[0];
    const ggml_tensor * dynamic = op->src[1];
    const ggml_tensor * base    = op->src[2];
    if (hidden == nullptr || dynamic == nullptr || base == nullptr) {
        return false;
    }
    if (hidden->type != GGML_TYPE_F32 || dynamic->type != GGML_TYPE_F32 ||
            base->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(hidden) || !ggml_is_contiguous(dynamic) ||
            !ggml_is_contiguous(base) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int32_t * op_p      = (const int32_t *) (&op->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int64_t block_size  = op_p[0];
    const int64_t kernel_size = op_p[1];
    const int64_t group_size  = op_p[2];
    const int64_t side        = op_p[3];

    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    if (block_size <= 0 || kernel_size <= 0 || group_size <= 0 || (side != 0 && side != 1)) {
        return false;
    }
    if (hidden_size <= 0 || n_tokens <= 0 || hidden_size % group_size != 0 || n_tokens % block_size != 0) {
        return false;
    }
    const int64_t n_groups = hidden_size / group_size;
    return op->ne[0] == hidden_size && op->ne[1] == n_tokens &&
           dynamic->ne[0] == 2 * kernel_size * n_groups && dynamic->ne[1] == n_tokens &&
           base->ne[0] == hidden_size && base->ne[1] == kernel_size && base->ne[2] == 2;
}

static void ggml_cuda_internal_dflash2_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int32_t * op_p    = (const int32_t *) (&dst->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int block_size    = op_p[0];
    const int kernel_size   = op_p[1];
    const int group_size    = op_p[2];
    const int side          = op_p[3];
    const int hidden_size   = (int) hidden->ne[0];
    const int n_tokens      = (int) hidden->ne[1];
    const int n_groups      = hidden_size / group_size;
    const int n_taps        = std::min(kernel_size, block_size);
    const size_t s_base2    = base->nb[2] / sizeof(float);

    const float * hidden_p    = (const float *) hidden->data;
    const float * dyn_p       = (const float *) dynamic->data;
    const float * base_side_p = (const float *) base->data + (size_t) side * s_base2;
    float       * dst_p       = (float *) dst->data;

    const bool can_vec4 = (hidden_size % 4 == 0) && (group_size % 4 == 0) &&
                          ((((uintptr_t) hidden_p | (uintptr_t) base_side_p | (uintptr_t) dst_p) & 15) == 0);
    if (can_vec4) {
        constexpr int BS = 128;
        const int h4 = hidden_size / 4;
        const dim3 grid((h4 + BS - 1) / BS, n_tokens);
        const uint3 block_size_fd  = init_fastdiv_values((uint32_t) block_size);
        const uint3 group_size4_fd = init_fastdiv_values((uint32_t) (group_size / 4));
        if (kernel_size == 2 && n_taps == 2) {
            dflash2_conv_f32_vec4_k2_ptx<<<grid, BS, 0, ctx.stream()>>>(
                hidden_p, dyn_p, base_side_p, dst_p,
                h4, block_size_fd, group_size4_fd, n_groups, side);
        } else {
            dflash2_conv_f32_vec4_ptx<<<grid, BS, 0, ctx.stream()>>>(
                hidden_p, dyn_p, base_side_p, dst_p,
                h4, block_size_fd, group_size4_fd, kernel_size, n_groups, n_taps, side);
        }
    } else {
        constexpr int BS = 128;
        const dim3 grid((hidden_size + BS - 1) / BS, n_tokens);
        dflash2_conv_f32_scalar<<<grid, BS, 0, ctx.stream()>>>(
            hidden_p, dyn_p, base_side_p, dst_p,
            hidden_size, block_size, kernel_size, group_size, n_groups, n_taps, side);
    }
}

// ============================================================================
// DFlash2 fused selector lattice ("ggml_internal_dflash2_selector")
// Two-phase optimization history (RTX 4070 sm_89, bench_dflash2, top_k=16, rank=256, n_pos=8, Q8_0):
//   Unfused graph (23 kernels + 8 D2D copies): ~37 us / selector
//   Phase 1 (high-level scalar-LDS CUDA C++, commented below):
//     dflash2_selector: 10.376 us / selector
//
// template <ggml_type table_type>
// static __global__ void dflash2_selector_kernel_cpp(...) {
//     // Scalar SMEM load with rank_stride = rank + 1 and 256 scalar LDS.32 iterations per pair:
//     //   for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
//     //       float sum = of_ids[i];
//     //       for (int r = 0; r < rank; ++r) sum = fmaf(pn[r], pp[r], sum);
//     //   }
// }
//
//   Phase 2 (active below): PTX inline assembly (sm_89) with 16B-aligned SMEM stride (rank + 4,
//     0 bank conflicts for LDS.128), zero runtime divisions in rank-256 fast path,
//     ld.shared.v4.f32 + dual-accumulator fma.rn.f32 unrolled x4, and Q8_0 warp-broadcast scale load:
//     dflash2_selector: 4.663 us / selector (-55.1% vs Phase 1, 7.9x vs unfused)
// ============================================================================

template <ggml_type table_type>
static __device__ __forceinline__ float dflash2_sel_load_elem(const char * row_ptr, const int r) {
    if constexpr (table_type == GGML_TYPE_F32) {
        return ((const float *) row_ptr)[r];
    } else if constexpr (table_type == GGML_TYPE_F16) {
        return __half2float(((const half *) row_ptr)[r]);
    } else if constexpr (table_type == GGML_TYPE_BF16) {
        return __bfloat162float(((const nv_bfloat16 *) row_ptr)[r]);
    } else if constexpr (table_type == GGML_TYPE_Q8_0) {
        const block_q8_0 * blk = (const block_q8_0 *) row_ptr + (r >> 5);
        return __half2float(blk->d) * (float) blk->qs[r & 31];
    } else {
        return 0.0f;
    }
}

// Fast PTX sm_89 dot product of two 16B-aligned shared-memory float vectors of length rank (multiple of 4).
static __device__ __forceinline__ float dflash2_sel_dot_smem_v4_ptx(
        const float * s_a, const float * s_b, const int rank, const float init) {
    const uint32_t addr_a0 = (uint32_t) __cvta_generic_to_shared(s_a);
    const uint32_t addr_b0 = (uint32_t) __cvta_generic_to_shared(s_b);
    float acc0 = init;
    float acc1 = 0.0f;
    for (int r = 0; r < rank; r += 4) {
        const uint32_t aa = addr_a0 + (uint32_t) (r * 4);
        const uint32_t ab = addr_b0 + (uint32_t) (r * 4);
        asm volatile(
            "{\n\t"
            ".reg .f32 a0, a1, a2, a3, b0, b1, b2, b3;\n\t"
            "ld.shared.v4.f32 {a0, a1, a2, a3}, [%2];\n\t"
            "ld.shared.v4.f32 {b0, b1, b2, b3}, [%3];\n\t"
            "fma.rn.f32 %0, a0, b0, %0;\n\t"
            "fma.rn.f32 %1, a1, b1, %1;\n\t"
            "fma.rn.f32 %0, a2, b2, %0;\n\t"
            "fma.rn.f32 %1, a3, b3, %1;\n\t"
            "}"
            : "+f"(acc0), "+f"(acc1)
            : "r"(aa), "r"(ab)
        );
    }
    return acc0 + acc1;
}

template <ggml_type table_type>
static __global__ void dflash2_selector_kernel_ptx(
        const int32_t * __restrict__ tokens,
        const int32_t * __restrict__ candidates,
        const float   * __restrict__ logits,
        const float   * __restrict__ gate,
        const char    * __restrict__ e_previous,
        const char    * __restrict__ e_next,
        float         * __restrict__ dst,
        const size_t  prev_nb1,
        const size_t  next_nb1,
        const int     tokens_per_block,
        const int     n_positions,
        const int     top_k,
        const int     rank,
        const int     n_embd) {
    const int ir       = (int) blockIdx.x;
    const int tid      = (int) threadIdx.x;
    const int first    = (ir / n_positions) * tokens_per_block;
    const int position = ir % n_positions;
    const int t        = first + position;

    float * out = dst + (size_t) ir * n_embd;

    if (position == 0) {
        if ((n_embd & 3) == 0 && (((uintptr_t) out) & 15) == 0) {
            float4 * out4 = (float4 *) out;
            const int n4  = n_embd >> 2;
            const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int c = tid; c < n4; c += (int) blockDim.x) {
                out4[c] = z;
            }
        } else {
            for (int c = tid; c < n_embd; c += (int) blockDim.x) {
                out[c] = 0.0f;
            }
        }
        return;
    }

    const int32_t * ids      = candidates + (size_t) t * top_k;
    const int32_t * ids_prev = candidates + (size_t) (t - 1) * top_k;
    const float   * of_ids   = logits     + (size_t) t * top_k;
    const float   * of_token = gate       + (size_t) t * rank;

    const int n_prev      = position > 1 ? top_k : 1;
    // Pad by +4 floats (16B aligned) so LDS.128 across i=0..15 hits all 32 distinct banks with 0 conflicts.
    const int rank_stride = (rank & 3) == 0 ? (rank + 4) : (rank + 1);

    extern __shared__ float dflash2_sel_smem[];
    float * s_next = dflash2_sel_smem;
    float * s_prev = s_next + (size_t) top_k * rank_stride;

    if (rank == 256) {
        // Division-free fast path: 1 thread per rank coordinate tid in [0..255].
        const float g_val = of_token[tid];
        for (int i = 0; i < top_k; ++i) {
            const int id = ids[i];
            s_next[(size_t) i * rank_stride + tid] =
                dflash2_sel_load_elem<table_type>(e_next + (size_t) id * next_nb1, tid);
        }
        for (int j = 0; j < n_prev; ++j) {
            const int id = position > 1 ? ids_prev[j] : tokens[first];
            s_prev[(size_t) j * rank_stride + tid] =
                dflash2_sel_load_elem<table_type>(e_previous + (size_t) id * prev_nb1, tid) * g_val;
        }
    } else {
        const int total_next = top_k * rank;
        for (int idx = tid; idx < total_next; idx += (int) blockDim.x) {
            const int i  = idx / rank;
            const int r  = idx - i * rank;
            const int id = ids[i];
            s_next[(size_t) i * rank_stride + r] =
                dflash2_sel_load_elem<table_type>(e_next + (size_t) id * next_nb1, r);
        }
        const int total_prev = n_prev * rank;
        for (int idx = tid; idx < total_prev; idx += (int) blockDim.x) {
            const int j  = idx / rank;
            const int r  = idx - j * rank;
            const int id = position > 1 ? ids_prev[j] : tokens[first];
            s_prev[(size_t) j * rank_stride + r] =
                dflash2_sel_load_elem<table_type>(e_previous + (size_t) id * prev_nb1, r) * of_token[r];
        }
    }

    if (tid < top_k) {
        out[tid] = (float) ids[tid];
    }
    const int row_used = top_k * (top_k + 1);
    for (int c = row_used + tid; c < n_embd; c += (int) blockDim.x) {
        out[c] = 0.0f;
    }

    __syncthreads();

    const int total_pairs = n_prev * top_k;
    if ((rank & 3) == 0) {
        for (int idx = tid; idx < total_pairs; idx += (int) blockDim.x) {
            const int j = top_k == 16 ? (idx >> 4) : (idx / top_k);
            const int i = top_k == 16 ? (idx & 15) : (idx - j * top_k);
            const float * pn = s_next + (size_t) i * rank_stride;
            const float * pp = s_prev + (size_t) j * rank_stride;
            const float sum  = dflash2_sel_dot_smem_v4_ptx(pn, pp, rank, of_ids[i]);
            if (position > 1) {
                out[top_k * (j + 1) + i] = sum;
            } else {
                for (int jj = 0; jj < top_k; ++jj) {
                    out[top_k * (jj + 1) + i] = sum;
                }
            }
        }
    } else {
        for (int idx = tid; idx < total_pairs; idx += (int) blockDim.x) {
            const int j = idx / top_k;
            const int i = idx - j * top_k;
            const float * pn = s_next + (size_t) i * rank_stride;
            const float * pp = s_prev + (size_t) j * rank_stride;
            float sum = of_ids[i];
            for (int r = 0; r < rank; ++r) {
                sum = fmaf(pn[r], pp[r], sum);
            }
            if (position > 1) {
                out[top_k * (j + 1) + i] = sum;
            } else {
                for (int jj = 0; jj < top_k; ++jj) {
                    out[top_k * (jj + 1) + i] = sum;
                }
            }
        }
    }
}

static size_t ggml_cuda_internal_dflash2_selector_smem(const ggml_tensor * op) {
    const int64_t top_k       = op->src[1]->ne[0];
    const int64_t rank        = op->src[3]->ne[0];
    const int64_t rank_stride = (rank & 3) == 0 ? (rank + 4) : (rank + 1);
    return (size_t) (2 * top_k * rank_stride) * sizeof(float);
}

static bool ggml_cuda_internal_dflash2_selector_supported(const ggml_tensor * op) {
    const ggml_tensor * tokens     = op->src[0];
    const ggml_tensor * candidates = op->src[1];
    const ggml_tensor * logits     = op->src[2];
    const ggml_tensor * gate       = op->src[3];
    const ggml_tensor * e_previous = op->src[4];
    const ggml_tensor * e_next     = op->src[5];
    if (!tokens || !candidates || !logits || !gate || !e_previous || !e_next) {
        return false;
    }
    if (tokens->type != GGML_TYPE_I32 || candidates->type != GGML_TYPE_I32 ||
            logits->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (e_previous->type != e_next->type) {
        return false;
    }
    const ggml_type tt = e_previous->type;
    if (tt != GGML_TYPE_F32 && tt != GGML_TYPE_F16 && tt != GGML_TYPE_BF16 && tt != GGML_TYPE_Q8_0) {
        return false;
    }
    if (!ggml_is_contiguous(tokens) || !ggml_is_contiguous(candidates) ||
            !ggml_is_contiguous(logits) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t tokens_per_block = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS);
    const int64_t n_tokens         = ggml_nelements(tokens);
    const int64_t top_k            = candidates->ne[0];
    const int64_t rank             = gate->ne[0];
    if (tokens_per_block <= 0 || n_tokens <= 0 || n_tokens % tokens_per_block != 0 || top_k <= 0 || rank <= 0) {
        return false;
    }
    const int64_t n_blocks = n_tokens / tokens_per_block;
    if (op->ne[1] <= 0 || op->ne[1] % n_blocks != 0 || op->ne[0] < top_k * (top_k + 1)) {
        return false;
    }
    if (candidates->ne[1] != n_tokens || logits->ne[0] != top_k || logits->ne[1] != n_tokens ||
            gate->ne[1] != n_tokens || e_previous->ne[0] != rank || e_next->ne[0] != rank) {
        return false;
    }
    if (tt == GGML_TYPE_Q8_0 && rank % QK8_0 != 0) {
        return false;
    }
    return ggml_cuda_internal_dflash2_selector_smem(op) <= 48 * 1024;
}

static void ggml_cuda_internal_dflash2_selector(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * tokens     = dst->src[0];
    const ggml_tensor * candidates = dst->src[1];
    const ggml_tensor * logits     = dst->src[2];
    const ggml_tensor * gate       = dst->src[3];
    const ggml_tensor * e_previous = dst->src[4];
    const ggml_tensor * e_next     = dst->src[5];

    const int tokens_per_block = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS);
    const int n_blocks         = (int) (ggml_nelements(tokens) / tokens_per_block);
    const int n_positions      = (int) (dst->ne[1] / n_blocks);
    const int top_k            = (int) candidates->ne[0];
    const int rank             = (int) gate->ne[0];
    const int n_embd           = (int) dst->ne[0];
    const int n_rows           = (int) dst->ne[1];
    const size_t smem_bytes    = ggml_cuda_internal_dflash2_selector_smem(dst);

    constexpr int BS = 256;
    const auto launch = [&](auto tag) {
        constexpr ggml_type TT = decltype(tag)::value;
        dflash2_selector_kernel_ptx<TT><<<n_rows, BS, smem_bytes, ctx.stream()>>>(
            (const int32_t *) tokens->data,
            (const int32_t *) candidates->data,
            (const float *)   logits->data,
            (const float *)   gate->data,
            (const char *)    e_previous->data,
            (const char *)    e_next->data,
            (float *)         dst->data,
            e_previous->nb[1],
            e_next->nb[1],
            tokens_per_block, n_positions, top_k, rank, n_embd);
    };

    switch (e_previous->type) {
        case GGML_TYPE_F32:  launch(std::integral_constant<ggml_type, GGML_TYPE_F32>{});  break;
        case GGML_TYPE_F16:  launch(std::integral_constant<ggml_type, GGML_TYPE_F16>{});  break;
        case GGML_TYPE_BF16: launch(std::integral_constant<ggml_type, GGML_TYPE_BF16>{}); break;
        case GGML_TYPE_Q8_0: launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); break;
        default: GGML_ABORT("unsupported dflash2_selector table type");
    }
}

#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
// -----------------------------------------------------------------------------
// Async PLE sync + PCIe staging copy / IQ4_NL->F32 fused dequant ("ggml_internal_ple_sync_copy", DEF-052)
//
// Phase 1 baseline (C++ CUDA wait + scalar IQ4_NL dequantize directly from host mapped memory):
//   static __global__ void ple_sync_dequant_iq4_nl_ref(float * dst, const uint8_t * host_base, uint32_t n_blocks) {
//       const volatile int32_t * hdr = (const volatile int32_t *) host_base;
//       __shared__ int32_t s_target;
//       if (threadIdx.x == 0) {
//           int32_t target = hdr[0];
//           while (hdr[1] != target) { __nanosleep(64); }
//           __threadfence_system();
//           s_target = target;
//       }
//       __syncthreads();
//       const block_iq4_nl * blks = (const block_iq4_nl *)(host_base + 64u + ((s_target & 1) ? 16384u : 0u));
//       for (uint32_t b = threadIdx.x; b < n_blocks; b += blockDim.x) {
//           const float d = __half2float(blks[b].d);
//           float * y = dst + b * 32u;
//           for (int j = 0; j < 16; ++j) {
//               const uint8_t q = blks[b].qs[j];
//               y[j]      = d * (float) kvalues_iq4nl[q & 0x0f];
//               y[j + 16] = d * (float) kvalues_iq4nl[q >> 4];
//           }
//       }
//   }
//
// Phase 2 PTX sm_89: FIFO gpu_done counter (hdr[2]) + ld.global.cv.s32 wait + fence.sc.sys,
// coherent 128-bit PCIe burst read (ld.global.cv.v4.u32) into SMEM, slot release (st.global.wt.s32),
// and parallel PTX cvt.f32.f16 + vectorized st.global.v4.f32 IQ4_NL->F32 dequantize
// directly into device VRAM (eliminating both the synchronous io_uring wait and
// the CPU get_rows graph split).
// -----------------------------------------------------------------------------
static __global__ void ple_sync_dequant_iq4_nl_ptx(
        float * __restrict__ dst,
        uint8_t * __restrict__ host_base,
        const uint32_t n_blocks) {
    __shared__ int32_t s_target;
    __shared__ alignas(16) uint8_t s_raw[16384];
    __shared__ float s_lut[16];

    if (threadIdx.x < 16) {
        s_lut[threadIdx.x] = (float) kvalues_iq4nl[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        int32_t * hdr = (int32_t *) host_base;
        const int32_t * bell_p = hdr + 1;
        int32_t * gpu_done_p   = hdr + 2;
        int32_t prev_done;
        asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(prev_done) : "l"(gpu_done_p));
        const int32_t target = prev_done + 1;
        for (;;) {
            int32_t done;
            asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(done) : "l"(bell_p));
            if ((int32_t) (done - target) >= 0) {
                break;
            }
            __nanosleep(64);
        }
        asm volatile("fence.sc.sys;" ::: "memory");
        s_target = target;
    }
    __syncthreads();

    const uint8_t * src = host_base + 64u + ((s_target & 1) ? 16384u : 0u);
    const uint32_t n_bytes = n_blocks * (uint32_t) sizeof(block_iq4_nl);
    const uint32_t n_vec16 = (n_bytes + 15u) >> 4;
    for (uint32_t idx = threadIdx.x; idx < n_vec16; idx += blockDim.x) {
        uint32_t v0, v1, v2, v3;
        const uint8_t * sp = src + (idx << 4);
        asm volatile(
            "ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
            : "l"(sp));
        uint32_t * dp = (uint32_t *) (s_raw + (idx << 4));
        dp[0] = v0;
        dp[1] = v1;
        dp[2] = v2;
        dp[3] = v3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t * gpu_done_p = ((int32_t *) host_base) + 2;
        asm volatile("fence.sc.sys;" ::: "memory");
        asm volatile("st.global.wt.s32 [%0], %1;" :: "l"(gpu_done_p), "r"(s_target) : "memory");
    }

    for (uint32_t b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const uint8_t * bp = s_raw + b * (uint32_t) sizeof(block_iq4_nl);
        const uint16_t d_bits = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        float d;
        asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(d_bits));
        const uint8_t * qs = bp + 2;
        float * y_lo = dst + (b << 5);
        float * y_hi = y_lo + 16;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint8_t q0 = qs[g * 4 + 0];
            const uint8_t q1 = qs[g * 4 + 1];
            const uint8_t q2 = qs[g * 4 + 2];
            const uint8_t q3 = qs[g * 4 + 3];
            const float lo0 = d * s_lut[q0 & 0x0f];
            const float lo1 = d * s_lut[q1 & 0x0f];
            const float lo2 = d * s_lut[q2 & 0x0f];
            const float lo3 = d * s_lut[q3 & 0x0f];
            const float hi0 = d * s_lut[q0 >> 4];
            const float hi1 = d * s_lut[q1 >> 4];
            const float hi2 = d * s_lut[q2 >> 4];
            const float hi3 = d * s_lut[q3 >> 4];
            asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(y_lo + g * 4), "f"(lo0), "f"(lo1), "f"(lo2), "f"(lo3) : "memory");
            asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};"
                :: "l"(y_hi + g * 4), "f"(hi0), "f"(hi1), "f"(hi2), "f"(hi3) : "memory");
        }
    }
}

static bool ggml_cuda_internal_ple_sync_copy_supported(const ggml_tensor * op) {
    if (op->src[0] == nullptr || !ggml_is_contiguous(op) || op->type != GGML_TYPE_F32) {
        return false;
    }
    const int32_t src_type = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    if (src_type != (int32_t) GGML_TYPE_IQ4_NL) {
        return false;
    }
    const int64_t n_elem = ggml_nelements(op);
    if (n_elem <= 0 || (n_elem % QK4_NL) != 0) {
        return false;
    }
    const size_t src_bytes = (size_t) (n_elem / QK4_NL) * sizeof(block_iq4_nl);
    if (src_bytes == 0 || src_bytes > 16384) {
        return false;
    }
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_ple_sync_copy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    uint8_t * host = (uint8_t *) const_cast<void *>(ggml_cuda_internal_address(dst, 0));
    GGML_ASSERT(host != nullptr);
    const uint32_t n_blocks = (uint32_t) (ggml_nelements(dst) / QK4_NL);
    ple_sync_dequant_iq4_nl_ptx<<<1, 256, 0, ctx.stream()>>>((float *) dst->data, host, n_blocks);
    CUDA_CHECK(cudaGetLastError());
}
#endif

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",            ggml_cuda_internal_saxpy_supported,            ggml_cuda_internal_saxpy            },
    { "ggml_internal_top_k_rows",       ggml_cuda_internal_top_k_rows_supported,       ggml_cuda_op_top_k_rows             },
    { "ggml_internal_dflash2_conv",     ggml_cuda_internal_dflash2_conv_supported,     ggml_cuda_internal_dflash2_conv     },
    { "ggml_internal_dflash2_selector", ggml_cuda_internal_dflash2_selector_supported, ggml_cuda_internal_dflash2_selector },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_ple_sync_copy",    ggml_cuda_internal_ple_sync_copy_supported,    ggml_cuda_internal_ple_sync_copy    },
    { "ggml_internal_cache_assign",     ggml_cuda_internal_cache_assign_supported,     ggml_cuda_internal_cache_assign     },
    { "ggml_internal_cache_book",       ggml_cuda_internal_cache_book_supported,       ggml_cuda_internal_cache_book       },
    { "ggml_internal_cache_fill",       ggml_cuda_internal_cache_fill_supported,       ggml_cuda_internal_cache_fill       },
    { "ggml_internal_host_call",        ggml_cuda_internal_host_call_supported,        ggml_cuda_internal_host_call        },
    { "ggml_internal_host_add",         ggml_cuda_internal_host_add_supported,         ggml_cuda_internal_host_add         },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}

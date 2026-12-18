#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cmath>
#include <limits>

namespace cg = cooperative_groups;

// ============================================================================
// Hopper SM90a Persistent Cooperative Vocab-Sharded Rejection Sampler V2
//   - 1 single cooperative launch replaces 8-9 eager kernels:
//       gather_draft_sampled + 6x rs_sharded_* + get_num_sampled_and_rejected
//   - Loads target & draft logits shard ONCE into registers (zero re-reads!)
//   - Built-in 100% exact distributed min_p + top_k + top_p (0 overhead when off!)
//   - Supports c=1..2 (num_logits <= 16, num_reqs <= 8, vocab_local <= 65536)
//   - Must compile WITHOUT --use_fast_math for strict IEEE logf/expf/log1p!
// ============================================================================

constexpr int V2_MAX_LOGITS = 16;
constexpr int V2_MAX_REQS   = 8;
constexpr int V2_MAX_WORLD  = 8;
constexpr int V2_BINS       = 64;
constexpr int V2_EXACT_CAP  = 32;
constexpr int V2_THREADS    = 256;

// --- System-scope NVLink mailbox atomics ---
__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void wait_flag_sys_u32(const uint32_t* ptr, uint32_t tag) {
    // Poll relaxed to avoid per-iteration CCTL.IVALL L1 cache flush on sm_90a;
    // issue one system-scope acquire/release fence upon exit.
    while (ld_relaxed_sys_u32(ptr) != tag) {}
    asm volatile("fence.acq_rel.sys;\n" ::: "memory");
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int64_t ld_cg_i64(const int64_t* ptr) {
    int64_t v;
    asm volatile("ld.global.cg.s64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
    return v;
}

// --- Exact vLLM RNGs (bit-identical to Triton Philox & Murmur3 Gumbel) ---
__device__ __forceinline__ float triton_philox_rand32(int64_t seed, int64_t offset, bool includes_zero) {
    uint32_t k0 = static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32);
    uint32_t c0 = static_cast<uint32_t>(static_cast<uint64_t>(offset) & 0xFFFFFFFFull);
    uint32_t c1 = 0u, c2 = 0u, c3 = 0u;
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t lo0 = c0 * M0;
        uint32_t hi0 = __umulhi(c0, M0);
        uint32_t lo1 = c2 * M1;
        uint32_t hi1 = __umulhi(c2, M1);
        uint32_t nc0 = hi1 ^ c1 ^ k0;
        uint32_t nc1 = lo1;
        uint32_t nc2 = hi0 ^ c3 ^ k1;
        uint32_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0;
        k1 += W1;
    }
    int32_t si = static_cast<int32_t>(c0);
    uint32_t ui = (si == (-2147483647 - 1)) ? 0u : static_cast<uint32_t>(si < 0 ? -si : si);
    float u = static_cast<float>(ui) * 4.6566127342e-10f;
    if (!includes_zero && u < 4.6566127342e-10f) u = 4.6566127342e-10f;
    return u;
}

__device__ __forceinline__ int64_t spec_step_seed(int64_t seed, int64_t step) {
    return seed ^ (step << 32);
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, int s) {
    return (v << s) | (v >> (32 - s));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ float murmur3_uniform32(int64_t seed, int64_t pos, uint32_t offset) {
    uint32_t h = 0u;
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(pos) & 0xFFFFFFFFull));
    h = murmur3_mix(h, offset);
    uint32_t r = murmur3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r >> 16);
    int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
    return static_cast<float>(hi16) * 1.52587890625e-05f
         + (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

__device__ __forceinline__ float log1p_neg_stable(float v) {
    if (v < 0.25f) {
        float p = 1.0f / 8.0f;
        p = 1.0f / 7.0f + v * p;
        p = 1.0f / 6.0f + v * p;
        p = 1.0f / 5.0f + v * p;
        p = 1.0f / 4.0f + v * p;
        p = 1.0f / 3.0f + v * p;
        p = 1.0f / 2.0f + v * p;
        p = 1.0f + v * p;
        return -v * p;
    }
    return logf(fmaxf(1.0f - v, 5.960464477539063e-08f));
}

__device__ __forceinline__ float gumbel_noise_f32(int64_t seed, int64_t pos, uint32_t token_id) {
    float u = murmur3_uniform32(seed, pos, token_id);
    return -logf(-log1p_neg_stable(u));
}

// --- Typed loaders ---
template <typename T>
__device__ __forceinline__ float load_scalar_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_scalar_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_scalar_f32<uint16_t>(const uint16_t* ptr, int64_t idx) {
    return __bfloat162float(__ushort_as_bfloat16(ptr[idx]));
}

template <typename T>
__device__ __forceinline__ void load_vec4_f32(const T* ptr, int64_t idx, float out[4]);

template <>
__device__ __forceinline__ void load_vec4_f32<float>(const float* ptr, int64_t idx, float out[4]) {
    float4 v = *reinterpret_cast<const float4*>(ptr + idx);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <>
__device__ __forceinline__ void load_vec4_f32<uint16_t>(const uint16_t* ptr, int64_t idx, float out[4]) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr + idx);
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ int64_t ld_idx(const void* ptr, int64_t i, bool is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ int64_t get_draft_row(int64_t req_state_idx, const void* row_map, bool rm_i64) {
    if (row_map == nullptr) return req_state_idx;
    int64_t r = ld_idx(row_map, req_state_idx, rm_i64);
    return r > 0 ? r : 0ll;
}

// --- Ordered float <-> int32 for atomicMin/atomicMax on float ---
__device__ __forceinline__ int32_t float_to_ord_i32(float f) {
    int32_t i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ord_i32_to_float(int32_t i) {
    return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

// --- Block reductions (256 threads) ---
__device__ __forceinline__ float block_reduce_max_256(float val, float s[8]) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
    if (lane == 0) s[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        if (lane == 0) s[0] = val;
    }
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float s[8]) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    if (lane == 0) s[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s[0] = val;
    }
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void block_reduce_argmax_256(
    float val, int64_t idx, float sv[8], int64_t si[8], float& out_v, int64_t& out_i
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
    if (lane == 0) { sv[warp] = val; si[warp] = idx; }
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? sv[lane] : -INFINITY;
        idx = (lane < 8) ? si[lane] : 0x7FFFFFFFll;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
            int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
        }
        if (lane == 0) { sv[0] = val; si[0] = idx; }
    }
    __syncthreads();
    out_v = sv[0];
    out_i = si[0];
    __syncthreads();
}

// --- Initial 64-bin nonlinear mapper for delta = t_max - val >= 0 ---
// Bin 0: delta == 0 (exact max)
// Bins 1..32: (0, 4.0] width 0.125
// Bins 33..56: (4.0, 10.0] width 0.25
// Bins 57..62: (10.0, 12.0] width 1/3
// Bin 63: > 12.0 (90%+ of vocab -> zero SMEM atomics, pure register warp-reduce!)
__device__ __forceinline__ int delta_to_bin_r0(float delta) {
    if (delta <= 0.0f) return 0;
    if (delta <= 4.0f) {
        int b = 1 + static_cast<int>(ceilf(delta * 8.0f)) - 1;
        return (b < 1) ? 1 : (b > 32 ? 32 : b);
    }
    if (delta <= 10.0f) {
        int b = 33 + static_cast<int>(ceilf((delta - 4.0f) * 4.0f)) - 1;
        return (b < 33) ? 33 : (b > 56 ? 56 : b);
    }
    if (delta <= 12.0f) {
        int b = 57 + static_cast<int>(ceilf((delta - 10.0f) * 3.0f)) - 1;
        return (b < 57) ? 57 : (b > 62 ? 62 : b);
    }
    return 63;
}

__device__ __forceinline__ void bin_r0_bounds(int b, float g_tmax, float& lo, float& hi) {
    if (b <= 32) {
        hi = g_tmax - static_cast<float>(b - 1) * 0.125f;
        lo = g_tmax - static_cast<float>(b) * 0.125f;
    } else if (b <= 56) {
        hi = g_tmax - (4.0f + static_cast<float>(b - 33) * 0.25f);
        lo = g_tmax - (4.0f + static_cast<float>(b - 32) * 0.25f);
    } else {
        hi = g_tmax - (10.0f + static_cast<float>(b - 57) * (1.0f / 3.0f));
        lo = g_tmax - (10.0f + static_cast<float>(b - 56) * (1.0f / 3.0f));
    }
}

// ============================================================================
// NVLink Symmetric Memory Mailbox Layout (fits cleanly in 512 KB!)
//   2 parity banks x ~210 KB each = ~420 KB <= 512 KB (524288 bytes)
// ============================================================================
struct PersistentRSBank {
    // Phase 1: per-logit stats from each rank
    float   t_max[V2_MAX_WORLD][V2_MAX_LOGITS];
    float   t_sum[V2_MAX_WORLD][V2_MAX_LOGITS];
    int64_t t_arg[V2_MAX_WORLD][V2_MAX_LOGITS];
    float   d_max[V2_MAX_WORLD][V2_MAX_LOGITS];
    float   d_sum[V2_MAX_WORLD][V2_MAX_LOGITS];
    float   t_ds[V2_MAX_WORLD][V2_MAX_LOGITS];
    float   d_ds[V2_MAX_WORLD][V2_MAX_LOGITS];

    // Phase 1.5: 64-bin histogram exchange per logit (4 * 64 * 16 * 8 = 32 KB * 4 = 128 KB max for world=8)
    // Use [V2_MAX_LOGITS][V2_MAX_WORLD][V2_BINS] so each logit's leader accesses contiguous lines!
    int32_t bin_cnt[V2_MAX_LOGITS][V2_MAX_WORLD][V2_BINS];      // 32 KB
    float   bin_wsum[V2_MAX_LOGITS][V2_MAX_WORLD][V2_BINS];     // 32 KB
    float   bin_minv[V2_MAX_LOGITS][V2_MAX_WORLD][V2_BINS];     // 32 KB
    float   bin_maxv[V2_MAX_LOGITS][V2_MAX_WORLD][V2_BINS];     // 32 KB

    // Exact-collect exchange (at most 32 items total across all ranks, store up to 32 per rank)
    int32_t ex_cnt[V2_MAX_LOGITS][V2_MAX_WORLD];                // 512 B
    float   ex_val[V2_MAX_LOGITS][V2_MAX_WORLD][V2_EXACT_CAP];  // 16 KB
    int32_t ex_idx[V2_MAX_LOGITS][V2_MAX_WORLD][V2_EXACT_CAP];  // 16 KB

    // Phase 2: residual mass per logit
    float   rm_local[V2_MAX_WORLD][V2_MAX_LOGITS];              // 512 B

    // Phase 3: resample winner per req
    float   res_val[V2_MAX_WORLD][V2_MAX_REQS];                 // 256 B
    int64_t res_tok[V2_MAX_WORLD][V2_MAX_REQS];                 // 512 B

    // Synchronization flags (per logit and per req, monotonically increasing tags!)
    uint32_t flag_logit[V2_MAX_LOGITS][V2_MAX_WORLD];           // 512 B
    uint32_t flag_req[V2_MAX_REQS][V2_MAX_WORLD];               // 256 B
};

struct PersistentRSMailbox {
    PersistentRSBank banks[2];
};

// Local device scratch workspace (per-rank, ~128 KB, non-symmetric!)
struct PersistentRSScratch {
    // Inline gathered draft_sampled & pos
    int64_t draft_sampled[V2_MAX_LOGITS];
    int64_t pos[V2_MAX_LOGITS];
    int32_t logit_to_req[V2_MAX_LOGITS];

    // Per-CTA reductions (up to 16 CTAs per logit)
    float   cta_tmax[V2_MAX_LOGITS][16];
    float   cta_tsum[V2_MAX_LOGITS][16];
    int64_t cta_targ[V2_MAX_LOGITS][16];
    float   cta_dmax[V2_MAX_LOGITS][16];
    float   cta_dsum[V2_MAX_LOGITS][16];
    float   cta_rm[V2_MAX_LOGITS][16];
    float   cta_rval[V2_MAX_REQS][16];
    int64_t cta_rtok[V2_MAX_REQS][16];

    // Global reduced state per logit
    float   g_tmax[V2_MAX_LOGITS];
    float   g_tsum[V2_MAX_LOGITS];
    float   g_tlse[V2_MAX_LOGITS];
    int64_t g_targ[V2_MAX_LOGITS];
    float   g_dlse[V2_MAX_LOGITS];
    float   g_tds[V2_MAX_LOGITS];
    float   g_dds[V2_MAX_LOGITS];
    float   cum_lp[V2_MAX_LOGITS];

    // Per-rank histogram accumulation & search state (Phase 1.5)
    int32_t l_bin_cnt[V2_MAX_LOGITS][V2_BINS];
    float   l_bin_wsum[V2_MAX_LOGITS][V2_BINS];
    int32_t l_bin_minv_ord[V2_MAX_LOGITS][V2_BINS];
    int32_t l_bin_maxv_ord[V2_MAX_LOGITS][V2_BINS];

    int32_t l_ex_cnt[V2_MAX_LOGITS];
    float   l_ex_val[V2_MAX_LOGITS][V2_EXACT_CAP];
    int32_t l_ex_idx[V2_MAX_LOGITS][V2_EXACT_CAP];

    // Mask search broadcast state per logit
    float   s_lo[V2_MAX_LOGITS];
    float   s_hi[V2_MAX_LOGITS];
    float   s_rem_w[V2_MAX_LOGITS];
    int32_t s_rem_k[V2_MAX_LOGITS];
    int32_t s_mode[V2_MAX_LOGITS];       // 0=DONE, 1=HIST_R0, 2=HIST_LIN, 3=EXACT_COLLECT, 4=TIE_FALLBACK, 5=BIN_R0_CUT
    int32_t s_target_bin[V2_MAX_LOGITS]; // >=0: exact R0 bin filter for mode 2/3/5
    float   s_pivot[V2_MAX_LOGITS];
    int32_t s_cutoff_idx[V2_MAX_LOGITS]; // keep (v > pivot) || (v == pivot && gidx <= cutoff_idx)
    int32_t s_tie_keep[V2_MAX_LOGITS];   // for TIE_FALLBACK: how many ties at pivot to keep on this rank
    int32_t s_tie_cta_cnt[V2_MAX_LOGITS][16];

    // Per-request state
    int32_t accepted_len[V2_MAX_REQS];
    float   rej_tlse[V2_MAX_REQS];
    float   rej_dlse[V2_MAX_REQS];
};

// ============================================================================
// Persistent Cooperative Kernel
//   CTAS_PER_LOGIT = 16 (MAX_ELEMS = 8)  when num_logits <= 8  & vocab_local <= 32768
//   CTAS_PER_LOGIT = 8  (MAX_ELEMS = 16) when num_logits <= 16 & vocab_local <= 32768
// ============================================================================
template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK, bool HAS_MASK, int CTAS_PER_LOGIT, int MAX_ELEMS>
__global__ void __launch_bounds__(V2_THREADS, 1)
rs_sharded_persistent_kernel(
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1, int64_t draft_offset,
    const void* __restrict__ draft_row_map, bool rm_i64,
    // Inline gather_draft_sampled inputs (optional: if input_ids != nullptr, compute inline; else read draft_sampled/pos directly)
    const int32_t* __restrict__ input_ids,
    const int64_t* __restrict__ positions_in,
    const void* __restrict__ logits_indices, bool lidx_i64,
    const int32_t* __restrict__ prefill_len_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    // Or precomputed draft_sampled & pos (used when input_ids == nullptr, e.g. unit tests)
    const void* __restrict__ draft_sampled_in, bool ds_i64,
    const int64_t* __restrict__ pos_in,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const void* __restrict__ expanded_idx_mapping, bool eidx_i64,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const float* __restrict__ min_p_ptr,
    const int32_t* __restrict__ top_k_ptr,
    const float* __restrict__ top_p_ptr,
    int64_t* __restrict__ sampled_out, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    int32_t* __restrict__ num_rejected_out,
    PersistentRSScratch* __restrict__ sc,
    const int64_t* __restrict__ peers,
    int rank, int world,
    int vocab_local, int vocab_offset, int vocab_full,
    int num_reqs, int num_logits,
    bool scale_target_temp,
    bool do_min_p, bool do_top_k, bool do_top_p,
    uint32_t epoch
) {
    cg::grid_group grid = cg::this_grid();

    const int logit_idx = blockIdx.x;
    const int blk       = blockIdx.y;
    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const int warp      = tid >> 5;

    const uint32_t par      = epoch & 1u;
    uint32_t       tag_seq  = (epoch + 1u) * 32u;
    PersistentRSBank* my_bank = &reinterpret_cast<PersistentRSMailbox*>(peers[rank])->banks[par];

    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, logit_idx, eidx_i64);
    const int32_t local_pos     = expanded_local_pos[logit_idx];
    const bool    is_bonus      = (logit_idx + 1 >= num_logits) || (expanded_local_pos[logit_idx + 1] == 0);
    const float   temp          = temp_ptr[req_state_idx];
    const bool    is_greedy     = (temp == 0.0f);
    const float   inv_t         = is_greedy ? 1.0f : (1.0f / temp);
    const float   t_inv         = (scale_target_temp && !is_greedy && temp != 1.0f) ? inv_t : 1.0f;

    // ------------------------------------------------------------------------
    // Phase 0: Inline gather_draft_sampled & logit->req map + single-pass load
    // ------------------------------------------------------------------------
    if (blk == 0 && tid == 0) {
        // Find owning req_idx for logit_idx (num_reqs <= 8, tiny loop)
        int r_owner = 0;
        for (int r = 0; r < num_reqs; ++r) {
            if (logit_idx >= cu_num_logits[r] && logit_idx < cu_num_logits[r + 1]) {
                r_owner = r;
                break;
            }
        }
        sc->logit_to_req[logit_idx] = r_owner;

        if (input_ids != nullptr) {
            int64_t tok_pos_idx = ld_idx(logits_indices, logit_idx, lidx_i64);
            int64_t tok_id = static_cast<int64_t>(input_ids[tok_pos_idx]);
            int64_t p_val  = positions_in[tok_pos_idx];
            int32_t pf_len = prefill_len_ptr[req_state_idx];
            bool is_ph = (local_pos > 0) && (p_val - static_cast<int64_t>(local_pos) < static_cast<int64_t>(pf_len));
            sc->draft_sampled[logit_idx] = is_ph ? -1ll : tok_id;
            sc->pos[logit_idx] = p_val;
        } else {
            sc->draft_sampled[logit_idx] = ld_idx(draft_sampled_in, logit_idx, ds_i64);
            sc->pos[logit_idx] = pos_in[logit_idx];
        }
    }

    // Slice of [0, vocab_local) owned by this CTA: contiguous per CTA, stride-4 vectorized per thread
    // Partition vocab_local into CTAS_PER_LOGIT slices, rounded up to multiple of 4
    const int raw_slice = (vocab_local + CTAS_PER_LOGIT - 1) / CTAS_PER_LOGIT;
    const int slice_len = (raw_slice + 3) & ~3; // <= MAX_ELEMS * 256
    const int v_base    = blk * slice_len;
    const int v_end     = (v_base + slice_len < vocab_local) ? (v_base + slice_len) : vocab_local;

    // Load target & draft logits ONCE into registers!
    // Thread layout: chunk c in [0..MAX_ELEMS/4 - 1], 4 contiguous elems at v_base + (c * 256 + tid) * 4
    float tv[MAX_ELEMS];
    float dv[MAX_ELEMS];
    const TLogit* t_row = target_logits + (int64_t)logit_idx * target_stride;
    const bool load_draft = HAS_DRAFT && !is_bonus && !is_greedy;
    const DLogit* d_row = nullptr;
    if (load_draft) {
        const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
        d_row = draft_logits + drow * draft_s0 + (int64_t)local_pos * draft_s1 + draft_offset;
    }

    #pragma unroll
    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
        const int v0 = v_base + (c * V2_THREADS + tid) * 4;
        if (v0 + 4 <= v_end) {
            load_vec4_f32(t_row, v0, &tv[c * 4]);
            if (load_draft) {
                load_vec4_f32(d_row, v0, &dv[c * 4]);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int vi = v0 + k;
                tv[c * 4 + k] = (vi < v_end) ? load_scalar_f32(t_row, vi) : -INFINITY;
                if (load_draft) {
                    dv[c * 4 + k] = (vi < v_end) ? load_scalar_f32(d_row, vi) : -INFINITY;
                }
            }
        }
        if (t_inv != 1.0f) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (v0 + k < v_end) tv[c * 4 + k] *= t_inv;
            }
        }
        if (load_draft && inv_t != 1.0f) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (v0 + k < v_end) dv[c * 4 + k] *= inv_t;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Phase 1: Local max / argmax / sumexp -> grid.sync -> NVLink Exchange #1
    // ------------------------------------------------------------------------
    __shared__ float   s_f[8];
    __shared__ int64_t s_i[8];

    if (is_greedy) {
        float lmax = -INFINITY;
        int64_t larg = static_cast<int64_t>(vocab_offset + (v_base < vocab_local ? v_base : 0));
        #pragma unroll
        for (int c = 0; c < MAX_ELEMS / 4; ++c) {
            const int v0 = v_base + (c * V2_THREADS + tid) * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int vi = v0 + k;
                float val = tv[c * 4 + k];
                if (vi < v_end && (val > lmax || (val == lmax && (int64_t)(vocab_offset + vi) < larg))) {
                    lmax = val;
                    larg = static_cast<int64_t>(vocab_offset + vi);
                }
            }
        }
        float bmax; int64_t barg;
        block_reduce_argmax_256(lmax, larg, s_f, s_i, bmax, barg);
        if (tid == 0) {
            sc->cta_tmax[logit_idx][blk] = bmax;
            sc->cta_targ[logit_idx][blk] = barg;
        }
    } else {
        float lmax = -INFINITY;
        #pragma unroll
        for (int e = 0; e < MAX_ELEMS; ++e) lmax = fmaxf(lmax, tv[e]);
        float bmax = block_reduce_max_256(lmax, s_f);
        float lsum = 0.0f;
        if (bmax > -INFINITY) {
            #pragma unroll
            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (v0 + k < v_end) lsum += expf(tv[c * 4 + k] - bmax);
                }
            }
        }
        float bsum = block_reduce_sum_256(lsum, s_f);
        if (tid == 0) {
            sc->cta_tmax[logit_idx][blk] = bmax;
            sc->cta_tsum[logit_idx][blk] = (bmax > -INFINITY) ? bsum : 0.0f;
        }
        if (load_draft) {
            float dmax = -INFINITY;
            #pragma unroll
            for (int e = 0; e < MAX_ELEMS; ++e) dmax = fmaxf(dmax, dv[e]);
            float bdmax = block_reduce_max_256(dmax, s_f);
            float dsum = 0.0f;
            if (bdmax > -INFINITY) {
                #pragma unroll
                for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                    const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (v0 + k < v_end) dsum += expf(dv[c * 4 + k] - bdmax);
                    }
                }
            }
            float bdsum = block_reduce_sum_256(dsum, s_f);
            if (tid == 0) {
                sc->cta_dmax[logit_idx][blk] = bdmax;
                sc->cta_dsum[logit_idx][blk] = (bdmax > -INFINITY) ? bdsum : 0.0f;
            }
        }
    }

    // Zero local histogram bins if HAS_MASK (overlapped before grid.sync!)
    if constexpr (HAS_MASK) {
        if (blk == 0 && tid < V2_BINS) {
            sc->l_bin_cnt[logit_idx][tid]      = 0;
            sc->l_bin_wsum[logit_idx][tid]     = 0.0f;
            sc->l_bin_minv_ord[logit_idx][tid] = 0x7FFFFFFF;
            sc->l_bin_maxv_ord[logit_idx][tid] = -0x7FFFFFFF;
        }
        if (blk == 0 && tid == 0) {
            sc->l_ex_cnt[logit_idx] = 0;
        }
    }

    grid.sync();

    // Leader CTA per logit (blk == 0): reduce across CTAS_PER_LOGIT + NVLink Exchange #1
    if (blk == 0) {
        float   r_tmax = -INFINITY, r_tsum = 0.0f;
        int64_t r_targ = 0x7FFFFFFFll;
        float   r_dmax = -INFINITY, r_dsum = 0.0f;
        float   r_tds  = 0.0f, r_dds = 0.0f;

        if (warp == 0) {
            if (is_greedy) {
                float mx = (lane < CTAS_PER_LOGIT) ? sc->cta_tmax[logit_idx][lane] : -INFINITY;
                int64_t arg = (lane < CTAS_PER_LOGIT) ? sc->cta_targ[logit_idx][lane] : 0x7FFFFFFFll;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
                    int64_t oa = __shfl_xor_sync(0xFFFFFFFFu, arg, off);
                    if (ov > mx || (ov == mx && oa < arg)) { mx = ov; arg = oa; }
                }
                r_tmax = mx; r_targ = arg;
            } else {
                float lm = (lane < CTAS_PER_LOGIT) ? sc->cta_tmax[logit_idx][lane] : -INFINITY;
                float tmx = lm;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tmx = fmaxf(tmx, __shfl_xor_sync(0xFFFFFFFFu, tmx, off));
                float tsm = (lane < CTAS_PER_LOGIT && lm > -INFINITY && tmx > -INFINITY)
                            ? (sc->cta_tsum[logit_idx][lane] * expf(lm - tmx)) : 0.0f;
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) tsm += __shfl_xor_sync(0xFFFFFFFFu, tsm, off);
                r_tmax = tmx; r_tsum = tsm;

                if (load_draft) {
                    float dlm = (lane < CTAS_PER_LOGIT) ? sc->cta_dmax[logit_idx][lane] : -INFINITY;
                    float dmx = dlm;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xFFFFFFFFu, dmx, off));
                    float dsm = (lane < CTAS_PER_LOGIT && dlm > -INFINITY && dmx > -INFINITY)
                                ? (sc->cta_dsum[logit_idx][lane] * expf(dlm - dmx)) : 0.0f;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) dsm += __shfl_xor_sync(0xFFFFFFFFu, dsm, off);
                    r_dmax = dmx; r_dsum = dsm;
                }

                // Read t_ds and d_ds if this rank owns draft_sampled[logit_idx + 1]
                if (!is_bonus && lane == 0) {
                    int64_t ds = sc->draft_sampled[logit_idx + 1];
                    if (ds >= vocab_offset && ds < vocab_offset + vocab_local) {
                        int64_t lds = ds - vocab_offset;
                        float tv_ds = load_scalar_f32(t_row, lds);
                        if (t_inv != 1.0f) tv_ds *= t_inv;
                        r_tds = tv_ds;
                        if (load_draft) {
                            r_dds = load_scalar_f32(d_row, lds) * inv_t;
                        }
                    }
                }
                r_tds = __shfl_sync(0xFFFFFFFFu, r_tds, 0);
                r_dds = __shfl_sync(0xFFFFFFFFu, r_dds, 0);
            }

            // NVLink Exchange #1 (parallel per logit_idx!)
            uint32_t tag = tag_seq++;
            if (lane < world) {
                PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[lane])->banks[par];
                pb->t_max[rank][logit_idx] = r_tmax;
                pb->t_sum[rank][logit_idx] = r_tsum;
                pb->t_arg[rank][logit_idx] = r_targ;
                pb->d_max[rank][logit_idx] = r_dmax;
                pb->d_sum[rank][logit_idx] = r_dsum;
                pb->t_ds[rank][logit_idx]  = r_tds;
                pb->d_ds[rank][logit_idx]  = r_dds;
                st_release_sys_u32(&pb->flag_logit[logit_idx][rank], tag);
                wait_flag_sys_u32(&my_bank->flag_logit[logit_idx][lane], tag);
            }
            __syncwarp();

            if (lane == 0) {
                if (is_greedy) {
                    float gmx = -INFINITY;
                    int64_t garg = 0x7FFFFFFFll;
                    for (int p = 0; p < world; ++p) {
                        float v = ld_cg_f32(&my_bank->t_max[p][logit_idx]);
                        int64_t a = ld_cg_i64(&my_bank->t_arg[p][logit_idx]);
                        if (v > gmx || (v == gmx && a < garg)) { gmx = v; garg = a; }
                    }
                    sc->g_tmax[logit_idx] = gmx;
                    sc->g_targ[logit_idx] = garg;
                } else {
                    float gmx = -INFINITY;
                    for (int p = 0; p < world; ++p) gmx = fmaxf(gmx, ld_cg_f32(&my_bank->t_max[p][logit_idx]));
                    float gsm = 0.0f;
                    if (gmx > -INFINITY) {
                        for (int p = 0; p < world; ++p) {
                            float lm = ld_cg_f32(&my_bank->t_max[p][logit_idx]);
                            if (lm > -INFINITY) gsm += ld_cg_f32(&my_bank->t_sum[p][logit_idx]) * expf(lm - gmx);
                        }
                    }
                    sc->g_tmax[logit_idx] = gmx;
                    sc->g_tsum[logit_idx] = (gmx > -INFINITY) ? gsm : 0.0f;
                    sc->g_tlse[logit_idx] = (gmx > -INFINITY) ? (gmx + logf(gsm)) : -INFINITY;

                    if (load_draft) {
                        float dgmx = -INFINITY;
                        for (int p = 0; p < world; ++p) dgmx = fmaxf(dgmx, ld_cg_f32(&my_bank->d_max[p][logit_idx]));
                        float dgsm = 0.0f;
                        if (dgmx > -INFINITY) {
                            for (int p = 0; p < world; ++p) {
                                float lm = ld_cg_f32(&my_bank->d_max[p][logit_idx]);
                                if (lm > -INFINITY) dgsm += ld_cg_f32(&my_bank->d_sum[p][logit_idx]) * expf(lm - dgmx);
                            }
                        }
                        sc->g_dlse[logit_idx] = (dgmx > -INFINITY) ? (dgmx + logf(dgsm)) : -INFINITY;
                    }
                    if (!is_bonus) {
                        int64_t ds = sc->draft_sampled[logit_idx + 1];
                        if (ds >= 0) {
                            int owner = static_cast<int>(ds / vocab_local);
                            sc->g_tds[logit_idx] = ld_cg_f32(&my_bank->t_ds[owner][logit_idx]);
                            sc->g_dds[logit_idx] = ld_cg_f32(&my_bank->d_ds[owner][logit_idx]);
                        }
                    }
                }
            }
        }
    }

    grid.sync();

    // ------------------------------------------------------------------------
    // Phase 1.5 (HAS_MASK): Exact Distributed min_p + top_k + top_p on tv[]
    // ------------------------------------------------------------------------
    if constexpr (HAS_MASK) {
        const float g_tmax = sc->g_tmax[logit_idx];
        const float r_minp = (do_min_p && !is_greedy) ? min_p_ptr[req_state_idx] : 0.0f;
        const int32_t r_topk = (do_top_k && !is_greedy) ? top_k_ptr[req_state_idx] : vocab_full;
        const float r_topp = (do_top_p && !is_greedy) ? top_p_ptr[req_state_idx] : 1.0f;

        const bool active_minp = (!is_greedy && r_minp > 0.0f && g_tmax > -INFINITY);
        const bool active_topk = (!is_greedy && r_topk < vocab_full && g_tmax > -INFINITY);
        const bool active_topp = (!is_greedy && r_topp < 1.0f && g_tmax > -INFINITY);

        // 1.5a: min_p (zero sync!)
        if (active_minp) {
            const float thresh = g_tmax + logf(r_minp);
            #pragma unroll
            for (int e = 0; e < MAX_ELEMS; ++e) {
                if (tv[e] < thresh) tv[e] = -INFINITY;
            }
        }

        // Helper lambda-style macro for 2-stage (top_k then top_p) exact distributed search
        // Stage 0 = top_k (if do_top_k), Stage 1 = top_p (if do_top_p)
        __shared__ int32_t s_bcnt[V2_BINS];
        __shared__ float   s_bwsum[V2_BINS];
        __shared__ int32_t s_bmin[V2_BINS];
        __shared__ int32_t s_bmax[V2_BINS];
        // Per-warp private count/wsum histograms (4 KB SMEM -> ZERO cross-warp atomic stalls!)
        __shared__ int32_t s_wcnt_h[8][V2_BINS];
        __shared__ float   s_wwsum_h[8][V2_BINS];

        for (int stage = 0; stage < 2; ++stage) {
            if (stage == 0 && !do_top_k) continue;
            if (stage == 1 && !do_top_p) continue;
            const bool is_topp_stage = (stage == 1);
            const bool active_stage  = is_topp_stage ? active_topp : active_topk;

            if (blk == 0 && tid == 0) {
                sc->s_mode[logit_idx] = active_stage ? 1 : 0;
                sc->s_target_bin[logit_idx] = -1;
                sc->s_lo[logit_idx]   = -INFINITY;
                sc->s_hi[logit_idx]   = g_tmax;
                sc->s_rem_k[logit_idx] = r_topk;
                sc->s_rem_w[logit_idx] = 0.0f; // initialized on round 0
                sc->s_pivot[logit_idx] = -INFINITY;
                sc->s_cutoff_idx[logit_idx] = vocab_full;
                sc->s_tie_keep[logit_idx] = 0;
            }
            grid.sync();

            // Up to 4 histogram rounds (typically 1 round for top_p!)
            const bool skip_bin63_exp = is_topp_stage && !active_minp && !active_topk;
            for (int rnd = 0; rnd < 4; ++rnd) {
                int mode = sc->s_mode[logit_idx];
                if (mode == 1 || mode == 2) {
                    if (tid < V2_BINS) {
                        s_bmin[tid]  = 0x7FFFFFFF;
                        s_bmax[tid]  = -0x7FFFFFFF;
                    }
                    // Each warp zeroes its own 64 bins (2 ops per lane!)
                    s_wcnt_h[warp][lane]      = 0;
                    s_wcnt_h[warp][lane + 32] = 0;
                    s_wwsum_h[warp][lane]      = 0.0f;
                    s_wwsum_h[warp][lane + 32] = 0.0f;
                    __syncthreads();

                    const float lo_v = sc->s_lo[logit_idx];
                    const float hi_v = sc->s_hi[logit_idx];
                    const int32_t tbin = sc->s_target_bin[logit_idx];
                    const float span = hi_v - lo_v;
                    const float inv_span = (span > 0.0f) ? (static_cast<float>(V2_BINS) / span) : 0.0f;

                    // Bin 63 (the 90%+ tail where delta > 12) accumulated in registers -> 1 warp-reduce, ZERO SMEM atomics!
                    int32_t tail_cnt = 0;
                    float   tail_w   = 0.0f;
                    int32_t tail_min = 0x7FFFFFFF;
                    int32_t tail_max = -0x7FFFFFFF;

                    if (mode == 1) {
                        // Round 0 fast path: ZERO cross-warp s_bmin/s_bmax atomics on bins 0..62,
                        // and ZERO expf() on bin 63 when skip_bin63_exp is true!
                        #pragma unroll
                        for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                            const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                int vi = v0 + k;
                                if (vi < v_end) {
                                    float val = tv[c * 4 + k];
                                    if (val > -INFINITY) {
                                        int b = delta_to_bin_r0(g_tmax - val);
                                        if (b == 63) {
                                            tail_cnt++;
                                            if (is_topp_stage && !skip_bin63_exp) tail_w += expf(val - g_tmax);
                                            int32_t ov = float_to_ord_i32(val);
                                            if (ov < tail_min) tail_min = ov;
                                            if (ov > tail_max) tail_max = ov;
                                        } else {
                                            atomicAdd(&s_wcnt_h[warp][b], 1);
                                            if (is_topp_stage) atomicAdd(&s_wwsum_h[warp][b], expf(val - g_tmax));
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Linear refinement round (tiny subset of vocab!)
                        #pragma unroll
                        for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                            const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                int vi = v0 + k;
                                if (vi < v_end) {
                                    float val = tv[c * 4 + k];
                                    if (val > -INFINITY) {
                                        bool in_range = (tbin >= 0) ? (delta_to_bin_r0(g_tmax - val) == tbin)
                                                                    : (val >= lo_v && val <= hi_v);
                                        if (in_range) {
                                            int bi = static_cast<int>((hi_v - val) * inv_span);
                                            if (bi < 0) bi = 0;
                                            if (bi >= V2_BINS) bi = V2_BINS - 1;
                                            atomicAdd(&s_wcnt_h[warp][bi], 1);
                                            if (is_topp_stage) atomicAdd(&s_wwsum_h[warp][bi], expf(val - g_tmax));
                                            int32_t ov = float_to_ord_i32(val);
                                            atomicMin(&s_bmin[bi], ov);
                                            atomicMax(&s_bmax[bi], ov);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Warp-reduce bin 63 ONCE per warp (only needed in mode == 1)!
                    if (mode == 1) {
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            tail_cnt += __shfl_xor_sync(0xFFFFFFFFu, tail_cnt, off);
                            if (is_topp_stage && !skip_bin63_exp) tail_w += __shfl_xor_sync(0xFFFFFFFFu, tail_w, off);
                            tail_min = min(tail_min, __shfl_xor_sync(0xFFFFFFFFu, tail_min, off));
                            tail_max = max(tail_max, __shfl_xor_sync(0xFFFFFFFFu, tail_max, off));
                        }
                        if (lane == 0 && tail_cnt > 0) {
                            s_wcnt_h[warp][63] = tail_cnt;
                            s_wwsum_h[warp][63] = tail_w;
                            atomicMin(&s_bmin[63], tail_min);
                            atomicMax(&s_bmax[63], tail_max);
                        }
                    }
                    __syncthreads();

                    if (tid < V2_BINS) {
                        int32_t c_sum = 0;
                        float   w_sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < 8; ++w) {
                            c_sum += s_wcnt_h[w][tid];
                            if (is_topp_stage) w_sum += s_wwsum_h[w][tid];
                        }
                        if (c_sum > 0) {
                            atomicAdd(&sc->l_bin_cnt[logit_idx][tid], c_sum);
                            if (is_topp_stage) atomicAdd(&sc->l_bin_wsum[logit_idx][tid], w_sum);
                            if (mode == 2 || tid == 63) {
                                atomicMin(&sc->l_bin_minv_ord[logit_idx][tid], s_bmin[tid]);
                                atomicMax(&sc->l_bin_maxv_ord[logit_idx][tid], s_bmax[tid]);
                            }
                        }
                    }
                }

                grid.sync();

                if (blk == 0) {
                    int mode = sc->s_mode[logit_idx];
                    if (mode == 1 || mode == 2) {
                        // Exchange 64 bins across world ranks in parallel!
                        uint32_t tag = tag_seq++;
                        for (int p = 0; p < world; ++p) {
                            PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[p])->banks[par];
                            if (tid < V2_BINS) {
                                int32_t cnt = sc->l_bin_cnt[logit_idx][tid];
                                pb->bin_cnt[logit_idx][rank][tid]  = cnt;
                                if (is_topp_stage) pb->bin_wsum[logit_idx][rank][tid] = sc->l_bin_wsum[logit_idx][tid];
                                if (mode == 2 || tid == 63) {
                                    pb->bin_minv[logit_idx][rank][tid] = (cnt > 0) ? ord_i32_to_float(sc->l_bin_minv_ord[logit_idx][tid]) : INFINITY;
                                    pb->bin_maxv[logit_idx][rank][tid] = (cnt > 0) ? ord_i32_to_float(sc->l_bin_maxv_ord[logit_idx][tid]) : -INFINITY;
                                }
                            }
                        }
                        // Reset local scratch bins for next round
                        if (tid < V2_BINS) {
                            sc->l_bin_cnt[logit_idx][tid]      = 0;
                            sc->l_bin_wsum[logit_idx][tid]     = 0.0f;
                            sc->l_bin_minv_ord[logit_idx][tid] = 0x7FFFFFFF;
                            sc->l_bin_maxv_ord[logit_idx][tid] = -0x7FFFFFFF;
                        }
                        __syncthreads();
                        if (tid < world) {
                            PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[tid])->banks[par];
                            st_release_sys_u32(&pb->flag_logit[logit_idx][rank], tag);
                            wait_flag_sys_u32(&my_bank->flag_logit[logit_idx][tid], tag);
                        }
                        __syncthreads();

                        // Combine 64 bins in parallel across threads 0..63
                        if (tid < V2_BINS) {
                            int32_t gc = 0;
                            float gw = 0.0f, gmin = INFINITY, gmax = -INFINITY;
                            for (int p = 0; p < world; ++p) {
                                int32_t c = ld_cg_i32(&my_bank->bin_cnt[logit_idx][p][tid]);
                                gc += c;
                                if (is_topp_stage) gw += ld_cg_f32(&my_bank->bin_wsum[logit_idx][p][tid]);
                                if ((mode == 2 || tid == 63) && c > 0) {
                                    gmin = fminf(gmin, ld_cg_f32(&my_bank->bin_minv[logit_idx][p][tid]));
                                    gmax = fmaxf(gmax, ld_cg_f32(&my_bank->bin_maxv[logit_idx][p][tid]));
                                }
                            }
                            s_bcnt[tid]  = gc;
                            s_bwsum[tid] = gw;
                            if (mode == 2 || tid == 63) {
                                s_bmin[tid]  = __float_as_int(gmin);
                                s_bmax[tid]  = __float_as_int(gmax);
                            }
                        }
                        __syncthreads();

                        if (tid == 0) {
                            if (!is_topp_stage) {
                                // top_k selection
                                int32_t rem_k = sc->s_rem_k[logit_idx];
                                int32_t cum = 0;
                                int b_star = -1;
                                for (int b = 0; b < V2_BINS; ++b) {
                                    if (b_star < 0 && cum + s_bcnt[b] >= rem_k) {
                                        b_star = b;
                                        break;
                                    }
                                    cum += s_bcnt[b];
                                }
                                if (b_star < 0) {
                                    sc->s_pivot[logit_idx] = -INFINITY;
                                    sc->s_cutoff_idx[logit_idx] = vocab_full;
                                    sc->s_mode[logit_idx] = 0;
                                } else {
                                    int32_t cnt = s_bcnt[b_star];
                                    sc->s_rem_k[logit_idx] = rem_k - cum;
                                    if (mode == 1 && b_star > 0 && b_star < 63) {
                                        if (cnt == 1) {
                                            sc->s_target_bin[logit_idx] = b_star;
                                            sc->s_mode[logit_idx] = 5; // BIN_R0_CUT
                                        } else if (cnt <= V2_EXACT_CAP) {
                                            sc->s_target_bin[logit_idx] = b_star;
                                            sc->s_mode[logit_idx] = 3; // EXACT_COLLECT by bin
                                        } else {
                                            float lo_b, hi_b;
                                            bin_r0_bounds(b_star, g_tmax, lo_b, hi_b);
                                            sc->s_target_bin[logit_idx] = b_star;
                                            sc->s_lo[logit_idx] = lo_b;
                                            sc->s_hi[logit_idx] = hi_b;
                                            sc->s_mode[logit_idx] = 2; // HIST_LIN
                                        }
                                    } else {
                                        float b_min = (mode == 1 && b_star == 0) ? g_tmax : __int_as_float(s_bmin[b_star]);
                                        float b_max = (mode == 1 && b_star == 0) ? g_tmax : __int_as_float(s_bmax[b_star]);
                                        sc->s_target_bin[logit_idx] = -1;
                                        if (cnt == 1 || b_min == b_max) {
                                            sc->s_pivot[logit_idx] = b_min;
                                            sc->s_cutoff_idx[logit_idx] = vocab_full;
                                            sc->s_mode[logit_idx] = 0;
                                        } else if (cnt <= V2_EXACT_CAP) {
                                            sc->s_lo[logit_idx] = b_min;
                                            sc->s_hi[logit_idx] = b_max;
                                            sc->s_mode[logit_idx] = 3;
                                        } else if (rnd == 3) {
                                            sc->s_pivot[logit_idx] = b_min;
                                            sc->s_cutoff_idx[logit_idx] = vocab_full;
                                            sc->s_mode[logit_idx] = 0;
                                        } else {
                                            sc->s_lo[logit_idx] = b_min;
                                            sc->s_hi[logit_idx] = b_max;
                                            sc->s_mode[logit_idx] = 2;
                                        }
                                    }
                                }
                            } else {
                                // top_p selection
                                float rem_w = sc->s_rem_w[logit_idx];
                                if (rnd == 0) {
                                    float Z = 0.0f;
                                    if (skip_bin63_exp) {
                                        Z = sc->g_tsum[logit_idx];
                                        float s062 = 0.0f;
                                        for (int b = 0; b < 63; ++b) s062 += s_bwsum[b];
                                        s_bwsum[63] = fmaxf(Z - s062, 0.0f);
                                    } else {
                                        for (int b = 0; b < V2_BINS; ++b) Z += s_bwsum[b];
                                    }
                                    rem_w = r_topp * Z;
                                }
                                float cum_w = 0.0f;
                                int b_star = -1;
                                int last_ne = 0;
                                for (int b = 0; b < V2_BINS; ++b) {
                                    if (s_bcnt[b] > 0) last_ne = b;
                                    if (b_star < 0 && s_bcnt[b] > 0 && cum_w + s_bwsum[b] >= rem_w) {
                                        b_star = b;
                                        break;
                                    }
                                    cum_w += s_bwsum[b];
                                }
                                if (b_star < 0) b_star = last_ne;
                                int32_t cnt = s_bcnt[b_star];
                                float new_rem = fmaxf(rem_w - cum_w, 0.0f);
                                sc->s_rem_w[logit_idx] = new_rem;

                                if (mode == 1 && b_star > 0 && b_star < 63) {
                                    if (cnt == 1) {
                                        sc->s_target_bin[logit_idx] = b_star;
                                        sc->s_mode[logit_idx] = 5; // BIN_R0_CUT
                                    } else if (cnt <= V2_EXACT_CAP) {
                                        sc->s_target_bin[logit_idx] = b_star;
                                        sc->s_mode[logit_idx] = 3; // EXACT_COLLECT by bin
                                    } else {
                                        float lo_b, hi_b;
                                        bin_r0_bounds(b_star, g_tmax, lo_b, hi_b);
                                        sc->s_target_bin[logit_idx] = b_star;
                                        sc->s_lo[logit_idx] = lo_b;
                                        sc->s_hi[logit_idx] = hi_b;
                                        sc->s_mode[logit_idx] = 2; // HIST_LIN
                                    }
                                } else {
                                    float b_min = (mode == 1 && b_star == 0) ? g_tmax : __int_as_float(s_bmin[b_star]);
                                    float b_max = (mode == 1 && b_star == 0) ? g_tmax : __int_as_float(s_bmax[b_star]);
                                    sc->s_target_bin[logit_idx] = -1;
                                    if (cnt == 1) {
                                        sc->s_pivot[logit_idx] = b_min;
                                        sc->s_cutoff_idx[logit_idx] = vocab_full;
                                        sc->s_mode[logit_idx] = 0;
                                    } else if (b_min == b_max || rnd == 3) {
                                        float w1 = expf(b_max - g_tmax);
                                        int32_t need = (w1 > 0.0f) ? static_cast<int32_t>(ceilf(new_rem / w1)) : cnt;
                                        if (need < 1 && cum_w == 0.0f) need = 1;
                                        if (need >= cnt) {
                                            sc->s_pivot[logit_idx] = b_min;
                                            sc->s_cutoff_idx[logit_idx] = vocab_full;
                                            sc->s_mode[logit_idx] = 0;
                                        } else {
                                            int32_t prec = 0;
                                            for (int p = 0; p < rank; ++p) prec += ld_cg_i32(&my_bank->bin_cnt[logit_idx][p][b_star]);
                                            int32_t my_keep = need - prec;
                                            if (my_keep < 0) my_keep = 0;
                                            sc->s_pivot[logit_idx] = b_max;
                                            sc->s_lo[logit_idx] = b_min;
                                            sc->s_hi[logit_idx] = b_max;
                                            sc->s_tie_keep[logit_idx] = my_keep;
                                            sc->s_mode[logit_idx] = 4; // TIE_FALLBACK
                                        }
                                    } else if (cnt <= V2_EXACT_CAP) {
                                        sc->s_lo[logit_idx] = b_min;
                                        sc->s_hi[logit_idx] = b_max;
                                        sc->s_mode[logit_idx] = 3; // EXACT_COLLECT
                                    } else {
                                        sc->s_lo[logit_idx] = b_min;
                                        sc->s_hi[logit_idx] = b_max;
                                        sc->s_mode[logit_idx] = 2; // HIST_LIN
                                    }
                                }
                            }
                        }
                    }
                }
                grid.sync();

                bool any_hist = false;
                for (int l = 0; l < num_logits; ++l) {
                    int ml = sc->s_mode[l];
                    if (ml == 1 || ml == 2) { any_hist = true; break; }
                }
                if (!any_hist) break;
            }

            // EXACT_COLLECT pass (only if any logit has s_mode == 3!)
            bool any_exact = false;
            for (int l = 0; l < num_logits; ++l) {
                if (sc->s_mode[l] == 3) { any_exact = true; break; }
            }
            if (any_exact) {
                int mode = sc->s_mode[logit_idx];
                if (mode == 3) {
                    const float lo_v = sc->s_lo[logit_idx];
                    const float hi_v = sc->s_hi[logit_idx];
                    const int32_t tbin = sc->s_target_bin[logit_idx];
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int vi = v0 + k;
                            if (vi < v_end) {
                                float val = tv[c * 4 + k];
                                bool match = (tbin >= 0) ? (val > -INFINITY && delta_to_bin_r0(g_tmax - val) == tbin)
                                                         : (val >= lo_v && val <= hi_v);
                                if (match) {
                                    int pos_ex = atomicAdd(&sc->l_ex_cnt[logit_idx], 1);
                                    if (pos_ex < V2_EXACT_CAP) {
                                        sc->l_ex_val[logit_idx][pos_ex] = val;
                                        sc->l_ex_idx[logit_idx][pos_ex] = vocab_offset + vi;
                                    }
                                }
                            }
                        }
                    }
                }
                grid.sync();

                if (blk == 0 && sc->s_mode[logit_idx] == 3) {
                    uint32_t tag = tag_seq++;
                    int32_t my_n = sc->l_ex_cnt[logit_idx];
                    if (my_n > V2_EXACT_CAP) my_n = V2_EXACT_CAP;
                    for (int p = 0; p < world; ++p) {
                        PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[p])->banks[par];
                        if (tid == 0) pb->ex_cnt[logit_idx][rank] = my_n;
                        if (tid < my_n) {
                            pb->ex_val[logit_idx][rank][tid] = sc->l_ex_val[logit_idx][tid];
                            pb->ex_idx[logit_idx][rank][tid] = sc->l_ex_idx[logit_idx][tid];
                        }
                    }
                    if (tid == 0) sc->l_ex_cnt[logit_idx] = 0;
                    __syncthreads();
                    if (tid < world) {
                        PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[tid])->banks[par];
                        st_release_sys_u32(&pb->flag_logit[logit_idx][rank], tag);
                        wait_flag_sys_u32(&my_bank->flag_logit[logit_idx][tid], tag);
                    }
                    __syncthreads();

                    // Thread 0 gathers all <= 32 items and insertion-sorts (val desc, idx asc) in SMEM (0 stack spill!)
                    __shared__ float   s_ex_vals[V2_EXACT_CAP];
                    __shared__ int32_t s_ex_idxs[V2_EXACT_CAP];
                    if (tid == 0) {
                        int total = 0;
                        for (int p = 0; p < world; ++p) {
                            int32_t n = ld_cg_i32(&my_bank->ex_cnt[logit_idx][p]);
                            for (int j = 0; j < n && total < V2_EXACT_CAP; ++j) {
                                s_ex_vals[total] = ld_cg_f32(&my_bank->ex_val[logit_idx][p][j]);
                                s_ex_idxs[total] = ld_cg_i32(&my_bank->ex_idx[logit_idx][p][j]);
                                total++;
                            }
                        }
                        for (int a = 1; a < total; ++a) {
                            float kv = s_ex_vals[a]; int32_t ki = s_ex_idxs[a];
                            int b = a - 1;
                            while (b >= 0 && (s_ex_vals[b] < kv || (s_ex_vals[b] == kv && s_ex_idxs[b] > ki))) {
                                s_ex_vals[b + 1] = s_ex_vals[b]; s_ex_idxs[b + 1] = s_ex_idxs[b];
                                --b;
                            }
                            s_ex_vals[b + 1] = kv; s_ex_idxs[b + 1] = ki;
                        }
                        if (!is_topp_stage) {
                            int32_t pick = sc->s_rem_k[logit_idx] - 1;
                            if (pick < 0) pick = 0;
                            if (pick >= total) pick = total - 1;
                            sc->s_pivot[logit_idx] = s_ex_vals[pick];
                            sc->s_cutoff_idx[logit_idx] = vocab_full; // top_k keeps all ties at kth_val
                        } else {
                            float rem_w = sc->s_rem_w[logit_idx];
                            float cw = 0.0f;
                            int pick = total - 1;
                            for (int j = 0; j < total; ++j) {
                                cw += expf(s_ex_vals[j] - g_tmax);
                                if (cw >= rem_w) { pick = j; break; }
                            }
                            sc->s_pivot[logit_idx] = s_ex_vals[pick];
                            sc->s_cutoff_idx[logit_idx] = s_ex_idxs[pick];
                        }
                        sc->s_mode[logit_idx] = 0;
                    }
                }
                grid.sync();
            }

            // Apply stage mask to registers tv[]!
            // Check uniformly across all logits whether any logit needs TIE_FALLBACK grid.sync()
            bool any_tie = false;
            for (int l = 0; l < num_logits; ++l) {
                if (sc->s_mode[l] == 4) { any_tie = true; break; }
            }
            if (any_tie) {
                if (active_stage && sc->s_mode[logit_idx] == 4) {
                    const float lo_v = sc->s_lo[logit_idx];
                    const float hi_v = sc->s_hi[logit_idx];
                    int my_cnt = 0;
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int vi = v0 + k;
                            if (vi < v_end && tv[c * 4 + k] >= lo_v && tv[c * 4 + k] <= hi_v) my_cnt++;
                        }
                    }
                    float fc = block_reduce_sum_256(static_cast<float>(my_cnt), s_f);
                    if (tid == 0) sc->s_tie_cta_cnt[logit_idx][blk] = static_cast<int32_t>(fc);
                }
                grid.sync();
            }

            if (active_stage) {
                int mode = sc->s_mode[logit_idx];
                if (mode == 4) {
                    const float lo_v = sc->s_lo[logit_idx];
                    const float hi_v = sc->s_hi[logit_idx];
                    int my_cnt = 0;
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int vi = v0 + k;
                            if (vi < v_end && tv[c * 4 + k] >= lo_v && tv[c * 4 + k] <= hi_v) my_cnt++;
                        }
                    }
                    int32_t my_keep = sc->s_tie_keep[logit_idx];
                    int32_t prec_cta = 0;
                    for (int b = 0; b < blk; ++b) prec_cta += sc->s_tie_cta_cnt[logit_idx][b];
                    int32_t cta_budget = my_keep - prec_cta;
                    __shared__ int32_t s_wcnt[8];
                    int w_scan = my_cnt;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int prev = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
                        if (lane >= off) w_scan += prev;
                    }
                    if (lane == 31) s_wcnt[warp] = w_scan;
                    __syncthreads();
                    if (warp == 0 && lane < 8) {
                        int ws = s_wcnt[lane];
                        #pragma unroll
                        for (int off = 1; off < 8; off <<= 1) {
                            int prev = __shfl_up_sync(0xFFu, ws, off);
                            if (lane >= off) ws += prev;
                        }
                        s_wcnt[lane] = ws;
                    }
                    __syncthreads();
                    int thr_base = ((warp > 0) ? s_wcnt[warp - 1] : 0) + (w_scan - my_cnt);
                    int seen = 0;
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int vi = v0 + k;
                            if (vi < v_end) {
                                float val = tv[c * 4 + k];
                                if (val < lo_v) {
                                    tv[c * 4 + k] = -INFINITY;
                                } else if (val <= hi_v) {
                                    if (thr_base + seen >= cta_budget) tv[c * 4 + k] = -INFINITY;
                                    seen++;
                                }
                            }
                        }
                    }
                } else if (mode == 5) {
                    const int32_t cut_bin = sc->s_target_bin[logit_idx];
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int vi = v0 + k;
                            if (vi < v_end) {
                                float val = tv[c * 4 + k];
                                if (val > -INFINITY && delta_to_bin_r0(g_tmax - val) > cut_bin) {
                                    tv[c * 4 + k] = -INFINITY;
                                }
                            }
                        }
                    }
                } else {
                    const float pivot = sc->s_pivot[logit_idx];
                    const int32_t cut_idx = sc->s_cutoff_idx[logit_idx];
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            int vi = v0 + k;
                            if (vi < v_end) {
                                float val = tv[c * 4 + k];
                                if (val < pivot || (val == pivot && (vocab_offset + vi) > cut_idx)) {
                                    tv[c * 4 + k] = -INFINITY;
                                }
                            }
                        }
                    }
                }
            }
            if (stage == 0 && do_top_p) {
                grid.sync();
            }
        } // end stage loop (top_k, top_p)

        // 1.5c: Refresh post-mask target LSE and post-mask t_ds from registers!
        if (!is_greedy && (active_minp || active_topk || active_topp)) {
            float lsum = 0.0f;
            const int64_t ds_next = (!is_bonus) ? sc->draft_sampled[logit_idx + 1] : -1ll;
            const int lds = (ds_next >= vocab_offset && ds_next < vocab_offset + vocab_local)
                            ? static_cast<int>(ds_next - vocab_offset) : -1;
            if (g_tmax > -INFINITY) {
                #pragma unroll
                for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                    const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int vi = v0 + k;
                        if (vi < v_end) {
                            float val = tv[c * 4 + k];
                            if (val > -INFINITY) lsum += expf(val - g_tmax);
                            if (vi == lds) sc->g_tds[logit_idx] = val; // local scratch temporarily holds my rank's post-mask t_ds
                        }
                    }
                }
            }
            float bsum = block_reduce_sum_256(lsum, s_f);
            if (tid == 0) sc->cta_tsum[logit_idx][blk] = bsum;
        }
        grid.sync();

        if (blk == 0 && warp == 0 && !is_greedy && (active_minp || active_topk || active_topp)) {
            float r_tsum = (lane < CTAS_PER_LOGIT) ? sc->cta_tsum[logit_idx][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) r_tsum += __shfl_xor_sync(0xFFFFFFFFu, r_tsum, off);
            float r_tds = sc->g_tds[logit_idx];
            uint32_t tag = tag_seq++;
            if (lane < world) {
                PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[lane])->banks[par];
                pb->t_sum[rank][logit_idx] = r_tsum;
                pb->t_ds[rank][logit_idx]  = r_tds;
                st_release_sys_u32(&pb->flag_logit[logit_idx][rank], tag);
                wait_flag_sys_u32(&my_bank->flag_logit[logit_idx][lane], tag);
            }
            __syncwarp();
            if (lane == 0) {
                float gsm = 0.0f;
                for (int p = 0; p < world; ++p) gsm += ld_cg_f32(&my_bank->t_sum[p][logit_idx]);
                sc->g_tlse[logit_idx] = (g_tmax > -INFINITY && gsm > 0.0f) ? (g_tmax + logf(gsm)) : -INFINITY;
                if (!is_bonus) {
                    int64_t ds = sc->draft_sampled[logit_idx + 1];
                    if (ds >= 0) {
                        int owner = static_cast<int>(ds / vocab_local);
                        sc->g_tds[logit_idx] = ld_cg_f32(&my_bank->t_ds[owner][logit_idx]);
                    }
                }
            }
        }
        grid.sync();
    } // end HAS_MASK

    // ------------------------------------------------------------------------
    // Phase 1.8: Compute cumulative_log_p per request (USE_BLOCK)
    // ------------------------------------------------------------------------
    if constexpr (USE_BLOCK) {
        if (blk == 0 && local_pos == 0 && tid == 0 && !is_greedy) {
            const int req_idx = sc->logit_to_req[logit_idx];
            const int start_i = cu_num_logits[req_idx];
            const int num_draft = cu_num_logits[req_idx + 1] - start_i - 1;
            float log_p = 0.0f;
            for (int i = 0; i < num_draft; ++i) {
                int li = start_i + i;
                int64_t ds = sc->draft_sampled[li + 1];
                if (ds >= 0) {
                    float t_val = sc->g_tds[li];
                    float t_lp  = (t_val > -INFINITY) ? (t_val - sc->g_tlse[li]) : -INFINITY;
                    float d_lp  = 0.0f;
                    if constexpr (HAS_DRAFT) {
                        d_lp = sc->g_dds[li] - sc->g_dlse[li];
                    }
                    log_p = fminf(log_p + (t_lp - d_lp), 0.0f);
                }
                sc->cum_lp[li] = log_p;
            }
        }
        grid.sync();
    }

    // ------------------------------------------------------------------------
    // Phase 2: Residual Mass (from registers!) + NVLink Exchange #2 + Rejection
    // ------------------------------------------------------------------------
    if constexpr (USE_BLOCK && HAS_DRAFT) {
        if (!is_greedy && local_pos > 0 && !is_bonus && sc->draft_sampled[logit_idx + 1] >= 0) {
            const float t_lse = sc->g_tlse[logit_idx];
            const float d_lse = sc->g_dlse[logit_idx];
            const float p_pref = expf(sc->cum_lp[logit_idx - 1]);
            float lpart = 0.0f;
            #pragma unroll
            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                const int v0 = v_base + (c * V2_THREADS + tid) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (v0 + k < v_end) {
                        float tv_v = tv[c * 4 + k];
                        if (tv_v > -INFINITY) {
                            float mb = expf(tv_v - t_lse);
                            float ms = expf(dv[c * 4 + k] - d_lse);
                            lpart += fmaxf(p_pref * mb - ms, 0.0f);
                        }
                    }
                }
            }
            float bpart = block_reduce_sum_256(lpart, s_f);
            if (tid == 0) sc->cta_rm[logit_idx][blk] = bpart;
        }
        grid.sync();
    }

    // Request leader CTA (local_pos == 0, blk == 0): Exchange #2 + Acceptance Decision!
    if (blk == 0 && local_pos == 0 && warp == 0) {
        const int req_idx = sc->logit_to_req[logit_idx];
        const int start_i = cu_num_logits[req_idx];
        const int end_i   = cu_num_logits[req_idx + 1];
        const int num_draft = end_i - start_i - 1;
        const int64_t seed = seed_ptr[req_state_idx];

        __shared__ float s_rm_g[V2_MAX_LOGITS];
        if constexpr (USE_BLOCK && HAS_DRAFT) {
            if (!is_greedy && num_draft > 1) {
                float r_rm[V2_MAX_LOGITS];
                for (int i = 0; i < num_draft - 1; ++i) {
                    int li = start_i + i + 1;
                    float v = 0.0f;
                    if (sc->draft_sampled[li + 1] >= 0) {
                        v = (lane < CTAS_PER_LOGIT) ? sc->cta_rm[li][lane] : 0.0f;
                        #pragma unroll
                        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                    }
                    r_rm[i] = v;
                }
                uint32_t tag = tag_seq++;
                if (lane < world) {
                    PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[lane])->banks[par];
                    for (int i = 0; i < num_draft - 1; ++i) pb->rm_local[rank][start_i + i] = r_rm[i];
                    st_release_sys_u32(&pb->flag_req[req_idx][rank], tag);
                    wait_flag_sys_u32(&my_bank->flag_req[req_idx][lane], tag);
                }
                __syncwarp();
                if (lane < num_draft - 1) {
                    float tot = 0.0f;
                    for (int p = 0; p < world; ++p) tot += ld_cg_f32(&my_bank->rm_local[p][start_i + lane]);
                    s_rm_g[lane] = tot;
                }
                __syncwarp();
            }
        }

        if (lane == 0) {
            int accepted_length = 0;
            float target_lse = 0.0f, draft_lse = 0.0f;
            bool verifying = true;
            for (int i = 0; i < num_draft; ++i) {
                int li = start_i + i;
                int64_t ds_raw = sc->draft_sampled[li + 1];
                bool is_valid_draft = (ds_raw >= 0);
                int64_t ds = is_valid_draft ? ds_raw : 0ll;
                if (!is_greedy) verifying = verifying && is_valid_draft;

                if (verifying) {
                    int64_t p_val = sc->pos[li];
                    int64_t step_seed = USE_BLOCK ? spec_step_seed(seed, i) : seed;
                    float u = triton_philox_rand32(step_seed, p_val, false);
                    bool accepted = false;
                    int64_t t_arg = 0;
                    if (is_greedy) {
                        t_arg = sc->g_targ[li];
                        accepted = is_valid_draft && (t_arg == ds);
                    } else if constexpr (USE_BLOCK) {
                        float pref_ratio = expf(sc->cum_lp[li]);
                        int64_t next_ds = (i < num_draft - 1) ? sc->draft_sampled[li + 2] : -1ll;
                        float h;
                        if (next_ds >= 0) {
                            float rm = 0.0f;
                            if constexpr (HAS_DRAFT) {
                                rm = s_rm_g[i];
                            } else {
                                float nt = sc->g_tds[li + 1];
                                float p_next = (nt > -INFINITY) ? expf(nt - sc->g_tlse[li + 1]) : 0.0f;
                                rm = pref_ratio * (1.0f - p_next) + fmaxf(pref_ratio * p_next - 1.0f, 0.0f);
                            }
                            float denom = rm + 1.0f - pref_ratio;
                            h = (denom > 0.0f) ? (rm / denom) : 1.0f;
                        } else {
                            h = pref_ratio;
                        }
                        if (u <= h) accepted_length = i + 1;
                        sampled_out[(int64_t)req_idx * sampled_stride + i] = ds;
                    } else {
                        float tlse = sc->g_tlse[li];
                        float tv_ds = sc->g_tds[li];
                        float t_lp = (tv_ds > -INFINITY) ? (tv_ds - tlse) : -INFINITY;
                        float dlse = 0.0f, d_lp = 0.0f;
                        if constexpr (HAS_DRAFT) {
                            dlse = sc->g_dlse[li];
                            d_lp = sc->g_dds[li] - dlse;
                        }
                        target_lse = tlse;
                        draft_lse = dlse;
                        accepted = (t_lp > logf(u) + d_lp);
                    }
                    if (!USE_BLOCK || is_greedy) {
                        verifying = accepted;
                        if (accepted) accepted_length += 1;
                        sampled_out[(int64_t)req_idx * sampled_stride + i] = (is_greedy && !accepted) ? t_arg : ds;
                    }
                }
            }
            sc->accepted_len[req_idx] = accepted_length;
            if constexpr (USE_BLOCK) {
                if (!is_greedy && accepted_length < num_draft) {
                    int rli = start_i + accepted_length;
                    target_lse = sc->g_tlse[rli];
                    if constexpr (HAS_DRAFT) draft_lse = sc->g_dlse[rli];
                }
            }
            sc->rej_tlse[req_idx] = target_lse;
            sc->rej_dlse[req_idx] = draft_lse;
        }
    }

    grid.sync();

    // ------------------------------------------------------------------------
    // Phase 3: Resample Gumbel-Max (from registers!) + Exchange #3 + Finalize
    // ------------------------------------------------------------------------
    const int my_req  = sc->logit_to_req[logit_idx];
    const int acc_len = sc->accepted_len[my_req];
    const int req_start = cu_num_logits[my_req];
    const bool is_resample_row = (logit_idx == req_start + acc_len);

    if (is_resample_row && !(is_greedy && !is_bonus)) {
        const int64_t rej_draft = is_bonus ? 0ll : sc->draft_sampled[logit_idx + 1];
        const bool valid_rej_draft = (rej_draft >= 0);
        const float tlse = sc->rej_tlse[my_req];
        const float dlse = sc->rej_dlse[my_req];
        const float log_p_tau = (USE_BLOCK && acc_len > 0) ? sc->cum_lp[logit_idx - 1] : 0.0f;
        const int64_t seed = seed_ptr[req_state_idx];
        const int64_t p_val = sc->pos[logit_idx];

        float lmax = -INFINITY;
        int64_t larg = static_cast<int64_t>(vocab_offset + (v_base < vocab_local ? v_base : 0));

        #pragma unroll
        for (int c = 0; c < MAX_ELEMS / 4; ++c) {
            const int v0 = v_base + (c * V2_THREADS + tid) * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int vi = v0 + k;
                if (vi < v_end) {
                    float r_val = tv[c * 4 + k];
                    if (r_val > -INFINITY) {
                        if (!is_bonus && valid_rej_draft) {
                            if constexpr (HAS_DRAFT) {
                                float tlp = r_val - tlse + log_p_tau;
                                float dlp = dv[c * 4 + k] - dlse;
                                float ratio = expf(dlp - tlp);
                                r_val = (ratio < 1.0f) ? (tlp + log1p_neg_stable(ratio)) : -INFINITY;
                            } else {
                                if (static_cast<int64_t>(vocab_offset + vi) == rej_draft) r_val = -INFINITY;
                            }
                        }
                        if (!is_greedy && r_val > -INFINITY) {
                            r_val += gumbel_noise_f32(seed, p_val, static_cast<uint32_t>(vocab_offset + vi));
                        }
                    }
                    if (r_val > lmax || (r_val == lmax && (int64_t)(vocab_offset + vi) < larg)) {
                        lmax = r_val;
                        larg = static_cast<int64_t>(vocab_offset + vi);
                    }
                }
            }
        }
        float bmax; int64_t barg;
        block_reduce_argmax_256(lmax, larg, s_f, s_i, bmax, barg);
        if (tid == 0) {
            sc->cta_rval[my_req][blk] = bmax;
            sc->cta_rtok[my_req][blk] = barg;
        }
    }

    grid.sync();

    // Finalize per request (local_pos == 0, blk == 0): NVLink Exchange #3 + num_sampled & num_rejected!
    if (blk == 0 && local_pos == 0 && warp == 0) {
        const int req_idx = my_req;
        const int end_i   = cu_num_logits[req_idx + 1];
        const int num_l   = end_i - req_start;
        const bool res_is_bonus = (acc_len == num_l - 1);

        if (!(is_greedy && !res_is_bonus)) {
            float mx = (lane < CTAS_PER_LOGIT) ? sc->cta_rval[req_idx][lane] : -INFINITY;
            int64_t tok = (lane < CTAS_PER_LOGIT) ? sc->cta_rtok[req_idx][lane] : 0x7FFFFFFFll;
            if (mx != mx) mx = -INFINITY;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
                int64_t ot = __shfl_xor_sync(0xFFFFFFFFu, tok, off);
                if (ov > mx || (ov == mx && ot < tok)) { mx = ov; tok = ot; }
            }
            uint32_t tag = tag_seq++;
            if (lane < world) {
                PersistentRSBank* pb = &reinterpret_cast<PersistentRSMailbox*>(peers[lane])->banks[par];
                pb->res_val[rank][req_idx] = mx;
                pb->res_tok[rank][req_idx] = tok;
                st_release_sys_u32(&pb->flag_req[req_idx][rank], tag);
                wait_flag_sys_u32(&my_bank->flag_req[req_idx][lane], tag);
            }
            __syncwarp();
            if (lane == 0) {
                float gmx = -INFINITY;
                int64_t gtok = 0x7FFFFFFFll;
                for (int p = 0; p < world; ++p) {
                    float v = ld_cg_f32(&my_bank->res_val[p][req_idx]);
                    int64_t t = ld_cg_i64(&my_bank->res_tok[p][req_idx]);
                    if (v > gmx || (v == gmx && t < gtok)) { gmx = v; gtok = t; }
                }
                sampled_out[(int64_t)req_idx * sampled_stride + acc_len] = gtok;
            }
        }
        if (lane == 0) {
            int32_t ns = acc_len + 1;
            int32_t nr = num_l - ns;
            if (seq_lens_ptr != nullptr && prefill_len_ptr != nullptr) {
                int64_t r_st = ld_idx(idx_mapping, req_idx, idx_i64);
                if (seq_lens_ptr[req_idx] < prefill_len_ptr[r_st]) {
                    ns = 0;
                    nr = 0;
                }
            }
            num_sampled_out[req_idx] = ns;
            if (num_rejected_out != nullptr) num_rejected_out[req_idx] = nr;
        }
    }
}

template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK, bool HAS_MASK, int CTAS_PER_LOGIT, int MAX_ELEMS>
static void launch_persistent(
    const TLogit* t_ptr, int64_t t_stride,
    const DLogit* d_ptr, int64_t d_s0, int64_t d_s1, int64_t d_off,
    const void* drm_ptr, bool rm_i64,
    const int32_t* input_ids, const int64_t* positions_in, const void* logits_indices, bool lidx_i64,
    const int32_t* prefill_len_ptr, const int32_t* seq_lens_ptr,
    const void* ds_in, bool ds_i64, const int64_t* pos_in,
    const int32_t* cu_ptr, const void* idx_ptr, bool idx_i64,
    const void* eidx_ptr, bool eidx_i64, const int32_t* elpos_ptr,
    const float* temp_ptr, const int64_t* seed_ptr,
    const float* min_p_ptr, const int32_t* top_k_ptr, const float* top_p_ptr,
    int64_t* samp_ptr, int64_t samp_stride, int32_t* nsamp_ptr, int32_t* nrej_ptr,
    PersistentRSScratch* sc_ptr, const int64_t* peers_ptr,
    int rank, int world, int vocab_local, int vocab_offset, int vocab_full,
    int num_reqs, int num_logits, bool scale_target_temp,
    bool do_min_p, bool do_top_k, bool do_top_p, uint32_t epoch,
    cudaStream_t stream
) {
    dim3 grid(num_logits, CTAS_PER_LOGIT, 1);
    dim3 block(V2_THREADS, 1, 1);
    void* args[] = {
        (void*)&t_ptr, (void*)&t_stride,
        (void*)&d_ptr, (void*)&d_s0, (void*)&d_s1, (void*)&d_off,
        (void*)&drm_ptr, (void*)&rm_i64,
        (void*)&input_ids, (void*)&positions_in, (void*)&logits_indices, (void*)&lidx_i64,
        (void*)&prefill_len_ptr, (void*)&seq_lens_ptr,
        (void*)&ds_in, (void*)&ds_i64, (void*)&pos_in,
        (void*)&cu_ptr, (void*)&idx_ptr, (void*)&idx_i64,
        (void*)&eidx_ptr, (void*)&eidx_i64, (void*)&elpos_ptr,
        (void*)&temp_ptr, (void*)&seed_ptr,
        (void*)&min_p_ptr, (void*)&top_k_ptr, (void*)&top_p_ptr,
        (void*)&samp_ptr, (void*)&samp_stride, (void*)&nsamp_ptr, (void*)&nrej_ptr,
        (void*)&sc_ptr, (void*)&peers_ptr,
        (void*)&rank, (void*)&world, (void*)&vocab_local, (void*)&vocab_offset, (void*)&vocab_full,
        (void*)&num_reqs, (void*)&num_logits, (void*)&scale_target_temp,
        (void*)&do_min_p, (void*)&do_top_k, (void*)&do_top_p, (void*)&epoch
    };
    cudaError_t err = cudaLaunchCooperativeKernel(
        (const void*)rs_sharded_persistent_kernel<TLogit, DLogit, HAS_DRAFT, USE_BLOCK, HAS_MASK, CTAS_PER_LOGIT, MAX_ELEMS>,
        grid, block, args, 0, stream
    );
    TORCH_CHECK(err == cudaSuccess, "cudaLaunchCooperativeKernel failed: ", cudaGetErrorString(err));
}

int64_t sharded_rs_v2_mailbox_bytes() {
    return static_cast<int64_t>(sizeof(PersistentRSMailbox));
}

int64_t sharded_rs_v2_scratch_bytes() {
    return static_cast<int64_t>(sizeof(PersistentRSScratch));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hopper_sharded_rs_v2(
    torch::Tensor target_logits,
    c10::optional<torch::Tensor> draft_logits,
    c10::optional<torch::Tensor> draft_row_map,
    // Inline gather inputs (pass all 5 or None)
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> positions_in,
    c10::optional<torch::Tensor> logits_indices,
    c10::optional<torch::Tensor> prefill_len,
    c10::optional<torch::Tensor> seq_lens,
    // Or precomputed draft_sampled & pos (used when input_ids is None)
    c10::optional<torch::Tensor> draft_sampled_in,
    c10::optional<torch::Tensor> pos_in,
    torch::Tensor cu_num_logits,
    torch::Tensor idx_mapping,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor expanded_local_pos,
    torch::Tensor temperature,
    torch::Tensor seed,
    c10::optional<torch::Tensor> min_p,
    c10::optional<torch::Tensor> top_k,
    c10::optional<torch::Tensor> top_p,
    torch::Tensor scratch_u8,
    torch::Tensor peers,
    int rank, int world,
    int num_spec_steps,
    int vocab_local, int vocab_offset, int vocab_full,
    bool use_block_verification,
    bool scale_target_temp,
    bool do_min_p, bool do_top_k, bool do_top_p,
    int64_t epoch,
    int64_t stream_ptr
) {
    const int num_reqs = cu_num_logits.size(0) - 1;
    const int num_logits = target_logits.size(0);
    TORCH_CHECK(num_reqs > 0 && num_reqs <= V2_MAX_REQS, "num_reqs out of range: ", num_reqs);
    TORCH_CHECK(num_logits > 0 && num_logits <= V2_MAX_LOGITS, "num_logits out of range: ", num_logits);
    TORCH_CHECK(vocab_local <= 32768, "vocab_local > 32768 not supported by V2 persistent register tile");
    TORCH_CHECK(scratch_u8.numel() >= (int64_t)sizeof(PersistentRSScratch), "scratch_u8 too small");

    auto opts_i64 = target_logits.options().dtype(torch::kInt64);
    auto opts_i32 = target_logits.options().dtype(torch::kInt32);
    auto sampled      = torch::empty({num_reqs, num_spec_steps + 1}, opts_i64);
    auto num_sampled  = torch::empty({num_reqs}, opts_i32);
    auto num_rejected = torch::empty({num_reqs}, opts_i32);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool has_draft = draft_logits.has_value();
    const bool has_mask  = (do_min_p || do_top_k || do_top_p);
    const bool t_f32     = (target_logits.scalar_type() == torch::kFloat32);
    const bool d_f32     = has_draft ? (draft_logits->scalar_type() == torch::kFloat32) : false;

    const void* drm_ptr = draft_row_map.has_value() ? draft_row_map->data_ptr() : nullptr;
    const bool rm_i64   = draft_row_map.has_value() && draft_row_map->scalar_type() == torch::kInt64;
    const int64_t d_s0  = has_draft ? draft_logits->stride(0) : 0;
    const int64_t d_s1  = has_draft ? draft_logits->stride(1) : 0;
    const int64_t d_off = (has_draft && draft_logits->size(-1) >= vocab_offset + vocab_local) ? vocab_offset : 0;

    const int32_t* ids_p = input_ids.has_value() ? (const int32_t*)input_ids->data_ptr() : nullptr;
    const int64_t* pos_all_p = positions_in.has_value() ? (const int64_t*)positions_in->data_ptr() : nullptr;
    const void* lidx_p = logits_indices.has_value() ? logits_indices->data_ptr() : nullptr;
    const bool lidx_i64 = logits_indices.has_value() && (logits_indices->scalar_type() == torch::kInt64);
    const int32_t* pfl_p = prefill_len.has_value() ? (const int32_t*)prefill_len->data_ptr() : nullptr;
    const int32_t* seql_p = seq_lens.has_value() ? (const int32_t*)seq_lens->data_ptr() : nullptr;

    const void* ds_p = draft_sampled_in.has_value() ? draft_sampled_in->data_ptr() : nullptr;
    const bool ds_i64 = draft_sampled_in.has_value() && draft_sampled_in->scalar_type() == torch::kInt64;
    const int64_t* pin_p = pos_in.has_value() ? (const int64_t*)pos_in->data_ptr() : nullptr;

    const int32_t* cu_p = (const int32_t*)cu_num_logits.data_ptr();
    const void* idx_p   = idx_mapping.data_ptr();
    const bool idx_i64  = (idx_mapping.scalar_type() == torch::kInt64);
    const void* eidx_p  = expanded_idx_mapping.data_ptr();
    const bool eidx_i64 = (expanded_idx_mapping.scalar_type() == torch::kInt64);
    const int32_t* elp_p = (const int32_t*)expanded_local_pos.data_ptr();
    const float* temp_p = (const float*)temperature.data_ptr();
    const int64_t* seed_p = (const int64_t*)seed.data_ptr();
    const float* minp_p = min_p.has_value() ? (const float*)min_p->data_ptr() : nullptr;
    const int32_t* topk_p = top_k.has_value() ? (const int32_t*)top_k->data_ptr() : nullptr;
    const float* topp_p = top_p.has_value() ? (const float*)top_p->data_ptr() : nullptr;

    auto* sc_p = (PersistentRSScratch*)scratch_u8.data_ptr();
    const int64_t* peers_p = (const int64_t*)peers.data_ptr();
    uint32_t ep = static_cast<uint32_t>(epoch);

    #define DISPATCH_C(TL, DL, HD, UB, HM) do { \
        if (num_logits <= 8) { \
            launch_persistent<TL, DL, HD, UB, HM, 16, 8>( \
                (const TL*)target_logits.data_ptr(), target_logits.stride(0), \
                HD ? (const DL*)draft_logits->data_ptr() : nullptr, d_s0, d_s1, d_off, \
                drm_ptr, rm_i64, ids_p, pos_all_p, lidx_p, lidx_i64, pfl_p, seql_p, ds_p, ds_i64, pin_p, \
                cu_p, idx_p, idx_i64, eidx_p, eidx_i64, elp_p, temp_p, seed_p, minp_p, topk_p, topp_p, \
                (int64_t*)sampled.data_ptr(), sampled.stride(0), \
                (int32_t*)num_sampled.data_ptr(), (int32_t*)num_rejected.data_ptr(), \
                sc_p, peers_p, rank, world, vocab_local, vocab_offset, vocab_full, \
                num_reqs, num_logits, scale_target_temp, do_min_p, do_top_k, do_top_p, ep, stream); \
        } else { \
            launch_persistent<TL, DL, HD, UB, HM, 8, 16>( \
                (const TL*)target_logits.data_ptr(), target_logits.stride(0), \
                HD ? (const DL*)draft_logits->data_ptr() : nullptr, d_s0, d_s1, d_off, \
                drm_ptr, rm_i64, ids_p, pos_all_p, lidx_p, lidx_i64, pfl_p, seql_p, ds_p, ds_i64, pin_p, \
                cu_p, idx_p, idx_i64, eidx_p, eidx_i64, elp_p, temp_p, seed_p, minp_p, topk_p, topp_p, \
                (int64_t*)sampled.data_ptr(), sampled.stride(0), \
                (int32_t*)num_sampled.data_ptr(), (int32_t*)num_rejected.data_ptr(), \
                sc_p, peers_p, rank, world, vocab_local, vocab_offset, vocab_full, \
                num_reqs, num_logits, scale_target_temp, do_min_p, do_top_k, do_top_p, ep, stream); \
        } \
    } while (0)

    #define DISPATCH_HM(TL, DL, HD, UB) do { \
        if (has_mask) DISPATCH_C(TL, DL, HD, UB, true); \
        else          DISPATCH_C(TL, DL, HD, UB, false); \
    } while (0)

    #define DISPATCH_UB(TL, DL, HD) do { \
        if (use_block_verification) DISPATCH_HM(TL, DL, HD, true); \
        else                        DISPATCH_HM(TL, DL, HD, false); \
    } while (0)

    // Fast compile: prod only uses BF16 target + BF16 draft (plus BF16/FP32 target + optional draft)
    if (!t_f32 && has_draft && !d_f32) {
        DISPATCH_UB(uint16_t, uint16_t, true);
    } else if (t_f32 && has_draft && !d_f32) {
        DISPATCH_UB(float, uint16_t, true);
    } else if (!t_f32 && !has_draft) {
        DISPATCH_UB(uint16_t, uint16_t, false);
    } else {
        TORCH_CHECK(false, "hopper_sharded_rs_v2: unsupported dtype combo (use BF16/FP32 target with BF16 or no draft)");
    }

    #undef DISPATCH_UB
    #undef DISPATCH_HM
    #undef DISPATCH_C
    return {sampled, num_sampled, num_rejected};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sharded_rs_v2", &hopper_sharded_rs_v2);
    m.def("mailbox_bytes", &sharded_rs_v2_mailbox_bytes);
    m.def("scratch_bytes", &sharded_rs_v2_scratch_bytes);
}

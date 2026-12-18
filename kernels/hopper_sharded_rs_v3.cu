// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DeepSeek-V4.1 Hopper Optimization project
//
// Hopper SM90a Zero-grid.sync() Persistent Vocab-Sharded Rejection Sampler V3
//   - Adapted from production hopper_sharded_rs_v2.cu with SM90a architecture upgrades
//     inspired by Sequester-AG/ds41h (Apache-2.0) and BRRR/vLLM ShardedMarkov:
//       * ZERO grid.sync() barriers (0 instead of 6..14!): replaced with per-logit &
//         per-request atomic arrival counters (atom.add.acq_rel.gpu.u32).
//       * NVSwitch multimem.st.relaxed.sys.global multicast publish (with P2P fallback)
//         + ld.relaxed.sys tight poll + single exit fence.acq_rel.sys (0 ld.acquire!)
//         (ZERO ld.acquire!).
//       * GPU-side monotonic epoch/parity rollover (100% CUDAGraph-safe without host epoch!).
//       * Dual-TP 512-thread specialization:
//           TP=8 B=1 (M<=8,  vloc<=16384): 16 CTAs/logit x 512 thr, MAX_ELEMS=2
//           TP=4 B=1 (M<=8,  vloc<=32768): 16 CTAs/logit x 512 thr, MAX_ELEMS=4
//           TP=8 B=2 (M<=16, vloc<=16384):  8 CTAs/logit x 512 thr, MAX_ELEMS=4
//           TP=4 B=2 (M<=16, vloc<=32768):  8 CTAs/logit x 512 thr, MAX_ELEMS=8
//       * 1-Exchange early-exit greedy (T==0.0) path (per-request, even in mixed batches!).
//       * 1-Pass Fast-Nucleus Exact Collector for top_p / top_k (eliminates 3 passes,
//         2 NVLink exchanges, and Phase 1.5c refresh on real LLM distributions, with
//         100% mathematically exact multi-round fallback on flat/tie distributions).
//       * All-CTA-Parallel Phase 3 resample (up to 128 CTAs x 512 thr = 65536 thr -> <=1
//         elem/thr on TP=4 & TP=8!) + hoisted Murmur3 prefix.
//       * Inline num_drafted & num_verified computation (eliminates extra kernel launch).
//       * Must compile WITHOUT --use_fast_math for strict IEEE logf/expf/log1p!

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <limits>

namespace rs_v3 {

constexpr int MAX_LOGITS = 16;
constexpr int MAX_REQS   = 8;
constexpr int MAX_WORLD  = 8;
constexpr int BINS       = 64;
constexpr int FAST_CAP   = 128;  // per-rank exact capture cap for 1-pass nucleus
constexpr int FAST_BIN_MAX = 36; // bins 0..36 => delta <= 5.0 (p >= 0.0067 * p_max)
constexpr int EXACT_CAP  = 32;   // refinement exact-collect cap
constexpr int TAG_BITS   = 8;
constexpr uint32_t TAG_MASK = (1u << TAG_BITS) - 1u;

// ============================================================================
// Hopper SM90a System/GPU Atomic & NVSwitch multimem.st Primitives (0 ld.acquire!)
// ============================================================================
__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;\n" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_relaxed_gpu_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;\n" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_gpu_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void multimem_st_relaxed_sys_u32(uint64_t mc_addr, uint32_t val) {
#if __CUDA_ARCH__ >= 900
    asm volatile("multimem.st.relaxed.sys.global.u32 [%0], %1;\n" :: "l"(mc_addr), "r"(val) : "memory");
#else
    *reinterpret_cast<uint32_t*>(mc_addr) = val;
#endif
}

__device__ __forceinline__ void multimem_st_relaxed_sys_f32(uint64_t mc_addr, float val) {
#if __CUDA_ARCH__ >= 900
    asm volatile("multimem.st.relaxed.sys.global.f32 [%0], %1;\n" :: "l"(mc_addr), "f"(val) : "memory");
#else
    *reinterpret_cast<float*>(mc_addr) = val;
#endif
}

__device__ __forceinline__ void multimem_st_relaxed_sys_u64(uint64_t mc_addr, uint64_t bits) {
#if __CUDA_ARCH__ >= 900
    float lo = __uint_as_float(static_cast<uint32_t>(bits));
    float hi = __uint_as_float(static_cast<uint32_t>(bits >> 32));
    asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(mc_addr), "f"(lo), "f"(hi) : "memory");
#else
    *reinterpret_cast<uint64_t*>(mc_addr) = bits;
#endif
}

__device__ __forceinline__ void wait_flag_sys_u32(const uint32_t* p, uint32_t tag, int world) {
    if (world > 1) {
        while (ld_relaxed_sys_u32(p) != tag) {}
    } else {
        while (ld_relaxed_gpu_u32(p) != tag) {}
    }
}

__device__ __forceinline__ void fence_after_poll(int world) {
    if (world > 1) asm volatile("fence.acq_rel.sys;\n" ::: "memory");
    else           asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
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

// --- Ordered float <-> int32 & 56-bit order-preserving candidate key (for 1-word 64-bit exchange!) ---
__device__ __forceinline__ int32_t float_to_ord_i32(float f) {
    int32_t i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ord_i32_to_float(int32_t i) {
    return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

// 56-bit candidate key: [bits 55..24 = order-preserving u32(score) | bits 23..0 = ~token_id (24-bit, up to 16M vocab)]
// Leaves 8 LSBs for rolling tag in a single 64-bit word!
__device__ __forceinline__ uint64_t make_cand_key56(float score, int32_t token_id) {
    if (score != score) score = -INFINITY; // NaN -> -inf
    uint32_t bits = __float_as_uint(score);
    uint32_t ord  = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    uint32_t inv_tok = (0x00FFFFFFu - static_cast<uint32_t>(token_id)) & 0x00FFFFFFu;
    return (static_cast<uint64_t>(ord) << 24) | static_cast<uint64_t>(inv_tok);
}

__device__ __forceinline__ int32_t cand_key56_to_tok(uint64_t k56) {
    return static_cast<int32_t>(0x00FFFFFFu - (static_cast<uint32_t>(k56) & 0x00FFFFFFu));
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, mask);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, mask);
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

// ============================================================================
// Exact vLLM RNGs (bit-identical to Triton Philox & Murmur3 Gumbel)
// ============================================================================
__device__ __forceinline__ float triton_philox_rand32(int64_t seed, int64_t offset, bool includes_zero) {
    uint32_t k0 = static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32);
    uint32_t c0 = static_cast<uint32_t>(static_cast<uint64_t>(offset) & 0xFFFFFFFFull);
    uint32_t c1 = 0u, c2 = 0u, c3 = 0u;
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t lo0 = c0 * M0, hi0 = __umulhi(c0, M0);
        uint32_t lo1 = c2 * M1, hi1 = __umulhi(c2, M1);
        uint32_t nc0 = hi1 ^ c1 ^ k0;
        uint32_t nc1 = lo1;
        uint32_t nc2 = hi0 ^ c3 ^ k1;
        uint32_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0; k1 += W1;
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

__device__ __forceinline__ uint32_t murmur3_prefix(int64_t seed, int64_t pos) {
    uint32_t h = 0u;
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(pos) & 0xFFFFFFFFull));
    return h;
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

__device__ __forceinline__ float gumbel_noise_from_prefix(uint32_t h_pref, uint32_t token_id) {
    uint32_t h = murmur3_mix(h_pref, token_id);
    uint32_t r = murmur3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r >> 16);
    int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
    float u = static_cast<float>(hi16) * 1.52587890625e-05f
            + (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
    return -logf(-log1p_neg_stable(u));
}

// ============================================================================
// Typed Loaders
// ============================================================================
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
__device__ __forceinline__ void load_vec2_f32(const T* ptr, int64_t idx, float out[2]);

template <>
__device__ __forceinline__ void load_vec2_f32<float>(const float* ptr, int64_t idx, float out[2]) {
    float2 v = *reinterpret_cast<const float2*>(ptr + idx);
    out[0] = v.x; out[1] = v.y;
}

template <>
__device__ __forceinline__ void load_vec2_f32<uint16_t>(const uint16_t* ptr, int64_t idx, float out[2]) {
    uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr + idx);
    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f = __bfloat1622float2(b);
    out[0] = f.x; out[1] = f.y;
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
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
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

// ============================================================================
// Block Reductions (Parameterized for NTHR = 512 or 256)
// ============================================================================
template <int NTHR>
__device__ __forceinline__ float block_reduce_max(float val, float s[16]) {
    constexpr int NW = NTHR >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
    if (lane == 0) s[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < NW) ? s[lane] : -INFINITY;
        #pragma unroll
        for (int off = NW >> 1; off > 0; off >>= 1)
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        if (lane == 0) s[0] = val;
    }
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

template <int NTHR>
__device__ __forceinline__ float block_reduce_sum(float val, float s[16]) {
    constexpr int NW = NTHR >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    if (lane == 0) s[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < NW) ? s[lane] : 0.0f;
        #pragma unroll
        for (int off = NW >> 1; off > 0; off >>= 1)
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s[0] = val;
    }
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

template <int NTHR>
__device__ __forceinline__ uint64_t block_reduce_max_u64(uint64_t key, uint64_t s[16]) {
    constexpr int NW = NTHR >> 5;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = shfl_xor_u64(key, off);
        if (o > key) key = o;
    }
    if (lane == 0) s[warp] = key;
    __syncthreads();
    if (warp == 0) {
        key = (lane < NW) ? s[lane] : 0ull;
        #pragma unroll
        for (int off = NW >> 1; off > 0; off >>= 1) {
            uint64_t o = shfl_xor_u64(key, off);
            if (o > key) key = o;
        }
        if (lane == 0) s[0] = key;
    }
    __syncthreads();
    uint64_t res = s[0];
    __syncthreads();
    return res;
}

// ============================================================================
// 64-bin Nonlinear Histogram Mapper (identical to V2)
// ============================================================================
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
// NVLink Symmetric Memory Mailbox (2 parity banks, fits comfortably in 640 KB)
// ============================================================================
struct alignas(128) RSV3Bank {
    // Greedy 1-word self-tagged argmax exchange: (cand_key56 << 8) | tag8
    uint64_t greedy_rec[MAX_LOGITS][MAX_WORLD];               // 1 KB
    // Resample 1-word self-tagged winner exchange: (cand_key56 << 8) | tag8
    uint64_t res_rec[MAX_REQS][MAX_WORLD];                    // 512 B

    // Phase 1 stochastic stats (t_sum & t_ds double-buffered by sub-step slot for Phase 1 vs 1.5c!)
    float t_max[MAX_LOGITS][MAX_WORLD];
    float t_sum[2][MAX_LOGITS][MAX_WORLD];
    float d_max[MAX_LOGITS][MAX_WORLD];
    float d_sum[MAX_LOGITS][MAX_WORLD];
    float t_ds[2][MAX_LOGITS][MAX_WORLD];
    float d_ds[MAX_LOGITS][MAX_WORLD];

    // Phase 1.5: 64-bin histogram + fast-nucleus / exact-collect exchange (double-buffered by sub-step slot!)
    int32_t bin_cnt[2][MAX_LOGITS][MAX_WORLD][BINS];          // 64 KB
    float   bin_wsum[2][MAX_LOGITS][MAX_WORLD][BINS];         // 64 KB
    float   bin_minv[2][MAX_LOGITS][MAX_WORLD][BINS];         // 64 KB
    float   bin_maxv[2][MAX_LOGITS][MAX_WORLD][BINS];         // 64 KB

    int32_t ex_cnt[2][MAX_LOGITS][MAX_WORLD];                 // 1 KB
    float   ex_val[2][MAX_LOGITS][MAX_WORLD][FAST_CAP];       // 64 KB
    int32_t ex_idx[2][MAX_LOGITS][MAX_WORLD][FAST_CAP];       // 64 KB

    // Phase 2: residual mass per logit
    float   rm_local[MAX_REQS][MAX_WORLD][MAX_LOGITS];        // 4 KB

    // Sync flags (double-buffered per-logit sub-step slots + separate per-req!)
    uint32_t flag_logit[2][MAX_LOGITS][MAX_WORLD];            // 1 KB
    uint32_t flag_req[MAX_REQS][MAX_WORLD];                   // 256 B
};

struct alignas(128) RSV3Mailbox {
    RSV3Bank banks[2];
};

// ============================================================================
// Local Device Control & Scratch Buffer (zero-initialized once, 128B aligned)
// ============================================================================
struct alignas(128) RSV3Control {
    uint32_t epoch;
    uint32_t done_ctas[2];
    uint32_t arr_logit[2][MAX_LOGITS];
    uint32_t req_p1_done[2][MAX_REQS];
    uint32_t req_p2_arr[2][MAX_REQS];
    uint32_t req_p3_arr[2][MAX_REQS];
    uint32_t req_stage[2][MAX_REQS]; // 0=init, 1=P2_READY, 2=GREEDY_DONE, 3=P3_READY

    // Per-CTA partials (double-buffered by parity!)
    uint64_t cta_gkey[2][MAX_LOGITS][16];
    float    cta_tmax[2][MAX_LOGITS][16];
    float    cta_tsum[2][MAX_LOGITS][16];
    float    cta_dmax[2][MAX_LOGITS][16];
    float    cta_dsum[2][MAX_LOGITS][16];
    float    cta_rm[2][MAX_LOGITS][16];
    uint64_t cta_rkey[2][MAX_REQS][128]; // up to 128 CTAs per req in all-CTA Phase 3!

    // Global reduced state per logit (double-buffered by parity)
    int64_t  draft_sampled[2][MAX_LOGITS];
    int64_t  pos[2][MAX_LOGITS];
    float    g_tmax[2][MAX_LOGITS];
    float    g_tsum[2][MAX_LOGITS];
    float    g_tlse[2][MAX_LOGITS];
    int32_t  g_targ[2][MAX_LOGITS];
    float    g_dlse[2][MAX_LOGITS];
    float    g_tds[2][MAX_LOGITS];
    float    g_dds[2][MAX_LOGITS];
    float    l_tds_ref[2][MAX_LOGITS];
    float    cum_lp[2][MAX_LOGITS];

    // Phase 1.5 local scratch (double-buffered by parity)
    int32_t  l_bin_cnt[2][MAX_LOGITS][BINS];
    float    l_bin_wsum[2][MAX_LOGITS][BINS];
    int32_t  l_bin_minv_ord[2][MAX_LOGITS][BINS];
    int32_t  l_bin_maxv_ord[2][MAX_LOGITS][BINS];
    int32_t  l_ex_cnt[2][MAX_LOGITS];
    float    l_ex_val[2][MAX_LOGITS][FAST_CAP];
    int32_t  l_ex_idx[2][MAX_LOGITS][FAST_CAP];
    int32_t  s_tie_cta_cnt[2][MAX_LOGITS][16];

    // Mask search broadcast state per logit (double-buffered by parity)
    float    s_lo[2][MAX_LOGITS];
    float    s_hi[2][MAX_LOGITS];
    float    s_rem_w[2][MAX_LOGITS];
    int32_t  s_rem_k[2][MAX_LOGITS];
    int32_t  s_mode[2][MAX_LOGITS]; // 0=DONE, 1=HIST_R0, 2=HIST_LIN, 3=EXACT_COLLECT, 4=TIE_FALLBACK, 5=BIN_R0_CUT, 6=FAST_DONE
    int32_t  s_target_bin[2][MAX_LOGITS];
    float    s_pivot[2][MAX_LOGITS];
    int32_t  s_cutoff_idx[2][MAX_LOGITS];
    int32_t  s_tie_keep[2][MAX_LOGITS];
    uint32_t m_bcast_tag[2][MAX_LOGITS]; // monotonic per-logit sub-phase barrier (replaces grid.sync!)

    // Per-request final state (double-buffered by parity)
    int32_t  accepted_len[2][MAX_REQS];
    float    rej_tlse[2][MAX_REQS];
    float    rej_dlse[2][MAX_REQS];
};

// ============================================================================
// Helper: Publish & Poll Helpers (multimem.st or P2P)
// ============================================================================
__device__ __forceinline__ void publish_u64_single_word(
    uint64_t val,
    uint64_t multicast_ptr,
    size_t field_off_bytes,
    const int64_t* peers,
    int rank, int world, int lane
) {
    if (multicast_ptr != 0ull) {
        if (lane == 0) multimem_st_relaxed_sys_u64(multicast_ptr + field_off_bytes, val);
    } else if (world == 1) {
        if (lane == 0) {
            st_relaxed_gpu_u64(reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(peers[0]) + field_off_bytes), val);
        }
    } else {
        if (lane < world) {
            st_relaxed_sys_u64(reinterpret_cast<uint64_t*>(static_cast<uintptr_t>(peers[lane]) + field_off_bytes), val);
        }
    }
}

__device__ __forceinline__ void publish_flag_u32(
    uint32_t tag,
    uint64_t multicast_ptr,
    size_t flag_off_bytes,
    const int64_t* peers,
    int world, int lane
) {
    if (multicast_ptr != 0ull) {
        if (lane == 0) {
            asm volatile("fence.acq_rel.sys;\n" ::: "memory");
            multimem_st_relaxed_sys_u32(multicast_ptr + flag_off_bytes, tag);
        }
    } else if (world == 1) {
        if (lane == 0) {
            st_release_gpu_u32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peers[0]) + flag_off_bytes), tag);
        }
    } else {
        if (lane < world) {
            st_release_sys_u32(reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peers[lane]) + flag_off_bytes), tag);
        }
    }
}

// Helper: Write inline num_drafted & num_verified for req_idx (1 thread, 0 extra launch!)
__device__ __forceinline__ void maybe_write_ndv(
    int req_idx, int64_t req_state_idx, int num_l,
    const int64_t* draft_tokens_prev, int64_t dt_stride, int num_spec,
    int64_t* out_num_drafted, int64_t* out_num_verified
) {
    if (draft_tokens_prev == nullptr || out_num_drafted == nullptr || out_num_verified == nullptr) return;
    const int64_t* row = draft_tokens_prev + req_state_idx * dt_stride;
    int64_t drafted = 0;
    for (int j = 0; j < num_spec; ++j) {
        if (row[j] != -1ll) drafted++;
    }
    int64_t in_fwd = static_cast<int64_t>(num_l - 1);
    out_num_drafted[req_idx] = drafted;
    out_num_verified[req_idx] = (in_fwd < drafted) ? in_fwd : drafted;
}

// ============================================================================
// Persistent Zero-grid.sync() Rejection Sampling Kernel V3
// ============================================================================
template <
    typename TLogit,
    typename DLogit,
    bool HAS_DRAFT,
    bool USE_BLOCK,
    bool HAS_MASK,
    int CTAS_PER_LOGIT,
    int MAX_ELEMS,
    int NTHR
>
__global__ void __launch_bounds__(NTHR, 1)
rs_sharded_v3_kernel(
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1, int64_t draft_offset,
    const void* __restrict__ draft_row_map, bool rm_i64,
    // Inline gather_draft_sampled inputs
    const int32_t* __restrict__ input_ids,
    const int64_t* __restrict__ positions_in,
    const void* __restrict__ logits_indices, bool lidx_i64,
    const int32_t* __restrict__ prefill_len_ptr,
    const int32_t* __restrict__ seq_lens_ptr,
    // Precomputed draft_sampled & pos (used when input_ids == nullptr)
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
    // Optional inline num_drafted_and_verified
    const int64_t* __restrict__ draft_tokens_prev, int64_t dt_prev_stride, int num_spec_steps,
    int64_t* __restrict__ num_drafted_out,
    int64_t* __restrict__ num_verified_out,
    // Outputs
    int64_t* __restrict__ sampled_out, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    int32_t* __restrict__ num_rejected_out,
    // Control & symmetric memory
    RSV3Control* __restrict__ ctrl,
    const int64_t* __restrict__ peers,
    uint64_t multicast_ptr,
    int rank, int world,
    int vocab_local, int vocab_offset, int vocab_full,
    int num_reqs, int num_logits,
    bool scale_target_temp,
    bool do_min_p, bool do_top_k, bool do_top_p,
    int64_t host_epoch
) {
    const int logit_idx = blockIdx.x;
    const int blk       = blockIdx.y;
    const int tid       = threadIdx.x;
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    constexpr int NW    = NTHR >> 5;

    const uint32_t ep  = (host_epoch >= 0) ? static_cast<uint32_t>(host_epoch) : ld_relaxed_gpu_u32(&ctrl->epoch);
    const uint32_t par = ep & 1u;
    const uint32_t next_par = par ^ 1u;
    const uint32_t tag8 = ((ep >> 1) % 255u) + 1u; // never 0, never repeats on consecutive same-bank uses!
    const uint32_t tag_base = (ep + 1u) * 64u + 1u;
    uint32_t sub_step = 0u; // uniform across ALL warps; alternates [slot = sub_step & 1] to prevent consecutive-exchange overwrites!
    uint32_t my_bcast = 1u;

    const size_t bank_base_off = par * sizeof(RSV3Bank);
    RSV3Bank* my_bank = &reinterpret_cast<RSV3Mailbox*>(peers[rank])->banks[par];

    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, logit_idx, eidx_i64);
    const int32_t local_pos     = expanded_local_pos[logit_idx];
    const bool    is_bonus      = (logit_idx + 1 >= num_logits) || (expanded_local_pos[logit_idx + 1] == 0);
    const float   temp          = temp_ptr[req_state_idx];
    const bool    is_greedy     = (temp == 0.0f);
    const float   inv_t         = is_greedy ? 1.0f : ((temp == 1.0f) ? 1.0f : (1.0f / temp));
    const float   t_inv         = (scale_target_temp && !is_greedy && temp != 1.0f) ? inv_t : 1.0f;

    // Resolve owning req_idx directly (num_reqs <= 8 -> tiny register loop, zero scratch read!)
    int my_req = 0;
    #pragma unroll
    for (int r = 0; r < MAX_REQS; ++r) {
        if (r < num_reqs && logit_idx >= cu_num_logits[r] && logit_idx < cu_num_logits[r + 1]) {
            my_req = r;
        }
    }
    const int req_start = cu_num_logits[my_req];
    const int req_end   = cu_num_logits[my_req + 1];
    const int num_l     = req_end - req_start;
    const int num_draft = num_l - 1;

    // Compute draft_sampled[logit_idx] and pos[logit_idx] inline (and clear next_par control slots!)
    int64_t ds_next = -1ll;
    if (!is_bonus) {
        const int next_li = logit_idx + 1;
        if (input_ids != nullptr) {
            int64_t tok_pos_idx = ld_idx(logits_indices, next_li, lidx_i64);
            int64_t tok_id = static_cast<int64_t>(input_ids[tok_pos_idx]);
            int64_t p_val  = positions_in[tok_pos_idx];
            int32_t pf_len = prefill_len_ptr[req_state_idx];
            int32_t next_lpos = expanded_local_pos[next_li];
            bool is_ph = (next_lpos > 0) && (p_val - static_cast<int64_t>(next_lpos) < static_cast<int64_t>(pf_len));
            ds_next = is_ph ? -1ll : tok_id;
        } else {
            ds_next = ld_idx(draft_sampled_in, next_li, ds_i64);
        }
    }

    if (blk == 0 && tid == 0) {
        int64_t my_ds, my_pos;
        if (input_ids != nullptr) {
            int64_t tok_pos_idx = ld_idx(logits_indices, logit_idx, lidx_i64);
            int64_t tok_id = static_cast<int64_t>(input_ids[tok_pos_idx]);
            my_pos = positions_in[tok_pos_idx];
            int32_t pf_len = prefill_len_ptr[req_state_idx];
            bool is_ph = (local_pos > 0) && (my_pos - static_cast<int64_t>(local_pos) < static_cast<int64_t>(pf_len));
            my_ds = is_ph ? -1ll : tok_id;
        } else {
            my_ds = ld_idx(draft_sampled_in, logit_idx, ds_i64);
            my_pos = pos_in[logit_idx];
        }
        ctrl->draft_sampled[par][logit_idx] = my_ds;
        ctrl->pos[par][logit_idx] = my_pos;
    }
    // CTA (0,0) clears ALL next_par control counters (safe even if num_logits/num_reqs changes next step!)
    if (logit_idx == 0 && blk == 0) {
        if (tid < MAX_LOGITS) {
            ctrl->arr_logit[next_par][tid]   = 0u;
            ctrl->m_bcast_tag[next_par][tid] = 0u;
        }
        if (tid < MAX_REQS) {
            ctrl->req_p1_done[next_par][tid] = 0u;
            ctrl->req_p2_arr[next_par][tid]  = 0u;
            ctrl->req_p3_arr[next_par][tid]  = 0u;
            ctrl->req_stage[next_par][tid]   = 0u;
        }
    }
    if constexpr (HAS_MASK) {
        if (blk == 0 && tid < BINS) {
            ctrl->l_bin_cnt[par][logit_idx][tid]      = 0;
            ctrl->l_bin_wsum[par][logit_idx][tid]     = 0.0f;
            ctrl->l_bin_minv_ord[par][logit_idx][tid] = 0x7FFFFFFF;
            ctrl->l_bin_maxv_ord[par][logit_idx][tid] = -0x7FFFFFFF;
            if (tid == 0) ctrl->l_ex_cnt[par][logit_idx] = 0;
        }
    }

    // Vocab slice owned by this CTA: slice_len = NTHR * MAX_ELEMS (exact power-of-2!)
    constexpr int SLICE_LEN = NTHR * MAX_ELEMS;
    const int v_base = blk * SLICE_LEN;
    const int v_end  = (v_base + SLICE_LEN < vocab_local) ? (v_base + SLICE_LEN) : vocab_local;

    const TLogit* t_row = target_logits + static_cast<int64_t>(logit_idx) * target_stride;
    const bool load_draft = HAS_DRAFT && !is_bonus && !is_greedy;
    const DLogit* d_row = nullptr;
    if (load_draft) {
        const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
        d_row = draft_logits + drow * draft_s0 + static_cast<int64_t>(local_pos) * draft_s1 + draft_offset;
    }

    // Load target & draft logits ONCE into registers!
    float tv[MAX_ELEMS];
    float dv[MAX_ELEMS];

    if constexpr (MAX_ELEMS == 2) {
        const int v0 = v_base + tid * 2;
        if (v0 + 2 <= v_end) {
            load_vec2_f32(t_row, v0, tv);
            if (load_draft) load_vec2_f32(d_row, v0, dv);
        } else {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int vi = v0 + k;
                tv[k] = (vi < v_end) ? load_scalar_f32(t_row, vi) : -INFINITY;
                if (load_draft) dv[k] = (vi < v_end) ? load_scalar_f32(d_row, vi) : -INFINITY;
            }
        }
        if (t_inv != 1.0f) {
            if (v0 + 0 < v_end) tv[0] *= t_inv;
            if (v0 + 1 < v_end) tv[1] *= t_inv;
        }
        if (load_draft && inv_t != 1.0f) {
            if (v0 + 0 < v_end) dv[0] *= inv_t;
            if (v0 + 1 < v_end) dv[1] *= inv_t;
        }
    } else {
        #pragma unroll
        for (int c = 0; c < MAX_ELEMS / 4; ++c) {
            const int v0 = v_base + (c * NTHR + tid) * 4;
            if (v0 + 4 <= v_end) {
                load_vec4_f32(t_row, v0, &tv[c * 4]);
                if (load_draft) load_vec4_f32(d_row, v0, &dv[c * 4]);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int vi = v0 + k;
                    tv[c * 4 + k] = (vi < v_end) ? load_scalar_f32(t_row, vi) : -INFINITY;
                    if (load_draft) dv[c * 4 + k] = (vi < v_end) ? load_scalar_f32(d_row, vi) : -INFINITY;
                }
            }
            if (t_inv != 1.0f) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (v0 + k < v_end) tv[c * 4 + k] *= t_inv;
            }
            if (load_draft && inv_t != 1.0f) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (v0 + k < v_end) dv[c * 4 + k] *= inv_t;
            }
        }
    }

    __shared__ float    s_f[16];
    __shared__ uint64_t s_u64[16];
    __shared__ float    s_g_tmax;
    __shared__ float    s_g_tsum;

    // ========================================================================
    // FAST PATH: GREEDY (T == 0.0) — 1 Exchange, 0 Phase 2, 0 Phase 3, EARLY EXIT!
    // ========================================================================
    if (is_greedy) {
        uint64_t lkey = 0ull;
        if constexpr (MAX_ELEMS == 2) {
            const int v0 = v_base + tid * 2;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int vi = v0 + k;
                if (vi < v_end) {
                    uint64_t ck = make_cand_key56(tv[k], vocab_offset + vi);
                    if (ck > lkey) lkey = ck;
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                const int v0 = v_base + (c * NTHR + tid) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int vi = v0 + k;
                    if (vi < v_end) {
                        uint64_t ck = make_cand_key56(tv[c * 4 + k], vocab_offset + vi);
                        if (ck > lkey) lkey = ck;
                    }
                }
            }
        }
        uint64_t bkey = block_reduce_max_u64<NTHR>(lkey, s_u64);
        if (tid == 0) {
            ctrl->cta_gkey[par][logit_idx][blk] = bkey;
        }
        __syncthreads();

        // Per-logit arrival counter (NO grid.sync()!)
        if (warp == 0) {
            int is_last = 0;
            if (lane == 0) {
                uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
                if (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) is_last = 1;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                uint64_t rk = (lane < CTAS_PER_LOGIT) ? ctrl->cta_gkey[par][logit_idx][lane] : 0ull;
                #pragma unroll
                for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) {
                    uint64_t ok = shfl_xor_u64(rk, off);
                    if (ok > rk) rk = ok;
                }
                uint64_t pub = (rk << TAG_BITS) | static_cast<uint64_t>(tag8);
                const size_t off_b = bank_base_off + offsetof(RSV3Bank, greedy_rec)
                                   + (static_cast<size_t>(logit_idx) * MAX_WORLD + rank) * sizeof(uint64_t);
                publish_u64_single_word(pub, multicast_ptr, off_b, peers, rank, world, lane);
                __syncwarp();

                // Poll all world peers (1-word self-tagged!)
                uint64_t pk = 0ull;
                if (lane < world) {
                    const uint64_t* sp = &my_bank->greedy_rec[logit_idx][lane];
                    uint64_t v = (world > 1) ? ld_relaxed_sys_u64(sp) : ld_relaxed_gpu_u64(sp);
                    while ((static_cast<uint32_t>(v) & TAG_MASK) != tag8) {
                        v = (world > 1) ? ld_relaxed_sys_u64(sp) : ld_relaxed_gpu_u64(sp);
                    }
                    pk = v >> TAG_BITS;
                }
                __syncwarp();
                if (lane == 0) fence_after_poll(world);
                __syncwarp();
                #pragma unroll
                for (int off = 1; off < MAX_WORLD; off <<= 1) {
                    if (off < world) {
                        uint64_t ok = shfl_xor_u64(pk, off);
                        if (ok > pk) pk = ok;
                    }
                }
                if (lane == 0) {
                    ctrl->g_targ[par][logit_idx] = cand_key56_to_tok(pk);
                    uint32_t p1 = atom_add_acq_rel_gpu_u32(&ctrl->req_p1_done[par][my_req], 1u);
                    if (p1 == static_cast<uint32_t>(num_l - 1)) {
                        // Last logit of this greedy request -> complete verification & bonus RIGHT HERE!
                        int accepted_length = 0;
                        bool verifying = true;
                        for (int i = 0; i < num_draft; ++i) {
                            int li = req_start + i;
                            int64_t ds_raw = ctrl->draft_sampled[par][li + 1];
                            int32_t t_arg  = ctrl->g_targ[par][li];
                            if (verifying) {
                                bool acc = (ds_raw >= 0) && (static_cast<int64_t>(t_arg) == ds_raw);
                                verifying = acc;
                                if (acc) accepted_length++;
                                sampled_out[static_cast<int64_t>(my_req) * sampled_stride + i] =
                                    acc ? ds_raw : static_cast<int64_t>(t_arg);
                            }
                        }
                        if (accepted_length == num_draft) {
                            sampled_out[static_cast<int64_t>(my_req) * sampled_stride + num_draft] =
                                static_cast<int64_t>(ctrl->g_targ[par][req_start + num_draft]);
                        }
                        int32_t ns = accepted_length + 1;
                        int32_t nr = num_l - ns;
                        if (seq_lens_ptr != nullptr && prefill_len_ptr != nullptr) {
                            int64_t r_st = ld_idx(idx_mapping, my_req, idx_i64);
                            if (seq_lens_ptr[my_req] < prefill_len_ptr[r_st]) { ns = 0; nr = 0; }
                        }
                        num_sampled_out[my_req] = ns;
                        if (num_rejected_out != nullptr) num_rejected_out[my_req] = nr;
                        maybe_write_ndv(my_req, req_state_idx, num_l, draft_tokens_prev, dt_prev_stride,
                                        num_spec_steps, num_drafted_out, num_verified_out);
                    }
                }
            }
        }
        // Global completion counter -> increment GPU-side epoch safely without grid.sync()!
        __syncthreads();
        if (tid == 0) {
            const uint32_t total_ctas = static_cast<uint32_t>(num_logits * CTAS_PER_LOGIT);
            uint32_t d = atom_add_acq_rel_gpu_u32(&ctrl->done_ctas[par], 1u);
            if (d == total_ctas - 1u) {
                st_relaxed_gpu_u32(&ctrl->done_ctas[par], 0u);
                if (host_epoch < 0) st_relaxed_gpu_u32(&ctrl->epoch, ep + 1u);
            }
        }
        return;
    }

    // ========================================================================
    // STOCHASTIC PATH: Phase 1 (Local Max + SumExp -> Per-Logit Exchange #1)
    // ========================================================================
    {
        float lmax = -INFINITY;
        #pragma unroll
        for (int e = 0; e < MAX_ELEMS; ++e) lmax = fmaxf(lmax, tv[e]);
        float bmax = block_reduce_max<NTHR>(lmax, s_f);

        float lsum = 0.0f;
        if (bmax > -INFINITY) {
            if constexpr (MAX_ELEMS == 2) {
                const int v0 = v_base + tid * 2;
                if (v0 + 0 < v_end) lsum += expf(tv[0] - bmax);
                if (v0 + 1 < v_end) lsum += expf(tv[1] - bmax);
            } else {
                #pragma unroll
                for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                    const int v0 = v_base + (c * NTHR + tid) * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) if (v0 + k < v_end) lsum += expf(tv[c * 4 + k] - bmax);
                }
            }
        }
        float bsum = block_reduce_sum<NTHR>(lsum, s_f);
        if (tid == 0) {
            ctrl->cta_tmax[par][logit_idx][blk] = bmax;
            ctrl->cta_tsum[par][logit_idx][blk] = (bmax > -INFINITY) ? bsum : 0.0f;
        }

        if (load_draft) {
            float dmax = -INFINITY;
            #pragma unroll
            for (int e = 0; e < MAX_ELEMS; ++e) dmax = fmaxf(dmax, dv[e]);
            float bdmax = block_reduce_max<NTHR>(dmax, s_f);
            float dsum = 0.0f;
            if (bdmax > -INFINITY) {
                if constexpr (MAX_ELEMS == 2) {
                    const int v0 = v_base + tid * 2;
                    if (v0 + 0 < v_end) dsum += expf(dv[0] - bdmax);
                    if (v0 + 1 < v_end) dsum += expf(dv[1] - bdmax);
                } else {
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * NTHR + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) if (v0 + k < v_end) dsum += expf(dv[c * 4 + k] - bdmax);
                    }
                }
            }
            float bdsum = block_reduce_sum<NTHR>(dsum, s_f);
            if (tid == 0) {
                ctrl->cta_dmax[par][logit_idx][blk] = bdmax;
                ctrl->cta_dsum[par][logit_idx][blk] = (bdmax > -INFINITY) ? bdsum : 0.0f;
            }
        }
    }
    __syncthreads();

    // Per-logit arrival -> Last CTA publishes Exchange #1 -> ALL CTAs of logit_idx poll (ZERO grid.sync()!)
    const uint32_t step_p1 = sub_step++;
    const uint32_t slot_p1 = step_p1 & 1u;
    const uint32_t tag     = tag_base + step_p1;
    if (warp == 0) {
        int is_last = 0;
        if (lane == 0) {
            uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
            if (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) {
                is_last = 1;
                st_relaxed_gpu_u32(&ctrl->arr_logit[par][logit_idx], 0u);
            }
        }
        is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

        if (is_last) {
            float lm = (lane < CTAS_PER_LOGIT) ? ctrl->cta_tmax[par][logit_idx][lane] : -INFINITY;
            float tmx = lm;
            #pragma unroll
            for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) tmx = fmaxf(tmx, __shfl_xor_sync(0xFFFFFFFFu, tmx, off));
            float tsm = (lane < CTAS_PER_LOGIT && lm > -INFINITY && tmx > -INFINITY)
                        ? (ctrl->cta_tsum[par][logit_idx][lane] * expf(lm - tmx)) : 0.0f;
            #pragma unroll
            for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) tsm += __shfl_xor_sync(0xFFFFFFFFu, tsm, off);

            float dmx = -INFINITY, dsm = 0.0f;
            if (load_draft) {
                float dlm = (lane < CTAS_PER_LOGIT) ? ctrl->cta_dmax[par][logit_idx][lane] : -INFINITY;
                dmx = dlm;
                #pragma unroll
                for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xFFFFFFFFu, dmx, off));
                dsm = (lane < CTAS_PER_LOGIT && dlm > -INFINITY && dmx > -INFINITY)
                      ? (ctrl->cta_dsum[par][logit_idx][lane] * expf(dlm - dmx)) : 0.0f;
                #pragma unroll
                for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) dsm += __shfl_xor_sync(0xFFFFFFFFu, dsm, off);
            }

            float r_tds = 0.0f, r_dds = 0.0f;
            if (!is_bonus && lane == 0 && ds_next >= vocab_offset && ds_next < vocab_offset + vocab_local) {
                int64_t lds = ds_next - vocab_offset;
                float tv_ds = load_scalar_f32(t_row, lds);
                if (t_inv != 1.0f) tv_ds *= t_inv;
                r_tds = tv_ds;
                if (load_draft) {
                    float dv_ds = load_scalar_f32(d_row, lds);
                    if (inv_t != 1.0f) dv_ds *= inv_t;
                    r_dds = dv_ds;
                }
            }
            r_tds = __shfl_sync(0xFFFFFFFFu, r_tds, 0);
            r_dds = __shfl_sync(0xFFFFFFFFu, r_dds, 0);

            const size_t idx_rw  = static_cast<size_t>(logit_idx) * MAX_WORLD + rank;
            const size_t idx_srw = (static_cast<size_t>(slot_p1) * MAX_LOGITS + logit_idx) * MAX_WORLD + rank;
            if (multicast_ptr != 0ull) {
                if (lane == 0) {
                    multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, t_max) + idx_rw  * 4, tmx);
                    multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, t_sum) + idx_srw * 4, tsm);
                    multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, d_max) + idx_rw  * 4, dmx);
                    multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, d_sum) + idx_rw  * 4, dsm);
                    multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, t_ds)  + idx_srw * 4, r_tds);
                    multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, d_ds)  + idx_rw  * 4, r_dds);
                }
            } else if (lane < world) {
                RSV3Bank* pb = &reinterpret_cast<RSV3Mailbox*>(peers[lane])->banks[par];
                pb->t_max[logit_idx][rank]          = tmx;
                pb->t_sum[slot_p1][logit_idx][rank] = tsm;
                pb->d_max[logit_idx][rank]          = dmx;
                pb->d_sum[logit_idx][rank]          = dsm;
                pb->t_ds[slot_p1][logit_idx][rank]  = r_tds;
                pb->d_ds[logit_idx][rank]           = r_dds;
            }
            __syncwarp();
            const size_t f_off = bank_base_off + offsetof(RSV3Bank, flag_logit) + idx_srw * 4;
            publish_flag_u32(tag, multicast_ptr, f_off, peers, world, lane);
        }

        // ALL CTAs of logit_idx (or just leader if !HAS_MASK) poll Exchange #1!
        // Note: if !HAS_MASK, only is_last needs to finish logit_idx and bump req_p1_done;
        // non-last CTAs of logit_idx can wait directly on req_stage!
        if (HAS_MASK || is_last) {
            if (lane < world) {
                wait_flag_sys_u32(&my_bank->flag_logit[slot_p1][logit_idx][lane], tag, world);
            }
            __syncwarp();
            fence_after_poll(world);
            __syncwarp();

            float lm = (lane < world) ? ld_cg_f32(&my_bank->t_max[logit_idx][lane]) : -INFINITY;
            float gmx = lm;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xFFFFFFFFu, gmx, off));
            float gsm = (lane < world && lm > -INFINITY && gmx > -INFINITY)
                        ? (ld_cg_f32(&my_bank->t_sum[slot_p1][logit_idx][lane]) * expf(lm - gmx)) : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) gsm += __shfl_xor_sync(0xFFFFFFFFu, gsm, off);

            if (lane == 0) {
                s_g_tmax = gmx;
                s_g_tsum = (gmx > -INFINITY) ? gsm : 0.0f;
            }
            if (is_last) {
                float dgmx = -INFINITY, dgsm = 0.0f;
                if (load_draft) {
                    float dlm = (lane < world) ? ld_cg_f32(&my_bank->d_max[logit_idx][lane]) : -INFINITY;
                    dgmx = dlm;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) dgmx = fmaxf(dgmx, __shfl_xor_sync(0xFFFFFFFFu, dgmx, off));
                    dgsm = (lane < world && dlm > -INFINITY && dgmx > -INFINITY)
                           ? (ld_cg_f32(&my_bank->d_sum[logit_idx][lane]) * expf(dlm - dgmx)) : 0.0f;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) dgsm += __shfl_xor_sync(0xFFFFFFFFu, dgsm, off);
                }
                if (lane == 0) {
                    ctrl->g_tmax[par][logit_idx] = gmx;
                    ctrl->g_tsum[par][logit_idx] = (gmx > -INFINITY) ? gsm : 0.0f;
                    ctrl->g_tlse[par][logit_idx] = (gmx > -INFINITY) ? (gmx + logf(gsm)) : -INFINITY;
                    if (load_draft) {
                        ctrl->g_dlse[par][logit_idx] = (dgmx > -INFINITY) ? (dgmx + logf(dgsm)) : -INFINITY;
                    }
                    if (!is_bonus && ds_next >= 0) {
                        int owner = static_cast<int>(ds_next / vocab_local);
                        ctrl->g_tds[par][logit_idx] = ld_cg_f32(&my_bank->t_ds[slot_p1][logit_idx][owner]);
                        ctrl->g_dds[par][logit_idx] = ld_cg_f32(&my_bank->d_ds[logit_idx][owner]);
                    }
                }
            }
        }
    }
    if constexpr (HAS_MASK) {
        __syncthreads();
    }

    // ========================================================================
    // Phase 1.5 (HAS_MASK): 1-Pass Fast-Nucleus Exact Collector + Exact Fallback
    //   ZERO grid.sync() — per-logit arrival & m_bcast_tag synchronization!
    // ========================================================================
    if constexpr (HAS_MASK) {
        const float g_tmax = s_g_tmax;
        const float r_minp = do_min_p ? min_p_ptr[req_state_idx] : 0.0f;
        const int32_t r_topk = do_top_k ? top_k_ptr[req_state_idx] : vocab_full;
        const float r_topp = do_top_p ? top_p_ptr[req_state_idx] : 1.0f;

        const bool active_minp = (r_minp > 0.0f && g_tmax > -INFINITY);
        const bool active_topk = (r_topk < vocab_full && g_tmax > -INFINITY);
        const bool active_topp = (r_topp < 1.0f && g_tmax > -INFINITY);

        // 1.5a: min_p (zero sync!)
        if (active_minp) {
            const float thresh = g_tmax + logf(r_minp);
            #pragma unroll
            for (int e = 0; e < MAX_ELEMS; ++e) {
                if (tv[e] < thresh) tv[e] = -INFINITY;
            }
        }

        bool need_lse_refresh = active_minp;
        bool fast_resolved = false;

        if (active_topk || active_topp) {
            __shared__ int32_t s_bcnt[BINS];
            __shared__ float   s_bwsum[BINS];
            __shared__ int32_t s_bmin[BINS];
            __shared__ int32_t s_bmax[BINS];
            // Per-warp private histograms (4 KB SMEM; HAS_MASK always uses NTHR=256 => 8 warps -> 0 cross-warp stalls!)
            __shared__ int32_t s_wcnt_h[8][BINS];
            __shared__ float   s_wwsum_h[8][BINS];
            __shared__ float   s_ex_v[FAST_CAP];
            __shared__ int32_t s_ex_i[FAST_CAP];
            __shared__ int32_t s_cta_ex_n;
            __shared__ int32_t s_cta_ex_base;

            // --- ROUND 0: Simultaneous 64-bin Per-Warp Histogram + CTA-Local Fast-Nucleus Capture ---
            const bool need_wsum_r0 = active_topp;
            const bool skip_bin63_exp = active_topp && !active_minp && !active_topk;
            if (tid < BINS) {
                s_bmin[tid]  = 0x7FFFFFFF;
                s_bmax[tid]  = -0x7FFFFFFF;
            }
            if (tid == 0) s_cta_ex_n = 0;
            s_wcnt_h[warp][lane]       = 0;
            s_wcnt_h[warp][lane + 32]  = 0;
            s_wwsum_h[warp][lane]      = 0.0f;
            s_wwsum_h[warp][lane + 32] = 0.0f;
            __syncthreads();

            int32_t tail_cnt = 0;
            float   tail_w   = 0.0f;
            int32_t tail_min = 0x7FFFFFFF;
            int32_t tail_max = -0x7FFFFFFF;

            auto scan_r0_elem = [&](int vi, float val) {
                if (vi < v_end && val > -INFINITY) {
                    int b = delta_to_bin_r0(g_tmax - val);
                    if (b == 63) {
                        tail_cnt++;
                        if (need_wsum_r0 && !skip_bin63_exp) tail_w += expf(val - g_tmax);
                        int32_t ov = float_to_ord_i32(val);
                        if (ov < tail_min) tail_min = ov;
                        if (ov > tail_max) tail_max = ov;
                    } else {
                        atomicAdd(&s_wcnt_h[warp][b], 1);
                        if (need_wsum_r0) atomicAdd(&s_wwsum_h[warp][b], expf(val - g_tmax));
                        if (b <= FAST_BIN_MAX) {
                            int pos_ex = atomicAdd(&s_cta_ex_n, 1);
                            if (pos_ex < FAST_CAP) {
                                s_ex_v[pos_ex] = val;
                                s_ex_i[pos_ex] = vocab_offset + vi;
                            }
                        }
                    }
                }
            };

            if constexpr (MAX_ELEMS == 2) {
                const int v0 = v_base + tid * 2;
                scan_r0_elem(v0 + 0, tv[0]);
                scan_r0_elem(v0 + 1, tv[1]);
            } else {
                #pragma unroll
                for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                    const int v0 = v_base + (c * NTHR + tid) * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) scan_r0_elem(v0 + k, tv[c * 4 + k]);
                }
            }

            // Warp-reduce bin 63
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                tail_cnt += __shfl_xor_sync(0xFFFFFFFFu, tail_cnt, off);
                if (need_wsum_r0 && !skip_bin63_exp) tail_w += __shfl_xor_sync(0xFFFFFFFFu, tail_w, off);
                tail_min = min(tail_min, __shfl_xor_sync(0xFFFFFFFFu, tail_min, off));
                tail_max = max(tail_max, __shfl_xor_sync(0xFFFFFFFFu, tail_max, off));
            }
            if (lane == 0 && tail_cnt > 0) {
                s_wcnt_h[warp][63] = tail_cnt;
                if (need_wsum_r0 && !skip_bin63_exp) s_wwsum_h[warp][63] = tail_w;
                atomicMin(&s_bmin[63], tail_min);
                atomicMax(&s_bmax[63], tail_max);
            }
            __syncthreads();

            // Merge 8 per-warp histograms -> global ctrl->l_bin_* (threads 0..63) + 1 atomicAdd flush for s_cta_ex_n!
            if (tid == 0) {
                int32_t cn = s_cta_ex_n;
                s_cta_ex_base = (cn > 0) ? atomicAdd(&ctrl->l_ex_cnt[par][logit_idx], cn) : FAST_CAP;
            }
            if (tid < BINS) {
                int32_t cs = 0;
                float   ws = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    cs += s_wcnt_h[w][tid];
                    if (need_wsum_r0) ws += s_wwsum_h[w][tid];
                }
                if (cs > 0) {
                    atomicAdd(&ctrl->l_bin_cnt[par][logit_idx][tid], cs);
                    if (need_wsum_r0) atomicAdd(&ctrl->l_bin_wsum[par][logit_idx][tid], ws);
                    if (tid == 63) {
                        atomicMin(&ctrl->l_bin_minv_ord[par][logit_idx][63], s_bmin[63]);
                        atomicMax(&ctrl->l_bin_maxv_ord[par][logit_idx][63], s_bmax[63]);
                    }
                }
            }
            __syncthreads();
            {
                const int32_t cn = s_cta_ex_n;
                const int32_t cb = s_cta_ex_base;
                if (cn > 0 && cb < FAST_CAP && tid < cn && (cb + tid) < FAST_CAP) {
                    ctrl->l_ex_val[par][logit_idx][cb + tid] = s_ex_v[tid];
                    ctrl->l_ex_idx[par][logit_idx][cb + tid] = s_ex_i[tid];
                }
            }
            __syncthreads();

            // Per-logit arrival -> Last CTA publishes Round 0 histogram + fast exact candidates!
            __shared__ int s_is_last_r0;
            if (tid == 0) {
                uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
                s_is_last_r0 = (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) ? 1 : 0;
                if (s_is_last_r0) st_relaxed_gpu_u32(&ctrl->arr_logit[par][logit_idx], 0u);
            }
            __syncthreads();

            const uint32_t step_r0 = sub_step++;
            const uint32_t slot_r0 = step_r0 & 1u;
            const uint32_t tag_r0  = tag_base + step_r0;
            uint32_t btag_r0 = my_bcast++;
            if (s_is_last_r0) {
                int32_t my_ex_n = ctrl->l_ex_cnt[par][logit_idx];
                int32_t send_n = (my_ex_n <= FAST_CAP) ? my_ex_n : 0;
                const size_t idx_srw_r0 = (static_cast<size_t>(slot_r0) * MAX_LOGITS + logit_idx) * MAX_WORLD + rank;

                if (multicast_ptr != 0ull) {
                    const size_t bin_base = idx_srw_r0 * BINS;
                    const size_t ex_base  = idx_srw_r0 * FAST_CAP;
                    if (tid < BINS) {
                        int32_t cnt = ctrl->l_bin_cnt[par][logit_idx][tid];
                        multimem_st_relaxed_sys_u32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_cnt) + (bin_base + tid) * 4, static_cast<uint32_t>(cnt));
                        if (need_wsum_r0)
                            multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_wsum) + (bin_base + tid) * 4, ctrl->l_bin_wsum[par][logit_idx][tid]);
                        if (tid == 63) {
                            float mn = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_minv_ord[par][logit_idx][63]) : INFINITY;
                            float mx = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_maxv_ord[par][logit_idx][63]) : -INFINITY;
                            multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_minv) + (bin_base + 63) * 4, mn);
                            multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_maxv) + (bin_base + 63) * 4, mx);
                        }
                    }
                    if (tid == 0) {
                        multimem_st_relaxed_sys_u32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, ex_cnt) + idx_srw_r0 * 4, static_cast<uint32_t>(my_ex_n));
                    }
                    if (tid < send_n) {
                        multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, ex_val) + (ex_base + tid) * 4, ctrl->l_ex_val[par][logit_idx][tid]);
                        multimem_st_relaxed_sys_u32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, ex_idx) + (ex_base + tid) * 4, static_cast<uint32_t>(ctrl->l_ex_idx[par][logit_idx][tid]));
                    }
                } else {
                    for (int p = 0; p < world; ++p) {
                        RSV3Bank* pb = &reinterpret_cast<RSV3Mailbox*>(peers[p])->banks[par];
                        if (tid < BINS) {
                            int32_t cnt = ctrl->l_bin_cnt[par][logit_idx][tid];
                            pb->bin_cnt[slot_r0][logit_idx][rank][tid] = cnt;
                            if (need_wsum_r0) pb->bin_wsum[slot_r0][logit_idx][rank][tid] = ctrl->l_bin_wsum[par][logit_idx][tid];
                            if (tid == 63) {
                                pb->bin_minv[slot_r0][logit_idx][rank][63] = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_minv_ord[par][logit_idx][63]) : INFINITY;
                                pb->bin_maxv[slot_r0][logit_idx][rank][63] = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_maxv_ord[par][logit_idx][63]) : -INFINITY;
                            }
                        }
                        if (tid == 0) pb->ex_cnt[slot_r0][logit_idx][rank] = my_ex_n;
                        if (tid < send_n) {
                            pb->ex_val[slot_r0][logit_idx][rank][tid] = ctrl->l_ex_val[par][logit_idx][tid];
                            pb->ex_idx[slot_r0][logit_idx][rank][tid] = ctrl->l_ex_idx[par][logit_idx][tid];
                        }
                    }
                }
                // Reset local scratch for any subsequent refinement round
                if (tid < BINS) {
                    ctrl->l_bin_cnt[par][logit_idx][tid]      = 0;
                    ctrl->l_bin_wsum[par][logit_idx][tid]     = 0.0f;
                    ctrl->l_bin_minv_ord[par][logit_idx][tid] = 0x7FFFFFFF;
                    ctrl->l_bin_maxv_ord[par][logit_idx][tid] = -0x7FFFFFFF;
                }
                if (tid == 0) ctrl->l_ex_cnt[par][logit_idx] = 0;
                __syncthreads();

                if (warp == 0) {
                    const size_t f_off = bank_base_off + offsetof(RSV3Bank, flag_logit) + idx_srw_r0 * 4;
                    publish_flag_u32(tag_r0, multicast_ptr, f_off, peers, world, lane);
                    if (lane < world) wait_flag_sys_u32(&my_bank->flag_logit[slot_r0][logit_idx][lane], tag_r0, world);
                    __syncwarp();
                    fence_after_poll(world);
                }
                __syncthreads();

                // Combine 64 bins across world in parallel (threads 0..63)
                if (tid < BINS) {
                    int32_t gc = 0;
                    float gw = 0.0f, gmin = INFINITY, gmax = -INFINITY;
                    for (int p = 0; p < world; ++p) {
                        int32_t c = ld_cg_i32(&my_bank->bin_cnt[slot_r0][logit_idx][p][tid]);
                        gc += c;
                        if (need_wsum_r0) gw += ld_cg_f32(&my_bank->bin_wsum[slot_r0][logit_idx][p][tid]);
                        if (tid == 63 && c > 0) {
                            gmin = fminf(gmin, ld_cg_f32(&my_bank->bin_minv[slot_r0][logit_idx][p][63]));
                            gmax = fmaxf(gmax, ld_cg_f32(&my_bank->bin_maxv[slot_r0][logit_idx][p][63]));
                        }
                    }
                    s_bcnt[tid]  = gc;
                    s_bwsum[tid] = gw;
                    if (tid == 63) {
                        s_bmin[63] = __float_as_int(gmin);
                        s_bmax[63] = __float_as_int(gmax);
                    }
                }
                __syncthreads();

                if (tid == 0) {
                    int32_t tot_ex = 0;
                    bool any_ovf = false;
                    for (int p = 0; p < world; ++p) {
                        int32_t c = ld_cg_i32(&my_bank->ex_cnt[slot_r0][logit_idx][p]);
                        if (c > FAST_CAP) any_ovf = true;
                        tot_ex += c;
                    }
                    bool fast_cap_ok = (!any_ovf) && (tot_ex > 0) && (tot_ex <= FAST_CAP);
                    float Z_r0 = 0.0f;
                    if (need_wsum_r0) {
                        if (skip_bin63_exp) {
                            Z_r0 = s_g_tsum;
                            float s062 = 0.0f;
                            for (int b = 0; b < 63; ++b) s062 += s_bwsum[b];
                            s_bwsum[63] = fmaxf(Z_r0 - s062, 0.0f);
                        } else {
                            for (int b = 0; b < BINS; ++b) Z_r0 += s_bwsum[b];
                        }
                    }
                    float fast_wsum = 0.0f;
                    if (need_wsum_r0) {
                        for (int b = 0; b <= FAST_BIN_MAX; ++b) fast_wsum += s_bwsum[b];
                    }

                    bool can_fast = false;
                    if (fast_cap_ok) {
                        if (active_topk) can_fast = (tot_ex >= r_topk);
                        else             can_fast = (fast_wsum >= r_topp * Z_r0);
                    }

                    if (can_fast) {
                        // 1-PASS FAST-NUCLEUS EXACT RESOLUTION (handles top_k, top_p, OR BOTH!)
                        int total = 0;
                        for (int p = 0; p < world; ++p) {
                            int32_t n = ld_cg_i32(&my_bank->ex_cnt[slot_r0][logit_idx][p]);
                            for (int j = 0; j < n; ++j) {
                                s_ex_v[total] = ld_cg_f32(&my_bank->ex_val[slot_r0][logit_idx][p][j]);
                                s_ex_i[total] = ld_cg_i32(&my_bank->ex_idx[slot_r0][logit_idx][p][j]);
                                total++;
                            }
                        }
                        // Insertion sort descending by val, ascending by idx (total <= 64)
                        for (int a = 1; a < total; ++a) {
                            float kv = s_ex_v[a]; int32_t ki = s_ex_i[a];
                            int b = a - 1;
                            while (b >= 0 && (s_ex_v[b] < kv || (s_ex_v[b] == kv && s_ex_i[b] > ki))) {
                                s_ex_v[b + 1] = s_ex_v[b]; s_ex_i[b + 1] = s_ex_i[b];
                                --b;
                            }
                            s_ex_v[b + 1] = kv; s_ex_i[b + 1] = ki;
                        }
                        int k_end = total;
                        if (active_topk) {
                            int pick_k = (r_topk - 1 < total) ? (r_topk - 1) : (total - 1);
                            float kth_val = s_ex_v[pick_k];
                            k_end = pick_k + 1;
                            while (k_end < total && s_ex_v[k_end] == kth_val) k_end++;
                        }
                        int pick = k_end - 1;
                        int32_t cut_idx = vocab_full;
                        float Z_final = 0.0f;
                        if (active_topp) {
                            float Z_eff = Z_r0;
                            if (active_topk) {
                                Z_eff = 0.0f;
                                for (int j = 0; j < k_end; ++j) Z_eff += expf(s_ex_v[j] - g_tmax);
                            }
                            float thresh_w = r_topp * Z_eff;
                            float cw = 0.0f;
                            pick = k_end - 1;
                            for (int j = 0; j < k_end; ++j) {
                                cw += expf(s_ex_v[j] - g_tmax);
                                if (cw >= thresh_w) { pick = j; break; }
                            }
                            Z_final = cw;
                            cut_idx = s_ex_i[pick];
                        } else {
                            for (int j = 0; j <= pick; ++j) Z_final += expf(s_ex_v[j] - g_tmax);
                            cut_idx = vocab_full;
                        }
                        ctrl->s_pivot[par][logit_idx]      = s_ex_v[pick];
                        ctrl->s_cutoff_idx[par][logit_idx] = cut_idx;
                        ctrl->g_tlse[par][logit_idx]       = (Z_final > 0.0f) ? (g_tmax + logf(Z_final)) : -INFINITY;
                        if (!is_bonus && ds_next >= 0) {
                            float tds_new = -INFINITY;
                            for (int j = 0; j <= pick; ++j) {
                                if (static_cast<int64_t>(s_ex_i[j]) == ds_next) { tds_new = s_ex_v[j]; break; }
                            }
                            ctrl->g_tds[par][logit_idx] = tds_new;
                        }
                        ctrl->s_mode[par][logit_idx] = 6; // FAST_DONE!
                    } else {
                        // Initialize first active stage from Round 0's already-computed histogram!
                        const bool is_topp0 = !active_topk;
                        if (!is_topp0) {
                            int32_t cum = 0, b_star = -1;
                            for (int b = 0; b < BINS; ++b) {
                                if (cum + s_bcnt[b] >= r_topk) { b_star = b; break; }
                                cum += s_bcnt[b];
                            }
                            if (b_star < 0) {
                                ctrl->s_pivot[par][logit_idx] = -INFINITY;
                                ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                ctrl->s_mode[par][logit_idx] = 0;
                            } else {
                                int32_t cnt = s_bcnt[b_star];
                                ctrl->s_rem_k[par][logit_idx] = r_topk - cum;
                                if (b_star > 0 && b_star < 63) {
                                    ctrl->s_target_bin[par][logit_idx] = b_star;
                                    if (cnt == 1) ctrl->s_mode[par][logit_idx] = 5;
                                    else if (cnt <= EXACT_CAP) ctrl->s_mode[par][logit_idx] = 3;
                                    else {
                                        float lo_b, hi_b; bin_r0_bounds(b_star, g_tmax, lo_b, hi_b);
                                        ctrl->s_lo[par][logit_idx] = lo_b; ctrl->s_hi[par][logit_idx] = hi_b;
                                        ctrl->s_mode[par][logit_idx] = 2;
                                    }
                                } else {
                                    float b_min = (b_star == 0) ? g_tmax : __int_as_float(s_bmin[63]);
                                    float b_max = (b_star == 0) ? g_tmax : __int_as_float(s_bmax[63]);
                                    ctrl->s_target_bin[par][logit_idx] = -1;
                                    if (cnt == 1 || b_min == b_max) {
                                        ctrl->s_pivot[par][logit_idx] = b_min;
                                        ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                        ctrl->s_mode[par][logit_idx] = 0;
                                    } else if (cnt <= EXACT_CAP) {
                                        ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                        ctrl->s_mode[par][logit_idx] = 3;
                                    } else {
                                        ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                        ctrl->s_mode[par][logit_idx] = 2;
                                    }
                                }
                            }
                        } else {
                            float rem_w = r_topp * Z_r0;
                            float cum_w = 0.0f;
                            int b_star = -1, last_ne = 0;
                            for (int b = 0; b < BINS; ++b) {
                                if (s_bcnt[b] > 0) last_ne = b;
                                if (b_star < 0 && s_bcnt[b] > 0 && cum_w + s_bwsum[b] >= rem_w) { b_star = b; break; }
                                cum_w += s_bwsum[b];
                            }
                            if (b_star < 0) b_star = last_ne;
                            int32_t cnt = s_bcnt[b_star];
                            float new_rem = fmaxf(rem_w - cum_w, 0.0f);
                            ctrl->s_rem_w[par][logit_idx] = new_rem;
                            if (b_star > 0 && b_star < 63) {
                                ctrl->s_target_bin[par][logit_idx] = b_star;
                                if (cnt == 1) ctrl->s_mode[par][logit_idx] = 5;
                                else if (cnt <= EXACT_CAP) ctrl->s_mode[par][logit_idx] = 3;
                                else {
                                    float lo_b, hi_b; bin_r0_bounds(b_star, g_tmax, lo_b, hi_b);
                                    ctrl->s_lo[par][logit_idx] = lo_b; ctrl->s_hi[par][logit_idx] = hi_b;
                                    ctrl->s_mode[par][logit_idx] = 2;
                                }
                            } else {
                                float b_min = (b_star == 0) ? g_tmax : __int_as_float(s_bmin[63]);
                                float b_max = (b_star == 0) ? g_tmax : __int_as_float(s_bmax[63]);
                                ctrl->s_target_bin[par][logit_idx] = -1;
                                if (cnt == 1) {
                                    ctrl->s_pivot[par][logit_idx] = b_min;
                                    ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                    ctrl->s_mode[par][logit_idx] = 0;
                                } else if (b_min == b_max) {
                                    float w1 = expf(b_max - g_tmax);
                                    int32_t need = (w1 > 0.0f) ? static_cast<int32_t>(ceilf(new_rem / w1)) : cnt;
                                    if (need < 1 && cum_w == 0.0f) need = 1;
                                    if (need >= cnt) {
                                        ctrl->s_pivot[par][logit_idx] = b_min;
                                        ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                        ctrl->s_mode[par][logit_idx] = 0;
                                    } else {
                                        int32_t prec = 0;
                                        for (int p = 0; p < rank; ++p) prec += ld_cg_i32(&my_bank->bin_cnt[slot_r0][logit_idx][p][b_star]);
                                        int32_t my_keep = (need - prec > 0) ? (need - prec) : 0;
                                        ctrl->s_pivot[par][logit_idx] = b_max;
                                        ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                        ctrl->s_tie_keep[par][logit_idx] = my_keep;
                                        ctrl->s_mode[par][logit_idx] = 4;
                                    }
                                } else if (cnt <= EXACT_CAP) {
                                    ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                    ctrl->s_mode[par][logit_idx] = 3;
                                } else {
                                    ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                    ctrl->s_mode[par][logit_idx] = 2;
                                }
                            }
                        }
                    }
                    st_release_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx], btag_r0);
                }
            }
            // All CTAs of logit_idx wait for Round-0 decision (NO grid.sync()!)
            if (tid == 0) {
                while (ld_relaxed_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx]) < btag_r0) {}
                asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            }
            __syncthreads();

            int mode0 = ctrl->s_mode[par][logit_idx];
            if (mode0 == 6) {
                // FAST_DONE! Mask tv[] directly and SKIP all remaining Phase 1.5 work + refresh!
                const float pivot = ctrl->s_pivot[par][logit_idx];
                const int32_t cut_idx = ctrl->s_cutoff_idx[par][logit_idx];
                auto mask_fast = [&](int vi, float& val) {
                    if (vi < v_end && (val < pivot || (val == pivot && (vocab_offset + vi) > cut_idx))) val = -INFINITY;
                };
                if constexpr (MAX_ELEMS == 2) {
                    const int v0 = v_base + tid * 2;
                    mask_fast(v0 + 0, tv[0]); mask_fast(v0 + 1, tv[1]);
                } else {
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * NTHR + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) mask_fast(v0 + k, tv[c * 4 + k]);
                    }
                }
                need_lse_refresh = false;
                fast_resolved = true;
            } else {
                // Exact multi-round fallback (runs stage 0 = top_k if active, stage 1 = top_p if active)
                need_lse_refresh = true;
                for (int stage = 0; stage < 2; ++stage) {
                    if (stage == 0 && !active_topk) continue;
                    if (stage == 1 && !active_topp) continue;
                    const bool is_topp_stage = (stage == 1);
                    const bool need_r0_hist  = (stage == 1 && active_topk); // top_p after top_k needs fresh R0 hist

                    if (need_r0_hist) {
                        __syncthreads();
                        uint32_t bt = my_bcast++;
                        if (tid == 0) {
                            uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
                            if (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) {
                                st_relaxed_gpu_u32(&ctrl->arr_logit[par][logit_idx], 0u);
                                ctrl->s_mode[par][logit_idx] = 1;
                                ctrl->s_target_bin[par][logit_idx] = -1;
                                ctrl->s_lo[par][logit_idx] = -INFINITY;
                                ctrl->s_hi[par][logit_idx] = g_tmax;
                                ctrl->s_rem_w[par][logit_idx] = 0.0f;
                                st_release_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx], bt);
                            }
                            while (ld_relaxed_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx]) < bt) {}
                            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                        }
                        __syncthreads();
                    }

                    const int start_rnd = need_r0_hist ? 0 : 1;
                    for (int rnd = start_rnd; rnd < 4; ++rnd) {
                        int mode = ctrl->s_mode[par][logit_idx];
                        if (mode != 1 && mode != 2) break;

                        if (tid < BINS) {
                            s_bcnt[tid] = 0; s_bwsum[tid] = 0.0f;
                            s_bmin[tid] = 0x7FFFFFFF; s_bmax[tid] = -0x7FFFFFFF;
                        }
                        __syncthreads();

                        const float lo_v = ctrl->s_lo[par][logit_idx];
                        const float hi_v = ctrl->s_hi[par][logit_idx];
                        const int32_t tbin = ctrl->s_target_bin[par][logit_idx];
                        const float span = hi_v - lo_v;
                        const float inv_span = (span > 0.0f) ? (static_cast<float>(BINS) / span) : 0.0f;

                        auto scan_ref = [&](int vi, float val) {
                            if (vi < v_end && val > -INFINITY) {
                                if (mode == 1) {
                                    int b = delta_to_bin_r0(g_tmax - val);
                                    atomicAdd(&s_bcnt[b], 1);
                                    if (is_topp_stage) atomicAdd(&s_bwsum[b], expf(val - g_tmax));
                                    if (b == 63) {
                                        int32_t ov = float_to_ord_i32(val);
                                        atomicMin(&s_bmin[63], ov); atomicMax(&s_bmax[63], ov);
                                    }
                                } else {
                                    bool in_r = (tbin >= 0) ? (delta_to_bin_r0(g_tmax - val) == tbin)
                                                            : (val >= lo_v && val <= hi_v);
                                    if (in_r) {
                                        int bi = static_cast<int>((hi_v - val) * inv_span);
                                        if (bi < 0) bi = 0; if (bi >= BINS) bi = BINS - 1;
                                        atomicAdd(&s_bcnt[bi], 1);
                                        if (is_topp_stage) atomicAdd(&s_bwsum[bi], expf(val - g_tmax));
                                        int32_t ov = float_to_ord_i32(val);
                                        atomicMin(&s_bmin[bi], ov); atomicMax(&s_bmax[bi], ov);
                                    }
                                }
                            }
                        };
                        if constexpr (MAX_ELEMS == 2) {
                            const int v0 = v_base + tid * 2;
                            scan_ref(v0 + 0, tv[0]); scan_ref(v0 + 1, tv[1]);
                        } else {
                            #pragma unroll
                            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                                const int v0 = v_base + (c * NTHR + tid) * 4;
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) scan_ref(v0 + k, tv[c * 4 + k]);
                            }
                        }
                        __syncthreads();

                        if (tid < BINS && s_bcnt[tid] > 0) {
                            atomicAdd(&ctrl->l_bin_cnt[par][logit_idx][tid], s_bcnt[tid]);
                            if (is_topp_stage) atomicAdd(&ctrl->l_bin_wsum[par][logit_idx][tid], s_bwsum[tid]);
                            if (mode == 2 || tid == 63) {
                                atomicMin(&ctrl->l_bin_minv_ord[par][logit_idx][tid], s_bmin[tid]);
                                atomicMax(&ctrl->l_bin_maxv_ord[par][logit_idx][tid], s_bmax[tid]);
                            }
                        }
                        __syncthreads();

                        __shared__ int s_is_last_ref;
                        if (tid == 0) {
                            uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
                            s_is_last_ref = (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) ? 1 : 0;
                            if (s_is_last_ref) st_relaxed_gpu_u32(&ctrl->arr_logit[par][logit_idx], 0u);
                        }
                        __syncthreads();

                        const uint32_t step_ref = sub_step++;
                        const uint32_t slot_ref = step_ref & 1u;
                        const uint32_t tag_ref  = tag_base + step_ref;
                        uint32_t bt_ref = my_bcast++;
                        if (s_is_last_ref) {
                            const size_t idx_srw_ref = (static_cast<size_t>(slot_ref) * MAX_LOGITS + logit_idx) * MAX_WORLD + rank;
                            if (multicast_ptr != 0ull) {
                                const size_t bb = idx_srw_ref * BINS;
                                if (tid < BINS) {
                                    int32_t cnt = ctrl->l_bin_cnt[par][logit_idx][tid];
                                    multimem_st_relaxed_sys_u32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_cnt) + (bb + tid) * 4, static_cast<uint32_t>(cnt));
                                    if (is_topp_stage)
                                        multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_wsum) + (bb + tid) * 4, ctrl->l_bin_wsum[par][logit_idx][tid]);
                                    if (mode == 2 || tid == 63) {
                                        float mn = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_minv_ord[par][logit_idx][tid]) : INFINITY;
                                        float mx = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_maxv_ord[par][logit_idx][tid]) : -INFINITY;
                                        multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_minv) + (bb + tid) * 4, mn);
                                        multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, bin_maxv) + (bb + tid) * 4, mx);
                                    }
                                }
                            } else {
                                for (int p = 0; p < world; ++p) {
                                    RSV3Bank* pb = &reinterpret_cast<RSV3Mailbox*>(peers[p])->banks[par];
                                    if (tid < BINS) {
                                        int32_t cnt = ctrl->l_bin_cnt[par][logit_idx][tid];
                                        pb->bin_cnt[slot_ref][logit_idx][rank][tid] = cnt;
                                        if (is_topp_stage) pb->bin_wsum[slot_ref][logit_idx][rank][tid] = ctrl->l_bin_wsum[par][logit_idx][tid];
                                        if (mode == 2 || tid == 63) {
                                            pb->bin_minv[slot_ref][logit_idx][rank][tid] = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_minv_ord[par][logit_idx][tid]) : INFINITY;
                                            pb->bin_maxv[slot_ref][logit_idx][rank][tid] = (cnt > 0) ? ord_i32_to_float(ctrl->l_bin_maxv_ord[par][logit_idx][tid]) : -INFINITY;
                                        }
                                    }
                                }
                            }
                            if (tid < BINS) {
                                ctrl->l_bin_cnt[par][logit_idx][tid]      = 0;
                                ctrl->l_bin_wsum[par][logit_idx][tid]     = 0.0f;
                                ctrl->l_bin_minv_ord[par][logit_idx][tid] = 0x7FFFFFFF;
                                ctrl->l_bin_maxv_ord[par][logit_idx][tid] = -0x7FFFFFFF;
                            }
                            __syncthreads();
                            if (warp == 0) {
                                const size_t f_off = bank_base_off + offsetof(RSV3Bank, flag_logit) + idx_srw_ref * 4;
                                publish_flag_u32(tag_ref, multicast_ptr, f_off, peers, world, lane);
                                if (lane < world) wait_flag_sys_u32(&my_bank->flag_logit[slot_ref][logit_idx][lane], tag_ref, world);
                                __syncwarp();
                                fence_after_poll(world);
                            }
                            __syncthreads();

                            if (tid < BINS) {
                                int32_t gc = 0; float gw = 0.0f, gmin = INFINITY, gmax = -INFINITY;
                                for (int p = 0; p < world; ++p) {
                                    int32_t c = ld_cg_i32(&my_bank->bin_cnt[slot_ref][logit_idx][p][tid]);
                                    gc += c;
                                    if (is_topp_stage) gw += ld_cg_f32(&my_bank->bin_wsum[slot_ref][logit_idx][p][tid]);
                                    if ((mode == 2 || tid == 63) && c > 0) {
                                        gmin = fminf(gmin, ld_cg_f32(&my_bank->bin_minv[slot_ref][logit_idx][p][tid]));
                                        gmax = fmaxf(gmax, ld_cg_f32(&my_bank->bin_maxv[slot_ref][logit_idx][p][tid]));
                                    }
                                }
                                s_bcnt[tid] = gc; s_bwsum[tid] = gw;
                                if (mode == 2 || tid == 63) {
                                    s_bmin[tid] = __float_as_int(gmin); s_bmax[tid] = __float_as_int(gmax);
                                }
                            }
                            __syncthreads();

                            if (tid == 0) {
                                if (!is_topp_stage) {
                                    int32_t rem_k = ctrl->s_rem_k[par][logit_idx];
                                    int32_t cum = 0, b_star = -1;
                                    for (int b = 0; b < BINS; ++b) {
                                        if (cum + s_bcnt[b] >= rem_k) { b_star = b; break; }
                                        cum += s_bcnt[b];
                                    }
                                    if (b_star < 0) {
                                        ctrl->s_pivot[par][logit_idx] = -INFINITY;
                                        ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                        ctrl->s_mode[par][logit_idx] = 0;
                                    } else {
                                        int32_t cnt = s_bcnt[b_star];
                                        ctrl->s_rem_k[par][logit_idx] = rem_k - cum;
                                        float b_min = __int_as_float(s_bmin[b_star]);
                                        float b_max = __int_as_float(s_bmax[b_star]);
                                        ctrl->s_target_bin[par][logit_idx] = -1;
                                        if (cnt == 1 || b_min == b_max || rnd == 3) {
                                            ctrl->s_pivot[par][logit_idx] = b_min;
                                            ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                            ctrl->s_mode[par][logit_idx] = 0;
                                        } else if (cnt <= EXACT_CAP) {
                                            ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                            ctrl->s_mode[par][logit_idx] = 3;
                                        } else {
                                            ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                            ctrl->s_mode[par][logit_idx] = 2;
                                        }
                                    }
                                } else {
                                    float rem_w = ctrl->s_rem_w[par][logit_idx];
                                    if (rnd == 0) {
                                        float Z = 0.0f;
                                        for (int b = 0; b < BINS; ++b) Z += s_bwsum[b];
                                        rem_w = r_topp * Z;
                                    }
                                    float cum_w = 0.0f; int b_star = -1, last_ne = 0;
                                    for (int b = 0; b < BINS; ++b) {
                                        if (s_bcnt[b] > 0) last_ne = b;
                                        if (b_star < 0 && s_bcnt[b] > 0 && cum_w + s_bwsum[b] >= rem_w) { b_star = b; break; }
                                        cum_w += s_bwsum[b];
                                    }
                                    if (b_star < 0) b_star = last_ne;
                                    int32_t cnt = s_bcnt[b_star];
                                    float new_rem = fmaxf(rem_w - cum_w, 0.0f);
                                    ctrl->s_rem_w[par][logit_idx] = new_rem;
                                    if (mode == 1 && b_star > 0 && b_star < 63) {
                                        ctrl->s_target_bin[par][logit_idx] = b_star;
                                        if (cnt == 1) ctrl->s_mode[par][logit_idx] = 5;
                                        else if (cnt <= EXACT_CAP) ctrl->s_mode[par][logit_idx] = 3;
                                        else {
                                            float lo_b, hi_b; bin_r0_bounds(b_star, g_tmax, lo_b, hi_b);
                                            ctrl->s_lo[par][logit_idx] = lo_b; ctrl->s_hi[par][logit_idx] = hi_b;
                                            ctrl->s_mode[par][logit_idx] = 2;
                                        }
                                    } else {
                                        float b_min = (mode == 1 && b_star == 0) ? g_tmax : __int_as_float(s_bmin[b_star]);
                                        float b_max = (mode == 1 && b_star == 0) ? g_tmax : __int_as_float(s_bmax[b_star]);
                                        ctrl->s_target_bin[par][logit_idx] = -1;
                                        if (cnt == 1) {
                                            ctrl->s_pivot[par][logit_idx] = b_min;
                                            ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                            ctrl->s_mode[par][logit_idx] = 0;
                                        } else if (b_min == b_max || rnd == 3) {
                                            float w1 = expf(b_max - g_tmax);
                                            int32_t need = (w1 > 0.0f) ? static_cast<int32_t>(ceilf(new_rem / w1)) : cnt;
                                            if (need < 1 && cum_w == 0.0f) need = 1;
                                            if (need >= cnt) {
                                                ctrl->s_pivot[par][logit_idx] = b_min;
                                                ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                                ctrl->s_mode[par][logit_idx] = 0;
                                            } else {
                                                int32_t prec = 0;
                                                for (int p = 0; p < rank; ++p) prec += ld_cg_i32(&my_bank->bin_cnt[slot_ref][logit_idx][p][b_star]);
                                                int32_t my_keep = (need - prec > 0) ? (need - prec) : 0;
                                                ctrl->s_pivot[par][logit_idx] = b_max;
                                                ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                                ctrl->s_tie_keep[par][logit_idx] = my_keep;
                                                ctrl->s_mode[par][logit_idx] = 4;
                                            }
                                        } else if (cnt <= EXACT_CAP) {
                                            ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                            ctrl->s_mode[par][logit_idx] = 3;
                                        } else {
                                            ctrl->s_lo[par][logit_idx] = b_min; ctrl->s_hi[par][logit_idx] = b_max;
                                            ctrl->s_mode[par][logit_idx] = 2;
                                        }
                                    }
                                }
                                st_release_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx], bt_ref);
                            }
                        }
                        if (tid == 0) {
                            while (ld_relaxed_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx]) < bt_ref) {}
                            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                        }
                        __syncthreads();
                    } // end rnd loop

                    // EXACT_COLLECT (only if this logit has s_mode == 3 — completely independent per logit!)
                    if (ctrl->s_mode[par][logit_idx] == 3) {
                        const float lo_v = ctrl->s_lo[par][logit_idx];
                        const float hi_v = ctrl->s_hi[par][logit_idx];
                        const int32_t tbin = ctrl->s_target_bin[par][logit_idx];
                        auto scan_ex = [&](int vi, float val) {
                            if (vi < v_end) {
                                bool m = (tbin >= 0) ? (val > -INFINITY && delta_to_bin_r0(g_tmax - val) == tbin)
                                                     : (val >= lo_v && val <= hi_v);
                                if (m) {
                                    int pe = atomicAdd(&ctrl->l_ex_cnt[par][logit_idx], 1);
                                    if (pe < EXACT_CAP) {
                                        ctrl->l_ex_val[par][logit_idx][pe] = val;
                                        ctrl->l_ex_idx[par][logit_idx][pe] = vocab_offset + vi;
                                    }
                                }
                            }
                        };
                        if constexpr (MAX_ELEMS == 2) {
                            const int v0 = v_base + tid * 2;
                            scan_ex(v0 + 0, tv[0]); scan_ex(v0 + 1, tv[1]);
                        } else {
                            #pragma unroll
                            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                                const int v0 = v_base + (c * NTHR + tid) * 4;
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) scan_ex(v0 + k, tv[c * 4 + k]);
                            }
                        }
                        __syncthreads();
                        __shared__ int s_is_last_ex;
                        if (tid == 0) {
                            uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
                            s_is_last_ex = (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) ? 1 : 0;
                            if (s_is_last_ex) st_relaxed_gpu_u32(&ctrl->arr_logit[par][logit_idx], 0u);
                        }
                        __syncthreads();

                        const uint32_t step_ex = sub_step++;
                        const uint32_t slot_ex = step_ex & 1u;
                        const uint32_t tag_ex  = tag_base + step_ex;
                        uint32_t bt_ex = my_bcast++;
                        if (s_is_last_ex) {
                            int32_t my_n = ctrl->l_ex_cnt[par][logit_idx];
                            if (my_n > EXACT_CAP) my_n = EXACT_CAP;
                            const size_t idx_srw_ex = (static_cast<size_t>(slot_ex) * MAX_LOGITS + logit_idx) * MAX_WORLD + rank;
                            if (multicast_ptr != 0ull) {
                                const size_t ex_base = idx_srw_ex * FAST_CAP;
                                if (tid == 0) {
                                    multimem_st_relaxed_sys_u32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, ex_cnt) + idx_srw_ex * 4, static_cast<uint32_t>(my_n));
                                }
                                if (tid < my_n) {
                                    multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, ex_val) + (ex_base + tid) * 4, ctrl->l_ex_val[par][logit_idx][tid]);
                                    multimem_st_relaxed_sys_u32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, ex_idx) + (ex_base + tid) * 4, static_cast<uint32_t>(ctrl->l_ex_idx[par][logit_idx][tid]));
                                }
                            } else {
                                for (int p = 0; p < world; ++p) {
                                    RSV3Bank* pb = &reinterpret_cast<RSV3Mailbox*>(peers[p])->banks[par];
                                    if (tid == 0) pb->ex_cnt[slot_ex][logit_idx][rank] = my_n;
                                    if (tid < my_n) {
                                        pb->ex_val[slot_ex][logit_idx][rank][tid] = ctrl->l_ex_val[par][logit_idx][tid];
                                        pb->ex_idx[slot_ex][logit_idx][rank][tid] = ctrl->l_ex_idx[par][logit_idx][tid];
                                    }
                                }
                            }
                            if (tid == 0) ctrl->l_ex_cnt[par][logit_idx] = 0;
                            __syncthreads();
                            if (warp == 0) {
                                const size_t f_off = bank_base_off + offsetof(RSV3Bank, flag_logit) + idx_srw_ex * 4;
                                publish_flag_u32(tag_ex, multicast_ptr, f_off, peers, world, lane);
                                if (lane < world) wait_flag_sys_u32(&my_bank->flag_logit[slot_ex][logit_idx][lane], tag_ex, world);
                                __syncwarp();
                                fence_after_poll(world);
                            }
                            __syncthreads();
                            if (tid == 0) {
                                int total = 0;
                                for (int p = 0; p < world; ++p) {
                                    int32_t n = ld_cg_i32(&my_bank->ex_cnt[slot_ex][logit_idx][p]);
                                    for (int j = 0; j < n && total < EXACT_CAP; ++j) {
                                        s_ex_v[total] = ld_cg_f32(&my_bank->ex_val[slot_ex][logit_idx][p][j]);
                                        s_ex_i[total] = ld_cg_i32(&my_bank->ex_idx[slot_ex][logit_idx][p][j]);
                                        total++;
                                    }
                                }
                                for (int a = 1; a < total; ++a) {
                                    float kv = s_ex_v[a]; int32_t ki = s_ex_i[a];
                                    int b = a - 1;
                                    while (b >= 0 && (s_ex_v[b] < kv || (s_ex_v[b] == kv && s_ex_i[b] > ki))) {
                                        s_ex_v[b + 1] = s_ex_v[b]; s_ex_i[b + 1] = s_ex_i[b];
                                        --b;
                                    }
                                    s_ex_v[b + 1] = kv; s_ex_i[b + 1] = ki;
                                }
                                if (!is_topp_stage) {
                                    int32_t pick = ctrl->s_rem_k[par][logit_idx] - 1;
                                    if (pick < 0) pick = 0; if (pick >= total) pick = total - 1;
                                    ctrl->s_pivot[par][logit_idx] = s_ex_v[pick];
                                    ctrl->s_cutoff_idx[par][logit_idx] = vocab_full;
                                } else {
                                    float rem_w = ctrl->s_rem_w[par][logit_idx];
                                    float cw = 0.0f; int pick = total - 1;
                                    for (int j = 0; j < total; ++j) {
                                        cw += expf(s_ex_v[j] - g_tmax);
                                        if (cw >= rem_w) { pick = j; break; }
                                    }
                                    ctrl->s_pivot[par][logit_idx] = s_ex_v[pick];
                                    ctrl->s_cutoff_idx[par][logit_idx] = s_ex_i[pick];
                                }
                                ctrl->s_mode[par][logit_idx] = 0;
                                st_release_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx], bt_ex);
                            }
                        }
                        if (tid == 0) {
                            while (ld_relaxed_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx]) < bt_ex) {}
                            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                        }
                        __syncthreads();
                    }

                    // Apply stage mask to registers tv[]!
                    int mode_apply = ctrl->s_mode[par][logit_idx];
                    if (mode_apply == 4) {
                        const float lo_v = ctrl->s_lo[par][logit_idx];
                        const float hi_v = ctrl->s_hi[par][logit_idx];
                        int my_cnt = 0;
                        if constexpr (MAX_ELEMS == 2) {
                            const int v0 = v_base + tid * 2;
                            if (v0 + 0 < v_end && tv[0] >= lo_v && tv[0] <= hi_v) my_cnt++;
                            if (v0 + 1 < v_end && tv[1] >= lo_v && tv[1] <= hi_v) my_cnt++;
                        } else {
                            #pragma unroll
                            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                                const int v0 = v_base + (c * NTHR + tid) * 4;
                                #pragma unroll
                                for (int k = 0; k < 4; ++k)
                                    if (v0 + k < v_end && tv[c * 4 + k] >= lo_v && tv[c * 4 + k] <= hi_v) my_cnt++;
                            }
                        }
                        float fc = block_reduce_sum<NTHR>(static_cast<float>(my_cnt), s_f);
                        uint32_t bt_t = my_bcast++;
                        if (tid == 0) {
                            ctrl->s_tie_cta_cnt[par][logit_idx][blk] = static_cast<int32_t>(fc);
                            uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
                            if (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) {
                                st_relaxed_gpu_u32(&ctrl->arr_logit[par][logit_idx], 0u);
                                st_release_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx], bt_t);
                            }
                            while (ld_relaxed_gpu_u32(&ctrl->m_bcast_tag[par][logit_idx]) < bt_t) {}
                            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                        }
                        __syncthreads();

                        int32_t my_keep = ctrl->s_tie_keep[par][logit_idx];
                        int32_t prec_cta = 0;
                        for (int b = 0; b < blk; ++b) prec_cta += ctrl->s_tie_cta_cnt[par][logit_idx][b];
                        int32_t cta_budget = my_keep - prec_cta;
                        __shared__ int32_t s_wcnt[16];
                        int w_scan = my_cnt;
                        #pragma unroll
                        for (int off = 1; off < 32; off <<= 1) {
                            int prev = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
                            if (lane >= off) w_scan += prev;
                        }
                        if (lane == 31) s_wcnt[warp] = w_scan;
                        __syncthreads();
                        if (warp == 0) {
                            int ws = (lane < NW) ? s_wcnt[lane] : 0;
                            #pragma unroll
                            for (int off = 1; off < NW; off <<= 1) {
                                int prev = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                                if (lane >= off) ws += prev;
                            }
                            if (lane < NW) s_wcnt[lane] = ws;
                        }
                        __syncthreads();
                        int thr_base = ((warp > 0) ? s_wcnt[warp - 1] : 0) + (w_scan - my_cnt);
                        int seen = 0;
                        auto apply_tie = [&](int vi, float& val) {
                            if (vi < v_end) {
                                if (val < lo_v) val = -INFINITY;
                                else if (val <= hi_v) {
                                    if (thr_base + seen >= cta_budget) val = -INFINITY;
                                    seen++;
                                }
                            }
                        };
                        if constexpr (MAX_ELEMS == 2) {
                            const int v0 = v_base + tid * 2;
                            apply_tie(v0 + 0, tv[0]); apply_tie(v0 + 1, tv[1]);
                        } else {
                            #pragma unroll
                            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                                const int v0 = v_base + (c * NTHR + tid) * 4;
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) apply_tie(v0 + k, tv[c * 4 + k]);
                            }
                        }
                    } else if (mode_apply == 5) {
                        const int32_t cut_bin = ctrl->s_target_bin[par][logit_idx];
                        auto apply_bcut = [&](int vi, float& val) {
                            if (vi < v_end && val > -INFINITY && delta_to_bin_r0(g_tmax - val) > cut_bin) val = -INFINITY;
                        };
                        if constexpr (MAX_ELEMS == 2) {
                            const int v0 = v_base + tid * 2;
                            apply_bcut(v0 + 0, tv[0]); apply_bcut(v0 + 1, tv[1]);
                        } else {
                            #pragma unroll
                            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                                const int v0 = v_base + (c * NTHR + tid) * 4;
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) apply_bcut(v0 + k, tv[c * 4 + k]);
                            }
                        }
                    } else {
                        const float pivot = ctrl->s_pivot[par][logit_idx];
                        const int32_t cut_idx = ctrl->s_cutoff_idx[par][logit_idx];
                        auto apply_piv = [&](int vi, float& val) {
                            if (vi < v_end && (val < pivot || (val == pivot && (vocab_offset + vi) > cut_idx))) val = -INFINITY;
                        };
                        if constexpr (MAX_ELEMS == 2) {
                            const int v0 = v_base + tid * 2;
                            apply_piv(v0 + 0, tv[0]); apply_piv(v0 + 1, tv[1]);
                        } else {
                            #pragma unroll
                            for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                                const int v0 = v_base + (c * NTHR + tid) * 4;
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) apply_piv(v0 + k, tv[c * 4 + k]);
                            }
                        }
                    }
                } // end stage loop
            }
        } // end active_topk || active_topp

        // 1.5c: Post-mask LSE & t_ds refresh (SKIPPED when fast_resolved == true or no mask applied!)
        if (need_lse_refresh) {
            float lsum = 0.0f;
            const int lds = (!is_bonus && ds_next >= vocab_offset && ds_next < vocab_offset + vocab_local)
                            ? static_cast<int>(ds_next - vocab_offset) : -1;
            if (g_tmax > -INFINITY) {
                auto ref_lse = [&](int vi, float val) {
                    if (vi < v_end) {
                        if (val > -INFINITY) lsum += expf(val - g_tmax);
                        if (vi == lds) ctrl->l_tds_ref[par][logit_idx] = val;
                    }
                };
                if constexpr (MAX_ELEMS == 2) {
                    const int v0 = v_base + tid * 2;
                    ref_lse(v0 + 0, tv[0]); ref_lse(v0 + 1, tv[1]);
                } else {
                    #pragma unroll
                    for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                        const int v0 = v_base + (c * NTHR + tid) * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) ref_lse(v0 + k, tv[c * 4 + k]);
                    }
                }
            } else if (lds >= v_base && lds < v_end && tid == 0) {
                ctrl->l_tds_ref[par][logit_idx] = -INFINITY;
            }
            float bsum = block_reduce_sum<NTHR>(lsum, s_f);
            if (tid == 0) ctrl->cta_tsum[par][logit_idx][blk] = bsum;
            __syncthreads();

            const uint32_t step_rf = sub_step++;
            const uint32_t slot_rf = step_rf & 1u;
            const uint32_t tag_rf  = tag_base + step_rf;
            if (warp == 0) {
                int is_last = 0;
                if (lane == 0) {
                    uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->arr_logit[par][logit_idx], 1u);
                    if (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) {
                        is_last = 1;
                        st_relaxed_gpu_u32(&ctrl->arr_logit[par][logit_idx], 0u);
                    }
                }
                is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
                if (is_last) {
                    float r_tsum = (lane < CTAS_PER_LOGIT) ? ctrl->cta_tsum[par][logit_idx][lane] : 0.0f;
                    #pragma unroll
                    for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) r_tsum += __shfl_xor_sync(0xFFFFFFFFu, r_tsum, off);
                    float r_tds = (lds >= 0) ? ctrl->l_tds_ref[par][logit_idx] : 0.0f;
                    const size_t idx_srw_rf = (static_cast<size_t>(slot_rf) * MAX_LOGITS + logit_idx) * MAX_WORLD + rank;
                    if (multicast_ptr != 0ull) {
                        if (lane == 0) {
                            multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, t_sum) + idx_srw_rf * 4, r_tsum);
                            multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, t_ds)  + idx_srw_rf * 4, r_tds);
                        }
                    } else if (lane < world) {
                        RSV3Bank* pb = &reinterpret_cast<RSV3Mailbox*>(peers[lane])->banks[par];
                        pb->t_sum[slot_rf][logit_idx][rank] = r_tsum;
                        pb->t_ds[slot_rf][logit_idx][rank]  = r_tds;
                    }
                    __syncwarp();
                    const size_t f_off = bank_base_off + offsetof(RSV3Bank, flag_logit) + idx_srw_rf * 4;
                    publish_flag_u32(tag_rf, multicast_ptr, f_off, peers, world, lane);
                    if (lane < world) wait_flag_sys_u32(&my_bank->flag_logit[slot_rf][logit_idx][lane], tag_rf, world);
                    __syncwarp();
                    fence_after_poll(world);
                    __syncwarp();
                    float gsm = (lane < world) ? ld_cg_f32(&my_bank->t_sum[slot_rf][logit_idx][lane]) : 0.0f;
                    #pragma unroll
                    for (int off = 4; off > 0; off >>= 1) gsm += __shfl_xor_sync(0xFFFFFFFFu, gsm, off);
                    if (lane == 0) {
                        ctrl->g_tlse[par][logit_idx] = (g_tmax > -INFINITY && gsm > 0.0f) ? (g_tmax + logf(gsm)) : -INFINITY;
                        if (!is_bonus && ds_next >= 0) {
                            int owner = static_cast<int>(ds_next / vocab_local);
                            ctrl->g_tds[par][logit_idx] = ld_cg_f32(&my_bank->t_ds[slot_rf][logit_idx][owner]);
                        }
                    }
                }
            }
        }
        (void)fast_resolved;
    } // end HAS_MASK

    // ========================================================================
    // Phase 1 -> Phase 1.8 Per-Request Barrier (ALL CTAs of logit_idx -> req_p1_done!)
    //   Replaces grid.sync() #2 and #3 with 1 tiny per-request atomic!
    // ========================================================================
    __syncthreads();
    if (tid == 0) {
        const uint32_t expected_p1 = static_cast<uint32_t>(num_l * CTAS_PER_LOGIT);
        uint32_t p1 = atom_add_acq_rel_gpu_u32(&ctrl->req_p1_done[par][my_req], 1u);
        if (p1 == expected_p1 - 1u) {
            if constexpr (USE_BLOCK) {
                float log_p = 0.0f;
                for (int i = 0; i < num_draft; ++i) {
                    int li = req_start + i;
                    int64_t ds = ctrl->draft_sampled[par][li + 1];
                    if (ds >= 0) {
                        float t_val = ctrl->g_tds[par][li];
                        float t_lp  = (t_val > -INFINITY) ? (t_val - ctrl->g_tlse[par][li]) : -INFINITY;
                        float d_lp  = 0.0f;
                        if constexpr (HAS_DRAFT) d_lp = ctrl->g_dds[par][li] - ctrl->g_dlse[par][li];
                        log_p = fminf(log_p + (t_lp - d_lp), 0.0f);
                    }
                    ctrl->cum_lp[par][li] = log_p;
                }
                if constexpr (HAS_DRAFT) {
                    st_release_gpu_u32(&ctrl->req_stage[par][my_req], 1u); // P2_READY!
                } else {
                    // USE_BLOCK && !HAS_DRAFT: compute acceptance right here, skip Phase 2!
                    const int64_t seed = seed_ptr[req_state_idx];
                    int accepted_length = 0;
                    bool verifying = true;
                    for (int i = 0; i < num_draft; ++i) {
                        int li = req_start + i;
                        int64_t ds_raw = ctrl->draft_sampled[par][li + 1];
                        verifying = verifying && (ds_raw >= 0);
                        if (verifying) {
                            float u = triton_philox_rand32(spec_step_seed(seed, i), ctrl->pos[par][li], false);
                            float pref_ratio = expf(ctrl->cum_lp[par][li]);
                            int64_t next_ds = (i < num_draft - 1) ? ctrl->draft_sampled[par][li + 2] : -1ll;
                            float h;
                            if (next_ds >= 0) {
                                float nt = ctrl->g_tds[par][li + 1];
                                float p_next = (nt > -INFINITY) ? expf(nt - ctrl->g_tlse[par][li + 1]) : 0.0f;
                                float rm = pref_ratio * (1.0f - p_next) + fmaxf(pref_ratio * p_next - 1.0f, 0.0f);
                                float denom = rm + 1.0f - pref_ratio;
                                h = (denom > 0.0f) ? (rm / denom) : 1.0f;
                            } else {
                                h = pref_ratio;
                            }
                            if (u <= h) accepted_length = i + 1;
                            sampled_out[static_cast<int64_t>(my_req) * sampled_stride + i] = ds_raw;
                        }
                    }
                    ctrl->accepted_len[par][my_req] = accepted_length;
                    ctrl->rej_tlse[par][my_req] = (accepted_length < num_draft) ? ctrl->g_tlse[par][req_start + accepted_length] : 0.0f;
                    ctrl->rej_dlse[par][my_req] = 0.0f;
                    st_release_gpu_u32(&ctrl->req_stage[par][my_req], 3u); // P3_READY!
                }
            } else {
                // Strict rejection: compute acceptance right here, skip Phase 2!
                const int64_t seed = seed_ptr[req_state_idx];
                int accepted_length = 0;
                float tlse_r = 0.0f, dlse_r = 0.0f;
                bool verifying = true;
                for (int i = 0; i < num_draft; ++i) {
                    int li = req_start + i;
                    int64_t ds_raw = ctrl->draft_sampled[par][li + 1];
                    verifying = verifying && (ds_raw >= 0);
                    if (verifying) {
                        float u = triton_philox_rand32(seed, ctrl->pos[par][li], false);
                        float tlse = ctrl->g_tlse[par][li];
                        float tv_ds = ctrl->g_tds[par][li];
                        float t_lp = (tv_ds > -INFINITY) ? (tv_ds - tlse) : -INFINITY;
                        float dlse = 0.0f, d_lp = 0.0f;
                        if constexpr (HAS_DRAFT) {
                            dlse = ctrl->g_dlse[par][li];
                            d_lp = ctrl->g_dds[par][li] - dlse;
                        }
                        tlse_r = tlse; dlse_r = dlse;
                        bool acc = (t_lp > logf(u) + d_lp);
                        verifying = acc;
                        if (acc) accepted_length++;
                        sampled_out[static_cast<int64_t>(my_req) * sampled_stride + i] = ds_raw;
                    }
                }
                ctrl->accepted_len[par][my_req] = accepted_length;
                ctrl->rej_tlse[par][my_req] = tlse_r;
                ctrl->rej_dlse[par][my_req] = dlse_r;
                st_release_gpu_u32(&ctrl->req_stage[par][my_req], 3u); // P3_READY!
            }
        }
        while (ld_relaxed_gpu_u32(&ctrl->req_stage[par][my_req]) == 0u) {}
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();

    // ========================================================================
    // Phase 2 (USE_BLOCK && HAS_DRAFT): Residual Mass + Exchange #2 + Acceptance
    //   ZERO grid.sync(), ZERO stack array (r_rm in SMEM!)
    // ========================================================================
    if constexpr (USE_BLOCK && HAS_DRAFT) {
        if (local_pos > 0 && !is_bonus && ds_next >= 0) {
            const float t_lse = ctrl->g_tlse[par][logit_idx];
            const float d_lse = ctrl->g_dlse[par][logit_idx];
            const float p_pref = expf(ctrl->cum_lp[par][logit_idx - 1]);
            float lpart = 0.0f;
            if constexpr (MAX_ELEMS == 2) {
                const int v0 = v_base + tid * 2;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    if (v0 + k < v_end && tv[k] > -INFINITY) {
                        lpart += fmaxf(p_pref * expf(tv[k] - t_lse) - expf(dv[k] - d_lse), 0.0f);
                    }
                }
            } else {
                #pragma unroll
                for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                    const int v0 = v_base + (c * NTHR + tid) * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (v0 + k < v_end && tv[c * 4 + k] > -INFINITY) {
                            lpart += fmaxf(p_pref * expf(tv[c * 4 + k] - t_lse) - expf(dv[c * 4 + k] - d_lse), 0.0f);
                        }
                    }
                }
            }
            float bpart = block_reduce_sum<NTHR>(lpart, s_f);
            if (tid == 0) ctrl->cta_rm[par][logit_idx][blk] = bpart;
        }
        __syncthreads();

        __shared__ int s_is_last_p2;
        if (tid == 0) {
            const uint32_t expected_p2 = static_cast<uint32_t>(num_l * CTAS_PER_LOGIT);
            uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->req_p2_arr[par][my_req], 1u);
            s_is_last_p2 = (prev == expected_p2 - 1u) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last_p2) {
            __shared__ float s_rm_local[MAX_LOGITS];
            __shared__ float s_rm_g[MAX_LOGITS];
            // Parallel reduce across all num_draft - 1 steps (1 warp per step!)
            for (int st = warp; st < num_draft - 1; st += NW) {
                int li = req_start + st + 1;
                float v = 0.0f;
                if (ctrl->draft_sampled[par][li + 1] >= 0) {
                    v = (lane < CTAS_PER_LOGIT) ? ctrl->cta_rm[par][li][lane] : 0.0f;
                    #pragma unroll
                    for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                }
                if (lane == 0) s_rm_local[st] = v;
            }
            __syncthreads();

            if (warp == 0) {
                if (num_draft > 1) {
                    // Use epoch-only tag (NEVER tag_seq!): different logit_idx CTAs can finish
                    // Phase 1.5 with different tag_seq counts, and any logit_idx CTA may win req_p2_arr!
                    const uint32_t tag_rm = ep + 1u;
                    const size_t rm_base = (static_cast<size_t>(my_req) * MAX_WORLD + rank) * MAX_LOGITS;
                    if (multicast_ptr != 0ull) {
                        if (lane < num_draft - 1) {
                            multimem_st_relaxed_sys_f32(multicast_ptr + bank_base_off + offsetof(RSV3Bank, rm_local) + (rm_base + lane) * 4, s_rm_local[lane]);
                        }
                    } else if (lane < world) {
                        RSV3Bank* pb = &reinterpret_cast<RSV3Mailbox*>(peers[lane])->banks[par];
                        for (int i = 0; i < num_draft - 1; ++i) pb->rm_local[my_req][rank][i] = s_rm_local[i];
                    }
                    __syncwarp();
                    const size_t f_off = bank_base_off + offsetof(RSV3Bank, flag_req)
                                       + (static_cast<size_t>(my_req) * MAX_WORLD + rank) * 4;
                    publish_flag_u32(tag_rm, multicast_ptr, f_off, peers, world, lane);
                    if (lane < world) wait_flag_sys_u32(&my_bank->flag_req[my_req][lane], tag_rm, world);
                    __syncwarp();
                    fence_after_poll(world);
                    __syncwarp();
                    if (lane < num_draft - 1) {
                        float tot = 0.0f;
                        for (int p = 0; p < world; ++p) tot += ld_cg_f32(&my_bank->rm_local[my_req][p][lane]);
                        s_rm_g[lane] = tot;
                    }
                    __syncwarp();
                }

                if (lane == 0) {
                    const int64_t seed = seed_ptr[req_state_idx];
                    int accepted_length = 0;
                    bool verifying = true;
                    for (int i = 0; i < num_draft; ++i) {
                        int li = req_start + i;
                        int64_t ds_raw = ctrl->draft_sampled[par][li + 1];
                        verifying = verifying && (ds_raw >= 0);
                        if (verifying) {
                            float u = triton_philox_rand32(spec_step_seed(seed, i), ctrl->pos[par][li], false);
                            float pref_ratio = expf(ctrl->cum_lp[par][li]);
                            int64_t next_ds = (i < num_draft - 1) ? ctrl->draft_sampled[par][li + 2] : -1ll;
                            float h;
                            if (next_ds >= 0) {
                                float rm = s_rm_g[i];
                                float denom = rm + 1.0f - pref_ratio;
                                h = (denom > 0.0f) ? (rm / denom) : 1.0f;
                            } else {
                                h = pref_ratio;
                            }
                            if (u <= h) accepted_length = i + 1;
                            sampled_out[static_cast<int64_t>(my_req) * sampled_stride + i] = ds_raw;
                        }
                    }
                    ctrl->accepted_len[par][my_req] = accepted_length;
                    if (accepted_length < num_draft) {
                        int rli = req_start + accepted_length;
                        ctrl->rej_tlse[par][my_req] = ctrl->g_tlse[par][rli];
                        ctrl->rej_dlse[par][my_req] = ctrl->g_dlse[par][rli];
                    } else {
                        ctrl->rej_tlse[par][my_req] = 0.0f;
                        ctrl->rej_dlse[par][my_req] = 0.0f;
                    }
                    st_release_gpu_u32(&ctrl->req_stage[par][my_req], 3u); // P3_READY!
                }
            }
        }
        if (tid == 0) {
            while (ld_relaxed_gpu_u32(&ctrl->req_stage[par][my_req]) < 3u) {}
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
        __syncthreads();
    }

    // ========================================================================
    // Phase 3: Resample Gumbel-Max + 1-Word 64-bit Exchange #3 + Finalize
    //   - HAS_MASK=false: ALL (num_l * CTAS_PER_LOGIT) CTAs participate (<=1 elem/thr!)
    //   - HAS_MASK=true:  masked registers of res_logit CTAs (skips 99.9% -INF!)
    // ========================================================================
    const int acc_len = ctrl->accepted_len[par][my_req];
    const int res_li  = req_start + acc_len;
    const bool res_is_bonus = (acc_len == num_draft);
    const int64_t seed = seed_ptr[req_state_idx];
    const int64_t p_val = ctrl->pos[par][res_li];
    const uint32_t h_pref = murmur3_prefix(seed, p_val);
    const float tlse = ctrl->rej_tlse[par][my_req];
    const float dlse = ctrl->rej_dlse[par][my_req];
    const float log_p_tau = (USE_BLOCK && acc_len > 0) ? ctrl->cum_lp[par][res_li - 1] : 0.0f;
    const int64_t rej_draft = res_is_bonus ? 0ll : ctrl->draft_sampled[par][res_li + 1];
    const bool valid_rej_draft = (rej_draft >= 0);

    if constexpr (!HAS_MASK) {
        // ALL CTAs of my_req collaborate on the single row `res_li` (100% L2-hot, <=1 elem/thr!)
        const int p3_ctas = num_l * CTAS_PER_LOGIT;
        const int r_cta   = local_pos * CTAS_PER_LOGIT + blk;
        const TLogit* rt_row = target_logits + static_cast<int64_t>(res_li) * target_stride;
        const DLogit* rd_row = nullptr;
        if constexpr (HAS_DRAFT) {
            if (!res_is_bonus && valid_rej_draft) {
                const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
                rd_row = draft_logits + drow * draft_s0 + static_cast<int64_t>(acc_len) * draft_s1 + draft_offset;
            }
        }

        uint64_t lkey = 0ull;
        const int stride_p3 = p3_ctas * NTHR;
        for (int vi = r_cta * NTHR + tid; vi < vocab_local; vi += stride_p3) {
            float r_val = load_scalar_f32(rt_row, vi);
            if (t_inv != 1.0f) r_val *= t_inv;
            if (r_val > -INFINITY) {
                if (!res_is_bonus && valid_rej_draft) {
                    if constexpr (HAS_DRAFT) {
                        float d_val = load_scalar_f32(rd_row, vi);
                        if (inv_t != 1.0f) d_val *= inv_t;
                        float tlp = r_val - tlse + log_p_tau;
                        float dlp = d_val - dlse;
                        float ratio = expf(dlp - tlp);
                        r_val = (ratio < 1.0f) ? (tlp + log1p_neg_stable(ratio)) : -INFINITY;
                    } else {
                        if (static_cast<int64_t>(vocab_offset + vi) == rej_draft) r_val = -INFINITY;
                    }
                }
                if (r_val > -INFINITY) {
                    r_val += gumbel_noise_from_prefix(h_pref, static_cast<uint32_t>(vocab_offset + vi));
                }
            }
            uint64_t ck = make_cand_key56(r_val, vocab_offset + vi);
            if (ck > lkey) lkey = ck;
        }

        uint64_t bkey = block_reduce_max_u64<NTHR>(lkey, s_u64);
        if (tid == 0) ctrl->cta_rkey[par][my_req][r_cta] = bkey;
        __syncthreads();

        __shared__ int s_is_last_p3;
        if (tid == 0) {
            uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->req_p3_arr[par][my_req], 1u);
            s_is_last_p3 = (prev == static_cast<uint32_t>(p3_ctas - 1)) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last_p3) {
            // Reduce p3_ctas (<= 128) across CTA -> warp 0
            uint64_t wk = (tid < p3_ctas) ? ctrl->cta_rkey[par][my_req][tid] : 0ull;
            uint64_t rk = block_reduce_max_u64<NTHR>(wk, s_u64);
            if (warp == 0) {
                uint64_t pub = (rk << TAG_BITS) | static_cast<uint64_t>(tag8);
                const size_t off_b = bank_base_off + offsetof(RSV3Bank, res_rec)
                                   + (static_cast<size_t>(my_req) * MAX_WORLD + rank) * sizeof(uint64_t);
                publish_u64_single_word(pub, multicast_ptr, off_b, peers, rank, world, lane);
                __syncwarp();
                uint64_t pk = 0ull;
                if (lane < world) {
                    const uint64_t* sp = &my_bank->res_rec[my_req][lane];
                    uint64_t v = (world > 1) ? ld_relaxed_sys_u64(sp) : ld_relaxed_gpu_u64(sp);
                    while ((static_cast<uint32_t>(v) & TAG_MASK) != tag8) {
                        v = (world > 1) ? ld_relaxed_sys_u64(sp) : ld_relaxed_gpu_u64(sp);
                    }
                    pk = v >> TAG_BITS;
                }
                __syncwarp();
                if (lane == 0) fence_after_poll(world);
                __syncwarp();
                #pragma unroll
                for (int off = 1; off < MAX_WORLD; off <<= 1) {
                    if (off < world) {
                        uint64_t ok = shfl_xor_u64(pk, off);
                        if (ok > pk) pk = ok;
                    }
                }
                if (lane == 0) {
                    sampled_out[static_cast<int64_t>(my_req) * sampled_stride + acc_len] =
                        static_cast<int64_t>(cand_key56_to_tok(pk));
                    int32_t ns = acc_len + 1;
                    int32_t nr = num_l - ns;
                    if (seq_lens_ptr != nullptr && prefill_len_ptr != nullptr) {
                        int64_t r_st = ld_idx(idx_mapping, my_req, idx_i64);
                        if (seq_lens_ptr[my_req] < prefill_len_ptr[r_st]) { ns = 0; nr = 0; }
                    }
                    num_sampled_out[my_req] = ns;
                    if (num_rejected_out != nullptr) num_rejected_out[my_req] = nr;
                    maybe_write_ndv(my_req, req_state_idx, num_l, draft_tokens_prev, dt_prev_stride,
                                    num_spec_steps, num_drafted_out, num_verified_out);
                }
            }
        }
    } else {
        // HAS_MASK == true: resample from masked tv[] registers of the CTAS_PER_LOGIT CTAs of res_li!
        if (logit_idx == res_li) {
            uint64_t lkey = 0ull;
            auto eval_res = [&](int vi, float r_val, float d_val) {
                if (vi < v_end) {
                    if (r_val > -INFINITY) {
                        if (!res_is_bonus && valid_rej_draft) {
                            if constexpr (HAS_DRAFT) {
                                float tlp = r_val - tlse + log_p_tau;
                                float dlp = d_val - dlse;
                                float ratio = expf(dlp - tlp);
                                r_val = (ratio < 1.0f) ? (tlp + log1p_neg_stable(ratio)) : -INFINITY;
                            } else {
                                if (static_cast<int64_t>(vocab_offset + vi) == rej_draft) r_val = -INFINITY;
                            }
                        }
                        if (r_val > -INFINITY) {
                            r_val += gumbel_noise_from_prefix(h_pref, static_cast<uint32_t>(vocab_offset + vi));
                        }
                    }
                    uint64_t ck = make_cand_key56(r_val, vocab_offset + vi);
                    if (ck > lkey) lkey = ck;
                }
            };
            if constexpr (MAX_ELEMS == 2) {
                const int v0 = v_base + tid * 2;
                eval_res(v0 + 0, tv[0], HAS_DRAFT ? dv[0] : 0.0f);
                eval_res(v0 + 1, tv[1], HAS_DRAFT ? dv[1] : 0.0f);
            } else {
                #pragma unroll
                for (int c = 0; c < MAX_ELEMS / 4; ++c) {
                    const int v0 = v_base + (c * NTHR + tid) * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        eval_res(v0 + k, tv[c * 4 + k], HAS_DRAFT ? dv[c * 4 + k] : 0.0f);
                }
            }
            uint64_t bkey = block_reduce_max_u64<NTHR>(lkey, s_u64);
            if (tid == 0) ctrl->cta_rkey[par][my_req][blk] = bkey;
            __syncthreads();

            if (warp == 0) {
                int is_last = 0;
                if (lane == 0) {
                    uint32_t prev = atom_add_acq_rel_gpu_u32(&ctrl->req_p3_arr[par][my_req], 1u);
                    if (prev == static_cast<uint32_t>(CTAS_PER_LOGIT - 1)) is_last = 1;
                }
                is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
                if (is_last) {
                    uint64_t rk = (lane < CTAS_PER_LOGIT) ? ctrl->cta_rkey[par][my_req][lane] : 0ull;
                    #pragma unroll
                    for (int off = CTAS_PER_LOGIT >> 1; off > 0; off >>= 1) {
                        uint64_t ok = shfl_xor_u64(rk, off);
                        if (ok > rk) rk = ok;
                    }
                    uint64_t pub = (rk << TAG_BITS) | static_cast<uint64_t>(tag8);
                    const size_t off_b = bank_base_off + offsetof(RSV3Bank, res_rec)
                                       + (static_cast<size_t>(my_req) * MAX_WORLD + rank) * sizeof(uint64_t);
                    publish_u64_single_word(pub, multicast_ptr, off_b, peers, rank, world, lane);
                    __syncwarp();
                    uint64_t pk = 0ull;
                    if (lane < world) {
                        const uint64_t* sp = &my_bank->res_rec[my_req][lane];
                        uint64_t v = (world > 1) ? ld_relaxed_sys_u64(sp) : ld_relaxed_gpu_u64(sp);
                        while ((static_cast<uint32_t>(v) & TAG_MASK) != tag8) {
                            v = (world > 1) ? ld_relaxed_sys_u64(sp) : ld_relaxed_gpu_u64(sp);
                        }
                        pk = v >> TAG_BITS;
                    }
                    __syncwarp();
                    if (lane == 0) fence_after_poll(world);
                    __syncwarp();
                    #pragma unroll
                    for (int off = 1; off < MAX_WORLD; off <<= 1) {
                        if (off < world) {
                            uint64_t ok = shfl_xor_u64(pk, off);
                            if (ok > pk) pk = ok;
                        }
                    }
                    if (lane == 0) {
                        sampled_out[static_cast<int64_t>(my_req) * sampled_stride + acc_len] =
                            static_cast<int64_t>(cand_key56_to_tok(pk));
                        int32_t ns = acc_len + 1;
                        int32_t nr = num_l - ns;
                        if (seq_lens_ptr != nullptr && prefill_len_ptr != nullptr) {
                            int64_t r_st = ld_idx(idx_mapping, my_req, idx_i64);
                            if (seq_lens_ptr[my_req] < prefill_len_ptr[r_st]) { ns = 0; nr = 0; }
                        }
                        num_sampled_out[my_req] = ns;
                        if (num_rejected_out != nullptr) num_rejected_out[my_req] = nr;
                        maybe_write_ndv(my_req, req_state_idx, num_l, draft_tokens_prev, dt_prev_stride,
                                        num_spec_steps, num_drafted_out, num_verified_out);
                    }
                }
            }
        }
    }

    // Global completion counter -> increment GPU-side epoch safely without grid.sync()!
    __syncthreads();
    if (tid == 0) {
        const uint32_t total_ctas = static_cast<uint32_t>(num_logits * CTAS_PER_LOGIT);
        uint32_t d = atom_add_acq_rel_gpu_u32(&ctrl->done_ctas[par], 1u);
        if (d == total_ctas - 1u) {
            st_relaxed_gpu_u32(&ctrl->done_ctas[par], 0u);
            if (host_epoch < 0) st_relaxed_gpu_u32(&ctrl->epoch, ep + 1u);
        }
    }
}

template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK, bool HAS_MASK, int CTAS_PER_LOGIT, int MAX_ELEMS, int NTHR>
static void launch_v3(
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
    const int64_t* dt_prev_ptr, int64_t dt_prev_stride, int num_spec_steps,
    int64_t* nd_ptr, int64_t* nv_ptr,
    int64_t* samp_ptr, int64_t samp_stride, int32_t* nsamp_ptr, int32_t* nrej_ptr,
    RSV3Control* ctrl_ptr, const int64_t* peers_ptr, uint64_t multicast_ptr,
    int rank, int world, int vocab_local, int vocab_offset, int vocab_full,
    int num_reqs, int num_logits, bool scale_target_temp,
    bool do_min_p, bool do_top_k, bool do_top_p, int64_t host_epoch,
    cudaStream_t stream
) {
    dim3 grid(num_logits, CTAS_PER_LOGIT, 1);
    dim3 block(NTHR, 1, 1);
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
        (void*)&dt_prev_ptr, (void*)&dt_prev_stride, (void*)&num_spec_steps,
        (void*)&nd_ptr, (void*)&nv_ptr,
        (void*)&samp_ptr, (void*)&samp_stride, (void*)&nsamp_ptr, (void*)&nrej_ptr,
        (void*)&ctrl_ptr, (void*)&peers_ptr, (void*)&multicast_ptr,
        (void*)&rank, (void*)&world, (void*)&vocab_local, (void*)&vocab_offset, (void*)&vocab_full,
        (void*)&num_reqs, (void*)&num_logits, (void*)&scale_target_temp,
        (void*)&do_min_p, (void*)&do_top_k, (void*)&do_top_p, (void*)&host_epoch
    };
    // Cooperative launch guarantees simultaneous residency of all CTAs (prevents deadlock on arrival spins)
    // while avoiding all grid.sync() overhead inside the kernel!
    cudaError_t err = cudaLaunchCooperativeKernel(
        (const void*)rs_sharded_v3_kernel<TLogit, DLogit, HAS_DRAFT, USE_BLOCK, HAS_MASK, CTAS_PER_LOGIT, MAX_ELEMS, NTHR>,
        grid, block, args, 0, stream
    );
    TORCH_CHECK(err == cudaSuccess, "hopper_sharded_rs_v3 launch failed: ", cudaGetErrorString(err));
}

}  // namespace rs_v3

int64_t sharded_rs_v3_mailbox_bytes() {
    return static_cast<int64_t>(sizeof(rs_v3::RSV3Mailbox));
}

int64_t sharded_rs_v3_control_bytes() {
    return static_cast<int64_t>(sizeof(rs_v3::RSV3Control));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hopper_sharded_rs_v3(
    torch::Tensor target_logits,
    c10::optional<torch::Tensor> draft_logits,
    c10::optional<torch::Tensor> draft_row_map,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> positions_in,
    c10::optional<torch::Tensor> logits_indices,
    c10::optional<torch::Tensor> prefill_len,
    c10::optional<torch::Tensor> seq_lens,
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
    c10::optional<torch::Tensor> draft_tokens_prev,
    c10::optional<torch::Tensor> num_drafted_out,
    c10::optional<torch::Tensor> num_verified_out,
    torch::Tensor control_u8,
    torch::Tensor peers,
    int64_t multicast_ptr,
    int rank, int world,
    int num_spec_steps,
    int vocab_local, int vocab_offset, int vocab_full,
    bool use_block_verification,
    bool scale_target_temp,
    bool do_min_p, bool do_top_k, bool do_top_p,
    int64_t host_epoch,
    int64_t stream_ptr
) {
    const c10::cuda::CUDAGuard dg(target_logits.device());
    const int num_reqs = static_cast<int>(cu_num_logits.size(0) - 1);
    const int num_logits = static_cast<int>(target_logits.size(0));
    TORCH_CHECK(num_reqs > 0 && num_reqs <= rs_v3::MAX_REQS, "rs_v3: num_reqs out of range: ", num_reqs);
    TORCH_CHECK(num_logits > 0 && num_logits <= rs_v3::MAX_LOGITS, "rs_v3: num_logits out of range: ", num_logits);
    TORCH_CHECK(vocab_local > 0 && vocab_local <= 32768, "rs_v3: vocab_local out of range: ", vocab_local);
    TORCH_CHECK(control_u8.numel() >= static_cast<int64_t>(sizeof(rs_v3::RSV3Control)), "rs_v3: control_u8 too small");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(control_u8.data_ptr()) % 128 == 0, "rs_v3: control_u8 must be 128B aligned");

    auto opts_i64 = target_logits.options().dtype(torch::kInt64);
    auto opts_i32 = target_logits.options().dtype(torch::kInt32);
    auto sampled      = torch::empty({num_reqs, num_spec_steps + 1}, opts_i64);
    auto num_sampled  = torch::empty({num_reqs}, opts_i32);
    auto num_rejected = torch::empty({num_reqs}, opts_i32);

    cudaStream_t stream = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                     : c10::cuda::getCurrentCUDAStream(target_logits.get_device()).stream();
    const bool has_draft = draft_logits.has_value();
    const bool has_mask  = (do_min_p || do_top_k || do_top_p);
    const bool t_f32     = (target_logits.scalar_type() == torch::kFloat32);
    const bool d_f32     = has_draft ? (draft_logits->scalar_type() == torch::kFloat32) : false;

    const void* drm_ptr = draft_row_map.has_value() ? draft_row_map->data_ptr() : nullptr;
    const bool rm_i64   = draft_row_map.has_value() && draft_row_map->scalar_type() == torch::kInt64;
    const int64_t d_s0  = has_draft ? draft_logits->stride(0) : 0;
    const int64_t d_s1  = has_draft ? draft_logits->stride(1) : 0;
    const int64_t d_off = (has_draft && draft_logits->size(-1) >= vocab_offset + vocab_local) ? vocab_offset : 0;

    const int32_t* ids_p     = input_ids.has_value() ? reinterpret_cast<const int32_t*>(input_ids->data_ptr()) : nullptr;
    const int64_t* pos_all_p = positions_in.has_value() ? reinterpret_cast<const int64_t*>(positions_in->data_ptr()) : nullptr;
    const void* lidx_p       = logits_indices.has_value() ? logits_indices->data_ptr() : nullptr;
    const bool lidx_i64      = logits_indices.has_value() && (logits_indices->scalar_type() == torch::kInt64);
    const int32_t* pfl_p     = prefill_len.has_value() ? reinterpret_cast<const int32_t*>(prefill_len->data_ptr()) : nullptr;
    const int32_t* seql_p    = seq_lens.has_value() ? reinterpret_cast<const int32_t*>(seq_lens->data_ptr()) : nullptr;

    const void* ds_p    = draft_sampled_in.has_value() ? draft_sampled_in->data_ptr() : nullptr;
    const bool ds_i64   = draft_sampled_in.has_value() && draft_sampled_in->scalar_type() == torch::kInt64;
    const int64_t* pin_p = pos_in.has_value() ? reinterpret_cast<const int64_t*>(pos_in->data_ptr()) : nullptr;

    const int32_t* cu_p  = reinterpret_cast<const int32_t*>(cu_num_logits.data_ptr());
    const void* idx_p    = idx_mapping.data_ptr();
    const bool idx_i64   = (idx_mapping.scalar_type() == torch::kInt64);
    const void* eidx_p   = expanded_idx_mapping.data_ptr();
    const bool eidx_i64  = (expanded_idx_mapping.scalar_type() == torch::kInt64);
    const int32_t* elp_p = reinterpret_cast<const int32_t*>(expanded_local_pos.data_ptr());
    const float* temp_p  = reinterpret_cast<const float*>(temperature.data_ptr());
    const int64_t* seed_p = reinterpret_cast<const int64_t*>(seed.data_ptr());
    const float* minp_p  = min_p.has_value() ? reinterpret_cast<const float*>(min_p->data_ptr()) : nullptr;
    const int32_t* topk_p = top_k.has_value() ? reinterpret_cast<const int32_t*>(top_k->data_ptr()) : nullptr;
    const float* topp_p  = top_p.has_value() ? reinterpret_cast<const float*>(top_p->data_ptr()) : nullptr;

    const int64_t* dtp_p = draft_tokens_prev.has_value() ? reinterpret_cast<const int64_t*>(draft_tokens_prev->data_ptr()) : nullptr;
    const int64_t dtp_s0 = draft_tokens_prev.has_value() ? draft_tokens_prev->stride(0) : 0;
    int64_t* nd_p        = num_drafted_out.has_value() ? reinterpret_cast<int64_t*>(num_drafted_out->data_ptr()) : nullptr;
    int64_t* nv_p        = num_verified_out.has_value() ? reinterpret_cast<int64_t*>(num_verified_out->data_ptr()) : nullptr;

    auto* ctrl_p = reinterpret_cast<rs_v3::RSV3Control*>(control_u8.data_ptr());
    const int64_t* peers_p = reinterpret_cast<const int64_t*>(peers.data_ptr());

    #define LAUNCH_CFG(TL, DL, HD, UB, HM, CPL, ME, NT) \
        rs_v3::launch_v3<TL, DL, HD, UB, HM, CPL, ME, NT>( \
            reinterpret_cast<const TL*>(target_logits.data_ptr()), target_logits.stride(0), \
            HD ? reinterpret_cast<const DL*>(draft_logits->data_ptr()) : nullptr, d_s0, d_s1, d_off, \
            drm_ptr, rm_i64, ids_p, pos_all_p, lidx_p, lidx_i64, pfl_p, seql_p, ds_p, ds_i64, pin_p, \
            cu_p, idx_p, idx_i64, eidx_p, eidx_i64, elp_p, temp_p, seed_p, minp_p, topk_p, topp_p, \
            dtp_p, dtp_s0, num_spec_steps, nd_p, nv_p, \
            reinterpret_cast<int64_t*>(sampled.data_ptr()), sampled.stride(0), \
            reinterpret_cast<int32_t*>(num_sampled.data_ptr()), reinterpret_cast<int32_t*>(num_rejected.data_ptr()), \
            ctrl_p, peers_p, static_cast<uint64_t>(multicast_ptr), \
            rank, world, vocab_local, vocab_offset, vocab_full, \
            num_reqs, num_logits, scale_target_temp, do_min_p, do_top_k, do_top_p, host_epoch, stream)

    #define DISPATCH_C(TL, DL, HD, UB, HM) do { \
        if (num_logits <= 8) { \
            if constexpr (HM) { \
                /* 256 threads gets 255 regs/thr -> 0 spills across ALL HAS_MASK=true paths! */ \
                if (vocab_local <= 16384) { \
                    LAUNCH_CFG(TL, DL, HD, UB, HM, 16, 4, 256); \
                } else { \
                    LAUNCH_CFG(TL, DL, HD, UB, HM, 16, 8, 256); \
                } \
            } else { \
                if (vocab_local <= 16384) { \
                    LAUNCH_CFG(TL, DL, HD, UB, HM, 16, 2, 512); \
                } else { \
                    LAUNCH_CFG(TL, DL, HD, UB, HM, 16, 4, 512); \
                } \
            } \
        } else { \
            if (vocab_local <= 16384) { \
                if constexpr (HM) { \
                    LAUNCH_CFG(TL, DL, HD, UB, HM, 8, 8, 256); \
                } else { \
                    LAUNCH_CFG(TL, DL, HD, UB, HM, 8, 4, 512); \
                } \
            } else if constexpr (HM) { \
                /* 256 threads gets 255 regs/thr for HAS_MASK=true, MAX_ELEMS=16 -> 0 spills! */ \
                LAUNCH_CFG(TL, DL, HD, UB, HM, 8, 16, 256); \
            } else { \
                LAUNCH_CFG(TL, DL, HD, UB, HM, 8, 8, 512); \
            } \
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

    if (!t_f32 && has_draft && !d_f32) {
        DISPATCH_UB(uint16_t, uint16_t, true);
    } else if (t_f32 && has_draft && !d_f32) {
        DISPATCH_UB(float, uint16_t, true);
    } else if (!t_f32 && !has_draft) {
        DISPATCH_UB(uint16_t, uint16_t, false);
    } else {
        TORCH_CHECK(false, "hopper_sharded_rs_v3: unsupported dtype combo");
    }

    #undef DISPATCH_UB
    #undef DISPATCH_HM
    #undef DISPATCH_C
    #undef LAUNCH_CFG
    return {sampled, num_sampled, num_rejected};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sharded_rs_v3", &hopper_sharded_rs_v3, "Zero-grid.sync() Persistent SM90a Vocab-Sharded Rejection Sampler V3");
    m.def("mailbox_bytes", &sharded_rs_v3_mailbox_bytes, "Symmetric memory mailbox bytes");
    m.def("control_bytes", &sharded_rs_v3_control_bytes, "Local 128B-aligned control buffer bytes");
}

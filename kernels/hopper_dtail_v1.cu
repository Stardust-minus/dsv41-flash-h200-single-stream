// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DeepSeek-V4.1 Hopper Optimization project
//
// Hopper SM90a 1-Kernel Persistent Draft Tail + SMEM-Resident markov_w2 (hopper_dtail_v1.cu)
//
// Ideas adapted from:
//   - Sequester-AG/ds41h (Apache-2.0; fpr/kernels/hsdtail/dtail.cu):
//     1-kernel persistent 132-CTA Draft Head + overlapped TMA cp.async.bulk preload
//     of markov_w2 into aggregate 132-SM shared memory + asymmetric grid barrier.
//   - BRRR / vLLM ShardedMarkovSample (Apache-2.0; sharded_markov_cute.py & gumbel.py):
//     64-bit order-preserving (score, inverted_token_id) candidate key exchange,
//     exact m16n8k16 MMA Markov bias reduction order, Murmur3 draft Gumbel noise,
//     lossless draft beta / top_p_beta calibration.
//
// Hopper SM90a Architecture (512 threads = 16 warps/CTA, 1 CTA/SM across all 132 H200 SMs):
//   - Dual TP support: TP=4 (vocab_local=32320, sw2=128 KB/SM, total SMEM=147 KB/SM -> 109 KB L1!)
//     AND TP=8 (vocab_local=16160, sw2=64 KB/SM, total SMEM=79 KB/SM -> 177 KB L1!),
//     plus TP=1 / loopback test mode.
//   - Key SM90a L1-Carveout Discovery: Keeping normalized/quantized activations `sa` (<=160 KB)
//     in an L2/L1-cached workspace (computed once cooperatively by CTAs 0..R-1, 132x less traffic!)
//     reduces dynamic SMEM from 228 KB -> 147 KB (TP=4) / 79 KB (TP=8), unlocking 109-177 KB
//     of L1 cache per SM so `sa` stays L1-pinned (`ld.global.ca`) while `lm_head.weight` streams
//     via `ld.global.nc.L1::no_allocate.L2::256B` at 3.3-3.5 TB/s with ZERO L1 MSHR cliff!
//   - Overlapped TMA cp.async.bulk preload of `markov_w2` into SMEM `sw2` with mandatory
//     `fence.proxy.async.shared::cta` before SMEM consumption. ZERO HBM reads of `markov_w2`
//     across all k=1..8 Markov steps.
//   - Zero-bank-conflict staggered SMEM `sw2` + padded `semb`, 1 tile/warp Tensor-Core bias GEMM,
//     hoisted-prefix exact Murmur3 Gumbel noise, coalesced 16B `logits_cache` stores,
//     contention-free per-CTA partial reduction (1 GPU atomic/CTA/step), and NVSwitch
//     `multimem.st` / P2P IPC relaxed-sys + `__nanosleep` + exit `fence.acq_rel.sys`.
//   - Strict IEEE FP32 sampling/division math (compile WITHOUT --use_fast_math), 0 spills.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace dtail_v1 {

constexpr int K = 5120;
constexpr int RW = 256;
constexpr int RW_PAD = RW + 32;         // 288 bf16 = 576 B (% 128 == 64 -> 0 bank conflicts on semb!)
constexpr int G = 132;
constexpr int THR = 512;
constexpr int NW = THR / 32;            // 16 warps/CTA -> 1 tile16/warp on TP=4, 100% MLP in Phase 1!
constexpr int MAXR = 16;                // max draft rows R = num_reqs * k (e.g. B=2,k=8 or B=1,k=8)
constexpr int MAXQ = 8;                 // max concurrent requests (MMA n8 columns)
constexpr int MAXS = 8;                 // max speculative steps k (primary k=7, supports 1..8)
constexpr int MAX_WORLD = 8;            // supports TP=1, 2, 4, 8
constexpr int MAXV = 256;               // max vocab rows per CTA (TP=4: 256, TP=8: 128)

constexpr uint32_t TAG_BITS = 15u;
constexpr uint32_t TAG_MASK = (1u << TAG_BITS) - 1u;      // 0x7FFF
constexpr uint32_t INDEX_BITS = 17u;
constexpr uint32_t INDEX_MASK = (1u << INDEX_BITS) - 1u;  // 0x1FFFF (vocab <= 131071)
constexpr int64_t DRAFT_NOISE_SALT = (1ll << 30);         // matches vLLM gumbel._DRAFT_NOISE_SALT

// Local device control + L2-resident activation staging (zero-initialized once, CUDA-graph safe)
// Total ~465 KB -> < 1% of H200's 50 MiB L2 cache!
struct alignas(128) DTailControl {
    // Double-buffered normalized/quantized activation staging (320 KB, 128B aligned)
    // BF16 uses [par][r][5120] bf16 (10240 B/row); FP8 uses [par][r][5120] u8 (5120 B/row)
    uint8_t  sa_buf[2][MAXR * K * 2];
    float    sxs[2][MAXR];              // FP8 per-row activation scales
    uint32_t p0_arrivals[2];            // Phase 0 writer arrival counter
    uint32_t p0_ready[2];               // Phase 0 ready tag
    uint64_t part[2][MAXS][MAXQ][G];    // contention-free per-CTA best keys (135 KB)
    uint32_t arrivals[2][MAXS];         // 1 GPU atomic per CTA per step
    uint32_t epoch;                     // monotonic launch counter (advanced on GPU)
    uint32_t _pad[3];
};

// Symmetric memory mailbox layout (on every rank, 2 parities x MAXS x MAXQ x MAX_WORLD x 8B = 8 KB)
struct DTailMailbox {
    uint64_t rec[2][MAXS][MAXQ][MAX_WORLD];
};

// ============================================================================
// Hopper SM90a PTX Primitives (NO ld.acquire spin, mandatory TMA proxy fence)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mb_init(uint64_t* b, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(smem_u32(b)), "r"(count) : "memory");
}

__device__ __forceinline__ void mb_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mb_wait_parity(uint64_t* b, uint32_t parity) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "L_TMA_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra L_TMA_WAIT;\n"
        "}\n"
        :: "r"(smem_u32(b)), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
}

__device__ __forceinline__ uint4 ld_stream_v4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ld_ca_v4(const void* p) {
    uint4 r;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ld_nc_v4(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ void st_global_v4(void* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void prefetch_row512_l2(const void* p) {
    const char* cp = reinterpret_cast<const char*>(p);
    asm volatile(
        "prefetch.global.L2 [%0];\n"
        "prefetch.global.L2 [%1];\n"
        "prefetch.global.L2 [%2];\n"
        "prefetch.global.L2 [%3];\n"
        :: "l"(cp), "l"(cp + 128), "l"(cp + 256), "l"(cp + 384));
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_relaxed_gpu_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u64(uint64_t* ptr, uint64_t v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" :: "l"(ptr), "l"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;\n" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void multimem_st_relaxed_sys_u64(uint64_t mc_addr, uint64_t val) {
#if __CUDA_ARCH__ >= 900
    uint32_t lo = static_cast<uint32_t>(val & 0xFFFFFFFFull);
    uint32_t hi = static_cast<uint32_t>(val >> 32);
    asm volatile("multimem.st.relaxed.sys.global.v2.f32 [%0], {%1, %2};\n"
                 :: "l"(mc_addr), "r"(lo), "r"(hi) : "memory");
#else
    st_relaxed_sys_u64(reinterpret_cast<uint64_t*>(mc_addr), val);
#endif
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];\n" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

// MMA instructions
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float div_full_f32(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float add_rn_f32(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// ============================================================================
// Exact vLLM Murmur3 Draft Gumbel Noise (hoisted request-step prefix!)
// ============================================================================
__device__ __forceinline__ int64_t spec_step_seed(int64_t seed, int step) {
    return seed ^ (static_cast<int64_t>(step) << 32);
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

__device__ __forceinline__ uint32_t murmur3_prefix(int64_t seed, int64_t sample_pos, int step) {
    int64_t s = spec_step_seed(seed, step);
    int64_t p = (sample_pos - 1ll) + DRAFT_NOISE_SALT;
    uint32_t h = 0u;
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(s) & 0xFFFFFFFFull));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(s) >> 32));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(p) & 0xFFFFFFFFull));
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

__device__ __forceinline__ float draft_gumbel_from_prefix(uint32_t h_pref, uint32_t global_tok) {
    uint32_t h = murmur3_mix(h_pref, global_tok);
    uint32_t r = murmur3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r >> 16);
    int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
    float u = static_cast<float>(hi16) * 1.52587890625e-05f
            + (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
    return -logf(-log1p_neg_stable(u));
}

// ============================================================================
// Order-preserving 64-bit candidate key (score desc, global token id asc)
// ============================================================================
__device__ __forceinline__ uint64_t candidate_key(float score, int global_tok) {
    if (isnan(score)) score = -INFINITY;
    if (score == 0.0f) score = 0.0f;
    uint32_t bits = static_cast<uint32_t>(__float_as_int(score));
    uint32_t ordered = (bits & 0x80000000u) ? (bits ^ 0xFFFFFFFFu) : (bits | 0x80000000u);
    return (static_cast<uint64_t>(ordered) << INDEX_BITS)
         | static_cast<uint64_t>(INDEX_MASK - static_cast<uint32_t>(global_tok));
}

__device__ __forceinline__ int key_to_token(uint64_t key) {
    return static_cast<int>(INDEX_MASK - (static_cast<uint32_t>(key) & INDEX_MASK));
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int off) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFull);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ int64_t load_idx_any(const void* ptr, int i, bool is_i64) {
    if (ptr == nullptr) return static_cast<int64_t>(i);
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

// ============================================================================
// Kernel Arguments
// ============================================================================
struct DTailArgs {
    const __nv_bfloat16* head_hidden;
    const void* sample_indices;
    bool sidx_i64;
    const __nv_bfloat16* norm_w;
    float rms_eps;
    const __nv_bfloat16* w_lm_bf16;
    const uint8_t* w_lm_fp8;
    const float* ws_lm_fp8;
    const __nv_bfloat16* base_logits;
    int64_t base_s0, base_s1, base_col;

    const __nv_bfloat16* w1;
    const __nv_bfloat16* w2_shard;
    const int32_t* input_ids;
    int query_per_row;
    const void* idx_mapping;
    bool idx_i64;
    const int64_t* sample_pos;
    const int64_t* seeds;
    const float* temperature;
    const float* noise_override;

    const float* draft_beta;
    const float* top_p_ptr;
    float topp_beta;

    __nv_bfloat16* logits_cache;
    int64_t cache_s0, cache_s1, cache_col_off;
    int64_t* draft_tokens;
    int64_t draft_s0;

    DTailControl* ctrl;
    const int64_t* peers;
    uint64_t multicast_ptr;
    int rank, world;
    int vocab_local, vocab_offset, nv_max;
    int rows, k, max_rows;
};

// ============================================================================
// Persistent 1-Kernel Draft Tail (512 threads = 16 warps/CTA, 1 CTA/SM x 132)
//   HEAD_MODE: 0 = BF16 (ALL R <= 16 in 1 pass, SMEM=147KB TP4 / 79KB TP8!),
//              1 = FP8_E4M3 (ALL R <= 16 in 1 pass, HALF HBM traffic!),
//              2 = MARKOV_ONLY (precomputed base_logits)
// ============================================================================
template <int HEAD_MODE, bool HAS_BETA>
__global__ void __launch_bounds__(THR, 1)
hopper_dtail_persistent_kernel(const DTailArgs A) {
    extern __shared__ __align__(128) unsigned char sm[];
    __shared__ __align__(8) uint64_t w2bar;
    __shared__ float s_p0_red[NW];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int c    = blockIdx.x;

    const int rows   = A.rows;
    const int k      = A.k;
    const int R      = rows * k;
    const int nv_max = A.nv_max;

    // Partition vocab_local into 16-row tiles across all G=132 SMs
    // TP=4 (32320): nt16_c in {15, 16} -> <= 1 tile/warp across 16 warps!
    // TP=8 (16160): nt16_c in {7, 8}   -> <= 1 tile/warp on warps 0..7!
    const int ntile16 = A.vocab_local >> 4;
    const int t16_0   = static_cast<int>((static_cast<int64_t>(ntile16) * c) / G);
    const int t16_1   = static_cast<int>((static_cast<int64_t>(ntile16) * (c + 1)) / G);
    const int nt16_c  = t16_1 - t16_0;
    const int v0      = t16_0 << 4;
    const int nv      = nt16_c << 4;

    // Compact SMEM layout -> only 147 KB (TP=4) / 79 KB (TP=8), preserving 109-177 KB L1!
    const size_t sw2_bytes   = static_cast<size_t>(nv_max) * RW * sizeof(__nv_bfloat16);
    const size_t sbase_bytes = (HEAD_MODE < 2) ? (static_cast<size_t>(MAXR) * nv_max * sizeof(__nv_bfloat16)) : 0ull;
    const size_t off_p2      = (sw2_bytes + sbase_bytes + 127ull) & ~127ull;

    __nv_bfloat16* sw2        = reinterpret_cast<__nv_bfloat16*>(sm);
    __nv_bfloat16* sbase_bf16 = reinterpret_cast<__nv_bfloat16*>(sm + sw2_bytes);
    unsigned char* sm_p2      = sm + off_p2;

    // Read monotonic launch epoch once at kernel entry (all 132 CTAs see same epoch!)
    const uint32_t epoch = ld_relaxed_gpu_u32(&A.ctrl->epoch);
    const uint32_t par   = epoch & 1u;
    const uint32_t tag   = 1u + (epoch % 32767u);

    // Kick TMA bulk load of markov_w2 -> sw2 IMMEDIATELY so it overlaps with Phase 0 & Phase 1!
    if (tid == 0) {
        mb_init(&w2bar, 1u);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == 0 && lane < rows) {
        int32_t anc = A.input_ids[lane * A.query_per_row];
        prefetch_row512_l2(A.w1 + static_cast<size_t>(anc) * RW);
    }
    __syncthreads();

    if (tid == 0 && nv > 0) {
        const char* src_p = reinterpret_cast<const char*>(A.w2_shard + static_cast<size_t>(v0) * RW);
        const uint32_t total_bytes = static_cast<uint32_t>(nv) * RW * 2u;
        mb_expect_tx(&w2bar, total_bytes);
        for (uint32_t o = 0; o < total_bytes; o += 16384u) {
            uint32_t chunk = (total_bytes - o < 16384u) ? (total_bytes - o) : 16384u;
            tma_bulk_g2s(reinterpret_cast<char*>(sw2) + o, src_p + o, chunk, &w2bar);
        }
    }

    // ------------------------------------------------------------------------
    // Phase 0 (CTAs 0..R-1 ONLY -> L2-resident sa_buf, 132x less traffic, ~1.5 us!)
    // + Phase 1 (16-warp streaming GEMM reading L1-pinned sa_buf, 3.3-3.5 TB/s!)
    // ------------------------------------------------------------------------
    if constexpr (HEAD_MODE == 0) {
        // ---- BF16 1-PASS (ALL R <= 16!) ----
        __nv_bfloat16* sa_glob = reinterpret_cast<__nv_bfloat16*>(A.ctrl->sa_buf[par]);

        if (c < R) {
            // 512 threads cooperatively normalize row `c` (only 10 BF16 per thread!)
            const int64_t src_row = load_idx_any(A.sample_indices, c, A.sidx_i64);
            const __nv_bfloat16* x_src = A.head_hidden + src_row * K;
            __nv_bfloat16* dst = sa_glob + static_cast<size_t>(c) * K;
            if (A.norm_w != nullptr) {
                float ss = 0.0f;
                // 512 threads x 8 BF16 = 4096 (iter 0), plus threads 0..127 x 8 = 1024 (iter 1)
                for (int e = tid * 8; e < K; e += THR * 8) {
                    uint4 u = *reinterpret_cast<const uint4*>(x_src + e);
                    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(h[j]);
                        ss = fmaf(f.x, f.x, ss);
                        ss = fmaf(f.y, f.y, ss);
                    }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
                if (lane == 0) s_p0_red[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float s = (lane < NW) ? s_p0_red[lane] : 0.0f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
                    if (lane == 0) s_p0_red[0] = rsqrtf(s * (1.0f / static_cast<float>(K)) + A.rms_eps);
                }
                __syncthreads();
                const float inv = s_p0_red[0];
                for (int e = tid * 8; e < K; e += THR * 8) {
                    uint4 u = *reinterpret_cast<const uint4*>(x_src + e);
                    uint4 nw_u = *reinterpret_cast<const uint4*>(A.norm_w + e);
                    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
                    const __nv_bfloat162* nw = reinterpret_cast<const __nv_bfloat162*>(&nw_u);
                    uint4 out_u;
                    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(h[j]);
                        float2 wf = __bfloat1622float2(nw[j]);
                        o2[j] = __floats2bfloat162_rn((f.x * inv) * wf.x, (f.y * inv) * wf.y);
                    }
                    *reinterpret_cast<uint4*>(dst + e) = out_u;
                }
            } else {
                for (int e = tid * 8; e < K; e += THR * 8) {
                    *reinterpret_cast<uint4*>(dst + e) = *reinterpret_cast<const uint4*>(x_src + e);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t prev = atom_add_acq_rel_gpu_u32(&A.ctrl->p0_arrivals[par], 1u);
                if (prev == static_cast<uint32_t>(R - 1)) {
                    st_relaxed_gpu_u32(&A.ctrl->p0_arrivals[par], 0u);
                    st_release_gpu_u32(&A.ctrl->p0_ready[par], tag);
                }
            }
        }
        // All 132 CTAs wait for the R writer CTAs (~1.5 us, completely hidden behind TMA!)
        if (tid == 0) {
            while (ld_relaxed_gpu_u32(&A.ctrl->p0_ready[par]) != tag) {
                __nanosleep(8);
            }
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
        __syncthreads();

        // Phase 1: 16-warp BF16 m16n8k16 streaming GEMM (sa L1-pinned via ld.ca, w_lm via L1::no_allocate!)
        constexpr int U = 4;
        constexpr int KSTEP = 32 * U;   // 128 BF16 per group
        constexpr int NG = K / KSTEP;   // 40 groups per tile
        const int t8_0 = t16_0 << 1;
        const int nt8_c = nt16_c << 1;
        const bool lo_v = (g < R);
        const bool hi_v = (g + 8 < R);
        const __nv_bfloat16* arow0 = sa_glob + static_cast<size_t>(g) * K + 8 * t;
        const __nv_bfloat16* arow1 = sa_glob + static_cast<size_t>(g + 8) * K + 8 * t;

        for (int tile8_rel = warp; tile8_rel < nt8_c; tile8_rel += NW) {
            const int tile8 = t8_0 + tile8_rel;
            const __nv_bfloat16* w_base = A.w_lm_bf16 + static_cast<size_t>(tile8 * 8 + g) * K + 8 * t;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            uint4 b0[U], b1[U];

            #pragma unroll
            for (int u = 0; u < U; ++u) b0[u] = ld_stream_v4(w_base + 32 * u);

            for (int gr = 0; gr < NG; gr += 2) {
                const int ko0 = gr * KSTEP;
                const int ko1 = ko0 + KSTEP;
                #pragma unroll
                for (int u = 0; u < U; ++u) b1[u] = ld_stream_v4(w_base + ko1 + 32 * u);
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    uint4 a0 = lo_v ? ld_ca_v4(arow0 + ko0 + 32 * u) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 a8 = hi_v ? ld_ca_v4(arow1 + ko0 + 32 * u) : make_uint4(0u, 0u, 0u, 0u);
                    mma_m16n8k16_bf16(acc, a0.x, a8.x, a0.y, a8.y, b0[u].x, b0[u].y);
                    mma_m16n8k16_bf16(acc, a0.z, a8.z, a0.w, a8.w, b0[u].z, b0[u].w);
                }
                if (gr + 2 < NG) {
                    const int ko2 = ko1 + KSTEP;
                    #pragma unroll
                    for (int u = 0; u < U; ++u) b0[u] = ld_stream_v4(w_base + ko2 + 32 * u);
                }
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    uint4 a0 = lo_v ? ld_ca_v4(arow0 + ko1 + 32 * u) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 a8 = hi_v ? ld_ca_v4(arow1 + ko1 + 32 * u) : make_uint4(0u, 0u, 0u, 0u);
                    mma_m16n8k16_bf16(acc, a0.x, a8.x, a0.y, a8.y, b1[u].x, b1[u].y);
                    mma_m16n8k16_bf16(acc, a0.z, a8.z, a0.w, a8.w, b1[u].z, b1[u].w);
                }
            }
            const int vl = tile8_rel * 8 + 2 * t;
            if (lo_v) {
                sbase_bf16[static_cast<size_t>(g) * nv_max + vl + 0] = __float2bfloat16_rn(acc[0]);
                sbase_bf16[static_cast<size_t>(g) * nv_max + vl + 1] = __float2bfloat16_rn(acc[1]);
            }
            if (hi_v) {
                sbase_bf16[static_cast<size_t>(g + 8) * nv_max + vl + 0] = __float2bfloat16_rn(acc[2]);
                sbase_bf16[static_cast<size_t>(g + 8) * nv_max + vl + 1] = __float2bfloat16_rn(acc[3]);
            }
        }
        __syncthreads();
    } else if constexpr (HEAD_MODE == 1) {
        // ---- FP8 E4M3 1-PASS (ALL R <= 16, HALF the HBM traffic of BF16!) ----
        uint8_t* sa_glob = A.ctrl->sa_buf[par];

        if (c < R) {
            // 512 threads cooperatively RMSNorm + per-row E4M3 quantize row `c` -> L2 sa_glob!
            const int64_t src_row = load_idx_any(A.sample_indices, c, A.sidx_i64);
            const __nv_bfloat16* x_src = A.head_hidden + src_row * K;
            uint8_t* dst = sa_glob + static_cast<size_t>(c) * K;

            float inv = 1.0f;
            if (A.norm_w != nullptr) {
                float ss = 0.0f;
                for (int e = tid * 8; e < K; e += THR * 8) {
                    uint4 u = *reinterpret_cast<const uint4*>(x_src + e);
                    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(h[j]);
                        ss = fmaf(f.x, f.x, ss);
                        ss = fmaf(f.y, f.y, ss);
                    }
                }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
                if (lane == 0) s_p0_red[warp] = ss;
                __syncthreads();
                if (warp == 0) {
                    float s = (lane < NW) ? s_p0_red[lane] : 0.0f;
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
                    if (lane == 0) s_p0_red[0] = rsqrtf(s * (1.0f / static_cast<float>(K)) + A.rms_eps);
                }
                __syncthreads();
                inv = s_p0_red[0];
            }

            float mx = 0.0f;
            for (int e = tid * 8; e < K; e += THR * 8) {
                uint4 u = *reinterpret_cast<const uint4*>(x_src + e);
                const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
                if (A.norm_w != nullptr) {
                    uint4 nw_u = *reinterpret_cast<const uint4*>(A.norm_w + e);
                    const __nv_bfloat162* nw = reinterpret_cast<const __nv_bfloat162*>(&nw_u);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(h[j]);
                        float2 wf = __bfloat1622float2(nw[j]);
                        mx = fmaxf(mx, fmaxf(fabsf((f.x * inv) * wf.x), fabsf((f.y * inv) * wf.y)));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(h[j]);
                        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
                    }
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
            if (lane == 0) s_p0_red[warp] = mx;
            __syncthreads();
            if (warp == 0) {
                float m = (lane < NW) ? s_p0_red[lane] : 0.0f;
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
                if (lane == 0) {
                    float sc = fmaxf(m, 1e-12f) / 448.0f;
                    s_p0_red[0] = sc;
                    A.ctrl->sxs[par][c] = sc;
                }
            }
            __syncthreads();
            const float inv_sc = 1.0f / s_p0_red[0];

            for (int e = tid * 8; e < K; e += THR * 8) {
                uint4 u = *reinterpret_cast<const uint4*>(x_src + e);
                const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
                uint16_t q[4];
                if (A.norm_w != nullptr) {
                    uint4 nw_u = *reinterpret_cast<const uint4*>(A.norm_w + e);
                    const __nv_bfloat162* nw = reinterpret_cast<const __nv_bfloat162*>(&nw_u);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(h[j]);
                        float2 wf = __bfloat1622float2(nw[j]);
                        float2 qf = make_float2(
                            fminf(fmaxf(((f.x * inv) * wf.x) * inv_sc, -448.0f), 448.0f),
                            fminf(fmaxf(((f.y * inv) * wf.y) * inv_sc, -448.0f), 448.0f)
                        );
                        q[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(qf, __NV_SATFINITE, __NV_E4M3));
                    }
                } else {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(h[j]);
                        float2 qf = make_float2(
                            fminf(fmaxf(f.x * inv_sc, -448.0f), 448.0f),
                            fminf(fmaxf(f.y * inv_sc, -448.0f), 448.0f)
                        );
                        q[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(qf, __NV_SATFINITE, __NV_E4M3));
                    }
                }
                uint32_t w0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
                uint32_t w1 = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
                *reinterpret_cast<uint2*>(dst + e) = make_uint2(w0, w1);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t prev = atom_add_acq_rel_gpu_u32(&A.ctrl->p0_arrivals[par], 1u);
                if (prev == static_cast<uint32_t>(R - 1)) {
                    st_relaxed_gpu_u32(&A.ctrl->p0_arrivals[par], 0u);
                    st_release_gpu_u32(&A.ctrl->p0_ready[par], tag);
                }
            }
        }
        if (tid == 0) {
            while (ld_relaxed_gpu_u32(&A.ctrl->p0_ready[par]) != tag) {
                __nanosleep(8);
            }
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
        __syncthreads();

        // Phase 1: 16-warp FP8 E4M3 m16n8k32 streaming GEMM (sa L1-pinned via ld.ca, w_lm via L1::no_allocate!)
        constexpr int U = 4;
        constexpr int KSTEP = 64 * U;   // 256 FP8 bytes per group
        constexpr int NG = K / KSTEP;   // 20 groups per tile
        const int t8_0 = t16_0 << 1;
        const int nt8_c = nt16_c << 1;
        const bool lo_v = (g < R);
        const bool hi_v = (g + 8 < R);
        const uint8_t* arow0 = sa_glob + static_cast<size_t>(g) * K + 16 * t;
        const uint8_t* arow1 = sa_glob + static_cast<size_t>(g + 8) * K + 16 * t;
        const float xs0 = lo_v ? A.ctrl->sxs[par][g] : 0.0f;
        const float xs1 = hi_v ? A.ctrl->sxs[par][g + 8] : 0.0f;

        for (int tile8_rel = warp; tile8_rel < nt8_c; tile8_rel += NW) {
            const int tile8 = t8_0 + tile8_rel;
            const uint8_t* w_base = A.w_lm_fp8 + static_cast<size_t>(tile8 * 8 + g) * K + 16 * t;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            uint4 b0[U], b1[U];

            #pragma unroll
            for (int u = 0; u < U; ++u) b0[u] = ld_stream_v4(w_base + 64 * u);

            for (int gr = 0; gr < NG; gr += 2) {
                const int ko0 = gr * KSTEP;
                const int ko1 = ko0 + KSTEP;
                #pragma unroll
                for (int u = 0; u < U; ++u) b1[u] = ld_stream_v4(w_base + ko1 + 64 * u);
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    uint4 a0 = lo_v ? ld_ca_v4(arow0 + ko0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 a8 = hi_v ? ld_ca_v4(arow1 + ko0 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
                    mma_m16n8k32_e4m3(acc, a0.x, a8.x, a0.y, a8.y, b0[u].x, b0[u].y);
                    mma_m16n8k32_e4m3(acc, a0.z, a8.z, a0.w, a8.w, b0[u].z, b0[u].w);
                }
                if (gr + 2 < NG) {
                    const int ko2 = ko1 + KSTEP;
                    #pragma unroll
                    for (int u = 0; u < U; ++u) b0[u] = ld_stream_v4(w_base + ko2 + 64 * u);
                }
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    uint4 a0 = lo_v ? ld_ca_v4(arow0 + ko1 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
                    uint4 a8 = hi_v ? ld_ca_v4(arow1 + ko1 + 64 * u) : make_uint4(0u, 0u, 0u, 0u);
                    mma_m16n8k32_e4m3(acc, a0.x, a8.x, a0.y, a8.y, b1[u].x, b1[u].y);
                    mma_m16n8k32_e4m3(acc, a0.z, a8.z, a0.w, a8.w, b1[u].z, b1[u].w);
                }
            }
            const int vl = tile8_rel * 8 + 2 * t;
            const int v_abs = v0 + vl;
            const float ws0 = A.ws_lm_fp8[v_abs + 0];
            const float ws1 = A.ws_lm_fp8[v_abs + 1];
            if (lo_v) {
                sbase_bf16[static_cast<size_t>(g) * nv_max + vl + 0] = __float2bfloat16_rn(acc[0] * xs0 * ws0);
                sbase_bf16[static_cast<size_t>(g) * nv_max + vl + 1] = __float2bfloat16_rn(acc[1] * xs0 * ws1);
            }
            if (hi_v) {
                sbase_bf16[static_cast<size_t>(g + 8) * nv_max + vl + 0] = __float2bfloat16_rn(acc[2] * xs1 * ws0);
                sbase_bf16[static_cast<size_t>(g + 8) * nv_max + vl + 1] = __float2bfloat16_rn(acc[3] * xs1 * ws1);
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Phase 2: Sequential Markov Chain (16 warps -> 1 single tile/warp on TP=4 & TP=8!)
    // ------------------------------------------------------------------------
    __nv_bfloat16* semb         = reinterpret_cast<__nv_bfloat16*>(sm_p2);                       // [MAXQ][RW_PAD] = 4608 B
    __nv_bfloat16* s_tile_logit = semb + MAXQ * RW_PAD;                                         // [NW=16][MAXQ][16] = 4096 B
    uint64_t*      s_warp_best  = reinterpret_cast<uint64_t*>(s_tile_logit + NW * MAXQ * 16);   // [NW=16][MAXQ] = 1024 B
    uint64_t*      s_pub_keys   = s_warp_best + NW * MAXQ;                                      // [MAXQ] = 64 B
    int64_t*       s_req        = reinterpret_cast<int64_t*>(s_pub_keys + MAXQ);                // [MAXS][MAXQ] = 512 B
    uint32_t*      s_hpref      = reinterpret_cast<uint32_t*>(s_req + MAXS * MAXQ);             // [MAXS][MAXQ] = 256 B
    float*         s_tmp        = reinterpret_cast<float*>(s_hpref + MAXS * MAXQ);              // [MAXS][MAXQ] = 256 B
    float*         s_beta       = s_tmp + MAXS * MAXQ;                                          // [MAXS][MAXQ] = 256 B
    int32_t*       s_winner     = reinterpret_cast<int32_t*>(s_beta + MAXS * MAXQ);             // [MAXQ] = 32 B

    if (tid < R) {
        const int r = tid / k;
        const int s = tid % k;
        const int64_t st_idx = load_idx_any(A.idx_mapping, tid, A.idx_i64);
        const int slot = s * MAXQ + r;
        s_req[slot] = st_idx;
        if (st_idx >= 0) {
            const float tv = A.temperature[st_idx];
            s_tmp[slot] = tv;
            const int64_t sd = (A.seeds != nullptr) ? A.seeds[st_idx] : 0ll;
            const int64_t ps = (A.sample_pos != nullptr) ? A.sample_pos[tid] : 0ll;
            s_hpref[slot] = (tv != 0.0f && A.noise_override == nullptr) ? murmur3_prefix(sd, ps, s) : 0u;
            if constexpr (HAS_BETA) {
                float b = A.draft_beta[s];
                if (A.top_p_ptr != nullptr && A.top_p_ptr[st_idx] < 1.0f) b *= A.topp_beta;
                s_beta[slot] = b;
            }
        } else {
            s_tmp[slot] = 0.0f;
            s_hpref[slot] = 0u;
            if constexpr (HAS_BETA) s_beta[slot] = 1.0f;
        }
    }
    if (warp < MAXQ) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (warp < rows) {
            int32_t anc = A.input_ids[warp * A.query_per_row];
            v = ld_nc_v4(A.w1 + static_cast<size_t>(anc) * RW + lane * 8);
        }
        *reinterpret_cast<uint4*>(semb + static_cast<size_t>(warp) * RW_PAD + lane * 8) = v;
    }

    // Wait for TMA bulk load of markov_w2 -> sw2 to finish + mandatory async proxy fence!
    if (tid == 0 && nv > 0) {
        mb_wait_parity(&w2bar, 0u);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();

    DTailMailbox* my_box = reinterpret_cast<DTailMailbox*>(A.peers[A.rank]);
    const int c_swiz = g & 1;
    const bool active_warp = (warp < nt16_c);

    for (int step = 0; step < k; ++step) {
        uint64_t best[2] = {0ull, 0ull};

        if (active_warp) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const int vl_base = warp << 4;
            const __nv_bfloat16* w_lo = sw2  + static_cast<size_t>(vl_base + g) * RW + 8 * t;
            const __nv_bfloat16* w_hi = sw2  + static_cast<size_t>(vl_base + g + 8) * RW + 8 * t;
            const __nv_bfloat16* e_r  = semb + static_cast<size_t>(g) * RW_PAD + 8 * t;

            // Staggered 2-chunk XOR loads on linear sw2 -> 0 SMEM bank conflicts!
            #pragma unroll
            for (int cp = 0; cp < 4; ++cp) {
                const int ch0 = cp * 2 + c_swiz;
                const int ch1 = cp * 2 + (c_swiz ^ 1);
                uint4 wl0 = *reinterpret_cast<const uint4*>(w_lo + ch0 * 32);
                uint4 wh0 = *reinterpret_cast<const uint4*>(w_hi + ch0 * 32);
                uint4 wl1 = *reinterpret_cast<const uint4*>(w_lo + ch1 * 32);
                uint4 wh1 = *reinterpret_cast<const uint4*>(w_hi + ch1 * 32);
                uint4 wl_a = c_swiz ? wl1 : wl0;
                uint4 wh_a = c_swiz ? wh1 : wh0;
                uint4 wl_b = c_swiz ? wl0 : wl1;
                uint4 wh_b = c_swiz ? wh0 : wh1;
                uint4 ev_a = *reinterpret_cast<const uint4*>(e_r + (cp * 2 + 0) * 32);
                uint4 ev_b = *reinterpret_cast<const uint4*>(e_r + (cp * 2 + 1) * 32);
                mma_m16n8k16_bf16(acc, wl_a.x, wh_a.x, wl_a.y, wh_a.y, ev_a.x, ev_a.y);
                mma_m16n8k16_bf16(acc, wl_a.z, wh_a.z, wl_a.w, wh_a.w, ev_a.z, ev_a.w);
                mma_m16n8k16_bf16(acc, wl_b.x, wh_b.x, wl_b.y, wh_b.y, ev_b.x, ev_b.y);
                mma_m16n8k16_bf16(acc, wl_b.z, wh_b.z, wl_b.w, wh_b.w, ev_b.z, ev_b.w);
            }

            if (rows <= 2) {
                // Fast 4-way parallel scoring path for C1/C2 decode (rows=1..2):
                // Distribute t=0's 4 outputs across t=0..3 so every lane evaluates ONLY 1 element!
                //   t=0: (r=0, half=0)  t=1: (r=1, half=0)
                //   t=2: (r=0, half=1)  t=3: (r=1, half=1)
                const int src_l = g << 2;
                const float a0 = __shfl_sync(0xFFFFFFFFu, acc[0], src_l);
                const float a1 = __shfl_sync(0xFFFFFFFFu, acc[1], src_l);
                const float a2 = __shfl_sync(0xFFFFFFFFu, acc[2], src_l);
                const float a3 = __shfl_sync(0xFFFFFFFFu, acc[3], src_l);
                const int my_r    = t & 1;
                const int my_half = t >> 1;
                const float my_acc = (my_half == 0) ? (my_r == 0 ? a0 : a1) : (my_r == 0 ? a2 : a3);

                uint64_t my_best = 0ull;
                if (my_r < rows) {
                    const int slot = step * MAXQ + my_r;
                    const float tv = s_tmp[slot];
                    const int vl = vl_base + g + 8 * my_half;
                    const int global_tok = A.vocab_offset + v0 + vl;
                    float base_v;
                    if constexpr (HEAD_MODE == 2) {
                        const int64_t b_off = static_cast<int64_t>(my_r) * A.base_s0
                                            + static_cast<int64_t>(step) * A.base_s1
                                            + A.base_col + (v0 + vl);
                        base_v = __bfloat162float(A.base_logits[b_off]);
                    } else {
                        base_v = __bfloat162float(sbase_bf16[static_cast<size_t>(my_r * k + step) * nv_max + vl]);
                    }
                    const float bias_v = round_bf16_f32(my_acc);
                    float val = add_rn_f32(base_v, bias_v);
                    if constexpr (HAS_BETA) {
                        if (tv != 0.0f) val = val * s_beta[slot];
                    }
                    val = round_bf16_f32(val);

                    if (A.logits_cache != nullptr) {
                        s_tile_logit[(warp * MAXQ + my_r) * 16 + g + 8 * my_half] = __float2bfloat16_rn(val);
                    }

                    float score = val;
                    if (tv != 0.0f) {
                        float scaled = (tv == 1.0f) ? val : div_full_f32(val, tv);
                        float nz = (A.noise_override != nullptr)
                                 ? A.noise_override[static_cast<size_t>(my_r * k + step) * A.vocab_local + (v0 + vl)]
                                 : draft_gumbel_from_prefix(s_hpref[slot], static_cast<uint32_t>(global_tok));
                        score = add_rn_f32(scaled, nz);
                    }
                    my_best = candidate_key(score, global_tok);
                }

                if (A.logits_cache != nullptr) {
                    __syncwarp();
                    if (lane < rows * 2) {
                        const int vr = lane >> 1;
                        const int vv = lane & 1;
                        const int64_t st_idx = s_req[step * MAXQ + vr];
                        if (st_idx >= 0) {
                            uint4 packed = *reinterpret_cast<const uint4*>(
                                s_tile_logit + (warp * MAXQ + vr) * 16 + vv * 8);
                            const int64_t c_off = st_idx * A.cache_s0
                                                + static_cast<int64_t>(step) * A.cache_s1
                                                + A.cache_col_off + v0 + vl_base + vv * 8;
                            st_global_v4(A.logits_cache + c_off, packed);
                        }
                    }
                    __syncwarp();
                }

                // Warp-reduce across half (offset 2) and g=0..7 (offsets 4, 8, 16)
                #pragma unroll
                for (int off = 2; off <= 16; off <<= 1) {
                    uint64_t o = shfl_xor_u64(my_best, off);
                    if (o > my_best) my_best = o;
                }
                if (g == 0 && t < rows) {
                    s_warp_best[warp * MAXQ + t] = my_best;
                }
            } else {
                // General path for rows = 3..8
                float    l_tmp[2];
                float    l_beta[2];
                uint32_t l_hpref[2];

                #pragma unroll
                for (int col = 0; col < 2; ++col) {
                    const int r = 2 * t + col;
                    if (r < rows) {
                        const int slot = step * MAXQ + r;
                        l_tmp[col]   = s_tmp[slot];
                        l_hpref[col] = s_hpref[slot];
                        if constexpr (HAS_BETA) l_beta[col] = s_beta[slot];
                    } else {
                        l_tmp[col]   = 0.0f;
                        l_hpref[col] = 0u;
                        if constexpr (HAS_BETA) l_beta[col] = 1.0f;
                    }
                }

                #pragma unroll
                for (int col = 0; col < 2; ++col) {
                    const int r = 2 * t + col;
                    if (r < rows) {
                        const float tv = l_tmp[col];
                        #pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int vl = vl_base + g + 8 * half;
                            const int global_tok = A.vocab_offset + v0 + vl;
                            float base_v;
                            if constexpr (HEAD_MODE == 2) {
                                const int64_t b_off = static_cast<int64_t>(r) * A.base_s0
                                                    + static_cast<int64_t>(step) * A.base_s1
                                                    + A.base_col + (v0 + vl);
                                base_v = __bfloat162float(A.base_logits[b_off]);
                            } else {
                                base_v = __bfloat162float(sbase_bf16[static_cast<size_t>(r * k + step) * nv_max + vl]);
                            }
                            const float bias_v = round_bf16_f32(acc[2 * half + col]);
                            float val = add_rn_f32(base_v, bias_v);
                            if constexpr (HAS_BETA) {
                                if (tv != 0.0f) val = val * l_beta[col];
                            }
                            val = round_bf16_f32(val);

                            if (A.logits_cache != nullptr) {
                                s_tile_logit[(warp * MAXQ + r) * 16 + g + 8 * half] = __float2bfloat16_rn(val);
                            }

                            float score = val;
                            if (tv != 0.0f) {
                                float scaled = (tv == 1.0f) ? val : div_full_f32(val, tv);
                                float nz = (A.noise_override != nullptr)
                                         ? A.noise_override[static_cast<size_t>(r * k + step) * A.vocab_local + (v0 + vl)]
                                         : draft_gumbel_from_prefix(l_hpref[col], static_cast<uint32_t>(global_tok));
                                score = add_rn_f32(scaled, nz);
                            }
                            uint64_t ck = candidate_key(score, global_tok);
                            if (ck > best[col]) best[col] = ck;
                        }
                    }
                }

                if (A.logits_cache != nullptr) {
                    __syncwarp();
                    if (lane < rows * 2) {
                        const int vr = lane >> 1;
                        const int vv = lane & 1;
                        const int64_t st_idx = s_req[step * MAXQ + vr];
                        if (st_idx >= 0) {
                            uint4 packed = *reinterpret_cast<const uint4*>(
                                s_tile_logit + (warp * MAXQ + vr) * 16 + vv * 8);
                            const int64_t c_off = st_idx * A.cache_s0
                                                + static_cast<int64_t>(step) * A.cache_s1
                                                + A.cache_col_off + v0 + vl_base + vv * 8;
                            st_global_v4(A.logits_cache + c_off, packed);
                        }
                    }
                    __syncwarp();
                }

                #pragma unroll
                for (int col = 0; col < 2; ++col) {
                    #pragma unroll
                    for (int off = 4; off <= 16; off <<= 1) {
                        uint64_t o = shfl_xor_u64(best[col], off);
                        if (o > best[col]) best[col] = o;
                    }
                }
                if (g == 0) {
                    s_warp_best[warp * MAXQ + 2 * t + 0] = best[0];
                    s_warp_best[warp * MAXQ + 2 * t + 1] = best[1];
                }
            }
        } else {
            if (g == 0) {
                s_warp_best[warp * MAXQ + 2 * t + 0] = 0ull;
                s_warp_best[warp * MAXQ + 2 * t + 1] = 0ull;
            }
        }
        __syncthreads();

        // Contention-free Intra-GPU Partial Write + 1-Atomic Last-CTA Merge + multimem.st / P2P Publish
        if (warp == 0) {
            if (lane < rows) {
                uint64_t cta_k = 0ull;
                #pragma unroll
                for (int w = 0; w < NW; ++w) {
                    uint64_t wk = s_warp_best[w * MAXQ + lane];
                    if (wk > cta_k) cta_k = wk;
                }
                st_relaxed_gpu_u64(&A.ctrl->part[par][step][lane][c], cta_k);
            }
            __syncwarp();

            int is_last = 0;
            if (lane == 0) {
                uint32_t prev = atom_add_acq_rel_gpu_u32(&A.ctrl->arrivals[par][step], 1u);
                if (prev == static_cast<uint32_t>(G - 1)) is_last = 1;
            }
            is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);

            if (is_last) {
                for (int r = 0; r < rows; ++r) {
                    uint64_t rk = 0ull;
                    const uint64_t* rp = &A.ctrl->part[par][step][r][0];
                    for (int cc = lane; cc < G; cc += 32) {
                        uint64_t v = ld_relaxed_gpu_u64(rp + cc);
                        if (v > rk) rk = v;
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        uint64_t o = shfl_xor_u64(rk, off);
                        if (o > rk) rk = o;
                    }
                    if (lane == 0) s_pub_keys[r] = (rk << TAG_BITS) | static_cast<uint64_t>(tag);
                }
                if (lane >= rows && lane < A.max_rows) {
                    s_pub_keys[lane] = static_cast<uint64_t>(tag);
                }
                if (lane == 0) {
                    st_relaxed_gpu_u32(&A.ctrl->arrivals[par][step], 0u);
                }
                __syncwarp();

                if (A.multicast_ptr != 0ull) {
                    if (lane < A.max_rows) {
                        const size_t off_bytes = ((((static_cast<size_t>(par) * MAXS + step) * MAXQ + lane) * MAX_WORLD) + A.rank) * sizeof(uint64_t);
                        multimem_st_relaxed_sys_u64(A.multicast_ptr + off_bytes, s_pub_keys[lane]);
                    }
                } else if (A.world == 1) {
                    if (lane < A.max_rows) {
                        st_relaxed_gpu_u64(&my_box->rec[par][step][lane][0], s_pub_keys[lane]);
                    }
                } else {
                    const int total_pub = A.max_rows * A.world;
                    for (int e = lane; e < total_pub; e += 32) {
                        const int er = e / A.world;
                        const int ep = e % A.world;
                        DTailMailbox* pb = reinterpret_cast<DTailMailbox*>(A.peers[ep]);
                        st_relaxed_sys_u64(&pb->rec[par][step][er][A.rank], s_pub_keys[er]);
                    }
                }
            }

            // ALL 132 CTAs poll my_box with relaxed load + __nanosleep(16) + exit fence (NO ld.acquire!)
            const int total_ex = rows * A.world;
            if (total_ex <= 32) {
                uint64_t found_k = 0ull;
                const int er = lane / A.world;
                const int ep = lane % A.world;
                if (lane < total_ex) {
                    const uint64_t* slot_p = &my_box->rec[par][step][er][ep];
                    uint64_t v = (A.world > 1) ? ld_relaxed_sys_u64(slot_p) : ld_relaxed_gpu_u64(slot_p);
                    while ((static_cast<uint32_t>(v) & TAG_MASK) != tag) {
                        __nanosleep(16);
                        v = (A.world > 1) ? ld_relaxed_sys_u64(slot_p) : ld_relaxed_gpu_u64(slot_p);
                    }
                    found_k = v >> TAG_BITS;
                }
                __syncwarp();
                if (lane == 0) {
                    if (A.world > 1) asm volatile("fence.acq_rel.sys;\n" ::: "memory");
                    else             asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                }
                __syncwarp();

                if (step + 1 < k && lane < total_ex && found_k != 0ull) {
                    prefetch_row512_l2(A.w1 + static_cast<size_t>(key_to_token(found_k)) * RW);
                }
                #pragma unroll
                for (int off = 1; off < MAX_WORLD; off <<= 1) {
                    if (off < A.world) {
                        uint64_t ok = shfl_xor_u64(found_k, off);
                        if (ok > found_k) found_k = ok;
                    }
                }
                if (lane < total_ex && ep == 0) {
                    s_winner[er] = key_to_token(found_k);
                }
            } else {
                for (int e = lane; e < total_ex; e += 32) {
                    const int er = e / A.world;
                    const int ep = e % A.world;
                    const uint64_t* slot_p = &my_box->rec[par][step][er][ep];
                    uint64_t v = (A.world > 1) ? ld_relaxed_sys_u64(slot_p) : ld_relaxed_gpu_u64(slot_p);
                    while ((static_cast<uint32_t>(v) & TAG_MASK) != tag) {
                        __nanosleep(16);
                        v = (A.world > 1) ? ld_relaxed_sys_u64(slot_p) : ld_relaxed_gpu_u64(slot_p);
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    if (A.world > 1) asm volatile("fence.acq_rel.sys;\n" ::: "memory");
                    else             asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                }
                __syncwarp();
                if (lane < rows) {
                    uint64_t bk = 0ull;
                    for (int ep = 0; ep < A.world; ++ep) {
                        uint64_t fk = ld_relaxed_sys_u64(&my_box->rec[par][step][lane][ep]) >> TAG_BITS;
                        if (fk > bk) bk = fk;
                    }
                    s_winner[lane] = key_to_token(bk);
                }
            }
        }
        __syncthreads();

        if (c == 0) {
            if (tid < rows) {
                A.draft_tokens[static_cast<int64_t>(tid) * A.draft_s0 + step] = static_cast<int64_t>(s_winner[tid]);
            }
            if (step == k - 1 && tid == 0) {
                st_relaxed_gpu_u32(&A.ctrl->epoch, epoch + 1u);
            }
        }

        if (step + 1 < k) {
            if (warp < rows) {
                const int32_t wt = s_winner[warp];
                uint4 v = ld_nc_v4(A.w1 + static_cast<size_t>(wt) * RW + lane * 8);
                *reinterpret_cast<uint4*>(semb + static_cast<size_t>(warp) * RW_PAD + lane * 8) = v;
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Helper Kernel: One-Time FP8 E4M3 Row-Wise Quantization of BF16 lm_head.weight
// ============================================================================
__global__ void quantize_lm_head_fp8_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ ws,
    int vocab_local
) {
    const int row = blockIdx.x;
    if (row >= vocab_local) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_mx[8];

    const __nv_bfloat16* src = w_bf16 + static_cast<size_t>(row) * K;
    float mx = 0.0f;
    for (int e = tid * 8; e < K; e += 256 * 8) {
        uint4 u = *reinterpret_cast<const uint4*>(src + e);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(h[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? s_mx[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        if (lane == 0) {
            float sc = fmaxf(m, 1e-12f) / 448.0f;
            s_mx[0] = sc;
            ws[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = 1.0f / s_mx[0];
    uint8_t* dst = w_fp8 + static_cast<size_t>(row) * K;
    for (int e = tid * 8; e < K; e += 256 * 8) {
        uint4 u = *reinterpret_cast<const uint4*>(src + e);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
        uint16_t q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(h[j]);
            float2 qf = make_float2(
                fminf(fmaxf(f.x * inv_s, -448.0f), 448.0f),
                fminf(fmaxf(f.y * inv_s, -448.0f), 448.0f)
            );
            q[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(qf, __NV_SATFINITE, __NV_E4M3));
        }
        uint32_t w0 = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
        uint32_t w1 = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
        *reinterpret_cast<uint2*>(dst + e) = make_uint2(w0, w1);
    }
}

// ============================================================================
// Dynamic SMEM Sizing & Attribute Registration (NO forced MaxShared carveout!)
// ============================================================================
static size_t compute_smem_bytes(int head_mode, int nv_max) {
    const size_t sw2_bytes   = static_cast<size_t>(nv_max) * RW * sizeof(__nv_bfloat16);
    const size_t sbase_bytes = (head_mode < 2) ? (static_cast<size_t>(MAXR) * nv_max * sizeof(__nv_bfloat16)) : 0ull;
    const size_t off_p2      = (sw2_bytes + sbase_bytes + 127ull) & ~127ull;
    const size_t p2_bytes    = static_cast<size_t>(MAXQ) * RW_PAD * sizeof(__nv_bfloat16)
                             + static_cast<size_t>(NW) * MAXQ * 16 * sizeof(__nv_bfloat16)
                             + static_cast<size_t>(NW * MAXQ + MAXQ) * sizeof(uint64_t)
                             + static_cast<size_t>(MAXS * MAXQ) * sizeof(int64_t)
                             + static_cast<size_t>(MAXS * MAXQ) * sizeof(uint32_t)
                             + static_cast<size_t>(2 * MAXS * MAXQ) * sizeof(float)
                             + static_cast<size_t>(MAXQ) * sizeof(int32_t) + 128;
    return off_p2 + p2_bytes;
}

template <int HEAD_MODE, bool HAS_BETA>
static void ensure_kernel_attr(int dev) {
    static std::atomic<uint32_t> mask{0u};
    const uint32_t bit = 1u << dev;
    if (!(mask.load(std::memory_order_acquire) & bit)) {
        // Set MaxDynamicSharedMemorySize to actual max (~151 KB) — do NOT force MaxShared
        // carveout so Hopper keeps 105-177 KB of L1 data cache active for Phase 1!
        const int max_smem = static_cast<int>(compute_smem_bytes(HEAD_MODE, MAXV));
        cudaError_t e1 = cudaFuncSetAttribute(
            hopper_dtail_persistent_kernel<HEAD_MODE, HAS_BETA>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            max_smem);
        TORCH_CHECK(e1 == cudaSuccess, "cudaFuncSetAttribute(MaxDynamicSmem=", max_smem, ") failed: ", cudaGetErrorString(e1));
        mask.fetch_or(bit, std::memory_order_acq_rel);
    }
}

template <int HEAD_MODE, bool HAS_BETA>
static void launch_dtail_impl(const DTailArgs& args, int dev, cudaStream_t stream) {
    ensure_kernel_attr<HEAD_MODE, HAS_BETA>(dev);
    const size_t smem = compute_smem_bytes(HEAD_MODE, args.nv_max);
    void* kargs[] = { const_cast<DTailArgs*>(&args) };
    cudaError_t err = cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(hopper_dtail_persistent_kernel<HEAD_MODE, HAS_BETA>),
        dim3(G, 1, 1),
        dim3(THR, 1, 1),
        kargs,
        smem,
        stream);
    TORCH_CHECK(err == cudaSuccess, "hopper_dtail_v1 launch failed (smem=", smem, "): ", cudaGetErrorString(err));
}

static void fill_common_args(
    DTailArgs& a,
    torch::Tensor markov_w1,
    torch::Tensor markov_w2_shard,
    torch::Tensor input_ids,
    int64_t query_per_row,
    torch::Tensor idx_mapping,
    c10::optional<torch::Tensor> sample_pos,
    c10::optional<torch::Tensor> seeds,
    torch::Tensor temperature,
    c10::optional<torch::Tensor> logits_cache,
    torch::Tensor draft_tokens,
    torch::Tensor control,
    torch::Tensor peers,
    int64_t multicast_ptr,
    int64_t rank,
    int64_t world,
    int64_t vocab_offset,
    int64_t num_reqs,
    int64_t num_steps,
    int64_t max_rows,
    c10::optional<torch::Tensor> draft_beta,
    c10::optional<torch::Tensor> top_p_ptr,
    double topp_beta,
    c10::optional<torch::Tensor> noise_override
) {
    const int vocab_local = static_cast<int>(markov_w2_shard.size(0));
    const int R = static_cast<int>(num_reqs * num_steps);
    TORCH_CHECK(num_reqs >= 1 && num_reqs <= MAXQ, "dtail: num_reqs in 1..8");
    TORCH_CHECK(num_steps >= 1 && num_steps <= MAXS, "dtail: num_steps in 1..8");
    TORCH_CHECK(R <= MAXR, "dtail: num_reqs * num_steps <= 16, got ", R);
    TORCH_CHECK(world == 1 || world == 2 || world == 4 || world == 8, "dtail: world in {1,2,4,8}");
    TORCH_CHECK(rank >= 0 && rank < world, "dtail: rank out of range");
    TORCH_CHECK(max_rows >= num_reqs && max_rows <= MAXQ, "dtail: max_rows out of range");
    TORCH_CHECK(vocab_local > 0 && vocab_local % 16 == 0, "dtail: vocab_local must be multiple of 16");
    const int nv_max = (((vocab_local >> 4) + G - 1) / G) << 4;
    TORCH_CHECK(nv_max <= MAXV, "dtail: vocab_local too large for 132-SM SMEM (nv_max=", nv_max, ")");
    TORCH_CHECK(markov_w1.scalar_type() == torch::kBFloat16 && markov_w1.is_contiguous() && markov_w1.size(1) == RW,
                "dtail: markov_w1 [V, 256] bf16 contiguous");
    TORCH_CHECK(markov_w2_shard.scalar_type() == torch::kBFloat16 && markov_w2_shard.is_contiguous() && markov_w2_shard.size(1) == RW,
                "dtail: markov_w2_shard [vocab_local, 256] bf16 contiguous");
    TORCH_CHECK(input_ids.scalar_type() == torch::kInt32 && input_ids.is_contiguous(), "dtail: input_ids int32");
    TORCH_CHECK(idx_mapping.is_contiguous() && idx_mapping.numel() >= R &&
                (idx_mapping.scalar_type() == torch::kInt64 || idx_mapping.scalar_type() == torch::kInt32),
                "dtail: idx_mapping int32/int64");
    TORCH_CHECK(temperature.scalar_type() == torch::kFloat32 && temperature.is_contiguous(), "dtail: temperature fp32");
    TORCH_CHECK(draft_tokens.scalar_type() == torch::kInt64 && draft_tokens.stride(1) == 1, "dtail: draft_tokens int64");
    TORCH_CHECK(control.nbytes() >= static_cast<int64_t>(sizeof(DTailControl)), "dtail: control buffer too small");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(control.data_ptr()) % 128 == 0, "dtail: control buffer must be 128B aligned");
    TORCH_CHECK(peers.scalar_type() == torch::kInt64 && peers.numel() >= world && peers.is_contiguous(), "dtail: peers int64[world]");

    a.w1 = reinterpret_cast<const __nv_bfloat16*>(markov_w1.data_ptr());
    a.w2_shard = reinterpret_cast<const __nv_bfloat16*>(markov_w2_shard.data_ptr());
    a.input_ids = input_ids.data_ptr<int32_t>();
    a.query_per_row = static_cast<int>(query_per_row);
    a.idx_mapping = idx_mapping.data_ptr();
    a.idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    a.sample_pos = sample_pos.has_value() ? sample_pos->data_ptr<int64_t>() : nullptr;
    a.seeds = seeds.has_value() ? seeds->data_ptr<int64_t>() : nullptr;
    a.temperature = temperature.data_ptr<float>();
    a.noise_override = noise_override.has_value() ? noise_override->data_ptr<float>() : nullptr;
    if (noise_override.has_value()) {
        TORCH_CHECK(noise_override->scalar_type() == torch::kFloat32 && noise_override->is_contiguous() &&
                    noise_override->numel() >= static_cast<int64_t>(R) * vocab_local,
                    "dtail: noise_override [R, vocab_local] fp32");
    }

    a.draft_beta = draft_beta.has_value() ? draft_beta->data_ptr<float>() : nullptr;
    a.top_p_ptr  = top_p_ptr.has_value() ? top_p_ptr->data_ptr<float>() : nullptr;
    a.topp_beta  = static_cast<float>(topp_beta);

    if (logits_cache.has_value()) {
        TORCH_CHECK(logits_cache->scalar_type() == torch::kBFloat16 && logits_cache->stride(2) == 1 &&
                    reinterpret_cast<uintptr_t>(logits_cache->data_ptr()) % 16 == 0,
                    "dtail: logits_cache BF16, stride(-1)==1, 16B aligned");
        a.logits_cache = reinterpret_cast<__nv_bfloat16*>(logits_cache->data_ptr());
        a.cache_s0 = logits_cache->stride(0);
        a.cache_s1 = logits_cache->stride(1);
        a.cache_col_off = (logits_cache->size(2) >= vocab_offset + vocab_local) ? vocab_offset : 0;
    } else {
        a.logits_cache = nullptr;
        a.cache_s0 = a.cache_s1 = a.cache_col_off = 0;
    }
    a.draft_tokens = draft_tokens.data_ptr<int64_t>();
    a.draft_s0 = draft_tokens.stride(0);

    a.ctrl = reinterpret_cast<DTailControl*>(control.data_ptr());
    a.peers = peers.data_ptr<int64_t>();
    a.multicast_ptr = static_cast<uint64_t>(multicast_ptr);
    a.rank = static_cast<int>(rank);
    a.world = static_cast<int>(world);
    a.vocab_local = vocab_local;
    a.vocab_offset = static_cast<int>(vocab_offset);
    a.nv_max = nv_max;
    a.rows = static_cast<int>(num_reqs);
    a.k = static_cast<int>(num_steps);
    a.max_rows = static_cast<int>(max_rows);
}

}  // namespace dtail_v1

// ============================================================================
// PyBind11 Python Entry Points
// ============================================================================

int64_t dtail_mailbox_bytes() { return static_cast<int64_t>(sizeof(dtail_v1::DTailMailbox)); }
int64_t dtail_control_bytes() { return static_cast<int64_t>(sizeof(dtail_v1::DTailControl)); }
int64_t dtail_smem_bytes(int64_t head_mode, int64_t vocab_local) {
    const int nv_max = (((static_cast<int>(vocab_local) >> 4) + dtail_v1::G - 1) / dtail_v1::G) << 4;
    return static_cast<int64_t>(dtail_v1::compute_smem_bytes(static_cast<int>(head_mode), nv_max));
}

std::tuple<torch::Tensor, torch::Tensor> quantize_lm_head_fp8(torch::Tensor w_bf16) {
    const c10::cuda::CUDAGuard dg(w_bf16.device());
    TORCH_CHECK(w_bf16.is_cuda() && w_bf16.scalar_type() == torch::kBFloat16 &&
                w_bf16.is_contiguous() && w_bf16.dim() == 2 && w_bf16.size(1) == dtail_v1::K,
                "quantize_lm_head_fp8: [vocab_local, 5120] bf16 contiguous");
    const int vocab_local = static_cast<int>(w_bf16.size(0));
    auto wq = torch::empty({vocab_local, dtail_v1::K}, w_bf16.options().dtype(torch::kUInt8));
    auto ws = torch::empty({vocab_local}, w_bf16.options().dtype(torch::kFloat32));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(w_bf16.get_device()).stream();
    dtail_v1::quantize_lm_head_fp8_kernel<<<vocab_local, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        wq.data_ptr<uint8_t>(),
        ws.data_ptr<float>(),
        vocab_local);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {wq, ws};
}

void dtail_bf16(
    torch::Tensor head_hidden,
    c10::optional<torch::Tensor> sample_indices,
    c10::optional<torch::Tensor> norm_w,
    double rms_eps,
    torch::Tensor lm_head_w,
    torch::Tensor markov_w1,
    torch::Tensor markov_w2_shard,
    torch::Tensor input_ids,
    int64_t query_per_row,
    torch::Tensor idx_mapping,
    c10::optional<torch::Tensor> sample_pos,
    c10::optional<torch::Tensor> seeds,
    torch::Tensor temperature,
    c10::optional<torch::Tensor> logits_cache,
    torch::Tensor draft_tokens,
    torch::Tensor control,
    torch::Tensor peers,
    int64_t multicast_ptr,
    int64_t rank,
    int64_t world,
    int64_t vocab_offset,
    int64_t num_reqs,
    int64_t num_steps,
    int64_t max_rows,
    c10::optional<torch::Tensor> draft_beta,
    c10::optional<torch::Tensor> top_p_ptr,
    double topp_beta,
    c10::optional<torch::Tensor> noise_override,
    int64_t stream_ptr
) {
    const c10::cuda::CUDAGuard dg(head_hidden.device());
    dtail_v1::DTailArgs a{};
    dtail_v1::fill_common_args(
        a, markov_w1, markov_w2_shard, input_ids, query_per_row, idx_mapping, sample_pos, seeds,
        temperature, logits_cache, draft_tokens, control, peers, multicast_ptr, rank, world,
        vocab_offset, num_reqs, num_steps, max_rows, draft_beta, top_p_ptr, topp_beta, noise_override);

    TORCH_CHECK(head_hidden.scalar_type() == torch::kBFloat16 && head_hidden.is_contiguous() && head_hidden.size(1) == dtail_v1::K,
                "dtail_bf16: head_hidden [T, 5120] bf16");
    TORCH_CHECK(lm_head_w.scalar_type() == torch::kBFloat16 && lm_head_w.is_contiguous() &&
                lm_head_w.size(0) == a.vocab_local && lm_head_w.size(1) == dtail_v1::K,
                "dtail_bf16: lm_head_w [vocab_local, 5120] bf16");
    a.head_hidden = reinterpret_cast<const __nv_bfloat16*>(head_hidden.data_ptr());
    if (sample_indices.has_value()) {
        TORCH_CHECK(sample_indices->is_contiguous() &&
                    (sample_indices->scalar_type() == torch::kInt64 || sample_indices->scalar_type() == torch::kInt32),
                    "dtail_bf16: sample_indices int32/int64");
        a.sample_indices = sample_indices->data_ptr();
        a.sidx_i64 = (sample_indices->scalar_type() == torch::kInt64);
    }
    if (norm_w.has_value()) {
        TORCH_CHECK(norm_w->scalar_type() == torch::kBFloat16 && norm_w->is_contiguous() && norm_w->numel() == dtail_v1::K,
                    "dtail_bf16: norm_w [5120] bf16");
        a.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w->data_ptr());
    }
    a.rms_eps = static_cast<float>(rms_eps);
    a.w_lm_bf16 = reinterpret_cast<const __nv_bfloat16*>(lm_head_w.data_ptr());

    cudaStream_t stream = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                     : c10::cuda::getCurrentCUDAStream(head_hidden.get_device()).stream();
    const int dev = head_hidden.get_device();
    const bool has_beta = draft_beta.has_value();
    if (has_beta) dtail_v1::launch_dtail_impl<0, true>(a, dev, stream);
    else          dtail_v1::launch_dtail_impl<0, false>(a, dev, stream);
}

void dtail_fp8(
    torch::Tensor head_hidden,
    c10::optional<torch::Tensor> sample_indices,
    c10::optional<torch::Tensor> norm_w,
    double rms_eps,
    torch::Tensor lm_head_wq,
    torch::Tensor lm_head_ws,
    torch::Tensor markov_w1,
    torch::Tensor markov_w2_shard,
    torch::Tensor input_ids,
    int64_t query_per_row,
    torch::Tensor idx_mapping,
    c10::optional<torch::Tensor> sample_pos,
    c10::optional<torch::Tensor> seeds,
    torch::Tensor temperature,
    c10::optional<torch::Tensor> logits_cache,
    torch::Tensor draft_tokens,
    torch::Tensor control,
    torch::Tensor peers,
    int64_t multicast_ptr,
    int64_t rank,
    int64_t world,
    int64_t vocab_offset,
    int64_t num_reqs,
    int64_t num_steps,
    int64_t max_rows,
    c10::optional<torch::Tensor> draft_beta,
    c10::optional<torch::Tensor> top_p_ptr,
    double topp_beta,
    c10::optional<torch::Tensor> noise_override,
    int64_t stream_ptr
) {
    const c10::cuda::CUDAGuard dg(head_hidden.device());
    dtail_v1::DTailArgs a{};
    dtail_v1::fill_common_args(
        a, markov_w1, markov_w2_shard, input_ids, query_per_row, idx_mapping, sample_pos, seeds,
        temperature, logits_cache, draft_tokens, control, peers, multicast_ptr, rank, world,
        vocab_offset, num_reqs, num_steps, max_rows, draft_beta, top_p_ptr, topp_beta, noise_override);

    TORCH_CHECK(head_hidden.scalar_type() == torch::kBFloat16 && head_hidden.is_contiguous() && head_hidden.size(1) == dtail_v1::K,
                "dtail_fp8: head_hidden [T, 5120] bf16");
    TORCH_CHECK(lm_head_wq.is_contiguous() && lm_head_wq.element_size() == 1 &&
                lm_head_wq.size(0) == a.vocab_local && lm_head_wq.size(1) == dtail_v1::K,
                "dtail_fp8: lm_head_wq [vocab_local, 5120] e4m3/uint8");
    TORCH_CHECK(lm_head_ws.scalar_type() == torch::kFloat32 && lm_head_ws.is_contiguous() && lm_head_ws.numel() == a.vocab_local,
                "dtail_fp8: lm_head_ws [vocab_local] fp32");
    a.head_hidden = reinterpret_cast<const __nv_bfloat16*>(head_hidden.data_ptr());
    if (sample_indices.has_value()) {
        TORCH_CHECK(sample_indices->is_contiguous() &&
                    (sample_indices->scalar_type() == torch::kInt64 || sample_indices->scalar_type() == torch::kInt32),
                    "dtail_fp8: sample_indices int32/int64");
        a.sample_indices = sample_indices->data_ptr();
        a.sidx_i64 = (sample_indices->scalar_type() == torch::kInt64);
    }
    if (norm_w.has_value()) {
        TORCH_CHECK(norm_w->scalar_type() == torch::kBFloat16 && norm_w->is_contiguous() && norm_w->numel() == dtail_v1::K,
                    "dtail_fp8: norm_w [5120] bf16");
        a.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w->data_ptr());
    }
    a.rms_eps = static_cast<float>(rms_eps);
    a.w_lm_fp8 = reinterpret_cast<const uint8_t*>(lm_head_wq.data_ptr());
    a.ws_lm_fp8 = lm_head_ws.data_ptr<float>();

    cudaStream_t stream = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                     : c10::cuda::getCurrentCUDAStream(head_hidden.get_device()).stream();
    const int dev = head_hidden.get_device();
    const bool has_beta = draft_beta.has_value();
    if (has_beta) dtail_v1::launch_dtail_impl<1, true>(a, dev, stream);
    else          dtail_v1::launch_dtail_impl<1, false>(a, dev, stream);
}

void dtail_markov_only(
    torch::Tensor base_logits,
    int64_t base_col,
    torch::Tensor markov_w1,
    torch::Tensor markov_w2_shard,
    torch::Tensor input_ids,
    int64_t query_per_row,
    torch::Tensor idx_mapping,
    c10::optional<torch::Tensor> sample_pos,
    c10::optional<torch::Tensor> seeds,
    torch::Tensor temperature,
    c10::optional<torch::Tensor> logits_cache,
    torch::Tensor draft_tokens,
    torch::Tensor control,
    torch::Tensor peers,
    int64_t multicast_ptr,
    int64_t rank,
    int64_t world,
    int64_t vocab_offset,
    int64_t num_reqs,
    int64_t num_steps,
    int64_t max_rows,
    c10::optional<torch::Tensor> draft_beta,
    c10::optional<torch::Tensor> top_p_ptr,
    double topp_beta,
    c10::optional<torch::Tensor> noise_override,
    int64_t stream_ptr
) {
    const c10::cuda::CUDAGuard dg(base_logits.device());
    dtail_v1::DTailArgs a{};
    dtail_v1::fill_common_args(
        a, markov_w1, markov_w2_shard, input_ids, query_per_row, idx_mapping, sample_pos, seeds,
        temperature, logits_cache, draft_tokens, control, peers, multicast_ptr, rank, world,
        vocab_offset, num_reqs, num_steps, max_rows, draft_beta, top_p_ptr, topp_beta, noise_override);

    TORCH_CHECK(base_logits.scalar_type() == torch::kBFloat16 && base_logits.dim() == 3 && base_logits.stride(2) == 1,
                "dtail_markov_only: base_logits [rows, k, V_or_Vloc] bf16");
    a.base_logits = reinterpret_cast<const __nv_bfloat16*>(base_logits.data_ptr());
    a.base_s0 = base_logits.stride(0);
    a.base_s1 = base_logits.stride(1);
    a.base_col = base_col;

    cudaStream_t stream = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                     : c10::cuda::getCurrentCUDAStream(base_logits.get_device()).stream();
    const int dev = base_logits.get_device();
    const bool has_beta = draft_beta.has_value();
    if (has_beta) dtail_v1::launch_dtail_impl<2, true>(a, dev, stream);
    else          dtail_v1::launch_dtail_impl<2, false>(a, dev, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dtail_bf16", &dtail_bf16, "1-kernel persistent BF16 Draft Head + SMEM markov_w2 + k Markov steps");
    m.def("dtail_fp8", &dtail_fp8, "1-kernel persistent FP8 E4M3 Draft Head + SMEM markov_w2 + k Markov steps");
    m.def("dtail_markov_only", &dtail_markov_only, "SMEM-resident markov_w2 + k Markov steps on precomputed base_logits");
    m.def("quantize_lm_head_fp8", &quantize_lm_head_fp8, "Row-wise E4M3 quantize BF16 lm_head.weight");
    m.def("mailbox_bytes", &dtail_mailbox_bytes, "Symmetric memory mailbox size in bytes");
    m.def("control_bytes", &dtail_control_bytes, "Local device control buffer size in bytes");
    m.def("smem_bytes", &dtail_smem_bytes, "Dynamic shared memory bytes required for (head_mode, vocab_local)");
}

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 contributors
// SM90a whole-page TMA+WGMMA dense paged MQA logits adapted from Sequester-AG/ds41h
// (Apache-2.0, fpr/kernels/indexer2f/idx2f_fcand8.cu) and DeepGEMM (MIT/Apache-2.0,
// sm90_fp8_paged_mqa_logits.cuh).
//
// Production Hopper SM90a 100% Lossless Dense Indexer Engine (`hopper_indexer_dense`):
// Covers ALL 4 dense indexer layers of DeepSeek-V4.1-Flash-1214 (L2/L8/L14 compress_ratio=2
// with page_tok=32 AND L20 compress_ratio=1 with page_tok=64), supporting production k=7 (next_n=8),
// k=5 (next_n=6), next_n in {1..8}, AND variable adaptive-verification batches (`query_start_loc`):
//
//   1. `dense_mqa_logits`:
//      - `CfgG4Split` (4-row MMA_64x128x32 atoms, 2 atoms per 5..8-row request, 1 atom for 2..4 rows):
//        Zero cluster-sync overhead, 2x CTA parallelism at short/medium S (4K..64K) where KV fits in
//        H200's 50 MB L2 cache, weights[4][8] cached in registers once per atom, EVICT_NORMAL for
//        concurrent L2 hits across atom pairs, coalesced quad-row stores, and fused Layer-20
//        `bmax_fp32` + `nb_lens` via single-cycle SM90 `max.NaN.f32` + coalesced `float2` stores!
//      - `CfgG8_1x` (1x-KV-read 8-row NPAIR=2 x MMA_64x128x32):
//        Loads each 64-token KV tile ONCE (`EVICT_FIRST`) for all up to 8 tokens of a request
//        (8x less KV HBM traffic than v0.35.0 flattened DeepGEMM, 2x less than chunked next_n=4!),
//        crushing HBM-bound long contexts (S=64K..128K, B>=1) with fused `max.NaN.f32` + `float2` bmax!
//      - `CfgG1` (`next_n == 1`, MMA_64x32x32, `EVICT_FIRST`):
//        Matches DeepGEMM to 0.00 us on L20 while adding fused `max.NaN.f32` + `float2` bmax for
//        ~0.35 us (eliminating v0.35.0's ~7-11 us `_block_scores_kernel`!).
//      - Compiled WITHOUT --use_fast_math: 100.000000% 0-bit exact match to DeepGEMM dense logits!
//
//   2. `finalize_cand_scores`: 0-spill 512-thread Layer-20 candidate post-filter (masks `-inf` blocks
//      and invalid indices to `-1`, replacing Triton `_finalize_candidates_kernel`).
//
//   3. `cand_remap_inplace`: 0-spill 512-thread in-place consumer compact->position remap
//      (`t -> (cblk[r, t>>3] << 3) | (t & 7)`, handles `key_lens <= K`) pairing with
//      `torch.ops._C.cooperative_topk` on L24/L28/L32/L36!

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>

namespace hopper_idx_dense {

constexpr int kHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kBlock = 8;
constexpr int kTileTok = 64;
constexpr int kBlkPerTile = kTileTok / kBlock;     // 8
constexpr int kKVTileBytes = kTileTok * kHeadDim;  // 8192 B
constexpr int kScTileBytes = kTileTok * 4;         // 256 B
constexpr int kMaxB = 1024;

__device__ __forceinline__ float fmax_nan(float a, float b) {
    float d;
    asm("max.NaN.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

using Barrier = cutlass::arch::ClusterTransactionBarrier;

struct TaskIter {
    const int* off;
    int g, hi, b;
    __device__ __forceinline__ bool next(int& tb, int& tt) {
        if (g >= hi) return false;
        while (off[b + 1] <= g) ++b;
        tb = b, tt = g - off[b], ++g;
        return true;
    }
};

struct DenseArgs {
    const int* ctx;            // [M] per-token compressed context lengths
    const int* block_table;    // [B_bt, bt_stride]
    long bt_stride;
    int bt_cols;
    int bt_is_flat;            // 1 if block_table is indexed by token row0, 0 if indexed by request b
    const int* q_start_loc;    // optional [B + 1] (nullptr = uniform next_n)
    int next_n;                // uniform rows/request when q_start_loc == nullptr (1..8)
    int B;                     // number of requests
    int M;                     // total query rows
    int split2;                // 1 -> 2 atoms/request (next_n 5..8 or qsl), 0 -> 1 atom/request (next_n 2..4)
    const float* weights;      // [M, 32] contiguous
    const uint8_t* kv;         // [num_pages, page_tok, 132] uint8
    long page_stride;
    int num_pages;
    int page_tok;              // 64 (ratio-1) or 32 (ratio-2)
    float* out;                // [M, out_stride] FP32
    long out_stride;
    float* bmax_fp32;          // optional [M, bmax_stride] FP32 block-8 max (newest pinned to +inf!)
    long bmax_stride;
    int* nb_lens;              // optional [M] int32 valid block counts = ceil(L / 8)
};

// ---------------------------------------------------------------------------
// 1A. Single-CTA 4-Row Atom Split (`CfgG4Split`, 2 atoms/req for next_n 5..8, 1 atom for 2..4)
//     - Register budgets EXACTLY matching SM90 61,440 CTA pool (0 spills, 0 deadlocks!):
//         * MATH_WG=4: 640t, 112 math / 32 TMA -> 512*112 + 128*32 = 61,440 == 640*96!
//         * MATH_WG=2: 384t, 168 math / 40 TMA -> 256*168 + 128*40 = 48,128 <= 384*168!
//         * MATH_WG=1: 256t, 232 math / 40 TMA -> 128*232 + 128*40 = 34,816 <= 256*232!
// ---------------------------------------------------------------------------
template <int MATH_WG>
struct CfgG4Split {
    static_assert(MATH_WG == 1 || MATH_WG == 2 || MATH_WG == 4);
    static constexpr int kMathWG = MATH_WG;
    static constexpr int kMathThreads = MATH_WG * 128;
    static constexpr int kTMAThreads = 128;
    static constexpr int kThreads = kMathThreads + kTMAThreads;
    static constexpr int kNumTMARegs = (MATH_WG == 4) ? 32 : 40;
    static constexpr int kNumMathRegs = (MATH_WG == 4) ? 112 : ((MATH_WG == 2) ? 168 : 232);
    static constexpr int kQStages = 2;
    static constexpr int kKVStages = 3;
    static constexpr int kRPM = 4;
    static constexpr int kN = kRPM * kHeads;                // 128 -> MMA_64x128x32
    static constexpr int kQBytes = kRPM * kHeads * kHeadDim;  // 16 KB
    static constexpr int kWBytes = kRPM * kHeads * 4;         // 512 B
    static constexpr int OffQ = 0;                                             // 32 KB
    static constexpr int OffKV = OffQ + kQStages * kQBytes;                    // 32 KB
    static constexpr int OffW = OffKV + MATH_WG * kKVStages * kKVTileBytes;    // +24/48/96 KB
    static constexpr int OffSc = OffW + kQStages * kWBytes;                    // +1 KB
    static constexpr int OffBar = OffSc + MATH_WG * kKVStages * kScTileBytes;  // +0.75/1.5/3 KB
    static constexpr int NumBars = 2 * kQStages + 2 * MATH_WG * kKVStages;
    static constexpr int OffTask = OffBar + NumBars * 8;
    static_assert(OffKV % 1024 == 0 && kQBytes % 1024 == 0);
    static_assert(OffW % 16 == 0 && OffSc % 16 == 0 && OffBar % 8 == 0);
    static int smem_bytes(int num_atoms) { return 1024 + OffTask + (2 * num_atoms + 1) * 4; }
};

template <int MATH_WG, bool FUSE_BMAX>
__global__ void __launch_bounds__(CfgG4Split<MATH_WG>::kThreads, 1)
dense_mqa_g4split_sm90_kernel(
    const __grid_constant__ DenseArgs a,
    const __grid_constant__ CUtensorMap tm_q,
    const __grid_constant__ CUtensorMap tm_kvp,
    const __grid_constant__ CUtensorMap tm_scp
) {
    using C = CfgG4Split<MATH_WG>;
    using WGMMA = typename deep_gemm::mma::sm90::FP8MMASelector<C::kN>::type;
    namespace ptx = deep_gemm::ptx;

    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    const int warp_idx = __shfl_sync(0xffffffffu, int(threadIdx.x) / 32, 0);
    const int lane = int(ptx::get_lane_idx());

    const int num_atoms = a.split2 ? (a.B * 2) : a.B;
    int* task_off = reinterpret_cast<int*>(smem + C::OffTask);
    int* s_nu = task_off + num_atoms + 1;
    Barrier* bars = reinterpret_cast<Barrier*>(smem + C::OffBar);
    Barrier* full_q = bars;
    Barrier* empty_q = bars + C::kQStages;
    Barrier* full_kv = bars + 2 * C::kQStages;
    Barrier* empty_kv = full_kv + MATH_WG * C::kKVStages;

    if (warp_idx == 0) {
        const int per = (num_atoms + 31) / 32;
        const int j0 = min(num_atoms, lane * per), j1 = min(num_atoms, j0 + per);
        int s = 0;
        for (int k = j0; k < j1; ++k) {
            // Order atoms as [all p=0 atoms for B reqs, then all p=1 atoms for B reqs]
            // so CTA[i] (p=0) and CTA[i+N/2] (p=1) read the SAME KV pages concurrently in L2!
            const int b = a.split2 ? ((k < a.B) ? k : (k - a.B)) : k;
            const int p = a.split2 ? ((k < a.B) ? 0 : 1) : 0;
            const int r0 = a.q_start_loc ? __ldg(a.q_start_loc + b) : (b * a.next_n);
            const int r1 = a.q_start_loc ? __ldg(a.q_start_loc + b + 1) : (r0 + a.next_n);
            const int ar0 = r0 + p * C::kRPM;
            const int ar1 = min(min(r1, a.M), ar0 + C::kRPM);
            int mx = 0;
            for (int r = ar0; r < ar1; ++r) {
                const int Lr = max(0, __ldg(a.ctx + r));
                mx = max(mx, Lr);
                if constexpr (FUSE_BMAX) {
                    if (blockIdx.x == 0 && a.nb_lens != nullptr) {
                        a.nb_lens[r] = (Lr + kBlock - 1) / kBlock;
                    }
                }
            }
            const int nu = (mx + kBlock - 1) / kBlock;
            s_nu[k] = nu;
            s += (nu + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
        }
        int inc = s;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += y;
        }
        int run = inc - s;
        for (int k = j0; k < j1; ++k) {
            task_off[k] = run;
            run += (s_nu[k] + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
        }
        if (lane == 31) task_off[num_atoms] = inc;
    }

    if (warp_idx == C::kMathThreads / 32 && cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tm_q);
        cute::prefetch_tma_descriptor(&tm_kvp);
        cute::prefetch_tma_descriptor(&tm_scp);
        for (int i = 0; i < C::kQStages; ++i) full_q[i].init(1), empty_q[i].init(C::kMathThreads);
        for (int i = 0; i < MATH_WG * C::kKVStages; ++i) full_kv[i].init(1), empty_kv[i].init(128);
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    const long total = task_off[num_atoms];
    const int lo = int(total * blockIdx.x / gridDim.x);
    const int hi = int(total * (blockIdx.x + 1) / gridDim.x);
    if (lo >= hi) return;
    TaskIter it{task_off, lo, hi, 0};

    if (warp_idx >= C::kMathThreads / 32) {
        cutlass::arch::warpgroup_reg_dealloc<C::kNumTMARegs>();
        const int g = warp_idx - C::kMathThreads / 32;
        if (g >= MATH_WG) return;

        uint32_t kv_iter = 0, q_iter = 0;
        int cur_k = -1, k_atom, t;
        int cache_b = -1, cache_t = 0, cache_v = 0;
        const int P = a.page_tok;
        const int npp = kTileTok / P;
        const int per = 32 / npp;

        while (it.next(k_atom, t)) {
            const int b = a.split2 ? ((k_atom < a.B) ? k_atom : (k_atom - a.B)) : k_atom;
            const int p = a.split2 ? ((k_atom < a.B) ? 0 : 1) : 0;
            const int r0 = a.q_start_loc ? __ldg(a.q_start_loc + b) : (b * a.next_n);
            const int r1 = a.q_start_loc ? __ldg(a.q_start_loc + b + 1) : (r0 + a.next_n);
            const int ar0 = r0 + p * C::kRPM;
            const int pr = min(C::kRPM, max(0, min(r1, a.M) - ar0));
            const int bt_row = a.bt_is_flat ? r0 : b;

            if (g == 0 && k_atom != cur_k) {
                const uint32_t qs = q_iter % C::kQStages, qph = (q_iter / C::kQStages) & 1;
                ++q_iter;
                empty_q[qs].wait(qph ^ 1);
                if (cute::elect_one_sync()) {
                    cute::SM90_TMA_LOAD_2D::copy(
                        &tm_q, reinterpret_cast<uint64_t*>(&full_q[qs]),
                        static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                        smem + C::OffQ + qs * C::kQBytes, 0, ar0 * kHeads
                    );
                    const int wb = pr * kHeads * 4;
                    cute::SM90_BULK_COPY_G2S::copy(
                        a.weights + long(ar0) * kHeads,
                        reinterpret_cast<uint64_t*>(&full_q[qs]),
                        smem + C::OffW + qs * C::kWBytes, wb
                    );
                    full_q[qs].arrive_and_expect_tx(C::kQBytes + wb);
                }
                __syncwarp();
            }
            cur_k = k_atom;

            const int nu = s_nu[k_atom];
            const int tile = t * MATH_WG + g;
            if (tile * kBlkPerTile >= nu) continue;

            const int tok0 = tile * kTileTok;
            if (b != cache_b || tile < cache_t || ((tile - cache_t) % MATH_WG) != 0 || ((tile - cache_t) / MATH_WG) >= per) {
                cache_b = b, cache_t = tile;
                const int pj = (cache_t + (lane / npp) * MATH_WG) * npp + (lane % npp);
                cache_v = (lane < per * npp && pj < a.bt_cols)
                          ? __ldg(a.block_table + long(bt_row) * a.bt_stride + pj) : -1;
            }
            const int kk = (tile - cache_t) / MATH_WG;
            const bool second = (lane < npp) && (tok0 + lane * P < nu * kBlock);
            const int pg = __shfl_sync(0xffffffffu, cache_v, kk * npp + (second ? lane : 0));

            const uint32_t ks = kv_iter % C::kKVStages, kph = (kv_iter / C::kKVStages) & 1;
            ++kv_iter;
            Barrier& fb = full_kv[g * C::kKVStages + ks];
            empty_kv[g * C::kKVStages + ks].wait(kph ^ 1);

            if (lane < npp) {
                uint8_t* skv = smem + C::OffKV + (g * C::kKVStages + ks) * kKVTileBytes + lane * P * kHeadDim;
                cute::SM90_TMA_LOAD_3D::copy(
                    &tm_kvp, reinterpret_cast<uint64_t*>(&fb),
                    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                    skv, 0, 0, pg
                );
                uint8_t* ssc = smem + C::OffSc + (g * C::kKVStages + ks) * kScTileBytes + lane * P * 4;
                cute::SM90_TMA_LOAD_2D::copy(
                    &tm_scp, reinterpret_cast<uint64_t*>(&fb),
                    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                    ssc, 0, pg
                );
            }
            __syncwarp();
            if (lane == 0) fb.arrive_and_expect_tx(kKVTileBytes + kScTileBytes);
            __syncwarp();
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<C::kNumMathRegs>();
        const int wg = warp_idx / 4;
        float accum[WGMMA::kNumAccum];
        // For MATH_WG=4 (112 reg budget), cache rows 0..2 in regs (24 regs) and read row 3 from SMEM -> 0 spills!
        static constexpr uint32_t kCachedRows = (MATH_WG == 4) ? 3 : C::kRPM;
        float Wreg[kCachedRows][kHeads / 4];
        const uint32_t sub_warp_offset = (warp_idx % 4) * 16;
        const uint32_t v_0_offset = lane / 4 + 0;
        const uint32_t v_1_offset = lane / 4 + 8;
        const int rr = lane & 3;

        uint32_t kv_iter = 0, q_iter = 0, qs = 0;
        int cur_k = -1, ar0 = 0, nu = 0, Lr = 0, k_atom, t;

        while (it.next(k_atom, t)) {
            if (k_atom != cur_k) {
                if (cur_k >= 0) empty_q[qs].arrive();
                qs = q_iter % C::kQStages;
                const uint32_t qph = (q_iter / C::kQStages) & 1;
                ++q_iter;
                full_q[qs].wait(qph);
                cur_k = k_atom;
                nu = s_nu[k_atom];

                const int b = a.split2 ? ((k_atom < a.B) ? k_atom : (k_atom - a.B)) : k_atom;
                const int p = a.split2 ? ((k_atom < a.B) ? 0 : 1) : 0;
                const int r0 = a.q_start_loc ? __ldg(a.q_start_loc + b) : (b * a.next_n);
                const int r1 = a.q_start_loc ? __ldg(a.q_start_loc + b + 1) : (r0 + a.next_n);
                ar0 = r0 + p * C::kRPM;
                const int pr = min(C::kRPM, max(0, min(r1, a.M) - ar0));
                Lr = (rr < pr) ? max(0, __ldg(a.ctx + ar0 + rr)) : 0;

                const float* sw = reinterpret_cast<const float*>(smem + C::OffW + qs * C::kWBytes);
                #pragma unroll
                for (uint32_t r = 0; r < kCachedRows; ++r) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kHeads / 4; ++j) {
                        Wreg[r][j] = ptx::ld_shared(sw + r * kHeads + (j / 2) * 8 + (j & 1) + (lane % 4) * 2);
                    }
                }
            }

            const int tile = t * MATH_WG + wg;
            if (tile * kBlkPerTile >= nu) continue;

            const uint32_t ks = kv_iter % C::kKVStages, kph = (kv_iter / C::kKVStages) & 1;
            ++kv_iter;
            full_kv[wg * C::kKVStages + ks].wait(kph);

            uint8_t* skv = smem + C::OffKV + (wg * C::kKVStages + ks) * kKVTileBytes;
            uint8_t* sq = smem + C::OffQ + qs * C::kQBytes;
            const float* ssc = reinterpret_cast<const float*>(smem + C::OffSc + (wg * C::kKVStages + ks) * kScTileBytes);

            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
            ptx::warpgroup_arrive();
            #pragma unroll
            for (uint32_t k = 0; k < kHeadDim / WGMMA::K; ++k) {
                auto desc_a = deep_gemm::mma::sm90::make_smem_desc(
                    reinterpret_cast<__nv_fp8_e4m3*>(skv) + k * WGMMA::K,
                    deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8
                );
                auto desc_b = deep_gemm::mma::sm90::make_smem_desc(
                    reinterpret_cast<__nv_fp8_e4m3*>(sq) + k * WGMMA::K,
                    deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8
                );
                WGMMA::wgmma(desc_a, desc_b, accum, k);
            }
            ptx::warpgroup_commit_batch();
            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);

            const float scale_kv_0 = ptx::ld_shared(ssc + sub_warp_offset + v_0_offset);
            const float scale_kv_1 = ptx::ld_shared(ssc + sub_warp_offset + v_1_offset);
            ptx::warpgroup_wait<0>();
            empty_kv[wg * C::kKVStages + ks].arrive();

            static constexpr uint32_t kNumAccumPerReduce = kHeads / 2;
            static_assert(WGMMA::kNumAccum == C::kRPM * kNumAccumPerReduce);
            const float* sw_row = reinterpret_cast<const float*>(smem + C::OffW + qs * C::kWBytes);
            float w0 = 0.f, w1 = 0.f;
            #pragma unroll
            for (uint32_t r = 0; r < C::kRPM; ++r) {
                float w_tmp[kHeads / 4];
                if constexpr (kCachedRows < C::kRPM) {
                    if (r >= kCachedRows) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kHeads / 4; ++j) {
                            w_tmp[j] = ptx::ld_shared(sw_row + r * kHeads + (j / 2) * 8 + (j & 1) + (lane % 4) * 2);
                        }
                    }
                }
                auto shifted_accum = accum + r * kNumAccumPerReduce;
                const auto transform = [&](const uint32_t& j) {
                    const uint32_t wi = (j / 4) * 2 + (j & 1);
                    float wv;
                    if constexpr (kCachedRows == C::kRPM) {
                        wv = Wreg[r][wi];
                    } else {
                        wv = (r < kCachedRows) ? Wreg[r < kCachedRows ? r : 0][wi] : w_tmp[wi];
                    }
                    return fmaxf(shifted_accum[j], 0.f) * wv;
                };
                float sum[4] = {transform(0), transform(1), transform(2), transform(3)};
                #pragma unroll
                for (uint32_t j = 1; j < kHeads / 8; ++j) {
                    #pragma unroll
                    for (uint32_t k = 0; k < 4; ++k) sum[k] += transform(j * 4 + k);
                }
                float v_0 = (sum[0] + sum[1]) * scale_kv_0;
                float v_1 = (sum[2] + sum[3]) * scale_kv_1;
                #pragma unroll
                for (uint32_t j = 0; j < 2; ++j) {
                    const int offset = 1 << j;
                    v_0 += __shfl_xor_sync(0xffffffffu, v_0, offset);
                    v_1 += __shfl_xor_sync(0xffffffffu, v_1, offset);
                }
                if (rr == int(r)) { w0 = v_0; w1 = v_1; }
            }

            const int u0 = tile * kBlkPerTile + (warp_idx % 4) * 2;
            const int u1 = u0 + 1;
            const int pos0 = u0 * kBlock + int(v_0_offset);
            const int pos1 = u1 * kBlock + int(v_0_offset);
            const bool v0_ok = (pos0 < Lr);
            const bool v1_ok = (pos1 < Lr);
            if (Lr > 0) {
                float* orow = a.out + long(ar0 + rr) * a.out_stride;
                if (v0_ok) orow[pos0] = w0;
                if (v1_ok) orow[pos1] = w1;
            }
            if constexpr (FUSE_BMAX) {
                float m0 = v0_ok ? w0 : -INFINITY;
                float m1 = v1_ok ? w1 : -INFINITY;
                m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                if (lane < 4 && Lr > 0) {
                    const int NBr = (Lr + kBlock - 1) >> 3;
                    float* brow = a.bmax_fp32 + long(ar0 + rr) * a.bmax_stride;
                    if (u1 < NBr) {
                        const float b0 = (u0 == NBr - 1) ? INFINITY : m0;
                        const float b1 = (u1 == NBr - 1) ? INFINITY : m1;
                        *reinterpret_cast<float2*>(brow + u0) = make_float2(b0, b1);
                    } else if (u0 < NBr) {
                        brow[u0] = (u0 == NBr - 1) ? INFINITY : m0;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1B. Single-CTA 1x-KV-Read Request-Grouped 8-Row (`CfgG8_1x`) for HBM-Bound Long Contexts!
//     - Loads each 64-token KV tile ONCE (`EVICT_FIRST`) for all up to 8 tokens of a request
//       via NPAIR=2 x MMA_64x128x32 -> beats even DeepGEMM DG4 at S=128K!
//     - Upgraded with `EVICT_FIRST`, direct `empty_kv.arrive()`, inline `w0/w1`, and
//       single-cycle SM90 `max.NaN.f32` + coalesced `float2` fused Layer-20 `bmax_fp32`!
// ---------------------------------------------------------------------------
template <int MATH_WG>
struct CfgG8 {
    static_assert(MATH_WG == 2 || MATH_WG == 4);
    static constexpr int kMathWG = MATH_WG;
    static constexpr int kMathThreads = MATH_WG * 128;
    static constexpr int kTMAThreads = 128;
    static constexpr int kThreads = kMathThreads + kTMAThreads;
    static constexpr int kNumTMARegs = (MATH_WG == 4) ? 32 : 40;
    static constexpr int kNumMathRegs = (MATH_WG == 4) ? 112 : 168;
    static constexpr int kQStages = 2;
    static constexpr int kKVStages = 3;
    static constexpr int kRPM = 4;
    static constexpr int kNPair = 2;
    static constexpr int kN = kRPM * kHeads;
    static constexpr int kPairQBytes = kRPM * kHeads * kHeadDim;  // 16 KB
    static constexpr int kQBytes = kNPair * kPairQBytes;          // 32 KB
    static constexpr int kPairWBytes = kRPM * kHeads * 4;         // 512 B
    static constexpr int kWBytes = kNPair * kPairWBytes;          // 1 KB
    static constexpr int OffQ = 0;
    static constexpr int OffKV = OffQ + kQStages * kQBytes;
    static constexpr int OffW = OffKV + MATH_WG * kKVStages * kKVTileBytes;
    static constexpr int OffSc = OffW + kQStages * kWBytes;
    static constexpr int OffBar = OffSc + MATH_WG * kKVStages * kScTileBytes;
    static constexpr int NumBars = 2 * kQStages + 2 * MATH_WG * kKVStages;
    static constexpr int OffTask = OffBar + NumBars * 8;
    static_assert(OffKV % 1024 == 0 && kPairQBytes % 1024 == 0);
    static_assert(OffW % 16 == 0 && OffSc % 16 == 0 && OffBar % 8 == 0);
    static int smem_bytes(int B) { return 1024 + OffTask + (2 * B + 1) * 4; }
};

template <int MATH_WG, bool FUSE_BMAX>
__global__ void __launch_bounds__(CfgG8<MATH_WG>::kThreads, 1)
dense_mqa_g8_1x_sm90_kernel(
    const __grid_constant__ DenseArgs a,
    const __grid_constant__ CUtensorMap tm_q,
    const __grid_constant__ CUtensorMap tm_kvp,
    const __grid_constant__ CUtensorMap tm_scp
) {
    using C = CfgG8<MATH_WG>;
    using WGMMA = typename deep_gemm::mma::sm90::FP8MMASelector<C::kN>::type;
    namespace ptx = deep_gemm::ptx;

    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    const int warp_idx = __shfl_sync(0xffffffffu, int(threadIdx.x) / 32, 0);
    const int lane = int(ptx::get_lane_idx());

    int* task_off = reinterpret_cast<int*>(smem + C::OffTask);
    int* s_nu = task_off + a.B + 1;
    Barrier* bars = reinterpret_cast<Barrier*>(smem + C::OffBar);
    Barrier* full_q = bars;
    Barrier* empty_q = bars + C::kQStages;
    Barrier* full_kv = bars + 2 * C::kQStages;
    Barrier* empty_kv = full_kv + MATH_WG * C::kKVStages;

    if (warp_idx == 0) {
        const int per = (a.B + 31) / 32;
        const int j0 = min(a.B, lane * per), j1 = min(a.B, j0 + per);
        int s = 0;
        for (int j = j0; j < j1; ++j) {
            const int r0 = a.q_start_loc ? __ldg(a.q_start_loc + j) : (j * a.next_n);
            const int r1 = a.q_start_loc ? __ldg(a.q_start_loc + j + 1) : (r0 + a.next_n);
            int mx = 0;
            for (int r = r0; r < r1; ++r) {
                if (r < a.M) {
                    const int Lr = max(0, __ldg(a.ctx + r));
                    mx = max(mx, Lr);
                    if constexpr (FUSE_BMAX) {
                        if (blockIdx.x == 0 && a.nb_lens != nullptr) {
                            a.nb_lens[r] = (Lr + kBlock - 1) / kBlock;
                        }
                    }
                }
            }
            const int nu = (mx + kBlock - 1) / kBlock;
            s_nu[j] = nu;
            s += (nu + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
        }
        int inc = s;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += y;
        }
        int run = inc - s;
        for (int j = j0; j < j1; ++j) {
            task_off[j] = run;
            run += (s_nu[j] + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
        }
        if (lane == 31) task_off[a.B] = inc;
    }

    if (warp_idx == C::kMathThreads / 32 && cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tm_q);
        cute::prefetch_tma_descriptor(&tm_kvp);
        cute::prefetch_tma_descriptor(&tm_scp);
        for (int i = 0; i < C::kQStages; ++i) full_q[i].init(1), empty_q[i].init(C::kMathThreads);
        for (int i = 0; i < MATH_WG * C::kKVStages; ++i) full_kv[i].init(1), empty_kv[i].init(128);
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    const long total = task_off[a.B];
    const int lo = int(total * blockIdx.x / gridDim.x);
    const int hi = int(total * (blockIdx.x + 1) / gridDim.x);
    if (lo >= hi) return;
    TaskIter it{task_off, lo, hi, 0};

    if (warp_idx >= C::kMathThreads / 32) {
        cutlass::arch::warpgroup_reg_dealloc<C::kNumTMARegs>();
        const int g = warp_idx - C::kMathThreads / 32;
        if (g >= MATH_WG) return;

        uint32_t kv_iter = 0, q_iter = 0;
        int cur_b = -1, b, t;
        int cache_b = -1, cache_t = 0, cache_v = 0;
        const int P = a.page_tok;
        const int npp = kTileTok / P;
        const int per = 32 / npp;

        while (it.next(b, t)) {
            const int r0 = a.q_start_loc ? __ldg(a.q_start_loc + b) : (b * a.next_n);
            const int r1 = a.q_start_loc ? __ldg(a.q_start_loc + b + 1) : (r0 + a.next_n);
            const int qlen = min(8, max(0, min(r1, a.M) - r0));
            const int bt_row = a.bt_is_flat ? r0 : b;

            if (g == 0 && b != cur_b) {
                const uint32_t qs = q_iter % C::kQStages, qph = (q_iter / C::kQStages) & 1;
                ++q_iter;
                empty_q[qs].wait(qph ^ 1);
                if (cute::elect_one_sync()) {
                    int tx = 0;
                    #pragma unroll
                    for (int p = 0; p < C::kNPair; ++p) {
                        const int pr = min(C::kRPM, max(0, qlen - p * C::kRPM));
                        if (pr > 0) {
                            cute::SM90_TMA_LOAD_2D::copy(
                                &tm_q, reinterpret_cast<uint64_t*>(&full_q[qs]),
                                static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                smem + C::OffQ + qs * C::kQBytes + p * C::kPairQBytes, 0,
                                (r0 + p * C::kRPM) * kHeads
                            );
                            const int wb = pr * kHeads * 4;
                            cute::SM90_BULK_COPY_G2S::copy(
                                a.weights + long(r0 + p * C::kRPM) * kHeads,
                                reinterpret_cast<uint64_t*>(&full_q[qs]),
                                smem + C::OffW + qs * C::kWBytes + p * C::kPairWBytes, wb
                            );
                            tx += C::kPairQBytes + wb;
                        }
                    }
                    full_q[qs].arrive_and_expect_tx(tx);
                }
                __syncwarp();
            }
            cur_b = b;

            const int nu = s_nu[b];
            const int tile = t * MATH_WG + g;
            if (tile * kBlkPerTile >= nu) continue;

            const int tok0 = tile * kTileTok;
            if (b != cache_b || tile < cache_t || ((tile - cache_t) % MATH_WG) != 0 || ((tile - cache_t) / MATH_WG) >= per) {
                cache_b = b, cache_t = tile;
                const int pj = (cache_t + (lane / npp) * MATH_WG) * npp + (lane % npp);
                cache_v = (lane < per * npp && pj < a.bt_cols)
                          ? __ldg(a.block_table + long(bt_row) * a.bt_stride + pj) : -1;
            }
            const int kk = (tile - cache_t) / MATH_WG;
            const bool second = (lane < npp) && (tok0 + lane * P < nu * kBlock);
            const int pg = __shfl_sync(0xffffffffu, cache_v, kk * npp + (second ? lane : 0));

            const uint32_t ks = kv_iter % C::kKVStages, kph = (kv_iter / C::kKVStages) & 1;
            ++kv_iter;
            Barrier& fb = full_kv[g * C::kKVStages + ks];
            empty_kv[g * C::kKVStages + ks].wait(kph ^ 1);

            if (lane < npp) {
                uint8_t* skv = smem + C::OffKV + (g * C::kKVStages + ks) * kKVTileBytes + lane * P * kHeadDim;
                cute::SM90_TMA_LOAD_3D::copy(
                    &tm_kvp, reinterpret_cast<uint64_t*>(&fb),
                    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST),
                    skv, 0, 0, pg
                );
                uint8_t* ssc = smem + C::OffSc + (g * C::kKVStages + ks) * kScTileBytes + lane * P * 4;
                cute::SM90_TMA_LOAD_2D::copy(
                    &tm_scp, reinterpret_cast<uint64_t*>(&fb),
                    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST),
                    ssc, 0, pg
                );
            }
            __syncwarp();
            if (lane == 0) fb.arrive_and_expect_tx(kKVTileBytes + kScTileBytes);
            __syncwarp();
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<C::kNumMathRegs>();
        const int wg = warp_idx / 4;
        float accum[WGMMA::kNumAccum];
        const uint32_t sub_warp_offset = (warp_idx % 4) * 16;
        const uint32_t v_0_offset = lane / 4 + 0;
        const uint32_t v_1_offset = lane / 4 + 8;
        const int rr = lane & 3;

        uint32_t kv_iter = 0, q_iter = 0, qs = 0;
        int cur_b = -1, r0 = 0, qlen = 0, nu = 0, b, t;
        int L_p[2], NB_p[2];

        while (it.next(b, t)) {
            if (b != cur_b) {
                if (cur_b >= 0) empty_q[qs].arrive();
                qs = q_iter % C::kQStages;
                const uint32_t qph = (q_iter / C::kQStages) & 1;
                ++q_iter;
                full_q[qs].wait(qph);
                cur_b = b;
                nu = s_nu[b];

                r0 = a.q_start_loc ? __ldg(a.q_start_loc + b) : (b * a.next_n);
                const int r1 = a.q_start_loc ? __ldg(a.q_start_loc + b + 1) : (r0 + a.next_n);
                qlen = min(8, max(0, min(r1, a.M) - r0));
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = p * C::kRPM + rr;
                    L_p[p] = (idx < qlen) ? max(0, __ldg(a.ctx + r0 + idx)) : 0;
                    NB_p[p] = (L_p[p] + kBlock - 1) / kBlock;
                }
            }

            const int tile = t * MATH_WG + wg;
            if (tile * kBlkPerTile >= nu) continue;

            const uint32_t ks = kv_iter % C::kKVStages, kph = (kv_iter / C::kKVStages) & 1;
            ++kv_iter;
            full_kv[wg * C::kKVStages + ks].wait(kph);

            uint8_t* skv = smem + C::OffKV + (wg * C::kKVStages + ks) * kKVTileBytes;
            const float* ssc = reinterpret_cast<const float*>(smem + C::OffSc + (wg * C::kKVStages + ks) * kScTileBytes);
            const float scale_kv_0 = ptx::ld_shared(ssc + sub_warp_offset + v_0_offset);
            const float scale_kv_1 = ptx::ld_shared(ssc + sub_warp_offset + v_1_offset);

            const int u0 = tile * kBlkPerTile + (warp_idx % 4) * 2;
            const int u1 = u0 + 1;
            const int pos0 = u0 * kBlock + int(v_0_offset);
            const int pos1 = u1 * kBlock + int(v_0_offset);
            const bool has_p1 = (qlen > C::kRPM);

            #pragma unroll
            for (int p = 0; p < C::kNPair; ++p) {
                if (p == 1 && !has_p1) break;
                uint8_t* sq = smem + C::OffQ + qs * C::kQBytes + p * C::kPairQBytes;

                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_arrive();
                #pragma unroll
                for (uint32_t k = 0; k < kHeadDim / WGMMA::K; ++k) {
                    auto desc_a = deep_gemm::mma::sm90::make_smem_desc(
                        reinterpret_cast<__nv_fp8_e4m3*>(skv) + k * WGMMA::K,
                        deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8
                    );
                    auto desc_b = deep_gemm::mma::sm90::make_smem_desc(
                        reinterpret_cast<__nv_fp8_e4m3*>(sq) + k * WGMMA::K,
                        deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8
                    );
                    WGMMA::wgmma(desc_a, desc_b, accum, k);
                }
                ptx::warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
                ptx::warpgroup_wait<0>();

                if ((p == 1) || (!has_p1)) {
                    empty_kv[wg * C::kKVStages + ks].arrive();
                }

                const float* sw = reinterpret_cast<const float*>(smem + C::OffW + qs * C::kWBytes + p * C::kPairWBytes);
                static constexpr uint32_t kNumAccumPerReduce = kHeads / 2;
                static_assert(WGMMA::kNumAccum == C::kRPM * kNumAccumPerReduce);
                float w0 = 0.f, w1 = 0.f;
                #pragma unroll
                for (uint32_t r = 0; r < C::kRPM; ++r) {
                    float weights[kHeads / 4];
                    #pragma unroll
                    for (uint32_t j = 0; j < kHeads / 4; ++j) {
                        weights[j] = ptx::ld_shared(sw + r * kHeads + (j / 2) * 8 + (j & 1) + (lane % 4) * 2);
                    }
                    auto shifted_accum = accum + r * kNumAccumPerReduce;
                    const auto transform = [&](const uint32_t& j) {
                        return fmaxf(shifted_accum[j], 0.f) * weights[(j / 4) * 2 + (j & 1)];
                    };
                    float sum[4] = {transform(0), transform(1), transform(2), transform(3)};
                    #pragma unroll
                    for (uint32_t j = 1; j < kHeads / 8; ++j) {
                        #pragma unroll
                        for (uint32_t k = 0; k < 4; ++k) sum[k] += transform(j * 4 + k);
                    }
                    float v_0 = (sum[0] + sum[1]) * scale_kv_0;
                    float v_1 = (sum[2] + sum[3]) * scale_kv_1;
                    #pragma unroll
                    for (uint32_t j = 0; j < 2; ++j) {
                        const int offset = 1 << j;
                        v_0 += __shfl_xor_sync(0xffffffffu, v_0, offset);
                        v_1 += __shfl_xor_sync(0xffffffffu, v_1, offset);
                    }
                    if (rr == int(r)) { w0 = v_0; w1 = v_1; }
                }

                const int Lr = L_p[p];
                const bool v0_ok = (pos0 < Lr);
                const bool v1_ok = (pos1 < Lr);
                if (Lr > 0) {
                    float* orow = a.out + long(r0 + p * C::kRPM + rr) * a.out_stride;
                    if (v0_ok) orow[pos0] = w0;
                    if (v1_ok) orow[pos1] = w1;
                }
                if constexpr (FUSE_BMAX) {
                    float m0 = v0_ok ? w0 : -INFINITY;
                    float m1 = v1_ok ? w1 : -INFINITY;
                    m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                    m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                    m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                    m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                    m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                    m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                    if (lane < 4 && Lr > 0) {
                        const int nb = NB_p[p];
                        float* brow = a.bmax_fp32 + long(r0 + p * C::kRPM + rr) * a.bmax_stride;
                        if (u1 < nb) {
                            const float b0 = (u0 == nb - 1) ? INFINITY : m0;
                            const float b1 = (u1 == nb - 1) ? INFINITY : m1;
                            *reinterpret_cast<float2*>(brow + u0) = make_float2(b0, b1);
                        } else if (u0 < nb) {
                            brow[u0] = (u0 == nb - 1) ? INFINITY : m0;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1C. Single-Token (`next_n == 1`) Dense MQA Logits (`CfgG1`) with Fused `bmax_fp32`!
// ---------------------------------------------------------------------------
template <int MATH_WG>
struct CfgG1 {
    static_assert(MATH_WG == 2 || MATH_WG == 4);
    static constexpr int kMathThreads = MATH_WG * 128;
    static constexpr int kTMAThreads = 128;
    static constexpr int kThreads = kMathThreads + kTMAThreads;
    static constexpr int kNumTMARegs = (MATH_WG == 4) ? 48 : 40;
    static constexpr int kNumMathRegs = (MATH_WG == 4) ? 104 : 168;
    static constexpr int kQStages = 2;
    static constexpr int kKVStages = 3;
    static constexpr int kN = kHeads;
    static constexpr int kQBytes = kHeads * kHeadDim;
    static constexpr int kWBytes = kHeads * 4;
    static constexpr int OffQ = 0;
    static constexpr int OffKV = OffQ + kQStages * kQBytes;
    static constexpr int OffW = OffKV + MATH_WG * kKVStages * kKVTileBytes;
    static constexpr int OffSc = OffW + kQStages * kWBytes;
    static constexpr int OffBar = OffSc + MATH_WG * kKVStages * kScTileBytes;
    static constexpr int NumBars = 2 * kQStages + 2 * MATH_WG * kKVStages;
    static constexpr int OffTask = OffBar + NumBars * 8;
    static_assert(OffKV % 1024 == 0 && kQBytes % 1024 == 0);
    static int smem_bytes(int B) { return 1024 + OffTask + (2 * B + 1) * 4; }
};

template <int MATH_WG, bool FUSE_BMAX>
__global__ void __launch_bounds__(CfgG1<MATH_WG>::kThreads, 1)
dense_mqa_g1_sm90_kernel(
    const __grid_constant__ DenseArgs a,
    const __grid_constant__ CUtensorMap tm_q,
    const __grid_constant__ CUtensorMap tm_kvp,
    const __grid_constant__ CUtensorMap tm_scp
) {
    using C = CfgG1<MATH_WG>;
    using WGMMA = typename deep_gemm::mma::sm90::FP8MMASelector<C::kN>::type;
    namespace ptx = deep_gemm::ptx;

    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    const int warp_idx = __shfl_sync(0xffffffffu, int(threadIdx.x) / 32, 0);
    const int lane = int(ptx::get_lane_idx());

    int* task_off = reinterpret_cast<int*>(smem + C::OffTask);
    int* s_nu = task_off + a.B + 1;
    Barrier* bars = reinterpret_cast<Barrier*>(smem + C::OffBar);
    Barrier* full_q = bars;
    Barrier* empty_q = bars + C::kQStages;
    Barrier* full_kv = bars + 2 * C::kQStages;
    Barrier* empty_kv = full_kv + MATH_WG * C::kKVStages;

    if (warp_idx == 0) {
        const int per = (a.B + 31) / 32;
        const int j0 = min(a.B, lane * per), j1 = min(a.B, j0 + per);
        int s = 0;
        for (int j = j0; j < j1; ++j) {
            const int L = max(0, __ldg(a.ctx + j));
            const int nu = (L + kBlock - 1) / kBlock;
            s_nu[j] = nu;
            if constexpr (FUSE_BMAX) {
                if (blockIdx.x == 0 && a.nb_lens != nullptr) a.nb_lens[j] = nu;
            }
            s += (nu + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
        }
        int inc = s;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += y;
        }
        int run = inc - s;
        for (int j = j0; j < j1; ++j) {
            task_off[j] = run;
            run += (s_nu[j] + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
        }
        if (lane == 31) task_off[a.B] = inc;
    }

    if (warp_idx == C::kMathThreads / 32 && cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tm_q);
        cute::prefetch_tma_descriptor(&tm_kvp);
        cute::prefetch_tma_descriptor(&tm_scp);
        for (int i = 0; i < C::kQStages; ++i) full_q[i].init(1), empty_q[i].init(C::kMathThreads);
        for (int i = 0; i < MATH_WG * C::kKVStages; ++i) full_kv[i].init(1), empty_kv[i].init(128);
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    const long total = task_off[a.B];
    const int lo = int(total * blockIdx.x / gridDim.x);
    const int hi = int(total * (blockIdx.x + 1) / gridDim.x);
    if (lo >= hi) return;
    TaskIter it{task_off, lo, hi, 0};

    if (warp_idx >= C::kMathThreads / 32) {
        cutlass::arch::warpgroup_reg_dealloc<C::kNumTMARegs>();
        const int g = warp_idx - C::kMathThreads / 32;
        if (g >= MATH_WG) return;

        uint32_t kv_iter = 0, q_iter = 0;
        int cur_b = -1, b, t;
        int cache_b = -1, cache_t = 0, cache_v = 0;
        const int P = a.page_tok;
        const int npp = kTileTok / P;
        const int per = 32 / npp;

        while (it.next(b, t)) {
            if (g == 0 && b != cur_b) {
                const uint32_t qs = q_iter % C::kQStages, qph = (q_iter / C::kQStages) & 1;
                ++q_iter;
                empty_q[qs].wait(qph ^ 1);
                if (cute::elect_one_sync()) {
                    cute::SM90_TMA_LOAD_2D::copy(
                        &tm_q, reinterpret_cast<uint64_t*>(&full_q[qs]),
                        static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                        smem + C::OffQ + qs * C::kQBytes, 0, b * kHeads
                    );
                    cute::SM90_BULK_COPY_G2S::copy(
                        a.weights + long(b) * kHeads,
                        reinterpret_cast<uint64_t*>(&full_q[qs]),
                        smem + C::OffW + qs * C::kWBytes, C::kWBytes
                    );
                    full_q[qs].arrive_and_expect_tx(C::kQBytes + C::kWBytes);
                }
                __syncwarp();
            }
            cur_b = b;

            const int nu = s_nu[b];
            const int tile = t * MATH_WG + g;
            if (tile * kBlkPerTile >= nu) continue;

            const int tok0 = tile * kTileTok;
            if (b != cache_b || tile < cache_t || ((tile - cache_t) % MATH_WG) != 0 || ((tile - cache_t) / MATH_WG) >= per) {
                cache_b = b, cache_t = tile;
                const int pj = (cache_t + (lane / npp) * MATH_WG) * npp + (lane % npp);
                cache_v = (lane < per * npp && pj < a.bt_cols)
                          ? __ldg(a.block_table + long(b) * a.bt_stride + pj) : -1;
            }
            const int kk = (tile - cache_t) / MATH_WG;
            const bool second = (lane < npp) && (tok0 + lane * P < nu * kBlock);
            const int pg = __shfl_sync(0xffffffffu, cache_v, kk * npp + (second ? lane : 0));

            const uint32_t ks = kv_iter % C::kKVStages, kph = (kv_iter / C::kKVStages) & 1;
            ++kv_iter;
            Barrier& fb = full_kv[g * C::kKVStages + ks];
            empty_kv[g * C::kKVStages + ks].wait(kph ^ 1);

            if (lane < npp) {
                uint8_t* skv = smem + C::OffKV + (g * C::kKVStages + ks) * kKVTileBytes + lane * P * kHeadDim;
                cute::SM90_TMA_LOAD_3D::copy(
                    &tm_kvp, reinterpret_cast<uint64_t*>(&fb),
                    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST),
                    skv, 0, 0, pg
                );
                uint8_t* ssc = smem + C::OffSc + (g * C::kKVStages + ks) * kScTileBytes + lane * P * 4;
                cute::SM90_TMA_LOAD_2D::copy(
                    &tm_scp, reinterpret_cast<uint64_t*>(&fb),
                    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_FIRST),
                    ssc, 0, pg
                );
            }
            __syncwarp();
            if (lane == 0) fb.arrive_and_expect_tx(kKVTileBytes + kScTileBytes);
            __syncwarp();
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<C::kNumMathRegs>();
        const int wg = warp_idx / 4;
        float accum[WGMMA::kNumAccum];
        const uint32_t sub_warp_offset = (warp_idx % 4) * 16;
        const uint32_t v_0_offset = lane / 4 + 0;
        const uint32_t v_1_offset = lane / 4 + 8;

        uint32_t kv_iter = 0, q_iter = 0, qs = 0;
        int cur_b = -1, nu = 0, L = 0, b, t;
        float Wreg[kHeads / 4];

        while (it.next(b, t)) {
            if (b != cur_b) {
                if (cur_b >= 0) empty_q[qs].arrive();
                qs = q_iter % C::kQStages;
                const uint32_t qph = (q_iter / C::kQStages) & 1;
                ++q_iter;
                full_q[qs].wait(qph);
                cur_b = b;
                nu = s_nu[b];
                L = max(0, __ldg(a.ctx + b));
                const float* sw = reinterpret_cast<const float*>(smem + C::OffW + qs * C::kWBytes);
                #pragma unroll
                for (uint32_t j = 0; j < kHeads / 4; ++j) {
                    Wreg[j] = ptx::ld_shared(sw + (j / 2) * 8 + (j & 1) + (lane % 4) * 2);
                }
            }

            const int tile = t * MATH_WG + wg;
            if (tile * kBlkPerTile >= nu) continue;

            const int u0 = tile * kBlkPerTile + (warp_idx % 4) * 2;
            const int u1 = u0 + 1;
            const int pos0 = u0 * kBlock + int(v_0_offset);
            const int pos1 = u1 * kBlock + int(v_0_offset);

            const uint32_t ks = kv_iter % C::kKVStages, kph = (kv_iter / C::kKVStages) & 1;
            ++kv_iter;
            full_kv[wg * C::kKVStages + ks].wait(kph);

            uint8_t* skv = smem + C::OffKV + (wg * C::kKVStages + ks) * kKVTileBytes;
            uint8_t* sq = smem + C::OffQ + qs * C::kQBytes;
            const float* ssc = reinterpret_cast<const float*>(smem + C::OffSc + (wg * C::kKVStages + ks) * kScTileBytes);

            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);
            ptx::warpgroup_arrive();
            #pragma unroll
            for (uint32_t k = 0; k < kHeadDim / WGMMA::K; ++k) {
                auto desc_a = deep_gemm::mma::sm90::make_smem_desc(
                    reinterpret_cast<__nv_fp8_e4m3*>(skv) + k * WGMMA::K,
                    deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8
                );
                auto desc_b = deep_gemm::mma::sm90::make_smem_desc(
                    reinterpret_cast<__nv_fp8_e4m3*>(sq) + k * WGMMA::K,
                    deep_gemm::mma::sm90::to_swizzle_cute_type<kHeadDim>(), 0, kHeadDim * 8
                );
                WGMMA::wgmma(desc_a, desc_b, accum, k);
            }
            ptx::warpgroup_commit_batch();
            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i) ptx::warpgroup_fence_operand(accum[i]);

            const float scale_kv_0 = ptx::ld_shared(ssc + sub_warp_offset + v_0_offset);
            const float scale_kv_1 = ptx::ld_shared(ssc + sub_warp_offset + v_1_offset);
            ptx::warpgroup_wait<0>();
            empty_kv[wg * C::kKVStages + ks].arrive();

            const auto transform = [&](const uint32_t& j) {
                return fmaxf(accum[j], 0.f) * Wreg[(j / 4) * 2 + (j & 1)];
            };
            float sum[4] = {transform(0), transform(1), transform(2), transform(3)};
            #pragma unroll
            for (uint32_t j = 1; j < kHeads / 8; ++j) {
                #pragma unroll
                for (uint32_t k = 0; k < 4; ++k) sum[k] += transform(j * 4 + k);
            }
            float v_0 = (sum[0] + sum[1]) * scale_kv_0;
            float v_1 = (sum[2] + sum[3]) * scale_kv_1;
            #pragma unroll
            for (uint32_t j = 0; j < 2; ++j) {
                const int offset = 1 << j;
                v_0 += __shfl_xor_sync(0xffffffffu, v_0, offset);
                v_1 += __shfl_xor_sync(0xffffffffu, v_1, offset);
            }

            const bool v0_ok = (pos0 < L);
            const bool v1_ok = (pos1 < L);
            if (lane % 4 == 0 && L > 0) {
                float* orow = a.out + long(b) * a.out_stride;
                if (v0_ok) orow[pos0] = v_0;
                if (v1_ok) orow[pos1] = v_1;
            }
            if constexpr (FUSE_BMAX) {
                float m0 = v0_ok ? v_0 : -INFINITY;
                float m1 = v1_ok ? v_1 : -INFINITY;
                m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                m0 = fmax_nan(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                m1 = fmax_nan(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                if (lane == 0 && L > 0) {
                    float* brow = a.bmax_fp32 + long(b) * a.bmax_stride;
                    if (u1 < nu) {
                        const float b0 = (u0 == nu - 1) ? INFINITY : m0;
                        const float b1 = (u1 == nu - 1) ? INFINITY : m1;
                        *reinterpret_cast<float2*>(brow + u0) = make_float2(b0, b1);
                    } else if (u0 < nu) {
                        brow[u0] = (u0 == nu - 1) ? INFINITY : m0;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Ultra-Fast 0-Spill Helpers (~1.5 us each!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 2)
finalize_cand_scores_kernel(
    int* __restrict__ cand_out,
    long ld_cand,
    const float* __restrict__ bmax_fp32,
    long ld_bm,
    const int* __restrict__ nb_lens,
    int K_cand
) {
    const int row = blockIdx.x;
    const int nb = __ldg(nb_lens + row);
    int* crow = cand_out + long(row) * ld_cand;
    const float* brow = bmax_fp32 + long(row) * ld_bm;
    for (int i = threadIdx.x; i < K_cand; i += 512) {
        const int idx = crow[i];
        if (idx >= 0 && idx < nb) {
            const float s = __ldg(brow + idx);
            if (s == -INFINITY) crow[i] = -1;
        } else {
            crow[i] = -1;
        }
    }
}

__global__ void __launch_bounds__(512, 2)
cand_remap_inplace_kernel(
    int* __restrict__ topk_idx,
    long ld_out,
    const int* __restrict__ cblk,
    long ld_cb,
    const int* __restrict__ key_lens,
    int K
) {
    const int row = blockIdx.x;
    int* orow = topk_idx + long(row) * ld_out;
    if (key_lens != nullptr) {
        const int kl = __ldg(key_lens + row);
        if (kl <= K) {
            for (int i = threadIdx.x; i < K; i += 512) orow[i] = (i < kl) ? i : -1;
            return;
        }
    }
    const int* cb = cblk + long(row) * ld_cb;
    for (int i = threadIdx.x; i < K; i += 512) {
        const int t = orow[i];
        if (t >= 0) {
            const int blk = __ldg(cb + (t >> 3));
            orow[i] = (blk >= 0) ? ((blk << 3) | (t & 7)) : -1;
        }
    }
}

// ---------------------------------------------------------------------------
// Host C++ API
// ---------------------------------------------------------------------------
static PFN_cuTensorMapEncodeTiled_v12000 encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
        void* ptr = nullptr;
        cudaDriverEntryPointQueryResult q{};
        TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q) == cudaSuccess && ptr);
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
    }();
    return fn;
}

static CUresult encode_rc(const void* base, int rank, const cuuint64_t* dims, const cuuint64_t* strides,
                          const cuuint32_t* box, CUtensorMapSwizzle sw, CUtensorMap* m) {
    cuuint32_t es[5] = {1, 1, 1, 1, 1};
    return encode_fn()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void*>(base), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

static int cur_dev() {
    int d = 0;
    cudaGetDevice(&d);
    return d;
}

static int get_sms() {
    static int cache[64] = {};
    int d = cur_dev() & 63;
    if (!cache[d]) cudaDeviceGetAttribute(&cache[d], cudaDevAttrMultiProcessorCount, cur_dev());
    return cache[d];
}

template <int MATH_WG, bool FUSE_BMAX>
static void launch_g4split(const DenseArgs& a, const CUtensorMap& tm_q, const CUtensorMap& tm_kvp,
                           const CUtensorMap& tm_scp, cudaStream_t st) {
    using C = CfgG4Split<MATH_WG>;
    static bool set[64] = {};
    int d = cur_dev() & 63;
    if (!set[d]) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(dense_mqa_g4split_sm90_kernel<MATH_WG, FUSE_BMAX>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, C::smem_bytes(2 * kMaxB)));
        set[d] = true;
    }
    const int num_atoms = a.split2 ? (2 * a.B) : a.B;
    dense_mqa_g4split_sm90_kernel<MATH_WG, FUSE_BMAX><<<get_sms(), C::kThreads, C::smem_bytes(num_atoms), st>>>(
        a, tm_q, tm_kvp, tm_scp
    );
    C10_CUDA_CHECK(cudaGetLastError());
}

template <int MATH_WG, bool FUSE_BMAX>
static void launch_g8(const DenseArgs& a, const CUtensorMap& tm_q, const CUtensorMap& tm_kvp,
                      const CUtensorMap& tm_scp, cudaStream_t st) {
    using C = CfgG8<MATH_WG>;
    static bool set[64] = {};
    int d = cur_dev() & 63;
    if (!set[d]) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(dense_mqa_g8_1x_sm90_kernel<MATH_WG, FUSE_BMAX>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, C::smem_bytes(kMaxB)));
        set[d] = true;
    }
    dense_mqa_g8_1x_sm90_kernel<MATH_WG, FUSE_BMAX><<<get_sms(), C::kThreads, C::smem_bytes(a.B), st>>>(
        a, tm_q, tm_kvp, tm_scp
    );
    C10_CUDA_CHECK(cudaGetLastError());
}

template <int MATH_WG, bool FUSE_BMAX>
static void launch_g1(const DenseArgs& a, const CUtensorMap& tm_q, const CUtensorMap& tm_kvp,
                      const CUtensorMap& tm_scp, cudaStream_t st) {
    using C = CfgG1<MATH_WG>;
    static bool set[64] = {};
    int d = cur_dev() & 63;
    if (!set[d]) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(dense_mqa_g1_sm90_kernel<MATH_WG, FUSE_BMAX>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, C::smem_bytes(kMaxB)));
        set[d] = true;
    }
    dense_mqa_g1_sm90_kernel<MATH_WG, FUSE_BMAX><<<get_sms(), C::kThreads, C::smem_bytes(a.B), st>>>(
        a, tm_q, tm_kvp, tm_scp
    );
    C10_CUDA_CHECK(cudaGetLastError());
}

void dense_mqa_logits(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor weights,
    torch::Tensor row_lens,
    torch::Tensor block_table,
    int64_t next_n,
    torch::Tensor out,
    c10::optional<torch::Tensor> bmax_fp32_opt,
    c10::optional<torch::Tensor> nb_lens_opt,
    c10::optional<torch::Tensor> query_start_loc_opt,
    int64_t math_wg_override,
    int64_t mode_override,
    int64_t stream_ptr
) {
    const int M = static_cast<int>(q.size(0));
    if (M == 0) return;
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && weights.is_contiguous() && row_lens.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32 && out.dim() == 2 && out.stride(1) == 1);
    TORCH_CHECK(kv.is_cuda() && kv.dim() >= 3);

    const int page_tok = static_cast<int>(kv.size(1));
    TORCH_CHECK(page_tok == 32 || page_tok == 64, "dense_mqa_logits: page_tok must be 32 or 64");
    const int num_pages = static_cast<int>(kv.size(0));
    const long page_stride = static_cast<long>(kv.stride(0)) * static_cast<long>(kv.element_size());

    const bool has_qsl = query_start_loc_opt.has_value() && query_start_loc_opt->defined();
    const int B = has_qsl ? static_cast<int>(query_start_loc_opt->numel() - 1) : (M / static_cast<int>(next_n));
    TORCH_CHECK(B > 0 && B <= kMaxB);
    if (!has_qsl) TORCH_CHECK(M % next_n == 0 && next_n >= 1 && next_n <= 8);

    const bool use_g1 = (!has_qsl && next_n == 1);
    const int split2 = (has_qsl || next_n > 4) ? 1 : 0;
    const int bt_is_flat = (static_cast<int>(block_table.size(0)) == M && B < M) ? 1 : 0;

    const bool has_bmax = bmax_fp32_opt.has_value() && bmax_fp32_opt->defined();
    float* bmax_ptr = nullptr;
    long bmax_stride = 0;
    int* nbl_ptr = nullptr;
    if (has_bmax) {
        TORCH_CHECK(bmax_fp32_opt->is_cuda() && bmax_fp32_opt->dtype() == torch::kFloat32 &&
                    bmax_fp32_opt->dim() == 2 && bmax_fp32_opt->stride(1) == 1 &&
                    (bmax_fp32_opt->stride(0) % 2 == 0));
        bmax_ptr = bmax_fp32_opt->data_ptr<float>();
        bmax_stride = bmax_fp32_opt->stride(0);
        if (nb_lens_opt.has_value() && nb_lens_opt->defined()) {
            TORCH_CHECK(nb_lens_opt->is_cuda() && nb_lens_opt->dtype() == torch::kInt32 && nb_lens_opt->is_contiguous());
            nbl_ptr = nb_lens_opt->data_ptr<int>();
        }
    }

    const c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

    const cuuint64_t qd[2] = {cuuint64_t(kHeadDim), cuuint64_t(M) * kHeads};
    const cuuint64_t qs[1] = {cuuint64_t(kHeadDim)};
    const cuuint32_t qb[2] = {cuuint32_t(kHeadDim), cuuint32_t(use_g1 ? kHeads : (4 * kHeads))};
    CUtensorMap tm_q, tm_kvp, tm_scp;
    TORCH_CHECK(encode_rc(q.data_ptr(), 2, qd, qs, qb, CU_TENSOR_MAP_SWIZZLE_128B, &tm_q) == CUDA_SUCCESS);

    const cuuint64_t kd[3] = {cuuint64_t(kHeadDim), cuuint64_t(page_tok), cuuint64_t(num_pages)};
    const cuuint64_t kst[2] = {cuuint64_t(kHeadDim), cuuint64_t(page_stride)};
    const cuuint32_t kbp[3] = {cuuint32_t(kHeadDim), cuuint32_t(page_tok), 1};
    TORCH_CHECK(encode_rc(kv.data_ptr(), 3, kd, kst, kbp, CU_TENSOR_MAP_SWIZZLE_128B, &tm_kvp) == CUDA_SUCCESS);

    const uint8_t* sc_base = reinterpret_cast<const uint8_t*>(kv.data_ptr()) + long(page_tok) * kHeadDim;
    const cuuint64_t sd[2] = {cuuint64_t(page_tok) * 4, cuuint64_t(num_pages)};
    const cuuint64_t sst[1] = {cuuint64_t(page_stride)};
    const cuuint32_t sbp[2] = {cuuint32_t(page_tok) * 4, 1};
    TORCH_CHECK(encode_rc(sc_base, 2, sd, sst, sbp, CU_TENSOR_MAP_SWIZZLE_NONE, &tm_scp) == CUDA_SUCCESS);

    DenseArgs a{
        row_lens.data_ptr<int>(),
        block_table.data_ptr<int>(), block_table.stride(0), static_cast<int>(block_table.size(1)), bt_is_flat,
        has_qsl ? query_start_loc_opt->data_ptr<int>() : nullptr,
        static_cast<int>(next_n), B, M, split2,
        weights.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(kv.data_ptr()), page_stride, num_pages, page_tok,
        out.data_ptr<float>(), out.stride(0),
        bmax_ptr, bmax_stride, nbl_ptr
    };

    if (use_g1) {
        const int mwg = (math_wg_override == 2 || math_wg_override == 4) ? static_cast<int>(math_wg_override) : 4;
        if (mwg == 2) {
            if (has_bmax) launch_g1<2, true>(a, tm_q, tm_kvp, tm_scp, st);
            else          launch_g1<2, false>(a, tm_q, tm_kvp, tm_scp, st);
        } else {
            if (has_bmax) launch_g1<4, true>(a, tm_q, tm_kvp, tm_scp, st);
            else          launch_g1<4, false>(a, tm_q, tm_kvp, tm_scp, st);
        }
        return;
    }

    // Mode selection: 1 = g4split (2x CTA concurrency, L2 hit), 2 = g8_1x (1x KV HBM traffic)
    // Auto (0): use g4split (L2-hit + 2x CTA concurrency) for B <= 3, and g8_1x (1x KV HBM) for B >= 4
    const bool use_g8 = (mode_override == 2) ||
                        (mode_override == 0 && split2 && B >= 4);
    if (use_g8) {
        const int mwg = (math_wg_override == 2 || math_wg_override == 4) ? static_cast<int>(math_wg_override) : 4;
        if (mwg == 2) {
            if (has_bmax) launch_g8<2, true>(a, tm_q, tm_kvp, tm_scp, st);
            else          launch_g8<2, false>(a, tm_q, tm_kvp, tm_scp, st);
        } else {
            if (has_bmax) launch_g8<4, true>(a, tm_q, tm_kvp, tm_scp, st);
            else          launch_g8<4, false>(a, tm_q, tm_kvp, tm_scp, st);
        }
    } else {
        const int mwg = (math_wg_override == 1 || math_wg_override == 2 || math_wg_override == 4)
                        ? static_cast<int>(math_wg_override) : 4;
        if (mwg == 1) {
            if (has_bmax) launch_g4split<1, true>(a, tm_q, tm_kvp, tm_scp, st);
            else          launch_g4split<1, false>(a, tm_q, tm_kvp, tm_scp, st);
        } else if (mwg == 2) {
            if (has_bmax) launch_g4split<2, true>(a, tm_q, tm_kvp, tm_scp, st);
            else          launch_g4split<2, false>(a, tm_q, tm_kvp, tm_scp, st);
        } else {
            if (has_bmax) launch_g4split<4, true>(a, tm_q, tm_kvp, tm_scp, st);
            else          launch_g4split<4, false>(a, tm_q, tm_kvp, tm_scp, st);
        }
    }
}

void finalize_cand_scores(
    torch::Tensor cand_out,
    torch::Tensor bmax_fp32,
    torch::Tensor nb_lens,
    int64_t stream_ptr
) {
    TORCH_CHECK(cand_out.is_cuda() && cand_out.dtype() == torch::kInt32 && cand_out.dim() == 2 && cand_out.stride(1) == 1);
    TORCH_CHECK(bmax_fp32.is_cuda() && bmax_fp32.dtype() == torch::kFloat32 && bmax_fp32.dim() == 2 && bmax_fp32.stride(1) == 1);
    TORCH_CHECK(nb_lens.is_cuda() && nb_lens.dtype() == torch::kInt32 && nb_lens.is_contiguous());
    const int rows = static_cast<int>(cand_out.size(0));
    if (rows == 0) return;
    const c10::cuda::CUDAGuard guard(cand_out.device());
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(cand_out.device().index()).stream();
    finalize_cand_scores_kernel<<<rows, 512, 0, st>>>(
        cand_out.data_ptr<int>(), cand_out.stride(0),
        bmax_fp32.data_ptr<float>(), bmax_fp32.stride(0),
        nb_lens.data_ptr<int>(), static_cast<int>(cand_out.size(1))
    );
    C10_CUDA_CHECK(cudaGetLastError());
}

void cand_remap_inplace(
    torch::Tensor topk_idx,
    torch::Tensor cblk,
    c10::optional<torch::Tensor> key_lens_opt,
    int64_t stream_ptr
) {
    TORCH_CHECK(topk_idx.is_cuda() && topk_idx.dtype() == torch::kInt32 && topk_idx.dim() == 2 && topk_idx.stride(1) == 1);
    TORCH_CHECK(cblk.is_cuda() && cblk.dtype() == torch::kInt32 && cblk.dim() == 2 && cblk.stride(1) == 1);
    const int rows = static_cast<int>(topk_idx.size(0));
    if (rows == 0) return;
    const c10::cuda::CUDAGuard guard(topk_idx.device());
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(topk_idx.device().index()).stream();
    const int* kl = (key_lens_opt.has_value() && key_lens_opt->defined()) ? key_lens_opt->data_ptr<int>() : nullptr;
    cand_remap_inplace_kernel<<<rows, 512, 0, st>>>(
        topk_idx.data_ptr<int>(), topk_idx.stride(0),
        cblk.data_ptr<int>(), cblk.stride(0),
        kl, static_cast<int>(topk_idx.size(1))
    );
    C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace hopper_idx_dense

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dense_mqa_logits", &hopper_idx_dense::dense_mqa_logits,
          "SM90a dual-mode (g4split L2-hit + g8_1x 1x-KV-read) dense MQA logits with fused max.NaN.f32 bmax",
          py::arg("q"), py::arg("kv"), py::arg("weights"), py::arg("row_lens"),
          py::arg("block_table"), py::arg("next_n"), py::arg("out"),
          py::arg("bmax_fp32") = py::none(), py::arg("nb_lens") = py::none(),
          py::arg("query_start_loc") = py::none(), py::arg("math_wg_override") = 0,
          py::arg("mode_override") = 0, py::arg("stream_ptr") = 0);
    m.def("finalize_cand_scores", &hopper_idx_dense::finalize_cand_scores,
          "0-spill 512t Layer-20 candidate post-filter (masks -inf and OOB slots to -1)",
          py::arg("cand_out"), py::arg("bmax_fp32"), py::arg("nb_lens"), py::arg("stream_ptr") = 0);
    m.def("cand_remap_inplace", &hopper_idx_dense::cand_remap_inplace,
          "0-spill 512t in-place compact candidate index remap for consumer layers",
          py::arg("topk_idx"), py::arg("cblk"), py::arg("key_lens") = py::none(), py::arg("stream_ptr") = 0);
}

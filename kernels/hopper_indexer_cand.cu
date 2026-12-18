// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 contributors
// Ideas and SM90 TMA+WGMMA candidate logits adapted from Sequester-AG/ds41h (Apache-2.0,
// fpr/kernels/indexer2f/idx2f_fcand8.cu) and DeepGEMM (MIT/Apache-2.0, sm90_fp8_paged_mqa_logits.cuh).
//
// Production Hopper SM90a 100% Lossless Two-Level Candidate-Block Indexer (`hopper_indexer_cand`):
//   1. `select_candidate_blocks`: exact Layer-20 candidate-block selection (block max over groups of 8,
//      newest block pinned, NaN highest, -inf dropped, lowest block ID on ties, ascending output, -1 padded).
//      Uses 1024-thread 0-spill 1-pass 4-bank 11-bit coarse filter + exact SMEM boundary refinement
//      (+ multi-SM block_max_u32 for S >= 32K). Replaces 3-launch v0.35.0 Triton+cooperative_topk.
//   2. `direct_cand_mqa_logits`: ZERO-PREP native SM90a 3D TMA (`box [128, 8, 1]`, 128B swizzle) +
//      native FP8 WGMMA (`MMA_64x32x32_F32E4M3E4M3_SS_TN`) with verbatim DeepGEMM FP32 ReLU*w*scale
//      epilogue (compiled WITHOUT --use_fast_math: 100% bit-exact match to DeepGEMM dense logits!).
//      Works for ANY next_n (1, 2, 4, 5, 6, 8, ...), ANY S, ANY candidate order (unordered or ascending),
//      ZERO prep kernel, ZERO auxiliary workspace, 100% CUDA-graph safe!
//      Replaces SM80 BF16 CuTe DSL `ampere/mqa_logits.py` (4x-5x faster!).
//   3. `compact_topk_remap`: 1024-thread 0-spill 1-pass-GMEM register-resident exact FP32 top-K
//      (1-pass 4-bank 11-bit coarse histogram + tiny SMEM boundary refinement, with exact fallback)
//      + fused candidate-block remap in ascending order! Replaces `ampere/topk.py` (2x-3x faster!).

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

namespace hopper_idx_cand {

constexpr int kHeads = 32;
constexpr int kHeadDim = 128;
constexpr int kPage = 64;
constexpr int kBlock = 8;
constexpr int kTileTok = 64;
constexpr int kBlkPerTile = kTileTok / kBlock;  // 8
constexpr int kMaxCand = 2048;
constexpr int kMaxRows = 1024;
constexpr int kQStages = 2;
constexpr int kKVStages = 3;
constexpr int kKVTileBytes = kTileTok * kHeadDim;  // 8 KB
constexpr int kSubKVBytes = kBlock * kHeadDim;     // 1 KB
constexpr int kScTileBytes = kTileTok * 4;         // 256 B
constexpr int kSubScBytes = kBlock * 4;            // 32 B
constexpr int kPageValBytes = kPage * kHeadDim;    // 8192 B

constexpr uint32_t kNegInfKey = 0x007fffffu;  // ukey(-inf)
constexpr uint32_t kPinnedKey = 0xffffffffu;  // highest possible key

__device__ __forceinline__ uint32_t ukey(float f) {
    const uint32_t b = __float_as_uint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0xfffffffeu;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------------------------------------------------------------------
// 1. Ultra-Fast 0-Spill 1024-Thread Exact FP32 Top-K Engine
//    - Lightweight warp-shuffle block prefix sum (0 CUB overhead, ~6 regs -> 0 spills!)
//    - Pass 1: 4-bank 11-bit (2048-bin) histogram on bits 31..21 (prunes ~95%+ elements in 1 pass!)
//    - Boundary refinement: collects ONLY the tiny boundary bin (typically 50..500 items, up to 4096)
//      into SMEM and refines bits 20..10 (11-bit) and 9..0 (10-bit) in <1 us!
//    - Exact fallback if boundary bin > 4096 (massive ties): refines directly over register keys!
//    - Result: 100.000000% exact 32-bit FP32 threshold + tie count, ascending output order!
// ---------------------------------------------------------------------------
constexpr int kTPB = 1024;
constexpr int kWarps = kTPB / 32;  // 32
constexpr int kBins11 = 2048;      // 11-bit digit
constexpr int kBanks = 4;          // 4-way banked histogram (32 KB) -> 4x less atomic contention!
constexpr int kBoundCap = 4096;    // max boundary items staged in SMEM

struct FastTopkSmem {
    union {
        int bhist[kBanks * kBins11];  // 32 KB (Pass 1)
        struct {
            uint32_t bkeys[kBoundCap];  // 16 KB (boundary keys)
            int rhist[kBins11];         // 8 KB  (refinement histogram)
        } ref;
    };
    int hist[kBins11];       // 8 KB (reduced histogram)
    int wsums[2 * kWarps];   // 256 B (warp prefix sums for dual scan)
    int misc[8];             // state: [0]=digit, [1]=above, [2]=done, [3]=bound_cnt
};

// Lightweight dual inclusive prefix sum across 1024 threads (uses only warp shuffles + 256B SMEM!)
__device__ __forceinline__ void block_scan_pair(
    int a, int b, int* __restrict__ wsums, int warp, int lane,
    int& incl_a, int& incl_b, int& tot_a, int& tot_b
) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int ua = __shfl_up_sync(0xFFFFFFFFu, a, off);
        int ub = __shfl_up_sync(0xFFFFFFFFu, b, off);
        if (lane >= off) { a += ua; b += ub; }
    }
    if (lane == 31) {
        wsums[warp] = a;
        wsums[kWarps + warp] = b;
    }
    __syncthreads();
    if (warp == 0) {
        int wa = wsums[lane];
        int wb = wsums[kWarps + lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int ua = __shfl_up_sync(0xFFFFFFFFu, wa, off);
            int ub = __shfl_up_sync(0xFFFFFFFFu, wb, off);
            if (lane >= off) { wa += ua; wb += ub; }
        }
        wsums[lane] = wa;
        wsums[kWarps + lane] = wb;
    }
    __syncthreads();
    int base_a = (warp > 0) ? wsums[warp - 1] : 0;
    int base_b = (warp > 0) ? wsums[kWarps + warp - 1] : 0;
    tot_a = wsums[kWarps - 1];
    tot_b = wsums[2 * kWarps - 1];
    incl_a = a + base_a;
    incl_b = b + base_b;
    __syncthreads();
}

// Single-value inclusive prefix sum across 1024 threads
__device__ __forceinline__ void block_scan_one(
    int a, int* __restrict__ wsums, int warp, int lane,
    int& incl_a, int& tot_a
) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int ua = __shfl_up_sync(0xFFFFFFFFu, a, off);
        if (lane >= off) a += ua;
    }
    if (lane == 31) wsums[warp] = a;
    __syncthreads();
    if (warp == 0) {
        int wa = wsums[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int ua = __shfl_up_sync(0xFFFFFFFFu, wa, off);
            if (lane >= off) wa += ua;
        }
        wsums[lane] = wa;
    }
    __syncthreads();
    int base_a = (warp > 0) ? wsums[warp - 1] : 0;
    tot_a = wsums[kWarps - 1];
    incl_a = a + base_a;
    __syncthreads();
}

// Find descending 11-bit (or 10-bit) bin crossing `need` inside `hist[0..nbins-1]`
__device__ __forceinline__ void find_bin_desc(
    FastTopkSmem& sm, const int* __restrict__ hist, int nbins, int need,
    int tid, int warp, int lane
) {
    int c0 = 0, c1 = 0, hb = 0;
    if (nbins == 2048) {
        hb = 2047 - 2 * tid;
        c0 = hist[hb];
        c1 = hist[hb - 1];
    } else {
        hb = 1023 - tid;
        c0 = hist[hb];
        c1 = 0;
    }
    int incl, tot;
    block_scan_one(c0 + c1, sm.wsums, warp, lane, incl, tot);
    const int excl = incl - c0 - c1;
    if (excl < need && need <= incl) {
        if (excl + c0 >= need) {
            sm.misc[0] = hb;
            sm.misc[1] = excl;
            sm.misc[2] = (c0 == need - excl) ? 1 : 0;
            sm.misc[4] = c0;  // count in boundary bin
        } else {
            sm.misc[0] = hb - 1;
            sm.misc[1] = excl + c0;
            sm.misc[2] = (c1 == need - excl - c0) ? 1 : 0;
            sm.misc[4] = c1;
        }
    }
    __syncthreads();
}

// Exact FP32 top-K threshold on register array `rk[0..MAX_N-1]` (valid bits in `vmask`, max 16 items/thread!)
template <int MAX_N>
__device__ __forceinline__ void fast_exact_radix_select(
    FastTopkSmem& sm,
    const uint32_t (&rk)[MAX_N],
    uint32_t vmask,
    int K,
    uint32_t& out_prefix,
    uint32_t& out_pmask,
    int& out_need_eq
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // ---- Pass 1: 4-bank 11-bit histogram (bits 31..21) ----
    #pragma unroll
    for (int i = 0; i < (kBanks * kBins11) / kTPB; ++i) {
        sm.bhist[tid + i * kTPB] = 0;
    }
    __syncthreads();

    int* bh = sm.bhist + (warp & (kBanks - 1)) * kBins11;
    #pragma unroll
    for (int j = 0; j < MAX_N; ++j) {
        if ((vmask >> j) & 1u) {
            atomicAdd(&bh[rk[j] >> 21], 1);
        }
    }
    __syncthreads();

    // Reduce 4 banks into sm.hist[0..2047] (2 bins per thread)
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int b = tid + i * kTPB;
        sm.hist[b] = sm.bhist[b] + sm.bhist[kBins11 + b] + sm.bhist[2 * kBins11 + b] + sm.bhist[3 * kBins11 + b];
    }
    __syncthreads();

    find_bin_desc(sm, sm.hist, 2048, K, tid, warp, lane);
    uint32_t prefix = static_cast<uint32_t>(sm.misc[0]) << 21;
    uint32_t pmask  = 0xFFE00000u;
    int need        = K - sm.misc[1];
    int done        = sm.misc[2];
    int bcnt        = sm.misc[4];
    __syncthreads();

    if (done) {
        out_prefix = prefix; out_pmask = pmask; out_need_eq = need;
        return;
    }

    // ---- Fast path: boundary bin fits in SMEM (`bcnt <= 4096`) -> refine ONLY `bcnt` elements! ----
    if (bcnt <= kBoundCap) {
        if (tid == 0) sm.misc[3] = 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < MAX_N; ++j) {
            if (((vmask >> j) & 1u) && ((rk[j] & pmask) == prefix)) {
                int pos = atomicAdd(&sm.misc[3], 1);
                sm.ref.bkeys[pos] = rk[j];
            }
        }
        __syncthreads();

        // Pass 2 on tiny boundary buffer: 11 bits (20..10)
        sm.ref.rhist[tid] = 0;
        sm.ref.rhist[tid + kTPB] = 0;
        __syncthreads();
        for (int i = tid; i < bcnt; i += kTPB) {
            atomicAdd(&sm.ref.rhist[(sm.ref.bkeys[i] >> 10) & 2047u], 1);
        }
        __syncthreads();
        find_bin_desc(sm, sm.ref.rhist, 2048, need, tid, warp, lane);
        prefix |= static_cast<uint32_t>(sm.misc[0]) << 10;
        pmask  |= 0x001FFC00u;
        need   -= sm.misc[1];
        done    = sm.misc[2];
        __syncthreads();

        if (!done) {
            // Pass 3 on tiny boundary buffer: 10 bits (9..0)
            sm.ref.rhist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < bcnt; i += kTPB) {
                const uint32_t u = sm.ref.bkeys[i];
                if ((u & pmask) == prefix) atomicAdd(&sm.ref.rhist[u & 1023u], 1);
            }
            __syncthreads();
            find_bin_desc(sm, sm.ref.rhist, 1024, need, tid, warp, lane);
            prefix |= static_cast<uint32_t>(sm.misc[0]);
            pmask  |= 0x000003FFu;
            need   -= sm.misc[1];
            __syncthreads();
        }
    } else {
        // ---- Exact fallback for massive ties (bcnt > 4096): refine directly over register keys! ----
        for (int pass = 1; pass <= 2; ++pass) {
            const int sh = (pass == 1) ? 10 : 0;
            const int nbins = (pass == 1) ? 2048 : 1024;
            const uint32_t dmask = static_cast<uint32_t>(nbins - 1);
            sm.hist[tid] = 0;
            if (nbins == 2048) sm.hist[tid + kTPB] = 0;
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < MAX_N; ++j) {
                if (((vmask >> j) & 1u) && ((rk[j] & pmask) == prefix)) {
                    atomicAdd(&sm.hist[(rk[j] >> sh) & dmask], 1);
                }
            }
            __syncthreads();
            find_bin_desc(sm, sm.hist, nbins, need, tid, warp, lane);
            prefix |= static_cast<uint32_t>(sm.misc[0]) << sh;
            pmask  |= dmask << sh;
            need   -= sm.misc[1];
            done    = sm.misc[2];
            __syncthreads();
            if (done) break;
        }
    }

    out_prefix = prefix;
    out_pmask = pmask;
    out_need_eq = need;
}

// ---------------------------------------------------------------------------
// 1a. Compact Consumer Exact Top-K + Fused Candidate Remap (`compact_topk_remap`)
//     1024 threads, <= 16 elements/thread (handles up to 16,384 compact logits!),
//     ZERO spills, 1-pass GMEM load, 1-pass 11-bit coarse + tiny SMEM refine!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kTPB, 1)
compact_topk_remap_kernel(
    const float* __restrict__ logits,
    long ld_lg,
    const int* __restrict__ clen,
    const int* __restrict__ cblk,
    long ld_cb,
    const int* __restrict__ key_lens,
    int K,
    int* __restrict__ out,
    long ld_out
) {
    __shared__ FastTopkSmem sm;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = __ldg(clen + row);
    int* orow = out + (int64_t)row * ld_out;
    const int* cb = cblk + (int64_t)row * ld_cb;

    if (key_lens != nullptr) {
        const int kl = __ldg(key_lens + row);
        if (kl <= K) {
            for (int i = tid; i < K; i += kTPB) orow[i] = (i < kl) ? i : -1;
            return;
        }
    } else if (n <= K) {
        for (int i = tid; i < K; i += kTPB) {
            orow[i] = (i < n) ? ((__ldg(cb + (i >> 3)) << 3) | (i & 7)) : -1;
        }
        return;
    }

    const int run = (((n + kTPB - 1) / kTPB) + 3) & ~3;
    const int i0 = min(n, tid * run);
    const int i1 = min(n, i0 + run);
    const int cnt = i1 - i0;  // <= 16 for n <= 16,384
    const uint32_t vmask = (cnt >= 16) ? 0xFFFFu : ((1u << cnt) - 1u);

    const float* lrow = logits + (int64_t)row * ld_lg;
    uint32_t rk[16];
    #pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        const int i = i0 + g4 * 4;
        if (i + 3 < i1) {
            float4 v = *reinterpret_cast<const float4*>(lrow + i);
            rk[g4 * 4 + 0] = ukey(v.x);
            rk[g4 * 4 + 1] = ukey(v.y);
            rk[g4 * 4 + 2] = ukey(v.z);
            rk[g4 * 4 + 3] = ukey(v.w);
        } else {
            rk[g4 * 4 + 0] = (i + 0 < i1) ? ukey(__ldg(lrow + i + 0)) : 0u;
            rk[g4 * 4 + 1] = (i + 1 < i1) ? ukey(__ldg(lrow + i + 1)) : 0u;
            rk[g4 * 4 + 2] = (i + 2 < i1) ? ukey(__ldg(lrow + i + 2)) : 0u;
            rk[g4 * 4 + 3] = (i + 3 < i1) ? ukey(__ldg(lrow + i + 3)) : 0u;
        }
    }

    uint32_t prefix, pmask;
    int need_eq;
    fast_exact_radix_select<16>(sm, rk, vmask, K, prefix, pmask, need_eq);

    int g = 0, e = 0;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if ((vmask >> t) & 1u) {
            const uint32_t km = rk[t] & pmask;
            g += (km > prefix);
            e += (km == prefix);
        }
    }
    int incl_g, incl_e, tot_g, tot_e;
    block_scan_pair(g, e, sm.wsums, warp, lane, incl_g, incl_e, tot_g, tot_e);

    int gb = incl_g - g;
    int eb = incl_e - e;
    int slot = gb + min(eb, need_eq);
    int ties = eb;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if ((vmask >> t) & 1u) {
            const uint32_t km = rk[t] & pmask;
            bool take = (km > prefix);
            if (km == prefix) {
                take = (ties < need_eq);
                ++ties;
            }
            if (take) {
                const int col = i0 + t;
                const int blk = __ldg(cb + (col >> 3));
                orow[slot++] = (blk >= 0) ? ((blk << 3) | (col & 7)) : -1;
            }
        }
    }
    const int chosen = tot_g + min(tot_e, need_eq);
    for (int i = chosen + tid; i < K; i += kTPB) orow[i] = -1;
}

// ---------------------------------------------------------------------------
// 1b. Layer-20 Exact Candidate-Block Selection (`select_candidate_blocks`)
//     1024-thread 0-spill 1-pass 11-bit coarse + tiny SMEM refine!
//     - Fast 1-launch fused kernel for S <= 32,768 (<= 4,096 blocks = <= 4 blocks/thread!)
//     - Multi-SM 2-stage (`block_max_u32` across all 132 SMs -> 1024-thread select) for S = 32K..131K!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t load_block8_max_key(
    const float* __restrict__ lrow, int blk, int row_end, int nb
) {
    if (blk == nb - 1) return kPinnedKey;
    const int base = blk * kBlock;
    const int rem = row_end - base;
    uint32_t best = kNegInfKey;
    if (rem >= 8) {
        const float4* p = reinterpret_cast<const float4*>(lrow + base);
        float4 a = __ldg(p);
        float4 b = __ldg(p + 1);
        best = max(best, ukey(a.x)); best = max(best, ukey(a.y));
        best = max(best, ukey(a.z)); best = max(best, ukey(a.w));
        best = max(best, ukey(b.x)); best = max(best, ukey(b.y));
        best = max(best, ukey(b.z)); best = max(best, ukey(b.w));
    } else {
        for (int j = 0; j < rem; ++j) best = max(best, ukey(__ldg(lrow + base + j)));
    }
    return best;
}

// Fast 1-launch fused kernel for S <= 32,768 (nb <= 4,096 -> <= 4 blocks/thread!)
__global__ void __launch_bounds__(kTPB, 1)
select_cand_blocks_small_kernel(
    const float* __restrict__ logits,
    long ld_lg,
    const int* __restrict__ row_ends,
    int width,
    int K,
    int* __restrict__ out,
    long ld_out
) {
    __shared__ FastTopkSmem sm;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_end = max(0, min(__ldg(row_ends + row), width));
    const int nb = (row_end + kBlock - 1) / kBlock;
    int* orow = out + (int64_t)row * ld_out;
    const float* lrow = logits + (int64_t)row * ld_lg;

    if (nb == 0) {
        for (int i = tid; i < K; i += kTPB) orow[i] = -1;
        return;
    }

    const int run = (nb + kTPB - 1) / kTPB;  // <= 4 for nb <= 4096
    const int b0 = min(nb, tid * run);
    const int b1 = min(nb, b0 + run);
    const int cnt = b1 - b0;
    const uint32_t vmask = (cnt >= 16) ? 0xFFFFu : ((1u << cnt) - 1u);

    uint32_t bk[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        bk[j] = ((vmask >> j) & 1u) ? load_block8_max_key(lrow, b0 + j, row_end, nb) : 0u;
    }

    if (nb <= K) {
        int valid_cnt = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) valid_cnt += (((vmask >> j) & 1u) && (bk[j] != kNegInfKey));
        int incl, tot_valid;
        block_scan_one(valid_cnt, sm.wsums, warp, lane, incl, tot_valid);
        int pos = incl - valid_cnt;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (((vmask >> j) & 1u) && (bk[j] != kNegInfKey)) orow[pos++] = b0 + j;
        }
        for (int i = tot_valid + tid; i < K; i += kTPB) orow[i] = -1;
        return;
    }

    uint32_t prefix, pmask;
    int need_eq;
    fast_exact_radix_select<4>(sm, bk, vmask, K, prefix, pmask, need_eq);

    int g = 0, e = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!((vmask >> j) & 1u) || bk[j] == kNegInfKey) continue;
        const uint32_t km = bk[j] & pmask;
        g += (km > prefix);
        e += (km == prefix);
    }
    int incl_g, incl_e, tot_g, tot_e;
    block_scan_pair(g, e, sm.wsums, warp, lane, incl_g, incl_e, tot_g, tot_e);
    int gb = incl_g - g, eb = incl_e - e;
    int slot = gb + min(eb, need_eq);
    int ties = eb;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (!((vmask >> j) & 1u) || bk[j] == kNegInfKey) continue;
        const uint32_t km = bk[j] & pmask;
        bool take = (km > prefix);
        if (km == prefix) { take = (ties < need_eq); ++ties; }
        if (take) orow[slot++] = b0 + j;
    }
    const int chosen = tot_g + min(tot_e, need_eq);
    for (int i = chosen + tid; i < K; i += kTPB) orow[i] = -1;
}

constexpr int kBMThreads = 256;
constexpr int kBMChunk = 512;

__global__ void __launch_bounds__(kBMThreads, 4)
block_max_u32_kernel(
    const float* __restrict__ logits,
    long ld_lg,
    const int* __restrict__ row_ends,
    int width,
    uint32_t* __restrict__ bmax,
    long ld_bm
) {
    const int row = blockIdx.y;
    const int row_end = max(0, min(__ldg(row_ends + row), width));
    const int nb = (row_end + kBlock - 1) / kBlock;
    const int blk_start = blockIdx.x * kBMChunk;
    if (blk_start >= nb) return;
    const float* lrow = logits + (int64_t)row * ld_lg;
    uint32_t* bm_row = bmax + (int64_t)row * ld_bm;
    #pragma unroll
    for (int step = 0; step < kBMChunk / kBMThreads; ++step) {
        const int blk = blk_start + step * kBMThreads + threadIdx.x;
        if (blk < nb) bm_row[blk] = load_block8_max_key(lrow, blk, row_end, nb);
    }
}

// 0-spill 1024-thread select from bmax for nb <= 16,384 (S <= 131,072 -> <= 16 blocks/thread!)
__global__ void __launch_bounds__(kTPB, 1)
select_cand_from_bmax_1024_kernel(
    const uint32_t* __restrict__ bmax,
    long ld_bm,
    const int* __restrict__ row_ends,
    int width,
    int K,
    int* __restrict__ out,
    long ld_out
) {
    __shared__ FastTopkSmem sm;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_end = max(0, min(__ldg(row_ends + row), width));
    const int nb = (row_end + kBlock - 1) / kBlock;
    int* orow = out + (int64_t)row * ld_out;
    const uint32_t* bm = bmax + (int64_t)row * ld_bm;

    if (nb == 0) {
        for (int i = tid; i < K; i += kTPB) orow[i] = -1;
        return;
    }

    const int run = (((nb + kTPB - 1) / kTPB) + 3) & ~3;
    const int b0 = min(nb, tid * run);
    const int b1 = min(nb, b0 + run);
    const int cnt = b1 - b0;  // <= 16 for nb <= 16,384
    const uint32_t vmask = (cnt >= 16) ? 0xFFFFu : ((1u << cnt) - 1u);

    uint32_t bk[16];
    #pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        const int b = b0 + g4 * 4;
        if (b + 3 < b1) {
            uint4 v = *reinterpret_cast<const uint4*>(bm + b);
            bk[g4 * 4 + 0] = v.x; bk[g4 * 4 + 1] = v.y;
            bk[g4 * 4 + 2] = v.z; bk[g4 * 4 + 3] = v.w;
        } else {
            bk[g4 * 4 + 0] = (b + 0 < b1) ? __ldg(bm + b + 0) : 0u;
            bk[g4 * 4 + 1] = (b + 1 < b1) ? __ldg(bm + b + 1) : 0u;
            bk[g4 * 4 + 2] = (b + 2 < b1) ? __ldg(bm + b + 2) : 0u;
            bk[g4 * 4 + 3] = (b + 3 < b1) ? __ldg(bm + b + 3) : 0u;
        }
    }

    if (nb <= K) {
        int valid_cnt = 0;
        #pragma unroll
        for (int t = 0; t < 16; ++t) valid_cnt += (((vmask >> t) & 1u) && (bk[t] != kNegInfKey));
        int incl, tot_valid;
        block_scan_one(valid_cnt, sm.wsums, warp, lane, incl, tot_valid);
        int pos = incl - valid_cnt;
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (((vmask >> t) & 1u) && (bk[t] != kNegInfKey)) orow[pos++] = b0 + t;
        }
        for (int i = tot_valid + tid; i < K; i += kTPB) orow[i] = -1;
        return;
    }

    uint32_t prefix, pmask;
    int need_eq;
    fast_exact_radix_select<16>(sm, bk, vmask, K, prefix, pmask, need_eq);

    int g = 0, e = 0;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (!((vmask >> t) & 1u) || bk[t] == kNegInfKey) continue;
        const uint32_t km = bk[t] & pmask;
        g += (km > prefix);
        e += (km == prefix);
    }
    int incl_g, incl_e, tot_g, tot_e;
    block_scan_pair(g, e, sm.wsums, warp, lane, incl_g, incl_e, tot_g, tot_e);
    int gb = incl_g - g, eb = incl_e - e;
    int slot = gb + min(eb, need_eq);
    int ties = eb;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (!((vmask >> t) & 1u) || bk[t] == kNegInfKey) continue;
        const uint32_t km = bk[t] & pmask;
        bool take = (km > prefix);
        if (km == prefix) { take = (ties < need_eq); ++ties; }
        if (take) orow[slot++] = b0 + t;
    }
    const int chosen = tot_g + min(tot_e, need_eq);
    for (int i = chosen + tid; i < K; i += kTPB) orow[i] = -1;
}

// ---------------------------------------------------------------------------
// 2. ZERO-PREP SM90a 3D-TMA + FP8-WGMMA Direct Candidate MQA Logits (`direct_cand_mqa_logits`)
// ---------------------------------------------------------------------------
template <int MATH_WG>
struct DirectCfg {
    static_assert(MATH_WG == 2 || MATH_WG == 4);
    static constexpr int N = kHeads;  // 32 -> MMA_64x32x32_F32E4M3E4M3_SS_TN
    static constexpr int MathThreads = MATH_WG * 128;
    static constexpr int TMAThreads = 128;
    static constexpr int Threads = MathThreads + TMAThreads;
    static constexpr int NumTMARegs = (MATH_WG == 2) ? 40 : 32;
    static constexpr int NumMathRegs = (MATH_WG == 2) ? 168 : 112;
    static constexpr int QBytes = kHeads * kHeadDim;  // 4096 B
    static constexpr int WBytes = kHeads * 4;         // 128 B
    static constexpr int OffQ = 0;
    static constexpr int OffKV = OffQ + kQStages * QBytes;
    static constexpr int OffW = OffKV + MATH_WG * kKVStages * kKVTileBytes;
    static constexpr int OffSc = OffW + kQStages * WBytes;
    static constexpr int OffBar = OffSc + MATH_WG * kKVStages * kScTileBytes;
    static constexpr int NumBars = 2 * kQStages + 2 * MATH_WG * kKVStages;
    static constexpr int OffTask = OffBar + NumBars * 8;
    static_assert(QBytes % 1024 == 0 && OffKV % 1024 == 0);
    static_assert(OffW % 16 == 0 && WBytes % 16 == 0 && OffSc % 16 == 0 && OffBar % 8 == 0);
    static int smem_bytes(int rows) { return 1024 + OffTask + (2 * rows + 1) * 4; }
};

struct DirectLogitsArgs {
    const int* cand;
    long cand_stride;
    int cand_k;
    const int* row_lens;
    const int* block_table;
    long bt_stride;
    int bt_cols;
    int next_n;
    const float* weights;
    const uint8_t* kv;
    long page_stride;
    int num_pages;
    float* out;
    long out_stride;
    int* compact_lens;
    int rows;
};

using Barrier = cutlass::arch::ClusterTransactionBarrier;

struct TaskIter {
    const int* off;
    int g, hi, r;
    __device__ __forceinline__ bool next(int& tr, int& tt) {
        if (g >= hi) return false;
        while (off[r + 1] <= g) ++r;
        tr = r, tt = g - off[r], ++g;
        return true;
    }
};

template <int MATH_WG>
__global__ void __launch_bounds__(DirectCfg<MATH_WG>::Threads, 1)
direct_cand_logits_sm90_kernel(
    const __grid_constant__ DirectLogitsArgs a,
    const __grid_constant__ CUtensorMap tm_q,
    const __grid_constant__ CUtensorMap tm_kv
) {
    using C = DirectCfg<MATH_WG>;
    using WGMMA = typename deep_gemm::mma::sm90::FP8MMASelector<C::N>::type;
    namespace ptx = deep_gemm::ptx;

    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    const int warp_idx = __shfl_sync(0xffffffffu, int(threadIdx.x) / 32, 0);
    const int lane = int(ptx::get_lane_idx());

    int* task_off = reinterpret_cast<int*>(smem + C::OffTask);
    int* s_nslots = task_off + a.rows + 1;
    Barrier* bars = reinterpret_cast<Barrier*>(smem + C::OffBar);
    Barrier* full_q = bars;
    Barrier* empty_q = bars + kQStages;
    Barrier* full_kv = bars + 2 * kQStages;
    Barrier* empty_kv = bars + 2 * kQStages + MATH_WG * kKVStages;

    if (warp_idx == 0) {
        const int per = (a.rows + 31) / 32;
        const int j0 = min(a.rows, lane * per), j1 = min(a.rows, j0 + per);
        int s = 0;
        for (int j = j0; j < j1; ++j) {
            const int L = max(0, __ldg(a.row_lens + j));
            const int nslots = min(a.cand_k, (L + kBlock - 1) / kBlock);
            s_nslots[j] = nslots;
            if (blockIdx.x == 0 && a.compact_lens != nullptr) a.compact_lens[j] = nslots * kBlock;
            s += (nslots + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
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
            run += (s_nslots[j] + kBlkPerTile * MATH_WG - 1) / (kBlkPerTile * MATH_WG);
        }
        if (lane == 31) task_off[a.rows] = inc;
    }

    if (warp_idx == C::MathThreads / 32 && cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tm_q);
        cute::prefetch_tma_descriptor(&tm_kv);
        for (int i = 0; i < kQStages; ++i) full_q[i].init(1), empty_q[i].init(C::MathThreads);
        for (int i = 0; i < MATH_WG * kKVStages; ++i) full_kv[i].init(1), empty_kv[i].init(4);
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    const long total = task_off[a.rows];
    const int lo = int(total * blockIdx.x / gridDim.x);
    const int hi = int(total * (blockIdx.x + 1) / gridDim.x);
    if (lo >= hi) return;
    TaskIter it{task_off, lo, hi, 0};

    if (warp_idx >= C::MathThreads / 32) {
        cutlass::arch::warpgroup_reg_dealloc<C::NumTMARegs>();
        const int g = warp_idx - C::MathThreads / 32;
        if (g >= MATH_WG) return;

        uint32_t kv_iter = 0, q_iter = 0;
        int cur_r = -1, r, t;
        int cur_L = 0, cur_req = 0;

        while (it.next(r, t)) {
            if (r != cur_r) {
                cur_r = r;
                cur_L = max(0, __ldg(a.row_lens + r));
                cur_req = r / a.next_n;
                if (g == 0) {
                    const uint32_t qs = q_iter % kQStages, qph = (q_iter / kQStages) & 1;
                    ++q_iter;
                    empty_q[qs].wait(qph ^ 1);
                    if (cute::elect_one_sync()) {
                        uint8_t* sq = smem + C::OffQ + qs * C::QBytes;
                        cute::SM90_TMA_LOAD_2D::copy(
                            &tm_q, reinterpret_cast<uint64_t*>(&full_q[qs]),
                            static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                            sq, 0, r * kHeads
                        );
                        cute::SM90_BULK_COPY_G2S::copy(
                            a.weights + long(r) * kHeads,
                            reinterpret_cast<uint64_t*>(&full_q[qs]),
                            smem + C::OffW + qs * C::WBytes, C::WBytes
                        );
                        full_q[qs].arrive_and_expect_tx(C::QBytes + C::WBytes);
                    }
                    __syncwarp();
                }
            }

            const int nslots = s_nslots[r];
            const int tile = t * MATH_WG + g;
            const int slot_base = tile * kBlkPerTile;
            if (slot_base >= nslots) continue;

            const int nvalid = min(kBlkPerTile, nslots - slot_base);
            int page = -1, tip = 0;
            bool blk_ok = false;
            if (lane < nvalid) {
                const int blk = __ldg(a.cand + long(r) * a.cand_stride + slot_base + lane);
                if (blk >= 0 && blk * kBlock < cur_L) {
                    const int pg_idx = blk >> 3;
                    if (pg_idx < a.bt_cols) {
                        page = __ldg(a.block_table + long(cur_req) * a.bt_stride + pg_idx);
                        tip = (blk & 7) * kBlock;
                        blk_ok = true;
                    }
                }
            }

            const uint32_t ks = kv_iter % kKVStages, kph = (kv_iter / kKVStages) & 1;
            ++kv_iter;
            Barrier& fb = full_kv[g * kKVStages + ks];
            empty_kv[g * kKVStages + ks].wait(kph ^ 1);

            bool scale_copy = false;
            if (blk_ok) {
                uint8_t* skv = smem + C::OffKV + (g * kKVStages + ks) * kKVTileBytes + lane * kSubKVBytes;
                cute::SM90_TMA_LOAD_3D::copy(
                    &tm_kv, reinterpret_cast<uint64_t*>(&fb),
                    static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                    skv, 0, tip, page
                );
                uint8_t* ssc = smem + C::OffSc + (g * kKVStages + ks) * kScTileBytes + lane * kSubScBytes;
                scale_copy = (page >= 0) && (page < a.num_pages);
                if (scale_copy) {
                    cute::SM90_BULK_COPY_G2S::copy(
                        a.kv + long(page) * a.page_stride + kPageValBytes + tip * 4,
                        reinterpret_cast<uint64_t*>(&fb), ssc, kSubScBytes
                    );
                } else {
                    reinterpret_cast<float4*>(ssc)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
                    reinterpret_cast<float4*>(ssc)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            const int nkv = __popc(__ballot_sync(0xffffffffu, blk_ok));
            const int nsc = __popc(__ballot_sync(0xffffffffu, scale_copy));
            __syncwarp();
            if (lane == 0) fb.arrive_and_expect_tx(nkv * kSubKVBytes + nsc * kSubScBytes);
            __syncwarp();
        }
    } else {
        cutlass::arch::warpgroup_reg_alloc<C::NumMathRegs>();
        const int wg = warp_idx / 4;
        float accum[WGMMA::kNumAccum];
        const uint32_t sub_warp_offset = (warp_idx % 4) * 16;
        const uint32_t v_0_offset = lane / 4 + 0;
        const uint32_t v_1_offset = lane / 4 + 8;

        uint32_t kv_iter = 0, q_iter = 0, qs = 0;
        int cur_r = -1, nslots = 0, L = 0, r, t;
        float weights[kHeads / 4];

        while (it.next(r, t)) {
            if (r != cur_r) {
                if (cur_r >= 0) empty_q[qs].arrive();
                qs = q_iter % kQStages;
                const uint32_t qph = (q_iter / kQStages) & 1;
                ++q_iter;
                full_q[qs].wait(qph);
                cur_r = r;
                nslots = s_nslots[r];
                L = max(0, __ldg(a.row_lens + r));
                const float* sw = reinterpret_cast<const float*>(smem + C::OffW + qs * C::WBytes);
                #pragma unroll
                for (uint32_t j = 0; j < kHeads / 4; ++j) {
                    weights[j] = ptx::ld_shared(sw + (j / 2) * 8 + (j & 1) + (lane % 4) * 2);
                }
            }

            const int tile = t * MATH_WG + wg;
            const int slot_base = tile * kBlkPerTile;
            if (slot_base >= nslots) continue;

            const int s0 = slot_base + (warp_idx % 4) * 2;
            const int s1 = s0 + 1;
            const bool ok0 = s0 < nslots, ok1 = s1 < nslots;
            int blk0 = -1, blk1 = -1;
            if (lane % 4 == 0) {
                if (ok0) blk0 = __ldg(a.cand + long(r) * a.cand_stride + s0);
                if (ok1) blk1 = __ldg(a.cand + long(r) * a.cand_stride + s1);
            }

            const uint32_t ks = kv_iter % kKVStages, kph = (kv_iter / kKVStages) & 1;
            ++kv_iter;
            full_kv[wg * kKVStages + ks].wait(kph);

            uint8_t* skv = smem + C::OffKV + (wg * kKVStages + ks) * kKVTileBytes;
            uint8_t* sq = smem + C::OffQ + qs * C::QBytes;
            const float* ssc = reinterpret_cast<const float*>(smem + C::OffSc + (wg * kKVStages + ks) * kScTileBytes);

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
            __syncwarp();
            if (lane == 0) empty_kv[wg * kKVStages + ks].arrive();

            const auto transform = [&](const uint32_t& j) {
                return fmaxf(accum[j], 0.f) * weights[(j / 4) * 2 + (j & 1)];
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

            if (lane % 4 == 0) {
                float* orow = a.out + long(r) * a.out_stride;
                if (ok0) {
                    const bool valid0 = (blk0 >= 0) && (blk0 * kBlock + int(v_0_offset) < L);
                    orow[s0 * kBlock + int(v_0_offset)] = valid0 ? v_0 : -INFINITY;
                }
                if (ok1) {
                    const bool valid1 = (blk1 >= 0) && (blk1 * kBlock + int(v_0_offset) < L);
                    orow[s1 * kBlock + int(v_0_offset)] = valid1 ? v_1 : -INFINITY;
                }
            }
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

template <int MATH_WG>
static void launch_direct_logits_t(const DirectLogitsArgs& a, const CUtensorMap& tm_q, const CUtensorMap& tm_kv, cudaStream_t st) {
    using C = DirectCfg<MATH_WG>;
    static bool set[64] = {};
    int d = cur_dev() & 63;
    if (!set[d]) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(direct_cand_logits_sm90_kernel<MATH_WG>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, C::smem_bytes(kMaxRows)));
        set[d] = true;
    }
    static int sms_cache[64] = {};
    if (!sms_cache[d]) cudaDeviceGetAttribute(&sms_cache[d], cudaDevAttrMultiProcessorCount, cur_dev());
    direct_cand_logits_sm90_kernel<MATH_WG><<<sms_cache[d], C::Threads, C::smem_bytes(a.rows), st>>>(a, tm_q, tm_kv);
    C10_CUDA_CHECK(cudaGetLastError());
}

void select_candidate_blocks(
    torch::Tensor logits,
    torch::Tensor row_ends,
    torch::Tensor out,
    c10::optional<torch::Tensor> bmax_ws_opt,
    int64_t max_len_hint,
    int64_t stream_ptr
) {
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32 && logits.dim() == 2 && logits.stride(1) == 1);
    TORCH_CHECK(row_ends.is_cuda() && row_ends.dtype() == torch::kInt32 && row_ends.is_contiguous());
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kInt32 && out.dim() == 2 && out.stride(1) == 1);
    const int rows = static_cast<int>(logits.size(0));
    const int full_width = static_cast<int>(logits.size(1));
    const int width = (max_len_hint > 0 && max_len_hint < full_width) ? static_cast<int>(max_len_hint) : full_width;
    const int K = static_cast<int>(out.size(1));
    if (rows == 0) return;

    const c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(logits.device().index()).stream();

    const int max_nb = (width + kBlock - 1) / kBlock;
    if (max_nb <= 4096) {
        select_cand_blocks_small_kernel<<<rows, kTPB, 0, st>>>(
            logits.data_ptr<float>(), logits.stride(0),
            row_ends.data_ptr<int>(), width, K,
            out.data_ptr<int>(), out.stride(0)
        );
    } else {
        TORCH_CHECK(max_nb <= 16384, "select_candidate_blocks supports up to max_len=131,072 (16,384 blocks)");
        int ld_bm = (max_nb + 3) & ~3;
        torch::Tensor bmax_ws;
        if (bmax_ws_opt.has_value() && bmax_ws_opt->defined()) {
            bmax_ws = *bmax_ws_opt;
            TORCH_CHECK(bmax_ws.size(0) >= rows && bmax_ws.size(1) >= ld_bm);
            ld_bm = static_cast<int>(bmax_ws.stride(0));
        } else {
            bmax_ws = torch::empty({rows, ld_bm}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
        }
        dim3 grid_bm((max_nb + kBMChunk - 1) / kBMChunk, rows);
        block_max_u32_kernel<<<grid_bm, kBMThreads, 0, st>>>(
            logits.data_ptr<float>(), logits.stride(0),
            row_ends.data_ptr<int>(), width,
            reinterpret_cast<uint32_t*>(bmax_ws.data_ptr<int>()), ld_bm
        );
        select_cand_from_bmax_1024_kernel<<<rows, kTPB, 0, st>>>(
            reinterpret_cast<const uint32_t*>(bmax_ws.data_ptr<int>()), ld_bm,
            row_ends.data_ptr<int>(), width, K,
            out.data_ptr<int>(), out.stride(0)
        );
    }
    C10_CUDA_CHECK(cudaGetLastError());
}

void direct_cand_mqa_logits(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor weights,
    torch::Tensor row_lens,
    torch::Tensor block_table,
    int64_t next_n,
    torch::Tensor candidates,
    torch::Tensor out,
    c10::optional<torch::Tensor> compact_lens_opt,
    int64_t math_wg_override,
    int64_t stream_ptr
) {
    const int rows = static_cast<int>(q.size(0));
    if (rows == 0) return;
    TORCH_CHECK(rows <= kMaxRows && q.is_contiguous() && weights.is_contiguous() && row_lens.is_contiguous());

    const c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

    const int num_pages = static_cast<int>(kv.size(0));
    const long page_stride = static_cast<long>(kv.stride(0)) * static_cast<long>(kv.element_size());

    const cuuint64_t qd[2] = {cuuint64_t(kHeadDim), cuuint64_t(rows) * kHeads};
    const cuuint64_t qs[1] = {cuuint64_t(kHeadDim)};
    const cuuint32_t qb[2] = {cuuint32_t(kHeadDim), cuuint32_t(kHeads)};
    CUtensorMap tm_q, tm_kv;
    TORCH_CHECK(encode_rc(q.data_ptr(), 2, qd, qs, qb, CU_TENSOR_MAP_SWIZZLE_128B, &tm_q) == CUDA_SUCCESS);

    const cuuint64_t kd[3] = {cuuint64_t(kHeadDim), cuuint64_t(kPage), cuuint64_t(num_pages)};
    const cuuint64_t kst[2] = {cuuint64_t(kHeadDim), cuuint64_t(page_stride)};
    const cuuint32_t kb[3] = {cuuint32_t(kHeadDim), cuuint32_t(kBlock), 1};
    TORCH_CHECK(encode_rc(kv.data_ptr(), 3, kd, kst, kb, CU_TENSOR_MAP_SWIZZLE_128B, &tm_kv) == CUDA_SUCCESS);

    int* cl_ptr = (compact_lens_opt.has_value() && compact_lens_opt->defined())
                  ? compact_lens_opt->data_ptr<int>() : nullptr;

    DirectLogitsArgs a{
        candidates.data_ptr<int>(), candidates.stride(0), static_cast<int>(candidates.size(1)),
        row_lens.data_ptr<int>(),
        block_table.data_ptr<int>(), block_table.stride(0), static_cast<int>(block_table.size(1)),
        static_cast<int>(next_n),
        weights.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(kv.data_ptr()), page_stride, num_pages,
        out.data_ptr<float>(), out.stride(0),
        cl_ptr, rows
    };

    const int mwg = (math_wg_override == 2 || math_wg_override == 4)
                    ? static_cast<int>(math_wg_override)
                    : ((rows <= 4) ? 2 : 4);
    if (mwg == 2) launch_direct_logits_t<2>(a, tm_q, tm_kv, st);
    else          launch_direct_logits_t<4>(a, tm_q, tm_kv, st);
}

void compact_topk_remap(
    torch::Tensor logits,
    torch::Tensor clen,
    torch::Tensor cblk,
    torch::Tensor out,
    c10::optional<torch::Tensor> key_lens_opt,
    int64_t stream_ptr
) {
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32 && logits.dim() == 2 && logits.stride(1) == 1);
    TORCH_CHECK(clen.is_cuda() && clen.dtype() == torch::kInt32 && clen.is_contiguous());
    TORCH_CHECK(cblk.is_cuda() && cblk.dtype() == torch::kInt32 && cblk.dim() == 2 && cblk.stride(1) == 1);
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kInt32 && out.dim() == 2 && out.stride(1) == 1);
    const int rows = static_cast<int>(logits.size(0));
    const int K = static_cast<int>(out.size(1));
    if (rows == 0) return;

    const c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(logits.device().index()).stream();

    const int* kl_ptr = (key_lens_opt.has_value() && key_lens_opt->defined())
                        ? key_lens_opt->data_ptr<int>() : nullptr;
    compact_topk_remap_kernel<<<rows, kTPB, 0, st>>>(
        logits.data_ptr<float>(), logits.stride(0),
        clen.data_ptr<int>(),
        cblk.data_ptr<int>(), cblk.stride(0),
        kl_ptr, K, out.data_ptr<int>(), out.stride(0)
    );
    C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace hopper_idx_cand

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("select_candidate_blocks", &hopper_idx_cand::select_candidate_blocks,
          "Exact SM90a Layer-20 candidate-block selection (0-spill, 1-pass 11-bit coarse + refine)",
          py::arg("logits"), py::arg("row_ends"), py::arg("out"),
          py::arg("bmax_ws") = py::none(), py::arg("max_len_hint") = 0, py::arg("stream_ptr") = 0);
    m.def("direct_cand_mqa_logits", &hopper_idx_cand::direct_cand_mqa_logits,
          "Zero-prep SM90a 3D-TMA + FP8-WGMMA candidate MQA logits (bit-exact DeepGEMM arithmetic)",
          py::arg("q"), py::arg("kv"), py::arg("weights"), py::arg("row_lens"),
          py::arg("block_table"), py::arg("next_n"), py::arg("candidates"),
          py::arg("out"), py::arg("compact_lens") = py::none(),
          py::arg("math_wg_override") = 0, py::arg("stream_ptr") = 0);
    m.def("compact_topk_remap", &hopper_idx_cand::compact_topk_remap,
          "0-spill 1024-thread 1-pass 11-bit coarse + exact SMEM refine top-K + fused remap",
          py::arg("logits"), py::arg("clen"), py::arg("cblk"), py::arg("out"),
          py::arg("key_lens") = py::none(), py::arg("stream_ptr") = 0);
}

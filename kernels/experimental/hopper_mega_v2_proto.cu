// SPDX-License-Identifier: Apache-2.0
// Zero-grid_barrier() Persistent Megakernel v2 Prototype (V3: I-Cache-Resident & Wave-Balanced):
//   - Compact SASS (.text tuned to fit Hopper SM90a 128 KB L1 / 16 KB L0 I-caches, 0 spills, 0 stack frame)
//   - Zero-stack-frame warp-per-token SMEM mHC update+collapse
//   - 100%-overlapped hc_attn_fn / hc_ffn_fn dots & Sinkhorn (FFN Sinkhorn on nt=2 CTAs 124..131!)
//   - 8-CTA float4 Top-6 + CTA0 register-counted CompactRoute broadcast
//   - Clean 3-phase Stage I with separate tight loops (Phase I-a unified sh_w13 + 64-row UINT64 TMA
//     split-K W13 with 76-item nt=2 tail reserve -> Phase I-b sh_w2 -> Phase I-c 2-barrier batched-fence
//     TMA W2 with warp-per-slot SMEM combine)
//   - Lossless TP=4 & TP=8, COMM_MODE=0 local & COMM_MODE=1 NVLink multimem.st Lamport AllReduce
// for DeepSeek-V4.1-Flash-1214 on Hopper SM90a (H200 SXM: 132 SMs, 227 KB SMEM/CTA).
//
// Adapts Hopper SM90a warp-specialized persistent ring-buffer (setmaxnreg 208/88),
// zero-grid_barrier() fine-grained relaxed+acq_rel counters, SMEM-resident 4-stream residual,
// and SparseMLA V4 E4M3 dequant ideas from:
//   - Sequester-AG/ds41h (Apache License, Version 2.0, Copyright 2026 Sequester AG)
//   - BRRR (Apache License, Version 2.0, Copyright 2026 Fraser Price)
// Reads native Humming MXFP4 MoE weights (via 3D TMA) and native packed MXFP8 GEMV weights
// directly (zero extra MoE VRAM, unified with Humming Prefill).

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "mega_v2_ptx.cuh"
#include "mega_v2_types.cuh"

namespace mega_v2 {

// ============================================================================
// Profiling helper
// ============================================================================
template <bool PROFILE>
__device__ __forceinline__ void stamp_prof(
    const MegaV2Workspace& ws, int layer, int c, int tid, int slot
) {
    if constexpr (PROFILE) {
        if (tid == 0 && ws.prof_ns != nullptr) {
            ws.prof_ns[(static_cast<int64_t>(layer) * NCTA + c) * NPROF + slot] = read_globaltimer();
        }
    }
}

// ============================================================================
// Ring buffer helpers (Producer = warp 8 lane 0, Consumers = warps 0..7)
// ============================================================================
__device__ __forceinline__ int prod_acquire(SmemCtrl& S, uint32_t p_seq) {
    int s = static_cast<int>(p_seq & (NS - 1));
    if (p_seq >= NS) {
        uint32_t ph = ((p_seq - NS) / NS) & 1u;
        mb_wait(su32(&S.empty[s]), ph);
    }
    return s;
}

__device__ __forceinline__ void prod_commit(SmemCtrl& S, int s, uint32_t bytes, uint32_t& p_seq) {
    if (bytes > 0u) {
        mb_expect(su32(&S.full[s]), bytes);
    } else {
        mb_arrive(su32(&S.full[s]));
    }
    p_seq++;
}

__device__ __forceinline__ int cons_acquire(SmemCtrl& S, uint32_t c_seq) {
    int s = static_cast<int>(c_seq & (NS - 1));
    uint32_t ph = (c_seq / NS) & 1u;
    mb_wait(su32(&S.full[s]), ph);
    return s;
}

__device__ __forceinline__ void cons_release(SmemCtrl& S, int s, int lane, uint32_t& c_seq) {
    cbar();
    fence_proxy_async_cta();
    if (lane == 0) mb_arrive(su32(&S.empty[s]));
    c_seq++;
}

// ============================================================================
// Consumer Helper 1: Compact Per-CTA MXFP8 16-row tile MMA (#pragma unroll 1 -> tiny I-cache!)
// ============================================================================
template <int K_STEP>
__device__ __forceinline__ void mxfp8_mma_chunk_smem(
    const uint8_t* w_stage,       // [K_STEP, 512] in SMEM
    const uint32_t* s_stage,      // [K_STEP] in SMEM
    const uint16_t* x_smem,       // [MAX_M, x_stride] in SMEM
    int M, int x_stride, int kg_base,
    int wk, int lane, int g, int q,
    float acc[4]
) {
    constexpr int ITERS = K_STEP / NCW;
    const uint32_t w_base = su32(w_stage);
    const uint32_t s_base = su32(s_stage);
    const uint32_t x_base = su32(x_smem);
    #pragma unroll 1
    for (int it = 0; it < ITERS; ++it) {
        const int kl = wk + it * NCW;
        const int kg = kg_base + kl;
        uint4 wv = lds128(w_base + static_cast<uint32_t>(kl * 512 + lane * 16));
        uint32_t sv = lds32(s_base + static_cast<uint32_t>(kl * 4));
        uint4 xv = (g < M)
            ? lds128(x_base + static_cast<uint32_t>((g * x_stride + kg * 32 + q * 8) * 2))
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_fp8_pairs(wv.x, sv, a0, a1);
        decode_fp8_pairs(wv.y, sv, a2, a3);
        decode_fp8_pairs(wv.z, sv, a4, a5);
        decode_fp8_pairs(wv.w, sv, a6, a7);
        mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, xv.x, xv.y);
        mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], a4, a5, a6, a7, xv.z, xv.w);
    }
}

__device__ __forceinline__ void store_mma_to_sred(
    SmemCtrl& S, int wk, int g, int q, int col_off, const float acc[4]
) {
    S.s_red[wk][2 * q][col_off + g]         = acc[0];
    S.s_red[wk][2 * q + 1][col_off + g]     = acc[1];
    S.s_red[wk][2 * q][col_off + g + 8]     = acc[2];
    S.s_red[wk][2 * q + 1][col_off + g + 8] = acc[3];
}

// ============================================================================
// Consumer Helper 2: Compact Exact Coalesced mHC 20-step Sinkhorn (#pragma unroll 1 -> ~1.5 KB!)
// ============================================================================
__device__ __forceinline__ void cons_mhc_sinkhorn_row(
    const float* mix_part,        // [MAX_M][25][132] coalesced across 132 CTAs!
    const float* hc_scale,        // [3]
    const float* hc_base,         // [24]
    float* post_out,              // [4]
    float* comb_out,              // [16]
    float* pre_out,               // [4]
    SmemCtrl& S,
    int m, int wk, int lane,
    float rms_eps, float hc_eps
) {
    const float* row_base = mix_part + static_cast<int64_t>(m) * HC_STATS * NCTA;
    #pragma unroll 1
    for (int st = wk; st < HC_STATS; st += NCW) {
        const float* sp = row_base + st * NCTA;
        float acc = 0.0f;
        if (lane < 32) {
            float4 v = *reinterpret_cast<const float4*>(sp + lane * 4);
            acc = (v.x + v.y) + (v.z + v.w);
        }
        if (lane == 0) {
            float4 tail = *reinterpret_cast<const float4*>(sp + 128);
            acc += (tail.x + tail.y) + (tail.z + tail.w);
        }
        acc = warp_sum(acc);
        if (lane == 0) S.s_hc_stats[st] = acc;
    }
    cbar();

    if (wk == 0 && lane < 16) {
        const float inv_rms = rsqrtf(S.s_hc_stats[HC_MIX] * (1.0f / static_cast<float>(HC * D)) + rms_eps);
        if (lane < HC) {
            float pre_logit  = fmaf(S.s_hc_stats[lane]      * inv_rms, hc_scale[0], hc_base[lane]);
            float post_logit = fmaf(S.s_hc_stats[HC + lane] * inv_rms, hc_scale[1], hc_base[HC + lane]);
            pre_out[lane]  = hc_sigmoid_exact(pre_logit) + hc_eps;
            post_out[lane] = hc_sigmoid_exact(post_logit) * 2.0f;
        }
        constexpr unsigned HM = 0x0000FFFFu;
        float val = fmaf(S.s_hc_stats[2 * HC + lane] * inv_rms, hc_scale[2], hc_base[2 * HC + lane]);
        float rmax = fmaxf(val, __shfl_xor_sync(HM, val, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 2));
        val = expf(val - rmax);
        float rs = val + __shfl_xor_sync(HM, val, 1);
        rs += __shfl_xor_sync(HM, rs, 2);
        val = val / rs + hc_eps;
        float cs = val + __shfl_xor_sync(HM, val, 4);
        cs += __shfl_xor_sync(HM, cs, 8);
        val = val / (cs + hc_eps);
        #pragma unroll 1
        for (int it = 1; it < 20; ++it) {
            rs = val + __shfl_xor_sync(HM, val, 1);
            rs += __shfl_xor_sync(HM, rs, 2);
            val = val / (rs + hc_eps);
            cs = val + __shfl_xor_sync(HM, val, 4);
            cs += __shfl_xor_sync(HM, cs, 8);
            val = val / (cs + hc_eps);
        }
        comb_out[lane] = val;
    }
    cbar();
}

// ============================================================================
// Consumer Helper 3: Fast Single-Pass LDS.128/LDS.64 per-CTA hc_fn dot products
// ============================================================================
__device__ __forceinline__ void cons_mhc_fn_dots(
    const uint8_t* fn_stage,      // [24][4][ncols] float32 in ring[s]
    const SmemCtrl& S,
    float* mix_par_base,          // [MAX_M][25][132]
    int c, int M, int ncols, int wk, int lane
) {
    const int mix0 = wk * 3;
    const int total_k4 = ncols; // 48 float4s (nt=3 -> 2 iters) or 32 float4s (nt=2 -> 1 iter)
    const uint32_t fn_saddr = su32(fn_stage);
    float d0[MAX_M], d1[MAX_M], d2[MAX_M], sq[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        d0[m] = 0.0f; d1[m] = 0.0f; d2[m] = 0.0f; sq[m] = 0.0f;
    }

    #pragma unroll 1
    for (int v = lane; v < total_k4; v += 32) {
        int st, j4;
        if (ncols == 32) {
            st = v >> 3;
            j4 = (v & 7) << 2;
        } else {
            st = (v < 12) ? 0 : ((v < 24) ? 1 : ((v < 36) ? 2 : 3));
            j4 = (v - st * 12) << 2;
        }
        uint4 u0 = lds128(fn_saddr + static_cast<uint32_t>(((mix0 + 0) * total_k4 + v) * 16));
        uint4 u1 = lds128(fn_saddr + static_cast<uint32_t>(((mix0 + 1) * total_k4 + v) * 16));
        uint4 u2 = lds128(fn_saddr + static_cast<uint32_t>(((mix0 + 2) * total_k4 + v) * 16));
        float4 w0 = *reinterpret_cast<const float4*>(&u0);
        float4 w1 = *reinterpret_cast<const float4*>(&u1);
        float4 w2 = *reinterpret_cast<const float4*>(&u2);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint2 xh = lds64(su32(&S.s_res[m][st][j4]));
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xh.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xh.y));
                d0[m] = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, fmaf(w0.z, f1.x, fmaf(w0.w, f1.y, d0[m]))));
                d1[m] = fmaf(w1.x, f0.x, fmaf(w1.y, f0.y, fmaf(w1.z, f1.x, fmaf(w1.w, f1.y, d1[m]))));
                d2[m] = fmaf(w2.x, f0.x, fmaf(w2.y, f0.y, fmaf(w2.z, f1.x, fmaf(w2.w, f1.y, d2[m]))));
                if (wk == 0) {
                    sq[m] = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq[m]))));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s0 = warp_sum(d0[m]);
            float s1 = warp_sum(d1[m]);
            float s2 = warp_sum(d2[m]);
            float sr = (wk == 0) ? warp_sum(sq[m]) : 0.0f;
            if (lane == 0) {
                float* mbase = mix_par_base + static_cast<int64_t>(m) * HC_STATS * NCTA + c;
                mbase[(mix0 + 0) * NCTA] = s0;
                mbase[(mix0 + 1) * NCTA] = s1;
                mbase[(mix0 + 2) * NCTA] = s2;
                if (wk == 0) mbase[HC_MIX * NCTA] = sr;
            }
        }
    }
}

// ============================================================================
// Consumer Helper 4: Per-CTA AllReduce Seam (COMM_MODE=0 local / 1 multimem.st)
// ============================================================================
template <int SHAPE_TP, int COMM_MODE>
__device__ __forceinline__ void cons_allreduce_slice(
    const MegaV2Workspace& ws, SmemCtrl& S,
    int M, int col0, int ncols, int tid
) {
    if constexpr (COMM_MODE == 1) {
        const uint32_t gen = S.lamport_gen;
        const int vecs_per_row = ncols >> 3;
        const int total_vecs = M * vecs_per_row;
        for (int idx = tid; idx < total_vecs; idx += CTH) {
            int m = idx / vecs_per_row;
            int v = idx - m * vecs_per_row;
            int j = v * 8;
            uint4 val = *reinterpret_cast<const uint4*>(&S.s_yp[m][j]);
            val.x = sanitize_neg_zero_bf16x2(val.x);
            val.y = sanitize_neg_zero_bf16x2(val.y);
            val.z = sanitize_neg_zero_bf16x2(val.z);
            val.w = sanitize_neg_zero_bf16x2(val.w);
            int64_t slot = ((static_cast<int64_t>(gen * SHAPE_TP + ws.rank) * ws.capacity_m) + m) * D + col0 + j;
            stmc_bf16x8(ws.mailbox_multicast + slot * 2, val.x, val.y, val.z, val.w);
        }
        const uint4 neg_zero_v4 = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
        for (int idx = tid; idx < total_vecs; idx += CTH) {
            int m = idx / vecs_per_row;
            int v = idx - m * vecs_per_row;
            int j = v * 8;
            uint4 frags[SHAPE_TP];
            bool dirty = true;
            while (dirty) {
                dirty = false;
                #pragma unroll
                for (int r = 0; r < SHAPE_TP; ++r) {
                    int64_t slot = ((static_cast<int64_t>(gen * SHAPE_TP + r) * ws.capacity_m) + m) * D + col0 + j;
                    uint4 f = ld_rlx_sys_v4(ws.mailbox_local + slot);
                    dirty = dirty || frag_has_neg_zero(f);
                    frags[r] = f;
                }
            }
            fence_acq_rel_sys();
            #pragma unroll
            for (int r = 0; r < SHAPE_TP; ++r) {
                int64_t slot = ((static_cast<int64_t>(gen * SHAPE_TP + r) * ws.capacity_m) + m) * D + col0 + j;
                st_rlx_sys_v4(ws.mailbox_local + slot, neg_zero_v4);
            }
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int r = 0; r < SHAPE_TP; ++r) {
                float tmp[8];
                unpack_bf16x8_f32(frags[r], tmp);
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += tmp[e];
            }
            *reinterpret_cast<uint4*>(&S.s_yp[m][j]) = pack_f32_bf16x8(acc);
        }
        cbar();
        if (tid == 0) {
            S.lamport_gen = (gen + 1u) % static_cast<uint32_t>(LAMPORT_GENS);
        }
        cbar();
    }
}

// ============================================================================
// Consumer Helper 5: Compact Stage A6 SparseMLA (L0/L1 I-cache friendly!)
// ============================================================================
template <int SHAPE_TP, bool PROFILE>
__device__ __forceinline__ void cons_sparse_mla(
    const MegaV2Workspace& ws, const MegaV2LayerDesc& L, const MegaV2LaunchParams& P,
    SmemUnion& u, int l, int par, int c, int M, int tid, int wk, int lane
) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    const int row = c >> 4;
    const int ch  = c & 15;
    const int first = ch * AK;
    const int g = lane >> 2;
    const int tq = lane & 3;
    MlaSmem& sm = u.mla;

    if (tid == 0) {
        spin_ge_rlx(&ws.attn_cnt[par].C_QB, 128u);
        spin_ge_rlx(&ws.attn_cnt[par].C_INS, static_cast<uint32_t>(M));
    }
    cbar();

    const uint16_t* q_row = ws.q + (static_cast<int64_t>(par) * MAX_M + row) * (16 * HEAD_DIM);
    #pragma unroll
    for (int i = tid; i < 16 * HEAD_DIM / 8; i += CTH) {
        int h = i >> 6;
        int d = (i & 63) << 3;
        uint4 v = (h < LOCAL_HEADS)
            ? ld_g_v4(q_row + h * HEAD_DIM + d)
            : make_uint4(0u, 0u, 0u, 0u);
        sts128(sm.sQ + swz512(h, d), v);
    }

    if (tid < AK) {
        const int j = first + tid;
        long long doff = -1, soff = 0;
        if (j < 128) {
            int swa_len = __ldg(L.swa_lens + row);
            int idx = __ldg(L.swa_indices + static_cast<int64_t>(row) * L.swa_idx_stride + j);
            if (j < swa_len && idx >= 0 && idx < L.swa_slots) {
                int pg = idx / L.swa_bs;
                int ps = idx - pg * L.swa_bs;
                long long base = static_cast<long long>(pg) * L.swa_page_stride;
                doff = base + static_cast<long long>(ps) * REC_DATA;
                soff = base + static_cast<long long>(L.swa_bs) * REC_DATA + ps * REC_SCALE;
            }
        } else if (j < MAX_TOTAL_KV) {
            int cmp_len = __ldg(L.cmp_lens + row);
            int cj = j - 128;
            int idx = __ldg(L.cmp_indices + static_cast<int64_t>(row) * L.cmp_idx_stride + cj);
            if (cj < cmp_len && idx >= 0 && idx < L.cmp_slots) {
                int pg = idx / L.cmp_bs;
                int ps = idx - pg * L.cmp_bs;
                long long base = static_cast<long long>(pg) * L.cmp_page_stride;
                doff = base + static_cast<long long>(ps) * REC_DATA;
                soff = base + static_cast<long long>(L.cmp_bs) * REC_DATA + ps * REC_SCALE;
            }
        }
        sm.soff[tid] = make_longlong2(doff, soff);
    }
    cbar();

    {
        constexpr int KI = KROWS / NCW; // 6
        uint4 raw[KI], rope[KI];
        uint32_t sexp[KI];
        #pragma unroll
        for (int i = 0; i < KI; ++i) {
            int k = i * NCW + wk;
            raw[i] = make_uint4(0u, 0u, 0u, 0u);
            rope[i] = make_uint4(0u, 0u, 0u, 0u);
            sexp[i] = 0u;
            longlong2 off = (k < AK) ? sm.soff[k] : make_longlong2(-1, 0);
            if (off.x >= 0) {
                const uint8_t* base = (first + k < 128) ? L.swa_kv_cache : L.cmp_kv_cache;
                const uint8_t* rec = base + off.x;
                raw[i] = ld_stream_v4(rec + 16 * lane);
                if (lane < 4) rope[i] = ld_stream_v4(rec + 512 + 16 * lane);
                if (lane < 28) sexp[i] = __ldg(base + off.y + (lane >> 2));
            }
        }
        #pragma unroll
        for (int i = 0; i < KI; ++i) {
            int k = i * NCW + wk;
            if (lane < 28) {
                uint4 lo, hi;
                dequant16_v4(raw[i], sexp[i], lo, hi);
                sts128(sm.sK + swz512(k, 16 * lane), lo);
                sts128(sm.sK + swz512(k, 16 * lane + 8), hi);
            } else {
                sts128(sm.sK + swz512(k, NOPE + 8 * (lane - 28)), raw[i]);
            }
            if (lane < 4) sts128(sm.sK + swz512(k, NOPE + 32 + 8 * lane), rope[i]);
        }
    }
    cbar();

    {
        const int dg = wk & 3;
        const int kh = wk >> 2;
        float s0[4] = {0, 0, 0, 0};
        float s1[4] = {0, 0, 0, 0};
        float s2[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            uint32_t qa0[4], qa1[4];
            ldsm_x4(qa0, sm.sQ + swz512(lane & 15, dg * 128 + kp * 32 + 0  + (lane >> 4) * 8));
            ldsm_x4(qa1, sm.sQ + swz512(lane & 15, dg * 128 + kp * 32 + 16 + (lane >> 4) * 8));
            {
                uint32_t kb[4];
                ldsm_x4(kb, sm.sK + swz512(kh * 8 + (lane & 7), dg * 128 + kp * 32 + (lane >> 3) * 8));
                hmma_bf16(s0, qa0[0], qa0[1], qa0[2], qa0[3], kb[0], kb[1]);
                hmma_bf16(s0, qa1[0], qa1[1], qa1[2], qa1[3], kb[2], kb[3]);
            }
            {
                uint32_t kb[4];
                ldsm_x4(kb, sm.sK + swz512((kh + 2) * 8 + (lane & 7), dg * 128 + kp * 32 + (lane >> 3) * 8));
                hmma_bf16(s1, qa0[0], qa0[1], qa0[2], qa0[3], kb[0], kb[1]);
                hmma_bf16(s1, qa1[0], qa1[1], qa1[2], qa1[3], kb[2], kb[3]);
            }
            if (kh == 0) {
                uint32_t kb[4];
                ldsm_x4(kb, sm.sK + swz512(4 * 8 + (lane & 7), dg * 128 + kp * 32 + (lane >> 3) * 8));
                hmma_bf16(s2, qa0[0], qa0[1], qa0[2], qa0[3], kb[0], kb[1]);
                hmma_bf16(s2, qa1[0], qa1[1], qa1[2], qa1[3], kb[2], kb[3]);
            }
        }
        auto st_s = [&](int t, const float (&sv)[4]) {
            *reinterpret_cast<float2*>(&sm.sS[dg][g][t * 8 + 2 * tq])     = make_float2(sv[0], sv[1]);
            *reinterpret_cast<float2*>(&sm.sS[dg][g + 8][t * 8 + 2 * tq]) = make_float2(sv[2], sv[3]);
        };
        st_s(kh, s0);
        st_s(kh + 2, s1);
        if (kh == 0) st_s(4, s2);
    }
    cbar();

    {
        const int h  = tid >> 4;
        const int kl = tid & 15;
        float v[3];
        float mx = -INFINITY;
        #pragma unroll
        for (int jj = 0; jj < 3; ++jj) {
            int k = kl + 16 * jj;
            float x = -INFINITY;
            if (k < AK && sm.soff[k].x >= 0) {
                float acc = sm.sS[0][h][k] + sm.sS[1][h][k] + sm.sS[2][h][k] + sm.sS[3][h][k];
                x = acc * P.attn_scale_log2;
            }
            v[jj] = x;
            mx = fmaxf(mx, x);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        float sum = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < 3; ++jj) {
            int k = kl + 16 * jj;
            float e = (v[jj] == -INFINITY) ? 0.0f : exp2f(v[jj] - mx);
            sum += e;
            sm.sP[h * 56 + k] = __float2bfloat16_rn(e);
        }
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        if (kl == 0) {
            sm.m_chunk[h] = mx;
            sm.l_chunk[h] = sum;
        }
    }
    cbar();

    {
        float o[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            uint32_t pa[4];
            ldsm_x4(pa, sm.sP + (lane & 15) * 56 + ks * 16 + (lane >> 4) * 8);
            #pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
                uint32_t vb[4];
                ldsm_x4_t(vb, sm.sK + swz512(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                             wk * 64 + nt * 8 + (lane >> 4) * 8));
                hmma_bf16(o[nt],     pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
                hmma_bf16(o[nt + 1], pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);
            }
        }
        float* part_dst = ws.mla_part + (((static_cast<int64_t>(par) * MAX_M + row) * ANCH + ch) * 16) * HEAD_DIM;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int d = wk * 64 + nt * 8 + 2 * tq;
            if (g < LOCAL_HEADS) {
                *reinterpret_cast<float2*>(part_dst + g * HEAD_DIM + d) = make_float2(o[nt][0], o[nt][1]);
            }
            if (g + 8 < LOCAL_HEADS) {
                *reinterpret_cast<float2*>(part_dst + (g + 8) * HEAD_DIM + d) = make_float2(o[nt][2], o[nt][3]);
            }
        }
        if (tid < LOCAL_HEADS) {
            float* st_dst = ws.mla_stats + (((static_cast<int64_t>(par) * MAX_M + row) * ANCH + ch) * 16 + tid) * 2;
            *reinterpret_cast<float2*>(st_dst) = make_float2(sm.m_chunk[tid], sm.l_chunk[tid]);
        }
    }
    cbar();
    if (tid == 0) red_rel(&ws.attn_cnt[par].C_AT[row], 1u);
    stamp_prof<PROFILE>(ws, l, c, tid, P_A6_MLA_PART_END);

    if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_AT[row], static_cast<uint32_t>(ANCH));
    cbar();

    const int h   = tid >> 4;
    const int seg = tid & 15;
    if (h < LOCAL_HEADS) {
        const int d0 = ch * 32 + seg * 2;
        const float sink2 = __ldg(L.attn_sink + h) * LOG2E;
        const float* stats_row = ws.mla_stats + (static_cast<int64_t>(par) * MAX_M + row) * (ANCH * 16 * 2);
        const float* part_row  = ws.mla_part  + (static_cast<int64_t>(par) * MAX_M + row) * (ANCH * 16 * HEAD_DIM);

        float mc[ANCH], lc[ANCH], v0c[ANCH], v1c[ANCH];
        float top_k = -INFINITY;
        #pragma unroll
        for (int k = 0; k < ANCH; ++k) {
            float2 st = *reinterpret_cast<const float2*>(stats_row + (k * 16 + h) * 2);
            mc[k] = st.x;
            lc[k] = st.y;
            top_k = fmaxf(top_k, st.x);
            float2 pv = *reinterpret_cast<const float2*>(part_row + (k * 16 + h) * HEAD_DIM + d0);
            v0c[k] = pv.x;
            v1c[k] = pv.y;
        }
        const float mt = fmaxf(sink2, top_k);
        float den = (sink2 == -INFINITY) ? 0.0f : exp2f(sink2 - mt);
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < ANCH; ++k) {
            float w = (mc[k] == -INFINITY) ? 0.0f : exp2f(mc[k] - mt);
            den  += w * lc[k];
            acc0 += w * v0c[k];
            acc1 += w * v1c[k];
        }
        const bool valid = (top_k != -INFINITY && den > 0.0f && mt < INFINITY);
        float r0 = valid ? round_bf16_f32(__fdiv_rn(acc0, den)) : 0.0f;
        float r1 = valid ? round_bf16_f32(__fdiv_rn(acc1, den)) : 0.0f;
        if (d0 >= NOPE) {
            int64_t pos = P.positions[row];
            const float* cs = L.cos_sin + pos * L.cos_sin_stride;
            int pair = (d0 - NOPE) >> 1;
            float cc = cs[pair], ss = cs[32 + pair];
            float t0 = r0 * cc + r1 * ss;
            r1 = r1 * cc - r0 * ss;
            r0 = t0;
        }
        uint16_t* out_dst = ws.attn_out + ((static_cast<int64_t>(par) * MAX_M + row) * LOCAL_HEADS + h) * HEAD_DIM + d0;
        *reinterpret_cast<uint32_t*>(out_dst) = pack_bf16x2(r0, r1);
    }
    cbar();
    if (tid == 0) red_rel(&ws.attn_cnt[par].C_O, 1u);
}

// ============================================================================
// Consumer Helper 6: Compact Tensor Core BF16 MMA Router (120 CTAs = 24x5!)
// ============================================================================
__device__ __forceinline__ void cons_router_mma(
    const MegaV2Workspace& ws,
    uint8_t (&ring)[NS][STAGE], SmemUnion& u, SmemCtrl& S,
    int par, int c, int M, int tid, int wk, int lane, int g, int q, uint32_t& c_seq
) {
    const int n_tile = c / 5;
    const int sp     = c - n_tile * 5;
    const int kg0    = sp * 32;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int st = 0; st < 2; ++st) {
        int stg = cons_acquire(S, c_seq);
        const uint32_t w_base = su32(ring[stg]);
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            int kl = wk + it * NCW;
            int kg = kg0 + st * 16 + kl;
            uint4 a_lo = lds128(w_base + static_cast<uint32_t>((kl * 64 + lane) * 16));
            uint4 a_hi = lds128(w_base + static_cast<uint32_t>((kl * 64 + 32 + lane) * 16));
            uint32_t b0_0 = 0u, b0_1 = 0u, b1_0 = 0u, b1_1 = 0u;
            if (g < M) {
                uint32_t x_saddr = su32(&u.x_img[g][kg * 32]);
                b0_0 = lds32(x_saddr + static_cast<uint32_t>(q * 4));
                b0_1 = lds32(x_saddr + static_cast<uint32_t>(q * 4 + 16));
                b1_0 = lds32(x_saddr + static_cast<uint32_t>(32 + q * 4));
                b1_1 = lds32(x_saddr + static_cast<uint32_t>(32 + q * 4 + 16));
            }
            mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], a_lo.x, a_lo.y, a_lo.z, a_lo.w, b0_0, b0_1);
            mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], a_hi.x, a_hi.y, a_hi.z, a_hi.w, b1_0, b1_1);
        }
        cons_release(S, stg, lane, c_seq);
    }
    store_mma_to_sred(S, wk, g, q, 0, acc);
    cbar();

    float* dst_sp = ws.router_part + (static_cast<int64_t>(par) * 5 + sp) * (MAX_M * NE) + n_tile * 16;
    for (int idx = tid; idx < M * 4; idx += CTH) {
        int m = idx >> 2, c4 = (idx & 3) << 2;
        float4 v = make_float4(S.s_red[0][m][c4], S.s_red[0][m][c4 + 1], S.s_red[0][m][c4 + 2], S.s_red[0][m][c4 + 3]);
        #pragma unroll
        for (int w = 1; w < NCW; ++w) {
            v.x += S.s_red[w][m][c4];     v.y += S.s_red[w][m][c4 + 1];
            v.z += S.s_red[w][m][c4 + 2]; v.w += S.s_red[w][m][c4 + 3];
        }
        *reinterpret_cast<float4*>(dst_sp + m * NE + c4) = v;
    }
    cbar();
    if (tid == 0) red_rel(&ws.ffn_cnt[par].C_RT, 1u);
}

// ============================================================================
// Consumer Helper 7: Zero-Stack-Frame 8-CTA float4 Top-6 + Register-Counted CompactRoute
// ============================================================================
__device__ __forceinline__ void cons_topk_row_8cta(
    const MegaV2Workspace& ws, const MegaV2LayerDesc& L, const MegaV2LaunchParams& P,
    SmemCtrl& S, int par, int row, int tid, int wk, int lane
) {
    if (tid < 96) {
        const int e0 = tid * 4;
        const float* pb = ws.router_part + static_cast<int64_t>(par) * 5 * (MAX_M * NE) + row * NE + e0;
        constexpr int SP_STRIDE = MAX_M * NE;
        float4 b = *reinterpret_cast<const float4*>(L.router_bias + e0);
        float4 lg = *reinterpret_cast<const float4*>(pb);
        #pragma unroll
        for (int s = 1; s < 5; ++s) {
            float4 p = *reinterpret_cast<const float4*>(pb + s * SP_STRIDE);
            lg.x += p.x; lg.y += p.y; lg.z += p.z; lg.w += p.w;
        }
        auto eval_sc = [](float l, float bi, float& w_out) -> float {
            float sp = (l > 20.0f) ? l : __logf(1.0f + __expf(l));
            float w  = sqrtf(sp);
            float sc = w + bi;
            if (sc != sc) sc = -1e30f;
            w_out = w;
            return sc;
        };
        float w0, w1, w2, w3;
        float c0 = eval_sc(lg.x, b.x, w0);
        float c1 = eval_sc(lg.y, b.y, w1);
        float c2 = eval_sc(lg.z, b.z, w2);
        float c3 = eval_sc(lg.w, b.w, w3);

        #pragma unroll 1
        for (int sl = 0; sl < TOPK; ++sl) {
            float bsc = c0, bw = w0; int be = e0;
            if (c1 > bsc) { bsc = c1; bw = w1; be = e0 + 1; }
            if (c2 > bsc) { bsc = c2; bw = w2; be = e0 + 2; }
            if (c3 > bsc) { bsc = c3; bw = w3; be = e0 + 3; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float osc = __shfl_xor_sync(0xFFFFFFFFu, bsc, off);
                int oe    = __shfl_xor_sync(0xFFFFFFFFu, be,  off);
                float ow  = __shfl_xor_sync(0xFFFFFFFFu, bw,  off);
                if (osc > bsc || (osc == bsc && oe < be)) {
                    bsc = osc; be = oe; bw = ow;
                }
            }
            if (lane == 0) {
                S.s_wsc[wk][sl] = bsc;
                S.s_ww[wk][sl]  = bw;
                S.s_we[wk][sl]  = be;
            }
            if (be == e0)     c0 = -INFINITY;
            if (be == e0 + 1) c1 = -INFINITY;
            if (be == e0 + 2) c2 = -INFINITY;
            if (be == e0 + 3) c3 = -INFINITY;
        }
    }
    cbar();
    if (tid == 0) {
        int i0 = 0, i1 = 0, i2 = 0;
        float sw[TOPK];
        int   se[TOPK];
        #pragma unroll 1
        for (int s = 0; s < TOPK; ++s) {
            float s0 = S.s_wsc[0][i0], s1 = S.s_wsc[1][i1], s2 = S.s_wsc[2][i2];
            int   e0 = S.s_we[0][i0],  e1 = S.s_we[1][i1],  e2 = S.s_we[2][i2];
            int bw = 0; float bsc = s0; int be = e0;
            if (s1 > bsc || (s1 == bsc && e1 < be)) { bw = 1; bsc = s1; be = e1; }
            if (s2 > bsc || (s2 == bsc && e2 < be)) { bw = 2; bsc = s2; be = e2; }
            se[s] = be;
            if (bw == 0)      sw[s] = S.s_ww[0][i0++];
            else if (bw == 1) sw[s] = S.s_ww[1][i1++];
            else              sw[s] = S.s_ww[2][i2++];
        }
        float den = 1e-20f;
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) den += sw[s];
        float inv = P.route_scale / den;
        int*   dst_id = ws.tk_id + (par * MAX_M + row) * TOPK;
        float* dst_wt = ws.tk_wt + (par * MAX_M + row) * TOPK;
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            dst_id[s] = se[s];
            dst_wt[s] = sw[s] * inv;
        }
        red_rel(&ws.ffn_cnt[par].C_TOPK_ROW, 1u);
    }
    cbar();
}

__device__ __forceinline__ void cons_cta0_build_compact_route(
    const MegaV2Workspace& ws, SmemCtrl& S, int par, int M, int tid, int wk, int lane
) {
    if (tid == 0) spin_ge_rlx(&ws.ffn_cnt[par].C_TOPK_ROW, static_cast<uint32_t>(M));
    cbar();

    // Parallel 384-slot histogram + warp prefix sum in S.s_red (~0.83 us vs 7.39 us serial!)
    int* s_cnt  = reinterpret_cast<int*>(&S.s_red[0][0][0]); // [384]
    int* s_eid  = s_cnt + 384;                               // [384]
    int* s_slot = s_cnt + 768;                               // [384]
    int* s_wsum = s_cnt + 1152;                              // [8]
    const int total_r = M * TOPK;
    const int*   src_id = ws.tk_id + par * MAX_M * TOPK;
    const float* src_wt = ws.tk_wt + par * MAX_M * TOPK;
    CompactRoute& R = ws.route[par];

    s_cnt[tid] = 0;
    if (tid < 128) s_cnt[256 + tid] = 0;
    cbar();

    if (tid < total_r) atomicAdd(&s_cnt[src_id[tid]], 1);
    cbar();

    int c0 = s_cnt[tid];
    int c1 = (tid < 128) ? s_cnt[256 + tid] : 0;
    int a0 = (c0 > 0) ? 1 : 0;
    int a1 = (c1 > 0) ? 1 : 0;
    int ps = a0 + a1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int p = __shfl_up_sync(0xFFFFFFFFu, ps, off);
        if (lane >= off) ps += p;
    }
    if (lane == 31) s_wsum[wk] = ps;
    cbar();

    if (wk == 0 && lane < 8) {
        int wv = s_wsum[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int p = __shfl_up_sync(0x000000FFu, wv, off);
            if (lane >= off) wv += p;
        }
        s_wsum[lane] = wv;
        if (lane == 7) R.num_exp = wv;
    }
    cbar();

    int base = ((wk > 0) ? s_wsum[wk - 1] : 0) + (ps - (a0 + a1));
    if (a0) {
        s_eid[tid] = base;
        R.exp_id[base]  = tid;
        R.exp_cnt[base] = c0;
        s_slot[tid] = 0;
        base++;
    }
    if (a1) {
        s_eid[256 + tid] = base;
        R.exp_id[base]  = 256 + tid;
        R.exp_cnt[base] = c1;
        s_slot[256 + tid] = 0;
    }
    cbar();

    if (tid < total_r) {
        int e  = src_id[tid];
        int t  = s_eid[e];
        int sl = atomicAdd(&s_slot[e], 1);
        R.exp_tok[t][sl] = static_cast<uint8_t>(tid / TOPK);
        R.exp_wt[t][sl]  = src_wt[tid];
    }
    cbar();
    if (tid == 0) red_rel(&ws.ffn_cnt[par].C_ROUTE_RDY, 1u);
}

__device__ __forceinline__ void cons_load_compact_route_to_smem(
    const MegaV2Workspace& ws, SmemCtrl& S, int par, int tid
) {
    const CompactRoute& R = ws.route[par];
    if (tid == 0) S.s_num_exp = R.num_exp;
    cbar();
    const int nexp = S.s_num_exp;
    if (tid < nexp) {
        S.s_exp_id[tid]  = R.exp_id[tid];
        S.s_exp_cnt[tid] = R.exp_cnt[tid];
    }
    for (int i = tid; i < nexp * MAX_M; i += CTH) {
        int t = i >> 3;
        int s = i & 7;
        S.s_exp_tok[t][s] = R.exp_tok[t][s];
        S.s_exp_wt[t][s]  = R.exp_wt[t][s];
    }
    cbar();
    if (tid == 0) mb_arrive(su32(&S.route_mb));
}

// ============================================================================
// Consumer Helper 8a: 9-Warp (8 Consumer + 1 WG2 Helper) Zero-Per-Expert-Reduce W2 Loop!
//   - TP=4: cw=0..8 -> 1-to-1 kb=0..8 (2 kg/warp, eliminates 2x Warp-0 bottleneck!)
//   - TP=8: cw=0..8 -> 1-to-1 kg=0..8 (1 kg/warp via lds64, 0 branch, 25% less nt=3 work!)
//   - Accumulates wt * scale_out * acc directly into w2_acc[9][MAX_M][48] (overlaid on S.s_red),
//     eliminating per-expert s_red reduction + extra cbar() (-18 us/L TP4, -15 us/L TP8!).
// ============================================================================
template <int SHAPE_TP, bool IS_HELPER, bool PROFILE>
__device__ __forceinline__ void w2_warp_loop(
    const MegaV2Workspace& ws, const MegaV2LayerDesc& L,
    uint8_t (&ring)[NS][STAGE], SmemCtrl& S,
    int l, int c, int nt, int col0,
    int tid, int wk, int lane, int r, int q, uint32_t& c_seq
) {
    constexpr int N_INTER_REAL  = (SHAPE_TP == 4) ? 576 : 288;
    constexpr int K_BLK_W2      = (SHAPE_TP == 4) ? 9 : 5;
    constexpr int TILE_W2_BYTES = K_BLK_W2 * 512;
    constexpr int S2_OFF        = (SHAPE_TP == 4) ? 13824 : 7680;
    constexpr int S2_BLK_BYTES  = K_BLK_W2 * 2 * 64;
    constexpr int INTER_OFF     = (SHAPE_TP == 4) ? 16128 : 8960;
    constexpr int W2_THREADS    = 288; // 8 consumer warps (wk=0..7) + 1 helper warp (wk=9)

    float (&w2_acc)[9][MAX_M][48] = *reinterpret_cast<float (*)[9][MAX_M][48]>(&S.s_red[0][0][0]);
    const int cw    = IS_HELPER ? 8 : wk; // 0..8 exact!
    const int nb_lo = col0 >> 6;
    const int nexp  = S.s_num_exp;
    const int slot0 = 2 * q;
    const int slot1 = 2 * q + 1;

    #pragma unroll 1
    for (int step = 0; step < nexp; ++step) {
        int stg = cons_acquire(S, c_seq);
        if constexpr (!IS_HELPER && PROFILE) {
            if (step == 0) stamp_prof<PROFILE>(ws, l, c, tid, P_I_W2_START);
        }
        const int t   = S.hdr[stg][1];
        const int exp = S.s_exp_id[t];
        const int cnt = S.s_exp_cnt[t];
        const uint32_t r_saddr = su32(ring[stg]);
        const bool valid_r = (r < cnt);
        const uint32_t x_saddr = r_saddr + INTER_OFF + static_cast<uint32_t>(r * N_INTER_REAL * 2);

        float acc[3][4];
        #pragma unroll
        for (int ti = 0; ti < 3; ++ti) acc[ti][0] = acc[ti][1] = acc[ti][2] = acc[ti][3] = 0.0f;

        if constexpr (SHAPE_TP == 4) {
            const int kb = cw; // 0..8
            uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
            load_humming_act32_smem(x_saddr, valid_r, kb * 2,     q, b00, b01, b10, b11);
            load_humming_act32_smem(x_saddr, valid_r, kb * 2 + 1, q, c00, c01, c10, c11);

            #pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                if (ti < nt) {
                    uint4 wv = lds128(r_saddr + static_cast<uint32_t>(ti * TILE_W2_BYTES + kb * 512 + lane * 16));
                    int col = col0 + ti * 16;
                    int nb  = col >> 6;
                    int sub = (col >> 4) & 3;
                    uint32_t sp_saddr = r_saddr + static_cast<uint32_t>(S2_OFF + (nb - nb_lo) * S2_BLK_BYTES + (kb * 2) * 64 + r * 8 + sub * 2);
                    uint32_t sx0 = static_cast<uint32_t>(lds16(sp_saddr)) + 0x0000E6E6u;
                    uint32_t sx1 = static_cast<uint32_t>(lds16(sp_saddr + 64u)) + 0x0000E6E6u;
                    humming_mma_group32(
                        wv.x, wv.y,
                        __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1,
                        b00, b01, b10, b11,
                        acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
                    humming_mma_group32(
                        wv.z, wv.w,
                        __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1,
                        c00, c01, c10, c11,
                        acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
                }
            }
        } else {
            // TP=8: exact 1-to-1 kg = cw (0..8) across 9 warps -> 0 load imbalance, 0 do_hi branch!
            const int kb = cw >> 1; // 0..4
            const int hi = cw & 1;  // 0 or 1
            uint32_t b00, b01, b10, b11;
            load_humming_act32_smem(x_saddr, valid_r, cw, q, b00, b01, b10, b11);

            #pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                if (ti < nt) {
                    uint2 wv = lds64(r_saddr + static_cast<uint32_t>(ti * TILE_W2_BYTES + kb * 512 + lane * 16 + hi * 8));
                    int col = col0 + ti * 16;
                    int nb  = col >> 6;
                    int sub = (col >> 4) & 3;
                    uint32_t sp_saddr = r_saddr + static_cast<uint32_t>(S2_OFF + (nb - nb_lo) * S2_BLK_BYTES + cw * 64 + r * 8 + sub * 2);
                    uint32_t sx = static_cast<uint32_t>(lds16(sp_saddr)) + 0x0000E6E6u;
                    humming_mma_group32(
                        wv.x, wv.y,
                        __byte_perm(sx, 0, 0x0404u) >> 1, __byte_perm(sx, 0, 0x1414u) >> 1,
                        b00, b01, b10, b11,
                        acc[ti][0], acc[ti][1], acc[ti][2], acc[ti][3]);
                }
            }
        }

        // Accumulate directly into per-warp slice w2_acc[cw][tok][col] (ZERO cross-warp race!)
        const float scale_out = __ldg(L.s2_2 + exp) * 8388608.0f;
        if (slot0 < cnt) {
            const int tok0 = static_cast<int>(S.s_exp_tok[t][slot0]);
            const float ws0 = S.s_exp_wt[t][slot0] * scale_out;
            #pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                if (ti < nt) {
                    w2_acc[cw][tok0][ti * 16 + r]     = fmaf(ws0, acc[ti][0], w2_acc[cw][tok0][ti * 16 + r]);
                    w2_acc[cw][tok0][ti * 16 + r + 8] = fmaf(ws0, acc[ti][2], w2_acc[cw][tok0][ti * 16 + r + 8]);
                }
            }
        }
        if (slot1 < cnt) {
            const int tok1 = static_cast<int>(S.s_exp_tok[t][slot1]);
            const float ws1 = S.s_exp_wt[t][slot1] * scale_out;
            #pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                if (ti < nt) {
                    w2_acc[cw][tok1][ti * 16 + r]     = fmaf(ws1, acc[ti][1], w2_acc[cw][tok1][ti * 16 + r]);
                    w2_acc[cw][tok1][ti * 16 + r + 8] = fmaf(ws1, acc[ti][3], w2_acc[cw][tok1][ti * 16 + r + 8]);
                }
            }
        }

        // Strict SM90a async proxy fence in ALL participating warps BEFORE 288-thread sync & ring release!
        fence_proxy_async_cta();
        asm volatile("bar.sync 2, %0;\n" :: "n"(W2_THREADS) : "memory");
        if constexpr (!IS_HELPER) {
            if (lane == 0) mb_arrive(su32(&S.empty[stg]));
        }
        c_seq++;
    }
}

// ============================================================================
// Consumer Helper 8b: Clean 3-Loop Stage I (NO giant switch -> L0 I-cache resident!)
//   Loop 1 (Phase I-a): HDR_SH13 + 64-row UINT64 TMA Split-K W13 until HDR_P1_DONE
//   Loop 2 (Phase I-b): Tight SH2 loop + FFN Sinkhorn on nt=2 CTAs 124..124+M-1
//   Loop 3 (Phase I-c): 9-warp zero-per-expert-reduce W2 loop + single final reduce!
// ============================================================================
template <int SHAPE_TP, bool PROFILE>
__device__ __forceinline__ void cons_moe_stage(
    const MegaV2Workspace& ws, const MegaV2LayerDesc& L, const MegaV2LaunchParams& P,
    uint8_t (&ring)[NS][STAGE], SmemUnion& u, SmemCtrl& S,
    int l, int par, int c, int M, int ftb, int nt, int col0, int ncols,
    int tid, int wk, int lane, uint32_t& c_seq, uint32_t& w2_ph
) {
    constexpr int N_HALF       = (SHAPE_TP == 4) ? 9 : 5;
    constexpr int W13_SPLITS   = (SHAPE_TP == 4) ? 2 : 5;
    constexpr int W13_STGS     = 80 / (W13_SPLITS * 8); // 5 (TP4) or 2 (TP8)
    constexpr int W13_N_TOTAL  = N_HALF * 2 * 64;       // 1152 (TP4) or 640 (TP8)
    constexpr int N_INTER_REAL = (SHAPE_TP == 4) ? 576 : 288;
    constexpr int SH_TILES     = (SHAPE_TP == 4) ? 72 : 36;
    constexpr int SH_KG        = (SHAPE_TP == 4) ? 18 : 9;
    constexpr int SH_INTER     = (SHAPE_TP == 4) ? 576 : 288;

    const int r = lane >> 2;
    const int q = lane & 3;

    if (wk < M) {
        for (int j = lane; j < ncols; j += 32) S.s_moe_acc[wk][j] = 0.0f;
    }
    cbar();

    // ---- LOOP 1: Phase I-a (SH13 + 64-row Split-K W13) ----
    {
        float a0[4], a1[4], a2[4], a3[4];
        for (;;) {
            int stg = cons_acquire(S, c_seq);
            const int kind = S.hdr[stg][0];
            const int pa   = S.hdr[stg][1];
            const int pb   = S.hdr[stg][2];
            const int pd   = S.hdr[stg][3];

            if (kind == HDR_P1_DONE) {
                cons_release(S, stg, lane, c_seq);
                break;
            }

            if (kind == HDR_SH13) {
                const int tile = pa;
                const int ks   = pb;
                if (ks == 0) a0[0] = a0[1] = a0[2] = a0[3] = 0.0f;
                mxfp8_mma_chunk_smem<40>(
                    ring[stg], reinterpret_cast<const uint32_t*>(ring[stg] + 20480),
                    &u.x_img[0][0], M, X_IMG_STRIDE, ks * 40, wk, lane, r, q, a0);
                cons_release(S, stg, lane, c_seq);
                if (ks == 3) {
                    store_mma_to_sred(S, wk, r, q, 0, a0);
                    cbar();
                    constexpr int SH_GU_N = SH_TILES * 16;
                    uint16_t* dst = ws.sh_gu + static_cast<int64_t>(par) * MAX_M * SH_GU_N + tile * 16;
                    for (int idx = tid; idx < M * 8; idx += CTH) {
                        int m = idx >> 3, c2 = (idx & 7) << 1;
                        float s0 = S.s_red[0][m][c2], s1 = S.s_red[0][m][c2 + 1];
                        #pragma unroll
                        for (int w = 1; w < NCW; ++w) {
                            s0 += S.s_red[w][m][c2];
                            s1 += S.s_red[w][m][c2 + 1];
                        }
                        *reinterpret_cast<uint32_t*>(dst + m * SH_GU_N + c2) = pack_bf16x2(s0, s1);
                    }
                    cbar();
                    if (tid == 0) red_rel(&ws.ffn_cnt[par].C_SH, 1u);
                }
            } else {
                // HDR_W13
                const int t   = pa;
                const int nb  = pb;
                const int sp  = pd >> 8;
                const int ks  = pd & 0xFF;
                const int cnt = S.s_exp_cnt[t];
                const bool valid_r = (r < cnt);
                const uint32_t x_saddr = valid_r ? su32(&u.x_img[S.s_exp_tok[t][r]][0]) : 0u;

                if (ks == 0) {
                    a0[0] = a0[1] = a0[2] = a0[3] = 0.0f;
                    a1[0] = a1[1] = a1[2] = a1[3] = 0.0f;
                    a2[0] = a2[1] = a2[2] = a2[3] = 0.0f;
                    a3[0] = a3[1] = a3[2] = a3[3] = 0.0f;
                }

                const int kb = (sp * W13_STGS + ks) * 8 + wk;
                uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
                load_humming_act32_smem(x_saddr, valid_r, kb * 2,     q, b00, b01, b10, b11);
                load_humming_act32_smem(x_saddr, valid_r, kb * 2 + 1, q, c00, c01, c10, c11);

                const uint32_t r_saddr = su32(ring[stg]);
                const uint32_t w_off   = static_cast<uint32_t>(wk * 2048 + lane * 16);
                uint4 w0 = lds128(r_saddr + w_off);
                uint4 w1 = lds128(r_saddr + w_off + 512u);
                uint4 w2 = lds128(r_saddr + w_off + 1024u);
                uint4 w3 = lds128(r_saddr + w_off + 1536u);

                const uint32_t sp_saddr = r_saddr + 16384u + static_cast<uint32_t>((wk * 2) * 64 + r * 8);
                uint2 sv0 = lds64(sp_saddr);
                uint2 sv1 = lds64(sp_saddr + 64u);
                uint32_t sx0 = sv0.x + 0xE6E6E6E6u, sy0 = sv0.y + 0xE6E6E6E6u;
                uint32_t sx1 = sv1.x + 0xE6E6E6E6u, sy1 = sv1.y + 0xE6E6E6E6u;

                humming_mma_group32(w0.x, w0.y, __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1, b00, b01, b10, b11, a0[0], a0[1], a0[2], a0[3]);
                humming_mma_group32(w0.z, w0.w, __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1, c00, c01, c10, c11, a0[0], a0[1], a0[2], a0[3]);
                humming_mma_group32(w1.x, w1.y, __byte_perm(sx0, 0, 0x2424u) >> 1, __byte_perm(sx0, 0, 0x3434u) >> 1, b00, b01, b10, b11, a1[0], a1[1], a1[2], a1[3]);
                humming_mma_group32(w1.z, w1.w, __byte_perm(sx1, 0, 0x2424u) >> 1, __byte_perm(sx1, 0, 0x3434u) >> 1, c00, c01, c10, c11, a1[0], a1[1], a1[2], a1[3]);
                humming_mma_group32(w2.x, w2.y, __byte_perm(sy0, 0, 0x0404u) >> 1, __byte_perm(sy0, 0, 0x1414u) >> 1, b00, b01, b10, b11, a2[0], a2[1], a2[2], a2[3]);
                humming_mma_group32(w2.z, w2.w, __byte_perm(sy1, 0, 0x0404u) >> 1, __byte_perm(sy1, 0, 0x1414u) >> 1, c00, c01, c10, c11, a2[0], a2[1], a2[2], a2[3]);
                humming_mma_group32(w3.x, w3.y, __byte_perm(sy0, 0, 0x2424u) >> 1, __byte_perm(sy0, 0, 0x3434u) >> 1, b00, b01, b10, b11, a3[0], a3[1], a3[2], a3[3]);
                humming_mma_group32(w3.z, w3.w, __byte_perm(sy1, 0, 0x2424u) >> 1, __byte_perm(sy1, 0, 0x3434u) >> 1, c00, c01, c10, c11, a3[0], a3[1], a3[2], a3[3]);

                if (ks == W13_STGS - 1) {
                    // Store to S.s_red BEFORE cons_release so 1 cbar() serves both ring release & reduction!
                    if (2 * q < cnt) {
                        S.s_red[wk][2 * q][r]      = a0[0]; S.s_red[wk][2 * q][r + 8]  = a0[2];
                        S.s_red[wk][2 * q][16 + r] = a1[0]; S.s_red[wk][2 * q][24 + r] = a1[2];
                        S.s_red[wk][2 * q][32 + r] = a2[0]; S.s_red[wk][2 * q][40 + r] = a2[2];
                        S.s_red[wk][2 * q][48 + r] = a3[0]; S.s_red[wk][2 * q][56 + r] = a3[2];
                    }
                    if (2 * q + 1 < cnt) {
                        S.s_red[wk][2 * q + 1][r]      = a0[1]; S.s_red[wk][2 * q + 1][r + 8]  = a0[3];
                        S.s_red[wk][2 * q + 1][16 + r] = a1[1]; S.s_red[wk][2 * q + 1][24 + r] = a1[3];
                        S.s_red[wk][2 * q + 1][32 + r] = a2[1]; S.s_red[wk][2 * q + 1][40 + r] = a2[3];
                        S.s_red[wk][2 * q + 1][48 + r] = a3[1]; S.s_red[wk][2 * q + 1][56 + r] = a3[3];
                    }
                    cons_release(S, stg, lane, c_seq);

                    const int exp = S.s_exp_id[t];
                    const float scale_out = __ldg(L.s13_2 + exp) * 8388608.0f;
                    const int64_t t_part_base = (static_cast<int64_t>(par) * MAX_U + t) * W13_SPLITS * 8 * W13_N_TOTAL;
                    float* sp_dst = ws.w13_part + t_part_base + static_cast<int64_t>(sp) * 8 * W13_N_TOTAL + nb * 64;

                    const int total_quads = cnt * 16;
                    for (int idx = tid; idx < total_quads; idx += CTH) {
                        int slot = idx >> 4;
                        int col4 = (idx & 15) << 2;
                        float4 v = make_float4(
                            S.s_red[0][slot][col4],     S.s_red[0][slot][col4 + 1],
                            S.s_red[0][slot][col4 + 2], S.s_red[0][slot][col4 + 3]);
                        #pragma unroll
                        for (int w = 1; w < NCW; ++w) {
                            v.x += S.s_red[w][slot][col4];     v.y += S.s_red[w][slot][col4 + 1];
                            v.z += S.s_red[w][slot][col4 + 2]; v.w += S.s_red[w][slot][col4 + 3];
                        }
                        v.x *= scale_out; v.y *= scale_out; v.z *= scale_out; v.w *= scale_out;
                        *reinterpret_cast<float4*>(sp_dst + slot * W13_N_TOTAL + col4) = v;
                    }
                    cbar();

                    const int nb_g = (nb < N_HALF) ? nb : (nb - N_HALF);
                    if (tid == 0) {
                        fence_acq_rel_gpu();
                        uint32_t prev = atomicAdd(&ws.ffn_cnt[par].w13_blk_done[t * N_HALF + nb_g], 1u);
                        if (prev == static_cast<uint32_t>(2 * W13_SPLITS - 1)) {
                            fence_acq_rel_gpu();
                            S.s_woa_last = 1;
                        } else {
                            S.s_woa_last = 0;
                        }
                    }
                    cbar();

                    if (S.s_woa_last) {
                        const int real_rows = (SHAPE_TP == 8 && nb_g == 4) ? 32 : 64;
                        const int pairs_per_slot = real_rows >> 1;
                        const int total_pairs = cnt * pairs_per_slot;
                        const float* p_base = ws.w13_part + t_part_base;
                        uint16_t* dst_t = ws.inter_tile + (static_cast<int64_t>(par) * MAX_U + t) * (8 * N_INTER_REAL) + nb_g * 64;
                        for (int idx = tid; idx < total_pairs; idx += CTH) {
                            int slot = idx / pairs_per_slot;
                            int c2   = (idx - slot * pairs_per_slot) << 1;
                            float gv0 = 0.0f, gv1 = 0.0f, uv0 = 0.0f, uv1 = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < W13_SPLITS; ++s) {
                                const float* sr = p_base + (static_cast<int64_t>(s) * 8 + slot) * W13_N_TOTAL;
                                float2 g2 = *reinterpret_cast<const float2*>(sr + nb_g * 64 + c2);
                                float2 u2 = *reinterpret_cast<const float2*>(sr + (N_HALF + nb_g) * 64 + c2);
                                gv0 += g2.x; gv1 += g2.y;
                                uv0 += u2.x; uv1 += u2.y;
                            }
                            float o0 = clamped_swiglu(gv0, uv0, P.swiglu_limit);
                            float o1 = clamped_swiglu(gv1, uv1, P.swiglu_limit);
                            *reinterpret_cast<uint32_t*>(dst_t + slot * N_INTER_REAL + c2) = pack_bf16x2(o0, o1);
                        }
                        cbar();
                        if (tid == 0) red_rel(&ws.ffn_cnt[par].exp_ready[t], 1u);
                    }
                } else {
                    cons_release(S, stg, lane, c_seq);
                }
            }
        }
    }
    stamp_prof<PROFILE>(ws, l, c, tid, P_I_P1_END);

    // ---- LOOP 2: Phase I-b (Tight Shared Expert SH2 + Hidden FFN Sinkhorn on nt=2 CTAs 124..131!) ----
    {
        const uint16_t* gu_base = ws.sh_gu + static_cast<int64_t>(par) * MAX_M * (2 * SH_INTER);
        auto swiglu_bf16x2 = [&](uint32_t g2, uint32_t u2) -> uint32_t {
            float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2));
            float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
            return pack_bf16x2(
                clamped_swiglu(gf.x, uf.x, P.swiglu_limit),
                clamped_swiglu(gf.y, uf.y, P.swiglu_limit));
        };
        #pragma unroll 1
        for (int ti = 0; ti < nt; ++ti) {
            int stg = cons_acquire(S, c_seq);
            const int g_tile = ftb + ti;
            const uint32_t w_saddr = su32(ring[stg]);
            const uint32_t* s_tile = L.sh_w2_s + (g_tile >> 1) * SH_KG;

            float acc[4] = {0, 0, 0, 0};
            #pragma unroll 1
            for (int kg = wk; kg < SH_KG; kg += NCW) {
                uint4 wv = lds128(w_saddr + static_cast<uint32_t>(kg * 512 + lane * 16));
                uint32_t sv = ld_nc_u32(s_tile + kg);
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (r < M) {
                    const uint16_t* gr = gu_base + r * (2 * SH_INTER) + kg * 32 + q * 8;
                    uint4 gv = ld_g_v4(gr);
                    uint4 uv = ld_g_v4(gr + SH_INTER);
                    xv.x = swiglu_bf16x2(gv.x, uv.x);
                    xv.y = swiglu_bf16x2(gv.y, uv.y);
                    xv.z = swiglu_bf16x2(gv.z, uv.z);
                    xv.w = swiglu_bf16x2(gv.w, uv.w);
                }
                uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
                decode_fp8_pairs(wv.x, sv, d0, d1);
                decode_fp8_pairs(wv.y, sv, d2, d3);
                decode_fp8_pairs(wv.z, sv, d4, d5);
                decode_fp8_pairs(wv.w, sv, d6, d7);
                mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], d0, d1, d2, d3, xv.x, xv.y);
                mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], d4, d5, d6, d7, xv.z, xv.w);
            }
            store_mma_to_sred(S, wk, r, q, 0, acc);
            cons_release(S, stg, lane, c_seq);

            for (int idx = tid; idx < M * 16; idx += CTH) {
                int m = idx >> 4;
                int j = idx & 15;
                float sum = S.s_red[0][m][j];
                #pragma unroll
                for (int w = 1; w < NCW; ++w) sum += S.s_red[w][m][j];
                S.s_moe_acc[m][ti * 16 + j] += round_bf16_f32(sum);
            }
            cbar();
        }
    }
    stamp_prof<PROFILE>(ws, l, c, tid, P_I_SH2_END);

    // ---- LOOP 3: Phase I-c (9-Warp Zero-Per-Expert-Reduce TMA W2!) ----
    {
        float (&w2_acc)[9][MAX_M][48] = *reinterpret_cast<float (*)[9][MAX_M][48]>(&S.s_red[0][0][0]);
        float4* w2_z4 = reinterpret_cast<float4*>(&S.s_red[0][0][0]);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int idx = tid; idx < 9 * MAX_M * 12; idx += CTH) w2_z4[idx] = z4;
        if (tid == 0) S.w2_c_seq = c_seq;
        cbar();
        if (tid == 0) mb_arrive(su32(&S.w2_start_mb));

        w2_warp_loop<SHAPE_TP, false, PROFILE>(
            ws, L, ring, S, l, c, nt, col0, tid, wk, lane, r, q, c_seq);

        mb_wait(su32(&S.w2_done_mb), w2_ph);
        w2_ph ^= 1u;

        if (wk < M) {
            for (int j = lane; j < ncols; j += 32) {
                float sum = w2_acc[0][wk][j];
                #pragma unroll
                for (int w = 1; w < 9; ++w) sum += w2_acc[w][wk][j];
                S.s_moe_acc[wk][j] += sum;
            }
        }
        cbar();
    }
}

// ============================================================================
// Producer Loop (Warp 8 Lane 0 ONLY — INLINED inside WG2 setmaxnreg 88!)
// ============================================================================
template <int SHAPE_TP>
__device__ __forceinline__ void producer_main(
    const MegaV2LaunchParams& P,
    uint8_t (&ring)[NS][STAGE],
    SmemCtrl& S,
    int c, int ftb, int nt, int col0, int ncols, uint32_t base_call
) {
    constexpr int WQB_PER_CTA  = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOA_STAGES   = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOB_STAGES   = (SHAPE_TP == 4) ? 2 : 1;
    constexpr int SH_TILES     = (SHAPE_TP == 4) ? 72 : 36;
    constexpr int SH_KG        = (SHAPE_TP == 4) ? 18 : 9;
    constexpr int N_INTER_REAL = (SHAPE_TP == 4) ? 576 : 288;
    constexpr int K_BLK_W2     = (SHAPE_TP == 4) ? 9 : 5;
    constexpr int N_HALF       = (SHAPE_TP == 4) ? 9 : 5;
    constexpr int N_BLOCKS_W13 = N_HALF * 2;
    constexpr int W13_SPLITS   = (SHAPE_TP == 4) ? 2 : 5;
    constexpr int W13_STGS     = 80 / (W13_SPLITS * 8); // 5 (TP4) or 2 (TP8)

    const MegaV2Workspace& ws = *P.ws;
    const uint64_t pol = pol_first();
    uint32_t p_seq = 0u;
    uint32_t route_ph = 0u;

    for (int l = 0; l < P.num_layers; ++l) {
        const MegaV2LayerDesc& L = P.layers[l];
        const int par = static_cast<int>((base_call + static_cast<uint32_t>(l)) & 1u);

        // ---- Stage A3/A4: wqa_wkv FIRST on 0..111, then hc_attn_fn; 112..131 hc_attn_fn FIRST ----
        if (c < 112) {
            const uint8_t*  w_t = L.wqa_wkv_w + static_cast<int64_t>(c) * 160 * 512;
            const uint32_t* s_t = L.wqa_wkv_s + static_cast<int64_t>(c >> 1) * 160;
            for (int st = 0; st < 4; ++st) {
                int s = prod_acquire(S, p_seq);
                uint32_t dst = su32(ring[s]);
                bulk_ef(dst,         w_t + st * 40 * 512, 20480u, su32(&S.full[s]), pol);
                bulk_ef(dst + 20480, s_t + st * 40,         160u, su32(&S.full[s]), pol);
                prod_commit(S, s, 20640u, p_seq);
            }
        }
        {
            int s = prod_acquire(S, p_seq);
            uint32_t bytes = static_cast<uint32_t>(HC_MIX * HC * ncols * 4);
            bulk_ef(su32(ring[s]), L.hc_attn_fn_cta + static_cast<int64_t>(c) * 4608, bytes, su32(&S.full[s]), pol);
            prod_commit(S, s, bytes, p_seq);
        }

        // ---- Stage A5: wq_b (CTAs 0..127) ----
        if (c < 128) {
            for (int ti = 0; ti < WQB_PER_CTA; ++ti) {
                int tile = c * WQB_PER_CTA + ti;
                int s = prod_acquire(S, p_seq);
                uint32_t dst = su32(ring[s]);
                bulk_ef(dst,         L.wq_b_w + static_cast<int64_t>(tile) * 40 * 512, 20480u, su32(&S.full[s]), pol);
                bulk_ef(dst + 20480, L.wq_b_s + static_cast<int64_t>(tile >> 1) * 40,    160u, su32(&S.full[s]), pol);
                prod_commit(S, s, 20640u, p_seq);
            }
        }

        // ---- Stage F1: wo_a (CTAs 0..127) ----
        if (c < 128) {
            const uint8_t*  w_t;
            const uint32_t* s_t;
            if constexpr (SHAPE_TP == 4) {
                int grp = c >> 6, tile = c & 63;
                w_t = L.wo_a_w + (static_cast<int64_t>(grp) * 64 + tile) * 128 * 512;
                s_t = L.wo_a_s + (static_cast<int64_t>(grp) * 32 + (tile >> 1)) * 128;
            } else {
                int tile = c >> 1, sp = c & 1;
                w_t = L.wo_a_w + static_cast<int64_t>(tile) * 128 * 512 + sp * 64 * 512;
                s_t = L.wo_a_s + static_cast<int64_t>(tile >> 1) * 128 + sp * 64;
            }
            for (int st = 0; st < WOA_STAGES; ++st) {
                int s = prod_acquire(S, p_seq);
                uint32_t dst = su32(ring[s]);
                bulk_ef(dst,         w_t + st * 32 * 512, 16384u, su32(&S.full[s]), pol);
                bulk_ef(dst + 16384, s_t + st * 32,         128u, su32(&S.full[s]), pol);
                prod_commit(S, s, 16512u, p_seq);
            }
        }

        // ---- Stage F2: wo_b (ALL 132 CTAs) ----
        {
            constexpr int WOB_KG = (SHAPE_TP == 4) ? 64 : 32;
            for (int ti = 0; ti < nt; ++ti) {
                int tile = ftb + ti;
                const uint8_t*  w_t = L.wo_b_w + static_cast<int64_t>(tile) * WOB_KG * 512;
                const uint32_t* s_t = L.wo_b_s + static_cast<int64_t>(tile >> 1) * WOB_KG;
                for (int st = 0; st < WOB_STAGES; ++st) {
                    int s = prod_acquire(S, p_seq);
                    uint32_t dst = su32(ring[s]);
                    bulk_ef(dst,         w_t + st * 32 * 512, 16384u, su32(&S.full[s]), pol);
                    bulk_ef(dst + 16384, s_t + st * 32,         128u, su32(&S.full[s]), pol);
                    prod_commit(S, s, 16512u, p_seq);
                }
            }
        }

        // ---- Stage H2/H3: Router FIRST on 0..119, then hc_ffn_fn; 120..131 hc_ffn_fn FIRST ----
        if (c < 120) {
            int n_tile = c / 5;
            int sp     = c - n_tile * 5;
            const uint4* w_t = L.router_w_pack + (static_cast<int64_t>(n_tile) * 160 + sp * 32) * 64;
            for (int st = 0; st < 2; ++st) {
                int s = prod_acquire(S, p_seq);
                bulk_ef(su32(ring[s]), w_t + st * 16 * 64, 16384u, su32(&S.full[s]), pol);
                prod_commit(S, s, 16384u, p_seq);
            }
        }
        {
            int s = prod_acquire(S, p_seq);
            uint32_t bytes = static_cast<uint32_t>(HC_MIX * HC * ncols * 4);
            bulk_ef(su32(ring[s]), L.hc_ffn_fn_cta + static_cast<int64_t>(c) * 4608, bytes, su32(&S.full[s]), pol);
            prod_commit(S, s, bytes, p_seq);
        }

        // ---- Wait for CompactRoute in SMEM ----
        mb_wait(su32(&S.route_mb), route_ph);
        route_ph ^= 1u;

        // ====================================================================
        // Stage I: Wave-Balanced Clean 3-Phase Pipeline (2-Queue Dynamic Balance!)
        // ====================================================================
        const int nexp       = S.s_num_exp;
        const int total_p1   = SH_TILES + nexp * N_BLOCKS_W13 * W13_SPLITS;
        const int tail_items = (nexp >= 12) ? ((SHAPE_TP == 4) ? 92 : 96) : 0;
        const int dyn_end    = total_p1 - tail_items;

        auto push_p1_item = [&](int g) {
            if (g < SH_TILES) {
                const uint8_t*  w_t = L.sh_w13_w + static_cast<int64_t>(g) * 160 * 512;
                const uint32_t* s_t = L.sh_w13_s + static_cast<int64_t>(g >> 1) * 160;
                for (int ks = 0; ks < 4; ++ks) {
                    int s = prod_acquire(S, p_seq);
                    S.hdr[s][0] = HDR_SH13;
                    S.hdr[s][1] = g;
                    S.hdr[s][2] = ks;
                    S.hdr[s][3] = 0;
                    uint32_t dst = su32(ring[s]);
                    bulk_ef(dst,         w_t + ks * 40 * 512, 20480u, su32(&S.full[s]), pol);
                    bulk_ef(dst + 20480, s_t + ks * 40,         160u, su32(&S.full[s]), pol);
                    prod_commit(S, s, 20640u, p_seq);
                }
            } else {
                int wg  = g - SH_TILES;
                int tmp = wg / W13_SPLITS;
                int sp  = wg - tmp * W13_SPLITS;
                int t   = tmp / N_BLOCKS_W13;
                int nb  = tmp - t * N_BLOCKS_W13;
                int exp = S.s_exp_id[t];
                for (int ks = 0; ks < W13_STGS; ++ks) {
                    int s = prod_acquire(S, p_seq);
                    S.hdr[s][0] = HDR_W13;
                    S.hdr[s][1] = t;
                    S.hdr[s][2] = nb;
                    S.hdr[s][3] = (sp << 8) | ks;
                    uint32_t dst = su32(ring[s]);
                    uint32_t mbar = su32(&S.full[s]);
                    int kb0 = (sp * W13_STGS + ks) * 8;
                    tma3d_ef(dst,          &L.tm_w13, nb * 256, kb0,     exp, mbar, pol);
                    tma3d_ef(dst + 16384u, &L.tm_s13, nb * 64,  kb0 * 2, exp, mbar, pol);
                    prod_commit(S, s, 17408u, p_seq);
                }
            }
        };

        // ---- Phase I-a: 2-Queue Dynamic Work-Stealing (Queue 1: all 132 CTAs; Queue 2: nt=2 CTAs only!) ----
        for (;;) {
            int g = static_cast<int>(atomicAdd(&ws.ffn_cnt[par].C_W13_GRAB, 1u));
            if (g >= dyn_end) break;
            push_p1_item(g);
        }
        if (tail_items > 0 && nt == 2) {
            for (;;) {
                int g2 = static_cast<int>(atomicAdd(&ws.ffn_cnt[par].C_W13_TAIL, 1u));
                if (g2 >= tail_items) break;
                push_p1_item(dyn_end + g2);
            }
        }
        // Signal end of Phase I-a loop to consumer!
        {
            int s = prod_acquire(S, p_seq);
            S.hdr[s][0] = HDR_P1_DONE;
            S.hdr[s][1] = 0; S.hdr[s][2] = 0; S.hdr[s][3] = 0;
            prod_commit(S, s, 0u, p_seq);
        }

        // ---- Phase I-b: Shared Expert sh_w2 (hides W13 wave tail!) ----
        spin_ge_rlx(&ws.ffn_cnt[par].C_SH, static_cast<uint32_t>(SH_TILES));
        for (int ti = 0; ti < nt; ++ti) {
            int g_tile = ftb + ti;
            int s = prod_acquire(S, p_seq);
            uint32_t bytes = static_cast<uint32_t>(SH_KG * 512);
            bulk_ef(su32(ring[s]), L.sh_w2_w + static_cast<int64_t>(g_tile) * SH_KG * 512, bytes, su32(&S.full[s]), pol);
            prod_commit(S, s, bytes, p_seq);
        }

        // ---- Phase I-c: Batched-Fence TMA W2 ----
        constexpr int TILE_W2_BYTES = K_BLK_W2 * 512;
        constexpr int S2_OFF        = (SHAPE_TP == 4) ? 13824 : 7680;
        constexpr int S2_BLK_BYTES  = K_BLK_W2 * 2 * 64;
        constexpr int INTER_OFF     = (SHAPE_TP == 4) ? 16128 : 8960;
        const int nb_lo = col0 >> 6;
        const int nb_hi = (col0 + ncols - 1) >> 6;

        uint64_t done_mask = 0ull;
        int w2_sent = 0;
        while (w2_sent < nexp) {
            uint64_t rdy = 0ull;
            while (rdy == 0ull) {
                for (int t = 0; t < nexp; ++t) {
                    if ((done_mask & (1ull << t)) == 0ull &&
                        ld_rlx(&ws.ffn_cnt[par].exp_ready[t]) >= static_cast<uint32_t>(N_HALF)) {
                        rdy |= (1ull << t);
                    }
                }
            }
            fence_acq_rel_gpu();
            fence_proxy_async_global();

            while (rdy != 0ull) {
                int t = __ffsll(static_cast<long long>(rdy)) - 1;
                rdy &= ~(1ull << t);
                done_mask |= (1ull << t);
                w2_sent++;

                int exp = S.s_exp_id[t];
                int cnt = S.s_exp_cnt[t];
                int s = prod_acquire(S, p_seq);
                S.hdr[s][1] = t;
                uint32_t dst = su32(ring[s]);
                uint32_t mbar = su32(&S.full[s]);
                uint32_t tx = 0u;
                for (int ti = 0; ti < nt; ++ti) {
                    tma3d_ef(dst + ti * TILE_W2_BYTES, &L.tm_w2, (col0 + ti * 16) * 8, 0, exp, mbar, pol);
                    tx += TILE_W2_BYTES;
                }
                tma3d_ef(dst + S2_OFF, &L.tm_s2, nb_lo * 64, 0, exp, mbar, pol);
                tx += S2_BLK_BYTES;
                if (nb_hi != nb_lo) {
                    tma3d_ef(dst + S2_OFF + S2_BLK_BYTES, &L.tm_s2, nb_hi * 64, 0, exp, mbar, pol);
                    tx += S2_BLK_BYTES;
                }
                const uint16_t* src_inter = ws.inter_tile + (static_cast<int64_t>(par) * MAX_U + t) * (8 * N_INTER_REAL);
                uint32_t inter_bytes = static_cast<uint32_t>(cnt * N_INTER_REAL * 2);
                bulk_nc(dst + INTER_OFF, src_inter, inter_bytes, mbar);
                tx += inter_bytes;
                prod_commit(S, s, tx, p_seq);
            }
        }
    }
}

// ============================================================================
// Master Zero-grid_barrier() Persistent 2-Layer Megakernel v2 (V3)
// ============================================================================
template <int SHAPE_TP, int COMM_MODE, bool PROFILE>
__global__ void __launch_bounds__(THR, 1)
mega_v2_proto_kernel(const __grid_constant__ MegaV2LaunchParams P) {
    constexpr int LOCAL_HEADS  = 64 / SHAPE_TP;
    constexpr int WQB_PER_CTA  = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOA_STAGES   = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOB_STAGES   = (SHAPE_TP == 4) ? 2 : 1;
    constexpr int WOB_K        = (SHAPE_TP == 4) ? 2048 : 1024;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    MegaV2Smem& M_SM = *reinterpret_cast<MegaV2Smem*>(smem_raw);
    uint8_t (&ring)[NS][STAGE] = M_SM.ring;
    SmemUnion& u = M_SM.u;
    SmemCtrl& S  = M_SM.S;

    const MegaV2Workspace& ws = *P.ws;
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wk   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    const int M    = P.M;

    int ftb, nt;
    my_tiles(c, ftb, nt);
    const int col0  = ftb * 16;
    const int ncols = nt * 16;

    if (tid == 0) {
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            mb_init(su32(&S.full[i]), 1u);
            mb_init(su32(&S.empty[i]), static_cast<uint32_t>(NCW));
        }
        mb_init(su32(&S.route_mb), 1u);
        mb_init(su32(&S.w2_start_mb), 1u);
        mb_init(su32(&S.w2_done_mb), 1u);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        S.base_call = ws.tick[c];
        S.lamport_gen = (COMM_MODE == 1 && ws.stage_state != nullptr) ? ld_rlx(ws.stage_state) : 0u;
    }
    __syncthreads();

    const uint32_t base_call = S.base_call;

    // ---- Warp Specialization via SM90a setmaxnreg (208 consumer / 88 producer+W2-helper) ----
    if (wk >= NCW) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(REG_P));
        if (wk == NCW && lane == 0) {
            producer_main<SHAPE_TP>(P, ring, S, c, ftb, nt, col0, ncols, base_call);
        } else if (wk == NCW + 1) {
            uint32_t h_ph = 0u;
            for (int l = 0; l < P.num_layers; ++l) {
                mb_wait(su32(&S.w2_start_mb), h_ph);
                h_ph ^= 1u;
                uint32_t h_seq = S.w2_c_seq;
                w2_warp_loop<SHAPE_TP, true, false>(
                    ws, P.layers[l], ring, S, l, c, nt, col0, tid, wk, lane, g, q, h_seq);
                __syncwarp();
                if (lane == 0) mb_arrive(su32(&S.w2_done_mb));
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(REG_C));

    uint32_t c_seq = 0u;
    uint32_t w2_ph = 0u;

    for (int l = 0; l < P.num_layers; ++l) {
        const MegaV2LayerDesc& L = P.layers[l];
        const uint32_t ncall = base_call + static_cast<uint32_t>(l) + 1u;
        const int par = static_cast<int>((base_call + static_cast<uint32_t>(l)) & 1u);
        stamp_prof<PROFILE>(ws, l, c, tid, P_START);

        // ====================================================================
        // Stage A1: Zero-Stack-Frame Warp-Per-Token SMEM Residual Update + Collapse
        // ====================================================================
        if (l == 0) {
            for (int idx = tid; idx < M * HC * (ncols >> 3); idx += CTH) {
                int vpr = ncols >> 3;
                int ms  = idx / vpr;
                int v   = idx - ms * vpr;
                int m   = ms >> 2;
                int st  = ms & 3;
                uint4 val = ld_g_v4(P.init_x4s + (static_cast<int64_t>(m) * HC + st) * D + col0 + v * 8);
                *reinterpret_cast<uint4*>(&S.s_res[m][st][v * 8]) = val;
            }
            if (tid < M * HC) {
                int m = tid >> 2, st = tid & 3;
                S.s_pre[m][st] = (P.init_pre != nullptr) ? P.init_pre[m * HC + st] : (st == 0 ? 1.0f : 0.0f);
            }
            cbar();
            if (wk < M) {
                float p0 = S.s_pre[wk][0], p1 = S.s_pre[wk][1], p2 = S.s_pre[wk][2], p3 = S.s_pre[wk][3];
                float sq = 0.0f;
                for (int j = lane; j < ncols; j += 32) {
                    float col_f = fmaf(p3, __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_res[wk][3][j])),
                                  fmaf(p2, __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_res[wk][2][j])),
                                  fmaf(p1, __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_res[wk][1][j])),
                                       p0 * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_res[wk][0][j])))));
                    __nv_bfloat16 bv = __float2bfloat16_rn(col_f);
                    S.s_col[wk][j] = *reinterpret_cast<const uint16_t*>(&bv);
                    float bf = __bfloat162float(bv);
                    sq = fmaf(bf, bf, sq);
                }
                sq = warp_sum(sq);
                if (lane == 0) ws.attn_sq[(par * MAX_M + wk) * NCTA + c] = sq;
            }
        } else {
            const int prev_par = par ^ 1;
            if (tid == 0) spin_ge_rlx(&ws.ffn_cnt[prev_par].C_MIXF, static_cast<uint32_t>(M));
            cbar();
            if (tid < M * HC) {
                int m = tid >> 2, st = tid & 3;
                S.s_post[m][st] = ws.post_f[(prev_par * MAX_M + m) * HC + st];
                S.s_pre[m][st]  = ws.pre_f[(prev_par * MAX_M + m) * HC + st];
            }
            if (tid < M * 16) {
                int m = tid >> 4, idx = tid & 15;
                S.s_comb[m][idx] = ws.comb_f[(prev_par * MAX_M + m) * 16 + idx];
            }
            cbar();
            if (wk < M) {
                float pv[4], qv[4], cv[4][4];
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    pv[st] = S.s_pre[wk][st];
                    qv[st] = S.s_post[wk][st];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) cv[k][st] = S.s_comb[wk][k * 4 + st];
                }
                float sq = 0.0f;
                for (int j = lane; j < ncols; j += 32) {
                    float yv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_yp[wk][j]));
                    float rv[4], rn[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) rv[k] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_res[wk][k][j]));
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        float val = qv[st] * yv;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) val = fmaf(cv[k][st], rv[k], val);
                        __nv_bfloat16 bv = __float2bfloat16_rn(val);
                        S.s_res[wk][st][j] = *reinterpret_cast<const uint16_t*>(&bv);
                        rn[st] = __bfloat162float(bv);
                    }
                    float col_f = fmaf(pv[3], rn[3], fmaf(pv[2], rn[2], fmaf(pv[1], rn[1], pv[0] * rn[0])));
                    __nv_bfloat16 cb = __float2bfloat16_rn(col_f);
                    S.s_col[wk][j] = *reinterpret_cast<const uint16_t*>(&cb);
                    float cf = __bfloat162float(cb);
                    sq = fmaf(cf, cf, sq);
                }
                sq = warp_sum(sq);
                if (lane == 0) ws.attn_sq[(par * MAX_M + wk) * NCTA + c] = sq;
            }
        }
        cbar();
        if (tid == 0) red_rel(ws.C_SSA, 1u);
        stamp_prof<PROFILE>(ws, l, c, tid, P_A1_END);

        // ====================================================================
        // Stage A2: Coalesced attn_norm + CTA 0 zeroes ffn_cnt[par]
        // ====================================================================
        if (tid == 0) spin_ge_rlx(ws.C_SSA, static_cast<uint32_t>(NCTA) * ncall);
        cbar();

        if (c == 0) {
            uint32_t* fp = reinterpret_cast<uint32_t*>(&ws.ffn_cnt[par]);
            constexpr int NW_FFN = static_cast<int>(sizeof(FfnCounters) / sizeof(uint32_t));
            for (int i = tid; i < NW_FFN; i += CTH) fp[i] = 0u;
        }

        if (wk < M) {
            const float* sp = ws.attn_sq + (par * MAX_M + wk) * NCTA;
            float acc = 0.0f;
            if (lane < 32) {
                float4 v = *reinterpret_cast<const float4*>(sp + lane * 4);
                acc = (v.x + v.y) + (v.z + v.w);
            }
            if (lane == 0) {
                float4 tail = *reinterpret_cast<const float4*>(sp + 128);
                acc += (tail.x + tail.y) + (tail.z + tail.w);
            }
            acc = warp_sum(acc);
            if (lane == 0) S.s_inv_rms[wk] = rsqrtf(acc * (1.0f / static_cast<float>(D)) + P.norm_eps);
        }
        cbar();
        for (int idx = tid; idx < M * (ncols >> 3); idx += CTH) {
            int vpr = ncols >> 3;
            int m = idx / vpr, v = idx - m * vpr;
            int j = v * 8;
            float xf[8], wf[8], yf[8];
            unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(&S.s_col[m][j]), xf);
            unpack_bf16x8_f32(ld_g_v4(L.attn_norm_w + col0 + j), wf);
            float inv = S.s_inv_rms[m];
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv * wf[i];
            *reinterpret_cast<uint4*>(ws.x_norm_a + (static_cast<int64_t>(par) * MAX_M + m) * D + col0 + j) = pack_f32_bf16x8(yf);
        }
        cbar();
        if (tid == 0) red_rel(&ws.attn_cnt[par].C_XNORM_A, 1u);
        stamp_prof<PROFILE>(ws, l, c, tid, P_A2_END);

        // ====================================================================
        // Stage A3: wqa_wkv (CTAs 0..111) + OVERLAPPED hc_attn_fn (CTAs 112..131!)
        // ====================================================================
        if (c < 112) {
            if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_XNORM_A, static_cast<uint32_t>(NCTA));
            cbar();
            const uint16_t* xn_base = ws.x_norm_a + static_cast<int64_t>(par) * MAX_M * D;
            for (int idx = tid; idx < M * (D >> 3); idx += CTH) {
                int m = idx / (D >> 3);
                int v = idx - m * (D >> 3);
                sts128(&u.x_img[m][v * 8], ld_g_v4(xn_base + m * D + v * 8));
            }
            cbar();

            float acc[4] = {0, 0, 0, 0};
            #pragma unroll 1
            for (int st = 0; st < 4; ++st) {
                int stg = cons_acquire(S, c_seq);
                mxfp8_mma_chunk_smem<40>(
                    ring[stg], reinterpret_cast<const uint32_t*>(ring[stg] + 20480),
                    &u.x_img[0][0], M, X_IMG_STRIDE, st * 40, wk, lane, g, q, acc);
                cons_release(S, stg, lane, c_seq);
            }
            store_mma_to_sred(S, wk, g, q, 0, acc);
            cbar();
            uint16_t* dst_base = ws.qr_kv + static_cast<int64_t>(par) * MAX_M * QKV_N + c * 16;
            for (int idx = tid; idx < M * 8; idx += CTH) {
                int m = idx >> 3;
                int c2 = (idx & 7) << 1;
                float s0 = S.s_red[0][m][c2], s1 = S.s_red[0][m][c2 + 1];
                #pragma unroll
                for (int w = 1; w < NCW; ++w) {
                    s0 += S.s_red[w][m][c2];
                    s1 += S.s_red[w][m][c2 + 1];
                }
                *reinterpret_cast<uint32_t*>(dst_base + m * QKV_N + c2) = pack_bf16x2(s0, s1);
            }
            cbar();
            if (tid == 0) {
                if (c < 80) red_rel(&ws.attn_cnt[par].C_QA, 1u);
                else        red_rel(&ws.attn_cnt[par].C_KV, 1u);
            }
        } else {
            int stg = cons_acquire(S, c_seq);
            cons_mhc_fn_dots(
                ring[stg], S,
                ws.mix_attn + static_cast<int64_t>(par) * MAX_M * HC_STATS * NCTA,
                c, M, ncols, wk, lane);
            cons_release(S, stg, lane, c_seq);
            if (tid == 0) red_rel(&ws.attn_cnt[par].C_MIXA, 1u);
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_A3_WQA_END);

        // ====================================================================
        // Stage A4: q_norm (0..M-1) + MERGED hc_attn_fn (0..111) + kv_insert (128..131)
        // ====================================================================
        if (c < 112) {
            if (c < M) {
                if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_QA, 80u);
                cbar();
                float xf[8], wf[8];
                float sq = 0.0f;
                if (tid < 160) {
                    unpack_bf16x8_f32(ld_g_v4(ws.qr_kv + (static_cast<int64_t>(par) * MAX_M + c) * QKV_N + tid * 8), xf);
                    unpack_bf16x8_f32(ld_g_v4(L.q_norm_w + tid * 8), wf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
                }
                sq = warp_sum(sq);
                if (lane == 0 && wk < 5) S.s_red[wk][0][0] = sq;
                cbar();
                float total = S.s_red[0][0][0] + S.s_red[1][0][0] + S.s_red[2][0][0] + S.s_red[3][0][0] + S.s_red[4][0][0];
                float inv = rsqrtf(total * (1.0f / static_cast<float>(Q_RANK)) + P.norm_eps);
                if (tid < 160) {
                    float yf[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv * wf[i];
                    *reinterpret_cast<uint4*>(ws.qr + (static_cast<int64_t>(par) * MAX_M + c) * Q_RANK + tid * 8) = pack_f32_bf16x8(yf);
                }
                cbar();
                if (tid == 0) red_rel(&ws.attn_cnt[par].C_QRN, 1u);
            }
            // Single merged call site for hc_attn_fn_dots on CTAs 0..111!
            int stg = cons_acquire(S, c_seq);
            cons_mhc_fn_dots(
                ring[stg], S,
                ws.mix_attn + static_cast<int64_t>(par) * MAX_M * HC_STATS * NCTA,
                c, M, ncols, wk, lane);
            cons_release(S, stg, lane, c_seq);
            if (tid == 0) red_rel(&ws.attn_cnt[par].C_MIXA, 1u);
        } else if (c >= 128) {
            const int svc = c - 128;
            if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_KV, 32u);
            cbar();
            for (int row = svc; row < M; row += 4) {
                float xf[8], wf[8];
                float sq = 0.0f;
                if (tid < 64) {
                    unpack_bf16x8_f32(ld_g_v4(ws.qr_kv + (static_cast<int64_t>(par) * MAX_M + row) * QKV_N + Q_RANK + tid * 8), xf);
                    unpack_bf16x8_f32(ld_g_v4(L.kv_norm_w + tid * 8), wf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
                }
                sq = warp_sum(sq);
                if (lane == 0 && wk < 2) S.s_red[wk][0][0] = sq;
                cbar();
                float inv = rsqrtf((S.s_red[0][0][0] + S.s_red[1][0][0]) * (1.0f / static_cast<float>(KV_RANK)) + P.norm_eps);
                if (tid < 64) {
                    float yf[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv * wf[i];
                    uint4 kv_bf = pack_f32_bf16x8(yf);
                    unpack_bf16x8_f32(kv_bf, yf);

                    float amax = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

                    int64_t slot = L.swa_slot_map[row];
                    if (slot >= 0) {
                        int64_t blk_id  = slot / L.swa_bs;
                        int64_t blk_off = slot - blk_id * L.swa_bs;
                        uint8_t* page   = L.swa_kv_cache + blk_id * L.swa_page_stride;
                        uint8_t* vdst   = page + blk_off * REC_DATA;
                        if (tid < 56) {
                            float s_raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
                            uint32_t bits  = __float_as_uint(s_raw);
                            uint32_t exp_u = (bits >> 23) & 0xFFu;
                            if (bits & 0x7FFFFFu) exp_u += 1u;
                            if (exp_u > 254u) exp_u = 254u;
                            float inv_sc = __uint_as_float((254u - exp_u) << 23);
                            uint16_t p0 = cvt_f32x2_e4m3x2(yf[0] * inv_sc, yf[1] * inv_sc);
                            uint16_t p1 = cvt_f32x2_e4m3x2(yf[2] * inv_sc, yf[3] * inv_sc);
                            uint16_t p2 = cvt_f32x2_e4m3x2(yf[4] * inv_sc, yf[5] * inv_sc);
                            uint16_t p3 = cvt_f32x2_e4m3x2(yf[6] * inv_sc, yf[7] * inv_sc);
                            uint2 pk = make_uint2(
                                static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                            *reinterpret_cast<uint2*>(vdst + tid * 8) = pk;
                            if ((tid & 7) == 0) {
                                uint8_t* sc_dst = page + static_cast<int64_t>(L.swa_bs) * REC_DATA + blk_off * REC_SCALE;
                                sc_dst[tid >> 3] = static_cast<uint8_t>(exp_u);
                                if (tid == 0) sc_dst[7] = 0;
                            }
                        } else {
                            int64_t pos = P.positions[row];
                            int pair0 = (tid - 56) * 4;
                            const float* cs = L.cos_sin + pos * L.cos_sin_stride;
                            float4 cv = *reinterpret_cast<const float4*>(cs + pair0);
                            float4 sv = *reinterpret_cast<const float4*>(cs + 32 + pair0);
                            float cc[4] = {cv.x, cv.y, cv.z, cv.w};
                            float ss[4] = {sv.x, sv.y, sv.z, sv.w};
                            float rf[8];
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                float a = yf[2 * p], b = yf[2 * p + 1];
                                rf[2 * p]     = a * cc[p] - b * ss[p];
                                rf[2 * p + 1] = a * ss[p] + b * cc[p];
                            }
                            *reinterpret_cast<uint4*>(vdst + NOPE + (tid - 56) * 16) = pack_f32_bf16x8(rf);
                        }
                    }
                }
                cbar();
                if (tid == 0) red_rel(&ws.attn_cnt[par].C_INS, 1u);
            }
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_A4_QNORM_END);

        // ====================================================================
        // Stage A5: wq_b + Q-RoPE (CTAs 0..127) + OVERLAPPED hc_attn Sinkhorn (128..131!)
        // ====================================================================
        if (c < 128) {
            if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_QRN, static_cast<uint32_t>(M));
            cbar();
            const uint16_t* qr_base = ws.qr + static_cast<int64_t>(par) * MAX_M * Q_RANK;
            for (int idx = tid; idx < M * (Q_RANK >> 3); idx += CTH) {
                int m = idx / (Q_RANK >> 3);
                int v = idx - m * (Q_RANK >> 3);
                sts128(&u.qr_img[m][v * 8], ld_g_v4(qr_base + m * Q_RANK + v * 8));
            }
            cbar();

            uint16_t* q_base = ws.q + static_cast<int64_t>(par) * MAX_M * (16 * HEAD_DIM);
            #pragma unroll 1
            for (int ti = 0; ti < WQB_PER_CTA; ++ti) {
                int tile = c * WQB_PER_CTA + ti;
                int stg  = cons_acquire(S, c_seq);
                float acc[4] = {0, 0, 0, 0};
                mxfp8_mma_chunk_smem<40>(
                    ring[stg], reinterpret_cast<const uint32_t*>(ring[stg] + 20480),
                    &u.qr_img[0][0], M, Q_RANK, 0, wk, lane, g, q, acc);
                store_mma_to_sred(S, wk, g, q, 0, acc);
                cons_release(S, stg, lane, c_seq);

                const int n0 = tile * 16;
                const int head_off = n0 & 511;
                const bool is_rope = (head_off >= NOPE);
                for (int idx = tid; idx < M * 8; idx += CTH) {
                    int m  = idx >> 3;
                    int c2 = (idx & 7) << 1;
                    float s0 = S.s_red[0][m][c2], s1 = S.s_red[0][m][c2 + 1];
                    #pragma unroll
                    for (int w = 1; w < NCW; ++w) {
                        s0 += S.s_red[w][m][c2];
                        s1 += S.s_red[w][m][c2 + 1];
                    }
                    if (is_rope) {
                        uint32_t bp = pack_bf16x2(s0, s1);
                        float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bp));
                        int64_t pos = P.positions[m];
                        int pair = ((head_off - NOPE) + c2) >> 1;
                        const float* cs = L.cos_sin + pos * L.cos_sin_stride;
                        float cc = cs[pair], ss = cs[32 + pair];
                        s0 = bf.x * cc - bf.y * ss;
                        s1 = bf.x * ss + bf.y * cc;
                    }
                    *reinterpret_cast<uint32_t*>(q_base + m * (16 * HEAD_DIM) + n0 + c2) = pack_bf16x2(s0, s1);
                }
                cbar();
            }
            if (tid == 0) red_rel(&ws.attn_cnt[par].C_QB, 1u);
        } else {
            const int svc = c - 128;
            if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_MIXA, static_cast<uint32_t>(NCTA));
            cbar();
            for (int m = svc; m < M; m += 4) {
                cons_mhc_sinkhorn_row(
                    ws.mix_attn + static_cast<int64_t>(par) * MAX_M * HC_STATS * NCTA,
                    L.hc_attn_scale, L.hc_attn_base,
                    ws.post_a + (par * MAX_M + m) * HC,
                    ws.comb_a + (par * MAX_M + m) * 16,
                    ws.pre_a  + (par * MAX_M + m) * HC,
                    S, m, wk, lane, P.rms_eps, P.hc_eps);
                if (tid == 0) red_rel(&ws.attn_cnt[par].C_SINK_A, 1u);
            }
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_A5_WQB_END);

        // ====================================================================
        // Stage A6: SparseMLA (CTAs 0..M*16-1, compact!)
        // ====================================================================
        if (c < M * ANCH) {
            cons_sparse_mla<SHAPE_TP, PROFILE>(ws, L, P, u, l, par, c, M, tid, wk, lane);
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_A6_MLA_COMB_END);

        // ====================================================================
        // Stage F1: wo_a (CTAs 0..127)
        // ====================================================================
        if (c < 128) {
            if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_O, static_cast<uint32_t>(M * ANCH));
            cbar();
            const int grp = (SHAPE_TP == 4) ? (c >> 6) : 0;
            const uint16_t* o_base = ws.attn_out + static_cast<int64_t>(par) * MAX_M * (LOCAL_HEADS * HEAD_DIM);
            for (int idx = tid; idx < M * (4096 >> 3); idx += CTH) {
                int m = idx / (4096 >> 3);
                int v = idx - m * (4096 >> 3);
                sts128(&u.og_img[m][v * 8], ld_g_v4(o_base + m * (LOCAL_HEADS * HEAD_DIM) + grp * 4096 + v * 8));
            }
            cbar();

            float acc[4] = {0, 0, 0, 0};
            const int kg0_base = (SHAPE_TP == 4) ? 0 : ((c & 1) * 64);
            #pragma unroll 1
            for (int st = 0; st < WOA_STAGES; ++st) {
                int stg = cons_acquire(S, c_seq);
                mxfp8_mma_chunk_smem<32>(
                    ring[stg], reinterpret_cast<const uint32_t*>(ring[stg] + 16384),
                    &u.og_img[0][0], M, 4096, kg0_base + st * 32, wk, lane, g, q, acc);
                cons_release(S, stg, lane, c_seq);
            }
            store_mma_to_sred(S, wk, g, q, 0, acc);
            cbar();

            if constexpr (SHAPE_TP == 4) {
                const int tile = c & 63;
                uint16_t* z_dst = ws.z + static_cast<int64_t>(par) * MAX_M * 2048 + grp * 1024 + tile * 16;
                for (int idx = tid; idx < M * 8; idx += CTH) {
                    int m  = idx >> 3;
                    int c2 = (idx & 7) << 1;
                    float s0 = S.s_red[0][m][c2], s1 = S.s_red[0][m][c2 + 1];
                    #pragma unroll
                    for (int w = 1; w < NCW; ++w) {
                        s0 += S.s_red[w][m][c2];
                        s1 += S.s_red[w][m][c2 + 1];
                    }
                    *reinterpret_cast<uint32_t*>(z_dst + m * 2048 + c2) = pack_bf16x2(s0, s1);
                }
                cbar();
                if (tid == 0) red_rel(&ws.attn_cnt[par].C_Z, 1u);
            } else {
                const int tile = c >> 1;
                const int sp   = c & 1;
                float* p_dst = ws.woa_part + ((static_cast<int64_t>(par) * 2 + sp) * MAX_M) * 1024 + tile * 16;
                for (int idx = tid; idx < M * 4; idx += CTH) {
                    int m = idx >> 2, c4 = (idx & 3) << 2;
                    float4 v = make_float4(S.s_red[0][m][c4], S.s_red[0][m][c4 + 1], S.s_red[0][m][c4 + 2], S.s_red[0][m][c4 + 3]);
                    #pragma unroll
                    for (int w = 1; w < NCW; ++w) {
                        v.x += S.s_red[w][m][c4];     v.y += S.s_red[w][m][c4 + 1];
                        v.z += S.s_red[w][m][c4 + 2]; v.w += S.s_red[w][m][c4 + 3];
                    }
                    *reinterpret_cast<float4*>(p_dst + m * 1024 + c4) = v;
                }
                cbar();
                if (tid == 0) {
                    fence_acq_rel_gpu();
                    uint32_t prev = atomicAdd(&ws.attn_cnt[par].C_WOA_TKT[tile], 1u);
                    if (prev == 1u) {
                        fence_acq_rel_gpu();
                        S.s_woa_last = 1;
                    } else {
                        S.s_woa_last = 0;
                    }
                }
                cbar();
                if (S.s_woa_last) {
                    const float* p0 = ws.woa_part + (static_cast<int64_t>(par) * 2 + 0) * MAX_M * 1024 + tile * 16;
                    const float* p1 = ws.woa_part + (static_cast<int64_t>(par) * 2 + 1) * MAX_M * 1024 + tile * 16;
                    uint16_t* z_dst = ws.z + static_cast<int64_t>(par) * MAX_M * 2048 + tile * 16;
                    for (int idx = tid; idx < M * 8; idx += CTH) {
                        int m = idx >> 3, c2 = (idx & 7) << 1;
                        float s0 = p0[m * 1024 + c2]     + p1[m * 1024 + c2];
                        float s1 = p0[m * 1024 + c2 + 1] + p1[m * 1024 + c2 + 1];
                        *reinterpret_cast<uint32_t*>(z_dst + m * 2048 + c2) = pack_bf16x2(s0, s1);
                    }
                    cbar();
                    if (tid == 0) red_rel(&ws.attn_cnt[par].C_Z, 1u);
                }
            }
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_F1_WOA_END);

        // ====================================================================
        // Stage F2: wo_b (ALL 132 CTAs, exact 1:1 owned cols!) + AR #1
        // ====================================================================
        {
            constexpr uint32_t Z_TARGET = (SHAPE_TP == 4) ? 128u : 64u;
            if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_Z, Z_TARGET);
            cbar();
            const uint16_t* z_base = ws.z + static_cast<int64_t>(par) * MAX_M * 2048;
            for (int idx = tid; idx < M * (WOB_K >> 3); idx += CTH) {
                int m = idx / (WOB_K >> 3);
                int v = idx - m * (WOB_K >> 3);
                sts128(&u.z_img[m][v * 8], ld_g_v4(z_base + m * 2048 + v * 8));
            }
            cbar();

            #pragma unroll 1
            for (int ti = 0; ti < nt; ++ti) {
                float acc[4] = {0, 0, 0, 0};
                #pragma unroll 1
                for (int st = 0; st < WOB_STAGES; ++st) {
                    int stg = cons_acquire(S, c_seq);
                    mxfp8_mma_chunk_smem<32>(
                        ring[stg], reinterpret_cast<const uint32_t*>(ring[stg] + 16384),
                        &u.z_img[0][0], M, 2048, st * 32, wk, lane, g, q, acc);
                    cons_release(S, stg, lane, c_seq);
                }
                store_mma_to_sred(S, wk, g, q, ti * 16, acc);
            }
            cbar();
            for (int idx = tid; idx < M * (ncols >> 1); idx += CTH) {
                int hpr = ncols >> 1;
                int m  = idx / hpr;
                int c2 = (idx - m * hpr) << 1;
                float s0 = S.s_red[0][m][c2], s1 = S.s_red[0][m][c2 + 1];
                #pragma unroll
                for (int w = 1; w < NCW; ++w) {
                    s0 += S.s_red[w][m][c2];
                    s1 += S.s_red[w][m][c2 + 1];
                }
                *reinterpret_cast<uint32_t*>(&S.s_yp[m][c2]) = pack_bf16x2(s0, s1);
            }
            cbar();
            cons_allreduce_slice<SHAPE_TP, COMM_MODE>(ws, S, M, col0, ncols, tid);
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_F2_WOB_END);

        // ====================================================================
        // Stage G: Zero-Stack-Frame Warp-Per-Token FFN mHC SMEM Update + Collapse
        // ====================================================================
        {
            if (tid == 0) spin_ge_rlx(&ws.attn_cnt[par].C_SINK_A, static_cast<uint32_t>(M));
            cbar();
            if (tid < M * HC) {
                int m = tid >> 2, st = tid & 3;
                S.s_post[m][st] = ws.post_a[(par * MAX_M + m) * HC + st];
                S.s_pre[m][st]  = ws.pre_a[(par * MAX_M + m) * HC + st];
            }
            if (tid < M * 16) {
                int m = tid >> 4, idx = tid & 15;
                S.s_comb[m][idx] = ws.comb_a[(par * MAX_M + m) * 16 + idx];
            }
            cbar();

            if (wk < M) {
                float pv[4], qv[4], cv[4][4];
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    pv[st] = S.s_pre[wk][st];
                    qv[st] = S.s_post[wk][st];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) cv[k][st] = S.s_comb[wk][k * 4 + st];
                }
                float sq = 0.0f;
                for (int j = lane; j < ncols; j += 32) {
                    float yv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_yp[wk][j]));
                    float rv[4], rn[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) rv[k] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_res[wk][k][j]));
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        float val = qv[st] * yv;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) val = fmaf(cv[k][st], rv[k], val);
                        __nv_bfloat16 bv = __float2bfloat16_rn(val);
                        S.s_res[wk][st][j] = *reinterpret_cast<const uint16_t*>(&bv);
                        rn[st] = __bfloat162float(bv);
                    }
                    float col_f = fmaf(pv[3], rn[3], fmaf(pv[2], rn[2], fmaf(pv[1], rn[1], pv[0] * rn[0])));
                    __nv_bfloat16 cb = __float2bfloat16_rn(col_f);
                    S.s_col[wk][j] = *reinterpret_cast<const uint16_t*>(&cb);
                    float cf = __bfloat162float(cb);
                    sq = fmaf(cf, cf, sq);
                }
                sq = warp_sum(sq);
                if (lane == 0) ws.ffn_sq[(par * MAX_M + wk) * NCTA + c] = sq;
            }
            cbar();
            if (tid == 0) red_rel(ws.C_SS, 1u);
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_G_MHC_END);

        // ====================================================================
        // Stage H1: Coalesced ffn_norm + CTA 0 zeroes attn_cnt[par^1] + x_img load
        // ====================================================================
        if (tid == 0) spin_ge_rlx(ws.C_SS, static_cast<uint32_t>(NCTA) * ncall);
        cbar();

        if (c == 0) {
            uint32_t* ap = reinterpret_cast<uint32_t*>(&ws.attn_cnt[par ^ 1]);
            constexpr int NW_ATTN = static_cast<int>(sizeof(AttnCounters) / sizeof(uint32_t));
            for (int i = tid; i < NW_ATTN; i += CTH) ap[i] = 0u;
        }

        if (wk < M) {
            const float* sp = ws.ffn_sq + (par * MAX_M + wk) * NCTA;
            float acc = 0.0f;
            if (lane < 32) {
                float4 v = *reinterpret_cast<const float4*>(sp + lane * 4);
                acc = (v.x + v.y) + (v.z + v.w);
            }
            if (lane == 0) {
                float4 tail = *reinterpret_cast<const float4*>(sp + 128);
                acc += (tail.x + tail.y) + (tail.z + tail.w);
            }
            acc = warp_sum(acc);
            if (lane == 0) S.s_inv_rms[wk] = rsqrtf(acc * (1.0f / static_cast<float>(D)) + P.norm_eps);
        }
        cbar();
        for (int idx = tid; idx < M * (ncols >> 3); idx += CTH) {
            int vpr = ncols >> 3;
            int m = idx / vpr, v = idx - m * vpr;
            int j = v * 8;
            float xf[8], wf[8], yf[8];
            unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(&S.s_col[m][j]), xf);
            unpack_bf16x8_f32(ld_g_v4(L.ffn_norm_w + col0 + j), wf);
            float inv = S.s_inv_rms[m];
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv * wf[i];
            *reinterpret_cast<uint4*>(ws.x_norm_f + (static_cast<int64_t>(par) * MAX_M + m) * D + col0 + j) = pack_f32_bf16x8(yf);
        }
        cbar();
        if (tid == 0) red_rel(&ws.ffn_cnt[par].C_XNORM_F, 1u);
        stamp_prof<PROFILE>(ws, l, c, tid, P_H_NORM_END);

        if (tid == 0) spin_ge_rlx(&ws.ffn_cnt[par].C_XNORM_F, static_cast<uint32_t>(NCTA));
        cbar();
        {
            const uint16_t* xnf_base = ws.x_norm_f + static_cast<int64_t>(par) * MAX_M * D;
            for (int idx = tid; idx < M * (D >> 3); idx += CTH) {
                int m = idx / (D >> 3);
                int v = idx - m * (D >> 3);
                sts128(&u.x_img[m][v * 8], ld_g_v4(xnf_base + m * D + v * 8));
            }
        }
        cbar();

        // ====================================================================
        // Stage H2: Tensor Core MMA Router (0..119) + OVERLAPPED hc_ffn_fn (120..131!)
        // ====================================================================
        if (c < 120) {
            cons_router_mma(ws, ring, u, S, par, c, M, tid, wk, lane, g, q, c_seq);
        } else {
            int stg = cons_acquire(S, c_seq);
            cons_mhc_fn_dots(
                ring[stg], S,
                ws.mix_ffn + static_cast<int64_t>(par) * MAX_M * HC_STATS * NCTA,
                c, M, ncols, wk, lane);
            cons_release(S, stg, lane, c_seq);
            if (tid == 0) red_rel(&ws.ffn_cnt[par].C_MIXF_PART, 1u);
        }
        stamp_prof<PROFILE>(ws, l, c, tid, P_H_ROUTER_END);

        // ====================================================================
        // Stage H3: 8-CTA float4 Top-6 (0..M-1) + CTA0 CompactRoute + MERGED hc_ffn_fn (0..119)
        // ====================================================================
        if (c < 120) {
            if (c < M) {
                if (tid == 0) spin_ge_rlx(&ws.ffn_cnt[par].C_RT, 120u);
                cbar();
                stamp_prof<PROFILE>(ws, l, c, tid, P_H3_CRT);
                cons_topk_row_8cta(ws, L, P, S, par, c, tid, wk, lane);
                stamp_prof<PROFILE>(ws, l, c, tid, P_H3_TOPK);
                if (c == 0) {
                    cons_cta0_build_compact_route(ws, S, par, M, tid, wk, lane);
                    stamp_prof<PROFILE>(ws, l, c, tid, P_H3_SORT);
                }
            }
            // Single merged call site for hc_ffn_fn_dots on CTAs 0..119!
            int stg = cons_acquire(S, c_seq);
            cons_mhc_fn_dots(
                ring[stg], S,
                ws.mix_ffn + static_cast<int64_t>(par) * MAX_M * HC_STATS * NCTA,
                c, M, ncols, wk, lane);
            cons_release(S, stg, lane, c_seq);
            if (tid == 0) red_rel(&ws.ffn_cnt[par].C_MIXF_PART, 1u);
        } else if (c >= 124 && c < 124 + M) {
            // Run FFN Sinkhorn BEFORE waking Stage I Producer -> 100% absorbed by dynamic W13 work stealing!
            const int row = c - 124;
            if (tid == 0) spin_ge_rlx(&ws.ffn_cnt[par].C_MIXF_PART, static_cast<uint32_t>(NCTA));
            cbar();
            cons_mhc_sinkhorn_row(
                ws.mix_ffn + static_cast<int64_t>(par) * MAX_M * HC_STATS * NCTA,
                L.hc_ffn_scale, L.hc_ffn_base,
                ws.post_f + (par * MAX_M + row) * HC,
                ws.comb_f + (par * MAX_M + row) * 16,
                ws.pre_f  + (par * MAX_M + row) * HC,
                S, row, wk, lane, P.rms_eps, P.hc_eps);
            if (tid == 0) red_rel(&ws.ffn_cnt[par].C_MIXF, 1u);
        }
        if (c != 0) {
            if (tid == 0) spin_ge_rlx(&ws.ffn_cnt[par].C_ROUTE_RDY, 1u);
            cbar();
        }

        cons_load_compact_route_to_smem(ws, S, par, tid);
        stamp_prof<PROFILE>(ws, l, c, tid, P_H_TOPK_END);

        // ====================================================================
        // Stage I: Wave-Balanced Clean 3-Loop Humming W13/W2 + Shared SH13/SH2
        // ====================================================================
        cons_moe_stage<SHAPE_TP, PROFILE>(ws, L, P, ring, u, S, l, par, c, M, ftb, nt, col0, ncols, tid, wk, lane, c_seq, w2_ph);
        stamp_prof<PROFILE>(ws, l, c, tid, P_I_MOE_END);

        for (int idx = tid; idx < M * (ncols >> 1); idx += CTH) {
            int hpr = ncols >> 1;
            int m = idx / hpr, c2 = (idx - m * hpr) << 1;
            *reinterpret_cast<uint32_t*>(&S.s_yp[m][c2]) = pack_bf16x2(S.s_moe_acc[m][c2], S.s_moe_acc[m][c2 + 1]);
        }
        cbar();
        cons_allreduce_slice<SHAPE_TP, COMM_MODE>(ws, S, M, col0, ncols, tid);
        stamp_prof<PROFILE>(ws, l, c, tid, P_LAYER_END);
    }

    // ========================================================================
    // Final Epilogue
    // ========================================================================
    {
        const int last_par = static_cast<int>((base_call + static_cast<uint32_t>(P.num_layers - 1)) & 1u);
        if (tid == 0) spin_ge_rlx(&ws.ffn_cnt[last_par].C_MIXF, static_cast<uint32_t>(M));
        cbar();
        if (tid < M * HC) {
            int m = tid >> 2, st = tid & 3;
            S.s_post[m][st] = ws.post_f[(last_par * MAX_M + m) * HC + st];
            S.s_pre[m][st]  = ws.pre_f[(last_par * MAX_M + m) * HC + st];
            if (c == 0 && P.out_pre != nullptr) P.out_pre[m * HC + st] = S.s_pre[m][st];
        }
        if (tid < M * 16) {
            int m = tid >> 4, idx = tid & 15;
            S.s_comb[m][idx] = ws.comb_f[(last_par * MAX_M + m) * 16 + idx];
        }
        cbar();
        if (wk < M) {
            float qv[4], cv[4][4];
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                qv[st] = S.s_post[wk][st];
                #pragma unroll
                for (int k = 0; k < 4; ++k) cv[k][st] = S.s_comb[wk][k * 4 + st];
            }
            for (int j = lane; j < ncols; j += 32) {
                float yv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_yp[wk][j]));
                float rv[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) rv[k] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&S.s_res[wk][k][j]));
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    float val = qv[st] * yv;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) val = fmaf(cv[k][st], rv[k], val);
                    __nv_bfloat16 bv = __float2bfloat16_rn(val);
                    P.out_x4s[(static_cast<int64_t>(wk) * HC + st) * D + col0 + j] = *reinterpret_cast<const uint16_t*>(&bv);
                }
            }
        }
        cbar();
        if (tid == 0) {
            ws.tick[c] = base_call + static_cast<uint32_t>(P.num_layers);
            if constexpr (COMM_MODE == 1) {
                if (c == 0 && ws.stage_state != nullptr) {
                    ws.stage_state[0] = S.lamport_gen;
                    ws.stage_state[1] = (S.lamport_gen + static_cast<uint32_t>(LAMPORT_GENS - 1)) % static_cast<uint32_t>(LAMPORT_GENS);
                }
            }
        }
    }
}

// ============================================================================
// Helper Kernels: pack_hc_fn_per_cta & baseline_mhc_seam
// ============================================================================
__global__ void pack_hc_fn_per_cta_kernel(
    const float* __restrict__ fn, // [24, 20480]
    float* __restrict__ out       // [132, 4608]
) {
    int c = blockIdx.x;
    int ftb, nt;
    my_tiles(c, ftb, nt);
    int col0 = ftb * 16;
    int ncols = nt * 16;
    int total = HC_MIX * HC * ncols;
    float* dst = out + static_cast<int64_t>(c) * 4608;
    for (int idx = threadIdx.x; idx < 4608; idx += blockDim.x) {
        if (idx < total) {
            int ms = idx / ncols;
            int j  = idx - ms * ncols;
            int mix = ms >> 2;
            int st  = ms & 3;
            dst[idx] = fn[static_cast<int64_t>(mix) * (HC * D) + static_cast<int64_t>(st) * D + col0 + j];
        } else {
            dst[idx] = 0.0f;
        }
    }
}

template <bool FOLD, bool DO_NORM>
__global__ void __launch_bounds__(256, 4)
baseline_mhc_seam_kernel(
    const uint16_t* __restrict__ x_in,
    const uint16_t* __restrict__ res_in,
    const float*    __restrict__ post_mix,
    const float*    __restrict__ comb_mix,
    const float*    __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w,
    uint16_t*       __restrict__ res_out,
    uint16_t*       __restrict__ x_norm_out,
    float norm_eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint4 s_col[640];
    __shared__ float s_wsq[8];

    float qv[4], cv[4][4], pv[4];
    if constexpr (FOLD) {
        float4 q4 = *reinterpret_cast<const float4*>(post_mix + m * 4);
        qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 c4 = *reinterpret_cast<const float4*>(comb_mix + m * 16 + k * 4);
            cv[k][0] = c4.x; cv[k][1] = c4.y; cv[k][2] = c4.z; cv[k][3] = c4.w;
        }
    }
    if constexpr (DO_NORM) {
        float4 p4 = *reinterpret_cast<const float4*>(pre_mix + m * 4);
        pv[0] = p4.x; pv[1] = p4.y; pv[2] = p4.z; pv[3] = p4.w;
    }

    float sq = 0.0f;
    for (int v = tid; v < 640; v += 256) {
        int col8 = v * 8;
        float rv[4][8];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            unpack_bf16x8_f32(ld_g_v4(res_in + (static_cast<int64_t>(m) * 4 + k) * D + col8), rv[k]);
        }
        if constexpr (FOLD) {
            float xv[8];
            unpack_bf16x8_f32(ld_g_v4(x_in + static_cast<int64_t>(m) * D + col8), xv);
            uint4 out_w[4];
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                float vals[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float val = qv[st] * xv[e];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) val = fmaf(cv[k][st], rv[k][e], val);
                    vals[e] = val;
                }
                out_w[st] = pack_f32_bf16x8(vals);
                *reinterpret_cast<uint4*>(res_out + (static_cast<int64_t>(m) * 4 + st) * D + col8) = out_w[st];
            }
            if constexpr (DO_NORM) {
                #pragma unroll
                for (int st = 0; st < 4; ++st) unpack_bf16x8_f32(out_w[st], rv[st]);
            }
        } else if (res_out != res_in) {
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                *reinterpret_cast<uint4*>(res_out + (static_cast<int64_t>(m) * 4 + st) * D + col8) = pack_f32_bf16x8(rv[st]);
            }
        }
        if constexpr (DO_NORM) {
            float cf[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                cf[e] = fmaf(pv[3], rv[3][e], fmaf(pv[2], rv[2][e], fmaf(pv[1], rv[1][e], pv[0] * rv[0][e])));
            }
            uint4 cw = pack_f32_bf16x8(cf);
            s_col[v] = cw;
            unpack_bf16x8_f32(cw, cf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) sq = fmaf(cf[e], cf[e], sq);
        }
    }
    if constexpr (!DO_NORM) return;

    sq = warp_sum(sq);
    if (lane == 0) s_wsq[wk] = sq;
    __syncthreads();
    float tot = (s_wsq[0] + s_wsq[1]) + (s_wsq[2] + s_wsq[3]) + (s_wsq[4] + s_wsq[5]) + (s_wsq[6] + s_wsq[7]);
    float inv = rsqrtf(tot * (1.0f / static_cast<float>(D)) + norm_eps);
    for (int v = tid; v < 640; v += 256) {
        float xf[8], wf[8], yf[8];
        unpack_bf16x8_f32(s_col[v], xf);
        unpack_bf16x8_f32(ld_g_v4(norm_w + v * 8), wf);
        #pragma unroll
        for (int e = 0; e < 8; ++e) yf[e] = xf[e] * inv * wf[e];
        *reinterpret_cast<uint4*>(x_norm_out + static_cast<int64_t>(m) * D + v * 8) = pack_f32_bf16x8(yf);
    }
}

// ============================================================================
// Host TMA 3D Descriptor Builder
// ============================================================================
static PFN_cuTensorMapEncodeTiled_v12000 get_tma_encode_fn() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        void* ptr = nullptr;
        cudaDriverEntryPointQueryResult res;
        cudaError_t err = cudaGetDriverEntryPointByVersion(
            "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &res);
        TORCH_CHECK(err == cudaSuccess && ptr != nullptr, "Failed to load cuTensorMapEncodeTiled");
        fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
    }
    return fn;
}

static void encode_tma_3d(
    CUtensorMap& tm,
    const void* base_ptr,
    CUtensorMapDataType dtype,
    uint64_t d0, uint64_t d1, uint64_t d2,
    uint64_t s1_bytes, uint64_t s2_bytes,
    uint32_t b0, uint32_t b1, uint32_t b2,
    CUtensorMapL2promotion l2p
) {
    uint64_t gdim[3]     = {d0, d1, d2};
    uint64_t gstride[2]  = {s1_bytes, s2_bytes};
    uint32_t box[3]      = {b0, b1, b2};
    uint32_t estride[3]  = {1u, 1u, 1u};
    CUresult r = get_tma_encode_fn()(
        &tm, dtype, 3, const_cast<void*>(base_ptr),
        gdim, gstride, box, estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        l2p,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed with CUresult=", static_cast<int>(r));
}

template <typename T>
static T* dict_ptr(const pybind11::dict& d, const char* key, bool req = false) {
    if (!d.contains(key) || d[key].is_none()) {
        if (req) throw std::runtime_error(std::string("Missing required key: ") + key);
        return nullptr;
    }
    auto t = d[key].cast<torch::Tensor>();
    return t.defined() ? reinterpret_cast<T*>(t.data_ptr()) : nullptr;
}

static int64_t dict_i64(const pybind11::dict& d, const char* key, int64_t def = 0) {
    if (!d.contains(key) || d[key].is_none()) return def;
    return d[key].cast<int64_t>();
}

torch::Tensor pack_hc_fn_per_cta(torch::Tensor fn) {
    TORCH_CHECK(fn.dim() == 2 && fn.size(0) == 24 && fn.size(1) == 20480 && fn.dtype() == torch::kFloat32 && fn.is_contiguous());
    auto out = torch::empty({NCTA, 4608}, fn.options());
    pack_hc_fn_per_cta_kernel<<<NCTA, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        fn.data_ptr<float>(), out.data_ptr<float>());
    return out;
}

torch::Tensor build_workspace(const pybind11::dict& d) {
    MegaV2Workspace ws{};
    ws.C_SSA             = dict_ptr<uint32_t>(d, "C_SSA", true);
    ws.C_SS              = dict_ptr<uint32_t>(d, "C_SS", true);
    ws.tick              = dict_ptr<uint32_t>(d, "tick", true);
    ws.attn_cnt          = dict_ptr<AttnCounters>(d, "attn_cnt", true);
    ws.ffn_cnt           = dict_ptr<FfnCounters>(d, "ffn_cnt", true);
    ws.attn_sq           = dict_ptr<float>(d, "attn_sq", true);
    ws.ffn_sq            = dict_ptr<float>(d, "ffn_sq", true);
    ws.mix_attn          = dict_ptr<float>(d, "mix_attn", true);
    ws.mix_ffn           = dict_ptr<float>(d, "mix_ffn", true);
    ws.post_a            = dict_ptr<float>(d, "post_a", true);
    ws.comb_a            = dict_ptr<float>(d, "comb_a", true);
    ws.pre_a             = dict_ptr<float>(d, "pre_a", true);
    ws.post_f            = dict_ptr<float>(d, "post_f", true);
    ws.comb_f            = dict_ptr<float>(d, "comb_f", true);
    ws.pre_f             = dict_ptr<float>(d, "pre_f", true);
    ws.x_norm_a          = dict_ptr<uint16_t>(d, "x_norm_a", true);
    ws.x_norm_f          = dict_ptr<uint16_t>(d, "x_norm_f", true);
    ws.qr_kv             = dict_ptr<uint16_t>(d, "qr_kv", true);
    ws.qr                = dict_ptr<uint16_t>(d, "qr", true);
    ws.q                 = dict_ptr<uint16_t>(d, "q", true);
    ws.mla_part          = dict_ptr<float>(d, "mla_part", true);
    ws.mla_stats         = dict_ptr<float>(d, "mla_stats", true);
    ws.attn_out          = dict_ptr<uint16_t>(d, "attn_out", true);
    ws.woa_part          = dict_ptr<float>(d, "woa_part", true);
    ws.z                 = dict_ptr<uint16_t>(d, "z", true);
    ws.router_part       = dict_ptr<float>(d, "router_part", true);
    ws.tk_id             = dict_ptr<int>(d, "tk_id", true);
    ws.tk_wt             = dict_ptr<float>(d, "tk_wt", true);
    ws.route             = dict_ptr<CompactRoute>(d, "route", true);
    ws.sh_gu             = dict_ptr<uint16_t>(d, "sh_gu", true);
    ws.w13_part          = dict_ptr<float>(d, "w13_part", true);
    ws.inter_tile        = dict_ptr<uint16_t>(d, "inter_tile", true);
    ws.mailbox_local     = dict_ptr<uint16_t>(d, "mailbox_local", false);
    ws.mailbox_multicast = static_cast<uint64_t>(dict_i64(d, "mailbox_multicast", 0));
    ws.stage_state       = dict_ptr<uint32_t>(d, "stage_state", false);
    ws.tp                = static_cast<int>(dict_i64(d, "tp", 4));
    ws.rank              = static_cast<int>(dict_i64(d, "rank", 0));
    ws.capacity_m        = static_cast<int>(dict_i64(d, "capacity_m", MAX_M));
    ws.prof_ns           = dict_ptr<uint64_t>(d, "prof_ns", false);

    auto dev = d["C_SSA"].cast<torch::Tensor>().device();
    auto buf = torch::empty({static_cast<int64_t>(sizeof(MegaV2Workspace))},
                            torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    cudaMemcpy(buf.data_ptr(), &ws, sizeof(MegaV2Workspace), cudaMemcpyHostToDevice);
    return buf;
}

torch::Tensor build_layers(const pybind11::list& layer_dicts, int shape_tp) {
    TORCH_CHECK(shape_tp == 4 || shape_tp == 8, "shape_tp must be 4 or 8");
    const int nly = static_cast<int>(layer_dicts.size());
    std::vector<MegaV2LayerDesc> host(nly);
    torch::Device dev(torch::kCUDA, 0);

    for (int i = 0; i < nly; ++i) {
        auto d = layer_dicts[i].cast<pybind11::dict>();
        MegaV2LayerDesc& L = host[i];
        std::memset(&L, 0, sizeof(MegaV2LayerDesc));
        if (i == 0) dev = d["attn_norm_w"].cast<torch::Tensor>().device();

        L.hc_attn_fn_cta = dict_ptr<float>(d, "hc_attn_fn_cta", true);
        L.hc_attn_scale  = dict_ptr<float>(d, "hc_attn_scale", true);
        L.hc_attn_base   = dict_ptr<float>(d, "hc_attn_base", true);
        L.attn_norm_w    = dict_ptr<uint16_t>(d, "attn_norm_w", true);
        L.hc_ffn_fn_cta  = dict_ptr<float>(d, "hc_ffn_fn_cta", true);
        L.hc_ffn_scale   = dict_ptr<float>(d, "hc_ffn_scale", true);
        L.hc_ffn_base    = dict_ptr<float>(d, "hc_ffn_base", true);
        L.ffn_norm_w     = dict_ptr<uint16_t>(d, "ffn_norm_w", true);

        L.wqa_wkv_w      = dict_ptr<uint8_t>(d, "wqa_wkv_w", true);
        L.wqa_wkv_s      = dict_ptr<uint32_t>(d, "wqa_wkv_s", true);
        L.q_norm_w       = dict_ptr<uint16_t>(d, "q_norm_w", true);
        L.kv_norm_w      = dict_ptr<uint16_t>(d, "kv_norm_w", true);
        L.wq_b_w         = dict_ptr<uint8_t>(d, "wq_b_w", true);
        L.wq_b_s         = dict_ptr<uint32_t>(d, "wq_b_s", true);
        L.wo_a_w         = dict_ptr<uint8_t>(d, "wo_a_w", true);
        L.wo_a_s         = dict_ptr<uint32_t>(d, "wo_a_s", true);
        L.wo_b_w         = dict_ptr<uint8_t>(d, "wo_b_w", true);
        L.wo_b_s         = dict_ptr<uint32_t>(d, "wo_b_s", true);

        L.attn_sink      = dict_ptr<float>(d, "attn_sink", true);
        auto cs_t        = d["cos_sin"].cast<torch::Tensor>();
        L.cos_sin        = cs_t.data_ptr<float>();
        L.cos_sin_stride = static_cast<int>(cs_t.stride(0));

        auto swa_c       = d["swa_kv_cache"].cast<torch::Tensor>();
        L.swa_kv_cache   = swa_c.data_ptr<uint8_t>();
        L.swa_page_stride= swa_c.stride(0);
        L.swa_bs         = static_cast<int>(swa_c.size(1));
        L.swa_slots      = swa_c.size(0) * swa_c.size(1);

        auto cmp_c       = d["cmp_kv_cache"].cast<torch::Tensor>();
        L.cmp_kv_cache   = cmp_c.data_ptr<uint8_t>();
        L.cmp_page_stride= cmp_c.stride(0);
        L.cmp_bs         = static_cast<int>(cmp_c.size(1));
        L.cmp_slots      = cmp_c.size(0) * cmp_c.size(1);

        L.swa_slot_map   = dict_ptr<int64_t>(d, "swa_slot_map", true);
        auto swa_idx     = d["swa_indices"].cast<torch::Tensor>();
        L.swa_indices    = swa_idx.data_ptr<int32_t>();
        L.swa_idx_stride = static_cast<int>(swa_idx.stride(0));
        L.swa_lens       = dict_ptr<int32_t>(d, "swa_lens", true);

        auto cmp_idx     = d["cmp_indices"].cast<torch::Tensor>();
        L.cmp_indices    = cmp_idx.data_ptr<int32_t>();
        L.cmp_idx_stride = static_cast<int>(cmp_idx.stride(0));
        L.cmp_lens       = dict_ptr<int32_t>(d, "cmp_lens", true);

        L.router_w_pack  = dict_ptr<uint4>(d, "router_w_pack", true);
        L.router_bias    = dict_ptr<float>(d, "router_bias", true);
        L.sh_w13_w       = dict_ptr<uint8_t>(d, "sh_w13_w", true);
        L.sh_w13_s       = dict_ptr<uint32_t>(d, "sh_w13_s", true);
        L.sh_w2_w        = dict_ptr<uint8_t>(d, "sh_w2_w", true);
        L.sh_w2_s        = dict_ptr<uint32_t>(d, "sh_w2_s", true);

        L.s13_2          = dict_ptr<float>(d, "s13_2", true);
        L.s2_2           = dict_ptr<float>(d, "s2_2", true);

        auto w13_t = d["w13"].cast<torch::Tensor>();
        auto s13_t = d["s13"].cast<torch::Tensor>();
        auto w2_t  = d["w2"].cast<torch::Tensor>();
        auto s2_t  = d["s2"].cast<torch::Tensor>();

        const uint64_t n_pad   = (shape_tp == 4) ? 1280ull : 768ull;
        const uint64_t k_pad   = (shape_tp == 4) ? 640ull  : 384ull;
        const uint32_t w2_kblk = (shape_tp == 4) ? 9u : 5u;

        encode_tma_3d(
            L.tm_w13, w13_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64,
            n_pad * 4ull, 80ull, static_cast<uint64_t>(NE),
            n_pad * 8ull * 4ull, 80ull * n_pad * 8ull * 4ull,
            256u, 8u, 1u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        encode_tma_3d(
            L.tm_s13, s13_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
            n_pad, 160ull, static_cast<uint64_t>(NE),
            n_pad, 160ull * n_pad,
            64u, 16u, 1u, CU_TENSOR_MAP_L2_PROMOTION_NONE);
        encode_tma_3d(
            L.tm_w2, w2_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32,
            40960ull, k_pad / 64ull, static_cast<uint64_t>(NE),
            40960ull * 4ull, (k_pad / 64ull) * 40960ull * 4ull,
            128u, w2_kblk, 1u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        encode_tma_3d(
            L.tm_s2, s2_t.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8,
            5120ull, k_pad / 32ull, static_cast<uint64_t>(NE),
            5120ull, (k_pad / 32ull) * 5120ull,
            64u, w2_kblk * 2u, 1u, CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }

    auto buf = torch::empty({static_cast<int64_t>(nly * sizeof(MegaV2LayerDesc))},
                            torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    cudaMemcpy(buf.data_ptr(), host.data(), nly * sizeof(MegaV2LayerDesc), cudaMemcpyHostToDevice);
    return buf;
}

template <int SHAPE_TP, int COMM_MODE, bool PROFILE>
static void launch_mega_v2_impl(const MegaV2LaunchParams& P, cudaStream_t st) {
    static bool attr_set = false;
    auto* k = mega_v2_proto_kernel<SHAPE_TP, COMM_MODE, PROFILE>;
    constexpr int smem_bytes = static_cast<int>(sizeof(MegaV2Smem));
    if (!attr_set) {
        cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(e));
        attr_set = true;
    }
    k<<<dim3(NCTA), dim3(THR), smem_bytes, st>>>(P);
}

void run_mega_v2(
    torch::Tensor ws_buf,
    torch::Tensor layers_buf,
    int num_layers,
    int shape_tp,
    int comm_mode,
    bool profile,
    torch::Tensor init_x4s,
    torch::Tensor init_pre,
    torch::Tensor positions,
    torch::Tensor out_x4s,
    torch::Tensor out_pre,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double route_scale,
    double swiglu_limit,
    int64_t stream_ptr
) {
    const int M = static_cast<int>(init_x4s.size(0));
    TORCH_CHECK(M >= 1 && M <= MAX_M, "M must be in 1..8");
    TORCH_CHECK(shape_tp == 4 || shape_tp == 8, "shape_tp must be 4 or 8");
    TORCH_CHECK(comm_mode == 0 || comm_mode == 1, "comm_mode must be 0 or 1");

    MegaV2LaunchParams P{};
    P.ws              = reinterpret_cast<const MegaV2Workspace*>(ws_buf.data_ptr());
    P.layers          = reinterpret_cast<const MegaV2LayerDesc*>(layers_buf.data_ptr());
    P.num_layers      = num_layers;
    P.M               = M;
    P.init_x4s        = reinterpret_cast<const uint16_t*>(init_x4s.data_ptr());
    P.init_pre        = reinterpret_cast<const float*>(init_pre.data_ptr());
    P.positions       = positions.data_ptr<int64_t>();
    P.out_x4s         = reinterpret_cast<uint16_t*>(out_x4s.data_ptr());
    P.out_pre         = reinterpret_cast<float*>(out_pre.data_ptr());
    P.rms_eps         = static_cast<float>(rms_eps);
    P.hc_eps          = static_cast<float>(hc_eps);
    P.norm_eps        = static_cast<float>(norm_eps);
    P.route_scale     = static_cast<float>(route_scale);
    P.swiglu_limit    = static_cast<float>(swiglu_limit);
    P.attn_scale_log2 = static_cast<float>((1.0 / std::sqrt(512.0)) * static_cast<double>(LOG2E));

    cudaStream_t st = (stream_ptr != 0)
        ? reinterpret_cast<cudaStream_t>(stream_ptr)
        : c10::cuda::getCurrentCUDAStream().stream();

    if (shape_tp == 4) {
        if (comm_mode == 0) {
            if (profile) launch_mega_v2_impl<4, 0, true>(P, st);
            else         launch_mega_v2_impl<4, 0, false>(P, st);
        } else {
            if (profile) launch_mega_v2_impl<4, 1, true>(P, st);
            else         launch_mega_v2_impl<4, 1, false>(P, st);
        }
    } else {
        if (comm_mode == 0) {
            if (profile) launch_mega_v2_impl<8, 0, true>(P, st);
            else         launch_mega_v2_impl<8, 0, false>(P, st);
        } else {
            if (profile) launch_mega_v2_impl<8, 1, true>(P, st);
            else         launch_mega_v2_impl<8, 1, false>(P, st);
        }
    }
}

void baseline_mhc_seam(
    c10::optional<torch::Tensor> x_in,
    torch::Tensor res_in,
    c10::optional<torch::Tensor> post_mix,
    c10::optional<torch::Tensor> comb_mix,
    c10::optional<torch::Tensor> pre_mix,
    c10::optional<torch::Tensor> norm_w,
    torch::Tensor res_out,
    c10::optional<torch::Tensor> x_norm_out,
    double norm_eps,
    int64_t stream_ptr
) {
    const int M = static_cast<int>(res_in.size(0));
    cudaStream_t st = (stream_ptr != 0)
        ? reinterpret_cast<cudaStream_t>(stream_ptr)
        : c10::cuda::getCurrentCUDAStream().stream();
    const bool fold = x_in.has_value();
    const bool do_norm = x_norm_out.has_value();
    auto* xp = fold ? reinterpret_cast<const uint16_t*>(x_in->data_ptr()) : nullptr;
    auto* qp = fold ? post_mix->data_ptr<float>() : nullptr;
    auto* cp = fold ? comb_mix->data_ptr<float>() : nullptr;
    auto* pp = do_norm ? pre_mix->data_ptr<float>() : nullptr;
    auto* np = do_norm ? reinterpret_cast<const uint16_t*>(norm_w->data_ptr()) : nullptr;
    auto* op = do_norm ? reinterpret_cast<uint16_t*>(x_norm_out->data_ptr()) : nullptr;
    auto* ri = reinterpret_cast<const uint16_t*>(res_in.data_ptr());
    auto* ro = reinterpret_cast<uint16_t*>(res_out.data_ptr());
    if (fold && do_norm) {
        baseline_mhc_seam_kernel<true, true><<<dim3(M), dim3(256), 0, st>>>(xp, ri, qp, cp, pp, np, ro, op, static_cast<float>(norm_eps));
    } else if (fold && !do_norm) {
        baseline_mhc_seam_kernel<true, false><<<dim3(M), dim3(256), 0, st>>>(xp, ri, qp, cp, pp, np, ro, op, static_cast<float>(norm_eps));
    } else {
        baseline_mhc_seam_kernel<false, true><<<dim3(M), dim3(256), 0, st>>>(xp, ri, qp, cp, pp, np, ro, op, static_cast<float>(norm_eps));
    }
}

} // namespace mega_v2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("SMEM_BYTES")       = static_cast<int64_t>(sizeof(mega_v2::MegaV2Smem));
    m.attr("ATTN_CNT_BYTES")   = static_cast<int64_t>(sizeof(mega_v2::AttnCounters));
    m.attr("FFN_CNT_BYTES")    = static_cast<int64_t>(sizeof(mega_v2::FfnCounters));
    m.attr("ROUTE_BYTES")      = static_cast<int64_t>(sizeof(mega_v2::CompactRoute));
    m.attr("NPROF")            = mega_v2::NPROF;
    m.def("pack_hc_fn_per_cta", &mega_v2::pack_hc_fn_per_cta);
    m.def("build_workspace",    &mega_v2::build_workspace);
    m.def("build_layers",       &mega_v2::build_layers);
    m.def("run_mega_v2",        &mega_v2::run_mega_v2);
    m.def("baseline_mhc_seam",  &mega_v2::baseline_mhc_seam);
}

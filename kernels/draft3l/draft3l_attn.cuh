// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 DeepSeek-V4.1 Hopper Optimization Contributors
//
// Stages 0..3 (V7: 0-Stack-Frame SMEM-Resident LP/ws/L + Fused MLA_Merge+iRoPE
// directly inside Stage 3A wo_a for M=1 S<=576 [0 attn_out round-trip, 0 extra barrier!]
// + 1-Float Atomic sq_sum + Stage-2 Overlapped hc_attn_fn + 100% Zero-Spill)
//
// Low-level SM90a idioms adapted from Sequester-AG/ds41h and BRRR (Apache-2.0).

#pragma once

#include "draft3l_common.cuh"

namespace draft3l {

// Helper: sq_sum offset in ws.sq_part (2 parity banks x 7 seams/launch [0..5 + epilogue 6] x MAX_M floats)
__device__ __forceinline__ int sq_sum_offset(uint32_t base_epoch, int seam_id) {
    return ((static_cast<int>(base_epoch & 1u) * 7) + seam_id) * MAX_M;
}

// ============================================================================
// Per-CTA Column-Sliced NVSwitch multimem.st Lamport AllReduce
//   Operates strictly on CTA c's owned [col0 .. col0 + ncols - 1] slice!
//   ZERO cross-CTA sync! Strictly ld.relaxed.sys + fence.acq_rel.sys!
// ============================================================================
template <int COMM_TP, bool USE_MAILBOX, int MAX_MT>
__device__ __forceinline__ void lamport_ar_slice(
    PersistentState<MAX_MT>& P,
    int M, int col0, int ncols
) {
    if constexpr (!USE_MAILBOX) {
        return;
    } else {
        const DraftWorkspace& ws = P.ws;
        const uint32_t gen = P.gen;
        const int tid = threadIdx.x;
        const int vecs_per_row = ncols >> 3;
        const int total_vecs = M * vecs_per_row;
        if (tid < total_vecs) {
            const int m = tid / vecs_per_row;
            const int v = tid - m * vecs_per_row;
            const int c8 = v * 8;

            uint4 out_v = sanitize_neg_zero_v4(*reinterpret_cast<const uint4*>(&P.y_buf[m][c8]));
            int64_t pub_slot = ((int64_t)(gen * COMM_TP + ws.rank) * ws.capacity_m + m) * HIDDEN + col0 + c8;
            stmc_bf16x8(ws.mailbox_multicast + static_cast<uint64_t>(pub_slot) * 2ull, out_v);

            uint4 rank_frags[COMM_TP];
            for (;;) {
                bool dirty = false;
                #pragma unroll
                for (int src = 0; src < COMM_TP; ++src) {
                    int64_t slot = ((int64_t)(gen * COMM_TP + src) * ws.capacity_m + m) * HIDDEN + col0 + c8;
                    uint4 frag = ld_rlx_sys_v4(ws.mailbox_local + slot);
                    dirty = dirty || frag_has_neg_zero(frag);
                    rank_frags[src] = frag;
                }
                if (!dirty) break;
            }
            asm volatile("fence.acq_rel.sys;\n" ::: "memory");

            #pragma unroll
            for (int src = 0; src < COMM_TP; ++src) {
                int64_t slot = ((int64_t)(gen * COMM_TP + src) * ws.capacity_m + m) * HIDDEN + col0 + c8;
                st_lamport_sentinel_v4(ws.mailbox_local + slot);
            }

            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int src = 0; src < COMM_TP; ++src) {
                float tmp[8];
                unpack_bf16x8(rank_frags[src], tmp);
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[e] += tmp[e];
            }
            *reinterpret_cast<uint4*>(&P.y_buf[m][c8]) = pack_bf16x8(acc);
        }
        if (tid == 0) {
            P.gen = (gen + 1u) % static_cast<uint32_t>(LAMPORT_GENS);
        }
        __syncthreads();
    }
}

// ============================================================================
// Stage 0 / Seam Helper: SMEM-Resident mHC Post-Mix + Collapse + 1-Float Atomic sq_sum
// ============================================================================
template <bool FOLD, int MAX_MT>
__device__ __noinline__ void seam_post_collapse_slice(
    PersistentState<MAX_MT>& P,
    int M, int c, int col0, int ncols,
    int sq_off, int cnt_sq_id,
    int li, bool reset_attn_sq, bool reset_moe_atomics
) {
    const DraftWorkspace& ws = P.ws;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs_per_row = ncols >> 3;
    const int total_vecs = M * vecs_per_row;

    if (reset_attn_sq && c == 0) {
        if (tid < MAX_M) {
            st_cg_f32(ws.q_sq + li * MAX_M + tid, 0.0f);
            st_cg_f32(ws.kv_sq + li * MAX_M + tid, 0.0f);
        }
        if (tid < 9) {
            st_rlx_gpu(ws.mla_arrived + (li * 9 + tid) * CNT_STRIDE, 0u);
        }
    }
    if (reset_moe_atomics) {
        if (c == 0 && tid == 0) {
            st_rlx_gpu(ws.w13_cursor + li * CNT_STRIDE, 0u);
            st_rlx_gpu(ws.w13_cursor + (4 + li) * CNT_STRIDE, 0u);
            if (li == NUM_DRAFT_LAYERS - 1) {
                st_rlx_gpu(ws.mla_arrived + 27 * CNT_STRIDE, 0u);
            }
        }
        constexpr int W13_ARR_SIZE = MAX_ROUTES * 18;
        int idx = c * 4 + tid;
        if (tid < 4 && idx < W13_ARR_SIZE) {
            st_rlx_gpu(ws.arrived_w13 + li * W13_ARR_SIZE + idx, 0u);
        }
        if (c < 36 && tid == 0) {
            st_rlx_gpu(ws.arrived_sh13 + li * 36 + c, 0u);
        }
    }

    float my_sq[MAX_MT];
    #pragma unroll
    for (int m = 0; m < MAX_MT; ++m) my_sq[m] = 0.0f;

    if (tid < total_vecs) {
        const int m  = tid / vecs_per_row;
        const int v  = tid - m * vecs_per_row;
        const int c8 = v * 8;

        float r_vals[HC][8];
        #pragma unroll
        for (int j = 0; j < HC; ++j) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&P.X[m][j][c8]), r_vals[j]);
        }

        if constexpr (FOLD) {
            float xs[8];
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&P.y_buf[m][c8]), xs);
            uint4 out_w[HC];
            #pragma unroll
            for (int j = 0; j < HC; ++j) {
                float q_j = P.post[m][j];
                float c0j = P.comb[m][0 * HC + j];
                float c1j = P.comb[m][1 * HC + j];
                float c2j = P.comb[m][2 * HC + j];
                float c3j = P.comb[m][3 * HC + j];
                float vals[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    vals[e] = fmaf(c3j, r_vals[3][e], fmaf(c2j, r_vals[2][e],
                              fmaf(c1j, r_vals[1][e], fmaf(c0j, r_vals[0][e], q_j * xs[e]))));
                }
                out_w[j] = pack_bf16x8(vals);
                *reinterpret_cast<uint4*>(&P.X[m][j][c8]) = out_w[j];
                st_cg_v4(ws.res_l2 + ((int64_t)m * HC + j) * HIDDEN + col0 + c8, out_w[j]);
            }
            #pragma unroll
            for (int j = 0; j < HC; ++j) unpack_bf16x8(out_w[j], r_vals[j]);
        } else {
            #pragma unroll
            for (int j = 0; j < HC; ++j) {
                uint4 xv = *reinterpret_cast<const uint4*>(&P.X[m][j][c8]);
                st_cg_v4(ws.res_l2 + ((int64_t)m * HC + j) * HIDDEN + col0 + c8, xv);
            }
        }

        float col_f[8];
        if constexpr (FOLD) {
            float p0 = P.pre[m][0], p1 = P.pre[m][1], p2 = P.pre[m][2], p3 = P.pre[m][3];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                col_f[e] = fmaf(p3, r_vals[3][e], fmaf(p2, r_vals[2][e],
                           fmaf(p1, r_vals[1][e], p0 * r_vals[0][e])));
            }
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) col_f[e] = r_vals[0][e];
        }
        uint4 col_w = pack_bf16x8(col_f);
        st_cg_v4(ws.collapsed + (int64_t)m * HIDDEN + col0 + c8, col_w);
        unpack_bf16x8(col_w, col_f);

        float sq8 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) sq8 = fmaf(col_f[e], col_f[e], sq8);
        if constexpr (MAX_MT == 1) {
            my_sq[0] = sq8;
        } else {
            #pragma unroll
            for (int mm = 0; mm < MAX_MT; ++mm) {
                if (mm == m) my_sq[mm] = sq8;
            }
        }
    }

    if constexpr (MAX_MT == 1) {
        if (warp == 0) {
            float s = warp_sum(my_sq[0]);
            if (lane == 0) atomicAdd(ws.sq_part + sq_off, s);
        }
    } else {
        if (warp < 2) {
            #pragma unroll
            for (int m = 0; m < MAX_MT; ++m) {
                if (m < M) {
                    float s = warp_sum(my_sq[m]);
                    if (lane == 0) P.warp_tmp[m * 2 + warp] = s;
                }
            }
        }
        __syncthreads();
        if (tid < M) {
            float tot = P.warp_tmp[tid * 2] + P.warp_tmp[tid * 2 + 1];
            atomicAdd(ws.sq_part + sq_off + tid, tot);
        }
    }
    signal_cnt(ws.cnt, cnt_sq_id, 1u);
}

// ============================================================================
// Helper: Load mHC mix coefficients via coalesced float4s (6 loads vs 24!)
// ============================================================================
template <int MAX_MT>
__device__ __forceinline__ void load_mhc_mix_f4(
    const float* __restrict__ post_p,
    const float* __restrict__ comb_p,
    const float* __restrict__ pre_p,
    PersistentState<MAX_MT>& P,
    int M
) {
    const int tid = threadIdx.x;
    if (tid < M * 6) {
        const int m = tid / 6;
        const int k = tid - m * 6;
        if (k == 0) {
            *reinterpret_cast<float4*>(&P.post[m][0]) = ld_cg_f4(post_p + m * 4);
        } else if (k < 5) {
            *reinterpret_cast<float4*>(&P.comb[m][(k - 1) * 4]) = ld_cg_f4(comb_p + m * 16 + (k - 1) * 4);
        } else {
            *reinterpret_cast<float4*>(&P.pre[m][0]) = ld_cg_f4(pre_p + m * 4);
        }
    }
    __syncthreads();
}

// ============================================================================
// Single-Sync RMSNorm ws.collapsed -> SMEM s_x[M][5120] (0 extra __syncthreads!)
// ============================================================================
template <int MAX_MT>
__device__ __forceinline__ void rmsnorm_after_wait(
    const DraftWorkspace& ws,
    const uint16_t* __restrict__ norm_w,
    uint16_t* __restrict__ s_x,
    int M, int sq_off, float norm_eps
) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    if constexpr (MAX_MT == 1) {
        float sq = (lane == 0) ? ld_cg_f32(ws.sq_part + sq_off) : 0.0f;
        sq = __shfl_sync(0xFFFFFFFFu, sq, 0);
        const float ir = rsqrtf(sq * (1.0f / static_cast<float>(HIDDEN)) + norm_eps);

        uint4 w0 = __ldg(reinterpret_cast<const uint4*>(norm_w + tid * 8));
        uint4 x0 = ld_cg_v4(ws.collapsed + tid * 8);
        uint4 w1, x1;
        if (tid < 128) {
            w1 = __ldg(reinterpret_cast<const uint4*>(norm_w + (tid + 512) * 8));
            x1 = ld_cg_v4(ws.collapsed + (tid + 512) * 8);
        }
        float wf[8], xf[8], yf[8];
        unpack_bf16x8(w0, wf); unpack_bf16x8(x0, xf);
        #pragma unroll
        for (int e = 0; e < 8; ++e) yf[e] = xf[e] * ir * wf[e];
        *reinterpret_cast<uint4*>(s_x + tid * 8) = pack_bf16x8(yf);
        if (tid < 128) {
            unpack_bf16x8(w1, wf); unpack_bf16x8(x1, xf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) yf[e] = xf[e] * ir * wf[e];
            *reinterpret_cast<uint4*>(s_x + (tid + 512) * 8) = pack_bf16x8(yf);
        }
    } else {
        float ir_lane = 0.0f;
        if (lane < M) {
            float sq = ld_cg_f32(ws.sq_part + sq_off + lane);
            ir_lane = rsqrtf(sq * (1.0f / static_cast<float>(HIDDEN)) + norm_eps);
        }
        for (int v = tid; v < 640; v += BLOCK_THREADS) {
            float wf[8];
            unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(norm_w + v * 8)), wf);
            #pragma unroll
            for (int m = 0; m < MAX_MT; ++m) {
                if (m < M) {
                    float ir = __shfl_sync(0xFFFFFFFFu, ir_lane, m);
                    float xf[8], yf[8];
                    unpack_bf16x8(ld_cg_v4(ws.collapsed + (int64_t)m * HIDDEN + v * 8), xf);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) yf[e] = xf[e] * ir * wf[e];
                    *reinterpret_cast<uint4*>(s_x + m * HIDDEN + v * 8) = pack_bf16x8(yf);
                }
            }
        }
    }
    __syncthreads();
}

// ============================================================================
// Off-Path mHC Projection (Unconditional preload -> 0 spills!)
// + Separate 1-CTA Exact 20-Step Sinkhorn
// ============================================================================
template <int MAX_MT>
__device__ __noinline__ void hc_fn_20cta(
    const PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    const float* __restrict__ hc_fn,
    int M, int slice_idx, int buf_id,
    int cnt_sq_id, int cnt_hc_id, uint32_t epoch,
    bool do_wait_sq
) {
    const DraftWorkspace& ws = P.ws;
    struct HcSmem {
        float s_r[MAX_MT][1024];
        float s_half[24][2][MAX_MT];
        float s_sq[BLOCK_WARPS][MAX_MT];
    };
    HcSmem& sm = *reinterpret_cast<HcSmem*>(smem_scratch);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = slice_idx * 256;
    constexpr int K_MIX = HC * HIDDEN;
    const int st_rel = lane >> 4;
    const int c4_a   = (lane & 15) * 4;

    const int hm0  = warp;
    const int mix0 = hm0 >> 1;
    const int st0  = (hm0 & 1) * 2 + st_rel;
    const float* w_ptr0 = hc_fn + (int64_t)mix0 * K_MIX + (int64_t)st0 * HIDDEN + col_base + c4_a;
    float4 pw0 = ld_w_f4(w_ptr0 +   0);
    float4 pw1 = ld_w_f4(w_ptr0 +  64);
    float4 pw2 = ld_w_f4(w_ptr0 + 128);
    float4 pw3 = ld_w_f4(w_ptr0 + 192);

    if (do_wait_sq) {
        wait_cnt(ws.cnt, cnt_sq_id, static_cast<uint32_t>(GRID_CTAS) * epoch);
    }

    float sq_m[MAX_MT];
    #pragma unroll
    for (int m = 0; m < MAX_MT; ++m) sq_m[m] = 0.0f;

    if (tid < 128) {
        const int st = tid >> 5;
        const int c8 = (tid & 31) << 3;
        #pragma unroll
        for (int m = 0; m < MAX_MT; ++m) {
            if (m < M) {
                float f[8];
                unpack_bf16x8(ld_cg_v4(ws.res_l2 + ((int64_t)m * HC + st) * HIDDEN + col_base + c8), f);
                float* dst = &sm.s_r[m][st * 256 + c8];
                *reinterpret_cast<float4*>(dst)     = make_float4(f[0], f[1], f[2], f[3]);
                *reinterpret_cast<float4*>(dst + 4) = make_float4(f[4], f[5], f[6], f[7]);
                sq_m[m] = fmaf(f[0], f[0], fmaf(f[1], f[1], fmaf(f[2], f[2], fmaf(f[3], f[3],
                          fmaf(f[4], f[4], fmaf(f[5], f[5], fmaf(f[6], f[6], f[7] * f[7])))))));
            }
        }
    }
    if (warp < 4) {
        #pragma unroll
        for (int m = 0; m < MAX_MT; ++m) {
            if (m < M) {
                float s = warp_sum(sq_m[m]);
                if (lane == 0) sm.s_sq[warp][m] = s;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        float tot_sq = sm.s_sq[0][tid] + sm.s_sq[1][tid] + sm.s_sq[2][tid] + sm.s_sq[3][tid];
        st_cg_f32(ws.mix_part + (((int64_t)buf_id * MAX_M + tid) * HC_STATS + HC_MIXES) * HC_SLICES + slice_idx, tot_sq);
    }

    auto dot_half = [&](int hm, float4 w0, float4 w1, float4 w2, float4 w3) {
        const int mix = hm >> 1;
        const int hf  = hm & 1;
        const int st  = hf * 2 + st_rel;
        #pragma unroll
        for (int m = 0; m < MAX_MT; ++m) {
            if (m < M) {
                const float* xr = &sm.s_r[m][st * 256 + c4_a];
                float4 x0 = *reinterpret_cast<const float4*>(xr +   0);
                float4 x1 = *reinterpret_cast<const float4*>(xr +  64);
                float4 x2 = *reinterpret_cast<const float4*>(xr + 128);
                float4 x3 = *reinterpret_cast<const float4*>(xr + 192);
                float d = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)))
                        + fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, w1.w * x1.w)))
                        + fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w2.z, x2.z, w2.w * x2.w)))
                        + fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, fmaf(w3.z, x3.z, w3.w * x3.w)));
                d = warp_sum(d);
                if (lane == 0) sm.s_half[mix][hf][m] = d;
            }
        }
    };

    const int hm1 = warp + BLOCK_WARPS;
    const int hm2 = warp + 2 * BLOCK_WARPS;
    const float* w_ptr1 = hc_fn + (int64_t)(hm1 >> 1) * K_MIX + (int64_t)((hm1 & 1) * 2 + st_rel) * HIDDEN + col_base + c4_a;
    const float* w_ptr2 = hc_fn + (int64_t)(hm2 >> 1) * K_MIX + (int64_t)((hm2 & 1) * 2 + st_rel) * HIDDEN + col_base + c4_a;
    float4 w1_0 = ld_w_f4(w_ptr1 + 0), w1_1 = ld_w_f4(w_ptr1 + 64), w1_2 = ld_w_f4(w_ptr1 + 128), w1_3 = ld_w_f4(w_ptr1 + 192);
    dot_half(hm0, pw0, pw1, pw2, pw3);
    float4 w2_0 = ld_w_f4(w_ptr2 + 0), w2_1 = ld_w_f4(w_ptr2 + 64), w2_2 = ld_w_f4(w_ptr2 + 128), w2_3 = ld_w_f4(w_ptr2 + 192);
    dot_half(hm1, w1_0, w1_1, w1_2, w1_3);
    dot_half(hm2, w2_0, w2_1, w2_2, w2_3);
    __syncthreads();

    for (int idx = tid; idx < M * HC_MIXES; idx += BLOCK_THREADS) {
        int m   = idx / HC_MIXES;
        int mix = idx - m * HC_MIXES;
        float val = sm.s_half[mix][0][m] + sm.s_half[mix][1][m];
        st_cg_f32(ws.mix_part + (((int64_t)buf_id * MAX_M + m) * HC_STATS + mix) * HC_SLICES + slice_idx, val);
    }
    signal_cnt(ws.cnt, cnt_hc_id, 1u);
}

__device__ __noinline__ void hc_sinkhorn_1cta(
    const DraftWorkspace& ws,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    float* __restrict__ pre_out,
    int M, int buf_id,
    int cnt_hc_id, int cnt_mix_id, uint32_t epoch,
    float rms_eps, float hc_eps
) {
    wait_cnt(ws.cnt, cnt_hc_id, static_cast<uint32_t>(HC_SLICES) * epoch);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp < M) {
        const int m = warp;
        const float* m_base = ws.mix_part + ((int64_t)buf_id * MAX_M + m) * HC_STATS * HC_SLICES;
        float stat = 0.0f;
        if (lane < HC_STATS) {
            const float* p = m_base + lane * HC_SLICES;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                float4 v = ld_cg_f4(p + k * 4);
                stat += (v.x + v.y) + (v.z + v.w);
            }
        }
        const float sq = __shfl_sync(0xFFFFFFFFu, stat, HC_MIXES);
        const float inv_rms = rsqrtf(sq * (1.0f / static_cast<float>(HC * HIDDEN)) + rms_eps);
        const float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
        const float b_val = (lane < 24) ? hc_base[lane] : 0.0f;

        if (lane < 4) {
            float pre_logit = fmaf(stat * inv_rms, sc0, b_val);
            st_cg_f32(pre_out + m * 4 + lane, hc_sigmoid_exact(pre_logit) + hc_eps);
        } else if (lane < 8) {
            float post_logit = fmaf(stat * inv_rms, sc1, b_val);
            st_cg_f32(post_out + m * 4 + (lane - 4), hc_sigmoid_exact(post_logit) * 2.0f);
        }

        const float comb_logit_src = fmaf(stat * inv_rms, sc2, b_val);
        const float vc = __shfl_sync(0xFFFFFFFFu, comb_logit_src, (lane & 15) + 8);
        if (lane < 16) {
            constexpr uint32_t HM = 0x0000FFFFu;
            float rmax = vc;
            rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 2));
            float val = expf(vc - rmax);
            float rs = val;
            rs += __shfl_xor_sync(HM, rs, 1);
            rs += __shfl_xor_sync(HM, rs, 2);
            val = __fdiv_rn(val, rs) + hc_eps;
            float cs = val;
            cs += __shfl_xor_sync(HM, cs, 4);
            cs += __shfl_xor_sync(HM, cs, 8);
            val = __fdiv_rn(val, cs + hc_eps);
            #pragma unroll
            for (int it = 1; it < 20; ++it) {
                rs = val;
                rs += __shfl_xor_sync(HM, rs, 1);
                rs += __shfl_xor_sync(HM, rs, 2);
                val = __fdiv_rn(val, rs + hc_eps);
                cs = val;
                cs += __shfl_xor_sync(HM, cs, 4);
                cs += __shfl_xor_sync(HM, cs, 8);
                val = __fdiv_rn(val, cs + hc_eps);
            }
            st_cg_f32(comb_out + m * 16 + lane, val);
        }
    }
    signal_cnt(ws.cnt, cnt_mix_id, 1u);
}

// ============================================================================
// Stage 1A: 112-CTA wqa_wkv || 20-CTA hc_attn_fn (132/132 SMs active! 0 spills!)
// ============================================================================
template <int MAX_MT>
__device__ __noinline__ void stage_wqa_wkv(
    const PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, uint32_t epoch
) {
    const int c = blockIdx.x;
    if (c >= 112) {
        hc_fn_20cta<MAX_MT>(P, smem_scratch, P.L.hc_attn_fn, P.lp.M, c - 112, 0, C_SQ_A, C_HCA, epoch, true);
        return;
    }

    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const uint32_t base_epoch  = P.base_epoch;
    const int M    = LP.M;
    const int tid  = threadIdx.x;
    const int wk   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    const int sq_off = sq_sum_offset(base_epoch, 2 * li);

    struct WqaSmem {
        alignas(16) uint16_t s_x[MAX_MT][HIDDEN];
        alignas(16) float    red[BLOCK_WARPS][MAX_MT][20];
    };
    WqaSmem& sm = *reinterpret_cast<WqaSmem*>(smem_scratch);

    const int tile = c;
    const uint8_t*  w_base = L.wqa_wkv_w + (int64_t)tile * 160 * 512 + lane * 16;
    const uint32_t* s_tile = L.wqa_wkv_s + (int64_t)(tile >> 1) * 160;

    uint4 pw0 = ld_w_v4(w_base + (int64_t)(wk)      * 512);
    uint4 pw1 = ld_w_v4(w_base + (int64_t)(wk + 16) * 512);
    uint4 pw2 = ld_w_v4(w_base + (int64_t)(wk + 32) * 512);
    uint4 pw3 = ld_w_v4(w_base + (int64_t)(wk + 48) * 512);
    uint32_t ps0 = ld_s_u32(s_tile + wk);
    uint32_t ps1 = ld_s_u32(s_tile + wk + 16);
    uint32_t ps2 = ld_s_u32(s_tile + wk + 32);
    uint32_t ps3 = ld_s_u32(s_tile + wk + 48);

    wait_cnt(ws.cnt, C_SQ_A, static_cast<uint32_t>(GRID_CTAS) * epoch);

    // Zero NEXT launch's parity bank of sq_sum safely (7 seams x MAX_M = 56 floats)
    if (li == 0 && c == 0 && tid < 56) {
        const int next_bank_off = static_cast<int>((base_epoch ^ 1u) & 1u) * 7 * MAX_M;
        st_cg_f32(ws.sq_part + next_bank_off + tid, 0.0f);
    }

    rmsnorm_after_wait<MAX_MT>(ws, L.attn_norm_w, &sm.s_x[0][0], M, sq_off, LP.norm_eps);
    if (li == 1) prof_mark(LP.prof_ns, 40);

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    auto mma_step = [&](uint4 wv, uint32_t sv, int kgi) {
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (MAX_MT == 1) {
            if (g == 0) xv = *reinterpret_cast<const uint4*>(&sm.s_x[0][kgi * 32 + q * 8]);
        } else {
            if (g < M) xv = *reinterpret_cast<const uint4*>(&sm.s_x[g][kgi * 32 + q * 8]);
        }
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_fp8_pairs(wv.x, sv, a0, a1); decode_fp8_pairs(wv.y, sv, a2, a3);
        decode_fp8_pairs(wv.z, sv, a4, a5); decode_fp8_pairs(wv.w, sv, a6, a7);
        mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, xv.x, xv.y);
        mma_m16n8k16_bf16(c0, c1, c2, c3, a4, a5, a6, a7, xv.z, xv.w);
    };
    mma_step(pw0, ps0, wk);       pw0 = ld_w_v4(w_base + (int64_t)(wk +  64) * 512); ps0 = ld_s_u32(s_tile + wk +  64);
    mma_step(pw1, ps1, wk +  16); pw1 = ld_w_v4(w_base + (int64_t)(wk +  80) * 512); ps1 = ld_s_u32(s_tile + wk +  80);
    mma_step(pw2, ps2, wk +  32); pw2 = ld_w_v4(w_base + (int64_t)(wk +  96) * 512); ps2 = ld_s_u32(s_tile + wk +  96);
    mma_step(pw3, ps3, wk +  48); pw3 = ld_w_v4(w_base + (int64_t)(wk + 112) * 512); ps3 = ld_s_u32(s_tile + wk + 112);
    mma_step(pw0, ps0, wk +  64); pw0 = ld_w_v4(w_base + (int64_t)(wk + 128) * 512); ps0 = ld_s_u32(s_tile + wk + 128);
    mma_step(pw1, ps1, wk +  80); pw1 = ld_w_v4(w_base + (int64_t)(wk + 144) * 512); ps1 = ld_s_u32(s_tile + wk + 144);
    mma_step(pw2, ps2, wk +  96); mma_step(pw3, ps3, wk + 112);
    mma_step(pw0, ps0, wk + 128); mma_step(pw1, ps1, wk + 144);

    if constexpr (MAX_MT == 1) {
        if (q == 0) { sm.red[wk][0][g] = c0; sm.red[wk][0][g + 8] = c2; }
    } else {
        int r0 = 2 * q;
        if (r0 < M)     { sm.red[wk][r0][g]     = c0; sm.red[wk][r0][g + 8]     = c2; }
        if (r0 + 1 < M) { sm.red[wk][r0 + 1][g] = c1; sm.red[wk][r0 + 1][g + 8] = c3; }
    }
    __syncthreads();

    const int n0 = tile * 16;
    if (tid < M * 2) {
        const int m  = tid >> 1;
        const int c8 = (tid & 1) << 3;
        float vals[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float s = sm.red[0][m][c8 + e];
            #pragma unroll
            for (int w = 1; w < BLOCK_WARPS; ++w) s += sm.red[w][m][c8 + e];
            vals[e] = s;
        }
        uint4 packed = pack_bf16x8(vals);
        st_cg_v4(ws.qr_kv + (int64_t)m * 1792 + n0 + c8, packed);
        unpack_bf16x8(packed, vals);
        float sq8 = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) sq8 = fmaf(vals[e], vals[e], sq8);
        if (tile < 80) atomicAdd(ws.q_sq + li * MAX_M + m, sq8);
        else           atomicAdd(ws.kv_sq + li * MAX_M + m, sq8);
    }
    signal_cnt(ws.cnt, (tile < 80) ? C_QA : C_KV, 1u);
}

// ============================================================================
// Stage 1B: 128-CTA Fused q_norm + wq_b + Q-RoPE || 3-CTA kv_norm + V4 KV Insert
// ============================================================================
template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ void stage_wqb_and_kv_insert(
    const PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, uint32_t epoch
) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const int M    = LP.M;
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;
    const int y_stride = LOCAL_HEADS * HEAD_DIM;

    if (c < 128) {
        struct WqbSmem {
            alignas(16) uint16_t s_qr[MAX_MT][Q_RANK];
            alignas(16) float    red[BLOCK_WARPS][MAX_MT][20];
        };
        WqbSmem& sm = *reinterpret_cast<WqbSmem*>(smem_scratch);

        if constexpr (SHAPE_TP == 8) {
            if (c == 0 && tid < 64) st_rlx_gpu(ws.arrived_woa + li * 64 + tid, 0u);
        }

        constexpr int SUB_SHIFT = (SHAPE_TP == 4) ? 2 : 3;
        constexpr int WK_MASK   = (SHAPE_TP == 4) ? 3 : 7;
        constexpr int WK_STEP   = (SHAPE_TP == 4) ? 4 : 8;
        const int sub_t = warp >> SUB_SHIFT;
        const int wk    = warp & WK_MASK;
        const int tile  = c * ((SHAPE_TP == 4) ? 4 : 2) + sub_t;
        const uint8_t*  w_base = L.wq_b_w + (int64_t)tile * 40 * 512 + lane * 16;
        const uint32_t* s_tile = L.wq_b_s + (int64_t)(tile >> 1) * 40;

        uint4 pw0 = ld_w_v4(w_base + (int64_t)(wk)              * 512);
        uint4 pw1 = ld_w_v4(w_base + (int64_t)(wk +     WK_STEP) * 512);
        uint4 pw2 = ld_w_v4(w_base + (int64_t)(wk + 2 * WK_STEP) * 512);
        uint4 pw3 = ld_w_v4(w_base + (int64_t)(wk + 3 * WK_STEP) * 512);
        uint4 pw4 = ld_w_v4(w_base + (int64_t)(wk + 4 * WK_STEP) * 512);
        uint32_t ps0 = ld_s_u32(s_tile + wk);
        uint32_t ps1 = ld_s_u32(s_tile + wk +     WK_STEP);
        uint32_t ps2 = ld_s_u32(s_tile + wk + 2 * WK_STEP);
        uint32_t ps3 = ld_s_u32(s_tile + wk + 3 * WK_STEP);
        uint32_t ps4 = ld_s_u32(s_tile + wk + 4 * WK_STEP);

        wait_cnt(ws.cnt, C_QA, 80u * epoch);

        if (tid < 160) {
            float ir_lane = 0.0f;
            if (lane < M) {
                ir_lane = rsqrtf(ld_cg_f32(ws.q_sq + li * MAX_M + lane) * (1.0f / 1280.0f) + LP.norm_eps);
            }
            float wf[8];
            unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(L.q_norm_w + tid * 8)), wf);
            #pragma unroll
            for (int m = 0; m < MAX_MT; ++m) {
                if (m < M) {
                    float ir = __shfl_sync(0xFFFFFFFFu, ir_lane, m);
                    float xf[8], yf[8];
                    unpack_bf16x8(ld_cg_v4(ws.qr_kv + (int64_t)m * 1792 + tid * 8), xf);
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) yf[e] = xf[e] * ir * wf[e];
                    *reinterpret_cast<uint4*>(&sm.s_qr[m][tid * 8]) = pack_bf16x8(yf);
                }
            }
        }
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        auto step = [&](uint4 wv, uint32_t sv, int kgi) {
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (MAX_MT == 1) {
                if (g == 0) xv = *reinterpret_cast<const uint4*>(&sm.s_qr[0][kgi * 32 + q * 8]);
            } else {
                if (g < M) xv = *reinterpret_cast<const uint4*>(&sm.s_qr[g][kgi * 32 + q * 8]);
            }
            uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
            decode_fp8_pairs(wv.x, sv, a0, a1); decode_fp8_pairs(wv.y, sv, a2, a3);
            decode_fp8_pairs(wv.z, sv, a4, a5); decode_fp8_pairs(wv.w, sv, a6, a7);
            mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, xv.x, xv.y);
            mma_m16n8k16_bf16(c0, c1, c2, c3, a4, a5, a6, a7, xv.z, xv.w);
        };

        if constexpr (SHAPE_TP == 4) {
            int k2 = 20 + wk;
            step(pw0, ps0, wk);      pw0 = ld_w_v4(w_base + (int64_t)(k2)      * 512); ps0 = ld_s_u32(s_tile + k2);
            step(pw1, ps1, wk + 4);  pw1 = ld_w_v4(w_base + (int64_t)(k2 +  4) * 512); ps1 = ld_s_u32(s_tile + k2 +  4);
            step(pw2, ps2, wk + 8);  pw2 = ld_w_v4(w_base + (int64_t)(k2 +  8) * 512); ps2 = ld_s_u32(s_tile + k2 +  8);
            step(pw3, ps3, wk + 12); pw3 = ld_w_v4(w_base + (int64_t)(k2 + 12) * 512); ps3 = ld_s_u32(s_tile + k2 + 12);
            step(pw4, ps4, wk + 16); pw4 = ld_w_v4(w_base + (int64_t)(k2 + 16) * 512); ps4 = ld_s_u32(s_tile + k2 + 16);
            step(pw0, ps0, k2);      step(pw1, ps1, k2 + 4);
            step(pw2, ps2, k2 + 8);  step(pw3, ps3, k2 + 12); step(pw4, ps4, k2 + 16);
        } else {
            step(pw0, ps0, wk);      step(pw1, ps1, wk + 8);
            step(pw2, ps2, wk + 16); step(pw3, ps3, wk + 24); step(pw4, ps4, wk + 32);
        }

        if constexpr (MAX_MT == 1) {
            if (q == 0) { sm.red[warp][0][g] = c0; sm.red[warp][0][g + 8] = c2; }
        } else {
            int r0 = 2 * q;
            if (r0 < M)     { sm.red[warp][r0][g]     = c0; sm.red[warp][r0][g + 8]     = c2; }
            if (r0 + 1 < M) { sm.red[warp][r0 + 1][g] = c1; sm.red[warp][r0 + 1][g + 8] = c3; }
        }
        __syncthreads();

        const int n0 = tile * 16;
        const int head_off = n0 & 511;
        const bool is_rope = (head_off >= 448);
        constexpr int GRP_THREADS = (SHAPE_TP == 4) ? 128 : 256;
        const int stid = tid & (GRP_THREADS - 1);
        if (stid < M * 8) {
            int m = stid >> 3;
            int col2 = (stid & 7) << 1;
            int w0_i = sub_t * WK_STEP;
            float s0_f = sm.red[w0_i][m][col2];
            float s1_f = sm.red[w0_i][m][col2 + 1];
            #pragma unroll
            for (int wi = 1; wi < WK_STEP; ++wi) {
                s0_f += sm.red[w0_i + wi][m][col2];
                s1_f += sm.red[w0_i + wi][m][col2 + 1];
            }
            if (is_rope) {
                uint32_t bp = pack_bf16x2(s0_f, s1_f);
                float bf0 = bf16_lo(bp), bf1 = bf16_hi(bp);
                int64_t pos = LP.positions[m];
                int pair_idx = ((head_off - 448) + col2) >> 1;
                const float* cs_row = L.cos_sin + pos * L.cos_sin_stride;
                float cc = cs_row[pair_idx], ss = cs_row[32 + pair_idx];
                s0_f = bf0 * cc - bf1 * ss;
                s1_f = bf0 * ss + bf1 * cc;
            }
            st_cg_u32(ws.q + (int64_t)m * y_stride + n0 + col2, pack_bf16x2(s0_f, s1_f));
        }
        signal_cnt(ws.cnt, C_QB, 1u);
    } else if (c < 131) {
        wait_cnt(ws.cnt, C_KV, 32u * epoch);
        const int64_t* smap = LP.swa_slot_map[li];
        for (int row = c - 128; row < M; row += 3) {
            const float inv_rms = rsqrtf(ld_cg_f32(ws.kv_sq + li * MAX_M + row) * (1.0f / 512.0f) + LP.norm_eps);
            if (tid < 64) {
                float xf[8], wf[8], yf[8];
                unpack_bf16x8(ld_cg_v4(ws.qr_kv + (int64_t)row * 1792 + 1280 + tid * 8), xf);
                unpack_bf16x8(ld_w_v4(L.kv_norm_w + tid * 8), wf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
                uint4 kv_bf16 = pack_bf16x8(yf);
                unpack_bf16x8(kv_bf16, yf);

                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

                int64_t slot = smap[row];
                if (slot >= 0) {
                    int64_t blk_id  = slot / L.swa_block_size;
                    int64_t blk_off = slot - blk_id * L.swa_block_size;
                    uint8_t* page    = L.swa_kv_cache + blk_id * L.swa_block_bytes;
                    uint8_t* val_dst = page + blk_off * V4_DATA_BYTES;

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
                        uint2 packed;
                        packed.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
                        packed.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
                        st_cg_v2(val_dst + tid * 8, packed);

                        if ((tid & 7) == 0) {
                            uint8_t* sc_dst = page + (int64_t)L.swa_block_size * V4_DATA_BYTES + blk_off * V4_SCALE_BYTES;
                            sc_dst[tid >> 3] = static_cast<uint8_t>(exp_u);
                            if (tid == 0) sc_dst[7] = 0;
                        }
                    } else {
                        int64_t pos = LP.positions[row];
                        int pair0 = (tid - 56) * 4;
                        const float* cs_row = L.cos_sin + pos * L.cos_sin_stride;
                        float4 cv = *reinterpret_cast<const float4*>(cs_row + pair0);
                        float4 sv = *reinterpret_cast<const float4*>(cs_row + 32 + pair0);
                        float cc[4] = {cv.x, cv.y, cv.z, cv.w};
                        float ss[4] = {sv.x, sv.y, sv.z, sv.w};
                        float rf[8];
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            float a = yf[2 * p], b = yf[2 * p + 1];
                            rf[2 * p]     = a * cc[p] - b * ss[p];
                            rf[2 * p + 1] = a * ss[p] + b * cc[p];
                        }
                        st_cg_v4(val_dst + NOPE_DIM + (tid - 56) * 16, pack_bf16x8(rf));
                    }
                }
            }
        }
        signal_cnt(ws.cnt, C_INS, 1u);
    } else {
        // CTA 131 (idle in Stage 1B) runs Attn Sinkhorn -> C_MIXA ready ~15 us before wo_b!
        hc_sinkhorn_1cta(
            ws, L.hc_attn_scale, L.hc_attn_base, ws.post_a, ws.comb_a, ws.pre_a,
            M, 0, C_HCA, C_MIXA, epoch, LP.rms_eps, LP.hc_eps
        );
        if (li == 1) prof_mark_cta(LP.prof_ns, 131, 41);
    }
}

// ============================================================================
// Stage 2: Swizzled ldmatrix SWA Sparse MLA (0 spills!)
//          || Overlapped hc_attn_fn + Attn Sinkhorn (CTAs 112..131, 0 spills!)
//   At M=1 & splits in [2..18] (S<=576): SKIPS stage_swa_mla_merge completely
//   and fuses Merge + inverse-RoPE directly into Stage 3A wo_a!
// ============================================================================
__device__ __forceinline__ int mla_swz(int row, int col) {
    return row * HEAD_DIM + ((((col >> 3) ^ (row & 7))) << 3) + (col & 7);
}

template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ void stage_swa_mla_part_k16(
    const PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, int splits, uint32_t epoch
) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    constexpr int H_MMA = 16;
    constexpr int KEYS  = 16;
    constexpr int PS    = 24;

    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tq   = lane & 3;

    struct Mla16Smem {
        alignas(128) uint16_t sQ[H_MMA * HEAD_DIM];
        alignas(128) uint16_t sK[KEYS * HEAD_DIM];
        alignas(16)  float    sRed[16][H_MMA][KEYS + 4];
        alignas(16)  uint16_t sP[H_MMA * PS];
        alignas(16)  longlong2 sOff[KEYS];
        float row_max[H_MMA];
        float row_sum[H_MMA];
    };
    Mla16Smem& sm = *reinterpret_cast<Mla16Smem*>(smem_scratch);

    wait_cnt2(ws.cnt, C_QB, 128u * epoch, C_INS, 3u * epoch);
    if (li == 1) prof_mark(LP.prof_ns, 42);

    const int row = c / splits;
    const int sp  = c - row * splits;

    const uint16_t* q_row = ws.q + (int64_t)row * LOCAL_HEADS * HEAD_DIM;
    #pragma unroll
    for (int i = tid; i < H_MMA * (HEAD_DIM / 8); i += BLOCK_THREADS) {
        const int h = i >> 6;
        const int col = (i & 63) << 3;
        uint4 qv = (h < LOCAL_HEADS) ? ld_cg_v4(q_row + (int64_t)h * HEAD_DIM + col) : make_uint4(0u, 0u, 0u, 0u);
        st_shared16(sm.sQ + mla_swz(h, col), qv);
    }
    if (tid < KEYS) {
        const int32_t* swa_idx_row = LP.swa_indices[li] + (int64_t)row * LP.swa_stride[li];
        const int swa_len = LP.swa_lens[li][row];
        const int j = sp * KEYS + tid;
        long long doff = -1, soff = 0;
        if (j < swa_len) {
            int slot = swa_idx_row[j];
            if (slot >= 0) {
                int pg = slot / L.swa_block_size;
                int ps = slot - pg * L.swa_block_size;
                long long base = static_cast<long long>(pg) * L.swa_block_bytes;
                doff = base + static_cast<long long>(ps) * V4_DATA_BYTES;
                soff = base + static_cast<long long>(L.swa_block_size) * V4_DATA_BYTES + ps * V4_SCALE_BYTES;
            }
        }
        sm.sOff[tid] = make_longlong2(doff, soff);
    }
    __syncthreads();

    uint4 raw = make_uint4(0u, 0u, 0u, 0u), rope = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sexp = 0u;
    const longlong2 off = sm.sOff[warp];
    if (off.x >= 0) {
        const uint8_t* rec = L.swa_kv_cache + off.x;
        raw = ld_kv_v4(rec + 16 * lane);
        if (lane < 4) rope = ld_kv_v4(rec + 512 + 16 * lane);
        if (lane < 28) sexp = *(L.swa_kv_cache + off.y + (lane >> 2));
    }
    uint32_t qa[2][4];
    ldsm_x4(qa[0], sm.sQ + mla_swz(lane & 15, warp * 32 + (lane >> 4) * 8));
    ldsm_x4(qa[1], sm.sQ + mla_swz(lane & 15, warp * 32 + 16 + (lane >> 4) * 8));

    if (lane < 28) {
        uint4 lo, hi;
        dequant_v4_16(raw, sexp, lo, hi);
        st_shared16(sm.sK + mla_swz(warp, 16 * lane), lo);
        st_shared16(sm.sK + mla_swz(warp, 16 * lane + 8), hi);
    } else {
        st_shared16(sm.sK + mla_swz(warp, NOPE_DIM + 8 * (lane - 28)), raw);
    }
    if (lane < 4) {
        st_shared16(sm.sK + mla_swz(warp, NOPE_DIM + 32 + 8 * lane), rope);
    }
    __syncthreads();

    float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t kb0[4], kb1[4];
    ldsm_x4(kb0, sm.sK + mla_swz(lane & 7,       warp * 32 + (lane >> 3) * 8));
    ldsm_x4(kb1, sm.sK + mla_swz(8 + (lane & 7), warp * 32 + (lane >> 3) * 8));
    mma_m16n8k16_bf16(s0[0], s0[1], s0[2], s0[3], qa[0][0], qa[0][1], qa[0][2], qa[0][3], kb0[0], kb0[1]);
    mma_m16n8k16_bf16(s0[0], s0[1], s0[2], s0[3], qa[1][0], qa[1][1], qa[1][2], qa[1][3], kb0[2], kb0[3]);
    mma_m16n8k16_bf16(s1[0], s1[1], s1[2], s1[3], qa[0][0], qa[0][1], qa[0][2], qa[0][3], kb1[0], kb1[1]);
    mma_m16n8k16_bf16(s1[0], s1[1], s1[2], s1[3], qa[1][0], qa[1][1], qa[1][2], qa[1][3], kb1[2], kb1[3]);
    *reinterpret_cast<float2*>(&sm.sRed[warp][g][2 * tq])         = make_float2(s0[0], s0[1]);
    *reinterpret_cast<float2*>(&sm.sRed[warp][g + 8][2 * tq])     = make_float2(s0[2], s0[3]);
    *reinterpret_cast<float2*>(&sm.sRed[warp][g][8 + 2 * tq])     = make_float2(s1[0], s1[1]);
    *reinterpret_cast<float2*>(&sm.sRed[warp][g + 8][8 + 2 * tq]) = make_float2(s1[2], s1[3]);
    __syncthreads();

    {
        const int h = warp;
        float sc = -INFINITY;
        if (lane < KEYS) {
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) acc += sm.sRed[w][h][lane];
            sc = (sm.sOff[lane].x >= 0) ? (acc * SCALE_LOG2) : -INFINITY;
        }
        float top = sc;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
        float base = (top == -INFINITY) ? 0.0f : top;
        float p = (sc == -INFINITY) ? 0.0f : exp2f(sc - base);
        if (lane < KEYS) sm.sP[h * PS + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
        float sum_p = p;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum_p += __shfl_xor_sync(0xFFFFFFFFu, sum_p, o);
        if (lane == 0) {
            sm.row_max[h] = top;
            sm.row_sum[h] = sum_p;
        }
    }
    __syncthreads();

    uint32_t pa[4];
    ldsm_x4(pa, sm.sP + (lane & 15) * PS + (lane >> 4) * 8);
    const int64_t item = ((int64_t)row * splits + sp) * LOCAL_HEADS;
    const int64_t pos  = LP.positions[row];
    const float* cs    = L.cos_sin + pos * L.cos_sin_stride;

    #pragma unroll
    for (int nt = 0; nt < 4; nt += 2) {
        float o0[4] = {0.f, 0.f, 0.f, 0.f};
        float o1[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t vb[4];
        ldsm_x4_t(vb, sm.sK + mla_swz((lane & 7) + ((lane >> 3) & 1) * 8,
                                      warp * 32 + nt * 8 + (lane >> 4) * 8));
        mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
        mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);

        int d0 = warp * 32 + nt * 8 + 2 * tq;
        int d1 = d0 + 8;
        if (splits == 1) {
            auto finish_pair = [&](int h, int dd, float a0, float a1) {
                if (h >= LOCAL_HEADS) return;
                float top = sm.row_max[h];
                float sink2 = L.attn_sink[h] * LOG2E;
                float mt = fmaxf(sink2, top);
                float w_k = (top == -INFINITY) ? 0.0f : exp2f(top - mt);
                float den = exp2f(sink2 - mt) + w_k * sm.row_sum[h];
                bool valid = (top != -INFINITY && den > 0.0f && mt < INFINITY);
                float e = valid ? round_bf16_f32(__fdiv_rn(w_k * a0, den)) : 0.0f;
                float o = valid ? round_bf16_f32(__fdiv_rn(w_k * a1, den)) : 0.0f;
                if (dd >= NOPE_DIM) {
                    int pair_idx = (dd - NOPE_DIM) >> 1;
                    float cc = cs[pair_idx], ss = cs[32 + pair_idx];
                    float re = e * cc + o * ss;
                    o = o * cc - e * ss;
                    e = re;
                }
                st_cg_u32(ws.attn_out + ((int64_t)row * LOCAL_HEADS + h) * HEAD_DIM + dd, pack_bf16x2(e, o));
            };
            finish_pair(g, d0, o0[0], o0[1]); finish_pair(g + 8, d0, o0[2], o0[3]);
            finish_pair(g, d1, o1[0], o1[1]); finish_pair(g + 8, d1, o1[2], o1[3]);
        } else {
            if (g < LOCAL_HEADS) {
                st_cg_f2(ws.mla_part + (item + g) * HEAD_DIM + d0, make_float2(o0[0], o0[1]));
                st_cg_f2(ws.mla_part + (item + g) * HEAD_DIM + d1, make_float2(o1[0], o1[1]));
            }
            if (g + 8 < LOCAL_HEADS) {
                st_cg_f2(ws.mla_part + (item + g + 8) * HEAD_DIM + d0, make_float2(o0[2], o0[3]));
                st_cg_f2(ws.mla_part + (item + g + 8) * HEAD_DIM + d1, make_float2(o1[2], o1[3]));
            }
        }
    }
    if (splits == 1) {
        signal_cnt(ws.mla_arrived, li * 9 + 8, 1u);
    } else {
        if (tid < LOCAL_HEADS) {
            st_cg_f2(ws.mla_stats + (item + tid) * 2, make_float2(sm.row_max[tid], sm.row_sum[tid]));
        }
        signal_cnt(ws.mla_arrived, li * 9 + row, 1u);
    }
    if (li == 1) prof_mark(LP.prof_ns, 43);
}

template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ void stage_swa_mla_part_k32(
    const PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, int splits, uint32_t epoch
) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    constexpr int H_MMA = 16;
    constexpr int KEYS  = 32;
    constexpr int PS    = KEYS + 8;

    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tq   = lane & 3;

    struct MlaSmem {
        alignas(128) uint16_t sQ[H_MMA * HEAD_DIM];
        alignas(128) uint16_t sK[KEYS * HEAD_DIM];
        alignas(16)  float    sRed[8][H_MMA][KEYS + 4];
        alignas(16)  uint16_t sP[H_MMA * PS];
        alignas(16)  longlong2 sOff[KEYS];
        float row_max[H_MMA];
        float row_sum[H_MMA];
        float rescale[H_MMA];
    };
    MlaSmem& sm = *reinterpret_cast<MlaSmem*>(smem_scratch);

    wait_cnt2(ws.cnt, C_QB, 128u * epoch, C_INS, 3u * epoch);
    if (li == 1) prof_mark(LP.prof_ns, 42);

    const int row = c / splits;
    const int sp  = c - row * splits;

    const uint16_t* q_row = ws.q + (int64_t)row * LOCAL_HEADS * HEAD_DIM;
    #pragma unroll
    for (int i = tid; i < H_MMA * (HEAD_DIM / 8); i += BLOCK_THREADS) {
        const int h = i >> 6;
        const int col = (i & 63) << 3;
        uint4 qv = (h < LOCAL_HEADS) ? ld_cg_v4(q_row + (int64_t)h * HEAD_DIM + col) : make_uint4(0u, 0u, 0u, 0u);
        st_shared16(sm.sQ + mla_swz(h, col), qv);
    }
    if (tid < H_MMA) {
        sm.row_max[tid] = -INFINITY;
        sm.row_sum[tid] = 0.0f;
        sm.rescale[tid] = 0.0f;
    }
    __syncthreads();

    const int32_t* swa_idx_row = LP.swa_indices[li] + (int64_t)row * LP.swa_stride[li];
    const int swa_len = LP.swa_lens[li][row];
    const int total_chunks = (swa_len + KEYS - 1) / KEYS;
    const int chunks_per_sp = (total_chunks + splits - 1) / splits;
    const int chunk_begin = sp * chunks_per_sp;
    const int chunk_end = min(chunk_begin + chunks_per_sp, total_chunks);

    const int dg = warp & 7;
    const int kh = warp >> 3;
    uint32_t qa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        ldsm_x4(qa[ks], sm.sQ + mla_swz(lane & 15, dg * 64 + ks * 16 + (lane >> 4) * 8));
    }

    float acc_O[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc_O[nt][0] = 0.0f; acc_O[nt][1] = 0.0f; acc_O[nt][2] = 0.0f; acc_O[nt][3] = 0.0f;
    }

    for (int chunk = chunk_begin; chunk < chunk_end; ++chunk) {
        if (tid < KEYS) {
            const int j = chunk * KEYS + tid;
            long long doff = -1, soff = 0;
            if (j < swa_len) {
                int slot = swa_idx_row[j];
                if (slot >= 0) {
                    int pg = slot / L.swa_block_size;
                    int ps = slot - pg * L.swa_block_size;
                    long long base = static_cast<long long>(pg) * L.swa_block_bytes;
                    doff = base + static_cast<long long>(ps) * V4_DATA_BYTES;
                    soff = base + static_cast<long long>(L.swa_block_size) * V4_DATA_BYTES + ps * V4_SCALE_BYTES;
                }
            }
            sm.sOff[tid] = make_longlong2(doff, soff);
        }
        __syncthreads();

        uint4 raw[2], rope[2];
        uint32_t sexp[2];
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k = ki * BLOCK_WARPS + warp;
            raw[ki]  = make_uint4(0u, 0u, 0u, 0u);
            rope[ki] = make_uint4(0u, 0u, 0u, 0u);
            sexp[ki] = 0u;
            const longlong2 off = sm.sOff[k];
            if (off.x >= 0) {
                const uint8_t* rec = L.swa_kv_cache + off.x;
                raw[ki] = ld_kv_v4(rec + 16 * lane);
                if (lane < 4) rope[ki] = ld_kv_v4(rec + 512 + 16 * lane);
                if (lane < 28) sexp[ki] = *(L.swa_kv_cache + off.y + (lane >> 2));
            }
        }
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {
            const int k = ki * BLOCK_WARPS + warp;
            if (lane < 28) {
                uint4 lo, hi;
                dequant_v4_16(raw[ki], sexp[ki], lo, hi);
                st_shared16(sm.sK + mla_swz(k, 16 * lane), lo);
                st_shared16(sm.sK + mla_swz(k, 16 * lane + 8), hi);
            } else {
                st_shared16(sm.sK + mla_swz(k, NOPE_DIM + 8 * (lane - 28)), raw[ki]);
            }
            if (lane < 4) {
                st_shared16(sm.sK + mla_swz(k, NOPE_DIM + 32 + 8 * lane), rope[ki]);
            }
        }
        __syncthreads();

        float s0[4] = {0.f, 0.f, 0.f, 0.f};
        float s1[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            uint32_t kb0[4], kb1[4];
            ldsm_x4(kb0, sm.sK + mla_swz(kh * 16 + (lane & 7),      dg * 64 + kp * 32 + (lane >> 3) * 8));
            ldsm_x4(kb1, sm.sK + mla_swz(kh * 16 + 8 + (lane & 7),  dg * 64 + kp * 32 + (lane >> 3) * 8));
            mma_m16n8k16_bf16(s0[0], s0[1], s0[2], s0[3], qa[2*kp][0],   qa[2*kp][1],   qa[2*kp][2],   qa[2*kp][3],   kb0[0], kb0[1]);
            mma_m16n8k16_bf16(s0[0], s0[1], s0[2], s0[3], qa[2*kp+1][0], qa[2*kp+1][1], qa[2*kp+1][2], qa[2*kp+1][3], kb0[2], kb0[3]);
            mma_m16n8k16_bf16(s1[0], s1[1], s1[2], s1[3], qa[2*kp][0],   qa[2*kp][1],   qa[2*kp][2],   qa[2*kp][3],   kb1[0], kb1[1]);
            mma_m16n8k16_bf16(s1[0], s1[1], s1[2], s1[3], qa[2*kp+1][0], qa[2*kp+1][1], qa[2*kp+1][2], qa[2*kp+1][3], kb1[2], kb1[3]);
        }
        *reinterpret_cast<float2*>(&sm.sRed[dg][g][kh * 16 + 2 * tq])         = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(&sm.sRed[dg][g + 8][kh * 16 + 2 * tq])     = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(&sm.sRed[dg][g][kh * 16 + 8 + 2 * tq])     = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(&sm.sRed[dg][g + 8][kh * 16 + 8 + 2 * tq]) = make_float2(s1[2], s1[3]);
        __syncthreads();

        {
            const int h = warp;
            float acc = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += sm.sRed[w][h][lane];
            float sc = (sm.sOff[lane].x >= 0) ? (acc * SCALE_LOG2) : -INFINITY;
            float top = sc;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
            }
            float prev = sm.row_max[h];
            float cur  = fmaxf(prev, top);
            float base = (cur == -INFINITY) ? 0.0f : cur;
            float p    = (sc == -INFINITY) ? 0.0f : exp2f(sc - base);
            sm.sP[h * PS + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(p));
            float sum_p = warp_sum(p);
            float resc  = (prev == -INFINITY) ? 0.0f : exp2f(prev - base);
            if (lane == 0) {
                sm.row_max[h] = cur;
                sm.row_sum[h] = sm.row_sum[h] * resc + sum_p;
                sm.rescale[h] = resc;
            }
        }
        __syncthreads();

        const float rg0 = sm.rescale[g];
        const float rg8 = sm.rescale[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc_O[nt][0] *= rg0; acc_O[nt][1] *= rg0;
            acc_O[nt][2] *= rg8; acc_O[nt][3] *= rg8;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t pa[4];
            ldsm_x4(pa, sm.sP + (lane & 15) * PS + ks * 16 + (lane >> 4) * 8);
            #pragma unroll
            for (int nt = 0; nt < 4; nt += 2) {
                uint32_t vb[4];
                ldsm_x4_t(vb, sm.sK + mla_swz(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                              warp * 32 + nt * 8 + (lane >> 4) * 8));
                mma_m16n8k16_bf16(acc_O[nt][0],   acc_O[nt][1],   acc_O[nt][2],   acc_O[nt][3],
                                  pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
                mma_m16n8k16_bf16(acc_O[nt+1][0], acc_O[nt+1][1], acc_O[nt+1][2], acc_O[nt+1][3],
                                  pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    if (splits == 1) {
        const int64_t pos = LP.positions[row];
        const float* cs = L.cos_sin + pos * L.cos_sin_stride;
        auto finish_pair = [&](int h, int d0, float a0, float a1) {
            if (h >= LOCAL_HEADS) return;
            float top = sm.row_max[h];
            float sink2 = L.attn_sink[h] * LOG2E;
            float mt = fmaxf(sink2, top);
            float w_k = (top == -INFINITY) ? 0.0f : exp2f(top - mt);
            float den = exp2f(sink2 - mt) + w_k * sm.row_sum[h];
            bool valid = (top != -INFINITY && den > 0.0f && mt < INFINITY);
            float e = valid ? round_bf16_f32(__fdiv_rn(w_k * a0, den)) : 0.0f;
            float o = valid ? round_bf16_f32(__fdiv_rn(w_k * a1, den)) : 0.0f;
            if (d0 >= NOPE_DIM) {
                int pair_idx = (d0 - NOPE_DIM) >> 1;
                float cc = cs[pair_idx], ss = cs[32 + pair_idx];
                float re = e * cc + o * ss;
                o = o * cc - e * ss;
                e = re;
            }
            st_cg_u32(ws.attn_out + ((int64_t)row * LOCAL_HEADS + h) * HEAD_DIM + d0, pack_bf16x2(e, o));
        };
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int d0 = warp * 32 + nt * 8 + 2 * tq;
            finish_pair(g,     d0, acc_O[nt][0], acc_O[nt][1]);
            finish_pair(g + 8, d0, acc_O[nt][2], acc_O[nt][3]);
        }
        signal_cnt(ws.mla_arrived, li * 9 + 8, 1u);
    } else {
        const int64_t item = ((int64_t)row * splits + sp) * LOCAL_HEADS;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int d0 = warp * 32 + nt * 8 + 2 * tq;
            if (g < LOCAL_HEADS) {
                st_cg_f2(ws.mla_part + (item + g) * HEAD_DIM + d0, make_float2(acc_O[nt][0], acc_O[nt][1]));
            }
            if (g + 8 < LOCAL_HEADS) {
                st_cg_f2(ws.mla_part + (item + g + 8) * HEAD_DIM + d0, make_float2(acc_O[nt][2], acc_O[nt][3]));
            }
        }
        if (tid < LOCAL_HEADS) {
            st_cg_f2(ws.mla_stats + (item + tid) * 2, make_float2(sm.row_max[tid], sm.row_sum[tid]));
        }
        signal_cnt(ws.mla_arrived, li * 9 + row, 1u);
    }
    if (li == 1) prof_mark(LP.prof_ns, 43);
}

// Separate Parallel Merge (used only for M > 1 or S > 576 [splits > 18])
template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ void stage_swa_mla_merge(
    const PersistentState<MAX_MT>& P,
    int li, int splits, int merge_slices, int merge_idx
) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int row = merge_idx / merge_slices;
    const int sl  = merge_idx - row * merge_slices;

    wait_cnt(ws.mla_arrived, li * 9 + row, static_cast<uint32_t>(splits));

    const int h = warp;
    if (h < LOCAL_HEADS) {
        const int64_t base_item = (int64_t)row * splits * LOCAL_HEADS + h;
        const int64_t st_stride = (int64_t)LOCAL_HEADS * 2;
        const int64_t pt_stride = (int64_t)LOCAL_HEADS * HEAD_DIM;

        float st_max = -INFINITY;
        float st_sum = 0.0f;
        if (lane < splits) {
            float2 st = ld_cg_f2(ws.mla_stats + base_item * 2 + (int64_t)lane * st_stride);
            st_max = st.x;
            st_sum = st.y;
        }
        float top_k = st_max;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            top_k = fmaxf(top_k, __shfl_xor_sync(0xFFFFFFFFu, top_k, off));
        }
        const float sink2 = L.attn_sink[h] * LOG2E;
        const float mt = fmaxf(sink2, top_k);
        const float w_lane = (lane < splits && st_max != -INFINITY) ? exp2f(st_max - mt) : 0.0f;
        const float den = exp2f(sink2 - mt) + warp_sum(w_lane * st_sum);
        const bool valid = (top_k != -INFINITY && den > 0.0f && mt < INFINITY);

        const int s_lane = lane >> 2;
        const int q4     = lane & 3;
        const int n_chunks16 = 32 / merge_slices;
        const int64_t pos = LP.positions[row];
        const float* cs   = L.cos_sin + pos * L.cos_sin_stride;

        for (int ch = 0; ch < n_chunks16; ++ch) {
            const int d_base = (sl * n_chunks16 + ch) * 16;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            if (top_k != -INFINITY) {
                for (int sb = 0; sb < splits; sb += 8) {
                    int s = sb + s_lane;
                    float ws_f = __shfl_sync(0xFFFFFFFFu, w_lane, s & 31);
                    if (s < splits && ws_f != 0.0f) {
                        float4 pv = ld_cg_f4(ws.mla_part + base_item * HEAD_DIM
                                             + (int64_t)s * pt_stride + d_base + q4 * 4);
                        a0 = fmaf(ws_f, pv.x, a0);
                        a1 = fmaf(ws_f, pv.y, a1);
                        a2 = fmaf(ws_f, pv.z, a2);
                        a3 = fmaf(ws_f, pv.w, a3);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
                a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
                a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
                a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
            }
            if (lane < 4) {
                float e0 = valid ? round_bf16_f32(__fdiv_rn(a0, den)) : 0.0f;
                float o0 = valid ? round_bf16_f32(__fdiv_rn(a1, den)) : 0.0f;
                float e1 = valid ? round_bf16_f32(__fdiv_rn(a2, den)) : 0.0f;
                float o1 = valid ? round_bf16_f32(__fdiv_rn(a3, den)) : 0.0f;
                if (d_base >= NOPE_DIM) {
                    int p0 = (d_base + lane * 4 - NOPE_DIM) >> 1;
                    float c0 = cs[p0],     s0 = cs[32 + p0];
                    float c1 = cs[p0 + 1], s1 = cs[32 + p0 + 1];
                    float re0 = e0 * c0 + o0 * s0; o0 = o0 * c0 - e0 * s0; e0 = re0;
                    float re1 = e1 * c1 + o1 * s1; o1 = o1 * c1 - e1 * s1; e1 = re1;
                }
                st_cg_v2(ws.attn_out + ((int64_t)row * LOCAL_HEADS + h) * HEAD_DIM + d_base + lane * 4,
                         make_uint2(pack_bf16x2(e0, o0), pack_bf16x2(e1, o1)));
            }
        }
    }
    signal_cnt(ws.mla_arrived, li * 9 + 8, 1u);
}

// Fast 32-CTA Parallel-Burst Merge on CTAs 100..131 for M=1 (16 dims/CTA, 100% disjoint from MLA_Part 0..31!)
//   - splits <=  8: 1-wide burst (1 L2 latency)
//   - splits <= 16: 2-wide parallel burst (1 L2 latency, covers S=128 [splits=9]!)
//   - splits <= 32: 4-wide parallel burst (1 L2 latency, covers S=512 [splits=17] & S=2048 [splits=32]!)
//   Leaves 92 (S=128) / 83 (S=512) / 68 (S=2048) wo_a CTAs preloading wo_a weights during MLA_Part!
template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ void stage_swa_mla_merge32_m1(
    const PersistentState<MAX_MT>& P,
    int li, int splits, int sl
) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    wait_cnt(ws.mla_arrived, li * 9 + 0, static_cast<uint32_t>(splits));

    const int h = warp;
    if (h < LOCAL_HEADS) {
        const int64_t st_stride = (int64_t)LOCAL_HEADS * 2;
        const int64_t pt_stride = (int64_t)LOCAL_HEADS * HEAD_DIM;

        float st_max = -INFINITY, st_sum = 0.0f;
        if (lane < splits) {
            float2 st = ld_cg_f2(ws.mla_stats + (int64_t)h * 2 + (int64_t)lane * st_stride);
            st_max = st.x;
            st_sum = st.y;
        }
        float top_k = st_max;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            top_k = fmaxf(top_k, __shfl_xor_sync(0xFFFFFFFFu, top_k, off));
        }
        const float sink2  = L.attn_sink[h] * LOG2E;
        const float mt     = fmaxf(sink2, top_k);
        const float w_lane = (lane < splits && st_max != -INFINITY) ? exp2f(st_max - mt) : 0.0f;
        const float den    = exp2f(sink2 - mt) + warp_sum(w_lane * st_sum);
        const bool valid   = (top_k != -INFINITY && den > 0.0f && mt < INFINITY);

        const int d_base = sl * 16;
        const int s_lane = lane >> 2; // 0..7
        const int q4     = lane & 3;  // 0..3
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

        if (top_k != -INFINITY) {
            const float* p_head = ws.mla_part + (int64_t)h * HEAD_DIM + d_base + q4 * 4;
            if (splits <= 8) {
                float w0 = __shfl_sync(0xFFFFFFFFu, w_lane, s_lane);
                if (s_lane < splits && w0 != 0.0f) {
                    float4 v0 = ld_cg_f4(p_head + (int64_t)s_lane * pt_stride);
                    a0 = w0 * v0.x; a1 = w0 * v0.y; a2 = w0 * v0.z; a3 = w0 * v0.w;
                }
            } else if (splits <= 16) {
                const int s0 = s_lane, s1 = s_lane + 8;
                float w0 = __shfl_sync(0xFFFFFFFFu, w_lane, s0);
                float w1 = __shfl_sync(0xFFFFFFFFu, w_lane, s1);
                const bool ok0 = (w0 != 0.0f);
                const bool ok1 = (s1 < splits && w1 != 0.0f);
                float4 v0 = ok0 ? ld_cg_f4(p_head + (int64_t)s0 * pt_stride) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 v1 = ok1 ? ld_cg_f4(p_head + (int64_t)s1 * pt_stride) : make_float4(0.f, 0.f, 0.f, 0.f);
                if (ok0) { a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v0.y, a1); a2 = fmaf(w0, v0.z, a2); a3 = fmaf(w0, v0.w, a3); }
                if (ok1) { a0 = fmaf(w1, v1.x, a0); a1 = fmaf(w1, v1.y, a1); a2 = fmaf(w1, v1.z, a2); a3 = fmaf(w1, v1.w, a3); }
            } else {
                const int s0 = s_lane, s1 = s_lane + 8, s2 = s_lane + 16, s3 = s_lane + 24;
                float w0 = __shfl_sync(0xFFFFFFFFu, w_lane, s0);
                float w1 = __shfl_sync(0xFFFFFFFFu, w_lane, s1);
                float w2 = __shfl_sync(0xFFFFFFFFu, w_lane, s2);
                float w3 = __shfl_sync(0xFFFFFFFFu, w_lane, s3);
                const bool ok0 = (w0 != 0.0f);
                const bool ok1 = (w1 != 0.0f);
                const bool ok2 = (s2 < splits && w2 != 0.0f);
                const bool ok3 = (s3 < splits && w3 != 0.0f);
                float4 v0 = ok0 ? ld_cg_f4(p_head + (int64_t)s0 * pt_stride) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 v1 = ok1 ? ld_cg_f4(p_head + (int64_t)s1 * pt_stride) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 v2 = ok2 ? ld_cg_f4(p_head + (int64_t)s2 * pt_stride) : make_float4(0.f, 0.f, 0.f, 0.f);
                float4 v3 = ok3 ? ld_cg_f4(p_head + (int64_t)s3 * pt_stride) : make_float4(0.f, 0.f, 0.f, 0.f);
                if (ok0) { a0 = fmaf(w0, v0.x, a0); a1 = fmaf(w0, v0.y, a1); a2 = fmaf(w0, v0.z, a2); a3 = fmaf(w0, v0.w, a3); }
                if (ok1) { a0 = fmaf(w1, v1.x, a0); a1 = fmaf(w1, v1.y, a1); a2 = fmaf(w1, v1.z, a2); a3 = fmaf(w1, v1.w, a3); }
                if (ok2) { a0 = fmaf(w2, v2.x, a0); a1 = fmaf(w2, v2.y, a1); a2 = fmaf(w2, v2.z, a2); a3 = fmaf(w2, v2.w, a3); }
                if (ok3) { a0 = fmaf(w3, v3.x, a0); a1 = fmaf(w3, v3.y, a1); a2 = fmaf(w3, v3.z, a2); a3 = fmaf(w3, v3.w, a3); }
            }
        }
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
            a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
            a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
        }
        if (lane < 4) {
            float e0 = valid ? round_bf16_f32(__fdiv_rn(a0, den)) : 0.0f;
            float o0 = valid ? round_bf16_f32(__fdiv_rn(a1, den)) : 0.0f;
            float e1 = valid ? round_bf16_f32(__fdiv_rn(a2, den)) : 0.0f;
            float o1 = valid ? round_bf16_f32(__fdiv_rn(a3, den)) : 0.0f;
            if (d_base >= NOPE_DIM) {
                const float* cs = L.cos_sin + LP.positions[0] * L.cos_sin_stride;
                int p0 = (d_base + lane * 4 - NOPE_DIM) >> 1;
                float c0 = cs[p0],     s0 = cs[32 + p0];
                float c1 = cs[p0 + 1], s1 = cs[32 + p0 + 1];
                float re0 = e0 * c0 + o0 * s0; o0 = o0 * c0 - e0 * s0; e0 = re0;
                float re1 = e1 * c1 + o1 * s1; o1 = o1 * c1 - e1 * s1; e1 = re1;
            }
            st_cg_v2(ws.attn_out + (int64_t)h * HEAD_DIM + d_base + lane * 4,
                     make_uint2(pack_bf16x2(e0, o0), pack_bf16x2(e1, o1)));
        }
    }
    signal_cnt(ws.mla_arrived, li * 9 + 8, 1u);
}

template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ int stage_swa_mla_and_hca(
    const PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, uint32_t epoch
) {
    const DraftLaunchParams& LP = P.lp;
    const int M = LP.M;
    const int c = blockIdx.x;

    // All 132 CTAs are free of hc_attn_fn (moved to Stage 1A + 1B)!
    constexpr int MAX_PART_CTAS = (MAX_MT == 1) ? 100 : GRID_CTAS;
    const bool use_k16 = (LP.max_swa_len > 0 && LP.max_swa_len <= 256 && ((LP.max_swa_len + 15) / 16) * M <= MAX_PART_CTAS);
    int splits;
    if (use_k16) {
        splits = (LP.max_swa_len + 15) / 16;
        if (splits < 1) splits = 1;
    } else {
        splits = (LP.max_swa_len + 31) / 32;
        if (splits < 1) splits = 1;
        if (splits > MAX_MLA_SPLITS) splits = MAX_MLA_SPLITS;
        if (splits > MAX_PART_CTAS / M) splits = MAX_PART_CTAS / M;
        if (splits < 1) splits = 1;
    }

    if constexpr (MAX_MT == 1) {
        // Optimal Merge per TP (100% disjoint from MLA_Part 0..31):
        //   - TP=8 (splits in [2..18]): Fused Merge+iRoPE inside wo_a
        //   - TP=4 (splits > 1) or TP=8 (splits > 18): Pre-parked 32-CTA Parallel-Burst Merge on CTAs 100..131
        const bool fuse_merge_in_woa = (SHAPE_TP == 8) && (splits > 1) && (splits <= 18);
        if (c < splits) {
            if (use_k16) stage_swa_mla_part_k16<SHAPE_TP, 1>(P, smem_scratch, li, splits, epoch);
            else         stage_swa_mla_part_k32<SHAPE_TP, 1>(P, smem_scratch, li, splits, epoch);
        } else if (!fuse_merge_in_woa && splits > 1 && c >= 100) {
            stage_swa_mla_merge32_m1<SHAPE_TP, 1>(P, li, splits, c - 100);
        }
        if (fuse_merge_in_woa) return -splits;
        return (splits > 1) ? 32 : 1;
    } else {
        const int merge_slices = (M <= 3) ? 32 : ((M <= 6) ? 16 : 8);
        if (c < M * splits) {
            if (use_k16) stage_swa_mla_part_k16<SHAPE_TP, MAX_MT>(P, smem_scratch, li, splits, epoch);
            else         stage_swa_mla_part_k32<SHAPE_TP, MAX_MT>(P, smem_scratch, li, splits, epoch);
        }
        if (splits > 1 && c < M * merge_slices) {
            stage_swa_mla_merge<SHAPE_TP, MAX_MT>(P, li, splits, merge_slices, c);
        }
        return (splits > 1) ? (M * merge_slices) : M;
    }
}

// ============================================================================
// Stage 3: Grouped wo_a (with FUSED MLA_Merge+iRoPE for M=1 S<=576!)
//          -> Column-Aligned wo_b -> Direct multimem.st AR #1 -> FFN mHC Super-Seam
// ============================================================================
template <int SHAPE_TP, int COMM_TP, bool USE_MAILBOX, int MAX_MT>
__device__ __noinline__ void stage_attn_back_and_ffn_seam(
    PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, int mla_info, uint32_t epoch
) {
    constexpr int LOCAL_HEADS  = 64 / SHAPE_TP;
    constexpr int LOCAL_GROUPS = 8 / SHAPE_TP;
    constexpr int WO_B_K       = LOCAL_GROUPS * O_RANK;
    constexpr int WO_B_KG      = WO_B_K / 32;
    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const uint32_t base_epoch  = P.base_epoch;
    const int M    = LP.M;
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int q    = lane & 3;

    // ---- Stage 3A: Grouped wo_a (CTAs 0..127) with Fused MLA Merge! ----
    if (c < 128) {
        if constexpr (SHAPE_TP == 4) {
            struct Woa4Smem {
                alignas(16) uint16_t s_o[MAX_MT][4096];
                alignas(16) float    red[BLOCK_WARPS][MAX_MT][20];
            };
            Woa4Smem& sm = *reinterpret_cast<Woa4Smem*>(smem_scratch);

            const int grp  = c >> 6;
            const int tile = c & 63;
            const uint8_t*  w_base = L.wo_a_w + ((int64_t)grp * 64 + tile) * 128 * 512 + lane * 16;
            const uint32_t* s_tile = L.wo_a_s + ((int64_t)grp * 32 + (tile >> 1)) * 128;

            uint4 pw0 = ld_w_v4(w_base + (int64_t)(warp)      * 512);
            uint4 pw1 = ld_w_v4(w_base + (int64_t)(warp + 16) * 512);
            uint4 pw2 = ld_w_v4(w_base + (int64_t)(warp + 32) * 512);
            uint4 pw3 = ld_w_v4(w_base + (int64_t)(warp + 48) * 512);
            uint32_t ps0 = ld_s_u32(s_tile + warp);
            uint32_t ps1 = ld_s_u32(s_tile + warp + 16);
            uint32_t ps2 = ld_s_u32(s_tile + warp + 32);
            uint32_t ps3 = ld_s_u32(s_tile + warp + 48);

            wait_cnt(ws.mla_arrived, li * 9 + 8, static_cast<uint32_t>(mla_info));
            const uint16_t* o_grp = ws.attn_out + (int64_t)grp * 4096;
            if constexpr (MAX_MT == 1) {
                *reinterpret_cast<uint4*>(&sm.s_o[0][tid * 8]) = ld_cg_v4(o_grp + tid * 8);
            } else {
                #pragma unroll
                for (int m = 0; m < MAX_MT; ++m) {
                    if (m < M) {
                        *reinterpret_cast<uint4*>(&sm.s_o[m][tid * 8]) =
                            ld_cg_v4(o_grp + (int64_t)m * (LOCAL_GROUPS * 4096) + tid * 8);
                    }
                }
            }
            __syncthreads();

            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            auto step = [&](uint4 wv, uint32_t sv, int kgi) {
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (MAX_MT == 1) {
                    if (g == 0) xv = *reinterpret_cast<const uint4*>(&sm.s_o[0][kgi * 32 + q * 8]);
                } else {
                    if (g < M) xv = *reinterpret_cast<const uint4*>(&sm.s_o[g][kgi * 32 + q * 8]);
                }
                uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
                decode_fp8_pairs(wv.x, sv, a0, a1); decode_fp8_pairs(wv.y, sv, a2, a3);
                decode_fp8_pairs(wv.z, sv, a4, a5); decode_fp8_pairs(wv.w, sv, a6, a7);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, xv.x, xv.y);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a4, a5, a6, a7, xv.z, xv.w);
            };
            step(pw0, ps0, warp);      pw0 = ld_w_v4(w_base + (int64_t)(warp +  64) * 512); ps0 = ld_s_u32(s_tile + warp +  64);
            step(pw1, ps1, warp + 16); pw1 = ld_w_v4(w_base + (int64_t)(warp +  80) * 512); ps1 = ld_s_u32(s_tile + warp +  80);
            step(pw2, ps2, warp + 32); pw2 = ld_w_v4(w_base + (int64_t)(warp +  96) * 512); ps2 = ld_s_u32(s_tile + warp +  96);
            step(pw3, ps3, warp + 48); pw3 = ld_w_v4(w_base + (int64_t)(warp + 112) * 512); ps3 = ld_s_u32(s_tile + warp + 112);
            step(pw0, ps0, warp + 64); step(pw1, ps1, warp + 80);
            step(pw2, ps2, warp + 96); step(pw3, ps3, warp + 112);

            if constexpr (MAX_MT == 1) {
                if (q == 0) { sm.red[warp][0][g] = c0; sm.red[warp][0][g + 8] = c2; }
            } else {
                int r0 = 2 * q;
                if (r0 < M)     { sm.red[warp][r0][g]     = c0; sm.red[warp][r0][g + 8]     = c2; }
                if (r0 + 1 < M) { sm.red[warp][r0 + 1][g] = c1; sm.red[warp][r0 + 1][g + 8] = c3; }
            }
            __syncthreads();

            const int out_col = grp * O_RANK + tile * 16;
            if (tid < M * 2) {
                int m = tid >> 1, c8 = (tid & 1) << 3;
                float vals[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float s = sm.red[0][m][c8 + e];
                    #pragma unroll
                    for (int w = 1; w < BLOCK_WARPS; ++w) s += sm.red[w][m][c8 + e];
                    vals[e] = s;
                }
                st_cg_v4(ws.wo_a_out + (int64_t)m * WO_B_K + out_col + c8, pack_bf16x8(vals));
            }
            signal_cnt(ws.cnt, C_Z, 1u);
        } else {
            struct Woa8Smem {
                alignas(16) uint16_t s_o[MAX_MT][2048];
                alignas(16) float    red[BLOCK_WARPS][MAX_MT][20];
            };
            Woa8Smem& sm = *reinterpret_cast<Woa8Smem*>(smem_scratch);

            const int tile  = c >> 1;
            const int split = c & 1;
            const int k_off = split * 2048;
            const uint8_t*  w_base = L.wo_a_w + (int64_t)tile * 128 * 512 + (int64_t)(split * 64) * 512 + lane * 16;
            const uint32_t* s_tile = L.wo_a_s + (int64_t)(tile >> 1) * 128 + split * 64;

            uint4 pw0 = ld_w_v4(w_base + (int64_t)(warp)      * 512);
            uint4 pw1 = ld_w_v4(w_base + (int64_t)(warp + 16) * 512);
            uint4 pw2 = ld_w_v4(w_base + (int64_t)(warp + 32) * 512);
            uint4 pw3 = ld_w_v4(w_base + (int64_t)(warp + 48) * 512);
            uint32_t ps0 = ld_s_u32(s_tile + warp);
            uint32_t ps1 = ld_s_u32(s_tile + warp + 16);
            uint32_t ps2 = ld_s_u32(s_tile + warp + 32);
            uint32_t ps3 = ld_s_u32(s_tile + warp + 48);

            if constexpr (MAX_MT == 1) {
                if (mla_info < 0) {
                    // FUSED MLA_MERGE + INVERSE-ROPE DIRECTLY INTO sm.s_o[0][2048] (1 float4/lane!)
                    const int splits = -mla_info;
                    wait_cnt(ws.mla_arrived, li * 9 + 0, static_cast<uint32_t>(splits));

                    const int h_rel = warp >> 2; // 0..3 (4 warps per head!)
                    const int q_d   = warp & 3;  // 0..3 (128 dims per warp = 1 float4/lane!)
                    const int h     = split * 4 + h_rel;
                    const int64_t st_stride = (int64_t)LOCAL_HEADS * 2;
                    const int64_t pt_stride = (int64_t)LOCAL_HEADS * HEAD_DIM;

                    float st_max = -INFINITY, st_sum = 0.0f;
                    if (lane < splits) {
                        float2 st = ld_cg_f2(ws.mla_stats + (int64_t)h * 2 + (int64_t)lane * st_stride);
                        st_max = st.x;
                        st_sum = st.y;
                    }
                    float top_k = st_max;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        top_k = fmaxf(top_k, __shfl_xor_sync(0xFFFFFFFFu, top_k, off));
                    }
                    const float sink2  = L.attn_sink[h] * LOG2E;
                    const float mt     = fmaxf(sink2, top_k);
                    const float w_lane = (lane < splits && st_max != -INFINITY) ? exp2f(st_max - mt) : 0.0f;
                    const float den    = exp2f(sink2 - mt) + warp_sum(w_lane * st_sum);
                    const bool valid   = (top_k != -INFINITY && den > 0.0f && mt < INFINITY);

                    const int d0 = q_d * 128 + lane * 4;
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    if (top_k != -INFINITY) {
                        const float* p_head = ws.mla_part + (int64_t)h * HEAD_DIM + d0;
                        for (int s = 0; s < splits; ++s) {
                            float ws_f = __shfl_sync(0xFFFFFFFFu, w_lane, s);
                            if (ws_f != 0.0f) {
                                float4 v0 = ld_cg_f4(p_head + (int64_t)s * pt_stride);
                                a0 = fmaf(ws_f, v0.x, a0); a1 = fmaf(ws_f, v0.y, a1);
                                a2 = fmaf(ws_f, v0.z, a2); a3 = fmaf(ws_f, v0.w, a3);
                            }
                        }
                    }
                    float e0 = valid ? round_bf16_f32(__fdiv_rn(a0, den)) : 0.0f;
                    float o0 = valid ? round_bf16_f32(__fdiv_rn(a1, den)) : 0.0f;
                    float e1 = valid ? round_bf16_f32(__fdiv_rn(a2, den)) : 0.0f;
                    float o1 = valid ? round_bf16_f32(__fdiv_rn(a3, den)) : 0.0f;
                    if (d0 >= NOPE_DIM) {
                        const float* cs = L.cos_sin + LP.positions[0] * L.cos_sin_stride;
                        const int p0 = (d0 - NOPE_DIM) >> 1;
                        float c0_r = cs[p0],     s0_r = cs[32 + p0];
                        float c1_r = cs[p0 + 1], s1_r = cs[32 + p0 + 1];
                        float r0 = e0 * c0_r + o0 * s0_r; o0 = o0 * c0_r - e0 * s0_r; e0 = r0;
                        float r1 = e1 * c1_r + o1 * s1_r; o1 = o1 * c1_r - e1 * s1_r; e1 = r1;
                    }
                    *reinterpret_cast<uint2*>(&sm.s_o[0][h_rel * HEAD_DIM + d0]) =
                        make_uint2(pack_bf16x2(e0, o0), pack_bf16x2(e1, o1));
                } else {
                    wait_cnt(ws.mla_arrived, li * 9 + 8, static_cast<uint32_t>(mla_info));
                    if (tid < 256) {
                        *reinterpret_cast<uint4*>(&sm.s_o[0][tid * 8]) = ld_cg_v4(ws.attn_out + k_off + tid * 8);
                    }
                }
            } else {
                wait_cnt(ws.mla_arrived, li * 9 + 8, static_cast<uint32_t>(mla_info));
                if (tid < 256) {
                    #pragma unroll
                    for (int m = 0; m < MAX_MT; ++m) {
                        if (m < M) {
                            *reinterpret_cast<uint4*>(&sm.s_o[m][tid * 8]) =
                                ld_cg_v4(ws.attn_out + (int64_t)m * 4096 + k_off + tid * 8);
                        }
                    }
                }
            }
            __syncthreads();

            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            auto step = [&](uint4 wv, uint32_t sv, int kgi) {
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (MAX_MT == 1) {
                    if (g == 0) xv = *reinterpret_cast<const uint4*>(&sm.s_o[0][kgi * 32 + q * 8]);
                } else {
                    if (g < M) xv = *reinterpret_cast<const uint4*>(&sm.s_o[g][kgi * 32 + q * 8]);
                }
                uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
                decode_fp8_pairs(wv.x, sv, a0, a1); decode_fp8_pairs(wv.y, sv, a2, a3);
                decode_fp8_pairs(wv.z, sv, a4, a5); decode_fp8_pairs(wv.w, sv, a6, a7);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, xv.x, xv.y);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a4, a5, a6, a7, xv.z, xv.w);
            };
            step(pw0, ps0, warp);      step(pw1, ps1, warp + 16);
            step(pw2, ps2, warp + 32); step(pw3, ps3, warp + 48);

            if constexpr (MAX_MT == 1) {
                if (q == 0) { sm.red[warp][0][g] = c0; sm.red[warp][0][g + 8] = c2; }
            } else {
                int r0 = 2 * q;
                if (r0 < M)     { sm.red[warp][r0][g]     = c0; sm.red[warp][r0][g + 8]     = c2; }
                if (r0 + 1 < M) { sm.red[warp][r0 + 1][g] = c1; sm.red[warp][r0 + 1][g + 8] = c3; }
            }
            __syncthreads();

            const int out_col = tile * 16;
            if (tid < M * 4) {
                int m = tid >> 2, c4 = (tid & 3) << 2;
                float4 v = make_float4(sm.red[0][m][c4], sm.red[0][m][c4+1], sm.red[0][m][c4+2], sm.red[0][m][c4+3]);
                #pragma unroll
                for (int w = 1; w < BLOCK_WARPS; ++w) {
                    v.x += sm.red[w][m][c4];   v.y += sm.red[w][m][c4+1];
                    v.z += sm.red[w][m][c4+2]; v.w += sm.red[w][m][c4+3];
                }
                st_cg_f4(ws.wo_a_part + ((int64_t)split * MAX_M + m) * O_RANK + out_col + c4, v);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t old = atom_acq_rel_gpu_add(ws.arrived_woa + li * 64 + tile, 1u);
                P.is_last = (old == 1u) ? 1 : 0;
            }
            __syncthreads();
            if (P.is_last) {
                if (tid < M * 4) {
                    int m = tid >> 2, c4 = (tid & 3) << 2;
                    float4 a = ld_cg_f4(ws.wo_a_part + (int64_t)m * O_RANK + out_col + c4);
                    float4 b = ld_cg_f4(ws.wo_a_part + ((int64_t)MAX_M + m) * O_RANK + out_col + c4);
                    st_cg_v2(ws.wo_a_out + (int64_t)m * O_RANK + out_col + c4,
                             make_uint2(pack_bf16x2(a.x + b.x, a.y + b.y), pack_bf16x2(a.z + b.z, a.w + b.w)));
                }
                signal_cnt(ws.cnt, C_Z, 1u);
            }
        }
    }
    prof_mark(LP.prof_ns, 2 + li * 12 + 3);

    // ---- Stage 3B: Column-Aligned Multi-Tile wo_b ----
    int ftb, nt;
    cta_col_slice(c, ftb, nt);
    const int col0  = ftb * 16;
    const int ncols = nt * 16;

    {
        struct WobSmem {
            alignas(16) uint16_t s_z[MAX_MT][WO_B_K];
            alignas(16) float    red[BLOCK_WARPS][MAX_MT][52];
        };
        WobSmem& sm = *reinterpret_cast<WobSmem*>(smem_scratch);

        const uint8_t*  w_t0 = L.wo_b_w + (int64_t)(ftb + 0) * WO_B_KG * 512 + lane * 16;
        const uint8_t*  w_t1 = L.wo_b_w + (int64_t)(ftb + 1) * WO_B_KG * 512 + lane * 16;
        const uint8_t*  w_t2 = (nt == 3) ? (L.wo_b_w + (int64_t)(ftb + 2) * WO_B_KG * 512 + lane * 16) : w_t0;
        const uint32_t* s_t0 = L.wo_b_s + (int64_t)((ftb + 0) >> 1) * WO_B_KG;
        const uint32_t* s_t1 = L.wo_b_s + (int64_t)((ftb + 1) >> 1) * WO_B_KG;
        const uint32_t* s_t2 = (nt == 3) ? (L.wo_b_s + (int64_t)((ftb + 2) >> 1) * WO_B_KG) : s_t0;

        const int kg0 = warp;
        const int kg1 = warp + 16;
        uint4 w0_0 = ld_w_v4(w_t0 + (int64_t)kg0 * 512), w1_0 = ld_w_v4(w_t1 + (int64_t)kg0 * 512);
        uint4 w0_1 = ld_w_v4(w_t0 + (int64_t)kg1 * 512), w1_1 = ld_w_v4(w_t1 + (int64_t)kg1 * 512);
        uint32_t s0_0 = ld_s_u32(s_t0 + kg0), s1_0 = ld_s_u32(s_t1 + kg0);
        uint32_t s0_1 = ld_s_u32(s_t0 + kg1), s1_1 = ld_s_u32(s_t1 + kg1);
        uint4 w2_0 = (nt == 3) ? ld_w_v4(w_t2 + (int64_t)kg0 * 512) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w2_1 = (nt == 3) ? ld_w_v4(w_t2 + (int64_t)kg1 * 512) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t s2_0 = (nt == 3) ? ld_s_u32(s_t2 + kg0) : 0u;
        uint32_t s2_1 = (nt == 3) ? ld_s_u32(s_t2 + kg1) : 0u;

        constexpr uint32_t Z_PER_LAYER = (SHAPE_TP == 4) ? 128u : 64u;
        wait_cnt(ws.cnt, C_Z, Z_PER_LAYER * epoch);

        constexpr int Z_VECS = WO_B_K / 8;
        if (tid < Z_VECS) {
            #pragma unroll
            for (int m = 0; m < MAX_MT; ++m) {
                if (m < M) {
                    *reinterpret_cast<uint4*>(&sm.s_z[m][tid * 8]) =
                        ld_cg_v4(ws.wo_a_out + (int64_t)m * WO_B_K + tid * 8);
                }
            }
        }
        __syncthreads();

        float acc[3][4];
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
        }

        auto do_kg = [&](int kg, uint4 wv0, uint32_t sv0, uint4 wv1, uint32_t sv1, uint4 wv2, uint32_t sv2) {
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (MAX_MT == 1) {
                if (g == 0) xv = *reinterpret_cast<const uint4*>(&sm.s_z[0][kg * 32 + q * 8]);
            } else {
                if (g < M) xv = *reinterpret_cast<const uint4*>(&sm.s_z[g][kg * 32 + q * 8]);
            }
            uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
            decode_fp8_pairs(wv0.x, sv0, a0, a1); decode_fp8_pairs(wv0.y, sv0, a2, a3);
            decode_fp8_pairs(wv0.z, sv0, a4, a5); decode_fp8_pairs(wv0.w, sv0, a6, a7);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, xv.x, xv.y);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a4, a5, a6, a7, xv.z, xv.w);

            decode_fp8_pairs(wv1.x, sv1, a0, a1); decode_fp8_pairs(wv1.y, sv1, a2, a3);
            decode_fp8_pairs(wv1.z, sv1, a4, a5); decode_fp8_pairs(wv1.w, sv1, a6, a7);
            mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, xv.x, xv.y);
            mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a4, a5, a6, a7, xv.z, xv.w);

            if (nt == 3) {
                decode_fp8_pairs(wv2.x, sv2, a0, a1); decode_fp8_pairs(wv2.y, sv2, a2, a3);
                decode_fp8_pairs(wv2.z, sv2, a4, a5); decode_fp8_pairs(wv2.w, sv2, a6, a7);
                mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, xv.x, xv.y);
                mma_m16n8k16_bf16(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a4, a5, a6, a7, xv.z, xv.w);
            }
        };

        if constexpr (SHAPE_TP == 4) {
            const int kg2 = warp + 32, kg3 = warp + 48;
            do_kg(kg0, w0_0, s0_0, w1_0, s1_0, w2_0, s2_0);
            w0_0 = ld_w_v4(w_t0 + (int64_t)kg2 * 512); w1_0 = ld_w_v4(w_t1 + (int64_t)kg2 * 512);
            s0_0 = ld_s_u32(s_t0 + kg2);               s1_0 = ld_s_u32(s_t1 + kg2);
            if (nt == 3) { w2_0 = ld_w_v4(w_t2 + (int64_t)kg2 * 512); s2_0 = ld_s_u32(s_t2 + kg2); }
            do_kg(kg1, w0_1, s0_1, w1_1, s1_1, w2_1, s2_1);
            w0_1 = ld_w_v4(w_t0 + (int64_t)kg3 * 512); w1_1 = ld_w_v4(w_t1 + (int64_t)kg3 * 512);
            s0_1 = ld_s_u32(s_t0 + kg3);               s1_1 = ld_s_u32(s_t1 + kg3);
            if (nt == 3) { w2_1 = ld_w_v4(w_t2 + (int64_t)kg3 * 512); s2_1 = ld_s_u32(s_t2 + kg3); }
            do_kg(kg2, w0_0, s0_0, w1_0, s1_0, w2_0, s2_0);
            do_kg(kg3, w0_1, s0_1, w1_1, s1_1, w2_1, s2_1);
        } else {
            do_kg(kg0, w0_0, s0_0, w1_0, s1_0, w2_0, s2_0);
            do_kg(kg1, w0_1, s0_1, w1_1, s1_1, w2_1, s2_1);
        }

        if constexpr (MAX_MT == 1) {
            if (q == 0) {
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    if (t < nt) {
                        sm.red[warp][0][t * 16 + g]     = acc[t][0];
                        sm.red[warp][0][t * 16 + g + 8] = acc[t][2];
                    }
                }
            }
        } else {
            int r0 = 2 * q;
            #pragma unroll
            for (int t = 0; t < 3; ++t) {
                if (t < nt) {
                    if (r0 < M) {
                        sm.red[warp][r0][t * 16 + g]     = acc[t][0];
                        sm.red[warp][r0][t * 16 + g + 8] = acc[t][2];
                    }
                    if (r0 + 1 < M) {
                        sm.red[warp][r0 + 1][t * 16 + g]     = acc[t][1];
                        sm.red[warp][r0 + 1][t * 16 + g + 8] = acc[t][3];
                    }
                }
            }
        }
        __syncthreads();

        const int vecs_per_row = ncols >> 3;
        if (tid < M * vecs_per_row) {
            int m  = tid / vecs_per_row;
            int c8 = (tid - m * vecs_per_row) * 8;
            float vals[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float s = sm.red[0][m][c8 + e];
                #pragma unroll
                for (int w = 1; w < BLOCK_WARPS; ++w) s += sm.red[w][m][c8 + e];
                vals[e] = s;
            }
            *reinterpret_cast<uint4*>(&P.y_buf[m][c8]) = pack_bf16x8(vals);
        }
        __syncthreads();
    }

    prof_mark(LP.prof_ns, 2 + li * 12 + 4);
    lamport_ar_slice<COMM_TP, USE_MAILBOX, MAX_MT>(P, M, col0, ncols);

    wait_cnt_w15(ws.cnt, C_MIXA, epoch);
    if (li == 1) prof_mark(LP.prof_ns, 44);
    load_mhc_mix_f4<MAX_MT>(ws.post_a, ws.comb_a, ws.pre_a, P, M);

    seam_post_collapse_slice<true, MAX_MT>(
        P, M, c, col0, ncols, sq_sum_offset(base_epoch, 2 * li + 1), C_SQ_F, li, false, true
    );
    prof_mark(LP.prof_ns, 2 + li * 12 + 5);
}

} // namespace draft3l

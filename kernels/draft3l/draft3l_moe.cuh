// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 DeepSeek-V4.1 Hopper Optimization Contributors
//
// Stage 4 (V6: 100% ZERO-SPILL + High-MLP 32-Row Humming w13 [3-deep TP4 / 4-deep TP8
// burst with coalesced ld_s_u32] + 15-Warp Zero-Branch wait_cnt_w15 for sh_w2 & w2_m1
// + TP=8 Zero-Conflict 12-CTA hc_ffn_fn + Fixed 7-Seam Epilogue sq_sum)
//
// Low-level SM90a idioms adapted from Sequester-AG/ds41h and BRRR (Apache-2.0).

#pragma once

#include "draft3l_common.cuh"
#include "draft3l_attn.cuh"

namespace draft3l {

// Shared SMEM header between stage_moe_4a and stage_moe_4b_w13:
// s_x[MAX_MT][HIDDEN] stays resident at byte offset 0 of smem_scratch!
template <int MAX_MT>
struct Moe4aSmem {
    alignas(16) uint16_t s_x[MAX_MT][HIDDEN];
    alignas(16) float    red[BLOCK_WARPS][MAX_MT][20];
    int                  s_counts[DRAFT_E];
    int                  s_route_off[DRAFT_E];
    int                  s_routes[MAX_ROUTES];
    int                  s_tokens[MAX_ROUTES];
    int                  s_tile_cursor[MAX_ROUTES];
};

// ============================================================================
// Stage 4A: Router + Direct M=1 Top-3 || sh_w13 || Off-Path hc_ffn_fn + Sinkhorn
//   Unconditional preloads -> 0 spills!
// ============================================================================
template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ void stage_moe_4a(
    PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, uint32_t epoch
) {
    constexpr int N_INTER_REAL = (SHAPE_TP == 4) ? 576 : 288;
    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const uint32_t base_epoch  = P.base_epoch;
    const int M    = LP.M;
    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int q    = lane & 3;
    const int sq_off = sq_sum_offset(base_epoch, 2 * li + 1);

    Moe4aSmem<MAX_MT>& sm = *reinterpret_cast<Moe4aSmem<MAX_MT>*>(smem_scratch);

    // ---- CTAs 0..39: Router GEMM + CTA 0 Top-3 ----
    if (c < 40) {
        const int n_tile = c & 7;
        const int split  = c >> 3;
        const int kg0    = split * 32 + warp;
        const int kg1    = kg0 + 16;
        const uint4* w_tile = L.router_w_pack + (int64_t)n_tile * 160 * 64 + lane;

        uint4 a0l = ld_w_v4(w_tile + (int64_t)kg0 * 64);
        uint4 a0h = ld_w_v4(w_tile + (int64_t)kg0 * 64 + 32);
        uint4 a1l = ld_w_v4(w_tile + (int64_t)kg1 * 64);
        uint4 a1h = ld_w_v4(w_tile + (int64_t)kg1 * 64 + 32);

        wait_cnt(ws.cnt, C_SQ_F, static_cast<uint32_t>(GRID_CTAS) * epoch);
        rmsnorm_after_wait<MAX_MT>(ws, L.ffn_norm_w, &sm.s_x[0][0], M, sq_off, LP.norm_eps);
        if (li == 1) prof_mark(LP.prof_ns, 45);

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        auto mma_it = [&](uint4 alo, uint4 ahi, int kg) {
            uint32_t b0_0 = 0u, b0_1 = 0u, b1_0 = 0u, b1_1 = 0u;
            bool active = (MAX_MT == 1) ? (r == 0) : (r < M);
            if (active) {
                const uint16_t* xr = &sm.s_x[(MAX_MT == 1) ? 0 : r][kg * 32];
                b0_0 = *reinterpret_cast<const uint32_t*>(xr + q * 2);
                b0_1 = *reinterpret_cast<const uint32_t*>(xr + q * 2 + 8);
                b1_0 = *reinterpret_cast<const uint32_t*>(xr + 16 + q * 2);
                b1_1 = *reinterpret_cast<const uint32_t*>(xr + 16 + q * 2 + 8);
            }
            mma_m16n8k16_bf16(c0, c1, c2, c3, alo.x, alo.y, alo.z, alo.w, b0_0, b0_1);
            mma_m16n8k16_bf16(c0, c1, c2, c3, ahi.x, ahi.y, ahi.z, ahi.w, b1_0, b1_1);
        };
        mma_it(a0l, a0h, kg0);
        mma_it(a1l, a1h, kg1);

        if constexpr (MAX_MT == 1) {
            if (q == 0) { sm.red[warp][0][r] = c0; sm.red[warp][0][r + 8] = c2; }
        } else {
            int r0 = 2 * q;
            if (r0 < M)     { sm.red[warp][r0][r]     = c0; sm.red[warp][r0][r + 8]     = c2; }
            if (r0 + 1 < M) { sm.red[warp][r0 + 1][r] = c1; sm.red[warp][r0 + 1][r + 8] = c3; }
        }
        __syncthreads();

        if (tid < M * 4) {
            int m = tid >> 2;
            int col4 = (tid & 3) << 2;
            float4 v = make_float4(
                sm.red[0][m][col4], sm.red[0][m][col4 + 1],
                sm.red[0][m][col4 + 2], sm.red[0][m][col4 + 3]
            );
            #pragma unroll
            for (int wi = 1; wi < BLOCK_WARPS; ++wi) {
                v.x += sm.red[wi][m][col4];     v.y += sm.red[wi][m][col4 + 1];
                v.z += sm.red[wi][m][col4 + 2]; v.w += sm.red[wi][m][col4 + 3];
            }
            st_cg_f4(ws.router_part + ((int64_t)split * MAX_M + m) * DRAFT_E + n_tile * 16 + col4, v);
        }
        signal_cnt(ws.cnt, C_RT, 1u);

        if (c == 0) {
            // Preload router_bias on warps 0..M-1 (warp 15 idle -> 0-spill wait_cnt_w15!)
            float4 bv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (warp < M) {
                const int m = warp;
                bool is_img = false;
                if (L.router_bias_vl != nullptr && LP.image_sentinel_lo > 0 && LP.input_ids != nullptr) {
                    int64_t tok = LP.input_ids_i64
                        ? reinterpret_cast<const int64_t*>(LP.input_ids)[m]
                        : static_cast<int64_t>(LP.input_ids[m]);
                    is_img = (tok >= LP.image_sentinel_lo) && (tok < LP.image_sentinel_lo + 5);
                }
                bv = __ldg(reinterpret_cast<const float4*>((is_img ? L.router_bias_vl : L.router_bias) + lane * 4));
            }
            if (li == 1) prof_mark(LP.prof_ns, 46);
            wait_cnt_w15(ws.cnt, C_RT, 40u * epoch);
            if (li == 1) prof_mark(LP.prof_ns, 47);

            if (warp < M) {
                const int m = warp;
                const int e0 = lane * 4;
                const int64_t sp_stride = (int64_t)MAX_M * DRAFT_E;
                const float* pbase = ws.router_part + (int64_t)m * DRAFT_E + e0;
                float4 lg = ld_cg_f4(pbase);
                #pragma unroll
                for (int s = 1; s < 5; ++s) {
                    float4 pv = ld_cg_f4(pbase + s * sp_stride);
                    lg.x += pv.x; lg.y += pv.y; lg.z += pv.z; lg.w += pv.w;
                }
                float lgs[4] = {lg.x, lg.y, lg.z, lg.w};
                float bs[4]  = {bv.x, bv.y, bv.z, bv.w};
                float w_val[4], cur[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float sp = (lgs[k] > 20.0f) ? lgs[k] : __logf(1.0f + __expf(lgs[k]));
                    float wt = sqrtf(sp);
                    float sc = wt + bs[k];
                    if (sc != sc) sc = -1e30f;
                    w_val[k] = wt;
                    cur[k]   = sc;
                }
                float sel_w[DRAFT_TOP_K];
                int   sel_id[DRAFT_TOP_K];
                #pragma unroll
                for (int slot = 0; slot < DRAFT_TOP_K; ++slot) {
                    float best_sc = cur[0], best_w = w_val[0];
                    int best_e = e0;
                    if (cur[1] > best_sc) { best_sc = cur[1]; best_e = e0 + 1; best_w = w_val[1]; }
                    if (cur[2] > best_sc) { best_sc = cur[2]; best_e = e0 + 2; best_w = w_val[2]; }
                    if (cur[3] > best_sc) { best_sc = cur[3]; best_e = e0 + 3; best_w = w_val[3]; }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        float o_sc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, off);
                        int   o_e  = __shfl_xor_sync(0xFFFFFFFFu, best_e,  off);
                        float o_w  = __shfl_xor_sync(0xFFFFFFFFu, best_w,  off);
                        if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                            best_sc = o_sc; best_e = o_e; best_w = o_w;
                        }
                    }
                    sel_id[slot] = best_e;
                    sel_w[slot]  = best_w;
                    if (best_e >= e0 && best_e < e0 + 4) cur[best_e - e0] = -INFINITY;
                }
                if (lane == 0) {
                    bool pad = (LP.is_padding != nullptr) && LP.is_padding[m];
                    float denom = 1e-20f;
                    #pragma unroll
                    for (int s = 0; s < DRAFT_TOP_K; ++s) denom += sel_w[s];
                    float inv = LP.routed_scaling_factor / denom;
                    #pragma unroll
                    for (int s = 0; s < DRAFT_TOP_K; ++s) {
                        int rte = m * DRAFT_TOP_K + s;
                        int e = pad ? -1 : sel_id[s];
                        float wt = pad ? 0.0f : (sel_w[s] * inv);
                        st_cg_u32(ws.topk_ids + rte, static_cast<uint32_t>(e));
                        st_cg_f32(ws.topk_weights + rte, wt);
                        if constexpr (MAX_MT == 1) {
                            P.topk_ids[0][s] = e;
                            P.topk_wts[0][s] = wt;
                        }
                    }
                }
            }

            if constexpr (MAX_MT == 1) {
                if (tid == 0) red_rel_gpu(ws.cnt + C_TOPK * CNT_STRIDE, 1u);
                __syncthreads();
            } else {
                __syncthreads();
                if (warp == 0) {
                    DraftRouteRecord* rec = ws.route_rec;
                    const int e0 = lane * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sm.s_counts[lane + k * 32] = 0;
                    __syncwarp();

                    const int total_routes = M * DRAFT_TOP_K;
                    if (lane < total_routes) {
                        int e = ld_cg_s32(ws.topk_ids + lane);
                        if (e >= 0 && e < DRAFT_E) atomicAdd(&sm.s_counts[e], 1);
                    }
                    __syncwarp();

                    int c0 = sm.s_counts[e0], c1 = sm.s_counts[e0 + 1], c2 = sm.s_counts[e0 + 2], c3 = sm.s_counts[e0 + 3];
                    int t0 = (c0 + 7) >> 3, t1 = (c1 + 7) >> 3, t2 = (c2 + 7) >> 3, t3 = (c3 + 7) >> 3;
                    int rc = c0 + c1 + c2 + c3;
                    int rt = t0 + t1 + t2 + t3;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int pc = __shfl_up_sync(0xFFFFFFFFu, rc, off);
                        int pt = __shfl_up_sync(0xFFFFFFFFu, rt, off);
                        if (lane >= off) { rc += pc; rt += pt; }
                    }
                    int total_tiles = __shfl_sync(0xFFFFFFFFu, rt, 31);
                    if (lane == 0) st_cg_u32(&rec->num_tiles, static_cast<uint32_t>(total_tiles));

                    int cur_r = rc - (c0 + c1 + c2 + c3);
                    int cur_t = rt - (t0 + t1 + t2 + t3);
                    int cs[4] = {c0, c1, c2, c3};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int e = e0 + k;
                        sm.s_route_off[e] = cur_r;
                        sm.s_counts[e] = 0;
                        int rem = cs[k];
                        while (rem > 0) {
                            int take = rem > 8 ? 8 : rem;
                            st_cg_u32(&rec->tile_expert[cur_t], static_cast<uint32_t>(e));
                            st_cg_u32(&rec->tile_count[cur_t],  static_cast<uint32_t>(take));
                            sm.s_tile_cursor[cur_t] = cur_r;
                            rem -= take; cur_r += take; cur_t++;
                        }
                    }
                    __syncwarp();

                    if (lane < total_routes) {
                        int e = ld_cg_s32(ws.topk_ids + lane);
                        if (e >= 0 && e < DRAFT_E) {
                            int pos = sm.s_route_off[e] + atomicAdd(&sm.s_counts[e], 1);
                            sm.s_routes[pos] = lane;
                            sm.s_tokens[pos] = lane / DRAFT_TOP_K;
                        }
                    }
                    __syncwarp();

                    int total_slots = total_tiles * 8;
                    for (int slot = lane; slot < total_slots; slot += 32) {
                        int t = slot >> 3, j = slot & 7;
                        int cnt = ld_cg_s32(&rec->tile_count[t]);
                        if (j < cnt) {
                            int idx = sm.s_tile_cursor[t] + j;
                            st_cg_u32(&rec->tile_token[slot], static_cast<uint32_t>(sm.s_tokens[idx]));
                            st_cg_u32(&rec->tile_route[slot], static_cast<uint32_t>(sm.s_routes[idx]));
                        } else {
                            st_cg_u32(&rec->tile_token[slot], static_cast<uint32_t>(-1));
                            st_cg_u32(&rec->tile_route[slot], static_cast<uint32_t>(-1));
                        }
                    }
                }
                signal_cnt(ws.cnt, C_TOPK, 1u);
            }
        }
        return;
    }

    // ---- Shared sh_w13 (CTAs 40..111: 72 CTAs = 2-split for TP=8!) + Off-path hc_ffn_fn ----
    // On TP=8 M=1: 2-split sh_w13 finishes BEFORE Top-3 -> 0 delay to w13, 0 spills!
    constexpr bool TP8_M1_FAST = (SHAPE_TP == 8 && MAX_MT == 1);

    if (c < 112) {
        const int idx   = c - 40;
        constexpr bool use_split2 = (SHAPE_TP == 8);
        const int tile  = use_split2 ? (idx >> 1) : idx;
        const int split = use_split2 ? (idx & 1)  : 0;
        const int kg0   = split * 80 + warp;
        const uint8_t*  w_base = L.sh_w13_w + (int64_t)tile * 160 * 512 + lane * 16;
        const uint32_t* s_tile = L.sh_w13_s + (int64_t)(tile >> 1) * 160;

        // Unconditional 4-deep preload BEFORE wait_cnt -> 0 spills!
        uint4 pw0 = ld_w_v4(w_base + (int64_t)(kg0)      * 512);
        uint4 pw1 = ld_w_v4(w_base + (int64_t)(kg0 + 16) * 512);
        uint4 pw2 = ld_w_v4(w_base + (int64_t)(kg0 + 32) * 512);
        uint4 pw3 = ld_w_v4(w_base + (int64_t)(kg0 + 48) * 512);
        uint32_t ps0 = ld_s_u32(s_tile + kg0);
        uint32_t ps1 = ld_s_u32(s_tile + kg0 + 16);
        uint32_t ps2 = ld_s_u32(s_tile + kg0 + 32);
        uint32_t ps3 = ld_s_u32(s_tile + kg0 + 48);

        wait_cnt(ws.cnt, C_SQ_F, static_cast<uint32_t>(GRID_CTAS) * epoch);
        rmsnorm_after_wait<MAX_MT>(ws, L.ffn_norm_w, &sm.s_x[0][0], M, sq_off, LP.norm_eps);

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        auto mma_step = [&](uint4 wv, uint32_t sv, int kgi) {
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (MAX_MT == 1) {
                if (r == 0) xv = *reinterpret_cast<const uint4*>(&sm.s_x[0][kgi * 32 + q * 8]);
            } else {
                if (r < M) xv = *reinterpret_cast<const uint4*>(&sm.s_x[r][kgi * 32 + q * 8]);
            }
            uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
            decode_fp8_pairs(wv.x, sv, a0, a1); decode_fp8_pairs(wv.y, sv, a2, a3);
            decode_fp8_pairs(wv.z, sv, a4, a5); decode_fp8_pairs(wv.w, sv, a6, a7);
            mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, xv.x, xv.y);
            mma_m16n8k16_bf16(c0, c1, c2, c3, a4, a5, a6, a7, xv.z, xv.w);
        };

        if constexpr (SHAPE_TP == 8) {
            mma_step(pw0, ps0, kg0);      pw0 = ld_w_v4(w_base + (int64_t)(kg0 + 64) * 512); ps0 = ld_s_u32(s_tile + kg0 + 64);
            mma_step(pw1, ps1, kg0 + 16); mma_step(pw2, ps2, kg0 + 32);
            mma_step(pw3, ps3, kg0 + 48); mma_step(pw0, ps0, kg0 + 64);
        } else {
            mma_step(pw0, ps0, warp);       pw0 = ld_w_v4(w_base + (int64_t)(warp +  64) * 512); ps0 = ld_s_u32(s_tile + warp +  64);
            mma_step(pw1, ps1, warp +  16); pw1 = ld_w_v4(w_base + (int64_t)(warp +  80) * 512); ps1 = ld_s_u32(s_tile + warp +  80);
            mma_step(pw2, ps2, warp +  32); pw2 = ld_w_v4(w_base + (int64_t)(warp +  96) * 512); ps2 = ld_s_u32(s_tile + warp +  96);
            mma_step(pw3, ps3, warp +  48); pw3 = ld_w_v4(w_base + (int64_t)(warp + 112) * 512); ps3 = ld_s_u32(s_tile + warp + 112);
            mma_step(pw0, ps0, warp +  64); pw0 = ld_w_v4(w_base + (int64_t)(warp + 128) * 512); ps0 = ld_s_u32(s_tile + warp + 128);
            mma_step(pw1, ps1, warp +  80); pw1 = ld_w_v4(w_base + (int64_t)(warp + 144) * 512); ps1 = ld_s_u32(s_tile + warp + 144);
            mma_step(pw2, ps2, warp +  96); mma_step(pw3, ps3, warp + 112);
            mma_step(pw0, ps0, warp + 128); mma_step(pw1, ps1, warp + 144);
        }

        if constexpr (MAX_MT == 1) {
            if (q == 0) { sm.red[warp][0][r] = c0; sm.red[warp][0][r + 8] = c2; }
        } else {
            int r0 = 2 * q;
            if (r0 < M)     { sm.red[warp][r0][r]     = c0; sm.red[warp][r0][r + 8]     = c2; }
            if (r0 + 1 < M) { sm.red[warp][r0 + 1][r] = c1; sm.red[warp][r0 + 1][r + 8] = c3; }
        }
        __syncthreads();

        if constexpr (SHAPE_TP == 8) {
            constexpr int SH_OUT_DIM = 2 * N_INTER_REAL;
            if (tid < M * 4) {
                int m = tid >> 2, c4 = (tid & 3) << 2;
                float4 v = make_float4(
                    sm.red[0][m][c4], sm.red[0][m][c4 + 1],
                    sm.red[0][m][c4 + 2], sm.red[0][m][c4 + 3]
                );
                #pragma unroll
                for (int wi = 1; wi < BLOCK_WARPS; ++wi) {
                    v.x += sm.red[wi][m][c4];     v.y += sm.red[wi][m][c4 + 1];
                    v.z += sm.red[wi][m][c4 + 2]; v.w += sm.red[wi][m][c4 + 3];
                }
                st_cg_f4(ws.sh_gu_part + ((int64_t)split * MAX_M + m) * SH_OUT_DIM + tile * 16 + c4, v);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t old = atom_acq_rel_gpu_add(ws.arrived_sh13 + li * 36 + tile, 1u);
                P.is_last = (old == 1u) ? 1 : 0;
            }
            __syncthreads();
            if (P.is_last) {
                if (tid < M * 4) {
                    int m = tid >> 2, c4 = (tid & 3) << 2;
                    float4 a = ld_cg_f4(ws.sh_gu_part + (int64_t)m * SH_OUT_DIM + tile * 16 + c4);
                    float4 b = ld_cg_f4(ws.sh_gu_part + ((int64_t)MAX_M + m) * SH_OUT_DIM + tile * 16 + c4);
                    st_cg_v2(ws.sh_gu + (int64_t)m * SH_OUT_DIM + tile * 16 + c4,
                             make_uint2(pack_bf16x2(a.x + b.x, a.y + b.y), pack_bf16x2(a.z + b.z, a.w + b.w)));
                }
                signal_cnt(ws.cnt, C_SH13, 1u);
            }
        } else {
            if (tid < M * 2) {
                int m = tid >> 1, c8 = (tid & 1) << 3;
                float vals[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float s = sm.red[0][m][c8 + e];
                    #pragma unroll
                    for (int wi = 1; wi < BLOCK_WARPS; ++wi) s += sm.red[wi][m][c8 + e];
                    vals[e] = s;
                }
                st_cg_v4(ws.sh_gu + (int64_t)m * (2 * N_INTER_REAL) + tile * 16 + c8, pack_bf16x8(vals));
            }
            signal_cnt(ws.cnt, C_SH13, 1u);
        }
        return;
    }

    if constexpr (TP8_M1_FAST) {
        if (c < 120) {
            wait_cnt(ws.cnt, C_SQ_F, static_cast<uint32_t>(GRID_CTAS) * epoch);
            rmsnorm_after_wait<MAX_MT>(ws, L.ffn_norm_w, &sm.s_x[0][0], M, sq_off, LP.norm_eps);
        } else {
            const int idx = c - 120;
            hc_fn_20cta<MAX_MT>(P, smem_scratch, L.hc_ffn_fn, M, idx, 1, C_SQ_F, C_HCF, epoch, true);
            if (idx < 8) {
                hc_fn_20cta<MAX_MT>(P, smem_scratch, L.hc_ffn_fn, M, idx + 12, 1, C_SQ_F, C_HCF, epoch, false);
            }
            if (c == 131) {
                hc_sinkhorn_1cta(
                    ws, L.hc_ffn_scale, L.hc_ffn_base, ws.post_f, ws.comb_f, ws.pre_f,
                    M, 1, C_HCF, C_MIXF, epoch, LP.rms_eps, LP.hc_eps
                );
                if (li == 1) prof_mark_cta(LP.prof_ns, 131, 48);
            }
        }
    } else {
        hc_fn_20cta<MAX_MT>(P, smem_scratch, L.hc_ffn_fn, M, c - 112, 1, C_SQ_F, C_HCF, epoch, true);
        if (c == 131) {
            hc_sinkhorn_1cta(
                ws, L.hc_ffn_scale, L.hc_ffn_base, ws.post_f, ws.comb_f, ws.pre_f,
                M, 1, C_HCF, C_MIXF, epoch, LP.rms_eps, LP.hc_eps
            );
            if (li == 1) prof_mark_cta(LP.prof_ns, 131, 48);
        }
    }
}

// ============================================================================
// Stage 4B: High-MLP 32-Row Native Humming MXFP4 w13 + Inline SwiGLU (0 SPILLS!)
//   - TP=4 (N_ITERS=5): 3-deep rolling burst (6 uint4s + 6 ld_s_u32 in flight!)
//   - TP=8 (N_ITERS=4): 4-deep full burst (8 uint4s + 8 ld_s_u32 all issued at once!)
// ============================================================================
template <int SHAPE_TP, int MAX_MT>
__device__ __noinline__ void stage_moe_4b_w13(
    PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, uint32_t epoch
) {
    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    constexpr int N_INTER    = (SHAPE_TP == 4) ? 576 : 320;
    constexpr int N_PAD_W13  = (SHAPE_TP == 4) ? 1280 : 768;
    constexpr int N_TOTAL    = N_INTER * 2;
    constexpr int HALF_NB32  = N_INTER / 32;            // 18 (TP4) or 10 (TP8)
    constexpr int W13_SPLITS = (SHAPE_TP == 4) ? 2 : 4; // 108 items TP4 / 120 items TP8
    constexpr int SPLIT_KB   = 80 / W13_SPLITS;         // 40 (TP4) or 20 (TP8)
    constexpr int WARPS_K    = (SHAPE_TP == 4) ? 8 : 5;

    constexpr int64_t W13_K_STRIDE = N_PAD_W13 * 8;
    constexpr int64_t W13_E_STRIDE = 80ll * W13_K_STRIDE;
    constexpr int64_t S13_K_STRIDE = N_PAD_W13;
    constexpr int64_t S13_E_STRIDE = 160ll * S13_K_STRIDE;

    constexpr int W13_PARTICIPANTS = (MAX_MT == 1) ? (DRAFT_TOP_K * HALF_NB32 * W13_SPLITS) : 112;
    const int c = blockIdx.x;
    if (c >= W13_PARTICIPANTS) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int q    = lane & 3;

    struct Moe4bSmem {
        alignas(16) uint16_t s_x[MAX_MT][HIDDEN];
        alignas(16) float    red[2][WARPS_K][MAX_MT][36];
        int                  work_item;
    };
    Moe4bSmem& sm = *reinterpret_cast<Moe4bSmem*>(smem_scratch);

    const bool active_w = (warp < 2 * WARPS_K);
    const int is_up     = (warp >= WARPS_K) ? 1 : 0;
    const int wk        = is_up ? (warp - WARPS_K) : warp;

    auto run_w13_32row = [&](const int32_t* w_base, const uint8_t* s_base, const uint16_t* x_row, int kb_start,
                             float& acc00, float& acc01, float& acc02, float& acc03,
                             float& acc10, float& acc11, float& acc12, float& acc13) {
        auto mma_step = [&](int kb, uint4 ws0, uint4 ws1, uint32_t sv0, uint32_t sv1) {
            uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
            load_humming_act32_smem(x_row, kb * 2,     q, b00, b01, b10, b11);
            load_humming_act32_smem(x_row, kb * 2 + 1, q, c00, c01, c10, c11);
            uint32_t sx0 = sv0 + 0xE6E6E6E6u;
            uint32_t sx1 = sv1 + 0xE6E6E6E6u;
            humming_mma_group32(ws0.x, ws0.y, __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1, b00, b01, b10, b11, acc00, acc01, acc02, acc03);
            humming_mma_group32(ws0.z, ws0.w, __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1, c00, c01, c10, c11, acc00, acc01, acc02, acc03);
            humming_mma_group32(ws1.x, ws1.y, __byte_perm(sx0, 0, 0x2424u) >> 1, __byte_perm(sx0, 0, 0x3434u) >> 1, b00, b01, b10, b11, acc10, acc11, acc12, acc13);
            humming_mma_group32(ws1.z, ws1.w, __byte_perm(sx1, 0, 0x2424u) >> 1, __byte_perm(sx1, 0, 0x3434u) >> 1, c00, c01, c10, c11, acc10, acc11, acc12, acc13);
        };

        if constexpr (SHAPE_TP == 4) {
            // 3-deep rolling burst across N_ITERS=5 (6 uint4s in flight simultaneously, 0 spills!)
            const int32_t* wp0 = w_base + (int64_t)(kb_start)      * W13_K_STRIDE;
            const int32_t* wp1 = w_base + (int64_t)(kb_start +  8) * W13_K_STRIDE;
            const int32_t* wp2 = w_base + (int64_t)(kb_start + 16) * W13_K_STRIDE;
            uint4 w0a = ld_w_v4_no256(wp0), w0b = ld_w_v4_no256(wp0 + 128);
            uint4 w1a = ld_w_v4_no256(wp1), w1b = ld_w_v4_no256(wp1 + 128);
            uint4 w2a = ld_w_v4_no256(wp2), w2b = ld_w_v4_no256(wp2 + 128);
            uint32_t s00 = ld_s_u32(s_base + (int64_t)((kb_start)      * 2)     * S13_K_STRIDE);
            uint32_t s01 = ld_s_u32(s_base + (int64_t)((kb_start)      * 2 + 1) * S13_K_STRIDE);
            uint32_t s10 = ld_s_u32(s_base + (int64_t)((kb_start +  8) * 2)     * S13_K_STRIDE);
            uint32_t s11 = ld_s_u32(s_base + (int64_t)((kb_start +  8) * 2 + 1) * S13_K_STRIDE);
            uint32_t s20 = ld_s_u32(s_base + (int64_t)((kb_start + 16) * 2)     * S13_K_STRIDE);
            uint32_t s21 = ld_s_u32(s_base + (int64_t)((kb_start + 16) * 2 + 1) * S13_K_STRIDE);

            mma_step(kb_start, w0a, w0b, s00, s01);
            const int32_t* wp3 = w_base + (int64_t)(kb_start + 24) * W13_K_STRIDE;
            w0a = ld_w_v4_no256(wp3); w0b = ld_w_v4_no256(wp3 + 128);
            s00 = ld_s_u32(s_base + (int64_t)((kb_start + 24) * 2)     * S13_K_STRIDE);
            s01 = ld_s_u32(s_base + (int64_t)((kb_start + 24) * 2 + 1) * S13_K_STRIDE);

            mma_step(kb_start + 8, w1a, w1b, s10, s11);
            const int32_t* wp4 = w_base + (int64_t)(kb_start + 32) * W13_K_STRIDE;
            w1a = ld_w_v4_no256(wp4); w1b = ld_w_v4_no256(wp4 + 128);
            s10 = ld_s_u32(s_base + (int64_t)((kb_start + 32) * 2)     * S13_K_STRIDE);
            s11 = ld_s_u32(s_base + (int64_t)((kb_start + 32) * 2 + 1) * S13_K_STRIDE);

            mma_step(kb_start + 16, w2a, w2b, s20, s21);
            mma_step(kb_start + 24, w0a, w0b, s00, s01);
            mma_step(kb_start + 32, w1a, w1b, s10, s11);
        } else {
            // 4-deep full burst across ALL N_ITERS=4 (8 uint4s issued together, 0 spills!)
            const int32_t* wp0 = w_base + (int64_t)(kb_start)      * W13_K_STRIDE;
            const int32_t* wp1 = w_base + (int64_t)(kb_start +  5) * W13_K_STRIDE;
            const int32_t* wp2 = w_base + (int64_t)(kb_start + 10) * W13_K_STRIDE;
            const int32_t* wp3 = w_base + (int64_t)(kb_start + 15) * W13_K_STRIDE;
            uint4 w0a = ld_w_v4_no256(wp0), w0b = ld_w_v4_no256(wp0 + 128);
            uint4 w1a = ld_w_v4_no256(wp1), w1b = ld_w_v4_no256(wp1 + 128);
            uint4 w2a = ld_w_v4_no256(wp2), w2b = ld_w_v4_no256(wp2 + 128);
            uint4 w3a = ld_w_v4_no256(wp3), w3b = ld_w_v4_no256(wp3 + 128);
            uint32_t s00 = ld_s_u32(s_base + (int64_t)((kb_start)      * 2)     * S13_K_STRIDE);
            uint32_t s01 = ld_s_u32(s_base + (int64_t)((kb_start)      * 2 + 1) * S13_K_STRIDE);
            uint32_t s10 = ld_s_u32(s_base + (int64_t)((kb_start +  5) * 2)     * S13_K_STRIDE);
            uint32_t s11 = ld_s_u32(s_base + (int64_t)((kb_start +  5) * 2 + 1) * S13_K_STRIDE);
            uint32_t s20 = ld_s_u32(s_base + (int64_t)((kb_start + 10) * 2)     * S13_K_STRIDE);
            uint32_t s21 = ld_s_u32(s_base + (int64_t)((kb_start + 10) * 2 + 1) * S13_K_STRIDE);
            uint32_t s30 = ld_s_u32(s_base + (int64_t)((kb_start + 15) * 2)     * S13_K_STRIDE);
            uint32_t s31 = ld_s_u32(s_base + (int64_t)((kb_start + 15) * 2 + 1) * S13_K_STRIDE);

            mma_step(kb_start,      w0a, w0b, s00, s01);
            mma_step(kb_start +  5, w1a, w1b, s10, s11);
            mma_step(kb_start + 10, w2a, w2b, s20, s21);
            mma_step(kb_start + 15, w3a, w3b, s30, s31);
        }
    };

    if constexpr (MAX_MT == 1) {
        if (c != 0) {
            wait_cnt(ws.cnt, C_TOPK, epoch);
            if (tid < DRAFT_TOP_K) {
                P.topk_ids[0][tid] = ld_cg_s32(ws.topk_ids + tid);
                P.topk_wts[0][tid] = ld_cg_f32(ws.topk_weights + tid);
            }
            __syncthreads();
        }
        prof_mark(LP.prof_ns, 2 + li * 12 + 6);

        if (P.topk_ids[0][0] < 0) {
            if (c == 0) signal_cnt(ws.cnt, C_W13, 1u);
            return;
        }

        constexpr int TOTAL_PAIRS = DRAFT_TOP_K * HALF_NB32;
        const int work     = c;
        const int pair_id  = work / W13_SPLITS;
        const int split    = work - pair_id * W13_SPLITS;
        const int tile_idx = pair_id / HALF_NB32;
        const int g_nb32   = pair_id - tile_idx * HALF_NB32;
        const int nb32     = is_up * HALF_NB32 + g_nb32;

        const int expert = P.topk_ids[0][tile_idx];
        const float scale_out = __ldg(L.moe_s13_2 + expert) * 8388608.0f;
        const uint16_t* x_row = (r == 0) ? &sm.s_x[0][0] : nullptr;

        if (active_w) {
            const int kb_start = split * SPLIT_KB + wk;
            const int32_t* w_base = L.moe_w13 + (int64_t)expert * W13_E_STRIDE + nb32 * 256 + lane * 4;
            const uint8_t* s_base = L.moe_s13 + (int64_t)expert * S13_E_STRIDE
                                  + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;
            float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
            float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
            run_w13_32row(w_base, s_base, x_row, kb_start, acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13);

            if (q == 0) {
                sm.red[is_up][wk][0][r]      = acc00;
                sm.red[is_up][wk][0][r + 8]  = acc02;
                sm.red[is_up][wk][0][16 + r] = acc10;
                sm.red[is_up][wk][0][24 + r] = acc12;
            }
        }
        __syncthreads();

        const int64_t sp_base = (int64_t)split * MAX_ROUTES * N_TOTAL;
        if (tid < 16) {
            const int gu   = tid >> 3;
            const int col4 = (tid & 7) << 2;
            float4 v = make_float4(
                sm.red[gu][0][0][col4],     sm.red[gu][0][0][col4 + 1],
                sm.red[gu][0][0][col4 + 2], sm.red[gu][0][0][col4 + 3]
            );
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                v.x += sm.red[gu][w][0][col4];     v.y += sm.red[gu][w][0][col4 + 1];
                v.z += sm.red[gu][w][0][col4 + 2]; v.w += sm.red[gu][w][0][col4 + 3];
            }
            v.x *= scale_out; v.y *= scale_out; v.z *= scale_out; v.w *= scale_out;
            const int dst_col = gu * N_INTER + g_nb32 * 32 + col4;
            st_cg_f4(ws.inter13_splits + sp_base + (int64_t)tile_idx * N_TOTAL + dst_col, v);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t old = atom_acq_rel_gpu_add(ws.arrived_w13 + li * MAX_ROUTES * 18 + pair_id, 1u);
            P.is_last = (old == static_cast<uint32_t>(W13_SPLITS - 1)) ? 1 : 0;
        }
        __syncthreads();

        if (P.is_last) {
            const int64_t sp_stride = (int64_t)MAX_ROUTES * N_TOTAL;
            if (tid < 16) {
                const int col2 = tid << 1;
                const float* base = ws.inter13_splits + (int64_t)tile_idx * N_TOTAL + g_nb32 * 32 + col2;
                float2 g = ld_cg_f2(base);
                float2 u = ld_cg_f2(base + N_INTER);
                #pragma unroll
                for (int s = 1; s < W13_SPLITS; ++s) {
                    float2 gs = ld_cg_f2(base + s * sp_stride);
                    float2 us = ld_cg_f2(base + s * sp_stride + N_INTER);
                    g.x += gs.x; g.y += gs.y;
                    u.x += us.x; u.y += us.y;
                }
                float o0 = clamped_swiglu(g.x, u.x, LP.swiglu_limit);
                float o1 = clamped_swiglu(g.y, u.y, LP.swiglu_limit);
                st_cg_u32(ws.inter_out + (int64_t)tile_idx * N_INTER + g_nb32 * 32 + col2,
                          pack_bf16x2(o0, o1));
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t done = atom_acq_rel_gpu_add(ws.w13_cursor + (4 + li) * CNT_STRIDE, 1u) + 1u;
                if (done == static_cast<uint32_t>(TOTAL_PAIRS)) {
                    red_rel_gpu(ws.cnt + C_W13 * CNT_STRIDE, 1u);
                }
            }
        }
    } else {
        wait_cnt(ws.cnt, C_TOPK, epoch);
        prof_mark(LP.prof_ns, 2 + li * 12 + 6);

        const DraftRouteRecord* rec = ws.route_rec;
        const int num_tiles   = ld_cg_s32(&rec->num_tiles);
        const int total_pairs = num_tiles * HALF_NB32;
        const int total_work  = total_pairs * W13_SPLITS;

        if (total_work == 0) {
            if (c == 0) signal_cnt(ws.cnt, C_W13, 1u);
            return;
        }
        for (;;) {
            if (tid == 0) sm.work_item = static_cast<int>(atomicAdd(ws.w13_cursor + li * CNT_STRIDE, 1u));
            __syncthreads();
            const int work = sm.work_item;
            if (work >= total_work) break;

            const int pair_id  = work / W13_SPLITS;
            const int split    = work - pair_id * W13_SPLITS;
            const int tile_idx = pair_id / HALF_NB32;
            const int g_nb32   = pair_id - tile_idx * HALF_NB32;
            const int nb32     = is_up * HALF_NB32 + g_nb32;

            const int expert = ld_cg_s32(&rec->tile_expert[tile_idx]);
            const int cnt    = ld_cg_s32(&rec->tile_count[tile_idx]);
            const int my_tok = ld_cg_s32(&rec->tile_token[tile_idx * 8 + r]);
            const float scale_out = __ldg(L.moe_s13_2 + expert) * 8388608.0f;
            const uint16_t* x_row = (my_tok >= 0) ? &sm.s_x[my_tok][0] : nullptr;

            if (active_w) {
                const int kb_start = split * SPLIT_KB + wk;
                const int32_t* w_base = L.moe_w13 + (int64_t)expert * W13_E_STRIDE + nb32 * 256 + lane * 4;
                const uint8_t* s_base = L.moe_s13 + (int64_t)expert * S13_E_STRIDE
                                      + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;
                float acc00 = 0.f, acc01 = 0.f, acc02 = 0.f, acc03 = 0.f;
                float acc10 = 0.f, acc11 = 0.f, acc12 = 0.f, acc13 = 0.f;
                run_w13_32row(w_base, s_base, x_row, kb_start, acc00, acc01, acc02, acc03, acc10, acc11, acc12, acc13);

                int r0 = 2 * q;
                if (r0 < cnt) {
                    sm.red[is_up][wk][r0][r]      = acc00; sm.red[is_up][wk][r0][r + 8]  = acc02;
                    sm.red[is_up][wk][r0][16 + r] = acc10; sm.red[is_up][wk][r0][24 + r] = acc12;
                }
                if (r0 + 1 < cnt) {
                    sm.red[is_up][wk][r0 + 1][r]      = acc01; sm.red[is_up][wk][r0 + 1][r + 8]  = acc03;
                    sm.red[is_up][wk][r0 + 1][16 + r] = acc11; sm.red[is_up][wk][r0 + 1][24 + r] = acc13;
                }
            }
            __syncthreads();

            const int64_t sp_base = (int64_t)split * MAX_ROUTES * N_TOTAL;
            if (tid < cnt * 16) {
                const int row  = tid >> 4;
                const int gu   = (tid >> 3) & 1;
                const int col4 = (tid & 7) << 2;
                float4 v = make_float4(
                    sm.red[gu][0][row][col4],     sm.red[gu][0][row][col4 + 1],
                    sm.red[gu][0][row][col4 + 2], sm.red[gu][0][row][col4 + 3]
                );
                #pragma unroll
                for (int w = 1; w < WARPS_K; ++w) {
                    v.x += sm.red[gu][w][row][col4];     v.y += sm.red[gu][w][row][col4 + 1];
                    v.z += sm.red[gu][w][row][col4 + 2]; v.w += sm.red[gu][w][row][col4 + 3];
                }
                v.x *= scale_out; v.y *= scale_out; v.z *= scale_out; v.w *= scale_out;
                const int rte = ld_cg_s32(&rec->tile_route[tile_idx * 8 + row]);
                const int dst_col = gu * N_INTER + g_nb32 * 32 + col4;
                st_cg_f4(ws.inter13_splits + sp_base + (int64_t)rte * N_TOTAL + dst_col, v);
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t old = atom_acq_rel_gpu_add(ws.arrived_w13 + li * MAX_ROUTES * 18 + pair_id, 1u);
                P.is_last = (old == static_cast<uint32_t>(W13_SPLITS - 1)) ? 1 : 0;
            }
            __syncthreads();

            if (P.is_last) {
                const int64_t sp_stride = (int64_t)MAX_ROUTES * N_TOTAL;
                if (tid < cnt * 16) {
                    const int row  = tid >> 4;
                    const int col2 = (tid & 15) << 1;
                    const int rte  = ld_cg_s32(&rec->tile_route[tile_idx * 8 + row]);
                    const float* base = ws.inter13_splits + (int64_t)rte * N_TOTAL + g_nb32 * 32 + col2;
                    float2 g = ld_cg_f2(base);
                    float2 u = ld_cg_f2(base + N_INTER);
                    #pragma unroll
                    for (int s = 1; s < W13_SPLITS; ++s) {
                        float2 gs = ld_cg_f2(base + s * sp_stride);
                        float2 us = ld_cg_f2(base + s * sp_stride + N_INTER);
                        g.x += gs.x; g.y += gs.y;
                        u.x += us.x; u.y += us.y;
                    }
                    float o0 = clamped_swiglu(g.x, u.x, LP.swiglu_limit);
                    float o1 = clamped_swiglu(g.y, u.y, LP.swiglu_limit);
                    st_cg_u32(ws.inter_out + (int64_t)rte * N_INTER + g_nb32 * 32 + col2,
                              pack_bf16x2(o0, o1));
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t done = atom_acq_rel_gpu_add(ws.w13_cursor + (4 + li) * CNT_STRIDE, 1u) + 1u;
                    if (done == static_cast<uint32_t>(total_pairs)) {
                        red_rel_gpu(ws.cnt + C_W13 * CNT_STRIDE, 1u);
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Stage 4C (Back): 15-Warp Zero-Branch wait_cnt_w15 sh_w2 & Humming w2 + AR #2 + Seam
//   Warp 15 is naturally idle during sh_w2 & w2_m1 -> 0 spills AND 0 MEMBAR stall!
// ============================================================================
template <int SHAPE_TP, int COMM_TP, bool USE_MAILBOX, int MAX_MT>
__device__ __noinline__ void stage_moe_back_and_seam(
    PersistentState<MAX_MT>& P,
    uint8_t* smem_scratch,
    int li, uint32_t epoch
) {
    const DraftWorkspace& ws   = P.ws;
    const DraftLayerDesc& L    = P.L;
    const DraftLaunchParams& LP = P.lp;
    const uint32_t base_epoch  = P.base_epoch;
    const int M = LP.M;
    constexpr int N_INTER_REAL  = (SHAPE_TP == 4) ? 576 : 288;
    constexpr int SH_KG         = N_INTER_REAL / 32; // 18 (TP4) or 9 (TP8)
    constexpr int N_INTER       = (SHAPE_TP == 4) ? 576 : 320;
    constexpr int K_PAD_W2      = (SHAPE_TP == 4) ? 640 : 384;
    constexpr int K_BLOCKS_REAL = N_INTER / 64;      // 9 (TP4) or 5 (TP8)
    constexpr int K_BLOCKS_PAD  = K_PAD_W2 / 64;
    constexpr int K_GROUPS_PAD  = K_PAD_W2 / 32;

    constexpr int64_t W2_K_STRIDE = HIDDEN * 8;
    constexpr int64_t W2_E_STRIDE = (int64_t)K_BLOCKS_PAD * W2_K_STRIDE;
    constexpr int64_t S2_K_STRIDE = HIDDEN;
    constexpr int64_t S2_E_STRIDE = (int64_t)K_GROUPS_PAD * S2_K_STRIDE;
    constexpr uint32_t SH13_TARGET = (SHAPE_TP == 4) ? 72u : 36u;

    const int c    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int q    = lane & 3;

    int ftb, nt;
    cta_col_slice(c, ftb, nt);
    const int col0  = ftb * 16;
    const int ncols = nt * 16;

    struct Moe4cSmem {
        alignas(16) uint16_t s_sh_out[MAX_MT][48];
        union {
            struct {
                alignas(16) uint16_t s_sh_mid[MAX_MT][N_INTER_REAL];
                alignas(16) float    red[15][MAX_MT][52];
            } sh;
            struct {
                alignas(16) uint16_t s_inter[DRAFT_TOP_K][N_INTER];
                alignas(16) float    red[DRAFT_TOP_K][K_BLOCKS_REAL][52];
            } w2_m1;
            struct {
                alignas(16) uint16_t s_inter[8][N_INTER];
                alignas(16) float    red[K_BLOCKS_REAL][8][52];
                alignas(16) float    routed_acc[MAX_MT][48];
            } w2_m8;
        } u;
    };
    Moe4cSmem& sm = *reinterpret_cast<Moe4cSmem*>(smem_scratch);

    // ---- Part 1: 15-Warp Zero-Branch Preloaded sh_w2 (Warp 15 idle -> 0 spills!) ----
    prof_mark(LP.prof_ns, 2 + li * 12 + 7);
    {
        constexpr int ACTIVE_SH_W = (SH_KG < 15) ? SH_KG : 15; // 15 (TP4) or 9 (TP8)
        const uint8_t*  w_t0 = L.sh_w2_w + (int64_t)(ftb + 0) * SH_KG * 512 + lane * 16;
        const uint8_t*  w_t1 = L.sh_w2_w + (int64_t)(ftb + 1) * SH_KG * 512 + lane * 16;
        const uint8_t*  w_t2 = (nt == 3) ? (L.sh_w2_w + (int64_t)(ftb + 2) * SH_KG * 512 + lane * 16) : w_t0;
        const uint32_t* s_t0 = L.sh_w2_s + (int64_t)((ftb + 0) >> 1) * SH_KG;
        const uint32_t* s_t1 = L.sh_w2_s + (int64_t)((ftb + 1) >> 1) * SH_KG;
        const uint32_t* s_t2 = (nt == 3) ? (L.sh_w2_s + (int64_t)((ftb + 2) >> 1) * SH_KG) : s_t0;

        uint4 pw0 = make_uint4(0u, 0u, 0u, 0u), pw1 = pw0, pw2 = pw0;
        uint32_t ps0 = 0u, ps1 = 0u, ps2 = 0u;
        if (warp < ACTIVE_SH_W) {
            pw0 = ld_w_v4(w_t0 + (int64_t)warp * 512);
            pw1 = ld_w_v4(w_t1 + (int64_t)warp * 512);
            ps0 = ld_s_u32(s_t0 + warp);
            ps1 = ld_s_u32(s_t1 + warp);
            if (nt == 3) {
                pw2 = ld_w_v4(w_t2 + (int64_t)warp * 512);
                ps2 = ld_s_u32(s_t2 + warp);
            }
        }

        wait_cnt_w15(ws.cnt, C_SH13, SH13_TARGET * epoch);

        constexpr int HALF_PAIRS = N_INTER_REAL / 2;
        if (tid < HALF_PAIRS) {
            const int col2 = tid * 2;
            #pragma unroll
            for (int m = 0; m < MAX_MT; ++m) {
                if (m < M) {
                    const uint16_t* row_gu = ws.sh_gu + (int64_t)m * (2 * N_INTER_REAL);
                    uint32_t gw = ld_cg_u32(row_gu + col2);
                    uint32_t uw = ld_cg_u32(row_gu + N_INTER_REAL + col2);
                    float o0 = clamped_swiglu(bf16_lo(gw), bf16_lo(uw), LP.swiglu_limit);
                    float o1 = clamped_swiglu(bf16_hi(gw), bf16_hi(uw), LP.swiglu_limit);
                    *reinterpret_cast<uint32_t*>(&sm.u.sh.s_sh_mid[m][col2]) = pack_bf16x2(o0, o1);
                }
            }
        }
        __syncthreads();

        float acc[3][4];
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
        }
        auto do_sh_kg = [&](int kg, uint4 wv0, uint32_t sv0, uint4 wv1, uint32_t sv1, uint4 wv2, uint32_t sv2) {
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (MAX_MT == 1) {
                if (r == 0) xv = *reinterpret_cast<const uint4*>(&sm.u.sh.s_sh_mid[0][kg * 32 + q * 8]);
            } else {
                if (r < M) xv = *reinterpret_cast<const uint4*>(&sm.u.sh.s_sh_mid[r][kg * 32 + q * 8]);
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

        if (warp < ACTIVE_SH_W) {
            do_sh_kg(warp, pw0, ps0, pw1, ps1, pw2, ps2);
            if constexpr (SH_KG > 15) {
                int kg1 = warp + 15;
                if (kg1 < SH_KG) {
                    pw0 = ld_w_v4(w_t0 + (int64_t)kg1 * 512);
                    pw1 = ld_w_v4(w_t1 + (int64_t)kg1 * 512);
                    ps0 = ld_s_u32(s_t0 + kg1);
                    ps1 = ld_s_u32(s_t1 + kg1);
                    if (nt == 3) { pw2 = ld_w_v4(w_t2 + (int64_t)kg1 * 512); ps2 = ld_s_u32(s_t2 + kg1); }
                    do_sh_kg(kg1, pw0, ps0, pw1, ps1, pw2, ps2);
                }
            }
            if constexpr (MAX_MT == 1) {
                if (q == 0) {
                    #pragma unroll
                    for (int t = 0; t < 3; ++t) {
                        if (t < nt) {
                            sm.u.sh.red[warp][0][t * 16 + r]     = acc[t][0];
                            sm.u.sh.red[warp][0][t * 16 + r + 8] = acc[t][2];
                        }
                    }
                }
            } else {
                int r0 = 2 * q;
                #pragma unroll
                for (int t = 0; t < 3; ++t) {
                    if (t < nt) {
                        if (r0 < M) {
                            sm.u.sh.red[warp][r0][t * 16 + r]     = acc[t][0];
                            sm.u.sh.red[warp][r0][t * 16 + r + 8] = acc[t][2];
                        }
                        if (r0 + 1 < M) {
                            sm.u.sh.red[warp][r0 + 1][t * 16 + r]     = acc[t][1];
                            sm.u.sh.red[warp][r0 + 1][t * 16 + r + 8] = acc[t][3];
                        }
                    }
                }
            }
        }
        __syncthreads();

        const int vecs_per_row = ncols >> 3;
        if (tid < M * vecs_per_row) {
            int m = tid / vecs_per_row;
            int c8 = (tid - m * vecs_per_row) * 8;
            float vals[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float s = sm.u.sh.red[0][m][c8 + e];
                #pragma unroll
                for (int wi = 1; wi < ACTIVE_SH_W; ++wi) s += sm.u.sh.red[wi][m][c8 + e];
                vals[e] = s;
            }
            *reinterpret_cast<uint4*>(&sm.s_sh_out[m][c8]) = pack_bf16x8(vals);
        }
        __syncthreads();
    }

    // ---- Part 2: 15-Warp Zero-Branch wait_cnt_w15 Humming w2 (0 SPILLS!) ----
    prof_mark(LP.prof_ns, 2 + li * 12 + 8);

    if constexpr (MAX_MT == 1) {
        constexpr int W13_PARTICIPANTS = DRAFT_TOP_K * (N_INTER / 32) * ((SHAPE_TP == 4) ? 2 : 4);
        if (c >= W13_PARTICIPANTS) {
            wait_cnt(ws.cnt, C_TOPK, epoch);
            if (tid < DRAFT_TOP_K) {
                P.topk_ids[0][tid] = ld_cg_s32(ws.topk_ids + tid);
                P.topk_wts[0][tid] = ld_cg_f32(ws.topk_weights + tid);
            }
            __syncthreads();
        }

        constexpr int TOTAL_PAIRS = DRAFT_TOP_K * K_BLOCKS_REAL; // 27 (TP4) or 15 (TP8)
        const int t0 = ftb + 0, t1 = ftb + 1, t2 = ftb + 2;

        // Warps 0..14 preload pairs 0..14 BEFORE wait_cnt_w15(C_W13) (Warp 15 idle -> 0 spills & 0.58 us!)
        uint4 wv0 = make_uint4(0u, 0u, 0u, 0u), wv1 = wv0, wv2 = wv0;
        uint32_t sv0_0 = 0u, sv0_1 = 0u, sv1_0 = 0u, sv1_1 = 0u, sv2_0 = 0u, sv2_1 = 0u;
        if (P.topk_ids[0][0] >= 0 && warp < 15) {
            int ex = warp / K_BLOCKS_REAL;
            int kb = warp - ex * K_BLOCKS_REAL;
            int expert = P.topk_ids[0][ex];
            const int32_t* w_exp  = L.moe_w2 + (int64_t)expert * W2_E_STRIDE + (int64_t)kb * W2_K_STRIDE + lane * 4;
            const uint8_t* s_exp0 = L.moe_s2 + (int64_t)expert * S2_E_STRIDE + (int64_t)(kb * 2) * S2_K_STRIDE + r * 8;
            const uint8_t* s_exp1 = s_exp0 + S2_K_STRIDE;

            wv0   = ld_w_v4_no256(w_exp + t0 * 128);
            wv1   = ld_w_v4_no256(w_exp + t1 * 128);
            sv0_0 = ld_s_u16(s_exp0 + (t0 >> 2) * 64 + (t0 & 3) * 2);
            sv0_1 = ld_s_u16(s_exp1 + (t0 >> 2) * 64 + (t0 & 3) * 2);
            sv1_0 = ld_s_u16(s_exp0 + (t1 >> 2) * 64 + (t1 & 3) * 2);
            sv1_1 = ld_s_u16(s_exp1 + (t1 >> 2) * 64 + (t1 & 3) * 2);
            if (nt == 3) {
                wv2   = ld_w_v4_no256(w_exp + t2 * 128);
                sv2_0 = ld_s_u16(s_exp0 + (t2 >> 2) * 64 + (t2 & 3) * 2);
                sv2_1 = ld_s_u16(s_exp1 + (t2 >> 2) * 64 + (t2 & 3) * 2);
            }
        }

        wait_cnt_w15(ws.cnt, C_W13, epoch);
        prof_mark(LP.prof_ns, 2 + li * 12 + 9);

        if (P.topk_ids[0][0] < 0) {
            if (tid < (ncols >> 3)) {
                *reinterpret_cast<uint4*>(&P.y_buf[0][tid * 8]) =
                    *reinterpret_cast<const uint4*>(&sm.s_sh_out[0][tid * 8]);
            }
        } else {
            constexpr int INTER_VECS = N_INTER / 8;
            if (tid < DRAFT_TOP_K * INTER_VECS) {
                int ex = tid / INTER_VECS;
                int v  = tid - ex * INTER_VECS;
                *reinterpret_cast<uint4*>(&sm.u.w2_m1.s_inter[ex][v * 8]) =
                    ld_cg_v4(ws.inter_out + (int64_t)ex * N_INTER + v * 8);
            }
            __syncthreads();

            auto exec_pair = [&](int pair, uint4 a_w0, uint32_t a_s00, uint32_t a_s01,
                                           uint4 a_w1, uint32_t a_s10, uint32_t a_s11,
                                           uint4 a_w2, uint32_t a_s20, uint32_t a_s21) {
                const int ex = pair / K_BLOCKS_REAL;
                const int kb = pair - ex * K_BLOCKS_REAL;
                const uint16_t* x_row = (r == 0) ? &sm.u.w2_m1.s_inter[ex][0] : nullptr;
                uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
                load_humming_act32_smem(x_row, kb * 2,     q, b00, b01, b10, b11);
                load_humming_act32_smem(x_row, kb * 2 + 1, q, c00, c01, c10, c11);
                auto run_t16 = [&](int t_rel, uint4 wv, uint32_t sv0, uint32_t sv1) {
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    uint32_t sx0 = (sv0 + 0xE6E6u) & 0xFFFFu;
                    uint32_t sx1 = (sv1 + 0xE6E6u) & 0xFFFFu;
                    humming_mma_group32(
                        wv.x, wv.y,
                        __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1,
                        b00, b01, b10, b11, acc0, acc1, acc2, acc3
                    );
                    humming_mma_group32(
                        wv.z, wv.w,
                        __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1,
                        c00, c01, c10, c11, acc0, acc1, acc2, acc3
                    );
                    if (q == 0) {
                        sm.u.w2_m1.red[ex][kb][t_rel * 16 + r]     = acc0;
                        sm.u.w2_m1.red[ex][kb][t_rel * 16 + r + 8] = acc2;
                    }
                };
                run_t16(0, a_w0, a_s00, a_s01);
                run_t16(1, a_w1, a_s10, a_s11);
                if (nt == 3) run_t16(2, a_w2, a_s20, a_s21);
            };

            if (warp < 15) {
                exec_pair(warp, wv0, sv0_0, sv0_1, wv1, sv1_0, sv1_1, wv2, sv2_0, sv2_1);
            }
            if constexpr (TOTAL_PAIRS > 15) {
                int pair1 = warp + 15;
                if (pair1 < TOTAL_PAIRS) {
                    int ex = pair1 / K_BLOCKS_REAL;
                    int kb = pair1 - ex * K_BLOCKS_REAL;
                    int expert = P.topk_ids[0][ex];
                    const int32_t* w_exp  = L.moe_w2 + (int64_t)expert * W2_E_STRIDE + (int64_t)kb * W2_K_STRIDE + lane * 4;
                    const uint8_t* s_exp0 = L.moe_s2 + (int64_t)expert * S2_E_STRIDE + (int64_t)(kb * 2) * S2_K_STRIDE + r * 8;
                    const uint8_t* s_exp1 = s_exp0 + S2_K_STRIDE;
                    wv0   = ld_w_v4_no256(w_exp + t0 * 128);
                    wv1   = ld_w_v4_no256(w_exp + t1 * 128);
                    sv0_0 = ld_s_u16(s_exp0 + (t0 >> 2) * 64 + (t0 & 3) * 2);
                    sv0_1 = ld_s_u16(s_exp1 + (t0 >> 2) * 64 + (t0 & 3) * 2);
                    sv1_0 = ld_s_u16(s_exp0 + (t1 >> 2) * 64 + (t1 & 3) * 2);
                    sv1_1 = ld_s_u16(s_exp1 + (t1 >> 2) * 64 + (t1 & 3) * 2);
                    if (nt == 3) {
                        wv2   = ld_w_v4_no256(w_exp + t2 * 128);
                        sv2_0 = ld_s_u16(s_exp0 + (t2 >> 2) * 64 + (t2 & 3) * 2);
                        sv2_1 = ld_s_u16(s_exp1 + (t2 >> 2) * 64 + (t2 & 3) * 2);
                    }
                    exec_pair(pair1, wv0, sv0_0, sv0_1, wv1, sv1_0, sv1_1, wv2, sv2_0, sv2_1);
                }
            }
            __syncthreads();

            if (tid < ncols) {
                float routed_sum = 0.0f;
                #pragma unroll
                for (int ex = 0; ex < DRAFT_TOP_K; ++ex) {
                    int e = P.topk_ids[0][ex];
                    float wt = P.topk_wts[0][ex];
                    if (e >= 0 && wt != 0.0f) {
                        float s = sm.u.w2_m1.red[ex][0][tid];
                        #pragma unroll
                        for (int kb = 1; kb < K_BLOCKS_REAL; ++kb) s += sm.u.w2_m1.red[ex][kb][tid];
                        float ex_bf16 = round_bf16_f32(s * (__ldg(L.moe_s2_2 + e) * 8388608.0f));
                        routed_sum = fmaf(wt, ex_bf16, routed_sum);
                    }
                }
                float routed_bf16 = round_bf16_f32(routed_sum);
                float sh_f = __bfloat162float(__ushort_as_bfloat16(sm.s_sh_out[0][tid]));
                P.y_buf[0][tid] = __bfloat16_as_ushort(__float2bfloat16_rn(routed_bf16 + sh_f));
            }
        }
        __syncthreads();
    } else {
        wait_cnt(ws.cnt, C_W13, epoch);
        prof_mark(LP.prof_ns, 2 + li * 12 + 9);

        for (int idx = tid; idx < M * ncols; idx += BLOCK_THREADS) {
            int m = idx / ncols;
            int col = idx - m * ncols;
            sm.u.w2_m8.routed_acc[m][col] = 0.0f;
        }
        __syncthreads();

        const DraftRouteRecord* rec = ws.route_rec;
        const int num_tiles = ld_cg_s32(&rec->num_tiles);
        constexpr int INTER_VECS = N_INTER / 8;
        const int total_tk = nt * K_BLOCKS_REAL;

        for (int ti = 0; ti < num_tiles; ++ti) {
            const int expert = ld_cg_s32(&rec->tile_expert[ti]);
            const int cnt    = ld_cg_s32(&rec->tile_count[ti]);

            for (int idx = tid; idx < cnt * INTER_VECS; idx += BLOCK_THREADS) {
                int row = idx / INTER_VECS;
                int v   = idx - row * INTER_VECS;
                int rte = ld_cg_s32(&rec->tile_route[ti * 8 + row]);
                *reinterpret_cast<uint4*>(&sm.u.w2_m8.s_inter[row][v * 8]) =
                    ld_cg_v4(ws.inter_out + (int64_t)rte * N_INTER + v * 8);
            }
            __syncthreads();

            const uint16_t* x_row = (r < cnt) ? &sm.u.w2_m8.s_inter[r][0] : nullptr;
            for (int tk = warp; tk < total_tk; tk += BLOCK_WARPS) {
                const int t_rel = tk / K_BLOCKS_REAL;
                const int kb    = tk - t_rel * K_BLOCKS_REAL;
                const int t16   = ftb + t_rel;

                const int32_t* w_exp  = L.moe_w2 + (int64_t)expert * W2_E_STRIDE + (int64_t)kb * W2_K_STRIDE + t16 * 128 + lane * 4;
                const uint8_t* s_exp0 = L.moe_s2 + (int64_t)expert * S2_E_STRIDE + (int64_t)(kb * 2) * S2_K_STRIDE + (t16 >> 2) * 64 + r * 8 + (t16 & 3) * 2;
                uint4 wv = ld_w_v4_no256(w_exp);
                uint32_t sv0 = ld_s_u16(s_exp0);
                uint32_t sv1 = ld_s_u16(s_exp0 + S2_K_STRIDE);

                uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
                load_humming_act32_smem(x_row, kb * 2,     q, b00, b01, b10, b11);
                load_humming_act32_smem(x_row, kb * 2 + 1, q, c00, c01, c10, c11);

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                uint32_t sx0 = (sv0 + 0xE6E6u) & 0xFFFFu;
                uint32_t sx1 = (sv1 + 0xE6E6u) & 0xFFFFu;
                humming_mma_group32(
                    wv.x, wv.y,
                    __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1,
                    b00, b01, b10, b11, acc0, acc1, acc2, acc3
                );
                humming_mma_group32(
                    wv.z, wv.w,
                    __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1,
                    c00, c01, c10, c11, acc0, acc1, acc2, acc3
                );
                int r0 = 2 * q;
                if (r0 < cnt) {
                    sm.u.w2_m8.red[kb][r0][t_rel * 16 + r]     = acc0;
                    sm.u.w2_m8.red[kb][r0][t_rel * 16 + r + 8] = acc2;
                }
                if (r0 + 1 < cnt) {
                    sm.u.w2_m8.red[kb][r0 + 1][t_rel * 16 + r]     = acc1;
                    sm.u.w2_m8.red[kb][r0 + 1][t_rel * 16 + r + 8] = acc3;
                }
            }
            __syncthreads();

            const float scale_out = __ldg(L.moe_s2_2 + expert) * 8388608.0f;
            for (int idx = tid; idx < cnt * ncols; idx += BLOCK_THREADS) {
                int row = idx / ncols;
                int col = idx - row * ncols;
                float s = sm.u.w2_m8.red[0][row][col];
                #pragma unroll
                for (int kb = 1; kb < K_BLOCKS_REAL; ++kb) s += sm.u.w2_m8.red[kb][row][col];
                float ex_bf16 = round_bf16_f32(s * scale_out);
                int rte = ld_cg_s32(&rec->tile_route[ti * 8 + row]);
                int tok = ld_cg_s32(&rec->tile_token[ti * 8 + row]);
                float wt = ld_cg_f32(ws.topk_weights + rte);
                sm.u.w2_m8.routed_acc[tok][col] = fmaf(wt, ex_bf16, sm.u.w2_m8.routed_acc[tok][col]);
            }
            __syncthreads();
        }

        for (int idx = tid; idx < M * ncols; idx += BLOCK_THREADS) {
            int m   = idx / ncols;
            int col = idx - m * ncols;
            float routed_bf16 = round_bf16_f32(sm.u.w2_m8.routed_acc[m][col]);
            float sh_f = __bfloat162float(__ushort_as_bfloat16(sm.s_sh_out[m][col]));
            P.y_buf[m][col] = __bfloat16_as_ushort(__float2bfloat16_rn(routed_bf16 + sh_f));
        }
        __syncthreads();
    }

    // ---- Part 3: Direct Per-CTA Lamport NVSwitch AR #2 ----
    prof_mark(LP.prof_ns, 2 + li * 12 + 10);
    lamport_ar_slice<COMM_TP, USE_MAILBOX, MAX_MT>(P, M, col0, ncols);

    wait_cnt_w15(ws.cnt, C_MIXF, epoch);
    if (li == 1) prof_mark(LP.prof_ns, 49);
    load_mhc_mix_f4<MAX_MT>(ws.post_f, ws.comb_f, ws.pre_f, P, M);

    if (li < NUM_DRAFT_LAYERS - 1) {
        seam_post_collapse_slice<true, MAX_MT>(
            P, M, c, col0, ncols, sq_sum_offset(base_epoch, 2 * (li + 1)), C_SQ_A, li + 1, true, false
        );
    } else {
        const int vecs_per_row = ncols >> 3;
        const int total_vecs   = M * vecs_per_row;
        const int ep_sq_off    = sq_sum_offset(base_epoch, 6); // Seam 6: disjoint from Layer 2 FFN seam 5!
        float my_sq[MAX_MT];
        #pragma unroll
        for (int m = 0; m < MAX_MT; ++m) my_sq[m] = 0.0f;

        if (tid < total_vecs) {
            const int m  = tid / vecs_per_row;
            const int v  = tid - m * vecs_per_row;
            const int c8 = v * 8;

            float r_vals[HC][8], xs[8];
            #pragma unroll
            for (int j = 0; j < HC; ++j) {
                unpack_bf16x8(*reinterpret_cast<const uint4*>(&P.X[m][j][c8]), r_vals[j]);
            }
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
            }
            #pragma unroll
            for (int j = 0; j < HC; ++j) unpack_bf16x8(out_w[j], r_vals[j]);

            float p0 = P.pre[m][0], p1 = P.pre[m][1], p2 = P.pre[m][2], p3 = P.pre[m][3];
            float col_f[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                col_f[e] = fmaf(p3, r_vals[3][e], fmaf(p2, r_vals[2][e],
                           fmaf(p1, r_vals[1][e], p0 * r_vals[0][e])));
            }
            uint4 col_w = pack_bf16x8(col_f);

            if (LP.final_norm_w == nullptr) {
                *reinterpret_cast<uint4*>(LP.hidden_out + (int64_t)m * HIDDEN + col0 + c8) = col_w;
            } else {
                *reinterpret_cast<uint4*>(&P.y_buf[m][c8]) = col_w;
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
        }

        if (LP.final_norm_w != nullptr) {
            if constexpr (MAX_MT == 1) {
                if (warp == 0) {
                    float s = warp_sum(my_sq[0]);
                    if (lane == 0) atomicAdd(ws.sq_part + ep_sq_off, s);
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
                    atomicAdd(ws.sq_part + ep_sq_off + tid, tot);
                }
            }
            signal_cnt(ws.mla_arrived, 27, 1u);
            wait_cnt(ws.mla_arrived, 27, static_cast<uint32_t>(GRID_CTAS));

            if (tid < total_vecs) {
                const int m  = tid / vecs_per_row;
                const int c8 = (tid - m * vecs_per_row) * 8;
                float sq = ld_cg_f32(ws.sq_part + ep_sq_off + m);
                float ir = rsqrtf(sq * (1.0f / static_cast<float>(HIDDEN)) + LP.norm_eps);
                float xf[8], wf[8], yf[8];
                unpack_bf16x8(*reinterpret_cast<const uint4*>(&P.y_buf[m][c8]), xf);
                unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(LP.final_norm_w + col0 + c8)), wf);
                #pragma unroll
                for (int e = 0; e < 8; ++e) yf[e] = xf[e] * ir * wf[e];
                *reinterpret_cast<uint4*>(LP.hidden_out + (int64_t)m * HIDDEN + col0 + c8) = pack_bf16x8(yf);
            }
        }
    }
    prof_mark(LP.prof_ns, 2 + li * 12 + 11);
}

} // namespace draft3l

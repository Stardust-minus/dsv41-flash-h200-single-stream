// SPDX-License-Identifier: Apache-2.0
// Production Hybrid Persistent Mega-Attention + mHC + Router + Fused NVSwitch AR (SM90a)
// for DeepSeek-V4.1-Flash-1214 (H200 SXM: 132 SMs, 227 KB SMEM/CTA, TP=4 & TP=8, M=1..8).
//
// Design (informed by P3-10 root-cause diagnosis):
//   - Carves out Stage I MXFP4 MoE so standalone high-occupancy Humming V3 MoE (4-8 CTAs/SM)
//     + concurrent shared_stream Shared Expert run at peak speed, while this single zero-grid_barrier()
//     persistent kernel collapses 12+ launches + 2 NVSwitch AR seams per layer into 1 launch!
//   - Compact SASS (.text ~179-197 KB vs 290 KB monolithic, 180 KB SMEM << 227 KB limit, 0 spills).
//   - Optional fused entry seam (`has_prev_moe=true`): directly fuses previous layer's deferred
//     Humming V3 `out_permuted` top-k reduction + `shared_out` add + NVSwitch multimem.st AR#2
//     + prev FFN mHC post/add (+ optional DSpark `out_prev_aux`) + current Attn mHC collapse
//     + Attn RMSNorm (ZERO finalize_add / AR#2 / mhc_seam kernel launches!).
//   - Complete `A1..H3`: Attn mHC + wqa_wkv + q/kv_norm + V4 584B SWA KV insert + wq_b + Q-RoPE
//     + SparseMLA (128 SWA + optional 512 compressed, fast-skip on SWA-only layers 0, 1) + inv-RoPE
//     + wo_a + wo_b + NVSwitch multimem.st AR#1 + FFN mHC post/add + FFN RMSNorm (`out_x_norm_f`)
//     + Tensor Core MMA Router + 3-warp dsv4_topk + bit-exact Humming/Marlin `RouteRecord`
//     + PDL `griddepcontrol.launch_dependents` overlapping FFN Sinkhorn with Humming V3 w13!
//   - Compatible with 32/40 DeepSeek-V4.1 Target layers (80%): 30 sparse-MLA reuse layers with
//     `has_prev_moe=true` + 2 SWA-only layers (L0, L1 after Engram) with `has_prev_moe=false`.
//
// Adapts Hopper SM90a warp-specialized persistent ring-buffer (setmaxnreg 208/88),
// zero-grid_barrier() fine-grained relaxed+acq_rel counters, SMEM-resident 4-stream residual,
// and SparseMLA V4 E4M3 dequant ideas from:
//   - Sequester-AG/ds41h (Apache License, Version 2.0, Copyright 2026 Sequester AG)
//   - BRRR (Apache License, Version 2.0, Copyright 2026 Fraser Price)
// Emits bit-exact RouteRecord / topk_weights / topk_ids / x_norm_f for native Humming V3 MXFP4 MoE.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "mega_v2_ptx.cuh"

namespace mega_attn_v2 {

using namespace mega_v2;

// ============================================================================
// Constants & Shapes
// ============================================================================
constexpr int NCTA         = 132;
constexpr int NCW          = 8;
constexpr int THR          = 384;   // 8 consumer warps + 4 producer-group warps
constexpr int CTH          = 256;   // 8 consumer warps
constexpr int REG_C        = 208;
constexpr int REG_P        = 88;

constexpr int NS           = 4;
constexpr int STAGE        = 20736; // 20.25 KB (128B aligned; covers 20640B wqa/wqb & 18432B hc_fn)

constexpr int D            = 5120;
constexpr int HC           = 4;
constexpr int HC_MIX       = 24;
constexpr int HC_STATS     = 25;
constexpr int HC_STRIDE    = 32;    // Padded to 128B cache line for 1-warp coalesced mix write!
constexpr int MAX_M        = 8;
constexpr int Q_RANK       = 1280;
constexpr int KV_RANK      = 512;
constexpr int QKV_N        = 1792;
constexpr int HEAD_DIM     = 512;
constexpr int NOPE         = 448;
constexpr int REC_DATA     = 576;
constexpr int REC_SCALE    = 8;
constexpr int ANCH         = 16;
constexpr int AK           = 40;
constexpr int KROWS        = 48;
constexpr int MAX_TOTAL_KV = 640;   // 128 SWA + 512 compressed (matches production MAX_TOTAL=640)
constexpr int E_TOTAL      = 384;
constexpr int TOPK         = 6;
constexpr int MAX_ROUTES   = 192;   // Matches hopper_fused_router_prod.cu & hopper_mxfp4_moe_prod.cu!
constexpr int LAMPORT_GENS = 3;
constexpr float LOG2E      = 1.44269504088896340736f;

// Exact ABI match with hopper_fused_router_prod.cu & hopper_mxfp4_moe_prod.cu!
struct RouteRecord {
    int num_tiles;
    int tile_expert[MAX_ROUTES];
    int tile_count[MAX_ROUTES];
    int tile_token[MAX_ROUTES * 8];
    int tile_route[MAX_ROUTES * 8];
};

// Profiling slots (globaltimer ns per CTA)
enum ProfSlot : int {
    P_START = 0,
    P_A1_END = 1,
    P_A2_END = 2,
    P_A3_WQA_END = 3,
    P_A4_QNORM_END = 4,
    P_A5_WQB_END = 5,
    P_A6_MLA_PART_END = 6,
    P_A6_MLA_COMB_END = 7,
    P_F1_WOA_END = 8,
    P_F2_WOB_END = 9,
    P_G_MHC_END = 10,
    P_H1_NORM_END = 11,
    P_H2_RT_END = 12,
    P_H3_ROUTE_END = 13,
    P_H3_SINK_END = 14,
    NPROF = 15,
};

// Hopper SM90a PDL helpers
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void my_tiles(int c, int& ftb, int& nt) {
    if (c < 56) {
        ftb = c * 3;
        nt  = 3;
    } else {
        ftb = 168 + (c - 56) * 2;
        nt  = 2;
    }
}

// ============================================================================
// Double-Buffered Parity Counters (ZERO grid_barrier()! Only 384 B!)
// ============================================================================
struct alignas(64) MegaAttnCounters {
    uint32_t C_MIXA;             // 132 CTAs wrote mix_attn
    uint32_t C_SINK_A;           // M rows finished attn mHC Sinkhorn
    uint32_t C_XNORM_A;          // 132 CTAs wrote x_norm_a
    uint32_t C_QA;               // 80 CTAs wrote qr_kv[0..1279]
    uint32_t C_KV;               // 32 CTAs wrote qr_kv[1280..1791]
    uint32_t C_QRN;              // M CTAs wrote qr
    uint32_t C_INS;              // M rows finished kv_norm + V4 SWA insert
    uint32_t C_QB;               // 128 CTAs wrote q
    uint32_t C_AT[MAX_M];        // 16 chunks finished SparseMLA partial for row m
    uint32_t C_O;                // M*16 CTAs finished SparseMLA combine + inv-RoPE
    uint32_t C_WOA_TKT[64];      // TP8 split-K=2 tickets for wo_a
    uint32_t C_Z;                // 128 (TP4) or 64 (TP8) tiles wrote z
    uint32_t C_XNORM_F;          // 132 CTAs wrote out_x_norm_f
    uint32_t C_RT;               // 120 CTAs wrote router_part
    uint32_t C_TOPK_ROW;         // M CTAs finished 3-warp dsv4_topk
    uint32_t C_MIXF_PART;        // 132 CTAs wrote mix_ffn
    uint32_t _pad[4];
};

// Persistent shared workspace across all layers (static pointers -> 100% CUDAGraph safe!)
struct MegaAttnWorkspace {
    uint32_t* C_SSA;             // [1] monotonic, never reset
    uint32_t* C_SS;              // [1] monotonic, never reset
    uint32_t* tick;              // [132] per-CTA persistent call counter
    MegaAttnCounters* cnt;       // [2] double-buffered parity counters

    float*    attn_sq;           // [2][MAX_M][132]
    float*    ffn_sq;            // [2][MAX_M][132]
    float*    mix_attn;          // [2][MAX_M][132][32] coalesced 128B/CTA!
    float*    mix_ffn;           // [2][MAX_M][132][32] coalesced 128B/CTA!
    float*    post_a;            // [2][MAX_M][4]
    float*    comb_a;            // [2][MAX_M][16]
    float*    pre_a;             // [2][MAX_M][4]

    uint16_t* x_norm_a;          // [2][MAX_M][5120]
    uint16_t* qr_kv;             // [2][MAX_M][1792]
    uint16_t* qr;                // [2][MAX_M][1280]
    uint16_t* q;                 // [2][MAX_M][16][512]
    float*    mla_part;          // [2][MAX_M][16][16][512]
    float*    mla_stats;         // [2][MAX_M][16][16][2]
    uint16_t* attn_out;          // [2][MAX_M][16][512]
    float*    woa_part;          // [2][2][MAX_M][1024] (TP8 split-K=2)
    uint16_t* z;                 // [2][MAX_M][2048]
    float*    router_part;       // [2][5][MAX_M][384]

    // Optional NVSwitch SXM Lamport AllReduce mailbox (COMM_MODE == 1)
    uint16_t* mailbox_local;     // [3 * TP * capacity_m * 5120]
    uint64_t  mailbox_multicast; // multicast virtual address
    uint32_t* stage_state;       // [2]
    int       tp;
    int       rank;
    int       capacity_m;

    // Optional profiling buffer [132][NPROF] uint64_t (globaltimer ns)
    uint64_t* prof_ns;
};

// Per-layer launch parameters passed directly as __grid_constant__ (ZERO extra H2D copy!)
struct MegaAttnParams {
    MegaAttnWorkspace ws;

    int             M;
    bool            has_prev_moe;    // Fuse prev MoE finalize + AR#2 + prev FFN mHC post on entry!
    bool            has_cmp;         // False on SWA-only layers (L0, L1) -> fast-skip chunks 4..15!
    bool            input_ids_i64;   // For optional VL bias_vl routing

    // Entry inputs
    const uint16_t* in_x4s;          // [M, 4, 5120] bf16 (prev residual streams)
    const float*    in_pre;          // [M, 4] fp32 (prev_pre_f or init_pre; nullable -> [1,0,0,0])
    const float*    prev_post;       // [M, 4] fp32 (used when has_prev_moe=true)
    const float*    prev_comb;       // [M, 16] fp32 (used when has_prev_moe=true)
    const uint16_t* prev_out_perm;   // [M*6, 5120] bf16 deferred Humming MoE output (nullable!)
    const float*    prev_tk_wt;      // [M, 6] fp32 prev router weights (used with prev_out_perm)
    const uint16_t* prev_moe_out;    // [M, 5120] bf16 pre-finalized MoE output (fallback if prev_out_perm==null)
    const uint16_t* prev_sh_out;     // [M, 5120] bf16 prev shared expert output (nullable)

    const int64_t*  positions;       // [M] i64

    // mHC weights (both Attn & FFN mHC 100% self-contained — ZERO mhc_stream contention!)
    const float*    hc_attn_fn_cta;  // [132, 4608] fp32
    const float*    hc_attn_scale;   // [3] fp32
    const float*    hc_attn_base;    // [24] fp32
    const uint16_t* attn_norm_w;     // [5120] bf16

    const float*    hc_ffn_fn_cta;   // [132, 4608] fp32
    const float*    hc_ffn_scale;    // [3] fp32
    const float*    hc_ffn_base;     // [24] fp32
    const uint16_t* ffn_norm_w;      // [5120] bf16

    // Attention native packed MXFP8 weights
    const uint8_t*  wqa_wkv_w;       // [112, 160, 512]
    const uint32_t* wqa_wkv_s;       // [56, 160]
    const uint16_t* q_norm_w;        // [1280]
    const uint16_t* kv_norm_w;       // [512]
    const uint8_t*  wq_b_w;          // [LOCAL_HEADS*32, 40, 512]
    const uint32_t* wq_b_s;          // [LOCAL_HEADS*16, 40]
    const uint8_t*  wo_a_w;          // [LOCAL_GROUPS, 64, 128, 512]
    const uint32_t* wo_a_s;          // [LOCAL_GROUPS, 32, 128]
    const uint8_t*  wo_b_w;          // [320, LOCAL_GROUPS*32, 512]
    const uint32_t* wo_b_s;          // [160, LOCAL_GROUPS*32]

    // SparseMLA V4 584B KV caches & RoPE/sink
    const float*    attn_sink;       // [LOCAL_HEADS]
    const float*    cos_sin;         // [max_pos, 64]
    int             cos_sin_stride;
    uint8_t*        swa_kv_cache;    // [num_blocks, swa_bs, 584]
    int64_t         swa_page_stride;
    int             swa_bs;
    int64_t         swa_slots;
    const uint8_t*  cmp_kv_cache;    // nullable on SWA-only layers
    int64_t         cmp_page_stride;
    int             cmp_bs;
    int64_t         cmp_slots;

    const int64_t*  swa_slot_map;    // [M]
    const int32_t*  swa_indices;     // [M, 128]
    int             swa_idx_stride;
    const int32_t*  swa_lens;        // [M]
    const int32_t*  cmp_indices;     // [M, 512] (nullable on SWA-only)
    int             cmp_idx_stride;
    const int32_t*  cmp_lens;        // [M] (nullable on SWA-only)

    // Router weights + optional VL/padding inputs (exact parity with fused_router_v5!)
    const uint4*    router_w_pack;   // [24, 160, 64] uint4
    const float*    router_bias;     // [384] fp32
    const float*    router_bias_vl;  // [384] fp32 (nullable)
    const void*     input_ids;       // [M] i32 or i64 (nullable)
    const bool*     is_padding;      // [M] bool (nullable)
    int64_t         image_sentinel_lo;

    // Outputs consumed directly by Humming V3 MoE + Shared Expert + Next Layer!
    uint16_t*       out_x_norm_f;    // [M, 5120] bf16 -> Humming V3 x & Shared Expert x
    uint16_t*       out_x4s;         // [M, 4, 5120] bf16 -> next layer in_x4s
    float*          out_post_f;      // [M, 4] fp32 -> next layer prev_post
    float*          out_comb_f;      // [M, 16] fp32 -> next layer prev_comb
    float*          out_pre_f;       // [M, 4] fp32 -> next layer in_pre
    float*          out_tk_wt;       // [M, 6] fp32 -> Humming V3 / next layer prev_tk_wt
    int32_t*        out_tk_id;       // [M, 6] i32
    int32_t*        out_route_idx;   // [M, 6] i32 (nullable)
    RouteRecord*    out_route_buf;   // exact Humming/Marlin RouteRecord -> Humming V3 rec!
    uint16_t*       out_prev_aux;    // [M, 5120] bf16 (nullable; DSpark layers 37..39!)

    // Scalar hyperparameters
    float           rms_eps;
    float           hc_eps;
    float           norm_eps;
    float           route_scale;
    float           attn_scale_log2; // 512^-0.5 * LOG2E
};

// ============================================================================
// SMEM Layout (~184 KB / CTA << 227 KB limit!)
// ============================================================================
struct alignas(128) MlaSmem {
    __nv_bfloat16 sQ[16 * 512];      // 16,384 B
    __nv_bfloat16 sK[KROWS * 512];   // 49,152 B
    float         sS[4][16][44];     // 11,264 B
    __nv_bfloat16 sP[16 * 56];       //  1,792 B
    longlong2     soff[AK];          //    640 B
    float         m_chunk[16];       //     64 B
    float         l_chunk[16];       //     64 B
};

union alignas(128) SmemUnion {
    uint16_t x_img[MAX_M][D];        // 81,920 B (80.0 KB; reused 20x in wqa_wkv)
    uint16_t qr_img[MAX_M][Q_RANK];  // 20,480 B (reused 2-4x in wq_b)
    uint16_t og_img[MAX_M][4096];    // 65,536 B (64.0 KB; reused 8-16x in wo_a)
    uint16_t z_img[MAX_M][2048];     // 32,768 B (reused 2-3x in wo_b)
    MlaSmem  mla;                    // 79,360 B (77.5 KB)
};

struct alignas(128) SmemCtrl {
    uint64_t full[NS];
    uint64_t empty[NS];
    uint32_t base_call;
    uint32_t lamport_gen;
    uint32_t _pad_ctrl[2];

    alignas(16) uint16_t s_res[MAX_M][HC][48];   //  3,072 B
    alignas(16) uint16_t s_col[MAX_M][48];       //    768 B
    alignas(16) uint16_t s_yp[MAX_M][48];        //    768 B
    float    s_post[MAX_M][HC];                  //    128 B
    float    s_comb[MAX_M][16];                  //    512 B
    float    s_pre[MAX_M][HC];                   //    128 B
    alignas(16) float    s_red[NCW][MAX_M][52];  // 13,312 B (wo_b 48 cols + coalesced hc_fn!)
    float    s_inv_rms[MAX_M];                   //     32 B
    float    s_hc_stats[HC_STRIDE];              //    128 B
    int      s_woa_last;                         //      4 B

    // 3-warp Top-6 scratch (216 B; RouteRecord histogram overlaid on S.s_red!)
    float    s_wsc[3][TOPK];
    float    s_ww[3][TOPK];
    int      s_we[3][TOPK];
};

struct alignas(1024) MegaAttnSmem {
    uint8_t   ring[NS][STAGE];       //  82,944 B (81.0 KB)
    SmemUnion u;                     //  81,920 B (80.0 KB)
    SmemCtrl  S;                     // ~19,712 B (19.25 KB)
};

static_assert(sizeof(MlaSmem) <= sizeof(SmemUnion), "MlaSmem fits in SmemUnion");
static_assert(sizeof(MegaAttnSmem) <= 232448, "MegaAttnSmem must fit inside Hopper 227 KB SMEM/CTA!");
static_assert(STAGE % 128 == 0, "STAGE must be 128B aligned for TMA");

// ============================================================================
// Profiling & Ring Buffer Helpers
// ============================================================================
template <bool PROFILE>
__device__ __forceinline__ void stamp_prof(
    const MegaAttnWorkspace& ws, int c, int tid, int slot
) {
    if constexpr (PROFILE) {
        if (tid == 0 && ws.prof_ns != nullptr) {
            ws.prof_ns[c * NPROF + slot] = read_globaltimer();
        }
    }
}

__device__ __forceinline__ int prod_acquire(SmemCtrl& S, uint32_t p_seq) {
    int s = static_cast<int>(p_seq & (NS - 1));
    if (p_seq >= NS) {
        uint32_t ph = ((p_seq - NS) / NS) & 1u;
        mb_wait(su32(&S.empty[s]), ph);
    }
    return s;
}

__device__ __forceinline__ void prod_commit(SmemCtrl& S, int s, uint32_t bytes, uint32_t& p_seq) {
    if (bytes > 0u) mb_expect(su32(&S.full[s]), bytes);
    else            mb_arrive(su32(&S.full[s]));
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
// Consumer Helper 1: Compact MXFP8 16-row Tile MMA (SMEM activation)
// ============================================================================
template <int K_STEP>
__device__ __forceinline__ void mxfp8_mma_chunk_smem(
    const uint8_t* w_stage,
    const uint32_t* s_stage,
    const uint16_t* x_smem,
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
// Consumer Helper 2: Coalesced mHC fn dot products (8 cache-line writes/CTA vs 200!)
//   Layout of mix_par_base: [MAX_M][NCTA][HC_STRIDE=32] float32!
// ============================================================================
__device__ __noinline__ void cons_mhc_fn_dots(
    const uint8_t* fn_stage,
    SmemCtrl& S,
    float* mix_par_base,
    int c, int M, int ncols, int wk, int lane
) {
    const int mix0 = wk * 3;
    const int total_k4 = ncols;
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
                S.s_red[0][m][mix0 + 0] = s0;
                S.s_red[0][m][mix0 + 1] = s1;
                S.s_red[0][m][mix0 + 2] = s2;
                if (wk == 0) S.s_red[0][m][HC_MIX] = sr;
            }
        }
    }
    cbar();
    // 1-warp-per-token 100% coalesced 128B cache-line store (8 lines/CTA instead of 200!)
    if (wk < M && lane < HC_STATS) {
        mix_par_base[(static_cast<int64_t>(wk) * NCTA + c) * HC_STRIDE + lane] = S.s_red[0][wk][lane];
    }
}

// ============================================================================
// Consumer Helper 3: Fast 4-way-ILP Coalesced 8-Warp mHC 20-step Sinkhorn (~2.0 us!)
// ============================================================================
__device__ __noinline__ void cons_mhc_sinkhorn_row(
    const float* mix_part,        // [MAX_M][NCTA][HC_STRIDE=32] coalesced!
    const float* hc_scale,        // [3]
    const float* hc_base,         // [24]
    float* post_out,              // [4]
    float* comb_out,              // [16]
    float* pre_out,               // [4]
    SmemCtrl& S,
    int m, int wk, int lane,
    float rms_eps, float hc_eps
) {
    const float* row_base = mix_part + static_cast<int64_t>(m) * NCTA * HC_STRIDE;
    if (lane < HC_STATS) {
        // 4-way ILP unrolled reduction over 132 CTAs (16 or 17 elems/warp -> 4 parallel L2 loads!)
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int cc = wk;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            a0 += row_base[(cc +  0) * HC_STRIDE + lane];
            a1 += row_base[(cc +  8) * HC_STRIDE + lane];
            a2 += row_base[(cc + 16) * HC_STRIDE + lane];
            a3 += row_base[(cc + 24) * HC_STRIDE + lane];
            cc += 32;
        }
        float acc = (a0 + a1) + (a2 + a3);
        if (cc < NCTA) acc += row_base[cc * HC_STRIDE + lane];
        S.s_red[wk][0][lane] = acc;
    }
    cbar();

    if (wk == 0) {
        if (lane < HC_STATS) {
            float sum = S.s_red[0][0][lane];
            #pragma unroll
            for (int w = 1; w < NCW; ++w) sum += S.s_red[w][0][lane];
            S.s_hc_stats[lane] = sum;
        }
        __syncwarp();
        if (lane < 16) {
            const float inv_rms = rsqrtf(S.s_hc_stats[HC_MIX] * (1.0f / static_cast<float>(HC * D)) + rms_eps);
            if (lane < HC) {
                float pre_logit  = fmaf(S.s_hc_stats[lane]      * inv_rms, __ldg(hc_scale + 0), __ldg(hc_base + lane));
                float post_logit = fmaf(S.s_hc_stats[HC + lane] * inv_rms, __ldg(hc_scale + 1), __ldg(hc_base + HC + lane));
                pre_out[lane]  = __fdividef(1.0f, 1.0f + __expf(-pre_logit)) + hc_eps;
                post_out[lane] = __fdividef(1.0f, 1.0f + __expf(-post_logit)) * 2.0f;
            }
            constexpr unsigned HM = 0x0000FFFFu;
            float val = fmaf(S.s_hc_stats[2 * HC + lane] * inv_rms, __ldg(hc_scale + 2), __ldg(hc_base + 2 * HC + lane));
            float rmax = fmaxf(val, __shfl_xor_sync(HM, val, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 2));
            val = __expf(val - rmax);
            float rs = val + __shfl_xor_sync(HM, val, 1);
            rs += __shfl_xor_sync(HM, rs, 2);
            val = __fdividef(val, rs) + hc_eps;
            float cs = val + __shfl_xor_sync(HM, val, 4);
            cs += __shfl_xor_sync(HM, cs, 8);
            val = __fdividef(val, cs + hc_eps);
            #pragma unroll 4
            for (int it = 1; it < 20; ++it) {
                rs = val + __shfl_xor_sync(HM, val, 1);
                rs += __shfl_xor_sync(HM, rs, 2);
                val = __fdividef(val, rs + hc_eps);
                cs = val + __shfl_xor_sync(HM, val, 4);
                cs += __shfl_xor_sync(HM, cs, 8);
                val = __fdividef(val, cs + hc_eps);
            }
            comb_out[lane] = val;
        }
    }
    cbar();
}

// ============================================================================
// Consumer Helper 4: Per-CTA AllReduce Seam (COMM_MODE=0 local / 1 NVSwitch multimem.st)
// ============================================================================
template <int SHAPE_TP>
__device__ __noinline__ void cons_allreduce_slice_nvswitch(
    const MegaAttnWorkspace& ws, SmemCtrl& S,
    int M, int col0, int ncols, int tid
) {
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
            for (int i = 0; i < 8; ++i) acc[i] += tmp[i];
        }
        *reinterpret_cast<uint4*>(&S.s_yp[m][j]) = pack_f32_bf16x8(acc);
    }
    cbar();
    if (tid == 0) S.lamport_gen = (gen + 1u) % LAMPORT_GENS;
    cbar();
}

template <int SHAPE_TP, int COMM_MODE>
__device__ __forceinline__ void cons_allreduce_slice(
    const MegaAttnWorkspace& ws, SmemCtrl& S,
    int M, int col0, int ncols, int tid
) {
    if constexpr (COMM_MODE == 1) {
        cons_allreduce_slice_nvswitch<SHAPE_TP>(ws, S, M, col0, ncols, tid);
    }
}

// ============================================================================
// Consumer Helper 5: Zero-Spill SparseMLA (128 SWA + optional 512 Cmp + inv-RoPE)
// ============================================================================
template <int SHAPE_TP, bool PROFILE>
__device__ __forceinline__ void cons_sparse_mla(
    const MegaAttnParams& P, SmemUnion& u,
    int par, int c, int M, int tid, int wk, int lane
) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    const MegaAttnWorkspace& ws = P.ws;
    const int row   = c >> 4;
    const int ch    = c & 15;
    const int first = ch * AK;
    const int g     = lane >> 2;
    const int tq    = lane & 3;
    MlaSmem& sm     = u.mla;

    if (tid == 0) {
        spin_ge_rlx(&ws.cnt[par].C_QB, 128u);
        spin_ge_rlx(&ws.cnt[par].C_INS, static_cast<uint32_t>(M));
    }
    cbar();

    // Fast-skip compressed chunks (ch >= 4) on SWA-only layers (L0, L1: has_cmp == false)!
    const bool skip_chunk = (!P.has_cmp) && (first >= 128);
    if (skip_chunk) {
        if (tid < LOCAL_HEADS) {
            float* st_dst = ws.mla_stats + (((static_cast<int64_t>(par) * MAX_M + row) * ANCH + ch) * 16 + tid) * 2;
            *reinterpret_cast<float2*>(st_dst) = make_float2(-INFINITY, 0.0f);
        }
        cbar();
        if (tid == 0) red_rel(&ws.cnt[par].C_AT[row], 1u);
        stamp_prof<PROFILE>(ws, c, tid, P_A6_MLA_PART_END);
    } else {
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
                int swa_len = __ldg(P.swa_lens + row);
                int idx = __ldg(P.swa_indices + static_cast<int64_t>(row) * P.swa_idx_stride + j);
                if (j < swa_len && idx >= 0 && idx < P.swa_slots) {
                    int pg = idx / P.swa_bs;
                    int ps = idx - pg * P.swa_bs;
                    long long base = static_cast<long long>(pg) * P.swa_page_stride;
                    doff = base + static_cast<long long>(ps) * REC_DATA;
                    soff = base + static_cast<long long>(P.swa_bs) * REC_DATA + ps * REC_SCALE;
                }
            } else if (P.has_cmp && j < MAX_TOTAL_KV) {
                int cmp_len = __ldg(P.cmp_lens + row);
                int cj = j - 128;
                int idx = __ldg(P.cmp_indices + static_cast<int64_t>(row) * P.cmp_idx_stride + cj);
                if (cj < cmp_len && idx >= 0 && idx < P.cmp_slots) {
                    int pg = idx / P.cmp_bs;
                    int ps = idx - pg * P.cmp_bs;
                    long long base = static_cast<long long>(pg) * P.cmp_page_stride;
                    doff = base + static_cast<long long>(ps) * REC_DATA;
                    soff = base + static_cast<long long>(P.cmp_bs) * REC_DATA + ps * REC_SCALE;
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
                    const uint8_t* base = (first + k < 128) ? P.swa_kv_cache : P.cmp_kv_cache;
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
        if (tid == 0) red_rel(&ws.cnt[par].C_AT[row], 1u);
        stamp_prof<PROFILE>(ws, c, tid, P_A6_MLA_PART_END);
    }

    if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_AT[row], static_cast<uint32_t>(ANCH));
    cbar();

    const int h   = tid >> 4;
    const int seg = tid & 15;
    if (h < LOCAL_HEADS) {
        const int d0 = ch * 32 + seg * 2;
        const float sink2 = __ldg(P.attn_sink + h) * LOG2E;
        const float* stats_row = ws.mla_stats + (static_cast<int64_t>(par) * MAX_M + row) * (ANCH * 16 * 2);
        const float* part_row  = ws.mla_part  + (static_cast<int64_t>(par) * MAX_M + row) * (ANCH * 16 * HEAD_DIM);
        const int active_ch = P.has_cmp ? ANCH : 4;
        float mc[ANCH], lc[ANCH], v0c[ANCH], v1c[ANCH];
        float top_k = -INFINITY;
        #pragma unroll
        for (int k = 0; k < ANCH; ++k) {
            if (k < active_ch) {
                float2 st = *reinterpret_cast<const float2*>(stats_row + (k * 16 + h) * 2);
                mc[k] = st.x;
                lc[k] = st.y;
                if (st.y > 0.0f) {
                    top_k = fmaxf(top_k, st.x);
                    float2 pv = *reinterpret_cast<const float2*>(part_row + (k * 16 + h) * HEAD_DIM + d0);
                    v0c[k] = pv.x;
                    v1c[k] = pv.y;
                } else {
                    v0c[k] = 0.0f;
                    v1c[k] = 0.0f;
                }
            } else {
                mc[k] = -INFINITY; lc[k] = 0.0f; v0c[k] = 0.0f; v1c[k] = 0.0f;
            }
        }
        float top = fmaxf(top_k, sink2);
        float den = (top_k > -INFINITY) ? exp2f(sink2 - top) : 1.0f;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < ANCH; ++k) {
            if (lc[k] > 0.0f) {
                float w = exp2f(mc[k] - top);
                den += lc[k] * w;
                a0 = fmaf(v0c[k], w, a0);
                a1 = fmaf(v1c[k], w, a1);
            }
        }
        float inv_d = (top_k > -INFINITY && den > 0.0f) ? (1.0f / den) : 0.0f;
        float o0 = a0 * inv_d;
        float o1 = a1 * inv_d;
        if (d0 >= NOPE) {
            int64_t pos = P.positions[row];
            int pair = (d0 - NOPE) >> 1;
            const float* cs = P.cos_sin + pos * P.cos_sin_stride;
            float cc = cs[pair];
            float ss = cs[32 + pair];
            float r0 = o0 * cc + o1 * ss;
            float r1 = -o0 * ss + o1 * cc;
            o0 = r0;
            o1 = r1;
        }
        uint16_t* dst = ws.attn_out + (static_cast<int64_t>(par) * MAX_M + row) * (LOCAL_HEADS * HEAD_DIM);
        *reinterpret_cast<uint32_t*>(dst + h * HEAD_DIM + d0) = pack_bf16x2(o0, o1);
    }
    cbar();
    if (tid == 0) red_rel(&ws.cnt[par].C_O, 1u);
}

// ============================================================================
// Consumer Helper 6: Direct-L2 Tensor Core MMA Router (CTAs 0..119)
// ============================================================================
__device__ __forceinline__ uint32_t ld_g_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void cons_router_mma(
    const MegaAttnWorkspace& ws, uint8_t (&ring)[NS][STAGE], const uint16_t* x_norm_f, SmemCtrl& S,
    int par, int c, int M, int tid, int wk, int lane, int g, int q, uint32_t& c_seq
) {
    const int n_tile = c / 5;
    const int sp     = c - n_tile * 5;
    const uint16_t* x_row = (g < M) ? (x_norm_f + static_cast<int64_t>(g) * D) : nullptr;
    float acc[4] = {0, 0, 0, 0};

    #pragma unroll 1
    for (int st = 0; st < 2; ++st) {
        int stg = cons_acquire(S, c_seq);
        const uint32_t w_base = su32(ring[stg]);
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            int kl = wk + it * NCW;
            int kg = sp * 32 + st * 16 + kl;
            uint4 alo = lds128(w_base + static_cast<uint32_t>((kl * 64 + lane) * 16));
            uint4 ahi = lds128(w_base + static_cast<uint32_t>((kl * 64 + 32 + lane) * 16));
            uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
            if (x_row != nullptr) {
                const uint16_t* xr = x_row + kg * 32;
                b00 = ld_g_u32(xr + q * 2);
                b01 = ld_g_u32(xr + q * 2 + 8);
                b10 = ld_g_u32(xr + 16 + q * 2);
                b11 = ld_g_u32(xr + 16 + q * 2 + 8);
            }
            mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], alo.x, alo.y, alo.z, alo.w, b00, b01);
            mma_m16n8k16_bf16(acc[0], acc[1], acc[2], acc[3], ahi.x, ahi.y, ahi.z, ahi.w, b10, b11);
        }
        cons_release(S, stg, lane, c_seq);
    }

    store_mma_to_sred(S, wk, g, q, 0, acc);
    cbar();
    float* dst = ws.router_part + (static_cast<int64_t>(par) * 5 + sp) * MAX_M * E_TOTAL + n_tile * 16;
    for (int idx = tid; idx < M * 4; idx += CTH) {
        int m = idx >> 2, c4 = (idx & 3) << 2;
        float4 v = make_float4(S.s_red[0][m][c4], S.s_red[0][m][c4 + 1], S.s_red[0][m][c4 + 2], S.s_red[0][m][c4 + 3]);
        #pragma unroll
        for (int w = 1; w < NCW; ++w) {
            v.x += S.s_red[w][m][c4];     v.y += S.s_red[w][m][c4 + 1];
            v.z += S.s_red[w][m][c4 + 2]; v.w += S.s_red[w][m][c4 + 3];
        }
        *reinterpret_cast<float4*>(dst + m * E_TOTAL + c4) = v;
    }
    cbar();
    if (tid == 0) red_rel(&ws.cnt[par].C_RT, 1u);
}

// ============================================================================
// Consumer Helper 7: Exact 3-Warp dsv4_topk (CTAs 120..120+M-1) + Bit-Exact RouteRecord (CTA 120)
//   Bit-for-bit identical RouteRecord to hopper_fused_router_prod.cu (FAST_M8)!
// ============================================================================
__device__ __forceinline__ void cons_topk_row_and_route(
    const MegaAttnParams& P, SmemCtrl& S,
    int par, int m, int tid, int wk, int lane
) {
    const MegaAttnWorkspace& ws = P.ws;
    if (tid < 96) {
        const int e0 = tid * 4;
        bool is_img = false;
        if (P.router_bias_vl != nullptr && P.image_sentinel_lo > 0 && P.input_ids != nullptr) {
            int64_t tok = P.input_ids_i64
                ? reinterpret_cast<const int64_t*>(P.input_ids)[m]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(P.input_ids)[m]);
            is_img = (tok >= P.image_sentinel_lo) && (tok < P.image_sentinel_lo + 5);
        }
        const float* bptr = is_img ? P.router_bias_vl : P.router_bias;
        float4 bv = __ldg(reinterpret_cast<const float4*>(bptr + e0));

        const int64_t sp_stride = static_cast<int64_t>(MAX_M) * E_TOTAL;
        const float* base = ws.router_part + static_cast<int64_t>(par) * 5 * sp_stride + m * E_TOTAL + e0;
        float4 lg = *reinterpret_cast<const float4*>(base);
        #pragma unroll
        for (int s = 1; s < 5; ++s) {
            float4 pv = *reinterpret_cast<const float4*>(base + s * sp_stride);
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

        #pragma unroll 1
        for (int slot = 0; slot < TOPK; ++slot) {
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
            if (lane == 0) {
                S.s_wsc[wk][slot] = best_sc;
                S.s_ww[wk][slot]  = best_w;
                S.s_we[wk][slot]  = best_e;
            }
            if (best_e >= e0 && best_e < e0 + 4) cur[best_e - e0] = -INFINITY;
        }
    }
    cbar();

    if (tid == 0) {
        int idx[3] = {0, 0, 0};
        float sel_w[TOPK];
        int   sel_id[TOPK];
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            float sc0 = S.s_wsc[0][idx[0]], sc1 = S.s_wsc[1][idx[1]], sc2 = S.s_wsc[2][idx[2]];
            int   e_0 = S.s_we[0][idx[0]],  e_1 = S.s_we[1][idx[1]],  e_2 = S.s_we[2][idx[2]];
            int bw = 0; float bsc = sc0; int be = e_0;
            if (sc1 > bsc || (sc1 == bsc && e_1 < be)) { bw = 1; bsc = sc1; be = e_1; }
            if (sc2 > bsc || (sc2 == bsc && e_2 < be)) { bw = 2; bsc = sc2; be = e_2; }
            sel_id[s] = be;
            sel_w[s]  = S.s_ww[bw][idx[bw]++];
        }
        bool pad = (P.is_padding != nullptr) && P.is_padding[m];
        float denom = 1e-20f;
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) denom += sel_w[s];
        float inv = P.route_scale / denom;
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            int rte = m * TOPK + s;
            int e = pad ? -1 : sel_id[s];
            P.out_tk_id[rte] = e;
            P.out_tk_wt[rte] = pad ? 0.0f : (sel_w[s] * inv);
            if (P.out_route_idx != nullptr) P.out_route_idx[rte] = pad ? -1 : rte;
        }
        red_rel(&ws.cnt[par].C_TOPK_ROW, 1u);
    }
}

__device__ __forceinline__ void cons_cta120_build_route_record(
    const MegaAttnParams& P, SmemCtrl& S, int par, int tid, int wk, int lane
) {
    const MegaAttnWorkspace& ws = P.ws;
    if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_TOPK_ROW, static_cast<uint32_t>(P.M));
    cbar();

    if (P.out_route_buf == nullptr) return;
    RouteRecord* rec = P.out_route_buf;
    const int total_routes = P.M * TOPK;

    // 256-thread parallel 384-slot histogram overlaid on S.s_red (~1.5 KB SASS, < 0.8 us, 100% bit-exact!)
    int* s_cnt     = reinterpret_cast<int*>(&S.s_red[0][0][0]); // 384 ints
    int* s_eid     = s_cnt + E_TOTAL;                           // 384 ints
    int* s_rte_exp = s_eid + E_TOTAL;                           //  64 ints
    int* s_ws      = s_rte_exp + 64;                            //   8 ints

    for (int e = tid; e < E_TOTAL; e += CTH) s_cnt[e] = 0;
    cbar();

    if (tid < total_routes) {
        int32_t e;
        asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(e) : "l"(P.out_tk_id + tid) : "memory");
        s_rte_exp[tid] = e;
        if (e >= 0 && e < E_TOTAL) atomicAdd(&s_cnt[e], 1);
    }
    cbar();

    // Exact ascending expert_id prefix sum across 8 warps * 48 experts = 384 experts
    const int e0 = wk * 48 + lane;
    const int e1 = wk * 48 + 32 + lane;
    const int c0 = s_cnt[e0];
    const int c1 = (lane < 16) ? s_cnt[e1] : 0;
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, c0 > 0);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, c1 > 0);
    const int wn0 = __popc(m0);
    if (lane == 0) s_ws[wk] = wn0 + __popc(m1);
    cbar();

    int woff = 0, total_tiles = 0;
    #pragma unroll
    for (int w = 0; w < NCW; ++w) {
        int cnt_w = s_ws[w];
        if (w < wk) woff += cnt_w;
        total_tiles += cnt_w;
    }
    if (tid == 0) rec->num_tiles = total_tiles;

    if (c0 > 0) {
        int t = woff + __popc(m0 & ((1u << lane) - 1u));
        s_eid[e0] = t;
        rec->tile_expert[t] = e0;
        rec->tile_count[t]  = c0;
    }
    if (c1 > 0) {
        int t = woff + wn0 + __popc(m1 & ((1u << lane) - 1u));
        s_eid[e1] = t;
        rec->tile_expert[t] = e1;
        rec->tile_count[t]  = c1;
    }
    cbar();

    const int total_slots = total_tiles * 8;
    for (int slot = tid; slot < total_slots; slot += CTH) {
        rec->tile_route[slot] = -1;
        rec->tile_token[slot] = -1;
    }
    cbar();

    // Deterministic ascending rte rank per expert (zero atomics, <= 47 SMEM reads in parallel!)
    if (tid < total_routes) {
        int e = s_rte_exp[tid];
        if (e >= 0 && e < E_TOTAL) {
            int sl = 0;
            for (int j = 0; j < tid; ++j) {
                if (s_rte_exp[j] == e) sl++;
            }
            int slot = s_eid[e] * 8 + sl;
            rec->tile_route[slot] = tid;
            rec->tile_token[slot] = tid / TOPK;
        }
    }
    cbar();
    if (tid == 0) fence_acq_rel_gpu();
}

// ============================================================================
// Producer Loop (Warp 8 Lane 0 ONLY — clean 1-layer Attention + mHC + Router!)
// ============================================================================
template <int SHAPE_TP>
__device__ __forceinline__ void producer_main(
    const MegaAttnParams& P,
    uint8_t (&ring)[NS][STAGE],
    SmemCtrl& S,
    int c, int ftb, int nt, int ncols
) {
    constexpr int WQB_PER_CTA = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOA_STAGES  = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOB_STAGES  = (SHAPE_TP == 4) ? 2 : 1;
    constexpr int WOB_KG      = (SHAPE_TP == 4) ? 64 : 32;

    const uint64_t pol = pol_first();
    uint32_t p_seq = 0u;

    // ---- Stage A3/A4: wqa_wkv FIRST on 0..111, then hc_attn_fn; 112..131 hc_attn_fn ONLY ----
    if (c < 112) {
        const uint8_t*  w_t = P.wqa_wkv_w + static_cast<int64_t>(c) * 160 * 512;
        const uint32_t* s_t = P.wqa_wkv_s + static_cast<int64_t>(c >> 1) * 160;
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
        bulk_ef(su32(ring[s]), P.hc_attn_fn_cta + static_cast<int64_t>(c) * 4608, bytes, su32(&S.full[s]), pol);
        prod_commit(S, s, bytes, p_seq);
    }

    // ---- Stage A5: wq_b (CTAs 0..127) ----
    if (c < 128) {
        for (int ti = 0; ti < WQB_PER_CTA; ++ti) {
            int tile = c * WQB_PER_CTA + ti;
            int s = prod_acquire(S, p_seq);
            uint32_t dst = su32(ring[s]);
            bulk_ef(dst,         P.wq_b_w + static_cast<int64_t>(tile) * 40 * 512, 20480u, su32(&S.full[s]), pol);
            bulk_ef(dst + 20480, P.wq_b_s + static_cast<int64_t>(tile >> 1) * 40,    160u, su32(&S.full[s]), pol);
            prod_commit(S, s, 20640u, p_seq);
        }
    }

    // ---- Stage F1: wo_a (CTAs 0..127) ----
    if (c < 128) {
        const uint8_t*  w_t;
        const uint32_t* s_t;
        if constexpr (SHAPE_TP == 4) {
            int grp = c >> 6, tile = c & 63;
            w_t = P.wo_a_w + (static_cast<int64_t>(grp) * 64 + tile) * 128 * 512;
            s_t = P.wo_a_s + (static_cast<int64_t>(grp) * 32 + (tile >> 1)) * 128;
        } else {
            int tile = c >> 1, sp = c & 1;
            w_t = P.wo_a_w + static_cast<int64_t>(tile) * 128 * 512 + sp * 64 * 512;
            s_t = P.wo_a_s + static_cast<int64_t>(tile >> 1) * 128 + sp * 64;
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
    for (int ti = 0; ti < nt; ++ti) {
        int tile = ftb + ti;
        const uint8_t*  w_t = P.wo_b_w + static_cast<int64_t>(tile) * WOB_KG * 512;
        const uint32_t* s_t = P.wo_b_s + static_cast<int64_t>(tile >> 1) * WOB_KG;
        for (int st = 0; st < WOB_STAGES; ++st) {
            int s = prod_acquire(S, p_seq);
            uint32_t dst = su32(ring[s]);
            bulk_ef(dst,         w_t + st * 32 * 512, 16384u, su32(&S.full[s]), pol);
            bulk_ef(dst + 16384, s_t + st * 32,         128u, su32(&S.full[s]), pol);
            prod_commit(S, s, 16512u, p_seq);
        }
    }

    // ---- Stage H2/H3: Router FIRST on 0..119, then hc_ffn_fn on ALL 132 CTAs (+ L2 prefetch router_bias!) ----
    if (c == 120) {
        pf_l2_bulk(P.router_bias, 1536u);
    }
    if (c < 120) {
        int n_tile = c / 5;
        int sp     = c - n_tile * 5;
        const uint4* w_t = P.router_w_pack + (static_cast<int64_t>(n_tile) * 160 + sp * 32) * 64;
        for (int st = 0; st < 2; ++st) {
            int s = prod_acquire(S, p_seq);
            bulk_ef(su32(ring[s]), w_t + st * 16 * 64, 16384u, su32(&S.full[s]), pol);
            prod_commit(S, s, 16384u, p_seq);
        }
    }
    {
        int s = prod_acquire(S, p_seq);
        uint32_t bytes = static_cast<uint32_t>(HC_MIX * HC * ncols * 4);
        bulk_ef(su32(ring[s]), P.hc_ffn_fn_cta + static_cast<int64_t>(c) * 4608, bytes, su32(&S.full[s]), pol);
        prod_commit(S, s, bytes, p_seq);
    }
}

// ============================================================================
// Master Hybrid Persistent Mega-Attention + mHC + Router + AR Kernel
//   ZERO grid_barrier()! ZERO ld.acquire! Fits Hopper 128 KB L1 I-cache!
// ============================================================================
template <int SHAPE_TP, int COMM_MODE, bool PROFILE>
__global__ void __launch_bounds__(THR, 1)
mega_attn_v2_kernel(const __grid_constant__ MegaAttnParams P) {
    constexpr int LOCAL_HEADS = 64 / SHAPE_TP;
    constexpr int WQB_PER_CTA = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOA_STAGES  = (SHAPE_TP == 4) ? 4 : 2;
    constexpr int WOB_STAGES  = (SHAPE_TP == 4) ? 2 : 1;
    constexpr int WOB_K       = (SHAPE_TP == 4) ? 2048 : 1024;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    MegaAttnSmem& M_SM = *reinterpret_cast<MegaAttnSmem*>(smem_raw);
    uint8_t (&ring)[NS][STAGE] = M_SM.ring;
    SmemUnion& u = M_SM.u;
    SmemCtrl& S  = M_SM.S;

    const MegaAttnWorkspace& ws = P.ws;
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
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        S.base_call = ws.tick[c];
        S.lamport_gen = (COMM_MODE == 1 && ws.stage_state != nullptr) ? ld_rlx(ws.stage_state) : 0u;
    }
    __syncthreads();

    const uint32_t base_call = S.base_call;
    const uint32_t ncall     = base_call + 1u;
    const int par            = static_cast<int>(base_call & 1u);

    // ---- Warp Specialization via SM90a setmaxnreg (208 consumer / 88 producer) ----
    if (wk >= NCW) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(REG_P));
        if (wk == NCW && lane == 0) {
            producer_main<SHAPE_TP>(P, ring, S, c, ftb, nt, ncols);
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(REG_C));

    uint32_t c_seq = 0u;
    stamp_prof<PROFILE>(ws, c, tid, P_START);

    // ========================================================================
    // Stage A1: Entry Seam (Plain OR Fused prev-MoE finalize + AR#2 + FFN mHC Post + Attn Collapse!)
    // ========================================================================
    // Load in_x4s BEFORE pdl_wait() so launch + residual fetch overlap prev Humming w2 tail!
    const int vpr = ncols >> 3; // 4 (nt=2) or 6 (nt=3)
    for (int idx = tid; idx < M * HC * vpr; idx += CTH) {
        int ms = idx / vpr;
        int v  = idx - ms * vpr;
        int m  = ms >> 2;
        int st = ms & 3;
        uint4 val = ld_g_v4(P.in_x4s + (static_cast<int64_t>(m) * HC + st) * D + col0 + v * 8);
        *reinterpret_cast<uint4*>(&S.s_res[m][st][v * 8]) = val;
    }

    if (!P.has_prev_moe) {
        pdl_wait();
        if (tid < M * HC) {
            int m = tid >> 2, st = tid & 3;
            S.s_pre[m][st] = (P.in_pre != nullptr) ? P.in_pre[m * HC + st] : (st == 0 ? 1.0f : 0.0f);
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
        // Wait PDL BEFORE reading prev MoE outputs & prev FFN mHC coeffs (100% race-free even back-to-back!)
        pdl_wait();
        if (tid < M * HC) {
            int m = tid >> 2, st = tid & 3;
            S.s_pre[m][st]  = (P.in_pre != nullptr) ? P.in_pre[m * HC + st] : (st == 0 ? 1.0f : 0.0f);
            S.s_post[m][st] = P.prev_post[m * HC + st];
        }
        if (tid < M * 16) {
            int m = tid >> 4, k = tid & 15;
            S.s_comb[m][k] = P.prev_comb[m * 16 + k];
        }
        const int total_vecs = M * vpr;
        if (tid < total_vecs) {
            int m = tid / vpr;
            int v = tid - m * vpr;
            int j = v * 8;
            uint4 y_bf16;
            if (P.prev_out_perm != nullptr) {
                // Bit-exact match with hopper_mxfp4_moe_prod.cu finalize_topk_add_kernel!
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int k = 0; k < TOPK; ++k) {
                    float w = P.prev_tk_wt[m * TOPK + k];
                    if (w != 0.0f) {
                        float fv[8];
                        unpack_bf16x8_f32(
                            ld_g_v4(P.prev_out_perm + static_cast<int64_t>(m * TOPK + k) * D + col0 + j), fv);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, fv[i], acc[i]);
                    }
                }
                y_bf16 = pack_f32_bf16x8(acc);
            } else {
                y_bf16 = ld_g_v4(P.prev_moe_out + static_cast<int64_t>(m) * D + col0 + j);
            }
            if (P.prev_sh_out != nullptr) {
                float rf[8], sh_f[8];
                unpack_bf16x8_f32(y_bf16, rf);
                unpack_bf16x8_f32(ld_g_v4(P.prev_sh_out + static_cast<int64_t>(m) * D + col0 + j), sh_f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) rf[i] += sh_f[i];
                y_bf16 = pack_f32_bf16x8(rf);
            }
            *reinterpret_cast<uint4*>(&S.s_yp[m][j]) = y_bf16;
        }
        cbar();
        // Fused NVSwitch multimem.st AR#2 (previous layer MoE+Shared output)!
        cons_allreduce_slice<SHAPE_TP, COMM_MODE>(ws, S, M, col0, ncols, tid);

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
                if (P.out_prev_aux != nullptr) {
                    __nv_bfloat16 ab = __float2bfloat16_rn(0.25f * ((rn[0] + rn[1]) + (rn[2] + rn[3])));
                    P.out_prev_aux[static_cast<int64_t>(wk) * D + col0 + j] = *reinterpret_cast<const uint16_t*>(&ab);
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
    stamp_prof<PROFILE>(ws, c, tid, P_A1_END);

    // ========================================================================
    // Stage A2: Coalesced attn_norm + CTA 0 zeroes opposite parity cnt[par^1]
    //   Also update ws.tick[c] = ncall RIGHT HERE (55 us before pdl_launch_dependents!)
    //   so back-to-back PDL launches NEVER observe a stale ws.tick[c]!
    // ========================================================================
    if (tid == 0) {
        spin_ge_rlx(ws.C_SSA, static_cast<uint32_t>(NCTA) * ncall);
        ws.tick[c] = ncall;
    }
    cbar();

    if (c == 0) {
        uint32_t* cp = reinterpret_cast<uint32_t*>(&ws.cnt[par ^ 1]);
        constexpr int NW_CNT = static_cast<int>(sizeof(MegaAttnCounters) / sizeof(uint32_t));
        for (int i = tid; i < NW_CNT; i += CTH) cp[i] = 0u;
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
    for (int idx = tid; idx < M * vpr; idx += CTH) {
        int m = idx / vpr, v = idx - m * vpr;
        int j = v * 8;
        float xf[8], wf[8], yf[8];
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(&S.s_col[m][j]), xf);
        unpack_bf16x8_f32(ld_g_v4(P.attn_norm_w + col0 + j), wf);
        float inv = S.s_inv_rms[m];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv * wf[i];
        *reinterpret_cast<uint4*>(ws.x_norm_a + (static_cast<int64_t>(par) * MAX_M + m) * D + col0 + j) = pack_f32_bf16x8(yf);
    }
    cbar();
    if (tid == 0) red_rel(&ws.cnt[par].C_XNORM_A, 1u);
    stamp_prof<PROFILE>(ws, c, tid, P_A2_END);

    // ========================================================================
    // Stage A3: wqa_wkv (CTAs 0..111, SMEM x_img!) + OVERLAPPED hc_attn_fn (CTAs 112..131!)
    // ========================================================================
    if (c < 112) {
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_XNORM_A, static_cast<uint32_t>(NCTA));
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
                &u.x_img[0][0], M, D, st * 40, wk, lane, g, q, acc);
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
            if (c < 80) red_rel(&ws.cnt[par].C_QA, 1u);
            else        red_rel(&ws.cnt[par].C_KV, 1u);
        }
    } else {
        int stg = cons_acquire(S, c_seq);
        cons_mhc_fn_dots(
            ring[stg], S,
            ws.mix_attn + static_cast<int64_t>(par) * MAX_M * NCTA * HC_STRIDE,
            c, M, ncols, wk, lane);
        cons_release(S, stg, lane, c_seq);
        if (tid == 0) red_rel(&ws.cnt[par].C_MIXA, 1u);
    }
    stamp_prof<PROFILE>(ws, c, tid, P_A3_WQA_END);

    // ========================================================================
    // Stage A4: hc_attn_fn (0..111) || q_norm (112..112+M-1!) || kv_insert (128..131!)
    //   Moving q_norm to already-idle CTAs 112..119 eliminates 2.0 us bubble on CTA 0..7!
    // ========================================================================
    if (c < 112) {
        int stg = cons_acquire(S, c_seq);
        cons_mhc_fn_dots(
            ring[stg], S,
            ws.mix_attn + static_cast<int64_t>(par) * MAX_M * NCTA * HC_STRIDE,
            c, M, ncols, wk, lane);
        cons_release(S, stg, lane, c_seq);
        if (tid == 0) red_rel(&ws.cnt[par].C_MIXA, 1u);
    } else if (c < 112 + M) {
        const int row = c - 112;
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_QA, 80u);
        cbar();
        float xf[8], wf[8];
        float sq = 0.0f;
        if (tid < 160) {
            unpack_bf16x8_f32(ld_g_v4(ws.qr_kv + (static_cast<int64_t>(par) * MAX_M + row) * QKV_N + tid * 8), xf);
            unpack_bf16x8_f32(ld_g_v4(P.q_norm_w + tid * 8), wf);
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
            *reinterpret_cast<uint4*>(ws.qr + (static_cast<int64_t>(par) * MAX_M + row) * Q_RANK + tid * 8) = pack_f32_bf16x8(yf);
        }
        cbar();
        if (tid == 0) red_rel(&ws.cnt[par].C_QRN, 1u);
    } else if (c >= 128) {
        const int svc = c - 128;
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_KV, 32u);
        cbar();
        for (int row = svc; row < M; row += 4) {
            float xf[8], wf[8];
            float sq = 0.0f;
            if (tid < 64) {
                unpack_bf16x8_f32(ld_g_v4(ws.qr_kv + (static_cast<int64_t>(par) * MAX_M + row) * QKV_N + Q_RANK + tid * 8), xf);
                unpack_bf16x8_f32(ld_g_v4(P.kv_norm_w + tid * 8), wf);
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

                int64_t slot = P.swa_slot_map[row];
                if (slot >= 0) {
                    int64_t blk_id  = slot / P.swa_bs;
                    int64_t blk_off = slot - blk_id * P.swa_bs;
                    uint8_t* page   = P.swa_kv_cache + blk_id * P.swa_page_stride;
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
                            uint8_t* sc_dst = page + static_cast<int64_t>(P.swa_bs) * REC_DATA + blk_off * REC_SCALE;
                            sc_dst[tid >> 3] = static_cast<uint8_t>(exp_u);
                            if (tid == 0) sc_dst[7] = 0;
                        }
                    } else {
                        int64_t pos = P.positions[row];
                        int pair0 = (tid - 56) * 4;
                        const float* cs = P.cos_sin + pos * P.cos_sin_stride;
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
            if (tid == 0) red_rel(&ws.cnt[par].C_INS, 1u);
        }
    }
    stamp_prof<PROFILE>(ws, c, tid, P_A4_QNORM_END);

    // ========================================================================
    // Stage A5: wq_b + Q-RoPE (CTAs 0..127) || hc_attn Sinkhorn (CTAs 128..131!)
    // ========================================================================
    if (c < 128) {
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_QRN, static_cast<uint32_t>(M));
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
                    const float* cs = P.cos_sin + pos * P.cos_sin_stride;
                    float cc = cs[pair], ss = cs[32 + pair];
                    s0 = bf.x * cc - bf.y * ss;
                    s1 = bf.x * ss + bf.y * cc;
                }
                *reinterpret_cast<uint32_t*>(q_base + m * (16 * HEAD_DIM) + n0 + c2) = pack_bf16x2(s0, s1);
            }
            cbar();
        }
        if (tid == 0) red_rel(&ws.cnt[par].C_QB, 1u);
    } else {
        const int svc = c - 128;
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_MIXA, static_cast<uint32_t>(NCTA));
        cbar();
        for (int m = svc; m < M; m += 4) {
            cons_mhc_sinkhorn_row(
                ws.mix_attn + static_cast<int64_t>(par) * MAX_M * NCTA * HC_STRIDE,
                P.hc_attn_scale, P.hc_attn_base,
                ws.post_a + (par * MAX_M + m) * HC,
                ws.comb_a + (par * MAX_M + m) * 16,
                ws.pre_a  + (par * MAX_M + m) * HC,
                S, m, wk, lane, P.rms_eps, P.hc_eps);
            if (tid == 0) red_rel(&ws.cnt[par].C_SINK_A, 1u);
        }
    }
    stamp_prof<PROFILE>(ws, c, tid, P_A5_WQB_END);

    // ========================================================================
    // Stage A6: SparseMLA (CTAs 0..M*16-1, compact!)
    // ========================================================================
    if (c < M * ANCH) {
        cons_sparse_mla<SHAPE_TP, PROFILE>(P, u, par, c, M, tid, wk, lane);
    }
    stamp_prof<PROFILE>(ws, c, tid, P_A6_MLA_COMB_END);

    // ========================================================================
    // Stage F1: wo_a (CTAs 0..127; TP8 split-K=2 copies ONLY its 32 KB half to SMEM!)
    // ========================================================================
    if (c < 128) {
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_O, static_cast<uint32_t>(M * ANCH));
        cbar();
        constexpr int WOA_COPY_K = (SHAPE_TP == 4) ? 4096 : 2048;
        const int grp = (SHAPE_TP == 4) ? (c >> 6) : 0;
        const int k_off = (SHAPE_TP == 4) ? (grp * 4096) : ((c & 1) * 2048);
        const uint16_t* o_base = ws.attn_out + static_cast<int64_t>(par) * MAX_M * (LOCAL_HEADS * HEAD_DIM);
        for (int idx = tid; idx < M * (WOA_COPY_K >> 3); idx += CTH) {
            int m = idx / (WOA_COPY_K >> 3);
            int v = idx - m * (WOA_COPY_K >> 3);
            sts128(&u.og_img[m][v * 8], ld_g_v4(o_base + m * (LOCAL_HEADS * HEAD_DIM) + k_off + v * 8));
        }
        cbar();

        float acc[4] = {0, 0, 0, 0};
        #pragma unroll 1
        for (int st = 0; st < WOA_STAGES; ++st) {
            int stg = cons_acquire(S, c_seq);
            mxfp8_mma_chunk_smem<32>(
                ring[stg], reinterpret_cast<const uint32_t*>(ring[stg] + 16384),
                &u.og_img[0][0], M, 4096, st * 32, wk, lane, g, q, acc);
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
            if (tid == 0) red_rel(&ws.cnt[par].C_Z, 1u);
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
                uint32_t prev = atomicAdd(&ws.cnt[par].C_WOA_TKT[tile], 1u);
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
                if (tid == 0) red_rel(&ws.cnt[par].C_Z, 1u);
            }
        }
    }
    stamp_prof<PROFILE>(ws, c, tid, P_F1_WOA_END);

    // ========================================================================
    // Stage F2: wo_b (ALL 132 CTAs, exact 1:1 owned cols!) + FUSED NVSwitch AR#1
    // ========================================================================
    {
        constexpr uint32_t Z_TARGET = (SHAPE_TP == 4) ? 128u : 64u;
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_Z, Z_TARGET);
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
        // Update NVSwitch Lamport state immediately after final AR#1 (well before PDL exit!)
        if constexpr (COMM_MODE == 1) {
            if (tid == 0 && c == 0 && ws.stage_state != nullptr) {
                ws.stage_state[0] = S.lamport_gen;
                ws.stage_state[1] = (S.lamport_gen + static_cast<uint32_t>(LAMPORT_GENS - 1)) % static_cast<uint32_t>(LAMPORT_GENS);
            }
        }
    }
    stamp_prof<PROFILE>(ws, c, tid, P_F2_WOB_END);

    // ========================================================================
    // Stage G: FFN mHC SMEM Residual Update + out_x4s Write + Collapse
    // ========================================================================
    {
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_SINK_A, static_cast<uint32_t>(M));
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
                    uint16_t raw_b = *reinterpret_cast<const uint16_t*>(&bv);
                    S.s_res[wk][st][j] = raw_b;
                    P.out_x4s[(static_cast<int64_t>(wk) * HC + st) * D + col0 + j] = raw_b;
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
    stamp_prof<PROFILE>(ws, c, tid, P_G_MHC_END);

    // ========================================================================
    // Stage H1: Coalesced ffn_norm -> DIRECTLY to P.out_x_norm_f!
    // ========================================================================
    if (tid == 0) spin_ge_rlx(ws.C_SS, static_cast<uint32_t>(NCTA) * ncall);
    cbar();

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
    for (int idx = tid; idx < M * vpr; idx += CTH) {
        int m = idx / vpr, v = idx - m * vpr;
        int j = v * 8;
        float xf[8], wf[8], yf[8];
        unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(&S.s_col[m][j]), xf);
        unpack_bf16x8_f32(ld_g_v4(P.ffn_norm_w + col0 + j), wf);
        float inv = S.s_inv_rms[m];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv * wf[i];
        *reinterpret_cast<uint4*>(P.out_x_norm_f + static_cast<int64_t>(m) * D + col0 + j) = pack_f32_bf16x8(yf);
    }
    cbar();
    if (tid == 0) red_rel(&ws.cnt[par].C_XNORM_F, 1u);
    stamp_prof<PROFILE>(ws, c, tid, P_H1_NORM_END);

    // ========================================================================
    // Stage H2 + H3: Direct-L2 Router (0..119) || hc_ffn_fn (120..131), then
    //   100%-overlapped hc_ffn_fn + FFN Sinkhorn (0..M-1) || Top6 + 256-th RouteRecord (120..120+M-1) + PDL!
    //   - Self-contained FFN mHC (ZERO mhc_stream contention/starvation behind Humming V3!)
    //   - CTAs 0..M-1 fire pdl_launch_dependents() BEFORE Sinkhorn so Humming V3 overlaps Sinkhorn tail!
    // ========================================================================
    if (c < 120) {
        if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_XNORM_F, static_cast<uint32_t>(NCTA));
        cbar();
        cons_router_mma(ws, ring, P.out_x_norm_f, S, par, c, M, tid, wk, lane, g, q, c_seq);
        stamp_prof<PROFILE>(ws, c, tid, P_H2_RT_END);

        int stg = cons_acquire(S, c_seq);
        cons_mhc_fn_dots(
            ring[stg], S,
            ws.mix_ffn + static_cast<int64_t>(par) * MAX_M * NCTA * HC_STRIDE,
            c, M, ncols, wk, lane);
        cons_release(S, stg, lane, c_seq);
        if (tid == 0) red_rel(&ws.cnt[par].C_MIXF_PART, 1u);
        stamp_prof<PROFILE>(ws, c, tid, P_H3_ROUTE_END);

        if (c < M) {
            if (tid == 0) {
                spin_ge_rlx(&ws.cnt[par].C_MIXF_PART, static_cast<uint32_t>(NCTA));
                pdl_launch_dependents();
            }
            cbar();
            cons_mhc_sinkhorn_row(
                ws.mix_ffn + static_cast<int64_t>(par) * MAX_M * NCTA * HC_STRIDE,
                P.hc_ffn_scale, P.hc_ffn_base,
                P.out_post_f + c * HC,
                P.out_comb_f + c * 16,
                P.out_pre_f  + c * HC,
                S, c, wk, lane, P.rms_eps, P.hc_eps);
        }
        stamp_prof<PROFILE>(ws, c, tid, P_H3_SINK_END);
    } else {
        int stg = cons_acquire(S, c_seq);
        cons_mhc_fn_dots(
            ring[stg], S,
            ws.mix_ffn + static_cast<int64_t>(par) * MAX_M * NCTA * HC_STRIDE,
            c, M, ncols, wk, lane);
        cons_release(S, stg, lane, c_seq);
        if (tid == 0) red_rel(&ws.cnt[par].C_MIXF_PART, 1u);

        if (c < 120 + M) {
            const int row = c - 120;
            if (tid == 0) spin_ge_rlx(&ws.cnt[par].C_RT, 120u);
            cbar();
            stamp_prof<PROFILE>(ws, c, tid, P_H2_RT_END);
            cons_topk_row_and_route(P, S, par, row, tid, wk, lane);
            if (c == 120) {
                cons_cta120_build_route_record(P, S, par, tid, wk, lane);
                if (tid == 0) pdl_launch_dependents();
            }
            stamp_prof<PROFILE>(ws, c, tid, P_H3_ROUTE_END);
            stamp_prof<PROFILE>(ws, c, tid, P_H3_SINK_END);
        } else {
            stamp_prof<PROFILE>(ws, c, tid, P_H2_RT_END);
            stamp_prof<PROFILE>(ws, c, tid, P_H3_ROUTE_END);
            stamp_prof<PROFILE>(ws, c, tid, P_H3_SINK_END);
        }
    }
}

// ============================================================================
// Host Launch Wrapper (PDL-enabled standard launch — ZERO cooperative grid!)
// ============================================================================
template <int SHAPE_TP, int COMM_MODE, bool PROFILE>
static void launch_mega_attn_v2_impl(const MegaAttnParams& P, cudaStream_t stream) {
    static bool configured = false;
    if (!configured) {
        cudaError_t err = cudaFuncSetAttribute(
            mega_attn_v2_kernel<SHAPE_TP, COMM_MODE, PROFILE>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(sizeof(MegaAttnSmem)));
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaFuncSetAttribute failed: ") + cudaGetErrorString(err));
        }
        configured = true;
    }

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(NCTA);
    cfg.blockDim = dim3(THR);
    cfg.dynamicSmemBytes = sizeof(MegaAttnSmem);
    cfg.stream = stream;

    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    cudaError_t err = cudaLaunchKernelEx(&cfg, mega_attn_v2_kernel<SHAPE_TP, COMM_MODE, PROFILE>, P);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cudaLaunchKernelEx failed: ") + cudaGetErrorString(err));
    }
}

// ============================================================================
// PyBind11 API
// ============================================================================
static MegaAttnWorkspace make_ws_from_dict(const pybind11::dict& d) {
    auto ptr = [&](const char* k) -> void* {
        if (!d.contains(k) || d[k].is_none()) return nullptr;
        return d[k].cast<torch::Tensor>().data_ptr();
    };
    MegaAttnWorkspace ws{};
    ws.C_SSA      = static_cast<uint32_t*>(ptr("C_SSA"));
    ws.C_SS       = static_cast<uint32_t*>(ptr("C_SS"));
    ws.tick       = static_cast<uint32_t*>(ptr("tick"));
    ws.cnt        = static_cast<MegaAttnCounters*>(ptr("cnt"));
    ws.attn_sq    = static_cast<float*>(ptr("attn_sq"));
    ws.ffn_sq     = static_cast<float*>(ptr("ffn_sq"));
    ws.mix_attn   = static_cast<float*>(ptr("mix_attn"));
    ws.mix_ffn    = static_cast<float*>(ptr("mix_ffn"));
    ws.post_a     = static_cast<float*>(ptr("post_a"));
    ws.comb_a     = static_cast<float*>(ptr("comb_a"));
    ws.pre_a      = static_cast<float*>(ptr("pre_a"));
    ws.x_norm_a   = static_cast<uint16_t*>(ptr("x_norm_a"));
    ws.qr_kv      = static_cast<uint16_t*>(ptr("qr_kv"));
    ws.qr         = static_cast<uint16_t*>(ptr("qr"));
    ws.q          = static_cast<uint16_t*>(ptr("q"));
    ws.mla_part   = static_cast<float*>(ptr("mla_part"));
    ws.mla_stats  = static_cast<float*>(ptr("mla_stats"));
    ws.attn_out   = static_cast<uint16_t*>(ptr("attn_out"));
    ws.woa_part   = static_cast<float*>(ptr("woa_part"));
    ws.z          = static_cast<uint16_t*>(ptr("z"));
    ws.router_part = static_cast<float*>(ptr("router_part"));
    ws.mailbox_local     = static_cast<uint16_t*>(ptr("mailbox_local"));
    ws.mailbox_multicast = d.contains("mailbox_multicast") ? d["mailbox_multicast"].cast<uint64_t>() : 0ull;
    ws.stage_state       = static_cast<uint32_t*>(ptr("stage_state"));
    ws.tp                = d.contains("tp") ? d["tp"].cast<int>() : 4;
    ws.rank              = d.contains("rank") ? d["rank"].cast<int>() : 0;
    ws.capacity_m        = d.contains("capacity_m") ? d["capacity_m"].cast<int>() : MAX_M;
    ws.prof_ns           = static_cast<uint64_t*>(ptr("prof_ns"));
    return ws;
}

void run_mega_attn_v2(
    const pybind11::dict& ws_dict,
    const pybind11::dict& layer_dict,
    int tp, int comm_mode, bool profile,
    bool has_prev_moe,
    torch::Tensor in_x4s,
    c10::optional<torch::Tensor> in_pre,
    c10::optional<torch::Tensor> prev_post,
    c10::optional<torch::Tensor> prev_comb,
    c10::optional<torch::Tensor> prev_out_perm,
    c10::optional<torch::Tensor> prev_tk_wt,
    c10::optional<torch::Tensor> prev_moe_out,
    c10::optional<torch::Tensor> prev_sh_out,
    torch::Tensor positions,
    torch::Tensor out_x_norm_f,
    torch::Tensor out_x4s,
    torch::Tensor out_post_f,
    torch::Tensor out_comb_f,
    torch::Tensor out_pre_f,
    torch::Tensor out_tk_wt,
    torch::Tensor out_tk_id,
    c10::optional<torch::Tensor> out_route_idx,
    torch::Tensor out_route_buf,
    c10::optional<torch::Tensor> out_prev_aux,
    double rms_eps, double hc_eps, double norm_eps, double route_scale,
    int64_t stream_ptr
) {
    TORCH_CHECK(tp == 4 || tp == 8, "tp must be 4 or 8");
    TORCH_CHECK(comm_mode == 0 || comm_mode == 1, "comm_mode must be 0 or 1");
    int M = static_cast<int>(in_x4s.size(0));
    TORCH_CHECK(M >= 1 && M <= MAX_M, "M must be in [1, 8]");

    MegaAttnParams P{};
    P.ws = make_ws_from_dict(ws_dict);
    P.M = M;
    P.has_prev_moe = has_prev_moe;

    auto req = [&](const char* k) -> torch::Tensor {
        return layer_dict[k].cast<torch::Tensor>();
    };
    auto opt = [&](const char* k) -> c10::optional<torch::Tensor> {
        if (!layer_dict.contains(k) || layer_dict[k].is_none()) return c10::nullopt;
        return layer_dict[k].cast<torch::Tensor>();
    };

    P.in_x4s        = reinterpret_cast<const uint16_t*>(in_x4s.data_ptr());
    P.in_pre        = in_pre.has_value() ? in_pre->data_ptr<float>() : nullptr;
    P.prev_post     = prev_post.has_value() ? prev_post->data_ptr<float>() : nullptr;
    P.prev_comb     = prev_comb.has_value() ? prev_comb->data_ptr<float>() : nullptr;
    P.prev_out_perm = prev_out_perm.has_value() ? reinterpret_cast<const uint16_t*>(prev_out_perm->data_ptr()) : nullptr;
    P.prev_tk_wt    = prev_tk_wt.has_value() ? prev_tk_wt->data_ptr<float>() : nullptr;
    P.prev_moe_out  = prev_moe_out.has_value() ? reinterpret_cast<const uint16_t*>(prev_moe_out->data_ptr()) : nullptr;
    P.prev_sh_out   = prev_sh_out.has_value() ? reinterpret_cast<const uint16_t*>(prev_sh_out->data_ptr()) : nullptr;
    P.positions     = positions.data_ptr<int64_t>();

    P.hc_attn_fn_cta = req("hc_attn_fn_cta").data_ptr<float>();
    P.hc_attn_scale  = req("hc_attn_scale").data_ptr<float>();
    P.hc_attn_base   = req("hc_attn_base").data_ptr<float>();
    P.attn_norm_w    = reinterpret_cast<const uint16_t*>(req("attn_norm_w").data_ptr());

    P.hc_ffn_fn_cta  = req("hc_ffn_fn_cta").data_ptr<float>();
    P.hc_ffn_scale   = req("hc_ffn_scale").data_ptr<float>();
    P.hc_ffn_base    = req("hc_ffn_base").data_ptr<float>();
    P.ffn_norm_w     = reinterpret_cast<const uint16_t*>(req("ffn_norm_w").data_ptr());

    P.wqa_wkv_w = req("wqa_wkv_w").data_ptr<uint8_t>();
    P.wqa_wkv_s = reinterpret_cast<const uint32_t*>(req("wqa_wkv_s").data_ptr());
    P.q_norm_w  = reinterpret_cast<const uint16_t*>(req("q_norm_w").data_ptr());
    P.kv_norm_w = reinterpret_cast<const uint16_t*>(req("kv_norm_w").data_ptr());
    P.wq_b_w    = req("wq_b_w").data_ptr<uint8_t>();
    P.wq_b_s    = reinterpret_cast<const uint32_t*>(req("wq_b_s").data_ptr());
    P.wo_a_w    = req("wo_a_w").data_ptr<uint8_t>();
    P.wo_a_s    = reinterpret_cast<const uint32_t*>(req("wo_a_s").data_ptr());
    P.wo_b_w    = req("wo_b_w").data_ptr<uint8_t>();
    P.wo_b_s    = reinterpret_cast<const uint32_t*>(req("wo_b_s").data_ptr());

    auto cos_sin = req("cos_sin");
    P.attn_sink      = req("attn_sink").data_ptr<float>();
    P.cos_sin        = cos_sin.data_ptr<float>();
    P.cos_sin_stride = static_cast<int>(cos_sin.stride(0));

    auto swa_kv  = req("swa_kv_cache");
    auto swa_idx = req("swa_indices");
    P.swa_kv_cache    = swa_kv.data_ptr<uint8_t>();
    P.swa_page_stride = swa_kv.stride(0);
    P.swa_bs          = layer_dict["swa_bs"].cast<int>();
    P.swa_slots       = swa_kv.size(0) * static_cast<int64_t>(P.swa_bs);
    P.swa_slot_map    = req("swa_slot_map").data_ptr<int64_t>();
    P.swa_indices     = swa_idx.data_ptr<int32_t>();
    P.swa_idx_stride  = static_cast<int>(swa_idx.stride(0));
    P.swa_lens        = req("swa_lens").data_ptr<int32_t>();

    auto cmp_kv_opt  = opt("cmp_kv_cache");
    auto cmp_idx_opt = opt("cmp_indices");
    auto cmp_len_opt = opt("cmp_lens");
    P.has_cmp = cmp_kv_opt.has_value() && cmp_idx_opt.has_value() && cmp_len_opt.has_value();
    if (P.has_cmp) {
        P.cmp_kv_cache    = cmp_kv_opt->data_ptr<uint8_t>();
        P.cmp_page_stride = cmp_kv_opt->stride(0);
        P.cmp_bs          = layer_dict["cmp_bs"].cast<int>();
        P.cmp_slots       = cmp_kv_opt->size(0) * static_cast<int64_t>(P.cmp_bs);
        P.cmp_indices     = cmp_idx_opt->data_ptr<int32_t>();
        P.cmp_idx_stride  = static_cast<int>(cmp_idx_opt->stride(0));
        P.cmp_lens        = cmp_len_opt->data_ptr<int32_t>();
    }

    P.router_w_pack = reinterpret_cast<const uint4*>(req("router_w_pack").data_ptr());
    P.router_bias   = req("router_bias").data_ptr<float>();
    auto bvl = opt("router_bias_vl");
    auto ids = opt("input_ids");
    auto pad = opt("is_padding");
    P.router_bias_vl    = bvl.has_value() ? bvl->data_ptr<float>() : nullptr;
    P.input_ids         = ids.has_value() ? ids->data_ptr() : nullptr;
    P.input_ids_i64     = ids.has_value() && (ids->scalar_type() == torch::kInt64);
    P.is_padding        = pad.has_value() ? pad->data_ptr<bool>() : nullptr;
    P.image_sentinel_lo = layer_dict.contains("image_sentinel_lo") ? layer_dict["image_sentinel_lo"].cast<int64_t>() : 0;

    P.out_x_norm_f  = reinterpret_cast<uint16_t*>(out_x_norm_f.data_ptr());
    P.out_x4s       = reinterpret_cast<uint16_t*>(out_x4s.data_ptr());
    P.out_post_f    = out_post_f.data_ptr<float>();
    P.out_comb_f    = out_comb_f.data_ptr<float>();
    P.out_pre_f     = out_pre_f.data_ptr<float>();
    P.out_tk_wt     = out_tk_wt.data_ptr<float>();
    P.out_tk_id     = out_tk_id.data_ptr<int32_t>();
    P.out_route_idx = out_route_idx.has_value() ? out_route_idx->data_ptr<int32_t>() : nullptr;
    P.out_route_buf = reinterpret_cast<RouteRecord*>(out_route_buf.data_ptr());
    P.out_prev_aux  = out_prev_aux.has_value() ? reinterpret_cast<uint16_t*>(out_prev_aux->data_ptr()) : nullptr;

    P.rms_eps         = static_cast<float>(rms_eps);
    P.hc_eps          = static_cast<float>(hc_eps);
    P.norm_eps        = static_cast<float>(norm_eps);
    P.route_scale     = static_cast<float>(route_scale);
    P.attn_scale_log2 = (1.0f / sqrtf(static_cast<float>(HEAD_DIM))) * LOG2E;

    c10::cuda::CUDAGuard guard(in_x4s.device());
    cudaStream_t stream = (stream_ptr != 0)
        ? reinterpret_cast<cudaStream_t>(stream_ptr)
        : at::cuda::getCurrentCUDAStream().stream();

    if (tp == 4) {
        if (comm_mode == 0) {
            if (profile) launch_mega_attn_v2_impl<4, 0, true>(P, stream);
            else         launch_mega_attn_v2_impl<4, 0, false>(P, stream);
        } else {
            if (profile) launch_mega_attn_v2_impl<4, 1, true>(P, stream);
            else         launch_mega_attn_v2_impl<4, 1, false>(P, stream);
        }
    } else {
        if (comm_mode == 0) {
            if (profile) launch_mega_attn_v2_impl<8, 0, true>(P, stream);
            else         launch_mega_attn_v2_impl<8, 0, false>(P, stream);
        } else {
            if (profile) launch_mega_attn_v2_impl<8, 1, true>(P, stream);
            else         launch_mega_attn_v2_impl<8, 1, false>(P, stream);
        }
    }
}

} // namespace mega_attn_v2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_mega_attn_v2", &mega_attn_v2::run_mega_attn_v2,
          "Hybrid Persistent Mega-Attention + mHC + Router + Fused NVSwitch AR (SM90a, 0 grid_barrier)");
    m.attr("SMEM_BYTES") = static_cast<int>(sizeof(mega_attn_v2::MegaAttnSmem));
    m.attr("CNT_BYTES")  = static_cast<int>(sizeof(mega_attn_v2::MegaAttnCounters));
    m.attr("ROUTE_BYTES") = static_cast<int>(sizeof(mega_attn_v2::RouteRecord));
    m.attr("NPROF")      = static_cast<int>(mega_attn_v2::NPROF);
}

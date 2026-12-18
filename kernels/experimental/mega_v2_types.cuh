// SPDX-License-Identifier: Apache-2.0
// Zero-grid_barrier() Persistent Megakernel v2 Prototype (V2): Constants, Workspace, Descriptors, SMEM Layout.
// Adapts architecture concepts from Sequester-AG/ds41h (Apache-2.0) and BRRR (Apache-2.0).

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace mega_v2 {

constexpr int NCTA = 132;        // 1 CTA/SM on H200 SXM (132 SMs)
constexpr int NCW = 8;           // 8 consumer warps (2 warpgroups, 208 regs/thr)
constexpr int CTH = NCW * 32;    // 256 consumer threads
constexpr int THR = 384;         // 12 warps (WG0/1 consumers 208 regs, WG2 prod 88 regs)
constexpr int REG_C = 208;
constexpr int REG_P = 88;

constexpr int NS = 4;            // 4-stage SMEM ring buffer
constexpr int STAGE = 25600;     // 25 KB per stage (200 * 128 B, exact 128B aligned; fits W2 max 25,344 B)
constexpr int D = 5120;          // hidden_size
constexpr int X_IMG_STRIDE = 5128; // +8 bf16 pad eliminates 8-way SMEM bank conflicts in W13!
constexpr int HC = 4;            // 4-stream mHC residual
constexpr int HC_MIX = 24;
constexpr int HC_STATS = 25;
constexpr int NE = 384;          // routed experts
constexpr int TOPK = 6;
constexpr int MAX_M = 8;         // M = 1..8 (k=7 speculative decode)
constexpr int MAX_U = MAX_M * TOPK; // 48 max unique experts

constexpr int Q_RANK = 1280;
constexpr int KV_RANK = 512;
constexpr int QKV_N = 1792;
constexpr int HEAD_DIM = 512;
constexpr int NOPE = 448;
constexpr int REC_DATA = 576;
constexpr int REC_SCALE = 8;
constexpr int REC_BYTES = 584;
constexpr int AK = 40;           // 640 / 40 = 16 chunks/row -> 8 * 16 = 128 CTAs (1.00 wave!)
constexpr int KROWS = 48;        // AK rounded to multiple of 16
constexpr int ANCH = 16;         // chunks per row
constexpr int MAX_TOTAL_KV = 640;// 128 SWA + 512 compressed
constexpr float LOG2E = 1.4426950408889634f;
constexpr int LAMPORT_GENS = 3;

// Stage I Producer->Consumer ring headers (stored off-ring in SmemCtrl::hdr)
constexpr int HDR_W13     = 1;
constexpr int HDR_W2      = 2;
constexpr int HDR_SH2     = 3;
constexpr int HDR_DONE    = 4;
constexpr int HDR_SH13    = 5;
constexpr int HDR_P1_DONE = 6;

// Clock64/globaltimer profiling slots per layer
constexpr int NPROF = 22;
enum ProfSlot {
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
    P_H_NORM_END = 11,
    P_H_ROUTER_END = 12,
    P_H_TOPK_END = 13,
    P_I_MOE_END = 14,
    P_LAYER_END = 15,
    P_H3_CRT = 16,
    P_H3_TOPK = 17,
    P_H3_SORT = 18,
    P_I_P1_END = 19,
    P_I_SH2_END = 20,
    P_I_W2_START = 21,
};

// Fixed per-CTA column ownership: 56 x 48 + 76 x 32 = 5120 (exact 320 tiles of 16 cols)
__device__ __host__ __forceinline__ void my_tiles(int c, int& ftb, int& nt) {
    if (c < 56) {
        nt = 3;
        ftb = 3 * c;
    } else {
        nt = 2;
        ftb = 168 + 2 * (c - 56);
    }
}

// Double-buffered parity counters (ZERO grid_barrier()! Zeroed cleanly behind monotonic C_SSA / C_SS!)
struct alignas(64) AttnCounters {
    uint32_t C_MIXA;             // 132 CTAs wrote mix_attn partials
    uint32_t C_SINK_A;           // M service rows finished attn mHC Sinkhorn
    uint32_t C_XNORM_A;          // 132 CTAs wrote x_norm_attn
    uint32_t C_QA;               // 80 CTAs wrote qr_kv[0..1279]
    uint32_t C_KV;               // 32 CTAs wrote qr_kv[1280..1791]
    uint32_t C_QRN;              // M CTAs wrote qr
    uint32_t C_INS;              // M rows finished kv_norm + V4 SWA cache insert
    uint32_t C_QB;               // 128 CTAs wrote q
    uint32_t C_AT[MAX_M];        // 16 chunks finished SparseMLA partial for row m
    uint32_t C_O;                // M*16 CTAs finished SparseMLA combine + inv-RoPE
    uint32_t C_WOA_TKT[64];      // TP8 split-K=2 tickets for wo_a
    uint32_t C_Z;                // 128 (TP4) or 64 (TP8) tiles wrote z
    uint32_t _pad[4];
};

struct alignas(64) FfnCounters {
    uint32_t C_MIXF_PART;            // 132 CTAs wrote mix_ffn partials
    uint32_t C_MIXF;                 // M CTAs finished ffn mHC Sinkhorn
    uint32_t C_XNORM_F;              // 132 CTAs wrote x_norm_ffn
    uint32_t C_RT;                   // 120 CTAs wrote router_part
    uint32_t C_TOPK_ROW;             // M CTAs finished 8-CTA float4 Top-6
    uint32_t C_ROUTE_RDY;            // CTA 0 finished CompactRoute broadcast
    uint32_t C_SH;                   // 72 (TP4) or 36 (TP8) tiles wrote sh_gu
    uint32_t C_W13_GRAB;             // Unified Stage I Phase-a Queue 1 counter (all 132 CTAs)
    uint32_t C_W13_TAIL;             // Stage I Phase-a Queue 2 counter (nt=2 CTAs 56..131 only!)
    uint32_t exp_ready[MAX_U];       // Per-unique-expert finished 64-row SwiGLU blocks (reaches 9 TP4 / 5 TP8)
    uint32_t w13_blk_done[MAX_U * 9];// Per-(t, nb_g) gate+up split completions (reaches 2 * W13_SPLITS)
};

// Compact routed-expert table broadcast from CTA 0 to all 132 CTAs (~2.3 KB -> 1 coalesced pass!)
struct alignas(64) CompactRoute {
    int     num_exp;
    int     _pad0[3];
    int     exp_id[MAX_U];           // 192 B
    int     exp_cnt[MAX_U];          // 192 B
    uint8_t exp_tok[MAX_U][MAX_M];   // 384 B
    float   exp_wt[MAX_U][MAX_M];    // 1,536 B
};

// Persistent workspace in GPU device memory (100% static pointers for CUDAGraph safety)
struct MegaV2Workspace {
    // Fixed-count monotonic counters (NEVER reset; targets = 132 * ncall)
    uint32_t* C_SSA;             // [1]
    uint32_t* C_SS;              // [1]
    uint32_t* tick;              // [132] per-CTA persistent call counter

    // Double-buffered parity counters [2]
    AttnCounters* attn_cnt;      // [2]
    FfnCounters*  ffn_cnt;       // [2]

    // Double-buffered scratch tensors [2 parity]
    float*    attn_sq;           // [2][MAX_M][132]
    float*    ffn_sq;            // [2][MAX_M][132]
    float*    mix_attn;          // [2][MAX_M][25][132]
    float*    mix_ffn;           // [2][MAX_M][25][132]
    float*    post_a;            // [2][MAX_M][4]
    float*    comb_a;            // [2][MAX_M][16]
    float*    pre_a;             // [2][MAX_M][4]
    float*    post_f;            // [2][MAX_M][4]
    float*    comb_f;            // [2][MAX_M][16]
    float*    pre_f;             // [2][MAX_M][4]

    uint16_t* x_norm_a;          // [2][MAX_M][5120]
    uint16_t* x_norm_f;          // [2][MAX_M][5120]
    uint16_t* qr_kv;             // [2][MAX_M][1792]
    uint16_t* qr;                // [2][MAX_M][1280]
    uint16_t* q;                 // [2][MAX_M][16][512]
    float*    mla_part;          // [2][MAX_M][16][16][512]
    float*    mla_stats;         // [2][MAX_M][16][16][2]
    uint16_t* attn_out;          // [2][MAX_M][16][512]
    float*    woa_part;          // [2][2][MAX_M][1024] (TP8 split-K=2)
    uint16_t* z;                 // [2][MAX_M][2048]

    float*    router_part;       // [2][5][MAX_M][384]
    int*      tk_id;             // [2][MAX_M][TOPK]
    float*    tk_wt;             // [2][MAX_M][TOPK]
    CompactRoute* route;         // [2]
    uint16_t* sh_gu;             // [2][MAX_M][1152]
    float*    w13_part;          // [2][MAX_U][W13_SPLITS][8][2*N_INTER_H] (L2-hot split-K partials!)
    uint16_t* inter_tile;        // [2][MAX_U][8][N_INTER_REAL]

    // Optional NVLink SXM Lamport AllReduce mailbox (COMM_MODE == 1)
    uint16_t* mailbox_local;     // [3 * TP * capacity_m * 5120]
    uint64_t  mailbox_multicast; // multicast virtual address
    uint32_t* stage_state;       // [2]
    int       tp;
    int       rank;
    int       capacity_m;

    // Optional profiling buffer [num_layers][132][NPROF] uint64_t (globaltimer ns)
    uint64_t* prof_ns;
};

// Per-layer static weights & TMA maps (Humming native MXFP4 + native MXFP8!)
struct alignas(128) MegaV2LayerDesc {
    // 3D TMA descriptors for Native Humming MXFP4 (64-byte aligned!)
    CUtensorMap tm_w13;          // UINT64 box0=256 (2048B = 64 rows), box1=8 (16384B in 1 TMA!)
    CUtensorMap tm_s13;          // UINT8  box0=64, box1=16, L2_PROMOTION_NONE (1024B, 0% scale waste!)
    CUtensorMap tm_w2;           // UINT32 box0=128 (512B = 16 rows), box1=K_BLK_W2
    CUtensorMap tm_s2;           // UINT8  box0=64, box1=2*K_BLK_W2, L2_PROMOTION_NONE

    // mHC weights (hc_*_fn_cta pre-sliced as [132][24][4][48] fp32 for 1-shot bulk load)
    const float*    hc_attn_fn_cta;
    const float*    hc_attn_scale;   // [3]
    const float*    hc_attn_base;    // [24]
    const uint16_t* attn_norm_w;     // [5120]

    const float*    hc_ffn_fn_cta;
    const float*    hc_ffn_scale;    // [3]
    const float*    hc_ffn_base;     // [24]
    const uint16_t* ffn_norm_w;      // [5120]

    // Attention MXFP8 packed weights (native hopper_mxfp8_gemv_prod format!)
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
    const uint8_t*  cmp_kv_cache;    // [num_blocks, cmp_bs, 584]
    int64_t         cmp_page_stride;
    int             cmp_bs;
    int64_t         cmp_slots;

    // Per-layer KV slot map & selected indices (for 2-layer standalone test)
    const int64_t*  swa_slot_map;    // [M]
    const int32_t*  swa_indices;     // [M, 128]
    int             swa_idx_stride;
    const int32_t*  swa_lens;        // [M]
    const int32_t*  cmp_indices;     // [M, 512]
    int             cmp_idx_stride;
    const int32_t*  cmp_lens;        // [M]

    // Router & Shared Expert
    const uint4*    router_w_pack;   // [24, 160, 64] uint4 (production BF16 MMA layout!)
    const float*    router_bias;     // [384] fp32
    const uint8_t*  sh_w13_w;        // [2*SH_INTER/16, 160, 512]
    const uint32_t* sh_w13_s;        // [2*SH_INTER/32, 160]
    const uint8_t*  sh_w2_w;         // [320, SH_INTER/32, 512]
    const uint32_t* sh_w2_s;         // [160, SH_INTER/32]

    // Native Humming MXFP4 MoE global scales (weights & block scales accessed via TMA!)
    const float*    s13_2;           // [384] fp32
    const float*    s2_2;            // [384] fp32
};

struct MegaV2LaunchParams {
    const MegaV2Workspace* ws;
    const MegaV2LayerDesc* layers;
    int             num_layers;
    int             M;
    const uint16_t* init_x4s;        // [M, 4, 5120] bf16
    const float*    init_pre;        // [M, 4] fp32
    const int64_t*  positions;       // [M] i64
    uint16_t*       out_x4s;         // [M, 4, 5120] bf16
    float*          out_pre;         // [M, 4] fp32
    float           rms_eps;
    float           hc_eps;
    float           norm_eps;
    float           route_scale;
    float           swiglu_limit;
    float           attn_scale_log2; // 512^-0.5 * LOG2E
};

// Consumer-only generic SMEM union (82,048 B = 80.1 KB)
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
    uint16_t x_img[MAX_M][X_IMG_STRIDE]; // 82,048 B (+8 pad -> 0 bank conflicts in W13!)
    uint16_t qr_img[MAX_M][Q_RANK];      // 20,480 B
    uint16_t og_img[MAX_M][4096];        // 65,536 B
    uint16_t z_img[MAX_M][2048];         // 32,768 B
    MlaSmem  mla;                        // 79,360 B
};

// Persistent SMEM control + resident 4-stream residual + compact routing table (~27 KB)
struct alignas(128) SmemCtrl {
    uint64_t full[NS];
    uint64_t empty[NS];
    uint64_t route_mb;
    uint64_t w2_start_mb;
    uint64_t w2_done_mb;
    int      hdr[NS][4];             // Off-ring headers (Producer writes, Consumer reads after mb_wait)
    uint32_t base_call;
    uint32_t lamport_gen;
    uint32_t w2_c_seq;
    uint32_t _pad_ctrl;

    // SMEM-resident 4-stream residual across Attn -> FFN -> Next Layer!
    alignas(16) uint16_t s_res[MAX_M][HC][48];   // 3,072 B
    alignas(16) uint16_t s_col[MAX_M][48];       //   768 B
    alignas(16) uint16_t s_yp[MAX_M][48];        //   768 B
    float    s_post[MAX_M][HC];      //   128 B
    float    s_comb[MAX_M][16];      //   512 B
    float    s_pre[MAX_M][HC];       //   128 B
    alignas(16) float    s_moe_acc[MAX_M][48];   // 1,536 B (accumulates BOTH routed W2 and shared SH_W2!)
    alignas(16) float    s_red[NCW][MAX_M][68];  // 17,408 B (supports 64-col W13 & 9x8x48 w2_acc!)
    float    s_inv_rms[MAX_M];       //    32 B
    float    s_hc_stats[25];         //   100 B
    int      s_woa_last;             //     4 B

    // 8-CTA Top-6 scratch (216 B) + CTA-local compact routing table (~2.3 KB)
    float    s_wsc[3][TOPK];
    float    s_ww[3][TOPK];
    int      s_we[3][TOPK];
    uint32_t s_sort_keys[64];
    int      s_num_exp;
    int      s_exp_id[MAX_U];
    int      s_exp_cnt[MAX_U];
    uint8_t  s_exp_tok[MAX_U][MAX_M];
    float    s_exp_wt[MAX_U][MAX_M];
};

struct alignas(1024) MegaV2Smem {
    uint8_t   ring[NS][STAGE];       // 102,400 B (100 KB)
    SmemUnion u;                     //  82,048 B ( 80.1 KB)
    SmemCtrl  S;                     // ~27,000 B ( 26.4 KB)
};

static_assert(sizeof(MlaSmem) <= sizeof(SmemUnion), "MlaSmem fits in SmemUnion");
static_assert(sizeof(MegaV2Smem) <= 232448, "MegaV2Smem must fit inside Hopper 227 KB SMEM/CTA!");
static_assert(STAGE % 128 == 0, "STAGE must be 128B aligned for TMA");

} // namespace mega_v2

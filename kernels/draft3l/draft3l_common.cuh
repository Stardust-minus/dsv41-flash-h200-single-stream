// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 DeepSeek-V4.1 Hopper Optimization Contributors
//
// Zero-grid_barrier() 132-CTA Persistent 3-Layer Draft Megakernel for
// DeepSeek-V4.1-Flash-1214 DSpark Speculation (Hopper SM90a, H200 SXM).
//
// Ideas and low-level SM90a primitives (column-sliced SMEM-resident mHC residual,
// monotonic counter release/relaxed-poll dataflow synchronization without
// grid_barrier(), swizzled ldmatrix Sparse MLA, fast E4M3->BF16 dequant) adapted
// from Sequester-AG/ds41h (Apache-2.0, Copyright 2026 Sequester AG) and BRRR
// (Apache-2.0, Copyright 2026 Fraser Price). See NOTICE.

#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace draft3l {

// ============================================================================
// Architecture Constants (Verified from DeepSeek-V4.1-Flash-1214 config.json
// & dspark.py / model.py / quantization.py)
// ============================================================================
constexpr int GRID_CTAS       = 132;   // 1 CTA/SM across all 132 H200 SMs
constexpr int BLOCK_THREADS   = 512;   // 16 warps/SM -> 128 regs/thr max, 227 KB SMEM/CTA
constexpr int BLOCK_WARPS     = 16;

constexpr int NUM_DRAFT_LAYERS = 3;
constexpr int HIDDEN          = 5120;
constexpr int HIDDEN_TILES16  = 320;   // 5120 / 16
constexpr int HC              = 4;
constexpr int HC_MIXES        = 24;    // pre(4) | post(4) | comb(16)
constexpr int HC_STATS        = 25;    // 24 mixes + sum_sq_res
constexpr int HC_SLICES       = 20;    // CTAs 112..131 (256 cols x 4 streams = 1024 dims/CTA)

constexpr int Q_RANK          = 1280;
constexpr int HEAD_DIM        = 512;
constexpr int NOPE_DIM        = 448;
constexpr int ROPE_DIM        = 64;
constexpr int O_RANK          = 1024;
constexpr int V4_DATA_BYTES   = 576;
constexpr int V4_SCALE_BYTES  = 8;
constexpr int V4_REC_BYTES    = 584;

constexpr int DRAFT_E         = 128;
constexpr int DRAFT_TOP_K     = 3;
constexpr int MAX_M           = 8;     // Covers M=1, M=2, DSpark block-5, block-7, M=8
constexpr int MAX_ROUTES      = MAX_M * DRAFT_TOP_K; // 24
constexpr int MAX_MLA_SPLITS  = 32;    // Up to 32 KV splits/row (handles S=128, 512, 2048+)
constexpr int LAMPORT_GENS    = 3;
constexpr int CNT_STRIDE      = 32;    // 32 x uint32 = 128 B cache-line padding per counter (0 L2 false sharing!)
constexpr int SQ_STRIDE       = 136;   // 132 CTAs rounded to float4 (34 float4s = 4.25 cache lines)

constexpr float LOG2E         = 1.4426950408889634f;
constexpr float SCALE_LOG2    = 0.04419417382415922f * LOG2E; // 512^-0.5 * log2(e)

// Column ownership of HIDDEN=5120 across 132 CTAs (exact 16-col tiles):
//   CTAs 0..55  (56 CTAs): 3 tiles = 48 cols -> ftb = 3*c, col0 = 48*c (0..2687)
//   CTAs 56..131 (76 CTAs): 2 tiles = 32 cols -> ftb = 168 + 2*(c-56), col0 = 2688 + 32*(c-56)
__device__ __forceinline__ void cta_col_slice(int c, int& ftb, int& nt) {
    if (c < 56) {
        ftb = c * 3;
        nt  = 3;
    } else {
        ftb = 168 + (c - 56) * 2;
        nt  = 2;
    }
}

// ============================================================================
// Monotonic Release / Relaxed-Poll Counter Indices (ZERO grid_barrier()!)
// ============================================================================
enum CounterId : int {
    C_SQ_A  = 0,  // 132 CTAs wrote collapsed + sq_part for Attn RMSNorm
    C_QA    = 1,  // 80 CTAs wrote qr_kv[:, 0..1279] + atomicAdd(q_sq)
    C_KV    = 2,  // 32 CTAs wrote qr_kv[:, 1280..1791] + atomicAdd(kv_sq)
    C_HCA   = 3,  // 20 CTAs wrote hc_attn_fn partial dot products
    C_MIXA  = 4,  // CTA 131 wrote post_a / comb_a / pre_a (Sinkhorn done)
    C_QB    = 5,  // 128 CTAs wrote ws.q (with GPT-J Q-RoPE)
    C_INS   = 6,  // 4 CTAs finished kv_norm + V4 KV cache insert
    C_O     = 7,  // Merge CTAs wrote ws.attn_out (with exact inv-RoPE)
    C_Z     = 8,  // wo_a CTAs wrote ws.wo_a_out
    C_SQ_F  = 9,  // 132 CTAs wrote collapsed + sq_part for FFN RMSNorm
    C_RT    = 10, // 40 Router CTAs wrote ws.router_part
    C_TOPK  = 11, // CTA 0 wrote topk_ids, topk_weights, route_rec
    C_SH13  = 12, // Shared sh_w13 CTAs wrote ws.sh_gu
    C_W13   = 13, // Dynamic Humming w13 + inline SwiGLU wrote ws.inter_out
    C_HCF   = 14, // 20 CTAs wrote hc_ffn_fn partial dot products
    C_MIXF  = 15, // CTA 131 wrote post_f / comb_f / pre_f (Sinkhorn done)
    C_SQ_EP = 16, // Optional final RMSNorm (when final_norm_w != nullptr)
    C_AT_0  = 17, // Per-row MLA partial completion counters: C_AT_0 + m (m=0..7)
    C_COUNT = C_AT_0 + MAX_M // 25
};

// ============================================================================
// Hopper SM90a Low-Level Memory & Synchronization Primitives
//   RULE: NEVER spin on ld.acquire! Always ld.relaxed.{gpu,sys} + exit fence.acq_rel.{gpu,sys}!
// ============================================================================
__device__ __forceinline__ uint64_t read_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t) :: "memory");
    return t;
}

__device__ __forceinline__ void prof_mark(uint64_t* prof_ns, int slot) {
    if (prof_ns != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        prof_ns[slot] = read_globaltimer();
    }
}

__device__ __forceinline__ void prof_mark_cta(uint64_t* prof_ns, int cta, int slot) {
    if (prof_ns != nullptr && blockIdx.x == cta && threadIdx.x == 0) {
        prof_ns[slot] = read_globaltimer();
    }
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Read-only weight & scale streaming loads (L1 bypass, 256B L2 sector prefetch)
__device__ __forceinline__ uint4 ld_w_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr)
    );
    return v;
}

// Humming MXFP4 strided weight load (matches hopper_mxfp4_moe_prod, no L2::256B over-fetch)
__device__ __forceinline__ uint4 ld_w_v4_no256(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t ld_s_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_s_u16(const void* ptr) {
    uint16_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
    return static_cast<uint32_t>(v);
}

__device__ __forceinline__ float4 ld_w_f4(const void* ptr) {
    float4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint4 ld_kv_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

// Coherent L2 loads/stores for inter-CTA scratch
__device__ __forceinline__ uint4 ld_cg_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_cg_v2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cg_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int ld_cg_s32(const void* ptr) {
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_cg_f32(const void* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 ld_cg_f2(const void* ptr) {
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_cg_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_v4(void* ptr, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_cg_v2(void* ptr, uint2 v) {
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_cg_u32(void* ptr, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cg_f32(void* ptr, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void st_cg_f2(void* ptr, float2 v) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};\n" :: "l"(ptr), "f"(v.x), "f"(v.y) : "memory");
}

__device__ __forceinline__ void st_cg_f4(void* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

// GPU-scope release signal & relaxed-poll wait (NEVER ld.acquire in spin!)
__device__ __forceinline__ void red_rel_gpu(uint32_t* p, uint32_t v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t atom_acq_rel_gpu_add(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t ld_rlx_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_rlx_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void signal_cnt(uint32_t* cnt_arr, int id, uint32_t delta = 1u) {
    __syncthreads();
    if (threadIdx.x == 0) {
        red_rel_gpu(cnt_arr + id * CNT_STRIDE, delta);
    }
}

__device__ __forceinline__ void wait_cnt(const uint32_t* cnt_arr, int id, uint32_t target) {
    if (threadIdx.x == 0) {
        const uint32_t* p = cnt_arr + id * CNT_STRIDE;
        while (static_cast<int32_t>(ld_rlx_gpu(p) - target) < 0) {
        }
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();
}

// Non-stalling Warp-15 wait: thread 511 executes relaxed spin + exit fence.acq_rel.gpu
// while warps 0..14 have cold-HBM weight preloads in flight (avoids MEMBAR.GL draining warp 0 loads!)
__device__ __forceinline__ void wait_cnt_w15(const uint32_t* cnt_arr, int id, uint32_t target) {
    if (threadIdx.x == BLOCK_THREADS - 1) {
        const uint32_t* p = cnt_arr + id * CNT_STRIDE;
        while (static_cast<int32_t>(ld_rlx_gpu(p) - target) < 0) {
        }
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();
}

__device__ __forceinline__ void wait_cnt2(
    const uint32_t* cnt_arr, int id0, uint32_t target0, int id1, uint32_t target1
) {
    if (threadIdx.x == 0) {
        const uint32_t* p0 = cnt_arr + id0 * CNT_STRIDE;
        const uint32_t* p1 = cnt_arr + id1 * CNT_STRIDE;
        while (static_cast<int32_t>(ld_rlx_gpu(p0) - target0) < 0 ||
               static_cast<int32_t>(ld_rlx_gpu(p1) - target1) < 0) {
        }
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();
}

__device__ __forceinline__ void wait_cnt2_w15(
    const uint32_t* cnt_arr, int id0, uint32_t target0, int id1, uint32_t target1
) {
    if (threadIdx.x == BLOCK_THREADS - 1) {
        const uint32_t* p0 = cnt_arr + id0 * CNT_STRIDE;
        const uint32_t* p1 = cnt_arr + id1 * CNT_STRIDE;
        while (static_cast<int32_t>(ld_rlx_gpu(p0) - target0) < 0 ||
               static_cast<int32_t>(ld_rlx_gpu(p1) - target1) < 0) {
        }
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();
}

// System-scope NVSwitch multimem.st & Lamport relaxed polling
__device__ __forceinline__ void stmc_bf16x8(uint64_t addr, uint4 v) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
        :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"
    );
#else
    *reinterpret_cast<uint4*>(addr) = v;
#endif
}

__device__ __forceinline__ uint4 ld_rlx_sys_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory"
    );
    return v;
}

__device__ __forceinline__ void st_lamport_sentinel_v4(void* ptr) {
    constexpr uint32_t S = 0x80008000u;
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(S), "r"(S), "r"(S), "r"(S) : "memory");
}

__device__ __forceinline__ uint32_t ld_rlx_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t sanitize_neg_zero_bf16x2(uint32_t v) {
    uint32_t lo = v & 0xFFFFu;
    uint32_t hi = v >> 16;
    if (lo == 0x8000u) lo = 0u;
    if (hi == 0x8000u) hi = 0u;
    return lo | (hi << 16);
}

__device__ __forceinline__ uint4 sanitize_neg_zero_v4(uint4 v) {
    return make_uint4(
        sanitize_neg_zero_bf16x2(v.x),
        sanitize_neg_zero_bf16x2(v.y),
        sanitize_neg_zero_bf16x2(v.z),
        sanitize_neg_zero_bf16x2(v.w)
    );
}

__device__ __forceinline__ bool frag_has_neg_zero(uint4 v) {
    auto has_nz = [](uint32_t w) -> bool {
        return ((w & 0xFFFFu) == 0x8000u) || ((w >> 16) == 0x8000u);
    };
    return has_nz(v.x) || has_nz(v.y) || has_nz(v.z) || has_nz(v.w);
}

// SMEM cp.async & ldmatrix helpers
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void st_shared16(void* p, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(smem_u32(p)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// ============================================================================
// Arithmetic, Quantization Codecs & Tensor Core MMA Helpers
// ============================================================================
__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float bf16_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t w) {
    return __uint_as_float(w & 0xFFFF0000u);
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    out[0] = bf16_lo(v.x); out[1] = bf16_hi(v.x);
    out[2] = bf16_lo(v.y); out[3] = bf16_hi(v.y);
    out[4] = bf16_lo(v.z); out[5] = bf16_hi(v.z);
    out[6] = bf16_lo(v.w); out[7] = bf16_hi(v.w);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    return make_uint4(
        pack_bf16x2(in[0], in[1]),
        pack_bf16x2(in[2], in[3]),
        pack_bf16x2(in[4], in[5]),
        pack_bf16x2(in[6], in[7])
    );
}

__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 900
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
#else
    return 0;
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t v) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
}

// Fast 3-instruction exact E4M3x2 -> BF16x2 * 2^(e-127) (for V4 KV cache decode)
__device__ __forceinline__ uint32_t e4m3x2_bf16x2_fast(uint16_t v, uint32_t scale2) {
    const uint32_t h = e4m3x2_to_f16x2(v);
    return mul_bf16x2(((h & 0x7fff7fffu) >> 3) | (h & 0x80008000u), scale2);
}

__device__ __forceinline__ uint32_t e4m3x2_bf16x2_slow(uint16_t v, uint32_t e) {
    const uint32_t h = e4m3x2_to_f16x2(v);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const float s = (e == 0u) ? 5.877471754111438e-39f : __uint_as_float(e << 23);
    return pack_bf16x2(f.x * s, f.y * s);
}

__device__ __forceinline__ void dequant_v4_16(uint4 raw, uint32_t e, uint4& lo, uint4& hi) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t o[8];
    if (e <= 142u) {
        const uint32_t b = (e + 112u) << 7;
        const uint32_t s2 = b | (b << 16);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j]     = e4m3x2_bf16x2_fast(static_cast<uint16_t>(w[j] & 0xFFFFu), s2);
            o[2 * j + 1] = e4m3x2_bf16x2_fast(static_cast<uint16_t>(w[j] >> 16), s2);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j]     = e4m3x2_bf16x2_slow(static_cast<uint16_t>(w[j] & 0xFFFFu), e);
            o[2 * j + 1] = e4m3x2_bf16x2_slow(static_cast<uint16_t>(w[j] >> 16), e);
        }
    }
    lo = make_uint4(o[0], o[1], o[2], o[3]);
    hi = make_uint4(o[4], o[5], o[6], o[7]);
}

// Decode packed MXFP8 GEMV pairs (exact match to hopper_mxfp8_gemv_prod.cu)
__device__ __forceinline__ void decode_fp8_pairs(uint32_t word, uint32_t scale, uint32_t& even, uint32_t& odd) {
    uint32_t e = ((word << 8) & 0x80008000u) | ((word << 4) & 0x07F007F0u);
    uint32_t o = (word & 0x80008000u) | ((word >> 4) & 0x07F007F0u);
    even = mul_bf16x2(e, scale);
    odd  = mul_bf16x2(o, scale);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Native Humming MXFP4 group-32 MMA (exact match to hopper_mxfp4_moe_prod.cu)
__device__ __forceinline__ void humming_mma_group32(
    uint32_t qv_g, uint32_t qv_g8, uint32_t sl, uint32_t sh,
    uint32_t b0_0, uint32_t b0_1, uint32_t b1_0, uint32_t b1_1,
    float& c0, float& c1, float& c2, float& c3
) {
    constexpr uint32_t MS = 0x80008000u;
    constexpr uint32_t MM = 0x01C001C0u;
    uint32_t mlo_g  = __byte_perm(qv_g,  0, 0x4140u);
    uint32_t mlo_g8 = __byte_perm(qv_g8, 0, 0x4140u);
    uint32_t mhi_g  = __byte_perm(qv_g,  0, 0x4342u);
    uint32_t mhi_g8 = __byte_perm(qv_g8, 0, 0x4342u);

    uint32_t p02_g  = lop3_or_and((qv_g  << 12) & MS, mlo_g  << 6, MM);
    uint32_t p02_g8 = lop3_or_and((qv_g8 << 12) & MS, mlo_g8 << 6, MM);
    uint32_t p46_g  = lop3_or_and((qv_g  << 8)  & MS, mhi_g  << 6, MM);
    uint32_t p46_g8 = lop3_or_and((qv_g8 << 8)  & MS, mhi_g8 << 6, MM);
    mma_m16n8k16_bf16(
        c0, c1, c2, c3,
        mul_bf16x2(p02_g, sl), mul_bf16x2(p02_g8, sh),
        mul_bf16x2(p46_g, sl), mul_bf16x2(p46_g8, sh),
        b0_0, b0_1
    );

    uint32_t p13_g  = lop3_or_and((qv_g  << 4) & MS, mlo_g  << 2, MM);
    uint32_t p13_g8 = lop3_or_and((qv_g8 << 4) & MS, mlo_g8 << 2, MM);
    uint32_t p57_g  = lop3_or_and( qv_g        & MS, mhi_g  << 2, MM);
    uint32_t p57_g8 = lop3_or_and( qv_g8       & MS, mhi_g8 << 2, MM);
    mma_m16n8k16_bf16(
        c0, c1, c2, c3,
        mul_bf16x2(p13_g, sl), mul_bf16x2(p13_g8, sh),
        mul_bf16x2(p57_g, sl), mul_bf16x2(p57_g8, sh),
        b1_0, b1_1
    );
}

// Load Humming activation 32-element group from SMEM (zero global traffic!)
__device__ __forceinline__ void load_humming_act32_smem(
    const uint16_t* x_row_smem, int kg, int q,
    uint32_t& b0_0, uint32_t& b0_1, uint32_t& b1_0, uint32_t& b1_1
) {
    if (x_row_smem != nullptr) {
        uint2 xl = *reinterpret_cast<const uint2*>(x_row_smem + kg * 32 + q * 4);
        uint2 xh = *reinterpret_cast<const uint2*>(x_row_smem + kg * 32 + 16 + q * 4);
        b0_0 = __byte_perm(xl.x, xl.y, 0x5410u);
        b0_1 = __byte_perm(xh.x, xh.y, 0x5410u);
        b1_0 = __byte_perm(xl.x, xl.y, 0x7632u);
        b1_1 = __byte_perm(xh.x, xh.y, 0x7632u);
    } else {
        b0_0 = 0u; b0_1 = 0u; b1_0 = 0u; b1_1 = 0u;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float hc_sigmoid_exact(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float clamped_swiglu(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gate / (1.0f + __expf(-gate))) * up;
}

// ============================================================================
// RouteRecord (for M=2..8; M=1 uses direct 3-expert fast path!)
// ============================================================================
struct DraftRouteRecord {
    int num_tiles;
    int tile_expert[MAX_ROUTES];
    int tile_count[MAX_ROUTES];
    int tile_token[MAX_ROUTES * 8];
    int tile_route[MAX_ROUTES * 8];
};

// ============================================================================
// Persistent Workspace (Allocated ONCE per GPU, ~4 MB total, mostly L2-resident!)
//   Zero cudaMemset needed between calls; 100% CUDA-graph replay safe!
// ============================================================================
struct DraftWorkspace {
    uint32_t* cnt;            // [32 * CNT_STRIDE] 128B-padded monotonic GPU-scope counters (init 0)
    uint32_t* epoch;          // [4]  epoch[0] = monotonic layer epoch (init 0)
    uint32_t* w13_cursor;     // [8 * CNT_STRIDE] 128B-padded [0..2]=cursor, [4..6]=done_pairs (self-reset)
    uint32_t* arrived_w13;    // [3 * MAX_ROUTES * 18] per-layer split-merge arrived (self-reset)
    uint32_t* arrived_woa;    // [3 * 64] TP8 wo_a split-merge arrived (self-reset)
    uint32_t* arrived_sh13;   // [3 * 36] TP8 sh_w13 split-merge arrived (self-reset)
    uint32_t* mla_arrived;    // [32 * CNT_STRIDE] 128B-padded [li*9 + 0..7]=MLA rows, [li*9+8]=O, [27]=epilogue

    // L2-hot seam & mHC buffers (NO ping-pong res reads in main path; res_l2 only for 20 hc_fn CTAs!)
    uint16_t* collapsed;      // [MAX_M, 5120] bf16
    uint16_t* res_l2;         // [MAX_M, 4, 5120] bf16 (fire-and-forget copy for off-path hc_fn)
    float*    sq_part;        // [2, MAX_M, SQ_STRIDE] f32 (contiguous 4-cache-line float4 reduction!)
    float*    q_sq;           // [3, MAX_M] f32 (self-reset)
    float*    kv_sq;          // [3, MAX_M] f32 (self-reset)
    float*    mix_part;       // [2, MAX_M, 25, 20] f32 (0=attn, 1=ffn)
    float*    post_a;         // [MAX_M, 4] f32
    float*    comb_a;         // [MAX_M, 16] f32
    float*    pre_a;          // [MAX_M, 4] f32
    float*    post_f;         // [MAX_M, 4] f32
    float*    comb_f;         // [MAX_M, 16] f32
    float*    pre_f;          // [MAX_M, 4] f32

    // Attention scratch
    uint16_t* qr_kv;          // [MAX_M, 1792] bf16
    uint16_t* q;              // [MAX_M, 16, 512] bf16
    float*    mla_part;       // [MAX_M, MAX_MLA_SPLITS, 16, 512] f32
    float*    mla_stats;      // [MAX_M, MAX_MLA_SPLITS, 16, 2] f32
    uint16_t* attn_out;       // [MAX_M, 16, 512] bf16
    float*    wo_a_part;      // [2, MAX_M, 1024] f32 (TP8 only)
    uint16_t* wo_a_out;       // [MAX_M, 2048] bf16

    // MoE scratch (NO out_perm! NO sh_out! Fused into per-CTA column w2!)
    float*    router_part;    // [5, MAX_M, 128] f32
    float*    topk_weights;   // [MAX_M, 3] f32
    int32_t*  topk_ids;       // [MAX_M, 3] i32
    DraftRouteRecord* route_rec;
    float*    sh_gu_part;     // [2, MAX_M, 576] f32 (TP8 only)
    uint16_t* sh_gu;          // [MAX_M, 1152] bf16
    float*    inter13_splits; // [4, MAX_ROUTES, 1152] f32 (2 splits TP4, 4 splits TP8)
    uint16_t* inter_out;      // [MAX_ROUTES, 576] bf16

    // NVSwitch SXM Lamport AllReduce mailbox (optional: nullptr when USE_MAILBOX=false)
    uint16_t* mailbox_local;     // [3, COMM_TP, capacity_m, 5120] bf16
    uint64_t  mailbox_multicast; // multicast address of mailbox_local
    uint32_t* stage_state;       // [2] uint32: [NEXT_STAGE=0, ACTIVE_STAGE=1]
    int       rank;
    int       capacity_m;
};

// ============================================================================
// Per-Layer Static Weight & KV Cache Descriptor (Native Humming MXFP4 + MXFP8!)
// ============================================================================
struct DraftLayerDesc {
    // Attention mHC & norm
    const float*    hc_attn_fn;       // [24, 20480] f32
    const float*    hc_attn_scale;    // [3] f32
    const float*    hc_attn_base;     // [24] f32
    const uint16_t* attn_norm_w;      // [5120] bf16
    // Attention packed MXFP8 weights
    const uint8_t*  wqa_wkv_w;        // [112, 160, 512] u8
    const uint32_t* wqa_wkv_s;        // [56, 160] u32
    const uint16_t* q_norm_w;         // [1280] bf16
    const uint16_t* kv_norm_w;        // [512] bf16
    const uint8_t*  wq_b_w;           // [LOCAL_HEADS*32, 40, 512] u8
    const uint32_t* wq_b_s;           // [LOCAL_HEADS*16, 40] u32
    const float*    attn_sink;        // [LOCAL_HEADS] f32
    const float*    cos_sin;          // [max_pos, 64] f32
    int             cos_sin_stride;
    const uint8_t*  wo_a_w;           // [LOCAL_GROUPS, 64, 128, 512] u8
    const uint32_t* wo_a_s;           // [LOCAL_GROUPS, 32, 128] u32
    const uint8_t*  wo_b_w;           // [320, LOCAL_GROUPS*32, 512] u8
    const uint32_t* wo_b_s;           // [160, LOCAL_GROUPS*32] u32
    // Per-layer V4 SWA KV cache (all 3 layers can live in 3 different KV groups!)
    uint8_t*        swa_kv_cache;     // [num_blocks, block_stride_bytes] u8
    int64_t         swa_block_bytes;
    int             swa_block_size;
    // FFN mHC & norm
    const float*    hc_ffn_fn;        // [24, 20480] f32
    const float*    hc_ffn_scale;     // [3] f32
    const float*    hc_ffn_base;      // [24] f32
    const uint16_t* ffn_norm_w;       // [5120] bf16
    // Router + Shared + Native Humming MXFP4 Routed Experts (ZERO extra VRAM!)
    const uint4*    router_w_pack;    // [8, 160, 64] uint4
    const float*    router_bias;      // [128] f32
    const float*    router_bias_vl;   // nullable [128] f32
    const uint8_t*  sh_w13_w;         // [2*N_INTER_REAL/16, 160, 512] u8
    const uint32_t* sh_w13_s;         // [N_INTER_REAL/16, 160] u32
    const uint8_t*  sh_w2_w;          // [320, N_INTER_REAL/32, 512] u8
    const uint32_t* sh_w2_s;          // [160, N_INTER_REAL/32] u32
    const int32_t*  moe_w13;          // [128, 80, N_PAD*8] i32 (Humming)
    const uint8_t*  moe_s13;          // [128, 160, N_PAD] u8 (Humming)
    const float*    moe_s13_2;        // [128] f32 (g1_alphas)
    const int32_t*  moe_w2;           // [128, K_PAD/64, 40960] i32 (Humming)
    const uint8_t*  moe_s2;           // [128, K_PAD/32, 5120] u8 (Humming)
    const float*    moe_s2_2;         // [128] f32 (g2_alphas)
};

// Dynamic per-step launch arguments (100% CUDA-graph native; supports 3 independent KV groups!)
struct DraftLaunchParams {
    const DraftWorkspace* ws;
    const DraftLayerDesc* layers; // [3] static layer descriptors
    int M;                        // 1..8
    bool init_is_2d;              // true: init_res is [M, 5120] (broadcast to 4 streams); false: [M, 4, 5120]
    const uint16_t* init_res;     // [M, 4, 5120] or [M, 5120] bf16
    const int64_t*  positions;    // [M] i64
    const int32_t*  input_ids;    // nullable [M] i32 or i64
    bool            input_ids_i64;
    const bool*     is_padding;   // nullable [M] bool
    // Per-layer dynamic SWA KV metadata (3 layers -> 1 single launch even across 3 KV groups!)
    const int64_t*  swa_slot_map[NUM_DRAFT_LAYERS];
    const int32_t*  swa_indices[NUM_DRAFT_LAYERS];
    int             swa_stride[NUM_DRAFT_LAYERS];
    const int32_t*  swa_lens[NUM_DRAFT_LAYERS];
    int             max_swa_len;  // upper bound across the 3 layers (sets split count cleanly!)
    // Scalar hyperparams
    int64_t         image_sentinel_lo;
    float           routed_scaling_factor;
    float           swiglu_limit;
    float           rms_eps;
    float           hc_eps;
    float           norm_eps;
    // Output
    uint16_t*       hidden_out;   // [M, 5120] bf16
    const uint16_t* final_norm_w; // nullable [5120] bf16 (nullptr -> DSpark pre-norm output!)
    uint64_t*       prof_ns;      // nullable [64] u64 %globaltimer stage timestamps (CTA 0)
};

// ============================================================================
// Persistent SMEM Header (kept alive across ALL 3 layers!) + Stage Scratch Union
// ============================================================================
template <int MAX_MT>
struct PersistentState {
    alignas(16) DraftLaunchParams lp;           // ~208 B: SMEM-resident launch params (0 stack frame!)
    alignas(16) DraftWorkspace    ws;           // ~296 B: SMEM-resident workspace descriptors
    alignas(16) DraftLayerDesc    L;            // ~288 B: SMEM-resident current layer weight ptrs
    alignas(16) uint16_t X[MAX_MT][HC][48];     // 384 B (M=1) or 3,072 B (M=8): 4-stream residual slice!
    alignas(16) uint16_t y_buf[MAX_MT][48];     // 96 B (M=1) or 768 B (M=8): wo_b / MoE output slice!
    alignas(16) float    post[MAX_MT][HC];
    alignas(16) float    comb[MAX_MT][16];
    alignas(16) float    pre[MAX_MT][HC];
    alignas(16) int32_t  topk_ids[MAX_MT][DRAFT_TOP_K];
    alignas(16) float    topk_wts[MAX_MT][DRAFT_TOP_K];
    float                inv_rms[MAX_MT];
    float                warp_tmp[BLOCK_WARPS];
    uint32_t             base_epoch;
    uint32_t             gen;
    int                  is_last;
};

// Dynamic SMEM sizing:
//   MAX_MT == 1: 4 KB persistent + 80 KB stage scratch = 84 KB (fits easily in 227 KB!)
//   MAX_MT == 8: 8 KB persistent + 112 KB stage scratch = 120 KB (fits easily in 227 KB!)
template <int MAX_MT>
constexpr int SMEM_SCRATCH_OFF = (sizeof(PersistentState<MAX_MT>) + 127) & ~127;

template <int MAX_MT>
constexpr int DRAFT3L_SMEM_BYTES = (MAX_MT == 1) ? (88 * 1024) : (128 * 1024);

} // namespace draft3l

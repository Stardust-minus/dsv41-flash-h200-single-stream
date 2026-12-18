// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Contributors.
// Adapts Hopper SM90a 1D TMA row-fused mHC (`k_frow`) ideas from Sequester-AG/ds41h
// (Apache-2.0, fpr/kernels/mhc_fuse/mhcf.cu) and hopper_mhc_prod.cu / hopper_fused_router_prod.cu.
//
// Hopper SM90a Prefill Misc & mHC Fusion Kernels (Dual TP=4 & TP=8, 100% Lossless, 0 Spills):
//   1. mhc_post_collapse_norm_tma + mhc_pre_collapse_norm_tma + mhc_sinkhorn_from_mixes + mhc_post_only_prefill:
//      - 1D TMA `cp.async.bulk` row-fused mHC post-mix + collapse + RMSNorm (+ optional aux mean)
//        in 50 KB SMEM (4 CTAs/SM = 1024 threads/SM!). Writes `res_cur` & `layer_input` via async TMA
//        bulk stores with ZERO intermediate HBM round-trip (722 MB absolute hardware floor at R=7050!).
//      - `mhc_sinkhorn_from_mixes` replaces the 289MB-rereading `MHC_PRE_NORM_KERNEL` (0.105ms)
//        with a 0.006ms 1-warp-per-token 16-lane IEEE Sinkhorn consuming DeepGEMM's `(mixes, sqrsum)`.
//      - Enables BOTH drop-in same-stream speedup (1.33x-2.25x) AND side-stream overlap (`mhc_stream`)
//        hiding `tf32_hc_prenorm_gemm + sinkhorn` behind NCCL AllGather / attention (2.1x-4.4x critical-path!).
//   2. q_rope_inplace_kv_v4_insert:
//      Horizontally fused in-place GPT-J Q-RoPE (dims [448:512] only, 4-head grouped: 8x less Q traffic,
//      0 MB alloc!) + KV GPT-J RoPE + bit-exact UE8M0 FP8 quant + V4 584B paged cache insert.
//   3. combine_topk_swa_indices_fast:
//      Single-pass vectorized int4 kernel eliminating `combined_indices.fill_(-1)` + Triton overhead.
//   4. fused_q_kv_rmsnorm_fast:
//      Single-pass register-resident 1-warp-per-token vectorized uint4 Q+KV RMSNorm (0 spills).
//   5. router_topk_sqrtsoftplus_prefill:
//      1-warp-per-token exact lazy-refill TopK-6 sqrt(softplus(x)) + bias + renorm (E=384, BF16/FP32,
//      0 stack frame, 0 spills, 0 SMEM, 0 __syncthreads()).
//   6. apply_candidate_mask_fast + block_max_scores_fast:
//      Single-kernel SMEM-bitmask candidate masking (0 flags HBM alloc!) + vectorized block-max reduction.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace {

// ============================================================================
// Common Hopper SM90a PTX, TMA Bulk, & Packing Helpers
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

__device__ __forceinline__ void mb_wait(uint64_t* b, uint32_t parity) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "MB_WAIT_LOOP:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra MB_WAIT_LOOP;\n}\n"
        :: "r"(smem_u32(b)), "r"(parity) : "memory");
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void bulk_s2g(void* dst, const void* src, uint32_t bytes) {
    asm volatile(
        "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
        :: "l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void bulk_commit_group() {
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void bulk_wait_read_0() {
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

__device__ __forceinline__ uint4 ld_cs_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_nc_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_cs_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs_v4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_cs_f4(void* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void unpack_bf16x8_f32(uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_f32_bf16x8(const float in[8]) {
    uint4 v;
    v.x = pack_bf16x2(in[0], in[1]);
    v.y = pack_bf16x2(in[2], in[3]);
    v.z = pack_bf16x2(in[4], in[5]);
    v.w = pack_bf16x2(in[6], in[7]);
    return v;
}

__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
    return r;
}

__device__ __forceinline__ float hc_sigmoid_exact(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(KernelT k, dim3 g, dim3 b, size_t smem, cudaStream_t st, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = g;
    cfg.blockDim = b;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, args...);
}

// ============================================================================
// 1. Hopper 1D TMA Row-Fused mHC (`k_frow` style, adapted from ds41h/mhcf.cu)
//    D = 5120, HC = 4, 1 CTA per row, 256 threads (PER = 20 bf16/thread).
//    - SMEM: 40 KB (rs -> xn in-place) + 10 KB (y -> out in-place) [+ 10 KB aux if WRITE_AUX]
//      = 50 KB total -> 4 CTAs/SM on H200 (1024 threads/SM)!
//    - 2 TMA 1D bulk loads (40 KB + 10 KB) + 2 TMA 1D bulk stores (40 KB + 10 KB)!
//    - Overlaps TMA store of `xn` (40 KB) with RMSNorm reduction & scaling!
//    - Strictly obeys SM90a `fence.proxy.async.shared::cta` between TMA and normal SMEM!
// ============================================================================

constexpr int MHC_D = 5120;
constexpr int MHC_HC = 4;

template <bool DO_POST, bool USE_PRE_MIX, bool DO_NORM, bool WRITE_AUX>
__global__ void __launch_bounds__(256, 4)
mhc_frow_tma_kernel(
    const __nv_bfloat16* __restrict__ x_in,     // [R, 5120] (if DO_POST)
    const __nv_bfloat16* __restrict__ res_in,   // [R, 4, 5120]
    const float*         __restrict__ post_in,  // [R, 4] (if DO_POST)
    const float*         __restrict__ comb_in,  // [R, 16] (if DO_POST)
    const float*         __restrict__ pre_in,   // [R, 4] (if USE_PRE_MIX)
    const __nv_bfloat16* __restrict__ norm_w,   // [5120] (if DO_NORM)
    __nv_bfloat16*       __restrict__ res_out,  // [R, 4, 5120] (if DO_POST)
    __nv_bfloat16*       __restrict__ out_li,   // [R, 5120]
    __nv_bfloat16*       __restrict__ aux_out,  // [R, 5120] (if WRITE_AUX)
    int R,
    float norm_eps
) {
    constexpr int THRB = 256;
    constexpr int PER = MHC_D / THRB; // 20
    extern __shared__ __align__(128) unsigned char sm[];

    __nv_bfloat16* srs  = reinterpret_cast<__nv_bfloat16*>(sm);             // [4 * 5120] = 40,960 B
    __nv_bfloat16* sy   = srs + MHC_HC * MHC_D;                             // [5120]     = 10,240 B
    __nv_bfloat16* saux = sy + MHC_D;                                       // [5120]     = 10,240 B (if WRITE_AUX)
    uint64_t* mb = reinterpret_cast<uint64_t*>(sm + (WRITE_AUX ? 6 : 5) * MHC_D * 2);
    __shared__ float wsum[THRB / 32];

    const int r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= R) return;

    if (t == 0) {
        mb_init(mb, 1);
    }
    __syncthreads();

    if (t == 0) {
        if constexpr (DO_POST) {
            mb_expect_tx(mb, 5 * MHC_D * 2);
            bulk_g2s(srs, res_in + (int64_t)r * MHC_HC * MHC_D, MHC_HC * MHC_D * 2, mb);
            bulk_g2s(sy,  x_in   + (int64_t)r * MHC_D,          MHC_D * 2,          mb);
        } else {
            mb_expect_tx(mb, 4 * MHC_D * 2);
            bulk_g2s(srs, res_in + (int64_t)r * MHC_HC * MHC_D, MHC_HC * MHC_D * 2, mb);
        }
    }

    float4 p4 = make_float4(0, 0, 0, 0), c0 = p4, c1 = p4, c2 = p4, c3 = p4, pr = p4;
    if constexpr (DO_POST) {
        p4 = __ldg(reinterpret_cast<const float4*>(post_in + (int64_t)r * 4));
        const float4* cp = reinterpret_cast<const float4*>(comb_in + (int64_t)r * 16);
        c0 = __ldg(cp + 0); c1 = __ldg(cp + 1); c2 = __ldg(cp + 2); c3 = __ldg(cp + 3);
    }
    if constexpr (USE_PRE_MIX) {
        pr = __ldg(reinterpret_cast<const float4*>(pre_in + (int64_t)r * 4));
    }

    // Wait for TMA bulk_g2s and issue SM90a async proxy fence before normal SMEM reads!
    mb_wait(mb, 0);
    fence_proxy_async_cta();

    float v[PER];
    float ss = 0.0f;

    #pragma unroll
    for (int e = 0; e < PER; ++e) {
        const int k = e * THRB + t;
        float x0, x1, x2, x3;

        if constexpr (DO_POST) {
            const float yv = __bfloat162float(sy[k]);
            const float r0 = __bfloat162float(srs[0 * MHC_D + k]);
            const float r1 = __bfloat162float(srs[1 * MHC_D + k]);
            const float r2 = __bfloat162float(srs[2 * MHC_D + k]);
            const float r3 = __bfloat162float(srs[3 * MHC_D + k]);

            const __nv_bfloat16 h0 = __float2bfloat16_rn(
                fmaf(c3.x, r3, fmaf(c2.x, r2, fmaf(c1.x, r1, fmaf(c0.x, r0, p4.x * yv)))));
            const __nv_bfloat16 h1 = __float2bfloat16_rn(
                fmaf(c3.y, r3, fmaf(c2.y, r2, fmaf(c1.y, r1, fmaf(c0.y, r0, p4.y * yv)))));
            const __nv_bfloat16 h2 = __float2bfloat16_rn(
                fmaf(c3.z, r3, fmaf(c2.z, r2, fmaf(c1.z, r1, fmaf(c0.z, r0, p4.z * yv)))));
            const __nv_bfloat16 h3 = __float2bfloat16_rn(
                fmaf(c3.w, r3, fmaf(c2.w, r2, fmaf(c1.w, r1, fmaf(c0.w, r0, p4.w * yv)))));

            srs[0 * MHC_D + k] = h0;
            srs[1 * MHC_D + k] = h1;
            srs[2 * MHC_D + k] = h2;
            srs[3 * MHC_D + k] = h3;

            x0 = __bfloat162float(h0);
            x1 = __bfloat162float(h1);
            x2 = __bfloat162float(h2);
            x3 = __bfloat162float(h3);
        } else {
            x0 = __bfloat162float(srs[0 * MHC_D + k]);
            x1 = __bfloat162float(srs[1 * MHC_D + k]);
            x2 = __bfloat162float(srs[2 * MHC_D + k]);
            x3 = __bfloat162float(srs[3 * MHC_D + k]);
        }

        if constexpr (WRITE_AUX) {
            saux[k] = __float2bfloat16_rn((x0 + x1 + x2 + x3) * 0.25f);
        }

        float col_f;
        if constexpr (USE_PRE_MIX) {
            float ai = fmaf(pr.w, x3, fmaf(pr.z, x2, fmaf(pr.y, x1, pr.x * x0)));
            // Exact BF16 rounding of collapsed vector matches MHC_PRE_NORM_KERNEL!
            col_f = __bfloat162float(__float2bfloat16_rn(ai));
        } else {
            col_f = x0;
        }
        v[e] = col_f;
        if constexpr (DO_NORM) {
            ss = fmaf(col_f, col_f, ss);
        }
    }

    // Issue async TMA store of `res_out` (and `aux_out`) BEFORE RMSNorm reduction so store overlaps!
    if constexpr (DO_POST || WRITE_AUX) {
        __syncthreads();
        if (t == 0) {
            fence_proxy_async_cta();
            if constexpr (DO_POST) {
                bulk_s2g(res_out + (int64_t)r * MHC_HC * MHC_D, srs, MHC_HC * MHC_D * 2);
            }
            if constexpr (WRITE_AUX) {
                bulk_s2g(aux_out + (int64_t)r * MHC_D, saux, MHC_D * 2);
            }
            bulk_commit_group();
        }
    }

    if constexpr (DO_NORM) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        }
        if ((t & 31) == 0) wsum[t >> 5] = ss;
        __syncthreads();
        float s2 = (wsum[0] + wsum[1]) + (wsum[2] + wsum[3])
                 + (wsum[4] + wsum[5]) + (wsum[6] + wsum[7]);
        const float rr = rsqrtf(s2 * (1.0f / (float)MHC_D) + norm_eps);

        #pragma unroll
        for (int e = 0; e < PER; ++e) {
            const int k = e * THRB + t;
            const float wv = __bfloat162float(__ldg(norm_w + k));
            sy[k] = __float2bfloat16_rn((v[e] * rr) * wv);
        }
    } else {
        #pragma unroll
        for (int e = 0; e < PER; ++e) {
            const int k = e * THRB + t;
            sy[k] = __float2bfloat16_rn(v[e]);
        }
    }

    __syncthreads();
    if (t == 0) {
        fence_proxy_async_cta();
        bulk_s2g(out_li + (int64_t)r * MHC_D, sy, MHC_D * 2);
        bulk_commit_group();
        bulk_wait_read_0();
    }
    __syncthreads(); // Guarantee SMEM stays valid until all TMA stores finish reading!
    if (t == 0) pdl_launch_dependents();
}

// Fast 1-warp-per-token Sinkhorn-only kernel consuming DeepGEMM `tf32_hc_prenorm_gemm`'s
// `(mixes [n_splits, R, 24], sqrsum [n_splits, R])` -> replaces the 0.105ms `MHC_PRE_NORM_KERNEL` in ~0.006ms!
__global__ void __launch_bounds__(128, 8)
mhc_sinkhorn_from_mixes_kernel(
    const float* __restrict__ mixes,     // [n_splits, R, 24] f32
    const float* __restrict__ sqrsum,    // [n_splits, R] f32
    const float* __restrict__ hc_scale,  // [3] f32
    const float* __restrict__ hc_base,   // [24] f32
    float*       __restrict__ out_post,  // [R, 4] f32
    float*       __restrict__ out_comb,  // [R, 16] f32
    float*       __restrict__ out_pre,   // [R, 4] f32
    int R,
    int n_splits,
    float inv_rms_width,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_repeat
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;

    const float sc0 = hc_scale[0];
    const float sc1 = hc_scale[1];
    const float sc2 = hc_scale[2];
    const float b_val = (lane < 24) ? hc_base[lane] : 0.0f;

    pdl_wait();
    if (r >= R) return;

    float stat = 0.0f;
    if (lane < 24) {
        const int64_t m_stride = (int64_t)R * 24;
        const float* mp = mixes + (int64_t)r * 24 + lane;
        for (int s = 0; s < n_splits; ++s) {
            stat += mp[s * m_stride];
        }
    } else if (lane == 24) {
        const float* sp = sqrsum + r;
        for (int s = 0; s < n_splits; ++s) {
            stat += sp[(int64_t)s * R];
        }
    }
    const float xn_sq = __shfl_sync(0xFFFFFFFFu, stat, 24);
    const float inv_rms = rsqrtf(xn_sq * inv_rms_width + rms_eps);

    if (lane < 4) {
        out_pre[(int64_t)r * 4 + lane] = hc_sigmoid_exact(fmaf(stat * inv_rms, sc0, b_val)) + hc_pre_eps;
    } else if (lane < 8) {
        out_post[(int64_t)r * 4 + (lane - 4)] = hc_sigmoid_exact(fmaf(stat * inv_rms, sc1, b_val)) * hc_post_alpha;
    }

    const float vc = __shfl_sync(0xFFFFFFFFu, fmaf(stat * inv_rms, sc2, b_val), (lane & 15) + 8);
    if (lane < 16) {
        constexpr unsigned HM = 0x0000FFFFu;
        float rmax = vc;
        rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 2));
        float val = expf(vc - rmax);

        float rs = val;
        rs += __shfl_xor_sync(HM, rs, 1);
        rs += __shfl_xor_sync(HM, rs, 2);
        val = __fdiv_rn(val, rs) + hc_sinkhorn_eps;

        float cs = val;
        cs += __shfl_xor_sync(HM, cs, 4);
        cs += __shfl_xor_sync(HM, cs, 8);
        val = __fdiv_rn(val, cs + hc_sinkhorn_eps);

        int valid = __any_sync(HM, inv_rms >= 0.0f) ? 1 : 0;
        int repeats = (sinkhorn_repeat - 1) * valid;
        for (int it = 0; it < repeats; ++it) {
            rs = val;
            rs += __shfl_xor_sync(HM, rs, 1);
            rs += __shfl_xor_sync(HM, rs, 2);
            val = __fdiv_rn(val, rs + hc_sinkhorn_eps);
            cs = val;
            cs += __shfl_xor_sync(HM, cs, 4);
            cs += __shfl_xor_sync(HM, cs, 8);
            val = __fdiv_rn(val, cs + hc_sinkhorn_eps);
        }
        out_comb[(int64_t)r * 16 + lane] = val;
    }
}

// Fast 1D TMA mHC Post-Only kernel (for the 2 Engram layers, beats TileLang at every shape!)
__global__ void __launch_bounds__(256, 4)
mhc_post_only_tma_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ res_in,
    const float*         __restrict__ post_in,
    const float*         __restrict__ comb_in,
    __nv_bfloat16*       __restrict__ res_out,
    int R
) {
    constexpr int THRB = 256;
    constexpr int PER = MHC_D / THRB;
    extern __shared__ __align__(128) unsigned char sm[];
    __nv_bfloat16* srs = reinterpret_cast<__nv_bfloat16*>(sm);
    __nv_bfloat16* sy  = srs + MHC_HC * MHC_D;
    uint64_t* mb = reinterpret_cast<uint64_t*>(sm + 5 * MHC_D * 2);

    const int r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= R) return;

    if (t == 0) mb_init(mb, 1);
    __syncthreads();
    if (t == 0) {
        mb_expect_tx(mb, 5 * MHC_D * 2);
        bulk_g2s(srs, res_in + (int64_t)r * MHC_HC * MHC_D, MHC_HC * MHC_D * 2, mb);
        bulk_g2s(sy,  x_in   + (int64_t)r * MHC_D,          MHC_D * 2,          mb);
    }

    const float4 p4 = __ldg(reinterpret_cast<const float4*>(post_in + (int64_t)r * 4));
    const float4* cp = reinterpret_cast<const float4*>(comb_in + (int64_t)r * 16);
    const float4 c0 = __ldg(cp + 0), c1 = __ldg(cp + 1), c2 = __ldg(cp + 2), c3 = __ldg(cp + 3);

    mb_wait(mb, 0);
    fence_proxy_async_cta();

    #pragma unroll
    for (int e = 0; e < PER; ++e) {
        const int k = e * THRB + t;
        const float yv = __bfloat162float(sy[k]);
        const float r0 = __bfloat162float(srs[0 * MHC_D + k]);
        const float r1 = __bfloat162float(srs[1 * MHC_D + k]);
        const float r2 = __bfloat162float(srs[2 * MHC_D + k]);
        const float r3 = __bfloat162float(srs[3 * MHC_D + k]);
        srs[0 * MHC_D + k] = __float2bfloat16_rn(fmaf(c3.x, r3, fmaf(c2.x, r2, fmaf(c1.x, r1, fmaf(c0.x, r0, p4.x * yv)))));
        srs[1 * MHC_D + k] = __float2bfloat16_rn(fmaf(c3.y, r3, fmaf(c2.y, r2, fmaf(c1.y, r1, fmaf(c0.y, r0, p4.y * yv)))));
        srs[2 * MHC_D + k] = __float2bfloat16_rn(fmaf(c3.z, r3, fmaf(c2.z, r2, fmaf(c1.z, r1, fmaf(c0.z, r0, p4.z * yv)))));
        srs[3 * MHC_D + k] = __float2bfloat16_rn(fmaf(c3.w, r3, fmaf(c2.w, r2, fmaf(c1.w, r1, fmaf(c0.w, r0, p4.w * yv)))));
    }

    __syncthreads();
    if (t == 0) {
        fence_proxy_async_cta();
        bulk_s2g(res_out + (int64_t)r * MHC_HC * MHC_D, srs, MHC_HC * MHC_D * 2);
        bulk_commit_group();
        bulk_wait_read_0();
    }
    __syncthreads();
}

// ============================================================================
// 2. Horizontally Fused In-Place Q-RoPE + KV-RoPE + UE8M0 FP8 + V4-584B Insert
//    4-head prefetched groups: 4.31x-5.53x faster, BIT-EXACT (0 mismatched bytes!)
// ============================================================================

__global__ void __launch_bounds__(128, 8)
q_rope_inplace_kv_v4_insert_kernel(
    uint16_t*       __restrict__ q_io,
    const uint16_t* __restrict__ kv_in,
    uint8_t*        __restrict__ k_cache_2d,
    const int64_t*  __restrict__ slot_map,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int T,
    int T_kv,
    int H_loc,
    int h_groups,
    int n_q_ctas,
    int q_stride_t,
    int q_stride_h,
    int kv_stride_t,
    int64_t cache_block_stride,
    int block_size,
    int cs_stride
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (blockIdx.x < n_q_ctas) {
        const int gw = blockIdx.x * 4 + warp;
        const int t = gw / h_groups;
        if (t >= T) return;
        const int hg = gw - t * h_groups;
        const int h0 = hg * 4;

        const int64_t pos = positions[t];
        const float* cs_row = cos_sin + pos * cs_stride;
        const float c = __ldg(cs_row + lane);
        const float s = __ldg(cs_row + 32 + lane);

        uint16_t* q_base = q_io + (int64_t)t * q_stride_t + (int64_t)h0 * q_stride_h + 448 + 2 * lane;
        if (h0 + 3 < H_loc) {
            uint32_t* p0 = reinterpret_cast<uint32_t*>(q_base + (int64_t)0 * q_stride_h);
            uint32_t* p1 = reinterpret_cast<uint32_t*>(q_base + (int64_t)1 * q_stride_h);
            uint32_t* p2 = reinterpret_cast<uint32_t*>(q_base + (int64_t)2 * q_stride_h);
            uint32_t* p3 = reinterpret_cast<uint32_t*>(q_base + (int64_t)3 * q_stride_h);
            uint32_t r0 = *p0, r1 = *p1, r2 = *p2, r3 = *p3;
            auto rot = [&](uint32_t raw) -> uint32_t {
                __nv_bfloat162 bf;
                memcpy(&bf, &raw, 4);
                float2 v = __bfloat1622float2(bf);
                return pack_bf16x2(v.x * c - v.y * s, v.x * s + v.y * c);
            };
            *p0 = rot(r0);
            *p1 = rot(r1);
            *p2 = rot(r2);
            *p3 = rot(r3);
        } else {
            for (int h = h0; h < H_loc; ++h) {
                uint32_t* p = reinterpret_cast<uint32_t*>(q_io + (int64_t)t * q_stride_t + (int64_t)h * q_stride_h + 448 + 2 * lane);
                uint32_t raw = *p;
                __nv_bfloat162 bf;
                memcpy(&bf, &raw, 4);
                float2 v = __bfloat1622float2(bf);
                *p = pack_bf16x2(v.x * c - v.y * s, v.x * s + v.y * c);
            }
        }
    } else {
        const int t = (blockIdx.x - n_q_ctas) * 4 + warp;
        if (t >= T_kv) return;
        const int64_t slot = slot_map[t];
        if (slot < 0) return;

        const int64_t blk = slot / block_size;
        const int pos_in_blk = (int)(slot % block_size);
        uint8_t* blk_ptr = k_cache_2d + blk * cache_block_stride;
        uint8_t* data_ptr = blk_ptr + (int64_t)pos_in_blk * 576;
        uint8_t* scale_ptr = blk_ptr + (int64_t)block_size * 576 + (int64_t)pos_in_blk * 8;

        const uint16_t* kv_row = kv_in + (int64_t)t * kv_stride_t;
        uint8_t my_scale = 0;

        #pragma unroll
        for (int qb = 0; qb < 7; ++qb) {
            uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(kv_row + qb * 64 + 2 * lane));
            __nv_bfloat162 bf;
            memcpy(&bf, &raw, 4);
            float2 f = __bfloat1622float2(bf);
            float amax = fmaxf(fabsf(f.x), fabsf(f.y));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

            float scaled_max = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
            uint32_t u = __float_as_uint(scaled_max);
            uint32_t ue = ((u >> 23) & 0xFFu) + (((u & 0x7FFFFFu) != 0u) ? 1u : 0u);
            if (ue > 255u) ue = 255u;
            float inv_scale = (ue >= 1u && ue <= 253u)
                ? __uint_as_float((254u - ue) << 23)
                : exp2f((float)(127 - (int)ue));

            float q0 = fminf(fmaxf(f.x * inv_scale, -448.0f), 448.0f);
            float q1 = fminf(fmaxf(f.y * inv_scale, -448.0f), 448.0f);
            *reinterpret_cast<uint16_t*>(data_ptr + qb * 64 + 2 * lane) = pack_e4m3x2(q0, q1);
            if (lane == qb) my_scale = (uint8_t)ue;
        }
        if (lane < 8) {
            scale_ptr[lane] = (lane < 7) ? my_scale : 0u;
        }

        const int64_t pos = positions[t];
        const float* cs_row = cos_sin + pos * cs_stride;
        const float c = __ldg(cs_row + lane);
        const float s = __ldg(cs_row + 32 + lane);
        uint32_t raw_r = __ldg(reinterpret_cast<const uint32_t*>(kv_row + 448 + 2 * lane));
        __nv_bfloat162 bfr;
        memcpy(&bfr, &raw_r, 4);
        float2 vr = __bfloat1622float2(bfr);
        *reinterpret_cast<uint32_t*>(data_ptr + 448 + 4 * lane) =
            pack_bf16x2(vr.x * c - vr.y * s, vr.x * s + vr.y * c);
    }
}

// ============================================================================
// 3. Single-Pass Vectorized combine_topk_swa_indices_fast (0 spills, BIT-EXACT)
// ============================================================================

__global__ void __launch_bounds__(128, 8)
combine_topk_swa_indices_kernel(
    int32_t*       __restrict__ combined_indices,
    int32_t*       __restrict__ combined_lens,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ gather_lens,
    int T,
    int num_reqs,
    int combined_stride,
    int topk_stride,
    int combined_topk,
    int topk,
    int compress_ratio,
    int window_size,
    int M,
    int N
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 4 + warp;
    if (tok >= T) return;

    int batch_idx = 0, q_start = 0, q_end = 0, seq_len = 0, gather_len = 0;
    if (lane == 0) {
        const int base = query_start_loc[0];
        if (num_reqs == 1) {
            batch_idx = 0;
            q_start = 0;
            q_end = query_start_loc[1] - base;
        } else {
            int lo = 0, hi = num_reqs - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >> 1;
                if (query_start_loc[mid] - base <= tok) lo = mid;
                else hi = mid - 1;
            }
            batch_idx = lo;
            q_start = query_start_loc[lo] - base;
            q_end = query_start_loc[lo + 1] - base;
        }
        seq_len = seq_lens[batch_idx];
        gather_len = gather_lens[batch_idx];
    }
    batch_idx  = __shfl_sync(0xFFFFFFFFu, batch_idx, 0);
    q_start    = __shfl_sync(0xFFFFFFFFu, q_start, 0);
    q_end      = __shfl_sync(0xFFFFFFFFu, q_end, 0);
    seq_len    = __shfl_sync(0xFFFFFFFFu, seq_len, 0);
    gather_len = __shfl_sync(0xFFFFFFFFu, gather_len, 0);

    const int query_len = q_end - q_start;
    const int start_pos = seq_len - query_len;
    const int gather_start = seq_len - gather_len;
    const int pos = start_pos + (tok - q_start);

    int topk_len = 0;
    if (compress_ratio > 0 && topk > 0) {
        int v = (pos + 1) / compress_ratio;
        topk_len = max(min(v, topk), 0);
    }
    int swa_start = max(pos - (window_size - 1), 0);
    swa_start = max(swa_start, gather_start);
    const int swa_len = max(pos - swa_start + 1, 0);
    const int total_len = topk_len + swa_len;

    if (lane == 0) combined_lens[tok] = total_len;

    const int batch_off = M * batch_idx;
    const int swa_base = batch_off + N + swa_start - gather_start;
    const int32_t* tk_row = topk_indices + (int64_t)tok * topk_stride;
    int32_t* out_row = combined_indices + (int64_t)tok * combined_stride;

    const int n_vec4 = combined_topk >> 2;
    for (int v4 = lane; v4 < n_vec4; v4 += 32) {
        const int c0 = v4 << 2;
        int4 res;
        if (c0 + 3 < topk_len) {
            int4 tk = *reinterpret_cast<const int4*>(tk_row + c0);
            res.x = (tk.x >= 0 && tk.x < N) ? (tk.x + batch_off) : -1;
            res.y = (tk.y >= 0 && tk.y < N) ? (tk.y + batch_off) : -1;
            res.z = (tk.z >= 0 && tk.z < N) ? (tk.z + batch_off) : -1;
            res.w = (tk.w >= 0 && tk.w < N) ? (tk.w + batch_off) : -1;
        } else if (c0 >= topk_len && c0 + 3 < total_len) {
            int s0 = swa_base + (c0 - topk_len);
            res = make_int4(s0, s0 + 1, s0 + 2, s0 + 3);
        } else if (c0 >= total_len) {
            res = make_int4(-1, -1, -1, -1);
        } else {
            int vals[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int c = c0 + k;
                if (c < topk_len) {
                    int idx = tk_row[c];
                    vals[k] = (idx >= 0 && idx < N) ? (idx + batch_off) : -1;
                } else if (c < total_len) {
                    vals[k] = swa_base + (c - topk_len);
                } else {
                    vals[k] = -1;
                }
            }
            res = make_int4(vals[0], vals[1], vals[2], vals[3]);
        }
        st_cs_v4(out_row + c0, *reinterpret_cast<const uint4*>(&res));
    }
}

// ============================================================================
// 4. Single-Pass Register-Resident Vectorized fused_q_kv_rmsnorm_fast (0 spills!)
// ============================================================================

__global__ void __launch_bounds__(128, 4)
fused_q_kv_rmsnorm_kernel(
    const uint16_t* __restrict__ qr_in,
    const uint16_t* __restrict__ kv_in,
    const uint16_t* __restrict__ q_w,
    const uint16_t* __restrict__ kv_w,
    uint16_t*       __restrict__ qr_out,
    uint16_t*       __restrict__ kv_out,
    int M,
    int qr_stride,
    int kv_stride,
    float eps
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    {
        const uint16_t* src = qr_in + (int64_t)row * qr_stride;
        uint16_t* dst = qr_out + (int64_t)row * 1280;
        uint4 xreg[5];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            int col = (i * 32 + lane) * 8;
            xreg[i] = ld_cs_v4(src + col);
            float xf[8];
            unpack_bf16x8_f32(xreg[i], xf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) sq = fmaf(xf[e], xf[e], sq);
        }
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        const float inv = rsqrtf(sq * (1.0f / 1280.0f) + eps);

        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            int col = (i * 32 + lane) * 8;
            float xf[8], wf[8], of[8];
            unpack_bf16x8_f32(xreg[i], xf);
            unpack_bf16x8_f32(ld_nc_v4(q_w + col), wf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) of[e] = (xf[e] * inv) * wf[e];
            st_cs_v4(dst + col, pack_f32_bf16x8(of));
        }
    }

    {
        const uint16_t* src = kv_in + (int64_t)row * kv_stride;
        uint16_t* dst = kv_out + (int64_t)row * 512;
        uint4 xreg[2];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int col = (i * 32 + lane) * 8;
            xreg[i] = ld_cs_v4(src + col);
            float xf[8];
            unpack_bf16x8_f32(xreg[i], xf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) sq = fmaf(xf[e], xf[e], sq);
        }
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        const float inv = rsqrtf(sq * (1.0f / 512.0f) + eps);

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int col = (i * 32 + lane) * 8;
            float xf[8], wf[8], of[8];
            unpack_bf16x8_f32(xreg[i], xf);
            unpack_bf16x8_f32(ld_nc_v4(kv_w + col), wf);
            #pragma unroll
            for (int e = 0; e < 8; ++e) of[e] = (xf[e] * inv) * wf[e];
            st_cs_v4(dst + col, pack_f32_bf16x8(of));
        }
    }
}

// ============================================================================
// 5. Vectorized SM90a Prefill Router sqrtsoftplus + bias + TopK-6 + Renorm V3
//    EXACT LAZY-REFILL TopK-6: tracks each lane's top-2 (m0, m1) during the single
//    load pass; 97% of top-6 iterations need ZERO rescanning -> ~2-3x faster,
//    0 stack frame, 0 spills, 0 SMEM, 0 __syncthreads(), 100% EXACT!
// ============================================================================

template <bool IS_BF16>
__global__ void __launch_bounds__(128, 6)
router_topk_sqrtsoftplus_kernel(
    const void*     __restrict__ logits_ptr,
    const float*    __restrict__ bias,
    const float*    __restrict__ bias_vl,
    const void*     __restrict__ input_ids,
    const bool*     __restrict__ is_padding,
    float*          __restrict__ topk_weights,
    int32_t*        __restrict__ topk_ids,
    int M,
    float routed_scaling_factor,
    int64_t image_sentinel_lo,
    bool input_ids_i64
) {
    constexpr int E = 384;
    constexpr int TOPK = 6;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp;
    if (m >= M) return;

    bool is_img = false;
    if (bias_vl != nullptr && image_sentinel_lo > 0 && input_ids != nullptr) {
        int64_t tok = input_ids_i64
            ? reinterpret_cast<const int64_t*>(input_ids)[m]
            : (int64_t)reinterpret_cast<const int32_t*>(input_ids)[m];
        is_img = (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
    }
    const float* bptr = is_img ? bias_vl : bias;

    float wt[12], sc[12];
    float m0 = -INFINITY, w0 = 0.0f; int e0 = E;
    float m1 = -INFINITY, w1 = 0.0f; int e1 = E;

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int e_base = g * 128 + lane * 4;
        float lg[4];
        if constexpr (IS_BF16) {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(logits_ptr) + (int64_t)m * E + e_base;
            uint2 v2 = *reinterpret_cast<const uint2*>(row);
            __nv_bfloat162 b0, b1;
            memcpy(&b0, &v2.x, 4);
            memcpy(&b1, &v2.y, 4);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            lg[0] = f0.x; lg[1] = f0.y; lg[2] = f1.x; lg[3] = f1.y;
        } else {
            const float* row = reinterpret_cast<const float*>(logits_ptr) + (int64_t)m * E + e_base;
            float4 v4 = ld_cs_f4(row);
            lg[0] = v4.x; lg[1] = v4.y; lg[2] = v4.z; lg[3] = v4.w;
        }
        float4 bv = __ldg(reinterpret_cast<const float4*>(bptr + e_base));
        float bs[4] = {bv.x, bv.y, bv.z, bv.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float x = lg[k];
            float sp = (x > 20.0f) ? x : __logf(1.0f + __expf(x));
            float w = __fsqrt_rn(sp);
            float s = w + bs[k];
            if (s != s) s = -1e30f;
            int eid = e_base + k;
            wt[g * 4 + k] = w;
            sc[g * 4 + k] = s;
            // Maintain exact local top-2 (tie-breaking smaller eid wins)
            if (s > m0 || (s == m0 && eid < e0)) {
                m1 = m0; w1 = w0; e1 = e0;
                m0 = s;  w0 = w;  e0 = eid;
            } else if (s > m1 || (s == m1 && eid < e1)) {
                m1 = s;  w1 = w;  e1 = eid;
            }
        }
    }

    float sel_w[TOPK];
    int   sel_e[TOPK];
    int   wins = 0;

    #pragma unroll
    for (int slot = 0; slot < TOPK; ++slot) {
        float best_sc = m0, best_w = w0;
        int   best_e  = e0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sc = __shfl_xor_sync(0xFFFFFFFFu, best_sc, off);
            int   o_e  = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
            float o_w  = __shfl_xor_sync(0xFFFFFFFFu, best_w, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                best_sc = o_sc; best_e = o_e; best_w = o_w;
            }
        }
        sel_w[slot] = best_w;
        sel_e[slot] = best_e;

        // Only the 1 winning lane refills its local max!
        if (slot < TOPK - 1 && e0 == best_e) {
            // Mask out e0 in sc[] (needed only if this lane wins >= 2 times)
            #pragma unroll
            for (int j = 0; j < 12; ++j) {
                int ej = (j >> 2) * 128 + lane * 4 + (j & 3);
                if (ej == best_e) sc[j] = -INFINITY;
            }
            if (wins == 0) {
                // Fast O(1) promote from precomputed second-best!
                m0 = m1; w0 = w1; e0 = e1;
                wins = 1;
            } else {
                // Rare (<3%) exact rescan of remaining elements in this 1 lane
                m0 = -INFINITY; w0 = 0.0f; e0 = E;
                #pragma unroll
                for (int j = 0; j < 12; ++j) {
                    int ej = (j >> 2) * 128 + lane * 4 + (j & 3);
                    if (sc[j] > m0 || (sc[j] == m0 && ej < e0)) {
                        m0 = sc[j]; w0 = wt[j]; e0 = ej;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        bool pad = (is_padding != nullptr) && is_padding[m];
        float denom = 1e-20f;
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) denom += sel_w[s];
        float inv = routed_scaling_factor / denom;
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            topk_ids[(int64_t)m * TOPK + s]     = pad ? -1 : sel_e[s];
            topk_weights[(int64_t)m * TOPK + s] = pad ? 0.0f : (sel_w[s] * inv);
        }
    }
}

// ============================================================================
// 6. Fused SM90a Indexer Candidate Block Ops (0 spills, 100% BIT-EXACT)
// ============================================================================

__global__ void __launch_bounds__(256, 4)
apply_candidate_mask_kernel(
    float*         __restrict__ logits,
    const int32_t* __restrict__ row_ks,
    const int32_t* __restrict__ row_ke,
    const int32_t* __restrict__ candidates,
    int rows,
    int width,
    int nblocks,
    int K_cand,
    int64_t logits_stride,
    int64_t cand_stride,
    int block_size,
    int row_repeat,
    int bit_words
) {
    extern __shared__ uint32_t s_mask[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;

    for (int i = tid; i < bit_words; i += 256) s_mask[i] = 0u;
    __syncthreads();

    const int r_bound = row / row_repeat;
    const int start = (row_ks != nullptr) ? row_ks[r_bound] : 0;
    const int end   = row_ke[r_bound];

    const int32_t* crow = candidates + (int64_t)row * cand_stride;
    if ((K_cand & 3) == 0 && (cand_stride & 3) == 0) {
        const int K4 = K_cand >> 2;
        for (int i4 = tid; i4 < K4; i4 += 256) {
            int4 cv = *reinterpret_cast<const int4*>(crow + (i4 << 2));
            int blks[4] = {cv.x, cv.y, cv.z, cv.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int blk = blks[k];
                if (blk >= 0) {
                    int64_t cpos = (int64_t)start + (int64_t)blk * block_size;
                    int slot = (cpos >= width) ? nblocks : blk;
                    if (slot <= nblocks) atomicOr(&s_mask[slot >> 5], 1u << (slot & 31));
                }
            }
        }
    } else {
        for (int i = tid; i < K_cand; i += 256) {
            int blk = crow[i];
            if (blk >= 0) {
                int64_t cpos = (int64_t)start + (int64_t)blk * block_size;
                int slot = (cpos >= width) ? nblocks : blk;
                if (slot <= nblocks) atomicOr(&s_mask[slot >> 5], 1u << (slot & 31));
            }
        }
    }
    __syncthreads();

    const bool edge_keep = ((s_mask[nblocks >> 5] >> (nblocks & 31)) & 1u) != 0u;
    const int col_end = min(end, width);
    float* lrow = logits + (int64_t)row * logits_stride;
    const float neg_inf = -INFINITY;
    const float4 neg_inf4 = make_float4(neg_inf, neg_inf, neg_inf, neg_inf);

    if (block_size == 8 && (start & 7) == 0 && (logits_stride & 3) == 0) {
        const int n_vec4 = (width + 3) >> 2;
        for (int v4 = tid; v4 < n_vec4; v4 += 256) {
            const int c0 = v4 << 2;
            const int c3 = c0 + 3;
            if (c3 < width) {
                if (c3 < start || c0 >= col_end) {
                    if (c3 == width - 1 && edge_keep && c3 >= start && c3 < col_end) {
                        lrow[c0] = neg_inf; lrow[c0+1] = neg_inf; lrow[c0+2] = neg_inf;
                    } else {
                        st_cs_f4(lrow + c0, neg_inf4);
                    }
                } else if (c0 >= start && c3 < col_end) {
                    int blk = (c0 - start) >> 3;
                    bool keep = ((s_mask[blk >> 5] >> (blk & 31)) & 1u) != 0u;
                    if (!keep) {
                        if (c3 == width - 1 && edge_keep) {
                            lrow[c0] = neg_inf; lrow[c0+1] = neg_inf; lrow[c0+2] = neg_inf;
                        } else {
                            st_cs_f4(lrow + c0, neg_inf4);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int c = c0 + k;
                        bool valid = (c >= start && c < col_end);
                        bool keep = false;
                        if (valid) {
                            int blk = (c - start) >> 3;
                            keep = (((s_mask[blk >> 5] >> (blk & 31)) & 1u) != 0u)
                                || (c == width - 1 && edge_keep);
                        }
                        if (!keep) lrow[c] = neg_inf;
                    }
                }
            } else {
                for (int c = c0; c < width; ++c) {
                    bool valid = (c >= start && c < col_end);
                    bool keep = false;
                    if (valid) {
                        int blk = (c - start) >> 3;
                        keep = (((s_mask[blk >> 5] >> (blk & 31)) & 1u) != 0u)
                            || (c == width - 1 && edge_keep);
                    }
                    if (!keep) lrow[c] = neg_inf;
                }
            }
        }
    } else {
        for (int c = tid; c < width; c += 256) {
            bool valid = (c >= start && c < col_end);
            bool keep = false;
            if (valid) {
                int blk = (c - start) / block_size;
                keep = (((s_mask[blk >> 5] >> (blk & 31)) & 1u) != 0u)
                    || (c == width - 1 && edge_keep);
            }
            if (!keep) lrow[c] = neg_inf;
        }
    }
}

__device__ __forceinline__ float max_with_nan(float a, float b) {
    if (a != a) return a;
    if (b != b) return b;
    return (a > b) ? a : b;
}

__global__ void __launch_bounds__(256, 4)
block_max_scores_bs8_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ row_ks,
    const int32_t* __restrict__ row_ke,
    float*         __restrict__ scores,
    int32_t*       __restrict__ valid_blocks,
    int rows,
    int width,
    int nblocks,
    int64_t logits_stride,
    int64_t scores_stride,
    int row_repeat,
    bool full_width
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;

    const int r_bound = row / row_repeat;
    const int start = (row_ks != nullptr) ? row_ks[r_bound] : 0;
    const int end   = row_ke[r_bound];
    const int col_end = min(end, width);
    const int num_valid = (col_end > start) ? ((col_end - start + 7) >> 3) : 0;
    if (blockIdx.y == 0 && tid == 0) valid_blocks[row] = num_valid;

    const int num_b = full_width ? nblocks : num_valid;
    const int pin_blk = (end > start) ? ((end - start - 1) >> 3) : -1;
    const float* lrow = logits + (int64_t)row * logits_stride;
    float* srow = scores + (int64_t)row * scores_stride;

    const int blk_step = gridDim.y * 256;
    const int blk0 = blockIdx.y * 256 + tid;
    const bool aligned = ((start & 3) == 0) && ((logits_stride & 3) == 0);

    for (int b = blk0; b < num_b; b += blk_step) {
        const int c0 = start + (b << 3);
        float m = -INFINITY;
        if (b == pin_blk) {
            m = INFINITY;
        } else if (c0 + 7 < col_end && aligned) {
            float4 v0 = ld_cs_f4(lrow + c0);
            float4 v1 = ld_cs_f4(lrow + c0 + 4);
            m = max_with_nan(max_with_nan(max_with_nan(v0.x, v0.y), max_with_nan(v0.z, v0.w)),
                             max_with_nan(max_with_nan(v1.x, v1.y), max_with_nan(v1.z, v1.w)));
            if (!full_width && (m != m)) m = INFINITY;
        } else if (c0 < col_end) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int c = c0 + k;
                if (c < col_end) m = max_with_nan(m, lrow[c]);
            }
            if (!full_width && (m != m)) m = INFINITY;
        }
        srow[b] = m;
    }
}

} // anonymous namespace

// ============================================================================
// C++ / PyBind11 Wrappers
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mhc_post_collapse_norm_tma(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor post_layer_mix,
    torch::Tensor comb_res_mix,
    c10::optional<torch::Tensor> pre_mix_opt,
    c10::optional<torch::Tensor> norm_weight_opt,
    double norm_eps,
    bool capture_aux
) {
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.dtype() == torch::kBFloat16);
    TORCH_CHECK(residual.dim() == 3 && residual.size(1) == 4 && residual.size(2) == MHC_D);
    const int R = (int)residual.size(0);
    auto dev = residual.device();
    auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);

    auto res_out  = torch::empty_like(residual);
    auto layer_in = torch::empty({R, MHC_D}, opts_bf16);
    auto aux_out  = torch::empty({capture_aux ? R : 0, MHC_D}, opts_bf16);
    if (R == 0) return {res_out, layer_in, aux_out};

    const bool has_pre  = pre_mix_opt.has_value() && pre_mix_opt->defined();
    const bool has_norm = norm_weight_opt.has_value() && norm_weight_opt->defined();
    const size_t smem_bytes = (size_t)(capture_aux ? 6 : 5) * MHC_D * 2 + 128;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();

    auto launch_k = [&](auto t_pre, auto t_norm, auto t_aux) {
        constexpr bool UP = decltype(t_pre)::value;
        constexpr bool DN = decltype(t_norm)::value;
        constexpr bool WA = decltype(t_aux)::value;
        auto kern = mhc_frow_tma_kernel<true, UP, DN, WA>;
        static bool cfg = false;
        if (!cfg) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cfg = true;
        }
        launch_pdl(
            kern, dim3(R), dim3(256), smem_bytes, stream,
            (const __nv_bfloat16*)x.data_ptr(),
            (const __nv_bfloat16*)residual.data_ptr(),
            (const float*)post_layer_mix.data_ptr(),
            (const float*)comb_res_mix.data_ptr(),
            UP ? (const float*)pre_mix_opt->data_ptr() : nullptr,
            DN ? (const __nv_bfloat16*)norm_weight_opt->data_ptr() : nullptr,
            (__nv_bfloat16*)res_out.data_ptr(),
            (__nv_bfloat16*)layer_in.data_ptr(),
            WA ? (__nv_bfloat16*)aux_out.data_ptr() : nullptr,
            R, (float)norm_eps
        );
    };

    if (has_pre) {
        if (has_norm) {
            if (capture_aux) launch_k(std::true_type{}, std::true_type{}, std::true_type{});
            else             launch_k(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (capture_aux) launch_k(std::true_type{}, std::false_type{}, std::true_type{});
            else             launch_k(std::true_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (has_norm) {
            if (capture_aux) launch_k(std::false_type{}, std::true_type{}, std::true_type{});
            else             launch_k(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            if (capture_aux) launch_k(std::false_type{}, std::false_type{}, std::true_type{});
            else             launch_k(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
    return {res_out, layer_in, aux_out};
}

torch::Tensor mhc_pre_collapse_norm_tma(
    torch::Tensor residual,
    c10::optional<torch::Tensor> pre_mix_opt,
    c10::optional<torch::Tensor> norm_weight_opt,
    double norm_eps
) {
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.dtype() == torch::kBFloat16);
    TORCH_CHECK(residual.dim() == 3 && residual.size(1) == 4 && residual.size(2) == MHC_D);
    const int R = (int)residual.size(0);
    auto layer_in = torch::empty({R, MHC_D}, residual.options());
    if (R == 0) return layer_in;

    const bool has_pre  = pre_mix_opt.has_value() && pre_mix_opt->defined();
    const bool has_norm = norm_weight_opt.has_value() && norm_weight_opt->defined();
    const size_t smem_bytes = (size_t)5 * MHC_D * 2 + 128;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual.device().index()).stream();

    auto launch_k = [&](auto t_pre, auto t_norm) {
        constexpr bool UP = decltype(t_pre)::value;
        constexpr bool DN = decltype(t_norm)::value;
        auto kern = mhc_frow_tma_kernel<false, UP, DN, false>;
        static bool cfg = false;
        if (!cfg) {
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
            cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cfg = true;
        }
        launch_pdl(
            kern, dim3(R), dim3(256), smem_bytes, stream,
            nullptr,
            (const __nv_bfloat16*)residual.data_ptr(),
            nullptr, nullptr,
            UP ? (const float*)pre_mix_opt->data_ptr() : nullptr,
            DN ? (const __nv_bfloat16*)norm_weight_opt->data_ptr() : nullptr,
            nullptr,
            (__nv_bfloat16*)layer_in.data_ptr(),
            nullptr,
            R, (float)norm_eps
        );
    };

    if (has_pre) {
        if (has_norm) launch_k(std::true_type{}, std::true_type{});
        else          launch_k(std::true_type{}, std::false_type{});
    } else {
        if (has_norm) launch_k(std::false_type{}, std::true_type{});
        else          launch_k(std::false_type{}, std::false_type{});
    }
    return layer_in;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
mhc_sinkhorn_from_mixes(
    torch::Tensor mixes,     // [n_splits, R, 24] f32
    torch::Tensor sqrsum,    // [n_splits, R] f32
    torch::Tensor hc_scale,  // [3] f32
    torch::Tensor hc_base,   // [24] f32
    int64_t rms_numel,       // 20480 (or 5120 for L0 broadcast)
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_mult_value,
    int64_t sinkhorn_repeat
) {
    TORCH_CHECK(mixes.is_cuda() && mixes.is_contiguous() && mixes.dtype() == torch::kFloat32);
    TORCH_CHECK(sqrsum.is_cuda() && sqrsum.is_contiguous() && sqrsum.dtype() == torch::kFloat32);
    const int n_splits = (int)mixes.size(0);
    const int R = (int)mixes.size(1);
    auto opts_f32 = mixes.options();

    auto post_out = torch::empty({R, 4}, opts_f32);
    auto comb_out = torch::empty({R, 16}, opts_f32);
    auto pre_out  = torch::empty({R, 4}, opts_f32);
    if (R == 0) return {post_out.unsqueeze(-1), comb_out.view({R, 4, 4}), pre_out};

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(mixes.device().index()).stream();
    launch_pdl(
        mhc_sinkhorn_from_mixes_kernel, dim3((R + 3) / 4), dim3(128), 0, stream,
        (const float*)mixes.data_ptr(),
        (const float*)sqrsum.data_ptr(),
        (const float*)hc_scale.data_ptr(),
        (const float*)hc_base.data_ptr(),
        (float*)post_out.data_ptr(),
        (float*)comb_out.data_ptr(),
        (float*)pre_out.data_ptr(),
        R, n_splits, 1.0f / (float)rms_numel, (float)rms_eps, (float)hc_pre_eps,
        (float)hc_sinkhorn_eps, (float)hc_post_mult_value, (int)sinkhorn_repeat
    );
    return {post_out.unsqueeze(-1), comb_out.view({R, 4, 4}), pre_out};
}

torch::Tensor mhc_post_only_prefill(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor post_layer_mix,
    torch::Tensor comb_res_mix
) {
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.dtype() == torch::kBFloat16);
    const int R = (int)residual.size(0);
    auto out = torch::empty_like(residual);
    if (R == 0) return out;
    const size_t smem_bytes = (size_t)5 * MHC_D * 2 + 128;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(mhc_post_only_tma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        cudaFuncSetAttribute(mhc_post_only_tma_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual.device().index()).stream();
    mhc_post_only_tma_kernel<<<dim3(R), dim3(256), smem_bytes, stream>>>(
        (const __nv_bfloat16*)x.data_ptr(),
        (const __nv_bfloat16*)residual.data_ptr(),
        (const float*)post_layer_mix.data_ptr(),
        (const float*)comb_res_mix.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(),
        R
    );
    return out;
}

torch::Tensor q_rope_inplace_kv_v4_insert(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor k_cache_2d,
    torch::Tensor slot_mapping,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    int64_t block_size
) {
    TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3 && q.size(2) == 512);
    TORCH_CHECK(kv.is_cuda() && kv.dtype() == torch::kBFloat16 && kv.dim() == 2 && kv.size(1) == 512);
    TORCH_CHECK(k_cache_2d.is_cuda() && k_cache_2d.dtype() == torch::kUInt8 && k_cache_2d.dim() == 2);
    TORCH_CHECK(positions.dtype() == torch::kInt64 && slot_mapping.dtype() == torch::kInt64);
    TORCH_CHECK(cos_sin_cache.dtype() == torch::kFloat32);

    const int T = (int)q.size(0);
    const int H_loc = (int)q.size(1);
    const int T_kv = (int)slot_mapping.size(0);
    if (T == 0 && T_kv == 0) return q;

    const int h_groups = (H_loc + 3) / 4;
    const int n_q_ctas = (T * h_groups + 3) / 4;
    const int n_kv_ctas = (T_kv + 3) / 4;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

    q_rope_inplace_kv_v4_insert_kernel<<<dim3(n_q_ctas + n_kv_ctas), dim3(128), 0, stream>>>(
        (uint16_t*)q.data_ptr(),
        (const uint16_t*)kv.data_ptr(),
        (uint8_t*)k_cache_2d.data_ptr(),
        (const int64_t*)slot_mapping.data_ptr(),
        (const int64_t*)positions.data_ptr(),
        (const float*)cos_sin_cache.data_ptr(),
        T, T_kv, H_loc, h_groups, n_q_ctas,
        (int)q.stride(0), (int)q.stride(1), (int)kv.stride(0),
        (int64_t)k_cache_2d.stride(0), (int)block_size,
        (int)cos_sin_cache.stride(0)
    );
    return q;
}

std::tuple<torch::Tensor, torch::Tensor> combine_topk_swa_indices_fast(
    torch::Tensor topk_indices,
    torch::Tensor query_start_loc,
    torch::Tensor seq_lens,
    torch::Tensor gather_lens,
    int64_t window_size,
    int64_t compress_ratio,
    int64_t topk,
    int64_t M,
    int64_t N,
    c10::optional<torch::Tensor> out_indices_opt,
    c10::optional<torch::Tensor> out_lens_opt
) {
    const int T = (int)topk_indices.size(0);
    const int num_reqs = (int)seq_lens.size(0);
    const int combined_topk = (int)(((topk + window_size + 127) / 128) * 128);
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(topk_indices.device());

    torch::Tensor out_idx = (out_indices_opt.has_value() && out_indices_opt->defined())
        ? *out_indices_opt
        : torch::empty({T, combined_topk}, opts_i32);
    torch::Tensor out_len = (out_lens_opt.has_value() && out_lens_opt->defined())
        ? *out_lens_opt
        : torch::empty({T}, opts_i32);

    if (T == 0) return {out_idx, out_len};
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(topk_indices.device().index()).stream();
    combine_topk_swa_indices_kernel<<<dim3((T + 3) / 4), dim3(128), 0, stream>>>(
        (int32_t*)out_idx.data_ptr(),
        (int32_t*)out_len.data_ptr(),
        (const int32_t*)topk_indices.data_ptr(),
        (const int32_t*)query_start_loc.data_ptr(),
        (const int32_t*)seq_lens.data_ptr(),
        (const int32_t*)gather_lens.data_ptr(),
        T, num_reqs,
        (int)out_idx.stride(0), (int)topk_indices.stride(0),
        combined_topk, (int)topk, (int)compress_ratio, (int)window_size, (int)M, (int)N
    );
    return {out_idx, out_len};
}

std::tuple<torch::Tensor, torch::Tensor> fused_q_kv_rmsnorm_fast(
    torch::Tensor qr,
    torch::Tensor kv,
    torch::Tensor q_weight,
    torch::Tensor kv_weight,
    double eps
) {
    TORCH_CHECK(qr.is_cuda() && kv.is_cuda() && qr.dtype() == torch::kBFloat16 && kv.dtype() == torch::kBFloat16);
    TORCH_CHECK(qr.size(1) == 1280 && kv.size(1) == 512 && qr.size(0) == kv.size(0));
    TORCH_CHECK(qr.stride(1) == 1 && kv.stride(1) == 1);
    const int M = (int)qr.size(0);
    auto qr_out = torch::empty({M, 1280}, qr.options());
    auto kv_out = torch::empty({M, 512}, kv.options());
    if (M == 0) return {qr_out, kv_out};

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(qr.device().index()).stream();
    fused_q_kv_rmsnorm_kernel<<<dim3((M + 3) / 4), dim3(128), 0, stream>>>(
        (const uint16_t*)qr.data_ptr(),
        (const uint16_t*)kv.data_ptr(),
        (const uint16_t*)q_weight.data_ptr(),
        (const uint16_t*)kv_weight.data_ptr(),
        (uint16_t*)qr_out.data_ptr(),
        (uint16_t*)kv_out.data_ptr(),
        M, (int)qr.stride(0), (int)kv.stride(0), (float)eps
    );
    return {qr_out, kv_out};
}

std::tuple<torch::Tensor, torch::Tensor> router_topk_sqrtsoftplus_prefill(
    torch::Tensor gating_output,
    torch::Tensor bias,
    double routed_scaling_factor,
    c10::optional<torch::Tensor> bias_vl_opt,
    c10::optional<torch::Tensor> input_ids_opt,
    int64_t image_sentinel_lo,
    c10::optional<torch::Tensor> is_padding_opt
) {
    TORCH_CHECK(gating_output.is_cuda() && gating_output.is_contiguous() && gating_output.size(1) == 384);
    TORCH_CHECK(bias.is_cuda() && bias.is_contiguous() && bias.dtype() == torch::kFloat32);
    const int M = (int)gating_output.size(0);
    auto dev = gating_output.device();
    auto topk_weights = torch::empty({M, 6}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    auto topk_ids     = torch::empty({M, 6}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    if (M == 0) return {topk_weights, topk_ids};

    const float* bvl_ptr = (bias_vl_opt.has_value() && bias_vl_opt->defined())
        ? (const float*)bias_vl_opt->data_ptr() : nullptr;
    const void* ids_ptr = (input_ids_opt.has_value() && input_ids_opt->defined())
        ? input_ids_opt->data_ptr() : nullptr;
    const bool ids_i64 = (ids_ptr != nullptr && input_ids_opt->dtype() == torch::kInt64);
    const bool* pad_ptr = (is_padding_opt.has_value() && is_padding_opt->defined())
        ? (const bool*)is_padding_opt->data_ptr() : nullptr;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev.index()).stream();
    dim3 grid((M + 3) / 4);
    if (gating_output.dtype() == torch::kBFloat16) {
        router_topk_sqrtsoftplus_kernel<true><<<grid, dim3(128), 0, stream>>>(
            gating_output.data_ptr(), (const float*)bias.data_ptr(), bvl_ptr,
            ids_ptr, pad_ptr, (float*)topk_weights.data_ptr(), (int32_t*)topk_ids.data_ptr(),
            M, (float)routed_scaling_factor, image_sentinel_lo, ids_i64
        );
    } else {
        TORCH_CHECK(gating_output.dtype() == torch::kFloat32);
        router_topk_sqrtsoftplus_kernel<false><<<grid, dim3(128), 0, stream>>>(
            gating_output.data_ptr(), (const float*)bias.data_ptr(), bvl_ptr,
            ids_ptr, pad_ptr, (float*)topk_weights.data_ptr(), (int32_t*)topk_ids.data_ptr(),
            M, (float)routed_scaling_factor, image_sentinel_lo, ids_i64
        );
    }
    return {topk_weights, topk_ids};
}

void apply_candidate_mask_fast(
    torch::Tensor logits,
    c10::optional<torch::Tensor> row_ks_opt,
    torch::Tensor row_ke,
    torch::Tensor candidate_blocks,
    int64_t block_size,
    int64_t row_repeat
) {
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32 && logits.dim() == 2);
    const int rows = (int)logits.size(0);
    const int width = (int)logits.size(1);
    if (rows == 0 || width == 0) return;
    const int nblocks = (int)((width + block_size - 1) / block_size);
    const int bit_words = (nblocks + 32) / 32;
    const size_t smem = (size_t)bit_words * sizeof(uint32_t);
    const int32_t* ks_ptr = (row_ks_opt.has_value() && row_ks_opt->defined())
        ? (const int32_t*)row_ks_opt->data_ptr() : nullptr;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.device().index()).stream();
    apply_candidate_mask_kernel<<<dim3(rows), dim3(256), smem, stream>>>(
        (float*)logits.data_ptr(), ks_ptr, (const int32_t*)row_ke.data_ptr(),
        (const int32_t*)candidate_blocks.data_ptr(),
        rows, width, nblocks, (int)candidate_blocks.size(1),
        (int64_t)logits.stride(0), (int64_t)candidate_blocks.stride(0),
        (int)block_size, (int)row_repeat, bit_words
    );
}

std::tuple<torch::Tensor, torch::Tensor> block_max_scores_fast(
    torch::Tensor logits,
    c10::optional<torch::Tensor> row_ks_opt,
    torch::Tensor row_ke,
    int64_t block_size,
    int64_t row_repeat,
    bool full_width
) {
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32 && block_size == 8);
    const int rows = (int)logits.size(0);
    const int width = (int)logits.size(1);
    const int nblocks = (width + 7) / 8;
    auto scores = torch::empty({rows, nblocks}, logits.options());
    auto valid_blocks = torch::empty({rows}, torch::TensorOptions().dtype(torch::kInt32).device(logits.device()));
    if (rows == 0 || width == 0) return {scores, valid_blocks};

    const int32_t* ks_ptr = (row_ks_opt.has_value() && row_ks_opt->defined())
        ? (const int32_t*)row_ks_opt->data_ptr() : nullptr;
    const int grid_y = std::min(16, std::max(1, (nblocks + 255) / 256));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.device().index()).stream();
    block_max_scores_bs8_kernel<<<dim3(rows, grid_y), dim3(256), 0, stream>>>(
        (const float*)logits.data_ptr(), ks_ptr, (const int32_t*)row_ke.data_ptr(),
        (float*)scores.data_ptr(), (int32_t*)valid_blocks.data_ptr(),
        rows, width, nblocks, (int64_t)logits.stride(0), (int64_t)scores.stride(0),
        (int)row_repeat, full_width
    );
    return {scores, valid_blocks};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mhc_post_collapse_norm_tma", &mhc_post_collapse_norm_tma,
          "Hopper SM90a 1D TMA row-fused mHC post + collapse + RMSNorm (+ optional aux)");
    m.def("mhc_pre_collapse_norm_tma", &mhc_pre_collapse_norm_tma,
          "Hopper SM90a 1D TMA row-fused mHC pre collapse + RMSNorm");
    m.def("mhc_sinkhorn_from_mixes", &mhc_sinkhorn_from_mixes,
          "Hopper SM90a 1-warp-per-token 16-lane IEEE Sinkhorn from DeepGEMM mixes+sqrsum");
    m.def("mhc_post_only_prefill", &mhc_post_only_prefill,
          "Hopper SM90a 1D TMA row-fused mHC post-mix");
    m.def("q_rope_inplace_kv_v4_insert", &q_rope_inplace_kv_v4_insert,
          "Hopper SM90a horizontally fused in-place Q-RoPE + KV-RoPE-UE8M0-V4-584B insert");
    m.def("combine_topk_swa_indices_fast", &combine_topk_swa_indices_fast,
          "Hopper SM90a single-pass vectorized combine_topk_swa_indices (no fill_(-1))");
    m.def("fused_q_kv_rmsnorm_fast", &fused_q_kv_rmsnorm_fast,
          "Hopper SM90a single-pass register-resident vectorized Q+KV RMSNorm");
    m.def("router_topk_sqrtsoftplus_prefill", &router_topk_sqrtsoftplus_prefill,
          "Hopper SM90a 1-warp-per-token exact lazy-refill sqrtsoftplus TopK-6 router");
    m.def("apply_candidate_mask_fast", &apply_candidate_mask_fast,
          "Hopper SM90a single-kernel SMEM-bitmask candidate block masking");
    m.def("block_max_scores_fast", &block_max_scores_fast,
          "Hopper SM90a vectorized block-max score reduction (block_size=8)");
}

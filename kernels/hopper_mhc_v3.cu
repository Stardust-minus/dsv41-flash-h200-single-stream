// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Contributors.
// Ideas adapted from Sequester-AG/ds41h (Apache-2.0) and BRRR (Apache-2.0):
//   - Early PDL stream serialization (ds41h pdl2.cuh)
//   - Fused single-launch mHC coefficients + Sinkhorn (ds41h mhcf.cu / mhc.cu)
//   - Two-term BF16 hi+lo MMA projection & Sinkhorn normalization (vLLM ampere/mhc.py)

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// Hopper SM90a mHC V3.3 Kernels (Dual TP=4 & TP=8, K=20480 & K=5120):
//
//   1. Exact 24-Row Swapped MMA (`pack_mhc_hilo_v3`):
//      - A = activations [16, 16], B = weights [16, 8], 3 N-tiles = exact 24 rows!
//      - 25% LESS HBM traffic (1.875 MiB vs 2.50 MiB), 1x 128-bit ld_x_v4 loads!
//      - 1 M-tile covers M=1..16, 2 M-tiles cover M=17..24 -> 0 spills!
//      - Supports 1-iter & 2-iter splits:
//          * K=20480: SPLITS=32 (WARPS=10, N_ITERS=2 -> 96+32=128<=132 SMs w/ Target!)
//                     SPLITS=40 (WARPS=8,  N_ITERS=2)
//                     SPLITS=64 (WARPS=10, N_ITERS=1 -> 64+64=128<=132 SMs w/ Draft!)
//                     SPLITS=80 (WARPS=8,  N_ITERS=1 -> solo speed demon!)
//          * K=5120:  SPLITS=20 (WARPS=8,  N_ITERS=1)
//                     SPLITS=40 (WARPS=4,  N_ITERS=1)
//   2. M-CTA Parallel Split-Reduce + Dual-Warp Zero-Shuffle Sinkhorn:
//      - dim3(M) CTAs (1 CTA per token on separate SMs -> eliminates M=12..24 cliff!).
//      - 8 warps (or 4 warps for SPLITS=20) reduce SPLITS in parallel (only 4..10 loads/warp!).
//      - Warp 0 (lane 0) runs 4x4 Zero-Shuffle Sinkhorn in registers while Warp 1
//        (lanes 0..7) computes pre[4] & post[4] sigmoids in parallel (0 divergence!).
//      - Early PDL launch overlap hides cold sc/base loads behind projection!
//   3. Fast PDL `mhc_post_collapse_v3` & `stream_mean_bf16_v3`.
// ============================================================================

namespace mhc_v3 {

__device__ __forceinline__ uint4 ld_w_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_x_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_act_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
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

__device__ __forceinline__ float sq_bf16x8(uint4 v) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    float s = f0.x * f0.x + f0.y * f0.y;
    s = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, s));
    s = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, s));
    s = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, s));
    return s;
}

__device__ __forceinline__ float hc_sigmoid_exact(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

template <bool FAST_DIV>
__device__ __forceinline__ float rcp_op(float x) {
    if constexpr (FAST_DIV) {
        float r;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
        return r;
    } else {
        return __fdiv_rn(1.0f, x);
    }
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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ---- Reusable Exact-24-Row MMA Projection Body ----
template <int M_TILES, int K32_TOTAL, int SPLITS, int WARPS, bool TRIGGER_EARLY_PDL>
__device__ __forceinline__ void mhc_proj_body_v3(
    const uint16_t* __restrict__ res_in,
    const uint4*    __restrict__ w_hilo,
    float*          __restrict__ partials, // [SPLITS, M, 32]
    int sp, int tid, int wk, int lane, int M
) {
    constexpr int K = K32_TOTAL * 32;
    constexpr int K32_PER_SP = K32_TOTAL / SPLITS;
    constexpr int N_ITERS = K32_PER_SP / WARPS;
    const int g = lane >> 2;
    const int t = lane & 3;

    float acc[M_TILES][3][4];
    float sq0[M_TILES], sq1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
            acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
        }
        sq0[mt] = 0.0f;
        sq1[mt] = 0.0f;
    }

    const int kg0 = sp * K32_PER_SP + wk;
    const uint4* wp0 = w_hilo + (int64_t)kg0 * 192 + lane;
    uint4 w00 = ld_w_v4(wp0 +   0), w01 = ld_w_v4(wp0 +  32);
    uint4 w10 = ld_w_v4(wp0 +  64), w11 = ld_w_v4(wp0 +  96);
    uint4 w20 = ld_w_v4(wp0 + 128), w21 = ld_w_v4(wp0 + 160);
    pdl_wait();

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kg = kg0 + it * WARPS;
        uint4 nw00, nw01, nw10, nw11, nw20, nw21;
        if constexpr (N_ITERS > 1) {
            if (it + 1 < N_ITERS) {
                const uint4* nwp = w_hilo + (int64_t)(kg + WARPS) * 192 + lane;
                nw00 = ld_w_v4(nwp +   0); nw01 = ld_w_v4(nwp +  32);
                nw10 = ld_w_v4(nwp +  64); nw11 = ld_w_v4(nwp +  96);
                nw20 = ld_w_v4(nwp + 128); nw21 = ld_w_v4(nwp + 160);
            }
        }

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int r0 = mt * 16 + g;
            int r1 = r0 + 8;
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
            if (r0 < M) {
                x0 = ld_x_v4(res_in + (int64_t)r0 * K + kg * 32 + t * 8);
                sq0[mt] += sq_bf16x8(x0);
            }
            if (r1 < M) {
                x1 = ld_x_v4(res_in + (int64_t)r1 * K + kg * 32 + t * 8);
                sq1[mt] += sq_bf16x8(x1);
            }

            // Direct FP32 accumulation of hi + lo BF16 terms (12 MMAs, 0 extra FADDs!)
            mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                              x0.x, x1.x, x0.y, x1.y, w00.x, w00.y);
            mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                              x0.z, x1.z, x0.w, x1.w, w01.x, w01.y);
            mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                              x0.x, x1.x, x0.y, x1.y, w00.z, w00.w);
            mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                              x0.z, x1.z, x0.w, x1.w, w01.z, w01.w);

            mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                              x0.x, x1.x, x0.y, x1.y, w10.x, w10.y);
            mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                              x0.z, x1.z, x0.w, x1.w, w11.x, w11.y);
            mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                              x0.x, x1.x, x0.y, x1.y, w10.z, w10.w);
            mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                              x0.z, x1.z, x0.w, x1.w, w11.z, w11.w);

            mma_m16n8k16_bf16(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                              x0.x, x1.x, x0.y, x1.y, w20.x, w20.y);
            mma_m16n8k16_bf16(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                              x0.z, x1.z, x0.w, x1.w, w21.x, w21.y);
            mma_m16n8k16_bf16(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                              x0.x, x1.x, x0.y, x1.y, w20.z, w20.w);
            mma_m16n8k16_bf16(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                              x0.z, x1.z, x0.w, x1.w, w21.z, w21.w);
        }

        if constexpr (N_ITERS > 1) {
            if (it + 1 < N_ITERS) {
                w00 = nw00; w01 = nw01; w10 = nw10; w11 = nw11; w20 = nw20; w21 = nw21;
            }
        }
    }

    // Trigger dependent Sinkhorn launch right after MMA (hides launch+sc/base preload without
    // claiming SM slots during concurrent Router GEMM!).
    if constexpr (TRIGGER_EARLY_PDL) {
        if (tid == 0) pdl_launch_dependents();
    }

    constexpr int M_ROWS = M_TILES * 16;
    __shared__ float s_red[WARPS][M_ROWS][28];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            int c0 = nt * 8 + 2 * t;
            s_red[wk][r0][c0]     = acc[mt][nt][0];
            s_red[wk][r0][c0 + 1] = acc[mt][nt][1];
            s_red[wk][r1][c0]     = acc[mt][nt][2];
            s_red[wk][r1][c0 + 1] = acc[mt][nt][3];
        }
        float s0 = sq0[mt];
        float s1 = sq1[mt];
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        if (t == 0) {
            s_red[wk][r0][24] = s0;
            s_red[wk][r1][24] = s1;
        }
    }
    __syncthreads();

    float* p_dst = partials + (int64_t)sp * M * 32;
    for (int m = wk; m < M; m += WARPS) {
        if (lane < 25) {
            float v = s_red[0][m][lane];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) v += s_red[w][m][lane];
            p_dst[m * 32 + lane] = v;
        }
    }
}

// ---- Reusable Single-Token Parallel Split-Reduce + Dual-Warp Zero-Shuffle Sinkhorn ----
template <int SPLITS, int RWARPS, bool FAST_DIV>
__device__ __forceinline__ void mhc_sinkhorn_token_body(
    const float* __restrict__ partials, // [SPLITS, M, 32]
    const float* __restrict__ sc,
    const float* __restrict__ base_b,
    float*       __restrict__ out_post,
    float*       __restrict__ out_comb,
    float*       __restrict__ out_pre,
    int m, int M, int tid, int wk, int lane,
    float inv_width, float rms_eps, float hc_pre_eps,
    float hc_sinkhorn_eps, float hc_post_alpha, int sinkhorn_repeat
) {
    static_assert(SPLITS % RWARPS == 0, "SPLITS must be divisible by RWARPS");
    constexpr int SP_PER_W = SPLITS / RWARPS;

    // Preload cold sc & base_b BEFORE pdl_wait() (hidden under projection!)
    __shared__ float s_base[24];
    __shared__ float s_wred[RWARPS][25];
    __shared__ float s_stat[25];
    if (tid < 24) s_base[tid] = __ldg(base_b + tid);
    const float sc0 = __ldg(sc + 0);
    const float sc1 = __ldg(sc + 1);
    const float sc2 = __ldg(sc + 2);

    pdl_wait();

    // All RWARPS warps reduce SPLITS in parallel (only 4..10 L2 loads/warp!)
    if (lane < 25) {
        const int64_t sp_stride = (int64_t)M * 32;
        const float* pm = partials + (int64_t)m * 32 + lane + (int64_t)(wk * SP_PER_W) * sp_stride;
        float stat = 0.0f;
        #pragma unroll
        for (int i = 0; i < SP_PER_W; ++i) {
            stat += ld_act_f32(pm + (int64_t)i * sp_stride);
        }
        s_wred[wk][lane] = stat;
    }
    __syncthreads();

    // Warp 0 & Warp 1 execute in 100% PARALLEL (0 divergence, 0 extra __syncthreads()!):
    //   - Warp 0: reduces comb[16]+sq, lane 0 runs 4x4 Zero-Shuffle Sinkhorn -> out_comb
    //   - Warp 1: reduces pre[4]+post[4]+sq, lanes 0..7 compute exact sigmoids -> out_pre/out_post
    if (wk == 0) {
        if (lane < 25) {
            float v = s_wred[0][lane];
            #pragma unroll
            for (int w = 1; w < RWARPS; ++w) v += s_wred[w][lane];
            s_stat[lane] = v;
        }
        __syncwarp();
        if (lane == 0) {
            const float inv_rms = rsqrtf(s_stat[24] * inv_width + rms_eps);
            float c[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    c[i][j] = fmaf(s_stat[8 + i * 4 + j] * inv_rms, sc2, s_base[8 + i * 4 + j]);
                }
                float rm = fmaxf(fmaxf(c[i][0], c[i][1]), fmaxf(c[i][2], c[i][3]));
                c[i][0] = expf(c[i][0] - rm);
                c[i][1] = expf(c[i][1] - rm);
                c[i][2] = expf(c[i][2] - rm);
                c[i][3] = expf(c[i][3] - rm);
                float rs = (c[i][0] + c[i][1]) + (c[i][2] + c[i][3]);
                float ir = rcp_op<FAST_DIV>(rs);
                c[i][0] = fmaf(c[i][0], ir, hc_sinkhorn_eps);
                c[i][1] = fmaf(c[i][1], ir, hc_sinkhorn_eps);
                c[i][2] = fmaf(c[i][2], ir, hc_sinkhorn_eps);
                c[i][3] = fmaf(c[i][3], ir, hc_sinkhorn_eps);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float cs = (c[0][j] + c[1][j]) + (c[2][j] + c[3][j]) + hc_sinkhorn_eps;
                float ic = rcp_op<FAST_DIV>(cs);
                c[0][j] *= ic; c[1][j] *= ic; c[2][j] *= ic; c[3][j] *= ic;
            }
            int repeats = (inv_rms >= 0.0f) ? (sinkhorn_repeat - 1) : 0;
            #pragma unroll 4
            for (int it = 0; it < repeats; ++it) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float rs = (c[i][0] + c[i][1]) + (c[i][2] + c[i][3]) + hc_sinkhorn_eps;
                    float ir = rcp_op<FAST_DIV>(rs);
                    c[i][0] *= ir; c[i][1] *= ir; c[i][2] *= ir; c[i][3] *= ir;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float cs = (c[0][j] + c[1][j]) + (c[2][j] + c[3][j]) + hc_sinkhorn_eps;
                    float ic = rcp_op<FAST_DIV>(cs);
                    c[0][j] *= ic; c[1][j] *= ic; c[2][j] *= ic; c[3][j] *= ic;
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<float4*>(out_comb + m * 16 + i * 4) =
                    make_float4(c[i][0], c[i][1], c[i][2], c[i][3]);
            }
        }
    } else if (wk == 1) {
        if (lane < 8) {
            float v = s_wred[0][lane];
            float sq = s_wred[0][24];
            #pragma unroll
            for (int w = 1; w < RWARPS; ++w) {
                v += s_wred[w][lane];
                sq += s_wred[w][24];
            }
            float inv_rms = rsqrtf(sq * inv_width + rms_eps);
            float scale = (lane < 4) ? sc0 : sc1;
            float sig = hc_sigmoid_exact(fmaf(v * inv_rms, scale, s_base[lane]));
            if (lane < 4) {
                out_pre[m * 4 + lane] = sig + hc_pre_eps;
            } else {
                out_post[m * 4 + (lane - 4)] = sig * hc_post_alpha;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 1. Packer
// ----------------------------------------------------------------------------
__global__ void pack_mhc_hilo_v3_kernel(
    const float* __restrict__ fn,
    uint4*       __restrict__ out,
    int width
) {
    const int kg = blockIdx.x;
    const int nt = blockIdx.y;
    const int lane = threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row = nt * 8 + g;
    const int k_base = kg * 32 + t * 8;

    auto pack2 = [&](int col, bool is_lo) -> uint32_t {
        float f0 = fn[(int64_t)row * width + col];
        float f1 = fn[(int64_t)row * width + col + 1];
        __nv_bfloat16 h0 = __float2bfloat16_rn(f0);
        __nv_bfloat16 h1 = __float2bfloat16_rn(f1);
        __nv_bfloat16 v0 = is_lo ? __float2bfloat16_rn(f0 - __bfloat162float(h0)) : h0;
        __nv_bfloat16 v1 = is_lo ? __float2bfloat16_rn(f1 - __bfloat162float(h1)) : h1;
        uint16_t u0, u1;
        memcpy(&u0, &v0, 2);
        memcpy(&u1, &v1, 2);
        return (uint32_t)u0 | ((uint32_t)u1 << 16);
    };

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int col = k_base + sub * 4;
        uint4 v;
        v.x = pack2(col + 0, false);
        v.y = pack2(col + 2, false);
        v.z = pack2(col + 0, true);
        v.w = pack2(col + 2, true);
        out[((int64_t)(kg * 3 + nt) * 2 + sub) * 32 + lane] = v;
    }
}

// ----------------------------------------------------------------------------
// 2. Early-PDL 2-Kernel mHC V3.3 (Proj + M-CTA Parallel Dual-Warp Sinkhorn!)
// ----------------------------------------------------------------------------
template <int M_TILES, int K32_TOTAL, int SPLITS, int WARPS, int MIN_BLOCKS>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLOCKS)
mhc_proj_v3_kernel(
    const uint16_t* __restrict__ res_in,
    const uint4*    __restrict__ w_hilo,
    float*          __restrict__ partials,
    int M
) {
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    mhc_proj_body_v3<M_TILES, K32_TOTAL, SPLITS, WARPS, true>(res_in, w_hilo, partials, sp, tid, tid >> 5, tid & 31, M);
}

template <int SPLITS, int RWARPS, bool FAST_DIV>
__global__ void __launch_bounds__(RWARPS * 32, 2)
mhc_sinkhorn_v3_mcta_kernel(
    const float* __restrict__ partials, // [SPLITS, M, 32]
    const float* __restrict__ sc,
    const float* __restrict__ base_b,
    float*       __restrict__ out_post,
    float*       __restrict__ out_comb,
    float*       __restrict__ out_pre,
    int M,
    float inv_width, float rms_eps, float hc_pre_eps,
    float hc_sinkhorn_eps, float hc_post_alpha, int sinkhorn_repeat
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) pdl_launch_dependents();
    mhc_sinkhorn_token_body<SPLITS, RWARPS, FAST_DIV>(
        partials, sc, base_b, out_post, out_comb, out_pre,
        m, M, tid, tid >> 5, tid & 31,
        inv_width, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_alpha, sinkhorn_repeat
    );
}

// ----------------------------------------------------------------------------
// 3. Fast 1-Kernel SM90a PDL mHC Post/Collapse/Norm + Optional Aux Mean (0 spills!)
// ----------------------------------------------------------------------------
template <bool HAS_POST, bool WRITE_RES, bool WRITE_AUX, bool DO_NORM>
__global__ void __launch_bounds__(640, 1)
mhc_post_collapse_v3_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ residual,
    const float*    __restrict__ post_mix,
    const float*    __restrict__ comb_mix,
    const float*    __restrict__ pre_mix,
    const uint16_t* __restrict__ norm_w,
    uint16_t*       __restrict__ res_out,
    uint16_t*       __restrict__ out,
    uint16_t*       __restrict__ aux_out,
    float norm_eps
) {
    constexpr int HIDDEN = 5120;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = tid * 8;

    if (tid == 0) pdl_launch_dependents();

    float nw[8];
    if constexpr (DO_NORM) {
        unpack_bf16x8_f32(ld_w_v4(norm_w + col), nw);
    }
    pdl_wait();

    float4 p = (pre_mix != nullptr)
        ? *reinterpret_cast<const float4*>(pre_mix + m * 4)
        : make_float4(1.0f, 0.0f, 0.0f, 0.0f);

    const uint16_t* rbase = residual + (int64_t)m * 4 * HIDDEN + col;
    float r0[8], r1[8], r2[8], r3[8];
    unpack_bf16x8_f32(ld_x_v4(rbase + 0 * HIDDEN), r0);
    unpack_bf16x8_f32(ld_x_v4(rbase + 1 * HIDDEN), r1);
    unpack_bf16x8_f32(ld_x_v4(rbase + 2 * HIDDEN), r2);
    unpack_bf16x8_f32(ld_x_v4(rbase + 3 * HIDDEN), r3);

    if constexpr (HAS_POST) {
        float xv[8];
        unpack_bf16x8_f32(ld_x_v4(x + (int64_t)m * HIDDEN + col), xv);
        float4 q  = *reinterpret_cast<const float4*>(post_mix + m * 4);
        float4 c0 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 0) * 4);
        float4 c1 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 1) * 4);
        float4 c2 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 2) * 4);
        float4 c3 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 3) * 4);

        float m0[8], m1[8], m2[8], m3[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            m0[e] = fmaf(c3.x, r3[e], fmaf(c2.x, r2[e], fmaf(c1.x, r1[e], fmaf(c0.x, r0[e], q.x * xv[e]))));
            m1[e] = fmaf(c3.y, r3[e], fmaf(c2.y, r2[e], fmaf(c1.y, r1[e], fmaf(c0.y, r0[e], q.y * xv[e]))));
            m2[e] = fmaf(c3.z, r3[e], fmaf(c2.z, r2[e], fmaf(c1.z, r1[e], fmaf(c0.z, r0[e], q.z * xv[e]))));
            m3[e] = fmaf(c3.w, r3[e], fmaf(c2.w, r2[e], fmaf(c1.w, r1[e], fmaf(c0.w, r0[e], q.w * xv[e]))));
        }
        uint4 b0 = pack_f32_bf16x8(m0);
        uint4 b1 = pack_f32_bf16x8(m1);
        uint4 b2 = pack_f32_bf16x8(m2);
        uint4 b3 = pack_f32_bf16x8(m3);
        if constexpr (WRITE_RES) {
            uint16_t* rdst = res_out + (int64_t)m * 4 * HIDDEN + col;
            *reinterpret_cast<uint4*>(rdst + 0 * HIDDEN) = b0;
            *reinterpret_cast<uint4*>(rdst + 1 * HIDDEN) = b1;
            *reinterpret_cast<uint4*>(rdst + 2 * HIDDEN) = b2;
            *reinterpret_cast<uint4*>(rdst + 3 * HIDDEN) = b3;
        }
        unpack_bf16x8_f32(b0, r0);
        unpack_bf16x8_f32(b1, r1);
        unpack_bf16x8_f32(b2, r2);
        unpack_bf16x8_f32(b3, r3);
    }

    if constexpr (WRITE_AUX) {
        float avg[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) avg[e] = (r0[e] + r1[e] + r2[e] + r3[e]) * 0.25f;
        *reinterpret_cast<uint4*>(aux_out + (int64_t)m * HIDDEN + col) = pack_f32_bf16x8(avg);
    }

    float col_v[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        col_v[e] = fmaf(p.w, r3[e], fmaf(p.z, r2[e], fmaf(p.y, r1[e], p.x * r0[e])));
    }
    uint4 col_b = pack_f32_bf16x8(col_v);

    if constexpr (!DO_NORM) {
        *reinterpret_cast<uint4*>(out + (int64_t)m * HIDDEN + col) = col_b;
        return;
    }

    unpack_bf16x8_f32(col_b, col_v);
    float sq = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) sq = fmaf(col_v[e], col_v[e], sq);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float s_wsum[20];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_wsum[warp] = sq;
    __syncthreads();

    float total = s_wsum[0];
    #pragma unroll
    for (int w = 1; w < 20; ++w) total += s_wsum[w];
    float inv_rms = rsqrtf(total * (1.0f / (float)HIDDEN) + norm_eps);

    float normed[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) normed[e] = col_v[e] * inv_rms * nw[e];
    *reinterpret_cast<uint4*>(out + (int64_t)m * HIDDEN + col) = pack_f32_bf16x8(normed);
}

__global__ void __launch_bounds__(64, 4)
mhc_post_collapse_nonorm_v3_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ residual,
    const float*    __restrict__ post_mix,
    const float*    __restrict__ comb_mix,
    const float*    __restrict__ pre_mix,
    uint16_t*       __restrict__ out
) {
    constexpr int HIDDEN = 5120;
    if (threadIdx.x == 0) pdl_launch_dependents();
    pdl_wait();
    const int m = blockIdx.x;
    const int col = (blockIdx.y * 64 + threadIdx.x) * 8;
    if (col >= HIDDEN) return;

    float4 p  = *reinterpret_cast<const float4*>(pre_mix + m * 4);
    float4 q  = *reinterpret_cast<const float4*>(post_mix + m * 4);
    float4 c0 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 0) * 4);
    float4 c1 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 1) * 4);
    float4 c2 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 2) * 4);
    float4 c3 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 3) * 4);

    const uint16_t* rbase = residual + (int64_t)m * 4 * HIDDEN + col;
    float r0[8], r1[8], r2[8], r3[8], xv[8];
    unpack_bf16x8_f32(ld_x_v4(rbase + 0 * HIDDEN), r0);
    unpack_bf16x8_f32(ld_x_v4(rbase + 1 * HIDDEN), r1);
    unpack_bf16x8_f32(ld_x_v4(rbase + 2 * HIDDEN), r2);
    unpack_bf16x8_f32(ld_x_v4(rbase + 3 * HIDDEN), r3);
    unpack_bf16x8_f32(ld_x_v4(x + (int64_t)m * HIDDEN + col), xv);

    float m0[8], m1[8], m2[8], m3[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m0[e] = fmaf(c3.x, r3[e], fmaf(c2.x, r2[e], fmaf(c1.x, r1[e], fmaf(c0.x, r0[e], q.x * xv[e]))));
        m1[e] = fmaf(c3.y, r3[e], fmaf(c2.y, r2[e], fmaf(c1.y, r1[e], fmaf(c0.y, r0[e], q.y * xv[e]))));
        m2[e] = fmaf(c3.z, r3[e], fmaf(c2.z, r2[e], fmaf(c1.z, r1[e], fmaf(c0.z, r0[e], q.z * xv[e]))));
        m3[e] = fmaf(c3.w, r3[e], fmaf(c2.w, r2[e], fmaf(c1.w, r1[e], fmaf(c0.w, r0[e], q.w * xv[e]))));
    }
    unpack_bf16x8_f32(pack_f32_bf16x8(m0), r0);
    unpack_bf16x8_f32(pack_f32_bf16x8(m1), r1);
    unpack_bf16x8_f32(pack_f32_bf16x8(m2), r2);
    unpack_bf16x8_f32(pack_f32_bf16x8(m3), r3);

    float col_v[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        col_v[e] = fmaf(p.w, r3[e], fmaf(p.z, r2[e], fmaf(p.y, r1[e], p.x * r0[e])));
    }
    *reinterpret_cast<uint4*>(out + (int64_t)m * HIDDEN + col) = pack_f32_bf16x8(col_v);
}

__global__ void __launch_bounds__(64, 4)
stream_mean_bf16_v3_kernel(
    const uint16_t* __restrict__ residual,
    uint16_t*       __restrict__ out,
    int hidden
) {
    if (threadIdx.x == 0) pdl_launch_dependents();
    pdl_wait();
    const int m = blockIdx.x;
    const int col = (blockIdx.y * 64 + threadIdx.x) * 8;
    if (col >= hidden) return;
    const uint16_t* base = residual + (int64_t)m * 4 * hidden + col;
    float r0[8], r1[8], r2[8], r3[8], avg[8];
    unpack_bf16x8_f32(ld_x_v4(base + 0 * hidden), r0);
    unpack_bf16x8_f32(ld_x_v4(base + 1 * hidden), r1);
    unpack_bf16x8_f32(ld_x_v4(base + 2 * hidden), r2);
    unpack_bf16x8_f32(ld_x_v4(base + 3 * hidden), r3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) avg[i] = (r0[i] + r1[i] + r2[i] + r3[i]) * 0.25f;
    *reinterpret_cast<uint4*>(out + (int64_t)m * hidden + col) = pack_f32_bf16x8(avg);
}

} // namespace mhc_v3

using namespace mhc_v3;

template <typename KernelT, typename... Args>
static inline void launch_pdl(KernelT k, dim3 g, dim3 b, cudaStream_t st, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = g; cfg.blockDim = b; cfg.stream = st; cfg.attrs = attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, args...);
}

torch::Tensor pack_mhc_hilo_v3(torch::Tensor fn) {
    TORCH_CHECK(fn.dim() == 2 && fn.size(0) == 24 && fn.dtype() == torch::kFloat32 && fn.is_contiguous());
    const int width = fn.size(1);
    TORCH_CHECK(width == 20480 || width == 5120, "width must be 20480 or 5120");
    const int k32 = width / 32;
    auto out = torch::empty({k32, 3, 2, 32, 4}, torch::TensorOptions().dtype(torch::kInt32).device(fn.device()));
    pack_mhc_hilo_v3_kernel<<<dim3(k32, 3), 32>>>((const float*)fn.data_ptr(), (uint4*)out.data_ptr(), width);
    return out;
}

void mhc_coefficients_v3(
    torch::Tensor res, torch::Tensor w_hilo, torch::Tensor hc_scale, torch::Tensor hc_base,
    torch::Tensor partials,
    torch::Tensor out_post, torch::Tensor out_comb, torch::Tensor out_pre,
    double rms_eps, double hc_pre_eps, double hc_sinkhorn_eps, double hc_post_alpha,
    int sinkhorn_repeat, int splits, bool fast_div, int64_t stream_ptr
) {
    const int M = res.size(0);
    if (M == 0) return;
    const int k32 = w_hilo.size(0);
    const int mt = (M <= 16) ? 1 : 2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* rp = (const uint16_t*)res.data_ptr();
    auto* wp = (const uint4*)w_hilo.data_ptr();
    auto* scp = (const float*)hc_scale.data_ptr();
    auto* bp = (const float*)hc_base.data_ptr();
    auto* pp = (float*)partials.data_ptr();
    auto* postp = (float*)out_post.data_ptr();
    auto* combp = (float*)out_comb.data_ptr();
    auto* prep = (float*)out_pre.data_ptr();

    #define LAUNCH_V3(MT, K32, SP, W, RW, MB, FD) \
        do { \
            launch_pdl(mhc_proj_v3_kernel<MT, K32, SP, W, MB>, dim3(SP), dim3((W) * 32), st, rp, wp, pp, M); \
            launch_pdl(mhc_sinkhorn_v3_mcta_kernel<SP, RW, FD>, dim3(M), dim3((RW) * 32), st, \
                       pp, scp, bp, postp, combp, prep, M, \
                       1.0f / (float)((K32) * 32), (float)rms_eps, (float)hc_pre_eps, \
                       (float)hc_sinkhorn_eps, (float)hc_post_alpha, sinkhorn_repeat); \
        } while (0)

    if (k32 == 640) {
        if (fast_div) {
            if (splits == 32)      { if (mt == 1) LAUNCH_V3(1, 640, 32, 10, 8, 2, true); else LAUNCH_V3(2, 640, 32, 10, 8, 1, true); }
            else if (splits == 64) { if (mt == 1) LAUNCH_V3(1, 640, 64, 10, 8, 2, true); else LAUNCH_V3(2, 640, 64, 10, 8, 1, true); }
            else if (splits == 80) { if (mt == 1) LAUNCH_V3(1, 640, 80,  8, 8, 2, true); else LAUNCH_V3(2, 640, 80,  8, 8, 1, true); }
            else                   { if (mt == 1) LAUNCH_V3(1, 640, 40,  8, 8, 2, true); else LAUNCH_V3(2, 640, 40,  8, 8, 1, true); }
        } else {
            if (splits == 32)      { if (mt == 1) LAUNCH_V3(1, 640, 32, 10, 8, 2, false); else LAUNCH_V3(2, 640, 32, 10, 8, 1, false); }
            else if (splits == 64) { if (mt == 1) LAUNCH_V3(1, 640, 64, 10, 8, 2, false); else LAUNCH_V3(2, 640, 64, 10, 8, 1, false); }
            else if (splits == 80) { if (mt == 1) LAUNCH_V3(1, 640, 80,  8, 8, 2, false); else LAUNCH_V3(2, 640, 80,  8, 8, 1, false); }
            else                   { if (mt == 1) LAUNCH_V3(1, 640, 40,  8, 8, 2, false); else LAUNCH_V3(2, 640, 40,  8, 8, 1, false); }
        }
    } else {
        TORCH_CHECK(k32 == 160, "w_hilo k32 must be 640 or 160");
        if (fast_div) {
            if (splits == 40) { if (mt == 1) LAUNCH_V3(1, 160, 40, 4, 8, 2, true); else LAUNCH_V3(2, 160, 40, 4, 8, 1, true); }
            else              { if (mt == 1) LAUNCH_V3(1, 160, 20, 8, 4, 2, true); else LAUNCH_V3(2, 160, 20, 8, 4, 1, true); }
        } else {
            if (splits == 40) { if (mt == 1) LAUNCH_V3(1, 160, 40, 4, 8, 2, false); else LAUNCH_V3(2, 160, 40, 4, 8, 1, false); }
            else              { if (mt == 1) LAUNCH_V3(1, 160, 20, 8, 4, 2, false); else LAUNCH_V3(2, 160, 20, 8, 4, 1, false); }
        }
    }
    #undef LAUNCH_V3
}

void mhc_post_collapse_v3(
    c10::optional<torch::Tensor> x,
    torch::Tensor residual,
    c10::optional<torch::Tensor> post_mix,
    c10::optional<torch::Tensor> comb_mix,
    c10::optional<torch::Tensor> pre_mix,
    c10::optional<torch::Tensor> norm_w,
    c10::optional<torch::Tensor> res_out,
    torch::Tensor out,
    c10::optional<torch::Tensor> aux_out,
    double norm_eps,
    int64_t stream_ptr
) {
    const int M = residual.size(0);
    if (M == 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint16_t* xp = x.has_value() ? (const uint16_t*)x->data_ptr() : nullptr;
    const uint16_t* rp = (const uint16_t*)residual.data_ptr();
    const float* pp = post_mix.has_value() ? (const float*)post_mix->data_ptr() : nullptr;
    const float* cp = comb_mix.has_value() ? (const float*)comb_mix->data_ptr() : nullptr;
    const float* prep = pre_mix.has_value() ? (const float*)pre_mix->data_ptr() : nullptr;
    const uint16_t* nwp = norm_w.has_value() ? (const uint16_t*)norm_w->data_ptr() : nullptr;
    uint16_t* rop = res_out.has_value() ? (uint16_t*)res_out->data_ptr() : nullptr;
    uint16_t* op = (uint16_t*)out.data_ptr();
    uint16_t* ap = aux_out.has_value() ? (uint16_t*)aux_out->data_ptr() : nullptr;
    bool has_post = xp != nullptr;
    bool write_res = rop != nullptr;
    bool write_aux = ap != nullptr;
    bool do_norm = nwp != nullptr;

    #define LAUNCH_PC(HP, WR, WA, DN) \
        launch_pdl(mhc_post_collapse_v3_kernel<HP, WR, WA, DN>, dim3(M), dim3(640), st, \
                   xp, rp, pp, cp, prep, nwp, rop, op, ap, (float)norm_eps)

    if (!has_post && do_norm) {
        if (write_aux) LAUNCH_PC(false, false, true, true);
        else           LAUNCH_PC(false, false, false, true);
    } else if (has_post && !do_norm && !write_res && !write_aux) {
        launch_pdl(mhc_post_collapse_nonorm_v3_kernel, dim3(M, 10), dim3(64), st,
                   xp, rp, pp, cp, prep, op);
    } else if (has_post && do_norm) {
        if (write_res && write_aux)       LAUNCH_PC(true, true, true, true);
        else if (write_res && !write_aux) LAUNCH_PC(true, true, false, true);
        else if (!write_res && write_aux) LAUNCH_PC(true, false, true, true);
        else                              LAUNCH_PC(true, false, false, true);
    } else {
        TORCH_CHECK(false, "mhc_post_collapse_v3: unsupported flag combination");
    }
    #undef LAUNCH_PC
}

torch::Tensor stream_mean_bf16_v3(torch::Tensor residual, int64_t stream_ptr) {
    const int M = residual.size(0);
    const int hidden = residual.size(2);
    auto out = torch::empty({M, hidden}, residual.options());
    if (M == 0) return out;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(M, (hidden + 511) / 512);
    launch_pdl(stream_mean_bf16_v3_kernel, grid, dim3(64), st,
               (const uint16_t*)residual.data_ptr(), (uint16_t*)out.data_ptr(), hidden);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_mhc_hilo_v3", &pack_mhc_hilo_v3);
    m.def("mhc_coefficients_v3", &mhc_coefficients_v3);
    m.def("mhc_post_collapse_v3", &mhc_post_collapse_v3);
    m.def("stream_mean_bf16_v3", &stream_mean_bf16_v3);
}

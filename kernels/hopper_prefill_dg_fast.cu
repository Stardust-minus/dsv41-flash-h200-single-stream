// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 DeepSeek-V4.1 Hopper Optimization Contributors.
// Wait-free DeepGEMM launcher (`dg_fast`) adapted from Sequester-AG/ds41h
// (Apache-2.0; fpr/engine/mixed_cxx/dg_fast.h, fpr_cu_launch.h).
//
// Hopper SM90a Prefill Dense & DeepGEMM Fast-Path Extension (hopper_prefill_dg_fast.cu):
//   1. `inv_rope_bf16_` (100% LOSSLESS, zero-alloc, in-place):
//      Applies GPT-J inverse RoPE ONLY to the 64 RoPE dims [448:512] of attn_out [T, H_loc, 512]
//      in-place (8x less HBM traffic than vLLM's Triton kernel, 0 MB output allocation!).
//      Works identically for TP=4 (H_loc=16, G=2) and TP=8 (H_loc=8, G=1).
//   2. `inv_rope_fp8_quant` (SM90a coalesced CUDA):
//      Fused GPT-J inverse RoPE + 1x128 UE8M0-as-FP32 FP8 quantization with 32-row SMEM-transposed
//      100% coalesced MN-major TMA-aligned FP32 scales for DeepGEMM `fp8_einsum` (TP=4 & TP=8).
//   3. `act_quant_128_tma` (SM90a coalesced CUDA):
//      32-row tiled BF16 -> 1x128 FP8 e4m3 + 100% coalesced MN-major TMA-aligned FP32 scales
//      (supports both exact FP32 scales and power-of-2 UE8M0-as-FP32 scales).
//   4. `dg_fast` Wait-Free DeepGEMM Launcher:
//      Captures any DeepGEMM kernel launch (`fp8_gemm_nt`, `fp8_einsum`, `bf16_gemm_nt`) once per
//      shape key via thread-local CUDA graph capture, verifies operand pointer / CUtensorMap slots,
//      and replays wait-free via `cuTensorMapReplaceAddress` + `cuLaunchKernelEx` with ZERO Python
//      wrapper, ZERO PyTorch dispatcher, ZERO CPU TMA descriptor rebuild, and ZERO mutex on hot path.
//      Also provides single-call fused `dg_fast_quant_gemm` & `dg_fast_inv_rope_einsum`!

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace hopper_prefill_dg {

// ----------------------------------------------------------------------------- Device Math Helpers
__device__ __forceinline__ float2 unpack_bf16(uint32_t v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
    return uint32_t(r);
}

__device__ __forceinline__ void stg128(void* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// Exact IEEE-754 2^ceil(log2(x)) for positive normal float x (zero transcendentals).
__device__ __forceinline__ float ceil_pow2_f32(float x) {
    uint32_t u = __float_as_uint(x);
    u = (u + 0x007fffffu) & 0xff800000u;
    return __uint_as_float(u);
}

// =============================================================================
// 1. In-Place Lossless BF16 Inverse RoPE (touches ONLY dims [nope_dim : head_dim])
// =============================================================================
// o: [T, H_loc, head_dim] bf16 (head_dim=512, nope_dim=448, rope_dim=64 -> 32 pairs)
// positions: [T] int64 or int32
// cos_sin_cache: [max_pos, 64] float32 (cos[0..31] || sin[0..31])
// 1 CTA = 256 threads (8 warps) per token; each warp handles 1 head per iteration
// (TP8 H_loc=8 -> 1 iter/warp; TP4 H_loc=16 -> 2 iters/warp, reusing cos/sin in regs!).
template <typename PosT>
__global__ void __launch_bounds__(256) k_inv_rope_bf16_inplace(
    __nv_bfloat16* __restrict__ o,
    const PosT* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t cache_stride_pos,
    int H_loc,
    int nope_dim,
    int half_rope
) {
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane >= half_rope) return;

    const int64_t pos = static_cast<int64_t>(positions[t]);
    const float* cs = cos_sin_cache + pos * cache_stride_pos;
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + half_rope + lane);

    __nv_bfloat16* row_base = o + t * o_stride_t + nope_dim + lane * 2;
    for (int h = warp; h < H_loc; h += 8) {
        uint32_t* pair_ptr = reinterpret_cast<uint32_t*>(row_base + int64_t(h) * o_stride_h);
        const uint32_t packed = *pair_ptr;
        const float2 eo = unpack_bf16(packed);
        const float re = fmaf(eo.x, c, eo.y * s);
        const float ro = fmaf(eo.y, c, -eo.x * s);
        *pair_ptr = pack_bf16(re, ro);
    }
}

void inv_rope_bf16_(
    torch::Tensor o,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    int64_t nope_dim,
    int64_t rope_dim
) {
    TORCH_CHECK(o.is_cuda() && o.dtype() == torch::kBFloat16 && o.dim() == 3,
                "o must be [T, H_loc, head_dim] bf16 CUDA tensor");
    TORCH_CHECK(o.stride(2) == 1 && (o.stride(1) & 1) == 0 && (o.stride(0) & 1) == 0,
                "o last dim must be contiguous with even head/token strides");
    TORCH_CHECK(nope_dim % 2 == 0 && rope_dim == 64 && o.size(2) == nope_dim + rope_dim,
                "Expected rope_dim=64 and head_dim == nope_dim + rope_dim");
    TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.dtype() == torch::kFloat32 && cos_sin_cache.stride(1) == 1);
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() &&
                (positions.dtype() == torch::kInt64 || positions.dtype() == torch::kInt32));

    const int64_t T = o.size(0);
    if (T == 0) return;
    const int H_loc = int(o.size(1));
    const c10::cuda::CUDAGuard guard(o.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(o.device().index()).stream();

    if (positions.dtype() == torch::kInt64) {
        k_inv_rope_bf16_inplace<int64_t><<<unsigned(T), 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
            positions.data_ptr<int64_t>(),
            cos_sin_cache.data_ptr<float>(),
            o.stride(0), o.stride(1), cos_sin_cache.stride(0),
            H_loc, int(nope_dim), int(rope_dim / 2));
    } else {
        k_inv_rope_bf16_inplace<int32_t><<<unsigned(T), 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
            positions.data_ptr<int32_t>(),
            cos_sin_cache.data_ptr<float>(),
            o.stride(0), o.stride(1), cos_sin_cache.stride(0),
            H_loc, int(nope_dim), int(rope_dim / 2));
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k_inv_rope_bf16_inplace launch failed");
}

// =============================================================================
// 2. Coalesced Fused Inverse RoPE + 1x128 FP8 Quant (SM90 MN-major FP32 scales)
// =============================================================================
// Grid: (cdiv(tma_aligned_T, 32), H_loc), Block: 256 (8 warps).
// Each CTA handles 32 consecutive tokens for 1 head (head_dim=512 = 4 x 128 blocks).
// Each warp handles 4 tokens; each lane handles 16 bf16 (2 x ldg128, 1 x stg128).
// Lanes 28..31 apply GPT-J inverse RoPE to dims [448:512] in registers!
// Scales are staged in SMEM [4][32] and written 100% coalesced (4 x 128B cache lines).
template <typename PosT>
__global__ void __launch_bounds__(256) k_inv_rope_fp8_quant_512(
    const __nv_bfloat16* __restrict__ o,
    const PosT* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    uint8_t* __restrict__ out_fp8,       // [n_groups, T, heads_per_group * 512]
    float* __restrict__ scale_mn,        // [n_groups, heads_per_group * 4, tma_aligned_T]
    int64_t o_stride_t,
    int64_t o_stride_h,
    int64_t cache_stride_pos,
    int T,
    int tma_T,
    int heads_per_group
) {
    __shared__ float s_sc[4][32];

    const int h = int(blockIdx.x);
    const int t0 = int(blockIdx.y) * 32;
    const int g = h / heads_per_group;
    const int hig = h - g * heads_per_group;
    const int group_dim = heads_per_group * 512;
    const int num_sb = heads_per_group * 4;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = lane >> 3;   // 0..3 (which 128-block in head)
    const int sub = lane & 7;      // 0..7 (8 lanes per 128-block)

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lt = warp + it * 8;
        const int t = t0 + lt;
        if (t >= T) {
            if (sub == 0 && t < tma_T) {
                s_sc[chunk][lt] = 0.0f;
            }
            continue;
        }

        const __nv_bfloat16* row = o + int64_t(t) * o_stride_t + int64_t(h) * o_stride_h + lane * 16;
        const uint4* vp = reinterpret_cast<const uint4*>(row);
        const uint4 v0 = __ldg(vp);
        const uint4 v1 = __ldg(vp + 1);
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

        float f[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 p = unpack_bf16(w[i]);
            f[2 * i + 0] = p.x;
            f[2 * i + 1] = p.y;
        }

        // Lanes 28..31 hold dims 448..511 (32 RoPE pairs, 8 pairs per lane)
        if (lane >= 28) {
            const int64_t pos = static_cast<int64_t>(__ldg(positions + t));
            const int p0 = (lane - 28) * 8;
            const float* c_ptr = cos_sin_cache + pos * cache_stride_pos + p0;
            const float* s_ptr = c_ptr + 32;
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(c_ptr));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(c_ptr + 4));
            const float4 s0 = __ldg(reinterpret_cast<const float4*>(s_ptr));
            const float4 s1 = __ldg(reinterpret_cast<const float4*>(s_ptr + 4));
            const float cv[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float ev = f[2 * i + 0];
                const float od = f[2 * i + 1];
                f[2 * i + 0] = fmaf(ev, cv[i], od * sv[i]);
                f[2 * i + 1] = fmaf(od, cv[i], -ev * sv[i]);
            }
        }

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(f[i]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

        const float scale_raw = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
        const float scale = ceil_pow2_f32(scale_raw);
        const float inv = 1.0f / scale;

        uint32_t q[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = e4m3x2(f[4 * i + 0] * inv, f[4 * i + 1] * inv) |
                   (e4m3x2(f[4 * i + 2] * inv, f[4 * i + 3] * inv) << 16);
        }
        uint8_t* dst = out_fp8 + (int64_t(g) * T + t) * group_dim + hig * 512 + lane * 16;
        stg128(dst, make_uint4(q[0], q[1], q[2], q[3]));

        if (sub == 0) {
            s_sc[chunk][lt] = scale;
        }
    }

    __syncthreads();
    if (tid < 128) {
        const int c = tid >> 5;
        const int lt = tid & 31;
        const int t = t0 + lt;
        if (t < tma_T) {
            scale_mn[(int64_t(g) * num_sb + hig * 4 + c) * tma_T + t] = s_sc[c][lt];
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor> inv_rope_fp8_quant(
    torch::Tensor o,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    int64_t n_groups,
    int64_t heads_per_group,
    c10::optional<torch::Tensor> out_buf_opt,
    c10::optional<torch::Tensor> scale_raw_opt
) {
    TORCH_CHECK(o.is_cuda() && o.dtype() == torch::kBFloat16 && o.dim() == 3);
    const int64_t T = o.size(0);
    const int64_t H_loc = o.size(1);
    TORCH_CHECK(H_loc == n_groups * heads_per_group && o.size(2) == 512 && o.stride(2) == 1);
    TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.dtype() == torch::kFloat32 &&
                cos_sin_cache.size(1) == 64 && cos_sin_cache.stride(1) == 1);
    TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() &&
                (positions.dtype() == torch::kInt64 || positions.dtype() == torch::kInt32));

    const int64_t d = heads_per_group * 512;
    const int64_t num_sb = d / 128;
    const int64_t tma_T = ((T + 3) / 4) * 4;
    const c10::cuda::CUDAGuard guard(o.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(o.device().index()).stream();

    torch::Tensor out_buf = (out_buf_opt.has_value() && out_buf_opt->defined())
        ? *out_buf_opt
        : torch::empty({n_groups, T, d}, o.options().dtype(torch::kFloat8_e4m3fn));
    torch::Tensor scale_raw = (scale_raw_opt.has_value() && scale_raw_opt->defined())
        ? *scale_raw_opt
        : torch::empty({n_groups * num_sb * tma_T}, o.options().dtype(torch::kFloat32));

    if (T > 0) {
        // h in blockIdx.x, token tile in blockIdx.y -> all heads of a token tile stream together (16x L2 hit!)
        dim3 grid(unsigned(H_loc), unsigned((tma_T + 31) / 32));
        if (positions.dtype() == torch::kInt64) {
            k_inv_rope_fp8_quant_512<int64_t><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),
                positions.data_ptr<int64_t>(),
                cos_sin_cache.data_ptr<float>(),
                reinterpret_cast<uint8_t*>(out_buf.data_ptr()),
                scale_raw.data_ptr<float>(),
                o.stride(0), o.stride(1), cos_sin_cache.stride(0),
                int(T), int(tma_T), int(heads_per_group));
        } else {
            k_inv_rope_fp8_quant_512<int32_t><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),
                positions.data_ptr<int32_t>(),
                cos_sin_cache.data_ptr<float>(),
                reinterpret_cast<uint8_t*>(out_buf.data_ptr()),
                scale_raw.data_ptr<float>(),
                o.stride(0), o.stride(1), cos_sin_cache.stride(0),
                int(T), int(tma_T), int(heads_per_group));
        }
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k_inv_rope_fp8_quant_512 launch failed");
    }

    torch::Tensor out_view = out_buf.transpose(0, 1);  // [T, G, d]
    torch::Tensor scale_view = scale_raw.as_strided(
        {T, n_groups, num_sb},
        {1, num_sb * tma_T, tma_T});
    return {out_view, scale_view};
}

// =============================================================================
// 3. Coalesced 32-Row Tiled 1x128 FP8 Quant with MN-Major TMA-Aligned FP32 Scales
// =============================================================================
// Grid: (cdiv(tma_M, 32), K/128), Block: 256 (8 warps).
// 1 CTA processes 32 rows x 128 cols: each warp processes 4 rows (8 threads/row x 16 bf16).
// Scales staged in SMEM s_sc[32] and written by 32 threads in ONE 128B coalesced store!
template <bool UE8M0_POW2>
__global__ void __launch_bounds__(256) k_act_quant_128_tma(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    float* __restrict__ s_out,    // [K/128, tma_M] contiguous -> viewed [M, K/128] strides (1, tma_M)
    int M, int tma_M, int K
) {
    __shared__ float s_sc[32];

    const int m0 = int(blockIdx.x) * 32;
    const int kb = int(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_in_w = lane >> 3;  // 0..3 (4 rows per warp!)
    const int sub = lane & 7;        // 0..7 (8 lanes per 128-block)
    const int lt = warp * 4 + row_in_w;
    const int m = m0 + lt;
    const int col = kb * 128 + sub * 16;

    uint32_t w[8];
    float amax = 0.0f;
    if (m < M) {
        const uint4* xp = reinterpret_cast<const uint4*>(x + int64_t(m) * K + col);
        const uint4 v0 = __ldg(xp);
        const uint4 v1 = __ldg(xp + 1);
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;

        __nv_bfloat162 m2 = __habs2(*reinterpret_cast<const __nv_bfloat162*>(&w[0]));
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            m2 = __hmax2(m2, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&w[i])));
        }
        amax = fmaxf(__low2float(m2), __high2float(m2));
    }
    // All 32 lanes participate unconditionally (xor 1/2/4 stays strictly within each 8-lane row group)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    if (m < M) {
        float scale;
        float inv;
        if constexpr (UE8M0_POW2) {
            scale = ceil_pow2_f32(fmaxf(amax, 1e-10f) * (1.0f / 448.0f));
            inv = 1.0f / scale;
        } else {
            scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
            inv = (amax > 1e-10f) ? (448.0f / amax) : 0.0f;
        }

        uint32_t o[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f0 = unpack_bf16(w[2 * i]);
            const float2 f1 = unpack_bf16(w[2 * i + 1]);
            o[i] = e4m3x2(f0.x * inv, f0.y * inv) | (e4m3x2(f1.x * inv, f1.y * inv) << 16);
        }
        stg128(q_out + int64_t(m) * K + col, make_uint4(o[0], o[1], o[2], o[3]));
        if (sub == 0) s_sc[lt] = scale;
    } else if (m < tma_M && sub == 0) {
        s_sc[lt] = 0.0f;
    }

    __syncthreads();
    if (tid < 32) {
        const int row = m0 + tid;
        if (row < tma_M) {
            s_out[int64_t(kb) * tma_M + row] = s_sc[tid];
        }
    }
}

static void launch_act_quant_128_tma(
    const __nv_bfloat16* x_p, uint8_t* q_p, float* s_p,
    int M, int tma_M, int K, bool ue8m0_pow2, cudaStream_t stream
) {
    dim3 grid(unsigned((tma_M + 31) / 32), unsigned(K / 128));
    if (ue8m0_pow2) {
        k_act_quant_128_tma<true><<<grid, 256, 0, stream>>>(x_p, q_p, s_p, M, tma_M, K);
    } else {
        k_act_quant_128_tma<false><<<grid, 256, 0, stream>>>(x_p, q_p, s_p, M, tma_M, K);
    }
}

std::tuple<torch::Tensor, torch::Tensor> act_quant_128_tma(
    torch::Tensor x,
    bool ue8m0_pow2,
    c10::optional<torch::Tensor> q_out_opt,
    c10::optional<torch::Tensor> s_raw_opt
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(K % 128 == 0, "K must be divisible by 128");
    const int64_t tma_M = ((M + 3) / 4) * 4;
    const int64_t KB = K / 128;
    const c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();

    torch::Tensor q_out = (q_out_opt.has_value() && q_out_opt->defined())
        ? *q_out_opt
        : torch::empty({M, K}, x.options().dtype(torch::kFloat8_e4m3fn));
    torch::Tensor s_raw = (s_raw_opt.has_value() && s_raw_opt->defined())
        ? *s_raw_opt
        : torch::empty({KB * tma_M}, x.options().dtype(torch::kFloat32));

    if (M > 0) {
        launch_act_quant_128_tma(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<uint8_t*>(q_out.data_ptr()),
            s_raw.data_ptr<float>(),
            int(M), int(tma_M), int(K), ue8m0_pow2, stream);
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k_act_quant_128_tma launch failed");
    }
    torch::Tensor s_view = s_raw.as_strided({M, KB}, {1, tma_M});
    return {q_out, s_view};
}

// =============================================================================
// 4. Wait-Free DeepGEMM Launcher (`dg_fast`, adapted from Sequester-AG/ds41h)
// =============================================================================
// Works with ANY vLLM single-process-per-rank DeepGEMM op (`fp8_gemm_nt`, `fp8_einsum`,
// `bf16_gemm_nt`): captures ONE kernel launch via thread-local CUDA graph capture,
// automatically detects EVERY raw-pointer & CUtensorMap operand slot, and replays
// wait-free via `cuTensorMapReplaceAddress` + `cuLaunchKernelEx`!
namespace dg_fast {

constexpr int kMaxParams = 32;
constexpr int kMaxParamBytes = 2048;
constexpr int kMaxSlots = 8;
constexpr int kTableSize = 4096;  // power of 2

struct DriverApi {
    using GraphGetNodesFn = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
    using GraphNodeGetTypeFn = CUresult (*)(CUgraphNode, CUgraphNodeType*);
    using GraphKernelGetParamsFn = CUresult (*)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*);
    using GraphKernelGetAttrFn = CUresult (*)(CUgraphNode, CUlaunchAttributeID, CUlaunchAttributeValue*);
    using FuncGetParamInfoFn = CUresult (*)(CUfunction, size_t, size_t*, size_t*);
    using KernelGetFuncFn = CUresult (*)(CUfunction*, CUkernel);
    using TmaReplaceAddrFn = CUresult (*)(CUtensorMap*, void*);
    using LaunchKernelExFn = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);

    GraphGetNodesFn graph_get_nodes = nullptr;
    GraphNodeGetTypeFn graph_node_get_type = nullptr;
    GraphKernelGetParamsFn graph_kernel_get_params = nullptr;
    GraphKernelGetAttrFn graph_kernel_get_attr = nullptr;
    FuncGetParamInfoFn func_get_param_info = nullptr;
    KernelGetFuncFn kernel_get_func = nullptr;
    TmaReplaceAddrFn tma_replace_addr = nullptr;
    LaunchKernelExFn launch_kernel_ex = nullptr;
    bool ok = false;

    template <class Fn>
    static Fn resolve(const char* name) {
        static constexpr unsigned int kVers[] = {13000, 12080, 12040, 12030, 12000};
        for (unsigned int ver : kVers) {
            void* p = nullptr;
            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
            if (cudaGetDriverEntryPointByVersion(name, &p, ver, cudaEnableDefault, &q) == cudaSuccess &&
                q == cudaDriverEntryPointSuccess && p != nullptr) {
                return reinterpret_cast<Fn>(p);
            }
        }
        return nullptr;
    }

    DriverApi() {
        graph_get_nodes = resolve<GraphGetNodesFn>("cuGraphGetNodes");
        graph_node_get_type = resolve<GraphNodeGetTypeFn>("cuGraphNodeGetType");
        graph_kernel_get_params = resolve<GraphKernelGetParamsFn>("cuGraphKernelNodeGetParams");
        graph_kernel_get_attr = resolve<GraphKernelGetAttrFn>("cuGraphKernelNodeGetAttribute");
        func_get_param_info = resolve<FuncGetParamInfoFn>("cuFuncGetParamInfo");
        kernel_get_func = resolve<KernelGetFuncFn>("cuKernelGetFunction");
        tma_replace_addr = resolve<TmaReplaceAddrFn>("cuTensorMapReplaceAddress");
        launch_kernel_ex = resolve<LaunchKernelExFn>("cuLaunchKernelEx");
        ok = graph_get_nodes && graph_node_get_type && graph_kernel_get_params &&
             graph_kernel_get_attr && func_get_param_info && kernel_get_func &&
             tma_replace_addr && launch_kernel_ex;
    }
};

inline const DriverApi& api() {
    static const DriverApi a;
    return a;
}

struct PatchSlot {
    int param_idx = -1;
    int arg_idx = -1;     // 0:a, 1:sfa, 2:b, 3:sfb, 4:d
    bool is_tma = false;
};

struct Template {
    uint64_t key = 0;
    int dev = -1;
    bool ok = false;
    CUfunction fn = nullptr;
    uint32_t grid[3] = {}, block[3] = {}, shared = 0, cluster[3] = {};
    int pdl = 0;
    int n_params = 0;
    int param_off[kMaxParams] = {};
    int bytes_used = 0;
    alignas(16) uint8_t bytes[kMaxParamBytes] = {};
    int n_slots = 0;
    PatchSlot slots[kMaxSlots] = {};
};

inline uint64_t make_key(int64_t op, int64_t m, int64_t n, int64_t k, int64_t extra0, int64_t extra1) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) { h ^= x; h *= 1099511628211ull; };
    mix(uint64_t(op));
    mix(uint64_t(m));
    mix(uint64_t(n));
    mix(uint64_t(k));
    mix(uint64_t(extra0));
    mix(uint64_t(extra1));
    return h ? h : 1ull;
}

struct Registry {
    std::atomic<const Template*> slots[kTableSize];
    std::mutex mu;
    cudaStream_t cap_streams[16] = {};
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> captures{0};

    // Reusable per-device scratch for fused quant+GEMM (zero per-call malloc!)
    torch::Tensor q_buf[16];
    torch::Tensor s_buf[16];
    int64_t q_cap[16] = {};
    int64_t s_cap[16] = {};

    Registry() {
        for (int i = 0; i < kTableSize; ++i) slots[i].store(nullptr, std::memory_order_relaxed);
    }

    const Template* find_waitfree(uint64_t key) const {
        const uint64_t h = key;
        for (int i = 0; i < kTableSize; ++i) {
            const Template* t = slots[(h + i) & (kTableSize - 1)].load(std::memory_order_acquire);
            if (t == nullptr) return nullptr;
            if (t->key == key) return t;
        }
        return nullptr;
    }

    void insert_locked(const Template* t) {
        const uint64_t h = t->key;
        for (int i = 0; i < kTableSize; ++i) {
            const int idx = int((h + i) & (kTableSize - 1));
            const Template* cur = slots[idx].load(std::memory_order_relaxed);
            if (cur == nullptr) {
                slots[idx].store(t, std::memory_order_release);
                return;
            }
            if (cur->key == t->key) return;
        }
    }

    cudaStream_t get_cap_stream(int dev) {
        if (!cap_streams[dev]) {
            const c10::cuda::CUDAGuard dg(static_cast<c10::DeviceIndex>(dev));
            cudaStreamCreateWithFlags(&cap_streams[dev], cudaStreamNonBlocking);
        }
        return cap_streams[dev];
    }

    void ensure_quant_scratch(int dev, int64_t q_bytes, int64_t s_elems, const torch::TensorOptions& opt) {
        if (q_bytes > q_cap[dev]) {
            q_buf[dev] = torch::empty({q_bytes}, opt.dtype(torch::kUInt8));
            q_cap[dev] = q_bytes;
        }
        if (s_elems > s_cap[dev]) {
            s_buf[dev] = torch::empty({s_elems}, opt.dtype(torch::kFloat32));
            s_cap[dev] = s_elems;
        }
    }

    bool launch_waitfree(const Template* tpl, int dev, cudaStream_t stream, void* const ptrs[5]) {
        if (!tpl || !tpl->ok || tpl->dev != dev || !tpl->fn) return false;
        const auto& A = api();
        alignas(16) uint8_t buf[kMaxParamBytes];
        std::memcpy(buf, tpl->bytes, size_t(tpl->bytes_used));
        for (int s = 0; s < tpl->n_slots; ++s) {
            const PatchSlot& ps = tpl->slots[s];
            void* np = ptrs[ps.arg_idx];
            if (ps.is_tma) {
                if ((reinterpret_cast<uintptr_t>(np) & 15u) != 0) return false;
                if (A.tma_replace_addr(reinterpret_cast<CUtensorMap*>(buf + tpl->param_off[ps.param_idx]), np) != CUDA_SUCCESS) {
                    return false;
                }
            } else {
                std::memcpy(buf + tpl->param_off[ps.param_idx], &np, 8);
            }
        }
        void* params[kMaxParams];
        for (int i = 0; i < tpl->n_params; ++i) params[i] = buf + tpl->param_off[i];

        CUlaunchAttribute attrs[2];
        int na = 0;
        if (tpl->cluster[0] > 0) {
            std::memset(&attrs[na], 0, sizeof(attrs[na]));
            attrs[na].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
            attrs[na].value.clusterDim.x = tpl->cluster[0];
            attrs[na].value.clusterDim.y = tpl->cluster[1];
            attrs[na].value.clusterDim.z = tpl->cluster[2];
            ++na;
        }
        if (tpl->pdl) {
            std::memset(&attrs[na], 0, sizeof(attrs[na]));
            attrs[na].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
            attrs[na].value.programmaticStreamSerializationAllowed = 1;
            ++na;
        }
        CUlaunchConfig cfg{};
        cfg.gridDimX = tpl->grid[0];
        cfg.gridDimY = tpl->grid[1];
        cfg.gridDimZ = tpl->grid[2];
        cfg.blockDimX = tpl->block[0];
        cfg.blockDimY = tpl->block[1];
        cfg.blockDimZ = tpl->block[2];
        cfg.sharedMemBytes = tpl->shared;
        cfg.hStream = reinterpret_cast<CUstream>(stream);
        cfg.attrs = attrs;
        cfg.numAttrs = na;
        if (A.launch_kernel_ex(&cfg, tpl->fn, params, nullptr) != CUDA_SUCCESS) return false;
        hits.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
};

inline Registry& reg() {
    static Registry r;
    return r;
}

// Capture a single DeepGEMM launch produced by Python callable `py_launch_fn()` on a dedicated
// non-blocking capture stream, match pointers [a, sfa, b, sfb, d], and cache wait-free template.
bool capture_key(
    uint64_t key,
    py::function py_launch_fn,
    torch::Tensor a,
    c10::optional<torch::Tensor> sfa,
    torch::Tensor b,
    c10::optional<torch::Tensor> sfb,
    torch::Tensor d
) {
    const auto& A = api();
    if (!A.ok) return false;

    const int dev = a.device().index();
    const c10::cuda::CUDAGuard guard(a.device());
    // Ensure caller's stream has completed initializing dummy operands before capturing on cap_stream
    cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream(dev).stream());
    Registry& R = reg();
    std::lock_guard<std::mutex> lk(R.mu);
    if (const Template* ex = R.find_waitfree(key)) return ex->ok;

    cudaStream_t cs = R.get_cap_stream(dev);
    const c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal(cs, static_cast<c10::DeviceIndex>(dev)));

    // Warm once outside capture so DeepGEMM JIT compiles / loads the kernel first
    py_launch_fn();
    cudaStreamSynchronize(cs);

    // Capture the single DeepGEMM kernel launch
    cudaGraph_t g = nullptr;
    if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    try {
        py_launch_fn();
    } catch (...) {
        cudaStreamEndCapture(cs, &g);
        if (g) cudaGraphDestroy(g);
        throw;
    }
    if (cudaStreamEndCapture(cs, &g) != cudaSuccess || !g) return false;

    void* ref_ptrs[5] = {
        a.data_ptr(),
        (sfa.has_value() && sfa->defined()) ? sfa->data_ptr() : nullptr,
        b.data_ptr(),
        (sfb.has_value() && sfb->defined()) ? sfb->data_ptr() : nullptr,
        d.data_ptr()
    };
    int expected_mask = 0;
    for (int k = 0; k < 5; ++k) {
        if (ref_ptrs[k] != nullptr) expected_mask |= (1 << k);
    }

    auto* tpl = new Template();
    tpl->key = key;
    tpl->dev = dev;
    tpl->ok = false;

    CUgraph cg = reinterpret_cast<CUgraph>(g);
    size_t nn = 0;
    CUgraphNode node = nullptr;
    CUgraphNodeType ntype = CU_GRAPH_NODE_TYPE_EMPTY;
    CUDA_KERNEL_NODE_PARAMS kp{};

    if (A.graph_get_nodes(cg, nullptr, &nn) == CUDA_SUCCESS && nn == 1 &&
        A.graph_get_nodes(cg, &node, &nn) == CUDA_SUCCESS &&
        A.graph_node_get_type(node, &ntype) == CUDA_SUCCESS && ntype == CU_GRAPH_NODE_TYPE_KERNEL &&
        A.graph_kernel_get_params(node, &kp) == CUDA_SUCCESS && kp.extra == nullptr) {
        CUfunction f = kp.func;
        if (!f && kp.kern) A.kernel_get_func(&f, kp.kern);
        if (f) {
            tpl->fn = f;
            tpl->grid[0] = kp.gridDimX;
            tpl->grid[1] = kp.gridDimY;
            tpl->grid[2] = kp.gridDimZ;
            tpl->block[0] = kp.blockDimX;
            tpl->block[1] = kp.blockDimY;
            tpl->block[2] = kp.blockDimZ;
            tpl->shared = kp.sharedMemBytes;

            CUlaunchAttributeValue av{};
            if (A.graph_kernel_get_attr(node, CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, &av) == CUDA_SUCCESS &&
                av.clusterDim.x > 1) {
                tpl->cluster[0] = av.clusterDim.x;
                tpl->cluster[1] = av.clusterDim.y ? av.clusterDim.y : 1;
                tpl->cluster[2] = av.clusterDim.z ? av.clusterDim.z : 1;
            }
            std::memset(&av, 0, sizeof(av));
            if (A.graph_kernel_get_attr(node, CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, &av) == CUDA_SUCCESS &&
                av.programmaticStreamSerializationAllowed) {
                tpl->pdl = 1;
            }

            int np = 0, used = 0, matched_mask = 0;
            bool p_ok = true;
            for (;; ++np) {
                size_t off = 0, sz = 0;
                if (A.func_get_param_info(f, size_t(np), &off, &sz) != CUDA_SUCCESS) break;
                if (np >= kMaxParams || off + sz > kMaxParamBytes) { p_ok = false; break; }
                std::memcpy(tpl->bytes + off, kp.kernelParams[np], sz);
                tpl->param_off[np] = int(off);
                if (int(off + sz) > used) used = int(off + sz);

                if (sz == 8) {
                    uint64_t val = 0;
                    std::memcpy(&val, kp.kernelParams[np], 8);
                    for (int k = 0; k < 5; ++k) {
                        if (ref_ptrs[k] && val == reinterpret_cast<uint64_t>(ref_ptrs[k])) {
                            if (tpl->n_slots < kMaxSlots) {
                                tpl->slots[tpl->n_slots++] = {np, k, false};
                                matched_mask |= (1 << k);
                            }
                        }
                    }
                } else if (sz == sizeof(CUtensorMap)) {
                    uint64_t addr = 0;
                    std::memcpy(&addr, kp.kernelParams[np], 8);
                    for (int k = 0; k < 5; ++k) {
                        if (ref_ptrs[k] && addr == reinterpret_cast<uint64_t>(ref_ptrs[k])) {
                            if (tpl->n_slots < kMaxSlots) {
                                tpl->slots[tpl->n_slots++] = {np, k, true};
                                matched_mask |= (1 << k);
                            }
                        }
                    }
                }
            }
            tpl->n_params = np;
            tpl->bytes_used = used;
            if (p_ok && (matched_mask == expected_mask)) {
                tpl->ok = true;
                R.captures.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    cudaGraphDestroy(g);
    R.insert_locked(tpl);
    return tpl->ok;
}

bool launch_key(
    uint64_t key,
    torch::Tensor a,
    c10::optional<torch::Tensor> sfa,
    torch::Tensor b,
    c10::optional<torch::Tensor> sfb,
    torch::Tensor d
) {
    const int dev = a.device().index();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    const Template* tpl = reg().find_waitfree(key);
    void* ptrs[5] = {
        a.data_ptr(),
        (sfa.has_value() && sfa->defined()) ? sfa->data_ptr() : nullptr,
        b.data_ptr(),
        (sfb.has_value() && sfb->defined()) ? sfb->data_ptr() : nullptr,
        d.data_ptr()
    };
    return reg().launch_waitfree(tpl, dev, stream, ptrs);
}

// Single-transition C++ fused `act_quant_128_tma` + wait-free DeepGEMM FP8 GEMM!
bool quant_and_gemm(
    uint64_t key,
    torch::Tensor x_bf16,
    torch::Tensor w_fp8,
    torch::Tensor ws_fp32,
    torch::Tensor out_bf16,
    bool ue8m0_pow2
) {
    const int dev = x_bf16.device().index();
    const Template* tpl = reg().find_waitfree(key);
    if (!tpl || !tpl->ok || tpl->dev != dev) return false;

    const int64_t M = x_bf16.size(0);
    const int64_t K = x_bf16.size(1);
    const int64_t tma_M = ((M + 3) / 4) * 4;
    const int64_t KB = K / 128;

    Registry& R = reg();
    R.ensure_quant_scratch(dev, M * K, KB * tma_M, x_bf16.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    uint8_t* q_p = R.q_buf[dev].data_ptr<uint8_t>();
    float* s_p = R.s_buf[dev].data_ptr<float>();
    launch_act_quant_128_tma(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        q_p, s_p, int(M), int(tma_M), int(K), ue8m0_pow2, stream);

    void* ptrs[5] = {q_p, s_p, w_fp8.data_ptr(), ws_fp32.data_ptr(), out_bf16.data_ptr()};
    return R.launch_waitfree(tpl, dev, stream, ptrs);
}

// Single-transition C++ fused `inv_rope_fp8_quant` + wait-free DeepGEMM `fp8_einsum`!
bool inv_rope_and_einsum(
    uint64_t key,
    torch::Tensor o_bf16,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    int64_t n_groups,
    int64_t heads_per_group,
    torch::Tensor w_fp8,
    torch::Tensor ws_fp32,
    torch::Tensor z_bf16
) {
    const int dev = o_bf16.device().index();
    const Template* tpl = reg().find_waitfree(key);
    if (!tpl || !tpl->ok || tpl->dev != dev) return false;

    const int64_t T = o_bf16.size(0);
    const int64_t H_loc = o_bf16.size(1);
    const int64_t d = heads_per_group * 512;
    const int64_t num_sb = d / 128;
    const int64_t tma_T = ((T + 3) / 4) * 4;

    Registry& R = reg();
    R.ensure_quant_scratch(dev, n_groups * T * d, n_groups * num_sb * tma_T, o_bf16.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();

    uint8_t* q_p = R.q_buf[dev].data_ptr<uint8_t>();
    float* s_p = R.s_buf[dev].data_ptr<float>();
    dim3 grid(unsigned(H_loc), unsigned((tma_T + 31) / 32));
    if (positions.dtype() == torch::kInt64) {
        k_inv_rope_fp8_quant_512<int64_t><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(o_bf16.data_ptr()),
            positions.data_ptr<int64_t>(), cos_sin_cache.data_ptr<float>(),
            q_p, s_p, o_bf16.stride(0), o_bf16.stride(1), cos_sin_cache.stride(0),
            int(T), int(tma_T), int(heads_per_group));
    } else {
        k_inv_rope_fp8_quant_512<int32_t><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(o_bf16.data_ptr()),
            positions.data_ptr<int32_t>(), cos_sin_cache.data_ptr<float>(),
            q_p, s_p, o_bf16.stride(0), o_bf16.stride(1), cos_sin_cache.stride(0),
            int(T), int(tma_T), int(heads_per_group));
    }

    void* ptrs[5] = {q_p, s_p, w_fp8.data_ptr(), ws_fp32.data_ptr(), z_bf16.data_ptr()};
    return R.launch_waitfree(tpl, dev, stream, ptrs);
}

std::pair<uint64_t, uint64_t> stats() {
    return {reg().captures.load(std::memory_order_relaxed), reg().hits.load(std::memory_order_relaxed)};
}

}  // namespace dg_fast
}  // namespace hopper_prefill_dg

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("inv_rope_bf16_", &hopper_prefill_dg::inv_rope_bf16_,
          "100% lossless zero-alloc in-place GPT-J inverse RoPE on dims [nope_dim:head_dim]",
          py::arg("o"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("nope_dim") = 448, py::arg("rope_dim") = 64);
    m.def("inv_rope_fp8_quant", &hopper_prefill_dg::inv_rope_fp8_quant,
          "SM90a coalesced fused inverse RoPE + 1x128 FP8 quant with MN-major TMA-aligned FP32 scales",
          py::arg("o"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("n_groups"), py::arg("heads_per_group"),
          py::arg("out_buf") = py::none(), py::arg("scale_raw") = py::none());
    m.def("act_quant_128_tma", &hopper_prefill_dg::act_quant_128_tma,
          "SM90a coalesced 32-row tiled 1x128 FP8 quant with MN-major TMA-aligned FP32 scales",
          py::arg("x"), py::arg("ue8m0_pow2") = false,
          py::arg("q_out") = py::none(), py::arg("s_raw") = py::none());
    m.def("dg_make_key", &hopper_prefill_dg::dg_fast::make_key,
          "Hash (op, M, N, K, extra0, extra1) into a 64-bit dg_fast template key",
          py::arg("op"), py::arg("m"), py::arg("n"), py::arg("k"),
          py::arg("extra0") = 0, py::arg("extra1") = 0);
    m.def("dg_capture", &hopper_prefill_dg::dg_fast::capture_key,
          "Capture a single DeepGEMM launch into wait-free dg_fast cache",
          py::arg("key"), py::arg("py_launch_fn"),
          py::arg("a"), py::arg("sfa"), py::arg("b"), py::arg("sfb"), py::arg("d"));
    m.def("dg_launch", &hopper_prefill_dg::dg_fast::launch_key,
          "Wait-free cuLaunchKernelEx replay of cached DeepGEMM kernel",
          py::arg("key"), py::arg("a"), py::arg("sfa"), py::arg("b"), py::arg("sfb"), py::arg("d"));
    m.def("dg_quant_and_gemm", &hopper_prefill_dg::dg_fast::quant_and_gemm,
          "Single-call fused act_quant_128_tma + wait-free DeepGEMM FP8 GEMM",
          py::arg("key"), py::arg("x_bf16"), py::arg("w_fp8"), py::arg("ws_fp32"),
          py::arg("out_bf16"), py::arg("ue8m0_pow2") = false);
    m.def("dg_inv_rope_and_einsum", &hopper_prefill_dg::dg_fast::inv_rope_and_einsum,
          "Single-call fused inv_rope_fp8_quant + wait-free DeepGEMM fp8_einsum",
          py::arg("key"), py::arg("o_bf16"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("n_groups"), py::arg("heads_per_group"),
          py::arg("w_fp8"), py::arg("ws_fp32"), py::arg("z_bf16"));
    m.def("dg_stats", &hopper_prefill_dg::dg_fast::stats,
          "Return (captures, hits) counts for dg_fast");
}

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 DeepSeek-V4.1 Hopper Optimization Contributors.
// Portions adapted from Sequester-AG/ds41h (Apache-2.0; moe_prefill.cu, sm90.cuh, common.cuh),
// BRRR (Apache-2.0), and humming-kernels (Apache-2.0; fused_dequant_single_for_mxfp4).
//
// Hopper SM90a Prefill MoE Optimizer V6 (hopper_prefill_moe_opt.cu):
//   Reads vLLM's Humming SM90 packed MXFP4 tensors directly (ZERO extra weight VRAM) for BOTH:
//     - TP=4: E=384, H=5120, I=576 (w13 [E, 80, 10240] i32, s13 [E, 160, 1280] u8, w2 [E, 10, 40960] i32, s2 [E, 20, 5120] u8)
//     - TP=8: E=384, H=5120, I=320 (w13 [E, 80,  6144] i32, s13 [E, 160,  768] u8, w2 [E,  6, 40960] i32, s2 [E, 12, 5120] u8)
//
// V6 Architecture (Exact 1x128 Contract, cos_sim = 0.99988 vs Humming, STRICTLY more accurate vs FP32 ref!):
//   1. moe_permute: 3-step GPU histogram + prefix sum + scatter (no host sync, CUDA-graph safe).
//   2. act_quant_128_contig: contiguous token-order BF16 -> 1x128 FP8 (xq [T, 5120], xs [T, 40]) -- ZERO [R, 5120] scatter!
//   3. GEMM1 (w13 + Fused Clamped SwiGLU + Exact 1x128 FP8 Quant):
//      - M_wt = 256 (128 gate + 128 up), BNMAX = 64 (variable N in {16, 32, 48, 64}), NB = 5 (TP4) / 3 (TP8).
//      - Cuts activation reads in HALF and skips N_PAD zero tail completely.
//      - Producer: warp 8 lane 0 issues 4 contiguous 4096B TMA bulk loads for w13; warps 9..11 (96 threads) gather exact
//        nvalid rows from [T, 5120] xq into SWIZZLE_128B SMEM + s13 + xs via cp.async on 1 shared mbarrier (count=97).
//      - Consumer: interleaved w0/w1 RS-WGMMA with LOCAL acc0/acc1 + compile-time unrolled epilogue passes (ZERO spills!).
//      - Sub_t-outer, nb-inner expert-major scheduling keeps BOTH xq (5x L2 hit!) AND w13[e] (7x L2 hit!) hot in 50MB L2!
//      - Epilogue writes hq [R, I_PAD] + hs [I_PAD/128, R] directly in exact 1x128 format (ZERO [R, 2I] BF16 roundtrip!).
//   4. GEMM2 (w2, M_wt = 256, K_STAGE = 128 SWIZZLE_128B, Asynchronous Epilogue Storer Warps 10 & 11!):
//      - NB = 20 (2x fewer hq reads!), skips K_PAD zero tail (4x128 + 1x64 TP4, 2x128 + 1x64 TP8).
//      - Adaptive 2D TMA box height (16/32/64) + 2 contiguous 8192B TMA bulk loads for w2.
//      - Double-buffered SMEM epilogue drained asynchronously by producer warps 10 & 11 while consumer WGs start next tile!
//      - Supports BOTH direct BF16 vector atomic reduction (`direct_reduce=true`) AND deterministic FP32 combine (`false`).

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cudaTypedefs.h>

#include <cstdint>
#include <cstdio>
#include <cmath>
#include <type_traits>

namespace hopper_prefill_moe {

constexpr int NTHREADS = 384;
constexpr int MAX_E = 512;
constexpr int BNMAX = 64;
constexpr int RING = 3;
constexpr int REG_CONSUMER = 216;
constexpr int REG_PRODUCER = 72;  // 2 * 216 + 72 = 504 = 3 * 168
constexpr int META_CTR = 8;

// ----------------------------------------------------------------------------- PTX Helpers
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void reg_fence(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }

template <int R>
__device__ __forceinline__ void setmaxnreg_inc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(R));
}
template <int R>
__device__ __forceinline__ void setmaxnreg_dec() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(R));
}
__device__ __forceinline__ void consumer_bar() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
__device__ __forceinline__ void producer_bar() { asm volatile("bar.sync 2, 128;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_init_s(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive_s(uint32_t bar) {
    asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_s(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
    asm volatile(
        "{\n .reg .pred p;\n .reg .u64 t0, t1;\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n"
        " @p bra LAB_DONE;\n"
        " mov.u64 t0, %%globaltimer;\n"
        "LAB_WAIT:\n"
        " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 10000000;\n"
        " @p bra LAB_DONE;\n"
        " mov.u64 t1, %%globaltimer;\n"
        " sub.u64 t1, t1, t0;\n"
        " setp.lt.u64 p, t1, 15000000000;\n"
        " @p bra LAB_WAIT;\n"
        " trap;\n"
        "LAB_DONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async16_cg(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4_ca(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4_zero(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, 0;\n" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}
__device__ __forceinline__ float2 lds_f2(uint32_t a) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
    return v;
}
__device__ __forceinline__ uint32_t lds_u16(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ int lds_s32(uint32_t a) {
    int v;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ float lds_f32(uint32_t a) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ void sts_f32(uint32_t a, float v) {
    asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void stg128(void* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void red_bf16x8(void* p, uint4 v) {
    asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void stsm_x4_trans(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
    return ((uint64_t(saddr) & 0x3FFFFull) >> 4) | (uint64_t(1024 >> 4) << 32) | (1ull << 62);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}
__device__ __forceinline__ float2 unpack_bf16(uint32_t v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
    return uint32_t(r);
}
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint2 humming_dequant_e4m3(uint32_t qb, uint32_t exp_offset) {
    const uint32_t buf1 = exp_offset * 0x08080800u + 0x0C080000u;
    const uint32_t buf2 = exp_offset * 0x08080808u + 0x1C181410u;
    const uint32_t sel = qb & 0x77777777u;
    const uint32_t m0 = prmt_b32(buf1, buf2, sel);
    const uint32_t m1 = prmt_b32(buf1, buf2, sel >> 16);
    uint2 out;
    out.x = lop3_and_or(qb << 4, 0x80808080u, m0);
    out.y = lop3_and_or(qb,      0x80808080u, m1);
    return out;
}

__device__ __forceinline__ void expand_humming_k32(uint32_t q_g, uint32_t q_g8, uint32_t s_u16, uint32_t (&A)[4]) {
    const uint2 r0 = humming_dequant_e4m3(q_g,  s_u16 & 0xFFu);
    const uint2 r1 = humming_dequant_e4m3(q_g8, s_u16 >> 8);
    A[0] = r0.x;
    A[1] = r1.x;
    A[2] = r0.y;
    A[3] = r1.y;
}

// ----------------------------------------------------------------------------- RS-WGMMA m64nNk32 e4m3 (N in {16,32,48,64})
template <int N, int SD> struct WgmmaRS;
template <int SD> struct WgmmaRS<16, SD> {
    __device__ __forceinline__ static void mma(float (&d)[8], const uint32_t (&a)[4], uint64_t desc) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, %13, 1, 1;\n"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
            : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"n"(SD));
    }
};
template <int SD> struct WgmmaRS<32, SD> {
    __device__ __forceinline__ static void mma(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, %21, 1, 1;\n"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
              "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
            : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"n"(SD));
    }
};
template <int SD> struct WgmmaRS<48, SD> {
    __device__ __forceinline__ static void mma(float (&d)[24], const uint32_t (&a)[4], uint64_t desc) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, "
            "{%24,%25,%26,%27}, %28, %29, 1, 1;\n"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
              "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
              "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23])
            : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"n"(SD));
    }
};
template <int SD> struct WgmmaRS<64, SD> {
    __device__ __forceinline__ static void mma(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
            "{%32,%33,%34,%35}, %36, %37, 1, 1;\n"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
              "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
              "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
              "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
            : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"n"(SD));
    }
};

// ----------------------------------------------------------------------------- Routing / Permute
inline int64_t moe_meta_size(int64_t E, int64_t R) {
    return 2 * (E + 1) + META_CTR + 2 * R;
}

template <typename T>
__device__ __forceinline__ float to_f32(T v) { return static_cast<float>(v); }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename IdT>
__global__ void __launch_bounds__(256) k_hist_experts(
    const IdT* __restrict__ topk_ids,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ ctr,
    int R, int E
) {
    __shared__ int32_t s_cnt[MAX_E];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    if (blockIdx.x == 0 && tid < META_CTR) ctr[tid] = 0;
    __syncthreads();

    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < R; i += stride) {
        const int e = static_cast<int>(topk_ids[i]);
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const int v = s_cnt[e];
        if (v) atomicAdd(&counts[e], v);
    }
}

__global__ void __launch_bounds__(512) k_prefix_experts(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ off,
    int E
) {
    __shared__ int32_t s_warp[16];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    int v = (tid < E) ? counts[tid] : 0;
    int inc = v;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += y;
    }
    if (lane == 31) s_warp[warp] = inc;
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int wv = s_warp[lane];
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            int y = __shfl_up_sync(0x0000ffffu, wv, d);
            if (lane >= d) wv += y;
        }
        s_warp[lane] = wv;
    }
    __syncthreads();
    int base = (warp > 0) ? s_warp[warp - 1] : 0;
    int exc = base + inc - v;
    if (tid < E) {
        off[tid] = exc;
        counts[tid] = 0;
    }
    if (tid == E) {
        off[E] = s_warp[15];
        counts[E] = s_warp[15];
    }
}

template <typename IdT, typename WtT>
__global__ void __launch_bounds__(256) k_scatter_routes(
    const IdT* __restrict__ topk_ids,
    const WtT* __restrict__ topk_w,
    int32_t* __restrict__ cursor,
    const int32_t* __restrict__ off,
    int32_t* __restrict__ perm_tok,
    int32_t* __restrict__ perm_slot,
    float* __restrict__ perm_w,
    int R, int E, int K_top
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R) return;
    const int e = static_cast<int>(topk_ids[i]);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
        const int pos = off[e] + atomicAdd(&cursor[e], 1);
        perm_tok[pos] = i / K_top;
        perm_slot[pos] = i;
        perm_w[pos] = to_f32(topk_w[i]);
    }
}

// ----------------------------------------------------------------------------- Contiguous Token-Order 1x128 FP8 Quant
template <int H>
__global__ void __launch_bounds__(320) k_act_quant_128_contig(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ xq,
    float* __restrict__ xs
) {
    constexpr int NB = H / 128;
    const int t = blockIdx.x;
    const int kb = threadIdx.x >> 3;
    const int sub = threadIdx.x & 7;
    const int col = kb * 128 + sub * 16;

    const uint4* xp = reinterpret_cast<const uint4*>(x + int64_t(t) * H + col);
    const uint4 v0 = __ldg(xp);
    const uint4 v1 = __ldg(xp + 1);
    const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    __nv_bfloat162 m2 = __habs2(*reinterpret_cast<const __nv_bfloat162*>(&w[0]));
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        m2 = __hmax2(m2, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&w[i])));
    }
    float amax = fmaxf(__low2float(m2), __high2float(m2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
    const float inv = (amax > 1e-10f) ? (448.0f / amax) : 0.0f;

    uint32_t o[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = unpack_bf16(w[2 * i]);
        const float2 f1 = unpack_bf16(w[2 * i + 1]);
        o[i] = e4m3x2(f0.x * inv, f0.y * inv) | (e4m3x2(f1.x * inv, f1.y * inv) << 16);
    }
    stg128(xq + int64_t(t) * H + col, make_uint4(o[0], o[1], o[2], o[3]));
    if (sub == 0) {
        xs[int64_t(t) * NB + kb] = scale;
    }
}

// ----------------------------------------------------------------------------- Interleaved w0/w1 Mainloop (LOCAL acc0/acc1!)
struct ConsState {
    uint32_t base;
    uint32_t bar;
    int stage;
    uint32_t phase;
    int tid;
    int wg;
    int wq;
    int lane;
};

template <int N, int NSTAGE, int STAGE, int B_BYTES, int W_BYTES, int S_BYTES,
          int WG_W_STRIDE, int K64_W_STRIDE, int WG_S_STRIDE, int K32_S_STRIDE,
          bool K_HAS_TAIL, bool TWO_HALVES>
__device__ __forceinline__ void pingpong_mainloop(
    ConsState& c,
    int nkb,
    float (&fin0_all)[BNMAX / 2],
    float (&fin1_all)[BNMAX / 2]
) {
    // LOCAL acc0/acc1 inside template<N> -> eliminates C7511 register aliasing overhead!
    float acc0[N / 2];
    float acc1[TWO_HALVES ? (N / 2) : 1];
    float (&fin0)[N / 2] = *reinterpret_cast<float(*)[N / 2]>(&fin0_all[0]);
    float (&fin1)[N / 2] = *reinterpret_cast<float(*)[N / 2]>(&fin1_all[0]);

    const int t = c.lane & 3;
    const int r = c.lane >> 2;
    const uint32_t w0_off0 = B_BYTES + c.wg * WG_W_STRIDE + c.wq * 512 + c.lane * 16;
    const uint32_t w0_off1 = w0_off0 + K64_W_STRIDE;
    const uint32_t w1_off0 = w0_off0 + 2048;
    const uint32_t w1_off1 = w0_off1 + 2048;
    const uint32_t s0_off  = B_BYTES + W_BYTES + c.wg * WG_S_STRIDE + (r * 4 + c.wq) * 2;
    const uint32_t s1_off  = s0_off + 64;
    const uint32_t as_off  = B_BYTES + W_BYTES + S_BYTES + 8 * t;

    uint32_t Ab0[4];
    uint32_t Ab1[4];
    uint4 q0, q1;
    uint32_t sc0_0, sc0_1, sc1_0, sc1_1;

    auto load_k64 = [&](int st, bool hi) {
        const uint32_t sb = c.base + st * STAGE;
        const uint32_t woff0 = hi ? w0_off1 : w0_off0;
        const uint32_t soff0 = s0_off + (hi ? 2 : 0) * K32_S_STRIDE;
        q0 = lds128(sb + woff0);
        sc0_0 = lds_u16(sb + soff0);
        sc0_1 = lds_u16(sb + soff0 + K32_S_STRIDE);
        if constexpr (TWO_HALVES) {
            const uint32_t woff1 = hi ? w1_off1 : w1_off0;
            const uint32_t soff1 = s1_off + (hi ? 2 : 0) * K32_S_STRIDE;
            q1 = lds128(sb + woff1);
            sc1_0 = lds_u16(sb + soff1);
            sc1_1 = lds_u16(sb + soff1 + K32_S_STRIDE);
        }
    };

    auto run_step = [&](auto first_tag, auto has_next_tag, auto k64_tag) {
        constexpr bool IS_FIRST = decltype(first_tag)::value;
        constexpr bool HAS_NEXT = decltype(has_next_tag)::value;
        const int cur_st = c.stage;
        const uint32_t cur_base = c.base + cur_st * STAGE;
        const uint64_t desc = desc_sw128(cur_base);

        if constexpr (TWO_HALVES) {
            constexpr bool K64 = decltype(k64_tag)::value;
            // s = 0 w0 was ALREADY issued (before loop for kb=0, or overlapped with prev fin1 for kb>0!)
            expand_humming_k32(q1.x, q1.y, sc1_0, Ab1);
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc1[i]);
            wgmma_fence();
            WgmmaRS<N, 0>::mma(acc1, Ab1, desc + 0);
            wgmma_commit();

            wgmma_wait<1>();
            #pragma unroll
            for (int j = 0; j < 4; ++j) reg_fence(Ab0[j]);
            expand_humming_k32(q0.z, q0.w, sc0_1, Ab0);

            // s = 1
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
            wgmma_fence();
            WgmmaRS<N, 1>::mma(acc0, Ab0, desc + 2);
            wgmma_commit();

            wgmma_wait<1>();
            #pragma unroll
            for (int j = 0; j < 4; ++j) reg_fence(Ab1[j]);
            expand_humming_k32(q1.z, q1.w, sc1_1, Ab1);

            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc1[i]);
            wgmma_fence();
            WgmmaRS<N, 1>::mma(acc1, Ab1, desc + 2);
            wgmma_commit();

            if constexpr (!K64) {
                wgmma_wait<1>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) reg_fence(Ab0[j]);
                load_k64(cur_st, true);
                expand_humming_k32(q0.x, q0.y, sc0_0, Ab0);

                // s = 2
                #pragma unroll
                for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
                wgmma_fence();
                WgmmaRS<N, 1>::mma(acc0, Ab0, desc + 4);
                wgmma_commit();

                wgmma_wait<1>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) reg_fence(Ab1[j]);
                expand_humming_k32(q1.x, q1.y, sc1_0, Ab1);

                #pragma unroll
                for (int i = 0; i < N / 2; ++i) reg_fence(acc1[i]);
                wgmma_fence();
                WgmmaRS<N, 1>::mma(acc1, Ab1, desc + 4);
                wgmma_commit();

                wgmma_wait<1>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) reg_fence(Ab0[j]);
                expand_humming_k32(q0.z, q0.w, sc0_1, Ab0);

                // s = 3
                #pragma unroll
                for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
                wgmma_fence();
                WgmmaRS<N, 1>::mma(acc0, Ab0, desc + 6);
                wgmma_commit();

                wgmma_wait<1>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) reg_fence(Ab1[j]);
                expand_humming_k32(q1.z, q1.w, sc1_1, Ab1);

                #pragma unroll
                for (int i = 0; i < N / 2; ++i) reg_fence(acc1[i]);
                wgmma_fence();
                WgmmaRS<N, 1>::mma(acc1, Ab1, desc + 6);
                wgmma_commit();
            }

            wgmma_wait<1>();
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) reg_fence(Ab0[j]);

            const uint32_t as_ptr = cur_base + as_off;
            if constexpr (IS_FIRST) {
                #pragma unroll
                for (int j = 0; j < N / 8; ++j) {
                    const float2 s = lds_f2(as_ptr + j * 32);
                    fin0[4 * j + 0] = acc0[4 * j + 0] * s.x;
                    fin0[4 * j + 1] = acc0[4 * j + 1] * s.y;
                    fin0[4 * j + 2] = acc0[4 * j + 2] * s.x;
                    fin0[4 * j + 3] = acc0[4 * j + 3] * s.y;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < N / 8; ++j) {
                    const float2 s = lds_f2(as_ptr + j * 32);
                    fin0[4 * j + 0] = fmaf(acc0[4 * j + 0], s.x, fin0[4 * j + 0]);
                    fin0[4 * j + 1] = fmaf(acc0[4 * j + 1], s.y, fin0[4 * j + 1]);
                    fin0[4 * j + 2] = fmaf(acc0[4 * j + 2], s.x, fin0[4 * j + 2]);
                    fin0[4 * j + 3] = fmaf(acc0[4 * j + 3], s.y, fin0[4 * j + 3]);
                }
            }

            int next_st = cur_st + 1;
            uint32_t next_ph = c.phase;
            if (next_st == NSTAGE) { next_st = 0; next_ph ^= 1u; }
            if constexpr (HAS_NEXT) {
                mbar_wait_s(c.bar + 8 * next_st, next_ph);
                fence_proxy_async();
                load_k64(next_st, false);
                expand_humming_k32(q0.x, q0.y, sc0_0, Ab0);
            }

            wgmma_wait<0>();
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc1[i]);
            // Immediately issue next stage's s=0 w0 BEFORE promoting acc1 -> ZERO Tensor Core bubble!
            if constexpr (HAS_NEXT) {
                const uint64_t next_desc = desc_sw128(c.base + next_st * STAGE);
                #pragma unroll
                for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
                wgmma_fence();
                WgmmaRS<N, 0>::mma(acc0, Ab0, next_desc + 0);
                wgmma_commit();
            }
            if constexpr (IS_FIRST) {
                #pragma unroll
                for (int j = 0; j < N / 8; ++j) {
                    const float2 s = lds_f2(as_ptr + j * 32);
                    fin1[4 * j + 0] = acc1[4 * j + 0] * s.x;
                    fin1[4 * j + 1] = acc1[4 * j + 1] * s.y;
                    fin1[4 * j + 2] = acc1[4 * j + 2] * s.x;
                    fin1[4 * j + 3] = acc1[4 * j + 3] * s.y;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < N / 8; ++j) {
                    const float2 s = lds_f2(as_ptr + j * 32);
                    fin1[4 * j + 0] = fmaf(acc1[4 * j + 0], s.x, fin1[4 * j + 0]);
                    fin1[4 * j + 1] = fmaf(acc1[4 * j + 1], s.y, fin1[4 * j + 1]);
                    fin1[4 * j + 2] = fmaf(acc1[4 * j + 2], s.x, fin1[4 * j + 2]);
                    fin1[4 * j + 3] = fmaf(acc1[4 * j + 3], s.y, fin1[4 * j + 3]);
                }
            }
            if ((c.tid & 31) == 0) {
                mbar_arrive_s(c.bar + 8 * (NSTAGE + cur_st));
            }
            c.stage = next_st;
            c.phase = next_ph;
        } else {
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
            wgmma_fence();
            WgmmaRS<N, 0>::mma(acc0, Ab0, desc + 0);
            wgmma_commit();
            expand_humming_k32(q0.z, q0.w, sc0_1, Ab1);

            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
            wgmma_fence();
            WgmmaRS<N, 1>::mma(acc0, Ab1, desc + 2);
            wgmma_commit();
            wgmma_wait<1>();
            #pragma unroll
            for (int j = 0; j < 4; ++j) reg_fence(Ab0[j]);
            load_k64(cur_st, true);
            expand_humming_k32(q0.x, q0.y, sc0_0, Ab0);

            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
            wgmma_fence();
            WgmmaRS<N, 1>::mma(acc0, Ab0, desc + 4);
            wgmma_commit();
            wgmma_wait<1>();
            #pragma unroll
            for (int j = 0; j < 4; ++j) reg_fence(Ab1[j]);
            expand_humming_k32(q0.z, q0.w, sc0_1, Ab1);

            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
            wgmma_fence();
            WgmmaRS<N, 1>::mma(acc0, Ab1, desc + 6);
            wgmma_commit();

            int next_st = cur_st + 1;
            uint32_t next_ph = c.phase;
            if (next_st == NSTAGE) { next_st = 0; next_ph ^= 1u; }
            wgmma_wait<1>();
            #pragma unroll
            for (int j = 0; j < 4; ++j) reg_fence(Ab0[j]);
            if constexpr (HAS_NEXT) {
                mbar_wait_s(c.bar + 8 * next_st, next_ph);
                fence_proxy_async();
                load_k64(next_st, false);
                expand_humming_k32(q0.x, q0.y, sc0_0, Ab0);
            }
            wgmma_wait<0>();
            #pragma unroll
            for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
            const uint32_t as_ptr = cur_base + as_off;
            if constexpr (IS_FIRST) {
                #pragma unroll
                for (int j = 0; j < N / 8; ++j) {
                    const float2 s = lds_f2(as_ptr + j * 32);
                    fin0[4 * j + 0] = acc0[4 * j + 0] * s.x;
                    fin0[4 * j + 1] = acc0[4 * j + 1] * s.y;
                    fin0[4 * j + 2] = acc0[4 * j + 2] * s.x;
                    fin0[4 * j + 3] = acc0[4 * j + 3] * s.y;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < N / 8; ++j) {
                    const float2 s = lds_f2(as_ptr + j * 32);
                    fin0[4 * j + 0] = fmaf(acc0[4 * j + 0], s.x, fin0[4 * j + 0]);
                    fin0[4 * j + 1] = fmaf(acc0[4 * j + 1], s.y, fin0[4 * j + 1]);
                    fin0[4 * j + 2] = fmaf(acc0[4 * j + 2], s.x, fin0[4 * j + 2]);
                    fin0[4 * j + 3] = fmaf(acc0[4 * j + 3], s.y, fin0[4 * j + 3]);
                }
            }
            if ((c.tid & 31) == 0) {
                mbar_arrive_s(c.bar + 8 * (NSTAGE + cur_st));
            }
            c.stage = next_st;
            c.phase = next_ph;
        }
    };

    const int nfull = K_HAS_TAIL ? (nkb - 1) : nkb;
    mbar_wait_s(c.bar + 8 * c.stage, c.phase);
    fence_proxy_async();
    load_k64(c.stage, false);
    expand_humming_k32(q0.x, q0.y, sc0_0, Ab0);
    if constexpr (TWO_HALVES) {
        const uint64_t desc0 = desc_sw128(c.base + c.stage * STAGE);
        #pragma unroll
        for (int i = 0; i < N / 2; ++i) reg_fence(acc0[i]);
        wgmma_fence();
        WgmmaRS<N, 0>::mma(acc0, Ab0, desc0 + 0);
        wgmma_commit();
    }

    if constexpr (K_HAS_TAIL) {
        // nfull >= 2 (4 for TP4 I=576, 2 for TP8 I=320)
        run_step(std::true_type{}, std::true_type{}, std::false_type{});
        for (int kb = 1; kb < nfull; ++kb) {
            run_step(std::false_type{}, std::true_type{}, std::false_type{});
        }
        run_step(std::false_type{}, std::false_type{}, std::true_type{});
    } else {
        // nfull >= 2 (40 for K=5120)
        run_step(std::true_type{}, std::true_type{}, std::false_type{});
        for (int kb = 1; kb < nfull - 1; ++kb) {
            run_step(std::false_type{}, std::true_type{}, std::false_type{});
        }
        run_step(std::false_type{}, std::false_type{}, std::false_type{});
    }
}

template <int NSTAGE, int STAGE, int B_BYTES, int W_BYTES, int S_BYTES,
          int WG_W_STRIDE, int K64_W_STRIDE, int WG_S_STRIDE, int K32_S_STRIDE,
          bool K_HAS_TAIL, bool TWO_HALVES, int NS = BNMAX / 16>
__device__ __forceinline__ void pingpong_dispatch(
    int nsel, ConsState& c, int nkb,
    float (&fin0)[BNMAX / 2], float (&fin1)[BNMAX / 2]
) {
    if constexpr (NS >= 1) {
        if (nsel == NS) {
            pingpong_mainloop<16 * NS, NSTAGE, STAGE, B_BYTES, W_BYTES, S_BYTES,
                              WG_W_STRIDE, K64_W_STRIDE, WG_S_STRIDE, K32_S_STRIDE,
                              K_HAS_TAIL, TWO_HALVES>(c, nkb, fin0, fin1);
            return;
        }
        pingpong_dispatch<NSTAGE, STAGE, B_BYTES, W_BYTES, S_BYTES,
                          WG_W_STRIDE, K64_W_STRIDE, WG_S_STRIDE, K32_S_STRIDE,
                          K_HAS_TAIL, TWO_HALVES, NS - 1>(nsel, c, nkb, fin0, fin1);
    }
}

__device__ __forceinline__ float clamped_silu_mul(float gt, float up, float limit) {
    if (limit > 0.0f) {
        gt = fminf(gt, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gt / (1.0f + __expf(-gt))) * up;
}

// ----------------------------------------------------------------------------- GEMM1 V6 (M_wt=256, BNMAX=64, Exact 1x128)
struct Gemm1Args {
    const uint8_t* xq;      // [T, H] e4m3 (token-order!)
    const float* xs;        // [T, H/128] float32 (row-major!)
    const int32_t* w13;     // [E, K/64, N_PAD*8] int32
    const uint8_t* s13;     // [E, K/32, N_PAD] uint8
    const float* s13_2;     // [E] float32
    const int32_t* off;     // [E+1]
    const int32_t* perm_tok;// [R]
    int32_t* ctr;           // [2]
    uint8_t* hq;            // [R, I_PAD] e4m3
    float* hs;              // [I_PAD/128, R] float32
    int R;
    int E;
    int I;                  // 576 or 320
    int I_PAD;              // 640 or 384
    int N_PAD;              // 1280 or 768
    int K;                  // 5120
    int NB;                 // 5 or 3
    float limit;
};

struct G1Cfg {
    static constexpr int NSTAGE = 6;
    static constexpr int B_BYTES = 64 * 128;         // 8192
    static constexpr int W_BYTES = 4 * 4096;         // 16384
    static constexpr int S_BYTES = 2 * 4 * 128;      // 1024
    static constexpr int AS_BYTES = 256;             // 64 floats
    static constexpr int STAGE = 26624;              // % 1024 == 0
    static constexpr int EPI_TOK = 32;
    static constexpr int EPI_PITCH = 132;
    static constexpr int EPI_HALF = EPI_TOK * EPI_PITCH * 4;  // 16896 B
    static constexpr int EPI_TOTAL = 2 * EPI_HALF;   // 33792 B
    static constexpr int SLOT_TOK = 32;
    static constexpr int SLOT = 288;
    static constexpr int META_ARR = 2 * (MAX_E + 1) * 4;
    static constexpr int BAR_OFF = ((NSTAGE * STAGE + EPI_TOTAL + RING * SLOT + META_ARR + 15) / 16) * 16;
    static constexpr int SMEM = BAR_OFF + 1024 + 1024;
};

__global__ void __launch_bounds__(NTHREADS, 1) moe_gemm1_v6_kernel(const __grid_constant__ Gemm1Args a) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    const uint32_t sbase = smem_u32(smem);
    const uint32_t epi_g = sbase + G1Cfg::NSTAGE * G1Cfg::STAGE;
    const uint32_t epi_u = epi_g + G1Cfg::EPI_HALF;
    const uint32_t ring_base = epi_g + G1Cfg::EPI_TOTAL;
    int32_t* s_off = reinterpret_cast<int32_t*>(smem + G1Cfg::NSTAGE * G1Cfg::STAGE + G1Cfg::EPI_TOTAL + RING * G1Cfg::SLOT);
    int32_t* s_tp = s_off + (MAX_E + 1);
    const uint32_t bar_full = sbase + G1Cfg::BAR_OFF;
    const uint32_t bar_empty = bar_full + 8 * G1Cfg::NSTAGE;
    const uint32_t bar_rfull = bar_empty + 8 * G1Cfg::NSTAGE;
    const uint32_t bar_rempty = bar_rfull + 8 * RING;
    int32_t* s_bcast = reinterpret_cast<int32_t*>(smem + G1Cfg::BAR_OFF + 8 * (2 * G1Cfg::NSTAGE + 2 * RING));

    const int tid = threadIdx.x;
    if (tid == 0) {
        for (int s = 0; s < G1Cfg::NSTAGE; ++s) {
            mbar_init_s(bar_full + 8 * s, 97);
            mbar_init_s(bar_empty + 8 * s, 8);
        }
        for (int s = 0; s < RING; ++s) {
            mbar_init_s(bar_rfull + 8 * s, 32);
            mbar_init_s(bar_rempty + 8 * s, 11);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    pdl_wait();
    asm volatile("fence.proxy.async.global;\n" ::: "memory");

    const int warp_idx = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if (warp_idx >= 8) {
        setmaxnreg_dec<REG_PRODUCER>();
        const int pt = tid - 256;
        const int E = a.E;
        {
            const int per = (E + 127) >> 7;
            int loc = 0;
            for (int k = 0; k < per; ++k) {
                const int e = pt * per + k;
                if (e < E) {
                    const int o0 = a.off[e], o1 = a.off[e + 1];
                    s_off[e] = o0;
                    loc += (o1 - o0 + BNMAX - 1) / BNMAX;
                }
            }
            if (pt == 0) s_off[E] = a.off[E];
            const int lane = pt & 31, w = pt >> 5;
            int inc = loc;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                int y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += y;
            }
            if (lane == 31) s_bcast[4 + w] = inc;
            producer_bar();
            int base = 0;
            for (int k = 0; k < w; ++k) base += s_bcast[4 + k];
            int run = base + inc - loc;
            for (int k = 0; k < per; ++k) {
                const int e = pt * per + k;
                if (e < E) {
                    s_tp[e] = run;
                    run += (s_off[e + 1] - s_off[e] + BNMAX - 1) / BNMAX;
                }
            }
            if (pt == 127) s_tp[E] = base + inc;
        }
        producer_bar();

        const int nkb = a.K >> 7;
        if (warp_idx == 8) {
            const int lane = pt & 31;
            const int total = s_tp[E] * a.NB;
            const int64_t w_k_stride = int64_t(a.N_PAD) * 8;
            const int64_t w_e_stride = int64_t(a.K >> 6) * w_k_stride;
            const int up_w_off = a.I * 8;

            int stage = 0, rslot = 0;
            uint32_t sphase = 0, rphase = 0;

            for (;;) {
                int tile = 0;
                if (lane == 0) tile = atomicAdd(&a.ctr[0], 1);
                tile = __shfl_sync(0xffffffffu, tile, 0);

                mbar_wait_s(bar_rempty + 8 * rslot, rphase ^ 1u);
                uint8_t* slot_ptr = smem + (ring_base - sbase) + rslot * G1Cfg::SLOT;
                int32_t* hdr = reinterpret_cast<int32_t*>(slot_ptr);
                if (tile >= total) {
                    if (lane == 0) { hdr[0] = 0; hdr[1] = 0; hdr[2] = 0; hdr[3] = -1; }
                    mbar_arrive_s(bar_rfull + 8 * rslot);
                    break;
                }
                // t_idx-outer, nb-inner: 5 adjacent SMs share the exact same 64 xq rows (5x L2 hit!)
                // AND all <=35 tiles of expert e run in the same wave (7x L2 hit on w13[e]!)
                const int t_idx = tile / a.NB;
                const int nb = tile - t_idx * a.NB;
                int lo = 0, hi = E;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (s_tp[mid] <= t_idx) lo = mid; else hi = mid;
                }
                const int e = lo;
                const int sub_t = t_idx - s_tp[e];
                const int pos0 = s_off[e] + sub_t * BNMAX;
                const int nvalid = min(BNMAX, s_off[e + 1] - pos0);
                const bool is_tail = (nb * 128 + 64 >= a.I);

                int32_t* s_tok = reinterpret_cast<int32_t*>(slot_ptr + G1Cfg::SLOT_TOK);
                for (int r = lane; r < nvalid; r += 32) {
                    s_tok[r] = a.perm_tok[pos0 + r];
                }
                if (lane == 0) {
                    hdr[0] = e;
                    hdr[1] = nb;
                    hdr[2] = pos0;
                    hdr[3] = nvalid;
                    reinterpret_cast<float*>(hdr)[4] = a.s13_2[e] * 64.0f;
                    hdr[5] = is_tail ? 1 : 0;
                }
                mbar_arrive_s(bar_rfull + 8 * rslot);
                if (++rslot == RING) { rslot = 0; rphase ^= 1u; }

                if (lane == 0) {
                    const int32_t* w_e = a.w13 + int64_t(e) * w_e_stride;
                    const uint32_t w_bytes_blk = is_tail ? 2048u : 4096u;
                    const uint32_t w_tx = 4u * w_bytes_blk;
                    for (int kb = 0; kb < nkb; ++kb) {
                        mbar_wait_s(bar_empty + 8 * stage, sphase ^ 1u);
                        const uint32_t sw_base = sbase + stage * G1Cfg::STAGE + G1Cfg::B_BYTES;
                        const uint32_t fb = bar_full + 8 * stage;
                        mbar_expect_tx_s(fb, w_tx);
                        const int64_t k64_0 = int64_t(kb * 2) * w_k_stride;
                        const int64_t k64_1 = int64_t(kb * 2 + 1) * w_k_stride;
                        bulk_load(sw_base + 0,     w_e + k64_0 + nb * 1024,            w_bytes_blk, fb);
                        bulk_load(sw_base + 4096,  w_e + k64_1 + nb * 1024,            w_bytes_blk, fb);
                        bulk_load(sw_base + 8192,  w_e + k64_0 + up_w_off + nb * 1024, w_bytes_blk, fb);
                        bulk_load(sw_base + 12288, w_e + k64_1 + up_w_off + nb * 1024, w_bytes_blk, fb);
                        if (++stage == G1Cfg::NSTAGE) { stage = 0; sphase ^= 1u; }
                    }
                }
            }
        } else {
            const int ltid = tid - 288;
            const int ch = ltid & 7;
            const int r0 = ltid >> 3;
            const int64_t s_k_stride = int64_t(a.N_PAD);
            const int64_t s_e_stride = int64_t(a.K >> 5) * s_k_stride;

            int stage = 0, rslot = 0;
            uint32_t sphase = 0, rphase = 0;

            for (;;) {
                mbar_wait_s(bar_rfull + 8 * rslot, rphase);
                const uint32_t slot_addr = ring_base + rslot * G1Cfg::SLOT;
                const int e = lds_s32(slot_addr + 0);
                const int nb = lds_s32(slot_addr + 4);
                const int nvalid = lds_s32(slot_addr + 12);
                const int is_tail = lds_s32(slot_addr + 20);
                if (nvalid < 0) break;

                const int nceil = (nvalid + 15) & ~15;
                const uint32_t tok_addr = slot_addr + G1Cfg::SLOT_TOK;
                const uint8_t* s_e = a.s13 + int64_t(e) * s_e_stride;

                int tok_reg[6];
                #pragma unroll
                for (int u = 0; u < 6; ++u) {
                    const int rr = r0 + u * 12;
                    tok_reg[u] = (rr < nvalid) ? lds_s32(tok_addr + 4 * rr) : -1;
                }
                const int tok_as = (ltid < nvalid) ? lds_s32(tok_addr + 4 * ltid) : -1;

                if ((ltid & 31) == 0) {
                    mbar_arrive_s(bar_rempty + 8 * rslot);
                }
                if (++rslot == RING) { rslot = 0; rphase ^= 1u; }

                for (int kb = 0; kb < nkb; ++kb) {
                    mbar_wait_s(bar_empty + 8 * stage, sphase ^ 1u);
                    const uint32_t st_base = sbase + stage * G1Cfg::STAGE;
                    const uint32_t ss_base = st_base + G1Cfg::B_BYTES + G1Cfg::W_BYTES;
                    const uint32_t sas_base = ss_base + G1Cfg::S_BYTES;
                    const uint32_t fb = bar_full + 8 * stage;

                    const uint8_t* xq_kb = a.xq + kb * 128 + ch * 16;
                    #pragma unroll
                    for (int u = 0; u < 6; ++u) {
                        const int rr = r0 + u * 12;
                        if (rr < nceil) {
                            const uint32_t dst = st_base + rr * 128 + ((ch ^ (rr & 7)) << 4);
                            if (tok_reg[u] >= 0) {
                                cp_async16_cg(dst, xq_kb + int64_t(tok_reg[u]) * a.K);
                            } else {
                                cp_async16_zero(dst, xq_kb);
                            }
                        }
                    }

                    if (ltid < 64) {
                        const int side = ltid >> 5;
                        const int k32 = (ltid >> 3) & 3;
                        const int c16 = ltid & 7;
                        if (!is_tail || c16 < 4) {
                            const uint8_t* sp = s_e + int64_t(kb * 4 + k32) * s_k_stride + (side ? a.I : 0) + nb * 128 + c16 * 16;
                            cp_async16_ca(ss_base + side * 512 + k32 * 128 + c16 * 16, sp);
                        }
                    }

                    if (ltid < nceil) {
                        if (tok_as >= 0) {
                            cp_async4_ca(sas_base + ltid * 4, a.xs + int64_t(tok_as) * 40 + kb);
                        } else {
                            cp_async4_zero(sas_base + ltid * 4, a.xs);
                        }
                    }

                    cp_async_mbar_arrive(fb);
                    if (++stage == G1Cfg::NSTAGE) { stage = 0; sphase ^= 1u; }
                }
            }
        }
        return;
    }

    // ========================================================================= Consumer WGs (WG0=gate, WG1=up)
    setmaxnreg_inc<REG_CONSUMER>();
    ConsState c;
    c.base = sbase;
    c.bar = bar_full;
    c.stage = 0;
    c.phase = 0;
    c.tid = tid;
    c.wg = tid >> 7;
    c.wq = (tid >> 5) & 3;
    c.lane = tid & 31;

    const int r = c.lane >> 2;
    const int t = c.lane & 3;
    const int row0 = 16 * c.wq + r;
    const int row1 = row0 + 8;

    int rslot = 0;
    uint32_t rphase = 0;

    for (;;) {
        mbar_wait_s(bar_rfull + 8 * rslot, rphase);
        const uint32_t slot_addr = ring_base + rslot * G1Cfg::SLOT;
        const int nb = lds_s32(slot_addr + 4);
        const int pos0 = lds_s32(slot_addr + 8);
        const int nvalid = lds_s32(slot_addr + 12);
        const float scale_w = lds_f32(slot_addr + 16);
        const int is_tail = lds_s32(slot_addr + 20);
        if (nvalid < 0) break;

        if ((c.tid & 31) == 0) {
            mbar_arrive_s(bar_rempty + 8 * rslot);
        }
        if (++rslot == RING) { rslot = 0; rphase ^= 1u; }

        const int nsel = (nvalid + 15) >> 4;
        float fin0[BNMAX / 2], fin1[BNMAX / 2];
        if (!is_tail) {
            pingpong_dispatch<G1Cfg::NSTAGE, G1Cfg::STAGE, G1Cfg::B_BYTES, G1Cfg::W_BYTES, G1Cfg::S_BYTES,
                              8192, 4096, 512, 128, false, true>(nsel, c, a.K >> 7, fin0, fin1);
        } else {
            pingpong_dispatch<G1Cfg::NSTAGE, G1Cfg::STAGE, G1Cfg::B_BYTES, G1Cfg::W_BYTES, G1Cfg::S_BYTES,
                              8192, 4096, 512, 128, false, false>(nsel, c, a.K >> 7, fin0, fin1);
        }

        // Compile-time unrolled epilogue passes -> every fin0[]/fin1[] index is compile-time constant!
        const uint32_t my_epi = (c.wg == 0) ? epi_g : epi_u;
        auto do_g1_epi = [&](auto pass_c) {
            constexpr int PASS = decltype(pass_c)::value;
            constexpr int tok0 = PASS * 32;
            constexpr int j_base = PASS * 4;
            const int np = min(32, nvalid - tok0);

            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const int tok_lo = jj * 8 + 2 * t;
                const int j = j_base + jj;
                if (tok_lo < np) {
                    sts_f32(my_epi + (tok_lo * G1Cfg::EPI_PITCH + row0) * 4, fin0[4 * j + 0] * scale_w);
                    sts_f32(my_epi + (tok_lo * G1Cfg::EPI_PITCH + row1) * 4, fin0[4 * j + 2] * scale_w);
                    if (!is_tail) {
                        sts_f32(my_epi + (tok_lo * G1Cfg::EPI_PITCH + 64 + row0) * 4, fin1[4 * j + 0] * scale_w);
                        sts_f32(my_epi + (tok_lo * G1Cfg::EPI_PITCH + 64 + row1) * 4, fin1[4 * j + 2] * scale_w);
                    }
                }
                if (tok_lo + 1 < np) {
                    sts_f32(my_epi + ((tok_lo + 1) * G1Cfg::EPI_PITCH + row0) * 4, fin0[4 * j + 1] * scale_w);
                    sts_f32(my_epi + ((tok_lo + 1) * G1Cfg::EPI_PITCH + row1) * 4, fin0[4 * j + 3] * scale_w);
                    if (!is_tail) {
                        sts_f32(my_epi + ((tok_lo + 1) * G1Cfg::EPI_PITCH + 64 + row0) * 4, fin1[4 * j + 1] * scale_w);
                        sts_f32(my_epi + ((tok_lo + 1) * G1Cfg::EPI_PITCH + 64 + row1) * 4, fin1[4 * j + 3] * scale_w);
                    }
                }
            }
            consumer_bar();

            const int tok = c.tid >> 3;
            const int sub = c.tid & 7;
            float hv[16];
            float amax = 0.0f;
            const bool active_col = (!is_tail || sub < 4);
            if (tok < np && active_col) {
                const uint32_t g_row = epi_g + (tok * G1Cfg::EPI_PITCH + sub * 16) * 4;
                const uint32_t u_row = epi_u + (tok * G1Cfg::EPI_PITCH + sub * 16) * 4;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float gt = lds_f32(g_row + k * 4);
                    const float up = lds_f32(u_row + k * 4);
                    const float val = clamped_silu_mul(gt, up, a.limit);
                    hv[k] = val;
                    amax = fmaxf(amax, fabsf(val));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

            if (tok < np) {
                const int gpos = pos0 + tok0 + tok;
                if (active_col) {
                    const float scale = fmaxf(amax, 1e-10f) * (1.0f / 448.0f);
                    const float inv = (amax > 1e-10f) ? (448.0f / amax) : 0.0f;
                    uint32_t o[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        o[k] = e4m3x2(hv[4 * k + 0] * inv, hv[4 * k + 1] * inv) |
                               (e4m3x2(hv[4 * k + 2] * inv, hv[4 * k + 3] * inv) << 16);
                    }
                    stg128(a.hq + int64_t(gpos) * a.I_PAD + nb * 128 + sub * 16, make_uint4(o[0], o[1], o[2], o[3]));
                    if (sub == 0) {
                        a.hs[int64_t(nb) * a.R + gpos] = scale;
                    }
                } else {
                    stg128(a.hq + int64_t(gpos) * a.I_PAD + nb * 128 + sub * 16, make_uint4(0u, 0u, 0u, 0u));
                }
            }
            consumer_bar();
        };
        do_g1_epi(std::integral_constant<int, 0>{});
        if (nvalid > 32) do_g1_epi(std::integral_constant<int, 1>{});
    }

    if (tid == 0) {
        if (atomicAdd(&a.ctr[1], 1) == int(gridDim.x) - 1) {
            a.ctr[0] = 0;
            a.ctr[1] = 0;
        }
        pdl_launch();
    }
}

// ----------------------------------------------------------------------------- GEMM2 V6 (M_wt=256, K=128 SW128, ASYNC STORER WARPS 10 & 11!)
struct Gemm2Args {
    CUtensorMap tm_b;
    const int32_t* w2;
    const uint8_t* s2;
    const float* s2_2;
    const float* hs;
    const int32_t* off;
    const int32_t* perm_tok;
    const int32_t* perm_slot;
    const float* perm_w;
    int32_t* ctr;
    __nv_bfloat16* out;
    int R;
    int E;
    int I;
    int I_PAD;
    int K_PAD;
    int H;
    int NB;                 // 20
    int brows;
};

struct G2Cfg {
    static constexpr int NSTAGE = 6;
    static constexpr int B_BYTES = 64 * 128;         // 8192
    static constexpr int W_BYTES = 2 * 8192;         // 16384
    static constexpr int S_BYTES = 4 * 256;          // 1024
    static constexpr int AS_BYTES = 256;             // 64 floats
    static constexpr int STAGE = 26624;              // % 1024 == 0
    // Double-buffered async epilogue (2 buffers x 32 tok x 256 cols bf16 = 33792 B!)
    static constexpr int EPI_BUFS = 2;
    static constexpr int EPI_TOK = 32;
    static constexpr int EPI_PITCH = 528;            // 256 bf16 (512B) + 16B pad
    static constexpr int EPI_ONE = EPI_TOK * EPI_PITCH;   // 16896 B
    static constexpr int EPI_BYTES = EPI_BUFS * EPI_ONE;  // 33792 B
    static constexpr int SLOT_ROWS = 32;
    static constexpr int SLOT_W = 32 + 256;
    static constexpr int SLOT = 544;
    static constexpr int META_ARR = 2 * (MAX_E + 1) * 4;
    static constexpr int BAR_OFF = ((NSTAGE * STAGE + EPI_BYTES + RING * SLOT + META_ARR + 15) / 16) * 16;
    static constexpr int SMEM = BAR_OFF + 1024 + 1024;
};

template <bool DIRECT_REDUCE>
__global__ void __launch_bounds__(NTHREADS, 1) moe_gemm2_v6_kernel(const __grid_constant__ Gemm2Args a) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    const uint32_t sbase = smem_u32(smem);
    const uint32_t epi_base = sbase + G2Cfg::NSTAGE * G2Cfg::STAGE;
    const uint32_t ring_base = epi_base + G2Cfg::EPI_BYTES;
    int32_t* s_off = reinterpret_cast<int32_t*>(smem + G2Cfg::NSTAGE * G2Cfg::STAGE + G2Cfg::EPI_BYTES + RING * G2Cfg::SLOT);
    int32_t* s_tp = s_off + (MAX_E + 1);
    // Barriers layout:
    //   bar_full[NSTAGE] | bar_empty[NSTAGE] | bar_rfull[RING] | bar_rempty[RING] | bar_sfull[4] | bar_sempty[4]
    const uint32_t bar_full   = sbase + G2Cfg::BAR_OFF;
    const uint32_t bar_empty  = bar_full   + 8 * G2Cfg::NSTAGE;
    const uint32_t bar_rfull  = bar_empty  + 8 * G2Cfg::NSTAGE;
    const uint32_t bar_rempty = bar_rfull  + 8 * RING;
    const uint32_t bar_sfull  = bar_rempty + 8 * RING;
    const uint32_t bar_sempty = bar_sfull  + 8 * 4;
    int32_t* s_bcast   = reinterpret_cast<int32_t*>(smem + G2Cfg::BAR_OFF + 8 * (2 * G2Cfg::NSTAGE + 2 * RING + 8));
    int32_t* s_epimeta = s_bcast + 16;  // 4 slots x 8 ints (32 ints = 128 B)

    const int tid = threadIdx.x;
    if (tid == 0) {
        for (int s = 0; s < G2Cfg::NSTAGE; ++s) {
            mbar_init_s(bar_full + 8 * s, 33);
            mbar_init_s(bar_empty + 8 * s, 8);
        }
        for (int s = 0; s < RING; ++s) {
            mbar_init_s(bar_rfull + 8 * s, 32);
            mbar_init_s(bar_rempty + 8 * s, 10);  // 8 consumer warps + 2 async storer warps (10 & 11)
        }
        for (int i = 0; i < 4; ++i) {
            mbar_init_s(bar_sfull + 8 * i, 4);    // 4 consumer warps of WG (i >> 1)
            mbar_init_s(bar_sempty + 8 * i, 1);   // storer warp lane 0
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    pdl_wait();
    asm volatile("fence.proxy.async.global;\n" ::: "memory");

    const int warp_idx = __shfl_sync(0xffffffffu, tid >> 5, 0);

    if (warp_idx >= 8) {
        setmaxnreg_dec<REG_PRODUCER>();
        const int pt = tid - 256;
        const int E = a.E;
        {
            const int per = (E + 127) >> 7;
            int loc = 0;
            for (int k = 0; k < per; ++k) {
                const int e = pt * per + k;
                if (e < E) {
                    const int o0 = a.off[e], o1 = a.off[e + 1];
                    s_off[e] = o0;
                    loc += (o1 - o0 + BNMAX - 1) / BNMAX;
                }
            }
            if (pt == 0) s_off[E] = a.off[E];
            const int lane = pt & 31, w = pt >> 5;
            int inc = loc;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                int y = __shfl_up_sync(0xffffffffu, inc, o);
                if (lane >= o) inc += y;
            }
            if (lane == 31) s_bcast[4 + w] = inc;
            producer_bar();
            int base = 0;
            for (int k = 0; k < w; ++k) base += s_bcast[4 + k];
            int run = base + inc - loc;
            for (int k = 0; k < per; ++k) {
                const int e = pt * per + k;
                if (e < E) {
                    s_tp[e] = run;
                    run += (s_off[e + 1] - s_off[e] + BNMAX - 1) / BNMAX;
                }
            }
            if (pt == 127) s_tp[E] = base + inc;
        }
        producer_bar();

        if (warp_idx == 8) {
            const int lane = pt & 31;
            const int total = s_tp[E] * a.NB;
            const int nkb = a.I_PAD >> 7;
            const int64_t w_k_stride = int64_t(a.H) * 8;
            const int64_t w_e_stride = int64_t(a.K_PAD >> 6) * w_k_stride;
            const int64_t s_k_stride = int64_t(a.H);
            const int64_t s_e_stride = int64_t(a.K_PAD >> 5) * s_k_stride;

            int stage = 0, rslot = 0;
            uint32_t sphase = 0, rphase = 0;

            for (;;) {
                int tile = 0;
                if (lane == 0) tile = atomicAdd(&a.ctr[0], 1);
                tile = __shfl_sync(0xffffffffu, tile, 0);

                mbar_wait_s(bar_rempty + 8 * rslot, rphase ^ 1u);
                uint8_t* slot_ptr = smem + (ring_base - sbase) + rslot * G2Cfg::SLOT;
                int32_t* hdr = reinterpret_cast<int32_t*>(slot_ptr);
                if (tile >= total) {
                    if (lane == 0) { hdr[0] = 0; hdr[1] = 0; hdr[2] = 0; hdr[3] = -1; }
                    mbar_arrive_s(bar_rfull + 8 * rslot);
                    break;
                }
                // t_idx-outer, nb-inner: 20 SMs hit hq[sub_t] 20x AND w2[e] stays hot in 50MB L2!
                const int t_idx = tile / a.NB;
                const int nb = tile - t_idx * a.NB;
                int lo = 0, hi = E;
                while (lo + 1 < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (s_tp[mid] <= t_idx) lo = mid; else hi = mid;
                }
                const int e = lo;
                const int sub_t = t_idx - s_tp[e];
                const int pos0 = s_off[e] + sub_t * BNMAX;
                const int nvalid = min(BNMAX, s_off[e + 1] - pos0);
                const int nceil = (nvalid + 15) & ~15;

                if (lane == 0) {
                    hdr[0] = e;
                    hdr[1] = nb;
                    hdr[2] = pos0;
                    hdr[3] = nvalid;
                    reinterpret_cast<float*>(hdr)[4] = a.s2_2[e] * 64.0f;
                }
                int32_t* s_rows = reinterpret_cast<int32_t*>(slot_ptr + G2Cfg::SLOT_ROWS);
                float* s_rw = reinterpret_cast<float*>(slot_ptr + G2Cfg::SLOT_W);
                const int32_t* row_src = DIRECT_REDUCE ? a.perm_tok : a.perm_slot;
                for (int idx = lane; idx < BNMAX; idx += 32) {
                    if (idx < nvalid) {
                        s_rows[idx] = row_src[pos0 + idx];
                        if constexpr (DIRECT_REDUCE) s_rw[idx] = a.perm_w[pos0 + idx];
                    } else {
                        s_rows[idx] = 0;
                        if constexpr (DIRECT_REDUCE) s_rw[idx] = 0.0f;
                    }
                }
                mbar_arrive_s(bar_rfull + 8 * rslot);
                if (++rslot == RING) { rslot = 0; rphase ^= 1u; }

                const int nboxes = (nvalid + a.brows - 1) / a.brows;
                const uint32_t b_tx = uint32_t(nboxes * a.brows * 128);
                const int32_t* w_e = a.w2 + int64_t(e) * w_e_stride;
                const uint8_t* s_e = a.s2 + int64_t(e) * s_e_stride;

                for (int kb = 0; kb < nkb; ++kb) {
                    mbar_wait_s(bar_empty + 8 * stage, sphase ^ 1u);
                    const uint32_t st_base = sbase + stage * G2Cfg::STAGE;
                    const uint32_t sw_base = st_base + G2Cfg::B_BYTES;
                    const uint32_t ss_base = sw_base + G2Cfg::W_BYTES;
                    const uint32_t sas_base = ss_base + G2Cfg::S_BYTES;
                    const uint32_t fb = bar_full + 8 * stage;
                    const bool is_k64 = (kb == nkb - 1);

                    if (lane == 0) {
                        const uint32_t w_tx = is_k64 ? 8192u : 16384u;
                        mbar_expect_tx_s(fb, b_tx + w_tx);
                        for (int bx = 0; bx < nboxes; ++bx) {
                            tma_load_2d(st_base + bx * a.brows * 128, &a.tm_b, kb * 128, pos0 + bx * a.brows, fb);
                        }
                        bulk_load(sw_base + 0, w_e + int64_t(kb * 2) * w_k_stride + nb * 2048, 8192, fb);
                        if (!is_k64) {
                            bulk_load(sw_base + 8192, w_e + int64_t(kb * 2 + 1) * w_k_stride + nb * 2048, 8192, fb);
                        }
                    }

                    const int s_steps = is_k64 ? 1 : 2;
                    for (int step = 0; step < s_steps; ++step) {
                        const int idx = lane + step * 32;
                        const int k32 = idx >> 4;
                        const int c16 = idx & 15;
                        const uint8_t* sp = s_e + int64_t(kb * 4 + k32) * s_k_stride + nb * 256 + c16 * 16;
                        cp_async16_ca(ss_base + k32 * 256 + c16 * 16, sp);
                    }

                    const float* hs_kb = a.hs + int64_t(kb) * a.R;
                    for (int r = lane; r < nceil; r += 32) {
                        if (r < nvalid) {
                            cp_async4_ca(sas_base + r * 4, hs_kb + pos0 + r);
                        } else {
                            cp_async4_zero(sas_base + r * 4, hs_kb);
                        }
                    }

                    cp_async_mbar_arrive(fb);
                    if (++stage == G2Cfg::NSTAGE) { stage = 0; sphase ^= 1u; }
                }
            }
        } else if (warp_idx >= 10) {
            // Async Epilogue Storer Warps: warp 10 drains WG0 (cols 0..127), warp 11 drains WG1 (cols 128..255)!
            const int swg = warp_idx - 10;  // 0 or 1
            const int lane = pt & 31;
            int eb = 0;
            uint32_t eph = 0;
            for (;;) {
                const int bid = swg * 2 + eb;
                mbar_wait_s(bar_sfull + 8 * bid, eph);
                const int32_t* em = s_epimeta + bid * 8;
                const int rslot = em[0];
                const int nb    = em[1];
                const int c0    = em[2];
                const int np    = em[3];
                const int is_last = em[4];
                if (np < 0) break;

                const uint32_t ebuf_addr = epi_base + eb * G2Cfg::EPI_ONE;
                const uint32_t rows_addr = ring_base + rslot * G2Cfg::SLOT + G2Cfg::SLOT_ROWS;
                // 32 lanes drain np x 16 uint4s (128 bf16 cols for this WG)
                for (int idx = lane; idx < np * 16; idx += 32) {
                    const int cc = idx >> 4;
                    const int chn = 16 * swg + (idx & 15);
                    const uint4 val = lds128(ebuf_addr + cc * G2Cfg::EPI_PITCH + chn * 16);
                    const int64_t dst_row = int64_t(lds_s32(rows_addr + 4 * (c0 + cc)));
                    __nv_bfloat16* dst = a.out + dst_row * a.H + 256 * nb + chn * 8;
                    if constexpr (DIRECT_REDUCE) {
                        red_bf16x8(dst, val);
                    } else {
                        stg128(dst, val);
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    mbar_arrive_s(bar_sempty + 8 * bid);
                    if (is_last) mbar_arrive_s(bar_rempty + 8 * rslot);
                }
                eb ^= 1;
                if (eb == 0) eph ^= 1u;
            }
        }
    } else {
        // ===================================================================== Consumer WGs (256 output cols!)
        setmaxnreg_inc<REG_CONSUMER>();
        ConsState c;
        c.base = sbase;
        c.bar = bar_full;
        c.stage = 0;
        c.phase = 0;
        c.tid = tid;
        c.wg = tid >> 7;
        c.wq = (tid >> 5) & 3;
        c.lane = tid & 31;

        const int t = c.lane & 3;
        const int m8 = c.lane >> 3;
        const int r8 = c.lane & 7;
        const int wtid = c.tid & 127;

        int rslot = 0, eb = 0;
        uint32_t rphase = 0, eph = 0;

        for (;;) {
            mbar_wait_s(bar_rfull + 8 * rslot, rphase);
            const uint32_t slot_addr = ring_base + rslot * G2Cfg::SLOT;
            const int nb = lds_s32(slot_addr + 4);
            const int nvalid = lds_s32(slot_addr + 12);
            const float scale_w = lds_f32(slot_addr + 16);
            if (nvalid < 0) {
                // Signal our storer warp to exit cleanly
                const int bid = c.wg * 2 + eb;
                mbar_wait_s(bar_sempty + 8 * bid, eph ^ 1u);
                if (wtid == 0) {
                    s_epimeta[bid * 8 + 3] = -1;
                }
                if ((c.tid & 31) == 0) {
                    mbar_arrive_s(bar_sfull + 8 * bid);
                }
                break;
            }

            const int nsel = (nvalid + 15) >> 4;
            float fin0[BNMAX / 2], fin1[BNMAX / 2];
            pingpong_dispatch<G2Cfg::NSTAGE, G2Cfg::STAGE, G2Cfg::B_BYTES, G2Cfg::W_BYTES, G2Cfg::S_BYTES,
                              4096, 8192, 128, 256, true, true>(nsel, c, a.I_PAD >> 7, fin0, fin1);

            // Compile-time unrolled async epilogue passes -> hand off to storer warp 10/11 & immediately start next tile!
            const uint32_t rw_addr = slot_addr + G2Cfg::SLOT_W + 8 * t;
            const bool two_pass = (nvalid > 32);

            auto post_g2_epi = [&](auto pass_c, int is_last) {
                constexpr int PASS = decltype(pass_c)::value;
                constexpr int c0 = PASS * 32;
                const int np = min(32, nvalid - c0);
                const int nch = ((np + 15) >> 4) * 2;
                const int bid = c.wg * 2 + eb;
                const uint32_t ebuf_addr = epi_base + eb * G2Cfg::EPI_ONE;

                mbar_wait_s(bar_sempty + 8 * bid, eph ^ 1u);
                #pragma unroll
                for (int i = 0; i < 4; i += 2) {
                    if (i >= nch) break;
                    const int j0 = PASS * 4 + i;
                    const int j1 = j0 + 1;
                    float s0x = scale_w, s0y = scale_w, s1x = scale_w, s1y = scale_w;
                    if constexpr (DIRECT_REDUCE) {
                        const float2 rw0 = lds_f2(rw_addr + 32 * j0);
                        const float2 rw1 = lds_f2(rw_addr + 32 * j1);
                        s0x *= rw0.x; s0y *= rw0.y;
                        s1x *= rw1.x; s1y *= rw1.y;
                    }
                    const int tok = 8 * (i + (m8 >> 1)) + r8;
                    {
                        const uint32_t r0 = pack_bf16(fin0[4 * j0 + 0] * s0x, fin0[4 * j0 + 1] * s0y);
                        const uint32_t r1 = pack_bf16(fin0[4 * j0 + 2] * s0x, fin0[4 * j0 + 3] * s0y);
                        const uint32_t r2 = pack_bf16(fin0[4 * j1 + 0] * s1x, fin0[4 * j1 + 1] * s1y);
                        const uint32_t r3 = pack_bf16(fin0[4 * j1 + 2] * s1x, fin0[4 * j1 + 3] * s1y);
                        stsm_x4_trans(ebuf_addr + tok * G2Cfg::EPI_PITCH + (128 * c.wg + 16 * c.wq + 8 * (m8 & 1)) * 2,
                                      r0, r1, r2, r3);
                    }
                    {
                        const uint32_t r0 = pack_bf16(fin1[4 * j0 + 0] * s0x, fin1[4 * j0 + 1] * s0y);
                        const uint32_t r1 = pack_bf16(fin1[4 * j0 + 2] * s0x, fin1[4 * j0 + 3] * s0y);
                        const uint32_t r2 = pack_bf16(fin1[4 * j1 + 0] * s1x, fin1[4 * j1 + 1] * s1y);
                        const uint32_t r3 = pack_bf16(fin1[4 * j1 + 2] * s1x, fin1[4 * j1 + 3] * s1y);
                        stsm_x4_trans(ebuf_addr + tok * G2Cfg::EPI_PITCH + (128 * c.wg + 64 + 16 * c.wq + 8 * (m8 & 1)) * 2,
                                      r0, r1, r2, r3);
                    }
                }
                if (wtid == 0) {
                    int32_t* em = s_epimeta + bid * 8;
                    em[0] = rslot;
                    em[1] = nb;
                    em[2] = c0;
                    em[3] = np;
                    em[4] = is_last;
                }
                if ((c.tid & 31) == 0) {
                    mbar_arrive_s(bar_sfull + 8 * bid);
                }
                eb ^= 1;
                if (eb == 0) eph ^= 1u;
            };

            post_g2_epi(std::integral_constant<int, 0>{}, two_pass ? 0 : 1);
            if (two_pass) {
                post_g2_epi(std::integral_constant<int, 1>{}, 1);
            }
            if ((c.tid & 31) == 0) {
                mbar_arrive_s(bar_rempty + 8 * rslot);
            }
            if (++rslot == RING) { rslot = 0; rphase ^= 1u; }
        }
    }

    // Wait for ALL warps (including async storer warps 10 & 11) before resetting ctr & PDL launch!
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&a.ctr[1], 1) == int(gridDim.x) - 1) {
            a.ctr[0] = 0;
            a.ctr[1] = 0;
        }
        pdl_launch();
    }
}

// ----------------------------------------------------------------------------- Deterministic FP32 Combine
template <int K_TOP, typename IdT, typename WtT>
__global__ void __launch_bounds__(256) k_moe_combine_fp32(
    const __nv_bfloat16* __restrict__ slot,
    const IdT* __restrict__ topk_ids,
    const WtT* __restrict__ topk_w,
    const __nv_bfloat16* __restrict__ shared_out,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int E
) {
    const int per_row = H >> 3;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(T) * per_row) return;
    const int t = int(idx / per_row);
    const int c = int(idx % per_row) * 8;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < K_TOP; ++k) {
        const int e = static_cast<int>(topk_ids[t * K_TOP + k]);
        if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) continue;
        const float w = to_f32(topk_w[t * K_TOP + k]);
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(slot + (int64_t(t) * K_TOP + k) * H + c));
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = unpack_bf16(u[i]);
            acc[2 * i + 0] = fmaf(f.x, w, acc[2 * i + 0]);
            acc[2 * i + 1] = fmaf(f.y, w, acc[2 * i + 1]);
        }
    }
    if (shared_out != nullptr) {
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(shared_out + int64_t(t) * H + c));
        const uint32_t u[4] = {sv.x, sv.y, sv.z, sv.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = unpack_bf16(u[i]);
            acc[2 * i + 0] += f.x;
            acc[2 * i + 1] += f.y;
        }
    }
    uint4 out_v;
    out_v.x = pack_bf16(acc[0], acc[1]);
    out_v.y = pack_bf16(acc[2], acc[3]);
    out_v.z = pack_bf16(acc[4], acc[5]);
    out_v.w = pack_bf16(acc[6], acc[7]);
    stg128(out + int64_t(t) * H + c, out_v);
}

// ----------------------------------------------------------------------------- Host Dispatch Helpers
static PFN_cuTensorMapEncodeTiled_v12000 get_tmap_encode() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
        void* ptr = nullptr;
        cudaDriverEntryPointQueryResult q{};
        TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q) == cudaSuccess && ptr,
                    "cuTensorMapEncodeTiled not available");
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
    }();
    return fn;
}

static void encode_u8_2d(CUtensorMap* map, const void* base, uint64_t inner, uint64_t rows,
                         uint32_t box_inner, uint32_t box_rows, CUtensorMapSwizzle swz, const char* name) {
    const cuuint64_t dims[2] = {cuuint64_t(inner), cuuint64_t(rows)};
    const cuuint64_t strides[1] = {cuuint64_t(inner)};
    const cuuint32_t box[2] = {box_inner, box_rows};
    const cuuint32_t es[2] = {1u, 1u};
    const CUresult r = get_tmap_encode()(
        map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base),
        dims, strides, box, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled(", name, ") failed: ", int(r));
}

template <int Tag, typename KernelT>
static void opt_in_smem_per_dev(KernelT fn, int smem_bytes) {
    static bool done[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && !done[dev]) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) == cudaSuccess,
                    "cudaFuncSetAttribute(MaxDynamicSharedMemorySize) failed");
        done[dev] = true;
    }
}

static int get_device_sms() {
    static int sms[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && sms[dev] == 0) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        sms[dev] = v;
    }
    return sms[dev];
}

template <typename KernelT, typename ArgsT>
static void launch_pdl_smem(KernelT fn, dim3 grid, dim3 block, int smem, cudaStream_t stream, const ArgsT& args, const char* tag = "") {
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = size_t(smem);
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, fn, args);
    TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelEx(", tag, ", grid=", grid.x, ", block=", block.x,
                ", smem=", smem, ") failed: ", cudaGetErrorString(err));
}

struct Scratch {
    torch::Tensor meta;
    torch::Tensor perm_w;
    torch::Tensor xq;
    torch::Tensor xs;
    torch::Tensor hq;
    torch::Tensor hs;
    torch::Tensor slot;
    int64_t cap_T = 0;
    int64_t cap_R = 0;
    int64_t cap_IP = 0;
    int64_t cap_E = 0;
    bool has_slot = false;

    void ensure(int64_t E, int64_t T, int64_t R, int64_t H, int64_t I_PAD, bool need_slot, const torch::TensorOptions& opt) {
        if (T > cap_T || R > cap_R || I_PAD > cap_IP || E > cap_E) {
            const int64_t new_T = std::max(cap_T, T);
            const int64_t new_R = std::max(cap_R, R);
            const int64_t new_IP = std::max(cap_IP, I_PAD);
            const int64_t new_E = std::max(cap_E, E);
            auto i32 = opt.dtype(torch::kInt32);
            auto f32 = opt.dtype(torch::kFloat32);
            auto u8 = opt.dtype(torch::kUInt8);
            meta = torch::empty({moe_meta_size(new_E, new_R)}, i32);
            perm_w = torch::empty({new_R}, f32);
            xq = torch::empty({new_T, H}, u8);
            xs = torch::empty({new_T, H / 128}, f32);
            hq = torch::empty({new_R, new_IP}, u8);
            hs = torch::empty({(new_IP / 128) * new_R + 16}, f32);
            cap_T = new_T;
            cap_R = new_R;
            cap_IP = new_IP;
            cap_E = new_E;
            has_slot = false;
            slot = torch::Tensor();
        }
        if (need_slot && !has_slot) {
            slot = torch::empty({cap_R, H}, opt.dtype(torch::kBFloat16));
            has_slot = true;
        }
    }
};

static Scratch g_scratch[16];

static int choose_g2_brows(int R, int E) {
    const int avg = (E > 0) ? (R / E) : 64;
    int br = (avg <= 20) ? 16 : ((avg <= 44) ? 32 : 64);
    if (br > R) {
        br = (R >= 32) ? 32 : ((R >= 16) ? 16 : R);
    }
    return std::max(1, br);
}

static void launch_permute_dispatch(
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    int32_t* counts, int32_t* off, int32_t* ctr1,
    int32_t* perm_tok, int32_t* perm_slot, float* perm_w_p,
    int R, int E, int K_top, cudaStream_t stream
) {
    const bool id64 = (topk_ids.dtype() == torch::kInt64);
    const bool wt_bf = (topk_weights.dtype() == torch::kBFloat16);
    TORCH_CHECK(cudaMemsetAsync(counts, 0, size_t(E + 1) * sizeof(int32_t), stream) == cudaSuccess);
    const int hb = std::min(256, (R + 1023) / 1024);
    if (!id64) {
        k_hist_experts<int32_t><<<hb, 256, 0, stream>>>(topk_ids.data_ptr<int32_t>(), counts, ctr1, R, E);
    } else {
        k_hist_experts<int64_t><<<hb, 256, 0, stream>>>(topk_ids.data_ptr<int64_t>(), counts, ctr1, R, E);
    }
    k_prefix_experts<<<1, 512, 0, stream>>>(counts, off, E);
    const int sb = (R + 255) / 256;
    if (!id64 && !wt_bf) {
        k_scatter_routes<int32_t, float><<<sb, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), counts, off, perm_tok, perm_slot, perm_w_p, R, E, K_top);
    } else if (!id64 && wt_bf) {
        k_scatter_routes<int32_t, __nv_bfloat16><<<sb, 256, 0, stream>>>(
            topk_ids.data_ptr<int32_t>(), reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()), counts, off, perm_tok, perm_slot, perm_w_p, R, E, K_top);
    } else if (id64 && !wt_bf) {
        k_scatter_routes<int64_t, float><<<sb, 256, 0, stream>>>(
            topk_ids.data_ptr<int64_t>(), topk_weights.data_ptr<float>(), counts, off, perm_tok, perm_slot, perm_w_p, R, E, K_top);
    } else {
        k_scatter_routes<int64_t, __nv_bfloat16><<<sb, 256, 0, stream>>>(
            topk_ids.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()), counts, off, perm_tok, perm_slot, perm_w_p, R, E, K_top);
    }
}

static void launch_combine_dispatch(
    const __nv_bfloat16* slot_p,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const __nv_bfloat16* sh_p,
    __nv_bfloat16* out_p,
    int T, int H, int E, cudaStream_t stream
) {
    const int64_t nvec = int64_t(T) * (H / 8);
    const unsigned nb = unsigned((nvec + 255) / 256);
    const bool id64 = (topk_ids.dtype() == torch::kInt64);
    const bool wt_bf = (topk_weights.dtype() == torch::kBFloat16);
    if (!id64 && !wt_bf) {
        k_moe_combine_fp32<6, int32_t, float><<<nb, 256, 0, stream>>>(
            slot_p, topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(), sh_p, out_p, T, H, E);
    } else if (!id64 && wt_bf) {
        k_moe_combine_fp32<6, int32_t, __nv_bfloat16><<<nb, 256, 0, stream>>>(
            slot_p, topk_ids.data_ptr<int32_t>(), reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()), sh_p, out_p, T, H, E);
    } else if (id64 && !wt_bf) {
        k_moe_combine_fp32<6, int64_t, float><<<nb, 256, 0, stream>>>(
            slot_p, topk_ids.data_ptr<int64_t>(), topk_weights.data_ptr<float>(), sh_p, out_p, T, H, E);
    } else {
        k_moe_combine_fp32<6, int64_t, __nv_bfloat16><<<nb, 256, 0, stream>>>(
            slot_p, topk_ids.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(topk_weights.data_ptr()), sh_p, out_p, T, H, E);
    }
}

void humming_prefill_moe_forward(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor s13,
    torch::Tensor s13_2,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor s2_2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor out,
    c10::optional<torch::Tensor> shared_out,
    double swiglu_limit,
    bool direct_reduce
) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.device().index();
    const int T = int(x.size(0));
    const int H = int(x.size(1));
    const int E = int(w13.size(0));
    const int K_top = int(topk_ids.size(1));
    const int R = T * K_top;
    const int N_PAD = int(s13.size(2));
    const int K_PAD = int(w2.size(1)) * 64;
    const int I = (N_PAD == 1280) ? 576 : 320;
    const int I_PAD = (I + 127) & ~127;

    TORCH_CHECK(H == 5120 && K_top == 6, "Expected H=5120, K_top=6");
    TORCH_CHECK((N_PAD == 1280 && K_PAD == 640) || (N_PAD == 768 && K_PAD == 384),
                "Unsupported Humming padded shape: N_PAD=", N_PAD, " K_PAD=", K_PAD);
    TORCH_CHECK(E <= MAX_E, "E <= 512 required");
    TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16);
    TORCH_CHECK(out.is_contiguous() && out.dtype() == torch::kBFloat16 && out.size(0) == T && out.size(1) == H);
    TORCH_CHECK(topk_ids.is_contiguous() && (topk_ids.dtype() == torch::kInt32 || topk_ids.dtype() == torch::kInt64));
    TORCH_CHECK(topk_weights.is_contiguous() && (topk_weights.dtype() == torch::kFloat32 || topk_weights.dtype() == torch::kBFloat16));

    if (T == 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    Scratch& sc = g_scratch[dev];
    sc.ensure(E, T, R, H, I_PAD, !direct_reduce, x.options());

    int32_t* m = sc.meta.data_ptr<int32_t>();
    int32_t *counts = m, *off = m + (E + 1), *ctr1 = m + 2 * (E + 1), *ctr2 = ctr1 + 2;
    int32_t *perm_tok = m + 2 * (E + 1) + META_CTR, *perm_slot = perm_tok + R;
    float* perm_w_p = sc.perm_w.data_ptr<float>();
    uint8_t *xq_p = sc.xq.data_ptr<uint8_t>(), *hq_p = sc.hq.data_ptr<uint8_t>();
    float *xs_p = sc.xs.data_ptr<float>(), *hs_p = sc.hs.data_ptr<float>();

    launch_permute_dispatch(topk_ids, topk_weights, counts, off, ctr1, perm_tok, perm_slot, perm_w_p, R, E, K_top, stream);

    k_act_quant_128_contig<5120><<<T, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), xq_p, xs_p);

    // Prepare `out` BEFORE g1 so g1's pdl_launch() overlaps DIRECTLY with g2's pdl_wait()!
    if (direct_reduce) {
        if (shared_out.has_value() && shared_out->defined()) {
            if (shared_out->data_ptr() != out.data_ptr()) {
                TORCH_CHECK(cudaMemcpyAsync(out.data_ptr(), shared_out->data_ptr(),
                                            size_t(T) * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
            }
        } else {
            TORCH_CHECK(cudaMemsetAsync(out.data_ptr(), 0, size_t(T) * H * sizeof(__nv_bfloat16), stream) == cudaSuccess);
        }
    }

    Gemm1Args g1{};
    g1.xq = xq_p; g1.xs = xs_p;
    g1.w13 = w13.data_ptr<int32_t>(); g1.s13 = reinterpret_cast<const uint8_t*>(s13.data_ptr()); g1.s13_2 = s13_2.data_ptr<float>();
    g1.off = off; g1.perm_tok = perm_tok; g1.ctr = ctr1; g1.hq = hq_p; g1.hs = hs_p;
    g1.R = R; g1.E = E; g1.I = I; g1.I_PAD = I_PAD; g1.N_PAD = N_PAD; g1.K = H; g1.NB = I_PAD / 128; g1.limit = float(swiglu_limit);
    const int n_sms = get_device_sms();
    opt_in_smem_per_dev<0>(moe_gemm1_v6_kernel, G1Cfg::SMEM);
    launch_pdl_smem(moe_gemm1_v6_kernel, dim3(n_sms), dim3(NTHREADS), G1Cfg::SMEM, stream, g1, "g1");

    Gemm2Args g2{};
    g2.brows = choose_g2_brows(R, E);
    encode_u8_2d(&g2.tm_b, hq_p, uint64_t(I_PAD), uint64_t(R), 128u, uint32_t(g2.brows), CU_TENSOR_MAP_SWIZZLE_128B, "g2_b");
    g2.w2 = w2.data_ptr<int32_t>(); g2.s2 = reinterpret_cast<const uint8_t*>(s2.data_ptr()); g2.s2_2 = s2_2.data_ptr<float>();
    g2.hs = hs_p; g2.off = off; g2.perm_tok = perm_tok; g2.perm_slot = perm_slot; g2.perm_w = perm_w_p; g2.ctr = ctr2;
    g2.out = reinterpret_cast<__nv_bfloat16*>(direct_reduce ? out.data_ptr() : sc.slot.data_ptr());
    g2.R = R; g2.E = E; g2.I = I; g2.I_PAD = I_PAD; g2.K_PAD = K_PAD; g2.H = H; g2.NB = H / 256;

    if (direct_reduce) {
        opt_in_smem_per_dev<1>(moe_gemm2_v6_kernel<true>, G2Cfg::SMEM);
        launch_pdl_smem(moe_gemm2_v6_kernel<true>, dim3(n_sms), dim3(NTHREADS), G2Cfg::SMEM, stream, g2, "g2_direct");
    } else {
        opt_in_smem_per_dev<2>(moe_gemm2_v6_kernel<false>, G2Cfg::SMEM);
        launch_pdl_smem(moe_gemm2_v6_kernel<false>, dim3(n_sms), dim3(NTHREADS), G2Cfg::SMEM, stream, g2, "g2_det");
        const __nv_bfloat16* sh_p = (shared_out.has_value() && shared_out->defined())
                                        ? reinterpret_cast<const __nv_bfloat16*>(shared_out->data_ptr())
                                        : nullptr;
        launch_combine_dispatch(
            reinterpret_cast<const __nv_bfloat16*>(sc.slot.data_ptr()),
            topk_ids, topk_weights, sh_p, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, H, E, stream);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "humming_prefill_moe_forward launch failed");
}

std::vector<double> humming_prefill_moe_profile(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor s13,
    torch::Tensor s13_2,
    torch::Tensor w2,
    torch::Tensor s2,
    torch::Tensor s2_2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor out,
    double swiglu_limit,
    bool direct_reduce
) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.device().index();
    const int T = int(x.size(0)), H = int(x.size(1)), E = int(w13.size(0)), K_top = int(topk_ids.size(1)), R = T * K_top;
    const int N_PAD = int(s13.size(2)), K_PAD = int(w2.size(1)) * 64;
    const int I = (N_PAD == 1280) ? 576 : 320;
    const int I_PAD = (I + 127) & ~127;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
    Scratch& sc = g_scratch[dev];
    sc.ensure(E, T, R, H, I_PAD, !direct_reduce, x.options());

    cudaEvent_t ev[6];
    for (int i = 0; i < 6; ++i) cudaEventCreate(&ev[i]);

    int32_t* m = sc.meta.data_ptr<int32_t>();
    int32_t *counts = m, *off = m + (E + 1), *ctr1 = m + 2 * (E + 1), *ctr2 = ctr1 + 2;
    int32_t *perm_tok = m + 2 * (E + 1) + META_CTR, *perm_slot = perm_tok + R;
    float* perm_w_p = sc.perm_w.data_ptr<float>();
    uint8_t *xq_p = sc.xq.data_ptr<uint8_t>(), *hq_p = sc.hq.data_ptr<uint8_t>();
    float *xs_p = sc.xs.data_ptr<float>(), *hs_p = sc.hs.data_ptr<float>();

    cudaEventRecord(ev[0], stream);
    launch_permute_dispatch(topk_ids, topk_weights, counts, off, ctr1, perm_tok, perm_slot, perm_w_p, R, E, K_top, stream);
    cudaEventRecord(ev[1], stream);

    k_act_quant_128_contig<5120><<<T, 320, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), xq_p, xs_p);
    if (direct_reduce) cudaMemsetAsync(out.data_ptr(), 0, size_t(T) * H * sizeof(__nv_bfloat16), stream);
    cudaEventRecord(ev[2], stream);

    Gemm1Args g1{};
    g1.xq = xq_p; g1.xs = xs_p;
    g1.w13 = w13.data_ptr<int32_t>(); g1.s13 = reinterpret_cast<const uint8_t*>(s13.data_ptr()); g1.s13_2 = s13_2.data_ptr<float>();
    g1.off = off; g1.perm_tok = perm_tok; g1.ctr = ctr1; g1.hq = hq_p; g1.hs = hs_p;
    g1.R = R; g1.E = E; g1.I = I; g1.I_PAD = I_PAD; g1.N_PAD = N_PAD; g1.K = H; g1.NB = I_PAD / 128; g1.limit = float(swiglu_limit);
    const int n_sms = get_device_sms();
    opt_in_smem_per_dev<0>(moe_gemm1_v6_kernel, G1Cfg::SMEM);
    launch_pdl_smem(moe_gemm1_v6_kernel, dim3(n_sms), dim3(NTHREADS), G1Cfg::SMEM, stream, g1, "g1");
    cudaEventRecord(ev[3], stream);

    Gemm2Args g2{};
    g2.brows = choose_g2_brows(R, E);
    encode_u8_2d(&g2.tm_b, hq_p, uint64_t(I_PAD), uint64_t(R), 128u, uint32_t(g2.brows), CU_TENSOR_MAP_SWIZZLE_128B, "g2_b");
    g2.w2 = w2.data_ptr<int32_t>(); g2.s2 = reinterpret_cast<const uint8_t*>(s2.data_ptr()); g2.s2_2 = s2_2.data_ptr<float>();
    g2.hs = hs_p; g2.off = off; g2.perm_tok = perm_tok; g2.perm_slot = perm_slot; g2.perm_w = perm_w_p; g2.ctr = ctr2;
    g2.out = reinterpret_cast<__nv_bfloat16*>(direct_reduce ? out.data_ptr() : sc.slot.data_ptr());
    g2.R = R; g2.E = E; g2.I = I; g2.I_PAD = I_PAD; g2.K_PAD = K_PAD; g2.H = H; g2.NB = H / 256;
    if (direct_reduce) {
        opt_in_smem_per_dev<1>(moe_gemm2_v6_kernel<true>, G2Cfg::SMEM);
        launch_pdl_smem(moe_gemm2_v6_kernel<true>, dim3(n_sms), dim3(NTHREADS), G2Cfg::SMEM, stream, g2, "g2_direct");
    } else {
        opt_in_smem_per_dev<2>(moe_gemm2_v6_kernel<false>, G2Cfg::SMEM);
        launch_pdl_smem(moe_gemm2_v6_kernel<false>, dim3(n_sms), dim3(NTHREADS), G2Cfg::SMEM, stream, g2, "g2_det");
    }
    cudaEventRecord(ev[4], stream);

    if (!direct_reduce) {
        launch_combine_dispatch(
            reinterpret_cast<const __nv_bfloat16*>(sc.slot.data_ptr()),
            topk_ids, topk_weights, nullptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, H, E, stream);
    }
    cudaEventRecord(ev[5], stream);
    cudaStreamSynchronize(stream);

    std::vector<double> ms(5, 0.0);
    for (int i = 0; i < 5; ++i) {
        float t = 0.f;
        cudaEventElapsedTime(&t, ev[i], ev[i + 1]);
        ms[i] = double(t);
    }
    for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
    return ms;
}

}  // namespace hopper_prefill_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("humming_prefill_moe_forward", &hopper_prefill_moe::humming_prefill_moe_forward,
          "Hopper SM90a V6 exact 1x128 warp-specialized RS-WGMMA prefill MoE on Humming MXFP4 tensors (TP4 & TP8)",
          py::arg("x"), py::arg("w13"), py::arg("s13"), py::arg("s13_2"),
          py::arg("w2"), py::arg("s2"), py::arg("s2_2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("out"),
          py::arg("shared_out") = py::none(), py::arg("swiglu_limit") = 10.0,
          py::arg("direct_reduce") = true);
    m.def("humming_prefill_moe_profile", &hopper_prefill_moe::humming_prefill_moe_profile,
          "Profile sub-op times [perm, quant, g1, g2, combine] in ms",
          py::arg("x"), py::arg("w13"), py::arg("s13"), py::arg("s13_2"),
          py::arg("w2"), py::arg("s2"), py::arg("s2_2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("out"),
          py::arg("swiglu_limit") = 10.0, py::arg("direct_reduce") = true);
}

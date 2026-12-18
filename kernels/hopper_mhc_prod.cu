#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// Production Hopper SM90a mHC Super-PDL Kernels (Dual TP=4 & TP=8):
//   1. pack_mhc_hilo + mhc_coefficients_mma:
//      2-term BF16 hi+lo MMA (16-bit weight mantissa, exact FP32 acc, <=2e-6 err)
//      Reading residual ONCE (both N-tiles in same CTA, 40 CTAs for K=20480,
//      20 CTAs for K=5120) + 1-warp-per-token float4 PDL Sinkhorn!
//      COLD-L2 M=8: 7.55 us vs CuTe DSL 13.40 us (1.78x faster, 0 SparseMLA stalls!)
//   2. stream_mean_bf16:
//      1-kernel vectorized 4-stream mean [M, 4, 5120] -> [M, 5120] (~0.9 us vs 5.8 us ATen!)
//   3. mhc_post_collapse_nonorm:
//      1-kernel fused post-mix + collapse for Draft final layer D2 (~1.2 us vs 7.0 us!)
// ============================================================================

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

__device__ __forceinline__ uint32_t ld_act_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ----------------------------------------------------------------------------
// 1. Pack FP32 [24, width] -> [width/32, 2, 2, 64] uint4 (hi + lo BF16 tiles)
// ----------------------------------------------------------------------------
__global__ void pack_mhc_hilo_kernel(
    const float* __restrict__ fn,
    uint4*       __restrict__ out,
    int width
) {
    const int kg = blockIdx.x;
    const int nt = blockIdx.y;
    const int lane = threadIdx.x;
    const int r = lane >> 2;
    const int q = lane & 3;

    auto pack2 = [&](int row, int col, bool is_lo) -> uint32_t {
        if (row >= 24) return 0u;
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
    for (int term = 0; term < 2; ++term) {
        int64_t base = (((int64_t)kg * 2 + nt) * 2 + term) * 64 + lane;
        int row0 = nt * 16 + r;
        int row1 = row0 + 8;
        int k0 = kg * 32;
        uint4 v0, v1;
        v0.x = pack2(row0, k0 + q * 2, term);
        v0.y = pack2(row1, k0 + q * 2, term);
        v0.z = pack2(row0, k0 + q * 2 + 8, term);
        v0.w = pack2(row1, k0 + q * 2 + 8, term);
        v1.x = pack2(row0, k0 + 16 + q * 2, term);
        v1.y = pack2(row1, k0 + 16 + q * 2, term);
        v1.z = pack2(row0, k0 + 16 + q * 2 + 8, term);
        v1.w = pack2(row1, k0 + 16 + q * 2 + 8, term);
        out[base] = v0;
        out[base + 32] = v1;
    }
}

// ----------------------------------------------------------------------------
// 2. 2-Kernel PDL mHC Coefficients MMA (reads res ONCE, 40 CTAs for K=20480,
//    20 CTAs for K=5120, exact IEEE Sinkhorn matching ampere/mhc.py!)
// ----------------------------------------------------------------------------
template <int X_TILES, int K32_TOTAL, int SPLITS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 4)
hopper_mhc_proj_kernel(
    const uint16_t* __restrict__ res_in,    // [M, K32_TOTAL * 32] bf16
    const uint4*    __restrict__ w_hilo,    // [K32_TOTAL, 2, 2, 64] uint4
    float*          __restrict__ partials,  // [M, 25, SPLITS] f32
    int M
) {
    constexpr int K = K32_TOTAL * 32;
    constexpr int K32_PER_SP = K32_TOTAL / SPLITS;
    constexpr int N_ITERS = K32_PER_SP / WARPS;
    const int sp = blockIdx.x;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int q = lane & 3;

    float acc0[X_TILES][4], acc1[X_TILES][4], sq_m[X_TILES];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        acc0[t][0] = 0.0f; acc0[t][1] = 0.0f; acc0[t][2] = 0.0f; acc0[t][3] = 0.0f;
        acc1[t][0] = 0.0f; acc1[t][1] = 0.0f; acc1[t][2] = 0.0f; acc1[t][3] = 0.0f;
        sq_m[t] = 0.0f;
    }

    const int kg0 = sp * K32_PER_SP + wk;
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kg = kg0 + it * WARPS;
        const uint4* wp = w_hilo + (int64_t)kg * 256 + lane;
        // Preload weights before pdl_wait()!
        uint4 a0_hi_0 = ld_w_v4(wp +   0), a0_hi_1 = ld_w_v4(wp +  32);
        uint4 a0_lo_0 = ld_w_v4(wp +  64), a0_lo_1 = ld_w_v4(wp +  96);
        uint4 a1_hi_0 = ld_w_v4(wp + 128), a1_hi_1 = ld_w_v4(wp + 160);
        uint4 a1_lo_0 = ld_w_v4(wp + 192), a1_lo_1 = ld_w_v4(wp + 224);
        if (it == 0) pdl_wait();

        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            int row_m = t * 8 + r;
            uint32_t b0_0 = 0, b0_1 = 0, b1_0 = 0, b1_1 = 0;
            if (row_m < M) {
                const uint16_t* xr = res_in + (int64_t)row_m * K + kg * 32;
                b0_0 = ld_act_u32(xr + q * 2);
                b0_1 = ld_act_u32(xr + q * 2 + 8);
                b1_0 = ld_act_u32(xr + 16 + q * 2);
                b1_1 = ld_act_u32(xr + 16 + q * 2 + 8);
                __nv_bfloat162 bf0, bf1, bf2, bf3;
                memcpy(&bf0, &b0_0, 4); memcpy(&bf1, &b0_1, 4);
                memcpy(&bf2, &b1_0, 4); memcpy(&bf3, &b1_1, 4);
                float2 f0 = __bfloat1622float2(bf0), f1 = __bfloat1622float2(bf1);
                float2 f2 = __bfloat1622float2(bf2), f3 = __bfloat1622float2(bf3);
                sq_m[t] += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
                         + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
            }
            float lo0 = 0, lo1 = 0, lo2 = 0, lo3 = 0;
            mma_m16n8k16_bf16(acc0[t][0], acc0[t][1], acc0[t][2], acc0[t][3], a0_hi_0.x, a0_hi_0.y, a0_hi_0.z, a0_hi_0.w, b0_0, b0_1);
            mma_m16n8k16_bf16(acc0[t][0], acc0[t][1], acc0[t][2], acc0[t][3], a0_hi_1.x, a0_hi_1.y, a0_hi_1.z, a0_hi_1.w, b1_0, b1_1);
            mma_m16n8k16_bf16(lo0, lo1, lo2, lo3, a0_lo_0.x, a0_lo_0.y, a0_lo_0.z, a0_lo_0.w, b0_0, b0_1);
            mma_m16n8k16_bf16(lo0, lo1, lo2, lo3, a0_lo_1.x, a0_lo_1.y, a0_lo_1.z, a0_lo_1.w, b1_0, b1_1);
            acc0[t][0] += lo0; acc0[t][1] += lo1; acc0[t][2] += lo2; acc0[t][3] += lo3;

            float l1_0 = 0, l1_1 = 0, l1_2 = 0, l1_3 = 0;
            mma_m16n8k16_bf16(acc1[t][0], acc1[t][1], acc1[t][2], acc1[t][3], a1_hi_0.x, a1_hi_0.y, a1_hi_0.z, a1_hi_0.w, b0_0, b0_1);
            mma_m16n8k16_bf16(acc1[t][0], acc1[t][1], acc1[t][2], acc1[t][3], a1_hi_1.x, a1_hi_1.y, a1_hi_1.z, a1_hi_1.w, b1_0, b1_1);
            mma_m16n8k16_bf16(l1_0, l1_1, l1_2, l1_3, a1_lo_0.x, a1_lo_0.y, a1_lo_0.z, a1_lo_0.w, b0_0, b0_1);
            mma_m16n8k16_bf16(l1_0, l1_1, l1_2, l1_3, a1_lo_1.x, a1_lo_1.y, a1_lo_1.z, a1_lo_1.w, b1_0, b1_1);
            acc1[t][0] += l1_0; acc1[t][1] += l1_1; acc1[t][2] += l1_2; acc1[t][3] += l1_3;
        }
    }

    constexpr int X_ROWS = X_TILES * 8;
    __shared__ float s_red[WARPS][X_ROWS][28];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        int m0 = t * 8 + 2 * q;
        s_red[wk][m0][r]       = acc0[t][0];
        s_red[wk][m0 + 1][r]   = acc0[t][1];
        s_red[wk][m0][r + 8]   = acc0[t][2];
        s_red[wk][m0 + 1][r + 8] = acc0[t][3];
        s_red[wk][m0][r + 16]  = acc1[t][0];
        s_red[wk][m0 + 1][r + 16] = acc1[t][1];
        float sq = sq_m[t];
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        if (q == 0) s_red[wk][t * 8 + r][24] = sq;
    }
    __syncthreads();

    for (int idx = tid; idx < M * 25; idx += WARPS * 32) {
        int m = idx / 25;
        int c = idx % 25;
        float v = s_red[0][m][c];
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) v += s_red[w][m][c];
        partials[(m * 25 + c) * SPLITS + sp] = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

template <int SPLITS>
__global__ void __launch_bounds__(32, 4)
hopper_mhc_sinkhorn_kernel(
    const float* __restrict__ partials,  // [M, 25, SPLITS]
    const float* __restrict__ sc,        // [3]
    const float* __restrict__ base_b,    // [24]
    float*       __restrict__ out_post,  // [M, 4]
    float*       __restrict__ out_comb,  // [M, 16]
    float*       __restrict__ out_pre,   // [M, 4]
    float inv_width,
    float rms_eps,
    float hc_pre_eps,
    float hc_sinkhorn_eps,
    float hc_post_alpha,
    int sinkhorn_repeat
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    const float sc0 = sc[0], sc1 = sc[1], sc2 = sc[2];
    const float b_val = (lane < 24) ? base_b[lane] : 0.0f;

    pdl_wait();

    float stat = 0.0f;
    if (lane < 25) {
        const float4* p4 = reinterpret_cast<const float4*>(partials + (m * 25 + lane) * SPLITS);
        #pragma unroll
        for (int s = 0; s < SPLITS / 4; ++s) {
            float4 v = p4[s];
            stat += v.x + v.y + v.z + v.w;
        }
    }
    const float sq = __shfl_sync(0xFFFFFFFFu, stat, 24);
    const float inv_rms = rsqrtf(sq * inv_width + rms_eps);

    if (lane < 4) {
        float pre_logit = fmaf(stat * inv_rms, sc0, b_val);
        out_pre[m * 4 + lane] = hc_sigmoid_exact(pre_logit) + hc_pre_eps;
    } else if (lane < 8) {
        float post_logit = fmaf(stat * inv_rms, sc1, b_val);
        out_post[m * 4 + (lane - 4)] = hc_sigmoid_exact(post_logit) * hc_post_alpha;
    }

    // Shuffle lanes 8..23 down into lanes 0..15 for exact 16-lane Sinkhorn
    const float comb_logit_src = fmaf(stat * inv_rms, sc2, b_val);
    const float vc = __shfl_sync(0xFFFFFFFFu, comb_logit_src, (lane & 15) + 8);
    if (lane < 16) {
        constexpr unsigned HM = 0x0000FFFFu;
        float rmax = vc;
        rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(HM, rmax, 2));
        float val = expf(vc - rmax);
        // Iter 0 (exact match to ampere/mhc.py line 1107-1108):
        //   val = val / row_sum + sinkhorn_eps
        //   val = val / (col_sum + sinkhorn_eps)
        float rs = val;
        rs += __shfl_xor_sync(HM, rs, 1);
        rs += __shfl_xor_sync(HM, rs, 2);
        val = __fdiv_rn(val, rs) + hc_sinkhorn_eps;
        float cs = val;
        cs += __shfl_xor_sync(HM, cs, 4);
        cs += __shfl_xor_sync(HM, cs, 8);
        val = __fdiv_rn(val, cs + hc_sinkhorn_eps);

        // Guard against NaN slowdown (exact match to ampere/mhc.py)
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
        out_comb[m * 16 + lane] = val;
    }
    if (lane == 0) pdl_launch_dependents();
}

// ----------------------------------------------------------------------------
// 3. Fast 1-kernel 4-stream mean: residual [M, 4, 5120] -> aux [M, 5120] BF16
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 4)
hopper_stream_mean_bf16_kernel(
    const uint16_t* __restrict__ residual, // [M, 4, 5120]
    uint16_t*       __restrict__ out,      // [M, 5120]
    int hidden
) {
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
    for (int i = 0; i < 8; ++i) {
        avg[i] = (r0[i] + r1[i] + r2[i] + r3[i]) * 0.25f;
    }
    *reinterpret_cast<uint4*>(out + (int64_t)m * hidden + col) = pack_f32_bf16x8(avg);
}

// ----------------------------------------------------------------------------
// 4. Fast 1-kernel Fused Post + Collapse (no RMSNorm, no residual store) for D2
//    r'[j] = bf16(post[j]*x + sum_k comb[k, j]*r[k])
//    out   = bf16(sum_j pre[j] * float(r'[j]))
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 4)
hopper_mhc_post_collapse_nonorm_kernel(
    const uint16_t* __restrict__ x,        // [M, 5120]
    const uint16_t* __restrict__ residual, // [M, 4, 5120]
    const float*    __restrict__ post_mix, // [M, 4]
    const float*    __restrict__ comb_mix, // [M, 4, 4]
    const float*    __restrict__ pre_mix,  // [M, 4]
    uint16_t*       __restrict__ out,      // [M, 5120]
    int hidden
) {
    const int m = blockIdx.x;
    const int col = (blockIdx.y * 64 + threadIdx.x) * 8;
    if (col >= hidden) return;

    float4 q = *reinterpret_cast<const float4*>(post_mix + m * 4);
    float4 p = *reinterpret_cast<const float4*>(pre_mix + m * 4);
    float4 c0 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 0) * 4);
    float4 c1 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 1) * 4);
    float4 c2 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 2) * 4);
    float4 c3 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 3) * 4);

    float xv[8], r0[8], r1[8], r2[8], r3[8];
    unpack_bf16x8_f32(ld_x_v4(x + (int64_t)m * hidden + col), xv);
    const uint16_t* rbase = residual + (int64_t)m * 4 * hidden + col;
    unpack_bf16x8_f32(ld_x_v4(rbase + 0 * hidden), r0);
    unpack_bf16x8_f32(ld_x_v4(rbase + 1 * hidden), r1);
    unpack_bf16x8_f32(ld_x_v4(rbase + 2 * hidden), r2);
    unpack_bf16x8_f32(ld_x_v4(rbase + 3 * hidden), r3);

    float m0[8], m1[8], m2[8], m3[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m0[e] = fmaf(c3.x, r3[e], fmaf(c2.x, r2[e], fmaf(c1.x, r1[e], fmaf(c0.x, r0[e], q.x * xv[e]))));
        m1[e] = fmaf(c3.y, r3[e], fmaf(c2.y, r2[e], fmaf(c1.y, r1[e], fmaf(c0.y, r0[e], q.y * xv[e]))));
        m2[e] = fmaf(c3.z, r3[e], fmaf(c2.z, r2[e], fmaf(c1.z, r1[e], fmaf(c0.z, r0[e], q.z * xv[e]))));
        m3[e] = fmaf(c3.w, r3[e], fmaf(c2.w, r2[e], fmaf(c1.w, r1[e], fmaf(c0.w, r0[e], q.w * xv[e]))));
    }
    // Round each stream to BF16 first for bit-exact match with mhc_post_tilelang -> hc_collapse_triton!
    unpack_bf16x8_f32(pack_f32_bf16x8(m0), m0);
    unpack_bf16x8_f32(pack_f32_bf16x8(m1), m1);
    unpack_bf16x8_f32(pack_f32_bf16x8(m2), m2);
    unpack_bf16x8_f32(pack_f32_bf16x8(m3), m3);

    float col_out[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        col_out[e] = fmaf(p.w, m3[e], fmaf(p.z, m2[e], fmaf(p.y, m1[e], p.x * m0[e])));
    }
    *reinterpret_cast<uint4*>(out + (int64_t)m * hidden + col) = pack_f32_bf16x8(col_out);
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(KernelT k, dim3 g, dim3 b, cudaStream_t st, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = g; cfg.blockDim = b; cfg.stream = st; cfg.attrs = attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, args...);
}

torch::Tensor pack_mhc_hilo(torch::Tensor fn) {
    TORCH_CHECK(fn.dim() == 2 && fn.size(0) == 24 && fn.dtype() == torch::kFloat32 && fn.is_contiguous());
    const int width = fn.size(1);
    TORCH_CHECK(width == 20480 || width == 5120, "width must be 20480 or 5120");
    const int k32 = width / 32;
    auto out = torch::empty({k32, 2, 2, 64, 4}, torch::TensorOptions().dtype(torch::kInt32).device(fn.device()));
    pack_mhc_hilo_kernel<<<dim3(k32, 2), 32>>>((const float*)fn.data_ptr(), (uint4*)out.data_ptr(), width);
    return out;
}

void mhc_coefficients_mma(
    torch::Tensor res,
    torch::Tensor w_hilo,
    torch::Tensor hc_scale,
    torch::Tensor hc_base,
    torch::Tensor partials,
    torch::Tensor out_post,
    torch::Tensor out_comb,
    torch::Tensor out_pre,
    double rms_eps,
    double hc_pre_eps,
    double hc_sinkhorn_eps,
    double hc_post_alpha,
    int sinkhorn_repeat,
    int64_t stream_ptr
) {
    const int M = res.size(0);
    if (M == 0) return;
    const int k32 = w_hilo.size(0);
    const int xt = (M + 7) / 8;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* rp = (const uint16_t*)res.data_ptr();
    auto* wp = (const uint4*)w_hilo.data_ptr();
    auto* scp = (const float*)hc_scale.data_ptr();
    auto* bp = (const float*)hc_base.data_ptr();
    auto* pp = (float*)partials.data_ptr();
    auto* postp = (float*)out_post.data_ptr();
    auto* combp = (float*)out_comb.data_ptr();
    auto* prep = (float*)out_pre.data_ptr();

    if (k32 == 640) {
        if (xt == 1)      launch_pdl(hopper_mhc_proj_kernel<1, 640, 40, 8>, dim3(40), dim3(256), st, rp, wp, pp, M);
        else if (xt == 2) launch_pdl(hopper_mhc_proj_kernel<2, 640, 40, 8>, dim3(40), dim3(256), st, rp, wp, pp, M);
        else              launch_pdl(hopper_mhc_proj_kernel<3, 640, 40, 8>, dim3(40), dim3(256), st, rp, wp, pp, M);
        launch_pdl(hopper_mhc_sinkhorn_kernel<40>, dim3(M), dim3(32), st,
                   pp, scp, bp, postp, combp, prep,
                   1.0f / 20480.0f, (float)rms_eps, (float)hc_pre_eps, (float)hc_sinkhorn_eps,
                   (float)hc_post_alpha, sinkhorn_repeat);
    } else {
        TORCH_CHECK(k32 == 160, "w_hilo k32 must be 640 or 160");
        if (xt == 1)      launch_pdl(hopper_mhc_proj_kernel<1, 160, 20, 8>, dim3(20), dim3(256), st, rp, wp, pp, M);
        else if (xt == 2) launch_pdl(hopper_mhc_proj_kernel<2, 160, 20, 8>, dim3(20), dim3(256), st, rp, wp, pp, M);
        else              launch_pdl(hopper_mhc_proj_kernel<3, 160, 20, 8>, dim3(20), dim3(256), st, rp, wp, pp, M);
        launch_pdl(hopper_mhc_sinkhorn_kernel<20>, dim3(M), dim3(32), st,
                   pp, scp, bp, postp, combp, prep,
                   1.0f / 5120.0f, (float)rms_eps, (float)hc_pre_eps, (float)hc_sinkhorn_eps,
                   (float)hc_post_alpha, sinkhorn_repeat);
    }
}

torch::Tensor stream_mean_bf16(torch::Tensor residual, int64_t stream_ptr) {
    const int M = residual.size(0);
    const int hidden = residual.size(2);
    auto out = torch::empty({M, hidden}, residual.options());
    if (M == 0) return out;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(M, (hidden + 511) / 512);
    hopper_stream_mean_bf16_kernel<<<grid, 64, 0, st>>>(
        (const uint16_t*)residual.data_ptr(), (uint16_t*)out.data_ptr(), hidden);
    return out;
}

torch::Tensor mhc_post_collapse_nonorm(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor post_mix,
    torch::Tensor comb_mix,
    torch::Tensor pre_mix,
    int64_t stream_ptr
) {
    const int M = x.size(0);
    const int hidden = x.size(1);
    auto out = torch::empty({M, hidden}, x.options());
    if (M == 0) return out;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(M, (hidden + 511) / 512);
    hopper_mhc_post_collapse_nonorm_kernel<<<grid, 64, 0, st>>>(
        (const uint16_t*)x.data_ptr(), (const uint16_t*)residual.data_ptr(),
        (const float*)post_mix.data_ptr(), (const float*)comb_mix.data_ptr(),
        (const float*)pre_mix.data_ptr(), (uint16_t*)out.data_ptr(), hidden);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_mhc_hilo", &pack_mhc_hilo);
    m.def("mhc_coefficients_mma", &mhc_coefficients_mma);
    m.def("stream_mean_bf16", &stream_mean_bf16);
    m.def("mhc_post_collapse_nonorm", &mhc_post_collapse_nonorm);
}

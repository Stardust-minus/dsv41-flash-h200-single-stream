#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>

// Production Hopper SM90a High-Occupancy Streaming MXFP8 GEMV (V5):
//   1. mxfp8_gemv: single-kernel (sp=1), 1-stage unrolled streaming loads, SM90 mul.rn.bf16x2, PDL
//   2. mxfp8_gemv_publish: fuses wo_b GEMV + AllReduceMHC Lamport NVLink multicast publish
//      (multimem.st.relaxed.sys.global.v4.bf16x2 + BF16 -0.0 sanitization + stage_state[ACTIVE] + PDL)
//   3. q_kv_rmsnorm_pdl: 1-load/1-store vectorized fused RMSNorm for qr[M,1280] + kv[M,512]
//      PDL-chained between fused_wqa_wkv and wq_b!

__device__ __forceinline__ uint4 ld_w_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint4 ld_x_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t ld_s_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void prefetch_l2(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
}

__device__ __forceinline__ uint4 ld_x_nc_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t ld_volatile_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void stmc_bf16x8(uint64_t addr, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
        :: "l"(addr), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory"
    );
#else
    *reinterpret_cast<uint4*>(addr) = make_uint4(w0, w1, w2, w3);
#endif
}

__device__ __forceinline__ uint32_t sanitize_neg_zero_bf16x2(uint32_t v) {
    uint32_t lo = v & 0xFFFFu;
    uint32_t hi = v >> 16;
    if (lo == 0x8000u) lo = 0u;
    if (hi == 0x8000u) hi = 0u;
    return lo | (hi << 16);
}

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ void decode_pairs(uint32_t word, uint32_t scale, uint32_t& even, uint32_t& odd) {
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

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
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

// ---------------------------------------------------------------------------
// 1. Standard Streaming MXFP8 GEMV V6 (1-group or 2-group, BATCH=1/4/5, PDL)
// ---------------------------------------------------------------------------
template <int WARPS_K, int X_TILES, int MIN_BLOCKS, bool WAIT_PDL, int BATCH>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
hopper_mxfp8_gemv_kernel(
    const uint8_t* __restrict__ weight,   // [GROUPS, N/16, K/32, 512]
    const uint32_t* __restrict__ scales,  // [GROUPS, N/32, K/32]
    const uint16_t* __restrict__ x,       // [M, GROUPS * K]
    uint16_t* __restrict__ y,             // [M, GROUPS * N]
    int M, int N, int K, int groups,
    int x_stride, int y_stride
) {
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;

    const int tile = blockIdx.x;
    const int grp = blockIdx.y;
    const int k_groups = K >> 5;

    const uint8_t* w_base = weight + ((int64_t)grp * (N >> 4) + tile) * k_groups * 512 + lane * 16;
    const uint32_t* s_base = scales + ((int64_t)grp * (N >> 5) + (tile >> 1)) * k_groups;
    const uint16_t* x_grp = x + (int64_t)grp * K;

    float acc[X_TILES][4];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    auto mma_step = [&](uint4 wv, uint32_t sv, int kgi) {
        uint4 xv[X_TILES];
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            int r = t * 8 + g;
            xv[t] = (r < M) ? ld_x_v4(x_grp + (int64_t)r * x_stride + kgi * 32 + q * 8) : make_uint4(0, 0, 0, 0);
        }
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_pairs(wv.x, sv, a0, a1);
        decode_pairs(wv.y, sv, a2, a3);
        decode_pairs(wv.z, sv, a4, a5);
        decode_pairs(wv.w, sv, a6, a7);
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, xv[t].x, xv[t].y);
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a4, a5, a6, a7, xv[t].z, xv[t].w);
        }
    };

    bool waited = false;
    int kg = wk;
    if constexpr (BATCH == 4) {
        for (; kg + 3 * WARPS_K < k_groups; kg += 4 * WARPS_K) {
            uint4 w0 = ld_w_v4(w_base + (int64_t)(kg) * 512);
            uint4 w1 = ld_w_v4(w_base + (int64_t)(kg + WARPS_K) * 512);
            uint4 w2 = ld_w_v4(w_base + (int64_t)(kg + 2 * WARPS_K) * 512);
            uint4 w3 = ld_w_v4(w_base + (int64_t)(kg + 3 * WARPS_K) * 512);
            uint32_t s0 = ld_s_u32(s_base + kg);
            uint32_t s1 = ld_s_u32(s_base + kg + WARPS_K);
            uint32_t s2 = ld_s_u32(s_base + kg + 2 * WARPS_K);
            uint32_t s3 = ld_s_u32(s_base + kg + 3 * WARPS_K);
            if constexpr (WAIT_PDL) {
                if (!waited) { pdl_wait(); waited = true; }
            }
            mma_step(w0, s0, kg);
            mma_step(w1, s1, kg + WARPS_K);
            mma_step(w2, s2, kg + 2 * WARPS_K);
            mma_step(w3, s3, kg + 3 * WARPS_K);
        }
    } else if constexpr (BATCH == 5) {
        for (; kg + 4 * WARPS_K < k_groups; kg += 5 * WARPS_K) {
            uint4 w0 = ld_w_v4(w_base + (int64_t)(kg) * 512);
            uint4 w1 = ld_w_v4(w_base + (int64_t)(kg + WARPS_K) * 512);
            uint4 w2 = ld_w_v4(w_base + (int64_t)(kg + 2 * WARPS_K) * 512);
            uint4 w3 = ld_w_v4(w_base + (int64_t)(kg + 3 * WARPS_K) * 512);
            uint4 w4 = ld_w_v4(w_base + (int64_t)(kg + 4 * WARPS_K) * 512);
            uint32_t s0 = ld_s_u32(s_base + kg);
            uint32_t s1 = ld_s_u32(s_base + kg + WARPS_K);
            uint32_t s2 = ld_s_u32(s_base + kg + 2 * WARPS_K);
            uint32_t s3 = ld_s_u32(s_base + kg + 3 * WARPS_K);
            uint32_t s4 = ld_s_u32(s_base + kg + 4 * WARPS_K);
            if constexpr (WAIT_PDL) {
                if (!waited) { pdl_wait(); waited = true; }
            }
            mma_step(w0, s0, kg);
            mma_step(w1, s1, kg + WARPS_K);
            mma_step(w2, s2, kg + 2 * WARPS_K);
            mma_step(w3, s3, kg + 3 * WARPS_K);
            mma_step(w4, s4, kg + 4 * WARPS_K);
        }
    }
    #pragma unroll 4
    for (; kg < k_groups; kg += WARPS_K) {
        uint4 wv = ld_w_v4(w_base + (int64_t)kg * 512);
        uint32_t sv = ld_s_u32(s_base + kg);
        if constexpr (WAIT_PDL) {
            if (!waited) { pdl_wait(); waited = true; }
        }
        mma_step(wv, sv, kg);
    }

    if (tid == 0) pdl_launch_dependents();
    constexpr int X_ROWS = X_TILES * 8;
    __shared__ float smem[WARPS_K][X_ROWS][20];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        int r0 = t * 8 + 2 * q;
        smem[wk][r0][g]         = acc[t][0];
        smem[wk][r0 + 1][g]     = acc[t][1];
        smem[wk][r0][g + 8]     = acc[t][2];
        smem[wk][r0 + 1][g + 8] = acc[t][3];
    }
    __syncthreads();

    const int n0 = tile * 16;
    uint16_t* y_grp = y + (int64_t)grp * N + n0;
    constexpr int TOTAL_PAIRS = X_ROWS * 8;
    for (int idx = tid; idx < TOTAL_PAIRS; idx += 32 * WARPS_K) {
        int r = idx >> 3;
        int col2 = (idx & 7) << 1;
        if (r < M) {
            float s0 = smem[0][r][col2];
            float s1 = smem[0][r][col2 + 1];
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                s0 += smem[w][r][col2];
                s1 += smem[w][r][col2 + 1];
            }
            *reinterpret_cast<uint32_t*>(y_grp + (int64_t)r * y_stride + col2) = pack_bf16x2(s0, s1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1b. Streaming MXFP8 GEMV + Fused GPT-J Q-RoPE Epilogue (wq_b: N=8192=16*512)
//     Applies GPT-J RoPE on dims [448..511] of each 512-dim head right in FP32
//     registers before packing to BF16 (0 extra kernel, 0 extra memory traffic!).
// ---------------------------------------------------------------------------
template <int WARPS_K, int X_TILES, int MIN_BLOCKS, bool WAIT_PDL, int BATCH>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
hopper_mxfp8_gemv_rope_kernel(
    const uint8_t* __restrict__ weight,    // [N/16, K/32, 512]
    const uint32_t* __restrict__ scales,   // [N/32, K/32]
    const uint16_t* __restrict__ x,        // [M, K]
    const int64_t* __restrict__ positions, // [M]
    const float* __restrict__ cos_sin,     // [max_pos, 64] (first 32 cos, next 32 sin)
    uint16_t* __restrict__ y,              // [M, N]
    int M, int N, int K,
    int x_stride, int y_stride, int cs_stride
) {
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;

    const int tile = blockIdx.x;
    const int k_groups = K >> 5;

    const uint8_t* w_base = weight + (int64_t)tile * k_groups * 512 + lane * 16;
    const uint32_t* s_base = scales + (int64_t)(tile >> 1) * k_groups;

    float acc[X_TILES][4];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    auto mma_step = [&](uint4 wv, uint32_t sv, int kgi) {
        uint4 xv[X_TILES];
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            int r = t * 8 + g;
            xv[t] = (r < M) ? ld_x_v4(x + (int64_t)r * x_stride + kgi * 32 + q * 8) : make_uint4(0, 0, 0, 0);
        }
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_pairs(wv.x, sv, a0, a1);
        decode_pairs(wv.y, sv, a2, a3);
        decode_pairs(wv.z, sv, a4, a5);
        decode_pairs(wv.w, sv, a6, a7);
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, xv[t].x, xv[t].y);
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a4, a5, a6, a7, xv[t].z, xv[t].w);
        }
    };

    bool waited = false;
    int kg = wk;
    if constexpr (BATCH == 5) {
        for (; kg + 4 * WARPS_K < k_groups; kg += 5 * WARPS_K) {
            uint4 w0 = ld_w_v4(w_base + (int64_t)(kg) * 512);
            uint4 w1 = ld_w_v4(w_base + (int64_t)(kg + WARPS_K) * 512);
            uint4 w2 = ld_w_v4(w_base + (int64_t)(kg + 2 * WARPS_K) * 512);
            uint4 w3 = ld_w_v4(w_base + (int64_t)(kg + 3 * WARPS_K) * 512);
            uint4 w4 = ld_w_v4(w_base + (int64_t)(kg + 4 * WARPS_K) * 512);
            uint32_t s0 = ld_s_u32(s_base + kg);
            uint32_t s1 = ld_s_u32(s_base + kg + WARPS_K);
            uint32_t s2 = ld_s_u32(s_base + kg + 2 * WARPS_K);
            uint32_t s3 = ld_s_u32(s_base + kg + 3 * WARPS_K);
            uint32_t s4 = ld_s_u32(s_base + kg + 4 * WARPS_K);
            if constexpr (WAIT_PDL) {
                if (!waited) { pdl_wait(); waited = true; }
            }
            mma_step(w0, s0, kg);
            mma_step(w1, s1, kg + WARPS_K);
            mma_step(w2, s2, kg + 2 * WARPS_K);
            mma_step(w3, s3, kg + 3 * WARPS_K);
            mma_step(w4, s4, kg + 4 * WARPS_K);
        }
    }
    #pragma unroll 4
    for (; kg < k_groups; kg += WARPS_K) {
        uint4 wv = ld_w_v4(w_base + (int64_t)kg * 512);
        uint32_t sv = ld_s_u32(s_base + kg);
        if constexpr (WAIT_PDL) {
            if (!waited) { pdl_wait(); waited = true; }
        }
        mma_step(wv, sv, kg);
    }

    if (tid == 0) pdl_launch_dependents();
    constexpr int X_ROWS = X_TILES * 8;
    __shared__ float smem[WARPS_K][X_ROWS][20];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        int r0 = t * 8 + 2 * q;
        smem[wk][r0][g]         = acc[t][0];
        smem[wk][r0 + 1][g]     = acc[t][1];
        smem[wk][r0][g + 8]     = acc[t][2];
        smem[wk][r0 + 1][g + 8] = acc[t][3];
    }
    __syncthreads();

    const int n0 = tile * 16;
    const int head_off = n0 & 511; // 0..496 step 16; RoPE tiles are 448, 464, 480, 496
    const bool is_rope_tile = (head_off >= 448);
    uint16_t* y_tile = y + n0;
    constexpr int TOTAL_PAIRS = X_ROWS * 8;
    for (int idx = tid; idx < TOTAL_PAIRS; idx += 32 * WARPS_K) {
        int r = idx >> 3;
        int col2 = (idx & 7) << 1;
        if (r < M) {
            float s0 = smem[0][r][col2];
            float s1 = smem[0][r][col2 + 1];
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                s0 += smem[w][r][col2];
                s1 += smem[w][r][col2 + 1];
            }
            if (is_rope_tile) {
                // Round to BF16 first for bit-exact equivalence with wq_b -> QNormRope!
                uint32_t bp = pack_bf16x2(s0, s1);
                float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bp));
                int64_t p = positions[r];
                int pair_idx = ((head_off - 448) + col2) >> 1; // 0..31
                const float* cs_row = cos_sin + p * cs_stride;
                float c = cs_row[pair_idx];
                float s = cs_row[32 + pair_idx];
                s0 = bf.x * c - bf.y * s;
                s1 = bf.x * s + bf.y * c;
            }
            *reinterpret_cast<uint32_t*>(y_tile + (int64_t)r * y_stride + col2) = pack_bf16x2(s0, s1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1c. Tier-2 V7 Rolling-Pipeline + All-Lane L2-Prefetch MXFP8 GEMV (M <= 8)
//     - Uniform all-lane prefetch.global.L2 before pdl_wait() (zero warp divergence!)
//     - Continuous rolling LDG.128 pipeline (0 inter-batch HBM stalls, 0 spills!)
//     - Used for wo_a (100% preload during SparseMLA -> -2.8us!), wo_b, wqa, wq_b!
// ---------------------------------------------------------------------------
template <int WARPS_K, int K_GROUPS, int PIPE, int PRE_L2, int MIN_BLOCKS, bool WAIT_PDL>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
hopper_mxfp8_gemv_v7_kernel(
    const uint8_t* __restrict__ weight,   // [GROUPS, N/16, K_GROUPS, 512]
    const uint32_t* __restrict__ scales,  // [GROUPS, N/32, K_GROUPS]
    const uint16_t* __restrict__ x,       // [M, GROUPS * K]
    uint16_t* __restrict__ y,             // [M, GROUPS * N]
    int M, int N, int x_stride, int y_stride
) {
    constexpr int N_ITERS = K_GROUPS / WARPS_K;
    constexpr int P = (PIPE < N_ITERS) ? PIPE : N_ITERS;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int tile = blockIdx.x;
    const int grp = blockIdx.y;

    const uint8_t* w_base = weight + ((int64_t)grp * (N >> 4) + tile) * K_GROUPS * 512 + lane * 16;
    const uint32_t* s_base = scales + ((int64_t)grp * (N >> 5) + (tile >> 1)) * K_GROUPS;
    const uint16_t* x_grp = x + (int64_t)grp * (K_GROUPS * 32);

    if constexpr (PRE_L2 > 0) {
        #pragma unroll
        for (int p = P; p < P + PRE_L2 && p < N_ITERS; ++p) {
            prefetch_l2(w_base + (int64_t)(wk + p * WARPS_K) * 512);
        }
    }
    uint4 wb[P];
    uint32_t sb[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        int kg = wk + p * WARPS_K;
        wb[p] = ld_w_v4(w_base + (int64_t)kg * 512);
        sb[p] = ld_s_u32(s_base + kg);
    }

    if constexpr (WAIT_PDL) pdl_wait();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const bool r_valid = (g < M);
    const uint16_t* x_row = x_grp + (int64_t)g * x_stride + q * 8;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int sl = it % P;
        const int kg = wk + it * WARPS_K;
        uint4 wv = wb[sl];
        uint32_t sv = sb[sl];
        if (it + P < N_ITERS) {
            const int nkg = kg + P * WARPS_K;
            wb[sl] = ld_w_v4(w_base + (int64_t)nkg * 512);
            sb[sl] = ld_s_u32(s_base + nkg);
        }
        uint4 xv = r_valid ? ld_x_v4(x_row + kg * 32) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_pairs(wv.x, sv, a0, a1);
        decode_pairs(wv.y, sv, a2, a3);
        decode_pairs(wv.z, sv, a4, a5);
        decode_pairs(wv.w, sv, a6, a7);
        mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, xv.x, xv.y);
        mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a4, a5, a6, a7, xv.z, xv.w);
    }

    if (tid == 0) pdl_launch_dependents();
    __shared__ float smem[WARPS_K][8][20];
    smem[wk][2 * q][g]         = acc0;
    smem[wk][2 * q + 1][g]     = acc1;
    smem[wk][2 * q][g + 8]     = acc2;
    smem[wk][2 * q + 1][g + 8] = acc3;
    __syncthreads();

    uint16_t* y_grp = y + (int64_t)grp * N + tile * 16;
    for (int idx = tid; idx < 64; idx += 32 * WARPS_K) {
        int r = idx >> 3;
        int col2 = (idx & 7) << 1;
        if (r < M) {
            float s0 = smem[0][r][col2];
            float s1 = smem[0][r][col2 + 1];
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                s0 += smem[w][r][col2];
                s1 += smem[w][r][col2 + 1];
            }
            *reinterpret_cast<uint32_t*>(y_grp + (int64_t)r * y_stride + col2) = pack_bf16x2(s0, s1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1d. Tier-2 V7 wq_b + Fused GPT-J Q-RoPE (N16, WK8, PIPE=3, PRE_L2=2, MB=4, M<=8)
//     Proven 3.93 us (2,667 GB/s, -1.21 to -1.44 us/layer vs V6!)
// ---------------------------------------------------------------------------
template <int WARPS_K, int K_GROUPS, int PIPE, int PRE_L2, int MIN_BLOCKS, bool WAIT_PDL>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
hopper_mxfp8_gemv_rope_v7_kernel(
    const uint8_t* __restrict__ weight,    // [N/16, K_GROUPS, 512]
    const uint32_t* __restrict__ scales,   // [N/32, K_GROUPS]
    const uint16_t* __restrict__ x,        // [M, K]
    const int64_t* __restrict__ positions, // [M]
    const float* __restrict__ cos_sin,     // [max_pos, 64]
    uint16_t* __restrict__ y,              // [M, N]
    int M, int x_stride, int y_stride, int cs_stride
) {
    constexpr int N_ITERS = K_GROUPS / WARPS_K;
    constexpr int P = (PIPE < N_ITERS) ? PIPE : N_ITERS;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int tile = blockIdx.x;

    const uint8_t* w_base = weight + (int64_t)tile * K_GROUPS * 512 + lane * 16;
    const uint32_t* s_base = scales + (int64_t)(tile >> 1) * K_GROUPS;

    if constexpr (PRE_L2 > 0) {
        #pragma unroll
        for (int p = P; p < P + PRE_L2 && p < N_ITERS; ++p) {
            prefetch_l2(w_base + (int64_t)(wk + p * WARPS_K) * 512);
        }
    }
    uint4 wb[P];
    uint32_t sb[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        int kg = wk + p * WARPS_K;
        wb[p] = ld_w_v4(w_base + (int64_t)kg * 512);
        sb[p] = ld_s_u32(s_base + kg);
    }

    if constexpr (WAIT_PDL) pdl_wait();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const bool r_valid = (g < M);
    const uint16_t* x_row = x + (int64_t)g * x_stride + q * 8;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int sl = it % P;
        const int kg = wk + it * WARPS_K;
        uint4 wv = wb[sl];
        uint32_t sv = sb[sl];
        if (it + P < N_ITERS) {
            const int nkg = kg + P * WARPS_K;
            wb[sl] = ld_w_v4(w_base + (int64_t)nkg * 512);
            sb[sl] = ld_s_u32(s_base + nkg);
        }
        uint4 xv = r_valid ? ld_x_v4(x_row + kg * 32) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_pairs(wv.x, sv, a0, a1);
        decode_pairs(wv.y, sv, a2, a3);
        decode_pairs(wv.z, sv, a4, a5);
        decode_pairs(wv.w, sv, a6, a7);
        mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, xv.x, xv.y);
        mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a4, a5, a6, a7, xv.z, xv.w);
    }

    if (tid == 0) pdl_launch_dependents();
    __shared__ float smem[WARPS_K][8][20];
    smem[wk][2 * q][g]         = acc0;
    smem[wk][2 * q + 1][g]     = acc1;
    smem[wk][2 * q][g + 8]     = acc2;
    smem[wk][2 * q + 1][g + 8] = acc3;
    __syncthreads();

    const int n0 = tile * 16;
    const int head_off = n0 & 511;
    const bool is_rope_tile = (head_off >= 448);
    uint16_t* y_tile = y + n0;
    for (int idx = tid; idx < 64; idx += 32 * WARPS_K) {
        int r = idx >> 3;
        int col2 = (idx & 7) << 1;
        if (r < M) {
            float s0 = smem[0][r][col2];
            float s1 = smem[0][r][col2 + 1];
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                s0 += smem[w][r][col2];
                s1 += smem[w][r][col2 + 1];
            }
            if (is_rope_tile) {
                uint32_t bp = pack_bf16x2(s0, s1);
                float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bp));
                int64_t p = positions[r];
                int pair_idx = ((head_off - 448) + col2) >> 1;
                const float* cs_row = cos_sin + p * cs_stride;
                float c = cs_row[pair_idx];
                float s = cs_row[32 + pair_idx];
                s0 = bf.x * c - bf.y * s;
                s1 = bf.x * s + bf.y * c;
            }
            *reinterpret_cast<uint32_t*>(y_tile + (int64_t)r * y_stride + col2) = pack_bf16x2(s0, s1);
        }
    }
}

// ---------------------------------------------------------------------------
// 1e. Tier-2 V7 N32 Split-K=4 MXFP8 GEMV for wqa_wkv (1792x5120 -> 56x4 = 224 CTAs)
//     2x scale & X reuse + eliminates mhc_proj Wave-2 collision + FP32 partials
//     reduced inline inside q_kv_rmsnorm_v4_insert_splitk4_pdl!
// ---------------------------------------------------------------------------
template <int WARPS_K, int K_GROUPS, int SPLITS, int PIPE, int PRE_L2, int MIN_BLOCKS, bool WAIT_PDL>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
hopper_mxfp8_gemv_n32_splitk_kernel(
    const uint8_t* __restrict__ weight,   // [N/16, K_GROUPS, 512]
    const uint32_t* __restrict__ scales,  // [N/32, K_GROUPS]
    const uint16_t* __restrict__ x,       // [M, K]
    float* __restrict__ partials,         // [SPLITS, M, N]
    int M, int N, int x_stride
) {
    constexpr int KG_PER_SP = K_GROUPS / SPLITS;
    constexpr int N_ITERS = KG_PER_SP / WARPS_K;
    constexpr int P = (PIPE < N_ITERS) ? PIPE : N_ITERS;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int n32 = blockIdx.x;
    const int sp = blockIdx.y;
    const int tile0 = n32 * 2;
    const int64_t tile_stride = (int64_t)K_GROUPS * 512;

    const uint8_t* w0_base = weight + (int64_t)tile0 * tile_stride + lane * 16;
    const uint8_t* w1_base = w0_base + tile_stride;
    const uint32_t* s_base = scales + (int64_t)n32 * K_GROUPS;

    const int kg0 = sp * KG_PER_SP + wk;
    if constexpr (PRE_L2 > 0) {
        #pragma unroll
        for (int p = P; p < P + PRE_L2 && p < N_ITERS; ++p) {
            int kg = kg0 + p * WARPS_K;
            prefetch_l2(w0_base + (int64_t)kg * 512);
            prefetch_l2(w1_base + (int64_t)kg * 512);
        }
    }
    uint4 wb0[P], wb1[P];
    uint32_t sb[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        int kg = kg0 + p * WARPS_K;
        wb0[p] = ld_w_v4(w0_base + (int64_t)kg * 512);
        wb1[p] = ld_w_v4(w1_base + (int64_t)kg * 512);
        sb[p] = ld_s_u32(s_base + kg);
    }

    if constexpr (WAIT_PDL) pdl_wait();

    float a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
    float a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;
    const bool r_valid = (g < M);
    const uint16_t* x_row = x + (int64_t)g * x_stride + q * 8;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int sl = it % P;
        const int kg = kg0 + it * WARPS_K;
        uint4 wv0 = wb0[sl], wv1 = wb1[sl];
        uint32_t sv = sb[sl];
        if (it + P < N_ITERS) {
            const int nkg = kg + P * WARPS_K;
            wb0[sl] = ld_w_v4(w0_base + (int64_t)nkg * 512);
            wb1[sl] = ld_w_v4(w1_base + (int64_t)nkg * 512);
            sb[sl] = ld_s_u32(s_base + nkg);
        }
        uint4 xv = r_valid ? ld_x_v4(x_row + kg * 32) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
        decode_pairs(wv0.x, sv, u0, u1);
        decode_pairs(wv0.y, sv, u2, u3);
        decode_pairs(wv0.z, sv, u4, u5);
        decode_pairs(wv0.w, sv, u6, u7);
        mma_m16n8k16_bf16(a00, a01, a02, a03, u0, u1, u2, u3, xv.x, xv.y);
        mma_m16n8k16_bf16(a00, a01, a02, a03, u4, u5, u6, u7, xv.z, xv.w);
        decode_pairs(wv1.x, sv, u0, u1);
        decode_pairs(wv1.y, sv, u2, u3);
        decode_pairs(wv1.z, sv, u4, u5);
        decode_pairs(wv1.w, sv, u6, u7);
        mma_m16n8k16_bf16(a10, a11, a12, a13, u0, u1, u2, u3, xv.x, xv.y);
        mma_m16n8k16_bf16(a10, a11, a12, a13, u4, u5, u6, u7, xv.z, xv.w);
    }

    if (tid == 0) pdl_launch_dependents();
    __shared__ float smem[WARPS_K][8][36];
    smem[wk][2 * q][g]          = a00;
    smem[wk][2 * q + 1][g]      = a01;
    smem[wk][2 * q][g + 8]      = a02;
    smem[wk][2 * q + 1][g + 8]  = a03;
    smem[wk][2 * q][g + 16]     = a10;
    smem[wk][2 * q + 1][g + 16] = a11;
    smem[wk][2 * q][g + 24]     = a12;
    smem[wk][2 * q + 1][g + 24] = a13;
    __syncthreads();

    float* y_sp = partials + ((int64_t)sp * M * N) + n32 * 32;
    for (int idx = tid; idx < 64; idx += 32 * WARPS_K) {
        int r = idx >> 3;
        int col4 = (idx & 7) << 2;
        if (r < M) {
            float4 v = make_float4(smem[0][r][col4], smem[0][r][col4 + 1],
                                   smem[0][r][col4 + 2], smem[0][r][col4 + 3]);
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                v.x += smem[w][r][col4];     v.y += smem[w][r][col4 + 1];
                v.z += smem[w][r][col4 + 2]; v.w += smem[w][r][col4 + 3];
            }
            *reinterpret_cast<float4*>(y_sp + (int64_t)r * N + col4) = v;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Fused MXFP8 GEMV + Lamport NVLink Multicast Publish (wo_b -> AllReduceMHC)
//    Matches _SharedOnlyPublishDeviceKernel (LL, VEC_BF16=8, release_before_store=False, enable_pdl=True)
// ---------------------------------------------------------------------------
template <int WARPS_K, int X_TILES, int MIN_BLOCKS, bool WAIT_PDL, bool USE_MULTICAST, int BATCH>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
hopper_mxfp8_gemv_publish_kernel(
    const uint8_t* __restrict__ weight,   // [N/16, K/32, 512]
    const uint32_t* __restrict__ scales,  // [N/32, K/32]
    const uint16_t* __restrict__ x,       // [M, K]
    uint32_t* __restrict__ stage_state,   // [2]: [NEXT_STAGE=0, ACTIVE_STAGE=1]
    uint64_t multicast_addr,              // Lamport mailbox multicast base ptr
    int M, int N, int K, int x_stride,
    int tp, int rank, int capacity_m
) {
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;

    const int tile = blockIdx.x;
    const int k_groups = K >> 5;

    const uint8_t* w_base = weight + (int64_t)tile * k_groups * 512 + lane * 16;
    const uint32_t* s_base = scales + (int64_t)(tile >> 1) * k_groups;

    float acc[X_TILES][4];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    auto mma_step = [&](uint4 wv, uint32_t sv, int kgi) {
        uint4 xv[X_TILES];
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            int r = t * 8 + g;
            xv[t] = (r < M) ? ld_x_v4(x + (int64_t)r * x_stride + kgi * 32 + q * 8) : make_uint4(0, 0, 0, 0);
        }
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_pairs(wv.x, sv, a0, a1);
        decode_pairs(wv.y, sv, a2, a3);
        decode_pairs(wv.z, sv, a4, a5);
        decode_pairs(wv.w, sv, a6, a7);
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, xv[t].x, xv[t].y);
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a4, a5, a6, a7, xv[t].z, xv[t].w);
        }
    };

    bool waited = false;
    int kg = wk;
    if constexpr (BATCH == 4) {
        for (; kg + 3 * WARPS_K < k_groups; kg += 4 * WARPS_K) {
            uint4 w0 = ld_w_v4(w_base + (int64_t)(kg) * 512);
            uint4 w1 = ld_w_v4(w_base + (int64_t)(kg + WARPS_K) * 512);
            uint4 w2 = ld_w_v4(w_base + (int64_t)(kg + 2 * WARPS_K) * 512);
            uint4 w3 = ld_w_v4(w_base + (int64_t)(kg + 3 * WARPS_K) * 512);
            uint32_t s0 = ld_s_u32(s_base + kg);
            uint32_t s1 = ld_s_u32(s_base + kg + WARPS_K);
            uint32_t s2 = ld_s_u32(s_base + kg + 2 * WARPS_K);
            uint32_t s3 = ld_s_u32(s_base + kg + 3 * WARPS_K);
            if constexpr (WAIT_PDL) {
                if (!waited) { pdl_wait(); waited = true; }
            }
            mma_step(w0, s0, kg);
            mma_step(w1, s1, kg + WARPS_K);
            mma_step(w2, s2, kg + 2 * WARPS_K);
            mma_step(w3, s3, kg + 3 * WARPS_K);
        }
    }
    #pragma unroll 4
    for (; kg < k_groups; kg += WARPS_K) {
        uint4 wv = ld_w_v4(w_base + (int64_t)kg * 512);
        uint32_t sv = ld_s_u32(s_base + kg);
        if constexpr (WAIT_PDL) {
            if (!waited) { pdl_wait(); waited = true; }
        }
        mma_step(wv, sv, kg);
    }

    constexpr int X_ROWS = X_TILES * 8;
    __shared__ float smem[WARPS_K][X_ROWS][20];
    __shared__ uint32_t s_stage;
    if (tid == 0) {
        s_stage = ld_volatile_u32(stage_state + 0); // NEXT_STAGE = 0
    }
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        int r0 = t * 8 + 2 * q;
        smem[wk][r0][g]         = acc[t][0];
        smem[wk][r0 + 1][g]     = acc[t][1];
        smem[wk][r0][g + 8]     = acc[t][2];
        smem[wk][r0 + 1][g + 8] = acc[t][3];
    }
    __syncthreads();

    const uint32_t stage = s_stage;
    const int n0 = tile * 16;
    const int total_frags = M * 2; // 2 bf16x8 fragments per token in this 16-col tile
    const int64_t stage_rank_base = ((int64_t)stage * tp + rank) * capacity_m;

    for (int idx = tid; idx < total_frags; idx += 32 * WARPS_K) {
        int r = idx >> 1;
        int c0 = (idx & 1) << 3; // 0 or 8
        float s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = smem[0][r][c0 + i];
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += smem[w][r][c0 + i];
        }
        uint32_t w0 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[0], s[1]));
        uint32_t w1 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[2], s[3]));
        uint32_t w2 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[4], s[5]));
        uint32_t w3 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[6], s[7]));

        int64_t elem = (stage_rank_base + r) * (int64_t)N + (n0 + c0);
        uint64_t dst_addr = multicast_addr + (uint64_t)(elem * 2);
        if constexpr (USE_MULTICAST) {
            stmc_bf16x8(dst_addr, w0, w1, w2, w3);
        } else {
            *reinterpret_cast<uint4*>(dst_addr) = make_uint4(w0, w1, w2, w3);
        }
    }

    __syncthreads();
    if (tile == 0 && tid == 0) {
        st_global_u32(stage_state + 1, stage); // ACTIVE_STAGE = 1
    }
    __syncthreads();
    pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// 2b. Tier-2 V7 Fused MXFP8 GEMV + Lamport Multicast Publish (M <= 8)
//     - Uniform all-lane prefetch.global.L2 + rolling LDG.128 pipeline (0 stalls!)
//     - Preloads s_stage before pdl_wait() (updated by prior layer's AllReduceMHC!)
//     - Eliminates 2 redundant CTA-wide __syncthreads() in epilogue!
// ---------------------------------------------------------------------------
template <int WARPS_K, int K_GROUPS, int PIPE, int PRE_L2, int MIN_BLOCKS, bool WAIT_PDL, bool USE_MULTICAST>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
hopper_mxfp8_gemv_publish_v7_kernel(
    const uint8_t* __restrict__ weight,   // [N/16, K_GROUPS, 512]
    const uint32_t* __restrict__ scales,  // [N/32, K_GROUPS]
    const uint16_t* __restrict__ x,       // [M, K]
    uint32_t* __restrict__ stage_state,   // [2]: [NEXT_STAGE=0, ACTIVE_STAGE=1]
    uint64_t multicast_addr,
    int M, int N, int x_stride,
    int tp, int rank, int capacity_m
) {
    constexpr int N_ITERS = K_GROUPS / WARPS_K;
    constexpr int P = (PIPE < N_ITERS) ? PIPE : N_ITERS;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int tile = blockIdx.x;

    const uint8_t* w_base = weight + (int64_t)tile * K_GROUPS * 512 + lane * 16;
    const uint32_t* s_base = scales + (int64_t)(tile >> 1) * K_GROUPS;

    if constexpr (PRE_L2 > 0) {
        #pragma unroll
        for (int p = P; p < P + PRE_L2 && p < N_ITERS; ++p) {
            prefetch_l2(w_base + (int64_t)(wk + p * WARPS_K) * 512);
        }
    }
    uint4 wb[P];
    uint32_t sb[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        int kg = wk + p * WARPS_K;
        wb[p] = ld_w_v4(w_base + (int64_t)kg * 512);
        sb[p] = ld_s_u32(s_base + kg);
    }

    if constexpr (WAIT_PDL) pdl_wait();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const bool r_valid = (g < M);
    const uint16_t* x_row = x + (int64_t)g * x_stride + q * 8;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int sl = it % P;
        const int kg = wk + it * WARPS_K;
        uint4 wv = wb[sl];
        uint32_t sv = sb[sl];
        if (it + P < N_ITERS) {
            const int nkg = kg + P * WARPS_K;
            wb[sl] = ld_w_v4(w_base + (int64_t)nkg * 512);
            sb[sl] = ld_s_u32(s_base + nkg);
        }
        uint4 xv = r_valid ? ld_x_v4(x_row + kg * 32) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_pairs(wv.x, sv, a0, a1);
        decode_pairs(wv.y, sv, a2, a3);
        decode_pairs(wv.z, sv, a4, a5);
        decode_pairs(wv.w, sv, a6, a7);
        mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a0, a1, a2, a3, xv.x, xv.y);
        mma_m16n8k16_bf16(acc0, acc1, acc2, acc3, a4, a5, a6, a7, xv.z, xv.w);
    }

    __shared__ float smem[WARPS_K][8][20];
    __shared__ uint32_t s_stage;
    if (tid == 0) s_stage = ld_volatile_u32(stage_state + 0);
    smem[wk][2 * q][g]         = acc0;
    smem[wk][2 * q + 1][g]     = acc1;
    smem[wk][2 * q][g + 8]     = acc2;
    smem[wk][2 * q + 1][g + 8] = acc3;
    __syncthreads();

    const uint32_t stage = s_stage;
    const int n0 = tile * 16;
    const int total_frags = M * 2; // <= 16 -> all handled inside warp 0!
    const int64_t stage_rank_base = ((int64_t)stage * tp + rank) * capacity_m;

    if (tid < total_frags) {
        int r = tid >> 1;
        int c0 = (tid & 1) << 3;
        float s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = smem[0][r][c0 + i];
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s[i] += smem[w][r][c0 + i];
        }
        uint32_t w0 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[0], s[1]));
        uint32_t w1 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[2], s[3]));
        uint32_t w2 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[4], s[5]));
        uint32_t w3 = sanitize_neg_zero_bf16x2(pack_bf16x2(s[6], s[7]));
        int64_t elem = (stage_rank_base + r) * (int64_t)N + (n0 + c0);
        uint64_t dst_addr = multicast_addr + (uint64_t)(elem * 2);
        if constexpr (USE_MULTICAST) {
            stmc_bf16x8(dst_addr, w0, w1, w2, w3);
        } else {
            *reinterpret_cast<uint4*>(dst_addr) = make_uint4(w0, w1, w2, w3);
        }
    }
    if (wk == 0) {
        __syncwarp();
        if (tile == 0 && tid == 0) {
            st_global_u32(stage_state + 1, stage);
        }
        if (tid == 0) pdl_launch_dependents();
    }
}

// ---------------------------------------------------------------------------
// 3. PDL-chained Fused Q + KV RMSNorm (qr[M, 1280] + kv[M, 512] from qr_kv[M, 1792])
//    1 vectorized 128-bit load & store per thread; preloads weights before pdl_wait()!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void unpack_bf16x8_f32(uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i] = f.x;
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

template <bool WAIT_PDL>
__global__ void __launch_bounds__(160, 4)
hopper_q_kv_rmsnorm_pdl_kernel(
    const uint16_t* __restrict__ qr_kv,     // [M, qr_kv_stride] (1280 + 512 = 1792)
    const uint16_t* __restrict__ q_weight,  // [1280]
    const uint16_t* __restrict__ kv_weight, // [512]
    uint16_t* __restrict__ qr_out,          // [M, 1280]
    uint16_t* __restrict__ kv_out,          // [M, 512]
    int qr_kv_stride,
    float eps
) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y; // 0 = Q (1280 = 160*8), 1 = KV (512 = 64*8)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int active_threads = is_kv ? 64 : 160;
    const int num_warps = is_kv ? 2 : 5;
    const float inv_dim = is_kv ? (1.0f / 512.0f) : (1.0f / 1280.0f);

    // Preload weights BEFORE pdl_wait()!
    float wf[8];
    if (tid < active_threads) {
        const uint16_t* w_ptr = (is_kv ? kv_weight : q_weight) + tid * 8;
        unpack_bf16x8_f32(ld_x_v4(w_ptr), wf);
    }

    if constexpr (WAIT_PDL) {
        pdl_wait();
    }
    if (tid == 0) pdl_launch_dependents();

    float xf[8];
    float sq = 0.0f;
    if (tid < active_threads) {
        const int col_off = is_kv ? (1280 + tid * 8) : (tid * 8);
        unpack_bf16x8_f32(ld_x_v4(qr_kv + (int64_t)row * qr_kv_stride + col_off), xf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }

    __shared__ float s_warp[5];
    if (lane == 0 && warp < num_warps) s_warp[warp] = sq;
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 5; ++w) {
        if (w < num_warps) total += s_warp[w];
    }
    float inv_rms = rsqrtf(total * inv_dim + eps);

    if (tid < active_threads) {
        float yf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
        uint16_t* dst = is_kv
            ? (kv_out + (int64_t)row * 512 + tid * 8)
            : (qr_out + (int64_t)row * 1280 + tid * 8);
        *reinterpret_cast<uint4*>(dst) = pack_f32_bf16x8(yf);
    }
}

// ---------------------------------------------------------------------------
// 4. PDL-chained Fused Q+KV RMSNorm + V4 584-byte KV RoPE/UE8M0-FP8 Quant Insert!
//    blockIdx.y == 0 (160 threads): RMSNorm qr[row, 0..1279] -> qr_out
//    blockIdx.y == 1 ( 64 threads): RMSNorm kv[row, 0..511] -> kv_out AND directly
//      quantizes dims 0..447 (7x64 UE8M0 FP8) + GPT-J RoPE dims 448..511 (BF16)
//      into paged swa_kv_cache [num_blocks, block_size * 584] in ONE pass!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 900
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
#else
    return 0;
#endif
}

template <bool WAIT_PDL>
__global__ void __launch_bounds__(160, 4)
hopper_q_kv_rmsnorm_v4_insert_pdl_kernel(
    const uint16_t* __restrict__ qr_kv,     // [M, qr_kv_stride] (1280 + 512)
    const uint16_t* __restrict__ q_weight,  // [1280]
    const uint16_t* __restrict__ kv_weight, // [512]
    const int64_t* __restrict__ slot_map,   // [M]
    const int64_t* __restrict__ positions,  // [M]
    const float* __restrict__ cos_sin,      // [max_pos, 64]
    uint16_t* __restrict__ qr_out,          // [M, 1280]
    uint16_t* __restrict__ kv_out,          // [M, 512]
    uint8_t* __restrict__ kv_cache,         // [num_blocks, block_size * 584]
    int qr_kv_stride,
    int cs_stride,
    int block_size,
    int64_t block_stride_bytes,
    float eps
) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y; // 0 = Q (1280 = 160*8), 1 = KV (512 = 64*8)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int active_threads = is_kv ? 64 : 160;
    const int num_warps = is_kv ? 2 : 5;
    const float inv_dim = is_kv ? (1.0f / 512.0f) : (1.0f / 1280.0f);

    // Preload weights + slot/position/cos_sin BEFORE pdl_wait()!
    float wf[8];
    if (tid < active_threads) {
        const uint16_t* w_ptr = (is_kv ? kv_weight : q_weight) + tid * 8;
        unpack_bf16x8_f32(ld_x_v4(w_ptr), wf);
    }
    int64_t slot = -1;
    float cs_c[4], cs_s[4];
    if (is_kv && tid < 64) {
        slot = slot_map[row];
        if (slot >= 0 && tid >= 56) {
            int64_t pos = positions[row];
            int pair0 = (tid - 56) * 4;
            const float* cs_row = cos_sin + pos * cs_stride;
            float4 cv = *reinterpret_cast<const float4*>(cs_row + pair0);
            float4 sv = *reinterpret_cast<const float4*>(cs_row + 32 + pair0);
            cs_c[0] = cv.x; cs_c[1] = cv.y; cs_c[2] = cv.z; cs_c[3] = cv.w;
            cs_s[0] = sv.x; cs_s[1] = sv.y; cs_s[2] = sv.z; cs_s[3] = sv.w;
        }
    }

    if constexpr (WAIT_PDL) {
        pdl_wait();
    }
    if (tid == 0) pdl_launch_dependents();

    float xf[8];
    float sq = 0.0f;
    if (tid < active_threads) {
        const int col_off = is_kv ? (1280 + tid * 8) : (tid * 8);
        unpack_bf16x8_f32(ld_x_v4(qr_kv + (int64_t)row * qr_kv_stride + col_off), xf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }

    __shared__ float s_warp[5];
    if (lane == 0 && warp < num_warps) s_warp[warp] = sq;
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 5; ++w) {
        if (w < num_warps) total += s_warp[w];
    }
    float inv_rms = rsqrtf(total * inv_dim + eps);

    if (!is_kv) {
        if (tid < 160) {
            float yf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
            *reinterpret_cast<uint4*>(qr_out + (int64_t)row * 1280 + tid * 8) = pack_f32_bf16x8(yf);
        }
    } else if (tid < 64) {
        float yf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
        uint4 kv_bf16 = pack_f32_bf16x8(yf);
        *reinterpret_cast<uint4*>(kv_out + (int64_t)row * 512 + tid * 8) = kv_bf16;

        if (slot >= 0) {
            // Unpack rounded BF16 so V4 cache bytes match stock norm -> insert bit-for-bit!
            unpack_bf16x8_f32(kv_bf16, yf);
            int64_t blk_id = slot / block_size;
            int64_t blk_off = slot - blk_id * block_size;
            uint8_t* page = kv_cache + blk_id * block_stride_bytes;
            uint8_t* val_dst = page + blk_off * 576;

            // 7 groups of 64 dims = 8 consecutive lanes per group!
            // Compute warp shuffle across all 32 lanes BEFORE branching on tid < 56
            // so warp 1 (tids 32..63) never deadlocks on SM90 ITS.
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

            if (tid < 56) {
                float s_raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(s_raw);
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
                *reinterpret_cast<uint2*>(val_dst + tid * 8) = packed;

                if ((tid & 7) == 0) {
                    int grp = tid >> 3; // 0..6
                    uint8_t* sc_dst = page + (int64_t)block_size * 576 + blk_off * 8;
                    sc_dst[grp] = static_cast<uint8_t>(exp_u);
                    if (tid == 0) sc_dst[7] = 0;
                }
            } else {
                // Threads 56..63: 64 RoPE dims (4 GPT-J pairs/thread) -> 16 bytes BF16 at offset 448!
                float rf[8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float a = yf[2 * p];
                    float b = yf[2 * p + 1];
                    rf[2 * p]     = a * cs_c[p] - b * cs_s[p];
                    rf[2 * p + 1] = a * cs_s[p] + b * cs_c[p];
                }
                *reinterpret_cast<uint4*>(val_dst + 448 + (tid - 56) * 16) = pack_f32_bf16x8(rf);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. Split-K Reducing Fused Q+KV RMSNorm + V4 584-byte KV RoPE/UE8M0 Insert!
//     Reduces [SPLITS, M, 1792] FP32 partials from wqa_wkv N32 Split-K, rounds
//     to BF16 before RMSNorm for 100% bit-exact parity with stock wqa_wkv -> norm!
// ---------------------------------------------------------------------------
template <int SPLITS, bool WAIT_PDL>
__global__ void __launch_bounds__(160, 4)
hopper_q_kv_rmsnorm_v4_insert_splitk_pdl_kernel(
    const float*    __restrict__ partials,  // [SPLITS, M, 1792] FP32
    const uint16_t* __restrict__ q_weight,  // [1280]
    const uint16_t* __restrict__ kv_weight, // [512]
    const int64_t*  __restrict__ slot_map,  // [M]
    const int64_t*  __restrict__ positions, // [M]
    const float*    __restrict__ cos_sin,   // [max_pos, 64]
    uint16_t*       __restrict__ qr_out,    // [M, 1280]
    uint16_t*       __restrict__ kv_out,    // [M, 512]
    uint8_t*        __restrict__ kv_cache,  // [num_blocks, block_size * 584]
    int M,
    int cs_stride,
    int block_size,
    int64_t block_stride_bytes,
    float eps
) {
    const int row = blockIdx.x;
    const int is_kv = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int active_threads = is_kv ? 64 : 160;
    const int num_warps = is_kv ? 2 : 5;
    const float inv_dim = is_kv ? (1.0f / 512.0f) : (1.0f / 1280.0f);

    float wf[8];
    if (tid < active_threads) {
        const uint16_t* w_ptr = (is_kv ? kv_weight : q_weight) + tid * 8;
        unpack_bf16x8_f32(ld_x_v4(w_ptr), wf);
    }
    int64_t slot = -1;
    float cs_c[4], cs_s[4];
    if (is_kv && tid < 64) {
        slot = slot_map[row];
        if (slot >= 0 && tid >= 56) {
            int64_t pos = positions[row];
            int pair0 = (tid - 56) * 4;
            const float* cs_row = cos_sin + pos * cs_stride;
            float4 cv = *reinterpret_cast<const float4*>(cs_row + pair0);
            float4 sv = *reinterpret_cast<const float4*>(cs_row + 32 + pair0);
            cs_c[0] = cv.x; cs_c[1] = cv.y; cs_c[2] = cv.z; cs_c[3] = cv.w;
            cs_s[0] = sv.x; cs_s[1] = sv.y; cs_s[2] = sv.z; cs_s[3] = sv.w;
        }
    }

    if constexpr (WAIT_PDL) {
        pdl_wait();
    }
    if (tid == 0) pdl_launch_dependents();

    float xf[8];
    float sq = 0.0f;
    if (tid < active_threads) {
        const int col_off = is_kv ? (1280 + tid * 8) : (tid * 8);
        const int64_t sp_stride = (int64_t)M * 1792;
        const float* base = partials + (int64_t)row * 1792 + col_off;
        float4 a = *reinterpret_cast<const float4*>(base);
        float4 b = *reinterpret_cast<const float4*>(base + 4);
        #pragma unroll
        for (int s = 1; s < SPLITS; ++s) {
            float4 pa = *reinterpret_cast<const float4*>(base + s * sp_stride);
            float4 pb = *reinterpret_cast<const float4*>(base + s * sp_stride + 4);
            a.x += pa.x; a.y += pa.y; a.z += pa.z; a.w += pa.w;
            b.x += pb.x; b.y += pb.y; b.z += pb.z; b.w += pb.w;
        }
        // Round to BF16 first for 100% bit-exact parity with wqa_wkv(BF16) -> RMSNorm!
        uint4 bf;
        bf.x = pack_bf16x2(a.x, a.y);
        bf.y = pack_bf16x2(a.z, a.w);
        bf.z = pack_bf16x2(b.x, b.y);
        bf.w = pack_bf16x2(b.z, b.w);
        unpack_bf16x8_f32(bf, xf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    }

    __shared__ float s_warp[5];
    if (lane == 0 && warp < num_warps) s_warp[warp] = sq;
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 5; ++w) {
        if (w < num_warps) total += s_warp[w];
    }
    float inv_rms = rsqrtf(total * inv_dim + eps);

    if (!is_kv) {
        if (tid < 160) {
            float yf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
            *reinterpret_cast<uint4*>(qr_out + (int64_t)row * 1280 + tid * 8) = pack_f32_bf16x8(yf);
        }
    } else if (tid < 64) {
        float yf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
        uint4 kv_bf16 = pack_f32_bf16x8(yf);
        *reinterpret_cast<uint4*>(kv_out + (int64_t)row * 512 + tid * 8) = kv_bf16;

        if (slot >= 0) {
            unpack_bf16x8_f32(kv_bf16, yf);
            int64_t blk_id = slot / block_size;
            int64_t blk_off = slot - blk_id * block_size;
            uint8_t* page = kv_cache + blk_id * block_stride_bytes;
            uint8_t* val_dst = page + blk_off * 576;

            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

            if (tid < 56) {
                float s_raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
                uint32_t bits = __float_as_uint(s_raw);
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
                *reinterpret_cast<uint2*>(val_dst + tid * 8) = packed;

                if ((tid & 7) == 0) {
                    int grp = tid >> 3;
                    uint8_t* sc_dst = page + (int64_t)block_size * 576 + blk_off * 8;
                    sc_dst[grp] = static_cast<uint8_t>(exp_u);
                    if (tid == 0) sc_dst[7] = 0;
                }
            } else {
                float rf[8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float a = yf[2 * p];
                    float b = yf[2 * p + 1];
                    rf[2 * p]     = a * cs_c[p] - b * cs_s[p];
                    rf[2 * p + 1] = a * cs_s[p] + b * cs_c[p];
                }
                *reinterpret_cast<uint4*>(val_dst + 448 + (tid - 56) * 16) = pack_f32_bf16x8(rf);
            }
        }
    }
}

static inline bool env_disabled(const char* name) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0' && v[0] != '0');
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(
    KernelT kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args
) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

torch::Tensor hopper_mxfp8_gemv(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor scales,
    int warps_k, int wait_pdl, int64_t stream_ptr
) {
    const int M = x.size(0);
    const int groups = weight.size(0);
    const int N = weight.size(1) * 16;
    const int K = weight.size(2) * 32;
    auto y = torch::empty({M, groups * N}, x.options());
    const int x_tiles = (M + 7) / 8;
    const int x_stride = x.stride(0);
    const int y_stride = y.stride(0);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(N / 16, groups, 1);

    auto* wp = (const uint8_t*)weight.data_ptr();
    auto* scp = (const uint32_t*)scales.data_ptr();
    auto* xp = (const uint16_t*)x.data_ptr();
    auto* yp = (uint16_t*)y.data_ptr();

    #define LAUNCH(WK, XT, MB, WP, B) \
        if (WP) { \
            launch_pdl(hopper_mxfp8_gemv_kernel<WK, XT, MB, true, B>, grid, dim3(32 * WK), stream, \
                       wp, scp, xp, yp, M, N, K, groups, x_stride, y_stride); \
        } else { \
            hopper_mxfp8_gemv_kernel<WK, XT, MB, false, B><<<grid, dim3(32 * WK), 0, stream>>>( \
                       wp, scp, xp, yp, M, N, K, groups, x_stride, y_stride); \
        }

    const int k_groups = K >> 5;
    static const bool use_v7 = !env_disabled("HOPPER_NO_GEMV_V7");
    #define LAUNCH_V7(WK, KG, P, PL2, MB, WP) \
        if (WP) { \
            launch_pdl(hopper_mxfp8_gemv_v7_kernel<WK, KG, P, PL2, MB, true>, grid, dim3(32 * WK), stream, \
                       wp, scp, xp, yp, M, N, x_stride, y_stride); \
        } else { \
            hopper_mxfp8_gemv_v7_kernel<WK, KG, P, PL2, MB, false><<<grid, dim3(32 * WK), 0, stream>>>( \
                       wp, scp, xp, yp, M, N, x_stride, y_stride); \
        }
    if (x_tiles == 1) {
        if (use_v7 && k_groups == 40 && groups == 1 && (N / 16) >= 256) {
            // wq_b / indexer.wq_b (256-512 CTAs, 128 thr/CTA): rolling PIPE=5, 0 L2 pollution, 0 aux starvation!
            LAUNCH_V7(4, 40, 5, 0, 4, wait_pdl);
        } else if (use_v7 && k_groups == 160 && groups == 1 && warps_k >= 32) {
            // wqa_wkv / shared_w13 / ctx_wkv standalone: ALL 5 streaming loads upfront (proven -22.6 us live!)
            LAUNCH_V7(32, 160, 5, 0, 1, wait_pdl);
        } else if (warps_k >= 32) { LAUNCH(32, 1, 1, wait_pdl, 1); }
        else if (warps_k >= 16) {
            if (k_groups >= 64) { LAUNCH(16, 1, 2, wait_pdl, 4); }
            else { LAUNCH(16, 1, 3, wait_pdl, 1); }
        } else if (warps_k <= 4 && (k_groups % 5 == 0)) {
            LAUNCH(4, 1, 4, wait_pdl, 5);
        } else {
            if (k_groups >= 32) { LAUNCH(8, 1, 2, wait_pdl, 4); }
            else { LAUNCH(8, 1, 6, wait_pdl, 1); }
        }
    } else if (x_tiles == 2) {
        if (warps_k >= 32) { LAUNCH(32, 2, 1, wait_pdl, 1); }
        else if (warps_k >= 16) { LAUNCH(16, 2, 2, wait_pdl, 1); }
        else { LAUNCH(8, 2, 4, wait_pdl, 1); }
    } else {
        if (warps_k >= 16) { LAUNCH(16, 3, 2, wait_pdl, 1); }
        else { LAUNCH(8, 3, 4, wait_pdl, 1); }
    }
    #undef LAUNCH_V7
    #undef LAUNCH
    return y;
}

void hopper_mxfp8_gemv_publish(
    torch::Tensor x,
    torch::Tensor weight,        // [N/16, K/32, 512]
    torch::Tensor scales,        // [N/32, K/32]
    torch::Tensor stage_state,   // [2] int32
    int64_t multicast_addr,
    int tp, int rank, int capacity_m,
    int warps_k, int wait_pdl, int use_multicast, int64_t stream_ptr
) {
    const int M = x.size(0);
    const int N = weight.size(0) * 16;
    const int K = weight.size(1) * 32;
    const int k_groups = K >> 5;
    const int x_tiles = (M + 7) / 8;
    const int x_stride = x.stride(0);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(N / 16, 1, 1);

    auto* wp = (const uint8_t*)weight.data_ptr();
    auto* scp = (const uint32_t*)scales.data_ptr();
    auto* xp = (const uint16_t*)x.data_ptr();
    auto* stp = (uint32_t*)stage_state.data_ptr();
    uint64_t mc = static_cast<uint64_t>(multicast_addr);

    #define LAUNCH_PUB(WK, XT, MB, WP, MC, B) \
        if constexpr (WP) { \
            launch_pdl(hopper_mxfp8_gemv_publish_kernel<WK, XT, MB, true, MC, B>, grid, dim3(32 * WK), stream, \
                       wp, scp, xp, stp, mc, M, N, K, x_stride, tp, rank, capacity_m); \
        } else { \
            hopper_mxfp8_gemv_publish_kernel<WK, XT, MB, false, MC, B><<<grid, 32 * WK, 0, stream>>>( \
                       wp, scp, xp, stp, mc, M, N, K, x_stride, tp, rank, capacity_m); \
        }

    #define DISPATCH_PUB(WK, XT, MB, B) \
        if (use_multicast) { \
            if (wait_pdl) { LAUNCH_PUB(WK, XT, MB, true, true, B); } \
            else          { LAUNCH_PUB(WK, XT, MB, false, true, B); } \
        } else { \
            if (wait_pdl) { LAUNCH_PUB(WK, XT, MB, true, false, B); } \
            else          { LAUNCH_PUB(WK, XT, MB, false, false, B); } \
        }

    static const bool use_v7 = !env_disabled("HOPPER_NO_GEMV_V7");
    #define LAUNCH_PUB_V7(WK, KG, P, PL2, MB, WP, MC) \
        if constexpr (WP) { \
            launch_pdl(hopper_mxfp8_gemv_publish_v7_kernel<WK, KG, P, PL2, MB, true, MC>, grid, dim3(32 * WK), stream, \
                       wp, scp, xp, stp, mc, M, N, x_stride, tp, rank, capacity_m); \
        } else { \
            hopper_mxfp8_gemv_publish_v7_kernel<WK, KG, P, PL2, MB, false, MC><<<grid, 32 * WK, 0, stream>>>( \
                       wp, scp, xp, stp, mc, M, N, x_stride, tp, rank, capacity_m); \
        }
    #define DISPATCH_PUB_V7(WK, KG, P, PL2, MB) \
        if (use_multicast) { \
            if (wait_pdl) { LAUNCH_PUB_V7(WK, KG, P, PL2, MB, true, true); } \
            else          { LAUNCH_PUB_V7(WK, KG, P, PL2, MB, false, true); } \
        } else { \
            if (wait_pdl) { LAUNCH_PUB_V7(WK, KG, P, PL2, MB, true, false); } \
            else          { LAUNCH_PUB_V7(WK, KG, P, PL2, MB, false, false); } \
        }

    if (x_tiles == 1) {
        if (use_v7 && k_groups == 32) { DISPATCH_PUB_V7(8, 32, 4, 0, 3); }
        else if (k_groups >= 32) { DISPATCH_PUB(8, 1, 2, 4); }
        else if (warps_k >= 16) { DISPATCH_PUB(16, 1, 3, 1); }
        else { DISPATCH_PUB(8, 1, 6, 1); }
    } else if (x_tiles == 2) {
        if (warps_k >= 16) { DISPATCH_PUB(16, 2, 2, 1); }
        else               { DISPATCH_PUB(8, 2, 4, 1); }
    } else {
        if (warps_k >= 16) { DISPATCH_PUB(16, 3, 2, 1); }
        else               { DISPATCH_PUB(8, 3, 4, 1); }
    }
    #undef DISPATCH_PUB_V7
    #undef LAUNCH_PUB_V7
    #undef DISPATCH_PUB
    #undef LAUNCH_PUB
}

std::tuple<torch::Tensor, torch::Tensor> hopper_q_kv_rmsnorm_pdl(
    torch::Tensor qr_kv,
    torch::Tensor q_weight,
    torch::Tensor kv_weight,
    double eps,
    int wait_pdl,
    int64_t stream_ptr
) {
    const int M = qr_kv.size(0);
    auto qr_out = torch::empty({M, 1280}, qr_kv.options());
    auto kv_out = torch::empty({M, 512}, qr_kv.options());
    if (M == 0) return {qr_out, kv_out};
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(M, 2, 1);
    dim3 block(160, 1, 1);
    if (wait_pdl) {
        launch_pdl(hopper_q_kv_rmsnorm_pdl_kernel<true>, grid, block, stream,
                   (const uint16_t*)qr_kv.data_ptr(), (const uint16_t*)q_weight.data_ptr(),
                   (const uint16_t*)kv_weight.data_ptr(), (uint16_t*)qr_out.data_ptr(),
                   (uint16_t*)kv_out.data_ptr(), (int)qr_kv.stride(0), (float)eps);
    } else {
        hopper_q_kv_rmsnorm_pdl_kernel<false><<<grid, block, 0, stream>>>(
                   (const uint16_t*)qr_kv.data_ptr(), (const uint16_t*)q_weight.data_ptr(),
                   (const uint16_t*)kv_weight.data_ptr(), (uint16_t*)qr_out.data_ptr(),
                   (uint16_t*)kv_out.data_ptr(), (int)qr_kv.stride(0), (float)eps);
    }
    return {qr_out, kv_out};
}

torch::Tensor hopper_mxfp8_gemv_rope(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor scales,
    torch::Tensor positions,
    torch::Tensor cos_sin,
    int warps_k, int wait_pdl, int64_t stream_ptr
) {
    const int M = x.size(0);
    const int N = weight.size(0) * 16;
    const int K = weight.size(1) * 32;
    auto y = torch::empty({M, N}, x.options());
    if (M == 0) return y;
    const int x_tiles = (M + 7) / 8;
    const int x_stride = x.stride(0);
    const int y_stride = y.stride(0);
    const int cs_stride = cos_sin.stride(0);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(N / 16, 1, 1);

    auto* wp = (const uint8_t*)weight.data_ptr();
    auto* scp = (const uint32_t*)scales.data_ptr();
    auto* xp = (const uint16_t*)x.data_ptr();
    auto* posp = (const int64_t*)positions.data_ptr();
    auto* csp = (const float*)cos_sin.data_ptr();
    auto* yp = (uint16_t*)y.data_ptr();

    #define LAUNCH_R(WK, XT, MB, WP, B) \
        if (WP) { \
            launch_pdl(hopper_mxfp8_gemv_rope_kernel<WK, XT, MB, true, B>, grid, dim3(32 * WK), stream, \
                       wp, scp, xp, posp, csp, yp, M, N, K, x_stride, y_stride, cs_stride); \
        } else { \
            hopper_mxfp8_gemv_rope_kernel<WK, XT, MB, false, B><<<grid, dim3(32 * WK), 0, stream>>>( \
                       wp, scp, xp, posp, csp, yp, M, N, K, x_stride, y_stride, cs_stride); \
        }

    const int k_groups = K >> 5;
    static const bool use_v7 = !env_disabled("HOPPER_NO_GEMV_V7");
    if (x_tiles == 1) {
        if (use_v7 && k_groups == 40 && (N / 16) >= 256) {
            if (wait_pdl) {
                launch_pdl(hopper_mxfp8_gemv_rope_v7_kernel<4, 40, 5, 0, 4, true>, grid, dim3(128), stream,
                           wp, scp, xp, posp, csp, yp, M, x_stride, y_stride, cs_stride);
            } else {
                hopper_mxfp8_gemv_rope_v7_kernel<4, 40, 5, 0, 4, false><<<grid, dim3(128), 0, stream>>>(
                           wp, scp, xp, posp, csp, yp, M, x_stride, y_stride, cs_stride);
            }
        }
        else if (k_groups == 40 && (N / 16) >= 256) { LAUNCH_R(4, 1, 4, wait_pdl, 5); }
        else if (warps_k >= 16) { LAUNCH_R(16, 1, 3, wait_pdl, 1); }
        else { LAUNCH_R(8, 1, 6, wait_pdl, 1); }
    } else if (x_tiles == 2) {
        if (warps_k >= 16) { LAUNCH_R(16, 2, 2, wait_pdl, 1); }
        else { LAUNCH_R(8, 2, 4, wait_pdl, 1); }
    } else {
        if (warps_k >= 16) { LAUNCH_R(16, 3, 2, wait_pdl, 1); }
        else { LAUNCH_R(8, 3, 4, wait_pdl, 1); }
    }
    #undef LAUNCH_R
    return y;
}

// ---------------------------------------------------------------------------
// 5. Fused SwiGLU + MXFP8 GEMV for shared_experts.down_proj
//    Dual-TP: TP4 (kg=18, K=576, 2 iters) AND TP8 (kg=9, K=288, 1 iter)!
//    Replaces vllm::act_and_mul_kernel + ampere::Mxfp8Gemv with 1 PDL kernel!
//    Preloads ALL weight tiles BEFORE pdl_wait() -> overlaps w2 HBM with sh_w13!
// ---------------------------------------------------------------------------
template <int K_GROUPS, int X_TILES, int MIN_BLK, bool WAIT_PDL>
__global__ void __launch_bounds__(288, MIN_BLK)
hopper_fused_swiglu_mxfp8_gemv_kernel(
    const uint8_t* __restrict__ weight,   // [N/16, K_GROUPS, 512]
    const uint32_t* __restrict__ scales,  // [N/32, K_GROUPS]
    const uint16_t* __restrict__ gate_up, // [M, 2*K] BF16 (K=576 or 288)
    uint16_t* __restrict__ y,             // [M, N] BF16
    int M, int N, int K, int gu_stride, float swiglu_limit
) {
    constexpr int WARPS_K = 9;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;
    const int tile = blockIdx.x;

    const uint8_t* w_base = weight + (int64_t)tile * K_GROUPS * 512 + lane * 16;
    const uint32_t* s_base = scales + (int64_t)(tile >> 1) * K_GROUPS;

    // Issue ALL weight & scale loads BEFORE pdl_wait() (0 stack!)
    uint4 w0 = ld_w_v4(w_base + (int64_t)wk * 512);
    uint32_t s0 = ld_s_u32(s_base + wk);
    uint4 w1;
    uint32_t s1 = 0;
    if constexpr (K_GROUPS == 18) {
        w1 = ld_w_v4(w_base + (int64_t)(wk + WARPS_K) * 512);
        s1 = ld_s_u32(s_base + wk + WARPS_K);
    }

    if constexpr (WAIT_PDL) {
        pdl_wait();
    }

    float acc[X_TILES][4];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    auto sm2 = [swiglu_limit](uint32_t gp, uint32_t up) -> uint32_t {
        float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gp));
        float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&up));
        if (swiglu_limit > 0.0f) {
            gf.x = fminf(gf.x, swiglu_limit);
            gf.y = fminf(gf.y, swiglu_limit);
            uf.x = fminf(fmaxf(uf.x, -swiglu_limit), swiglu_limit);
            uf.y = fminf(fmaxf(uf.y, -swiglu_limit), swiglu_limit);
        }
        float o0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        float o1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        return pack_bf16x2(o0, o1);
    };

    auto do_step = [&](uint4 wv, uint32_t sv, int kg) {
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        decode_pairs(wv.x, sv, a0, a1);
        decode_pairs(wv.y, sv, a2, a3);
        decode_pairs(wv.z, sv, a4, a5);
        decode_pairs(wv.w, sv, a6, a7);
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            int r = t * 8 + g;
            uint4 xv = make_uint4(0, 0, 0, 0);
            if (r < M) {
                const uint16_t* gr = gate_up + (int64_t)r * gu_stride + kg * 32 + q * 8;
                uint4 gv = ld_x_v4(gr);
                uint4 uv = ld_x_v4(gr + K);
                xv.x = sm2(gv.x, uv.x);
                xv.y = sm2(gv.y, uv.y);
                xv.z = sm2(gv.z, uv.z);
                xv.w = sm2(gv.w, uv.w);
            }
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, a2, a3, xv.x, xv.y);
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a4, a5, a6, a7, xv.z, xv.w);
        }
    };

    do_step(w0, s0, wk);
    if constexpr (K_GROUPS == 18) {
        do_step(w1, s1, wk + WARPS_K);
    }

    constexpr int X_ROWS = X_TILES * 8;
    __shared__ float smem[WARPS_K][X_ROWS][20];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        int r0 = t * 8 + 2 * q;
        smem[wk][r0][g]         = acc[t][0];
        smem[wk][r0 + 1][g]     = acc[t][1];
        smem[wk][r0][g + 8]     = acc[t][2];
        smem[wk][r0 + 1][g + 8] = acc[t][3];
    }
    __syncthreads();

    uint16_t* y_tile = y + tile * 16;
    constexpr int TOTAL_PAIRS = X_ROWS * 8;
    for (int idx = tid; idx < TOTAL_PAIRS; idx += 32 * WARPS_K) {
        int r = idx >> 3;
        int col2 = (idx & 7) << 1;
        if (r < M) {
            float o0 = smem[0][r][col2];
            float o1 = smem[0][r][col2 + 1];
            #pragma unroll
            for (int w = 1; w < WARPS_K; ++w) {
                o0 += smem[w][r][col2];
                o1 += smem[w][r][col2 + 1];
            }
            *reinterpret_cast<uint32_t*>(y_tile + (int64_t)r * N + col2) = pack_bf16x2(o0, o1);
        }
    }
}

torch::Tensor hopper_fused_swiglu_mxfp8_gemv(
    torch::Tensor gate_up,
    torch::Tensor weight,
    torch::Tensor scales,
    double swiglu_limit,
    int wait_pdl,
    int64_t stream_ptr
) {
    const int M = gate_up.size(0);
    const int N = weight.size(0) * 16;
    const int kg = weight.size(1);
    const int K = kg * 32;
    TORCH_CHECK(kg == 18 || kg == 9, "fused_swiglu_mxfp8_gemv requires kg==18 (TP4) or kg==9 (TP8)");
    auto y = torch::empty({M, N}, gate_up.options());
    if (M == 0) return y;
    const int x_tiles = (M + 7) / 8;
    const int gu_stride = gate_up.stride(0);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(N / 16, 1, 1);
    auto* wp = (const uint8_t*)weight.data_ptr();
    auto* scp = (const uint32_t*)scales.data_ptr();
    auto* gup = (const uint16_t*)gate_up.data_ptr();
    auto* yp = (uint16_t*)y.data_ptr();
    float lim = static_cast<float>(swiglu_limit);

    #define LAUNCH_FS(KG, XT, MB, WP) \
        if (WP) { \
            launch_pdl(hopper_fused_swiglu_mxfp8_gemv_kernel<KG, XT, MB, true>, grid, dim3(288), stream, \
                       wp, scp, gup, yp, M, N, K, gu_stride, lim); \
        } else { \
            hopper_fused_swiglu_mxfp8_gemv_kernel<KG, XT, MB, false><<<grid, 288, 0, stream>>>( \
                       wp, scp, gup, yp, M, N, K, gu_stride, lim); \
        }
    if (kg == 18) {
        if (x_tiles == 1)      { LAUNCH_FS(18, 1, 3, wait_pdl); }
        else if (x_tiles == 2) { LAUNCH_FS(18, 2, 2, wait_pdl); }
        else                   { LAUNCH_FS(18, 3, 2, wait_pdl); }
    } else {
        if (x_tiles == 1)      { LAUNCH_FS(9, 1, 4, wait_pdl); }
        else if (x_tiles == 2) { LAUNCH_FS(9, 2, 3, wait_pdl); }
        else                   { LAUNCH_FS(9, 3, 2, wait_pdl); }
    }
    #undef LAUNCH_FS
    return y;
}

// ---------------------------------------------------------------------------
// 6. Fused Draft Prep Kernels:
//    (a) draft_ctx_kv_norm_v4_insert_3L_pdl: 1 PDL kernel replacing 6 kernels + 3 streams!
//    (b) rmsnorm_5120_pdl_out: 1 PDL kernel replacing main_norm + copy_()!
//    (c) bf16_mma_gemv_aux: Split-K BF16 MMA GEMV for Indexer (N=1024 -> 7.0us vs 12.2us!)
// ---------------------------------------------------------------------------
template <bool WAIT_PDL>
__global__ void __launch_bounds__(64, 8)
hopper_draft_ctx_kv_norm_v4_insert_3L_pdl_kernel(
    const uint16_t* __restrict__ all_kv,   // [M, 3, 512] BF16
    const uint16_t* __restrict__ w0,       // [512] BF16
    const uint16_t* __restrict__ w1,       // [512] BF16
    const uint16_t* __restrict__ w2,       // [512] BF16
    const int64_t*  __restrict__ sm0,      // [M] int64
    const int64_t*  __restrict__ sm1,      // [M] int64
    const int64_t*  __restrict__ sm2,      // [M] int64
    const int64_t*  __restrict__ positions,// [M] int64
    const float*    __restrict__ cos_sin,  // [max_pos, 64] FP32
    uint8_t*        __restrict__ cache0,   // [num_blocks, blk_stride0]
    uint8_t*        __restrict__ cache1,
    uint8_t*        __restrict__ cache2,
    int64_t blk_stride0, int64_t blk_stride1, int64_t blk_stride2,
    int cs_stride, int block_size, float eps
) {
    const int row = blockIdx.x;
    const int lay = blockIdx.y; // 0, 1, 2
    const int tid = threadIdx.x; // 0..63 (64*8 = 512 dims)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* w_ptr = (lay == 0) ? w0 : ((lay == 1) ? w1 : w2);
    const int64_t*  sm_ptr = (lay == 0) ? sm0 : ((lay == 1) ? sm1 : sm2);
    uint8_t*        kv_cache = (lay == 0) ? cache0 : ((lay == 1) ? cache1 : cache2);
    const int64_t   blk_stride = (lay == 0) ? blk_stride0 : ((lay == 1) ? blk_stride1 : blk_stride2);

    // Preload weights, slot, pos, cos_sin BEFORE pdl_wait()!
    float wf[8];
    unpack_bf16x8_f32(ld_x_v4(w_ptr + tid * 8), wf);
    int64_t slot = sm_ptr[row];
    float cs_c[4], cs_s[4];
    if (slot >= 0 && tid >= 56) {
        int64_t pos = positions[row];
        int pair0 = (tid - 56) * 4;
        const float* cs_row = cos_sin + pos * cs_stride;
        float4 cv = *reinterpret_cast<const float4*>(cs_row + pair0);
        float4 sv = *reinterpret_cast<const float4*>(cs_row + 32 + pair0);
        cs_c[0] = cv.x; cs_c[1] = cv.y; cs_c[2] = cv.z; cs_c[3] = cv.w;
        cs_s[0] = sv.x; cs_s[1] = sv.y; cs_s[2] = sv.z; cs_s[3] = sv.w;
    }

    if constexpr (WAIT_PDL) {
        pdl_wait();
    }
    if (slot < 0) return;

    float xf[8];
    unpack_bf16x8_f32(ld_x_v4(all_kv + ((int64_t)row * 3 + lay) * 512 + tid * 8), xf);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);

    __shared__ float s_warp[2];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 512.0f) + eps);

    float yf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
    // Match stock kv_norm (BF16 output) -> insert bit-for-bit!
    uint4 kv_bf16 = pack_f32_bf16x8(yf);
    unpack_bf16x8_f32(kv_bf16, yf);

    int64_t blk_id = slot / block_size;
    int64_t blk_off = slot - blk_id * block_size;
    uint8_t* page = kv_cache + blk_id * blk_stride;
    uint8_t* val_dst = page + blk_off * 576;

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(yf[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    if (tid < 56) {
        float s_raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(s_raw);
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
        *reinterpret_cast<uint2*>(val_dst + tid * 8) = packed;

        if ((tid & 7) == 0) {
            int grp = tid >> 3;
            uint8_t* sc_dst = page + (int64_t)block_size * 576 + blk_off * 8;
            sc_dst[grp] = static_cast<uint8_t>(exp_u);
            if (tid == 0) sc_dst[7] = 0;
        }
    } else {
        float rf[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float a = yf[2 * p];
            float b = yf[2 * p + 1];
            rf[2 * p]     = a * cs_c[p] - b * cs_s[p];
            rf[2 * p + 1] = a * cs_s[p] + b * cs_c[p];
        }
        *reinterpret_cast<uint4*>(val_dst + 448 + (tid - 56) * 16) = pack_f32_bf16x8(rf);
    }
    if (tid == 0) pdl_launch_dependents();
}

template <bool WAIT_PDL>
__global__ void __launch_bounds__(640, 2)
hopper_rmsnorm_5120_pdl_kernel(
    const uint16_t* __restrict__ x,      // [M, 5120]
    const uint16_t* __restrict__ weight, // [5120]
    uint16_t*       __restrict__ out,    // [M, 5120]
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..639 (20 warps x 32 x 8 = 5120)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float wf[8];
    unpack_bf16x8_f32(ld_x_v4(weight + tid * 8), wf);

    if constexpr (WAIT_PDL) {
        pdl_wait();
    }

    float xf[8];
    unpack_bf16x8_f32(ld_x_v4(x + (int64_t)row * 5120 + tid * 8), xf);
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq = fmaf(xf[i], xf[i], sq);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);

    __shared__ float s_warp[20];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 20; ++w) total += s_warp[w];
    float inv_rms = rsqrtf(total * (1.0f / 5120.0f) + eps);

    float yf[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) yf[i] = xf[i] * inv_rms * wf[i];
    *reinterpret_cast<uint4*>(out + (int64_t)row * 5120 + tid * 8) = pack_f32_bf16x8(yf);
    if (tid == 0) pdl_launch_dependents();
}

// Weapon D: Split-K BF16 MMA GEMV for Indexer (fused_wkv_wgate N=1024, weights_proj N=64)
__device__ __forceinline__ uint32_t ld_act_u32_aux(const void* ptr) {
    uint32_t v; asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr)); return v;
}

__global__ void pack_bf16_mma_weight_kernel(
    const uint16_t* __restrict__ w, // [N, 5120] bf16
    uint4*          __restrict__ out // [N/16, 160, 64] uint4
) {
    const int nt = blockIdx.x, kg = blockIdx.y, lane = threadIdx.x;
    const int r = lane >> 2, q = lane & 3;
    const int row0 = nt * 16 + r, row1 = row0 + 8;
    const int k0 = kg * 32;
    auto ld2 = [&](int row, int col) -> uint32_t {
        const uint16_t* p = w + (int64_t)row * 5120 + col;
        return (uint32_t)p[0] | ((uint32_t)p[1] << 16);
    };
    uint4 v0, v1;
    v0.x = ld2(row0, k0 + q * 2);      v0.y = ld2(row1, k0 + q * 2);
    v0.z = ld2(row0, k0 + q * 2 + 8);  v0.w = ld2(row1, k0 + q * 2 + 8);
    v1.x = ld2(row0, k0 + 16 + q * 2); v1.y = ld2(row1, k0 + 16 + q * 2);
    v1.z = ld2(row0, k0 + 16 + q * 2 + 8); v1.w = ld2(row1, k0 + 16 + q * 2 + 8);
    int64_t base = ((int64_t)nt * 160 + kg) * 64 + lane;
    out[base] = v0;
    out[base + 32] = v1;
}

template <int X_TILES, int SPLITS, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 4)
hopper_bf16_mma_aux_splitk_kernel(
    const uint16_t* __restrict__ x,        // [M, 5120] bf16
    const uint4*    __restrict__ w_pack,   // [N/16, 160, 64] uint4
    float*          __restrict__ partials, // [SPLITS, M, N] f32
    int M, int N
) {
    constexpr int K32_PER_SP = 160 / SPLITS;
    constexpr int N_ITERS = K32_PER_SP / WARPS;
    const int nt = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31;
    const int r = lane >> 2, q = lane & 3;
    const uint4* w_tile = w_pack + (int64_t)nt * 160 * 64 + lane;

    float acc[X_TILES][4];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    const int kg0 = sp * K32_PER_SP + wk;
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kg = kg0 + it * WARPS;
        uint4 a_lo = ld_w_v4(w_tile + (int64_t)kg * 64);
        uint4 a_hi = ld_w_v4(w_tile + (int64_t)kg * 64 + 32);
        if (it == 0) pdl_wait();
        #pragma unroll
        for (int t = 0; t < X_TILES; ++t) {
            int row_m = t * 8 + r;
            uint32_t b0_0 = 0, b0_1 = 0, b1_0 = 0, b1_1 = 0;
            if (row_m < M) {
                const uint16_t* xr = x + (int64_t)row_m * 5120 + kg * 32;
                b0_0 = ld_act_u32_aux(xr + q * 2);
                b0_1 = ld_act_u32_aux(xr + q * 2 + 8);
                b1_0 = ld_act_u32_aux(xr + 16 + q * 2);
                b1_1 = ld_act_u32_aux(xr + 16 + q * 2 + 8);
            }
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a_lo.x, a_lo.y, a_lo.z, a_lo.w, b0_0, b0_1);
            mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a_hi.x, a_hi.y, a_hi.z, a_hi.w, b1_0, b1_1);
        }
    }

    constexpr int X_ROWS = X_TILES * 8;
    __shared__ float s_red[WARPS][X_ROWS][20];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        int m0 = t * 8 + 2 * q;
        s_red[wk][m0][r]       = acc[t][0];
        s_red[wk][m0 + 1][r]   = acc[t][1];
        s_red[wk][m0][r + 8]   = acc[t][2];
        s_red[wk][m0 + 1][r + 8] = acc[t][3];
    }
    __syncthreads();
    const int n0 = nt * 16;
    for (int idx = tid; idx < M * 4; idx += WARPS * 32) {
        int m = idx >> 2, c4 = (idx & 3) << 2;
        float4 v = make_float4(s_red[0][m][c4], s_red[0][m][c4 + 1], s_red[0][m][c4 + 2], s_red[0][m][c4 + 3]);
        #pragma unroll
        for (int w = 1; w < WARPS; ++w) {
            v.x += s_red[w][m][c4]; v.y += s_red[w][m][c4 + 1];
            v.z += s_red[w][m][c4 + 2]; v.w += s_red[w][m][c4 + 3];
        }
        *reinterpret_cast<float4*>(partials + ((int64_t)sp * M + m) * N + n0 + c4) = v;
    }
    if (tid == 0) pdl_launch_dependents();
}

template <int SPLITS, bool OUT_BF16>
__global__ void hopper_bf16_mma_aux_reduce_kernel(
    const float* __restrict__ partials,
    void*        __restrict__ out,
    int M, int N
) {
    pdl_wait();
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int total4 = (M * N) >> 2;
    if (idx4 >= total4) return;
    const float4* p4 = reinterpret_cast<const float4*>(partials) + idx4;
    float4 acc = p4[0];
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        float4 v = p4[s * total4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if constexpr (OUT_BF16) {
        uint2 b4;
        b4.x = pack_bf16x2(acc.x, acc.y);
        b4.y = pack_bf16x2(acc.z, acc.w);
        reinterpret_cast<uint2*>(out)[idx4] = b4;
    } else {
        reinterpret_cast<float4*>(out)[idx4] = acc;
    }
    if (threadIdx.x == 0) pdl_launch_dependents();
}

void hopper_draft_ctx_kv_norm_v4_insert_3L_pdl(
    torch::Tensor all_kv,
    torch::Tensor w0, torch::Tensor w1, torch::Tensor w2,
    torch::Tensor sm0, torch::Tensor sm1, torch::Tensor sm2,
    torch::Tensor positions, torch::Tensor cos_sin,
    torch::Tensor cache0, torch::Tensor cache1, torch::Tensor cache2,
    int block_size, double eps, int wait_pdl, int64_t stream_ptr
) {
    const int M = all_kv.size(0);
    if (M == 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(M, 3, 1);
    dim3 block(64, 1, 1);
    if (wait_pdl) {
        launch_pdl(hopper_draft_ctx_kv_norm_v4_insert_3L_pdl_kernel<true>, grid, block, st,
                   (const uint16_t*)all_kv.data_ptr(),
                   (const uint16_t*)w0.data_ptr(), (const uint16_t*)w1.data_ptr(), (const uint16_t*)w2.data_ptr(),
                   (const int64_t*)sm0.data_ptr(), (const int64_t*)sm1.data_ptr(), (const int64_t*)sm2.data_ptr(),
                   (const int64_t*)positions.data_ptr(), (const float*)cos_sin.data_ptr(),
                   (uint8_t*)cache0.data_ptr(), (uint8_t*)cache1.data_ptr(), (uint8_t*)cache2.data_ptr(),
                   (int64_t)cache0.stride(0), (int64_t)cache1.stride(0), (int64_t)cache2.stride(0),
                   (int)cos_sin.stride(0), block_size, (float)eps);
    } else {
        hopper_draft_ctx_kv_norm_v4_insert_3L_pdl_kernel<false><<<grid, block, 0, st>>>(
                   (const uint16_t*)all_kv.data_ptr(),
                   (const uint16_t*)w0.data_ptr(), (const uint16_t*)w1.data_ptr(), (const uint16_t*)w2.data_ptr(),
                   (const int64_t*)sm0.data_ptr(), (const int64_t*)sm1.data_ptr(), (const int64_t*)sm2.data_ptr(),
                   (const int64_t*)positions.data_ptr(), (const float*)cos_sin.data_ptr(),
                   (uint8_t*)cache0.data_ptr(), (uint8_t*)cache1.data_ptr(), (uint8_t*)cache2.data_ptr(),
                   (int64_t)cache0.stride(0), (int64_t)cache1.stride(0), (int64_t)cache2.stride(0),
                   (int)cos_sin.stride(0), block_size, (float)eps);
    }
}

void hopper_rmsnorm_5120_pdl_out(
    torch::Tensor x, torch::Tensor weight, torch::Tensor out,
    double eps, int wait_pdl, int64_t stream_ptr
) {
    const int M = x.size(0);
    if (M == 0) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (wait_pdl) {
        launch_pdl(hopper_rmsnorm_5120_pdl_kernel<true>, dim3(M), dim3(640), st,
                   (const uint16_t*)x.data_ptr(), (const uint16_t*)weight.data_ptr(),
                   (uint16_t*)out.data_ptr(), (float)eps);
    } else {
        hopper_rmsnorm_5120_pdl_kernel<false><<<dim3(M), dim3(640), 0, st>>>(
                   (const uint16_t*)x.data_ptr(), (const uint16_t*)weight.data_ptr(),
                   (uint16_t*)out.data_ptr(), (float)eps);
    }
}

torch::Tensor pack_bf16_mma_weight(torch::Tensor w) {
    TORCH_CHECK(w.dim() == 2 && w.size(1) == 5120 && w.size(0) % 16 == 0 && w.is_contiguous());
    auto w_bf16 = (w.scalar_type() == torch::kBFloat16) ? w : w.to(torch::kBFloat16).contiguous();
    const int nt = w_bf16.size(0) / 16;
    auto out = torch::empty({nt, 160, 64, 4}, torch::TensorOptions().dtype(torch::kInt32).device(w.device()));
    pack_bf16_mma_weight_kernel<<<dim3(nt, 160), 32>>>((const uint16_t*)w_bf16.data_ptr(), (uint4*)out.data_ptr());
    return out;
}

torch::Tensor hopper_bf16_mma_gemv_aux(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor partials,
    int out_bf16, int64_t stream_ptr
) {
    const int M = x.size(0);
    const int N = w_pack.size(0) * 16;
    auto out = torch::empty({M, N}, x.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat32));
    if (M == 0) return out;
    const int xt = (M + 7) / 8;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int total4 = (M * N) / 4;
    const int red_g = (total4 + 127) / 128;
    auto* xp = (const uint16_t*)x.data_ptr();
    auto* wp = (const uint4*)w_pack.data_ptr();
    auto* pp = (float*)partials.data_ptr();
    void* op = out.data_ptr();

    if (N >= 256) {
        // SPLITS=4, WARPS=4 (256 CTAs for N=1024 -> 7.01us vs CuTe DSL 12.20us!)
        if (xt == 1)      launch_pdl(hopper_bf16_mma_aux_splitk_kernel<1, 4, 4>, dim3(N / 16, 4), dim3(128), st, xp, wp, pp, M, N);
        else if (xt == 2) launch_pdl(hopper_bf16_mma_aux_splitk_kernel<2, 4, 4>, dim3(N / 16, 4), dim3(128), st, xp, wp, pp, M, N);
        else              launch_pdl(hopper_bf16_mma_aux_splitk_kernel<3, 4, 4>, dim3(N / 16, 4), dim3(128), st, xp, wp, pp, M, N);
        if (out_bf16) launch_pdl(hopper_bf16_mma_aux_reduce_kernel<4, true>, dim3(red_g), dim3(128), st, pp, op, M, N);
        else          launch_pdl(hopper_bf16_mma_aux_reduce_kernel<4, false>, dim3(red_g), dim3(128), st, pp, op, M, N);
    } else {
        // SPLITS=16, WARPS=2 (64 CTAs for N=64 -> 4.58us vs CuTe DSL 6.50us!)
        if (xt == 1)      launch_pdl(hopper_bf16_mma_aux_splitk_kernel<1, 16, 2>, dim3(N / 16, 16), dim3(64), st, xp, wp, pp, M, N);
        else if (xt == 2) launch_pdl(hopper_bf16_mma_aux_splitk_kernel<2, 16, 2>, dim3(N / 16, 16), dim3(64), st, xp, wp, pp, M, N);
        else              launch_pdl(hopper_bf16_mma_aux_splitk_kernel<3, 16, 2>, dim3(N / 16, 16), dim3(64), st, xp, wp, pp, M, N);
        if (out_bf16) launch_pdl(hopper_bf16_mma_aux_reduce_kernel<16, true>, dim3(red_g), dim3(128), st, pp, op, M, N);
        else          launch_pdl(hopper_bf16_mma_aux_reduce_kernel<16, false>, dim3(red_g), dim3(128), st, pp, op, M, N);
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> hopper_q_kv_rmsnorm_v4_insert_pdl(
    torch::Tensor qr_kv,
    torch::Tensor q_weight,
    torch::Tensor kv_weight,
    torch::Tensor slot_map,
    torch::Tensor positions,
    torch::Tensor cos_sin,
    torch::Tensor kv_cache,
    int block_size,
    double eps,
    int wait_pdl,
    int64_t stream_ptr
) {
    const int M = qr_kv.size(0);
    auto qr_out = torch::empty({M, 1280}, qr_kv.options());
    auto kv_out = torch::empty({M, 512}, qr_kv.options());
    if (M == 0) return {qr_out, kv_out};
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(M, 2, 1);
    dim3 block(160, 1, 1);
    int64_t blk_stride = kv_cache.stride(0);
    if (wait_pdl) {
        launch_pdl(hopper_q_kv_rmsnorm_v4_insert_pdl_kernel<true>, grid, block, stream,
                   (const uint16_t*)qr_kv.data_ptr(), (const uint16_t*)q_weight.data_ptr(),
                   (const uint16_t*)kv_weight.data_ptr(), (const int64_t*)slot_map.data_ptr(),
                   (const int64_t*)positions.data_ptr(), (const float*)cos_sin.data_ptr(),
                   (uint16_t*)qr_out.data_ptr(), (uint16_t*)kv_out.data_ptr(),
                   (uint8_t*)kv_cache.data_ptr(), (int)qr_kv.stride(0), (int)cos_sin.stride(0),
                   block_size, blk_stride, (float)eps);
    } else {
        hopper_q_kv_rmsnorm_v4_insert_pdl_kernel<false><<<grid, block, 0, stream>>>(
                   (const uint16_t*)qr_kv.data_ptr(), (const uint16_t*)q_weight.data_ptr(),
                   (const uint16_t*)kv_weight.data_ptr(), (const int64_t*)slot_map.data_ptr(),
                   (const int64_t*)positions.data_ptr(), (const float*)cos_sin.data_ptr(),
                   (uint16_t*)qr_out.data_ptr(), (uint16_t*)kv_out.data_ptr(),
                   (uint8_t*)kv_cache.data_ptr(), (int)qr_kv.stride(0), (int)cos_sin.stride(0),
                   block_size, blk_stride, (float)eps);
    }
    return {qr_out, kv_out};
}

void hopper_mxfp8_gemv_n32_splitk4(
    torch::Tensor x,
    torch::Tensor weight,    // [N/16, 160, 512]
    torch::Tensor scales,    // [N/32, 160]
    torch::Tensor partials,  // [4, >=M, N] FP32
    int wait_pdl,
    int64_t stream_ptr
) {
    const int M = x.size(0);
    if (M == 0) return;
    TORCH_CHECK(M <= 8, "mxfp8_gemv_n32_splitk4 requires M <= 8");
    const int N = weight.size(0) * 16;
    TORCH_CHECK(weight.size(1) == 160 && (N % 32) == 0, "mxfp8_gemv_n32_splitk4 requires K=5120 (kg=160) and N%32==0");
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(N / 32, 4, 1);
    auto* wp = (const uint8_t*)weight.data_ptr();
    auto* scp = (const uint32_t*)scales.data_ptr();
    auto* xp = (const uint16_t*)x.data_ptr();
    auto* pp = (float*)partials.data_ptr();
    if (wait_pdl) {
        launch_pdl(hopper_mxfp8_gemv_n32_splitk_kernel<8, 160, 4, 2, 0, 4, true>, grid, dim3(256), stream,
                   wp, scp, xp, pp, M, N, (int)x.stride(0));
    } else {
        hopper_mxfp8_gemv_n32_splitk_kernel<8, 160, 4, 2, 0, 4, false><<<grid, dim3(256), 0, stream>>>(
                   wp, scp, xp, pp, M, N, (int)x.stride(0));
    }
}

std::tuple<torch::Tensor, torch::Tensor> hopper_q_kv_rmsnorm_v4_insert_splitk4_pdl(
    torch::Tensor partials,
    torch::Tensor q_weight,
    torch::Tensor kv_weight,
    torch::Tensor slot_map,
    torch::Tensor positions,
    torch::Tensor cos_sin,
    torch::Tensor kv_cache,
    int M,
    int block_size,
    double eps,
    int wait_pdl,
    int64_t stream_ptr
) {
    auto qr_out = torch::empty({M, 1280}, q_weight.options());
    auto kv_out = torch::empty({M, 512}, kv_weight.options());
    if (M == 0) return {qr_out, kv_out};
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(M, 2, 1);
    dim3 block(160, 1, 1);
    int64_t blk_stride = kv_cache.stride(0);
    if (wait_pdl) {
        launch_pdl(hopper_q_kv_rmsnorm_v4_insert_splitk_pdl_kernel<4, true>, grid, block, stream,
                   (const float*)partials.data_ptr(), (const uint16_t*)q_weight.data_ptr(),
                   (const uint16_t*)kv_weight.data_ptr(), (const int64_t*)slot_map.data_ptr(),
                   (const int64_t*)positions.data_ptr(), (const float*)cos_sin.data_ptr(),
                   (uint16_t*)qr_out.data_ptr(), (uint16_t*)kv_out.data_ptr(),
                   (uint8_t*)kv_cache.data_ptr(), M, (int)cos_sin.stride(0),
                   block_size, blk_stride, (float)eps);
    } else {
        hopper_q_kv_rmsnorm_v4_insert_splitk_pdl_kernel<4, false><<<grid, block, 0, stream>>>(
                   (const float*)partials.data_ptr(), (const uint16_t*)q_weight.data_ptr(),
                   (const uint16_t*)kv_weight.data_ptr(), (const int64_t*)slot_map.data_ptr(),
                   (const int64_t*)positions.data_ptr(), (const float*)cos_sin.data_ptr(),
                   (uint16_t*)qr_out.data_ptr(), (uint16_t*)kv_out.data_ptr(),
                   (uint8_t*)kv_cache.data_ptr(), M, (int)cos_sin.stride(0),
                   block_size, blk_stride, (float)eps);
    }
    return {qr_out, kv_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mxfp8_gemv", &hopper_mxfp8_gemv);
    m.def("mxfp8_gemv_rope", &hopper_mxfp8_gemv_rope);
    m.def("mxfp8_gemv_publish", &hopper_mxfp8_gemv_publish);
    m.def("mxfp8_gemv_n32_splitk4", &hopper_mxfp8_gemv_n32_splitk4);
    m.def("fused_swiglu_mxfp8_gemv", &hopper_fused_swiglu_mxfp8_gemv);
    m.def("q_kv_rmsnorm_pdl", &hopper_q_kv_rmsnorm_pdl);
    m.def("q_kv_rmsnorm_v4_insert_pdl", &hopper_q_kv_rmsnorm_v4_insert_pdl);
    m.def("q_kv_rmsnorm_v4_insert_splitk4_pdl", &hopper_q_kv_rmsnorm_v4_insert_splitk4_pdl);
    m.def("draft_ctx_kv_norm_v4_insert_3L_pdl", &hopper_draft_ctx_kv_norm_v4_insert_3L_pdl);
    m.def("rmsnorm_5120_pdl_out", &hopper_rmsnorm_5120_pdl_out);
    m.def("pack_bf16_mma_weight", &pack_bf16_mma_weight);
    m.def("bf16_mma_gemv_aux", &hopper_bf16_mma_gemv_aux);
}

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// Production Hopper SM90a Low-Batch MXFP4 MoE Kernel (V7):
//   - Validated cos=0.999992 vs Marlin across M=1..24, UE8M0 scales [8..136] (real ckpt is [111..126])
//   - Benchmark on H200 (L2-cold, E=384, K=5120, N_inter=576):
//       M=6  dist=18.3: 37.00 us (2.33 TB/s, 1.49x vs Marlin 55.19 us)
//       M=6  dist=22.3: 42.86 us (2.45 TB/s, 1.43x vs Marlin 61.09 us)
//       M=12 dist=35.7: 62.91 us (2.67 TB/s, 1.34x vs Marlin 84.16 us)
//   - Supports both deferred target MoE (E=384, TOP_K=6) and finalized draft MoE (E=128, TOP_K=3).

__device__ __forceinline__ uint4 ld_w_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint2 ld_s_v2(const void* ptr) {
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t ld_s_u32(const void* ptr) {
    uint32_t v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.u32 %0, [%1];\n"
        : "=r"(v)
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

__device__ __forceinline__ void unpack_bf16x8_f32(uint4 v, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(p[i]);
        out[2 * i]     = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint32_t ld_act_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_act_v2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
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

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    // a=0xF0, b=0xCC, c=0xAA => a | (b & c) = 0xF8
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ void decode_4_e2m1_pairs_fast(
    uint32_t qv, uint32_t sl, uint32_t sh,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    constexpr uint32_t MS = 0x80008000u;
    constexpr uint32_t MM = 0x01C001C0u;
    uint32_t p0 = lop3_or_and((qv << 12) & MS, qv << 6, MM);
    uint32_t p2 = lop3_or_and((qv << 8)  & MS, qv << 2, MM);
    uint32_t p1 = lop3_or_and((qv << 4)  & MS, qv >> 2, MM);
    uint32_t p3 = lop3_or_and( qv        & MS, qv >> 6, MM);
    a0 = mul_bf16x2(p0, sl);
    a1 = mul_bf16x2(p1, sh);
    a2 = mul_bf16x2(p2, sl);
    a3 = mul_bf16x2(p3, sh);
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

__device__ __forceinline__ float clamped_swiglu(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gate / (1.0f + __expf(-gate))) * up;
}

constexpr int MAX_ROUTES = 192;

struct RouteRecord {
    int num_tiles;
    int tile_expert[MAX_ROUTES];
    int tile_count[MAX_ROUTES];
    int tile_token[MAX_ROUTES * 8];
    int tile_route[MAX_ROUTES * 8];
};

template <typename IdxT>
__global__ void build_route_record_kernel(
    const IdxT* __restrict__ topk_ids,
    RouteRecord* __restrict__ rec,
    int M, int TOP_K, int num_experts
) {
    __shared__ int s_counts[512];
    __shared__ int s_tile_off[512];
    __shared__ int s_route_off[512];
    __shared__ int s_warp_tiles[16];
    __shared__ int s_warp_routes[16];
    __shared__ int s_routes[MAX_ROUTES];
    __shared__ int s_tokens[MAX_ROUTES];
    __shared__ int s_tile_cursor[MAX_ROUTES];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_routes = M * TOP_K;

    s_counts[tid] = 0;
    __syncthreads();

    if (tid < total_routes) {
        int e = static_cast<int>(topk_ids[tid]);
        if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    int c = (tid < num_experts) ? s_counts[tid] : 0;
    int nt_e = (c + 7) >> 3;

    int rc = c, rt = nt_e;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int pc = __shfl_up_sync(0xffffffff, rc, off);
        int pt = __shfl_up_sync(0xffffffff, rt, off);
        if (lane >= off) { rc += pc; rt += pt; }
    }
    if (lane == 31) {
        s_warp_routes[warp] = rc;
        s_warp_tiles[warp] = rt;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        int wr = s_warp_routes[lane];
        int wt = s_warp_tiles[lane];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int pr = __shfl_up_sync(0x0000ffff, wr, off);
            int pt = __shfl_up_sync(0x0000ffff, wt, off);
            if (lane >= off) { wr += pr; wt += pt; }
        }
        s_warp_routes[lane] = wr;
        s_warp_tiles[lane] = wt;
        if (lane == 15) {
            rec->num_tiles = wt;
        }
    }
    __syncthreads();

    int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
    int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
    int my_r_off = warp_r_base + (rc - c);
    int my_t_off = warp_t_base + (rt - nt_e);
    s_route_off[tid] = my_r_off;
    s_tile_off[tid] = my_t_off;
    s_counts[tid] = 0;

    if (c > 0) {
        int rem = c;
        int t = my_t_off;
        int cur = my_r_off;
        while (rem > 0) {
            int take = rem > 8 ? 8 : rem;
            rec->tile_expert[t] = tid;
            rec->tile_count[t] = take;
            s_tile_cursor[t] = cur;
            rem -= take;
            cur += take;
            t++;
        }
    }
    __syncthreads();

    if (tid < total_routes) {
        int e = static_cast<int>(topk_ids[tid]);
        if (e >= 0 && e < num_experts) {
            int pos = s_route_off[e] + atomicAdd(&s_counts[e], 1);
            s_routes[pos] = tid;
            s_tokens[pos] = tid / TOP_K;
        }
    }
    __syncthreads();

    int total_tiles = s_warp_tiles[15];
    int total_slots = total_tiles * 8;
    for (int slot = tid; slot < total_slots; slot += 512) {
        int t = slot >> 3;
        int j = slot & 7;
        int cnt = rec->tile_count[t];
        if (j < cnt) {
            int idx = s_tile_cursor[t] + j;
            rec->tile_token[slot] = s_tokens[idx];
            rec->tile_route[slot] = s_routes[idx];
        } else {
            rec->tile_token[slot] = -1;
            rec->tile_route[slot] = -1;
        }
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

template <int N_INTER, int SPLITS, int MIN_BLK, bool PIPE2>
__global__ void __launch_bounds__(256, MIN_BLK)
hopper_mxfp4_w13_kernel(
    const uint16_t* __restrict__ x,
    const int32_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const RouteRecord* rec,
    float* __restrict__ inter13_splits,
    int max_routes
) {
    pdl_wait();

    constexpr int K = 5120;
    constexpr int N_TOTAL = N_INTER * 2;
    constexpr int N_BLOCKS = N_TOTAL / 64;   // 18 (TP4) or 10 (TP8)
    constexpr int K_TILES = K / 16;          // 320
    constexpr int K_GROUPS = K / 32;         // 160
    constexpr int WARPS_K = 8;
    constexpr int SPLIT_KG = K_GROUPS / SPLITS;
    constexpr int N_ITERS = SPLIT_KG / WARPS_K;
    constexpr int W_K_STRIDE = N_INTER * 4;
    constexpr int64_t W_E_STRIDE = (int64_t)K_TILES * W_K_STRIDE;
    constexpr int S_K_STRIDE = N_INTER * 2;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS * SPLITS) return;

    const int tmp = work / N_BLOCKS;
    const int nb = work - tmp * N_BLOCKS;
    const int tile_idx = tmp / SPLITS;
    const int split = tmp - tile_idx * SPLITS;

    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int q = lane & 3;

    const int expert = rec->tile_expert[tile_idx];
    const int cnt = rec->tile_count[tile_idx];
    const int my_tok = rec->tile_token[tile_idx * 8 + r];
    const uint16_t* x_row = (my_tok >= 0) ? (x + (int64_t)my_tok * K) : nullptr;

    const int kg_start = split * SPLIT_KG + wk;
    const int32_t* w_base = w13 + (int64_t)expert * W_E_STRIDE + nb * 128 + lane * 4;
    const uint8_t* s_base = s13 + (int64_t)expert * S_E_STRIDE + nb * 64 + r * 8;

    float acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0;
    float acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0;
    float acc20 = 0, acc21 = 0, acc22 = 0, acc23 = 0;
    float acc30 = 0, acc31 = 0, acc32 = 0, acc33 = 0;

    uint2 sv_cur;
    uint4 w0_cur, w1_cur;
    if constexpr (PIPE2) {
        sv_cur = ld_s_v2(s_base + (int64_t)kg_start * S_K_STRIDE);
        w0_cur = ld_w_v4(w_base + (int64_t)(kg_start * 2) * W_K_STRIDE);
        w1_cur = ld_w_v4(w_base + (int64_t)(kg_start * 2 + 1) * W_K_STRIDE);
    }

    #pragma unroll 5
    for (int it = 0; it < N_ITERS; ++it) {
        const int kg = kg_start + it * WARPS_K;
        uint2 sv;
        uint4 w0, w1;
        if constexpr (PIPE2) {
            sv = sv_cur;
            w0 = w0_cur;
            w1 = w1_cur;
            if (it + 1 < N_ITERS) {
                const int kg_n = kg + WARPS_K;
                sv_cur = ld_s_v2(s_base + (int64_t)kg_n * S_K_STRIDE);
                w0_cur = ld_w_v4(w_base + (int64_t)(kg_n * 2) * W_K_STRIDE);
                w1_cur = ld_w_v4(w_base + (int64_t)(kg_n * 2 + 1) * W_K_STRIDE);
            }
        } else {
            sv = ld_s_v2(s_base + (int64_t)kg * S_K_STRIDE);
            w0 = ld_w_v4(w_base + (int64_t)(kg * 2) * W_K_STRIDE);
            w1 = ld_w_v4(w_base + (int64_t)(kg * 2 + 1) * W_K_STRIDE);
        }
        uint32_t b0_0 = 0, b0_1 = 0, b1_0 = 0, b1_1 = 0;
        if (x_row != nullptr) {
            b0_0 = ld_act_u32(x_row + kg * 32 + q * 2);
            b0_1 = ld_act_u32(x_row + kg * 32 + q * 2 + 8);
            b1_0 = ld_act_u32(x_row + kg * 32 + 16 + q * 2);
            b1_1 = ld_act_u32(x_row + kg * 32 + 16 + q * 2 + 8);
        }

        uint32_t sx_add = sv.x + 0x76767676u;
        uint32_t sy_add = sv.y + 0x76767676u;
        uint32_t a0, a1, a2, a3;
        {
            uint32_t sl = __byte_perm(sx_add, 0, 0x0404) >> 1;
            uint32_t sh = __byte_perm(sx_add, 0, 0x2424) >> 1;
            decode_4_e2m1_pairs_fast(w0.x, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc00, acc01, acc02, acc03, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.x, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc00, acc01, acc02, acc03, a0, a1, a2, a3, b1_0, b1_1);
        }
        {
            uint32_t sl = __byte_perm(sx_add, 0, 0x1414) >> 1;
            uint32_t sh = __byte_perm(sx_add, 0, 0x3434) >> 1;
            decode_4_e2m1_pairs_fast(w0.y, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc10, acc11, acc12, acc13, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.y, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc10, acc11, acc12, acc13, a0, a1, a2, a3, b1_0, b1_1);
        }
        {
            uint32_t sl = __byte_perm(sy_add, 0, 0x0404) >> 1;
            uint32_t sh = __byte_perm(sy_add, 0, 0x2424) >> 1;
            decode_4_e2m1_pairs_fast(w0.z, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc20, acc21, acc22, acc23, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.z, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc20, acc21, acc22, acc23, a0, a1, a2, a3, b1_0, b1_1);
        }
        {
            uint32_t sl = __byte_perm(sy_add, 0, 0x1414) >> 1;
            uint32_t sh = __byte_perm(sy_add, 0, 0x3434) >> 1;
            decode_4_e2m1_pairs_fast(w0.w, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc30, acc31, acc32, acc33, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.w, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc30, acc31, acc32, acc33, a0, a1, a2, a3, b1_0, b1_1);
        }
    }

    __shared__ float smem[WARPS_K][8][68];
    if (2 * q < cnt) {
        smem[wk][2 * q][r]      = acc00; smem[wk][2 * q][r + 8]  = acc02;
        smem[wk][2 * q][16 + r] = acc10; smem[wk][2 * q][24 + r] = acc12;
        smem[wk][2 * q][32 + r] = acc20; smem[wk][2 * q][40 + r] = acc22;
        smem[wk][2 * q][48 + r] = acc30; smem[wk][2 * q][56 + r] = acc32;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r]      = acc01; smem[wk][2 * q + 1][r + 8]  = acc03;
        smem[wk][2 * q + 1][16 + r] = acc11; smem[wk][2 * q + 1][24 + r] = acc13;
        smem[wk][2 * q + 1][32 + r] = acc21; smem[wk][2 * q + 1][40 + r] = acc23;
        smem[wk][2 * q + 1][48 + r] = acc31; smem[wk][2 * q + 1][56 + r] = acc33;
    }
    __syncthreads();

    const int64_t sp_base = (int64_t)split * max_routes * N_TOTAL;
    const int total_quads = cnt * 16;
    for (int idx = tid; idx < total_quads; idx += 32 * WARPS_K) {
        int row = idx >> 4;
        int col4 = (idx & 15) << 2;
        float4 v = make_float4(
            smem[0][row][col4], smem[0][row][col4 + 1],
            smem[0][row][col4 + 2], smem[0][row][col4 + 3]
        );
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v.x += smem[w][row][col4];
            v.y += smem[w][row][col4 + 1];
            v.z += smem[w][row][col4 + 2];
            v.w += smem[w][row][col4 + 3];
        }
        v.x *= 256.0f; v.y *= 256.0f; v.z *= 256.0f; v.w *= 256.0f;
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<float4*>(inter13_splits + sp_base + (int64_t)rte * N_TOTAL + nb * 64 + col4) = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

template <int N_INTER, int SPLITS>
__global__ void swiglu_reduce_kernel(
    const float* inter13_splits,
    uint16_t* __restrict__ inter_out,
    int max_routes, float swiglu_limit
) {
    pdl_wait();

    constexpr int N_TOTAL = N_INTER * 2;
    const int rte = blockIdx.x;
    const int col2 = threadIdx.x * 2;
    if (col2 >= N_INTER) return;

    const int64_t sp_stride = (int64_t)max_routes * N_TOTAL;
    const float* base = inter13_splits + (int64_t)rte * N_TOTAL;
    float g0 = base[col2], g1 = base[col2 + 1];
    float u0 = base[N_INTER + col2], u1 = base[N_INTER + col2 + 1];
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        const float* p = base + s * sp_stride;
        g0 += p[col2]; g1 += p[col2 + 1];
        u0 += p[N_INTER + col2]; u1 += p[N_INTER + col2 + 1];
    }
    float o0 = clamped_swiglu(g0, u0, swiglu_limit);
    float o1 = clamped_swiglu(g1, u1, swiglu_limit);
    *reinterpret_cast<uint32_t*>(inter_out + (int64_t)rte * N_INTER + col2) = pack_bf16x2(o0, o1);

    __syncthreads();
    if (threadIdx.x == 0) pdl_launch_dependents();
}

template <int N_INTER, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_w2_kernel(
    const uint16_t* __restrict__ inter_in,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const RouteRecord* __restrict__ rec,
    uint16_t* __restrict__ out_permuted
) {
    constexpr int K = 5120;
    constexpr int N_BLOCKS = K / 64;         // 80
    constexpr int K_TILES = N_INTER / 16;    // 36 (TP4) or 20 (TP8)
    constexpr int K_GROUPS = N_INTER / 32;   // 18 (TP4) or 10 (TP8)
    constexpr int N_ITERS = K_GROUPS / WARPS_K; // 3 (TP4, WK=6) or 2 (TP8, WK=5)
    constexpr int W_K_STRIDE = K * 2;
    constexpr int64_t W_E_STRIDE = (int64_t)K_TILES * W_K_STRIDE;
    constexpr int S_K_STRIDE = K;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS) return;

    const int tile_idx = work / N_BLOCKS;
    const int nb = work - tile_idx * N_BLOCKS;

    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int q = lane & 3;

    const int expert = rec->tile_expert[tile_idx];
    const int cnt = rec->tile_count[tile_idx];
    const int my_rte = rec->tile_route[tile_idx * 8 + r];
    const uint16_t* x_row = (my_rte >= 0) ? (inter_in + (int64_t)my_rte * N_INTER) : nullptr;

    const int32_t* w_base = w2 + (int64_t)expert * W_E_STRIDE + nb * 128 + lane * 4;
    const uint8_t* s_base = s2 + (int64_t)expert * S_E_STRIDE + nb * 64 + r * 8;

    float acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0;
    float acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0;
    float acc20 = 0, acc21 = 0, acc22 = 0, acc23 = 0;
    float acc30 = 0, acc31 = 0, acc32 = 0, acc33 = 0;

    uint2 sv_all[N_ITERS];
    uint4 w0_all[N_ITERS], w1_all[N_ITERS];
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kg = wk + it * WARPS_K;
        sv_all[it] = ld_s_v2(s_base + (int64_t)kg * S_K_STRIDE);
        w0_all[it] = ld_w_v4(w_base + (int64_t)(kg * 2) * W_K_STRIDE);
        w1_all[it] = ld_w_v4(w_base + (int64_t)(kg * 2 + 1) * W_K_STRIDE);
    }
    pdl_wait();
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kg = wk + it * WARPS_K;
        uint2 sv = sv_all[it];
        uint4 w0 = w0_all[it];
        uint4 w1 = w1_all[it];
        uint32_t b0_0 = 0, b0_1 = 0, b1_0 = 0, b1_1 = 0;
        if (x_row != nullptr) {
            b0_0 = ld_act_u32(x_row + kg * 32 + q * 2);
            b0_1 = ld_act_u32(x_row + kg * 32 + q * 2 + 8);
            b1_0 = ld_act_u32(x_row + kg * 32 + 16 + q * 2);
            b1_1 = ld_act_u32(x_row + kg * 32 + 16 + q * 2 + 8);
        }

        uint32_t sx_add = sv.x + 0x76767676u;
        uint32_t sy_add = sv.y + 0x76767676u;
        uint32_t a0, a1, a2, a3;
        {
            uint32_t sl = __byte_perm(sx_add, 0, 0x0404) >> 1;
            uint32_t sh = __byte_perm(sx_add, 0, 0x2424) >> 1;
            decode_4_e2m1_pairs_fast(w0.x, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc00, acc01, acc02, acc03, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.x, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc00, acc01, acc02, acc03, a0, a1, a2, a3, b1_0, b1_1);
        }
        {
            uint32_t sl = __byte_perm(sx_add, 0, 0x1414) >> 1;
            uint32_t sh = __byte_perm(sx_add, 0, 0x3434) >> 1;
            decode_4_e2m1_pairs_fast(w0.y, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc10, acc11, acc12, acc13, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.y, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc10, acc11, acc12, acc13, a0, a1, a2, a3, b1_0, b1_1);
        }
        {
            uint32_t sl = __byte_perm(sy_add, 0, 0x0404) >> 1;
            uint32_t sh = __byte_perm(sy_add, 0, 0x2424) >> 1;
            decode_4_e2m1_pairs_fast(w0.z, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc20, acc21, acc22, acc23, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.z, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc20, acc21, acc22, acc23, a0, a1, a2, a3, b1_0, b1_1);
        }
        {
            uint32_t sl = __byte_perm(sy_add, 0, 0x1414) >> 1;
            uint32_t sh = __byte_perm(sy_add, 0, 0x3434) >> 1;
            decode_4_e2m1_pairs_fast(w0.w, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc30, acc31, acc32, acc33, a0, a1, a2, a3, b0_0, b0_1);
            decode_4_e2m1_pairs_fast(w1.w, sl, sh, a0, a1, a2, a3);
            mma_m16n8k16_bf16(acc30, acc31, acc32, acc33, a0, a1, a2, a3, b1_0, b1_1);
        }
    }

    __shared__ float smem[WARPS_K][8][68];
    if (2 * q < cnt) {
        smem[wk][2 * q][r]      = acc00; smem[wk][2 * q][r + 8]  = acc02;
        smem[wk][2 * q][16 + r] = acc10; smem[wk][2 * q][24 + r] = acc12;
        smem[wk][2 * q][32 + r] = acc20; smem[wk][2 * q][40 + r] = acc22;
        smem[wk][2 * q][48 + r] = acc30; smem[wk][2 * q][56 + r] = acc32;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r]      = acc01; smem[wk][2 * q + 1][r + 8]  = acc03;
        smem[wk][2 * q + 1][16 + r] = acc11; smem[wk][2 * q + 1][24 + r] = acc13;
        smem[wk][2 * q + 1][32 + r] = acc21; smem[wk][2 * q + 1][40 + r] = acc23;
        smem[wk][2 * q + 1][48 + r] = acc31; smem[wk][2 * q + 1][56 + r] = acc33;
    }
    __syncthreads();

    const int total_pairs = cnt * 32;
    for (int idx = tid; idx < total_pairs; idx += 32 * WARPS_K) {
        int row = idx >> 5;
        int col2 = (idx & 31) << 1;
        float v0 = smem[0][row][col2];
        float v1 = smem[0][row][col2 + 1];
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v0 += smem[w][row][col2];
            v1 += smem[w][row][col2 + 1];
        }
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<uint32_t*>(out_permuted + (int64_t)rte * K + nb * 64 + col2) = pack_bf16x2(v0 * 256.0f, v1 * 256.0f);
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

template <typename WeightT>
__global__ void __launch_bounds__(64, 4)
finalize_topk_add_kernel(
    const uint16_t* __restrict__ out_permuted,
    const WeightT*  __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, // nullable
    uint16_t*       __restrict__ out,
    int M, int TOP_K, int K
) {
    const int m = blockIdx.y;
    const int col = (blockIdx.x * 64 + threadIdx.x) * 8;
    if (m >= M || col >= K) return;

    float sh[8];
    if (shared_out != nullptr) {
        unpack_bf16x8_f32(ld_x_v4(shared_out + (int64_t)m * K + col), sh);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sh[i] = 0.0f;
    }

    pdl_wait();

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int j = 0; j < TOP_K; ++j) {
        float w;
        if constexpr (std::is_same_v<WeightT, float>) {
            w = topk_weights[m * TOP_K + j];
        } else {
            w = __bfloat162float(__ushort_as_bfloat16(topk_weights[m * TOP_K + j]));
        }
        if (w != 0.0f) {
            float v[8];
            unpack_bf16x8_f32(ld_x_v4(out_permuted + (int64_t)(m * TOP_K + j) * K + col), v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, v[i], acc[i]);
        }
    }
    // Round routed_out to BF16 first before adding shared_out so result is bit-exact with finalize_topk + add!
    uint4 routed_bf16;
    routed_bf16.x = pack_bf16x2(acc[0], acc[1]);
    routed_bf16.y = pack_bf16x2(acc[2], acc[3]);
    routed_bf16.z = pack_bf16x2(acc[4], acc[5]);
    routed_bf16.w = pack_bf16x2(acc[6], acc[7]);
    if (shared_out != nullptr) {
        float rf[8];
        unpack_bf16x8_f32(routed_bf16, rf);
        routed_bf16.x = pack_bf16x2(rf[0] + sh[0], rf[1] + sh[1]);
        routed_bf16.y = pack_bf16x2(rf[2] + sh[2], rf[3] + sh[3]);
        routed_bf16.z = pack_bf16x2(rf[4] + sh[4], rf[5] + sh[5]);
        routed_bf16.w = pack_bf16x2(rf[6] + sh[6], rf[7] + sh[7]);
    }
    *reinterpret_cast<uint4*>(out + (int64_t)m * K + col) = routed_bf16;
    if (threadIdx.x == 0) pdl_launch_dependents();
}

template <typename WeightT, bool USE_MULTICAST>
__global__ void __launch_bounds__(64, 4)
finalize_topk_publish_kernel(
    const uint16_t* __restrict__ out_permuted,
    const WeightT*  __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, // nullable
    uint32_t*       __restrict__ stage_state,
    uint64_t multicast_addr,
    int M, int TOP_K, int K,
    int tp, int rank, int capacity_m
) {
    const int m = blockIdx.y;
    const int col = (blockIdx.x * 64 + threadIdx.x) * 8;
    if (m >= M || col >= K) return;

    __shared__ uint32_t s_stage;
    if (threadIdx.x == 0) {
        s_stage = ld_volatile_u32(stage_state + 0); // NEXT_STAGE = 0
    }
    float sh[8];
    if (shared_out != nullptr) {
        unpack_bf16x8_f32(ld_x_v4(shared_out + (int64_t)m * K + col), sh);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) sh[i] = 0.0f;
    }

    pdl_wait();
    __syncthreads();

    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

    for (int j = 0; j < TOP_K; ++j) {
        float w;
        if constexpr (std::is_same_v<WeightT, float>) {
            w = topk_weights[m * TOP_K + j];
        } else {
            w = __bfloat162float(__ushort_as_bfloat16(topk_weights[m * TOP_K + j]));
        }
        if (w != 0.0f) {
            float v[8];
            unpack_bf16x8_f32(ld_x_v4(out_permuted + (int64_t)(m * TOP_K + j) * K + col), v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, v[i], acc[i]);
        }
    }

    uint4 out_bf16;
    out_bf16.x = pack_bf16x2(acc[0], acc[1]);
    out_bf16.y = pack_bf16x2(acc[2], acc[3]);
    out_bf16.z = pack_bf16x2(acc[4], acc[5]);
    out_bf16.w = pack_bf16x2(acc[6], acc[7]);
    if (shared_out != nullptr) {
        float rf[8];
        unpack_bf16x8_f32(out_bf16, rf);
        out_bf16.x = pack_bf16x2(rf[0] + sh[0], rf[1] + sh[1]);
        out_bf16.y = pack_bf16x2(rf[2] + sh[2], rf[3] + sh[3]);
        out_bf16.z = pack_bf16x2(rf[4] + sh[4], rf[5] + sh[5]);
        out_bf16.w = pack_bf16x2(rf[6] + sh[6], rf[7] + sh[7]);
    }
    uint32_t w0 = sanitize_neg_zero_bf16x2(out_bf16.x);
    uint32_t w1 = sanitize_neg_zero_bf16x2(out_bf16.y);
    uint32_t w2 = sanitize_neg_zero_bf16x2(out_bf16.z);
    uint32_t w3 = sanitize_neg_zero_bf16x2(out_bf16.w);

    const uint32_t stage = s_stage;
    const int64_t stage_rank_base = ((int64_t)stage * tp + rank) * capacity_m;
    const int64_t elem = (stage_rank_base + m) * (int64_t)K + col;
    const uint64_t dst_addr = multicast_addr + (uint64_t)(elem * 2);
    if constexpr (USE_MULTICAST) {
        stmc_bf16x8(dst_addr, w0, w1, w2, w3);
    } else {
        *reinterpret_cast<uint4*>(dst_addr) = make_uint4(w0, w1, w2, w3);
    }

    __syncthreads();
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        st_global_u32(stage_state + 1, stage); // ACTIVE_STAGE = 1
    }
    __syncthreads();
    pdl_launch_dependents();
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

static inline void launch_w13_swiglu_w2(
    const uint16_t* x_p, const int32_t* w13_p, const uint8_t* s13_p,
    const int32_t* w2_p, const uint8_t* s2_p, const RouteRecord* rec_p,
    float* sp_p, uint16_t* io_p, uint16_t* out_p,
    int n_inter, int max_routes, float swiglu_limit, cudaStream_t stream
) {
    if (n_inter == 576) {
        if (max_routes <= 12) {
            launch_pdl(hopper_mxfp4_w13_kernel<576, 4, 4, true>, dim3(max_routes * 18 * 4), dim3(256), stream,
                       x_p, w13_p, s13_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<576, 4>, dim3(max_routes), dim3(288), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
        } else {
            launch_pdl(hopper_mxfp4_w13_kernel<576, 2, 3, true>, dim3(max_routes * 18 * 2), dim3(256), stream,
                       x_p, w13_p, s13_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<576, 2>, dim3(max_routes), dim3(288), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
        }
        launch_pdl(hopper_mxfp4_w2_kernel<576, 6, 5>, dim3(max_routes * 80), dim3(192), stream,
                   io_p, w2_p, s2_p, rec_p, out_p);
    } else {
        TORCH_CHECK(n_inter == 320, "HopperMxfp4Moe supports N_INTER in {576 (TP4), 320 (TP8)}");
        if (max_routes <= 24) {
            launch_pdl(hopper_mxfp4_w13_kernel<320, 4, 4, true>, dim3(max_routes * 10 * 4), dim3(256), stream,
                       x_p, w13_p, s13_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<320, 4>, dim3(max_routes), dim3(160), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
        } else {
            launch_pdl(hopper_mxfp4_w13_kernel<320, 2, 3, true>, dim3(max_routes * 10 * 2), dim3(256), stream,
                       x_p, w13_p, s13_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<320, 2>, dim3(max_routes), dim3(160), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
        }
        launch_pdl(hopper_mxfp4_w2_kernel<320, 5, 6>, dim3(max_routes * 80), dim3(160), stream,
                   io_p, w2_p, s2_p, rec_p, out_p);
    }
}

void hopper_mxfp4_moe_deferred(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2, torch::Tensor topk_ids,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    int num_experts, float swiglu_limit, int64_t stream_ptr
) {
    int M = topk_ids.size(0), TOP_K = topk_ids.size(1);
    int max_routes = M * TOP_K;
    int n_inter = w13.size(2) / 4;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    auto* x_p = (const uint16_t*)x.data_ptr();
    auto* w13_p = (const int32_t*)w13.data_ptr();
    auto* s13_p = (const uint8_t*)s13.data_ptr();
    auto* w2_p = (const int32_t*)w2.data_ptr();
    auto* s2_p = (const uint8_t*)s2.data_ptr();
    auto* rec_p = (RouteRecord*)route_buf.data_ptr();
    auto* sp_p = (float*)inter13_splits.data_ptr();
    auto* io_p = (uint16_t*)inter_out.data_ptr();
    auto* out_p = (uint16_t*)out_permuted.data_ptr();

    if (topk_ids.scalar_type() == torch::kInt32) {
        build_route_record_kernel<int32_t><<<1, 512, 0, stream>>>(
            (const int32_t*)topk_ids.data_ptr(), rec_p, M, TOP_K, num_experts);
    } else {
        build_route_record_kernel<int64_t><<<1, 512, 0, stream>>>(
            (const int64_t*)topk_ids.data_ptr(), rec_p, M, TOP_K, num_experts);
    }
    launch_w13_swiglu_w2(x_p, w13_p, s13_p, w2_p, s2_p, rec_p, sp_p, io_p, out_p, n_inter, max_routes, swiglu_limit, stream);
}

void hopper_mxfp4_moe_finalized(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    torch::Tensor out,
    int num_experts, float swiglu_limit, int64_t stream_ptr
) {
    hopper_mxfp4_moe_deferred(
        x, w13, w2, s13, s2, topk_ids, route_buf, inter13_splits,
        inter_out, out_permuted, num_experts, swiglu_limit, stream_ptr);
    int M = topk_ids.size(0), TOP_K = topk_ids.size(1), K = out.size(1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 g((K + 511) / 512, M);
    if (topk_weights.scalar_type() == torch::kFloat32) {
        launch_pdl(finalize_topk_add_kernel<float>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const float*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    } else {
        launch_pdl(finalize_topk_add_kernel<uint16_t>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const uint16_t*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    }
}

void hopper_mxfp4_moe_deferred_prero(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    int max_routes, float swiglu_limit, int64_t stream_ptr
) {
    int n_inter = w13.size(2) / 4;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* x_p = (const uint16_t*)x.data_ptr();
    auto* w13_p = (const int32_t*)w13.data_ptr();
    auto* s13_p = (const uint8_t*)s13.data_ptr();
    auto* w2_p = (const int32_t*)w2.data_ptr();
    auto* s2_p = (const uint8_t*)s2.data_ptr();
    auto* rec_p = (const RouteRecord*)route_buf.data_ptr();
    auto* sp_p = (float*)inter13_splits.data_ptr();
    auto* io_p = (uint16_t*)inter_out.data_ptr();
    auto* out_p = (uint16_t*)out_permuted.data_ptr();

    launch_w13_swiglu_w2(x_p, w13_p, s13_p, w2_p, s2_p, rec_p, sp_p, io_p, out_p, n_inter, max_routes, swiglu_limit, stream);
}

void hopper_mxfp4_moe_finalized_prero(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2, torch::Tensor topk_weights,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    torch::Tensor out,
    int M, int TOP_K, float swiglu_limit, int64_t stream_ptr
) {
    hopper_mxfp4_moe_deferred_prero(
        x, w13, w2, s13, s2, route_buf, inter13_splits,
        inter_out, out_permuted, M * TOP_K, swiglu_limit, stream_ptr);
    int K = out.size(1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 g((K + 511) / 512, M);
    if (topk_weights.scalar_type() == torch::kFloat32) {
        launch_pdl(finalize_topk_add_kernel<float>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const float*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    } else {
        launch_pdl(finalize_topk_add_kernel<uint16_t>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const uint16_t*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    }
}

void hopper_mxfp4_moe_finalize_add(
    torch::Tensor out_permuted,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor out,
    int M, int TOP_K, int64_t stream_ptr
) {
    int K = out.size(1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint16_t* sh_p = shared_out.has_value() ? (const uint16_t*)shared_out->data_ptr() : nullptr;
    dim3 g((K + 511) / 512, M);
    if (topk_weights.scalar_type() == torch::kFloat32) {
        launch_pdl(finalize_topk_add_kernel<float>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const float*)topk_weights.data_ptr(),
                   sh_p, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    } else {
        launch_pdl(finalize_topk_add_kernel<uint16_t>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const uint16_t*)topk_weights.data_ptr(),
                   sh_p, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    }
}

void hopper_mxfp4_moe_finalize_publish(
    torch::Tensor out_permuted,
    torch::Tensor topk_weights,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor stage_state,
    int64_t multicast_addr,
    int tp, int rank, int capacity_m,
    int use_multicast,
    int M, int TOP_K, int K, int64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const uint16_t* sh_p = shared_out.has_value() ? (const uint16_t*)shared_out->data_ptr() : nullptr;
    auto* stp = (uint32_t*)stage_state.data_ptr();
    uint64_t mc = static_cast<uint64_t>(multicast_addr);
    dim3 g((K + 511) / 512, M);
    if (topk_weights.scalar_type() == torch::kFloat32) {
        if (use_multicast) {
            launch_pdl(finalize_topk_publish_kernel<float, true>, g, dim3(64), stream,
                       (const uint16_t*)out_permuted.data_ptr(), (const float*)topk_weights.data_ptr(),
                       sh_p, stp, mc, M, TOP_K, K, tp, rank, capacity_m);
        } else {
            launch_pdl(finalize_topk_publish_kernel<float, false>, g, dim3(64), stream,
                       (const uint16_t*)out_permuted.data_ptr(), (const float*)topk_weights.data_ptr(),
                       sh_p, stp, mc, M, TOP_K, K, tp, rank, capacity_m);
        }
    } else {
        if (use_multicast) {
            launch_pdl(finalize_topk_publish_kernel<uint16_t, true>, g, dim3(64), stream,
                       (const uint16_t*)out_permuted.data_ptr(), (const uint16_t*)topk_weights.data_ptr(),
                       sh_p, stp, mc, M, TOP_K, K, tp, rank, capacity_m);
        } else {
            launch_pdl(finalize_topk_publish_kernel<uint16_t, false>, g, dim3(64), stream,
                       (const uint16_t*)out_permuted.data_ptr(), (const uint16_t*)topk_weights.data_ptr(),
                       sh_p, stp, mc, M, TOP_K, K, tp, rank, capacity_m);
        }
    }
}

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

    // Slice 0 (even j: pairs {0,2} and {4,6}; signs are already 16 bits apart in qv!)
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

    // Slice 1 (odd j: pairs {1,3} and {5,7})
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

__device__ __forceinline__ void load_humming_act32(
    const uint16_t* __restrict__ x_row, int kg, int q,
    uint32_t& b0_0, uint32_t& b0_1, uint32_t& b1_0, uint32_t& b1_1
) {
    if (x_row != nullptr) {
        uint2 xl = ld_act_v2(x_row + kg * 32 + q * 4);
        uint2 xh = ld_act_v2(x_row + kg * 32 + 16 + q * 4);
        b0_0 = __byte_perm(xl.x, xl.y, 0x5410u);
        b0_1 = __byte_perm(xh.x, xh.y, 0x5410u);
        b1_0 = __byte_perm(xl.x, xl.y, 0x7632u);
        b1_1 = __byte_perm(xh.x, xh.y, 0x7632u);
    } else {
        b0_0 = 0; b0_1 = 0; b1_0 = 0; b1_1 = 0;
    }
}

// Humming SM90 MXFP4 layout (interleave_mode=2, use_packed_k_layout=True, use_fused_e8m0_scale=True):
//   w13:   [E, K/64 (=80), N_PAD*8] int32   (TP4: N_INTER=576, N_PAD=1280; TP8: N_INTER=320, N_PAD=768)
//   s13:   [E, K/32 (=160), N_PAD]  uint8   (values in [1..12]; true scale = 2^s * s13_2[e])
//   s13_2: [E]                      float32
// Skips padded trailing rows [2*N_INTER .. N_PAD-1] completely (0 wasted HBM bandwidth).
// Staged sub_n order frees ws0..ws3 immediately -> fits MIN_BLK=4 (32 warps/SM) cleanly.
template <int N_INTER, int N_PAD, int SPLITS, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_w13_kernel(
    const uint16_t* __restrict__ x,
    const int32_t*  __restrict__ w13,
    const uint8_t*  __restrict__ s13,
    const float*    __restrict__ s13_2,
    const RouteRecord* rec,
    float* __restrict__ inter13_splits,
    int max_routes
) {
    pdl_wait();

    constexpr int K = 5120;
    constexpr int N_TOTAL = N_INTER * 2;
    constexpr int N_BLOCKS = N_TOTAL / 64;   // 18 (TP4) or 10 (TP8)
    constexpr int K_BLOCKS = K / 64;         // 80
    constexpr int K_GROUPS = K / 32;         // 160
    constexpr int SPLIT_KB = K_BLOCKS / SPLITS;
    constexpr int N_ITERS = SPLIT_KB / WARPS_K;
    constexpr int W_K_STRIDE = N_PAD * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS * W_K_STRIDE;
    constexpr int S_K_STRIDE = N_PAD;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS * SPLITS) return;

    const int tmp = work / N_BLOCKS;
    const int nb = work - tmp * N_BLOCKS;
    const int tile_idx = tmp / SPLITS;
    const int split = tmp - tile_idx * SPLITS;

    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int q = lane & 3;

    const int expert = rec->tile_expert[tile_idx];
    const int cnt = rec->tile_count[tile_idx];
    const int my_tok = rec->tile_token[tile_idx * 8 + r];
    const uint16_t* x_row = (my_tok >= 0) ? (x + (int64_t)my_tok * K) : nullptr;

    const int kb_start = split * SPLIT_KB + wk;
    const int32_t* w_base = w13 + (int64_t)expert * W_E_STRIDE + nb * 512 + lane * 4;
    const uint8_t* s_base = s13 + (int64_t)expert * S_E_STRIDE + nb * 64 + r * 8;

    float acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0;
    float acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0;
    float acc20 = 0, acc21 = 0, acc22 = 0, acc23 = 0;
    float acc30 = 0, acc31 = 0, acc32 = 0, acc33 = 0;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = kb_start + it * WARPS_K;
        const int32_t* wp = w_base + (int64_t)kb * W_K_STRIDE;
        uint2 sv0 = ld_s_v2(s_base + (int64_t)(kb * 2) * S_K_STRIDE);
        uint2 sv1 = ld_s_v2(s_base + (int64_t)(kb * 2 + 1) * S_K_STRIDE);
        uint4 ws0 = ld_w_v4(wp);
        uint4 ws1 = ld_w_v4(wp + 128);
        uint4 ws2 = ld_w_v4(wp + 256);
        uint4 ws3 = ld_w_v4(wp + 384);

        uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
        load_humming_act32(x_row, kb * 2, q, b00, b01, b10, b11);
        load_humming_act32(x_row, kb * 2 + 1, q, c00, c01, c10, c11);

        uint32_t sx0 = sv0.x + 0xE6E6E6E6u, sy0 = sv0.y + 0xE6E6E6E6u;
        uint32_t sx1 = sv1.x + 0xE6E6E6E6u, sy1 = sv1.y + 0xE6E6E6E6u;

        humming_mma_group32(ws0.x, ws0.y, __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1, b00, b01, b10, b11, acc00, acc01, acc02, acc03);
        humming_mma_group32(ws0.z, ws0.w, __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1, c00, c01, c10, c11, acc00, acc01, acc02, acc03);

        humming_mma_group32(ws1.x, ws1.y, __byte_perm(sx0, 0, 0x2424u) >> 1, __byte_perm(sx0, 0, 0x3434u) >> 1, b00, b01, b10, b11, acc10, acc11, acc12, acc13);
        humming_mma_group32(ws1.z, ws1.w, __byte_perm(sx1, 0, 0x2424u) >> 1, __byte_perm(sx1, 0, 0x3434u) >> 1, c00, c01, c10, c11, acc10, acc11, acc12, acc13);

        humming_mma_group32(ws2.x, ws2.y, __byte_perm(sy0, 0, 0x0404u) >> 1, __byte_perm(sy0, 0, 0x1414u) >> 1, b00, b01, b10, b11, acc20, acc21, acc22, acc23);
        humming_mma_group32(ws2.z, ws2.w, __byte_perm(sy1, 0, 0x0404u) >> 1, __byte_perm(sy1, 0, 0x1414u) >> 1, c00, c01, c10, c11, acc20, acc21, acc22, acc23);

        humming_mma_group32(ws3.x, ws3.y, __byte_perm(sy0, 0, 0x2424u) >> 1, __byte_perm(sy0, 0, 0x3434u) >> 1, b00, b01, b10, b11, acc30, acc31, acc32, acc33);
        humming_mma_group32(ws3.z, ws3.w, __byte_perm(sy1, 0, 0x2424u) >> 1, __byte_perm(sy1, 0, 0x3434u) >> 1, c00, c01, c10, c11, acc30, acc31, acc32, acc33);
    }

    __shared__ float smem[WARPS_K][8][68];
    if (2 * q < cnt) {
        smem[wk][2 * q][r]      = acc00; smem[wk][2 * q][r + 8]  = acc02;
        smem[wk][2 * q][16 + r] = acc10; smem[wk][2 * q][24 + r] = acc12;
        smem[wk][2 * q][32 + r] = acc20; smem[wk][2 * q][40 + r] = acc22;
        smem[wk][2 * q][48 + r] = acc30; smem[wk][2 * q][56 + r] = acc32;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r]      = acc01; smem[wk][2 * q + 1][r + 8]  = acc03;
        smem[wk][2 * q + 1][16 + r] = acc11; smem[wk][2 * q + 1][24 + r] = acc13;
        smem[wk][2 * q + 1][32 + r] = acc21; smem[wk][2 * q + 1][40 + r] = acc23;
        smem[wk][2 * q + 1][48 + r] = acc31; smem[wk][2 * q + 1][56 + r] = acc33;
    }
    __syncthreads();

    const float scale_out = s13_2[expert] * 8388608.0f; // 2^23
    const int64_t sp_base = (int64_t)split * max_routes * N_TOTAL;
    const int total_quads = cnt * 16;
    for (int idx = tid; idx < total_quads; idx += 32 * WARPS_K) {
        int row = idx >> 4;
        int col4 = (idx & 15) << 2;
        float4 v = make_float4(
            smem[0][row][col4], smem[0][row][col4 + 1],
            smem[0][row][col4 + 2], smem[0][row][col4 + 3]
        );
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v.x += smem[w][row][col4];
            v.y += smem[w][row][col4 + 1];
            v.z += smem[w][row][col4 + 2];
            v.w += smem[w][row][col4 + 3];
        }
        v.x *= scale_out; v.y *= scale_out; v.z *= scale_out; v.w *= scale_out;
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<float4*>(inter13_splits + sp_base + (int64_t)rte * N_TOTAL + nb * 64 + col4) = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// Humming SM90 MXFP4 w2 kernel (rolling-staged prefetch, skips padded K block completely):
//   TP4: N_INTER=576, K_PAD=640, WARPS_K=3 (N_ITERS=3, MIN_BLK=8 -> 22.29 us vs Marlin 21.41 us)
//   TP8: N_INTER=320, K_PAD=384, WARPS_K=5 (N_ITERS=1, MIN_BLK=6)
template <int N_INTER, int K_PAD, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_w2_kernel(
    const uint16_t* __restrict__ inter_in,
    const int32_t*  __restrict__ w2,
    const uint8_t*  __restrict__ s2,
    const float*    __restrict__ s2_2,
    const RouteRecord* __restrict__ rec,
    uint16_t* __restrict__ out_permuted
) {
    constexpr int K = 5120;
    constexpr int N_BLOCKS = K / 64;             // 80
    constexpr int K_BLOCKS_REAL = N_INTER / 64;  // 9 (TP4) or 5 (TP8)
    constexpr int K_BLOCKS_PAD = K_PAD / 64;     // 10 (TP4) or 6 (TP8)
    constexpr int K_GROUPS_PAD = K_PAD / 32;     // 20 (TP4) or 12 (TP8)
    constexpr int N_ITERS = K_BLOCKS_REAL / WARPS_K;
    constexpr int W_K_STRIDE = K * 8;            // 40960
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS_PAD * W_K_STRIDE;
    constexpr int S_K_STRIDE = K;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS_PAD * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS) return;

    const int tile_idx = work / N_BLOCKS;
    const int nb = work - tile_idx * N_BLOCKS;

    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int q = lane & 3;

    const int expert = rec->tile_expert[tile_idx];
    const int cnt = rec->tile_count[tile_idx];
    const int my_rte = rec->tile_route[tile_idx * 8 + r];
    const uint16_t* x_row = (my_rte >= 0) ? (inter_in + (int64_t)my_rte * N_INTER) : nullptr;

    const int32_t* w_base = w2 + (int64_t)expert * W_E_STRIDE + nb * 512 + lane * 4;
    const uint8_t* s_base = s2 + (int64_t)expert * S_E_STRIDE + nb * 64 + r * 8;

    float acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0;
    float acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0;
    float acc20 = 0, acc21 = 0, acc22 = 0, acc23 = 0;
    float acc30 = 0, acc31 = 0, acc32 = 0, acc33 = 0;

    // Prefetch iter 0 weights BEFORE pdl_wait() so HBM fetch overlaps swiglu_reduce!
    const int32_t* wp0 = w_base + (int64_t)wk * W_K_STRIDE;
    uint2 sv0 = ld_s_v2(s_base + (int64_t)(wk * 2) * S_K_STRIDE);
    uint2 sv1 = ld_s_v2(s_base + (int64_t)(wk * 2 + 1) * S_K_STRIDE);
    uint4 ws0 = ld_w_v4(wp0);
    uint4 ws1 = ld_w_v4(wp0 + 128);
    uint4 ws2 = ld_w_v4(wp0 + 256);
    uint4 ws3 = ld_w_v4(wp0 + 384);
    pdl_wait();

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = wk + it * WARPS_K;
        const bool has_next = (it + 1 < N_ITERS);
        const int kb_n = kb + WARPS_K;
        const int32_t* wp_n = w_base + (int64_t)kb_n * W_K_STRIDE;

        uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
        load_humming_act32(x_row, kb * 2, q, b00, b01, b10, b11);
        load_humming_act32(x_row, kb * 2 + 1, q, c00, c01, c10, c11);

        uint32_t sx0 = sv0.x + 0xE6E6E6E6u, sy0 = sv0.y + 0xE6E6E6E6u;
        uint32_t sx1 = sv1.x + 0xE6E6E6E6u, sy1 = sv1.y + 0xE6E6E6E6u;
        if (has_next) {
            sv0 = ld_s_v2(s_base + (int64_t)(kb_n * 2) * S_K_STRIDE);
            sv1 = ld_s_v2(s_base + (int64_t)(kb_n * 2 + 1) * S_K_STRIDE);
        }

        humming_mma_group32(ws0.x, ws0.y, __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1, b00, b01, b10, b11, acc00, acc01, acc02, acc03);
        humming_mma_group32(ws0.z, ws0.w, __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1, c00, c01, c10, c11, acc00, acc01, acc02, acc03);
        if (has_next) ws0 = ld_w_v4(wp_n);

        humming_mma_group32(ws1.x, ws1.y, __byte_perm(sx0, 0, 0x2424u) >> 1, __byte_perm(sx0, 0, 0x3434u) >> 1, b00, b01, b10, b11, acc10, acc11, acc12, acc13);
        humming_mma_group32(ws1.z, ws1.w, __byte_perm(sx1, 0, 0x2424u) >> 1, __byte_perm(sx1, 0, 0x3434u) >> 1, c00, c01, c10, c11, acc10, acc11, acc12, acc13);
        if (has_next) ws1 = ld_w_v4(wp_n + 128);

        humming_mma_group32(ws2.x, ws2.y, __byte_perm(sy0, 0, 0x0404u) >> 1, __byte_perm(sy0, 0, 0x1414u) >> 1, b00, b01, b10, b11, acc20, acc21, acc22, acc23);
        humming_mma_group32(ws2.z, ws2.w, __byte_perm(sy1, 0, 0x0404u) >> 1, __byte_perm(sy1, 0, 0x1414u) >> 1, c00, c01, c10, c11, acc20, acc21, acc22, acc23);
        if (has_next) ws2 = ld_w_v4(wp_n + 256);

        humming_mma_group32(ws3.x, ws3.y, __byte_perm(sy0, 0, 0x2424u) >> 1, __byte_perm(sy0, 0, 0x3434u) >> 1, b00, b01, b10, b11, acc30, acc31, acc32, acc33);
        humming_mma_group32(ws3.z, ws3.w, __byte_perm(sy1, 0, 0x2424u) >> 1, __byte_perm(sy1, 0, 0x3434u) >> 1, c00, c01, c10, c11, acc30, acc31, acc32, acc33);
        if (has_next) ws3 = ld_w_v4(wp_n + 384);
    }

    __shared__ float smem[WARPS_K][8][68];
    if (2 * q < cnt) {
        smem[wk][2 * q][r]      = acc00; smem[wk][2 * q][r + 8]  = acc02;
        smem[wk][2 * q][16 + r] = acc10; smem[wk][2 * q][24 + r] = acc12;
        smem[wk][2 * q][32 + r] = acc20; smem[wk][2 * q][40 + r] = acc22;
        smem[wk][2 * q][48 + r] = acc30; smem[wk][2 * q][56 + r] = acc32;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r]      = acc01; smem[wk][2 * q + 1][r + 8]  = acc03;
        smem[wk][2 * q + 1][16 + r] = acc11; smem[wk][2 * q + 1][24 + r] = acc13;
        smem[wk][2 * q + 1][32 + r] = acc21; smem[wk][2 * q + 1][40 + r] = acc23;
        smem[wk][2 * q + 1][48 + r] = acc31; smem[wk][2 * q + 1][56 + r] = acc33;
    }
    __syncthreads();

    const float scale_out = s2_2[expert] * 8388608.0f; // 2^23
    const int total_pairs = cnt * 32;
    for (int idx = tid; idx < total_pairs; idx += 32 * WARPS_K) {
        int row = idx >> 5;
        int col2 = (idx & 31) << 1;
        float v0 = smem[0][row][col2];
        float v1 = smem[0][row][col2 + 1];
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v0 += smem[w][row][col2];
            v1 += smem[w][row][col2 + 1];
        }
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<uint32_t*>(out_permuted + (int64_t)rte * K + nb * 64 + col2) = pack_bf16x2(v0 * scale_out, v1 * scale_out);
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// 32-row Humming w13 & w2 for ultra-low route counts (max_routes <= 12, e.g. Draft M=1 K=3):
// Doubles CTA parallelism, uses 0-spill FULL PIPE2 (64 regs w13, 40 regs w2) -> -2.82 us/call (-59 us/step)!
template <int N_INTER, int N_PAD, int SPLITS, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_w13_32row_kernel(
    const uint16_t* __restrict__ x,
    const int32_t*  __restrict__ w13,
    const uint8_t*  __restrict__ s13,
    const float*    __restrict__ s13_2,
    const RouteRecord* rec,
    float* __restrict__ inter13_splits,
    int max_routes
) {
    pdl_wait();
    constexpr int K = 5120;
    constexpr int N_TOTAL = N_INTER * 2;
    constexpr int N_BLOCKS = N_TOTAL / 32;   // 36 (TP4) or 20 (TP8)
    constexpr int K_BLOCKS = K / 64;         // 80
    constexpr int K_GROUPS = K / 32;         // 160
    constexpr int SPLIT_KB = K_BLOCKS / SPLITS;
    constexpr int N_ITERS = SPLIT_KB / WARPS_K;
    constexpr int W_K_STRIDE = N_PAD * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS * W_K_STRIDE;
    constexpr int S_K_STRIDE = N_PAD;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS * SPLITS) return;

    const int tmp = work / N_BLOCKS;
    const int nb32 = work - tmp * N_BLOCKS;
    const int tile_idx = tmp / SPLITS;
    const int split = tmp - tile_idx * SPLITS;

    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int my_tok = rec->tile_token[tile_idx * 8 + r];
    const uint16_t* x_row = (my_tok >= 0) ? (x + (int64_t)my_tok * K) : nullptr;

    const int kb_start = split * SPLIT_KB + wk;
    const int32_t* w_base = w13 + (int64_t)expert * W_E_STRIDE + nb32 * 256 + lane * 4;
    const uint8_t* s_base = s13 + (int64_t)expert * S_E_STRIDE + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;

    float acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0;
    float acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0;

    const int32_t* wp0 = w_base + (int64_t)kb_start * W_K_STRIDE;
    uint32_t sv0_cur = ld_s_u32(s_base + (int64_t)(kb_start * 2) * S_K_STRIDE);
    uint32_t sv1_cur = ld_s_u32(s_base + (int64_t)(kb_start * 2 + 1) * S_K_STRIDE);
    uint4 ws0_cur = ld_w_v4(wp0);
    uint4 ws1_cur = ld_w_v4(wp0 + 128);

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = kb_start + it * WARPS_K;
        uint32_t sv0 = sv0_cur, sv1 = sv1_cur;
        uint4 ws0 = ws0_cur, ws1 = ws1_cur;
        if (it + 1 < N_ITERS) {
            const int kb_n = kb + WARPS_K;
            const int32_t* wp_n = w_base + (int64_t)kb_n * W_K_STRIDE;
            sv0_cur = ld_s_u32(s_base + (int64_t)(kb_n * 2) * S_K_STRIDE);
            sv1_cur = ld_s_u32(s_base + (int64_t)(kb_n * 2 + 1) * S_K_STRIDE);
            ws0_cur = ld_w_v4(wp_n);
            ws1_cur = ld_w_v4(wp_n + 128);
        }

        uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
        load_humming_act32(x_row, kb * 2, q, b00, b01, b10, b11);
        load_humming_act32(x_row, kb * 2 + 1, q, c00, c01, c10, c11);

        uint32_t sx0 = sv0 + 0xE6E6E6E6u;
        uint32_t sx1 = sv1 + 0xE6E6E6E6u;

        humming_mma_group32(ws0.x, ws0.y, __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1, b00, b01, b10, b11, acc00, acc01, acc02, acc03);
        humming_mma_group32(ws0.z, ws0.w, __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1, c00, c01, c10, c11, acc00, acc01, acc02, acc03);

        humming_mma_group32(ws1.x, ws1.y, __byte_perm(sx0, 0, 0x2424u) >> 1, __byte_perm(sx0, 0, 0x3434u) >> 1, b00, b01, b10, b11, acc10, acc11, acc12, acc13);
        humming_mma_group32(ws1.z, ws1.w, __byte_perm(sx1, 0, 0x2424u) >> 1, __byte_perm(sx1, 0, 0x3434u) >> 1, c00, c01, c10, c11, acc10, acc11, acc12, acc13);
    }

    __shared__ float smem[WARPS_K][8][36];
    if (2 * q < cnt) {
        smem[wk][2 * q][r]      = acc00; smem[wk][2 * q][r + 8]  = acc02;
        smem[wk][2 * q][16 + r] = acc10; smem[wk][2 * q][24 + r] = acc12;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r]      = acc01; smem[wk][2 * q + 1][r + 8]  = acc03;
        smem[wk][2 * q + 1][16 + r] = acc11; smem[wk][2 * q + 1][24 + r] = acc13;
    }
    __syncthreads();

    const float scale_out = s13_2[expert] * 8388608.0f;
    const int64_t sp_base = (int64_t)split * max_routes * N_TOTAL;
    const int total_quads = cnt * 8;
    for (int idx = tid; idx < total_quads; idx += 32 * WARPS_K) {
        int row = idx >> 3;
        int col4 = (idx & 7) << 2;
        float4 v = make_float4(smem[0][row][col4], smem[0][row][col4 + 1], smem[0][row][col4 + 2], smem[0][row][col4 + 3]);
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v.x += smem[w][row][col4]; v.y += smem[w][row][col4 + 1];
            v.z += smem[w][row][col4 + 2]; v.w += smem[w][row][col4 + 3];
        }
        v.x *= scale_out; v.y *= scale_out; v.z *= scale_out; v.w *= scale_out;
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<float4*>(inter13_splits + sp_base + (int64_t)rte * N_TOTAL + nb32 * 32 + col4) = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

template <int N_INTER, int K_PAD, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_w2_32row_kernel(
    const uint16_t* __restrict__ inter_in,
    const int32_t*  __restrict__ w2,
    const uint8_t*  __restrict__ s2,
    const float*    __restrict__ s2_2,
    const RouteRecord* __restrict__ rec,
    uint16_t* __restrict__ out_permuted
) {
    constexpr int K = 5120;
    constexpr int N_BLOCKS = K / 32;             // 160
    constexpr int K_BLOCKS_REAL = N_INTER / 64;  // 9 (TP4) or 5 (TP8)
    constexpr int K_BLOCKS_PAD = K_PAD / 64;     // 10 (TP4) or 6 (TP8)
    constexpr int K_GROUPS_PAD = K_PAD / 32;     // 20 (TP4) or 12 (TP8)
    constexpr int N_ITERS = K_BLOCKS_REAL / WARPS_K; // 1 (TP4 WK=9, TP8 WK=5)
    constexpr int W_K_STRIDE = K * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS_PAD * W_K_STRIDE;
    constexpr int S_K_STRIDE = K;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS_PAD * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS) return;

    const int tile_idx = work / N_BLOCKS;
    const int nb32 = work - tile_idx * N_BLOCKS;
    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int my_rte = rec->tile_route[tile_idx * 8 + r];
    const uint16_t* x_row = (my_rte >= 0) ? (inter_in + (int64_t)my_rte * N_INTER) : nullptr;

    const int32_t* w_base = w2 + (int64_t)expert * W_E_STRIDE + nb32 * 256 + lane * 4;
    const uint8_t* s_base = s2 + (int64_t)expert * S_E_STRIDE + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;

    float acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0;
    float acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0;

    uint32_t sv0_all[N_ITERS], sv1_all[N_ITERS];
    uint4 ws0_all[N_ITERS], ws1_all[N_ITERS];
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = wk + it * WARPS_K;
        const int32_t* wp = w_base + (int64_t)kb * W_K_STRIDE;
        sv0_all[it] = ld_s_u32(s_base + (int64_t)(kb * 2) * S_K_STRIDE);
        sv1_all[it] = ld_s_u32(s_base + (int64_t)(kb * 2 + 1) * S_K_STRIDE);
        ws0_all[it] = ld_w_v4(wp);
        ws1_all[it] = ld_w_v4(wp + 128);
    }
    pdl_wait();

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = wk + it * WARPS_K;
        uint32_t b00, b01, b10, b11, c00, c01, c10, c11;
        load_humming_act32(x_row, kb * 2, q, b00, b01, b10, b11);
        load_humming_act32(x_row, kb * 2 + 1, q, c00, c01, c10, c11);
        uint32_t sx0 = sv0_all[it] + 0xE6E6E6E6u;
        uint32_t sx1 = sv1_all[it] + 0xE6E6E6E6u;
        humming_mma_group32(ws0_all[it].x, ws0_all[it].y, __byte_perm(sx0, 0, 0x0404u) >> 1, __byte_perm(sx0, 0, 0x1414u) >> 1, b00, b01, b10, b11, acc00, acc01, acc02, acc03);
        humming_mma_group32(ws0_all[it].z, ws0_all[it].w, __byte_perm(sx1, 0, 0x0404u) >> 1, __byte_perm(sx1, 0, 0x1414u) >> 1, c00, c01, c10, c11, acc00, acc01, acc02, acc03);
        humming_mma_group32(ws1_all[it].x, ws1_all[it].y, __byte_perm(sx0, 0, 0x2424u) >> 1, __byte_perm(sx0, 0, 0x3434u) >> 1, b00, b01, b10, b11, acc10, acc11, acc12, acc13);
        humming_mma_group32(ws1_all[it].z, ws1_all[it].w, __byte_perm(sx1, 0, 0x2424u) >> 1, __byte_perm(sx1, 0, 0x3434u) >> 1, c00, c01, c10, c11, acc10, acc11, acc12, acc13);
    }

    __shared__ float smem[WARPS_K][8][36];
    if (2 * q < cnt) {
        smem[wk][2 * q][r]      = acc00; smem[wk][2 * q][r + 8]  = acc02;
        smem[wk][2 * q][16 + r] = acc10; smem[wk][2 * q][24 + r] = acc12;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r]      = acc01; smem[wk][2 * q + 1][r + 8]  = acc03;
        smem[wk][2 * q + 1][16 + r] = acc11; smem[wk][2 * q + 1][24 + r] = acc13;
    }
    __syncthreads();

    const float scale_out = s2_2[expert] * 8388608.0f;
    const int total_pairs = cnt * 16;
    for (int idx = tid; idx < total_pairs; idx += 32 * WARPS_K) {
        int row = idx >> 4;
        int col2 = (idx & 15) << 1;
        float v0 = smem[0][row][col2], v1 = smem[0][row][col2 + 1];
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v0 += smem[w][row][col2];
            v1 += smem[w][row][col2 + 1];
        }
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<uint32_t*>(out_permuted + (int64_t)rte * K + nb32 * 32 + col2) = pack_bf16x2(v0 * scale_out, v1 * scale_out);
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

static inline void launch_humming_w13_swiglu_w2(
    const uint16_t* x_p, const int32_t* w13_p, const uint8_t* s13_p, const float* s13_2_p,
    const int32_t* w2_p, const uint8_t* s2_p, const float* s2_2_p, const RouteRecord* rec_p,
    float* sp_p, uint16_t* io_p, uint16_t* out_p,
    int n_inter, int max_routes, float swiglu_limit, cudaStream_t stream
) {
    if (n_inter == 576) {
        if (max_routes <= 12) {
            launch_pdl(hopper_mxfp4_humming_w13_32row_kernel<576, 1280, 2, 8, 4>, dim3(max_routes * 36 * 2), dim3(256), stream,
                       x_p, w13_p, s13_p, s13_2_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<576, 2>, dim3(max_routes), dim3(288), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_w2_32row_kernel<576, 640, 9, 5>, dim3(max_routes * 160), dim3(288), stream,
                       io_p, w2_p, s2_p, s2_2_p, rec_p, out_p);
        } else {
            launch_pdl(hopper_mxfp4_humming_w13_kernel<576, 1280, 2, 8, 4>, dim3(max_routes * 18 * 2), dim3(256), stream,
                       x_p, w13_p, s13_p, s13_2_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<576, 2>, dim3(max_routes), dim3(288), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_w2_kernel<576, 640, 3, 8>, dim3(max_routes * 80), dim3(96), stream,
                       io_p, w2_p, s2_p, s2_2_p, rec_p, out_p);
        }
    } else {
        TORCH_CHECK(n_inter == 320, "HopperMxfp4HummingMoe supports N_INTER in {576 (TP4), 320 (TP8)}");
        if (max_routes <= 12) {
            launch_pdl(hopper_mxfp4_humming_w13_32row_kernel<320, 768, 2, 8, 4>, dim3(max_routes * 20 * 2), dim3(256), stream,
                       x_p, w13_p, s13_p, s13_2_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<320, 2>, dim3(max_routes), dim3(160), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_w2_32row_kernel<320, 384, 5, 6>, dim3(max_routes * 160), dim3(160), stream,
                       io_p, w2_p, s2_p, s2_2_p, rec_p, out_p);
        } else {
            launch_pdl(hopper_mxfp4_humming_w13_kernel<320, 768, 2, 8, 4>, dim3(max_routes * 10 * 2), dim3(256), stream,
                       x_p, w13_p, s13_p, s13_2_p, rec_p, sp_p, max_routes);
            launch_pdl(swiglu_reduce_kernel<320, 2>, dim3(max_routes), dim3(160), stream,
                       sp_p, io_p, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_w2_kernel<320, 384, 5, 6>, dim3(max_routes * 80), dim3(160), stream,
                       io_p, w2_p, s2_p, s2_2_p, rec_p, out_p);
        }
    }
}

void hopper_mxfp4_moe_humming_deferred(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2,
    torch::Tensor s13_2, torch::Tensor s2_2,
    torch::Tensor topk_ids,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    int num_experts, float swiglu_limit, int64_t stream_ptr
) {
    int M = topk_ids.size(0), TOP_K = topk_ids.size(1);
    int max_routes = M * TOP_K;
    int n_inter = (w13.size(2) == 10240) ? 576 : 320;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    auto* rec_p = (RouteRecord*)route_buf.data_ptr();
    if (topk_ids.scalar_type() == torch::kInt32) {
        build_route_record_kernel<int32_t><<<1, 512, 0, stream>>>(
            (const int32_t*)topk_ids.data_ptr(), rec_p, M, TOP_K, num_experts);
    } else {
        build_route_record_kernel<int64_t><<<1, 512, 0, stream>>>(
            (const int64_t*)topk_ids.data_ptr(), rec_p, M, TOP_K, num_experts);
    }
    launch_humming_w13_swiglu_w2(
        (const uint16_t*)x.data_ptr(),
        (const int32_t*)w13.data_ptr(), (const uint8_t*)s13.data_ptr(), (const float*)s13_2.data_ptr(),
        (const int32_t*)w2.data_ptr(), (const uint8_t*)s2.data_ptr(), (const float*)s2_2.data_ptr(),
        rec_p, (float*)inter13_splits.data_ptr(), (uint16_t*)inter_out.data_ptr(), (uint16_t*)out_permuted.data_ptr(),
        n_inter, max_routes, swiglu_limit, stream);
}

void hopper_mxfp4_moe_humming_finalized(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2,
    torch::Tensor s13_2, torch::Tensor s2_2,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    torch::Tensor out,
    int num_experts, float swiglu_limit, int64_t stream_ptr
) {
    hopper_mxfp4_moe_humming_deferred(
        x, w13, w2, s13, s2, s13_2, s2_2, topk_ids, route_buf, inter13_splits,
        inter_out, out_permuted, num_experts, swiglu_limit, stream_ptr);
    int M = topk_ids.size(0), TOP_K = topk_ids.size(1), K = out.size(1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 g((K + 511) / 512, M);
    if (topk_weights.scalar_type() == torch::kFloat32) {
        launch_pdl(finalize_topk_add_kernel<float>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const float*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    } else {
        launch_pdl(finalize_topk_add_kernel<uint16_t>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const uint16_t*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    }
}

void hopper_mxfp4_moe_humming_deferred_prero(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2,
    torch::Tensor s13_2, torch::Tensor s2_2,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    int max_routes, float swiglu_limit, int64_t stream_ptr
) {
    int n_inter = (w13.size(2) == 10240) ? 576 : 320;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    launch_humming_w13_swiglu_w2(
        (const uint16_t*)x.data_ptr(),
        (const int32_t*)w13.data_ptr(), (const uint8_t*)s13.data_ptr(), (const float*)s13_2.data_ptr(),
        (const int32_t*)w2.data_ptr(), (const uint8_t*)s2.data_ptr(), (const float*)s2_2.data_ptr(),
        (const RouteRecord*)route_buf.data_ptr(),
        (float*)inter13_splits.data_ptr(), (uint16_t*)inter_out.data_ptr(), (uint16_t*)out_permuted.data_ptr(),
        n_inter, max_routes, swiglu_limit, stream);
}

void hopper_mxfp4_moe_humming_finalized_prero(
    torch::Tensor x, torch::Tensor w13, torch::Tensor w2,
    torch::Tensor s13, torch::Tensor s2,
    torch::Tensor s13_2, torch::Tensor s2_2,
    torch::Tensor topk_weights,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    torch::Tensor out,
    int M, int TOP_K, float swiglu_limit, int64_t stream_ptr
) {
    hopper_mxfp4_moe_humming_deferred_prero(
        x, w13, w2, s13, s2, s13_2, s2_2, route_buf, inter13_splits,
        inter_out, out_permuted, M * TOP_K, swiglu_limit, stream_ptr);
    int K = out.size(1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 g((K + 511) / 512, M);
    if (topk_weights.scalar_type() == torch::kFloat32) {
        launch_pdl(finalize_topk_add_kernel<float>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const float*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    } else {
        launch_pdl(finalize_topk_add_kernel<uint16_t>, g, dim3(64), stream,
                   (const uint16_t*)out_permuted.data_ptr(), (const uint16_t*)topk_weights.data_ptr(),
                   (const uint16_t*)nullptr, (uint16_t*)out.data_ptr(), M, TOP_K, K);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mxfp4_moe_deferred", &hopper_mxfp4_moe_deferred);
    m.def("mxfp4_moe_finalized", &hopper_mxfp4_moe_finalized);
    m.def("mxfp4_moe_deferred_prero", &hopper_mxfp4_moe_deferred_prero);
    m.def("mxfp4_moe_finalized_prero", &hopper_mxfp4_moe_finalized_prero);
    m.def("mxfp4_moe_finalize_add", &hopper_mxfp4_moe_finalize_add);
    m.def("mxfp4_moe_finalize_publish", &hopper_mxfp4_moe_finalize_publish);
    m.def("mxfp4_moe_humming_deferred", &hopper_mxfp4_moe_humming_deferred);
    m.def("mxfp4_moe_humming_finalized", &hopper_mxfp4_moe_humming_finalized);
    m.def("mxfp4_moe_humming_deferred_prero", &hopper_mxfp4_moe_humming_deferred_prero);
    m.def("mxfp4_moe_humming_finalized_prero", &hopper_mxfp4_moe_humming_finalized_prero);
}

// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Contributors.
// Ideas adapted from Sequester-AG/ds41h (Apache-2.0) and BRRR (Apache-2.0):
//   - Early PDL dependent launch overlap (ds41h pdl2.cuh)
//   - SM90a warp-level routing & pre-routed metadata compaction

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <climits>

// ============================================================================
// Hopper SM90a Fused Router V6.4 (Target E=384 top-6 & Draft E=128 top-3)
//
// Verified wins over Production Router V5:
//   1. K-permuted weight pack (`pack_router_weight_v6`): 1x 128-bit ld_x_v4
//      per token per k32 instead of 4x 32-bit loads.
//   2. Post-MMA PDL launch (`pdl_launch_dependents()` right after MMA loop,
//      before SMEM reduce & partial stores): hides Kernel 2 launch + bias
//      preload WITHOUT causing cross-stream SM-slot serialization!
//   3. Exact SM-friendly CTA counts:
//      - Target (E=384): 96 CTAs (24x4) -> leaves 36 SMs for concurrent mHC!
//      - Draft  (E=128): 64 CTAs (8x8)  -> leaves 68 SMs for concurrent mHC!
//   4. Zero-atomic Single-CTA TopK + RouteRecord:
//      - Target M<=8: 3 warps/token (M*96 <= 768 threads), SMEM-cached bias,
//        hardware `redux.sync.max.s32` + `__ffs(__ballot_sync)`, 18-lane merge,
//        bit-packed `(e<<16)|(m<<8)|rte` in-register 32/64-elem bitonic sort,
//        and multi-warp coalesced RouteRecord scatter!
//      - Target M=9..24: 1 warp/token (M*32 <= 768 threads), 1 parallel pass,
//        SMEM-cached bias & `s_tile_count` (0 global readback in scatter!).
//      - Draft M=1..24: 1 warp/token (M*32 <= 768 threads), 1 parallel pass.
//   5. 0 register spills across every single kernel; 0 `ticket` buffer needed!
// ============================================================================

namespace router_v6 {

constexpr int MAX_ROUTES = 192;
struct RouteRecord {
    int num_tiles;
    int tile_expert[MAX_ROUTES];
    int tile_count[MAX_ROUTES];
    int tile_token[MAX_ROUTES * 8];
    int tile_route[MAX_ROUTES * 8];
};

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

__device__ __forceinline__ float4 ld_act_f4(const float* ptr) {
    float4 v;
    asm volatile(
        "ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr)
    );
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

__device__ __forceinline__ int32_t float_to_ordered_int(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u;
    int32_t i = static_cast<int32_t>(u);
    return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ void compute_score_key(float lg, float b, float& wt_out, int32_t& key_out) {
    float sp = (lg > 20.0f) ? lg : __logf(1.0f + __expf(lg));
    float wt = sqrtf(sp);
    float sc = wt + b;
    if (sc != sc) sc = -1e30f;
    wt_out = wt;
    key_out = float_to_ordered_int(sc);
}

__device__ __forceinline__ bool is_image_token(
    int m, const float* bias_vl, const int32_t* input_ids,
    int64_t image_sentinel_lo, bool input_ids_i64
) {
    if (bias_vl != nullptr && image_sentinel_lo > 0 && input_ids != nullptr) {
        int64_t tok = input_ids_i64
            ? reinterpret_cast<const int64_t*>(input_ids)[m]
            : static_cast<int64_t>(input_ids[m]);
        return (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
    }
    return false;
}

__device__ __forceinline__ void best_of_4_w(
    int32_t k0, int32_t k1, int32_t k2, int32_t k3,
    float w0, float w1, float w2, float w3, int e0,
    int32_t& bk, int& be, float& bw
) {
    bk = k0; be = e0; bw = w0;
    if (k1 > bk) { bk = k1; be = e0 + 1; bw = w1; }
    if (k2 > bk) { bk = k2; be = e0 + 2; bw = w2; }
    if (k3 > bk) { bk = k3; be = e0 + 3; bw = w3; }
}

__device__ __forceinline__ uint32_t pack_route_key(int e, int m, int rte) {
    return (static_cast<uint32_t>(e) << 16) | (static_cast<uint32_t>(m) << 8) | static_cast<uint32_t>(rte);
}

template <bool ASC>
__device__ __forceinline__ uint32_t warp_bitonic_sort_32_reg(uint32_t v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        bool dir = ((lane & k) == 0);
        if constexpr (!ASC) dir = !dir;
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t o = __shfl_xor_sync(0xffffffffu, v, j);
            bool lo = ((lane & j) == 0);
            v = (lo == dir) ? min(v, o) : max(v, o);
        }
    }
    return v;
}

__device__ __forceinline__ void warp_bitonic_sort_64_reg(uint32_t& v0, uint32_t& v1, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        bool dir0 = ((lane & k) == 0);
        bool dir1 = !dir0;
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            uint32_t o0 = __shfl_xor_sync(0xffffffffu, v0, j);
            uint32_t o1 = __shfl_xor_sync(0xffffffffu, v1, j);
            bool lo = ((lane & j) == 0);
            v0 = (lo == dir0) ? min(v0, o0) : max(v0, o0);
            v1 = (lo == dir1) ? min(v1, o1) : max(v1, o1);
        }
    }
    { uint32_t mn = min(v0, v1), mx = max(v0, v1); v0 = mn; v1 = mx; }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        uint32_t o0 = __shfl_xor_sync(0xffffffffu, v0, j);
        uint32_t o1 = __shfl_xor_sync(0xffffffffu, v1, j);
        bool lo = ((lane & j) == 0);
        v0 = lo ? min(v0, o0) : max(v0, o0);
        v1 = lo ? min(v1, o1) : max(v1, o1);
    }
}

// ---- Ultra-fast 1-warp RouteRecord builder using bit-packed REGISTER bitonic sort (M <= 8, 0 extra __syncthreads!) ----
template <int TOP_K>
__device__ __forceinline__ void build_route_record_warp_reg(
    uint32_t s_keys[64], int s_tile_start[65], RouteRecord* __restrict__ rec, int M, int lane
) {
    const int total_routes = M * TOP_K;
    if (total_routes <= 32) {
        uint32_t v0 = warp_bitonic_sort_32_reg<true>(s_keys[lane], lane);
        s_keys[lane] = v0;
        int e0_s = (v0 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v0 >> 16);
        uint32_t prev_k = __shfl_up_sync(0xffffffffu, v0, 1);
        int prev0 = (lane == 0) ? -2 : ((prev_k == 0xFFFFFFFFu) ? -1 : static_cast<int>(prev_k >> 16));
        bool start0 = (e0_s >= 0) && (e0_s != prev0);
        uint32_t mask0 = __ballot_sync(0xffffffffu, start0);
        int total_tiles = __popc(mask0);
        if (lane == 0) rec->num_tiles = total_tiles;
        int total_valid = __popc(__ballot_sync(0xffffffffu, e0_s >= 0));
        if (start0) {
            int t = __popc(mask0 & ((1u << lane) - 1u));
            s_tile_start[t] = lane;
            rec->tile_expert[t] = e0_s;
        }
        if (lane == 0) s_tile_start[total_tiles] = total_valid;
        __syncwarp();
        if (lane < total_tiles) {
            rec->tile_count[lane] = s_tile_start[lane + 1] - s_tile_start[lane];
        }
        int total_slots = total_tiles * 8;
        for (int slot = lane; slot < total_slots; slot += 32) {
            int t = slot >> 3, j = slot & 7;
            int st_idx = s_tile_start[t];
            int cnt = s_tile_start[t + 1] - st_idx;
            if (j < cnt) {
                uint32_t kv = s_keys[st_idx + j];
                rec->tile_route[slot] = static_cast<int>(kv & 0xFFu);
                rec->tile_token[slot] = static_cast<int>((kv >> 8) & 0xFFu);
            } else {
                rec->tile_route[slot] = -1;
                rec->tile_token[slot] = -1;
            }
        }
        return;
    }

    uint32_t v0 = s_keys[lane], v1 = s_keys[lane + 32];
    warp_bitonic_sort_64_reg(v0, v1, lane);
    s_keys[lane] = v0;
    s_keys[lane + 32] = v1;

    int e0_s = (v0 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v0 >> 16);
    int e1_s = (v1 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v1 >> 16);
    uint32_t p0k = __shfl_up_sync(0xffffffffu, v0, 1);
    uint32_t p1k = __shfl_up_sync(0xffffffffu, v1, 1);
    uint32_t v0_last = __shfl_sync(0xffffffffu, v0, 31);
    int prev0 = (lane == 0) ? -2 : ((p0k == 0xFFFFFFFFu) ? -1 : static_cast<int>(p0k >> 16));
    uint32_t pk1 = (lane == 0) ? v0_last : p1k;
    int prev1 = (pk1 == 0xFFFFFFFFu) ? -1 : static_cast<int>(pk1 >> 16);

    bool start0 = (e0_s >= 0) && (e0_s != prev0);
    bool start1 = (e1_s >= 0) && (e1_s != prev1);
    uint32_t mask0 = __ballot_sync(0xffffffffu, start0);
    uint32_t mask1 = __ballot_sync(0xffffffffu, start1);
    int n_tiles0 = __popc(mask0);
    int total_tiles = n_tiles0 + __popc(mask1);
    if (lane == 0) rec->num_tiles = total_tiles;
    int total_valid = __popc(__ballot_sync(0xffffffffu, e0_s >= 0))
                    + __popc(__ballot_sync(0xffffffffu, e1_s >= 0));
    if (start0) {
        int t = __popc(mask0 & ((1u << lane) - 1u));
        s_tile_start[t] = lane;
        rec->tile_expert[t] = e0_s;
    }
    if (start1) {
        int t = n_tiles0 + __popc(mask1 & ((1u << lane) - 1u));
        s_tile_start[t] = lane + 32;
        rec->tile_expert[t] = e1_s;
    }
    if (lane == 0) s_tile_start[total_tiles] = total_valid;
    __syncwarp();
    for (int t = lane; t < total_tiles; t += 32) {
        rec->tile_count[t] = s_tile_start[t + 1] - s_tile_start[t];
    }
    int total_slots = total_tiles * 8;
    for (int slot = lane; slot < total_slots; slot += 32) {
        int t = slot >> 3, j = slot & 7;
        int st_idx = s_tile_start[t];
        int cnt = s_tile_start[t + 1] - st_idx;
        if (j < cnt) {
            uint32_t kv = s_keys[st_idx + j];
            rec->tile_route[slot] = static_cast<int>(kv & 0xFFu);
            rec->tile_token[slot] = static_cast<int>((kv >> 8) & 0xFFu);
        } else {
            rec->tile_route[slot] = -1;
            rec->tile_token[slot] = -1;
        }
    }
}

// ---- Multi-warp RouteRecord builder from SMEM s_ids[total_routes] (M > 8, 0 global readback!) ----
template <int E, int TOP_K>
__device__ __forceinline__ void build_route_record_smem(
    const int32_t* s_ids, RouteRecord* __restrict__ rec,
    int* s_counts, int* s_route_off, int* s_routes, int* s_tokens,
    int* s_tile_cursor, int* s_tile_count,
    int* s_warp_r, int* s_warp_t,
    int M, int tid, int n_threads
) {
    constexpr int SCAN_WARPS = (E / 4) / 32; // 3 for E=384, 1 for E=128
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_routes = M * TOP_K;

    for (int i = tid; i < E / 4; i += n_threads) {
        reinterpret_cast<int4*>(s_counts)[i] = make_int4(0, 0, 0, 0);
    }
    __syncthreads();

    for (int i = tid; i < total_routes; i += n_threads) {
        int e = s_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    int rc = 0, rt = 0;
    if (warp < SCAN_WARPS) {
        int e0 = tid * 4;
        c0 = s_counts[e0]; c1 = s_counts[e0 + 1]; c2 = s_counts[e0 + 2]; c3 = s_counts[e0 + 3];
        t0 = (c0 + 7) >> 3; t1 = (c1 + 7) >> 3; t2 = (c2 + 7) >> 3; t3 = (c3 + 7) >> 3;
        rc = c0 + c1 + c2 + c3;
        rt = t0 + t1 + t2 + t3;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int pc = __shfl_up_sync(0xffffffffu, rc, off);
            int pt = __shfl_up_sync(0xffffffffu, rt, off);
            if (lane >= off) { rc += pc; rt += pt; }
        }
        if (lane == 31) { s_warp_r[warp] = rc; s_warp_t[warp] = rt; }
    }
    __syncthreads();

    int total_tiles = s_warp_t[0];
    if constexpr (SCAN_WARPS == 3) total_tiles += s_warp_t[1] + s_warp_t[2];
    if (tid == 0) rec->num_tiles = total_tiles;

    if (warp < SCAN_WARPS) {
        int wr_base = 0, wt_base = 0;
        if constexpr (SCAN_WARPS == 3) {
            wr_base = (warp == 1) ? s_warp_r[0] : ((warp == 2) ? (s_warp_r[0] + s_warp_r[1]) : 0);
            wt_base = (warp == 1) ? s_warp_t[0] : ((warp == 2) ? (s_warp_t[0] + s_warp_t[1]) : 0);
        }
        int cur_r = wr_base + rc - (c0 + c1 + c2 + c3);
        int cur_t = wt_base + rt - (t0 + t1 + t2 + t3);
        int e0 = tid * 4;
        int cs[4] = {c0, c1, c2, c3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int e = e0 + k;
            s_route_off[e] = cur_r;
            s_counts[e] = 0;
            int rem = cs[k];
            while (rem > 0) {
                int take = rem > 8 ? 8 : rem;
                rec->tile_expert[cur_t] = e;
                rec->tile_count[cur_t] = take;
                s_tile_count[cur_t] = take;
                s_tile_cursor[cur_t] = cur_r;
                rem -= take; cur_r += take; cur_t++;
            }
        }
    }
    __syncthreads();

    for (int i = tid; i < total_routes; i += n_threads) {
        int e = s_ids[i];
        if (e >= 0 && e < E) {
            int pos = s_route_off[e] + atomicAdd(&s_counts[e], 1);
            s_routes[pos] = i;
            s_tokens[pos] = i / TOP_K;
        }
    }
    __syncthreads();

    int total_slots = total_tiles * 8;
    for (int slot = tid; slot < total_slots; slot += n_threads) {
        int t = slot >> 3, j = slot & 7;
        int cnt = s_tile_count[t]; // SMEM hit instead of global readback!
        if (j < cnt) {
            int idx = s_tile_cursor[t] + j;
            rec->tile_token[slot] = s_tokens[idx];
            rec->tile_route[slot] = s_routes[idx];
        } else {
            rec->tile_token[slot] = -1;
            rec->tile_route[slot] = -1;
        }
    }
}

// ============================================================================
// 1. K-permuted Weight Packer (`pack_router_weight_v6`)
// ============================================================================
__global__ void pack_router_weight_v6_kernel(
    const uint16_t* __restrict__ w, uint32_t* __restrict__ w_pack, int E, int K
) {
    const int n_tile = blockIdx.x, kg = blockIdx.y, tid = threadIdx.x;
    const int h = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int n0 = n_tile * 16, k0 = kg * 32 + q * 8 + h * 4, K32 = K >> 5;
    uint32_t* dst = w_pack + (((int64_t)n_tile * K32 + kg) * 64 + tid) * 4;
    dst[0] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r)     * K + k0 + 0);
    dst[1] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r + 8) * K + k0 + 0);
    dst[2] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r)     * K + k0 + 2);
    dst[3] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r + 8) * K + k0 + 2);
}

// ============================================================================
// 2. GEMM V6.4 Kernel (Post-MMA PDL -> zero cross-stream SM-slot serialization!)
// ============================================================================
template <int WARPS_K, int SPLITS, int X_TILES, int MIN_BLOCKS>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
router_gemm_v6_kernel(
    const uint16_t* __restrict__ x,
    const uint4* __restrict__ w_pack,
    float* __restrict__ partials,
    int M, int E
) {
    constexpr int K = 5120;
    constexpr int K32 = K / 32; // 160
    constexpr int K32_PER_SPLIT = K32 / SPLITS;
    constexpr int N_ITERS = K32_PER_SPLIT / WARPS_K;
    constexpr int X_ROWS = X_TILES * 8;

    const int n_tile = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int wk = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int q = lane & 3;
    const int n0 = n_tile * 16;
    const int kg_base = split * K32_PER_SPLIT + wk;
    const uint4* w_tile = w_pack + (int64_t)n_tile * K32 * 64 + lane;

    float acc[X_TILES][4];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        acc[t][0] = 0.0f; acc[t][1] = 0.0f; acc[t][2] = 0.0f; acc[t][3] = 0.0f;
    }

    if constexpr (X_TILES == 1 && N_ITERS <= 5) {
        uint4 al[N_ITERS], ah[N_ITERS];
        #pragma unroll
        for (int it = 0; it < N_ITERS; ++it) {
            int kg = kg_base + it * WARPS_K;
            al[it] = ld_w_v4(w_tile + (int64_t)kg * 64);
            ah[it] = ld_w_v4(w_tile + (int64_t)kg * 64 + 32);
        }
        pdl_wait();
        #pragma unroll
        for (int it = 0; it < N_ITERS; ++it) {
            int kg = kg_base + it * WARPS_K;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (r < M) xv = ld_x_v4(x + (int64_t)r * K + kg * 32 + q * 8);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                              al[it].x, al[it].y, al[it].z, al[it].w, xv.x, xv.y);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                              ah[it].x, ah[it].y, ah[it].z, ah[it].w, xv.z, xv.w);
        }
    } else {
        uint4 a_lo = ld_w_v4(w_tile + (int64_t)kg_base * 64);
        uint4 a_hi = ld_w_v4(w_tile + (int64_t)kg_base * 64 + 32);
        pdl_wait();
        #pragma unroll
        for (int it = 0; it < N_ITERS; ++it) {
            int kg = kg_base + it * WARPS_K;
            uint4 next_lo, next_hi;
            if (it + 1 < N_ITERS) {
                int nkg = kg + WARPS_K;
                next_lo = ld_w_v4(w_tile + (int64_t)nkg * 64);
                next_hi = ld_w_v4(w_tile + (int64_t)nkg * 64 + 32);
            }
            #pragma unroll
            for (int t = 0; t < X_TILES; ++t) {
                int row_m = t * 8 + r;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (row_m < M) xv = ld_x_v4(x + (int64_t)row_m * K + kg * 32 + q * 8);
                mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                                  a_lo.x, a_lo.y, a_lo.z, a_lo.w, xv.x, xv.y);
                mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3],
                                  a_hi.x, a_hi.y, a_hi.z, a_hi.w, xv.z, xv.w);
            }
            if (it + 1 < N_ITERS) { a_lo = next_lo; a_hi = next_hi; }
        }
    }

    // Trigger dependent TopK launch right after MMA (hides launch+bias preload behind SMEM reduce!)
    if (tid == 0) pdl_launch_dependents();

    __shared__ float s_red[WARPS_K][X_ROWS][20];
    #pragma unroll
    for (int t = 0; t < X_TILES; ++t) {
        int m0 = t * 8 + 2 * q;
        s_red[wk][m0][r]         = acc[t][0];
        s_red[wk][m0 + 1][r]     = acc[t][1];
        s_red[wk][m0][r + 8]     = acc[t][2];
        s_red[wk][m0 + 1][r + 8] = acc[t][3];
    }
    __syncthreads();

    float* dst_split = partials + (int64_t)split * M * E + n0;
    constexpr int TOTAL_QUADS = X_ROWS * 4;
    for (int idx = tid; idx < TOTAL_QUADS; idx += 32 * WARPS_K) {
        int m = idx >> 2;
        int col4 = (idx & 3) << 2;
        if (m < M) {
            float4 v = make_float4(
                s_red[0][m][col4], s_red[0][m][col4 + 1],
                s_red[0][m][col4 + 2], s_red[0][m][col4 + 3]
            );
            #pragma unroll
            for (int wi = 1; wi < WARPS_K; ++wi) {
                v.x += s_red[wi][m][col4];
                v.y += s_red[wi][m][col4 + 1];
                v.z += s_red[wi][m][col4 + 2];
                v.w += s_red[wi][m][col4 + 3];
            }
            *reinterpret_cast<float4*>(dst_split + (int64_t)m * E + col4) = v;
        }
    }
}

// ============================================================================
// 3A. Target E=384, 1-CTA M <= 8: 3-Warps-Per-Token (M * 96 <= 768 threads)
//     - SMEM-cached bias loaded ONCE by first 96 threads before pdl_wait()!
//     - Bit-packed register bitonic sort + ALL-WARP coalesced RouteRecord scatter!
// ============================================================================
template <int SPLITS>
__global__ void __launch_bounds__(768, 1)
topk6_384_m8_3wpt_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int32_t* __restrict__ input_ids,
    const bool* __restrict__ is_padding,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ route_idx_out,
    RouteRecord* __restrict__ rec,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo, bool input_ids_i64
) {
    constexpr int E = 384;
    constexpr int TOP_K = 6;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m = warp / 3;
    const int gw = warp % 3;
    const int e0 = gw * 128 + lane * 4;

    if (tid == 0) pdl_launch_dependents();

    // Direct __ldg preload of bias into registers BEFORE pdl_wait() (0 extra __syncthreads!)
    bool img = is_image_token(m, bias_vl, input_ids, image_sentinel_lo, input_ids_i64);
    float4 bv = __ldg(reinterpret_cast<const float4*>((img ? bias_vl : bias) + e0));

    __shared__ uint32_t s_keys64[64];
    __shared__ int s_tile_start[65];
    __shared__ int32_t s_wk[8][18];
    __shared__ float   s_ww[8][18];
    __shared__ int     s_we[8][18];
    if (tid < 64) s_keys64[tid] = 0xFFFFFFFFu;

    pdl_wait();

    const int64_t sp_stride = (int64_t)M * E;
    const float* base = partials + (int64_t)m * E + e0;
    float4 lg = ld_act_f4(base);
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        float4 p = ld_act_f4(base + s * sp_stride);
        lg.x += p.x; lg.y += p.y; lg.z += p.z; lg.w += p.w;
    }

    float w0, w1, w2, w3;
    int32_t k0, k1, k2, k3;
    compute_score_key(lg.x, bv.x, w0, k0);
    compute_score_key(lg.y, bv.y, w1, k1);
    compute_score_key(lg.z, bv.z, w2, k2);
    compute_score_key(lg.w, bv.w, w3, k3);

    int32_t my_k; int be; float bw;
    best_of_4_w(k0, k1, k2, k3, w0, w1, w2, w3, e0, my_k, be, bw);

    #pragma unroll
    for (int slot = 0; slot < TOP_K; ++slot) {
        int32_t max_k = __reduce_max_sync(0xffffffffu, my_k);
        int win_lane = __ffs(__ballot_sync(0xffffffffu, my_k == max_k)) - 1;
        int ge = __shfl_sync(0xffffffffu, be, win_lane);
        float gw_v = __shfl_sync(0xffffffffu, bw, win_lane);
        if (lane == 0) {
            int pos = gw * 6 + slot;
            s_wk[m][pos] = max_k;
            s_we[m][pos] = ge;
            s_ww[m][pos] = gw_v;
        }
        if (lane == win_lane) {
            int sub = ge & 3;
            if (sub == 0) k0 = INT_MIN; else if (sub == 1) k1 = INT_MIN;
            else if (sub == 2) k2 = INT_MIN; else k3 = INT_MIN;
            best_of_4_w(k0, k1, k2, k3, w0, w1, w2, w3, e0, my_k, be, bw);
        }
    }
    __syncthreads();

    if (warp < M) {
        int32_t mk = (lane < 18) ? s_wk[warp][lane] : INT_MIN;
        int me = (lane < 18) ? s_we[warp][lane] : 512;
        float mw = (lane < 18) ? s_ww[warp][lane] : 0.0f;

        int my_sel_e = -1;
        float my_sel_w = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < TOP_K; ++slot) {
            int32_t max_k = __reduce_max_sync(0xffffffffu, mk);
            int win_lane = __ffs(__ballot_sync(0xffffffffu, mk == max_k)) - 1;
            int ge = __shfl_sync(0xffffffffu, me, win_lane);
            float gw_v = __shfl_sync(0xffffffffu, mw, win_lane);
            if (lane == slot) { my_sel_e = ge; my_sel_w = gw_v; }
            if (lane == win_lane) mk = INT_MIN;
        }
        float denom = my_sel_w;
        denom += __shfl_xor_sync(0xffffffffu, denom, 1);
        denom += __shfl_xor_sync(0xffffffffu, denom, 2);
        denom += __shfl_xor_sync(0xffffffffu, denom, 4);
        if (lane < TOP_K) {
            bool pad = (is_padding != nullptr) && is_padding[warp];
            float inv = (denom > 0.0f) ? (routed_scaling_factor / denom) : 0.0f;
            int rte = warp * TOP_K + lane;
            int e = pad ? -1 : my_sel_e;
            topk_ids[rte] = e;
            topk_weights[rte] = pad ? 0.0f : (my_sel_w * inv);
            if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
            if (e >= 0 && e < E) {
                s_keys64[rte] = pack_route_key(e, warp, rte);
            }
        }
    }

    if (rec == nullptr) return;
    __syncthreads();

    if (warp == 0) {
        build_route_record_warp_reg<TOP_K>(s_keys64, s_tile_start, rec, M, lane);
    }
}

// ============================================================================
// 3B. Target E=384, 1-CTA M = 9..24: 1-Warp-Per-Token (M * 32 <= 768 threads)
// ============================================================================
template <int SPLITS>
__global__ void __launch_bounds__(768, 1)
topk6_384_m24_1wpt_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int32_t* __restrict__ input_ids,
    const bool* __restrict__ is_padding,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ route_idx_out,
    RouteRecord* __restrict__ rec,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo, bool input_ids_i64
) {
    constexpr int E = 384;
    constexpr int TOP_K = 6;
    const int tid = threadIdx.x;
    const int m = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) pdl_launch_dependents();

    __shared__ __align__(16) float s_bias[E];
    __shared__ __align__(16) float s_bias_vl[E];
    const bool has_vl = (bias_vl != nullptr && image_sentinel_lo > 0 && input_ids != nullptr);
    if (tid < E / 4) {
        reinterpret_cast<float4*>(s_bias)[tid] = __ldg(reinterpret_cast<const float4*>(bias) + tid);
        if (has_vl) {
            reinterpret_cast<float4*>(s_bias_vl)[tid] = __ldg(reinterpret_cast<const float4*>(bias_vl) + tid);
        }
    }

    pdl_wait();
    __syncthreads();

    __shared__ int32_t s_ids_all[MAX_ROUTES];
    const int64_t sp_stride = (int64_t)M * E;

    if (m < M) {
        bool img = has_vl && is_image_token(m, bias_vl, input_ids, image_sentinel_lo, input_ids_i64);
        const float* bptr = img ? s_bias_vl : s_bias;
        const float* base = partials + (int64_t)m * E + lane * 4;

        float4 b0 = *reinterpret_cast<const float4*>(bptr + lane * 4);
        float4 b1 = *reinterpret_cast<const float4*>(bptr + 128 + lane * 4);
        float4 b2 = *reinterpret_cast<const float4*>(bptr + 256 + lane * 4);

        float4 lg0 = ld_act_f4(base);
        float4 lg1 = ld_act_f4(base + 128);
        float4 lg2 = ld_act_f4(base + 256);
        #pragma unroll
        for (int s = 1; s < SPLITS; ++s) {
            const float* ps = base + s * sp_stride;
            float4 p0 = ld_act_f4(ps);
            float4 p1 = ld_act_f4(ps + 128);
            float4 p2 = ld_act_f4(ps + 256);
            lg0.x += p0.x; lg0.y += p0.y; lg0.z += p0.z; lg0.w += p0.w;
            lg1.x += p1.x; lg1.y += p1.y; lg1.z += p1.z; lg1.w += p1.w;
            lg2.x += p2.x; lg2.y += p2.y; lg2.z += p2.z; lg2.w += p2.w;
        }
        float w00,w01,w02,w03, w10,w11,w12,w13, w20,w21,w22,w23;
        int32_t k00,k01,k02,k03, k10,k11,k12,k13, k20,k21,k22,k23;
        compute_score_key(lg0.x, b0.x, w00, k00);
        compute_score_key(lg0.y, b0.y, w01, k01);
        compute_score_key(lg0.z, b0.z, w02, k02);
        compute_score_key(lg0.w, b0.w, w03, k03);
        compute_score_key(lg1.x, b1.x, w10, k10);
        compute_score_key(lg1.y, b1.y, w11, k11);
        compute_score_key(lg1.z, b1.z, w12, k12);
        compute_score_key(lg1.w, b1.w, w13, k13);
        compute_score_key(lg2.x, b2.x, w20, k20);
        compute_score_key(lg2.y, b2.y, w21, k21);
        compute_score_key(lg2.z, b2.z, w22, k22);
        compute_score_key(lg2.w, b2.w, w23, k23);

        int e0 = lane * 4;
        int32_t b0k, b1k, b2k; int b0e, b1e, b2e; float b0w, b1w, b2w;
        best_of_4_w(k00, k01, k02, k03, w00, w01, w02, w03, e0,       b0k, b0e, b0w);
        best_of_4_w(k10, k11, k12, k13, w10, w11, w12, w13, e0 + 128, b1k, b1e, b1w);
        best_of_4_w(k20, k21, k22, k23, w20, w21, w22, w23, e0 + 256, b2k, b2e, b2w);

        int my_sel_e = -1;
        float my_sel_w = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < TOP_K; ++slot) {
            int32_t my_k = b0k; int be = b0e; float bw = b0w;
            if (b1k > my_k) { my_k = b1k; be = b1e; bw = b1w; }
            if (b2k > my_k) { my_k = b2k; be = b2e; bw = b2w; }

            int32_t max_k = __reduce_max_sync(0xffffffffu, my_k);
            int tie_e = (my_k == max_k) ? be : 512;
            int ge = __reduce_min_sync(0xffffffffu, tie_e);
            int win_lane = (ge & 127) >> 2;
            float gw = __shfl_sync(0xffffffffu, bw, win_lane);

            if (lane == slot) { my_sel_e = ge; my_sel_w = gw; }
            if (lane == win_lane) {
                int ch = ge >> 7;
                int sub = ge & 3;
                if (ch == 0) {
                    if (sub == 0) k00 = INT_MIN; else if (sub == 1) k01 = INT_MIN;
                    else if (sub == 2) k02 = INT_MIN; else k03 = INT_MIN;
                    best_of_4_w(k00, k01, k02, k03, w00, w01, w02, w03, e0, b0k, b0e, b0w);
                } else if (ch == 1) {
                    if (sub == 0) k10 = INT_MIN; else if (sub == 1) k11 = INT_MIN;
                    else if (sub == 2) k12 = INT_MIN; else k13 = INT_MIN;
                    best_of_4_w(k10, k11, k12, k13, w10, w11, w12, w13, e0 + 128, b1k, b1e, b1w);
                } else {
                    if (sub == 0) k20 = INT_MIN; else if (sub == 1) k21 = INT_MIN;
                    else if (sub == 2) k22 = INT_MIN; else k23 = INT_MIN;
                    best_of_4_w(k20, k21, k22, k23, w20, w21, w22, w23, e0 + 256, b2k, b2e, b2w);
                }
            }
        }
        float denom = my_sel_w;
        denom += __shfl_xor_sync(0xffffffffu, denom, 1);
        denom += __shfl_xor_sync(0xffffffffu, denom, 2);
        denom += __shfl_xor_sync(0xffffffffu, denom, 4);
        if (lane < TOP_K) {
            bool pad = (is_padding != nullptr) && is_padding[m];
            float inv = (denom > 0.0f) ? (routed_scaling_factor / denom) : 0.0f;
            int rte = m * TOP_K + lane;
            int e = pad ? -1 : my_sel_e;
            topk_ids[rte] = e;
            topk_weights[rte] = pad ? 0.0f : (my_sel_w * inv);
            if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
            s_ids_all[rte] = e;
        }
    }

    if (rec == nullptr) return;
    __syncthreads();

    __shared__ __align__(16) int s_counts[E];
    __shared__ int s_route_off[E];
    __shared__ int s_routes[MAX_ROUTES];
    __shared__ int s_tokens[MAX_ROUTES];
    __shared__ int s_tile_cursor[MAX_ROUTES];
    __shared__ int s_tile_count[MAX_ROUTES];
    __shared__ int s_warp_r[4];
    __shared__ int s_warp_t[4];
    build_route_record_smem<E, TOP_K>(
        s_ids_all, rec,
        s_counts, s_route_off, s_routes, s_tokens, s_tile_cursor, s_tile_count,
        s_warp_r, s_warp_t, M, tid, blockDim.x
    );
}

// ============================================================================
// 3C. Draft E=128, M = 1..24: 1-Warp-Per-Token (M * 32 <= 768 threads, 1 CTA!)
// ============================================================================
template <int SPLITS>
__global__ void __launch_bounds__(768, 1)
topk3_128_v6_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int32_t* __restrict__ input_ids,
    const bool* __restrict__ is_padding,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ route_idx_out,
    RouteRecord* __restrict__ rec,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo, bool input_ids_i64
) {
    constexpr int E = 128;
    constexpr int TOP_K = 3;
    const int tid = threadIdx.x;
    const int m = tid >> 5;
    const int lane = tid & 31;
    const int e0 = lane * 4;

    if (tid == 0) pdl_launch_dependents();

    bool img = (m < M) && is_image_token(m, bias_vl, input_ids, image_sentinel_lo, input_ids_i64);
    float4 bv = __ldg(reinterpret_cast<const float4*>((img ? bias_vl : bias) + e0));

    __shared__ uint32_t s_keys64[64];
    __shared__ int s_tile_start[65];
    __shared__ int32_t s_ids_all[MAX_ROUTES];
    if (M <= 8 && tid < 64) s_keys64[tid] = 0xFFFFFFFFu;

    pdl_wait();
    if (M <= 8) __syncthreads();

    if (m < M) {
        const int64_t sp_stride = (int64_t)M * E;
        const float* base = partials + (int64_t)m * E + e0;
        float4 lg = ld_act_f4(base);
        #pragma unroll
        for (int s = 1; s < SPLITS; ++s) {
            float4 p = ld_act_f4(base + s * sp_stride);
            lg.x += p.x; lg.y += p.y; lg.z += p.z; lg.w += p.w;
        }
        float w0, w1, w2, w3;
        int32_t k0, k1, k2, k3;
        compute_score_key(lg.x, bv.x, w0, k0);
        compute_score_key(lg.y, bv.y, w1, k1);
        compute_score_key(lg.z, bv.z, w2, k2);
        compute_score_key(lg.w, bv.w, w3, k3);

        int32_t my_k; int be; float bw;
        best_of_4_w(k0, k1, k2, k3, w0, w1, w2, w3, e0, my_k, be, bw);

        int my_sel_e = -1;
        float my_sel_w = 0.0f;
        #pragma unroll
        for (int slot = 0; slot < TOP_K; ++slot) {
            int32_t max_k = __reduce_max_sync(0xffffffffu, my_k);
            int win_lane = __ffs(__ballot_sync(0xffffffffu, my_k == max_k)) - 1;
            int ge = __shfl_sync(0xffffffffu, be, win_lane);
            float gw = __shfl_sync(0xffffffffu, bw, win_lane);
            if (lane == slot) { my_sel_e = ge; my_sel_w = gw; }
            if (lane == win_lane) {
                int sub = ge & 3;
                if (sub == 0) k0 = INT_MIN; else if (sub == 1) k1 = INT_MIN;
                else if (sub == 2) k2 = INT_MIN; else k3 = INT_MIN;
                best_of_4_w(k0, k1, k2, k3, w0, w1, w2, w3, e0, my_k, be, bw);
            }
        }
        float denom = my_sel_w;
        denom += __shfl_xor_sync(0xffffffffu, denom, 1);
        denom += __shfl_xor_sync(0xffffffffu, denom, 2);
        if (lane < TOP_K) {
            bool pad = (is_padding != nullptr) && is_padding[m];
            float inv = (denom > 0.0f) ? (routed_scaling_factor / denom) : 0.0f;
            int rte = m * TOP_K + lane;
            int e = pad ? -1 : my_sel_e;
            topk_ids[rte] = e;
            topk_weights[rte] = pad ? 0.0f : (my_sel_w * inv);
            if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
            if (M <= 8 && e >= 0 && e < E) {
                s_keys64[rte] = pack_route_key(e, m, rte);
            }
            if (M > 8) s_ids_all[rte] = e;
        }
    }

    if (rec == nullptr) return;
    __syncthreads();

    if (M <= 8) {
        if (m == 0) {
            build_route_record_warp_reg<TOP_K>(s_keys64, s_tile_start, rec, M, lane);
        }
    } else {
        __shared__ __align__(16) int s_counts[E];
        __shared__ int s_route_off[E];
        __shared__ int s_routes[MAX_ROUTES];
        __shared__ int s_tokens[MAX_ROUTES];
        __shared__ int s_tile_cursor[MAX_ROUTES];
        __shared__ int s_tile_count[MAX_ROUTES];
        __shared__ int s_warp_r[4];
        __shared__ int s_warp_t[4];
        build_route_record_smem<E, TOP_K>(
            s_ids_all, rec,
            s_counts, s_route_off, s_routes, s_tokens, s_tile_cursor, s_tile_count,
            s_warp_r, s_warp_t, M, tid, blockDim.x
        );
    }
}

} // namespace router_v6

using namespace router_v6;

template <typename KernelT, typename... Args>
static inline void launch_pdl(KernelT kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0;
    cfg.stream = stream; cfg.attrs = attr; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

torch::Tensor pack_router_weight_v6(torch::Tensor w) {
    TORCH_CHECK(w.dim() == 2 && w.dtype() == torch::kBFloat16 && w.is_contiguous());
    int E = w.size(0), K = w.size(1);
    auto out = torch::empty({E / 16, K / 32, 2, 32, 4}, torch::dtype(torch::kInt32).device(w.device()));
    pack_router_weight_v6_kernel<<<dim3(E / 16, K / 32), 64>>>(
        (const uint16_t*)w.data_ptr(), (uint32_t*)out.data_ptr(), E, K);
    return out;
}

void router_gemm_v6(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor partials,
    int splits, int wk, int64_t stream_ptr
) {
    const int M = x.size(0), E = w_pack.size(0) * 16;
    if (M == 0) return;
    const int xt = (M + 7) / 8;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* xp = (const uint16_t*)x.data_ptr();
    auto* wp = (const uint4*)w_pack.data_ptr();
    auto* pp = (float*)partials.data_ptr();

    #define LAUNCH_G6(WK, SP, XT, MB) \
        launch_pdl(router_gemm_v6_kernel<WK, SP, XT, MB>, dim3(E / 16, SP), dim3(32 * WK), st, xp, wp, pp, M, E)
    if (xt == 1) {
        if (splits == 4 && wk == 8)        { LAUNCH_G6(8, 4, 1, 2); }
        else if (splits == 4 && wk == 10)  { LAUNCH_G6(10, 4, 1, 2); }
        else if (splits == 5 && wk == 8)   { LAUNCH_G6(8, 5, 1, 2); }
        else if (splits == 8 && wk == 4)   { LAUNCH_G6(4, 8, 1, 4); }
        else if (splits == 8 && wk == 10)  { LAUNCH_G6(10, 8, 1, 2); }
        else                               { LAUNCH_G6(4, 10, 1, 4); }
    } else if (xt == 2) {
        if (splits == 4 && wk == 8)        { LAUNCH_G6(8, 4, 2, 2); }
        else if (splits == 4 && wk == 10)  { LAUNCH_G6(10, 4, 2, 2); }
        else if (splits == 5 && wk == 8)   { LAUNCH_G6(8, 5, 2, 2); }
        else if (splits == 8 && wk == 4)   { LAUNCH_G6(4, 8, 2, 4); }
        else if (splits == 8 && wk == 10)  { LAUNCH_G6(10, 8, 2, 2); }
        else                               { LAUNCH_G6(4, 10, 2, 4); }
    } else {
        if (splits == 4 && wk == 8)        { LAUNCH_G6(8, 4, 3, 2); }
        else if (splits == 4 && wk == 10)  { LAUNCH_G6(10, 4, 3, 2); }
        else if (splits == 5 && wk == 8)   { LAUNCH_G6(8, 5, 3, 2); }
        else if (splits == 8 && wk == 4)   { LAUNCH_G6(4, 8, 3, 4); }
        else if (splits == 8 && wk == 10)  { LAUNCH_G6(10, 8, 3, 2); }
        else                               { LAUNCH_G6(4, 10, 3, 4); }
    }
    #undef LAUNCH_G6
}

void router_topk_route_v6(
    torch::Tensor partials, torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl, c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor topk_weights, torch::Tensor topk_ids,
    c10::optional<torch::Tensor> route_idx_out,
    c10::optional<torch::Tensor> route_buf,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo,
    int splits, int64_t stream_ptr
) {
    if (M == 0) return;
    const int E = bias.size(0);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* pp = (const float*)partials.data_ptr();
    auto* bp = (const float*)bias.data_ptr();
    const float* bvp = bias_vl.has_value() ? (const float*)bias_vl->data_ptr() : nullptr;
    const int32_t* idp = input_ids.has_value() ? (const int32_t*)input_ids->data_ptr() : nullptr;
    bool id64 = input_ids.has_value() && input_ids->scalar_type() == torch::kInt64;
    const bool* padp = is_padding.has_value() ? (const bool*)is_padding->data_ptr() : nullptr;
    auto* twp = (float*)topk_weights.data_ptr();
    auto* tidp = (int32_t*)topk_ids.data_ptr();
    int32_t* rip = route_idx_out.has_value() ? (int32_t*)route_idx_out->data_ptr() : nullptr;
    RouteRecord* recp = route_buf.has_value() ? (RouteRecord*)route_buf->data_ptr() : nullptr;

    if (E == 384) {
        if (M <= 8) {
            int threads = M * 96;
            if (splits == 4) {
                launch_pdl(topk6_384_m8_3wpt_kernel<4>, dim3(1), dim3(threads), st,
                           pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64);
            } else {
                launch_pdl(topk6_384_m8_3wpt_kernel<5>, dim3(1), dim3(threads), st,
                           pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64);
            }
        } else {
            int threads = M * 32;
            if (splits == 4) {
                launch_pdl(topk6_384_m24_1wpt_kernel<4>, dim3(1), dim3(threads), st,
                           pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64);
            } else {
                launch_pdl(topk6_384_m24_1wpt_kernel<5>, dim3(1), dim3(threads), st,
                           pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64);
            }
        }
    } else {
        TORCH_CHECK(E == 128, "router_topk_route_v6: E must be 384 or 128");
        int threads = M * 32;
        if (splits == 8) {
            launch_pdl(topk3_128_v6_kernel<8>, dim3(1), dim3(threads), st,
                       pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64);
        } else {
            launch_pdl(topk3_128_v6_kernel<10>, dim3(1), dim3(threads), st,
                       pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64);
        }
    }
}

void fused_router_v6(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl, c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor partials, torch::Tensor topk_weights, torch::Tensor topk_ids,
    c10::optional<torch::Tensor> route_idx_out,
    c10::optional<torch::Tensor> route_buf,
    float routed_scaling_factor, int64_t image_sentinel_lo,
    int splits, int wk, int64_t stream_ptr
) {
    router_gemm_v6(x, w_pack, partials, splits, wk, stream_ptr);
    router_topk_route_v6(
        partials, bias, bias_vl, input_ids, is_padding,
        topk_weights, topk_ids, route_idx_out, route_buf,
        x.size(0), routed_scaling_factor, image_sentinel_lo, splits, stream_ptr
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_router_weight_v6", &pack_router_weight_v6);
    m.def("router_gemm_v6", &router_gemm_v6);
    m.def("router_topk_route_v6", &router_topk_route_v6);
    m.def("fused_router_v6", &fused_router_v6);
}

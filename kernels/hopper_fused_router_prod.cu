#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// Hopper SM90a Fused Router V5:
//   Kernel 1: Pre-packed MMA Split-K BF16 GEMV (~2.8 us)
//   Kernel 2: M-CTA parallel (grid=M, block=96 = 3 warps/token, float4 vectorized!)
//             Each CTA runs its token's reduce + dsv4_topk on its own SM in parallel,
//             then atomic ticket picks the last CTA to build RouteRecord (0 extra launch!).

__device__ __forceinline__ int ld_global_cg_s32(const int* ptr) {
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_cg_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_w_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t ld_act_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_act_f4(const void* ptr) {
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

template <int WARPS_K, int SPLITS, int X_TILES, int MIN_BLOCKS>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLOCKS)
router_bf16_mma_v5_kernel(
    const uint16_t* __restrict__ x,
    const uint4* __restrict__ w_pack,
    float* __restrict__ partials,
    int M, int E
) {
    constexpr int K = 5120;
    constexpr int K32 = K / 32;
    constexpr int K32_PER_SPLIT = K32 / SPLITS;
    constexpr int N_ITERS = K32_PER_SPLIT / WARPS_K;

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

    if constexpr (X_TILES == 1 && N_ITERS == 4) {
        int k0 = kg_base, k1 = k0 + WARPS_K, k2 = k1 + WARPS_K, k3 = k2 + WARPS_K;
        uint4 a0l = ld_w_v4(w_tile + (int64_t)k0 * 64), a0h = ld_w_v4(w_tile + (int64_t)k0 * 64 + 32);
        uint4 a1l = ld_w_v4(w_tile + (int64_t)k1 * 64), a1h = ld_w_v4(w_tile + (int64_t)k1 * 64 + 32);
        uint4 a2l = ld_w_v4(w_tile + (int64_t)k2 * 64), a2h = ld_w_v4(w_tile + (int64_t)k2 * 64 + 32);
        uint4 a3l = ld_w_v4(w_tile + (int64_t)k3 * 64), a3h = ld_w_v4(w_tile + (int64_t)k3 * 64 + 32);
        pdl_wait();
        auto mma_it = [&](uint4 a_lo, uint4 a_hi, int kg) {
            uint32_t b0_0 = 0, b0_1 = 0, b1_0 = 0, b1_1 = 0;
            if (r < M) {
                const uint16_t* xr = x + (int64_t)r * K + kg * 32;
                b0_0 = ld_act_u32(xr + q * 2);
                b0_1 = ld_act_u32(xr + q * 2 + 8);
                b1_0 = ld_act_u32(xr + 16 + q * 2);
                b1_1 = ld_act_u32(xr + 16 + q * 2 + 8);
            }
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a_lo.x, a_lo.y, a_lo.z, a_lo.w, b0_0, b0_1);
            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a_hi.x, a_hi.y, a_hi.z, a_hi.w, b1_0, b1_1);
        };
        mma_it(a0l, a0h, k0);
        mma_it(a1l, a1h, k1);
        mma_it(a2l, a2h, k2);
        mma_it(a3l, a3h, k3);
    } else {
        #pragma unroll
        for (int it = 0; it < N_ITERS; ++it) {
            const int kg = kg_base + it * WARPS_K;
            const int k0 = kg * 32;
            uint4 a_lo = ld_w_v4(w_tile + (int64_t)kg * 64);
            uint4 a_hi = ld_w_v4(w_tile + (int64_t)kg * 64 + 32);
            if (it == 0) pdl_wait();

            #pragma unroll
            for (int t = 0; t < X_TILES; ++t) {
                int row_m = t * 8 + r;
                uint32_t b0_0 = 0, b0_1 = 0, b1_0 = 0, b1_1 = 0;
                if (row_m < M) {
                    const uint16_t* xr = x + (int64_t)row_m * K + k0;
                    b0_0 = ld_act_u32(xr + q * 2);
                    b0_1 = ld_act_u32(xr + q * 2 + 8);
                    b1_0 = ld_act_u32(xr + 16 + q * 2);
                    b1_1 = ld_act_u32(xr + 16 + q * 2 + 8);
                }
                mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a_lo.x, a_lo.y, a_lo.z, a_lo.w, b0_0, b0_1);
                mma_m16n8k16_bf16(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a_hi.x, a_hi.y, a_hi.z, a_hi.w, b1_0, b1_1);
            }
        }
    }

    constexpr int X_ROWS = X_TILES * 8;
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
            for (int w_i = 1; w_i < WARPS_K; ++w_i) {
                v.x += s_red[w_i][m][col4];
                v.y += s_red[w_i][m][col4 + 1];
                v.z += s_red[w_i][m][col4 + 2];
                v.w += s_red[w_i][m][col4 + 3];
            }
            *reinterpret_cast<float4*>(dst_split + (int64_t)m * E + col4) = v;
        }
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

constexpr int MAX_ROUTES = 192;
struct RouteRecord {
    int num_tiles;
    int tile_expert[MAX_ROUTES];
    int tile_count[MAX_ROUTES];
    int tile_token[MAX_ROUTES * 8];
    int tile_route[MAX_ROUTES * 8];
};

__device__ __forceinline__ void warp_bitonic_sort_64(uint32_t s[64], int lane) {
    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            int low_mask = j - 1;
            int i = ((lane & ~low_mask) << 1) | (lane & low_mask);
            int ixj = i | j;
            uint32_t a = s[i], b = s[ixj];
            if ((a > b) == ((i & k) == 0)) { s[i] = b; s[ixj] = a; }
            __syncwarp();
        }
    }
}

// Kernel 2 V8c: grid=(M), block=(96) [3 warps/token, 1 float4/thread!]
//   - Per-warp register Top-6 over 128 experts -> ONLY 1 __syncthreads() (down from 12!)
//   - Normal L1-cached __ldg reads of partials (L1 auto-invalidated across kernel launch)
//   - FAST_M8 (M <= 8): Last CTA builds RouteRecord in 1 warp via warp_bitonic_sort_64 (0 __syncthreads()!)
//   - General (M > 8): Last CTA uses 96-thread s_counts scan
template <int SPLITS, bool FAST_M8>
__global__ void __launch_bounds__(96, 8)
parallel_topk_route_v5_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int32_t* __restrict__ input_ids,
    const bool* __restrict__ is_padding,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ route_idx_out,
    RouteRecord* __restrict__ rec,
    int32_t* __restrict__ ticket,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo, bool input_ids_i64
) {
    constexpr int E = 384;
    constexpr int TOP_K = 6;
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..95
    const int warp = tid >> 5;   // 0..2
    const int lane = tid & 31;   // 0..31
    const int e0 = tid * 4;

    bool is_img = false;
    if (bias_vl != nullptr && image_sentinel_lo > 0 && input_ids != nullptr) {
        int64_t tok = input_ids_i64
            ? reinterpret_cast<const int64_t*>(input_ids)[m]
            : static_cast<int64_t>(input_ids[m]);
        is_img = (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
    }
    // Load bias BEFORE pdl_wait()!
    float4 bv = __ldg(reinterpret_cast<const float4*>((is_img ? bias_vl : bias) + e0));
    pdl_wait();

    const int64_t sp_stride = (int64_t)M * E;
    const float* base = partials + (int64_t)m * E + e0;
    float4 lg = ld_act_f4(base);
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        float4 p = ld_act_f4(base + s * sp_stride);
        lg.x += p.x; lg.y += p.y; lg.z += p.z; lg.w += p.w;
    }

    float lgs[4] = {lg.x, lg.y, lg.z, lg.w};
    float bs[4] = {bv.x, bv.y, bv.z, bv.w};
    float w_val[4], cur[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float sp = (lgs[k] > 20.0f) ? lgs[k] : __logf(1.0f + __expf(lgs[k]));
        float wt = sqrtf(sp);
        float sc = wt + bs[k];
        if (sc != sc) sc = -1e30f;
        w_val[k] = wt;
        cur[k] = sc;
    }

    // Each of the 3 warps finds its own Top-6 over 128 experts in registers (0 __syncthreads()!)
    __shared__ float s_wsc[3][TOP_K];
    __shared__ float s_ww[3][TOP_K];
    __shared__ int   s_we[3][TOP_K];

    #pragma unroll
    for (int slot = 0; slot < TOP_K; ++slot) {
        float best_sc = cur[0], best_w = w_val[0]; int best_e = e0;
        if (cur[1] > best_sc) { best_sc = cur[1]; best_e = e0 + 1; best_w = w_val[1]; }
        if (cur[2] > best_sc) { best_sc = cur[2]; best_e = e0 + 2; best_w = w_val[2]; }
        if (cur[3] > best_sc) { best_sc = cur[3]; best_e = e0 + 3; best_w = w_val[3]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sc = __shfl_xor_sync(0xffffffff, best_sc, off);
            int o_e = __shfl_xor_sync(0xffffffff, best_e, off);
            float o_w = __shfl_xor_sync(0xffffffff, best_w, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                best_sc = o_sc; best_e = o_e; best_w = o_w;
            }
        }
        if (lane == 0) {
            s_wsc[warp][slot] = best_sc;
            s_ww[warp][slot]  = best_w;
            s_we[warp][slot]  = best_e;
        }
        if (best_e >= e0 && best_e < e0 + 4) cur[best_e - e0] = -INFINITY;
    }
    __syncthreads();

    if constexpr (FAST_M8) {
        if (warp != 0) return;
        int is_last = 0;
        if (lane == 0) {
            int idx[3] = {0, 0, 0};
            float sel_w[TOP_K];
            int sel_id[TOP_K];
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) {
                float sc0 = s_wsc[0][idx[0]], sc1 = s_wsc[1][idx[1]], sc2 = s_wsc[2][idx[2]];
                int e_0 = s_we[0][idx[0]], e_1 = s_we[1][idx[1]], e_2 = s_we[2][idx[2]];
                int bw = 0; float bsc = sc0; int be = e_0;
                if (sc1 > bsc || (sc1 == bsc && e_1 < be)) { bw = 1; bsc = sc1; be = e_1; }
                if (sc2 > bsc || (sc2 == bsc && e_2 < be)) { bw = 2; bsc = sc2; be = e_2; }
                sel_id[s] = be;
                sel_w[s] = s_ww[bw][idx[bw]++];
            }
            bool pad = (is_padding != nullptr) && is_padding[m];
            float denom = 1e-20f;
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) denom += sel_w[s];
            float inv = routed_scaling_factor / denom;
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) {
                int rte = m * TOP_K + s;
                int e = pad ? -1 : sel_id[s];
                topk_ids[rte] = e;
                topk_weights[rte] = pad ? 0.0f : (sel_w[s] * inv);
                if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
            }
            if (rec != nullptr) {
                __threadfence();
                int done = atomicAdd(ticket, 1) + 1;
                if (done == M) {
                    atomicExch(ticket, 0);
                    is_last = 1;
                }
            }
        }
        is_last = __shfl_sync(0xffffffff, is_last, 0);
        if (!is_last) return;

        // 1-warp ZERO-__syncthreads() RouteRecord via 64-element bitonic sort (M <= 8 -> <= 48 routes, <= 8 per expert!)
        const int total_routes = M * TOP_K;
        __shared__ uint32_t s_keys[64];
        uint32_t k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu;
        if (lane < total_routes) {
            int e = ld_global_cg_s32(topk_ids + lane);
            if (e >= 0 && e < E) k0 = (static_cast<uint32_t>(e) << 8) | static_cast<uint32_t>(lane);
        }
        if (lane + 32 < total_routes) {
            int e = ld_global_cg_s32(topk_ids + lane + 32);
            if (e >= 0 && e < E) k1 = (static_cast<uint32_t>(e) << 8) | static_cast<uint32_t>(lane + 32);
        }
        s_keys[lane] = k0;
        s_keys[lane + 32] = k1;
        __syncwarp();

        warp_bitonic_sort_64(s_keys, lane);

        uint32_t v0 = s_keys[lane], v1 = s_keys[lane + 32];
        int e0_s = (v0 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v0 >> 8);
        int e1_s = (v1 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v1 >> 8);
        int prev0 = (lane == 0) ? -2 : ((s_keys[lane - 1] == 0xFFFFFFFFu) ? -1 : static_cast<int>(s_keys[lane - 1] >> 8));
        int prev1 = (s_keys[lane + 31] == 0xFFFFFFFFu) ? -1 : static_cast<int>(s_keys[lane + 31] >> 8);
        bool start0 = (e0_s >= 0) && (e0_s != prev0);
        bool start1 = (e1_s >= 0) && (e1_s != prev1);

        uint32_t mask0 = __ballot_sync(0xffffffff, start0);
        uint32_t mask1 = __ballot_sync(0xffffffff, start1);
        int n_tiles0 = __popc(mask0);
        int total_tiles = n_tiles0 + __popc(mask1);
        if (lane == 0) rec->num_tiles = total_tiles;

        int total_valid = __popc(__ballot_sync(0xffffffff, e0_s >= 0))
                        + __popc(__ballot_sync(0xffffffff, e1_s >= 0));

        __shared__ int s_tile_start[65];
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
        __syncwarp();

        int total_slots = total_tiles * 8;
        for (int slot = lane; slot < total_slots; slot += 32) {
            int t = slot >> 3, j = slot & 7;
            int st_idx = s_tile_start[t];
            int cnt = s_tile_start[t + 1] - st_idx;
            if (j < cnt) {
                int rte = static_cast<int>(s_keys[st_idx + j] & 0xFFu);
                rec->tile_route[slot] = rte;
                rec->tile_token[slot] = rte / TOP_K;
            } else {
                rec->tile_route[slot] = -1;
                rec->tile_token[slot] = -1;
            }
        }
        __syncwarp();
        if (lane == 0) pdl_launch_dependents();
        return;
    }

    __shared__ int is_last;
    if (tid == 0) {
        int idx[3] = {0, 0, 0};
        float sel_w[TOP_K];
        int sel_id[TOP_K];
        #pragma unroll
        for (int s = 0; s < TOP_K; ++s) {
            float sc0 = s_wsc[0][idx[0]], sc1 = s_wsc[1][idx[1]], sc2 = s_wsc[2][idx[2]];
            int e_0 = s_we[0][idx[0]], e_1 = s_we[1][idx[1]], e_2 = s_we[2][idx[2]];
            int bw = 0; float bsc = sc0; int be = e_0;
            if (sc1 > bsc || (sc1 == bsc && e_1 < be)) { bw = 1; bsc = sc1; be = e_1; }
            if (sc2 > bsc || (sc2 == bsc && e_2 < be)) { bw = 2; bsc = sc2; be = e_2; }
            sel_id[s] = be;
            sel_w[s] = s_ww[bw][idx[bw]++];
        }
        bool pad = (is_padding != nullptr) && is_padding[m];
        float denom = 1e-20f;
        #pragma unroll
        for (int s = 0; s < TOP_K; ++s) denom += sel_w[s];
        float inv = routed_scaling_factor / denom;
        #pragma unroll
        for (int s = 0; s < TOP_K; ++s) {
            int rte = m * TOP_K + s;
            int e = pad ? -1 : sel_id[s];
            topk_ids[rte] = e;
            topk_weights[rte] = pad ? 0.0f : (sel_w[s] * inv);
            if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
        }
        if (rec != nullptr) {
            __threadfence();
            int done = atomicAdd(ticket, 1) + 1;
            if (done == M) {
                atomicExch(ticket, 0);
                is_last = 1;
            } else {
                is_last = 0;
            }
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (!is_last) return;

    // Last CTA builds RouteRecord in ~0.8 us using 96 threads!
    __shared__ int s_counts[E];
    __shared__ int s_route_off[E];
    __shared__ int s_warp_r[3], s_warp_t[3];
    __shared__ int s_routes[MAX_ROUTES], s_tokens[MAX_ROUTES], s_tile_cursor[MAX_ROUTES];

    #pragma unroll
    for (int k = 0; k < 4; ++k) s_counts[tid + k * 96] = 0;
    __syncthreads();

    const int total_routes = M * TOP_K;
    for (int i = tid; i < total_routes; i += 96) {
        int e = ld_global_cg_s32(topk_ids + i);
        if (e >= 0 && e < E) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    // Each thread holds 4 consecutive experts e0..e0+3 -> local scan then 3-warp scan!
    int c0 = s_counts[e0], c1 = s_counts[e0+1], c2 = s_counts[e0+2], c3 = s_counts[e0+3];
    int t0 = (c0 + 7) >> 3, t1 = (c1 + 7) >> 3, t2 = (c2 + 7) >> 3, t3 = (c3 + 7) >> 3;
    int rc = c0 + c1 + c2 + c3;
    int rt = t0 + t1 + t2 + t3;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int pc = __shfl_up_sync(0xffffffff, rc, off);
        int pt = __shfl_up_sync(0xffffffff, rt, off);
        if (lane >= off) { rc += pc; rt += pt; }
    }
    if (lane == 31) { s_warp_r[warp] = rc; s_warp_t[warp] = rt; }
    __syncthreads();

    int wr_base = (warp == 1) ? s_warp_r[0] : ((warp == 2) ? (s_warp_r[0] + s_warp_r[1]) : 0);
    int wt_base = (warp == 1) ? s_warp_t[0] : ((warp == 2) ? (s_warp_t[0] + s_warp_t[1]) : 0);
    int total_tiles = s_warp_t[0] + s_warp_t[1] + s_warp_t[2];
    if (tid == 0) rec->num_tiles = total_tiles;

    int cur_r = wr_base + rc - (c0 + c1 + c2 + c3);
    int cur_t = wt_base + rt - (t0 + t1 + t2 + t3);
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
            s_tile_cursor[cur_t] = cur_r;
            rem -= take; cur_r += take; cur_t++;
        }
    }
    __syncthreads();

    for (int i = tid; i < total_routes; i += 96) {
        int e = ld_global_cg_s32(topk_ids + i);
        if (e >= 0 && e < E) {
            int pos = s_route_off[e] + atomicAdd(&s_counts[e], 1);
            s_routes[pos] = i;
            s_tokens[pos] = i / TOP_K;
        }
    }
    __syncthreads();

    int total_slots = total_tiles * 8;
    for (int slot = tid; slot < total_slots; slot += 96) {
        int t = slot >> 3, j = slot & 7;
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

// Draft Router V5 Kernel 2: E=128, TOP_K=3 -> 1 SINGLE WARP (32 threads = 1 float4/thread)!
// Zero __syncthreads(), builds RouteRecord directly in the last CTA!
template <int SPLITS>
__global__ void __launch_bounds__(32, 16)
parallel_topk3_route_128_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int32_t* __restrict__ input_ids,
    const bool* __restrict__ is_padding,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ route_idx_out,
    RouteRecord* __restrict__ rec,
    int32_t* __restrict__ ticket,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo, bool input_ids_i64
) {
    constexpr int E = 128;
    constexpr int TOP_K = 3;
    const int m = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const int e0 = lane * 4;

    bool is_img = false;
    if (bias_vl != nullptr && image_sentinel_lo > 0 && input_ids != nullptr) {
        int64_t tok = input_ids_i64
            ? reinterpret_cast<const int64_t*>(input_ids)[m]
            : static_cast<int64_t>(input_ids[m]);
        is_img = (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
    }
    // Load bias BEFORE pdl_wait()!
    float4 bv = *reinterpret_cast<const float4*>((is_img ? bias_vl : bias) + e0);
    pdl_wait();

    const int64_t sp_stride = (int64_t)M * E;
    const float* base = partials + (int64_t)m * E + e0;
    float4 lg = ld_global_cg_f4(base);
    #pragma unroll
    for (int s = 1; s < SPLITS; ++s) {
        float4 p = ld_global_cg_f4(base + s * sp_stride);
        lg.x += p.x; lg.y += p.y; lg.z += p.z; lg.w += p.w;
    }

    float lgs[4] = {lg.x, lg.y, lg.z, lg.w};
    float bs[4] = {bv.x, bv.y, bv.z, bv.w};
    float w_val[4], cur[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float sp = (lgs[k] > 20.0f) ? lgs[k] : __logf(1.0f + __expf(lgs[k]));
        float wt = sqrtf(sp);
        float sc = wt + bs[k];
        if (sc != sc) sc = -1e30f;
        w_val[k] = wt;
        cur[k] = sc;
    }

    float sel_w[TOP_K];
    int sel_id[TOP_K];
    #pragma unroll
    for (int slot = 0; slot < TOP_K; ++slot) {
        float best_sc = cur[0], best_w = w_val[0]; int best_e = e0;
        if (cur[1] > best_sc) { best_sc = cur[1]; best_e = e0 + 1; best_w = w_val[1]; }
        if (cur[2] > best_sc) { best_sc = cur[2]; best_e = e0 + 2; best_w = w_val[2]; }
        if (cur[3] > best_sc) { best_sc = cur[3]; best_e = e0 + 3; best_w = w_val[3]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sc = __shfl_xor_sync(0xffffffff, best_sc, off);
            int o_e = __shfl_xor_sync(0xffffffff, best_e, off);
            float o_w = __shfl_xor_sync(0xffffffff, best_w, off);
            if (o_sc > best_sc || (o_sc == best_sc && o_e < best_e)) {
                best_sc = o_sc; best_e = o_e; best_w = o_w;
            }
        }
        sel_id[slot] = best_e;
        sel_w[slot] = best_w;
        if (best_e >= e0 && best_e < e0 + 4) cur[best_e - e0] = -INFINITY;
    }

    int is_last = 0;
    if (lane == 0) {
        bool pad = (is_padding != nullptr) && is_padding[m];
        float denom = 1e-20f;
        #pragma unroll
        for (int s = 0; s < TOP_K; ++s) denom += sel_w[s];
        float inv = routed_scaling_factor / denom;
        #pragma unroll
        for (int s = 0; s < TOP_K; ++s) {
            int rte = m * TOP_K + s;
            int e = pad ? -1 : sel_id[s];
            topk_ids[rte] = e;
            topk_weights[rte] = pad ? 0.0f : (sel_w[s] * inv);
            if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
        }
        if (rec != nullptr) {
            __threadfence();
            int done = atomicAdd(ticket, 1) + 1;
            if (done == M) {
                atomicExch(ticket, 0);
                is_last = 1;
            }
        }
    }
    is_last = __shfl_sync(0xffffffff, is_last, 0);
    if (!is_last) return;

    __shared__ int s_counts[E];
    __shared__ int s_route_off[E];
    __shared__ int s_routes[MAX_ROUTES], s_tokens[MAX_ROUTES], s_tile_cursor[MAX_ROUTES];

    #pragma unroll
    for (int k = 0; k < 4; ++k) s_counts[lane + k * 32] = 0;
    __syncwarp();

    const int total_routes = M * TOP_K;
    for (int i = lane; i < total_routes; i += 32) {
        int e = ld_global_cg_s32(topk_ids + i);
        if (e >= 0 && e < E) atomicAdd(&s_counts[e], 1);
    }
    __syncwarp();

    int c0 = s_counts[e0], c1 = s_counts[e0+1], c2 = s_counts[e0+2], c3 = s_counts[e0+3];
    int t0 = (c0 + 7) >> 3, t1 = (c1 + 7) >> 3, t2 = (c2 + 7) >> 3, t3 = (c3 + 7) >> 3;
    int rc = c0 + c1 + c2 + c3;
    int rt = t0 + t1 + t2 + t3;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int pc = __shfl_up_sync(0xffffffff, rc, off);
        int pt = __shfl_up_sync(0xffffffff, rt, off);
        if (lane >= off) { rc += pc; rt += pt; }
    }
    int total_tiles = __shfl_sync(0xffffffff, rt, 31);
    if (lane == 0) rec->num_tiles = total_tiles;

    int cur_r = rc - (c0 + c1 + c2 + c3);
    int cur_t = rt - (t0 + t1 + t2 + t3);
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
            s_tile_cursor[cur_t] = cur_r;
            rem -= take; cur_r += take; cur_t++;
        }
    }
    __syncwarp();

    for (int i = lane; i < total_routes; i += 32) {
        int e = ld_global_cg_s32(topk_ids + i);
        if (e >= 0 && e < E) {
            int pos = s_route_off[e] + atomicAdd(&s_counts[e], 1);
            s_routes[pos] = i;
            s_tokens[pos] = i / TOP_K;
        }
    }
    __syncwarp();

    int total_slots = total_tiles * 8;
    for (int slot = lane; slot < total_slots; slot += 32) {
        int t = slot >> 3, j = slot & 7;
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
    __syncwarp();
    if (lane == 0) pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Router V9b: Single-CTA 1-warp-per-token (M <= 8, 1..8 warps = 32..256 thr)
//   - Zero __threadfence(), zero atomicAdd(ticket), zero global topk_ids re-read!
//   - ONLY ONE __syncthreads(), uses 1 SM instead of M SMs (zero shared_experts contention!)
//   - Exact 0.0 bit-for-bit match with V5 + dsv4_topk!
// ---------------------------------------------------------------------------
template <int SPLITS>
__global__ void __launch_bounds__(256, 4)
single_cta_topk_route_v9b_kernel(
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

    bool is_img = false;
    if (m < M && bias_vl != nullptr && image_sentinel_lo > 0 && input_ids != nullptr) {
        int64_t tok = input_ids_i64
            ? reinterpret_cast<const int64_t*>(input_ids)[m]
            : static_cast<int64_t>(input_ids[m]);
        is_img = (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
    }
    const float* bptr = is_img ? bias_vl : bias;
    float4 b0 = __ldg(reinterpret_cast<const float4*>(bptr + lane * 4));
    float4 b1 = __ldg(reinterpret_cast<const float4*>(bptr + 128 + lane * 4));
    float4 b2 = __ldg(reinterpret_cast<const float4*>(bptr + 256 + lane * 4));
    pdl_wait();

    __shared__ uint32_t s_keys[64];
    for (int i = tid; i < 64; i += blockDim.x) s_keys[i] = 0xFFFFFFFFu;
    __syncthreads(); // ensures s_keys init complete even when M == 1 (32 threads)

    if (m < M) {
        const int64_t sp_stride = (int64_t)M * E;
        const float* base = partials + (int64_t)m * E + lane * 4;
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
        float lgs[12] = {lg0.x,lg0.y,lg0.z,lg0.w, lg1.x,lg1.y,lg1.z,lg1.w, lg2.x,lg2.y,lg2.z,lg2.w};
        float bs[12]  = {b0.x,b0.y,b0.z,b0.w,    b1.x,b1.y,b1.z,b1.w,    b2.x,b2.y,b2.z,b2.w};
        float wv[12], sc[12];
        int eids[12];
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            int ch = k >> 2, sub = k & 3;
            eids[k] = ch * 128 + lane * 4 + sub;
            float sp = (lgs[k] > 20.0f) ? lgs[k] : __logf(1.0f + __expf(lgs[k]));
            float wt = sqrtf(sp);
            float s_v = wt + bs[k];
            if (s_v != s_v) s_v = -1e30f;
            wv[k] = wt;
            sc[k] = s_v;
        }

        float sel_w[TOP_K];
        int   sel_e[TOP_K];
        #pragma unroll
        for (int slot = 0; slot < TOP_K; ++slot) {
            float bsc = sc[0], bw = wv[0]; int be = eids[0]; int bk = 0;
            #pragma unroll
            for (int k = 1; k < 12; ++k) {
                if (sc[k] > bsc) { bsc = sc[k]; bw = wv[k]; be = eids[k]; bk = k; }
            }
            float gsc = bsc, gw = bw; int ge = be;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float osc = __shfl_xor_sync(0xffffffff, gsc, off);
                int   oe  = __shfl_xor_sync(0xffffffff, ge, off);
                float ow  = __shfl_xor_sync(0xffffffff, gw, off);
                if (osc > gsc || (osc == gsc && oe < ge)) { gsc = osc; ge = oe; gw = ow; }
            }
            if (lane == 0) { sel_e[slot] = ge; sel_w[slot] = gw; }
            if (be == ge) sc[bk] = -INFINITY;
        }
        if (lane == 0) {
            bool pad = (is_padding != nullptr) && is_padding[m];
            float denom = 1e-20f;
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) denom += sel_w[s];
            float inv = routed_scaling_factor / denom;
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) {
                int rte = m * TOP_K + s;
                int e = pad ? -1 : sel_e[s];
                topk_ids[rte] = e;
                topk_weights[rte] = pad ? 0.0f : (sel_w[s] * inv);
                if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
                if (e >= 0 && e < E) {
                    s_keys[rte] = (static_cast<uint32_t>(e) << 8) | static_cast<uint32_t>(rte);
                }
            }
        }
    }

    if (rec == nullptr) return;
    __syncthreads();

    if (m == 0) {
        warp_bitonic_sort_64(s_keys, lane);
        uint32_t v0 = s_keys[lane], v1 = s_keys[lane + 32];
        int e0_s = (v0 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v0 >> 8);
        int e1_s = (v1 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v1 >> 8);
        int prev0 = (lane == 0) ? -2 : ((s_keys[lane - 1] == 0xFFFFFFFFu) ? -1 : static_cast<int>(s_keys[lane - 1] >> 8));
        int prev1 = (s_keys[lane + 31] == 0xFFFFFFFFu) ? -1 : static_cast<int>(s_keys[lane + 31] >> 8);
        bool start0 = (e0_s >= 0) && (e0_s != prev0);
        bool start1 = (e1_s >= 0) && (e1_s != prev1);
        uint32_t mask0 = __ballot_sync(0xffffffff, start0);
        uint32_t mask1 = __ballot_sync(0xffffffff, start1);
        int n_tiles0 = __popc(mask0);
        int total_tiles = n_tiles0 + __popc(mask1);
        if (lane == 0) rec->num_tiles = total_tiles;
        int total_valid = __popc(__ballot_sync(0xffffffff, e0_s >= 0))
                        + __popc(__ballot_sync(0xffffffff, e1_s >= 0));
        __shared__ int s_tile_start[65];
        if (start0) { int t = __popc(mask0 & ((1u << lane) - 1u)); s_tile_start[t] = lane; rec->tile_expert[t] = e0_s; }
        if (start1) { int t = n_tiles0 + __popc(mask1 & ((1u << lane) - 1u)); s_tile_start[t] = lane + 32; rec->tile_expert[t] = e1_s; }
        if (lane == 0) s_tile_start[total_tiles] = total_valid;
        __syncwarp();
        for (int t = lane; t < total_tiles; t += 32) rec->tile_count[t] = s_tile_start[t + 1] - s_tile_start[t];
        __syncwarp();
        int total_slots = total_tiles * 8;
        for (int slot = lane; slot < total_slots; slot += 32) {
            int t = slot >> 3, j = slot & 7;
            int st_idx = s_tile_start[t];
            int cnt = s_tile_start[t + 1] - st_idx;
            if (j < cnt) {
                int rte = static_cast<int>(s_keys[st_idx + j] & 0xFFu);
                rec->tile_route[slot] = rte;
                rec->tile_token[slot] = rte / TOP_K;
            } else {
                rec->tile_route[slot] = -1;
                rec->tile_token[slot] = -1;
            }
        }
        __syncwarp();
        if (lane == 0) pdl_launch_dependents();
    }
}

template <int SPLITS>
__global__ void __launch_bounds__(256, 4)
single_cta_topk3_route_128_v9b_kernel(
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

    bool is_img = false;
    if (m < M && bias_vl != nullptr && image_sentinel_lo > 0 && input_ids != nullptr) {
        int64_t tok = input_ids_i64
            ? reinterpret_cast<const int64_t*>(input_ids)[m]
            : static_cast<int64_t>(input_ids[m]);
        is_img = (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
    }
    float4 bv = __ldg(reinterpret_cast<const float4*>((is_img ? bias_vl : bias) + e0));
    pdl_wait();

    __shared__ uint32_t s_keys[64];
    for (int i = tid; i < 64; i += blockDim.x) s_keys[i] = 0xFFFFFFFFu;
    __syncthreads();

    if (m < M) {
        const int64_t sp_stride = (int64_t)M * E;
        const float* base = partials + (int64_t)m * E + e0;
        float4 lg = ld_act_f4(base);
        #pragma unroll
        for (int s = 1; s < SPLITS; ++s) {
            float4 p = ld_act_f4(base + s * sp_stride);
            lg.x += p.x; lg.y += p.y; lg.z += p.z; lg.w += p.w;
        }
        float lgs[4] = {lg.x, lg.y, lg.z, lg.w};
        float bs[4]  = {bv.x, bv.y, bv.z, bv.w};
        float wv[4], cur[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sp = (lgs[k] > 20.0f) ? lgs[k] : __logf(1.0f + __expf(lgs[k]));
            float wt = sqrtf(sp);
            float sc = wt + bs[k];
            if (sc != sc) sc = -1e30f;
            wv[k] = wt;
            cur[k] = sc;
        }
        float sel_w[TOP_K];
        int   sel_e[TOP_K];
        #pragma unroll
        for (int slot = 0; slot < TOP_K; ++slot) {
            float bsc = cur[0], bw = wv[0]; int be = e0;
            if (cur[1] > bsc) { bsc = cur[1]; be = e0 + 1; bw = wv[1]; }
            if (cur[2] > bsc) { bsc = cur[2]; be = e0 + 2; bw = wv[2]; }
            if (cur[3] > bsc) { bsc = cur[3]; be = e0 + 3; bw = wv[3]; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float osc = __shfl_xor_sync(0xffffffff, bsc, off);
                int   oe  = __shfl_xor_sync(0xffffffff, be, off);
                float ow  = __shfl_xor_sync(0xffffffff, bw, off);
                if (osc > bsc || (osc == bsc && oe < be)) { bsc = osc; be = oe; bw = ow; }
            }
            if (lane == 0) { sel_e[slot] = be; sel_w[slot] = bw; }
            if (be >= e0 && be < e0 + 4) cur[be - e0] = -INFINITY;
        }
        if (lane == 0) {
            bool pad = (is_padding != nullptr) && is_padding[m];
            float denom = 1e-20f;
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) denom += sel_w[s];
            float inv = routed_scaling_factor / denom;
            #pragma unroll
            for (int s = 0; s < TOP_K; ++s) {
                int rte = m * TOP_K + s;
                int e = pad ? -1 : sel_e[s];
                topk_ids[rte] = e;
                topk_weights[rte] = pad ? 0.0f : (sel_w[s] * inv);
                if (route_idx_out != nullptr) route_idx_out[rte] = pad ? -1 : rte;
                if (e >= 0 && e < E) {
                    s_keys[rte] = (static_cast<uint32_t>(e) << 8) | static_cast<uint32_t>(rte);
                }
            }
        }
    }

    if (rec == nullptr) return;
    __syncthreads();

    if (m == 0) {
        warp_bitonic_sort_64(s_keys, lane);
        uint32_t v0 = s_keys[lane], v1 = s_keys[lane + 32];
        int e0_s = (v0 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v0 >> 8);
        int e1_s = (v1 == 0xFFFFFFFFu) ? -1 : static_cast<int>(v1 >> 8);
        int prev0 = (lane == 0) ? -2 : ((s_keys[lane - 1] == 0xFFFFFFFFu) ? -1 : static_cast<int>(s_keys[lane - 1] >> 8));
        int prev1 = (s_keys[lane + 31] == 0xFFFFFFFFu) ? -1 : static_cast<int>(s_keys[lane + 31] >> 8);
        bool start0 = (e0_s >= 0) && (e0_s != prev0);
        bool start1 = (e1_s >= 0) && (e1_s != prev1);
        uint32_t mask0 = __ballot_sync(0xffffffff, start0);
        uint32_t mask1 = __ballot_sync(0xffffffff, start1);
        int n_tiles0 = __popc(mask0);
        int total_tiles = n_tiles0 + __popc(mask1);
        if (lane == 0) rec->num_tiles = total_tiles;
        int total_valid = __popc(__ballot_sync(0xffffffff, e0_s >= 0))
                        + __popc(__ballot_sync(0xffffffff, e1_s >= 0));
        __shared__ int s_tile_start[65];
        if (start0) { int t = __popc(mask0 & ((1u << lane) - 1u)); s_tile_start[t] = lane; rec->tile_expert[t] = e0_s; }
        if (start1) { int t = n_tiles0 + __popc(mask1 & ((1u << lane) - 1u)); s_tile_start[t] = lane + 32; rec->tile_expert[t] = e1_s; }
        if (lane == 0) s_tile_start[total_tiles] = total_valid;
        __syncwarp();
        for (int t = lane; t < total_tiles; t += 32) rec->tile_count[t] = s_tile_start[t + 1] - s_tile_start[t];
        __syncwarp();
        int total_slots = total_tiles * 8;
        for (int slot = lane; slot < total_slots; slot += 32) {
            int t = slot >> 3, j = slot & 7;
            int st_idx = s_tile_start[t];
            int cnt = s_tile_start[t + 1] - st_idx;
            if (j < cnt) {
                int rte = static_cast<int>(s_keys[st_idx + j] & 0xFFu);
                rec->tile_route[slot] = rte;
                rec->tile_token[slot] = rte / TOP_K;
            } else {
                rec->tile_route[slot] = -1;
                rec->tile_token[slot] = -1;
            }
        }
        __syncwarp();
        if (lane == 0) pdl_launch_dependents();
    }
}

__global__ void pack_router_weight_v5_kernel(const uint16_t* __restrict__ w, uint32_t* __restrict__ w_pack, int E, int K) {
    const int n_tile = blockIdx.x, kg = blockIdx.y, tid = threadIdx.x;
    const int h = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int n0 = n_tile * 16, k0 = kg * 32 + h * 16, K32 = K >> 5;
    uint32_t* dst = w_pack + (((int64_t)n_tile * K32 + kg) * 64 + tid) * 4;
    dst[0] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r) * K + k0 + q * 2);
    dst[1] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r + 8) * K + k0 + q * 2);
    dst[2] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r) * K + k0 + 8 + q * 2);
    dst[3] = *reinterpret_cast<const uint32_t*>(w + (int64_t)(n0 + r + 8) * K + k0 + 8 + q * 2);
}

torch::Tensor pack_router_weight(torch::Tensor w) {
    int E = w.size(0), K = w.size(1);
    auto out = torch::empty({E / 16, K / 32, 2, 32, 4}, torch::dtype(torch::kInt32).device(w.device()));
    pack_router_weight_v5_kernel<<<dim3(E / 16, K / 32), 64>>>((const uint16_t*)w.data_ptr(), (uint32_t*)out.data_ptr(), E, K);
    return out;
}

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

void router_gemm_v5(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor partials,
    int splits, int wk, int64_t stream_ptr
) {
    int M = x.size(0), E = w_pack.size(0) * 16;
    int xt = (M + 7) / 8;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* xp = (const uint16_t*)x.data_ptr();
    auto* wp = (const uint4*)w_pack.data_ptr();
    auto* pp = (float*)partials.data_ptr();

    #define LAUNCH_G(WK, SP, XT, MB) \
        launch_pdl(router_bf16_mma_v5_kernel<WK, SP, XT, MB>, dim3(E / 16, SP), dim3(32 * WK), stream, xp, wp, pp, M, E)

    if (xt == 1) {
        if (splits == 4 && wk == 8) { LAUNCH_G(8, 4, 1, 6); }
        else if (splits == 5 && wk == 8) { LAUNCH_G(8, 5, 1, 2); }
        else if (splits == 10 && wk == 4) { LAUNCH_G(4, 10, 1, 4); }
        else if (splits == 16 && wk == 2) { LAUNCH_G(2, 16, 1, 16); }
        else { LAUNCH_G(4, 8, 1, 12); }
    } else if (xt == 2) {
        if (splits == 5 && wk == 8) { LAUNCH_G(8, 5, 2, 4); }
        else if (splits == 10 && wk == 4) { LAUNCH_G(4, 10, 2, 6); }
        else if (splits == 8 && wk == 4) { LAUNCH_G(4, 8, 2, 6); }
        else { LAUNCH_G(8, 4, 2, 4); }
    } else {
        if (splits == 10 && wk == 4) { LAUNCH_G(4, 10, 3, 4); }
        else if (splits == 8 && wk == 4) { LAUNCH_G(4, 8, 3, 4); }
        else { LAUNCH_G(8, 5, 3, 4); }
    }
    #undef LAUNCH_G
}

void router_topk_route_v5(
    torch::Tensor partials, torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl, c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor topk_weights, torch::Tensor topk_ids,
    c10::optional<torch::Tensor> route_idx_out,
    c10::optional<torch::Tensor> route_buf, torch::Tensor ticket,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo,
    int splits, int64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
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
    auto* tkp = (int32_t*)ticket.data_ptr();

    #define LAUNCH_T(SP) \
        if (M <= 8) { \
            launch_pdl(single_cta_topk_route_v9b_kernel<SP>, dim3(1), dim3(M * 32), stream, \
                       pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64); \
        } else { \
            launch_pdl(parallel_topk_route_v5_kernel<SP, false>, dim3(M), dim3(96), stream, \
                       pp, bp, bvp, idp, padp, twp, tidp, rip, recp, tkp, M, routed_scaling_factor, image_sentinel_lo, id64); \
        }

    if (splits == 4) { LAUNCH_T(4); }
    else if (splits == 5) { LAUNCH_T(5); }
    else { LAUNCH_T(8); }
    #undef LAUNCH_T
}

void router_topk3_route_128(
    torch::Tensor partials, torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl, c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor topk_weights, torch::Tensor topk_ids,
    c10::optional<torch::Tensor> route_idx_out,
    c10::optional<torch::Tensor> route_buf, torch::Tensor ticket,
    int M, float routed_scaling_factor, int64_t image_sentinel_lo,
    int splits, int64_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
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
    auto* tkp = (int32_t*)ticket.data_ptr();

    #define LAUNCH_T128(SP) \
        if (M <= 8) { \
            launch_pdl(single_cta_topk3_route_128_v9b_kernel<SP>, dim3(1), dim3(M * 32), stream, \
                       pp, bp, bvp, idp, padp, twp, tidp, rip, recp, M, routed_scaling_factor, image_sentinel_lo, id64); \
        } else { \
            launch_pdl(parallel_topk3_route_128_kernel<SP>, dim3(M), dim3(32), stream, \
                       pp, bp, bvp, idp, padp, twp, tidp, rip, recp, tkp, M, routed_scaling_factor, image_sentinel_lo, id64); \
        }

    if (splits == 10) { LAUNCH_T128(10); }
    else if (splits == 16) { LAUNCH_T128(16); }
    else if (splits == 5) { LAUNCH_T128(5); }
    else { LAUNCH_T128(8); }
    #undef LAUNCH_T128
}

void fused_router_v5(
    torch::Tensor x, torch::Tensor w_pack, torch::Tensor bias,
    c10::optional<torch::Tensor> bias_vl, c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor partials, torch::Tensor topk_weights, torch::Tensor topk_ids,
    c10::optional<torch::Tensor> route_buf, torch::Tensor ticket,
    float routed_scaling_factor, int64_t image_sentinel_lo,
    int splits, int wk, int64_t stream_ptr
) {
    router_gemm_v5(x, w_pack, partials, splits, wk, stream_ptr);
    router_topk_route_v5(
        partials, bias, bias_vl, input_ids, is_padding,
        topk_weights, topk_ids, c10::nullopt, route_buf, ticket,
        x.size(0), routed_scaling_factor, image_sentinel_lo, splits, stream_ptr
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_router_weight", &pack_router_weight);
    m.def("router_gemm_v5", &router_gemm_v5);
    m.def("router_topk_route_v5", &router_topk_route_v5);
    m.def("router_topk3_route_128", &router_topk3_route_128);
    m.def("fused_router_v5", &fused_router_v5);
}

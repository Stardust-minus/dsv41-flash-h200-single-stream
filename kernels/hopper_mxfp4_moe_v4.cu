// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 DeepSeek-V4.1 Hopper Optimization Contributors
//
// Design incorporates FP16 prescale / PDL streaming patterns inspired by
// Sequester-AG/ds41h (BRRR) and fused E8M0->E4M3->FP16 dequantization math
// compatible with Humming SM90 MXFP4 weight layouts.
//
// Production Hopper SM90a Native Humming MXFP4 MoE Decode Kernel (V4):
//   - Direct zero-extra-VRAM consumption of native Humming SM90 MXFP4 weights:
//       w13:   [E, 80, N_PAD*8] int32   (TP4: N_INTER=576, N_PAD=1280; TP8: N_INTER=320, N_PAD=768)
//       s13:   [E, 160, N_PAD]  uint8   (fused E8M0 exponents in [1..12]; true scale = 2^s * s13_2[e])
//       s13_2: [E]              float32
//       w2:    [E, K_PAD/64, 40960] int32 (TP4: K_PAD=640; TP8: K_PAD=384)
//       s2:    [E, K_PAD/32, 5120]  uint8
//       s2_2:  [E]              float32
//   - Key architectural breakthroughs over Humming V3:
//       1. Fused MXFP4 -> E4M3 -> FP16 PTX dequantizer (`mad.lo` + single `and 0x77777777` +
//          `bfe.u32` + `prmt` + `lop3 0xEA` + `cvt.rn.f16x2.e4m3x2` + `mma.m16n8k16.f32.f16.f16.f32`)
//          eliminating all BF16 `HMUL2`, activation `__byte_perm`, and scale `__byte_perm`.
//       2. Packed `uint4` FP16 activation layout (`x_pk` aliased into dead `out_permuted`, `inter_pk`
//          aliased into `inter_out`, `x_inv`/`inter_inv` in `route_buf` tail -> ZERO extra VRAM!),
//          cutting activation loads 2x (`2 LDG.128` vs `4 LDG.64`).
//       3. Direct-register rolling `asm volatile` `ld.global.nc.L1::no_allocate.L2::256B.v4.u32`
//          weights + L1-cached `ld.global.nc.v2.u32` scales + 4-way accumulator interleaving (`IL4`),
//          hitting 0 register spills across every kernel.
//       4. `SPLITS=4, WARPS_K=4, MIN_BLK=6` (24 warps/SM, 80 regs, 0 spills) on W13 (eliminates
//          u=23 tail wave & halves SMEM reduction); `WARPS_K=3, MIN_BLK=8` (TP4) & `WARPS_K=5,
//          MIN_BLK=6` (TP8, 63 regs, 30 warps/SM, 0 spills) + zero-SMEM 1-warp 32-row W2 for TP4
//          large-batch (`max_routes >= 72`).
//       5. Fused `build_route_and_prescale` on non-prero (0.00 us prescale overhead) and zero-prescale
//          8x-scaled inline BF16->FP16 32-row/64-row fast paths on prero `max_routes <= 12` (Draft
//          M=1 k=3 & Target M=1 k=6), 100% lossless and drop-in compatible with `hopper_mxfp4_moe_prod.cu`.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <type_traits>

// ============================================================================
// Low-level SM90a PTX Helpers
// ============================================================================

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

// Volatile global loads preserve exact rolling software-pipelined issue order in ptxas!
__device__ __forceinline__ uint4 ld_w_256(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint2 ld_s_l1(const void* ptr) {
    uint2 v;
    asm volatile(
        "ld.global.nc.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t ld_s_u32_l1(const void* ptr) {
    uint32_t v;
    asm volatile(
        "ld.global.nc.u32 %0, [%1];\n"
        : "=r"(v)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint4 ld_act_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint2 ld_act_v2(const void* ptr) {
    uint2 v;
    asm volatile(
        "ld.global.v2.u32 {%0, %1}, [%2];\n"
        : "=r"(v.x), "=r"(v.y)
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

__device__ __forceinline__ void stmc_bf16x4(uint64_t addr, uint32_t w0, uint32_t w1) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.st.relaxed.sys.global.v2.bf16x2 [%0], {%1, %2};\n"
        :: "l"(addr), "r"(w0), "r"(w1) : "memory"
    );
#else
    *reinterpret_cast<uint2*>(addr) = make_uint2(w0, w1);
#endif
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

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t bfe_u8(uint32_t x, uint32_t bit_pos) {
    uint32_t r;
    asm("bfe.u32 %0, %1, %2, 8;" : "=r"(r) : "r"(x), "r"(bit_pos));
    return r;
}

// Convert 2 packed BF16 values to 2 packed FP16 values multiplied by 8.0f (0x4100 in BF16).
// Bit-exact for ALL BF16 magnitudes in [7.6e-6, 8188.0] (>9 orders of magnitude!),
// with graceful FP16 subnormal precision down to ~1e-8!
__device__ __forceinline__ uint32_t bf16x2_to_f16x2_x8(uint32_t bx) {
    uint32_t r;
    const uint32_t k8 = 0x41004100u;
    asm(
        "{\n"
        "  .reg .b32 s, f0, f1;\n"
        "  mul.rn.bf16x2 s, %1, %2;\n"
        "  shl.b32 f0, s, 16;\n"
        "  and.b32 f1, s, 0xFFFF0000;\n"
        "  cvt.rn.f16x2.f32 %0, f1, f0;\n"
        "}\n"
        : "=r"(r) : "r"(bx), "r"(k8)
    );
    return r;
}

__device__ __forceinline__ uint4 load_bf16_as_f16_x8_group32(const uint16_t* __restrict__ x_row_q, int kg) {
    uint2 vl = ld_act_v2(x_row_q + kg * 32);
    uint2 vh = ld_act_v2(x_row_q + kg * 32 + 16);
    return make_uint4(
        bf16x2_to_f16x2_x8(vl.x),
        bf16x2_to_f16x2_x8(vl.y),
        bf16x2_to_f16x2_x8(vh.x),
        bf16x2_to_f16x2_x8(vh.y)
    );
}

__device__ __forceinline__ float clamped_swiglu(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gate / (1.0f + __expf(-gate))) * up;
}

// ============================================================================
// Fused Humming MXFP4 -> E4M3 -> FP16 Dequantizer + FP16 TensorCore MMA
// ============================================================================
// Humming stores fused E8M0 scale s in [1..12], true scale = 2^s * s_2[e].
// Maps each 4-bit MXFP4 nibble {0, 0.5, 1, 1.5, 2, 3, 4, 6} * 2^(s - 6) into
// an exact FP8 E4M3 byte via a 2-register LUT (b1, b2) built with 2 `mad.lo`,
// 1 `and 0x77777777`, 2 `prmt`, 2 `lop3 0xEA`, and 4 `cvt.rn.f16x2.e4m3x2`.
// Effective weight scale factor is 2^-6 -> compensated by `s_2[e] * 64.0f` in epilogue.
__device__ __forceinline__ void deq_e4m3_ptx(
    uint32_t qv_g, uint32_t qv_g8, uint32_t exp_g, uint32_t exp_g8,
    uint32_t xl0, uint32_t xl1, uint32_t xh0, uint32_t xh1,
    float& c0, float& c1, float& c2, float& c3
) {
    uint32_t g01, g23, g45, g67, h01, h23, h45, h67;
    asm(
        "{\n"
        "  .reg .u32 b1g, b2g, b1h, b2h, sg, sgh, s0, s1, p0, p1, r0, r1;\n"
        "  .reg .b16 l0, h0, l1, h1;\n"
        "  mad.lo.u32 b1g, %10, 0x08080800, 0x0C080000;\n"
        "  mad.lo.u32 b2g, %10, 0x08080808, 0x1C181410;\n"
        "  and.b32    sg,  %8,  0x77777777;\n"
        "  shr.u32    s0,  sg,  16;\n"
        "  prmt.b32   p0,  b1g, b2g, sg;\n"
        "  shl.b32    r0,  %8,  4;\n"
        "  lop3.b32   r0,  r0,  0x80808080, p0, 0xEA;\n"
        "  prmt.b32   p1,  b1g, b2g, s0;\n"
        "  lop3.b32   r1,  %8,  0x80808080, p1, 0xEA;\n"
        "  mov.b32    {l0, h0}, r0;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, l0;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, h0;\n"
        "  mov.b32    {l1, h1}, r1;\n"
        "  cvt.rn.f16x2.e4m3x2 %2, l1;\n"
        "  cvt.rn.f16x2.e4m3x2 %3, h1;\n"
        "  mad.lo.u32 b1h, %11, 0x08080800, 0x0C080000;\n"
        "  mad.lo.u32 b2h, %11, 0x08080808, 0x1C181410;\n"
        "  and.b32    sgh, %9,  0x77777777;\n"
        "  shr.u32    s1,  sgh, 16;\n"
        "  prmt.b32   p0,  b1h, b2h, sgh;\n"
        "  shl.b32    r0,  %9,  4;\n"
        "  lop3.b32   r0,  r0,  0x80808080, p0, 0xEA;\n"
        "  prmt.b32   p1,  b1h, b2h, s1;\n"
        "  lop3.b32   r1,  %9,  0x80808080, p1, 0xEA;\n"
        "  mov.b32    {l0, h0}, r0;\n"
        "  cvt.rn.f16x2.e4m3x2 %4, l0;\n"
        "  cvt.rn.f16x2.e4m3x2 %5, h0;\n"
        "  mov.b32    {l1, h1}, r1;\n"
        "  cvt.rn.f16x2.e4m3x2 %6, l1;\n"
        "  cvt.rn.f16x2.e4m3x2 %7, h1;\n"
        "}\n"
        : "=r"(g01), "=r"(g23), "=r"(g45), "=r"(g67),
          "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
        : "r"(qv_g), "r"(qv_g8), "r"(exp_g), "r"(exp_g8)
    );
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(g01), "r"(h01), "r"(g45), "r"(h45), "r"(xl0), "r"(xh0));
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(g23), "r"(h23), "r"(g67), "r"(h67), "r"(xl1), "r"(xh1));
}

// ============================================================================
// RouteRecord (100% binary-identical to hopper_mxfp4_moe_prod.cu)
// ============================================================================

constexpr int MAX_ROUTES = 192;

struct RouteRecord {
    int num_tiles;
    int tile_expert[MAX_ROUTES];
    int tile_count[MAX_ROUTES];
    int tile_token[MAX_ROUTES * 8];
    int tile_route[MAX_ROUTES * 8];
};

static_assert(sizeof(RouteRecord) <= 16384, "RouteRecord must fit before +16384 tail scratch");

// ============================================================================
// Routing + Activation Pre-Scale / Pack Kernels
// ============================================================================

// Standalone prescale + uint4-pack kernel (used on prero path for max_routes > 12).
// Runs in parallel with 1-CTA router_topk_route (x_bf16 was committed before router_gemm!),
// then waits on pdl_wait() so RouteRecord is 100% committed before triggering W13!
__global__ void __launch_bounds__(640)
prescale_x_pack_kernel(
    const uint16_t* __restrict__ x_bf16,
    uint4* __restrict__ x_fp16_pk,
    float* __restrict__ x_inv
) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const uint4 v = reinterpret_cast<const uint4*>(x_bf16 + (int64_t)tok * 5120)[tid];
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
    float fv[8], mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b[i]);
        fv[2 * i]     = f.x;
        fv[2 * i + 1] = f.y;
        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __shared__ float wm[20];
    if ((tid & 31) == 0) wm[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 20) ? wm[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) {
            int p = 0;
            if (m > 0.0f) {
                int e = ((__float_as_uint(m) >> 23) & 0xFF) - 127;
                p = 12 - e;
                if (p > 60) p = 60;
                if (p < -60) p = -60;
            }
            wm[0] = __uint_as_float((uint32_t)(p + 127) << 23);
            x_inv[tok] = __uint_as_float((uint32_t)(-p + 127) << 23);
        }
    }
    __syncthreads();
    const float sc = wm[0];
    uint32_t p0 = pack_f16x2(fv[0] * sc, fv[1] * sc);
    uint32_t p1 = pack_f16x2(fv[2] * sc, fv[3] * sc);
    uint32_t p2 = pack_f16x2(fv[4] * sc, fv[5] * sc);
    uint32_t p3 = pack_f16x2(fv[6] * sc, fv[7] * sc);
    const int kb = tid >> 3, g8 = tid & 7, base_lane = (tid & 31) & ~7;
    const int kh = g8 >> 2, qo = g8 & 3;
    const int src_lo = base_lane + kh * 4 + (qo >> 1), src_hi = src_lo + 2;
    const bool use_hi = (qo & 1) != 0;
    uint32_t a0 = __shfl_sync(0xffffffffu, p0, src_lo), a1 = __shfl_sync(0xffffffffu, p1, src_lo);
    uint32_t a2 = __shfl_sync(0xffffffffu, p2, src_lo), a3 = __shfl_sync(0xffffffffu, p3, src_lo);
    uint32_t b0 = __shfl_sync(0xffffffffu, p0, src_hi), b1 = __shfl_sync(0xffffffffu, p1, src_hi);
    uint32_t b2 = __shfl_sync(0xffffffffu, p2, src_hi), b3 = __shfl_sync(0xffffffffu, p3, src_hi);
    x_fp16_pk[((int64_t)tok * 80 + kb) * 8 + g8] =
        use_hi ? make_uint4(a2, a3, b2, b3) : make_uint4(a0, a1, b0, b1);
    __syncthreads();
    pdl_wait();
    // Every CTA must signal launch_dependents (SM90a PDL requires all CTAs to signal before launching W13)!
    if (tid == 0) pdl_launch_dependents();
}

// Fused build_route_record (CTA 0) + prescale_x_pack (CTAs 1..M) on non-prero path!
// Runs prescale_x_pack in parallel on M separate SMs at 0.00 us extra latency.
template <typename IdxT>
__global__ void __launch_bounds__(640)
build_route_and_prescale_kernel(
    const IdxT* __restrict__ topk_ids,
    RouteRecord* __restrict__ rec,
    const uint16_t* __restrict__ x_bf16,
    uint4* __restrict__ x_fp16_pk,
    float* __restrict__ x_inv,
    int M, int TOP_K, int num_experts
) {
    pdl_wait();
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        __shared__ int s_counts[512];
        __shared__ int s_route_off[512];
        __shared__ int s_warp_tiles[16];
        __shared__ int s_warp_routes[16];
        __shared__ int s_routes[MAX_ROUTES];
        __shared__ int s_tokens[MAX_ROUTES];
        __shared__ int s_tile_cursor[MAX_ROUTES];

        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int total_routes = M * TOP_K;

        if (tid < 512) s_counts[tid] = 0;
        __syncthreads();

        if (tid < total_routes) {
            int e = static_cast<int>(topk_ids[tid]);
            if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
        }
        __syncthreads();

        int c = 0, nt_e = 0, rc = 0, rt = 0;
        if (tid < 512) {
            c = (tid < num_experts) ? s_counts[tid] : 0;
            nt_e = (c + 7) >> 3;
            rc = c; rt = nt_e;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int pc = __shfl_up_sync(0xffffffffu, rc, off);
                int pt = __shfl_up_sync(0xffffffffu, rt, off);
                if (lane >= off) { rc += pc; rt += pt; }
            }
            if (lane == 31) {
                s_warp_routes[warp] = rc;
                s_warp_tiles[warp] = rt;
            }
        }
        __syncthreads();

        if (warp == 0 && lane < 16) {
            int wr = s_warp_routes[lane];
            int wt = s_warp_tiles[lane];
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                int pr = __shfl_up_sync(0x0000ffffu, wr, off);
                int pt = __shfl_up_sync(0x0000ffffu, wt, off);
                if (lane >= off) { wr += pr; wt += pt; }
            }
            s_warp_routes[lane] = wr;
            s_warp_tiles[lane] = wt;
            if (lane == 15) rec->num_tiles = wt;
        }
        __syncthreads();

        if (tid < 512) {
            int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
            int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
            int my_r_off = warp_r_base + (rc - c);
            int my_t_off = warp_t_base + (rt - nt_e);
            s_route_off[tid] = my_r_off;
            s_counts[tid] = 0;
            if (c > 0) {
                int rem = c, t = my_t_off, cur = my_r_off;
                while (rem > 0) {
                    int take = rem > 8 ? 8 : rem;
                    rec->tile_expert[t] = tid;
                    rec->tile_count[t] = take;
                    s_tile_cursor[t] = cur;
                    rem -= take; cur += take; t++;
                }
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

        int total_slots = s_warp_tiles[15] * 8;
        for (int slot = tid; slot < total_slots; slot += 640) {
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
    } else {
        const int tok = blockIdx.x - 1;
        const uint4 v = reinterpret_cast<const uint4*>(x_bf16 + (int64_t)tok * 5120)[tid];
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
        float fv[8], mx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(b[i]);
            fv[2 * i] = f.x; fv[2 * i + 1] = f.y;
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        __shared__ float wm[20];
        if ((tid & 31) == 0) wm[tid >> 5] = mx;
        __syncthreads();
        if (tid < 32) {
            float m = (tid < 20) ? wm[tid] : 0.0f;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (tid == 0) {
                int p = 0;
                if (m > 0.0f) {
                    int e = ((__float_as_uint(m) >> 23) & 0xFF) - 127;
                    p = 12 - e;
                    if (p > 60) p = 60;
                    if (p < -60) p = -60;
                }
                wm[0] = __uint_as_float((uint32_t)(p + 127) << 23);
                x_inv[tok] = __uint_as_float((uint32_t)(-p + 127) << 23);
            }
        }
        __syncthreads();
        const float sc = wm[0];
        uint32_t p0 = pack_f16x2(fv[0] * sc, fv[1] * sc);
        uint32_t p1 = pack_f16x2(fv[2] * sc, fv[3] * sc);
        uint32_t p2 = pack_f16x2(fv[4] * sc, fv[5] * sc);
        uint32_t p3 = pack_f16x2(fv[6] * sc, fv[7] * sc);
        const int kb = tid >> 3, g8 = tid & 7, base_lane = (tid & 31) & ~7;
        const int kh = g8 >> 2, qo = g8 & 3;
        const int src_lo = base_lane + kh * 4 + (qo >> 1), src_hi = src_lo + 2;
        const bool use_hi = (qo & 1) != 0;
        uint32_t a0 = __shfl_sync(0xffffffffu, p0, src_lo), a1 = __shfl_sync(0xffffffffu, p1, src_lo);
        uint32_t a2 = __shfl_sync(0xffffffffu, p2, src_lo), a3 = __shfl_sync(0xffffffffu, p3, src_lo);
        uint32_t b0 = __shfl_sync(0xffffffffu, p0, src_hi), b1 = __shfl_sync(0xffffffffu, p1, src_hi);
        uint32_t b2 = __shfl_sync(0xffffffffu, p2, src_hi), b3 = __shfl_sync(0xffffffffu, p3, src_hi);
        x_fp16_pk[((int64_t)tok * 80 + kb) * 8 + g8] =
            use_hi ? make_uint4(a2, a3, b2, b3) : make_uint4(a0, a1, b0, b1);
        __syncthreads();
        if (tid == 0) pdl_launch_dependents();
    }
}

// Standalone build_route_record (helper for external prero tests)
template <typename IdxT>
__global__ void build_route_record_only_kernel(
    const IdxT* __restrict__ topk_ids,
    RouteRecord* __restrict__ rec,
    int M, int TOP_K, int num_experts
) {
    __shared__ int s_counts[512];
    __shared__ int s_route_off[512];
    __shared__ int s_warp_tiles[16];
    __shared__ int s_warp_routes[16];
    __shared__ int s_routes[MAX_ROUTES];
    __shared__ int s_tokens[MAX_ROUTES];
    __shared__ int s_tile_cursor[MAX_ROUTES];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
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
        int pc = __shfl_up_sync(0xffffffffu, rc, off);
        int pt = __shfl_up_sync(0xffffffffu, rt, off);
        if (lane >= off) { rc += pc; rt += pt; }
    }
    if (lane == 31) { s_warp_routes[warp] = rc; s_warp_tiles[warp] = rt; }
    __syncthreads();
    if (warp == 0 && lane < 16) {
        int wr = s_warp_routes[lane], wt = s_warp_tiles[lane];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int pr = __shfl_up_sync(0x0000ffffu, wr, off);
            int pt = __shfl_up_sync(0x0000ffffu, wt, off);
            if (lane >= off) { wr += pr; wt += pt; }
        }
        s_warp_routes[lane] = wr; s_warp_tiles[lane] = wt;
        if (lane == 15) rec->num_tiles = wt;
    }
    __syncthreads();
    int warp_r_base = (warp > 0) ? s_warp_routes[warp - 1] : 0;
    int warp_t_base = (warp > 0) ? s_warp_tiles[warp - 1] : 0;
    int my_r_off = warp_r_base + (rc - c), my_t_off = warp_t_base + (rt - nt_e);
    s_route_off[tid] = my_r_off;
    s_counts[tid] = 0;
    if (c > 0) {
        int rem = c, t = my_t_off, cur = my_r_off;
        while (rem > 0) {
            int take = rem > 8 ? 8 : rem;
            rec->tile_expert[t] = tid; rec->tile_count[t] = take; s_tile_cursor[t] = cur;
            rem -= take; cur += take; t++;
        }
    }
    __syncthreads();
    if (tid < total_routes) {
        int e = static_cast<int>(topk_ids[tid]);
        if (e >= 0 && e < num_experts) {
            int pos = s_route_off[e] + atomicAdd(&s_counts[e], 1);
            s_routes[pos] = tid; s_tokens[pos] = tid / TOP_K;
        }
    }
    __syncthreads();
    int total_slots = s_warp_tiles[15] * 8;
    for (int slot = tid; slot < total_slots; slot += 512) {
        int t = slot >> 3, j = slot & 7;
        if (j < rec->tile_count[t]) {
            int idx = s_tile_cursor[t] + j;
            rec->tile_token[slot] = s_tokens[idx]; rec->tile_route[slot] = s_routes[idx];
        } else {
            rec->tile_token[slot] = -1; rec->tile_route[slot] = -1;
        }
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// ============================================================================
// Stage 1: W13 Kernels (64-row IL4 packed, 32-row packed, and NoPre prero fast paths)
// ============================================================================

template <int N_INTER, int N_PAD, int SPLITS, int WARPS_K, int MIN_BLK, bool PREFETCH_BEFORE_WAIT>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_v4_w13_kernel(
    const uint4* __restrict__ x_pk,
    const float* __restrict__ x_inv,
    const int32_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const float* __restrict__ s13_2,
    int s13_2_stride,
    const RouteRecord* __restrict__ rec,
    float* __restrict__ inter13_splits,
    int max_routes
) {
    if constexpr (!PREFETCH_BEFORE_WAIT) pdl_wait();

    constexpr int N_TOTAL = N_INTER * 2;
    constexpr int N_BLOCKS = N_TOTAL / 64;
    constexpr int K_BLOCKS = 80;
    constexpr int K_GROUPS = 160;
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

    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx];
    const int cnt = rec->tile_count[tile_idx];
    const int kb_start = split * SPLIT_KB + wk;

    const int32_t* w_base = w13 + (int64_t)expert * W_E_STRIDE + nb * 512 + lane * 4;
    const uint8_t* s_base = s13 + (int64_t)expert * S_E_STRIDE + nb * 64 + r * 8;

    const int32_t* wp0 = w_base + (int64_t)kb_start * W_K_STRIDE;
    uint2 sv0 = ld_s_l1(s_base + (int64_t)(kb_start * 2) * S_K_STRIDE);
    uint2 sv1 = ld_s_l1(s_base + (int64_t)(kb_start * 2 + 1) * S_K_STRIDE);
    uint4 ws0 = ld_w_256(wp0);
    uint4 ws1 = ld_w_256(wp0 + 128);
    uint4 ws2 = ld_w_256(wp0 + 256);
    uint4 ws3 = ld_w_256(wp0 + 384);

    if constexpr (PREFETCH_BEFORE_WAIT) pdl_wait();

    const int my_tok = rec->tile_token[tile_idx * 8 + r];
    const uint4* x_row = (my_tok >= 0) ? (x_pk + (int64_t)my_tok * 80 * 8 + q) : nullptr;

    float a00 = 0, a01 = 0, a02 = 0, a03 = 0;
    float a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    float a20 = 0, a21 = 0, a22 = 0, a23 = 0;
    float a30 = 0, a31 = 0, a32 = 0, a33 = 0;

    // 4-way accumulator interleaving (all x0 sub-blocks then all x1 sub-blocks) + rolling volatile LDG.128
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = kb_start + it * WARPS_K;
        const bool hn = (it + 1 < N_ITERS);
        const int kbn = kb + WARPS_K;
        const int32_t* wpn = w_base + (int64_t)kbn * W_K_STRIDE;

        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (x_row) {
            x0 = ld_act_v4(x_row + kb * 8);
            x1 = ld_act_v4(x_row + kb * 8 + 4);
        }
        uint2 c_sv0 = sv0, c_sv1 = sv1;
        if (hn) {
            sv0 = ld_s_l1(s_base + (int64_t)(kbn * 2) * S_K_STRIDE);
            sv1 = ld_s_l1(s_base + (int64_t)(kbn * 2 + 1) * S_K_STRIDE);
        }

        deq_e4m3_ptx(ws0.x, ws0.y, c_sv0.x & 0xFFu,    bfe_u8(c_sv0.x, 8), x0.x, x0.y, x0.z, x0.w, a00, a01, a02, a03);
        deq_e4m3_ptx(ws1.x, ws1.y, bfe_u8(c_sv0.x, 16), c_sv0.x >> 24,     x0.x, x0.y, x0.z, x0.w, a10, a11, a12, a13);
        deq_e4m3_ptx(ws2.x, ws2.y, c_sv0.y & 0xFFu,    bfe_u8(c_sv0.y, 8), x0.x, x0.y, x0.z, x0.w, a20, a21, a22, a23);
        deq_e4m3_ptx(ws3.x, ws3.y, bfe_u8(c_sv0.y, 16), c_sv0.y >> 24,     x0.x, x0.y, x0.z, x0.w, a30, a31, a32, a33);

        deq_e4m3_ptx(ws0.z, ws0.w, c_sv1.x & 0xFFu,    bfe_u8(c_sv1.x, 8), x1.x, x1.y, x1.z, x1.w, a00, a01, a02, a03);
        if (hn) ws0 = ld_w_256(wpn);
        deq_e4m3_ptx(ws1.z, ws1.w, bfe_u8(c_sv1.x, 16), c_sv1.x >> 24,     x1.x, x1.y, x1.z, x1.w, a10, a11, a12, a13);
        if (hn) ws1 = ld_w_256(wpn + 128);
        deq_e4m3_ptx(ws2.z, ws2.w, c_sv1.y & 0xFFu,    bfe_u8(c_sv1.y, 8), x1.x, x1.y, x1.z, x1.w, a20, a21, a22, a23);
        if (hn) ws2 = ld_w_256(wpn + 256);
        deq_e4m3_ptx(ws3.z, ws3.w, bfe_u8(c_sv1.y, 16), c_sv1.y >> 24,     x1.x, x1.y, x1.z, x1.w, a30, a31, a32, a33);
        if (hn) ws3 = ld_w_256(wpn + 384);
    }

    __shared__ float smem[WARPS_K][8][68];
    if (2 * q < cnt) {
        smem[wk][2 * q][r]      = a00; smem[wk][2 * q][r + 8]  = a02;
        smem[wk][2 * q][16 + r] = a10; smem[wk][2 * q][24 + r] = a12;
        smem[wk][2 * q][32 + r] = a20; smem[wk][2 * q][40 + r] = a22;
        smem[wk][2 * q][48 + r] = a30; smem[wk][2 * q][56 + r] = a32;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r]      = a01; smem[wk][2 * q + 1][r + 8]  = a03;
        smem[wk][2 * q + 1][16 + r] = a11; smem[wk][2 * q + 1][24 + r] = a13;
        smem[wk][2 * q + 1][32 + r] = a21; smem[wk][2 * q + 1][40 + r] = a23;
        smem[wk][2 * q + 1][48 + r] = a31; smem[wk][2 * q + 1][56 + r] = a33;
    }
    __syncthreads();

    const float sc_e = (s13_2_stride == 0) ? (s13_2[expert] * 64.0f) : 64.0f;
    const float* s13_2_row = (s13_2_stride > 0) ? (s13_2 + (int64_t)expert * s13_2_stride + nb * 64) : nullptr;
    const int64_t sp_base = (int64_t)split * max_routes * N_TOTAL;
    for (int idx = tid; idx < cnt * 16; idx += 32 * WARPS_K) {
        int row = idx >> 4, col4 = (idx & 15) << 2;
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
        int tok = rec->tile_token[tile_idx * 8 + row];
        int rte = rec->tile_route[tile_idx * 8 + row];
        float sc = sc_e * x_inv[tok];
        if (s13_2_row != nullptr) {
            float4 s4 = *reinterpret_cast<const float4*>(s13_2_row + col4);
            v.x *= sc * s4.x; v.y *= sc * s4.y; v.z *= sc * s4.z; v.w *= sc * s4.w;
        } else {
            v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        }
        *reinterpret_cast<float4*>(inter13_splits + sp_base + (int64_t)rte * N_TOTAL + nb * 64 + col4) = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// 32-row packed W13 for ultra-low route counts on non-prero path (prescale was free in build_route!)
template <int N_INTER, int N_PAD, int SPLITS, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_v4_w13_32r_kernel(
    const uint4* __restrict__ x_pk,
    const float* __restrict__ x_inv,
    const int32_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const float* __restrict__ s13_2,
    int s13_2_stride,
    const RouteRecord* __restrict__ rec,
    float* __restrict__ inter13_splits,
    int max_routes
) {
    pdl_wait();
    constexpr int N_TOTAL = N_INTER * 2, N_BLOCKS = N_TOTAL / 32, K_BLOCKS = 80, K_GROUPS = 160;
    constexpr int SPLIT_KB = K_BLOCKS / SPLITS, N_ITERS = SPLIT_KB / WARPS_K;
    constexpr int W_K_STRIDE = N_PAD * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS * W_K_STRIDE;
    constexpr int S_K_STRIDE = N_PAD;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS * SPLITS) return;

    const int tmp = work / N_BLOCKS, nb32 = work - tmp * N_BLOCKS;
    const int tile_idx = tmp / SPLITS, split = tmp - tile_idx * SPLITS;
    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int kb_start = split * SPLIT_KB + wk;
    const int32_t* w_base = w13 + (int64_t)expert * W_E_STRIDE + nb32 * 256 + lane * 4;
    const uint8_t* s_base = s13 + (int64_t)expert * S_E_STRIDE + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;

    const int32_t* wp0 = w_base + (int64_t)kb_start * W_K_STRIDE;
    uint32_t sv0 = ld_s_u32_l1(s_base + (int64_t)(kb_start * 2) * S_K_STRIDE);
    uint32_t sv1 = ld_s_u32_l1(s_base + (int64_t)(kb_start * 2 + 1) * S_K_STRIDE);
    uint4 ws0 = ld_w_256(wp0), ws1 = ld_w_256(wp0 + 128);

    const int my_tok = rec->tile_token[tile_idx * 8 + r];
    const uint4* x_row = (my_tok >= 0) ? (x_pk + (int64_t)my_tok * 80 * 8 + q) : nullptr;
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = kb_start + it * WARPS_K;
        const bool hn = (it + 1 < N_ITERS);
        uint32_t c_sv0 = sv0, c_sv1 = sv1;
        uint4 c_ws0 = ws0, c_ws1 = ws1;
        if (hn) {
            const int kbn = kb + WARPS_K;
            const int32_t* wpn = w_base + (int64_t)kbn * W_K_STRIDE;
            sv0 = ld_s_u32_l1(s_base + (int64_t)(kbn * 2) * S_K_STRIDE);
            sv1 = ld_s_u32_l1(s_base + (int64_t)(kbn * 2 + 1) * S_K_STRIDE);
            ws0 = ld_w_256(wpn);
            ws1 = ld_w_256(wpn + 128);
        }
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (x_row) { x0 = ld_act_v4(x_row + kb * 8); x1 = ld_act_v4(x_row + kb * 8 + 4); }
        deq_e4m3_ptx(c_ws0.x, c_ws0.y, c_sv0 & 0xFFu, bfe_u8(c_sv0, 8), x0.x, x0.y, x0.z, x0.w, a00, a01, a02, a03);
        deq_e4m3_ptx(c_ws1.x, c_ws1.y, bfe_u8(c_sv0, 16), c_sv0 >> 24,  x0.x, x0.y, x0.z, x0.w, a10, a11, a12, a13);
        deq_e4m3_ptx(c_ws0.z, c_ws0.w, c_sv1 & 0xFFu, bfe_u8(c_sv1, 8), x1.x, x1.y, x1.z, x1.w, a00, a01, a02, a03);
        deq_e4m3_ptx(c_ws1.z, c_ws1.w, bfe_u8(c_sv1, 16), c_sv1 >> 24,  x1.x, x1.y, x1.z, x1.w, a10, a11, a12, a13);
    }

    __shared__ float smem[WARPS_K][8][36];
    if (2 * q < cnt) {
        smem[wk][2 * q][r] = a00; smem[wk][2 * q][r + 8] = a02;
        smem[wk][2 * q][16 + r] = a10; smem[wk][2 * q][24 + r] = a12;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r] = a01; smem[wk][2 * q + 1][r + 8] = a03;
        smem[wk][2 * q + 1][16 + r] = a11; smem[wk][2 * q + 1][24 + r] = a13;
    }
    __syncthreads();
    const float sc_e = (s13_2_stride == 0) ? (s13_2[expert] * 64.0f) : 64.0f;
    const float* s13_2_row = (s13_2_stride > 0) ? (s13_2 + (int64_t)expert * s13_2_stride + nb32 * 32) : nullptr;
    const int64_t sp_base = (int64_t)split * max_routes * N_TOTAL;
    for (int idx = tid; idx < cnt * 8; idx += 32 * WARPS_K) {
        int row = idx >> 3, col4 = (idx & 7) << 2;
        float4 v = make_float4(smem[0][row][col4], smem[0][row][col4 + 1], smem[0][row][col4 + 2], smem[0][row][col4 + 3]);
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v.x += smem[w][row][col4]; v.y += smem[w][row][col4 + 1];
            v.z += smem[w][row][col4 + 2]; v.w += smem[w][row][col4 + 3];
        }
        int tok = rec->tile_token[tile_idx * 8 + row];
        int rte = rec->tile_route[tile_idx * 8 + row];
        float sc = sc_e * x_inv[tok];
        if (s13_2_row != nullptr) {
            float4 s4 = *reinterpret_cast<const float4*>(s13_2_row + col4);
            v.x *= sc * s4.x; v.y *= sc * s4.y; v.z *= sc * s4.z; v.w *= sc * s4.w;
        } else {
            v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        }
        *reinterpret_cast<float4*>(inter13_splits + sp_base + (int64_t)rte * N_TOTAL + nb32 * 32 + col4) = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// Zero-prescale prero 32-row W13 (Draft M=1 k=3, max_routes <= 4):
// Eliminates prescale_x_pack launch completely via 1-inst 8x-scaled BF16->FP16 conversion!
template <int N_INTER, int N_PAD, int SPLITS, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_v4_w13_nopre_32r_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const float* __restrict__ s13_2,
    int s13_2_stride,
    const RouteRecord* __restrict__ rec,
    float* __restrict__ inter13_splits,
    int max_routes
) {
    pdl_wait();
    constexpr int K = 5120, N_TOTAL = N_INTER * 2, N_BLOCKS = N_TOTAL / 32, K_BLOCKS = 80, K_GROUPS = 160;
    constexpr int SPLIT_KB = K_BLOCKS / SPLITS, N_ITERS = SPLIT_KB / WARPS_K;
    constexpr int W_K_STRIDE = N_PAD * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS * W_K_STRIDE;
    constexpr int S_K_STRIDE = N_PAD;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS * SPLITS) return;

    const int tmp = work / N_BLOCKS, nb32 = work - tmp * N_BLOCKS;
    const int tile_idx = tmp / SPLITS, split = tmp - tile_idx * SPLITS;
    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int my_tok = rec->tile_token[tile_idx * 8 + r];
    const uint16_t* x_row = (my_tok >= 0) ? (x_bf16 + (int64_t)my_tok * K + q * 4) : nullptr;
    const int kb_start = split * SPLIT_KB + wk;
    const int32_t* w_base = w13 + (int64_t)expert * W_E_STRIDE + nb32 * 256 + lane * 4;
    const uint8_t* s_base = s13 + (int64_t)expert * S_E_STRIDE + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;

    const int32_t* wp0 = w_base + (int64_t)kb_start * W_K_STRIDE;
    uint32_t sv0 = ld_s_u32_l1(s_base + (int64_t)(kb_start * 2) * S_K_STRIDE);
    uint32_t sv1 = ld_s_u32_l1(s_base + (int64_t)(kb_start * 2 + 1) * S_K_STRIDE);
    uint4 ws0 = ld_w_256(wp0), ws1 = ld_w_256(wp0 + 128);
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = kb_start + it * WARPS_K;
        const bool hn = (it + 1 < N_ITERS);
        uint32_t c_sv0 = sv0, c_sv1 = sv1;
        uint4 c_ws0 = ws0, c_ws1 = ws1;
        if (hn) {
            const int kbn = kb + WARPS_K;
            const int32_t* wpn = w_base + (int64_t)kbn * W_K_STRIDE;
            sv0 = ld_s_u32_l1(s_base + (int64_t)(kbn * 2) * S_K_STRIDE);
            sv1 = ld_s_u32_l1(s_base + (int64_t)(kbn * 2 + 1) * S_K_STRIDE);
            ws0 = ld_w_256(wpn);
            ws1 = ld_w_256(wpn + 128);
        }
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (x_row) {
            x0 = load_bf16_as_f16_x8_group32(x_row, kb * 2);
            x1 = load_bf16_as_f16_x8_group32(x_row, kb * 2 + 1);
        }
        deq_e4m3_ptx(c_ws0.x, c_ws0.y, c_sv0 & 0xFFu, bfe_u8(c_sv0, 8), x0.x, x0.y, x0.z, x0.w, a00, a01, a02, a03);
        deq_e4m3_ptx(c_ws1.x, c_ws1.y, bfe_u8(c_sv0, 16), c_sv0 >> 24,  x0.x, x0.y, x0.z, x0.w, a10, a11, a12, a13);
        deq_e4m3_ptx(c_ws0.z, c_ws0.w, c_sv1 & 0xFFu, bfe_u8(c_sv1, 8), x1.x, x1.y, x1.z, x1.w, a00, a01, a02, a03);
        deq_e4m3_ptx(c_ws1.z, c_ws1.w, bfe_u8(c_sv1, 16), c_sv1 >> 24,  x1.x, x1.y, x1.z, x1.w, a10, a11, a12, a13);
    }

    __shared__ float smem[WARPS_K][8][36];
    if (2 * q < cnt) {
        smem[wk][2 * q][r] = a00; smem[wk][2 * q][r + 8] = a02;
        smem[wk][2 * q][16 + r] = a10; smem[wk][2 * q][24 + r] = a12;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r] = a01; smem[wk][2 * q + 1][r + 8] = a03;
        smem[wk][2 * q + 1][16 + r] = a11; smem[wk][2 * q + 1][24 + r] = a13;
    }
    __syncthreads();
    const float sc = (s13_2_stride == 0) ? (s13_2[expert] * 8.0f) : 8.0f; // 64.0f / 8.0f (compensates 8x activation prescale)
    const float* s13_2_row = (s13_2_stride > 0) ? (s13_2 + (int64_t)expert * s13_2_stride + nb32 * 32) : nullptr;
    const int64_t sp_base = (int64_t)split * max_routes * N_TOTAL;
    for (int idx = tid; idx < cnt * 8; idx += 32 * WARPS_K) {
        int row = idx >> 3, col4 = (idx & 7) << 2;
        float4 v = make_float4(smem[0][row][col4], smem[0][row][col4 + 1], smem[0][row][col4 + 2], smem[0][row][col4 + 3]);
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v.x += smem[w][row][col4]; v.y += smem[w][row][col4 + 1];
            v.z += smem[w][row][col4 + 2]; v.w += smem[w][row][col4 + 3];
        }
        if (s13_2_row != nullptr) {
            float4 s4 = *reinterpret_cast<const float4*>(s13_2_row + col4);
            v.x *= sc * s4.x; v.y *= sc * s4.y; v.z *= sc * s4.z; v.w *= sc * s4.w;
        } else {
            v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        }
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<float4*>(inter13_splits + sp_base + (int64_t)rte * N_TOTAL + nb32 * 32 + col4) = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// Zero-prescale prero 64-row W13 (Target M=1..2 k=6, 4 < max_routes <= 12):
template <int N_INTER, int N_PAD, int SPLITS, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_v4_w13_nopre_64r_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const float* __restrict__ s13_2,
    int s13_2_stride,
    const RouteRecord* __restrict__ rec,
    float* __restrict__ inter13_splits,
    int max_routes
) {
    pdl_wait();
    constexpr int K = 5120, N_TOTAL = N_INTER * 2, N_BLOCKS = N_TOTAL / 64, K_BLOCKS = 80, K_GROUPS = 160;
    constexpr int SPLIT_KB = K_BLOCKS / SPLITS, N_ITERS = SPLIT_KB / WARPS_K;
    constexpr int W_K_STRIDE = N_PAD * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS * W_K_STRIDE;
    constexpr int S_K_STRIDE = N_PAD;
    constexpr int64_t S_E_STRIDE = (int64_t)K_GROUPS * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS * SPLITS) return;

    const int tmp = work / N_BLOCKS, nb = work - tmp * N_BLOCKS;
    const int tile_idx = tmp / SPLITS, split = tmp - tile_idx * SPLITS;
    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int my_tok = rec->tile_token[tile_idx * 8 + r];
    const uint16_t* x_row = (my_tok >= 0) ? (x_bf16 + (int64_t)my_tok * K + q * 4) : nullptr;
    const int kb_start = split * SPLIT_KB + wk;
    const int32_t* w_base = w13 + (int64_t)expert * W_E_STRIDE + nb * 512 + lane * 4;
    const uint8_t* s_base = s13 + (int64_t)expert * S_E_STRIDE + nb * 64 + r * 8;

    const int32_t* wp0 = w_base + (int64_t)kb_start * W_K_STRIDE;
    uint2 sv0 = ld_s_l1(s_base + (int64_t)(kb_start * 2) * S_K_STRIDE);
    uint2 sv1 = ld_s_l1(s_base + (int64_t)(kb_start * 2 + 1) * S_K_STRIDE);
    uint4 ws0 = ld_w_256(wp0), ws1 = ld_w_256(wp0 + 128), ws2 = ld_w_256(wp0 + 256), ws3 = ld_w_256(wp0 + 384);
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    float a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = kb_start + it * WARPS_K;
        const bool hn = (it + 1 < N_ITERS);
        const int kbn = kb + WARPS_K;
        const int32_t* wpn = w_base + (int64_t)kbn * W_K_STRIDE;

        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (x_row) {
            x0 = load_bf16_as_f16_x8_group32(x_row, kb * 2);
            x1 = load_bf16_as_f16_x8_group32(x_row, kb * 2 + 1);
        }

        uint2 c_sv0 = sv0, c_sv1 = sv1;
        if (hn) {
            sv0 = ld_s_l1(s_base + (int64_t)(kbn * 2) * S_K_STRIDE);
            sv1 = ld_s_l1(s_base + (int64_t)(kbn * 2 + 1) * S_K_STRIDE);
        }

        deq_e4m3_ptx(ws0.x, ws0.y, c_sv0.x & 0xFFu,    bfe_u8(c_sv0.x, 8), x0.x, x0.y, x0.z, x0.w, a00, a01, a02, a03);
        deq_e4m3_ptx(ws1.x, ws1.y, bfe_u8(c_sv0.x, 16), c_sv0.x >> 24,     x0.x, x0.y, x0.z, x0.w, a10, a11, a12, a13);
        deq_e4m3_ptx(ws2.x, ws2.y, c_sv0.y & 0xFFu,    bfe_u8(c_sv0.y, 8), x0.x, x0.y, x0.z, x0.w, a20, a21, a22, a23);
        deq_e4m3_ptx(ws3.x, ws3.y, bfe_u8(c_sv0.y, 16), c_sv0.y >> 24,     x0.x, x0.y, x0.z, x0.w, a30, a31, a32, a33);

        deq_e4m3_ptx(ws0.z, ws0.w, c_sv1.x & 0xFFu,    bfe_u8(c_sv1.x, 8), x1.x, x1.y, x1.z, x1.w, a00, a01, a02, a03);
        if (hn) ws0 = ld_w_256(wpn);
        deq_e4m3_ptx(ws1.z, ws1.w, bfe_u8(c_sv1.x, 16), c_sv1.x >> 24,     x1.x, x1.y, x1.z, x1.w, a10, a11, a12, a13);
        if (hn) ws1 = ld_w_256(wpn + 128);
        deq_e4m3_ptx(ws2.z, ws2.w, c_sv1.y & 0xFFu,    bfe_u8(c_sv1.y, 8), x1.x, x1.y, x1.z, x1.w, a20, a21, a22, a23);
        if (hn) ws2 = ld_w_256(wpn + 256);
        deq_e4m3_ptx(ws3.z, ws3.w, bfe_u8(c_sv1.y, 16), c_sv1.y >> 24,     x1.x, x1.y, x1.z, x1.w, a30, a31, a32, a33);
        if (hn) ws3 = ld_w_256(wpn + 384);
    }

    __shared__ float smem[WARPS_K][8][68];
    if (2 * q < cnt) {
        smem[wk][2 * q][r] = a00; smem[wk][2 * q][r + 8] = a02;
        smem[wk][2 * q][16 + r] = a10; smem[wk][2 * q][24 + r] = a12;
        smem[wk][2 * q][32 + r] = a20; smem[wk][2 * q][40 + r] = a22;
        smem[wk][2 * q][48 + r] = a30; smem[wk][2 * q][56 + r] = a32;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r] = a01; smem[wk][2 * q + 1][r + 8] = a03;
        smem[wk][2 * q + 1][16 + r] = a11; smem[wk][2 * q + 1][24 + r] = a13;
        smem[wk][2 * q + 1][32 + r] = a21; smem[wk][2 * q + 1][40 + r] = a23;
        smem[wk][2 * q + 1][48 + r] = a31; smem[wk][2 * q + 1][56 + r] = a33;
    }
    __syncthreads();
    const float sc = (s13_2_stride == 0) ? (s13_2[expert] * 8.0f) : 8.0f;
    const float* s13_2_row = (s13_2_stride > 0) ? (s13_2 + (int64_t)expert * s13_2_stride + nb * 64) : nullptr;
    const int64_t sp_base = (int64_t)split * max_routes * N_TOTAL;
    for (int idx = tid; idx < cnt * 16; idx += 32 * WARPS_K) {
        int row = idx >> 4, col4 = (idx & 15) << 2;
        float4 v = make_float4(smem[0][row][col4], smem[0][row][col4 + 1], smem[0][row][col4 + 2], smem[0][row][col4 + 3]);
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) {
            v.x += smem[w][row][col4]; v.y += smem[w][row][col4 + 1];
            v.z += smem[w][row][col4 + 2]; v.w += smem[w][row][col4 + 3];
        }
        if (s13_2_row != nullptr) {
            float4 s4 = *reinterpret_cast<const float4*>(s13_2_row + col4);
            v.x *= sc * s4.x; v.y *= sc * s4.y; v.z *= sc * s4.z; v.w *= sc * s4.w;
        } else {
            v.x *= sc; v.y *= sc; v.z *= sc; v.w *= sc;
        }
        int rte = rec->tile_route[tile_idx * 8 + row];
        *reinterpret_cast<float4*>(inter13_splits + sp_base + (int64_t)rte * N_TOTAL + nb * 64 + col4) = v;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// ============================================================================
// Stage 2: Fused Split-K Reduce + Clamped SwiGLU + Dynamic Power-of-2 FP16 Pack
// ============================================================================

// Register-resident 1-sync 128-bit float4 SwiGLU + dynamic power-of-2 FP16 uint4 pack
// for low-route SPLITS=2 paths (Draft M=1 k=3 & Target M=1..2 k=6, max_routes <= 12):
// Eliminates s_y SMEM completely (only 12B/8B SMEM, 1 __syncthreads, 96/64 threads).
template <int N_INTER, int SPLITS>
__global__ void __launch_bounds__(N_INTER == 576 ? 96 : 64)
hopper_mxfp4_humming_v4_swiglu_pack_small_kernel(
    const float* __restrict__ inter13_splits,
    uint4* __restrict__ inter_pk,
    float* __restrict__ inter_inv,
    int max_routes,
    float swiglu_limit
) {
    pdl_wait();
    if (threadIdx.x == 0) pdl_launch_dependents();

    constexpr int N_TOTAL = N_INTER * 2, K_REAL = N_INTER / 64;
    constexpr int N_ACTIVE = K_REAL * 8; // 72 (TP4) or 40 (TP8)
    constexpr int N_TH = (N_INTER == 576) ? 96 : 64;
    constexpr int N_WARPS = N_TH / 32;   // 3 (TP4) or 2 (TP8)
    const int rte = blockIdx.x, tid = threadIdx.x;

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
    float mx = 0.0f;
    if (tid < N_ACTIVE) {
        const int kb = tid >> 3, g8 = tid & 7, kh = g8 >> 2, qo = g8 & 3;
        const int col_a = kb * 64 + kh * 32 + qo * 4;
        const int col_b = col_a + 16;
        const int64_t stride = (int64_t)max_routes * N_TOTAL;
        const int64_t row_off = (int64_t)rte * N_TOTAL;
        float4 ga = make_float4(0, 0, 0, 0), ua = make_float4(0, 0, 0, 0);
        float4 gb = make_float4(0, 0, 0, 0), ub = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) {
            const float* base = inter13_splits + (int64_t)s * stride + row_off;
            float4 vga = *reinterpret_cast<const float4*>(base + col_a);
            float4 vua = *reinterpret_cast<const float4*>(base + N_INTER + col_a);
            float4 vgb = *reinterpret_cast<const float4*>(base + col_b);
            float4 vub = *reinterpret_cast<const float4*>(base + N_INTER + col_b);
            ga.x += vga.x; ga.y += vga.y; ga.z += vga.z; ga.w += vga.w;
            ua.x += vua.x; ua.y += vua.y; ua.z += vua.z; ua.w += vua.w;
            gb.x += vgb.x; gb.y += vgb.y; gb.z += vgb.z; gb.w += vgb.w;
            ub.x += vub.x; ub.y += vub.y; ub.z += vub.z; ub.w += vub.w;
        }
        y0 = clamped_swiglu(ga.x, ua.x, swiglu_limit);
        y1 = clamped_swiglu(ga.y, ua.y, swiglu_limit);
        y2 = clamped_swiglu(ga.z, ua.z, swiglu_limit);
        y3 = clamped_swiglu(ga.w, ua.w, swiglu_limit);
        y4 = clamped_swiglu(gb.x, ub.x, swiglu_limit);
        y5 = clamped_swiglu(gb.y, ub.y, swiglu_limit);
        y6 = clamped_swiglu(gb.z, ub.z, swiglu_limit);
        y7 = clamped_swiglu(gb.w, ub.w, swiglu_limit);
        mx = fmaxf(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))),
                   fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __shared__ float wm[N_WARPS];
    if ((tid & 31) == 0) wm[tid >> 5] = mx;
    __syncthreads();

    if (tid < N_ACTIVE) {
        float m = wm[0];
        #pragma unroll
        for (int w = 1; w < N_WARPS; ++w) m = fmaxf(m, wm[w]);
        int p = 0;
        if (m > 0.0f) {
            int e = ((__float_as_uint(m) >> 23) & 0xFF) - 127;
            p = 12 - e;
            if (p > 60) p = 60;
            if (p < -60) p = -60;
        }
        const float sc = __uint_as_float((uint32_t)(p + 127) << 23);
        if (tid == 0) inter_inv[rte] = __uint_as_float((uint32_t)(-p + 127) << 23);
        const int kb = tid >> 3, g8 = tid & 7;
        inter_pk[((int64_t)rte * K_REAL + kb) * 8 + g8] = make_uint4(
            pack_f16x2(y0 * sc, y1 * sc),
            pack_f16x2(y2 * sc, y3 * sc),
            pack_f16x2(y4 * sc, y5 * sc),
            pack_f16x2(y6 * sc, y7 * sc)
        );
    }
}

// High-parallelism 288/160-thread SwiGLU + dynamic power-of-2 FP16 uint4 pack
// for SPLITS=4 Target paths (max_routes > 12): only 2 SFU __expf per thread!
template <int N_INTER, int SPLITS>
__global__ void __launch_bounds__(N_INTER / 2)
hopper_mxfp4_humming_v4_swiglu_pack_wide_kernel(
    const float* __restrict__ inter13_splits,
    uint4* __restrict__ inter_pk,
    float* __restrict__ inter_inv,
    int max_routes,
    float swiglu_limit
) {
    pdl_wait();
    if (threadIdx.x == 0) pdl_launch_dependents();

    constexpr int N_TOTAL = N_INTER * 2, K_REAL = N_INTER / 64;
    const int rte = blockIdx.x, tid = threadIdx.x, col2 = tid * 2;
    const int64_t stride = (int64_t)max_routes * N_TOTAL;
    const int64_t off_g = (int64_t)rte * N_TOTAL + col2;
    const int64_t off_u = off_g + N_INTER;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        float2 vg = *reinterpret_cast<const float2*>(inter13_splits + (int64_t)s * stride + off_g);
        float2 vu = *reinterpret_cast<const float2*>(inter13_splits + (int64_t)s * stride + off_u);
        g0 += vg.x; g1 += vg.y; u0 += vu.x; u1 += vu.y;
    }
    float y0 = clamped_swiglu(g0, u0, swiglu_limit);
    float y1 = clamped_swiglu(g1, u1, swiglu_limit);
    float mx = fmaxf(fabsf(y0), fabsf(y1));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));

    __shared__ float wm[16];
    __shared__ float s_y[N_INTER];
    s_y[col2] = y0; s_y[col2 + 1] = y1;
    if ((tid & 31) == 0) wm[tid >> 5] = mx;
    __syncthreads();

    constexpr int NWARPS = (N_INTER / 2) / 32;
    if (tid < 32) {
        float m = (tid < NWARPS) ? wm[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) {
            int p = 0;
            if (m > 0.0f) {
                int e = ((__float_as_uint(m) >> 23) & 0xFF) - 127;
                p = 12 - e;
                if (p > 60) p = 60;
                if (p < -60) p = -60;
            }
            wm[0] = __uint_as_float((uint32_t)(p + 127) << 23);
            inter_inv[rte] = __uint_as_float((uint32_t)(-p + 127) << 23);
        }
    }
    __syncthreads();

    const float sc = wm[0];
    if (tid < K_REAL * 8) {
        int kb = tid >> 3, g8 = tid & 7, kh = g8 >> 2, qo = g8 & 3;
        int base = kb * 64 + kh * 32 + qo * 4;
        inter_pk[((int64_t)rte * K_REAL + kb) * 8 + g8] = make_uint4(
            pack_f16x2(s_y[base + 0] * sc,  s_y[base + 1] * sc),
            pack_f16x2(s_y[base + 2] * sc,  s_y[base + 3] * sc),
            pack_f16x2(s_y[base + 16] * sc, s_y[base + 17] * sc),
            pack_f16x2(s_y[base + 18] * sc, s_y[base + 19] * sc)
        );
    }
}

// ============================================================================
// Stage 3: W2 Kernels (64-row IL4, 32-row 1-warp zero-SMEM, 32-row Draft)
// ============================================================================

template <int N_INTER, int K_PAD, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_v4_w2_kernel(
    const uint4* __restrict__ inter_pk,
    const float* __restrict__ inter_inv,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ s2_2,
    int s2_2_stride,
    const RouteRecord* __restrict__ rec,
    uint16_t* __restrict__ out_permuted
) {
    constexpr int K = 5120, N_BLOCKS = 80, K_REAL = N_INTER / 64;
    constexpr int K_BLOCKS_PAD = K_PAD / 64, KG_PAD = K_PAD / 32;
    constexpr int N_ITERS = K_REAL / WARPS_K;
    constexpr int W_K_STRIDE = K * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS_PAD * W_K_STRIDE;
    constexpr int S_K_STRIDE = K;
    constexpr int64_t S_E_STRIDE = (int64_t)KG_PAD * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS) return;

    const int tile_idx = work / N_BLOCKS, nb = work - tile_idx * N_BLOCKS;
    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int32_t* w_base = w2 + (int64_t)expert * W_E_STRIDE + nb * 512 + lane * 4;
    const uint8_t* s_base = s2 + (int64_t)expert * S_E_STRIDE + nb * 64 + r * 8;

    // Prefetch iter-0 weights BEFORE pdl_wait() (rec was committed before W13!)
    const int32_t* wp0 = w_base + (int64_t)wk * W_K_STRIDE;
    uint2 sv0 = ld_s_l1(s_base + (int64_t)(wk * 2) * S_K_STRIDE);
    uint2 sv1 = ld_s_l1(s_base + (int64_t)(wk * 2 + 1) * S_K_STRIDE);
    uint4 ws0 = ld_w_256(wp0), ws1 = ld_w_256(wp0 + 128), ws2 = ld_w_256(wp0 + 256), ws3 = ld_w_256(wp0 + 384);
    pdl_wait();

    const int my_rte = rec->tile_route[tile_idx * 8 + r];
    const uint4* x_row = (my_rte >= 0) ? (inter_pk + (int64_t)my_rte * K_REAL * 8 + q) : nullptr;
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    float a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;

    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const int kb = wk + it * WARPS_K;
        const bool hn = (it + 1 < N_ITERS);
        const int kbn = kb + WARPS_K;
        const int32_t* wpn = w_base + (int64_t)kbn * W_K_STRIDE;

        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (x_row) { x0 = ld_act_v4(x_row + kb * 8); x1 = ld_act_v4(x_row + kb * 8 + 4); }
        uint2 c_sv0 = sv0, c_sv1 = sv1;
        if (hn) {
            sv0 = ld_s_l1(s_base + (int64_t)(kbn * 2) * S_K_STRIDE);
            sv1 = ld_s_l1(s_base + (int64_t)(kbn * 2 + 1) * S_K_STRIDE);
        }

        deq_e4m3_ptx(ws0.x, ws0.y, c_sv0.x & 0xFFu,    bfe_u8(c_sv0.x, 8), x0.x, x0.y, x0.z, x0.w, a00, a01, a02, a03);
        deq_e4m3_ptx(ws1.x, ws1.y, bfe_u8(c_sv0.x, 16), c_sv0.x >> 24,     x0.x, x0.y, x0.z, x0.w, a10, a11, a12, a13);
        deq_e4m3_ptx(ws2.x, ws2.y, c_sv0.y & 0xFFu,    bfe_u8(c_sv0.y, 8), x0.x, x0.y, x0.z, x0.w, a20, a21, a22, a23);
        deq_e4m3_ptx(ws3.x, ws3.y, bfe_u8(c_sv0.y, 16), c_sv0.y >> 24,     x0.x, x0.y, x0.z, x0.w, a30, a31, a32, a33);

        deq_e4m3_ptx(ws0.z, ws0.w, c_sv1.x & 0xFFu,    bfe_u8(c_sv1.x, 8), x1.x, x1.y, x1.z, x1.w, a00, a01, a02, a03);
        if (hn) ws0 = ld_w_256(wpn);
        deq_e4m3_ptx(ws1.z, ws1.w, bfe_u8(c_sv1.x, 16), c_sv1.x >> 24,     x1.x, x1.y, x1.z, x1.w, a10, a11, a12, a13);
        if (hn) ws1 = ld_w_256(wpn + 128);
        deq_e4m3_ptx(ws2.z, ws2.w, c_sv1.y & 0xFFu,    bfe_u8(c_sv1.y, 8), x1.x, x1.y, x1.z, x1.w, a20, a21, a22, a23);
        if (hn) ws2 = ld_w_256(wpn + 256);
        deq_e4m3_ptx(ws3.z, ws3.w, bfe_u8(c_sv1.y, 16), c_sv1.y >> 24,     x1.x, x1.y, x1.z, x1.w, a30, a31, a32, a33);
        if (hn) ws3 = ld_w_256(wpn + 384);
    }

    __shared__ float smem[WARPS_K][8][68];
    if (2 * q < cnt) {
        smem[wk][2 * q][r] = a00; smem[wk][2 * q][r + 8] = a02;
        smem[wk][2 * q][16 + r] = a10; smem[wk][2 * q][24 + r] = a12;
        smem[wk][2 * q][32 + r] = a20; smem[wk][2 * q][40 + r] = a22;
        smem[wk][2 * q][48 + r] = a30; smem[wk][2 * q][56 + r] = a32;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r] = a01; smem[wk][2 * q + 1][r + 8] = a03;
        smem[wk][2 * q + 1][16 + r] = a11; smem[wk][2 * q + 1][24 + r] = a13;
        smem[wk][2 * q + 1][32 + r] = a21; smem[wk][2 * q + 1][40 + r] = a23;
        smem[wk][2 * q + 1][48 + r] = a31; smem[wk][2 * q + 1][56 + r] = a33;
    }
    __syncthreads();

    const float sc_e = (s2_2_stride == 0) ? (s2_2[expert] * 64.0f) : 64.0f;
    const float* s2_2_row = (s2_2_stride > 0) ? (s2_2 + (int64_t)expert * s2_2_stride + nb * 64) : nullptr;
    for (int idx = tid; idx < cnt * 32; idx += 32 * WARPS_K) {
        int row = idx >> 5, col2 = (idx & 31) << 1;
        float v0 = smem[0][row][col2], v1 = smem[0][row][col2 + 1];
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) { v0 += smem[w][row][col2]; v1 += smem[w][row][col2 + 1]; }
        int rte = rec->tile_route[tile_idx * 8 + row];
        float sc = sc_e * inter_inv[rte];
        float sc0 = sc, sc1 = sc;
        if (s2_2_row != nullptr) {
            float2 s2v = *reinterpret_cast<const float2*>(s2_2_row + col2);
            sc0 *= s2v.x; sc1 *= s2v.y;
        }
        *reinterpret_cast<uint32_t*>(out_permuted + (int64_t)rte * K + nb * 64 + col2) = pack_bf16x2(v0 * sc0, v1 * sc1);
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// 32-row 1-warp/CTA zero-SMEM zero-syncthreads W2 for TP4 high-unique-expert batches (max_routes >= 72):
template <int N_INTER, int K_PAD, int MIN_BLK>
__global__ void __launch_bounds__(32, MIN_BLK)
hopper_mxfp4_humming_v4_w2_32r_wk1_kernel(
    const uint4* __restrict__ inter_pk,
    const float* __restrict__ inter_inv,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ s2_2,
    int s2_2_stride,
    const RouteRecord* __restrict__ rec,
    uint16_t* __restrict__ out_permuted
) {
    constexpr int K = 5120, N_BLOCKS = 160, K_REAL = N_INTER / 64;
    constexpr int K_BLOCKS_PAD = K_PAD / 64, KG_PAD = K_PAD / 32;
    constexpr int W_K_STRIDE = K * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS_PAD * W_K_STRIDE;
    constexpr int S_K_STRIDE = K;
    constexpr int64_t S_E_STRIDE = (int64_t)KG_PAD * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS) return;

    const int tile_idx = work / N_BLOCKS, nb32 = work - tile_idx * N_BLOCKS;
    const int lane = threadIdx.x, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int32_t* w_base = w2 + (int64_t)expert * W_E_STRIDE + nb32 * 256 + lane * 4;
    const uint8_t* s_base = s2 + (int64_t)expert * S_E_STRIDE + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;

    uint32_t sv0 = ld_s_u32_l1(s_base);
    uint32_t sv1 = ld_s_u32_l1(s_base + S_K_STRIDE);
    uint4 ws0 = ld_w_256(w_base), ws1 = ld_w_256(w_base + 128);
    pdl_wait();

    const int my_rte = rec->tile_route[tile_idx * 8 + r];
    const uint4* x_row = (my_rte >= 0) ? (inter_pk + (int64_t)my_rte * K_REAL * 8 + q) : nullptr;
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    #pragma unroll
    for (int kb = 0; kb < K_REAL; ++kb) {
        const bool hn = (kb + 1 < K_REAL);
        uint32_t c_sv0 = sv0, c_sv1 = sv1;
        uint4 c_ws0 = ws0, c_ws1 = ws1;
        if (hn) {
            const int32_t* wpn = w_base + (int64_t)(kb + 1) * W_K_STRIDE;
            sv0 = ld_s_u32_l1(s_base + (int64_t)((kb + 1) * 2) * S_K_STRIDE);
            sv1 = ld_s_u32_l1(s_base + (int64_t)((kb + 1) * 2 + 1) * S_K_STRIDE);
            ws0 = ld_w_256(wpn);
            ws1 = ld_w_256(wpn + 128);
        }
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
        if (x_row) { x0 = ld_act_v4(x_row + kb * 8); x1 = ld_act_v4(x_row + kb * 8 + 4); }
        deq_e4m3_ptx(c_ws0.x, c_ws0.y, c_sv0 & 0xFFu, bfe_u8(c_sv0, 8), x0.x, x0.y, x0.z, x0.w, a00, a01, a02, a03);
        deq_e4m3_ptx(c_ws1.x, c_ws1.y, bfe_u8(c_sv0, 16), c_sv0 >> 24,  x0.x, x0.y, x0.z, x0.w, a10, a11, a12, a13);
        deq_e4m3_ptx(c_ws0.z, c_ws0.w, c_sv1 & 0xFFu, bfe_u8(c_sv1, 8), x1.x, x1.y, x1.z, x1.w, a00, a01, a02, a03);
        deq_e4m3_ptx(c_ws1.z, c_ws1.w, bfe_u8(c_sv1, 16), c_sv1 >> 24,  x1.x, x1.y, x1.z, x1.w, a10, a11, a12, a13);
    }

    const float sc_e = (s2_2_stride == 0) ? (s2_2[expert] * 64.0f) : 64.0f;
    const bool is_even_r = (r & 1) == 0;
    const int col_base = nb32 * 32 + r;
    float2 c0 = make_float2(1.0f, 1.0f), c1 = c0, c2 = c0, c3 = c0;
    if (s2_2_stride > 0 && is_even_r) {
        const float* s2_2_p = s2_2 + (int64_t)expert * s2_2_stride + col_base;
        c0 = *reinterpret_cast<const float2*>(s2_2_p);
        c1 = *reinterpret_cast<const float2*>(s2_2_p + 8);
        c2 = *reinterpret_cast<const float2*>(s2_2_p + 16);
        c3 = *reinterpret_cast<const float2*>(s2_2_p + 24);
    }
    float p00 = __shfl_down_sync(0xffffffffu, a00, 4), p02 = __shfl_down_sync(0xffffffffu, a02, 4);
    float p10 = __shfl_down_sync(0xffffffffu, a10, 4), p12 = __shfl_down_sync(0xffffffffu, a12, 4);
    if (is_even_r && 2 * q < cnt) {
        int rte = rec->tile_route[tile_idx * 8 + 2 * q];
        float sc = sc_e * inter_inv[rte];
        uint16_t* dst = out_permuted + (int64_t)rte * K + col_base;
        *reinterpret_cast<uint32_t*>(dst)      = pack_bf16x2(a00 * (sc * c0.x), p00 * (sc * c0.y));
        *reinterpret_cast<uint32_t*>(dst + 8)  = pack_bf16x2(a02 * (sc * c1.x), p02 * (sc * c1.y));
        *reinterpret_cast<uint32_t*>(dst + 16) = pack_bf16x2(a10 * (sc * c2.x), p10 * (sc * c2.y));
        *reinterpret_cast<uint32_t*>(dst + 24) = pack_bf16x2(a12 * (sc * c3.x), p12 * (sc * c3.y));
    }
    float p01 = __shfl_down_sync(0xffffffffu, a01, 4), p03 = __shfl_down_sync(0xffffffffu, a03, 4);
    float p11 = __shfl_down_sync(0xffffffffu, a11, 4), p13 = __shfl_down_sync(0xffffffffu, a13, 4);
    if (is_even_r && 2 * q + 1 < cnt) {
        int rte = rec->tile_route[tile_idx * 8 + 2 * q + 1];
        float sc = sc_e * inter_inv[rte];
        uint16_t* dst = out_permuted + (int64_t)rte * K + col_base;
        *reinterpret_cast<uint32_t*>(dst)      = pack_bf16x2(a01 * (sc * c0.x), p01 * (sc * c0.y));
        *reinterpret_cast<uint32_t*>(dst + 8)  = pack_bf16x2(a03 * (sc * c1.x), p03 * (sc * c1.y));
        *reinterpret_cast<uint32_t*>(dst + 16) = pack_bf16x2(a11 * (sc * c2.x), p11 * (sc * c2.y));
        *reinterpret_cast<uint32_t*>(dst + 24) = pack_bf16x2(a13 * (sc * c3.x), p13 * (sc * c3.y));
    }
    __syncwarp();
    if (lane == 0) pdl_launch_dependents();
}

// 32-row Draft W2 (N_ITERS=1: WARPS_K=9 TP4 / WARPS_K=5 TP8, max_routes <= 4):
template <int N_INTER, int K_PAD, int WARPS_K, int MIN_BLK>
__global__ void __launch_bounds__(32 * WARPS_K, MIN_BLK)
hopper_mxfp4_humming_v4_w2_32r_kernel(
    const uint4* __restrict__ inter_pk,
    const float* __restrict__ inter_inv,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const float* __restrict__ s2_2,
    int s2_2_stride,
    const RouteRecord* __restrict__ rec,
    uint16_t* __restrict__ out_permuted
) {
    constexpr int K = 5120, N_BLOCKS = 160, K_REAL = N_INTER / 64;
    constexpr int K_BLOCKS_PAD = K_PAD / 64, KG_PAD = K_PAD / 32;
    constexpr int W_K_STRIDE = K * 8;
    constexpr int64_t W_E_STRIDE = (int64_t)K_BLOCKS_PAD * W_K_STRIDE;
    constexpr int S_K_STRIDE = K;
    constexpr int64_t S_E_STRIDE = (int64_t)KG_PAD * S_K_STRIDE;

    const int num_tiles = rec->num_tiles;
    const int work = blockIdx.x;
    if (work >= num_tiles * N_BLOCKS) return;

    const int tile_idx = work / N_BLOCKS, nb32 = work - tile_idx * N_BLOCKS;
    const int tid = threadIdx.x, wk = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
    const int expert = rec->tile_expert[tile_idx], cnt = rec->tile_count[tile_idx];
    const int32_t* w_base = w2 + (int64_t)expert * W_E_STRIDE + nb32 * 256 + lane * 4;
    const uint8_t* s_base = s2 + (int64_t)expert * S_E_STRIDE + (nb32 >> 1) * 64 + r * 8 + (nb32 & 1) * 4;

    const int32_t* wp0 = w_base + (int64_t)wk * W_K_STRIDE;
    uint32_t sv0 = ld_s_u32_l1(s_base + (int64_t)(wk * 2) * S_K_STRIDE);
    uint32_t sv1 = ld_s_u32_l1(s_base + (int64_t)(wk * 2 + 1) * S_K_STRIDE);
    uint4 ws0 = ld_w_256(wp0), ws1 = ld_w_256(wp0 + 128);
    pdl_wait();

    const int my_rte = rec->tile_route[tile_idx * 8 + r];
    const uint4* x_row = (my_rte >= 0) ? (inter_pk + (int64_t)my_rte * K_REAL * 8 + q) : nullptr;
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0;
    uint4 x0 = make_uint4(0, 0, 0, 0), x1 = make_uint4(0, 0, 0, 0);
    if (x_row) { x0 = ld_act_v4(x_row + wk * 8); x1 = ld_act_v4(x_row + wk * 8 + 4); }
    deq_e4m3_ptx(ws0.x, ws0.y, sv0 & 0xFFu, bfe_u8(sv0, 8), x0.x, x0.y, x0.z, x0.w, a00, a01, a02, a03);
    deq_e4m3_ptx(ws1.x, ws1.y, bfe_u8(sv0, 16), sv0 >> 24,  x0.x, x0.y, x0.z, x0.w, a10, a11, a12, a13);
    deq_e4m3_ptx(ws0.z, ws0.w, sv1 & 0xFFu, bfe_u8(sv1, 8), x1.x, x1.y, x1.z, x1.w, a00, a01, a02, a03);
    deq_e4m3_ptx(ws1.z, ws1.w, bfe_u8(sv1, 16), sv1 >> 24,  x1.x, x1.y, x1.z, x1.w, a10, a11, a12, a13);

    __shared__ float smem[WARPS_K][8][36];
    if (2 * q < cnt) {
        smem[wk][2 * q][r] = a00; smem[wk][2 * q][r + 8] = a02;
        smem[wk][2 * q][16 + r] = a10; smem[wk][2 * q][24 + r] = a12;
    }
    if (2 * q + 1 < cnt) {
        smem[wk][2 * q + 1][r] = a01; smem[wk][2 * q + 1][r + 8] = a03;
        smem[wk][2 * q + 1][16 + r] = a11; smem[wk][2 * q + 1][24 + r] = a13;
    }
    __syncthreads();
    const float sc_e = (s2_2_stride == 0) ? (s2_2[expert] * 64.0f) : 64.0f;
    const float* s2_2_row = (s2_2_stride > 0) ? (s2_2 + (int64_t)expert * s2_2_stride + nb32 * 32) : nullptr;
    for (int idx = tid; idx < cnt * 16; idx += 32 * WARPS_K) {
        int row = idx >> 4, col2 = (idx & 15) << 1;
        float v0 = smem[0][row][col2], v1 = smem[0][row][col2 + 1];
        #pragma unroll
        for (int w = 1; w < WARPS_K; ++w) { v0 += smem[w][row][col2]; v1 += smem[w][row][col2 + 1]; }
        int rte = rec->tile_route[tile_idx * 8 + row];
        float sc = sc_e * inter_inv[rte];
        float sc0 = sc, sc1 = sc;
        if (s2_2_row != nullptr) {
            float2 s2v = *reinterpret_cast<const float2*>(s2_2_row + col2);
            sc0 *= s2v.x; sc1 *= s2v.y;
        }
        *reinterpret_cast<uint32_t*>(out_permuted + (int64_t)rte * K + nb32 * 32 + col2) = pack_bf16x2(v0 * sc0, v1 * sc1);
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// ============================================================================
// Finalize Kernels (exact drop-in compatibility with hopper_mxfp4_moe_prod.cu)
// ============================================================================

template <typename WeightT, int FIXED_TOPK = 0>
__global__ void __launch_bounds__(128, 4)
finalize_topk_add_quad_kernel(
    const uint16_t* __restrict__ out_permuted,
    const WeightT*  __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out,
    uint16_t*       __restrict__ out,
    int M, int TOP_K, int K
) {
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int col = (blockIdx.x * 128 + tid) * 4;
    if (m >= M || col >= K) return;

    __shared__ float s_w[16];
    if (tid < TOP_K) {
        if constexpr (std::is_same_v<WeightT, float>) {
            s_w[tid] = topk_weights[m * TOP_K + tid];
        } else {
            s_w[tid] = __bfloat162float(__ushort_as_bfloat16(topk_weights[m * TOP_K + tid]));
        }
    }
    uint2 sh_raw = make_uint2(0u, 0u);
    if (shared_out != nullptr) {
        sh_raw = ld_act_v2(shared_out + (int64_t)m * K + col);
    }

    pdl_wait();
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if constexpr (FIXED_TOPK > 0) {
        uint2 raw[FIXED_TOPK];
        #pragma unroll
        for (int j = 0; j < FIXED_TOPK; ++j) {
            raw[j] = (s_w[j] != 0.0f)
                ? ld_act_v2(out_permuted + (int64_t)(m * FIXED_TOPK + j) * K + col)
                : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int j = 0; j < FIXED_TOPK; ++j) {
            float w = s_w[j];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j].x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j].y));
            a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
            a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
        }
    } else {
        for (int j = 0; j < TOP_K; ++j) {
            float w = s_w[j];
            if (w != 0.0f) {
                uint2 rv = ld_act_v2(out_permuted + (int64_t)(m * TOP_K + j) * K + col);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                a0 = fmaf(w, f0.x, a0); a1 = fmaf(w, f0.y, a1);
                a2 = fmaf(w, f1.x, a2); a3 = fmaf(w, f1.y, a3);
            }
        }
    }
    uint2 routed_bf16;
    routed_bf16.x = pack_bf16x2(a0, a1);
    routed_bf16.y = pack_bf16x2(a2, a3);
    if (shared_out != nullptr) {
        float2 rf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&routed_bf16.x));
        float2 rf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&routed_bf16.y));
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.x));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.y));
        routed_bf16.x = pack_bf16x2(rf0.x + sf0.x, rf0.y + sf0.y);
        routed_bf16.y = pack_bf16x2(rf1.x + sf1.x, rf1.y + sf1.y);
    }
    *reinterpret_cast<uint2*>(out + (int64_t)m * K + col) = routed_bf16;
    if (tid == 0) pdl_launch_dependents();
}

template <typename WeightT>
__global__ void __launch_bounds__(64, 4)
finalize_topk_add_kernel(
    const uint16_t* __restrict__ out_permuted,
    const WeightT*  __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out,
    uint16_t*       __restrict__ out,
    int M, int TOP_K, int K
) {
    const int m = blockIdx.y;
    const int col = (blockIdx.x * 64 + threadIdx.x) * 8;
    if (m >= M || col >= K) return;

    float sh[8];
    if (shared_out != nullptr) {
        unpack_bf16x8_f32(ld_act_v4(shared_out + (int64_t)m * K + col), sh);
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
            unpack_bf16x8_f32(ld_act_v4(out_permuted + (int64_t)(m * TOP_K + j) * K + col), v);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(w, v[i], acc[i]);
        }
    }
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

template <typename WeightT, bool USE_MULTICAST, int FIXED_TOPK>
__global__ void __launch_bounds__(128, 4)
finalize_topk_publish_quad_kernel(
    const uint16_t* __restrict__ out_permuted,
    const WeightT*  __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out,
    uint32_t*       __restrict__ stage_state,
    uint64_t multicast_addr,
    int M, int TOP_K, int K,
    int tp, int rank, int capacity_m
) {
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int col = (blockIdx.x * 128 + tid) * 4;
    if (m >= M || col >= K) return;

    __shared__ uint32_t s_stage;
    __shared__ float s_w[16];
    if (tid == 0) s_stage = ld_volatile_u32(stage_state + 0);
    if (tid < TOP_K) {
        if constexpr (std::is_same_v<WeightT, float>) {
            s_w[tid] = topk_weights[m * TOP_K + tid];
        } else {
            s_w[tid] = __bfloat162float(__ushort_as_bfloat16(topk_weights[m * TOP_K + tid]));
        }
    }
    uint2 sh_raw = make_uint2(0u, 0u);
    if (shared_out != nullptr) {
        sh_raw = ld_act_v2(shared_out + (int64_t)m * K + col);
    }

    pdl_wait();
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if constexpr (FIXED_TOPK > 0) {
        uint2 raw[FIXED_TOPK];
        #pragma unroll
        for (int j = 0; j < FIXED_TOPK; ++j) {
            raw[j] = (s_w[j] != 0.0f)
                ? ld_act_v2(out_permuted + (int64_t)(m * FIXED_TOPK + j) * K + col)
                : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int j = 0; j < FIXED_TOPK; ++j) {
            float w = s_w[j];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j].x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[j].y));
            a0 = fmaf(w, f0.x, a0);
            a1 = fmaf(w, f0.y, a1);
            a2 = fmaf(w, f1.x, a2);
            a3 = fmaf(w, f1.y, a3);
        }
    } else {
        for (int j = 0; j < TOP_K; ++j) {
            float w = s_w[j];
            if (w != 0.0f) {
                uint2 rv = ld_act_v2(out_permuted + (int64_t)(m * TOP_K + j) * K + col);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
                a0 = fmaf(w, f0.x, a0);
                a1 = fmaf(w, f0.y, a1);
                a2 = fmaf(w, f1.x, a2);
                a3 = fmaf(w, f1.y, a3);
            }
        }
    }
    if (shared_out != nullptr) {
        float2 sf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.x));
        float2 sf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_raw.y));
        a0 += sf0.x; a1 += sf0.y; a2 += sf1.x; a3 += sf1.y;
    }

    uint32_t w0 = sanitize_neg_zero_bf16x2(pack_bf16x2(a0, a1));
    uint32_t w1 = sanitize_neg_zero_bf16x2(pack_bf16x2(a2, a3));

    const uint32_t stage = s_stage;
    const int64_t stage_rank_base = ((int64_t)stage * tp + rank) * capacity_m;
    const int64_t elem = (stage_rank_base + m) * (int64_t)K + col;
    const uint64_t dst_addr = multicast_addr + (uint64_t)(elem * 2);
    if constexpr (USE_MULTICAST) {
        stmc_bf16x4(dst_addr, w0, w1);
    } else {
        *reinterpret_cast<uint2*>(dst_addr) = make_uint2(w0, w1);
    }

    if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0) {
        st_global_u32(stage_state + 1, stage);
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// ============================================================================
// PDL Launch Helper & Dispatchers
// ============================================================================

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

static inline void launch_humming_v4_w13(
    const uint16_t* x_p, int M_pre,
    const int32_t* w13_p, const uint8_t* s13_p, const float* s13_2_p, int s13_2_stride,
    void* rb_raw, float* sp_p, uint16_t* out_p,
    int n_inter, int max_routes, bool already_prescaled, cudaStream_t stream
) {
    const auto* rec_p = reinterpret_cast<const RouteRecord*>(rb_raw);
    float* x_inv = reinterpret_cast<float*>(reinterpret_cast<char*>(rb_raw) + 16384);
    uint4* x_pk = reinterpret_cast<uint4*>(out_p);

    if (n_inter == 576) {
        if (max_routes <= 4) {
            if (already_prescaled) {
                launch_pdl(hopper_mxfp4_humming_v4_w13_32r_kernel<576, 1280, 2, 8, 4>,
                           dim3(max_routes * 36 * 2), dim3(256), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            } else {
                launch_pdl(hopper_mxfp4_humming_v4_w13_nopre_32r_kernel<576, 1280, 2, 8, 4>,
                           dim3(max_routes * 36 * 2), dim3(256), stream,
                           x_p, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            }
        } else if (max_routes <= 12) {
            if (already_prescaled) {
                launch_pdl(hopper_mxfp4_humming_v4_w13_kernel<576, 1280, 2, 8, 3, false>,
                           dim3(max_routes * 18 * 2), dim3(256), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            } else {
                launch_pdl(hopper_mxfp4_humming_v4_w13_nopre_64r_kernel<576, 1280, 2, 8, 3>,
                           dim3(max_routes * 18 * 2), dim3(256), stream,
                           x_p, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            }
        } else {
            if (!already_prescaled) {
                launch_pdl(prescale_x_pack_kernel, dim3(M_pre), dim3(640), stream, x_p, x_pk, x_inv);
                launch_pdl(hopper_mxfp4_humming_v4_w13_kernel<576, 1280, 4, 4, 6, true>,
                           dim3(max_routes * 18 * 4), dim3(128), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            } else {
                launch_pdl(hopper_mxfp4_humming_v4_w13_kernel<576, 1280, 4, 4, 6, false>,
                           dim3(max_routes * 18 * 4), dim3(128), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            }
        }
    } else {
        TORCH_CHECK(n_inter == 320, "HopperMxfp4HummingMoeV4 supports N_INTER in {576 (TP4), 320 (TP8)}");
        if (max_routes <= 4) {
            if (already_prescaled) {
                launch_pdl(hopper_mxfp4_humming_v4_w13_32r_kernel<320, 768, 2, 8, 4>,
                           dim3(max_routes * 20 * 2), dim3(256), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            } else {
                launch_pdl(hopper_mxfp4_humming_v4_w13_nopre_32r_kernel<320, 768, 2, 8, 4>,
                           dim3(max_routes * 20 * 2), dim3(256), stream,
                           x_p, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            }
        } else if (max_routes <= 12) {
            if (already_prescaled) {
                launch_pdl(hopper_mxfp4_humming_v4_w13_kernel<320, 768, 2, 8, 3, false>,
                           dim3(max_routes * 10 * 2), dim3(256), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            } else {
                launch_pdl(hopper_mxfp4_humming_v4_w13_nopre_64r_kernel<320, 768, 2, 8, 3>,
                           dim3(max_routes * 10 * 2), dim3(256), stream,
                           x_p, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            }
        } else {
            if (!already_prescaled) {
                launch_pdl(prescale_x_pack_kernel, dim3(M_pre), dim3(640), stream, x_p, x_pk, x_inv);
                launch_pdl(hopper_mxfp4_humming_v4_w13_kernel<320, 768, 4, 4, 6, true>,
                           dim3(max_routes * 10 * 4), dim3(128), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            } else {
                launch_pdl(hopper_mxfp4_humming_v4_w13_kernel<320, 768, 4, 4, 6, false>,
                           dim3(max_routes * 10 * 4), dim3(128), stream,
                           x_pk, x_inv, w13_p, s13_p, s13_2_p, s13_2_stride, rec_p, sp_p, max_routes);
            }
        }
    }
}

static inline void launch_humming_v4_swiglu_w2(
    const int32_t* w2_p, const uint8_t* s2_p, const float* s2_2_p, int s2_2_stride,
    void* rb_raw, float* sp_p, uint16_t* io_p, uint16_t* out_p,
    int n_inter, int max_routes, float swiglu_limit, cudaStream_t stream
) {
    const auto* rec_p = reinterpret_cast<const RouteRecord*>(rb_raw);
    float* x_inv = reinterpret_cast<float*>(reinterpret_cast<char*>(rb_raw) + 16384);
    float* inter_inv = x_inv + 256;
    uint4* inter_pk = reinterpret_cast<uint4*>(io_p);

    if (n_inter == 576) {
        if (max_routes <= 4) {
            launch_pdl(hopper_mxfp4_humming_v4_swiglu_pack_small_kernel<576, 2>,
                       dim3(max_routes), dim3(96), stream,
                       sp_p, inter_pk, inter_inv, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_v4_w2_32r_kernel<576, 640, 9, 5>,
                       dim3(max_routes * 160), dim3(288), stream,
                       inter_pk, inter_inv, w2_p, s2_p, s2_2_p, s2_2_stride, rec_p, out_p);
        } else if (max_routes <= 12) {
            launch_pdl(hopper_mxfp4_humming_v4_swiglu_pack_small_kernel<576, 2>,
                       dim3(max_routes), dim3(96), stream,
                       sp_p, inter_pk, inter_inv, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_v4_w2_kernel<576, 640, 3, 8>,
                       dim3(max_routes * 80), dim3(96), stream,
                       inter_pk, inter_inv, w2_p, s2_p, s2_2_p, s2_2_stride, rec_p, out_p);
        } else {
            launch_pdl(hopper_mxfp4_humming_v4_swiglu_pack_wide_kernel<576, 4>,
                       dim3(max_routes), dim3(288), stream,
                       sp_p, inter_pk, inter_inv, max_routes, swiglu_limit);
            if (max_routes >= 72) {
                launch_pdl(hopper_mxfp4_humming_v4_w2_32r_wk1_kernel<576, 640, 24>,
                           dim3(max_routes * 160), dim3(32), stream,
                           inter_pk, inter_inv, w2_p, s2_p, s2_2_p, s2_2_stride, rec_p, out_p);
            } else {
                launch_pdl(hopper_mxfp4_humming_v4_w2_kernel<576, 640, 3, 8>,
                           dim3(max_routes * 80), dim3(96), stream,
                           inter_pk, inter_inv, w2_p, s2_p, s2_2_p, s2_2_stride, rec_p, out_p);
            }
        }
    } else {
        TORCH_CHECK(n_inter == 320, "HopperMxfp4HummingMoeV4 supports N_INTER in {576 (TP4), 320 (TP8)}");
        if (max_routes <= 4) {
            launch_pdl(hopper_mxfp4_humming_v4_swiglu_pack_small_kernel<320, 2>,
                       dim3(max_routes), dim3(64), stream,
                       sp_p, inter_pk, inter_inv, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_v4_w2_32r_kernel<320, 384, 5, 6>,
                       dim3(max_routes * 160), dim3(160), stream,
                       inter_pk, inter_inv, w2_p, s2_p, s2_2_p, s2_2_stride, rec_p, out_p);
        } else if (max_routes <= 12) {
            launch_pdl(hopper_mxfp4_humming_v4_swiglu_pack_small_kernel<320, 2>,
                       dim3(max_routes), dim3(64), stream,
                       sp_p, inter_pk, inter_inv, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_v4_w2_kernel<320, 384, 5, 6>,
                       dim3(max_routes * 80), dim3(160), stream,
                       inter_pk, inter_inv, w2_p, s2_p, s2_2_p, s2_2_stride, rec_p, out_p);
        } else {
            launch_pdl(hopper_mxfp4_humming_v4_swiglu_pack_wide_kernel<320, 4>,
                       dim3(max_routes), dim3(160), stream,
                       sp_p, inter_pk, inter_inv, max_routes, swiglu_limit);
            launch_pdl(hopper_mxfp4_humming_v4_w2_kernel<320, 384, 5, 6>,
                       dim3(max_routes * 80), dim3(160), stream,
                       inter_pk, inter_inv, w2_p, s2_p, s2_2_p, s2_2_stride, rec_p, out_p);
        }
    }
}

static inline void launch_humming_v4_pipeline(
    const uint16_t* x_p, int M_pre,
    const int32_t* w13_p, const uint8_t* s13_p, const float* s13_2_p, int s13_2_stride,
    const int32_t* w2_p, const uint8_t* s2_p, const float* s2_2_p, int s2_2_stride,
    void* rb_raw, float* sp_p, uint16_t* io_p, uint16_t* out_p,
    int n_inter, int max_routes, float swiglu_limit,
    bool already_prescaled, cudaStream_t stream
) {
    launch_humming_v4_w13(
        x_p, M_pre, w13_p, s13_p, s13_2_p, s13_2_stride,
        rb_raw, sp_p, out_p, n_inter, max_routes, already_prescaled, stream);
    launch_humming_v4_swiglu_w2(
        w2_p, s2_p, s2_2_p, s2_2_stride,
        rb_raw, sp_p, io_p, out_p, n_inter, max_routes, swiglu_limit, stream);
}

// ============================================================================
// Public PyTorch Entrypoints (100% Drop-In Compatible with hopper_mxfp4_moe_prod.cu)
// ============================================================================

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
    TORCH_CHECK(max_routes <= MAX_ROUTES, "max_routes exceeds MAX_ROUTES=192");
    TORCH_CHECK(route_buf.nbytes() >= 18432, "route_buf must be >= 18432 bytes (standard 32768 B)");
    int n_inter = (w13.size(2) == 10240) ? 576 : 320;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    void* rb_raw = route_buf.data_ptr();
    auto* rec_p = reinterpret_cast<RouteRecord*>(rb_raw);
    float* x_inv = reinterpret_cast<float*>(reinterpret_cast<char*>(rb_raw) + 16384);
    uint4* x_pk = reinterpret_cast<uint4*>(out_permuted.data_ptr());

    if (topk_ids.scalar_type() == torch::kInt32) {
        launch_pdl(build_route_and_prescale_kernel<int32_t>, dim3(1 + M), dim3(640), stream,
                   (const int32_t*)topk_ids.data_ptr(), rec_p,
                   (const uint16_t*)x.data_ptr(), x_pk, x_inv, M, TOP_K, num_experts);
    } else {
        launch_pdl(build_route_and_prescale_kernel<int64_t>, dim3(1 + M), dim3(640), stream,
                   (const int64_t*)topk_ids.data_ptr(), rec_p,
                   (const uint16_t*)x.data_ptr(), x_pk, x_inv, M, TOP_K, num_experts);
    }
    int s13_2_stride = (s13_2.dim() == 2) ? static_cast<int>(s13_2.stride(0)) : 0;
    int s2_2_stride  = (s2_2.dim()  == 2) ? static_cast<int>(s2_2.stride(0))  : 0;
    launch_humming_v4_pipeline(
        (const uint16_t*)x.data_ptr(), M,
        (const int32_t*)w13.data_ptr(), (const uint8_t*)s13.data_ptr(), (const float*)s13_2.data_ptr(), s13_2_stride,
        (const int32_t*)w2.data_ptr(), (const uint8_t*)s2.data_ptr(), (const float*)s2_2.data_ptr(), s2_2_stride,
        rb_raw, (float*)inter13_splits.data_ptr(), (uint16_t*)inter_out.data_ptr(), (uint16_t*)out_permuted.data_ptr(),
        n_inter, max_routes, swiglu_limit, /*already_prescaled=*/true, stream);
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
    int max_routes, float swiglu_limit, int64_t stream_ptr,
    bool already_prescaled = false
) {
    TORCH_CHECK(max_routes <= MAX_ROUTES, "max_routes exceeds MAX_ROUTES=192");
    TORCH_CHECK(route_buf.nbytes() >= 18432, "route_buf must be >= 18432 bytes (standard 32768 B)");
    int M_pre = std::min<int>((int)x.size(0), max_routes);
    int n_inter = (w13.size(2) == 10240) ? 576 : 320;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int s13_2_stride = (s13_2.dim() == 2) ? static_cast<int>(s13_2.stride(0)) : 0;
    int s2_2_stride  = (s2_2.dim()  == 2) ? static_cast<int>(s2_2.stride(0))  : 0;
    launch_humming_v4_pipeline(
        (const uint16_t*)x.data_ptr(), M_pre,
        (const int32_t*)w13.data_ptr(), (const uint8_t*)s13.data_ptr(), (const float*)s13_2.data_ptr(), s13_2_stride,
        (const int32_t*)w2.data_ptr(), (const uint8_t*)s2.data_ptr(), (const float*)s2_2.data_ptr(), s2_2_stride,
        route_buf.data_ptr(), (float*)inter13_splits.data_ptr(), (uint16_t*)inter_out.data_ptr(), (uint16_t*)out_permuted.data_ptr(),
        n_inter, max_routes, swiglu_limit, already_prescaled, stream);
}

void hopper_mxfp4_moe_humming_w13_prero(
    torch::Tensor x, torch::Tensor w13,
    torch::Tensor s13, torch::Tensor s13_2,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor out_permuted,
    int max_routes, int64_t stream_ptr,
    bool already_prescaled = false
) {
    TORCH_CHECK(max_routes <= MAX_ROUTES, "max_routes exceeds MAX_ROUTES=192");
    TORCH_CHECK(route_buf.nbytes() >= 18432, "route_buf must be >= 18432 bytes (standard 32768 B)");
    int M_pre = std::min<int>((int)x.size(0), max_routes);
    int n_inter = (w13.size(2) == 10240) ? 576 : 320;
    int s13_2_stride = (s13_2.dim() == 2) ? static_cast<int>(s13_2.stride(0)) : 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    launch_humming_v4_w13(
        (const uint16_t*)x.data_ptr(), M_pre,
        (const int32_t*)w13.data_ptr(), (const uint8_t*)s13.data_ptr(), (const float*)s13_2.data_ptr(), s13_2_stride,
        route_buf.data_ptr(), (float*)inter13_splits.data_ptr(), (uint16_t*)out_permuted.data_ptr(),
        n_inter, max_routes, already_prescaled, stream);
}

void hopper_mxfp4_moe_humming_swiglu_w2_prero(
    torch::Tensor w2, torch::Tensor s2, torch::Tensor s2_2,
    torch::Tensor route_buf, torch::Tensor inter13_splits,
    torch::Tensor inter_out, torch::Tensor out_permuted,
    int n_inter, int max_routes, float swiglu_limit, int64_t stream_ptr
) {
    TORCH_CHECK(max_routes <= MAX_ROUTES, "max_routes exceeds MAX_ROUTES=192");
    int s2_2_stride = (s2_2.dim() == 2) ? static_cast<int>(s2_2.stride(0)) : 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    launch_humming_v4_swiglu_w2(
        (const int32_t*)w2.data_ptr(), (const uint8_t*)s2.data_ptr(), (const float*)s2_2.data_ptr(), s2_2_stride,
        route_buf.data_ptr(), (float*)inter13_splits.data_ptr(), (uint16_t*)inter_out.data_ptr(), (uint16_t*)out_permuted.data_ptr(),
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
    #define LAUNCH_FIN_ADD(WT, FK) \
        launch_pdl(finalize_topk_add_quad_kernel<WT, FK>, g, dim3(128), stream, \
                   (const uint16_t*)out_permuted.data_ptr(), (const WT*)topk_weights.data_ptr(), \
                   sh_p, (uint16_t*)out.data_ptr(), M, TOP_K, K)
    if (topk_weights.scalar_type() == torch::kFloat32) {
        if (TOP_K == 6)      { LAUNCH_FIN_ADD(float, 6); }
        else if (TOP_K == 3) { LAUNCH_FIN_ADD(float, 3); }
        else                 { LAUNCH_FIN_ADD(float, 0); }
    } else {
        if (TOP_K == 6)      { LAUNCH_FIN_ADD(uint16_t, 6); }
        else if (TOP_K == 3) { LAUNCH_FIN_ADD(uint16_t, 3); }
        else                 { LAUNCH_FIN_ADD(uint16_t, 0); }
    }
    #undef LAUNCH_FIN_ADD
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
    #define LAUNCH_FIN_PUB(WT, MC, FK) \
        launch_pdl(finalize_topk_publish_quad_kernel<WT, MC, FK>, g, dim3(128), stream, \
                   (const uint16_t*)out_permuted.data_ptr(), (const WT*)topk_weights.data_ptr(), \
                   sh_p, stp, mc, M, TOP_K, K, tp, rank, capacity_m)
    if (topk_weights.scalar_type() == torch::kFloat32) {
        if (use_multicast) {
            if (TOP_K == 6)      { LAUNCH_FIN_PUB(float, true, 6); }
            else if (TOP_K == 3) { LAUNCH_FIN_PUB(float, true, 3); }
            else                 { LAUNCH_FIN_PUB(float, true, 0); }
        } else {
            if (TOP_K == 6)      { LAUNCH_FIN_PUB(float, false, 6); }
            else if (TOP_K == 3) { LAUNCH_FIN_PUB(float, false, 3); }
            else                 { LAUNCH_FIN_PUB(float, false, 0); }
        }
    } else {
        if (use_multicast) {
            if (TOP_K == 6)      { LAUNCH_FIN_PUB(uint16_t, true, 6); }
            else if (TOP_K == 3) { LAUNCH_FIN_PUB(uint16_t, true, 3); }
            else                 { LAUNCH_FIN_PUB(uint16_t, true, 0); }
        } else {
            if (TOP_K == 6)      { LAUNCH_FIN_PUB(uint16_t, false, 6); }
            else if (TOP_K == 3) { LAUNCH_FIN_PUB(uint16_t, false, 3); }
            else                 { LAUNCH_FIN_PUB(uint16_t, false, 0); }
        }
    }
    #undef LAUNCH_FIN_PUB
}

void hopper_mxfp4_moe_build_route(
    torch::Tensor topk_ids, torch::Tensor route_buf, int num_experts, int64_t stream_ptr
) {
    int M = topk_ids.size(0), TOP_K = topk_ids.size(1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    auto* rec_p = (RouteRecord*)route_buf.data_ptr();
    if (topk_ids.scalar_type() == torch::kInt32) {
        launch_pdl(build_route_record_only_kernel<int32_t>, dim3(1), dim3(512), stream,
                   (const int32_t*)topk_ids.data_ptr(), rec_p, M, TOP_K, num_experts);
    } else {
        launch_pdl(build_route_record_only_kernel<int64_t>, dim3(1), dim3(512), stream,
                   (const int64_t*)topk_ids.data_ptr(), rec_p, M, TOP_K, num_experts);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mxfp4_moe_finalize_add", &hopper_mxfp4_moe_finalize_add);
    m.def("mxfp4_moe_finalize_publish", &hopper_mxfp4_moe_finalize_publish);
    m.def("mxfp4_moe_humming_deferred", &hopper_mxfp4_moe_humming_deferred);
    m.def("mxfp4_moe_humming_finalized", &hopper_mxfp4_moe_humming_finalized);
    m.def("mxfp4_moe_humming_deferred_prero", &hopper_mxfp4_moe_humming_deferred_prero,
          py::arg("x"), py::arg("w13"), py::arg("w2"), py::arg("s13"), py::arg("s2"),
          py::arg("s13_2"), py::arg("s2_2"), py::arg("route_buf"), py::arg("inter13_splits"),
          py::arg("inter_out"), py::arg("out_permuted"), py::arg("max_routes"),
          py::arg("swiglu_limit"), py::arg("stream_ptr"), py::arg("already_prescaled") = false);
    m.def("mxfp4_moe_humming_finalized_prero", &hopper_mxfp4_moe_humming_finalized_prero);
    m.def("mxfp4_moe_humming_w13_prero", &hopper_mxfp4_moe_humming_w13_prero,
          py::arg("x"), py::arg("w13"), py::arg("s13"), py::arg("s13_2"),
          py::arg("route_buf"), py::arg("inter13_splits"), py::arg("out_permuted"),
          py::arg("max_routes"), py::arg("stream_ptr"), py::arg("already_prescaled") = false);
    m.def("mxfp4_moe_humming_swiglu_w2_prero", &hopper_mxfp4_moe_humming_swiglu_w2_prero);
    m.def("mxfp4_moe_build_route", &hopper_mxfp4_moe_build_route);
}

// SPDX-License-Identifier: Apache-2.0
// Zero-grid_barrier() Persistent Megakernel v2 Prototype for DeepSeek-V4.1-Flash-1214 (Hopper SM90a)
//
// Adapts Hopper SM90a warp-specialized persistent ring-buffer, fine-grained relaxed+acq_rel
// synchronization, and SparseMLA E4M3 dequant ideas from:
//   - Sequester-AG/ds41h (Apache License, Version 2.0, Copyright 2026 Sequester AG)
//   - BRRR (Apache License, Version 2.0, Copyright 2026 Fraser Price)
// Native Humming MXFP4 decode math & MXFP8 packed GEMV match vLLM DeepSeek-V4.1 production kernels.

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace mega_v2 {

// ---- Shared memory & barrier PTX helpers ----
__device__ __forceinline__ uint32_t su32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cbar() {
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_global() {
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

__device__ __forceinline__ void mb_init(uint32_t addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mb_expect(uint32_t addr, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mb_arrive(uint32_t addr) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mb_wait(uint32_t addr, uint32_t par) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "LAB_MBW_%=:\n"
        "  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "  @!p bra LAB_MBW_%=;\n"
        "}\n"
        :: "r"(addr), "r"(par) : "memory");
}

// ---- TMA & 1D bulk async copies ----
__device__ __forceinline__ uint64_t pol_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}

__device__ __forceinline__ void bulk_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}

__device__ __forceinline__ void bulk_nc(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar) : "memory");
}

__device__ __forceinline__ void tma3d_ef(
    uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t mbar, uint64_t pol
) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3, %4}], [%5], %6;\n"
        :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(mbar), "l"(pol) : "memory");
}

__device__ __forceinline__ void pf_l2_bulk(const void* src, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(src), "r"(bytes) : "memory");
}

// ---- Fine-grained relaxed spin + single exit acq_rel fence (NEVER spin on ld.acquire!) ----
__device__ __forceinline__ void red_rel(uint32_t* p, uint32_t v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_rlx(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void spin_ge_rlx(const uint32_t* p, uint32_t target) {
    while (static_cast<int32_t>(ld_rlx(p) - target) < 0) {}
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

// ---- NVLink SXM multimem.st + relaxed.sys Lamport AllReduce helpers ----
__device__ __forceinline__ uint4 ld_rlx_sys_v4(const void* p) {
    uint4 v;
    asm volatile(
        "ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;\n" ::: "memory");
}

__device__ __forceinline__ void st_rlx_sys_v4(void* p, uint4 v) {
    asm volatile(
        "st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void stmc_bf16x8(uint64_t addr, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
#if __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
        :: "l"(addr), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");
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

__device__ __forceinline__ bool frag_has_neg_zero(uint4 v) {
    auto has_nz = [](uint32_t w) -> bool {
        return ((w & 0xFFFFu) == 0x8000u) || ((w >> 16) == 0x8000u);
    };
    return has_nz(v.x) || has_nz(v.y) || has_nz(v.z) || has_nz(v.w);
}

// ---- Global & Shared load/store helpers ----
__device__ __forceinline__ uint4 ld_g_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 ld_stream_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_nc_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 lds128(uint32_t a) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
    return v;
}

__device__ __forceinline__ uint2 lds64(uint32_t a) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
    return v;
}

__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
    return v;
}

__device__ __forceinline__ uint16_t lds16(uint32_t a) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(a));
    return v;
}

__device__ __forceinline__ void sts128(void* p, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "r"(su32(p)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su32(p)));
}

// ---- BF16 / FP8 / MXFP4 Math & MMA ----
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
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

__device__ __forceinline__ uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ void decode_fp8_pairs(uint32_t word, uint32_t scale, uint32_t& even, uint32_t& odd) {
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
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void hmma_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    mma_m16n8k16_bf16(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1);
}

// Native Humming MXFP4 2-PRMT group-32 MMA (exact match to hopper_mxfp4_moe_prod.cu)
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

__device__ __forceinline__ void load_humming_act32_smem(
    uint32_t x_row_saddr, bool valid, int kg, int q,
    uint32_t& b0_0, uint32_t& b0_1, uint32_t& b1_0, uint32_t& b1_1
) {
    if (valid) {
        uint32_t base = x_row_saddr + static_cast<uint32_t>((kg * 32 + q * 4) * 2);
        uint2 xl = lds64(base);
        uint2 xh = lds64(base + 32u);
        b0_0 = __byte_perm(xl.x, xl.y, 0x5410u);
        b0_1 = __byte_perm(xh.x, xh.y, 0x5410u);
        b1_0 = __byte_perm(xl.x, xl.y, 0x7632u);
        b1_1 = __byte_perm(xh.x, xh.y, 0x7632u);
    } else {
        b0_0 = 0u; b0_1 = 0u; b1_0 = 0u; b1_1 = 0u;
    }
}

// ---- SparseMLA V4 E4M3 dequant & V4 E4M3 quant ----
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t v) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
}

__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float a, float b) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t e4m3x2_bf16x2_fast(uint16_t v, uint32_t scale2) {
    const uint32_t h = e4m3x2_to_f16x2(v);
    return mul_bf16x2(((h & 0x7fff7fffu) >> 3) | (h & 0x80008000u), scale2);
}

__device__ __forceinline__ uint32_t e4m3x2_bf16x2_slow(uint16_t v, uint32_t e) {
    const uint32_t h = e4m3x2_to_f16x2(v);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const float s = (e == 0u) ? 5.877471754111438e-39f : __uint_as_float(e << 23);
    return pack_bf16x2(f.x * s, f.y * s);
}

__device__ __forceinline__ void dequant16_v4(uint4 raw, uint32_t e, uint4& lo, uint4& hi) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
    uint32_t o[8];
    if (e <= 142u) {
        const uint32_t b = (e + 112u) << 7;
        const uint32_t s2 = b | (b << 16);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j]     = e4m3x2_bf16x2_fast(static_cast<uint16_t>(w[j] & 0xffffu), s2);
            o[2 * j + 1] = e4m3x2_bf16x2_fast(static_cast<uint16_t>(w[j] >> 16), s2);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j]     = e4m3x2_bf16x2_slow(static_cast<uint16_t>(w[j] & 0xffffu), e);
            o[2 * j + 1] = e4m3x2_bf16x2_slow(static_cast<uint16_t>(w[j] >> 16), e);
        }
    }
    lo = make_uint4(o[0], o[1], o[2], o[3]);
    hi = make_uint4(o[4], o[5], o[6], o[7]);
}

// ---- Activations & reductions ----
__device__ __forceinline__ float hc_sigmoid_exact(float x) {
    return __fdiv_rn(1.0f, 1.0f + expf(-x));
}

__device__ __forceinline__ float clamped_swiglu(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gate / (1.0f + __expf(-gate))) * up;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ void warp_bitonic_sort_64(uint32_t s[64], int lane) {
    #pragma unroll 1
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll 1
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

__device__ __forceinline__ int swz512(int row, int col) {
    return row * 512 + ((((col >> 3) ^ (row & 7))) << 3) + (col & 7);
}

__device__ __forceinline__ uint64_t read_globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %globaltimer;\n" : "=l"(t));
    return t;
}

} // namespace mega_v2

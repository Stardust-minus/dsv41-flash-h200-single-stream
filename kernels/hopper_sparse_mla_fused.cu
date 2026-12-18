// Hopper SM90a 1-Kernel Fused Sparse MLA Decode (Cluster DSMEM Combine + Fused Inverse-RoPE + PDL)
// Supports both TP=4 (heads=16) and TP=8 (heads=8), V4 584-byte fp8_ds_mla records, up to 640 keys/row.
// Eliminates global partial/stats buffers and the separate hopper_sparse_mla_merge kernel.
//
// Adapted from Sequester-AG/ds41h (Apache License, Version 2.0, Copyright 2026 Sequester AG,
// fpr/kernels/attn_hg/sparse_decode_hg.cu, ds41h/kernels/{common.cuh,sm90.cuh,host.cuh}) and
// BRRR (Apache License, Version 2.0, Copyright 2026 Fraser Price, src/brrr/kernels/sparse_decode.cu).
// See third_party/ds41h/ and third_party/brrr/ for their NOTICE and LICENSE.
//
// Modifications for vLLM v0.35.0 DeepSeek-V4.1-Flash-1214:
//   * Fused exact inverse-RoPE on dims 448..511 matching ampere/sparse_mla.py::_finish_pair rounding
//     (IEEE fp32 division -> BF16 round -> inverse-RoPE -> BF16 store), across all (CL, NW) configs
//     including VPT=1 via warp-uniform __shfl_xor_sync(1);
//   * Runtime heads <= 16 support (both TP=4 heads=16 and TP=8 heads=8);
//   * Exact zero-output guard when a token has zero valid keys (top_k == -INFINITY);
//   * Explicit CUDA stream handle for zero-overhead CUDAGraph integration.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace hopper_sparse_mla {

constexpr int H = 16;             // MMA head tile (TP4: 16 real heads; TP8: 8 real heads, padded in MMA)
constexpr int D = 512;            // latent head dim (448 NoPE + 64 RoPE); K == V
constexpr int NOPE = 448;
constexpr int ROPE_START = 448;
constexpr int REC_DATA = 576;     // 448 e4m3 NoPE + 64 bf16 RoPE
constexpr int REC_SCALE = 8;      // 7 ue8m0 + 1 pad
constexpr int REC_BYTES = REC_DATA + REC_SCALE;  // 584 B V4 record
constexpr int QK_GROUPS = 8;      // 8 groups of 64 dims
constexpr int MAX_TOTAL = 640;    // 128 SWA + 512 top-k (drafter <= 192 SWA)
constexpr float LOG2E = 1.4426950408889634f;

constexpr int round_up(int a, int b) { return (a + b - 1) / b * b; }

// ---- Low-level SM90a helpers ----
__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ uint4 ld_stream16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}
__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned short v) {
    unsigned h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
}
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ void hmma_bf16(
    float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swz(int row, int col) {
    return row * D + ((((col >> 3) ^ (row & 7))) << 3) + (col & 7);
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void st_shared16(void* p, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 ::"r"(smem_u32(p)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ unsigned cluster_ctarank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ unsigned dsmem_map(unsigned local_addr, unsigned rank) {
    unsigned r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local_addr), "r"(rank));
    return r;
}

// Exact 3-instruction E4M3x2 -> BF16x2 * 2^(e-127) for e <= 142
__device__ __forceinline__ unsigned e4m3x2_bf16x2_fast(unsigned short v, unsigned scale2) {
    const unsigned h = e4m3x2_to_f16x2(v);
    return bf16x2_mul(((h & 0x7fff7fffu) >> 3) | (h & 0x80008000u), scale2);
}
__device__ __forceinline__ unsigned e4m3x2_bf16x2_slow(unsigned short v, unsigned e) {
    const unsigned h = e4m3x2_to_f16x2(v);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const float s = (e == 0u) ? 5.877471754111438e-39f : __uint_as_float(e << 23);
    return pack_bf16(f.x * s, f.y * s);
}
__device__ __forceinline__ void dequant16(uint4 raw, unsigned e, uint4& lo, uint4& hi) {
    const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
    unsigned o[8];
    if (e <= 142u) {
        const unsigned b = (e + 112u) << 7;
        const unsigned s2 = b | (b << 16);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j]     = e4m3x2_bf16x2_fast(static_cast<unsigned short>(w[j] & 0xffffu), s2);
            o[2 * j + 1] = e4m3x2_bf16x2_fast(static_cast<unsigned short>(w[j] >> 16), s2);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[2 * j]     = e4m3x2_bf16x2_slow(static_cast<unsigned short>(w[j] & 0xffffu), e);
            o[2 * j + 1] = e4m3x2_bf16x2_slow(static_cast<unsigned short>(w[j] >> 16), e);
        }
    }
    lo = make_uint4(o[0], o[1], o[2], o[3]);
    hi = make_uint4(o[4], o[5], o[6], o[7]);
}

template <int CL, int NW>
struct Cfg {
    static_assert(CL == 8 || CL == 16, "cluster size");
    static_assert(NW == 8 || NW == 16, "warps per CTA");
    static constexpr int NT = NW * 32;
    static constexpr int TPH = NT / H;                                   // 16 or 32
    static constexpr int DW = D / NW;                                    // 64 or 32
    static constexpr int MAXK = round_up((MAX_TOTAL + CL - 1) / CL, 8);  // 80 (CL 8), 40 (CL 16)
    static constexpr int KROWS = round_up(MAXK, 16);                     // 80 (CL 8), 48 (CL 16)
    static constexpr int TILES = MAXK / 8;
    static constexpr int KI = KROWS / NW;
    static constexpr int SJ = KROWS / 16;
    static constexpr int SK = (KROWS + TPH - 1) / TPH;
    static constexpr int RS = MAXK + 4;
    static constexpr int PS = KROWS + 8;
    static constexpr int DPC = D / CL;                                   // 64 (CL 8), 32 (CL 16)
    static constexpr int VPT = DPC * H / NT;                             // 4, 2, or 1
    static constexpr int CP = DPC + 4;
    static constexpr int CHUNK = H * CP + 2 * H;
    static constexpr int CHUNK_BYTES = CHUNK * 4;
    static_assert(KI * NW == KROWS && SJ * 16 == KROWS && (PS * 2 / 16) % 2 == 1, "layout");
    static_assert(VPT == 1 || VPT == 2 || VPT == 4, "combine vector width");
    static_assert(CHUNK_BYTES % 16 == 0, "bulk copy size");
};

template <int CL, int NW>
struct Smem {
    using C = Cfg<CL, NW>;
    union {
        struct {
            __nv_bfloat16 q[H * D];
            float red[QK_GROUPS][H][C::RS];
        } a;
        float send[CL][C::CHUNK];
    } u;
    float recv[CL][C::CHUNK];
    __nv_bfloat16 k[C::KROWS * D];
    __nv_bfloat16 p[H * C::PS];
    longlong2 off[C::MAXK];
    unsigned long long bar;
};

struct Params {
    const __nv_bfloat16* q;
    __nv_bfloat16* out;
    long long q_stride, out_stride;
    const float* sink;
    const int64_t* positions;
    const float* cos_sin;
    int cos_sin_stride;
    int heads;       // actual local heads (8 for TP8, 16 for TP4)
    float scale_log2;
    int per_cta;
    int use_pdl;
    // SWA cache + global indices
    const uint8_t* swa_cache;
    long long swa_page_stride;
    int swa_bs;
    long long swa_slots;
    const int* swa_idx;
    long long swa_idx_stride;
    int swa_width;
    const int* swa_lens;
    // Compressed cache + global indices (ex_width == 0 if swa-only)
    const uint8_t* ex_cache;
    long long ex_page_stride;
    int ex_bs;
    long long ex_slots;
    const int* ex_idx;
    long long ex_idx_stride;
    int ex_width;
    const int* ex_lens;
};

template <int CL, int NW, bool INVERSE_ROPE>
__global__ void __launch_bounds__(NW * 32, 1)
hopper_sparse_mla_fused_kernel(const __grid_constant__ Params p) {
    using C = Cfg<CL, NW>;
    constexpr int THREADS = C::NT;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    Smem<CL, NW>& sm = *reinterpret_cast<Smem<CL, NW>*>(smem_raw);

    const int crank = static_cast<int>(cluster_ctarank());
    const int row = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    const int per = p.per_cta, first = crank * per, krows = (per + 15) & ~15;
    const int sw = p.swa_width, ew = p.ex_width, total = sw + ew;

    if (p.use_pdl) pdl_launch_dependents();

    // Init mbarrier and release to cluster before any wait/work
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(&sm.bar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile(
            "{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}"
            ::"r"(smem_u32(&sm.bar)), "r"(unsigned(CL * C::CHUNK_BYTES))
            : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

    if (p.use_pdl) pdl_wait();

    // ---- Load q [heads, 512] into swizzled SMEM (zero-pad heads..15 for TP8) ----
    {
        const __nv_bfloat16* qrow = p.q + row * p.q_stride;
        #pragma unroll
        for (int i = tid; i < H * D / 8; i += THREADS) {
            const int h = i >> 6, c = (i & 63) << 3;
            if (h < p.heads) {
                cp_async16(sm.u.a.q + swz(h, c), qrow + h * D + c);
            } else {
                st_shared16(sm.u.a.q + swz(h, c), make_uint4(0u, 0u, 0u, 0u));
            }
        }
        cp_async_commit();
    }

    // ---- Resolve key offsets (global index mode) ----
    {
        const int j = first + tid;
        int my_idx = -1;
        if (tid < per && j < total) {
            my_idx = (j < sw)
                ? __ldg(p.swa_idx + row * p.swa_idx_stride + j)
                : __ldg(p.ex_idx + row * p.ex_idx_stride + (j - sw));
        }
        const int swa_len = __ldg(p.swa_lens + row);
        const int ex_len = (ew > 0) ? __ldg(p.ex_lens + row) : 0;
        if (tid < per) {
            long long doff = -1, soff = 0;
            if (j < sw) {
                if (j < swa_len && my_idx >= 0 && my_idx < p.swa_slots) {
                    const int pg = my_idx / p.swa_bs;
                    const int ps = my_idx - pg * p.swa_bs;
                    const long long base = static_cast<long long>(pg) * p.swa_page_stride;
                    doff = base + static_cast<long long>(ps) * REC_DATA;
                    soff = base + static_cast<long long>(p.swa_bs) * REC_DATA + ps * REC_SCALE;
                }
            } else if (j < total) {
                if ((j - sw) < ex_len && my_idx >= 0 && my_idx < p.ex_slots) {
                    const int pg = my_idx / p.ex_bs;
                    const int ps = my_idx - pg * p.ex_bs;
                    const long long base = static_cast<long long>(pg) * p.ex_page_stride;
                    doff = base + static_cast<long long>(ps) * REC_DATA;
                    soff = base + static_cast<long long>(p.ex_bs) * REC_DATA + ps * REC_SCALE;
                }
            }
            sm.off[tid] = make_longlong2(doff, soff);
        }
    }
    __syncthreads();

    // ---- Gather & exact-dequantize keys into swizzled SMEM ----
    {
        uint4 raw[C::KI], rope[C::KI];
        unsigned sexp[C::KI];
        #pragma unroll
        for (int i = 0; i < C::KI; ++i) {
            const int k = i * NW + warp;
            raw[i] = make_uint4(0u, 0u, 0u, 0u);
            rope[i] = raw[i];
            sexp[i] = 0u;
            const longlong2 off = (k < per) ? sm.off[k] : make_longlong2(-1, 0);
            if (off.x >= 0) {
                const uint8_t* base = (first + k < sw) ? p.swa_cache : p.ex_cache;
                const uint8_t* rec = base + off.x;
                raw[i] = ld_stream16(rec + 16 * lane);
                if (lane < 4) rope[i] = ld_stream16(rec + 512 + 16 * lane);
                if (lane < 28) sexp[i] = __ldg(base + off.y + (lane >> 2));
            }
        }
        #pragma unroll
        for (int i = 0; i < C::KI; ++i) {
            const int k = i * NW + warp;
            if (k >= krows) break;
            if (lane < 28) {
                uint4 lo, hi;
                dequant16(raw[i], sexp[i], lo, hi);
                st_shared16(sm.k + swz(k, 16 * lane), lo);
                st_shared16(sm.k + swz(k, 16 * lane + 8), hi);
            } else {
                st_shared16(sm.k + swz(k, NOPE + 8 * (lane - 28)), raw[i]);
            }
            if (lane < 4) st_shared16(sm.k + swz(k, NOPE + 32 + 8 * lane), rope[i]);
        }
    }
    cp_async_wait_all();
    __syncthreads();

    // ---- S = Q K^T (head-dim split across 8 groups of 64 dims) ----
    {
        constexpr int KSPLIT = NW / QK_GROUPS;
        const int dg = warp % QK_GROUPS, kh = warp / QK_GROUPS;
        uint32_t qa[4][4];
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            ldsm_x4(qa[ks], sm.u.a.q + swz(lane & 15, dg * 64 + ks * 16 + (lane >> 4) * 8));
        }
        const int tiles = per >> 3;
        auto qk_mma = [&](int t, float (&s)[4]) {
            #pragma unroll
            for (int kp = 0; kp < 2; ++kp) {
                uint32_t kb[4];
                ldsm_x4(kb, sm.k + swz(t * 8 + (lane & 7), dg * 64 + kp * 32 + (lane >> 3) * 8));
                hmma_bf16(s, qa[2 * kp][0], qa[2 * kp][1], qa[2 * kp][2], qa[2 * kp][3], kb[0], kb[1]);
                hmma_bf16(s, qa[2 * kp + 1][0], qa[2 * kp + 1][1], qa[2 * kp + 1][2], qa[2 * kp + 1][3], kb[2], kb[3]);
            }
        };
        auto qk_store = [&](int t, const float (&s)[4]) {
            *reinterpret_cast<float2*>(&sm.u.a.red[dg][g][t * 8 + 2 * tq]) = make_float2(s[0], s[1]);
            *reinterpret_cast<float2*>(&sm.u.a.red[dg][g + 8][t * 8 + 2 * tq]) = make_float2(s[2], s[3]);
        };
        constexpr int MYT = (C::TILES + KSPLIT - 1) / KSPLIT;
        if (tiles == C::TILES) {
            float s[MYT][4];
            #pragma unroll
            for (int i = 0; i < MYT; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
            #pragma unroll
            for (int i = 0; i < MYT; ++i) qk_mma(min(i * KSPLIT + kh, C::TILES - 1), s[i]);
            #pragma unroll
            for (int i = 0; i < MYT; ++i) {
                if (C::TILES % KSPLIT == 0 || i * KSPLIT + kh < C::TILES) qk_store(i * KSPLIT + kh, s[i]);
            }
        } else {
            #pragma unroll
            for (int t = 0; t < C::TILES; ++t) {
                if (t % KSPLIT == kh && t < tiles) {
                    float s[4] = {0.f, 0.f, 0.f, 0.f};
                    qk_mma(t, s);
                    qk_store(t, s);
                }
            }
        }
    }
    __syncthreads();

    // ---- Local Softmax ----
    {
        const int h = tid / C::TPH, kl = tid % C::TPH;
        float v[C::SK];
        float mx = -INFINITY;
        #pragma unroll
        for (int jj = 0; jj < C::SK; ++jj) {
            const int k = kl + C::TPH * jj;
            const int kc = min(k, C::MAXK - 1);
            float part[QK_GROUPS];
            #pragma unroll
            for (int w = 0; w < QK_GROUPS; ++w) part[w] = sm.u.a.red[w][h][kc];
            float acc = 0.f;
            #pragma unroll
            for (int w = 0; w < QK_GROUPS; ++w) acc += part[w];
            const float x = (k < per && sm.off[kc].x >= 0) ? (acc * p.scale_log2) : -INFINITY;
            v[jj] = x;
            mx = fmaxf(mx, x);
        }
        #pragma unroll
        for (int o = C::TPH / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float sum = 0.f;
        #pragma unroll
        for (int jj = 0; jj < C::SK; ++jj) {
            const int k = kl + C::TPH * jj;
            const float e = (v[jj] == -INFINITY) ? 0.f : exp2f(v[jj] - mx);
            sum += e;
            if (k < krows) sm.p[h * C::PS + k] = __float2bfloat16_rn(e);
        }
        #pragma unroll
        for (int o = C::TPH / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        __syncthreads();
        if (kl < CL) {
            sm.u.send[kl][H * C::CP + h] = mx;
            sm.u.send[kl][H * C::CP + H + h] = sum;
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");

    // ---- O = P V (V == K) + push partial chunks via DSMEM ----
    {
        constexpr int NTL = C::DW / 8;
        float o[NTL][4];
        #pragma unroll
        for (int nt = 0; nt < NTL; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
        const int ksteps = krows >> 4;
        #pragma unroll
        for (int ks = 0; ks < C::SJ; ++ks) {
            if (ks < ksteps) {
                uint32_t pa[4];
                ldsm_x4(pa, sm.p + (lane & 15) * C::PS + ks * 16 + (lane >> 4) * 8);
                #pragma unroll
                for (int nt = 0; nt < NTL; nt += 2) {
                    uint32_t vb[4];
                    ldsm_x4_t(vb, sm.k + swz(ks * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                             warp * C::DW + nt * 8 + (lane >> 4) * 8));
                    hmma_bf16(o[nt], pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
                    hmma_bf16(o[nt + 1], pa[0], pa[1], pa[2], pa[3], vb[2], vb[3]);
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < NTL; ++nt) {
            const int d = warp * C::DW + nt * 8 + 2 * tq;
            const int own = d / C::DPC;
            const int dd = d - own * C::DPC;
            *reinterpret_cast<float2*>(&sm.u.send[own][g * C::CP + dd]) = make_float2(o[nt][0], o[nt][1]);
            *reinterpret_cast<float2*>(&sm.u.send[own][(g + 8) * C::CP + dd]) = make_float2(o[nt][2], o[nt][3]);
        }
        if constexpr (C::DW % C::DPC == 0) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            constexpr int OPW = C::DW / C::DPC;
            if (lane < OPW) {
                const int own = warp * OPW + lane;
                const unsigned dst = dsmem_map(smem_u32(&sm.recv[crank][0]), unsigned(own));
                const unsigned bar = dsmem_map(smem_u32(&sm.bar), unsigned(own));
                asm volatile(
                    "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                    ::"r"(dst), "r"(smem_u32(&sm.u.send[own][0])), "r"(unsigned(C::CHUNK_BYTES)), "r"(bar)
                    : "memory");
                asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
        }
    }

    // ---- DSMEM Combine + Exact Inverse-RoPE + BF16 Store ----
    const int ch = tid / C::TPH, seg = tid % C::TPH;
    const float sink2 = (ch < p.heads) ? (__ldg(p.sink + ch) * LOG2E) : -INFINITY;
    if constexpr (C::DW % C::DPC != 0) {
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (tid < CL) {
            const unsigned dst = dsmem_map(smem_u32(&sm.recv[crank][0]), unsigned(tid));
            const unsigned bar = dsmem_map(smem_u32(&sm.bar), unsigned(tid));
            asm volatile(
                "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                ::"r"(dst), "r"(smem_u32(&sm.u.send[tid][0])), "r"(unsigned(C::CHUNK_BYTES)), "r"(bar)
                : "memory");
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
    }

    // Wait for all CL incoming chunks on local mbarrier
    for (;;) {
        unsigned r;
        asm volatile(
            "{\n .reg .pred P;\n mbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0;\n selp.u32 %0, 1, 0, P;\n}"
            : "=r"(r)
            : "r"(smem_u32(&sm.bar))
            : "memory");
        if (r) break;
    }

    if (ch < p.heads) {
        const int d0 = crank * C::DPC + seg * C::VPT;
        float mc[CL], lc[CL], vc[CL][C::VPT];
        #pragma unroll
        for (int c = 0; c < CL; ++c) {
            mc[c] = sm.recv[c][H * C::CP + ch];
            lc[c] = sm.recv[c][H * C::CP + H + ch];
            #pragma unroll
            for (int i = 0; i < C::VPT; ++i) {
                vc[c][i] = sm.recv[c][ch * C::CP + seg * C::VPT + i];
            }
        }
        float top_k = -INFINITY;
        #pragma unroll
        for (int c = 0; c < CL; ++c) top_k = fmaxf(top_k, mc[c]);
        const float mt = fmaxf(sink2, top_k);

        float acc[C::VPT];
        #pragma unroll
        for (int i = 0; i < C::VPT; ++i) acc[i] = 0.f;
        float den = (sink2 == -INFINITY) ? 0.f : exp2f(sink2 - mt);
        #pragma unroll
        for (int c = 0; c < CL; ++c) {
            const float w = (mc[c] == -INFINITY) ? 0.f : exp2f(mc[c] - mt);
            den += w * lc[c];
            #pragma unroll
            for (int i = 0; i < C::VPT; ++i) acc[i] += w * vc[c][i];
        }
        const bool valid = (top_k != -INFINITY && den > 0.f && mt < INFINITY);
        __nv_bfloat16* orow = p.out + row * p.out_stride + ch * D + d0;

        if constexpr (C::VPT == 4) {
            float v0 = valid ? round_bf16_f32(__fdiv_rn(acc[0], den)) : 0.f;
            float v1 = valid ? round_bf16_f32(__fdiv_rn(acc[1], den)) : 0.f;
            float v2 = valid ? round_bf16_f32(__fdiv_rn(acc[2], den)) : 0.f;
            float v3 = valid ? round_bf16_f32(__fdiv_rn(acc[3], den)) : 0.f;
            if constexpr (INVERSE_ROPE) {
                if (d0 >= ROPE_START) {
                    const int64_t pos = p.positions[row];
                    const float* cs = p.cos_sin + pos * static_cast<int64_t>(p.cos_sin_stride);
                    const int pair0 = (d0 - ROPE_START) >> 1;
                    const float c0 = cs[pair0],     s0 = cs[32 + pair0];
                    const float c1 = cs[pair0 + 1], s1 = cs[32 + pair0 + 1];
                    const float r0 = v0 * c0 + v1 * s0;
                    v1 = v1 * c0 - v0 * s0;
                    v0 = r0;
                    const float r2 = v2 * c1 + v3 * s1;
                    v3 = v3 * c1 - v2 * s1;
                    v2 = r2;
                }
            }
            *reinterpret_cast<uint2*>(orow) = make_uint2(pack_bf16(v0, v1), pack_bf16(v2, v3));
        } else if constexpr (C::VPT == 2) {
            float v0 = valid ? round_bf16_f32(__fdiv_rn(acc[0], den)) : 0.f;
            float v1 = valid ? round_bf16_f32(__fdiv_rn(acc[1], den)) : 0.f;
            if constexpr (INVERSE_ROPE) {
                if (d0 >= ROPE_START) {
                    const int64_t pos = p.positions[row];
                    const float* cs = p.cos_sin + pos * static_cast<int64_t>(p.cos_sin_stride);
                    const int pair0 = (d0 - ROPE_START) >> 1;
                    const float c0 = cs[pair0], s0 = cs[32 + pair0];
                    const float r0 = v0 * c0 + v1 * s0;
                    v1 = v1 * c0 - v0 * s0;
                    v0 = r0;
                }
            }
            *reinterpret_cast<unsigned*>(orow) = pack_bf16(v0, v1);
        } else {
            // VPT == 1 (CL=16, NW=16): TPH=32 -> entire warp owns one head ch and dims [crank*32, crank*32+32).
            // Condition (d0 >= ROPE_START) is warp-uniform (true iff crank >= 14), and ch < p.heads is warp-uniform!
            float v0 = valid ? round_bf16_f32(__fdiv_rn(acc[0], den)) : 0.f;
            if constexpr (INVERSE_ROPE) {
                if (d0 >= ROPE_START) {
                    const float peer = __shfl_xor_sync(0xffffffffu, v0, 1);
                    const float e = (seg & 1) ? peer : v0;
                    const float o = (seg & 1) ? v0 : peer;
                    const int64_t pos = p.positions[row];
                    const float* cs = p.cos_sin + pos * static_cast<int64_t>(p.cos_sin_stride);
                    const int pair0 = (d0 - ROPE_START) >> 1;
                    const float c0 = cs[pair0], s0 = cs[32 + pair0];
                    v0 = (seg & 1) ? (o * c0 - e * s0) : (e * c0 + o * s0);
                }
            }
            *orow = __float2bfloat16_rn(v0);
        }
    }

    // Ensure outgoing DSMEM reads from u.send finish before CTA SMEM exits
    if (C::DW % C::DPC == 0 ? (lane < C::DW / C::DPC) : (tid < CL)) {
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
}

// ---- Host launch plumbing ----
constexpr size_t SPREAD_SMEM = 120 * 1024;

template <int CL, int NW, bool INV>
size_t request_bytes(bool spread) {
    constexpr size_t sz = sizeof(Smem<CL, NW>);
    return spread ? std::max(sz, SPREAD_SMEM) : sz;
}

template <int CL, int NW, bool INV>
bool ensure_attributes(int device) {
    static std::once_flag flags[64];
    static bool ok[64] = {};
    TORCH_CHECK(device >= 0 && device < 64);
    std::call_once(flags[device], [device] {
        auto* kernel = hopper_sparse_mla_fused_kernel<CL, NW, INV>;
        const int bytes = static_cast<int>(std::max(sizeof(Smem<CL, NW>), SPREAD_SMEM));
        bool good = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        if (good && CL > 8) {
            good = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) == cudaSuccess;
        }
        if (!good) (void)cudaGetLastError();
        ok[device] = good;
    });
    return ok[device];
}

template <int CL, int NW, bool INV>
int max_active_clusters_impl(int device, bool spread) {
    static std::mutex mu;
    static std::array<std::array<int, 2>, 64> cache{};
    std::lock_guard<std::mutex> lock(mu);
    int& slot = cache[device][spread ? 1 : 0];
    if (slot == 0) {
        int n = 0;
        if (ensure_attributes<CL, NW, INV>(device)) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeClusterDimension;
            attr.val.clusterDim.x = CL;
            attr.val.clusterDim.y = 1;
            attr.val.clusterDim.z = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(CL, 1024);
            cfg.blockDim = dim3(NW * 32);
            cfg.dynamicSmemBytes = request_bytes<CL, NW, INV>(spread);
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            if (cudaOccupancyMaxActiveClusters(&n, hopper_sparse_mla_fused_kernel<CL, NW, INV>, &cfg) != cudaSuccess) {
                (void)cudaGetLastError();
                n = 0;
            }
        }
        slot = (n > 0) ? n : -1;
    }
    return slot;
}

template <int CL, int NW, bool INV>
void launch_impl(const Params& p, int rows, bool spread, bool pdl, int device, cudaStream_t stream) {
    TORCH_CHECK((ensure_attributes<CL, NW, INV>(device)), "hopper_sparse_mla_fused: attributes refused");
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = CL;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(CL, rows, 1);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = request_bytes<CL, NW, INV>(spread);
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = pdl ? 2 : 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, hopper_sparse_mla_fused_kernel<CL, NW, INV>, p);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        TORCH_CHECK(false, "hopper_sparse_mla_fused launch failed (CL=", CL, ", NW=", NW, ", rows=", rows, "): ",
                    cudaGetErrorString(err));
    }
}

static int env_warps() {
    static const int nw = [] {
        const char* e = std::getenv("HOPPER_MLA_NW");
        if (e && std::atoi(e) == 8) return 8;
        return 16;
    }();
    return nw;
}

static int env_cluster() {
    static const int cl = [] {
        const char* e = std::getenv("HOPPER_MLA_CL");
        if (!e || !e[0]) return 0;
        int v = std::atoi(e);
        return (v == 8 || v == 16) ? v : 0;
    }();
    return cl;
}

int64_t sparse_mla_fused(
    torch::Tensor q,
    torch::Tensor swa_cache,
    torch::Tensor swa_indices,
    torch::Tensor swa_lens,
    c10::optional<torch::Tensor> cmp_cache,
    c10::optional<torch::Tensor> cmp_indices,
    c10::optional<torch::Tensor> cmp_lens,
    torch::Tensor sink,
    double scale,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> cos_sin,
    torch::Tensor out,
    int64_t cluster_req,
    bool spread,
    bool pdl,
    int64_t stream_ptr
) {
    const int64_t rows = q.size(0);
    if (rows == 0) return 0;
    const int64_t heads = q.size(1);
    TORCH_CHECK(heads >= 1 && heads <= H && q.size(2) == D, "q must be [rows, 1..16, 512]");
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16);
    TORCH_CHECK(q.stride(2) == 1 && q.stride(1) == D && out.stride(2) == 1 && out.stride(1) == D);
    TORCH_CHECK(q.stride(0) % 8 == 0 && out.stride(0) % 8 == 0);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0);
    TORCH_CHECK(sink.scalar_type() == at::kFloat && sink.is_contiguous() && sink.numel() >= heads);
    TORCH_CHECK(swa_cache.dim() == 3 && swa_cache.size(2) == REC_BYTES && swa_cache.stride(2) == 1 &&
                swa_cache.stride(1) == REC_BYTES && swa_cache.stride(0) % 16 == 0);
    TORCH_CHECK(swa_indices.scalar_type() == at::kInt && swa_indices.stride(-1) == 1 && swa_indices.size(0) >= rows);
    TORCH_CHECK(swa_lens.scalar_type() == at::kInt && swa_lens.is_contiguous() && swa_lens.numel() >= rows);

    const auto device = q.device();
    const c10::cuda::OptionalCUDAGuard guard(device);
    const int dev = device.index();
    cudaStream_t stream = (stream_ptr != 0)
        ? reinterpret_cast<cudaStream_t>(stream_ptr)
        : c10::cuda::getCurrentCUDAStream(dev).stream();

    Params p{};
    p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    p.q_stride = q.stride(0);
    p.out_stride = out.stride(0);
    p.sink = sink.data_ptr<float>();
    p.heads = static_cast<int>(heads);
    p.scale_log2 = static_cast<float>(scale * LOG2E);
    p.use_pdl = pdl ? 1 : 0;

    bool inv_rope = positions.has_value() && cos_sin.has_value();
    if (inv_rope) {
        TORCH_CHECK(positions->scalar_type() == at::kLong && positions->is_contiguous() && positions->numel() >= rows);
        TORCH_CHECK(cos_sin->scalar_type() == at::kFloat && cos_sin->stride(1) == 1);
        p.positions = positions->data_ptr<int64_t>();
        p.cos_sin = cos_sin->data_ptr<float>();
        p.cos_sin_stride = static_cast<int>(cos_sin->stride(0));
    }

    p.swa_cache = swa_cache.data_ptr<uint8_t>();
    p.swa_page_stride = swa_cache.stride(0);
    p.swa_bs = static_cast<int>(swa_cache.size(1));
    p.swa_slots = swa_cache.size(0) * swa_cache.size(1);
    p.swa_idx = swa_indices.data_ptr<int>();
    p.swa_idx_stride = swa_indices.stride(0);
    p.swa_width = static_cast<int>(swa_indices.size(-1));
    p.swa_lens = swa_lens.data_ptr<int>();

    if (cmp_cache.has_value()) {
        TORCH_CHECK(cmp_indices.has_value() && cmp_lens.has_value());
        TORCH_CHECK(cmp_cache->dim() == 3 && cmp_cache->size(2) == REC_BYTES && cmp_cache->stride(2) == 1 &&
                    cmp_cache->stride(1) == REC_BYTES && cmp_cache->stride(0) % 16 == 0);
        TORCH_CHECK(cmp_indices->scalar_type() == at::kInt && cmp_indices->stride(-1) == 1 &&
                    cmp_indices->size(0) >= rows);
        TORCH_CHECK(cmp_lens->scalar_type() == at::kInt && cmp_lens->is_contiguous() && cmp_lens->numel() >= rows);
        p.ex_cache = cmp_cache->data_ptr<uint8_t>();
        p.ex_page_stride = cmp_cache->stride(0);
        p.ex_bs = static_cast<int>(cmp_cache->size(1));
        p.ex_slots = cmp_cache->size(0) * cmp_cache->size(1);
        p.ex_idx = cmp_indices->data_ptr<int>();
        p.ex_idx_stride = cmp_indices->stride(0);
        p.ex_width = static_cast<int>(cmp_indices->size(-1));
        p.ex_lens = cmp_lens->data_ptr<int>();
    }

    const int total = p.swa_width + p.ex_width;
    TORCH_CHECK(total > 0 && total <= MAX_TOTAL, "total keys ", total, " > MAX_TOTAL ", MAX_TOTAL);

    const bool w16 = (env_warps() == 16);
    int cl = static_cast<int>(cluster_req != 0 ? cluster_req : env_cluster());
    const int max16 = w16
        ? (inv_rope ? max_active_clusters_impl<16, 16, true>(dev, spread) : max_active_clusters_impl<16, 16, false>(dev, spread))
        : (inv_rope ? max_active_clusters_impl<16, 8, true>(dev, spread)  : max_active_clusters_impl<16, 8, false>(dev, spread));
    if (cl == 0) {
        cl = (total > 256 && rows <= max16) ? 16 : 8;
    }
    if (cl == 16 && max16 <= 0) cl = 8;
    TORCH_CHECK(cl == 8 || cl == 16, "cluster must be 0, 8, or 16");
    p.per_cta = round_up((total + cl - 1) / cl, 8);

    if (cl == 16) {
        if (w16) {
            if (inv_rope) launch_impl<16, 16, true>(p, static_cast<int>(rows), spread, pdl, dev, stream);
            else          launch_impl<16, 16, false>(p, static_cast<int>(rows), spread, pdl, dev, stream);
        } else {
            if (inv_rope) launch_impl<16, 8, true>(p, static_cast<int>(rows), spread, pdl, dev, stream);
            else          launch_impl<16, 8, false>(p, static_cast<int>(rows), spread, pdl, dev, stream);
        }
    } else {
        if (w16) {
            if (inv_rope) launch_impl<8, 16, true>(p, static_cast<int>(rows), spread, pdl, dev, stream);
            else          launch_impl<8, 16, false>(p, static_cast<int>(rows), spread, pdl, dev, stream);
        } else {
            if (inv_rope) launch_impl<8, 8, true>(p, static_cast<int>(rows), spread, pdl, dev, stream);
            else          launch_impl<8, 8, false>(p, static_cast<int>(rows), spread, pdl, dev, stream);
        }
    }
    return cl;
}

int64_t max_active_clusters(int64_t cl, bool spread, bool inv_rope) {
    int dev = 0;
    TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
    const bool w16 = (env_warps() == 16);
    if (cl == 16) {
        if (w16) return inv_rope ? max_active_clusters_impl<16, 16, true>(dev, spread) : max_active_clusters_impl<16, 16, false>(dev, spread);
        return inv_rope ? max_active_clusters_impl<16, 8, true>(dev, spread) : max_active_clusters_impl<16, 8, false>(dev, spread);
    }
    TORCH_CHECK(cl == 8);
    if (w16) return inv_rope ? max_active_clusters_impl<8, 16, true>(dev, spread) : max_active_clusters_impl<8, 16, false>(dev, spread);
    return inv_rope ? max_active_clusters_impl<8, 8, true>(dev, spread) : max_active_clusters_impl<8, 8, false>(dev, spread);
}

}  // namespace hopper_sparse_mla

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("MAX_TOTAL") = hopper_sparse_mla::MAX_TOTAL;
    m.attr("REC_BYTES") = hopper_sparse_mla::REC_BYTES;
    m.def("sparse_mla_fused", &hopper_sparse_mla::sparse_mla_fused,
          "SM90a 1-kernel Cluster DSMEM SparseMLA with fused inverse-RoPE and PDL",
          py::arg("q"), py::arg("swa_cache"), py::arg("swa_indices"), py::arg("swa_lens"),
          py::arg("cmp_cache") = py::none(), py::arg("cmp_indices") = py::none(), py::arg("cmp_lens") = py::none(),
          py::arg("sink"), py::arg("scale"),
          py::arg("positions") = py::none(), py::arg("cos_sin") = py::none(),
          py::arg("out"),
          py::arg("cluster") = 0, py::arg("spread") = true, py::arg("pdl") = true, py::arg("stream_ptr") = 0);
    m.def("max_active_clusters", &hopper_sparse_mla::max_active_clusters,
          py::arg("cluster"), py::arg("spread") = true, py::arg("inv_rope") = true);
}

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <limits>

// Ultra-Fast SM90a PDL-Chained Block & Strict Rejection Sampler V2:
//   - 100% coalesced stride-1 float4 / uint2 loads across all warps (fixes stride-2 penalty!)
//   - Parallel 1-warp-per-row rs_reduce_lse_kernel computes target_lse, draft_lse, target_argmax ONCE!
//     Eliminates all redundant sequential global_lse_64 calls in cum_log_p, residual_mass, rejection!
//   - 1-warp (32-thread) rs_cum_log_p, rs_rejection, rs_insert_resampled -> ZERO __syncthreads()!
//   - High-occupancy RESAMPLE_BLOCK_V=512 (253 CTAs = 2 CTAs/SM) + fast log1p_neg_stable!
//   - Kernel 1 launched normally (PDL-safe against upstream cuBLAS/allgather), Kernels 2..7 PDL-chained!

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

__device__ __forceinline__ float triton_philox_rand32(int64_t seed, int64_t offset, bool includes_zero) {
    uint32_t k0 = static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull);
    uint32_t k1 = static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32);
    uint32_t c0 = static_cast<uint32_t>(static_cast<uint64_t>(offset) & 0xFFFFFFFFull);
    uint32_t c1 = 0u, c2 = 0u, c3 = 0u;
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t lo0 = c0 * M0;
        uint32_t hi0 = __umulhi(c0, M0);
        uint32_t lo1 = c2 * M1;
        uint32_t hi1 = __umulhi(c2, M1);
        uint32_t nc0 = hi1 ^ c1 ^ k0;
        uint32_t nc1 = lo1;
        uint32_t nc2 = hi0 ^ c3 ^ k1;
        uint32_t nc3 = lo0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0;
        k1 += W1;
    }
    int32_t si = static_cast<int32_t>(c0);
    uint32_t ui = (si == (-2147483647 - 1)) ? 0u : static_cast<uint32_t>(si < 0 ? -si : si);
    float u = static_cast<float>(ui) * 4.6566127342e-10f;
    if (!includes_zero && u < 4.6566127342e-10f) u = 4.6566127342e-10f;
    return u;
}

__device__ __forceinline__ int64_t spec_step_seed(int64_t seed, int64_t step) {
    return seed ^ (step << 32);
}

__device__ __forceinline__ uint32_t rotl32(uint32_t v, int s) {
    return (v << s) | (v >> (32 - s));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ float murmur3_uniform32(int64_t seed, int64_t pos, uint32_t offset) {
    uint32_t h = 0u;
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32));
    h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(pos) & 0xFFFFFFFFull));
    h = murmur3_mix(h, offset);
    uint32_t r = murmur3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r >> 16);
    int32_t lo16 = static_cast<int32_t>(r & 0xFFFFu);
    return static_cast<float>(hi16) * 1.52587890625e-05f
         + (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
}

__device__ __forceinline__ float log1p_neg_stable(float v) {
    if (v < 0.25f) {
        float p = 1.0f / 8.0f;
        p = 1.0f / 7.0f + v * p;
        p = 1.0f / 6.0f + v * p;
        p = 1.0f / 5.0f + v * p;
        p = 1.0f / 4.0f + v * p;
        p = 1.0f / 3.0f + v * p;
        p = 1.0f / 2.0f + v * p;
        p = 1.0f + v * p;
        return -v * p;
    }
    return logf(fmaxf(1.0f - v, 5.960464477539063e-08f));
}

__device__ __forceinline__ float gumbel_noise_f32(int64_t seed, int64_t pos, uint32_t token_id) {
    float u = murmur3_uniform32(seed, pos, token_id);
    return -logf(-log1p_neg_stable(u));
}

template <typename T>
__device__ __forceinline__ float load_scalar_f32(const T* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_scalar_f32<float>(const float* ptr, int64_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_scalar_f32<uint16_t>(const uint16_t* ptr, int64_t idx) {
    return __bfloat162float(__ushort_as_bfloat16(ptr[idx]));
}

template <typename T>
__device__ __forceinline__ void load_vec4_f32(const T* ptr, int64_t idx, float out[4]);

template <>
__device__ __forceinline__ void load_vec4_f32<float>(const float* ptr, int64_t idx, float out[4]) {
    float4 v = *reinterpret_cast<const float4*>(ptr + idx);
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <>
__device__ __forceinline__ void load_vec4_f32<uint16_t>(const uint16_t* ptr, int64_t idx, float out[4]) {
    uint2 v = *reinterpret_cast<const uint2*>(ptr + idx);
    __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ int64_t ld_idx(const void* ptr, int64_t i, bool is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ int64_t get_draft_row(int64_t req_state_idx, const void* row_map, bool rm_i64) {
    if (row_map == nullptr) return req_state_idx;
    int64_t r = ld_idx(row_map, req_state_idx, rm_i64);
    return r > 0 ? r : 0ll;
}

__device__ __forceinline__ bool is_bonus_logit(const int32_t* local_pos, int64_t logit_idx, int num_logits) {
    if (logit_idx + 1 >= num_logits) return true;
    return local_pos[logit_idx + 1] == 0;
}

__device__ __forceinline__ float block_reduce_max_256(float val, float s[8]) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
    if (lane == 0) s[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, off));
        if (lane == 0) s[0] = val;
    }
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float s[8]) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
    if (lane == 0) s[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 8) ? s[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s[0] = val;
    }
    __syncthreads();
    float res = s[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void block_reduce_argmax_256(float val, int64_t idx, float sv[8], int64_t si[8], float& out_v, int64_t& out_i) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
    if (lane == 0) { sv[warp] = val; si[warp] = idx; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 8) ? sv[lane] : -INFINITY;
        int64_t bi = (lane < 8) ? si[lane] : 0x7FFFFFFFll;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[0] = bv; si[0] = bi; }
    }
    __syncthreads();
    out_v = sv[0];
    out_i = si[0];
    __syncthreads();
}

// 128-thread (4-warp) block argmax for RESAMPLE_BLOCK_V = 512
__device__ __forceinline__ void block_reduce_argmax_128(float val, int64_t idx, float sv[4], int64_t si[4], float& out_v, int64_t& out_i) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, off);
        int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
    if (lane == 0) { sv[warp] = val; si[warp] = idx; }
    __syncthreads();
    if (warp == 0) {
        float bv = (lane < 4) ? sv[lane] : -INFINITY;
        int64_t bi = (lane < 4) ? si[lane] : 0x7FFFFFFFll;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int64_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[0] = bv; si[0] = bi; }
    }
    __syncthreads();
    out_v = sv[0];
    out_i = si[0];
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Kernel 1: Coalesced local stats (grid = (num_logits, num_vblocks), block = 256)
//           Each thread loads 2 coalesced vec4s: v0 = base_v + tid*4 and v1 = v0 + 1024!
// ---------------------------------------------------------------------------
constexpr int STATS_BLOCK_V = 2048;

template <typename TLogit, typename DLogit, bool HAS_DRAFT>
__global__ void __launch_bounds__(256, 4)
rs_local_stats_v2_kernel(
    int64_t* __restrict__ target_local_argmax,
    float* __restrict__ target_local_max,
    float* __restrict__ target_local_sumexp,
    float* __restrict__ draft_local_max,
    float* __restrict__ draft_local_sumexp,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    int vocab_size, int num_logits, int num_vblocks,
    bool scale_target_temp
) {
    const int64_t logit_idx = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;

    if (is_bonus_logit(expanded_local_pos, logit_idx, num_logits)) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }

    const int32_t draft_step = expanded_local_pos[logit_idx];
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, logit_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const float t_inv = (scale_target_temp && temp != 0.0f && temp != 1.0f) ? (1.0f / temp) : 1.0f;
    const int base_v = blk * STATS_BLOCK_V;
    const TLogit* t_row = target_logits + logit_idx * target_stride;

    __shared__ float s_f[8];
    __shared__ int64_t s_i[8];

    const int v0 = base_v + tid * 4;
    const int v1 = v0 + 1024;
    float tv[8];
    if (v1 + 4 <= vocab_size) {
        load_vec4_f32(t_row, v0, &tv[0]);
        load_vec4_f32(t_row, v1, &tv[4]);
    } else {
        if (v0 + 4 <= vocab_size) {
            load_vec4_f32(t_row, v0, &tv[0]);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                tv[k] = (v0 + k < vocab_size) ? load_scalar_f32(t_row, v0 + k) : -INFINITY;
        }
        if (v1 + 4 <= vocab_size) {
            load_vec4_f32(t_row, v1, &tv[4]);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                tv[4 + k] = (v1 + k < vocab_size) ? load_scalar_f32(t_row, v1 + k) : -INFINITY;
        }
    }

    const int64_t out_off = logit_idx * num_vblocks + blk;
    if (temp == 0.0f) {
        float lmax = -INFINITY;
        int64_t larg = base_v;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (tv[k] > lmax) { lmax = tv[k]; larg = v0 + k; }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (tv[4 + k] > lmax) { lmax = tv[4 + k]; larg = v1 + k; }
        }
        float bmax; int64_t barg;
        block_reduce_argmax_256(lmax, larg, s_f, s_i, bmax, barg);
        if (tid == 0) {
            target_local_max[out_off] = bmax;
            target_local_argmax[out_off] = barg;
        }
    } else {
        if (t_inv != 1.0f) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v0 + k < vocab_size) tv[k] *= t_inv;
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v1 + k < vocab_size) tv[4 + k] *= t_inv;
        }
        float lmax = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 8; ++k) lmax = fmaxf(lmax, tv[k]);
        float bmax = block_reduce_max_256(lmax, s_f);
        float lsum = 0.0f;
        if (bmax > -INFINITY) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v0 + k < vocab_size) lsum += expf(tv[k] - bmax);
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v1 + k < vocab_size) lsum += expf(tv[4 + k] - bmax);
        }
        float bsum = block_reduce_sum_256(lsum, s_f);
        if (tid == 0) {
            target_local_max[out_off] = bmax;
            target_local_sumexp[out_off] = (bmax > -INFINITY) ? bsum : 0.0f;
        }

        if constexpr (HAS_DRAFT) {
            const float inv_t = 1.0f / temp;
            const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
            const DLogit* d_row = draft_logits + drow * draft_s0 + (int64_t)draft_step * draft_s1;
            float dv[8];
            if (v1 + 4 <= vocab_size) {
                load_vec4_f32(d_row, v0, &dv[0]);
                load_vec4_f32(d_row, v1, &dv[4]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) dv[k] *= inv_t;
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    dv[k] = (v0 + k < vocab_size) ? (load_scalar_f32(d_row, v0 + k) * inv_t) : -INFINITY;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    dv[4 + k] = (v1 + k < vocab_size) ? (load_scalar_f32(d_row, v1 + k) * inv_t) : -INFINITY;
            }
            float dmax = -INFINITY;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dmax = fmaxf(dmax, dv[k]);
            float bdmax = block_reduce_max_256(dmax, s_f);
            float dsum = 0.0f;
            if (bdmax > -INFINITY) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (v0 + k < vocab_size) dsum += expf(dv[k] - bdmax);
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (v1 + k < vocab_size) dsum += expf(dv[4 + k] - bdmax);
            }
            float bdsum = block_reduce_sum_256(dsum, s_f);
            if (tid == 0) {
                draft_local_max[out_off] = bdmax;
                draft_local_sumexp[out_off] = (bdmax > -INFINITY) ? bdsum : 0.0f;
            }
        }
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 2+3 Fused: 1 CTA per request (8 warps = 1 warp/draft-row in parallel!)
// Computes target_global_argmax / target_global_lse / draft_global_lse,
// then immediately computes cumulative_log_p in the SAME kernel (saves 1 eager launch!).
// ---------------------------------------------------------------------------
template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK>
__global__ void __launch_bounds__(256, 4)
rs_reduce_lse_cum_log_p_v3_kernel(
    int64_t* __restrict__ target_global_argmax,
    float* __restrict__ target_global_lse,
    float* __restrict__ draft_global_lse,
    float* __restrict__ cumulative_log_p,
    const int64_t* __restrict__ target_local_argmax,
    const float* __restrict__ target_local_max,
    const float* __restrict__ target_local_sumexp,
    const float* __restrict__ draft_local_max,
    const float* __restrict__ draft_local_sumexp,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const float* __restrict__ temp_ptr,
    int num_vblocks,
    bool scale_target_temp
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t req_state_idx = ld_idx(idx_mapping, req_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int num_draft = static_cast<int>(end_idx - start_idx - 1);

    for (int i = warp; i < num_draft; i += 8) {
        const int64_t logit_idx = start_idx + i;
        const int64_t row_off = logit_idx * num_vblocks;
        if (temp == 0.0f) {
            float mx = -INFINITY;
            int64_t arg = 0x7FFFFFFFll;
            for (int b = lane; b < num_vblocks; b += 32) {
                float v = target_local_max[row_off + b];
                int64_t a = target_local_argmax[row_off + b];
                if (v > mx || (v == mx && a < arg)) { mx = v; arg = a; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
                int64_t oa = __shfl_xor_sync(0xFFFFFFFFu, arg, off);
                if (ov > mx || (ov == mx && oa < arg)) { mx = ov; arg = oa; }
            }
            if (lane == 0) target_global_argmax[logit_idx] = arg;
        } else {
            float tmx = -INFINITY;
            for (int b = lane; b < num_vblocks; b += 32) tmx = fmaxf(tmx, target_local_max[row_off + b]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmx = fmaxf(tmx, __shfl_xor_sync(0xFFFFFFFFu, tmx, off));
            float tsm = 0.0f;
            if (tmx > -INFINITY) {
                for (int b = lane; b < num_vblocks; b += 32) {
                    float lm = target_local_max[row_off + b];
                    if (lm > -INFINITY) tsm += target_local_sumexp[row_off + b] * expf(lm - tmx);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) tsm += __shfl_xor_sync(0xFFFFFFFFu, tsm, off);
            }
            if (lane == 0) target_global_lse[logit_idx] = (tmx > -INFINITY) ? (tmx + logf(tsm)) : -INFINITY;

            if constexpr (HAS_DRAFT) {
                float dmx = -INFINITY;
                for (int b = lane; b < num_vblocks; b += 32) dmx = fmaxf(dmx, draft_local_max[row_off + b]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xFFFFFFFFu, dmx, off));
                float dsm = 0.0f;
                if (dmx > -INFINITY) {
                    for (int b = lane; b < num_vblocks; b += 32) {
                        float lm = draft_local_max[row_off + b];
                        if (lm > -INFINITY) dsm += draft_local_sumexp[row_off + b] * expf(lm - dmx);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dsm += __shfl_xor_sync(0xFFFFFFFFu, dsm, off);
                }
                if (lane == 0) draft_global_lse[logit_idx] = (dmx > -INFINITY) ? (dmx + logf(dsm)) : -INFINITY;
            }
        }
    }

    __syncthreads();
    if constexpr (USE_BLOCK) {
        if (tid == 0 && temp != 0.0f) {
            const int64_t drow = HAS_DRAFT ? get_draft_row(req_state_idx, draft_row_map, rm_i64) : 0ll;
            const float inv_t = 1.0f / temp;
            const float t_inv = (scale_target_temp && temp != 1.0f) ? inv_t : 1.0f;
            float log_p = 0.0f;
            for (int i = 0; i < num_draft; ++i) {
                const int64_t logit_idx = start_idx + i;
                const int64_t ds = ld_idx(draft_sampled, logit_idx + 1, ds_i64);
                if (ds >= 0) {
                    float t_val = load_scalar_f32(target_logits, logit_idx * target_stride + ds);
                    if (t_inv != 1.0f) t_val *= t_inv;
                    float t_lp = t_val - target_global_lse[logit_idx];
                    float d_lp = 0.0f;
                    if constexpr (HAS_DRAFT) {
                        d_lp = load_scalar_f32(draft_logits, drow * draft_s0 + (int64_t)i * draft_s1 + ds) * inv_t - draft_global_lse[logit_idx];
                    }
                    log_p = fminf(log_p + (t_lp - d_lp), 0.0f);
                }
                cumulative_log_p[logit_idx] = log_p;
            }
        }
        __syncthreads();
    }
    if (tid == 0) pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 4: Coalesced local_residual_mass (reads precomputed LSE -> zero block LSE overhead!)
// ---------------------------------------------------------------------------
template <typename TLogit, typename DLogit>
__global__ void __launch_bounds__(256, 4)
rs_local_residual_mass_v2_kernel(
    float* __restrict__ local_residual_mass,
    const float* __restrict__ cumulative_log_p,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const float* __restrict__ target_global_lse,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const float* __restrict__ draft_global_lse,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    int vocab_size, int num_logits, int num_vblocks,
    bool scale_target_temp
) {
    pdl_wait();
    const int64_t logit_idx = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;

    const int32_t draft_step = expanded_local_pos[logit_idx];
    if (draft_step == 0 || is_bonus_logit(expanded_local_pos, logit_idx, num_logits)) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }
    if (ld_idx(draft_sampled, logit_idx + 1, ds_i64) < 0) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, logit_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    if (temp == 0.0f) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }

    const float t_lse = target_global_lse[logit_idx];
    const float d_lse = draft_global_lse[logit_idx];
    const float p = expf(cumulative_log_p[logit_idx - 1]);
    const float inv_t = 1.0f / temp;
    const float t_inv = (scale_target_temp && temp != 1.0f) ? inv_t : 1.0f;
    const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
    const TLogit* t_row = target_logits + logit_idx * target_stride;
    const DLogit* d_row = draft_logits + drow * draft_s0 + (int64_t)draft_step * draft_s1;

    const int v0 = blk * STATS_BLOCK_V + tid * 4;
    const int v1 = v0 + 1024;
    float tv[8], dv[8];
    if (v1 + 4 <= vocab_size) {
        load_vec4_f32(t_row, v0, &tv[0]);
        load_vec4_f32(t_row, v1, &tv[4]);
        load_vec4_f32(d_row, v0, &dv[0]);
        load_vec4_f32(d_row, v1, &dv[4]);
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tv[k] = (v0 + k < vocab_size) ? load_scalar_f32(t_row, v0 + k) : -INFINITY;
            dv[k] = (v0 + k < vocab_size) ? load_scalar_f32(d_row, v0 + k) : -INFINITY;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tv[4 + k] = (v1 + k < vocab_size) ? load_scalar_f32(t_row, v1 + k) : -INFINITY;
            dv[4 + k] = (v1 + k < vocab_size) ? load_scalar_f32(d_row, v1 + k) : -INFINITY;
        }
    }

    float lpart = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (v0 + k < vocab_size) {
            float mb = expf(tv[k] * t_inv - t_lse);
            float ms = expf(dv[k] * inv_t - d_lse);
            lpart += fmaxf(p * mb - ms, 0.0f);
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (v1 + k < vocab_size) {
            float mb = expf(tv[4 + k] * t_inv - t_lse);
            float ms = expf(dv[4 + k] * inv_t - d_lse);
            lpart += fmaxf(p * mb - ms, 0.0f);
        }
    }
    __shared__ float s_f[8];
    float bpart = block_reduce_sum_256(lpart, s_f);
    if (tid == 0) local_residual_mass[logit_idx * num_vblocks + blk] = bpart;
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 5: 1-warp (32-thread!) rejection decision -> ZERO __syncthreads(), ~2 us!
// ---------------------------------------------------------------------------
template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK>
__global__ void __launch_bounds__(32, 8)
rs_rejection_v2_kernel(
    int64_t* __restrict__ sampled, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    float* __restrict__ target_rejected_lse,
    float* __restrict__ draft_rejected_lse,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const int64_t* __restrict__ target_global_argmax,
    const float* __restrict__ target_global_lse,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const float* __restrict__ draft_global_lse,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cumulative_log_p,
    const float* __restrict__ local_residual_mass,
    int num_vblocks,
    bool scale_target_temp
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const int64_t req_state_idx = ld_idx(idx_mapping, req_idx, idx_i64);
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int num_draft = static_cast<int>(end_idx - start_idx - 1);
    const int64_t seed = seed_ptr[req_state_idx];
    const float temp = temp_ptr[req_state_idx];
    const bool is_greedy = (temp == 0.0f);
    const int64_t drow = HAS_DRAFT ? get_draft_row(req_state_idx, draft_row_map, rm_i64) : 0ll;
    const float inv_t = is_greedy ? 1.0f : (1.0f / temp);
    const float t_inv = (scale_target_temp && !is_greedy && temp != 1.0f) ? inv_t : 1.0f;

    int accepted_length = 0;
    float target_lse = 0.0f;
    float draft_lse = 0.0f;
    bool verifying = true;

    for (int i = 0; i < num_draft; ++i) {
        const int64_t logit_idx = start_idx + i;
        int64_t ds_raw = ld_idx(draft_sampled, logit_idx + 1, ds_i64);
        bool is_valid_draft = (ds_raw >= 0);
        int64_t ds = is_valid_draft ? ds_raw : 0ll;
        if (!is_greedy) verifying = verifying && is_valid_draft;

        if (verifying) {
            int64_t pos = pos_ptr[logit_idx];
            int64_t step_seed = USE_BLOCK ? spec_step_seed(seed, i) : seed;
            float u = triton_philox_rand32(step_seed, pos, false);
            bool accepted = false;
            int64_t target_argmax = 0;

            if (is_greedy) {
                target_argmax = target_global_argmax[logit_idx];
                accepted = is_valid_draft && (target_argmax == ds);
            } else if constexpr (USE_BLOCK) {
                float prefix_joint_ratio = expf(cumulative_log_p[logit_idx]);
                int64_t next_ds = (i < num_draft - 1) ? ld_idx(draft_sampled, logit_idx + 2, ds_i64) : -1ll;
                float h;
                if (next_ds >= 0) {
                    float rm = 0.0f;
                    if constexpr (HAS_DRAFT) {
                        for (int b = lane; b < num_vblocks; b += 32)
                            rm += local_residual_mass[(logit_idx + 1) * num_vblocks + b];
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            rm += __shfl_xor_sync(0xFFFFFFFFu, rm, off);
                    } else {
                        float nlse = target_global_lse[logit_idx + 1];
                        float p_next = expf(load_scalar_f32(target_logits, (logit_idx + 1) * target_stride + next_ds) * t_inv - nlse);
                        rm = prefix_joint_ratio * (1.0f - p_next) + fmaxf(prefix_joint_ratio * p_next - 1.0f, 0.0f);
                    }
                    float denom = rm + 1.0f - prefix_joint_ratio;
                    h = (denom > 0.0f) ? (rm / denom) : 1.0f;
                } else {
                    h = prefix_joint_ratio;
                }
                if (u <= h) accepted_length = i + 1;
                if (lane == 0) sampled[req_idx * sampled_stride + i] = ds;
            } else {
                float tlse = target_global_lse[logit_idx];
                float t_lp = load_scalar_f32(target_logits, logit_idx * target_stride + ds) * t_inv - tlse;
                float dlse = 0.0f, d_lp = 0.0f;
                if constexpr (HAS_DRAFT) {
                    dlse = draft_global_lse[logit_idx];
                    d_lp = load_scalar_f32(draft_logits, drow * draft_s0 + (int64_t)i * draft_s1 + ds) * inv_t - dlse;
                }
                target_lse = tlse;
                draft_lse = dlse;
                accepted = (t_lp > logf(u) + d_lp);
            }

            if (!USE_BLOCK || is_greedy) {
                verifying = accepted;
                if (accepted) accepted_length += 1;
                if (lane == 0) {
                    sampled[req_idx * sampled_stride + i] = (is_greedy && !accepted) ? target_argmax : ds;
                }
            }
        }
    }

    if (lane == 0) {
        num_sampled_out[req_idx] = accepted_length;
        if constexpr (USE_BLOCK) {
            if (!is_greedy && accepted_length < num_draft) {
                int64_t rej_idx = start_idx + accepted_length;
                target_lse = target_global_lse[rej_idx];
                if constexpr (HAS_DRAFT) draft_lse = draft_global_lse[rej_idx];
            }
        }
        target_rejected_lse[req_idx] = target_lse;
        draft_rejected_lse[req_idx] = draft_lse;
        pdl_launch_dependents();
    }
}

// ---------------------------------------------------------------------------
// Kernel 6: High-occupancy resample (RESAMPLE_BLOCK_V = 512 -> 253 CTAs, block = 128!)
// ---------------------------------------------------------------------------
constexpr int RESAMPLE_BLOCK_V = 512;

template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK>
__global__ void __launch_bounds__(128, 8)
rs_resample_v2_kernel(
    int64_t* __restrict__ resampled_local_argmax,
    float* __restrict__ resampled_local_max,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const float* __restrict__ target_rejected_lse,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const float* __restrict__ draft_rejected_lse,
    const int32_t* __restrict__ rejected_step,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cumulative_log_p,
    int vocab_size, int resample_num_blocks,
    bool scale_target_temp
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;

    const int resample_idx = rejected_step[req_idx];
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int64_t resample_token_idx = start_idx + resample_idx;
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, resample_token_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const bool is_bonus = (resample_token_idx == end_idx - 1);

    if (temp == 0.0f && !is_bonus) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }

    const float t_inv = (scale_target_temp && temp != 0.0f && temp != 1.0f) ? (1.0f / temp) : 1.0f;
    const int64_t rej_draft = is_bonus ? 0ll : ld_idx(draft_sampled, resample_token_idx + 1, ds_i64);
    const bool valid_rej_draft = (rej_draft >= 0);

    const int v0 = blk * RESAMPLE_BLOCK_V + tid * 4;
    const TLogit* t_row = target_logits + resample_token_idx * target_stride;
    float res[4];
    if (v0 + 4 <= vocab_size) {
        load_vec4_f32(t_row, v0, res);
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            res[k] = (v0 + k < vocab_size) ? load_scalar_f32(t_row, v0 + k) : -INFINITY;
    }
    if (t_inv != 1.0f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) if (v0 + k < vocab_size) res[k] *= t_inv;
    }

    if (!is_bonus && valid_rej_draft) {
        if constexpr (HAS_DRAFT) {
            const float inv_t = 1.0f / temp;
            const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
            const DLogit* d_row = draft_logits + drow * draft_s0 + (int64_t)resample_idx * draft_s1;
            float dv[4];
            if (v0 + 4 <= vocab_size) {
                load_vec4_f32(d_row, v0, dv);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    dv[k] = (v0 + k < vocab_size) ? load_scalar_f32(d_row, v0 + k) : -INFINITY;
            }
            const float tlse = target_rejected_lse[req_idx];
            const float dlse = draft_rejected_lse[req_idx];
            const float log_p_tau = (USE_BLOCK && resample_idx > 0) ? cumulative_log_p[resample_token_idx - 1] : 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (v0 + k < vocab_size) {
                    float tlp = res[k] - tlse + log_p_tau;
                    float dlp = dv[k] * inv_t - dlse;
                    float ratio = expf(dlp - tlp);
                    res[k] = (ratio < 1.0f) ? (tlp + log1p_neg_stable(ratio)) : -INFINITY;
                } else {
                    res[k] = -INFINITY;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (v0 + k == rej_draft) res[k] = -INFINITY;
            }
        }
    }

    if (temp != 0.0f) {
        const int64_t seed = seed_ptr[req_state_idx];
        const int64_t pos = pos_ptr[resample_token_idx];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (v0 + k < vocab_size) {
                res[k] += gumbel_noise_f32(seed, pos, static_cast<uint32_t>(v0 + k));
            } else {
                res[k] = -INFINITY;
            }
        }
    }

    float lmax = -INFINITY;
    int64_t larg = blk * RESAMPLE_BLOCK_V;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (v0 + k < vocab_size && res[k] > lmax) {
            lmax = res[k];
            larg = v0 + k;
        }
    }

    __shared__ float s_f[4];
    __shared__ int64_t s_i[4];
    float bmax; int64_t barg;
    block_reduce_argmax_128(lmax, larg, s_f, s_i, bmax, barg);
    if (tid == 0) {
        resampled_local_max[req_idx * resample_num_blocks + blk] = bmax;
        resampled_local_argmax[req_idx * resample_num_blocks + blk] = barg;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// ---------------------------------------------------------------------------
// Kernel 7: 1-warp insert resampled token (ZERO inter-warp race!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32, 8)
rs_insert_resampled_v2_kernel(
    int64_t* __restrict__ sampled, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_ptr,
    const int64_t* __restrict__ resampled_local_argmax,
    const float* __restrict__ resampled_local_max,
    int resample_num_blocks,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const float* __restrict__ temp_ptr
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int lane = threadIdx.x;

    int num_sampled = (lane == 0) ? num_sampled_ptr[req_idx] : 0;
    num_sampled = __shfl_sync(0xFFFFFFFFu, num_sampled, 0);
    if (lane == 0) num_sampled_ptr[req_idx] = num_sampled + 1;

    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int64_t resample_token_idx = start_idx + num_sampled;
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, resample_token_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const bool is_bonus = (resample_token_idx == end_idx - 1);

    if (temp == 0.0f && !is_bonus) return;

    float mx = -INFINITY;
    int best_blk = 0;
    for (int b = lane; b < resample_num_blocks; b += 32) {
        float v = resampled_local_max[req_idx * resample_num_blocks + b];
        if (v != v) v = -INFINITY;
        if (v > mx || (v == mx && b < best_blk)) { mx = v; best_blk = b; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        int ob = __shfl_xor_sync(0xFFFFFFFFu, best_blk, off);
        if (ov > mx || (ov == mx && ob < best_blk)) { mx = ov; best_blk = ob; }
    }
    if (lane == 0) {
        sampled[req_idx * sampled_stride + num_sampled] = resampled_local_argmax[req_idx * resample_num_blocks + best_blk];
    }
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

template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK>
static void dispatch_rs_v2(
    torch::Tensor target_logits,
    c10::optional<torch::Tensor> draft_logits,
    c10::optional<torch::Tensor> draft_row_map,
    torch::Tensor draft_sampled,
    torch::Tensor cu_num_logits,
    torch::Tensor pos,
    torch::Tensor idx_mapping,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor expanded_local_pos,
    torch::Tensor temperature,
    torch::Tensor seed,
    torch::Tensor sampled,
    torch::Tensor num_sampled,
    torch::Tensor scratch_i64,
    torch::Tensor scratch_f32,
    int vocab_size, int num_reqs, int num_logits,
    bool scale_target_temp,
    cudaStream_t stream
) {
    const int num_vblocks = (vocab_size + STATS_BLOCK_V - 1) / STATS_BLOCK_V;
    const int resample_blocks = (vocab_size + RESAMPLE_BLOCK_V - 1) / RESAMPLE_BLOCK_V;

    auto* t_ptr = (const TLogit*)target_logits.data_ptr();
    int64_t t_stride = target_logits.stride(0);
    const DLogit* d_ptr = HAS_DRAFT ? (const DLogit*)draft_logits->data_ptr() : nullptr;
    int64_t d_s0 = HAS_DRAFT ? draft_logits->stride(0) : 0;
    int64_t d_s1 = HAS_DRAFT ? draft_logits->stride(1) : 0;
    const void* drm_ptr = draft_row_map.has_value() ? draft_row_map->data_ptr() : nullptr;
    const bool rm_i64 = draft_row_map.has_value() && draft_row_map->scalar_type() == torch::kInt64;

    const void* ds_ptr = draft_sampled.data_ptr();
    const bool ds_i64 = (draft_sampled.scalar_type() == torch::kInt64);
    auto* cu_ptr = (const int32_t*)cu_num_logits.data_ptr();
    auto* pos_ptr = (const int64_t*)pos.data_ptr();
    const void* idx_ptr = idx_mapping.data_ptr();
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    const void* eidx_ptr = expanded_idx_mapping.data_ptr();
    const bool eidx_i64 = (expanded_idx_mapping.scalar_type() == torch::kInt64);
    auto* elpos_ptr = (const int32_t*)expanded_local_pos.data_ptr();
    auto* temp_ptr = (const float*)temperature.data_ptr();
    auto* seed_ptr = (const int64_t*)seed.data_ptr();
    auto* samp_ptr = (int64_t*)sampled.data_ptr();
    auto* nsamp_ptr = (int32_t*)num_sampled.data_ptr();

    int64_t* ip = (int64_t*)scratch_i64.data_ptr();
    int64_t* t_larg = ip; ip += (int64_t)num_logits * num_vblocks;
    int64_t* t_garg = ip; ip += num_logits;
    int64_t* r_larg = ip;

    float* fp = (float*)scratch_f32.data_ptr();
    float* t_lmax = fp; fp += (int64_t)num_logits * num_vblocks;
    float* t_lsum = fp; fp += (int64_t)num_logits * num_vblocks;
    float* d_lmax = fp; fp += (int64_t)num_logits * num_vblocks;
    float* d_lsum = fp; fp += (int64_t)num_logits * num_vblocks;
    float* t_glse = fp; fp += num_logits;
    float* d_glse = fp; fp += num_logits;
    float* cum_lp = fp; fp += num_logits;
    float* lrm    = fp; fp += (int64_t)num_logits * num_vblocks;
    float* t_rlse = fp; fp += num_reqs;
    float* d_rlse = fp; fp += num_reqs;
    float* r_lmax = fp;

    // Kernel 1: normal launch (PDL-safe!), signals Kernel 2+3
    rs_local_stats_v2_kernel<TLogit, DLogit, HAS_DRAFT><<<dim3(num_logits, num_vblocks), dim3(256), 0, stream>>>(
        t_larg, t_lmax, t_lsum, d_lmax, d_lsum,
        t_ptr, t_stride, d_ptr, d_s0, d_s1, drm_ptr, rm_i64,
        eidx_ptr, eidx_i64, elpos_ptr, temp_ptr, vocab_size, num_logits, num_vblocks, scale_target_temp
    );

    // Kernel 2+3 Fused: 1 CTA per req (8 warps parallel LSE + cum_log_p in 1 launch!)
    launch_pdl(
        rs_reduce_lse_cum_log_p_v3_kernel<TLogit, DLogit, HAS_DRAFT, USE_BLOCK>,
        dim3(num_reqs), dim3(256), stream,
        t_garg, t_glse, d_glse, cum_lp,
        t_larg, t_lmax, t_lsum, d_lmax, d_lsum,
        t_ptr, t_stride, ds_ptr, ds_i64, d_ptr, d_s0, d_s1, drm_ptr, rm_i64,
        cu_ptr, idx_ptr, idx_i64, temp_ptr, num_vblocks, scale_target_temp
    );

    if constexpr (USE_BLOCK && HAS_DRAFT) {
        launch_pdl(
            rs_local_residual_mass_v2_kernel<TLogit, DLogit>,
            dim3(num_logits, num_vblocks), dim3(256), stream,
            lrm, cum_lp, t_ptr, t_stride, t_glse,
            d_ptr, d_s0, d_s1, drm_ptr, rm_i64, d_glse,
            ds_ptr, ds_i64, eidx_ptr, eidx_i64, elpos_ptr, temp_ptr,
            vocab_size, num_logits, num_vblocks, scale_target_temp
        );
    }

    launch_pdl(
        rs_rejection_v2_kernel<TLogit, DLogit, HAS_DRAFT, USE_BLOCK>,
        dim3(num_reqs), dim3(32), stream,
        samp_ptr, sampled.stride(0), nsamp_ptr, t_rlse, d_rlse,
        t_ptr, t_stride, t_garg, t_glse,
        ds_ptr, ds_i64, d_ptr, d_s0, d_s1, drm_ptr, rm_i64, d_glse,
        cu_ptr, idx_ptr, idx_i64, temp_ptr, seed_ptr, pos_ptr, cum_lp, lrm, num_vblocks, scale_target_temp
    );

    launch_pdl(
        rs_resample_v2_kernel<TLogit, DLogit, HAS_DRAFT, USE_BLOCK>,
        dim3(num_reqs, resample_blocks), dim3(128), stream,
        r_larg, r_lmax, t_ptr, t_stride, t_rlse,
        d_ptr, d_s0, d_s1, drm_ptr, rm_i64, d_rlse,
        nsamp_ptr, cu_ptr, eidx_ptr, eidx_i64, ds_ptr, ds_i64, temp_ptr, seed_ptr, pos_ptr, cum_lp,
        vocab_size, resample_blocks, scale_target_temp
    );

    launch_pdl(
        rs_insert_resampled_v2_kernel,
        dim3(num_reqs), dim3(32), stream,
        samp_ptr, sampled.stride(0), nsamp_ptr, r_larg, r_lmax, resample_blocks,
        cu_ptr, eidx_ptr, eidx_i64, temp_ptr
    );
}

std::tuple<torch::Tensor, torch::Tensor> hopper_rejection_sample(
    torch::Tensor target_logits,
    c10::optional<torch::Tensor> draft_logits,
    c10::optional<torch::Tensor> draft_row_map,
    torch::Tensor draft_sampled,
    torch::Tensor cu_num_logits,
    torch::Tensor pos,
    torch::Tensor idx_mapping,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor expanded_local_pos,
    torch::Tensor temperature,
    torch::Tensor seed,
    torch::Tensor scratch_i64,
    torch::Tensor scratch_f32,
    int num_spec_steps,
    int vocab_size,
    bool use_block_verification,
    bool scale_target_temp,
    int64_t stream_ptr
) {
    const int num_reqs = cu_num_logits.size(0) - 1;
    const int num_logits = target_logits.size(0);
    auto sampled = torch::empty({num_reqs, num_spec_steps + 1}, draft_sampled.options().dtype(torch::kInt64));
    auto num_sampled = torch::empty({num_reqs}, draft_sampled.options().dtype(torch::kInt32));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const bool has_draft = draft_logits.has_value();
    const bool t_f32 = (target_logits.scalar_type() == torch::kFloat32);
    const bool d_f32 = has_draft ? (draft_logits->scalar_type() == torch::kFloat32) : true;

    #define CALL(TL, DL, HD, UB) dispatch_rs_v2<TL, DL, HD, UB>( \
        target_logits, draft_logits, draft_row_map, draft_sampled, cu_num_logits, pos, \
        idx_mapping, expanded_idx_mapping, expanded_local_pos, temperature, seed, \
        sampled, num_sampled, scratch_i64, scratch_f32, vocab_size, num_reqs, num_logits, scale_target_temp, stream)

    if (t_f32) {
        if (has_draft) {
            if (d_f32) {
                if (use_block_verification) CALL(float, float, true, true);
                else CALL(float, float, true, false);
            } else {
                if (use_block_verification) CALL(float, uint16_t, true, true);
                else CALL(float, uint16_t, true, false);
            }
        } else {
            if (use_block_verification) CALL(float, float, false, true);
            else CALL(float, float, false, false);
        }
    } else {
        if (has_draft) {
            if (d_f32) {
                if (use_block_verification) CALL(uint16_t, float, true, true);
                else CALL(uint16_t, float, true, false);
            } else {
                if (use_block_verification) CALL(uint16_t, uint16_t, true, true);
                else CALL(uint16_t, uint16_t, true, false);
            }
        } else {
            if (use_block_verification) CALL(uint16_t, uint16_t, false, true);
            else CALL(uint16_t, uint16_t, false, false);
        }
    }
    #undef CALL
    return {sampled, num_sampled};
}

// Coalesced stride-1 float4 / uint2 apply_temperature!
template <typename TLogit>
__global__ void __launch_bounds__(256, 4)
rs_apply_temperature_v2_kernel(
    TLogit* __restrict__ logits, int64_t logits_stride,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const float* __restrict__ temp_ptr,
    int vocab_size
) {
    const int64_t tok = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, tok, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    if (temp == 0.0f || temp == 1.0f) return;
    const float inv_t = 1.0f / temp;
    const int v0 = blk * 2048 + tid * 4;
    const int v1 = v0 + 1024;
    TLogit* row = logits + tok * logits_stride;
    if constexpr (std::is_same_v<TLogit, float>) {
        if (v0 + 4 <= vocab_size) {
            float4 a = *reinterpret_cast<const float4*>(row + v0);
            a.x *= inv_t; a.y *= inv_t; a.z *= inv_t; a.w *= inv_t;
            *reinterpret_cast<float4*>(row + v0) = a;
        } else {
            for (int k = 0; k < 4 && v0 + k < vocab_size; ++k) row[v0 + k] *= inv_t;
        }
        if (v1 + 4 <= vocab_size) {
            float4 b = *reinterpret_cast<const float4*>(row + v1);
            b.x *= inv_t; b.y *= inv_t; b.z *= inv_t; b.w *= inv_t;
            *reinterpret_cast<float4*>(row + v1) = b;
        } else {
            for (int k = 0; k < 4 && v1 + k < vocab_size; ++k) row[v1 + k] *= inv_t;
        }
    } else {
        auto scale4 = [&](int v) {
            if (v + 4 <= vocab_size) {
                uint2 p = *reinterpret_cast<const uint2*>(row + v);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
                uint32_t r0, r1;
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r0) : "f"(f0.x * inv_t), "f"(f0.y * inv_t));
                asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r1) : "f"(f1.x * inv_t), "f"(f1.y * inv_t));
                *reinterpret_cast<uint2*>(row + v) = make_uint2(r0, r1);
            } else {
                for (int k = 0; k < 4 && v + k < vocab_size; ++k) {
                    float x = __bfloat162float(__ushort_as_bfloat16(row[v + k])) * inv_t;
                    row[v + k] = __bfloat16_as_ushort(__float2bfloat16_rn(x));
                }
            }
        };
        scale4(v0);
        scale4(v1);
    }
}

void hopper_apply_temperature(
    torch::Tensor logits,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor temperature,
    int64_t stream_ptr
) {
    const int num_tokens = logits.size(0);
    const int vocab_size = logits.size(1);
    if (num_tokens == 0) return;
    const int num_blocks = (vocab_size + 2047) / 2048;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool idx_i64 = (expanded_idx_mapping.scalar_type() == torch::kInt64);
    if (logits.scalar_type() == torch::kFloat32) {
        rs_apply_temperature_v2_kernel<float><<<dim3(num_tokens, num_blocks), 256, 0, stream>>>(
            (float*)logits.data_ptr(), logits.stride(0),
            expanded_idx_mapping.data_ptr(), idx_i64,
            (const float*)temperature.data_ptr(), vocab_size);
    } else {
        rs_apply_temperature_v2_kernel<uint16_t><<<dim3(num_tokens, num_blocks), 256, 0, stream>>>(
            (uint16_t*)logits.data_ptr(), logits.stride(0),
            expanded_idx_mapping.data_ptr(), idx_i64,
            (const float*)temperature.data_ptr(), vocab_size);
    }
}

// ---------------------------------------------------------------------------
// Fast 1-warp fused _get_num_drafted_and_verified (replaces 7 eager PyTorch ops!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(32, 8)
num_drafted_and_verified_kernel(
    const int64_t* __restrict__ draft_tokens, int64_t dt_stride, int num_spec,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const int32_t* __restrict__ cu_num_logits,
    int num_bonus_tokens, int num_reqs,
    int64_t* __restrict__ out_num_drafted,
    int64_t* __restrict__ out_num_verified
) {
    int r = blockIdx.x * 32 + threadIdx.x;
    if (r >= num_reqs) return;
    int64_t req_slot = ld_idx(idx_mapping, r, idx_i64);
    const int64_t* row = draft_tokens + req_slot * dt_stride;
    int64_t drafted = 0;
    for (int j = 0; j < num_spec; ++j) {
        if (row[j] != -1ll) drafted++;
    }
    int64_t in_fwd = static_cast<int64_t>(cu_num_logits[r + 1] - cu_num_logits[r] - num_bonus_tokens);
    out_num_drafted[r] = drafted;
    out_num_verified[r] = (in_fwd < drafted) ? in_fwd : drafted;
}

std::tuple<torch::Tensor, torch::Tensor> hopper_num_drafted_and_verified(
    torch::Tensor draft_tokens,
    torch::Tensor idx_mapping,
    torch::Tensor cu_num_logits,
    int num_bonus_tokens,
    int64_t stream_ptr
) {
    const int num_reqs = idx_mapping.size(0);
    const int num_spec = draft_tokens.size(1);
    auto opts = draft_tokens.options().dtype(torch::kInt64);
    auto out_drafted = torch::empty({num_reqs}, opts);
    auto out_verified = torch::empty({num_reqs}, opts);
    if (num_reqs == 0) return {out_drafted, out_verified};
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    const int grid = (num_reqs + 31) / 32;
    num_drafted_and_verified_kernel<<<grid, 32, 0, stream>>>(
        (const int64_t*)draft_tokens.data_ptr(), draft_tokens.stride(0), num_spec,
        idx_mapping.data_ptr(), idx_i64,
        (const int32_t*)cu_num_logits.data_ptr(),
        num_bonus_tokens, num_reqs,
        (int64_t*)out_drafted.data_ptr(),
        (int64_t*)out_verified.data_ptr()
    );
    return {out_drafted, out_verified};
}

// ---------------------------------------------------------------------------
// Fused 3-group prepare_dflash_inputs (replaces 3 sequential Triton launches!)
// Exact match for cp_size == 1 with 3 draft KV groups (DeepSeek-V4.1 DSpark).
// ---------------------------------------------------------------------------
constexpr int DFLASH_PAD_PROGS = 32;
constexpr int DFLASH_BLOCK = 128;

__global__ void __launch_bounds__(DFLASH_BLOCK, 4)
prepare_dflash_inputs_3grp_kernel(
    // Outputs (shared)
    int32_t* __restrict__ out_input_ids,
    int64_t* __restrict__ out_query_positions,
    bool* __restrict__ out_is_padding,
    int32_t* __restrict__ out_query_start_loc,
    int32_t* __restrict__ out_seq_lens,
    int64_t* __restrict__ out_context_positions,
    int64_t* __restrict__ out_sample_indices,
    int64_t* __restrict__ out_sample_pos,
    int64_t* __restrict__ out_sample_idx_mapping,
    float* __restrict__ out_temperature,
    int64_t* __restrict__ out_seeds,
    // Per-group slot outputs (3 groups)
    int64_t* __restrict__ out_q_slot0, int64_t* __restrict__ out_q_slot1, int64_t* __restrict__ out_q_slot2,
    int64_t* __restrict__ out_c_slot0, int64_t* __restrict__ out_c_slot1, int64_t* __restrict__ out_c_slot2,
    // Inputs
    const int64_t* __restrict__ target_positions,
    const int32_t* __restrict__ target_query_start_loc,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const void* __restrict__ last_sampled, bool ls_i64,
    const int32_t* __restrict__ next_prefill_tokens,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ num_rejected_ptr,
    const float* __restrict__ in_temperature,
    const int64_t* __restrict__ in_seeds,
    // Per-group block tables (3 groups)
    const int32_t* __restrict__ bt0, int64_t bt0_stride,
    const int32_t* __restrict__ bt1, int64_t bt1_stride,
    const int32_t* __restrict__ bt2, int64_t bt2_stride,
    int block_size0, int block_stride0,
    int block_size1, int block_stride1,
    int block_size2, int block_stride2,
    int parallel_drafting_token_id,
    int num_query_per_req,
    int num_speculative_steps,
    int max_num_reqs,
    int max_num_tokens,
    int max_model_len,
    int num_reqs,
    bool sample_from_anchor
) {
    const int req_idx = blockIdx.x;
    const int block_idx = blockIdx.y;
    const int tid = threadIdx.x;

    if (req_idx >= num_reqs) {
        if (block_idx != 0) return;
        const int pad_idx = req_idx - num_reqs;
        const int start = pad_idx * DFLASH_BLOCK + tid;
        const int stride = DFLASH_PAD_PROGS * DFLASH_BLOCK;
        const int last_query_end = num_reqs * num_query_per_req;

        for (int i = num_reqs + start; i <= max_num_reqs; i += stride) {
            out_query_start_loc[i] = last_query_end;
        }
        for (int i = num_reqs + start; i < max_num_reqs; i += stride) {
            out_seq_lens[i] = 0;
        }
        const int pad_end = max_num_reqs * num_speculative_steps;
        for (int i = num_reqs * num_speculative_steps + start; i < pad_end; i += stride) {
            out_sample_indices[i] = 0ll;
            out_sample_pos[i] = 0ll;
            out_sample_idx_mapping[i] = -1ll;
        }
        for (int i = last_query_end + start; i < max_num_tokens; i += stride) {
            out_input_ids[i] = 0;
            out_query_positions[i] = 0ll;
            out_is_padding[i] = true;
            out_q_slot0[i] = -1ll;
            out_q_slot1[i] = -1ll;
            out_q_slot2[i] = -1ll;
        }
        return;
    }

    const int64_t req_state_idx = ld_idx(idx_mapping, req_idx, idx_i64);
    const int ctx_start = target_query_start_loc[req_idx];
    const int ctx_end = target_query_start_loc[req_idx + 1];
    const int num_ctx = ctx_end - ctx_start;
    const int num_rejected = num_rejected_ptr[req_idx];
    const int valid_ctx_end = ctx_end - num_rejected;
    const int num_valid_ctx = valid_ctx_end - ctx_start;
    const int num_sampled = num_sampled_ptr[req_idx];
    const int32_t bonus_token = (num_sampled > 0)
        ? static_cast<int32_t>(ld_idx(last_sampled, req_state_idx, ls_i64))
        : next_prefill_tokens[req_state_idx];
    const int64_t last_valid_pos = target_positions[valid_ctx_end - 1];
    const int query_base = req_idx * num_query_per_req;

    const int j = block_idx * DFLASH_BLOCK + tid;
    const bool is_ctx = (j < num_ctx);
    const bool is_valid_ctx = (j < num_valid_ctx);
    const bool is_query = (j >= num_valid_ctx) && (j < num_valid_ctx + num_query_per_req);
    const int query_off = j - num_valid_ctx;

    auto map_slot = [&](int64_t pos_val, const int32_t* bt, int64_t bt_stride, int bsz, int bstr, bool valid) -> int64_t {
        if (!valid) return -1ll;
        int64_t bnum = pos_val / bsz;
        if (bnum > bt_stride - 1) bnum = bt_stride - 1;
        int64_t bid = static_cast<int64_t>(bt[req_idx * bt_stride + bnum]);
        if (bid == 0) return -1ll;
        return bid * bstr + (pos_val % bsz);
    };

    if (is_ctx) {
        int64_t ctx_pos = is_valid_ctx ? target_positions[ctx_start + j] : 0ll;
        out_context_positions[ctx_start + j] = ctx_pos;
        out_c_slot0[ctx_start + j] = map_slot(ctx_pos, bt0, bt0_stride, block_size0, block_stride0, is_valid_ctx);
        out_c_slot1[ctx_start + j] = map_slot(ctx_pos, bt1, bt1_stride, block_size1, block_stride1, is_valid_ctx);
        out_c_slot2[ctx_start + j] = map_slot(ctx_pos, bt2, bt2_stride, block_size2, block_stride2, is_valid_ctx);
    }

    if (is_query) {
        int64_t query_pos = last_valid_pos + 1ll + static_cast<int64_t>(query_off);
        int query_idx = query_base + query_off;
        int32_t input_id = (query_off == 0) ? bonus_token : parallel_drafting_token_id;
        int64_t clamped_pos = (query_pos < max_model_len - 1) ? query_pos : static_cast<int64_t>(max_model_len - 1);

        out_input_ids[query_idx] = input_id;
        out_is_padding[query_idx] = false;
        out_query_positions[query_idx] = clamped_pos;
        out_q_slot0[query_idx] = map_slot(query_pos, bt0, bt0_stride, block_size0, block_stride0, true);
        out_q_slot1[query_idx] = map_slot(query_pos, bt1, bt1_stride, block_size1, block_stride1, true);
        out_q_slot2[query_idx] = map_slot(query_pos, bt2, bt2_stride, block_size2, block_stride2, true);

        const int sample_off = sample_from_anchor ? 0 : 1;
        if (query_off >= sample_off) {
            int sample_idx = req_idx * num_speculative_steps + (query_off - sample_off);
            int64_t sample_pos = sample_from_anchor ? (query_pos + 1ll) : query_pos;
            out_sample_indices[sample_idx] = static_cast<int64_t>(query_idx);
            out_sample_pos[sample_idx] = sample_pos;
            out_sample_idx_mapping[sample_idx] = req_state_idx;
        }
    }

    if (block_idx == 0 && tid == 0) {
        out_query_start_loc[req_idx] = query_base;
        int64_t sl = last_valid_pos + 1ll + static_cast<int64_t>(num_query_per_req);
        if (sl > max_model_len) sl = max_model_len;
        out_seq_lens[req_idx] = static_cast<int32_t>(sl);
        out_temperature[req_state_idx] = in_temperature[req_state_idx];
        out_seeds[req_state_idx] = in_seeds[req_state_idx];
    }
}

void hopper_prepare_dflash_inputs_3grp(
    torch::Tensor out_input_ids,
    torch::Tensor out_query_positions,
    torch::Tensor out_is_padding,
    torch::Tensor out_query_start_loc,
    torch::Tensor out_seq_lens,
    torch::Tensor out_context_positions,
    torch::Tensor out_sample_indices,
    torch::Tensor out_sample_pos,
    torch::Tensor out_sample_idx_mapping,
    torch::Tensor out_temperature,
    torch::Tensor out_seeds,
    torch::Tensor out_q_slot0, torch::Tensor out_q_slot1, torch::Tensor out_q_slot2,
    torch::Tensor out_c_slot0, torch::Tensor out_c_slot1, torch::Tensor out_c_slot2,
    torch::Tensor target_positions,
    torch::Tensor target_query_start_loc,
    torch::Tensor idx_mapping,
    torch::Tensor last_sampled,
    torch::Tensor next_prefill_tokens,
    torch::Tensor num_sampled,
    torch::Tensor num_rejected,
    torch::Tensor in_temperature,
    torch::Tensor in_seeds,
    torch::Tensor bt0, torch::Tensor bt1, torch::Tensor bt2,
    int block_size0, int block_stride0,
    int block_size1, int block_stride1,
    int block_size2, int block_stride2,
    int parallel_drafting_token_id,
    int num_query_per_req,
    int num_speculative_steps,
    int max_num_reqs,
    int max_num_tokens,
    int max_model_len,
    int num_reqs,
    int max_tokens_per_req,
    bool sample_from_anchor,
    int64_t stream_ptr
) {
    const int num_blocks = (max_tokens_per_req + DFLASH_BLOCK - 1) / DFLASH_BLOCK;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    const bool ls_i64 = (last_sampled.scalar_type() == torch::kInt64);
    prepare_dflash_inputs_3grp_kernel<<<dim3(num_reqs + DFLASH_PAD_PROGS, num_blocks), DFLASH_BLOCK, 0, stream>>>(
        (int32_t*)out_input_ids.data_ptr(),
        (int64_t*)out_query_positions.data_ptr(),
        (bool*)out_is_padding.data_ptr(),
        (int32_t*)out_query_start_loc.data_ptr(),
        (int32_t*)out_seq_lens.data_ptr(),
        (int64_t*)out_context_positions.data_ptr(),
        (int64_t*)out_sample_indices.data_ptr(),
        (int64_t*)out_sample_pos.data_ptr(),
        (int64_t*)out_sample_idx_mapping.data_ptr(),
        (float*)out_temperature.data_ptr(),
        (int64_t*)out_seeds.data_ptr(),
        (int64_t*)out_q_slot0.data_ptr(), (int64_t*)out_q_slot1.data_ptr(), (int64_t*)out_q_slot2.data_ptr(),
        (int64_t*)out_c_slot0.data_ptr(), (int64_t*)out_c_slot1.data_ptr(), (int64_t*)out_c_slot2.data_ptr(),
        (const int64_t*)target_positions.data_ptr(),
        (const int32_t*)target_query_start_loc.data_ptr(),
        idx_mapping.data_ptr(), idx_i64,
        last_sampled.data_ptr(), ls_i64,
        (const int32_t*)next_prefill_tokens.data_ptr(),
        (const int32_t*)num_sampled.data_ptr(),
        (const int32_t*)num_rejected.data_ptr(),
        (const float*)in_temperature.data_ptr(),
        (const int64_t*)in_seeds.data_ptr(),
        (const int32_t*)bt0.data_ptr(), bt0.stride(0),
        (const int32_t*)bt1.data_ptr(), bt1.stride(0),
        (const int32_t*)bt2.data_ptr(), bt2.stride(0),
        block_size0, block_stride0,
        block_size1, block_stride1,
        block_size2, block_stride2,
        parallel_drafting_token_id,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        num_reqs,
        sample_from_anchor
    );
}

// ---------------------------------------------------------------------------
// Weapon 3a: SM90a Vocab-Sharded Rejection Sampler (4 ranks x V/4 vocab each!)
//   - Eliminates Target LMHead AllGatherRows (~16 us) + 3/4 of RS HBM/compute (~60-75 us)
//   - Pairs with ShardedMarkov local_cache_only (eliminates peer staging writes + tail copy, ~22 us)
//   - 3 tiny (<384B) NVLink P2P symmetric memory exchanges with release/acquire sys semantics!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void wait_flag_sys_u32(const uint32_t* ptr, uint32_t tag) {
    while (ld_relaxed_sys_u32(ptr) != tag) {}
    asm volatile("fence.acq_rel.sys;\n" ::: "memory");
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int64_t ld_cg_i64(const int64_t* ptr) {
    int64_t v;
    asm volatile("ld.global.cg.s64 %0, [%1];\n" : "=l"(v) : "l"(ptr));
    return v;
}

constexpr int RS_MAX_REQS = 16;
constexpr int RS_MAX_RANKS = 8;
constexpr int RS_MAX_DRAFT = 16;

struct ShardedRSReqSlot {
    float t_max[RS_MAX_RANKS][RS_MAX_DRAFT];
    float t_sum[RS_MAX_RANKS][RS_MAX_DRAFT];
    float d_max[RS_MAX_RANKS][RS_MAX_DRAFT];
    float d_sum[RS_MAX_RANKS][RS_MAX_DRAFT];
    float t_ds[RS_MAX_RANKS][RS_MAX_DRAFT];
    float d_ds[RS_MAX_RANKS][RS_MAX_DRAFT];
    int64_t t_argmax[RS_MAX_RANKS][RS_MAX_DRAFT];
    uint32_t flag1[RS_MAX_RANKS];

    float rm_local[RS_MAX_RANKS][RS_MAX_DRAFT];
    uint32_t flag2[RS_MAX_RANKS];

    float res_val[RS_MAX_RANKS];
    int64_t res_tok[RS_MAX_RANKS];
    uint32_t flag3[RS_MAX_RANKS];
};

struct ShardedRSMailbox {
    ShardedRSReqSlot slots[2][RS_MAX_REQS];
};

// Sharded Kernel 1: Local stats over rank's [0..vocab_local) shard (16 blocks instead of 64!)
template <typename TLogit, typename DLogit, bool HAS_DRAFT>
__global__ void __launch_bounds__(256, 4)
rs_sharded_local_stats_kernel(
    int64_t* __restrict__ target_local_argmax,
    float* __restrict__ target_local_max,
    float* __restrict__ target_local_sumexp,
    float* __restrict__ draft_local_max,
    float* __restrict__ draft_local_sumexp,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1, int64_t draft_offset,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    int vocab_local, int vocab_offset, int num_logits, int num_vblocks,
    bool scale_target_temp
) {
    const int64_t logit_idx = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;

    if (is_bonus_logit(expanded_local_pos, logit_idx, num_logits)) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }

    const int32_t draft_step = expanded_local_pos[logit_idx];
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, logit_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const float t_inv = (scale_target_temp && temp != 0.0f && temp != 1.0f) ? (1.0f / temp) : 1.0f;
    const int base_v = blk * STATS_BLOCK_V;
    const TLogit* t_row = target_logits + logit_idx * target_stride;

    __shared__ float s_f[8];
    __shared__ int64_t s_i[8];

    const int v0 = base_v + tid * 4;
    const int v1 = v0 + 1024;
    float tv[8];
    if (v1 + 4 <= vocab_local) {
        load_vec4_f32(t_row, v0, &tv[0]);
        load_vec4_f32(t_row, v1, &tv[4]);
    } else {
        if (v0 + 4 <= vocab_local) {
            load_vec4_f32(t_row, v0, &tv[0]);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                tv[k] = (v0 + k < vocab_local) ? load_scalar_f32(t_row, v0 + k) : -INFINITY;
        }
        if (v1 + 4 <= vocab_local) {
            load_vec4_f32(t_row, v1, &tv[4]);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                tv[4 + k] = (v1 + k < vocab_local) ? load_scalar_f32(t_row, v1 + k) : -INFINITY;
        }
    }

    const int64_t out_off = logit_idx * num_vblocks + blk;
    if (temp == 0.0f) {
        float lmax = -INFINITY;
        int64_t larg = static_cast<int64_t>(vocab_offset + base_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (v0 + k < vocab_local && tv[k] > lmax) { lmax = tv[k]; larg = static_cast<int64_t>(vocab_offset + v0 + k); }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (v1 + k < vocab_local && tv[4 + k] > lmax) { lmax = tv[4 + k]; larg = static_cast<int64_t>(vocab_offset + v1 + k); }
        }
        float bmax; int64_t barg;
        block_reduce_argmax_256(lmax, larg, s_f, s_i, bmax, barg);
        if (tid == 0) {
            target_local_max[out_off] = bmax;
            target_local_argmax[out_off] = barg;
        }
    } else {
        if (t_inv != 1.0f) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v0 + k < vocab_local) tv[k] *= t_inv;
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v1 + k < vocab_local) tv[4 + k] *= t_inv;
        }
        float lmax = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 8; ++k) lmax = fmaxf(lmax, tv[k]);
        float bmax = block_reduce_max_256(lmax, s_f);
        float lsum = 0.0f;
        if (bmax > -INFINITY) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v0 + k < vocab_local) lsum += expf(tv[k] - bmax);
            #pragma unroll
            for (int k = 0; k < 4; ++k) if (v1 + k < vocab_local) lsum += expf(tv[4 + k] - bmax);
        }
        float bsum = block_reduce_sum_256(lsum, s_f);
        if (tid == 0) {
            target_local_max[out_off] = bmax;
            target_local_sumexp[out_off] = (bmax > -INFINITY) ? bsum : 0.0f;
        }

        if constexpr (HAS_DRAFT) {
            const float inv_t = 1.0f / temp;
            const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
            const DLogit* d_row = draft_logits + drow * draft_s0 + (int64_t)draft_step * draft_s1 + draft_offset;
            float dv[8];
            if (v1 + 4 <= vocab_local) {
                load_vec4_f32(d_row, v0, &dv[0]);
                load_vec4_f32(d_row, v1, &dv[4]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) dv[k] *= inv_t;
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    dv[k] = (v0 + k < vocab_local) ? (load_scalar_f32(d_row, v0 + k) * inv_t) : -INFINITY;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    dv[4 + k] = (v1 + k < vocab_local) ? (load_scalar_f32(d_row, v1 + k) * inv_t) : -INFINITY;
            }
            float dmax = -INFINITY;
            #pragma unroll
            for (int k = 0; k < 8; ++k) dmax = fmaxf(dmax, dv[k]);
            float bdmax = block_reduce_max_256(dmax, s_f);
            float dsum = 0.0f;
            if (bdmax > -INFINITY) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (v0 + k < vocab_local) dsum += expf(dv[k] - bdmax);
                #pragma unroll
                for (int k = 0; k < 4; ++k) if (v1 + k < vocab_local) dsum += expf(dv[4 + k] - bdmax);
            }
            float bdsum = block_reduce_sum_256(dsum, s_f);
            if (tid == 0) {
                draft_local_max[out_off] = bdmax;
                draft_local_sumexp[out_off] = (bdmax > -INFINITY) ? bdsum : 0.0f;
            }
        }
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// Sharded Kernel 2+3: Reduce local blocks -> NVLink Exchange #1 -> global LSE/argmax + cum_log_p!
template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK>
__global__ void __launch_bounds__(256, 4)
rs_sharded_reduce_lse_cum_log_p_kernel(
    int64_t* __restrict__ target_global_argmax,
    float* __restrict__ target_global_lse,
    float* __restrict__ draft_global_lse,
    float* __restrict__ cumulative_log_p,
    const int64_t* __restrict__ target_local_argmax,
    const float* __restrict__ target_local_max,
    const float* __restrict__ target_local_sumexp,
    const float* __restrict__ draft_local_max,
    const float* __restrict__ draft_local_sumexp,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1, int64_t draft_offset,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ peers,
    int rank, int world, int vocab_local, int vocab_offset,
    int num_vblocks, bool scale_target_temp,
    uint32_t epoch
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t req_state_idx = ld_idx(idx_mapping, req_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int num_draft = static_cast<int>(end_idx - start_idx - 1);
    const float inv_t = (temp != 0.0f) ? (1.0f / temp) : 1.0f;
    const float t_inv = (scale_target_temp && temp != 0.0f && temp != 1.0f) ? inv_t : 1.0f;
    const int64_t drow = HAS_DRAFT ? get_draft_row(req_state_idx, draft_row_map, rm_i64) : 0ll;

    __shared__ float s_tmax[RS_MAX_DRAFT], s_tsum[RS_MAX_DRAFT];
    __shared__ float s_dmax[RS_MAX_DRAFT], s_dsum[RS_MAX_DRAFT];
    __shared__ float s_tds[RS_MAX_DRAFT], s_dds[RS_MAX_DRAFT];
    __shared__ int64_t s_targ[RS_MAX_DRAFT];

    for (int i = warp; i < num_draft; i += 8) {
        const int64_t logit_idx = start_idx + i;
        const int64_t row_off = logit_idx * num_vblocks;
        if (temp == 0.0f) {
            float mx = -INFINITY;
            int64_t arg = 0x7FFFFFFFll;
            for (int b = lane; b < num_vblocks; b += 32) {
                float v = target_local_max[row_off + b];
                int64_t a = target_local_argmax[row_off + b];
                if (v > mx || (v == mx && a < arg)) { mx = v; arg = a; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
                int64_t oa = __shfl_xor_sync(0xFFFFFFFFu, arg, off);
                if (ov > mx || (ov == mx && oa < arg)) { mx = ov; arg = oa; }
            }
            if (lane == 0) { s_tmax[i] = mx; s_targ[i] = arg; }
        } else {
            float tmx = -INFINITY;
            for (int b = lane; b < num_vblocks; b += 32) tmx = fmaxf(tmx, target_local_max[row_off + b]);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmx = fmaxf(tmx, __shfl_xor_sync(0xFFFFFFFFu, tmx, off));
            float tsm = 0.0f;
            if (tmx > -INFINITY) {
                for (int b = lane; b < num_vblocks; b += 32) {
                    float lm = target_local_max[row_off + b];
                    if (lm > -INFINITY) tsm += target_local_sumexp[row_off + b] * expf(lm - tmx);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) tsm += __shfl_xor_sync(0xFFFFFFFFu, tsm, off);
            }
            float dmx = -INFINITY, dsm = 0.0f;
            if constexpr (HAS_DRAFT) {
                for (int b = lane; b < num_vblocks; b += 32) dmx = fmaxf(dmx, draft_local_max[row_off + b]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dmx = fmaxf(dmx, __shfl_xor_sync(0xFFFFFFFFu, dmx, off));
                if (dmx > -INFINITY) {
                    for (int b = lane; b < num_vblocks; b += 32) {
                        float lm = draft_local_max[row_off + b];
                        if (lm > -INFINITY) dsm += draft_local_sumexp[row_off + b] * expf(lm - dmx);
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) dsm += __shfl_xor_sync(0xFFFFFFFFu, dsm, off);
                }
            }
            if (lane == 0) {
                s_tmax[i] = tmx;
                s_tsum[i] = tsm;
                s_dmax[i] = dmx;
                s_dsum[i] = dsm;
                float tv = 0.0f, dv = 0.0f;
                int64_t ds = ld_idx(draft_sampled, logit_idx + 1, ds_i64);
                if (ds >= vocab_offset && ds < vocab_offset + vocab_local) {
                    int64_t lds = ds - vocab_offset;
                    tv = load_scalar_f32(target_logits, logit_idx * target_stride + lds);
                    if (t_inv != 1.0f) tv *= t_inv;
                    if constexpr (HAS_DRAFT) {
                        dv = load_scalar_f32(draft_logits, drow * draft_s0 + (int64_t)i * draft_s1 + draft_offset + lds) * inv_t;
                    }
                }
                s_tds[i] = tv;
                s_dds[i] = dv;
            }
        }
    }
    __syncthreads();

    // NVLink Exchange #1: `world` threads push to all `world` peers in parallel & await!
    const uint32_t par = epoch & 1u;
    const uint32_t tag = epoch + 1u;
    ShardedRSReqSlot* my_slot = &reinterpret_cast<ShardedRSMailbox*>(peers[rank])->slots[par][req_idx];
    if (tid < world) {
        const int p = tid;
        ShardedRSReqSlot* peer_slot = &reinterpret_cast<ShardedRSMailbox*>(peers[p])->slots[par][req_idx];
        if (temp == 0.0f) {
            for (int i = 0; i < num_draft; ++i) {
                peer_slot->t_max[rank][i] = s_tmax[i];
                peer_slot->t_argmax[rank][i] = s_targ[i];
            }
        } else {
            for (int i = 0; i < num_draft; ++i) {
                peer_slot->t_max[rank][i] = s_tmax[i];
                peer_slot->t_sum[rank][i] = s_tsum[i];
                peer_slot->d_max[rank][i] = s_dmax[i];
                peer_slot->d_sum[rank][i] = s_dsum[i];
                peer_slot->t_ds[rank][i] = s_tds[i];
                peer_slot->d_ds[rank][i] = s_dds[i];
            }
        }
        st_release_sys_u32(&peer_slot->flag1[rank], tag);
        wait_flag_sys_u32(&my_slot->flag1[p], tag);
    }
    __syncthreads();

    // Combine across all `world` ranks (1 thread per draft row in warp 0!)
    if (tid < num_draft) {
        const int i = tid;
        const int64_t logit_idx = start_idx + i;
        if (temp == 0.0f) {
            float mx = -INFINITY;
            int64_t arg = 0x7FFFFFFFll;
            for (int p = 0; p < world; ++p) {
                float v = ld_cg_f32(&my_slot->t_max[p][i]);
                int64_t a = ld_cg_i64(&my_slot->t_argmax[p][i]);
                if (v > mx || (v == mx && a < arg)) { mx = v; arg = a; }
            }
            target_global_argmax[logit_idx] = arg;
        } else {
            float tmx = -INFINITY;
            for (int p = 0; p < world; ++p) tmx = fmaxf(tmx, ld_cg_f32(&my_slot->t_max[p][i]));
            float tsm = 0.0f;
            if (tmx > -INFINITY) {
                for (int p = 0; p < world; ++p) {
                    float lm = ld_cg_f32(&my_slot->t_max[p][i]);
                    if (lm > -INFINITY) tsm += ld_cg_f32(&my_slot->t_sum[p][i]) * expf(lm - tmx);
                }
            }
            target_global_lse[logit_idx] = (tmx > -INFINITY) ? (tmx + logf(tsm)) : -INFINITY;

            if constexpr (HAS_DRAFT) {
                float dmx = -INFINITY;
                for (int p = 0; p < world; ++p) dmx = fmaxf(dmx, ld_cg_f32(&my_slot->d_max[p][i]));
                float dsm = 0.0f;
                if (dmx > -INFINITY) {
                    for (int p = 0; p < world; ++p) {
                        float lm = ld_cg_f32(&my_slot->d_max[p][i]);
                        if (lm > -INFINITY) dsm += ld_cg_f32(&my_slot->d_sum[p][i]) * expf(lm - dmx);
                    }
                }
                draft_global_lse[logit_idx] = (dmx > -INFINITY) ? (dmx + logf(dsm)) : -INFINITY;
            }
        }
    }
    __syncthreads();

    if constexpr (USE_BLOCK) {
        if (tid == 0 && temp != 0.0f) {
            float log_p = 0.0f;
            for (int i = 0; i < num_draft; ++i) {
                const int64_t logit_idx = start_idx + i;
                const int64_t ds = ld_idx(draft_sampled, logit_idx + 1, ds_i64);
                if (ds >= 0) {
                    int owner = static_cast<int>(ds / vocab_local);
                    float t_val = ld_cg_f32(&my_slot->t_ds[owner][i]);
                    float t_lp = t_val - target_global_lse[logit_idx];
                    float d_lp = 0.0f;
                    if constexpr (HAS_DRAFT) {
                        d_lp = ld_cg_f32(&my_slot->d_ds[owner][i]) - draft_global_lse[logit_idx];
                    }
                    log_p = fminf(log_p + (t_lp - d_lp), 0.0f);
                }
                cumulative_log_p[logit_idx] = log_p;
            }
        }
        __syncthreads();
    }
    if (tid == 0) pdl_launch_dependents();
}

// Sharded Kernel 4: Residual mass over rank's [0..vocab_local) shard (16 blocks instead of 64!)
template <typename TLogit, typename DLogit>
__global__ void __launch_bounds__(256, 4)
rs_sharded_local_residual_mass_kernel(
    float* __restrict__ local_residual_mass,
    const float* __restrict__ cumulative_log_p,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const float* __restrict__ target_global_lse,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1, int64_t draft_offset,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const float* __restrict__ draft_global_lse,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    int vocab_local, int num_logits, int num_vblocks,
    bool scale_target_temp
) {
    pdl_wait();
    const int64_t logit_idx = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;

    const int32_t draft_step = expanded_local_pos[logit_idx];
    if (draft_step == 0 || is_bonus_logit(expanded_local_pos, logit_idx, num_logits)) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }
    if (ld_idx(draft_sampled, logit_idx + 1, ds_i64) < 0) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, logit_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    if (temp == 0.0f) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }

    const float t_lse = target_global_lse[logit_idx];
    const float d_lse = draft_global_lse[logit_idx];
    const float p = expf(cumulative_log_p[logit_idx - 1]);
    const float inv_t = 1.0f / temp;
    const float t_inv = (scale_target_temp && temp != 1.0f) ? inv_t : 1.0f;
    const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
    const TLogit* t_row = target_logits + logit_idx * target_stride;
    const DLogit* d_row = draft_logits + drow * draft_s0 + (int64_t)draft_step * draft_s1 + draft_offset;

    const int v0 = blk * STATS_BLOCK_V + tid * 4;
    const int v1 = v0 + 1024;
    float tv[8], dv[8];
    if (v1 + 4 <= vocab_local) {
        load_vec4_f32(t_row, v0, &tv[0]);
        load_vec4_f32(t_row, v1, &tv[4]);
        load_vec4_f32(d_row, v0, &dv[0]);
        load_vec4_f32(d_row, v1, &dv[4]);
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tv[k] = (v0 + k < vocab_local) ? load_scalar_f32(t_row, v0 + k) : -INFINITY;
            dv[k] = (v0 + k < vocab_local) ? load_scalar_f32(d_row, v0 + k) : -INFINITY;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            tv[4 + k] = (v1 + k < vocab_local) ? load_scalar_f32(t_row, v1 + k) : -INFINITY;
            dv[4 + k] = (v1 + k < vocab_local) ? load_scalar_f32(d_row, v1 + k) : -INFINITY;
        }
    }

    float lpart = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (v0 + k < vocab_local) {
            float mb = expf(tv[k] * t_inv - t_lse);
            float ms = expf(dv[k] * inv_t - d_lse);
            lpart += fmaxf(p * mb - ms, 0.0f);
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (v1 + k < vocab_local) {
            float mb = expf(tv[4 + k] * t_inv - t_lse);
            float ms = expf(dv[4 + k] * inv_t - d_lse);
            lpart += fmaxf(p * mb - ms, 0.0f);
        }
    }
    __shared__ float s_f[8];
    float bpart = block_reduce_sum_256(lpart, s_f);
    if (tid == 0) local_residual_mass[logit_idx * num_vblocks + blk] = bpart;
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// Sharded Kernel 5: 1-warp rejection decision with NVLink Exchange #2 for residual mass!
template <bool HAS_DRAFT, bool USE_BLOCK>
__global__ void __launch_bounds__(32, 8)
rs_sharded_rejection_kernel(
    int64_t* __restrict__ sampled, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    float* __restrict__ target_rejected_lse,
    float* __restrict__ draft_rejected_lse,
    const int64_t* __restrict__ target_global_argmax,
    const float* __restrict__ target_global_lse,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const float* __restrict__ draft_global_lse,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping, bool idx_i64,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cumulative_log_p,
    const float* __restrict__ local_residual_mass,
    const int64_t* __restrict__ peers,
    int rank, int world, int vocab_local,
    int num_vblocks, uint32_t epoch
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const int64_t req_state_idx = ld_idx(idx_mapping, req_idx, idx_i64);
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int num_draft = static_cast<int>(end_idx - start_idx - 1);
    const int64_t seed = seed_ptr[req_state_idx];
    const float temp = temp_ptr[req_state_idx];
    const bool is_greedy = (temp == 0.0f);

    const uint32_t par = epoch & 1u;
    const uint32_t tag = epoch + 1u;
    ShardedRSReqSlot* my_slot = &reinterpret_cast<ShardedRSMailbox*>(peers[rank])->slots[par][req_idx];

    // If block + has_draft + non-greedy + num_draft > 1: reduce local residual mass & Exchange #2!
    __shared__ float s_rm_local[RS_MAX_DRAFT];
    __shared__ float s_rm_global[RS_MAX_DRAFT];
    if constexpr (USE_BLOCK && HAS_DRAFT) {
        if (!is_greedy && num_draft > 1) {
            for (int i = 0; i < num_draft - 1; ++i) {
                int64_t next_ds = ld_idx(draft_sampled, start_idx + i + 2, ds_i64);
                float rm = 0.0f;
                if (next_ds >= 0) {
                    for (int b = lane; b < num_vblocks; b += 32)
                        rm += local_residual_mass[(start_idx + i + 1) * num_vblocks + b];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        rm += __shfl_xor_sync(0xFFFFFFFFu, rm, off);
                }
                if (lane == 0) s_rm_local[i] = rm;
            }
            __syncwarp();
            if (lane < world) {
                const int p = lane;
                ShardedRSReqSlot* peer_slot = &reinterpret_cast<ShardedRSMailbox*>(peers[p])->slots[par][req_idx];
                for (int i = 0; i < num_draft - 1; ++i) peer_slot->rm_local[rank][i] = s_rm_local[i];
                st_release_sys_u32(&peer_slot->flag2[rank], tag);
                wait_flag_sys_u32(&my_slot->flag2[p], tag);
            }
            __syncwarp();
            if (lane < num_draft - 1) {
                float tot = 0.0f;
                for (int p = 0; p < world; ++p) tot += ld_cg_f32(&my_slot->rm_local[p][lane]);
                s_rm_global[lane] = tot;
            }
            __syncwarp();
        }
    }

    int accepted_length = 0;
    float target_lse = 0.0f;
    float draft_lse = 0.0f;
    bool verifying = true;

    for (int i = 0; i < num_draft; ++i) {
        const int64_t logit_idx = start_idx + i;
        int64_t ds_raw = ld_idx(draft_sampled, logit_idx + 1, ds_i64);
        bool is_valid_draft = (ds_raw >= 0);
        int64_t ds = is_valid_draft ? ds_raw : 0ll;
        if (!is_greedy) verifying = verifying && is_valid_draft;

        if (verifying) {
            int64_t pos = pos_ptr[logit_idx];
            int64_t step_seed = USE_BLOCK ? spec_step_seed(seed, i) : seed;
            float u = triton_philox_rand32(step_seed, pos, false);
            bool accepted = false;
            int64_t target_argmax = 0;

            if (is_greedy) {
                target_argmax = target_global_argmax[logit_idx];
                accepted = is_valid_draft && (target_argmax == ds);
            } else if constexpr (USE_BLOCK) {
                float prefix_joint_ratio = expf(cumulative_log_p[logit_idx]);
                int64_t next_ds = (i < num_draft - 1) ? ld_idx(draft_sampled, logit_idx + 2, ds_i64) : -1ll;
                float h;
                if (next_ds >= 0) {
                    float rm = 0.0f;
                    if constexpr (HAS_DRAFT) {
                        rm = s_rm_global[i];
                    } else {
                        int next_owner = static_cast<int>(next_ds / vocab_local);
                        float nlse = target_global_lse[logit_idx + 1];
                        float p_next = expf(ld_cg_f32(&my_slot->t_ds[next_owner][i + 1]) - nlse);
                        rm = prefix_joint_ratio * (1.0f - p_next) + fmaxf(prefix_joint_ratio * p_next - 1.0f, 0.0f);
                    }
                    float denom = rm + 1.0f - prefix_joint_ratio;
                    h = (denom > 0.0f) ? (rm / denom) : 1.0f;
                } else {
                    h = prefix_joint_ratio;
                }
                if (u <= h) accepted_length = i + 1;
                if (lane == 0) sampled[req_idx * sampled_stride + i] = ds;
            } else {
                int owner = static_cast<int>(ds / vocab_local);
                float tlse = target_global_lse[logit_idx];
                float t_lp = ld_cg_f32(&my_slot->t_ds[owner][i]) - tlse;
                float dlse = 0.0f, d_lp = 0.0f;
                if constexpr (HAS_DRAFT) {
                    dlse = draft_global_lse[logit_idx];
                    d_lp = ld_cg_f32(&my_slot->d_ds[owner][i]) - dlse;
                }
                target_lse = tlse;
                draft_lse = dlse;
                accepted = (t_lp > logf(u) + d_lp);
            }

            if (!USE_BLOCK || is_greedy) {
                verifying = accepted;
                if (accepted) accepted_length += 1;
                if (lane == 0) {
                    sampled[req_idx * sampled_stride + i] = (is_greedy && !accepted) ? target_argmax : ds;
                }
            }
        }
    }

    if (lane == 0) {
        num_sampled_out[req_idx] = accepted_length;
        if constexpr (USE_BLOCK) {
            if (!is_greedy && accepted_length < num_draft) {
                int64_t rej_idx = start_idx + accepted_length;
                target_lse = target_global_lse[rej_idx];
                if constexpr (HAS_DRAFT) draft_lse = draft_global_lse[rej_idx];
            }
        }
        target_rejected_lse[req_idx] = target_lse;
        draft_rejected_lse[req_idx] = draft_lse;
        pdl_launch_dependents();
    }
}

// Sharded Kernel 6: Resample over rank's [0..vocab_local) shard (64 blocks instead of 253!)
template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK>
__global__ void __launch_bounds__(128, 8)
rs_sharded_resample_kernel(
    int64_t* __restrict__ resampled_local_argmax,
    float* __restrict__ resampled_local_max,
    const TLogit* __restrict__ target_logits, int64_t target_stride,
    const float* __restrict__ target_rejected_lse,
    const DLogit* __restrict__ draft_logits, int64_t draft_s0, int64_t draft_s1, int64_t draft_offset,
    const void* __restrict__ draft_row_map, bool rm_i64,
    const float* __restrict__ draft_rejected_lse,
    const int32_t* __restrict__ rejected_step,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const void* __restrict__ draft_sampled, bool ds_i64,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cumulative_log_p,
    int vocab_local, int vocab_offset, int resample_num_blocks,
    bool scale_target_temp
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int blk = blockIdx.y;
    const int tid = threadIdx.x;

    const int resample_idx = rejected_step[req_idx];
    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int64_t resample_token_idx = start_idx + resample_idx;
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, resample_token_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const bool is_bonus = (resample_token_idx == end_idx - 1);

    if (temp == 0.0f && !is_bonus) {
        if (tid == 0) pdl_launch_dependents();
        return;
    }

    const float t_inv = (scale_target_temp && temp != 0.0f && temp != 1.0f) ? (1.0f / temp) : 1.0f;
    const int64_t rej_draft = is_bonus ? 0ll : ld_idx(draft_sampled, resample_token_idx + 1, ds_i64);
    const bool valid_rej_draft = (rej_draft >= 0);

    const int v0 = blk * RESAMPLE_BLOCK_V + tid * 4;
    const TLogit* t_row = target_logits + resample_token_idx * target_stride;
    float res[4];
    if (v0 + 4 <= vocab_local) {
        load_vec4_f32(t_row, v0, res);
    } else {
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            res[k] = (v0 + k < vocab_local) ? load_scalar_f32(t_row, v0 + k) : -INFINITY;
    }
    if (t_inv != 1.0f) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) if (v0 + k < vocab_local) res[k] *= t_inv;
    }

    if (!is_bonus && valid_rej_draft) {
        if constexpr (HAS_DRAFT) {
            const float inv_t = 1.0f / temp;
            const int64_t drow = get_draft_row(req_state_idx, draft_row_map, rm_i64);
            const DLogit* d_row = draft_logits + drow * draft_s0 + (int64_t)resample_idx * draft_s1 + draft_offset;
            float dv[4];
            if (v0 + 4 <= vocab_local) {
                load_vec4_f32(d_row, v0, dv);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    dv[k] = (v0 + k < vocab_local) ? load_scalar_f32(d_row, v0 + k) : -INFINITY;
            }
            const float tlse = target_rejected_lse[req_idx];
            const float dlse = draft_rejected_lse[req_idx];
            const float log_p_tau = (USE_BLOCK && resample_idx > 0) ? cumulative_log_p[resample_token_idx - 1] : 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (v0 + k < vocab_local) {
                    float tlp = res[k] - tlse + log_p_tau;
                    float dlp = dv[k] * inv_t - dlse;
                    float ratio = expf(dlp - tlp);
                    res[k] = (ratio < 1.0f) ? (tlp + log1p_neg_stable(ratio)) : -INFINITY;
                } else {
                    res[k] = -INFINITY;
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (static_cast<int64_t>(vocab_offset + v0 + k) == rej_draft) res[k] = -INFINITY;
            }
        }
    }

    if (temp != 0.0f) {
        const int64_t seed = seed_ptr[req_state_idx];
        const int64_t pos = pos_ptr[resample_token_idx];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (v0 + k < vocab_local) {
                res[k] += gumbel_noise_f32(seed, pos, static_cast<uint32_t>(vocab_offset + v0 + k));
            } else {
                res[k] = -INFINITY;
            }
        }
    }

    float lmax = -INFINITY;
    int64_t larg = static_cast<int64_t>(vocab_offset + blk * RESAMPLE_BLOCK_V);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (v0 + k < vocab_local && res[k] > lmax) {
            lmax = res[k];
            larg = static_cast<int64_t>(vocab_offset + v0 + k);
        }
    }

    __shared__ float s_f[4];
    __shared__ int64_t s_i[4];
    float bmax; int64_t barg;
    block_reduce_argmax_128(lmax, larg, s_f, s_i, bmax, barg);
    if (tid == 0) {
        resampled_local_max[req_idx * resample_num_blocks + blk] = bmax;
        resampled_local_argmax[req_idx * resample_num_blocks + blk] = barg;
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

// Sharded Kernel 7: 1-warp local argmax + NVLink Exchange #3 -> global resampled token!
__global__ void __launch_bounds__(32, 8)
rs_sharded_insert_resampled_kernel(
    int64_t* __restrict__ sampled, int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_ptr,
    const int64_t* __restrict__ resampled_local_argmax,
    const float* __restrict__ resampled_local_max,
    int resample_num_blocks,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ expanded_idx_mapping, bool idx_i64,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ peers,
    int rank, int world, uint32_t epoch
) {
    pdl_wait();
    const int req_idx = blockIdx.x;
    const int lane = threadIdx.x;

    int num_sampled = (lane == 0) ? num_sampled_ptr[req_idx] : 0;
    num_sampled = __shfl_sync(0xFFFFFFFFu, num_sampled, 0);
    if (lane == 0) num_sampled_ptr[req_idx] = num_sampled + 1;

    const int64_t start_idx = cu_num_logits[req_idx];
    const int64_t end_idx = cu_num_logits[req_idx + 1];
    const int64_t resample_token_idx = start_idx + num_sampled;
    const int64_t req_state_idx = ld_idx(expanded_idx_mapping, resample_token_idx, idx_i64);
    const float temp = temp_ptr[req_state_idx];
    const bool is_bonus = (resample_token_idx == end_idx - 1);

    if (temp == 0.0f && !is_bonus) return;

    float mx = -INFINITY;
    int best_blk = 0;
    for (int b = lane; b < resample_num_blocks; b += 32) {
        float v = resampled_local_max[req_idx * resample_num_blocks + b];
        if (v != v) v = -INFINITY;
        if (v > mx || (v == mx && b < best_blk)) { mx = v; best_blk = b; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, mx, off);
        int ob = __shfl_xor_sync(0xFFFFFFFFu, best_blk, off);
        if (ov > mx || (ov == mx && ob < best_blk)) { mx = ov; best_blk = ob; }
    }
    int64_t local_tok = resampled_local_argmax[req_idx * resample_num_blocks + best_blk];

    // NVLink Exchange #3: 16 bytes per rank!
    const uint32_t par = epoch & 1u;
    const uint32_t tag = epoch + 1u;
    ShardedRSReqSlot* my_slot = &reinterpret_cast<ShardedRSMailbox*>(peers[rank])->slots[par][req_idx];
    if (lane < world) {
        const int p = lane;
        ShardedRSReqSlot* peer_slot = &reinterpret_cast<ShardedRSMailbox*>(peers[p])->slots[par][req_idx];
        peer_slot->res_val[rank] = mx;
        peer_slot->res_tok[rank] = local_tok;
        st_release_sys_u32(&peer_slot->flag3[rank], tag);
        wait_flag_sys_u32(&my_slot->flag3[p], tag);
    }
    __syncwarp();
    if (lane == 0) {
        float gmx = -INFINITY;
        int64_t gtok = 0x7FFFFFFFll;
        for (int p = 0; p < world; ++p) {
            float v = ld_cg_f32(&my_slot->res_val[p]);
            int64_t t = ld_cg_i64(&my_slot->res_tok[p]);
            if (v > gmx || (v == gmx && t < gtok)) { gmx = v; gtok = t; }
        }
        sampled[req_idx * sampled_stride + num_sampled] = gtok;
    }
}

template <typename TLogit, typename DLogit, bool HAS_DRAFT, bool USE_BLOCK>
static void dispatch_sharded_rs(
    torch::Tensor target_logits,
    c10::optional<torch::Tensor> draft_logits,
    c10::optional<torch::Tensor> draft_row_map,
    torch::Tensor draft_sampled,
    torch::Tensor cu_num_logits,
    torch::Tensor pos,
    torch::Tensor idx_mapping,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor expanded_local_pos,
    torch::Tensor temperature,
    torch::Tensor seed,
    torch::Tensor sampled,
    torch::Tensor num_sampled,
    torch::Tensor scratch_i64,
    torch::Tensor scratch_f32,
    torch::Tensor peers,
    int rank, int world, int vocab_local, int vocab_offset,
    int num_reqs, int num_logits,
    bool scale_target_temp, uint32_t epoch,
    cudaStream_t stream
) {
    const int num_vblocks = (vocab_local + STATS_BLOCK_V - 1) / STATS_BLOCK_V;
    const int resample_blocks = (vocab_local + RESAMPLE_BLOCK_V - 1) / RESAMPLE_BLOCK_V;

    auto* t_ptr = (const TLogit*)target_logits.data_ptr();
    int64_t t_stride = target_logits.stride(0);
    const DLogit* d_ptr = HAS_DRAFT ? (const DLogit*)draft_logits->data_ptr() : nullptr;
    int64_t d_s0 = HAS_DRAFT ? draft_logits->stride(0) : 0;
    int64_t d_s1 = HAS_DRAFT ? draft_logits->stride(1) : 0;
    int64_t d_off = (HAS_DRAFT && draft_logits->size(-1) >= vocab_offset + vocab_local) ? vocab_offset : 0;
    const void* drm_ptr = draft_row_map.has_value() ? draft_row_map->data_ptr() : nullptr;
    const bool rm_i64 = draft_row_map.has_value() && draft_row_map->scalar_type() == torch::kInt64;

    const void* ds_ptr = draft_sampled.data_ptr();
    const bool ds_i64 = (draft_sampled.scalar_type() == torch::kInt64);
    auto* cu_ptr = (const int32_t*)cu_num_logits.data_ptr();
    auto* pos_ptr = (const int64_t*)pos.data_ptr();
    const void* idx_ptr = idx_mapping.data_ptr();
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    const void* eidx_ptr = expanded_idx_mapping.data_ptr();
    const bool eidx_i64 = (expanded_idx_mapping.scalar_type() == torch::kInt64);
    auto* elpos_ptr = (const int32_t*)expanded_local_pos.data_ptr();
    auto* temp_ptr = (const float*)temperature.data_ptr();
    auto* seed_ptr = (const int64_t*)seed.data_ptr();
    auto* samp_ptr = (int64_t*)sampled.data_ptr();
    auto* nsamp_ptr = (int32_t*)num_sampled.data_ptr();
    auto* peers_ptr = (const int64_t*)peers.data_ptr();

    int64_t* ip = (int64_t*)scratch_i64.data_ptr();
    int64_t* t_larg = ip; ip += (int64_t)num_logits * num_vblocks;
    int64_t* t_garg = ip; ip += num_logits;
    int64_t* r_larg = ip;

    float* fp = (float*)scratch_f32.data_ptr();
    float* t_lmax = fp; fp += (int64_t)num_logits * num_vblocks;
    float* t_lsum = fp; fp += (int64_t)num_logits * num_vblocks;
    float* d_lmax = fp; fp += (int64_t)num_logits * num_vblocks;
    float* d_lsum = fp; fp += (int64_t)num_logits * num_vblocks;
    float* t_glse = fp; fp += num_logits;
    float* d_glse = fp; fp += num_logits;
    float* cum_lp = fp; fp += num_logits;
    float* lrm    = fp; fp += (int64_t)num_logits * num_vblocks;
    float* t_rlse = fp; fp += num_reqs;
    float* d_rlse = fp; fp += num_reqs;
    float* r_lmax = fp;

    rs_sharded_local_stats_kernel<TLogit, DLogit, HAS_DRAFT><<<dim3(num_logits, num_vblocks), dim3(256), 0, stream>>>(
        t_larg, t_lmax, t_lsum, d_lmax, d_lsum,
        t_ptr, t_stride, d_ptr, d_s0, d_s1, d_off, drm_ptr, rm_i64,
        eidx_ptr, eidx_i64, elpos_ptr, temp_ptr, vocab_local, vocab_offset, num_logits, num_vblocks, scale_target_temp
    );

    launch_pdl(
        rs_sharded_reduce_lse_cum_log_p_kernel<TLogit, DLogit, HAS_DRAFT, USE_BLOCK>,
        dim3(num_reqs), dim3(256), stream,
        t_garg, t_glse, d_glse, cum_lp,
        t_larg, t_lmax, t_lsum, d_lmax, d_lsum,
        t_ptr, t_stride, ds_ptr, ds_i64, d_ptr, d_s0, d_s1, d_off, drm_ptr, rm_i64,
        cu_ptr, idx_ptr, idx_i64, temp_ptr, peers_ptr, rank, world, vocab_local, vocab_offset,
        num_vblocks, scale_target_temp, epoch
    );

    if constexpr (USE_BLOCK && HAS_DRAFT) {
        launch_pdl(
            rs_sharded_local_residual_mass_kernel<TLogit, DLogit>,
            dim3(num_logits, num_vblocks), dim3(256), stream,
            lrm, cum_lp, t_ptr, t_stride, t_glse,
            d_ptr, d_s0, d_s1, d_off, drm_ptr, rm_i64, d_glse,
            ds_ptr, ds_i64, eidx_ptr, eidx_i64, elpos_ptr, temp_ptr,
            vocab_local, num_logits, num_vblocks, scale_target_temp
        );
    }

    launch_pdl(
        rs_sharded_rejection_kernel<HAS_DRAFT, USE_BLOCK>,
        dim3(num_reqs), dim3(32), stream,
        samp_ptr, sampled.stride(0), nsamp_ptr, t_rlse, d_rlse,
        t_garg, t_glse, ds_ptr, ds_i64, d_glse,
        cu_ptr, idx_ptr, idx_i64, temp_ptr, seed_ptr, pos_ptr, cum_lp, lrm,
        peers_ptr, rank, world, vocab_local, num_vblocks, epoch
    );

    launch_pdl(
        rs_sharded_resample_kernel<TLogit, DLogit, HAS_DRAFT, USE_BLOCK>,
        dim3(num_reqs, resample_blocks), dim3(128), stream,
        r_larg, r_lmax, t_ptr, t_stride, t_rlse,
        d_ptr, d_s0, d_s1, d_off, drm_ptr, rm_i64, d_rlse,
        nsamp_ptr, cu_ptr, eidx_ptr, eidx_i64, ds_ptr, ds_i64, temp_ptr, seed_ptr, pos_ptr, cum_lp,
        vocab_local, vocab_offset, resample_blocks, scale_target_temp
    );

    launch_pdl(
        rs_sharded_insert_resampled_kernel,
        dim3(num_reqs), dim3(32), stream,
        samp_ptr, sampled.stride(0), nsamp_ptr, r_larg, r_lmax, resample_blocks,
        cu_ptr, eidx_ptr, eidx_i64, temp_ptr, peers_ptr, rank, world, epoch
    );
}

std::tuple<torch::Tensor, torch::Tensor> hopper_sharded_rejection_sample(
    torch::Tensor target_logits,
    c10::optional<torch::Tensor> draft_logits,
    c10::optional<torch::Tensor> draft_row_map,
    torch::Tensor draft_sampled,
    torch::Tensor cu_num_logits,
    torch::Tensor pos,
    torch::Tensor idx_mapping,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor expanded_local_pos,
    torch::Tensor temperature,
    torch::Tensor seed,
    torch::Tensor scratch_i64,
    torch::Tensor scratch_f32,
    torch::Tensor peers,
    int rank, int world,
    int num_spec_steps,
    int vocab_local, int vocab_offset,
    bool use_block_verification,
    bool scale_target_temp,
    int64_t epoch,
    int64_t stream_ptr
) {
    const int num_reqs = cu_num_logits.size(0) - 1;
    const int num_logits = target_logits.size(0);
    auto sampled = torch::empty({num_reqs, num_spec_steps + 1}, draft_sampled.options().dtype(torch::kInt64));
    auto num_sampled = torch::empty({num_reqs}, draft_sampled.options().dtype(torch::kInt32));
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    const bool has_draft = draft_logits.has_value();
    const bool t_f32 = (target_logits.scalar_type() == torch::kFloat32);
    const bool d_f32 = has_draft ? (draft_logits->scalar_type() == torch::kFloat32) : true;
    const uint32_t ep = static_cast<uint32_t>(epoch);

    #define CALL_S(TL, DL, HD, UB) dispatch_sharded_rs<TL, DL, HD, UB>( \
        target_logits, draft_logits, draft_row_map, draft_sampled, cu_num_logits, pos, \
        idx_mapping, expanded_idx_mapping, expanded_local_pos, temperature, seed, \
        sampled, num_sampled, scratch_i64, scratch_f32, peers, rank, world, vocab_local, vocab_offset, \
        num_reqs, num_logits, scale_target_temp, ep, stream)

    if (t_f32) {
        if (has_draft) {
            if (d_f32) {
                if (use_block_verification) CALL_S(float, float, true, true);
                else CALL_S(float, float, true, false);
            } else {
                if (use_block_verification) CALL_S(float, uint16_t, true, true);
                else CALL_S(float, uint16_t, true, false);
            }
        } else {
            if (use_block_verification) CALL_S(float, float, false, true);
            else CALL_S(float, float, false, false);
        }
    } else {
        if (has_draft) {
            if (d_f32) {
                if (use_block_verification) CALL_S(uint16_t, float, true, true);
                else CALL_S(uint16_t, float, true, false);
            } else {
                if (use_block_verification) CALL_S(uint16_t, uint16_t, true, true);
                else CALL_S(uint16_t, uint16_t, true, false);
            }
        } else {
            if (use_block_verification) CALL_S(uint16_t, uint16_t, false, true);
            else CALL_S(uint16_t, uint16_t, false, false);
        }
    }
    #undef CALL_S
    return {sampled, num_sampled};
}

// ---------------------------------------------------------------------------
// Weapon 3b: Fused prepare_decode_batch_meta (replaces 3 eager Triton launches:
//   _expand_idx_mapping + _prepare_pos_seq_lens + _combine_sampled_and_draft_tokens!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 4)
prepare_decode_batch_meta_kernel(
    int32_t* __restrict__ input_ids,
    int64_t* __restrict__ pos,
    int32_t* __restrict__ seq_lens,
    void* __restrict__ expanded_idx_mapping, bool idx_i64,
    int32_t* __restrict__ expanded_local_pos,
    int64_t* __restrict__ logits_indices,
    const void* __restrict__ idx_mapping,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ cu_num_logits,
    const int32_t* __restrict__ num_computed_tokens,
    const int32_t* __restrict__ prefill_len_ptr,
    const void* __restrict__ last_sampled_tokens, bool ls_i64,
    const void* __restrict__ draft_tokens, int64_t dt_stride, bool dt_i64,
    int num_reqs, int max_num_reqs, int num_new_sampled, bool do_expand
) {
    const int req_id = blockIdx.x;
    const int tid = threadIdx.x;
    if (req_id == num_reqs) {
        for (int i = num_reqs + tid; i < max_num_reqs; i += blockDim.x) {
            seq_lens[i] = 0;
        }
        __syncthreads();
        if (tid == 0) pdl_launch_dependents();
        return;
    }
    const int64_t req_state_idx = ld_idx(idx_mapping, req_id, idx_i64);
    const int q_start = query_start_loc[req_id];
    const int q_end = query_start_loc[req_id + 1];
    const int q_len = q_end - q_start;
    const int num_comp = num_computed_tokens[req_state_idx];
    const int seq_len = num_comp + q_len;
    if (tid == 0) seq_lens[req_id] = seq_len;

    for (int k = tid; k < q_len; k += blockDim.x) {
        pos[q_start + k] = static_cast<int64_t>(num_comp + k);
    }

    const int cu_start = cu_num_logits[req_id];
    const int cu_end = cu_num_logits[req_id + 1];
    const int num_logits = cu_end - cu_start;
    const int num_draft = num_logits - num_new_sampled;
    const int logits_start = q_end - num_logits;

    for (int k = tid; k < num_logits; k += blockDim.x) {
        logits_indices[cu_start + k] = static_cast<int64_t>(logits_start + k);
        if (do_expand) {
            if (idx_i64) reinterpret_cast<int64_t*>(expanded_idx_mapping)[cu_start + k] = req_state_idx;
            else reinterpret_cast<int32_t*>(expanded_idx_mapping)[cu_start + k] = static_cast<int32_t>(req_state_idx);
            expanded_local_pos[cu_start + k] = k;
        }
    }

    const int prefill_len = prefill_len_ptr[req_state_idx];
    if (seq_len > prefill_len) {
        const int first_logit_seq_pos = seq_len - num_logits;
        if (tid == 0 && num_new_sampled > 0 && first_logit_seq_pos >= prefill_len) {
            input_ids[logits_start] = static_cast<int32_t>(ld_idx(last_sampled_tokens, req_state_idx, ls_i64));
        }
        if (num_draft > 0) {
            for (int k = tid; k < num_draft; k += blockDim.x) {
                int64_t tok = ld_idx(draft_tokens, req_state_idx * dt_stride + k, dt_i64);
                input_ids[q_end - num_draft + k] = static_cast<int32_t>(tok);
            }
        }
    }
    __syncthreads();
    if (tid == 0) pdl_launch_dependents();
}

torch::Tensor hopper_prepare_decode_batch_meta_inplace(
    torch::Tensor input_ids,
    torch::Tensor pos,
    torch::Tensor seq_lens,
    torch::Tensor idx_mapping,
    torch::Tensor query_start_loc,
    torch::Tensor cu_num_logits,
    torch::Tensor num_computed_tokens,
    torch::Tensor prefill_len,
    torch::Tensor last_sampled_tokens,
    torch::Tensor draft_tokens,
    c10::optional<torch::Tensor> expanded_idx_mapping_out,
    c10::optional<torch::Tensor> expanded_local_pos_out,
    int total_num_logits,
    int num_new_sampled,
    int64_t stream_ptr
) {
    const int num_reqs = idx_mapping.size(0);
    const int max_num_reqs = seq_lens.size(0);
    auto logits_indices = torch::empty({total_num_logits}, input_ids.options().dtype(torch::kInt64));
    const bool do_expand = expanded_idx_mapping_out.has_value() && expanded_local_pos_out.has_value();
    void* eidx_ptr = do_expand ? expanded_idx_mapping_out->data_ptr() : nullptr;
    int32_t* elpos_ptr = do_expand ? (int32_t*)expanded_local_pos_out->data_ptr() : nullptr;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    const bool ls_i64 = (last_sampled_tokens.scalar_type() == torch::kInt64);
    const bool dt_i64 = (draft_tokens.scalar_type() == torch::kInt64);
    prepare_decode_batch_meta_kernel<<<dim3(num_reqs + 1), dim3(128), 0, stream>>>(
        (int32_t*)input_ids.data_ptr(),
        (int64_t*)pos.data_ptr(),
        (int32_t*)seq_lens.data_ptr(),
        eidx_ptr, idx_i64,
        elpos_ptr,
        (int64_t*)logits_indices.data_ptr(),
        idx_mapping.data_ptr(),
        (const int32_t*)query_start_loc.data_ptr(),
        (const int32_t*)cu_num_logits.data_ptr(),
        (const int32_t*)num_computed_tokens.data_ptr(),
        (const int32_t*)prefill_len.data_ptr(),
        last_sampled_tokens.data_ptr(), ls_i64,
        draft_tokens.data_ptr(), draft_tokens.stride(0), dt_i64,
        num_reqs, max_num_reqs, num_new_sampled, do_expand
    );
    return logits_indices;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> hopper_prepare_decode_batch_meta(
    torch::Tensor input_ids,
    torch::Tensor pos,
    torch::Tensor seq_lens,
    torch::Tensor idx_mapping,
    torch::Tensor query_start_loc,
    torch::Tensor cu_num_logits,
    torch::Tensor num_computed_tokens,
    torch::Tensor prefill_len,
    torch::Tensor last_sampled_tokens,
    torch::Tensor draft_tokens,
    int total_num_logits,
    int num_new_sampled,
    bool do_expand,
    int64_t stream_ptr
) {
    const int num_reqs = idx_mapping.size(0);
    torch::Tensor expanded_idx_mapping = do_expand ? idx_mapping.new_empty({total_num_logits}) : idx_mapping;
    torch::Tensor expanded_local_pos = do_expand
        ? torch::empty({total_num_logits}, input_ids.options().dtype(torch::kInt32))
        : torch::zeros({num_reqs}, input_ids.options().dtype(torch::kInt32));
    auto logits_indices = hopper_prepare_decode_batch_meta_inplace(
        input_ids, pos, seq_lens, idx_mapping, query_start_loc, cu_num_logits,
        num_computed_tokens, prefill_len, last_sampled_tokens, draft_tokens,
        do_expand ? c10::optional<torch::Tensor>(expanded_idx_mapping) : c10::nullopt,
        do_expand ? c10::optional<torch::Tensor>(expanded_local_pos) : c10::nullopt,
        total_num_logits, num_new_sampled, stream_ptr
    );
    return {expanded_idx_mapping, expanded_local_pos, logits_indices};
}

// ---------------------------------------------------------------------------
// Weapon 3b-2: Fused gather_bt_and_slots (replaces _gather_block_tables +
//   _compute_slot_mappings in GPUModelRunner.prepare_attn, with PDL overlap!)
//   Exact match for cp_size == 1.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512, 2)
gather_bt_and_slots_kernel(
    const void* __restrict__ idx_mapping, bool idx_i64,
    const uint64_t* __restrict__ src_bt_ptrs,
    const uint64_t* __restrict__ dst_bt_ptrs,
    const int64_t* __restrict__ bt_strides,
    const int32_t* __restrict__ num_blocks_ptr, int64_t num_blocks_stride,
    const int32_t* __restrict__ num_computed_tokens_ptr,
    const int32_t* __restrict__ sliding_window_reach_ptr,
    const int32_t* __restrict__ block_sizes_ptr,
    const bool* __restrict__ slot_mapping_enabled_ptr,
    const int32_t* __restrict__ query_start_loc,
    const int64_t* __restrict__ pos,
    int64_t* __restrict__ slot_mappings_ptr, int64_t slot_mappings_stride,
    int num_reqs, int num_rows, int max_num_tokens,
    int64_t pad_id, bool mask_sliding_window
) {
    const int group_id = blockIdx.x;
    const int batch_idx = blockIdx.y;
    const int tid = threadIdx.x;

    const int64_t stride = bt_strides[group_id];
    const int32_t* src_bt = reinterpret_cast<const int32_t*>(src_bt_ptrs[group_id]);
    int32_t* dst_bt = reinterpret_cast<int32_t*>(dst_bt_ptrs[group_id]);
    const int32_t block_size = block_sizes_ptr[group_id];

    // Part A: gather_block_tables (independent of pos -> runs BEFORE pdl_wait!)
    if (batch_idx < num_rows) {
        int32_t* dst_row = dst_bt + static_cast<int64_t>(batch_idx) * stride;
        if (batch_idx >= num_reqs) {
            for (int64_t i = tid; i < stride; i += 512) {
                dst_row[i] = 0;
            }
        } else {
            const int64_t req_idx = ld_idx(idx_mapping, batch_idx, idx_i64);
            const int32_t num_blocks = num_blocks_ptr[static_cast<int64_t>(group_id) * num_blocks_stride + req_idx];
            const int32_t* src_row = src_bt + req_idx * stride;
            int32_t num_null = 0;
            if (mask_sliding_window) {
                const int32_t reach = sliding_window_reach_ptr[group_id];
                if (reach > 0) {
                    const int32_t first_pos = num_computed_tokens_ptr[req_idx];
                    const int32_t diff = first_pos - reach;
                    num_null = (diff > 0) ? (diff / block_size) : 0;
                }
            }
            for (int32_t i = tid; i < num_blocks; i += 512) {
                dst_row[i] = (i >= num_null) ? src_row[i] : 0;
            }
        }
    }

    // Wait for preceding prepare_decode_batch_meta to finish writing `pos`!
    pdl_wait();

    // Part B: compute_slot_mappings (cp_size == 1)
    if (batch_idx <= num_reqs) {
        int64_t* slot_row = slot_mappings_ptr + static_cast<int64_t>(group_id) * slot_mappings_stride;
        if (batch_idx == num_reqs) {
            const int actual_num_tokens = query_start_loc[num_reqs];
            for (int i = actual_num_tokens + tid; i < max_num_tokens; i += 512) {
                slot_row[i] = pad_id;
            }
        } else {
            const int64_t req_state_idx = ld_idx(idx_mapping, batch_idx, idx_i64);
            const bool is_real_req = (req_state_idx >= 0);
            const bool enabled = slot_mapping_enabled_ptr[group_id];
            const int64_t kv_bsz = static_cast<int64_t>(block_size);
            const int start_idx = query_start_loc[batch_idx];
            const int end_idx = query_start_loc[batch_idx + 1];
            const int32_t* src_row = is_real_req ? (src_bt + req_state_idx * stride) : nullptr;
            for (int offset = start_idx + tid; offset < end_idx; offset += 512) {
                int64_t slot_id = pad_id;
                if (enabled && is_real_req) {
                    const int64_t p = pos[offset];
                    const int64_t bidx = p / kv_bsz;
                    const int64_t boff = p % kv_bsz;
                    const int64_t bnum = static_cast<int64_t>(src_row[bidx]);
                    slot_id = bnum * kv_bsz + boff;
                }
                slot_row[offset] = slot_id;
            }
        }
    }
}

void hopper_gather_bt_and_slots(
    torch::Tensor idx_mapping,
    torch::Tensor src_bt_ptrs,
    torch::Tensor dst_bt_ptrs,
    torch::Tensor bt_strides,
    torch::Tensor num_blocks,
    torch::Tensor num_computed_tokens,
    torch::Tensor sliding_window_reach,
    torch::Tensor block_sizes,
    torch::Tensor slot_mapping_enabled,
    torch::Tensor query_start_loc,
    torch::Tensor pos,
    torch::Tensor slot_mappings,
    int num_groups,
    int num_reqs,
    int num_rows,
    int64_t pad_id,
    bool mask_sliding_window,
    int64_t stream_ptr
) {
    if (num_groups == 0) return;
    const int grid_y = (num_rows > num_reqs + 1) ? num_rows : (num_reqs + 1);
    const int max_num_tokens = slot_mappings.size(1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    launch_pdl(
        gather_bt_and_slots_kernel,
        dim3(num_groups, grid_y), dim3(512), stream,
        idx_mapping.data_ptr(), idx_i64,
        (const uint64_t*)src_bt_ptrs.data_ptr(),
        (const uint64_t*)dst_bt_ptrs.data_ptr(),
        (const int64_t*)bt_strides.data_ptr(),
        (const int32_t*)num_blocks.data_ptr(), num_blocks.stride(0),
        (const int32_t*)num_computed_tokens.data_ptr(),
        (const int32_t*)sliding_window_reach.data_ptr(),
        (const int32_t*)block_sizes.data_ptr(),
        (const bool*)slot_mapping_enabled.data_ptr(),
        (const int32_t*)query_start_loc.data_ptr(),
        (const int64_t*)pos.data_ptr(),
        (int64_t*)slot_mappings.data_ptr(), slot_mappings.stride(0),
        num_reqs, num_rows, max_num_tokens, pad_id, mask_sliding_window
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rejection_sample", &hopper_rejection_sample);
    m.def("sharded_rejection_sample", &hopper_sharded_rejection_sample);
    m.def("apply_temperature", &hopper_apply_temperature);
    m.def("num_drafted_and_verified", &hopper_num_drafted_and_verified);
    m.def("prepare_dflash_inputs_3grp", &hopper_prepare_dflash_inputs_3grp);
    m.def("prepare_decode_batch_meta", &hopper_prepare_decode_batch_meta);
    m.def("prepare_decode_batch_meta_inplace", &hopper_prepare_decode_batch_meta_inplace);
    m.def("gather_bt_and_slots", &hopper_gather_bt_and_slots);
}

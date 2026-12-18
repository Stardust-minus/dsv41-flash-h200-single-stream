#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// High-Occupancy SM90a SparseMLA Split-K Merge V2 + Inverse RoPE + PDL:
//   - grid = (rows, heads, 4) -> 384 CTAs for M=6, H=16 (3 CTAs/SM)
//   - block = (32, 4, 1) -> 4 warps/CTA (12 warps/SM, saturates all 4 schedulers!)
//   - Warp wy in 0..3 handles splits s = wy, wy+4, ... (only 4 splits/warp for S=16!)
//   - All 4 splits issued with 2-way/4-way memory-level parallelism (float4 coalesced)
//   - Tiny 2 KB smem reduction across 4 warps -> warp 0 finishes RoPE + BF16 store + PDL

__device__ __forceinline__ float4 ld_part_v4(const float* ptr) {
    float4 v;
    asm volatile(
        "ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr)
    );
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    return __bfloat162float(b);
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

template <bool INVERSE_ROPE, int WARPS_S, bool WAIT_PDL>
__global__ void __launch_bounds__(32 * WARPS_S, 4)
hopper_sparse_mla_merge_v2_kernel(
    const float* part,                    // [rows * splits * heads, 512]
    const float* stats,                   // [rows * splits * heads, 2]
    const float* __restrict__ sink,       // [heads]
    const int64_t* __restrict__ positions,// [rows]
    const float* __restrict__ cos_sin,    // [max_pos, cos_sin_stride]
    uint16_t* __restrict__ out,           // [rows, out_row_stride] bf16
    int heads,
    int splits,
    int out_row_stride,
    int cos_sin_stride
) {
    constexpr int DIM = 512;
    constexpr int ROPE_START = 448;
    constexpr float LOG2E = 1.4426950408889634f;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wy = tid >> 5; // 0 .. WARPS_S - 1
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int chunk = blockIdx.z; // 0 .. 3 (128 dims each)
    const int dim = chunk * 128 + lane * 4;

    if constexpr (WAIT_PDL) {
        pdl_wait();
    }

    const int64_t first = ((int64_t)row * splits) * heads + head;
    const int64_t stats_stride = (int64_t)heads * 2;
    const int64_t part_stride = (int64_t)heads * DIM;
    const float* stats_base = stats + first * 2;
    const float* part_base = part + first * DIM + dim;

    __shared__ float s_w[64];
    __shared__ float s_top;
    __shared__ float s_denom;
    __shared__ float4 s_acc[WARPS_S][32];

    // Warp 0 computes top, per-split weights (for splits <= 64), and denom
    if (splits <= 32) {
        if (wy == 0) {
            float st_max = -INFINITY;
            float st_sum = 0.0f;
            if (lane < splits) {
                float2 st = *reinterpret_cast<const float2*>(stats_base + (int64_t)lane * stats_stride);
                st_max = st.x;
                st_sum = st.y;
            }
            float top = st_max;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
            }
            float w = (top != -INFINITY && lane < splits) ? exp2f(st_max - top) : 0.0f;
            if (lane < splits) s_w[lane] = w;
            float denom = st_sum * w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
            }
            if (lane == 0) {
                s_top = top;
                s_denom = (top != -INFINITY) ? (denom + exp2f(sink[head] * LOG2E - top)) : 0.0f;
            }
        }
        __syncthreads();

        float top = s_top;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (top != -INFINITY) {
            // Issue loads across splits owned by this warp with 2-way pipelining
            int s = wy;
            if (s < splits) {
                float w0 = s_w[s];
                float4 p0 = ld_part_v4(part_base + (int64_t)s * part_stride);
                for (; s + WARPS_S < splits; s += WARPS_S) {
                    int sn = s + WARPS_S;
                    float w1 = s_w[sn];
                    float4 p1 = ld_part_v4(part_base + (int64_t)sn * part_stride);
                    acc.x = fmaf(p0.x, w0, acc.x);
                    acc.y = fmaf(p0.y, w0, acc.y);
                    acc.z = fmaf(p0.z, w0, acc.z);
                    acc.w = fmaf(p0.w, w0, acc.w);
                    p0 = p1;
                    w0 = w1;
                }
                acc.x = fmaf(p0.x, w0, acc.x);
                acc.y = fmaf(p0.y, w0, acc.y);
                acc.z = fmaf(p0.z, w0, acc.z);
                acc.w = fmaf(p0.w, w0, acc.w);
            }
        }
        s_acc[wy][lane] = acc;
        __syncthreads();
    } else {
        // General splits > 32: warp 0 computes top & denom; all warps load their splits
        if (wy == 0) {
            float local_max = -INFINITY;
            for (int s = lane; s < splits; s += 32) {
                local_max = fmaxf(local_max, stats_base[(int64_t)s * stats_stride]);
            }
            float top = local_max;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, off));
            }
            float local_denom = 0.0f;
            if (top != -INFINITY) {
                for (int s = lane; s < splits; s += 32) {
                    float2 st = *reinterpret_cast<const float2*>(stats_base + (int64_t)s * stats_stride);
                    float w = exp2f(st.x - top);
                    if (s < 64) s_w[s] = w;
                    local_denom = fmaf(st.y, w, local_denom);
                }
            }
            float denom = local_denom;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                denom += __shfl_xor_sync(0xFFFFFFFFu, denom, off);
            }
            if (lane == 0) {
                s_top = top;
                s_denom = (top != -INFINITY) ? (denom + exp2f(sink[head] * LOG2E - top)) : 0.0f;
            }
        }
        __syncthreads();

        float top = s_top;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (top != -INFINITY) {
            for (int s = wy; s < splits; s += WARPS_S) {
                float ws = (s < 64) ? s_w[s] : exp2f(stats_base[(int64_t)s * stats_stride] - top);
                float4 pv = ld_part_v4(part_base + (int64_t)s * part_stride);
                acc.x = fmaf(pv.x, ws, acc.x);
                acc.y = fmaf(pv.y, ws, acc.y);
                acc.z = fmaf(pv.z, ws, acc.z);
                acc.w = fmaf(pv.w, ws, acc.w);
            }
        }
        s_acc[wy][lane] = acc;
        __syncthreads();
    }

    if (tid == 0) pdl_launch_dependents();
    if (wy == 0) {
        float4 tot = s_acc[0][lane];
        #pragma unroll
        for (int w = 1; w < WARPS_S; ++w) {
            float4 v = s_acc[w][lane];
            tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
        }
        float top = s_top;
        float denom = s_denom;
        float e0 = 0.0f, o0 = 0.0f, e1 = 0.0f, o1 = 0.0f;
        if (top != -INFINITY) {
            e0 = round_bf16_f32(__fdiv_rn(tot.x, denom));
            o0 = round_bf16_f32(__fdiv_rn(tot.y, denom));
            e1 = round_bf16_f32(__fdiv_rn(tot.z, denom));
            o1 = round_bf16_f32(__fdiv_rn(tot.w, denom));
        }
        if constexpr (INVERSE_ROPE) {
            if (dim >= ROPE_START) {
                int64_t pos = positions[row];
                const float* cs = cos_sin + pos * (int64_t)cos_sin_stride;
                int pair0 = (dim - ROPE_START) >> 1;
                float c0 = cs[pair0];
                float s0 = cs[32 + pair0];
                float c1 = cs[pair0 + 1];
                float s1 = cs[32 + pair0 + 1];
                float re0 = e0 * c0 + o0 * s0;
                o0 = o0 * c0 - e0 * s0;
                e0 = re0;
                float re1 = e1 * c1 + o1 * s1;
                o1 = o1 * c1 - e1 * s1;
                e1 = re1;
            }
        }
        uint2 packed = make_uint2(pack_bf16x2(e0, o0), pack_bf16x2(e1, o1));
        uint16_t* dst = out + (int64_t)row * out_row_stride + (int64_t)head * DIM + dim;
        *reinterpret_cast<uint2*>(dst) = packed;
    }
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

void hopper_sparse_mla_merge(
    torch::Tensor part,
    torch::Tensor stats,
    torch::Tensor sink,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> cos_sin,
    torch::Tensor out,
    int rows,
    int heads,
    int splits,
    int out_row_stride,
    int cos_sin_stride,
    int wait_pdl,
    int64_t stream_ptr
) {
    const float* part_p = (const float*)part.data_ptr();
    const float* stats_p = (const float*)stats.data_ptr();
    const float* sink_p = (const float*)sink.data_ptr();
    const int64_t* pos_p = positions.has_value() ? (const int64_t*)positions->data_ptr() : nullptr;
    const float* cs_p = cos_sin.has_value() ? (const float*)cos_sin->data_ptr() : nullptr;
    uint16_t* out_p = (uint16_t*)out.data_ptr();
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(rows, heads, 4);
    dim3 block(128, 1, 1);
    const bool inv_rope = positions.has_value() && cos_sin.has_value();

    if (inv_rope) {
        if (wait_pdl) {
            launch_pdl(hopper_sparse_mla_merge_v2_kernel<true, 4, true>, grid, block, stream,
                       part_p, stats_p, sink_p, pos_p, cs_p, out_p, heads, splits, out_row_stride, cos_sin_stride);
        } else {
            hopper_sparse_mla_merge_v2_kernel<true, 4, false><<<grid, block, 0, stream>>>(
                       part_p, stats_p, sink_p, pos_p, cs_p, out_p, heads, splits, out_row_stride, cos_sin_stride);
        }
    } else {
        if (wait_pdl) {
            launch_pdl(hopper_sparse_mla_merge_v2_kernel<false, 4, true>, grid, block, stream,
                       part_p, stats_p, sink_p, pos_p, cs_p, out_p, heads, splits, out_row_stride, cos_sin_stride);
        } else {
            hopper_sparse_mla_merge_v2_kernel<false, 4, false><<<grid, block, 0, stream>>>(
                       part_p, stats_p, sink_p, pos_p, cs_p, out_p, heads, splits, out_row_stride, cos_sin_stride);
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sparse_mla_merge", &hopper_sparse_mla_merge);
}

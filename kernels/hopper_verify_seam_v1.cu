// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the DeepSeek-V4.1 Hopper Optimization project
//
// Hopper SM90a Fused Decode Verify-to-Draft-to-Verify Seam Kernels (hopper_verify_seam_v1.cu)
//
// Ideas adapted from Sequester-AG/ds41h (Apache-2.0; hsdprep.cu, d13tail.cu, tail_gather.cu)
// and vLLM DeepSeek-V4.1 Hopper overlay (Apache-2.0):
//   1. mhc_post_collapse_rmsnorm:
//        1-kernel Target L39 tail fusing mhc_post_tilelang + hc_collapse_triton + vllm::rms_norm
//        (+ optional logits_indices gather and optional aux stream-mean output).
//   2. post_update_and_dflash_prep_3grp:
//        1-kernel Verify->Draft seam fusing _post_update_kernel + prepare_dflash_inputs_3grp
//        (vectorized int4 pad) + 3-way aux_hidden_states cat into _aux_staging.
//   3. prepare_target_step_fused:
//        1-kernel Draft->Target seam fusing draft_tokens scatter + is_padding fill +
//        prepare_decode_batch_meta + gather_bt_and_slots (0 inter-CTA wait, vectorized int4 pad).
//   4. fused_multi_group_decode_meta:
//        hsdprep/d13tail-style 1-kernel multi-group metadata builder fusing:
//          - N SWA groups (Target causal OR Draft DSpark non-causal): token_to_req + is_valid +
//            decode_swa_indices + decode_swa_lens
//          - M Ring Compressor groups: token_to_req + ring_slot_mapping
//          - C Compressed-KV / Indexer groups: block_table clamp + compressed_slot_mapping +
//            native 2D indexer seq_lens // compress_ratio
//   5. fused_engram_hash_with_mask:
//        1-kernel Engram prologue fusing image_sentinel_mask(input_ids) + ~mask +
//        image_sentinel_mask(lookback) + _hash_ids_kernel.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <vector>

namespace verify_seam {

constexpr int MAX_META_SWA  = 12;
constexpr int MAX_META_RING = 4;
constexpr int MAX_META_COMP = 4;

__device__ __forceinline__ int64_t ld_idx(const void* ptr, int64_t i, bool is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[i]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i]);
}

__device__ __forceinline__ void unpack_bf16x8_f32(uint4 v, float out[8]) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_f32_bf16x8(const float in[8]) {
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
        w[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// ============================================================================
// 1. Target L39 Tail: Fused mHC Post + HC Collapse + RMSNorm (+ optional gather)
//    Grid: (M_out,), Block: 640 threads (20 warps x 8 elems/thr = 5120 hidden!)
// ============================================================================
__global__ void __launch_bounds__(640, 1)
mhc_post_collapse_rmsnorm_5120_kernel(
    const uint16_t* __restrict__ x,          // [M_in, 5120] bf16
    const uint16_t* __restrict__ residual,   // [M_in, 4, 5120] bf16
    const float*    __restrict__ post_mix,   // [M_in, 4] fp32
    const float*    __restrict__ comb_mix,   // [M_in, 4, 4] fp32
    const float*    __restrict__ pre_mix,    // [M_in, 4] fp32
    const uint16_t* __restrict__ norm_w,     // [5120] bf16
    const void*     __restrict__ row_indices, bool ridx_i64, // optional gather [M_out]
    uint16_t*       __restrict__ out,        // [M_out, 5120] bf16
    float rms_eps
) {
    constexpr int H = 5120;
    const int out_m = blockIdx.x;
    const int m = (row_indices != nullptr) ? static_cast<int>(ld_idx(row_indices, out_m, ridx_i64)) : out_m;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = tid * 8;

    float4 q  = *reinterpret_cast<const float4*>(post_mix + m * 4);
    float4 p  = *reinterpret_cast<const float4*>(pre_mix + m * 4);
    float4 c0 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 0) * 4);
    float4 c1 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 1) * 4);
    float4 c2 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 2) * 4);
    float4 c3 = *reinterpret_cast<const float4*>(comb_mix + (m * 4 + 3) * 4);

    float xv[8], r0[8], r1[8], r2[8], r3[8];
    unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * H + col), xv);
    const uint16_t* rbase = residual + static_cast<int64_t>(m) * 4 * H + col;
    unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(rbase + 0 * H), r0);
    unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(rbase + 1 * H), r1);
    unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(rbase + 2 * H), r2);
    unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(rbase + 3 * H), r3);

    float m0[8], m1[8], m2[8], m3[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m0[e] = fmaf(c3.x, r3[e], fmaf(c2.x, r2[e], fmaf(c1.x, r1[e], fmaf(c0.x, r0[e], q.x * xv[e]))));
        m1[e] = fmaf(c3.y, r3[e], fmaf(c2.y, r2[e], fmaf(c1.y, r1[e], fmaf(c0.y, r0[e], q.y * xv[e]))));
        m2[e] = fmaf(c3.z, r3[e], fmaf(c2.z, r2[e], fmaf(c1.z, r1[e], fmaf(c0.z, r0[e], q.z * xv[e]))));
        m3[e] = fmaf(c3.w, r3[e], fmaf(c2.w, r2[e], fmaf(c1.w, r1[e], fmaf(c0.w, r0[e], q.w * xv[e]))));
    }
    // Round intermediate post streams & collapsed vector to BF16 to match mhc_post -> hc_collapse -> rms_norm!
    unpack_bf16x8_f32(pack_f32_bf16x8(m0), m0);
    unpack_bf16x8_f32(pack_f32_bf16x8(m1), m1);
    unpack_bf16x8_f32(pack_f32_bf16x8(m2), m2);
    unpack_bf16x8_f32(pack_f32_bf16x8(m3), m3);

    float col_v[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        col_v[e] = fmaf(p.w, m3[e], fmaf(p.z, m2[e], fmaf(p.y, m1[e], p.x * m0[e])));
    }
    unpack_bf16x8_f32(pack_f32_bf16x8(col_v), col_v);

    float ssq = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) ssq = fmaf(col_v[e], col_v[e], ssq);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
    __shared__ float s_w[20];
    if (lane == 0) s_w[warp] = ssq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 20) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_w[0] = rsqrtf(v * (1.0f / static_cast<float>(H)) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];

    float nw[8];
    unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(norm_w + col), nw);
    #pragma unroll
    for (int e = 0; e < 8; ++e) col_v[e] = col_v[e] * inv_rms * nw[e];
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(out_m) * H + col) = pack_f32_bf16x8(col_v);
}

// ============================================================================
// 2. Verify->Draft Seam: Fused _post_update + prepare_dflash_inputs_3grp + aux_cat(3x5120)
//    Grid: (num_reqs + PAD_CTAS + num_aux_rows * 3), Block: 128 threads
// ============================================================================
constexpr int SEAM_PAD_CTAS = 16;
constexpr int SEAM_BLOCK    = 128;

__global__ void __launch_bounds__(SEAM_BLOCK, 4)
post_update_and_dflash_prep_3grp_kernel(
    // --- Part A: _post_update inputs/outputs ---
    int32_t* __restrict__ num_computed_tokens,
    int64_t* __restrict__ last_sampled_tokens,
    int32_t* __restrict__ output_bin_counts, int64_t obc_stride,
    const int64_t* __restrict__ sampled_tokens, int64_t samp_stride,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ num_rejected_ptr,
    int32_t* __restrict__ all_token_ids, int64_t all_tok_stride,
    int32_t* __restrict__ total_len_ptr,
    // --- Part B: prepare_dflash_inputs_3grp outputs ---
    int32_t* __restrict__ out_input_ids,
    int64_t* __restrict__ out_query_positions,
    bool*    __restrict__ out_is_padding,
    int32_t* __restrict__ out_query_start_loc,
    int32_t* __restrict__ out_seq_lens,
    int64_t* __restrict__ out_context_positions,
    int64_t* __restrict__ out_sample_indices,
    int64_t* __restrict__ out_sample_pos,
    int64_t* __restrict__ out_sample_idx_mapping,
    float*   __restrict__ out_temperature,
    int64_t* __restrict__ out_seeds,
    int64_t* __restrict__ out_q_slot0, int64_t* __restrict__ out_q_slot1, int64_t* __restrict__ out_q_slot2,
    int64_t* __restrict__ out_c_slot0, int64_t* __restrict__ out_c_slot1, int64_t* __restrict__ out_c_slot2,
    // --- Shared inputs ---
    const int64_t* __restrict__ target_positions,
    const int32_t* __restrict__ target_query_start_loc,
    const void*    __restrict__ idx_mapping, bool idx_i64,
    const int32_t* __restrict__ next_prefill_tokens,
    const float*   __restrict__ in_temperature,
    const int64_t* __restrict__ in_seeds,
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
    bool sample_from_anchor,
    bool do_post_update,
    // --- Part C: optional 3-way aux_hidden_states cat into _aux_staging [num_aux_rows, 3*5120] ---
    const uint16_t* __restrict__ aux0,
    const uint16_t* __restrict__ aux1,
    const uint16_t* __restrict__ aux2,
    uint16_t*       __restrict__ aux_staging,
    int num_aux_rows,
    int aux_hidden
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;

    // --- Part C: 3-way aux_hidden_states copy into _aux_staging (1 CTA per (row, src)) ---
    if (bid >= num_reqs + SEAM_PAD_CTAS) {
        const int a = bid - (num_reqs + SEAM_PAD_CTAS);
        const int row = a / 3;
        const int src_k = a - row * 3;
        if (row >= num_aux_rows || aux_staging == nullptr) return;
        const uint16_t* sp = (src_k == 0) ? aux0 : ((src_k == 1) ? aux1 : aux2);
        const uint4* s4 = reinterpret_cast<const uint4*>(sp + static_cast<int64_t>(row) * aux_hidden);
        uint4* d4 = reinterpret_cast<uint4*>(aux_staging + (static_cast<int64_t>(row) * 3 + src_k) * aux_hidden);
        const int n_vec = aux_hidden >> 3;
        for (int i = tid; i < n_vec; i += SEAM_BLOCK) d4[i] = s4[i];
        return;
    }

    // --- Part B (Padding): vectorized int4/uint4 padding across SEAM_PAD_CTAS CTAs ---
    if (bid >= num_reqs) {
        const int pad_idx = bid - num_reqs;
        const int start   = pad_idx * SEAM_BLOCK + tid;
        const int stride  = SEAM_PAD_CTAS * SEAM_BLOCK;
        const int last_query_end = num_reqs * num_query_per_req;

        for (int i = num_reqs + start; i <= max_num_reqs; i += stride)
            out_query_start_loc[i] = last_query_end;
        for (int i = num_reqs + start; i < max_num_reqs; i += stride)
            out_seq_lens[i] = 0;

        const int pad_end = max_num_reqs * num_speculative_steps;
        for (int i = num_reqs * num_speculative_steps + start; i < pad_end; i += stride) {
            out_sample_indices[i]     = 0ll;
            out_sample_pos[i]         = 0ll;
            out_sample_idx_mapping[i] = -1ll;
        }

        // Vectorized 16-byte stores for the largest pad arrays (max_num_tokens)
        const int tok_rem = max_num_tokens - last_query_end;
        if (tok_rem > 0) {
            const int i0 = last_query_end;
            // Handle unaligned prefix up to 4-element boundary (16B for int32, 32B for int64)
            const int align_start = (i0 + 3) & ~3;
            const int align_end   = max_num_tokens & ~3;
            if (pad_idx == 0) {
                for (int i = i0 + tid; i < align_start && i < max_num_tokens; i += SEAM_BLOCK) {
                    out_input_ids[i] = 0;
                    out_query_positions[i] = 0ll;
                    out_is_padding[i] = true;
                    out_q_slot0[i] = -1ll; out_q_slot1[i] = -1ll; out_q_slot2[i] = -1ll;
                }
                for (int i = align_end + tid; i < max_num_tokens; i += SEAM_BLOCK) {
                    out_input_ids[i] = 0;
                    out_query_positions[i] = 0ll;
                    out_is_padding[i] = true;
                    out_q_slot0[i] = -1ll; out_q_slot1[i] = -1ll; out_q_slot2[i] = -1ll;
                }
            }
            const int4 z4  = make_int4(0, 0, 0, 0);
            const longlong2 z2 = make_longlong2(0ll, 0ll);
            const longlong2 m2 = make_longlong2(-1ll, -1ll);
            const uint32_t true4 = 0x01010101u;
            for (int i = align_start + start * 4; i < align_end; i += stride * 4) {
                *reinterpret_cast<int4*>(out_input_ids + i) = z4;
                *reinterpret_cast<uint32_t*>(out_is_padding + i) = true4;
                *reinterpret_cast<longlong2*>(out_query_positions + i)     = z2;
                *reinterpret_cast<longlong2*>(out_query_positions + i + 2) = z2;
                *reinterpret_cast<longlong2*>(out_q_slot0 + i)     = m2;
                *reinterpret_cast<longlong2*>(out_q_slot0 + i + 2) = m2;
                *reinterpret_cast<longlong2*>(out_q_slot1 + i)     = m2;
                *reinterpret_cast<longlong2*>(out_q_slot1 + i + 2) = m2;
                *reinterpret_cast<longlong2*>(out_q_slot2 + i)     = m2;
                *reinterpret_cast<longlong2*>(out_q_slot2 + i + 2) = m2;
            }
        }
        return;
    }

    // --- Part A + Part B (Active Request `req_idx = bid`) ---
    const int req_idx = bid;
    const int64_t req_state_idx = ld_idx(idx_mapping, req_idx, idx_i64);
    const int ctx_start = target_query_start_loc[req_idx];
    const int ctx_end   = target_query_start_loc[req_idx + 1];
    const int num_ctx   = ctx_end - ctx_start;
    const int num_sampled  = num_sampled_ptr[req_idx];
    const int num_rejected = num_rejected_ptr[req_idx];

    __shared__ int32_t s_bonus_tok;
    if (do_post_update && req_state_idx >= 0) {
        const int32_t tlen = total_len_ptr[req_state_idx];
        if (tid == 0) {
            int32_t btok;
            if (num_sampled > 0) {
                int64_t last_t = sampled_tokens[static_cast<int64_t>(req_idx) * samp_stride + (num_sampled - 1)];
                last_sampled_tokens[req_state_idx] = last_t;
                total_len_ptr[req_state_idx] = tlen + num_sampled;
                btok = static_cast<int32_t>(last_t);
            } else {
                btok = next_prefill_tokens[req_state_idx];
            }
            s_bonus_tok = btok;
            int32_t comp_delta = num_ctx - num_rejected;
            if (comp_delta != 0) {
                num_computed_tokens[req_state_idx] += comp_delta;
            }
        }
        // Write all_token_ids & optional output_bin_counts
        for (int i = tid; i < num_sampled; i += SEAM_BLOCK) {
            int64_t tok = sampled_tokens[static_cast<int64_t>(req_idx) * samp_stride + i];
            all_token_ids[req_state_idx * all_tok_stride + tlen + i] = static_cast<int32_t>(tok);
        }
        if (output_bin_counts != nullptr && tid == 0) {
            // Sequential per-req to preserve exact count when same token appears twice in sampled_tokens
            int32_t* obc_row = output_bin_counts + req_state_idx * obc_stride;
            for (int i = 0; i < num_sampled; ++i) {
                int64_t tok = sampled_tokens[static_cast<int64_t>(req_idx) * samp_stride + i];
                if (tok >= 0 && tok < obc_stride) obc_row[tok] += 1;
            }
        }
    } else if (tid == 0) {
        s_bonus_tok = (num_sampled > 0)
            ? static_cast<int32_t>(last_sampled_tokens[req_state_idx])
            : next_prefill_tokens[req_state_idx];
    }
    __syncthreads();

    const int32_t bonus_token = s_bonus_tok;
    const int valid_ctx_end   = ctx_end - num_rejected;
    const int num_valid_ctx   = valid_ctx_end - ctx_start;
    const int64_t last_valid_pos = target_positions[valid_ctx_end - 1];
    const int query_base = req_idx * num_query_per_req;
    const int total_span = (num_ctx > num_valid_ctx + num_query_per_req) ? num_ctx : (num_valid_ctx + num_query_per_req);

    auto map_slot = [&](int64_t pos_val, const int32_t* bt, int64_t bt_stride, int bsz, int bstr, bool valid) -> int64_t {
        if (!valid) return -1ll;
        int64_t bnum = pos_val / bsz;
        if (bnum > bt_stride - 1) bnum = bt_stride - 1;
        int64_t b_id = static_cast<int64_t>(bt[req_idx * bt_stride + bnum]);
        if (b_id == 0) return -1ll;
        return b_id * bstr + (pos_val % bsz);
    };

    for (int j = tid; j < total_span; j += SEAM_BLOCK) {
        const bool is_ctx       = (j < num_ctx);
        const bool is_valid_ctx = (j < num_valid_ctx);
        const bool is_query     = (j >= num_valid_ctx) && (j < num_valid_ctx + num_query_per_req);
        const int  query_off    = j - num_valid_ctx;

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

            out_input_ids[query_idx]       = input_id;
            out_is_padding[query_idx]      = false;
            out_query_positions[query_idx] = clamped_pos;
            out_q_slot0[query_idx] = map_slot(query_pos, bt0, bt0_stride, block_size0, block_stride0, true);
            out_q_slot1[query_idx] = map_slot(query_pos, bt1, bt1_stride, block_size1, block_stride1, true);
            out_q_slot2[query_idx] = map_slot(query_pos, bt2, bt2_stride, block_size2, block_stride2, true);

            const int sample_off = sample_from_anchor ? 0 : 1;
            if (query_off >= sample_off) {
                int sample_idx = req_idx * num_speculative_steps + (query_off - sample_off);
                int64_t sample_pos = sample_from_anchor ? (query_pos + 1ll) : query_pos;
                out_sample_indices[sample_idx]     = static_cast<int64_t>(query_idx);
                out_sample_pos[sample_idx]         = sample_pos;
                out_sample_idx_mapping[sample_idx] = req_state_idx;
            }
        }
    }

    if (tid == 0) {
        out_query_start_loc[req_idx] = query_base;
        int64_t sl = last_valid_pos + 1ll + static_cast<int64_t>(num_query_per_req);
        if (sl > max_model_len) sl = max_model_len;
        out_seq_lens[req_idx] = static_cast<int32_t>(sl);
        out_temperature[req_state_idx] = in_temperature[req_state_idx];
        out_seeds[req_state_idx]       = in_seeds[req_state_idx];
    }
}

// ============================================================================
// 3. Draft->Target Seam: Fused draft_tokens write + is_padding fill +
//    prepare_decode_batch_meta + gather_bt_and_slots (0 PDL wait, 1 launch!)
//    Grid: (num_groups + 1, grid_y), Block: 256 threads
// ============================================================================
__global__ void __launch_bounds__(256, 2)
prepare_target_step_fused_kernel(
    // Optional draft_tokens_in [num_reqs, num_spec] -> req_states.draft_tokens [max_reqs, num_spec]
    const int64_t* __restrict__ draft_tokens_in, int64_t dt_in_stride, int num_spec_write,
    int64_t*       __restrict__ req_draft_tokens, int64_t dt_req_stride,
    // Optional is_padding [num_tokens_after_padding]
    bool*          __restrict__ is_padding, int num_tokens, int num_tokens_after_padding,
    // prepare_decode_batch_meta outputs
    int32_t*       __restrict__ input_ids,
    int64_t*       __restrict__ pos,
    int32_t*       __restrict__ seq_lens,
    void*          __restrict__ expanded_idx_mapping, bool idx_i64,
    int32_t*       __restrict__ expanded_local_pos,
    int64_t*       __restrict__ logits_indices,
    // Shared inputs
    const void*    __restrict__ idx_mapping,
    const int32_t* __restrict__ query_start_loc,
    int32_t*       __restrict__ qsl_dst, int qsl_dst_len,
    const int32_t* __restrict__ cu_num_logits,
    const int32_t* __restrict__ num_computed_tokens,
    const int32_t* __restrict__ prefill_len_ptr,
    const void*    __restrict__ last_sampled_tokens, bool ls_i64,
    int num_reqs, int max_num_reqs, int num_new_sampled, bool do_expand,
    // gather_bt_and_slots inputs/outputs
    const uint64_t* __restrict__ src_bt_ptrs,
    const uint64_t* __restrict__ dst_bt_ptrs,
    const int64_t*  __restrict__ bt_strides,
    const int32_t*  __restrict__ num_blocks_ptr, int64_t num_blocks_stride,
    const int32_t*  __restrict__ sliding_window_reach_ptr,
    const int32_t*  __restrict__ block_sizes_ptr,
    const bool*     __restrict__ slot_mapping_enabled_ptr,
    int64_t*        __restrict__ slot_mappings_ptr, int64_t slot_mappings_stride,
    int num_groups, int num_rows, int max_num_tokens,
    int64_t pad_id, bool mask_sliding_window
) {
    const int gx = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;

    // --- Lane gx == num_groups: draft_tokens scatter + is_padding + prepare_decode_batch_meta ---
    if (gx == num_groups) {
        if (by == num_reqs) {
            for (int i = num_reqs + tid; i < max_num_reqs; i += 256) seq_lens[i] = 0;
            if (qsl_dst != nullptr) {
                for (int i = tid; i < qsl_dst_len; i += 256) {
                    qsl_dst[i] = (i <= num_reqs) ? query_start_loc[i] : num_tokens;
                }
            }
            if (is_padding != nullptr) {
                for (int i = tid; i < num_tokens_after_padding; i += 256) {
                    is_padding[i] = (i >= num_tokens);
                }
            }
            return;
        }
        if (by > num_reqs) return;

        const int req_id = by;
        const int64_t req_state_idx = ld_idx(idx_mapping, req_id, idx_i64);
        const int q_start  = query_start_loc[req_id];
        const int q_end    = query_start_loc[req_id + 1];
        const int q_len    = q_end - q_start;
        const int num_comp = num_computed_tokens[req_state_idx];
        const int seq_len  = num_comp + q_len;
        if (tid == 0) seq_lens[req_id] = seq_len;

        // Scatter draft_tokens_in -> req_states.draft_tokens if provided
        if (draft_tokens_in != nullptr && req_draft_tokens != nullptr) {
            for (int k = tid; k < num_spec_write; k += 256) {
                req_draft_tokens[req_state_idx * dt_req_stride + k] =
                    draft_tokens_in[static_cast<int64_t>(req_id) * dt_in_stride + k];
            }
        }

        for (int k = tid; k < q_len; k += 256) {
            pos[q_start + k] = static_cast<int64_t>(num_comp + k);
        }

        const int cu_start   = cu_num_logits[req_id];
        const int cu_end     = cu_num_logits[req_id + 1];
        const int num_logits = cu_end - cu_start;
        const int num_draft  = num_logits - num_new_sampled;
        const int logits_start = q_end - num_logits;

        for (int k = tid; k < num_logits; k += 256) {
            logits_indices[cu_start + k] = static_cast<int64_t>(logits_start + k);
            if (do_expand) {
                if (idx_i64) reinterpret_cast<int64_t*>(expanded_idx_mapping)[cu_start + k] = req_state_idx;
                else         reinterpret_cast<int32_t*>(expanded_idx_mapping)[cu_start + k] = static_cast<int32_t>(req_state_idx);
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
                for (int k = tid; k < num_draft; k += 256) {
                    int64_t tok = (draft_tokens_in != nullptr)
                        ? draft_tokens_in[static_cast<int64_t>(req_id) * dt_in_stride + k]
                        : req_draft_tokens[req_state_idx * dt_req_stride + k];
                    input_ids[q_end - num_draft + k] = static_cast<int32_t>(tok);
                }
            }
        }
        return;
    }

    // --- Lanes gx < num_groups: gather_bt + compute_slot_mappings directly from num_computed_tokens! ---
    const int group_id  = gx;
    const int batch_idx = by;
    const int64_t stride = bt_strides[group_id];
    const int32_t* src_bt = reinterpret_cast<const int32_t*>(src_bt_ptrs[group_id]);
    int32_t* dst_bt = reinterpret_cast<int32_t*>(dst_bt_ptrs[group_id]);
    const int32_t block_size = block_sizes_ptr[group_id];

    // Part A: gather_block_tables
    if (batch_idx < num_rows) {
        int32_t* dst_row = dst_bt + static_cast<int64_t>(batch_idx) * stride;
        if (batch_idx >= num_reqs) {
            const int4 z4 = make_int4(0, 0, 0, 0);
            int64_t s4 = stride & ~3ll;
            for (int64_t i = tid * 4; i < s4; i += 256 * 4) *reinterpret_cast<int4*>(dst_row + i) = z4;
            for (int64_t i = s4 + tid; i < stride; i += 256) dst_row[i] = 0;
        } else {
            const int64_t req_idx = ld_idx(idx_mapping, batch_idx, idx_i64);
            const int32_t num_blocks = num_blocks_ptr[static_cast<int64_t>(group_id) * num_blocks_stride + req_idx];
            const int32_t* src_row = src_bt + req_idx * stride;
            int32_t num_null = 0;
            if (mask_sliding_window) {
                const int32_t reach = sliding_window_reach_ptr[group_id];
                if (reach > 0) {
                    const int32_t first_pos = num_computed_tokens[req_idx];
                    const int32_t diff = first_pos - reach;
                    num_null = (diff > 0) ? (diff / block_size) : 0;
                }
            }
            for (int32_t i = tid; i < num_blocks; i += 256) {
                dst_row[i] = (i >= num_null) ? src_row[i] : 0;
            }
        }
    }

    // Part B: compute_slot_mappings (zero inter-CTA wait: p = num_comp + (offset - q_start)!)
    if (batch_idx <= num_reqs) {
        int64_t* slot_row = slot_mappings_ptr + static_cast<int64_t>(group_id) * slot_mappings_stride;
        if (batch_idx == num_reqs) {
            const int actual_num_tokens = query_start_loc[num_reqs];
            const int a0 = (actual_num_tokens + 1) & ~1;
            const int a1 = max_num_tokens & ~1;
            if (tid == 0 && actual_num_tokens < a0 && actual_num_tokens < max_num_tokens)
                slot_row[actual_num_tokens] = pad_id;
            const longlong2 p2 = make_longlong2(pad_id, pad_id);
            for (int i = a0 + tid * 2; i < a1; i += 256 * 2)
                *reinterpret_cast<longlong2*>(slot_row + i) = p2;
            if (tid == 0 && a1 < max_num_tokens) slot_row[a1] = pad_id;
        } else {
            const int64_t req_state_idx = ld_idx(idx_mapping, batch_idx, idx_i64);
            const bool is_real_req = (req_state_idx >= 0);
            const bool enabled = slot_mapping_enabled_ptr[group_id];
            const int64_t kv_bsz = static_cast<int64_t>(block_size);
            const int start_idx = query_start_loc[batch_idx];
            const int end_idx   = query_start_loc[batch_idx + 1];
            const int64_t num_comp = is_real_req ? static_cast<int64_t>(num_computed_tokens[req_state_idx]) : 0ll;
            const int32_t* src_row = is_real_req ? (src_bt + req_state_idx * stride) : nullptr;
            for (int offset = start_idx + tid; offset < end_idx; offset += 256) {
                int64_t slot_id = pad_id;
                if (enabled && is_real_req) {
                    const int64_t p    = num_comp + static_cast<int64_t>(offset - start_idx);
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

// ============================================================================
// 4. hsdprep/d13tail-style 1-Kernel Multi-Group Decode Metadata Builder
//    Fuses N SWA groups (Target causal or Draft non-causal) +
//          M Ring Compressor groups +
//          C Compressed-KV / Indexer prep groups into ONE single launch!
// ============================================================================
struct MultiGroupMetaArgs {
    // Shared decode batch metadata
    const int32_t* query_start_loc;  // [num_reqs + 1]
    const int32_t* seq_lens;         // [num_reqs]
    const int64_t* positions;        // [num_tokens] (used by Ring groups)
    int num_reqs;
    int num_tokens;
    int num_actual_tokens;
    int max_decode_len;              // query len per req for native 2D indexer seq_lens

    // SWA groups (Target: up to 8 causal groups; Draft: 3 non-causal groups)
    int n_swa;
    const int64_t* swa_slot_mapping[MAX_META_SWA];
    const int32_t* swa_block_table[MAX_META_SWA];
    int64_t        swa_bt_stride[MAX_META_SWA];
    const int32_t* swa_replay_start[MAX_META_SWA]; // nullptr for non-causal
    int32_t*       swa_out_t2r[MAX_META_SWA];
    bool*          swa_out_valid[MAX_META_SWA];
    int32_t*       swa_out_indices[MAX_META_SWA];
    int64_t        swa_indices_stride[MAX_META_SWA];
    int32_t*       swa_out_lens[MAX_META_SWA];
    int32_t        swa_lens_cap[MAX_META_SWA];     // zero [num_tokens..cap) if > num_tokens
    int32_t        swa_window[MAX_META_SWA];
    int32_t        swa_index_width[MAX_META_SWA];
    int32_t        swa_block_size[MAX_META_SWA];
    int32_t        swa_noncausal[MAX_META_SWA];    // 0=causal, 1=DSpark non-causal

    // Ring Compressor groups (Target: 3 groups)
    int n_ring;
    const int32_t* ring_block_table[MAX_META_RING];
    int64_t        ring_bt_stride[MAX_META_RING];
    int32_t*       ring_out_t2r[MAX_META_RING];
    int64_t*       ring_out_slot[MAX_META_RING];
    int32_t        ring_capacity[MAX_META_RING];

    // Compressed-KV / Indexer groups (Target: 2 groups — ratio 1 & ratio 2)
    int n_comp;
    const int64_t* comp_slot_in[MAX_META_COMP];
    int32_t*       comp_block_table[MAX_META_COMP]; // clamped in-place >= 0 if clamp_bt != 0
    int64_t        comp_bt_stride[MAX_META_COMP];
    int32_t        comp_bt_rows[MAX_META_COMP];
    int32_t*       comp_out_t2r[MAX_META_COMP];     // optional
    int64_t*       comp_out_slot[MAX_META_COMP];    // optional (ratio > 1)
    int32_t*       comp_out_idx_seql[MAX_META_COMP];// optional: [num_reqs * max_decode_len]
    int32_t*       comp_out_cand_rl[MAX_META_COMP]; // optional: CandidateIndexer row_lens
    int32_t*       comp_out_cand_ri[MAX_META_COMP]; // optional: CandidateIndexer row_indices
    int32_t        comp_ratio[MAX_META_COMP];
    int32_t        comp_block_size[MAX_META_COMP];
    int32_t        comp_clamp_bt[MAX_META_COMP];
};

__device__ __forceinline__ int find_req_for_tok(const int32_t* qsl, int num_reqs, int tok) {
    int lo = 0, hi = num_reqs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tok >= qsl[mid + 1]) lo = mid + 1;
        else                     hi = mid;
    }
    return lo;
}

__global__ void __launch_bounds__(256, 2)
fused_multi_group_decode_meta_kernel(const __grid_constant__ MultiGroupMetaArgs A) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int swa_ctas = A.n_swa * A.num_tokens;

    // --- 1. SWA Groups: 1 CTA per (swa_group, token_idx) ---
    if (bid < swa_ctas) {
        const int g = bid / A.num_tokens;
        const int t = bid - g * A.num_tokens;
        const int w_sz   = A.swa_window[g];
        const int i_w    = A.swa_index_width[g];
        const int bsz    = A.swa_block_size[g];
        const int64_t bt_s = A.swa_bt_stride[g];
        const bool is_valid = (A.swa_slot_mapping[g][t] >= 0ll);
        const int req_idx = find_req_for_tok(A.query_start_loc, A.num_reqs, t);

        if (tid == 0) {
            if (A.swa_out_t2r[g] != nullptr)   A.swa_out_t2r[g][t]   = req_idx;
            if (A.swa_out_valid[g] != nullptr) A.swa_out_valid[g][t] = is_valid;
        }
        // Token 0 of group g also clears trailing swa_lens padding [num_tokens..cap) if requested
        if (t == 0 && A.swa_lens_cap[g] > A.num_tokens) {
            for (int i = A.num_tokens + tid; i < A.swa_lens_cap[g]; i += 256) {
                A.swa_out_lens[g][i] = 0;
            }
        }

        int32_t* idx_row = A.swa_out_indices[g] + static_cast<int64_t>(t) * A.swa_indices_stride[g];
        if (!is_valid) {
            if (tid == 0) A.swa_out_lens[g][t] = 0;
            for (int off = tid; off < i_w; off += 256) idx_row[off] = -1;
            return;
        }

        const int q_start    = A.query_start_loc[req_idx];
        const int q_end      = A.query_start_loc[req_idx + 1];
        const int q_len      = q_end - q_start;
        const int seq_len    = A.seq_lens[req_idx];
        const int prefix_len = seq_len - q_len;

        int start_pos, end_pos;
        if (A.swa_noncausal[g]) {
            start_pos = (prefix_len - w_sz > 0) ? (prefix_len - w_sz) : 0;
            end_pos   = seq_len;
        } else {
            const int pos = prefix_len + (t - q_start);
            start_pos = pos - (w_sz - 1);
            if (start_pos < 0) start_pos = 0;
            if (A.swa_replay_start[g] != nullptr) {
                int rs = A.swa_replay_start[g][req_idx];
                if (rs > start_pos) start_pos = rs;
            }
            end_pos = pos + 1;
        }
        const int swa_len = end_pos - start_pos;
        if (tid == 0) A.swa_out_lens[g][t] = swa_len;

        const int32_t* bt_row = A.swa_block_table[g] + static_cast<int64_t>(req_idx) * bt_s;
        for (int off = tid; off < i_w; off += 256) {
            int32_t slot = -1;
            if (off < swa_len) {
                int p_off = start_pos + off;
                int b_num = bt_row[p_off / bsz];
                slot = b_num * bsz + (p_off % bsz);
            }
            idx_row[off] = slot;
        }
        return;
    }

    // --- 2. Ring Compressor Groups: 1 CTA per ring group ---
    const int rem1 = bid - swa_ctas;
    if (rem1 < A.n_ring) {
        const int r = rem1;
        const int cap = A.ring_capacity[r];
        const int64_t bt_s = A.ring_bt_stride[r];
        const int32_t* bt  = A.ring_block_table[r];
        for (int t = tid; t < A.num_tokens; t += 256) {
            const int req_idx = find_req_for_tok(A.query_start_loc, A.num_reqs, t);
            if (A.ring_out_t2r[r] != nullptr) A.ring_out_t2r[r][t] = req_idx;
            int64_t slot = -1ll;
            if (t < A.num_actual_tokens) {
                int32_t blk = bt[static_cast<int64_t>(req_idx) * bt_s];
                if (blk != 0) {
                    int64_t pos = A.positions[t];
                    slot = static_cast<int64_t>(blk) * cap + (pos % cap);
                }
            }
            A.ring_out_slot[r][t] = slot;
        }
        return;
    }

    // --- 3. Compressed-KV / Indexer Decode Prep Groups: 1 CTA per group ---
    const int c = rem1 - A.n_ring;
    if (c < A.n_comp) {
        int32_t* bt = A.comp_block_table[c];
        const int64_t bt_s = A.comp_bt_stride[c];
        const int ratio = A.comp_ratio[c];
        const int bsz   = A.comp_block_size[c];

        // Optional in-place block_table.clamp_(min=0)
        if (A.comp_clamp_bt[c] && bt != nullptr) {
            const int64_t total_bt = static_cast<int64_t>(A.comp_bt_rows[c]) * bt_s;
            for (int64_t i = tid; i < total_bt; i += 256) {
                int32_t v = bt[i];
                if (v < 0) bt[i] = 0;
            }
            __syncthreads();
        }

        // token_to_req + compressed_slot_mapping
        for (int t = tid; t < A.num_tokens; t += 256) {
            const int req_idx = find_req_for_tok(A.query_start_loc, A.num_reqs, t);
            if (A.comp_out_t2r[c] != nullptr) A.comp_out_t2r[c][t] = req_idx;
            if (A.comp_out_slot[c] != nullptr) {
                const int q_start = A.query_start_loc[req_idx];
                const int q_end   = A.query_start_loc[req_idx + 1];
                const int q_len   = q_end - q_start;
                const int seq_len = A.seq_lens[req_idx];
                const int pos     = (seq_len - q_len) + (t - q_start);
                const int64_t raw_slot = A.comp_slot_in[c][t];
                int64_t cslot = -1ll;
                if (raw_slot != -1ll && ((pos + 1) % ratio == 0)) {
                    int p_comp = pos / ratio;
                    int b_num  = bt[static_cast<int64_t>(req_idx) * bt_s + (p_comp / bsz)];
                    cslot = static_cast<int64_t>(b_num) * bsz + (p_comp % bsz);
                }
                A.comp_out_slot[c][t] = cslot;
            }
        }

        // Native 2D indexer seq_lens + optional CandidateIndexer row_lens/row_indices:
        // ((seq_lens[r] - max_decode_len + 1 + j).clamp_(min=0)) // ratio
        if (A.comp_out_idx_seql[c] != nullptr || A.comp_out_cand_rl[c] != nullptr) {
            const int total_sl = A.num_reqs * A.max_decode_len;
            for (int i = tid; i < total_sl; i += 256) {
                int r = i / A.max_decode_len;
                int j = i - r * A.max_decode_len;
                int v = A.seq_lens[r] - A.max_decode_len + 1 + j;
                if (v < 0) v = 0;
                if (ratio > 1) v /= ratio;
                if (A.comp_out_idx_seql[c] != nullptr) A.comp_out_idx_seql[c][i] = v;
                if (A.comp_out_cand_rl[c]  != nullptr) A.comp_out_cand_rl[c][i]  = v;
                if (A.comp_out_cand_ri[c]  != nullptr) A.comp_out_cand_ri[c][i]  = r;
            }
        }
    }
}

// ============================================================================
// 5. Fused Engram Hash Prologue (replaces 3 elementwise masks + _hash_ids_kernel!)
//    Grid: (num_tokens, num_layers), Block: 32 threads (1 warp/token-layer!)
// ============================================================================
__global__ void __launch_bounds__(32, 8)
fused_engram_hash_with_mask_kernel(
    const int32_t* __restrict__ input_ids,          // [num_tokens]
    const int32_t* __restrict__ token_map,          // [vocab_size]
    const int64_t* __restrict__ positions,          // [num_tokens]
    const int32_t* __restrict__ query_start_loc,    // [num_query_rows + 1]
    const int64_t* __restrict__ multipliers,        // [num_layers, max_ngram]
    const int64_t* __restrict__ primes,             // [num_layers, (max_ngram - 1) * num_heads]
    const int64_t* __restrict__ offsets,            // [num_layers, (max_ngram - 1) * num_heads]
    const int32_t* __restrict__ lookback_token_ids, // [num_query_rows, lookback_depth]
    int64_t lb_row_stride, int64_t lb_col_stride,
    int32_t*       __restrict__ out_hashes,         // [num_tokens, num_layers, (max_ngram - 1) * num_heads]
    bool*          __restrict__ out_engram_mask,    // [num_tokens] (~image_sentinel_mask)
    int num_tokens, int num_layers, int num_query_rows,
    int max_ngram, int num_heads, int lookback_depth,
    int32_t pad_id, int32_t dead_id, int32_t sentinel_id
) {
    const int tok   = blockIdx.x;
    const int layer = blockIdx.y;
    const int lane  = threadIdx.x;
    if (tok >= num_tokens) return;

    if (layer == 0 && lane == 0 && out_engram_mask != nullptr) {
        out_engram_mask[tok] = (input_ids[tok] != sentinel_id);
    }

    // Upper-bound binary search in query_start_loc[1..] (identical to _hash_ids_kernel)
    int lo = 0, hi = num_query_rows;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (tok >= query_start_loc[mid + 1]) lo = mid + 1;
        else                                 hi = mid;
    }
    const int req = (lo < num_query_rows - 1) ? lo : (num_query_rows - 1);
    int chunk_idx = query_start_loc[req];
    if (chunk_idx > num_tokens - 1) chunk_idx = num_tokens - 1;
    const int64_t chunk_start = positions[chunk_idx];
    const int64_t position    = positions[tok];

    // Parallel warp prefetch of ALL max_ngram lookback sources & multipliers in 1 HBM round-trip!
    int64_t my_src = static_cast<int64_t>(pad_id);
    int64_t my_mul = 0ll;
    int my_lb_neg = 0;
    if (lane < max_ngram) {
        const int shift = lane;
        const int64_t lookback = position - static_cast<int64_t>(shift);
        my_lb_neg = (lookback < 0) ? 1 : 0;
        my_mul = multipliers[layer * max_ngram + shift];
        if (lookback >= chunk_start) {
            int bidx = (tok - shift > 0) ? (tok - shift) : 0;
            int32_t btok = input_ids[bidx];
            my_src = (btok == sentinel_id) ? static_cast<int64_t>(dead_id)
                                           : static_cast<int64_t>(token_map[btok]);
        } else {
            int64_t col = chunk_start - 1ll - lookback;
            if (col >= 0 && col < lookback_depth) {
                int32_t wtok = lookback_token_ids[static_cast<int64_t>(req) * lb_row_stride + col * lb_col_stride];
                if (wtok >= 0) {
                    my_src = (wtok == sentinel_id) ? static_cast<int64_t>(dead_id)
                                                   : static_cast<int64_t>(token_map[wtok]);
                }
            }
        }
    }

    bool blocked = false;
    int64_t rolling = 0ll;
    const int cols_per_layer = (max_ngram - 1) * num_heads;

    for (int shift = 0; shift < max_ngram; ++shift) {
        int64_t source = __shfl_sync(0xFFFFFFFFu, my_src, shift);
        int64_t mult   = __shfl_sync(0xFFFFFFFFu, my_mul, shift);
        int lb_neg     = __shfl_sync(0xFFFFFFFFu, my_lb_neg, shift);
        blocked = blocked || (lb_neg != 0) || (source == static_cast<int64_t>(dead_id));
        int64_t value = blocked ? static_cast<int64_t>(pad_id) : source;
        rolling ^= (value * mult);

        if (shift > 0 && lane < num_heads) {
            const int col = (shift - 1) * num_heads + lane;
            const int param_off = layer * cols_per_layer + col;
            const int64_t prime  = primes[param_off];
            const int64_t offset = offsets[param_off];
            int64_t rem = rolling % prime;
            int64_t hashed = rem + offset;
            out_hashes[(static_cast<int64_t>(tok) * num_layers + layer) * cols_per_layer + col] =
                static_cast<int32_t>(hashed);
        }
    }
}

}  // namespace verify_seam

// ============================================================================
// PyBind11 Wrappers
// ============================================================================
torch::Tensor mhc_post_collapse_rmsnorm(
    torch::Tensor x,
    torch::Tensor residual,
    torch::Tensor post_mix,
    torch::Tensor comb_mix,
    torch::Tensor pre_mix,
    torch::Tensor norm_w,
    c10::optional<torch::Tensor> row_indices,
    double rms_eps,
    int64_t stream_ptr
) {
    const c10::cuda::CUDAGuard dg(x.device());
    TORCH_CHECK(x.size(1) == 5120 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "x [M,5120] bf16");
    TORCH_CHECK(residual.size(1) == 4 && residual.size(2) == 5120 && residual.is_contiguous(), "residual [M,4,5120] bf16");
    TORCH_CHECK(norm_w.numel() == 5120 && norm_w.scalar_type() == torch::kBFloat16 && norm_w.is_contiguous(), "norm_w [5120] bf16");
    const int m_out = row_indices.has_value() ? static_cast<int>(row_indices->numel()) : static_cast<int>(x.size(0));
    auto out = torch::empty({m_out, 5120}, x.options());
    if (m_out == 0) return out;
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const void* ridx_p = row_indices.has_value() ? row_indices->data_ptr() : nullptr;
    const bool ridx_i64 = row_indices.has_value() && (row_indices->scalar_type() == torch::kInt64);
    verify_seam::mhc_post_collapse_rmsnorm_5120_kernel<<<m_out, 640, 0, st>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(residual.data_ptr()),
        reinterpret_cast<const float*>(post_mix.data_ptr()),
        reinterpret_cast<const float*>(comb_mix.data_ptr()),
        reinterpret_cast<const float*>(pre_mix.data_ptr()),
        reinterpret_cast<const uint16_t*>(norm_w.data_ptr()),
        ridx_p, ridx_i64,
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        static_cast<float>(rms_eps)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void post_update_and_dflash_prep_3grp(
    // post_update
    torch::Tensor num_computed_tokens,
    torch::Tensor last_sampled_tokens,
    c10::optional<torch::Tensor> output_bin_counts,
    torch::Tensor sampled_tokens,
    torch::Tensor num_sampled,
    torch::Tensor num_rejected,
    torch::Tensor all_token_ids,
    torch::Tensor total_len,
    bool do_post_update,
    // dflash prep outputs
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
    // shared inputs
    torch::Tensor target_positions,
    torch::Tensor target_query_start_loc,
    torch::Tensor idx_mapping,
    torch::Tensor next_prefill_tokens,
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
    bool sample_from_anchor,
    // optional 3-way aux cat
    c10::optional<torch::Tensor> aux0,
    c10::optional<torch::Tensor> aux1,
    c10::optional<torch::Tensor> aux2,
    c10::optional<torch::Tensor> aux_staging,
    int num_aux_rows,
    int64_t stream_ptr
) {
    const c10::cuda::CUDAGuard dg(out_input_ids.device());
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(out_input_ids.get_device()).stream();
    const bool has_aux = aux0.has_value() && aux1.has_value() && aux2.has_value() && aux_staging.has_value() && num_aux_rows > 0;
    const int aux_h = has_aux ? static_cast<int>(aux0->size(1)) : 0;
    const int aux_ctas = has_aux ? (num_aux_rows * 3) : 0;
    const int grid = num_reqs + verify_seam::SEAM_PAD_CTAS + aux_ctas;
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);

    verify_seam::post_update_and_dflash_prep_3grp_kernel<<<grid, verify_seam::SEAM_BLOCK, 0, st>>>(
        reinterpret_cast<int32_t*>(num_computed_tokens.data_ptr()),
        reinterpret_cast<int64_t*>(last_sampled_tokens.data_ptr()),
        output_bin_counts.has_value() ? reinterpret_cast<int32_t*>(output_bin_counts->data_ptr()) : nullptr,
        output_bin_counts.has_value() ? output_bin_counts->stride(0) : 0,
        reinterpret_cast<const int64_t*>(sampled_tokens.data_ptr()), sampled_tokens.stride(0),
        reinterpret_cast<const int32_t*>(num_sampled.data_ptr()),
        reinterpret_cast<const int32_t*>(num_rejected.data_ptr()),
        reinterpret_cast<int32_t*>(all_token_ids.data_ptr()), all_token_ids.stride(0),
        reinterpret_cast<int32_t*>(total_len.data_ptr()),
        reinterpret_cast<int32_t*>(out_input_ids.data_ptr()),
        reinterpret_cast<int64_t*>(out_query_positions.data_ptr()),
        reinterpret_cast<bool*>(out_is_padding.data_ptr()),
        reinterpret_cast<int32_t*>(out_query_start_loc.data_ptr()),
        reinterpret_cast<int32_t*>(out_seq_lens.data_ptr()),
        reinterpret_cast<int64_t*>(out_context_positions.data_ptr()),
        reinterpret_cast<int64_t*>(out_sample_indices.data_ptr()),
        reinterpret_cast<int64_t*>(out_sample_pos.data_ptr()),
        reinterpret_cast<int64_t*>(out_sample_idx_mapping.data_ptr()),
        reinterpret_cast<float*>(out_temperature.data_ptr()),
        reinterpret_cast<int64_t*>(out_seeds.data_ptr()),
        reinterpret_cast<int64_t*>(out_q_slot0.data_ptr()),
        reinterpret_cast<int64_t*>(out_q_slot1.data_ptr()),
        reinterpret_cast<int64_t*>(out_q_slot2.data_ptr()),
        reinterpret_cast<int64_t*>(out_c_slot0.data_ptr()),
        reinterpret_cast<int64_t*>(out_c_slot1.data_ptr()),
        reinterpret_cast<int64_t*>(out_c_slot2.data_ptr()),
        reinterpret_cast<const int64_t*>(target_positions.data_ptr()),
        reinterpret_cast<const int32_t*>(target_query_start_loc.data_ptr()),
        idx_mapping.data_ptr(), idx_i64,
        reinterpret_cast<const int32_t*>(next_prefill_tokens.data_ptr()),
        reinterpret_cast<const float*>(in_temperature.data_ptr()),
        reinterpret_cast<const int64_t*>(in_seeds.data_ptr()),
        reinterpret_cast<const int32_t*>(bt0.data_ptr()), bt0.stride(0),
        reinterpret_cast<const int32_t*>(bt1.data_ptr()), bt1.stride(0),
        reinterpret_cast<const int32_t*>(bt2.data_ptr()), bt2.stride(0),
        block_size0, block_stride0, block_size1, block_stride1, block_size2, block_stride2,
        parallel_drafting_token_id, num_query_per_req, num_speculative_steps,
        max_num_reqs, max_num_tokens, max_model_len, num_reqs, sample_from_anchor, do_post_update,
        has_aux ? reinterpret_cast<const uint16_t*>(aux0->data_ptr()) : nullptr,
        has_aux ? reinterpret_cast<const uint16_t*>(aux1->data_ptr()) : nullptr,
        has_aux ? reinterpret_cast<const uint16_t*>(aux2->data_ptr()) : nullptr,
        has_aux ? reinterpret_cast<uint16_t*>(aux_staging->data_ptr()) : nullptr,
        has_aux ? num_aux_rows : 0, aux_h
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor prepare_target_step_fused(
    c10::optional<torch::Tensor> draft_tokens_in,
    torch::Tensor req_draft_tokens,
    c10::optional<torch::Tensor> is_padding,
    int num_tokens, int num_tokens_after_padding,
    torch::Tensor input_ids,
    torch::Tensor pos,
    torch::Tensor seq_lens,
    torch::Tensor idx_mapping,
    torch::Tensor query_start_loc,
    torch::Tensor cu_num_logits,
    torch::Tensor num_computed_tokens,
    torch::Tensor prefill_len,
    torch::Tensor last_sampled_tokens,
    c10::optional<torch::Tensor> expanded_idx_mapping_out,
    c10::optional<torch::Tensor> expanded_local_pos_out,
    int total_num_logits,
    int num_new_sampled,
    torch::Tensor src_bt_ptrs,
    torch::Tensor dst_bt_ptrs,
    torch::Tensor bt_strides,
    torch::Tensor num_blocks,
    torch::Tensor sliding_window_reach,
    torch::Tensor block_sizes,
    torch::Tensor slot_mapping_enabled,
    torch::Tensor slot_mappings,
    int num_groups, int num_rows, int64_t pad_id, bool mask_sliding_window,
    int64_t stream_ptr,
    c10::optional<torch::Tensor> qsl_dst_opt
) {
    const c10::cuda::CUDAGuard dg(input_ids.device());
    const int num_reqs = static_cast<int>(idx_mapping.size(0));
    const int max_num_reqs = static_cast<int>(seq_lens.size(0));
    const int max_num_tokens = static_cast<int>(slot_mappings.size(1));
    auto logits_indices = torch::empty({total_num_logits}, input_ids.options().dtype(torch::kInt64));
    const bool do_expand = expanded_idx_mapping_out.has_value() && expanded_local_pos_out.has_value();
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(input_ids.get_device()).stream();
    const int grid_y = (num_rows > num_reqs + 1) ? num_rows : (num_reqs + 1);
    const bool idx_i64 = (idx_mapping.scalar_type() == torch::kInt64);
    const bool ls_i64  = (last_sampled_tokens.scalar_type() == torch::kInt64);
    int32_t* qsl_dst_p = qsl_dst_opt.has_value() ? reinterpret_cast<int32_t*>(qsl_dst_opt->data_ptr()) : nullptr;
    const int qsl_dst_len = qsl_dst_opt.has_value() ? static_cast<int>(qsl_dst_opt->numel()) : 0;

    verify_seam::prepare_target_step_fused_kernel<<<dim3(num_groups + 1, grid_y), 256, 0, st>>>(
        draft_tokens_in.has_value() ? reinterpret_cast<const int64_t*>(draft_tokens_in->data_ptr()) : nullptr,
        draft_tokens_in.has_value() ? draft_tokens_in->stride(0) : 0,
        draft_tokens_in.has_value() ? static_cast<int>(draft_tokens_in->size(1)) : 0,
        reinterpret_cast<int64_t*>(req_draft_tokens.data_ptr()), req_draft_tokens.stride(0),
        is_padding.has_value() ? reinterpret_cast<bool*>(is_padding->data_ptr()) : nullptr,
        num_tokens, num_tokens_after_padding,
        reinterpret_cast<int32_t*>(input_ids.data_ptr()),
        reinterpret_cast<int64_t*>(pos.data_ptr()),
        reinterpret_cast<int32_t*>(seq_lens.data_ptr()),
        do_expand ? expanded_idx_mapping_out->data_ptr() : nullptr, idx_i64,
        do_expand ? reinterpret_cast<int32_t*>(expanded_local_pos_out->data_ptr()) : nullptr,
        reinterpret_cast<int64_t*>(logits_indices.data_ptr()),
        idx_mapping.data_ptr(),
        reinterpret_cast<const int32_t*>(query_start_loc.data_ptr()),
        qsl_dst_p, qsl_dst_len,
        reinterpret_cast<const int32_t*>(cu_num_logits.data_ptr()),
        reinterpret_cast<const int32_t*>(num_computed_tokens.data_ptr()),
        reinterpret_cast<const int32_t*>(prefill_len.data_ptr()),
        last_sampled_tokens.data_ptr(), ls_i64,
        num_reqs, max_num_reqs, num_new_sampled, do_expand,
        reinterpret_cast<const uint64_t*>(src_bt_ptrs.data_ptr()),
        reinterpret_cast<const uint64_t*>(dst_bt_ptrs.data_ptr()),
        reinterpret_cast<const int64_t*>(bt_strides.data_ptr()),
        reinterpret_cast<const int32_t*>(num_blocks.data_ptr()), num_blocks.stride(0),
        reinterpret_cast<const int32_t*>(sliding_window_reach.data_ptr()),
        reinterpret_cast<const int32_t*>(block_sizes.data_ptr()),
        reinterpret_cast<const bool*>(slot_mapping_enabled.data_ptr()),
        reinterpret_cast<int64_t*>(slot_mappings.data_ptr()), slot_mappings.stride(0),
        num_groups, num_rows, max_num_tokens, pad_id, mask_sliding_window
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits_indices;
}

void fused_multi_group_decode_meta(
    torch::Tensor query_start_loc,
    torch::Tensor seq_lens,
    c10::optional<torch::Tensor> positions,
    int num_reqs, int num_tokens, int num_actual_tokens, int max_decode_len,
    // SWA lists
    std::vector<torch::Tensor> swa_slot_mappings,
    std::vector<torch::Tensor> swa_block_tables,
    std::vector<c10::optional<torch::Tensor>> swa_replay_starts,
    std::vector<c10::optional<torch::Tensor>> swa_out_t2rs,
    std::vector<c10::optional<torch::Tensor>> swa_out_valids,
    std::vector<torch::Tensor> swa_out_indices,
    std::vector<torch::Tensor> swa_out_lens,
    std::vector<int64_t> swa_windows,
    std::vector<int64_t> swa_index_widths,
    std::vector<int64_t> swa_block_sizes,
    std::vector<int64_t> swa_noncausals,
    // Ring lists
    std::vector<torch::Tensor> ring_block_tables,
    std::vector<c10::optional<torch::Tensor>> ring_out_t2rs,
    std::vector<torch::Tensor> ring_out_slots,
    std::vector<int64_t> ring_capacities,
    // Compressed / Indexer lists
    std::vector<torch::Tensor> comp_slot_ins,
    std::vector<torch::Tensor> comp_block_tables,
    std::vector<c10::optional<torch::Tensor>> comp_out_t2rs,
    std::vector<c10::optional<torch::Tensor>> comp_out_slots,
    std::vector<c10::optional<torch::Tensor>> comp_out_idx_seqls,
    std::vector<int64_t> comp_ratios,
    std::vector<int64_t> comp_block_sizes,
    std::vector<int64_t> comp_clamp_bts,
    int64_t stream_ptr,
    std::vector<c10::optional<torch::Tensor>> comp_out_cand_rls,
    std::vector<c10::optional<torch::Tensor>> comp_out_cand_ris
) {
    const c10::cuda::CUDAGuard dg(query_start_loc.device());
    const int n_swa  = static_cast<int>(swa_slot_mappings.size());
    const int n_ring = static_cast<int>(ring_block_tables.size());
    const int n_comp = static_cast<int>(comp_block_tables.size());
    TORCH_CHECK(n_swa <= verify_seam::MAX_META_SWA && n_ring <= verify_seam::MAX_META_RING && n_comp <= verify_seam::MAX_META_COMP,
                "fused_multi_group_decode_meta: too many groups");

    verify_seam::MultiGroupMetaArgs A{};
    A.query_start_loc   = reinterpret_cast<const int32_t*>(query_start_loc.data_ptr());
    A.seq_lens          = reinterpret_cast<const int32_t*>(seq_lens.data_ptr());
    A.positions         = positions.has_value() ? reinterpret_cast<const int64_t*>(positions->data_ptr()) : nullptr;
    A.num_reqs          = num_reqs;
    A.num_tokens        = num_tokens;
    A.num_actual_tokens = num_actual_tokens;
    A.max_decode_len    = max_decode_len;
    A.n_swa = n_swa; A.n_ring = n_ring; A.n_comp = n_comp;

    for (int g = 0; g < n_swa; ++g) {
        A.swa_slot_mapping[g]  = reinterpret_cast<const int64_t*>(swa_slot_mappings[g].data_ptr());
        A.swa_block_table[g]   = reinterpret_cast<const int32_t*>(swa_block_tables[g].data_ptr());
        A.swa_bt_stride[g]     = swa_block_tables[g].stride(0);
        A.swa_replay_start[g]  = swa_replay_starts[g].has_value() ? reinterpret_cast<const int32_t*>(swa_replay_starts[g]->data_ptr()) : nullptr;
        A.swa_out_t2r[g]       = swa_out_t2rs[g].has_value() ? reinterpret_cast<int32_t*>(swa_out_t2rs[g]->data_ptr()) : nullptr;
        A.swa_out_valid[g]     = swa_out_valids[g].has_value() ? reinterpret_cast<bool*>(swa_out_valids[g]->data_ptr()) : nullptr;
        A.swa_out_indices[g]   = reinterpret_cast<int32_t*>(swa_out_indices[g].data_ptr());
        A.swa_indices_stride[g]= swa_out_indices[g].stride(0);
        A.swa_out_lens[g]      = reinterpret_cast<int32_t*>(swa_out_lens[g].data_ptr());
        A.swa_lens_cap[g]      = static_cast<int32_t>(swa_out_lens[g].numel());
        A.swa_window[g]        = static_cast<int32_t>(swa_windows[g]);
        A.swa_index_width[g]   = static_cast<int32_t>(swa_index_widths[g]);
        A.swa_block_size[g]    = static_cast<int32_t>(swa_block_sizes[g]);
        A.swa_noncausal[g]     = static_cast<int32_t>(swa_noncausals[g]);
    }
    for (int r = 0; r < n_ring; ++r) {
        A.ring_block_table[r] = reinterpret_cast<const int32_t*>(ring_block_tables[r].data_ptr());
        A.ring_bt_stride[r]   = ring_block_tables[r].stride(0);
        A.ring_out_t2r[r]     = ring_out_t2rs[r].has_value() ? reinterpret_cast<int32_t*>(ring_out_t2rs[r]->data_ptr()) : nullptr;
        A.ring_out_slot[r]    = reinterpret_cast<int64_t*>(ring_out_slots[r].data_ptr());
        A.ring_capacity[r]    = static_cast<int32_t>(ring_capacities[r]);
    }
    for (int c = 0; c < n_comp; ++c) {
        A.comp_slot_in[c]      = reinterpret_cast<const int64_t*>(comp_slot_ins[c].data_ptr());
        A.comp_block_table[c]  = reinterpret_cast<int32_t*>(comp_block_tables[c].data_ptr());
        A.comp_bt_stride[c]    = comp_block_tables[c].stride(0);
        A.comp_bt_rows[c]      = static_cast<int32_t>(comp_block_tables[c].size(0));
        A.comp_out_t2r[c]      = comp_out_t2rs[c].has_value() ? reinterpret_cast<int32_t*>(comp_out_t2rs[c]->data_ptr()) : nullptr;
        A.comp_out_slot[c]     = comp_out_slots[c].has_value() ? reinterpret_cast<int64_t*>(comp_out_slots[c]->data_ptr()) : nullptr;
        A.comp_out_idx_seql[c] = comp_out_idx_seqls[c].has_value() ? reinterpret_cast<int32_t*>(comp_out_idx_seqls[c]->data_ptr()) : nullptr;
        A.comp_out_cand_rl[c]  = (c < static_cast<int>(comp_out_cand_rls.size()) && comp_out_cand_rls[c].has_value())
                               ? reinterpret_cast<int32_t*>(comp_out_cand_rls[c]->data_ptr()) : nullptr;
        A.comp_out_cand_ri[c]  = (c < static_cast<int>(comp_out_cand_ris.size()) && comp_out_cand_ris[c].has_value())
                               ? reinterpret_cast<int32_t*>(comp_out_cand_ris[c]->data_ptr()) : nullptr;
        A.comp_ratio[c]        = static_cast<int32_t>(comp_ratios[c]);
        A.comp_block_size[c]   = static_cast<int32_t>(comp_block_sizes[c]);
        A.comp_clamp_bt[c]     = static_cast<int32_t>(comp_clamp_bts[c]);
    }

    const int total_ctas = n_swa * num_tokens + n_ring + n_comp;
    if (total_ctas == 0) return;
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(query_start_loc.get_device()).stream();
    verify_seam::fused_multi_group_decode_meta_kernel<<<total_ctas, 256, 0, st>>>(A);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> fused_engram_hash_with_mask(
    torch::Tensor input_ids,
    torch::Tensor token_map,
    torch::Tensor positions,
    torch::Tensor query_start_loc,
    torch::Tensor multipliers,
    torch::Tensor primes,
    torch::Tensor offsets,
    torch::Tensor lookback_token_ids,
    int64_t pad_id,
    int64_t dead_id,
    int64_t sentinel_id,
    int64_t stream_ptr
) {
    const c10::cuda::CUDAGuard dg(input_ids.device());
    const int num_tokens = static_cast<int>(input_ids.size(0));
    const int num_layers = static_cast<int>(multipliers.size(0));
    const int max_ngram  = static_cast<int>(multipliers.size(1));
    const int num_heads  = static_cast<int>(primes.size(-1));
    const int num_q_rows = static_cast<int>(query_start_loc.numel() - 1);
    const int lb_depth   = static_cast<int>(lookback_token_ids.size(1));
    auto out_hashes = torch::empty({num_tokens, num_layers, (max_ngram - 1) * num_heads}, input_ids.options().dtype(torch::kInt32));
    auto out_mask   = torch::empty({num_tokens}, input_ids.options().dtype(torch::kBool));
    if (num_tokens == 0) return {out_hashes, out_mask};
    cudaStream_t st = stream_ptr ? reinterpret_cast<cudaStream_t>(stream_ptr)
                                 : c10::cuda::getCurrentCUDAStream(input_ids.get_device()).stream();
    verify_seam::fused_engram_hash_with_mask_kernel<<<dim3(num_tokens, num_layers), 32, 0, st>>>(
        reinterpret_cast<const int32_t*>(input_ids.data_ptr()),
        reinterpret_cast<const int32_t*>(token_map.data_ptr()),
        reinterpret_cast<const int64_t*>(positions.data_ptr()),
        reinterpret_cast<const int32_t*>(query_start_loc.data_ptr()),
        reinterpret_cast<const int64_t*>(multipliers.data_ptr()),
        reinterpret_cast<const int64_t*>(primes.data_ptr()),
        reinterpret_cast<const int64_t*>(offsets.data_ptr()),
        reinterpret_cast<const int32_t*>(lookback_token_ids.data_ptr()),
        lookback_token_ids.stride(0), lookback_token_ids.stride(1),
        reinterpret_cast<int32_t*>(out_hashes.data_ptr()),
        reinterpret_cast<bool*>(out_mask.data_ptr()),
        num_tokens, num_layers, num_q_rows, max_ngram, num_heads, lb_depth,
        static_cast<int32_t>(pad_id), static_cast<int32_t>(dead_id), static_cast<int32_t>(sentinel_id)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_hashes, out_mask};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mhc_post_collapse_rmsnorm", &mhc_post_collapse_rmsnorm,
          "1-kernel Target L39 tail: mHC post + HC collapse + RMSNorm (+ optional gather)");
    m.def("post_update_and_dflash_prep_3grp", &post_update_and_dflash_prep_3grp,
          "1-kernel Verify->Draft seam: _post_update + prepare_dflash_inputs_3grp + 3x5120 aux cat");
    m.def("prepare_target_step_fused", &prepare_target_step_fused,
          "1-kernel Draft->Target seam: draft_tokens write + is_padding + prepare_decode_batch_meta + gather_bt_and_slots",
          py::arg("draft_tokens_in"), py::arg("req_draft_tokens"),
          py::arg("is_padding"), py::arg("num_tokens"), py::arg("num_tokens_after_padding"),
          py::arg("input_ids"), py::arg("pos"), py::arg("seq_lens"),
          py::arg("idx_mapping"), py::arg("query_start_loc"), py::arg("cu_num_logits"),
          py::arg("num_computed_tokens"), py::arg("prefill_len"), py::arg("last_sampled_tokens"),
          py::arg("expanded_idx_mapping_out"), py::arg("expanded_local_pos_out"),
          py::arg("total_num_logits"), py::arg("num_new_sampled"),
          py::arg("src_bt_ptrs"), py::arg("dst_bt_ptrs"), py::arg("bt_strides"),
          py::arg("num_blocks"), py::arg("sliding_window_reach"), py::arg("block_sizes"),
          py::arg("slot_mapping_enabled"), py::arg("slot_mappings"),
          py::arg("num_groups"), py::arg("num_rows"), py::arg("pad_id"),
          py::arg("mask_sliding_window"), py::arg("stream_ptr"),
          py::arg("qsl_dst_opt") = c10::nullopt);
    m.def("fused_multi_group_decode_meta", &fused_multi_group_decode_meta,
          "1-kernel multi-group decode metadata builder (SWA causal/non-causal + Ring + Compressed/Indexer)",
          py::arg("query_start_loc"), py::arg("seq_lens"), py::arg("positions"),
          py::arg("num_reqs"), py::arg("num_tokens"), py::arg("num_actual_tokens"), py::arg("max_decode_len"),
          py::arg("swa_slot_mappings"), py::arg("swa_block_tables"), py::arg("swa_replay_starts"),
          py::arg("swa_out_t2rs"), py::arg("swa_out_valids"), py::arg("swa_out_indices"), py::arg("swa_out_lens"),
          py::arg("swa_windows"), py::arg("swa_index_widths"), py::arg("swa_block_sizes"), py::arg("swa_noncausals"),
          py::arg("ring_block_tables"), py::arg("ring_out_t2rs"), py::arg("ring_out_slots"), py::arg("ring_capacities"),
          py::arg("comp_slot_ins"), py::arg("comp_block_tables"), py::arg("comp_out_t2rs"),
          py::arg("comp_out_slots"), py::arg("comp_out_idx_seqls"),
          py::arg("comp_ratios"), py::arg("comp_block_sizes"), py::arg("comp_clamp_bts"),
          py::arg("stream_ptr"),
          py::arg("comp_out_cand_rls") = std::vector<c10::optional<torch::Tensor>>{},
          py::arg("comp_out_cand_ris") = std::vector<c10::optional<torch::Tensor>>{});
    m.def("fused_engram_hash_with_mask", &fused_engram_hash_with_mask,
          "1-kernel Engram prologue: image_sentinel_mask + ~mask + lookback mask + n-gram hash");
}

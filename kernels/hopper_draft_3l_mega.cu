// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 DeepSeek-V4.1 Hopper Optimization Contributors
//
// Track P3-12: 1-Kernel Persistent 3-Layer Draft Megakernel (Hopper SM90a, 132 CTAs)
// for DeepSeek-V4.1-Flash-1214 DSpark Speculation (TP=4 and TP=8, M=1..8).
//
// Features:
//   - SINGLE kernel launch executes ALL 3 consecutive Draft layers (layers 40, 41, 42)
//   - ZERO grid_barrier() / cooperative launch (fine-grained release/relaxed-poll counters)
//   - SMEM-resident 4-stream mHC residual across all 3 layers (0 residual reads in main path)
//   - Native packed MXFP8 GEMV + Native Humming MXFP4 MoE (ZERO extra VRAM)
//   - Swizzled ldmatrix SWA Sparse MLA supporting 3 independent per-layer KV cache groups
//   - Dual-TP (TP=4 and TP=8) + Both single-GPU loopback AND real SXM NVSwitch multimem.st AR
//
// Low-level SM90a idioms adapted from Sequester-AG/ds41h (Apache-2.0, Copyright 2026
// Sequester AG) and BRRR (Apache-2.0, Copyright 2026 Fraser Price).

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>

#include "draft3l_common.cuh"
#include "draft3l_attn.cuh"
#include "draft3l_moe.cuh"

namespace draft3l {

// ============================================================================
// Top-Level Persistent 3-Layer Draft Megakernel (132 CTAs x 512 Threads)
//   ZERO grid_barrier()!
// ============================================================================
template <int SHAPE_TP, int COMM_TP, bool USE_MAILBOX, int MAX_MT>
__global__ void __launch_bounds__(BLOCK_THREADS, 1)
draft_3l_mega_kernel(const __grid_constant__ DraftLaunchParams LP_in) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    PersistentState<MAX_MT>& P = *reinterpret_cast<PersistentState<MAX_MT>*>(smem_raw);
    uint8_t* smem_scratch = smem_raw + SMEM_SCRATCH_OFF<MAX_MT>;

    const int c   = blockIdx.x;
    const int tid = threadIdx.x;

    // Copy __grid_constant__ LP_in & global workspace descriptor ONCE into SMEM (0 stack frame!)
    if (tid == 0) {
        P.lp = LP_in;
    }
    if (tid < static_cast<int>(sizeof(DraftWorkspace) / 4)) {
        reinterpret_cast<uint32_t*>(&P.ws)[tid] =
            reinterpret_cast<const uint32_t*>(LP_in.ws)[tid];
    }
    __syncthreads();

    if (tid == 0) {
        P.base_epoch = ld_rlx_gpu(P.ws.epoch + 0);
        if constexpr (USE_MAILBOX) {
            P.gen = ld_rlx_sys_u32(P.ws.stage_state + 0);
        } else {
            P.gen = 0u;
        }
    }
    prof_mark(P.lp.prof_ns, 0);

    // ---- Layer 0 Entry: Load init_res slice into SMEM-resident P.X[m][4][ncols] ----
    const int M = P.lp.M;
    int ftb, nt;
    cta_col_slice(c, ftb, nt);
    const int col0  = ftb * 16;
    const int ncols = nt * 16;
    const int vecs_per_row = ncols >> 3; // 4 or 6
    const int total_vecs   = M * vecs_per_row;

    if (tid < total_vecs) {
        const int m  = tid / vecs_per_row;
        const int c8 = (tid - m * vecs_per_row) * 8;
        if (P.lp.init_is_2d) {
            uint4 xv = ld_ca_v4(P.lp.init_res + (int64_t)m * HIDDEN + col0 + c8);
            #pragma unroll
            for (int j = 0; j < HC; ++j) {
                *reinterpret_cast<uint4*>(&P.X[m][j][c8]) = xv;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < HC; ++j) {
                uint4 xv = ld_ca_v4(P.lp.init_res + ((int64_t)m * HC + j) * HIDDEN + col0 + c8);
                *reinterpret_cast<uint4*>(&P.X[m][j][c8]) = xv;
            }
        }
    }
    __syncthreads();

    // Layer 0 entry seam (FOLD=false: pre_mix = [1, 0, 0, 0], writes res_l2 + collapsed + atomic sq_sum)
    seam_post_collapse_slice<false, MAX_MT>(
        P, M, c, col0, ncols, sq_sum_offset(P.base_epoch, 0), C_SQ_A, 0, true, false
    );
    prof_mark(P.lp.prof_ns, 1);

    // ---- Persistent 3-Layer Loop (ZERO grid_barrier() across ALL 3 layers!) ----
    #pragma unroll 1
    for (int li = 0; li < NUM_DRAFT_LAYERS; ++li) {
        const uint32_t epoch = P.base_epoch + static_cast<uint32_t>(li) + 1u;

        // Load current layer's DraftLayerDesc ONCE into SMEM (coalesced 32-bit copy, ~20 ns!)
        if (tid < static_cast<int>(sizeof(DraftLayerDesc) / 4)) {
            reinterpret_cast<uint32_t*>(&P.L)[tid] =
                reinterpret_cast<const uint32_t*>(P.lp.layers + li)[tid];
        }
        __syncthreads();

        // Stage 1A: 112-CTA wqa_wkv (CTAs 112..131 immediately advance to Stage 1B!)
        stage_wqa_wkv<MAX_MT>(P, smem_scratch, li, epoch);
        prof_mark(P.lp.prof_ns, 2 + li * 12 + 0);

        // Stage 1B: 128-CTA fused q_norm+wq_b+Q-RoPE || 3-CTA kv_norm+V4-KV-insert
        stage_wqb_and_kv_insert<SHAPE_TP, MAX_MT>(P, smem_scratch, li, epoch);
        prof_mark(P.lp.prof_ns, 2 + li * 12 + 1);

        // Stage 2: Swizzled ldmatrix SWA Sparse MLA (+ Pre-Parked Merge) || Off-path 40-CTA hc_attn_fn + Sinkhorn
        const int mla_info = stage_swa_mla_and_hca<SHAPE_TP, MAX_MT>(P, smem_scratch, li, epoch);
        prof_mark(P.lp.prof_ns, 2 + li * 12 + 2);

        // Stage 3: Grouped wo_a (Fused Merge for TP=8 M=1 S<=576; Pre-Parked Merge64 for TP=4!) -> wo_b + AR #1 + Seam
        stage_attn_back_and_ffn_seam<SHAPE_TP, COMM_TP, USE_MAILBOX, MAX_MT>(
            P, smem_scratch, li, mla_info, epoch
        );

        // Stage 4A: Router+Top3 || sh_w13 || Off-path hc_ffn_fn (+Sinkhorn)
        stage_moe_4a<SHAPE_TP, MAX_MT>(P, smem_scratch, li, epoch);

        // Stage 4B: High-MLP 32-Row Native Humming MXFP4 w13 + Inline SwiGLU (1-wave, 0 spills!)
        stage_moe_4b_w13<SHAPE_TP, MAX_MT>(P, smem_scratch, li, epoch);

        // Stage 4C: 15-Warp Preloaded sh_w2 + Humming w2+finalize + AR #2 + Next Seam / Epilogue
        stage_moe_back_and_seam<SHAPE_TP, COMM_TP, USE_MAILBOX, MAX_MT>(
            P, smem_scratch, li, epoch
        );
    }

    // ---- Advance monotonic epoch & Lamport generation ONCE at kernel exit ----
    if (c == 0 && tid == 0) {
        st_rlx_gpu(P.ws.epoch + 0, P.base_epoch + static_cast<uint32_t>(NUM_DRAFT_LAYERS));
        if constexpr (USE_MAILBOX) {
            const uint32_t g_end = P.gen;
            st_rel_sys_u32(P.ws.stage_state + 0, g_end);
            st_rel_sys_u32(P.ws.stage_state + 1, (g_end + static_cast<uint32_t>(LAMPORT_GENS - 1)) % static_cast<uint32_t>(LAMPORT_GENS));
        }
    }
}

// ============================================================================
// Host Dynamic Shared-Memory Attribute Config & Launch Helper
// ============================================================================
template <int SHAPE_TP, int COMM_TP, bool USE_MAILBOX, int MAX_MT>
static void launch_draft_3l_impl(const DraftLaunchParams& LP, cudaStream_t stream) {
    static bool attr_set = false;
    constexpr int smem_bytes = DRAFT3L_SMEM_BYTES<MAX_MT>;
    if (!attr_set) {
        cudaError_t err = cudaFuncSetAttribute(
            draft_3l_mega_kernel<SHAPE_TP, COMM_TP, USE_MAILBOX, MAX_MT>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes
        );
        TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
        attr_set = true;
    }
    draft_3l_mega_kernel<SHAPE_TP, COMM_TP, USE_MAILBOX, MAX_MT>
        <<<GRID_CTAS, BLOCK_THREADS, smem_bytes, stream>>>(LP);
}

// ============================================================================
// PyBind11 Host API: pack_workspace, pack_layer_descs, run_draft_3l
// ============================================================================
torch::Tensor pack_workspace(
    torch::Tensor cnt,
    torch::Tensor epoch,
    torch::Tensor w13_cursor,
    torch::Tensor arrived_w13,
    torch::Tensor arrived_woa,
    torch::Tensor arrived_sh13,
    torch::Tensor mla_arrived,
    torch::Tensor collapsed,
    torch::Tensor res_l2,
    torch::Tensor sq_part,
    torch::Tensor q_sq,
    torch::Tensor kv_sq,
    torch::Tensor mix_part,
    torch::Tensor post_a,
    torch::Tensor comb_a,
    torch::Tensor pre_a,
    torch::Tensor post_f,
    torch::Tensor comb_f,
    torch::Tensor pre_f,
    torch::Tensor qr_kv,
    torch::Tensor q,
    torch::Tensor mla_part,
    torch::Tensor mla_stats,
    torch::Tensor attn_out,
    torch::Tensor wo_a_part,
    torch::Tensor wo_a_out,
    torch::Tensor router_part,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor route_rec,
    torch::Tensor sh_gu_part,
    torch::Tensor sh_gu,
    torch::Tensor inter13_splits,
    torch::Tensor inter_out,
    c10::optional<torch::Tensor> mailbox_local,
    int64_t mailbox_multicast,
    c10::optional<torch::Tensor> stage_state,
    int rank,
    int capacity_m
) {
    DraftWorkspace ws{};
    ws.cnt            = reinterpret_cast<uint32_t*>(cnt.data_ptr());
    ws.epoch          = reinterpret_cast<uint32_t*>(epoch.data_ptr());
    ws.w13_cursor     = reinterpret_cast<uint32_t*>(w13_cursor.data_ptr());
    ws.arrived_w13    = reinterpret_cast<uint32_t*>(arrived_w13.data_ptr());
    ws.arrived_woa    = reinterpret_cast<uint32_t*>(arrived_woa.data_ptr());
    ws.arrived_sh13   = reinterpret_cast<uint32_t*>(arrived_sh13.data_ptr());
    ws.mla_arrived    = reinterpret_cast<uint32_t*>(mla_arrived.data_ptr());
    ws.collapsed      = reinterpret_cast<uint16_t*>(collapsed.data_ptr());
    ws.res_l2         = reinterpret_cast<uint16_t*>(res_l2.data_ptr());
    ws.sq_part        = reinterpret_cast<float*>(sq_part.data_ptr());
    ws.q_sq           = reinterpret_cast<float*>(q_sq.data_ptr());
    ws.kv_sq          = reinterpret_cast<float*>(kv_sq.data_ptr());
    ws.mix_part       = reinterpret_cast<float*>(mix_part.data_ptr());
    ws.post_a         = reinterpret_cast<float*>(post_a.data_ptr());
    ws.comb_a         = reinterpret_cast<float*>(comb_a.data_ptr());
    ws.pre_a          = reinterpret_cast<float*>(pre_a.data_ptr());
    ws.post_f         = reinterpret_cast<float*>(post_f.data_ptr());
    ws.comb_f         = reinterpret_cast<float*>(comb_f.data_ptr());
    ws.pre_f          = reinterpret_cast<float*>(pre_f.data_ptr());
    ws.qr_kv          = reinterpret_cast<uint16_t*>(qr_kv.data_ptr());
    ws.q              = reinterpret_cast<uint16_t*>(q.data_ptr());
    ws.mla_part       = reinterpret_cast<float*>(mla_part.data_ptr());
    ws.mla_stats      = reinterpret_cast<float*>(mla_stats.data_ptr());
    ws.attn_out       = reinterpret_cast<uint16_t*>(attn_out.data_ptr());
    ws.wo_a_part      = reinterpret_cast<float*>(wo_a_part.data_ptr());
    ws.wo_a_out       = reinterpret_cast<uint16_t*>(wo_a_out.data_ptr());
    ws.router_part    = reinterpret_cast<float*>(router_part.data_ptr());
    ws.topk_weights   = reinterpret_cast<float*>(topk_weights.data_ptr());
    ws.topk_ids       = reinterpret_cast<int32_t*>(topk_ids.data_ptr());
    ws.route_rec      = reinterpret_cast<DraftRouteRecord*>(route_rec.data_ptr());
    ws.sh_gu_part     = reinterpret_cast<float*>(sh_gu_part.data_ptr());
    ws.sh_gu          = reinterpret_cast<uint16_t*>(sh_gu.data_ptr());
    ws.inter13_splits = reinterpret_cast<float*>(inter13_splits.data_ptr());
    ws.inter_out      = reinterpret_cast<uint16_t*>(inter_out.data_ptr());
    ws.mailbox_local     = mailbox_local.has_value() ? reinterpret_cast<uint16_t*>(mailbox_local->data_ptr()) : nullptr;
    ws.mailbox_multicast = static_cast<uint64_t>(mailbox_multicast);
    ws.stage_state       = stage_state.has_value() ? reinterpret_cast<uint32_t*>(stage_state->data_ptr()) : nullptr;
    ws.rank              = rank;
    ws.capacity_m        = capacity_m;

    auto cpu_buf = torch::empty({static_cast<int64_t>(sizeof(DraftWorkspace))}, torch::kUInt8);
    std::memcpy(cpu_buf.data_ptr(), &ws, sizeof(DraftWorkspace));
    return cpu_buf.to(cnt.device());
}

torch::Tensor pack_layer_descs(std::vector<py::dict> layer_dicts, torch::Device device) {
    TORCH_CHECK(layer_dicts.size() == NUM_DRAFT_LAYERS,
                "Expected exactly 3 draft layer descriptors, got ", layer_dicts.size());
    std::vector<DraftLayerDesc> descs(NUM_DRAFT_LAYERS);

    auto get_t = [](const py::dict& d, const char* k) -> torch::Tensor {
        TORCH_CHECK(d.contains(k), "Missing layer desc key: ", k);
        return d[k].cast<torch::Tensor>();
    };
    auto get_opt_ptr = [](const py::dict& d, const char* k) -> const float* {
        if (!d.contains(k) || d[k].is_none()) return nullptr;
        return reinterpret_cast<const float*>(d[k].cast<torch::Tensor>().data_ptr());
    };

    for (int i = 0; i < NUM_DRAFT_LAYERS; ++i) {
        const auto& d = layer_dicts[i];
        DraftLayerDesc& L = descs[i];
        L.hc_attn_fn    = reinterpret_cast<const float*>(get_t(d, "hc_attn_fn").data_ptr());
        L.hc_attn_scale = reinterpret_cast<const float*>(get_t(d, "hc_attn_scale").data_ptr());
        L.hc_attn_base  = reinterpret_cast<const float*>(get_t(d, "hc_attn_base").data_ptr());
        L.attn_norm_w   = reinterpret_cast<const uint16_t*>(get_t(d, "attn_norm_w").data_ptr());
        L.wqa_wkv_w     = reinterpret_cast<const uint8_t*>(get_t(d, "wqa_wkv_w").data_ptr());
        L.wqa_wkv_s     = reinterpret_cast<const uint32_t*>(get_t(d, "wqa_wkv_s").data_ptr());
        L.q_norm_w      = reinterpret_cast<const uint16_t*>(get_t(d, "q_norm_w").data_ptr());
        L.kv_norm_w     = reinterpret_cast<const uint16_t*>(get_t(d, "kv_norm_w").data_ptr());
        L.wq_b_w        = reinterpret_cast<const uint8_t*>(get_t(d, "wq_b_w").data_ptr());
        L.wq_b_s        = reinterpret_cast<const uint32_t*>(get_t(d, "wq_b_s").data_ptr());
        L.attn_sink     = reinterpret_cast<const float*>(get_t(d, "attn_sink").data_ptr());
        auto cs         = get_t(d, "cos_sin");
        L.cos_sin        = reinterpret_cast<const float*>(cs.data_ptr());
        L.cos_sin_stride = static_cast<int>(cs.stride(0));
        L.wo_a_w        = reinterpret_cast<const uint8_t*>(get_t(d, "wo_a_w").data_ptr());
        L.wo_a_s        = reinterpret_cast<const uint32_t*>(get_t(d, "wo_a_s").data_ptr());
        L.wo_b_w        = reinterpret_cast<const uint8_t*>(get_t(d, "wo_b_w").data_ptr());
        L.wo_b_s        = reinterpret_cast<const uint32_t*>(get_t(d, "wo_b_s").data_ptr());
        auto kv         = get_t(d, "swa_kv_cache");
        L.swa_kv_cache    = reinterpret_cast<uint8_t*>(kv.data_ptr());
        L.swa_block_bytes = static_cast<int64_t>(kv.stride(0) * kv.element_size());
        L.swa_block_size  = d["swa_block_size"].cast<int>();
        L.hc_ffn_fn     = reinterpret_cast<const float*>(get_t(d, "hc_ffn_fn").data_ptr());
        L.hc_ffn_scale  = reinterpret_cast<const float*>(get_t(d, "hc_ffn_scale").data_ptr());
        L.hc_ffn_base   = reinterpret_cast<const float*>(get_t(d, "hc_ffn_base").data_ptr());
        L.ffn_norm_w    = reinterpret_cast<const uint16_t*>(get_t(d, "ffn_norm_w").data_ptr());
        L.router_w_pack = reinterpret_cast<const uint4*>(get_t(d, "router_w_pack").data_ptr());
        L.router_bias   = reinterpret_cast<const float*>(get_t(d, "router_bias").data_ptr());
        L.router_bias_vl = get_opt_ptr(d, "router_bias_vl");
        L.sh_w13_w      = reinterpret_cast<const uint8_t*>(get_t(d, "sh_w13_w").data_ptr());
        L.sh_w13_s      = reinterpret_cast<const uint32_t*>(get_t(d, "sh_w13_s").data_ptr());
        L.sh_w2_w       = reinterpret_cast<const uint8_t*>(get_t(d, "sh_w2_w").data_ptr());
        L.sh_w2_s       = reinterpret_cast<const uint32_t*>(get_t(d, "sh_w2_s").data_ptr());
        L.moe_w13       = reinterpret_cast<const int32_t*>(get_t(d, "moe_w13").data_ptr());
        L.moe_s13       = reinterpret_cast<const uint8_t*>(get_t(d, "moe_s13").data_ptr());
        L.moe_s13_2     = reinterpret_cast<const float*>(get_t(d, "moe_s13_2").data_ptr());
        L.moe_w2        = reinterpret_cast<const int32_t*>(get_t(d, "moe_w2").data_ptr());
        L.moe_s2        = reinterpret_cast<const uint8_t*>(get_t(d, "moe_s2").data_ptr());
        L.moe_s2_2      = reinterpret_cast<const float*>(get_t(d, "moe_s2_2").data_ptr());
    }

    auto cpu_buf = torch::empty({static_cast<int64_t>(sizeof(DraftLayerDesc) * NUM_DRAFT_LAYERS)}, torch::kUInt8);
    std::memcpy(cpu_buf.data_ptr(), descs.data(), sizeof(DraftLayerDesc) * NUM_DRAFT_LAYERS);
    return cpu_buf.to(device);
}

void run_draft_3l(
    torch::Tensor ws_buf,
    torch::Tensor layer_descs_buf,
    torch::Tensor init_res,
    torch::Tensor positions,
    c10::optional<torch::Tensor> input_ids,
    c10::optional<torch::Tensor> is_padding,
    std::vector<torch::Tensor> swa_slot_maps,
    std::vector<torch::Tensor> swa_indices_list,
    std::vector<torch::Tensor> swa_lens_list,
    int max_swa_len,
    torch::Tensor hidden_out,
    c10::optional<torch::Tensor> final_norm_w,
    int shape_tp,
    int comm_tp,
    bool use_mailbox,
    int64_t image_sentinel_lo,
    float routed_scaling_factor,
    float swiglu_limit,
    float rms_eps,
    float hc_eps,
    float norm_eps,
    int64_t stream_ptr,
    c10::optional<torch::Tensor> prof_ns = c10::nullopt
) {
    const int M = static_cast<int>(init_res.size(0));
    TORCH_CHECK(M >= 1 && M <= MAX_M, "M must be in [1, ", MAX_M, "], got ", M);
    TORCH_CHECK(shape_tp == 4 || shape_tp == 8, "shape_tp must be 4 or 8, got ", shape_tp);
    TORCH_CHECK(swa_slot_maps.size() == NUM_DRAFT_LAYERS &&
                swa_indices_list.size() == NUM_DRAFT_LAYERS &&
                swa_lens_list.size() == NUM_DRAFT_LAYERS,
                "Expected 3 per-layer SWA metadata tensors");

    DraftLaunchParams LP{};
    LP.ws         = reinterpret_cast<const DraftWorkspace*>(ws_buf.data_ptr());
    LP.layers     = reinterpret_cast<const DraftLayerDesc*>(layer_descs_buf.data_ptr());
    LP.M          = M;
    LP.init_is_2d = (init_res.dim() == 2);
    LP.init_res   = reinterpret_cast<const uint16_t*>(init_res.data_ptr());
    LP.positions  = reinterpret_cast<const int64_t*>(positions.data_ptr());
    if (input_ids.has_value()) {
        LP.input_ids     = reinterpret_cast<const int32_t*>(input_ids->data_ptr());
        LP.input_ids_i64 = (input_ids->scalar_type() == torch::kInt64);
    } else {
        LP.input_ids     = nullptr;
        LP.input_ids_i64 = false;
    }
    LP.is_padding = is_padding.has_value() ? reinterpret_cast<const bool*>(is_padding->data_ptr()) : nullptr;

    for (int i = 0; i < NUM_DRAFT_LAYERS; ++i) {
        LP.swa_slot_map[i] = reinterpret_cast<const int64_t*>(swa_slot_maps[i].data_ptr());
        LP.swa_indices[i]  = reinterpret_cast<const int32_t*>(swa_indices_list[i].data_ptr());
        LP.swa_stride[i]   = static_cast<int>(swa_indices_list[i].stride(0));
        LP.swa_lens[i]     = reinterpret_cast<const int32_t*>(swa_lens_list[i].data_ptr());
    }
    LP.max_swa_len           = max_swa_len;
    LP.image_sentinel_lo     = image_sentinel_lo;
    LP.routed_scaling_factor = routed_scaling_factor;
    LP.swiglu_limit          = swiglu_limit;
    LP.rms_eps               = rms_eps;
    LP.hc_eps                = hc_eps;
    LP.norm_eps              = norm_eps;
    LP.hidden_out            = reinterpret_cast<uint16_t*>(hidden_out.data_ptr());
    LP.final_norm_w          = final_norm_w.has_value()
                               ? reinterpret_cast<const uint16_t*>(final_norm_w->data_ptr())
                               : nullptr;
    LP.prof_ns               = prof_ns.has_value()
                               ? reinterpret_cast<uint64_t*>(prof_ns->data_ptr())
                               : nullptr;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (!use_mailbox) {
        if (shape_tp == 4) {
            if (M == 1) launch_draft_3l_impl<4, 1, false, 1>(LP, stream);
            else        launch_draft_3l_impl<4, 1, false, 8>(LP, stream);
        } else {
            if (M == 1) launch_draft_3l_impl<8, 1, false, 1>(LP, stream);
            else        launch_draft_3l_impl<8, 1, false, 8>(LP, stream);
        }
    } else {
        TORCH_CHECK(comm_tp == shape_tp, "Production mailbox mode requires comm_tp == shape_tp (4 or 8)");
        if (shape_tp == 4) {
            if (M == 1) launch_draft_3l_impl<4, 4, true, 1>(LP, stream);
            else        launch_draft_3l_impl<4, 4, true, 8>(LP, stream);
        } else {
            if (M == 1) launch_draft_3l_impl<8, 8, true, 1>(LP, stream);
            else        launch_draft_3l_impl<8, 8, true, 8>(LP, stream);
        }
    }
}

} // namespace draft3l

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_workspace", &draft3l::pack_workspace, "Pack DraftWorkspace struct onto GPU");
    m.def("pack_layer_descs", &draft3l::pack_layer_descs, "Pack 3 DraftLayerDesc structs onto GPU");
    m.def("run_draft_3l", &draft3l::run_draft_3l, "Run 1-kernel persistent 3-layer Draft megakernel",
          py::arg("ws_buf"), py::arg("layer_descs_buf"), py::arg("init_res"), py::arg("positions"),
          py::arg("input_ids"), py::arg("is_padding"),
          py::arg("swa_slot_maps"), py::arg("swa_indices_list"), py::arg("swa_lens_list"),
          py::arg("max_swa_len"), py::arg("hidden_out"), py::arg("final_norm_w"),
          py::arg("shape_tp"), py::arg("comm_tp"), py::arg("use_mailbox"),
          py::arg("image_sentinel_lo"), py::arg("routed_scaling_factor"), py::arg("swiglu_limit"),
          py::arg("rms_eps"), py::arg("hc_eps"), py::arg("norm_eps"), py::arg("stream_ptr"),
          py::arg("prof_ns") = py::none());
    m.attr("GRID_CTAS")          = draft3l::GRID_CTAS;
    m.attr("BLOCK_THREADS")      = draft3l::BLOCK_THREADS;
    m.attr("NUM_DRAFT_LAYERS")   = draft3l::NUM_DRAFT_LAYERS;
    m.attr("MAX_M")              = draft3l::MAX_M;
    m.attr("MAX_ROUTES")         = draft3l::MAX_ROUTES;
    m.attr("MAX_MLA_SPLITS")     = draft3l::MAX_MLA_SPLITS;
    m.attr("ROUTE_RECORD_BYTES") = static_cast<int>(sizeof(draft3l::DraftRouteRecord));
}

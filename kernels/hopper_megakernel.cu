#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>

#include "mega/mega_common.cuh"
#include "mega/mega_seam.cuh"
#include "mega/mega_attn.cuh"
#include "mega/mega_moe.cuh"

using namespace mega;

namespace {

constexpr int EPILOGUE_NONE           = 0; // Segment stopped at FLAG_STOP_AFTER_FRONT (index-source handoff)
constexpr int EPILOGUE_SETTLE_POST    = 1; // Settle Lamport AR + mHC Post before Engram L01 / L14
constexpr int EPILOGUE_FINAL_COLLAPSE = 2; // Final Lamport AR + mHC Post + Optional Aux/MTP + Collapse + Optional Norm

struct LaunchParams {
    const MegaWorkspace* ws;
    const MegaLayerDesc* layers;
    int num_layers;
    int M;
    int epilogue_mode;
    const uint16_t* init_res;      // nullable: used if layer 0 has !FLAG_FOLD_ATTN_SEAM
    const float*    init_pre;      // nullable: nullptr -> identity [1,0,0,0] (L00 / D0)
    const int64_t*  positions;     // [M] i64
    const int32_t*  input_ids;     // nullable [M] i32 or i64
    bool            input_ids_i64;
    const bool*     is_padding;    // nullable [M] bool
    // Dynamic per-segment KV metadata & index-source handoff overrides (100% CUDA-graph native!)
    const int64_t*  seg_swa_slot_map;
    const int32_t*  seg_swa_indices;
    int             seg_swa_stride;
    const int32_t*  seg_swa_lens;
    const int32_t*  seg_cmp_indices;
    int             seg_cmp_stride;
    const int32_t*  seg_cmp_lens;
    uint16_t*       handoff_normed;
    uint16_t*       handoff_qr;
    uint16_t*       handoff_q;
    int64_t         image_sentinel_lo;
    float           routed_scaling_factor;
    float           swiglu_limit;
    float           rms_eps;
    float           hc_eps;
    float           norm_eps;
    uint16_t*       ep_hidden_out; // nullable [M, 5120] bf16 (EPILOGUE_FINAL_COLLAPSE)
    uint16_t*       ep_res_out;    // nullable [M, 4, 5120] bf16 (EPILOGUE_SETTLE_POST)
    float*          ep_pre_out;    // nullable [M, 4] f32 (EPILOGUE_SETTLE_POST)
    uint16_t*       ep_aux_out;    // nullable [M, 5120] bf16 (EPILOGUE_SETTLE_POST / FINAL_COLLAPSE)
    uint16_t*       ep_mtp_out;    // nullable [M, 4, 5120] bf16 (EPILOGUE_FINAL_COLLAPSE)
    const uint16_t* final_norm_w;  // nullable [5120] bf16 (nullptr -> Draft pre-norm collapse)
};

// ============================================================================
// Master Persistent Multi-Layer Megakernel (396 CTAs x 256 threads, <= 56 KB SMEM)
//
//   Ping-Pong Slot Invariant (100% static, zero cross-segment state bugs!):
//     - Before Layer i Attn Seam: active state is ALWAYS in ping slot 0
//       (`ws.res_ping[0], ws.post_ping[0], ws.comb_ping[0], ws.pre_ping[0]`),
//       OR `P.init_res / P.init_pre` when i == 0 && !FLAG_FOLD_ATTN_SEAM.
//     - Attn Seam writes `ws.res_ping[1]`; Attn Front computes mHC into ping slot 1.
//     - If `FLAG_STOP_AFTER_FRONT`: exits cleanly here with ping slot 1 active!
//     - If `FLAG_START_AT_BACK`: resumes directly at SparseMLA (reading `L.q_out`),
//       then Attn Back -> FFN Seam reads ping slot 1, writes ping slot 0 ->
//       MoE computes mHC into ping slot 0 & publishes via NVSwitch `multimem.st`!
//     - Next layer i+1 starts immediately at Attn Seam (ZERO barrier between MoE 4f & Seam!)
// ============================================================================
template <int SHAPE_TP, int COMM_TP, int E, int TOP_K, int X_TILES, bool USE_MAILBOX>
__global__ void __launch_bounds__(BLOCK_THREADS, 3)
mega_run_layers_kernel(LaunchParams P) {
    extern __shared__ uint8_t smem[];
    const MegaWorkspace& ws = *P.ws;
    const int M = P.M;

    // Monotonic barrier sense stored in ws.bar[32] -> ZERO cudaMemset between launches!
    uint32_t sense = ld_volatile_u32(ws.bar + 32);
    // AllReduceMHC Lamport stage_state[0] = NEXT_STAGE (0, 1, 2)
    uint32_t gen = 0u;
    if constexpr (USE_MAILBOX) {
        gen = ld_volatile_u32(ws.stage_state + 0);
    }

    for (int li = 0; li < P.num_layers; ++li) {
        const MegaLayerDesc& L = P.layers[li];
        const int fl = L.flags;
        const bool start_at_back    = (fl & FLAG_START_AT_BACK) != 0;
        const bool stop_after_front = (fl & FLAG_STOP_AFTER_FRONT) != 0;
        const bool fold_attn_seam   = (fl & FLAG_FOLD_ATTN_SEAM) != 0;
        const bool has_compressed   = (fl & FLAG_HAS_COMPRESSED) != 0;

        if (!start_at_back) {
            // ---- Stage 0: Attention Super-Seam (ping[0] or init_res -> ping[1]) ----
            if (fold_attn_seam) {
                stage_super_seam<COMM_TP, true, USE_MAILBOX>(
                    ws, smem, sense, gen, M,
                    ws.local_ar_buf, ws.res_ping[0],
                    ws.post_ping[0], ws.comb_ping[0], ws.pre_ping[0],
                    L.attn_norm_w, ws.res_ping[1], ws.x_norm,
                    (fl & FLAG_CAPTURE_AUX) ? L.aux_out : nullptr,
                    P.norm_eps
                );
            } else {
                const uint16_t* res_src = (li == 0 && P.init_res != nullptr) ? P.init_res : ws.res_ping[0];
                const float*    pre_src = (li == 0) ? P.init_pre : ws.pre_ping[0];
                stage_super_seam<COMM_TP, false, USE_MAILBOX>(
                    ws, smem, sense, gen, M,
                    nullptr, res_src,
                    nullptr, nullptr, pre_src,
                    L.attn_norm_w, ws.res_ping[1], ws.x_norm,
                    (fl & FLAG_CAPTURE_AUX) ? L.aux_out : nullptr,
                    P.norm_eps
                );
            }

            // ---- Stage 1: Attention Front + Overlapped hc_attn_fn + Sinkhorn -> ping[1] ----
            uint16_t* q_target = (stop_after_front && P.handoff_q != nullptr) ? P.handoff_q
                               : ((L.q_out != nullptr) ? L.q_out : ws.q);
            uint16_t* qr_ovr     = stop_after_front ? P.handoff_qr     : nullptr;
            uint16_t* normed_ovr = stop_after_front ? P.handoff_normed : nullptr;
            stage_attn_front<SHAPE_TP, X_TILES>(
                ws, L, smem, sense, M,
                ws.x_norm, ws.res_ping[1], P.seg_swa_slot_map, P.positions,
                q_target, qr_ovr, normed_ovr,
                ws.post_ping[1], ws.comb_ping[1], ws.pre_ping[1],
                P.rms_eps, P.hc_eps, P.norm_eps
            );

            if (stop_after_front) {
                // Index-source handoff: normed_out, qr_out, q_out + swa_kv_cache + ping[1] are ready!
                break;
            }
        }

        // ---- Stage 2: Sparse MLA (SWA-only or SWA + Compressed) ----
        const uint16_t* q_src = (start_at_back && P.handoff_q != nullptr) ? P.handoff_q
                              : ((start_at_back && L.q_out != nullptr) ? L.q_out : ws.q);
        if (has_compressed) {
            stage_sparse_mla<SHAPE_TP, true>(
                ws, L, smem, sense, M, q_src, P.positions,
                P.seg_swa_indices, P.seg_swa_stride, P.seg_swa_lens,
                P.seg_cmp_indices, P.seg_cmp_stride, P.seg_cmp_lens,
                ws.attn_out
            );
        } else {
            stage_sparse_mla<SHAPE_TP, false>(
                ws, L, smem, sense, M, q_src, P.positions,
                P.seg_swa_indices, P.seg_swa_stride, P.seg_swa_lens,
                nullptr, 0, nullptr,
                ws.attn_out
            );
        }

        // ---- Stage 3: Attention Back (wo_a -> wo_b + Direct multimem.st Lamport Publish) ----
        stage_attn_back<SHAPE_TP, COMM_TP, X_TILES, USE_MAILBOX>(
            ws, L, smem, sense, gen, M, ws.attn_out, ws.local_ar_buf
        );

        // ---- Stage 4-Seam: FFN Super-Seam (ping[1] -> ping[0], 0 barrier before Seam if USE_MAILBOX!) ----
        stage_super_seam<COMM_TP, true, USE_MAILBOX>(
            ws, smem, sense, gen, M,
            ws.local_ar_buf, ws.res_ping[1],
            ws.post_ping[1], ws.comb_ping[1], ws.pre_ping[1],
            L.ffn_norm_w, ws.res_ping[0], ws.x_norm,
            nullptr, P.norm_eps
        );

        // ---- Stage 4-MoE: Router + 80hc + Shared + Routed MXFP4 MoE + multimem.st Publish ----
        stage_moe_full<SHAPE_TP, COMM_TP, E, TOP_K, X_TILES, USE_MAILBOX>(
            ws, L, smem, sense, gen, M,
            ws.x_norm, ws.res_ping[0],
            P.input_ids, P.input_ids_i64, P.is_padding, P.image_sentinel_lo,
            P.routed_scaling_factor, P.swiglu_limit,
            ws.post_ping[0], ws.comb_ping[0], ws.pre_ping[0],
            P.rms_eps, P.hc_eps,
            ws.local_ar_buf
        );
    }

    // ---- Segment Epilogue ----
    if (P.epilogue_mode == EPILOGUE_SETTLE_POST) {
        stage_settle_post<COMM_TP, USE_MAILBOX>(
            ws, sense, gen, M,
            ws.local_ar_buf, ws.res_ping[0],
            ws.post_ping[0], ws.comb_ping[0], ws.pre_ping[0],
            P.ep_res_out, P.ep_pre_out, P.ep_aux_out
        );
    } else if (P.epilogue_mode == EPILOGUE_FINAL_COLLAPSE) {
        stage_final_collapse_norm<COMM_TP, USE_MAILBOX>(
            ws, smem, sense, gen, M,
            ws.local_ar_buf, ws.res_ping[0],
            ws.post_ping[0], ws.comb_ping[0], ws.pre_ping[0],
            P.final_norm_w, P.ep_hidden_out, P.ep_aux_out, P.ep_mtp_out,
            P.norm_eps
        );
    }

    // Sync AllReduceMHC stage_state so seamless interop with vLLM's non-mega boundaries works!
    if constexpr (USE_MAILBOX) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            st_global_u32(ws.stage_state + 0, gen);
            st_global_u32(ws.stage_state + 1, (gen + static_cast<uint32_t>(LAMPORT_GENS - 1)) % static_cast<uint32_t>(LAMPORT_GENS));
        }
    }
}

// Helper to extract nullable raw pointer from pybind11 dict or optional tensor
template <typename T>
T* opt_ptr(const c10::optional<torch::Tensor>& t) {
    return (t.has_value() && t->defined()) ? reinterpret_cast<T*>(t->data_ptr()) : nullptr;
}

template <typename T>
T* dict_ptr(const pybind11::dict& d, const char* key, bool required = false) {
    if (!d.contains(key) || d[key].is_none()) {
        if (required) throw std::runtime_error(std::string("Missing required key: ") + key);
        return nullptr;
    }
    auto t = d[key].cast<torch::Tensor>();
    if (!t.defined()) return nullptr;
    return reinterpret_cast<T*>(t.data_ptr());
}

int64_t dict_i64(const pybind11::dict& d, const char* key, int64_t def_val = 0) {
    if (!d.contains(key) || d[key].is_none()) return def_val;
    return d[key].cast<int64_t>();
}

int dict_i32(const pybind11::dict& d, const char* key, int def_val = 0) {
    return static_cast<int>(dict_i64(d, key, def_val));
}

// Build MegaWorkspace struct once in GPU device memory (returns uint8 GPU tensor)
torch::Tensor pack_workspace(const pybind11::dict& d) {
    MegaWorkspace ws{};
    ws.bar               = dict_ptr<uint32_t>(d, "bar", true);
    ws.arrived           = dict_ptr<uint32_t>(d, "arrived", true);
    ws.collapsed         = dict_ptr<uint16_t>(d, "collapsed", true);
    ws.seam_sq           = dict_ptr<float>(d, "seam_sq", true);
    ws.seam_pmix         = dict_ptr<float>(d, "seam_pmix", true);
    ws.x_norm            = dict_ptr<uint16_t>(d, "x_norm", true);
    ws.res_ping[0]       = dict_ptr<uint16_t>(d, "res_ping0", true);
    ws.res_ping[1]       = dict_ptr<uint16_t>(d, "res_ping1", true);
    ws.post_ping[0]      = dict_ptr<float>(d, "post_ping0", true);
    ws.post_ping[1]      = dict_ptr<float>(d, "post_ping1", true);
    ws.comb_ping[0]      = dict_ptr<float>(d, "comb_ping0", true);
    ws.comb_ping[1]      = dict_ptr<float>(d, "comb_ping1", true);
    ws.pre_ping[0]       = dict_ptr<float>(d, "pre_ping0", true);
    ws.pre_ping[1]       = dict_ptr<float>(d, "pre_ping1", true);
    ws.qr_kv_part        = dict_ptr<float>(d, "qr_kv_part", true);
    ws.qr_kv             = dict_ptr<uint16_t>(d, "qr_kv", true);
    ws.qr                = dict_ptr<uint16_t>(d, "qr", true);
    ws.kv                = dict_ptr<uint16_t>(d, "kv", true);
    ws.q                 = dict_ptr<uint16_t>(d, "q", true);
    ws.mla_part          = dict_ptr<float>(d, "mla_part", true);
    ws.mla_stats         = dict_ptr<float>(d, "mla_stats", true);
    ws.attn_out          = dict_ptr<uint16_t>(d, "attn_out", true);
    ws.wo_a_part         = dict_ptr<float>(d, "wo_a_part", true);
    ws.wo_a_out          = dict_ptr<uint16_t>(d, "wo_a_out", true);
    ws.router_part       = dict_ptr<float>(d, "router_part", true);
    ws.topk_weights      = dict_ptr<float>(d, "topk_weights", true);
    ws.topk_ids          = dict_ptr<int32_t>(d, "topk_ids", true);
    ws.route_rec         = dict_ptr<RouteRecord>(d, "route_rec", true);
    ws.sh_gu_part        = dict_ptr<float>(d, "sh_gu_part", true);
    ws.sh_mid            = dict_ptr<uint16_t>(d, "sh_mid", true);
    ws.sh_out            = dict_ptr<uint16_t>(d, "sh_out", true);
    ws.inter13_splits    = dict_ptr<float>(d, "inter13_splits", true);
    ws.inter_out         = dict_ptr<uint16_t>(d, "inter_out", true);
    ws.out_perm          = dict_ptr<uint16_t>(d, "out_perm", true);
    ws.local_ar_buf      = dict_ptr<uint16_t>(d, "local_ar_buf", true);
    ws.mailbox_local     = dict_ptr<uint16_t>(d, "mailbox_local", false);
    ws.mailbox_multicast = static_cast<uint64_t>(dict_i64(d, "mailbox_multicast", 0));
    ws.stage_state       = dict_ptr<uint32_t>(d, "stage_state", false);
    ws.rank              = dict_i32(d, "rank", 0);
    ws.capacity_m        = dict_i32(d, "capacity_m", 0);

    auto bar_t = d["bar"].cast<torch::Tensor>();
    auto dev_buf = torch::empty({static_cast<int64_t>(sizeof(MegaWorkspace))},
                                torch::TensorOptions().dtype(torch::kUInt8).device(bar_t.device()));
    cudaMemcpy(dev_buf.data_ptr(), &ws, sizeof(MegaWorkspace), cudaMemcpyHostToDevice);
    return dev_buf;
}

// Build MegaLayerDesc[num_layers] array once in GPU device memory (returns uint8 GPU tensor)
torch::Tensor pack_layer_descs(const pybind11::list& layer_list, const torch::Tensor& ref_device_tensor) {
    const size_t n = layer_list.size();
    std::vector<MegaLayerDesc> host_descs(n);
    for (size_t i = 0; i < n; ++i) {
        auto d = layer_list[i].cast<pybind11::dict>();
        MegaLayerDesc L{};
        L.hc_attn_fn       = dict_ptr<const float>(d, "hc_attn_fn");
        L.hc_attn_scale    = dict_ptr<const float>(d, "hc_attn_scale");
        L.hc_attn_base     = dict_ptr<const float>(d, "hc_attn_base");
        L.attn_norm_w      = dict_ptr<const uint16_t>(d, "attn_norm_w");
        L.wqa_wkv_w        = dict_ptr<const uint8_t>(d, "wqa_wkv_w");
        L.wqa_wkv_s        = dict_ptr<const uint32_t>(d, "wqa_wkv_s");
        L.q_norm_w         = dict_ptr<const uint16_t>(d, "q_norm_w");
        L.kv_norm_w        = dict_ptr<const uint16_t>(d, "kv_norm_w");
        L.wq_b_w           = dict_ptr<const uint8_t>(d, "wq_b_w");
        L.wq_b_s           = dict_ptr<const uint32_t>(d, "wq_b_s");
        L.attn_sink        = dict_ptr<const float>(d, "attn_sink");
        L.cos_sin          = dict_ptr<const float>(d, "cos_sin");
        L.cos_sin_stride   = dict_i32(d, "cos_sin_stride", 64);
        L.wo_a_w           = dict_ptr<const uint8_t>(d, "wo_a_w");
        L.wo_a_s           = dict_ptr<const uint32_t>(d, "wo_a_s");
        L.wo_b_w           = dict_ptr<const uint8_t>(d, "wo_b_w");
        L.wo_b_s           = dict_ptr<const uint32_t>(d, "wo_b_s");
        L.swa_kv_cache     = dict_ptr<uint8_t>(d, "swa_kv_cache");
        L.swa_block_bytes  = dict_i64(d, "swa_block_bytes");
        L.swa_block_size   = dict_i32(d, "swa_block_size");
        L.swa_slot_map     = dict_ptr<const int64_t>(d, "swa_slot_map");
        L.swa_indices      = dict_ptr<const int32_t>(d, "swa_indices");
        L.swa_index_stride = dict_i32(d, "swa_index_stride");
        L.swa_lens         = dict_ptr<const int32_t>(d, "swa_lens");
        L.cmp_kv_cache     = dict_ptr<const uint8_t>(d, "cmp_kv_cache");
        L.cmp_block_bytes  = dict_i64(d, "cmp_block_bytes");
        L.cmp_block_size   = dict_i32(d, "cmp_block_size");
        L.cmp_indices      = dict_ptr<const int32_t>(d, "cmp_indices");
        L.cmp_index_stride = dict_i32(d, "cmp_index_stride");
        L.cmp_lens         = dict_ptr<const int32_t>(d, "cmp_lens");
        L.hc_ffn_fn        = dict_ptr<const float>(d, "hc_ffn_fn");
        L.hc_ffn_scale     = dict_ptr<const float>(d, "hc_ffn_scale");
        L.hc_ffn_base      = dict_ptr<const float>(d, "hc_ffn_base");
        L.ffn_norm_w       = dict_ptr<const uint16_t>(d, "ffn_norm_w");
        L.router_w_pack    = dict_ptr<const uint4>(d, "router_w_pack");
        L.router_bias      = dict_ptr<const float>(d, "router_bias");
        L.router_bias_vl   = dict_ptr<const float>(d, "router_bias_vl");
        L.sh_w13_w         = dict_ptr<const uint8_t>(d, "sh_w13_w");
        L.sh_w13_s         = dict_ptr<const uint32_t>(d, "sh_w13_s");
        L.sh_w2_w          = dict_ptr<const uint8_t>(d, "sh_w2_w");
        L.sh_w2_s          = dict_ptr<const uint32_t>(d, "sh_w2_s");
        L.moe_w13          = dict_ptr<const int32_t>(d, "moe_w13");
        L.moe_s13          = dict_ptr<const uint8_t>(d, "moe_s13");
        L.moe_w2           = dict_ptr<const int32_t>(d, "moe_w2");
        L.moe_s2           = dict_ptr<const uint8_t>(d, "moe_s2");
        L.aux_out          = dict_ptr<uint16_t>(d, "aux_out");
        L.normed_out       = dict_ptr<uint16_t>(d, "normed_out");
        L.qr_out           = dict_ptr<uint16_t>(d, "qr_out");
        L.q_out            = dict_ptr<uint16_t>(d, "q_out");
        L.flags            = dict_i32(d, "flags", 0);
        host_descs[i] = L;
    }
    auto dev_buf = torch::empty({static_cast<int64_t>(n * sizeof(MegaLayerDesc))},
                                torch::TensorOptions().dtype(torch::kUInt8).device(ref_device_tensor.device()));
    if (n > 0) {
        cudaMemcpy(dev_buf.data_ptr(), host_descs.data(), n * sizeof(MegaLayerDesc), cudaMemcpyHostToDevice);
    }
    return dev_buf;
}

template <int SHAPE_TP, int COMM_TP, int E, int TOP_K, int X_TILES, bool USE_MAILBOX>
void launch_typed(const LaunchParams& P, cudaStream_t stream) {
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(
            mega_run_layers_kernel<SHAPE_TP, COMM_TP, E, TOP_K, X_TILES, USE_MAILBOX>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            MEGA_SMEM_BYTES
        );
        attr_set = true;
    }
    mega_run_layers_kernel<SHAPE_TP, COMM_TP, E, TOP_K, X_TILES, USE_MAILBOX>
        <<<GRID_CTAS, BLOCK_THREADS, MEGA_SMEM_BYTES, stream>>>(P);
}

void run_segment(
    const torch::Tensor& ws_buf,
    const torch::Tensor& layers_buf,
    int num_layers,
    int M,
    int shape_tp,
    int comm_tp,
    int E,
    int top_k,
    bool use_mailbox,
    int epilogue_mode,
    const c10::optional<torch::Tensor>& init_res,
    const c10::optional<torch::Tensor>& init_pre,
    const torch::Tensor& positions,
    const c10::optional<torch::Tensor>& input_ids,
    const c10::optional<torch::Tensor>& is_padding,
    const c10::optional<torch::Tensor>& seg_swa_slot_map,
    const c10::optional<torch::Tensor>& seg_swa_indices,
    int seg_swa_stride,
    const c10::optional<torch::Tensor>& seg_swa_lens,
    const c10::optional<torch::Tensor>& seg_cmp_indices,
    int seg_cmp_stride,
    const c10::optional<torch::Tensor>& seg_cmp_lens,
    const c10::optional<torch::Tensor>& handoff_normed,
    const c10::optional<torch::Tensor>& handoff_qr,
    const c10::optional<torch::Tensor>& handoff_q,
    int64_t image_sentinel_lo,
    float routed_scaling_factor,
    float swiglu_limit,
    float rms_eps,
    float hc_eps,
    float norm_eps,
    const c10::optional<torch::Tensor>& ep_hidden_out,
    const c10::optional<torch::Tensor>& ep_res_out,
    const c10::optional<torch::Tensor>& ep_pre_out,
    const c10::optional<torch::Tensor>& ep_aux_out,
    const c10::optional<torch::Tensor>& ep_mtp_out,
    const c10::optional<torch::Tensor>& final_norm_w,
    int64_t stream_ptr
) {
    if (M <= 0 || M > MAX_M) {
        throw std::invalid_argument("hopper_megakernel: M must be in 1..24");
    }
    LaunchParams P{};
    P.ws                    = reinterpret_cast<const MegaWorkspace*>(ws_buf.data_ptr());
    P.layers                = reinterpret_cast<const MegaLayerDesc*>(layers_buf.data_ptr());
    P.num_layers            = num_layers;
    P.M                     = M;
    P.epilogue_mode         = epilogue_mode;
    P.init_res              = opt_ptr<const uint16_t>(init_res);
    P.init_pre              = opt_ptr<const float>(init_pre);
    P.positions             = reinterpret_cast<const int64_t*>(positions.data_ptr());
    P.input_ids             = opt_ptr<const int32_t>(input_ids);
    P.input_ids_i64         = input_ids.has_value() && input_ids->defined() && (input_ids->scalar_type() == torch::kInt64);
    P.is_padding            = opt_ptr<const bool>(is_padding);
    P.seg_swa_slot_map      = opt_ptr<const int64_t>(seg_swa_slot_map);
    P.seg_swa_indices       = opt_ptr<const int32_t>(seg_swa_indices);
    P.seg_swa_stride        = seg_swa_stride;
    P.seg_swa_lens          = opt_ptr<const int32_t>(seg_swa_lens);
    P.seg_cmp_indices       = opt_ptr<const int32_t>(seg_cmp_indices);
    P.seg_cmp_stride        = seg_cmp_stride;
    P.seg_cmp_lens          = opt_ptr<const int32_t>(seg_cmp_lens);
    P.handoff_normed        = opt_ptr<uint16_t>(handoff_normed);
    P.handoff_qr            = opt_ptr<uint16_t>(handoff_qr);
    P.handoff_q             = opt_ptr<uint16_t>(handoff_q);
    P.image_sentinel_lo     = image_sentinel_lo;
    P.routed_scaling_factor = routed_scaling_factor;
    P.swiglu_limit          = swiglu_limit;
    P.rms_eps               = rms_eps;
    P.hc_eps                = hc_eps;
    P.norm_eps              = norm_eps;
    P.ep_hidden_out         = opt_ptr<uint16_t>(ep_hidden_out);
    P.ep_res_out            = opt_ptr<uint16_t>(ep_res_out);
    P.ep_pre_out            = opt_ptr<float>(ep_pre_out);
    P.ep_aux_out            = opt_ptr<uint16_t>(ep_aux_out);
    P.ep_mtp_out            = opt_ptr<uint16_t>(ep_mtp_out);
    P.final_norm_w          = opt_ptr<const uint16_t>(final_norm_w);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int xt = (M <= 8) ? 1 : 3;

    // Production TP=4 (Target & Draft, M<=8 & M<=24)
    if (use_mailbox && shape_tp == 4 && comm_tp == 4 && E == 384 && top_k == 6) {
        if (xt == 1) launch_typed<4, 4, 384, 6, 1, true>(P, stream);
        else         launch_typed<4, 4, 384, 6, 3, true>(P, stream);
        return;
    }
    if (use_mailbox && shape_tp == 4 && comm_tp == 4 && E == 128 && top_k == 3) {
        if (xt == 1) launch_typed<4, 4, 128, 3, 1, true>(P, stream);
        else         launch_typed<4, 4, 128, 3, 3, true>(P, stream);
        return;
    }
    // Production TP=8 (Target & Draft, M<=8 & M<=24)
    if (use_mailbox && shape_tp == 8 && comm_tp == 8 && E == 384 && top_k == 6) {
        if (xt == 1) launch_typed<8, 8, 384, 6, 1, true>(P, stream);
        else         launch_typed<8, 8, 384, 6, 3, true>(P, stream);
        return;
    }
    if (use_mailbox && shape_tp == 8 && comm_tp == 8 && E == 128 && top_k == 3) {
        if (xt == 1) launch_typed<8, 8, 128, 3, 1, true>(P, stream);
        else         launch_typed<8, 8, 128, 3, 3, true>(P, stream);
        return;
    }
    // 2-GPU NVLink Verification (COMM_TP=2, BOTH TP=4 & TP=8 shapes!)
    if (use_mailbox && shape_tp == 4 && comm_tp == 2 && E == 384 && top_k == 6 && xt == 1) {
        launch_typed<4, 2, 384, 6, 1, true>(P, stream);
        return;
    }
    if (use_mailbox && shape_tp == 8 && comm_tp == 2 && E == 384 && top_k == 6 && xt == 1) {
        launch_typed<8, 2, 384, 6, 1, true>(P, stream);
        return;
    }
    // Single-GPU Debug / Unit Tests (USE_MAILBOX=false)
    if (!use_mailbox && shape_tp == 4 && E == 384 && top_k == 6 && xt == 1) {
        launch_typed<4, 1, 384, 6, 1, false>(P, stream);
        return;
    }
    if (!use_mailbox && shape_tp == 8 && E == 384 && top_k == 6 && xt == 1) {
        launch_typed<8, 1, 384, 6, 1, false>(P, stream);
        return;
    }
    throw std::invalid_argument("hopper_megakernel: unsupported (shape_tp, comm_tp, E, top_k, M, use_mailbox) combo");
}

} // anonymous namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_workspace", &pack_workspace);
    m.def("pack_layer_descs", &pack_layer_descs);
    m.def("run_segment", &run_segment);
    m.attr("FLAG_HAS_COMPRESSED")     = FLAG_HAS_COMPRESSED;
    m.attr("FLAG_FOLD_ATTN_SEAM")     = FLAG_FOLD_ATTN_SEAM;
    m.attr("FLAG_START_AT_BACK")      = FLAG_START_AT_BACK;
    m.attr("FLAG_STOP_AFTER_FRONT")   = FLAG_STOP_AFTER_FRONT;
    m.attr("FLAG_CAPTURE_AUX")        = FLAG_CAPTURE_AUX;
    m.attr("EPILOGUE_NONE")           = EPILOGUE_NONE;
    m.attr("EPILOGUE_SETTLE_POST")    = EPILOGUE_SETTLE_POST;
    m.attr("EPILOGUE_FINAL_COLLAPSE") = EPILOGUE_FINAL_COLLAPSE;
    m.attr("MAX_M")                   = MAX_M;
    m.attr("MAX_ROUTES")              = MAX_ROUTES;
    m.attr("MAX_MLA_SPLITS")          = MAX_MLA_SPLITS;
    m.attr("ROUTE_RECORD_BYTES")      = static_cast<int>(sizeof(RouteRecord));
}

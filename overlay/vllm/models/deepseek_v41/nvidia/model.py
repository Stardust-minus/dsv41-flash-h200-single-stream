# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import typing
from collections.abc import Callable, Iterable
from functools import partial
from itertools import islice

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.config.kernel import MEGA_MOE_BACKENDS, NATIVE_MEGA_MOE_BACKENDS
from vllm.distributed import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import (
    get_forward_context,
    in_piecewise_cudagraph,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_post_tilelang,
    mhc_pre_delayed_tilelang,
)
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe import (
    TrtLlmMxfp4ExpertsModular,
    TrtLlmMxfp4Mxfp8ExpertsModular,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
)
from vllm.model_executor.layers.fused_moe.runner.moe_runner import _unpack
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    drop_checkpoint_cache,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_reduce_scatter,
    sp_shard,
)
from vllm.models.deepseek_v4.common.spec_decode import needs_mtp_hidden_buffer
from vllm.models.deepseek_v4.nvidia.model import (
    DeepseekV4MixtureOfExperts,
    MegaGateRoutingMetadata,
    _use_mega_gate,
    make_deepseek_v4_expert_params_mapping,
    prepare_mega_gate_routing_metadata,
)
from vllm.models.deepseek_v4.nvidia.model import (
    DeepseekV4MoE as DeepseekV4MoEBase,
)
from vllm.models.deepseek_v41.attention import DeepseekV4Attention
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn import (
    DeepseekV4MegaAttnAttention,
)
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLAAttention,
    DeepseekV4FlashInferSM120Attention,
)
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from ..common.engram import (
    Engram,
    EngramBatch,
    EngramLayout,
    NgramHashState,
    can_share_engram_tables,
    gather_engram_hashes,
)
from ..common.mm_preprocess import IMAGE_SENTINEL_BASE_ID, image_sentinel_mask
from .ops.mhc import (
    MHC_OVERLAP_MAX_TOKENS,
    ampere_mhc_max_tokens,
    ampere_projection_splits,
    boundary_all_reduce,
    hc_expand,
    init_ampere_all_reduce,
    init_mhc_all_reduce,
    mhc_all_reduce_max_tokens,
    mhc_boundary_weight,
    mhc_pre_delayed_ampere,
    mhc_pre_delayed_overlap,
    mhc_shifted_post_pre,
    prepare_ampere_mhc,
    supports_ampere_all_reduce,
    supports_ampere_mhc_overlap,
    supports_mhc_all_reduce,
    supports_mhc_overlap,
    use_ampere_mhc,
)
from .pipeline import PipelineBoundary, PipelineRelay, get_pipeline_boundaries
import os
from .quantization import (
    DeferringHummingExperts,
    DeferringMarlinExperts,
    _hopper_moe_scratch,
    _hopper_router_scratch,
    _hopper_router_v6_scratch,
    _load_hopper_ext,
)
from .specialized_decode import records_decode_metadata, specialized_decode_config
from .specialized_decode.ampere import is_ampere
from .specialized_decode.hopper import is_hopper

if typing.TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

    from .specialized_decode.runtime.decode import DecodeStep, SpecializedDecode

logger = init_logger(__name__)


class DeepseekV4MoE(DeepseekV4MoEBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        use_sequence_parallel: bool = False,
        reduce_results: bool = True,
    ):
        config = vllm_config.model_config.hf_config
        n_routed_experts = config.n_routed_experts
        n_activated_experts = config.num_experts_per_tok
        if extract_layer_index(prefix) >= config.num_hidden_layers:
            n_routed_experts = (
                getattr(config, "dspark_n_routed_experts", 0) or n_routed_experts
            )
            n_activated_experts = (
                getattr(config, "dspark_num_experts_per_tok", 0) or n_activated_experts
            )
        super().__init__(
            vllm_config,
            prefix=prefix,
            use_sequence_parallel=use_sequence_parallel,
            n_routed_experts=n_routed_experts,
            n_activated_experts=n_activated_experts,
            num_hash_layers=0,
            reduce_results=reduce_results,
            image_sentinel_lo=IMAGE_SENTINEL_BASE_ID,
        )
        # Hopper SM90a: fuse shared_experts (sh_w13 PDL -> fused_swiglu_mxfp8_gemv)
        # Eliminates vllm::act_and_mul_kernel + ampere::Mxfp8Gemv (11.3us in-graph -> 3.7us)!
        sh = getattr(self, "shared_experts", None)
        if (
            sh is not None
            and is_hopper()
            and not os.environ.get("HOPPER_NO_WOB")
            and hasattr(sh, "gate_up_proj")
            and hasattr(sh, "down_proj")
            and getattr(sh.down_proj, "bias", None) is None
            and getattr(sh.gate_up_proj, "bias", None) is None
        ):
            orig_sh_forward = sh.forward

            def _hopper_shared_forward(x: torch.Tensor) -> torch.Tensor:
                if (
                    x.dim() == 2
                    and 0 < x.shape[0] <= 24
                    and x.dtype == torch.bfloat16
                    and x.stride(1) == 1
                    and x.stride(0) % 8 == 0
                    and x.data_ptr() % 16 == 0
                    and not getattr(sh.down_proj, "reduce_results", False)
                ):
                    g1 = getattr(
                        getattr(getattr(sh.gate_up_proj, "quant_method", None), "kernel", None),
                        "gemv",
                        None,
                    )
                    g2 = getattr(
                        getattr(getattr(sh.down_proj, "quant_method", None), "kernel", None),
                        "gemv",
                        None,
                    )
                    act_fn = getattr(sh, "act_fn", None)
                    alpha = getattr(act_fn, "alpha", 1.0)
                    beta = getattr(act_fn, "beta", 0.0)
                    if (
                        g1 is not None
                        and g2 is not None
                        and g1[0].shape[0] in (36, 72)
                        and g1[0].shape[1] == 160
                        and g2[0].shape[1] in (9, 18)
                        and alpha == 1.0
                        and beta == 0.0
                    ):
                        ext = _load_hopper_ext("hopper_mxfp8_gemv_prod")
                        if ext is not None and hasattr(ext, "fused_swiglu_mxfp8_gemv"):
                            lim = float(getattr(act_fn, "swiglu_limit", 0.0) or 0.0)
                            st = torch.cuda.current_stream(x.device).cuda_stream
                            wk13 = 32 if x.shape[0] <= 16 else 16
                            logger.info_once(
                                "DeepSeek-V4.1 Hopper: fused shared_experts (sh_w13 PDL -> fused_swiglu_mxfp8_gemv) active"
                            )
                            gu = ext.mxfp8_gemv(
                                x,
                                g1[0].unsqueeze(0),
                                g1[1].unsqueeze(0),
                                wk13,
                                0,
                                st,
                            )
                            return ext.fused_swiglu_mxfp8_gemv(
                                gu, g2[0], g2[1], lim, 1, st
                            )
                return orig_sh_forward(x)

            sh.forward = _hopper_shared_forward

    def defer_finalize(self) -> None:
        """Leave the routed top-k reduction to the next fused all-reduce + mHC.

        Only experts that can stop after GEMM2 defer: the modular TRTLLM MXFP4
        experts (SM100) and the SM80 and SM90 Marlin experts. The fused kernel
        takes as many tokens as its boundaries do.
        """
        moe_config = self.experts.moe_config
        experts_cls = getattr(
            self.experts.routed_experts.quant_method, "experts_cls", None
        )
        defer_classes: tuple[Any, ...] = (
            TrtLlmMxfp4ExpertsModular,
            TrtLlmMxfp4Mxfp8ExpertsModular,
            DeferringMarlinExperts,
        )
        if DeferringHummingExperts is not None:
            defer_classes = (*defer_classes, DeferringHummingExperts)
        if (
            experts_cls in defer_classes
            and self.experts.routed_scaling_factor == 1.0
        ):
            max_num_tokens = mhc_all_reduce_max_tokens()
            moe_config.defer_moe_finalize(max_num_tokens)
            if moe_config.use_deferred_moe_finalize:
                logger.info_once(
                    "DSV4.1 mHC: MoE top-k finalize fused into the all-reduce for "
                    "up to %d tokens.",
                    max_num_tokens,
                )

    def defers_finalize(self, num_tokens: int) -> bool:
        return (
            not self.use_native_mega_moe
            and self.experts.moe_config.should_defer_moe_finalize(num_tokens)
        )

    def _try_hopper_fused_moe(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
        *,
        defer: bool,
    ) -> MoEOutput | torch.Tensor | None:
        is_target_moe = (
            self.n_routed_experts == 384 and self.n_activated_experts == 6
        )
        is_draft_moe = (
            self.n_routed_experts == 128 and self.n_activated_experts == 3
        )
        if (
            os.environ.get("HOPPER_NO_MOE")
            or os.environ.get("HOPPER_NO_ROUTER")
            or self.use_native_mega_moe
            or self.use_sequence_parallel
            or self.experts.moe_config.ep_size != 1
            or self.experts.moe_config.dp_size != 1
            or not (is_target_moe or is_draft_moe)
            or not self.renormalize
            or self.scoring_func != "sqrtsoftplus"
            or self.gate.tid2eid is not None
            or self.gate.e_score_correction_bias is None
            or hidden_states.dim() != 2
            or not (0 < hidden_states.shape[0] <= 24)
            or hidden_states.shape[1] != 5120
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
        ):
            return None
        w_pack_v6 = (
            None
            if os.environ.get("HOPPER_NO_ROUTER_V6")
            else getattr(self.gate, "_hopper_w_pack_v6", None)
        )
        router_v6_ext = (
            _load_hopper_ext("hopper_fused_router_v6") if w_pack_v6 is not None else None
        )
        use_router_v6 = router_v6_ext is not None and w_pack_v6 is not None
        w_pack = getattr(self.gate, "_hopper_w_pack", None)
        router_ext = None if use_router_v6 else _load_hopper_ext("hopper_fused_router_prod")
        if not use_router_v6 and (w_pack is None or router_ext is None):
            return None
        moe_v4_ext = (
            None
            if os.environ.get("HOPPER_NO_MOE_V4")
            else _load_hopper_ext("hopper_mxfp4_moe_v4")
        )
        moe_prod_ext = _load_hopper_ext("hopper_mxfp4_moe_prod")
        if moe_v4_ext is None and moe_prod_ext is None:
            return None
        if not use_router_v6 and is_draft_moe and not hasattr(router_ext, "router_topk3_route_128"):
            return None
        routed_layer = self.experts.routed_experts
        routed_layer._ensure_moe_quant_config_init()
        qm = getattr(routed_layer, "quant_method", None)
        exp = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
        num_e = self.n_routed_experts
        top_k = self.n_activated_experts
        _is_marlin = isinstance(exp, DeferringMarlinExperts)
        _is_humming = (
            DeferringHummingExperts is not None
            and isinstance(exp, DeferringHummingExperts)
            and (
                moe_v4_ext is not None
                or (moe_prod_ext is not None and hasattr(moe_prod_ext, "mxfp4_moe_humming_deferred_prero"))
            )
        )
        moe_ext = moe_v4_ext if (_is_humming and moe_v4_ext is not None) else moe_prod_ext
        if moe_ext is None:
            return None
        if _is_marlin:
            _is_tp4_moe = (
                routed_layer.w13_weight.shape == (num_e, 320, 2304)
                and routed_layer.w2_weight.shape == (num_e, 36, 10240)
            )
            _is_tp8_moe = (
                routed_layer.w13_weight.shape == (num_e, 320, 1280)
                and routed_layer.w2_weight.shape == (num_e, 20, 10240)
            )
            _scales_ok = True
        elif _is_humming:
            from .quantization import _hopper_unpack_humming_scale2

            _is_tp4_moe = (
                routed_layer.w13_weight.shape == (num_e, 80, 10240)
                and routed_layer.w2_weight.shape == (num_e, 10, 40960)
            )
            _is_tp8_moe = (
                routed_layer.w13_weight.shape == (num_e, 80, 6144)
                and routed_layer.w2_weight.shape == (num_e, 6, 40960)
            )
            _n_inter_chk = 576 if _is_tp4_moe else 320
            _g1_f32 = _hopper_unpack_humming_scale2(
                exp, "g1_alphas", num_e, 2 * _n_inter_chk
            )
            _g2_f32 = _hopper_unpack_humming_scale2(exp, "g2_alphas", num_e, 5120)
            _scales_ok = (
                _g1_f32 is not None
                and _g2_f32 is not None
                and (moe_ext is moe_v4_ext or (_g1_f32.ndim == 1 and _g2_f32.ndim == 1))
            )
        else:
            return None
        if (
            not (_is_tp4_moe or _is_tp8_moe)
            or not _scales_ok
            or exp.w1_scale is None
            or exp.w2_scale is None
            or exp.w1_scale.element_size() != 1
            or exp.w2_scale.element_size() != 1
            or (defer and _is_marlin and exp.route_index is None)
        ):
            return None
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        m = hidden_states.shape[0]
        dev = hidden_states.device
        num_routes = m * top_k
        n_inter = 576 if _is_tp4_moe else 320

        topk_weights = torch.empty((m, top_k), dtype=torch.float32, device=dev)
        topk_ids = torch.empty((m, top_k), dtype=torch.int32, device=dev)
        route_idx = (
            torch.empty((m, top_k), dtype=torch.int32, device=dev) if defer else None
        )
        inter_out = torch.empty((num_routes, n_inter), dtype=torch.bfloat16, device=dev)
        out_permuted = torch.empty((num_routes, 5120), dtype=torch.bfloat16, device=dev)
        route_buf, inter13_splits = _hopper_moe_scratch(dev.index)
        partials, ticket = _hopper_router_scratch(dev.index)
        is_padding = get_moe_padding_mask(m)
        bias_vl = getattr(self.gate, "bias_vl", None)
        use_vl = bias_vl is not None and self.image_sentinel_lo > 0 and input_ids is not None
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream

        # Split Router V6 (0 atomics, 96-CTA Target 1-wave w/ 32-CTA mHC V3) or V5 fallback:
        # launch shared_experts.maybe_forward_async BETWEEN router_gemm and router_topk_route!
        # Separate prescale_x_pack lets w13 run PREFETCH_BEFORE_WAIT=true (preloading W13 scales/weights
        # during prescale -> -11 us/step faster live than folded prescale with PREFETCH=false).
        # Keep folded prescale opt-in via HOPPER_USE_FOLD_PRESCALE=1.
        fold_prescale = (
            use_router_v6
            and _is_humming
            and moe_ext is moe_v4_ext
            and num_routes > 12
            and os.environ.get("HOPPER_USE_FOLD_PRESCALE") == "1"
            and not os.environ.get("HOPPER_NO_FOLD_PRESCALE")
            and hasattr(router_v6_ext, "router_topk_route_prescale_v6")
        )
        if use_router_v6:
            assert router_v6_ext is not None and w_pack_v6 is not None
            v6_partials = _hopper_router_v6_scratch(dev.index)
            gemm_splits, gemm_wk = (4, 8) if is_target_moe else (8, 4)
            router_v6_ext.router_gemm_v6(
                hidden_states,
                w_pack_v6,
                v6_partials,
                gemm_splits,
                gemm_wk,
                stream_ptr,
            )
            shared_overlapping = False
            if self.experts._shared_experts is not None:
                shared_overlapping = self.experts._shared_experts.maybe_forward_async(
                    hidden_states
                )
            if fold_prescale:
                router_v6_ext.router_topk_route_prescale_v6(
                    v6_partials,
                    self.gate.e_score_correction_bias.data,
                    bias_vl.data if use_vl else None,
                    input_ids if use_vl else None,
                    is_padding,
                    topk_weights,
                    topk_ids,
                    route_idx,
                    route_buf,
                    hidden_states,
                    out_permuted,
                    m,
                    float(self.routed_scaling_factor),
                    int(self.image_sentinel_lo) if use_vl else 0,
                    gemm_splits,
                    stream_ptr,
                )
            else:
                router_v6_ext.router_topk_route_v6(
                    v6_partials,
                    self.gate.e_score_correction_bias.data,
                    bias_vl.data if use_vl else None,
                    input_ids if use_vl else None,
                    is_padding,
                    topk_weights,
                    topk_ids,
                    route_idx,
                    route_buf,
                    m,
                    float(self.routed_scaling_factor),
                    int(self.image_sentinel_lo) if use_vl else 0,
                    gemm_splits,
                    stream_ptr,
                )
        else:
            gemm_splits, gemm_wk = (5, 8) if is_target_moe else (10, 4)
            router_ext.router_gemm_v5(
                hidden_states,
                w_pack,
                partials,
                gemm_splits,
                gemm_wk,
                stream_ptr,
            )
            shared_overlapping = False
            if self.experts._shared_experts is not None:
                shared_overlapping = self.experts._shared_experts.maybe_forward_async(
                    hidden_states
                )
            topk_fn = (
                router_ext.router_topk_route_v5
                if is_target_moe
                else router_ext.router_topk3_route_128
            )
            topk_fn(
                partials,
                self.gate.e_score_correction_bias.data,
                bias_vl.data if use_vl else None,
                input_ids if use_vl else None,
                is_padding,
                topk_weights,
                topk_ids,
                route_idx,
                route_buf,
                ticket,
                m,
                float(self.routed_scaling_factor),
                int(self.image_sentinel_lo) if use_vl else 0,
                gemm_splits,
                stream_ptr,
            )
        clamp_val = float(self.swiglu_limit) if self.swiglu_limit is not None else 0.0
        pub_ctx = (
            getattr(self, "_hopper_target_pub_ctx", None)
            if defer
            else getattr(self, "_hopper_publish_ctx", None)
        )
        pub_target = None
        pub_mhc_stream = pub_ctx[0] if pub_ctx is not None else None
        if (
            pub_ctx is not None
            and not os.environ.get("HOPPER_NO_PUB")
            and (defer or not self.reduce_results)
            and hasattr(moe_ext, "mxfp4_moe_finalize_publish")
            and (not defer or (_is_humming and hasattr(moe_ext, "mxfp4_moe_humming_w13_prero")))
        ):
            from .ops.mhc import (
                PublishedAttentionOutput,
                get_mhc_all_reduce_publish_target,
            )

            cand = get_mhc_all_reduce_publish_target(m)
            if cand is not None and cand.hidden_size == 5120:
                pub_target = cand

        if defer:
            logger.info_once(
                "DeepSeek-V4.1 Hopper MoE: Fused Router %s + Pre-routed %s MXFP4 MoE active (deferred, n_inter=%d, pub=%s)",
                "V6" if use_router_v6 else "V5",
                "Humming-V4" if (_is_humming and moe_ext is moe_v4_ext) else ("Humming-V3" if _is_humming else "Marlin"),
                n_inter,
                pub_target is not None,
            )
        else:
            logger.info_once(
                "DeepSeek-V4.1 Hopper MoE: Fused Router %s + Pre-routed %s MXFP4 MoE active (finalized E=%d, K=%d, n_inter=%d, pub=%s)",
                "V6" if use_router_v6 else "V5",
                "Humming-V4" if (_is_humming and moe_ext is moe_v4_ext) else ("Humming-V3" if _is_humming else "Marlin"),
                num_e,
                top_k,
                n_inter,
                pub_target is not None,
            )
        # Split W13 / SwiGLU+W2 + direct multicast publish path (Target 37L & Draft 2L):
        # Join shared_stream & mhc_stream right after W13 (both finished ~20-30 us earlier -> 0 stall!)
        # so swiglu_pack -> w2 -> finalize_topk_publish -> LamportMHC stays 100% PDL-unbroken!
        if (
            pub_target is not None
            and _is_humming
            and hasattr(moe_ext, "mxfp4_moe_humming_w13_prero")
            and hasattr(moe_ext, "mxfp4_moe_humming_swiglu_w2_prero")
        ):
            from .ops.mhc import PublishedAttentionOutput

            moe_ext.mxfp4_moe_humming_w13_prero(
                hidden_states,
                routed_layer.w13_weight,
                exp.w1_scale,
                _g1_f32,
                route_buf,
                inter13_splits,
                out_permuted,
                num_routes,
                stream_ptr,
                fold_prescale,
            )
            if shared_overlapping:
                self.experts._shared_experts.wait()
                shared_output = self.experts._shared_experts.output
            elif self.shared_experts is not None:
                shared_output = self.shared_experts(hidden_states)
            else:
                shared_output = None
            if pub_mhc_stream is not None:
                torch.cuda.current_stream(dev).wait_stream(pub_mhc_stream)
            moe_ext.mxfp4_moe_humming_swiglu_w2_prero(
                routed_layer.w2_weight,
                exp.w2_scale,
                _g2_f32,
                route_buf,
                inter13_splits,
                inter_out,
                out_permuted,
                n_inter,
                num_routes,
                clamp_val,
                stream_ptr,
            )
            logger.info_once(
                "DeepSeek-V4.1 Hopper MoE: unbroken PDL swiglu->w2->finalize_publish->LamportMHC active (E=%d, K=%d)",
                num_e,
                top_k,
            )
            moe_ext.mxfp4_moe_finalize_publish(
                out_permuted,
                topk_weights,
                shared_output,
                pub_target._stage_state,
                int(pub_target._multicast),
                int(pub_target.tp),
                int(pub_target.rank),
                int(pub_target.capacity),
                1,
                m,
                top_k,
                5120,
                stream_ptr,
            )
            return PublishedAttentionOutput(m)

        if _is_humming:
            if moe_ext is moe_v4_ext:
                moe_ext.mxfp4_moe_humming_deferred_prero(
                    hidden_states,
                    routed_layer.w13_weight,
                    routed_layer.w2_weight,
                    exp.w1_scale,
                    exp.w2_scale,
                    _g1_f32,
                    _g2_f32,
                    route_buf,
                    inter13_splits,
                    inter_out,
                    out_permuted,
                    num_routes,
                    clamp_val,
                    stream_ptr,
                    fold_prescale,
                )
            else:
                moe_ext.mxfp4_moe_humming_deferred_prero(
                    hidden_states,
                    routed_layer.w13_weight,
                    routed_layer.w2_weight,
                    exp.w1_scale,
                    exp.w2_scale,
                    _g1_f32,
                    _g2_f32,
                    route_buf,
                    inter13_splits,
                    inter_out,
                    out_permuted,
                    num_routes,
                    clamp_val,
                    stream_ptr,
                )
        else:
            moe_ext.mxfp4_moe_deferred_prero(
                hidden_states,
                routed_layer.w13_weight,
                routed_layer.w2_weight,
                exp.w1_scale,
                exp.w2_scale,
                route_buf,
                inter13_splits,
                inter_out,
                out_permuted,
                num_routes,
                clamp_val,
                stream_ptr,
            )

        if shared_overlapping:
            self.experts._shared_experts.wait()
            shared_output = self.experts._shared_experts.output
        elif self.shared_experts is not None:
            shared_output = self.shared_experts(hidden_states)
        else:
            shared_output = None

        if defer:
            assert shared_output is not None and route_idx is not None
            return MoEOutput(
                routed=UnfinalizedMoEOutput(
                    gemm2_permuted=out_permuted,
                    expert_weights=topk_weights,
                    expanded_idx_to_permuted_idx=route_idx,
                    route_major=True,
                ),
                shared_output=shared_output,
            )
        if pub_target is not None:
            from .ops.mhc import PublishedAttentionOutput

            if pub_mhc_stream is not None:
                torch.cuda.current_stream(dev).wait_stream(pub_mhc_stream)
            logger.info_once(
                "DeepSeek-V4.1 Hopper Draft MoE: fused finalize_topk + add + AllReduceMHC multicast publish active"
            )
            moe_ext.mxfp4_moe_finalize_publish(
                out_permuted,
                topk_weights,
                shared_output,
                pub_target._stage_state,
                int(pub_target._multicast),
                int(pub_target.tp),
                int(pub_target.rank),
                int(pub_target.capacity),
                1,
                m,
                top_k,
                5120,
                stream_ptr,
            )
            return PublishedAttentionOutput(m)
        out = torch.empty_like(hidden_states)
        if hasattr(moe_ext, "mxfp4_moe_finalize_add"):
            moe_ext.mxfp4_moe_finalize_add(
                out_permuted,
                topk_weights,
                shared_output,
                out,
                m,
                top_k,
                stream_ptr,
            )
        else:
            if _is_humming:
                moe_ext.mxfp4_moe_humming_finalized_prero(
                    hidden_states,
                    routed_layer.w13_weight,
                    routed_layer.w2_weight,
                    exp.w1_scale,
                    exp.w2_scale,
                    _g1_f32,
                    _g2_f32,
                    topk_weights,
                    route_buf,
                    inter13_splits,
                    inter_out,
                    out_permuted,
                    out,
                    m,
                    top_k,
                    clamp_val,
                    stream_ptr,
                )
            else:
                moe_ext.mxfp4_moe_finalized_prero(
                    hidden_states,
                    routed_layer.w13_weight,
                    routed_layer.w2_weight,
                    exp.w1_scale,
                    exp.w2_scale,
                    topk_weights,
                    route_buf,
                    inter13_splits,
                    inter_out,
                    out_permuted,
                    out,
                    m,
                    top_k,
                    clamp_val,
                    stream_ptr,
                )
            if shared_output is not None:
                out = shared_output + out
        if self.reduce_results and self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    def _try_hopper_prefill_moe(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Humming-native SM90a RS-WGMMA prefill MoE + fused shared_out add (ZERO extra VRAM).

        Intercepts BF16 hidden_states BEFORE FusedMoEKernel quantizes them, fuses
        clamped SwiGLU + 1x128 FP8 quant into GEMM1 epilogue and shared_output addition
        into GEMM2 combine (-8.07 ms/40L add savings + 1.12x-1.26x MoE speedup!).
        """
        if (
            os.environ.get("HOPPER_NO_PREFILL_MOE")
            or not is_hopper()
            or self.use_native_mega_moe
            or self.use_sequence_parallel
            or self.experts.moe_config.ep_size != 1
            or self.experts.moe_config.dp_size != 1
            or self.n_routed_experts != 384
            or self.n_activated_experts != 6
            or not self.renormalize
            or self.scoring_func != "sqrtsoftplus"
            or self.gate.tid2eid is not None
            or self.gate.e_score_correction_bias is None
            or hidden_states.dim() != 2
            or hidden_states.shape[0] < 2048
            or hidden_states.shape[1] != 5120
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        pf_moe_ext = _load_hopper_ext("hopper_prefill_moe_opt")
        if pf_moe_ext is None:
            return None
        routed_layer = self.experts.routed_experts
        routed_layer._ensure_moe_quant_config_init()
        qm = getattr(routed_layer, "quant_method", None)
        exp = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
        if DeferringHummingExperts is None or not isinstance(exp, DeferringHummingExperts):
            return None
        w13 = routed_layer.w13_weight
        w2 = routed_layer.w2_weight
        is_tp4 = w13.shape == (384, 80, 10240) and w2.shape == (384, 10, 40960)
        is_tp8 = w13.shape == (384, 80, 6144) and w2.shape == (384, 6, 40960)
        if (
            not (is_tp4 or is_tp8)
            or exp.w1_scale is None
            or exp.w2_scale is None
            or exp.g1_alphas is None
            or exp.g2_alphas is None
        ):
            return None
        from vllm.distributed import tensor_model_parallel_all_reduce
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        # Optional precomputed (topk_ids, topk_weights) from prefill_sp SP-sharded router!
        pre_topk = getattr(self, "_hopper_prefill_topk", None)
        if pre_topk is not None:
            topk_ids, topk_weights = pre_topk
        else:
            router_logits, _ = self.gate(hidden_states)
            is_padding = get_moe_padding_mask(hidden_states.shape[0])
            bias_vl = getattr(self.gate, "bias_vl", None)
            use_vl = (
                bias_vl is not None
                and self.image_sentinel_lo > 0
                and input_ids is not None
            )
            pf_misc_ext = (
                None
                if os.environ.get("HOPPER_NO_PREFILL_MISC")
                else _load_hopper_ext("hopper_prefill_misc")
            )
            if pf_misc_ext is not None:
                bias_f32 = self.gate.e_score_correction_bias.data
                if bias_f32.dtype != torch.float32 or not bias_f32.is_contiguous():
                    bias_f32 = bias_f32.float().contiguous()
                bias_vl_f32 = None
                if use_vl:
                    bias_vl_f32 = bias_vl.data
                    if bias_vl_f32.dtype != torch.float32 or not bias_vl_f32.is_contiguous():
                        bias_vl_f32 = bias_vl_f32.float().contiguous()
                topk_weights, topk_ids = pf_misc_ext.router_topk_sqrtsoftplus_prefill(
                    router_logits.contiguous(),
                    bias_f32,
                    float(self.routed_scaling_factor),
                    bias_vl_f32,
                    input_ids if use_vl else None,
                    int(self.image_sentinel_lo) if use_vl else 0,
                    is_padding,
                )
            else:
                from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk

                topk_weights, topk_ids = dsv4_topk(
                    router_logits,
                    self.gate.e_score_correction_bias.data,
                    torch.int32,
                    float(self.routed_scaling_factor),
                )

        shared_output = (
            self.shared_experts(hidden_states)
            if self.shared_experts is not None
            else None
        )
        out = torch.empty_like(hidden_states)
        clamp_val = float(self.swiglu_limit) if self.swiglu_limit is not None else 10.0
        direct_red = os.environ.get("HOPPER_PREFILL_MOE_DET") != "1"
        logger.info_once(
            "DeepSeek-V4.1 Hopper Prefill MoE: Humming-native RS-WGMMA + fused shared_out add active "
            "(T=%d, tp4=%s, direct_reduce=%s)",
            hidden_states.shape[0],
            is_tp4,
            direct_red,
        )
        pf_moe_ext.humming_prefill_moe_forward(
            hidden_states,
            w13,
            exp.w1_scale,
            exp.g1_alphas,
            w2,
            exp.w2_scale,
            exp.g2_alphas,
            topk_ids,
            topk_weights,
            out,
            shared_output,
            clamp_val,
            direct_red,
        )
        if self.reduce_results and self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        mega_gate_metadata: MegaGateRoutingMetadata | None = None,
    ) -> torch.Tensor:
        fast = self._try_hopper_fused_moe(hidden_states, input_ids, defer=False)
        if fast is not None:
            return fast  # type: ignore[return-value]
        fast_pf = self._try_hopper_prefill_moe(hidden_states, input_ids)
        if fast_pf is not None:
            return fast_pf
        return super().forward(hidden_states, input_ids, mega_gate_metadata)

    def forward_unfinalized(
        self, hidden_states: torch.Tensor, input_ids: torch.Tensor | None
    ) -> MoEOutput:
        """`forward` with the routed top-k reduction and all-reduce left open."""
        fast = self._try_hopper_fused_moe(hidden_states, input_ids, defer=True)
        if fast is not None:
            from .ops.mhc import PublishedAttentionOutput

            assert isinstance(fast, (MoEOutput, PublishedAttentionOutput))
            return fast  # type: ignore[return-value]
        # The runner's custom op returns tensors only, so run its body directly.
        shared_output, routed = _unpack(
            self.experts._forward_impl(
                hidden_states, hidden_states, hidden_states, input_ids
            )
        )
        assert shared_output is not None
        assert isinstance(routed, UnfinalizedMoEOutput)
        return MoEOutput(routed=routed, shared_output=shared_output)


def _select_dsv4_attn_cls(vllm_config: VllmConfig) -> type[DeepseekV4Attention]:
    """Pick the CUDA sparse-MLA attention class for the configured backend.

    The generic CUDA backend selector does not instantiate DSv4 layers directly,
    so map generic sparse-MLA choices to the DSv4-specialized attention class.
    Without an explicit backend: SM12 takes FlashInfer, SM100 takes mega
    attention where the topology allows it, SM90 takes the FlashMLA layer
    with CuTe DSL decode attention, and everything else keeps the FlashMLA
    path.
    """
    backend = vllm_config.attention_config.backend
    if is_ampere():
        # No FlashMLA or DeepGEMM build runs on SM80; its own kernels do.
        if backend is not None or (
            vllm_config.parallel_config.prefill_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 on SM80 runs its own sparse-MLA kernels: it takes "
                "no attention backend choice and no prefill context parallelism."
            )
        from .specialized_decode.ampere.attention import DeepseekV41AmpereAttention

        return DeepseekV41AmpereAttention
    if vllm_config.parallel_config.prefill_context_parallel_size > 1:
        if backend not in (
            None,
            AttentionBackendEnum.FLASHMLA_SPARSE,
            AttentionBackendEnum.FLASHMLA_SPARSE_DSV4,
            AttentionBackendEnum.FLASHMLA_SPARSE_DSV41,
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 PCP requires FlashMLA sparse attention."
            )
        return DeepseekV4FlashMLAAttention
    if backend is None and is_hopper():
        # Decode without FlashMLA's 64-head padding; an explicit FlashMLA
        # backend keeps the stock decode.
        from .specialized_decode.hopper.attention import DeepseekV41HopperAttention

        return DeepseekV41HopperAttention
    device_capability = current_platform.get_device_capability()
    if backend in (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120,
    ):
        raise ValueError(
            f"{backend.name} is not a DeepSeek V4.1 attention backend. "
            "Use FLASHINFER_MLA_SPARSE_DSV41 for DeepSeek V4.1 FlashInfer "
            "sparse MLA."
        )
    if backend in (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV4,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41,
    ):
        if device_capability is not None and device_capability.major == 12:
            return DeepseekV4FlashInferSM120Attention
        return DeepseekV4FlashInferMLAAttention
    if backend is AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41:
        # FlashMLA mega attention reads the grouped ``wo_a`` weight directly
        # from its fused quantized output. LoRA wraps that layer after model
        # construction, so use the split-KV path whose grouped projection
        # explicitly applies the adapter delta.
        if vllm_config.lora_config is not None:
            return DeepseekV4FlashMLAAttention
        return DeepseekV4MegaAttnAttention
    if backend in (
        AttentionBackendEnum.FLASHMLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE_DSV4,
        AttentionBackendEnum.FLASHMLA_SPARSE_DSV41,
    ):
        return DeepseekV4FlashMLAAttention

    if device_capability is not None and device_capability.major == 12:
        return DeepseekV4FlashInferSM120Attention
    # Mega attention is the SM100 default: it fuses Q RoPE, sparse attention,
    # the output's inverse RoPE and its FP8 cast into one launch, and brings
    # the 288 B NVFP4 compressed record -- the format the reference
    # implementation itself stores. It declines topologies it cannot serve
    # (non-SM100, TP that leaves fewer than WV_GROUP_SIZE heads per wo_a
    # group, a build without the kernel), which then fall through to FlashMLA.
    if vllm_config.lora_config is None and DeepseekV4MegaAttnAttention.is_available_for(
        vllm_config
    ):
        return DeepseekV4MegaAttnAttention
    return DeepseekV4FlashMLAAttention


def _use_sequence_parallel(vllm_config: VllmConfig) -> bool:
    parallel_config = vllm_config.parallel_config
    moe_needs_token_sharded_input = (
        vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS
    )
    return (
        parallel_config.enable_expert_parallel
        and parallel_config.tensor_parallel_size > 1
        and (moe_needs_token_sharded_input or parallel_config.data_parallel_size > 1)
    )


def _shard_fused_wqa_wkv(vllm_config: VllmConfig) -> bool:
    """Whether large batches shard fused_wqa_wkv by token and all-gather the output."""
    ca_comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
    return (
        current_platform.is_device_capability(90)
        and not _use_sequence_parallel(vllm_config)
        and vllm_config.lora_config is None
        and not vllm_config.parallel_config.use_ubatching
        and not envs.VLLM_BATCH_INVARIANT
        and ca_comm is not None
        and not ca_comm.disabled
        and ca_comm.fully_connected
    )


def maybe_init_gemm_rs(vllm_config: VllmConfig, use_sequence_parallel: bool) -> bool:
    """Set up the fused `wo_b` GEMM + reduce-scatter when opted in.

    Sequence parallel is the only topology where `wo_b` ends in a
    reduce-scatter, so the kernel is bound to RS mode. The workspace is a
    process-wide singleton shared with any other model code in this worker
    (the DSpark drafter reuses it), and its NVLink multicast rendezvous is
    collective, so every TP rank must take the same decision here.
    """
    if not (use_sequence_parallel and envs.VLLM_ENABLE_GEMM_RS):
        return False
    if vllm_config.lora_config is not None:
        # The fused kernel reads wo_b's base weight and has no LoRA epilogue.
        logger.warning_once(
            "DeepSeek-V4.1 GEMM-RS is disabled because LoRA is enabled."
        )
        return False

    # The kernel module pulls in cute_dsl, so import it only once opted in.
    from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
        maybe_init_gemm_rs_ar,
    )

    hidden_size = vllm_config.model_config.hf_config.hidden_size
    if not maybe_init_gemm_rs_ar(vllm_config, N=hidden_size, all_reduce=False):
        return False
    logger.info_once("To disable DeepSeek-V4.1 GEMM-RS, set VLLM_ENABLE_GEMM_RS=0.")
    return True


class DeepseekV4DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer: torch.Tensor | None = None,
        aux_stream_list: list[torch.cuda.Stream] | None = None,
        candidate_block_buffer: torch.Tensor | None = None,
        engram_layout: EngramLayout | None = None,
        engram_prefetch_stream: torch.cuda.Stream | None = None,
        run_gemm_rs: bool = False,
        mhc_stream: torch.cuda.Stream | None = None,
        fuse_mhc_all_reduce: bool = False,
    ):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.mhc_stream = mhc_stream
        self.fuse_mhc_all_reduce = fuse_mhc_all_reduce
        # SM80 runs every mHC boundary through its CuTe DSL kernels, SM90 the
        # small ones, with the coefficients on mhc_stream in FULL graphs of up
        # to this many tokens.
        self.ampere_mhc = use_ampere_mhc()
        self.mhc_overlap_max_tokens = (
            ampere_mhc_max_tokens() if self.ampere_mhc else MHC_OVERLAP_MAX_TOKENS
        )
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)

        self.engram: Engram | None = None
        if engram_layout is not None:
            layer_id = extract_layer_index(prefix)
            if layer_id in engram_layout.layer_ids:
                engram_cls = Engram
                engram_config = vllm_config.engram_config
                if engram_config and engram_config.peer_group_store is not None:
                    from .ops.engram_pool import PoolEngram as engram_cls
                self.engram = engram_cls(
                    config,
                    vllm_config.quant_config,
                    engram_layout,
                    engram_layout.layer_ids.index(layer_id),
                    use_sequence_parallel=self.use_sequence_parallel,
                    prefix=f"{prefix}.engram",
                    prefetch_stream=engram_prefetch_stream,
                )

        self.rms_norm_eps = config.rms_norm_eps
        self.attn = _select_dsv4_attn_cls(vllm_config)(
            vllm_config,
            prefix=f"{prefix}.attn",
            topk_indices_buffer=topk_indices_buffer,
            aux_stream_list=aux_stream_list,
            candidate_block_buffer=candidate_block_buffer,
        )
        if self.use_sequence_parallel or fuse_mhc_all_reduce:
            self.attn.wo_b.reduce_results = False
            if run_gemm_rs:
                # Binds only when wo_b's kernel and shape qualify; otherwise
                # forward keeps the separate reduce-scatter below.
                self.attn.bind_gemm_rs()
        self.attn.shard_fused_wqa_wkv = _shard_fused_wqa_wkv(vllm_config)
        self.ffn = DeepseekV4MoE(
            vllm_config,
            prefix=f"{prefix}.ffn",
            use_sequence_parallel=self.use_sequence_parallel,
            reduce_results=not fuse_mhc_all_reduce,
        )

        self.attn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.ffn_norm = RMSNorm(self.hidden_size, self.rms_norm_eps)
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.hc_post_alpha = 2.0
        if vllm_config.kernel_config.enable_jit_warmup and current_platform.is_cuda():
            from vllm.model_executor.kernels.mhc.tilelang_kernels import (
                mhc_fused_post_pre_splits,
            )
            from vllm.model_executor.kernels.mhc.warmup import (
                HC_PRENORM_GEMM_KERNEL,
                MHC_PRE_NORM_KERNEL,
                compute_mhc_pre_num_splits,
            )
            from vllm.utils.deep_gemm import is_deep_gemm_supported

            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            if self.use_sequence_parallel:
                tp_size = vllm_config.parallel_config.tensor_parallel_size
                max_tokens = (max_tokens + tp_size - 1) // tp_size
            if is_deep_gemm_supported():
                hc_dim = self.hc_mult * self.hidden_size
                is_broadcast_layer = (
                    get_pp_group().is_first_rank and extract_layer_index(prefix) == 0
                )
                for k in (hc_dim, self.hidden_size)[: 1 + is_broadcast_layer]:
                    HC_PRENORM_GEMM_KERNEL.register_warmup(
                        max_tokens=max_tokens,
                        n=self.hc_mult * (2 + self.hc_mult),
                        k=k,
                        num_splits=compute_mhc_pre_num_splits,
                    )
            # The epilogue compiles per projection width and per pre-mix mode.
            # The first layer projects the broadcast embedding, so it reads one
            # hidden_size-wide row and selects stream zero; every later sublayer
            # projects the full hc stream, and collapses it with the pre-mix the
            # previous sublayer carried in. Those later shapes also arrive
            # through the fused post + pre-norm GEMM, which picks split-k
            # factors the token sweep below never produces, and on SM80
            # through the split-k prefill projection.
            broadcast_embedding = {
                "rms_numel": self.hidden_size,
                "use_pre_mix_in": False,
                "extra_splits": ampere_projection_splits(),
            }
            hc_stream = {
                "rms_numel": self.hc_mult * self.hidden_size,
                "extra_splits": (
                    *mhc_fused_post_pre_splits(self.hidden_size, self.hc_mult),
                    *ampere_projection_splits(),
                ),
            }
            variants = [
                broadcast_embedding,
                {**hc_stream, "use_pre_mix_in": False},
                {**hc_stream, "use_pre_mix_in": True},
            ]
            if vllm_config.speculative_config is not None:
                # Draft setups read aux hidden states out of the same collapse,
                # which is its own specialization of the kernel.
                variants.append(
                    {**hc_stream, "use_pre_mix_in": True, "write_aux": True}
                )
            # Shifted mHC splits the epilogue in two: the input collapse on the
            # caller stream and coefficient generation on a side stream.
            split_modes = (
                ("fused", "stats", "input")
                if mhc_stream is not None and not self.ampere_mhc
                else ("fused",)
            )
            for variant in variants:
                for split_mode in split_modes:
                    MHC_PRE_NORM_KERNEL.register_warmup(
                        split_mode=split_mode,
                        max_tokens=(
                            max_tokens
                            if split_mode == "fused"
                            else min(max_tokens, MHC_OVERLAP_MAX_TOKENS)
                        ),
                        hidden_size=self.hidden_size,
                        rms_eps=self.rms_norm_eps,
                        hc_pre_eps=self.hc_eps,
                        hc_sinkhorn_eps=self.hc_eps,
                        hc_post_mult_value=self.hc_post_alpha,
                        sinkhorn_repeat=self.hc_sinkhorn_iters,
                        norm_eps=self.rms_norm_eps,
                        hc_mult=self.hc_mult,
                        **variant,
                    )
        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * self.hidden_size
        self.hc_attn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_fn_broadcast: torch.Tensor | None = None
        self.hc_ffn_fn = nn.Parameter(
            torch.empty(
                (mix_hc, hc_dim),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_base = nn.Parameter(
            torch.empty(
                mix_hc,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_attn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.empty(
                3,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        # The mixer weights laid out for the CuTe DSL mHC boundary, filled after
        # loading; None where that kernel cannot run.
        for name in ("hc_attn_boundary_weight", "hc_ffn_boundary_weight"):
            weight = mhc_boundary_weight(
                self.hidden_size, self.hc_mult, self.hc_attn_fn.device
            )
            self.register_buffer(name, weight, persistent=False)

    def process_weights_after_loading(self) -> None:
        """Lay out the mHC mixer weights for CuTe DSL (SM100) and Hopper Super-PDL (SM90)."""
        if self.hc_attn_boundary_weight is not None:
            from .ops.mhc_boundary import prepare_boundary_weight

            self.hc_attn_boundary_weight.copy_(prepare_boundary_weight(self.hc_attn_fn))
            self.hc_ffn_boundary_weight.copy_(prepare_boundary_weight(self.hc_ffn_fn))
        if is_hopper() and self.hidden_size == 5120 and self.hc_mult == 4:
            if not os.environ.get("HOPPER_NO_MHC_V2"):
                mhc_v3_ext = (
                    None
                    if os.environ.get("HOPPER_NO_MHC_V3")
                    else _load_hopper_ext("hopper_mhc_v3")
                )
                if mhc_v3_ext is not None:
                    self.hc_attn_fn._hopper_mhc_hilo_v3 = mhc_v3_ext.pack_mhc_hilo_v3(
                        self.hc_attn_fn.detach().contiguous()
                    )
                    self.hc_ffn_fn._hopper_mhc_hilo_v3 = mhc_v3_ext.pack_mhc_hilo_v3(
                        self.hc_ffn_fn.detach().contiguous()
                    )
                mhc_ext = _load_hopper_ext("hopper_mhc_prod")
                if mhc_ext is not None:
                    self.hc_attn_fn._hopper_mhc_hilo = mhc_ext.pack_mhc_hilo(
                        self.hc_attn_fn.detach().contiguous()
                    )
                    self.hc_ffn_fn._hopper_mhc_hilo = mhc_ext.pack_mhc_hilo(
                        self.hc_ffn_fn.detach().contiguous()
                    )
            if not os.environ.get("HOPPER_NO_AUX_MMA"):
                gemv_ext = _load_hopper_ext("hopper_mxfp8_gemv_prod")
                if gemv_ext is not None and hasattr(gemv_ext, "pack_bf16_mma_weight"):
                    comp = getattr(self.attn, "compressor", None)
                    if comp is not None and hasattr(comp, "fused_wkv_wgate"):
                        kw = comp.fused_wkv_wgate.weight
                        if kw.dim() == 2 and kw.shape[1] == 5120 and kw.shape[0] % 16 == 0 and kw.dtype == torch.bfloat16:
                            kw._hopper_bf16_mma_pack = gemv_ext.pack_bf16_mma_weight(kw.detach().contiguous())
                    idx = getattr(self.attn, "indexer", None)
                    if idx is not None and hasattr(idx, "weights_proj"):
                        ww = idx.weights_proj.weight
                        if ww.dim() == 2 and ww.shape[1] == 5120 and ww.shape[0] % 16 == 0 and ww.dtype == torch.bfloat16:
                            ww._hopper_bf16_mma_pack = gemv_ext.pack_bf16_mma_weight(ww.detach().contiguous())

    def forward(
        self,
        x: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        *,
        capture_previous_aux: bool = False,
        mega_gate_metadata: MegaGateRoutingMetadata | None = None,
        initial_streams: torch.Tensor | None = None,
        engram_prefetch: typing.Any = None,
    ) -> tuple[
        torch.Tensor | MoEOutput,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        previous_aux: torch.Tensor | None = None
        mhc_stream = self.mhc_stream
        if mhc_stream is not None and (
            in_piecewise_cudagraph()
            or not 0 < positions.shape[0] <= self.mhc_overlap_max_tokens
            or not torch.cuda.is_current_stream_capturing()
        ):
            # Use overlap only in FULL graphs; eager warmup initializes Mega mHC.
            mhc_stream = None
        mhc_pre: Callable[
            ..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ]
        if self.ampere_mhc:
            mhc_pre = partial(mhc_pre_delayed_ampere, stream=mhc_stream)
        else:
            mhc_pre = (
                partial(mhc_pre_delayed_overlap, stream=mhc_stream)
                if mhc_stream is not None
                else mhc_pre_delayed_tilelang
            )
        # The reference collapses each sublayer's input with the *previous*
        # sublayer's pre-mix: attention uses the pre-mix carried in (identity
        # for the first layer), the FFN uses this layer's attention pre-mix.
        if residual is None:
            assert isinstance(x, torch.Tensor)
            if x.dim() == 2:
                # First layer: the stream is the embedding broadcast to hc
                # copies and the identity pre-mix selects copy 0.
                assert self.hc_attn_fn_broadcast is not None
                residual = (
                    initial_streams
                    if initial_streams is not None
                    else hc_expand(x, self.hc_mult)
                )
                post_mix, res_mix, x, attn_pre = mhc_pre(
                    residual,
                    self.hc_attn_fn_broadcast,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    x=x,
                    norm_weight=self.attn_norm.weight,
                    norm_eps=self.attn_norm.variance_epsilon,
                )
            else:
                residual = x
                if self.engram is not None and engram_hashes is not None:
                    residual = self.engram(
                        residual,
                        engram_hashes[:, self.engram.layer_hash_index],
                        engram_mask,
                    )
                post_mix, res_mix, x, attn_pre = mhc_pre(
                    residual,
                    self.hc_attn_fn,
                    self.hc_attn_scale,
                    self.hc_attn_base,
                    self.rms_norm_eps,
                    self.hc_eps,
                    self.hc_eps,
                    self.hc_post_alpha,
                    self.hc_sinkhorn_iters,
                    pre_mix=pre_mix,
                    norm_weight=self.attn_norm.weight,
                    norm_eps=self.attn_norm.variance_epsilon,
                )
        elif self.engram is not None and engram_hashes is not None:
            # Engram injection happens between the previous sublayer's post
            # and this block's pre, on the full hc stream, so the mix
            # coefficients see the injected stream. The injection also keeps
            # the post out of the pre-norm GEMM's fused prologue. The layer
            # before an engram layer finalizes its own MoE.
            assert isinstance(x, torch.Tensor)
            if self.fuse_mhc_all_reduce:
                x = boundary_all_reduce(x)
            previous_post = mhc_post_tilelang(x, residual, post_mix, res_mix)
            if capture_previous_aux:
                _mhc_v3 = (
                    None
                    if (os.environ.get("HOPPER_NO_MHC_V2") or os.environ.get("HOPPER_NO_MHC_V3"))
                    else _load_hopper_ext("hopper_mhc_v3")
                )
                _mhc_ext = None if (_mhc_v3 is not None or os.environ.get("HOPPER_NO_MHC_V2")) else _load_hopper_ext("hopper_mhc_prod")
                if (
                    (_mhc_v3 is not None or _mhc_ext is not None)
                    and is_hopper()
                    and previous_post.dim() == 3
                    and previous_post.shape[1] == 4
                    and previous_post.shape[2] == 5120
                    and previous_post.dtype == torch.bfloat16
                    and previous_post.is_contiguous()
                ):
                    st_ptr = torch.cuda.current_stream(previous_post.device).cuda_stream
                    previous_aux = (
                        _mhc_v3.stream_mean_bf16_v3(previous_post, st_ptr)
                        if _mhc_v3 is not None
                        else _mhc_ext.stream_mean_bf16(previous_post, st_ptr)
                    )
                else:
                    previous_aux = previous_post.mean(dim=1)
            if engram_prefetch is not None:
                residual = engram_prefetch.forward(
                    self.engram,
                    previous_post,
                    engram_hashes[:, self.engram.layer_hash_index],
                    engram_mask,
                )
            else:
                residual = self.engram(
                    previous_post,
                    engram_hashes[:, self.engram.layer_hash_index],
                    engram_mask,
                )
            del previous_post
            post_mix, res_mix, x, attn_pre = mhc_pre(
                residual,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
                pre_mix=pre_mix,
                norm_weight=self.attn_norm.weight,
                norm_eps=self.attn_norm.variance_epsilon,
            )
        else:
            # The collapse already reads the post-mapped streams, so the mean
            # aux consumers want comes out of the same kernel.
            residual, post_mix, res_mix, x, attn_pre, aux = mhc_shifted_post_pre(
                x,
                residual,
                post_mix,
                res_mix,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.rms_norm_eps,
                self.hc_eps,
                self.hc_eps,
                self.hc_post_alpha,
                self.hc_sinkhorn_iters,
                pre_mix=pre_mix,
                norm_weight=self.attn_norm.weight,
                norm_eps=self.attn_norm.variance_epsilon,
                capture_aux=capture_previous_aux,
                stream=mhc_stream,
                reduce_results=self.fuse_mhc_all_reduce,
                boundary_weight=self.hc_attn_boundary_weight,
            )
            if capture_previous_aux:
                previous_aux = aux

        if self.use_sequence_parallel:
            x = sp_all_gather(x)[: positions.shape[0]]

        from .ops.mhc import PublishedAttentionOutput

        can_pub = (
            self.fuse_mhc_all_reduce
            and not self.use_sequence_parallel
            and mhc_stream is not None
            and not os.environ.get("HOPPER_NO_PUB")
            and hasattr(self.attn, "_can_use_fused_o_proj")
        )
        if can_pub:
            self.attn._hopper_publish_ctx = (mhc_stream,)
        try:
            x = self.attn(positions, x, None)
        finally:
            if can_pub:
                self.attn._hopper_publish_ctx = None
        # With GEMM-RS bound, the attention output is already this rank's
        # sequence-parallel shard (see DeepseekV4Attention._wo_b_proj).
        if self.use_sequence_parallel and self.attn.gemm_rs is None:
            x = sp_reduce_scatter(x)

        if mhc_stream is not None and not isinstance(x, PublishedAttentionOutput):
            torch.cuda.current_stream().wait_stream(mhc_stream)
        residual, post_mix, res_mix, x, ffn_pre, _ = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_ffn_fn,
            self.hc_ffn_scale,
            self.hc_ffn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=attn_pre,
            norm_weight=self.ffn_norm.weight,
            norm_eps=self.ffn_norm.variance_epsilon,
            stream=mhc_stream,
            reduce_results=self.fuse_mhc_all_reduce,
            boundary_weight=self.hc_ffn_boundary_weight,
        )
        can_pub_ffn = (
            self.fuse_mhc_all_reduce
            and self.ffn.defers_finalize(x.shape[0])
            and mhc_stream is not None
            and not os.environ.get("HOPPER_NO_PUB")
            and os.environ.get("HOPPER_USE_TARGET_MOE_PUB") == "1"
        )
        if can_pub_ffn:
            self.ffn._hopper_target_pub_ctx = (mhc_stream,)
        try:
            if self.fuse_mhc_all_reduce and self.ffn.defers_finalize(x.shape[0]):
                # The next layer's first boundary finalizes it with the all-reduce
                # (or collects the multicast publish directly via PDL).
                x = self.ffn.forward_unfinalized(x, input_ids)
            else:
                x = self.ffn(x, input_ids, mega_gate_metadata)
        finally:
            if can_pub_ffn:
                self.ffn._hopper_target_pub_ctx = None
        if mhc_stream is not None and not isinstance(x, PublishedAttentionOutput):
            torch.cuda.current_stream().wait_stream(mhc_stream)
        return x, residual, post_mix, res_mix, ffn_pre, previous_aux

    def write_kv(
        self,
        x: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> None:
        """Write the KV `forward` would for the replay layers' inputs, skipping
        the rest of the layer; the replay batch then reruns its rows."""
        # The replay batch rules out Engram and sequence parallel here.
        assert self.engram is None and not self.use_sequence_parallel
        *_, x, _, _ = mhc_shifted_post_pre(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            pre_mix=pre_mix,
            norm_weight=self.attn_norm.weight,
            norm_eps=self.attn_norm.variance_epsilon,
            reduce_results=self.fuse_mhc_all_reduce,
            boundary_weight=self.hc_attn_boundary_weight,
        )
        self.attn.forward_kv(positions, x)


class DeepseekV4Model(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.parallel_config = vllm_config.parallel_config
        pp_size = self.parallel_config.pipeline_parallel_size
        boundaries = (
            get_pipeline_boundaries(
                config,
                [
                    get_pp_indices(config.num_hidden_layers, rank, pp_size)
                    for rank in range(pp_size)
                ],
            )
            if pp_size > 1
            else ()
        )
        needs_relay = any(boundary.needs_relay for boundary in boundaries)
        if needs_relay and (
            self.parallel_config.prefill_context_parallel_size != 1
            or self.parallel_config.decode_context_parallel_size != 1
            or self.parallel_config.use_ubatching
            or vllm_config.speculative_config is not None
            or vllm_config.kv_transfer_config is not None
            or _select_dsv4_attn_cls(vllm_config)
            not in (DeepseekV4FlashMLAAttention, DeepseekV4MegaAttnAttention)
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 cross-stage cache relay requires packed FlashMLA "
                "caches and PCP=DCP=1, without microbatching, "
                "speculative decoding or KV transfer."
            )
        pp_rank = get_pp_group().rank_in_group if needs_relay else 0
        self.pipeline_relay = (
            PipelineRelay(
                vllm_config,
                prefix,
                boundaries[pp_rank - 1] if pp_rank > 0 else PipelineBoundary(),
                boundaries[pp_rank] if pp_rank < pp_size - 1 else PipelineBoundary(),
            )
            if needs_relay
            else None
        )
        if self.parallel_config.prefill_context_parallel_size > 1 and (
            self.parallel_config.decode_context_parallel_size != 1
            or self.parallel_config.use_ubatching
            or (
                vllm_config.speculative_config is not None
                and (
                    self.parallel_config.pipeline_parallel_size > 1
                    or not vllm_config.speculative_config.use_dspark()
                    or vllm_config.speculative_config.enable_adaptive_verification
                )
            )
            or vllm_config.kv_transfer_config is not None
            or (
                vllm_config.cache_config.enable_prefix_caching
                and not vllm_config.cache_config.swa_bounded_replay
            )
            or vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS
        ):
            raise NotImplementedError(
                "DeepSeek-V4.1 PCP currently requires DCP=1, with no "
                "microbatching, KV transfer, or MegaMoE. "
                "Speculative decoding requires fixed-length DSpark with PP=1. "
                "Prefix caching requires SWA bounded replay."
            )
        self.use_native_mega_moe = (
            vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
        )
        self.use_mega_gate = _use_mega_gate(vllm_config)
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)
        if (
            self.use_native_mega_moe
            and not vllm_config.parallel_config.enable_expert_parallel
        ):
            raise NotImplementedError(
                "DeepSeek V4 MegaMoE currently requires expert parallel. "
                "Enable it with --enable-expert-parallel, or pick a different "
                "moe backend."
            )
        self.vocab_size = config.vocab_size
        self.hc_eps = config.hc_eps
        self.hc_mult = config.hc_mult
        self.hc_dim = self.hc_mult * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps

        # Three aux streams: one per non-default input GEMM in
        # DeepseekV4Attention._run_parallel_input_projections
        # (compressor kv_score, indexer.weights_proj). fused_wqa_wkv stays on
        # the default stream.
        aux_stream_list = [torch.cuda.Stream() for _ in range(3)]
        # Keep mHC independent of the streams used inside attention.
        mhc_overlap = supports_mhc_overlap(vllm_config)
        ampere_mhc_overlap = supports_ampere_mhc_overlap(vllm_config)
        mhc_stream = torch.cuda.Stream() if mhc_overlap or ampere_mhc_overlap else None
        # SM100's overlap path and SM90's SM80-kernel boundaries (which
        # supports_mhc_all_reduce tells apart) fuse the all-reduce; SM80's
        # boundaries take it with their own two-shot kernel.
        fused_all_reduce = supports_mhc_all_reduce(vllm_config)
        ampere_all_reduce = (
            ampere_mhc_overlap
            and not self.use_sequence_parallel
            and supports_ampere_all_reduce(vllm_config)
        )
        self.fuse_mhc_all_reduce = (
            (mhc_overlap or ampere_mhc_overlap) and fused_all_reduce
        ) or ampere_all_reduce
        if use_ampere_mhc():
            prepare_ampere_mhc(config.hidden_size)
        if self.fuse_mhc_all_reduce:
            if fused_all_reduce:
                init_mhc_all_reduce(vllm_config)
            else:
                from .specialized_decode.ampere.indexer import init_ampere_all_gather

                init_ampere_all_reduce(vllm_config)
                # The row-sharded indexers' gathers need the same peer access.
                init_ampere_all_gather(vllm_config)

        # Reserved topk indices buffer for all Indexer layers to reuse.
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
        )

        # Two-level candidate filtering: the indexer at
        # candidate_source_layer_id publishes the top candidate blocks of
        # compressed positions here; later ratio-1 indexers (24/28/32/36)
        # mask their scores with it.
        candidate_source_layer = getattr(config, "candidate_source_layer_id", -1)
        candidate_topk_blocks = getattr(config, "candidate_topk_blocks", 0)
        if candidate_source_layer >= 0 and candidate_topk_blocks > 0:
            self.candidate_block_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                candidate_topk_blocks,
                dtype=torch.int32,
            )
        else:
            self.candidate_block_buffer = None

        if get_pp_group().is_first_rank:
            # On SM80 embed_input_ids sums the vocabulary shards with the
            # two-shot kernel too (and so does the DSpark draft model, which
            # shares this module).
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                reduce_results=not ampere_all_reduce,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.engram_layout = EngramLayout.from_config(config)
        engram_config = vllm_config.engram_config
        self.vllm_config = vllm_config
        engram_prefetch_stream = (
            torch.cuda.Stream()
            if self.engram_layout is not None
            and engram_config is not None
            and engram_config.cpu_offload
            else None
        )
        if (
            self.engram_layout is not None
            and engram_config is not None
            and engram_config.dp_shared_memory
        ):
            engram_config.dp_shared_memory = can_share_engram_tables(self.engram_layout)

        if self.engram_layout is not None and engram_config and engram_config.use_thp:
            # Release old checkpoint cache before allocating the Engram host tables.
            model_config = vllm_config.model_config
            drop_checkpoint_cache(
                model_config.model_weights or model_config.model,
                revision=model_config.revision,
                cache_dir=vllm_config.load_config.download_dir,
            )

        # GEMM-RS uses NCCL symmetric-memory multicast, which requires all TP
        # ranks to belong to one NVLink domain. Collective: run before layers.
        self.run_gemm_rs = maybe_init_gemm_rs(vllm_config, self.use_sequence_parallel)

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV4DecoderLayer(
                vllm_config,
                prefix=prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                aux_stream_list=aux_stream_list,
                candidate_block_buffer=self.candidate_block_buffer,
                engram_layout=self.engram_layout,
                engram_prefetch_stream=engram_prefetch_stream,
                run_gemm_rs=self.run_gemm_rs,
                mhc_stream=mhc_stream,
                fuse_mhc_all_reduce=self.fuse_mhc_all_reduce,
            ),
            prefix=f"{prefix}.layers",
        )
        if self.pipeline_relay is not None:
            self.pipeline_relay.configure(
                self.layers[self.start_layer].attn, vllm_config
            )
            replica = self.pipeline_relay.incoming.kv_source
            if replica is not None:
                # The replica is updated each step, so its first reader always gathers.
                replica_prefix = f"{prefix}.layers.{replica}.attn"
                first_reader = next(
                    (
                        layer.attn
                        for layer in islice(
                            self.layers, self.start_layer, self.end_layer
                        )
                        if layer.attn.compressed_cache_prefix == replica_prefix
                    ),
                    None,
                )
                if first_reader is not None:
                    first_reader.always_gathers_compressed_kv = True
        batch_cls = EngramBatch
        if engram_config and engram_config.peer_group_store is not None:
            from .ops.engram_pool import PoolEngramBatch as batch_cls
        self.engram_batch = batch_cls.create(
            [
                layer.engram
                for layer in islice(self.layers, self.start_layer, self.end_layer)
                if getattr(layer, "engram", None) is not None
            ],
            vllm_config.scheduler_config.max_num_batched_tokens,
        )
        # SM80 and SM90 gather the Engram columns, and the logits (in the
        # causal LM), with the Lamport kernel of columns.py.
        self.column_gathers = False
        if (is_ampere() or is_hopper()) and not self.use_sequence_parallel:
            from .specialized_decode.ampere.columns import supports_column_gathers

            self.column_gathers = supports_column_gathers(vllm_config)
        if self.column_gathers:
            self._init_engram_column_gathers(vllm_config)
        if self.fuse_mhc_all_reduce and vllm_config.lora_config is None:
            # A MoE's top-k finalize folds into the next layer's first mHC
            # boundary, which the last local layer lacks and an engram layer
            # replaces with its own all-reduce. Experts with LoRA always
            # finalize themselves.
            local_layers = list(islice(self.layers, self.start_layer, self.end_layer))
            for layer, successor in zip(local_layers, local_layers[1:]):
                assert isinstance(layer, DeepseekV4DecoderLayer)
                assert isinstance(successor, DeepseekV4DecoderLayer)
                if successor.engram is None:
                    layer.ffn.defer_finalize()

        # Decoder-side SWA bounded replay: in eager prefill steps the layers past
        # the last KV source run on each request's trailing window only
        # (decoder_replay_layers.py).
        self.decoder_replay_layers: DecoderReplayLayers | None = None
        self.decoder_replay_start = self.end_layer
        cut = max(config.kv_source_layer_ids)
        if (
            cut < self.end_layer - 1
            and self._decoder_replay_supported(vllm_config, cut)
            and self.layers[cut].attn.swa_cache_layer.bounded_replay
            and vllm_config.lora_config is None
        ):
            assert self.layers[cut].attn.compress_ratio <= 1
            # The last KV source writes every row's KV, then replays.
            self.decoder_replay_start = cut
            # The attention metadata keys the replay layers read.
            metadata_prefixes = set()
            for layer in islice(self.layers, cut, self.end_layer):
                attn = typing.cast(DeepseekV4DecoderLayer, layer).attn
                metadata_prefixes.add(attn.swa_cache_layer.prefix)
                if attn.compressed_cache_prefix is not None:
                    metadata_prefixes.add(attn.compressed_cache_prefix)
                if attn.indexer is not None:
                    metadata_prefixes.add(attn.indexer.k_cache.prefix)
            self.decoder_replay_layers = DecoderReplayLayers(
                config.sliding_window,
                self._run_replay_layers,
                self.layers[cut].write_kv,
                metadata_prefixes,
                self.layers[cut].attn.swa_cache_layer.prefix,
                lambda: any(i < cut for i in self.aux_hidden_state_layers),
            )
            logger.info_once(
                "Decoder SWA bounded replay: in eager prefill steps, layer %d "
                "writes its KV for every token, and the rest of it and layers "
                "%d-%d run on each request's last %d tokens only.",
                cut,
                cut + 1,
                self.end_layer - 1,
                config.sliding_window,
            )

        # The n-gram hash needs a slot-keyed rolling store of compressed ids
        # (chunked prefill / decode lookback); key it off the first local
        # layer's sliding-window KV cache. Only PP ranks owning an engram
        # layer need it.
        self.engram_hash: NgramHashState | None = None
        self.engram_dp_shared_memory = bool(
            vllm_config.engram_config and vllm_config.engram_config.dp_shared_memory
        )
        self.engram_swa_prefix: str | None = None
        if self.engram_layout is not None:
            engram = next(
                (
                    layer.engram
                    for layer in islice(self.layers, self.start_layer, self.end_layer)
                    if isinstance(layer, DeepseekV4DecoderLayer)
                    and layer.engram is not None
                ),
                None,
            )
            if engram is not None:
                # Shared host tables and GPU peer reads look up only local tokens.
                self.engram_dp_shared_memory = engram.embed_tokens.dp_size == 1
                first_layer = next(
                    iter(islice(self.layers, self.start_layer, self.end_layer))
                )
                swa_cache_module = first_layer.attn.swa_cache_layer
                self.engram_hash = NgramHashState(
                    vllm_config, self.engram_layout, swa_cache_module
                )
                self.engram_swa_prefix = swa_cache_module.prefix

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, self.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

        spec_config = vllm_config.speculative_config
        if get_pp_group().is_last_rank and needs_mtp_hidden_buffer(spec_config):
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                self.hc_dim,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        rep = (
            None
            if os.environ.get("HOPPER_NO_REPEMB")
            else getattr(self, "_hopper_replicated_embedding", None)
        )
        if rep is not None and 0 < input_ids.numel() <= 24 and rep.accepts(input_ids):
            emb, _ = rep(input_ids)
            return emb
        x = self.embed_tokens(input_ids)
        if not self.embed_tokens.reduce_results:
            x = boundary_all_reduce(x)
        return x

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        # PP intermediate tensors carry the multi-stream hidden_states
        # of shape (num_tokens, hc_mult, hidden_size) — V4 expands the
        # token embedding to hc_mult streams before the first decoder
        # layer and keeps that shape until the final hc collapse — plus the
        # (num_tokens, hc_mult) pre-mix the next rank's first layer needs
        # for its attention collapse.
        tensors = {
            "hidden_states": torch.zeros(
                (batch_size, self.hc_mult, self.config.hidden_size),
                dtype=dtype,
                device=device,
            ),
            "pre_mix": torch.zeros(
                (batch_size, self.hc_mult),
                dtype=torch.float32,
                device=device,
            ),
        }
        if self.pipeline_relay is not None:
            tensors.update(
                self.pipeline_relay.empty_tensors(
                    self.pipeline_relay.incoming, batch_size, device
                )
            )
        return IntermediateTensors(tensors)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        decode_step: "DecodeStep | None" = None,
    ) -> torch.Tensor | IntermediateTensors:
        # A specialized decode step (or Hopper SM90 low-batch decode) embeds from
        # a replicated copy of the table, which writes the first layer's hc streams too.
        embedding = (
            decode_step.executor.embedding
            if decode_step is not None and not self.use_sequence_parallel
            else (
                getattr(self, "_hopper_replicated_embedding", None)
                if not os.environ.get("HOPPER_NO_REPEMB")
                and not self.use_sequence_parallel
                and input_ids is not None
                and 0 < input_ids.shape[0] <= 24
                else None
            )
        )
        streams: torch.Tensor | None = None
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif embedding is not None and embedding.accepts(input_ids):
                hidden_states, streams = embedding(input_ids)
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            if self.pipeline_relay is not None:
                self.pipeline_relay.transfer(
                    positions,
                    self.topk_indices_buffer,
                    self.candidate_block_buffer,
                    intermediate_tensors,
                )

        if self.use_native_mega_moe:
            input_ids = input_ids.to(torch.int64)

        # Engram n-gram hashes for the whole (flattened) batch, computed once
        # on the full token stream — before any sequence-parallel sharding —
        # and consumed by the engram layers (1 and 14) below. Profile runs
        # (KV cache unbound) look up dead rows instead.
        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if (
            self.engram_hash is not None
            and input_ids is not None
            and is_forward_context_available()
        ):
            attn_metadata = get_forward_context().attn_metadata
            if isinstance(attn_metadata, list):
                attn_metadata = attn_metadata[dbo_current_ubatch_id()]
            if isinstance(attn_metadata, dict) and self.engram_hash.ensure_cache():
                assert self.engram_swa_prefix is not None
                swa_metadata = typing.cast(
                    "DeepseekSparseSWAMetadata", attn_metadata[self.engram_swa_prefix]
                )
                # Image-span tokens are dead: they break n-grams (hash op
                # takes True=dead) and their gate is zeroed (Engram.forward
                # takes True=keep).
                if lookback_token_ids is None:
                    raise NotImplementedError(
                        "engram needs `lookback_token_ids` from the model runner"
                    )
                _seam_ext = (
                    None
                    if (
                        os.environ.get("HOPPER_NO_VERIFY_SEAM")
                        or not is_hopper()
                        or not (0 < input_ids.shape[0] <= 24)
                        or input_ids.dtype != torch.int32
                        or lookback_token_ids.dtype != torch.int32
                        or positions.dtype != torch.int64
                    )
                    else _load_hopper_ext("hopper_verify_seam_v1")
                )
                if _seam_ext is not None:
                    from ..common.engram import DEAD_ID as _ENGRAM_DEAD_ID

                    engram_hashes, engram_mask = _seam_ext.fused_engram_hash_with_mask(
                        input_ids.contiguous(),
                        self.engram_hash.token_map,
                        positions.contiguous(),
                        swa_metadata.query_start_loc.contiguous(),
                        self.engram_hash.multipliers,
                        self.engram_hash.primes,
                        self.engram_hash.offsets,
                        lookback_token_ids,
                        int(self.engram_hash.pad_id),
                        int(_ENGRAM_DEAD_ID),
                        int(IMAGE_SENTINEL_BASE_ID),
                        torch.cuda.current_stream(input_ids.device).cuda_stream,
                    )
                else:
                    image_mask = image_sentinel_mask(input_ids)
                    engram_mask = ~image_mask
                    engram_hashes = self.engram_hash(
                        input_ids,
                        positions,
                        swa_metadata.query_start_loc,
                        image_mask,
                        lookback_token_ids,
                        image_sentinel_mask(lookback_token_ids),
                    )
            else:
                # DP-sharded lookups are collective, so a replica skipping the
                # hash still has to reach them; the memory profile also has to
                # see the Engram activations.
                engram_hashes, engram_mask = self.engram_hash.dummy_hashes(input_ids)
            if engram_hashes is not None:
                # Gather all Engram rows before entering the decoder layers.
                # One gather feeds every layer sharing the DP-split table.
                if self.engram_batch is not None:
                    self.engram_batch.prepare_embeddings(engram_hashes)
                else:
                    gathered_hashes = gather_engram_hashes(
                        engram_hashes, dp_shared_memory=self.engram_dp_shared_memory
                    )
                    for layer in islice(self.layers, self.start_layer, self.end_layer):
                        engram = getattr(layer, "engram", None)
                        if engram is not None:
                            engram.prepare_embeddings(
                                gathered_hashes[:, engram.layer_hash_index]
                            )
                mega_will_run = False
                if (
                    decode_step is None
                    and not self.use_sequence_parallel
                    and not self.use_native_mega_moe
                    and get_pp_group().is_first_rank
                    and get_pp_group().is_last_rank
                    and (
                        self.decoder_replay_layers is None
                        or not self.decoder_replay_layers.uses_replay_batch()
                    )
                    and is_hopper()
                    and os.environ.get("HOPPER_USE_MONOLITHIC_MEGA") == "1"
                    and not os.environ.get("HOPPER_NO_MEGA")
                    and not os.environ.get("HOPPER_NO_MEGA_TARGET")
                    and is_forward_context_available()
                ):
                    from .hopper_mega import get_hopper_mega_engine

                    _cand_mega = get_hopper_mega_engine(self, is_draft=False)
                    _mega_ok, _ = _cand_mega.can_run(
                        hidden_states.shape[0], positions, input_ids
                    )
                    mega_will_run = _mega_ok

                hopper_engram_pf = getattr(self, "_hopper_engram_prefetch", None)
                if (
                    not mega_will_run
                    and not os.environ.get("HOPPER_NO_ENGRAM_PF")
                    and hopper_engram_pf is not None
                    and decode_step is None
                    and not self.use_sequence_parallel
                    and 0 < engram_hashes.shape[0] <= 24
                    and torch.cuda.is_current_stream_capturing()
                    and not in_piecewise_cudagraph()
                ):
                    hopper_engram_pf.start(engram_hashes.shape[0])
                else:
                    hopper_engram_pf = None
            else:
                hopper_engram_pf = None
        else:
            hopper_engram_pf = None

        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, hidden_states
                )
            hidden_states = sp_shard(hidden_states)
            input_ids = sp_shard(input_ids)

        local_input_ids = input_ids
        if (
            input_ids is not None
            and self.parallel_config.prefill_context_parallel_size > 1
            and not self.parallel_config.enable_expert_parallel
        ):
            input_ids = get_pcp_group().all_gather(input_ids, dim=0)

        if decode_step is not None:
            return decode_step.run(
                hidden_states,
                positions,
                input_ids,
                engram_hashes,
                engram_mask,
                streams=streams,
            )

        if (
            not self.use_sequence_parallel
            and not self.use_native_mega_moe
            and get_pp_group().is_first_rank
            and get_pp_group().is_last_rank
            and (
                self.decoder_replay_layers is None
                or not self.decoder_replay_layers.uses_replay_batch()
            )
            and is_hopper()
            and os.environ.get("HOPPER_USE_MONOLITHIC_MEGA") == "1"
            and not os.environ.get("HOPPER_NO_MEGA")
            and not os.environ.get("HOPPER_NO_MEGA_TARGET")
            and is_forward_context_available()
            and hopper_engram_pf is None
        ):
            from .hopper_mega import get_hopper_mega_engine

            mega_engine = get_hopper_mega_engine(self, is_draft=False)
            mega_ok, mega_attn_meta = mega_engine.can_run(
                hidden_states.shape[0], positions, input_ids
            )
            if mega_ok and mega_attn_meta is not None:
                init_res = (
                    streams
                    if streams is not None
                    else (
                        hc_expand(hidden_states, self.hc_mult)
                        if hidden_states.dim() == 2
                        else hidden_states
                    )
                )
                mtp_buf = (
                    self._mtp_hidden_buffer[: init_res.shape[0]]
                    if self._mtp_hidden_buffer is not None
                    else None
                )
                hidden_out, aux_hidden_states = mega_engine.run(
                    init_res,
                    positions,
                    input_ids,
                    mega_attn_meta,
                    engram_hashes=engram_hashes,
                    engram_mask=engram_mask,
                    final_norm_w=self.norm.weight.data,
                    mtp_out=mtp_buf,
                )
                if len(aux_hidden_states) > 0:
                    return hidden_out, aux_hidden_states
                return hidden_out

        residual, post_mix, res_mix = None, None, None
        pre_mix: torch.Tensor | None = None
        if not get_pp_group().is_first_rank:
            assert intermediate_tensors is not None
            pre_mix = intermediate_tensors["pre_mix"]
            if self.use_sequence_parallel:
                pre_mix = sp_shard(pre_mix)
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
            range(self.start_layer, self.decoder_replay_start),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            aux_hidden_by_layer,
            engram_hashes,
            engram_mask,
            initial_streams=streams,
            engram_prefetch=hopper_engram_pf,
        )
        late_aux: list[torch.Tensor] = []
        _l39_tail_fused = False
        _can_fuse_decode_tail = (
            get_pp_group().is_last_rank
            and self._mtp_hidden_buffer is None
            and not self.use_sequence_parallel
            and is_hopper()
            and not os.environ.get("HOPPER_NO_MHC_V2")
            and not os.environ.get("HOPPER_NO_MHC_V3")
            and not os.environ.get("HOPPER_NO_VERIFY_SEAM")
            and 0 < positions.shape[0] <= 24
            and _load_hopper_ext("hopper_mhc_v3") is not None
        )
        if (
            self.decoder_replay_layers is not None
            and _can_fuse_decode_tail
            and not self.decoder_replay_layers.uses_replay_batch()
        ):
            hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
                range(self.decoder_replay_start, self.end_layer),
                hidden_states,
                positions,
                input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
                aux_hidden_by_layer,
            )
            assert isinstance(hidden_states, torch.Tensor)
            if self.fuse_mhc_all_reduce:
                hidden_states = boundary_all_reduce(hidden_states)
            _mhc_v3_tail = _load_hopper_ext("hopper_mhc_v3")
            assert _mhc_v3_tail is not None
            _m_tail = hidden_states.shape[0]
            _out_tail = torch.empty((_m_tail, 5120), dtype=torch.bfloat16, device=hidden_states.device)
            _final_aux = (
                torch.empty((_m_tail, 5120), dtype=torch.bfloat16, device=hidden_states.device)
                if self.end_layer in self.aux_hidden_state_layers
                else None
            )
            _mhc_v3_tail.mhc_post_collapse_v3(
                hidden_states.contiguous(),
                residual.contiguous(),
                post_mix.reshape(_m_tail, self.hc_mult).contiguous(),
                res_mix.contiguous(),
                pre_mix.contiguous(),
                self.norm.weight.data.contiguous(),
                None,
                _out_tail,
                _final_aux,
                float(self.norm.variance_epsilon),
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
            )
            if _final_aux is not None:
                aux_hidden_by_layer[self.end_layer] = _final_aux
            hidden_states = _out_tail
            _l39_tail_fused = True
        elif self.decoder_replay_layers is not None:
            hidden_states, pre_mix, *late_aux = self.decoder_replay_layers(
                hidden_states,
                positions,
                local_input_ids
                if self.decoder_replay_layers.replay_batch is not None
                else input_ids,
                pre_mix,
                post_mix,
                res_mix,
                residual,
            )
        elif (
            get_pp_group().is_last_rank
            and self._mtp_hidden_buffer is None
            and not self.use_sequence_parallel
            and self.end_layer not in self.aux_hidden_state_layers
            and is_hopper()
            and not os.environ.get("HOPPER_NO_VERIFY_SEAM")
            and isinstance(hidden_states, torch.Tensor)
            and 0 < hidden_states.shape[0] <= 24
            and hidden_states.shape[-1] == 5120
            and hidden_states.dtype == torch.bfloat16
            and residual is not None
            and post_mix is not None
            and res_mix is not None
            and pre_mix is not None
            and _load_hopper_ext("hopper_verify_seam_v1") is not None
        ):
            _seam_ext = _load_hopper_ext("hopper_verify_seam_v1")
            if self.fuse_mhc_all_reduce:
                hidden_states = boundary_all_reduce(hidden_states)
            hidden_states = _seam_ext.mhc_post_collapse_rmsnorm(
                hidden_states.contiguous(),
                residual.contiguous(),
                post_mix.reshape(hidden_states.shape[0], self.hc_mult).contiguous(),
                res_mix.contiguous(),
                pre_mix.contiguous(),
                self.norm.weight.data.contiguous(),
                None,
                float(self.norm.variance_epsilon),
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
            )
            _l39_tail_fused = True
        else:
            hidden_states = self._collapse(
                hidden_states,
                residual,
                post_mix,
                res_mix,
                aux_hidden_by_layer,
                full_num_tokens,
            )

        aux_hidden_states = [
            aux_hidden_by_layer[layer_id]
            for layer_id in self.aux_hidden_state_layers
            if layer_id in aux_hidden_by_layer
        ] + late_aux

        if not get_pp_group().is_last_rank:
            # PP transport expects tensors replicated across TP ranks.
            if self.use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "pre_mix": pre_mix,
                    **(
                        self.pipeline_relay.transfer(
                            positions,
                            self.topk_indices_buffer,
                            self.candidate_block_buffer,
                        )
                        if self.pipeline_relay is not None
                        else {}
                    ),
                }
            )

        # MTP needs full HC states; otherwise collapse and normalize locally
        # before gathering to reduce communication.
        if self._mtp_hidden_buffer is not None:
            if self.use_sequence_parallel:
                hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
                pre_mix = sp_all_gather(pre_mix)[:full_num_tokens]
            num_tokens = hidden_states.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(hidden_states.flatten(1))

        # Collapse the hc copies with the pre-mix from the last layer's FFN
        # mixes — the mix the reference applies via
        # ``last_layer.hc_pre(h, pre_mix)`` (v4.1 has no learned hc_head).
        if not _l39_tail_fused:
            assert pre_mix is not None
            _mhc_v3_c = (
                None
                if (
                    not is_hopper()
                    or os.environ.get("HOPPER_NO_MHC_V2")
                    or os.environ.get("HOPPER_NO_MHC_V3")
                )
                else _load_hopper_ext("hopper_mhc_v3")
            )
            if (
                _mhc_v3_c is not None
                and hidden_states.dim() == 3
                and 0 < hidden_states.shape[0] <= 24
                and hidden_states.shape[1] == 4
                and hidden_states.shape[2] == 5120
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_contiguous()
            ):
                _out_c = torch.empty(
                    (hidden_states.shape[0], 5120),
                    dtype=torch.bfloat16,
                    device=hidden_states.device,
                )
                _mhc_v3_c.mhc_post_collapse_v3(
                    None,
                    hidden_states,
                    None,
                    None,
                    pre_mix.contiguous(),
                    self.norm.weight.data.contiguous(),
                    None,
                    _out_c,
                    None,
                    float(self.norm.variance_epsilon),
                    torch.cuda.current_stream(hidden_states.device).cuda_stream,
                )
                hidden_states = _out_c
            else:
                hidden_states = hc_collapse_triton(hidden_states, pre_mix)
                hidden_states = self.norm(hidden_states)
        if self.use_sequence_parallel and self._mtp_hidden_buffer is None:
            # Without MTP, gather only the collapsed and normalized hidden states.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def _mega_gate_metadata(
        self, input_ids: torch.Tensor | None
    ) -> MegaGateRoutingMetadata | None:
        if not self.use_mega_gate:
            return None
        assert input_ids is not None
        return prepare_mega_gate_routing_metadata(
            input_ids,
            has_hash_routing=False,
            image_sentinel_base_id=IMAGE_SENTINEL_BASE_ID
            if getattr(self.config, "vision_n_layers", 0) > 0
            else None,
        )

    def _run_layers(
        self,
        layer_ids: range,
        hidden_states: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None,
        post_mix: torch.Tensor | None,
        res_mix: torch.Tensor | None,
        residual: torch.Tensor | None,
        aux_hidden_by_layer: dict[int, torch.Tensor],
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        *,
        initial_streams: torch.Tensor | None = None,
        engram_prefetch: typing.Any = None,
    ) -> tuple[
        torch.Tensor | MoEOutput, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        # Every layer's post runs inside the next layer's fused pre, so aux
        # hidden states are read back from there instead of recomputed.
        full_num_tokens = positions.shape[0]
        mega_gate_metadata = self._mega_gate_metadata(input_ids)
        from . import prefill_sp as _prefill_sp

        if _prefill_sp.is_eligible(
            self,
            layer_ids,
            hidden_states,
            positions,
            residual,
            initial_streams=initial_streams,
            engram_prefetch=engram_prefetch,
        ):
            import sys as _sys

            return _prefill_sp.run_layers_sp(
                _sys.modules[__name__],
                self,
                list(layer_ids),
                hidden_states,
                positions,
                input_ids,
                aux_hidden_by_layer,
                engram_hashes,
                engram_mask,
                mega_gate_metadata,
            )
        try:
            for idx in layer_ids:
                hidden_states, residual, post_mix, res_mix, pre_mix, previous_aux = (
                    self.layers[idx](
                        hidden_states,
                        positions,
                        input_ids,
                        pre_mix,
                        post_mix,
                        res_mix,
                        residual,
                        engram_hashes,
                        engram_mask,
                        capture_previous_aux=idx in self.aux_hidden_state_layers,
                        mega_gate_metadata=mega_gate_metadata,
                        initial_streams=initial_streams if idx == self.start_layer else None,
                        engram_prefetch=engram_prefetch,
                    )
                )
                if previous_aux is not None:
                    # idx is the one-based id of the layer whose post this is.
                    if self.use_sequence_parallel:
                        previous_aux = sp_all_gather(previous_aux)[:full_num_tokens]
                    aux_hidden_by_layer[idx] = previous_aux
        finally:
            if engram_prefetch is not None:
                engram_prefetch.join()
        assert residual is not None and post_mix is not None
        assert res_mix is not None and pre_mix is not None
        return hidden_states, residual, post_mix, res_mix, pre_mix

    def _collapse(
        self,
        hidden_states: torch.Tensor | MoEOutput,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        aux_hidden_by_layer: dict[int, torch.Tensor],
        full_num_tokens: int,
    ) -> torch.Tensor:
        # Without a successor boundary, the last layer finalized its own MoE.
        assert isinstance(hidden_states, torch.Tensor)
        # The last layer has no successor to fold its post into.
        if self.fuse_mhc_all_reduce:
            hidden_states = boundary_all_reduce(hidden_states)
        hidden_states = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)
        if self.end_layer in self.aux_hidden_state_layers:
            final_aux = hidden_states.mean(dim=1)
            if self.use_sequence_parallel:
                final_aux = sp_all_gather(final_aux)[:full_num_tokens]
            aux_hidden_by_layer[self.end_layer] = final_aux
        return hidden_states

    def _run_replay_layers(
        self,
        hidden_states: torch.Tensor | MoEOutput,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Layers `decoder_replay_start`.. on the given rows; returns their output,
        the last FFN's pre-mix and the aux hidden states they capture."""
        assert self.decoder_replay_layers is not None
        if (
            input_ids is not None
            and self.parallel_config.prefill_context_parallel_size > 1
            and not self.parallel_config.enable_expert_parallel
            and self.decoder_replay_layers.replay_batch is not None
        ):
            input_ids = get_pcp_group().all_gather(input_ids, dim=0)
        aux_hidden_by_layer: dict[int, torch.Tensor] = {}
        hidden_states, residual, post_mix, res_mix, pre_mix = self._run_layers(
            range(self.decoder_replay_start, self.end_layer),
            hidden_states,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            aux_hidden_by_layer,
        )
        hidden_states = self._collapse(
            hidden_states,
            residual,
            post_mix,
            res_mix,
            aux_hidden_by_layer,
            positions.shape[0],
        )
        return (
            hidden_states,
            pre_mix,
            *(
                aux_hidden_by_layer[layer_id]
                for layer_id in self.aux_hidden_state_layers
                if layer_id in aux_hidden_by_layer
            ),
        )

    def _init_engram_column_gathers(self, vllm_config: VllmConfig) -> None:
        """All-gather the TP-sharded Engram layers' heads and wkv output with
        the side-by-side Lamport kernel (`columns.py`). Collective over the
        TP group."""
        from .specialized_decode.ampere.columns import (
            all_gather_columns,
            init_column_gathers,
        )

        engrams = [
            layer.engram
            for layer in islice(self.layers, self.start_layer, self.end_layer)
            if getattr(layer, "engram", None) is not None
            and layer.engram.embed_tokens.tp_size > 1
            and layer.engram.embed_tokens.dp_size == 1
            and layer.engram._batch is None
        ]
        if not engrams:
            return
        dtype = vllm_config.model_config.dtype
        assert isinstance(dtype, torch.dtype)
        dtype_bytes = dtype.itemsize
        table = engrams[0].embed_tokens
        init_column_gathers(
            [
                # The staged BF16 rows of a rank's heads, and its wkv columns.
                table.part_n_hash_cols * table.dim * 2,
                engrams[0].wkv.output_size_per_partition * dtype_bytes,
            ]
        )
        for engram in engrams:
            engram.set_column_gather(all_gather_columns)

    def _decoder_replay_supported(self, vllm_config: VllmConfig, cut: int) -> bool:
        """Whether this rank may replay from layer `cut` on; warns when not."""
        parallel_config = vllm_config.parallel_config
        spec_config = vllm_config.speculative_config
        draft_config = spec_config.draft_model_config if spec_config else None
        draft_hf_config = getattr(draft_config, "hf_config", None)
        draft_window = getattr(draft_hf_config, "sliding_window", None)
        draft_layer_types = getattr(draft_hf_config, "layer_types", None) or ()
        window = self.config.sliding_window
        if self.start_layer > cut or self.end_layer < self.config.num_hidden_layers:
            reason = (
                "the pipeline stage holding the last KV source layer must also "
                "hold every layer after it"
            )
        elif self.use_sequence_parallel or parallel_config.use_ubatching:
            reason = (
                "the replay-layer batch shrinks per rank, which sequence and "
                "microbatching cannot follow"
            )
        elif any(i >= cut for i in getattr(self.config, "engram_layer_ids", ())):
            reason = "an Engram layer sits at or after the last KV source layer"
        elif draft_config is not None and (
            draft_window is None
            or draft_window > window
            or any(t != "sliding_attention" for t in draft_layer_types)
        ):
            reason = (
                f"the drafter (sliding window {draft_window}) reads hidden states "
                f"outside the target's {window}-token window"
            )
        else:
            return True
        logger.warning_once("Decoder SWA bounded replay is off: %s.", reason)
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
            ("compressor.fused_wkv_wgate", "compressor.wkv", 0),
            ("compressor.fused_wkv_wgate", "compressor.wgate", 1),
        ]
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        # Pre-compute expert mapping ONCE.
        expert_mapping = self.get_expert_mapping()

        # Block-FP8 shared experts: pad the intermediate up to the TP-uniform
        # block count so the standard loaders below slice it evenly (trailing
        # ranks land on the zero pad). SP / unquantized ones need no padding.
        pad_shared_expert = (
            getattr(self.quant_config, "weight_block_size", None) is not None
            and not self.use_sequence_parallel
        )

        for name, loaded_weight in weights:
            if name.startswith(("vision.", "aligner.", "image_")):
                # Vision weights are loaded by the outer multimodal wrapper.
                logger.warning_once("Skipping non-text weight: %s", name)
                continue
            if ".shared_experts." in name:
                if is_pp_missing_parameter(name, self):
                    continue
                experts = self.layers[extract_layer_index(name)].ffn.experts
                if getattr(experts, "has_fused_shared_experts", False):
                    loaded_params.add(
                        experts.load_shared_expert_weight(name, loaded_weight)
                    )
                    continue
            if pad_shared_expert and ".shared_experts." in name:
                loaded_weight = self._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if ".experts." in name:
                    continue
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                if is_pp_missing_parameter(name, self):
                    break
                if name not in params_dict:
                    head, _, leaf = name.rpartition(".")
                    suffixed = f"{head}.base_layer.{leaf}"
                    if suffixed in params_dict:
                        name = suffixed
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(name)
                break
            else:
                if ".experts." in name:
                    # E8M0 scales are stored as float8_e8m0fnu in
                    # checkpoints but the MoE param is uint8. copy_()
                    # would do a numeric conversion (e.g. 2^-7 → 0),
                    # destroying the raw exponent bytes.
                    if (
                        "weight_scale" in name
                        and loaded_weight.dtype == torch.float8_e8m0fnu
                    ):
                        loaded_weight = loaded_weight.view(torch.uint8)
                    name_mapped = None
                    for mapping in expert_mapping:
                        param_name, weight_name, expert_id, expert_shard_id = mapping
                        if weight_name not in name:
                            continue
                        name_mapped = name.replace(weight_name, param_name)
                        if is_pp_missing_parameter(name_mapped, self):
                            continue
                        param = params_dict[name_mapped]
                        # We should ask the weight loader to return success or not
                        # here since otherwise we may skip experts with other
                        # available replicas.
                        weight_loader = typing.cast(
                            Callable[..., bool], param.weight_loader
                        )
                        success = weight_loader(
                            param,
                            loaded_weight,
                            name_mapped,
                            shard_id=expert_shard_id,
                            expert_id=expert_id,
                            return_success=True,
                        )
                        if success:
                            name = name_mapped
                            break
                    if name_mapped is not None:
                        loaded_params.add(name_mapped)
                    continue
                else:
                    if is_pp_missing_parameter(name, self):
                        continue
                    # Non-LoRA params on a LoRA-wrapped module live at
                    # ``<head>.base_layer.<leaf>``; the checkpoint is plain.
                    if name not in params_dict:
                        head, _, leaf = name.rpartition(".")
                        suffixed = f"{head}.base_layer.{leaf}"
                        if suffixed in params_dict:
                            name = suffixed
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                    continue

        return loaded_params

    @staticmethod
    def _pad_shared_expert_weight(
        quant_config: QuantizationConfig | None,
        name: str,
        loaded_weight: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-pad a block-FP8 shared-expert weight/scale on its intermediate
        axis so the standard TP loaders split it into even, block-aligned shards
        (trailing ranks get the zero pad). gate (w1)/up (w3) [I, H] pad dim 0;
        down (w2 -> down_proj) [H, I] pads dim 1.
        """
        block_size = getattr(quant_config, "weight_block_size", None)
        assert block_size is not None
        # Round the intermediate axis up to a whole number of TP shards. The axis
        # is in elements for weights (step = block) and in blocks for scales.
        step = (
            1 if name.endswith(("weight_scale_inv", "weight_scale")) else block_size[0]
        )
        dim = 1 if ".down_proj." in name else 0
        mult = get_tensor_model_parallel_world_size() * step
        pad = cdiv(loaded_weight.shape[dim], mult) * mult - loaded_weight.shape[dim]
        if pad == 0:
            return loaded_weight
        pad_shape = list(loaded_weight.shape)
        pad_shape[dim] = pad
        return torch.cat([loaded_weight, loaded_weight.new_zeros(pad_shape)], dim=dim)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        first_layer = next(iter(islice(self.layers, self.start_layer, self.end_layer)))
        if first_layer.ffn.use_native_mega_moe:
            return make_deepseek_v4_expert_params_mapping(self.config.n_routed_experts)
        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=first_layer.ffn.n_redundant_experts,
        )

    def finalize_mhc_broadcast_weights(self) -> None:
        if not get_pp_group().is_first_rank or self.start_layer >= self.end_layer:
            return
        layer = self.layers[self.start_layer]
        if isinstance(layer, DeepseekV4DecoderLayer):
            broadcast = (
                layer.hc_attn_fn.detach()
                .view(-1, layer.hc_mult, layer.hidden_size)
                .sum(dim=1)
            )
            if layer.hc_attn_fn_broadcast is None:
                layer.hc_attn_fn_broadcast = broadcast
            else:
                layer.hc_attn_fn_broadcast.copy_(broadcast)
            if is_hopper() and not os.environ.get("HOPPER_NO_MHC_V2") and layer.hidden_size == 5120:
                mhc_v3_ext = (
                    None
                    if os.environ.get("HOPPER_NO_MHC_V3")
                    else _load_hopper_ext("hopper_mhc_v3")
                )
                if mhc_v3_ext is not None:
                    layer.hc_attn_fn_broadcast._hopper_mhc_hilo_v3 = mhc_v3_ext.pack_mhc_hilo_v3(
                        layer.hc_attn_fn_broadcast.detach().contiguous()
                    )
                mhc_ext = _load_hopper_ext("hopper_mhc_prod")
                if mhc_ext is not None:
                    layer.hc_attn_fn_broadcast._hopper_mhc_hilo = mhc_ext.pack_mhc_hilo(
                        layer.hc_attn_fn_broadcast.detach().contiguous()
                    )


def _linear_scale_param_name(vllm_config: VllmConfig, expert_dtype: str) -> str:
    """Parameter name the linear quant method registers for weight scales.

    Native MXFP8 checkpoints ([32, 32] blocks with MXFP4 experts) route linear
    layers through ModelOptLinearMethod, which registers `weight_scale`;
    block-FP8 linear layers register `weight_scale_inv`.
    """
    use_mxfp8 = (
        getattr(vllm_config.quant_config, "weight_block_size", None) == [32, 32]
        and expert_dtype == "fp4"
    )
    return "weight_scale" if use_mxfp8 else "weight_scale_inv"


def _make_deepseek_v4_weights_mapper(
    expert_dtype: str, linear_scale_name: str = "weight_scale_inv"
) -> WeightsMapper:
    if expert_dtype == "fp4":
        # MXFP4 experts use Mxfp4MoEMethod, which registers scales as
        # ``w{1,2,3}_weight_scale`` (no _inv suffix). Linear scales use the
        # parameter name registered by their quantization method.
        scale_regex = {
            # ``.base_layer.``-namespace variant (LoRA-wrapped experts).
            re.compile(
                r"(\.experts\.\d+\.w[123]\.base_layer)\.scale$"
            ): r"\1.weight_scale",
            re.compile(r"(\.experts\.\d+\.w[123])\.scale$"): r"\1.weight_scale",
            # The ``embed.weight`` -> ``embed_tokens.weight`` suffix rule
            # renames the engram fp8 table but not its scale; route the
            # scale explicitly to the same module.
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale_name}",
        }
    else:
        # FP8 experts use Fp8MoEMethod (block_quant=True), which registers
        # scales as ``w{13,2}_weight_scale_inv``. Map all ``.scale`` keys
        # there.
        scale_regex = {
            # ``.base_layer.``-namespace variant of the above.
            re.compile(
                r"(\.experts\.\d+\.w[123]\.base_layer)\.scale$"
            ): r"\1.weight_scale_inv",
            # Same engram reroute as the fp4 branch above.
            re.compile(r"(engram\.embed)\.scale$"): r"\1_tokens.weight_scale_inv",
            re.compile(r"\.scale$"): f".{linear_scale_name}",
        }
    return WeightsMapper(
        orig_to_new_prefix={
            "layers.": "model.layers.",
            "embed.": "model.embed.",
            "norm.": "model.norm.",
            "mtp.": "model.mtp.",
        },
        orig_to_new_regex=scale_regex,
        orig_to_new_suffix={
            "head.weight": "lm_head.weight",
            "embed.weight": "embed_tokens.weight",
            ".ffn.gate.bias": ".ffn.gate.e_score_correction_bias",
        },
        orig_to_new_substr={
            ".shared_experts.w2": ".shared_experts.down_proj",
            "mtp.": None,
            # The v4.1 checkpoint declares the VL arch even for text-only
            # use; the text backbone drops the vision-tower weights.
            "vision.": None,
            "aligner.": None,
            "image_": None,
        },
    )


class DeepseekV41LLMForCausalLM(
    nn.Module,
    SupportsPP,
    SupportsEagle3,
    SupportsLoRA,
    DeepseekV4MixtureOfExperts,
):
    model_cls = DeepseekV4Model

    # Default mapper assumes the original FP4-expert checkpoint layout.
    # Overridden per-instance in __init__ when expert_dtype != "fp4".
    hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper("fp4")

    packed_modules_mapping = {
        "gate_up_proj": ["w1", "w3"],
        "fused_wqa_wkv": ["wq_a", "wkv"],
        "fused_wkv_wgate": ["wkv", "wgate"],
    }

    # The MTP draft head is not LoRA-adapted.
    lora_skip_prefixes = ["mtp."]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        self.config = config
        # decode_backend=latency_specialized: a decode executor over self.model, built
        # by the model state once the weights are loaded.
        self.specialized_decode_config = specialized_decode_config(vllm_config)
        self.specialized_decode: SpecializedDecode | None = None
        # SM80 and SM90 record the metadata builds of FULL decode steps.
        self.records_decode_metadata = records_decode_metadata(vllm_config)
        expert_dtype = getattr(config, "expert_dtype", "fp4")
        self.hf_to_vllm_mapper = _make_deepseek_v4_weights_mapper(
            expert_dtype, _linear_scale_param_name(vllm_config, expert_dtype)
        )

        self.model = self.model_cls(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        if self.model.column_gathers and isinstance(self.lm_head, ParallelLMHead):
            # The vocabulary shards go through the Lamport gather; the DSpark
            # draft model's head (same shape) shares it.
            from .specialized_decode.ampere.columns import (
                AmpereLogitsProcessor,
                init_column_gathers,
            )

            head_dtype = vllm_config.model_config.head_dtype
            init_column_gathers(
                [self.lm_head.num_embeddings_per_partition * head_dtype.itemsize]
            )
            self.logits_processor = AmpereLogitsProcessor(config.vocab_size)
        else:
            self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        self.num_moe_layers = self.config.num_hidden_layers
        self.moe_layers: list[nn.Module] = []
        self.moe_mlp_layers: list[DeepseekV4MoE] = []
        example_moe: DeepseekV4MoE | None = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue
            if not isinstance(layer, DeepseekV4DecoderLayer):
                continue
            if isinstance(layer.ffn, DeepseekV4MoE):
                example_moe = layer.ffn
                self.moe_mlp_layers.append(layer.ffn)
                self.moe_layers.append(layer.ffn.experts)

        self.num_moe_layers = len(self.moe_layers)
        self.extract_moe_parameters(example_moe)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits

    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
        row_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        l12 = (
            None
            if os.environ.get("HOPPER_NO_LMHEAD12")
            else getattr(self.lm_head, "_hopper_l12", None)
        )
        m_out = (
            int(row_indices.numel())
            if row_indices is not None
            else (int(hidden_states.shape[0]) if hidden_states.dim() == 2 else 0)
        )
        if (
            l12 is not None
            and hidden_states.dim() == 2
            and 0 < m_out <= 16
            and hidden_states.shape[1] == 5120
            and hidden_states.dtype == torch.bfloat16
            and getattr(self.logits_processor, "scale", 1.0) == 1.0
            and getattr(self.logits_processor, "soft_cap", None) is None
            and not getattr(self.logits_processor, "logits_as_input", False)
            and getattr(self.logits_processor, "head_dtype", None) in (None, torch.bfloat16)
        ):
            l12_ext = _load_hopper_ext("hopper_lmhead_lossless12")
            if l12_ext is not None:
                pw, rp, cv, n_local, emin = l12
                return l12_ext.lmhead_lossless12_gemv(
                    hidden_states.contiguous(),
                    pw,
                    rp,
                    cv,
                    n_local,
                    emin,
                    row_indices.contiguous() if row_indices is not None else None,
                    None,
                    False,
                    torch.cuda.current_stream(hidden_states.device).cuda_stream,
                )
        if row_indices is not None:
            hidden_states = hidden_states[row_indices]
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def build_specialized_decode(self) -> "SpecializedDecode":
        from .specialized_decode.logits.logits import SpecializedDecodeLogitsProcessor
        from .specialized_decode.runtime.decode import SpecializedDecode

        assert self.specialized_decode_config is not None
        self.specialized_decode = SpecializedDecode.for_target(
            self.model, self.specialized_decode_config, self.lm_head
        )
        self.logits_processor = SpecializedDecodeLogitsProcessor(
            self.config.vocab_size, self.specialized_decode.all_gather
        )
        return self.specialized_decode

    def get_model_state_cls(self):
        if self.specialized_decode_config is not None:
            from .specialized_decode.runtime.model_state import (
                DeepseekV41SpecializedDecodeModelState,
            )

            return DeepseekV41SpecializedDecodeModelState
        if self.records_decode_metadata:
            from .specialized_decode.runtime.model_state import (
                DeepseekV41MetadataGraphModelState,
            )

            return DeepseekV41MetadataGraphModelState
        from .model_state import DeepseekV41ModelState

        return DeepseekV41ModelState

    @property
    def token_lookback_depth(self) -> int:
        """Tokens before a chunk start the engram hash needs; the model runner
        passes them as `lookback_token_ids`."""
        engram_hash = self.model.engram_hash
        return engram_hash.lookback_depth if engram_hash is not None else 0

    @property
    def decoder_replay_layers(self) -> DecoderReplayLayers | None:
        return self.model.decoder_replay_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        decode = self.specialized_decode
        step = None if decode is None else decode.plan(positions, intermediate_tensors)
        hidden_states = self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            decode_step=step,
        )
        return hidden_states

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        """Pre-collapse residual stream buffer (max_num_batched_tokens,
        hc_mult * hidden_size) for the MTP draft model. Populated by
        forward(); valid after each target step."""
        return getattr(self.model, "_mtp_hidden_buffer", None)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def process_weights_after_loading(self) -> None:
        self.model.finalize_mhc_broadcast_weights()
        config = self.model.vllm_config
        if config.engram_config and config.engram_config.use_thp:
            # Loading weights refills the file cache; release it before MADV_COLLAPSE.
            model_config = config.model_config
            drop_checkpoint_cache(
                model_config.model_weights or model_config.model,
                revision=model_config.revision,
                cache_dir=config.load_config.download_dir,
            )
            for layer in islice(
                self.model.layers, self.model.start_layer, self.model.end_layer
            ):
                if layer.engram is not None:
                    layer.engram.embed_tokens.collapse_huge_pages()

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

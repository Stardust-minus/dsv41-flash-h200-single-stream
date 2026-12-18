# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper SM90a Dual-TP (TP=4 & TP=8) Persistent Megakernel Engine for DeepSeek-V4.1.

Fuses the entire decode decoder stack (mHC Super-Seam + Attention Front/SparseMLA/Back
+ NVSwitch multimem.st Lamport AllReduce + Fused Router/Shared/MXFP4 MoE + Epilogue)
into a 396-CTA persistent grid (3 CTAs/SM on H200's 132 SMs), supporting BOTH:
  - Target model (40 layers, E=384, TOP_K=6, Engram L01/L14, Indexers L02..L36)
  - Draft model  (3 layers,  E=128, TOP_K=3, 1 single persistent launch!)

100% CUDA-graph native:
  - MegaWorkspace & MegaLayerDesc[] hold static weight/KV-cache pointers, packed ONCE
    outside CUDA graph capture.
  - Per-step dynamic pointers (positions, input_ids, is_padding, SWA/compressed indices,
    index-source handoff buffers) are passed by value in LaunchParams.
  - Zero side-stream TP collectives run concurrently with the 396-CTA grid barrier.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.base_router import get_moe_padding_mask
from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens

from .ops import mhc as mhc_ops
from .quantization import DeferringMarlinExperts, _load_hopper_ext
from .specialized_decode.ampere import rope_table_f32
from .specialized_decode.attention.aux_projections import (
    aux_projection_gemm,
    aux_projection_gemm_accepts,
)
from .specialized_decode.hopper import is_hopper

logger = init_logger(__name__)

_V4_RECORD_BYTES = 584
_SHARED_WORKSPACES: dict[int, "HopperMegaWorkspace"] = {}


def _is_mega_disabled(*, is_draft: bool) -> bool:
    if os.environ.get("HOPPER_NO_MEGA"):
        return True
    if is_draft and os.environ.get("HOPPER_NO_MEGA_DRAFT"):
        return True
    if not is_draft and os.environ.get("HOPPER_NO_MEGA_TARGET"):
        return True
    return False


class HopperMegaWorkspace:
    """Per-GPU persistent workspace shared cleanly between Target and Draft models."""

    def __init__(self, device: torch.device, ar: Any, ext: Any) -> None:
        self.device = device
        self.ext = ext
        self.tp = int(ar.tp)
        self.rank = int(ar.rank)
        self.capacity = int(ar.capacity)
        self.ar_id = id(ar)
        self.max_m = min(
            int(ext.MAX_M),
            self.capacity,
            mhc_ops.mhc_all_reduce_max_tokens(),
            int(ar.bt_min_rows) - 1,
        )

        max_m = int(ext.MAX_M)
        max_routes = int(ext.MAX_ROUTES)
        max_splits = int(ext.MAX_MLA_SPLITS)
        route_bytes = int(ext.ROUTE_RECORD_BYTES)

        # Allocate with torch.zeros so no uninitialized NaNs ever exist in scratch.
        t: dict[str, Any] = {
            "bar": torch.zeros(64, dtype=torch.int32, device=device),
            "arrived": torch.zeros(4096, dtype=torch.int32, device=device),
            "collapsed": torch.zeros((max_m, 5120), dtype=torch.bfloat16, device=device),
            "seam_sq": torch.zeros((320, max_m), dtype=torch.float32, device=device),
            "seam_pmix": torch.zeros((320, max_m, 25), dtype=torch.float32, device=device),
            "x_norm": torch.zeros((max_m, 5120), dtype=torch.bfloat16, device=device),
            "res_ping0": torch.zeros((max_m, 4, 5120), dtype=torch.bfloat16, device=device),
            "res_ping1": torch.zeros((max_m, 4, 5120), dtype=torch.bfloat16, device=device),
            "post_ping0": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
            "post_ping1": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
            "comb_ping0": torch.zeros((max_m, 4, 4), dtype=torch.float32, device=device),
            "comb_ping1": torch.zeros((max_m, 4, 4), dtype=torch.float32, device=device),
            "pre_ping0": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
            "pre_ping1": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
            "qr_kv_part": torch.zeros((2, max_m, 1792), dtype=torch.float32, device=device),
            "qr_kv": torch.zeros((max_m, 1792), dtype=torch.bfloat16, device=device),
            "qr": torch.zeros((max_m, 1280), dtype=torch.bfloat16, device=device),
            "kv": torch.zeros((max_m, 512), dtype=torch.bfloat16, device=device),
            "q": torch.zeros((max_m, 16, 512), dtype=torch.bfloat16, device=device),
            "mla_part": torch.zeros(
                (max_m, max_splits, 16, 512), dtype=torch.float32, device=device
            ),
            "mla_stats": torch.zeros(
                (max_m, max_splits, 16, 2), dtype=torch.float32, device=device
            ),
            "attn_out": torch.zeros((max_m, 16, 512), dtype=torch.bfloat16, device=device),
            "wo_a_part": torch.zeros((4, max_m, 2048), dtype=torch.float32, device=device),
            "wo_a_out": torch.zeros((max_m, 2048), dtype=torch.bfloat16, device=device),
            "router_part": torch.zeros((10, max_m, 384), dtype=torch.float32, device=device),
            "topk_weights": torch.zeros((max_m, 6), dtype=torch.float32, device=device),
            "topk_ids": torch.zeros((max_m, 6), dtype=torch.int32, device=device),
            "route_rec": torch.zeros(route_bytes, dtype=torch.uint8, device=device),
            "sh_gu_part": torch.zeros((4, max_m, 1152), dtype=torch.float32, device=device),
            "sh_mid": torch.zeros((max_m, 576), dtype=torch.bfloat16, device=device),
            "sh_out": torch.zeros((max_m, 5120), dtype=torch.bfloat16, device=device),
            "inter13_splits": torch.zeros(
                (4, max_routes, 1152), dtype=torch.float32, device=device
            ),
            "inter_out": torch.zeros((max_routes, 576), dtype=torch.bfloat16, device=device),
            "out_perm": torch.zeros((max_routes, 5120), dtype=torch.bfloat16, device=device),
            "local_ar_buf": torch.zeros((max_m, 5120), dtype=torch.bfloat16, device=device),
            "mailbox_local": ar._mailbox,
            "mailbox_multicast": int(ar._multicast),
            "stage_state": ar._stage_state,
            "rank": self.rank,
            "capacity_m": self.capacity,
        }
        self._tensors = t
        self.ws_buf = ext.pack_workspace(t)

        # Static handoff buffers (never aliased across concurrent kernels)
        local_heads = 64 // self.tp
        self.handoff_normed = torch.zeros((max_m, 5120), dtype=torch.bfloat16, device=device)
        self.handoff_qr = torch.zeros((max_m, 1280), dtype=torch.bfloat16, device=device)
        self.handoff_q = torch.zeros(
            (max_m, local_heads, 512), dtype=torch.bfloat16, device=device
        )
        self.engram_res = torch.zeros((max_m, 4, 5120), dtype=torch.bfloat16, device=device)
        self.engram_pre = torch.zeros((max_m, 4), dtype=torch.float32, device=device)


def _get_shared_workspace(device: torch.device, ar: Any, ext: Any) -> HopperMegaWorkspace:
    idx = device.index
    ws = _SHARED_WORKSPACES.get(idx)
    if ws is None or ws.ar_id != id(ar):
        ws = HopperMegaWorkspace(device, ar, ext)
        _SHARED_WORKSPACES[idx] = ws
    return ws


@dataclass
class _MegaSegment:
    layer_indices: list[int]
    layers_buf: torch.Tensor
    desc_stride: int
    epilogue: int
    starts_after_engram: int | None       # layer idx whose engram runs BEFORE this seg
    stops_at_indexer: int | None          # layer idx whose compressor/indexer runs AFTER this seg
    engram_after: int | None              # layer idx whose engram runs AFTER this seg (SETTLE_POST)
    settle_aux_layer_id: int | None       # 1-based aux id captured at SETTLE_POST (if any)
    uses_cmp_from_indexer: int | None     # layer idx of active index-source for this seg (or None)


def _to_f32_contig(t: torch.Tensor, keepalive: list[torch.Tensor]) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    c = t.float().contiguous()
    keepalive.append(c)
    return c


class HopperMegaEngine:
    """Pre-packed dual-TP persistent megakernel runner for Target or Draft model."""

    def __init__(self, model: Any, *, is_draft: bool) -> None:
        self.model = model
        self.is_draft = is_draft
        self._built = False
        self._disabled_reason: str | None = None
        self._kv_signature: tuple[int, ...] = ()
        self._keepalive: list[torch.Tensor] = []
        self._aux_bufs: dict[int, torch.Tensor] = {}
        self._segments: list[_MegaSegment] = []
        self._ws: HopperMegaWorkspace | None = None
        self._ext: Any = None
        self._tp = 0
        self._num_experts = 0
        self._top_k = 0
        self._routed_scaling_factor = 1.0
        self._swiglu_limit = 0.0
        self._rms_eps = 1e-20
        self._hc_eps = 1e-6
        self._norm_eps = 1e-20
        self._image_sentinel_lo = 0
        self._aux_layers: tuple[int, ...] = ()
        self._idx_events: dict[int, list[torch.cuda.Event]] = {}

    def _compute_kv_signature(self) -> tuple[int, ...]:
        sig: list[int] = []
        for layer in self._iter_layers():
            attn = layer.attn
            swa = attn.swa_cache_layer.kv_cache
            sig.append(swa.data_ptr() if swa.numel() > 0 else 0)
            if attn.compress_ratio > 0:
                cmp_c = attn._compressed_kv_cache()
                sig.append(cmp_c.data_ptr() if (cmp_c is not None and cmp_c.numel() > 0) else 0)
        return tuple(sig)

    def _iter_layers(self) -> list[Any]:
        if self.is_draft:
            return list(self.model.layers)
        return [
            self.model.layers[i]
            for i in range(self.model.start_layer, self.model.end_layer)
        ]

    def _try_build(self) -> bool:
        if _is_mega_disabled(is_draft=self.is_draft):
            return False
        if not is_hopper():
            return False

        # Never allocate/cudaMemcpy inside CUDA graph capture!
        if torch.cuda.is_current_stream_capturing():
            return self._built

        cur_sig = self._compute_kv_signature()
        if not cur_sig or any(p == 0 for p in cur_sig):
            # KV cache not yet bound (e.g. during memory profiling)
            return False

        cur_aux = (
            tuple(int(x) for x in getattr(self.model, "aux_hidden_state_layers", ()))
            if not self.is_draft
            else ()
        )
        if self._built and cur_sig == self._kv_signature and cur_aux == self._aux_layers:
            ar = mhc_ops._all_reduce_mhc
            if self._ws is not None and ar is not None and self._ws.ar_id == id(ar):
                return True

        if self._disabled_reason is not None and cur_sig == self._kv_signature and cur_aux == self._aux_layers:
            return False

        def _disable(reason: str) -> bool:
            self._disabled_reason = reason
            self._kv_signature = cur_sig
            self._aux_layers = cur_aux
            logger.warning_once(
                "DeepSeek-V4.1 Hopper Megakernel disabled (%s): %s",
                "Draft" if self.is_draft else "Target",
                reason,
            )
            return False

        ext = _load_hopper_ext("hopper_megakernel")
        router_ext = _load_hopper_ext("hopper_fused_router_prod")
        if ext is None or router_ext is None:
            return _disable("missing hopper_megakernel or hopper_fused_router_prod .so")

        ar = mhc_ops._all_reduce_mhc
        if ar is None or not int(getattr(ar, "_multicast", 0)):
            return _disable("AllReduceMHC multicast not ready")

        tp = get_tensor_model_parallel_world_size()
        if tp not in (4, 8) or int(ar.tp) != tp:
            return _disable(f"unsupported tp={tp} (ar.tp={ar.tp})")

        if not self.is_draft:
            pp = get_pp_group()
            if not (pp.is_first_rank and pp.is_last_rank):
                return _disable("PP > 1 not supported")
            if getattr(self.model, "use_sequence_parallel", False):
                return _disable("sequence parallel not supported")
            if getattr(self.model, "vllm_config", None) is not None and (
                self.model.vllm_config.lora_config is not None
                or self.model.vllm_config.parallel_config.prefill_context_parallel_size > 1
                or self.model.vllm_config.parallel_config.use_ubatching
            ):
                return _disable("LoRA / PCP / ubatching not supported")
            final_norm = getattr(self.model, "norm", None)
            if (
                final_norm is None
                or not hasattr(final_norm, "weight")
                or final_norm.weight.dtype != torch.bfloat16
                or not final_norm.weight.is_contiguous()
            ):
                return _disable("final norm weight mismatch")
        else:
            if getattr(self.model, "use_sequence_parallel", False):
                return _disable("draft sequence parallel not supported")

        layers = self._iter_layers()
        if not layers:
            return _disable("no layers")

        local_heads = 64 // tp
        local_groups = 8 // tp
        n_inter_real = 2304 // tp
        n_inter_pad = 576 if tp == 4 else 320
        expected_e = 128 if self.is_draft else 384
        expected_k = 3 if self.is_draft else 6

        layer0 = layers[0]
        device = layer0.attn_norm.weight.device
        ws = _get_shared_workspace(device, ar, ext)
        if ws.max_m <= 0:
            return _disable("workspace max_m <= 0")

        self._keepalive = []
        aux_layers = cur_aux
        aux_bufs: dict[int, torch.Tensor] = {}
        for lid in aux_layers:
            aux_bufs[lid] = torch.zeros(
                (int(ext.MAX_M), 5120), dtype=torch.bfloat16, device=device
            )

        rms_eps = float(layer0.rms_norm_eps)
        hc_eps = float(layer0.hc_eps)
        norm_eps = float(layer0.attn_norm.variance_epsilon)
        routed_scaling = float(layer0.ffn.routed_scaling_factor)
        swiglu_lim = float(layer0.ffn.swiglu_limit) if layer0.ffn.swiglu_limit is not None else 0.0
        img_sentinel = int(getattr(layer0.ffn, "image_sentinel_lo", 0) or 0)

        # Validate & extract static per-layer descriptor dicts
        base_descs: list[dict[str, Any]] = []
        for idx, layer in enumerate(layers):
            if (
                getattr(layer, "hidden_size", 0) != 5120
                or getattr(layer, "hc_mult", 0) != 4
                or getattr(layer, "hc_sinkhorn_iters", 0) != 20
                or float(getattr(layer, "hc_post_alpha", 0.0)) != 2.0
                or float(layer.rms_norm_eps) != rms_eps
                or float(layer.hc_eps) != hc_eps
                or float(layer.attn_norm.variance_epsilon) != norm_eps
                or float(layer.ffn_norm.variance_epsilon) != norm_eps
                or layer.attn_norm.weight.dtype != torch.bfloat16
                or not layer.attn_norm.weight.is_contiguous()
                or layer.ffn_norm.weight.dtype != torch.bfloat16
                or not layer.ffn_norm.weight.is_contiguous()
            ):
                return _disable(f"layer {idx} mHC/norm mismatch")

            attn = layer.attn
            if (
                attn.use_pcp
                or attn.kv_mxfp8
                or attn.accepts_unnormed_unroped_query
                or attn._can_fuse_query_quant
                or attn.q_lora_rank != 1280
                or attn.head_dim != 512
                or attn.o_lora_rank != 1024
                or attn.n_local_heads != local_heads
                or attn.padded_heads != local_heads
                or attn.n_local_groups != local_groups
                or abs(float(attn.scale) - (512.0 ** -0.5)) > 1e-6
                or float(attn.q_norm.variance_epsilon) != norm_eps
                or float(attn.kv_norm.variance_epsilon) != norm_eps
                or attn.q_norm.weight.dtype != torch.bfloat16
                or not attn.q_norm.weight.is_contiguous()
                or attn.kv_norm.weight.dtype != torch.bfloat16
                or not attn.kv_norm.weight.is_contiguous()
                or (attn.compressor is None and attn.indexer is not None and attn.indexer.owns_k)
            ):
                return _disable(f"layer {idx} attn mismatch")

            wqa_g = getattr(getattr(getattr(attn.fused_wqa_wkv, "quant_method", None), "kernel", None), "gemv", None)
            wqb_g = getattr(getattr(getattr(attn.wq_b, "quant_method", None), "kernel", None), "gemv", None)
            woa_g = getattr(attn.wo_a, "_hopper_wo_a_gemv", None)
            wob_g = getattr(getattr(getattr(attn.wo_b, "quant_method", None), "kernel", None), "gemv", None)
            if (
                wqa_g is None or wqa_g[0].shape != (112, 160, 512)
                or wqb_g is None or wqb_g[0].shape != (local_heads * 32, 40, 512)
                or woa_g is None or woa_g[0].shape != (local_groups, 64, 128, 512)
                or wob_g is None or wob_g[0].shape != (320, local_groups * 32, 512)
            ):
                return _disable(f"layer {idx} attn packed FP8 GEMV weights missing/mismatch")

            swa_cache = attn.swa_cache_layer.kv_cache
            if (
                swa_cache.dtype != torch.uint8
                or swa_cache.ndim != 3
                or swa_cache.shape[2] != _V4_RECORD_BYTES
                or swa_cache.stride(1) != _V4_RECORD_BYTES
                or swa_cache.stride(2) != 1
                or swa_cache.data_ptr() % 4 != 0
                or swa_cache.stride(0) % 4 != 0
            ):
                return _disable(f"layer {idx} SWA V4 cache mismatch: {tuple(swa_cache.shape)}")

            has_cmp = attn.compress_ratio > 0
            cmp_cache = attn._compressed_kv_cache() if has_cmp else None
            if has_cmp:
                if (
                    cmp_cache is None
                    or cmp_cache.dtype != torch.uint8
                    or cmp_cache.ndim != 3
                    or cmp_cache.shape[2] != _V4_RECORD_BYTES
                    or cmp_cache.stride(1) != _V4_RECORD_BYTES
                    or cmp_cache.stride(2) != 1
                    or cmp_cache.data_ptr() % 4 != 0
                    or cmp_cache.stride(0) % 4 != 0
                ):
                    return _disable(f"layer {idx} compressed V4 cache mismatch")

            cos_sin = rope_table_f32(attn.rotary_emb)
            if cos_sin.dtype != torch.float32 or cos_sin.stride(1) != 1:
                return _disable(f"layer {idx} cos_sin mismatch")

            ffn = layer.ffn
            if (
                ffn.use_native_mega_moe
                or ffn.use_sequence_parallel
                or ffn.experts.moe_config.ep_size != 1
                or ffn.experts.moe_config.dp_size != 1
                or ffn.n_routed_experts != expected_e
                or ffn.n_activated_experts != expected_k
                or not ffn.renormalize
                or ffn.scoring_func != "sqrtsoftplus"
                or ffn.gate.tid2eid is not None
                or ffn.gate.e_score_correction_bias is None
                or float(ffn.routed_scaling_factor) != routed_scaling
                or float(ffn.swiglu_limit or 0.0) != swiglu_lim
            ):
                return _disable(f"layer {idx} MoE config mismatch")

            w_pack = getattr(ffn.gate, "_hopper_w_pack", None)
            if w_pack is None:
                if (
                    ffn.gate.weight.dtype == torch.bfloat16
                    and ffn.gate.weight.shape == (expected_e, 5120)
                ):
                    w_pack = router_ext.pack_router_weight(ffn.gate.weight.data.contiguous())
                    ffn.gate._hopper_w_pack = w_pack
                else:
                    return _disable(f"layer {idx} router weight mismatch")

            routed_layer = ffn.experts.routed_experts
            routed_layer._ensure_moe_quant_config_init()
            qm = getattr(routed_layer, "quant_method", None)
            exp = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
            if (
                not isinstance(exp, DeferringMarlinExperts)
                or routed_layer.w13_weight.shape != (expected_e, 320, n_inter_pad * 4)
                or routed_layer.w2_weight.shape != (expected_e, n_inter_pad // 16, 10240)
                or not routed_layer.w13_weight.is_contiguous()
                or not routed_layer.w2_weight.is_contiguous()
                or exp.w1_scale is None
                or exp.w2_scale is None
                or exp.w1_scale.element_size() != 1
                or exp.w2_scale.element_size() != 1
                or exp.w1_scale.shape != (expected_e, 160, n_inter_pad * 2)
                or exp.w2_scale.shape != (expected_e, n_inter_pad // 32, 5120)
                or not exp.w1_scale.is_contiguous()
                or not exp.w2_scale.is_contiguous()
                or exp.w1_bias is not None
                or exp.w2_bias is not None
                or exp.g1_alphas is not None
                or exp.g2_alphas is not None
                or exp.w1_zp is not None
                or exp.w2_zp is not None
            ):
                return _disable(
                    f"layer {idx} Marlin MXFP4 shape mismatch: "
                    f"w13={tuple(routed_layer.w13_weight.shape)} "
                    f"w2={tuple(routed_layer.w2_weight.shape)} "
                    f"s1={None if exp is None or exp.w1_scale is None else tuple(exp.w1_scale.shape)} "
                    f"s2={None if exp is None or exp.w2_scale is None else tuple(exp.w2_scale.shape)}"
                )

            sh = getattr(ffn, "shared_experts", None)
            sh_w13_w = sh_w13_s = sh_w2_w = sh_w2_s = None
            if sh is not None:
                g1 = getattr(getattr(getattr(sh.gate_up_proj, "quant_method", None), "kernel", None), "gemv", None)
                g2 = getattr(getattr(getattr(sh.down_proj, "quant_method", None), "kernel", None), "gemv", None)
                act_fn = getattr(sh, "act_fn", None)
                sh_lim = float(getattr(act_fn, "swiglu_limit", 0.0) or 0.0)
                if (
                    g1 is None or g1[0].shape != (2 * n_inter_real // 16, 160, 512)
                    or g2 is None or g2[0].shape != (320, n_inter_real // 32, 512)
                    or getattr(sh.gate_up_proj, "bias", None) is not None
                    or getattr(sh.down_proj, "bias", None) is not None
                    or getattr(act_fn, "alpha", 1.0) != 1.0
                    or getattr(act_fn, "beta", 0.0) != 0.0
                    or sh_lim != swiglu_lim
                ):
                    return _disable(f"layer {idx} shared expert mismatch")
                sh_w13_w, sh_w13_s = g1[0], g1[1]
                sh_w2_w, sh_w2_s = g2[0], g2[1]

            bias_vl = getattr(ffn.gate, "bias_vl", None)
            bias_vl_t = _to_f32_contig(bias_vl.data, self._keepalive) if bias_vl is not None else None
            sink_t = _to_f32_contig(attn.attn_sink.data[:local_heads], self._keepalive)

            base_descs.append({
                "hc_attn_fn": _to_f32_contig(layer.hc_attn_fn.data, self._keepalive),
                "hc_attn_scale": _to_f32_contig(layer.hc_attn_scale.data, self._keepalive),
                "hc_attn_base": _to_f32_contig(layer.hc_attn_base.data, self._keepalive),
                "attn_norm_w": layer.attn_norm.weight.data,
                "wqa_wkv_w": wqa_g[0],
                "wqa_wkv_s": wqa_g[1],
                "q_norm_w": attn.q_norm.weight.data,
                "kv_norm_w": attn.kv_norm.weight.data,
                "wq_b_w": wqb_g[0],
                "wq_b_s": wqb_g[1],
                "attn_sink": sink_t,
                "cos_sin": cos_sin,
                "cos_sin_stride": int(cos_sin.stride(0)),
                "wo_a_w": woa_g[0],
                "wo_a_s": woa_g[1],
                "wo_b_w": wob_g[0],
                "wo_b_s": wob_g[1],
                "swa_kv_cache": swa_cache,
                "swa_block_bytes": int(swa_cache.stride(0)),
                "swa_block_size": int(swa_cache.shape[1]),
                "cmp_kv_cache": cmp_cache,
                "cmp_block_bytes": int(cmp_cache.stride(0)) if cmp_cache is not None else 0,
                "cmp_block_size": int(cmp_cache.shape[1]) if cmp_cache is not None else 0,
                "hc_ffn_fn": _to_f32_contig(layer.hc_ffn_fn.data, self._keepalive),
                "hc_ffn_scale": _to_f32_contig(layer.hc_ffn_scale.data, self._keepalive),
                "hc_ffn_base": _to_f32_contig(layer.hc_ffn_base.data, self._keepalive),
                "ffn_norm_w": layer.ffn_norm.weight.data,
                "router_w_pack": w_pack,
                "router_bias": _to_f32_contig(ffn.gate.e_score_correction_bias.data, self._keepalive),
                "router_bias_vl": bias_vl_t,
                "sh_w13_w": sh_w13_w,
                "sh_w13_s": sh_w13_s,
                "sh_w2_w": sh_w2_w,
                "sh_w2_s": sh_w2_s,
                "moe_w13": routed_layer.w13_weight.data,
                "moe_s13": exp.w1_scale,
                "moe_w2": routed_layer.w2_weight.data,
                "moe_s2": exp.w2_scale,
                "aux_out": aux_bufs.get(idx, None),
                "flags": 0,
            })

        # Partition layers into static megakernel segments (splitting at Engram & Index-Source)
        segments: list[_MegaSegment] = []
        cur_indices: list[int] = []
        cur_descs: list[dict[str, Any]] = []
        cur_starts_after_engram: int | None = None
        cur_cmp_indexer: int | None = None
        active_indexer: int | None = None
        prev_was_engram = False

        def flush_segment(
            *,
            epilogue: int,
            stops_at_indexer: int | None = None,
            engram_after: int | None = None,
            settle_aux_layer_id: int | None = None,
        ) -> None:
            nonlocal cur_indices, cur_descs, cur_starts_after_engram, cur_cmp_indexer
            assert cur_descs
            buf = ext.pack_layer_descs(cur_descs, layer0.attn_norm.weight)
            desc_stride = buf.numel() // len(cur_descs)
            segments.append(
                _MegaSegment(
                    layer_indices=cur_indices,
                    layers_buf=buf,
                    desc_stride=desc_stride,
                    epilogue=epilogue,
                    starts_after_engram=cur_starts_after_engram,
                    stops_at_indexer=stops_at_indexer,
                    engram_after=engram_after,
                    settle_aux_layer_id=settle_aux_layer_id,
                    uses_cmp_from_indexer=cur_cmp_indexer,
                )
            )
            cur_indices = []
            cur_descs = []
            cur_starts_after_engram = None
            cur_cmp_indexer = None

        n_layers = len(layers)
        for idx, layer in enumerate(layers):
            has_engram = getattr(layer, "engram", None) is not None
            has_indexer = (
                layer.attn.indexer is not None or layer.attn.compressor is not None
            )
            has_cmp = layer.attn.compress_ratio > 0

            # If this layer has Engram, settle the previous segment first so Engram
            # sees the exact post-mixed residual stream on main_stream.
            if has_engram and cur_descs:
                flush_segment(
                    epilogue=int(ext.EPILOGUE_SETTLE_POST),
                    engram_after=idx,
                    settle_aux_layer_id=idx if idx in aux_bufs else None,
                )
                cur_starts_after_engram = idx
                prev_was_engram = True

            if not cur_descs and has_cmp and not has_indexer:
                cur_cmp_indexer = active_indexer

            # Build front (or full) descriptor for layer idx
            fold = (idx > 0) and (not prev_was_engram)
            prev_was_engram = False

            if has_indexer:
                # Front half stops after Attn Front -> Python runs compressor + indexer!
                front_d = dict(base_descs[idx])
                fl = int(ext.FLAG_STOP_AFTER_FRONT)
                if fold:
                    fl |= int(ext.FLAG_FOLD_ATTN_SEAM)
                if idx in aux_bufs and fold:
                    fl |= int(ext.FLAG_CAPTURE_AUX)
                else:
                    front_d["aux_out"] = None
                front_d["flags"] = fl
                cur_indices.append(idx)
                cur_descs.append(front_d)
                flush_segment(
                    epilogue=int(ext.EPILOGUE_NONE),
                    stops_at_indexer=idx,
                )

                # Back half begins next segment at SparseMLA with the newly computed topk!
                active_indexer = idx
                back_d = dict(base_descs[idx])
                bfl = int(ext.FLAG_START_AT_BACK)
                if has_cmp:
                    bfl |= int(ext.FLAG_HAS_COMPRESSED)
                    cur_cmp_indexer = active_indexer
                back_d["aux_out"] = None
                back_d["flags"] = bfl
                cur_indices.append(idx)
                cur_descs.append(back_d)
                self._idx_events[idx] = [torch.cuda.Event() for _ in range(4)]
            else:
                d = dict(base_descs[idx])
                fl = 0
                if fold:
                    fl |= int(ext.FLAG_FOLD_ATTN_SEAM)
                if has_cmp:
                    fl |= int(ext.FLAG_HAS_COMPRESSED)
                    cur_cmp_indexer = active_indexer
                if idx in aux_bufs and fold:
                    fl |= int(ext.FLAG_CAPTURE_AUX)
                else:
                    d["aux_out"] = None
                d["flags"] = fl
                cur_indices.append(idx)
                cur_descs.append(d)

        # Final segment ends with EPILOGUE_FINAL_COLLAPSE
        flush_segment(epilogue=int(ext.EPILOGUE_FINAL_COLLAPSE))

        self._ws = ws
        self._ext = ext
        self._tp = tp
        self._num_experts = expected_e
        self._top_k = expected_k
        self._routed_scaling_factor = routed_scaling
        self._swiglu_limit = swiglu_lim
        self._rms_eps = rms_eps
        self._hc_eps = hc_eps
        self._norm_eps = norm_eps
        self._image_sentinel_lo = img_sentinel
        self._aux_layers = aux_layers
        self._aux_bufs = aux_bufs
        self._segments = segments
        self._kv_signature = cur_sig
        self._disabled_reason = None
        self._built = True

        logger.info(
            "DeepSeek-V4.1 Hopper Megakernel READY (%s, TP=%d, layers=%d, segs=%d, E=%d, K=%d, max_M=%d)",
            "Draft" if self.is_draft else "Target",
            tp,
            n_layers,
            len(segments),
            expected_e,
            expected_k,
            ws.max_m,
        )
        return True

    def can_run(
        self,
        num_tokens: int,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[bool, dict[str, Any] | None]:
        if _is_mega_disabled(is_draft=self.is_draft):
            return False, None
        if in_piecewise_cudagraph():
            return False, None
        if not self._try_build():
            return False, None
        assert self._ws is not None
        if not (0 < num_tokens <= self._ws.max_m):
            return False, None
        if (
            positions.dtype != torch.int64
            or not positions.is_contiguous()
            or positions.shape[0] < num_tokens
        ):
            return False, None
        if input_ids is not None and (
            input_ids.dtype not in (torch.int32, torch.int64)
            or not input_ids.is_contiguous()
            or input_ids.shape[0] < num_tokens
        ):
            return False, None

        fc = get_forward_context()
        attn_metadata = fc.attn_metadata
        if not isinstance(attn_metadata, dict):
            return False, None

        layers = self._iter_layers()
        # Validate pure decode metadata across all layers
        checked_prefixes: set[str] = set()
        for layer in layers:
            swa_prefix = layer.attn.swa_cache_layer.prefix
            if swa_prefix not in checked_prefixes:
                checked_prefixes.add(swa_prefix)
                sm = attn_metadata.get(swa_prefix)
                if (
                    sm is None
                    or sm.num_prefill_tokens != 0
                    or sm.num_decode_tokens != num_tokens
                    or sm.slot_mapping is None
                    or sm.decode_swa_indices is None
                    or sm.decode_swa_lens is None
                    or sm.slot_mapping.dtype != torch.int64
                    or not sm.slot_mapping.is_contiguous()
                    or sm.slot_mapping.shape[0] < num_tokens
                    or sm.decode_swa_indices.dtype != torch.int32
                    or sm.decode_swa_lens.dtype != torch.int32
                    or not sm.decode_swa_lens.is_contiguous()
                ):
                    return False, None
            if layer.attn.compress_ratio > 0:
                cp = layer.attn.compressed_cache_prefix
                if cp is None or attn_metadata.get(cp) is None:
                    return False, None
        return True, attn_metadata

    def _run_index_source_handoff(
        self,
        layer_idx: int,
        layer: Any,
        m: int,
        normed: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn = layer.attn
        indexer = attn.indexer
        compressor = attn.compressor
        assert indexer is not None

        main_stream = torch.cuda.current_stream(normed.device)
        aux_streams = attn.aux_stream_list
        use_aux_gemm = m <= 18
        wp = indexer.weights_proj
        wp_w = wp.weight

        if (
            compressor is not None
            and aux_streams is not None
            and len(aux_streams) >= 2
        ):
            aux0, aux1 = aux_streams[0], aux_streams[1]
            ev_start, ev_latent, ev_aux0, ev_aux1 = self._idx_events[layer_idx]
            ev_start.record(main_stream)

            with torch.cuda.stream(aux0):
                aux0.wait_event(ev_start)
                kv_w = compressor.fused_wkv_wgate.weight
                if use_aux_gemm and aux_projection_gemm_accepts([kv_w]):
                    kv_score = aux_projection_gemm(normed, kv_w)
                else:
                    kv_score = compressor.fused_wkv_wgate(normed)
                latent = compressor(kv_score, positions)
                ev_latent.record(aux0)
                if indexer.owns_k:
                    indexer._produce_k(latent, positions, attn.indexer_rotary_emb)
                ev_aux0.record(aux0)

            with torch.cuda.stream(aux1):
                aux1.wait_event(ev_start)
                if use_aux_gemm and aux_projection_gemm_accepts([wp_w]):
                    indexer_weights = aux_projection_gemm(
                        normed, wp_w, output_dtype=wp_w.dtype
                    )
                else:
                    indexer_weights = wp(normed)[0]
                index_q, index_q_scale, index_weights_out = indexer.forward_q(
                    qr, None, indexer_weights, positions, attn.indexer_rotary_emb
                )
                aux1.wait_event(ev_latent)
                compressor.insert_cache(latent, positions, attn.rotary_emb)
                ev_aux1.record(aux1)

            main_stream.wait_event(ev_aux0)
            main_stream.wait_event(ev_aux1)
            normed.record_stream(aux0)
            normed.record_stream(aux1)
            qr.record_stream(aux1)
            positions.record_stream(aux0)
            positions.record_stream(aux1)
            latent.record_stream(aux1)
            if isinstance(index_q, torch.Tensor):
                index_q.record_stream(main_stream)
            if isinstance(index_q_scale, torch.Tensor):
                index_q_scale.record_stream(main_stream)
            if isinstance(index_weights_out, torch.Tensor):
                index_weights_out.record_stream(main_stream)
        else:
            if compressor is not None:
                kv_w = compressor.fused_wkv_wgate.weight
                if use_aux_gemm and aux_projection_gemm_accepts([kv_w]):
                    kv_score = aux_projection_gemm(normed, kv_w)
                else:
                    kv_score = compressor.fused_wkv_wgate(normed)
                latent = compressor(kv_score, positions)
                if indexer.owns_k:
                    indexer._produce_k(latent, positions, attn.indexer_rotary_emb)
                compressor.insert_cache(latent, positions, attn.rotary_emb)
            if use_aux_gemm and aux_projection_gemm_accepts([wp_w]):
                indexer_weights = aux_projection_gemm(
                    normed, wp_w, output_dtype=wp_w.dtype
                )
            else:
                indexer_weights = wp(normed)[0]
            index_q, index_q_scale, index_weights_out = indexer.forward_q(
                qr, None, indexer_weights, positions, attn.indexer_rotary_emb
            )

        q_quant = (index_q, index_q_scale) if index_q_scale is not None else index_q
        indexer.indexer_op(normed, q_quant, None, index_weights_out)

        swa_meta = attn_metadata[attn.swa_cache_layer.prefix]
        flashmla_meta = attn_metadata[attn.compressed_cache_prefix]
        assert swa_meta.is_valid_token is not None
        assert swa_meta.token_to_req_indices is not None
        assert attn.topk_indices_buffer is not None
        cmp_indices, cmp_lens = compute_global_topk_indices_and_lens(
            attn.topk_indices_buffer[:m],
            swa_meta.token_to_req_indices,
            flashmla_meta.block_table[: swa_meta.num_decodes],
            flashmla_meta.block_size // attn.compress_ratio,
            swa_meta.is_valid_token[:m],
        )
        return cmp_indices, cmp_lens

    def run(
        self,
        init_res: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        attn_metadata: dict[str, Any],
        *,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        final_norm_w: torch.Tensor | None = None,
        mtp_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        assert self._built and self._ws is not None and self._ext is not None
        ws = self._ws
        ext = self._ext
        layers = self._iter_layers()
        m = init_res.shape[0]
        dev = init_res.device
        stream_ptr = torch.cuda.current_stream(dev).cuda_stream

        if not init_res.is_contiguous():
            init_res = init_res.contiguous()

        is_padding = get_moe_padding_mask(m)
        if is_padding is not None and (
            is_padding.dtype != torch.bool or not is_padding.is_contiguous()
        ):
            is_padding = is_padding.to(dtype=torch.bool).contiguous()

        hidden_out = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
        end_layer_id = len(layers)
        final_aux_out = (
            self._aux_bufs[end_layer_id][:m]
            if (not self.is_draft and end_layer_id in self._aux_bufs)
            else None
        )

        cur_init_res: torch.Tensor | None = init_res
        cur_init_pre: torch.Tensor | None = None
        cmp_cache_by_idx: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handoff_normed = ws.handoff_normed[:m]
        handoff_qr = ws.handoff_qr[:m]
        handoff_q = ws.handoff_q[:m]

        for seg in self._segments:
            cmp_indices = cmp_lens = None
            cmp_stride = 0
            if seg.uses_cmp_from_indexer is not None:
                cmp_indices, cmp_lens = cmp_cache_by_idx[seg.uses_cmp_from_indexer]
                cmp_stride = int(cmp_indices.stride(0))

            # Group contiguous layers inside this segment sharing the same SWA metadata pointers.
            # In normal vLLM serving all layers in a segment share 1 single SWA group -> 1 launch!
            runs: list[tuple[int, int, Any]] = []
            run_start = 0
            prev_key = None
            prev_sm = None
            for pos_in_seg, lidx in enumerate(seg.layer_indices):
                sm = attn_metadata[layers[lidx].attn.swa_cache_layer.prefix]
                key = (
                    sm.slot_mapping.data_ptr(),
                    sm.decode_swa_indices.data_ptr(),
                    sm.decode_swa_lens.data_ptr(),
                )
                if prev_key is None:
                    prev_key = key
                    prev_sm = sm
                elif key != prev_key:
                    runs.append((run_start, pos_in_seg, prev_sm))
                    run_start = pos_in_seg
                    prev_key = key
                    prev_sm = sm
            runs.append((run_start, len(seg.layer_indices), prev_sm))

            for r_i, (r_start, r_end, sm) in enumerate(runs):
                is_first_run = r_i == 0
                is_last_run = r_i == len(runs) - 1
                sub_buf = (
                    seg.layers_buf
                    if (r_start == 0 and r_end == len(seg.layer_indices))
                    else seg.layers_buf[r_start * seg.desc_stride : r_end * seg.desc_stride]
                )
                sub_epilogue = seg.epilogue if is_last_run else int(ext.EPILOGUE_NONE)
                swa_idx_2d = sm.decode_swa_indices.view(m, -1)

                ep_hidden = (
                    hidden_out
                    if sub_epilogue == int(ext.EPILOGUE_FINAL_COLLAPSE)
                    else None
                )
                ep_res = (
                    ws.engram_res[:m]
                    if sub_epilogue == int(ext.EPILOGUE_SETTLE_POST)
                    else None
                )
                ep_pre = (
                    ws.engram_pre[:m]
                    if sub_epilogue == int(ext.EPILOGUE_SETTLE_POST)
                    else None
                )
                if sub_epilogue == int(ext.EPILOGUE_FINAL_COLLAPSE):
                    ep_aux = final_aux_out
                    ep_mtp = mtp_out
                    ep_fnw = final_norm_w
                elif sub_epilogue == int(ext.EPILOGUE_SETTLE_POST):
                    ep_aux = (
                        self._aux_bufs[seg.settle_aux_layer_id][:m]
                        if seg.settle_aux_layer_id is not None
                        else None
                    )
                    ep_mtp = None
                    ep_fnw = None
                else:
                    ep_aux = None
                    ep_mtp = None
                    ep_fnw = None

                ext.run_segment(
                    ws.ws_buf,
                    sub_buf,
                    r_end - r_start,
                    m,
                    self._tp,
                    self._tp,
                    self._num_experts,
                    self._top_k,
                    True,
                    sub_epilogue,
                    cur_init_res if is_first_run else None,
                    cur_init_pre if is_first_run else None,
                    positions,
                    input_ids,
                    is_padding,
                    sm.slot_mapping,
                    swa_idx_2d,
                    int(swa_idx_2d.stride(0)),
                    sm.decode_swa_lens,
                    cmp_indices,
                    cmp_stride,
                    cmp_lens,
                    handoff_normed if (is_last_run and seg.stops_at_indexer is not None) else None,
                    handoff_qr if (is_last_run and seg.stops_at_indexer is not None) else None,
                    handoff_q,
                    self._image_sentinel_lo,
                    self._routed_scaling_factor,
                    self._swiglu_limit,
                    self._rms_eps,
                    self._hc_eps,
                    self._norm_eps,
                    ep_hidden,
                    ep_res,
                    ep_pre,
                    ep_aux,
                    ep_mtp,
                    ep_fnw,
                    stream_ptr,
                )

            cur_init_res = None
            cur_init_pre = None

            if seg.engram_after is not None:
                elayer = layers[seg.engram_after]
                assert elayer.engram is not None
                if engram_hashes is not None:
                    cur_init_res = elayer.engram(
                        ws.engram_res[:m],
                        engram_hashes[:, elayer.engram.layer_hash_index],
                        engram_mask,
                    )
                else:
                    cur_init_res = ws.engram_res[:m]
                cur_init_pre = ws.engram_pre[:m]
            elif seg.stops_at_indexer is not None:
                ilidx = seg.stops_at_indexer
                cmp_indices_new, cmp_lens_new = self._run_index_source_handoff(
                    ilidx,
                    layers[ilidx],
                    m,
                    handoff_normed,
                    handoff_qr,
                    positions,
                    attn_metadata,
                )
                cmp_cache_by_idx[ilidx] = (cmp_indices_new, cmp_lens_new)

        aux_list = [self._aux_bufs[lid][:m] for lid in self._aux_layers]
        return hidden_out, aux_list


def get_hopper_mega_engine(model: Any, *, is_draft: bool) -> HopperMegaEngine:
    eng = getattr(model, "_hopper_mega_engine", None)
    if eng is None:
        eng = HopperMegaEngine(model, is_draft=is_draft)
        model._hopper_mega_engine = eng
    return eng


_DRAFT3L_WORKSPACES: dict[int, tuple[int, torch.Tensor, dict[str, torch.Tensor], int]] = {}


def _get_draft_3l_workspace(device: torch.device, ar: Any, ext: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
    idx = device.index
    entry = _DRAFT3L_WORKSPACES.get(idx)
    if entry is not None and entry[0] == id(ar):
        return entry[1], entry[2], entry[3]
    max_m = int(ext.MAX_M)
    max_routes = int(ext.MAX_ROUTES)
    max_splits = int(ext.MAX_MLA_SPLITS)
    t: dict[str, torch.Tensor] = {
        "cnt": torch.zeros(32 * 32, dtype=torch.int32, device=device),
        "epoch": torch.zeros(4, dtype=torch.int32, device=device),
        "w13_cursor": torch.zeros(8 * 32, dtype=torch.int32, device=device),
        "arrived_w13": torch.zeros(3 * max_routes * 18, dtype=torch.int32, device=device),
        "arrived_woa": torch.zeros(3 * 64, dtype=torch.int32, device=device),
        "arrived_sh13": torch.zeros(3 * 36, dtype=torch.int32, device=device),
        "mla_arrived": torch.zeros(32 * 32, dtype=torch.int32, device=device),
        "collapsed": torch.zeros((max_m, 5120), dtype=torch.bfloat16, device=device),
        "res_l2": torch.zeros((max_m, 4, 5120), dtype=torch.bfloat16, device=device),
        "sq_part": torch.zeros((2, max_m, 136), dtype=torch.float32, device=device),
        "q_sq": torch.zeros((3, max_m), dtype=torch.float32, device=device),
        "kv_sq": torch.zeros((3, max_m), dtype=torch.float32, device=device),
        "mix_part": torch.zeros((2, max_m, 25, 20), dtype=torch.float32, device=device),
        "post_a": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
        "comb_a": torch.zeros((max_m, 16), dtype=torch.float32, device=device),
        "pre_a": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
        "post_f": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
        "comb_f": torch.zeros((max_m, 16), dtype=torch.float32, device=device),
        "pre_f": torch.zeros((max_m, 4), dtype=torch.float32, device=device),
        "qr_kv": torch.zeros((max_m, 1792), dtype=torch.bfloat16, device=device),
        "q": torch.zeros((max_m, 16, 512), dtype=torch.bfloat16, device=device),
        "mla_part": torch.zeros((max_m, max_splits, 16, 512), dtype=torch.float32, device=device),
        "mla_stats": torch.zeros((max_m, max_splits, 16, 2), dtype=torch.float32, device=device),
        "attn_out": torch.zeros((max_m, 16, 512), dtype=torch.bfloat16, device=device),
        "wo_a_part": torch.zeros((2, max_m, 1024), dtype=torch.float32, device=device),
        "wo_a_out": torch.zeros((max_m, 2048), dtype=torch.bfloat16, device=device),
        "router_part": torch.zeros((5, max_m, 128), dtype=torch.float32, device=device),
        "topk_weights": torch.zeros((max_m, 3), dtype=torch.float32, device=device),
        "topk_ids": torch.zeros((max_m, 3), dtype=torch.int32, device=device),
        "route_rec": torch.zeros(int(ext.ROUTE_RECORD_BYTES), dtype=torch.uint8, device=device),
        "sh_gu_part": torch.zeros((2, max_m, 576), dtype=torch.float32, device=device),
        "sh_gu": torch.zeros((max_m, 1152), dtype=torch.bfloat16, device=device),
        "inter13_splits": torch.zeros((4, max_routes, 1152), dtype=torch.float32, device=device),
        "inter_out": torch.zeros((max_routes, 576), dtype=torch.bfloat16, device=device),
    }
    cap_m = int(ar.capacity)
    ws_buf = ext.pack_workspace(
        t["cnt"], t["epoch"], t["w13_cursor"],
        t["arrived_w13"], t["arrived_woa"], t["arrived_sh13"],
        t["mla_arrived"], t["collapsed"], t["res_l2"],
        t["sq_part"], t["q_sq"], t["kv_sq"],
        t["mix_part"], t["post_a"], t["comb_a"], t["pre_a"],
        t["post_f"], t["comb_f"], t["pre_f"],
        t["qr_kv"], t["q"], t["mla_part"], t["mla_stats"],
        t["attn_out"], t["wo_a_part"], t["wo_a_out"],
        t["router_part"], t["topk_weights"], t["topk_ids"],
        t["route_rec"], t["sh_gu_part"], t["sh_gu"],
        t["inter13_splits"], t["inter_out"],
        ar._mailbox, int(ar._multicast), ar._stage_state,
        int(ar.rank), cap_m,
    )
    eff_max_m = min(max_m, cap_m, mhc_ops.mhc_all_reduce_max_tokens(), int(ar.bt_min_rows) - 1)
    _DRAFT3L_WORKSPACES[idx] = (id(ar), ws_buf, t, eff_max_m)
    return ws_buf, t, eff_max_m


class HopperDraft3LMegaEngine:
    """Track P3-12: 1-Kernel Persistent 3-Layer M==1 Draft Megakernel (Humming-native, 0 grid_barrier)."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self._built = False
        self._disabled_reason: str | None = None
        self._kv_signature: tuple[int, ...] = ()
        self._keepalive: list[torch.Tensor] = []
        self._ws_buf: torch.Tensor | None = None
        self._ws_tensors: dict[str, torch.Tensor] | None = None
        self._layer_descs_buf: torch.Tensor | None = None
        self._ext: Any = None
        self._ar_id = 0
        self._tp = 0
        self._max_m = 0
        self._routed_scaling_factor = 1.0
        self._swiglu_limit = 0.0
        self._rms_eps = 1e-20
        self._hc_eps = 1e-6
        self._norm_eps = 1e-20
        self._image_sentinel_lo = 0

    def _compute_kv_signature(self) -> tuple[int, ...]:
        sig: list[int] = []
        for layer in self.model.layers:
            swa = layer.attn.swa_cache_layer.kv_cache
            sig.append(swa.data_ptr() if swa.numel() > 0 else 0)
        return tuple(sig)

    def _try_build(self) -> bool:
        if os.environ.get("HOPPER_NO_DRAFT_3L_MEGA") or not is_hopper():
            return False
        if torch.cuda.is_current_stream_capturing():
            return self._built
        cur_sig = self._compute_kv_signature()
        if not cur_sig or any(p == 0 for p in cur_sig):
            return False
        ar = mhc_ops._all_reduce_mhc
        if self._built and cur_sig == self._kv_signature and ar is not None and self._ar_id == id(ar):
            return True
        if self._disabled_reason is not None and cur_sig == self._kv_signature:
            return False

        def _disable(reason: str) -> bool:
            self._disabled_reason = reason
            self._kv_signature = cur_sig
            logger.warning_once("DeepSeek-V4.1 Hopper Draft 3L Mega disabled: %s", reason)
            return False

        from .quantization import DeferringHummingExperts

        ext = _load_hopper_ext("hopper_draft_3l_mega")
        router_ext = _load_hopper_ext("hopper_fused_router_prod")
        if ext is None or router_ext is None or DeferringHummingExperts is None:
            return _disable("missing hopper_draft_3l_mega / hopper_fused_router_prod / Humming")
        if ar is None or not int(getattr(ar, "_multicast", 0)):
            return _disable("AllReduceMHC multicast not ready")
        tp = get_tensor_model_parallel_world_size()
        if tp not in (4, 8) or int(ar.tp) != tp:
            return _disable(f"unsupported tp={tp}")
        layers = list(self.model.layers)
        if len(layers) != int(ext.NUM_DRAFT_LAYERS):
            return _disable(f"expected 3 draft layers, got {len(layers)}")

        local_heads = 64 // tp
        local_groups = 8 // tp
        n_inter_real = 2304 // tp
        layer0 = layers[0]
        device = layer0.attn_norm.weight.device
        ws_buf, ws_tensors, eff_max_m = _get_draft_3l_workspace(device, ar, ext)
        if eff_max_m < 1:
            return _disable("workspace max_m < 1")

        self._keepalive = []
        rms_eps = float(layer0.rms_norm_eps)
        hc_eps = float(layer0.hc_eps)
        norm_eps = float(layer0.attn_norm.variance_epsilon)
        routed_scaling = float(layer0.ffn.routed_scaling_factor)
        swiglu_lim = float(layer0.ffn.swiglu_limit) if layer0.ffn.swiglu_limit is not None else 0.0
        img_sentinel = int(getattr(layer0.ffn, "image_sentinel_lo", 0) or 0)

        descs: list[dict[str, Any]] = []
        for idx, layer in enumerate(layers):
            if (
                getattr(layer, "engram", None) is not None
                or layer.attn.indexer is not None
                or layer.attn.compressor is not None
                or layer.attn.compress_ratio > 0
                or getattr(layer, "hidden_size", 0) != 5120
                or getattr(layer, "hc_mult", 0) != 4
                or getattr(layer, "hc_sinkhorn_iters", 0) != 20
                or float(getattr(layer, "hc_post_alpha", 0.0)) != 2.0
                or float(layer.rms_norm_eps) != rms_eps
                or float(layer.hc_eps) != hc_eps
                or float(layer.attn_norm.variance_epsilon) != norm_eps
                or float(layer.ffn_norm.variance_epsilon) != norm_eps
            ):
                return _disable(f"layer {idx} layout mismatch")
            attn = layer.attn
            wqa_g = getattr(getattr(getattr(attn.fused_wqa_wkv, "quant_method", None), "kernel", None), "gemv", None)
            wqb_g = getattr(getattr(getattr(attn.wq_b, "quant_method", None), "kernel", None), "gemv", None)
            woa_g = getattr(attn.wo_a, "_hopper_wo_a_gemv", None)
            wob_g = getattr(getattr(getattr(attn.wo_b, "quant_method", None), "kernel", None), "gemv", None)
            if (
                wqa_g is None or wqa_g[0].shape != (112, 160, 512)
                or wqb_g is None or wqb_g[0].shape != (local_heads * 32, 40, 512)
                or woa_g is None or woa_g[0].shape != (local_groups, 64, 128, 512)
                or wob_g is None or wob_g[0].shape != (320, local_groups * 32, 512)
            ):
                return _disable(f"layer {idx} attn packed FP8 GEMV missing")
            swa_cache = attn.swa_cache_layer.kv_cache
            if (
                swa_cache.dtype != torch.uint8
                or swa_cache.ndim != 3
                or swa_cache.shape[2] != _V4_RECORD_BYTES
                or swa_cache.stride(1) != _V4_RECORD_BYTES
                or swa_cache.stride(2) != 1
            ):
                return _disable(f"layer {idx} SWA cache layout mismatch")
            cos_sin = rope_table_f32(attn.rotary_emb)
            ffn = layer.ffn
            if (
                ffn.n_routed_experts != 128
                or ffn.n_activated_experts != 3
                or not ffn.renormalize
                or ffn.scoring_func != "sqrtsoftplus"
                or ffn.gate.tid2eid is not None
                or ffn.gate.e_score_correction_bias is None
            ):
                return _disable(f"layer {idx} MoE config mismatch")
            w_pack = getattr(ffn.gate, "_hopper_w_pack", None)
            if w_pack is None:
                if ffn.gate.weight.dtype == torch.bfloat16 and ffn.gate.weight.shape == (128, 5120):
                    w_pack = router_ext.pack_router_weight(ffn.gate.weight.data.contiguous())
                    ffn.gate._hopper_w_pack = w_pack
                else:
                    return _disable(f"layer {idx} router weight mismatch")
            routed_layer = ffn.experts.routed_experts
            routed_layer._ensure_moe_quant_config_init()
            qm = getattr(routed_layer, "quant_method", None)
            exp = getattr(getattr(qm, "moe_kernel", None), "fused_experts", None)
            exp_w13_shape = (128, 80, 10240) if tp == 4 else (128, 80, 6144)
            exp_w2_shape = (128, 10, 40960) if tp == 4 else (128, 6, 40960)
            if (
                not isinstance(exp, DeferringHummingExperts)
                or routed_layer.w13_weight.shape != exp_w13_shape
                or routed_layer.w2_weight.shape != exp_w2_shape
                or exp.w1_scale is None or exp.w2_scale is None
                or exp.g1_alphas is None or exp.g2_alphas is None
            ):
                return _disable(f"layer {idx} Humming MXFP4 weight mismatch")
            sh = getattr(ffn, "shared_experts", None)
            if sh is None:
                return _disable(f"layer {idx} missing shared_experts")
            g1 = getattr(getattr(getattr(sh.gate_up_proj, "quant_method", None), "kernel", None), "gemv", None)
            g2 = getattr(getattr(getattr(sh.down_proj, "quant_method", None), "kernel", None), "gemv", None)
            if (
                g1 is None or g1[0].shape != (2 * n_inter_real // 16, 160, 512)
                or g2 is None or g2[0].shape != (320, n_inter_real // 32, 512)
            ):
                return _disable(f"layer {idx} shared expert GEMV mismatch")
            bias_vl = getattr(ffn.gate, "bias_vl", None)
            bias_vl_t = _to_f32_contig(bias_vl.data, self._keepalive) if bias_vl is not None else None
            descs.append({
                "hc_attn_fn": _to_f32_contig(layer.hc_attn_fn.data, self._keepalive),
                "hc_attn_scale": _to_f32_contig(layer.hc_attn_scale.data, self._keepalive),
                "hc_attn_base": _to_f32_contig(layer.hc_attn_base.data, self._keepalive),
                "attn_norm_w": layer.attn_norm.weight.data.contiguous(),
                "wqa_wkv_w": wqa_g[0],
                "wqa_wkv_s": wqa_g[1],
                "q_norm_w": attn.q_norm.weight.data.contiguous(),
                "kv_norm_w": attn.kv_norm.weight.data.contiguous(),
                "wq_b_w": wqb_g[0],
                "wq_b_s": wqb_g[1],
                "attn_sink": _to_f32_contig(attn.attn_sink.data[:local_heads], self._keepalive),
                "cos_sin": cos_sin,
                "wo_a_w": woa_g[0],
                "wo_a_s": woa_g[1],
                "wo_b_w": wob_g[0],
                "wo_b_s": wob_g[1],
                "swa_kv_cache": swa_cache,
                "swa_block_size": int(swa_cache.shape[1]),
                "hc_ffn_fn": _to_f32_contig(layer.hc_ffn_fn.data, self._keepalive),
                "hc_ffn_scale": _to_f32_contig(layer.hc_ffn_scale.data, self._keepalive),
                "hc_ffn_base": _to_f32_contig(layer.hc_ffn_base.data, self._keepalive),
                "ffn_norm_w": layer.ffn_norm.weight.data.contiguous(),
                "router_w_pack": w_pack,
                "router_bias": _to_f32_contig(ffn.gate.e_score_correction_bias.data, self._keepalive),
                "router_bias_vl": bias_vl_t,
                "sh_w13_w": g1[0],
                "sh_w13_s": g1[1],
                "sh_w2_w": g2[0],
                "sh_w2_s": g2[1],
                "moe_w13": routed_layer.w13_weight.data.contiguous(),
                "moe_s13": exp.w1_scale.contiguous(),
                "moe_s13_2": _to_f32_contig(exp.g1_alphas, self._keepalive),
                "moe_w2": routed_layer.w2_weight.data.contiguous(),
                "moe_s2": exp.w2_scale.contiguous(),
                "moe_s2_2": _to_f32_contig(exp.g2_alphas, self._keepalive),
            })

        self._layer_descs_buf = ext.pack_layer_descs(descs, device)
        self._ws_buf = ws_buf
        self._ws_tensors = ws_tensors
        self._ext = ext
        self._ar_id = id(ar)
        self._tp = tp
        self._max_m = eff_max_m
        self._routed_scaling_factor = routed_scaling
        self._swiglu_limit = swiglu_lim
        self._rms_eps = rms_eps
        self._hc_eps = hc_eps
        self._norm_eps = norm_eps
        self._image_sentinel_lo = img_sentinel
        self._kv_signature = cur_sig
        self._disabled_reason = None
        self._built = True
        logger.info(
            "DeepSeek-V4.1 Hopper Draft 3L Megakernel READY (TP=%d, 1-kernel persistent, Humming MXFP4, M==1)",
            tp,
        )
        return True

    def can_run(
        self,
        m: int,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[bool, dict[str, Any] | None]:
        if m != 1 or not self._try_build() or m > self._max_m:
            return False, None
        if in_piecewise_cudagraph():
            return False, None
        am = get_forward_context().attn_metadata
        if not isinstance(am, dict):
            return False, None
        if positions.dtype != torch.int64 or not positions.is_contiguous():
            return False, None
        for layer in self.model.layers:
            sm = am.get(layer.attn.swa_cache_layer.prefix)
            if (
                sm is None
                or sm.num_prefill_tokens != 0
                or sm.num_decode_tokens != m
                or sm.slot_mapping is None
                or sm.decode_swa_indices is None
                or sm.decode_swa_lens is None
            ):
                return False, None
        return True, am

    def run(
        self,
        init_res: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        attn_metadata: dict[str, Any],
        *,
        final_norm_w: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self._built and self._ws_buf is not None and self._layer_descs_buf is not None
        m = init_res.shape[0]
        dev = init_res.device
        if not init_res.is_contiguous():
            init_res = init_res.contiguous()
        is_padding = get_moe_padding_mask(m)
        if is_padding is not None and (is_padding.dtype != torch.bool or not is_padding.is_contiguous()):
            is_padding = is_padding.to(dtype=torch.bool).contiguous()
        swa_slot_maps = []
        swa_indices_list = []
        swa_lens_list = []
        max_swa_len = 0
        for layer in self.model.layers:
            sm = attn_metadata[layer.attn.swa_cache_layer.prefix]
            idx_2d = sm.decode_swa_indices.view(m, -1)
            swa_slot_maps.append(sm.slot_mapping)
            swa_indices_list.append(idx_2d)
            swa_lens_list.append(sm.decode_swa_lens)
            max_swa_len = max(max_swa_len, int(idx_2d.shape[1]))
        hidden_out = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
        logger.info_once(
            "DeepSeek-V4.1 Hopper Draft 3L Megakernel active (M=%d, TP=%d, max_swa_len=%d)",
            m,
            self._tp,
            max_swa_len,
        )
        self._ext.run_draft_3l(
            self._ws_buf,
            self._layer_descs_buf,
            init_res,
            positions,
            input_ids,
            is_padding,
            swa_slot_maps,
            swa_indices_list,
            swa_lens_list,
            max_swa_len,
            hidden_out,
            final_norm_w,
            self._tp,
            self._tp,
            True,
            self._image_sentinel_lo,
            self._routed_scaling_factor,
            self._swiglu_limit,
            self._rms_eps,
            self._hc_eps,
            self._norm_eps,
            torch.cuda.current_stream(dev).cuda_stream,
        )
        return hidden_out


def get_hopper_draft_3l_engine(model: Any) -> HopperDraft3LMegaEngine:
    eng = getattr(model, "_hopper_draft_3l_engine", None)
    if eng is None:
        eng = HopperDraft3LMegaEngine(model)
        model._hopper_draft_3l_engine = eng
    return eng

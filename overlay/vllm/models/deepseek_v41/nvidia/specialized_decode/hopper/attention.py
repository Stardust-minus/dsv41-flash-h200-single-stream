# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 attention layer with SM90 decode attention.

It is the FlashMLA layer with one change: decode tokens attend through the
CuTe DSL sparse MLA (`ampere/sparse_mla.py`) instead of FlashMLA's decode
kernel. Each decode token attends to its window keys (the SWA cache) and to
the compressed keys its indexer selected (the compressed cache), both stored
as 584-byte V4 records, which the kernel reads in place
(`v4_records=True`). The kernel leaves the output's RoPE dims rotated, as
FlashMLA does, because the stock FP8 output projection applies the inverse
RoPE.

FlashMLA's decode kernel was the only reason to pad the queries to 64 heads:
its sparse prefill takes 8, 16 or 32 heads on SM90 as they are. For those
head counts the queries are no longer padded; otherwise the decode kernel
reads the padded queries' first `n_local_heads` heads. The SWA metadata
builder skips FlashMLA's decode tile scheduler, which nothing here reads.
The layer's indexer is `indexer.py`'s, whose candidate consumers score only
their candidate keys on decode steps. Prefill context parallelism keeps the
stock layer (the model selects it).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any
import os

import torch

import vllm.envs as envs
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Indexer,
    DeepseekV4IndexerCache,
)
from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
from vllm.models.deepseek_v41.nvidia.flashmla import (
    DeepseekSparseSWAFlashMLABackend,
    DeepseekSparseSWAFlashMLAMetadataBuilder,
    DeepseekV4FlashMLAAttention,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata
from vllm.utils.multi_stream_utils import execute_in_parallel

from ...quantization import (
    _hopper_aux_mma_scratch,
    _hopper_wqa_sk_scratch,
    _load_hopper_ext,
)
from ..ampere import rope_table_f32
from ..ampere.sparse_mla import sparse_mla
from ..attention.aux_projections import (
    aux_projection_gemm,
    aux_projection_gemm_accepts,
)
from .indexer import HopperIndexer, HopperIndexerCache

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)

# Query heads per rank that FlashMLA's SM90 sparse prefill takes unpadded.
UNPADDED_PREFILL_HEADS = (8, 16, 32)


class HopperSWAMetadataBuilder(DeepseekSparseSWAFlashMLAMetadataBuilder):
    """SWA metadata without FlashMLA's decode tile-scheduler plans."""

    def build_tile_scheduler(self, num_decode_tokens: int) -> dict[str, Any]:
        """No plans: the base builds none for a step without decode tokens."""
        return super().build_tile_scheduler(0)


class HopperSWABackend(DeepseekSparseSWAFlashMLABackend):
    """The SWA cache backend of the SM90 layer."""

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @staticmethod
    def get_builder_cls() -> type[HopperSWAMetadataBuilder]:
        return HopperSWAMetadataBuilder


class DeepseekV41HopperAttention(DeepseekV4FlashMLAAttention):
    """DeepSeek-V4.1 attention on SM90 with CuTe DSL decode attention."""

    swa_backend_cls = HopperSWABackend

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._hopper_idx_events = [torch.cuda.Event() for _ in range(6)]
        self._hopper_pending_q_event: torch.cuda.Event | None = None

    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        """No padding where FlashMLA's sparse prefill takes the heads as they
        are; otherwise FlashMLA's padding, which the prefill still needs."""
        if num_heads in UNPADDED_PREFILL_HEADS:
            return num_heads
        return super().get_padded_num_q_heads(num_heads)

    def _indexer_cls(
        self, k_cache: DeepseekV4IndexerCache | None
    ) -> type[DeepseekV4Indexer]:
        """The indexer with compact candidate consumers on decode steps."""
        return HopperIndexer

    def _indexer_cache_cls(self) -> type[DeepseekV4IndexerCache]:
        """The index K cache with the SM90 indexer metadata."""
        return HopperIndexerCache

    def _get_hopper_idx_events(self) -> list[torch.cuda.Event]:
        evs = getattr(self, "_hopper_idx_events", None)
        if evs is None or len(evs) < 6:
            evs = [torch.cuda.Event() for _ in range(6)]
            self._hopper_idx_events = evs
        return evs

    @staticmethod
    def _hopper_aux_proj(
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        *,
        output_dtype: torch.dtype,
        is_aux1: bool,
    ) -> torch.Tensor | None:
        if (
            os.environ.get("HOPPER_NO_AUX_MMA")
            or not (0 < hidden_states.shape[0] <= 24)
            or hidden_states.shape[1] != 5120
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or weight.dim() != 2
            or weight.shape[1] != 5120
            or weight.shape[0] % 16 != 0
            or weight.dtype != torch.bfloat16
            or output_dtype not in (torch.float32, torch.bfloat16)
        ):
            return None
        ext = _load_hopper_ext("hopper_mxfp8_gemv_prod")
        if ext is None or not hasattr(ext, "bf16_mma_gemv_aux"):
            return None
        w_pack = getattr(weight, "_hopper_bf16_mma_pack", None)
        if w_pack is None and not torch.cuda.is_current_stream_capturing():
            w_pack = ext.pack_bf16_mma_weight(weight.detach().contiguous())
            weight._hopper_bf16_mma_pack = w_pack
        if w_pack is None:
            return None
        p0, p1 = _hopper_aux_mma_scratch(hidden_states.device.index)
        partials = p1 if is_aux1 else p0
        if partials.numel() < (16 if is_aux1 else 4) * hidden_states.shape[0] * weight.shape[0]:
            return None
        logger.info_once(
            "DeepSeek-V4.1 Hopper Indexer: Weapon D Split-K BF16 MMA GEMV active (N=%d, out=%s)",
            weight.shape[0],
            output_dtype,
        )
        return ext.bf16_mma_gemv_aux(
            hidden_states,
            w_pack,
            partials,
            1 if output_dtype == torch.bfloat16 else 0,
            torch.cuda.current_stream(hidden_states.device).cuda_stream,
        )

    def _get_w1_fused_args(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: Any,
    ) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, tuple[torch.Tensor, torch.Tensor] | None] | None:
        m = hidden_states.shape[0]
        if (
            os.environ.get("HOPPER_NO_ATTN")
            or os.environ.get("HOPPER_NO_W1")
            or self.use_pcp
            or self.kv_mxfp8
            or self.accepts_unnormed_unroped_query
            or self._can_fuse_query_quant
            or not (0 < m <= 24)
            or self.q_lora_rank != 1280
            or self.head_dim != 512
            or self.n_local_heads not in (8, 16)
            or self.padded_heads != self.n_local_heads
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
            or positions.dtype != torch.int64
            or not positions.is_contiguous()
            or positions.shape[0] < m
            or not isinstance(attn_metadata, dict)
            or self.q_norm.weight.dtype != torch.bfloat16
            or not self.q_norm.weight.is_contiguous()
            or self.kv_norm.weight.dtype != torch.bfloat16
            or not self.kv_norm.weight.is_contiguous()
        ):
            return None
        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        if swa_metadata is None or swa_metadata.slot_mapping is None:
            return None
        swa_kv_cache = self.swa_cache_layer.kv_cache
        if swa_kv_cache.dtype != torch.uint8:
            return None
        slot_mapping = swa_metadata.slot_mapping
        if (
            slot_mapping.dtype != torch.int64
            or not slot_mapping.is_contiguous()
            or slot_mapping.shape[0] < m
        ):
            return None
        kern = getattr(getattr(self.wq_b, "quant_method", None), "kernel", None)
        wqb_gemv = getattr(kern, "gemv", None)
        if wqb_gemv is None or wqb_gemv[0].shape != (self.n_local_heads * 32, 40, 512):
            return None
        has_rope_f32 = (
            self.rotary_emb.cos_sin_cache.dtype == torch.float32
            or getattr(self.rotary_emb, "_ampere_cos_sin_f32", None) is not None
        )
        if not has_rope_f32 and torch.cuda.is_current_stream_capturing():
            return None
        cos_sin_f32 = rope_table_f32(self.rotary_emb)
        ext = _load_hopper_ext("hopper_mxfp8_gemv_prod")
        if (
            ext is None
            or not hasattr(ext, "q_kv_rmsnorm_v4_insert_pdl")
            or not hasattr(ext, "mxfp8_gemv_rope")
        ):
            return None
        swa_kv_cache_2d = swa_kv_cache.view(swa_kv_cache.shape[0], -1)
        wqa_sk: tuple[torch.Tensor, torch.Tensor] | None = None
        if (
            m <= 8
            and not os.environ.get("HOPPER_NO_WQA_SK")
            and not os.environ.get("HOPPER_NO_GEMV_V7")
            and not os.environ.get("HOPPER_NO_WOB")
            and getattr(self.fused_wqa_wkv, "bias", None) is None
            and hasattr(ext, "mxfp8_gemv_n32_splitk4")
            and hasattr(ext, "q_kv_rmsnorm_v4_insert_splitk4_pdl")
        ):
            wqa_kern = getattr(
                getattr(self.fused_wqa_wkv, "quant_method", None), "kernel", None
            )
            wqa_g = getattr(wqa_kern, "gemv", None)
            if wqa_g is not None and wqa_g[0].shape == (112, 160, 512):
                wqa_sk = (wqa_g[0], wqa_g[1])
        return (
            ext,
            wqb_gemv[0],
            wqb_gemv[1],
            slot_mapping,
            cos_sin_f32,
            swa_kv_cache_2d,
            int(swa_metadata.block_size),
            wqa_sk,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not torch.cuda.is_current_stream_capturing():
            rope_table_f32(self.rotary_emb)
        m = hidden_states.shape[0]
        aux_streams = self.aux_stream_list
        indexer = self.indexer
        compressor = self.compressor
        attn_metadata = get_forward_context().attn_metadata

        # Fast Weapon 1 SWA-only path (32 target SWA layers): unbroken 3-kernel SM90a PDL chain
        #   wqa_wkv -> q_kv_rmsnorm_v4_insert_pdl -> mxfp8_gemv_rope (eliminates QNormRopeKVInsert!)
        if indexer is None and compressor is None:
            w1 = self._get_w1_fused_args(hidden_states, positions, attn_metadata)
            if w1 is not None:
                (
                    ext,
                    wqb_w,
                    wqb_s,
                    slot_mapping,
                    cos_sin_f32,
                    swa_kv_cache_2d,
                    block_size,
                    wqa_sk,
                ) = w1
                logger.info_once(
                    "DeepSeek-V4.1 Hopper Attention: Weapon 1 fused Q/KV RMSNorm+V4Insert + wq_b+QRoPE active (wqa_sk4=%s)",
                    wqa_sk is not None,
                )
                attn_out = self._alloc_attn_out(m, hidden_states)
                stream_ptr = torch.cuda.current_stream(hidden_states.device).cuda_stream
                if wqa_sk is not None:
                    logger.info_once(
                        "DeepSeek-V4.1 Hopper Attention: V7 wqa_wkv N32 Split-K=4 + fused Q/KV RMSNorm+V4Insert active"
                    )
                    wqa_part = _hopper_wqa_sk_scratch(hidden_states.device.index)
                    ext.mxfp8_gemv_n32_splitk4(
                        hidden_states,
                        wqa_sk[0],
                        wqa_sk[1],
                        wqa_part,
                        1,
                        stream_ptr,
                    )
                    qr, kv = ext.q_kv_rmsnorm_v4_insert_splitk4_pdl(
                        wqa_part,
                        self.q_norm.weight.data,
                        self.kv_norm.weight.data,
                        slot_mapping,
                        positions,
                        cos_sin_f32,
                        swa_kv_cache_2d,
                        m,
                        block_size,
                        self.eps,
                        1,
                        stream_ptr,
                    )
                else:
                    qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
                    qr, kv = ext.q_kv_rmsnorm_v4_insert_pdl(
                        qr_kv,
                        self.q_norm.weight.data,
                        self.kv_norm.weight.data,
                        slot_mapping,
                        positions,
                        cos_sin_f32,
                        swa_kv_cache_2d,
                        block_size,
                        self.eps,
                        1,
                        stream_ptr,
                    )
                q = ext.mxfp8_gemv_rope(
                    qr, wqb_w, wqb_s, positions, cos_sin_f32, 8, 1, stream_ptr
                ).view(m, self.n_local_heads, 512)
                self._sparse_indexer_and_attn(
                    hidden_states, None, None, None, q, kv, positions, attn_out
                )
                return self._o_proj(attn_out, positions)
            return super().forward(positions, hidden_states, llama_4_scaling)

        if (
            os.environ.get("HOPPER_NO_ATTN")
            or os.environ.get("HOPPER_NO_IDX_OVERLAP")
            or self.use_pcp
            or indexer is None
            or aux_streams is None
            or len(aux_streams) < 2
            or not (0 < m <= 18)
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
        ):
            return super().forward(positions, hidden_states, llama_4_scaling)

        if not isinstance(attn_metadata, dict):
            return super().forward(positions, hidden_states, llama_4_scaling)
        if not torch.cuda.is_current_stream_capturing():
            idx_meta = attn_metadata.get(indexer.k_cache.prefix)
            if (
                idx_meta is not None
                and idx_meta.max_seq_len // indexer.compress_ratio
                <= indexer.topk_tokens
            ):
                return super().forward(positions, hidden_states, llama_4_scaling)

        # Only specialize the two real global-layer topologies:
        #   (A) compressor + indexer (layers 2, 8, 14, 20)
        #   (B) consumer indexer with no compressor and owns_k=False (layers 24, 28, 32, 36)
        if compressor is None and indexer.owns_k:
            return super().forward(positions, hidden_states, llama_4_scaling)

        logger.info_once(
            "DeepSeek-V4.1 Hopper Attention: overlapped Global Indexer stream DAG active"
        )
        attn_out = self._alloc_attn_out(m, hidden_states)
        main_stream = torch.cuda.current_stream(hidden_states.device)
        aux0, aux1 = aux_streams[0], aux_streams[1]
        ev_start, ev_qr, ev_wkv, ev_latent, ev_aux0, ev_aux1 = self._get_hopper_idx_events()

        w1 = self._get_w1_fused_args(hidden_states, positions, attn_metadata)

        # Fork point BEFORE wqa_wkv so aux streams can start alongside wqa_wkv
        # while wqa_wkv is submitted first on main_stream for immediate PDL overlap.
        ev_start.record(main_stream)
        if w1 is not None:
            (
                w1_ext,
                w1_wqb_w,
                w1_wqb_s,
                w1_slot_mapping,
                w1_cos_sin,
                w1_kv_cache_2d,
                w1_block_size,
                w1_wqa_sk,
            ) = w1
            if w1_wqa_sk is not None:
                wqa_part = _hopper_wqa_sk_scratch(hidden_states.device.index)
                w1_ext.mxfp8_gemv_n32_splitk4(
                    hidden_states,
                    w1_wqa_sk[0],
                    w1_wqa_sk[1],
                    wqa_part,
                    1,
                    main_stream.cuda_stream,
                )
                qr, kv = w1_ext.q_kv_rmsnorm_v4_insert_splitk4_pdl(
                    wqa_part,
                    self.q_norm.weight.data,
                    self.kv_norm.weight.data,
                    w1_slot_mapping,
                    positions,
                    w1_cos_sin,
                    w1_kv_cache_2d,
                    m,
                    w1_block_size,
                    self.eps,
                    1,
                    main_stream.cuda_stream,
                )
            else:
                qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
                qr, kv = w1_ext.q_kv_rmsnorm_v4_insert_pdl(
                    qr_kv,
                    self.q_norm.weight.data,
                    self.kv_norm.weight.data,
                    w1_slot_mapping,
                    positions,
                    w1_cos_sin,
                    w1_kv_cache_2d,
                    w1_block_size,
                    self.eps,
                    1,
                    main_stream.cuda_stream,
                )
            qr_scale = None
        else:
            qr_kv = self._fused_wqa_wkv_gemm(hidden_states)
            qr, qr_scale, kv = self._split_qkv_and_norm(qr_kv)
        ev_qr.record(main_stream)

        wp = indexer.weights_proj
        wp_w = wp.weight

        if compressor is not None:
            # Case A (compressor + indexer):
            #   main: wqa_wkv -> q_a_norm -> wait(ev_wkv) -> wq_b -> QNormRopeKVInsert
            #   aux0: fused_wkv_wgate -> (ev_wkv) -> compressor -> (ev_latent) -> _produce_k
            #   aux1: weights_proj -> wait(ev_qr) -> forward_q -> wait(ev_latent) -> insert_cache
            # Holding wq_b (512 CTAs) until ev_wkv prevents starving fused_wkv_wgate on aux0
            # (which is on the critical path via compressor -> _produce_k) while wq_b+QNormRope
            # still finishes ahead of _produce_k!
            with torch.cuda.stream(aux0):
                aux0.wait_event(ev_start)
                kv_w = compressor.fused_wkv_wgate.weight
                kv_score = self._hopper_aux_proj(
                    hidden_states, kv_w, output_dtype=torch.float32, is_aux1=False
                )
                if kv_score is None:
                    if aux_projection_gemm_accepts([kv_w]):
                        kv_score = aux_projection_gemm(hidden_states, kv_w)
                    else:
                        kv_score = compressor.fused_wkv_wgate(hidden_states)
                ev_wkv.record(aux0)
                latent = compressor(kv_score, positions)
                ev_latent.record(aux0)
                if indexer.owns_k:
                    indexer._produce_k(latent, positions, self.indexer_rotary_emb)
                ev_aux0.record(aux0)

            with torch.cuda.stream(aux1):
                aux1.wait_event(ev_start)
                indexer_weights = self._hopper_aux_proj(
                    hidden_states, wp_w, output_dtype=wp_w.dtype, is_aux1=True
                )
                if indexer_weights is None:
                    if aux_projection_gemm_accepts([wp_w]):
                        indexer_weights = aux_projection_gemm(
                            hidden_states, wp_w, output_dtype=wp_w.dtype
                        )
                    else:
                        indexer_weights = wp(hidden_states)[0]
                aux1.wait_event(ev_qr)
                index_q, index_q_scale, index_weights_out = indexer.forward_q(
                    qr, qr_scale, indexer_weights, positions, self.indexer_rotary_emb
                )
                aux1.wait_event(ev_latent)
                compressor.insert_cache(latent, positions, self.rotary_emb)
                ev_aux1.record(aux1)

            main_stream.wait_event(ev_wkv)
            if w1 is not None:
                q = w1_ext.mxfp8_gemv_rope(
                    qr,
                    w1_wqb_w,
                    w1_wqb_s,
                    positions,
                    w1_cos_sin,
                    8,
                    0,
                    main_stream.cuda_stream,
                ).view(m, self.n_local_heads, 512)
            else:
                q = self._wq_b_proj(qr, qr_scale).view(
                    -1, self.n_local_heads, self.head_dim
                )
                q = self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)

            main_stream.wait_event(ev_aux0)
            main_stream.wait_event(ev_aux1)
            hidden_states.record_stream(aux0)
            hidden_states.record_stream(aux1)
            positions.record_stream(aux0)
            positions.record_stream(aux1)
            if isinstance(qr, torch.Tensor):
                qr.record_stream(aux1)
            if isinstance(qr_scale, torch.Tensor):
                qr_scale.record_stream(aux1)
            latent.record_stream(aux1)
            if isinstance(index_q, torch.Tensor):
                index_q.record_stream(main_stream)
            if isinstance(index_q_scale, torch.Tensor):
                index_q_scale.record_stream(main_stream)
            if isinstance(index_weights_out, torch.Tensor):
                index_weights_out.record_stream(main_stream)

            self._sparse_indexer_and_attn(
                hidden_states,
                index_q,
                index_q_scale,
                index_weights_out,
                q,
                kv,
                positions,
                attn_out,
            )
            return self._o_proj(attn_out, positions)

        # Case B (consumer indexer: compressor is None, owns_k is False):
        #   aux1: weights_proj (concurrent with wqa_wkv + q_a_norm)
        #   aux0: wait(ev_qr) -> wq_b -> QNormRopeKVInsert (100% hidden behind forward_q + indexer!)
        #   main: wait(ev_aux1) -> forward_q -> indexer_op -> wait(ev_aux0) -> forward_mqa
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        from vllm.config import CUDAGraphMode

        bcg = BreakableCUDAGraphCapture.current()
        is_piecewise_break = (
            bcg is not None
            and bcg._capturing
            and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
        )

        with torch.cuda.stream(aux1):
            aux1.wait_event(ev_start)
            indexer_weights = self._hopper_aux_proj(
                hidden_states, wp_w, output_dtype=wp_w.dtype, is_aux1=True
            )
            if indexer_weights is None:
                if aux_projection_gemm_accepts([wp_w]):
                    indexer_weights = aux_projection_gemm(
                        hidden_states, wp_w, output_dtype=wp_w.dtype
                    )
                else:
                    indexer_weights = wp(hidden_states)[0]
            ev_aux1.record(aux1)

        with torch.cuda.stream(aux0):
            aux0.wait_event(ev_qr)
            if w1 is not None:
                q = w1_ext.mxfp8_gemv_rope(
                    qr,
                    w1_wqb_w,
                    w1_wqb_s,
                    positions,
                    w1_cos_sin,
                    8,
                    0,
                    aux0.cuda_stream,
                ).view(m, self.n_local_heads, 512)
            else:
                q = self._wq_b_proj(qr, qr_scale).view(
                    -1, self.n_local_heads, self.head_dim
                )
                q = self._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)
            ev_aux0.record(aux0)

        main_stream.wait_event(ev_aux1)
        hidden_states.record_stream(aux1)
        indexer_weights.record_stream(main_stream)
        if isinstance(qr, torch.Tensor):
            qr.record_stream(aux0)
        if isinstance(qr_scale, torch.Tensor):
            qr_scale.record_stream(aux0)
        kv.record_stream(aux0)
        positions.record_stream(aux0)
        q.record_stream(main_stream)

        index_q, index_q_scale, index_weights_out = indexer.forward_q(
            qr, qr_scale, indexer_weights, positions, self.indexer_rotary_emb
        )
        if is_piecewise_break:
            main_stream.wait_event(ev_aux0)
            self._sparse_indexer_and_attn(
                hidden_states,
                index_q,
                index_q_scale,
                index_weights_out,
                q,
                kv,
                positions,
                attn_out,
            )
        else:
            self._hopper_pending_q_event = ev_aux0
            try:
                self._sparse_indexer_and_attn(
                    hidden_states,
                    index_q,
                    index_q_scale,
                    index_weights_out,
                    q,
                    kv,
                    positions,
                    attn_out,
                )
            finally:
                self._hopper_pending_q_event = None
        return self._o_proj(attn_out, positions)

    def _run_parallel_input_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        m = hidden_states.shape[0]
        use_aux = (
            not os.environ.get("HOPPER_NO_ATTN")
            and 0 < m <= 18
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and (self.compressor is not None or self.indexer is not None)
        )
        if not use_aux:
            return super()._run_parallel_input_projections(hidden_states)

        aux_streams = self.aux_stream_list
        if aux_streams is not None:
            aux_streams = aux_streams[:2]

        aux_fns: list[Callable[[], Any] | None] = [None, None]
        if self.compressor is not None:
            compressor = self.compressor
            kv_w = compressor.fused_wkv_wgate.weight
            if aux_projection_gemm_accepts([kv_w]):
                aux_fns[0] = lambda: aux_projection_gemm(hidden_states, kv_w)
            else:
                aux_fns[0] = lambda: compressor.fused_wkv_wgate(hidden_states)

        if self.indexer is not None:
            indexer = self.indexer
            wp = indexer.weights_proj
            wp_w = wp.weight
            if aux_projection_gemm_accepts([wp_w]):
                aux_fns[1] = lambda: aux_projection_gemm(
                    hidden_states, wp_w, output_dtype=wp_w.dtype
                )
            else:
                aux_fns[1] = lambda: wp(hidden_states)[0]

        qr_kv, (kv_score, indexer_weights) = execute_in_parallel(
            lambda: self._fused_wqa_wkv_gemm(hidden_states),
            aux_fns,
            self.ln_events[0],
            self.ln_events[1:3],
            aux_streams,
            enable=m <= envs.VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD,
        )
        return qr_kv, kv_score, indexer_weights

    def _can_use_fused_o_proj(self, num_tokens: int) -> bool:
        """Whether pure decode can fuse inv-RoPE into sparse_mla and run 2-group FP8 wo_a GEMV."""
        if os.environ.get("HOPPER_NO_ATTN"):
            return False
        wo_a_gemv = getattr(self.wo_a, "_hopper_wo_a_gemv", None)
        has_rope_f32 = (
            self.rotary_emb.cos_sin_cache.dtype == torch.float32
            or getattr(self.rotary_emb, "_ampere_cos_sin_f32", None) is not None
        )
        return (
            wo_a_gemv is not None
            and has_rope_f32
            and 0 < num_tokens <= 24
            and not self.use_pcp
            and self.n_local_groups in (1, 2)
            and self.n_local_heads == self.n_local_groups * 8
            and self.o_lora_rank == 1024
            and self.head_dim == 512
            and _load_hopper_ext("hopper_mxfp8_gemv_prod") is not None
        )

    def forward_mqa(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        q_ev = getattr(self, "_hopper_pending_q_event", None)
        if q_ev is not None:
            torch.cuda.current_stream(q.device).wait_event(q_ev)
            self._hopper_pending_q_event = None
        if not torch.cuda.is_current_stream_capturing():
            rope_table_f32(self.rotary_emb)
        self._o_proj_inv_rope_done = False
        self._decode_positions = positions
        super().forward_mqa(q, kv, positions, output)

    def _o_proj(self, attn_out: torch.Tensor, positions: torch.Tensor) -> Any:
        inv_rope_done = getattr(self, "_o_proj_inv_rope_done", False)
        merge_pdl = getattr(self, "_o_proj_merge_pdl", False)
        self._o_proj_inv_rope_done = False
        self._o_proj_merge_pdl = False
        if inv_rope_done:
            wo_a_gemv = getattr(self.wo_a, "_hopper_wo_a_gemv", None)
            ext = _load_hopper_ext("hopper_mxfp8_gemv_prod")
            if wo_a_gemv is not None and ext is not None:
                o = attn_out[:, : self.n_local_heads, :]
                m = o.shape[0]
                o_flat = o.reshape(m, -1)
                if o_flat.is_contiguous() and o_flat.shape[1] == self.n_local_heads * 512:
                    logger.info_once(
                        "DeepSeek-V4.1 Hopper Attention: fused inv-RoPE + %d-group FP8 wo_a GEMV active",
                        self.n_local_groups,
                    )
                    pub_ctx = getattr(self, "_hopper_publish_ctx", None)
                    pub_target = None
                    wo_b_gemv = None
                    if (
                        pub_ctx is not None
                        and not os.environ.get("HOPPER_NO_PUB")
                        and not self.wo_b.reduce_results
                        and self.gemm_rs is None
                        and hasattr(ext, "mxfp8_gemv_publish")
                    ):
                        from ...ops.mhc import (
                            PublishedAttentionOutput,
                            get_mhc_all_reduce_publish_target,
                        )

                        cand = get_mhc_all_reduce_publish_target(m)
                        kern = getattr(getattr(self.wo_b, "quant_method", None), "kernel", None)
                        g = getattr(kern, "gemv", None)
                        if (
                            cand is not None
                            and g is not None
                            and g[0].shape == (320, self.n_local_groups * 32, 512)
                            and cand.hidden_size == 5120
                        ):
                            pub_target = cand
                            wo_b_gemv = g
                    if pub_target is not None and pub_ctx[0] is not None and not getattr(self, "_hopper_mhc_joined", False):
                        torch.cuda.current_stream(o_flat.device).wait_stream(pub_ctx[0])
                        merge_pdl = False
                    self._hopper_mhc_joined = False
                    stream_ptr = torch.cuda.current_stream(o_flat.device).cuda_stream
                    w_g, s_g = wo_a_gemv
                    wk = 32 if m <= 16 else 16
                    z = ext.mxfp8_gemv(
                        o_flat,
                        w_g,
                        s_g,
                        wk,
                        1 if merge_pdl else 0,
                        stream_ptr,
                    )
                    if pub_target is not None and wo_b_gemv is not None and z.is_contiguous():
                        logger.info_once(
                            "DeepSeek-V4.1 Hopper Attention: fused wo_b GEMV + AllReduceMHC multicast publish active"
                        )
                        wb_wk = 16 if m <= 8 else 8
                        ext.mxfp8_gemv_publish(
                            z,
                            wo_b_gemv[0],
                            wo_b_gemv[1],
                            pub_target._stage_state,
                            int(pub_target._multicast),
                            int(pub_target.tp),
                            int(pub_target.rank),
                            int(pub_target.capacity),
                            wb_wk,
                            1,
                            1,
                            stream_ptr,
                        )
                        return PublishedAttentionOutput(m)
                    return self._wo_b_proj(z)
        return super()._o_proj(attn_out, positions)

    def _forward_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        attn_metadata: DeepseekV4FlashMLAMetadata | None,
        swa_only: bool,
        output: torch.Tensor,
    ) -> None:
        """Sparse MLA of the decode tokens over their window and selected
        keys. On pure low-batch decode, fuses inverse RoPE so `_o_proj` runs
        2-group FP8 GEMV directly."""
        num_tokens = swa_metadata.num_decode_tokens
        heads = self.n_local_heads
        assert swa_metadata.decode_swa_indices is not None
        assert swa_metadata.decode_swa_lens is not None
        compressed_indices = compressed_lens = None
        if not swa_only:
            # Local indices filled by the index-source layer's indexer.
            # Cache across consumer layers sharing (index_source, kv_source, compress_ratio).
            assert attn_metadata is not None
            assert swa_metadata.is_valid_token is not None
            assert swa_metadata.token_to_req_indices is not None
            assert self.topk_indices_buffer is not None
            if os.environ.get("HOPPER_NO_ATTN"):
                compressed_indices, compressed_lens = (
                    compute_global_topk_indices_and_lens(
                        self.topk_indices_buffer[:num_tokens],
                        swa_metadata.token_to_req_indices,
                        attn_metadata.block_table[: swa_metadata.num_decodes],
                        attn_metadata.block_size // self.compress_ratio,
                        swa_metadata.is_valid_token[:num_tokens],
                    )
                )
            else:
                fc = get_forward_context()
                am = fc.attn_metadata
                cache = getattr(fc, "_hopper_global_topk_cache", None)
                if cache is None or cache[0] is not am:
                    cache = (am, {})
                    fc._hopper_global_topk_cache = cache
                cache_map = cache[1]
                cache_key = (
                    self.index_source_layer_id,
                    self.compressed_cache_prefix,
                    self.compress_ratio,
                    num_tokens,
                )
                if self.is_index_source or cache_key not in cache_map:
                    compressed_indices, compressed_lens = (
                        compute_global_topk_indices_and_lens(
                            self.topk_indices_buffer[:num_tokens],
                            swa_metadata.token_to_req_indices,
                            attn_metadata.block_table[: swa_metadata.num_decodes],
                            attn_metadata.block_size // self.compress_ratio,
                            swa_metadata.is_valid_token[:num_tokens],
                        )
                    )
                    cache_map[cache_key] = (compressed_indices, compressed_lens)
                else:
                    compressed_indices, compressed_lens = cache_map[cache_key]

        positions = None
        cos_sin_f32 = None
        if (
            swa_metadata.num_prefill_tokens == 0
            and num_tokens == output.shape[0]
            and self._can_use_fused_o_proj(num_tokens)
        ):
            pos = getattr(self, "_decode_positions", None)
            if pos is not None and pos.shape[0] >= num_tokens and pos.dtype == torch.int64 and pos.is_contiguous():
                positions = pos[:num_tokens]
                cos_sin_f32 = rope_table_f32(self.rotary_emb)
                self._o_proj_inv_rope_done = True

        pub_ctx = getattr(self, "_hopper_publish_ctx", None)
        if pub_ctx is not None and pub_ctx[0] is not None and self._o_proj_inv_rope_done:
            # mhc_coefficients (~12 us) finished during wqa+norm+wqb+qnorm (~16 us);
            # join here BEFORE sparse_mla so merge -> wo_a -> wo_b_publish -> AllReduceMHC
            # forms a completely unbroken SM90a PDL chain!
            torch.cuda.current_stream(q.device).wait_stream(pub_ctx[0])
            self._hopper_mhc_joined = True
        else:
            self._hopper_mhc_joined = False

        self._o_proj_merge_pdl = bool(
            sparse_mla(
                q[:, :heads],
                self.swa_cache_layer.kv_cache,
                swa_metadata.decode_swa_indices.view(num_tokens, -1),
                swa_metadata.decode_swa_lens,
                kv_cache,
                compressed_indices,
                compressed_lens,
                self.attn_sink[:heads],
                self.scale,
                positions,
                cos_sin_f32,
                output[:, :heads],
                v4_records=True,
            )
        )

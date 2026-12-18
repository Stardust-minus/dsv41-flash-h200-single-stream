# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSV4.1 output projection with a small-batch SM100/SM103 fusion."""

from collections.abc import Callable
import os

import torch
from torch import nn

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.mxfp8.pytorch import TorchMxFp8LinearKernel
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _fused_wo_a_max_tokens(layer: nn.Module) -> int:
    max_tokens = getattr(layer, "_fused_wo_a_token_limit", None)
    if max_tokens is None:
        # Additional token tiles only pay off for smaller grids.
        ctas_per_tile = layer.n_local_heads * (layer.o_lora_rank // 128)
        max_tokens = 96 if ctas_per_tile <= 128 else 32
        layer._fused_wo_a_token_limit = max_tokens
    return max_tokens


def _can_fuse_wo_a(layer: nn.Module) -> bool:
    """Whether the attention layer matches the fused WO-A kernel's layout."""
    # The fused kernel never materializes the BF16 input an adapter on wo_a
    # needs, so such a layer takes ``deep_gemm_fp8_o_proj`` instead.
    if getattr(layer.wo_a, "requires_unquantized_input", False):
        return False
    method = getattr(layer.wo_b, "scheme", layer.wo_b.quant_method)
    return (
        current_platform.is_device_capability_family(100)
        # WO-A is FP8 with per-32 scales, and WO-B takes MXFP8 input directly.
        and layer._einsum_recipe == (1, 1, 32)
        and get_input_quant_key(layer.wo_b) == kMxfp8Dynamic
        and isinstance(
            getattr(method, "kernel", None),
            (FlashInferCutedslMxfp8LinearKernel, TorchMxFp8LinearKernel),
        )
        # A group's heads form one portable (<= 8 CTA) cluster.
        and layer.n_local_heads // layer.n_local_groups <= 8
        and (layer.nope_head_dim, layer.rope_head_dim) == (448, 64)
        and layer.o_lora_rank % 128 == 0
    )


def _fused_wo_a_shape(layer: nn.Module) -> dict[str, int]:
    """The fused WO-A kernel's warmup arguments for `layer`."""
    return dict(
        max_tokens=_fused_wo_a_max_tokens(layer),
        n_groups=layer.n_local_groups,
        heads_per_group=layer.n_local_heads // layer.n_local_groups,
        o_lora_rank=layer.o_lora_rank,
    )


def precompile_dsv41_o_proj_early_trigger(layer: nn.Module, max_tokens: int) -> None:
    """Compile the fused WO-A variant `dsv41_o_proj` dispatches with
    `early_trigger`, for its token counts up to `max_tokens`."""
    if _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        shape = _fused_wo_a_shape(layer)
        shape["max_tokens"] = min(shape["max_tokens"], max_tokens)
        _FUSED_WO_A_KERNEL.warmup(**shape, early_trigger=True)


def register_dsv41_o_proj_warmup(layer: nn.Module) -> None:
    """Warm the fused WO-A token counts `dsv41_o_proj` can dispatch."""
    # Draft models load outside the warmup registry; their layers share the
    # target's attention shapes, so the target's registration covers them too.
    if _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        _FUSED_WO_A_KERNEL.register_warmup(**_fused_wo_a_shape(layer))


def dsv41_o_proj(
    layer: nn.Module,
    attn_out: torch.Tensor,
    positions: torch.Tensor,
    wo_b_proj: Callable[..., torch.Tensor] | None = None,
    early_trigger: bool = False,
) -> torch.Tensor:
    """`deep_gemm_fp8_o_proj` with WO-A fused for small SM100/SM103 batches;
    `wo_b_proj` replaces `layer._wo_b_proj`. With `early_trigger`, the
    fused WO-A launches `wo_b_proj` (PDL) right after its TMEM allocation,
    for a `wo_b_proj` that loads its weights before its grid wait."""
    wo_b_proj = wo_b_proj or layer._wo_b_proj
    o = attn_out[:, : layer.n_local_heads, :]
    cos_sin_cache = layer.rotary_emb.cos_sin_cache
    if 1 <= o.shape[0] <= _fused_wo_a_max_tokens(layer) and _can_fuse_wo_a(layer):
        from .fused_wo_a import _FUSED_WO_A_KERNEL

        q, scales = _FUSED_WO_A_KERNEL(
            x=o,
            positions=positions,
            rope=cos_sin_cache,
            weight=layer.wo_a.weight,
            weight_scale=layer.wo_a.weight_scale,
            early_trigger=early_trigger,
        )
        return wo_b_proj(
            QuantizedActivation(q, scales, o.dtype, q.shape, kMxfp8Dynamic)
        )
    if (
        current_platform.is_device_capability(90)
        and not os.environ.get("HOPPER_NO_INPLACE_INV_ROPE")
        and isinstance(o, torch.Tensor)
        and o.shape[0] > 0
        and o.dtype == torch.bfloat16
        and o.dim() == 3
        and o.is_contiguous()
        and layer.nope_head_dim == 448
        and layer.rope_head_dim == 64
        and o.shape[2] == 512
        and layer.wo_a.weight.dtype == torch.bfloat16
        and layer.wo_a.weight.dim() == 2
        and not getattr(layer.wo_a, "requires_unquantized_input", False)
        and positions.dtype in (torch.int64, torch.int32)
        and positions.is_contiguous()
    ):
        from ..quantization import _load_hopper_ext
        from ..specialized_decode.ampere import rope_table_f32

        _dg_ext = _load_hopper_ext("hopper_prefill_dg_fast")
        _cs_f32 = (
            cos_sin_cache
            if cos_sin_cache.dtype == torch.float32
            else (
                None
                if torch.cuda.is_current_stream_capturing()
                else rope_table_f32(layer.rotary_emb)
            )
        )
        if _dg_ext is not None and _cs_f32 is not None:
            logger.info_once(
                "DeepSeek-V4.1 Hopper O-Proj: lossless zero-alloc in-place inv_rope_bf16_ + grouped bmm active"
            )
            _dg_ext.inv_rope_bf16_(o, positions, _cs_f32, 448, 64)
            n_groups = layer.n_local_groups
            o_lora_rank = layer.o_lora_rank
            o_grouped = o.view(o.shape[0], n_groups, -1)
            grouped_weight = layer.wo_a.weight.view(n_groups, o_lora_rank, -1)
            z = torch.empty(
                (o.shape[0], n_groups, o_lora_rank),
                device=o.device,
                dtype=torch.bfloat16,
            )
            torch.bmm(
                o_grouped.transpose(0, 1),
                grouped_weight.transpose(1, 2),
                out=z.transpose(0, 1),
            )
            return wo_b_proj(z.flatten(1))
    z = layer.wo_a.grouped_forward(
        o,
        positions,
        cos_sin_cache,
        n_groups=layer.n_local_groups,
        heads_per_group=layer.n_local_heads // layer.n_local_groups,
        nope_dim=layer.nope_head_dim,
        rope_dim=layer.rope_head_dim,
        o_lora_rank=layer.o_lora_rank,
        einsum_recipe=layer._einsum_recipe,
        tma_aligned_scales=layer._tma_aligned_scales,
    )
    return wo_b_proj(z.flatten(1))

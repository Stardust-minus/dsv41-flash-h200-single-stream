# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 quantization methods on NVIDIA GPUs before SM100.

`DeepseekV4FP8Config` asks this module, on CUDA only, for the methods of
the MXFP8 linear layers and of the MXFP4 routed experts:

- On A100 (SM80) and H100 (SM90, except at TP1) the MXFP8 linear layers run
  as BF16 GEMMs on weights dequantized once at load, and decode steps of a few
  rows on an FP8 GEMV kernel that reads a packed copy of the FP8 weights.
- On A100 and H100 the Marlin MXFP4 experts pad the per-rank intermediate
  size to a multiple of 64 instead of 128, and leave their top-k reduction to
  the next mHC boundary. vLLM picks the experts' backend: Marlin on A100,
  Humming on H100 unless `--moe-backend marlin` is given.

Every other GPU gets the stock methods.
"""

from __future__ import annotations

import functools
import importlib.util
import os
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
    MarlinExperts,
    fused_marlin_moe,
)
try:
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
except ImportError:
    HummingIndexedExperts = None  # type: ignore[misc, assignment]
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import FusedMoEConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        ExpertTokensMetadata,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

logger = init_logger(__name__)

_HOPPER_EXT_DIR = os.environ.get(
    "HOPPER_KERNEL_BUILD_DIR", "/opt/ds-v41-opt/kernels/build"
)


@functools.cache
def _load_hopper_ext(name: str) -> Any | None:
    """Load a pre-compiled SM90a CUDA extension from `_HOPPER_EXT_DIR`."""
    if not current_platform.is_device_capability(90):
        return None
    so_path = os.path.join(_HOPPER_EXT_DIR, f"{name}.so")
    if not os.path.exists(so_path):
        return None
    spec = importlib.util.spec_from_file_location(name, so_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    logger.info_once("Loaded Hopper SM90a extension: %s", so_path)
    return mod


@functools.cache
def _hopper_moe_scratch(device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-device static scratch buffers for HopperMxfp4Moe (3.5 MB/GPU)."""
    dev = torch.device("cuda", device_index)
    route_buf = torch.empty(32768, dtype=torch.uint8, device=dev)
    inter13_splits = torch.empty((4, 192, 1152), dtype=torch.float32, device=dev)
    return route_buf, inter13_splits


@functools.cache
def _hopper_router_scratch(device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-device static scratch buffers for HopperFusedRouter V5 (360 KB/GPU)."""
    dev = torch.device("cuda", device_index)
    partials = torch.empty((10, 24, 384), dtype=torch.float32, device=dev)
    ticket = torch.zeros(1, dtype=torch.int32, device=dev)
    return partials, ticket


@functools.cache
def _hopper_mhc_scratch(device_index: int) -> torch.Tensor:
    """Per-device static partials buffer for Hopper mHC MMA (96 KB/GPU)."""
    dev = torch.device("cuda", device_index)
    return torch.empty((24, 25, 40), dtype=torch.float32, device=dev)


@functools.cache
def _hopper_mhc_v3_scratch(device_index: int) -> torch.Tensor:
    """Per-device static partials buffer for Hopper mHC V3 (256 KB/GPU, splits<=80)."""
    dev = torch.device("cuda", device_index)
    return torch.empty((80, 25, 32), dtype=torch.float32, device=dev)


@functools.cache
def _hopper_router_v6_scratch(device_index: int) -> torch.Tensor:
    """Per-device static partials buffer for HopperFusedRouter V6 (295 KB/GPU, 0 atomics)."""
    dev = torch.device("cuda", device_index)
    return torch.empty((8, 24, 384), dtype=torch.float32, device=dev)


@functools.cache
def _hopper_aux_mma_scratch(device_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate per-stream partials buffers for Indexer aux0 (N=1024) and aux1 (N=64)."""
    dev = torch.device("cuda", device_index)
    p0 = torch.empty((4, 24, 1024), dtype=torch.float32, device=dev)
    p1 = torch.empty((16, 24, 64), dtype=torch.float32, device=dev)
    return p0, p1


@functools.cache
def _hopper_wqa_sk_scratch(device_index: int) -> torch.Tensor:
    """Static FP32 Split-K=4 partials buffer for wqa_wkv N32 GEMV (688 KB/GPU)."""
    dev = torch.device("cuda", device_index)
    return torch.empty((4, 24, 1792), dtype=torch.float32, device=dev)


def mxfp8_linear_as_bf16() -> bool:
    """Whether the MXFP8 linear layers run as BF16 GEMMs: on A100 (SM80) and
    H100 (SM90), whose MXFP8 kernels (Marlin, Humming) are slower than cuBLAS
    on the weights dequantized once at load at decode sizes. SM80 always does
    (its attention reads the BF16 `wo_a` weight); SM90 only when no MXFP8
    linear backend is requested explicitly and not at TP1, where every rank
    holds whole dense layers and the BF16 copy and the GEMV's packed copy cost
    12.4 GiB per GPU for DeepSeek-V4.1-Flash, against about 1% of decode time."""
    if current_platform.is_device_capability(80):
        return True
    if not current_platform.is_device_capability(90):
        return False
    if get_tensor_model_parallel_world_size() == 1:
        return False
    kernel_config = get_current_vllm_config().kernel_config
    overrides = kernel_config.linear_backend_per_quant or {}
    return (overrides.get("mxfp8") or kernel_config.linear_backend) == "auto"


# Decode steps of at most this many rows run the MXFP8 linear layers on the
# FP8 GEMV kernel (``specialized_decode/ampere/gemv.py``), which reads the FP8
# weights, half the bytes of the BF16 copy. Larger steps and prefill keep
# cuBLAS on the BF16 copy. On H100 at TP8 a layer's dense GEMMs take 0.65x
# cuBLAS's time at 6 rows, 0.71x at 12 and 0.77x at 24, and about the same
# time at 48. The packed copy costs N x K bytes per layer (about 29 MB per
# decoder layer, 1.2 GB per GPU at TP8), taken from the KV cache.
GEMV_MAX_ROWS = 24


def pack_for_gemv(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The GEMV kernel's copy of an MXFP8 weight `[N, K]` with row-expanded
    UE8M0 scales `[N, K / 32]`, or None for a weight it cannot take: a
    shape that is not whole 32 x 32 blocks, scales that differ within a block's
    rows, or a scale above `2^7`."""
    from .specialized_decode.ampere.gemv import GROUP, MAX_SCALE_CODE, pack_weight

    n, k = weight.shape
    if weight.element_size() != 1 or n % GROUP or k % GROUP:
        return None
    codes = scales[:n, : k // GROUP].contiguous().view(torch.uint8)
    blocks = codes.view(n // GROUP, GROUP, k // GROUP)
    if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
        return None
    if int(codes.max()) > MAX_SCALE_CODE:
        return None
    return pack_weight(weight, codes)


@functools.cache
def bf16_mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """`ModelOptLinearMethod` with the MXFP8 weights dequantized to BF16 at
    load (the emulation kernel) instead of the platform's MXFP8 kernel, and
    decode steps of at most `GEMV_MAX_ROWS` rows on the FP8 GEMV kernel."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
    )

    from .specialized_decode.ampere.gemv import mxfp8_gemv

    class DecodeGemvMxfp8LinearKernel(EmulationMxfp8LinearKernel):
        """BF16 cuBLAS on the weights dequantized at load, and the FP8 GEMV
        on a packed copy of the FP8 weights for small decode steps."""

        # The packed weights, their scale factors and their own ticket
        # counters (one per 16 rows; projections of one layer run on several
        # streams at once), or None when the GEMV cannot take the weight.
        gemv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            weight, scales = layer.weight, layer.weight_scale
            assert isinstance(weight, torch.Tensor)
            assert isinstance(scales, torch.Tensor)
            packed = None
            if self.config.bmm_batch_size is None:
                packed = pack_for_gemv(weight.data, scales.data)
            super().process_weights_after_loading(layer)
            if self.gemv is not None:
                # A reload of the weights (reload_weights, a weight update in
                # RL) runs this again, and captured CUDA graphs read the first
                # packed copy by its address: write the new one into it. (A
                # reload in the kernel's own format copies only the layer's
                # parameters and leaves the packed copy as it was.)
                if packed is None:
                    raise RuntimeError(
                        "reloaded MXFP8 weights no longer fit the FP8 GEMV"
                    )
                self.gemv[0].copy_(packed[0])
                self.gemv[1].copy_(packed[1])
            elif packed is not None:
                blocks, factors = packed
                counters = torch.zeros(
                    blocks.shape[0], dtype=torch.int32, device=blocks.device
                )
                self.gemv = (blocks, factors, counters)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                self.gemv is not None
                and bias is None
                and x.dim() == 2
                and 0 < x.shape[0] <= GEMV_MAX_ROWS
                and x.dtype == torch.bfloat16
                and x.stride(1) == 1
                and x.stride(0) % 8 == 0
                and x.data_ptr() % 16 == 0
            ):
                blocks, factors, counters = self.gemv
                # Fast SM90a streaming GEMV V4 for attention dense projections (single-kernel sp=1):
                #   fused_wqa_wkv (1792x5120 -> 112x160): wk=32 (5.45 us)
                #   wq_b          (8192x1280 -> 512x40):  wk=8  (5.40 us)
                #   wo_b          (5120x2048 -> 320x64):  wk=16 (M<=8, 5.09 us) / wk=8 (M>8, 5.49 us)
                if not os.environ.get("HOPPER_NO_WOB") and x.shape[0] <= 24:
                    nt, kg = blocks.shape[0], blocks.shape[1]
                    wk = 0
                    wait_pdl = 0
                    if nt == 320 and kg in (32, 64):
                        wk = 8
                        wait_pdl = 1
                    elif nt == 112 and kg == 160:
                        wk = 32 if x.shape[0] <= 16 else 16
                        wait_pdl = 1
                    elif nt in (256, 512) and kg == 40:
                        wk = 4 if x.shape[0] <= 8 else 8
                        wait_pdl = 1
                    elif nt in (36, 72) and kg == 160:
                        # shared_experts gate_up (1152x5120 TP4 / 576x5120 TP8)
                        wk = 32 if x.shape[0] <= 16 else 16
                    elif nt == 96 and kg == 160:
                        # draft context_wkv_proj (1536x5120)
                        wk = 32 if x.shape[0] <= 16 else 16
                    elif nt >= 144 and kg >= 32:
                        # engram.wkv (400x64), main_proj (320x480), indexer.wq_b (256x40)
                        # V6 BATCH=4 wk=8 hits 3.52 TB/s on main_proj (-9.9us) & 2.04 TB/s on engram.wkv (-1.0us)!
                        wk = 8
                    if wk > 0:
                        ext = _load_hopper_ext("hopper_mxfp8_gemv_prod")
                        if ext is not None:
                            return ext.mxfp8_gemv(
                                x,
                                blocks.unsqueeze(0),
                                factors.unsqueeze(0),
                                wk,
                                wait_pdl,
                                torch.cuda.current_stream(x.device).cuda_stream,
                            )
                return mxfp8_gemv(x, blocks, factors, counters=counters)
            return super().apply_weights(layer, x, bias)

    class BF16Mxfp8LinearMethod(ModelOptLinearMethod):
        """The MXFP8 linear layer as a BF16 GEMM on dequantized weights."""

        # As declared by `ModelOptLinearMethod`, which holds any selected
        # kernel; mypy would otherwise type it from the assignment below.
        kernel: Any

        def create_weights(self, layer, *args, **kwargs) -> None:
            super().create_weights(layer, *args, **kwargs)
            logger.info_once(
                "DeepSeek-V4.1 MXFP8 linear layers: BF16 GEMMs on weights "
                "dequantized at load, FP8 GEMV up to %d rows, in place of %s",
                GEMV_MAX_ROWS,
                type(self.kernel).__name__,
            )
            self.kernel = DecodeGemvMxfp8LinearKernel(
                Mxfp8LinearLayerConfig(
                    weight_shape=self.fmt.kernel_weight_shape(layer),
                    bmm_batch_size=getattr(layer, "bmm_batch_size", None),
                )
            )

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            bmm_bs = getattr(layer, "bmm_batch_size", None)
            if (
                getattr(layer, "is_bmm", False)
                and bmm_bs in (1, 2)
                and current_platform.is_device_capability(90)
                and (
                    _load_hopper_ext("hopper_mxfp8_gemv_prod") is not None
                    or _load_hopper_ext("hopper_megakernel") is not None
                )
            ):
                weight, scales = layer.weight, layer.weight_scale
                if isinstance(weight, torch.Tensor) and isinstance(scales, torch.Tensor):
                    packed = pack_for_gemv(weight.data, scales.data)
                    if (
                        packed is not None
                        and packed[0].shape[0] % bmm_bs == 0
                        and packed[1].shape[0] % bmm_bs == 0
                    ):
                        b, f = packed
                        grouped = (
                            b.view(bmm_bs, b.shape[0] // bmm_bs, b.shape[1], b.shape[2]).contiguous(),
                            f.view(bmm_bs, f.shape[0] // bmm_bs, f.shape[1]).contiguous(),
                        )
                        existing = getattr(layer, "_hopper_wo_a_gemv", None)
                        if existing is not None:
                            existing[0].copy_(grouped[0])
                            existing[1].copy_(grouped[1])
                        else:
                            layer._hopper_wo_a_gemv = grouped
                        logger.info_once(
                            "DeepSeek-V4.1 Hopper: packed %d-group FP8 wo_a GEMV weights %s",
                            bmm_bs,
                            tuple(grouped[0].shape),
                        )
            super().process_weights_after_loading(layer)

    return BF16Mxfp8LinearMethod


def mxfp8_linear_method_cls() -> type[ModelOptLinearMethod]:
    """The method of the MXFP8 linear layers (`mxfp8_linear_as_bf16`)."""
    if mxfp8_linear_as_bf16():
        return bf16_mxfp8_linear_method_cls()
    from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod

    return ModelOptLinearMethod


@functools.cache
def _identity_index(device: torch.device, length: int) -> torch.Tensor:
    """`arange(length)` as INT32 on `device`, one copy per process: a
    weight reload rebuilds the experts, and the captured CUDA graphs keep
    reading this address."""
    return torch.arange(length, dtype=torch.int32, device=device)


class DeferringMarlinExperts(MarlinExperts):
    """Marlin's experts that can leave the top-k reduction to the next mHC
    boundary's fused all-reduce (`AllReduceMHC.finalize`), as SM100's
    TRT-LLM-Gen experts do: when the layer's config defers a call, GEMM2
    writes its rows unweighted, one per route, and the boundary weights and
    sums them and adds the shared output inside the all-reduce. The rows are
    in route order, so the boundary's row index is the identity: one copy
    per device (`_identity_index`) serves every deferred call (Marlin's
    `post_gemm2_hook` path would build it with a kernel per call)."""

    route_index: torch.Tensor | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Take the deferred calls' row index, outside any CUDA graph."""
        super().process_weights_after_loading(layer)
        if self.moe_config.use_deferred_moe_finalize:
            max_num_tokens = self.moe_config.defer_moe_finalize_max_num_tokens
            assert max_num_tokens > 0 and self.w1_scale is not None
            self.route_index = _identity_index(
                self.w1_scale.device, max_num_tokens * self.moe_config.experts_per_token
            )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> UnfinalizedMoEOutput | None:
        # Fast SM90a custom MXFP4 MoE path for low-batch decode (M <= 24, K=5120,
        # Dual-TP: N_inter=576 for TP4, N_inter=320 for TP8).
        # Handles both deferred target layers (E=384, top-6) and finalized draft layers (E=128, top-3).
        defer = self.moe_config.should_defer_moe_finalize(hidden_states.shape[0])
        hopper_ext = None if os.environ.get("HOPPER_NO_MOE") else _load_hopper_ext("hopper_mxfp4_moe_prod")
        _is_tp4_shape = (
            w1.ndim == 3
            and w1.shape[1] == 320
            and w1.shape[2] == 2304
            and w2.ndim == 3
            and w2.shape[1] == 36
            and w2.shape[2] == 10240
        )
        _is_tp8_shape = (
            w1.ndim == 3
            and w1.shape[1] == 320
            and w1.shape[2] == 1280
            and w2.ndim == 3
            and w2.shape[1] == 20
            and w2.shape[2] == 10240
        )
        if (
            hopper_ext is not None
            and (_is_tp4_shape or _is_tp8_shape)
            and 0 < hidden_states.shape[0] <= 24
            and topk_ids.numel() <= 192
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and hidden_states.shape[1] == 5120
            and w1.shape[0] == global_num_experts
            and global_num_experts <= 512
            and w1.is_contiguous()
            and w2.is_contiguous()
            and self.w1_scale is not None
            and self.w2_scale is not None
            and self.w1_scale.element_size() == 1
            and self.w2_scale.element_size() == 1
            and self.w1_scale.is_contiguous()
            and self.w2_scale.is_contiguous()
            and topk_ids.is_contiguous()
            and topk_ids.dtype in (torch.int32, torch.int64)
            and expert_map is None
            and self.w1_bias is None
            and self.w2_bias is None
            and self.g1_alphas is None
            and self.g2_alphas is None
            and self.w1_zp is None
            and self.w2_zp is None
            and self.post_gemm2_hook is None
            and self._lora_context is None
            and not apply_router_weight_on_input
            and activation.value == "silu"
            and (
                self.activation_config is None
                or (
                    self.activation_config.alpha == 1.0
                    and self.activation_config.beta == 0.0
                    and (
                        self.activation_config.clamp_limit is None
                        or isinstance(self.activation_config.clamp_limit, (int, float))
                    )
                )
            )
            and (defer or (topk_weights.is_contiguous() and topk_weights.dtype in (torch.float32, torch.bfloat16) and output.dtype == torch.bfloat16 and output.is_contiguous()))
        ):
            num_routes = topk_ids.numel()
            n_inter = 576 if _is_tp4_shape else 320
            if workspace2.numel() >= num_routes * 5120 and workspace13.numel() >= num_routes * n_inter:
                clamp_val = (
                    float(self.activation_config.clamp_limit)
                    if self.activation_config is not None
                    and self.activation_config.clamp_limit is not None
                    else 0.0
                )
                route_buf, inter13_splits = _hopper_moe_scratch(hidden_states.device.index)
                inter_out = workspace13.view(-1)[: num_routes * n_inter].view(num_routes, n_inter)
                out_permuted = workspace2.view(-1)[: num_routes * 5120].view(num_routes, 5120)
                stream_ptr = torch.cuda.current_stream(hidden_states.device).cuda_stream
                if defer:
                    assert self.route_index is not None
                    logger.info_once(
                        "DeepSeek-V4.1 MXFP4 MoE: using Hopper SM90a fused PDL kernel (deferred, clamp=%.1f)",
                        clamp_val,
                    )
                    hopper_ext.mxfp4_moe_deferred(
                        hidden_states,
                        w1,
                        w2,
                        self.w1_scale,
                        self.w2_scale,
                        topk_ids,
                        route_buf,
                        inter13_splits,
                        inter_out,
                        out_permuted,
                        global_num_experts,
                        clamp_val,
                        stream_ptr,
                    )
                    return UnfinalizedMoEOutput(
                        gemm2_permuted=out_permuted,
                        expert_weights=topk_weights,
                        expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                            topk_ids
                        ),
                        route_major=True,
                    )
                else:
                    logger.info_once(
                        "DeepSeek-V4.1 MXFP4 MoE: using Hopper SM90a fused PDL kernel (finalized, clamp=%.1f)",
                        clamp_val,
                    )
                    hopper_ext.mxfp4_moe_finalized(
                        hidden_states,
                        w1,
                        w2,
                        self.w1_scale,
                        self.w2_scale,
                        topk_ids,
                        topk_weights,
                        route_buf,
                        inter13_splits,
                        inter_out,
                        out_permuted,
                        output,
                        global_num_experts,
                        clamp_val,
                        stream_ptr,
                    )
                    return None

        # The layer routes the output by the same answer, so a call it defers
        # must defer.
        if hopper_ext is not None and 0 < hidden_states.shape[0] <= 24:
            logger.info_once(
                "HopperMxfp4Moe skipped at M=%d defer=%s w1=%s w2=%s E=%d act=%s cfg=%s w1s=%s tids=%s",
                hidden_states.shape[0],
                defer,
                tuple(w1.shape),
                tuple(w2.shape),
                global_num_experts,
                activation,
                self.activation_config,
                None if self.w1_scale is None else (tuple(self.w1_scale.shape), self.w1_scale.dtype),
                (tuple(topk_ids.shape), topk_ids.dtype),
            )
        if not defer:
            super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
            return None
        if (
            self.post_gemm2_hook is not None
            or self._lora_context is not None
            or apply_router_weight_on_input
            or expert_map is not None
        ):
            raise NotImplementedError(
                "A deferred Marlin call takes no post-GEMM2 hook, LoRA, router "
                "weights on the input or expert map."
            )
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.route_index is not None
        routes: list[torch.Tensor] = []
        # As MarlinExperts.apply, but GEMM2 leaves its rows unweighted and
        # moe_sum keeps them.
        fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=self.activation,
            activation_config=self.activation_config,
            moe_sum=lambda rows, *_: routes.append(rows),
            output=output,
            # Swapped as in MarlinExperts.apply (see workspace_shapes).
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            mul_topk_weights_in_gemm2=False,
        )
        num_routes = topk_ids.numel()
        return UnfinalizedMoEOutput(
            gemm2_permuted=routes[0].view(num_routes, -1),
            expert_weights=topk_weights,
            expanded_idx_to_permuted_idx=self.route_index[:num_routes].view_as(
                topk_ids
            ),
            route_major=True,
        )


_HUMMING_BIAS_PERM: tuple[int, ...] = (
    0, 1, 8, 9, 16, 17, 24, 25,
    2, 3, 10, 11, 18, 19, 26, 27,
    4, 5, 12, 13, 20, 21, 28, 29,
    6, 7, 14, 15, 22, 23, 30, 31,
)


def _hopper_unpack_humming_scale2(
    exp: Any, attr_name: str, num_e: int, min_cols: int
) -> torch.Tensor | None:
    """Return contiguous FP32 scale_2 for Hopper MoE V4:
    - 1D (WeightScale2Type.TENSOR): [E] float32 returned as-is.
    - 2D (WeightScale2Type.CHANNEL): [E, N_pad] bf16/fp16/fp32 unpermuted once
      via the involutive 32-element transform_humming_bias bijection and cached.
    """
    t = getattr(exp, attr_name, None)
    if t is None:
        return None
    if t.ndim == 1:
        if t.shape == (num_e,) and t.dtype == torch.float32 and t.is_contiguous():
            return t
        return None
    if (
        t.ndim == 2
        and t.shape[0] == num_e
        and t.shape[1] >= min_cols
        and (t.shape[1] % 32) == 0
        and t.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        cache_name = f"_hopper_{attr_name}_f32"
        cached = getattr(exp, cache_name, None)
        if (
            cached is not None
            and cached.shape == t.shape
            and cached.device == t.device
            and cached.dtype == torch.float32
        ):
            return cached
        if torch.cuda.is_current_stream_capturing():
            return None
        e, n = t.shape
        unpacked = (
            t.reshape(e, n // 32, 32)[..., _HUMMING_BIAS_PERM]
            .reshape(e, n)
            .to(torch.float32)
            .contiguous()
        )
        setattr(exp, cache_name, unpacked)
        logger.info_once(
            "DeepSeek-V4.1 Hopper MoE V4: unpacked WeightScale2Type.CHANNEL %s %s %s -> FP32",
            attr_name,
            tuple(t.shape),
            t.dtype,
        )
        return unpacked
    return None


if HummingIndexedExperts is not None:

    class DeferringHummingExperts(HummingIndexedExperts):
        """SM90 unified MXFP4 experts on Humming tensors (ZERO extra VRAM):
        - Prefill / large batch (M > 24): native Humming W4A8 WGMMA (2.39x faster than Marlin)
        - Low-batch decode (M <= 24): Hopper SM90a fused PDL W4A16 BF16xFP4 kernel
          reading Humming's packed weight/scale/scale_2 layout directly, skipping padded
          tiles completely, and supporting deferred top-k finalize into mHC all-reduce.
        """

        route_index: torch.Tensor | None = None

        def _ensure_route_index(self, device: torch.device) -> torch.Tensor:
            if self.route_index is None:
                max_num_tokens = max(
                    self.moe_config.defer_moe_finalize_max_num_tokens, 24
                )
                self.route_index = _identity_index(
                    device, max_num_tokens * self.moe_config.experts_per_token
                )
            return self.route_index

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            if hasattr(super(), "process_weights_after_loading"):
                super().process_weights_after_loading(layer)
            if self.moe_config.use_deferred_moe_finalize and self.w1_scale is not None:
                self._ensure_route_index(self.w1_scale.device)
            if self.g1_alphas is not None and self.g1_alphas.ndim == 2:
                _hopper_unpack_humming_scale2(
                    self, "g1_alphas", self.g1_alphas.shape[0], 0
                )
            if self.g2_alphas is not None and self.g2_alphas.ndim == 2:
                _hopper_unpack_humming_scale2(
                    self, "g2_alphas", self.g2_alphas.shape[0], 0
                )

        def apply(
            self,
            output: torch.Tensor,
            hidden_states: torch.Tensor,
            w1: torch.Tensor,
            w2: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            activation: MoEActivation,
            global_num_experts: int,
            expert_map: torch.Tensor | None,
            a1q_scale: torch.Tensor | None,
            a2_scale: torch.Tensor | None,
            workspace13: torch.Tensor,
            workspace2: torch.Tensor,
            expert_tokens_meta: ExpertTokensMetadata | None,
            apply_router_weight_on_input: bool,
        ) -> UnfinalizedMoEOutput | None:
            defer = self.moe_config.should_defer_moe_finalize(hidden_states.shape[0])
            if os.environ.get("HOPPER_NO_MOE"):
                hopper_ext = None
                _is_v4_ext = False
            else:
                hopper_ext = (
                    None
                    if os.environ.get("HOPPER_NO_MOE_V4")
                    else _load_hopper_ext("hopper_mxfp4_moe_v4")
                )
                _is_v4_ext = hopper_ext is not None
                if hopper_ext is None:
                    hopper_ext = _load_hopper_ext("hopper_mxfp4_moe_prod")
            _is_tp4_shape = (
                w1.ndim == 3
                and w1.shape[1] == 80
                and w1.shape[2] == 10240
                and w2.ndim == 3
                and w2.shape[1] == 10
                and w2.shape[2] == 40960
            )
            _is_tp8_shape = (
                w1.ndim == 3
                and w1.shape[1] == 80
                and w1.shape[2] == 6144
                and w2.ndim == 3
                and w2.shape[1] == 6
                and w2.shape[2] == 40960
            )
            _n_inter_chk = 576 if _is_tp4_shape else 320
            _g1_f32 = _hopper_unpack_humming_scale2(
                self, "g1_alphas", global_num_experts, 2 * _n_inter_chk
            )
            _g2_f32 = _hopper_unpack_humming_scale2(
                self, "g2_alphas", global_num_experts, 5120
            )
            if (
                hopper_ext is not None
                and hasattr(hopper_ext, "mxfp4_moe_humming_deferred")
                and (_is_tp4_shape or _is_tp8_shape)
                and 0 < hidden_states.shape[0] <= 24
                and topk_ids.numel() <= 192
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_contiguous()
                and hidden_states.shape[1] == 5120
                and w1.shape[0] == global_num_experts
                and global_num_experts <= 512
                and w1.is_contiguous()
                and w2.is_contiguous()
                and self.w1_scale is not None
                and self.w2_scale is not None
                and self.w1_scale.element_size() == 1
                and self.w2_scale.element_size() == 1
                and self.w1_scale.is_contiguous()
                and self.w2_scale.is_contiguous()
                and _g1_f32 is not None
                and _g2_f32 is not None
                and (_is_v4_ext or (_g1_f32.ndim == 1 and _g2_f32.ndim == 1))
                and topk_ids.is_contiguous()
                and topk_ids.dtype in (torch.int32, torch.int64)
                and expert_map is None
                and self.w1_bias is None
                and self.w2_bias is None
                and self.w1_zp is None
                and self.w2_zp is None
                and not apply_router_weight_on_input
                and activation.value == "silu"
                and (
                    self.activation_config is None
                    or (
                        self.activation_config.alpha == 1.0
                        and self.activation_config.beta == 0.0
                        and (
                            self.activation_config.clamp_limit is None
                            or isinstance(
                                self.activation_config.clamp_limit, (int, float)
                            )
                        )
                    )
                )
                and (
                    defer
                    or (
                        topk_weights.is_contiguous()
                        and topk_weights.dtype in (torch.float32, torch.bfloat16)
                        and output.dtype == torch.bfloat16
                        and output.is_contiguous()
                    )
                )
            ):
                num_routes = topk_ids.numel()
                n_inter = 576 if _is_tp4_shape else 320
                if (
                    workspace2.numel() >= num_routes * 5120
                    and workspace13.numel() >= num_routes * n_inter
                ):
                    clamp_val = (
                        float(self.activation_config.clamp_limit)
                        if self.activation_config is not None
                        and self.activation_config.clamp_limit is not None
                        else 0.0
                    )
                    route_buf, inter13_splits = _hopper_moe_scratch(
                        hidden_states.device.index
                    )
                    inter_out = workspace13.view(-1)[: num_routes * n_inter].view(
                        num_routes, n_inter
                    )
                    out_permuted = workspace2.view(-1)[: num_routes * 5120].view(
                        num_routes, 5120
                    )
                    stream_ptr = torch.cuda.current_stream(
                        hidden_states.device
                    ).cuda_stream
                    if defer:
                        ridx = self._ensure_route_index(hidden_states.device)
                        logger.info_once(
                            "DeepSeek-V4.1 Unified Humming MXFP4 MoE: using Hopper SM90a fused PDL kernel (deferred, n_inter=%d, clamp=%.1f)",
                            n_inter,
                            clamp_val,
                        )
                        hopper_ext.mxfp4_moe_humming_deferred(
                            hidden_states,
                            w1,
                            w2,
                            self.w1_scale,
                            self.w2_scale,
                            _g1_f32,
                            _g2_f32,
                            topk_ids,
                            route_buf,
                            inter13_splits,
                            inter_out,
                            out_permuted,
                            global_num_experts,
                            clamp_val,
                            stream_ptr,
                        )
                        return UnfinalizedMoEOutput(
                            gemm2_permuted=out_permuted,
                            expert_weights=topk_weights,
                            expanded_idx_to_permuted_idx=ridx[:num_routes].view_as(
                                topk_ids
                            ),
                            route_major=True,
                        )
                    else:
                        logger.info_once(
                            "DeepSeek-V4.1 Unified Humming MXFP4 MoE: using Hopper SM90a fused PDL kernel (finalized, n_inter=%d, clamp=%.1f)",
                            n_inter,
                            clamp_val,
                        )
                        hopper_ext.mxfp4_moe_humming_finalized(
                            hidden_states,
                            w1,
                            w2,
                            self.w1_scale,
                            self.w2_scale,
                            _g1_f32,
                            _g2_f32,
                            topk_ids,
                            topk_weights,
                            route_buf,
                            inter13_splits,
                            inter_out,
                            out_permuted,
                            output,
                            global_num_experts,
                            clamp_val,
                            stream_ptr,
                        )
                        return None

            if not defer:
                # Prefill Humming-native WGMMA fast path when BF16 activations reach apply() directly.
                if (
                    not os.environ.get("HOPPER_NO_PREFILL_MOE")
                    and (_is_tp4_shape or _is_tp8_shape)
                    and hidden_states.shape[0] >= 2048
                    and (not _is_tp4_shape or hidden_states.shape[0] <= 16384)
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.is_contiguous()
                    and hidden_states.shape[1] == 5120
                    and expert_map is None
                    and not apply_router_weight_on_input
                    and activation.value == "silu"
                    and self.w1_scale is not None
                    and self.w2_scale is not None
                    and self.g1_alphas is not None
                    and self.g2_alphas is not None
                    and self.g1_alphas.ndim == 1
                    and self.g2_alphas.ndim == 1
                ):
                    pf_moe_ext = _load_hopper_ext("hopper_prefill_moe_opt")
                    if pf_moe_ext is not None:
                        clamp_val = (
                            float(self.activation_config.clamp_limit)
                            if self.activation_config is not None
                            and self.activation_config.clamp_limit is not None
                            else 10.0
                        )
                        direct_red = os.environ.get("HOPPER_PREFILL_MOE_DET") != "1"
                        logger.info_once(
                            "DeepSeek-V4.1 Hopper Prefill MoE: RS-WGMMA Humming-native active (T=%d, direct_reduce=%s)",
                            hidden_states.shape[0],
                            direct_red,
                        )
                        pf_moe_ext.humming_prefill_moe_forward(
                            hidden_states,
                            w1,
                            self.w1_scale,
                            self.g1_alphas,
                            w2,
                            self.w2_scale,
                            self.g2_alphas,
                            topk_ids,
                            topk_weights,
                            output,
                            None,
                            clamp_val,
                            direct_red,
                        )
                        return None
                super().apply(
                    output,
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation,
                    global_num_experts,
                    expert_map,
                    a1q_scale,
                    a2_scale,
                    workspace13,
                    workspace2,
                    expert_tokens_meta,
                    apply_router_weight_on_input,
                )
                return None

            # Fallback deferred Humming path (e.g. HOPPER_NO_MOE=1)
            assert not apply_router_weight_on_input
            buffers = self.prepare_buffers(
                workspace13,
                workspace2,
                topk_ids.size(0),
                topk_ids.size(1),
                activation,
            )
            moe_kwargs1, moe_kwargs2, scatter_idx = self.prepare_humming_moe_kwargs(
                topk_ids=topk_ids,
                expert_map=expert_map,
                expert_tokens_meta=expert_tokens_meta,
            )
            inputs, input_scale, input_scale_2 = self.process_input(
                "w13",
                inputs=hidden_states,
                input_scale=a1q_scale,
                quanted_input=buffers.get("quanted_gate_up_input", None),
            )
            self.humming_forward(
                "w13",
                inputs=inputs,
                weight=w1,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["gate_up_output"],
                **moe_kwargs1,
            )
            inputs, input_scale, input_scale_2 = self.process_input(
                "w2",
                inputs=buffers["gate_up_output"],
                quanted_input=buffers["quanted_down_input"],
                activation=activation,
                scatter_idx=scatter_idx,
            )
            self.humming_forward(
                "w2",
                inputs=inputs,
                weight=w2,
                input_scale=input_scale,
                input_scale_2=input_scale_2,
                outputs=buffers["down_output"].view(-1, hidden_states.size(-1)),
                **moe_kwargs2,
            )
            num_routes = topk_ids.numel()
            ridx = self._ensure_route_index(hidden_states.device)
            return UnfinalizedMoEOutput(
                gemm2_permuted=buffers["down_output"].view(num_routes, -1),
                expert_weights=topk_weights,
                expanded_idx_to_permuted_idx=ridx[:num_routes].view_as(topk_ids),
                route_major=True,
            )

else:
    DeferringHummingExperts = None  # type: ignore[misc, assignment]


class MarlinMxfp4MoEMethod(Mxfp4MoEMethod):
    """The MXFP4 routed experts on SM80 and SM90: with the Marlin backend, the
    per-rank intermediate size is padded to a multiple of 64 instead of 128.

    Marlin's MXFP4 path rounds the intermediate size up to 128, but Marlin
    needs only 64, its smallest N tile of GEMM1 and K tile of GEMM2 (as
    `marlin_moe_padded_intermediate` states). At TP8 the 2304-wide experts
    leave 288 columns per rank: 384 with 128, so a quarter of every expert's
    bytes are zeros, and 320 with 64. The padded weights are zero, so the
    products are unchanged; only FP32 summation orders change (GEMM2's K
    split, and how the GEMMs split their work across SMs).

    The backend is vLLM's choice: Marlin on SM80; on SM90, Humming with block
    FP8 activations unless `--moe-backend marlin` is given."""

    def __init__(self, moe: FusedMoEConfig, activation_key: QuantKey | None = None):
        super().__init__(moe, activation_key=activation_key)
        if (
            current_platform.is_device_capability(90)
            or current_platform.is_device_capability(80)
        ) and self.experts_cls is MarlinExperts:
            # SM90 fuses the TP all-reduce into the mHC boundaries and SM80
            # reduces at them with its own kernel; both can take the top-k
            # reduction too.
            self.experts_cls = DeferringMarlinExperts
        elif (
            current_platform.is_device_capability(90)
            and HummingIndexedExperts is not None
            and DeferringHummingExperts is not None
            and self.experts_cls is HummingIndexedExperts
            and not os.environ.get("HOPPER_NO_HUMMING_DECODE")
        ):
            self.experts_cls = DeferringHummingExperts

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        """The stock sizes, except the Marlin intermediate size (class
        docstring)."""
        hidden_size, rounded = super().maybe_roundup_sizes(
            hidden_size, intermediate_size_per_partition, act_dtype, moe_parallel_config
        )
        if self.mxfp4_backend == Mxfp4MoeBackend.MARLIN:
            rounded = round_up(intermediate_size_per_partition, 64)
        return hidden_size, rounded


def mxfp4_moe_method(moe: FusedMoEConfig) -> Mxfp4MoEMethod:
    """The method of the MXFP4 routed experts: `MarlinMxfp4MoEMethod`
    on A100 (SM80) and H100 (SM90), the stock method elsewhere, with the
    checkpoint's MXFP8 activation."""
    method_cls = (
        MarlinMxfp4MoEMethod
        if current_platform.is_device_capability(80)
        or current_platform.is_device_capability(90)
        else Mxfp4MoEMethod
    )
    return method_cls(moe, activation_key=kMxfp8Dynamic)

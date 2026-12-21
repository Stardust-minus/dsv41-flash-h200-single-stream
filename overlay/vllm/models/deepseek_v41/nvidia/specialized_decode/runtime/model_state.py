# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The model states of the specialized decode and of SM80 and SM90.

`DeepseekV41MetadataGraphModelState` is `DeepseekV41ModelState` plus:

- CUDA graphs of the attention metadata builds of FULL decode steps
  (`metadata_graphs`), recorded with the inner CUDA graphs and replayed in
  place of the eager build. A step that replays one gathers its engram
  lookback windows on a side stream beside it, so the metadata graph hands
  off to the forward's graph with no eager kernel between them;
- no replay-start upload for decode steps whose starts are known to be zero.

SM80 and SM90 use it as is. `DeepseekV41SpecializedDecodeModelState` adds
the decode executors of the target and of the DSpark draft model, built and
warmed up once the weights are loaded (the model runner creates the model
state after loading the target and draft models, and before memory
profiling).
"""

from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import nn

from vllm.config import CUDAGraphMode, VllmConfig
from vllm.utils.torch_utils import current_stream
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

from ...model_state import DeepseekV41ModelState
from .. import take_drafts
from .draft import check_low_batch_graph
from .metadata_graphs import AttnMetadataCudaGraphs, GraphKey
from .warmup import warm_up


_HOPPER_RS_INSTALLED = False
_SHARDED_RS_KEEPALIVE: list[Any] = []


def _install_hopper_rejection_sampler(rs_ext: Any, device: torch.device) -> None:
    """Replace Triton block/strict rejection_sample, apply_temperature,
    TP-sharded RS (skipping Target LMHead AllGatherRows), and post-Markov
    eager prep kernels with bit-exact SM90a PDL CUDA kernels."""
    global _HOPPER_RS_INSTALLED
    if _HOPPER_RS_INSTALLED:
        return
    import os
    import torch.distributed as dist
    from vllm.distributed import get_tp_group
    import vllm.v1.worker.gpu.block_table as bt_mod
    import vllm.v1.worker.gpu.model_runner as mr_mod
    import vllm.v1.worker.gpu.sample.gumbel as gumbel_mod
    import vllm.v1.worker.gpu.sample.states as states_mod
    import vllm.v1.worker.gpu.spec_decode.rejection_sampler as rs_mod
    import vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils as rsu_mod
    from vllm.logger import init_logger

    orig_rs = rsu_mod.rejection_sample
    orig_temp = gumbel_mod.apply_temperature
    orig_verify = rs_mod.RejectionSampler._verify
    scratch_i64 = torch.empty(64 * 128 + 16 * 256, dtype=torch.int64, device=device)
    scratch_f32 = torch.empty(64 * 128 * 6 + 16 * 260, dtype=torch.float32, device=device)
    logger = init_logger(__name__)

    def _fast_apply_temperature(
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
    ) -> None:
        if (
            logits.ndim == 2
            and 0 < logits.shape[0] <= 64
            and logits.stride(-1) == 1
            and logits.dtype in (torch.float32, torch.bfloat16)
            and expanded_idx_mapping.dtype in (torch.int32, torch.int64)
            and expanded_idx_mapping.is_contiguous()
            and temperature.dtype == torch.float32
            and temperature.is_contiguous()
        ):
            rs_ext.apply_temperature(
                logits,
                expanded_idx_mapping,
                temperature,
                torch.cuda.current_stream(logits.device).cuda_stream,
            )
            return
        orig_temp(logits, expanded_idx_mapping, temperature)

    def _fast_rejection_sample(
        target_logits: torch.Tensor,
        draft_logits_cache: Any,
        draft_sampled: torch.Tensor,
        cu_num_logits: torch.Tensor,
        pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        temperature: torch.Tensor,
        seed: torch.Tensor,
        num_speculative_steps: int,
        synthetic_conditional_rates: torch.Tensor | None = None,
        use_fp64: bool = False,
        use_block_verification: bool = False,
        contexts: torch.Tensor | None = None,
        watermarking: torch.Tensor | None = None,
        watermarking_skip_mask: torch.Tensor | None = None,
        watermark_key: int | None = None,
        fly_window_size: int = 0,
        fly_entropy_threshold: float = 0.3,
        fly_entropy_top_k: int = 3,
        skip_masked_vocab_blocks: bool = False,
        _scale_target_temp: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_reqs = cu_num_logits.shape[0] - 1
        num_logits, vocab_size = target_logits.shape
        draft_logits = None
        draft_row_map = None
        if draft_logits_cache is not None:
            draft_logits = draft_logits_cache.values
            draft_row_map = draft_logits_cache.row_mapping
            vocab_size = min(vocab_size, draft_logits.size(-1))
        if (
            synthetic_conditional_rates is None
            and not use_fp64
            and contexts is None
            and fly_window_size == 0
            and 0 < num_reqs <= 16
            and 0 < num_logits <= 64
            and 0 < vocab_size <= 262144
            and target_logits.ndim == 2
            and target_logits.stride(-1) == 1
            and target_logits.dtype in (torch.float32, torch.bfloat16)
            and (
                draft_logits is None
                or (
                    draft_logits.ndim == 3
                    and draft_logits.stride(-1) == 1
                    and draft_logits.dtype in (torch.float32, torch.bfloat16)
                )
            )
            and (
                draft_row_map is None
                or (draft_row_map.dtype in (torch.int32, torch.int64) and draft_row_map.is_contiguous())
            )
            and draft_sampled.dtype in (torch.int32, torch.int64)
            and draft_sampled.is_contiguous()
            and cu_num_logits.dtype == torch.int32
            and cu_num_logits.is_contiguous()
            and pos.dtype == torch.int64
            and pos.is_contiguous()
            and idx_mapping.dtype in (torch.int32, torch.int64)
            and idx_mapping.is_contiguous()
            and expanded_idx_mapping.dtype in (torch.int32, torch.int64)
            and expanded_idx_mapping.is_contiguous()
            and expanded_local_pos.dtype == torch.int32
            and expanded_local_pos.is_contiguous()
            and temperature.dtype == torch.float32
            and temperature.is_contiguous()
            and seed.dtype == torch.int64
            and seed.is_contiguous()
        ):
            logger.info_once(
                "DeepSeek-V4.1 Hopper: SM90a PDL block/strict rejection sampler V3 active (fused_temp=%s)",
                _scale_target_temp,
            )
            return rs_ext.rejection_sample(
                target_logits,
                draft_logits,
                draft_row_map,
                draft_sampled,
                cu_num_logits,
                pos,
                idx_mapping,
                expanded_idx_mapping,
                expanded_local_pos,
                temperature,
                seed,
                scratch_i64,
                scratch_f32,
                num_speculative_steps,
                vocab_size,
                use_block_verification,
                _scale_target_temp,
                torch.cuda.current_stream(target_logits.device).cuda_stream,
            )
        assert not _scale_target_temp, "fused temperature fallback guard"
        return orig_rs(
            target_logits,
            draft_logits_cache,
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            seed,
            num_speculative_steps,
            synthetic_conditional_rates=synthetic_conditional_rates,
            use_fp64=use_fp64,
            use_block_verification=use_block_verification,
            contexts=contexts,
            watermarking=watermarking,
            watermarking_skip_mask=watermarking_skip_mask,
            watermark_key=watermark_key,
            fly_window_size=fly_window_size,
            fly_entropy_threshold=fly_entropy_threshold,
            fly_entropy_top_k=fly_entropy_top_k,
            skip_masked_vocab_blocks=skip_masked_vocab_blocks,
        )

    def _fast_verify(
        self: Any,
        logits: torch.Tensor,
        draft_logits: Any,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sampler = self.sampler
        num_reqs = cu_num_logits.shape[0] - 1
        num_logits, vocab_size = logits.shape
        dl_vals = draft_logits.values if draft_logits is not None else None
        dl_rmap = draft_logits.row_mapping if draft_logits is not None else None
        if dl_vals is not None:
            vocab_size = min(vocab_size, dl_vals.size(-1))
        can_fuse_temp = (
            logits.dtype == torch.bfloat16
            and logits.ndim == 2
            and logits.stride(-1) == 1
            and 0 < num_reqs <= 16
            and 0 < num_logits <= 64
            and 0 < vocab_size <= 262144
            and self.synthetic_conditional_rates is None
            and not sampler.use_fp64_gumbel
            and self.fly_window_size == 0
            and self.watermark_key is None
            and not sampler.return_sampling_mask
            and not np.any(sampler.may_mask_logits[idx_mapping_np])
            and (
                sampler.logprobs_mode not in rs_mod.PROCESSED_LOGPROBS_MODES
                or sampler.get_logprobs_dims(idx_mapping_np) is None
            )
            and (
                dl_vals is None
                or (
                    dl_vals.ndim == 3
                    and dl_vals.stride(-1) == 1
                    and dl_vals.dtype in (torch.float32, torch.bfloat16)
                )
            )
            and (
                dl_rmap is None
                or (dl_rmap.dtype in (torch.int32, torch.int64) and dl_rmap.is_contiguous())
            )
            and draft_sampled.dtype in (torch.int32, torch.int64)
            and draft_sampled.is_contiguous()
            and cu_num_logits.dtype == torch.int32
            and cu_num_logits.is_contiguous()
            and pos.dtype == torch.int64
            and pos.is_contiguous()
            and idx_mapping.dtype in (torch.int32, torch.int64)
            and idx_mapping.is_contiguous()
            and expanded_idx_mapping.dtype in (torch.int32, torch.int64)
            and expanded_idx_mapping.is_contiguous()
            and expanded_local_pos.dtype == torch.int32
            and expanded_local_pos.is_contiguous()
            and sampler.sampling_states.temperature.gpu.dtype == torch.float32
            and sampler.sampling_states.temperature.gpu.is_contiguous()
            and sampler.sampling_states.seeds.gpu.dtype == torch.int64
            and sampler.sampling_states.seeds.gpu.is_contiguous()
        )
        if can_fuse_temp:
            sampled, num_sampled = _fast_rejection_sample(
                logits,
                draft_logits,
                draft_sampled,
                cu_num_logits,
                pos,
                idx_mapping,
                expanded_idx_mapping,
                expanded_local_pos,
                sampler.sampling_states.temperature.gpu,
                sampler.sampling_states.seeds.gpu,
                self.num_speculative_steps,
                self.synthetic_conditional_rates,
                use_fp64=False,
                use_block_verification=self.use_block_verification,
                _scale_target_temp=True,
            )
            if sampler.trace_replay_state is not None:
                sampler.trace_replay_state.apply_trace_to_verified(
                    sampled, num_sampled, draft_sampled, cu_num_logits, idx_mapping
                )
            return logits, sampled, num_sampled
        return orig_verify(
            self,
            logits,
            draft_logits,
            draft_sampled,
            pos,
            cu_num_logits,
            idx_mapping,
            idx_mapping_np,
            expanded_idx_mapping,
            expanded_local_pos,
            seq_lens_upper_bound_np,
        )

    rsu_mod.rejection_sample = _fast_rejection_sample
    rs_mod.rejection_sample = _fast_rejection_sample
    rs_mod.RejectionSampler._verify = _fast_verify
    gumbel_mod.apply_temperature = _fast_apply_temperature
    states_mod.apply_temperature = _fast_apply_temperature

    # Register SamplingStates.top_p.gpu for ShardedMarkov lossless draft calibration
    # before warmup & CUDA graph capture via GPUModelRunner.draft_context!
    if hasattr(mr_mod.GPUModelRunner, "draft_context"):
        from ..sampling.sharded_markov import register_top_p_for_temp

        orig_draft_context = mr_mod.GPUModelRunner.draft_context

        def _tracked_draft_context(self: Any):
            if getattr(self, "sampler", None) is not None:
                ss = self.sampler.sampling_states
                register_top_p_for_temp(ss.temperature.gpu, ss.top_p.gpu)
            return orig_draft_context(self)

        mr_mod.GPUModelRunner.draft_context = _tracked_draft_context

    if hasattr(rs_ext, "num_drafted_and_verified"):
        orig_get_ndv = mr_mod.GPUModelRunner._get_num_drafted_and_verified

        def _fast_get_num_drafted_and_verified(
            self: Any, input_batch: InputBatch
        ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            cached = getattr(self, "_hopper_cached_ndv", None)
            if cached is not None:
                self._hopper_cached_ndv = None
                if cached[0] is input_batch:
                    return cached[1], cached[2]
            if self.speculator is None or input_batch.num_draft_tokens_per_req is None:
                return None, None
            dt = self.req_states.draft_tokens
            idx = input_batch.idx_mapping
            cu = input_batch.cu_num_logits
            if (
                dt.dtype == torch.int64
                and dt.ndim == 2
                and dt.stride(-1) == 1
                and idx.dtype in (torch.int32, torch.int64)
                and idx.is_contiguous()
                and cu.dtype == torch.int32
                and cu.is_contiguous()
            ):
                logger.info_once(
                    "DeepSeek-V4.1 Hopper: fused 1-warp _get_num_drafted_and_verified active"
                )
                return rs_ext.num_drafted_and_verified(
                    dt,
                    idx,
                    cu,
                    int(self.model_state.num_new_sampled_tokens_per_step),
                    torch.cuda.current_stream(dt.device).cuda_stream,
                )
            return orig_get_ndv(self, input_batch)

        mr_mod.GPUModelRunner._get_num_drafted_and_verified = (
            _fast_get_num_drafted_and_verified
        )

    # Weapon 3a: Vocab-Sharded Rejection Sampling over NVLink symmetric memory
    # (skips Target LMHead AllGatherRows + 3/4 of RS HBM/compute, paired with
    # ShardedMarkov local_cache_only=True; safely gathers draft_logits on fallback!)
    # Weapon 3b: Persistent Cooperative RS V2 (1 launch replaces 8-9 kernels,
    # built-in exact distributed min_p/top_k/top_p with ZERO fallback!)
    from ...quantization import _load_hopper_ext

    rs_v3_ext = (
        None
        if (os.environ.get("HOPPER_NO_SHARDED_RS_V3") or os.environ.get("HOPPER_NO_SHARDED_RS_V2"))
        else _load_hopper_ext("hopper_sharded_rs_v3")
    )
    rs_v2_ext = (
        None
        if os.environ.get("HOPPER_NO_SHARDED_RS_V2")
        else _load_hopper_ext("hopper_sharded_rs_v2")
    )
    sharded_rs_ready = False
    sharded_rank = 0
    sharded_world = 1
    sharded_peers: torch.Tensor | None = None
    sharded_peers_v2: torch.Tensor | None = None
    sharded_peers_v3: torch.Tensor | None = None
    sharded_multicast_v3 = 0
    v2_scratch: torch.Tensor | None = None
    v3_control: torch.Tensor | None = None
    sharded_epoch = [0]
    sharded_epoch_v2 = [0]
    tp_group = None
    try:
        tp_group = get_tp_group()
        sharded_rank = tp_group.rank_in_group
        sharded_world = tp_group.world_size
    except Exception:
        tp_group = None

    if (
        tp_group is not None
        and sharded_world in (2, 4, 8)
        and hasattr(rs_ext, "sharded_rejection_sample")
        and not os.environ.get("HOPPER_NO_SHARDED_RS")
    ):
        cpu_group = tp_group.cpu_group
        v1_bytes = 262144
        v2_bytes = 524288 if rs_v2_ext is not None else 0
        v3_bytes = ((int(rs_v3_ext.mailbox_bytes()) + 255) // 256) * 256 if rs_v3_ext is not None else 0
        total_symm_bytes = v1_bytes + v2_bytes + v3_bytes
        symm_buf = None
        try:
            import torch.distributed._symmetric_memory as symm_mem

            symm_buf = symm_mem.empty(total_symm_bytes, dtype=torch.uint8, device=device)
        except Exception as err:
            logger.warning("Hopper Vocab-Sharded RS symm_mem alloc failed: %s", err)
        flag = torch.tensor([int(symm_buf is not None)], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
        if bool(flag.item()):
            assert symm_buf is not None
            import torch.distributed._symmetric_memory as symm_mem

            symm_handle = symm_mem.rendezvous(symm_buf, cpu_group.group_name)
            base_ptrs = [
                symm_handle.get_buffer(p, (total_symm_bytes,), torch.uint8, 0).data_ptr()
                for p in range(sharded_world)
            ]
            symm_buf.zero_()
            torch.cuda.synchronize(device)
            dist.barrier(group=cpu_group)
            _SHARDED_RS_KEEPALIVE.append((symm_buf, symm_handle))
            sharded_peers = torch.tensor(base_ptrs, dtype=torch.int64, device=device)
            if rs_v2_ext is not None:
                sharded_peers_v2 = torch.tensor(
                    [p + v1_bytes for p in base_ptrs], dtype=torch.int64, device=device
                )
                v2_scratch = torch.empty(
                    int(rs_v2_ext.scratch_bytes()), dtype=torch.uint8, device=device
                )
            if rs_v3_ext is not None:
                v3_off = v1_bytes + v2_bytes
                sharded_peers_v3 = torch.tensor(
                    [p + v3_off for p in base_ptrs], dtype=torch.int64, device=device
                )
                mc_raw = int(getattr(symm_handle, "multicast_ptr", 0) or 0)
                sharded_multicast_v3 = (mc_raw + v3_off) if mc_raw != 0 else 0
                v3_control = torch.zeros(
                    int(rs_v3_ext.control_bytes()), dtype=torch.uint8, device=device
                )
            sharded_rs_ready = True
            logger.info(
                "DeepSeek-V4.1 Hopper: Vocab-Sharded RS NVLink mailbox ready "
                "(rank=%d/%d, v2=%s, v3=%s, v3_multicast=%s)",
                sharded_rank,
                sharded_world,
                rs_v2_ext is not None,
                rs_v3_ext is not None,
                sharded_multicast_v3 != 0,
            )

    if tp_group is not None and sharded_world > 1:
        orig_sample = mr_mod.GPUModelRunner.sample

        def _fast_sample(
            self: Any,
            hidden_states: torch.Tensor,
            input_batch: InputBatch,
            grammar_output: Any,
        ) -> tuple[Any, torch.Tensor, torch.Tensor]:
            can_sharded_v1 = False
            can_sharded_v2 = False
            do_min_p = False
            do_top_k = False
            do_top_p = False
            lm = None
            vocab_size = 0
            vocab_local = 0
            dl_vals = None
            dl_rmap = None
            if (
                sharded_rs_ready
                and self.batch_sharder is None
                and self.masked_token_ids is None
                and grammar_output is None
                and input_batch.num_reqs > 0
                and input_batch.num_draft_tokens > 0
                and self.rejection_sampler is not None
                and self.speculator is not None
            ):
                rs = self.rejection_sampler
                sampler = rs.sampler
                ss = sampler.sampling_states
                idx_np = input_batch.idx_mapping_np
                lm = (
                    self.model.get_language_model()
                    if hasattr(self.model, "get_language_model")
                    else self.model
                )
                lm_head = getattr(lm, "lm_head", None)
                vocab_size = int(self.vocab_size)
                vocab_local = vocab_size // sharded_world
                num_reqs = int(input_batch.num_reqs)
                num_logits = int(input_batch.logits_indices.shape[0])
                dl_cache = self.speculator.draft_logits
                dl_vals = dl_cache.values if dl_cache is not None else None
                dl_rmap = dl_cache.row_mapping if dl_cache is not None else None

                base_ok = (
                    hasattr(lm, "compute_logits_local")
                    and vocab_size % sharded_world == 0
                    and 0 < vocab_size <= 262144
                    and (
                        lm_head is None
                        or getattr(lm_head, "num_embeddings_per_partition", vocab_local)
                        == vocab_local
                    )
                    and rs.num_speculative_steps <= 16
                    and rs.synthetic_conditional_rates is None
                    and not sampler.compute_nans
                    and not sampler.use_fp64_gumbel
                    and rs.fly_window_size == 0
                    and rs.watermark_key is None
                    and not sampler.return_sampling_mask
                    and sampler.get_logprobs_dims(idx_np) is None
                    and (
                        dl_vals is None
                        or (
                            dl_vals.ndim == 3
                            and dl_vals.stride(-1) == 1
                            and dl_vals.dtype in (torch.float32, torch.bfloat16)
                            and dl_vals.size(-1) >= vocab_size
                        )
                    )
                    and (
                        dl_rmap is None
                        or (
                            dl_rmap.dtype in (torch.int32, torch.int64)
                            and dl_rmap.is_contiguous()
                        )
                    )
                    and input_batch.cu_num_logits.dtype == torch.int32
                    and input_batch.cu_num_logits.is_contiguous()
                    and input_batch.idx_mapping.dtype in (torch.int32, torch.int64)
                    and input_batch.idx_mapping.is_contiguous()
                    and input_batch.expanded_idx_mapping.dtype
                    in (torch.int32, torch.int64)
                    and input_batch.expanded_idx_mapping.is_contiguous()
                    and input_batch.expanded_local_pos.dtype == torch.int32
                    and input_batch.expanded_local_pos.is_contiguous()
                    and ss.temperature.gpu.dtype == torch.float32
                    and ss.temperature.gpu.is_contiguous()
                    and ss.seeds.gpu.dtype == torch.int64
                    and ss.seeds.gpu.is_contiguous()
                )

                if base_ok:
                    # Check V2 Persistent Cooperative RS (supports min_p/top_k/top_p natively!)
                    if (
                        rs_v2_ext is not None
                        and sharded_peers_v2 is not None
                        and v2_scratch is not None
                        and 0 < num_reqs <= 8
                        and 0 < num_logits <= 16
                        and vocab_local <= 32768
                        and sampler.trace_replay_state is None
                        and (dl_vals is None or dl_vals.dtype == torch.bfloat16)
                        and input_batch.input_ids.dtype == torch.int32
                        and input_batch.input_ids.is_contiguous()
                        and input_batch.positions.dtype == torch.int64
                        and input_batch.positions.is_contiguous()
                        and input_batch.logits_indices.dtype in (torch.int32, torch.int64)
                        and input_batch.logits_indices.is_contiguous()
                        and sampler.req_states.prefill_len.gpu.dtype == torch.int32
                        and sampler.req_states.prefill_len.gpu.is_contiguous()
                        and input_batch.seq_lens.dtype == torch.int32
                        and input_batch.seq_lens.is_contiguous()
                    ):
                        no_other_procs = (
                            len(sampler.logits_processors) == 3
                            and not np.any(
                                sampler.logits_processors[0].use_logit_bias[idx_np]
                            )
                            and not np.any(
                                sampler.logits_processors[1].use_penalty[idx_np]
                            )
                            and int(
                                sampler.logits_processors[2].num_bad_words.np[idx_np].max()
                            )
                            == 0
                            and not (
                                sampler.thinking_budget_state.enabled
                                and np.any(
                                    sampler.thinking_budget_state.use_thinking_budget[idx_np]
                                )
                            )
                        )
                        if no_other_procs:
                            temps_np = ss.temperature.np[idx_np]
                            non_greedy = temps_np != 0.0
                            do_min_p = bool(
                                np.any(non_greedy & (ss.min_p.np[idx_np] > 0.0))
                            )
                            do_top_k = bool(
                                np.any(non_greedy & (ss.top_k.np[idx_np] < vocab_size))
                            )
                            do_top_p = bool(
                                np.any(non_greedy & (ss.top_p.np[idx_np] < 1.0))
                            )
                            can_sharded_v2 = True

                    if (
                        not can_sharded_v2
                        and 0 < num_reqs <= 16
                        and 0 < num_logits <= 64
                        and not np.any(sampler.may_mask_logits[idx_np])
                    ):
                        can_sharded_v1 = True

            if can_sharded_v2:
                assert (
                    lm is not None
                    and rs_v2_ext is not None
                    and sharded_peers_v2 is not None
                    and v2_scratch is not None
                )
                rs = self.rejection_sampler
                sampler = rs.sampler
                ss = sampler.sampling_states
                # Fused gather + 12-bit bit-exact lm_head GEMV when supported (eliminates standalone gather!)
                try:
                    local_logits = lm.compute_logits_local(
                        hidden_states, row_indices=input_batch.logits_indices
                    )
                except TypeError:
                    sample_hidden_states = hidden_states[input_batch.logits_indices]
                    local_logits = lm.compute_logits_local(sample_hidden_states)
                vocab_offset = sharded_rank * vocab_local
                if (
                    rs_v3_ext is not None
                    and sharded_peers_v3 is not None
                    and v3_control is not None
                    and rs.num_speculative_steps <= 15
                ):
                    dt_prev = None
                    nd_out = None
                    nv_out = None
                    if (
                        not os.environ.get("HOPPER_NO_VERIFY_SEAM")
                        and int(self.model_state.num_new_sampled_tokens_per_step) == 1
                        and input_batch.num_draft_tokens_per_req is not None
                        and self.req_states.draft_tokens.dtype == torch.int64
                        and self.req_states.draft_tokens.ndim == 2
                        and self.req_states.draft_tokens.stride(-1) == 1
                    ):
                        dt_prev = self.req_states.draft_tokens
                        nd_out = torch.empty(
                            (num_reqs,), dtype=torch.int64, device=local_logits.device
                        )
                        nv_out = torch.empty(
                            (num_reqs,), dtype=torch.int64, device=local_logits.device
                        )
                    logger.info_once(
                        "DeepSeek-V4.1 Hopper: Zero-grid.sync() Persistent Vocab-Sharded RS V3 active "
                        "(NVSwitch multicast=%s, vocab_local=%d, world=%d, inline_ndv=%s)",
                        sharded_multicast_v3 != 0,
                        vocab_local,
                        sharded_world,
                        dt_prev is not None,
                    )
                    sampled, num_sampled, num_rejected = rs_v3_ext.sharded_rs_v3(
                        local_logits,
                        dl_vals,
                        dl_rmap,
                        input_batch.input_ids,
                        input_batch.positions,
                        input_batch.logits_indices,
                        sampler.req_states.prefill_len.gpu,
                        input_batch.seq_lens,
                        None,
                        None,
                        input_batch.cu_num_logits,
                        input_batch.idx_mapping,
                        input_batch.expanded_idx_mapping,
                        input_batch.expanded_local_pos,
                        ss.temperature.gpu,
                        ss.seeds.gpu,
                        ss.min_p.gpu if do_min_p else None,
                        ss.top_k.gpu if do_top_k else None,
                        ss.top_p.gpu if do_top_p else None,
                        dt_prev,
                        nd_out,
                        nv_out,
                        v3_control,
                        sharded_peers_v3,
                        sharded_multicast_v3,
                        sharded_rank,
                        sharded_world,
                        rs.num_speculative_steps,
                        vocab_local,
                        vocab_offset,
                        vocab_size,
                        rs.use_block_verification,
                        True,
                        do_min_p,
                        do_top_k,
                        do_top_p,
                        -1,
                        torch.cuda.current_stream(local_logits.device).cuda_stream,
                    )
                    if nd_out is not None and nv_out is not None:
                        self._hopper_cached_ndv = (input_batch, nd_out, nv_out)
                else:
                    ep = sharded_epoch_v2[0]
                    sharded_epoch_v2[0] = (ep + 1) & 0x7FFFFFFF
                    logger.info_once(
                        "DeepSeek-V4.1 Hopper: Persistent Cooperative Vocab-Sharded RS V2 active "
                        "(1-kernel, vocab_local=%d, world=%d, native min_p/top_k/top_p)",
                        vocab_local,
                        sharded_world,
                    )
                    sampled, num_sampled, num_rejected = rs_v2_ext.sharded_rs_v2(
                        local_logits,
                        dl_vals,
                        dl_rmap,
                        input_batch.input_ids,
                        input_batch.positions,
                        input_batch.logits_indices,
                        sampler.req_states.prefill_len.gpu,
                        input_batch.seq_lens,
                        None,
                        None,
                        input_batch.cu_num_logits,
                        input_batch.idx_mapping,
                        input_batch.expanded_idx_mapping,
                        input_batch.expanded_local_pos,
                        ss.temperature.gpu,
                        ss.seeds.gpu,
                        ss.min_p.gpu if do_min_p else None,
                        ss.top_k.gpu if do_top_k else None,
                        ss.top_p.gpu if do_top_p else None,
                        v2_scratch,
                        sharded_peers_v2,
                        sharded_rank,
                        sharded_world,
                        rs.num_speculative_steps,
                        vocab_local,
                        vocab_offset,
                        vocab_size,
                        rs.use_block_verification,
                        True,
                        do_min_p,
                        do_top_k,
                        do_top_p,
                        ep,
                        torch.cuda.current_stream(local_logits.device).cuda_stream,
                    )
                sampler_output = rs_mod.SamplerOutput(
                    sampled_token_ids=sampled,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                    sampling_mask_tensors=None,
                )
                return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

            if can_sharded_v1:
                assert lm is not None and sharded_peers is not None
                rs = self.rejection_sampler
                sampler = rs.sampler
                sample_hidden_states = hidden_states[input_batch.logits_indices]
                local_logits = lm.compute_logits_local(sample_hidden_states)
                draft_sampled, pos = rs_mod.gather_draft_sampled(
                    input_batch.input_ids,
                    input_batch.positions,
                    input_batch.logits_indices,
                    input_batch.expanded_idx_mapping,
                    input_batch.expanded_local_pos,
                    sampler.req_states.prefill_len.gpu,
                )
                ep = sharded_epoch[0]
                sharded_epoch[0] = (ep + 1) & 0x7FFFFFFF
                vocab_offset = sharded_rank * vocab_local
                logger.info_once(
                    "DeepSeek-V4.1 Hopper: Vocab-Sharded RS V1 active (skip_gather=True, vocab_local=%d, world=%d)",
                    vocab_local,
                    sharded_world,
                )
                sampled, num_sampled = rs_ext.sharded_rejection_sample(
                    local_logits,
                    dl_vals,
                    dl_rmap,
                    draft_sampled,
                    input_batch.cu_num_logits,
                    pos,
                    input_batch.idx_mapping,
                    input_batch.expanded_idx_mapping,
                    input_batch.expanded_local_pos,
                    sampler.sampling_states.temperature.gpu,
                    sampler.sampling_states.seeds.gpu,
                    scratch_i64,
                    scratch_f32,
                    sharded_peers,
                    sharded_rank,
                    sharded_world,
                    rs.num_speculative_steps,
                    vocab_local,
                    vocab_offset,
                    rs.use_block_verification,
                    True,
                    ep,
                    torch.cuda.current_stream(local_logits.device).cuda_stream,
                )
                if sampler.trace_replay_state is not None:
                    sampler.trace_replay_state.apply_trace_to_verified(
                        sampled,
                        num_sampled,
                        draft_sampled,
                        input_batch.cu_num_logits,
                        input_batch.idx_mapping,
                    )
                num_sampled, num_rejected = rs_mod.get_num_sampled_and_rejected(
                    num_sampled,
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    sampler.req_states.prefill_len.gpu,
                )
                sampler_output = rs_mod.SamplerOutput(
                    sampled_token_ids=sampled,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                    sampling_mask_tensors=None,
                )
                return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

            # Fallback path: if ShardedMarkov ran with local_cache_only=True,
            # materialize full-vocab draft_logits for active rows before stock RS.
            if (
                input_batch.num_reqs > 0
                and input_batch.num_draft_tokens > 0
                and self.speculator is not None
                and self.speculator.draft_logits is not None
                and self.speculator.draft_logits.values is not None
            ):
                seq_hook = getattr(
                    getattr(self.speculator, "model", None), "sample_sequential", None
                )
                sharded_obj = getattr(seq_hook, "sharded", None)
                if getattr(sharded_obj, "local_cache_only", False):
                    dl_cache = self.speculator.draft_logits
                    dl_v = dl_cache.values
                    dl_rm = dl_cache.row_mapping
                    v_loc = sharded_obj.vocab_local
                    v_off = sharded_obj.vocab_offset
                    v_full = sharded_obj.vocab_size
                    rows_idx = (
                        input_batch.idx_mapping
                        if dl_rm is None
                        else dl_rm[input_batch.idx_mapping]
                    )
                    local_slice = dl_v[rows_idx, :, v_off : v_off + v_loc].contiguous()
                    full_slice = tp_group.all_gather(local_slice, dim=-1)
                    dl_v[rows_idx, :, :v_full] = full_slice

            return orig_sample(self, hidden_states, input_batch, grammar_output)

        mr_mod.GPUModelRunner.sample = _fast_sample

    # Weapon 3b: Fused SM90a PDL post-Markov eager prep
    # (1) prepare_decode_batch_meta_inplace: fuses expand_idx_mapping +
    #     prepare_pos_seq_lens + combine_sampled_and_draft_tokens into 1 kernel
    # (2) gather_bt_and_slots: fuses gather_block_tables + compute_slot_mappings
    #     into 1 kernel with PDL overlap against (1)!
    if (
        not os.environ.get("HOPPER_NO_PREP")
        and hasattr(rs_ext, "prepare_decode_batch_meta_inplace")
        and hasattr(rs_ext, "gather_bt_and_slots")
    ):
        orig_prepare_inputs = mr_mod.GPUModelRunner.prepare_inputs
        orig_expand = mr_mod.expand_idx_mapping
        orig_pos_seq = mr_mod.prepare_pos_seq_lens
        orig_combine = mr_mod.combine_sampled_and_draft_tokens
        orig_prepare_attn = mr_mod.GPUModelRunner.prepare_attn

        seam_ext = (
            None
            if os.environ.get("HOPPER_NO_VERIFY_SEAM")
            else _load_hopper_ext("hopper_verify_seam_v1")
        )

        # Defer _post_update_kernel into DSparkSpeculator.propose's
        # seam_ext.post_update_and_dflash_prep_3grp(do_post_update=True) when safe!
        if seam_ext is not None and hasattr(seam_ext, "post_update_and_dflash_prep_3grp"):
            orig_sample_tokens = mr_mod.GPUModelRunner.sample_tokens
            orig_postprocess_sampled = mr_mod.GPUModelRunner.postprocess_sampled

            def _fast_postprocess_sampled(
                self: Any,
                idx_mapping: torch.Tensor,
                sampled_tokens: torch.Tensor,
                num_sampled: torch.Tensor,
                num_rejected: torch.Tensor,
                query_start_loc: torch.Tensor | None = None,
                draft_tokens: torch.Tensor | None = None,
            ) -> None:
                if (
                    getattr(self, "_hopper_allow_defer_pu", False)
                    and draft_tokens is None
                    and query_start_loc is not None
                    and self.is_last_pp_rank
                    and self.speculator is not None
                    and hasattr(self.speculator, "_hopper_pending_post_update")
                    and sampled_tokens.dtype == torch.int64
                    and sampled_tokens.ndim == 2
                    and sampled_tokens.stride(-1) == 1
                ):
                    output_bin_counts = self.sampler.penalties_state.output_bin_counts
                    self.speculator._hopper_pending_post_update = (
                        idx_mapping,
                        self.req_states.num_computed_tokens.gpu,
                        self.req_states.last_sampled_tokens,
                        output_bin_counts,
                        sampled_tokens,
                        num_sampled,
                        num_rejected,
                        query_start_loc,
                        self.req_states.all_token_ids.gpu,
                        self.req_states.total_len.gpu,
                    )
                    return
                orig_postprocess_sampled(
                    self,
                    idx_mapping,
                    sampled_tokens,
                    num_sampled,
                    num_rejected,
                    query_start_loc,
                    draft_tokens,
                )

            def _fast_sample_tokens(self: Any, grammar_output: Any) -> Any:
                can_defer = (
                    not os.environ.get("HOPPER_NO_VERIFY_SEAM")
                    and self.is_last_pp_rank
                    and self.speculator is not None
                    and hasattr(self.speculator, "_hopper_pending_post_update")
                    and self.pcp_manager is None
                )
                self._hopper_allow_defer_pu = can_defer
                try:
                    return orig_sample_tokens(self, grammar_output)
                finally:
                    self._hopper_allow_defer_pu = False
                    if self.speculator is not None:
                        pu = getattr(self.speculator, "_hopper_pending_post_update", None)
                        if pu is not None:
                            self.speculator._hopper_pending_post_update = None
                            from vllm.v1.worker.gpu.input_batch import (
                                post_update as _vllm_post_update,
                            )

                            _vllm_post_update(*pu)

            mr_mod.GPUModelRunner.postprocess_sampled = _fast_postprocess_sampled
            mr_mod.GPUModelRunner.sample_tokens = _fast_sample_tokens

        prep_state: dict[str, Any] = {
            "active": False,
            "runner": None,
            "expand": None,
            "pos_seq": None,
            "deferred": None,
        }
        h2d_cpu = torch.empty((4, 128), dtype=torch.int64, pin_memory=True)
        h2d_gpu = torch.empty((4, 128), dtype=torch.int64, device=device)
        h2d_slot = [0]

        def _fast_expand_idx_mapping(
            idx_mapping: torch.Tensor,
            total_num_logits: int,
            cu_num_logits: torch.Tensor,
            max_expand_len: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if prep_state["active"]:
                eidx = idx_mapping.new_empty(total_num_logits)
                elpos = torch.empty(
                    total_num_logits, dtype=torch.int32, device=idx_mapping.device
                )
                prep_state["expand"] = (
                    idx_mapping,
                    total_num_logits,
                    cu_num_logits,
                    max_expand_len,
                    eidx,
                    elpos,
                )
                return eidx, elpos
            return orig_expand(idx_mapping, total_num_logits, cu_num_logits, max_expand_len)

        def _fast_prepare_pos_seq_lens(
            idx_mapping: torch.Tensor,
            query_start_loc: torch.Tensor,
            num_computed_tokens: torch.Tensor,
            positions: torch.Tensor,
            seq_lens: torch.Tensor,
        ) -> None:
            if prep_state["active"]:
                prep_state["pos_seq"] = (
                    idx_mapping,
                    query_start_loc,
                    num_computed_tokens,
                    positions,
                    seq_lens,
                )
                return
            orig_pos_seq(idx_mapping, query_start_loc, num_computed_tokens, positions, seq_lens)

        def _fast_combine_sampled_and_draft_tokens(
            input_ids: torch.Tensor,
            idx_mapping: torch.Tensor,
            last_sampled_tokens: torch.Tensor,
            query_start_loc: torch.Tensor,
            seq_lens: torch.Tensor,
            prefill_len: torch.Tensor,
            draft_tokens: torch.Tensor,
            cu_num_logits: torch.Tensor,
            total_num_logits: int,
            num_new_sampled_tokens: int = 1,
        ) -> torch.Tensor:
            if prep_state["active"] and prep_state["pos_seq"] is not None:
                ps_idx, ps_qsl, num_comp, positions, seq_lens_full = prep_state["pos_seq"]
                exp_info = prep_state["expand"]
                prep_state["pos_seq"] = None
                prep_state["expand"] = None

                eidx_out = None
                elpos_out = None
                exp_ok = True
                if exp_info is not None:
                    e_idx, e_tot, e_cu, _, eidx_out, elpos_out = exp_info
                    exp_ok = (
                        e_idx is idx_mapping
                        and e_tot == total_num_logits
                        and e_cu is cu_num_logits
                    )

                if (
                    exp_ok
                    and ps_idx is idx_mapping
                    and ps_qsl is query_start_loc
                    and input_ids.dtype == torch.int32
                    and input_ids.is_contiguous()
                    and positions.dtype == torch.int64
                    and positions.is_contiguous()
                    and seq_lens_full.dtype == torch.int32
                    and seq_lens_full.is_contiguous()
                    and idx_mapping.dtype in (torch.int32, torch.int64)
                    and idx_mapping.is_contiguous()
                    and query_start_loc.dtype == torch.int32
                    and query_start_loc.is_contiguous()
                    and cu_num_logits.dtype == torch.int32
                    and cu_num_logits.is_contiguous()
                    and num_comp.dtype == torch.int32
                    and num_comp.is_contiguous()
                    and prefill_len.dtype == torch.int32
                    and prefill_len.is_contiguous()
                    and last_sampled_tokens.dtype in (torch.int32, torch.int64)
                    and last_sampled_tokens.is_contiguous()
                    and draft_tokens.dtype in (torch.int32, torch.int64)
                    and draft_tokens.stride(-1) == 1
                ):
                    runner = prep_state["runner"]
                    if (
                        seam_ext is not None
                        and hasattr(seam_ext, "prepare_target_step_fused")
                        and runner is not None
                        and runner.pcp_manager is None
                        and runner.fast_prefill is None
                        and runner.block_tables.num_kv_cache_groups > 0
                        and runner.block_tables.cp_size == 1
                        and draft_tokens.dtype == torch.int64
                    ):
                        prep_state["deferred"] = (
                            input_ids,
                            positions,
                            seq_lens_full,
                            idx_mapping,
                            query_start_loc,
                            cu_num_logits,
                            num_comp,
                            prefill_len,
                            last_sampled_tokens,
                            draft_tokens,
                            eidx_out,
                            elpos_out,
                            int(total_num_logits),
                            int(num_new_sampled_tokens),
                            None,  # qsl_dst (already in place)
                            None,  # is_padding (already filled)
                        )
                        return torch.empty(
                            (total_num_logits,),
                            dtype=torch.int64,
                            device=input_ids.device,
                        )
                    logger.info_once(
                        "DeepSeek-V4.1 Hopper: fused PDL prepare_decode_batch_meta active"
                    )
                    return rs_ext.prepare_decode_batch_meta_inplace(
                        input_ids,
                        positions,
                        seq_lens_full,
                        idx_mapping,
                        query_start_loc,
                        cu_num_logits,
                        num_comp,
                        prefill_len,
                        last_sampled_tokens,
                        draft_tokens,
                        eidx_out,
                        elpos_out,
                        int(total_num_logits),
                        int(num_new_sampled_tokens),
                        torch.cuda.current_stream(input_ids.device).cuda_stream,
                    )
                # Fallback: materialize stashed ops before orig_combine
                if exp_info is not None:
                    e_idx, e_tot, e_cu, e_max, e_out, el_out = exp_info
                    r_e, r_el = orig_expand(e_idx, e_tot, e_cu, e_max)
                    e_out.copy_(r_e)
                    el_out.copy_(r_el)
                orig_pos_seq(ps_idx, ps_qsl, num_comp, positions, seq_lens_full)
            return orig_combine(
                input_ids,
                idx_mapping,
                last_sampled_tokens,
                query_start_loc,
                seq_lens,
                prefill_len,
                draft_tokens,
                cu_num_logits,
                total_num_logits,
                num_new_sampled_tokens,
            )

        def _fast_prepare_inputs(self: Any, *args: Any, **kwargs: Any) -> InputBatch:
            prep_state["deferred"] = None
            if (
                seam_ext is not None
                and hasattr(seam_ext, "prepare_target_step_fused")
                and len(args) == 4
                and not kwargs
            ):
                scheduler_output, batch_req_state, batch_desc, _ = args
                num_reqs = len(batch_req_state.req_ids)
                draft_tokens_sched = scheduler_output.scheduled_spec_decode_tokens
                if (
                    not batch_req_state.has_prefill
                    and self.pcp_manager is None
                    and self.adaptive_verification is None
                    and self.fast_prefill is None
                    and self.model_config.rswa_window is None
                    and self.block_tables.num_kv_cache_groups > 0
                    and self.block_tables.cp_size == 1
                    and self.model_state.num_new_sampled_tokens_per_step == 1
                    and draft_tokens_sched
                    and 0 < num_reqs <= 16
                    and self.req_states.draft_tokens.dtype == torch.int64
                    and self.req_states.draft_tokens.stride(-1) == 1
                    and self.input_buffers.input_ids.dtype == torch.int32
                    and self.input_buffers.positions.dtype == torch.int64
                    and self.input_buffers.seq_lens.dtype == torch.int32
                    and self.input_buffers.query_start_loc.dtype == torch.int32
                    and self.req_states.num_computed_tokens.gpu.dtype == torch.int32
                    and self.req_states.prefill_len.gpu.dtype == torch.int32
                    and self.req_states.last_sampled_tokens.dtype
                    in (torch.int32, torch.int64)
                ):
                    import vllm.envs as _envs

                    num_tokens = batch_req_state.num_tokens
                    num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
                    req_ids = batch_req_state.req_ids
                    num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
                    idx_mapping_np = batch_req_state.idx_mapping_np
                    num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
                    if num_draft_tokens_per_req is None:
                        num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
                    total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
                    total_num_logits = num_reqs + total_num_draft_tokens
                    num_logits_np = num_draft_tokens_per_req + 1
                    cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
                    cu_num_logits_np[0] = 0
                    np.cumsum(num_logits_np, out=cu_num_logits_np[1:])

                    num_reqs_padded = batch_desc.num_reqs or num_reqs
                    query_start_loc_np = np.empty(
                        self.max_num_reqs + 1, dtype=np.int32
                    )
                    query_start_loc_np[0] = 0
                    np.cumsum(
                        num_scheduled_tokens_np,
                        out=query_start_loc_np[1 : num_reqs + 1],
                    )
                    query_start_loc_np[num_reqs + 1 :] = num_tokens

                    # Pack idx_mapping (i64) + cu_num_logits (i32) + query_start_loc (i32)
                    # into ONE single 4-ring pinned H2D DMA (replaces 3x async_tensor_h2d + fill_)!
                    slot = h2d_slot[0] & 3
                    h2d_slot[0] += 1
                    cpu_row = h2d_cpu[slot]
                    gpu_row = h2d_gpu[slot]
                    cpu_row[:num_reqs].numpy()[:] = idx_mapping_np
                    off_cu = 2 * num_reqs
                    off_qsl = off_cu + num_reqs + 1
                    cpu_i32 = cpu_row.view(torch.int32).numpy()
                    cpu_i32[off_cu:off_qsl] = cu_num_logits_np
                    cpu_i32[off_qsl : off_qsl + num_reqs + 1] = query_start_loc_np[
                        : num_reqs + 1
                    ]
                    n_i64 = (off_qsl + num_reqs + 2) // 2
                    gpu_row[:n_i64].copy_(cpu_row[:n_i64], non_blocking=True)

                    idx_mapping = gpu_row[:num_reqs]
                    gpu_i32 = gpu_row.view(torch.int32)
                    cu_num_logits = gpu_i32[off_cu:off_qsl]
                    qsl_src = gpu_i32[off_qsl : off_qsl + num_reqs + 1]

                    eidx = torch.empty(
                        total_num_logits, dtype=torch.int64, device=self.device
                    )
                    elpos = torch.empty(
                        total_num_logits, dtype=torch.int32, device=self.device
                    )
                    logits_placeholder = torch.empty(
                        total_num_logits, dtype=torch.int64, device=self.device
                    )
                    is_padding = self.input_buffers.is_padding[
                        :num_tokens_after_padding
                    ]
                    prep_state["deferred"] = (
                        self.input_buffers.input_ids,
                        self.input_buffers.positions,
                        self.input_buffers.seq_lens,
                        idx_mapping,
                        qsl_src,
                        cu_num_logits,
                        self.req_states.num_computed_tokens.gpu,
                        self.req_states.prefill_len.gpu,
                        self.req_states.last_sampled_tokens,
                        self.req_states.draft_tokens,
                        eidx,
                        elpos,
                        int(total_num_logits),
                        1,
                        self.input_buffers.query_start_loc,
                        is_padding if _envs.VLLM_MOE_SKIP_PADDING else None,
                    )
                    num_computed_tokens_np = self.req_states.num_computed_tokens_np[
                        idx_mapping_np
                    ]
                    seq_lens_cpu_upper_bound_np = np.zeros(
                        num_reqs_padded, dtype=np.int32
                    )
                    np.add(
                        num_computed_tokens_np,
                        num_scheduled_tokens_np,
                        out=seq_lens_cpu_upper_bound_np[:num_reqs],
                    )
                    seq_lens_cpu_upper_bound = torch.from_numpy(
                        seq_lens_cpu_upper_bound_np
                    )
                    logger.info_once(
                        "DeepSeek-V4.1 Hopper: 1-H2D packed decode prepare_inputs active"
                    )
                    return InputBatch(
                        req_ids=req_ids,
                        num_reqs=num_reqs,
                        num_reqs_after_padding=num_reqs_padded,
                        idx_mapping=idx_mapping,
                        idx_mapping_np=idx_mapping_np,
                        expanded_idx_mapping=eidx,
                        expanded_local_pos=elpos,
                        num_scheduled_tokens=num_scheduled_tokens_np,
                        num_tokens=num_tokens,
                        num_tokens_after_padding=num_tokens_after_padding,
                        num_draft_tokens=total_num_draft_tokens,
                        num_draft_tokens_per_req=num_draft_tokens_per_req,
                        num_admitted_draft_tokens=None,
                        query_start_loc=self.input_buffers.query_start_loc,
                        query_start_loc_np=query_start_loc_np,
                        seq_lens=self.input_buffers.seq_lens[:num_reqs_padded],
                        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                        dcp_local_seq_lens=None,
                        num_computed_tokens_np=num_computed_tokens_np,
                        prefill_len_np=batch_req_state.prefill_len_np,
                        num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
                        is_prefilling_np=batch_req_state.is_prefilling_np,
                        has_prefill=False,
                        prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
                        decode_graph_eligible=batch_req_state.decode_graph_eligible,
                        max_seq_len_np=batch_req_state.max_seq_len_np,
                        input_ids=self.input_buffers.input_ids[
                            :num_tokens_after_padding
                        ],
                        positions=self.input_buffers.positions[
                            :num_tokens_after_padding
                        ],
                        is_padding=is_padding,
                        logits_indices=logits_placeholder,
                        cu_num_logits=cu_num_logits,
                        cu_num_logits_np=cu_num_logits_np,
                        has_structured_output_reqs=scheduler_output.has_structured_output_requests,
                        prompt_lens=None,
                        fast_prefill=None,
                        max_query_len=None,
                    )

            prep_state["active"] = True
            prep_state["runner"] = self
            prep_state["expand"] = None
            prep_state["pos_seq"] = None
            prep_state["deferred"] = None
            try:
                return orig_prepare_inputs(self, *args, **kwargs)
            except Exception:
                prep_state["deferred"] = None
                raise
            finally:
                prep_state["active"] = False
                prep_state["runner"] = None
                prep_state["expand"] = None
                prep_state["pos_seq"] = None

        def _fast_prepare_attn(
            self: Any, input_batch: InputBatch
        ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
            deferred = prep_state["deferred"]
            prep_state["deferred"] = None
            if self.pcp_manager is not None:
                if deferred is not None:
                    (
                        d_ids, d_pos, d_seql, d_idx, d_qsl, d_cu, d_nc,
                        d_pfl, d_ls, d_dt, d_eo, d_elo, d_tot, d_nns,
                        d_qsl_dst, d_ispad,
                    ) = deferred
                    if d_qsl_dst is not None:
                        d_qsl_dst[: d_qsl.shape[0]].copy_(d_qsl)
                        d_qsl_dst[d_qsl.shape[0] :].fill_(int(input_batch.num_tokens))
                        d_qsl = d_qsl_dst
                    if d_ispad is not None:
                        d_ispad[: int(input_batch.num_tokens)].fill_(False)
                        d_ispad[int(input_batch.num_tokens) :].fill_(True)
                    input_batch.logits_indices = rs_ext.prepare_decode_batch_meta_inplace(
                        d_ids, d_pos, d_seql, d_idx, d_qsl, d_cu, d_nc,
                        d_pfl, d_ls, d_dt, d_eo, d_elo, d_tot, d_nns,
                        torch.cuda.current_stream(d_ids.device).cuda_stream,
                    )
                return orig_prepare_attn(self, input_batch)
            bt = self.block_tables
            if (
                bt.num_kv_cache_groups > 0
                and bt.cp_size == 1
                and input_batch.idx_mapping.dtype in (torch.int32, torch.int64)
                and input_batch.idx_mapping.is_contiguous()
                and input_batch.query_start_loc.dtype == torch.int32
                and input_batch.query_start_loc.is_contiguous()
                and input_batch.positions.dtype == torch.int64
                and input_batch.positions.is_contiguous()
            ):
                num_reqs = int(input_batch.idx_mapping.shape[0])
                num_reqs_padded = int(input_batch.num_reqs_after_padding)
                num_rows = max(num_reqs_padded, bt._num_dirty_rows)
                bt._num_dirty_rows = num_reqs
                num_comp = self.req_states.num_computed_tokens.gpu
                mask_sw = bt.has_sliding_window_groups and num_comp is not None
                if not mask_sw:
                    num_comp = bt.sliding_window_reach
                if deferred is not None and seam_ext is not None:
                    (
                        d_ids, d_pos, d_seql, d_idx, d_qsl, d_cu, d_nc,
                        d_pfl, d_ls, d_dt, d_eo, d_elo, d_tot, d_nns,
                        d_qsl_dst, d_ispad,
                    ) = deferred
                    qsl_match = (
                        d_qsl is input_batch.query_start_loc
                        or d_qsl_dst is input_batch.query_start_loc
                    )
                    if (
                        d_idx is input_batch.idx_mapping
                        and qsl_match
                        and (not mask_sw or d_nc is num_comp)
                    ):
                        logger.info_once(
                            "DeepSeek-V4.1 Hopper: 1-kernel prepare_target_step_fused active (meta + bt + slots + qsl)"
                        )
                        input_batch.logits_indices = seam_ext.prepare_target_step_fused(
                            None,
                            d_dt,
                            d_ispad,
                            int(input_batch.num_tokens),
                            int(input_batch.num_tokens_after_padding),
                            d_ids,
                            d_pos,
                            d_seql,
                            d_idx,
                            d_qsl,
                            d_cu,
                            d_nc,
                            d_pfl,
                            d_ls,
                            d_eo,
                            d_elo,
                            d_tot,
                            d_nns,
                            bt.block_table_ptrs,
                            bt.input_block_table_ptrs,
                            bt.block_table_strides,
                            bt.num_blocks.gpu,
                            bt.sliding_window_reach,
                            bt.block_sizes_tensor,
                            bt.slot_mapping_enabled,
                            bt.slot_mappings,
                            bt.num_kv_cache_groups,
                            num_rows,
                            bt_mod.PAD_SLOT_ID,
                            mask_sw,
                            torch.cuda.current_stream(d_ids.device).cuda_stream,
                            d_qsl_dst,
                        )
                        block_tables = tuple(
                            t[:num_reqs_padded] for t in bt.input_block_tables
                        )
                        slot_mappings = bt.slot_mappings[
                            :, : input_batch.num_tokens_after_padding
                        ]
                        return block_tables, slot_mappings
                    # Fallback if mismatch: materialize deferred meta first
                    if d_qsl_dst is not None:
                        d_qsl_dst[: d_qsl.shape[0]].copy_(d_qsl)
                        d_qsl_dst[d_qsl.shape[0] :].fill_(int(input_batch.num_tokens))
                        d_qsl = d_qsl_dst
                    if d_ispad is not None:
                        d_ispad[: int(input_batch.num_tokens)].fill_(False)
                        d_ispad[int(input_batch.num_tokens) :].fill_(True)
                    input_batch.logits_indices = rs_ext.prepare_decode_batch_meta_inplace(
                        d_ids, d_pos, d_seql, d_idx, d_qsl, d_cu, d_nc,
                        d_pfl, d_ls, d_dt, d_eo, d_elo, d_tot, d_nns,
                        torch.cuda.current_stream(d_ids.device).cuda_stream,
                    )
                logger.info_once(
                    "DeepSeek-V4.1 Hopper: fused PDL prepare_attn (gather_bt_and_slots) active"
                )
                rs_ext.gather_bt_and_slots(
                    input_batch.idx_mapping,
                    bt.block_table_ptrs,
                    bt.input_block_table_ptrs,
                    bt.block_table_strides,
                    bt.num_blocks.gpu,
                    num_comp,
                    bt.sliding_window_reach,
                    bt.block_sizes_tensor,
                    bt.slot_mapping_enabled,
                    input_batch.query_start_loc,
                    input_batch.positions,
                    bt.slot_mappings,
                    bt.num_kv_cache_groups,
                    num_reqs,
                    num_rows,
                    bt_mod.PAD_SLOT_ID,
                    mask_sw,
                    torch.cuda.current_stream(input_batch.positions.device).cuda_stream,
                )
                block_tables = tuple(t[:num_reqs_padded] for t in bt.input_block_tables)
                slot_mappings = bt.slot_mappings[:, : input_batch.num_tokens_after_padding]
                return block_tables, slot_mappings
            return orig_prepare_attn(self, input_batch)

        mr_mod.expand_idx_mapping = _fast_expand_idx_mapping
        mr_mod.prepare_pos_seq_lens = _fast_prepare_pos_seq_lens
        mr_mod.combine_sampled_and_draft_tokens = _fast_combine_sampled_and_draft_tokens
        mr_mod.GPUModelRunner.prepare_inputs = _fast_prepare_inputs
        mr_mod.GPUModelRunner.prepare_attn = _fast_prepare_attn

    _HOPPER_RS_INSTALLED = True
    logger.info(
        "DeepSeek-V4.1 Hopper: installed SM90a PDL RS V3 + Vocab-Sharded RS (ready=%s) + Fused Prep hooks",
        sharded_rs_ready,
    )


def padded_decode_batch(
    key: GraphKey, input_buffers: InputBuffers, max_model_len: int
) -> InputBatch:
    """A dummy uniform decode batch padded like a runtime step of `key`. Like
    a capture, it takes worst-case sequence lengths, which bound host values
    only, so its recorded build serves every step of the key."""
    num_reqs, num_reqs_padded, num_tokens, num_tokens_padded = key
    input_batch = InputBatch.make_dummy(num_reqs, num_tokens, input_buffers)
    # The padded requests are empty.
    query_start_loc_np = np.full(num_reqs_padded + 1, num_tokens, dtype=np.int32)
    query_start_loc_np[: num_reqs + 1] = input_batch.query_start_loc_np
    return replace(
        input_batch,
        num_reqs_after_padding=num_reqs_padded,
        num_tokens_after_padding=num_tokens_padded,
        query_start_loc=input_buffers.query_start_loc[: num_reqs_padded + 1],
        query_start_loc_np=query_start_loc_np,
        seq_lens=input_buffers.seq_lens[:num_reqs_padded],
        seq_lens_cpu_upper_bound=torch.full(
            (num_reqs_padded,), max_model_len, dtype=torch.int32
        ),
        input_ids=input_buffers.input_ids[:num_tokens_padded],
        positions=input_buffers.positions[:num_tokens_padded],
        is_padding=input_buffers.is_padding[:num_tokens_padded],
    )


class DeepseekV41MetadataGraphModelState(DeepseekV41ModelState):
    """`DeepseekV41ModelState` with recorded metadata builds of FULL decode
    steps. Its users run without micro-batching."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.graphs = AttnMetadataCudaGraphs(
            vllm_config,
            vllm_config.num_speculative_tokens + self.num_new_sampled_tokens_per_step,
        )
        # Leading rows of _replay_start known to hold zeros.
        self._zero_replay_starts = 0
        # The key whose metadata build capture_inner_cudagraphs records.
        self._recording: GraphKey | None = None
        # The runner's request state, from the first prepare_inputs on; the
        # lookback gather that runs beside a metadata graph reads it.
        self._req_states: RequestState | None = None
        # The gather's side stream and the event recorded after it.
        self._lookback_side: tuple[torch.cuda.Stream, torch.cuda.Event] | None = None
        self._lookback_pre_event: torch.cuda.Event | None = None
        # The batch whose lookback gather was issued beside its metadata graph,
        # and the event that ends it.
        self._staged_lookback: tuple[InputBatch, torch.cuda.Event] | None = None
        # Hopper SM90: build a single ReplicatedEmbedding copy shared by target + draft
        # BEFORE memory profiling so KV cache accounts for the 1.32 GB copy.
        from ..hopper import is_hopper

        if is_hopper():
            language_model = (
                model.get_language_model()
                if hasattr(model, "get_language_model")
                else model
            )
            inner = getattr(language_model, "model", None)
            embed = getattr(inner, "embed_tokens", None)
            hc_mult = getattr(inner, "hc_mult", None)
            if (
                embed is not None
                and hc_mult is not None
                and not getattr(inner, "use_sequence_parallel", False)
                and getattr(embed, "_hopper_replicated_embedding", None) is None
            ):
                from ..embedding.replicated import ReplicatedEmbedding

                rep = ReplicatedEmbedding.create(embed, hc_mult)
                if rep is not None:
                    embed._hopper_replicated_embedding = rep
                    inner._hopper_replicated_embedding = rep
                    from vllm.logger import init_logger

                    init_logger(__name__).info(
                        "DeepSeek-V4.1 Hopper: ReplicatedEmbedding ready (vocab=%d, hc_mult=%d)",
                        rep.table.shape[0],
                        rep.hc_mult,
                    )
            # Hopper SM90: initialize EngramPrefetch (side-stream WKV for layers 1 & 14)
            if (
                inner is not None
                and not getattr(inner, "use_sequence_parallel", False)
                and getattr(inner, "engram_batch", None) is None
                and getattr(inner, "_hopper_engram_prefetch", None) is None
            ):
                from ..engram.prefetch import EngramPrefetch

                engrams = [
                    layer.engram
                    for layer in getattr(inner, "layers", ())
                    if getattr(layer, "engram", None) is not None
                ]
                if engrams:
                    pf = EngramPrefetch(engrams, max_rows=24)
                    if pf._buffers:
                        inner._hopper_engram_prefetch = pf
            # Hopper SM90: pre-pack 384-expert MoE router weights for Fused Router V6 & V5
            import os as _os_init
            from ...quantization import _load_hopper_ext

            router_v6_ext = (
                None
                if _os_init.environ.get("HOPPER_NO_ROUTER_V6")
                else _load_hopper_ext("hopper_fused_router_v6")
            )
            router_ext = _load_hopper_ext("hopper_fused_router_prod")
            if (router_v6_ext is not None or router_ext is not None) and inner is not None:
                packed_cnt = 0
                packed_v6_cnt = 0
                for layer in getattr(inner, "layers", ()):
                    ffn = getattr(layer, "ffn", None)
                    gate = getattr(ffn, "gate", None)
                    if (
                        ffn is not None
                        and gate is not None
                        and getattr(ffn, "n_routed_experts", 0) == 384
                        and getattr(ffn, "n_activated_experts", 0) == 6
                        and getattr(ffn, "hidden_size", 0) == 5120
                        and getattr(gate, "tid2eid", None) is None
                        and gate.weight.dtype == torch.bfloat16
                        and gate.weight.shape == (384, 5120)
                    ):
                        w_c = gate.weight.data.contiguous()
                        if router_v6_ext is not None:
                            gate._hopper_w_pack_v6 = router_v6_ext.pack_router_weight_v6(w_c)
                            packed_v6_cnt += 1
                        if router_ext is not None:
                            gate._hopper_w_pack = router_ext.pack_router_weight(w_c)
                            packed_cnt += 1
                if packed_v6_cnt > 0 or packed_cnt > 0:
                    from vllm.logger import init_logger

                    init_logger(__name__).info(
                        "DeepSeek-V4.1 Hopper: pre-packed MoE router weights (v6=%d, v5=%d)",
                        packed_v6_cnt,
                        packed_cnt,
                    )
            # Hopper SM90: pack 100% bit-exact lossless 12-bit lm_head (saves 25-30 us/step TP4, 16-20 us TP8)
            lm_head = getattr(language_model, "lm_head", None)
            if (
                not _os_init.environ.get("HOPPER_NO_LMHEAD12")
                and lm_head is not None
                and hasattr(lm_head, "weight")
                and isinstance(lm_head.weight, torch.Tensor)
                and lm_head.weight.is_cuda
                and lm_head.weight.dtype == torch.bfloat16
                and lm_head.weight.dim() == 2
                and lm_head.weight.shape[0] % 16 == 0
                and lm_head.weight.shape[1] == 5120
                and getattr(lm_head, "_hopper_l12", None) is None
            ):
                l12_ext = _load_hopper_ext("hopper_lmhead_lossless12")
                if l12_ext is not None:
                    pw, rp, cv, meta = l12_ext.pack_lmhead_lossless12(
                        lm_head.weight.data.contiguous(), -1
                    )
                    lm_head._hopper_l12 = (pw, rp, cv, int(meta[0]), int(meta[2]))
                    from vllm.logger import init_logger

                    init_logger(__name__).info(
                        "DeepSeek-V4.1 Hopper: packed 100%% bit-exact lossless 12-bit lm_head "
                        "(N=%d, exp_min=%d, outliers=%d, %.1f MB)",
                        int(meta[0]),
                        int(meta[2]),
                        int(meta[3]),
                        (pw.numel() * pw.element_size() + rp.numel() * 4 + cv.numel() * 4) / 1e6,
                    )
            # Hopper SM90: warm up CuTe DSL aux_projection_gemm (compressor & indexer)
            # before CUDA graph capture so there is zero runtime JIT!
            import os as _os

            if inner is not None and not _os.environ.get("HOPPER_NO_ATTN"):
                from ..attention.aux_projections import (
                    aux_projection_gemm,
                    aux_projection_gemm_accepts,
                )

                fp32_shapes: set[tuple[int, int]] = set()
                bf16_shapes: set[tuple[int, int]] = set()
                for layer in getattr(inner, "layers", ()):
                    attn = getattr(layer, "attn", None)
                    if attn is None:
                        continue
                    comp = getattr(attn, "compressor", None)
                    if comp is not None:
                        w = comp.fused_wkv_wgate.weight
                        if aux_projection_gemm_accepts([w]):
                            fp32_shapes.add((w.shape[1], w.shape[0]))
                    idx = getattr(attn, "indexer", None)
                    if idx is not None:
                        for mod in (
                            getattr(idx, "weights_proj", None),
                            getattr(idx, "wk", None),
                        ):
                            if mod is not None and aux_projection_gemm_accepts([mod.weight]):
                                bf16_shapes.add((mod.weight.shape[1], mod.weight.shape[0]))
                if fp32_shapes:
                    aux_projection_gemm.warmup(
                        shapes=sorted(fp32_shapes),
                        m_values=range(1, 19),
                        output_dtype=torch.float32,
                    )
                if bf16_shapes:
                    aux_projection_gemm.warmup(
                        shapes=sorted(bf16_shapes),
                        m_values=range(1, 19),
                        output_dtype=torch.bfloat16,
                    )
                if fp32_shapes or bf16_shapes:
                    from vllm.logger import init_logger

                    init_logger(__name__).info(
                        "DeepSeek-V4.1 Hopper: warmed up aux_projection_gemm fp32=%s bf16=%s (M=1..18)",
                        sorted(fp32_shapes),
                        sorted(bf16_shapes),
                    )
            # Hopper SM90: install bit-exact SM90a PDL rejection sampler & apply_temperature hook
            if not _os.environ.get("HOPPER_NO_REJ"):
                rs_ext = _load_hopper_ext("hopper_block_rejection_sample")
                if rs_ext is not None:
                    _install_hopper_rejection_sampler(rs_ext, device)

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        # Memory profiling's recordings wrote the builders of its KV cache.
        self.graphs.release()

    def _upload_replay_start(self, values: np.ndarray, num_reqs: int) -> torch.Tensor:
        # Decode steps upload only zeros; the capture's zeroing is the only
        # other writer, and it writes zeros.
        has_replay = bool(values.any())
        if has_replay or num_reqs > self._zero_replay_starts:
            super()._upload_replay_start(values, num_reqs)
            self._zero_replay_starts = 0 if has_replay else num_reqs
        return self._replay_start[:num_reqs]

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        self._req_states = req_states
        return super().prepare_inputs(input_batch, req_states)

    def _stage_lookback(
        self, input_batch: InputBatch, ready_event: torch.cuda.Event | None = None
    ) -> None:
        """Issue the batch's lookback gather on a distinct side stream, beside
        the metadata graph already replaying. It reads the batch's request
        indices and the token history, which the runner has written by now."""
        if self.lookback_token_ids is None or self._req_states is None:
            return
        main = current_stream()
        if self._lookback_side is None:
            # Avoid PyTorch's 32-stream pool wrapping back onto `main`!
            side = torch.cuda.Stream()
            while side.cuda_stream == main.cuda_stream:
                side = torch.cuda.Stream()
            self._lookback_side = (side, torch.cuda.Event())
        self._join_staged_lookback()
        stream, event = self._lookback_side
        if ready_event is not None:
            stream.wait_event(ready_event)
        else:
            stream.wait_stream(main)
        with torch.cuda.stream(stream):
            super()._fill_lookback(input_batch, self._req_states)
        event.record(stream)
        self._staged_lookback = (input_batch, event)

    def _join_staged_lookback(self) -> InputBatch | None:
        """Make the current stream wait for a staged lookback gather, if any;
        returns the batch it gathered."""
        staged, self._staged_lookback = self._staged_lookback, None
        if staged is None:
            return None
        current_stream().wait_event(staged[1])
        return staged[0]

    def _fill_lookback(self, input_batch: InputBatch, req_states: RequestState) -> None:
        # Even a stale gather (a batch whose inputs were never prepared) is
        # joined, so that no two gathers write the window at once.
        if self._join_staged_lookback() is not input_batch:
            super()._fill_lookback(input_batch, req_states)

    def _build_attn_metadata(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        build = super()._build_attn_metadata
        if self._recording is not None:
            return self.graphs.capture(
                self._recording,
                attn_groups,
                block_tables,
                lambda groups: build(
                    input_batch,
                    cudagraph_mode,
                    block_tables,
                    slot_mappings,
                    groups,
                    kv_cache_config,
                    **kwargs,
                ),
                input_batch=input_batch,
                slot_mappings=slot_mappings,
            )
        if not for_capture and self.graphs.can_record(attn_groups):
            key = self.graphs.key(input_batch, cudagraph_mode)
            if key is not None:
                assert ubatch_idx == 0
                if self._lookback_pre_event is None:
                    self._lookback_pre_event = torch.cuda.Event()
                self._lookback_pre_event.record(current_stream())
                attn_metadata = self.graphs.replay(key)
                if attn_metadata is not None:
                    self._stage_lookback(input_batch, self._lookback_pre_event)
                    return attn_metadata
        return build(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            **kwargs,
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        # Record the metadata build of every decode step the FULL decode graphs
        # serve, on dummy batches of that step's shape.
        self.graphs.release()
        if self.graphs.can_record(attn_groups):
            for key in self.graphs.capture_keys():
                self._recording = key
                try:
                    self.prepare_attn(
                        padded_decode_batch(key, input_buffers, self.max_model_len),
                        CUDAGraphMode.FULL,
                        block_tables.get_dummy_block_tables(key[1]),
                        block_tables.get_dummy_slot_mappings(key[3]),
                        attn_groups,
                        kv_cache_config,
                    )
                finally:
                    self._recording = None
        super().capture_inner_cudagraphs(
            input_buffers, block_tables, attn_groups, kv_cache_config, stream
        )


class DeepseekV41SpecializedDecodeModelState(DeepseekV41MetadataGraphModelState):
    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        language_model = (
            model.get_language_model()
            if hasattr(model, "get_language_model")
            else model
        )
        self.decode = language_model.build_specialized_decode()
        # The DSpark draft model, loaded before the model state, runs on the
        # target's executor.
        drafts = [
            draft.build_specialized_decode(self.decode) for draft in take_drafts()
        ]
        if drafts:
            check_low_batch_graph(vllm_config)
        warm_up(self.decode, vllm_config, drafts)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark speculator: semi-autoregressive parallel drafting.

DSpark drafts a block of `num_speculative_tokens` tokens in one parallel pass
(reusing the DFlash machinery: context-KV precompute + a query-block forward),
then injects intra-block dependency with a lightweight sequential Markov head.

Differences from DFlash:
  * Anchor-as-first-prediction: each request emits exactly `N =
    num_speculative_tokens` query tokens (anchor + N-1 noise), NOT `1 + N`.
    Every query position is a prediction (the anchor predicts the first draft
    token), so we sample at all N positions and `sample_pos = query_pos + 1`
    (standard next-token), whereas DFlash's masks sit AT the predicted position.
    This is the `sample_from_anchor` path in the shared prepare-inputs kernel.
    Speculators-format checkpoints instead use the DFlash `1 + N` fill-in
    layout (anchor is the bonus token).
  * Sequential Markov sampling: instead of DFlash's single parallel sample, we
    sample left-to-right, adding a prefix-dependent Markov bias derived from the
    previously sampled token at each step.

CUDA graphs (FULL, mirroring DFlash) cover the whole draft step: the parallel
backbone forward AND the sequential Markov sampling.

Under batch-sharded sampling, draft steps also shard the sequential sampling
across TP ranks: each rank runs the Markov loop only for the requests it owns
(the same owners as verification), see `_sample_sequential_sharded`.
"""

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.sample.batch_shard import (
    all_to_all_vocab_shards,
    batch_sharded_sampling_enabled,
)
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model

logger = init_logger(__name__)


class DSparkSpeculator(DFlashSpeculator):
    _speculator_name = "DSpark"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # DSpark consumes mean-pooled target aux hidden states at the target
        # layers, combined to hidden_size via main_proj. Store that combined
        # main_x (hidden_size wide). DSpark does not use the same pre-allocated buffer
        # that DeepSeek-V4's MTP uses.
        draft_hidden = self.draft_model_config.get_hidden_size()
        self.hidden_states = torch.zeros(
            self.max_num_tokens, draft_hidden, dtype=self.dtype, device=device
        )

        self._step_cols = torch.arange(
            self.num_speculative_steps, dtype=torch.int32, device=device
        )

        self._anchor_idx = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device)
            * self.num_query_per_req
        )

        # Reduced-vocab probabilistic drafting only; set in load_draft_model.
        self._d2t_scatter_index: torch.Tensor | None = None
        self._draft_scatter_buf: torch.Tensor | None = None
        self._draft_topk: int | None = getattr(
            self.draft_model_config.hf_config, "dspark_draft_topk", None
        )

        self.use_confidence_head: bool = False

        # Set when the sequential sampling can be batch-sharded across TP.
        self._sharded_sequential_comm: DeviceCommunicatorBase | None = None

        # Whether the markov bias is fused into the Gumbel sample kernel.
        self._fuse_markov_bias: bool = False
        self._hopper_meta_stream = torch.cuda.Stream(device=device)
        self._hopper_meta_events = (torch.cuda.Event(), torch.cuda.Event())
        self._hopper_pending_post_update: tuple[Any, ...] | None = None

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)
        tp_size = get_tp_group().world_size
        if tp_size > 1 and batch_sharded_sampling_enabled(
            self.vllm_config, target_model
        ):
            self._try_enable_sharded_sequential_sampling()

        self._fuse_markov_bias = (
            self.draft_logits is not None
            and self._d2t_scatter_index is None
            and self.draft_watermarker is None
            and self.acceptance_estimator is None
            and not hasattr(self.model, "apply_output_logit_transform")
        )

    def _try_enable_sharded_sequential_sampling(self) -> None:
        tp_group = get_tp_group()
        tp_size = tp_group.world_size
        comm = tp_group.device_communicator
        lm_head = getattr(self.model, "lm_head", None)
        reason = None
        if self.draft_logits is not None and self.draft_logits.row_mapping is None:
            reason = "the draft logits cache is replicated"
        elif self.use_acceptance_estimator:
            reason = (
                "the online acceptance estimator fits on every request's "
                "draft logits on every rank"
            )
        elif self._draft_topk is not None:
            reason = "top-k Markov sampling is not supported"
        elif hasattr(self.model, "sample_sequential"):
            reason = "the draft model fuses its own sequential sampling"
        elif not hasattr(self.model, "compute_draft_logits_local") or (
            getattr(lm_head, "tp_size", None) != tp_size
        ):
            reason = "the draft model cannot compute vocab-sharded draft logits"
        elif comm is None or not comm.supports_sharded_sequential_sampling:
            reason = "the TP communicator does not support sharded sequential sampling"

        if reason is not None:
            logger.info(
                "DSpark sequential sampling stays replicated across TP ranks: %s.",
                reason,
            )
            return

        self._sharded_sequential_comm = comm
        logger.info(
            "DSpark sequential sampling is batch-sharded across %d TP ranks.",
            tp_size,
        )

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = load_dspark_model(target_model, self.vllm_config)
        # Reduced draft vocab: probabilistic rejection sampling indexes draft
        # logits by target id, so precompute the draft->target column map and a
        # scratch buffer to scatter logits into target vocab before sampling.
        if self.use_draft_logits and model.draft_id_to_target_id is not None:
            d2t = model.draft_id_to_target_id
            self._d2t_scatter_index = (
                torch.arange(d2t.shape[0], device=d2t.device) + d2t
            )
            # -inf once; the per-step scatter overwrites the draft->target
            # columns. Kept separate from draft_logits to avoid aliasing.
            self._draft_scatter_buf = torch.full(
                (self.max_num_reqs, self.vocab_size),
                float("-inf"),
                dtype=self.draft_logits_spec(self.vllm_config)[0],
                device=self.device,
            )
        self.use_confidence_head = (
            self.enable_adaptive_verification
            and model.model.confidence_head is not None
        )
        if self.use_confidence_head:
            # The acceptance estimator is not needed when a trained confidence head
            # is available.
            self.use_acceptance_estimator = False
        return model

    def supports_batch_sharded_draft_logits(self) -> bool:
        # A model's own sample_sequential kernels write the full-size cache.
        return not hasattr(self.model, "sample_sequential")

    def _sample_logits(
        self,
        logits: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        step: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample draft ids from the logits. If `bias` is provided, the Gumbel
        kernel adds it."""
        self._maybe_predict_acceptance(logits, idx_map, self._step_cols[step])
        if self.draft_logits is None:
            draft_ids = greedy_argmax(logits)
            return self.model.map_draft_to_target(draft_ids)

        # Probabilistic sampling and rejection operate in target-vocabulary
        # space. A reduced draft vocabulary is scattered into its target rows.
        if self._d2t_scatter_index is not None:
            assert self._draft_scatter_buf is not None
            buf = self._draft_scatter_buf[: logits.shape[0]]
            buf.index_copy_(1, self._d2t_scatter_index, logits.to(buf.dtype))
            logits = buf

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        if self.draft_watermarker is not None:
            return self.draft_watermarker.sample(
                logits,
                idx_map,
                self.temperature,
                self.seeds,
                sample_pos - 1,
                apply_temperature=True,
                is_drafting=True,
                logits_cache=self.draft_logits.values,
                logits_cache_col=self._step_cols[step],
                use_fp64=self.use_fp64_gumbel,
            )
        return gumbel_sample(
            logits,
            idx_map,
            self.temperature,
            self.seeds,
            sample_pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=self.draft_logits.values,
            logits_cache_col=self._step_cols[step],
            use_fp64=self.use_fp64_gumbel,
            logits_cache_row_mapping=self.draft_logits.row_mapping,
            bias=bias,
        )

    def _markov_step(
        self,
        prev: torch.Tensor,
        draft_hidden: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Markov embedding of the previous token at one draft position.

        Recurrent heads also read the backbone hidden state and carry a state
        across the positions of one proposal, starting from None (zeros).
        """
        if getattr(self.model, "has_recurrent_markov_head", False):
            return self.model.markov_step(prev, draft_hidden, state)
        return self.model.markov_embed(prev), None

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        if self._draft_topk is not None:
            self._sample_sequential_topk(num_reqs, head_hidden)
            return
        # A draft model can run the Markov steps below with its own kernels.
        # It returns False, having done nothing, for a step that the loop
        # below must run.
        sample_sequential = getattr(self.model, "sample_sequential", None)
        if sample_sequential is not None and sample_sequential(
            self, num_reqs, head_hidden
        ):
            return

        # Sequential Markov sampling over the backbone's output hidden states.
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        # Per-(req, position) head hidden, ordered (req, step).
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        # Draft-vocab logits; sampled ids are remapped to target vocab below.
        base_logits = self.model.compute_draft_logits(sample_hidden)
        vocab_size = base_logits.shape[-1]
        base_logits = base_logits.view(num_reqs, n_spec, vocab_size)

        # Anchor (bonus) token per request = the input id at query offset 0,
        # read via the precomputed persistent index (fixed buffer for capture).
        confidence = self._sample_markov_chain(
            base_logits,
            sample_hidden,
            self.input_buffers.input_ids,
            self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
            self.sample_pos[:num_sample].view(num_reqs, n_spec),
            self.draft_tokens[:num_reqs],
            prev_indices=self._anchor_idx[:num_reqs],
        )
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs] = confidence

    def _sample_markov_chain(
        self,
        base_logits: torch.Tensor,
        hidden: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run the sequential Markov steps for a block of requests, writing the
        drafts to `out_tokens`.

        Returns:
            [num_rows, num_speculative_steps] draft confidences, or None
            without a confidence head.

        """
        fused_chain = getattr(self.model, "sample_markov_chain", None)
        if fused_chain is not None:
            # The per-step Markov embeddings, or None where it does not apply.
            fused_embeds = fused_chain(
                self,
                base_logits,
                prev,
                idx_map,
                sample_pos,
                out_tokens,
                prev_indices=prev_indices,
            )
            if fused_embeds is not None:
                return self._confidence(hidden, fused_embeds, out_tokens.shape)
        if prev_indices is not None:
            prev = prev[prev_indices]
        markov_embeds = []
        hidden_by_step = hidden.view(*out_tokens.shape, -1)
        state: torch.Tensor | None = None
        for i in range(self.num_speculative_steps):
            # Sequential stage: Markov bias from the previously sampled token.
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if self.use_confidence_head:
                markov_embeds.append(markov_embed)
            bias = self.model.markov_bias(markov_embed)
            logits_i = base_logits[:, i]
            # The kernel rounds the sum to the logits dtype, as `logits + bias`
            # does only when the dtypes match.
            if not self._fuse_markov_bias or bias.dtype != logits_i.dtype:
                logits_i = logits_i + bias
                if hasattr(self.model, "apply_output_logit_transform"):
                    logits_i = self.model.apply_output_logit_transform(logits_i)
                bias = None
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i, bias
            )
            out_tokens[:, i] = draft_sampled_i
            prev = draft_sampled_i

        if not self.use_confidence_head:
            return None
        return self._confidence(
            hidden, torch.stack(markov_embeds, dim=1), out_tokens.shape
        )

    def _confidence(
        self,
        hidden: torch.Tensor,
        markov_embeds: torch.Tensor,
        shape: torch.Size,
    ) -> torch.Tensor | None:
        """Draft confidences from `[num_rows, num_steps, rank]` Markov
        embeddings, or None without a confidence head."""
        if not self.use_confidence_head:
            return None
        confidence = self.model.compute_confidence(hidden, markov_embeds.flatten(0, 1))
        return confidence.view(shape)

    def _sample_sequential_sharded(
        self, num_reqs: int, head_hidden: torch.Tensor
    ) -> None:
        """_sample_sequential with each TP rank sampling only its own requests.

        Request i is owned by rank shard_owner(i), as in DraftLogitsCache, so no
        rank owns more than cdiv(num_reqs, tp_size) requests. Each rank computes
        vocab-shard base logits for every request, in owner-sorted order. An
        all-to-all then gives each rank the full-vocab rows of the requests it
        owns, the Markov loop runs on just those rows, and an all-gather returns
        the drafts in batch order. All shapes depend only on num_reqs, so the
        step can be captured.
        """
        assert self._sharded_sequential_comm is not None
        tp_group = get_tp_group()
        tp_size, tp_rank = tp_group.world_size, tp_group.rank_in_group
        n_spec = self.num_speculative_steps
        capacity = cdiv(num_reqs, tp_size)
        # Rank r owns requests r, r + tp_size, r + 2 * tp_size, ...
        send_reqs = torch.arange(capacity, device=self.device) * tp_size + torch.arange(
            tp_size, device=self.device
        ).unsqueeze(-1)
        # Mark padding slots with -1.
        send_reqs = torch.where(send_reqs < num_reqs, send_reqs, -1)
        req_idxs = torch.arange(num_reqs, device=self.device)
        # Inverse of send_reqs (ignoring padding), used for restoring the
        # all-gathered drafts/confidences into the original request order.
        gathered_src_idxs = (req_idxs % tp_size) * capacity + req_idxs // tp_size

        # Re-shard the draft logits from the vocab dimension to the batch dimension.
        # Afterwards, each rank holds the full-vocab logits of its own requests.
        # Padding slots read request 0's rows, and their results are discarded.
        send_rows = send_reqs.clamp(min=0).unsqueeze(-1) * n_spec + self._step_cols
        send_hidden = head_hidden[self.sample_indices[send_rows.flatten()]]
        local_logits = self.model.compute_draft_logits_local(send_hidden)
        num_local_rows = capacity * n_spec
        base_logits = all_to_all_vocab_shards(
            local_logits, [num_local_rows] * tp_size, num_local_rows
        ).view(capacity, n_spec, -1)[..., : self.model.logits_processor.org_vocab_size]

        # Sample draft tokens for the locally assigned requests.
        local_reqs = send_reqs[tp_rank]
        local_rows = send_rows[tp_rank]
        local_tokens = self.draft_tokens.new_empty(capacity, n_spec)
        local_hidden = send_hidden.view(tp_size, capacity * n_spec, -1)[tp_rank]
        confidence = self._sample_markov_chain(
            base_logits,
            local_hidden,
            self.input_buffers.input_ids[self._anchor_idx[local_reqs.clamp(min=0)]],
            # Empty slots are inert: no draft logits cache writes.
            torch.where(
                local_reqs.view(-1, 1) >= 0, self.sample_idx_mapping[local_rows], -1
            ),
            self.sample_pos[local_rows],
            local_tokens,
        )

        # Gather the draft tokens and confidences sampled by each rank.
        packed = local_tokens
        if confidence is not None:
            packed = torch.cat(
                [local_tokens, confidence.float().view(torch.int32).long()], dim=1
            )
        gathered = self._sharded_sequential_comm.all_gather(packed.contiguous(), dim=0)

        # Write the output draft tokens and confidences.
        packed = gathered[gathered_src_idxs]
        self.draft_tokens[:num_reqs] = packed[:, :n_spec]
        if confidence is not None:
            self.draft_token_confidence_probs[:num_reqs] = (
                packed[:, n_spec:].int().view(torch.float32)
            )

    def _sample_sequential_topk(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Apply the sequential Markov head only to top-k base-logit candidates.

        Candidate selection is done once for all draft positions. At each
        sequential step, the selected logits are corrected in place and every
        other entry is set to `-inf`. The normal dense sampling and rejection
        paths then consume that truncated distribution unchanged.
        """
        assert self._draft_topk is not None
        n_spec = self.num_speculative_steps
        num_sample = num_reqs * n_spec
        sample_hidden = head_hidden[self.sample_indices[:num_sample]]
        base_logits = self.model.compute_draft_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, n_spec, -1)
        base_values, draft_indices = base_logits.topk(self._draft_topk, dim=-1)
        # Reuse the dense backbone output as the normal sampler's input. Fill
        # once for all positions, then scatter only the corrected candidates
        # during the sequential loop.
        base_logits.fill_(float("-inf"))
        idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
        confidence_markov_embeds = []
        prev = self.input_buffers.input_ids[self._anchor_idx[:num_reqs]]
        hidden_by_step = sample_hidden.view(num_reqs, n_spec, -1)
        state: torch.Tensor | None = None

        for i in range(n_spec):
            markov_embed, state = self._markov_step(prev, hidden_by_step[:, i], state)
            if self.use_confidence_head:
                confidence_markov_embeds.append(markov_embed)
            logits_i = self.model.apply_markov_bias_gathered(
                markov_embed,
                base_logits[:, i],
                base_values[:, i],
                draft_indices[:, i],
            )
            draft_sampled_i = self._sample_logits(
                logits_i, idx_map[:, i], sample_pos[:, i], i
            )
            self.draft_tokens[:num_reqs, i] = draft_sampled_i
            prev = draft_sampled_i

        if self.use_confidence_head:
            confidence = self.model.compute_confidence(
                sample_hidden,
                torch.stack(confidence_markov_embeds, dim=1).flatten(0, 1),
            )
            self.draft_token_confidence_probs[:num_reqs] = confidence.view(
                num_reqs, n_spec
            )

    def _prepare_graph_forward(
        self, num_reqs: int, attn_metadata: dict[str, Any] | None
    ) -> None:
        import os as _os

        if (
            _os.environ.get("HOPPER_NO_ATTN")
            or attn_metadata is None
            or not self.supports_decode_metadata_update
        ):
            super()._prepare_graph_forward(num_reqs, attn_metadata)
            return
        logger.info_once(
            "DeepSeek-V4.1 Hopper DSpark: overlapped _update_draft_decode_metadata in FULL graph active"
        )
        num_context = self._num_graph_context_tokens(num_reqs)
        main_stream = torch.cuda.current_stream(self.device)
        meta_stream = self._hopper_meta_stream
        ev_start, ev_done = self._hopper_meta_events
        ev_start.record(main_stream)
        with torch.cuda.stream(meta_stream):
            meta_stream.wait_event(ev_start)
            self._update_draft_decode_metadata(attn_metadata, num_reqs)
            ev_done.record(meta_stream)
        if self._aux_staging is not None:
            try:
                self.model.combine_hidden_states(
                    self._aux_staging[:num_context],
                    out=self.hidden_states[:num_context],
                )
            except TypeError:
                self.hidden_states[:num_context].copy_(
                    self.model.combine_hidden_states(self._aux_staging[:num_context])
                )
        self.prepare_context_anchor(
            num_reqs, self.target_input_buffers.query_start_loc, self._num_rejected
        )
        self._precompute_context_kv(0, num_context)
        main_stream.wait_event(ev_done)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: Any,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        import os as _os
        from vllm.models.deepseek_v41.nvidia.quantization import _load_hopper_ext
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator as df_mod

        pending_pu = getattr(self, "_hopper_pending_post_update", None)
        self._hopper_pending_post_update = None

        def _flush_pending_pu() -> None:
            nonlocal pending_pu
            if pending_pu is not None:
                from vllm.v1.worker.gpu.input_batch import post_update as _vllm_post_update

                pu = pending_pu
                pending_pu = None
                _vllm_post_update(*pu)

        rs_ext = (
            None
            if _os.environ.get("HOPPER_NO_REJ")
            else _load_hopper_ext("hopper_block_rejection_sample")
        )
        can_fuse_3grp = (
            rs_ext is not None
            and hasattr(rs_ext, "prepare_dflash_inputs_3grp")
            and not (dummy_run and skip_attn_for_dummy_run)
            and self.dcp_size == 1
            and len(self.draft_kv_cache_group_ids) == 3
            and self.block_tables.slot_mappings.dtype == torch.int64
            and self._context_slot_mappings.dtype == torch.int64
        )
        if not can_fuse_3grp:
            _flush_pending_pu()
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
                temperature,
                seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )

        if self.context_kv_only:
            num_speculative_tokens = 0
        num_reqs = input_batch.num_reqs
        if dummy_run and dp_sync_state is not None:
            num_reqs = min(num_reqs, dp_sync_state.num_reqs)
        num_target_tokens = input_batch.num_tokens
        num_query_tokens = num_reqs * self.num_query_per_req
        max_seq_len = input_batch.seq_lens_cpu_upper_bound[:num_reqs].max().item()
        self.draft_max_seq_len = min(
            max_seq_len + self.num_query_per_req, self.max_model_len
        )

        if self.pcp_manager is not None and not dummy_run:
            self.block_tables.gather_block_tables(
                input_batch.idx_mapping, num_reqs_padded=num_reqs
            )

        assert self.draft_kv_cache_group_id >= 0
        g0, g1, g2 = self.draft_kv_cache_group_ids
        bsizes = []
        bstrides = []
        for gid in (g0, g1, g2):
            bsz = self.block_tables.block_sizes[gid]
            bstr = bsz
            grp = self.attn_groups[gid][0]
            if grp.kernel_block_stride:
                assert grp.kernel_block_size is not None
                bstr = grp.kernel_block_stride * grp.kernel_block_size
            bsizes.append(int(bsz))
            bstrides.append(int(bstr))
        max_target_query_len = int(input_batch.num_scheduled_tokens[:num_reqs].max())
        max_tokens_per_req = max_target_query_len + self.num_query_per_req

        batch_desc = None
        batch_sync = None
        num_tokens_padded = num_query_tokens
        num_tokens_across_dp = None
        fused_aux_rows = 0
        if num_speculative_tokens != 0:
            batch_sync, num_batch_tokens = (
                self._build_uniform_batch_dp_sync(
                    dp_sync_state,
                    num_reqs,
                    self.num_query_per_req,
                )
                if dp_sync_state is not None
                else (None, num_query_tokens)
            )
            batch_desc, batch_sync = df_mod.dispatch_cg_and_sync_dp(
                self.query_cudagraph_manager,
                num_reqs,
                num_batch_tokens,
                uniform_token_count=self.num_query_per_req,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
                need_eager=is_profile,
                dp_sync_state=batch_sync,
                parallel_config=self.vllm_config.parallel_config,
            )
            num_tokens_padded = batch_desc.num_tokens
            num_tokens_across_dp = (
                batch_sync.num_tokens_across_dp if batch_sync is not None else None
            )

        seam_ext = (
            None
            if _os.environ.get("HOPPER_NO_VERIFY_SEAM")
            else _load_hopper_ext("hopper_verify_seam_v1")
        )
        can_fuse_aux = (
            seam_ext is not None
            and last_sampled.dtype == torch.int64
            and batch_desc is not None
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and batch_desc.num_reqs is not None
            and self._aux_staging is not None
            and aux_hidden_states is not None
            and len(aux_hidden_states) == 3
            and all(
                h.dtype == torch.bfloat16 and h.is_contiguous() and h.dim() == 2
                for h in aux_hidden_states
            )
            and self._aux_staging.dtype == torch.bfloat16
            and self._aux_staging.is_contiguous()
            and self._aux_staging.shape[1] == 3 * aux_hidden_states[0].shape[1]
        )
        if can_fuse_aux:
            assert batch_desc is not None and batch_desc.num_reqs is not None
            assert aux_hidden_states is not None and self._aux_staging is not None
            num_context = self._num_graph_context_tokens(batch_desc.num_reqs)
            fused_aux_rows = min(num_target_tokens, num_context)
            do_pu = False
            pu_num_comp = num_sampled
            pu_last_samp = last_sampled
            pu_obc = None
            pu_samp_toks = last_sampled
            pu_all_toks = num_sampled
            pu_tot_len = num_sampled
            if (
                pending_pu is not None
                and pending_pu[0] is input_batch.idx_mapping
                and pending_pu[5] is num_sampled
                and pending_pu[6] is num_rejected
                and pending_pu[7] is input_batch.query_start_loc
                and pending_pu[1].dtype == torch.int32
                and pending_pu[2].dtype == torch.int64
                and pending_pu[4].dtype == torch.int64
                and pending_pu[8].dtype == torch.int32
                and pending_pu[9].dtype == torch.int32
                and (pending_pu[3] is None or pending_pu[3].dtype == torch.int32)
            ):
                do_pu = True
                pu_num_comp = pending_pu[1]
                pu_last_samp = pending_pu[2]
                pu_obc = pending_pu[3]
                pu_samp_toks = pending_pu[4]
                pu_all_toks = pending_pu[8]
                pu_tot_len = pending_pu[9]
                pending_pu = None
            else:
                _flush_pending_pu()
            logger.info_once(
                "DeepSeek-V4.1 Hopper DSpark: fused prepare_dflash_inputs_3grp + 3-way aux_cat active (post_update=%s)",
                do_pu,
            )
            seam_ext.post_update_and_dflash_prep_3grp(
                pu_num_comp,
                pu_last_samp,
                pu_obc,
                pu_samp_toks,
                num_sampled,
                num_rejected,
                pu_all_toks,
                pu_tot_len,
                do_pu,
                self.input_buffers.input_ids,
                self.input_buffers.positions,
                self.input_buffers.is_padding,
                self.input_buffers.query_start_loc,
                self.input_buffers.seq_lens,
                self.context_positions,
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                self.block_tables.slot_mappings[g0],
                self.block_tables.slot_mappings[g1],
                self.block_tables.slot_mappings[g2],
                self._context_slot_mappings[0],
                self._context_slot_mappings[1],
                self._context_slot_mappings[2],
                input_batch.positions,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                next_prefill_tokens,
                temperature,
                seeds,
                self.block_tables.input_block_tables[g0],
                self.block_tables.input_block_tables[g1],
                self.block_tables.input_block_tables[g2],
                bsizes[0],
                bstrides[0],
                bsizes[1],
                bstrides[1],
                bsizes[2],
                bstrides[2],
                int(self.parallel_drafting_token_id),
                int(self.num_query_per_req),
                int(self.num_speculative_steps),
                int(self.max_num_reqs),
                int(self.max_num_tokens),
                int(self.max_model_len),
                int(num_reqs),
                bool(self.sample_from_anchor),
                aux_hidden_states[0],
                aux_hidden_states[1],
                aux_hidden_states[2],
                self._aux_staging,
                int(fused_aux_rows),
                torch.cuda.current_stream(self.device).cuda_stream,
            )
        else:
            _flush_pending_pu()
            logger.info_once(
                "DeepSeek-V4.1 Hopper DSpark: fused 3-group prepare_dflash_inputs_3grp active"
            )
            rs_ext.prepare_dflash_inputs_3grp(
                self.input_buffers.input_ids,
                self.input_buffers.positions,
                self.input_buffers.is_padding,
                self.input_buffers.query_start_loc,
                self.input_buffers.seq_lens,
                self.context_positions,
                self.sample_indices,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                self.block_tables.slot_mappings[g0],
                self.block_tables.slot_mappings[g1],
                self.block_tables.slot_mappings[g2],
                self._context_slot_mappings[0],
                self._context_slot_mappings[1],
                self._context_slot_mappings[2],
                input_batch.positions,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                last_sampled,
                next_prefill_tokens,
                num_sampled,
                num_rejected,
                temperature,
                seeds,
                self.block_tables.input_block_tables[g0],
                self.block_tables.input_block_tables[g1],
                self.block_tables.input_block_tables[g2],
                bsizes[0],
                bstrides[0],
                bsizes[1],
                bstrides[1],
                bsizes[2],
                bstrides[2],
                int(self.parallel_drafting_token_id),
                int(self.num_query_per_req),
                int(self.num_speculative_steps),
                int(self.max_num_reqs),
                int(self.max_num_tokens),
                int(self.max_model_len),
                int(num_reqs),
                int(max_tokens_per_req),
                bool(self.sample_from_anchor),
                torch.cuda.current_stream(self.device).cuda_stream,
            )

        if num_speculative_tokens == 0:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)
            return self.draft_tokens[:num_reqs]

        assert batch_desc is not None
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            assert batch_desc.num_reqs is not None
            if fused_aux_rows > 0:
                num_context = self._num_graph_context_tokens(batch_desc.num_reqs)
                if fused_aux_rows < num_target_tokens:
                    assert aux_hidden_states is not None
                    rest = self.model.combine_hidden_states(
                        torch.cat(
                            [h[fused_aux_rows:num_target_tokens] for h in aux_hidden_states],
                            dim=-1,
                        )
                    )
                    self.hidden_states[fused_aux_rows:num_target_tokens].copy_(rest)
                if self._num_rejected is not None:
                    self._num_rejected[:num_reqs].copy_(num_rejected[:num_reqs])
                if dummy_run:
                    self._context_slot_mappings[:, :num_context].fill_(df_mod.PAD_SLOT_ID)
                elif num_target_tokens < num_context:
                    self._context_slot_mappings[:, num_target_tokens:num_context].fill_(
                        df_mod.PAD_SLOT_ID
                    )
                elif num_target_tokens > num_context:
                    self._precompute_context_kv(num_context, num_target_tokens)
            else:
                self._prepare_graph_replay(
                    input_batch,
                    batch_desc.num_reqs,
                    last_hidden_states,
                    aux_hidden_states,
                    num_rejected,
                    dummy_run,
                )
        else:
            self._store_hidden_states(
                num_target_tokens, last_hidden_states, aux_hidden_states
            )
            self.prepare_context_anchor(
                num_reqs, input_batch.query_start_loc, num_rejected
            )
            self._precompute_context_kv(0, num_target_tokens, dummy_run)

        is_full_cudagraph = batch_desc.cg_mode == CUDAGraphMode.FULL
        if not (is_full_cudagraph and self.supports_decode_metadata_update):
            draft_attn_metadata = self._build_uniform_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                num_query_per_req=self.num_query_per_req,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                step=self.num_query_per_req,
                causal=self._group_causal,
            )
        else:
            self._map_kernel_block_tables()

        self._prepare_eplb_forward(num_query_tokens)

        if is_full_cudagraph:
            assert self.query_cudagraph_manager is not None
            self.query_cudagraph_manager.run_fullgraph(batch_desc)
        else:
            draft_slot_mappings_by_layer = df_mod.build_slot_mappings_by_layer(
                self.block_tables.slot_mappings[:, :num_tokens_padded],
                self.kv_cache_config,
            )
            self._generate_draft(
                num_reqs,
                num_tokens_padded,
                draft_attn_metadata,
                draft_slot_mappings_by_layer,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=batch_desc.cg_mode,
            )

        return self.draft_tokens[:num_reqs]

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Full draft step (captured under CUDA graph): parallel backbone forward
        # then sequential Markov sampling over its hidden state outputs.
        head_hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        if self._sharded_sequential_comm is not None:
            self._sample_sequential_sharded(num_reqs, head_hidden)
        else:
            self._sample_sequential(num_reqs, head_hidden)

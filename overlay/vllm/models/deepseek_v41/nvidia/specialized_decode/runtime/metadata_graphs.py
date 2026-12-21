# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs of the attention metadata builds of FULL decode steps.

A FULL CUDA graph replays the forward only: before every replay the runner
still builds the attention metadata on the host, which refreshes the persistent
buffers the graph reads. For small decode batches that build costs about as
much as the replay. `AttnMetadataCudaGraphs` records, during CUDA graph
capture, the build of every uniform decode batch shape that a FULL decode graph
serves, and replays it on the steps of that shape, returning the metadata
objects captured with it. A step of a shape without a recording builds its
metadata eagerly.

The specialized decode records the builds of its FlashInfer backends; SM80 and
SM90 record those of their own SWA and indexer backends and of the stock
FlashMLA and indexer builders they keep (`DeepseekV41MetadataGraphModelState`).
"""

from collections.abc import Callable, Sequence
import dataclasses
from functools import cache
import os
from typing import Any

import torch

from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.compilation import (
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.logger import init_logger
from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekSparseSWAFlashInferMetadataBuilder,
    DeepseekV4FlashInferSparseMLAMetadataBuilder,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadataBuilder
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadataBuilder
from vllm.v1.attention.backends.mla.sparse_indexer import (
    DeepseekV41SparseIndexerMetadataBuilder,
)
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


@cache
def _recordable_builders() -> frozenset[type]:
    """Builders whose build() of a uniform decode batch launches only
    capture-safe work (no device-to-host reads, no pageable host-to-device
    copies) into persistent buffers, with host arguments set by the batch shape.

    The SM80 and SM90 builders are imported here, not at module load: their
    modules load CuTe DSL kernels, which need `cuda.bindings` and `cutlass`.
    """
    from ...ops.candidate_indexer import CandidateIndexerMetadataBuilder
    from ..ampere.attention import AmpereSWAMetadataBuilder
    from ..ampere.indexer_metadata import AmpereIndexerMetadataBuilder
    from ..hopper.attention import HopperSWAMetadataBuilder
    from ..hopper.indexer_metadata import HopperIndexerMetadataBuilder

    return frozenset(
        {
            AmpereIndexerMetadataBuilder,
            AmpereSWAMetadataBuilder,
            CandidateIndexerMetadataBuilder,
            CompressorMetadataBuilder,
            DeepseekSparseSWAFlashInferMetadataBuilder,
            DeepseekV32IndexerMetadataBuilder,
            DeepseekV41SparseIndexerMetadataBuilder,
            DeepseekV4FlashInferSparseMLAMetadataBuilder,
            DeepseekV4FlashMLAMetadataBuilder,
            HopperIndexerMetadataBuilder,
            HopperSWAMetadataBuilder,
        }
    )


# Recordable builders that only read their block table: on a table that other
# builders clamp in place, they build on branches of their own once those have.
@cache
def _block_table_readers() -> frozenset[type]:
    from ...ops.candidate_indexer import CandidateIndexerMetadataBuilder
    from ..hopper.indexer_metadata import HopperIndexerMetadataBuilder

    return frozenset(
        {
            CandidateIndexerMetadataBuilder,
            DeepseekV41SparseIndexerMetadataBuilder,
            DeepseekV32IndexerMetadataBuilder,
            HopperIndexerMetadataBuilder,
        }
    )

GraphKey = tuple[int, int, int, int]
# A metadata build branch: (KV-cache group index, attention group) pairs.
Branch = list[tuple[int, AttentionGroup]]
# Builds the metadata of the attention groups it is given.
BuildFn = Callable[[list[list[AttentionGroup]]], dict[str, Any]]


class AttnMetadataCudaGraphs:
    """Records attention metadata builds by graph key during CUDA graph
    capture, and replays them.

    Each key is built once eagerly, warming lazy allocations, kernel
    compilation and per-stream library state, then recorded with the metadata
    it returns. The graphs write the builders' buffers at their capture-time
    addresses: every capture releases and records them again.
    """

    def __init__(self, vllm_config: VllmConfig, decode_query_len: int) -> None:
        self._vllm_config = vllm_config
        self._decode_query_len = decode_query_len
        self._graphs: dict[GraphKey, tuple[torch.cuda.CUDAGraph, dict[str, Any]]] = {}
        self._side_streams: list[torch.cuda.Stream] = []
        self._recordable: bool | None = None

    @staticmethod
    def key(input_batch: InputBatch, cudagraph_mode: CUDAGraphMode) -> GraphKey | None:
        """The graph key of a step whose metadata build can be recorded, or None.

        Only FULL steps of uniform decodes qualify; their key fixes every host
        value the build reads. Under adaptive verification (`max_query_len`
        set) the device splits the drafts, so the host query lengths are only
        bounds.
        """
        if (
            cudagraph_mode != CUDAGraphMode.FULL
            or input_batch.has_prefill
            or input_batch.max_query_len is not None
        ):
            return None
        query_lens = input_batch.num_scheduled_tokens[: input_batch.num_reqs]
        if not (query_lens == query_lens[0]).all():
            return None
        return (
            input_batch.num_reqs,
            input_batch.num_reqs_after_padding,
            input_batch.num_tokens,
            input_batch.num_tokens_after_padding,
        )

    def capture_keys(self) -> list[GraphKey]:
        """The keys of the decode steps the FULL decode graphs serve, largest
        first.

        The graphs are the ones `CudaGraphManager` captures, and a step runs
        the smallest graph that holds its requests. Under dynamic speculative
        decoding only the widest query length is recorded; steps of the
        narrower tiers build their metadata eagerly.
        """
        config = self._vllm_config.compilation_config
        query_len = self._decode_query_len
        max_reqs = self._vllm_config.get_decode_cudagraph_query_lens(query_len).get(
            query_len, 0
        )
        graph_reqs = [
            n
            for n, _ in decode_cudagraph_capture_shapes(
                config.decode_cudagraph_capture_request_sizes or (),
                {query_len: max_reqs},
                decode_cudagraph_capture_max_tokens(config),
            )
        ]
        keys: list[GraphKey] = []
        num_reqs = 1
        for padded in graph_reqs:
            keys += [
                (n, padded, n * query_len, padded * query_len)
                for n in range(num_reqs, padded + 1)
            ]
            num_reqs = padded + 1
        return keys[::-1]

    def can_record(self, attn_groups: list[list[AttentionGroup]]) -> bool:
        """Whether every metadata builder of `attn_groups` is recordable."""
        import os as _os
        if _os.environ.get("HOPPER_NO_METAGRAPH"):
            return False
        if self._recordable is None:
            self._recordable = all(
                type(group.get_metadata_builder()) in _recordable_builders()
                for groups in attn_groups
                for group in groups
            )
        return self._recordable

    def _try_build_fused_decode_spec(
        self,
        key: GraphKey,
        input_batch: InputBatch | None,
        block_tables: Sequence[torch.Tensor],
        slot_mappings: torch.Tensor | None,
        attn_groups: list[list[AttentionGroup]],
        warm_meta: dict[str, Any],
    ) -> tuple[Callable[[], None], dict[str, Any]] | None:
        """Build a 1-kernel SM90a `fused_multi_group_decode_meta` capture closure
        replacing the 12-stream `_forked_build` + unused DeepGEMM scheduler calls
        on exact uniform FULL decode batches."""
        if (
            input_batch is None
            or slot_mappings is None
            or os.environ.get("HOPPER_NO_VERIFY_SEAM")
            or os.environ.get("HOPPER_NO_FUSED_META")
            or os.environ.get("HOPPER_NO_IDX_SM90")
        ):
            return None
        num_reqs, num_reqs_padded, num_tokens, num_tokens_padded = key
        if (
            num_reqs <= 0
            or num_reqs != num_reqs_padded
            or num_tokens != num_tokens_padded
            or num_tokens > 64
            or (num_tokens % num_reqs) != 0
        ):
            return None
        q_len = num_tokens // num_reqs
        if not (1 <= q_len <= 8):
            return None
        if self._vllm_config.model_config.max_model_len % 32 != 0:
            return None
        if self._vllm_config.parallel_config.decode_context_parallel_size != 1:
            return None
        if self._vllm_config.parallel_config.prefill_context_parallel_size != 1:
            return None

        from ...quantization import _load_hopper_ext
        from ...ops.candidate_indexer import CandidateIndexerMetadataBuilder
        from ..hopper.attention import HopperSWAMetadataBuilder
        from ..hopper.indexer_metadata import HopperIndexerMetadataBuilder

        seam_ext = _load_hopper_ext("hopper_verify_seam_v1")
        if seam_ext is None or not hasattr(seam_ext, "fused_multi_group_decode_meta"):
            return None

        swa_slots: list[torch.Tensor] = []
        swa_bts: list[torch.Tensor] = []
        swa_replays: list[torch.Tensor | None] = []
        swa_t2rs: list[torch.Tensor | None] = []
        swa_valids: list[torch.Tensor | None] = []
        swa_indices: list[torch.Tensor] = []
        swa_lens: list[torch.Tensor] = []
        swa_windows: list[int] = []
        swa_widths: list[int] = []
        swa_bsizes: list[int] = []
        swa_noncausals: list[int] = []

        ring_bts: list[torch.Tensor] = []
        ring_t2rs: list[torch.Tensor | None] = []
        ring_slots: list[torch.Tensor] = []
        ring_caps: list[int] = []

        comp_slot_ins: list[torch.Tensor] = []
        comp_bts: list[torch.Tensor] = []
        comp_t2rs: list[torch.Tensor | None] = []
        comp_slots: list[torch.Tensor | None] = []
        comp_idx_seqls: list[torch.Tensor | None] = []
        comp_cand_rls: list[torch.Tensor | None] = []
        comp_cand_ris: list[torch.Tensor | None] = []
        comp_ratios: list[int] = []
        comp_bsizes: list[int] = []
        comp_clamps: list[int] = []

        seen_t2r: set[int] = set()
        seen_clamp_bt: set[int] = set()

        def _dedup_t2r(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            ptr = t.data_ptr()
            if ptr in seen_t2r:
                return None
            seen_t2r.add(ptr)
            return t

        for kv_idx, groups in enumerate(attn_groups):
            for group in groups:
                b = group.get_metadata_builder()
                meta = warm_meta[group.layer_names[0]]
                bt = block_tables[kv_idx][:num_reqs_padded]
                sm = slot_mappings[kv_idx][:num_tokens_padded]
                if isinstance(b, HopperSWAMetadataBuilder):
                    if (
                        b.pcp_size != 1
                        or meta.num_prefills != 0
                        or meta.num_decode_tokens != num_tokens_padded
                        or meta.decode_swa_indices.data_ptr()
                        != b.decode_swa_indices.data_ptr()
                    ):
                        logger.info_once(
                            "DeepSeek-V4.1 Hopper fused_meta skip SWA: pcp=%s pref=%s ndt=%s/%s",
                            b.pcp_size,
                            meta.num_prefills,
                            meta.num_decode_tokens,
                            num_tokens_padded,
                        )
                        return None
                    swa_slots.append(sm)
                    swa_bts.append(bt)
                    swa_replays.append(meta.replay_start)
                    swa_t2rs.append(_dedup_t2r(b.token_to_req_indices[:num_tokens_padded]))
                    swa_valids.append(meta.is_valid_token)
                    swa_indices.append(b.decode_swa_indices[:num_tokens_padded])
                    swa_lens.append(b.decode_swa_lens)
                    swa_windows.append(int(b.window_size))
                    swa_widths.append(int(meta.decode_swa_width))
                    swa_bsizes.append(int(b.block_size))
                    swa_noncausals.append(0)
                elif type(b) is CompressorMetadataBuilder:
                    if b.pcp_size != 1:
                        return None
                    ring_bts.append(bt)
                    ring_t2rs.append(_dedup_t2r(b.token_to_req_indices[:num_tokens_padded]))
                    ring_slots.append(meta.slot_mapping)
                    ring_caps.append(int(b.capacity))
                elif type(b) is DeepseekV4FlashMLAMetadataBuilder:
                    if b.pcp_size != 1:
                        return None
                    ratio = int(b.compress_ratio)
                    do_clamp = 0
                    if ratio > 1 and bt.data_ptr() not in seen_clamp_bt:
                        seen_clamp_bt.add(bt.data_ptr())
                        do_clamp = 1
                    comp_slot_ins.append(sm)
                    comp_bts.append(bt)
                    comp_t2rs.append(_dedup_t2r(b.req_id_per_token_buffer[:num_tokens_padded]))
                    comp_slots.append(meta.slot_mapping if ratio > 1 else None)
                    comp_idx_seqls.append(None)
                    comp_cand_rls.append(None)
                    comp_cand_ris.append(None)
                    comp_ratios.append(ratio)
                    comp_bsizes.append(int(b.kv_cache_spec.num_states))
                    comp_clamps.append(do_clamp)
                elif isinstance(
                    b, (HopperIndexerMetadataBuilder, CandidateIndexerMetadataBuilder)
                ):
                    if (
                        b.use_pcp
                        or b.pcp_world_size != 1
                        or b.dcp_world_size != 1
                        or b.use_adaptive_verification
                        or meta.num_prefills != 0
                        or meta.decode is None
                        or meta.decode.indices is not None
                        or meta.decode.requires_padding
                        or int(b.kv_cache_spec.num_states) not in (32, 64)
                    ):
                        logger.info_once(
                            "DeepSeek-V4.1 Hopper fused_meta skip Indexer: cls=%s pref=%s dec=%s ns=%s",
                            type(b).__name__,
                            meta.num_prefills,
                            meta.decode is not None,
                            b.kv_cache_spec.num_states,
                        )
                        return None
                    ratio = int(b.compress_ratio)
                    # Write directly into the EXACT capture-time buffers bound by FULL forward graphs:
                    # - b.decode_seq_lens_buffer[:num_tokens_padded] (L2/L8/L14/L20 dense_mqa_logits)
                    # - b.row_lens[:num_tokens_padded] + b.row_indices[:num_tokens_padded] (L24/28/32/36 CandidateIndexer)
                    seql_buf = b.decode_seq_lens_buffer[:num_tokens_padded]
                    cand_plan = getattr(meta, "candidate", None)
                    cand_rl = b.row_lens[:num_tokens_padded] if cand_plan is not None else None
                    cand_ri = b.row_indices[:num_tokens_padded] if cand_plan is not None else None
                    comp_slot_ins.append(sm)
                    comp_bts.append(bt)
                    comp_t2rs.append(None)
                    comp_slots.append(meta.slot_mapping if ratio > 1 else None)
                    comp_idx_seqls.append(seql_buf)
                    comp_cand_rls.append(cand_rl)
                    comp_cand_ris.append(cand_ri)
                    comp_ratios.append(ratio)
                    comp_bsizes.append(int(b.kv_cache_spec.num_states))
                    comp_clamps.append(0)
                else:
                    logger.info_once(
                        "DeepSeek-V4.1 Hopper fused_meta skip unknown builder: %s",
                        type(b).__name__,
                    )
                    return None

        if len(swa_slots) > 12 or len(ring_bts) > 4 or len(comp_bts) > 4:
            logger.info_once(
                "DeepSeek-V4.1 Hopper fused_meta skip counts: swa=%d ring=%d comp=%d",
                len(swa_slots),
                len(ring_bts),
                len(comp_bts),
            )
            return None

        qsl = input_batch.query_start_loc[: num_reqs_padded + 1]
        seq_lens = input_batch.seq_lens[:num_reqs_padded]
        positions = input_batch.positions[:num_tokens_padded]

        def _run_fused() -> None:
            seam_ext.fused_multi_group_decode_meta(
                qsl,
                seq_lens,
                positions,
                num_reqs_padded,
                num_tokens_padded,
                num_tokens_padded,
                q_len,
                swa_slots,
                swa_bts,
                swa_replays,
                swa_t2rs,
                swa_valids,
                swa_indices,
                swa_lens,
                swa_windows,
                swa_widths,
                swa_bsizes,
                swa_noncausals,
                ring_bts,
                ring_t2rs,
                ring_slots,
                ring_caps,
                comp_slot_ins,
                comp_bts,
                comp_t2rs,
                comp_slots,
                comp_idx_seqls,
                comp_ratios,
                comp_bsizes,
                comp_clamps,
                torch.cuda.current_stream(qsl.device).cuda_stream,
                comp_cand_rls,
                comp_cand_ris,
            )

        logger.info_once(
            "DeepSeek-V4.1 Hopper: 1-kernel fused_multi_group_decode_meta active in meta_cg "
            "(swa=%d, ring=%d, comp=%d, skipped DeepGEMM scheduler)",
            len(swa_slots),
            len(ring_bts),
            len(comp_bts),
        )
        return _run_fused, warm_meta

    def capture(
        self,
        key: GraphKey,
        attn_groups: list[list[AttentionGroup]],
        block_tables: Sequence[torch.Tensor],
        build_fn: BuildFn,
        *,
        input_batch: InputBatch | None = None,
        slot_mappings: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Record the build of `key` in the global CUDA graph pool, which the
        FULL forward graphs and memory profiling use; returns its metadata."""
        warm_meta = self._forked_build(attn_groups, block_tables, build_fn)
        fused = self._try_build_fused_decode_spec(
            key, input_batch, block_tables, slot_mappings, attn_groups, warm_meta
        )
        if fused is not None:
            run_fused, attn_metadata = fused
            # Warmup once eagerly before graph capture.
            run_fused()
            graph = torch.cuda.CUDAGraph()
            with (
                capture_pool(
                    current_platform.get_global_graph_pool(), self._vllm_config
                ) as pool,
                torch.cuda.graph(graph, pool),
            ):
                run_fused()
            self._graphs[key] = (graph, attn_metadata)
            return attn_metadata

        graph = torch.cuda.CUDAGraph()
        with (
            capture_pool(
                current_platform.get_global_graph_pool(), self._vllm_config
            ) as pool,
            torch.cuda.graph(graph, pool),
        ):
            attn_metadata = self._forked_build(attn_groups, block_tables, build_fn)
        self._graphs[key] = (graph, attn_metadata)
        return attn_metadata

    def replay(self, key: GraphKey) -> dict[str, Any] | None:
        """Replay the build of `key` and return its metadata, or None if the
        key was not recorded."""
        entry = self._graphs.get(key)
        if entry is None:
            logger.warning_once(
                "DeepSeek-V4.1: a FULL decode step has no recorded "
                "attention-metadata build; building it eagerly."
            )
            return None
        graph, attn_metadata = entry
        graph.replay()
        for meta in attn_metadata.values():
            plan = getattr(meta, "candidate", None)
            if plan is not None:
                plan.prepared = False
        return attn_metadata

    def _forked_build(
        self,
        attn_groups: list[list[AttentionGroup]],
        block_tables: Sequence[torch.Tensor],
        build_fn: BuildFn,
    ) -> dict[str, Any]:
        """Build the attention groups as concurrent branches on side streams.

        The groups share only read-only inputs, with two exceptions. The sparse
        MLA and compressor builders clamp their block table in place, so the
        groups of one block table storage build on one branch, in serial order;
        the groups that only read the table (`_BLOCK_TABLE_READERS`) then
        build on branches of their own, each started after that branch. And
        the first group that needs the token-to-request map builds it into its
        own buffer, which later groups reuse. Each branch builds its own map;
        the serial build's producer is also the first of its branch to need
        one, so it fills the buffer that the FULL forward graphs read.
        """
        readers_cls = _block_table_readers()
        tables: dict[int, tuple[Branch, Branch]] = {}
        for i, groups in enumerate(attn_groups):
            if groups:
                storage = block_tables[i].untyped_storage().data_ptr()
                writers, readers = tables.setdefault(storage, ([], []))
                for group in groups:
                    reads = type(group.get_metadata_builder()) in readers_cls
                    (readers if reads else writers).append((i, group))
        # Each branch with the index of the branch it starts after, if any.
        branches: list[tuple[Branch, int | None]] = []
        for writers, readers in tables.values():
            after = None
            if writers:
                after = len(branches)
                branches.append((writers, None))
            branches += [([reader], after) for reader in readers]
        if len(branches) < 2:
            return build_fn(attn_groups)
        # Reused, so a warm-up creates per-stream state (e.g. DeepGEMM's) on the
        # streams its capture records.
        while len(self._side_streams) < len(branches):
            self._side_streams.append(torch.cuda.Stream())
        main_stream = current_stream()
        built: dict[str, Any] = {}
        for stream, (branch, after) in zip(self._side_streams, branches):
            stream.wait_stream(
                main_stream if after is None else self._side_streams[after]
            )
            with torch.cuda.stream(stream):
                built.update(
                    build_fn(
                        [
                            [group for j, group in branch if j == i]
                            for i in range(len(attn_groups))
                        ]
                    )
                )
        for stream in self._side_streams[: len(branches)]:
            main_stream.wait_stream(stream)
        # The serial build's layer order.
        return {
            name: built[name]
            for groups in attn_groups
            for group in groups
            for name in group.layer_names
        }

    def release(self) -> None:
        """Drop the recorded builds."""
        self._graphs.clear()
        self._recordable = None

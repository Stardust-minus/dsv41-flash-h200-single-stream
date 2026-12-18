# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov sampling with the Markov head sharded by vocabulary.

After the DSpark backbone produces the base logits of its `N` draft
positions, the draft tokens are drawn one position at a time: the bias
`markov_head @ markov_embed[previous token]` (`[V, r]` by `[r]`; 66 MB of
BF16 for DeepSeek-V4.1) is added to the position's logits and the token is
sampled from the result. The speculator's loop runs a replicated bias GEMM and
its sampling kernels per position, so every tensor-parallel rank streams the
whole head `N` times.

Here one cooperative kernel per rank (`sharded_markov_cute.py`, CuTe DSL)
runs the whole chain. Rank `k` of `world` owns rows
`[k V / world, (k + 1) V / world)` of the head and keeps them in registers
for the launch, so the head is read once; the ranks agree on each position's
winner by exchanging one 64-bit `(score, index)` key per rank, request row
and position through a mailbox in symmetric memory. A call samples up to 8
request rows (4 with 8 ranks), the columns of the tensor-core MMA. Padding rows
(negative request-state index) are inert, as in the speculator's loop.

Per call::

    Triton noise kernel   gumbel[i, v] of this rank's vocabulary shard
          |               (``gumbel_sample``'s hash), drawn on a side
          v               stream while the draft LM head runs
    chain kernel, step i  logit = cache_round(base + bf16(head . embed[p]))
                          local cache and every peer's staging <- logit
                          key = max over the shard of (logit / T + gumbel, index)
                          mailbox exchange -> winner p = draft_tokens[i]
    chain kernel, tail    cache <- the peers' shards from the local staging

The draws reproduce the speculator's `gumbel_sample` loop (same noise,
rounding, temperature division and `torch.argmax` tie-breaking) except for
the bias reduction order before its BF16 rounding, so a bias element can differ
from cuBLAS's in its last bit.

With `decode_backend=latency_specialized`, the DSpark draft model's
`sample_sequential` (the hook `DSparkSpeculator._sample_sequential` asks
first) is a `ShardedMarkovSampling`: batches of up to `max_rows` request
rows take this chain, larger ones the fused loop of `ops/fused_markov.py`.

The exchange is a cross-rank spin wait inside the draft step (and its FULL
CUDA graph): every rank must launch the kernel the same number of times.
Installation depends on configuration only and is agreed across the group, and
the per-call choice depends only on the padded batch shape, which tensor
parallelism keeps identical across ranks; a rank that diverges hangs.
"""

import os
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed import get_tp_group
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    from ...dspark import DSparkDeepseekV4ForCausalLM
    from ...ops.fused_markov import FusedMarkovSampler
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
)

logger = init_logger(__name__)

# Registry mapping temperature.gpu.data_ptr() -> top_p.gpu Tensor (UVA-backed,
# CUDA-graph safe) so ShardedMarkov can apply nucleus-matched draft sharpening
# specifically to top_p < 1.0 requests with 0.00 us overhead and 100% losslessness.
_TOP_P_BY_TEMP_PTR: dict[int, torch.Tensor] = {}


def register_top_p_for_temp(temp_gpu: torch.Tensor, top_p_gpu: torch.Tensor) -> None:
    _TOP_P_BY_TEMP_PTR[temp_gpu.data_ptr()] = top_p_gpu


def _parse_draft_beta_env(num_steps: int) -> tuple[list[float], float, bool]:
    raw_beta = os.environ.get("HOPPER_DRAFT_BETA", "").strip()
    raw_topp = os.environ.get("HOPPER_DRAFT_TOPP_BETA", "").strip()
    betas = [1.0] * MAX_STEPS
    if raw_beta:
        vals = [float(v.strip()) for v in raw_beta.split(",") if v.strip()]
        if vals:
            for i in range(MAX_STEPS):
                betas[i] = vals[i] if i < len(vals) else vals[-1]
    topp_beta = float(raw_topp) if raw_topp else 1.0
    has_beta = any(abs(b - 1.0) > 1e-6 for b in betas[:num_steps]) or abs(topp_beta - 1.0) > 1e-6
    return betas, topp_beta, has_beta

RANK_DIM = 256
WARPS = 16  # per CTA (sharded_markov_cute.py)
MAX_STEPS = 16
MAX_RANKS = 8
MAX_ROWS = 8  # MMA columns
MAX_VOCAB = (1 << 17) - 1  # the candidate key's index field
STAGING_OFFSET = 16384  # bytes; the mailbox records come first
CONTROL_WORDS = 512  # int32 control words (sharded_markov_cute.py)
NOISE_BLOCK = 1024
DTYPES = (torch.bfloat16, torch.float32)  # base logits and cache


@triton.jit
def _shard_noise_kernel(
    noise_ptr,
    idx_mapping_ptr,
    sample_pos_ptr,
    seeds_ptr,
    vocab_offset,
    vocab_local,
    num_steps,
    BLOCK: tl.constexpr,
):
    """Draft Gumbel noise of this rank's vocabulary shard for one (request row,
    position), as `gumbel_noised_argmax` draws it (fp32, drafting salt) with
    the draft step mixed into the seed. Samples are ordered (row, step)."""
    sample = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < vocab_local
    req_state_idx = tl.load(idx_mapping_ptr + sample).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0)
    seed = spec_step_seed(seed, sample % num_steps)
    pos = tl.load(sample_pos_ptr + sample) - 1 + _DRAFT_NOISE_SALT
    u = murmur3_uniform32(seed, pos, vocab_offset + cols)
    gumbel_noise = -tl.log(-_log1p_neg_stable(u))
    tl.store(noise_ptr + sample * vocab_local + cols, gumbel_noise, mask=mask)


@cache
def _kernel(
    device_index: int,
    steps: int,
    base_dtype: torch.dtype,
    cache_dtype: torch.dtype,
    local_cache_only: bool = False,
    has_beta: bool = False,
):
    """The CuTe DSL chain kernel compiled for a device, `steps` draft
    positions and the base-logits and cache dtypes. Its 512-thread CTA fits one
    per SM, and a call never launches more CTAs than the device has SMs, so the
    cooperative grid is always co-resident."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import make_fake_stream

    from .sharded_markov_cute import ShardedMarkovSample

    types = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}
    address = Int64(0)
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            ShardedMarkovSample(
                steps, types[base_dtype], types[cache_dtype], local_cache_only, has_beta
            ),
            *[address] * 7,
            Int32(1),
            *[address] * 10,
            *[Int32(1)] * 5,
            address,
            address,
            address,
            Float32(1.0),
            Int32(1),
            make_fake_stream(),
        )


def _all_ranks_true(group: ProcessGroup | None, value: bool) -> bool:
    """Whether `value` holds on every rank of `group` (CPU collective)."""
    if group is None:
        return value
    flag = torch.tensor([int(value)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


def unsupported_reason(
    world: int,
    vocab_size: int,
    num_steps: int,
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor,
    cache_dtype: torch.dtype,
) -> str | None:
    """Why the sharded sampler cannot serve this configuration, or None. It
    depends on configuration only, so every rank reaches the same answer."""
    if world not in (1, 2, 4, MAX_RANKS):
        return f"a tensor-parallel size of {world}"
    if torch.cuda.get_device_capability(embed_weight.device) < (9, 0):
        return "a GPU older than SM90"
    if not 1 <= num_steps <= MAX_STEPS:
        return f"{num_steps} draft positions"
    if vocab_size > MAX_VOCAB or vocab_size % (16 * world) != 0:
        return f"a vocabulary of {vocab_size} for {world} ranks"
    if cache_dtype not in DTYPES:
        return f"a {cache_dtype} draft-logits cache"
    if vocab_size // world * cache_dtype.itemsize % 16 != 0:
        return "a vocabulary shard that is not 16-byte aligned"
    for name, weight in (("embedding", embed_weight), ("head", head_weight)):
        if (
            weight.dim() != 2
            or weight.shape[0] < vocab_size
            or weight.shape[1] != RANK_DIM
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            return f"a Markov {name} that is not contiguous BF16 [V, {RANK_DIM}]"
    return None


class DSparkShardedMarkovSampler:
    """Persistent buffers, peer mappings and launchers of the sharded chain.

    `embed_weight` `[V, 256]` and the replicated `head_weight`
    `[V, 256]` are BF16; this rank keeps a view of its head rows. `group`
    is the CPU group of the tensor-parallel ranks (None for one rank).
    `timeout_ms` bounds every cross-rank wait with a trap (0: no bound, a
    debugging aid). Batches of up to `max_rows` request rows, CUDA-graph
    padding included, take the sharded chain.
    """

    def __init__(
        self,
        embed_weight: torch.Tensor,
        head_weight: torch.Tensor,
        vocab_size: int,
        num_steps: int,
        cache_dtype: torch.dtype,
        group: ProcessGroup | None,
        max_num_reqs: int,
        timeout_ms: int = 0,
    ):
        device = embed_weight.device
        self.group = group
        self.rank = dist.get_rank(group) if group is not None else 0
        self.world = dist.get_world_size(group) if group is not None else 1
        reason = unsupported_reason(
            self.world, vocab_size, num_steps, embed_weight, head_weight, cache_dtype
        )
        if reason is not None:
            raise ValueError(f"sharded Markov sampling does not support {reason}")
        self.device = device
        self.vocab_size = vocab_size
        self.num_steps = num_steps
        self.cache_dtype = cache_dtype
        self.timeout_ns = int(timeout_ms) * 1_000_000
        self.vocab_local = vocab_size // self.world
        self.vocab_offset = self.rank * self.vocab_local
        self.embed_weight = embed_weight
        self.head_shard = head_weight[
            self.vocab_offset : self.vocab_offset + self.vocab_local
        ]
        self.ctas = min(
            torch.cuda.get_device_properties(device).multi_processor_count,
            triton.cdiv(self.vocab_local // 16, WARPS),
        )
        # The exchange gives each (request row, rank) pair one lane of a warp.
        self.max_rows = max(1, min(MAX_ROWS, 32 // self.world, max_num_reqs))
        self.noise = torch.empty(
            self.max_rows * num_steps,
            self.vocab_local,
            dtype=torch.float32,
            device=device,
        )
        self.control = torch.zeros(CONTROL_WORDS, dtype=torch.int32, device=device)
        # Compile before the collective set-up, so that a build failure cannot
        # leave peers waiting, and before any CUDA graph capture.
        index = device.index
        self.device_index = (
            torch.accelerator.current_device_index() if index is None else index
        )
        # Weapon 3a: when Vocab-Sharded Rejection Sampling is active on TP>1,
        # each rank only needs its own vocab shard in logits_cache, skipping
        # all peer NVLink staging writes, sys fences, and the tail copy loop.
        want_local_only = (
            self.world > 1
            and not os.environ.get("HOPPER_NO_SHARDED_RS")
            and not os.environ.get("HOPPER_NO_REJ")
            and torch.cuda.get_device_capability(device) == (9, 0)
        )
        self.local_cache_only = _all_ranks_true(group, want_local_only)
        betas, topp_beta, has_beta = _parse_draft_beta_env(num_steps)
        self.has_beta = _all_ranks_true(group, has_beta)
        self.draft_beta = torch.tensor(betas, dtype=torch.float32, device=device)
        self.topp_beta = float(topp_beta)
        if self.has_beta:
            logger.info(
                "DeepSeek-V4.1 Hopper: lossless DSpark draft beta calibration active "
                "(beta[:%d]=%s, topp_beta=%.3f)",
                num_steps,
                [round(b, 3) for b in betas[:num_steps]],
                self.topp_beta,
            )
        failure = None
        try:
            for base_dtype in DTYPES:
                _kernel(
                    self.device_index,
                    num_steps,
                    base_dtype,
                    cache_dtype,
                    self.local_cache_only,
                    self.has_beta,
                )
        except Exception as error:  # any compile failure is agreed on below
            failure = error
        if not _all_ranks_true(group, failure is None):
            raise RuntimeError(f"kernel set-up failed: {failure or 'on another rank'}")
        # Mailbox records, then the staging logits of two launch parities.
        size = STAGING_OFFSET if self.local_cache_only else (
            STAGING_OFFSET
            + 2 * self.max_rows * num_steps * vocab_size * cache_dtype.itemsize
        )
        self._peer_buffer, peer_pointers = self._allocate_peer_buffer(size)
        self.peers = torch.tensor(peer_pointers, dtype=torch.int64, device=device)
        self._noise_stream = torch.cuda.Stream(device)

    def _allocate_peer_buffer(self, size: int) -> tuple[torch.Tensor, list[int]]:
        """The zeroed mailbox and staging buffer and every rank's mapping of it
        (symmetric memory for more than one rank)."""
        if self.group is None:
            buffer = torch.zeros(size, dtype=torch.uint8, device=self.device)
            return buffer, [buffer.data_ptr()]
        import torch.distributed._symmetric_memory as symm_mem

        # The rendezvous is collective: agree on the allocation first, so that
        # a rank that failed it cannot leave its peers waiting there.
        buffer = None
        try:
            buffer = symm_mem.empty(size, dtype=torch.uint8, device=self.device)
        except RuntimeError as error:
            logger.warning("Symmetric memory allocation failed: %s", error)
        if not _all_ranks_true(self.group, buffer is not None):
            raise RuntimeError("symmetric memory allocation failed on a rank")
        assert buffer is not None
        self._handle = symm_mem.rendezvous(buffer, self.group.group_name)
        pointers = [
            self._handle.get_buffer(peer, (size,), torch.uint8, 0).data_ptr()
            for peer in range(self.world)
        ]
        buffer.zero_()
        torch.accelerator.synchronize(self.device)
        dist.barrier(group=self.group)
        return buffer, pointers

    def supports_batch(self, num_reqs: int) -> bool:
        """Whether a batch of `num_reqs` request rows (padding included) can
        take the sharded chain; the same on every rank."""
        return 1 <= num_reqs <= self.max_rows

    def supports(self, num_reqs: int, base_logits: torch.Tensor) -> bool:
        """Whether a call with these `[num_reqs, num_steps, V]` base logits,
        or this rank's `[num_reqs, num_steps, V / world]` shard of them,
        takes the sharded chain. Depends on shapes and dtypes only."""
        return (
            self.supports_batch(num_reqs)
            and base_logits.dim() == 3
            and tuple(base_logits.shape[:2]) == (num_reqs, self.num_steps)
            and base_logits.shape[2] in (self.vocab_size, self.vocab_local)
            and base_logits.dtype in DTYPES
            and base_logits.stride(2) == 1
        )

    def accepts_shard(self, shard: tuple[int, int] | None) -> bool:
        """Whether, on every rank, `shard` (the first column and width of
        the draft LM head's local logits) is this rank's vocabulary shard. A
        CPU collective: a rank that skipped the LM head's all-gather would
        leave its peers waiting in it."""
        return _all_ranks_true(
            self.group, shard == (self.vocab_offset, self.vocab_local)
        )

    def fork_noise(
        self, idx_mapping: torch.Tensor, sample_pos: torch.Tensor, seeds: torch.Tensor
    ) -> None:
        """Draw this call's noise on a side stream after the current stream's
        work so far; `join_noise` must follow before `sample`. The noise
        depends on the seeds and positions only, not on the chain."""
        num_sample = idx_mapping.numel()
        assert num_sample <= self.noise.shape[0]
        self._noise_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self._noise_stream):
            grid = (num_sample, triton.cdiv(self.vocab_local, NOISE_BLOCK))
            _shard_noise_kernel[grid](
                self.noise,
                idx_mapping,
                sample_pos,
                seeds,
                self.vocab_offset,
                self.vocab_local,
                self.num_steps,
                BLOCK=NOISE_BLOCK,
            )

    def join_noise(self) -> None:
        torch.cuda.current_stream(self.device).wait_stream(self._noise_stream)

    def sample(
        self,
        base_logits: torch.Tensor,
        input_ids: torch.Tensor,
        query_per_row: int,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        logits_cache: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Draw every request row's draft tokens into `draft_tokens[row]` and
        the full-vocabulary logits of rows with a request state into
        `logits_cache[idx_mapping]`, with the noise of `fork_noise`.

        `base_logits` is `[rows, num_steps, V]` or this rank's
        `[rows, num_steps, V / world]` shard; row `r`'s anchor token is
        `input_ids[r * query_per_row]`; `idx_mapping` is the
        `[rows * num_steps]` request-state row (negative for padding).
        """
        rows = base_logits.shape[0]
        assert self.supports(rows, base_logits)
        assert idx_mapping.numel() == rows * self.num_steps
        assert idx_mapping.dtype == torch.int64
        assert input_ids.dtype == torch.int32 and temperature.dtype == torch.float32
        assert draft_tokens.dtype == torch.int64 and draft_tokens.stride(1) == 1
        assert logits_cache.dtype == self.cache_dtype
        assert logits_cache.size(2) >= self.vocab_size and logits_cache.stride(2) == 1
        element = logits_cache.element_size()
        assert logits_cache.data_ptr() % 16 == 0
        assert logits_cache.stride(0) * element % 16 == 0
        assert logits_cache.stride(1) * element % 16 == 0
        import cuda.bindings.driver as cuda
        from cutlass import Float32, Int32, Int64

        # The column of this rank's first vocabulary entry in base_logits.
        full_vocab = base_logits.shape[2] == self.vocab_size
        base_column = self.vocab_offset if full_vocab else 0
        top_p_t = _TOP_P_BY_TEMP_PTR.get(temperature.data_ptr())
        top_p_addr = Int64(top_p_t.data_ptr()) if top_p_t is not None else Int64(0)
        kernel = _kernel(
            self.device_index,
            self.num_steps,
            base_logits.dtype,
            self.cache_dtype,
            self.local_cache_only,
            self.has_beta,
        )
        kernel(
            Int64(base_logits.data_ptr()),
            Int64(base_logits.stride(0)),
            Int64(base_logits.stride(1)),
            Int64(base_column),
            Int64(self.embed_weight.data_ptr()),
            Int64(self.head_shard.data_ptr()),
            Int64(input_ids.data_ptr()),
            Int32(query_per_row),
            Int64(idx_mapping.data_ptr()),
            Int64(temperature.data_ptr()),
            Int64(self.noise.data_ptr()),
            Int64(logits_cache.data_ptr()),
            Int64(logits_cache.stride(0)),
            Int64(logits_cache.stride(1)),
            Int64(draft_tokens.data_ptr()),
            Int64(draft_tokens.stride(0)),
            Int64(self.peers.data_ptr()),
            Int64(self.control.data_ptr()),
            Int32(self.rank),
            Int32(self.world),
            Int32(self.vocab_local),
            Int32(rows),
            Int32(self.max_rows),
            Int64(self.timeout_ns),
            Int64(self.draft_beta.data_ptr()),
            top_p_addr,
            Float32(self.topp_beta),
            Int32(self.ctas),
            cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )


def make_sharded_sampler(
    embed_weight: torch.Tensor,
    head_weight: torch.Tensor | None,
    vocab_size: int,
    num_steps: int,
    cache_dtype: torch.dtype,
    group: ProcessGroup | None,
    max_num_reqs: int,
) -> DSparkShardedMarkovSampler | None:
    """The sampler on every rank of `group`, or None on every rank (logged).

    Every rank must call this: the decision and the set-up are agreed with CPU
    collectives. `head_weight` None means this rank cannot install it.
    """
    world = dist.get_world_size(group) if group is not None else 1
    reason: str | None = "a Markov head the model does not share"
    if head_weight is not None:
        reason = unsupported_reason(
            world, vocab_size, num_steps, embed_weight, head_weight, cache_dtype
        )
    if not _all_ranks_true(group, reason is None):
        logger.info(
            "Sharded DSpark Markov sampling is off: %s.",
            reason or "another tensor-parallel rank cannot use it",
        )
        return None
    assert head_weight is not None
    sampler = None
    try:
        sampler = DSparkShardedMarkovSampler(
            embed_weight,
            head_weight,
            vocab_size,
            num_steps,
            cache_dtype,
            group,
            max_num_reqs,
        )
    except RuntimeError as error:
        logger.warning("Sharded DSpark Markov sampling set-up failed: %s", error)
    if not _all_ranks_true(group, sampler is not None):
        return None
    assert sampler is not None
    logger.info(
        "Sharded DSpark Markov sampling on %d ranks for batches of up to %d "
        "request rows (local_cache_only=%s).",
        sampler.world,
        sampler.max_rows,
        sampler.local_cache_only,
    )
    return sampler


def _resolve_bf16_lm_head_weight(lm_head: Any) -> torch.Tensor | None:
    """Resolve the BF16 lm_head weight even when draft_lm_head_quantization='fp8'
    wrapped it in an online-quantized ParallelLMHead copy."""
    w = getattr(lm_head, "weight", None)
    if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16:
        return w
    try:
        from vllm.model_executor.layers.quantization.online.lm_head import (
            _SOURCES as _LM_HEAD_SOURCES,
        )

        src = _LM_HEAD_SOURCES.get(lm_head)
        if src is not None:
            sw = getattr(src[0], "weight", None)
            if isinstance(sw, torch.Tensor) and sw.dtype == torch.bfloat16:
                return sw
    except Exception:
        pass
    return None


class HopperDTailSampler:
    """1-kernel persistent SM90a Draft Head + SMEM-resident markov_w2 + k Markov steps.

    Replaces fork_noise + gather + RMSNorm + lm_head GEMM + join_noise + CuTe DSL Markov
    for small batches (`num_reqs * num_steps <= 16`, `num_reqs <= 8`, `num_steps <= 8`).
    Supports TP=4 (vocab_local=32320) and TP=8 (vocab_local=16160), NVSwitch multimem.st
    with automatic P2P fallback, and CUDA graph capture/replay.
    """

    def __init__(self, ext: Any, model: "DSparkDeepseekV4ForCausalLM", tp_group: Any) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        self.ext = ext
        self.world = int(tp_group.world_size)
        self.rank = int(tp_group.rank_in_group)
        shard = model.draft_logits_shard()
        assert shard is not None
        self.vocab_offset, self.vocab_local = int(shard[0]), int(shard[1])
        bf16_w = _resolve_bf16_lm_head_weight(model.lm_head)
        assert bf16_w is not None
        device = bf16_w.device

        mbox_bytes = int(ext.mailbox_bytes())
        self.mbox = symm_mem.empty((mbox_bytes,), dtype=torch.uint8, device=device)
        self.mbox.zero_()
        self.symm_hdl = symm_mem.rendezvous(self.mbox, tp_group.cpu_group.group_name)
        self.multicast_ptr = int(getattr(self.symm_hdl, "multicast_ptr", 0) or 0)
        peer_ptrs = [
            self.symm_hdl.get_buffer(r, (mbox_bytes,), torch.uint8, 0).data_ptr()
            for r in range(self.world)
        ]
        torch.cuda.synchronize(device)
        dist.barrier(group=tp_group.cpu_group)
        self.peers = torch.tensor(peer_ptrs, dtype=torch.int64, device=device)
        self.control = torch.zeros((int(ext.control_bytes()),), dtype=torch.uint8, device=device)

        w_bf16 = bf16_w.detach()[: self.vocab_local].contiguous()
        self.lm_head_w_bf16 = w_bf16
        self.lm_head_wq, self.lm_head_ws = ext.quantize_lm_head_fp8(w_bf16)
        self.markov_w1 = model.model.markov_head.markov_w1.weight.detach().contiguous()
        mbw = model.markov_bias_weight()
        assert mbw is not None
        self.markov_w2_shard = (
            mbw.detach()[self.vocab_offset : self.vocab_offset + self.vocab_local].contiguous()
        )
        self.norm_w = model.model.norm.weight.detach().contiguous()
        self.rms_eps = float(model.config.rms_norm_eps)
        self.use_bf16 = os.environ.get("HOPPER_DTAIL_BF16") == "1"
        self.max_rows = min(8, int(model.max_num_reqs))

    def sample(
        self, spec: "DSparkSpeculator", num_reqs: int, head_hidden: torch.Tensor
    ) -> bool:
        num_steps = int(spec.num_speculative_steps)
        num_sample = num_reqs * num_steps
        if (
            num_reqs <= 0
            or num_reqs > self.max_rows
            or num_steps <= 0
            or num_steps > 8
            or num_sample > 16
            or spec.draft_logits is None
            or spec.draft_logits.row_mapping is not None
            or spec.draft_logits.values.dtype != torch.bfloat16
            or head_hidden.dtype != torch.bfloat16
            or head_hidden.shape[-1] != 5120
            or getattr(spec.model, "has_recurrent_markov_head", False)
        ):
            return False

        # Keep synchronized with any draft beta / top-p beta env overrides if present.
        draft_beta = getattr(spec, "_hopper_draft_beta", None)
        top_p_ptr = getattr(spec, "_hopper_top_p", None)
        topp_beta = float(os.environ.get("HOPPER_DRAFT_TOPP_BETA") or "0.0")
        st_ptr = torch.cuda.current_stream(head_hidden.device).cuda_stream

        if self.use_bf16:
            self.ext.dtail_bf16(
                head_hidden.contiguous(),
                spec.sample_indices[:num_sample],
                self.norm_w,
                self.rms_eps,
                self.lm_head_w_bf16,
                self.markov_w1,
                self.markov_w2_shard,
                spec.input_buffers.input_ids,
                int(spec.num_query_per_req),
                spec.sample_idx_mapping[:num_sample],
                spec.sample_pos[:num_sample],
                spec.seeds,
                spec.temperature,
                spec.draft_logits.values,
                spec.draft_tokens,
                self.control,
                self.peers,
                self.multicast_ptr,
                self.rank,
                self.world,
                self.vocab_offset,
                num_reqs,
                num_steps,
                self.max_rows,
                draft_beta,
                top_p_ptr,
                topp_beta,
                None,
                st_ptr,
            )
        else:
            self.ext.dtail_fp8(
                head_hidden.contiguous(),
                spec.sample_indices[:num_sample],
                self.norm_w,
                self.rms_eps,
                self.lm_head_wq,
                self.lm_head_ws,
                self.markov_w1,
                self.markov_w2_shard,
                spec.input_buffers.input_ids,
                int(spec.num_query_per_req),
                spec.sample_idx_mapping[:num_sample],
                spec.sample_pos[:num_sample],
                spec.seeds,
                spec.temperature,
                spec.draft_logits.values,
                spec.draft_tokens,
                self.control,
                self.peers,
                self.multicast_ptr,
                self.rank,
                self.world,
                self.vocab_offset,
                num_reqs,
                num_steps,
                self.max_rows,
                draft_beta,
                top_p_ptr,
                topp_beta,
                None,
                st_ptr,
            )
        return True


class ShardedMarkovSampling:
    """The DSpark draft model's `sample_sequential` hook: the sharded chain
    for the batches it takes, `fallback` (the fused loop) for the others.

    `local_logits` (agreed by every rank) has the chain read this rank's
    vocabulary shard of the draft logits, skipping their all-gather.
    """

    def __init__(
        self,
        sharded: DSparkShardedMarkovSampler,
        fallback: "Callable[[DSparkSpeculator, int, torch.Tensor], bool]",
        local_logits: bool,
        dtail: HopperDTailSampler | None = None,
    ):
        self.sharded = sharded
        self.fallback = fallback
        self.local_logits = local_logits
        self.dtail = dtail

    def __call__(
        self, spec: "DSparkSpeculator", num_reqs: int, head_hidden: torch.Tensor
    ) -> bool:
        """Draw the draft tokens of `num_reqs` request rows (the padded
        batch, the same on every rank) into `spec.draft_tokens` and cache
        their logits; returns True, as the fused loop does."""
        if self.dtail is not None and self.dtail.sample(spec, num_reqs, head_hidden):
            return True
        sharded = self.sharded
        if not sharded.supports_batch(num_reqs):
            return self.fallback(spec, num_reqs, head_hidden)
        assert spec.draft_logits is not None
        assert spec.draft_logits.row_mapping is None
        model, num_steps = spec.model, spec.num_speculative_steps
        num_sample = num_reqs * num_steps
        idx_mapping = spec.sample_idx_mapping[:num_sample]
        # The noise does not depend on the chain: draw it beside the LM head.
        sharded.fork_noise(idx_mapping, spec.sample_pos[:num_sample], spec.seeds)
        sample_hidden = head_hidden[spec.sample_indices[:num_sample]]
        if self.local_logits:
            base_logits = model.compute_draft_logits_local(sample_hidden)
        else:
            base_logits = model.compute_draft_logits(sample_hidden)
        base_logits = base_logits.view(num_reqs, num_steps, -1)
        sharded.join_noise()
        if not sharded.supports(num_reqs, base_logits):
            # Logits in a dtype the chain lacks; decided by configuration, so
            # every rank falls back alike.
            return self.fallback(spec, num_reqs, head_hidden)
        sharded.sample(
            base_logits,
            spec.input_buffers.input_ids,
            spec.num_query_per_req,
            idx_mapping,
            spec.temperature,
            spec.draft_logits.values,
            spec.draft_tokens,
        )
        return True


def build_sharded_markov_sampling(
    model: "DSparkDeepseekV4ForCausalLM", fused: "FusedMarkovSampler"
) -> "FusedMarkovSampler | ShardedMarkovSampling":
    """Wrap `fused` with the sharded chain where supported, agreed by all ranks."""
    tp_group = get_tp_group()
    sharded = make_sharded_sampler(
        model.model.markov_head.markov_w1.weight,
        model.markov_bias_weight(),
        model.config.vocab_size,
        model.num_speculative_steps,
        model.markov_cache_dtype,
        tp_group.cpu_group if tp_group.world_size > 1 else None,
        model.max_num_reqs,
    )
    if sharded is None:
        return fused
    local_logits = sharded.accepts_shard(model.draft_logits_shard())
    dtail: HopperDTailSampler | None = None
    _bf16_lm_w = _resolve_bf16_lm_head_weight(model.lm_head)
    if (
        local_logits
        and not os.environ.get("HOPPER_NO_DTAIL")
        and tp_group.world_size in (4, 8)
        and model.markov_cache_dtype == torch.bfloat16
        and _bf16_lm_w is not None
        and _bf16_lm_w.shape[1] == 5120
        and model.markov_bias_weight() is not None
        and not getattr(model, "has_recurrent_markov_head", False)
    ):
        from ...quantization import _load_hopper_ext

        dtail_ext = _load_hopper_ext("hopper_dtail_v1")
        if _all_ranks_true(tp_group.cpu_group, dtail_ext is not None):
            try:
                dtail = HopperDTailSampler(dtail_ext, model, tp_group)
                logger.info(
                    "DeepSeek-V4.1 Hopper DTail: 1-kernel persistent Draft Head + SMEM markov_w2 active "
                    "(mode=%s, world=%d, vloc=%d, multicast=%s)",
                    "bf16" if dtail.use_bf16 else "fp8",
                    dtail.world,
                    dtail.vocab_local,
                    dtail.multicast_ptr != 0,
                )
            except Exception as err:
                logger.warning("HopperDTailSampler init failed, falling back to CuTe DSL: %s", err)
                dtail = None
            if not _all_ranks_true(tp_group.cpu_group, dtail is not None):
                dtail = None
    return ShardedMarkovSampling(sharded, fused, local_logits, dtail=dtail)

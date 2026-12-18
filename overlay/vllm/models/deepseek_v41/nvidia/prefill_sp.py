# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sequester AG (adapted from Sequester-AG/ds41h ds41h/prefill_sp.py,
# Apache-2.0; see NOTICE)
# Adapted for vLLM v0.35.0 + H200 SXM (fuse_mhc_all_reduce, TP=4 & TP=8,
# Engram column_gathers, aux_hidden_state_layers, replay num_padded).
"""Lossless eager-prefill sequence parallelism (SP) for DeepSeek-V4.1 full-row layers.

During eager prefill (T >= HOPPER_PREFILL_SP_MIN_T, default 2048; never active in
CUDA graphs or decode), splits the per-token replicated work across TP ranks:
  - Both mHC boundaries (post-map, 24-mix GEMV, Sinkhorn, collapse, RMSNorm) -> 1/TP rows
  - Replicated attention input projections (fused_wqa_wkv, compressor wkv|wgate,
    indexer weights_proj, q/kv RMSNorm) -> 1/TP rows, then AllGather
  - Engram wkv (AllToAll column->row) + _post_wkv -> 1/TP rows
  - Attention & FFN/MoE run TP-parallel on all T rows, reduce-scattered back to 1/TP rows
  - Hand-off directly into DecoderReplayLayers (SP cut) avoids gathering [T, 4, 5120]

100% lossless: every per-row op runs the exact same kernel on 1/TP rows; only
GEMM M-tiling and NCCL reduction order differ.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, cast

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
from vllm.forward_context import (
    get_forward_context,
    in_piecewise_cudagraph,
    override_forward_context,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

SP_MIN_T = max(64, int(os.environ.get("HOPPER_PREFILL_SP_MIN_T") or "2048"))
_CHUNKS_ENV = max(1, int(os.environ.get("HOPPER_PREFILL_SP_CHUNKS") or "1"))
_OVERLAP_ENV = (os.environ.get("HOPPER_PREFILL_SP_OVERLAP") or "0") not in ("0", "")
_SP_CUT_ENV = (os.environ.get("HOPPER_PREFILL_SP_CUT") or "1") not in ("0", "")
_NORM_LOCAL = (os.environ.get("HOPPER_PREFILL_SP_NORM_LOCAL") or "1") not in ("0", "")

_CUT_STATE: list[dict[str, Any] | None] = [None]
_COMM_STREAM: list[torch.cuda.Stream | None] = [None]
_LOGGED: set[str] = set()


def _enabled() -> bool:
    return not os.environ.get("HOPPER_NO_PREFILL_SP")


def _log_once(key: str, msg: str, *args: Any) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


@contextlib.contextmanager
def _set_attr(obj: Any, name: str, value: Any):
    had = name in obj.__dict__
    old = obj.__dict__.get(name)
    obj.__dict__[name] = value
    try:
        yield
    finally:
        if had:
            obj.__dict__[name] = old
        else:
            obj.__dict__.pop(name, None)


class _Chunk:
    __slots__ = ("g0", "c", "rem", "l0", "n", "lo", "body", "g1")

    def __init__(
        self, g0: int, c: int, rem: int, l0: int, rank: int, world: int
    ) -> None:
        self.g0, self.c, self.rem, self.l0 = g0, c, rem, l0
        self.n = c + rem
        self.lo = g0 + rank * c
        self.body = g0 + world * c
        self.g1 = self.body + rem


class _Rows:
    """Row split across TP ranks into K chunks with optional comm-stream overlap."""

    def __init__(self, T: int, K: int = 1, overlap: bool = False) -> None:
        g = get_tp_group()
        self.world = W = g.world_size
        self.rank = g.rank_in_group
        self.comm = g.device_communicator.pynccl_comm
        self._sxm_comm = None
        if os.environ.get("HOPPER_USE_SXM_PREFILL_COMM") == "1" and W in (4, 8):
            try:
                from .prefill_comm import get_sxm_prefill_comm

                self._sxm_comm = get_sxm_prefill_comm()
                if self._sxm_comm is not None:
                    self.comm = self._sxm_comm
                    _log_once(
                        "sxm_comm",
                        "DeepSeek-V4.1 Hopper Prefill SP: SxmPrefillComm enabled (W=%d)",
                        W,
                    )
            except Exception as exc:
                _log_once(
                    "sxm_comm_err",
                    "DeepSeek-V4.1 Hopper Prefill SP: SxmPrefillComm unavailable (%s), using NCCL",
                    exc,
                )
        self.T = T
        q = T // (W * K)
        if q == 0:
            K = 1
            q = T // W
        self.K = K
        self.chunks: list[_Chunk] = []
        g0 = l0 = 0
        for k in range(K):
            L = W * q if k < K - 1 else T - g0
            c = L // W
            ch = _Chunk(g0, c, L - W * c, l0, self.rank, W)
            self.chunks.append(ch)
            g0 += L
            l0 += ch.n
        self.n = l0
        self.overlap = overlap
        self.cs: torch.cuda.Stream | None = None
        self._keep: list[tuple[torch.cuda.Event, tuple[Any, ...]]] = []
        if overlap:
            if _COMM_STREAM[0] is None:
                _COMM_STREAM[0] = torch.cuda.Stream()
            self.cs = _COMM_STREAM[0]

    @contextlib.contextmanager
    def _on_comm(self, *tensors: Any):
        if self.cs is None:
            yield None
            return
        main = torch.cuda.current_stream()
        self.cs.wait_stream(main)
        ev = torch.cuda.Event()
        with torch.cuda.stream(self.cs):
            yield ev
            ev.record(self.cs)
        self._keep.append((ev, tensors))

    def wait(self, ev: torch.cuda.Event | None) -> None:
        if ev is not None:
            torch.cuda.current_stream().wait_event(ev)
            self._keep = [(e, t) for e, t in self._keep if e is not ev]

    def drain(self) -> None:
        if self.cs is not None:
            torch.cuda.current_stream().wait_stream(self.cs)
            self._keep.clear()

    def shard(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for ch in self.chunks:
            a = x[ch.lo : ch.lo + ch.c]
            out.append(a if not ch.rem else torch.cat([a, x[ch.body : ch.g1]]))
        return out

    def reduce_scatter(
        self, xp: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        ch = self.chunks[k]
        out = xp.new_empty((ch.n, *xp.shape[1:]))
        with self._on_comm(xp, out) as ev:
            self.comm.reduce_scatter(out[: ch.c], xp[ch.g0 : ch.body])
            if ch.rem:
                out[ch.c :] = tensor_model_parallel_all_reduce(
                    xp[ch.body : ch.g1].contiguous()
                )
        return out, ev

    def all_gather_into(
        self, out: torch.Tensor, xs: torch.Tensor, k: int
    ) -> torch.cuda.Event | None:
        ch = self.chunks[k]
        xs = xs if xs.is_contiguous() else xs.contiguous()
        with self._on_comm(xs, out) as ev:
            self.comm.all_gather(out[ch.g0 : ch.body], xs[: ch.c])
            if ch.rem:
                out[ch.body : ch.g1] = xs[ch.c :]
        return ev

    def all_gather(self, xs_list: list[torch.Tensor]) -> torch.Tensor:
        x0 = xs_list[0]
        out = x0.new_empty((self.T, *x0.shape[1:]))
        for k, xs in enumerate(xs_list):
            self.wait(self.all_gather_into(out, xs, k))
        return out

    def all_gather_tail(self, t: torch.Tensor) -> torch.Tensor:
        t = t.contiguous()
        out = t.new_empty((self.world, *t.shape))
        self.comm.all_gather(out, t)
        return out


def is_eligible(
    model: Any,
    layer_ids: range,
    hidden_states: Any,
    positions: torch.Tensor,
    residual: Any,
    initial_streams: Any = None,
    engram_prefetch: Any = None,
) -> bool:
    if (
        not _enabled()
        or residual is not None
        or initial_streams is not None
        or engram_prefetch is not None
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dim() != 2
    ):
        return False
    T = positions.shape[0]
    if T < SP_MIN_T or hidden_states.shape[0] != T or not hidden_states.is_cuda:
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        if in_piecewise_cudagraph():
            return False
        if not isinstance(get_forward_context().attn_metadata, dict):
            return False
    except Exception:
        return False
    if getattr(model, "use_sequence_parallel", False) or getattr(
        model, "use_native_mega_moe", False
    ):
        return False
    if getattr(model.parallel_config, "prefill_context_parallel_size", 1) > 1:
        return False
    ids = list(layer_ids)
    if not ids or ids[0] != 0 or ids != list(range(ids[0], ids[-1] + 1)):
        return False
    g = get_tp_group()
    if (
        g.world_size < 2
        or g.device_communicator is None
        or g.device_communicator.pynccl_comm is None
        or g.device_communicator.pynccl_comm.disabled
    ):
        return False
    return True


def _proj_local(
    attn: Any, x_s: torch.Tensor, indexer_weights: bool = True
) -> tuple[list[torch.Tensor], torch.Tensor | None, torch.Tensor | None]:
    # x_s is already sharded across TP ranks: call fused_wqa_wkv directly
    # (bypasses shard_fused_wqa_wkv so we do not double-shard).
    qr_kv, _ = attn.fused_wqa_wkv(x_s)
    parts: list[torch.Tensor] = [qr_kv]
    if _NORM_LOCAL:
        qr, qr_scale, kv = attn._split_qkv_and_norm(qr_kv)
        if (
            qr_scale is None
            and isinstance(qr, torch.Tensor)
            and isinstance(kv, torch.Tensor)
        ):
            parts = [qr, kv]
    kv_score = None
    if attn.compressor is not None:
        kv_score = attn.compressor.fused_wkv_wgate(x_s)
    idx_w = None
    if indexer_weights and attn.indexer is not None:
        idx_w, _ = attn.indexer.weights_proj(x_s)
    return parts, kv_score, idx_w


def _projections(
    attn: Any,
    x_list: list[torch.Tensor],
    rows: _Rows,
    indexer_weights: bool = True,
):
    full: list[torch.Tensor | None] | None = None
    evs = []
    for k, x_s in enumerate(x_list):
        qparts, kv_score, idx_w = _proj_local(attn, x_s, indexer_weights)
        parts: list[torch.Tensor | None] = [*qparts, kv_score, idx_w]
        if full is None:
            full = [
                None if p is None else p.new_empty((rows.T, *p.shape[1:]))
                for p in parts
            ]
        assert len(parts) == len(full)
        for f, p in zip(full, parts):
            if p is not None and f is not None:
                evs.append(rows.all_gather_into(f, p, k))
    for ev in evs:
        rows.wait(ev)
    assert full is not None
    if len(full) == 3:
        assert full[0] is not None
        qr, qr_scale, kv = attn._split_qkv_and_norm(full[0])
        return qr, qr_scale, kv, full[1], full[2]
    assert len(full) == 4
    return full[0], None, full[1], full[2], full[3]


def _rs_rows(
    rows: _Rows, y: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.cuda.Event | None]:
    ch = rows.chunks[k]
    out = y.new_empty((ch.n, *y.shape[1:]))
    with rows._on_comm(y, out) as ev:
        rows.comm.reduce_scatter(out[: ch.c], y[: ch.body - ch.g0])
        if ch.rem:
            out[ch.c :] = tensor_model_parallel_all_reduce(
                y[ch.body - ch.g0 :].contiguous()
            )
    return out, ev


def _attention(
    attn: Any, x_list: list[torch.Tensor], positions: torch.Tensor, rows: _Rows
):
    qr, qr_scale, kv, kv_score, idx_w = _projections(attn, x_list, rows)
    T = rows.T
    H = x_list[0].shape[1]
    hs = x_list[0].new_empty((1, H)).expand(T, H)
    attn_out = attn._alloc_attn_out(T, hs)
    attn._prepare_and_attn(hs, qr, kv, qr_scale, kv_score, idx_w, positions, attn_out)
    del qr, kv, kv_score, idx_w
    wo_b = attn.wo_b
    got: list[tuple[torch.Tensor, torch.cuda.Event | None]] = []

    def wo_b_chunked(z: torch.Tensor):
        y = None
        for k, ch in enumerate(rows.chunks):
            y = wo_b(z[ch.g0 : ch.g1])
            got.append(_rs_rows(rows, y, k))
        return y

    prev = wo_b.reduce_results
    wo_b.reduce_results = False
    try:
        with _set_attr(attn, "_wo_b_proj", wo_b_chunked):
            attn._o_proj(attn_out, positions)
    finally:
        wo_b.reduce_results = prev
    assert len(got) == rows.K, "wo_b was not reached through layer._wo_b_proj"
    return got


def _ffn_partial(
    ffn: Any,
    x: torch.Tensor,
    input_ids: torch.Tensor | None,
    mega_gate_metadata: Any,
) -> torch.Tensor:
    cfg = ffn.experts.moe_config
    prev_skip = cfg.skip_final_all_reduce
    prev_red = getattr(ffn, "reduce_results", False)
    cfg.skip_final_all_reduce = True
    if hasattr(ffn, "reduce_results"):
        ffn.reduce_results = False
    try:
        out = ffn(x, input_ids, mega_gate_metadata)
        assert isinstance(out, torch.Tensor)
        return out
    finally:
        cfg.skip_final_all_reduce = prev_skip
        if hasattr(ffn, "reduce_results"):
            ffn.reduce_results = prev_red


def _cols_to_rows(kv_col: torch.Tensor, rows: _Rows) -> list[torch.Tensor]:
    g = get_tp_group()
    W, N = rows.world, kv_col.shape[1]
    kv_col = kv_col if kv_col.is_contiguous() else kv_col.contiguous()
    outs = []
    for ch in rows.chunks:
        recv = kv_col.new_empty((W, ch.c, N))
        dist.all_to_all_single(recv, kv_col[ch.g0 : ch.body], group=g.device_group)
        out = kv_col.new_empty((ch.n, W * N))
        out[: ch.c].view(ch.c, W, N).copy_(recv.transpose(0, 1))
        if ch.rem:
            tail = rows.all_gather_tail(kv_col[ch.body : ch.g1])
            out[ch.c :].view(ch.rem, W, N).copy_(tail.transpose(0, 1))
        outs.append(out)
    return outs


def _engram(
    eng: Any,
    hidden_list: list[torch.Tensor],
    hash_ids: torch.Tensor,
    token_mask: torch.Tensor | None,
    rows: _Rows,
) -> list[torch.Tensor]:
    T = hash_ids.shape[0]
    wkv = eng.wkv
    can_a2a = (
        eng._batch is None
        and getattr(wkv, "tp_size", 1) == rows.world
        and (
            getattr(wkv, "gather_output", False)
            or getattr(eng, "_gather_columns", None) is not None
        )
    )
    if can_a2a:
        emb = eng.embed(hash_ids).flatten(-2)
        with _set_attr(wkv, "gather_output", False):
            kv_col = wkv(emb)
        kv_loc = _cols_to_rows(kv_col, rows)
        local = True
        kv_full = None
    else:
        kv_full = (
            eng.wkv(eng._batch.wkv_input(eng, T))
            if eng._batch is not None
            else eng.wkv(eng.embed(hash_ids).flatten(-2))
        )
        if getattr(eng, "_gather_columns", None) is not None:
            kv_full = eng._gather_columns(kv_full)
        kv_loc = None
        local = False
    assert token_mask is None or token_mask.shape == (T,)
    outs = []
    for k, (ch, hidden_s) in enumerate(zip(rows.chunks, hidden_list)):
        kv_k = kv_loc[k] if local and kv_loc is not None else None
        if ch.rem == 0:
            kv_p = kv_k if local and kv_k is not None else kv_full[ch.lo : ch.lo + ch.c]
            mask = token_mask[ch.lo : ch.lo + ch.c] if token_mask is not None else None
            outs.append(eng._post_wkv(hidden_s, kv_p, mask, ch.c))
        else:
            out = torch.empty_like(hidden_s)
            parts = [(0, ch.c, 0 if local else ch.lo, ch.lo)]
            parts.append((ch.c, ch.rem, ch.c if local else ch.body, ch.body))
            for start, cnt, src, row0 in parts:
                if cnt <= 0:
                    continue
                hs = hidden_s[start : start + cnt]
                kv_p = (
                    kv_k[src : src + cnt]
                    if local and kv_k is not None
                    else kv_full[src : src + cnt]
                )
                mask = (
                    token_mask[row0 : row0 + cnt] if token_mask is not None else None
                )
                out[start : start + cnt].copy_(eng._post_wkv(hs, kv_p, mask, cnt))
            outs.append(out)
    return outs


def _layer(
    model_mod: Any,
    L: Any,
    rows: _Rows,
    st: dict[str, Any],
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    capture_aux: bool,
    mega_gate_metadata: Any,
) -> tuple[dict[str, Any], torch.Tensor | None]:
    hc = (
        L.hc_attn_scale,
        L.hc_attn_base,
        L.rms_norm_eps,
        L.hc_eps,
        L.hc_eps,
        L.hc_post_alpha,
        L.hc_sinkhorn_iters,
    )
    norm = dict(norm_weight=L.attn_norm.weight, norm_eps=L.attn_norm.variance_epsilon)
    K = rows.K
    residual: list[Any] = [None] * K
    post: list[Any] = [None] * K
    res: list[Any] = [None] * K
    x_attn: list[Any] = [None] * K
    attn_pre: list[Any] = [None] * K
    aux_chunks: list[torch.Tensor] | None = [] if capture_aux else None

    if st["residual"] is None:
        assert L.hc_attn_fn_broadcast is not None
        for k, x_s in enumerate(rows.shard(st["xp"])):
            residual[k] = model_mod.hc_expand(x_s, L.hc_mult)
            post[k], res[k], x_attn[k], attn_pre[k] = (
                model_mod.mhc_pre_delayed_tilelang(
                    residual[k], L.hc_attn_fn_broadcast, *hc, x=x_s, **norm
                )
            )
    elif L.engram is not None and st["engram_hashes"] is not None:
        prev_post = []
        for k in range(K):
            x_s, ev = rows.reduce_scatter(st["xp"], k)
            rows.wait(ev)
            pp = model_mod.mhc_post_tilelang(
                x_s, st["residual"][k], st["post"][k], st["res"][k]
            )
            if aux_chunks is not None:
                aux_chunks.append(pp.mean(dim=1))
            prev_post.append(pp)
        residual = _engram(
            L.engram,
            prev_post,
            st["engram_hashes"][:, L.engram.layer_hash_index],
            st["engram_mask"],
            rows,
        )
        del prev_post
        for k in range(K):
            post[k], res[k], x_attn[k], attn_pre[k] = (
                model_mod.mhc_pre_delayed_tilelang(
                    residual[k], L.hc_attn_fn, *hc, pre_mix=st["pre"][k], **norm
                )
            )
    else:
        rs = [rows.reduce_scatter(st["xp"], k) for k in range(K)]
        for k, (x_s, ev) in enumerate(rs):
            rows.wait(ev)
            residual[k], post[k], res[k], x_attn[k], attn_pre[k], aux_k = (
                model_mod.mhc_shifted_post_pre(
                    x_s,
                    st["residual"][k],
                    st["post"][k],
                    st["res"][k],
                    L.hc_attn_fn,
                    *hc,
                    pre_mix=st["pre"][k],
                    **norm,
                    capture_aux=capture_aux,
                    stream=None,
                    reduce_results=False,
                )
            )
            if aux_chunks is not None and aux_k is not None:
                aux_chunks.append(aux_k)
        del rs

    previous_aux = rows.all_gather(aux_chunks) if aux_chunks else None
    st["xp"] = None
    o_rs = _attention(L.attn, x_attn, positions, rows)
    del x_attn

    hcf = (
        L.hc_ffn_scale,
        L.hc_ffn_base,
        L.rms_norm_eps,
        L.hc_eps,
        L.hc_eps,
        L.hc_post_alpha,
        L.hc_sinkhorn_iters,
    )
    ffn_pre: list[Any] = [None] * K
    x_full: torch.Tensor | None = None
    evs = []
    # Optional SP-sharded MoE Router: run gate(x_ffn) + topk_sqrtsoftplus on 1/TP rows
    # BEFORE AllGather, then AllGather tiny (topk_ids, topk_weights) (~1.35 MB @ 28.2K)!
    sp_router_ext = None
    if (
        not os.environ.get("HOPPER_NO_PREFILL_MISC")
        and not os.environ.get("HOPPER_NO_PREFILL_MOE")
        and getattr(L.ffn, "n_routed_experts", 0) == 384
        and getattr(L.ffn, "n_activated_experts", 0) == 6
        and getattr(L.ffn, "renormalize", False)
        and getattr(L.ffn, "scoring_func", None) == "sqrtsoftplus"
        and getattr(L.ffn, "use_native_mega_moe", False) is False
        and getattr(L.ffn.gate, "tid2eid", None) is None
        and getattr(L.ffn.gate, "e_score_correction_bias", None) is not None
    ):
        from .quantization import _load_hopper_ext

        sp_router_ext = _load_hopper_ext("hopper_prefill_misc")
    tw_full: torch.Tensor | None = None
    ti_full: torch.Tensor | None = None
    bias_f32: torch.Tensor | None = None
    bias_vl_f32: torch.Tensor | None = None
    use_vl_r = False
    ids_shards: list[torch.Tensor] | None = None
    pad_shards: list[torch.Tensor] | None = None
    if sp_router_ext is not None:
        from vllm.model_executor.layers.fused_moe.router.base_router import (
            get_moe_padding_mask,
        )

        bias_f32 = L.ffn.gate.e_score_correction_bias.data
        if bias_f32.dtype != torch.float32 or not bias_f32.is_contiguous():
            bias_f32 = bias_f32.float().contiguous()
        bias_vl = getattr(L.ffn.gate, "bias_vl", None)
        use_vl_r = (
            bias_vl is not None
            and getattr(L.ffn, "image_sentinel_lo", 0) > 0
            and input_ids is not None
        )
        if use_vl_r:
            bias_vl_f32 = bias_vl.data
            if bias_vl_f32.dtype != torch.float32 or not bias_vl_f32.is_contiguous():
                bias_vl_f32 = bias_vl_f32.float().contiguous()
            assert input_ids is not None
            ids_shards = rows.shard(input_ids)
        is_pad_full = get_moe_padding_mask(rows.T)
        if is_pad_full is not None:
            pad_shards = rows.shard(is_pad_full)

    for k, (x_s, ev) in enumerate(o_rs):
        rows.wait(ev)
        residual[k], post[k], res[k], x_ffn, ffn_pre[k], _ = (
            model_mod.mhc_shifted_post_pre(
                x_s,
                residual[k],
                post[k],
                res[k],
                L.hc_ffn_fn,
                *hcf,
                pre_mix=attn_pre[k],
                norm_weight=L.ffn_norm.weight,
                norm_eps=L.ffn_norm.variance_epsilon,
                stream=None,
                reduce_results=False,
            )
        )
        if sp_router_ext is not None and bias_f32 is not None:
            logits_s, _ = L.ffn.gate(x_ffn)
            tw_s, ti_s = sp_router_ext.router_topk_sqrtsoftplus_prefill(
                logits_s.contiguous(),
                bias_f32,
                float(L.ffn.routed_scaling_factor),
                bias_vl_f32 if use_vl_r else None,
                ids_shards[k] if (use_vl_r and ids_shards is not None) else None,
                int(L.ffn.image_sentinel_lo) if use_vl_r else 0,
                pad_shards[k] if pad_shards is not None else None,
            )
            if tw_full is None:
                tw_full = tw_s.new_empty((rows.T, 6))
                ti_full = ti_s.new_empty((rows.T, 6))
            assert ti_full is not None
            evs.append(rows.all_gather_into(tw_full, tw_s, k))
            evs.append(rows.all_gather_into(ti_full, ti_s, k))
        if x_full is None:
            x_full = x_ffn.new_empty((rows.T, *x_ffn.shape[1:]))
        evs.append(rows.all_gather_into(x_full, x_ffn, k))
    del o_rs
    for ev in evs:
        rows.wait(ev)
    assert x_full is not None
    if ti_full is not None and tw_full is not None:
        _log_once(
            "sp_router",
            "DeepSeek-V4.1 Hopper Prefill SP: SP-sharded MoE Router active (W=%d)",
            rows.world,
        )
        L.ffn._hopper_prefill_topk = (ti_full, tw_full)
        try:
            xp = _ffn_partial(L.ffn, x_full, input_ids, mega_gate_metadata)
        finally:
            L.ffn._hopper_prefill_topk = None
    else:
        xp = _ffn_partial(L.ffn, x_full, input_ids, mega_gate_metadata)
    st.update(xp=xp, residual=residual, post=post, res=res, pre=ffn_pre)
    return st, previous_aux


def _forward_kv(
    attn: Any, x_list: list[torch.Tensor], positions: torch.Tensor, rows: _Rows
) -> None:
    attn_metadata = get_forward_context().attn_metadata
    _, _, kv, kv_score, _ = _projections(attn, x_list, rows, indexer_weights=False)
    if isinstance(attn_metadata, dict):
        cache = attn.swa_cache_layer.kv_cache
        swa_meta = cast(Any, attn_metadata[attn.swa_cache_layer.prefix])
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv,
            cache,
            swa_meta.slot_mapping,
            positions,
            attn.rotary_emb.cos_sin_cache,
            attn.swa_cache_layer.block_size,
            attn._flashinfer_fp8_kv_scale
            if cache.dtype == torch.float8_e4m3fn
            else None,
            attn.kv_mxfp8,
        )
    if attn.compressor is not None:
        latent = attn.compressor(kv_score, positions)
        attn.compressor.insert_cache(latent, positions, attn.rotary_emb)
        if attn.indexer is not None and attn.indexer.owns_k:
            attn.indexer._produce_k(latent, positions, attn.indexer_rotary_emb)


def _gather_rows(
    rows: _Rows, ridx: torch.Tensor, tensors: tuple[list[torch.Tensor], ...]
) -> list[torch.Tensor]:
    R = ridx.shape[0]
    flat: list[torch.Tensor | None] = [None] * len(tensors)
    for k, ch in enumerate(rows.chunks):
        owned = (ridx >= ch.lo) & (ridx < ch.lo + ch.c)
        tail = (ridx >= ch.body) & (ridx < ch.g1)
        take = owned | (tail if rows.rank == 0 else torch.zeros_like(tail))
        local = torch.where(owned, ridx - ch.lo, ridx - ch.body + ch.c)
        local = torch.where(take, local, torch.zeros_like(local))
        for i, tl in enumerate(tensors):
            sel = tl[k].index_select(0, local).reshape(R, -1)
            sel = torch.where(take[:, None], sel, torch.zeros_like(sel))
            flat[i] = sel if flat[i] is None else flat[i] + sel
    out: list[Any] = [None] * len(tensors)
    dts: list[torch.dtype] = []
    for f in flat:
        assert f is not None
        if f.dtype not in dts:
            dts.append(f.dtype)
    for dt in dts:
        idx = [i for i, f in enumerate(flat) if f is not None and f.dtype == dt]
        buf = (
            torch.cat([cast(torch.Tensor, flat[i]) for i in idx], dim=1)
            if len(idx) > 1
            else cast(torch.Tensor, flat[idx[0]])
        )
        buf = tensor_model_parallel_all_reduce(buf.contiguous())
        parts = buf.split([cast(torch.Tensor, flat[i]).shape[1] for i in idx], dim=1)
        for i, p in zip(idx, parts):
            out[i] = p.contiguous().view(R, *tensors[i][0].shape[1:])
    return out


def _replay_sp(
    drl: Any, cs: dict[str, Any], positions: torch.Tensor, input_ids: torch.Tensor | None
) -> tuple[torch.Tensor, ...]:
    model_mod, model, rows, st = cs["module"], cs["model"], cs["rows"], cs["st"]
    L = model.layers[model.decoder_replay_start]
    hc = (
        L.hc_attn_scale,
        L.hc_attn_base,
        L.rms_norm_eps,
        L.hc_eps,
        L.hc_eps,
        L.hc_post_alpha,
        L.hc_sinkhorn_iters,
    )
    x_red, x_attn = [], []
    for k in range(rows.K):
        x_s, ev = rows.reduce_scatter(st["xp"], k)
        rows.wait(ev)
        x_red.append(x_s)
        *_, xa, _, _ = model_mod.mhc_shifted_post_pre(
            x_s,
            st["residual"][k],
            st["post"][k],
            st["res"][k],
            L.hc_attn_fn,
            *hc,
            pre_mix=st["pre"][k],
            norm_weight=L.attn_norm.weight,
            norm_eps=L.attn_norm.variance_epsilon,
            stream=None,
            reduce_results=False,
        )
        x_attn.append(xa)
    _forward_kv(L.attn, x_attn, positions, rows)
    del x_attn

    rb = drl.replay_batch
    ridx = rb.rows
    if getattr(model, "fuse_mhc_all_reduce", False):
        # Layer `cut`'s mhc_shifted_post_pre inside drl.run_layers reduces x_r across TP:
        # pass the unreduced TP partial of the replay rows directly (avoid double-reduction!).
        x_r = st["xp"].index_select(0, ridx)
        pre_r, post_r, res_r, residual_r = _gather_rows(
            rows, ridx, (st["pre"], st["post"], st["res"], st["residual"])
        )
    else:
        x_r, pre_r, post_r, res_r, residual_r = _gather_rows(
            rows, ridx, (x_red, st["pre"], st["post"], st["res"], st["residual"])
        )
    T = rows.T
    with override_forward_context(rb.forward_context):
        if rb.run_graph is not None:
            full = []
            for t in (x_r, positions, input_ids, pre_r, post_r, res_r, residual_r):
                if t is None or t.shape[0] == T:
                    full.append(t)
                else:
                    full.append(t.new_empty((T, *t.shape[1:])).index_copy_(0, ridx, t))
            row_outputs = rb.run_graph(ridx, tuple(full))
        else:
            row_inputs: list[torch.Tensor | None] = [
                x_r,
                positions.index_select(0, ridx),
                None if input_ids is None else input_ids.index_select(0, ridx),
                pre_r,
                post_r,
                res_r,
                residual_r,
            ]
            if getattr(rb, "num_padded", None) is not None:
                padding = rb.num_padded - ridx.numel()
                row_inputs = [
                    None
                    if t is None
                    else torch.cat((t, t.new_zeros((padding, *t.shape[1:]))))
                    for t in row_inputs
                ]
            row_outputs = drl.run_layers(*row_inputs)
    rows.drain()
    return tuple(
        out.new_zeros((T, *out.shape[1:])).index_copy_(0, ridx, out[: ridx.numel()])
        for out in row_outputs
    )


def run_layers_sp(
    model_mod: Any,
    model: Any,
    layer_ids: list[int],
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    aux_hidden_by_layer: dict[int, torch.Tensor],
    engram_hashes: torch.Tensor | None,
    engram_mask: torch.Tensor | None,
    mega_gate_metadata: Any,
):
    T = positions.shape[0]
    rows = _Rows(T, _CHUNKS_ENV, _OVERLAP_ENV)
    _log_once(
        f"sp_{rows.world}_{rows.K}_{int(rows.overlap)}",
        "DeepSeek-V4.1 Hopper Prefill SP: layers %d-%d on 1/%d rows/rank "
        "(T=%d, chunks=%d, overlap=%s, fuse_mhc_ar=%s)",
        layer_ids[0],
        layer_ids[-1],
        rows.world,
        T,
        rows.K,
        rows.overlap,
        getattr(model, "fuse_mhc_all_reduce", False),
    )
    st: dict[str, Any] = dict(
        xp=hidden_states,
        residual=None,
        post=None,
        res=None,
        pre=None,
        engram_hashes=engram_hashes,
        engram_mask=engram_mask,
    )
    aux_layers = set(getattr(model, "aux_hidden_state_layers", ()) or ())
    for idx in layer_ids:
        st, prev_aux = _layer(
            model_mod,
            model.layers[idx],
            rows,
            st,
            positions,
            input_ids,
            idx in aux_layers,
            mega_gate_metadata,
        )
        if prev_aux is not None:
            aux_hidden_by_layer[idx] = prev_aux

    drl = getattr(model, "decoder_replay_layers", None)
    if (
        _SP_CUT_ENV
        and drl is not None
        and layer_ids[-1] + 1 == model.decoder_replay_start
        and drl.replay_batch is not None
        and model.layers[model.decoder_replay_start].engram is None
    ):
        rows.drain()
        _CUT_STATE[0] = dict(
            xp=st["xp"], module=model_mod, model=model, rows=rows, st=st
        )
        return st["xp"], st["residual"], st["post"], st["res"], st["pre"]

    rows.drain()
    if getattr(model, "fuse_mhc_all_reduce", False):
        x = st["xp"]  # caller's next boundary or _collapse performs boundary_all_reduce
    else:
        x = tensor_model_parallel_all_reduce(st["xp"])
    residual = rows.all_gather(st["residual"])
    post = rows.all_gather(st["post"])
    res = rows.all_gather(st["res"])
    pre = rows.all_gather(st["pre"])
    return x, residual, post, res, pre


def maybe_run_replay_sp(
    drl: Any, hidden_states: Any, positions: torch.Tensor, input_ids: torch.Tensor | None
) -> tuple[torch.Tensor, ...] | None:
    cs = _CUT_STATE[0]
    if cs is None:
        return None
    _CUT_STATE[0] = None
    if hidden_states is cs["xp"] and drl.replay_batch is not None:
        return _replay_sp(drl, cs, positions, input_ids)
    logger.warning("Hopper Prefill SP: stale cut state dropped")
    return None

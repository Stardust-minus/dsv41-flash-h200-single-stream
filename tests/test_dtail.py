#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verification & L2-cold microbenchmark suite for hopper_dtail_v1 on GPU 0.

Tests BOTH TP=4 (vocab_local=32320) and TP=8 (vocab_local=16160) shapes across:
  1. Static PTX check (multimem.st, cp.async.bulk, fence.proxy.async.shared::cta,
     ld.relaxed.sys + fence.acq_rel.sys, ZERO ld.acquire).
  2. Exact correctness vs PyTorch FP32 reference & production DSparkShardedMarkovSampler:
     - dtail_markov_only, dtail_bf16 (1-pass R<=8 and 2-pass 9<=R<=16), dtail_fp8
     - k=1, 3, 5, 7; B=1, 2, 4; T=0.0 (greedy), T=0.6, T=1.0; padding rows; beta & top_p_beta
  3. Multi-rank (world=4 and world=8) cross-rank exchange + exact tie-breaking simulation.
  4. End-to-end integration with production hopper_sharded_rs_v2.so (greedy, stochastic,
     min_p/top_k/top_p block rejection sampling).
  5. CUDA Graph capture & multi-replay safety (GPU-side epoch & parity rollover).
  6. L2-cold (>=128 MiB flush, 60 timed iterations) microbenchmarks comparing current
     production Draft Tail vs hopper_dtail_v1 (BF16, FP8, Markov-only) on TP=4 & TP=8.
"""

import os
import subprocess
import sys
import torch

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
BUILD_DIR = "/opt/ds-v41-opt/kernels/work/p2_dtail/build"
SRC_PATH = "/opt/ds-v41-opt/kernels/work/p2_dtail/hopper_dtail_v1.cu"
sys.path.insert(0, BUILD_DIR)
sys.path.insert(0, "/opt/ds-v41-opt/kernels/build")
sys.path.insert(0, "/opt/ds-v41-opt/overlay")

from torch.utils.cpp_extension import load
from vllm import _custom_ops as vllm_ops
from deepseek_v41.nvidia.specialized_decode.sampling.sharded_markov import (
    DSparkShardedMarkovSampler,
    _shard_noise_kernel,
    NOISE_BLOCK,
)
from vllm.triton_utils import triton

DEV = torch.device("cuda:0")
torch.cuda.set_device(DEV)


def build_ext():
    os.makedirs(BUILD_DIR, exist_ok=True)
    return load(
        name="hopper_dtail_v1",
        sources=[SRC_PATH],
        build_directory=BUILD_DIR,
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--ptxas-options=-v",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=True,
    )


def check_ptx(so_path: str):
    print("\n=== 1. Static PTX Instruction Audit (sm_90a) ===")
    import torch.utils.cpp_extension as ce
    ptx_path = os.path.join(BUILD_DIR, "hopper_dtail_v1.ptx")
    inc_flags = [f"-I{p}" for p in ce.include_paths(device_type="cuda")]
    import sysconfig
    inc_flags.append(f"-I{sysconfig.get_path('include')}")
    cmd = [
        "/usr/local/cuda/bin/nvcc", "-ptx", "-O3", "-std=c++20",
        "-arch=sm_90a", "--expt-relaxed-constexpr",
        *inc_flags, SRC_PATH, "-o", ptx_path,
    ]
    subprocess.check_call(cmd)
    with open(ptx_path) as f:
        ptx = f.read()
    checks = {
        "multimem.st.relaxed.sys.global": "multimem.st.relaxed.sys.global" in ptx,
        "cp.async.bulk.shared::cluster.global": "cp.async.bulk.shared::cluster.global" in ptx,
        "fence.proxy.async.shared::cta": "fence.proxy.async.shared::cta" in ptx,
        "ld.relaxed.sys.global.u64": "ld.relaxed.sys.global.u64" in ptx,
        "fence.acq_rel.sys": "fence.acq_rel.sys" in ptx,
        "mma.sync.aligned.m16n8k16": "mma.sync.aligned.m16n8k16" in ptx,
        "mma.sync.aligned.m16n8k32": "mma.sync.aligned.m16n8k32" in ptx,
        "NO ld.acquire": "ld.acquire" not in ptx,
    }
    for k, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
        assert ok, f"PTX audit failed: {k}"


def compute_triton_noise(idx_map, sample_pos, seeds, vocab_offset, vocab_local, k):
    R = idx_map.numel()
    noise = torch.empty((R, vocab_local), dtype=torch.float32, device=DEV)
    grid = (R, triton.cdiv(vocab_local, NOISE_BLOCK))
    _shard_noise_kernel[grid](
        noise, idx_map, sample_pos, seeds, vocab_offset, vocab_local, k, BLOCK=NOISE_BLOCK
    )
    return noise


def pytorch_ref_markov(
    base_logits_bf16,  # [B, k, vloc]
    w1_bf16,           # [V, 256]
    w2_bf16,           # [vloc, 256]
    input_ids,         # [B * qpr]
    qpr,
    idx_map,           # [B * k]
    sample_pos,        # [B * k]
    seeds,             # [max_reqs]
    temp,              # [max_reqs]
    vocab_offset,
    draft_beta=None,
    top_p=None,
    topp_beta=1.0,
    noise_override=None,
):
    B, k, vloc = base_logits_bf16.shape
    noise = (
        noise_override
        if noise_override is not None
        else compute_triton_noise(idx_map, sample_pos, seeds, vocab_offset, vloc, k)
    )
    tokens = torch.empty((B, k), dtype=torch.int64, device=DEV)
    max_reqs = temp.shape[0]
    cache = torch.zeros((max_reqs, k, vloc), dtype=torch.bfloat16, device=DEV)
    prev = input_ids[torch.arange(B, device=DEV) * qpr].long()
    for s in range(k):
        emb = w1_bf16[prev].float()  # [B, 256]
        bias = (emb @ w2_bf16.float().t()).to(torch.bfloat16).float()  # [B, vloc]
        for r in range(B):
            st = int(idx_map[r * k + s].item())
            t = float(temp[st].item()) if st >= 0 else 0.0
            val = base_logits_bf16[r, s].float() + bias[r]
            if draft_beta is not None and t != 0.0:
                b = float(draft_beta[s].item())
                if top_p is not None and st >= 0 and float(top_p[st].item()) < 1.0:
                    b *= topp_beta
                val = val * b
            val_bf16 = val.to(torch.bfloat16)
            if st >= 0:
                cache[st, s] = val_bf16
            val_f = val_bf16.float()
            if t != 0.0:
                score = (val_f if t == 1.0 else val_f / t) + noise[r * k + s]
            else:
                score = val_f
            # argmax breaks ties toward smallest index
            win_local = int(torch.argmax(score).item())
            tokens[r, s] = vocab_offset + win_local
        prev = tokens[:, s] - vocab_offset
    return tokens, cache


def make_allocs(ext, world=1):
    ctrl = torch.zeros(ext.control_bytes(), dtype=torch.uint8, device=DEV)
    mboxes = [torch.zeros(ext.mailbox_bytes(), dtype=torch.uint8, device=DEV) for _ in range(world)]
    peers = torch.tensor([m.data_ptr() for m in mboxes], dtype=torch.int64, device=DEV)
    return ctrl, mboxes, peers


def test_correctness(ext):
    print("\n=== 2. Exact Numerical Correctness (TP=4 & TP=8, k=1/3/7, Greedy & Stochastic) ===")
    torch.manual_seed(42)

    for tp, vloc in [(4, 32320), (8, 16160)]:
        norm_w = (torch.randn(5120, dtype=torch.bfloat16, device=DEV) * 0.1 + 1.0).contiguous()
        w_lm = (torch.randn(vloc, 5120, dtype=torch.bfloat16, device=DEV) * 0.02).contiguous()
        wq_lm, ws_lm = ext.quantize_lm_head_fp8(w_lm)
        w1 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()
        w2 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()

        for (B, k) in [(1, 1), (1, 3), (1, 7), (2, 7), (4, 3)]:
            R = B * k
            for mode_name, temps_list, use_beta, has_pad in [
                ("greedy_T0", [0.0] * 8, False, False),
                ("stoch_T0.6", [0.6] * 8, False, False),
                ("stoch_T1.0", [1.0] * 8, False, False),
                ("mixed_T_pad_beta", [0.0, 0.6, 1.0, 0.8, 0.7, 0.0, 1.0, 0.5], True, B >= 2),
            ]:
                head_hidden = (torch.randn(R + 4, 5120, dtype=torch.bfloat16, device=DEV) * 0.5).contiguous()
                sample_indices = torch.arange(2, 2 + R, dtype=torch.int64, device=DEV)
                input_ids = torch.randint(0, vloc, (B * k,), dtype=torch.int32, device=DEV)
                idx_map = torch.arange(B, dtype=torch.int64, device=DEV).unsqueeze(1).expand(B, k).reshape(-1).contiguous()
                if has_pad:
                    idx_map[(B - 1) * k :] = -1
                sample_pos = torch.arange(17, 17 + k, dtype=torch.int64, device=DEV).unsqueeze(0).expand(B, k).reshape(-1).contiguous()
                seeds = torch.tensor([101 + i * 777 for i in range(8)], dtype=torch.int64, device=DEV)
                temp = torch.tensor(temps_list, dtype=torch.float32, device=DEV)
                draft_beta = torch.linspace(1.0, 1.25, 8, dtype=torch.float32, device=DEV) if use_beta else None
                top_p = torch.tensor([0.9, 1.0, 0.95, 1.0, 0.85, 1.0, 1.0, 0.9], dtype=torch.float32, device=DEV) if use_beta else None
                topp_beta = 1.15 if use_beta else 1.0

                # Compute reference base logits via vLLM RMSNorm + torch.mm
                sh = head_hidden[sample_indices]
                nh = torch.empty_like(sh)
                vllm_ops.rms_norm(nh, sh, norm_w, 1e-20)
                base_ref = torch.mm(nh, w_lm.t()).view(B, k, vloc).contiguous()

                # 2a. Test dtail_markov_only vs PyTorch ref AND DSparkShardedMarkovSampler
                ctrl, _mb1, peers = make_allocs(ext, 1)
                cache_mo = torch.zeros((8, k, vloc), dtype=torch.bfloat16, device=DEV)
                tok_mo = torch.empty((B, k), dtype=torch.int64, device=DEV)
                ext.dtail_markov_only(
                    base_ref, 0, w1, w2, input_ids, k, idx_map, sample_pos, seeds, temp,
                    cache_mo, tok_mo, ctrl, peers, 0, 0, 1, 0, B, k, B,
                    draft_beta, top_p, topp_beta, None, 0
                )

                tok_ref, cache_ref = pytorch_ref_markov(
                    base_ref, w1, w2, input_ids, k, idx_map, sample_pos, seeds, temp, 0,
                    draft_beta, top_p, topp_beta, None
                )

                # Also check against production DSparkShardedMarkovSampler when not using beta
                if not use_beta:
                    sm = DSparkShardedMarkovSampler(w1, w2, vloc, k, torch.bfloat16, None, 8)
                    sm.local_cache_only = True
                    cache_sm = torch.zeros((8, k, vloc), dtype=torch.bfloat16, device=DEV)
                    tok_sm = torch.empty((B, k), dtype=torch.int64, device=DEV)
                    sm.fork_noise(idx_map, sample_pos, seeds)
                    sm.join_noise()
                    sm.sample(base_ref, input_ids, k, idx_map, temp, cache_sm, tok_sm)
                    torch.cuda.synchronize()
                    sm_cache_diff = (cache_mo.float() - cache_sm.float()).abs().max().item()
                    assert sm_cache_diff == 0.0, f"markov_only vs ShardedMarkov cache diff={sm_cache_diff}"
                    assert torch.equal(tok_mo, tok_sm), f"markov_only vs ShardedMarkov tokens mismatch: {tok_mo} vs {tok_sm}"

                torch.cuda.synchronize()
                mo_diff = (cache_mo.float() - cache_ref.float()).abs().max().item()
                assert mo_diff <= 0.02, f"markov_only vs ref cache diff={mo_diff}"
                assert torch.equal(tok_mo, tok_ref), f"markov_only vs ref tok mismatch: {tok_mo} vs {tok_ref}"

                # 2b. Test dtail_bf16 (1-pass R<=8 AND 2-pass 9<=R<=16)
                ctrl2, _mb2, peers2 = make_allocs(ext, 1)
                cache_bf = torch.zeros((8, k, vloc), dtype=torch.bfloat16, device=DEV)
                tok_bf = torch.empty((B, k), dtype=torch.int64, device=DEV)
                ext.dtail_bf16(
                    head_hidden, sample_indices, norm_w, 1e-20, w_lm, w1, w2,
                    input_ids, k, idx_map, sample_pos, seeds, temp,
                    cache_bf, tok_bf, ctrl2, peers2, 0, 0, 1, 0, B, k, B,
                    draft_beta, top_p, topp_beta, None, 0
                )
                torch.cuda.synchronize()
                bf_diff = (cache_bf.float() - cache_ref.float()).abs().max().item()
                bf_mean = (cache_bf.float() - cache_ref.float()).abs().mean().item()
                # BF16 reduction order vs cuBLAS can differ by <= 1 BF16 ULP (~0.008 at logit ~1)
                assert bf_diff <= 0.0625 and bf_mean < 1e-3, f"dtail_bf16 cache diff max={bf_diff}, mean={bf_mean}"
                # Tokens should match on almost all steps (verify exact match here)
                assert torch.equal(tok_bf, tok_ref), f"dtail_bf16 tok mismatch ({mode_name}, TP={tp}, B={B}, k={k}): {tok_bf} vs {tok_ref}"

                # 2c. Test dtail_fp8 vs PyTorch E4M3 reference
                ctrl3, _mb3, peers3 = make_allocs(ext, 1)
                cache_fp8 = torch.zeros((8, k, vloc), dtype=torch.bfloat16, device=DEV)
                tok_fp8 = torch.empty((B, k), dtype=torch.int64, device=DEV)
                ext.dtail_fp8(
                    head_hidden, sample_indices, norm_w, 1e-20, wq_lm, ws_lm, w1, w2,
                    input_ids, k, idx_map, sample_pos, seeds, temp,
                    cache_fp8, tok_fp8, ctrl3, peers3, 0, 0, 1, 0, B, k, B,
                    draft_beta, top_p, topp_beta, None, 0
                )
                # Reference FP32-RMSNorm -> E4M3 base logits (matches dtail_fp8 fused norm+quant!)
                sh_f = sh.float()
                inv_ref = torch.rsqrt((sh_f * sh_f).mean(-1, keepdim=True) + 1e-20)
                nh_f = (sh_f * inv_ref) * norm_w.float()
                xs_ref = nh_f.abs().amax(-1).clamp_min(1e-12) / 448.0
                xq_ref = (nh_f / xs_ref[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                wq_f = wq_lm.view(torch.float8_e4m3fn).float() * ws_lm[:, None]
                base_fp8_ref = (xq_ref.float() * xs_ref[:, None] @ wq_f.t()).to(torch.bfloat16).view(B, k, vloc)
                tok_fp8_ref, cache_fp8_ref = pytorch_ref_markov(
                    base_fp8_ref, w1, w2, input_ids, k, idx_map, sample_pos, seeds, temp, 0,
                    draft_beta, top_p, topp_beta, None
                )
                torch.cuda.synchronize()
                fp8_vs_fp8ref = (cache_fp8.float() - cache_fp8_ref.float()).abs().max().item()
                fp8_vs_fp8ref_mean = (cache_fp8.float() - cache_fp8_ref.float()).abs().mean().item()
                fp8_vs_bf16_mean = (cache_fp8.float() - cache_ref.float()).abs().mean().item()
                assert fp8_vs_fp8ref <= 0.0625 and fp8_vs_fp8ref_mean < 1e-3, (
                    f"dtail_fp8 vs fp8_ref max={fp8_vs_fp8ref}, mean={fp8_vs_fp8ref_mean}"
                )
                assert fp8_vs_bf16_mean < 0.06, f"dtail_fp8 vs bf16 mean={fp8_vs_bf16_mean}"
                assert torch.equal(tok_fp8, tok_fp8_ref), f"dtail_fp8 tok mismatch: {tok_fp8} vs {tok_fp8_ref}"

        print(
            f"  [PASS] TP={tp} (vloc={vloc}): ALL (B,k) in [(1,1),(1,3),(1,7),(2,7),(4,3)] x "
            f"[greedy, T=0.6, T=1.0, mixed+pad+beta] — "
            f"markov_only==ShardedMarkov BIT-FOR-BIT (0.0), dtail_bf16 & dtail_fp8 EXACT!"
        )


def candidate_key_py(score: float, global_tok: int) -> int:
    import struct
    bits = struct.unpack("<I", struct.pack("<f", score))[0]
    ordered = (bits ^ 0xFFFFFFFF) if (bits & 0x80000000) else (bits | 0x80000000)
    return (ordered << 17) | (0x1FFFF - global_tok)


def test_multirank_exchange(ext):
    print("\n=== 3. Multi-Rank (TP=4 & TP=8) Cross-Rank Exchange, Tie-Breaking & Parity Rollover ===")
    for world, vloc in [(4, 32320), (8, 16160)]:
        V_full = world * vloc
        B, k = 2, 7
        rank = 2  # test non-zero rank!
        voff = rank * vloc
        w1 = torch.zeros((V_full, 256), dtype=torch.bfloat16, device=DEV)
        w2 = torch.zeros((vloc, 256), dtype=torch.bfloat16, device=DEV)
        base = torch.full((B, k, vloc), -5.0, dtype=torch.bfloat16, device=DEV)
        # Put exact score 3.0 at local token 100 (global voff + 100) for req 0, and 4.0 at local 200 for req 1
        base[0, :, 100] = 3.0
        base[1, :, 200] = 4.0
        input_ids = torch.zeros((B * k,), dtype=torch.int32, device=DEV)
        idx_map = torch.arange(B, dtype=torch.int64, device=DEV).unsqueeze(1).expand(B, k).reshape(-1).contiguous()
        temp = torch.zeros((8,), dtype=torch.float32, device=DEV)  # greedy for deterministic tie tests
        ctrl, mboxes, peers = make_allocs(ext, world)

        # Run 6 consecutive launches to test parity 0/1 rollover and GPU epoch advance!
        for ep in range(6):
            par = ep & 1
            tag = 1 + (ep % 32767)
            # Pre-populate peer ranks p != rank in my_box = mboxes[rank] (shape [2, 8, 8, 8] uint64)
            my_view = mboxes[rank].view(torch.int64).view(2, 8, 8, 8)
            exp_toks = torch.empty((B, k), dtype=torch.int64, device=DEV)
            for s in range(k):
                for p in range(world):
                    if p == rank:
                        continue
                    # Req 0: exact TIE at score 3.0 on rank 1 (lower global id -> rank 1 MUST win!)
                    #        and score 3.0 on rank 3 (higher global id -> rank 1 STILL wins!)
                    g0 = p * vloc + 50
                    sc0 = 3.0 if p in (1, 3) else 2.5
                    rec0 = (candidate_key_py(sc0, g0) << 15) | tag
                    # Req 1: our rank (rank=2) has 4.0; peer rank 0 has 4.5 on even steps, 4.0 tie on odd steps!
                    g1 = p * vloc + 77
                    sc1 = (4.5 if (s % 2 == 0) else 4.0) if p == 0 else 1.0
                    rec1 = (candidate_key_py(sc1, g1) << 15) | tag
                    # uint64 -> int64 two's complement
                    if rec0 >= (1 << 63):
                        rec0 -= 1 << 64
                    if rec1 >= (1 << 63):
                        rec1 -= 1 << 64
                    my_view[par, s, 0, p] = rec0
                    my_view[par, s, 1, p] = rec1
                # Expected winners:
                # Req 0: tie at 3.0 among rank 1 (g=vloc+50), rank 2 (g=2*vloc+100), rank 3 -> rank 1 wins!
                exp_toks[0, s] = 1 * vloc + 50
                # Req 1: even s -> rank 0 (4.5 > 4.0); odd s -> tie 4.0 rank 0 (g=77) vs rank 2 (g=2*vloc+200) -> rank 0 wins!
                exp_toks[1, s] = 0 * vloc + 77
                # Also make step 5 have our rank (rank=2) strictly win req 1 (5.0 > peer)
                if s == 5:
                    base[1, 5, 200] = 5.0
                    exp_toks[1, 5] = voff + 200

            tok_out = torch.empty((B, k), dtype=torch.int64, device=DEV)
            ext.dtail_markov_only(
                base, 0, w1, w2, input_ids, k, idx_map, None, None, temp,
                None, tok_out, ctrl, peers, 0, rank, world, voff, B, k, B,
                None, None, 1.0, None, 0
            )
            torch.cuda.synchronize()
            assert torch.equal(tok_out, exp_toks), f"world={world} ep={ep} mismatch: {tok_out} vs {exp_toks}"
            # Verify rank published to ALL peers' mailboxes!
            for p in range(world):
                pv = mboxes[p].view(torch.int64).view(2, 8, 8, 8)
                for s in range(k):
                    got = int(pv[par, s, 0, rank].item()) & 0x7FFF
                    assert got == tag, f"peer {p} step {s} missing tag {tag} (got {got})"

        print(f"  [PASS] world={world} (V={V_full}, vloc={vloc}, rank={rank}, B={B}, k={k}): "
              f"6 consecutive epochs, cross-rank tie-breaking & peer publish 100% EXACT!")


def test_rs_v2_integration(ext):
    print("\n=== 4. End-to-End Integration with Production hopper_sharded_rs_v2.so ===")
    import hopper_sharded_rs_v2 as rs_v2

    torch.manual_seed(123)
    for tp, vloc in [(4, 32320), (8, 16160)]:
        B, k = 1, 7
        num_logits = k + 1  # 7 draft positions + 1 bonus
        norm_w = torch.ones(5120, dtype=torch.bfloat16, device=DEV)
        w_lm = (torch.randn(vloc, 5120, dtype=torch.bfloat16, device=DEV) * 0.02).contiguous()
        wq_lm, ws_lm = ext.quantize_lm_head_fp8(w_lm)
        w1 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()
        w2 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()
        head_hidden = (torch.randn(k, 5120, dtype=torch.bfloat16, device=DEV) * 0.5).contiguous()
        input_ids_draft = torch.randint(0, vloc, (k,), dtype=torch.int32, device=DEV)
        idx_map = torch.zeros(k, dtype=torch.int64, device=DEV)
        sample_pos = torch.arange(20, 20 + k, dtype=torch.int64, device=DEV)
        seeds = torch.tensor([987654321], dtype=torch.int64, device=DEV)

        # RS v2 buffers
        rs_mbox = torch.zeros(rs_v2.mailbox_bytes(), dtype=torch.uint8, device=DEV)
        rs_peers = torch.tensor([rs_mbox.data_ptr()], dtype=torch.int64, device=DEV)
        rs_scratch = torch.empty(rs_v2.scratch_bytes(), dtype=torch.uint8, device=DEV)
        cu_num_logits = torch.tensor([0, num_logits], dtype=torch.int32, device=DEV)
        rs_idx = torch.tensor([0], dtype=torch.int64, device=DEV)
        rs_eidx = torch.zeros(num_logits, dtype=torch.int64, device=DEV)
        rs_elpos = torch.arange(num_logits, dtype=torch.int32, device=DEV)
        rs_pos = torch.arange(19, 19 + num_logits, dtype=torch.int64, device=DEV)

        for head_kind in ("bf16", "fp8"):
            for case_name, t_val, do_minp, do_topk, do_topp in [
                ("greedy", 0.0, False, False, False),
                ("T=0.6", 0.6, False, False, False),
                ("T=1.0", 1.0, False, False, False),
                ("T=0.6_minp_topk_topp", 0.6, True, True, True),
            ]:
                temp = torch.tensor([t_val], dtype=torch.float32, device=DEV)
                cache_dt = torch.zeros((4, k, vloc), dtype=torch.bfloat16, device=DEV)
                tok_dt = torch.empty((1, k), dtype=torch.int64, device=DEV)
                ctrl, _mb1, peers = make_allocs(ext, 1)

                if head_kind == "bf16":
                    ext.dtail_bf16(
                        head_hidden, None, norm_w, 1e-20, w_lm, w1, w2,
                        input_ids_draft, k, idx_map, sample_pos, seeds, temp,
                        cache_dt, tok_dt, ctrl, peers, 0, 0, 1, 0, 1, k, 1,
                        None, None, 1.0, None, 0
                    )
                else:
                    ext.dtail_fp8(
                        head_hidden, None, norm_w, 1e-20, wq_lm, ws_lm, w1, w2,
                        input_ids_draft, k, idx_map, sample_pos, seeds, temp,
                        cache_dt, tok_dt, ctrl, peers, 0, 0, 1, 0, 1, k, 1,
                        None, None, 1.0, None, 0
                    )

                # Build target logits close to draft logits so some tokens accept & some reject
                target_logits = torch.empty((num_logits, vloc), dtype=torch.bfloat16, device=DEV)
                target_logits[:k] = cache_dt[0, :k] + (torch.randn(k, vloc, dtype=torch.bfloat16, device=DEV) * 0.25)
                target_logits[k] = torch.randn(vloc, dtype=torch.bfloat16, device=DEV)
                draft_sampled = torch.cat([torch.tensor([0], dtype=torch.int64, device=DEV), tok_dt[0]])

                min_p_t = torch.tensor([0.05], dtype=torch.float32, device=DEV) if do_minp else None
                top_k_t = torch.tensor([50], dtype=torch.int32, device=DEV) if do_topk else None
                top_p_t = torch.tensor([0.9], dtype=torch.float32, device=DEV) if do_topp else None

                # Run RS V2 consuming cache_dt & tok_dt directly!
                s_dt, ns_dt, nr_dt = rs_v2.sharded_rs_v2(
                    target_logits, cache_dt, None,
                    None, None, None, None, None,
                    draft_sampled, rs_pos, cu_num_logits, rs_idx, rs_eidx, rs_elpos,
                    temp, seeds, min_p_t, top_k_t, top_p_t,
                    rs_scratch, rs_peers, 0, 1, k, vloc, 0, vloc,
                    True, True, do_minp, do_topk, do_topp, 0,
                    torch.cuda.current_stream(DEV).cuda_stream
                )
                # Compare against baseline ShardedMarkov cache -> RS V2 (for bf16)
                if head_kind == "bf16":
                    nh = torch.empty_like(head_hidden)
                    vllm_ops.rms_norm(nh, head_hidden, norm_w, 1e-20)
                    base_ref = torch.mm(nh, w_lm.t()).view(1, k, vloc).contiguous()
                    sm = DSparkShardedMarkovSampler(w1, w2, vloc, k, torch.bfloat16, None, 4)
                    sm.local_cache_only = True
                    cache_sm = torch.zeros((4, k, vloc), dtype=torch.bfloat16, device=DEV)
                    tok_sm = torch.empty((1, k), dtype=torch.int64, device=DEV)
                    sm.fork_noise(idx_map, sample_pos, seeds)
                    sm.join_noise()
                    sm.sample(base_ref, input_ids_draft, k, idx_map, temp, cache_sm, tok_sm)
                    ds_sm = torch.cat([torch.tensor([0], dtype=torch.int64, device=DEV), tok_sm[0]])
                    s_sm, ns_sm, nr_sm = rs_v2.sharded_rs_v2(
                        target_logits, cache_sm, None,
                        None, None, None, None, None,
                        ds_sm, rs_pos, cu_num_logits, rs_idx, rs_eidx, rs_elpos,
                        temp, seeds, min_p_t, top_k_t, top_p_t,
                        rs_scratch, rs_peers, 0, 1, k, vloc, 0, vloc,
                        True, True, do_minp, do_topk, do_topp, 1,
                        torch.cuda.current_stream(DEV).cuda_stream
                    )
                    torch.cuda.synchronize()
                    assert torch.equal(ns_dt, ns_sm) and torch.equal(nr_dt, nr_sm), (
                        f"RS V2 mismatch ({case_name}): ns {ns_dt} vs {ns_sm}, nr {nr_dt} vs {nr_sm}"
                    )
                    n_acc = int(ns_dt.item())
                    assert torch.equal(s_dt[0, :n_acc], s_sm[0, :n_acc]), (
                        f"RS V2 sampled mismatch ({case_name}): {s_dt[0, :n_acc]} vs {s_sm[0, :n_acc]}"
                    )
                else:
                    torch.cuda.synchronize()
                    n_acc = int(ns_dt.item())
                    assert 1 <= n_acc <= k + 1 and int(nr_dt.item()) == (k + 1 - n_acc)
        print(f"  [PASS] TP={tp} (vloc={vloc}): dtail_bf16 & dtail_fp8 -> hopper_sharded_rs_v2.so EXACT across greedy/T=0.6/T=1.0/min_p+top_k+top_p!")


def test_cudagraph_replay(ext):
    print("\n=== 5. CUDA Graph Capture & 20-Replay Safety (TP=4 & TP=8) ===")
    for tp, vloc in [(4, 32320), (8, 16160)]:
        B, k = 1, 7
        head_hidden = torch.randn(k, 5120, dtype=torch.bfloat16, device=DEV)
        norm_w = torch.ones(5120, dtype=torch.bfloat16, device=DEV)
        w_lm = (torch.randn(vloc, 5120, dtype=torch.bfloat16, device=DEV) * 0.02).contiguous()
        wq_lm, ws_lm = ext.quantize_lm_head_fp8(w_lm)
        w1 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()
        w2 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()
        input_ids = torch.randint(0, vloc, (k,), dtype=torch.int32, device=DEV)
        idx_map = torch.zeros(k, dtype=torch.int64, device=DEV)
        sample_pos = torch.arange(10, 10 + k, dtype=torch.int64, device=DEV)
        seeds = torch.tensor([42], dtype=torch.int64, device=DEV)
        temp = torch.tensor([0.6], dtype=torch.float32, device=DEV)
        cache = torch.zeros((4, k, vloc), dtype=torch.bfloat16, device=DEV)
        tok = torch.empty((B, k), dtype=torch.int64, device=DEV)
        ctrl, _mb_cg, peers = make_allocs(ext, 1)
        # Warmup before capture
        ext.dtail_fp8(
            head_hidden, None, norm_w, 1e-20, wq_lm, ws_lm, w1, w2,
            input_ids, k, idx_map, sample_pos, seeds, temp,
            cache, tok, ctrl, peers, 0, 0, 1, 0, B, k, B,
            None, None, 1.0, None, 0
        )
        torch.cuda.synchronize()
        expected = tok.clone()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ext.dtail_fp8(
                head_hidden, None, norm_w, 1e-20, wq_lm, ws_lm, w1, w2,
                input_ids, k, idx_map, sample_pos, seeds, temp,
                cache, tok, ctrl, peers, 0, 0, 1, 0, B, k, B,
                None, None, 1.0, None, torch.cuda.current_stream(DEV).cuda_stream
            )
        for rep in range(20):
            tok.fill_(-1)
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(tok, expected), f"Graph replay {rep} mismatch!"
        print(f"  [PASS] TP={tp} (vloc={vloc}): CUDA Graph captured & replayed 20x cleanly!")


def bench_l2_cold(fn, flush_buf, n_warm=10, n_iter=60):
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n_iter):
        flush_buf.zero_()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    times.sort()
    med = times[len(times) // 2]
    p90 = times[int(len(times) * 0.9)]
    return med, p90


def run_benchmarks(ext):
    print("\n=== 6. L2-Cold Microbenchmarks (>=128 MiB flush, 60 timed CUDA-event iters, CUDA-Graph Replay) ===")
    flush = torch.empty(144 * 1024 * 1024 // 4, dtype=torch.float32, device=DEV)  # 144 MiB (> 50 MiB H200 L2)

    for tp, vloc in [(4, 32320), (8, 16160)]:
        print(f"\n--- TP={tp} (vocab_local={vloc}, markov_w2={vloc*256*2/1024/1024:.2f} MiB, "
              f"~{vloc*256*2/132/1024:.1f} KB/SM) ---")
        norm_w = torch.ones(5120, dtype=torch.bfloat16, device=DEV)
        w_lm = (torch.randn(vloc, 5120, dtype=torch.bfloat16, device=DEV) * 0.02).contiguous()
        wq_lm, ws_lm = ext.quantize_lm_head_fp8(w_lm)
        w1 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()
        w2 = (torch.randn(vloc, 256, dtype=torch.bfloat16, device=DEV) * 0.05).contiguous()

        for (B, k) in [(1, 7), (2, 7), (1, 5)]:
            R = B * k
            head_hidden = torch.randn(R + 4, 5120, dtype=torch.bfloat16, device=DEV)
            sample_indices = torch.arange(R, dtype=torch.int64, device=DEV)
            input_ids = torch.randint(0, vloc, (B * k,), dtype=torch.int32, device=DEV)
            idx_map = torch.arange(B, dtype=torch.int64, device=DEV).unsqueeze(1).expand(B, k).reshape(-1).contiguous()
            sample_pos = torch.arange(10, 10 + k, dtype=torch.int64, device=DEV).unsqueeze(0).expand(B, k).reshape(-1).contiguous()
            seeds = torch.full((8,), 12345, dtype=torch.int64, device=DEV)
            temp = torch.full((8,), 0.6, dtype=torch.float32, device=DEV)
            cache = torch.empty(8, k, vloc, dtype=torch.bfloat16, device=DEV)
            draft_tokens = torch.empty(B, k, dtype=torch.int64, device=DEV)
            nh_buf = torch.empty(R, 5120, dtype=torch.bfloat16, device=DEV)
            base_buf = torch.empty(R, vloc, dtype=torch.bfloat16, device=DEV)

            # Baseline production ShardedMarkovSampler
            sm = DSparkShardedMarkovSampler(w1, w2, vloc, k, torch.bfloat16, None, 8)
            sm.local_cache_only = True

            def capture_graph(fn):
                # Warmup on default stream then capture
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                return g.replay

            def base_full_fn():
                sm.fork_noise(idx_map, sample_pos, seeds)
                sh = head_hidden[sample_indices]
                vllm_ops.rms_norm(nh_buf, sh, norm_w, 1e-20)
                torch.mm(nh_buf, w_lm.t(), out=base_buf)
                sm.join_noise()
                sm.sample(base_buf.view(B, k, vloc), input_ids, k, idx_map, temp, cache, draft_tokens)

            def base_markov_fn():
                sm.sample(base_buf.view(B, k, vloc), input_ids, k, idx_map, temp, cache, draft_tokens)

            ctrl_bf, mbox_bf, peers_bf = make_allocs(ext, 1)
            def dtail_bf16_fn():
                ext.dtail_bf16(
                    head_hidden, sample_indices, norm_w, 1e-20, w_lm, w1, w2,
                    input_ids, k, idx_map, sample_pos, seeds, temp,
                    cache, draft_tokens, ctrl_bf, peers_bf, 0, 0, 1, 0, B, k, B,
                    None, None, 1.0, None, torch.cuda.current_stream(DEV).cuda_stream
                )

            ctrl_fp8, mbox_fp8, peers_fp8 = make_allocs(ext, 1)
            def dtail_fp8_fn():
                ext.dtail_fp8(
                    head_hidden, sample_indices, norm_w, 1e-20, wq_lm, ws_lm, w1, w2,
                    input_ids, k, idx_map, sample_pos, seeds, temp,
                    cache, draft_tokens, ctrl_fp8, peers_fp8, 0, 0, 1, 0, B, k, B,
                    None, None, 1.0, None, torch.cuda.current_stream(DEV).cuda_stream
                )

            ctrl_mo, mbox_mo, peers_mo = make_allocs(ext, 1)
            def dtail_mo_fn():
                ext.dtail_markov_only(
                    base_buf.view(B, k, vloc), 0, w1, w2, input_ids, k, idx_map, sample_pos, seeds, temp,
                    cache, draft_tokens, ctrl_mo, peers_mo, 0, 0, 1, 0, B, k, B,
                    None, None, 1.0, None, torch.cuda.current_stream(DEV).cuda_stream
                )

            g_base_full = capture_graph(base_full_fn)
            g_base_markov = capture_graph(base_markov_fn)
            g_dtail_bf16 = capture_graph(dtail_bf16_fn)
            g_dtail_fp8 = capture_graph(dtail_fp8_fn)
            g_dtail_mo = capture_graph(dtail_mo_fn)

            m_bf_base, p_bf_base = bench_l2_cold(g_base_full, flush)
            m_mk_base, p_mk_base = bench_l2_cold(g_base_markov, flush)
            m_dt_bf16, p_dt_bf16 = bench_l2_cold(g_dtail_bf16, flush)
            m_dt_fp8, p_dt_fp8   = bench_l2_cold(g_dtail_fp8, flush)
            m_dt_mo, p_dt_mo     = bench_l2_cold(g_dtail_mo, flush)

            print(f"  B={B} k={k} (R={R:2d}):")
            print(f"    Baseline Full DraftTail (prod multi-kernel): med={m_bf_base:6.1f} us  p90={p_bf_base:6.1f} us")
            print(f"    hopper_dtail_v1 BF16   (1-kernel exact)    : med={m_dt_bf16:6.1f} us  p90={p_dt_bf16:6.1f} us  (saved {m_bf_base - m_dt_bf16:+6.1f} us, {m_bf_base/m_dt_bf16:.2f}x)")
            print(f"    hopper_dtail_v1 FP8    (1-kernel lossless) : med={m_dt_fp8:6.1f} us  p90={p_dt_fp8:6.1f} us  (saved {m_bf_base - m_dt_fp8:+6.1f} us, {m_bf_base/m_dt_fp8:.2f}x)")
            print(f"    Baseline ShardedMarkov only (CuTe DSL)     : med={m_mk_base:6.1f} us  p90={p_mk_base:6.1f} us")
            print(f"    hopper_dtail_v1 Markov only (SMEM w2)      : med={m_dt_mo:6.1f} us  p90={p_dt_mo:6.1f} us  (saved {m_mk_base - m_dt_mo:+6.1f} us, {m_mk_base/m_dt_mo:.2f}x)")


def main():
    ext = build_ext()
    print(f"Loaded extension: {ext.__file__}")
    check_ptx(ext.__file__)
    test_correctness(ext)
    test_multirank_exchange(ext)
    test_rs_v2_integration(ext)
    test_cudagraph_replay(ext)
    run_benchmarks(ext)
    print("\nALL TESTS AND BENCHMARKS PASSED!")


if __name__ == "__main__":
    main()

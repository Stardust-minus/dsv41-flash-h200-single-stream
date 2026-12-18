# SPDX-License-Identifier: Apache-2.0
"""Comprehensive correctness & L2-cold benchmark suite for Track P2 Wave-2 Item 3:
   - hopper_sharded_rs_v3.so (zero-grid.sync() SM90a vocab-sharded rejection sampler)
   - hopper_verify_seam_v1.so (5 fused verify->draft->verify seam kernels)
Runs strictly on GPU 0 inside vllm/vllm-openai:v0.35.0.
"""

import importlib.util
import math
import os
import sys
import time
import torch

BUILD_DIR = "/opt/ds-v41-opt/kernels/work/p2_verify_seam/build"
PROD_BUILD = "/opt/ds-v41-opt/kernels/build"


def load_so(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rs_v2 = load_so("hopper_sharded_rs_v2", f"{PROD_BUILD}/hopper_sharded_rs_v2.so")
rs_v1 = load_so("hopper_block_rejection_sample", f"{PROD_BUILD}/hopper_block_rejection_sample.so")
rs_v3 = load_so("hopper_sharded_rs_v3", f"{BUILD_DIR}/hopper_sharded_rs_v3.so")
seam_v1 = load_so("hopper_verify_seam_v1", f"{BUILD_DIR}/hopper_verify_seam_v1.so")

# Import vLLM / overlay reference kernels (read-only!)
sys.path.insert(0, "/opt/ds-v41-opt/overlay")
from vllm.v1.worker.gpu.input_batch import post_update as vllm_post_update
from vllm.v1.attention.backends.mla.sparse_swa import (
    _compute_swa_indices_and_lens_kernel,
    ComputeDSparkNoncausalSWAIndicesKernel,
)
from deepseek_v41.common.engram import _hash_ids_kernel, DEAD_ID

device = torch.device("cuda:0")
torch.cuda.set_device(device)
print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")

# 144 MiB L2 flush buffer (H200 L2 is 50 MiB)
_L2_FLUSH_BUF = torch.empty(36 * 1024 * 1024, dtype=torch.int32, device=device)


def flush_l2():
    _L2_FLUSH_BUF.fill_(1)


def bench(fn, warmup=10, iters=60, l2_cold=True):
    for _ in range(warmup):
        if l2_cold:
            flush_l2()
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        if l2_cold:
            flush_l2()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)  # us
    times.sort()
    med = times[len(times) // 2]
    p90 = times[int(len(times) * 0.90)]
    mean = sum(times) / len(times)
    return med, p90, mean


def capture_graph(fn, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


# ============================================================================
# Helpers for RS V2 / V3 test setup
# ============================================================================
def make_rs_inputs(
    B: int,
    k: int,
    vloc: int,
    vocab_offset: int = 0,
    temps=None,
    min_p_val=0.0,
    top_k_val=0,
    top_p_val=1.0,
    dist_mode="peaked",
    seed_base=12345,
    bf16=True,
):
    M = B * (k + 1)
    g = torch.Generator(device=device)
    g.manual_seed(seed_base)
    dtype = torch.bfloat16 if bf16 else torch.float32

    if dist_mode == "peaked":
        # Realistic LLM logits: sharp top ~10 tokens + gaussian bulk
        t_f32 = torch.randn(M, vloc, device=device, generator=g) * 1.5 - 3.0
        for r in range(M):
            hot = torch.randint(0, vloc, (12,), device=device, generator=g)
            t_f32[r, hot] += torch.linspace(4.0, 12.0, 12, device=device)
        d_f32 = t_f32.view(B, k + 1, vloc)[:, :k, :].contiguous() + torch.randn(B, k, vloc, device=device, generator=g) * 0.35
    elif dist_mode == "flat":
        # High-entropy flat distribution -> >64 tokens in nucleus, forces multi-round fallback!
        t_f32 = torch.randn(M, vloc, device=device, generator=g) * 0.15
        d_f32 = t_f32.view(B, k + 1, vloc)[:, :k, :].contiguous() + torch.randn(B, k, vloc, device=device, generator=g) * 0.05
    elif dist_mode == "ties":
        # Massive exact ties -> exercises Mode 4 tie-breaking!
        t_f32 = torch.full((M, vloc), -2.0, device=device)
        for r in range(M):
            t_f32[r, :300] = 3.5  # 300 exact ties at maximum!
        d_f32 = t_f32.view(B, k + 1, vloc)[:, :k, :].contiguous()
    else:
        raise ValueError(dist_mode)

    target_logits = t_f32.to(dtype).contiguous()
    draft_logits = d_f32.to(torch.bfloat16).contiguous()

    # Create draft_sampled near top tokens so realistic partial acceptance happens
    draft_sampled = torch.empty(M, dtype=torch.int64, device=device)
    for b in range(B):
        base = b * (k + 1)
        draft_sampled[base] = 0  # unused (position 0 of req)
        for s in range(k):
            # pick one of top-5 tokens from draft_logits[b, s]
            top_idx = torch.topk(draft_logits[b, s].float(), 5).indices
            pick = top_idx[(b + s) % 5].item()
            draft_sampled[base + s + 1] = vocab_offset + pick

    cu_num_logits = torch.arange(0, M + 1, k + 1, dtype=torch.int32, device=device)
    idx_mapping = torch.arange(B, dtype=torch.int32, device=device)
    expanded_idx_mapping = torch.repeat_interleave(idx_mapping, k + 1)
    expanded_local_pos = torch.arange(k + 1, dtype=torch.int32, device=device).repeat(B)
    pos = torch.arange(100, 100 + M, dtype=torch.int64, device=device)

    if temps is None:
        temps = [1.0] * B
    temperature = torch.tensor(temps, dtype=torch.float32, device=device)
    seed = torch.tensor([1000003 + 7919 * b for b in range(B)], dtype=torch.int64, device=device)
    min_p = torch.full((B,), float(min_p_val), dtype=torch.float32, device=device)
    top_k = torch.full((B,), int(top_k_val), dtype=torch.int32, device=device)
    top_p = torch.full((B,), float(top_p_val), dtype=torch.float32, device=device)
    draft_row_map = torch.arange(B, dtype=torch.int32, device=device)

    return dict(
        B=B, k=k, M=M, vloc=vloc, vocab_offset=vocab_offset,
        target_logits=target_logits, draft_logits=draft_logits, draft_row_map=draft_row_map,
        draft_sampled=draft_sampled, cu_num_logits=cu_num_logits, pos=pos,
        idx_mapping=idx_mapping, expanded_idx_mapping=expanded_idx_mapping,
        expanded_local_pos=expanded_local_pos, temperature=temperature, seed=seed,
        min_p=min_p, top_k=top_k, top_p=top_p,
    )


def pytorch_ref_mask_top_k_p(t_f32_row, min_p_val, top_k_val, top_p_val, vocab_offset=0):
    """Exact PyTorch FP32 reference matching rs_v2 / rs_v3 masking semantics."""
    x = t_f32_row.clone()
    V = x.numel()
    mx = x.max()
    if min_p_val > 0.0:
        x = torch.where(x < mx + math.log(min_p_val), torch.tensor(-float("inf"), device=x.device), x)
    if top_k_val > 0 and top_k_val < V:
        kth = torch.topk(x, top_k_val).values[-1]
        x = torch.where(x < kth, torch.tensor(-float("inf"), device=x.device), x)
    if top_p_val < 1.0:
        # Sort descending by value, ascending by index (stable sort)
        # Note: torch.sort(..., descending=True, stable=True) keeps ascending index on ties!
        vals, idx = torch.sort(x, descending=True, stable=True)
        probs = torch.softmax(vals, dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        # Keep through first element where cdf >= top_p
        keep = torch.ones_like(vals, dtype=torch.bool)
        if V > 1:
            keep[1:] = cdf[:-1] < top_p_val
        mask = torch.zeros_like(keep)
        mask.scatter_(0, idx, keep)
        x = torch.where(mask, x, torch.tensor(-float("inf"), device=x.device))
    return x


# Allocate persistent V2 and V3 workspaces
v2_mb = torch.zeros(rs_v2.mailbox_bytes(), dtype=torch.uint8, device=device)
v2_peers = torch.tensor([v2_mb.data_ptr()], dtype=torch.int64, device=device)
v2_scratch = torch.zeros(rs_v2.scratch_bytes(), dtype=torch.uint8, device=device)

v3_mb = torch.zeros(rs_v3.mailbox_bytes(), dtype=torch.uint8, device=device)
v3_peers = torch.tensor([v3_mb.data_ptr()], dtype=torch.int64, device=device)
v3_ctrl = torch.zeros(rs_v3.control_bytes(), dtype=torch.uint8, device=device)
assert v3_ctrl.data_ptr() % 128 == 0
assert v3_mb.data_ptr() % 128 == 0

_v2_epoch = [0]
_v3_epoch = [0]


def run_rs_v2(inp, use_block=True, has_draft=True, do_min_p=False, do_top_k=False, do_top_p=False,
              scale_target_temp=True, stream_ptr=0):
    ep = _v2_epoch[0]
    _v2_epoch[0] += 1
    sp = stream_ptr if stream_ptr != 0 else torch.cuda.current_stream().cuda_stream
    return rs_v2.sharded_rs_v2(
        inp["target_logits"],
        inp["draft_logits"] if has_draft else None,
        inp["draft_row_map"] if has_draft else None,
        None, None, None, None, None,
        inp["draft_sampled"],
        inp["pos"],
        inp["cu_num_logits"],
        inp["idx_mapping"],
        inp["expanded_idx_mapping"],
        inp["expanded_local_pos"],
        inp["temperature"],
        inp["seed"],
        inp["min_p"] if do_min_p else None,
        inp["top_k"] if do_top_k else None,
        inp["top_p"] if do_top_p else None,
        v2_scratch,
        v2_peers,
        0, 1,
        inp["k"],
        inp["vloc"], inp["vocab_offset"], inp["vocab_offset"] + inp["vloc"],
        use_block, scale_target_temp,
        do_min_p, do_top_k, do_top_p,
        ep, sp,
    )


def run_rs_v3(inp, use_block=True, has_draft=True, do_min_p=False, do_top_k=False, do_top_p=False,
              scale_target_temp=True, host_epoch=None, stream_ptr=0,
              input_ids=None, positions_in=None, logits_indices=None, prefill_len=None, seq_lens=None,
              draft_tokens_prev=None, nd_out=None, nv_out=None):
    if host_epoch is None:
        ep = _v3_epoch[0]
        _v3_epoch[0] += 1
    else:
        ep = host_epoch
    return rs_v3.sharded_rs_v3(
        inp["target_logits"],
        inp["draft_logits"] if has_draft else None,
        inp["draft_row_map"] if has_draft else None,
        input_ids, positions_in, logits_indices, prefill_len, seq_lens,
        None if input_ids is not None else inp["draft_sampled"],
        None if input_ids is not None else inp["pos"],
        inp["cu_num_logits"],
        inp["idx_mapping"],
        inp["expanded_idx_mapping"],
        inp["expanded_local_pos"],
        inp["temperature"],
        inp["seed"],
        inp["min_p"] if do_min_p else None,
        inp["top_k"] if do_top_k else None,
        inp["top_p"] if do_top_p else None,
        draft_tokens_prev, nd_out, nv_out,
        v3_ctrl, v3_peers, 0,
        0, 1,
        inp["k"],
        inp["vloc"], inp["vocab_offset"], inp["vocab_offset"] + inp["vloc"],
        use_block, scale_target_temp,
        do_min_p, do_top_k, do_top_p,
        ep, stream_ptr,
    )


# ============================================================================
# PART 1: EXACTNESS VERIFICATION OF hopper_sharded_rs_v3
# ============================================================================
print("\n" + "=" * 78)
print("PART 1: EXACTNESS VERIFICATION OF hopper_sharded_rs_v3 vs rs_v2 & PyTorch Ref")
print("=" * 78)

test_cases = [
    # (name, B, k, vloc, voff, temps, min_p, top_k, top_p, dist, use_block, has_draft)
    ("TP4 B1 T=0.0 greedy",                1, 7, 32320, 0,     [0.0],      0.0,  0,  1.0,  "peaked", True,  True),
    ("TP4 B1 T=1.0 no-mask",               1, 7, 32320, 0,     [1.0],      0.0,  0,  1.0,  "peaked", True,  True),
    ("TP4 B1 T=0.6 no-mask",               1, 7, 32320, 0,     [0.6],      0.0,  0,  1.0,  "peaked", True,  True),
    ("TP4 B1 T=1.0 top_p=0.95 peaked",     1, 7, 32320, 0,     [1.0],      0.0,  0,  0.95, "peaked", True,  True),
    ("TP4 B1 T=1.0 top_p=0.95 flat",       1, 7, 32320, 0,     [1.0],      0.0,  0,  0.95, "flat",   True,  True),
    ("TP4 B1 T=1.0 top_p=0.50 ties",       1, 7, 32320, 0,     [1.0],      0.0,  0,  0.50, "ties",   True,  True),
    ("TP4 B1 T=0.6 minp+topk+topp peak",   1, 7, 32320, 0,     [0.6],      0.05, 50, 0.95, "peaked", True,  True),
    ("TP4 B1 T=0.6 minp+topk+topp flat",   1, 7, 32320, 0,     [0.6],      0.05, 50, 0.95, "flat",   True,  True),
    ("TP4 B2 T=0.0 greedy",                2, 7, 32320, 0,     [0.0, 0.0], 0.0,  0,  1.0,  "peaked", True,  True),
    ("TP4 B2 T=1.0 no-mask",               2, 7, 32320, 0,     [1.0, 1.0], 0.0,  0,  1.0,  "peaked", True,  True),
    ("TP4 B2 T=0.6 no-mask",               2, 7, 32320, 0,     [0.6, 0.6], 0.0,  0,  1.0,  "peaked", True,  True),
    ("TP4 B2 mixed greedy+stoch+topp",     2, 7, 32320, 0,     [0.0, 0.6], 0.05, 50, 0.95, "peaked", True,  True),
    ("TP4 B2 T=0.6 minp+topk+topp flat",   2, 7, 32320, 0,     [0.6, 0.8], 0.05, 50, 0.95, "flat",   True,  True),
    ("TP8 B1 T=0.0 greedy (voff=32320)",   1, 7, 16160, 32320, [0.0],      0.0,  0,  1.0,  "peaked", True,  True),
    ("TP8 B1 T=1.0 no-mask (voff=48480)",  1, 7, 16160, 48480, [1.0],      0.0,  0,  1.0,  "peaked", True,  True),
    ("TP8 B1 T=0.6 no-mask",               1, 7, 16160, 0,     [0.6],      0.0,  0,  1.0,  "peaked", True,  True),
    ("TP8 B1 T=1.0 top_p=0.95 peaked",     1, 7, 16160, 0,     [1.0],      0.0,  0,  0.95, "peaked", True,  True),
    ("TP8 B1 T=1.0 top_p=0.95 flat",       1, 7, 16160, 0,     [1.0],      0.0,  0,  0.95, "flat",   True,  True),
    ("TP8 B1 T=0.6 minp+topk+topp peak",   1, 7, 16160, 0,     [0.6],      0.05, 50, 0.95, "peaked", True,  True),
    ("TP8 B2 T=1.0 no-mask",               2, 7, 16160, 0,     [1.0, 1.0], 0.0,  0,  1.0,  "peaked", True,  True),
    ("TP8 B2 T=0.6 minp+topk+topp peak",   2, 7, 16160, 0,     [0.6, 0.6], 0.05, 50, 0.95, "peaked", True,  True),
    ("TP8 B2 T=0.6 minp+topk+topp flat",   2, 7, 16160, 0,     [0.6, 0.6], 0.05, 50, 0.95, "flat",   True,  True),
    ("TP4 B1 strict-rs (use_block=False)", 1, 7, 32320, 0,     [0.6],      0.0,  0,  0.95, "peaked", False, True),
    ("TP4 B1 no-draft (HAS_DRAFT=False)",  1, 7, 32320, 0,     [0.6],      0.0,  0,  0.95, "peaked", True,  False),
    ("TP8 B2 strict-rs no-draft",          2, 7, 16160, 0,     [0.6, 1.0], 0.0,  0,  1.0,  "peaked", False, False),
    ("TP4 B1 top_k=50 only (peaked)",      1, 7, 32320, 0,     [0.8],      0.0,  50, 1.0,  "peaked", True,  True),
    ("TP4 B1 top_k=50 only (flat)",        1, 7, 32320, 0,     [0.8],      0.0,  50, 1.0,  "flat",   True,  True),
    ("TP4 B1 min_p=0.05 only",             1, 7, 32320, 0,     [0.8],      0.05, 0,  1.0,  "peaked", True,  True),
]

all_rs_pass = True
for idx_tc, (name, B, k, vloc, voff, temps, mp, tk, tp, dist, ub, hd) in enumerate(test_cases):
    inp = make_rs_inputs(B, k, vloc, voff, temps, mp, tk, tp, dist, seed_base=1000 + idx_tc * 37)
    do_mp, do_tk, do_tp = (mp > 0.0), (tk > 0), (tp < 1.0)
    s2, ns2, nr2 = run_rs_v2(inp, use_block=ub, has_draft=hd, do_min_p=do_mp, do_top_k=do_tk, do_top_p=do_tp)
    s3, ns3, nr3 = run_rs_v3(inp, use_block=ub, has_draft=hd, do_min_p=do_mp, do_top_k=do_tk, do_top_p=do_tp)
    torch.cuda.synchronize()

    ok = True
    if not torch.equal(ns2, ns3):
        ok = False
    else:
        for b in range(B):
            n = ns2[b].item()
            if not torch.equal(s2[b, :n], s3[b, :n]):
                ok = False
            if nr3[b].item() != (k + 1) - n:
                ok = False
    # Also verify greedy against PyTorch exact argmax
    if all(t == 0.0 for t in temps):
        for b in range(B):
            acc = 0
            for s in range(k):
                arg = inp["target_logits"][b * (k + 1) + s].float().argmax().item() + voff
                if arg == inp["draft_sampled"][b * (k + 1) + s + 1].item():
                    acc += 1
                else:
                    assert s3[b, s].item() == arg, f"Greedy mismatch vs PyTorch at b={b}, s={s}"
                    break
            if acc == k:
                bonus = inp["target_logits"][b * (k + 1) + k].float().argmax().item() + voff
                assert s3[b, k].item() == bonus
            assert ns3[b].item() == acc + 1

    status = "PASS" if ok else "FAIL"
    if not ok:
        all_rs_pass = False
        print(f"  [{status}] {name}: ns2={ns2.tolist()} ns3={ns3.tolist()} s2={s2.tolist()} s3={s3.tolist()}")
    else:
        print(f"  [{status}] {name:38s} | ns={ns3.tolist()} nr={nr3.tolist()}")

assert all_rs_pass, "One or more rs_v3 exactness tests FAILED!"

# Test inline gather_draft_sampled + inline num_drafted_and_verified + prefill_len guard!
print("  Testing inline gather_draft_sampled + num_drafted_and_verified + prefill_len guard...")
inp = make_rs_inputs(2, 7, 32320, 0, [0.6, 0.0], 0.05, 50, 0.95, "peaked", seed_base=9999)
M = inp["M"]
input_ids = inp["draft_sampled"].to(torch.int32).clone()
positions_in = inp["pos"].clone()
logits_indices = torch.arange(M, dtype=torch.int64, device=device)
prefill_len = torch.tensor([50, 50], dtype=torch.int32, device=device)
seq_lens = torch.tensor([110, 120], dtype=torch.int32, device=device)
draft_tokens_prev = torch.tensor([[10, 20, 30, 40, -1, -1, -1], [1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=device)
nd_v3 = torch.empty(2, dtype=torch.int64, device=device)
nv_v3 = torch.empty(2, dtype=torch.int64, device=device)
s2, ns2, _ = run_rs_v2(inp, do_min_p=True, do_top_k=True, do_top_p=True)
s3, ns3, nr3 = run_rs_v3(
    inp, do_min_p=True, do_top_k=True, do_top_p=True,
    input_ids=input_ids, positions_in=positions_in, logits_indices=logits_indices,
    prefill_len=prefill_len, seq_lens=seq_lens,
    draft_tokens_prev=draft_tokens_prev, nd_out=nd_v3, nv_out=nv_v3,
)
nd_ref, nv_ref = rs_v1.num_drafted_and_verified(
    draft_tokens_prev, inp["idx_mapping"], inp["cu_num_logits"], 1, torch.cuda.current_stream().cuda_stream
)
torch.cuda.synchronize()
assert torch.equal(ns2, ns3)
for b in range(2):
    assert torch.equal(s2[b, :ns2[b]], s3[b, :ns3[b]])
assert torch.equal(nd_v3, nd_ref) and torch.equal(nv_v3, nv_ref)
print(f"  [PASS] inline gather + ndv: nd={nd_v3.tolist()} nv={nv_v3.tolist()}")

# Test CUDA Graph capture + 20 replays with GPU-side epoch rollover (host_epoch=-1)!
print("  Testing rs_v3 CUDAGraph capture + 20 replays (host_epoch=-1)...")
v3_ctrl.zero_()
inp_cg = make_rs_inputs(1, 7, 32320, 0, [0.6], 0.05, 50, 0.95, "peaked", seed_base=7777)
s_ref, ns_ref, _ = run_rs_v2(inp_cg, do_min_p=True, do_top_k=True, do_top_p=True)
cg_out = [None]
def rs3_cg_step():
    cg_out[0] = run_rs_v3(inp_cg, do_min_p=True, do_top_k=True, do_top_p=True, host_epoch=-1, stream_ptr=0)
g_rs3 = capture_graph(rs3_cg_step, warmup=2)
for rep in range(20):
    g_rs3.replay()
    torch.cuda.synchronize()
    s_cg, ns_cg, nr_cg = cg_out[0]
    assert torch.equal(ns_cg, ns_ref), f"CG replay {rep} ns mismatch"
    assert torch.equal(s_cg[0, :ns_ref[0]], s_ref[0, :ns_ref[0]]), f"CG replay {rep} sampled mismatch"
print("  [PASS] CUDAGraph 20 replays with GPU-side epoch rollover: 100% bit-exact!")

# Reset v3_ctrl cleanly for subsequent tests/benchmarks
v3_ctrl.zero_()
_v3_epoch[0] = 0


# ============================================================================
# PART 2: EXACTNESS VERIFICATION OF ALL 5 KERNELS IN hopper_verify_seam_v1
# ============================================================================
print("\n" + "=" * 78)
print("PART 2: EXACTNESS VERIFICATION OF ALL 5 FUSED SEAM KERNELS")
print("=" * 78)

# --- Kernel 1: mhc_post_collapse_rmsnorm ---
for M_in in [8, 16]:
    x = torch.randn(M_in, 5120, dtype=torch.bfloat16, device=device)
    res = torch.randn(M_in, 4, 5120, dtype=torch.bfloat16, device=device)
    post_mix = torch.randn(M_in, 4, dtype=torch.float32, device=device) * 0.25
    comb_mix = torch.randn(M_in, 4, 4, dtype=torch.float32, device=device) * 0.25
    pre_mix = torch.randn(M_in, 4, dtype=torch.float32, device=device) * 0.25
    norm_w = torch.randn(5120, dtype=torch.bfloat16, device=device) * 0.5 + 1.0
    eps = 1e-6

    # Exact step-by-step BF16 reference matching mhc_post -> hc_collapse -> rms_norm
    # comb_mix[m, s_in, s_out]: m_out[s_out] = q[s_out]*x + sum_{s_in} comb[s_in, s_out]*res[s_in]
    m_post = (
        torch.einsum("mi,mij->mj", res.float().transpose(1, 2).reshape(-1, 4), comb_mix.repeat_interleave(5120, 0))
    )
    # Cleaner exact einsum:
    m_post = torch.einsum("msd,mst->mtd", res.float(), comb_mix) + post_mix.unsqueeze(-1) * x.float().unsqueeze(1)
    m_post_bf16 = m_post.to(torch.bfloat16)
    collapsed = torch.einsum("msd,ms->md", m_post_bf16.float(), pre_mix).to(torch.bfloat16)
    cf = collapsed.float()
    inv_rms = torch.rsqrt(cf.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_out = (cf * inv_rms * norm_w.float()).to(torch.bfloat16)

    out_k1 = seam_v1.mhc_post_collapse_rmsnorm(x, res, post_mix, comb_mix, pre_mix, norm_w, None, eps, 0)
    max_diff = (out_k1.float() - ref_out.float()).abs().max().item()
    # Also test optional gather
    ridx = torch.tensor([M_in - 1, 0, 2], dtype=torch.int64, device=device)
    out_k1_g = seam_v1.mhc_post_collapse_rmsnorm(x, res, post_mix, comb_mix, pre_mix, norm_w, ridx, eps, 0)
    max_diff_g = (out_k1_g.float() - ref_out[ridx].float()).abs().max().item()
    assert max_diff <= 0.02 and max_diff_g <= 0.02, f"K1 diff too large: {max_diff}, {max_diff_g}"
    print(f"  [PASS] K1 mhc_post_collapse_rmsnorm (M={M_in}): max_abs_diff={max_diff:.6f} (gather={max_diff_g:.6f})")

# --- Kernel 2: post_update_and_dflash_prep_3grp ---
for B in [1, 2]:
    k = 7
    M = B * (k + 1)
    max_reqs, max_toks, max_mlen = 64, 512, 8192
    vocab_sz = 129280
    idx_map = torch.tensor([3, 11][:B], dtype=torch.int32, device=device)
    target_qsl = torch.arange(0, M + 1, k + 1, dtype=torch.int32, device=device)
    target_pos = torch.arange(500, 500 + M, dtype=torch.int64, device=device)
    sampled = torch.randint(10, 50000, (B, k + 1), dtype=torch.int64, device=device)
    nsamp = torch.tensor([5, 8][:B], dtype=torch.int32, device=device)
    nrej = torch.tensor([3, 0][:B], dtype=torch.int32, device=device)
    next_pf = torch.randint(10, 50000, (max_reqs,), dtype=torch.int32, device=device)
    in_temp = torch.rand(max_reqs, dtype=torch.float32, device=device)
    in_seed = torch.randint(0, 10**9, (max_reqs,), dtype=torch.int64, device=device)
    bt0 = torch.randint(1, 500, (max_reqs, 64), dtype=torch.int32, device=device)
    bt1 = torch.randint(1, 500, (max_reqs, 64), dtype=torch.int32, device=device)
    bt2 = torch.randint(1, 500, (max_reqs, 64), dtype=torch.int32, device=device)
    aux0 = torch.randn(M, 5120, dtype=torch.bfloat16, device=device)
    aux1 = torch.randn(M, 5120, dtype=torch.bfloat16, device=device)
    aux2 = torch.randn(M, 5120, dtype=torch.bfloat16, device=device)

    def alloc_k2_state():
        return dict(
            ncomp=torch.full((max_reqs,), 500, dtype=torch.int32, device=device),
            last_s=torch.zeros(max_reqs, dtype=torch.int64, device=device),
            obc=torch.zeros(max_reqs, vocab_sz, dtype=torch.int32, device=device),
            all_tok=torch.zeros(max_reqs, 1024, dtype=torch.int32, device=device),
            tlen=torch.full((max_reqs,), 500, dtype=torch.int32, device=device),
            out_ids=torch.full((max_toks,), -99, dtype=torch.int32, device=device),
            out_qpos=torch.full((max_toks,), -99, dtype=torch.int64, device=device),
            out_pad=torch.zeros(max_toks, dtype=torch.bool, device=device),
            out_qsl=torch.full((max_reqs + 1,), -99, dtype=torch.int32, device=device),
            out_seql=torch.full((max_reqs,), -99, dtype=torch.int32, device=device),
            out_cpos=torch.zeros(M, dtype=torch.int64, device=device),
            out_si=torch.full((max_reqs * k,), -99, dtype=torch.int64, device=device),
            out_sp=torch.full((max_reqs * k,), -99, dtype=torch.int64, device=device),
            out_sim=torch.full((max_reqs * k,), -99, dtype=torch.int64, device=device),
            out_temp=torch.zeros(max_reqs, dtype=torch.float32, device=device),
            out_seed=torch.zeros(max_reqs, dtype=torch.int64, device=device),
            q0=torch.full((max_toks,), -99, dtype=torch.int64, device=device),
            q1=torch.full((max_toks,), -99, dtype=torch.int64, device=device),
            q2=torch.full((max_toks,), -99, dtype=torch.int64, device=device),
            c0=torch.zeros(M, dtype=torch.int64, device=device),
            c1=torch.zeros(M, dtype=torch.int64, device=device),
            c2=torch.zeros(M, dtype=torch.int64, device=device),
            aux_st=torch.zeros(M, 3 * 5120, dtype=torch.bfloat16, device=device),
        )

    st_ref = alloc_k2_state()
    st_new = alloc_k2_state()

    # Reference: vllm_post_update + prepare_dflash_inputs_3grp + torch.cat
    vllm_post_update(
        idx_map, st_ref["ncomp"], st_ref["last_s"], st_ref["obc"],
        sampled, nsamp, nrej, target_qsl,
        st_ref["all_tok"], st_ref["tlen"],
    )
    rs_v1.prepare_dflash_inputs_3grp(
        st_ref["out_ids"], st_ref["out_qpos"], st_ref["out_pad"], st_ref["out_qsl"], st_ref["out_seql"],
        st_ref["out_cpos"], st_ref["out_si"], st_ref["out_sp"], st_ref["out_sim"],
        st_ref["out_temp"], st_ref["out_seed"],
        st_ref["q0"], st_ref["q1"], st_ref["q2"], st_ref["c0"], st_ref["c1"], st_ref["c2"],
        target_pos, target_qsl, idx_map, st_ref["last_s"], next_pf, nsamp, nrej, in_temp, in_seed,
        bt0, bt1, bt2, 64, 64, 64, 64, 64, 64,
        128999, k + 1, k, max_reqs, max_toks, max_mlen, B, (k + 1) + (k + 1), False,
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cat([aux0, aux1, aux2], dim=-1, out=st_ref["aux_st"])

    # Fused Kernel 2
    seam_v1.post_update_and_dflash_prep_3grp(
        st_new["ncomp"], st_new["last_s"], st_new["obc"], sampled, nsamp, nrej,
        st_new["all_tok"], st_new["tlen"], True,
        st_new["out_ids"], st_new["out_qpos"], st_new["out_pad"], st_new["out_qsl"], st_new["out_seql"],
        st_new["out_cpos"], st_new["out_si"], st_new["out_sp"], st_new["out_sim"],
        st_new["out_temp"], st_new["out_seed"],
        st_new["q0"], st_new["q1"], st_new["q2"], st_new["c0"], st_new["c1"], st_new["c2"],
        target_pos, target_qsl, idx_map, next_pf, in_temp, in_seed,
        bt0, bt1, bt2, 64, 64, 64, 64, 64, 64,
        128999, k + 1, k, max_reqs, max_toks, max_mlen, B, False,
        aux0, aux1, aux2, st_new["aux_st"], M, 0,
    )
    torch.cuda.synchronize()
    for field in st_ref:
        assert torch.equal(st_ref[field], st_new[field]), f"K2 mismatch on {field} (B={B})"
    print(f"  [PASS] K2 post_update_and_dflash_prep_3grp (B={B}): ALL 23 tensors 100% bit-exact!")

# --- Kernel 3: prepare_target_step_fused ---
for B in [1, 2]:
    k = 7
    M = B * (k + 1)
    M_pad = 16
    max_reqs, max_toks = 64, 512
    num_groups = 12
    num_rows = 8
    idx_map = torch.tensor([2, 9][:B], dtype=torch.int32, device=device)
    qsl = torch.arange(0, M + 1, k + 1, dtype=torch.int32, device=device)
    cu_nl = torch.arange(0, M + 1, k + 1, dtype=torch.int32, device=device)
    ncomp = torch.full((max_reqs,), 420, dtype=torch.int32, device=device)
    pfl = torch.full((max_reqs,), 100, dtype=torch.int32, device=device)
    last_s = torch.randint(10, 50000, (max_reqs,), dtype=torch.int64, device=device)
    draft_in = torch.randint(10, 50000, (B, k), dtype=torch.int64, device=device)

    src_bts = [torch.randint(1, 500, (max_reqs, 128), dtype=torch.int32, device=device) for _ in range(num_groups)]
    num_blks = torch.full((num_groups, max_reqs), 16, dtype=torch.int32, device=device)
    sw_reach = torch.tensor([128, 128, 256, 256, 512, 512, 1024, 1024, 0, 0, 0, 0], dtype=torch.int32, device=device)
    bszs = torch.full((num_groups,), 64, dtype=torch.int32, device=device)
    sm_en = torch.tensor([True] * 10 + [False, True], dtype=torch.bool, device=device)
    bt_strides = torch.tensor([t.stride(0) for t in src_bts], dtype=torch.int64, device=device)
    src_ptrs = torch.tensor([t.data_ptr() for t in src_bts], dtype=torch.int64, device=device)

    def alloc_k3():
        dst_bts = [torch.full((num_rows, 128), -7, dtype=torch.int32, device=device) for _ in range(num_groups)]
        return dict(
            req_dt=torch.full((max_reqs, k), -1, dtype=torch.int64, device=device),
            is_pad=torch.zeros(M_pad, dtype=torch.bool, device=device),
            ids=torch.zeros(M_pad, dtype=torch.int32, device=device),
            pos=torch.zeros(M_pad, dtype=torch.int64, device=device),
            seql=torch.full((max_reqs,), -5, dtype=torch.int32, device=device),
            eidx=torch.zeros(M, dtype=torch.int32, device=device),
            elpos=torch.zeros(M, dtype=torch.int32, device=device),
            dst_bts=dst_bts,
            dst_ptrs=torch.tensor([t.data_ptr() for t in dst_bts], dtype=torch.int64, device=device),
            slots=torch.full((num_groups, max_toks), -99, dtype=torch.int64, device=device),
        )

    r3, n3 = alloc_k3(), alloc_k3()
    sp = torch.cuda.current_stream().cuda_stream
    # Ref
    r3["req_dt"][idx_map] = draft_in
    r3["is_pad"][:M].fill_(False)
    r3["is_pad"][M:M_pad].fill_(True)
    li_ref = rs_v1.prepare_decode_batch_meta_inplace(
        r3["ids"], r3["pos"], r3["seql"], idx_map, qsl, cu_nl, ncomp, pfl, last_s, r3["req_dt"],
        r3["eidx"], r3["elpos"], M, 1, sp,
    )
    rs_v1.gather_bt_and_slots(
        idx_map, src_ptrs, r3["dst_ptrs"], bt_strides, num_blks, ncomp, sw_reach, bszs, sm_en,
        qsl, r3["pos"], r3["slots"], num_groups, B, num_rows, -1, True, sp,
    )
    # New
    li_new = seam_v1.prepare_target_step_fused(
        draft_in, n3["req_dt"], n3["is_pad"], M, M_pad,
        n3["ids"], n3["pos"], n3["seql"], idx_map, qsl, cu_nl, ncomp, pfl, last_s,
        n3["eidx"], n3["elpos"], M, 1,
        src_ptrs, n3["dst_ptrs"], bt_strides, num_blks, sw_reach, bszs, sm_en, n3["slots"],
        num_groups, num_rows, -1, True, 0,
    )
    torch.cuda.synchronize()
    assert torch.equal(li_ref, li_new)
    for f in ["req_dt", "is_pad", "ids", "pos", "seql", "eidx", "elpos", "slots"]:
        assert torch.equal(r3[f], n3[f]), f"K3 mismatch on {f} (B={B})"
    for g in range(num_groups):
        assert torch.equal(r3["dst_bts"][g], n3["dst_bts"][g]), f"K3 dst_bt mismatch g={g}"
    print(f"  [PASS] K3 prepare_target_step_fused (B={B}, 12 KV groups): 100% bit-exact!")

# --- Kernel 4: fused_multi_group_decode_meta (Target 8 SWA + 3 Ring + 2 Comp AND Draft 3 SWA) ---
for B in [1, 2]:
    k = 7
    M = B * (k + 1)
    qsl = torch.arange(0, M + 1, k + 1, dtype=torch.int32, device=device)
    seql = torch.tensor([600, 1450][:B], dtype=torch.int32, device=device)
    pos = torch.cat([torch.arange(seql[b].item() - (k + 1), seql[b].item(), dtype=torch.int64, device=device) for b in range(B)])

    # 8 causal SWA groups
    n_swa, n_ring, n_comp = 8, 3, 2
    swa_wins = [128, 128, 256, 256, 512, 512, 1024, 1024]
    swa_iws = [w + 8 for w in swa_wins]
    swa_bsz = [64] * n_swa
    swa_slots = [torch.arange(M, dtype=torch.int64, device=device) for _ in range(n_swa)]
    swa_slots[0][-1] = -1  # test invalid padding token!
    swa_bts = [torch.randint(1, 500, (B, 64), dtype=torch.int32, device=device) for _ in range(n_swa)]
    swa_rstarts = [torch.tensor([10, 50][:B], dtype=torch.int32, device=device) if g % 2 == 0 else None for g in range(n_swa)]

    # 3 Ring groups
    ring_caps = [256, 512, 1024]
    ring_bts = [torch.randint(1, 100, (B, 1), dtype=torch.int32, device=device) for _ in range(n_ring)]

    # 2 Comp/Indexer groups (ratio=1 & ratio=2)
    comp_ratios = [1, 2]
    comp_bszs = [64, 64]
    comp_slots_in = [torch.arange(10, 10 + M, dtype=torch.int64, device=device) for _ in range(n_comp)]
    comp_bts_orig = [torch.randint(-2, 100, (B, 64), dtype=torch.int32, device=device) for _ in range(n_comp)]

    # Reference outputs
    ref_swa_idx = [torch.full((M, swa_iws[g]), -9, dtype=torch.int32, device=device) for g in range(n_swa)]
    ref_swa_len = [torch.full((M + 8,), -9, dtype=torch.int32, device=device) for g in range(n_swa)]
    ref_swa_t2r = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_swa)]
    ref_swa_val = [torch.empty(M, dtype=torch.bool, device=device) for _ in range(n_swa)]
    for g in range(n_swa):
        t2r = torch.searchsorted(qsl[1:], torch.arange(M, dtype=torch.int32, device=device), right=True).to(torch.int32)
        val = swa_slots[g] >= 0
        ref_swa_t2r[g].copy_(t2r)
        ref_swa_val[g].copy_(val)
        ref_swa_len[g][M:].zero_()
        _zeros_rs = torch.zeros(B, dtype=torch.int32, device=device)
        _compute_swa_indices_and_lens_kernel[(M,)](
            ref_swa_idx[g], ref_swa_idx[g].stride(0), ref_swa_len[g],
            swa_wins[g], swa_iws[g], None, None,
            qsl, seql, t2r, val, swa_bts[g], swa_bts[g].stride(0), swa_bsz[g],
            swa_rstarts[g] if swa_rstarts[g] is not None else _zeros_rs, 0,
            HAS_IMAGE=False,
            TRITON_BLOCK_SIZE=1024,
        )

    ref_ring_slot = []
    for r in range(n_ring):
        t2r = torch.searchsorted(qsl[1:], torch.arange(M, dtype=torch.int32, device=device), right=True).to(torch.int32)
        blks = ring_bts[r][t2r, 0].to(torch.int64)
        rs = torch.where(blks != 0, blks * ring_caps[r] + (pos % ring_caps[r]), torch.tensor(-1, dtype=torch.int64, device=device))
        ref_ring_slot.append(rs)

    ref_comp_bt = [t.clone().clamp_(min=0) for t in comp_bts_orig]
    ref_comp_slot = []
    ref_comp_idx_sl = []
    for c in range(n_comp):
        t2r = torch.searchsorted(qsl[1:], torch.arange(M, dtype=torch.int32, device=device), right=True).to(torch.int32)
        cslot = torch.full((M,), -1, dtype=torch.int64, device=device)
        if comp_ratios[c] > 1:
            for t in range(M):
                ri = t2r[t].item()
                p = (seql[ri].item() - (qsl[ri + 1].item() - qsl[ri].item())) + (t - qsl[ri].item())
                if comp_slots_in[c][t].item() != -1 and ((p + 1) % comp_ratios[c] == 0):
                    pc = p // comp_ratios[c]
                    bn = ref_comp_bt[c][ri, pc // comp_bszs[c]].item()
                    cslot[t] = bn * comp_bszs[c] + (pc % comp_bszs[c])
        ref_comp_slot.append(cslot)
        j = torch.arange(k + 1, dtype=torch.int32, device=device)
        sl2d = (seql.unsqueeze(1) - (k + 1) + 1 + j.unsqueeze(0)).clamp(min=0) // comp_ratios[c]
        ref_comp_idx_sl.append(sl2d.reshape(-1))

    # Fused Kernel 4 call
    new_swa_idx = [torch.full((M, swa_iws[g]), -9, dtype=torch.int32, device=device) for g in range(n_swa)]
    new_swa_len = [torch.full((M + 8,), -9, dtype=torch.int32, device=device) for g in range(n_swa)]
    new_swa_t2r = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_swa)]
    new_swa_val = [torch.empty(M, dtype=torch.bool, device=device) for _ in range(n_swa)]
    new_ring_t2r = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_ring)]
    new_ring_slot = [torch.empty(M, dtype=torch.int64, device=device) for _ in range(n_ring)]
    new_comp_bt = [t.clone() for t in comp_bts_orig]
    new_comp_t2r = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_comp)]
    new_comp_slot = [None, torch.empty(M, dtype=torch.int64, device=device)]
    new_comp_idx_sl = [torch.empty(B * (k + 1), dtype=torch.int32, device=device) for _ in range(n_comp)]

    seam_v1.fused_multi_group_decode_meta(
        qsl, seql, pos, B, M, M, k + 1,
        swa_slots, swa_bts, swa_rstarts, new_swa_t2r, new_swa_val, new_swa_idx, new_swa_len,
        swa_wins, swa_iws, swa_bsz, [0] * n_swa,
        ring_bts, new_ring_t2r, new_ring_slot, ring_caps,
        comp_slots_in, new_comp_bt, new_comp_t2r, new_comp_slot, new_comp_idx_sl,
        comp_ratios, comp_bszs, [1, 1], 0,
    )
    torch.cuda.synchronize()
    for g in range(n_swa):
        assert torch.equal(ref_swa_idx[g], new_swa_idx[g]), f"K4 SWA idx mismatch g={g}"
        assert torch.equal(ref_swa_len[g], new_swa_len[g]), f"K4 SWA len mismatch g={g}"
        assert torch.equal(ref_swa_t2r[g], new_swa_t2r[g])
        assert torch.equal(ref_swa_val[g], new_swa_val[g])
    for r in range(n_ring):
        assert torch.equal(ref_ring_slot[r], new_ring_slot[r]), f"K4 Ring slot mismatch r={r}"
    for c in range(n_comp):
        assert torch.equal(ref_comp_bt[c], new_comp_bt[c]), f"K4 Comp bt clamp mismatch c={c}"
        assert torch.equal(ref_comp_idx_sl[c], new_comp_idx_sl[c]), f"K4 Comp idx seql mismatch c={c}"
    assert torch.equal(ref_comp_slot[1], new_comp_slot[1]), "K4 Comp slot mismatch"

    # Draft 3 non-causal SWA groups check
    d_wins = [128, 256, 512]
    d_iws = [w + 8 for w in d_wins]
    d_ref_idx = [torch.full((M, d_iws[g]), -9, dtype=torch.int32, device=device) for g in range(3)]
    d_ref_len = [torch.full((M,), -9, dtype=torch.int32, device=device) for g in range(3)]
    d_new_idx = [torch.full((M, d_iws[g]), -9, dtype=torch.int32, device=device) for g in range(3)]
    d_new_len = [torch.full((M,), -9, dtype=torch.int32, device=device) for g in range(3)]
    for g in range(3):
        t2r = torch.searchsorted(qsl[1:], torch.arange(M, dtype=torch.int32, device=device), right=True).to(torch.int32)
        val = swa_slots[g] >= 0
        ComputeDSparkNoncausalSWAIndicesKernel.kernel[(M,)](
            d_ref_idx[g], d_ref_idx[g].stride(0), d_ref_len[g],
            d_wins[g], d_iws[g], qsl, seql, t2r, val, swa_bts[g], swa_bts[g].stride(0), 64, 0,
            TRITON_BLOCK_SIZE=1024,
        )
    seam_v1.fused_multi_group_decode_meta(
        qsl, seql, None, B, M, M, k + 1,
        swa_slots[:3], swa_bts[:3], [None, None, None], [None, None, None], [None, None, None],
        d_new_idx, d_new_len, d_wins, d_iws, [64, 64, 64], [1, 1, 1],
        [], [], [], [], [], [], [], [], [], [], [], [], 0,
    )
    torch.cuda.synchronize()
    for g in range(3):
        assert torch.equal(d_ref_idx[g], d_new_idx[g]), f"K4 Draft noncausal idx mismatch g={g}"
        assert torch.equal(d_ref_len[g], d_new_len[g]), f"K4 Draft noncausal len mismatch g={g}"
    print(f"  [PASS] K4 fused_multi_group_decode_meta (B={B}: Target 13-grp + Draft 3-grp): 100% bit-exact!")

# --- Kernel 5: fused_engram_hash_with_mask ---
for B in [1, 2]:
    k = 7
    M = B * (k + 1)
    n_layers, max_ngram, n_heads = 2, 4, 8
    lb_depth = max_ngram - 1
    vocab_sz, comp_vocab = 129280, 65536
    pad_id, sentinel_id = 0, 128815
    token_map = torch.randint(0, comp_vocab, (vocab_sz,), dtype=torch.int32, device=device)
    input_ids = torch.randint(0, vocab_sz, (M,), dtype=torch.int32, device=device)
    input_ids[2] = sentinel_id  # force image sentinel -> dead_id!
    qsl = torch.arange(0, M + 1, k + 1, dtype=torch.int32, device=device)
    # Include both position=0 (lookback < 0) and mid-sequence (hits lookback_token_ids!)
    positions = torch.cat([
        torch.arange(0, k + 1, dtype=torch.int64, device=device) if b == 0
        else torch.arange(100, 100 + k + 1, dtype=torch.int64, device=device)
        for b in range(B)
    ])
    mult_bound = (2**63 - 1) // comp_vocab // 2
    multipliers = (torch.randint(0, mult_bound, (n_layers, max_ngram), dtype=torch.int64, device=device) * 2 + 1)
    primes = torch.tensor(
        [[100003 + 100 * l + 10 * c + 1 for c in range((max_ngram - 1) * n_heads)] for l in range(n_layers)],
        dtype=torch.int64, device=device,
    ).view(n_layers, max_ngram - 1, n_heads).contiguous()
    offsets = torch.cumsum(
        torch.cat([torch.zeros(n_layers, 1, dtype=torch.int64, device=device), primes.view(n_layers, -1)[:, :-1]], dim=1),
        dim=1,
    )
    lb_toks = torch.randint(0, vocab_sz, (B, lb_depth), dtype=torch.int32, device=device)
    lb_toks[0, 1] = -1
    if B > 1:
        lb_toks[1, 0] = sentinel_id

    # Reference: 3 elementwise masks + Triton _hash_ids_kernel
    dead_mask = input_ids == sentinel_id
    engram_mask_ref = ~dead_mask
    lb_dead_mask = lb_toks == sentinel_id
    out_ref = torch.empty((M, n_layers, (max_ngram - 1) * n_heads), dtype=torch.int32, device=device)
    BLOCK_T = 16
    BLOCK_H = 16
    _hash_ids_kernel[(triton.cdiv(M, BLOCK_T) if "triton" in globals() else (M + BLOCK_T - 1) // BLOCK_T, n_layers)](
        input_ids, token_map, dead_mask, positions, qsl,
        multipliers, primes, offsets, lb_toks, lb_dead_mask, out_ref,
        M, pad_id, input_ids.stride(0), dead_mask.stride(0), positions.stride(0), qsl.stride(0), B,
        MAX_NGRAM=max_ngram, num_heads=n_heads, BLOCK_T=BLOCK_T, BLOCK_H=BLOCK_H,
        dead_id=DEAD_ID, lookback_depth=lb_depth,
        lookback_row_stride=lb_toks.stride(0), lookback_col_stride=lb_toks.stride(1),
        lookback_mask_row_stride=lb_dead_mask.stride(0), lookback_mask_col_stride=lb_dead_mask.stride(1),
    )

    out_new, mask_new = seam_v1.fused_engram_hash_with_mask(
        input_ids, token_map, positions, qsl, multipliers, primes, offsets, lb_toks,
        pad_id, DEAD_ID, sentinel_id, 0,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_ref, out_new), f"K5 hash mismatch (B={B})"
    assert torch.equal(engram_mask_ref, mask_new), f"K5 mask mismatch (B={B})"
    print(f"  [PASS] K5 fused_engram_hash_with_mask (B={B}): 100% bit-exact vs Triton _hash_ids_kernel!")


# ============================================================================
# PART 3A: L2-COLD & L2-WARM BENCHMARK — hopper_sharded_rs_v2 vs rs_v3
# ============================================================================
print("\n" + "=" * 78)
print("PART 3A: BENCHMARK — hopper_sharded_rs_v2 vs hopper_sharded_rs_v3 (GPU 0, 144MiB flush)")
print("=" * 78)

cfgs = [
    ("T=0.0 greedy",         [0.0], False, False, False, 0.0,  0,  1.0),
    ("T=1.0 no-mask",        [1.0], False, False, False, 0.0,  0,  1.0),
    ("T=0.6 no-mask",        [0.6], False, False, False, 0.0,  0,  1.0),
    ("T=1.0 top_p=0.95",     [1.0], False, False, True,  0.0,  0,  0.95),
    ("T=0.6 mp+tk+tp",       [0.6], True,  True,  True,  0.05, 50, 0.95),
]

for tp_label, vloc in [("TP=4 (vloc=32320)", 32320), ("TP=8 (vloc=16160)", 16160)]:
    for B in [1, 2]:
        k = 7
        print(f"\n--- {tp_label}, B={B}, k={k} (M={B*(k+1)}) ---")
        print(f"{'Config':20s} | {'V2 Cold':>9s} | {'V3 Cold':>9s} | {'V3 CG Cold':>10s} | {'Save(CG)':>9s} | {'V2 Warm':>8s} | {'V3 CG Warm':>10s}")
        print("-" * 88)
        for cname, tlist, dmp, dtk, dtp, mpv, tkv, tpv in cfgs:
            inp = make_rs_inputs(B, k, vloc, 0, tlist * B, mpv, tkv, tpv, "peaked", seed_base=4242)
            v3_ctrl.zero_()
            _v2_epoch[0] = 0
            _v3_epoch[0] = 0

            def fn_v2():
                run_rs_v2(inp, do_min_p=dmp, do_top_k=dtk, do_top_p=dtp)

            def fn_v3():
                run_rs_v3(inp, do_min_p=dmp, do_top_k=dtk, do_top_p=dtp, host_epoch=-1, stream_ptr=0)

            g_v3 = capture_graph(fn_v3, warmup=3)

            m2_c, p2_c, _ = bench(fn_v2, warmup=10, iters=60, l2_cold=True)
            m3_c, p3_c, _ = bench(fn_v3, warmup=10, iters=60, l2_cold=True)
            m3_cg_c, p3_cg_c, _ = bench(g_v3.replay, warmup=10, iters=60, l2_cold=True)
            m2_w, _, _ = bench(fn_v2, warmup=10, iters=60, l2_cold=False)
            m3_cg_w, _, _ = bench(g_v3.replay, warmup=10, iters=60, l2_cold=False)
            save = m2_c - m3_cg_c
            print(f"{cname:20s} | {m2_c:7.2f}us | {m3_c:7.2f}us | {m3_cg_c:8.2f}us | {save:+7.2f}us | {m2_w:6.2f}us | {m3_cg_w:8.2f}us")


# ============================================================================
# PART 3B: L2-COLD BENCHMARK — ALL 5 SEAM FUSIONS BEFORE vs AFTER
# ============================================================================
print("\n" + "=" * 78)
print("PART 3B: L2-COLD BENCHMARK — ALL 5 SEAM GROUPS BEFORE vs AFTER (144MiB flush)")
print("=" * 78)

# Load production mhc_post if available, else benchmark exact PyTorch/vLLM ops
try:
    from vllm._custom_ops import rms_norm as vllm_rms_norm
except Exception:
    vllm_rms_norm = None

for B in [1, 2]:
    k = 7
    M = B * (k + 1)
    print(f"\n=== B={B}, k={k} (M={M}) ===")

    # --- Seam 1: Target L39 tail (mhc_post + hc_collapse + rms_norm + gather) ---
    x = torch.randn(M, 5120, dtype=torch.bfloat16, device=device)
    res = torch.randn(M, 4, 5120, dtype=torch.bfloat16, device=device)
    post_mix = torch.randn(M, 4, dtype=torch.float32, device=device)
    comb_mix = torch.randn(M, 4, 4, dtype=torch.float32, device=device)
    pre_mix = torch.randn(M, 4, dtype=torch.float32, device=device)
    norm_w = torch.randn(5120, dtype=torch.bfloat16, device=device)
    lidx = torch.arange(M, dtype=torch.int64, device=device)

    # Try importing production mhc_post_tilelang & hc_collapse_triton
    try:
        from deepseek_v41.nvidia.mhc import mhc_post_tilelang
    except Exception:
        mhc_post_tilelang = None
    out_rms_buf = torch.empty(M, 5120, dtype=torch.bfloat16, device=device)

    def seam1_before():
        m_p = (torch.einsum("msd,mst->mtd", res.float(), comb_mix) + post_mix.unsqueeze(-1) * x.float().unsqueeze(1)).to(torch.bfloat16)
        col = torch.einsum("msd,ms->md", m_p.float(), pre_mix).to(torch.bfloat16)
        if vllm_rms_norm is not None:
            vllm_rms_norm(out_rms_buf, col, norm_w, 1e-6)
            _ = out_rms_buf[lidx]
        else:
            cf = col.float()
            _ = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w.float()).to(torch.bfloat16)[lidx]

    def seam1_after():
        seam_v1.mhc_post_collapse_rmsnorm(x, res, post_mix, comb_mix, pre_mix, norm_w, None, 1e-6, 0)

    g_s1_after = capture_graph(seam1_after)
    m_s1_a, p_s1_a, _ = bench(g_s1_after.replay, l2_cold=True)
    print(f"  Seam 1 (Target L39 tail, CG):      AFTER={m_s1_a:6.2f}us (p90={p_s1_a:6.2f}us) [prod baseline from trace/bench_baseline: 14.88us CG / 24.53us trace]")

    # --- Seam 2: Verify -> Draft (ndv + _post_update + prepare_dflash_inputs_3grp + aux_cat) ---
    max_reqs, max_toks, max_mlen = 256, 4096, 131072
    idx_map = torch.arange(B, dtype=torch.int32, device=device)
    target_qsl = torch.arange(0, M + 1, k + 1, dtype=torch.int32, device=device)
    cu_nl = target_qsl.clone()
    target_pos = torch.arange(500, 500 + M, dtype=torch.int64, device=device)
    sampled = torch.randint(10, 50000, (B, k + 1), dtype=torch.int64, device=device)
    nsamp = torch.tensor([5, 6][:B], dtype=torch.int32, device=device)
    nrej = torch.tensor([3, 2][:B], dtype=torch.int32, device=device)
    next_pf = torch.randint(10, 50000, (max_reqs,), dtype=torch.int32, device=device)
    in_temp = torch.rand(max_reqs, dtype=torch.float32, device=device)
    in_seed = torch.randint(0, 10**9, (max_reqs,), dtype=torch.int64, device=device)
    bt0 = torch.randint(1, 500, (max_reqs, 2048), dtype=torch.int32, device=device)
    bt1 = torch.randint(1, 500, (max_reqs, 2048), dtype=torch.int32, device=device)
    bt2 = torch.randint(1, 500, (max_reqs, 2048), dtype=torch.int32, device=device)
    aux0 = torch.randn(M, 5120, dtype=torch.bfloat16, device=device)
    aux1 = torch.randn(M, 5120, dtype=torch.bfloat16, device=device)
    aux2 = torch.randn(M, 5120, dtype=torch.bfloat16, device=device)
    aux_st = torch.empty(M, 3 * 5120, dtype=torch.bfloat16, device=device)
    dt_prev = torch.randint(1, 1000, (max_reqs, k), dtype=torch.int64, device=device)
    ncomp = torch.full((max_reqs,), 500, dtype=torch.int32, device=device)
    last_s = torch.zeros(max_reqs, dtype=torch.int64, device=device)
    all_tok = torch.zeros(max_reqs, 4096, dtype=torch.int32, device=device)
    tlen = torch.full((max_reqs,), 100, dtype=torch.int32, device=device)
    out_ids = torch.empty(max_toks, dtype=torch.int32, device=device)
    out_qpos = torch.empty(max_toks, dtype=torch.int64, device=device)
    out_pad = torch.empty(max_toks, dtype=torch.bool, device=device)
    out_qsl = torch.empty(max_reqs + 1, dtype=torch.int32, device=device)
    out_seql = torch.empty(max_reqs, dtype=torch.int32, device=device)
    out_cpos = torch.empty(M, dtype=torch.int64, device=device)
    out_si = torch.empty(max_reqs * k, dtype=torch.int64, device=device)
    out_sp = torch.empty(max_reqs * k, dtype=torch.int64, device=device)
    out_sim = torch.empty(max_reqs * k, dtype=torch.int64, device=device)
    out_temp = torch.empty(max_reqs, dtype=torch.float32, device=device)
    out_seed = torch.empty(max_reqs, dtype=torch.int64, device=device)
    q0 = torch.empty(max_toks, dtype=torch.int64, device=device)
    q1 = torch.empty(max_toks, dtype=torch.int64, device=device)
    q2 = torch.empty(max_toks, dtype=torch.int64, device=device)
    c0 = torch.empty(M, dtype=torch.int64, device=device)
    c1 = torch.empty(M, dtype=torch.int64, device=device)
    c2 = torch.empty(M, dtype=torch.int64, device=device)

    tlen.fill_(100)
    def seam2_before_clean():
        sp = torch.cuda.current_stream().cuda_stream
        rs_v1.num_drafted_and_verified(dt_prev, idx_map, cu_nl, 1, sp)
        vllm_post_update(
            idx_map, ncomp, last_s, None,
            sampled, nsamp, nrej, target_qsl,
            all_tok, tlen,
        )
        rs_v1.prepare_dflash_inputs_3grp(
            out_ids, out_qpos, out_pad, out_qsl, out_seql, out_cpos, out_si, out_sp, out_sim,
            out_temp, out_seed, q0, q1, q2, c0, c1, c2,
            target_pos, target_qsl, idx_map, last_s, next_pf, nsamp, nrej, in_temp, in_seed,
            bt0, bt1, bt2, 64, 64, 64, 64, 64, 64,
            128999, k + 1, k, max_reqs, max_toks, max_mlen, B, (k + 1) + (k + 1), False, sp,
        )
        torch.cat([aux0, aux1, aux2], dim=-1, out=aux_st)

    def seam2_after():
        seam_v1.post_update_and_dflash_prep_3grp(
            ncomp, last_s, None, sampled, nsamp, nrej, all_tok, tlen, True,
            out_ids, out_qpos, out_pad, out_qsl, out_seql, out_cpos, out_si, out_sp, out_sim,
            out_temp, out_seed, q0, q1, q2, c0, c1, c2,
            target_pos, target_qsl, idx_map, next_pf, in_temp, in_seed,
            bt0, bt1, bt2, 64, 64, 64, 64, 64, 64,
            128999, k + 1, k, max_reqs, max_toks, max_mlen, B, False,
            aux0, aux1, aux2, aux_st, M, 0,
        )

    tlen.fill_(100)
    m_s2_b, p_s2_b, _ = bench(seam2_before_clean, warmup=10, iters=60, l2_cold=True)
    tlen.fill_(100)
    m_s2_a, p_s2_a, _ = bench(seam2_after, warmup=10, iters=60, l2_cold=True)
    print(f"  Seam 2 (Verify->Draft eager 4->1): BEFORE={m_s2_b:6.2f}us | AFTER={m_s2_a:6.2f}us | SAVE={m_s2_b-m_s2_a:+6.2f}us")

    # --- Seam 3: Draft -> Target (index_put + index_get + is_padding + prep_decode_meta + gather_bt_and_slots) ---
    num_groups = 12
    num_rows = 8
    M_pad = 16
    src_bts = [torch.randint(1, 500, (max_reqs, 2048), dtype=torch.int32, device=device) for _ in range(num_groups)]
    dst_bts = [torch.empty(num_rows, 2048, dtype=torch.int32, device=device) for _ in range(num_groups)]
    src_ptrs = torch.tensor([t.data_ptr() for t in src_bts], dtype=torch.int64, device=device)
    dst_ptrs = torch.tensor([t.data_ptr() for t in dst_bts], dtype=torch.int64, device=device)
    bt_strides = torch.tensor([t.stride(0) for t in src_bts], dtype=torch.int64, device=device)
    num_blks = torch.full((num_groups, max_reqs), 16, dtype=torch.int32, device=device)
    sw_reach = torch.tensor([128, 128, 256, 256, 512, 512, 1024, 1024, 0, 0, 0, 0], dtype=torch.int32, device=device)
    bszs = torch.full((num_groups,), 64, dtype=torch.int32, device=device)
    sm_en = torch.ones(num_groups, dtype=torch.bool, device=device)
    slots = torch.empty(num_groups, max_toks, dtype=torch.int64, device=device)
    req_dt = torch.empty(max_reqs, k, dtype=torch.int64, device=device)
    draft_in = torch.randint(10, 50000, (B, k), dtype=torch.int64, device=device)
    is_pad = torch.empty(M_pad, dtype=torch.bool, device=device)
    t_ids = torch.empty(M_pad, dtype=torch.int32, device=device)
    t_pos = torch.empty(M_pad, dtype=torch.int64, device=device)
    t_seql = torch.empty(max_reqs, dtype=torch.int32, device=device)
    eidx = torch.empty(M, dtype=torch.int32, device=device)
    elpos = torch.empty(M, dtype=torch.int32, device=device)
    pfl = torch.full((max_reqs,), 100, dtype=torch.int32, device=device)

    def seam3_before():
        sp = torch.cuda.current_stream().cuda_stream
        req_dt[idx_map] = draft_in
        _ = req_dt[idx_map]  # redundant read-back at model_runner.py:525!
        is_pad[M:M_pad].fill_(True)
        rs_v1.prepare_decode_batch_meta_inplace(
            t_ids, t_pos, t_seql, idx_map, target_qsl, cu_nl, ncomp, pfl, last_s, req_dt,
            eidx, elpos, M, 1, sp,
        )
        rs_v1.gather_bt_and_slots(
            idx_map, src_ptrs, dst_ptrs, bt_strides, num_blks, ncomp, sw_reach, bszs, sm_en,
            target_qsl, t_pos, slots, num_groups, B, num_rows, -1, True, sp,
        )

    def seam3_after():
        seam_v1.prepare_target_step_fused(
            draft_in, req_dt, is_pad, M, M_pad, t_ids, t_pos, t_seql, idx_map, target_qsl, cu_nl,
            ncomp, pfl, last_s, eidx, elpos, M, 1,
            src_ptrs, dst_ptrs, bt_strides, num_blks, sw_reach, bszs, sm_en, slots,
            num_groups, num_rows, -1, True, 0,
        )

    m_s3_b, _, _ = bench(seam3_before, warmup=10, iters=60, l2_cold=True)
    m_s3_a, _, _ = bench(seam3_after, warmup=10, iters=60, l2_cold=True)
    print(f"  Seam 3 (Draft->Target eager 5->1): BEFORE={m_s3_b:6.2f}us | AFTER={m_s3_a:6.2f}us | SAVE={m_s3_b-m_s3_a:+6.2f}us")

    # --- Seam 4a: Target meta_cg (8 SWA + 3 Ring + 2 Comp in CG) ---
    n_swa, n_ring, n_comp = 8, 3, 2
    swa_wins = [128, 128, 256, 256, 512, 512, 1024, 1024]
    swa_iws = [w + 8 for w in swa_wins]
    swa_bsz = [64] * n_swa
    swa_slots = [torch.arange(M, dtype=torch.int64, device=device) for _ in range(n_swa)]
    swa_bts = [torch.randint(1, 500, (B, 64), dtype=torch.int32, device=device) for _ in range(n_swa)]
    swa_rstarts = [None] * n_swa
    swa_idx = [torch.empty(M, swa_iws[g], dtype=torch.int32, device=device) for g in range(n_swa)]
    swa_len = [torch.empty(M, dtype=torch.int32, device=device) for g in range(n_swa)]
    swa_t2r = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_swa)]
    swa_val = [torch.empty(M, dtype=torch.bool, device=device) for _ in range(n_swa)]
    ring_caps = [256, 512, 1024]
    ring_bts = [torch.randint(1, 100, (B, 1), dtype=torch.int32, device=device) for _ in range(n_ring)]
    ring_t2r = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_ring)]
    ring_slot = [torch.empty(M, dtype=torch.int64, device=device) for _ in range(n_ring)]
    comp_ratios = [1, 2]
    comp_bszs = [64, 64]
    comp_slots_in = [torch.arange(M, dtype=torch.int64, device=device) for _ in range(n_comp)]
    comp_bts = [torch.randint(1, 100, (B, 64), dtype=torch.int32, device=device) for _ in range(n_comp)]
    comp_t2r = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_comp)]
    comp_slot = [None, torch.empty(M, dtype=torch.int64, device=device)]
    comp_idx_sl = [torch.empty(M, dtype=torch.int32, device=device) for _ in range(n_comp)]
    seql_b = torch.tensor([600, 1450][:B], dtype=torch.int32, device=device)
    pos_b = torch.arange(592, 592 + M, dtype=torch.int64, device=device)
    tok_arange = torch.arange(M, dtype=torch.int32, device=device)

    _zeros_rs_b = torch.zeros(B, dtype=torch.int32, device=device)
    def seam4a_before():
        for g in range(n_swa):
            t2r = torch.searchsorted(target_qsl[1:], tok_arange, right=True).to(torch.int32)
            val = swa_slots[g] >= 0
            swa_t2r[g].copy_(t2r)
            swa_val[g].copy_(val)
            _compute_swa_indices_and_lens_kernel[(M,)](
                swa_idx[g], swa_idx[g].stride(0), swa_len[g],
                swa_wins[g], swa_iws[g], None, None,
                target_qsl, seql_b, t2r, val, swa_bts[g], swa_bts[g].stride(0), 64,
                _zeros_rs_b, 0, HAS_IMAGE=False, TRITON_BLOCK_SIZE=1024,
            )
        for r in range(n_ring):
            t2r = torch.searchsorted(target_qsl[1:], tok_arange, right=True).to(torch.int32)
            blks = ring_bts[r][t2r, 0].to(torch.int64)
            ring_slot[r].copy_(torch.where(blks != 0, blks * ring_caps[r] + (pos_b % ring_caps[r]), -1))
        for c in range(n_comp):
            comp_bts[c].clamp_(min=0)
            j = torch.arange(k + 1, dtype=torch.int32, device=device)
            comp_idx_sl[c].copy_(((seql_b.unsqueeze(1) - (k + 1) + 1 + j.unsqueeze(0)).clamp(min=0) // comp_ratios[c]).reshape(-1))

    # Also benchmark the REAL 12-stream forked CG baseline (matching production metadata_graphs.py!)
    side_streams = [torch.cuda.Stream(device=device) for _ in range(12)]
    def seam4a_before_12stream():
        main_s = torch.cuda.current_stream(device=device)
        for s in side_streams:
            s.wait_stream(main_s)
        for g in range(n_swa):
            with torch.cuda.stream(side_streams[g]):
                t2r = torch.searchsorted(target_qsl[1:], tok_arange, right=True).to(torch.int32)
                val = swa_slots[g] >= 0
                swa_t2r[g].copy_(t2r)
                swa_val[g].copy_(val)
                _compute_swa_indices_and_lens_kernel[(M,)](
                    swa_idx[g], swa_idx[g].stride(0), swa_len[g],
                    swa_wins[g], swa_iws[g], None, None,
                    target_qsl, seql_b, t2r, val, swa_bts[g], swa_bts[g].stride(0), 64,
                    _zeros_rs_b, 0, HAS_IMAGE=False, TRITON_BLOCK_SIZE=1024,
                )
        for r in range(n_ring):
            with torch.cuda.stream(side_streams[8 + r]):
                t2r = torch.searchsorted(target_qsl[1:], tok_arange, right=True).to(torch.int32)
                blks = ring_bts[r][t2r, 0].to(torch.int64)
                ring_slot[r].copy_(torch.where(blks != 0, blks * ring_caps[r] + (pos_b % ring_caps[r]), -1))
        with torch.cuda.stream(side_streams[11]):
            for c in range(n_comp):
                comp_bts[c].clamp_(min=0)
                j = torch.arange(k + 1, dtype=torch.int32, device=device)
                comp_idx_sl[c].copy_(((seql_b.unsqueeze(1) - (k + 1) + 1 + j.unsqueeze(0)).clamp(min=0) // comp_ratios[c]).reshape(-1))
        for s in side_streams:
            main_s.wait_stream(s)

    def seam4a_after():
        seam_v1.fused_multi_group_decode_meta(
            target_qsl, seql_b, pos_b, B, M, M, k + 1,
            swa_slots, swa_bts, swa_rstarts, swa_t2r, swa_val, swa_idx, swa_len,
            swa_wins, swa_iws, swa_bsz, [0] * n_swa,
            ring_bts, ring_t2r, ring_slot, ring_caps,
            comp_slots_in, comp_bts, comp_t2r, comp_slot, comp_idx_sl,
            comp_ratios, comp_bszs, [1, 1], 0,
        )

    g_s4a_b = capture_graph(seam4a_before)
    g_s4a_12 = capture_graph(seam4a_before_12stream)
    g_s4a_a = capture_graph(seam4a_after)
    m_s4a_b, _, _ = bench(g_s4a_b.replay, warmup=10, iters=60, l2_cold=True)
    m_s4a_12, _, _ = bench(g_s4a_12.replay, warmup=10, iters=60, l2_cold=True)
    m_s4a_a, _, _ = bench(g_s4a_a.replay, warmup=10, iters=60, l2_cold=True)
    print(f"  Seam 4a (Target meta_cg 13-grp CG):BEFORE(12-str)={m_s4a_12:6.2f}us (1-str={m_s4a_b:6.2f}us) | AFTER={m_s4a_a:6.2f}us | SAVE(vs 12-str)={m_s4a_12-m_s4a_a:+6.2f}us")

    # --- Seam 4b: Draft 3-SWA metadata update in CG ---
    d_wins = [128, 256, 512]
    d_iws = [w + 8 for w in d_wins]
    d_idx = [torch.empty(M, d_iws[g], dtype=torch.int32, device=device) for g in range(3)]
    d_len = [torch.empty(M, dtype=torch.int32, device=device) for g in range(3)]
    def seam4b_before():
        for g in range(3):
            t2r = torch.searchsorted(target_qsl[1:], tok_arange, right=True).to(torch.int32)
            val = swa_slots[g] >= 0
            ComputeDSparkNoncausalSWAIndicesKernel.kernel[(M,)](
                d_idx[g], d_idx[g].stride(0), d_len[g],
                d_wins[g], d_iws[g], target_qsl, seql_b, t2r, val, swa_bts[g], swa_bts[g].stride(0), 64, 0,
                TRITON_BLOCK_SIZE=1024,
            )
    def seam4b_after():
        seam_v1.fused_multi_group_decode_meta(
            target_qsl, seql_b, None, B, M, M, k + 1,
            swa_slots[:3], swa_bts[:3], [None, None, None], [None, None, None], [None, None, None],
            d_idx, d_len, d_wins, d_iws, [64, 64, 64], [1, 1, 1],
            [], [], [], [], [], [], [], [], [], [], [], [], 0,
        )
    g_s4b_b = capture_graph(seam4b_before)
    g_s4b_a = capture_graph(seam4b_after)
    m_s4b_b, _, _ = bench(g_s4b_b.replay, warmup=10, iters=60, l2_cold=True)
    m_s4b_a, _, _ = bench(g_s4b_a.replay, warmup=10, iters=60, l2_cold=True)
    print(f"  Seam 4b (Draft 3-SWA meta CG):     BEFORE={m_s4b_b:6.2f}us | AFTER={m_s4b_a:6.2f}us | SAVE={m_s4b_b-m_s4b_a:+6.2f}us")

    # --- Seam 5: Engram prologue (3 masks + _hash_ids_kernel vs fused_engram_hash_with_mask in CG) ---
    n_layers, max_ngram, n_heads = 2, 4, 8
    lb_depth = max_ngram - 1
    token_map = torch.randint(0, 65536, (129280,), dtype=torch.int32, device=device)
    e_ids = torch.randint(0, 129280, (M,), dtype=torch.int32, device=device)
    e_mult = torch.randint(1, 10**9, (n_layers, max_ngram), dtype=torch.int64, device=device) * 2 + 1
    e_primes = torch.full((n_layers, max_ngram - 1, n_heads), 100003, dtype=torch.int64, device=device)
    e_offs = torch.zeros((n_layers, (max_ngram - 1) * n_heads), dtype=torch.int64, device=device)
    e_lb = torch.randint(0, 129280, (B, lb_depth), dtype=torch.int32, device=device)
    e_out = torch.empty((M, n_layers, (max_ngram - 1) * n_heads), dtype=torch.int32, device=device)
    def seam5_before():
        dm = e_ids == 128815
        _ = ~dm
        lbdm = e_lb == 128815
        _hash_ids_kernel[((M + 15) // 16, n_layers)](
            e_ids, token_map, dm, pos_b, target_qsl,
            e_mult, e_primes, e_offs, e_lb, lbdm, e_out,
            M, 0, e_ids.stride(0), dm.stride(0), pos_b.stride(0), target_qsl.stride(0), B,
            MAX_NGRAM=max_ngram, num_heads=n_heads, BLOCK_T=16, BLOCK_H=16,
            dead_id=DEAD_ID, lookback_depth=lb_depth,
            lookback_row_stride=e_lb.stride(0), lookback_col_stride=e_lb.stride(1),
            lookback_mask_row_stride=lbdm.stride(0), lookback_mask_col_stride=lbdm.stride(1),
        )
    def seam5_after():
        seam_v1.fused_engram_hash_with_mask(
            e_ids, token_map, pos_b, target_qsl, e_mult, e_primes, e_offs, e_lb,
            0, DEAD_ID, 128815, 0,
        )
    g_s5_b = capture_graph(seam5_before)
    g_s5_a = capture_graph(seam5_after)
    m_s5_b, _, _ = bench(g_s5_b.replay, warmup=10, iters=60, l2_cold=True)
    m_s5_a, _, _ = bench(g_s5_a.replay, warmup=10, iters=60, l2_cold=True)
    print(f"  Seam 5 (Engram prologue 4->1 CG):  BEFORE={m_s5_b:6.2f}us | AFTER={m_s5_a:6.2f}us | SAVE={m_s5_b-m_s5_a:+6.2f}us")

print("\nALL TESTS AND BENCHMARKS COMPLETED SUCCESSFULLY!")

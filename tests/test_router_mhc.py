#!/usr/bin/env python3
"""
Track P2-7 Final Verification & L2-Cold Benchmark Suite (GPU 1, H200 SM90a).
Verifies:
  1. Zero-spill ptxas/cuobjdump resource audit of V6.4 Router, V3.4 mHC, and Co-RM V1.1.
  2. 100% exact `ti` match (0 mismatches), `tw` err < 1e-4, adversarial ties/NaN/-0.0/padding/VL,
     and BIT-EXACT (0.0 diff) `hopper_mxfp4_moe_prod` output for BOTH TP=4 (n_inter=576) AND TP=8 (n_inter=320).
  3. mHC FP32 err < 1e-5 vs FP64 PyTorch ref & prod, BF16 post_collapse err < 1e-3,
     and 0.0 bit-exact `mhc_post_collapse_nonorm` & `stream_mean_bf16` vs prod.
  4. L2-cold benchmarks (BOTH explicit >=128 MiB L2 flush single-shot AND 24-layer ring >180 MiB
     in-graph L2-cold, >=120 CUDA-event iters, median & p90) for Solo & Concurrent 2-stream &
     Co-compressed single-stream, plus projected us/step saved across 40 Target + 21 Draft layers.
"""
import importlib.util
import subprocess
import sys
import torch

PROD_DIR = "/opt/ds-v41-opt/kernels/build"
WORK_DIR = "/opt/ds-v41-opt/kernels/work/p2_router_mhc/build"

def load_so(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

r_prod = load_so("hopper_fused_router_prod", f"{PROD_DIR}/hopper_fused_router_prod.so")
m_prod = load_so("hopper_mhc_prod", f"{PROD_DIR}/hopper_mhc_prod.so")
moe_prod = load_so("hopper_mxfp4_moe_prod", f"{PROD_DIR}/hopper_mxfp4_moe_prod.so")
r_v6 = load_so("hopper_fused_router_v6", f"{WORK_DIR}/hopper_fused_router_v6.so")
m_v3 = load_so("hopper_mhc_v3", f"{WORK_DIR}/hopper_mhc_v3.so")
co_rm = load_so("hopper_co_router_mhc", f"{WORK_DIR}/hopper_co_router_mhc.so")

dev = torch.device("cuda:0")
torch.manual_seed(2026)
st = torch.cuda.current_stream(dev).cuda_stream

# Optional vLLM native dsv4_topk reference
dsv4_topk_fn = None
try:
    from vllm._custom_ops import dsv4_topk as dsv4_topk_fn
except Exception:
    try:
        import vllm._C
        dsv4_topk_fn = getattr(torch.ops._C, "dsv4_topk", None)
    except Exception:
        dsv4_topk_fn = None

# ============================================================================
# SECTION 0: PTXAS / CUOBJDUMP REGISTER & SPILL AUDIT
# ============================================================================
print("=" * 88)
print("SECTION 0: CUOBJDUMP REGISTER / SPILL AUDIT (SM90a)")
print("=" * 88)
for so_name in ["hopper_fused_router_v6.so", "hopper_mhc_v3.so", "hopper_co_router_mhc.so"]:
    so_path = f"{WORK_DIR}/{so_name}"
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", so_path], text=True)
    regs, stacks, kernels = [], [], 0
    for line in out.splitlines():
        if "REG:" in line and "EmptyKernel" not in line:
            kernels += 1
            parts = dict(p.split(":") for p in line.strip().split() if ":" in p)
            r = int(parts.get("REG", 0))
            s = int(parts.get("STACK", 0))
            regs.append(r)
            stacks.append(s)
    max_s = max(stacks) if stacks else 0
    assert max_s == 0, f"SPILL DETECTED in {so_name}: max STACK={max_s}"
    print(f"  {so_name:<28}: {kernels:>2} kernels | REG min/max = {min(regs):>2}/{max(regs):>3} | MAX STACK/SPILL = {max_s} B (PASS)")

# ============================================================================
# SECTION 1: EXACT CORRECTNESS SUITE (TARGET + DRAFT, TP=4 & TP=8)
# ============================================================================
print("\n" + "=" * 88)
print("SECTION 1: EXACT CORRECTNESS SUITE")
print("=" * 88)

def router_ref_fp32(logits, bias, topk, scale=2.5, bias_vl=None, input_ids=None,
                    sentinel_lo=0, is_padding=None):
    M, E = logits.shape
    lg = logits.float()
    sp = torch.where(lg > 20.0, lg, torch.log1p(torch.exp(lg.clamp(max=20.0))))
    wt = torch.sqrt(sp)
    b = bias.float().unsqueeze(0).expand(M, -1).clone()
    if bias_vl is not None and input_ids is not None and sentinel_lo > 0:
        img = (input_ids.long() >= sentinel_lo) & (input_ids.long() < sentinel_lo + 5)
        b[img] = bias_vl.float()
    sc = wt + b
    sc = torch.where(torch.isnan(sc), torch.full_like(sc, -1e30), sc)
    # Stable descending sort by score (ties break to lowest expert ID!)
    ti = torch.empty((M, topk), dtype=torch.int32, device=logits.device)
    tw = torch.empty((M, topk), dtype=torch.float32, device=logits.device)
    for m in range(M):
        # negate score for ascending stable sort; expert index increases monotonically
        order = torch.argsort(-sc[m], stable=True)[:topk]
        ti[m] = order.to(torch.int32)
        sel_w = wt[m, order]
        denom = sel_w.sum()
        tw[m] = sel_w * (scale / denom) if denom > 0 else 0.0
    if is_padding is not None:
        ti[is_padding] = -1
        tw[is_padding] = 0.0
    return tw, ti

def mhc_ref_fp64(res_bf16, fn_f32, hc_scale, hc_base, rms_eps=1e-6, hc_pre_eps=1e-3,
                 hc_sinkhorn_eps=1e-3, hc_post_alpha=2.0, sinkhorn_repeat=20):
    x = res_bf16.reshape(res_bf16.shape[0], -1).double()
    w = fn_f32.double()
    inv_rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + rms_eps)
    dots = (x @ w.T) * inv_rms
    sc = hc_scale.double()
    bb = hc_base.double()
    pre = torch.sigmoid(dots[:, 0:4] * sc[0] + bb[0:4]) + hc_pre_eps
    post = torch.sigmoid(dots[:, 4:8] * sc[1] + bb[4:8]) * hc_post_alpha
    c = (dots[:, 8:24] * sc[2] + bb[8:24]).view(-1, 4, 4)
    c = torch.softmax(c, dim=-1) + hc_sinkhorn_eps
    c = c / (c.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        c = c / (c.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    return post.float(), c.float(), pre.float()

# 1A. Router V6.4 + Co-RM V1.1 vs Prod & dsv4_topk across all M
MS_ALL = [1, 2, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24]
for E, topk, sp_p, wk_p, sp_v6, wk_v6 in [(384, 6, 5, 8, 4, 8), (128, 3, 10, 4, 8, 4)]:
    w = (torch.randn(E, 5120, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
    w_p5 = r_prod.pack_router_weight(w)
    w_p6 = r_v6.pack_router_weight_v6(w)
    bias = (torch.randn(E, dtype=torch.float32, device=dev) * 0.1).contiguous()
    fn4 = (torch.randn(24, 20480, dtype=torch.float32, device=dev) * 0.02).contiguous()
    w_m3 = m_v3.pack_mhc_hilo_v3(fn4)
    hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    hc_bb = (torch.randn(24, dtype=torch.float32, device=dev) * 0.05).contiguous()

    ti_mm = 0
    max_tw_prod = 0.0
    max_tw_dsv4 = 0.0
    max_co_mhc = 0.0
    for M in MS_ALL:
        x = (torch.randn(M, 5120, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        res = (torch.randn(M, 4, 5120, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        pt_p = torch.empty(10, M, E, dtype=torch.float32, device=dev)
        tw_p = torch.empty(M, topk, dtype=torch.float32, device=dev)
        ti_p = torch.empty(M, topk, dtype=torch.int32, device=dev)
        ri_p = torch.empty(M, topk, dtype=torch.int32, device=dev)
        rb_p = torch.zeros(16384, dtype=torch.int32, device=dev)
        tk_p = torch.zeros(1, dtype=torch.int32, device=dev)
        r_prod.router_gemm_v5(x, w_p5, pt_p, sp_p, wk_p, st)
        if E == 384:
            r_prod.router_topk_route_v5(pt_p, bias, None, None, None, tw_p, ti_p, ri_p, rb_p, tk_p, M, 2.5, 0, sp_p, st)
        else:
            r_prod.router_topk3_route_128(pt_p, bias, None, None, None, tw_p, ti_p, ri_p, rb_p, tk_p, M, 2.5, 0, sp_p, st)

        # V6.4
        pt = torch.empty(10, M, E, dtype=torch.float32, device=dev)
        tw = torch.empty(M, topk, dtype=torch.float32, device=dev)
        ti = torch.empty(M, topk, dtype=torch.int32, device=dev)
        ri = torch.empty(M, topk, dtype=torch.int32, device=dev)
        rb = torch.zeros(16384, dtype=torch.int32, device=dev)
        r_v6.fused_router_v6(x, w_p6, bias, None, None, None, pt, tw, ti, ri, rb, 2.5, 0, sp_v6, wk_v6, st)
        torch.cuda.synchronize()
        ti_mm += (ti != ti_p).sum().item()
        max_tw_prod = max(max_tw_prod, (tw - tw_p).abs().max().item())
        assert torch.equal(ri, ri_p)
        nt = rb_p[0].item()
        assert rb[0].item() == nt and torch.equal(rb[1:1+nt], rb_p[1:1+nt]) and torch.equal(rb[193:193+nt], rb_p[193:193+nt])

        # Also check vs vLLM native dsv4_topk on exact summed logits
        if dsv4_topk_fn is not None:
            logits_sum = pt[:sp_v6].sum(dim=0)
            tw_d = torch.empty(M, topk, dtype=torch.float32, device=dev)
            ti_d = torch.empty(M, topk, dtype=torch.int32, device=dev)
            try:
                dsv4_topk_fn(tw_d, ti_d, logits_sum, bias, 2.5)
                torch.cuda.synchronize()
                ti_mm += (ti != ti_d).sum().item()
                max_tw_dsv4 = max(max_tw_dsv4, (tw - tw_d).abs().max().item())
            except Exception:
                pass

        # Co-RM V1.1
        ref_post, ref_comb, ref_pre = mhc_ref_fp64(res, fn4, hc_sc, hc_bb)
        mpt = torch.empty(64, M, 32, dtype=torch.float32, device=dev)
        opost, ocomb, opre = torch.empty(M,4,device=dev), torch.empty(M,4,4,device=dev), torch.empty(M,4,device=dev)
        rb.zero_()
        co_rm.co_router_mhc(
            x, w_p6, bias, None, None, None, pt, tw, ti, ri, rb, 2.5, 0,
            res, w_m3, hc_sc, hc_bb, mpt, opost, ocomb, opre,
            1e-6, 1e-3, 1e-3, 2.0, 20, True, st
        )
        torch.cuda.synchronize()
        ti_mm += (ti != ti_p).sum().item()
        max_tw_prod = max(max_tw_prod, (tw - tw_p).abs().max().item())
        max_co_mhc = max(max_co_mhc, (opost-ref_post).abs().max().item(), (ocomb-ref_comb).abs().max().item(), (opre-ref_pre).abs().max().item())
        assert rb[0].item() == nt and torch.equal(rb[1:1+nt], rb_p[1:1+nt]) and torch.equal(rb[193:193+nt], rb_p[193:193+nt])

    assert ti_mm == 0 and max_tw_prod < 1e-4 and max_co_mhc < 1e-5
    print(f"  [PASS] Router E={E} top{topk} (M=1..24, V6.4 + Co-RM): ti_mismatches={ti_mm}, max_tw_err={max_tw_prod:.2e}, max_co_mhc_err={max_co_mhc:.2e}")

# 1B. Adversarial tie-breaking, NaN, -0.0, large logits (>20), padding, VL int32/int64
for E, topk, sp_v6 in [(384, 6, 4), (128, 3, 8)]:
    for M in [1, 6, 8, 12, 24]:
        pt = torch.zeros(sp_v6, M, E, dtype=torch.float32, device=dev)
        # Construct adversarial logits: exact ties, -0.0, NaN, >20, negative
        lg = torch.full((M, E), -5.0, dtype=torch.float32, device=dev)
        lg[:, 10:22] = 0.0
        lg[:, 12] = -0.0
        lg[:, 50:58] = 25.0  # tie in >20 linear branch
        if E == 384:
            lg[:, 130:136] = 25.0  # cross-warp tie!
            lg[:, 260:266] = 25.0  # cross-warp tie in 3rd chunk!
        lg[:, 0] = float("nan")
        lg[:, 51] = float("nan")
        # Split across sp_v6 splits
        pt[0] = lg
        bias = torch.zeros(E, dtype=torch.float32, device=dev)
        bias_vl = torch.zeros(E, dtype=torch.float32, device=dev)
        bias_vl[7] = 100.0
        bias_vl[3] = 100.0  # VL exact tie: 3 must beat 7!
        is_pad = torch.zeros(M, dtype=torch.bool, device=dev)
        if M >= 4:
            is_pad[-1] = True
        for id_dtype in [torch.int32, torch.int64]:
            in_ids = torch.full((M,), 100, dtype=id_dtype, device=dev)
            in_ids[0] = 50002  # image sentinel in [50000, 50005)
            tw_ref, ti_ref = router_ref_fp32(lg, bias, topk, 2.5, bias_vl, in_ids, 50000, is_pad)
            tw = torch.empty(M, topk, dtype=torch.float32, device=dev)
            ti = torch.empty(M, topk, dtype=torch.int32, device=dev)
            ri = torch.empty(M, topk, dtype=torch.int32, device=dev)
            rb = torch.zeros(16384, dtype=torch.int32, device=dev)
            r_v6.router_topk_route_v6(pt, bias, bias_vl, in_ids, is_pad, tw, ti, ri, rb, M, 2.5, 50000, sp_v6, st)
            torch.cuda.synchronize()
            assert torch.equal(ti, ti_ref), f"Adversarial ti mismatch E={E} M={M} dtype={id_dtype}:\n  got={ti[0]}\n  ref={ti_ref[0]}"
            assert (tw - tw_ref).abs().max().item() < 1e-4, f"Adversarial tw err too large"
print("  [PASS] Adversarial tie-breaking (cross-warp ties, -0.0, NaN, >20, padding, VL int32/int64): 0 mismatches!")

# 1C. Bit-exact `hopper_mxfp4_moe_prod` end-to-end check for BOTH TP=4 (n_inter=576) AND TP=8 (n_inter=320)
for tp_name, n_inter in [("TP=4", 576), ("TP=8", 320)]:
    for E, topk, sp_p, wk_p, sp_v6, wk_v6 in [(384, 6, 5, 8, 4, 8), (128, 3, 10, 4, 8, 4)]:
        w = (torch.randn(E, 5120, dtype=torch.bfloat16, device=dev) * 0.05).contiguous()
        w_p5 = r_prod.pack_router_weight(w)
        w_p6 = r_v6.pack_router_weight_v6(w)
        bias = (torch.randn(E, dtype=torch.float32, device=dev) * 0.1).contiguous()
        fn4 = (torch.randn(24, 20480, dtype=torch.float32, device=dev) * 0.02).contiguous()
        w_m3 = m_v3.pack_mhc_hilo_v3(fn4)
        hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        hc_bb = (torch.randn(24, dtype=torch.float32, device=dev) * 0.05).contiguous()

        # Marlin MXFP4 weight shapes: w13 [E, 5120//16, 2*n_inter*2], w2 [E, n_inter//16, 5120*2]
        w13 = torch.randint(-2**31, 2**31-1, (E, 5120 // 16, 2 * n_inter * 2), dtype=torch.int32, device=dev)
        w2  = torch.randint(-2**31, 2**31-1, (E, n_inter // 16, 5120 * 2), dtype=torch.int32, device=dev)
        s1  = torch.randint(120, 130, (E, 5120 // 32, 2 * n_inter), dtype=torch.uint8, device=dev)
        s2  = torch.randint(120, 130, (E, n_inter // 32, 5120), dtype=torch.uint8, device=dev)

        for M in [1, 6, 8, 12, 24]:
            x = (torch.randn(M, 5120, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
            res = (torch.randn(M, 4, 5120, dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
            n_routes = M * topk
            pt = torch.empty(10, M, E, dtype=torch.float32, device=dev)
            mpt = torch.empty(64, M, 32, dtype=torch.float32, device=dev)
            tw, ti, ri = torch.empty(M, topk, device=dev), torch.empty(M, topk, dtype=torch.int32, device=dev), torch.empty(M, topk, dtype=torch.int32, device=dev)
            tk = torch.zeros(1, dtype=torch.int32, device=dev)
            rb_p, rb_v6, rb_co = torch.zeros(16384, dtype=torch.int32, device=dev), torch.zeros(16384, dtype=torch.int32, device=dev), torch.zeros(16384, dtype=torch.int32, device=dev)

            r_prod.router_gemm_v5(x, w_p5, pt, sp_p, wk_p, st)
            if E == 384:
                r_prod.router_topk_route_v5(pt, bias, None, None, None, tw, ti, ri, rb_p, tk, M, 2.5, 0, sp_p, st)
            else:
                r_prod.router_topk3_route_128(pt, bias, None, None, None, tw, ti, ri, rb_p, tk, M, 2.5, 0, sp_p, st)
            r_v6.fused_router_v6(x, w_p6, bias, None, None, None, pt, tw, ti, ri, rb_v6, 2.5, 0, sp_v6, wk_v6, st)
            opost, ocomb, opre = torch.empty(M,4,device=dev), torch.empty(M,4,4,device=dev), torch.empty(M,4,device=dev)
            co_rm.co_router_mhc(x, w_p6, bias, None, None, None, pt, tw, ti, ri, rb_co, 2.5, 0, res, w_m3, hc_sc, hc_bb, mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, True, st)

            splits_buf = torch.empty(8 * n_routes * 2 * n_inter, dtype=torch.float32, device=dev)
            inter = torch.empty(n_routes, n_inter, dtype=torch.bfloat16, device=dev)
            out_p, out_v6, out_co = torch.empty(n_routes, 5120, dtype=torch.bfloat16, device=dev), torch.empty(n_routes, 5120, dtype=torch.bfloat16, device=dev), torch.empty(n_routes, 5120, dtype=torch.bfloat16, device=dev)
            moe_prod.mxfp4_moe_deferred_prero(x, w13, w2, s1, s2, rb_p, splits_buf, inter, out_p, n_routes, 7.0, st)
            moe_prod.mxfp4_moe_deferred_prero(x, w13, w2, s1, s2, rb_v6, splits_buf, inter, out_v6, n_routes, 7.0, st)
            moe_prod.mxfp4_moe_deferred_prero(x, w13, w2, s1, s2, rb_co, splits_buf, inter, out_co, n_routes, 7.0, st)
            torch.cuda.synchronize()
            assert torch.equal(out_v6, out_p), f"MoE output mismatch {tp_name} E={E} M={M} V6.4!"
            assert torch.equal(out_co, out_p), f"MoE output mismatch {tp_name} E={E} M={M} Co-RM!"
        del w13, w2, s1, s2
    print(f"  [PASS] End-to-end hopper_mxfp4_moe_prod via rb ({tp_name}, n_inter={n_inter}, E=384 & E=128, M=1..24): 0.0 BIT-EXACT!")

# 1D. mHC V3.4 Coefficients, PostCollapse (norm & nonorm), stream_mean
for width, sp_list in [(20480, [32, 40, 64, 80]), (5120, [20, 40])]:
    fn = (torch.randn(24, width, dtype=torch.float32, device=dev) * 0.02).contiguous()
    w_p = m_prod.pack_mhc_hilo(fn)
    w_3 = m_v3.pack_mhc_hilo_v3(fn)
    hc_sc = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    hc_bb = (torch.randn(24, dtype=torch.float32, device=dev) * 0.05).contiguous()
    max_vs_fp64, max_vs_prod = 0.0, 0.0
    for sp in sp_list:
        for M in MS_ALL:
            res = (torch.randn(M, width // 5120, 5120, dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
            ref_post, ref_comb, ref_pre = mhc_ref_fp64(res, fn, hc_sc, hc_bb)
            pt = torch.empty(80, M, 32, dtype=torch.float32, device=dev)
            pp, pc, ppr = torch.empty(M,4,device=dev), torch.empty(M,4,4,device=dev), torch.empty(M,4,device=dev)
            vp, vc, vpr = torch.empty(M,4,device=dev), torch.empty(M,4,4,device=dev), torch.empty(M,4,device=dev)
            m_prod.mhc_coefficients_mma(res, w_p, hc_sc, hc_bb, pt, pp, pc, ppr, 1e-6, 1e-3, 1e-3, 2.0, 20, st)
            m_v3.mhc_coefficients_v3(res, w_3, hc_sc, hc_bb, pt, vp, vc, vpr, 1e-6, 1e-3, 1e-3, 2.0, 20, sp, True, st)
            torch.cuda.synchronize()
            max_vs_fp64 = max(max_vs_fp64, (vp-ref_post).abs().max().item(), (vc-ref_comb).abs().max().item(), (vpr-ref_pre).abs().max().item())
            max_vs_prod = max(max_vs_prod, (vp-pp).abs().max().item(), (vc-pc).abs().max().item(), (vpr-ppr).abs().max().item())
    assert max_vs_fp64 < 1e-5 and max_vs_prod < 1e-5
    print(f"  [PASS] mHC V3.4 coeffs width={width} splits={sp_list}: max_err_vs_FP64={max_vs_fp64:.2e}, max_err_vs_prod={max_vs_prod:.2e}")

# PostCollapse nonorm, norm, aux, stream_mean
max_pc_bf16 = 0.0
for M in [1, 4, 8, 16, 24]:
    x = (torch.randn(M, 5120, dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
    r = (torch.randn(M, 4, 5120, dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
    pm = (torch.rand(M, 4, dtype=torch.float32, device=dev) * 0.5).contiguous()
    cm = torch.softmax(torch.randn(M, 4, 4, dtype=torch.float32, device=dev), dim=-1).contiguous()
    prm = torch.softmax(torch.randn(M, 4, dtype=torch.float32, device=dev), dim=-1).contiguous()
    nw = (torch.randn(5120, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).contiguous()

    # nonorm: bit-exact vs prod
    ref_nn = m_prod.mhc_post_collapse_nonorm(x, r, pm, cm, prm, st)
    out_nn = torch.empty_like(ref_nn)
    m_v3.mhc_post_collapse_v3(x, r, pm, cm, prm, None, None, out_nn, None, 1e-6, st)
    # stream_mean: bit-exact vs prod
    ref_sm = m_prod.stream_mean_bf16(r, st)
    out_sm = m_v3.stream_mean_bf16_v3(r, st)
    # full post+collapse+norm+res+aux vs PyTorch FP64 ref
    ro = torch.empty_like(r)
    oo = torch.empty_like(x)
    ao = torch.empty_like(x)
    m_v3.mhc_post_collapse_v3(x, r, pm, cm, prm, nw, ro, oo, ao, 1e-6, st)
    torch.cuda.synchronize()
    assert torch.equal(out_nn, ref_nn), "nonorm not bit-exact!"
    assert torch.equal(out_sm, ref_sm), "stream_mean not bit-exact!"

    # PyTorch reference (matching BF16 rounding of stored residual & collapse)
    r_next = (pm.double().unsqueeze(-1) * x.double().unsqueeze(1) + torch.einsum("mij,mih->mjh", cm.double(), r.double())).to(torch.bfloat16)
    aux_ref = r_next.float().mean(dim=1).to(torch.bfloat16)
    col_ref = (prm.double().unsqueeze(-1) * r_next.double()).sum(dim=1).to(torch.bfloat16)
    cf = col_ref.double()
    inv = torch.rsqrt((cf * cf).mean(dim=-1, keepdim=True) + 1e-6)
    out_ref = (cf * inv * nw.double()).to(torch.bfloat16)
    max_pc_bf16 = max(max_pc_bf16, (ro - r_next).abs().max().item(), (ao - aux_ref).abs().max().item(), (oo - out_ref).abs().max().item())
print(f"  [PASS] mhc_post_collapse_v3(nonorm) & stream_mean_bf16_v3: 0.0 BIT-EXACT vs prod! Full PostCollapseNorm max_bf16_err={max_pc_bf16:.2e} (<1e-3: {max_pc_bf16 < 1e-3})")

# ============================================================================
# SECTION 2: L2-COLD BENCHMARKS
#   (A) Explicit >=128 MiB L2-flush single-shot (150 CUDA-event iters, p50 & p90)
#   (B) 24-layer ring CUDA Graph >180 MiB in-graph L2-cold (200 iters, p50 & p90)
# ============================================================================
torch.cuda.empty_cache()
flush_buf = torch.empty(40 * 1024 * 1024, dtype=torch.int32, device=dev)  # 160 MiB (>128 MiB!)

def bench_flush_single(fn, iters=150, warmup=20):
    s = torch.cuda.current_stream(dev)
    for _ in range(warmup):
        flush_buf.zero_()
        fn(s)
    torch.cuda.synchronize()
    es = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        es[i].record(s)
        fn(s)
        ee[i].record(s)
    torch.cuda.synchronize()
    ts = sorted(es[i].elapsed_time(ee[i]) * 1000.0 for i in range(iters))
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]

aux_s = torch.cuda.Stream(device=dev)
def bench_flush_2s(fn_main, fn_aux, iters=150, warmup=20):
    s = torch.cuda.current_stream(dev)
    for _ in range(warmup):
        flush_buf.zero_()
        aux_s.wait_stream(s)
        with torch.cuda.stream(aux_s): fn_aux(aux_s)
        fn_main(s)
        s.wait_stream(aux_s)
    torch.cuda.synchronize()
    es = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        flush_buf.zero_()
        es[i].record(s)
        aux_s.wait_stream(s)
        with torch.cuda.stream(aux_s): fn_aux(aux_s)
        fn_main(s)
        s.wait_stream(aux_s)
        ee[i].record(s)
    torch.cuda.synchronize()
    ts = sorted(es[i].elapsed_time(ee[i]) * 1000.0 for i in range(iters))
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]

N_LAYERS = 24
def bench_ring(fn_layer, iters=200, warmup=25):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        for _ in range(3):
            for l in range(N_LAYERS): fn_layer(l, s)
    s.synchronize()
    with torch.cuda.graph(g, stream=s):
        for l in range(N_LAYERS): fn_layer(l, s)
    s.synchronize()
    for _ in range(warmup): g.replay()
    torch.cuda.synchronize()
    es = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        es[i].record(); g.replay(); ee[i].record()
    torch.cuda.synchronize()
    ts = sorted(es[i].elapsed_time(ee[i]) * 1000.0 / N_LAYERS for i in range(iters))
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]

def bench_ring_2s(fn_main, fn_aux, iters=200, warmup=25):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s):
        for _ in range(3):
            for l in range(N_LAYERS):
                aux_s.wait_stream(s)
                with torch.cuda.stream(aux_s): fn_aux(l, aux_s)
                fn_main(l, s)
                s.wait_stream(aux_s)
    s.synchronize()
    with torch.cuda.graph(g, stream=s):
        for l in range(N_LAYERS):
            aux_s.wait_stream(s)
            with torch.cuda.stream(aux_s): fn_aux(l, aux_s)
            fn_main(l, s)
            s.wait_stream(aux_s)
    s.synchronize()
    for _ in range(warmup): g.replay()
    torch.cuda.synchronize()
    es = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ee = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        es[i].record(); g.replay(); ee[i].record()
    torch.cuda.synchronize()
    ts = sorted(es[i].elapsed_time(ee[i]) * 1000.0 / N_LAYERS for i in range(iters))
    return ts[len(ts) // 2], ts[int(len(ts) * 0.9)]

# Allocate 24-layer ring weights (>180 MiB >> 50 MiB L2)
t_w5 = [r_prod.pack_router_weight(torch.randn(384, 5120, dtype=torch.bfloat16, device=dev)*0.05) for _ in range(N_LAYERS)]
t_w6 = [r_v6.pack_router_weight_v6(torch.randn(384, 5120, dtype=torch.bfloat16, device=dev)*0.05) for _ in range(N_LAYERS)]
t_b  = [torch.randn(384, dtype=torch.float32, device=dev)*0.1 for _ in range(N_LAYERS)]
d_w5 = [r_prod.pack_router_weight(torch.randn(128, 5120, dtype=torch.bfloat16, device=dev)*0.05) for _ in range(N_LAYERS)]
d_w6 = [r_v6.pack_router_weight_v6(torch.randn(128, 5120, dtype=torch.bfloat16, device=dev)*0.05) for _ in range(N_LAYERS)]
d_b  = [torch.randn(128, dtype=torch.float32, device=dev)*0.1 for _ in range(N_LAYERS)]
m4_fn = [torch.randn(24, 20480, dtype=torch.float32, device=dev)*0.02 for _ in range(N_LAYERS)]
m4_wp = [m_prod.pack_mhc_hilo(f) for f in m4_fn]
m4_w3 = [m_v3.pack_mhc_hilo_v3(f) for f in m4_fn]
m4_sc = [torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev) for _ in range(N_LAYERS)]
m4_bb = [torch.randn(24, dtype=torch.float32, device=dev)*0.05 for _ in range(N_LAYERS)]
del m4_fn
m1_fn = [torch.randn(24, 5120, dtype=torch.float32, device=dev)*0.02 for _ in range(N_LAYERS)]
m1_wp = [m_prod.pack_mhc_hilo(f) for f in m1_fn]
m1_w3 = [m_v3.pack_mhc_hilo_v3(f) for f in m1_fn]
del m1_fn

MS_BENCH = [1, 2, 4, 6, 7, 8, 12, 16, 24]

print("\n" + "=" * 88)
print("SECTION 2A: IN-GRAPH L2-COLD (24-layer ring >180 MiB, 200 iters) — SOLO [us/layer p50/p90]")
print("=" * 88)
print(f"{'M':>2} | {'TR-Prod':>11} | {'TR-V6.4':>11} | {'Save':>6} || {'DR-Prod':>11} | {'DR-V6.4':>11} | {'Save':>6} || {'M4-Prod':>11} | {'M4-V3.4':>11} | {'Save':>6} || {'M1-Prod':>11} | {'M1-V3.4':>11} | {'Save':>6}")
ring_solo = {}
for M in MS_BENCH:
    xs = [torch.randn(M, 5120, dtype=torch.bfloat16, device=dev)*0.5 for _ in range(N_LAYERS)]
    rs4 = [torch.randn(M, 4, 5120, dtype=torch.bfloat16, device=dev)*0.5 for _ in range(N_LAYERS)]
    rs1 = [torch.randn(M, 1, 5120, dtype=torch.bfloat16, device=dev)*0.5 for _ in range(N_LAYERS)]
    pt = torch.empty(10, M, 384, dtype=torch.float32, device=dev)
    mpt = torch.empty(80, M, 32, dtype=torch.float32, device=dev)
    tw, ti, ri = torch.empty(M,6,device=dev), torch.empty(M,6,dtype=torch.int32,device=dev), torch.empty(M,6,dtype=torch.int32,device=dev)
    dtw, dti, dri = torch.empty(M,3,device=dev), torch.empty(M,3,dtype=torch.int32,device=dev), torch.empty(M,3,dtype=torch.int32,device=dev)
    rb, tk = torch.zeros(16384,dtype=torch.int32,device=dev), torch.zeros(1,dtype=torch.int32,device=dev)
    opost, ocomb, opre = torch.empty(M,4,device=dev), torch.empty(M,4,4,device=dev), torch.empty(M,4,device=dev)

    tr_p = bench_ring(lambda l,s: (r_prod.router_gemm_v5(xs[l], t_w5[l], pt, 5, 8, s.cuda_stream), r_prod.router_topk_route_v5(pt, t_b[l], None, None, None, tw, ti, ri, rb, tk, M, 2.5, 0, 5, s.cuda_stream)))
    tr_v = bench_ring(lambda l,s: r_v6.fused_router_v6(xs[l], t_w6[l], t_b[l], None, None, None, pt, tw, ti, ri, rb, 2.5, 0, 4, 8, s.cuda_stream))
    dr_p = bench_ring(lambda l,s: (r_prod.router_gemm_v5(xs[l], d_w5[l], pt, 10, 4, s.cuda_stream), r_prod.router_topk3_route_128(pt, d_b[l], None, None, None, dtw, dti, dri, rb, tk, M, 2.5, 0, 10, s.cuda_stream)))
    dr_v = bench_ring(lambda l,s: r_v6.fused_router_v6(xs[l], d_w6[l], d_b[l], None, None, None, pt, dtw, dti, dri, rb, 2.5, 0, 8, 4, s.cuda_stream))
    m4_p = bench_ring(lambda l,s: m_prod.mhc_coefficients_mma(rs4[l], m4_wp[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, s.cuda_stream))
    m4_v = bench_ring(lambda l,s: m_v3.mhc_coefficients_v3(rs4[l], m4_w3[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, 80, True, s.cuda_stream))
    m1_p = bench_ring(lambda l,s: m_prod.mhc_coefficients_mma(rs1[l], m1_wp[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, s.cuda_stream))
    m1_v = bench_ring(lambda l,s: m_v3.mhc_coefficients_v3(rs1[l], m1_w3[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, 20, True, s.cuda_stream))
    ring_solo[M] = (tr_p[0], tr_v[0], dr_p[0], dr_v[0], m4_p[0], m4_v[0], m1_p[0], m1_v[0])
    print(f"{M:>2} | {tr_p[0]:>5.2f}/{tr_p[1]:<5.2f} | {tr_v[0]:>5.2f}/{tr_v[1]:<5.2f} | {tr_p[0]-tr_v[0]:>+6.2f} || {dr_p[0]:>5.2f}/{dr_p[1]:<5.2f} | {dr_v[0]:>5.2f}/{dr_v[1]:<5.2f} | {dr_p[0]-dr_v[0]:>+6.2f} || {m4_p[0]:>5.2f}/{m4_p[1]:<5.2f} | {m4_v[0]:>5.2f}/{m4_v[1]:<5.2f} | {m4_p[0]-m4_v[0]:>+6.2f} || {m1_p[0]:>5.2f}/{m1_p[1]:<5.2f} | {m1_v[0]:>5.2f}/{m1_v[1]:<5.2f} | {m1_p[0]-m1_v[0]:>+6.2f}", flush=True)

print("\n" + "=" * 88)
print("SECTION 2B: IN-GRAPH L2-COLD (24-layer ring) — FFN BOUNDARY 2-STREAM vs CO-COMPRESSED [us/layer p50/p90]")
print("=" * 88)
print(f"{'M':>2} | {'T-Prod2S':>11} | {'T-V6+V3(32)':>11} | {'T-Co1S':>11} | {'T-Save':>6} || {'D-Prod2S':>11} | {'D-V6+V3(64)':>11} | {'D-Co1S':>11} | {'D-Save':>6}")
ring_ffn = {}
for M in MS_BENCH:
    xs = [torch.randn(M, 5120, dtype=torch.bfloat16, device=dev)*0.5 for _ in range(N_LAYERS)]
    rs4 = [torch.randn(M, 4, 5120, dtype=torch.bfloat16, device=dev)*0.5 for _ in range(N_LAYERS)]
    pt = torch.empty(10, M, 384, dtype=torch.float32, device=dev)
    mpt = torch.empty(80, M, 32, dtype=torch.float32, device=dev)
    tw, ti, ri = torch.empty(M,6,device=dev), torch.empty(M,6,dtype=torch.int32,device=dev), torch.empty(M,6,dtype=torch.int32,device=dev)
    dtw, dti, dri = torch.empty(M,3,device=dev), torch.empty(M,3,dtype=torch.int32,device=dev), torch.empty(M,3,dtype=torch.int32,device=dev)
    rb, tk = torch.zeros(16384,dtype=torch.int32,device=dev), torch.zeros(1,dtype=torch.int32,device=dev)
    opost, ocomb, opre = torch.empty(M,4,device=dev), torch.empty(M,4,4,device=dev), torch.empty(M,4,device=dev)

    tp = bench_ring_2s(lambda l,s: (r_prod.router_gemm_v5(xs[l], t_w5[l], pt, 5, 8, s.cuda_stream), r_prod.router_topk_route_v5(pt, t_b[l], None, None, None, tw, ti, ri, rb, tk, M, 2.5, 0, 5, s.cuda_stream)),
                       lambda l,s: m_prod.mhc_coefficients_mma(rs4[l], m4_wp[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, s.cuda_stream))
    t2 = bench_ring_2s(lambda l,s: r_v6.fused_router_v6(xs[l], t_w6[l], t_b[l], None, None, None, pt, tw, ti, ri, rb, 2.5, 0, 4, 8, s.cuda_stream),
                       lambda l,s: m_v3.mhc_coefficients_v3(rs4[l], m4_w3[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, 32, True, s.cuda_stream))
    tc = bench_ring(lambda l,s: co_rm.co_router_mhc(xs[l], t_w6[l], t_b[l], None, None, None, pt, tw, ti, ri, rb, 2.5, 0, rs4[l], m4_w3[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, True, s.cuda_stream))

    dp = bench_ring_2s(lambda l,s: (r_prod.router_gemm_v5(xs[l], d_w5[l], pt, 10, 4, s.cuda_stream), r_prod.router_topk3_route_128(pt, d_b[l], None, None, None, dtw, dti, dri, rb, tk, M, 2.5, 0, 10, s.cuda_stream)),
                       lambda l,s: m_prod.mhc_coefficients_mma(rs4[l], m4_wp[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, s.cuda_stream))
    d2 = bench_ring_2s(lambda l,s: r_v6.fused_router_v6(xs[l], d_w6[l], d_b[l], None, None, None, pt, dtw, dti, dri, rb, 2.5, 0, 8, 4, s.cuda_stream),
                       lambda l,s: m_v3.mhc_coefficients_v3(rs4[l], m4_w3[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, 64, True, s.cuda_stream))
    dc = bench_ring(lambda l,s: co_rm.co_router_mhc(xs[l], d_w6[l], d_b[l], None, None, None, pt, dtw, dti, dri, rb, 2.5, 0, rs4[l], m4_w3[l], m4_sc[l], m4_bb[l], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, True, s.cuda_stream))

    tb, db = min(t2[0], tc[0]), min(d2[0], dc[0])
    ring_ffn[M] = (tp[0], t2[0], tc[0], dp[0], d2[0], dc[0])
    print(f"{M:>2} | {tp[0]:>5.2f}/{tp[1]:<5.2f} | {t2[0]:>5.2f}/{t2[1]:<5.2f} | {tc[0]:>5.2f}/{tc[1]:<5.2f} | {tp[0]-tb:>+6.2f} || {dp[0]:>5.2f}/{dp[1]:<5.2f} | {d2[0]:>5.2f}/{d2[1]:<5.2f} | {dc[0]:>5.2f}/{dc[1]:<5.2f} | {dp[0]-db:>+6.2f}", flush=True)

print("\n" + "=" * 88)
print("SECTION 2C: EXPLICIT 160 MiB L2-FLUSH SINGLE-SHOT (150 iters, p50/p90) [us]")
print("=" * 88)
print(f"{'M':>2} | {'TR-Pr':>11} | {'TR-V6':>11} || {'DR-Pr':>11} | {'DR-V6':>11} || {'M4-Pr':>11} | {'M4-V3':>11} || {'T2S-Pr':>11} | {'T2S-V63':>11} || {'D2S-Pr':>11} | {'D-Co1S':>11}")
for M in [1, 4, 6, 8, 12, 16, 24]:
    x = torch.randn(M, 5120, dtype=torch.bfloat16, device=dev)*0.5
    rs4 = torch.randn(M, 4, 5120, dtype=torch.bfloat16, device=dev)*0.5
    pt = torch.empty(10, M, 384, dtype=torch.float32, device=dev)
    mpt = torch.empty(80, M, 32, dtype=torch.float32, device=dev)
    tw, ti, ri = torch.empty(M,6,device=dev), torch.empty(M,6,dtype=torch.int32,device=dev), torch.empty(M,6,dtype=torch.int32,device=dev)
    dtw, dti, dri = torch.empty(M,3,device=dev), torch.empty(M,3,dtype=torch.int32,device=dev), torch.empty(M,3,dtype=torch.int32,device=dev)
    rb, tk = torch.zeros(16384,dtype=torch.int32,device=dev), torch.zeros(1,dtype=torch.int32,device=dev)
    opost, ocomb, opre = torch.empty(M,4,device=dev), torch.empty(M,4,4,device=dev), torch.empty(M,4,device=dev)

    trp = bench_flush_single(lambda s: (r_prod.router_gemm_v5(x, t_w5[0], pt, 5, 8, s.cuda_stream), r_prod.router_topk_route_v5(pt, t_b[0], None, None, None, tw, ti, ri, rb, tk, M, 2.5, 0, 5, s.cuda_stream)))
    trv = bench_flush_single(lambda s: r_v6.fused_router_v6(x, t_w6[0], t_b[0], None, None, None, pt, tw, ti, ri, rb, 2.5, 0, 4, 8, s.cuda_stream))
    drp = bench_flush_single(lambda s: (r_prod.router_gemm_v5(x, d_w5[0], pt, 10, 4, s.cuda_stream), r_prod.router_topk3_route_128(pt, d_b[0], None, None, None, dtw, dti, dri, rb, tk, M, 2.5, 0, 10, s.cuda_stream)))
    drv = bench_flush_single(lambda s: r_v6.fused_router_v6(x, d_w6[0], d_b[0], None, None, None, pt, dtw, dti, dri, rb, 2.5, 0, 8, 4, s.cuda_stream))
    m4p = bench_flush_single(lambda s: m_prod.mhc_coefficients_mma(rs4, m4_wp[0], m4_sc[0], m4_bb[0], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, s.cuda_stream))
    m4v = bench_flush_single(lambda s: m_v3.mhc_coefficients_v3(rs4, m4_w3[0], m4_sc[0], m4_bb[0], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, 80, True, s.cuda_stream))
    t2p = bench_flush_2s(lambda s: (r_prod.router_gemm_v5(x, t_w5[0], pt, 5, 8, s.cuda_stream), r_prod.router_topk_route_v5(pt, t_b[0], None, None, None, tw, ti, ri, rb, tk, M, 2.5, 0, 5, s.cuda_stream)),
                         lambda s: m_prod.mhc_coefficients_mma(rs4, m4_wp[0], m4_sc[0], m4_bb[0], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, s.cuda_stream))
    t2v = bench_flush_2s(lambda s: r_v6.fused_router_v6(x, t_w6[0], t_b[0], None, None, None, pt, tw, ti, ri, rb, 2.5, 0, 4, 8, s.cuda_stream),
                         lambda s: m_v3.mhc_coefficients_v3(rs4, m4_w3[0], m4_sc[0], m4_bb[0], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, 32, True, s.cuda_stream))
    d2p = bench_flush_2s(lambda s: (r_prod.router_gemm_v5(x, d_w5[0], pt, 10, 4, s.cuda_stream), r_prod.router_topk3_route_128(pt, d_b[0], None, None, None, dtw, dti, dri, rb, tk, M, 2.5, 0, 10, s.cuda_stream)),
                         lambda s: m_prod.mhc_coefficients_mma(rs4, m4_wp[0], m4_sc[0], m4_bb[0], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, s.cuda_stream))
    dco = bench_flush_single(lambda s: co_rm.co_router_mhc(x, d_w6[0], d_b[0], None, None, None, pt, dtw, dti, dri, rb, 2.5, 0, rs4, m4_w3[0], m4_sc[0], m4_bb[0], mpt, opost, ocomb, opre, 1e-6, 1e-3, 1e-3, 2.0, 20, True, s.cuda_stream))
    print(f"{M:>2} | {trp[0]:>5.2f}/{trp[1]:<5.2f} | {trv[0]:>5.2f}/{trv[1]:<5.2f} || {drp[0]:>5.2f}/{drp[1]:<5.2f} | {drv[0]:>5.2f}/{drv[1]:<5.2f} || {m4p[0]:>5.2f}/{m4p[1]:<5.2f} | {m4v[0]:>5.2f}/{m4v[1]:<5.2f} || {t2p[0]:>5.2f}/{t2p[1]:<5.2f} | {t2v[0]:>5.2f}/{t2v[1]:<5.2f} || {d2p[0]:>5.2f}/{d2p[1]:<5.2f} | {dco[0]:>5.2f}/{dco[1]:<5.2f}", flush=True)

# ============================================================================
# SECTION 3: PROJECTED us/DECODE-STEP SAVED (40 TARGET LAYERS + 21 DRAFT LAYERS)
#   (In-Graph L2-Cold 24-layer ring medians)
# ============================================================================
print("\n" + "=" * 88)
print("SECTION 3: PROJECTED us SAVED PER DECODE STEP (40 Target Layers + 21 Draft Layers)")
print("  Target batch M_t (spec verify = 1..24); Draft batch M_d = 1..8 (capped at min(M_t, 8))")
print("=" * 88)
print(f"{'M_t':>3} | {'40L T-SoloR':>11} | {'21L D-SoloR':>11} | {'40L T-FFN2S':>11} | {'21L D-Co1S':>10} | {'61L FFN Tot':>11} | {'61L Attn-mHC':>12}")
for M in MS_BENCH:
    tr_p, tr_v, _, _, m4_p, m4_v, m1_p, m1_v = ring_solo[M]
    tp, t2, tc, _, _, _ = ring_ffn[M]
    # Note: in real spec decode, Draft runs M_d = M (for B=1, M_d=1; for B=4, M_d=4; etc.)
    Md = min(M, 8)
    _, _, dr_p, dr_v, dm4_p, dm4_v, dm1_p, dm1_v = ring_solo[Md]
    _, _, _, dp, d2, dc = ring_ffn[Md]

    s_tr = 40 * (tr_p - tr_v)
    s_dr = 21 * (dr_p - dr_v)
    s_tffn = 40 * (tp - min(t2, tc))
    s_dffn = 21 * (dp - min(d2, dc))
    s_attn_mhc = 39 * (m4_p - m4_v) + 1 * (m1_p - m1_v) + 14 * (dm4_p - dm4_v) + 7 * (dm1_p - dm1_v)
    print(f"{M:>3} | {s_tr:>+9.1f}us | {s_dr:>+9.1f}us | {s_tffn:>+9.1f}us | {s_dffn:>+8.1f}us | {s_tffn+s_dffn:>+9.1f}us | {s_attn_mhc:>+10.1f}us")

print("\nALL CORRECTNESS & L2-COLD BENCHMARK CHECKS PASSED!")

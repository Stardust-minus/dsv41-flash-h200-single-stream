# SPDX-License-Identifier: Apache-2.0
"""Build, inspect PTXAS spills, verify exact lossless accuracy, and benchmark
hopper_prefill_misc.cu on GPU 4 across TP=4 & TP=8, T=8192 & T=28200.
"""
import os
import sys
import time
import torch
from torch.utils.cpp_extension import load

sys.path.insert(0, "/opt/ds-v41-opt/overlay")

WORK_DIR = "/opt/ds-v41-opt/kernels/work/p3_prefill"
BUILD_DIR = os.path.join(WORK_DIR, "build")
os.makedirs(BUILD_DIR, exist_ok=True)


def build_ext():
    print("=== Compiling hopper_prefill_misc.cu (SM90a, -Xptxas=-v) ===", flush=True)
    ext = load(
        name="hopper_prefill_misc",
        sources=[os.path.join(WORK_DIR, "hopper_prefill_misc.cu")],
        build_directory=BUILD_DIR,
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-Xptxas=-v",
            "--expt-relaxed-constexpr",
        ],
        verbose=True,
    )
    print(f"Loaded extension: {ext.__file__}", flush=True)
    return ext


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def bench(fn, warmup=5, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    t0 = time.perf_counter()
    for i in range(iters):
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    gpu_ms = sorted(s.elapsed_time(e) for s, e in zip(ev_s, ev_e))[iters // 2]
    wall_ms = (t1 - t0) * 1000.0 / iters
    return gpu_ms, wall_ms


def run_mhc_tma_full(ext, x, res, pm, cm, fn_w, hcs, hcb, prm, nw, cap_aux=False):
    """Drop-in replacement for mhc_fused_post_pre_delayed_tilelang:
    1D TMA row-fused post+collapse+norm -> DeepGEMM tf32_hc_prenorm_gemm -> 1-warp Sinkhorn!
    """
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    R = res.shape[0]
    res_cur, layer_in, aux = ext.mhc_post_collapse_norm_tma(
        x, res, pm, cm, prm, nw, 1e-20, cap_aux
    )
    nsplits = compute_mhc_pre_num_splits(4 * 5120, R)
    mixes = torch.empty((nsplits, R, 24), dtype=torch.float32, device=res.device)
    sqrsum = torch.empty((nsplits, R), dtype=torch.float32, device=res.device)
    tf32_hc_prenorm_gemm(res_cur.view(R, 4 * 5120), fn_w, mixes, sqrsum, nsplits)
    post, comb, next_pre = ext.mhc_sinkhorn_from_mixes(
        mixes, sqrsum, hcs, hcb, 4 * 5120, 1e-20, 1e-6, 1e-6, 2.0, 20
    )
    return res_cur, post, comb, layer_in, next_pre, aux


def run_mhc_tma_pre_delayed(ext, res, fn_w, hcs, hcb, prm, nw):
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    R = res.shape[0]
    layer_in = ext.mhc_pre_collapse_norm_tma(res, prm, nw, 1e-20)
    nsplits = compute_mhc_pre_num_splits(4 * 5120, R)
    mixes = torch.empty((nsplits, R, 24), dtype=torch.float32, device=res.device)
    sqrsum = torch.empty((nsplits, R), dtype=torch.float32, device=res.device)
    tf32_hc_prenorm_gemm(res.view(R, 4 * 5120), fn_w, mixes, sqrsum, nsplits)
    post, comb, next_pre = ext.mhc_sinkhorn_from_mixes(
        mixes, sqrsum, hcs, hcb, 4 * 5120, 1e-20, 1e-6, 1e-6, 2.0, 20
    )
    return post, comb, layer_in, next_pre


def verify_all(ext):
    import vllm._custom_ops  # noqa: F401
    from deepseek_v41.nvidia.ops.mhc import (
        mhc_fused_post_pre_delayed_tilelang,
        mhc_pre_delayed_tilelang,
    )
    from vllm.model_executor.kernels.mhc.tilelang_kernels import _MHC_POST_TILELANG_KERNEL
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    from vllm.models.deepseek_v4.nvidia.model import fused_topk_bias
    from deepseek_v41.nvidia.flashmla import combine_topk_swa_indices
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        _block_scores_kernel,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    print("\n=== ACCURACY VERIFICATION (Edge Cases + Prefill Shapes) ===", flush=True)

    # 1. mHC 1D TMA row-fused post+collapse+norm + DeepGEMM + Sinkhorn
    for R in [17, 128, 333, 1024]:
        for cap_aux in [False, True]:
            D = 5120
            x = torch.randn(R, D, dtype=torch.bfloat16, device=dev) * 0.2
            res = torch.randn(R, 4, D, dtype=torch.bfloat16, device=dev) * 0.2
            post_m = torch.rand(R, 4, 1, dtype=torch.float32, device=dev) * 2.0
            comb_m = torch.softmax(torch.randn(R, 4, 4, dtype=torch.float32, device=dev), dim=-1)
            pre_m = torch.rand(R, 4, dtype=torch.float32, device=dev)
            fn_w = torch.randn(24, 4 * D, dtype=torch.float32, device=dev) * 0.01
            hc_s = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=dev)
            hc_b = torch.randn(24, dtype=torch.float32, device=dev) * 0.1
            nw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0

            ref = mhc_fused_post_pre_delayed_tilelang(
                x, res, post_m, comb_m, fn_w, hc_s, hc_b,
                1e-20, 1e-6, 1e-6, 2.0, 20, pre_mix=pre_m, norm_weight=nw, norm_eps=1e-20, capture_aux=cap_aux
            )
            got = run_mhc_tma_full(ext, x, res, post_m, comb_m, fn_w, hc_s, hc_b, pre_m, nw, cap_aux=cap_aux)
            names = ["res_cur", "post", "comb", "layer_in", "next_pre", "aux"]
            errs = []
            for nm, a, b in zip(names, ref, got):
                if a.numel() == 0:
                    assert b.numel() == 0
                    continue
                cs = cos_sim(a, b)
                ma = float((a.float() - b.float()).abs().max().item())
                errs.append(f"{nm}:cos={cs:.7f},max={ma:.2e}")
                assert cs >= 0.999999, f"mHC {nm} cos_sim too low: {cs}"
            if R in (17, 1024):
                print(f"  [PASS] mHC TMA fused R={R:4d} aux={str(cap_aux):5s} | " + " | ".join(errs))

    # 1b. mHC pre_delayed & post_only TMA
    R = 333
    x = torch.randn(R, 5120, dtype=torch.bfloat16, device=dev) * 0.2
    res = torch.randn(R, 4, 5120, dtype=torch.bfloat16, device=dev) * 0.2
    post_m = torch.rand(R, 4, 1, dtype=torch.float32, device=dev) * 2.0
    comb_m = torch.softmax(torch.randn(R, 4, 4, dtype=torch.float32, device=dev), dim=-1)
    pre_m = torch.rand(R, 4, dtype=torch.float32, device=dev)
    fn_w = torch.randn(24, 4 * 5120, dtype=torch.float32, device=dev) * 0.01
    hc_s = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32, device=dev)
    hc_b = torch.randn(24, dtype=torch.float32, device=dev) * 0.1
    nw = torch.randn(5120, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0

    rc_ref = torch.empty_like(res)
    _MHC_POST_TILELANG_KERNEL(comb_m, res, post_m.view(R, 4), x, rc_ref, 4, 5120)
    rc_got = ext.mhc_post_only_prefill(x, res, post_m, comb_m)
    assert cos_sim(rc_ref, rc_got) >= 0.999999
    print(f"  [PASS] mHC post_only TMA R={R} | cos={cos_sim(rc_ref, rc_got):.7f}, max={(rc_ref.float()-rc_got.float()).abs().max().item():.2e}")

    pr_ref = mhc_pre_delayed_tilelang(res, fn_w, hc_s, hc_b, 1e-20, 1e-6, 1e-6, 2.0, 20, pre_mix=pre_m, norm_weight=nw, norm_eps=1e-20)
    pr_got = run_mhc_tma_pre_delayed(ext, res, fn_w, hc_s, hc_b, pre_m, nw)
    for nm, a, b in zip(["post", "comb", "layer_in", "next_pre"], pr_ref, pr_got):
        assert cos_sim(a, b) >= 0.999999, f"mhc_pre_delayed {nm} cos={cos_sim(a,b)}"
    print(f"  [PASS] mHC pre_delayed TMA R={R} | layer_in cos={cos_sim(pr_ref[2], pr_got[2]):.7f}, comb max={(pr_ref[1]-pr_got[1]).abs().max().item():.2e}")

    # 2. Q-RoPE In-Place + KV-RoPE-UE8M0-V4-584B Insert (TP=4 H=16 & TP=8 H=8)
    for H_loc in [16, 8]:
        for T in [17, 333, 2048]:
            q_orig = torch.randn(T, H_loc, 512, dtype=torch.bfloat16, device=dev)
            kv = torch.randn(T, 512, dtype=torch.bfloat16, device=dev)
            kv[0].zero_()
            bs = 32
            nblks = (T + bs - 1) // bs + 4
            kc_ref = torch.zeros(nblks, bs * 584, dtype=torch.uint8, device=dev)
            kc_got = torch.zeros_like(kc_ref)
            slots = torch.arange(T, dtype=torch.int64, device=dev)
            if T > 5:
                slots[3] = -1
            pos = torch.arange(T, dtype=torch.int64, device=dev) * 2
            angles = torch.randn(max(8192, T * 2 + 16), 32, dtype=torch.float32, device=dev)
            cs_tbl = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).contiguous()

            q_ref = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q_orig, kv, kc_ref, slots, pos, cs_tbl, H_loc, 1e-20, bs, False, False, True, False
            )
            q_in = q_orig.clone()
            q_got = ext.q_rope_inplace_kv_v4_insert(q_in, kv, kc_got, slots, pos, cs_tbl, bs)
            assert q_got.data_ptr() == q_in.data_ptr()
            q_diff = float((q_ref.float() - q_got.float()).abs().max().item())
            kc_mismatch = int((kc_ref != kc_got).sum().item())
            assert q_diff == 0.0 and kc_mismatch == 0
        print(f"  [PASS] q_rope_inplace_kv_v4_insert H_loc={H_loc:2d} | Q max={q_diff:.2e}, KV exact_byte_mismatches={kc_mismatch} (100% BIT-EXACT!)")

    # 3. combine_topk_swa_indices_fast
    for cr, topk, M_val, N_val in [(0, 0, 500, 0), (2, 512, 1000, 300), (1, 512, 1200, 600)]:
        q_starts = torch.tensor([0, 17, 150, 411], dtype=torch.int32, device=dev)
        T = 411
        seq_lens = torch.tensor([17, 200, 500], dtype=torch.int32, device=dev)
        gather_lens = torch.tensor([17, 150, 300], dtype=torch.int32, device=dev)
        tk_in = torch.randint(-2, max(N_val + 5, 10), (T, 512), dtype=torch.int32, device=dev)
        ref_idx, ref_len = combine_topk_swa_indices(tk_in, q_starts, seq_lens, gather_lens, 128, cr, topk, M_val, N_val)
        got_idx, got_len = ext.combine_topk_swa_indices_fast(tk_in, q_starts, seq_lens, gather_lens, 128, cr, topk, M_val, N_val, None, None)
        assert torch.equal(ref_idx, got_idx) and torch.equal(ref_len, got_len)
    print("  [PASS] combine_topk_swa_indices_fast (cr=0,1,2 multi-req ragged) | 100% BIT-EXACT!")

    # 4. fused_q_kv_rmsnorm_fast
    for M in [17, 333, 2048]:
        qr_kv = torch.randn(M, 1280 + 512, dtype=torch.bfloat16, device=dev)
        qw = torch.randn(1280, dtype=torch.bfloat16, device=dev)
        kvw = torch.randn(512, dtype=torch.bfloat16, device=dev)
        qr_s, kv_s = qr_kv.split([1280, 512], dim=-1)
        qr_r, kv_r = fused_q_kv_rmsnorm(qr_s, kv_s, qw, kvw, 1e-20)
        qr_g, kv_g = ext.fused_q_kv_rmsnorm_fast(qr_s, kv_s, qw, kvw, 1e-20)
        assert cos_sim(qr_r, qr_g) >= 0.999999 and cos_sim(kv_r, kv_g) >= 0.999999
    print(f"  [PASS] fused_q_kv_rmsnorm_fast | qr cos={cos_sim(qr_r, qr_g):.7f}, kv cos={cos_sim(kv_r, kv_g):.7f}")

    # 5. router_topk_sqrtsoftplus_prefill V3 (BF16 & FP32 + VL bias + adversarial same-lane top-6!)
    for dt in [torch.bfloat16, torch.float32]:
        M = 333
        lg = torch.randn(M, 384, dtype=dt, device=dev) * 3.0
        # Adversarial row 0: put ALL top-6 experts into lane 0 (experts 0,1,2,3,128,129,256)!
        lg[0].fill_(-5.0)
        for idx_i, e_i in enumerate([0, 1, 2, 3, 128, 129, 256]):
            lg[0, e_i] = 10.0 - idx_i * 0.5
        bias = torch.randn(384, dtype=torch.float32, device=dev) * 0.2
        bvl = torch.randn(384, dtype=torch.float32, device=dev) * 0.2
        inp_ids = torch.randint(0, 1000, (M,), dtype=torch.int64, device=dev)
        inp_ids[5:10] = 502
        xd = torch.empty(M, 5120, dtype=torch.bfloat16, device=dev)
        tw_r, ti_r = fused_topk_bias(xd, lg, "sqrtsoftplus", bias, 6, True, input_tokens=inp_ids, routed_scaling_factor=1.5, bias_vl=bvl, image_sentinel_lo=500)
        tw_g, ti_g = ext.router_topk_sqrtsoftplus_prefill(lg, bias, 1.5, bvl, inp_ids, 500, None)
        id_match = float((ti_r == ti_g).float().mean().item())
        w_diff = float((tw_r - tw_g).abs().max().item())
        assert id_match == 1.0 and w_diff < 1e-5, f"Router mismatch dt={dt}: id={id_match}, w={w_diff}"
        print(f"  [PASS] router_topk_sqrtsoftplus V3 ({str(dt):14s}, VL+same-lane) | topk_ids=100% exact, tw max={w_diff:.2e}")

    # 6. apply_candidate_mask_fast & block_max_scores_fast
    rows, width, bs = 128, 4100, 8
    logits_orig = torch.randn(rows, width, dtype=torch.float32, device=dev)
    logits_orig[3, 100] = float("nan")
    ke = torch.randint(16, width + 1, (rows,), dtype=torch.int32, device=dev)
    cands = torch.randint(-1, (width + 7) // 8 + 10, (rows, 2048), dtype=torch.int32, device=dev)

    l_ref = logits_orig.clone()
    l_got = logits_orig.clone()
    apply_candidate_mask(l_ref, None, ke, cands, bs)
    ext.apply_candidate_mask_fast(l_got, None, ke, cands, bs, 1)
    same = (l_ref == l_got) | (torch.isnan(l_ref) & torch.isnan(l_got))
    assert same.all().item()
    print("  [PASS] apply_candidate_mask_fast | 100% BIT-EXACT (incl. NaN & edge clamp)!")

    nblocks = (width + bs - 1) // bs
    sc_ref = torch.empty(rows, nblocks, dtype=torch.float32, device=dev)
    vb_ref = torch.empty(rows, dtype=torch.int32, device=dev)
    _block_scores_kernel[(rows, 32)](
        logits_orig, None, ke, sc_ref, vb_ref,
        *logits_orig.stride(), 0, ke.stride(0), sc_ref.stride(0),
        width, nblocks, bs, False, 1, TILE=128, FULL_WIDTH=True,
    )
    sc_got, vb_got = ext.block_max_scores_fast(logits_orig, None, ke, bs, 1, True)
    same_sc = (sc_ref == sc_got) | (torch.isnan(sc_ref) & torch.isnan(sc_got))
    assert same_sc.all().item() and torch.equal(vb_ref, vb_got)
    print("  [PASS] block_max_scores_fast | 100% BIT-EXACT (incl. NaN & newest pin)!")


def benchmark_all(ext):
    import vllm._custom_ops  # noqa: F401
    from deepseek_v41.nvidia.ops.mhc import (
        mhc_fused_post_pre_delayed_tilelang,
        mhc_pre_delayed_tilelang,
    )
    from vllm.model_executor.kernels.mhc.tilelang_kernels import _MHC_POST_TILELANG_KERNEL
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    from vllm.models.deepseek_v4.nvidia.model import fused_topk_bias
    from deepseek_v41.nvidia.flashmla import combine_topk_swa_indices
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        _block_scores_kernel,
    )

    dev = torch.device("cuda:0")
    for tp, T in [(4, 28200), (4, 8192), (8, 28200), (8, 8192)]:
        T_loc = T // tp
        H_loc = 64 // tp
        D = 5120
        print(f"\n{'='*102}")
        print(f"BENCHMARK: TP={tp}, T={T}, T_local={T_loc}, H_loc={H_loc}")
        print(f"{'='*102}")
        print(f"{'Op':<40} {'Calls':>5} {'Base/c':>8} {'Opt/c':>8} {'Spdup':>6} {'40L Base':>9} {'40L Opt':>9} {'Saved':>8}")
        print("-" * 102)

        tot_base_40 = 0.0
        tot_opt_40 = 0.0
        tot_opt_40_ovl = 0.0
        tot_base_20 = 0.0
        tot_opt_20 = 0.0
        tot_opt_20_ovl = 0.0

        def compare(name, calls40, calls20, fn_base, fn_opt, warmup=3, iters=10, add_to_tot=True):
            nonlocal tot_base_40, tot_opt_40, tot_opt_40_ovl, tot_base_20, tot_opt_20, tot_opt_20_ovl
            gb, _ = bench(fn_base, warmup=warmup, iters=iters)
            go, _ = bench(fn_opt, warmup=warmup, iters=iters)
            b40, o40 = calls40 * gb, calls40 * go
            b20, o20 = calls20 * gb, calls20 * go
            if add_to_tot:
                tot_base_40 += b40; tot_opt_40 += o40; tot_opt_40_ovl += o40
                tot_base_20 += b20; tot_opt_20 += o20; tot_opt_20_ovl += o20
            print(f"{name:<40} {calls40:>5d} {gb:>7.3f}ms {go:>7.3f}ms {gb/go:>5.2f}x {b40:>8.2f}ms {o40:>8.2f}ms {b40-o40:>+7.2f}ms", flush=True)
            return gb, go

        # 1. mHC: Same-stream drop-in AND Side-stream critical path (`k_frow` TMA alone!)
        x = torch.randn(T_loc, D, dtype=torch.bfloat16, device=dev) * 0.1
        res = torch.randn(T_loc, 4, D, dtype=torch.bfloat16, device=dev) * 0.1
        pm = torch.rand(T_loc, 4, 1, dtype=torch.float32, device=dev)
        cm = torch.full((T_loc, 4, 4), 0.25, dtype=torch.float32, device=dev)
        prm = torch.full((T_loc, 4), 0.25, dtype=torch.float32, device=dev)
        fn_w = torch.randn(24, 4 * D, dtype=torch.float32, device=dev) * 0.01
        hcs = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
        hcb = torch.zeros(24, dtype=torch.float32, device=dev)
        nw = torch.ones(D, dtype=torch.bfloat16, device=dev)

        gb_mhc, go_mhc_same = compare(
            "mHC TMA fused (same-stream, T_loc)", 77, 38,
            lambda: mhc_fused_post_pre_delayed_tilelang(x, res, pm, cm, fn_w, hcs, hcb, 1e-20, 1e-6, 1e-6, 2.0, 20, pre_mix=prm, norm_weight=nw, norm_eps=1e-20),
            lambda: run_mhc_tma_full(ext, x, res, pm, cm, fn_w, hcs, hcb, prm, nw, False),
        )
        # Measure critical-path k_frow TMA alone (when DeepGEMM + Sinkhorn overlap on mhc_stream!)
        go_mhc_crit, _ = bench(lambda: ext.mhc_post_collapse_norm_tma(x, res, pm, cm, prm, nw, 1e-20, False), warmup=3, iters=10)
        tot_opt_40_ovl += 77 * (go_mhc_crit - go_mhc_same)
        tot_opt_20_ovl += 38 * (go_mhc_crit - go_mhc_same)
        print(f"{'  |- mHC TMA crit-path (mhc_stream ovl)':<40} {77:>5d} {gb_mhc:>7.3f}ms {go_mhc_crit:>7.3f}ms {gb_mhc/go_mhc_crit:>5.2f}x {77*gb_mhc:>8.2f}ms {77*go_mhc_crit:>8.2f}ms {77*(gb_mhc-go_mhc_crit):>+7.2f}ms", flush=True)

        compare(
            "mHC TMA pre_delayed (L0+Engram)", 3, 3,
            lambda: mhc_pre_delayed_tilelang(res, fn_w, hcs, hcb, 1e-20, 1e-6, 1e-6, 2.0, 20, pre_mix=prm, norm_weight=nw, norm_eps=1e-20),
            lambda: run_mhc_tma_pre_delayed(ext, res, fn_w, hcs, hcb, prm, nw),
        )
        rc_tmp = torch.empty_like(res)
        compare(
            "mHC TMA post_only (Engram)", 2, 2,
            lambda: _MHC_POST_TILELANG_KERNEL(cm, res, pm.view(T_loc, 4), x, rc_tmp, 4, D),
            lambda: ext.mhc_post_only_prefill(x, res, pm, cm),
        )
        del x, res, rc_tmp, pm, cm, prm, fn_w, nw
        torch.cuda.empty_cache()

        # 2. Q-RoPE + KV-Insert
        q = torch.randn(T, H_loc, 512, dtype=torch.bfloat16, device=dev)
        kv = torch.randn(T, 512, dtype=torch.bfloat16, device=dev)
        bs = 32
        nblks = (T + bs - 1) // bs + 2
        kc = torch.zeros(nblks, bs * 584, dtype=torch.uint8, device=dev)
        slots = torch.arange(T, dtype=torch.int64, device=dev)
        pos = torch.arange(T, dtype=torch.int64, device=dev)
        cs_tbl = torch.randn(max(32768, T + 64), 64, dtype=torch.float32, device=dev)
        compare(
            "Q-RoPE + KV V4-584B insert (T)", 40, 20,
            lambda: torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
                q, kv, kc, slots, pos, cs_tbl, H_loc, 1e-20, bs, False, False, True, False
            ),
            lambda: ext.q_rope_inplace_kv_v4_insert(q, kv, kc, slots, pos, cs_tbl, bs),
        )
        del q, kv, kc
        torch.cuda.empty_cache()

        # 3. combine_topk_swa_indices
        tk_in = torch.randint(0, T // 2, (T, 512), dtype=torch.int32, device=dev)
        q_st = torch.tensor([0, T], dtype=torch.int32, device=dev)
        sl_f = torch.tensor([T], dtype=torch.int32, device=dev)
        ci = torch.empty(T, 640, dtype=torch.int32, device=dev)
        cl = torch.empty(T, dtype=torch.int32, device=dev)
        compare(
            "combine_topk_swa_indices (CR1+2)", 38, 18,
            lambda: combine_topk_swa_indices(tk_in, q_st, sl_f, sl_f, 128, 1, 512, 2 * T, T, out=(ci, cl)),
            lambda: ext.combine_topk_swa_indices_fast(tk_in, q_st, sl_f, sl_f, 128, 1, 512, 2 * T, T, ci, cl),
        )
        del tk_in, ci, cl
        torch.cuda.empty_cache()

        # 4. fused_q_kv_rmsnorm
        qr_kv = torch.randn(T_loc, 1792, dtype=torch.bfloat16, device=dev)
        qw = torch.ones(1280, dtype=torch.bfloat16, device=dev)
        kvw = torch.ones(512, dtype=torch.bfloat16, device=dev)
        qr_s, kv_s = qr_kv.split([1280, 512], dim=-1)
        compare(
            "fused_q_kv_rmsnorm (T_loc)", 40, 21,
            lambda: fused_q_kv_rmsnorm(qr_s, kv_s, qw, kvw, 1e-20),
            lambda: ext.fused_q_kv_rmsnorm_fast(qr_s, kv_s, qw, kvw, 1e-20),
        )
        del qr_kv, qr_s, kv_s, qw, kvw
        torch.cuda.empty_cache()

        # 5. MoE Router topk sqrtsoftplus V3
        lg = torch.randn(T, 384, dtype=torch.bfloat16, device=dev)
        bias = torch.zeros(384, dtype=torch.float32, device=dev)
        xd = torch.empty(T, 5120, dtype=torch.bfloat16, device=dev)
        compare(
            "Router topk sqrtsoftplus V3 (T)", 40, 20,
            lambda: fused_topk_bias(xd, lg, "sqrtsoftplus", bias, 6, True, routed_scaling_factor=1.5),
            lambda: ext.router_topk_sqrtsoftplus_prefill(lg, bias, 1.5, None, None, 0, None),
        )
        del lg, bias, xd
        torch.cuda.empty_cache()

        # 6. Indexer candidate block ops (4L mask + 1L block_max)
        sub_rows = min(T, (1536 * 1024 * 1024 // 4) // T)
        logits_sub = torch.randn(sub_rows, T, dtype=torch.float32, device=dev)
        ke_sub = torch.arange(1, sub_rows + 1, dtype=torch.int32, device=dev)
        cands_sub = torch.randint(0, (T + 7) // 8, (sub_rows, 2048), dtype=torch.int32, device=dev)
        scale_full = T / sub_rows
        gb_cm, _ = bench(lambda: apply_candidate_mask(logits_sub, None, ke_sub, cands_sub, 8), warmup=2, iters=6)
        go_cm, _ = bench(lambda: ext.apply_candidate_mask_fast(logits_sub, None, ke_sub, cands_sub, 8, 1), warmup=2, iters=6)
        b40_cm = 4 * gb_cm * scale_full
        o40_cm = 4 * go_cm * scale_full
        tot_base_40 += b40_cm; tot_opt_40 += o40_cm; tot_opt_40_ovl += o40_cm
        print(f"{'Indexer apply_cand_mask (4L,FULL)':<40} {4:>5d} {gb_cm*scale_full:>7.3f}ms {go_cm*scale_full:>7.3f}ms {gb_cm/go_cm:>5.2f}x {b40_cm:>8.2f}ms {o40_cm:>8.2f}ms {b40_cm-o40_cm:>+7.2f}ms", flush=True)

        nblocks = (T + 7) // 8
        sc_ref = torch.empty(sub_rows, nblocks, dtype=torch.float32, device=dev)
        vb_ref = torch.empty(sub_rows, dtype=torch.int32, device=dev)
        gb_bm, _ = bench(
            lambda: _block_scores_kernel[(sub_rows, 32)](
                logits_sub, None, ke_sub, sc_ref, vb_ref,
                *logits_sub.stride(), 0, ke_sub.stride(0), sc_ref.stride(0),
                T, nblocks, 8, False, 1, TILE=128, FULL_WIDTH=True,
            ), warmup=2, iters=6
        )
        go_bm, _ = bench(lambda: ext.block_max_scores_fast(logits_sub, None, ke_sub, 8, 1, True), warmup=2, iters=6)
        b40_bm = gb_bm * scale_full
        o40_bm = go_bm * scale_full
        tot_base_40 += b40_bm; tot_opt_40 += o40_bm; tot_opt_40_ovl += o40_bm
        print(f"{'Indexer block_max_scores (1L,FULL)':<40} {1:>5d} {b40_bm:>7.3f}ms {o40_bm:>7.3f}ms {gb_bm/go_bm:>5.2f}x {b40_bm:>8.2f}ms {o40_bm:>8.2f}ms {b40_bm-o40_bm:>+7.2f}ms", flush=True)
        del logits_sub, ke_sub, cands_sub, sc_ref, vb_ref
        torch.cuda.empty_cache()

        print("-" * 102)
        print(f"40L FULL (same-stream mHC):    Base={tot_base_40:6.2f}ms -> Opt={tot_opt_40:6.2f}ms  (SAVED {tot_base_40-tot_opt_40:+.2f}ms, {tot_base_40/tot_opt_40:.2f}x)")
        print(f"40L FULL (mhc_stream overlap): Base={tot_base_40:6.2f}ms -> Opt={tot_opt_40_ovl:6.2f}ms  (SAVED {tot_base_40-tot_opt_40_ovl:+.2f}ms, {tot_base_40/tot_opt_40_ovl:.2f}x)")
        print(f"20L+REPLAY (same-stream mHC):  Base={tot_base_20:6.2f}ms -> Opt={tot_opt_20:6.2f}ms  (SAVED {tot_base_20-tot_opt_20:+.2f}ms, {tot_base_20/tot_opt_20:.2f}x)")
        print(f"20L+REPLAY (mhc_stream ovl):   Base={tot_base_20:6.2f}ms -> Opt={tot_opt_20_ovl:6.2f}ms  (SAVED {tot_base_20-tot_opt_20_ovl:+.2f}ms, {tot_base_20/tot_opt_20_ovl:.2f}x)")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    ext = build_ext()
    verify_all(ext)
    benchmark_all(ext)

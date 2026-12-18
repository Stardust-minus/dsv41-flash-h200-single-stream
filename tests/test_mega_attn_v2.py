# SPDX-License-Identifier: Apache-2.0
# Exactness verification & apples-to-apples L2-cold CUDAGraph benchmark for
# Hybrid Persistent Mega-Attention-v2 + Production Humming V3 MXFP4 MoE || Shared Expert
# (DeepSeek-V4.1-Flash-1214, Hopper SM90a, TP=4 & TP=8, M=8 u=23 & M=1 u=6).

import argparse
import os
import subprocess
import sys
import time

import torch
from torch.utils.cpp_extension import load

WORK_DIR = "/opt/ds-v41-opt/kernels/work/p3_mega2"
BUILD_DIR = os.path.join(WORK_DIR, "build")
PROD_BUILD = "/opt/ds-v41-opt/kernels/build"

sys.path.insert(0, WORK_DIR)
import test_mega_v2 as base_mod


def build_mega_attn_v2(force_rebuild: bool = False):
    os.makedirs(BUILD_DIR, exist_ok=True)
    so_path = os.path.join(BUILD_DIR, "hopper_mega_attn_v2.so")
    if force_rebuild and os.path.exists(so_path):
        os.remove(so_path)
    t0 = time.time()
    ext = load(
        name="hopper_mega_attn_v2",
        sources=[os.path.join(WORK_DIR, "hopper_mega_attn_v2.cu")],
        build_directory=BUILD_DIR,
        extra_include_paths=[WORK_DIR],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--use_fast_math",
            "--ptxas-options=-v",
            "-lineinfo",
        ],
        verbose=True,
    )
    print(
        f"[BUILD] hopper_mega_attn_v2 compiled in {time.time() - t0:.2f}s "
        f"(SMEM={ext.SMEM_BYTES} B = {ext.SMEM_BYTES/1024:.2f} KB, "
        f"CNT={ext.CNT_BYTES} B, RouteRecord={ext.ROUTE_BYTES} B)"
    )
    return ext


def print_elf_text_sizes(so_path: str):
    out = subprocess.check_output(["cuobjdump", "-elf", so_path], text=True)
    print("\n=== ELF .text SIZES (hopper_mega_attn_v2.so) ===")
    for ln in out.splitlines():
        if "PROGBITS" in ln and ".text._ZN12mega_attn_v2" in ln:
            parts = ln.split()
            sz_hex = parts[2]
            sz_b = int(sz_hex, 16)
            name = parts[-1].split("mega_attn_v2_kernel")[-1]
            print(f"  mega_attn_v2_kernel{name:18s} : {sz_b:7d} B = {sz_b/1024:6.2f} KB")


def create_mega_attn_workspace(attn_ext, tp: int, device="cuda"):
    max_m = 8
    ws = {
        "C_SSA": torch.zeros((1,), dtype=torch.int32, device=device),
        "C_SS": torch.zeros((1,), dtype=torch.int32, device=device),
        "tick": torch.zeros((132,), dtype=torch.int32, device=device),
        "cnt": torch.zeros((2 * attn_ext.CNT_BYTES,), dtype=torch.uint8, device=device),
        "attn_sq": torch.zeros((2, max_m, 132), dtype=torch.float32, device=device),
        "ffn_sq": torch.zeros((2, max_m, 132), dtype=torch.float32, device=device),
        "mix_attn": torch.zeros((2, max_m, 132, 32), dtype=torch.float32, device=device),
        "mix_ffn": torch.zeros((2, max_m, 132, 32), dtype=torch.float32, device=device),
        "post_a": torch.zeros((2, max_m, 4), dtype=torch.float32, device=device),
        "comb_a": torch.zeros((2, max_m, 16), dtype=torch.float32, device=device),
        "pre_a": torch.zeros((2, max_m, 4), dtype=torch.float32, device=device),
        "x_norm_a": torch.zeros((2, max_m, 5120), dtype=torch.bfloat16, device=device),
        "qr_kv": torch.zeros((2, max_m, 1792), dtype=torch.bfloat16, device=device),
        "qr": torch.zeros((2, max_m, 1280), dtype=torch.bfloat16, device=device),
        "q": torch.zeros((2, max_m, 16, 512), dtype=torch.bfloat16, device=device),
        "mla_part": torch.zeros((2, max_m, 16, 16, 512), dtype=torch.float32, device=device),
        "mla_stats": torch.zeros((2, max_m, 16, 16, 2), dtype=torch.float32, device=device),
        "attn_out": torch.zeros((2, max_m, 16, 512), dtype=torch.bfloat16, device=device),
        "woa_part": torch.zeros((2, 2, max_m, 1024), dtype=torch.float32, device=device),
        "z": torch.zeros((2, max_m, 2048), dtype=torch.bfloat16, device=device),
        "router_part": torch.zeros((2, 5, max_m, 384), dtype=torch.float32, device=device),
        "tp": tp,
        "rank": 0,
        "capacity_m": max_m,
        "prof_ns": torch.zeros((132, attn_ext.NPROF), dtype=torch.int64, device=device),
    }
    return ws


class HybridMegaAttnMoERunner:
    """2-Layer Hybrid Runner:
      L0: Mega-Attn-v2 (has_prev_moe=False) -> Humming V3 MoE || Shared Expert (shared_stream)
      L1: Mega-Attn-v2 (has_prev_moe=True: fuses L0 finalize_add + AR#2 + mHC post + L1 Attn..Router!)
          -> Humming V3 MoE || Shared Expert (shared_stream)
      Epilogue: mxfp4_moe_finalize_add + baseline_mhc_seam (matches Baseline A exactly!)
    """

    def __init__(self, tp, M, layers, attn_ext, mega_ext, mhc_ext, gemv_ext, moe_ext, device="cuda"):
        self.tp = tp
        self.M = M
        self.layers = [dict(L, swa_bs=L.get("swa_bs", 64), cmp_bs=L.get("cmp_bs", 64)) for L in layers]
        self.attn_ext = attn_ext
        self.mega_ext = mega_ext
        self.mhc_ext = mhc_ext
        self.gemv_ext = gemv_ext
        self.moe_ext = moe_ext
        self.device = device

        n_inter_h = 576 if tp == 4 else 320
        max_routes = M * 6

        self.ws = create_mega_attn_workspace(attn_ext, tp, device=device)
        self.shared_stream = torch.cuda.Stream(device=device)

        # Persistent preallocated buffers (100% CUDAGraph safe!)
        self.x_norm_f = torch.empty((M, 5120), dtype=torch.bfloat16, device=device)
        self.x4s_buf = [torch.empty((M, 4, 5120), dtype=torch.bfloat16, device=device) for _ in range(3)]
        self.post_f = [torch.empty((M, 4), dtype=torch.float32, device=device) for _ in range(2)]
        self.comb_f = [torch.empty((M, 16), dtype=torch.float32, device=device) for _ in range(2)]
        self.pre_f = [torch.empty((M, 4), dtype=torch.float32, device=device) for _ in range(2)]
        self.tk_wt = [torch.empty((M, 6), dtype=torch.float32, device=device) for _ in range(2)]
        self.tk_id = [torch.empty((M, 6), dtype=torch.int32, device=device) for _ in range(2)]
        self.route_idx = [torch.empty((M, 6), dtype=torch.int32, device=device) for _ in range(2)]
        self.route_buf = [torch.zeros((4096 * 4,), dtype=torch.uint8, device=device) for _ in range(2)]

        self.inter13_splits = torch.empty((2, max_routes, n_inter_h * 2), dtype=torch.float32, device=device)
        self.inter_out = torch.empty((max_routes, n_inter_h), dtype=torch.bfloat16, device=device)
        self.out_perm = torch.empty((max_routes, 5120), dtype=torch.bfloat16, device=device)
        self.sh_out = torch.empty((M, 5120), dtype=torch.bfloat16, device=device)
        self.moe_out = torch.empty((M, 5120), dtype=torch.bfloat16, device=device)
        self.prev_aux = torch.empty((M, 5120), dtype=torch.bfloat16, device=device)

    def run(
        self,
        init_x4s,
        init_pre,
        positions,
        comm_mode: int = 0,
        profile_layer: int = -1,
        capture_aux: bool = False,
    ):
        main_s = torch.cuda.current_stream(self.device)
        main_ptr = main_s.cuda_stream
        sh_ptr = self.shared_stream.cuda_stream

        sh_out_ref = None
        for li, L in enumerate(self.layers):
            has_prev = li > 0
            in_x4s = init_x4s if li == 0 else self.x4s_buf[li - 1]
            in_pre = init_pre if li == 0 else self.pre_f[li - 1]
            prev_post = self.post_f[li - 1] if has_prev else None
            prev_comb = self.comb_f[li - 1] if has_prev else None
            prev_out_perm = self.out_perm if has_prev else None
            prev_tk_wt = self.tk_wt[li - 1] if has_prev else None
            prev_sh = sh_out_ref if has_prev else None
            aux_out = self.prev_aux if (has_prev and capture_aux) else None

            if has_prev:
                main_s.wait_stream(self.shared_stream)

            self.attn_ext.run_mega_attn_v2(
                self.ws,
                L,
                self.tp,
                comm_mode,
                (profile_layer == li),
                has_prev,
                in_x4s,
                in_pre,
                prev_post,
                prev_comb,
                prev_out_perm,
                prev_tk_wt,
                None,
                prev_sh,
                positions,
                self.x_norm_f,
                self.x4s_buf[li],
                self.post_f[li],
                self.comb_f[li],
                self.pre_f[li],
                self.tk_wt[li],
                self.tk_id[li],
                self.route_idx[li],
                self.route_buf[li],
                aux_out,
                1e-20,
                1e-6,
                1e-20,
                1.5,
                main_ptr,
            )

            # Overlap shared_experts on shared_stream concurrently with high-occupancy Humming V3!
            self.shared_stream.wait_stream(main_s)
            sh_gu = self.gemv_ext.mxfp8_gemv(
                self.x_norm_f, L["sh_w13_w3"], L["sh_w13_s3"], 32, 0, sh_ptr
            )
            sh_out_ref = self.gemv_ext.fused_swiglu_mxfp8_gemv(
                sh_gu, L["sh_w2_w"], L["sh_w2_s"], 10.0, 1, sh_ptr
            )

            # High-occupancy standalone Humming V3 MXFP4 MoE (directly consumes Mega-Attn-v2 route_buf!)
            self.moe_ext.mxfp4_moe_humming_deferred_prero(
                self.x_norm_f,
                L["w13"],
                L["w2"],
                L["s13"],
                L["s2"],
                L["s13_2"],
                L["s2_2"],
                self.route_buf[li],
                self.inter13_splits,
                self.inter_out,
                self.out_perm,
                self.M * 6,
                10.0,
                main_ptr,
            )

        # Final Epilogue after Layer 1 (matches Baseline A!)
        last = len(self.layers) - 1
        main_s.wait_stream(self.shared_stream)
        self.moe_ext.mxfp4_moe_finalize_add(
            self.out_perm, self.tk_wt[last], sh_out_ref, self.moe_out, self.M, 6, main_ptr
        )
        self.mega_ext.baseline_mhc_seam(
            self.moe_out,
            self.x4s_buf[last],
            self.post_f[last],
            self.comb_f[last],
            None,
            None,
            self.x4s_buf[2],
            None,
            1e-20,
            main_ptr,
        )
        return self.x4s_buf[2], self.pre_f[last]


def print_attn_prof(prof_ns: torch.Tensor, label: str):
    p = prof_ns.cpu()  # [132, 15]
    names = [
        ("A1 (Entry/PrevMoE+AR2)", 0, 1),
        ("A2 (attn_norm)", 1, 2),
        ("A3 (wqa_wkv / hcA)", 2, 3),
        ("A4 (hcA || qn || kvi)", 3, 4),
        ("A5 (wq_b+RoPE / hcA Sink)", 4, 5),
        ("A6 (SparseMLA + Comb)", 5, 7),
        ("F1 (wo_a)", 7, 8),
        ("F2 (wo_b + AR#1)", 8, 9),
        ("G  (FFN mHC + x4s)", 9, 10),
        ("H1 (ffn_norm)", 10, 11),
        ("H2 (Direct-L2 Router / hcF)", 11, 12),
        ("H3a (hcF dots / Top6+Route)", 12, 13),
        ("H3b (FFN Sinkhorn || PDL)", 13, 14),
    ]
    t0 = p[:, 0].min().item()
    t_end = p[:, 14].max().item()
    t_rt = p[120, 13].item()
    print(
        f"  --- Mega-Attn-v2 Phase Breakdown ({label}): total={(t_end-t0)/1e3:.2f} us | "
        f"RouteRecord+PDL ready={(t_rt-t0)/1e3:.2f} us ---"
    )
    for nm, s0, s1 in names:
        d = (p[:, s1] - p[:, s0]).float() / 1e3
        print(
            f"    {nm:26s}: CTA0={d[0]:5.2f} us | CTA56={d[56]:5.2f} us | CTA120={d[120]:5.2f} us | med={d.median().item():5.2f} us"
        )


def verify_route_record_exact(
    rb_ref: torch.Tensor, rb_got: torch.Tensor, tk_id_got: torch.Tensor
) -> tuple[bool, str]:
    a = rb_ref.view(torch.int32).cpu()
    b = rb_got.view(torch.int32).cpu()
    na, nb = int(a[0].item()), int(b[0].item())
    MAX_R = 192
    tok_off = 1 + 2 * MAX_R
    rte_off = 1 + 2 * MAX_R + MAX_R * 8

    # 1. Verify rb_got is 100% bit-exact for tk_id_got (Humming V3 ABI contract!)
    tk_flat = tk_id_got.reshape(-1).cpu().tolist()
    by_exp: dict[int, list[int]] = {}
    for rte, e in enumerate(tk_flat):
        if e >= 0:
            by_exp.setdefault(int(e), []).append(rte)
    exps_sorted = sorted(by_exp.keys())
    abi_ok = (nb == len(exps_sorted))
    if abi_ok:
        for t, e in enumerate(exps_sorted):
            rtes = by_exp[e]
            if int(b[1 + t]) != e or int(b[1 + MAX_R + t]) != len(rtes):
                abi_ok = False
                break
            for j in range(8):
                exp_rte = rtes[j] if j < len(rtes) else -1
                exp_tok = (rtes[j] // 6) if j < len(rtes) else -1
                if int(b[rte_off + t * 8 + j]) != exp_rte or int(b[tok_off + t * 8 + j]) != exp_tok:
                    abi_ok = False
                    break

    # 2. Also compare against ref RouteRecord (exp/cnt/tok match even if two near-tied slots swap!)
    ref_match = (na == nb)
    exp_ok = ref_match and torch.equal(a[1 : 1 + na], b[1 : 1 + nb])
    cnt_ok = ref_match and torch.equal(a[1 + MAX_R : 1 + MAX_R + na], b[1 + MAX_R : 1 + MAX_R + nb])
    tok_ok = ref_match and torch.equal(a[tok_off : tok_off + na * 8], b[tok_off : tok_off + nb * 8])
    rte_ok = ref_match and torch.equal(a[rte_off : rte_off + na * 8], b[rte_off : rte_off + nb * 8])
    return abi_ok and exp_ok and cnt_ok and tok_ok, (
        f"abi={abi_ok} tiles={nb} exp={exp_ok} cnt={cnt_ok} tok={tok_ok} rte={rte_ok}"
    )


def run_exactness_suite(attn_ext, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext):
    print("\n" + "=" * 80)
    print("STEP 1: 2-LAYER HYBRID EXACTNESS VERIFICATION (TP=4 & TP=8, M=8 u=23 & M=1 u=6 + SWA-only)")
    print("=" * 80)
    all_ok = True

    for tp in (4, 8):
        for M, target_u in ((8, 23), (1, 6)):
            init_x4s, init_pre, positions, layers = base_mod.create_two_layers(
                tp, M, target_u, mega_ext, mhc_ext, router_ext
            )
            base_mod.retune_layers_for_target_u(
                tp, M, target_u, init_x4s, init_pre, positions, layers,
                mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext
            )
            swa_backup = [L["swa_kv_cache"].clone() for L in layers]

            # 1. Run Layer-0-only reference to compare L0 RouteRecord, topk_ids, kv_cache bit-exactness!
            base_1l = base_mod.BaselineSuperPDLRunner(
                tp, M, layers[:1], mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext
            )
            ref_1l_x4s, ref_1l_pre, uniq_1l = base_1l.run(init_x4s, init_pre, positions, record_unique=True)
            torch.cuda.synchronize()
            ref_l0_kv = layers[0]["swa_kv_cache"].clone()
            ref_l0_tk_id = base_1l.topk_ids.clone()
            ref_l0_rb = base_1l.route_buf.clone()
            ref_l0_aux = ref_1l_x4s.float().mean(dim=1).to(torch.bfloat16)

            # 2. Run full 2L Baseline A reference
            for li in range(2):
                layers[li]["swa_kv_cache"].copy_(swa_backup[li])
            base_2l = base_mod.BaselineSuperPDLRunner(
                tp, M, layers, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext
            )
            ref_2l_x4s, ref_2l_pre, uniq_2l = base_2l.run(init_x4s, init_pre, positions, record_unique=True)
            torch.cuda.synchronize()

            # 3. Run full 2L Hybrid B (Mega-Attn-v2 -> Humming V3 MoE || Shared -> Mega-Attn-v2 [has_prev_moe=True] -> ...)
            for li in range(2):
                layers[li]["swa_kv_cache"].copy_(swa_backup[li])
            hyb = HybridMegaAttnMoERunner(tp, M, layers, attn_ext, mega_ext, mhc_ext, gemv_ext, moe_ext)
            got_2l_x4s, got_2l_pre = hyb.run(init_x4s, init_pre, positions, capture_aux=True)
            torch.cuda.synchronize()
            got_l0_kv = layers[0]["swa_kv_cache"].clone()

            cos_x, max_x, mean_x = base_mod.cos_sim_and_err(got_2l_x4s, ref_2l_x4s)
            cos_p, max_p, _ = base_mod.cos_sim_and_err(got_2l_pre, ref_2l_pre)
            cos_aux, _, _ = base_mod.cos_sim_and_err(hyb.prev_aux, ref_l0_aux)
            ti_set_exact = all(
                set(hyb.tk_id[0][m].tolist()) == set(ref_l0_tk_id[m].tolist()) for m in range(M)
            )
            rb_ok, rb_msg = verify_route_record_exact(ref_l0_rb, hyb.route_buf[0], hyb.tk_id[0])
            kv_exact = bool(torch.equal(got_l0_kv, ref_l0_kv))

            # 4. 5x CUDAGraph replay invariance
            g_hyb = torch.cuda.CUDAGraph()
            sc = torch.cuda.Stream()
            with torch.cuda.stream(sc):
                for _ in range(2):
                    for li in range(2):
                        layers[li]["swa_kv_cache"].copy_(swa_backup[li])
                    hyb.run(init_x4s, init_pre, positions)
                torch.cuda.synchronize()
                with torch.cuda.graph(g_hyb, stream=sc):
                    hyb.run(init_x4s, init_pre, positions)
            torch.cuda.synchronize()
            first_out = None
            rep_cos = 1.0
            for r in range(5):
                for li in range(2):
                    layers[li]["swa_kv_cache"].copy_(swa_backup[li])
                g_hyb.replay()
                torch.cuda.synchronize()
                cur = hyb.x4s_buf[2].clone()
                if first_out is None:
                    first_out = cur
                else:
                    rc, _, _ = base_mod.cos_sim_and_err(cur, first_out)
                    rep_cos = min(rep_cos, rc)

            ok = (cos_x > 0.9999) and (cos_p > 0.99999) and (cos_aux > 0.9999) and rb_ok and kv_exact and (rep_cos > 0.999999)
            all_ok = all_ok and ok
            print(
                f"[TP={tp} M={M} 2L u={uniq_2l}] x_4s: cos={cos_x:.7f} max_err={max_x:.5f} mean={mean_x:.5f} | "
                f"pre: cos={cos_p:.7f} | aux: cos={cos_aux:.7f} | L0 ti_set={ti_set_exact} rb=({rb_msg}) kv={kv_exact} | "
                f"5x_graph_cos={rep_cos:.7f} -> {'PASS' if ok else 'FAIL'}"
            )

    # 5. Also verify SWA-only (has_cmp=False, Layers 0/1 mode) on TP=4 M=8
    init_x4s, init_pre, positions, layers = base_mod.create_two_layers(
        4, 8, 23, mega_ext, mhc_ext, router_ext
    )
    base_mod.retune_layers_for_target_u(
        4, 8, 23, init_x4s, init_pre, positions, layers,
        mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext
    )
    for L in layers:
        L["cmp_lens"].zero_()
    swa_backup = [L["swa_kv_cache"].clone() for L in layers]
    base_swa = base_mod.BaselineSuperPDLRunner(4, 8, layers, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext)
    ref_swa_x4s, ref_swa_pre, _ = base_swa.run(init_x4s, init_pre, positions)
    torch.cuda.synchronize()

    # Pass cmp_* = None to trigger fast-skip SWA-only path in Mega-Attn-v2!
    swa_layers = []
    for li, L in enumerate(layers):
        L2 = dict(L)
        L2["swa_kv_cache"].copy_(swa_backup[li])
        L2["cmp_kv_cache"] = None
        L2["cmp_indices"] = None
        L2["cmp_lens"] = None
        swa_layers.append(L2)
    hyb_swa = HybridMegaAttnMoERunner(4, 8, swa_layers, attn_ext, mega_ext, mhc_ext, gemv_ext, moe_ext)
    got_swa_x4s, got_swa_pre = hyb_swa.run(init_x4s, init_pre, positions)
    torch.cuda.synchronize()
    cos_s, max_s, _ = base_mod.cos_sim_and_err(got_swa_x4s, ref_swa_x4s)
    ok_s = cos_s > 0.9999
    all_ok = all_ok and ok_s
    print(f"[TP=4 M=8 2L SWA-ONLY (has_cmp=False)] x_4s: cos={cos_s:.7f} max_err={max_s:.5f} -> {'PASS' if ok_s else 'FAIL'}")

    return all_ok


def run_benchmark_suite(attn_ext, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext, iters: int = 80):
    print("\n" + "=" * 80)
    print(f"STEP 2: APPLES-TO-APPLES L2-COLD CUDAGRAPH BENCHMARK (192 MiB L2 flush, {iters} iters)")
    print("=" * 80)
    flush_buf = torch.empty((48 * 1024 * 1024,), dtype=torch.int32, device="cuda")

    def bench_graph(g):
        for _ in range(10):
            flush_buf.fill_(1)
            g.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            flush_buf.fill_(1)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            g.replay()
            e1.record()
            e1.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        ts.sort()
        return ts[len(ts) // 2], ts[len(ts) // 4], ts[3 * len(ts) // 4]

    for tp in (4, 8):
        for M, target_u in ((8, 23), (1, 6)):
            init_x4s, init_pre, positions, layers = base_mod.create_two_layers(
                tp, M, target_u, mega_ext, mhc_ext, router_ext
            )
            base_mod.retune_layers_for_target_u(
                tp, M, target_u, init_x4s, init_pre, positions, layers,
                mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext
            )

            # Capture Baseline A (2L CUDAGraph Super-PDL)
            base_r = base_mod.BaselineSuperPDLRunner(
                tp, M, layers, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext
            )
            for _ in range(5):
                _, _, uniqs = base_r.run(init_x4s, init_pre, positions, record_unique=True)
            torch.cuda.synchronize()

            g_base = torch.cuda.CUDAGraph()
            sc = torch.cuda.Stream()
            with torch.cuda.stream(sc):
                for _ in range(3):
                    base_r.run(init_x4s, init_pre, positions, record_unique=False)
                torch.cuda.synchronize()
                with torch.cuda.graph(g_base, stream=sc):
                    base_r.run(init_x4s, init_pre, positions, record_unique=False)
            torch.cuda.synchronize()

            # Capture Hybrid B (2L CUDAGraph: Mega-Attn-v2 -> Humming V3 MoE || Shared -> Mega-Attn-v2 [fused AR#2] -> ...)
            hyb = HybridMegaAttnMoERunner(tp, M, layers, attn_ext, mega_ext, mhc_ext, gemv_ext, moe_ext)
            for _ in range(5):
                hyb.run(init_x4s, init_pre, positions)
            torch.cuda.synchronize()

            g_hyb = torch.cuda.CUDAGraph()
            with torch.cuda.stream(sc):
                for _ in range(3):
                    hyb.run(init_x4s, init_pre, positions)
                torch.cuda.synchronize()
                with torch.cuda.graph(g_hyb, stream=sc):
                    hyb.run(init_x4s, init_pre, positions)
            torch.cuda.synchronize()

            # Also capture isolated Mega-Attn-v2 (fresh workspace, L1 steady-state with has_prev_moe=True!)
            ws_iso = create_mega_attn_workspace(attn_ext, tp)
            g_attn_only = torch.cuda.CUDAGraph()
            with torch.cuda.stream(sc):
                sp = sc.cuda_stream
                for _ in range(3):
                    attn_ext.run_mega_attn_v2(
                        ws_iso, hyb.layers[1], tp, 0, False, True,
                        hyb.x4s_buf[0], hyb.pre_f[0], hyb.post_f[0], hyb.comb_f[0],
                        hyb.out_perm, hyb.tk_wt[0], None, hyb.sh_out, positions,
                        hyb.x_norm_f, hyb.x4s_buf[1],
                        hyb.post_f[1], hyb.comb_f[1], hyb.pre_f[1],
                        hyb.tk_wt[1], hyb.tk_id[1], hyb.route_idx[1], hyb.route_buf[1], None,
                        1e-20, 1e-6, 1e-20, 1.5, sp
                    )
                torch.cuda.synchronize()
                with torch.cuda.graph(g_attn_only, stream=sc):
                    attn_ext.run_mega_attn_v2(
                        ws_iso, hyb.layers[1], tp, 0, False, True,
                        hyb.x4s_buf[0], hyb.pre_f[0], hyb.post_f[0], hyb.comb_f[0],
                        hyb.out_perm, hyb.tk_wt[0], None, hyb.sh_out, positions,
                        hyb.x_norm_f, hyb.x4s_buf[1],
                        hyb.post_f[1], hyb.comb_f[1], hyb.pre_f[1],
                        hyb.tk_wt[1], hyb.tk_id[1], hyb.route_idx[1], hyb.route_buf[1], None,
                        1e-20, 1e-6, 1e-20, 1.5, sp
                    )
            torch.cuda.synchronize()

            b_med, b_p25, b_p75 = bench_graph(g_base)
            h_med, h_p25, h_p75 = bench_graph(g_hyb)
            a_med, a_p25, a_p75 = bench_graph(g_attn_only)

            d2 = h_med - b_med
            d1 = d2 / 2.0
            ratio = b_med / h_med
            print(f"\n[TP={tp} M={M} u={uniqs} (640 KV keys/row)]")
            print(
                f"  Baseline A (CUDAGraph Super-PDL)      : 2L = {b_med:7.2f} us (IQR {b_p25:.2f}-{b_p75:.2f}) | "
                f"{b_med/2:6.2f} us/L | 32L = {b_med*16/1000:.3f} ms"
            )
            print(
                f"  Hybrid B (Mega-Attn-v2 + Humming V3)  : 2L = {h_med:7.2f} us (IQR {h_p25:.2f}-{h_p75:.2f}) | "
                f"{h_med/2:6.2f} us/L | 32L = {h_med*16/1000:.3f} ms"
            )
            print(
                f"  Isolated Mega-Attn-v2 (has_prev_moe=T): 1L = {a_med:7.2f} us (IQR {a_p25:.2f}-{a_p75:.2f})"
            )
            print(
                f"  Single-GPU Delta: {d2:+.2f} us/2L ({d1:+.2f} us/L, {ratio:.3f}x, 32L delta = {d1*32/1000:+.3f} ms)"
            )

            # Profile Layer 1 (steady-state has_prev_moe=True) at M=8
            if M == 8:
                for _ in range(3):
                    hyb.run(init_x4s, init_pre, positions, profile_layer=1)
                torch.cuda.synchronize()
                flush_buf.fill_(1)
                hyb.ws["prof_ns"].zero_()
                hyb.run(init_x4s, init_pre, positions, profile_layer=1)
                torch.cuda.synchronize()
                print_attn_prof(hyb.ws["prof_ns"], f"TP={tp} M=8 L1 has_prev_moe=True")

    # Also benchmark SWA-only (128 KV keys, L0/L1) at M=8
    for tp in (4, 8):
        init_x4s, init_pre, positions, layers = base_mod.create_two_layers(
            tp, 8, 23, mega_ext, mhc_ext, router_ext
        )
        base_mod.retune_layers_for_target_u(
            tp, 8, 23, init_x4s, init_pre, positions, layers,
            mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext
        )
        for L in layers:
            L["cmp_lens"].zero_()
        base_r = base_mod.BaselineSuperPDLRunner(tp, 8, layers, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext)
        swa_layers = [dict(L, cmp_kv_cache=None, cmp_indices=None, cmp_lens=None) for L in layers]
        hyb = HybridMegaAttnMoERunner(tp, 8, swa_layers, attn_ext, mega_ext, mhc_ext, gemv_ext, moe_ext)

        sc = torch.cuda.Stream()
        g_b = torch.cuda.CUDAGraph()
        g_h = torch.cuda.CUDAGraph()
        with torch.cuda.stream(sc):
            for _ in range(3): base_r.run(init_x4s, init_pre, positions)
            torch.cuda.synchronize()
            with torch.cuda.graph(g_b, stream=sc): base_r.run(init_x4s, init_pre, positions)
            for _ in range(3): hyb.run(init_x4s, init_pre, positions)
            torch.cuda.synchronize()
            with torch.cuda.graph(g_h, stream=sc): hyb.run(init_x4s, init_pre, positions)
        torch.cuda.synchronize()
        bm, _, _ = bench_graph(g_b)
        hm, _, _ = bench_graph(g_h)
        print(
            f"\n[TP={tp} M=8 SWA-ONLY (128 KV keys, L0/L1)] Baseline A={bm:.2f} us ({bm/2:.2f} us/L) | "
            f"Hybrid B={hm:.2f} us ({hm/2:.2f} us/L) | Delta={(hm-bm)/2:+.2f} us/L ({bm/hm:.3f}x)"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--iters", type=int, default=80)
    args = parser.parse_args()

    print(f"[GPU] {torch.cuda.get_device_name(0)} (sm_{torch.cuda.get_device_capability(0)})")
    attn_ext = build_mega_attn_v2(force_rebuild=args.rebuild)
    print_elf_text_sizes(os.path.join(BUILD_DIR, "hopper_mega_attn_v2.so"))

    mega_ext   = base_mod.build_mega_v2(force_rebuild=False)
    mhc_ext    = base_mod.load_so("hopper_mhc_prod",          os.path.join(PROD_BUILD, "hopper_mhc_prod.so"))
    gemv_ext   = base_mod.load_so("hopper_mxfp8_gemv_prod",   os.path.join(PROD_BUILD, "hopper_mxfp8_gemv_prod.so"))
    mla_ext    = base_mod.load_so("hopper_sparse_mla_fused",  os.path.join(PROD_BUILD, "hopper_sparse_mla_fused.so"))
    router_ext = base_mod.load_so("hopper_fused_router_prod", os.path.join(PROD_BUILD, "hopper_fused_router_prod.so"))
    moe_ext    = base_mod.load_so("hopper_mxfp4_moe_prod",    os.path.join(PROD_BUILD, "hopper_mxfp4_moe_prod.so"))

    ok = run_exactness_suite(attn_ext, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext)
    if not ok:
        print("\n[ERROR] Exactness verification FAILED! Stopping before benchmark.")
        sys.exit(1)
    run_benchmark_suite(attn_ext, mega_ext, mhc_ext, gemv_ext, mla_ext, router_ext, moe_ext, iters=args.iters)


if __name__ == "__main__":
    main()

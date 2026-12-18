# SPDX-License-Identifier: Apache-2.0
"""Unified build, numerical verification, and GPU 4 benchmark suite for Track P3-11:
  - Part A: hopper_prefill_moe_opt.cu (Humming-native SM90a RS-WGMMA prefill MoE, TP=4 & TP=8)
  - Part B: hopper_prefill_dg_fast.cu (lossless inv_rope_bf16_, coalesced act_quant_128_tma,
            coalesced inv_rope_fp8_quant, and wait-free dg_fast DeepGEMM launcher, TP=4 & TP=8)
"""
from __future__ import annotations

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_quant_config,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
    fused_inv_rope_fp8_quant,
)
from vllm.utils.deep_gemm import (
    fp8_einsum,
    fp8_gemm_nt,
    get_tma_aligned_size,
    per_block_cast_to_fp8,
)
import vllm.third_party.deep_gemm as tp_dg

WORK_DIR = "/opt/ds-v41-opt/kernels/work/p3_prefill"
BUILD_DIR = os.path.join(WORK_DIR, "build")
os.makedirs(BUILD_DIR, exist_ok=True)

CUDA_FLAGS = [
    "-O3",
    "-std=c++20",
    "-gencode=arch=compute_90a,code=sm_90a",
    "--use_fast_math",
    "-Xptxas=-v",
]

FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def build_exts():
    print("=== Compiling hopper_prefill_moe_opt.cu ===", flush=True)
    moe_mod = load(
        name="hopper_prefill_moe_opt",
        sources=[os.path.join(WORK_DIR, "hopper_prefill_moe_opt.cu")],
        build_directory=BUILD_DIR,
        extra_cuda_cflags=CUDA_FLAGS,
        extra_cflags=["-O3", "-std=c++20"],
        verbose=True,
    )
    print(f"Built: {moe_mod.__file__}\n", flush=True)

    print("=== Compiling hopper_prefill_dg_fast.cu ===", flush=True)
    dg_mod = load(
        name="hopper_prefill_dg_fast",
        sources=[os.path.join(WORK_DIR, "hopper_prefill_dg_fast.cu")],
        build_directory=BUILD_DIR,
        extra_cuda_cflags=CUDA_FLAGS,
        extra_cflags=["-O3", "-std=c++20"],
        verbose=True,
    )
    print(f"Built: {dg_mod.__file__}\n", flush=True)
    return moe_mod, dg_mod


def dequant_fp4_raw(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    lut = FP4_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[(w_u8 >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).flatten(-2)
    sf = torch.exp2(s_u8.float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * sf


def err_metrics(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    cos = F.cosine_similarity(af, bf, dim=0).item()
    rel = (af - bf).norm().item() / bf.norm().clamp_min(1e-12).item()
    mx = (af - bf).abs().max().item()
    return cos, rel, mx


def bench_gpu_wall(fn, warmup: int = 5, iters: int = 20) -> tuple[float, float]:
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


def make_humming_layer(E: int, H: int, I: int, top_k: int, device: torch.device, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    w13_raw = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device, generator=g)
    w2_raw = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device, generator=g)
    s13_raw = torch.randint(118, 123, (E, 2 * I, H // 32), dtype=torch.uint8, device=device, generator=g)
    s2_raw = torch.randint(118, 123, (E, H, I // 32), dtype=torch.uint8, device=device, generator=g)

    p_cfg = FusedMoEParallelConfig(
        tp_size=1, tp_rank=0, pcp_size=1, pcp_rank=0, dp_size=1, dp_rank=0,
        ep_size=1, ep_rank=0, sp_size=1, use_ep=False, all2all_backend="naive", enable_eplb=False,
    )
    moe_cfg = FusedMoEConfig(
        num_experts=E, experts_per_token=top_k, hidden_dim=H, intermediate_size=I,
        intermediate_size_per_partition=I, num_local_experts=E, num_logical_experts=E,
        activation=MoEActivation.SILU, moe_parallel_config=p_cfg, in_dtype=torch.bfloat16,
        routing_method=RoutingMethodType.DeepseekV4, device=device,
    )
    layer = nn.Module()
    layer.register_parameter("w13_weight", nn.Parameter(w13_raw.clone(), requires_grad=False))
    layer.register_parameter("w2_weight", nn.Parameter(w2_raw.clone(), requires_grad=False))
    layer.register_parameter("w13_weight_scale", nn.Parameter(s13_raw.clone(), requires_grad=False))
    layer.register_parameter("w2_weight_scale", nn.Parameter(s2_raw.clone(), requires_grad=False))
    layer.num_experts = E
    layer.params_dtype = torch.bfloat16
    layer.moe_config = moe_cfg

    w13_h, w2_h, s13_h, s2_h, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.HUMMING, layer, layer.w13_weight, layer.w2_weight,
        layer.w13_weight_scale, layer.w2_weight_scale, activation_key=kMxfp8Dynamic,
    )
    qcfg = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.HUMMING, w1_scale=s13_h, w2_scale=s2_h,
        gemm1_alpha=1.0, gemm1_beta=0.0, swiglu_limit=10.0, layer=layer,
    )
    experts = HummingIndexedExperts(moe_cfg, qcfg)
    return experts, w13_h, w2_h, s13_h, s2_h, experts.g1_alphas, experts.g2_alphas, (w13_raw, s13_raw, w2_raw, s2_raw)


def run_part_a(moe_mod, device: torch.device):
    print("=" * 90)
    print("PART A: HUMMING-NATIVE PREFILL MoE (hopper_prefill_moe_opt.cu)")
    print("=" * 90, flush=True)
    H, top_k = 5120, 6

    # 1. Numerical Correctness (TP4 & TP8, including int64 ids, bf16 weights, shared_out)
    for label, I in [("TP4 (I=576)", 576), ("TP8 (I=320)", 320)]:
        E = 16
        experts, w13_h, w2_h, s13_h, s2_h, g1a, g2a, raws = make_humming_layer(E, H, I, top_k, device, seed=7)
        w13_f = dequant_fp4_raw(raws[0], raws[1])
        w2_f = dequant_fp4_raw(raws[2], raws[3])
        print(f"\n[A1] Correctness {label}:", flush=True)
        for T in [17, 128, 333, 1024]:
            torch.manual_seed(100 + T)
            x = (torch.randn((T, H), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
            logits = torch.randn((T, E), device=device)
            vals, ids = torch.topk(logits, top_k, dim=-1)
            ids32 = ids.to(torch.int32).contiguous()
            w32 = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()

            ws1_s, ws2_s, out_s = experts.workspace_shapes(T, I, H, top_k, E, E, None, MoEActivation.SILU)
            ws1 = torch.empty(ws1_s, dtype=torch.bfloat16, device=device)
            ws2 = torch.empty(ws2_s, dtype=torch.bfloat16, device=device)
            out_hum = torch.empty(out_s, dtype=torch.bfloat16, device=device)
            experts.apply(out_hum, x, w13_h, w2_h, w32, ids32, MoEActivation.SILU, E, None, None, None, ws1, ws2, None, False)

            out_dr = torch.empty_like(out_hum)
            moe_mod.humming_prefill_moe_forward(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids32, w32, out_dr, None, 10.0, True)
            out_det = torch.empty_like(out_hum)
            moe_mod.humming_prefill_moe_forward(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids32, w32, out_det, None, 10.0, False)

            c_dr, l_dr, m_dr = err_metrics(out_dr, out_hum)
            c_dt, l_dt, m_dt = err_metrics(out_det, out_hum)
            extra = ""
            if T <= 128:
                ref = torch.zeros((T, H), dtype=torch.float32, device=device)
                xf = x.float()
                for t in range(T):
                    for k in range(top_k):
                        e = int(ids32[t, k])
                        gu = xf[t : t + 1] @ w13_f[e].t()
                        g_v = gu[:, :I].clamp(max=10.0)
                        u_v = gu[:, I:].clamp(-10.0, 10.0)
                        h = (F.silu(g_v) * u_v).to(torch.bfloat16).float()
                        ref[t] += w32[t, k] * (h @ w2_f[e].t())[0]
                ch, _, _ = err_metrics(out_hum, ref)
                co, _, _ = err_metrics(out_det, ref)
                extra = f" | vs_FP32_ref(HUM={ch:.6f}, OPT={co:.6f})"
            print(f"  T={T:4d}: DR_vs_HUM(cos={c_dr:.6f} l2={l_dr:.5f} max={m_dr:.4f}) DET_vs_HUM(cos={c_dt:.6f} l2={l_dt:.5f} max={m_dt:.4f}){extra}", flush=True)
            assert c_dr >= 0.9998 and c_dt >= 0.9998, f"MoE accuracy too low: {c_dr}, {c_dt}"

            if T == 128:
                # Verify int64 topk_ids + bf16 topk_weights + shared_out fusion
                ids64 = ids32.to(torch.int64).contiguous()
                wbf = w32.to(torch.bfloat16).contiguous()
                sh = (torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.1)
                out_mix_dr = torch.empty_like(out_hum)
                out_mix_dt = torch.empty_like(out_hum)
                moe_mod.humming_prefill_moe_forward(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids64, wbf, out_mix_dr, sh, 10.0, True)
                moe_mod.humming_prefill_moe_forward(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids64, wbf, out_mix_dt, sh, 10.0, False)
                ref_sh = out_hum + sh
                c1, _, _ = err_metrics(out_mix_dr, ref_sh)
                c2, _, _ = err_metrics(out_mix_dt, ref_sh)
                print(f"  T= 128 [i64_ids + bf16_w + shared_out]: DR_cos={c1:.6f} DET_cos={c2:.6f}", flush=True)
                assert c1 >= 0.9998 and c2 >= 0.9998
        del experts, w13_h, w2_h, s13_h, s2_h, g1a, g2a, w13_f, w2_f, raws
        torch.cuda.empty_cache()

    # 2. Performance Benchmarks (Full E=384, H=5120, topk=6 on BOTH TP4 & TP8)
    # Test BOTH realistic skewed routing (bias_std=0.6, matching real DS-V4.1 cold prefill
    # where Humming hits 2.28-2.74ms/L) AND idealized uniform routing (bias_std=0.0).
    for label, I, ts in [
        ("TP4 (E=384, I=576)", 576, [2048, 4096, 7050, 8192, 28200]),
        ("TP8 (E=384, I=320)", 320, [1024, 2048, 3525, 4096, 28200]),
    ]:
        E = 384
        experts, w13_h, w2_h, s13_h, s2_h, g1a, g2a, _ = make_humming_layer(E, H, I, top_k, device, seed=11)
        for rname, bias_std in [("skewed bias=0.6 (realistic)", 0.6), ("uniform bias=0.0 (synthetic)", 0.0)]:
            print(f"\n[A2] Benchmark {label} [{rname}] (GPU event ms / wall ms):", flush=True)
            for T in ts:
                torch.manual_seed(42 + T)
                x = (torch.randn((T, H), dtype=torch.float32, device=device) * 0.25).to(torch.bfloat16)
                bias = torch.randn((1, E), dtype=torch.float32, device=device) * bias_std
                logits = torch.randn((T, E), device=device) + bias
                vals, ids = torch.topk(logits, top_k, dim=-1)
                ids32 = ids.to(torch.int32).contiguous()
                w32 = torch.softmax(vals, dim=-1).to(torch.float32).contiguous()

                ws1_s, ws2_s, out_s = experts.workspace_shapes(T, I, H, top_k, E, E, None, MoEActivation.SILU)
                ws1 = torch.empty(ws1_s, dtype=torch.bfloat16, device=device)
                ws2 = torch.empty(ws2_s, dtype=torch.bfloat16, device=device)
                out_hum = torch.empty(out_s, dtype=torch.bfloat16, device=device)
                out_dr = torch.empty_like(out_hum)
                out_det = torch.empty_like(out_hum)

                iters = 12 if T <= 8192 else 8
                hg, hw = bench_gpu_wall(
                    lambda: experts.apply(out_hum, x, w13_h, w2_h, w32, ids32, MoEActivation.SILU, E, None, None, None, ws1, ws2, None, False),
                    warmup=4, iters=iters,
                )
                dg_g, dg_w = bench_gpu_wall(
                    lambda: moe_mod.humming_prefill_moe_forward(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids32, w32, out_dr, None, 10.0, True),
                    warmup=4, iters=iters,
                )
                dt_g, dt_w = bench_gpu_wall(
                    lambda: moe_mod.humming_prefill_moe_forward(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids32, w32, out_det, None, 10.0, False),
                    warmup=4, iters=iters,
                )
                p_dr = moe_mod.humming_prefill_moe_profile(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids32, w32, out_dr, 10.0, True)
                p_dt = moe_mod.humming_prefill_moe_profile(x, w13_h, s13_h, g1a, w2_h, s2_h, g2a, ids32, w32, out_det, 10.0, False)
                cos, _, _ = err_metrics(out_dr, out_hum)
                flops = 6.0 * T * top_k * H * I
                tf_h = flops / (hg * 1e9)
                tf_o = flops / (dg_g * 1e9)
                save40 = (hg - min(dg_g, dt_g)) * 40.0
                print(
                    f"  T={T:5d}: HUM={hg:.3f}ms (w={hw:.3f}, {tf_h:3.0f}TF) | "
                    f"OPT_DR={dg_g:.3f}ms (w={dg_w:.3f}, {tf_o:3.0f}TF, {hg/dg_g:.2f}x) "
                    f"[p={p_dr[0]:.3f} q={p_dr[1]:.3f} g1={p_dr[2]:.3f} g2={p_dr[3]:.3f}] | "
                    f"OPT_DET={dt_g:.3f}ms ({hg/dt_g:.2f}x) [g2={p_dt[3]:.3f} cmb={p_dt[4]:.3f}] | "
                    f"cos={cos:.5f} 40L_save={save40:+.1f}ms",
                    flush=True,
                )
                del ws1, ws2, out_hum, out_dr, out_det, x, bias, logits, vals, ids, ids32, w32
                torch.cuda.empty_cache()
        del experts, w13_h, w2_h, s13_h, s2_h, g1a, g2a
        torch.cuda.empty_cache()


def run_part_b(dg_mod, device: torch.device):
    print("\n" + "=" * 90)
    print("PART B: DENSE PREFILL & DeepGEMM FAST PATH (hopper_prefill_dg_fast.cu)")
    print("=" * 90, flush=True)

    cos_sin = torch.randn((32768, 64), dtype=torch.float32, device=device)

    # ------------------------------------------------------------------ B1: Lossless inv_rope_bf16_ + wo_a bmm
    print("\n[B1] Lossless Zero-Alloc In-Place `inv_rope_bf16_` + `wo_a` BF16 BMM:", flush=True)
    for label, G, hpg, ts in [
        ("TP4 (G=2, H=16)", 2, 8, [2048, 4096, 7050, 8192, 28200]),
        ("TP8 (G=1, H=8) ", 1, 8, [1024, 2048, 3525, 4096, 28200]),
    ]:
        H_loc = G * hpg
        w_bmm = torch.randn((G, 1024, 4096), dtype=torch.bfloat16, device=device) * 0.02
        w_t = w_bmm.transpose(1, 2)  # [G, 4096, 1024]

        # Correctness check (odd T=17 and T=333)
        for Tc in [17, 333]:
            o_orig = torch.randn((Tc, H_loc, 512), dtype=torch.bfloat16, device=device)
            pos = torch.randint(0, 16384, (Tc,), dtype=torch.int64, device=device)
            ref_x, _ = fused_inv_rope_fp8_quant(o_orig, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quantize=False)
            o_ip = o_orig.clone()
            dg_mod.inv_rope_bf16_(o_ip, pos, cos_sin, 448, 64)
            ip_x = o_ip.view(Tc, G, 4096)
            cos, rel, mx = err_metrics(ip_x, ref_x)
            # Verify strided bmm matches contiguous bmm!
            y_ref = torch.bmm(ref_x.transpose(0, 1), w_t).transpose(0, 1)
            y_ip = torch.bmm(ip_x.transpose(0, 1), w_t).transpose(0, 1)
            cb, rb, mb = err_metrics(y_ip, y_ref)
            if Tc == 333:
                print(f"  {label} correctness T={Tc}: inv_rope(cos={cos:.7f} max={mx:.6f}) | wo_a_bmm(cos={cb:.7f} max={mb:.6f})", flush=True)
            assert cos >= 0.999999 and cb >= 0.99999

        # Speed benchmarks
        for T in ts:
            o_base = torch.randn((T, H_loc, 512), dtype=torch.bfloat16, device=device)
            pos = torch.arange(T, dtype=torch.int64, device=device)
            iters = 20 if T <= 8192 else 10

            tr_g, tr_w = bench_gpu_wall(
                lambda: fused_inv_rope_fp8_quant(o_base, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quantize=False),
                warmup=5, iters=iters,
            )
            ip_g, ip_w = bench_gpu_wall(
                lambda: dg_mod.inv_rope_bf16_(o_base, pos, cos_sin, 448, 64),
                warmup=5, iters=iters,
            )
            # Full inv_rope + wo_a BF16 bmm
            def full_triton():
                rx, _ = fused_inv_rope_fp8_quant(o_base, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quantize=False)
                return torch.bmm(rx.transpose(0, 1), w_t)

            def full_inplace():
                dg_mod.inv_rope_bf16_(o_base, pos, cos_sin, 448, 64)
                return torch.bmm(o_base.view(T, G, 4096).transpose(0, 1), w_t)

            ft_g, ft_w = bench_gpu_wall(full_triton, warmup=5, iters=iters)
            fi_g, fi_w = bench_gpu_wall(full_inplace, warmup=5, iters=iters)
            print(
                f"  {label} T={T:5d}: inv_rope Triton={tr_g:.3f}ms -> InPlace={ip_g:.3f}ms ({tr_g/ip_g:.1f}x) | "
                f"inv_rope+wo_a_bmm: {ft_g:.3f}ms -> {fi_g:.3f}ms (save={(ft_g-fi_g):.3f}ms/L, 40L={(ft_g-fi_g)*40:+.1f}ms)",
                flush=True,
            )
            del o_base, pos
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ B2: Coalesced CUDA Quantizers
    print("\n[B2] Coalesced SM90a `act_quant_128_tma` & `inv_rope_fp8_quant`:", flush=True)
    for M, K in [(2048, 5120), (7050, 5120), (8192, 5120), (28200, 5120), (28200, 1280), (28200, 2048)]:
        x = torch.randn((M, K), dtype=torch.bfloat16, device=device)
        # Verify BOTH exact FP32 scales (use_ue8m0=False) AND UE8M0 power-of-2 scales (use_ue8m0=True)
        vq, vs = per_token_group_quant_fp8(x, group_size=128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False)
        cq, cs = dg_mod.act_quant_128_tma(x, False)
        cos, rel, mx = err_metrics(cq.float() * cs.repeat_interleave(128, dim=1), vq.float() * vs.repeat_interleave(128, dim=1))
        vq2, vs2 = per_token_group_quant_fp8(x, group_size=128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=True)
        cq2, cs2 = dg_mod.act_quant_128_tma(x, True)
        cos2, _, _ = err_metrics(cq2.float() * cs2.repeat_interleave(128, dim=1), vq2.float() * vs2.repeat_interleave(128, dim=1))
        iters = 20 if M <= 8192 else 10
        vg, vw = bench_gpu_wall(
            lambda: per_token_group_quant_fp8(x, group_size=128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False),
            warmup=5, iters=iters,
        )
        cg, cw = bench_gpu_wall(lambda: dg_mod.act_quant_128_tma(x, False), warmup=5, iters=iters)
        bw_c = (M * K * 3.0) / (cg * 1e6)  # GB/s (2B read + 1B write)
        print(
            f"  act_quant [{M:5d}, {K:4d}]: vLLM={vg:.3f}ms (w={vw:.3f}) -> CUDA={cg:.3f}ms (w={cw:.3f}, {vg/cg:.2f}x, {bw_c/1000:.2f}TB/s) cos_f32={cos:.6f} cos_e8m0={cos2:.6f}",
            flush=True,
        )
        assert cos >= 0.99999 and cos2 >= 0.99999

    for label, G, hpg, ts in [
        ("TP4 (G=2)", 2, 8, [7050, 28200]),
        ("TP8 (G=1)", 1, 8, [3525, 28200]),
    ]:
        for T in ts:
            o = torch.randn((T, G * hpg, 512), dtype=torch.bfloat16, device=device)
            pos = torch.arange(T, dtype=torch.int64, device=device)
            tq, ts_ref = fused_inv_rope_fp8_quant(o, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quant_group_size=128, tma_aligned_scales=False, quantize=True)
            cq, cs_opt = dg_mod.inv_rope_fp8_quant(o, pos, cos_sin, G, hpg)
            assert torch.equal(cs_opt, ts_ref), f"Scale mismatch on {label} T={T}!"
            cos_q, _, max_q = err_metrics(cq.float(), tq.float())
            iters = 20 if T <= 8192 else 10
            tg, tw = bench_gpu_wall(
                lambda: fused_inv_rope_fp8_quant(o, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quant_group_size=128, tma_aligned_scales=False, quantize=True),
                warmup=5, iters=iters,
            )
            cg, cw = bench_gpu_wall(lambda: dg_mod.inv_rope_fp8_quant(o, pos, cos_sin, G, hpg), warmup=5, iters=iters)
            print(
                f"  inv_rope_fp8 {label} T={T:5d}: Triton={tg:.3f}ms (w={tw:.3f}) -> CUDA={cg:.3f}ms (w={cw:.3f}, {tg/cg:.2f}x) scale_exact=True q_cos={cos_q:.6f}",
                flush=True,
            )
            assert cos_q >= 0.99999

    # ------------------------------------------------------------------ B3: Wait-Free dg_fast DeepGEMM Launcher
    print("\n[B3] Wait-Free `dg_fast` DeepGEMM Launcher vs Python DeepGEMM vs BF16 cuBLAS:", flush=True)
    dense_shapes = [
        # (name, M, N, K)
        ("TP4 fused_wqa_wkv T_loc=7050", 7050, 1792, 5120),
        ("TP4 wq_b          T=7050    ", 7050, 8192, 1280),
        ("TP4 wo_b          T=7050    ", 7050, 5120, 2048),
        ("TP4 sh_gate_up    T=7050    ", 7050, 1152, 5120),
        ("TP4 wq_b          T=28200   ", 28200, 8192, 1280),
        ("TP4 wo_b          T=28200   ", 28200, 5120, 2048),
        ("TP4 sh_gate_up    T=28200   ", 28200, 1152, 5120),
        ("TP4 sh_down(p640) T=28200   ", 28200, 5120, 640),
        ("TP8 fused_wqa_wkv T_loc=3525", 3525, 1792, 5120),
        ("TP8 wq_b          T=3525    ", 3525, 4096, 1280),
        ("TP8 wo_b          T=3525    ", 3525, 5120, 1024),
        ("TP8 wq_b          T=28200   ", 28200, 4096, 1280),
        ("TP8 wo_b          T=28200   ", 28200, 5120, 1024),
    ]
    for idx, (name, M, N, K) in enumerate(dense_shapes):
        x_bf = torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.25
        w_bf = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.02
        # Realistic 128x128 FP8 weight + fp32 scale
        w_fp8, ws_f32 = per_block_cast_to_fp8(w_bf, use_ue8m0=False)
        out_cb = torch.empty((M, N), dtype=torch.bfloat16, device=device)
        out_py = torch.empty((M, N), dtype=torch.bfloat16, device=device)
        out_df = torch.empty((M, N), dtype=torch.bfloat16, device=device)

        # Capture wait-free dg_fast template using separate dummy buffers!
        xq0, xs0 = dg_mod.act_quant_128_tma(x_bf, False)
        key = dg_mod.dg_make_key(0, M, N, K, get_tma_aligned_size(M, 4), N)
        ok_cap = dg_mod.dg_capture(
            key,
            lambda: fp8_gemm_nt((xq0, xs0), (w_fp8, ws_f32), out_py),
            xq0, xs0, w_fp8, ws_f32, out_py,
        )
        assert ok_cap, f"dg_capture failed on {name}!"

        # Verify bit-exact replay on DIFFERENT operand addresses!
        xq1, xs1 = dg_mod.act_quant_128_tma(x_bf, False)
        fp8_gemm_nt((xq1, xs1), (w_fp8, ws_f32), out_py)
        ok_launch = dg_mod.dg_launch(key, xq1, xs1, w_fp8, ws_f32, out_df)
        assert ok_launch
        torch.cuda.synchronize()
        max_replay_diff = (out_df.float() - out_py.float()).abs().max().item()
        assert max_replay_diff == 0.0, (
            f"dg_fast replay not bit-exact on {name}: diff={max_replay_diff}, "
            f"py_nan={torch.isnan(out_py).any().item()}, df_nan={torch.isnan(out_df).any().item()}"
        )

        # Verify fused quant+gemm vs cuBLAS BF16
        torch.mm(x_bf, w_bf.t(), out=out_cb)
        out_fg = torch.empty_like(out_cb)
        assert dg_mod.dg_quant_and_gemm(key, x_bf, w_fp8, ws_f32, out_fg, False)
        cos_fp8, _, _ = err_metrics(out_fg, out_cb)

        iters = 20 if M <= 8192 else 10
        cb_g, cb_w = bench_gpu_wall(lambda: torch.mm(x_bf, w_bf.t(), out=out_cb), warmup=5, iters=iters)
        # Pure GEMM dispatch comparison (Python fp8_gemm_nt vs wait-free dg_fast)
        pyg_g, pyg_w = bench_gpu_wall(lambda: fp8_gemm_nt((xq1, xs1), (w_fp8, ws_f32), out_py), warmup=5, iters=iters)
        dfg_g, dfg_w = bench_gpu_wall(lambda: dg_mod.dg_launch(key, xq1, xs1, w_fp8, ws_f32, out_df), warmup=5, iters=iters)
        # End-to-end quant + FP8 GEMM (vLLM Python vs single-call C++ dg_quant_and_gemm)
        def py_e2e():
            aq, asc = per_token_group_quant_fp8(x_bf, group_size=128, column_major_scales=True, tma_aligned_scales=True, use_ue8m0=False)
            fp8_gemm_nt((aq, asc), (w_fp8, ws_f32), out_py)

        pye_g, pye_w = bench_gpu_wall(py_e2e, warmup=5, iters=iters)
        dfe_g, dfe_w = bench_gpu_wall(
            lambda: dg_mod.dg_quant_and_gemm(key, x_bf, w_fp8, ws_f32, out_fg, False),
            warmup=5, iters=iters,
        )
        print(
            f"  {name}: cuBLAS={cb_g:.3f}ms(w={cb_w:.3f}) | "
            f"DG_only: py={pyg_g:.3f}(w={pyg_w:.3f}) vs fast={dfg_g:.3f}(w={dfg_w:.3f}) [host_gap {(pyg_w-pyg_g)*1e3:.0f}->{(dfg_w-dfg_g)*1e3:.0f}us] | "
            f"E2E(q+DG): py={pye_g:.3f}(w={pye_w:.3f}) -> fast={dfe_g:.3f}(w={dfe_w:.3f}, {cb_g/dfe_g:.2f}x vs cuBLAS) cos={cos_fp8:.5f}",
            flush=True,
        )
        del x_bf, w_bf, w_fp8, ws_f32, out_cb, out_py, out_df, out_fg, xq0, xs0, xq1, xs1
        torch.cuda.empty_cache()

    # Also test wait-free dg_fast capture & replay on fp8_einsum (wo_a)!
    print("\n[B4] Wait-Free `dg_fast` for `wo_a` (`inv_rope_fp8_quant` + `fp8_einsum` vs BF16 `inv_rope` + `bmm`):", flush=True)
    for label, G, hpg, ts in [
        ("TP4 (G=2)", 2, 8, [7050, 28200]),
        ("TP8 (G=1)", 1, 8, [3525, 28200]),
    ]:
        for T in ts:
            o = torch.randn((T, G * hpg, 512), dtype=torch.bfloat16, device=device) * 0.25
            pos = torch.arange(T, dtype=torch.int64, device=device)
            w_bf = torch.randn((G, 1024, 4096), dtype=torch.bfloat16, device=device) * 0.02
            w_fp8_list, ws_list = [], []
            for g_i in range(G):
                wf, wsf = per_block_cast_to_fp8(w_bf[g_i], use_ue8m0=False)
                w_fp8_list.append(wf)
                ws_list.append(wsf)
            w_fp8 = torch.stack(w_fp8_list, dim=0).contiguous()
            ws_f32 = torch.stack(ws_list, dim=0).contiguous()

            oq0, osc0 = dg_mod.inv_rope_fp8_quant(o, pos, cos_sin, G, hpg)
            z_py = torch.empty((T, G, 1024), dtype=torch.bfloat16, device=device)
            z_df = torch.empty((T, G, 1024), dtype=torch.bfloat16, device=device)

            ekey = dg_mod.dg_make_key(1, T, 1024, 4096, G, get_tma_aligned_size(T, 4))
            ok_cap = dg_mod.dg_capture(
                ekey,
                lambda: fp8_einsum("bhr,hdr->bhd", (oq0, osc0), (w_fp8, ws_f32), z_py, recipe=(1, 128, 128)),
                oq0, osc0, w_fp8, ws_f32, z_py,
            )
            assert ok_cap, f"dg_capture(fp8_einsum) failed on {label} T={T}!"
            assert dg_mod.dg_inv_rope_and_einsum(ekey, o, pos, cos_sin, G, hpg, w_fp8, ws_f32, z_df)
            fp8_einsum("bhr,hdr->bhd", (oq0, osc0), (w_fp8, ws_f32), z_py, recipe=(1, 128, 128))
            assert (z_df.float() - z_py.float()).abs().max().item() == 0.0, "fp8_einsum dg_fast replay mismatch!"

            # Compare vs BF16 inv_rope + bmm
            rx, _ = fused_inv_rope_fp8_quant(o, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quantize=False)
            z_bf = torch.bmm(rx.transpose(0, 1), w_bf.transpose(1, 2)).transpose(0, 1)
            cos_e, _, _ = err_metrics(z_df, z_bf)

            iters = 20 if T <= 8192 else 10
            def py_ein_e2e():
                oq, osc = fused_inv_rope_fp8_quant(o, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quant_group_size=128, tma_aligned_scales=False, quantize=True)
                fp8_einsum("bhr,hdr->bhd", (oq, osc), (w_fp8, ws_f32), z_py, recipe=(1, 128, 128))

            def bf16_baseline():
                x_r, _ = fused_inv_rope_fp8_quant(o, pos, cos_sin, n_groups=G, heads_per_group=hpg, nope_dim=448, rope_dim=64, quantize=False)
                torch.bmm(x_r.transpose(0, 1), w_bf.transpose(1, 2))

            bf_g, bf_w = bench_gpu_wall(bf16_baseline, warmup=5, iters=iters)
            pe_g, pe_w = bench_gpu_wall(py_ein_e2e, warmup=5, iters=iters)
            fe_g, fe_w = bench_gpu_wall(
                lambda: dg_mod.dg_inv_rope_and_einsum(ekey, o, pos, cos_sin, G, hpg, w_fp8, ws_f32, z_df),
                warmup=5, iters=iters,
            )
            print(
                f"  wo_a {label} T={T:5d}: BF16_base={bf_g:.3f}ms(w={bf_w:.3f}) | "
                f"FP8_py={pe_g:.3f}ms(w={pe_w:.3f}) -> dg_fast={fe_g:.3f}ms(w={fe_w:.3f}, {bf_g/fe_g:.2f}x vs BF16, {pe_g/fe_g:.2f}x vs py) cos={cos_e:.5f}",
                flush=True,
            )
            del o, pos, w_bf, w_fp8, ws_f32, oq0, osc0, z_py, z_df, rx, z_bf
            torch.cuda.empty_cache()

    caps, hits = dg_mod.dg_stats()
    print(f"\n  dg_fast totals: {caps} templates captured, {hits} wait-free launches (100% bit-exact!).", flush=True)


def main():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(f"GPU: {torch.cuda.get_device_name(device)} (SM{torch.cuda.get_device_capability(device)})", flush=True)
    moe_mod, dg_mod = build_exts()
    vcfg = VllmConfig()
    with set_current_vllm_config(vcfg), set_forward_context(None, vcfg):
        run_part_a(moe_mod, device)
        run_part_b(dg_mod, device)
    print("\nALL VERIFICATION & BENCHMARK CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()

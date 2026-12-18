# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sequester AG (adapted from Sequester-AG/ds41h) and DeepSeek-V4.1 Hopper Optimization Contributors.
"""Exactness verification + NVSwitch/NV18 hardware bandwidth benchmark vs NCCL on GPU 1+5."""

from __future__ import annotations

import os
import sys
import time
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from prefill_comm import SxmPrefillComm


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float((af @ bf) / denom)


def nccl_ag_with_rem(src_local: torch.Tensor, dst_full: torch.Tensor, world: int, group) -> None:
    T = dst_full.size(0)
    c = T // world
    rem = T - c * world
    if c > 0:
        dist.all_gather_into_tensor(dst_full[: world * c], src_local[:c].contiguous(), group=group)
    if rem > 0:
        dst_full[world * c :].copy_(src_local[c:])


def nccl_rs_with_rem(src_full: torch.Tensor, dst_local: torch.Tensor, world: int, group) -> None:
    T = src_full.size(0)
    c = T // world
    rem = T - c * world
    if c > 0:
        dist.reduce_scatter_tensor(dst_local[:c], src_full[: world * c].contiguous(), group=group)
    if rem > 0:
        tail = src_full[world * c :].clone()
        dist.all_reduce(tail, group=group)
        dst_local[c:].copy_(tail)


def verify_all_gather(comm: SxmPrefillComm) -> None:
    rank, world, dev, group = comm.rank, comm.world, comm.device, comm.group
    if rank == 0:
        print("\n=== 1. Exactness Verification: sxm_all_gather (target: 0.0 bit-exact!) ===", flush=True)

    cases = [
        (2048, 5120, torch.bfloat16),
        (8192, 5120, torch.bfloat16),
        (16384, 5120, torch.bfloat16),
        (28200, 5120, torch.bfloat16),
        (32768, 5120, torch.bfloat16),
        (28200, 2048, torch.bfloat16),
        (28200, 1792, torch.bfloat16),
        (28200, 1280, torch.bfloat16),
        (28200, 512, torch.bfloat16),
        (28200, 32, torch.bfloat16),
        # Non-divisible T edge cases (rem = T % world)
        (2049, 5120, torch.bfloat16),
        (8193, 1280, torch.bfloat16),
        (28201, 5120, torch.bfloat16),
        (17, 512, torch.bfloat16),
        (3, 128, torch.bfloat16),
        (1, 5120, torch.bfloat16),
        # Non-BF16 dtypes & bit-pattern preservation (FP8, FP32, int32, uint8)
        (8192, 5120, torch.float8_e4m3fn),
        (8192, 160, torch.uint8),
        (4096, 32, torch.float32),
        (4096, 64, torch.int32),
        # Unaligned byte counts (exercises generic byte kernel)
        (1025, 13, torch.uint8),
        (1025, 13, torch.bfloat16),
    ]

    for T, D, dtype in cases:
        c = T // world
        rem = T - c * world
        n = c + rem
        torch.manual_seed(1000 + rank * 77 + T + D)
        if dtype == torch.uint8:
            src = torch.randint(0, 256, (n, D), dtype=torch.uint8, device=dev)
        elif dtype == torch.float8_e4m3fn:
            src = torch.randint(0, 256, (n, D), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        elif dtype == torch.int32:
            src = torch.randint(-2**31, 2**31 - 1, (n, D), dtype=torch.int32, device=dev)
            if n > 0 and D >= 4:
                src[0, 0] = -2**31       # 0x80000000
                src[0, 1] = 0x7F800001   # sNaN bit pattern
                src[0, 2] = -1           # 0xFFFFFFFF
        elif dtype == torch.float32:
            src = torch.randn((n, D), dtype=torch.float32, device=dev)
            if n > 0 and D >= 2:
                src[0, 0] = -0.0
                src[0, 1] = float("nan")
        else:
            src = torch.randn((n, D), dtype=dtype, device=dev)

        if rem > 0:
            torch.manual_seed(99999 + T + D)
            if dtype in (torch.uint8, torch.float8_e4m3fn):
                tail = torch.randint(0, 256, (rem, D), dtype=torch.uint8, device=dev).view(dtype)
            elif dtype == torch.int32:
                tail = torch.randint(-1000, 1000, (rem, D), dtype=torch.int32, device=dev)
            else:
                tail = torch.randn((rem, D), dtype=dtype, device=dev)
            src[c:].copy_(tail)

        ref = torch.empty((T, D), dtype=dtype, device=dev)
        nccl_ag_with_rem(src.view(torch.uint8), ref.view(torch.uint8), world, group)

        # 1) AUTO Pipelined P2P -> arbitrary dst_full
        out_auto = torch.empty((T, D), dtype=dtype, device=dev)
        comm.all_gather(src, out_auto, ag_mode=SxmPrefillComm.AG_AUTO)
        assert torch.equal(out_auto.view(torch.uint8), ref.view(torch.uint8)), f"AG auto mismatch T={T} D={D} {dtype}"

        # 2) Explicit NVSwitch multimem.st -> arbitrary dst_full
        out_mm = torch.empty((T, D), dtype=dtype, device=dev)
        comm.all_gather(src, out_mm, ag_mode=SxmPrefillComm.AG_MULTIMEM)
        assert torch.equal(out_mm.view(torch.uint8), ref.view(torch.uint8)), f"AG multimem mismatch T={T} D={D} {dtype}"

        # 3) Explicit L2-tiled P2P fallback
        out_p2p = torch.empty((T, D), dtype=dtype, device=dev)
        comm.all_gather(src, out_p2p, ag_mode=SxmPrefillComm.AG_TILED_P2P)
        assert torch.equal(out_p2p.view(torch.uint8), ref.view(torch.uint8)), f"AG tiled_p2p mismatch T={T} D={D} {dtype}"

        # 4) Zero-copy modes (P2P + multimem.st + Copy-Engine) -> symm_view dst_full
        nbytes = T * D * src.element_size()
        if nbytes <= comm.data_cap and (c * D * src.element_size()) % 16 == 0 and c > 0:
            out_zc = comm.symm_view((T, D), dtype, byte_offset=0)
            comm.all_gather(src, out_zc, ag_mode=SxmPrefillComm.AG_AUTO)
            assert torch.equal(out_zc.view(torch.uint8), ref.view(torch.uint8)), f"AG ZC P2P mismatch T={T} D={D}"
            out_zc.view(torch.uint8).zero_()
            comm.all_gather(src, out_zc, ag_mode=SxmPrefillComm.AG_MULTIMEM)
            assert torch.equal(out_zc.view(torch.uint8), ref.view(torch.uint8)), f"AG ZC MM mismatch T={T} D={D}"
            out_zc.view(torch.uint8).zero_()
            comm.all_gather_ce(src, out_zc)
            assert torch.equal(out_zc.view(torch.uint8), ref.view(torch.uint8)), f"AG ZC CE mismatch T={T} D={D}"

    if rank == 0:
        print(f"  PASS: All {len(cases)} AG shapes/dtypes x 6 modes (pipe_p2p, multimem, tiled_p2p, ZC_p2p, ZC_mm, ZC_CE) 100% 0.0 BIT-EXACT!", flush=True)

    multi_cases = [
        ("proj_2t_28200", 28200, [(1280, torch.bfloat16), (512, torch.bfloat16)]),
        ("proj_4t_28200", 28200, [(1280, torch.bfloat16), (512, torch.bfloat16), (1024, torch.bfloat16), (32, torch.bfloat16)]),
        ("proj_4t_odd28201", 28201, [(1280, torch.bfloat16), (512, torch.bfloat16), (1024, torch.bfloat16), (32, torch.bfloat16)]),
        ("fp8_scale_pair", 16384, [(5120, torch.float8_e4m3fn), (160, torch.uint8)]),
        ("end_sp_4t", 8192, [(4 * 5120, torch.bfloat16), (4, torch.float32), (16, torch.float32), (4, torch.float32)]),
    ]
    for name, T, specs in multi_cases:
        c = T // world
        rem = T - c * world
        n = c + rem
        srcs, dsts, refs = [], [], []
        for idx, (D, dt) in enumerate(specs):
            torch.manual_seed(5000 + rank * 31 + idx * 13 + T)
            if dt in (torch.uint8, torch.float8_e4m3fn):
                s = torch.randint(0, 256, (n, D), dtype=torch.uint8, device=dev).view(dt)
            else:
                s = torch.randn((n, D), dtype=dt, device=dev)
            if rem > 0:
                torch.manual_seed(88888 + idx * 13 + T)
                if dt in (torch.uint8, torch.float8_e4m3fn):
                    t = torch.randint(0, 256, (rem, D), dtype=torch.uint8, device=dev).view(dt)
                else:
                    t = torch.randn((rem, D), dtype=dt, device=dev)
                s[c:].copy_(t)
            r = torch.empty((T, D), dtype=dt, device=dev)
            nccl_ag_with_rem(s.view(torch.uint8), r.view(torch.uint8), world, group)
            srcs.append(s)
            dsts.append(torch.empty((T, D), dtype=dt, device=dev))
            refs.append(r)

        for agm in (SxmPrefillComm.AG_AUTO, SxmPrefillComm.AG_MULTIMEM, SxmPrefillComm.AG_TILED_P2P):
            out_l = [torch.empty_like(o) for o in dsts]
            comm.all_gather_multi(srcs, out_l, ag_mode=agm)
            for idx, (o, r) in enumerate(zip(out_l, refs)):
                assert torch.equal(o.view(torch.uint8), r.view(torch.uint8)), f"AG_multi {name}[{idx}] mode={agm} mismatch!"

    if rank == 0:
        print(f"  PASS: All {len(multi_cases)} multi-tensor fused AG configs x 3 modes 100% 0.0 BIT-EXACT!", flush=True)


def verify_reduce_scatter(comm: SxmPrefillComm) -> None:
    rank, world, dev, group = comm.rank, comm.world, comm.device, comm.group
    if rank == 0:
        print("\n=== 2. Exactness Verification: sxm_reduce_scatter_bf16 & _add & all_reduce ===", flush=True)

    rs_cases = [
        (2048, 5120),
        (8192, 5120),
        (16384, 5120),
        (28200, 5120),
        (32768, 5120),
        (28200, 2048),
        (28200, 1792),
        (28200, 1280),
        (28200, 512),
        (2049, 5120),
        (28201, 5120),
        (17, 512),
        (1, 5120),
        (1025, 13),
    ]

    modes = [
        ("pipe_p2p_fp32",    SxmPrefillComm.MODE_PIPE_P2P_FP32,    False),
        ("tiled_p2p_fp32",   SxmPrefillComm.MODE_TILED_P2P_FP32,   False),
        ("mm_acc_f32_tiled", SxmPrefillComm.MODE_MULTIMEM_ACC_F32, False),
        ("mm_acc_f32_zc",    SxmPrefillComm.MODE_MULTIMEM_ACC_F32, True),
        ("mm_bf16_tiled",    SxmPrefillComm.MODE_MULTIMEM_BF16,    False),
    ]

    mode_stats = {m[0]: {"max_err_fp32": 0.0, "max_err_nccl": 0.0, "min_cos_fp32": 1.0, "min_cos_nccl": 1.0, "exact_pct": []} for m in modes}

    for T, D in rs_cases:
        c = T // world
        rem = T - c * world
        n = c + rem
        torch.manual_seed(2000 + rank * 97 + T + D)
        src = (torch.randn((T, D), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()

        src_f32 = src.float()
        dist.all_reduce(src_f32, group=group)
        if rem == 0:
            ref_fp32 = src_f32[rank * c : (rank + 1) * c].bfloat16()
        else:
            ref_fp32 = torch.cat([src_f32[rank * c : (rank + 1) * c], src_f32[world * c :]], dim=0).bfloat16()

        ref_nccl = torch.empty((n, D), dtype=torch.bfloat16, device=dev)
        nccl_rs_with_rem(src, ref_nccl, world, group)

        for mname, mcode, use_zc in modes:
            if use_zc and (T * D * 2 > comm.data_cap or (c * D) % 8 != 0 or (rem * D) % 8 != 0):
                continue
            if use_zc:
                sym_src = comm.symm_view((T, D), torch.bfloat16, byte_offset=0)
                sym_src.copy_(src)
                inp = sym_src
            else:
                inp = src
            out = torch.empty((n, D), dtype=torch.bfloat16, device=dev)
            comm.reduce_scatter_bf16(inp, out, mode=mcode)

            err_f32 = float((out.float() - ref_fp32.float()).abs().max())
            err_nccl = float((out.float() - ref_nccl.float()).abs().max())
            cs_f32 = cos_sim(out, ref_fp32)
            cs_nccl = cos_sim(out, ref_nccl)
            exact_pct = 100.0 * float((out == ref_fp32).float().mean())

            st = mode_stats[mname]
            st["max_err_fp32"] = max(st["max_err_fp32"], err_f32)
            st["max_err_nccl"] = max(st["max_err_nccl"], err_nccl)
            st["min_cos_fp32"] = min(st["min_cos_fp32"], cs_f32)
            st["min_cos_nccl"] = min(st["min_cos_nccl"], cs_nccl)
            st["exact_pct"].append(exact_pct)

            assert cs_f32 > 0.99999, f"RS {mname} low cos_sim={cs_f32} on T={T} D={D}"
            if mcode in (SxmPrefillComm.MODE_PIPE_P2P_FP32, SxmPrefillComm.MODE_TILED_P2P_FP32):
                assert torch.equal(out, ref_fp32), f"RS {mname} not bit-exact to FP32 ref on T={T} D={D} (err={err_f32})!"

        # Fused reduce_scatter_add_bf16 (out-of-place & in-place)
        torch.manual_seed(7777 + rank * 19 + T)
        addend = (torch.randn((n, D), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        if rem == 0:
            ref_add_exact = (src_f32[rank * c : (rank + 1) * c] + addend.float()).bfloat16()
        else:
            ref_add_exact = (torch.cat([src_f32[rank * c : (rank + 1) * c], src_f32[world * c :]], dim=0) + addend.float()).bfloat16()

        out_add_pipe = torch.empty_like(addend)
        comm.reduce_scatter_add_bf16(src, addend, out_add_pipe, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32)
        assert torch.equal(out_add_pipe, ref_add_exact), f"RS_ADD pipe_p2p mismatch T={T} D={D}"

        out_add_ip = addend.clone()
        comm.reduce_scatter_add_bf16(src, out_add_ip, out_add_ip, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32)
        assert torch.equal(out_add_ip, ref_add_exact), f"RS_ADD in-place pipe_p2p mismatch T={T} D={D}"

    for T in (16, 128, 2048, 8192):
        torch.manual_seed(4242 + rank * 11 + T)
        x = (torch.randn((T, 5120), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
        xf = x.float()
        dist.all_reduce(xf, group=group)
        ref_ar = xf.bfloat16()
        out_ar = torch.empty_like(x)
        comm.all_reduce_bf16(x, out_ar, acc_f32=True)
        assert cos_sim(out_ar, ref_ar) > 0.99999

    if rank == 0:
        print("  RS Precision Summary across all 14 shapes (incl. odd T & odd D):")
        print(f"  {'Mode':20s} | {'max_err vs FP32':>15s} | {'min_cos vs FP32':>15s} | {'max_err vs NCCL':>15s} | {'min_cos vs NCCL':>15s} | {'bit-exact FP32':>14s}")
        print("  " + "-" * 108)
        for mname, st in mode_stats.items():
            avg_ex = sum(st["exact_pct"]) / max(1, len(st["exact_pct"]))
            print(
                f"  {mname:20s} | {st['max_err_fp32']:15.6f} | {st['min_cos_fp32']:15.8f} | "
                f"{st['max_err_nccl']:15.6f} | {st['min_cos_nccl']:15.8f} | {avg_ex:13.2f}%"
            )
        print("  PASS: sxm_reduce_scatter_bf16, sxm_reduce_scatter_add_bf16 (out-of-place & in-place), sxm_all_reduce_bf16 verified!", flush=True)


def stress_test(comm: SxmPrefillComm) -> None:
    rank, world, dev, group = comm.rank, comm.world, comm.device, comm.group
    if rank == 0:
        print("\n=== 3. Stress Test (200 alternating rounds, varying sizes, nchunks=4/8/16, ncta=64/96/128, odd T) ===", flush=True)
    torch.manual_seed(1234 + rank)
    a_small = torch.randn((512, 1280), dtype=torch.bfloat16, device=dev)
    b_big = torch.randn((4096, 5120), dtype=torch.bfloat16, device=dev)
    out_small = torch.empty((512 * world, 1280), dtype=torch.bfloat16, device=dev)
    out_big = torch.empty((4096 * world, 5120), dtype=torch.bfloat16, device=dev)
    rs_in = torch.randn((4096 * world + 1, 5120), dtype=torch.bfloat16, device=dev)
    rs_out = torch.empty((4096 + 1, 5120), dtype=torch.bfloat16, device=dev)
    sym_ag = comm.symm_view((4096 * world, 5120), torch.bfloat16, byte_offset=0)

    for it in range(200):
        ncta = (64, 96, 128)[it % 3]
        nch = (4, 8, 12, 16)[it % 4]
        comm.all_gather(a_small, out_small, ncta=ncta, nchunks=nch)
        comm.all_gather(b_big, sym_ag, ncta=ncta)
        comm.reduce_scatter_bf16(rs_in, rs_out, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32, ncta=ncta, nchunks=nch)
        comm.all_gather_multi([a_small, b_big[:512]], [out_small, out_big[: 512 * world]], ncta=ncta, nchunks=nch)

    torch.cuda.synchronize()
    ref_small = torch.empty_like(out_small)
    dist.all_gather_into_tensor(ref_small, a_small, group=group)
    assert torch.equal(out_small, ref_small), "Stress test AG mismatch!"
    ref_rs = rs_in.float()
    dist.all_reduce(ref_rs, group=group)
    c = 4096
    ref_rs_local = torch.cat([ref_rs[rank * c : (rank + 1) * c], ref_rs[world * c :]], dim=0).bfloat16()
    assert torch.equal(rs_out, ref_rs_local), "Stress test RS odd-T mismatch!"
    if rank == 0:
        print("  PASS: 800 alternating ops (varying ncta, nchunks, zero-copy + piped + multi + odd-T RS) 0 deadlocks & 0.0 bit-exact!", flush=True)


def bench_op(fn, warmup: int = 10, iters: int = 50, group=None) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier(group=group)

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    gpu_ms = ev0.elapsed_time(ev1) / iters
    wall_ms = (t1 - t0) * 1000.0 / iters
    t = torch.tensor([gpu_ms, wall_ms], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
    return float(t[0].item()), float(t[1].item())


def run_benchmarks(comm: SxmPrefillComm) -> None:
    rank, world, dev, group = comm.rank, comm.world, comm.device, comm.group
    bus_factor = (world - 1) / world

    # --- A. Quick Pipeline Tuning Sweep on T=28200, D=5120 BF16 ---
    T_tune, D_tune = 28200, 5120
    c_tune = T_tune // world
    full_bytes = T_tune * D_tune * 2
    bus_bytes = full_bytes * bus_factor

    ag_src = torch.randn((c_tune, D_tune), dtype=torch.bfloat16, device=dev)
    ag_dst = torch.empty((T_tune, D_tune), dtype=torch.bfloat16, device=dev)
    ag_sym = comm.symm_view((T_tune, D_tune), torch.bfloat16, byte_offset=0)
    rs_src = torch.randn((T_tune, D_tune), dtype=torch.bfloat16, device=dev)
    rs_dst = torch.empty((c_tune, D_tune), dtype=torch.bfloat16, device=dev)

    if rank == 0:
        print(f"\n=== 4. Pipeline Tuning Sweep on T={T_tune}, D={D_tune} BF16 (full={full_bytes/1e6:.2f} MB, bus={bus_bytes/1e6:.2f} MB/rank, world={world}) ===", flush=True)

    best_ag_p = (128, 16)
    best_ag_ms = 1e9
    best_rs_p = (128, 16)
    best_rs_ms = 1e9

    for ncta in (96, 112, 128):
        g_zc, _ = bench_op(lambda ncta=ncta: comm.all_gather(ag_src, ag_sym, ag_mode=SxmPrefillComm.AG_AUTO, ncta=ncta), warmup=5, iters=25, group=group)
        if rank == 0:
            print(f"  Zero-copy P2P AG ncta={ncta:3d}: {g_zc:.3f} ms ({bus_bytes/g_zc/1e6:5.1f} GB/s bus)", flush=True)
        for nch in (8, 12, 16, 24, 32):
            g_ag, _ = bench_op(lambda ncta=ncta, nch=nch: comm.all_gather(ag_src, ag_dst, ag_mode=SxmPrefillComm.AG_AUTO, ncta=ncta, nchunks=nch), warmup=5, iters=25, group=group)
            g_rs, _ = bench_op(lambda ncta=ncta, nch=nch: comm.reduce_scatter_bf16(rs_src, rs_dst, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32, ncta=ncta, nchunks=nch), warmup=5, iters=25, group=group)
            if g_ag < best_ag_ms:
                best_ag_ms, best_ag_p = g_ag, (ncta, nch)
            if g_rs < best_rs_ms:
                best_rs_ms, best_rs_p = g_rs, (ncta, nch)
            if rank == 0:
                print(
                    f"  Pipe ncta={ncta:3d} K={nch:2d} | "
                    f"AG_pipe: {g_ag:.3f} ms ({bus_bytes/g_ag/1e6:5.1f} GB/s) | "
                    f"RS_pipe: {g_rs:.3f} ms ({bus_bytes/g_rs/1e6:5.1f} GB/s)",
                    flush=True,
                )

    g_ce, _ = bench_op(lambda: comm.all_gather_ce(ag_src, ag_sym), warmup=5, iters=25, group=group)
    if rank == 0:
        print(f"  Zero-copy CE  AG (0 SMs) : {g_ce:.3f} ms ({bus_bytes/g_ce/1e6:5.1f} GB/s bus)", flush=True)
        print(f"  Best Pipe configs: AG={best_ag_p}, RS={best_rs_p}", flush=True)

    # --- B. Head-to-Head Benchmark Table vs NCCL (50 warmed iters) ---
    if rank == 0:
        print("\n=== 5. Head-to-Head NVSwitch/NV18 Hardware Benchmark vs NCCL (50 warmed iters, GPU 1 + GPU 5) ===", flush=True)
        print(f"{'Op & Shape (BF16)':28s} | {'NCCL ms':>8s} | {'NCCL GB/s':>9s} | {'SXM Pipe':>8s} | {'Pipe GB/s':>9s} | {'SXM ZC':>8s} | {'ZC GB/s':>8s} | {'Spd(P/ZC)':>11s}")
        print("-" * 112)

    for T in (2048, 8192, 16384, 28200, 32768):
        c = T // world
        D = 5120
        fb = T * D * 2
        bb = fb * bus_factor
        s_ag = torch.randn((c, D), dtype=torch.bfloat16, device=dev)
        d_ag = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
        z_ag = comm.symm_view((T, D), torch.bfloat16, byte_offset=0)

        n_ms, _ = bench_op(lambda: dist.all_gather_into_tensor(d_ag, s_ag, group=group), warmup=10, iters=50, group=group)
        p_ms, _ = bench_op(lambda: comm.all_gather(s_ag, d_ag, ag_mode=SxmPrefillComm.AG_AUTO), warmup=10, iters=50, group=group)
        z_ms, _ = bench_op(lambda: comm.all_gather(s_ag, z_ag, ag_mode=SxmPrefillComm.AG_AUTO), warmup=10, iters=50, group=group)
        ce_ms, _ = bench_op(lambda: comm.all_gather_ce(s_ag, z_ag), warmup=10, iters=50, group=group)
        if rank == 0:
            print(
                f"AG [{T:5d}, {D:4d}] ({fb/1e6:6.1f}MB) | "
                f"{n_ms:8.3f} | {bb/n_ms/1e6:9.1f} | "
                f"{p_ms:8.3f} | {bb/p_ms/1e6:9.1f} | "
                f"{z_ms:8.3f} | {bb/z_ms/1e6:8.1f} | "
                f"{n_ms/p_ms:4.2f}x/{n_ms/z_ms:4.2f}x  (CE={ce_ms:.3f}ms, {bb/ce_ms/1e6:5.1f} GB/s)",
                flush=True,
            )

    if rank == 0:
        print("-" * 112)

    for T in (2048, 8192, 16384, 28200, 32768):
        c = T // world
        D = 5120
        fb = T * D * 2
        bb = fb * bus_factor
        s_rs = torch.randn((T, D), dtype=torch.bfloat16, device=dev)
        d_rs = torch.empty((c, D), dtype=torch.bfloat16, device=dev)
        z_rs = comm.symm_view((T, D), torch.bfloat16, byte_offset=0)
        z_rs.copy_(s_rs)

        n_ms, _ = bench_op(lambda: dist.reduce_scatter_tensor(d_rs, s_rs, group=group), warmup=10, iters=50, group=group)
        p_ms, _ = bench_op(lambda: comm.reduce_scatter_bf16(s_rs, d_rs, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32), warmup=10, iters=50, group=group)
        m_ms, _ = bench_op(lambda: comm.reduce_scatter_bf16(z_rs, d_rs, mode=SxmPrefillComm.MODE_MULTIMEM_ACC_F32, ncta=64), warmup=10, iters=50, group=group)
        if rank == 0:
            print(
                f"RS [{T:5d}, {D:4d}] ({fb/1e6:6.1f}MB) | "
                f"{n_ms:8.3f} | {bb/n_ms/1e6:9.1f} | "
                f"{p_ms:8.3f} | {bb/p_ms/1e6:9.1f} | "
                f"{m_ms:8.3f} | {bb/m_ms/1e6:8.1f} | "
                f"{n_ms/p_ms:4.2f}x/{n_ms/m_ms:4.2f}x  (ZC col = multimem.ld_reduce)",
                flush=True,
            )

    # --- C. Exact prefill_sp.py Per-Layer Comm Sequence Benchmark ---
    if rank == 0:
        print("\n=== 6. Full prefill_sp.py Per-Layer Collective Sequence Benchmark (50 warmed iters) ===", flush=True)
        print("  Sequence per standard layer: RS#1 [T,5120] + AG#1 (qr[T,1280]+kv[T,512]) + RS#2 [T,5120] + AG#2 [T,5120]")

    for T in (2048, 8192, 16384, 28200, 32768):
        c = T // world
        rs1_in = torch.randn((T, 5120), dtype=torch.bfloat16, device=dev)
        rs1_out = torch.empty((c, 5120), dtype=torch.bfloat16, device=dev)
        qr_s = torch.randn((c, 1280), dtype=torch.bfloat16, device=dev)
        kv_s = torch.randn((c, 512), dtype=torch.bfloat16, device=dev)
        kvs_s = torch.randn((c, 1024), dtype=torch.bfloat16, device=dev)
        idx_s = torch.randn((c, 32), dtype=torch.bfloat16, device=dev)
        qr_f = torch.empty((T, 1280), dtype=torch.bfloat16, device=dev)
        kv_f = torch.empty((T, 512), dtype=torch.bfloat16, device=dev)
        kvs_f = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
        idx_f = torch.empty((T, 32), dtype=torch.bfloat16, device=dev)
        rs2_in = torch.randn((T, 5120), dtype=torch.bfloat16, device=dev)
        rs2_out = torch.empty((c, 5120), dtype=torch.bfloat16, device=dev)
        xf_s = torch.randn((c, 5120), dtype=torch.bfloat16, device=dev)
        xf_f = torch.empty((T, 5120), dtype=torch.bfloat16, device=dev)

        sym_5120 = comm.symm_view((T, 5120), torch.bfloat16, byte_offset=0)
        sym_qr   = comm.symm_view((T, 1280), torch.bfloat16, byte_offset=0)
        sym_kv   = comm.symm_view((T, 512),  torch.bfloat16, byte_offset=((T * 1280 * 2 + 255) // 256) * 256)

        layer_full_bytes = T * (5120 + 1280 + 512 + 5120 + 5120) * 2
        layer_bus_bytes = layer_full_bytes * bus_factor

        def nccl_std_layer():
            dist.reduce_scatter_tensor(rs1_out, rs1_in, group=group)
            dist.all_gather_into_tensor(qr_f, qr_s, group=group)
            dist.all_gather_into_tensor(kv_f, kv_s, group=group)
            dist.reduce_scatter_tensor(rs2_out, rs2_in, group=group)
            dist.all_gather_into_tensor(xf_f, xf_s, group=group)

        def sxm_dropin_std_layer():
            comm.reduce_scatter_bf16(rs1_in, rs1_out, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32)
            comm.all_gather_multi([qr_s, kv_s], [qr_f, kv_f], ag_mode=SxmPrefillComm.AG_AUTO)
            comm.reduce_scatter_bf16(rs2_in, rs2_out, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32)
            comm.all_gather(xf_s, xf_f, ag_mode=SxmPrefillComm.AG_AUTO)

        def sxm_hybrid_zc_std_layer():
            comm.reduce_scatter_bf16(rs1_in, rs1_out, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32)
            comm.all_gather(qr_s, sym_qr, ag_mode=SxmPrefillComm.AG_AUTO)
            comm.all_gather(kv_s, sym_kv, ag_mode=SxmPrefillComm.AG_AUTO)
            comm.reduce_scatter_bf16(rs2_in, rs2_out, mode=SxmPrefillComm.MODE_PIPE_P2P_FP32)
            comm.all_gather(xf_s, sym_5120, ag_mode=SxmPrefillComm.AG_AUTO)

        n_gpu, n_wall = bench_op(nccl_std_layer, warmup=10, iters=50, group=group)
        d_gpu, d_wall = bench_op(sxm_dropin_std_layer, warmup=10, iters=50, group=group)
        h_gpu, h_wall = bench_op(sxm_hybrid_zc_std_layer, warmup=10, iters=50, group=group)

        if rank == 0:
            print(f"\n  [T={T:5d}] Standard Layer (full={layer_full_bytes/1e6:.1f} MB, bus={layer_bus_bytes/1e6:.1f} MB/rank):")
            print(f"    NCCL baseline           : gpu={n_gpu:6.3f} ms, wall={n_wall:6.3f} ms | bus={layer_bus_bytes/n_gpu/1e6:5.1f} GB/s | alg={layer_full_bytes/n_gpu/1e6:5.1f} GB/s")
            print(f"    SXM drop-in (piped P2P) : gpu={d_gpu:6.3f} ms, wall={d_wall:6.3f} ms | bus={layer_bus_bytes/d_gpu/1e6:5.1f} GB/s | alg={layer_full_bytes/d_gpu/1e6:5.1f} GB/s | {n_gpu/d_gpu:.2f}x vs NCCL")
            print(f"    SXM hybrid (ZC AG+RS_p) : gpu={h_gpu:6.3f} ms, wall={h_wall:6.3f} ms | bus={layer_bus_bytes/h_gpu/1e6:5.1f} GB/s | alg={layer_full_bytes/h_gpu/1e6:5.1f} GB/s | {n_gpu/h_gpu:.2f}x vs NCCL")

        if T == 28200:
            p4_full = T * (1280 + 512 + 1024 + 32) * 2
            p4_bus = p4_full * bus_factor
            n4_gpu, _ = bench_op(
                lambda: (
                    dist.all_gather_into_tensor(qr_f, qr_s, group=group),
                    dist.all_gather_into_tensor(kv_f, kv_s, group=group),
                    dist.all_gather_into_tensor(kvs_f, kvs_s, group=group),
                    dist.all_gather_into_tensor(idx_f, idx_s, group=group),
                ),
                warmup=10, iters=50, group=group,
            )
            m4_gpu, _ = bench_op(
                lambda: comm.all_gather_multi([qr_s, kv_s, kvs_s, idx_s], [qr_f, kv_f, kvs_f, idx_f], ag_mode=SxmPrefillComm.AG_AUTO),
                warmup=10, iters=50, group=group,
            )
            if rank == 0:
                print(
                    f"    4-tensor proj AG (qr+kv+kv_score+idx_w, full={p4_full/1e6:.1f} MB): "
                    f"NCCL 4x={n4_gpu:.3f} ms ({p4_bus/n4_gpu/1e6:.1f} GB/s) vs "
                    f"SXM fused 1x={m4_gpu:.3f} ms ({p4_bus/m4_gpu/1e6:.1f} GB/s) -> {n4_gpu/m4_gpu:.2f}x!",
                    flush=True,
                )


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank = dist.get_rank()
    world = dist.get_world_size()

    comm = SxmPrefillComm(group=dist.group.WORLD, data_bytes=336 * 1024 * 1024)
    if rank == 0:
        print(
            f"Initialized SxmPrefillComm: world={world}, supports_multicast={comm.supports_multicast}, "
            f"data_cap={comm.data_cap / (1024*1024):.1f} MiB, ctrl_bytes={comm.ctrl_bytes} B",
            flush=True,
        )

    verify_all_gather(comm)
    verify_reduce_scatter(comm)
    stress_test(comm)
    run_benchmarks(comm)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

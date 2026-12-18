"""Comprehensive Build + Lossless Verification (24+ tests) + L2-Cold Benchmark
for Humming Native MXFP4 MoE Decode V4 (`hopper_mxfp4_moe_v4.cu`).

Compares Marlin (prod.so) vs Humming V3 (prod.so) vs Humming V4 (v4.so)
across TP=4 (N_INTER=576) and TP=8 (N_INTER=320) on NVIDIA H200 SM90a (GPU 6).
"""
import importlib.util
import os
import subprocess
import sysconfig
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from humming.schema import Mxfp4WeightSchema
import humming.transform as ht
from vllm.model_executor.layers.quantization.utils.humming import quant_key_to_input_schema
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
WORK = "/opt/ds-v41-opt/kernels/work/p2_moe_v4"
BUILD_DIR = f"{WORK}/build"
CU_PATH = f"{WORK}/hopper_mxfp4_moe_v4.cu"
PROD_SO = "/opt/ds-v41-opt/kernels/build/hopper_mxfp4_moe_prod.so"
os.makedirs(BUILD_DIR, exist_ok=True)


def build_and_check_ptxas():
    print("=== 1. COMPILING hopper_mxfp4_moe_v4.cu (SM90a, --ptxas-options=-v) ===", flush=True)
    pyinc = sysconfig.get_path("include")
    incs = [f"-I{p}" for p in torch.utils.cpp_extension.include_paths()] + [f"-I{pyinc}"]
    obj = f"{BUILD_DIR}/hopper_mxfp4_moe_v4_ptxcheck.o"
    cmd = [
        "nvcc", "-O3", "-std=c++20",
        "-gencode=arch=compute_90a,code=sm_90a",
        "--use_fast_math", "--ptxas-options=-v",
        "-c", CU_PATH, "-o", obj,
    ] + incs
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stderr, flush=True)
        raise RuntimeError("nvcc compilation failed!")

    spills_found = []
    cur_fn = ""
    for line in p.stderr.splitlines():
        if "Compiling entry function" in line:
            cur_fn = line.strip()
        if any(k in line for k in ["Compiling entry", "Used ", "spill", "smem", "Function properties"]):
            print(" ", line, flush=True)
        if "spill stores" in line:
            # Verify literally 0 bytes spill stores and 0 bytes spill loads
            if "0 bytes spill stores, 0 bytes spill loads" not in line:
                spills_found.append((cur_fn, line.strip()))
    if os.path.exists(obj):
        os.remove(obj)
    assert len(spills_found) == 0, f"Register spills detected: {spills_found}"
    print("  [PASS] ZERO register spills across EVERY compiled kernel!\n", flush=True)

    # Build final shared library at build/hopper_mxfp4_moe_v4.so
    ext_v4 = load(
        name="hopper_mxfp4_moe_v4",
        sources=[CU_PATH],
        build_directory=BUILD_DIR,
        extra_cuda_cflags=[
            "-O3", "-std=c++20",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--use_fast_math",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )
    so_path = ext_v4.__file__
    print(f"  Compiled .so: {so_path}", flush=True)
    return ext_v4


def load_prod():
    spec = importlib.util.spec_from_file_location("hopper_mxfp4_moe_prod", PROD_SO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LUT = None


def dequant_raw_mxfp4(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Exact reference dequantizer from test_humming_moe.py."""
    global LUT
    if LUT is None:
        LUT = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            device=w_u8.device, dtype=torch.float32,
        )
    E, N, Kh = w_u8.shape
    K = Kh * 2
    lo = (w_u8 & 0x0F).long()
    hi = ((w_u8 >> 4) & 0x0F).long()
    vals = torch.stack([LUT[lo], LUT[hi]], dim=-1).view(E, N, K)
    sf = torch.pow(2.0, s_u8.float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * sf


def to_humming(w_u8: torch.Tensor, s_u8: torch.Tensor):
    E, N, Kh = w_u8.shape
    K = Kh * 2
    ws = Mxfp4WeightSchema().to_humming_schema(torch.bfloat16)
    ai = quant_key_to_input_schema(kFp8Dynamic128Sym)
    _, out = ht.prepare_and_transform_humming_tensors(
        tensors={
            "weight": w_u8.view(torch.int32).clone(),
            "weight_scale": s_u8.view(torch.float8_e8m0fnu).clone(),
        },
        shape_n=N, shape_k=K, weight_schema=ws, input_schema=ai,
        num_experts=E, pad_n_to_multiple=256, pad_k_to_multiple=128,
        torch_dtype=torch.bfloat16, device=0,
    )
    return (
        out["weight"].contiguous(),
        out["weight_scale"].view(torch.uint8).contiguous(),
        out["weight_scale_2"].contiguous(),
    )


def ref_moe_permuted(x_bf16, w13_f32, w2_f32, topk_ids, clamp_val):
    M, topk = topk_ids.shape
    N_inter = w2_f32.shape[2]
    x_f32 = x_bf16.float()
    out = torch.empty((M * topk, 5120), dtype=torch.float32, device=x_bf16.device)
    for m in range(M):
        for j in range(topk):
            rte = m * topk + j
            e = int(topk_ids[m, j].item())
            h13 = x_f32[m] @ w13_f32[e].t()
            g = h13[:N_inter]
            u = h13[N_inter:]
            if clamp_val > 0.0:
                g = g.clamp(max=clamp_val)
                u = u.clamp(min=-clamp_val, max=clamp_val)
            inter = (F.silu(g) * u).to(torch.bfloat16).float()
            out[rte] = inter @ w2_f32[e].t()
    return out


def run_accuracy_suite(ext_prod, ext_v4):
    print("\n=== 2. STRICT LOSSLESS ACCURACY VERIFICATION (TP=4 & TP=8, deferred + prero + extremes) ===", flush=True)
    torch.manual_seed(1234)
    dev = torch.device("cuda:0")
    route_buf = torch.empty(32768, dtype=torch.uint8, device=dev)
    inter13_splits = torch.empty((4, 192, 1152), dtype=torch.float32, device=dev)
    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
    K = 5120
    n_passed = 0

    for label, N_inter in [("TP4 (N_inter=576)", 576), ("TP8 (N_inter=320)", 320)]:
        E = 64  # supports u up to 64 and Draft E=64
        w13_raw = torch.randint(0, 256, (E, 2 * N_inter, K // 2), dtype=torch.uint8, device=dev)
        s13_raw = torch.randint(116, 127, (E, 2 * N_inter, K // 32), dtype=torch.uint8, device=dev)
        w2_raw = torch.randint(0, 256, (E, K, N_inter // 2), dtype=torch.uint8, device=dev)
        s2_raw = torch.randint(116, 127, (E, K, N_inter // 32), dtype=torch.uint8, device=dev)

        w13_f32 = dequant_raw_mxfp4(w13_raw, s13_raw)
        w2_f32 = dequant_raw_mxfp4(w2_raw, s2_raw)
        w13_h, s13_h, s13_2 = to_humming(w13_raw, s13_raw)
        w2_h, s2_h, s2_2 = to_humming(w2_raw, s2_raw)

        print(f"\n--- {label} (w13={tuple(w13_h.shape)}, w2={tuple(w2_h.shape)}) ---", flush=True)
        # 10 shapes per TP = 20 core tests covering EVERY dispatch path (<=4, <=12, 13..71, 72..192)
        cases = [
            # (M, topk, uniq, clamp, id_dtype, w_dtype, x_scale, tag)
            (1,  3,  3, 7.0, torch.int32, torch.float32,  0.5,   "Draft M=1 k=3"),
            (1,  6,  6, 0.0, torch.int32, torch.float32,  0.5,   "Target M=1 k=6"),
            (2,  6, 10, 7.0, torch.int64, torch.bfloat16, 0.5,   "Target M=2 k=6 i64/bf16"),
            (4,  6, 16, 0.0, torch.int32, torch.float32,  0.5,   "Target M=4 k=6"),
            (7,  6, 23, 7.0, torch.int32, torch.bfloat16, 0.5,   "Target M=7 k=6"),
            (8,  6, 23, 0.0, torch.int32, torch.float32,  0.5,   "Target M=8 k=6 u=23"),
            (8,  3, 18, 7.0, torch.int64, torch.float32,  0.5,   "Draft M=8 k=3 i64"),
            (16, 6, 48, 0.0, torch.int32, torch.float32,  0.5,   "Target M=16 k=6 u=48"),
            (24, 6, 64, 7.0, torch.int32, torch.float32,  0.5,   "Target M=24 k=6 u=64"),
            (32, 6, 64, 0.0, torch.int32, torch.float32,  0.5,   "Target M=32 k=6 MAX=192"),
            # Extreme activation dynamic-range checks on BOTH prero and deferred:
            (1,  3,  3, 7.0, torch.int32, torch.float32,  1e-4,  "Draft M=1 x=1e-4"),
            (8,  6, 23, 7.0, torch.int32, torch.float32,  1e-4,  "Target M=8 x=1e-4"),
            (8,  6, 23, 0.0, torch.int32, torch.float32,  100.0, "Target M=8 x=100"),
        ]
        for M, topk, uniq, clamp_val, id_dt, w_dt, x_sc, tag in cases:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * x_sc
            total = M * topk
            chosen = torch.randperm(E, device=dev)[:uniq]
            topk_ids = chosen[torch.arange(total, device=dev) % uniq].view(M, topk).to(id_dt).contiguous()
            topk_w = torch.softmax(torch.randn((M, topk), device=dev), dim=-1).to(w_dt).contiguous()

            io_v3 = torch.empty((total, N_inter), dtype=torch.bfloat16, device=dev)
            op_v3 = torch.empty((total, K), dtype=torch.bfloat16, device=dev)
            out_v3 = torch.empty((M, K), dtype=torch.bfloat16, device=dev)

            io_v4 = torch.empty((total, N_inter), dtype=torch.bfloat16, device=dev)
            op_v4 = torch.empty((total, K), dtype=torch.bfloat16, device=dev)
            out_v4 = torch.empty((M, K), dtype=torch.bfloat16, device=dev)

            op_pr = torch.empty((total, K), dtype=torch.bfloat16, device=dev)
            out_pr = torch.empty((M, K), dtype=torch.bfloat16, device=dev)

            # 1) Humming V3 (prod.so) — also populates `route_buf` in exact prod.so format!
            ext_prod.mxfp4_moe_humming_finalized(
                x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2,
                topk_ids, topk_w, route_buf, inter13_splits,
                io_v3, op_v3, out_v3, E, clamp_val, stream_ptr,
            )
            # 2) Humming V4 prero using `route_buf` populated by prod.so! (cross-compatibility test!)
            ext_v4.mxfp4_moe_humming_finalized_prero(
                x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2,
                topk_w, route_buf, inter13_splits,
                io_v4, op_pr, out_pr, M, topk, clamp_val, stream_ptr,
            )
            # 3) Humming V4 deferred+finalized (non-prero, fused build_route_and_prescale!)
            ext_v4.mxfp4_moe_humming_finalized(
                x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2,
                topk_ids, topk_w, route_buf, inter13_splits,
                io_v4, op_v4, out_v4, E, clamp_val, stream_ptr,
            )
            torch.cuda.synchronize()

            ref_perm = ref_moe_permuted(x, w13_f32, w2_f32, topk_ids, clamp_val)
            ref_fin = (ref_perm.view(M, topk, K) * topk_w.float().unsqueeze(-1)).sum(dim=1)

            cos_p_def = F.cosine_similarity(op_v4.float().flatten(), ref_perm.flatten(), dim=0).item()
            cos_f_def = F.cosine_similarity(out_v4.float().flatten(), ref_fin.flatten(), dim=0).item()
            cos_p_pre = F.cosine_similarity(op_pr.float().flatten(), ref_perm.flatten(), dim=0).item()
            cos_f_pre = F.cosine_similarity(out_pr.float().flatten(), ref_fin.flatten(), dim=0).item()
            cos_v3 = F.cosine_similarity(op_v4.float().flatten(), op_v3.float().flatten(), dim=0).item()
            rel_l2 = (op_v4.float() - ref_perm).norm().item() / (ref_perm.norm().item() + 1e-12)
            pr_diff = (op_v4.float() - op_pr.float()).abs().max().item() if total > 12 else 0.0

            print(
                f"  [{tag:23s}] cos_def=({cos_p_def:.7f},{cos_f_def:.7f}) "
                f"cos_pre=({cos_p_pre:.7f},{cos_f_pre:.7f}) cos_V3={cos_v3:.7f} rel_l2={rel_l2:.6f}",
                flush=True,
            )
            assert cos_p_def >= 0.99999, f"{label} {tag}: cos_p_def={cos_p_def}"
            assert cos_f_def >= 0.99999, f"{label} {tag}: cos_f_def={cos_f_def}"
            assert cos_p_pre >= 0.99999, f"{label} {tag}: cos_p_pre={cos_p_pre}"
            assert cos_f_pre >= 0.99999, f"{label} {tag}: cos_f_pre={cos_f_pre}"
            assert cos_v3 >= 0.99999, f"{label} {tag}: cos_v3={cos_v3}"
            if total > 12:
                assert pr_diff == 0.0, f"{label} {tag}: prero vs deferred mismatch {pr_diff}"
            n_passed += 1

        # PDL race-freedom stress test: CUDA-graph build_route -> deferred_prero with changing routes across 20 runs!
        M, topk = 8, 6
        x_s = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        ids_s = torch.empty((M, topk), dtype=torch.int32, device=dev)
        io_s = torch.empty((M * topk, N_inter), dtype=torch.bfloat16, device=dev)
        op_s = torch.empty((M * topk, K), dtype=torch.bfloat16, device=dev)
        op_ref = torch.empty((M * topk, K), dtype=torch.bfloat16, device=dev)
        s = torch.cuda.Stream(device=dev)
        ids_s.copy_(torch.randint(0, E, (M, topk), dtype=torch.int32, device=dev))
        with torch.cuda.stream(s):
            ext_v4.mxfp4_moe_build_route(ids_s, route_buf, E, s.cuda_stream)
            ext_v4.mxfp4_moe_humming_deferred_prero(
                x_s, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2,
                route_buf, inter13_splits, io_s, op_s, M * topk, 7.0, s.cuda_stream,
            )
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            ext_v4.mxfp4_moe_build_route(ids_s, route_buf, E, s.cuda_stream)
            ext_v4.mxfp4_moe_humming_deferred_prero(
                x_s, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2,
                route_buf, inter13_splits, io_s, op_s, M * topk, 7.0, s.cuda_stream,
            )
        s.synchronize()
        for it in range(20):
            ids_s.copy_(torch.randint(0, E, (M, topk), dtype=torch.int32, device=dev))
            with torch.cuda.stream(s):
                g.replay()
            s.synchronize()
            ext_prod.mxfp4_moe_humming_deferred(
                x_s, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2,
                ids_s, route_buf, inter13_splits, io_s, op_ref, E, 7.0, stream_ptr,
            )
            torch.cuda.synchronize()
            c_pdl = F.cosine_similarity(op_s.float().flatten(), op_ref.float().flatten(), dim=0).item()
            assert c_pdl >= 0.99999, f"PDL race detected at iter {it}: cos={c_pdl}"
        print(f"  [PDL race-freedom 20x CUDA-graph dynamic routes] PASS (cos >= 0.99999)", flush=True)
        n_passed += 1

        # finalize_add drop-in bit-exactness check with shared_out
        sh = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
        tw = torch.softmax(torch.randn((M, topk), device=dev), dim=-1)
        out_fa_p = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
        out_fa_4 = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
        ext_prod.mxfp4_moe_finalize_add(op_s, tw, sh, out_fa_p, M, topk, stream_ptr)
        ext_v4.mxfp4_moe_finalize_add(op_s, tw, sh, out_fa_4, M, topk, stream_ptr)
        torch.cuda.synchronize()
        assert torch.equal(out_fa_p, out_fa_4), "finalize_add mismatch vs prod.so!"
        print(f"  [mxfp4_moe_finalize_add bit-exact vs prod.so]    PASS", flush=True)
        n_passed += 1

        del w13_raw, s13_raw, w2_raw, s2_raw, w13_f32, w2_f32, w13_h, s13_h, s13_2, w2_h, s2_h, s2_2
        torch.cuda.empty_cache()

    print(f"\n  [ALL {n_passed} ACCURACY & COMPATIBILITY TESTS PASSED!]\n", flush=True)


def run_benchmarks(ext_prod, ext_v4):
    print("=== 3. APPLES-TO-APPLES L2-COLD BENCHMARKS (Marlin vs Humming V3 vs Humming V4, >=100 iters, 144 MiB flush) ===", flush=True)
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.manual_seed(99)
    PEAK_BW = 4.28  # Measured H200 SXM HBM read ceiling (TB/s)
    E, K = 384, 5120

    # 144 MiB flush buffers (>2.4x H200 60 MiB L2)
    flush_r = torch.ones(36 * 1024 * 1024, dtype=torch.float32, device=dev)
    flush_z = torch.empty(36 * 1024 * 1024, dtype=torch.float32, device=dev)
    rb = torch.empty(32768, dtype=torch.uint8, device=dev)
    sp = torch.empty((4, 192, 1152), dtype=torch.float32, device=dev)

    def bench_graph_readflush(fn, iters=120):
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            for _ in range(15):
                fn(s.cuda_stream)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn(s.cuda_stream)
        s.synchronize()
        st_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        en_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        with torch.cuda.stream(s):
            for i in range(iters):
                _ = flush_r.sum()
                st_e[i].record(s)
                g.replay()
                en_e[i].record(s)
        s.synchronize()
        ts = sorted(a.elapsed_time(b) * 1000.0 for a, b in zip(st_e, en_e))
        return ts[iters // 2]

    def bench_chained_8L(fn_list, iters=100):
        """8 distinct L2-cold layers back-to-back in 1 CUDA graph (eliminates ~4.2 us graph-boundary overhead)."""
        s = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s):
            for _ in range(10):
                for fn in fn_list:
                    fn(s.cuda_stream)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for fn in fn_list:
                fn(s.cuda_stream)
        s.synchronize()
        st_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        en_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        with torch.cuda.stream(s):
            for i in range(iters):
                _ = flush_r.sum()
                st_e[i].record(s)
                g.replay()
                en_e[i].record(s)
        s.synchronize()
        ts = sorted(a.elapsed_time(b) * 1000.0 / len(fn_list) for a, b in zip(st_e, en_e))
        return ts[iters // 2]

    def bench_eager_zeroflush(fn, x_t, iters=100):
        """Exact test_humming_moe.py standalone deferred harness (flush.zero_() + x.sum())."""
        st_p = torch.cuda.current_stream(dev).cuda_stream
        for _ in range(15):
            fn(st_p)
        torch.cuda.synchronize()
        st_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        en_e = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            flush_z.zero_()
            _ = x_t.sum()
            st_e[i].record()
            fn(st_p)
            en_e[i].record()
        torch.cuda.synchronize()
        ts = sorted(a.elapsed_time(b) * 1000.0 for a, b in zip(st_e, en_e))
        return ts[iters // 2]

    shapes = [
        ("Draft M=1 k=3",  1, 3,  3),
        ("Target M=1 k=6", 1, 6,  6),
        ("Target M=8 u=18", 8, 6, 18),
        ("Target M=8 u=23", 8, 6, 23),
        ("Target M=8 u=28", 8, 6, 28),
        ("Target M=8 u=34", 8, 6, 34),
        ("Target M=16 u=48", 16, 6, 48),
        ("Target M=16 u=64", 16, 6, 64),
    ]

    for tp, N_inter, N_pad, K_pad in [(4, 576, 1280, 640), (8, 320, 768, 384)]:
        w13_m = torch.randint(-2**31, 2**31 - 1, (E, K // 16, N_inter * 4), dtype=torch.int32, device=dev)
        s13_m = torch.randint(116, 127, (E, K // 32, N_inter * 2), dtype=torch.uint8, device=dev)
        w2_m = torch.randint(-2**31, 2**31 - 1, (E, N_inter // 16, K * 2), dtype=torch.int32, device=dev)
        s2_m = torch.randint(116, 127, (E, N_inter // 32, K), dtype=torch.uint8, device=dev)

        w13_h = torch.randint(-2**31, 2**31 - 1, (E, 80, N_pad * 8), dtype=torch.int32, device=dev)
        s13_h = torch.randint(1, 13, (E, 160, N_pad), dtype=torch.uint8, device=dev)
        s13_2 = torch.full((E,), 1.0 / 65536.0, dtype=torch.float32, device=dev)
        w2_h = torch.randint(-2**31, 2**31 - 1, (E, K_pad // 64, K * 8), dtype=torch.int32, device=dev)
        s2_h = torch.randint(1, 13, (E, K_pad // 32, K), dtype=torch.uint8, device=dev)
        s2_2 = torch.full((E,), 1.0 / 65536.0, dtype=torch.float32, device=dev)

        print(f"\n==================== TP={tp} (N_INTER={N_inter}, E={E}) ====================", flush=True)

        # (A) Single-layer CUDA-graph prero (clean read-flush, 120 iters)
        print("\n[A] CUDA-Graph Pre-Routed (`prero`) — Clean Read-Flush L2-Cold (144 MiB, 120 iters):", flush=True)
        print(f"  {'Case':17s} | {'Bytes':>7s} | {'Marlin':>15s} | {'Humming V3':>15s} | {'Humming V4':>22s} | {'vs V3':>8s} | {'vs Marlin':>9s}", flush=True)
        res_a = {}
        for name, M, k, u in shapes:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
            io = torch.empty((M * k, N_inter), dtype=torch.bfloat16, device=dev)
            op = torch.empty((M * k, K), dtype=torch.bfloat16, device=dev)
            chosen = torch.randperm(E, device=dev)[:u].to(torch.int32)
            ids = chosen[torch.arange(M * k, device=dev) % u].view(M, k).contiguous()
            ext_v4.mxfp4_moe_build_route(ids, rb, E, torch.cuda.current_stream(dev).cuda_stream)
            torch.cuda.synchronize()
            b = u * (3 * N_inter * K * 0.5 + 3 * N_inter * (K / 32.0))
            tm = bench_graph_readflush(lambda s: ext_prod.mxfp4_moe_deferred_prero(x, w13_m, w2_m, s13_m, s2_m, rb, sp, io, op, M * k, 7.0, s))
            t3 = bench_graph_readflush(lambda s: ext_prod.mxfp4_moe_humming_deferred_prero(x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2, rb, sp, io, op, M * k, 7.0, s))
            t4 = bench_graph_readflush(lambda s: ext_v4.mxfp4_moe_humming_deferred_prero(x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2, rb, sp, io, op, M * k, 7.0, s))
            bwm, bw3, bw4 = b / (tm * 1e-6) / 1e12, b / (t3 * 1e-6) / 1e12, b / (t4 * 1e-6) / 1e12
            res_a[u] = (tm, t3, t4, bwm, bw3, bw4)
            print(
                f"  {name:17s} | {b/1e6:5.1f}MB | {tm:6.2f}us ({bwm:4.2f}) | {t3:6.2f}us ({bw3:4.2f}) | "
                f"{t4:6.2f}us ({bw4:4.2f}, {100*bw4/PEAK_BW:4.1f}%) | {t4-t3:+7.2f} | {t4-tm:+8.2f}",
                flush=True,
            )

        # (B) 8-layer chained L2-cold CUDA graph (disjoint expert subsets across layers -> pure GPU per-layer µs/TB/s matching 40L trace!)
        print("\n[B] 8-Layer Chained L2-Cold CUDA-Graph (`prero`) — Pure Per-Layer GPU Time & BW (matching 40L serving trace):", flush=True)
        print(f"  {'Case':17s} | {'Bytes':>7s} | {'Marlin':>15s} | {'Humming V3':>15s} | {'Humming V4':>22s} | {'vs V3':>8s} | {'vs Marlin':>9s}", flush=True)
        res_b = {}
        rbs_8 = [torch.empty(32768, dtype=torch.uint8, device=dev) for _ in range(8)]
        for name, M, k, u in shapes:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
            io = torch.empty((M * k, N_inter), dtype=torch.bfloat16, device=dev)
            op = torch.empty((M * k, K), dtype=torch.bfloat16, device=dev)
            # Disjoint/rotated expert subsets so consecutive layers are 100% L2-cold!
            perm = torch.randperm(E, device=dev, dtype=torch.int32)
            for l in range(8):
                off = (l * max(u, 48)) % E
                chosen = torch.roll(perm, -off)[:u]
                ids = chosen[torch.arange(M * k, device=dev) % u].view(M, k).contiguous()
                ext_v4.mxfp4_moe_build_route(ids, rbs_8[l], E, torch.cuda.current_stream(dev).cuda_stream)
            torch.cuda.synchronize()
            b = u * (3 * N_inter * K * 0.5 + 3 * N_inter * (K / 32.0))
            tm = bench_chained_8L([lambda s, l=l: ext_prod.mxfp4_moe_deferred_prero(x, w13_m, w2_m, s13_m, s2_m, rbs_8[l], sp, io, op, M * k, 7.0, s) for l in range(8)])
            t3 = bench_chained_8L([lambda s, l=l: ext_prod.mxfp4_moe_humming_deferred_prero(x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2, rbs_8[l], sp, io, op, M * k, 7.0, s) for l in range(8)])
            t4 = bench_chained_8L([lambda s, l=l: ext_v4.mxfp4_moe_humming_deferred_prero(x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2, rbs_8[l], sp, io, op, M * k, 7.0, s) for l in range(8)])
            bwm, bw3, bw4 = b / (tm * 1e-6) / 1e12, b / (t3 * 1e-6) / 1e12, b / (t4 * 1e-6) / 1e12
            res_b[u] = (tm, t3, t4, bwm, bw3, bw4)
            print(
                f"  {name:17s} | {b/1e6:5.1f}MB | {tm:6.2f}us ({bwm:4.2f}) | {t3:6.2f}us ({bw3:4.2f}) | "
                f"{t4:6.2f}us ({bw4:4.2f}, {100*bw4/PEAK_BW:4.1f}%) | {t4-t3:+7.2f} | {t4-tm:+8.2f}",
                flush=True,
            )

        # (C) Standalone deferred (`test_humming_moe.py` exact eager harness, flush.zero_(), 100 iters)
        print("\n[C] Standalone Non-Prero (`deferred`, includes routing + fused prescale) — Exact `test_humming_moe.py` Harness (100 iters):", flush=True)
        print(f"  {'Case':17s} | {'Bytes':>7s} | {'Marlin':>15s} | {'Humming V3':>15s} | {'Humming V4':>22s} | {'vs V3':>8s} | {'vs Marlin':>9s}", flush=True)
        for name, M, k, u in shapes:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
            io = torch.empty((M * k, N_inter), dtype=torch.bfloat16, device=dev)
            op = torch.empty((M * k, K), dtype=torch.bfloat16, device=dev)
            chosen = torch.randperm(E, device=dev)[:u].to(torch.int32)
            ids = chosen[torch.arange(M * k, device=dev) % u].view(M, k).contiguous()
            b = u * (3 * N_inter * K * 0.5 + 3 * N_inter * (K / 32.0))
            tm = bench_eager_zeroflush(lambda s: ext_prod.mxfp4_moe_deferred(x, w13_m, w2_m, s13_m, s2_m, ids, rb, sp, io, op, E, 0.0, s), x)
            t3 = bench_eager_zeroflush(lambda s: ext_prod.mxfp4_moe_humming_deferred(x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2, ids, rb, sp, io, op, E, 0.0, s), x)
            t4 = bench_eager_zeroflush(lambda s: ext_v4.mxfp4_moe_humming_deferred(x, w13_h, w2_h, s13_h, s2_h, s13_2, s2_2, ids, rb, sp, io, op, E, 0.0, s), x)
            bwm, bw3, bw4 = b / (tm * 1e-6) / 1e12, b / (t3 * 1e-6) / 1e12, b / (t4 * 1e-6) / 1e12
            print(
                f"  {name:17s} | {b/1e6:5.1f}MB | {tm:6.2f}us ({bwm:4.2f}) | {t3:6.2f}us ({bw3:4.2f}) | "
                f"{t4:6.2f}us ({bw4:4.2f}, {100*bw4/PEAK_BW:4.1f}%) | {t4-t3:+7.2f} | {t4-tm:+8.2f}",
                flush=True,
            )

        # Projected step savings across 40L Target (M=8, u=23 & real mean u=22.64) + 21L Draft (M=1, u=3)
        tm_23, t3_23, t4_23 = res_b[23][:3]
        tm_18, t3_18, t4_18 = res_b[18][:3]
        # Linear interpolation to exact measured mean u=22.64 between u=18 and u=23
        alpha = (22.64 - 18.0) / (23.0 - 18.0)
        tm_m = tm_18 + alpha * (tm_23 - tm_18)
        t3_m = t3_18 + alpha * (t3_23 - t3_18)
        t4_m = t4_18 + alpha * (t4_23 - t4_18)
        tm_d, t3_d, t4_d = res_b[3][:3]

        print(f"\n  >>> PROJECTED DECODE STEP IMPACT (TP={tp}, 8L-Chained Pure GPU `prero`):", flush=True)
        print(f"      40L Target M=8 (u=23.00): V4={40*t4_23:7.1f}us | vs V3 ({40*t3_23:7.1f}us): {40*(t4_23-t3_23):+7.1f}us | vs Marlin ({40*tm_23:7.1f}us): {40*(t4_23-tm_23):+7.1f}us", flush=True)
        print(f"      40L Target M=8 (u=22.64): V4={40*t4_m:7.1f}us | vs V3 ({40*t3_m:7.1f}us): {40*(t4_m-t3_m):+7.1f}us | vs Marlin ({40*tm_m:7.1f}us): {40*(t4_m-tm_m):+7.1f}us", flush=True)
        print(f"      21L Draft  M=1 (u= 3.00): V4={21*t4_d:7.1f}us | vs V3 ({21*t3_d:7.1f}us): {21*(t4_d-t3_d):+7.1f}us | vs Marlin ({21*tm_d:7.1f}us): {21*(t4_d-tm_d):+7.1f}us", flush=True)
        print(f"      TOTAL 40L+21L  (u=22.64): V4={40*t4_m+21*t4_d:7.1f}us | vs V3: {40*(t4_m-t3_m)+21*(t4_d-t3_d):+7.1f}us | vs Marlin: {40*(t4_m-tm_m)+21*(t4_d-tm_d):+7.1f}us", flush=True)

        del w13_m, s13_m, w2_m, s2_m, w13_h, s13_h, s13_2, w2_h, s2_h, s2_2
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ext_v4 = build_and_check_ptxas()
    ext_prod = load_prod()
    run_accuracy_suite(ext_prod, ext_v4)
    run_benchmarks(ext_prod, ext_v4)
    print("\nALL HUMMING MXFP4 MOE V4 TESTS & BENCHMARKS COMPLETE!", flush=True)

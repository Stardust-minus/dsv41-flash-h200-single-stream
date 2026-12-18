import importlib.util
import statistics
import torch

from vllm.model_executor.layers.sparse_attn_indexer import kv_cache_as_quant_view
from vllm.models.deepseek_v41.nvidia.specialized_decode.attention.candidate_topk import (
    select_candidate_blocks_cooperative,
)
from vllm.utils.deep_gemm import (
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    mqa_logits_mx_inputs,
)
from vllm.v1.worker import workspace as vllm_ws

def load_ext(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

hd = load_ext("hopper_indexer_dense", "/opt/ds-v41-opt/kernels/work/p2_head_idx/build/hopper_indexer_dense.so")
hc = load_ext("hopper_indexer_cand", "/opt/ds-v41-opt/kernels/work/p2_head_idx/build/hopper_indexer_cand.so")

device = torch.device("cuda:0")
vllm_ws.init_workspace_manager(device)
SMS = torch.cuda.get_device_properties(device).multi_processor_count
torch.manual_seed(42)

def make_kv(num_pages, page_tok, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    kv = torch.empty((num_pages, page_tok, 132), dtype=torch.uint8, device=device)
    flat = kv.view(num_pages, page_tok * 132)
    keys = (torch.randn((num_pages, page_tok, 128), generator=g, device=device) * 0.5).to(torch.float8_e4m3fn)
    scales = (torch.rand((num_pages, page_tok), generator=g, device=device) * 0.8 + 0.1).to(torch.float32)
    flat[:, :page_tok * 128].copy_(keys.view(torch.uint8).reshape(num_pages, page_tok * 128))
    flat[:, page_tok * 128:].copy_(scales.view(torch.uint8).reshape(num_pages, page_tok * 4))
    return kv

def ref_deepgemm_flat(q_flat, kv_qview, page_tok, w_flat, lens, bt_flat, max_model_len):
    M = q_flat.shape[0]
    q4 = q_flat.view(M, 1, 32, 128)
    qs, wf = mqa_logits_mx_inputs(q4, None, w_flat, torch.float32)
    sl = lens.view(M, 1)
    sched = get_paged_mqa_logits_metadata(sl, page_tok, SMS)
    return fp8_fp4_paged_mqa_logits(
        (q4, qs), kv_qview, wf, sl, bt_flat, sched, max_model_len=max_model_len
    )

def ref_bmax(logits, lens, max_nb):
    M = logits.shape[0]
    bmax = torch.full((M, max_nb), float("-inf"), dtype=torch.float32, device=device)
    nb_lens = torch.empty((M,), dtype=torch.int32, device=device)
    for r in range(M):
        L = int(lens[r].item())
        nb = (L + 7) // 8
        nb_lens[r] = nb
        if nb == 0:
            continue
        for u in range(nb):
            if u == nb - 1:
                bmax[r, u] = float("inf")
            else:
                bmax[r, u] = logits[r, u * 8 : min(L, (u + 1) * 8)].max()
    return bmax, nb_lens

def verify_exactness():
    print(f"GPU: {torch.cuda.get_device_name(device)}, SMs={SMS}", flush=True)
    print("=== 1. ACCURACY & EDGE-CASE VERIFICATION (g4split + g8_1x + g1) ===", flush=True)
    for page_tok in (32, 64):
        num_pages = 256
        kv = make_kv(num_pages, page_tok, seed=100 + page_tok)
        kv_qv = kv_cache_as_quant_view(kv, 128, False)

        cases = [
            ("B1_nn8_4K", 1, 8, None, [4089 + i for i in range(8)], False),
            ("B1_nn8_4K_flatbt", 1, 8, None, [4089 + i for i in range(8)], True),
            ("B1_nn1_4K", 1, 1, None, [4095], False),
            ("B2_nn8_4K", 2, 8, None, [4089 + i for i in range(8)] + [2041 + i for i in range(8)], False),
            ("B2_nn8_4K_flatbt", 2, 8, None, [4089 + i for i in range(8)] + [2041 + i for i in range(8)], True),
            ("B1_nn6_3K", 1, 6, None, [3067 + i for i in range(6)], False),
            ("B2_nn4_2K", 2, 4, None, [2045 + i for i in range(4)] + [1021 + i for i in range(4)], False),
            ("B1_nn2_edge", 1, 2, None, [137, 138], False),
            ("Adaptive_qsl_0_3_10", 2, 8, [0, 3, 10], [0, 7, 137, 511, 512, 513, 1024, 1025, 2048, 2055], False),
            ("Adaptive_qsl_flatbt", 2, 8, [0, 3, 10], [1, 8, 9, 511, 512, 513, 1024, 1025, 2048, 2055], True),
            ("All_zero_and_tiny", 2, 4, None, [0, 0, 0, 0, 0, 1, 8, 9], False),
        ]
        n_checked = 0
        for name, B, nn, qsl, lens_list, flat_bt in cases:
            M = len(lens_list)
            q = (torch.randn((M, 32, 128), device=device) * 0.5).to(torch.float8_e4m3fn)
            w = (torch.rand((M, 32), device=device, dtype=torch.float32) * 0.3 + 0.05).contiguous()
            lens = torch.tensor(lens_list, dtype=torch.int32, device=device)
            max_L = max(max(lens_list), 64)
            out_stride = ((max_L + 63) // 64) * 64
            max_nb = (out_stride + 7) // 8
            max_p = (out_stride + page_tok - 1) // page_tok

            bt_req = torch.empty((B, max_p), dtype=torch.int32, device=device)
            for b in range(B):
                bt_req[b] = torch.randperm(num_pages, device=device, dtype=torch.int32)[:max_p]

            bt_flat = torch.empty((M, max_p), dtype=torch.int32, device=device)
            if qsl is not None:
                for b in range(B):
                    bt_flat[qsl[b]:qsl[b+1]] = bt_req[b]
                qsl_t = torch.tensor(qsl, dtype=torch.int32, device=device)
            else:
                for b in range(B):
                    bt_flat[b*nn:(b+1)*nn] = bt_req[b]
                qsl_t = None

            bt_in = bt_flat if flat_bt else bt_req
            ref = ref_deepgemm_flat(q, kv_qv, page_tok, w, lens, bt_flat, out_stride)
            ref_bm, ref_nbl = ref_bmax(ref, lens, max_nb)

            mode_mwgs = [(1, 4), (1, 2)] if (nn == 1 and qsl is None) else [(1, 4), (1, 2), (1, 1), (2, 4), (2, 2)]
            for mode, mwg in mode_mwgs:
                for fuse in (False, True):
                    out = torch.full((M, out_stride), -999.0, dtype=torch.float32, device=device)
                    bm = torch.full((M, max_nb), -777.0, dtype=torch.float32, device=device) if fuse else None
                    nbl = torch.full((M,), -1, dtype=torch.int32, device=device) if fuse else None
                    hd.dense_mqa_logits(q, kv, w, lens, bt_in, nn, out, bm, nbl, qsl_t, mwg, mode, 0)
                    for r in range(M):
                        L = lens_list[r]
                        if L > 0:
                            diffs = int((out[r, :L].view(torch.int32) != ref[r, :L].view(torch.int32)).sum().item())
                            assert diffs == 0, f"FAIL {name} P={page_tok} mode={mode} mwg={mwg} fuse={fuse} r={r}: {diffs}!"
                        if fuse:
                            assert int(nbl[r].item()) == int(ref_nbl[r].item()), f"nb_len mismatch {name} r={r}"
                            nb = int(ref_nbl[r].item())
                            if nb > 0:
                                bm_diffs = int((bm[r, :nb].view(torch.int32) != ref_bm[r, :nb].view(torch.int32)).sum().item())
                                assert bm_diffs == 0, f"bmax bit diff {name} P={page_tok} mode={mode} mwg={mwg} r={r}: {bm_diffs}"
                    n_checked += 1
        print(f"  [PASS] page_tok={page_tok}: ALL {n_checked} variants 100% 0-BIT EXACT (logits + bmax + nb_lens)!", flush=True)

def bench_graph_cold(fn, flush_buf, iters=50, warmup=8):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
        flush_buf.add_(1)
        g.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush_buf.add_(1)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0)
    return statistics.median(times)

def benchmark_dense():
    print("\n=== 2. DENSE MQA LOGITS L2-COLD CUDAGRAPH BENCHMARK (192 MiB FLUSH) ===", flush=True)
    flush = torch.empty((48 * 1024 * 1024,), dtype=torch.int32, device=device)

    num_pages = 4200
    kv64 = make_kv(num_pages, 64, seed=1)
    kv32 = make_kv(num_pages, 32, seed=2)
    kv64_qv = kv_cache_as_quant_view(kv64, 128, False)
    kv32_qv = kv_cache_as_quant_view(kv32, 128, False)

    for cfg_name, B, nn in [("B=1 nn=8 (k=7)", 1, 8), ("B=2 nn=8 (M=16)", 2, 8)]:
        M = B * nn
        print(f"\n--- {cfg_name} ---", flush=True)
        for tag, page_tok, kv, kv_qv, div, max_len in [
            ("R2 (L2/L8/L14, P=32)", 32, kv32, kv32_qv, 2, 65536),
            ("R1 (L20, P=64)", 64, kv64, kv64_qv, 1, 131072),
        ]:
            print(f"  {tag}:", flush=True)
            if div == 1:
                print(f"    {'S':>6} | {'DG1(v35)':>8} {'DG4':>7} | {'g4s_4':>7} {'g4s_2':>7} {'g4s_1':>7} {'g8_4':>7} | {'g4s4+b':>7} {'g4s2+b':>7} {'g8_4+b':>7} | {'dDG1':>7}", flush=True)
            else:
                print(f"    {'S':>6} | {'DG1(v35)':>8} {'DG4':>7} | {'g4s_4':>7} {'g4s_2':>7} {'g4s_1':>7} {'g8_4':>7} | {'dDG1':>7}", flush=True)
            for S in (4096, 16384, 32768, 65536, 131072):
                Sc = S // div
                q = (torch.randn((M, 32, 128), device=device) * 0.5).to(torch.float8_e4m3fn)
                w = (torch.rand((M, 32), device=device, dtype=torch.float32) * 0.2 + 0.05).contiguous()
                lens = torch.tensor([Sc - (nn - 1) + (i % nn) for i in range(M)], dtype=torch.int32, device=device)
                n_pages = Sc // page_tok
                perm = torch.randperm(num_pages, device=device, dtype=torch.int32)
                bt_req = torch.stack([perm[b * n_pages : (b + 1) * n_pages] for b in range(B)])
                bt_flat = bt_req.repeat_interleave(nn, dim=0).contiguous()
                out = torch.empty((M, max_len), dtype=torch.float32, device=device)
                bmax = torch.empty((M, max_len // 8), dtype=torch.float32, device=device)
                nbl = torch.empty((M,), dtype=torch.int32, device=device)

                q1 = q.view(M, 1, 32, 128)
                qs1, w1 = mqa_logits_mx_inputs(q1, None, w, torch.float32)
                sl1 = lens.view(M, 1)
                sched1 = get_paged_mqa_logits_metadata(sl1, page_tok, SMS)
                t_dg1 = bench_graph_cold(lambda: fp8_fp4_paged_mqa_logits((q1, qs1), kv_qv, w1, sl1, bt_flat, sched1, max_model_len=max_len), flush)

                q4 = q.view(B * 2, 4, 32, 128)
                qs4, w4 = mqa_logits_mx_inputs(q4, None, w, torch.float32)
                sl4 = lens.view(B * 2, 4)
                bt4 = bt_req.repeat_interleave(2, dim=0).contiguous()
                sched4 = get_paged_mqa_logits_metadata(sl4, page_tok, SMS)
                t_dg4 = bench_graph_cold(lambda: fp8_fp4_paged_mqa_logits((q4, qs4), kv_qv, w4, sl4, bt4, sched4, max_model_len=max_len), flush)

                t_g4_4 = bench_graph_cold(lambda: hd.dense_mqa_logits(q, kv, w, lens, bt_req, nn, out, None, None, None, 4, 1, 0), flush)
                t_g4_2 = bench_graph_cold(lambda: hd.dense_mqa_logits(q, kv, w, lens, bt_req, nn, out, None, None, None, 2, 1, 0), flush)
                t_g4_1 = bench_graph_cold(lambda: hd.dense_mqa_logits(q, kv, w, lens, bt_req, nn, out, None, None, None, 1, 1, 0), flush)
                t_g8_4 = bench_graph_cold(lambda: hd.dense_mqa_logits(q, kv, w, lens, bt_req, nn, out, None, None, None, 4, 2, 0), flush)

                if div == 1:
                    t_g4_4b = bench_graph_cold(lambda: hd.dense_mqa_logits(q, kv, w, lens, bt_req, nn, out, bmax, nbl, None, 4, 1, 0), flush)
                    t_g4_2b = bench_graph_cold(lambda: hd.dense_mqa_logits(q, kv, w, lens, bt_req, nn, out, bmax, nbl, None, 2, 1, 0), flush)
                    t_g8_4b = bench_graph_cold(lambda: hd.dense_mqa_logits(q, kv, w, lens, bt_req, nn, out, bmax, nbl, None, 4, 2, 0), flush)
                    best = min(t_g4_4b, t_g4_2b, t_g8_4b)
                    print(f"    {S:6d} | {t_dg1:8.2f} {t_dg4:7.2f} | {t_g4_4:7.2f} {t_g4_2:7.2f} {t_g4_1:7.2f} {t_g8_4:7.2f} | {t_g4_4b:7.2f} {t_g4_2b:7.2f} {t_g8_4b:7.2f} | {t_dg1 - best:+7.2f}", flush=True)
                else:
                    best = min(t_g4_4, t_g4_2, t_g4_1, t_g8_4)
                    print(f"    {S:6d} | {t_dg1:8.2f} {t_dg4:7.2f} | {t_g4_4:7.2f} {t_g4_2:7.2f} {t_g4_1:7.2f} {t_g8_4:7.2f} | {t_dg1 - best:+7.2f}", flush=True)

if __name__ == "__main__":
    verify_exactness()
    benchmark_dense()

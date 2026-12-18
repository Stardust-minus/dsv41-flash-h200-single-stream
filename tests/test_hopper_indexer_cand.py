import importlib.util
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
BUILD_DIR = "/opt/ds-v41-opt/kernels/work/p2_head_idx/build"
os.makedirs(BUILD_DIR, exist_ok=True)

vllm_spec = importlib.util.find_spec("vllm")
dg_inc = str(Path(vllm_spec.origin).parent / "third_party" / "deep_gemm" / "include")

print("Compiling hopper_indexer_cand V2 (ZERO-PREP TMA+WGMMA + 0-spill 512t radix) ...", flush=True)
ext = load(
    name="hopper_indexer_cand",
    sources=["/opt/ds-v41-opt/kernels/work/p2_head_idx/hopper_indexer_cand.cu"],
    build_directory=BUILD_DIR,
    extra_include_paths=[dg_inc],
    extra_cuda_cflags=[
        "-O3",
        "-std=c++20",
        "-gencode=arch=compute_90a,code=sm_90a",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--ptxas-options=-v",
        "--diag-suppress=39,161,174,177,186,940",
    ],
    extra_cflags=["-O3", "-std=c++20"],
    verbose=True,
)
print("Built hopper_indexer_cand:", ext.__file__, flush=True)

device = torch.device("cuda:0")
torch.cuda.set_device(device)
flush_buf = torch.empty(192 * 1024 * 1024 // 4, dtype=torch.int32, device=device)

def bench_cold(fn, warmup=8, iters=55):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush_buf.zero_()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    times.sort()
    return times[len(times) // 2]

from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.mqa_logits import candidate_mqa_logits
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import decode_topk
from vllm.models.deepseek_v41.nvidia.specialized_decode.attention.candidate_topk import (
    select_candidate_blocks_cooperative,
)
from vllm.model_executor.layers.sparse_attn_indexer import kv_cache_as_quant_view
from vllm.utils.deep_gemm import (
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    mqa_logits_mx_inputs,
)
from vllm.v1.worker.workspace import init_workspace_manager

init_workspace_manager(device)

HEADS, HEAD_DIM = 32, 128
TOPK, CAND_K, CAND_BLOCK, PAGE_SIZE = 512, 2048, 8, 64
RECORD_BYTES = HEAD_DIM + 4
SMS = torch.cuda.get_device_properties(device).multi_processor_count

MAX_S, MAX_B = 131072, 8
MAX_PAGES = MAX_B * (MAX_S // PAGE_SIZE) + 16
kv_cache = torch.empty((MAX_PAGES, PAGE_SIZE * RECORD_BYTES), dtype=torch.uint8, device=device)
torch.manual_seed(7)
kv_cache[:, :PAGE_SIZE * HEAD_DIM].view(torch.float8_e4m3fn).copy_(
    torch.randn((MAX_PAGES, PAGE_SIZE * HEAD_DIM), device=device).clamp(-4, 4).to(torch.float8_e4m3fn)
)
kv_cache[:, PAGE_SIZE * HEAD_DIM:].view(torch.float32).uniform_(0.02, 0.15)
kv_cache_3d = kv_cache.view(MAX_PAGES, PAGE_SIZE, RECORD_BYTES)
dg_kv = kv_cache_as_quant_view(kv_cache_3d, HEAD_DIM, False)

bmax_ws = torch.empty((16, (MAX_S // CAND_BLOCK + 3) & ~3), dtype=torch.int32, device=device)

configs = [
    ("M=1 (B=1, next_n=1)", 1, 1),
    ("M=6 (B=1, next_n=6, DSpark k=5)", 1, 6),
    ("M=8 (B=2, next_n=4)", 2, 4),
    ("M=8 (B=8, next_n=1)", 8, 1),
]

for label, B, next_n in configs:
    M = B * next_n
    print(f"\n================ {label} ================", flush=True)
    print(f"{'S':>7} | {'sel_v35':>8} {'sel_H90':>8} {'sav':>7} | {'mqa_v35':>8} {'mqa_H90':>8} {'tk_v35':>7} {'tk_H90':>7} | {'1L_v35':>7} {'1L_H90':>7} {'1L_sav':>7} | {'STEP_v35':>8} {'STEP_H90':>8} {'SAV_STEP':>8} | {'EXACT'}", flush=True)
    for S in (4096, 16384, 32768, 65536, 131072):
        pages_per_req = S // PAGE_SIZE
        bt = torch.arange(B * pages_per_req, dtype=torch.int32, device=device).view(B, pages_per_req).contiguous()
        sl = torch.tensor([[S - next_n + 1 + j for j in range(next_n)] for _ in range(B)], dtype=torch.int32, device=device)
        row_lens = sl.reshape(-1).contiguous()
        q_src = torch.randn((M, HEADS, HEAD_DIM), device=device).clamp(-4, 4).to(torch.float8_e4m3fn).contiguous()
        w_src = torch.randn((M, HEADS), dtype=torch.float32, device=device).contiguous()
        q_cons = torch.randn((M, HEADS, HEAD_DIM), device=device).clamp(-4, 4).to(torch.float8_e4m3fn).contiguous()
        w_cons = torch.randn((M, HEADS), dtype=torch.float32, device=device).contiguous()

        if next_n in (1, 2, 4):
            dg_B, dg_nn, dg_bt, dg_sl = B, next_n, bt, sl
        else:
            dg_B, dg_nn, dg_bt, dg_sl = M, 1, bt.repeat_interleave(next_n, dim=0).contiguous(), row_lens.view(M, 1).contiguous()
        sched = get_paged_mqa_logits_metadata(dg_sl, PAGE_SIZE, SMS)
        qs_s, dw_s = mqa_logits_mx_inputs(q_src.view(dg_B, dg_nn, HEADS, HEAD_DIM), None, w_src, torch.float32)
        logits_src = fp8_fp4_paged_mqa_logits((q_src.view(dg_B, dg_nn, HEADS, HEAD_DIM), qs_s), dg_kv, dw_s, dg_sl, dg_bt, sched, max_model_len=S)

        cand_v35 = torch.empty((M, CAND_K), dtype=torch.int32, device=device)
        cand_h90 = torch.empty((M, CAND_K), dtype=torch.int32, device=device)
        select_candidate_blocks_cooperative(logits_src, row_lens, CAND_BLOCK, cand_v35)
        ext.select_candidate_blocks(logits_src, row_lens, cand_h90, bmax_ws, 0)
        torch.cuda.synchronize()

        # Verify Layer 20 candidate blocks 100% EXACT vs PyTorch ref!
        for r in range(M):
            L = int(row_lens[r])
            nb = (L + CAND_BLOCK - 1) // CAND_BLOCK
            lr = logits_src[r, :L]
            pad = nb * CAND_BLOCK - L
            if pad > 0:
                lr = torch.cat([lr, torch.full((pad,), float("-inf"), device=device)])
            bscores = lr.view(nb, CAND_BLOCK).max(dim=1).values
            bscores[nb - 1] = float("inf")
            if nb <= CAND_K:
                ref_set = set(torch.nonzero(bscores != float("-inf"), as_tuple=False).flatten().cpu().tolist())
            else:
                _, idx_ref = torch.topk(bscores, CAND_K, largest=True, sorted=True)
                ref_set = set(idx_ref.cpu().tolist())
            h90_list = [x for x in cand_h90[r].cpu().tolist() if x >= 0]
            assert h90_list == sorted(h90_list), "cand_h90 not ascending!"
            assert set(h90_list) == ref_set, f"Layer20 cand mismatch row={r} S={S}"

        # Reference consumer dense logits via DeepGEMM
        qs_c, dw_c = mqa_logits_mx_inputs(q_cons.view(dg_B, dg_nn, HEADS, HEAD_DIM), None, w_cons, torch.float32)
        logits_cons_dense = fp8_fp4_paged_mqa_logits((q_cons.view(dg_B, dg_nn, HEADS, HEAD_DIM), qs_c), dg_kv, dw_c, dg_sl, dg_bt, sched, max_model_len=S)

        comp_out = torch.empty((M, CAND_K * CAND_BLOCK), dtype=torch.float32, device=device)
        clen_h90 = torch.empty((M,), dtype=torch.int32, device=device)
        topk_h90 = torch.empty((M, TOPK), dtype=torch.int32, device=device)
        topk_v35 = torch.empty((M, TOPK), dtype=torch.int32, device=device)

        # Verify ZERO-PREP direct_cand_mqa_logits + compact_topk_remap on BOTH ascending cand_h90 AND unordered cand_v35!
        ext.direct_cand_mqa_logits(q_cons, kv_cache_3d, w_cons, row_lens, bt, next_n, cand_h90, comp_out, clen_h90, 0, 0)
        ext.compact_topk_remap(comp_out, clen_h90, cand_h90, topk_h90, row_lens, 0)
        torch.cuda.synchronize()

        total_bit_diffs = 0
        for r in range(M):
            L = int(row_lens[r])
            cl = int(clen_h90[r])
            cols = torch.arange(cl, device=device)
            blks = cand_h90[r, cols >> 3]
            pos = blks * CAND_BLOCK + (cols & 7)
            valid = (blks >= 0) & (pos < L)
            got = comp_out[r, :cl]
            ref = torch.where(valid, logits_cons_dense[r, pos.clamp(0, L - 1)], torch.tensor(float("-inf"), device=device))
            bdiff = (got.view(torch.int32) != ref.view(torch.int32)).sum().item()
            total_bit_diffs += bdiff

            ref_top = torch.topk(ref, min(TOPK, L), largest=True).indices
            ref_pos_set = set(pos[ref_top].cpu().tolist())
            got_pos_list = [x for x in topk_h90[r].cpu().tolist() if x >= 0]
            assert got_pos_list == sorted(got_pos_list), "topk_h90 not ascending!"
            assert set(got_pos_list) == ref_pos_set, f"Consumer top-512 mismatch row={r} S={S}: diff={len(ref_pos_set ^ set(got_pos_list))}"

        # Also test drop-in compatibility on unordered cand_v35: compare compact_topk_remap vs decode_topk on the SAME comp_out logits!
        ext.direct_cand_mqa_logits(q_cons, kv_cache_3d, w_cons, row_lens, bt, next_n, cand_v35, comp_out, clen_h90, 0, 0)
        ext.compact_topk_remap(comp_out, clen_h90, cand_v35, topk_h90, row_lens, 0)
        decode_topk(comp_out, clen_h90, topk_v35, 1, cand_v35, CAND_BLOCK, row_lens)
        torch.cuda.synchronize()
        for r in range(M):
            s1 = [x for x in topk_h90[r].cpu().tolist() if x >= 0]
            s2 = [x for x in topk_v35[r].cpu().tolist() if x >= 0]
            assert s1 == s2, f"Drop-in cand_v35 exact topk mismatch row={r} S={S}: diff={len(set(s1) ^ set(s2))}"

        # Restore cand_h90 output for fair timing
        ext.direct_cand_mqa_logits(q_cons, kv_cache_3d, w_cons, row_lens, bt, next_n, cand_h90, comp_out, clen_h90, 0, 0)
        cand_lg_v35, clen_v35 = candidate_mqa_logits(q_cons, None, kv_cache_3d, w_cons, row_lens, bt, next_n, cand_h90, CAND_BLOCK)
        torch.cuda.synchronize()

        # Benchmark L2-cold!
        t_sel_v35 = bench_cold(lambda: select_candidate_blocks_cooperative(logits_src, row_lens, CAND_BLOCK, cand_v35))
        t_sel_h90 = bench_cold(lambda: ext.select_candidate_blocks(logits_src, row_lens, cand_h90, bmax_ws, 0))

        t_mqa_v35 = bench_cold(lambda: candidate_mqa_logits(q_cons, None, kv_cache_3d, w_cons, row_lens, bt, next_n, cand_h90, CAND_BLOCK))
        t_mqa_h90 = bench_cold(lambda: ext.direct_cand_mqa_logits(q_cons, kv_cache_3d, w_cons, row_lens, bt, next_n, cand_h90, comp_out, clen_h90, 0, 0))

        t_tk_v35 = bench_cold(lambda: decode_topk(cand_lg_v35, clen_v35, topk_v35, 1, cand_h90, CAND_BLOCK, row_lens))
        t_tk_h90 = bench_cold(lambda: ext.compact_topk_remap(comp_out, clen_h90, cand_h90, topk_h90, row_lens, 0))

        one_v35 = t_mqa_v35 + t_tk_v35
        one_h90 = t_mqa_h90 + t_tk_h90
        step_v35 = t_sel_v35 + 4.0 * one_v35
        step_h90 = t_sel_h90 + 4.0 * one_h90
        exact_str = "0bit" if total_bit_diffs == 0 else f"bdiff={total_bit_diffs}"
        print(f"{S:7d} | {t_sel_v35:8.2f} {t_sel_h90:8.2f} {t_sel_v35-t_sel_h90:+7.2f} | {t_mqa_v35:8.2f} {t_mqa_h90:8.2f} {t_tk_v35:7.2f} {t_tk_h90:7.2f} | {one_v35:7.2f} {one_h90:7.2f} {one_v35-one_h90:+7.2f} | {step_v35:8.2f} {step_h90:8.2f} {step_v35-step_h90:+8.2f} | {exact_str}", flush=True)

import json
import os
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.cpp_extension import load

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
BUILD_DIR = "/opt/ds-v41-opt/kernels/work/p2_head_idx/build"
os.makedirs(BUILD_DIR, exist_ok=True)

print("Compiling hopper_lmhead_lossless12 V2 with --ptxas-options=-v ...", flush=True)
ext = load(
    name="hopper_lmhead_lossless12",
    sources=["/opt/ds-v41-opt/kernels/work/p2_head_idx/hopper_lmhead_lossless12.cu"],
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
print("Built extension:", ext.__file__, flush=True)

device = torch.device("cuda:0")
torch.cuda.set_device(device)
flush_buf = torch.empty(192 * 1024 * 1024 // 4, dtype=torch.int32, device=device)

def bench_cold(fn, warmup=8, iters=60):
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
    return times[len(times)//2]

# 0. Bare-metal HBM3e ld.v4 streaming ceiling on GPU 2!
print("\n[BARE-METAL HBM3e STREAMING CEILING ON GPU 2]")
for name, nbytes in [("TP4_12bit (248.2 MB)", 248_217_600), ("TP8_12bit (124.1 MB)", 124_108_800), ("TP4_BF16 (331.0 MB)", 330_956_800)]:
    buf = torch.empty(nbytes, dtype=torch.uint8, device=device)
    t_b = min(bench_cold(lambda bl=bl: ext.bench_hbm_stream(buf, bl), warmup=6, iters=40) for bl in (528, 1056))
    print(f"  {name:22s}: bare-metal ld_w_v4 = {t_b:6.2f} us  ({nbytes/(t_b*1e-6)/1e12:.2f} TB/s)", flush=True)
    del buf

# 1. Load real head.weight & prove 100% bit-exact decompression
SNAP = os.environ.get("DSV41_MODEL_PATH")  # local checkpoint dir; defaults to the HF cache
if not SNAP:
    from huggingface_hub import snapshot_download
    SNAP = snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash-1214", local_files_only=True)
with open(os.path.join(SNAP, "model.safetensors.index.json")) as f:
    idx = json.load(f)
shard_path = os.path.join(SNAP, idx["weight_map"]["head.weight"])
with safe_open(shard_path, framework="pt", device="cpu") as f:
    w_full = f.get_tensor("head.weight").to(device).contiguous()

packed_full, rp_full, cv_full, meta_full = ext.pack_lmhead_lossless12(w_full, -1)
N_full, K_full, exp_min_full, n_out_full = meta_full.tolist()
w_unpacked = ext.unpack_lmhead_lossless12(packed_full, rp_full, cv_full, N_full, K_full, exp_min_full)
bit_diffs = (w_full.view(torch.uint16) != w_unpacked.view(torch.uint16)).sum().item()
print(f"\n[BIT-EXACT PROOF - FULL 129280x5120] exp_min={exp_min_full}, outliers={n_out_full:,}, bit_diffs={bit_diffs}")
assert bit_diffs == 0
del packed_full, rp_full, cv_full, w_unpacked
torch.cuda.empty_cache()

def kl_div_logits(logits_test, logits_ref):
    p = F.softmax(logits_ref.float(), dim=-1)
    log_p = F.log_softmax(logits_ref.float(), dim=-1)
    log_q = F.log_softmax(logits_test.float(), dim=-1)
    return (p * (log_p - log_q)).sum(dim=-1).max().item()

VAR_DESC = {
    1:  "wn4 wk1 ns1 b2",
    2:  "wn4 wk1 ns1 b4",
    3:  "wn8 wk1 ns1 b2",
    4:  "wn2 wk1 ns1 b4",
    5:  "wn2 wk2 ns1 b2",
    6:  "wn2 wk2 ns1 b4",
    7:  "wn4 wk2 ns1 b2",
    8:  "wn1 wk2 ns2 b2",
    9:  "wn1 wk4 ns1 b2",
    10: "wn1 wk4 ns1 b4",
    11: "wn1 wk4 ns2 b2",
    12: "wn2 wk4 ns1 b2",
    13: "wn1 wk8 ns1 b2",
    14: "wn1 wk8 ns2 b2",
}

torch.manual_seed(42)

for tp, N in [(4, 32320), (8, 16160)]:
    w_shard = w_full[-N:].contiguous()
    pw, rp, cv, meta = ext.pack_lmhead_lossless12(w_shard, -1)
    _, K, emin, nout = meta.tolist()
    bf16_bytes = w_shard.numel() * 2
    comp_bytes = pw.numel() * pw.element_size() + rp.numel() * rp.element_size() + cv.numel() * cv.element_size()
    print(f"\n================ TP={tp} (N={N}, K={K}, worst-case last shard) ================")
    print(f"  BF16={bf16_bytes/1e6:.2f} MB -> Lossless12={comp_bytes/1e6:.2f} MB (-{100*(1-comp_bytes/bf16_bytes):.2f}%, outliers={nout:,})")

    xs = {m: torch.randn((m, K), dtype=torch.bfloat16, device=device) for m in (1, 2, 4, 7, 8, 16)}
    outs = {m: torch.empty((m, N), dtype=torch.bfloat16, device=device) for m in (1, 2, 4, 7, 8, 16)}

    print(f"\n  {'var':>3} {'desc':<15} | {'M=1':>7} {'M=4':>7} {'M=8':>7} {'M=16':>7} | {'BW@M4':>7} {'BW@M16':>7}")
    best_le8 = (1e9, 1)
    best_gt8 = (1e9, 1)
    for v in range(1, 15):
        ts = {}
        for m in (1, 4, 8, 16):
            ts[m] = bench_cold(
                lambda m=m, v=v: ext.lmhead_lossless12_gemv(xs[m], pw, rp, cv, N, emin, None, 1e-6, outs[m], v, False, 0),
                warmup=6, iters=45
            )
        bw4 = (comp_bytes + 4 * (K + N) * 2) / (ts[4] * 1e-6) / 1e12
        bw16 = (comp_bytes + 16 * (K + N) * 2) / (ts[16] * 1e-6) / 1e12
        print(f"  {v:3d} {VAR_DESC[v]:<15} | {ts[1]:7.2f} {ts[4]:7.2f} {ts[8]:7.2f} {ts[16]:7.2f} | {bw4:7.2f} {bw16:7.2f}", flush=True)
        if ts[4] < best_le8[0]:
            best_le8 = (ts[4], v)
        if ts[16] < best_gt8[0]:
            best_gt8 = (ts[16], v)

    v_le8, v_gt8 = best_le8[1], best_gt8[1]
    print(f"\n  WINNERS: M<=8 -> var={v_le8} ({VAR_DESC[v_le8]}, {best_le8[0]:.2f} us), M=9..16 -> var={v_gt8} ({VAR_DESC[v_gt8]}, {best_gt8[0]:.2f} us)")

    print(f"\n  {'M':>2} | {'cuBLAS(us)':>10} {'L12(us)':>8} {'Save(us)':>8} {'Speedup':>8} {'BW(TB/s)':>8} | {'max_err_f32':>11} {'cos_sim':>10} {'KL_vs_bf16':>11} {'top1':>5}")
    for m in (1, 2, 4, 7, 8, 16):
        x = xs[m]
        y_ref_f32 = x.float() @ w_shard.float().t()
        y_cublas = F.linear(x, w_shard)
        v = v_le8 if m <= 8 else v_gt8
        y_l12 = ext.lmhead_lossless12_gemv(x, pw, rp, cv, N, emin, None, 1e-6, outs[m], v, False, 0)
        torch.cuda.synchronize()
        max_err_f32 = (y_l12.float() - y_ref_f32).abs().max().item()
        cos = F.cosine_similarity(y_l12.float().flatten(), y_ref_f32.flatten(), dim=0).item()
        kl = kl_div_logits(y_l12, y_cublas)
        top1 = (y_l12.argmax(dim=-1) == y_cublas.argmax(dim=-1)).all().item()

        t_cb = bench_cold(lambda x=x: F.linear(x, w_shard), warmup=10, iters=65)
        t_l12 = bench_cold(lambda x=x, m=m, v=v: ext.lmhead_lossless12_gemv(x, pw, rp, cv, N, emin, None, 1e-6, outs[m], v, False, 0), warmup=10, iters=65)
        bw = (comp_bytes + m * (K + N) * 2) / (t_l12 * 1e-6) / 1e12
        print(f"  {m:2d} | {t_cb:10.2f} {t_l12:8.2f} {t_cb-t_l12:+8.2f} {t_cb/t_l12:7.2f}x {bw:8.2f} | {max_err_f32:11.5f} {cos:10.7f} {kl:11.2e} {str(top1):>5}", flush=True)

    # Check fused RMSNorm vs vLLM rms_norm + cuBLAS / L12
    norm_w = torch.randn((K,), dtype=torch.bfloat16, device=device)
    from vllm._custom_ops import rms_norm
    print(f"\n  [Fused RMSNorm + Lossless12 vs vLLM rms_norm + cuBLAS / L12 (TP={tp})]")
    for m in (4, 8):
        x = xs[m]
        x_norm = torch.empty_like(x)
        rms_norm(x_norm, x, norm_w, 1e-6)
        y_ref = F.linear(x_norm, w_shard)
        y_fused = ext.lmhead_lossless12_gemv(x, pw, rp, cv, N, emin, norm_w, 1e-6, outs[m], v_le8, False, 0)
        torch.cuda.synchronize()
        kl_f = kl_div_logits(y_fused, y_ref)
        cos_f = F.cosine_similarity(y_fused.float().flatten(), y_ref.float().flatten(), dim=0).item()
        t_sep_cb = bench_cold(lambda x=x: (rms_norm(x_norm, x, norm_w, 1e-6), F.linear(x_norm, w_shard)), warmup=8, iters=50)
        t_sep_l12 = bench_cold(lambda x=x, m=m: (rms_norm(x_norm, x, norm_w, 1e-6), ext.lmhead_lossless12_gemv(x_norm, pw, rp, cv, N, emin, None, 1e-6, outs[m], v_le8, False, 0)), warmup=8, iters=50)
        t_fus = bench_cold(lambda x=x, m=m: ext.lmhead_lossless12_gemv(x, pw, rp, cv, N, emin, norm_w, 1e-6, outs[m], v_le8, False, 0), warmup=8, iters=50)
        print(f"    M={m}: rms_norm+cuBLAS={t_sep_cb:.2f} us | rms_norm+L12={t_sep_l12:.2f} us | fused_L12={t_fus:.2f} us | cos={cos_f:.7f}, KL={kl_f:.2e}", flush=True)

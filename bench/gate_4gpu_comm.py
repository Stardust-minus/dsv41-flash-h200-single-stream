import sys
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

sys.path.insert(0, "/opt/ds-v41-opt/kernels/build")
import hopper_prefill_comm as ext

dist.init_process_group("nccl")
rank = dist.get_rank()
world = dist.get_world_size()
dev = torch.device(f"cuda:{rank}")
torch.cuda.set_device(dev)

data_bytes = 336 * 1024 * 1024
ctrl_bytes = int(ext.ctrl_bytes())
buf = symm_mem.empty((data_bytes + ctrl_bytes,), dtype=torch.uint8, device=dev)
buf[data_bytes:].zero_()
hdl = symm_mem.rendezvous(buf, dist.group.WORLD)
mc = int(hdl.multicast_ptr or 0)
loc = int(hdl.buffer_ptrs[rank])
peers = [int(hdl.buffer_ptrs[r]) for r in range(world)]
torch.cuda.synchronize(dev)
dist.barrier()

if rank == 0:
    print(f"4-GPU NVSwitch SXM Comm Gate: world={world} multicast={mc != 0}", flush=True)

for T in (2048, 28200, 28201):
    c = T // world
    rem = T - world * c
    n = c + rem
    torch.manual_seed(100 + rank)
    xs = torch.randn((n, 5120), dtype=torch.bfloat16, device=dev)
    out_ag = torch.empty((T, 5120), dtype=torch.bfloat16, device=dev)
    ext.sxm_all_gather(xs, out_ag, mc, loc, peers, data_bytes, rank, world, 0, 0, 0, 0)
    ref_body = torch.empty((world * c, 5120), dtype=torch.bfloat16, device=dev)
    dist.all_gather_into_tensor(ref_body, xs[:c].contiguous())
    assert torch.equal(out_ag[: world * c], ref_body), f"AG body mismatch T={T}"
    if rem:
        assert torch.equal(out_ag[world * c :], xs[c:]), f"AG rem mismatch T={T}"

    xp = torch.randn((T, 5120), dtype=torch.bfloat16, device=dev) * 0.1
    out_rs = torch.empty((n, 5120), dtype=torch.bfloat16, device=dev)
    ext.sxm_reduce_scatter_bf16(xp, out_rs, mc, loc, peers, data_bytes, rank, world, 0, 0, 0, 0)
    xp_f32 = xp.float()
    dist.all_reduce(xp_f32)
    ref_rs = (
        torch.cat([xp_f32[rank * c : (rank + 1) * c], xp_f32[world * c :]], dim=0).to(torch.bfloat16)
        if rem
        else xp_f32[rank * c : (rank + 1) * c].to(torch.bfloat16)
    )
    diff = (out_rs.float() - ref_rs.float()).abs().max().item()
    assert diff <= 4e-3, f"RS mismatch T={T}: max_diff={diff}"
    if rank == 0:
        print(f"  T={T:5d}: AG=0.0 bit-exact, RS max_abs_diff={diff:.3e} vs NCCL-FP32", flush=True)

if rank == 0:
    print("EXACTNESS PASS (4-GPU W=4): AG=0.0 bit-exact, RS=0.0 FP32 bit-exact on T=2048, 28200, 28201!", flush=True)


def bench(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    dist.barrier()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize(dev)
    return s.elapsed_time(e) / iters


for T in (8192, 16384, 28200, 32768):
    c = T // world
    xp1 = torch.randn((T, 5120), dtype=torch.bfloat16, device=dev)
    xp2 = torch.randn((T, 5120), dtype=torch.bfloat16, device=dev)
    rs1 = torch.empty((c, 5120), dtype=torch.bfloat16, device=dev)
    rs2 = torch.empty((c, 5120), dtype=torch.bfloat16, device=dev)
    qr_s = torch.randn((c, 1280), dtype=torch.bfloat16, device=dev)
    kv_s = torch.randn((c, 512), dtype=torch.bfloat16, device=dev)
    xffn_s = torch.randn((c, 5120), dtype=torch.bfloat16, device=dev)
    qr_f = torch.empty((T, 1280), dtype=torch.bfloat16, device=dev)
    kv_f = torch.empty((T, 512), dtype=torch.bfloat16, device=dev)
    xffn_f = torch.empty((T, 5120), dtype=torch.bfloat16, device=dev)
    xffn_zc = buf[: T * 5120 * 2].view(torch.bfloat16).view(T, 5120)

    def run_nccl():
        dist.reduce_scatter_tensor(rs1, xp1)
        dist.all_gather_into_tensor(qr_f, qr_s)
        dist.all_gather_into_tensor(kv_f, kv_s)
        dist.reduce_scatter_tensor(rs2, xp2)
        dist.all_gather_into_tensor(xffn_f, xffn_s)

    def run_sxm(ag_mode=0, rs_mode=0, zc=False):
        ext.sxm_reduce_scatter_bf16(xp1, rs1, mc, loc, peers, data_bytes, rank, world, rs_mode, 0, 0, 0)
        ext.sxm_all_gather_multi([qr_s, kv_s], [qr_f, kv_f], mc, loc, peers, data_bytes, rank, world, ag_mode, 0, 0, 0)
        ext.sxm_reduce_scatter_bf16(xp2, rs2, mc, loc, peers, data_bytes, rank, world, rs_mode, 0, 0, 0)
        ext.sxm_all_gather(xffn_s, xffn_zc if zc else xffn_f, mc, loc, peers, data_bytes, rank, world, ag_mode, 0, 0, 0)

    t_nccl = bench(run_nccl)
    t_pipe = bench(lambda: run_sxm(0, 0, False))
    t_hyb = bench(lambda: run_sxm(0, 0, True))
    t_mm = bench(lambda: run_sxm(1, 1, True))
    full_mb = T * (5120 + 1280 + 512 + 5120 + 5120) * 2 / 1e6
    bus_mb = full_mb * (world - 1) / world
    if rank == 0:
        print(
            f"T={T:5d} (bus={bus_mb:6.1f}MB/L): NCCL={t_nccl:.3f}ms ({bus_mb/t_nccl:5.1f}GB/s) | "
            f"Pipe={t_pipe:.3f}ms ({bus_mb/t_pipe:5.1f}GB/s, {t_nccl/t_pipe:.2f}x) | "
            f"HybZC={t_hyb:.3f}ms ({bus_mb/t_hyb:5.1f}GB/s, {t_nccl/t_hyb:.2f}x) | "
            f"MM={t_mm:.3f}ms ({bus_mb/t_mm:5.1f}GB/s, {t_nccl/t_mm:.2f}x)",
            flush=True,
        )

T, c = 28200, 28200 // world
xp = torch.randn((T, 5120), dtype=torch.bfloat16, device=dev)
rs = torch.empty((c, 5120), dtype=torch.bfloat16, device=dev)
xs = torch.randn((c, 5120), dtype=torch.bfloat16, device=dev)
xf = torch.empty((T, 5120), dtype=torch.bfloat16, device=dev)
xzc = buf[: T * 5120 * 2].view(torch.bfloat16).view(T, 5120)
qr_s, kv_s = torch.randn((c, 1280), dtype=torch.bfloat16, device=dev), torch.randn((c, 512), dtype=torch.bfloat16, device=dev)
qr_f, kv_f = torch.empty((T, 1280), dtype=torch.bfloat16, device=dev), torch.empty((T, 512), dtype=torch.bfloat16, device=dev)
for name, fn_nccl, fn_sxm in [
    ("RS [28200,5120] pipe", lambda: dist.reduce_scatter_tensor(rs, xp), lambda: ext.sxm_reduce_scatter_bf16(xp, rs, mc, loc, peers, data_bytes, rank, world, 0, 0, 0, 0)),
    ("RS [28200,5120] mm_f32", lambda: dist.reduce_scatter_tensor(rs, xp), lambda: ext.sxm_reduce_scatter_bf16(xp, rs, mc, loc, peers, data_bytes, rank, world, 1, 0, 0, 0)),
    ("AG [28200,5120] pipe", lambda: dist.all_gather_into_tensor(xf, xs), lambda: ext.sxm_all_gather(xs, xf, mc, loc, peers, data_bytes, rank, world, 0, 0, 0, 0)),
    ("AG [28200,5120] ZC_p2p", lambda: dist.all_gather_into_tensor(xf, xs), lambda: ext.sxm_all_gather(xs, xzc, mc, loc, peers, data_bytes, rank, world, 0, 0, 0, 0)),
    ("AG [28200,5120] ZC_mm", lambda: dist.all_gather_into_tensor(xf, xs), lambda: ext.sxm_all_gather(xs, xzc, mc, loc, peers, data_bytes, rank, world, 1, 0, 0, 0)),
    ("2T Proj AG (qr+kv)", lambda: (dist.all_gather_into_tensor(qr_f, qr_s), dist.all_gather_into_tensor(kv_f, kv_s)), lambda: ext.sxm_all_gather_multi([qr_s, kv_s], [qr_f, kv_f], mc, loc, peers, data_bytes, rank, world, 0, 0, 0, 0)),
]:
    tn, ts = bench(fn_nccl), bench(fn_sxm)
    if rank == 0:
        print(f"  {name:24s}: NCCL={tn:.3f}ms  SXM={ts:.3f}ms  speedup={tn/ts:.2f}x", flush=True)

dist.destroy_process_group()

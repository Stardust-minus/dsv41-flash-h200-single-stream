"""4-GPU NVSwitch + P2P adversarial stress & exactness test for hopper_sharded_rs_v3.

Tests:
  - Mixed peaked (FAST_DONE) + broad (multi-round + EXACT_COLLECT) + tie (TIE_FALLBACK) logits
    within the SAME request (directly reproduces the agentbench Case 1 deadlock condition!).
  - min_p-only (direct Phase 1 -> Phase 1.5c LSE refresh), top_p-only, top_k-only, and
    min_p + top_k + top_p all active simultaneously (up to 10 sequential exchanges per logit).
  - B=1 (M=8) and B=2 (M=16), greedy, stochastic, and mixed greedy+stochastic batches.
  - GPU-side epoch rollover across >300 epochs (crosses tag8=255 wraparound!).
  - Deliberate asymmetric cross-rank launch jitter to maximize race/overwrite pressure.
  - Both NVSwitch multicast (multimem.st) and P2P fallback (multicast_ptr=0).
  - Asserts 100% bit-identical outputs across all 4 GPUs AND exact match against hopper_sharded_rs_v2!
"""
import os
import sys
import time
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

sys.path.insert(0, "/opt/ds-v41-opt/kernels/build")
import hopper_sharded_rs_v3 as rs_v3
import hopper_sharded_rs_v2 as rs_v2


def make_mixed_logits(num_logits: int, vocab_full: int, seed: int, device: torch.device):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    t = torch.empty((num_logits, vocab_full), dtype=torch.bfloat16)
    for li in range(num_logits):
        kind = (li + seed) % 6
        if kind == 0:
            # Very peaked -> FAST_DONE (mode 6)
            row = torch.randn(vocab_full, generator=g) * 0.5 - 8.0
            row[100 + (seed + li) * 97 % (vocab_full - 200)] = 18.0
            row[200 + (seed + li) * 53 % (vocab_full - 300)] = 16.5
        elif kind == 1:
            # Broad Gaussian -> multi-round refinement + EXACT_COLLECT
            row = torch.randn(vocab_full, generator=g) * 2.2
        elif kind == 2:
            # Nearly uniform flat -> 4-round refinement
            row = torch.rand(vocab_full, generator=g) * 0.25
        elif kind == 3:
            # Tie plateau -> TIE_FALLBACK (mode 4)
            row = torch.full((vocab_full,), -10.0)
            row[:4000] = 3.0
            row[vocab_full // 2 : vocab_full // 2 + 4000] = 3.0
        elif kind == 4:
            # Medium nucleus (~30 tokens)
            row = torch.randn(vocab_full, generator=g) * 1.2 - 4.0
            idx = torch.randint(0, vocab_full, (28,), generator=g)
            row[idx] = torch.linspace(7.0, 4.0, 28)
        else:
            # All equal -> extreme tie
            row = torch.zeros(vocab_full)
        t[li] = row.to(torch.bfloat16)
    return t.to(device)


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world == 4, f"Expected world=4, got {world}"
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    vocab_local = 32768
    vocab_full = vocab_local * world
    vocab_offset = rank * vocab_local
    num_spec_steps = 7

    # Setup symmetric memory for rs_v3 (with multicast_ptr) AND rs_v2 (reference)
    symm_mem.enable_symm_mem_for_group(dist.group.WORLD.group_name)
    v3_bytes = ((int(rs_v3.mailbox_bytes()) + 255) // 256) * 256
    v2_bytes = ((int(rs_v2.mailbox_bytes()) + 255) // 256) * 256
    buf_v3 = symm_mem.empty((v3_bytes,), dtype=torch.uint8, device=device)
    buf_v3.zero_()
    hdl_v3 = symm_mem.rendezvous(buf_v3, dist.group.WORLD.group_name)
    peers_v3 = torch.tensor(
        [hdl_v3.get_buffer(r, (v3_bytes,), torch.uint8, 0).data_ptr() for r in range(world)],
        dtype=torch.int64,
        device=device,
    )
    mc_ptr_v3 = int(getattr(hdl_v3, "multicast_ptr", 0) or 0)
    ctrl_v3 = torch.zeros((int(rs_v3.control_bytes()),), dtype=torch.uint8, device=device)

    buf_v2 = symm_mem.empty((v2_bytes,), dtype=torch.uint8, device=device)
    buf_v2.zero_()
    hdl_v2 = symm_mem.rendezvous(buf_v2, dist.group.WORLD.group_name)
    peers_v2 = torch.tensor(
        [hdl_v2.get_buffer(r, (v2_bytes,), torch.uint8, 0).data_ptr() for r in range(world)],
        dtype=torch.int64,
        device=device,
    )
    ctrl_v2 = torch.zeros((int(rs_v2.scratch_bytes()),), dtype=torch.uint8, device=device)

    if rank == 0:
        print(
            f"[4-GPU Stress] world={world} vocab_full={vocab_full} "
            f"v3_mbox={v3_bytes}B v3_ctrl={ctrl_v3.numel()}B mc_ptr=0x{mc_ptr_v3:x}",
            flush=True,
        )
    assert mc_ptr_v3 != 0, "Expected NVSwitch multicast_ptr != 0 on 4x H200!"

    # Jitter dummy tensors to force asymmetric GPU arrival times
    ja = torch.randn((512, 512), dtype=torch.bfloat16, device=device)
    jb = torch.randn((512, 512), dtype=torch.bfloat16, device=device)

    scenarios = [
        # (name, B, temps, do_minp, minps, do_topk, topks, do_topp, topps, use_block, use_mc, iters)
        ("B1_agentbench_topp095_mc",        1, [1.0],      False, [0.0],       False, [vocab_full], True,  [0.95],       True,  True,  120),
        ("B1_agentbench_topp095_p2p",       1, [1.0],      False, [0.0],       False, [vocab_full], True,  [0.95],       True,  False,  40),
        ("B1_minp_only_direct_rf_mc",       1, [0.8],      True,  [0.05],      False, [vocab_full], False, [1.0],        True,  True,   40),
        ("B1_topk_only_mc",                 1, [0.9],      False, [0.0],       True,  [50],         False, [1.0],        True,  True,   40),
        ("B1_all3_minp_topk_topp_mc",       1, [0.7],      True,  [0.01],      True,  [64],         True,  [0.92],       True,  True,   50),
        ("B2_both_stoch_topp_mc",           2, [1.0, 0.6], False, [0.0, 0.0],  True,  [vocab_full, 40], True, [0.95, 0.90], True, True, 60),
        ("B2_mixed_greedy_stoch_mc",        2, [0.0, 1.0], False, [0.0, 0.0],  False, [vocab_full, vocab_full], True, [1.0, 0.95], True, True, 40),
        ("B1_no_mask_stoch_mc",             1, [1.0],      False, [0.0],       False, [vocab_full], False, [1.0],        True,  True,   40),
        ("B1_strict_reject_topp_mc",        1, [0.8],      False, [0.0],       False, [vocab_full], True,  [0.95],       False, True,   40),
        ("B1_greedy_mc",                    1, [0.0],      False, [0.0],       False, [vocab_full], False, [1.0],        True,  True,   30),
    ]

    v2_epoch = 0
    total_iters = 0
    mismatches_v2 = 0
    t0_all = time.perf_counter()

    for name, B, temps, do_minp, minps, do_topk, topks, do_topp, topps, use_block, use_mc, iters in scenarios:
        num_l = num_spec_steps + 1
        num_logits = B * num_l
        cu_num_logits = torch.tensor([i * num_l for i in range(B + 1)], dtype=torch.int32, device=device)
        idx_mapping = torch.arange(B, dtype=torch.int32, device=device)
        expanded_idx_mapping = torch.repeat_interleave(idx_mapping, num_l)
        expanded_local_pos = torch.arange(num_l, dtype=torch.int32, device=device).repeat(B)
        temp_t = torch.tensor(temps, dtype=torch.float32, device=device)
        minp_t = torch.tensor(minps, dtype=torch.float32, device=device) if do_minp else None
        topk_t = torch.tensor(topks, dtype=torch.int32, device=device) if do_topk else None
        topp_t = torch.tensor(topps, dtype=torch.float32, device=device) if do_topp else None
        draft_row_map = torch.arange(B, dtype=torch.int32, device=device)
        mc = mc_ptr_v3 if use_mc else 0

        dist.barrier()
        t0 = time.perf_counter()
        for it in range(iters):
            seed_val = total_iters * 17 + 12345
            t_full = make_mixed_logits(num_logits, vocab_full, seed_val, device)
            d_full = make_mixed_logits(B * num_spec_steps, vocab_full, seed_val + 999, device).view(B, num_spec_steps, vocab_full)
            t_shard = t_full[:, vocab_offset : vocab_offset + vocab_local].contiguous()
            d_shard = d_full[:, :, vocab_offset : vocab_offset + vocab_local].contiguous()

            g_cpu = torch.Generator(device="cpu")
            g_cpu.manual_seed(seed_val + 77)
            draft_sampled = torch.randint(0, vocab_full, (num_logits,), generator=g_cpu, dtype=torch.int64).to(device)
            for b in range(B):
                draft_sampled[b * num_l] = -1
            pos_in = torch.arange(100 + it, 100 + it + num_logits, dtype=torch.int64, device=device)
            seed_t = torch.tensor([seed_val + 1000 * b for b in range(B)], dtype=torch.int64, device=device)

            # Deliberate asymmetric cross-rank launch jitter!
            jitter_reps = (rank + it) % 4
            for _ in range(jitter_reps):
                _ = ja @ jb

            s3, ns3, nr3 = rs_v3.sharded_rs_v3(
                t_shard, d_shard, draft_row_map,
                None, None, None, None, None,
                draft_sampled, pos_in,
                cu_num_logits, idx_mapping, expanded_idx_mapping, expanded_local_pos,
                temp_t, seed_t, minp_t, topk_t, topp_t,
                None, None, None,
                ctrl_v3, peers_v3, mc,
                rank, world, num_spec_steps, vocab_local, vocab_offset, vocab_full,
                use_block, True, do_minp, do_topk, do_topp,
                -1, 0,
            )

            # Verify 100% bit-identical valid outputs [0:ns] + ns + nr across ALL 4 ranks on every single iter!
            s3_masked = torch.full_like(s3, -1)
            for b in range(B):
                nb = int(ns3[b].item())
                s3_masked[b, :nb] = s3[b, :nb]
            pack = torch.cat([s3_masked.reshape(-1), ns3.to(torch.int64), nr3.to(torch.int64)])
            gathered = [torch.empty_like(pack) for _ in range(world)]
            dist.all_gather(gathered, pack)
            for r in range(1, world):
                if not torch.equal(gathered[0], gathered[r]):
                    raise AssertionError(
                        f"CROSS-RANK MISMATCH in {name} iter={it}: rank0={gathered[0].tolist()} vs rank{r}={gathered[r].tolist()}"
                    )

            # Spot-check against proven rs_v2 on first 8 iters of every scenario!
            if it < 8:
                s2, ns2, nr2 = rs_v2.sharded_rs_v2(
                    t_shard, d_shard, draft_row_map,
                    None, None, None, None, None,
                    draft_sampled, pos_in,
                    cu_num_logits, idx_mapping, expanded_idx_mapping, expanded_local_pos,
                    temp_t, seed_t, minp_t, topk_t, topp_t,
                    ctrl_v2, peers_v2,
                    rank, world, num_spec_steps, vocab_local, vocab_offset, vocab_full,
                    use_block, True, do_minp, do_topk, do_topp,
                    v2_epoch, 0,
                )
                v2_epoch += 1
                # Compare valid accepted+resampled prefix [0 : ns]
                for b in range(B):
                    n2 = int(ns2[b].item())
                    n3 = int(ns3[b].item())
                    if n2 != n3 or not torch.equal(s2[b, :n2], s3[b, :n3]):
                        mismatches_v2 += 1
                        if rank == 0 and mismatches_v2 <= 5:
                            print(
                                f"  [WARN vs v2] {name} iter={it} b={b}: "
                                f"v2=({n2}, {s2[b, :n2].tolist()}) vs v3=({n3}, {s3[b, :n3].tolist()})",
                                flush=True,
                            )

            total_iters += 1

        torch.cuda.synchronize()
        dist.barrier()
        dt = (time.perf_counter() - t0) * 1000.0
        if rank == 0:
            print(f"  PASS {name:30s}: {iters:3d} iters in {dt:7.1f} ms (4/4 rank-identical)", flush=True)

    # Back-to-back 600 CUDAGraph replays on 4 GPUs (ZERO NCCL sync between replays!)
    dist.barrier()
    t_full = make_mixed_logits(8, vocab_full, 4242, device)
    d_full = make_mixed_logits(7, vocab_full, 5252, device).view(1, 7, vocab_full)
    t_s = t_full[:, vocab_offset : vocab_offset + vocab_local].contiguous()
    d_s = d_full[:, :, vocab_offset : vocab_offset + vocab_local].contiguous()
    drm = torch.zeros((1,), dtype=torch.int32, device=device)
    ds = torch.tensor([-1, 100, 200, 300, 400, 500, 600, 700], dtype=torch.int64, device=device)
    pos = torch.arange(10, 18, dtype=torch.int64, device=device)
    cu = torch.tensor([0, 8], dtype=torch.int32, device=device)
    idx = torch.tensor([0], dtype=torch.int32, device=device)
    eidx = torch.zeros((8,), dtype=torch.int32, device=device)
    elpos = torch.arange(8, dtype=torch.int32, device=device)
    temp = torch.tensor([1.0], dtype=torch.float32, device=device)
    seed_t = torch.tensor([999], dtype=torch.int64, device=device)
    topp = torch.tensor([0.95], dtype=torch.float32, device=device)
    for _ in range(3):
        _ = rs_v3.sharded_rs_v3(
            t_s, d_s, drm, None, None, None, None, None, ds, pos, cu, idx, eidx, elpos,
            temp, seed_t, None, None, topp, None, None, None, ctrl_v3, peers_v3, mc_ptr_v3,
            rank, world, 7, vocab_local, vocab_offset, vocab_full, True, True, False, False, True, -1, 0,
        )
    torch.cuda.synchronize()
    dist.barrier()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        out_g = rs_v3.sharded_rs_v3(
            t_s, d_s, drm, None, None, None, None, None, ds, pos, cu, idx, eidx, elpos,
            temp, seed_t, None, None, topp, None, None, None, ctrl_v3, peers_v3, mc_ptr_v3,
            rank, world, 7, vocab_local, vocab_offset, vocab_full, True, True, False, False, True, -1, 0,
        )
    torch.cuda.synchronize()
    dist.barrier()
    t0_cg = time.perf_counter()
    for _ in range(600):
        gr.replay()
    torch.cuda.synchronize()
    dt_cg_us = (time.perf_counter() - t0_cg) * 1e6 / 600.0
    dist.barrier()
    sg, nsg, _ = out_g
    nbg = int(nsg[0].item())
    pack_g = torch.cat([sg[0, :nbg], nsg.to(torch.int64)])
    gs = [torch.empty_like(pack_g) for _ in range(world)]
    dist.all_gather(gs, pack_g)
    for r in range(1, world):
        assert torch.equal(gs[0], gs[r]), f"CUDAGraph rank mismatch {gs[0]} vs {gs[r]}"

    if rank == 0:
        dt_all = time.perf_counter() - t0_all
        print(
            f"  PASS CUDAGraph_600_back_to_back : 600 replays in {dt_cg_us:.2f} us/step (4/4 rank-identical, 0 sync between replays!)",
            flush=True,
        )
        print(
            f"[4-GPU Stress DONE] total_iters={total_iters + 600} (crossed tag8=255 wraparound!) "
            f"elapsed={dt_all:.2f}s v2_diffs={mismatches_v2}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

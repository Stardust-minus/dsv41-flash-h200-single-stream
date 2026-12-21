# Engineering Lessons Learned on Hopper (H200 SM90a)

This document records the hard-won hardware findings, dead-ends, and roofline math from optimizing DeepSeek-V4.1-Flash on H200 SXM so other engineers do not have to rediscover them.

---

## 1. Why Standalone High-Occupancy Kernels + Super-PDL Beat Full-Layer Megakernels (Under Lossless W4A16)

We built and profiled three generations of megakernels:
1. **Megakernel v1 (`kernels/hopper_megakernel.cu`)**: 396-CTA 13-stage monolithic layer kernel. Ran 0-NaN end-to-end on TP=4 at **`7.48 ms/step`** vs `5.04 ms` Super-PDL (`+2.44 ms` slower) due to 11× `grid_barrier()` per layer (`+16.5 µs/L`) and locked uniform occupancy.
2. **Megakernel v2 full-layer prototype (`kernels/experimental/hopper_mega_v2_proto.cu`)**: 132 CTA × 207 KB SMEM, `setmaxnreg 208/88`, **0 `grid_barrier()`, 0 `ld.acquire`, 0 spills**. Still lost at **`152.0 vs 105.4 µs/L` (`+46.6 µs/L`)** on TP=4 (`M=8, u=23`).
3. **Half-fused Target kernel (`kernels/experimental/hopper_mega_attn_v2.cu`)**: Stripped MoE back out to standalone Humming V4, kept Attn + mHC + Router in 132 CTA × 180 KB SMEM. Single-GPU (`COMM=0`) measured **`117.70 vs 105.58 µs/L` (`+12.11 µs/L`)**.

### Four Root Causes
1. **Lossless W4A16 MXFP4 unpacking needs high warp occupancy**: Hopper SM90a lacks native FP4 Tensor Cores. Our standalone `hopper_mxfp4_moe_v4.cu` achieves **`39.95 µs/L` (`M=8, u=23`, beating Marlin `41.70 µs/L`)** by packing **24–30 warps/SM (`63–80 regs`)** to hide `MXFP4→E4M3→FP16` ALU latency. Inside a `1 CTA/SM` (`8–9 warps/SM`) megakernel, MoE regressed from `47.8 → 73.5 µs/L` (`+25.7 µs/L`). (By contrast, `ds41h`'s `c1mega_s8mc_k7.cu` fits MoE into `1 CTA/SM` only by enabling **lossy W4A8 `QGMMA`** at ~2.1× KL drift — and still runs `7.8 ms/step` vs our `4.71 ms/step`.)
2. **128 KB L1 Instruction Cache thrashing**: Full-layer `.text` hit `340 KB`; even half-fused `hopper_mega_attn_v2` hit `185 KB`. Router+Top6 alone slowed by **`+3.8 µs/L`** vs its `18 KB` standalone kernel.
3. **Loss of per-op specialization & multi-stream overlap**: Standalone SparseMLA uses **2-CTA Cluster DSMEM** (`-3.2 µs/L`), while standalone mHC (`97.5%–99.9%` overlap) and Shared Experts (`96.3%` overlap) run concurrently on side streams. A `1 CTA/SM` full-grid kernel serializes Shared Experts (`+6–8 µs/L`) and drops Cluster DSMEM.
4. **CUDA Graph + Hopper PDL already capture most launch-elimination gains**: With Full CUDA Graph + `griddepcontrol.launch_dependents`, inter-kernel launch bubbles drop to sub-microsecond levels, so the `~10–13 µs/L` saved by fusing AR#1/AR#2 is canceled out by the `+11.0 µs/L` (`3.2 + 4.0 + 3.8`) single-GPU penalty.

**Takeaway**: On H200 SXM with lossless W4A16, **scoped persistent kernels win big** (`hopper_sharded_rs_v3` `-16..24 µs`, `hopper_dtail_v1` SMEM-resident `markov_w2`), while 40-layer Target layers perform best as **specialized high-occupancy kernels chained via CUDA Graph + PDL + side-stream overlap**.

---

## 2. Roofline Breakdown of TP=4 `4.71 ms/step` (Why Global HBM BW Utilization Is ~35%)

At `TP=4, k=7 (M=8)` with real measured `u = 22.64` unique routed experts/layer:
* **Routed MoE (40L)**: `4.70 MB × 22.64 × 40 = 4.26 GB` → Humming V4 runs `~1.60 ms` (`~2.71 TB/s`; hits `3.39 TB/s = 79%` of `4.28 TB/s` measured HBM ceiling at `u=64`).
* **Attn Dense GEMVs (40L × 4 tiny kernels)**: `1.54 GB` total (`wq_a+wkv 9.2 MB`, `wq_b 10.5 MB`, `wo_a 8.4 MB`, `wo_b 10.5 MB`) → `~0.95 ms` (`~1.6 TB/s`, heavily wave-tail bound).
* **Shared / Router / mHC / 12-bit `lm_head` / Draft / KV**: `~1.2 GB` → `~0.90 ms`.
* **Pure latency / zero-HBM-BW ops**: 80+ NVSwitch AllReduces (`~3–4 µs` each), 40L SparseMLA + 8L Indexer, RS V3, host/Python dispatch → `~1.25 ms`.
* **Total**: `~7.0 GB / 4.28 TB/s = 1.64 ms` theoretical HBM floor vs `4.71 ms` actual (`~1.49 TB/s ≈ 35%` global effective HBM BW).

### Why Alternative 4-GPU Parallelisms Lose at `c=1`
* **PP=4** (4 cross-GPU hops): Only 1 GPU active at a time (`4.28 TB/s` instead of `17.1 TB/s`) → `~22 GB / 4.28 TB/s = 5.14 ms` HBM floor alone (slower than TP=4).
* **Replicated Attention** (drops 40 AR#2 calls): Adds `+3.5 GB` weight reads/GPU (`~+0.8 ms`) to save `40 × 3.4 µs = 0.14 ms`.
* **EP=4** (96 full `18.8 MB` experts/GPU): Throwing `u=23` experts randomly across 4 GPUs yields an expected straggler load of `~8.7` full experts (`164 MB` vs `108 MB` balanced on TP=4) — **+52% more HBM bytes on the bottleneck GPU** every layer.

### Verified Tier 1 + Tier 2 Seam & GEMV Gains (`4.714 → 4.561 ms/step`, `-153 µs`)
1. **Tier 1 Seam & PDL Fusion (`4.714 → 4.592 ms/step`, `-122 µs`)**: Wired `prepare_target_step_fused` + `fused_multi_group_decode_meta` (replacing 12-stream `_forked_build` + unused DeepGEMM scheduler inside `meta_cg`), inlined `num_drafted/verified` inside `rs_sharded_v3`, deferred `post_update` behind `dflash_prep`, and enabled `HOPPER_NO_PUB` cleanly.
2. **Tier 2 Zero-L2-Pollution GEMV V7 / Split-K4 (`4.592 → 4.561 ms/step`, `-31 µs` on `code1x32`, `-101 µs` on `rand1` → `4.425 ms`)**:
   * **Wins kept**: `wqa_wkv` N32 Split-K=4 (`PRE_L2=0`) + fused `q_kv_rmsnorm_v4_insert_splitk4_pdl` (`43×/step`, also removes `mhc_proj` Wave-2 collision), rolling `PIPE=5` 128-thread `wq_b+QRoPE` & `indexer.wq_b` (`-18 µs`), upfront 5-load `shared_w13`/`ctx_wkv` (`-19 µs`), and 128-thread `uint2` `finalize_topk_add_quad_kernel`.
   * **Measured negative findings (reverted)**:
     * `prefetch.global.L2` (`PRE_L2 > 0`) on stream-once dense attention weights beat V6 in isolated GPU-0 micro-benchmarks, but **regressed `+60 µs` live** by thrashing ~38 MB/layer through the 50–60 MiB L2 and evicting KV cache (`SparseMLA +25 µs`) & shared MoE experts (`MoE +80 µs`). Always keep `PRE_L2=0` with `ld.global.nc.L1::no_allocate.L2::256B` on stream-once weights.
     * Doubling `wq_b_RoPE` threads (`256 thr/CTA` vs `128 thr/CTA`) saturated all SMs and starved concurrent `mHC_sinkhorn` (`+61 µs`).
     * Folding `prescale_x_pack` into `router_topk` saved `-17.5 µs` on `prescale` but forced `w13` to disable `PREFETCH_BEFORE_WAIT` (`+28.5 µs`, net `-11 µs` slower).
     * Never use `ld.global.nc` on dynamic activations `x` written by a preceding PDL / multicast (`LamportMHC`) kernel — non-coherent read-only cache loads are undefined on modified buffers and cause silent stale/NaN reads starting at the first `LamportMHC -> GEMV` PDL seam (L02). Always use coherent `ld.global` for activations.
3. **Remaining Lossless Headroom on TP=4**: W4A8 QGMMA on the **3-layer Draft model only** (100% mathematically lossless via rejection sampling, `~50–80 µs`), Target MoE `pub=True` fusion, and C++ / async double-buffered step loop (`~100–200 µs`).

---

## 3. Five Critical Hopper SM90a Hardware Pitfalls

1. **H200 L2 is 60 MiB split into two 30 MiB partitions (66 + 66 SMs)**: Measured with [bench/l2part.cu](bench/l2part.cu): local partition latency `146 ns`, cross-partition `189 ns` (`1.3×`, and replicates data into the local half), cold HBM `337 ns`; persistent single-CTA-per-SM read BW is `8.3–8.7 TB/s` (`≤48 MB`) vs **`4.28 TB/s`** HBM (`192 MB`). Any L2 weight prefetch must be issued by the **same SM / same partition** that will consume the tile — side-stream prefetch from a random SM lands in the wrong partition.
2. **Never spin-poll with `ld.acquire.sys`**: `nvcc -arch=sm_90a` compiles `while (ld.acquire.sys != tag)` into `LDG.E.STRONG.SYS + CCTL.IVALL` inside the loop, flushing the entire SM's L1 cache on every iteration. Always poll with **`ld.relaxed.sys`** and emit a single **`fence.acq_rel.sys`** after the loop exits.
3. **Always fence cross-proxy shared memory (`fence.proxy.async.shared::cta`)**: When TMA / `cp.async.bulk` writes SMEM that is read by normal `ld.shared` / `ldmatrix`, omitting `fence.proxy.async.shared::cta` causes rare silent corruption under concurrent load.
4. **Multi-GPU persistent barrier & mailbox double-buffering (`hopper_sharded_rs_v3.cu`)**:
   * Never tag a cross-rank phase barrier with a per-logit `tag_seq++` counter when different logits take divergent fast/slow paths — use a deterministic epoch-only tag (`ep + 1`).
   * Consecutive per-logit NVSwitch exchanges (Phase 1 → Round 0 → Refinement → Exact Collect → LSE Refresh) **must double-buffer both flags and payload slots** (`flag_logit[2]`, `slot = sub_step & 1`) so a fast rank advancing ~1 µs early cannot overwrite a slower rank's live flag/payload.
5. **No `redux.f32` on SM90a**: `redux.sync.max.f32` is Blackwell (`sm_100a`) only; on Hopper use order-preserving integer mapping with `__reduce_max_sync` (being careful not to truncate score mantissa bits with expert indices).

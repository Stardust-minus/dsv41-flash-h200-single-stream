# DeepSeek-V4.1-Flash Single-Stream Hopper (SM90a) Optimization Stack for vLLM v0.35.0

Lossless **Hopper SM90a (H200 SXM)** CUDA kernels and non-invasive vLLM `v0.35.0` overlay optimizing **DeepSeek-V4.1-Flash-1214** (and drop-in `1214` derivatives) for low-latency single-stream / low-concurrency Decode (`c=1..2`), scalable concurrency (`c=8..16`), and cold-start Prefill across **both TP=4 (4×H200) and TP=8 (8×H200)**.

> **Design Principle**: Full **16-bit activations (lossless W4A16 MXFP4 MoE & native MXFP8/BF16)**, zero changes to vLLM's Python frontend (preserving both OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`), full `CUDAGraph + Hopper PDL` integration, and every optimization gated behind an explicit `HOPPER_*` toggle.

---

## Headline Results (H200 SXM 700W, `vllm/vllm-openai:v0.35.0`, DSpark `k=7`)

> Note: Speculative decoding throughput (`tok/s`) fluctuates with stochastic `accept_len`. We treat **step latency (`ITL`, `ms/step`)** as the primary hardware metric and report `tok/s` + `accept_len` alongside it.

| Setup | Workload | Stock vLLM v0.35 (TP=4) | **Ours TP=4 (4×H200)** | **Ours TP=8 (8×H200)** |
|---|---|---:|---:|---:|
| **`code1x32`** (`c=1`, 32 reqs) | Med ITL / Step | `7.69 ms` | **`4.56 ms`** (`1.69×` faster; 3× mean `4.561 ms`) | **`3.95 ms`** (sub-4 ms!*) |
| **`code1x32`** (`c=1`, 32 reqs) | Output `tok/s` (`acc`) | `476.6` (`4.06`) | **`913.2`** med / `935.3` peak (`4.36–4.49`) | **`1,043.6`** med / **`1,113.3`** peak (`4.32–4.66`) |
| **`code2`** (`c=2`, 16 reqs) | Med ITL / `tok/s` | `8.81 ms` / `781.3` | **`6.79 ms`** / **`1,190.9–1,264.9`** | **`5.17 ms`** / **`1,559.9`** |
| **`code8` / `code16`** | Output `tok/s` | — | — | **`2,336.3`** / **`3,192.5`** |
| **`rand1`** (`c=1`, 4–16 reqs) | Mean ITL | `7.44 ms` (`rand1`) | **`4.43 ms`** (`rand1`, `738.1 tok/s`) | **`3.87 ms`** (`rand1x16`) |
| **`agentbench` 8K → 128K** | Decode `ms/step` | — | **`4.60 → 4.71 ms`** (`+0.11 ms`) | **`4.03 → 4.13 ms`** (`+0.10 ms`) |
| **`agentbench` `new_32k_nothink`** | Output `tok/s` | — | **`901.0`** (`4.70 ms/step`, `acc=4.23`) | — (`153t` natural stop) |
| **Cold Prefill** (`L=28.2K`, no prefix cache) | HTTP E2E TTFT / `tok/s` | `~650+ ms` (Marlin) | **`448.3 ms`** (`69.7K` med / `71.0K` best) | *(skipped)* |
| **Cold Prefill** (`L=131K`, no prefix cache) | HTTP E2E TTFT / `tok/s` | — | **`2,178.2 ms`** (`66.8K tok/s`) | *(skipped)* |
| **Quality & Stability** | `nan100` / 6-run KL Gate | self-noise `2.572e-3` | **`100/100 0 NaN`**, KL `2.636e-3`, Top-1 `98.60%` | **`100/100 0 NaN`** |

*\*TP=8 numbers are from the pre-Tier1/Tier2 `p2p3` run; Tier 1+2 seam & GEMV V7/Split-K4 upgrades apply symmetrically to TP=8.*

Full tables, per-tag KL breakdown, and methodology caveats are documented in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Repository Layout

```text
.
├── kernels/                        # 24 SM90a CUDA extensions + portable build script
│   ├── build_exts.py               # Parallel nvcc (-arch=sm_90a) builder & import verifier
│   ├── draft3l/                    # Headers for experimental 3-layer draft megakernel
│   ├── experimental/               # Research kernels: Megakernel v2 proto & half-fused attn
│   └── hopper_*.cu                 # Production & experimental SM90a kernels
├── overlay/vllm/                   # ONLY the 29 modified/added vLLM v0.35.0 Python files
│   ├── entrypoints/serve/middleware/authenticate.py         # Bearer + x-api-key (Anthropic API)
│   ├── entrypoints/serve/middleware/deepseek_search_proxy.py # Optional Claude Code web_search -> DeepSeek API
│   ├── model_executor/model_loader/weight_utils.py
│   ├── models/deepseek_v41/...     # Hopper decode/prefill/SP/DSpark integrations
│   └── v1/worker/gpu/spec_decode/dspark/...
├── patches/
│   └── vllm-v0.35.0-hopper.patch   # Exact unified diff (29 files) vs stock vllm/vllm-openai:v0.35.0
├── scripts/
│   ├── build-kernels.sh            # Build all 24 .so extensions inside Docker
│   ├── serve-tp4.sh                # Portable 4x H200 SXM launcher (overlay-mounted)
│   ├── serve-tp8.sh                # Portable 8x H200 SXM launcher (overlay-mounted)
│   └── apply-overlay.sh            # Apply overlay directly to bare-metal vLLM v0.35.0
├── bench/                          # KL exactness gate, nan100, cold prefill, NVSwitch & L2 microbenches
├── tests/                          # Standalone kernel correctness & 4-GPU NVSwitch stress tests
├── docs/
│   ├── BENCHMARKS.md               # Complete TP=4 & TP=8 benchmark tables + 6x6 KL matrix
│   └── LESSONS-LEARNED.md          # Hopper SM90a pitfalls, roofline math & Megakernel post-mortem
├── LICENSE                         # Apache-2.0
├── NOTICE                          # Upstream attributions (vLLM, NVIDIA, FlashMLA, ds41h/BRRR)
└── third_party/                    # Upstream NOTICE and LICENSE files (ds41h, BRRR, FlashMLA, DeepSeek)
```

---

## Quick Start (Docker on 4× or 8× H200 SXM)

### Prerequisites
* 4× or 8× NVIDIA H200 SXM (SM90a + NVSwitch) with NVIDIA Container Toolkit
* Docker image: `vllm/vllm-openai:v0.35.0`
* Local Hugging Face cache containing `deepseek-ai/DeepSeek-V4.1-Flash-1214` (or any drop-in `1214` checkpoint such as uncensored/abliterated builds)

### 1. Build the 24 SM90a CUDA Extensions (~1–2 min)
```bash
./scripts/build-kernels.sh
```
Compiled `.so` binaries are written to `kernels/build/` (git-ignored).

### 2. Launch the Server (TP=4 or TP=8)
```bash
# 4x H200 (GPU 0-3), short served model name, optional API key auth
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214 \
SERVED_MODEL_NAME=deepseek-v4.1-flash \
VLLM_API_KEY="sk-your-secret-key" \
HF_CACHE_DIR=/path/to/huggingface_cache \
./scripts/serve-tp4.sh
```
For 8× H200 SXM:
```bash
MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214 \
SERVED_MODEL_NAME=deepseek-v4.1-flash \
VLLM_API_KEY="sk-your-secret-key" \
HF_CACHE_DIR=/path/to/huggingface_cache \
./scripts/serve-tp8.sh
```
* Scripts pin `VLLM_USE_RUST_FRONTEND=0` so vLLM's Python frontend serves both **OpenAI** (`/v1/chat/completions`) and **Anthropic** (`/v1/messages`, `/v1/messages/count_tokens`).
* The included [authenticate.py](overlay/vllm/entrypoints/serve/middleware/authenticate.py) overlay extends `--api-key` / `VLLM_API_KEY` to accept **both** `Authorization: Bearer <KEY>` and `x-api-key: <KEY>` (required by Anthropic SDK / Claude Code).
* **Optional Claude Code `WebSearch` forwarding**: Set `DEEPSEEK_SEARCH_API_KEY=sk-...` (optional `DEEPSEEK_SEARCH_MODEL=deepseek-chat`) so [deepseek_search_proxy.py](overlay/vllm/entrypoints/serve/middleware/deepseek_search_proxy.py) transparently forwards Anthropic server-side `web_search_*` sub-requests to `https://api.deepseek.com/anthropic/v1/messages` (after local API-key auth succeeds), while keeping all regular chat and local tool calls on your local H200s.

### 3. Bare-Metal / Custom Container Usage
Alternatively, apply [patches/vllm-v0.35.0-hopper.patch](patches/vllm-v0.35.0-hopper.patch) or run `./scripts/apply-overlay.sh --backup`, compile via `python3 kernels/build_exts.py`, and set `HOPPER_KERNEL_BUILD_DIR=/path/to/kernels/build`.

---

## Kernel Map & Online Status

Every kernel is transparently labeled by its **actual production status** in `serve-tp4.sh` / `serve-tp8.sh`:

| Component | Source File(s) | Status | What It Does |
|---|---|---|---|
| **Humming MXFP4 Decode MoE V4** | `kernels/hopper_mxfp4_moe_v4.cu` | **ON** | Lossless W4A16 (`MXFP4→E4M3→FP16` + `mma.sync`), `asm volatile` rolling `LDG.128`, 4-way accumulator interleaving, wave-balanced splits; **beats Marlin on both TP=4 (`39.95 vs 41.70 µs/L`) and TP=8** while saving `10.4 GiB` VRAM |
| **Fused Router V6 + mHC V3** | `kernels/hopper_fused_router_v6.cu`, `kernels/hopper_mhc_v3.cu` | **ON** | High-occupancy sqrt-softplus Top-6/Top-3 Router producing pre-routed `RouteRecord` ABI + 2-term BF16 `hi+lo` MMA mHC & 1-warp Sinkhorn |
| **Lossless 12-bit `lm_head`** | `kernels/hopper_lmhead_lossless12.cu` | **ON** | Bit-exact exponent-compressed BF16 `lm_head` with lossless outlier escape table (`248.5 MB/rank` on TP=4, 0-bit error) |
| **8-Layer SM90a Indexer** | `kernels/hopper_indexer_dense.cu`, `kernels/hopper_indexer_cand.cu` | **ON** | Covers all 4 dense (`L2/8/14/20`) + 4 candidate (`L24/28/32/36`) Indexer layers; eliminates `next_n=8` 8× KV re-read, uses 3D-TMA FP8-WGMMA + fused `bmax_fp32` |
| **Persistent Draft Tail (Markov)** | `kernels/hopper_dtail_v1.cu` | **ON** (`fp8`) | Single persistent kernel keeping sharded `markov_w2` resident in SMEM across all `k=7` Markov steps with NVSwitch `multimem.st` (`HOPPER_DTAIL_BF16=1` switches to BF16) |
| **Persistent Vocab-Sharded RS V3** | `kernels/hopper_sharded_rs_v3.cu` | **ON** (`B≤2`) | Zero-`grid.sync()` persistent collaborative rejection sampler (`top_p/top_k/min_p`), NVSwitch `multimem.st`, epoch-only `tag_rm` + double-buffered `flag_logit[2]` (1,100/1,100 4-GPU stress verified); larger batches fall back cleanly |
| **Decode Seam Fusion** | `kernels/hopper_verify_seam_v1.cu` | **ON** | Full seam fusion active: `prepare_target_step_fused`, `fused_multi_group_decode_meta` (replaces 12-stream `_forked_build` + unused DeepGEMM scheduler), L39 tail collapse+RMSNorm, `dflash_prep` (deferred `post_update`), `engram_hash`, and inline `num_drafted/verified` inside RS V3 |
| **Streaming MXFP8 GEMV & SparseMLA** | `kernels/hopper_mxfp8_gemv_prod.cu`, `kernels/hopper_sparse_mla_fused.cu`, `kernels/hopper_sparse_mla_merge.cu` | **ON** | Zero-L2-pollution MXFP8 GEMV V7/Split-K4 (`wqa_wkv` N32 Split-K=4 + fused `q_kv_rmsnorm_v4_insert_splitk4_pdl`, rolling `PIPE=5` `wq_b+QRoPE` & `indexer.wq_b`, upfront 5-load `shared_w13`/`ctx_wkv`), V6 `wo_a` & `wo_b` multicast publish, fused `SwiGLU+w2` Shared Experts, PDL SparseMLA Merge |
| **Prefill SP + MoE WGMMA + Misc** | `overlay/.../prefill_sp.py`, `kernels/hopper_prefill_moe_opt.cu`, `kernels/hopper_prefill_misc.cu` | **ON** | Sequence-parallel layers 0–19 (`1/TP` rows/rank), Humming-native RS-WGMMA MoE (`direct_reduce=True`), TMA mHC, in-place Q-RoPE + KV insert, row-sharded CR1 Indexer |
| **Prefill SXM Comm** | `kernels/hopper_prefill_comm.cu`, `overlay/.../prefill_comm.py` | **OFF (default)** | Hardware gates (`bench/gate_4gpu_comm.py`) showed NCCL 2.30.7 NVLS already achieves `297–300 GB/s` (TP=4) and `319.5–323.2 GB/s` (TP=8), beating custom comm (`HOPPER_USE_SXM_PREFILL_COMM=1` opt-in) |
| **Prefill FP8 Dense (`dg_fast`)** | `kernels/hopper_prefill_dg_fast.cu` | **OFF (default)** | Lock-free single-node CUDA Graph DeepGEMM dispatch (`HOPPER_PREFILL_FP8_DENSE=1` opt-in) |
| **3-Layer `M=1` Draft Megakernel** | `kernels/hopper_draft_3l_mega.cu`, `kernels/draft3l/*` | **Inactive** | Targets `M==1`; online DSpark `k=7` runs parallel DFlash at `M=8*B`, so online gain is 0 (kept for reference) |
| **Target Megakernel v1 / v2** | `kernels/hopper_megakernel.cu`, `kernels/experimental/hopper_mega_attn_v2.cu` | **OFF (default)** | Kept as reference; see [docs/LESSONS-LEARNED.md](docs/LESSONS-LEARNED.md) for the exact per-µs breakdown of why Super-PDL + high-occupancy standalone kernels beat 1-CTA/SM full-layer megakernels under lossless W4A16 |

---

## Verification & Stress Tests

```bash
# 1. 4-GPU NVSwitch + P2P adversarial stress test for hopper_sharded_rs_v3 (1,100 iters incl. 600 CUDAGraph replays)
python3 tests/test_rs_v3_4gpu_stress.py

# 2. 100-prompt zero-NaN health check against running server
python3 bench/nan100.py

# 3. Full-vocab (129,280) teacher-forced KL exactness check vs stock vLLM v0.35.0
python3 bench/exact_kl_eval.py --help

# 4. H200 dual-partition 60 MiB L2 & HBM bandwidth characterization
nvcc -O3 -std=c++17 -arch=sm_90 bench/l2part.cu -o /tmp/l2part && /tmp/l2part
```

---

## License & Attribution

Licensed under **Apache-2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Builds on `vLLM` (Apache-2.0), NVIDIA TensorRT-LLM / DeepSeek-V4.1 vLLM ops (Apache-2.0), `FlashMLA` (MIT), and studies Hopper SM90a patterns from `Sequester-AG/ds41h` & `BRRR` (Apache-2.0).

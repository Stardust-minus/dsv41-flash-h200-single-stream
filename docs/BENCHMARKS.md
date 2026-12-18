# Benchmarks & Exactness Verification

All measurements below were collected on an **8× NVIDIA H200 SXM (700W, NVSwitch Gen3, SM90a)** node running **`vllm/vllm-openai:v0.35.0`** with **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`NUM_SPEC=7`, `DRAFT_HEAD_QUANT=fp8`, `engram cpu_offload=true, use_thp=true`).

---

## 1. TP=4 Decode & Concurrency (4×H200 SXM)

| Suite | Build (4×H200 TP=4) | Mean / Med ITL (`ms/step`) | Output `tok/s` | Mean / Med TPOT (`ms`) | `accept_len` |
|---|---|---:|---:|---:|---:|
| `code1x32` (`c=1`, 32 reqs) | Stock vLLM v0.35 Base* | `— / 7.693` | `476.6` | `— / 1.784` | `4.06` |
| `code1x32` | `final_v2` (Marlin) | `5.03 / 5.04` | `825.3` | `1.10 / 1.11` | `~4.4` |
| `code1x32` | `unified_tp4` (Humming V3) | `5.05 / 5.05` | `859.5` | `1.04 / 0.98` | `~4.5` |
| `code1x32` | `super_pdl_tp4` (Marlin) | `4.95 / 4.95` | `833.9` | `1.07 / 1.04` | `4.37` |
| `code1x32` | `p0_tp4` (P0 Marlin) | `4.83 / 4.84` | `866.7` | `1.04 / 0.98` | `~4.4` |
| `code1x32` | **Ours (`unified-p2p3-prod`) r1 / r2 / r3** | **`4.71 / 4.72` med** (`4.717 / 4.714 / 4.712`) | **`906.4` med** (`932.2 / 892.0 / 906.4`) | **`1.01 / 0.97` med** | **`4.49` med** (`4.65 / 4.42 / 4.49`) |
| `code2` (`c=2`, 16 reqs) | Stock v0.35 Base* → **Ours** | `8.805` → **`6.788 / 6.83`** | `781.3` → **`1,237.2`** | `—` → **`1.45 / 1.45`** | `4.50` |
| `rand1` (`c=1`, 4 reqs) | Stock v0.35 Base* → **Ours** | `7.442` → **`4.603 / 4.61`** | `274.3` → `634.8`† | `—` → `1.50 / 1.44` | `3.07`† |

* \*Stock v0.35 Base TP=4 numbers are single-instance means from a 2×TP4 run on the same node (`code_c2`: `471.66 / 481.44 tok/s`, ITL `7.681 / 7.704 ms`).
* Note: `code1x32` r1 was recorded prior to the `rs_v3` dual-slot fix; r2 and r3 are post-fix (`4.714 / 4.712 ms` ITL, identical step latency).
* †`rand1` has only 4 prompts, so its `tok/s` is heavily influenced by `accept_len` variance (`2.12 → 3.07`); rely on `ITL` (`7.442 → 4.603 ms`, `1.62×` step speedup) rather than raw `tok/s` ratio.

---

## 2. TP=8 Decode & High-Concurrency Scaling (8×H200 SXM)

| Suite | `super_pdl_tp8` (Marlin) | **Ours TP=8 (`unified-p2p3-tp8`, Humming V4)** | Delta vs TP=4 Ours (`4.71 ms`) |
|---|---:|---:|---:|
| **`nan100`** | `100/100 (0 NaN)` | **`100/100 (0 NaN)`** (`8,416` tok in `11.2s`) | — |
| **`code1x32` r1 / r2 / r3** | `4.017 / 4.022 ms`, `1,066.9 tok/s` | **`3.95 / 3.95 ms` med** (`3.95 / 3.95 / 3.94 ms`)<br>**`1,043.6` med / `1,113.3` peak tok/s** (`acc 4.32–4.66`) | **`-0.76 ms/step` (`1.19×`)** |
| **`code2`** (`c=2`, 16 reqs) | `5.461 / 5.438 ms`, `1,528.1 tok/s` | **`5.17 / 5.21 ms` (`-0.29 ms`)**, **`1,559.9 tok/s`** (`acc=4.50`) | **`-1.62 ms/step` (`1.31×`)** |
| **`code8`** (`c=8`, 32 reqs) | — | **`2,336.3 tok/s`** (`2,942.9` total), ITL `13.12 / 13.20 ms` (`acc=4.32`) | 0 errors |
| **`code16`** (`c=16`, 32 reqs) | — | **`3,192.5 tok/s`** (`4,174.7` total), ITL `16.76 / 17.38 ms` (`acc=4.44`) | 0 errors |
| **`rand1x16`** (`c=1`, 16 reqs) | `3.95 ms` (`rand1`) | **`3.87 / 3.88 ms` ITL**, `510.5 tok/s` (`acc=2.05`) | **`-0.78 ms`** vs P0 TP=4 (`4.65 ms`) |

---

## 3. Long-Context AgentBench (8K → 128K)

| Case (Context) | TP=4 `super-pdl` → **Ours TP=4** (Step `ms` / `tok/s`) | TP=8 `super-pdl` → **Ours TP=8** (Step `ms` / `tok/s`) | TTFT Reduction (Ours vs `super-pdl`) |
|---|---:|---:|---:|
| `new_8k` (7.1K) | `4.97` → **`4.77 ms`** (`691.9`, `acc 3.30`) | `4.10` → **`4.03 ms`** (`804.1`, `acc 3.24`) | TP4 `-23%`, TP8 `-28%` (`0.13s`) |
| `new_32k` (30.8K) | `5.02` → **`4.84 ms`** (`702.0`, `acc 3.40`) | `4.16` → **`4.09 ms`** (`837.2`, `acc 3.42`) | TP4 `-34%` (`0.47s`), TP8 `-30%` (`0.39s`) |
| `new_64k` (63.6K)* | `5.06` → **`4.85 ms`** (`682.3`, `acc 3.31`) | `4.17` → **`4.10 ms`** (`838.4`, `acc 3.44`) | TP4 `-33%` (`0.64s`), TP8 `-30%` (`0.53s`) |
| `new_128k` (127.9K)* | `5.11` → **`4.86 ms`** (`734.2`, `acc 3.57`) | `4.23` → **`4.13 ms`** (`850.2`, `acc 3.51`) | TP4 `-33%` (`1.20s`), TP8 `-30%` (`0.97s`) |
| `rewrite_32k` (30.7K) | `5.05` → **`4.81 ms`** (`706.2`, `acc 3.40`) | `4.16` → **`4.08 ms`** (`847.3`, `acc 3.46`) | Prefix-cached (`0.09s`) |
| `rewrite_128k` (127.9K) | `5.16` → **`4.90 ms`** (`770.7`, `acc 3.78`) | `4.24` → **`4.16 ms`** (**`926.7`**, `acc 3.86`) | Prefix-cached (`0.24–0.25s`) |
| `new_32k_nothink` (30.8K) | **`4.88 ms`** (**`1,101.7`**, `4096t`, `acc 5.38`) | `4.22 ms` (`823.7`, natural stop at `153t`) | TP4 `-35%` (`0.45s`), TP8 `-33%` (`0.36s`) |
| `new_32k_t06` (`T=0.6`) | `5.02` → **`4.81 ms`** (`738.6`, `acc 3.55`) | `4.14` → **`4.08 ms`** (`841.5`, `acc 3.43`) | Prefix-cached (`0.08–0.09s`) |

* \*In AgentBench's sequential suite, `new_64k` and `new_128k` share ~41–44% prefix overlap with earlier prompts; see Section 4 for pure cold-start Prefill with `--no-enable-prefix-caching`.

---

## 4. Pure Cold-Start Prefill (TP=4, `--no-enable-prefix-caching`, HTTP E2E)

| Target Length (Actual Tokens) | Prior Unified Humming SP | **Ours (`unified-p2p3-prod`) Med / Best TTFT** | **Med / Best Throughput** | Latency Delta |
|---|---:|---:|---:|---:|
| `8,192` (~9.1K) | `182.9 ms` (`56.3K`) | **`153.9 ms` / `151.5 ms`** | **`58.8K` / `59.9K tok/s`** | **`-29.0 ms` (-15.9%)** |
| `16,384` (~18.2K) | `290.9 ms` (`63.9K`) | **`273.7 ms` / `270.0 ms`** | **`66.8K` / `67.5K tok/s`** | **`-17.2 ms` (-5.9%)** |
| `28,200` (~31.3K, single chunk) | — | **`448.3 ms` / `442.4 ms`** | **`69.7K` / `71.0K tok/s`** | Peak single-chunk |
| `32,768` (~36.4K) | `588.5 ms` (`62.9K`) | **`548.0 ms` / `538.2 ms`** | **`66.6K` / `67.7K tok/s`** | **`-40.5 ms` (-6.9%)** |
| `65,536` (~72.7K) | `1,144.0 ms` (`65.1K`) | **`1,065.7 ms` / `1,063.5 ms`** | **`68.3K` / `68.4K tok/s`** | **`-78.3 ms` (-6.8%)** |
| `131,072` (~145.6K) | `2,274.3 ms` (`64.9K`) | **`2,178.2 ms` / `2,174.2 ms`** | **`66.8K` / `67.0K tok/s`** | **`-96.1 ms` (-4.2%)** |

---

## 5. Full-Vocab (129,280) Exactness KL Matrix (6×6 Runs, TP=4)

Teacher-forced full-vocabulary KL divergence across 8 prompt categories (`code`, `math`, `prose`, `zh`, `json_tool`, `reasoning`, `long_code_8k`, `long_code_12k`; fixed `rows_per_step = [1, 8, 8, ...]`) comparing 6 independent runs of stock vLLM v0.35.0 (`stock_r1..6`) against 6 runs of our full stack (`p2p3_v2_r1..6`):

| Pairwise Set | Pairs | Mean KL | Range | Notes |
|---|---:|---:|---:|---|
| `stock vs stock` (baseline run-to-run noise) | 15 | **`2.642e-3`** | `2.438–3.085e-3` | 4-GPU Marlin / FlashMLA / NCCL non-determinism |
| `ours vs ours` (our run-to-run noise) | 15 | **`1.789e-3`** | `1.527–2.103e-3` | **32% lower self-noise** than stock |
| **`stock × ours` (full cross-matrix)** | **36** | **`2.445e-3`** | `2.173–2.748e-3` | Top-1 agreement `98.56%`, `Max |dlogp| = 0.638` |

* **Honest statistical interpretation**: Under zero bias, the expected cross-KL between two distributions with self-noise $\sigma_s^2 = 2.642\text{e-}3$ and $\sigma_c^2 = 1.789\text{e-}3$ is $(\sigma_s^2 + \sigma_c^2)/2 \approx 2.216\text{e-}3$, leaving an estimated excess shift of only **`~2.3e-4`** (`< 0.0003` nats/token). Paired across 1,656 rows: `median_diff = -1.01e-9`, `frac(cand > stock) = 45.77%`, pooled Mann-Whitney `z = +1.277` (`AUC = 0.5055`).
* **Known coverage gaps (future hardening)**: Prompts `>16K` (testing candidate Indexer L24–L36 at long context), batched `B>1` teacher-forcing, and stochastic `top_p/top_k/min_p` chi-squared tests on `hopper_sharded_rs_v3`.

---

## 6. NVSwitch Communication Gate (NCCL 2.30.7 NVLS vs Custom SXM Comm)

Tested with [bench/gate_4gpu_comm.py](bench/gate_4gpu_comm.py) across a full `prefill_sp.py` layer sequence (`RS#1 + AG#1 + RS#2 + AG#2`):

| Topology | `T` | NCCL 2.30.7 NVLS | Custom `SxmPrefillComm` | Verdict |
|---|---:|---:|---:|---|
| **4×H200 SXM** | `28,200` | **`297–300 GB/s`** | `< NCCL` | **OFF on TP=4** |
| **8×H200 SXM** | `28,200` | **`319.5 GB/s`** (`2.649 ms`) | `286.6 GB/s` (`0.90×`) | **OFF on TP=8** |
| **8×H200 SXM** | `32,768` | **`323.2 GB/s`** (`3.043 ms`) | `289.7 GB/s` (`0.90×`) | **OFF on TP=8** |

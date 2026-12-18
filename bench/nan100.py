#!/usr/bin/env python3
"""100-prompt zero-NaN lossless verification test:
  - 50 prompts with logprobs=True (verifies finite logprobs, zero NaN/Inf)
  - 50 prompts with logprobs=False (exercises Vocab-Sharded RS V2 + Sharded Markov)
Mixes temperature=0.0 / 0.6 / 1.0 and thinking=False / True across math, code, reasoning, and prose.
"""
import json, math, os, sys, time, urllib.request

TAG = sys.argv[1] if len(sys.argv) > 1 else "test"
URL = "http://127.0.0.1:8010/v1/chat/completions"
MODEL = "deepseek-v4.1-flash-1214"

TEMPLATES = [
    "Compute {a} * {b} + {c} and show the final integer.",
    "Write a concise Python function to compute the {k}-th Fibonacci number iteratively.",
    "Explain in 3 bullet points why Hopper SM90a PDL reduces launch latency for {topic}.",
    "Write a C++ function to reverse a linked list in-place (case {i}).",
    "List 5 prime numbers strictly greater than {p}.",
    "Summarize the time and space complexity of merge sort vs heap sort (variant {i}).",
    "Write a SQL query to find the top {k} customers by revenue in table orders_{i}.",
    "Convert decimal {n} to binary and hexadecimal.",
    "Write a Python binary search for a sorted array with duplicates (case {i}).",
    "Give a short technical definition of {topic}.",
]
TOPICS = [
    "NVLink multicast", "MXFP4 block scaling", "RMSNorm", "Sinkhorn normalization",
    "RoPE", "CUDA Graphs", "warp shuffle reductions", "paged KV cache",
    "speculative decoding", "SwiGLU activation",
]

t0 = time.perf_counter()
n_ok = 0
n_nan = 0
total_toks = 0
failures = []

for i in range(100):
    use_lp = (i < 50)
    temp = [0.0, 0.6, 1.0][i % 3]
    thinking = (i % 5 == 0)
    tmpl = TEMPLATES[i % len(TEMPLATES)]
    prompt = tmpl.format(
        a=17 + i * 3, b=23 + i * 2, c=11 + i, k=5 + (i % 15),
        p=50 + i * 7, n=100 + i * 13, i=i, topic=TOPICS[i % len(TOPICS)],
    )
    body = {
        "model": MODEL,
        "max_tokens": 96,
        "temperature": temp,
        "seed": 1000 + i,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"thinking": thinking},
    }
    if use_lp:
        body["logprobs"] = True
        body["top_logprobs"] = 1
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            d = json.loads(resp.read())
        choice = d["choices"][0]
        msg = choice["message"]
        txt = (msg.get("content") or "") + (msg.get("reasoning") or msg.get("reasoning_content") or "")
        toks = d.get("usage", {}).get("completion_tokens", 0)
        total_toks += toks
        bad = False
        if toks <= 0 or not txt.strip():
            bad = True
            failures.append((i, "empty_output"))
        if use_lp:
            lp_items = (choice.get("logprobs") or {}).get("content") or []
            if not lp_items:
                bad = True
                failures.append((i, "missing_logprobs"))
            for item in lp_items:
                v = item.get("logprob")
                if v is None or not math.isfinite(float(v)):
                    n_nan += 1
                    bad = True
                    failures.append((i, f"non_finite_lp={v}"))
                    break
        if not bad:
            n_ok += 1
    except Exception as e:
        failures.append((i, repr(e)))

dt = time.perf_counter() - t0
res = {
    "tag": TAG,
    "total_prompts": 100,
    "passed": n_ok,
    "nan_count": n_nan,
    "total_tokens": total_toks,
    "elapsed_s": round(dt, 2),
    "failures": failures[:10],
}
results_dir = os.environ.get("RESULTS_DIR", "results")
os.makedirs(results_dir, exist_ok=True)
out_path = os.path.join(results_dir, f"{TAG}_nan100.json")
with open(out_path, "w") as f:
    json.dump(res, f, indent=2)
print(f"[{TAG} nan100] passed={n_ok}/100 nan_count={n_nan} total_toks={total_toks} elapsed={dt:.1f}s -> {out_path}")
if failures:
    print("FAILURES:", failures[:5])
    sys.exit(1)

"""Pure cold-prefill TTFT benchmark (max_tokens=1, unique uncacheable prompts).

Measures true cold prefill speed at 8K, 16K, 30K, 32K, 64K, 128K tokens with
zero prefix-cache reuse and zero decode-step contamination.
"""
import argparse
import json
import random
import time
import urllib.request

BASE_URL = "http://127.0.0.1:8010"
MODEL = "deepseek-v4.1-flash-1214"


def post_json(path: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_prompt(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    words = [
        "matrix", "kernel", "tensor", "stream", "memory", "hopper", "cache",
        "vector", "scalar", "buffer", "thread", "warp", "cluster", "shared",
        "register", "pipeline", "schedule", "latency", "bandwidth", "throughput",
        "gradient", "attention", "expert", "router", "softmax", "residual",
        "quantize", "bfloat", "exponent", "mantissa", "shuffle", "barrier",
    ]
    # ~1.05 tokens per word with spaces + unique nonce prefix
    n_words = max(16, int(target_tokens * 0.96))
    body = " ".join(rng.choices(words, k=n_words))
    return f"Nonce-{seed}-{rng.randint(100000, 999999)}: {body}\nSummarize:"


def run_one(target_tokens: int, seed: int, temperature: float = 0.0) -> dict:
    prompt = make_prompt(target_tokens, seed)
    t0 = time.perf_counter()
    resp = post_json(
        "/v1/completions",
        {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": temperature,
        },
    )
    dt = time.perf_counter() - t0
    ptok = resp["usage"]["prompt_tokens"]
    tps = ptok / dt
    return {
        "target_tokens": target_tokens,
        "prompt_tokens": ptok,
        "ttft_s": round(dt, 4),
        "prefill_tok_s": round(tps, 1),
        "out_text": resp["choices"][0]["text"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lengths",
        default="8192,16384,30000,32768,65536,131072",
        help="Comma-separated target prompt lengths",
    )
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    # Warmup small + 4K to trigger JIT / SP caches cleanly
    _ = run_one(256, seed=1)
    _ = run_one(4096, seed=2)

    results = []
    seed = 100
    for L in lengths:
        runs = []
        for r in range(args.repeats):
            seed += 1
            res = run_one(L, seed=seed)
            runs.append(res)
            print(
                f"  L={L:6d} r={r+1}: prompt_tok={res['prompt_tokens']:6d} "
                f"ttft={res['ttft_s']:.4f}s  speed={res['prefill_tok_s']:8.1f} tok/s",
                flush=True,
            )
        best = min(runs, key=lambda x: x["ttft_s"])
        med_ttft = sorted(x["ttft_s"] for x in runs)[len(runs) // 2]
        med_tps = sorted(x["prefill_tok_s"] for x in runs)[len(runs) // 2]
        results.append(
            {
                "target_tokens": L,
                "prompt_tokens": best["prompt_tokens"],
                "median_ttft_s": med_ttft,
                "median_tok_s": med_tps,
                "best_ttft_s": best["ttft_s"],
                "best_tok_s": best["prefill_tok_s"],
                "runs": runs,
            }
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()

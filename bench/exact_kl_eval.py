#!/usr/bin/env python3
"""Strict 1-step teacher-forced full-vocab KL lossless gate (vLLM v0.35.0).

Subcommands:
  gen      Generate frozen teacher-forced prompt+continuation set from a running server.
  collect  Run teacher-forced collection(s) against a server with HOPPER_FORCE_FILE active.
  compare  Compare two dump dirs (full-vocab KL, p99 KL, max KL, top-1, max |dlogp|).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

MODEL_NAME = "deepseek-v4.1-flash-1214"
BASE_URL = "http://127.0.0.1:8010"

SHORT_PROMPTS = [
    (
        "code",
        "Write a clean, self-contained Python implementation of a Red-Black Tree supporting insert, delete, search, and in-order traversal, with brief comments explaining the rebalancing invariants.",
        192,
    ),
    (
        "math",
        "Prove carefully that there are infinitely many primes congruent to 3 modulo 4, and then compute the sum of the first ten such primes step by step.",
        192,
    ),
    (
        "prose",
        "Write a detailed technical essay explaining how modern out-of-order superscalar CPU pipelines handle branch misprediction, register renaming, and memory disambiguation.",
        192,
    ),
    (
        "zh",
        "请详细解释 Hopper GPU 上 TMA（Tensor Memory Accelerator）、WGMMA 以及 Distributed Shared Memory（DSMEM）是如何协同工作的，并给出一个矩阵乘法流水线的示例说明。",
        192,
    ),
    (
        "json_tool",
        "Design a strict JSON schema for a distributed job scheduler supporting DAG dependencies, retry policies, GPU resource requests, and priority queues, then provide one complete example payload.",
        192,
    ),
    (
        "reasoning",
        "A farmer has a 17-liter jug, a 11-liter jug, and a 6-liter jug, initially filled with (17, 0, 0). Find the minimum sequence of pours to measure exactly 8 liters, verifying each state.",
        192,
    ),
]


def _http_post(url: str, payload: dict, timeout: int = 600) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _tokenize_chat(prompt_text: str, thinking: bool = False) -> list[int]:
    # Use vLLM's /tokenize endpoint on chat-templated prompt
    messages = [{"role": "user", "content": prompt_text}]
    resp = _http_post(
        f"{BASE_URL}/tokenize",
        {
            "model": MODEL_NAME,
            "messages": messages,
            "add_generation_prompt": True,
            "chat_template_kwargs": {"thinking": thinking},
        },
    )
    return [int(x) for x in resp["tokens"]]


def _build_long_prompt(target_words: int, seed_label: str) -> str:
    # Build deterministic ~8K-token context with code + logs + question
    chunks = []
    for i in range(target_words // 45):
        chunks.append(
            f"# Module {seed_label}_{i:04d}\n"
            f"def compute_metric_{i}(xs, scale={(i % 7) + 1}):\n"
            f"    acc = 0.0\n"
            f"    for idx, val in enumerate(xs):\n"
            f"        acc += (val * scale - (idx % 5)) / (1.0 + abs(val))\n"
            f"    return acc\n"
        )
    body = "\n".join(chunks)
    return (
        f"Here is a collection of Python utility functions:\n\n{body}\n\n"
        f"Summarize the common structure of compute_metric_* functions, identify any edge cases "
        f"such as empty inputs or NaN values, and write a refactored single parameterized version."
    )


def cmd_gen(args) -> None:
    items = []
    all_specs = list(SHORT_PROMPTS) + [
        ("long_code_8k", _build_long_prompt(2400, "alpha"), 256),
        ("long_code_12k", _build_long_prompt(3800, "beta"), 256),
    ]
    for name, text, n_dump in all_specs:
        prompt_ids = _tokenize_chat(text, thinking=False)
        # Generate n_dump + 16 forced tokens greedily from stock server
        resp = _http_post(
            f"{BASE_URL}/v1/completions",
            {
                "model": MODEL_NAME,
                "prompt": prompt_ids,
                "max_tokens": n_dump + 16,
                "temperature": 0.0,
                "ignore_eos": True,
                "return_token_ids": True,
            },
        )
        choice = resp["choices"][0]
        forced_ids = choice.get("token_ids")
        if not forced_ids:
            # Fallback: tokenize completion text
            tok_resp = _http_post(
                f"{BASE_URL}/tokenize",
                {
                    "model": MODEL_NAME,
                    "prompt": choice["text"],
                    "add_special_tokens": False,
                },
            )
            forced_ids = tok_resp["tokens"]
        forced_ids = [int(x) for x in forced_ids]
        assert len(forced_ids) >= n_dump, (
            f"{name}: only got {len(forced_ids)} < {n_dump} tokens"
        )
        items.append(
            {
                "tag": name,
                "prompt_ids": prompt_ids,
                "forced": forced_ids[: n_dump + 16],
                "n_dump": n_dump,
            }
        )
        print(
            f"[gen] {name:14s}: prompt={len(prompt_ids):5d} forced={len(forced_ids[:n_dump+16])} dump={n_dump}",
            flush=True,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": MODEL_NAME, "items": items}))
    print(
        f"[gen] wrote {len(items)} items (total dump rows={sum(x['n_dump'] for x in items)}) -> {out}",
        flush=True,
    )


def cmd_collect(args) -> None:
    spec_set = json.loads(Path(args.set).read_text())
    force_file = Path(args.force_file)
    dump_dir = Path(args.dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    tp = args.tp

    for item in spec_set["items"]:
        tag = item["tag"]
        item_dir = dump_dir / tag
        # Clean previous artifacts for this tag in this dump_dir
        if item_dir.exists():
            for p in item_dir.iterdir():
                p.unlink()
        # Write force file atomically
        payload = {
            "tag": tag,
            "prompt_ids": item["prompt_ids"],
            "forced": item["forced"],
            "n_dump": item["n_dump"],
            "dump_dir": str(args.container_dump_dir or dump_dir),
        }
        tmp = force_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, force_file)

        t0 = time.time()
        resp = _http_post(
            f"{BASE_URL}/v1/completions",
            {
                "model": MODEL_NAME,
                "prompt": item["prompt_ids"],
                "max_tokens": item["n_dump"] + 8,
                "temperature": 0.0,
                "ignore_eos": True,
                "return_token_ids": True,
            },
        )
        dt = time.time() - t0

        # Wait for rank markers
        deadline = time.time() + 30.0
        while time.time() < deadline:
            markers = list(item_dir.glob("rank*.json"))
            if len(markers) >= tp:
                break
            time.sleep(0.1)
        metas = [json.loads(p.read_text()) for p in sorted(item_dir.glob("rank*.json"))]
        assert len(metas) >= 1, f"{tag}: no rank markers written in {item_dir}"
        mm = sum(m["input_mismatch"] for m in metas)
        n_rec = metas[0]["n"]
        kind = metas[0]["kind"]
        steps = metas[0]["rows_per_step"]
        out_toks = resp["choices"][0].get("token_ids", [])
        api_match = (
            out_toks[: item["n_dump"]] == item["forced"][: item["n_dump"]]
            if out_toks
            else None
        )
        print(
            f"[collect] {tag:14s}: n={n_rec}/{item['n_dump']} kind={kind:5s} "
            f"ranks={len(metas)} mismatch={mm} api_match={api_match} "
            f"steps={len(steps)} (max_m={max(steps) if steps else 0}) {dt:.2f}s",
            flush=True,
        )
        assert mm == 0, f"{tag}: input_mismatch={mm} != 0!"
        assert n_rec == item["n_dump"], f"{tag}: n={n_rec} != {item['n_dump']}"


def _load_tag_logits(tag_dir: Path):
    import torch

    pts = sorted(tag_dir.glob("rank*.pt"))
    assert pts, f"No rank*.pt in {tag_dir}"
    objs = [torch.load(p, map_location="cpu", weights_only=True) for p in pts]
    if objs[0]["kind"] == "full":
        o = objs[0]
        return o["logits"], o["idx"], o
    # Local vocab shards: sort by vocab_start and concat along dim -1
    objs.sort(key=lambda x: int(x["vocab_start"]))
    logits = torch.cat([o["logits"] for o in objs], dim=-1)
    return logits, objs[0]["idx"], objs[0]


def cmd_compare(args) -> None:
    import torch
    import torch.nn.functional as F

    ref_dir = Path(args.ref)
    cand_dir = Path(args.cand)
    spec_set = json.loads(Path(args.set).read_text())

    all_kl = []
    all_top1 = []
    all_dlogp = []
    decode_kl = []
    decode_top1 = []
    decode_dlogp = []

    print(
        f"Comparing REF={ref_dir} vs CAND={cand_dir}",
        flush=True,
    )
    print(
        f"{'Tag':14s} | {'Rows':>5s} | {'Mean KL':>10s} | {'p99 KL':>9s} | {'Max KL':>9s} | {'Top-1':>8s} | {'Max|dlp|':>8s} | {'Max|dlgt|':>9s}",
        flush=True,
    )
    print("-" * 92, flush=True)

    for item in spec_set["items"]:
        tag = item["tag"]
        forced = torch.tensor(item["forced"][: item["n_dump"]], dtype=torch.int64)
        lr, idxr, mr = _load_tag_logits(ref_dir / tag)
        lc, idxc, mc = _load_tag_logits(cand_dir / tag)
        assert torch.equal(idxr, idxc), f"{tag}: idx mismatch"
        assert lr.shape == lc.shape, f"{tag}: shape {lr.shape} vs {lc.shape}"
        assert mr["input_mismatch"] == 0 and mc["input_mismatch"] == 0

        # Compute in fp32 in chunks to stay memory-light
        n = lr.shape[0]
        kls = []
        top1s = []
        dlogps = []
        max_dlgt = 0.0
        for s in range(0, n, 64):
            e = min(n, s + 64)
            a = lr[s:e].float()
            b = lc[s:e].float()
            max_dlgt = max(max_dlgt, float((a - b).abs().max().item()))
            logp_a = F.log_softmax(a, dim=-1)
            logp_b = F.log_softmax(b, dim=-1)
            p_a = logp_a.exp()
            kl = (p_a * (logp_a - logp_b)).sum(dim=-1).clamp_min(0.0)
            t1 = (a.argmax(dim=-1) == b.argmax(dim=-1)).float()
            ft = forced[s:e].unsqueeze(-1)
            dlp = (logp_a.gather(-1, ft) - logp_b.gather(-1, ft)).squeeze(-1).abs()
            kls.append(kl)
            top1s.append(t1)
            dlogps.append(dlp)
        kl = torch.cat(kls)
        t1 = torch.cat(top1s)
        dlp = torch.cat(dlogps)
        all_kl.append(kl)
        all_top1.append(t1)
        all_dlogp.append(dlp)
        # Row 0 is prefill, rows 1.. are decode/verify
        decode_kl.append(kl[1:])
        decode_top1.append(t1[1:])
        decode_dlogp.append(dlp[1:])

        print(
            f"{tag:14s} | {n:5d} | {kl.mean().item():10.4e} | {torch.quantile(kl, 0.99).item():9.5f} | "
            f"{kl.max().item():9.5f} | {t1.mean().item()*100:7.3f}% | {dlp.max().item():8.4f} | {max_dlgt:9.4f}",
            flush=True,
        )

    def summarize(label: str, kls_l, t1s_l, dlps_l) -> dict:
        kl = torch.cat(kls_l)
        t1 = torch.cat(t1s_l)
        dlp = torch.cat(dlps_l)
        mean_kl = float(kl.mean().item())
        p99_kl = float(torch.quantile(kl, 0.99).item())
        max_kl = float(kl.max().item())
        top1 = float(t1.mean().item())
        max_dlp = float(dlp.max().item())
        print(
            f"{label:14s} | {kl.numel():5d} | {mean_kl:10.4e} | {p99_kl:9.5f} | "
            f"{max_kl:9.5f} | {top1*100:7.3f}% | {max_dlp:8.4f} |",
            flush=True,
        )
        return {
            "rows": int(kl.numel()),
            "mean_kl": mean_kl,
            "p99_kl": p99_kl,
            "max_kl": max_kl,
            "top1": top1,
            "max_dlogp": max_dlp,
        }

    print("-" * 92, flush=True)
    res_all = summarize("ALL", all_kl, all_top1, all_dlogp)
    res_dec = summarize("DECODE ONLY", decode_kl, decode_top1, decode_dlogp)

    # EXACTNESS.md thresholds
    ok = (
        res_dec["mean_kl"] <= 7e-3
        and res_dec["p99_kl"] <= 0.15
        and res_dec["top1"] >= 0.980
        and res_dec["max_dlogp"] <= 1.5
    )
    print(
        f"\nEXACTNESS GATE (mean<=7e-3, p99<=0.15, top1>=98.0%, max|dlogp|<=1.5): {'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(
                {
                    "ref": str(ref_dir),
                    "cand": str(cand_dir),
                    "all": res_all,
                    "decode": res_dec,
                    "pass": ok,
                },
                indent=2,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("gen")
    p_gen.add_argument("--out", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--set", required=True)
    p_col.add_argument("--force-file", required=True)
    p_col.add_argument("--dump-dir", required=True)
    p_col.add_argument("--container-dump-dir", default="")
    p_col.add_argument("--tp", type=int, default=4)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("ref")
    p_cmp.add_argument("cand")
    p_cmp.add_argument("--set", required=True)
    p_cmp.add_argument("--json-out", default="")

    args = ap.parse_args()
    if args.cmd == "gen":
        cmd_gen(args)
    elif args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()

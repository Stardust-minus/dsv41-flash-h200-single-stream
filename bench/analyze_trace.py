#!/usr/bin/env python3
"""Compare GPU step breakdown of a PyTorch profiler trace directory vs prof-final-v2."""
import glob, gzip, json, sys, collections
import numpy as np

def analyze(prof_dir):
    files = sorted(glob.glob(f"{prof_dir}/*tp0*trace.json.gz"))
    if not files:
        files = sorted(glob.glob(f"{prof_dir}/*trace.json.gz"))
    if not files:
        print(f"No trace files in {prof_dir}")
        return
    # Pick TP0 (usually largest or rank 0)
    f = files[0]
    with gzip.open(f, "rt") as fp:
        data = json.load(fp)
    evs = [e for e in data.get("traceEvents", []) if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    evs.sort(key=lambda e: e["ts"])
    # Find Target LMHead (bf16 gemv/cublas with large dur > 60us) or RS V2 as step anchors
    anchors = [e["ts"] for e in evs if "rs_sharded_persistent_kernel" in e.get("name", "") or "prepare_dflash_inputs_3grp" in e.get("name", "")]
    if len(anchors) > 0 and "rs_sharded_persistent_kernel" in [e.get("name","") for e in evs if e["ts"] == anchors[0]][0]:
        anchors = [e["ts"] for e in evs if "rs_sharded_persistent_kernel" in e.get("name", "")]
    if len(anchors) < 3:
        print(f"Found only {len(anchors)} RS anchors in {f}")
        return
    steps = [anchors[i+1] - anchors[i] for i in range(len(anchors)-1) if 1500 < anchors[i+1] - anchors[i] < 20000]
    print(f"=== {prof_dir} ({f.split('/')[-1]}) ===")
    print(f"  Steps found: {len(steps)} | median step = {np.median(steps):.1f} us | min = {np.min(steps):.1f} us | mean = {np.mean(steps):.1f} us")
    # Slice one median step
    mid_idx = len(anchors) // 2
    t0, t1 = anchors[mid_idx], anchors[mid_idx + 1]
    step_evs = [e for e in evs if t0 <= e["ts"] < t1]
    by_name = collections.defaultdict(lambda: [0, 0.0])
    # Compute GPU busy union
    intervals = sorted((e["ts"], e["ts"] + e["dur"]) for e in step_evs)
    busy = 0.0
    if intervals:
        cs, ce = intervals[0]
        for s, e in intervals[1:]:
            if s <= ce: ce = max(ce, e)
            else: busy += ce - cs; cs, ce = s, e
        busy += ce - cs
    for e in step_evs:
        nm = e["name"]
        # shorten template bloat
        short = nm.split("<")[0].split("(")[0]
        if len(short) > 60: short = short[:60]
        by_name[short][0] += 1
        by_name[short][1] += e["dur"]
    print(f"  Sample step [{t1-t0:.1f} us]: GPU busy = {busy:.1f} us ({100*busy/(t1-t0):.1f}%), kernels = {len(step_evs)}")
    print("  Top 25 kernel groups by total GPU time in 1 step:")
    for nm, (cnt, tot) in sorted(by_name.items(), key=lambda x: -x[1][1])[:25]:
        print(f"    {cnt:4d}x  {tot:7.1f} us  (avg {tot/cnt:5.2f} us)  {nm}")

for d in sys.argv[1:]:
    analyze(d)

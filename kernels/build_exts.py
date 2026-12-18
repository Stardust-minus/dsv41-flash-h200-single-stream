"""Pre-compile all 24 SM90a CUDA extensions into kernels/build/ and verify imports."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib
import os
import shutil
import sys
import torch
from torch.utils.cpp_extension import load

os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"

KERNEL_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.environ.get("HOPPER_KERNEL_BUILD_DIR", os.path.join(KERNEL_DIR, "build"))
OBJ_ROOT = os.path.join(BUILD_DIR, "_obj")
os.makedirs(BUILD_DIR, exist_ok=True)
os.makedirs(OBJ_ROOT, exist_ok=True)
sys.path.insert(0, BUILD_DIR)

try:
    import vllm
    DG_INC = os.path.join(os.path.dirname(vllm.__file__), "third_party", "deep_gemm", "include")
except Exception:
    DG_INC = "/usr/local/lib/python3.14/dist-packages/vllm/third_party/deep_gemm/include"

DRAFT3L_INC = os.path.join(KERNEL_DIR, "draft3l")

FAST_CUDA_FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"]
STRICT_CUDA_FLAGS = ["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"]
STRICT_RELAXED_FLAGS = STRICT_CUDA_FLAGS + ["--expt-relaxed-constexpr"]
CXX_FLAGS = ["-O3", "-std=c++20"]

ONLY = set(sys.argv[1:])

# (idx, name, cuda_flags, extra_include_paths, extra_ldflags)
SPECS = [
    (1,  "hopper_mxfp4_moe_prod",         FAST_CUDA_FLAGS,      [],            []),
    (2,  "hopper_mxfp8_gemv_prod",        FAST_CUDA_FLAGS,      [],            []),
    (3,  "hopper_fused_router_prod",      FAST_CUDA_FLAGS,      [],            []),
    (4,  "hopper_sparse_mla_merge",       FAST_CUDA_FLAGS,      [],            []),
    (5,  "hopper_block_rejection_sample", STRICT_CUDA_FLAGS,    [],            []),
    (6,  "hopper_sharded_rs_v2",          STRICT_CUDA_FLAGS,    [],            []),
    (7,  "hopper_megakernel",             FAST_CUDA_FLAGS,      [],            []),
    (8,  "hopper_mhc_prod",               FAST_CUDA_FLAGS,      [],            []),
    (9,  "hopper_sparse_mla_fused",       FAST_CUDA_FLAGS,      [],            []),
    # Wave-1 & Wave-2 P2/P3 production & experimental extensions
    (10, "hopper_mxfp4_moe_v4",           FAST_CUDA_FLAGS,      [],            []),
    (11, "hopper_lmhead_lossless12",      STRICT_CUDA_FLAGS,    [],            []),
    (12, "hopper_indexer_cand",           STRICT_RELAXED_FLAGS, [DG_INC],      ["-lcuda"]),
    (13, "hopper_indexer_dense",          STRICT_RELAXED_FLAGS, [DG_INC],      ["-lcuda"]),
    (14, "hopper_dtail_v1",               STRICT_CUDA_FLAGS,    [],            []),
    (15, "hopper_fused_router_v6",        FAST_CUDA_FLAGS,      [],            []),
    (16, "hopper_mhc_v3",                 FAST_CUDA_FLAGS,      [],            []),
    (17, "hopper_co_router_mhc",          FAST_CUDA_FLAGS,      [],            []),
    (18, "hopper_sharded_rs_v3",          STRICT_CUDA_FLAGS,    [],            []),
    (19, "hopper_verify_seam_v1",         STRICT_CUDA_FLAGS,    [],            []),
    (20, "hopper_draft_3l_mega",          FAST_CUDA_FLAGS,      [DRAFT3L_INC], []),
    (21, "hopper_prefill_moe_opt",        FAST_CUDA_FLAGS,      [],            ["-lcuda"]),
    (22, "hopper_prefill_dg_fast",        FAST_CUDA_FLAGS,      [],            ["-lcuda"]),
    (23, "hopper_prefill_misc",           STRICT_RELAXED_FLAGS, [],            []),
    (24, "hopper_prefill_comm",           STRICT_CUDA_FLAGS,    [],            []),
]


def build_one(spec):
    idx, name, flags, incs, ldflags = spec
    so_dst = os.path.join(BUILD_DIR, f"{name}.so")
    if ONLY and name not in ONLY:
        print(f"{idx:2d}. Skipping {name} (not in args)", flush=True)
        return name, so_dst
    obj_dir = os.path.join(OBJ_ROOT, name)
    os.makedirs(obj_dir, exist_ok=True)
    print(f"{idx:2d}. Compiling {name}...", flush=True)
    ext = load(
        name=name,
        sources=[os.path.join(KERNEL_DIR, f"{name}.cu")],
        build_directory=obj_dir,
        extra_cuda_cflags=flags,
        extra_cflags=CXX_FLAGS,
        extra_include_paths=incs if incs else None,
        extra_ldflags=ldflags if ldflags else None,
        verbose=False,
    )
    shutil.copy2(ext.__file__, so_dst)
    print(f"{idx:2d}. Built -> {so_dst}", flush=True)
    return name, so_dst


to_build = [s for s in SPECS if (not ONLY or s[1] in ONLY)]
max_workers = min(8, max(1, len(to_build)))
with ThreadPoolExecutor(max_workers=max_workers) as ex:
    futs = [ex.submit(build_one, s) for s in to_build]
    for fut in as_completed(futs):
        fut.result()

# Import-check built extensions from BUILD_DIR
for idx, name, *_ in to_build:
    mod = importlib.import_module(name)
    assert mod.__file__.startswith(BUILD_DIR), f"Unexpected import path for {name}: {mod.__file__}"

print(f"BUILT & IMPORT-VERIFIED {len(to_build)}/{len(SPECS)} SM90a EXTENSIONS -> {BUILD_DIR}", flush=True)

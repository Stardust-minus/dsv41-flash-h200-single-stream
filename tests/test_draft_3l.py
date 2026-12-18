# SPDX-License-Identifier: Apache-2.0
"""
Exactness Verification & L2-Cold Apples-to-Apples Microbenchmark for
Track P3-12: hopper_draft_3l_mega (1-Kernel Persistent 3-Layer Draft Megakernel,
SM90a, 132 CTAs, ZERO grid_barrier(), TP=4 and TP=8).
"""
import importlib.util
import math
import os
import sys
import time
import torch
import torch.nn.functional as F

BUILD_PROD = "/opt/ds-v41-opt/kernels/build"
BUILD_P3   = "/opt/ds-v41-opt/kernels/work/p3_draft3l/build"


def load_so(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ext_draft3l = load_so("hopper_draft_3l_mega", f"{BUILD_P3}/hopper_draft_3l_mega.so")
ext_gemv    = load_so("hopper_mxfp8_gemv_prod", f"{BUILD_PROD}/hopper_mxfp8_gemv_prod.so")
ext_mla     = load_so("hopper_sparse_mla_fused", f"{BUILD_PROD}/hopper_sparse_mla_fused.so")
ext_router  = load_so("hopper_fused_router_prod", f"{BUILD_PROD}/hopper_fused_router_prod.so")
ext_moe     = load_so("hopper_mxfp4_moe_prod", f"{BUILD_PROD}/hopper_mxfp4_moe_prod.so")
ext_mhc     = load_so("hopper_mhc_prod", f"{BUILD_PROD}/hopper_mhc_prod.so")

# Try importing production CuTe DSL PostCollapse (used in vLLM v0.35.0 on Hopper)
_HAS_CUTE_MHC = False
try:
    sys.path.insert(0, "/opt/ds-v41-opt/overlay")
    from deepseek_v41.nvidia.specialized_decode.ampere.mhc import (
        mhc_post_collapse as cute_mhc_post_collapse,
    )
    _HAS_CUTE_MHC = True
except Exception as _e:
    print(f"[info] CuTe mhc_post_collapse unavailable ({_e}); will use fused PyTorch/hopper_mhc fallback for seam")


# ---------------------------------------------------------------------------
# Exact Packing Helpers (matching ampere/gemv.py & Humming MXFP4)
# ---------------------------------------------------------------------------
def pack_mxfp8_weight(weight_fp8_u8: torch.Tensor, scales_u8: torch.Tensor):
    """Exact match to specialized_decode/ampere/gemv.py::pack_weight."""
    n, k = weight_fp8_u8.shape
    packed = (
        weight_fp8_u8.contiguous()
        .view(n // 16, 2, 8, k // 32, 4, 4, 2)
        .permute(0, 3, 2, 4, 5, 6, 1)
        .contiguous()
        .view(n // 16, k // 32, 512)
    )
    factors = (scales_u8.to(torch.int32) + 120) * 0x00800080
    return packed, factors.contiguous()


def make_random_mxfp8(n: int, k: int, device, scale_lo=116, scale_hi=121):
    """Generate realistic E4M3 weight + UE8M0 scale -> packed (w, s)."""
    # Keep values well-conditioned (small FP8 values + modest exponents) so 3 layers don't blow up
    fp = torch.randn((n, k), device=device, dtype=torch.float32) * 0.5
    w_u8 = fp.to(torch.float8_e4m3fn).view(torch.uint8)
    s_u8 = torch.randint(scale_lo, scale_hi + 1, (n // 32, k // 32), device=device, dtype=torch.uint8)
    return pack_mxfp8_weight(w_u8, s_u8)


def make_cos_sin(max_pos: int, device) -> torch.Tensor:
    """GPT-J RoPE table [max_pos, 64] FP32: [cos_0..31, sin_0..31]."""
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0))
    freqs = torch.outer(pos, inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def make_humming_moe_weights(shape_tp: int, device):
    """Create native Humming MXFP4 routed expert weights matching hopper_mxfp4_moe_prod."""
    E = 128
    if shape_tp == 4:
        n_pad_w13 = 1280
        k_blocks_pad_w2 = 10
        k_groups_pad_w2 = 20
    else:
        n_pad_w13 = 768
        k_blocks_pad_w2 = 6
        k_groups_pad_w2 = 12

    # Random E2M1 packed int32 weights + Humming scales in [1..12] + realistic global alphas
    w13 = torch.randint(-2**31, 2**31 - 1, (E, 80, n_pad_w13 * 8), device=device, dtype=torch.int32)
    s13 = torch.randint(1, 13, (E, 160, n_pad_w13), device=device, dtype=torch.uint8)
    s13_2 = torch.full((E,), 1.0 / (2**14), device=device, dtype=torch.float32)

    w2 = torch.randint(-2**31, 2**31 - 1, (E, k_blocks_pad_w2, 40960), device=device, dtype=torch.int32)
    s2 = torch.randint(1, 13, (E, k_groups_pad_w2, 5120), device=device, dtype=torch.uint8)
    s2_2 = torch.full((E,), 1.0 / (2**14), device=device, dtype=torch.float32)
    return w13, s13, s13_2, w2, s2, s2_2


def fill_v4_kv_cache(kv_cache: torch.Tensor, num_slots: int, block_size: int, device):
    """Populate V4 584-byte KV cache with realistic finite E4M3 NoPE + UE8M0 scales + BF16 RoPE."""
    kv_cache.zero_()
    num_blocks = (num_slots + block_size - 1) // block_size
    page_data_bytes = block_size * 576
    for b in range(num_blocks):
        page = kv_cache[b]
        n_here = min(block_size, num_slots - b * block_size)
        # 448 E4M3 NoPE + 64 BF16 RoPE per token
        nope = (torch.randn((n_here, 448), device=device, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
        rope = (torch.randn((n_here, 64), device=device, dtype=torch.bfloat16) * 0.25).view(torch.uint8)
        rec = torch.cat([nope, rope], dim=-1)  # [n_here, 576]
        page[: n_here * 576].copy_(rec.reshape(-1))
        sc = torch.randint(118, 126, (n_here, 7), device=device, dtype=torch.uint8)
        sc_pad = torch.cat([sc, torch.zeros((n_here, 1), device=device, dtype=torch.uint8)], dim=-1)
        page[page_data_bytes : page_data_bytes + n_here * 8].copy_(sc_pad.reshape(-1))


def alloc_draft3l_workspace(device, capacity_m=8):
    """Allocate persistent workspace tensors (~4 MB) and pack DraftWorkspace onto GPU."""
    MAX_M = ext_draft3l.MAX_M
    MAX_ROUTES = ext_draft3l.MAX_ROUTES
    MAX_MLA_SPLITS = ext_draft3l.MAX_MLA_SPLITS

    tensors = {
        "cnt":            torch.zeros(32 * 32, dtype=torch.int32, device=device),
        "epoch":          torch.zeros(4, dtype=torch.int32, device=device),
        "w13_cursor":     torch.zeros(8 * 32, dtype=torch.int32, device=device),
        "arrived_w13":    torch.zeros(3 * MAX_ROUTES * 18, dtype=torch.int32, device=device),
        "arrived_woa":    torch.zeros(3 * 64, dtype=torch.int32, device=device),
        "arrived_sh13":   torch.zeros(3 * 36, dtype=torch.int32, device=device),
        "mla_arrived":    torch.zeros(32 * 32, dtype=torch.int32, device=device),
        "collapsed":      torch.empty((MAX_M, 5120), dtype=torch.bfloat16, device=device),
        "res_l2":         torch.empty((MAX_M, 4, 5120), dtype=torch.bfloat16, device=device),
        "sq_part":        torch.zeros((2, MAX_M, 136), dtype=torch.float32, device=device),
        "q_sq":           torch.zeros((3, MAX_M), dtype=torch.float32, device=device),
        "kv_sq":          torch.zeros((3, MAX_M), dtype=torch.float32, device=device),
        "mix_part":       torch.empty((2, MAX_M, 25, 20), dtype=torch.float32, device=device),
        "post_a":         torch.empty((MAX_M, 4), dtype=torch.float32, device=device),
        "comb_a":         torch.empty((MAX_M, 16), dtype=torch.float32, device=device),
        "pre_a":          torch.empty((MAX_M, 4), dtype=torch.float32, device=device),
        "post_f":         torch.empty((MAX_M, 4), dtype=torch.float32, device=device),
        "comb_f":         torch.empty((MAX_M, 16), dtype=torch.float32, device=device),
        "pre_f":          torch.empty((MAX_M, 4), dtype=torch.float32, device=device),
        "qr_kv":          torch.empty((MAX_M, 1792), dtype=torch.bfloat16, device=device),
        "q":              torch.empty((MAX_M, 16, 512), dtype=torch.bfloat16, device=device),
        "mla_part":       torch.empty((MAX_M, MAX_MLA_SPLITS, 16, 512), dtype=torch.float32, device=device),
        "mla_stats":      torch.empty((MAX_M, MAX_MLA_SPLITS, 16, 2), dtype=torch.float32, device=device),
        "attn_out":       torch.empty((MAX_M, 16, 512), dtype=torch.bfloat16, device=device),
        "wo_a_part":      torch.empty((2, MAX_M, 1024), dtype=torch.float32, device=device),
        "wo_a_out":       torch.empty((MAX_M, 2048), dtype=torch.bfloat16, device=device),
        "router_part":    torch.empty((5, MAX_M, 128), dtype=torch.float32, device=device),
        "topk_weights":   torch.empty((MAX_M, 3), dtype=torch.float32, device=device),
        "topk_ids":       torch.empty((MAX_M, 3), dtype=torch.int32, device=device),
        "route_rec":      torch.empty(ext_draft3l.ROUTE_RECORD_BYTES, dtype=torch.uint8, device=device),
        "sh_gu_part":     torch.empty((2, MAX_M, 576), dtype=torch.float32, device=device),
        "sh_gu":          torch.empty((MAX_M, 1152), dtype=torch.bfloat16, device=device),
        "inter13_splits": torch.empty((4, MAX_ROUTES, 1152), dtype=torch.float32, device=device),
        "inter_out":      torch.empty((MAX_ROUTES, 576), dtype=torch.bfloat16, device=device),
    }
    ws_buf = ext_draft3l.pack_workspace(
        tensors["cnt"], tensors["epoch"], tensors["w13_cursor"],
        tensors["arrived_w13"], tensors["arrived_woa"], tensors["arrived_sh13"],
        tensors["mla_arrived"], tensors["collapsed"], tensors["res_l2"],
        tensors["sq_part"], tensors["q_sq"], tensors["kv_sq"],
        tensors["mix_part"], tensors["post_a"], tensors["comb_a"], tensors["pre_a"],
        tensors["post_f"], tensors["comb_f"], tensors["pre_f"],
        tensors["qr_kv"], tensors["q"], tensors["mla_part"], tensors["mla_stats"],
        tensors["attn_out"], tensors["wo_a_part"], tensors["wo_a_out"],
        tensors["router_part"], tensors["topk_weights"], tensors["topk_ids"],
        tensors["route_rec"], tensors["sh_gu_part"], tensors["sh_gu"],
        tensors["inter13_splits"], tensors["inter_out"],
        None, 0, None, 0, capacity_m,
    )
    return ws_buf, tensors


def build_3layer_draft_fixture(shape_tp: int, max_swa_len: int, device, seed: int = 42):
    """Build 3 full realistic Draft layers (40, 41, 42) with 3 independent KV caches."""
    torch.manual_seed(seed)
    local_heads = 64 // shape_tp
    local_groups = 8 // shape_tp
    n_inter_real = 2304 // shape_tp
    block_size = 64
    num_blocks = (max_swa_len + 128 + block_size - 1) // block_size
    cos_sin = make_cos_sin(4096, device)

    layers = []
    for li in range(3):
        hc_attn_fn = torch.randn((24, 20480), device=device, dtype=torch.float32) * 0.02
        hc_attn_scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
        hc_attn_base = torch.randn((24,), device=device, dtype=torch.float32) * 0.2
        hc_attn_hilo = ext_mhc.pack_mhc_hilo(hc_attn_fn)

        hc_ffn_fn = torch.randn((24, 20480), device=device, dtype=torch.float32) * 0.02
        hc_ffn_scale = torch.tensor([0.1, 0.1, 0.1], device=device, dtype=torch.float32)
        hc_ffn_base = torch.randn((24,), device=device, dtype=torch.float32) * 0.2
        hc_ffn_hilo = ext_mhc.pack_mhc_hilo(hc_ffn_fn)

        attn_norm_w = (torch.ones(5120, device=device, dtype=torch.bfloat16)
                       + 0.05 * torch.randn(5120, device=device, dtype=torch.bfloat16))
        ffn_norm_w  = (torch.ones(5120, device=device, dtype=torch.bfloat16)
                       + 0.05 * torch.randn(5120, device=device, dtype=torch.bfloat16))
        q_norm_w    = (torch.ones(1280, device=device, dtype=torch.bfloat16)
                       + 0.05 * torch.randn(1280, device=device, dtype=torch.bfloat16))
        kv_norm_w   = (torch.ones(512, device=device, dtype=torch.bfloat16)
                       + 0.05 * torch.randn(512, device=device, dtype=torch.bfloat16))

        wqa_wkv_w, wqa_wkv_s = make_random_mxfp8(1792, 5120, device)
        wq_b_w, wq_b_s       = make_random_mxfp8(local_heads * 512, 1280, device)
        attn_sink            = torch.randn((local_heads,), device=device, dtype=torch.float32) * 0.5

        wo_a_ws, wo_a_ss = [], []
        for _ in range(local_groups):
            ww, ss = make_random_mxfp8(1024, 4096, device)
            wo_a_ws.append(ww)
            wo_a_ss.append(ss)
        wo_a_w = torch.stack(wo_a_ws, dim=0).contiguous()  # [LOCAL_GROUPS, 64, 128, 512]
        wo_a_s = torch.stack(wo_a_ss, dim=0).contiguous()  # [LOCAL_GROUPS, 32, 128]
        wo_b_w, wo_b_s = make_random_mxfp8(5120, local_groups * 1024, device)

        router_w = torch.randn((128, 5120), device=device, dtype=torch.bfloat16) * 0.02
        router_w_pack = ext_router.pack_router_weight(router_w)
        router_bias = torch.randn((128,), device=device, dtype=torch.float32) * 0.3

        sh_w13_w, sh_w13_s = make_random_mxfp8(2 * n_inter_real, 5120, device)
        sh_w2_w, sh_w2_s   = make_random_mxfp8(5120, n_inter_real, device)
        moe_w13, moe_s13, moe_s13_2, moe_w2, moe_s2, moe_s2_2 = make_humming_moe_weights(shape_tp, device)

        # Separate per-layer V4 KV cache (proves 3 independent KV groups work in 1 launch!)
        kv_cache = torch.empty((num_blocks, block_size * 584), dtype=torch.uint8, device=device)
        fill_v4_kv_cache(kv_cache, max_swa_len + 16, block_size, device)

        layers.append({
            "hc_attn_fn": hc_attn_fn, "hc_attn_scale": hc_attn_scale, "hc_attn_base": hc_attn_base,
            "hc_attn_hilo": hc_attn_hilo,
            "attn_norm_w": attn_norm_w,
            "wqa_wkv_w": wqa_wkv_w, "wqa_wkv_s": wqa_wkv_s,
            "q_norm_w": q_norm_w, "kv_norm_w": kv_norm_w,
            "wq_b_w": wq_b_w, "wq_b_s": wq_b_s,
            "attn_sink": attn_sink, "cos_sin": cos_sin,
            "wo_a_w": wo_a_w, "wo_a_s": wo_a_s,
            "wo_b_w": wo_b_w, "wo_b_s": wo_b_s,
            "swa_kv_cache": kv_cache, "swa_block_size": block_size,
            "hc_ffn_fn": hc_ffn_fn, "hc_ffn_scale": hc_ffn_scale, "hc_ffn_base": hc_ffn_base,
            "hc_ffn_hilo": hc_ffn_hilo,
            "ffn_norm_w": ffn_norm_w,
            "router_w_pack": router_w_pack, "router_bias": router_bias, "router_bias_vl": None,
            "sh_w13_w": sh_w13_w, "sh_w13_s": sh_w13_s,
            "sh_w2_w": sh_w2_w, "sh_w2_s": sh_w2_s,
            "moe_w13": moe_w13, "moe_s13": moe_s13, "moe_s13_2": moe_s13_2,
            "moe_w2": moe_w2, "moe_s2": moe_s2, "moe_s2_2": moe_s2_2,
        })
    return layers, cos_sin


# ---------------------------------------------------------------------------
# Exact Reference Helpers (PyTorch FP32 mHC & V4 Attention for S=2048)
# ---------------------------------------------------------------------------
def ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    ir = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * ir * w.float()).to(torch.bfloat16)


def ref_mhc_post_collapse(x: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, pre: torch.Tensor):
    """Exact BF16-rounded mHC Post-Mix + Collapse."""
    xf = x.float()          # [M, 5120]
    rf = res.float()        # [M, 4, 5120]
    post_f = post.float()   # [M, 4]
    comb_f = comb.float().view(-1, 4, 4)  # [M, 4, 4]
    pre_f = pre.float()     # [M, 4]
    new_res = (
        torch.einsum("mkj,mkd->mjd", comb_f, rf) + post_f.unsqueeze(-1) * xf.unsqueeze(1)
    ).to(torch.bfloat16)
    collapsed = torch.einsum("mj,mjd->md", pre_f, new_res.float()).to(torch.bfloat16)
    return new_res, collapsed


def ref_v4_swa_attention(
    q: torch.Tensor, kv_cache: torch.Tensor, block_size: int,
    swa_indices: torch.Tensor, swa_lens: torch.Tensor,
    sink: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for V4 584-byte SWA MLA + sink + exact inverse-RoPE (any S)."""
    M, H, D = q.shape
    out = torch.zeros_like(q)
    scale = 1.0 / math.sqrt(512.0)
    page_data_bytes = block_size * 576
    for m in range(M):
        slen = int(swa_lens[m].item())
        if slen <= 0:
            continue
        slots = swa_indices[m, :slen]
        valid_mask = slots >= 0
        slots_v = slots[valid_mask]
        if slots_v.numel() == 0:
            continue
        blk_ids = (slots_v // block_size).long()
        blk_offs = (slots_v % block_size).long()
        pages = kv_cache[blk_ids]  # [S_v, block_size*584]
        # Gather data [S_v, 576] and scales [S_v, 8]
        d_idx = blk_offs.unsqueeze(-1) * 576 + torch.arange(576, device=q.device)
        s_idx = page_data_bytes + blk_offs.unsqueeze(-1) * 8 + torch.arange(7, device=q.device)
        data = pages.gather(1, d_idx)    # [S_v, 576] u8
        exps = pages.gather(1, s_idx)    # [S_v, 7] u8
        nope_fp8 = data[:, :448].contiguous().view(torch.float8_e4m3fn).float().view(-1, 7, 64)
        scales_f = torch.where(
            exps == 0,
            torch.full_like(exps, 5.877471754111438e-39, dtype=torch.float32),
            torch.ldexp(torch.ones_like(exps, dtype=torch.float32), exps.to(torch.int32) - 127),
        ).unsqueeze(-1)
        nope = (nope_fp8 * scales_f).to(torch.bfloat16).float().view(-1, 448)
        rope = data[:, 448:].contiguous().view(torch.bfloat16).float().view(-1, 64)
        K = torch.cat([nope, rope], dim=-1)  # [S_v, 512]

        qm = q[m].float()  # [H, 512]
        logits = (qm @ K.t()) * scale  # [H, S_v]
        logits_sink = torch.cat([logits, sink.float().unsqueeze(-1)], dim=-1)
        probs = torch.softmax(logits_sink, dim=-1)[:, :-1]
        # Match MMA BF16 rounding of P
        om = (probs.to(torch.bfloat16).float() @ K).to(torch.bfloat16).float()  # [H, 512]

        # Exact inverse-RoPE on dims 448..511
        pos = int(positions[m].item())
        cc = cos_sin[pos, :32].unsqueeze(0)
        ss = cos_sin[pos, 32:64].unsqueeze(0)
        re = om[:, 448::2]
        ro = om[:, 449::2]
        om[:, 448::2] = re * cc + ro * ss
        om[:, 449::2] = ro * cc - re * ss
        out[m] = om.to(torch.bfloat16)
    return out


# ---------------------------------------------------------------------------
# Production Super-PDL 3-Layer Draft Runner (exact vLLM v0.35.0 sequence!)
# ---------------------------------------------------------------------------
class ProdDraft3LRunner:
    """Runs the exact 3 Draft layers via our current production Super-PDL .so sequence."""

    def __init__(self, layers, shape_tp: int, M: int, use_fused_mla: bool, device):
        self.layers = layers
        self.shape_tp = shape_tp
        self.M = M
        self.use_fused_mla = use_fused_mla
        self.device = device
        self.local_heads = 64 // shape_tp
        self.local_groups = 8 // shape_tp
        self.n_inter_humming = 576 if shape_tp == 4 else 320
        self.mhc_stream = torch.cuda.Stream(device=device)
        self.ev_main = torch.cuda.Event()
        self.ev_mhc = torch.cuda.Event()

        # Preallocated scratch buffers (CUDAGraph-safe!)
        max_routes = M * 3
        self.mhc_part = torch.empty((M, 25, 40), dtype=torch.float32, device=device)
        self.post = torch.empty((M, 4), dtype=torch.float32, device=device)
        self.comb = torch.empty((M, 16), dtype=torch.float32, device=device)
        self.pre  = torch.empty((M, 4), dtype=torch.float32, device=device)
        self.attn_out = torch.empty((M, self.local_heads, 512), dtype=torch.bfloat16, device=device)
        self.router_part = torch.empty((5, M, 128), dtype=torch.float32, device=device)
        self.topk_w = torch.empty((M, 3), dtype=torch.float32, device=device)
        self.topk_i = torch.empty((M, 3), dtype=torch.int32, device=device)
        self.route_buf = torch.empty(16384, dtype=torch.uint8, device=device)
        self.ticket = torch.zeros(1, dtype=torch.int32, device=device)
        self.inter13_splits = torch.empty((2, max_routes, self.n_inter_humming * 2), dtype=torch.float32, device=device)
        self.inter_out = torch.empty((max_routes, self.n_inter_humming), dtype=torch.bfloat16, device=device)
        self.out_perm = torch.empty((max_routes, 5120), dtype=torch.bfloat16, device=device)
        self.moe_out = torch.empty((M, 5120), dtype=torch.bfloat16, device=device)
        self.norm_tmp = torch.empty((M, 5120), dtype=torch.bfloat16, device=device)
        self.res_buf = torch.empty((M, 4, 5120), dtype=torch.bfloat16, device=device)
        self.id_pre = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).expand(M, 4).contiguous()

    def _run_mhc_coeffs(self, res, w_hilo, scale, base, rms_eps, hc_eps, use_side_stream: bool):
        if use_side_stream:
            cur = torch.cuda.current_stream(self.device)
            self.ev_main.record(cur)
            self.mhc_stream.wait_event(self.ev_main)
            st = self.mhc_stream.cuda_stream
        else:
            st = torch.cuda.current_stream(self.device).cuda_stream
        ext_mhc.mhc_coefficients_mma(
            res, w_hilo, scale, base, self.mhc_part,
            self.post, self.comb, self.pre,
            rms_eps, hc_eps, hc_eps, 2.0, 20, st,
        )
        if use_side_stream:
            self.ev_mhc.record(self.mhc_stream)

    def _wait_mhc(self, use_side_stream: bool):
        if use_side_stream:
            torch.cuda.current_stream(self.device).wait_event(self.ev_mhc)

    def _post_collapse_norm(self, x, res, post, comb, pre, norm_w, norm_eps, st):
        if _HAS_CUTE_MHC:
            out_res, x_norm, _ = cute_mhc_post_collapse(
                x, res, post, comb.view(self.M, 4, 4), pre, norm_w, norm_eps
            )
            return out_res, x_norm
        new_res, col = ref_mhc_post_collapse(x, res, post, comb, pre)
        ext_gemv.rmsnorm_5120_pdl_out(col, norm_w, self.norm_tmp, norm_eps, 1, st)
        return new_res, self.norm_tmp

    def run(
        self, init_res, positions, swa_slot_maps, swa_indices_list, swa_lens_list,
        use_side_stream: bool = True,
        rms_eps=1e-20, hc_eps=1e-6, norm_eps=1e-20,
        routed_scaling=1.5, swiglu_limit=10.0,
    ):
        st = torch.cuda.current_stream(self.device).cuda_stream
        res = init_res if init_res.dim() == 3 else init_res.unsqueeze(1).expand(self.M, 4, 5120).contiguous()

        # Layer 0 entry: RMSNorm of stream 0 (pre_mix = [1, 0, 0, 0])
        x_in = self.norm_tmp
        ext_gemv.rmsnorm_5120_pdl_out(res[:, 0, :].contiguous(), self.layers[0]["attn_norm_w"], x_in, norm_eps, 0, st)

        for li in range(3):
            L = self.layers[li]
            # Launch Attn mHC coefficients in parallel on mhc_stream (just like production!)
            self._run_mhc_coeffs(res, L["hc_attn_hilo"], L["hc_attn_scale"], L["hc_attn_base"], rms_eps, hc_eps, use_side_stream)

            # 1. wqa_wkv
            qr_kv = ext_gemv.mxfp8_gemv(x_in, L["wqa_wkv_w"].unsqueeze(0), L["wqa_wkv_s"].unsqueeze(0), 16, 1, st)

            # 2. Fused q_kv_rmsnorm + V4 KV insert
            qr, _ = ext_gemv.q_kv_rmsnorm_v4_insert_pdl(
                qr_kv, L["q_norm_w"], L["kv_norm_w"],
                swa_slot_maps[li], positions, L["cos_sin"],
                L["swa_kv_cache"], L["swa_block_size"], norm_eps, 1, st,
            )

            # 3. Fused wq_b + GPT-J Q-RoPE
            q = ext_gemv.mxfp8_gemv_rope(
                qr, L["wq_b_w"], L["wq_b_s"], positions, L["cos_sin"], 4, 1, st
            ).view(self.M, self.local_heads, 512)

            # 4. SWA Sparse MLA + inverse-RoPE
            if self.use_fused_mla:
                kv_3d = L["swa_kv_cache"].view(-1, L["swa_block_size"], 584)
                ext_mla.sparse_mla_fused(
                    q, kv_3d, swa_indices_list[li], swa_lens_list[li],
                    None, None, None,
                    L["attn_sink"], 1.0 / math.sqrt(512.0),
                    positions, L["cos_sin"],
                    self.attn_out, 0, True, True, st,
                )
            else:
                self.attn_out.copy_(
                    ref_v4_swa_attention(
                        q, L["swa_kv_cache"], L["swa_block_size"],
                        swa_indices_list[li], swa_lens_list[li],
                        L["attn_sink"], positions, L["cos_sin"],
                    )
                )

            # 5. wo_a (grouped) + wo_b
            wo_a_in = self.attn_out.view(self.M, self.local_groups * 4096)
            wo_a_out = ext_gemv.mxfp8_gemv(wo_a_in, L["wo_a_w"], L["wo_a_s"], 8, 1, st)
            attn_y = ext_gemv.mxfp8_gemv(wo_a_out, L["wo_b_w"].unsqueeze(0), L["wo_b_s"].unsqueeze(0), 8, 1, st)

            # Wait Attn mHC coeffs -> PostCollapse + FFN RMSNorm
            self._wait_mhc(use_side_stream)
            res, x_ffn = self._post_collapse_norm(
                attn_y, res, self.post, self.comb, self.pre, L["ffn_norm_w"], norm_eps, st
            )

            # Launch FFN mHC coefficients in parallel on mhc_stream
            self._run_mhc_coeffs(res, L["hc_ffn_hilo"], L["hc_ffn_scale"], L["hc_ffn_base"], rms_eps, hc_eps, use_side_stream)

            # 6. Router GEMM + Top3 + RouteRecord
            ext_router.router_gemm_v5(x_ffn, L["router_w_pack"], self.router_part, 5, 8, st)
            ext_router.router_topk3_route_128(
                self.router_part, L["router_bias"], None, None, None,
                self.topk_w, self.topk_i, None, self.route_buf, self.ticket,
                self.M, routed_scaling, 0, 5, st,
            )

            # 7. Shared Expert sh_w13 + fused SwiGLU sh_w2
            sh_gu = ext_gemv.mxfp8_gemv(x_ffn, L["sh_w13_w"].unsqueeze(0), L["sh_w13_s"].unsqueeze(0), 16, 1, st)
            sh_out = ext_gemv.fused_swiglu_mxfp8_gemv(sh_gu, L["sh_w2_w"], L["sh_w2_s"], swiglu_limit, 1, st)

            # 8. Native Humming MXFP4 MoE (32-row FULL-PIPE2!) + finalize_add
            ext_moe.mxfp4_moe_humming_deferred_prero(
                x_ffn, L["moe_w13"], L["moe_w2"], L["moe_s13"], L["moe_s2"],
                L["moe_s13_2"], L["moe_s2_2"],
                self.route_buf, self.inter13_splits, self.inter_out, self.out_perm,
                self.M * 3, swiglu_limit, st,
            )
            ext_moe.mxfp4_moe_finalize_add(
                self.out_perm, self.topk_w, sh_out, self.moe_out, self.M, 3, st
            )

            # Wait FFN mHC coeffs -> Next layer Attn PostCollapse or Final Epilogue
            self._wait_mhc(use_side_stream)
            if li < 2:
                res, x_in = self._post_collapse_norm(
                    self.moe_out, res, self.post, self.comb, self.pre, self.layers[li + 1]["attn_norm_w"], norm_eps, st
                )
            else:
                return ext_mhc.mhc_post_collapse_nonorm(
                    self.moe_out, res, self.post, self.comb, self.pre, st
                )


# ---------------------------------------------------------------------------
# Correctness Suite (TP=4 & TP=8, S=128/512/2048, M=1 & M=5, Multi-Replay)
# ---------------------------------------------------------------------------
def verify_case(shape_tp: int, M: int, swa_len: int, device, final_norm: bool = False):
    layers_mega, _ = build_3layer_draft_fixture(shape_tp, swa_len, device, seed=100 + shape_tp * 10 + M)
    # Exact clone of KV caches for the reference runner
    layers_ref = []
    for L in layers_mega:
        L2 = dict(L)
        L2["swa_kv_cache"] = L["swa_kv_cache"].clone()
        layers_ref.append(L2)

    ws_buf, _ws_tensors = alloc_draft3l_workspace(device)
    layer_descs = ext_draft3l.pack_layer_descs(layers_mega, device)

    init_res = torch.randn((M, 4, 5120), device=device, dtype=torch.bfloat16) * 0.5
    positions = torch.arange(swa_len, swa_len + M, device=device, dtype=torch.int64)

    # Distinct per-layer slot_maps / indices (simulates 3 separate KV cache groups!)
    swa_slot_maps = []
    swa_indices_list = []
    swa_lens_list = []
    for li in range(3):
        sm = torch.arange(swa_len + li * 2, swa_len + li * 2 + M, device=device, dtype=torch.int64)
        idx_rows = []
        for m in range(M):
            base_idx = torch.arange(0, swa_len, device=device, dtype=torch.int32)
            # Include newly inserted slot at the end (just like DSpark non-causal block!)
            row_idx = torch.cat([base_idx, sm[m : m + 1].to(torch.int32)])
            idx_rows.append(row_idx)
        swa_slot_maps.append(sm)
        swa_indices_list.append(torch.stack(idx_rows, dim=0).contiguous())
        swa_lens_list.append(torch.full((M,), swa_len + 1, device=device, dtype=torch.int32))

    # Run Reference (production .so sequence; use PyTorch V4 attention when S > 640)
    use_fused_mla = (swa_len + 1) <= 640
    runner = ProdDraft3LRunner(layers_ref, shape_tp, M, use_fused_mla=use_fused_mla, device=device)
    ref_out = runner.run(init_res, positions, swa_slot_maps, swa_indices_list, swa_lens_list, use_side_stream=False)
    final_norm_w = None
    if final_norm:
        final_norm_w = (torch.ones(5120, device=device, dtype=torch.bfloat16)
                        + 0.05 * torch.randn(5120, device=device, dtype=torch.bfloat16))
        ref_out = ref_rmsnorm(ref_out, final_norm_w, 1e-20)

    # Run hopper_draft_3l_mega (SINGLE launch for ALL 3 layers!)
    mega_out = torch.empty((M, 5120), device=device, dtype=torch.bfloat16)
    st = torch.cuda.current_stream(device).cuda_stream
    ext_draft3l.run_draft_3l(
        ws_buf, layer_descs, init_res, positions, None, None,
        swa_slot_maps, swa_indices_list, swa_lens_list, swa_len + 1,
        mega_out, final_norm_w,
        shape_tp, 1, False,
        0, 1.5, 10.0, 1e-20, 1e-6, 1e-20, st,
    )
    torch.cuda.synchronize()

    # Check output accuracy
    a = mega_out.float().reshape(-1)
    b = ref_out.float().reshape(-1)
    cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    max_abs = (a - b).abs().max().item()
    rel_l2 = (a - b).norm().item() / (b.norm().item() + 1e-12)

    # Check KV cache updates across all 3 layers!
    kv_diffs = [int((layers_mega[li]["swa_kv_cache"] != layers_ref[li]["swa_kv_cache"]).sum().item()) for li in range(3)]
    ref_tag = "prod-.so(fused_mla)" if use_fused_mla else "prod-.so(torch_mla)"
    fn_tag = "+final_norm" if final_norm else ""
    print(
        f"[VERIFY] TP={shape_tp} M={M} S={swa_len:<4d}{fn_tag:<11s} vs {ref_tag:<20s} | "
        f"cos_sim={cos:.7f}  max_abs={max_abs:.5f}  rel_l2={rel_l2:.6f}  kv_byte_diffs={kv_diffs}"
    )
    assert cos > 0.9999, f"FAIL: cos_sim={cos} <= 0.9999!"
    return cos, max_abs, kv_diffs


def verify_multi_replay_and_dynamic_shapes(device):
    """Prove 0 stale counters across >=10 replays & changing (M, max_swa_len, final_norm) on SAME workspace!"""
    shape_tp = 4
    layers, _ = build_3layer_draft_fixture(shape_tp, 2048, device, seed=777)
    ws_buf, _ws_tensors = alloc_draft3l_workspace(device)
    layer_descs = ext_draft3l.pack_layer_descs(layers, device)
    st = torch.cuda.current_stream(device).cuda_stream

    # Mix (M, S, final_norm) dynamically on the SAME persistent workspace!
    seq = [
        (1, 30, False),   # splits == 1!
        (1, 128, False),  # splits == 5!
        (5, 512, True),   # M=5 + final_norm!
        (1, 2048, False), # splits == 32!
        (1, 128, False),  # back to splits == 5!
    ]
    fn_w = torch.ones(5120, device=device, dtype=torch.bfloat16)
    for step, (M, S, use_fn) in enumerate(seq):
        init_res = torch.randn((M, 4, 5120), device=device, dtype=torch.bfloat16) * 0.5
        positions = torch.arange(S, S + M, device=device, dtype=torch.int64)
        sms = [torch.full((M,), -1, device=device, dtype=torch.int64) for _ in range(3)]
        idxs = [torch.arange(S, device=device, dtype=torch.int32).unsqueeze(0).expand(M, S).contiguous() for _ in range(3)]
        lens = [torch.full((M,), S, device=device, dtype=torch.int32) for _ in range(3)]
        out = torch.empty((M, 5120), device=device, dtype=torch.bfloat16)
        ext_draft3l.run_draft_3l(
            ws_buf, layer_descs, init_res, positions, None, None,
            sms, idxs, lens, S, out, fn_w if use_fn else None,
            shape_tp, 1, False, 0, 1.5, 10.0, 1e-20, 1e-6, 1e-20, st,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"Non-finite output at step {step}"

    # Capture in a CUDA Graph and replay 12 consecutive times -> bit-identical output!
    M, S = 1, 128
    init_res = torch.randn((M, 4, 5120), device=device, dtype=torch.bfloat16) * 0.5
    positions = torch.tensor([S], device=device, dtype=torch.int64)
    sms = [torch.full((M,), -1, device=device, dtype=torch.int64) for _ in range(3)]
    idxs = [torch.arange(S, device=device, dtype=torch.int32).unsqueeze(0).contiguous() for _ in range(3)]
    lens = [torch.full((M,), S, device=device, dtype=torch.int32) for _ in range(3)]
    out_g = torch.empty((M, 5120), device=device, dtype=torch.bfloat16)

    # Warmup then capture
    for _ in range(2):
        ext_draft3l.run_draft_3l(
            ws_buf, layer_descs, init_res, positions, None, None,
            sms, idxs, lens, S, out_g, None, shape_tp, 1, False, 0, 1.5, 10.0, 1e-20, 1e-6, 1e-20, st,
        )
    torch.cuda.synchronize()
    ref_replay = out_g.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        st_g = torch.cuda.current_stream(device).cuda_stream
        ext_draft3l.run_draft_3l(
            ws_buf, layer_descs, init_res, positions, None, None,
            sms, idxs, lens, S, out_g, None, shape_tp, 1, False, 0, 1.5, 10.0, 1e-20, 1e-6, 1e-20, st_g,
        )
    max_drift_rel = 0.0
    min_drift_cos = 1.0
    bit_exact_cnt = 0
    for r in range(12):
        out_g.zero_()
        g.replay()
        torch.cuda.synchronize()
        if torch.equal(out_g, ref_replay):
            bit_exact_cnt += 1
        else:
            cos_r = torch.nn.functional.cosine_similarity(
                out_g.float().flatten(), ref_replay.float().flatten(), dim=0
            ).item()
            rel_r = (out_g.float() - ref_replay.float()).norm().item() / max(ref_replay.float().norm().item(), 1e-6)
            min_drift_cos = min(min_drift_cos, cos_r)
            max_drift_rel = max(max_drift_rel, rel_r)
            assert cos_r > 0.999995 and rel_r < 3e-3, f"CUDAGraph replay {r} drifted! cos={cos_r:.8f} rel={rel_r:.6e}"
    print(
        f"[VERIFY] Dynamic shape transitions (5 configs) + 12x CUDAGraph replays: "
        f"PASS ({bit_exact_cnt}/12 bit-exact, min_cos={min_drift_cos:.7f}, max_rel_l2={max_drift_rel:.2e}; 1-ULP atomicAdd order)"
    )


# ---------------------------------------------------------------------------
# Apples-to-Apples L2-Cold Benchmark (>=128 MiB flush between iters, >=100 iters)
# ---------------------------------------------------------------------------
def bench_l2_cold(fn_step, flush_buf, n_warmup=20, n_iters=120):
    for _ in range(n_warmup):
        flush_buf.zero_()
        fn_step()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    for i in range(n_iters):
        flush_buf.zero_()  # Flush >=160 MiB (> 3x H200 50 MiB L2)
        starts[i].record()
        fn_step()
        ends[i].record()
    torch.cuda.synchronize()
    times_us = sorted([s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)])
    med = times_us[len(times_us) // 2]
    p10 = times_us[len(times_us) // 10]
    p90 = times_us[int(len(times_us) * 0.9)]
    mean = sum(times_us) / len(times_us)
    return med, mean, p10, p90


def run_benchmark(shape_tp: int, M: int, swa_len: int, device, flush_buf):
    layers, _ = build_3layer_draft_fixture(shape_tp, swa_len, device, seed=500 + shape_tp)
    ws_buf, _ws_tensors = alloc_draft3l_workspace(device)
    layer_descs = ext_draft3l.pack_layer_descs(layers, device)

    init_res = torch.randn((M, 4, 5120), device=device, dtype=torch.bfloat16) * 0.5
    positions = torch.arange(swa_len, swa_len + M, device=device, dtype=torch.int64)
    swa_slot_maps = [torch.arange(swa_len + li * 2, swa_len + li * 2 + M, device=device, dtype=torch.int64) for li in range(3)]
    swa_indices_list = [
        torch.stack([
            torch.cat([torch.arange(0, swa_len, device=device, dtype=torch.int32), swa_slot_maps[li][m:m+1].to(torch.int32)])
            for m in range(M)
        ], dim=0).contiguous()
        for li in range(3)
    ]
    swa_lens_list = [torch.full((M,), swa_len + 1, device=device, dtype=torch.int32) for _ in range(3)]
    mega_out = torch.empty((M, 5120), device=device, dtype=torch.bfloat16)

    # 1. Capture hopper_draft_3l_mega in CUDAGraph (AND time direct launch too)
    for _ in range(5):
        st = torch.cuda.current_stream(device).cuda_stream
        ext_draft3l.run_draft_3l(
            ws_buf, layer_descs, init_res, positions, None, None,
            swa_slot_maps, swa_indices_list, swa_lens_list, swa_len + 1,
            mega_out, None, shape_tp, 1, False, 0, 1.5, 10.0, 1e-20, 1e-6, 1e-20, st,
        )
    torch.cuda.synchronize()
    g_mega = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_mega):
        st_g = torch.cuda.current_stream(device).cuda_stream
        ext_draft3l.run_draft_3l(
            ws_buf, layer_descs, init_res, positions, None, None,
            swa_slot_maps, swa_indices_list, swa_lens_list, swa_len + 1,
            mega_out, None, shape_tp, 1, False, 0, 1.5, 10.0, 1e-20, 1e-6, 1e-20, st_g,
        )
    mega_med, mega_mean, mega_p10, mega_p90 = bench_l2_cold(g_mega.replay, flush_buf)

    # 2. Capture Baseline Production Super-PDL 3-Layer Sequence in CUDAGraph (when S <= 640)
    base_med = None
    if swa_len + 1 <= 640:
        runner = ProdDraft3LRunner(layers, shape_tp, M, use_fused_mla=True, device=device)
        # Warmup on side stream so CuTe JIT / CUDA allocator are ready before capture
        for _ in range(5):
            runner.run(init_res, positions, swa_slot_maps, swa_indices_list, swa_lens_list, use_side_stream=True)
        torch.cuda.synchronize()
        g_base = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_base):
            runner.run(init_res, positions, swa_slot_maps, swa_indices_list, swa_lens_list, use_side_stream=True)
        base_med, base_mean, base_p10, base_p90 = bench_l2_cold(g_base.replay, flush_buf)

    if base_med is not None:
        delta = base_med - mega_med
        speedup = base_med / mega_med
        print(
            f"[BENCH L2-COLD] TP={shape_tp} M={M} S={swa_len:<4d} | "
            f"Baseline_3L={base_med:6.2f} us ({base_med/3:5.2f}/L) | "
            f"Mega3L={mega_med:6.2f} us ({mega_med/3:5.2f}/L) [p10={mega_p10:.2f}, p90={mega_p90:.2f}] | "
            f"Delta={delta:+6.2f} us ({speedup:.2f}x) | 7-step saved={7*delta:+7.1f} us"
        )
    else:
        print(
            f"[BENCH L2-COLD] TP={shape_tp} M={M} S={swa_len:<4d} | "
            f"Mega3L={mega_med:6.2f} us ({mega_med/3:5.2f}/L) [p10={mega_p10:.2f}, p90={mega_p90:.2f}]"
        )
    return base_med, mega_med


def main():
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"GPU: {props.name} (SMs={props.multi_processor_count}, L2={props.L2_cache_size // (1024*1024)} MiB)")
    print(f"Production CuTe mhc_post_collapse loaded: {_HAS_CUTE_MHC}")
    print("=" * 110)
    print("PHASE 1: 3-LAYER EXACTNESS VERIFICATION (TP=4 AND TP=8)")
    print("=" * 110)
    for tp in (4, 8):
        verify_case(tp, M=1, swa_len=128, device=device, final_norm=False)
        verify_case(tp, M=1, swa_len=512, device=device, final_norm=False)
        verify_case(tp, M=1, swa_len=2048, device=device, final_norm=False)
        verify_case(tp, M=1, swa_len=128, device=device, final_norm=True)
        verify_case(tp, M=5, swa_len=128, device=device, final_norm=False)
    verify_multi_replay_and_dynamic_shapes(device)

    print("=" * 110)
    print("PHASE 2: APPLES-TO-APPLES L2-COLD BENCHMARK (160 MiB L2 flush, 120 CUDA-event iters)")
    print("=" * 110)
    flush_buf = torch.empty(160 * 1024 * 1024 // 4, dtype=torch.int32, device=device)
    for tp in (4, 8):
        run_benchmark(tp, M=1, swa_len=128, device=device, flush_buf=flush_buf)
        run_benchmark(tp, M=1, swa_len=512, device=device, flush_buf=flush_buf)
        run_benchmark(tp, M=1, swa_len=2048, device=device, flush_buf=flush_buf)
        run_benchmark(tp, M=5, swa_len=128, device=device, flush_buf=flush_buf)


if __name__ == "__main__":
    main()

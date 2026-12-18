# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Sequester AG (adapted from Sequester-AG/ds41h) and DeepSeek-V4.1 Hopper Optimization Contributors.
# Ideas adapted from Sequester-AG/ds41h (Apache-2.0) and BRRR (Apache-2.0).
"""Python wrapper for Hopper SM90a Prefill SXM NVSwitch Collectives."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

_EXT: Any = None


def load_prefill_comm_ext(verbose: bool = False) -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT
    from .quantization import _load_hopper_ext

    _EXT = _load_hopper_ext("hopper_prefill_comm")
    if _EXT is None:
        raise RuntimeError("Pre-compiled hopper_prefill_comm.so not found")
    return _EXT


class SxmPrefillComm:
    """Reusable NVSwitch / NV18 communicator for prefill_sp.py (world in {2, 4, 8}).

    Allocates a single symmetric memory arena (`data_bytes + ctrl_bytes`):
      - Default `data_bytes = 336 MiB` (fits full chunk T=32768, D=5120 BF16 = 335.54 MB
        for 100% zero-copy AG/RS and non-stalling Producer-Consumer pipelined P2P!).
      - Supports NVSwitch hardware multicast (`multimem.st`, `multimem.ld_reduce`,
        `multimem.red` 1-instruction barriers), Producer-Consumer pipelined P2P (~350 GB/s),
        0-SM Copy-Engine zero-copy AG (~380 GB/s), and automatic P2P fallback when
        `multicast_ptr == 0`.
    """

    # AllGather modes
    AG_AUTO = 0         # Pipelined P2P / Zero-Copy concurrent P2P (~350+ GB/s)
    AG_MULTIMEM = 1     # Explicit NVSwitch multimem.st (zero-copy or L2-tiled)
    AG_TILED_P2P = 2    # Explicit L2-tiled P2P fallback

    # ReduceScatter modes
    MODE_AUTO = 0            # Pipelined P2P FP32 (~350+ GB/s, 0.0 bit-exact FP32!)
    MODE_MULTIMEM_ACC_F32 = 1  # NVSwitch multimem.ld_reduce.acc::f32
    MODE_MULTIMEM_BF16 = 2     # NVSwitch multimem.ld_reduce.bf16x2
    MODE_TILED_P2P_FP32 = 3    # L2-tiled P2P FP32 (unlimited tensor size)
    MODE_PIPE_P2P_FP32 = 4     # Producer-Consumer pipelined P2P FP32

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        data_bytes: int = 336 * 1024 * 1024,
        device: torch.device | None = None,
    ) -> None:
        self.ext = load_prefill_comm_ext()
        self.group = group if group is not None else dist.group.WORLD
        self.rank = dist.get_rank(self.group)
        self.world = dist.get_world_size(self.group)
        if self.world not in (2, 4, 8):
            raise ValueError(f"SxmPrefillComm supports world in (2, 4, 8), got {self.world}")

        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device

        data_bytes = max(4 * 1024 * 1024, ((data_bytes + 255) // 256) * 256)
        ctrl_bytes = int(self.ext.ctrl_bytes())
        total_bytes = data_bytes + ctrl_bytes

        self.data_cap = data_bytes
        self.ctrl_bytes = ctrl_bytes
        self.buf = symm_mem.empty((total_bytes,), dtype=torch.uint8, device=device)
        self.buf[data_bytes:].zero_()
        self.hdl = symm_mem.rendezvous(self.buf, self.group)

        self.mc_base = int(self.hdl.multicast_ptr or 0)
        self.local_base = int(self.hdl.buffer_ptrs[self.rank])
        self.peer_bases = [int(self.hdl.buffer_ptrs[r]) for r in range(self.world)]
        self.supports_multicast = self.mc_base != 0

        torch.cuda.synchronize(device)
        dist.barrier(group=self.group)

    def symm_view(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        byte_offset: int = 0,
    ) -> torch.Tensor:
        """Return a zero-copy tensor view backed by the symmetric data arena."""
        assert byte_offset % 16 == 0, "byte_offset must be 16-byte aligned"
        numel = 1
        for s in shape:
            numel *= s
        elem_size = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * elem_size
        if byte_offset + nbytes > self.data_cap:
            raise ValueError(
                f"symm_view {shape} {dtype} ({nbytes} B) at offset {byte_offset} "
                f"exceeds data_cap={self.data_cap}"
            )
        return self.buf[byte_offset : byte_offset + nbytes].view(dtype).view(shape)

    def barrier(self) -> None:
        self.ext.sxm_barrier(
            self.mc_base, self.local_base, self.peer_bases,
            self.data_cap, self.rank, self.world,
        )

    def all_gather(
        self,
        src_local: torch.Tensor,
        dst_full: torch.Tensor,
        *,
        ag_mode: int = AG_AUTO,
        ncta: int = 0,
        tile_mb: int = 0,
        nchunks: int = 0,
    ) -> torch.Tensor:
        self.ext.sxm_all_gather(
            src_local, dst_full,
            self.mc_base, self.local_base, self.peer_bases,
            self.data_cap, self.rank, self.world,
            ag_mode, ncta, tile_mb, nchunks,
        )
        return dst_full

    def all_gather_ce(
        self,
        src_local: torch.Tensor,
        dst_full: torch.Tensor,
    ) -> torch.Tensor:
        """0-SM Copy-Engine zero-copy AllGather (dst_full must be a symm_view)."""
        self.ext.sxm_all_gather_ce(
            src_local, dst_full,
            self.mc_base, self.local_base, self.peer_bases,
            self.data_cap, self.rank, self.world,
        )
        return dst_full

    def all_gather_multi(
        self,
        src_list: list[torch.Tensor],
        dst_list: list[torch.Tensor],
        *,
        ag_mode: int = AG_AUTO,
        ncta: int = 0,
        tile_mb: int = 0,
        nchunks: int = 0,
    ) -> list[torch.Tensor]:
        self.ext.sxm_all_gather_multi(
            src_list, dst_list,
            self.mc_base, self.local_base, self.peer_bases,
            self.data_cap, self.rank, self.world,
            ag_mode, ncta, tile_mb, nchunks,
        )
        return dst_list

    def reduce_scatter_bf16(
        self,
        src_full: torch.Tensor,
        dst_local: torch.Tensor,
        *,
        mode: int = MODE_AUTO,
        ncta: int = 0,
        tile_mb: int = 0,
        nchunks: int = 0,
    ) -> torch.Tensor:
        self.ext.sxm_reduce_scatter_bf16(
            src_full, dst_local,
            self.mc_base, self.local_base, self.peer_bases,
            self.data_cap, self.rank, self.world,
            mode, ncta, tile_mb, nchunks,
        )
        return dst_local

    def reduce_scatter_add_bf16(
        self,
        src_full: torch.Tensor,
        addend_local: torch.Tensor,
        dst_local: torch.Tensor,
        *,
        mode: int = MODE_AUTO,
        ncta: int = 0,
        tile_mb: int = 0,
        nchunks: int = 0,
    ) -> torch.Tensor:
        self.ext.sxm_reduce_scatter_add_bf16(
            src_full, addend_local, dst_local,
            self.mc_base, self.local_base, self.peer_bases,
            self.data_cap, self.rank, self.world,
            mode, ncta, tile_mb, nchunks,
        )
        return dst_local

    def all_reduce_bf16(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        *,
        acc_f32: bool = True,
        ncta: int = 0,
        tile_mb: int = 0,
    ) -> torch.Tensor:
        self.ext.sxm_all_reduce_bf16(
            src, dst,
            self.mc_base, self.local_base, self.peer_bases,
            self.data_cap, self.rank, self.world,
            acc_f32, ncta, tile_mb,
        )
        return dst

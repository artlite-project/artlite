"""Q4_K tiles (144 B per row and super-block), word-major: the header words [word][row][4 B] of the per-row scale
records, then per super-block the code words [i 8][s 4][row][4 B] (a row's word (s, i): 8 consecutive k).
A word's bytes of 8 consecutive rows are a MMUL panel: the decode GEMV loads them as they lie, and they lie as the
prefill GEMMs' memtiles hold a slice ([i][s][row 16]: no walk on the way in).

Prefill: 16-row tiles take the tile-major path (GemmQ: ``_hcp`` collects the header slots in the staging buffer,
``_hdr_q4k`` expands them per K chunk; GemmQd: ``_hdr_sb`` per super-block; 1024-column tiles read their 1 KB header
as a slice-sized unit from 1 KB before the tile, ``hdr_skip``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..operators import templating
from .common import (
    DqKernels,
    KernelFn,
    Slot,
    TileFormat,
    collected_header,
    dq_kernel,
)

if TYPE_CHECKING:
    from ..array.model import MemType
    from ..gemm.gemm_q import GemmQOperator
    from ..gemm.geometry import Geometry
    from ..iron import Kernel

# GemmQ / GemmQd: the records' expansion (6-bit scales: ``gemm/scales6``), then the tile-major dequant
_GEMM = templating.source("artlite/formats/q4k.gemm.cc.jinja")


# the decode GEMV (``decode.gemv``): the codes' MMUL (``mmv/q4kmm``, also P4_128's: ``formats.awq``), the tables and offsets
_MMV = templating.source("artlite/formats/q4k.mmv.cc.jinja")

_MM = templating.source("artlite/formats/q4k.mm.cc.jinja")


class Q4KSlot(Slot):
    formats = (TileFormat("Q4_K", 3, 144, 16, 8, 128, 16, planes=4, ws_planes=2, word_major=True,
                          dq_row_cycles=6.0, mmv="q4k"),)
    sources: ClassVar[dict[str, str]] = {"gemm/Q4_K": _GEMM, "mmv/q4kmm": _MM, "mmv/Q4_K": _MMV}

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return False  # (word-major, read tile-major: ``tile_major_dims``)

    def tile_major(self, fmt: str, rows: int, kc: int) -> bool:
        return rows == 16

    def tile_major_dims(self, op: Geometry) -> tuple[None, list]:
        # (a slice arrives as the memtile holds it, [tile][i][s][row 16]; MM2S reads k-tile objects [kt][tile][i % 2][s]
        # [row] (i = 2 kt + i % 2): packed panels in the dequant's order)
        return None, [(4, 128), (op.tq, 512), (2, 64), (64, 1)]

    def gemm_q_header(self, op: GemmQOperator, kernel: KernelFn, B_l1_ty: MemType, ws_ty: MemType,
                      st_ty: MemType) -> tuple[Kernel, Kernel]:
        # header slots collected in the staging buffer, then expanded
        return kernel("hcp", [B_l1_ty, st_ty, np.int32]), kernel("hdr_q4k", [st_ty, ws_ty])

    gemm_q_collects = True

    def qd_kernels(self, op: Geometry, kernel: KernelFn, *, B_l1_ty: MemType, ws_ty: MemType, hb_ty: MemType,
                   D_ty: MemType) -> DqKernels:
        # header units collected, then expanded per super-block
        hdr, sb = collected_header(kernel, B_l1_ty, ws_ty, hb_ty)
        return DqKernels(hdr=hdr, sb=sb, dq=dq_kernel(op, kernel, B_l1_ty, ws_ty, D_ty), collect=True, unit=False)

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/q4kmm", f"mmv/{fmt}")


SLOT = Q4KSlot()

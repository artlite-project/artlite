"""Q5_K tiles (176 B per row and super-block): scale planes [sb pair p][row][8 words]: sc lo nibbles of
super-blocks 2p, 2p + 1 | mn lo nibbles | high crumbs (nibble i = c_sc + 4 c_mn of group i) | d bf16 x 2 | -dmin
bf16 x 2 | codes [sb][plane 5][row][32 B]: the nibbles of step s (plane s), then qh (nibble of lane l: bit s = the
high bit of step s). Planes of 32 B per row, as Q6_K's: the prefill's dequantizing core gathers both with one
memtile pattern.

Prefill: GemmQd's planar gather (``_hcp``, ``_hdr_sb``, ``_dq`` with its constants, ``dq_table``, in the ``ex`` buffer);
a tile that holds a super-block of each row tile of a pass (``Geometry.shared_tiles``: a ``Region.qt`` input's tail
tile): their records moved to the rows of super-block 0 (``_hqt``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
from ml_dtypes import bfloat16

from ..iron.types import array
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
    from ..gemm.geometry import Geometry

# GemmQd: the 6-bit scale expansion (``gemm/scales6``) and the planar kernels
_GEMM = templating.source("artlite/formats/q5k.gemm.cc.jinja")
# its dequant (P5_128's, Q5_0's and Q5_1's too: ``formats.awq``, ``formats.q50``)
_DQ = templating.source("artlite/formats/q5k.dq.cc.jinja")


# the decode GEMV (``decode.gemv``)
_MMV = templating.source("artlite/formats/q5k.mmv.cc.jinja")
_CODES = templating.source("artlite/formats/q5k.codes.cc.jinja")  # (its codes and their MMULs: Q5_0's and Q5_1's too)


def dq_table(z: int = 0) -> np.ndarray:
    """``_dq``'s constants for w = A (q - z) + B (int32 words), 640 bytes for steps 0, 1, then for steps 2, 3: per step s the
    mask of bit s of a qh nibble; 134 and 128 (their product: 0x4300, the bf16 bits of 128.0); bf16 -(128 + z) and 1; per step the 4x8x16
    MMUL's x [r 4][8 bytes] (the operand's lower half), which takes nibble row r (16 nibbles: two rows of 8 k) of a
    panel's codes with weight 1 and of its masked qh (rows 4 on) with 16 >> s."""
    out = []
    for steps in ((0, 1), (2, 3)):
        out += [np.full(64, 0x11 << s, np.uint8) for s in steps]
        out += [np.full(64, v, np.uint8) for v in (134, 128)]
        out += [np.full(64, v, bfloat16).view(np.uint8) for v in (-128.0 - z, 1.0)]
        for s in steps:
            x = np.zeros((8, 2, 4), np.uint8)  # [r][codes | qh][nibble row]
            x[range(4), 0, range(4)] = 1
            x[range(4), 1, range(4)] = 16 >> s
            out.append(x.reshape(-1))
    return np.concatenate(out).view(np.int32)


class Q5KSlot(Slot):
    formats = (TileFormat("Q5_K", 6, 176, 16, 1, 160, 16, planes=5, plane_major=True, ws_planes=2,
                          dq_row_cycles=7.7, mmv="q5k"),)
    sources: ClassVar[dict[str, str]] = {"gemm/Q5_K": _GEMM, "gemm/q5k_dq": _DQ, "mmv/q5kc": _CODES, "mmv/Q5_K": _MMV}
    dq_z: ClassVar[int] = 0  # (``_dq``'s code center: its w = A (q - z) + B)

    def hdr_direct(self, fmt: str, nsb: int) -> bool:
        return True  # (the scale planes)

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        # ws: the super-block's scales [16-row block][A | B][group 8][row 16] bf16; hb: the 4 header slots; ex: dq's
        # constants
        return {"ws": (1, 32 * op.n), "hb": (1, 4 * 4 * op.hdr_slot_words), "ex": (1, dq_table().nbytes)}

    def qd_kernels(self, op: Geometry, kernel: KernelFn, *, B_l1_ty: MemType, ws_ty: MemType, hb_ty: MemType,
                   D_ty: MemType) -> DqKernels:
        hdr, sb = collected_header(kernel, B_l1_ty, ws_ty, hb_ty)
        table = dq_table(self.dq_z)
        ex_ty = array(table.shape, np.int32)
        return DqKernels(hdr=hdr, sb=sb, dq=dq_kernel(op, kernel, B_l1_ty, ws_ty, D_ty, [ex_ty]), collect=True,
                         unit=False, ex_ty=ex_ty, ex_init=table, qt=kernel("hqt", [hb_ty]) if op.shared_tiles else None)

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        return {"qt": int(op.shared_tiles), "dq_z": self.dq_z}

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/q5kc", f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R5 = self.format(fmt).rows(tile_bytes, nsb)
        assert R5 <= 16, R5
        return {"R5": R5, "q5_codes": nsb // 2 * 32 * R5}


SLOT = Q5KSlot()

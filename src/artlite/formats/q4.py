"""Q4_0, Q4_1 and Q4_1_64 tiles (bytes per row and super-block):
  Q4_0 (144): d [row][sb][i] bf16 | nibbles [row][s][i] words
  Q4_1 (160): d | m' [row][sb][i] bf16 | nibbles
  Q4_1_64 (144): [row][sb][d of the 4 group pairs | m' of the 4] bf16 | nibbles (Q4_0's)

Q4_1's w = d q + m is stored with its codes centered, as Q4_0's: w = d (q - 8) + m', m' = bf16(m + 8 d) (the sum in fp32 of
the file's fp16 d and m). m' is the middle of a group's values, about the size of d, so bf16 rounds off far less of it than
of m, and the kernels are Q4_0's plus the products of the activations' sums with m' (decode: ``mmv/off``).

Q4_1_64 is a Q4_1 tensor whose blocks come in pairs of equal (d, m) exact in bf16: an affine INT4 of groups of 64 (MLX's
quantization, Flint's official file) stored as GGUF's Q4_1 of 32; one (d, m) per pair is enough and the tile is Q4_0's
size. The packer checks every pair (``_native.pack_tiles`` throws on the first that differs); ``pairs64``
checks a tensor's first blocks to choose the format.

Prefill: tiles of 16 rows x 1024 columns take the tile-major permutation (GemmQ, GemmQd; ``_hdr`` expands the scale
header, read as a slice-sized unit: Q4_0's and Q4_1_64's from 1 KB before the tile, Q4_1_64's pairs into both groups of a
pair), any other (14 or 32 rows, or 512 columns; Q4_0's 16-row tiles whose super-blocks belong to different rows:
``GemmSpec.gather``) GemmQd's planar gather (the nibbles as 4 planes [row][step][32 B]; Gemma's 512-column Q4_0 tiles of
32 rows: one header unit per 4 K chunks, ``GemmQOperator.hg``)."""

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
    from ..gemm.geometry import Geometry

# GemmQ / GemmQd: the scale header's de-interleave and the tile-major dequant, or the planar kernels
_GEMM = templating.source("artlite/formats/q4.gemm.cc.jinja")


# the decode GEMV (``decode.gemv``; the scale tables: ``mmv/dtab``): the codes' MMUL (``mmv/q4mm``), Gemma's row-split
# Q4_0 tiles of 512 columns, the super-block split of 1024 (its transposition: ``mmv/q4s``)
_MM = templating.source("artlite/formats/q4.mm.cc.jinja")

_Q4S = templating.source("artlite/formats/q4.q4s.cc.jinja")

_MMV = templating.source("artlite/formats/q4.mmv.cc.jinja")

_MMV41 = templating.source("artlite/formats/q4.mmv41.cc.jinja")


_MMV41H = templating.source("artlite/formats/q4.mmv41h.cc.jinja")

SOURCE_64 = "Q4_1"  # the GGUF type Q4_1_64 tiles are packed from
PAIR_BLOCKS = 4096  # a tensor's first blocks that ``pairs64`` checks


def pairs64(raw: np.ndarray) -> bool:
    """Whether a Q4_1 tensor's first ``PAIR_BLOCKS`` blocks (raw: its rows of 20-byte blocks) come in pairs (2 i,
    2 i + 1) of equal (d, m), every d and m exact in bf16 (Q4_1_64's condition; the packer checks all of them)."""
    b = np.ascontiguousarray(raw).view(np.uint8).reshape(-1, 20)[:PAIR_BLOCKS]
    dm = b[:, :4].copy().view(np.float16).reshape(-1, 2, 2)
    f = dm.astype(np.float32)
    return bool(np.array_equal(dm[:, 0].view(np.uint16), dm[:, 1].view(np.uint16))
                and not (f.view(np.uint32) & 0xFFFF).any())


class Q4Slot(Slot):
    formats = (
        TileFormat("Q4_0", 0, 144, 16, 2, 128, 16, planes=4, ws_planes=1, dq_row_cycles=6.0, mmv="q40"),
        TileFormat("Q4_1", 1, 160, 16, 2, 128, 32, planes=4, ws_planes=2, dq_row_cycles=6.0, mmv="q41"),
        TileFormat("Q4_1_64", 20, 144, 16, 2, 128, 16, planes=4, ws_planes=2, dq_row_cycles=6.0, mmv="q41h"),
    )

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        assert fmt != "Q4_1_64" or self.tile_major(fmt, rows, kc), (fmt, rows, kc)  # (its compact header: tile-major only)
        return not self.tile_major(fmt, rows, kc)

    def tile_major(self, fmt: str, rows: int, kc: int) -> bool:
        return rows == 16 and kc == 1024

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        if not op.planar:
            return super().qd_scratch(op)
        # ws: the super-block's scales [group 8][d | m'][g] bf16; hb: the header units' slots
        return {"ws": (1, 32 * op.n), "hb": (1, op.hdr_units * 4 * 4 * op.b_l1_words)}

    def qd_kernels(self, op: Geometry, kernel: KernelFn, *, B_l1_ty: MemType, ws_ty: MemType, hb_ty: MemType,
                   D_ty: MemType) -> DqKernels:
        if not op.planar:
            return super().qd_kernels(op, kernel, B_l1_ty=B_l1_ty, ws_ty=ws_ty, hb_ty=hb_ty, D_ty=D_ty)
        # the slots of every header unit collected, then expanded per super-block
        hdr, sb = collected_header(kernel, B_l1_ty, ws_ty, hb_ty, unit=True, chunk=op.hg > 1)
        return DqKernels(hdr=hdr, sb=sb, dq=dq_kernel(op, kernel, B_l1_ty, ws_ty, D_ty), collect=True, unit=True,
                         qt=kernel("hqt", [hb_ty]) if op.shared_tiles else None)

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        if op.planar and op.nsb == 2:  # (the header rows of a 512-column tile: whole unit rows of 128 B, 32-row blocks)
            assert op.hdr_skip % 128 == 0 and op.R % 32 == 0, (op.hdr_skip, op.R)
            assert op.hg == 1 or (op.R == 32 and op.us == 2 and op.fmt == "Q4_0"), (op.hg, op.R, op.us)
        return {"hrow0": op.hdr_skip // 128, "hg": op.hg, "qt": int(op.shared_tiles)}

    sources: ClassVar[dict[str, str]] = {"gemm/Q4_0": _GEMM, "gemm/Q4_1": _GEMM, "gemm/Q4_1_64": _GEMM, "mmv/q4mm": _MM,
                                         "mmv/q4s": _Q4S, "mmv/Q4_0": _MMV, "mmv/Q4_1": _MMV41, "mmv/Q4_1_64": _MMV41H}

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4 or (fmt == "Q4_0" and nsb == 2)

    def mmv_split(self, fmt: str, nsb: int) -> int:
        return 32 if nsb == 2 else 0  # (512 columns: each core 16 rows of both super-blocks)

    def mmv_helper_y(self, fmt: str, nsb: int) -> int:
        return 64 if nsb == 2 else 0

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/dtab", "mmv/q4mm", *(("mmv/q4s",) if nsb == 4 else ()), *(("mmv/off",) if fmt != "Q4_0" else ()), f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb, self.mmv_split(fmt, nsb))
        assert R == 32 if nsb == 2 else R <= 16, (fmt, nsb, R)
        return {{"Q4_0": "R40", "Q4_1": "R41", "Q4_1_64": "R41H"}[fmt]: R}


SLOT = Q4Slot()

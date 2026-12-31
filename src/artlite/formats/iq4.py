"""IQ4_NL and IQ4_XS tiles (R = 8 or 16 rows in row groups of 8; IQ4_NL 144, IQ4_XS 136 B per row and super-block,
the GGUF blocks' sizes): per super-block a unit of ``unit_bytes`` (R 16: IQ4_NL 2304 B, IQ4_XS 2176 B; 4 per
1024-column tile, nothing else in the tile) holding

- the codes [32-k group i 8][8-k step s 4][row group g][row 8][4 B]: a word = the 8 codes of k 32 i + 8 s .. of a row,
  byte b = codes 2 b (low nibble) and 2 b + 1 (high): an 8 x 8 weight panel's 32 bytes in a row;
- IQ4_NL: d [i 8][row] bf16;
- IQ4_XS: the 6-bit scales ls as a low plane (nibbles [i 8][row]: ls & 15) and a high plane (nibbles [i' 4][row]:
  (ls_i' >> 4) | (ls_i'+4 >> 4) << 2), then d [row] bf16;

nibbles in pairs per byte (the first one low), in the order of the list.

w = d v[q] (IQ4_NL: d per 32-k group), w = d (ls - 32) v[q] (IQ4_XS), v = ``gguf_model.IQ4_VALUES`` (16 int8 values).

v is a polynomial of the code q, one 8-bit product a stage (srs: a shift that rounds to even), exact for the 16 codes:
y1 = srs((q - 16) (q + 78), 4), y2 = srs(y1 q + 1072, 3) (uint8), v = srs(y2 (q - 7) - 81, 3).

Decode (``mmv/iq4``): the weight panels (8 rows x 8 k: 64 codes) of a super-block by the polynomial, II 3 a panel (a
gather table of the byte values' value pairs: 8 gathers a panel, II 19 per two, and two copies of it in L1); then the
MMUL against the x panels, per 32-k group the rows' sums c, and y += hilo(sum_i c_i (ls_i - 32)) d (IQ4_XS: the integer
scales exact in bf16) or y += sum_i c_i d_i (IQ4_NL: bf16 d).

Prefill (``gemm/IQ4_NL``, ``gemm/IQ4_XS``: GemmQd on super-block units, a pass of whole 16-row tiles, MMUL row block t =
tile t): w = S v rounded once into bfp16, S = d (IQ4_NL) or bf16(d (ls - 32)) (IQ4_XS). S v is an integer product m v (m:
S's 8-bit significand) added to the low bits of a float M of S's sign and exponent, M subtracted again (II 11 per two
panels, bound by the vector unit; 16 gathers of bf16 value pairs: 21). Per unit ``_sb`` writes the rows' M and m; |S|
2^16 stays in fp32's range (d is a GGUF's fp16)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from ..operators import templating
from .common import DqKernels, KernelFn, Slot, TileFormat, unit_kernels

if TYPE_CHECKING:
    from ..array.model import MemType
    from ..gemm.geometry import Geometry


# GemmQd (prefill) on super-block units of whole 16-row tiles
GEMM = templating.source("artlite/formats/iq4.gemm.cc.jinja")

# the decode GEMV (``decode.gemv``; a super-block's weight panels: ``mmv/iq4w``; the scaling by d: ``mmv/k23``)
_MMV = templating.source("artlite/formats/iq4.mmv.cc.jinja")
_W = templating.source("artlite/formats/iq4.w.cc.jinja")
_X = templating.source("artlite/formats/iq4.x.cc.jinja")  # (its MMULs: MXFP4's too)

_NL = templating.source("artlite/formats/iq4.nl.cc.jinja")

_XS = templating.source("artlite/formats/iq4.xs.cc.jinja")


class Iq4Slot(Slot):
    formats = (TileFormat("IQ4_NL", 11, 144, 16, 8, 144, 0, planes=4, unit_align=64, dq_row_cycles=7.0, mmv="iq4nl"),
               TileFormat("IQ4_XS", 12, 136, 16, 8, 136, 0, planes=4, unit_align=64, dq_row_cycles=7.2,
                          mmv="iq4xs"))

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return self.format(fmt).unit_bytes(rows)

    sources: ClassVar[dict[str, str]] = {"mmv/iq4w": _W, "mmv/iq4x": _X, "mmv/iq4": _MMV, "mmv/IQ4_NL": _NL, "mmv/IQ4_XS": _XS,
                                         "gemm/IQ4_NL": GEMM, "gemm/IQ4_XS": GEMM}

    # GemmQd (prefill): super-block units of whole 16-row tiles

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return True

    def pass_tiles(self, fmt: str, rows: int, tiles: int) -> bool:
        # (two weight objects of up to 8 units in the dequantizing core's L1: 36 KB; MMUL columns <= 128)
        return tiles <= 8

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        # ws: the unit's scales [i 8][16-row block][64 B] (``_sb``)
        return {"ws": (1, 32 * op.n), "hb": (1, 64)}

    def qd_kernels(self, op: Geometry, kernel: KernelFn, **types: MemType) -> DqKernels:
        assert op.R == 16 and op.unit_pitch % 64 == 0, (op.R, op.unit_pitch)
        return unit_kernels(op, kernel, **types)

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        return {"UP": op.unit_pitch}

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/k23", "mmv/iq4w", "mmv/iq4x", "mmv/iq4", f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert R == 16, R  # (2 row groups: the kernels' layout)
        return {"R4": R}


SLOT = Iq4Slot()

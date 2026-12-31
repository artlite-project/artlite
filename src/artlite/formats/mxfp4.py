"""MXFP4 tiles (R = 8 or 16 rows in row groups of 8; 136 B per row and super-block, the GGUF blocks' size: 8 blocks of
32 k, each an E8M0 exponent byte and 16 code bytes): IQ4_NL's tile geometry (``formats.iq4``) with NVFP4's codes
(``formats.nvfp4``), per super-block a unit of 136 R bytes (R 16: 2176 B, 4 per 1024-column tile) holding

- the codes [32-k group i 8][8-k step s 4][row group g][row 8][4 B], recoded losslessly as NVFP4's: the signed ranks of the
  values ``gguf_model.MXFP4_VALUES`` (twice E2M1's);
- the exponents e [32-k group i 8][row] u8: the bf16 of the bits e << 7 is 2^(e - 127), twice the scale d = 2^(e - 128) that
  ggml multiplies the values by (0 for e = 0: ggml's exponent of an all-zero block).

w = d v, d per 32-k group: exact in bf16 (v has 4 significant bits, d one).

Prefill (``gemm/MXFP4``, GemmQd): a pass of whole 16-row tiles (at most 4: 64 rows), its weight object their units. The
panels hold the weights exactly, as d is a power of two: a code's value is the int8 mantissa and e + 5 the block exponent
(e over 249 saturates to 254), the panel's 8 blocks being 8 rows' 8 consecutive k values, all of one 32-k group. ``_sb``
computes those exponents per unit, ``_dq`` the mantissas.

Decode (``mmv/MXFP4``): NVFP4's weight panels (``_nv_w``), IQ4's MMULs (``_iq4_x``: a sum c per 32-k group), then y += sum_i c_i
d_i (``_mx_sc``), the scales from the exponents per super-block (``_mx_ss``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from ..operators import templating
from .common import DqKernels, KernelFn, Slot, TileFormat, unit_kernels

if TYPE_CHECKING:
    from ..array.model import MemType
    from ..gemm.geometry import Geometry

_MMV = templating.source("artlite/formats/mxfp4.mmv.cc.jinja")  # (the decode GEMV: ``decode.gemv``)
_GEMM = templating.source("artlite/formats/mxfp4.gemm.cc.jinja")  # (GemmQd's dequantizing kernels)


class Mxfp4Slot(Slot):
    formats = (TileFormat("MXFP4", 26, 136, 16, 8, 136, 0, planes=4, unit_align=64, dq_row_cycles=7.0, mmv="mxfp4"),)
    sources: ClassVar[dict[str, str]] = {"mmv/MXFP4": _MMV, "gemm/MXFP4": _GEMM}

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return self.format(fmt).unit_bytes(rows)

    # GemmQd (prefill): super-block units of whole 16-row tiles

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return True

    def pass_tiles(self, fmt: str, rows: int, tiles: int) -> bool:
        return tiles <= 4  # (64 rows: an expert's gate / up pass is half a SiLU group)

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        return {"ws": (1, 128 * op.tiles), "hb": (1, 64)}  # (ws: the unit's block exponents, 8 per tile row, u8)

    def qd_kernels(self, op: Geometry, kernel: KernelFn, **types: MemType) -> DqKernels:
        assert op.R == 16 and op.unit_pitch % 64 == 0, (op.R, op.unit_pitch)
        return unit_kernels(op, kernel, **types)

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        return {"UP": op.unit_pitch}

    # the decode GEMV

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/nvw", "mmv/iq4x", f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert R == 16, R  # (2 row groups: the kernels' layout)
        return {"R4": R}


SLOT = Mxfp4Slot()

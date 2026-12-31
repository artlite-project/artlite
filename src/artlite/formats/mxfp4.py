"""MXFP4 tiles (R = 8 or 16 rows in row groups of 8; 136 B per row and super-block, the GGUF blocks' size: 8 blocks of
32 k, each an E8M0 exponent byte and 16 code bytes): IQ4_NL's tile geometry (``formats.iq4``) with NVFP4's codes
(``formats.nvfp4``), per super-block a unit of 136 R bytes (R 16: 2176 B, 4 per 1024-column tile) holding

- the codes [32-k group i 8][8-k step s 4][row group g][row 8][4 B], recoded losslessly as NVFP4's: the signed ranks of the
  values ``gguf_model.MXFP4_VALUES`` (twice E2M1's);
- the exponents e [32-k group i 8][row] u8: the bf16 of the bits e << 7 is 2^(e - 127), twice the scale d = 2^(e - 128) that
  ggml multiplies the values by (0 for e = 0: ggml's exponent of an all-zero block).

w = d v, d per 32-k group: exact in bf16 (v has 4 significant bits, d one).

Decode (``mmv/MXFP4``): NVFP4's weight panels (``_nv_w``), IQ4's MMULs (``_iq4_x``: a sum c per 32-k group), then y += sum_i c_i
d_i (``_mx_sc``), the scales from the exponents per super-block (``_mx_ss``)."""

from __future__ import annotations

from typing import ClassVar

from ..operators import templating
from .common import Slot, TileFormat

_MMV = templating.source("artlite/formats/mxfp4.mmv.cc.jinja")  # (the decode GEMV: ``decode.gemv``)


class Mxfp4Slot(Slot):
    formats = (TileFormat("MXFP4", 26, 136, 16, 8, 136, 0, planes=4, unit_align=64, dq_row_cycles=7.0, mmv="mxfp4"),)
    sources: ClassVar[dict[str, str]] = {"mmv/MXFP4": _MMV}

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return self.format(fmt).unit_bytes(rows)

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

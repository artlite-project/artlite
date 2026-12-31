"""Q5_0 and Q5_1 tiles (176 and 192 B per row and super-block; 8 GGUF blocks of 22 and 24 B): Q5_K's tile
(``formats.q5k``) with another header: [sb pair p][row][32 B] = the bf16 scales d of the 8 32-k groups of super-block 2
p, then of 2 p + 1; Q5_1: then the same of the offsets m'; codes [sb][plane 5][row][32 B] as Q5_K's: the nibbles of step
s (plane s), then the high bits (nibble of lane l: bit s = the high bit of step s).

w = d (q - 16), Q5_1's d q + m = d (q - 16) + m' with m' = bf16(m + 16 d) (the middle of a group's values, as Q4_1's:
``formats.q4``), d and m' per 32-k group.

Prefill (``gemm/Q5_0``, ``gemm/Q5_1``: GemmQd): Q5_K's planar gather and dequant (``formats.q5k``, its codes centered at 16),
``_hdr_sb`` expanding a super-block's d and m' to the dequant's A = d, B = m' (Q5_0: 0).

Decode (``mmv/Q5_0``, ``mmv/Q5_1``: one source, ``mmv/q50``): Q5_K's codes and MMULs (``mmv/q5kc``: the 32-k groups' sums c
centered at q - 16), then y += c d as Q4_0's (``mmv/dtab``) and Q5_1's offsets as Q4_1's (``mmv/off``)."""

from __future__ import annotations

from typing import ClassVar

from ..operators import templating
from .common import TileFormat
from .q5k import Q5KSlot

_MMV = templating.source("artlite/formats/q50.mmv.cc.jinja")  # (the decode GEMV: ``decode.gemv``)
_GEMM = templating.source("artlite/formats/q50.gemm.cc.jinja")  # (GemmQd's header kernel, Q5_K's dq)


class Q50Slot(Q5KSlot):
    formats = (
        TileFormat("Q5_0", 27, 176, 16, 1, 160, 16, planes=5, plane_major=True, ws_planes=2, dq_row_cycles=7.7, mmv="q50"),
        TileFormat("Q5_1", 28, 192, 16, 1, 160, 32, planes=5, plane_major=True, ws_planes=2, dq_row_cycles=7.7, mmv="q51"),
    )
    sources: ClassVar[dict[str, str]] = {
        "gemm/Q5_0": _GEMM, "gemm/Q5_1": _GEMM, "mmv/q50": _MMV,
        **{f"mmv/{f}": f'{{% set q5m = {m} %}}{{% include "mmv/q50" %}}' for f, m in (("Q5_0", False), ("Q5_1", True))}}
    dq_z: ClassVar[int] = 16

    # the decode GEMV (Q5_K's limits)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/dtab", "mmv/q5kc", *(("mmv/off",) if fmt == "Q5_1" else ()), f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        if fmt == "Q5_0":
            return super().mmv_vars(fmt, tile_bytes, nsb)
        R = self.format(fmt).rows(tile_bytes, nsb)
        return {"R51": R, "q51_codes": nsb * 32 * R}


SLOT = Q50Slot()

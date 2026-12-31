"""Q5_0 tiles (176 B per row and super-block, 8 GGUF blocks of 22 B): Q5_K's tile (``formats.q5k``) with another header:
[sb pair p][row][32 B] = the bf16 scales d of the 8 32-k groups of super-block 2 p, then of 2 p + 1; codes [sb][plane 5][row]
[32 B] as Q5_K's: the nibbles of step s (plane s), then the high bits (nibble of lane l: bit s = the high bit of step s).

w = d (q - 16), d per 32-k group.

Prefill (``gemm/Q5_0``, GemmQd): Q5_K's planar gather and dequant (``formats.q5k``), ``_hdr_sb`` expanding a super-block's
d to the dequant's A = d, B = -16 d.

Decode (``mmv/Q5_0``): Q5_K's codes and MMULs (``mmv/q5kc``: the 32-k groups' sums c centered at q - 16), then y += c d as
Q4_0's (``mmv/dtab``)."""

from __future__ import annotations

from typing import ClassVar

from ..operators import templating
from .common import TileFormat
from .q5k import Q5KSlot

_MMV = templating.source("artlite/formats/q50.mmv.cc.jinja")  # (the decode GEMV: ``decode.gemv``)
_GEMM = templating.source("artlite/formats/q50.gemm.cc.jinja")  # (GemmQd's header kernel, Q5_K's dq)


class Q50Slot(Q5KSlot):
    formats = (TileFormat("Q5_0", 27, 176, 16, 1, 160, 16, planes=5, plane_major=True, ws_planes=2, dq_row_cycles=7.7,
                          mmv="q50"),)
    sources: ClassVar[dict[str, str]] = {"gemm/Q5_0": _GEMM, "mmv/Q5_0": _MMV}

    # the decode GEMV (Q5_K's limits and variables)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/dtab", "mmv/q5kc", f"mmv/{fmt}")


SLOT = Q50Slot()

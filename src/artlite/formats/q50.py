"""Q5_0 tiles (176 B per row and super-block, 8 GGUF blocks of 22 B): Q5_K's tile (``formats.q5k``) with another header:
[sb pair p][row][32 B] = the bf16 scales d of the 8 32-k groups of super-block 2 p, then of 2 p + 1; codes [sb][plane 5][row]
[32 B] as Q5_K's: the nibbles of step s (plane s), then the high bits (nibble of lane l: bit s = the high bit of step s).

w = d (q - 16), d per 32-k group.

Decode (``mmv/Q5_0``): Q5_K's codes and MMULs (``mmv/q5kc``: the 32-k groups' sums c centered at q - 16), then y += c d as
Q4_0's (``mmv/dtab``)."""

from __future__ import annotations

from typing import ClassVar

from ..operators import templating
from .common import Slot, TileFormat

_MMV = templating.source("artlite/formats/q50.mmv.cc.jinja")  # (the decode GEMV: ``decode.gemv``)


class Q50Slot(Slot):
    formats = (TileFormat("Q5_0", 27, 176, 16, 1, 160, 16, planes=5, plane_major=True, ws_planes=2, dq_row_cycles=7.7,
                          mmv="q50"),)
    sources: ClassVar[dict[str, str]] = {"mmv/Q5_0": _MMV}

    # the decode GEMV

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/dtab", "mmv/q5kc", f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert R <= 16, R
        return {"R5": R, "q5_codes": nsb // 2 * 32 * R}


SLOT = Q50Slot()

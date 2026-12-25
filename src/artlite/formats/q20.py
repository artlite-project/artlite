"""Q2_0 tiles (ggml's Q2_0: a d per 64 k, 2-bit codes c, w = d (c - 1)) in Q2_K's code layout, 72 B per row and
super-block as the GGUF blocks.

Header words per row (8 B per super-block): [sb][2 words w: bf16 d of the super-block's 64-k blocks 2 w (low half),
2 w + 1 (high)]. Code words per super-block (16 words): word j = sub-block j (16 k), nibble b = c(16 j + b) + 4 c(16 j +
8 + b): Q2_K's (``q2k``). Prefill: Q2_K's planar dequant (``gemm/q2dq``: w = A c + B per sub-block lane) with A = d,
B = -d (``_hdr_sb``); decode: Q2_K's sub-block sums (``mmv/q2mm``) centered at 1, the weights themselves, scaled by
their block's d (``mmv/Q2_0``)."""

from typing import ClassVar

from ..operators import templating
from . import k23
from .common import Slot, TileFormat

_GEMM = templating.source("artlite/formats/q20.gemm.cc.jinja")
_MMV = templating.source("artlite/formats/q20.mmv.cc.jinja")


def header_words(nsb: int) -> int:
    """Header words per row."""
    return 2 * nsb


class Q20Slot(k23.PlanarK23, Slot):
    formats = (TileFormat("Q2_0", 25, 72, 32, 1, 64, 8, planes=2, word_major=True, dq_row_cycles=9.0, mmv="q20"),)
    sources: ClassVar[dict[str, str]] = {"gemm/Q2_0": _GEMM, "mmv/Q2_0": _MMV}
    ws_bytes = 512  # (per 8-row block: A, B of 16 sub-blocks)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/k23", "mmv/q2mm", f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert 24 < R <= 32, (fmt, R)  # (4 row groups: the kernels' layout)
        return {"R20": R, "G20": -(-R // 8), "NW20": header_words(nsb)}


SLOT = Q20Slot()

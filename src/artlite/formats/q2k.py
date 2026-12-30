"""Q2_K tiles (shared layout and prefill kernels: ``k23``).

Code words per super-block (16 words, 2 planes): word j = sub-block j, nibble b = c(16 j + b) + 4 c(16 j + 8 + b).
Header words per row (20 B per super-block): [sb][sc h 0, sc h 1, mn h 0, mn h 1]
(nibble s: sub-block 8 h + s) | [sb]: bf16 d, bf16 dmin."""

from typing import ClassVar

from ..operators import templating
from . import k23
from .common import TileFormat


def header_words(nsb: int) -> int:
    """Header words per row."""
    return 5 * nsb


# GemmQd: the planar dequant (the header kernels: gemm/k23; the dequant of the code words, ``gemm/q2dq``: also Q2_0's)
_GEMM = templating.source("artlite/formats/q2k.gemm.cc.jinja")
_DQ = templating.source("artlite/formats/q2k.dq.cc.jinja")


# the decode GEMV (``decode.gemv``; the realignment and the scaling: ``mmv/k23``; the sub-block sums of the 2-bit code
# words, ``mmv/q2mm``: also ``q6h``'s and ``q20``'s)
_MMV = templating.source("artlite/formats/q2k.mmv.cc.jinja")
_MM = templating.source("artlite/formats/q2k.mm.cc.jinja")

class Q2KSlot(k23.PlanarK23):
    formats = (TileFormat("Q2_K", 7, 84, 32, 1, 64, 20, planes=2,
                          word_major=True, dq_row_cycles=9.0, mmv="q2k"),)
    sources: ClassVar[dict[str, str]] = {"gemm/Q2_K": _GEMM, "gemm/q2dq": _DQ, "mmv/Q2_K": _MMV, "mmv/q2mm": _MM}
    ws_bytes = 512  # (per 8-row block: A, B of 16 sub-blocks)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/k23", "mmv/q2mm", f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        v = super().mmv_vars(fmt, tile_bytes, nsb)
        assert 24 < self.format(fmt).rows(tile_bytes, nsb) <= 32, v  # (4 row groups: the kernels' layout)
        return {**v, "NW2": header_words(nsb)}


SLOT = Q2KSlot()

"""BFP16 tiles (288 bytes per row and super-block) of a BF16 or F16 tensor, its values rounded once to bfp16ebs8: 8 rows
= 32 MMUL panels per super-block [k8][row][exp, 8 int8]. (BF16 and F16 tensors have no dedicated tile format:
``tile_format``.) Of an F32 tensor (an MoE router's rows), two planes per row: hi = bfp16(w) and lo = bfp16(w - hi)
(``decode.image.Block``), whose sum is w to ~3e-5.

Prefill: GemmQ's tile-major permutation delivers them as MMUL B panels (no dequant); GemmQd's dequantizing core copies
them into its D objects (its row groups, byte C: Qwen4's HC up of a BF16 mixer). Decode: the panels against the x
panels as they are (``_MMV``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from ..operators import templating
from .common import Slot, TileFormat

if TYPE_CHECKING:
    from ..gemm.geometry import Geometry

# GemmQ: no dequant (the tile-major Q4 dequant renders unused); GemmQd: a copy
_GEMM = templating.source("artlite/formats/bf16.gemm.cc.jinja")

# the decode GEMV (``decode.gemv``): the tile's panels are MMUL B operands
_MMV = templating.source("artlite/formats/bf16.mmv.cc.jinja")


class Bf16Slot(Slot):
    formats = (TileFormat("BFP16", 5, 288, 8, 8, 288, 0, fixed_rows=8, dq_row_cycles=2.0, mmv="bfp"),)
    sources: ClassVar[dict[str, str]] = {"gemm/BFP16": _GEMM, "mmv/BFP16": _MMV}

    def tile_major(self, fmt: str, rows: int, kc: int) -> bool:
        return rows == 8

    def tile_major_dims(self, op: Geometry) -> tuple[list, list]:
        # the pass's tiles x [k8 32][8-row panel 18 words] per slice; S2MM writes [kt][tile][k8 8][18], MM2S reads
        # k-tile objects [16-row block][k8][8-row half][panel] = the MAC pop order
        T = op.tiles
        assert T % 2 == 0, "whole 16-row blocks"
        return [(T, 144), (4, 144 * T), (144, 1)], [(2 * T, 288), (8, 18), (2, 144), (18, 1)]

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        return {"ws": (1, 64), "hb": (1, 64)}  # (none used)

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return True


SLOT = Bf16Slot()

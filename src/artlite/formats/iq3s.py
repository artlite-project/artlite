"""IQ3_S tiles (R = 20 rows in 3 row groups of 8, the third of r2 = 4 rows; 110 B per row and super-block,
the GGUF block's size): per super-block a unit of ``UNIT`` B (4 per 1024-column tile, nothing else in the tile) holding

- A (1536 B): the grid indices' low bytes as records [32-k group i 8][panel pair h 2][8-k panel l' 2] of 48 B: rows 0
  .. 7 (row r's two indices of panel l = 2 h + l' at 2 r, 2 r + 1), rows 8 .. 15, rows 16 .. R - 1 (2 r2 B), zeros, then
  at byte 40 the panels' 9th index bits, a 16-bit mask per row group g (bit 2 r + j: row 8 g + r's index j), zeros;
- B (768 B): the signs as records [i 8][panel l 4] of 24 B: rows 0 .. 7's sign bytes (bit j: value 8 l + j of group i
  negative), rows 8 .. 15, rows 16 .. R - 1, zeros, then at byte 20 a 4-byte slot of C;
- C (the 32 slots of B, slot n in record n): slot r < R row r's scale bytes (the GGUF block's: groups 2 j, 2 j + 1 in
  byte j's low and high nibble), slot R + s rows 2 s and 2 s + 1's d (bf16), zeros past them.

So each weight panel (8 rows x 8 k: 16 indices) has its index bytes in 16 contiguous bytes and its signs in 8 (rows past
R: other bytes, whose panel rows the kernels drop). w = d (1 + 2 sc) q, q = the 9-bit index's grid value
(``gguf_model.iq3s_grid``: 4 values per index, in {1, 3, .., 15}) negated where its sign is set.

Decode (``mmv/IQ3_S``): per super-block the panels' 9th bits as bytes 0 / 128 (``_iq3s_hb``: per 4 records their 12
masks as 3 x 64 bits), then per 4 panels (64 index bytes) the gather offsets 4 (qs + 256 qh) on the MMUL (``mul_elem`` +
``mac_elem``; a select from a mask in the gather loop leaves it unpipelined), 4 gathers of 16-bit entries per panel
(``grid_halves``: the grid's 4 values as nibbles, 2 KB per copy at ``common.TAB``), the nibbles unpacked, the signs by
``vaddsub8`` from the tile's masks; the MMUL and the scaling as IQ3_XXS's (``mmv/iq3c``), the scales 1 + 2 sc and d
from C's slots (``_iq3s_ss``).

Prefill (``gemm/IQ3_S``: GemmQd on super-block units, IQ3_XXS's structure): the pass's rows compacted (MMUL row q = tile
q / R's row q % R); per unit the scales S = bf16((1 + 2 sc) d) of the compacted rows as the exponent bytes E and
significands M of 2^16 |S| = M / 128 2^(E - 127), transposed to a MAC panel's order, and their signs. Per k-tile the
lists' 9th bits compacted as masks (4x64 gathers); then per ``PART`` rows, two lists per iteration, the gather offsets
4 lo + 8 hb on the MMUL (the decode's form) and the signs, the scales' joined (every window's shift is a constant: the
weight object, its records' k-tiles and the units are 64-byte aligned); then the panels, two per iteration: the grid's
magnitudes by 4x16 gathers of the nibble grid (unpacked), signed to q by ``vaddsub8``, scaled on the integer MMUL: as
fp32 bits, K = 2^23 E + 128 M and K + M q lie in E's binade M q units of its last place apart, which is |S| q: their
difference is exact, rounded once by the push into bfp16."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..operators import templating
from .common import TAB, TAB_BYTES, DqKernels, KernelFn, Slot, TileFormat, unit_kernels, unit_windows

if TYPE_CHECKING:
    from ..array.model import MemType
    from ..gemm.geometry import Geometry

UNIT = 2304  # bytes of a super-block's unit (A + B)
PART = 64  # rows of a k-tile that the prefill dequant expands at a time


def grid_halves() -> np.ndarray:
    """The grid as 16-bit entries for the decode's 4x16 gathers (``TAB_BYTES`` / 4 uint32): entry i (its 4 values,
    one nibble each, value j in nibble j) at byte 4 i of a table whose 32-byte groups of 16 entries are stored twice."""
    from ..gguf_model import iq3s_grid

    g = iq3s_grid().astype(np.uint16)
    e = g[:, 0] | g[:, 1] << 4 | g[:, 2] << 8 | g[:, 3] << 12
    return np.concatenate([e.reshape(32, 16)] * 2, 1).reshape(-1).view(np.uint32)


_MMV = templating.source("artlite/formats/iq3s.mmv.cc.jinja")


# GemmQd (prefill) on super-block units: the pass's rows compacted (as IQ3_XXS's)
_GEMM = templating.source("artlite/formats/iq3s.gemm.cc.jinja")


class Iq3sSlot(Slot):
    formats = (TileFormat("IQ3_S", 13, 110, 20, 1, 110, 0, planes=3, unit_fixed=UNIT, dq_row_cycles=12.5, mmv="iq3s"),)

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return UNIT

    sources: ClassVar[dict[str, str]] = {"mmv/IQ3_S": _MMV, "gemm/IQ3_S": _GEMM}

    # GemmQd (prefill): super-block units, rows compacted

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return True

    def pass_tiles(self, fmt: str, rows: int, tiles: int) -> bool:
        # (two weight objects of up to 7 units in the dequantizing core's L1: 32 KB, a gate / up pass of a whole SiLU
        # group of 128 rows)
        return tiles <= 7

    def mmul_rows(self, fmt: str) -> int:
        return 32  # (the dequant's offsets, 9th bits and signs of d in blocks of 32 rows; the rows past the tiles d = 0)

    def _ws(self, op: Geometry) -> dict[str, int]:
        """Byte offsets in the prefill dequant's scratch (``gemm/IQ3_S``'s): after the scales' exponents and
        significands (16 n) WM a part's signs (8 lists of 64 rows; between k-tiles the scale words, ``_sb``), WK a
        k-tile's 9th bits, WD the scales' signs (a bit a row); its size."""
        WM = 16 * op.n
        WK = WM + 8 * 64
        WD = WK + 2 * op.n
        return {"WM": WM, "WK": WK, "WD": WD, "size": WD + 64}

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        # ws: the scales, a part's signs, a k-tile's 9th bits, the scales' signs (``_ws``); hb: d; ex: a part's gather
        # offsets; the grid's two copies (in two 16 KB regions: ``gemm_qd``)
        return {"ws": (1, self._ws(op)["size"]), "hb": (1, max(2 * op.n, 64)), "ex": (1, 64 * min(op.nm, PART)),
                "tab": (1, TAB_BYTES), "tabb": (1, TAB_BYTES)}

    def qd_kernels(self, op: Geometry, kernel: KernelFn, **types: MemType) -> DqKernels:
        # (_sbp: d pairs; _mk: a tile's 9th bits in whole bytes; _of*: 32 rows' offsets at a time)
        assert op.R == 20 and op.n % 32 == 0 and op.nm % 32 == 0, (op.R, op.n, op.nm)
        # (_mk's gathers and the aligned stores: the weight objects and the scratch 64-byte aligned, as the dequantizing
        # core's layouts place every buffer)
        assert op.unit_pitch % 64 == 0, op.unit_pitch
        return unit_kernels(op, kernel, **types, ex=64 * min(op.nm, PART), table=grid_halves())

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        R, UP, nm = op.R, op.unit_pitch, op.nm
        uw = unit_windows(R, op.tiles)

        def index_windows(r0: int, rows: int) -> list[tuple[int, int, int]]:
            """The index windows of compacted rows r0 .. in blocks of 32 rows, one per block and tile with rows in it:
            (block, the tile's first row in it, the byte of the tile's record 0 that holds the block's row 0)."""
            return [(c, lo - r0 - 32 * c, (UP - 2 * R) * t + 2 * (r0 + 32 * c)) for c in range(rows // 32)
                    for t, lo, _ in uw["seg"](r0 + 32 * c, r0 + 32 * (c + 1))]

        def sign_windows(r0: int, rows: int) -> list[tuple[int, int, int]]:
            """The sign windows of compacted rows r0 .., one per tile, each of two lists: (the tile's first row, the
            byte of list 0's or 1's record that holds row r0, which of the two: the other's are 24 bytes on or back)."""
            out = [(lo - r0, (UP - R) * t + r0 + (24 if hi - r0 > 40 else 0), int(hi - r0 > 40))
                   for t, lo, hi in uw["seg"](r0, r0 + rows)]
            assert all(lo >= 24 * second for lo, _, second in out), (r0, rows, out)
            return out

        parts = [(nm * h + r, min(PART, nm - r)) for h in range(op.n // nm) for r in range(0, nm, PART)]
        return {"UP": UP, **uw, **self._ws(op), "index_windows": index_windows, "sign_windows": sign_windows,
                "parts": parts, "part1": parts[0][1] if len({r for _, r in parts}) == 1 else 0, "OP": min(nm, PART) // 8,
                "MKL": (5, 7, 1, 3, 6, 0, 2, 4)}

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/k23", "mmv/g16", "mmv/iq3c", f"mmv/{fmt}")

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert R == 20, R  # (d of rows 2 s, 2 s + 1 at slot R + s: 16-byte aligned for the kernels' loads)
        return {"R3S": R, "TAB": TAB, "UNIT": UNIT}

    def mmv_table(self, fmt: str) -> np.ndarray:
        return grid_halves()


SLOT = Iq3sSlot()

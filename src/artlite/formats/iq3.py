"""IQ3_XXS tiles (98 B per row and super-block, the GGUF block's size; R <= 24 rows in 3 row groups of 8): per super-block a
unit of ``unit_bytes`` (``Iq3Slot.unit``: R 23 2320 B, 4 per 1024-column tile, nothing else in the tile) holding

- the grid indices [32-k group i 8][panel pair h 2][8-k panel l' 2][row group g][row 8][2] (the GGUF block's qs: each
  row's two indices of panel l = 2 h + l'; a panel's rows one list of 8 G rows; rows past R zero);
- the sign / scale words [i][row]: byte l = the prefix XOR c of group i's 7-bit sign field l (k 32 i + 8 l ..; c_j =
  f_0 ^ .. ^ f_j: the 8 signs, the 8th the parity of the field's, are c ^ (c << 1)) | bit l of its scale ls at bit 7;
- d [row] bf16;

in the order [indices | sign / scale words | d] (even super-blocks), [d | sign / scale words | indices] (odd ones: the
unit is 16 B off a 32-byte line, so the indices of every super-block start on one).

w = d (2 ls + 1) / 4 q, q = the index's grid value (``gguf_model.iq3xxs_grid``: 4 values per index, in {4 .. 62})
negated where its sign is set.

Decode (``mmv/IQ3_XXS``): a weight panel (8 rows x 8 k) is 16 grid entries read by the gather unit (``load_4x32``: four
lanes per instruction, entry i at byte 8 i of a table whose 32-byte groups of 8 entries are stored twice; lanes 0, 1
of an instruction from one copy, 2, 3 from the other, the copies in two 16 KB regions: in one region a gather waits a
cycle), its signs applied by a masked subtract (``vaddsub8``: the 8 signs of a row one byte of the 64-bit mask): ~6.5
cycles per panel, the move slot's 5 operations and the gathers' memory ports; then the MMUL against the x panels.
A core's half tile (two super-blocks) takes ~2300 cycles. The table (``grid_words``) is each core's buffer at ``TAB``,
resident or written by the format's page (``decode.design``'s tables); the panel loop takes its two copies as pointer
parameters (llvm-aie gives the gathers a memory operand only then)."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from ml_dtypes import bfloat16

from ..operators import templating
from .common import TAB, DqKernels, KernelFn, Slot, TileFormat, unit_kernels, unit_windows

if TYPE_CHECKING:
    from ..array.model import MemType
    from ..gemm.geometry import Geometry


def grid_words() -> np.ndarray:
    """A copy of the grid table for the gathers (TAB_BYTES / 4 uint32): entry i (its 4 values, int8) at byte 8 i, i.e.
    per group of 8 entries their 32 bytes twice."""
    from ..gguf_model import iq3xxs_grid

    g = np.ascontiguousarray(iq3xxs_grid()).view(np.uint32).reshape(32, 8)
    return np.concatenate([g, g], 1).reshape(-1)


GEMM_TAB = 4096  # bytes of a copy of the prefill's grid table


def gemm_words() -> np.ndarray:
    """A copy of the grid table for the prefill's 4x64 gathers (GEMM_TAB / 4 uint32): entry i its 4 values g as
    bits(bf16(g)) - 0x4000 (the gathers' lanes 0, 2 read an entry from the lower half of a 64-byte line, 1, 3 from the
    upper: per group of 4 entries their 32 bytes twice)."""
    from ..gguf_model import iq3xxs_grid

    g = (iq3xxs_grid().astype(bfloat16).view(np.uint16) - 0x4000).astype(np.uint16).reshape(64, 16)
    return np.ascontiguousarray(np.concatenate([g, g], 1)).view(np.uint32).reshape(-1)


# the decode GEMV (``decode.gemv``; the header's realignment and the scaling by d: ``mmv/k23``)
_MMV = templating.source("artlite/formats/iq3.mmv.cc.jinja")

# the MMUL and the scaling of IQ3_XXS and IQ3_S (their weight panels [i][l 4][g 3][64 B], scales [i][g 4][r 8])
_XSC = templating.source("artlite/formats/iq3.xsc.cc.jinja")

# one weight panel from its 16 grid entries' addresses and the signs (before ``mmv/IQ3_XXS``, which calls it)
_PANEL = templating.source("artlite/formats/iq3.panel.cc.jinja")


# the signs and scales of 16 rows' sign / scale words (``mmv/iq3signs``: IQ3_XXS's and IQ2's decode, before them)
SIGNS = templating.source("artlite/formats/iq3.signs.cc.jinja")

# GemmQd (prefill) on super-block units: the pass's rows compacted (tile t's rows from R t on: ``Iq3Slot._windows``)
_GEMM = templating.source("artlite/formats/iq3.gemm.cc.jinja")


class Iq3Slot(Slot):
    formats = (TileFormat("IQ3_XXS", 10, 98, 24, 1, 98, 0, planes=3, pad8_row=64, unit_align=16, dq_row_cycles=8.5,
                          mmv="iq3"),)
    sources: ClassVar[dict[str, str]] = {"mmv/IQ3_XXS": _MMV, "mmv/iq3panel": _PANEL, "mmv/iq3c": _XSC,
                                         "mmv/iq3signs": SIGNS, "gemm/IQ3_XXS": _GEMM}

    @staticmethod
    def unit(R: int) -> tuple[int, int, int, int]:
        """(unit, indices, sign / scale words, d) bytes of a super-block's unit of R rows (module docstring)."""
        I, S, D = 512 * -(-R // 8), 32 * R, 2 * R
        return -(-(I + S + D) // 16) * 16, I, S, D

    # GemmQd (prefill): super-block units

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return True

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return self.unit(rows)[0]

    def pass_tiles(self, fmt: str, rows: int, tiles: int) -> bool:
        # (two weight objects of up to 6 units in the dequantizing core's L1: 28 KB, a gate / up pass of a whole SiLU
        # group; MMUL columns <= 128)
        return tiles <= 6

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        # ws: S, the signs (_sb: first the sign / scale words), a k-tile's index lists (``gemm/IQ3_XXS``'s head
        # comment); hb: d; the grid table's two copies (in two 16 KB regions: ``gemm_qd``)
        return {"ws": (1, 64 * op.n), "hb": (1, max(2 * op.n, 64)), "tab": (1, GEMM_TAB), "tabb": (1, GEMM_TAB)}

    def qd_kernels(self, op: Geometry, kernel: KernelFn, **types: MemType) -> DqKernels:
        assert 16 < op.R <= 24 and op.n % 16 == 0 and op.nm % 16 == 0, (op.R, op.n)  # (3 row groups)
        return unit_kernels(op, kernel, **types, table=gemm_words())

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        U, I, S, _ = self.unit(op.R)
        return {"UP": op.unit_pitch, "U3": U, "I3": I, "S3": S, "size": 64 * op.n,
                "windows": partial(self._windows, op), "mask": unit_windows(op.R, op.tiles)["mask"]}

    @staticmethod
    def _windows(op: Geometry, e: int, step: int, streams: int
                 ) -> tuple[list[list[SimpleNamespace]], list[list[tuple[int, int, int]]]]:
        """The compaction of the pass's rows of e bytes (tile t's from t times the unit pitch on) into 64-byte lines:
        per load FIFO (``streams``: about as many loads each) its windows of 64 bytes of the tiles, per line the
        (window, lo, hi) whose bytes lo .. hi - 1 are the line's. Rows of a tile that fit 64 bytes are one window,
        rotated by rot bytes if they cross into a second line (a move-slot operation for a load less); more rows a
        window per line.
        A window: its index i and first line, its place at, fill: a jump before it (64 B after the FIFO's last window
        it takes only a pop), inc: the bytes to the FIFO's next window past the 64 read (after the last: to the first,
        ``step`` bytes on, where the loop's next iteration starts)."""
        pieces, one = unit_windows(op.R, op.tiles)["seg"], e * op.R <= 64
        order: list[SimpleNamespace] = []
        lines: list[list[tuple[int, int, int]]] = []
        for c in range(-(-e * op.n // 64)):
            lines.append([])
            for t, q0, q1 in pieces(64 // e * c, min(64 // e * (c + 1), op.n)):
                start = e * op.R * t - 64 * c  # (the tile's first row in the line; < 0: it started in the one before)
                if not (one and start < 0):
                    rot = -start % 64 if one and start + e * min(op.R, op.n - op.R * t) > 64 else 0
                    order.append(SimpleNamespace(i=len(order), line=c, rot=rot,
                                                 at=t * op.unit_pitch - (0 if rot else start)))
                lines[c].append((len(order) - 1, e * q0 - 64 * c, e * q1 - 64 * c))
        loads = [1 + (i == 0 or w.at != order[i - 1].at + 64) for i, w in enumerate(order)]
        runs: list[list[SimpleNamespace]] = [[] for _ in range(streams)]
        for w in order:
            runs[sum(loads[:w.i]) * streams // sum(loads)].append(w)
        for run in runs:
            for i, w in enumerate(run):
                w.fill = i == 0 or w.at != run[i - 1].at + 64
                w.inc = run[i + 1].at - w.at - 64 if i + 1 < len(run) else step and run[0].at + step - w.at - 64
        return runs, lines

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/k23", "mmv/iq3signs", "mmv/iq3panel", "mmv/iq3c", f"mmv/{fmt}")

    def mmv_table(self, fmt: str) -> np.ndarray:
        return grid_words()

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert 16 < R <= 24, R  # (3 row groups: the kernels' layout)
        U, I, S, _ = self.unit(R)
        return {"RI3": R, "TAB": TAB, "U3": U, "I3": I, "S3": S}


SLOT = Iq3Slot()

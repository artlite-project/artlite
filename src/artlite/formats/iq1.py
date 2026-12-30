"""IQ1_S and IQ1_M tiles (50 and 56 B per row and super-block, the GGUF blocks' sizes; R <= 32 rows in 4 row groups of
8, rows past R zero): per super-block a unit of ``UNITS[fmt]`` B (4 per 1024-column tile, nothing else in the tile),
the 8-k blocks of a row in panel order e = [32-k group i 8][8-k panel l 4][row group g 4][r 8] (128 panels of 8 rows x 8
k: row 8 g + r's 8-k block 4 i + l, one grid entry).

IQ1_S (2240 B: the tile's 9280 hold it whole):

- MK (at 0, 2 KB): per 16 entries (e // 16: the 8-k block (i, l)'s rows 16 j .. 16 j + 15, two panels) [A 16 | B 16]: an
  entry's grid masks (``grid_masks``: bit k of A = value k nonzero, of B = negative), no table to look up;
- SC (at 2048, 128 B): [g 4][r 8][i' 4] the nibbles s | dneg << 3 of groups 2 i' (low) and 2 i' + 1, s the 3-bit scale,
  dneg the group's delta sign;
- D (at 2176, 64 B): [row] bf16(d).

IQ1_M (1856 B; the masks and the deltas' signs would take 9984 B a tile: its grid indices):

- LO (at 0, 1 KB): [e] the grid indices' low bytes;
- HB (at 1024, 512 B): [half q 2][bit b 4][word m 16] u32: bit n of word (q, b, m) = bit 8 + b of the index of entry 512 q
  + 32 m + n (b 0 .. 2), b 3: that block's delta is negative;
- SC (at 1536, 256 B): [g 4][r 8][i 8] the scales of the group's 16-k halves, s0 | s1 << 4;
- D (at 1792, 64 B): [row] bf16(d), the fp16 of the GGUF scale words' top nibbles.

w = d (2 s + 1) (g + delta / 8): g the index's grid value (``gguf_model.iq1_grid``: 8 values per index, in {-1, 0, 1}),
delta = -1 where dneg, else 1; s per 32-k group (IQ1_S) or 16-k half (IQ1_M), delta per group (IQ1_S) or 8-k block
(IQ1_M).

IQ1_M's grid as the decode's gather table (``grid_words``): entry i = [A | B] (16 bits); 2048 entries, 4 KB: no room for
the 4x16 gathers' two copies of each 32-byte half (``common.TAB``'s two 2 KB slots per core half), so the table holds
every entry once. Index bit 10 picks the slot, bits 0 .. 7 the entry's line and place (byte 4 lo), bit 8 the slot's
upper 1 KB, bit 9 the line's 32-byte half; a gather lane reads the half of its parity, so a row's entry is gathered by two
lanes (the even one reads half 0, the odd one half 1) and bit 9 picks. A gather's two rows share a table region in half
of the gathers (their bit 10), and wait a cycle for its banks.

Decode (``mmv/iq1``): per super-block the scales 2 s + 1 as bf16 and d (``_iq1_ss``; IQ1_S: also the deltas, through the
32-k sum panels: per row group yu = XS (delta (2 s + 1) / 8) on the MMUL, which the half's scaling starts from), then per
half (4 groups) the weight panels: IQ1_S from MK (``_iq1_pm``: per panel its A and B as 64-bit masks, w = sel(0, 1, A)
signed by B), IQ1_M from its gathers (the offsets ``_iq1_off``: 4 lo + 1024 b8 + D b10, D the core half's second table
copy's distance from its first, each twice; ``_iq1_g``: per two panels 8 4x16 gathers, the candidates in order by
``T16_16x4_lo``, the masks [Ae | Be | Ao | Bo] of the 16 rows by one ``T8_16x4``, b9 picking a row's half by one select;
``_iq1_p``: the panel = sel(0, 8, A) signed by B plus the deltas +-1, 8 g + delta at exponent 130: (8 g + delta) / 8),
the MMUL (``_iq1_x``: per 16-k half h of a group c = bf16 of its two panels' sums) and y += hilo(yu + sum c (2 s + 1)) d
(``_iq1_sc``; 8 slots: ``_k23scg``).

Prefill (GemmQd, ``gemm/IQ1_*``): on a k-tile's first call the rows' scales S = bf16(d (2 s + 1) / 8) and the deltas'
masks, per call the panels w = S (8 g + delta), rounded once. IQ1_S (``_prep``, ``_iq1s``): 1 + 8 g delta is 1, 9 or -7,
two selects by words of MK, and one product with S delta gives the panel. IQ1_M: also the gathers' offsets on the first
call (``_lists``, ``_scales``), and per call first the panels' values g (``_iq1g``), which lie in the D object that the
panels (``_iq1p``) then fill. Its table (``code_words``) holds an entry's 8 values as 2-bit codes, 2 bytes: a 4x16
gather returns them at each lane's start, and one integer MMUL per panel turns them into 64 g. The gathers bound that
loop (9 cycles per 4 panels; the decode's masks also take a transpose and two selects a panel). Index bit 10 picks the
table's half (4 KB each) by the offset, so that all lanes of a gather read from one base, and lanes 0 and 2 or 1 and 3
with the same bit 10 cost a cycle (two whole copies: 16 KB). S (8 g + delta) is an integer product in the low bits of a
float (IQ4's: ``iq4``).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..operators import templating
from .common import TAB, DqKernels, KernelFn, Slot, TileFormat, unit_kernels

if TYPE_CHECKING:
    from ..array.model import MemType
    from ..gemm.geometry import Geometry

FORMATS = (("IQ1_S", 17, 50, 8.0), ("IQ1_M", 18, 56, 11.0))  # (name, fid, GGUF bytes per 256, dq_row_cycles)
ROWS = 32  # rows of a tile (4 row groups)
UNITS = {"IQ1_S": 2240, "IQ1_M": 1856}  # bytes of a super-block's unit
MK = 0  # the IQ1_S units' first part (module docstring)
SC = {"IQ1_S": 2048, "IQ1_M": 1536}
D = {"IQ1_S": 2176, "IQ1_M": 1792}
PLANES = 4  # IQ1_M's HB bit planes


@functools.cache
def grid_masks() -> np.ndarray:
    """The grid's entries as masks (2048,) uint16 A | B << 8: bit k of A = value k nonzero, of B = negative (IQ1_S's MK;
    the native packer's)."""
    from ..gguf_model import iq1_grid

    g = iq1_grid().astype(np.int32)
    bits = (1 << np.arange(8)).astype(np.uint16)
    out = ((g != 0) * bits).sum(-1, dtype=np.uint16) | (((g < 0) * bits).sum(-1, dtype=np.uint16) << 8)
    out.flags.writeable = False
    return out


@functools.cache
def code_words() -> np.ndarray:
    """IQ1_M's grid as the prefill's 4x16 gather table: (2, 1024) uint32, half h holding the entries of index bit 10 =
    h: entry i = its 8 values as 2-bit codes g mod 4 (value k at bits 2 k) at address 4 (i & 1023) of a half whose
    32-byte groups of 16 entries are stored twice."""
    from ..gguf_model import iq1_grid

    e = ((iq1_grid().astype(np.int32) & 3) << 2 * np.arange(8)).sum(-1).astype(np.uint16).reshape(2, -1, 1, 16)
    out = np.ascontiguousarray(np.concatenate([e, e], 2)).reshape(2, -1).view(np.uint32)
    out.flags.writeable = False
    return out


def grid_words() -> np.ndarray:
    """IQ1_M's grid as the decode gather table's two slots (``Slot.mmv_table``): (2, 512) uint32, slot s holding the
    entries of index bit 10 = s: entry i (A | B << 8) at byte 64 L + 32 h + 2 p of its slot, L = (i >> 4 & 15) + 16 (i
    >> 8 & 1), h = i >> 9 & 1, p = i & 15 (module docstring)."""
    e = grid_masks()
    i = np.arange(2048)
    pos = 32 * ((i >> 4 & 15) + 16 * (i >> 8 & 1)) + 16 * (i >> 9 & 1) + (i & 15)  # (the halfword in its slot)
    out = np.zeros((2, 1024), np.uint16)
    out[i >> 10, pos] = e
    return out.view(np.uint32)


# the decode GEMV (``decode.gemv``; the scaling of 8 slots: ``mmv/k23``)
_MMV = templating.source("artlite/formats/iq1.mmv.cc.jinja")

# GemmQd (prefill) on super-block units: tiles of 32 rows (``iq2``'s structure)
_GEMM = templating.source("artlite/formats/iq1.gemm.cc.jinja")


class Iq1Slot(Slot):
    formats = tuple(TileFormat(name, fid, nb, ROWS, 1, nb, 0, planes=1, unit_fixed=UNITS[name], dq_row_cycles=dq,
                               mmv=name.lower().replace("_", "")) for name, fid, nb, dq in FORMATS)
    sources: ClassVar[dict[str, str]] = {"mmv/iq1": _MMV, **{f"gemm/{name}": _GEMM for name, *_ in FORMATS}}

    # GemmQd (prefill): super-block units

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return True

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return UNITS[fmt]

    def pass_tiles(self, fmt: str, rows: int, tiles: int) -> bool:
        return tiles <= 4  # (MMUL columns <= 128: a gate / up pass of a whole SiLU group)

    def _ws(self, op: Geometry) -> dict[str, int]:
        """The prefill dequant's scratch (bytes, ``gemm/IQ1_*``'s) and its size. IQ1_S: the deltas' masks WM [i'' 2][n],
        the scales WS [i'' 2][n] bf16. IQ1_M: the gathers' offsets WL [16-row block][ks 8][16] i16, the deltas' masks
        WM [tile][ks 8][32], the scales as WH [block][4][16] u16 and WB [block][4][16] (a call's values g lie in the D
        object that its panels fill: the kernels' source)."""
        n = op.n
        if op.fmt == "IQ1_S":
            return {"WM": 0, "WS": 2 * n, "size": 6 * n}
        return {"WL": 0, "WM": 16 * n, "WH": 24 * n, "WB": 32 * n, "size": 36 * n}

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        # ws: the prep's results (``_ws``); hb: unused; IQ1_M: the grid table's halves (two 16 KB regions: ``gemm_qd``)
        tabs = dict.fromkeys(("tab", "tabb"), (1, code_words()[0].nbytes)) if op.fmt == "IQ1_M" else {}
        return {"ws": (1, self._ws(op)["size"]), "hb": (1, 64), **tabs}

    def qd_kernels(self, op: Geometry, kernel: KernelFn, **types: MemType) -> DqKernels:
        assert op.R == ROWS and op.n == ROWS * op.tiles and op.nm % ROWS == 0, (op.R, op.n, op.tiles, op.nm)
        assert op.unit_pitch == UNITS[op.fmt], op.unit_pitch
        return unit_kernels(op, kernel, **types, sb=False, table=code_words() if op.fmt == "IQ1_M" else None)

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        return {"UP": op.unit_pitch, "UNIT": UNITS[op.fmt], "F": int(op.fmt == "IQ1_M"), "B": PLANES, "MKO": MK,
                "SCO": SC[op.fmt], "DO": D[op.fmt], **self._ws(op)}

    # the decode GEMV

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/k23", "mmv/iq1")

    def mmv_table(self, fmt: str) -> np.ndarray | None:
        return grid_words() if fmt == "IQ1_M" else None

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert R == ROWS, R  # (4 row groups: the kernels' layout)
        return {"UNIT1": UNITS, "SC1": SC, "D1": D, "MK1": MK, "TAB": TAB}


SLOT = Iq1Slot()

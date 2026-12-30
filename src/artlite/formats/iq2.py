"""IQ2_XXS, IQ2_XS and IQ2_S tiles (66, 74 and 82 B per row and super-block, the GGUF blocks' sizes; R <= 24 rows in 3
row groups of 8, rows past R zero): per super-block a unit of ``UNIT`` B (4 per 1024-column tile, nothing else in the
tile) holding, the 8-k blocks of a row in panel order p = [32-k group i 8][8-k panel l 4][row group g 3] (96 panels of 8
rows x 8 k: row 8 g + r's 8-k block 4 i + l, one grid entry):

- LO (at 0, 768 B): [p][r 8] the grid indices' low bytes;
- SG (at 768, 1 KB): [i][row 32][l 4] the 8-k blocks' signs: IQ2_XXS and IQ2_XS the prefix XOR c of the 7-bit sign
  field (c_j = f_0 ^ .. ^ f_j: the 8 signs, the 8th the parity of the field's, are c ^ (c << 1)), IQ2_XXS with bit l of
  its 32-group's scale ls at bit 7 (IQ3_XXS's sign / scale words); IQ2_S the 8 signs (bit j: value j negative);
- SC (at 1792, 256 B; IQ2_XS, IQ2_S): [i][g 4][r 8] the GGUF scales byte (16-group 2 i's scale in the low nibble,
  2 i + 1's in the high);
- HB (at 2048, 192 B; IQ2_XS, IQ2_S): [half q 2][bit b 2][word m 12] u32: bit n of word (q, b, m) = bit 8 + b of the
  index of entry 32 m + n of the half's panels (i in 4 q .. 4 q + 3, in panel order);
- D (at 2240, 48 B): [row] bf16(d) / 2 (IQ2_XXS) or / 8.

w = D S q: S = (2 ls + 1) / 4 of the 32-group (IQ2_XXS), 2 sc + 1 of the 16-group (IQ2_XS, IQ2_S); q = the index's
grid value (``gguf_model.iq2_grid``: 8 values per index, in {8, 25, 43}) negated where its sign is set.

The grids as the decode's gather tables (``grid_words``): entry i = [A | B] (16 bits), A's bit k = value k of the entry
>= 25, B's = value k is 43, so that g = 43 where B, else 25 where A, else 8.

Decode (``mmv/iq2``): per super-block the signs as masks and the scales (``_iq2_ss``; IQ2_XXS and IQ2_XS through
IQ3_XXS's ``_iq3_signs``), then per half (4 groups) the gather offsets (``_iq2_off``: 4 lo + 1024 b8 + D b9, IQ2_XXS 16 (lo
& 127) + D b7, u16), the weight panels (IQ2_XS, IQ2_S ``_iq2_w``: a panel's 8 entries by two 4x16 gathers, its A and B
bytes as 64-bit masks by one byte transpose ``T8_8x8``, g = sel(sel(8, 25, A), 43, B); IQ2_XXS ``_iq2_wv``: its 8 rows'
values by two 4x64 gathers from ``value_words``; the signs by a masked subtract), the MMUL (``_iq2_x``: per 16-k half of a
group c = bf16 of its two panels' sums) and the scaling (``_iq2_sc``: y += hilo(sum c S) D). The decode's tables: IQ2_XXS's
values as its halves (index bit 7, 2 KB each), IQ2_S's masks as its halves (index bit 9, 2 KB each), one half in each copy
slot of the core half (``common.TAB``), every lane at the first copy and D its distance to the second; IQ2_XS's masks 2
KB per copy (lanes 0, 1 of a gather from one copy, 2, 3 from the other).

Prefill (GemmQd, ``gemm/IQ2_*``): on a k-tile's first call its index lists, the signs as masks and the scales; per call
the panels' values g (``_iq2g``), then the panels with their signs (``_iq2s``). The tables (``nibble_words``) hold an
entry's 8 values as nibbles, which one integer MMUL per panel turns into g: the gathers bound that loop (10 cycles per 4
panels). From the masks A | B a panel takes a byte transpose, two selects and the moves of their masks, all in the move
slot (9 cycles a panel). A table is 4 KB (IQ2_XXS 2 KB); IQ2_S's index bit 9 picks the copy, so that all lanes of a gather
read from one base, and lanes 0 and 2 or 1 and 3 with the same bit 9 cost a cycle (two whole copies: 16 KB). The values of
a call lie in the D object that its panels then fill, not in the scratch.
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

# (name, fid, GGUF bytes per 256, dq_row_cycles)
FORMATS = (("IQ2_XXS", 14, 66, 12.0), ("IQ2_XS", 15, 74, 13.0), ("IQ2_S", 16, 82, 13.5))
UNIT = 2304  # bytes of a super-block's unit
ROWS = 24  # rows of a tile (3 row groups)


def grid_words(fmt: str) -> np.ndarray:
    """The grid as gather tables (uint32 words, ``Slot.mmv_table``): entry i = A | B << 8 (module docstring) at byte 4 i of
    a table whose 32-byte groups of 16 entries are stored twice; IQ2_S: (2, 512) words, its halves (entries 512 h ..) in
    copy h."""
    from ..gguf_model import iq2_grid

    g = iq2_grid(fmt).astype(np.int32)
    bits = (1 << np.arange(8)).astype(np.uint16)
    e = ((g >= 25) * bits).sum(-1, dtype=np.uint16) | (((g == 43) * bits).sum(-1, dtype=np.uint16) << 8)
    tables = e.reshape(-1, 512) if e.size > 512 else e.reshape(1, -1)
    out = np.stack([np.concatenate([t.reshape(-1, 16)] * 2, 1).reshape(-1).view(np.uint32) for t in tables])
    return out if len(out) > 1 else out[0]


@functools.cache
def nibble_words(fmt: str) -> np.ndarray:
    """The grid as the prefill's 4x32 gather tables (uint32, one row per copy): entry i = its 8 values as nibbles c
    (value k at bits 4 k), g = 25 - 17 c modulo 256: 1, 0, 14 for 8, 25, 43; entry i at address 8 i of a table whose
    32-byte groups of 8 entries are stored twice; IQ2_S: its halves (entries 512 h ..) in copy h."""
    from ..gguf_model import iq2_grid

    c = np.select([(g := iq2_grid(fmt)) == 8, g == 43], [1, 14], 0).astype(np.uint32)
    e = (c << (4 * np.arange(8, dtype=np.uint32))).sum(-1, dtype=np.uint32)
    tables = e.reshape(-1, min(e.size, 512))
    words = [np.concatenate([t.reshape(-1, 8)] * 2, 1).reshape(-1) for t in tables]
    return np.stack(words if len(words) == 2 else words * 2)


def value_words() -> np.ndarray:
    """IQ2_XXS's grid as the decode's 4x64 gather table (``Slot.mmv_table``): (2, 512)
    uint32, slot s holding the entries of index bit 7 = s, entry i's 8 values as bytes at byte 64 G + 8 e of its slot and
    again 32 further (a 4x64 lane reads the 32-byte half of its parity), G = (i & 127) >> 2, e = i & 3: offset 16 (i &
    127) + D b7."""
    from ..gguf_model import iq2_grid

    g = iq2_grid("IQ2_XXS").astype(np.uint8).reshape(2, 32, 1, 4, 8)  # (slot, group, -, entry, values)
    return np.ascontiguousarray(np.concatenate([g, g], 2)).reshape(2, 2048).view(np.uint32)


# the decode GEMV (``decode.gemv``; the scaling by D: ``mmv/k23``, the signs of IQ2_XXS and IQ2_XS: ``mmv/iq3signs``)
_MMV = templating.source("artlite/formats/iq2.mmv.cc.jinja")

# GemmQd (prefill) on super-block units: tiles of 24 rows, each 8-row half of the MMUL in one tile
_GEMM = templating.source("artlite/formats/iq2.gemm.cc.jinja")


class Iq2Slot(Slot):
    formats = tuple(TileFormat(name, fid, nb, ROWS, 1, nb, 0, planes=2, unit_fixed=UNIT, dq_row_cycles=dq,
                               mmv=name.lower().replace("_", "")) for name, fid, nb, dq in FORMATS)
    sources: ClassVar[dict[str, str]] = {"mmv/iq2": _MMV, **{f"gemm/{name}": _GEMM for name, *_ in FORMATS}}

    # GemmQd (prefill): super-block units

    def planar(self, fmt: str, rows: int, kc: int) -> bool:
        return True

    def unit_bytes(self, fmt: str, rows: int, nsb: int) -> int:
        return UNIT

    def pass_tiles(self, fmt: str, rows: int, tiles: int) -> bool:
        # (two weight objects of up to 6 units in the dequantizing core's L1: 27 KB, a gate / up pass of a whole SiLU
        # group; MMUL columns <= 144)
        return tiles <= 6

    def _ws(self, op: Geometry) -> dict[str, int]:
        """The prefill dequant's scratch (bytes, ``gemm/IQ2_*``'s): the lists' and the scales' pitch LP (rows: the pass's
        tiles' or the MMUL's), the lists WL [ks 8][LP] i16, the masks WM [16-row block][i'' 2][64], the scales WS [i'' 2]
        [h 2][LP] bf16; its size (a call's values g lie in the D object that its panels fill: the kernels' source)."""
        LP = -(-max(op.n, ROWS * op.tiles) // 16) * 16
        WL = 0
        WM = WL + 16 * LP
        WS = WM + 8 * op.n
        return {"LP": LP, "NS": LP, "WL": WL, "WM": WM, "WS": WS, "size": WS + 8 * LP}

    def qd_scratch(self, op: Geometry) -> dict[str, tuple[int, int]]:
        # ws: the lists, masks and scales (``_ws``); hb: unused; the grid table's two copies (in two 16 KB regions:
        # ``gemm_qd``)
        tab = nibble_words(op.fmt)[0].nbytes
        return {"ws": (1, self._ws(op)["size"]), "hb": (1, 64), "tab": (1, tab), "tabb": (1, tab)}

    def qd_kernels(self, op: Geometry, kernel: KernelFn, **types: MemType) -> DqKernels:
        assert op.R == ROWS and op.n % 16 == 0 and op.nm % 16 == 0, (op.R, op.n, op.nm)
        assert op.unit_pitch == UNIT, op.unit_pitch
        return unit_kernels(op, kernel, **types, sb=False, table=nibble_words(op.fmt))

    def qd_template_vars(self, op: Geometry) -> dict[str, object]:
        hsrc = [(h // 3, h % 3) if h // 3 < op.tiles else None for h in range(op.n // 8)]
        return {"UP": op.unit_pitch, "F2": [f for f, *_ in FORMATS].index(op.fmt), "hsrc": hsrc, **self._ws(op)}

    # the decode GEMV

    def mmv_supports(self, fmt: str, nsb: int) -> bool:
        return nsb == 4  # (two super-blocks per core)

    def mmv_parts(self, fmt: str, nsb: int) -> tuple[str, ...]:
        return ("mmv/k23", "mmv/iq3signs", "mmv/iq2")

    def mmv_table(self, fmt: str) -> np.ndarray:
        return value_words() if fmt == "IQ2_XXS" else grid_words(fmt)

    def mmv_vars(self, fmt: str, tile_bytes: int, nsb: int) -> dict[str, object]:
        R = self.format(fmt).rows(tile_bytes, nsb)
        assert 16 < R <= ROWS, R  # (3 row groups: the kernels' layout)
        return {"UNIT2": UNIT, "TAB": TAB}


SLOT = Iq2Slot()

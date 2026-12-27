"""The HC mixers' GEMMs of a prefill on the decode image's regions (``decode.hc``: "hcd_<m>", "hcu_<m>").

- ``down``: [lo | inject] partial sums: column c's tiles hold every row of the down matrix over its own K slice (the
  streams' channels H / 8 c .. of each, ``Block.cat``), so the GEMM runs split over K (``GemmQOperator``'s
  ``a_split``): column c's A is the normed streams' panels from K column c ``K`` on (the panels' K permuted as the
  image's: [column][stream][its channels]), its rows' partial sums (bf16) at c ``pitch`` of each token's C row; the
  consumer sums the 8 columns' parts. Planar tiles run planned passes (``prefill.planar``), tile-major ones (BFP16 of
  a BF16 mixer, Q4_K: ``gemm.geometry.tile_major``) passes of 64 rows.
- ``up``: the gates of the streams: GemmQd on the row-group tiles (K = the rank, a block per stream of the column's
  channels, ``prefill.row_group``), a token's outputs of column c from c ``pitch`` on: [stream][the block's rows] (each
  block's valid rows first, then its tile padding), as their sigmoids' bytes round(255 sigmoid(g))
  (``GemmQOperator``'s ``c_u8``: half the gates' bf16 bytes through DDR, in bricks of ``U8_BRICK`` tokens, written and
  read by ``HcMixOperator``, which then computes no sigmoid).
"""

from ...decode.image import Region
from ...gemm.geometry import L1Error, planar
from ...operators.design import COLS
from .. import gemm as PG
from ..row_group import row_group_block, row_group_gemm


def down_pitch(region: Region, T: int) -> int:
    """C columns per column of ``down`` (its passes' whole-line windows, in whole 64-byte lines)."""
    return -(-PG._extents(region, [0], T, region.K_in, False)[0] // 32) * 32


def down(region: Region, T: int, *, pitch: int, ops: dict | None = None,
         mc_param: str = "", mc_unit: int = 0) -> PG.Gemm:
    """The down GEMM of T tokens (module docstring), C rows of COLS ``pitch`` (>= ``down_pitch``)."""
    (b,) = region.blocks
    assert b.cat and region.n_kc == 1 and pitch >= down_pitch(region, T), (region.name, pitch)
    if planar(b.fmt, b.R, region.kc):
        out_cols = PG._plan(region, [0], T, region.K_in, False).out_cols([0], [pitch])
    else:  # (tile-major passes of ``PG.ROWS`` rows)
        out_cols = [[pitch * c + PG.ROWS * p for p in range(-(-b.tiles // PG._tp(b)))] for c in range(COLS)]
    kw = PG._kw(region, [0], T, region.K_in, COLS * pitch, out_cols, few=False)
    kw.update(a_cols=(0, COLS * region.K), a_split=region.K)
    if mc_param:
        kw.update(mc_param=mc_param, mc_unit=mc_unit)
    op = PG.gemm_op(kw, T, "qkv", ops)
    assert op.geo.writes(0, PG._valid(region, 0)), (b.fmt, b.R)
    return PG.Gemm(op, region.offset - op.hdr_skip)


UP_M = (48, 32)  # tokens per MAC row, the first whose four slots' C tiles and a pass's C object fit L1 (Q6_K's, Q5_K's)


def up_tiles(region: Region) -> int:
    """Tiles per pass of ``up``: 4 (Q6_K: 44 rows a slot, 176 outputs a pass), of tiles of more than 16 rows the most of
    64 rows a slot whose outputs are whole groups of 8 bytes (IQ3_S's 20 rows: 3; Q3_K's 21: 2)."""
    b, _ = row_group_block(region)
    return next(t for t in (4, 3, 2, 1) if t * b.R <= PG.ROWS and t * b.R * b.G % 8 == 0)


def up_pitch(region: Region) -> int:
    """C columns per column of ``up`` (its passes', in whole 64-byte lines)."""
    (b, nt), t = row_group_block(region), up_tiles(region)
    return -(-(-(-nt // t) * t * b.G * b.R) // 32) * 32


def gates(region: Region) -> dict[str, int]:
    """``HcMixOperator``'s ``g_blk`` and ``g_pass`` for ``up``'s gates of the region: the bytes of a stream's block and
    of a pass, per token and column."""
    b, _ = row_group_block(region)
    return {"g_blk": b.tiles * b.G * b.R, "g_pass": up_tiles(region) * b.G * b.R}


def up(region: Region, T: int, *, pitch: int, ops: dict | None = None,
       mc_param: str = "", mc_unit: int = 0) -> PG.Gemm:
    """The up GEMM of T tokens (module docstring), C rows of COLS ``pitch`` bytes (>= ``up_pitch``): a pass's G slots in
    one C object (``slots``: a token's pass outputs are one run of its ``c_u8`` brick), ``UP_M`` tokens per MAC row."""
    for m in UP_M:
        try:
            return row_group_gemm(region, T, pitch=pitch, ops=ops, mac_rows=min(3, -(-T // m)), m=m,
                                  tiles=up_tiles(region), slots=row_group_block(region)[0].G, c_u8=True,
                                  mc_param=mc_param, mc_unit=mc_unit)
        except L1Error:
            if m == UP_M[-1]:
                raise
    raise AssertionError(UP_M)

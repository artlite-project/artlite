"""A prefill's GEMM on a region of row-group tiles (``decode.image.group_rows``: G = kc / width rows per tile row),
model-independent: an MoE layer's shared down (``moe.prefill``), a PARO Gemma's proj and Qwen4's HC up (``hc.gemm``:
consecutive blocks). GemmQd with ``groups`` (per pass G slots over the whole A strip; BFP16 tiles: GemmQ on the slots as
tiles of kc / G, ``GemmQOperator``'s ``run``), ``ROW_GROUP_TILES`` tiles per pass, column c's outputs from c ``pitch``
on (Q6_K's 11-row tiles: G R = 22 rows per tile, the column's last tile padded: a pitch of whole passes).
"""

from ..decode.image import Block, Region
from ..formats import slot
from ..gemm.geometry import L1Error, planar
from ..operators.design import COLS
from . import gemm as PG

ROW_GROUP_TILES = 4  # tiles per pass of a row-group GEMM (Q6_K: 44 rows, a 48-column MMUL)


def row_group_block(region: Region) -> tuple[Block, int]:
    """A row-group region's first block and its row tiles in a column: one block, or consecutive blocks of one format
    (Qwen4's HC up: a block per stream, ``decode.hc``), each of whole tiles."""
    b = region.blocks[0]
    assert all((x.fmt, x.R, x.G) == (b.fmt, b.R, b.G) and region.rt0[x.name] == sum(y.tiles for y in region.blocks[:i])
               for i, x in enumerate(region.blocks)), [x.name for x in region.blocks]
    return b, sum(x.tiles for x in region.blocks)


def row_group_tiles(region: Region) -> int:
    """Tiles per pass of a row-group GEMM on the region's blocks: ``ROW_GROUP_TILES``, or for planar tiles of fewer rows
    the fewest passes of at most 64 rows that the format's passes may hold, in the fewest tiles (Q8_0's 16 tiles of 8
    rows: 2 passes of 64 MAC columns instead of 4 of 32, the A strip streamed half as often)."""
    b, nt = row_group_block(region)
    best = ROW_GROUP_TILES
    if planar(b.fmt, b.R, region.kc):
        for t in range(ROW_GROUP_TILES + 1, 64 // b.R + 1):
            if -(-nt // t) < -(-nt // best) and slot(b.fmt).pass_tiles(b.fmt, b.R, t):
                best = t
    return best


def row_group_gemm(region: Region, T: int, *, pitch: int, row: int = 0, ops: dict | None = None, mac_rows: int = 0,
                   m: int = 0, tiles: int = 0, slots: int = 0, c_u8: bool = False,
                   mc_param: str = "", mc_unit: int = 0) -> PG.Gemm:
    """A dense GEMM of T tokens on a region of row-group tiles (the shared down; a PARO Gemma's proj; Qwen4's HC up:
    consecutive blocks, ``row_group_block``): GemmQd, ``groups`` G, passes of ``tiles`` tiles (default
    ``row_group_tiles``), column c's outputs from c pitch on (its tiles' rows in order), in rows of ``row`` bf16
    (default COLS pitch: the columns past them left alone), from packed C objects of two slots where they fit; mac_rows
    / m: the MAC rows and tokens per MAC row (default: 2 x 64 from T 128 on, else 1 x T); mc_param / mc_unit: the token
    chunks' count a scratchpad parameter (``GemmQOperator``'s); ``slots``: a C object's (``GemmQOperator``'s ``groups``;
    default 2); ``c_u8``: C as sigmoid bytes in token bricks (``GemmQOperator``'s: packed C objects of the pass's G
    slots)."""
    b, nt = row_group_block(region)
    G, R = b.G, b.R
    tiles = tiles or row_group_tiles(region)
    passes = -(-nt // tiles)
    assert tiles * passes * G * R <= pitch, (pitch, nt)
    if not mac_rows:
        mac_rows, m = (2, 64) if T >= 128 else (1, max(16, T))
    assert not row or row >= COLS * pitch
    kw = {"fmt": b.fmt, "rows": R, "M": T, "K": region.n_kc * region.kc, "N": row or COLS * pitch,
          "tile_bytes": region.tile_bytes, "col_bytes": region.col_stride, "passes": passes,
          "out_cols": [[pitch * c + tiles * G * R * p for p in range(passes)] for c in range(COLS)], "kc": region.kc,
          "kc_group": region.kc_group, "blocks": ((0, passes),), "region_rt": min(region.n_rt, tiles * passes),
          "groups": G}
    if mc_param:
        kw.update(mc_param=mc_param, mc_unit=mc_unit)
    if slots:
        kw["slots"] = slots
    if c_u8:
        kw["c_u8"] = True
    if planar(b.fmt, R, region.kc):
        kw["tiles"] = tiles
    elif tiles != 64 // R:  # (tile-major passes of other than 64 rows: a column's tiles in one pass; BFP16's 8-row
        # tiles in passes of ``tiles``)
        kw["tiles"] = tiles
    if b.fmt == "BFP16" and not c_u8 and region.kc // G >= 512:  # (a PARO checkpoint's F16 shared down: GemmQ on its
        # slots as tiles of kc / G, ``run``; else GemmQd, its dequantizing core copying the panels)
        n = 64 // R  # (row tiles of a pass)
        kw.update(K=region.kc // G, kc=region.kc // G, kc_group=1, groups=1, run=G, region_rt=G * kw["region_rt"],
                  tiles=n, passes=-(-nt * G // n),
                  out_cols=[[pitch * c + 64 * p for p in range(-(-nt * G // n))] for c in range(COLS)])
        kw["blocks"] = ((0, kw["passes"]),)
        assert G * nt % n == 0 and 64 * kw["passes"] <= pitch, (nt, pitch)
        op = PG.gemm_op(kw, T, "down", ops)
    else:  # (packed C objects of two slots, ``geometry``'s slots; one slot where they do not fit L1: PARO Gemma's proj,
        # 2 x 80 columns; tiles of an odd row count, whose slots are whole 32-bit words in pairs alone: fewer tiles)
        try:
            op = PG.gemm_qd_op({**kw, "c_pack": True}, mac_rows=mac_rows, m=m, ops=ops)
        except L1Error:
            if c_u8:  # (packed C objects only: the caller's m and tiles)
                raise
            if R % 2 and tiles > 1:  # (of 64 rows a slot at most, ``pack_plan``'s; whose passes the pitch holds: 7
                # tiles of 42 rows in 4 passes of 2, not 3 of 3)
                t = next(t for t in range(tiles - 1, 0, -1) if t * R <= PG.ROWS and -(-nt // t) * t * G * R <= pitch)
                return row_group_gemm(region, T, pitch=pitch, row=row, ops=ops, mac_rows=mac_rows, m=m, tiles=t,
                                      slots=slots, mc_param=mc_param, mc_unit=mc_unit)
            one = {"c_pack": True, "slots": 1} if planar(b.fmt, R, region.kc) else {}
            op = PG.gemm_qd_op({**kw, **one}, mac_rows=mac_rows, m=m, ops=ops)
    assert all(op.geo.writes(region.rt0[x.name] * G * R, PG._valid(region, i)) for i, x in enumerate(region.blocks)), \
        (b.fmt, R, G)
    return PG.Gemm(op, region.offset - op.w_skip)

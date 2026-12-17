"""An MoE layer's prefill GEMMs on its decode image (``qwen35.image``'s "moe_in", "sdown" and the expert slabs; GemmQ /
GemmQd, ``prefill.gemm``), model-independent.

- ``router``: the router's rows (BFP16 hi / lo planes per expert, a gated shared expert's gate planes after them)
  against x as [hi | lo] panels (``PrefillNormOperator(lo=True)``, a PARO layer's ``PrefillRotOperator(hilo=True)``:
  each weight k-tile against both planes', ``k_rep``), fp32 C, each expert's [hi, lo] row pair summed (``c_pairs``): per
  token and column c, row width ``router_pitch`` fp32, the column's E / 8 logits from c ``router_pitch`` on, then the
  shared gate's logit (``router_gate``; the rest: the zero rows of the gate's tile and the next region's tiles, never
  read), in as few passes as fit L1 (``router_tiles``: Qwen's 32 experts and gate a column in one pass of 10 tiles).
- ``shared_gate_up``: the shared expert's gate / up rows ("sgu", ``decode.image.gate_up_rows``) on the hi panels, its
  silu(gate) up as bfp16 panels of the shared width (passes of 64 rows, or a planar format's SiLU groups:
  ``gemm.geometry.gu_groups``).
- ``shared_down``: the shared expert's down ("sdown": row groups of G = kc / width rows per tile row,
  ``decode.image.group_rows``) on those panels: GemmQd with ``groups`` (per pass G slots over the whole A strip; BFP16
  tiles: GemmQ on the slots as tiles of kc / G, ``GemmQOperator``'s ``run``),
  ``ROW_GROUP_TILES`` tiles per pass, column c's outputs from c ``pitch`` on (Q6_K's 11-row tiles: G R = 22 rows per
  tile, the column's last tile padded: a pitch of whole passes).
"""

from ..formats import gu_tiles, slot
from ..gemm.geometry import L1Error, gu_groups, planar
from ..operators.design import COLS
from ..prefill import gemm as PG

ROW_GROUP_TILES = 4  # tiles per pass of a row-group GEMM (Q6_K: 44 rows, a 48-column MMUL)

PASS = 64  # rows of a tile-major pass


def gated(region: object) -> bool:
    """Whether an MoE layer's input region has the shared expert's gate (block "sgate")."""
    return any(b.name == "sgate" for b in region.blocks)


ROUTER_TILES = 10  # most tiles of a router pass (fp32 C of 80 outputs: 64 tokens per core row fit L1)


def router_tiles(region: object) -> tuple[int, int]:
    """(tiles, passes) of the router over a column's router and shared-gate tiles: as few passes as ROUTER_TILES
    allows, of an even tile count each (the MAC's 16-row blocks; the tiles past the column's: never read)."""
    b = region.block("router")
    nt = b.tiles + (region.block("sgate").tiles if gated(region) else 0)
    passes = -(-nt // ROUTER_TILES)
    tiles = -(-nt // passes)
    return tiles + tiles % 2, passes


def router_pitch(region: object) -> int:
    """fp32 values per token and column of the router's output (a pass: a pair per two rows)."""
    tiles, passes = router_tiles(region)
    return passes * tiles * region.block("router").R // 2


def router_gate(region: object) -> int:
    """The shared gate's logit in a column's router output (the pair after the column's experts)."""
    b = region.block("router")
    assert region.rt0["sgate"] == region.rt0["router"] + b.tiles, "the shared gate's tiles after the router's"
    return b.tiles * b.R // 2


CHUNK_PARAM, CHUNK_UNIT = "moe_t", 256  # a whole-chunk GEMM's token chunks (``GemmQOperator.mc_param``): a chunk's
# tokens / CHUNK_UNIT, the cores' own chunks of fewer tokens scaled from it


def router(image: object, region: object, T: int, *, ops: dict | None = None, whole: bool = False) -> PG.Gemm:
    """The router GEMM of T tokens (module docstring); C in bf16 units: per token COLS router_pitch fp32 values.
    ``whole``: the token chunks' count a scratchpad parameter (``chunk_param``: one design for any T)."""
    b = region.block("router")
    assert not region.half and b.fmt == "BFP16" and (not gated(region) or region.block("sgate").fmt == "BFP16")
    (tiles, passes), pitch = router_tiles(region), 2 * router_pitch(region)  # (pitch: bf16 units)
    kw = {"fmt": "BFP16", "rows": b.R, "M": T, "K": region.K, "N": COLS * pitch, "tile_bytes": region.tile_bytes,
          "col_bytes": region.col_stride, "passes": passes, "tiles": tiles,
          "out_cols": [[pitch * c + tiles * b.R * p for p in range(passes)] for c in range(COLS)], "kc": region.kc,
          "kc_group": region.kc_group, "blocks": ((region.rt0["router"], passes),),
          "region_rt": min(region.n_rt, region.rt0["router"] + passes * tiles), "k_rep": 2, "c_pairs": True}
    if whole:
        kw.update(mc_param=CHUNK_PARAM, mc_unit=CHUNK_UNIT)
    op = PG.gemm_op(kw, T, "qkv", ops)
    return PG.Gemm(op, region.offset - op.hdr_skip)


def shared_gate_up(image: object, region: object, T: int, *, width: int, ops: dict | None = None,
                   whole: bool = False) -> PG.Gemm:
    """The shared expert's gate / up GEMM of T tokens on x's hi panels (A of 2 hidden columns: [hi | lo]):
    silu(gate) up as bfp16 panels of ``width`` (the shared expert's) columns, column c's from width / COLS c on.
    ``whole``: as ``router``'s."""
    b = region.block("sgu")
    assert not region.half, "an MoE layer's input of whole K chunks"
    per = width // COLS  # (outputs per column)
    pl = planar(b.fmt, b.R, region.kc)
    # (tiles and outputs per pass: a whole SiLU group, 64; else 4 x [8 gate | 8 up] rows, 32: half a group of Q8_0's)
    tp, w = (gu_tiles(b.R), PASS) if gu_groups(b.fmt, b.R, region.kc) else (PASS // b.R, PASS // 2)
    passes = b.tiles // tp
    assert passes * w == per, (passes, per)
    kw = {"fmt": b.fmt, "rows": b.R, "M": T, "K": region.K, "N": width, "tile_bytes": region.tile_bytes,
          "col_bytes": region.col_stride, "passes": passes,
          "out_cols": [[per * c + w * p for p in range(passes)] for c in range(COLS)], "kc": region.kc,
          "kc_group": region.kc_group, "silu": True, "act": "silu", "c_bfp16": True,
          "blocks": ((region.rt0["sgu"], passes),), "region_rt": min(region.n_rt, region.rt0["sgu"] + b.tiles),
          "a_cols": (0, 2 * region.K)}
    if pl:
        kw["tiles"] = tp
    if whole:
        kw.update(mc_param=CHUNK_PARAM, mc_unit=CHUNK_UNIT)
    if pl and whole:  # token chunks of CHUNK_UNIT: 2 MAC rows of 128 (one C tile, no pingpong) where they fit L1, the
        # weights streamed once per chunk (Q8_0's half groups: 0.36 instead of 0.48 ms at T 1024), else of 64
        try:
            op = PG.gemm_qd_op(kw, mac_rows=2, m=CHUNK_UNIT // 2, ops=ops, pingpong=False)
        except L1Error:
            op = PG.gemm_qd_op(kw, mac_rows=2, m=64, ops=ops)
    else:
        op = PG.gemm_op(kw, T, "gu", ops)
    return PG.Gemm(op, region.offset - op.hdr_skip)


def shared_pitch(image: object, layers: list[int]) -> int:
    """The shared down's output column pitch over the layers: the widest column of row-group tiles in whole passes
    (``row_group_gemm``), in whole 32 values (the combine's 64-byte loads of a column's block)."""
    out = 0
    for L in layers:
        r = image.region(L, "sdown")
        b, t = r.blocks[0], row_group_tiles(r)
        out = max(out, -(-b.tiles // t) * t * b.G * b.R)
    return -(-out // 32) * 32


def row_group_block(region: object) -> tuple[object, int]:
    """A row-group region's first block and its row tiles in a column: one block, or consecutive blocks of one format
    (Qwen4's HC up: a block per stream, ``decode.hc``), each of whole tiles."""
    b = region.blocks[0]
    assert all((x.fmt, x.R, x.G) == (b.fmt, b.R, b.G) and region.rt0[x.name] == sum(y.tiles for y in region.blocks[:i])
               for i, x in enumerate(region.blocks)), [x.name for x in region.blocks]
    return b, sum(x.tiles for x in region.blocks)


def row_group_tiles(region: object) -> int:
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


def row_group_gemm(region: object, T: int, *, pitch: int, row: int = 0, ops: dict | None = None, mac_rows: int = 0,
                   m: int = 0, whole: bool = False, tiles: int = 0, slots: int = 0, c_u8: bool = False,
                   mc_param: str = "", mc_unit: int = 0) -> PG.Gemm:
    """A dense GEMM of T tokens on a region of row-group tiles (the shared down; a PARO Gemma's proj; Qwen4's HC up:
    consecutive blocks, ``row_group_block``): GemmQd, ``groups`` G, passes of ``tiles`` tiles (default
    ``row_group_tiles``), column c's outputs from c pitch on (its tiles' rows in order), in rows of ``row`` bf16
    (default COLS pitch: the columns past them left alone), from packed C objects of two slots where they fit; mac_rows
    / m: the MAC rows and tokens per MAC row (default: 2 x 64 from T 128 on, else 1 x T); ``whole``: as ``router``'s;
    ``slots``: a C object's (``GemmQOperator``'s ``groups``; default 2); ``c_u8``: C as sigmoid bytes (``GemmQOperator``'s,
    packed C objects only)."""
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
    if whole:
        kw.update(mc_param=CHUNK_PARAM, mc_unit=CHUNK_UNIT)
    elif mc_param:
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
                  passes=-(-nt * G // n),
                  out_cols=[[pitch * c + 64 * p for p in range(-(-nt * G // n))] for c in range(COLS)])
        kw["blocks"] = ((0, kw["passes"]),)
        assert G * nt % n == 0 and 64 * kw["passes"] <= pitch, (nt, pitch)
        op = PG.gemm_op(kw, T, "down", ops)
    else:  # (packed C objects of two slots, ``geometry``'s slots; one slot where they do not fit L1: PARO Gemma's proj,
        # 2 x 80 columns)
        try:
            op = PG.gemm_qd_op({**kw, "c_pack": True}, mac_rows=mac_rows, m=m, ops=ops)
        except L1Error:
            if c_u8:  # (packed C objects only: the caller's m and tiles)
                raise
            one = {"c_pack": True, "slots": 1} if planar(b.fmt, R, region.kc) else {}
            op = PG.gemm_qd_op({**kw, **one}, mac_rows=mac_rows, m=m, ops=ops)
    return PG.Gemm(op, region.offset - op.hdr_skip)

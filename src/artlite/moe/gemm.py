"""An MoE layer's prefill GEMMs on its decode image (``qwen35.image``'s "moe_in", "sdown" and the expert slabs; GemmQ /
GemmQd, ``prefill.gemm``), model-independent.

- ``router``: the router's rows (BFP16 hi / lo planes per expert, a gated shared expert's gate planes after them;
  Inkling's: an input width with a partial last K chunk, ``decode.image.Region.qt``) against x as [hi | lo] panels (``PrefillNormOperator(lo=True)``, a PARO layer's ``PrefillRotOperator(hilo=True)``:
  each weight k-tile against both planes', ``k_rep``), fp32 C, each expert's [hi, lo] row pair summed (``c_pairs``): per
  token and column c, row width ``router_pitch`` fp32, the column's E / 8 logits from c ``router_pitch`` on, then the
  shared gate's logit (``router_gate``; the rest: the zero rows of the gate's tile and the next region's tiles, never
  read), in as few passes as fit L1 (``router_tiles``: Qwen's 32 experts and gate a column in one pass of 10 tiles).
- ``shared_gate_up``: the shared expert's gate / up rows ("sgu", ``decode.image.gate_up_rows``) on the hi panels, its
  silu(gate) up as bfp16 panels of the shared width (passes of 64 rows, or a planar format's SiLU groups:
  ``gemm.geometry.gu_groups``).
- the shared expert's down ("sdown": row groups, ``decode.image.group_rows``) on those panels:
  ``prefill.row_group.row_group_gemm``, column c's outputs from c ``shared_pitch`` on.
"""

from ..formats import gu_tiles
from ..gemm.geometry import L1Error, gu_groups, planar
from ..operators.design import COLS
from ..prefill import gemm as PG
from ..prefill.row_group import row_group_tiles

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


def router(region: object, T: int, *, ops: dict | None = None, whole: bool = False, mc_param: str = CHUNK_PARAM,
           mc_unit: int = CHUNK_UNIT) -> PG.Gemm:
    """The router GEMM of T tokens (module docstring); C in bf16 units: per token COLS router_pitch fp32 values.
    ``whole``: the cores' token count a scratchpad parameter, ``mc_param`` in units of ``mc_unit`` tokens (one design
    for any T)."""
    b = region.block("router")
    assert not region.half and b.fmt == "BFP16" and (not gated(region) or region.block("sgate").fmt == "BFP16")
    (tiles, passes), pitch = router_tiles(region), 2 * router_pitch(region)  # (pitch: bf16 units)
    kw = {"fmt": "BFP16", "rows": b.R, "M": T, "K": region.K_in, "N": COLS * pitch, "tile_bytes": region.tile_bytes,
          "col_bytes": region.col_stride, "passes": passes, "tiles": tiles,
          "out_cols": [[pitch * c + tiles * b.R * p for p in range(passes)] for c in range(COLS)], "kc": region.kc,
          "kc_group": region.kc_group, "blocks": ((region.rt0["router"], passes),),
          "region_rt": min(region.n_rt, region.rt0["router"] + passes * tiles), "k_rep": 2, "c_pairs": True}
    if region.qt:  # (Inkling's: tail-last groups of row tiles, ``geometry.GemmSpec.qt``)
        kw.update(qt=PG.region_qt(region), region_rt=region.n_t)
    if whole:
        kw.update(mc_param=mc_param, mc_unit=mc_unit)
    op = PG.gemm_op(kw, T, "qkv", ops)
    assert op.geo.writes(0, pitch), (tiles, passes)
    return PG.Gemm(op, region.offset - op.hdr_skip)


def shared_gate_up(region: object, T: int, *, width: int, ops: dict | None = None, whole: bool = False) -> PG.Gemm:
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
    assert op.geo.writes(0, per), (b.fmt, b.R, w)
    return PG.Gemm(op, region.offset - op.hdr_skip)


def shared_pitch(image: object, layers: list[int]) -> int:
    """The shared down's output column pitch over the layers: the widest column of row-group tiles in whole passes
    (``prefill.row_group``), in whole 32 values (the combine's 64-byte loads of a column's block)."""
    out = 0
    for L in layers:
        r = image.region(L, "sdown")
        b, t = r.blocks[0], row_group_tiles(r)
        out = max(out, -(-b.tiles // t) * t * b.G * b.R)
    return -(-out // 32) * 32

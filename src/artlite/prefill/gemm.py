"""The prefill GEMMs of a model on its decode overlay's weight image (``decode.image.TileImage``: qwen35's
``QwenImage``, gemma4's ``GemmaImage``): every projection of a T-token chunk, read in place by GemmQ / GemmQd
(``gemm.gemm_q``, ``gemm.gemm_qd``; the image's tile convention is theirs: K chunks in groups of ``kc_group``, group G of row
tile j at (G n_rt + j) kc_group; a ``Region.half`` region's K of half a chunk short: its tail tiles' first halves, a
``Block.pt`` block's pairs of row tiles in pass pairs, ``pair_tails``).

``plan_phase`` turns an image region into its GEMMs (``Gemm``: the operator and the byte offset of its W argument in
the image) and the layout of their output (``Layout``):

- input projections (qwen35 gdn_in: qkv | z | alpha, beta; attn_in: q + gate | k half | v half; gemma4 qkv: q | the
  column's quarter of [K; V], gate; LFM3's in: B | C | x, qkv: q | k half | v half | gate): C rows of ``COLS`` column slices of ``pitch`` columns, block b of column c from
  c pitch + off[b] (its valid rows contiguous, the tile and pass padding after them): the attention (and GDN) cores
  of column c read their column's slice. A block of F32 rows as plane pairs (``Block.pairs``: Occamy's GDN alpha) runs
  as GemmQ with ``c_pairs`` (fp32 sums, two bf16 units each); the next block follows its values directly (the next block's
  GEMM runs after it and overwrites the pass's other outputs: qwen35's [alpha | beta] slot);
- output projections (``OUT``: into the residual stream): column c's rows (hidden / 8) at c d_pitch (``d_pitch``: one
  pitch for every layer, the residual add reads it);
- gate_up: act(gate) up as bfp16 panels (the down projection's A; ``act``: silu, or a GELU form: Gemma's gelu, Spark-X's
  gelu_erf), column c's outputs (ffn / 8) at their place, in rows of the down projection's K (the ffn padded to whole K
  chunks: MiniCPM-V's 3584 in rows of 4096, Spark-X 1.7B's 6656 in rows of 7168, the padding columns never written:
  zero).

A run of consecutive blocks of one tile format is one GEMM: Q4_K and BFP16 tile-major (64-row passes, GemmQ or GemmQd;
``short``: a tile-major block of at most 32 rows in passes of 32, half the weight bytes of a pass; ``panels``: a block of
8 plane pairs in one pass of its 16 rows, written as fp32 panels without padding),
planar tiles (Q5_K / Q6_K, Gemma's Q4_0 of 32 rows x 512 columns, ...: ``planar.choose_planar_plan``). Limits of a
GEMM's weight fill: a chained fill holds one shim BD per K chunk and block (16 per shim tile, with the A and C
transfers': ``MAX_CHAIN_BDS``), so runs take at most MAX_CHAIN_BDS / n_kc blocks and a projection of more K chunks (the
27B's down: 17; Gemma's down: 20 in two groups of 10) runs as GEMMs of K parts (whole chunk groups, or ``k_part``
chunks of a group; parts of one width one design, their A arguments shifted: ``Gemm.a_off``), each writing its own C
(``Gemm.part``: the residual add sums them). Parts also keep a long-K projection's A strip resident in the memtile
(``resident_k_part``). A GEMM runs at most 64 passes (the memtile resends a resident A strip once per pass, BDs iterate
at most 64 times: the 27B's gate_up in 68 passes hung the array): the 27B's gate_up runs as two GEMMs. A ``dual`` GEMM's
BDs iterate per pass pair: at most 64 pairs.

Every path dequantizes the weights into bfp16 panels (GemmQ: pairs of cores split each k-tile's dequant): a projection
is within ~1.35 2^-9 sqrt(K / 64) of the exact product (relative rms; ``tests/prefill/test_gemm.py``).
"""

from dataclasses import dataclass, replace

from ..decode.image import Block, Region, TileImage
from ..formats import FORMATS, gu_tiles, slot
from ..gemm.gemm_q import GemmQOperator
from ..gemm.gemm_qd import GemmQdOperator
from ..gemm.geometry import M_MAX, GemmSpec, gu_groups, planar
from ..gemm.pacing import PACE_ROLES, pace_class
from ..operators.design import COLS, MAX_BD_ITER, MAX_CHAIN_BDS
from ..operators.util import arg_bytes
from .gate_up import GateUpActOperator
from .planar import PlanarPlan, choose_planar_plan, gemm_mac_rows, planar_gemm

LINES = True  # packed C drains in whole 64-byte lines (GemmQOperator lines=; artlite-probe --diagnose measures both)
ROWS = 64  # rows of a tile-major pass (gemm_q: 4 tiles of 16 rows, 8 BFP16 tiles of 8)
OUT = {"gdn_out", "attn_out", "down", "o", "proj", "eh", "fc", "out"}  # projections into the residual stream (eh: an MTP
# drafter's, fc: a DFlash2 drafter's, out: LFM3's conv layers')
WHICH = {"gdn_in": "qkv", "attn_in": "qkv", "gdn_out": "o", "attn_out": "o", "gate_up": "gu", "down": "down",
         "qkv": "qkv", "o": "o", "gate": "qkv", "proj": "o", "eh": "o", "fc": "o", "ikv": "qkv", "in": "qkv", "out": "o",
         "ple": "qkv", "ekv": "qkv", "attn_iq": "qkv", "q": "qkv", "k": "qkv", "v": "qkv", "gin_q": "qkv", "gin_z": "qkv", "attn_q": "qkv", "attn_k": "qkv",
         "attn_v": "qkv", "up": "qkv", "pgate": "qkv",
         **{f"d{s}{h}": "qkv" for s in ("q", "k", "v", "ffn") for h in "ab"}}  # (Inkling's controllers' downs)
assert set(WHICH.values()) == set(PACE_ROLES), "a GEMM's role is a pace class's (gemm.pacing)"


@dataclass(frozen=True)
class Layout:
    """C rows of an input projection: column c's slice at c pitch, block b's rows from off[b] on."""

    pitch: int
    off: dict[str, int]

    @property
    def N(self) -> int:
        return COLS * self.pitch

    @property
    def key(self) -> tuple:
        """The layout as a dictionary key (the operators built over it are shared by equal layouts)."""
        return self.pitch, tuple(sorted(self.off.items()))


@dataclass
class Gemm:
    op: GemmQOperator
    w_off: int  # the W argument: image bytes w_off .. w_off + op.w_bytes
    part: int = 0  # K part (output projections split over K: each into its own C)
    a_off: int = 0  # the A argument from this bf16 element of the panels on (K parts of one design: the part's columns)
    c: str = ""  # its C buffer when not the phase's (a split gate / up block's parts: "GU")
    a: str = ""  # its A buffer when not the phase's (a PARO checkpoint's projections: their rotated inputs)
    c_off: int = 0  # its C argument from this bf16 element of the buffer on (a PARO checkpoint's up: its panels' half)


@dataclass
class PhasePlan:
    gemms: list[Gemm]
    layout: Layout | None  # (input projections)
    parts: int = 1
    act: GateUpActOperator | None = None  # (a split gate / up block) GU -> the phase's output, after the GEMMs


def pair_tails(name: str, fmt: str, R: int) -> bool:
    """Whether ``plan_phase`` reads a ``decode.image.Block.pt`` block (row tiles in pairs sharing their tail tile) of
    this tile format in a region ``name``: gate / up's of 16-row tile-major tiles (GemmQ: pass pairs, a pair's even and
    odd row tiles the two parts of a C object, ``geometry.GemmSpec.ptail``; a PARO checkpoint's gate and up regions). The
    other regions of half a chunk short read their tiles unpaired (the tail tile's first half only)."""
    return name in ("gate_up", "gate", "up") and fmt in ("Q4_K", "Q4_0", "P4_128") and R == 16


def input_k(image: TileImage, names: tuple[str, ...]) -> int:
    """The input K (``Region.K_in``) of every layer's regions ``names``: the row of their GEMMs' A panels, which the
    norms (or the gate / up epilogue) write for all of them (a hidden size half a chunk short: the half regions' K, or
    every one padded to whole chunks)."""
    ks = {r.K_in for r in image.regions if r.name in names}
    assert len(ks) == 1, f"{names}: inputs of one K, not {sorted(ks)}"
    return ks.pop()


def gemm_op(kw: dict[str, object], T: int, which: str, ops: dict[tuple, GemmQOperator] | None = None, *,
            res_margin: float = 1.0) -> GemmQOperator:
    """GemmQ or GemmQd of the operator keywords ``kw`` by the tokens and format (``planar.gemm_mac_rows``), paced as its
    role and tile kind (``pacing.pace_class``; ``res_margin``: ``planar.planar_gemm``'s); with ``ops``, one object per
    distinct GEMM (``GemmSpec``: the layers of a fused prefill share them: one design each in the ELF)."""
    key = (GemmSpec(**kw), T, which)
    if ops is not None and key in ops:
        return ops[key]
    is_planar = planar(kw["fmt"], kw["rows"], kw["kc"])
    kw = {**kw, "pace": pace_class(which, is_planar)}
    assert kw["passes"] // (2 if kw.get("dual") else 1) <= MAX_BD_ITER, kw["passes"]  # (dual: per pass pair)
    mac_rows = gemm_mac_rows(T, which, kw["fmt"], is_planar)
    if kw.get("a_split") and not mac_rows and FORMATS[kw["fmt"]].dequant:  # (GemmQ's dequantizing pairs: the A split's
        # strips to 4 core rows and the split weights leave the memtile's 6 output channels one short: GemmQd)
        mac_rows = 1 if T <= 64 else 2 if T <= 128 else 3
    if kw.get("w_res") and not (is_planar and mac_rows == 3 and T >= 256):  # (``planar_gemm``'s option only)
        kw = {**kw, "w_res": False}
    if is_planar and mac_rows == 3 and T >= 256:
        op = planar_gemm(kw, T, res_margin=res_margin)
    else:
        op = GemmQdOperator(mac_rows=mac_rows, periodic=True, **kw) if mac_rows else \
            GemmQOperator(nrows=2 if T <= 64 else 4, periodic=True, **kw)
    if ops is not None:
        ops[key] = op
    return op


def gemm_qd_op(kw: dict[str, object], *, mac_rows: int, m: int, ops: dict[tuple, GemmQOperator] | None = None,
               pingpong: bool | None = None) -> GemmQdOperator:
    """The GemmQd of the operator keywords ``kw`` on ``mac_rows`` MAC rows of ``m`` tokens (one object per distinct GEMM,
    as ``gemm_op``); ``pingpong``: GemmQdOperator's."""
    key = (GemmSpec(**kw), mac_rows, m, pingpong)
    if ops is not None and key in ops:
        return ops[key]
    op = GemmQdOperator(mac_rows=mac_rows, m=m, periodic=True, **kw,
                        **({} if pingpong is None else {"pingpong": pingpong}))
    if ops is not None:
        ops[key] = op
    return op


def _tp(b: Block) -> int:
    """Tiles of a tile-major pass (``ROWS`` rows) of a block's tiles."""
    assert ROWS % b.R == 0, f"tile-major {b.fmt} tiles of {b.R} rows"
    return ROWS // b.R


def _runs(region: Region) -> list[list[int]]:
    """Runs of consecutive blocks of one tile format (indices), at most MAX_CHAIN_BDS / n_kc blocks each."""
    runs: list[list[int]] = []
    per = max(1, MAX_CHAIN_BDS // region.n_kc)
    for i, b in enumerate(region.blocks):
        if runs and region.blocks[runs[-1][0]].fmt == b.fmt and len(runs[-1]) < per:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _group_runs(region: Region) -> list[tuple[list[int], int]]:
    """``_runs`` with the ``Region.qt`` groups a pass of each run holds (``plan_phase``'s ``two_groups``). Two
    (``geometry.Geometry.qt_groups``) where the input's tiles take it: planar tiles of super-block units, a tail of one
    super-block, full K chunks a chained fill holds at a BD per unit. Consecutive blocks of whole pairs of groups are then
    one run (their passes one uniform block: one BD chain), a block of one group and part of a second a run of its own;
    a run with any other block stays at one group a pass."""
    out: list[tuple[list[int], int]] = []
    qg, nsb = region.qg, region.kc // 256
    for run in _runs(region):
        b = region.blocks[run[0]]
        t = 2 * qg
        if not (region.qt == 1 and planar(b.fmt, b.R, region.kc) and slot(b.fmt).unit_bytes(b.fmt, b.R, nsb)
                and slot(b.fmt).pass_tiles(b.fmt, b.R, t) and (region.n_kc - 1) * nsb + 1 <= MAX_CHAIN_BDS
                and all(region.blocks[i].tiles % t == 0 or qg < region.blocks[i].tiles < t for i in run)):
            out.append((run, 1))
            continue
        whole: list[int] = []
        for i in run:
            if region.blocks[i].tiles % t == 0:
                whole.append(i)
                continue
            out += [(whole, 2)] if whole else []
            out.append(([i], 2))
            whole = []
        out += [(whole, 2)] if whole else []
    return out


def _valid(region: Region, i: int) -> int:
    """Valid rows of block i in a column (a ``Block.cat`` block: G of its rows one row of the whole K)."""
    b = region.blocks[i]
    return int((b.rows[0] >= 0).sum()) // (b.G if b.cat else 1)


def _plan(region: Region, run: list[int], T: int, K: int, few: bool, groups: int = 1) -> object:
    b = region.blocks[run[0]]
    if region.qt:
        return _qt_plan(region, run, groups)
    return choose_planar_plan([_valid(region, i) for i in run], b.R, few_passes=few, T=T, fmt=b.fmt, K=K,
                              kc_group=region.kc_group, tile_bytes=region.tile_bytes, kc=region.kc)


def _qt_plan(region: Region, run: list[int], groups: int = 1) -> PlanarPlan:
    """The passes of a ``Region.qt`` region's planar run: ``groups`` groups of row tiles each (``Region.qg``: a group
    shares its tail tile), a block's partial last pass becomes a separate block (its tail tile is closer: the weight
    fills' group stride changes there, ``geometry.Geometry.qt``). Two groups (``_group_runs``): blocks of whole passes
    run as one, the output columns those of one group a pass."""
    b0 = region.blocks[run[0]]
    t, R = region.qg * groups, b0.R
    assert slot(b0.fmt).pass_tiles(b0.fmt, R, t), (b0.fmt, R, t)
    blocks, pitches, rt = [], [], 0
    for i in run:
        nt = region.blocks[i].tiles
        full, rem = divmod(nt, t)
        blocks += [(rt, full)] if full else []
        blocks += [(rt + full * t, 1)] if rem else []
        pitches.append(-(-nt // t) * t * R)
        rt += nt
    if groups > 1 and len(run) > 1:
        assert all(region.blocks[i].tiles % t == 0 for i in run), "two qt groups: one run of whole passes"
        blocks = [(0, rt // t)]
    return PlanarPlan(t, R, tuple(blocks), t * R, tuple(pitches), rt)


def region_qt(region: Region) -> tuple[tuple[int, int, int], ...]:
    """A ``Region.qt`` region's blocks for ``geometry.GemmSpec.qt``: (first row tile, first tile, row tiles) each."""
    return tuple((region.rt0[b.name], region.t0[b.name], b.tiles) for b in region.blocks) if region.qt else ()


def _extents(region: Region, run: list[int], T: int, K: int, few: bool) -> list[int]:
    """Output columns per column of each block of a run (whole passes; planar: to the end of the last whole-line
    window, ``PlanarPlan.line_pitches``)."""
    b = region.blocks[run[0]]
    if planar(b.fmt, b.R, region.kc):
        return list(_plan(region, run, T, K, few).line_pitches)
    return [ROWS * -(-region.blocks[i].tiles // _tp(region.blocks[i])) for i in run]


def d_pitch(image: TileImage, T: int) -> int:
    """The output projections' column pitch: the widest column block of any layer, in whole 64-byte lines (at a
    planar block's extent, e.g. 4 passes of 66 Q6_K rows, the other layers' 64-column passes would write parts of
    lines, which the memory merges into each line: on Strix Halo 28% slower than whole lines, ``artlite-probe``)."""
    p = 0
    for r in image.regions:
        if r.name in OUT:
            p = max(p, *_extents(r, [0], T, r.K_in, r.name == "down"))
    return -(-p // 32) * 32


def _in_layout(region: Region, T: int, pitch: int = 0) -> Layout:
    """An input projection's output layout: per column [block 0 | block 1 | ...], each from a 32-column boundary (after
    a block of plane pairs: right after its values, ``Block.pairs``), at a pitch of at least ``pitch``."""
    off: dict[str, int] = {}
    col = end = 0  # (end: of every block's pass outputs, a pair block's whole pass included)
    for run in _runs(region):
        for i, e in zip(run, _extents(region, run, T, region.K_in, False)):
            b = region.blocks[i]
            off[b.name] = col
            end = max(end, col + e)
            col = col + int((b.rows[0] >= 0).sum()) if b.pairs else -(-(col + e) // 32) * 32
    return Layout(max(-(-max(col, end) // 64) * 64, pitch), off)


def phase_pitch(image: TileImage, name: str, T: int) -> int:
    """The column pitch of a phase's output in every layer (``plan_phase``'s ``pitch``): an input projection's
    widest layout (its consumers read every layer's rows at one pitch), the output projections' ``d_pitch``."""
    if name in OUT:
        return d_pitch(image, T)
    return max(_in_layout(r, T).pitch for r in image.regions if r.name == name)


def _short(region: Region, run: list[int]) -> bool:
    """Whether a run's passes may be half as long (``plan_phase``'s ``short``): one tile-major block of at most
    ``ROWS`` / 2 rows."""
    b = region.blocks[run[0]]
    return len(run) == 1 and not planar(b.fmt, b.R, region.kc) and b.tiles * b.R <= ROWS // 2


def _kw(region: Region, run: list[int], T: int, K: int, N: int, out_cols: list[list[int]], *, few: bool,
        k_part: tuple[int, int] = (0, 0), plan_T: int = 0, pass_tiles: int = 0, groups: int = 1) -> dict[str, object]:
    """GemmQ arguments of a run of blocks (its passes, the row tiles they read) over K chunks k_part = (first,
    count) (default: all); planar passes as planned for plan_T tokens (default T), tile-major ones of ``pass_tiles``
    tiles (default ``_tp``)."""
    b0 = region.blocks[run[0]]
    rt0 = region.rt0[b0.name]
    kw: dict[str, object] = {"fmt": b0.fmt, "rows": b0.R, "M": T, "K": K, "N": N, "tile_bytes": region.tile_bytes,
                             "col_bytes": region.col_stride, "passes": len(out_cols[0]), "out_cols": out_cols,
                             "kc": region.kc, "kc_group": region.kc_group}
    if planar(b0.fmt, b0.R, region.kc):
        plan = _plan(region, run, plan_T or T, region.K_in, few, groups)
        blocks = tuple((rt0 + r, n) for r, n in plan.blocks)
        kw.update(tiles=plan.tiles, c_pack=True, blocks=blocks, lines=LINES)
        rt_end = max(r + plan.tiles * n for r, n in blocks)
    else:
        tp = pass_tiles or _tp(b0)
        if pass_tiles:
            kw["tiles"] = tp
        blocks = tuple((region.rt0[region.blocks[i].name], -(-region.blocks[i].tiles // tp)) for i in run)
        # (a qt region's tile-major passes: one group's row tiles each, the pass's other tiles padding)
        assert not region.qt or all(region.blocks[i].tiles <= region.qg for i in run), "qt: tile-major blocks of a group"
        kw.update(blocks=blocks)
        rt_end = max(r + tp * n for r, n in blocks)
    # (the chunk group stride; a run that reads past the region: its last column's extra tiles counted)
    kw["region_rt"] = min(region.n_rt, rt_end)
    if region.qt:  # (the column's tiles: the tail groups' layout, ``geometry.Geometry.qt``)
        kw.update(qt=region_qt(region), region_rt=region.n_t)
    if k_part[1]:
        kw["a_cols"] = (k_part[0] * region.kc, region.K_in)
    return kw


def resident_k_part(image: TileImage, region: Region, T: int, *, pitch: int, k_part: int = 0) -> int:
    """K chunks per part (``plan_phase``'s ``k_part``) for an output projection whose A strips do not stay in the
    memtile as planned with ``k_part``: the fewest parts (of whole chunk groups, or within a group) whose strips do, if
    they cost less by ``_part_seconds`` (else ``k_part``)."""
    if region.name not in OUT:
        return k_part
    base = plan_phase(image, region, T, pitch=pitch, k_part=k_part)
    if all(g.op.flow.a_res for g in base.gemms):
        return k_part
    g, nk = region.kc_group, region.n_kc
    sizes = [n for n in range(min(nk - 1, MAX_CHAIN_BDS), 0, -1) if n % g == 0] + \
        [d for d in range(g - 1, 0, -1) if g % d == 0]
    best, cost = k_part, _part_seconds(base)
    for n in sorted(sizes, key=lambda n: (-(-nk // n), -n)):  # (the fewest parts first)
        plan = plan_phase(image, region, T, pitch=pitch, k_part=n)
        if all(p.op.flow.a_res for p in plan.gemms):
            if (c := _part_seconds(plan)) < cost:
                best, cost = n, c
            break
    return best


def plan_down_parts(image: TileImage, region: Region, T: int, *, down_chunks: int, act: str, pitch: int = 0,
                    ops: dict[tuple, GemmQOperator] | None = None) -> PhasePlan:
    """``plan_phase`` of a prefill whose down projection runs in K parts of ``down_chunks`` chunks (each part's A strip
    in the memtile, its C tile summing fewer k-tiles) and whose gate / up has the ``act`` epilogue."""
    return plan_phase(image, region, T, pitch=pitch, ops=ops, act=act, k_part=down_chunks if region.name == "down" else 0)


def _part_seconds(plan: PhasePlan) -> float:
    """What an output projection's K split costs per call (the rest is the same): its A reads (a strip refetched per
    pass when not resident), each part's C written and read by the residual add, at the DDR read rate (~56 GB/s), and
    ~50 us per part (fitted: the 27B's down in 2 -> 6 Q6_K parts at T = 256)."""
    a = sum(g.op.M * g.op.K * 9 / 8 * (1 if g.op.flow.a_res else g.op.passes) for g in plan.gemms)
    c = 2 * plan.parts * max(arg_bytes(g.op, 2) for g in plan.gemms)
    return (a + c) / 56e9 + 50e-6 * plan.parts


def split_width(b: Block) -> int:
    """(a split gate / up block) Columns of a part's slot in GU: the wider part's pass outputs, whole 32-column lines."""
    return -(-max(b.na * b.R, b.nb * b.R2) // 32) * 32


def gu_columns(image: TileImage, region: Region) -> int:
    """(a split gate / up block) GU's columns (``gate_up.GateUpActOperator.N``)."""
    return COLS * image.cfg.intermediate_size // COLS // 64 * 2 * split_width(region.blocks[0])


def _split_gate_up(image: TileImage, region: Region, T: int, ops: dict[tuple, GemmQOperator] | None,
                   act: str) -> PhasePlan:
    """A split gate / up block (``decode.image.Block.fmt2``): a GEMM per part (passes of its tiles, a group apart: the pass
    step) of plain bf16 rows into GU ([column][group][gate W | up W], ``gate_up``), then the activation into the phase's
    output (HP: the down's panels)."""
    (b,) = region.blocks
    groups, W = image.cfg.intermediate_size // COLS // 64, split_width(b)
    P, KC = groups * 2 * W, region.kc
    assert not b.pt, "a split block's row tiles unpaired"
    gemms = []
    for part, (fmt, R, tiles, rt0) in enumerate(((b.fmt, b.R, b.na, 0), (b.fmt2, b.R2, b.nb, b.na))):
        kw = {"fmt": fmt, "rows": R, "M": T, "K": region.K_in, "N": COLS * P, "tile_bytes": region.tile_bytes,
              "col_bytes": region.col_stride, "passes": groups,
              "out_cols": [[P * c + 2 * W * j + W * part for j in range(groups)] for c in range(COLS)], "kc": KC,
              "kc_group": region.kc_group, "blocks": ((rt0, groups),), "pass_step": b.na + b.nb, "region_rt": region.n_rt}
        if planar(fmt, R, KC):
            assert slot(fmt).pass_tiles(fmt, R, tiles), (fmt, R, tiles)
            kw.update(tiles=tiles, c_pack=True)
        else:
            assert tiles * R == ROWS, (fmt, R, tiles)  # (a tile-major pass: one part of 64 rows)
        op = gemm_op(kw, T, "gu", ops)
        gemms.append(Gemm(op, region.offset - op.hdr_skip, c="GU"))
    # (one object per distinct activation, as the GEMMs)
    key = ("act", T, groups, W, image.region(region.layer, "down").K_in, act)
    if ops is None or key not in ops:
        act_op = GateUpActOperator(T=T, groups=groups, W=W, K=key[-2], act=act)
        if ops is not None:
            ops[key] = act_op
    return PhasePlan(gemms, None, act=ops[key] if ops is not None else act_op)


def joined_layout(regions: list[Region], T: int, pitch: int = 0) -> Layout:
    """The output layout of input projections that write one buffer (a PARO checkpoint's q, k, v; gdn_in's gin_q and
    gin_z: their inputs differ), per column the regions' blocks one after the other as ``_in_layout``'s blocks of one
    region."""
    off: dict[str, int] = {}
    col = end = 0
    for r in regions:
        for run in _runs(r):
            for i, e in zip(run, _extents(r, run, T, r.K_in, False)):
                b = r.blocks[i]
                off[b.name] = col
                end = max(end, col + e)
                col = col + int((b.rows[0] >= 0).sum()) if b.pairs else -(-(col + e) // 32) * 32
    return Layout(max(-(-max(col, end) // 64) * 64, pitch), off)


def plan_gate_up_pair(image: TileImage, gate: Region, up: Region, T: int, ops: dict[tuple, GemmQOperator] | None,
                      a_width: int = 0, *, act: str = "", dual_T: int = 0) -> PhasePlan:
    """Gate and up as separate regions (a PARO checkpoint's: their inputs differ, the GEMMs read their A arguments
    from the caller's slices, panels ``a_width`` columns wide: ``plan_phase``'s): one GEMM design for both (a pass of
    tile-major 16-row tiles: 64 outputs), its C as bf16
    panels into GU, [T / 8][ffn / 8][gate 64 | up 64] (``c_panels``; up's C argument 64 elements in), which down's
    rotation reads (``prefill.rotate``'s ``gu``: the activation on the way). Blocks of row tile pairs (``Block.pt``: a K
    half a chunk short, a PARO Gemma's): per region two GEMMs, the pairs' even row tiles and their odd ones
    (``GemmSpec.ptail_part``: a pass 4 pairs, its row tiles 32 outputs apart), C as bf16 panels of 64 into GU of [T / 8]
    [gate ffn / 8 | up ffn / 8][64] (``split``: ``prefill.rotate``'s ``gu_split``). With ``act``: one GEMM of both
    (per parity of row tile pairs), ``GemmSpec.dual``: a pass pair, gate's tiles on the first half of A (the copies
    [gate | up] side by side), then up's on the second, its epilogue forming h = act(gate) up, bf16 panels [T / 8]
    [ffn / 8][64] into GU (down's rotation reads them as bf16 blocks), where its A strip of 2 K columns stays in the
    memtile, at ``dual_T`` tokens too (a prefill's largest sub-chunk: its sizes' GEMMs of one kind, down's rotation one;
    the strip grows with the tokens: K 4096's stays at 128 tokens, not at 256) (else the plan without ``act``:
    ``Gemm.op.dual`` tells them apart)."""
    (bg,), (bu,) = gate.blocks, up.blocks
    groups, KC = image.cfg.intermediate_size // COLS // 64, gate.kc
    if bg.pt or bu.pt:
        return _gate_up_pairs(image, gate, up, T, ops, a_width, act)
    gemms = []
    if act:
        assert (bg.fmt, bg.R, bg.tiles) == (bu.fmt, bu.R, bu.tiles) and _tp(bg) * bg.R == ROWS, (bg, bu)
        rs = gate.kc_group  # (a row tile's tiles: its chunks together)
        assert gate.col_stride == up.col_stride and gate.n_rt == up.n_rt and rs == gate.n_kc
        assert (up.offset - gate.offset) % (gate.tile_bytes * rs) == 0, (up.offset, gate.offset)
        kw = {"fmt": bg.fmt, "rows": bg.R, "M": T, "K": gate.K_in, "N": COLS * groups * 64, "tile_bytes": gate.tile_bytes,
              "col_bytes": gate.col_stride, "passes": 2 * groups,
              "out_cols": [[64 * (groups * c + j) for j in range(groups) for _ in range(2)] for c in range(COLS)],
              "kc": KC, "kc_group": rs, "blocks": ((0, 2 * groups),), "region_rt": gate.n_rt, "c_panels": 64,
              "dual": (up.offset - gate.offset) // (gate.tile_bytes * rs), "act": act,
              **({"a_cols": (0, a_width)} if a_width else {})}
        Tr = max(T, dual_T)
        if gemm_op({**kw, "M": Tr}, Tr, "gu").flow.a_res:  # (else A refetched per pass: the separate GEMMs)
            op = gemm_op(kw, T, "gu", ops)
            assert type(op) is GemmQOperator, "the dual epilogue: GemmQ"
            return PhasePlan([Gemm(op, gate.offset - op.hdr_skip, c="GU")], None)
    for part, (r, b) in enumerate(((gate, bg), (up, bu))):
        assert not planar(b.fmt, b.R, KC) and _tp(b) * b.R == ROWS and not b.pt, (b.fmt, b.R)
        kw = {"fmt": b.fmt, "rows": b.R, "M": T, "K": r.K_in, "N": COLS * groups * 64, "tile_bytes": r.tile_bytes,
              "col_bytes": r.col_stride, "passes": groups,
              "out_cols": [[64 * (groups * c + j) for j in range(groups)] for c in range(COLS)], "kc": KC,
              "kc_group": r.kc_group, "blocks": ((0, groups),), "region_rt": r.n_rt, "c_panels": 128,
              **({"a_cols": (0, a_width)} if a_width else {})}
        op = gemm_op(kw, T, "gu", ops)
        assert type(op) is GemmQOperator, "bf16 C panels: GemmQ"
        gemms.append(Gemm(op, r.offset - op.hdr_skip, c="GU", c_off=64 * part))
    return PhasePlan(gemms, None)


def _gate_up_pairs(image: TileImage, gate: Region, up: Region, T: int, ops: dict[tuple, GemmQOperator] | None,
                   a_width: int, act: str) -> PhasePlan:
    """``plan_gate_up_pair`` of blocks of row tile pairs: per region its pairs' even and odd row tiles (``act``: per
    parity a dual GEMM of both regions)."""
    ffn, KC = image.cfg.intermediate_size // COLS, gate.kc
    gemms = []
    if act:
        (b,), (bu,) = gate.blocks, up.blocks
        tp = _tp(b)
        assert b.pt and bu.pt and b.R == 16 and tp == ROWS // 16 and (b.fmt, b.tiles) == (bu.fmt, bu.tiles), (b, bu)
        assert gate.col_stride == up.col_stride and gate.n_t == up.n_t and (up.offset - gate.offset) % gate.tile_bytes == 0
        dual = (up.offset - gate.offset) // gate.tile_bytes
        pairs = b.tiles // 2 // tp  # (a pass pair: tp row tile pairs' tiles of one parity, gate's then up's)
        for e in range(2):
            kw = {"fmt": b.fmt, "rows": b.R, "M": T, "K": gate.K_in, "N": COLS * ffn, "tile_bytes": gate.tile_bytes,
                  "col_bytes": gate.col_stride, "passes": 2 * pairs,
                  "out_cols": [[ffn * c + 2 * tp * b.R * q + b.R * e for q in range(pairs) for _ in range(2)]
                               for c in range(COLS)], "kc": KC, "kc_group": gate.kc_group,
                  "blocks": ((gate.t0[b.name], 2 * pairs),), "region_rt": gate.n_t, "ptail_part": e, "c_panels": 64,
                  "dual": dual, "act": act, **({"a_cols": (0, a_width)} if a_width else {})}
            op = gemm_op(kw, T, "gu", ops)
            assert type(op) is GemmQOperator, "the dual epilogue: GemmQ"
            gemms.append(Gemm(op, gate.offset - op.hdr_skip, c="GU"))
        return PhasePlan(gemms, None)
    for half, r in enumerate((gate, up)):
        (b,) = r.blocks
        assert b.pt and b.R == 16 and _tp(b) == ROWS // 16 and b.tiles % (2 * _tp(b)) == 0, (b.fmt, b.R, b.tiles)
        tp = _tp(b)
        passes = b.tiles // 2 // tp  # (a pass: tp pairs' row tiles of one parity)
        for e in range(2):
            kw = {"fmt": b.fmt, "rows": b.R, "M": T, "K": r.K_in, "N": 2 * COLS * ffn, "tile_bytes": r.tile_bytes,
                  "col_bytes": r.col_stride, "passes": passes,
                  "out_cols": [[COLS * ffn * half + ffn * c + 2 * tp * b.R * q + b.R * e for q in range(passes)]
                               for c in range(COLS)], "kc": KC, "kc_group": r.kc_group,
                  "blocks": ((r.t0[b.name], passes),), "region_rt": r.n_t, "ptail_part": e, "c_panels": 64,
                  **({"a_cols": (0, a_width)} if a_width else {})}
            op = gemm_op(kw, T, "gu", ops)
            assert type(op) is GemmQOperator, "bf16 C panels: GemmQ"
            gemms.append(Gemm(op, r.offset - op.hdr_skip, c="GU"))
    return PhasePlan(gemms, None)


def gate_up_paired(gate: Region, up: Region) -> bool:
    """Whether ``plan_gate_up_pair`` takes a PARO checkpoint's gate and up: tile-major tiles of 16 rows (passes of 64
    outputs); else ``plan_gate_up_rows``."""
    (bg,), (bu,) = gate.blocks, up.blocks
    return all(not planar(b.fmt, b.R, gate.kc) and _tp(b) * b.R == ROWS for b in (bg, bu))


def plan_gate_up_rows(image: TileImage, gate: Region, up: Region, T: int, ops: dict[tuple, GemmQOperator] | None,
                      a_width: int = 0) -> PhasePlan:
    """Gate and up of a PARO checkpoint whose tiles ``plan_gate_up_pair`` does not take (P5_128's of 13 rows: passes
    that are not 64 outputs, their padding outputs past a column's): as input projections that write one buffer of rows
    (``joined_layout``: per column [gate | up], C "GJ"), which down's rotation reads (``prefill.rotate``'s ``rows``: the
    layout's pitch and up's offset)."""
    lay = joined_layout([gate, up], T)
    return PhasePlan([replace(g, c="GJ") for r in (gate, up)
                      for g in plan_phase(image, r, T, ops=ops, layout=lay, a_width=a_width).gemms], lay)


def plan_phase(image: TileImage, region: Region, T: int, *, pitch: int = 0, ops: dict[tuple, GemmQOperator] | None = None,
               act: str = "silu", k_part: int = 0, layout_T: int = 0, layout: Layout | None = None,
               a_width: int = 0, w_res: bool = False, mc_param: str = "", mc_unit: int = 0,
               res_margin: float = 1.0, short: bool = False, two_groups: bool = False,
               panels: bool = False) -> PhasePlan:
    """The GEMMs of a region for T tokens (``pitch``: the output column pitch, ``phase_pitch``; required for the output
    projections; for an input projection, at least its own output width). ``ops``: the GEMM objects of earlier plans,
    reused for identical GEMMs (and extended). ``act``: gate_up's activation (silu, gelu, gelu_erf). ``k_part``: an output
    projection in K parts of that many chunks (dividing a chunk group: each part's A strip may stay in the memtile, and
    each accumulates fewer k-tiles in its bf16 C tile; the parts' sum in the residual add). ``layout_T``: a projection's
    layout (its planar passes) as planned for that many tokens (the layout of buffers that outlive a chunk, e.g.
    qwen35's conv states in G's rows, or one item over a chunk of several sub-chunks in theirs; default T);
    ``layout``: an input projection's (``joined_layout``);
    ``a_width``: an input projection's A as K columns of panels that wide (a PARO checkpoint's rotated copies side by
    side: the caller's slice starts at its copy); an output projection's in ``k_part`` parts: each part's A as panels of
    its own (``a_width`` its K: a Qwen4 drafter's eh_proj, whose halves read different panels). ``short`` (an input
    projection): passes of half as many rows for a tile-major block that fits them (``_short``: half the weights a
    pass), of 2 ``M_MAX`` tokens a core where T is a multiple of 4 such core rows (the weights stream once per token
    chunk). ``two_groups`` (an input projection): a ``Region.qt`` input's passes of two groups of row tiles where they
    fit (``_group_runs``; the same layout, a column block of one group and part of a second a GEMM of its own).
    ``panels`` (an input projection of one block of 8 plane pairs a column: Inkling's controllers' downs): one pass of
    the block's 16 rows (a quarter of ``ROWS``'s weights; the tokens a core as ``short``'s), C as fp32 panels
    [T / 8][column][token 8][8] (``GemmSpec.c_panels``; the layout's pitch: a column's 16 bf16 units): a column writes
    whole lines, 256 bytes of 8 tokens, and a reader of every column's reads 2 KB runs."""
    name, K, S, KC = region.name, region.K_in, region.tile_bytes, region.kc
    which = WHICH[name]
    if name == "gate_up" and region.blocks[0].fmt2:
        return _split_gate_up(image, region, T, ops, act)
    if name == "gate_up":
        (b,) = region.blocks
        pl = planar(b.fmt, b.R, KC)
        # (a pass: a whole SiLU group, or 64 rows: 4 Q4_K tiles, 8 BFP16 tiles, half a group of 8 Q8_0 tiles)
        tp, width = (gu_tiles(b.R), 64) if gu_groups(b.fmt, b.R, KC) else (_tp(b), 32)
        passes = b.tiles // tp
        ffn = image.cfg.intermediate_size // COLS
        assert passes * width == ffn
        down_k = image.region(region.layer, "down").K_in  # (C's rows: down's A, ``input_k``)
        assert ffn * COLS <= down_k
        ng = -(-passes // 64)
        gemms = []
        # (a block of row tile pairs: pass pairs of tp pairs each, ``pair_tails``)
        assert not b.pt or (b.tiles % (2 * tp) == 0 and not pl and LINES), (b.tiles, tp)
        for i in range(ng):  # (GEMMs of consecutive passes; of pass pairs)
            p0, p1 = passes * i // ng // (1 + b.pt) * (1 + b.pt), passes * (i + 1) // ng // (1 + b.pt) * (1 + b.pt)
            oc = [[ffn * c + width * p for p in range(p0, p1)] for c in range(COLS)]
            kw = {"fmt": b.fmt, "rows": b.R, "M": T, "K": K, "N": down_k, "tile_bytes": S,
                  "col_bytes": region.col_stride, "passes": p1 - p0, "out_cols": oc, "kc": KC,
                  "kc_group": region.kc_group, "silu": True, "act": act, "c_bfp16": True,
                  "blocks": ((tp * p0, p1 - p0),), "lines": LINES}
            if b.pt:  # (the block's first tile, then a pair's 2 n_kc - 1 tiles per pass tile; region_rt: the column's)
                kw.update(blocks=((region.t0[b.name] + region.pair * tp * p0 // 2, p1 - p0),), ptail=True,
                          region_rt=region.n_t)
            if pl:
                kw["tiles"] = tp
            op = gemm_op(kw, T, which, ops)
            assert op.geo.writes(width * p0, width * (p1 - p0)), (b.fmt, b.R, width)
            gemms.append(Gemm(op, region.offset - op.hdr_skip))
        return PhasePlan(gemms, None)
    if name in OUT:
        assert len(region.blocks) == 1 and pitch
        TL = layout_T or T  # (the passes' plan)
        ext = _extents(region, [0], TL, K, name == "down")[0]
        assert ext <= pitch
        b = region.blocks[0]
        if planar(b.fmt, b.R, KC):
            oc = _plan(region, [0], TL, K, name == "down").out_cols([0], [pitch])
        else:
            oc = [[pitch * c + 64 * p for p in range(ext // 64)] for c in range(COLS)]
        nk, g = region.n_kc, region.kc_group
        if k_part and k_part < nk and g % k_part == 0:  # (parts of k_part chunks of the chunk groups: one design)
            assert k_part <= MAX_CHAIN_BDS, k_part
            parts = nk // k_part
            gemms = []
            for i in range(parts):
                k0 = i * k_part
                kw = _kw(region, [0], T, k_part * KC, COLS * pitch, oc, few=name == "down",
                         k_part=(0, 0 if a_width else k_part), plan_T=TL)
                assert a_width in (0, k_part * KC), (a_width, k_part * KC)
                kw.update(kc_group=k_part, rt_stride=g)
                op = gemm_op(kw, T, which, ops)
                assert op.geo.writes(0, _valid(region, 0)), (b.fmt, b.R)
                gemms.append(Gemm(op, region.offset + ((k0 // g) * region.n_rt * g + k0 % g) * S - op.hdr_skip,
                                  part=i, a_off=k0 * KC // 8 * 36))
            return PhasePlan(gemms, None, parts)
        if nk <= (k_part or MAX_CHAIN_BDS):
            kw = _kw(region, [0], T, K, COLS * pitch, oc, few=name == "down", plan_T=TL)
            if mc_param:
                kw.update(mc_param=mc_param, mc_unit=mc_unit)
            op = gemm_op({**kw, "w_res": True} if w_res else kw, T, which, ops, res_margin=res_margin)
            assert op.geo.writes(0, _valid(region, 0)), (b.fmt, b.R)
            return PhasePlan([Gemm(op, region.offset - op.hdr_skip)], None)
        # K parts of whole chunk groups (chunks outer: any split), at most k_part chunks each (else what a chained fill
        # holds); parts of one width are one design, their A arguments shifted by the part's columns (one ConfigureOp
        # for them in a fused program)
        assert g <= MAX_CHAIN_BDS, f"a K chunk group of {g} chunks: more than a chained fill holds"
        assert not k_part or k_part % g == 0, (k_part, g)
        groups = nk // g
        parts = -(-groups // (min(k_part or MAX_CHAIN_BDS, MAX_CHAIN_BDS) // g))
        bounds = [g * (groups * i // parts) for i in range(parts + 1)]
        gemms = []
        for i in range(parts):
            k0, k1 = bounds[i], bounds[i + 1]
            kw = _kw(region, [0], T, (k1 - k0) * KC, COLS * pitch, oc, few=name == "down", k_part=(0, k1 - k0),
                     plan_T=TL)
            op = gemm_op(kw, T, which, ops)
            assert op.geo.writes(0, _valid(region, 0)), (b.fmt, b.R)
            gemms.append(Gemm(op, region.offset + k0 * region.n_rt * S - op.hdr_skip, part=i, a_off=k0 * KC // 8 * 36))
        return PhasePlan(gemms, None, parts)
    TL = layout_T or T
    if panels:
        (b,) = region.blocks
        assert b.pairs and b.tiles * b.R == _valid(region, 0) == 16, "panels: 8 plane pairs a column"
    lay = layout or (Layout(16, {b.name: 0}) if panels else _in_layout(region, TL, pitch))
    off = lay.off
    gemms = []
    for run, groups in _group_runs(region) if two_groups else [(r, 1) for r in _runs(region)]:
        b0 = region.blocks[run[0]]
        col0s = [off[region.blocks[i].name] for i in run]
        if planar(b0.fmt, b0.R, KC):
            oc = _plan(region, run, TL, K, False, groups).out_cols(col0s, [lay.pitch] * len(run))
        else:
            oc = [[lay.pitch * c + o + 64 * p for i, o in zip(run, col0s)
                   for p in range(-(-region.blocks[i].tiles // _tp(region.blocks[i])))] for c in range(COLS)]
        tp = b0.tiles if panels else _tp(b0) // 2 if short and _short(region, run) else 0
        kw = _kw(region, run, T, K, lay.N, oc, few=False, plan_T=TL, pass_tiles=tp, groups=groups)
        if tp and T % (8 * M_MAX) == 0:
            kw["m"] = 2 * M_MAX
        if panels:
            kw["c_panels"] = 128
        if mc_param:
            kw.update(mc_param=mc_param, mc_unit=mc_unit)
        if a_width:
            kw["a_cols"] = (0, a_width)
        if w_res and planar(b0.fmt, b0.R, KC) and not b0.pairs:  # (GemmQd's)
            kw["w_res"] = True
        if b0.pairs:
            assert len(run) == 1 and b0.fmt == "BFP16", "plane pairs: one BFP16 block"
            kw["c_pairs"] = True
        op = gemm_op(kw, T, which, ops)
        assert all(op.geo.writes(o, _valid(region, i)) for i, o in zip(run, col0s, strict=True)), (b0.fmt, b0.R, col0s)
        gemms.append(Gemm(op, region.offset - op.hdr_skip))
    return PhasePlan(gemms, lay)

"""GemmQ with one dequantizing core per column: C = A @ W^T on the decode overlay's GGUF tiles.

GemmQOperator (gemm_q.py) dequantizes each k-tile of weights on the cores of a column: the four
cores hold different tokens but the same weights, so the dequant (and the Q4_K header expansion)
runs twice per weight (its pairs of cores split each k-tile). Here core row 2 of each column dequantizes the
column's weights once, into
bfp16ebs8 panels in the MAC's pop order, and broadcasts them (one k-tile object of n x 64
weights per k-tile) to the column's MAC cores, rows 3 .. 2 + ``mac_rows`` (``mac_rows`` x m
tokens per weight pass). A MAC core runs only the bfp16 MAC loop (II 32: one MMUL per cycle) and
the gate/up SiLU epilogue. Data movement otherwise as GemmQ (``dataflow``, ``b_taps``, ``a_tap``,
``c_taps``): the weights reach the dequantizing core instead of all cores, A per MAC row through
memtile 2 row, C joined from the MAC cores.

Planar tiles (``geometry.planar``: Q5_K, Q6_K, Q2_K, Q3_K, Q4_0 / Q4_1 of other than 16 rows or of 512 columns; with
``gather`` Q4_0's 16-row ones too: Inkling's experts) of R rows: the memtile gathers a k-tile's words of the pass's
``tiles`` x R rows from the tiles' 32-byte planes (``TileFormat.planes``, plane- or row-major slices) into
[plane][row][word 2] (word-major Q2_K / Q3_K tiles: [word][row]), its rows zero-padded to the MMUL's n; the
header units (slice-sized, from ``hdr_skip`` bytes before the tile when the header is shorter) go through the
same gather: the dequantizing core collects their four k-tile slots (``_hcp``) and expands a super-block's
scales before its k-tiles (``_hdr_sb``; Q6_K: d once per K chunk, ``_hdr_d``). A column's projection runs in passes of whole tiles
(``prefill.planar.plan_planar``: blocks of passes, the last tile of a block ends in padding rows), ``c_pack``: the MAC cores
copy the pass's rows out of the MMUL tile in 16-byte items (``_pack``; the memtile drops the columns past the
pass's rows), or with ``lines`` behind the previous pass's last columns, so that each pass drains whole 64-byte lines
(``geometry.line_carry``). gate/up: a pass is one SiLU group (128 rows and its padding rows: dropped by the memtile's read
when every part of the tile maps row r to gathered row r, else skipped by the dequant) in two halves of 64 rows
(``halves``: two D objects per k-tile, a C tile of 64 columns each on the MAC cores, so that m = 96 fits L1: 3B
Q5_K at T = 256 one weight sweep instead of two, gate/up 1.88 -> 1.11 ms), or half a group when R divides 64
(``pingpong``).

gate/up blocks of two tile formats (``Geometry.up``): a pass is a window of 64 outputs, its gate rows in tiles of one format
and its up rows in tiles of the other, each a weight stream of its own (``weight_stream``) with its kernels and scratch on the
one dequantizing core. Of the two C tiles that ``halves`` accumulates, the gate rows' D objects then fill the first, the up
rows' the second, and one epilogue takes both, so no GEMM output waits in DDR for an activation of its own (27B shapes, Q4_K +
Q6_K at 1024 tokens: 14.3 ms; a GEMM per format, then the activation: 18.2)."""

import functools
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import replace

import numpy as np
from ml_dtypes import bfloat16

from ..array.model import Module
from ..formats import FORMATS, KT
from ..iron import Buffer, Kernel, ObjectFifo, ObjectFifoHandle, ScratchpadParameter, Worker
from ..iron.controlflow import range_
from ..iron.device import Tile
from ..iron.recorder import Val
from ..iron.types import array
from ..operators import kmath
from ..operators.design import COLS
from ..operators.kernel_source import kernel_prefix
from ..operators.l1_layout import REGION, align64
from . import design_parts as DP
from .dataflow import Dataflow
from .gemm_q import KERNEL_TEMPLATE, GemmQOperator
from .geometry import B_DEPTH, L1_BUDGET, Geometry, L1Plan, expose, pack_plan, planar
from .mac import MAC, render_mac
from .pacing import Input, PaceArgs, run_paced
from .weight_stream import STREAM_IDS, WeightStream, d_type, split_arguments

# the names of a pass's weight streams (``Geometry.weights``): the gate rows' and the up rows' of two formats
TAGS = ("", "u")
D_DEPTH = 2  # dequantized k-tile objects (producer and each consumer)
MAC_STACK = 0x400  # a MAC core's stack (its deepest call: the gate/up epilogue, ~320 B with the control code)
# Planar MAC cores' buffers by region (``GemmQdOperator._planar_layout``): A0 / A1 / D0 / D1 the A and D objects, T0 / T1
# the C tiles the MAC accumulates in (acc and the second half's or the pingpong's accb; the C objects when there is no
# acc), the stack before region 0's; the other buffers first-fit after them. A window streams A, D and a C tile while
# the DMA writes the next A and D: no two streams of a window in one region, and the DMA's writes into few of them.
PLANAR_PLANS: dict[str, tuple[tuple[str, ...], ...]] = {
    "crossed": (("A0", "D1"), ("A1", "D0"), ("T0",), ()),  # one C tile
    "separate": (("A0", "A1"), ("D0", "D1"), ("T0",), ()),
    "g4": (("A0", "A1"), ("T0", "D1"), ("T1",), ("D0",)),  # two (half 0: D0 into acc, half 1: D1 into accb)
    "g1": (("A0", "A1"), ("T0",), ("T1",), ("D0", "D1")),
    "g1s": (("A0", "A1"), ("T0", "T1"), ("T0h", "T1h"), ("D0", "D1")),  # two, each in halves (``csplit``)
}


def _regions(lo: int, size: int) -> set[int]:
    """The 16 KB regions that a buffer lies in."""
    return set(range(lo // REGION, (lo + size - 1) // REGION + 1))


@functools.lru_cache(maxsize=4096)
def place_around(buffers: tuple[tuple[str, int, int], ...],
                 taken: tuple[tuple[int, int], ...]) -> dict[str, list[int]] | None:
    """Addresses for the dequantizing core's ``buffers`` ((key, count, bytes)) around the ones already placed (``taken``:
    (address, bytes), the D objects), above the stack: first-fit in their order. With a gather table its two copies
    (``tab``, ``tabb``) go first, each at an end of a region's free part, in two regions (a gather reads both copies in a
    cycle) and, where that fits, away from D (the core's stores and the DMA's reads of it meet the gathers: IQ3_XXS's
    dequant 569 cycles per 64 rows and k-tile, 659 with one copy in D's region); then the others, each in the region that
    holds the fewest buffers (first-fit: an IQ2_S expert's down 168 us a chunk instead of 157), first-fit where they do not
    fit so. None if they do not fit."""
    tables = [(k, size) for k, _, size in buffers if k.startswith("tab")]
    others = [(k, size) for k, n, size in buffers if not k.startswith("tab") for _ in range(n)]

    def take(free: list[tuple[int, int]], lo: int, size: int) -> list[tuple[int, int]]:
        return [g for a, b in free for g in (((a, lo), (lo + size, b)) if a <= lo < b else ((a, b),)) if g[0] < g[1]]

    def ends(free: list[tuple[int, int]], size: int) -> list[tuple[int, int]]:
        """The first and the last address for ``size`` bytes in each region's part of each gap."""
        parts = [(max(a, r * REGION), min(b, (r + 1) * REGION)) for a, b in free for r in sorted(_regions(a, b - a))]
        return [(a, b - size) for a, b in parts if b - a >= size]

    def place(free: list[tuple[int, int]], out: dict[str, list[int]], avoid: set[int],
              spread: bool) -> dict[str, list[int]] | None:
        """``out`` with the tables it lacks, then the others, in ``free``'s gaps."""
        if len(out) < len(tables):
            key, size = tables[len(out)]
            twin = _regions(out["tab" + key[4:]][0], size) if key.startswith("tabb") else set()
            at = [lo for lo in dict.fromkeys(itertools.chain(*ends(free, size))) if not _regions(lo, size) & (avoid | twin)]
            return next((p for lo in at if (p := place(take(free, lo, size), {**out, key: [lo]}, avoid, spread)) is not None),
                        None)
        out, held = {k: list(v) for k, v in out.items()}, [*taken, *((out[k][0], size) for k, size in tables)]
        for key, size in others:
            at = [lo for lo, _ in ends(free, size)] if spread else [a for a, b in free if b - a >= size][:1]
            if not at:
                return None
            lo = min(at, key=lambda a: (sum(a // REGION in _regions(*h) for h in held), a))
            out.setdefault(key, []).append(lo)
            free = take(free, lo, size)
            held.append((lo, size))
        return out

    free = [(0x0800, 0x10000)]
    for lo, size in taken:
        free = take(free, lo, size)
    if sum(size for _, size in tables + others) > sum(b - a for a, b in free):
        return None
    hot = set().union(*(_regions(*t) for t in taken))
    tries = [(avoid, spread) for avoid in (hot, set()) for spread in (True, False)] if tables else [(set(), False)]
    return next((p for t in tries if (p := place(free, {}, *t)) is not None), None)


class GemmQdOperator(GemmQOperator):
    """C (M, N) = A (M, K) @ W^T on decode tiles of a dequantized format (Q4_0 / Q4_1 / Q4_K / Q5_K / Q6_K / Q2_K /
    Q3_K), the dequant on one core per column (row 2), ``mac_rows`` MAC cores (rows 3 ..). Arguments as GemmQOperator
    (``nrows`` is ``mac_rows``); planar tiles: see the module docstring."""

    DQ_CORE = True
    p = kernel_prefix("gqd")
    mac_stack = MAC_STACK  # (the MAC cores' Worker stack: the pinned layouts start after it)
    bands = False  # (the MAC kernels run over a strip's first bands, their number the last argument: the experts')
    c_blocks = False  # (packed row groups' rows as bfp16ebs8 blocks of 8 values: an expert's down, ``y_bfp16``)
    dq_states = 1  # (the header slots and scale workspaces of the dequantizing core: ``WeightStream.states``)
    # (``plan``'s fields: ``expose``)
    c_depth: int
    sxp: int
    b_depth: tuple[int, ...]
    pingpong: bool
    csplit: int

    def __init__(self, *, M: int, rows: int = 16, tiles: int = 0, mac_rows: int = 3, m: int = 64,
                 pingpong: bool | None = None, **kw: object):
        """``M``: the tokens the caller uses; the operator runs ``M`` padded to a multiple of
        mac_rows x m (its A and C arguments have that many rows; the padding rows are computed from
        whatever A holds there and never matter). Gate/up (``silu``): the MAC cores' k-tiles
        alternate between two C tiles in different L1 regions (``pingpong``) (in one region the MAC loop's C
        loads and stores conflict: 90 bank conflicts per k-tile; gate/up T = 2048 7.70 -> 7.50 ms). The planar MAC
        cores' L1 placement: ``_planar_layout``, else the builder's own. ``pingpong``: as said (default as
        above)."""
        assert 1 <= mac_rows <= 3 and "nrows" not in kw and m > 0 and m % 16 == 0
        # (planar SiLU passes of a whole group: two C tiles of its halves, no pingpong)
        self._want_pingpong = (bool(kw.get("silu")) and not kw.get("up")
                               and (not (kw.get("gather") or planar(kw.get("fmt", "Q4_0"), rows, kw["kc"])) or tiles * rows == 64)
                               if pingpong is None else pingpong)
        self.T = M
        step = mac_rows * m
        super().__init__(nrows=mac_rows, M=-(-M // step) * step, m=m, rows=rows, tiles=tiles, **kw)
        assert self.dequant or self.fmt == "BFP16", "GemmQd: dequantized tile formats, BFP16's copied"
        assert not self.ptail, "GemmQd: passes of one row tile each (no pass pairs)"
        assert not self.pingpong or self.k_tiles % 2 == 0
        # (situ's epilogue: at least 8 steps a part, its constants in the scratch: ``kmath.SITU_TABLE``; the experts' cores
        # alone, whose stack holds its spills)
        assert self.act != "situ" or (self.bands and self.m * self.nm >= 2048), (self.m, self.nm)
        # two C tiles (a pass's halves), each in halves 16 KB apart (``csplit``, plan g1s): the MAC loop's blocks
        # alternate regions, so a block's C stores never meet the next block's C loads (one region per tile: a
        # conflict per C access)
        if self.halves == 2 and (self.planar or self.up) and self.m % 32 == 0 and "nosplit" not in self.ablate:
            split = replace(self.plan, csplit=REGION)
            if self._planar_layout(self.geo, split) is not None:
                self.plan = split

    def pace_cores(self) -> list[tuple[int, int]]:
        """(column 0's dequantizing core and its first MAC core: whichever of the two kinds is the slower sets the rate,
        and a paced core with slack would idle into its waits)"""
        return [(0, 2), (0, 3)] if self.pace is not None else []

    def _buffers(self, g: Geometry, lp: L1Plan) -> dict[str, tuple[int, int]]:
        """(count, bytes) of the MAC core's buffers (the dequantizing core's: ``_dq_buffers``): A, the
        dequantized k-tile D (bfp16 panels), C, the MAC target ``acc`` and the SiLU scratch ``sx``
        (silu only)."""
        m, nm = g.m, g.nm
        return {"A": (2, m * 72), "D": (D_DEPTH, nm * KT * 9 // 8),
                "C": (lp.c_depth, m * g.n_out * 9 // 8 * g.c_parts if g.c_bfp16 else
                      (m * g.n_c + g.c_tail) * 2),
                "acc": (max(2 if lp.pingpong or g.halves == 2 else 1, g.slots) if g.silu or g.c_pack
                        else 0, m * nm * 2),
                "sx": (1 if g.silu else 0, m * nm // lp.sxp),
                **{k: (1, kmath.TABLES[g.act].table_words().nbytes) if g.silu and g.act not in ("silu", "situ")
                   else (1, kmath.SIGMOID255.table_words().nbytes) if g.c_u8
                   else (0, kmath.TABLES["silu"].table_words().nbytes) for k in ("lut", "lutb")}}  # (a GELU form's
        # table; ``c_u8``: the sigmoid's)

    def _plan_l1(self, g: Geometry) -> L1Plan:
        """The L1 choices of the geometry (g.m chosen): the dequantizing core's weight objects (``_dq_pick``), the C
        depth (2 if it fits) and the SiLU scratch's parts (``sxp``: the epilogue in 2 parts of m / 2 rows if the whole
        one does not fit). (Trading the C depth for a pinned planar layout was not consistent: 1B Q3_K_L's O at
        T = 256 -20%, at T = 2048 +8%.)"""
        # (two C objects and the scratch in two parts beat one C object, 1.19 vs 1.23 ms on Gemma's gate/up at T = 256;
        # planar: of the first C depth in budget, the scratch's parts whose pinned layout fits, else the first in
        # budget (the builder's own placement))
        # (whole-line drains: one C object, which keeps the carry for the next pass, ``line_carry``, or holds two parts,
        # taken after the MAC loop)
        auto = ((1, 1), (1, 2)) if g.carry is not None or g.c_parts == 2 else \
            ((2, 1), (2, 2), (1, 1), (1, 2)) if g.silu else ((2, 1), (1, 1), (1, 2))
        base = L1Plan(b_depth=self._dq_pick(g), pingpong=self._want_pingpong)  # (the layouts place the weight objects too)
        cands = [replace(base, c_depth=cd, sxp=sxp) for cd, sxp in auto]
        fits = [c for c in cands
                if super()._l1_bytes(g, c) <= L1_BUDGET]  # ty: ignore[unavailable-implicit-super-arguments]  # (3.12+)
        pinned = [c for c in fits if (g.planar or g.up) and c.c_depth == fits[0].c_depth
                  and self._planar_layout(g, c) is not None]
        return (pinned or fits or cands[-1:])[0]

    def _l1_bytes(self, g: Geometry, lp: L1Plan) -> int:
        """Data memory of the larger role (MAC core: ``_buffers``, dequantizing core: ``_dq_buffers``), the
        2 KB stacks included."""
        return max(super()._l1_bytes(g, lp), self._dq_bytes(g, lp.b_depth))

    @functools.cached_property
    def w_streams(self) -> tuple[WeightStream, ...]:
        """The pass's weight streams."""
        return tuple(WeightStream(g, self.p + tag, tag=tag, states=self.dq_states)
                     for g, tag in zip(self.geo.weights, TAGS))

    def _pin_roles(self) -> dict[str, str]:
        """(``design_parts.pin``) The layout's roles of the FIFOs' ends on the cores."""
        return {"A1": "A", "C1": "C", "D": "D", **{f"B{w.tag}1": f"B{w.tag}" for w in self.w_streams}}

    def _walks(self, accs: Sequence[Buffer]) -> list[Sequence[Buffer]]:
        """The walks over a turn's k-tiles (``Dataflow.turns``), each the C tiles that its D objects go to: a stream's D
        objects of a k-tile to every one, or the gate rows' stream to the first, then the up rows' to the second."""
        return [accs] if self.up is None else [accs[i:i + 1] for i in range(len(accs))]

    def _turns(self) -> Iterable[Val | None]:
        """The turns that the weight streams take in a pass (``Dataflow.turns``)."""
        return range_(n) if (n := self.flow.turns) > 1 else (None,)

    def _dq_pick(self, g: Geometry) -> tuple[int, ...]:
        """The dequantizing core's weight objects per stream: two, or one if two do not fit (e.g. Q6_K SiLU groups of 2048
        columns: its weights then arrive between dequant calls), of two streams the larger ones' first."""
        depths = sorted(itertools.product((B_DEPTH, 1), repeat=len(g.weights)),
                        key=lambda d: (-sum(d), self._dq_bytes(g, d)))
        return next((d for d in depths if self._dq_bytes(g, d) <= L1_BUDGET), depths[-1])

    def _dq_bytes(self, g: Geometry, b_depth: tuple[int, ...]) -> int:
        """The dequantizing core's data memory with ``b_depth`` weight objects, stack included."""
        return sum(n * b for n, b in self._dq_buffers(g, b_depth).values()) + 2048

    def _dq_buffers(self, g: Geometry, b_depth: tuple[int, ...]) -> dict[str, tuple[int, int]]:
        """The dequantizing core's buffers: its output objects D, and per weight stream (+ its tag) the weight objects B
        and the format's (``WeightStream.scratch``): the scale workspace ``ws``, the header slots ``hb`` (Q5_K: ``ex``)."""
        d = {"D": (D_DEPTH, g.nm * KT * 9 // 8)}
        out: dict[str, tuple[int, int]] = {}
        for w, tag, n in zip(g.weights, TAGS, b_depth):
            out |= {"B" + tag: (n, 4 * w.b_l1_words), **d, **WeightStream.scratch(w, tag, self.dq_states)}
        return out

    def _layout(self, g: Geometry, lp: L1Plan) -> dict[str, list[int]] | None:
        """Byte addresses of both roles' buffers (D at the same addresses on both): each stream of
        the hot loops in its own 16 KB region (two interleaved banks) -- MAC core: A (1), D (2), the
        C tile (3), the stack and the epilogue's buffers (0); dequantizing core: B (1), D (2), the
        scale workspace (3), the header slots next to the stack (0); planar tiles: ``_planar_layout``. None: the
        builder's own placement (``array.alloc``)."""
        if g.planar or g.up:
            return self._planar_layout(g, lp) or self._dq_layout(g, lp)
        if lp.c_depth == 1:
            return None
        mac, dq = self._buffers(g, lp), self._dq_buffers(g, lp.b_depth)

        def place(base: int, n: int, size: int) -> list[int]:
            step = align64(size)
            return [base + i * step for i in range(n)]

        lay = {"A": place(REGION, *mac["A"]), "D": place(2 * REGION, *mac["D"]), "B": place(REGION, *dq["B"]),
               "ws": place(3 * REGION, *dq["ws"]), "hb": place(0x0800, *dq["hb"])}
        lo = self.mac_stack  # region 0 after the stack: the MAC core's cold buffers
        if g.silu:  # the C tiles in regions 3 and 0, the SiLU scratch after the A objects
            lay["acc"], lay["accb"] = [3 * REGION], [lo]
            lo += align64(mac["acc"][1])
            lay["C"] = place(lo, *mac["C"])
            lo = lay["C"][-1] + align64(mac["C"][1])
            lay["sx"] = [lay["A"][-1] + align64(mac["A"][1])]
        else:  # the MAC writes C objects in turn: one in region 3, the other after the stack
            lay["C"] = [3 * REGION, lo]
        ends = {k: v[-1] + align64(dict(mac, **dq, accb=mac["acc"])[k][1]) for k, v in lay.items()}
        if any(e > (b // REGION + 1) * REGION for k, b, e in ((k, v[0], ends[k]) for k, v in lay.items())
               if not (k == "C" and not g.silu)):
            return None
        return lay

    def _planar_layout(self, g: Geometry, lp: L1Plan) -> dict[str, list[int]] | None:
        """Planar tiles: the MAC cores' buffers by ``PLANAR_PLANS`` (``_place_apart``, else crossed, else separate, for
        one C tile, g4, else g1, for a pass's two halves, g1 for pingpong; g1s for C tiles in halves, ``csplit``), the
        other buffers first-fit in regions 3 .. 0; the dequantizing core's D objects
        at the MAC cores' addresses, its other buffers around them (``place_around``). None if nothing fits. Measured at
        T = 2048 against the builder's own placement (alternating runs): 3B Q2_K down (Q3_K, m 64, n 128, crossed)
        5.74 -> 5.15 ms (that one put A and D of one k-tile in one region: the MAC cores' memory stall 1.58 -> 0.62 ms),
        gate/up (g4) 7.41 -> 7.13, 3B Q3_K_M gate/up 7.32 -> 6.99, 1B Q3_K_L 4.99 -> 4.78; 3B Q5_K (crossed) unchanged.
        ``_place_apart`` against crossed (Q6_K, Q5_K, P5_128; K 2048 to 3072, random operands): the stalls 12 -> 7%, an
        item 2.1 - 3.9% faster (a 27B Q6_K down's part 0.410 -> 0.397 ms), 0.5 - 1.5% at the smallest. A C object
        with whole-line rows (``lines``) that crossed has no room for fits here, so such a GEMM takes whole-line drains
        (``_lines_ok``): the 35B-A3B's Q6_K input projection at T 4096 5.66 -> 5.53 ms (with rows of its own columns
        alone 5.41)."""
        if g.slots > 2:  # (more C tiles than the plans place: the builder's own placement)
            return None
        two = g.halves == 2 or lp.pingpong or g.slots == 2
        if lp.csplit:
            return self._place_plan(g, lp, "g1s", two)
        if not two and (lay := self._place_apart(g, lp)) is not None:
            return lay
        # (pingpong: both C tiles in every window, D alternating as A: g4's acc and D1 would meet)
        auto = ["g1"] if lp.pingpong else ["g4", "g1"] if two else ["crossed", "separate"]
        for name in auto:
            if ("T1" in sum(PLANAR_PLANS[name], ())) == two and (lay := self._place_plan(g, lp, name, two)) is not None:
                return lay
        return None

    def _place_apart(self, g: Geometry, lp: L1Plan) -> dict[str, list[int]] | None:
        """The MAC cores' buffers with the A objects apart and both D objects between them, so that of the DMA's writes
        only D's meet a stream (``crossed``: A's meet D's, D's meet A's): A0 | C D1 D0 | A1 back to back from the stack on
        (C, cold in the loop, and D0, streamed with A0, may lie across a region's end), the accumulator tile in region 3.
        For the designs whose MMULs bind the item: one C tile and object, 80 columns at m 96 (narrower: the A port
        binds the loop), the A strip resident in the memtile (one sent again per pass: this placement gains nothing or
        costs 0.5%). None for others, or if it does not fit."""
        m, mac = g.m, self._buffers(g, lp)
        if m * g.nm // 8 < 9 * max(m, g.nm) or (mac["A"][0], mac["D"][0], mac["acc"][0], mac["C"][0]) != (2, 2, 1, 1):
            return None
        sizes = {k: align64(v[1]) for k, v in mac.items()}
        a0 = self.mac_stack
        c = a0 + sizes["A"]
        d1 = max(c + sizes["C"], REGION)
        d0 = d1 + sizes["D"]
        a1 = max(d0 + sizes["D"], 2 * REGION)
        if (c > REGION or d0 > 2 * REGION or a1 + sizes["A"] > 3 * REGION or sizes["acc"] > REGION
                or any(mac[k][0] for k in ("sx", "lut", "lutb")) or not Dataflow.make(g).a_res):
            return None
        return self._place_dq(g, lp, {"A": [a0, a1], "C": [c], "acc": [3 * REGION]}, {"D": [d0, d1]})

    def _place_plan(self, g: Geometry, lp: L1Plan, plan: str, two: bool) -> dict[str, list[int]] | None:
        """The MAC cores' buffers by ``PLANAR_PLANS[plan]`` and the dequantizing core's around them."""
        m, mac = g.m, self._buffers(g, lp)
        tiles = [("acc", 0), ("accb", 0)] if two else [("acc", 0)] if mac["acc"][0] else [("C", 0)]
        sizes = {k: align64(v[1]) for k, v in {**mac, "accb": mac["acc"]}.items()}
        if lp.csplit:  # (the tiles' first halves acc, accb; their second halves acch, accbh)
            sizes.update(dict.fromkeys(("acc", "accb", "acch", "accbh"), align64(m * g.nm)))
        nxt = [self.mac_stack, REGION, 2 * REGION, 3 * REGION]  # (after the stack)
        lay: dict[str, list[int]] = {}

        def put(key: str, i: int, regions: list[int]) -> bool:
            # (a C object with whole-line rows, ``lines``, may start in the free end of a region and fill the next,
            # empty one: its DMA reads meet that region's stream only in its first part)
            span = key == "C" and g.carry is not None and sizes[key] > REGION
            for r in regions:
                end = (r + 2 if span and r < 3 and nxt[r + 1] == (r + 1) * REGION else r + 1) * REGION
                if nxt[r] + sizes[key] <= end:
                    lay[key] = lay.get(key, []) + [0] * (i + 1 - len(lay.get(key, [])))
                    lay[key][i] = nxt[r]
                    if end > (r + 1) * REGION:
                        nxt[r + 1] = nxt[r] + sizes[key]
                        nxt[r] = (r + 1) * REGION
                    else:
                        nxt[r] += sizes[key]
                    return True
            return False

        named = {"A0": ("A", 0), "A1": ("A", 1), "D0": ("D", 0), "D1": ("D", 1), "T0": tiles[0], "T1": tiles[-1],
                 "T0h": ("acch", 0), "T1h": ("accbh", 0)}
        cold = ([("C", i) for i in range(mac["C"][0]) if ("C", i) not in tiles] + [("sx", 0)] * mac["sx"][0]
                + [("lut", 0)] * mac["lut"][0] + [("D", i) for i in range(D_DEPTH, mac["D"][0])])
        if not (all(put(*named[x], [r]) for r, members in enumerate(PLANAR_PLANS[plan]) for x in members)
                and all(put(key, i, [3, 2, 1, 0]) for key, i in cold)):
            return None
        if mac["lutb"][0] and not put("lutb", 0, [r for r in (3, 2, 1, 0) if r != lay["lut"][0] // REGION]):
            return None  # (the table's second copy in another region than the first)
        if lp.csplit and any(lay[h][0] - lay[t][0] != lp.csplit for t, h in (("acc", "acch"), ("accb", "accbh"))):
            return None
        # (D objects past D_DEPTH are the MAC cores' alone: the dequantizing core's buffers may take their addresses)
        dq = self._place_dq(g, lp, lay, {"D": lay["D"][:D_DEPTH]})
        return None if dq is None else {**dq, "D": lay["D"]}

    def _dq_layout(self, g: Geometry, lp: L1Plan) -> dict[str, list[int]] | None:
        """A GEMM of a gather table's format whose MAC cores fit no plan: the dequantizing core pinned (nothing in
        ``array.alloc``'s placement keeps a table's two copies apart, and in one region every gather waits a cycle), of
        the MAC cores the D objects alone, at its addresses (their other buffers where the builder puts them): D from
        region 1 on, the rest around it (``place_around``). None if it does not fit."""
        n, size = (dq := self._dq_buffers(g, lp.b_depth))["D"]
        if not any(k.startswith("tab") for k in dq):
            return None
        return self._place_dq(g, lp, {}, {"D": [REGION + i * align64(size) for i in range(n)]})

    def _place_dq(self, g: Geometry, lp: L1Plan, lay: dict[str, list[int]],
                  fixed: dict[str, list[int]]) -> dict[str, list[int]] | None:
        """The dequantizing core's buffers into ``lay``: ``fixed`` (D: the MAC cores' addresses) where given, the others
        around them (``place_around``)."""
        dq = {k: (n, align64(size)) for k, (n, size) in self._dq_buffers(g, lp.b_depth).items()}
        out = place_around(tuple((k, *v) for k, v in dq.items() if k not in fixed),
                           tuple((lo, dq[k][1]) for k, addrs in fixed.items() for lo in addrs))
        return None if out is None else {**lay, **fixed, **{k: list(v) for k, v in out.items()}}

    def get_kernel_src(self) -> str:
        # (without forcing the post-RA pipeliner: II 33 per block instead of 34)
        mac = render_mac(k=KT, nbr_arg=self.bands) + (render_mac(name=f"{MAC}s", k=KT, pats=True) if self.csplit else "")
        return KERNEL_TEMPLATE.render(p=self.p, mac=f"{MAC}<{self.m}, {self.nm}>", macs=f"{MAC}s<{self.m}, {self.nm}>",
                                  csplit=self.csplit, m=self.m, n=self.nm, halves=self.halves, silu=self.silu,
                                  act=self.act, clip=self.clip, situ_lb=self.situ_lb, window=self.window,
                                  dq_src="".join(w.source() for w in self.w_streams), c_bfp16=self.c_bfp16, ablate=self.ablate,
                                  mac_src=mac, c_pack=self.c_pack, carry=self.carry, win=self.win, c_parts=self.c_parts,
                                  n_out=self.n_out, n_c=self.n_c, R=self.R, pingpong=self.pingpong,
                                  sxp=self.sxp, pair=False, ptail=False,
                                  c_pairs=False, macf="", slots=self.slots, dual=False, c_u8=self.c_u8,
                                  pack_plan=pack_plan(self.nm, self.n_out, self.n_c, self.tiles, self.R, self.slots)
                                  if self.c_pack and self.slots > 1 else None, bands=self.bands, steps0=8,
                                  c_blocks=self.c_blocks, **self._pace_vars())

    def get_design(self) -> Module:
        MR = self.nrows  # MAC rows
        m, n, halves = self.m, self.nm, self.halves  # (n: the MAC's columns)
        df = self.flow
        cb = self.c_bfp16
        D_ty = d_type(self.geo)
        A_l2_ty = array((df.a_obj,), bfloat16)
        A_l1_ty = array((df.a_l1,), bfloat16)
        c_elems = df.c_l1
        flat = cb or self.c_tail  # (whole-line windows: rows and the tail the memtile's last window reads)
        C_l1_ty = array((c_elems,) if flat else (m, self.n_c), bfloat16)
        C_l2_ty = array((MR * c_elems,) if flat else (MR * m, self.n_c), bfloat16)
        acc_ty = array((m // 2 if self.csplit else m, n), bfloat16)  # (csplit: a tile's first half)
        sx_ty = array((m * n // 2 // self.sxp,), bfloat16)

        p = self.p
        k_zero = Kernel(f"{p}_zero", [acc_ty])
        gelu = self.silu and self.act not in ("silu", "situ")  # (a GELU form: its table, ``kmath.TABLES``)
        lut_ty = array((kmath.TABLES[self.act].table_words().size if gelu else 1,), np.uint32)
        k_silu = Kernel(f"{p}_{self.act}", [*[acc_ty] * halves, C_l1_ty, sx_ty,
                                                         *([lut_ty] * 2 if gelu else [np.int32]),
                                                         *[np.int32] * (max(self.c_parts, halves) - 1)]) if self.silu else None
        # the table's two copies (gelu): in two regions where the layout is pinned (``_place_plan``); else where the
        # builder puts them (a mem_bank for them reshuffled its placement of the MAC loop's streams: memory stall +42%)
        lay = self._l1_layout()
        k_mm = (Kernel(f"{p}_mm2", [A_l1_ty, D_ty, acc_ty, acc_ty]) if self.pingpong else
                Kernel(f"{p}_mm", [A_l1_ty, D_ty, acc_ty]))
        k_pack = (Kernel(f"{p}_pack{self.slots}", [acc_ty] * self.slots + [C_l1_ty]) if self.slots > 1 else
                  Kernel(f"{p}_pack", [acc_ty, C_l1_ty, *([np.int32] if self.carry else [])])) \
            if self.c_pack else None
        sig_ty = array((kmath.SIGMOID255.table_words().size,), np.uint32)
        k_sig8 = Kernel(f"{p}_sig8", [C_l1_ty, sig_ty, sig_ty]) if self.c_u8 else None

        # B: shim -> memtile -> the column's dequantizing core (k-tile objects in dequant order), of two streams as packets
        ids = STREAM_IDS if self.up else (0,)
        b_f = [w.fifos("gqB", depth=n, packet=i) for w, n, i in zip(self.w_streams, self.b_depth, ids, strict=True)]
        # D: the dequantizing core -> the column's MAC cores (broadcast)
        d_f = [ObjectFifo(D_ty, name=f"gqD_{c}", depth=D_DEPTH) for c in range(COLS)]
        if self.a_split:  # (A per column: its rows' strips of its K slice)
            a_l3, a_split = DP.a_split_chain(df, array((MR * df.a_obj,), bfloat16), A_l1_ty, MR)
            a_l1 = [[a_split[c][row] for c in range(COLS)] for row in range(MR)]
        else:
            a_l3, a_rows = DP.a_chain(df, A_l2_ty, A_l1_ty, MR)
            a_l1 = [[a_rows[row]] * COLS for row in range(MR)]
        # C: the column's MAC cores join in its memtile
        c_l3, c_l1 = DP.c_join(df, C_l2_ty, C_l1_ty, MR, self.c_depth)

        silu = self.silu

        def dq_fn(pc: PaceArgs | None, prm: ScratchpadParameter | None, dfo: ObjectFifoHandle,
                  *rest: ObjectFifoHandle | Kernel | Buffer) -> None:
            # (rest: per weight stream its FIFO and its arguments)
            args = split_arguments(self.w_streams, rest)

            def item(*bs: Input) -> None:
                cores = [w.core(b, dfo, a[1:]) for w, b, a in zip(self.w_streams, bs, args, strict=True)]
                for _ in self._chunk_passes(prm):  # token chunks x passes: the weights stream once per chunk
                    for _ in self._turns():
                        for core in cores:
                            core.sweep(df.turns)

            run_paced(pc, self.pace, item, *(a[0] for a in args))

        c_pack = self.c_pack
        lines = self.carry is not None

        pingpong = self.pingpong

        def mac_fn(pc: PaceArgs | None, prm: ScratchpadParameter | None, dfi: ObjectFifoHandle, af: ObjectFifoHandle,
                   cf: ObjectFifoHandle, zero: Kernel, mm: Kernel, *extra: Kernel | Buffer) -> None:
            run_paced(pc, self.pace, lambda d: mac_item(prm, d, af, cf, zero, mm, *extra), dfi)

        def mac_item(prm: ScratchpadParameter | None, dfi: Input, af: ObjectFifoHandle, cf: ObjectFifoHandle,
                     zero: Kernel, mm: Kernel, *extra: Kernel | Buffer) -> None:
            act_args = tuple(extra[-2:]) if gelu else (0,)  # (gelu: the table copies; silu: the kernel's opaque runtime zero)
            if self.G > 1:  # row groups: per pass vp C objects of ``slots`` slots, each over the whole A strip
                for _ in self._chunk_passes(prm):
                    for _ in range_(self.vp):
                        c = cf.acquire(1)
                        for s_ in range(self.slots):
                            acc = extra[1 + s_] if c_pack else c
                            zero(acc)
                            for _ in range_(self.KA // KT):
                                d = dfi.acquire(1)
                                a = af.acquire(1)
                                mm(a, d, acc)
                                af.release(1)
                                dfi.release(1)
                        if c_pack:
                            DP.kernel(extra[0])(*extra[1:1 + self.slots], c)
                        if self.c_u8:
                            DP.kernel(extra[-3])(c, extra[-2], extra[-1])
                        cf.release(1)
                return
            if halves > 1:  # one A k-tile for both halves' D objects, a C tile each; their outputs as two C objects
                accs = (extra[1], extra[3])
                for _ in self._chunk_passes(prm):
                    for acc in accs:
                        zero(acc)
                    for _ in self._turns():
                        for walk in self._walks(accs):
                            for _ in range_(self.k_tiles // df.turns):
                                a = af.acquire(1)
                                for acc in walk:
                                    d = dfi.acquire(1)
                                    mm(a, d, acc)
                                    dfi.release(1)
                                af.release(1)
                    if self.c_parts == 2:  # (both halves in one C object: 576-byte rows)
                        c = cf.acquire(1)
                        for h in range(halves):
                            DP.kernel(extra[0])(*accs, c, extra[2], *act_args, h)
                        cf.release(1)
                        continue
                    for h in range(halves):
                        c = cf.acquire(1)
                        DP.kernel(extra[0])(*accs, c, extra[2], *act_args, h)
                        cf.release(1)
                return

            def mac_loop(acc: Buffer | Val) -> None:  # (a pass's k-tiles into its C tile)
                zero(acc)
                if pingpong:  # acc -> accb -> acc: an even k-tile count ends in acc
                    for _ in range_(self.k_tiles // 2):
                        for src, dst in ((acc, extra[3]), (extra[3], acc)):
                            d = dfi.acquire(1)
                            a = af.acquire(1)
                            mm(a, d, src, dst)
                            af.release(1)
                            dfi.release(1)
                else:
                    for _ in range_(self.k_tiles):
                        d = dfi.acquire(1)
                        a = af.acquire(1)
                        mm(a, d, acc)
                        af.release(1)
                        dfi.release(1)

            if silu and self.c_parts == 2:  # (pairs of passes in one C object, taken after the first one's MAC loop:
                # the previous object's drain done by then)
                for _ in self._chunk_passes(prm, step=2):
                    mac_loop(extra[1])
                    c = cf.acquire(1)
                    DP.kernel(extra[0])(extra[1], c, extra[2], *act_args, 0)
                    mac_loop(extra[1])
                    DP.kernel(extra[0])(extra[1], c, extra[2], *act_args, 1)
                    cf.release(1)
                return
            for p_ in self._chunk_passes(prm, index=lines):
                if not lines:  # (whole-line drains: the C object after the MAC loop, its last drain done by then)
                    c = cf.acquire(1)
                acc = extra[1] if silu or c_pack else c
                mac_loop(acc)
                if silu:
                    DP.kernel(extra[0])(acc, c, extra[2], *act_args)
                elif lines:
                    c = cf.acquire(1)
                    DP.kernel(extra[0])(acc, c, p_)
                elif c_pack:
                    DP.kernel(extra[0])(acc, c)
                cf.release(1)

        workers = []
        prm = self._mc_prm()
        pcs = self._pace_args()
        for c in range(COLS):
            args = [a for w, (_, b) in zip(self.w_streams, b_f) for a in (b[c].cons(), *w.arguments("gq", c))]
            workers.append(Worker(dq_fn, [pcs.get((c, 2)), prm, d_f[c].prod(), *args],
                                  tile=Tile(c, 2), stack_size=2048))
            for row in range(MR):
                extra = ([k_silu, Buffer(acc_ty, name=f"gq_acc_{c}_{row}"), Buffer(sx_ty, name=f"gq_sx_{c}_{row}")]
                         if silu else [k_pack, Buffer(acc_ty, name=f"gq_acc_{c}_{row}")] if c_pack else [])
                if pingpong or halves > 1 or self.slots == 2:
                    extra.append(Buffer(acc_ty, name=f"gq_accb_{c}_{row}"))
                if self.slots == 4:
                    extra += [Buffer(acc_ty, name=f"gq_acc{s_}_{c}_{row}") for s_ in "bcd"]
                if self.csplit:  # (the tiles' second halves: the kernels reach them 16 KB on)
                    extra += [Buffer(acc_ty, name=f"gq_{h}_{c}_{row}") for h in ("acch", "accbh")]
                if gelu:
                    extra += [Buffer(lut_ty, name=f"gq_{key}_{c}_{row}", initial_value=kmath.TABLES[self.act].table_words())
                              for key in ("lut", "lutb")]
                if self.c_u8:  # (the sigmoid's table copies)
                    extra += [k_sig8, *(Buffer(sig_ty, name=f"gq_{key}_{c}_{row}", initial_value=kmath.SIGMOID255.table_words())
                                        for key in ("lut", "lutb"))]
                workers.append(Worker(mac_fn, [pcs.get((c, 3 + row)), prm, d_f[c].cons(), a_l1[row][c].cons(),
                                               c_l1[row][c].prod(), k_zero,
                                               k_mm, *extra],
                                      tile=Tile(c, 3 + row), stack_size=self.mac_stack))

        module = DP.resolve(self, workers, (a_l3, [f for l3, _ in b_f for f in l3], c_l3), MR)
        # the L1 budget / pinned layout describe these buffers (csplit: ``acc`` is a tile's first half)
        mac = self._buffers(self.geo, self.plan)
        actual = {"A": A_l1_ty.nbytes, "D": D_ty.nbytes, "C": C_l1_ty.nbytes, "sx": sx_ty.nbytes,
                  "acc": acc_ty.nbytes * (2 if self.csplit else 1),
                  **{key + w.tag: ty.nbytes for w in self.w_streams for key, ty in w.types.items()}}
        planned = {k: v[1] for k, v in {**mac, **self._dq_buffers(self.geo, self.b_depth)}.items() if k in actual}
        assert actual == planned, (actual, planned)
        if lay is not None:
            DP.pin(module, lay, "gq", self._pin_roles())
        return module


def k_tile_cycles(op: GemmQdOperator) -> float:
    """Estimated cycles per k-tile of a GemmQd pass (of two weight streams: a k-tile of each) on planar tiles: the slowest
    of the dequantizing core, the MAC cores (MMUL m n / 8, A and D ports 9 m and 9 n: 72 B per token or row at 8 B per
    cycle) and the column's weight stream (its tiles' bytes per k-tile at ~3.9 B per cycle: 56 GB/s over 8 columns at
    1.81 GHz). The dequant: ``TileFormat.dq_row_cycles``."""
    m, n = op.m, op.nm * op.halves  # (halves: the dequant converts, the MAC cores multiply both)
    dq = 0.0
    for w in op.weights:
        cycles = FORMATS[w.fmt].dq_row_cycles
        assert cycles is not None, f"{w.fmt}: no estimate"
        dq += cycles * w.nm * w.dq_halves
    weights = sum(w.tiles * w.tile_bytes / (4 * w.nsb) for w in op.weights)  # (a tile: nsb super-blocks of 4 k-tiles)
    return max(dq, m * n / 8, 9 * m * len(op.weights), 9 * n, weights / 3.87)


expose(GemmQdOperator, L1Plan, "plan")

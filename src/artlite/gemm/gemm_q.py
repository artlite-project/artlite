"""Prefill GEMM on the decode overlay's GGUF tiles: C = A @ W^T.

A: (M, K) bf16 activations (M = prompt tokens). W: tiles of the decode
overlay (``formats``: per-row scale planes, then the codes
of the super-blocks), read in place, so prefill and decode share one weight
file. C: (M, N) bf16. What a GEMM's shape makes of its passes, tiles and C objects is ``geometry``, its shim taps and
memtile walks ``dataflow``, its pacing ``pacing``, the streams both designs share ``design_parts``; this module holds
the kernel source, the L1 buffers and the design.

Work split: core row r takes tokens [m r, m r + m), column c
the tiles of its row range, in passes of 4 tiles (64 rows for R = 16). Per
pass the tiles are streamed per K chunk of 2048 as 9 memtile objects of 4 x
2 KB (the scale header, then super-blocks 0..7); each is cut into four 2 KB
L1 objects (k-tiles of 64 k).

The memtile does the transpose the MMUL needs: tile rows store 32-bit words
of 8 consecutive k (word (s, i) = k in [32 i + 8 s, +8) of a super-block), a
bfp16 B panel holds 8 rows x 8 k. The memtile S2MM writes each super-block as
[tile][i][s][row] and the MM2S reads it as [kt][tile][i % 2][s][row] (i = 2 kt
+ i % 2), i.e. every L1 k-tile arrives as 32-byte packed panels in the
MAC loop's B pop order (``mac.py``) [16-row block][k-step][8-row half][row][word].

The core rows of a column dequantize in pairs (rows 2 / 3, 4 / 5): the lower core of a pair converts the pass's tiles
0, 1 of every k-tile, the upper one tiles 2, 3 (the memtile ``split``s each k-tile object between them), each into
bfp16 panels in its own memory (the codes times their group's scale as integers in an fp32's low bits, ``intmac.h``:
exactly d (q - 8), one rounding) that it hands to its partner through a FIFO (adjacent cores: shared memory, no DMA).
A call dequantizes two k-tiles where L1 has the room (``_plan_l1``): half of a call of one is its loop's entry and
exit (97 / 124 / 113 cycles a k-tile for Q4_0 / Q4_1 / Q4_K instead of 115 / 143 / 133: prompts 1.7 - 2.2% faster).
Both run the MAC loop (``mac.py`` split; A as bfp16 panels from DDR) over their own half, then the partner's, so the
pair never streams B from one memory at once, into the L1 C tile (bf16 between k-tiles). The k-tiles alternate between
two C tiles (with one, the MAC loop's loads and stores of a block meet, ~90 conflicts per k-tile); the second one
(``st``) also collects the Q4_K header at a K chunk's start and is the SiLU epilogue's scratch (the sum is in the
first after every even number of k-tiles). The scale header comes as a unit through the same memtile objects (a
row-major tile's through the same permutation; Q4_K's word-major one as it lies); ``_hdr`` (Q4_K: ``_hcp`` +
``_hdr_q4k``) expands the core's two tiles' scales into a workspace. (Every core converting whole k-tiles takes about
twice the dequant's cycles: 9B qwen35 gate/up 2.19 against 1.71 ms.) BFP16 tiles hold MMUL operands: the MAC reads the
k-tile objects.

Tokens come in chunks of 4 m (m <= 64 per core row, the largest that fits L1 (``_size``); the weights stream once per
chunk; the weights reach the cores in k-tile objects of 2 KB, a half to each core of a pair, so that m = 64 fits);
``nrows = 2`` halves the program images for short prompts (each op of a fused ELF is a reconfiguration). The core
buffers are pinned (``_l1_layout``) by the MAC loop's streams (A, the dequantized half, the two C tiles) in the four
16 KB bank regions (``_pair_layout``). At m = 64 the A stream (4.6 KB per k-tile, ~580 cycles of a 64-bit DMA channel)
is not the limit: the dequant and the MAC loop take ~650 - 680 cycles per k-tile. A comes as bfp16ebs8 panels [M /
8][K / 8][72 B] (half the bytes of bf16, which would bound 32 tokens per core row: 128 KB per pass; resident in the
memtile up to ``dataflow.A_RESIDENT_MAX``, else refetched per pass), ``c_bfp16`` writes the gate/up SiLU output in the
same layout for the down GEMM.

Tiles of 1024 columns (``kc=1024``: the Llama and Qwen images): a row tile's K chunks are consecutive tiles
(``kc_group``: in groups of the decode's activation objects for down). A Q4_K tile's header (1 KB)
is half a slice; it is read as a slice-sized unit starting 1 KB before the tile (``hdr_skip``: every
unit the memtile holds is then one slice of the pass's tiles; ~10% more weight bytes). The
per-pass pattern [chunk][unit][tile][words] has more dimensions than a shim BD (3 + repeat), so the
weights of all passes come as one chained task per column and token chunk (``dataflow.Dataflow.b_chain``).
``gemm_qd.GemmQdOperator`` runs the dequant on one core per column instead of on every core; it
also reads every other dequantized tile through the planar gather (``planar``: Q5_K, Q6_K, Q2_K, Q3_K, and
Q4_0 / Q4_1 tiles of other than 16 rows or of 512 columns; ``tiles`` per pass, ``blocks``, ``c_pack``,
``region_rt``: see GemmQd).

Pacing (``pace``: the GEMM's class, ``pacing.PACE_CLASSES``): ``pacing``.
"""

from collections.abc import Callable, Iterable, Iterator

import numpy as np
from ml_dtypes import bfloat16

from ..array.model import Module
from ..formats import KT, kernel_template, slot
from ..iron import Buffer, Kernel, ObjectFifo, ObjectFifoHandle, RuntimeData, ScratchpadParameter, TaskGroup, Worker
from ..iron.controlflow import range_
from ..iron.device import Tile
from ..iron.recorder import Val
from ..iron.types import array
from ..operators import kmath, templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.chain import ChainPart, chained_fill
from ..operators.design import COLS, ROWS, SHIM_QUEUE, TILE_BDS, ceildiv_i32
from ..operators.fused import repeat
from ..operators.kernel_source import kernel_prefix
from ..operators.l1_layout import REGION, align64
from . import design_parts as DP
from .dataflow import Dataflow, drain_runs
from .geometry import B_DEPTH, L1_BUDGET, M_MAX, TILES, GemmSpec, Geometry, GeometryAttrs, L1Error, L1Plan, expose
from .mac import MAC, render_mac
from .pacing import PACE, PACE_CAP, PACE_IDLE, Input, PaceArgs, run_paced
from .weight_stream import STREAM_IDS, WeightStream, dq_source

MACF = kernel_prefix("macf")  # (the fp32-C MAC helper: ``c_pairs``)

# the dequant kernels of the format (``gemm/<fmt>``) are its slot's fragment (``formats``)
KERNEL_TEMPLATE = kernel_template(templating.source("artlite/gemm/gemm_q.cc.jinja"))


def chunks_in_flight(fills: list[list[list]]) -> int:
    """Token chunks whose transfers a GEMM's sequence keeps in flight (``fills``: ``Dataflow.b_tasks`` per column): two, one
    where a chunk's weight fills hold more BDs than a queue has tasks (until the chunk's drains complete)."""
    return 1 if any(sum(map(len, tasks)) > SHIM_QUEUE for tasks in fills) else 2


class GemmQOperator(ArtcOperator, GeometryAttrs):
    """C (M, N) = A (M, K) @ W^T for W in decode-overlay GGUF tiles: GemmQ reads the tiles of the tile-major
    permutation (``tile_major``: 16-row Q4_0 / Q4_1 tiles of 1024 columns, Q4_K, BFP16); the planar
    path (``planar``: every other dequantized tile) is GemmQdOperator's.

    W is passed as the byte region of the decode weight buffer that holds the
    matrix (preceded by ``w_skip`` bytes: 1 KB for Q4_K tiles of 1024 columns): column c's
    tiles start at ``c * col_bytes``. ``out_cols[c][p]`` is the first output
    column of pass p of column c (4 row tiles = 4 R output columns, or 2 R
    with ``silu``: windows of gate rows, then their up rows, ``decode.image.gate_up_rows``; output silu(gate) * up).
    ``kc``: the K columns of a tile (the images' 1024, Gemma's 512).
    A row tile's K chunks are consecutive tiles in groups of ``kc_group`` (default: all of them), group G of row
    tile j at ``(G n_rt + j) kc_group`` (n_rt: row tiles of the column, ``region_rt``; ``rt_stride`` instead of
    kc_group: the first kc_group chunks of groups of rt_stride, a K part of the image's groups; the passes
    may read past them: a block padded to whole passes reads the next row tiles, of the next block or
    region, whose outputs land in the column's padding). ``blocks``: (first row tile, passes) of
    runs of passes (default one run from row tile 0): e.g. a QKV projection's Q, K and V row tiles,
    each padded to whole passes.
    """

    DQ_CORE = False  # (GemmQdOperator: one dequantizing core per column)
    p = kernel_prefix("gq")  # (the kernels' names: ``kernel_source``)

    def __init__(
        self,
        *,
        fmt: str = "Q4_0",
        rows: int = 16,
        M: int,
        K: int,
        N: int,
        tile_bytes: int,
        col_bytes: int,
        passes: int,
        out_cols: list[list[int]],
        silu: bool = False,
        act: str = "silu",
        nrows: int = ROWS,
        c_bfp16: bool = False,
        ablate: tuple[str, ...] = (),
        kc: int,
        kc_group: int = 0,
        rt_stride: int = 0,
        tiles: int = 0,
        c_pack: bool = False,
        region_rt: int = 0,
        m: int = 0,
        blocks: tuple[tuple[int, int], ...] = (),
        a_cols: tuple[int, int] = (0, 0),
        k_rep: int = 1,
        c_pairs: bool = False,
        groups: int = 1,
        slots: int = 0,
        mc_param: str = "",
        mc_unit: int = 0,
        lines: bool = False,
        pace: int | None = None,
        ptail: bool = False,
        ptail_part: int = -1,
        c_panels: int = 0,
        run: int = 1,
        dual: int = 0,
        qt: tuple[tuple[int, int, int], ...] = (),
        situ_lb: float = 25.0,
        a_split: int = 0,
        c_u8: bool = False,
        w_res: bool = False,
        gather: bool = False,
        up: tuple[str, int, int] | tuple[()] = (),
        periodic: bool = False,
        clip: float = 0.0,
    ):
        """``tiles``: decode tiles per pass (default 64 rows' worth; planar tiles: any count, MMUL-padded
        to a multiple of 16 rows; with ``silu`` whole SiLU groups, ``formats.gu_tiles``, or half groups of
        tiles whose rows divide 64);
        ``c_pack``: C objects of the pass's rows only (row-major, packed from the MAC tile by an epilogue:
        the MMUL padding rows never leave the core; an odd row count gets one zero column more, whole
        32-bit words);
        ``lines``: C rows of whole 64-byte lines where they fit (a row that starts or ends inside a line makes the
        memory read and merge that line: on a machine without a cache in front of DRAM, Krackan Point, 15.6 instead of
        73.2 GB/s, ``artlite-probe``). Packed passes (``line_carry``): each pass writes ``win`` columns from the line
        boundary at or before its first column, the previous pass's last columns (kept in the C object, whose rows the
        memtile reads ``win`` columns of, into the next row) first, stale columns after its own columns (the next pass's, or
        padding: the caller leaves room for the last window, ``line_window``). Gate/up (``c_parts``): C objects of two
        32-output parts, drained as 576-byte rows;
        ``a_cols`` = (k0, width): A is the columns k0 .. k0 + K of panels ``width`` columns wide (a projection split
        over K: each part a GEMM of its chunks; default (0, K)). ``nrows``: even for dequantized tiles (pairs).
        ``k_rep``: A has k_rep K columns (planes), each weight k-tile multiplies each plane's in turn (BFP16 tiles: an
        MoE router's rows against x as [hi | lo] panels: K' = 2 K, the weights streamed once). ``c_pairs``: C in fp32, the sums of each pair of adjacent output
        columns (an MoE router's [hi, lo] rows of an expert: its logit), as row-major fp32 objects of n / 2 values (the
        C argument in bf16 units: two per value; ``out_cols`` count them); with ``c_panels`` 128 (passes of 16 rows) as
        fp32 MMUL panels [M / 8][N / 16][token 8][8]. ``groups``: row-group tiles
        (``decode.image.Block.G``: a tile row holds G rows of kc / G columns, tile i's row r slot j = output row
        G R i + R j + r; A has K / G columns, the K chunks' parts of a slot one after the other): per pass G slots, each a
        GEMM of the A strip with its super-blocks (the strip resent per slot), C objects of ``slots`` slots
        (default: two when ``c_pack`` and G is even, else one; GemmQd only). ``mc_param``: the cores run as many token
        chunks as this scratchpad parameter says, in units of ``mc_unit`` tokens (a multiple of nrows m, or a divisor
        of it: the chunks rounded up; default nrows m): the designs of any M are one (the runtime sequence: M / (nrows
        m) chunks). ``pace``: the design's pace class (``pacing.PACE_CLASSES``; None: unpaced), its level from the
        ``PACE`` parameter (``pacing``).
        A K of half a chunk short (``decode.image.Region.half``: K 2560 of
        tiles of 1024 columns): the last chunk's first half of the super-blocks (``Geometry.tail``); ``ptail``: a block
        of row tiles in pairs sharing that chunk's tile (``decode.image.Block.pt``; ``blocks``: (its first tile, passes),
        ``region_rt``: a column's tiles), read in pass pairs, the even row tiles' pass and the odd ones' (from the tail
        tile's second half), the two parts of a gate / up C object (``Geometry.tile``). ``run``: an image object
        (``tile_bytes``) holds that many tiles back to back (BFP16 row-group tiles, ``groups``' layout, read as tiles of
        kc / G columns: their panels are k8-major, a slot's columns one run of the object's bytes; tile i's slot j = row
        tile run i + j: output rows in order). ``dual``: passes in pairs (``ptail_part``'s tiles), the second part's
        tiles ``dual`` tiles after the first's (a second region of the same shape: a PARO checkpoint's up after its
        gate), each part on its half of A (K columns each: the two regions' inputs side by side, 2 K in all); C = bf16
        act(first part's C tile) times the second's (``act``: the gate / up activation), one C object per pair. ``qt``: a
        ``decode.image.Region.qt`` region's blocks (``geometry.Geometry.qt``: row tiles in groups sharing their last
        chunk's tile, a pass a group's, or two groups' where a planar pass has twice a group's tiles:
        ``Geometry.qt_groups``; ``region_rt``: a column's tiles). ``act`` "situ" (Inkling's experts, GemmQd: C
        = situ(gate, up), ``kmath.situ``): its linear beta ``situ_lb``. ``clip`` (gpt-oss's experts, a table's ``act``): C =
        act(min(gate, clip)) (clamp(up, +-clip) + 1). ``a_split``: column c's A is the K
        columns from ``a_cols``' k0 + c a_split (a projection split over K per column: each column's tiles hold its own
        K slice of every row, Qwen4's HC down; C: the columns' partial sums), its strips in the column's memtile.
        ``c_u8`` (GemmQd, packed row groups, a C object a pass's G slots): C = round(255 sigmoid(c)) as bytes (Qwen4's
        HC gates): the MAC cores turn a packed C object into its sigmoids' bytes in place, in its first half, which the
        memtile drains. Those are in bricks of B = ``geometry.U8_BRICK`` tokens, [M / B][column][pass][B tokens][the
        pass's bytes of a token]: B token rows of N bytes hold the columns' bricks, column c's at B ``out_cols[c][0]``
        bytes into them (``out_cols`` count a token's bytes; the C argument in bf16 units, two bytes each). So a pass
        writes a column's B tokens as one run, where rows of a token would give a run per token, a token row apart: with
        buffers on 4 KB pages, a page per run. ``w_res`` (GemmQd): passes outer, token chunks inner: each column's
        memtile holds a pass's weights and sends them once per chunk, A comes per pass and chunk in K chunks (the
        weights once per GEMM where the token chunks would stream them each: an output projection whose A strip is not
        resident over a whole prompt chunk). ``gather`` (GemmQd, Q4_0): tiles of the tile-major permutation through the
        planar gather instead (an MoE's experts that share tiles, ``Geometry.shared_tiles``). ``up`` (GemmQd, ``silu``):
        the up rows' tile format, rows per tile and the windows of a group (``decode.image.Block.fmt2``, ``R2``,
        ``run``; fmt and ``rows`` are the gate rows'): each pass reads its gate rows over the whole K, then its up rows
        (``Geometry.up``; ``tiles``: the gate rows'). ``periodic`` (a library's GEMM): the token-chunk loops' middles as
        periodic regions of the runtime sequence (``_chunks``).

        Experiment switches (timing only, wrong results): ``ablate`` "dq" / "mm" compile the
        kernel bodies out ("hdr": GemmQd's Q4_K header expansion; "act": the gate/up epilogue), "ev_dq" / "ev_mm" /
        "ev_kt" / "ev_act" put event0/1 markers around dq, mm, dq..mm of a k-tile or the gate/up epilogue, "noperm"
        drops the memtile transposes, "nosplit" keeps GemmQd's C tiles whole (``csplit``)."""
        spec = GemmSpec(
            fmt=fmt, rows=rows, M=M, K=K, N=N, tile_bytes=tile_bytes, col_bytes=col_bytes, passes=passes,
            out_cols=out_cols, silu=silu, act=act, nrows=nrows, c_bfp16=c_bfp16, ablate=ablate, kc=kc,
            kc_group=kc_group, rt_stride=rt_stride, tiles=tiles, c_pack=c_pack, region_rt=region_rt, m=m,
            blocks=blocks, a_cols=a_cols, k_rep=k_rep, c_pairs=c_pairs, groups=groups, slots=slots,
            mc_param=mc_param, mc_unit=mc_unit, lines=lines, pace=pace, ptail=ptail, ptail_part=ptail_part,
            c_panels=c_panels, run=run, dual=dual, qt=qt, a_split=a_split, c_u8=c_u8, w_res=w_res, gather=gather, up=up)
        assert not clip or (silu and act not in ("silu", "situ") and self.DQ_CORE), (clip, act)
        self.situ_lb, self.periodic, self.clip = situ_lb, periodic, clip
        self.geo, self.plan = self._size(*Geometry.variants(spec, dq_core=self.DQ_CORE), m=m)
        self.flow = Dataflow.make(self.geo)
        super().__init__()

    def _size(self, plain: Geometry, lines: Geometry | None, *, m: int) -> tuple[Geometry, L1Plan]:
        """The geometry with the tokens per core row (m, or the largest that divides the prompt and fits L1, the weights
        stream once per chunk) and its L1 plan. ``lines``: the variant with whole-line drains, kept where it keeps the
        tokens per core row, the pinned L1 layout, the A strip resident in the memtile and the drains' queue."""

        def fit(g: Geometry) -> list[int]:
            return [m_ for m_ in ((m,) if m else (64, 48, 32, 16))
                    if (m or m_ <= M_MAX) and g.M % (g.nrows * m_) == 0
                    and self._l1_bytes(gm := g.with_m(m_), self._plan_l1(gm)) <= L1_BUDGET]

        geo, ms = (lines or plain), fit(lines or plain)
        if lines is not None:
            plain_ms = fit(plain)
            if not (ms and ms[:1] == plain_ms[:1] and self._lines_ok(plain.with_m(plain_ms[0]), lines.with_m(plain_ms[0]))):
                geo, ms = plain, plain_ms
        if not ms:
            raise L1Error(f"no token count per core row fits L1 ({m or 'any'})")
        geo = geo.with_m(ms[0])
        return geo, self._plan_l1(geo)

    def _plan_l1(self, g: Geometry) -> L1Plan:
        """The L1 choices of the geometry (m chosen): ``c_pairs``' C objects one deep (the epilogue writes its object
        after the MAC loop: the previous one drains meanwhile); a pair's weight objects of two k-tiles, if they fit and
        the MAC loop's streams stay in the regions they have with one; else none."""
        one, two = L1Plan(c_depth=1 if g.c_pairs else 2), L1Plan(kts=2)
        if not g.pair or self._l1_bytes(g, two) > L1_BUDGET:
            return one
        regions = [lay and {b: [a // REGION for a in lay[b]] for b in ("X", "A", "st", self._target(g))}
                   for lay in (self._layout(g, one), self._layout(g, two))]
        return two if regions[1] and regions[0] == regions[1] else one

    @staticmethod
    def _target(g: Geometry) -> str:
        """The buffer that holds the MAC loop's C tile."""
        return "acc" if g.silu or g.c_pairs or g.dual else "C"

    def _lines_ok(self, plain: Geometry, lines: Geometry) -> bool:
        """Whether the whole-line variant keeps what the plain one has: the drains' queue (``_drains_fit``), a pinned L1
        layout and a resident A strip (the geometries with the tokens per core row chosen)."""
        flow = Dataflow.make(plain)
        if lines.carry is not None and not self._drains_fit(flow, lines.carry):
            return False
        pinned = self._layout(plain, self._plan_l1(plain)) is not None
        return not ((pinned and self._layout(lines, self._plan_l1(lines)) is None)
                    or (flow.a_res and not Dataflow.make(lines).a_res))

    @staticmethod
    def _drains_fit(flow: Dataflow, carry: tuple[tuple[int, int], ...]) -> bool:
        """Whether whole-line windows (``carry``) keep a column's C drains within its shim channel's task queue
        (``SHIM_QUEUE``: two token chunks in flight, up to 2 drains each, or no more drains than without windows) and
        its tile's ``TILE_BDS`` BDs (the weight fills', an A strip's, the drains' per chunk in flight; ``_sequence``)."""
        cols = flow.c_out_cols(0)
        runs = len(drain_runs([o - cr for o, (cr, _) in zip(cols, carry, strict=True)]))
        if runs <= len(drain_runs(cols)):
            return True
        if runs > 2:
            return False
        fills = [flow.b_tasks(c) for c in range(COLS)]
        return chunks_in_flight(fills) * (max(sum(map(len, f)) for f in fills) + 1 + runs) <= TILE_BDS

    def _chunk_passes(self, prm: ScratchpadParameter | None, index: bool = False, step: int = 1
                      ) -> Iterator[Val | None]:
        """The cores' loop over token chunks and passes: mc chunks, or ``mc_param``'s (prm: its handle); ``index``:
        yields the pass's index (else None); ``step``: one iteration per that many passes."""
        passes = self.passes // step
        if prm is None:
            if index:
                for _ in range_(self.mc):
                    for p in range_(passes):
                        yield p
                return
            for _ in range_(self.mc * passes):
                yield None
            return
        chunk = self.nrows * self.m
        unit = self.mc_unit or chunk
        n = prm.read()
        if unit >= chunk:
            assert unit % chunk == 0, (unit, chunk)
            scale = unit // chunk
            trips = n * scale if scale > 1 else n
        else:
            assert chunk % unit == 0, (unit, chunk)
            trips = ceildiv_i32(n, chunk // unit)
        for _ in range_(trips):
            for p in range_(passes):
                yield p if index else None

    def _mc_prm(self) -> ScratchpadParameter | None:
        """``mc_param``'s handle for the workers (None without it)."""
        return ScratchpadParameter(self.mc_param, np.int32) if self.mc_param else None

    def item_params(self) -> dict[str, int]:
        """The scratchpad parameters an item of this GEMM over its M tokens reads besides ``PACE``: ``mc_param``'s
        value, its tokens in ``mc_unit``s (GemmQd's T where the unit is below its M's rounding; none without it)."""
        if not self.mc_param:
            return {}
        unit = self.mc_unit or self.nrows * self.m
        t = getattr(self, "T", self.M) if unit < self.nrows * self.m else self.M
        assert t % unit == 0, (t, unit)
        return {self.mc_param: t // unit}

    def _pace_vars(self) -> dict[str, object]:
        return {"pace": self.pace, "pace_idle": hex(sum(v << 8 * i for i, v in enumerate(PACE_IDLE))),
                "pace_cap": PACE_CAP}

    def pace_cores(self) -> list[tuple[int, int]]:
        """(column, row) of the cores a paced design paces: the one that sets the array's rate through the FIFOs
        (GemmQ: every core does the same work; column 0's first core: its A row reaches every column, its column's B
        every row)."""
        return [(0, 2)] if self.pace is not None else []

    def _pace_args(self) -> dict[tuple[int, int], PaceArgs]:
        """Per paced core its worker argument ``pc`` (``run_paced``): the PACE parameter, its timestamp buffer, the
        kernels; other cores get None."""
        if self.pace is None:
            return {}
        prm = ScratchpadParameter(PACE, np.int32)
        st_ty = array((16,), np.int32)
        k0 = Kernel(f"{self.p}_pace0", [st_ty])
        k1 = Kernel(f"{self.p}_pace1", [st_ty, np.int32])
        return {(c, r): (prm, Buffer(st_ty, name=f"gq_pace_{c}_{r}"), k0, k1) for c, r in self.pace_cores()}

    def _buffers(self, g: Geometry, lp: L1Plan) -> dict[str, tuple[int, int]]:
        """(count, bytes) of each core buffer with g.m tokens per core row: the FIFO objects A
        (one k-tile), B (one k-tile of the pass's tiles) and C, the MAC target ``acc`` (silu
        only), the scale workspace ``ws``, the core's half of a dequantized k-tile ``X`` (its FIFO to the partner) and
        ``st``, the second C tile (also the collected header, ``Slot.gemm_q_collects``, and the SiLU scratch); BFP16:
        A, B, C, ``acc`` and ``st``, the SiLU scratch; a GELU epilogue's table copies ``lut``, ``lutb`` (``kmath.act``'s
        two). get_design asserts its buffer types against this."""
        m = g.m
        lut = (1 if (g.silu and g.act != "silu") or g.dual else 0, kmath.TABLES[g.act].table_words().nbytes)
        if g.pair:
            return {"A": (2, m * 72), "B": (B_DEPTH, 4 * g.b_l1_words * lp.kts),
                    "C": (2, m * g.n_out * 9 // 8 * g.c_parts if g.c_bfp16 else m * g.n_c * 2),
                    "acc": (1 if g.silu or g.dual else 0, m * g.n * 2),
                    "ws": (1, 1024 * g.nsb * g.ws_planes * g.tq // TILES),
                    "st": (1, max(m * g.n * 2, 16 * g.b_l1_words if slot(g.fmt).gemm_q_collects else 0)),
                    "X": (2, g.n // 2 * KT * 9 // 8 * lp.kts), "lut": lut, "lutb": lut}
        return {"A": (2, m * 72), "B": (B_DEPTH, 4 * g.b_l1_words),
                "C": (lp.c_depth, m * g.n_out * 9 // 8 * g.c_parts if g.c_bfp16 else m * g.n_c * 2),
                "acc": (1 if g.silu or g.c_pairs else 0, m * g.n * (4 if g.c_pairs else 2)),
                "st": (1, max(64, m * g.n if g.silu else 0)), "lut": lut, "lutb": lut}

    def _l1_bytes(self, g: Geometry, lp: L1Plan) -> int:
        """Core data memory of the design with g.m tokens per core row (buffers and the 2 KB stack)."""
        return sum(n * b for n, b in self._buffers(g, lp).values()) + 2048

    def _l1_layout(self) -> dict[str, list[int]] | None:
        """The pinned layout of the chosen geometry (``_layout``)."""
        return self._layout(self.geo, self.plan)

    def _layout(self, g: Geometry, lp: L1Plan) -> dict[str, list[int]] | None:
        """Byte addresses of a core's buffers, or None (automatic placement) if they do not fit.

        Core data memory behaves like four 16 KB regions of two interleaved banks. The MAC
        loop streams A (the A objects), its B operands (the dequantized halves ``X``, or the B objects of BFP16
        tiles) and the C tile(s) every cycle: each gets its own region (a pair of m 64: ``_pair_layout``). The stack is
        at 0. A BFP16 C tile larger than a region (``c_pairs``' fp32 tile of 80 outputs) runs from region 2 into 3, B
        after it (its last rows' blocks share B's region).
        """
        sizes = self._buffers(g, lp)
        target = self._target(g)
        if g.pair and g.m > 32 and (lay := self._pair_layout(sizes, target)) is not None:
            return lay
        # (buffer, allowed regions in order of preference)
        if g.pair:  # (m 32, or no room for the other) the MAC streams X (or the partner's), A and the two C tiles: one
            # region each; the dequant reads B and ws and writes X: three regions; the epilogue's C objects (cold) next to X
            order = [("X", [0]), ("A", [1]), (target, [2]), ("st", [3]), ("ws", [2, 3, 0])]
            order += [("C", [0, 3, 1])] if g.silu or g.dual else []
            order += [("B", [3, 1, 0, 2])]
        else:
            order = [("st", [0]), ("A", [1]), (target, [2])] + ([("C", [0, 3, 1])] if g.silu or g.c_pairs else [])
            order += [("B", [3])]
        if sizes["lut"][0]:  # (a GELU table's two copies in two regions: the gathers of the two halves of a vector)
            order += [("lut", [3, 2, 1, 0]), ("lutb", [0, 1, 2, 3])]
        free = [REGION - 2048] + [REGION] * 3
        nxt = [2048, REGION, 2 * REGION, 3 * REGION]
        layout: dict[str, list[int]] = {}
        for name, regions in order:
            n, sz = sizes[name]
            need = n * align64(sz)
            if name == target and not g.pair and n == 1 and REGION < need <= 2 * REGION:
                layout[name] = [nxt[2]]
                free[2], nxt[2] = 0, 3 * REGION
                free[3] -= need - REGION
                nxt[3] += need - REGION
                continue
            r = next((r for r in regions if free[r] >= need and not (name == "lutb" and nxt[r] // REGION
                                                                      == layout["lut"][0] // REGION)), None)
            if r is None and name == "C" and g.dual:  # (the epilogue's C objects, cold: one where each fits)
                layout[name] = []
                for _ in range(n):
                    r = next((r for r in regions if free[r] >= align64(sz)), None)
                    if r is None:
                        return None
                    layout[name].append(nxt[r])
                    free[r] -= align64(sz)
                    nxt[r] += align64(sz)
                continue
            if r is None:
                return None
            layout[name] = [nxt[r] + i * align64(sz) for i in range(n)]
            free[r] -= need
            nxt[r] += need
        return layout

    @staticmethod
    def _pair_layout(sizes: dict[str, tuple[int, int]], target: str) -> dict[str, list[int]] | None:
        """A pair's core (``_buffers``' ``sizes``, ``target`` the MAC's C tile): the A objects in two regions, so that the
        DMA never writes one beside the other's stream, and the k-tiles' two C tiles in one (the MAC loop's loads and
        stores of them fall into different cycles). By region: X; A1 and the dequant's ``ws``; the C tiles; A0 and B.
        A target of two C objects has the second beside A0, whose k-tiles load that tile (beside A1, whose k-tiles
        store it, nothing is gained). The epilogue's C objects and tables lie first-fit around them. None if they do
        not fit. Measured at m 64 against both A objects in region 1 and the C tiles in 2 and 3 (random operands,
        medians): memory stalls 5.5 - 6.9 -> 1.7 - 2.9% of the core's cycles, gate / ups 2.1 - 4.5% faster (9B Q4_K at
        T 256 1.64 -> 1.57 ms; of 512 or 1024 outputs 0.7 - 1.8%), other phases 1.1 - 3.7% (a 9B down's part at T 2048
        2.153 -> 2.095 ms). At m 32 (A objects of half the bytes) nothing, so those designs keep that placement."""
        size = {k: align64(b) for k, (_, b) in sizes.items()}
        nxt = [2048, REGION, 2 * REGION, 3 * REGION]
        lay: dict[str, list[int]] = {}
        order = [("X", [0]), ("X", [0]), (target, [2]), ("st", [2]), *([("C", [3])] if target == "C" else []),
                 ("A", [3]), ("A", [1]), ("ws", [1]), ("B", [3]), ("B", [3, 1])]
        order += [("lut", [1, 3]), ("lutb", [3, 0])] if sizes["lut"][0] else []
        order += [("C", [0, 1, 3])] * 2 if target != "C" else []
        for name, regions in order:
            r = next((r for r in regions if nxt[r] + size[name] <= (r + 1) * REGION
                      and not (name == "lutb" and lay["lut"][0] // REGION == r)), None)
            if r is None:
                return None
            lay.setdefault(name, []).append(nxt[r])
            nxt[r] += size[name]
        return lay

    def get_arg_spec(self) -> list[ArgSpec]:
        return [
            ArgSpec("in", (self.M * self.a_K * 9 // 16,), bfloat16),
            ArgSpec("in", (self.w_bytes // 2,), bfloat16),
            ArgSpec("out", (self.M, self.N) if self.c_elems == self.M * self.N else (self.c_elems,), bfloat16),
        ]

    @property
    def c_elems(self) -> int:
        """bf16 elements of the C argument (``Dataflow.c_elems``)."""
        return self.flow.c_elems

    def get_kernel_src(self) -> str:
        # the MAC: B as the dequantized bfp16 panels, or BFP16 tiles
        mac = render_mac(k=KT, split=self.pair)
        if self.c_pairs:
            mac += render_mac(name=MACF, k=KT, f32=True)
        return KERNEL_TEMPLATE.render(p=self.p, mac=f"{MAC}<{self.m}, {self.n}>", m=self.m, n=self.n, halves=1,
                                  silu=self.silu, act=self.act, clip=self.clip, situ_lb=self.situ_lb, dq_src=dq_source(self.geo, self.p, dq_core=False, kts=self.plan.kts), kts=self.plan.kts,
                                  c_bfp16=self.c_bfp16, ablate=self.ablate, mac_src=mac,
                                  c_pack=False, carry=None, win=0, c_parts=self.c_parts, pingpong=False,
                                  sxp=1, csplit=0, pair=self.pair,
                                  c_pairs=self.c_pairs, macf=f"{MACF}<{self.m}, {self.n}>", slots=1, dual=bool(self.dual),
                                  c_u8=False, bands=False, ptail=self.ptail, **self._pace_vars())

    def _chunks(self) -> Iterable[int]:
        """The token chunks of a runtime-sequence loop over them (a pass's, with ``w_res``); with ``periodic``, their
        middle a periodic region (``fused.repeat.periodic``) after the 4 chunks in which the sequence's queue model
        (``array.sequence.QueueState``) may not yet be steady (it starts from the unawaited pushes of the library's
        entries before it: 2 chunks settle it after most entries, 3 not after all)."""
        if not self.periodic:
            return range(self.mc)
        return repeat.periodic(self.mc, head=4, tail=0)

    def _sequence(self, a_prods: list[ObjectFifoHandle], b_prods: list[ObjectFifoHandle],
                  c_conses: list[ObjectFifoHandle], ROWS: int) -> Callable[..., None]:
        """The runtime sequence (A, W, C): weight fills (``b_tasks``), A strips (``a_tap``) of the
        ``ROWS`` token rows and C drains (``c_taps``)."""

        def sequence(A: RuntimeData, W: RuntimeData, C: RuntimeData, _: list[list[ObjectFifoHandle]]) -> None:
            # per token chunk one task group: its B fills (one for all passes, a chained one, or <= 4
            # per-pass ones: 1B down), A strips and C drains (one drain BD per run of evenly spaced
            # pass outputs covers many C objects); at most 2 chunks in flight. A chunk's last drain
            # completing proves its fills completed, so its BDs are recycled then.
            flow = self.flow
            tasks = [flow.b_tasks(c) for c in range(COLS)]
            assert max(map(len, tasks)) <= SHIM_QUEUE, \
                "weight fills beyond a shim queue (a block each, or, of passes > MAX_BD_ITER, a pass each)"
            depth = chunks_in_flight(tasks)
            ids = STREAM_IDS if self.up else (None,)  # (two weight streams: the packets of each)
            inflight: list[TaskGroup] = []
            if self.w_res:  # passes outer: a pass's weights once (a chained fill per column, in its first chunk's
                # group), then per token chunk its A strips and the pass's C drains
                fills = [flow.w_fills(c) for c in range(COLS)]
                for p in range(self.passes):
                    for ch in self._chunks():
                        tg = TaskGroup()
                        if ch == 0:
                            for c in range(COLS):
                                chained_fill(b_prods[c], W, fills[c][p], tg)
                        for row in range(ROWS):
                            a_prods[row].fill(A, flow.a_tap(ch, row), group=tg, wait=False)
                        for c in range(COLS):
                            for tap in flow.c_taps(ch, c, p):
                                c_conses[c].drain(C, tap, group=tg, wait=True)
                        inflight.append(tg)
                        if len(inflight) >= 2:
                            inflight.pop(0).finish()
                for tg in inflight:
                    tg.finish()
                return
            for ch in self._chunks():
                tg = TaskGroup()
                for c in range(COLS):
                    for task in tasks[c]:
                        if len(task) == 1:
                            b_prods[c].fill(W, task[0][1], group=tg, wait=False)
                        else:
                            chained_fill(b_prods[c], W, [ChainPart(W, tap, packet=ids[i]) for i, tap in task], tg)
                if self.a_split:  # (a strip of each core row per column: its K slice)
                    for c in range(COLS):
                        a_prods[c].fill(A, flow.a_split_tap(ch, c), group=tg, wait=False)
                else:
                    for row in range(ROWS):
                        a_prods[row].fill(A, flow.a_tap(ch, row), group=tg, wait=False)
                for c in range(COLS):
                    if self.G > 1:
                        chained_fill(c_conses[c], C, flow.c_chain(ch, c), tg, wait=True)
                        continue
                    for tap in flow.c_taps(ch, c):
                        c_conses[c].drain(C, tap, group=tg, wait=True)
                inflight.append(tg)
                if len(inflight) >= depth:
                    inflight.pop(0).finish()
            for tg in inflight:
                tg.finish()

        return sequence

    def get_design(self) -> Module:
        ROWS = self.nrows  # shadows the module default
        m, n = self.m, self.n
        i32 = np.int32
        df = self.flow
        B_l2_ty = array((df.b_obj,), i32)
        kts = self.plan.kts  # (k-tiles of a weight object and of a dequant call: pairs)
        B_l1_ty = array((kts * df.b_l1,), i32)
        cb = self.c_bfp16
        A_l2_ty = array((df.a_obj,), bfloat16)
        A_l1_ty = array((df.a_l1,), bfloat16)
        no = self.n_out
        c_elems = df.c_l1
        C_l1_ty = array((c_elems,) if cb else (m, no), bfloat16)
        C_l2_ty = array((ROWS * c_elems,) if cb else (ROWS * m, no), bfloat16)
        acc_ty = array((m, n), np.float32 if self.c_pairs else bfloat16)  # MAC target (silu, c_pairs)
        bufs = self._buffers(self.geo, self.plan)
        # the second C tile (dequant: also the collected header) and the SiLU epilogue's scratch (m x n / 2 bf16)
        st_ty = array((bufs["st"][1] // 2,), bfloat16)

        p = self.p
        k_zero = Kernel(f"{p}_zerof" if self.c_pairs else f"{p}_zero", [acc_ty])
        gelu = self.silu and self.act != "silu"  # (a GELU form: its table's two copies, ``kmath.TABLES``)
        assert self.act != "situ", "situ: GemmQd's"
        lut_ty = array((kmath.TABLES[self.act].table_words().size,), np.uint32)
        k_silu = Kernel(f"{p}_{self.act}", [acc_ty, C_l1_ty, st_ty, *([lut_ty] * 2 if gelu else [np.int32]),
                                                         *[np.int32] * (self.c_parts - 1)]) if self.silu else None
        dual = bool(self.dual)
        if dual:  # (part 0: C = act(acc), part 1: C *= acc; the activation's table copies, SiLU's too)
            gelu = True  # (the table copies in the workers' arguments)
            assert self.pair, "dual: GemmQ pairs"
            k_silu = Kernel(f"{p}_dual", [acc_ty, C_l1_ty, lut_ty, lut_ty, np.int32])
        pair = self.pair
        if pair:
            ws_ty = array((bufs["ws"][1] // 2,), bfloat16)  # planes x nsb x 128 tq
            X_ty = array((bufs["X"][1],), np.uint8)  # a core's dequantized half of a k-tile
            k_hdr, k_hdr2 = slot(self.fmt).gemm_q_header(
                self, lambda name, args: Kernel(f"{p}_{name}", args), B_l1_ty, ws_ty, st_ty)
            k_dq = Kernel(f"{p}_dq", [B_l1_ty, ws_ty, X_ty, np.int32, np.int32])
            k_mm = Kernel(f"{p}_mm", [A_l1_ty, X_ty, X_ty, acc_ty, st_ty, np.int32, np.int32])
        else:
            k_hdr2 = None
            k_mm = Kernel(f"{p}_mmf" if self.c_pairs else f"{p}_mm", [A_l1_ty, B_l1_ty, acc_ty])
        k_pairs = Kernel(f"{p}_pairs", [acc_ty, C_l1_ty]) if self.c_pairs else None

        # B: shim -> memtile -> the column's cores (broadcast), k-tile objects in dequant / MAC order (pair: segment
        # h of each memtile object to the cores of half h, rows h, h + 2)
        if pair:
            b_l3 = [ObjectFifo(B_l2_ty, name=f"gqB_{c}", depth=2, from_stream_per_cons=df.b_wdims)
                    for c in range(COLS)]
            b_halves = [b_l3[c].cons().split([df.b_obj // 2 * h for h in range(2)], tile=Tile(c, 1),
                                             depths=[B_DEPTH] * 2, obj_types=[B_l1_ty] * 2,
                                             names=[f"gqB1_{c}_{h}" for h in range(2)], to_stream=[df.b_rdims] * 2)
                        for c in range(COLS)]
        else:
            b_l3, b_l1 = WeightStream(self.geo, p).fifos("gqB", depth=B_DEPTH)
        # each core's dequantized half, consumed by its partner (adjacent cores: shared memory, no DMA)
        x_f = {(c, row): ObjectFifo(X_ty, name=f"gqX_{c}_{row}", depth=2) for c in range(COLS) for row in range(ROWS)
               } if pair else {}
        if self.a_split:  # (A per column: its rows' strips of its K slice)
            a_l3, a_split = DP.a_split_chain(df, array((ROWS * df.a_obj,), bfloat16), A_l1_ty, ROWS)
            a_l1 = [[a_split[c][row] for c in range(COLS)] for row in range(ROWS)]
        else:
            a_l3, a_rows = DP.a_chain(df, A_l2_ty, A_l1_ty, ROWS)
            a_l1 = [[a_rows[row]] * COLS for row in range(ROWS)]
        # C: the column's cores join in its memtile
        c_l3, c_l1 = DP.c_join(df, C_l2_ty, C_l1_ty, ROWS, self.plan.c_depth)

        planes = self.hdr_units
        q4k = k_hdr2 is not None  # (Q4_K: the header slots collected in st, expanded per K chunk)

        silu = self.silu

        c_pairs = self.c_pairs

        parts = 2 if dual else self.c_parts  # (C objects of two passes: their outputs in turn; dual: a pass pair's one)
        assert not c_pairs or parts == 1, "c_pairs: a C object per pass"

        def core_fn(pc: PaceArgs | None, prm: ScratchpadParameter | None, bf: ObjectFifoHandle, af: ObjectFifoHandle,
                    cf: ObjectFifoHandle, zero: Kernel, mm: Kernel, st: Buffer, *extra: Kernel | Buffer) -> None:
            # (BFP16: the k-tile objects are MMUL panels already)
            run_paced(pc, self.pace, lambda b: core_item(prm, b, af, cf, zero, mm, st, *extra), bf)

        def core_item(prm: ScratchpadParameter | None, bf: Input, af: ObjectFifoHandle, cf: ObjectFifoHandle,
                      zero: Kernel, mm: Kernel, st: Buffer, *extra: Kernel | Buffer) -> None:
            for _ in self._chunk_passes(prm, step=parts):  # token chunks x passes
                c = None if c_pairs else cf.acquire(1)
                for h in range(parts):
                    acc = extra[1] if silu or c_pairs else c
                    zero(acc)
                    for _ in range_(self.k_tiles // self.k_rep):
                        b = bf.acquire(1)
                        for _r in range(self.k_rep):  # (k_rep: the weight k-tile against each plane's)
                            a = af.acquire(1)
                            mm(a, b, acc)
                            af.release(1)
                        bf.release(1)
                    if silu:  # (gelu: the table copies; silu: the kernel's opaque runtime zero)
                        DP.kernel(extra[0])(acc, c, st, *(extra[2:4] if gelu else (0,)), *([h] if parts == 2 else []))
                    elif c_pairs:  # (its C object now: ``_plan_l1``)
                        c = cf.acquire(1)
                        DP.kernel(extra[0])(acc, c)
                cf.release(1)

        def pair_fn(pc: PaceArgs | None, prm: ScratchpadParameter | None, bf: ObjectFifoHandle, af: ObjectFifoHandle,
                    cf: ObjectFifoHandle, xo: ObjectFifoHandle, xi: ObjectFifoHandle, zero: Kernel, hdr: Kernel,
                    dq: Kernel, mm: Kernel, ws: Buffer, st: Buffer, h: int, *extra: Kernel | Buffer) -> None:
            run_paced(pc, self.pace, lambda b: pair_item(prm, b, af, cf, xo, xi, zero, hdr, dq, mm, ws, st, h, *extra), bf)

        def pair_item(prm: ScratchpadParameter | None, bf: Input, af: ObjectFifoHandle, cf: ObjectFifoHandle,
                      xo: ObjectFifoHandle, xi: ObjectFifoHandle, zero: Kernel, hdr: Kernel, dq: Kernel, mm: Kernel,
                      ws: Buffer, st: Buffer, h: int, *extra: Kernel | Buffer) -> None:
            for _ in self._chunk_passes(prm, step=parts):  # token chunks x passes
                c = cf.acquire(1)
                for part in range_(parts) if parts > 1 else (0,):  # (one copy of a pass's loops)
                    pass_fn(bf, af, xo, xi, zero, hdr, dq, mm, ws, st, h, c, part, *extra)
                cf.release(1)

        def pass_fn(bf: Input, af: ObjectFifoHandle, xo: ObjectFifoHandle, xi: ObjectFifoHandle, zero: Kernel,
                    hdr: Kernel, dq: Kernel, mm: Kernel, ws: Buffer, st: Buffer, h: int, c: Val, part: Val | int,
                    *extra: Kernel | Buffer) -> None:
            acc = extra[1] if silu or dual else c
            zero(acc)
            # (the tail: its first super-blocks; ``ptail``: a pass pair's second part, the odd row tiles, the others)
            s0 = (part * self.tail if self.ptail and self.tail else
                  self.tail * max(self.pt_part, 0))
            for sbs in DP.k_chunks(self.n_full, self.nsb, tail=self.tail, first=s0):
                chunk_fn(bf, af, xo, xi, hdr, dq, mm, ws, st, h, acc, sbs, *extra)
            if silu:  # (gelu: the table copies; silu: the kernel's opaque runtime zero)
                DP.kernel(extra[0])(acc, c, st, *(extra[2:4] if gelu else (0,)), *([part] if parts == 2 else []))
            elif dual:
                DP.kernel(extra[0])(acc, c, extra[2], extra[3], part)

        def chunk_fn(bf: Input, af: ObjectFifoHandle, xo: ObjectFifoHandle, xi: ObjectFifoHandle, hdr: Kernel,
                     dq: Kernel, mm: Kernel, ws: Buffer, st: Buffer, h: int, acc: Buffer | Val, sbs: Iterator[Val],
                     *extra: Kernel | Buffer) -> None:  # a K chunk's super-blocks sbs
            for pl in range(planes):  # header planes, kts k-tile slots per L1 object (this half's tiles)
                for kt in range_(4 // kts):
                    b = bf.acquire(1)
                    for j in range(kts):
                        hdr(b, st if q4k else ws, *([] if q4k else [pl]), kts * kt + j)
                    bf.release(1)
            if q4k:
                DP.kernel(extra[-1])(st, ws)
            for sb in sbs:
                for kt in range_(4 // kts):
                    b = bf.acquire(1)
                    x = xo.acquire(1)
                    dq(b, ws, x, sb, kts * kt)
                    # (the partner may read x now; this core keeps reading it: the FIFO hands the object back
                    # for the next object but one, after the partner's release)
                    xo.release(1)
                    bf.release(1)
                    y = xi.acquire(1)
                    for j in range(kts):
                        a = af.acquire(1)
                        # (the C tiles acc and st in turn: an even count per chunk)
                        mm(a, x, y, acc, st, h, kts * kt + j)
                        af.release(1)
                    xi.release(1)

        workers = []
        prm = self._mc_prm()
        pcs = self._pace_args()
        for row in range(ROWS):
            for c in range(COLS):
                pc = pcs.get((c, row + 2))
                st = Buffer(st_ty, name=f"gq_st_{c}_{row}")
                extra = ([k_silu, Buffer(acc_ty, name=f"gq_acc_{c}_{row}")] if self.silu or dual else
                         [k_pairs, Buffer(acc_ty, name=f"gq_acc_{c}_{row}")] if self.c_pairs else [])
                if gelu:  # (extra[2:4]; Q4_K's header expansion stays last)
                    extra += [Buffer(lut_ty, name=f"gq_{key}_{c}_{row}", initial_value=kmath.TABLES[self.act].table_words())
                              for key in ("lut", "lutb")]
                if k_hdr2 is not None:
                    extra.append(k_hdr2)
                if pair:
                    h = row % 2
                    ws = Buffer(ws_ty, name=f"gq_ws_{c}_{row}")
                    args = [pc, prm, b_halves[c][h].cons(), a_l1[row][c].cons(), c_l1[row][c].prod(),
                            x_f[c, row].prod(), x_f[c, row ^ 1].cons(), k_zero, k_hdr, k_dq, k_mm, ws, st, h, *extra]
                    workers.append(Worker(pair_fn, args, tile=Tile(c, row + 2), stack_size=2048))
                    continue
                workers.append(Worker(core_fn, [pc, prm, b_l1[c].cons(), a_l1[row][c].cons(), c_l1[row][c].prod(), k_zero, k_mm,
                                                 st, *extra],
                                      tile=Tile(c, row + 2), stack_size=2048))

        module = DP.resolve(self, workers, (a_l3, b_l3, c_l3), ROWS)
        # the L1 budget / pinned layout describe these buffers
        actual = {"A": A_l1_ty.nbytes, "B": B_l1_ty.nbytes, "C": C_l1_ty.nbytes, "acc": acc_ty.nbytes,
                  "st": st_ty.nbytes, **({"ws": ws_ty.nbytes, "X": X_ty.nbytes} if pair else {}),
                  "lut": lut_ty.nbytes, "lutb": lut_ty.nbytes}
        assert actual == {k: b for k, (_, b) in bufs.items()}, (actual, bufs)
        layout = self._l1_layout()
        if layout is not None:
            DP.pin(module, layout, "gq", {"A1": "A", "B1": "B", "C1": "C", "X": "X"})
        return module


expose(GemmQOperator, Geometry, "geo")

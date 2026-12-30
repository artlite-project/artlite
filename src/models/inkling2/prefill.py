"""The prefill of an Inkling 2 model: a prompt chunk of T tokens through the visits on the decode overlay's buffers
(``overlay.InklingOverlay``: the weight image, the visits' KV caches, raw rings and history windows), so that the decode
continues from what the chunk leaves; the prompt's last token's logits come from the last row of the states that the
output mixes (``final``; ``InklingOverlay.logits_of``).

The residual stream (token rows, the prefill's buffers): E (the normed embedding, bf16: the host writes it), P (the
prelude's output), M0 / X0 and M1 / X1 (a pass's mid-core block state and output, fp32: the next pass's bank,
alternating; the coda's cur the M of the pass that is not the last's). A visit's states for its mixes are the block
states before it and cur (``ref.Model.walk``'s order of buffers: a block visit's input becomes a block state, its output
starts a new cur; a pass restarts from P and the prelude's blocks).

The depth mixes read a finished state (a block visit's input: E and every block state) as bf16 rows, half the bytes of the
DDR, which binds them; the banks read M and X as fp32. E is bf16 from the start. Every other state gets a bf16 copy
(``_fin``) at the start of the block visit that ends it, from a mix of that state alone: s / rms(s), which a later mix
takes as s, since it norms its states itself. P is copied once a chunk, to a buffer of its own. The copies of the passes'
states lie in P's fp32 rows (``P_SLOTS``), which nothing reads by then (the drafter's taps of P come before: asserted).

The temporaries that are never alive at once share one buffer (TMP, ``POOLS``): the experts' outputs (EY: within
a visit's MoE, after its gathered norm), a visit's attention side (its inputs' rows and panels, the GEMMs' outputs, the
attention's, the controllers'; dead once the gathered norm read the FFN's input), the drafter's (at the chunk's end) and
a pass's partial scores (PS: within the coefficients' items, before the pass's first visit writes a pooled buffer).
Not the buffers the host writes before or during the chunk (FCS, DS) or reads while it writes another (XF). A pooled
buffer's stale rows can hold any bits: the combine's padding tokens read a row of the chunk's own experts
(``moe.InkMoE.host_streams``).

A chunk of n valid tokens in a larger size: the items that work on some of its rows run only up to R, n rounded up to the
prep's part (``_program_key``: a program per size and R; an item's rows are its slices', ``_Slice``). The items over the
whole chunk run over all T rows, the rows from R on holding whatever the buffers did: every operator works row by row
or looks back only (the post convs, the causal attention), so those rows reach no valid one; no K / V record is written
for them (the preps that would are not run), and the caches past R keep what they held.

Per visit v of physical layer L (``prefill.ink_stream``, ``prefill.attn``, ``prefill.gemm``), in sub-chunks of ``SUB``
tokens where the operator works row by row (the mixes, norms, blends and gates: in items of ``ROW_T`` in chunks of its
multiples; the router: one item over the chunk; the q / k / v / o projections and the controllers' downs of a chunk of
several sub-chunks: one item over the chunk each, ``_whole_plans``, o's weights then resident in the memtile where that
is faster; the BFP16 blocks of a few heads each, the sinks' and the taps' deltas', in passes of 32 rows, the downs in
passes of 16):

- the attention inputs: visit 0 its embedding rows (E); else the depth mix of its states with the layer's query
  (1, a full layer 3: x_q, x_k, x_v, one item that reads the states once; ``InkMixOperator``) -> XM rows; a loop visit
  after the first pass: its four messages (the mixes of the bank with the message queries of q, k, v, ffn;
  ``InkMessageOperator``) -> MS rows and, over their rms, MP panels; per stream s (q, k, v) the controller's down halves
  (the mix's norm without weights -> XN0 panels, once where the three streams share it, the GEMMs d<s>a / d<s>b -> GA /
  GB, fp32 panels), the blend (``InkBlendOperator``) -> XC rows. The bank does not change within a pass: the messages'
  coefficients CF of every visit are made once, before the pass's first visit (``InkScoreOperator``, ``InkCoefOperator``);
- the norms (the layer's attention norms; ``PrefillNormOperator``) -> XN panels, the q / k / v GEMMs -> GQ / GK / GV;
- the prep (``prefill.attn.ink.InkPrepOperator``: QS, the visit's records, its raw ring; in parts of up to 512 tokens), the
  attention (``prefill.attn.InkGroupAttnOperator``: the chunk in one item, after every prep part) -> A, the gate
  (``InkGateOperator``), o -> Y;
- the post conv and the residual (``InkResidOperator``: the chunk's rows at once, the visit's history window 0);
- the FFN: the FFN mix (its states and cur after the attention; a loop visit's controller of the stream "ffn") -> XM0
  (XC0), its norm -> XR (hi + lo panels: the router's x), the MoE (``moe.InkMoE``: the router, then a piece with the
  gathered norm, the host's routing before it, and one from the experts on, whose host step runs while the gathered norm
  does) -> DL, the FFN's post conv into cur (history window 1).

With a DSpark drafter (``dspark``: ``dspark.DSparkOverlay``) the chunk also writes the drafter's records of its
positions into the drafter's caches (DKV), from its GEMMs on the drafter's image (DW). Its taps (the visits whose input
residual feeds it, ``cfg.taps``): the state that holds cur when such a visit starts, which holds it until the visit's
attention residual writes it: a host step there copies it while the NPU runs the visit's attention (a piece of the
program starts at the visit, so that the state is complete, and at the residual, which waits for the copy: ``run``); its
final normed states: an item at the chunk's end mixes the last visit's states into XF (the output's mix). A host step
after it mixes the taps per drafter layer (``DSparkOverlay.alpha``; XF normed by ``output_norm``) into FMX (bf16 rows,
per layer: ``_native.tap_mix``); then per drafter layer its mix normed by its ``ctx_norm`` (DXN panels), its ikv GEMMs
(DG) and the K / V prep (``prefill.attn.PrepOperator``: K normed by ``attn_k_ctx_norm``, rotated by the chunk's cos /
sin rows FCS; its queries unused: DQS a sink) into the layer's cache: the records the drafter's injections would write (a
32K prompt's 8192 injections as decode steps took 7.8 s). ``last_tap``: the last position's taps (taps + 1, hidden) fp32
(the drafter's next round reads its mix).

A chunk leaves a checkpoint's state at positions inside it too (``save_at`` -> ``saved``; ``can_save``). The caches'
records of the positions before g are those a chunk ending at g writes, the rings' groups of g's windows are still
there: only the convs' state (raw K / V rings, history windows) is the chunk's last position's. At each visit's second
host step (the NPU in the gathered norm: the copies cost it nothing) its raw K / V rows and its attention's post conv
inputs before g are still in GK, GV and Y, and the previous visit's FFN delta in DL: ``_save_rows`` copies them into the
layouts of ``InklingOverlay``'s state.
"""

import collections
import functools
import itertools
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Protocol, Self

import numpy as np
from ml_dtypes import bfloat16

from artlite import _native
from artlite.gguf_model import tensor_f32
from artlite.model_config import InklingConfig
from artlite.moe.expert_gemm import CHUNK
from artlite.operators.base import ArtcOperator
from artlite.operators.design import COLS
from artlite.operators.util import arg_bytes, rup
from artlite.prefill import attn as PA
from artlite.prefill import gemm as PG
from artlite.prefill.attn.ink import RING_BYTES, InkPrepOperator, ink_shape
from artlite.prefill.attn.shape import P_CS, P_DKV, P_DKVR
from artlite.prefill.chunks import CHUNK_T, ChunkPrefill, heads_ref, positions_bound
from artlite.prefill.ink_stream import (
    CF_ROW,
    PS_BLOCK,
    InkBlendOperator,
    InkCoefOperator,
    InkGateOperator,
    InkMessageOperator,
    InkMixOperator,
    InkResidOperator,
    InkScoreOperator,
    coef_offset,
)
from artlite.prefill.norm import PrefillNormOperator

from .dspark import DSparkOverlay
from .moe import InkMoE
from .overlay import HIST_ROWS, KV_PAD, RING, InklingOverlay

# tokens per sub-chunk: the T of the messages and of the drafter's GEMMs and preps (the router, the q / k / v / o GEMMs
# and the controllers' downs of a larger chunk run at its T, ``_whole_plans``)
SUB = 256
ROW_T = 1024  # tokens per item of the mixes, norms, blends and gates in chunks of its multiples (``_row_t``)
# (o's GEMM over a chunk keeps its weights resident in the memtile where that form's estimate is below 1.1x the streamed
# one's, ``planar.planar_gemm``: measured per visit, resident against streamed, 0.72 / 0.68 ms at T = 1024, 1.23 / 1.34 at 2048,
# 2.14 / 2.50 at 4096, 4.03 / 4.79 at 8192; estimated 0.78 / 0.66, 1.41 / 1.34, 2.52 / 2.50, 4.73 / 4.84)
O_RES = 1.1
# (TMP's groups of buffers, each group from TMP's start: the experts' outputs, a visit's attention side, the drafter's, the
# partial scores of a pass's messages)
POOLS = (("EY",),
         ("XM0", "XM1", "XM2", "MS", "MP", "XC0", "XC1", "XC2", "XN0", "XN1", "XN2", "GA", "GB", "GQ", "GK",
          "GV", "A", "Y", "XR"),
         ("FMX", "DXN", "DG", "DQS"), ("PS",))
EMB = "E"  # (the normed embedding's buffer: finished from the start, ``_fin``)
# (the fp32 rows of P that a finished pass state's bf16 copy takes, in halves: one pass's M at a time, the coda's X)
P_SLOTS = {"M0": 0, "M1": 0, "X0": 1, "X1": 1}
SMALL = (64, 128)  # chunk sizes with dedicated operators
# chunk sizes (the experts' weights once per chunk: a chunk of 8192 tokens moves 0.61 of a 2048-token one's expert chunks
# per token, its experts' rows 82% valid)
SIZES = SMALL + tuple(range(SUB, 1024 + 1, SUB)) + (1536, 2048, 4096, 6144, 8192)
PREP_T = 512  # tokens of a prep item at most (its chained fills)
CG = 64  # positions of a cache group (the overlay's ``pg``)
RAW_ROWS = 8  # rows of a raw K / V ring (position % 8)
CTL = ("q", "k", "v")  # a loop visit's controlled attention streams
# the time model (``_visit_terms``: per visit the count of each constant of TIME, a chunk of n valid tokens), fitted to
# chunks of 64 .. 8192 tokens at p0 0 (within 4%) and of 64 .. 2048 at 768 .. 30720 (within 5%; Strix Halo): a
# ConfigureOp; per sub-chunk of the chunk a visit's items over the whole chunk (its GEMMs, post convs) and a loop
# visit's (its downs); per sub-chunk of its R rows (``_program_key``) the row items (mixes, norms, prep, gate) and a loop
# visit's (messages, blends, norms); the attention operator's own estimate (seconds); the experts per expert chunk of
# the busiest column; per valid token the gathered norm, the combine and the host's routing (and per visit its fixed
# part)
TIME = {"CFG_S": 0.07e-3, "SUB_S": 0.83e-3, "CTL_S": 0.38e-3, "ROW_S": 0.4e-3, "CTL_ROW_S": 1.39e-3, "ATTN_S": 0.91,
        "CHUNK_S": 0.725e-3, "TOK_S": 0.95e-6, "ROUTE_S": 1.2e-3}
# the experts of a visit that n consecutive essay tokens hit, of 128 with 8 a token (routing is far from independent
# tokens': llama.cpp's to 8 tokens, the NPU's from 16 on; between them interpolated in log n)
HIT_N = (1, 2, 3, 4, 6, 8, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
HIT = (8.0, 12.5, 16.1, 19.3, 24.5, 28.9, 42.3, 71.3, 81.2, 93.6, 102.2, 108.4, 115.4, 119.4, 122.6)
# a decode step of 1 .. 4 tokens (seconds, position 0; measured), and what each cached position adds to it
STEP_S, STEP_POS_S = (0.0743, 0.0961, 0.1192, 0.128), 0.35e-6


def _written(plan: PG.PhasePlan) -> list[list[int]]:
    """What a plan's GEMMs write: [matrix offset, N, column of the array, first output column, end] in order, runs that
    touch joined."""
    out: list[list[int]] = []
    for *key, a, b in sorted([g.w_off, g.op.N, c, s, s + g.op.geo.n_out] for g in plan.gemms
                             for c, starts in enumerate(g.op.out_cols) for s in starts):
        if out and out[-1][:3] == key and a <= out[-1][4]:
            out[-1][4] = max(out[-1][4], b)
        else:
            out.append([*key, a, b])
    return out


def _fin(state: str) -> str:
    """The buffer of a finished state's bf16 rows (module docstring): E's own, another state's copy."""
    return state if state == EMB else f"{state}_b"


class _Slice(str):
    """A buffer slice of a runlist item that starts at row ``first`` of the chunk: an item with one at a row past the
    chunk's valid ones does no work a token reads (``InklingPrefill._program_key``)."""

    first: int

    def __new__(cls, name: str, first: int) -> Self:
        out = super().__new__(cls, name)
        out.first = first
        return out


class _Tok(Protocol):
    """A token buffer's slice from its row of sub-chunk (or row item) j for an operator's argument i
    (``InklingPrefill._runlist_of``'s; ``row``: bytes per token, ``extra``: bytes past that row)."""

    def __call__(self, buf: str, j: int, op: ArtcOperator, *, i: int, row: int = 0, extra: int = 0) -> str: ...


class InklingPrefill(ChunkPrefill):
    """The prefill of an overlay's visits in chunks of the sizes ``CHUNKS`` (module docstring); ``run`` runs one.
    ``dspark``: the drafter whose records the chunks write (its local layers' ring: ``ring``'s, its caches
    ``DRAFTER_PAD`` positions of padding)."""

    SUB, SMALL, MAX_T, NAME, KV_PAD = SUB, SMALL, SIZES[-1], "inkling_prefill", KV_PAD
    # (the drafter's caches' padding: a chunk's last sub-chunk's slice starts MAX_T - SUB positions past its layer's
    # cache, and its prep's KV argument reaches SUB - SIZES[0] positions further, ``_drafter_ops``)
    DRAFTER_PAD = SIZES[-1] - SIZES[0]
    MIN_TOKENS = 3  # (the post convs' windows: the chunk's last 3 valid tokens' inputs)
    # (a chunk's pieces take 21 MB a parity with 64 tokens, 34 with 1024, 130 with 8192; they are assembled while the long
    # pieces run: a chunk of 1024 tokens takes 14 ms less with its pieces kept, of 4096 or more as long)
    PIECES_KEPT = 128 << 20
    CHUNKS = SIZES
    HALTS = True  # (an 8192-token chunk: ~7 s; its host steps come once a visit at least)

    def __init__(self, overlay: InklingOverlay, *, dspark: DSparkOverlay | None = None):
        ov = overlay
        assert not dspark or ov.layers == list(range(len(overlay.cfg.visits))), "a drafter: the whole model"
        super().__init__(overlay, tuple(t for t in self.CHUNKS if t % ov.pg == 0))
        cfg = self.cfg
        self.ds = dspark
        self.taps = tuple(dspark.cfg.taps[:-1]) if dspark is not None else ()
        self.last_tap: np.ndarray | None = None  # (the last chunk's: module docstring)
        # (the last chunk's copies for a checkpoint at each position of ``save_at``: the convs' state,
        # ``InklingOverlay._conv_regions``' order, and with a drafter the taps of the position before it)
        self.saved: dict[int, tuple[list[np.ndarray], np.ndarray | None]] = {}
        self.layers = list(ov.layers)  # (the visits: ``ChunkPrefill``'s layers)
        self.kv_layers = list(self.layers)
        self.vis = {v: cfg.visits[v] for v in self.layers}
        self.shape = ink_shape(ov.T)
        assert ov.kp == self.shape.kp, "the caches' K precision"
        self.group = self.shape.pg
        self.guard = PA.mode.swa_groups(cfg.sliding_window, self.shape.pg)
        self.wrap = ov.kinds[0].wrap  # (the sliding-window caches' ring: a chunk within one turn of it, ``fits``)
        # (the operators' caches and tau table: ``ArgSpec.bound``)
        self.pos_bound = positions_bound(ov.max_positions, self.cfg.max_position_embeddings)
        assert self.guard == ov.guard and self.shape.pg == ov.pg == CG, (self.guard, self.shape.pg)
        self.walk = self._walk()
        # (a tap reads its visit's cur as fp32 rows: never E, nor P once a pass's copy lies in its rows, ``P_SLOTS``)
        over = min((v for v, w in self.walk.items() if cfg.visits[v].block and w.cur in P_SLOTS), default=len(cfg.visits))
        assert all(self.walk[v].cur != EMB and (self.walk[v].cur != "P" or v < over) for v in self.taps), self.taps
        self._gemms: dict = {}
        # (per program, ``_program_key``, items of its runlist: ``starts`` its visits' first ones and its end; ``marks`` per
        # visit (visit, the item its MoE's first host step precedes, XF); ``resids`` per visit its attention's residual;
        # ``drafter`` the drafter's first one, its host step's)
        self._at: dict[int | tuple, SimpleNamespace] = {}
        self.moe = InkMoE(self.img, layers=sorted({self.vis[v].layer for v in self.layers}), sizes=self.sizes, sub=SUB,
                          eps=cfg.rms_norm_eps)
        self.sz = {t: self._size_ops(t) for t in sorted({self._t(T) for T in self.sizes})}
        self.row_ops = {t: self._row_ops(t) for t in sorted({self._row_t(T) for T in self.sizes})}
        self.kinds = sorted({x.kind for x in self.vis.values()})
        # (per kind and size the items of a chunk at position 0, first True, and of the others)
        self.attn = {(k, T, z): self._attn(k, T, first=z) for k in self.kinds for T in self.sizes for z in (False, True)}
        self.preps = {(k, T): self._preps(k, T) for k in self.kinds for T in self.sizes}
        self.resid = {(T, b): InkResidOperator(T=T, block=b, y_pitch=COLS * self.sz[self._t(T)].d_pitch,
                                               y_col=self.sz[self._t(T)].d_pitch, hist_rows=HIST_ROWS)
                      for T in self.sizes for b in (False, True)}
        # (the FFN's: its delta DL as rows)
        self.fresid = {T: InkResidOperator(T=T, block=False, y_pitch=self.H, y_col=self.H // COLS, hist_rows=HIST_ROWS)
                       for T in self.sizes}
        if dspark is not None:
            ds = dspark
            # (its K has another precision than the model's: groups of another size, ``P_DKV``, ``P_DKVR``)
            self.dshape = PA.Shape(hd=ds.hd, qh=2, kp=ds.kp, a_bytes=ds.T)
            assert self.dshape.pg == ds.pg == self.shape.pg, (self.dshape.pg, ds.pg)
            assert ds.kinds[0].wrap == self.wrap and ds.pad >= self.MAX_T - min(self.sizes), (ds.kinds[0].wrap, ds.pad)
            self.dsz = {t: self._drafter_ops(t) for t in self.sz}
        self._rows()
        self._library()

    # ------------------------------------------------------------------
    # The visits' states
    # ------------------------------------------------------------------

    def _walk(self) -> dict[int, SimpleNamespace]:
        """Per visit its states' buffers (``ref.Model.walk``): ``blocks`` (the block states before it), ``cur``, ``new``
        (a block visit's output state), ``bank`` (a pass after the first: the previous pass's [M, X])."""
        cfg = self.cfg
        cur, blocks, out = EMB, [], {}
        prelude: tuple[str | None, list[str]] | None = None
        mid = cfg.core_start + cfg.block_size
        for v, x in enumerate(cfg.visits):
            bank = None
            if x.loop >= 0 and x.layer == cfg.core_start:
                if x.loop == 0:
                    prelude = cur, list(blocks)
                else:
                    w = (x.loop - 1) % 2
                    bank = [f"M{w}", f"X{w}"]
                    assert prelude is not None  # (pass 0's first visit set it)
                    cur, blocks = prelude[0], list(prelude[1])
            if x.loop >= 1:
                bank = [f"M{(x.loop - 1) % 2}", f"X{(x.loop - 1) % 2}"]
            new = None
            if x.block:  # (the coda's: the pass buffers that the last pass did not use)
                new = "P" if x.layer == 0 else f"M{x.loop % 2}" if x.layer == cfg.core_start else \
                    f"X{x.loop % 2}" if x.layer == mid else f"M{cfg.passes % 2}" if cfg.passes else "CD"
            out[v] = SimpleNamespace(blocks=list(blocks), cur=cur, new=new, bank=bank)
            if x.block:
                blocks.append(cur)
                cur = new
        self.final = blocks + [cur]  # (the output's mix: the last visit's states)
        return out

    # ------------------------------------------------------------------
    # The operators
    # ------------------------------------------------------------------

    @staticmethod
    def _t(T: int) -> int:
        return min(T, SUB)

    @classmethod
    def _row_t(cls, T: int) -> int:
        """Tokens of a mix's, norm's, blend's or gate's item in a chunk of T: ``ROW_T`` where it divides T, else the
        sub-chunk's. Per 1024 tokens one item against four: a mix of two fp32 states 348 us against 376, a norm 111
        against 158, the router's 160 against 256, a blend 274 against 356, a gate 190 against 255 (at 256 tokens the
        items' starts hide the kernels)."""
        return ROW_T if T % ROW_T == 0 else cls._t(T)

    def _attn(self, kind: str, T: int, *, first: bool) -> PA.InkGroupAttnOperator:
        """The attention of a kind over a chunk of T tokens: sliding-window caches after their guard; full ones read 16
        groups before group 0 (the near part's, skipped there: the argument starts that far before the cache, ``_kv``)."""
        ov = self.ov
        layer = next(v for v in self.layers if self.vis[v].kind == kind)
        swa = kind == "swa"
        return PA.InkGroupAttnOperator(T=T, shape=self.shape, kv_bytes=ov.kv_bytes(layer, self.pos_bound), first=first,
                                       kv_pad=self._kv_pad(kind), sub=self._pt(T), swa=self.cfg.sliding_window if swa else 0,
                                       wrap=self.wrap if swa else 0, t_param=CHUNK_T, periodic=True)

    def _more_runlists(self) -> dict[tuple[str, int], list[tuple]]:
        """Per size the runlist of a chunk at position 0: its attentions stream no cache group before it."""
        swap = {id(self.attn[(k, T, False)]): self.attn[(k, T, True)] for k in self.kinds for T in self.sizes}
        self._at |= {("first", T): self._at[T] for T in self.sizes}
        return {("first", T): [(swap.get(id(op), op), *bufs) for op, *bufs in self.runlists[T]] for T in self.sizes}

    def _chunk_key(self, T: int, p0: int) -> int | tuple[str, int]:
        return T if p0 else ("first", T)

    @staticmethod
    def _pt(T: int) -> int:
        """Tokens of a chunk's prep part: the chunk up to ``PREP_T``, else ``PREP_T`` (768: half of it)."""
        return T if T <= PREP_T else PREP_T if T % PREP_T == 0 else T // 2

    def _preps(self, kind: str, T: int) -> list[InkPrepOperator]:
        """The prep of a kind over a chunk of T tokens: one item up to ``PREP_T`` tokens, else parts (``_pt``)."""
        pt = self._pt(T)
        assert pt <= PREP_T and pt % self.shape.pg == 0, T
        v = next(v for v in self.layers if self.vis[v].kind == kind)
        plans, ov = self.sz[self._t(T)].plans, self.ov
        L = self.vis[v].layer
        return [InkPrepOperator(T=pt, shape=self.shape, lq=plans[(L, "q")].layout, lk=plans[(L, "k")].layout,
                                lv=plans[(L, "v")].layout, full=kind == "full", kv_bytes=ov.kv_bytes(v, self.pos_bound),
                                tau_positions=self.pos_bound + self.MAX_T, kv_pad=self._kv_pad(kind),
                                eps=self.cfg.rms_norm_eps, kv0=self.guard * self.shape.group, part=k,
                                wrap=self.wrap if kind == "swa" else 0)
                for k in range(T // pt)]

    def _kv_pad(self, kind: str) -> int:
        """Bytes the attention's and the prep's KV arguments of a kind reach past a visit's caches: the overlay's
        padding, plus ``kv0`` for a full visit, whose argument starts that far before its cache (``_kv``). All chunk
        sizes share P_KV / P_KVR, whose bounds are the tightest over their operators: with this padding every
        operator's bound reaches the caches' last group."""
        s = self.shape
        return KV_PAD // s.pg * s.group + (self.guard * s.group if kind == "full" else 0)

    def _size_ops(self, t: int) -> SimpleNamespace:
        """The operators of sub-chunks of t tokens: the GEMM plans, the messages'."""
        img = self.img
        dp = PG.d_pitch(img, t)
        plans = {}
        for v in self.layers:
            L = self.vis[v].layer
            names = ["q", "k", "v", "o"] + ([f"d{s}{h}" for s in self.ctl for h in "ab"] if self.vis[v].messages else [])
            for n in names:
                if (L, n) not in plans:
                    plans[(L, n)] = PG.plan_phase(img, img.region(L, n), t, pitch=dp if n == "o" else 0, ops=self._gemms,
                                                  short=n != "o", panels=n[0] == "d")
        loop = any(self.vis[v].messages for v in self.layers)
        return SimpleNamespace(
            plans=plans, whole=self._whole_plans(t, plans, dp), d_pitch=dp,
            score=InkScoreOperator(T=t) if loop else None, coef=InkCoefOperator(T=t) if loop else None,
            message=InkMessageOperator(T=t) if loop else None)

    def _whole_plans(self, t: int, plans: dict[tuple[int, str], PG.PhasePlan], dp: int
                     ) -> dict[tuple[int, int, str], PG.PhasePlan]:
        """The projections and downs of each chunk size T of several sub-chunks of t, planned at T: one item over the
        chunk each (``_gemm_items``), o's weights resident where that is faster (``planar.planar_gemm``: per visit at
        T = 4096 q 8.66 -> 7.93 ms, k and v 1.60 -> 1.18, o 2.97 -> 2.14 against items of ``SUB`` tokens, a down 0.56
        -> 0.29). q's passes there hold two tail groups (``plan_phase``'s ``two_groups``; q 7.63 -> 5.90 ms): its A
        strips stream half as often. k's and v's, one block of 16 row tiles, gain nothing from it (1.16 -> 1.19 ms: 9
        fill BDs for 3, so one token chunk's fills in flight instead of two). Keyed (T, L, projection); each at its
        sub-chunks' output layout."""
        out: dict[tuple[int, int, str], PG.PhasePlan] = {}
        if t != SUB:
            return out
        img = self.img
        for T in (T for T in self.sizes if T > t):
            for (L, n), p in plans.items():
                wp = PG.plan_phase(img, img.region(L, n), T, ops=self._gemms, layout=p.layout, layout_T=t,
                                   pitch=dp if n == "o" else 0, w_res=n == "o", res_margin=O_RES, mc_param=CHUNK_T,
                                   mc_unit=1, short=n != "o", two_groups=n == "q", panels=n[0] == "d")
                if _written(wp) == _written(p):
                    out[(T, L, n)] = wp
        return out

    def _gemm_items(self, T: int, L: int, name: str, *, tok: _Tok, a: str, c: str, row: int = 0,
                    extra: int = 0) -> list[tuple]:
        """Layer L's GEMMs of projection ``name`` over a chunk of T: one item each over the chunk where it has a plan at
        T (``_whole_plans``), else one per sub-chunk; ``a`` / ``c``: the input's and output's buffers (``extra``: the
        input from that byte on; ``row``: the output's bytes per token, default ``rb``'s)."""
        t = self._t(T)
        o = self.sz[t]
        wp = o.whole.get((T, L, name))
        gemms, S = (wp.gemms, 1) if wp is not None else (o.plans[(L, name)].gemms, T // t)
        return [(g.op, tok(a, jj, g.op, i=0, extra=extra), self._w(g), tok(c, jj, g.op, i=2, row=row))
                for g in gemms for jj in range(S)]

    def _row_ops(self, t: int) -> SimpleNamespace:
        """The mixes (``mix(n, fin, Q)``: of n states, the first fin finished, with Q queries; one operator each, made at
        its first use), the norms (``norm1`` the controllers', ``norm_lo`` the router's, ``dnorm`` the drafter's mixes'),
        the controllers' blends and the gates of items of t tokens (``T``)."""
        H, plans = self.H, self.sz[self._t(t)].plans
        lq = plans[(self.vis[self.layers[0]].layer, "q")].layout
        loop = self._loop_layers()
        norm = functools.partial(PrefillNormOperator, T=t, add=False, E=H, cols=4 if t < SUB else COLS)
        eps, deps = self.cfg.rms_norm_eps, self.ds.cfg.rms_norm_eps if self.ds is not None else None
        plain = norm(eps=eps)

        @functools.cache
        def mix(n: int, fin: int, Q: int = 1) -> InkMixOperator:
            return InkMixOperator(T=t, n=n, H=H, Q=Q, fin=fin)

        return SimpleNamespace(
            T=t, mix=mix,
            norm=plain, norm1=norm(eps=InklingConfig.MIX_EPS), norm_lo=norm(eps=eps, lo=True),
            dnorm=None if deps is None else plain if deps == eps else norm(eps=deps),
            gate=InkGateOperator(T=t, lq_pitch=lq.pitch, gate_off=lq.off["gate"]),
            blend=InkBlendOperator(T=t, w_stride=self.img.region(loop[0], "ctl_q").col_stride // 2) if loop else None)

    @property
    def ctl(self) -> tuple[str, ...]:
        """A loop visit's controlled streams."""
        return (*CTL, "ffn")

    def _loop_layers(self) -> list[int]:
        """The physical layers of the visits with messages (next to each other in QR)."""
        return sorted({self.vis[v].layer for v in self.layers if self.vis[v].messages})

    def _drafter_ops(self, t: int) -> SimpleNamespace:
        """The drafter's operators of sub-chunks of t tokens (module docstring): per layer its ikv GEMMs and its K / V
        prep (one per cache kind)."""
        ds, dc = self.ds, self.ds.cfg
        plans = {L: PG.plan_phase(ds.image, ds.image.region(L, "ikv"), t, ops=self._gemms) for L in ds.layers}
        made: dict[tuple, PA.PrepOperator] = {}
        prep = {}
        for L in ds.layers:
            lay, kind = plans[L].layout, ds.kinds[ds.uses[L].kind]
            key = (lay.key, kind.guard, kind.wrap, ds.kv_bytes(L, self.pos_bound))
            if key not in made:  # (its queries read the K / V rows: QS is a sink; its KV argument reaches as far past
                # the cache as the smallest chunk's last group needs: all sizes share its two parameters, ``_kv_pad``)
                made[key] = PA.PrepOperator(T=t, shape=self.dshape, layout=PG.Layout(lay.pitch, {"q": 0, **lay.off}),
                                            kv_bytes=ds.kv_bytes(L, self.pos_bound), cs_positions=t,
                                            kv_pad=(t - min(self.sizes)) // self.dshape.pg * self.dshape.group,
                                            norm=True, eps=dc.rms_norm_eps, kv0=kind.guard * self.dshape.group,
                                            wrap=kind.wrap, kv_params=(P_DKV, P_DKVR))
            prep[L] = made[key]
        return SimpleNamespace(plans=plans, prep=prep)

    # ------------------------------------------------------------------
    # The runlists
    # ------------------------------------------------------------------

    def _rows(self) -> None:
        """Bytes per token of the chunk's buffers; the static buffers' layouts (``_bind``)."""
        H = self.H
        t = max(self.sz)
        o = self.sz[t]
        lq = next(p.layout for (_, n), p in o.plans.items() if n == "q")
        lk = max((p.layout for (_, n), p in o.plans.items() if n == "k"), key=lambda lay: lay.N)
        lv = max((p.layout for (_, n), p in o.plans.items() if n == "v"), key=lambda lay: lay.N)
        states = {n for w in self.walk.values() for n in (w.cur, w.new) if n} - {EMB}
        self.rb = {s: 4 * H for s in states}
        self.rb |= {_fin(s): 2 * H for w in self.walk.values() for s in w.blocks}  # (the finished states' bf16 rows)
        self.rb |= {"XM0": 2 * H, "XM1": 2 * H, "XM2": 2 * H, "MS": 2 * H, "MP": 9 * H // 8,
                    "XC0": 2 * H, "XC1": 2 * H, "XC2": 2 * H,
                    "XN0": 9 * H // 8, "XN1": 9 * H // 8, "XN2": 9 * H // 8,
                    "GQ": 2 * lq.N, "GK": 2 * lk.N, "GV": 2 * lv.N, "A": 9 * COLS * 3 * 128 // 8,
                    "Y": 2 * COLS * o.d_pitch, "QS": COLS * self.shape.tgu // 8}
        dl = next((p.layout for (_, n), p in o.plans.items() if n == "dqa"), None)
        if dl is not None:  # (GA, GB: panels, 8 tokens of them 8 rows' bytes)
            self.rb |= {"GA": 2 * dl.N, "GB": 2 * dl.N, "PS": COLS * 4 * PS_BLOCK // 8, "CF": 4 * CF_ROW}
        self.rb |= self.moe.rows()
        if self.taps:
            self.rb["XF"] = 2 * H
        # (a token buffer's rows: the largest chunk and the GEMMs' padding rows; a GEMM over a chunk writes whole MAC
        # tiles of them, ``_whole_plans``)
        self.n_rows = max([self.sizes[-1] + 64] + [arg_bytes(g.op, 2) // (2 * g.op.N)
                                                  for p in o.whole.values() for g in p.gemms])
        if self.ds is not None:  # (FMX: per drafter layer its mix's rows, bf16)
            self.rb |= {"DXN": 9 * H // 8, "DG": max(2 * p.layout.N for p in self.dsz[t].plans.values())}
            self.fmx_l = (self.sizes[-1] + 64) * 2 * H
        self._pool()
        # static: per physical layer its norm weights (NP: [attn or q, k, v inputs, ones, ffn] x H bf16), its queries (QR: the
        # attention's 3 rows (one used by a sliding-window layer), the FFN's, the 4 messages' x H fp32), its prep's PRM,
        # its E table (ET), its post convs' taps (TP: [2][COLS][4][C] bf16); TAU per position
        phys = sorted({x.layer for x in self.vis.values()})
        self.phys = {L: i for i, L in enumerate(phys)}
        prep = next(iter(self.preps.values()))[0]
        self.np_w, self.qr_w, self.prm_w = 5 * 2 * H, 8 * 4 * H, 2 * COLS * prep.prm_w
        self.e_w = 2 * next(iter(self.attn.values())).n_e
        self.tp_w = 2 * 2 * COLS * 4 * (H // COLS)

    def _pool(self) -> None:
        """Where the buffers that share a device buffer lie (``place``: name -> the device buffer, byte offset; module
        docstring): the pooled ones in TMP, each group of ``POOLS`` from TMP's start, a buffer 4 KB aligned at its largest
        (a token buffer: ``n_rows`` rows); the passes' copies in P's rows (``P_SLOTS``)."""
        size = {name: self.n_rows * r for name, r in self.rb.items()} | self.moe.fixed()
        size |= {name: 4 * size[name] for name in ("MS", "MP")}  # (the four streams' messages: [stream][token])
        if self.ds is not None:
            size |= {"FMX": len(self.ds.layers) * self.fmx_l,
                     "DQS": max(arg_bytes(pr, 2) for d in self.dsz.values() for pr in d.prep.values())}
        self.place = {_fin(s): ("P", i * self.n_rows * self.rb[_fin(s)]) for s, i in P_SLOTS.items() if _fin(s) in self.rb}
        self.pool_bytes = 0
        for group in POOLS:
            o = 0
            for name in (n for n in group if n in size):
                self.place[name] = "TMP", o
                o = rup(o + size[name], 4096)
            self.pool_bytes = max(self.pool_bytes, o)

    def _sl(self, buf: str, off: int, op: ArtcOperator, *, i: int) -> str:
        """(the slices of a buffer that lies in another: ``place``)"""
        buf, o = self._buf(buf)
        return ChunkPrefill._sl(buf, o + off, op, i=i)

    def _buf(self, name: str) -> tuple[str, int]:
        """A buffer's device buffer and byte offset (``place``)."""
        return self.place.get(name, (name, 0))

    def _np(self, L: int, j: int) -> str:
        o = self.phys[L] * self.np_w + j * 2 * self.H
        return f"NP[{o}:{o + 2 * self.H}]"

    def _qr(self, L: int, j: int, n: int = 1) -> str:
        """Layer L's queries j .. j + n - 1 of QR."""
        o = self.phys[L] * self.qr_w + j * 4 * self.H
        return f"QR[{o}:{o + n * 4 * self.H}]"

    def _prm(self, L: int, op: InkPrepOperator) -> str:
        o = self.phys[L] * self.prm_w
        return f"PRM[{o}:{o + arg_bytes(op, 4)}]"

    def _eb(self, L: int, op: PA.InkGroupAttnOperator) -> str:
        o = self.phys[L] * self.e_w
        return f"ET[{o}:{o + arg_bytes(op, 3)}]"

    def _tp(self, L: int, i: int, op: InkResidOperator) -> str:
        o = self.phys[L] * self.tp_w + i * self.tp_w // 2
        return f"TP[{o}:{o + arg_bytes(op, 2 if op.block else 3)}]"

    @staticmethod
    def _dw(g: PG.Gemm) -> str:
        """A drafter GEMM's weights: its tiles in the drafter's image."""
        return f"DW[{g.w_off}:{g.w_off + g.op.w_bytes}]"

    def _runlist(self, S: int) -> list[tuple]:
        return self._runlist_of(S * SUB)

    def _runlist_of(self, T: int, *, packed: bool = False, tree: bool = False) -> list[tuple]:
        assert not packed and not tree, "Inkling: no packed chunks"
        ov, sl = self.ov, self._sl
        t = self._t(T)
        S, o = T // t, self.sz[t]

        def tok(buf: str, j: int, op: ArtcOperator, *, i: int, row: int = 0, extra: int = 0, n: int = t) -> str:
            return _Slice(sl(buf, j * n * (row or self.rb[buf]) + extra, op, i=i), j * n)

        ro = self.row_ops[self._row_t(T)]
        # (the mixes', norms', blends' and gates' items: their operators, the items jj and their slices)
        r = SimpleNamespace(**vars(ro), items=range(T // ro.T), tok=functools.partial(tok, n=ro.T))

        rl: list[tuple] = []
        pts = self._at[T] = SimpleNamespace(starts=[], marks=[], resids={}, drafter=None)
        bank = None
        copied: set[str] = set()  # (the states whose bf16 copy is current)
        for v in self.layers:
            pts.starts.append(len(rl))
            x, w = self.vis[v], self.walk[v]
            L = x.layer
            if x.messages:
                if w.bank != bank:  # (a pass's first visit: the coefficients of all its messages)
                    bank = w.bank
                    rl += self._bank(o, S, tok, bank=bank)
                assert bank is not None  # (a visit with messages has a bank)
                m, c0 = o.message, coef_offset(self._loop_layers().index(L))
                rl += [(m, tok(bank[0], jj, m, i=0), tok(bank[1], jj, m, i=1), tok("CF", jj, m, i=2, extra=c0),
                        *(tok(b, jj, m, i=i + k, extra=k * T * self.rb[b]) for i, b in ((3, "MS"), (7, "MP"))
                          for k in range(4))) for jj in range(S)]
            full = x.kind == "full"
            if x.block:  # (cur is finished here: its copy, by a mix of it alone with any query, before the visit's mixes)
                if w.cur != EMB and w.cur not in copied:
                    cp = r.mix(1, 0)
                    rl += [(cp, r.tok(w.cur, jj, cp, i=0), self._qr(L, 0), r.tok(_fin(w.cur), jj, cp, i=2)) for jj in r.items]
                    copied.add(w.cur)
                copied.discard(w.new)  # (written by this visit)
            states = w.blocks + [w.cur]
            fin = len(states) - (not x.block)
            inputs = []  # (per stream: its rows' buffer, its norm weight's index)
            if not x.queries:  # (layer 0: the normed embedding itself)
                inputs = [(EMB, 0)]
            elif full and 2 <= len(states) <= 5:  # (one item for the three queries: the states read once)
                mx, names = self._mix_of(r, states, fin, Q=3)
                rl += [(mx, *(r.tok(s_, jj, mx, i=i) for i, s_ in enumerate(names)), self._qr(L, 0, 3),
                        *(r.tok(f"XM{j}", jj, mx, i=len(states) + 1 + j) for j in range(3))) for jj in r.items]
                inputs = [(f"XM{j}", j) for j in range(3)]
            else:
                for j in range(3 if full else 1):
                    mx, names = self._mix_of(r, states, fin)
                    rl += [(mx, *(r.tok(s_, jj, mx, i=i) for i, s_ in enumerate(names)), self._qr(L, j),
                            r.tok(f"XM{j}", jj, mx, i=len(states) + 1)) for jj in r.items]
                    inputs.append((f"XM{j}", j if full else 0))
            if x.messages:  # (per stream its message, the controller's down halves, the blend)
                inputs = [(self._control(rl, r, T, tok, v, s, inputs[si if full else 0][0], f"XC{si}",
                                         normed=si > 0 and not full), si if full else 0) for si, s in enumerate(CTL)]
            nm = r.norm
            for j, (src, ni) in enumerate(inputs):
                rl += [(nm, r.tok(src, jj, nm, i=0), self._np(L, ni), r.tok(f"XN{j}", jj, nm, i=2)) for jj in r.items]
            gr = {}  # (per GEMM output its rows' bytes: the visit's own layout)
            for n, g_buf in (("q", "GQ"), ("k", "GK"), ("v", "GV")):
                xn = f"XN{min('qkv'.index(n), len(inputs) - 1)}"
                gr[g_buf] = 2 * o.plans[(L, n)].layout.N
                rl += self._gemm_items(T, L, n, tok=tok, a=xn, c=g_buf, row=gr[g_buf])
            ring = f"KV[{ov.raw[v]}:{ov.raw[v] + COLS * RING_BYTES}]"
            for b, prep in enumerate(self.preps[(x.kind, T)]):  # (its parts in order: each reads the ring before it)
                pt = prep.T
                rl.append((prep, *(tok(b_, b, prep, i=i, row=gr[b_], n=pt) for i, b_ in enumerate(("GQ", "GK", "GV"))),
                           sl("TAU", 0, prep, i=3), self._prm(L, prep), tok("QS", b, prep, i=5, n=pt), self._kv(v, prep), ring,
                           sl("JUNK", 0, prep, i=8)))
            at = self.attn[(x.kind, T, False)]  # (after every prep part: the chunk's records)
            rl.append((at, sl("QS", 0, at, i=0), self._kv(v, at), sl("A", 0, at, i=2), self._eb(L, at)))
            gt = r.gate
            rl += [(gt, r.tok("A", jj, gt, i=0), r.tok("GQ", jj, gt, i=1, row=gr["GQ"]), r.tok("A", jj, gt, i=2))
                   for jj in r.items]
            rl += self._gemm_items(T, L, "o", tok=tok, a="A", c="Y")
            rs = self.resid[(T, bool(x.block))]
            hist = f"KV[{ov.hist[(v, 0)]}:{ov.hist[(v, 0)] + arg_bytes(rs, 2 if rs.block else 3)}]"
            dst = w.new if x.block else w.cur
            args = [sl("Y", 0, rs, i=0)] + ([] if rs.block else [sl(w.cur, 0, rs, i=1)])
            pts.resids[v] = len(rl)
            rl.append((rs, *args, self._tp(L, 0, rs), hist, sl(dst, 0, rs, i=len(args) + 2)))
            pts.marks.append(self._ffn(rl, r, tok, v, T))
        if self.taps:  # (the final states' mix: the drafter's last tap, normed on the host)
            mx, names = self._mix_of(r, self.final, len(self.final) - 1)
            rl += [(mx, *(r.tok(s_, jj, mx, i=i) for i, s_ in enumerate(names)), f"QO[0:{4 * self.H}]",
                    r.tok("XF", jj, mx, i=len(self.final) + 1)) for jj in r.items]
        if self.ds is not None:  # (after the host's mixes: ``_mix_taps``)
            pts.drafter = len(rl)
            rl += self._drafter_items(S, t, tok, r)
        pts.starts.append(len(rl))
        return rl

    @staticmethod
    def _mix_of(r: SimpleNamespace, states: list[str], fin: int, *, Q: int = 1) -> tuple[InkMixOperator, list[str]]:
        """The mix of ``states``, the first ``fin`` of them finished, with Q queries, and the buffers it reads them from."""
        return r.mix(len(states), fin, Q), [_fin(s) for s in states[:fin]] + states[fin:]

    def _bank(self, o: SimpleNamespace, S: int, tok: _Tok, *, bank: list[str]) -> list[tuple]:
        """The coefficients CF of a pass's messages from its bank (module docstring)."""
        q0 = self.phys[self._loop_layers()[0]] * self.qr_w + 4 * 4 * self.H  # (a layer's message queries: its rows 4 .. 7)
        q = f"QR[{q0}:{q0 + arg_bytes(o.score, 2)}]"
        return [(o.score, tok(bank[0], jj, o.score, i=0), tok(bank[1], jj, o.score, i=1), q, tok("PS", jj, o.score, i=3))
                for jj in range(S)] + [(o.coef, tok("PS", jj, o.coef, i=0), tok("CF", jj, o.coef, i=1)) for jj in range(S)]

    def _control(self, rl: list[tuple], r: SimpleNamespace, T: int, tok: _Tok, v: int, s: str, xs: str, out: str, *,
                 normed: bool = False) -> str:
        """Visit v's controller of stream s on the rows xs (the down halves, xs's on its norm without weights, the visit's
        message's on its panels, then the blend) into the rows ``out``; returns ``out``. ``normed``: XN0 already holds
        xs normed, from the visit's controller before (the streams of a sliding-window visit share their input)."""
        L, bl, nm = self.vis[v].layer, r.blend, r.norm1
        si = self.ctl.index(s)
        if not normed:  # (XN0: the visit's norms write it only after its controllers)
            rl += [(nm, r.tok(xs, jj, nm, i=0), self._np(L, 3), r.tok("XN0", jj, nm, i=2)) for jj in r.items]
        for h, src, x0 in (("a", "XN0", 0), ("b", "MP", si * T * self.rb["MP"])):  # (MP, MS: [stream][token])
            rl += self._gemm_items(T, L, f"d{s}{h}", tok=tok, a=src, c=f"G{h.upper()}", extra=x0)
        reg = self.img.region(L, f"ctl_{s}")
        wsl = f"W[{reg.offset}:{reg.offset + arg_bytes(bl, 4)}]"
        rl += [(bl, r.tok("GA", jj, bl, i=0), r.tok("GB", jj, bl, i=1), r.tok(xs, jj, bl, i=2),
                r.tok("MS", jj, bl, i=3, extra=si * T * self.rb["MS"]), wsl, r.tok(out, jj, bl, i=5)) for jj in r.items]
        return out

    def _ffn(self, rl: list[tuple], r: SimpleNamespace, tok: _Tok, v: int, T: int) -> tuple[int, int, str]:
        """Visit v's FFN (module docstring) after its attention's residual; returns its host steps' mark (the visit, the
        gathered norm's item, which the first one precedes and the second one follows, the FFN input's rows)."""
        x, w, sl = self.vis[v], self.walk[v], self._sl
        L = x.layer
        cur = w.new if x.block else w.cur  # (cur after the attention)
        states = w.blocks + ([w.cur] if x.block else []) + [cur]
        mx, names = self._mix_of(r, states, len(states) - 1)  # (all but cur)
        rl += [(mx, *(r.tok(s_, jj, mx, i=i) for i, s_ in enumerate(names)), self._qr(L, 3),
                r.tok("XM0", jj, mx, i=len(states) + 1)) for jj in r.items]
        xf = self._control(rl, r, T, tok, v, "ffn", "XM0", "XC0") if x.messages else "XM0"
        nm = r.norm_lo  # (the router's x as hi + lo panels)
        rl += [(nm, r.tok(xf, jj, nm, i=0), self._np(L, 4), r.tok("XR", jj, nm, i=2)) for jj in r.items]
        rp = self.moe.router(L, T)
        rl.append((rp.op, tok("XR", 0, rp.op, i=0), self._w(rp), tok("LG", 0, rp.op, i=2)))
        mark = (v, len(rl), xf)
        rl += self.moe.items(L, T, sl=lambda b, off, op, i: sl(b, off, op, i=i), norm=self._np(L, 4))
        rs = self.fresid[T]
        hist = f"KV[{self.ov.hist[(v, 1)]}:{self.ov.hist[(v, 1)] + arg_bytes(rs, 3)}]"
        rl.append((rs, sl("DL", 0, rs, i=0), sl(cur, 0, rs, i=1), self._tp(L, 1, rs), hist, sl(cur, 0, rs, i=4)))
        return mark

    def _drafter_items(self, S: int, t: int, tok: _Tok, r: SimpleNamespace) -> list[tuple]:
        """The drafter's records of a chunk of S sub-chunks of t (module docstring): per layer its mix normed (``r``: the
        row items), its ikv GEMMs, its prep into its cache (a sub-chunk's groups apart)."""
        ds, d, H = self.ds, self.dsz[t], self.H
        rl: list[tuple] = []
        for i, L in enumerate(ds.layers):
            nm, p, pr = r.dnorm, d.plans[L], d.prep[L]
            dg = 2 * p.layout.N
            rl += [(nm, r.tok("FMX", jj, nm, i=0, row=2 * H, extra=i * self.fmx_l),
                    f"DNP[{2 * H * i}:{2 * H * (i + 1)}]", r.tok("DXN", jj, nm, i=2)) for jj in r.items]
            rl += [(g.op, tok("DXN", jj, g.op, i=0), self._dw(g), tok("DG", jj, g.op, i=2, row=dg))
                   for g in p.gemms for jj in range(S)]
            nw = i * pr.nw_bytes(ds.hd)
            for jj in range(S):
                o = ds.kv_off[L] + jj * t // self.dshape.pg * self.dshape.group
                rl.append((pr, tok("DG", jj, pr, i=0, row=dg), self._sl("FCS", jj * t * 4 * ds.hd, pr, i=1),
                           self._sl("DQS", 0, pr, i=2),
                           heads_ref("DKV", o, heads=self.dshape.kvh, pitch=ds.kv_bytes(L), pad=pr.kv_pad),
                           f"DNW[{nw}:{nw + arg_bytes(pr, 4)}]"))
        return rl

    def _kv(self, v: int, op: InkPrepOperator | PA.InkGroupAttnOperator) -> str:
        """Visit v's caches as the KV argument of the prep / attention ``op``: from its kv0 before the cache (a full
        visit's 16 groups: the near part's reads before group 0, skipped)."""
        ov = self.ov
        full = self.vis[v].kind == "full"
        o = ov.kv_off[v] - (self.guard * self.shape.group if full else 0)
        return heads_ref("KV", o, heads=self.shape.kvh, pitch=ov.kv_bytes(v), pad=op.kv_pad)

    def _program_key(self, T: int, p0: int, n: int) -> int | tuple:
        """The program of a chunk of size T at p0 of n valid tokens: its size's (``_chunk_key``), or without the items
        whose rows start at R or past it (module docstring), made at its first use."""
        whole, R = self._chunk_key(T, p0), rup(n, self._pt(T))
        if R >= T:
            return whole
        key = ((R, not p0), T)
        if key not in self.runlists:
            full, of = self.runlists[whole], self._at[whole]
            keep = [all(getattr(a, "first", 0) < R for a in item[1:]) for item in full]
            at = list(itertools.accumulate(keep, initial=0))  # (item i of the size's runlist is this one's item at[i])
            self._at[key] = SimpleNamespace(
                starts=[at[i] for i in of.starts], marks=[(v, at[i], xf) for v, i, xf in of.marks],
                resids={v: at[i] for v, i in of.resids.items()}, drafter=None if of.drafter is None else at[of.drafter])
            self.runlists[key] = list(itertools.compress(full, keep))
        return key

    def _split_key(self, T: int, key: int | tuple | None) -> int | tuple:
        return T if key is None else key

    def _layer_starts(self, T: int | tuple) -> list[int]:
        return self._at[T].starts

    def _external(self) -> set[str]:
        return {"DW", "DKV"} if self.ds is not None else set()

    def _buffers(self, copy: int = 0) -> dict[str, object]:
        """(the drafter's weights and caches: its device's)"""
        out = super()._buffers(copy)
        if self.ds is None:
            return out
        dev = self.ds.dev
        return out | {"DW": dev.buffers["W"], "DKV": dev.buffers[dev.alias.get("KV", "KV")]}

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def _own_sizes(self, own: dict[str, int]) -> None:
        for name, r in self.rb.items():  # (the GEMMs' padding rows past the last sub-chunk)
            if name in own:
                own[name] = max(own[name], self.n_rows * r)
        n = len(self.phys)
        own["NP"] = max(own.get("NP", 0), n * self.np_w)
        own["QR"] = max(own.get("QR", 0), n * self.qr_w)  # (``_bank`` reads the rows of 12 loop layers, there or not)
        own["PRM"] = max(own.get("PRM", 0), n * self.prm_w)
        own["ET"] = max(own.get("ET", 0), n * self.e_w)
        own["TP"] = max(own.get("TP", 0), n * self.tp_w)
        own["TAU"] = 4 * (self.ov.max_positions + self.MAX_T)  # (tau per position as fp32, ``_bind``)
        if self.ds is not None:  # (the drafter's cos / sin rows of a chunk, ``_bind``)
            own["FCS"] = 4 * self.ds.hd * self.sizes[-1]
        if self.taps:
            own["QO"] = max(own.get("QO", 0), 4 * self.H)
        if self.ds is not None:
            nd = len(self.ds.layers)
            own |= {"DNP": nd * 2 * self.H, "DNW": nd * PA.PrepOperator.nw_bytes(self.ds.hd)}
        for name, b in self.moe.fixed().items():
            if name not in self.place:
                own[name] = max(own.get(name, 0), b)
        own["TMP"] = max(own.get("TMP", 0), self.pool_bytes)

    def _bind(self) -> None:
        """The norm weights (NP), queries (QR), the preps' constants (PRM), the E tables (ET), the post convs' taps (TP),
        tau per position (TAU)."""
        dev, H, g, cfg = self.ov.dev, self.H, self.ov.gguf, self.cfg
        C = H // COLS

        def vec(name: str) -> np.ndarray:
            return np.asarray(g.tensor(name).dequantize(), np.float32).reshape(-1)

        npb, qr = dev.view("NP"), dev.view("QR")
        prm, eb, tp = dev.view("PRM"), dev.view("ET"), dev.view("TP")
        prep = next(iter(self.preps.values()))[0]
        for L, i in self.phys.items():
            b = f"blk.{L}."
            full = cfg.kinds[L] == "full"
            norms = [b + f"attn_{n}_inp_norm.weight" for n in "qkv"] if full else [b + "attn_norm.weight"] * 3
            ws = [vec(n) for n in norms] + [np.ones(H, np.float32), vec(b + "ffn_norm.weight")]
            for j, wv in enumerate(ws):  # (index 3: ones, the controllers' downs' norms; 4: the FFN's)
                o = i * self.np_w + j * 2 * H
                npb[o:o + 2 * H] = wv.astype(bfloat16).view(np.uint8)
            q = np.zeros((8, H), np.float32)
            if L > 0:
                rq = vec(b + "attn_res_query.weight").reshape(-1, H)
                q[:len(rq)] = rq
            q[3] = vec(b + "ffn_res_query.weight")
            if cfg.core_start <= L < cfg.core_end:
                q[4:8] = cfg.msg_queries(g, L)
            qr[i * self.qr_w:(i + 1) * self.qr_w] = q.view(np.uint8).reshape(-1)
            qc = vec(b + "attn_q_clip.weight").reshape(-1, 128)
            rc = vec(b + "attn_rel_clip.weight").reshape(-1, cfg.rel_length)
            kt = vec(b + "attn_k_conv.weight").reshape(-1, cfg.conv_taps).T
            vt = vec(b + "attn_v_conv.weight").reshape(-1, cfg.conv_taps).T
            pb = prep.prm(qc, rc, kt, vt)
            prm[i * self.prm_w:i * self.prm_w + pb.size] = pb
            E = vec(b + "attn_rel_bias.weight").reshape(-1, cfg.rel_length).T  # (16, extent)
            e = next(iter(self.attn.values())).e_table(E).view(np.uint8)
            eb[i * self.e_w:][:e.size] = e
            for k, name in enumerate((b + "attn_post_conv.weight", b + "ffn_post_conv.weight")):
                taps = vec(name).reshape(-1, cfg.conv_taps).T  # (4, H)
                t4 = np.ascontiguousarray(np.stack([taps[:, C * c:C * (c + 1)] for c in range(COLS)]).astype(bfloat16))
                o = i * self.tp_w + k * self.tp_w // 2
                tp[o:o + t4.nbytes] = t4.view(np.uint8).reshape(-1)
        if self.taps:
            dev.view("QO")[:4 * H] = vec("output_res_query.weight").view(np.uint8)
            dev.flush("QO")
            self._w_out = vec("output_norm.weight")
        if self.ds is not None:  # (DNP: per drafter layer its ctx_norm; DNW: its prep's [q norm: ones | attn_k_ctx_norm])
            ds, hd = self.ds, self.ds.hd
            dnp, dnw = dev.view("DNP"), dev.view("DNW").view(np.float32).reshape(len(ds.layers), -1)
            dnw[:] = 0
            for i, L in enumerate(ds.layers):
                dnp[2 * H * i:2 * H * (i + 1)] = ds.mix_norms[i].astype(bfloat16).view(np.uint8)
                dnw[i, :hd] = 1
                dnw[i, hd:2 * hd] = tensor_f32(ds.gguf, f"blk.{L}.attn_k_ctx_norm.weight")
            dev.flush("DNP")
            dev.flush("DNW")
        tau = cfg.tau(np.arange(self.own["TAU"] // 4)).astype(np.float32)
        dev.view("TAU")[:tau.nbytes] = tau.view(np.uint8)
        for name in ("NP", "QR", "PRM", "ET", "TP", "TAU"):
            dev.flush(name)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def fits(self, T: int, p0: int) -> bool:
        """(and within one turn of the sliding-window caches' ring: its window's history before the chunk is the ring's
        or its guard's, ``AttentionOverlay.mirror``)"""
        w, pg = self.wrap, self.shape.pg
        return super().fits(T, p0) and (not w or (p0 // pg) % w + -(-T // pg) <= w)

    @staticmethod
    def ring(max_positions: int) -> int:
        """The sliding-window caches' ring (groups; 0: linear) of an overlay of ``max_positions`` that a prefill runs on:
        the largest chunk (chunks of it start at its multiples, each within one turn: ``fits``; a chunk's padding records
        clear of the window before its end, ``run``), linear where the capacity holds no more (33K positions: 1.5 GB of
        caches and conv state against 2.2 GB on a ring of two chunks, 3.9 GB linear; 132K: 3.3 GB against 4.1, 14.7)."""
        w = SIZES[-1] // CG
        return w if -(-max_positions // CG) > w else 0

    def params(self, T: int, p0: int, n: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk of size T at position p0 of n valid tokens."""
        out = {}
        for k in self.kinds:
            for prep in self.preps[(k, T)]:
                out |= prep.params(p0, n)
            out |= self.attn[(k, T, p0 == 0)].params(p0)
        if self.ds is not None:  # (the drafter's preps: their caches' offsets; FCS holds the chunk's rows alone)
            for prep in self.dsz[self._t(T)].prep.values():
                out |= prep.kv_offset(p0)
            out[P_CS] = 0
        a = p0 - 3 - self.ov._hbase[self.ov.seq]  # (the conv histories' first row in the windows)
        return out | self.resid[(T, False)].params(n, a) | self.chunk_params(T)

    def can_save(self, g: int, p0: int, T: int, *, n: int) -> bool:
        """(a checkpoint at g inside the chunk: the raw rings' 8 positions before g are the chunk's, and it writes
        over no group of a sliding-window ring that the windows of g read, the drafter's too)"""
        overlays = (self.ov, self.ds) if self.ds is not None else (self.ov,)
        return RAW_ROWS <= g - p0 <= n and all(max(0, g // k.pg - k.guard) >= -(-(p0 + T) // k.pg) - k.wrap
                                               for ov in overlays for k in ov.kinds if k.wrap)

    def _prepared(self, T: int, p0: int, n: int, *, first: bool) -> tuple[int | tuple, tuple[int, ...]]:
        """(the program of the valid rows; its hooks: the MoE's two host steps of each visit, the drafter's taps, each at
        its visit and at that visit's residual, and its mixes)"""
        key = self._program_key(T, p0, n)
        at = self._at[key]
        taps = (*(i[v] for i in (at.starts, at.resids) for v in self.taps), at.drafter) if self.ds is not None else ()
        return key, (*(i + k for _, i, _ in at.marks for k in (0, 1)), *taps)

    def run(self, e: np.ndarray, p0: int, T: int = 0) -> None:
        """A chunk of size T (default: the smallest that holds e) at p0: e (n, hidden) the tokens' normed embeddings
        (the first visit's input state). Leaves the visits' K / V of the positions in the caches, the raw rings and the
        history windows the decode continues from, the last visit's output in its state; ``saved``: what checkpoints at
        the positions of ``save_at`` need besides the overlay's snapshot there."""
        ov, dev = self.ov, self.ov.dev
        n = e.shape[0]
        T = self._size(n, p0, T)
        # (the padding's records, past the chunk's last valid position, out of the ring slots of the window before it)
        assert not self.wrap or T - n <= (self.wrap - 2) * self.shape.pg - self.cfg.sliding_window, (T, n, self.wrap)
        H = self.H
        ev = dev.view(EMB)[:2 * T * H].view(bfloat16).reshape(T, H)
        ev[:n], ev[n:] = e.astype(bfloat16), 0
        dev.flush(EMB, 0, 2 * T * H)
        ov.mirror(p0)  # (a ring's window before the chunk across its wrap: the guard)
        self.saved = {}
        sizes = [size for _, size in ov._conv_regions()]  # (per position one block, ``_save_rows`` writes all of it)
        conv = {g: np.split(np.empty(sum(sizes), np.uint8), np.cumsum(sizes)[:-1]) for g in self.save_at}
        assert all(self.can_save(g, p0, T, n=n) for g in conv), (tuple(conv), p0, T, n)
        taps: dict[int, np.ndarray] = {}  # (by the chunk's row)
        hooks, ahead = {}, set()  # (ahead: a host step while the piece before it runs)
        key = self._program_key(T, p0, n)
        at = self._at[key]
        for v, i, xf in at.marks:  # (the MoE's host steps: module docstring)
            kw = {"n": n, "dev": dev, "lib": self.lib, "buf": self._buf}
            hooks[i] = functools.partial(self.moe.host_route, self.vis[v].layer, xf=xf, **kw)
            hooks[i + 1] = functools.partial(self.moe.host_streams, self.vis[v].layer, T=T, **kw)
            ahead.add(i + 1)
        if self.ds is not None:
            self._taps = np.empty((len(self.taps), n, H), np.float32)
            for j, v in enumerate(self.taps):  # (module docstring: the first boundary's step, the chunk's cos / sin rows)
                start, resid = at.starts[v], at.resids[v]
                assert start not in hooks and resid not in hooks, (v, start, resid)
                hooks[start] = functools.partial(self._cs, p0, T) if not j else lambda: None
                hooks[resid] = functools.partial(self._tap, self.walk[v].cur, j, n)
                ahead |= {start, resid}
            hooks[at.drafter] = functools.partial(self._mix_taps, n, T, keep=[g - 1 - p0 for g in conv], out=taps)
        if conv:  # (at visit k's second host step, the NPU in its gathered norm: what a checkpoint takes of its buffers)
            def save(k: int, streams: Callable[[], None]) -> None:
                streams()
                self._save_rows(conv, k, p0=p0, T=T)

            for k, (_, i, _) in enumerate(at.marks):
                hooks[i + 1] = functools.partial(save, k, hooks[i + 1])
        # (a host step reads what the pieces before it wrote: after them, but those of ``ahead``, which run beside the piece
        # before theirs: the MoE's second reads nothing of the NPU's and writes what the gathered norm does not read; the
        # drafter's read a state that earlier pieces wrote, and FCS is read at the chunk's end)
        try:
            self._launch(T, p0, self.params(T, p0, n), hooks or None, key=key,
                         synced=tuple(i for i in hooks if i not in ahead))
        finally:
            self._taps = None  # (the drafter's taps of the chunk, up to 226 MB; a halted chunk's too)
        dev.stale = True  # (the chunk's configurations replaced the attention cores' code pages)
        if conv:
            self._save_rows(conv, len(self.layers), p0=p0, T=T)
            self.saved = {g: (parts, taps.get(g - 1 - p0)) for g, parts in conv.items()}
        ov._hbase[ov.seq] = p0 + n - 3  # (the windows' rows 0 .. 2: the chunk's last 3 valid tokens')
        if self.ds is not None:  # (its caches hold the positions; the open records' rows are the records', ``VRing``)
            self.ds.dev.stale = True  # ty: ignore[invalid-assignment]  # (dev: set by ``load``)
            self.ds.vring.from_prefill.update(self.ds.layers)

    def _cs(self, p0: int, T: int) -> None:
        """(a host step) the drafter's cos / sin rows of the chunk's positions (FCS: read by its preps, at the chunk's
        end)."""
        dev, hd = self.ov.dev, self.ds.hd
        dev.view("FCS")[:4 * T * hd].view(np.float32).reshape(T, hd)[:] = PA.cs_rows(self.ds.inv_freq,
                                                                                    np.arange(p0, p0 + T))
        dev.flush("FCS", 0, 4 * T * hd)

    def _tap(self, name: str, j: int, n: int) -> None:
        """(a host step) tap j's rows: the chunk's n valid rows of state ``name``."""
        self.ov.dev.fetch(name, 0, 4 * n * self.H)
        self._taps[j] = self.ov.dev.view(name)[:4 * n * self.H].view(  # ty: ignore[invalid-assignment]  # (a hook: set)
            np.float32).reshape(n, self.H)

    def _save_rows(self, conv: dict[int, list[np.ndarray]], k: int, *, p0: int, T: int) -> None:
        """Into ``conv`` (per position g of the chunk the convs' state that a chunk ending at g would leave,
        ``InklingOverlay._conv_regions``' order) what the chunk's buffers hold at visit k's second host step, or after
        the chunk (k: the number of visits): visit k's raw K and V rows of positions g - 8 .. g - 1 (GK, GV) and the
        inputs of its attention's post conv at g - 3 .. g - 1 (Y), and the inputs of visit k - 1's FFN's post conv
        there (DL, until visit k's combine). The one place that reads these buffers' layouts besides their operators."""
        ov, dev, H, n_v = self.ov, self.ov.dev, self.H, len(self.layers)
        C, hd, heads, o = H // COLS, self.shape.hd, ov.kv_heads, self.sz[self._t(T)]

        def rows(name: str, first: int, count: int, width: int) -> np.ndarray:
            """(``count`` rows of ``width`` bf16 of a chunk's buffer from row ``first``)"""
            buf, off = self._buf(name)
            off += 2 * width * first
            dev.fetch(buf, off, 2 * width * count)
            return dev.view(buf)[off:off + 2 * width * count].view(bfloat16).reshape(count, width)

        def history(part: np.ndarray, x: np.ndarray) -> None:
            """(a history window's part: the 3 rows x (3, columns, C), zeros past them)"""
            hist = part.view(np.float32).reshape(COLS, HIST_ROWS, C)
            hist[:, :3] = x.transpose(1, 0, 2)
            hist[:, 3:] = 0

        for g, parts in conv.items():
            t = g - p0
            if k < n_v:
                L = self.vis[self.layers[k]].layer
                raw = parts[k].view(np.float32).reshape(heads, RING // 4)
                raw[:, RAW_ROWS * 2 * hd:] = 0
                raw = raw[:, :RAW_ROWS * 2 * hd].reshape(heads, RAW_ROWS, 2, hd)  # (per head: [slot][K | V])
                slots = np.arange(g - RAW_ROWS, g) % RAW_ROWS
                for half, (name, gemm) in enumerate((("GK", "k"), ("GV", "v"))):
                    lay = o.plans[(L, gemm)].layout  # (a head's row at its column's pitch)
                    cols = (np.arange(heads) * lay.pitch)[:, None] + np.arange(hd)
                    raw[:, slots, half] = rows(name, t - RAW_ROWS, RAW_ROWS, lay.N)[:, cols].transpose(1, 0, 2)
                y = rows("Y", t - 3, 3, COLS * o.d_pitch).reshape(3, COLS, o.d_pitch)
                history(parts[n_v + 2 * k], y[:, :, :C])
            if k:
                history(parts[n_v + 2 * (k - 1) + 1], rows("DL", t - 3, 3, H).reshape(3, COLS, C))

    def _mix_taps(self, n: int, T: int, *, keep: Sequence[int] = (), out: dict[int, np.ndarray] | None = None) -> None:
        """(a host step) the drafter layers' mixes of the chunk's taps into FMX (bf16; the rows from n to T zero): the
        tap visits' states and the final normed state (XF normed by ``output_norm``); ``last_tap``; ``out``: the taps of
        the chunk's rows ``keep``."""
        dev, H, ds = self.ov.dev, self.H, self.ds
        dev.fetch("XF", 0, 2 * n * H)
        name, o = self._buf("FMX")
        L = len(ds.layers)
        fmx = dev.view(name)[o:o + L * self.fmx_l].view(np.uint16).reshape(L, -1, H)
        rows = np.array([*keep, n - 1], np.int64)
        got = np.empty((len(rows), len(self.taps) + 1, H), np.float32)
        _native.tap_mix(dev.view("XF")[:2 * n * H].view(np.uint16).reshape(n, H), list(self._taps), self._w_out,
                        self.cfg.rms_norm_eps, ds.alpha[:L], fmx, rows, got)
        self.last_tap = got[-1].copy()
        for t, taps in zip(keep, got):
            out[t] = taps.copy()  # ty: ignore[invalid-assignment]  # (``keep`` comes with ``out``)
        if n < T:  # (the mixes' rows went past the caches: tap_mix)
            fmx[:, n:T] = 0
            for i in range(L):
                dev.flush(name, o + i * self.fmx_l + 2 * n * H, 2 * (T - n) * H)

    def state(self, name: str, i: int, n: int) -> np.ndarray:
        """Rows i .. i + n - 1 (n, hidden) fp32 of a state of ``final`` as the last chunk left it: the last from its fp32
        rows, a finished one from its bf16 rows (normed or not: the output's mix norms every state)."""
        dev, H = self.ov.dev, self.H
        fin = name != self.final[-1]
        (buf, off), size = self._buf(_fin(name) if fin else name), 2 if fin else 4
        off += size * i * H
        dev.fetch(buf, off, size * n * H)
        rows = dev.view(buf)[off:off + size * n * H].view(bfloat16 if fin else np.float32)
        return rows.reshape(n, H).astype(np.float32)

    # ------------------------------------------------------------------
    # Time estimates
    # ------------------------------------------------------------------

    def layer_seconds(self, L: int, p0: int, S: float = 1) -> float:
        """(``_visit_terms`` of a chunk of S sub-chunks, all of its tokens valid)"""
        x = self.vis[L]
        T = round(S * SUB)
        return sum(c * TIME[name] for name, c in self._visit_terms(x.kind, bool(x.messages), p0=p0, T=T, n=T).items())

    def chunk_terms(self, T: int, p0: int, n: int) -> dict[str, float]:
        """The count of each constant of ``TIME`` in a chunk of size T at p0 of n valid tokens (its estimate: their
        products' sum; a fit of the constants to measured chunks reads these)."""
        out = dict.fromkeys(TIME, 0.0)
        for (kind, loop), visits in collections.Counter((x.kind, bool(x.messages)) for x in self.vis.values()).items():
            for name, c in self._visit_terms(kind, loop, p0=p0, T=T, n=n).items():
                out[name] += visits * c
        return out

    def valid_seconds(self, T: int, p0: int, n: int) -> float:
        """(``chunk_terms``' sum: what n does not move kept per size and position, the row items, the experts' chunks and
        the valid tokens added)"""
        key = ("valid", T, p0)
        if key not in self._est:
            self._est[key] = sum(c * TIME[name] for name, c in self.chunk_terms(T, p0, T).items()
                                 if name not in ("ROW_S", "CTL_ROW_S", "CHUNK_S", "TOK_S"))
        R = rup(n, self._pt(T)) / SUB
        loops = sum(bool(x.messages) for x in self.vis.values())
        return self._est[key] + R * (len(self.vis) * TIME["ROW_S"] + loops * TIME["CTL_ROW_S"]) + \
            len(self.vis) * (TIME["CHUNK_S"] * self._expert_chunks(n) / COLS + TIME["TOK_S"] * n)

    def step_seconds(self, n: int, p0: int) -> float:
        """(steps of ``SLOTS`` tokens, then one of the rest)"""
        full, rest = divmod(n, len(STEP_S))
        steps = [STEP_S[-1]] * full + ([STEP_S[rest - 1]] if rest else [])
        return sum(steps) + len(steps) * p0 * STEP_POS_S

    def _visit_terms(self, kind: str, loop: bool, *, p0: int, T: int, n: int) -> dict[str, float]:
        """A visit of a chunk of size T at p0 with n valid tokens (``loop``: a visit with controllers): the dense GEMMs,
        the post convs and the attention run over all T, the row items over R (``_program_key``), the experts over the n
        tokens' pairs (``_expert_chunks``)."""
        S, R = T / SUB, rup(n, self._pt(T)) / SUB
        return {"CFG_S": self._configs(loop), "SUB_S": S, "CTL_S": S if loop else 0, "ROW_S": R,
                "CTL_ROW_S": R if loop else 0,
                "ATTN_S": self.attn[(kind, T, p0 == 0)].seconds(p0), "CHUNK_S": self._expert_chunks(n) / COLS, "TOK_S": n,
                "ROUTE_S": 1}

    def _expert_chunks(self, n: int) -> float:
        """The chunks of CHUNK pairs that a visit's experts run for n tokens: one an expert hit (``HIT``) at least,
        else ~0.62 of them plus one per CHUNK pairs."""
        E = self.cfg.n_experts
        hit = float(np.interp(np.log2(n), np.log2(HIT_N), HIT)) * E / 128
        return max(hit, min(hit, 0.62 * E) + n * self.cfg.n_experts_used / CHUNK)

    @staticmethod
    def _configs(loop: bool) -> int:
        """ConfigureOps of a visit (``loop``: one with controllers)."""
        return 30 if loop else 18


__all__ = ["SIZES", "InklingPrefill"]

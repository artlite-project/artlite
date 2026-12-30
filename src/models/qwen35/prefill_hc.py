"""The prefill of Qwen4 (``QwenConfig.hc``): ``QwenPrefill``'s chunks with a residual of ``hc`` streams
(hyper-connections, ``artlite.decode.hc``) around the same GDN, attention and MoE blocks.

The residual lives in HX (bf16, [token group of 8][stream][token][H], ``prefill.hc.norm``). Per sub-chunk, layer-major
as ``QwenPrefill``'s (the row operators in items of ``HC_ROWS`` tokens where a chunk holds them, the up once over the
chunk: its weights stream once per token chunk of its MAC rows, whatever the item), a mixer m
of a layer (its attention mixer "a" before its GDN or attention block, its FFN mixer "f" before its MoE block; the
head's "h" after the last layer) is five operators (``prefill.hc``):

- ``HcNormOperator``: the combine of the block before (x_s += w_s o: its output o, Y's or DL's rows, the scatter
  weights w of that block's mixer, HW) and the norms of x by the mixer's gamma, as the down's A panels (XN); the first
  mixer's from the embeddings (PX: x_s = e); the Engram's layer's from x alone, after the Engram;
- the down (``prefill.hc.gemm.down``: split K, the columns' partial sums into CD), ``HcLoOperator`` (the partials
  summed: silu(lo) as the up's A panels HL, the scatter weights 2 sigmoid(inject) into HW), the up (the gates into HG),
  ``HcMixOperator`` (the block's input: PXN panels for the GDN or attention block's input projections; PXM [hi | lo]
  panels and PXR rows for the MoE block's router, shared expert and gather, ``moe.prefill``'s ``plain``; the head's MX
  rows, which the LM head reads: ``hidden``).

The gammas of the mixers are static (HGAM, ``_bind``). The decode's state after a chunk is the caches' and GDN states'
(``QwenPrefill``'s): the residual is a step's own, from its tokens' embeddings. An MTP drafter's records after the
head's mixer: ``HcDraftPrefill``. A DFlash2 drafter's (``prefill.dflash``): its taps are the attention mixers' outputs of
its layers, whose HcMixOperator also writes them as rows (PXR, free until the FFN mixer's), its records after the
head's mixer.

The Engram (``prefill.hc.engram``) before its layer's attention mixer: the "ekv" GEMM of the chunk's gathered n-gram
rows (EA panels, ``run``'s ``engram``) into EKV; per sub-chunk and stream pair its sums (into ES), then its combines in
token order (x in HX in place; the conv's ring from call to call through EWH's slots: the decode's ring before the chunk
in slot 0, the one after its last valid token back into the decode's, ``_engram_ring``). GQ (gamma_q gamma_k) and the
slots' W parts are static (``_bind``); the slots' valid tokens per chunk.

QSA (``decode.qsa``): after an attention layer's input projections, ``prefill.qsa.QsaPoolOperator`` over the whole
chunk puts its blocks' pooled keys into the layer's KEYS (the decode's records, from the chunk's first position's on)
and its raw keys into QR ([layer][token][dim] bf16); after the chunk the host copies the raw keys of the positions from
the last complete block's first on into the decode's rings (``_qsa_rings``: the blocks a next step pools).

A chunk past ``dense`` = 2051 positions (sizes from QSA_MIN) runs a QSA program (``QSA_KEYS``: ("qsa", T) in the first
window of QSA_POS positions, ("qsa2", T) in a later one up to 64K positions, ("qsa2l", T) past them, with the select's
long form): per attention layer also the attn_iq GEMM (IQ), then after the pool ``QsaPrepOperator`` (QP),
``QsaScoreOperator`` (K16: every query against every block of KEYS up to the chunk's end), ``QsaSelectOperator`` (BM)
and the masked attention (``PrefillAttnOperator(qsa=)``; past 64 full windows a chunk's program repeats its bands,
``_repeats``). Their designs are those of the model's context, whatever the capacity. A QSA chunk's valid tokens lie
in one window (``take``: a chunk that would cross a window's end takes the tokens up to it; its padding may cross); the
planner gives such a chunk only sizes up to the window's end or the smallest past it (``_fits_budget``).

An expert pool's groups (``QwenPrefill``'s "groups"): a chunk's copies of PX, HX and XN (a DFlash2 drafter's FT too);
the Engram's slots and rows before its layer's slice, its ring after it; an attention layer's raw keys into the rings
after its slice, before the next chunk's slice writes QR."""

from __future__ import annotations

import functools
from concurrent.futures import Future
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode.hc import hc_name
from artlite.decode.qsa import records
from artlite.model_config import QwenConfig
from artlite.operators import bfp16
from artlite.operators.base import ArtcOperator
from artlite.operators.design import COLS
from artlite.operators.util import arg_bytes
from artlite.overlay import OverlayDevice
from artlite.prefill import attn256 as AP
from artlite.prefill import gemm as PG
from artlite.prefill.attn256 import QSA_POS, qsa_mask_bytes
from artlite.prefill.chunks import CHUNK_T, SUB_T, heads_ref
from artlite.prefill.drafter import DrafterPrefill, Item, Slice, Tok
from artlite.prefill.hc import engram as EG
from artlite.prefill.hc import gemm as HG
from artlite.prefill.hc.lo import HcLoOperator
from artlite.prefill.hc.mix import HcMixOperator
from artlite.prefill.hc.norm import G_PAD, HcNormOperator
from artlite.prefill.hc.rows import HcRowsOperator
from artlite.prefill.norm import PrefillNormOperator
from artlite.prefill.qsa import (
    KEYS,
    KW,
    RING,
    QsaPoolOperator,
    QsaPrepOperator,
    QsaScoreOperator,
    QsaSelectOperator,
)

from .draft import QwenDraft
from .draft_prefill import DraftPrefill
from .overlay import QwenOverlay
from .prefill import MAX_T, MOE_SIZES, SMALL_S, SUB, QwenPrefill

if TYPE_CHECKING:
    from artlite.decode.dflash.overlay import DFlashOverlay
    from artlite.decode.qsa import QsaTransfers

# a mixer's five operators per sub-chunk of 256 tokens (measured, Strix Halo: HcNorm 189, down 139, HcLo 42, up 156,
# HcMix 145 us), and its ConfigureOps
HC_MIXER_S, HC_CONFIGS = 0.671e-3, 5
HC_ROWS = 512  # tokens of a mixer's row operators' items in chunks from that size on (alone, per 256 tokens:
# HcNorm 192 -> 168 us, HcLo 43 -> 31, HcMix 144 -> 130 against items of 256; the down's A stays resident: 256)
HC_ROWS_S = 0.536e-3  # a mixer per sub-chunk with items of HC_ROWS (a 4096 chunk's kinds alone: HcNorm 163, down 129,
# HcLo 27, up 129, HcMix 89 us)
QSA_MIN = 128  # the smallest QSA chunk (the score's: a column's 128 queries)
QSA_PAIR_S = 1.6e-10  # a QSA chunk's selection per query and block (score, K16 written and read, select)
QSA_LONG_S = 3.2e-10  # the same, the select's long form (its row read 5 times: DDR-bound)
# a QSA chunk's runlists: its attention's kind (``attn256.qsa_kind``), the select's long form (past the rows its cores
# hold: ``QsaSelectOperator.LONG``)
QSA_KEYS = {"qsa": (1, False), "qsa2": (2, False), "qsa2l": (2, True)}


def qsa_rings(q: QsaTransfers, gdev: OverlayDevice, raw: dict[int, tuple[OverlayDevice, str, int]], p0: int,
              n: int) -> None:
    """The raw keys of a chunk at p0 with n valid tokens (bf16 [token][dim]; of layer L: ``raw[L]`` = (device, buffer,
    the byte offset of the chunk's first token)), from the last complete block's first position on, into the decode's
    rings of their blocks (``decode.qsa.QsaTransfers`` q in GOBJ of ``gdev``: fp32 [position % 4][dim], ring b %
    ``nring``): a step after the chunk pools that block again or the open one (``QsaTransfers.pair``); the positions
    before p0 are there already."""
    P = p0 + n
    lo, row = max(p0, RING * (P // RING - 1)), 2 * q.dim
    g = gdev.view("GOBJ")
    for L, (dev, name, o) in raw.items():
        dev.fetch(name, o + (lo - p0) * row, (P - lo) * row)
        keys = dev.view(name)[o + (lo - p0) * row:o + (P - p0) * row].view(bfloat16).astype(np.float32)
        for i, pos in enumerate(range(lo, P)):
            r = q.idx[L, pos // RING % q.nring] + 4 * q.dim * (pos % RING)
            g[r:r + 4 * q.dim] = keys[i * q.dim:(i + 1) * q.dim].view(np.uint8)
        for h in range(q.nring):
            gdev.flush("GOBJ", q.idx[L, h], RING * 4 * q.dim)


class HcPrefill(QwenPrefill):
    """The prefill of a Qwen4 overlay (module docstring); ``QwenPrefill``'s ``CHUNKS``, ``draft`` (its MTP block's
    records: ``HcDraftPrefill``) and ``dflash`` (a DFlash2 drafter's)."""

    TAP_X = "PXR"  # (a DFlash2 drafter's taps: the attention mixer's output rows)
    CARRIED = ("PX", "HX", "XN")  # (the embeddings, the residual, the next mixer's norms)

    def __init__(self, overlay: QwenOverlay, *, draft: QwenDraft | None = None, dflash: DFlashOverlay | None = None):
        cfg, img = overlay.cfg, overlay.image
        assert cfg.hc and cfg.moe, "a Qwen4 overlay"
        e = cfg.engram
        self.eng = e.layer if e is not None and e.layer in overlay.layers else None  # (the Engram's layer in the slice)
        self._en: dict[int, int] = {}  # (the slots' valid tokens as written: ``_engram_slots``)
        self.hc, self.rank = cfg.hc, cfg.hc_rank
        self.mixers = [(L, m) for L in overlay.layers for m in ("a", "f")] + [(-1, "h")]
        down = [img.region(L, f"hcd_{m}") for L, m in self.mixers]
        up = [img.region(L, f"hcu_{m}") for L, m in self.mixers]
        ts = {min(T, SUB) for T in self.CHUNKS or MOE_SIZES} | {SUB}  # (the sub-chunks' sizes: ``_size_ops``)
        dm = [draft.image.region(draft.L, f"hc{k}_a") for k in "du"] if draft is not None else []  # (its attention's)
        self.pd = max(HG.down_pitch(r, t) for r in down + dm[:1] for t in ts)  # (CD's columns per column: the downs' C)
        self.pu = max(HG.up_pitch(r) for r in up + dm[1:])  # (HG's: the ups' C)
        self.gates = {k: HG.gates(r) for k, r in zip(self.mixers, up, strict=True)}  # (HG as the mixes read it)
        self.gam_bytes = 2 * (self.hc * cfg.hidden_size + G_PAD)
        self.gam_off = {k: i * self.gam_bytes for i, k in enumerate(self.mixers)}
        self._qp: dict[tuple, QsaPoolOperator] = {}
        self._qs: dict[int | tuple[int, str], SimpleNamespace] = {}  # (QSA chunks' operators: ``_qsa_ops``)
        self.qsa_sizes: tuple[int, ...] = ()  # (sizes with QSA chunks past ``dense``: ``_more_runlists``)
        self.windows = 0  # (the masks' windows: the positions' of QSA_POS, the library's)
        self.taps = frozenset(dflash.cfg.taps) if dflash is not None else frozenset()  # (``_size_ops``' mixers)
        super().__init__(overlay, draft=draft, dflash=dflash)
        assert self.kh == self.H and not self.paro, "the mixers' panels: the blocks' K"

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def _size_ops(self, t: int) -> SimpleNamespace:
        """(and the mixers' operators: ``hc``)"""
        o = super()._size_ops(t)
        cfg, img, H, eps = self.cfg, self.img, self.H, self.cfg.rms_norm_eps

        def rows(n: int) -> SimpleNamespace:  # (the row operators of n tokens: a sub-chunk's read SUB_T)
            sub = {"t_param": SUB_T} if n == t else {}
            lo = sub if n >= 2 * 8 * COLS else {}  # (HcLo below: one core a column, a design of its own)

            # (one operator per distinct mix: what the mixer writes, its up's gates)
            mix = functools.cache(functools.partial(HcMixOperator, T=n, g_pitch=self.pu, H=H, hc=self.hc))
            out = {"a": {}, "tap": {"rows": True}, "f": {"panels": 2, "rows": True}, "h": {"panels": 0, "rows": True}}

            return SimpleNamespace(
                init=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps, mode="init", **sub),
                add_y=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps, d_pitch=o.d_pitch if o.d_pitch != H // COLS else 0,
                                     **sub),
                add_dl=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps, **sub),
                norm=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps, mode="norm", **sub),
                lo=HcLoOperator(T=n, pitch=self.pd, rank=self.rank, hc=self.hc, **lo),
                lo_h=HcLoOperator(T=n, pitch=self.pd, rank=self.rank, hc=self.hc, inject=False, **lo),
                mix={(L, m): mix(**self.gates[L, m], **out["tap" if m == "a" and L in self.taps else m], **sub)
                     for L, m in self.mixers})  # (tap: a DFlash2 drafter's tap layer's)

        big = t == SUB and any(T >= HC_ROWS for T in self.sizes)
        down = {(L, m): HG.down(img.region(L, f"hcd_{m}"), t, pitch=self.pd, ops=self._gemms)
                for L, m in self.mixers}
        o.hc = SimpleNamespace(
            rows={n: rows(n) for n in ((t, HC_ROWS) if big else (t,))},
            down=down,
            # (the downs of a chunk of several sub-chunks as one item over it where its plan at T keeps the columns)
            down_T={T: {(L, m): d for L, m in self.mixers
                        if HG.down_pitch(r := img.region(L, f"hcd_{m}"), T) <= self.pd
                        and (d := HG.down(r, T, pitch=self.pd, ops=self._gemms,
                                          mc_param=CHUNK_T, mc_unit=1)).op.out_cols == down[(L, m)].op.out_cols}
                    for T in self.sizes if self._t(T) == t and T > t},
            up={T: {(L, m): HG.up(img.region(L, f"hcu_{m}"), T, pitch=self.pu, ops=self._gemms,
                                  mc_param=CHUNK_T, mc_unit=1)
                    for L, m in self.mixers} for T in self.sizes if self._t(T) == t})
        if self.ov.qsa is not None:  # (QSA chunks: the index queries' GEMM after each attention layer's attn_in)
            o.hc.iq = {L: PG.plan_phase(img, img.region(L, "attn_iq"), t, ops=self._gemms) for L in self.att}
        assert cfg.hc_rank == 256
        if self.eng is not None:  # (the Engram: its GEMM, sums, combine, the attention mixer's norm after it)
            # (EKV's rows at one pitch: the widest of the sub-chunks' sizes)
            ekv = PG.plan_phase(img, img.region(self.eng, "ekv"), t, ops=self._gemms,
                                pitch=max(PG.phase_pitch(img, "ekv", self._t(T)) for T in self.sizes))
            lay = ekv.layout
            o.hc.ekv = ekv
            o.hc.es = EG.EngramSumsOperator(T=t, e_pitch=lay.pitch, key_off=lay.off["key"], val_off=lay.off["value"],
                                            H=H, hc=self.hc, t_param=SUB_T)
            o.hc.ec = EG.EngramCombineOperator(T=t, e_pitch=lay.pitch, val_off=lay.off["value"], H=H, hc=self.hc,
                                               eps=eps, t_param=SUB_T)
        return o

    def _rows(self) -> None:
        """(and the mixers' buffers)"""
        super()._rows()
        H, hc = self.H, self.hc
        self.rb |= {"HX": 2 * hc * H, "XN": hc * H * 9 // 8, "CD": 2 * COLS * self.pd, "HL": self.rank * 9 // 8,
                    "HW": 2 * 2 * hc, "HG": COLS * self.pu, "MX": 2 * H, "DL": 2 * H}
        if self.ov.qsa is not None and self.att:  # (QSA's index queries: the iq GEMM's C, one layout)
            pitch = {p.layout.pitch for o in self.sz.values() for p in o.hc.iq.values()}
            assert len(pitch) == 1, pitch
            self.rb["IQ"] = 2 * COLS * pitch.pop()
        if self.eng is not None:  # (the Engram's rows' panels, its GEMM's output, its sums: 2 COLS hc fp32 a token)
            self.ek = self.img.region(self.eng, "ekv").K_in
            pitch = {o.hc.ekv.layout.pitch for o in self.sz.values()}
            assert len(pitch) == 1, pitch
            self.rb |= {"EA": 9 * self.ek // 8, "EKV": 2 * COLS * pitch.pop(), "ES": 2 * 2 * COLS * hc * 4}
            self.eslots = COLS * hc * EG.SLOT  # (EWH's bytes per call: its slots)

    # ------------------------------------------------------------------
    # The runlist
    # ------------------------------------------------------------------

    def _gam(self, key: tuple[int, str], op: ArtcOperator, i: int) -> str:
        """Mixer ``key``'s gamma (HGAM) as the operator's argument i."""
        a = self.gam_off[key]
        return f"HGAM[{a}:{a + arg_bytes(op, i)}]"

    def _next(self, L: int, m: str) -> tuple[int, str]:
        """The mixer after mixer m's block of layer L."""
        if m == "a":
            return (L, "f")
        k = self.layers.index(L)
        return (self.layers[k + 1], "a") if k + 1 < len(self.layers) else (-1, "h")

    def _runlist_of(self, T: int, *, packed: bool = False, tree: bool = False, fresh: bool = False,
                    qsa: str = "") -> list[tuple]:
        """(module docstring; ``qsa``: a QSA chunk's, ``QSA_KEYS``)"""
        assert not (packed or tree or fresh), "Qwen4: chunks of one sequence"
        sl, t = self._sl, self._t(T)
        S, o = T // t, self.sz[t]
        h = o.hc

        def tok(buf: str, j: int, op: ArtcOperator, *, i: int, row: int = 0) -> str:
            return sl(buf, j * t * (row or self.rb[buf]), op, i=i)

        def ta(buf: str, a: int, op: ArtcOperator, *, i: int, row: int = 0) -> str:  # (from the chunk's token a)
            return sl(buf, a * (row or self.rb[buf]), op, i=i)

        pieces = [(a, n, h.rows[n]) for a, n in self._row_items(T)]  # (the row operators' items)

        def mixer(L: int, m: str) -> list[tuple]:  # (down, lo, up, mix: from XN to the block's input)
            gd, gw = h.down[(L, m)], h.down_T.get(T, {}).get((L, m))
            tap = m == "a" and L in self.taps  # (a DFlash2 drafter's tap: the block's input as rows too)
            out = {"a": [("PXN", 2), *([("PXR", 3)] if tap else [])], "f": [("PXM", 2), ("PXR", 3)], "h": [("MX", 2)]}[m]
            rl: list[tuple]
            rl = [(gw.op, ta("XN", 0, gw.op, i=0), self._w(gw), ta("CD", 0, gw.op, i=2))] if gw is not None else \
                [(gd.op, tok("XN", j, gd.op, i=0), self._w(gd), tok("CD", j, gd.op, i=2)) for j in range(S)]
            for a, _, r in pieces:
                lo = r.lo_h if m == "h" else r.lo
                rl.append((lo, ta("CD", a, lo, i=0), ta("HL", a, lo, i=1), *([ta("HW", a, lo, i=2)] if m != "h" else [])))
            gu = h.up[T][(L, m)]
            rl.append((gu.op, ta("HL", 0, gu.op, i=0), self._w(gu), ta("HG", 0, gu.op, i=2)))
            rl += [(mx, ta("XN", a, mx, i=0), ta("HG", a, mx, i=1), *(ta(b, a, mx, i=i) for b, i in out))
                   for a, _, r in pieces for mx in [r.mix[L, m]]]
            return rl

        def combine(L: int, m: str, ob: str, row: int) -> list[tuple]:  # (the block's output into x; the next norms)
            nxt = self._next(L, m)
            return [(op, ta("HX", a, op, i=0), ta(ob, a, op, i=1, row=row), ta("HW", a, op, i=2), self._gam(nxt, op, 3),
                     ta("HX", a, op, i=4), ta("XN", a, op, i=5))
                    for a, _, r in pieces for op in [r.add_y if ob == "Y" else r.add_dl]]

        L0 = self.layers[0]
        rl: list[tuple] = [(r.init, ta("PX", a, r.init, i=0), self._gam((L0, "a"), r.init, 1),
                            ta("HX", a, r.init, i=2), ta("XN", a, r.init, i=3)) for a, _, r in pieces]
        starts, marks = [], []
        for L in self.layers:
            starts.append(len(rl))
            if L == self.eng:
                rl += self._engram_items(T)
            rl += mixer(L, "a")
            for d in self.drafters:  # (PXR: the attention mixer's output rows at a tap)
                rl += d.tap_items(L, T, tok)
            kind = self._phases(L)[0]
            p_in = o.plans[(L, kind)]
            g_rb, a_rb = self.rb_g[kind], self.rb_a[kind]
            rl += self._gemm_items(T, L, kind, lambda g, tk: ta("PXN", tk, g.op, i=0),
                                   lambda g, tk, r=g_rb: ta("G", tk, g.op, i=2, row=r))
            sel = qsa and self.cfg.attention[L]
            if sel:  # (the index queries)
                rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("IQ", j, g.op, i=2))
                       for g in h.iq[L].gemms for j in range(S)]
            rl += self._qsa_items(L, T, p_in.layout)
            if sel:
                rl += self._select_items(L, T, qsa)
            rl += self._block_items(L, T, p_in, attn=self._qsa_ops(T, qsa).attn if sel else None)
            assert o.plans[(L, self._phases(L)[1])].parts == 1, "a mixer's out projection in one part"
            rl += self._gemm_items(T, L, self._phases(L)[1], lambda g, tk, r=a_rb: ta("A", tk, g.op, i=0, row=r),
                                   lambda g, tk: ta("Y", tk, g.op, i=2, row=o.rb_y))
            rl += combine(L, "a", "Y", o.rb_y)
            rl += mixer(L, "f")
            gm = self.moe.gnorm
            items, at = self.moe.items(L, T, tok=lambda b, j, op, i, row: tok(b, j, op, i=i, row=row),
                                       sl=lambda b, off, op, i: sl(b, off, op, i=i), w=self._w,
                                       norm=self._gam((L, "f"), gm, 1))  # (the plain gather: its weight unused)
            marks.append((L, tuple(len(rl) + i for i in at)))
            rl += items
            rl += combine(L, "f", "DL", 0)
        rl += mixer(-1, "h")

        def dtok(buf: str, j: int, op: ArtcOperator, *, i: int, row: int = 0, extra: int = 0) -> str:
            return sl(buf, j * t * (row or self.rb[buf]) + extra, op, i=i)

        for d in self.drafters:
            rl += d.end_items(T, dtok, lambda b, off, op, i: sl(b, off, op, i=i))
        key = (qsa, T) if qsa else T
        self._starts[key] = [*starts, len(rl)]
        self._moe_marks[key] = marks
        return rl

    def _engram_items(self, T: int) -> list[tuple]:
        """The Engram of a chunk of T (module docstring): its GEMM, per stream pair i its sums and combines (the pair's
        slices shifted: ``engram.pair_shift``), the attention mixer's norm."""
        sl, t = self._sl, self._t(T)
        S, h = T // t, self.sz[t].hc
        es, ec = h.es, h.ec
        ps = lambda b: EG.pair_shift(b, t, self.H)

        def tok(buf: str, j: int, op: ArtcOperator, *, i: int, extra: int = 0) -> str:
            return sl(buf, j * t * self.rb[buf] + extra, op, i=i)

        def slot(j: int, op: ArtcOperator, i: int, k: int) -> str:
            return sl("EWH", j * self.eslots + k * ps("EWH"), op, i=i)

        rl: list[tuple] = [(g.op, tok("EA", j, g.op, i=0), self._w(g), tok("EKV", j, g.op, i=2)) for g in h.ekv.gemms
              for j in range(S)]
        rl += [(es, tok("HX", j, es, i=0, extra=k * ps("HX")), tok("EKV", j, es, i=1, extra=k * ps("EK")),
                tok("EKV", j, es, i=2), sl("GQ", k * ps("GQ"), es, i=3), tok("ES", j, es, i=4, extra=k * ps("ES")))
               for j in range(S) for k in range(2)]
        rl += [(ec, tok("HX", j, ec, i=0, extra=k * ps("HX")), tok("EKV", j, ec, i=1),
                tok("ES", j, ec, i=2, extra=k * ps("ES")), slot(j, ec, 3, k), tok("HX", j, ec, i=4, extra=k * ps("HX")),
                slot(j + 1, ec, 5, k)) for j in range(S) for k in range(2)]
        nm = [(a, h.rows[n].norm) for a, n in self._row_items(T)]
        return rl + [(op, sl("HX", a * self.rb["HX"], op, i=0), self._gam((self.eng, "a"), op, 1),
                      sl("XN", a * self.rb["XN"], op, i=2)) for a, op in nm]

    def _row_items(self, T: int) -> list[tuple[int, int]]:
        """A chunk's items of the mixers' row operators: (first token, tokens), of ``HC_ROWS`` where the sub-chunk
        operators are SUB's, then of the sub-chunk."""
        t = self._t(T)
        n = HC_ROWS if HC_ROWS in self.sz[t].hc.rows else t
        return [(a, n) for a in range(0, T - T % n, n)] + [(a, t) for a in range(T - T % n, T, t)]

    def _qsa_op(self, T: int) -> QsaPoolOperator:
        """(a chunk of T's: its layers share it)"""
        return next(op for (t, _), op in self._qp.items() if t == T)

    def _draft(self, draft: QwenDraft) -> DrafterPrefill:
        return HcDraftPrefill(draft, self)

    def _qsa_pool(self, T: int, lay: PG.Layout) -> QsaPoolOperator:
        """The pooled keys' operator of a chunk of T over attn_in's layout ``lay`` (its attention layers', its drafter's:
        their parameters the same, ``params``)."""
        key, q = (T, lay.key), self.ov.qsa
        if key not in self._qp:
            self._qp[key] = QsaPoolOperator(T=T, pitch=lay.pitch, ik_off=lay.off["ik"], cs_positions=self.pos_bound + T,
                                            records=records(self.pos_bound), dim=q.dim,
                                            eps=self.cfg.rms_norm_eps, pad=self.KV_PAD // (RING * KEYS),
                                            t_param=CHUNK_T if T >= COLS * RING * KEYS else "")
        return self._qp[key]

    def _qsa_items(self, L: int, T: int, lay: PG.Layout) -> list[tuple]:
        """Attention layer L's pooled keys of a chunk of T (module docstring); none without QSA."""
        q = self.ov.qsa
        if q is None or not self.cfg.attention[L]:
            return []
        op, a, sl = self._qsa_pool(T, lay), self.att.index(L), self._sl
        return [(op, sl("G", 0, op, i=0), sl("PCS", 0, op, i=1), sl("QKN", 8 * q.dim * a, op, i=2),
                 sl("GOBJ", q.recs[L], op, i=3), sl("QR", a * T * 2 * q.dim, op, i=4))]

    def _more_runlists(self) -> dict[tuple[str, int], list[tuple]]:
        """(QSA: the chunks past ``dense`` positions, of the sizes from QSA_MIN, ``QSA_KEYS``: their index queries'
        GEMM, prep, scores and selection, the masked attention; every key the library's positions reach)"""
        q = self.ov.qsa
        if q is None or not self.att or self.ov.max_positions <= q.dense:
            return {}
        self.windows = -(-self.pos_bound // QSA_POS)
        self.qsa_sizes = tuple(T for T in self.sizes if T >= QSA_MIN)
        keys = [k for k, (kind, long) in QSA_KEYS.items()
                if kind <= AP.qsa_kind(self.windows - 1) and (not long or self.windows * KW > QsaSelectOperator.LONG)]
        return {(k, T): self._runlist_of(T, qsa=k) for T in self.qsa_sizes for k in keys}

    def _qsa_ops(self, T: int, key: str) -> SimpleNamespace:
        """A QSA chunk of T's operators (its layers share them): the prep and score of its size, the select and the
        attention of its runlist ``key`` (``QSA_KEYS``)."""
        if (T, key) not in self._qs:
            q, (kind, long) = self.ov.qsa, QSA_KEYS[key]
            if T not in self._qs:
                lay = self.sz[self._t(T)].hc.iq[self.att[0]].layout
                self._qs[T] = SimpleNamespace(
                    prep=QsaPrepOperator(T=T, pitch=lay.pitch, iq_off=lay.off["iq"], cs_positions=self.pos_bound + T,
                                         heads=q.heads, dim=q.dim, eps=self.cfg.rms_norm_eps, t_param=CHUNK_T),
                    score=QsaScoreOperator(T=T, records=records(self.pos_bound), dim=q.dim, t_param=CHUNK_T),
                    select={}, attn={})
            o = self._qs[T]
            if long not in o.select:
                o.select[long] = QsaSelectOperator(T=T, top=q.top, positions=self.pos_bound, long=long,
                                                   t_param=CHUNK_T)
            if kind not in o.attn:
                o.attn[kind] = AP.PrefillAttnOperator(T=T, cfg=self.cfg, head_bytes=self.hb, qsa=kind,
                                                      windows=self.windows, kv_pad=self.kv_pad, t_param=CHUNK_T,
                                                      periodic=True)
            self._qs[(T, key)] = SimpleNamespace(prep=o.prep, score=o.score, select=o.select[long], attn=o.attn[kind])
        return self._qs[(T, key)]

    def _select_items(self, L: int, T: int, key: str) -> list[tuple]:
        """Attention layer L's selection in a QSA chunk of T (module docstring; ``key``: its runlist's): the index
        queries' panels (QP), their blocks' keys (K16), the blocks' bits (BM)."""
        q, a, sl = self.ov.qsa, self.att.index(L), self._sl
        o = self._qsa_ops(T, key)
        pr, sc, se = o.prep, o.score, o.select
        return [(pr, sl("IQ", 0, pr, i=0), sl("PCS", 0, pr, i=1), sl("QKN", 8 * q.dim * a + 4 * q.dim, pr, i=2),
                 sl("QP", 0, pr, i=3)),
                (sc, sl("QP", 0, sc, i=0), sl("GOBJ", q.recs[L], sc, i=1), sl("K16", 0, sc, i=2)),
                (se, sl("K16", 0, se, i=0), sl("BM", 0, se, i=1))]

    def _qsa_key(self, T: int, p0: int) -> str:
        """A chunk of size T at p0's QSA runlist (``QSA_KEYS``): none up to ``dense`` positions, else by its window and
        its rows' blocks."""
        if not self.qsa_sizes or p0 + T <= self.ov.qsa.dense:
            return ""
        if AP.qsa_kind(p0 // QSA_POS) == 1:
            return "qsa"
        return "qsa2l" if QsaSelectOperator.windows_of(p0, T) * KW > QsaSelectOperator.LONG else "qsa2"

    def _chunk_key(self, T: int, p0: int) -> int | tuple[str, int] | tuple[str, int, int]:
        """(a QSA chunk's runlist; past 64 full windows also its copies of the attention's bands, ``_repeats``)"""
        if not (k := self._qsa_key(T, p0)):
            return T
        c = self._qsa_ops(T, k).attn.copies(p0)
        return (k, T, c) if c else (k, T)

    def _repeats(self, key: int | tuple) -> tuple[int | tuple[str, int], dict[ArtcOperator, int] | None]:
        """(a QSA chunk's copies of its attention's bands: ``PrefillAttnOperator.copies``)"""
        if isinstance(key, tuple) and len(key) == 3:
            k, T, c = key
            return (k, T), {self._qsa_ops(T, k).attn: c}
        return key, None

    def _split_key(self, T: int, key: int | tuple[str, int] | tuple[str, int, int] | None) -> int | tuple[str, int]:
        """(a QSA chunk's: its own items per layer)"""
        return key[:2] if isinstance(key, tuple) and key[0].startswith("qsa") else T

    def take(self, T: int, p0: int, n: int) -> int:
        """(with QSA: the tokens up to the end of p0's window of the masks)"""
        return min(T, n, QSA_POS - p0 % QSA_POS) if self.qsa_sizes else min(T, n)

    # ------------------------------------------------------------------
    # Buffers, run
    # ------------------------------------------------------------------

    def _own_sizes(self, own: dict[str, int]) -> None:
        """(and QSA's K16 and BM: the capacity's windows)"""
        super()._own_sizes(own)
        if "BM" in own:
            nw = -(-self.ov.max_positions // QSA_POS)
            own["K16"] = 2 * max(self.qsa_sizes) * KW * nw
            own["BM"] = qsa_mask_bytes(nw)

    def _bind(self) -> None:
        """(and the mixers' gammas: HGAM, bf16 [stream][H] each, ``G_PAD`` zeros after; the Engram's GQ and slots; QSA's key
        norms)"""
        super()._bind()
        dev, ov = self.ov.dev, self.ov
        v = dev.view("HGAM")
        for (L, m), a in self.gam_off.items():
            w = np.zeros(self.gam_bytes // 2, bfloat16)
            w[:self.hc * self.H] = ov.f32(f"{hc_name(L, m)}_norm.weight")
            v[a:a + self.gam_bytes] = w.view(np.uint8)
        dev.flush("HGAM")
        if self.eng is not None:  # (the Engram's gamma_q gamma_k objects; its slots' W parts: the conv's taps, gamma_c)
            p = f"blk.{self.eng}.ple_"
            gq = EG.gq_objects(ov.f32(p + "norm_query.weight") * ov.f32(p + "norm_key.weight"))
            dev.view("GQ")[:gq.size] = gq
            dev.flush("GQ")
            w = EG.slot_weights(ov.f32(p + "conv1d.weight"), ov.f32(p + "norm_conv.weight")).reshape(-1, EG.W_BYTES)
            v = dev.view("EWH")
            for j in range(self.own["EWH"] // self.eslots):
                v[j * self.eslots:(j + 1) * self.eslots].reshape(-1, EG.SLOT)[:, :EG.W_BYTES] = w
            dev.flush("EWH")
            self._en.clear()
        if "QKN" in self.own:  # (the indexer's key and query norms, fp32 [layer][k | q][dim])
            v = dev.view("QKN")
            for a, L in enumerate(self.att):
                w = np.concatenate([ov.f32(f"blk.{L}.indexer.{n}_norm.weight") for n in "kq"]).view(np.uint8)
                v[a * w.size:(a + 1) * w.size] = w
            dev.flush("QKN")

    def _fits_budget(self, T: int, p0: int) -> bool:
        """(and with QSA, past the positions where each query attends every key, ``QsaTransfers.dense``: a QSA size up
        to the end of p0's window of the masks, or the smallest past it, which takes the tokens up to it: ``take``)"""
        q = self.ov.qsa
        if q is not None and self.att and p0 + T > q.dense:
            gap = QSA_POS - p0 % QSA_POS
            if T not in self.qsa_sizes or (T > gap and T != next((t for t in self.qsa_sizes if t >= gap), 0)):
                return False
        return super()._fits_budget(T, p0)

    def params(self, T: int, p0: int, n: int, cs_row: int | None = None, tree: bool = False) -> dict[str, int]:
        """(and QSA's: its records from p0's)"""
        out = super().params(T, p0, n, cs_row, tree)
        if self.ov.qsa is None or not self.att:
            return out
        out |= self._qsa_op(T).params(p0, cs_row)
        if k := self._qsa_key(T, p0):  # (a QSA chunk's selection and masked attention)
            o = self._qsa_ops(T, k)
            out |= o.prep.params(p0, cs_row) | o.score.params(p0) | o.select.params(p0) | o.attn.params(p0, n)
        return out

    def run(  # ty: ignore[incompatible-method-override]  # (no ``hooks``: the chunk's are its own)
            self, x: np.ndarray, p0: int, T: int = 0, *, engram: np.ndarray | Future | None = None) -> None:
        """(``engram``: the Engram's gathered rows of the chunk's positions (n, heads x dim), ``artlite.engram.Engram.
        embed``, or their Future: the chunk starts without them, its first Engram item waits for them; QSA's rings after
        it: ``_qsa_rings``)"""
        T, n = self._size(x.shape[0], p0, T), x.shape[0]
        hooks = None
        if self.eng is not None:
            assert engram is not None, "the Engram's rows of the chunk's tokens"
            self._engram_slots(p0, n, T)
            if isinstance(engram, Future):
                hooks = {self._engram_at(T, p0): lambda: self._engram_rows(engram.result(), n, T)}
            else:
                self._engram_rows(engram, n, T)
        super().run(x, p0, T, hooks=hooks)
        if self.eng is not None:
            self._engram_ring(p0, n, T)
        if self.ov.qsa is not None and self.att:
            self._qsa_rings(p0, n, T)

    @staticmethod
    def carried_bytes(cfg: QwenConfig, *, taps: int = 0, mtp: bool = False) -> int:
        """(the embeddings, the streams' residual and norms; an MTP block's records carry none of their own)"""
        return MAX_T * cfg.hidden_size * (2 * 8 + cfg.hc * (2 * 8 + 9) + 9 * taps) // 8

    def run_group(self, chunks: list[tuple[np.ndarray | Future, int, int]], p0: int, *,
                  engram: list[np.ndarray | Future] | None = None) -> None:
        """(``engram``: each chunk's Engram rows, as ``run``'s, written before its Engram layer's slice; QSA's rings
        after each attention layer's slice)"""
        cs = self._group_chunks(chunks, p0)
        if self.eng is not None:
            assert engram is not None and len(engram) == len(cs), "the Engram's rows of the chunks' tokens"
            for ch, rows in zip(cs, engram, strict=True):
                ch.engram = rows
        self._run_group(cs)

    def _enter(self, i: int, ch: SimpleNamespace, before: tuple[int, SimpleNamespace] | None) -> None:
        """(the Engram's layer: the chunk's slots and rows)"""
        super()._enter(i, ch, before)
        if self.layers[i] == self.eng:
            self._engram_slots(ch.p0, ch.n, ch.T)
            self._engram_rows(ch.engram.result() if isinstance(ch.engram, Future) else ch.engram, ch.n, ch.T)

    def _leave(self, i: int, ch: SimpleNamespace) -> None:
        """(the Engram's layer: the conv's ring into the decode's; an attention layer: its raw keys into QSA's rings)"""
        super()._leave(i, ch)
        L = self.layers[i]
        if L == self.eng:
            self._engram_ring(ch.p0, ch.n, ch.T)
        if self.ov.qsa is not None and L in self.att:
            self._qsa_rings(ch.p0, ch.n, ch.T, [L])

    def hook_points(self, T: int, p0: int, *, first: bool) -> tuple[int, ...]:
        """(a prompt's first chunk: its Engram rows' hook)"""
        eng = (self._engram_at(T, p0),) if first and self.eng is not None else ()
        return (*super().hook_points(T, p0, first=first), *eng)

    def _engram_at(self, T: int, p0: int) -> int:
        """The program item of a chunk's Engram block (its first: the GEMM), where its rows are needed."""
        return self._starts[self._split_key(T, self._chunk_key(T, p0))][self.layers.index(self.eng)]

    def _engram_rows(self, rows: np.ndarray, n: int, T: int) -> None:
        """A chunk's Engram rows as EA's panels, the padding's zero (as PX's: the padding tokens' rows reach the valid
        ones' through blocks that span positions, V's)."""
        assert len(rows) == n, "the Engram's rows of the chunk's tokens"
        dev, rb = self.ov.dev, self.rb["EA"]
        ea = dev.view("EA")
        ea[n // 8 * 8 * rb:T * rb] = 0
        bfp16.pack_panels(np.asarray(rows, np.float32), ea)
        dev.flush("EA", 0, T * rb)

    def _engram_slots(self, p0: int, n: int, T: int) -> None:
        """A chunk's Engram slots: the valid tokens of each call (sub-chunk; those it wrote before kept), the decode's
        ring of the positions before p0 in slot 0's H."""
        dev, t, hc = self.ov.dev, self._t(T), self.hc
        v = dev.view("EWH")
        for j in range(T // t):
            en = max(0, min(t, n - j * t))
            if self._en.get(j) != en:
                self._en[j] = en
                for k in range(COLS * hc):
                    o = j * self.eslots + k * EG.SLOT + 4 * EG.EN_AT
                    v[o:o + 4] = np.array([en], np.int32).view(np.uint8)
                    dev.flush("EWH", o, 4)
        h0 = v[:self.eslots].reshape(COLS * hc, EG.SLOT)[:, EG.OBJ:EG.OBJ + 4 * EG.HIST * EG.CH]
        if p0:
            q = self.ov.hc
            dev.fetch("GOBJ", q.ring, COLS * q.rcol)
            rows0 = EG.ring_rows(dev.view("GOBJ")[q.ring:q.ring + COLS * q.rcol], p0, q.rrows)
            h0[:] = np.ascontiguousarray(rows0).view(np.uint8).reshape(COLS * hc, -1)
        else:
            h0[:] = 0
        dev.flush("EWH", 0, self.eslots)

    def _engram_ring(self, p0: int, n: int, T: int) -> None:
        """The conv's ring after a chunk at p0 with n valid tokens (its slot after the last valid token's call) into the
        decode's (``engram.to_ring``)."""
        dev, q, hc = self.ov.dev, self.ov.hc, self.hc
        j = (n - 1) // self._t(T) + 1
        dev.fetch("EWH", j * self.eslots, self.eslots)
        h = dev.view("EWH")[j * self.eslots:(j + 1) * self.eslots].reshape(COLS, hc, EG.SLOT)
        rows = np.ascontiguousarray(h[..., EG.OBJ:EG.OBJ + 4 * EG.HIST * EG.CH]).view(np.float32)
        EG.to_ring(dev.view("GOBJ")[q.ring:q.ring + COLS * q.rcol], rows.reshape(COLS, hc, EG.HIST, EG.CH), p0 + n,
                   q.rrows)
        dev.flush("GOBJ", q.ring, COLS * q.rcol)

    def _qsa_rings(self, p0: int, n: int, T: int, layers: list[int] | None = None) -> None:
        """The raw keys (QR: [layer][token][dim]) of a chunk of T at p0 with n valid tokens into the decode's rings
        (``qsa_rings``; ``layers``: those attention layers', default all)."""
        q, dev = self.ov.qsa, self.ov.dev
        qsa_rings(q, dev, {L: (dev, "QR", a * T * 2 * q.dim) for a, L in enumerate(self.att)
                           if layers is None or L in layers}, p0, n)

    def hidden(self, i: int, n: int = 1) -> np.ndarray:
        """Rows i .. i + n - 1 (n, hidden) of the last chunk's head mixer output (the LM head's input; bf16 values,
        fp32)."""
        dev, H = self.ov.dev, self.H
        dev.fetch("MX", 2 * i * H, 2 * n * H)
        return dev.view("MX")[2 * i * H:2 * (i + n) * H].view(bfloat16).astype(np.float32).reshape(n, H)

    def streams(self, i: int, n: int = 1) -> np.ndarray:
        """Rows i .. i + n - 1 (n, hc, hidden) of the last chunk's residual before the head mixer (bf16 values,
        fp32; with a drafter, which takes HX after it: its rows, ``HcDraftPrefill.h``)."""
        if isinstance(self.dp, HcDraftPrefill):  # (any drafter of ``_draft``'s)
            return self.dp.h(i, n)
        dev, H, hc = self.ov.dev, self.H, self.hc
        g0, g1 = i // 8, (i + n - 1) // 8 + 1
        blk = 2 * 8 * hc * H
        dev.fetch("HX", g0 * blk, (g1 - g0) * blk)
        x = dev.view("HX")[g0 * blk:g1 * blk].view(bfloat16).astype(np.float32).reshape(g1 - g0, hc, 8, H)
        return x.transpose(0, 2, 1, 3).reshape(-1, hc, H)[i - 8 * g0:i - 8 * g0 + n]

    # ------------------------------------------------------------------
    # Time estimates
    # ------------------------------------------------------------------

    def layer_seconds(self, L: int, p0: int, S: float = 1) -> float:
        """(and its two mixers, the head's after the last layer: ``HC_MIXER_S`` a sub-chunk, ``HC_ROWS_S`` in items of
        ``HC_ROWS``; their ConfigureOps in ``layer_configs``; a QSA chunk's selection: ``QSA_PAIR_S`` per query and
        block, ``QSA_LONG_S`` in the select's long form)"""
        Ss, T = S if S >= 1 else S + SMALL_S * (1 - S), round(S * SUB)
        mix = HC_ROWS_S if T >= HC_ROWS and HC_ROWS in self.sz[self._t(T)].hc.rows else HC_MIXER_S
        s = super().layer_seconds(L, p0, S) + (2 + (L == self.layers[-1])) * Ss * mix
        if self.cfg.attention[L] and (k := self._qsa_key(T, p0)):
            s += (QSA_LONG_S if QSA_KEYS[k][1] else QSA_PAIR_S) * T * (p0 + T) / RING
        return s

    def layer_configs(self, L: int) -> int:
        return super().layer_configs(L) + HC_CONFIGS * (2 + (L == self.layers[-1]))


class HcDraftPrefill(DraftPrefill):
    """The records of a Qwen4 drafter's cache (``draft.QwenDraft`` with hyper-connections) in ``HcPrefill``'s chunks.
    Its row q takes the residual h of q - 1 (hc streams before the head's mixer: HX after the last layer) and x0_s =
    eh_proj [enorm(emb) | hnorm(h)_s] per stream s (hnorm over the hc H of a position). After the head's mixer:

    - h as rows (``prefill.hc.rows.HcRowsOperator``) into DH from its row 1 on: row q of DH holds h_{q - 1} (row 0 the
      carry: the previous chunk's last valid row, zeros at position 0, after decode steps the host's, ``carry_of``);
    - hnorm of DH's rows (``PrefillNormOperator``, E = hc H) as panels into XN, whose token group's row of hc H is hc
      rows of H: the A of eh_proj's hnorm half, 4 T rows in the residual's order [token group][stream][token];
      enorm(emb) (PX) into PXN;
    - eh_proj's halves (``prefill.gemm.plan_phase(k_part=, a_width=)``): the hnorm half over XN's 4 T rows into DZ, the
      enorm half over the tokens into DY (both at eh's output pitch);
    - x0 = DZ + DY (``HcNormOperator(x_pitch=)``, scatter weights of ones: DHW1) into HX, the attention mixer's norms
      into XN (its gamma: DGAM); the mixer's down, lo, up and mix (the model's operators on the drafter's weights; its own
      mix: its up's blocks) into PXN;
    - the attention's input projections into G (rows at the drafter's own layout's pitch: its formats'), QSA's pooled
      keys into the drafter's KEYS (``QsaPoolOperator``: its raw keys into DQR, the decode's rings from them after the
      chunk, ``qsa_rings``) and the records into DKV (the prep of its layout; its pool's and prep's parameters, of the
      same positions, are the model's).

    Its static buffers: DNW (enorm, hnorm), DGAM, DHW1, its slots of PQN and QKN."""

    pf: HcPrefill

    def __init__(self, draft: QwenDraft, prefill: HcPrefill):
        self.d, self.pf = draft, prefill
        cfg, img, H = draft.cfg, draft.image, draft.H
        self.L, self.H, self.hc, self.eps = draft.L, H, cfg.hc, cfg.rms_norm_eps
        r = img.region(self.L, "eh")
        assert not r.half and H % r.kc == 0 and r.n_kc % 2 == 0, "eh_proj's [enorm half | hnorm half]: whole K chunks"
        eh = SimpleNamespace(regions=[r])  # (eh's own pitch: its widest of the sub-chunk sizes')
        self.e_pitch = max(PG.d_pitch(eh, prefill._t(T)) for T in prefill.sizes)
        self.crow = 2 * COLS * self.e_pitch  # (bytes of a row of DZ, DY)
        self.row = 2 * self.hc * H  # (bytes of a row of DH: a position's streams)
        self.wbuf = "W" if draft.w_of is not None else "DW"
        self.carry = np.zeros(self.row, np.uint8)  # (DH's row 0: the last chunk's last valid row's h)
        q = draft.qsa
        self.qkn = 8 * q.dim * len(prefill.att) if q is not None else 0  # (its slot of QKN: after the model's layers')
        self.ops = {t: self._ops(t) for t in sorted({prefill._t(T) for T in prefill.sizes})}

    def _ops(self, t: int) -> SimpleNamespace:
        pf, img, H, hc, eps, L = self.pf, self.d.image, self.H, self.hc, self.eps, self.L
        r = img.region(L, "eh")
        eh = PG.plan_phase(img, r, t, pitch=self.e_pitch, ops=pf._gemms, k_part=r.n_kc // 2, a_width=H)
        assert eh.parts == 2 and [g.part for g in eh.gemms] == [0, 1], "eh_proj as [enorm half | hnorm half]"
        attn = PG.plan_phase(img, img.region(L, "attn_in"), t, ops=pf._gemms)  # (its own layout: G's rows at its pitch)
        up = img.region(L, "hcu_a")
        dp = self.e_pitch if self.e_pitch != H // COLS else 0
        return SimpleNamespace(
            eh=eh, attn=attn, rows=HcRowsOperator(T=t, H=H, hc=hc, t_param=SUB_T),
            nh=PrefillNormOperator(T=t, add=False, E=hc * H, eps=eps, t_param=SUB_T),
            ne=PrefillNormOperator(T=t, add=False, E=H, eps=eps, t_param=SUB_T),
            add={n: HcNormOperator(T=n, H=H, hc=hc, eps=eps, d_pitch=dp, x_pitch=self.e_pitch,
                                   **({"t_param": SUB_T} if n == t else {})) for n in pf.sz[t].hc.rows},
            mix={n: HcMixOperator(T=n, g_pitch=pf.pu, H=H, hc=hc, **HG.gates(up),  # (its formats': its own mix)
                                  **({"t_param": SUB_T} if n == t else {})) for n in pf.sz[t].hc.rows},
            down=HG.down(img.region(L, "hcd_a"), t, pitch=pf.pd, ops=pf._gemms),
            up={T: HG.up(up, T, pitch=pf.pu, ops=pf._gemms, mc_param=CHUNK_T, mc_unit=1)
                for T in pf.sizes if pf._t(T) == t})

    def rows(self) -> dict[str, int]:
        """(its buffers' slices are by bytes: none by the token)"""
        return {}

    def carried(self) -> tuple[str, ...]:
        """(none: its records read the chunk's carried embeddings and residual, PX and HX)"""
        return ()

    def end_items(self, T: int, tok: Tok, sl: Slice) -> list[Item]:
        """A chunk's last items (HX: the last layer's residual): the records (module docstring)."""
        pf, t, H, hc = self.pf, self.pf._t(T), self.H, self.hc
        S, o, rb, crow = T // t, self.ops[t], self.pf.rb, self.crow
        pieces = [(a, n, pf.sz[t].hc.rows[n]) for a, n in pf._row_items(T)]
        hr, nh, ne = o.rows, o.nh, o.ne
        rl: list[tuple] = [(hr, tok("HX", j, hr, i=0), sl("DH", (j * t + 1) * self.row, hr, i=1)) for j in range(S)]
        rl += [(nh, sl("DH", j * t * self.row, nh, i=0), self._nw(1, nh), tok("XN", j, nh, i=2)) for j in range(S)]
        rl += [(ne, tok("PX", j, ne, i=0), self._nw(0, ne), tok("PXN", j, ne, i=2)) for j in range(S)]
        ge, gh = o.eh.gemms
        an = 9 * H // 8  # (bytes of a panel row of H)
        rl += [(gh.op, sl("XN", k * t * an, gh.op, i=0), self._w(gh), sl("DZ", k * t * crow, gh.op, i=2))
               for k in range(hc * S)]
        rl += [(ge.op, tok("PXN", j, ge.op, i=0), self._w(ge), sl("DY", j * t * crow, ge.op, i=2)) for j in range(S)]
        for a, n, _ in pieces:
            op = o.add[n]
            rl.append((op, sl("DZ", a * hc * crow, op, i=0), sl("DY", a * crow, op, i=1), sl("DHW1", a * 4 * hc, op, i=2),
                       sl("DGAM", 0, op, i=3), sl("HX", a * rb["HX"], op, i=4), sl("XN", a * rb["XN"], op, i=5)))
        gd = o.down  # (the attention mixer: ``HcPrefill``'s operators, its down and up on the drafter's weights)
        rl += [(gd.op, tok("XN", j, gd.op, i=0), self._w(gd), tok("CD", j, gd.op, i=2)) for j in range(S)]
        rl += [(r.lo, sl("CD", a * rb["CD"], r.lo, i=0), sl("HL", a * rb["HL"], r.lo, i=1),
                sl("HW", a * rb["HW"], r.lo, i=2)) for a, _, r in pieces]
        gu = o.up[T]
        rl.append((gu.op, sl("HL", 0, gu.op, i=0), self._w(gu), sl("HG", 0, gu.op, i=2)))
        rl += [(mx, sl("XN", a * rb["XN"], mx, i=0), sl("HG", a * rb["HG"], mx, i=1), sl("PXN", a * rb["PXN"], mx, i=2))
               for a, n, _ in pieces for mx in [o.mix[n]]]
        g_rb = 2 * COLS * o.attn.layout.pitch
        rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("G", j, g.op, i=2, row=g_rb))
               for g in o.attn.gemms for j in range(S)]
        q, d, L = self.d.qsa, self.d, self.L
        if q is not None:  # (the pooled keys of the chunk's blocks, its raw keys)
            op = pf._qsa_pool(T, o.attn.layout)
            rl.append((op, sl("G", 0, op, i=0), sl("PCS", 0, op, i=1), sl("QKN", self.qkn, op, i=2),
                       sl("DGOBJ", q.recs[L], op, i=3), sl("DQR", 0, op, i=4)))
        prep = pf._prep(o.attn.layout, T)
        kv0, kv = d.kv_off[L], {"heads": d.ash.kvh, "pitch": d.ash.head_bytes, "pad": pf.prep_pad}
        qn = f"PQN[{pf.qn_off[L]}:{pf.qn_off[L] + 4 * 2 * AP.HD}]"
        qs_g = COLS * 2 * prep.qc * AP.SLOT  # (bytes of a token group's Q slots)
        u = prep.T  # (tokens per prep)
        grp = u // 32 * AP.GROUP
        rl += [(prep, sl("G", j * u * g_rb, prep, i=0), sl("PCS", j * u * 256, prep, i=1), qn,
                sl("QS", j * u // 8 * qs_g, prep, i=3), heads_ref("DKV", kv0 + j * grp, **kv))
               for j in range(T // u if T >= pf.SUB else 1)]
        return rl

    def _nw(self, k: int, op: ArtcOperator) -> str:
        """DNW's norm k: [enorm (H) | hnorm (hc H)] bf16."""
        a = 2 * self.H * (0 if k == 0 else 1)
        return f"DNW[{a}:{a + arg_bytes(op, 1)}]"

    def seconds(self, Ss: float, *, weight_s: float, gemm_s: float, norm_s: float, prep_s: float, cfg_s: float) -> float:
        """(h's rows and hnorm by the hc H, enorm, the combine and the mixer as ``HcPrefill``'s, eh_proj's halves: the
        hnorm half's weights per stream)"""
        img = self.d.image
        eh = img.region(self.L, "eh").read_bytes
        wbytes = eh // 2 * (1 + self.hc) + img.region(self.L, "attn_in").read_bytes
        return Ss * (weight_s * wbytes + (2 + self.hc) * gemm_s + (1 + 2 * self.hc) * norm_s * self.H
                     + HC_MIXER_S + prep_s * self.d.cfg.num_attention_heads) + 14 * cfg_s

    def static(self, dev: OverlayDevice, ov: QwenOverlay) -> None:
        """DNW, DGAM, DHW1 (hi 1, lo 0), its q / k norms in PQN and its indexer's norms in QKN."""
        d, b, H, hc = self.d, f"blk.{self.L}.", self.H, self.hc
        nw = np.concatenate([d.f32(b + "nextn.enorm.weight"), d.f32(b + "nextn.hnorm.weight")]).astype(bfloat16)
        gam = np.zeros(hc * H + G_PAD, bfloat16)
        gam[:hc * H] = d.f32(b + "hc_attn_norm.weight")
        for name, v in (("DNW", nw.view(np.uint8)), ("DGAM", gam.view(np.uint8))):
            dev.view(name)[:v.size] = v
            dev.flush(name)
        w = dev.view("DHW1").view(np.uint16)
        w[0::2], w[1::2] = np.array(1, bfloat16).view(np.uint16), 0
        dev.flush("DHW1")
        o = self.pf.qn_off[self.L]
        qn = np.concatenate([d.f32(b + "attn_q_norm.weight"), d.f32(b + "attn_k_norm.weight")])
        dev.view("PQN")[o:o + qn.nbytes] = qn.view(np.uint8)
        dev.flush("PQN")
        if d.qsa is not None:
            w = np.concatenate([d.f32(f"{b}indexer.{n}_norm.weight") for n in "kq"]).view(np.uint8)
            dev.view("QKN")[self.qkn:self.qkn + w.size] = w
            dev.flush("QKN")

    def before(self, dev: OverlayDevice, p0: int, T: int) -> None:
        """DH's row 0: the carry (the last chunk's, zeros at 0)."""
        if p0 == 0:
            self.carry[:] = 0
        dev.view("DH")[:self.row] = self.carry
        dev.flush("DH", 0, self.row)

    def carry_of(self, h: np.ndarray) -> None:
        """The carry of a chunk after decode steps: h (hc hidden) the residual of the position before it."""
        self.carry[:] = np.asarray(h, np.float32).astype(bfloat16).view(np.uint8)

    def h(self, i: int, n: int = 1) -> np.ndarray:
        """The residual (n, hc, hidden) fp32 of the last chunk's rows i .. i + n - 1 (DH's rows from i + 1)."""
        dev = self.pf.ov.dev
        dev.fetch("DH", (i + 1) * self.row, n * self.row)
        v = dev.view("DH")[(i + 1) * self.row:(i + 1 + n) * self.row]
        return v.view(bfloat16).astype(np.float32).reshape(n, self.hc, self.H)

    def after(self, dev: OverlayDevice, p0: int, n: int, T: int) -> None:
        """The next chunk's carry (h of its last valid row); the drafter's rings of QSA's raw keys and of V."""
        o = self.row * n
        dev.fetch("DH", o, self.row)
        self.carry[:] = dev.view("DH")[o:o + self.row]
        q = self.d.qsa
        if q is not None:
            qsa_rings(q, self.d.dev, {self.L: (dev, "DQR", 0)}, p0, n)
        self.d.vring.from_prefill.add(self.L)

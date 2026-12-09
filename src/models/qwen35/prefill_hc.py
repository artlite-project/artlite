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
(``QwenPrefill``'s): the residual is a step's own, from its tokens' embeddings.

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
window of QSA_POS positions, ("qsa2", T) in a later one): per attention layer also the attn_iq GEMM (IQ), then after the
pool ``QsaPrepOperator`` (QP), ``QsaScoreOperator`` (K16: every query against every block of KEYS up to the chunk's
end), ``QsaSelectOperator`` (BM) and the masked attention (``PrefillAttnOperator(qsa=)``). Its valid tokens lie in one
window (``take``: a chunk that would cross a window's end takes the tokens up to it; its padding may cross); the planner
gives such a chunk only sizes up to the window's end or the smallest past it (``_fits_budget``)."""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode.hc import hc_name
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.operators.util import arg_bytes
from artlite.prefill import attn256 as AP
from artlite.prefill import gemm as PG
from artlite.prefill.hc import engram as EG
from artlite.prefill.hc import gemm as HG
from artlite.prefill.hc.lo import HcLoOperator
from artlite.prefill.hc.mix import HcMixOperator
from artlite.prefill.hc.norm import G_PAD, HcNormOperator
from artlite.prefill.qsa import (
    KEYS,
    RING,
    WINDOW,
    QsaPoolOperator,
    QsaPrepOperator,
    QsaScoreOperator,
    QsaSelectOperator,
)

from .overlay import QwenOverlay
from .prefill import SMALL_S, SUB, QwenPrefill

# a mixer's five operators per sub-chunk of 256 tokens (measured, Strix Halo: HcNorm 189, down 139, HcLo 42, up 156,
# HcMix 145 us), and its ConfigureOps
HC_MIXER_S, HC_CONFIGS = 0.671e-3, 5
HC_ROWS = 512  # tokens of a mixer's row operators' items in chunks from that size on (alone, per 256 tokens:
# HcNorm 192 -> 168 us, HcLo 43 -> 31, HcMix 144 -> 130 against items of 256; the down's A stays resident: 256)
HC_ROWS_S = 0.536e-3  # a mixer per sub-chunk with items of HC_ROWS (a 4096 chunk's kinds alone: HcNorm 163, down 129,
# HcLo 27, up 129, HcMix 89 us)
QSA_POS = 32 * WINDOW  # positions of a window of QSA's masks (a QSA chunk's valid tokens in one)
QSA_MIN = 128  # the smallest QSA chunk (the score's: a column's 128 queries)
QSA_KEYS = {1: "qsa", 2: "qsa2"}  # QSA chunks' runlists (``PrefillAttnOperator``'s qsa: in window 0, later)
QSA_PAIR_S = 1.6e-10  # a QSA chunk's selection per query and block (score, K16 written and read, select)


class HcPrefill(QwenPrefill):
    """The prefill of a Qwen4 overlay (module docstring); ``QwenPrefill``'s ``sizes``, no drafter."""

    def __init__(self, overlay: QwenOverlay, *, sizes: tuple[int, ...] | None = None):
        cfg, img = overlay.cfg, overlay.image
        assert cfg.hc and cfg.moe, "a Qwen4 overlay"
        e = cfg.engram
        self.eng = e.layer if e is not None and e.layer in overlay.layers else None  # (the Engram's layer in the slice)
        self._en: dict[int, int] = {}  # (the slots' valid tokens as written: ``_engram_slots``)
        self.hc, self.rank = cfg.hc, cfg.hc_rank
        self.mixers = [(L, m) for L in overlay.layers for m in ("a", "f")] + [(-1, "h")]
        down = [img.region(L, f"hcd_{m}") for L, m in self.mixers]
        up = [img.region(L, f"hcu_{m}") for L, m in self.mixers]
        ts = {min(T, SUB) for T in (sizes or (SUB,))} | {SUB}
        self.pd = max(HG.down_pitch(r, t) for r in down for t in ts)  # (CD's columns per column: the downs' C)
        self.pu = max(HG.up_pitch(r) for r in up)  # (HG's: the ups' C)
        self.g_blk = {(L, m): r.blocks[0].tiles * r.blocks[0].G * r.blocks[0].R for (L, m), r in zip(self.mixers, up,
                                                                                                    strict=True)}
        self.gam_bytes = 2 * (self.hc * cfg.hidden_size + G_PAD)
        self.gam_off = {k: i * self.gam_bytes for i, k in enumerate(self.mixers)}
        self._qp: dict[tuple, QsaPoolOperator] = {}
        self._qs: dict[tuple, object] = {}  # (QSA chunks' operators: ``_qsa_ops``)
        self.qsa_sizes: tuple[int, ...] = ()  # (sizes with QSA chunks past ``dense``: ``_more_runlists``)
        self.windows = 0  # (the masks' windows: the positions' of QSA_POS)
        super().__init__(overlay, sizes=sizes)
        assert self.kh == self.H and not self.paro and not self.drafters, "the mixers' panels: the blocks' K"

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def _size_ops(self, t: int) -> SimpleNamespace:
        """(and the mixers' operators: ``hc``)"""
        o = super()._size_ops(t)
        cfg, img, H, eps = self.cfg, self.img, self.H, self.cfg.rms_norm_eps

        def rows(n: int) -> SimpleNamespace:  # (the row operators of n tokens)
            def mix(m: str, **kw: object) -> HcMixOperator:
                return HcMixOperator(T=n, g_pitch=self.pu, H=H, hc=self.hc,
                                     g_blk=self.g_blk[(self.layers[0], m) if m != "h" else (-1, m)], **kw)

            return SimpleNamespace(
                init=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps, mode="init"),
                add_y=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps, d_pitch=o.d_pitch if o.d_pitch != H // COLS else 0),
                add_dl=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps),
                norm=HcNormOperator(T=n, H=H, hc=self.hc, eps=eps, mode="norm"),
                lo=HcLoOperator(T=n, pitch=self.pd, rank=self.rank, hc=self.hc),
                lo_h=HcLoOperator(T=n, pitch=self.pd, rank=self.rank, hc=self.hc, inject=False),
                mix={"a": mix("a"), "f": mix("f", panels=2, rows=True), "h": mix("h", panels=0, rows=True)})

        big = t == SUB and any(T >= HC_ROWS for T in self.sizes)
        o.hc = SimpleNamespace(
            rows={n: rows(n) for n in ((t, HC_ROWS) if big else (t,))},
            down={(L, m): HG.down(img, img.region(L, f"hcd_{m}"), t, pitch=self.pd, ops=self._gemms)
                  for L, m in self.mixers},
            # (the downs of a chunk of several sub-chunks as one item over it where its plan at T keeps the columns)
            down_T={T: {(L, m): d for L, m in self.mixers
                        if (d := HG.down(img, img.region(L, f"hcd_{m}"), T, pitch=self.pd, ops=self._gemms)).op.out_cols
                        == HG.down(img, img.region(L, f"hcd_{m}"), t, pitch=self.pd, ops=self._gemms).op.out_cols}
                    for T in self.sizes if self._t(T) == t and T > t},
            up={T: {(L, m): HG.up(img, img.region(L, f"hcu_{m}"), T, pitch=self.pu, ops=self._gemms)
                    for L, m in self.mixers} for T in self.sizes if self._t(T) == t})
        if self.ov.qsa is not None:  # (QSA chunks: the index queries' GEMM after each attention layer's attn_in)
            o.hc.iq = {L: PG.plan_phase(img, img.region(L, "attn_iq"), t, ops=self._gemms) for L in self.att}
        assert len({self.g_blk[k] for k in self.mixers if k[1] == "a"}) == 1 and cfg.hc_rank == 256
        if self.eng is not None:  # (the Engram: its GEMM, sums, combine, the attention mixer's norm after it)
            ekv = PG.plan_phase(img, img.region(self.eng, "ekv"), t, ops=self._gemms)
            lay = ekv.layout
            o.hc.ekv = ekv
            o.hc.es = EG.EngramSumsOperator(T=t, e_pitch=lay.pitch, key_off=lay.off["key"], val_off=lay.off["value"],
                                            H=H, hc=self.hc)
            o.hc.ec = EG.EngramCombineOperator(T=t, e_pitch=lay.pitch, val_off=lay.off["value"], H=H, hc=self.hc,
                                               eps=eps)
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

    def _gam(self, key: tuple[int, str], op: object, i: int) -> str:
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
                    qsa: int = 0) -> list[tuple]:
        """(module docstring; ``qsa``: a QSA chunk's, ``QSA_KEYS``)"""
        assert not (packed or tree or fresh), "Qwen4: chunks of one sequence"
        sl, t = self._sl, self._t(T)
        S, o = T // t, self.sz[t]
        h = o.hc

        def tok(buf: str, j: int, op: object, *, i: int, row: int = 0) -> str:
            return sl(buf, j * t * (row or self.rb[buf]), op, i=i)

        def ta(buf: str, a: int, op: object, *, i: int, row: int = 0) -> str:  # (from the chunk's token a)
            return sl(buf, a * (row or self.rb[buf]), op, i=i)

        pieces = [(a, n, h.rows[n]) for a, n in self._row_items(T)]  # (the row operators' items)

        def mixer(L: int, m: str) -> list[tuple]:  # (down, lo, up, mix: from XN to the block's input)
            gd, gw = h.down[(L, m)], h.down_T.get(T, {}).get((L, m))
            out = {"a": [("PXN", 2)], "f": [("PXM", 2), ("PXR", 3)], "h": [("MX", 2)]}[m]
            rl = [(gw.op, ta("XN", 0, gw.op, i=0), self._w(gw), ta("CD", 0, gw.op, i=2))] if gw is not None else \
                [(gd.op, tok("XN", j, gd.op, i=0), self._w(gd), tok("CD", j, gd.op, i=2)) for j in range(S)]
            for a, _, r in pieces:
                lo = r.lo_h if m == "h" else r.lo
                rl.append((lo, ta("CD", a, lo, i=0), ta("HL", a, lo, i=1), *([ta("HW", a, lo, i=2)] if m != "h" else [])))
            gu = h.up[T][(L, m)]
            rl.append((gu.op, ta("HL", 0, gu.op, i=0), self._w(gu), ta("HG", 0, gu.op, i=2)))
            rl += [(r.mix[m], ta("XN", a, r.mix[m], i=0), ta("HG", a, r.mix[m], i=1),
                    *(ta(b, a, r.mix[m], i=i) for b, i in out)) for a, _, r in pieces]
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
                rl += self._select_items(L, T)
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
        key = (QSA_KEYS[qsa], T) if qsa else T
        self._starts[key] = [*starts, len(rl)]
        self._moe_marks[key] = marks
        return rl

    def _engram_items(self, T: int) -> list[tuple]:
        """The Engram of a chunk of T (module docstring): its GEMM, per stream pair i its sums and combines (the pair's
        slices shifted: ``engram.pair_shift``), the attention mixer's norm."""
        sl, t = self._sl, self._t(T)
        S, h = T // t, self.sz[t].hc
        es, ec = h.es, h.ec
        ps = lambda b: EG.pair_shift(b, t, self.H, self.hc)

        def tok(buf: str, j: int, op: object, *, i: int, extra: int = 0) -> str:
            return sl(buf, j * t * self.rb[buf] + extra, op, i=i)

        def slot(j: int, op: object, i: int, k: int) -> str:
            return sl("EWH", j * self.eslots + k * ps("EWH"), op, i=i)

        rl = [(g.op, tok("EA", j, g.op, i=0), self._w(g), tok("EKV", j, g.op, i=2)) for g in h.ekv.gemms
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

    def _qsa_items(self, L: int, T: int, lay: PG.Layout) -> list[tuple]:
        """Attention layer L's pooled keys of a chunk of T (module docstring); none without QSA."""
        q = self.ov.qsa
        if q is None or not self.cfg.attention[L]:
            return []
        key = (T, lay.key)
        if key not in self._qp:
            self._qp[key] = QsaPoolOperator(T=T, pitch=lay.pitch, ik_off=lay.off["ik"],
                                            cs_positions=self.ov.max_positions + T, records=q.nrec, dim=q.dim,
                                            eps=self.cfg.rms_norm_eps, pad=self.KV_PAD // (RING * KEYS))
        op, a, sl = self._qp[key], self.att.index(L), self._sl
        return [(op, sl("G", 0, op, i=0), sl("PCS", 0, op, i=1), sl("QKN", 8 * q.dim * a, op, i=2),
                 sl("GOBJ", q.recs[L], op, i=3), sl("QR", a * T * 2 * q.dim, op, i=4))]

    def _more_runlists(self) -> dict[tuple[str, int], list[tuple]]:
        """(QSA: the chunks past ``dense`` positions, of the sizes from QSA_MIN, ``QSA_KEYS``: their index queries'
        GEMM, prep, scores and selection, the masked attention; a window's of the capacity's)"""
        q, mp = self.ov.qsa, self.ov.max_positions
        if q is None or not self.att or mp <= q.dense:
            return {}
        self.windows = -(-mp // QSA_POS)
        self.qsa_sizes = tuple(T for T in self.sizes if T >= QSA_MIN)
        return {(QSA_KEYS[k], T): self._runlist_of(T, qsa=k) for T in self.qsa_sizes for k in (1, 2)[:self.windows]}

    def _qsa_ops(self, T: int, k: int) -> SimpleNamespace:
        """A QSA chunk of T's operators (its layers share them): the prep, score and select of its size, the attention
        of its kind k (``QSA_KEYS``)."""
        if (T, k) not in self._qs:
            q, ov = self.ov.qsa, self.ov
            if T not in self._qs:
                lay = self.sz[self._t(T)].hc.iq[self.att[0]].layout
                self._qs[T] = SimpleNamespace(
                    prep=QsaPrepOperator(T=T, pitch=lay.pitch, iq_off=lay.off["iq"], cs_positions=ov.max_positions + T,
                                         heads=q.heads, dim=q.dim, eps=self.cfg.rms_norm_eps),
                    score=QsaScoreOperator(T=T, nb=8 * WINDOW * self.windows, records=q.nrec, dim=q.dim),
                    select=QsaSelectOperator(T=T, windows=self.windows, top=q.top))
            self._qs[(T, k)] = SimpleNamespace(**vars(self._qs[T]), attn=AP.PrefillAttnOperator(
                T=T, cfg=self.cfg, head_bytes=ov.ash.head_bytes, qsa=k, windows=self.windows, kv_pad=self.kv_pad))
        return self._qs[(T, k)]

    def _select_items(self, L: int, T: int) -> list[tuple]:
        """Attention layer L's selection in a QSA chunk of T (module docstring): the index queries' panels (QP), their
        blocks' keys (K16), the blocks' bits (BM)."""
        q, a, sl = self.ov.qsa, self.att.index(L), self._sl
        o = self._qsa_ops(T, 1)
        pr, sc, se = o.prep, o.score, o.select
        return [(pr, sl("IQ", 0, pr, i=0), sl("PCS", 0, pr, i=1), sl("QKN", 8 * q.dim * a + 4 * q.dim, pr, i=2),
                 sl("QP", 0, pr, i=3)),
                (sc, sl("QP", 0, sc, i=0), sl("GOBJ", q.recs[L], sc, i=1), sl("K16", 0, sc, i=2)),
                (se, sl("K16", 0, se, i=0), sl("BM", 0, se, i=1))]

    def _qsa_kind(self, T: int, p0: int) -> int:
        """A chunk of size T at p0's QSA kind (``QSA_KEYS``): 0 up to ``dense`` positions, 1 in window 0, else 2."""
        if not self.qsa_sizes or p0 + T <= self.ov.qsa.dense:
            return 0
        return 1 if p0 < QSA_POS else 2

    def _chunk_key(self, T: int, p0: int) -> int | tuple[str, int]:
        k = self._qsa_kind(T, p0)
        return (QSA_KEYS[k], T) if k else T

    def _split_key(self, T: int, key: int | tuple[str, int] | None) -> int | tuple[str, int]:
        """(a QSA chunk's: its own items per layer)"""
        return key if isinstance(key, tuple) and key[0] in QSA_KEYS.values() else T

    def take(self, T: int, p0: int, n: int) -> int:
        """(with QSA: the tokens up to the end of p0's window of the masks)"""
        return min(T, n, QSA_POS - p0 % QSA_POS) if self.qsa_sizes else min(T, n)

    # ------------------------------------------------------------------
    # Buffers, run
    # ------------------------------------------------------------------

    def _bind(self) -> None:
        """(and the mixers' gammas: HGAM, bf16 [stream][H] each, ``G_PAD`` zeros after; the Engram's GQ and slots; QSA's key
        norms)"""
        super()._bind()
        dev, ov = self.ov.dev, self.ov
        v = dev.view("HGAM")
        for (L, m), a in self.gam_off.items():
            w = np.zeros(self.gam_bytes // 2, bfloat16)
            w[:self.hc * self.H] = ov._f32(f"{hc_name(L, m)}_norm.weight")
            v[a:a + self.gam_bytes] = w.view(np.uint8)
        dev.flush("HGAM")
        if self.eng is not None:  # (the Engram's gamma_q gamma_k objects; its slots' W parts: the conv's taps, gamma_c)
            p = f"blk.{self.eng}.ple_"
            gq = EG.gq_objects(ov._f32(p + "norm_query.weight") * ov._f32(p + "norm_key.weight"))
            dev.view("GQ")[:gq.size] = gq
            dev.flush("GQ")
            w = EG.slot_weights(ov._f32(p + "conv1d.weight"), ov._f32(p + "norm_conv.weight")).reshape(-1, EG.W_BYTES)
            v = dev.view("EWH")
            for j in range(self.own["EWH"] // self.eslots):
                v[j * self.eslots:(j + 1) * self.eslots].reshape(-1, EG.SLOT)[:, :EG.W_BYTES] = w
            dev.flush("EWH")
            self._en.clear()
        if "QKN" in self.own:  # (the indexer's key and query norms, fp32 [layer][k | q][dim])
            v = dev.view("QKN")
            for a, L in enumerate(self.att):
                w = np.concatenate([ov._f32(f"blk.{L}.indexer.{n}_norm.weight") for n in "kq"]).view(np.uint8)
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
        if k := self._qsa_kind(T, p0):  # (a QSA chunk's selection and masked attention)
            o = self._qsa_ops(T, k)
            out |= o.prep.params(p0, cs_row) | o.score.params(p0) | o.select.params(p0) | o.attn.params(p0, n)
        return out

    def run(self, x: np.ndarray, p0: int, T: int = 0, *, engram: np.ndarray | Future | None = None) -> None:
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

    def hook_points(self, T: int, p0: int, *, first: bool) -> tuple[int, ...]:
        """(a prompt's first chunk: its Engram rows' hook)"""
        eng = (self._engram_at(T, p0),) if first and self.eng is not None else ()
        return (*super().hook_points(T, p0, first=first), *eng)

    def _engram_at(self, T: int, p0: int) -> int:
        """The program item of a chunk's Engram block (its first: the GEMM), where its rows are needed."""
        return self._starts[self._chunk_key(T, p0)][self.layers.index(self.eng)]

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
            rows0 = EG.ring_rows(dev.view("GOBJ")[q.ring:q.ring + COLS * q.rcol], p0)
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
        EG.to_ring(dev.view("GOBJ")[q.ring:q.ring + COLS * q.rcol], rows.reshape(COLS, hc, EG.HIST, EG.CH), p0 + n)
        dev.flush("GOBJ", q.ring, COLS * q.rcol)

    def _qsa_rings(self, p0: int, n: int, T: int) -> None:
        """The raw keys (QR) of a chunk of T at p0 with n valid tokens, from the last complete block's first position
        on, into the decode's rings of their blocks' parities (fp32 [position % 4][dim]): a step after the chunk pools
        that block again or the open one (``QsaTransfers.pooled``); the positions before p0 are there already."""
        q, dev, P = self.ov.qsa, self.ov.dev, p0 + n
        lo = max(p0, RING * (P // RING - 1))
        row = 2 * q.dim
        g = dev.view("GOBJ")
        for a, L in enumerate(self.att):
            o = a * T * row
            dev.fetch("QR", o + (lo - p0) * row, (P - lo) * row)
            raw = dev.view("QR")[o + (lo - p0) * row:o + (P - p0) * row].view(bfloat16).astype(np.float32)
            for i, pos in enumerate(range(lo, P)):
                r = q.idx[L, pos // RING % 2] + 4 * q.dim * (pos % RING)
                g[r:r + 4 * q.dim] = raw[i * q.dim:(i + 1) * q.dim].view(np.uint8)
            for h in (0, 1):
                dev.flush("GOBJ", q.idx[L, h], RING * 4 * q.dim)

    def hidden(self, i: int, n: int = 1) -> np.ndarray:
        """Rows i .. i + n - 1 (n, hidden) of the last chunk's head mixer output (the LM head's input; bf16 values,
        fp32)."""
        dev, H = self.ov.dev, self.H
        dev.fetch("MX", 2 * i * H, 2 * n * H)
        return dev.view("MX")[2 * i * H:2 * (i + n) * H].view(bfloat16).astype(np.float32).reshape(n, H)

    def streams(self, i: int, n: int = 1) -> np.ndarray:
        """Rows i .. i + n - 1 (n, hc, hidden) of the last chunk's residual before the head mixer (bf16 values,
        fp32)."""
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
        block)"""
        Ss, T = S if S >= 1 else S + SMALL_S * (1 - S), round(S * SUB)
        mix = HC_ROWS_S if T >= HC_ROWS and HC_ROWS in self.sz[self._t(T)].hc.rows else HC_MIXER_S
        s = super().layer_seconds(L, p0, S) + (2 + (L == self.layers[-1])) * Ss * mix
        if self.cfg.attention[L] and self._qsa_kind(T, p0):
            s += QSA_PAIR_S * T * (p0 + T) / RING
        return s

    def layer_configs(self, L: int) -> int:
        return super().layer_configs(L) + HC_CONFIGS * (2 + (L == self.layers[-1]))

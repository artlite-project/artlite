"""The prefill of Qwen4 (``QwenConfig.hc``): ``QwenPrefill``'s chunks with a residual of ``hc`` streams
(hyper-connections, ``artlite.decode.hc``) around the same GDN, attention and MoE blocks.

The residual lives in HX (bf16, [token group of 8][stream][token][H], ``prefill.hc.norm``). Per sub-chunk, layer-major
as ``QwenPrefill``'s, a mixer m of a layer (its attention mixer "a" before its GDN or attention block, its FFN mixer "f"
before its MoE block; the head's "h" after the last layer) is five operators (``prefill.hc``):

- ``HcNormOperator``: the combine of the block before (x_s += w_s o: its output o, Y's or DL's rows, the scatter
  weights w of that block's mixer, HW) and the norms of x by the mixer's gamma, as the down's A panels (XN); the first
  mixer's from the embeddings (PX: x_s = e); the Engram's layer's from x alone (``prefill.hc.engram``);
- the down (``prefill.hc.gemm.down``: split K, the columns' partial sums into CD), ``HcLoOperator`` (the partials
  summed: silu(lo) as the up's A panels HL, the scatter weights 2 sigmoid(inject) into HW), the up (the gates into HG),
  ``HcMixOperator`` (the block's input: PXN panels for the GDN or attention block's input projections; PXM [hi | lo]
  panels and PXR rows for the MoE block's router, shared expert and gather, ``moe.prefill``'s ``plain``; the head's MX
  rows, which the LM head reads: ``hidden``).

The gammas of the mixers are static (HGAM, ``_bind``). The decode's state after a chunk is the caches' and GDN states'
(``QwenPrefill``'s): the residual is a step's own, from its tokens' embeddings.

QSA (``decode.qsa``): after an attention layer's input projections, ``prefill.qsa.QsaPoolOperator`` over the whole
chunk puts its blocks' pooled keys into the layer's KEYS (the decode's records, from the chunk's first position's on)
and its raw keys into QR ([layer][token][dim] bf16); after the chunk the host copies the raw keys of the positions from
the last complete block's first on into the decode's rings (``_qsa_rings``: the blocks a next step pools)."""

from types import SimpleNamespace

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode.hc import hc_name
from artlite.operators.design import COLS
from artlite.operators.util import arg_bytes
from artlite.prefill import gemm as PG
from artlite.prefill.hc import gemm as HG
from artlite.prefill.hc.lo import HcLoOperator
from artlite.prefill.hc.mix import HcMixOperator
from artlite.prefill.hc.norm import G_PAD, HcNormOperator
from artlite.prefill.qsa import RING, QsaPoolOperator

from .overlay import QwenOverlay
from .prefill import SMALL_S, SUB, QwenPrefill

# a mixer's five operators per sub-chunk of 256 tokens (measured, Strix Halo: HcNorm 189, down 139, HcLo 42, up 156,
# HcMix 145 us), and its ConfigureOps
HC_MIXER_S, HC_CONFIGS = 0.671e-3, 5


class HcPrefill(QwenPrefill):
    """The prefill of a Qwen4 overlay (module docstring); ``QwenPrefill``'s ``sizes``, no drafter."""

    def __init__(self, overlay: QwenOverlay, *, sizes: tuple[int, ...] | None = None):
        cfg, img = overlay.cfg, overlay.image
        assert cfg.hc and cfg.moe, "a Qwen4 overlay"
        if cfg.engram is not None and cfg.engram.layer in overlay.layers:
            raise NotImplementedError("the Engram's layer in a prefill")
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
        super().__init__(overlay, sizes=sizes)
        assert self.kh == self.H and not self.paro and not self.drafters, "the mixers' panels: the blocks' K"

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def _size_ops(self, t: int) -> SimpleNamespace:
        """(and the mixers' operators: ``hc``)"""
        o = super()._size_ops(t)
        cfg, img, H, eps = self.cfg, self.img, self.H, self.cfg.rms_norm_eps

        def mix(m: str, **kw: object) -> HcMixOperator:
            return HcMixOperator(T=t, g_pitch=self.pu, g_blk=self.g_blk[(self.layers[0], m) if m != "h" else (-1, m)],
                                 H=H, hc=self.hc, **kw)

        o.hc = SimpleNamespace(
            init=HcNormOperator(T=t, H=H, hc=self.hc, eps=eps, mode="init"),
            add_y=HcNormOperator(T=t, H=H, hc=self.hc, eps=eps, d_pitch=o.d_pitch if o.d_pitch != H // COLS else 0),
            add_dl=HcNormOperator(T=t, H=H, hc=self.hc, eps=eps),
            lo=HcLoOperator(T=t, pitch=self.pd, rank=self.rank, hc=self.hc),
            lo_h=HcLoOperator(T=t, pitch=self.pd, rank=self.rank, hc=self.hc, inject=False),
            mix={"a": mix("a"), "f": mix("f", panels=2, rows=True), "h": mix("h", panels=0, rows=True)},
            down={(L, m): HG.down(img, img.region(L, f"hcd_{m}"), t, pitch=self.pd, ops=self._gemms)
                  for L, m in self.mixers},
            up={(L, m): HG.up(img, img.region(L, f"hcu_{m}"), t, pitch=self.pu, ops=self._gemms)
                for L, m in self.mixers})
        assert len({self.g_blk[k] for k in self.mixers if k[1] == "a"}) == 1 and cfg.hc_rank == 256
        return o

    def _rows(self) -> None:
        """(and the mixers' buffers)"""
        super()._rows()
        H, hc = self.H, self.hc
        self.rb |= {"HX": 2 * hc * H, "XN": hc * H * 9 // 8, "CD": 2 * COLS * self.pd, "HL": self.rank * 9 // 8,
                    "HW": 2 * 2 * hc, "HG": 2 * COLS * self.pu, "MX": 2 * H, "DL": 2 * H}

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

    def _runlist_of(self, T: int, *, packed: bool = False, tree: bool = False, fresh: bool = False) -> list[tuple]:
        """(module docstring)"""
        assert not (packed or tree or fresh), "Qwen4: chunks of one sequence"
        sl, t = self._sl, self._t(T)
        S, o = T // t, self.sz[t]
        h = o.hc

        def tok(buf: str, j: int, op: object, *, i: int, row: int = 0) -> str:
            return sl(buf, j * t * (row or self.rb[buf]), op, i=i)

        def mixer(L: int, m: str) -> list[tuple]:  # (down, lo, up, mix: from XN to the block's input)
            gd, gu, lo, mx = h.down[(L, m)], h.up[(L, m)], h.lo_h if m == "h" else h.lo, h.mix[m]
            out = {"a": [("PXN", 2)], "f": [("PXM", 2), ("PXR", 3)], "h": [("MX", 2)]}[m]
            rl = [(gd.op, tok("XN", j, gd.op, i=0), self._w(gd), tok("CD", j, gd.op, i=2)) for j in range(S)]
            rl += [(lo, tok("CD", j, lo, i=0), tok("HL", j, lo, i=1), *([tok("HW", j, lo, i=2)] if m != "h" else []))
                   for j in range(S)]
            rl += [(gu.op, tok("HL", j, gu.op, i=0), self._w(gu), tok("HG", j, gu.op, i=2)) for j in range(S)]
            rl += [(mx, tok("XN", j, mx, i=0), tok("HG", j, mx, i=1), *(tok(b, j, mx, i=i) for b, i in out))
                   for j in range(S)]
            return rl

        def combine(L: int, m: str, ob: str, row: int) -> list[tuple]:  # (the block's output into x; the next norms)
            op = h.add_y if ob == "Y" else h.add_dl
            nxt = self._next(L, m)
            return [(op, tok("HX", j, op, i=0), tok(ob, j, op, i=1, row=row), tok("HW", j, op, i=2),
                     self._gam(nxt, op, 3), tok("HX", j, op, i=4), tok("XN", j, op, i=5)) for j in range(S)]

        L0 = self.layers[0]
        rl: list[tuple] = [(h.init, tok("PX", j, h.init, i=0), self._gam((L0, "a"), h.init, 1),
                            tok("HX", j, h.init, i=2), tok("XN", j, h.init, i=3)) for j in range(S)]
        starts, marks = [], []
        for L in self.layers:
            starts.append(len(rl))
            rl += mixer(L, "a")
            kind = self._phases(L)[0]
            p_in = o.plans[(L, kind)]
            g_rb, a_rb = self.rb_g[kind], self.rb_a[kind]
            rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("G", j, g.op, i=2, row=g_rb))
                   for g in p_in.gemms for j in range(S)]
            rl += self._qsa_items(L, T, p_in.layout)
            rl += self._block_items(L, T, p_in)
            out = o.plans[(L, self._phases(L)[1])]
            assert out.parts == 1, "a mixer's out projection in one part"
            (g,) = out.gemms
            rl += [(g.op, tok("A", j, g.op, i=0, row=a_rb), self._w(g), tok("Y", j, g.op, i=2, row=o.rb_y))
                   for j in range(S)]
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
        self._starts[T] = [*starts, len(rl)]
        self._moe_marks[T] = marks
        return rl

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
                                            eps=self.cfg.rms_norm_eps)
        op, a, sl = self._qp[key], self.att.index(L), self._sl
        return [(op, sl("G", 0, op, i=0), sl("PCS", 0, op, i=1), sl("QKN", 4 * q.dim * a, op, i=2),
                 sl("GOBJ", q.recs[L], op, i=3), sl("QR", a * T * 2 * q.dim, op, i=4))]

    # ------------------------------------------------------------------
    # Buffers, run
    # ------------------------------------------------------------------

    def _bind(self) -> None:
        """(and the mixers' gammas: HGAM, bf16 [stream][H] each, ``G_PAD`` zeros after)"""
        super()._bind()
        dev, ov = self.ov.dev, self.ov
        v = dev.view("HGAM")
        for (L, m), a in self.gam_off.items():
            w = np.zeros(self.gam_bytes // 2, bfloat16)
            w[:self.hc * self.H] = ov._f32(f"{hc_name(L, m)}_norm.weight")
            v[a:a + self.gam_bytes] = w.view(np.uint8)
        dev.flush("HGAM")
        if "QKN" in self.own:  # (the indexer's key norms, fp32 [layer][dim])
            v = dev.view("QKN")
            for a, L in enumerate(self.att):
                w = ov._f32(f"blk.{L}.indexer.k_norm.weight").view(np.uint8)
                v[a * w.size:(a + 1) * w.size] = w
            dev.flush("QKN")

    def params(self, T: int, p0: int, n: int, cs_row: int | None = None, tree: bool = False) -> dict[str, int]:
        """(and QSA's: its records from p0's)"""
        out = super().params(T, p0, n, cs_row, tree)
        return out | (self._qsa_op(T).params(p0, cs_row) if self.ov.qsa is not None and self.att else {})

    def run(self, x: np.ndarray, p0: int, T: int = 0) -> None:
        """(and QSA's rings after it: ``_qsa_rings``)"""
        T = self._size(x.shape[0], p0, T)
        super().run(x, p0, T)
        if self.ov.qsa is not None and self.att:
            self._qsa_rings(p0, x.shape[0], T)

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
        """(and its two mixers, the head's after the last layer: ``HC_MIXER_S`` a sub-chunk; their ConfigureOps in
        ``layer_configs``)"""
        Ss = S if S >= 1 else S + SMALL_S * (1 - S)
        return super().layer_seconds(L, p0, S) + (2 + (L == self.layers[-1])) * Ss * HC_MIXER_S

    def layer_configs(self, L: int) -> int:
        return super().layer_configs(L) + HC_CONFIGS * (2 + (L == self.layers[-1]))

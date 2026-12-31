"""The chunk prefill of an attention model with MoE layers (``FlashMoePrefill``; the models': ``flint.prefill``,
``minicpm5.prefill``): a prompt chunk of up to ``MAX_T`` tokens through every layer on the decode overlay's buffers
(``moe.overlay.AttentionMoeOverlay``: the weight image, the KV caches), so that the decode continues from the caches the
chunk leaves; the prompt's last token's logits from the LM head alone on the chunk's last output row
(``ModelOverlay.logits_of``).

A chunk of T tokens (``CHUNKS``: ``SMALL``, then multiples of ``SUB``) runs layer-major in sub-chunks of ``SUB``
tokens (a ``SMALL`` chunk is a single sub-chunk of that size): each operator of a layer runs over the sub-chunks back to
back on buffer slices a sub-chunk apart (a ConfigureOp per layer and operator), the attention preps in blocks of
``PREP_SIZES``, the flash attention once over a chunk of up to ``ATTN_T`` tokens, a larger chunk's in parts of
``ATTN_T`` (the attentions' ``part``: each runs at its position and reads its history from the cache, which the preps
first filled with the whole chunk's records). The layers that read every position run ``prefill.attn.GroupAttnOperator``
where it takes the model's shape; its design and its preps' hold for every chunk size (their cores read their item's
tokens from ``FLASH_T`` and ``PREP_T``: a size adds only runtime sequences to the library). A chunk streams the experts'
weights once: from 2048 tokens on the expert GEMMs are weight-bound, so a larger chunk takes them for more tokens. The
residual stream x is bf16 (PX, ``prefill.norm.PrefillNormOperator``; the MoE block gathers its rows). Per layer L (the
decode's order):

- qkv GEMM (``prefill.gemm``) of xn -> G; the attention prep of the layer's kind (``prefill.attn``: q / k RMS-normed
  with their weights per dim where the model has them, rotated by the kind's cos / sin table; Q units into QS, with them
  the sigmoids of an output gate's logits where the model has one, the chunk's K / V records into the layer's cache, a
  sliding-window cache after its guard), the flash attention over the chunk (learned sinks, where the model has them, in
  SK: added to each row's sum at a pass's end; a sliding-window pass streams its window) -> A; o GEMM -> Y;
- a dense layer: norm ``add`` (x += Y, xn = norm(x) ffn_norm), gate_up GEMMs with the SiLU epilogue -> HP, down GEMMs in
  K parts -> F, norm ``add`` (x += F, xn = norm(x) of the next layer's attn_norm);
- an MoE layer: the norm with lo panels (x += Y, PXM = norm(x) ffn_norm as hi + lo panels), the MoE block
  (``moe.prefill.MoEPrefill``: the router, the shared expert, the host's routing between pieces, the gathered norm, the
  experts' GEMMs, the combine -> DL), norm ``add`` (x += DL, xn = norm(x) of the next layer's attn_norm).

The first layer's input norm (``in``) starts the chunk. The control code is assembled on the host from one library ELF
and runs in pieces of whole layers (``prefill.chunks.ChunkPrefill``), an MoE layer in three (the host routes while the
shared expert runs, writes the experts' control streams while the gathered norm runs; without a shared expert the NPU
waits for the routing).

A hidden size that the decode pads (``ModelOverlay.H``: gpt-oss's 2880 in 3072): the residual's rows and the deltas have
the padded width, zeros past the hidden size, the norms' panels ones there (``PrefillNormOperator``'s ``width``: the
GEMMs' biases, ``decode.image.Block.digits``).

Chunks start at a cache group; the padding tokens after the valid ones write cache records that later tokens overwrite.
The attention cores' code pages are reloaded before the next decode step (the chunk's configurations replace them:
``OverlayDevice.stale``).

A model's prefill is a subclass: its chunk sizes, time constants and MoE block's class (class attributes), its
attention's shapes (``_shape``), the kinds of its attention layers (``_layer_kinds``, ``_kind``: one full-attention kind
by default), the keyword arguments of its preps, flash attention and MoE block beyond the shared ones (``_prep``,
``_attn``, ``_moe_options``) and its drafters (``_drafters``)."""

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
from ml_dtypes import bfloat16

from ..operators.base import ArtcOperator
from ..operators.design import COLS
from ..operators.util import arg_bytes
from . import attn as PA
from . import gemm as PG
from .chunks import PIECE_BUDGET_S, ChunkPrefill, heads_ref, positions_bound
from .drafter import DrafterPrefill
from .norm import PrefillNormOperator

PHASES = {"dense": ("qkv", "o", "gate_up", "down"), "moe": ("qkv", "o")}  # (the GEMM phases: an MoE layer's FFN is
# ``moe``'s)
PREP_T, FLASH_T = "pp_t", "pa_t"  # the scratchpad parameters of the tokens of a grouped kind's prep and attention items


@dataclass(frozen=True, kw_only=True)
class LayerKind:
    """One kind of attention layer: ``cs`` its cos / sin table's buffer, ``inv_freq`` its rotated pairs' inverse
    frequencies (the pairs past them: cos 1, sin 0), ``window`` its sliding window in positions (0: all of them),
    ``guard`` the bytes of a KV head's cache before its group 0 (a window's guard), ``wrap`` the groups of a cache that
    is a ring (0: linear)."""

    cs: str
    inv_freq: np.ndarray
    window: int = 0
    guard: int = 0
    wrap: int = 0


class FlashMoePrefill(ChunkPrefill):
    """The prefill of an overlay (its layers) in chunks of the sizes ``CHUNKS`` (those within the overlay's caches);
    ``run`` runs one (module docstring)."""

    SUB, SMALL = 256, (64, 128)  # tokens per sub-chunk (the operators' T); chunk sizes with dedicated operators (short
    # prompts: fewer passes)
    ATTN_T: ClassVar[int] = 2048  # a flash attention item's tokens at most
    PREP_SIZES: ClassVar[tuple[int, ...]] = (1024, 512)  # tokens per attention prep item where a chunk is made of them
    CHUNKS: ClassVar[tuple[int, ...]]  # chunk sizes (a flash attention design per size and kind up to ATTN_T; larger
    # ones: its parts)
    SHARED_KV_RANGE = True  # (the attention's P_FO: one range for every size)
    MOE: ClassVar[type]  # the MoE block's class (``moe.prefill.MoEPrefill``: ``moe`` is above ``prefill``, so the model
    # names it)
    FFN_NORM: ClassVar[str] = "ffn_norm"  # the norm before a layer's FFN
    O_BIAS: ClassVar[bool] = False  # the attention output's biases: added by the MoE layers' norm (its weights [w | b])
    # the time model's constants (``layer_seconds``) beside ``CFG_S`` and ``WEIGHT_S``: a cache record an ``AttnOperator``
    # pass streams (a model whose layers all run ``GroupAttnOperator``: none); an MoE layer's experts per byte of their
    # weights and of their rows
    RECORD_S: ClassVar[float]
    MOE_WEIGHT_S: ClassVar[float]
    MOE_ROW_S: ClassVar[float]
    # a drafter's records (``DrafterPrefill.seconds``): a GEMM item, a norm per hidden unit, the prep per q head
    # (qwen35's fits)
    GEMM_S, NORM_S, PREP_S = 0.056e-3, 43e-9, 17e-6

    def __init__(self, overlay: Any):
        ov = overlay
        s = self._shape(ov)
        super().__init__(overlay, tuple(t for t in self.CHUNKS
                                        if t % ov.pg == 0 and (t <= self.ATTN_T or t % self.ATTN_T == 0)))
        cfg, img, self.H = self.cfg, self.img, ov.H
        self.pad_width = {"width": cfg.hidden_size} if self.H != cfg.hidden_size else {}  # (the norms': module docstring)
        self.layers = ov.layers
        self.kv_layers = list(self.layers)  # (every layer has a separate cache and ring)
        self.shape = s
        self.group = s.pg
        bound = positions_bound(ov.max_positions, self.cfg.max_position_embeddings)
        self.cs_rows, self.cs_bound = ov.max_positions + self.MAX_T, bound + self.MAX_T  # (the table's rows, the
        # operators')
        self.pad = self.KV_PAD // s.pg * s.group  # (the attention's KV arguments past a layer's caches: the overlay's
        # padding)
        self.prep_pad = self.SUB // s.pg * s.group  # (the preps': a sub-chunk's groups, as ``LfmPrefill``'s)
        self.kinds = self._layer_kinds()
        # (per KV head, a guard included: the operators' at the library's bound, the overlay's pitch per run)
        self.kv_bytes = {self._kind(L): ov.kv_bytes(L, bound) for L in self.layers}
        self.kv_pitch = {self._kind(L): ov.kv_bytes(L) for L in self.layers}
        kinds = sorted(self.kv_bytes)
        moe = [L for L in self.layers if cfg.moe_layer(L)]
        self.moe = self.MOE(img, layers=moe, sizes=self.sizes, sub=self.SUB, eps=cfg.rms_norm_eps,
                            **({"hidden": self.H} if self.pad_width else {}), **({"delta_bias": True} if self.O_BIAS else {}),
                            **self._moe_options()) if moe else None
        self._moe_marks: dict[int, list[tuple[int, tuple[int, int, int]]]] = {}
        self._starts: dict[int, list[int]] = {}
        self._gemms: dict[tuple, object] = {}  # (one object per distinct GEMM)
        self._k_parts: dict[tuple, int] = {}  # (per region shape and size: output projections in resident K parts)
        self.grouped = {k: not kind.window and PA.GroupAttnOperator.takes(s) for k, kind in self.kinds.items()}
        self.sz = {t: self._size_ops(t) for t in sorted({self._t(T) for T in self.sizes})}
        self.plans = self.sz[self.SUB].plans if self.SUB in self.sz else self.sz[max(self.sz)].plans
        self.drafters: list[DrafterPrefill] = self._drafters()
        self.attn = {(k, T): self._attn(k, T) for k in kinds for T in self.sizes if T <= self.ATTN_T}
        # (a larger chunk's parts: part 0 uses the ATTN_T design, the others separate parameters)
        big, a = self.sizes[-1], self.ATTN_T
        self.parts = {(k, j): self.attn[(k, a)] if j == 0 and (k, a) in self.attn else self._attn(k, a, j)
                      for k in kinds for j in range(big // a) if big > a}
        self._rows()
        self._library()

    # ------------------------------------------------------------------
    # The model's part
    # ------------------------------------------------------------------

    def _shape(self, overlay: Any) -> PA.Shape:
        """The attention's shapes of the overlay's model (before the base class's state is set)."""
        raise NotImplementedError

    def _layer_kinds(self) -> dict[str, LayerKind]:
        """The kinds of attention layers by name (the order of their static tables)."""
        return {"full": LayerKind(cs="CSF", inv_freq=self.cfg.rope_inv_freq())}

    def _kind(self, L: int) -> str:
        """Layer L's kind (a key of ``_layer_kinds``)."""
        return "full"

    def _moe_options(self) -> dict[str, Any]:
        """``MOE``'s keyword arguments of the model (its routing)."""
        return {}

    def _drafters(self) -> list[DrafterPrefill]:
        """The drafters whose rows of the prompt a chunk writes (the operators of the sub-chunks exist)."""
        return []

    def _attn(self, kind: str, T: int, part: int = 0) -> PA.AttnOperator | PA.GroupAttnOperator:
        """The flash attention of a kind over T tokens (``part``: a larger chunk's)."""
        k = self.kinds[kind]
        kv = {"shape": self.shape, "kv_bytes": self.kv_bytes[kind], "kv_pad": self.pad, "part": part}
        if self.grouped[kind]:
            assert not (k.guard or k.wrap), k
            return PA.GroupAttnOperator(T=T, **kv, t_param=FLASH_T, periodic=True)
        return PA.AttnOperator(T=T, **kv, sub=self._pt(T), swa=k.window, kv0=k.guard, wrap=k.wrap)

    def _prep(self, kind: str, layout: PG.Layout, T: int, **options: Any) -> PA.PrepOperator:
        """The attention prep of a kind over a block of T tokens of qkv rows ``layout``; ``options``: the model's
        arguments."""
        k = self.kinds[kind]
        if self.grouped[kind]:  # (QS in the groups' order)
            options |= {"t_param": PREP_T, "plain": True}
        return PA.PrepOperator(T=T, shape=self.shape, layout=layout, kv_bytes=self.kv_bytes[kind],
                               cs_positions=self.cs_bound, kv_pad=self.prep_pad, **options, kv0=k.guard, wrap=k.wrap)

    # ------------------------------------------------------------------
    # The operators
    # ------------------------------------------------------------------

    def _attns(self, kind: str, T: int) -> list[PA.AttnOperator | PA.GroupAttnOperator]:
        """The flash attention items of a chunk of size T (one, or its parts of ATTN_T tokens)."""
        a = self.ATTN_T
        return [self.attn[(kind, T)]] if T <= a else [self.parts[(kind, j)] for j in range(T // a)]

    def _pt(self, T: int) -> int:
        """The prep's block of a chunk of size T: the largest of PREP_SIZES the chunk is made of, else a sub-chunk."""
        return next((n for n in self.PREP_SIZES if T % n == 0), min(T, self.SUB))

    def _phases(self, L: int) -> tuple[str, ...]:
        """Layer L's GEMM phases (an MoE layer's FFN: ``moe``)."""
        return PHASES["moe" if self.cfg.moe_layer(L) else "dense"]

    def _size_ops(self, t: int) -> SimpleNamespace:
        """The operators of sub-chunks of t tokens: the GEMM plans (qkv at its layout's pitch, the output projections at
        ``d_pitch``, down in resident K parts where those cost less: ``prefill.gemm.resident_k_part``), the norms, the
        attention preps (per kind, qkv layout and block size)."""
        cfg, img, H = self.cfg, self.img, self.H
        dp, qp = PG.d_pitch(img, t), PG.phase_pitch(img, "qkv", t)

        def plan(L: int, name: str) -> PG.PhasePlan:
            region = img.region(L, name)
            pitch = dp if name in PG.OUT else qp if name == "qkv" else 0
            key = (name, region.K, region.kc_group, tuple(b.formats for b in region.blocks), t)
            if key not in self._k_parts:  # (o in one part: the MoE block's norm adds one)
                self._k_parts[key] = 0 if name == "o" else PG.resident_k_part(img, region, t, pitch=pitch)
            return PG.plan_phase(img, region, t, pitch=pitch, ops=self._gemms, k_part=self._k_parts[key])

        plans = {(L, n): plan(L, n) for L in self.layers for n in self._phases(L)}
        assert all(plans[(L, "o")].parts == 1 for L in self.layers), "o in one part (the MoE block's norm adds one)"
        parted = [g.op for p in plans.values() if p.parts > 1 for g in p.gemms]
        f_part = max(arg_bytes(op, 2) for op in parted) if parted else 0
        eps, cols = cfg.rms_norm_eps, 4 if t < self.SUB else COLS  # (a SMALL size's norms on half the columns)
        kh = -(-H // img.kc) * img.kc  # (the norms' panel rows: the hidden size padded to whole K chunks)
        out = kh if kh != H else 0
        d = dp if dp != H // COLS else 0
        preps = {}
        for L in self.layers:
            k, lay = self._kind(L), plans[(L, "qkv")].layout
            for pt in {self._pt(T) for T in self.sizes if self._t(T) == t}:
                if (k, lay.key, pt) not in preps:
                    preps[(k, lay.key, pt)] = self._prep(k, lay, pt)
        return SimpleNamespace(
            plans=plans, d_pitch=dp, f_part=f_part, rb_y=2 * COLS * dp, preps=preps,
            pn0=PrefillNormOperator(T=t, add=False, E=H, eps=eps, out_pitch=out, cols=cols, **self.pad_width),
            pn=PrefillNormOperator(T=t, E=H, eps=eps, d_pitch=d, out_pitch=out, cols=cols, **self.pad_width),
            # (an MoE layer's delta: rows of H)
            pnm=PrefillNormOperator(T=t, E=H, eps=eps, out_pitch=out, cols=cols, **self.pad_width) if d else None,
            pnd={P: PrefillNormOperator(T=t, E=H, eps=eps, d_pitch=d, deltas=P, d_stride=f_part // 2, out_pitch=out,
                                        cols=cols)
                 for P in sorted({p.parts for p in plans.values() if p.parts > 1})})

    # ------------------------------------------------------------------
    # The runlists
    # ------------------------------------------------------------------

    def _rows(self) -> None:
        """Bytes per token of the chunk's buffers; the norms' weights (NP: H bf16 each), the q / k norms' weights (NW),
        the sinks (SK)."""
        cfg, H, s = self.cfg, self.H, self.shape
        kh = -(-H // self.img.kc) * self.img.kc
        pitch = max(PG.phase_pitch(self.img, "qkv", t) for t in self.sz)
        self.rb = {"PX": 2 * H, "PXN": 9 * kh // 8, "G": 2 * COLS * pitch, "QS": COLS * s.tgu // 8,
                   "A": 9 * COLS * s.qh * s.hd // 8, "Y": 2 * COLS * max(o.d_pitch for o in self.sz.values())}
        self.rb["F"] = self.rb["Y"]
        dense = [L for L in self.layers if not cfg.moe_layer(L)]
        if dense:  # (down's K: the dense FFN padded to whole K chunks)
            self.rb["HP"] = 9 * self.img.region(dense[0], "down").K // 8
        if self.moe:
            self.rb |= self.moe.rows()
        for d in self.drafters:
            self.rb |= d.rows()
        self.np_off: dict[str | tuple[int, str], int] = {"in": 0}
        assert not (self.O_BIAS and dense), "the attention output's biases: an MoE layer's norm adds them"
        self.np_o = 2 if self.O_BIAS else 1  # (the vectors of an "o" entry: its weights, the biases)
        k = 1
        for L in self.layers:
            for n in ("o", "d"):
                self.np_off[(L, n)] = k * 2 * H
                k += self.np_o if n == "o" else 1
        self.nw = PA.PrepOperator.nw_bytes(s.hd)  # (bytes of a layer's NW argument)
        self.sk: dict[int, tuple[int, int]] = {}  # (a layer's SK argument: where it starts, its end)
        for L in self.layers if s.sink else ():
            at = next(reversed(self.sk.values()), (0, 0))[1]
            self.sk[L] = (at, at + 2 * self._attns(self._kind(L), self.sizes[0])[0].n_sk)

    def _np(self, key: str | tuple[int, str], n: int = 1) -> str:
        """The slice of a norm's weights (``n`` vectors)."""
        o = self.np_off[key]
        return f"NP[{o}:{o + 2 * n * self.H}]"

    def _runlist(self, S: int) -> list[tuple]:
        return self._runlist_of(S * self.SUB)

    def _layer_starts(self, T: int) -> list[int]:
        return self._starts[T]

    def _runlist_of(self, T: int, *, packed: bool = False, tree: bool = False) -> list[tuple]:
        """(sub-chunks of ``_t`` tokens, where a ``SMALL`` size runs on dedicated operators; the layers' first items go
        in ``_starts``, the MoE layers' piece marks in ``_moe_marks``)"""
        assert not packed and not tree, f"{type(self).__name__}: no packed chunks"
        ov, cfg, s, sl = self.ov, self.cfg, self.shape, self._sl
        t = self._t(T)
        S, o, pt = T // t, self.sz[t], self._pt(T)

        def tok(buf: str, j: int, op: ArtcOperator, *, i: int, row: int = 0, extra: int = 0) -> str:
            return sl(buf, j * t * (row or self.rb[buf]) + extra, op, i=i)

        ry, fp = o.rb_y, o.f_part
        rl: list[tuple] = [(o.pn0, tok("PX", j, o.pn0, i=0), self._np("in"), tok("PXN", j, o.pn0, i=2))
                           for j in range(S)]
        for d in self.drafters:
            rl += d.start_items(T, tok)
        starts, marks = [], []
        for i, L in enumerate(self.layers):
            starts.append(len(rl))
            for d in self.drafters:  # (PX: the layer's input)
                rl += d.tap_items(L, T, tok)
            kind = self._kind(L)
            p_in = o.plans[(L, "qkv")]
            rg = 2 * COLS * p_in.layout.pitch
            rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("G", j, g.op, i=2, row=rg))
                   for g in p_in.gemms for j in range(S)]
            prep = o.preps[(kind, p_in.layout.key, pt)]
            kv0, pitch = ov.kv_off[L], self.kv_pitch[kind]
            gb = pt // s.pg * s.group  # (a block's cache groups)
            kv = [heads_ref("KV", kv0 + b * gb, heads=s.kvh, pitch=pitch, pad=self.prep_pad) for b in range(T // pt)]
            cs = self.kinds[kind].cs
            nw = (f"NW[{i * self.nw}:{(i + 1) * self.nw}]",) if prep.norm else ()
            rl += [(prep, tok("G", 0, prep, i=0, row=rg, extra=b * pt * rg), sl(cs, b * pt * 4 * s.hd, prep, i=1),
                    tok("QS", 0, prep, i=2, extra=b * pt * self.rb["QS"]), kv[b], *nw)
                   for b in range(T // pt)]
            sk = (f"SK[{self.sk[L][0]}:{self.sk[L][1]}]",) if s.sink else ()
            rl += [(at, sl("QS", j * at.T * self.rb["QS"], at, i=0),
                    heads_ref("KV", kv0, heads=s.kvh, pitch=pitch, pad=self.pad),
                    sl("A", j * at.T * self.rb["A"], at, i=2), *sk)
                   for j, at in enumerate(self._attns(kind, T))]
            (g,) = o.plans[(L, "o")].gemms
            rl += [(g.op, tok("A", j, g.op, i=0), self._w(g), tok("Y", j, g.op, i=2, row=ry)) for j in range(S)]
            nxt = self._np((L, "d"))
            if cfg.moe_layer(L):  # (the norm with lo panels, the MoE block, the residual norm adding its delta)
                ln = self.moe.ln[t]
                rl += [(ln, tok("PX", j, ln, i=0), tok("Y", j, ln, i=1, row=ry), self._np((L, "o"), self.np_o),
                        tok("PX", j, ln, i=3), tok("PXM", j, ln, i=4)) for j in range(S)]
                items, at = self.moe.items(L, T, tok=lambda b, j, op, i, row: tok(b, j, op, i=i, row=row),
                                           sl=lambda b, off, op, i: sl(b, off, op, i=i), w=self._w,
                                           norm=self._np((L, "o")))
                marks.append((L, tuple(len(rl) + k for k in at)))
                rl += items
                pm = o.pnm or o.pn
                rl += [(pm, tok("PX", j, pm, i=0), tok("DL", j, pm, i=1), nxt, tok("PX", j, pm, i=3),
                        tok("PXN", j, pm, i=4)) for j in range(S)]
                continue
            rl += [(o.pn, tok("PX", j, o.pn, i=0), tok("Y", j, o.pn, i=1, row=ry), self._np((L, "o")),
                    tok("PX", j, o.pn, i=3), tok("PXN", j, o.pn, i=4)) for j in range(S)]
            rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("HP", j, g.op, i=2))
                   for g in o.plans[(L, "gate_up")].gemms for j in range(S)]
            down = o.plans[(L, "down")]
            if down.parts == 1:
                (g,) = down.gemms
                rl += [(g.op, tok("HP", j, g.op, i=0), self._w(g), tok("F", j, g.op, i=2, row=ry)) for j in range(S)]
                rl += [(o.pn, tok("PX", j, o.pn, i=0), tok("F", j, o.pn, i=1, row=ry), nxt, tok("PX", j, o.pn, i=3),
                        tok("PXN", j, o.pn, i=4)) for j in range(S)]
            else:  # (sub-chunk j's part k at (P j + k) f_part)
                P, pn = down.parts, o.pnd[down.parts]
                rl += [(g.op, tok("HP", j, g.op, i=0, extra=2 * g.a_off), self._w(g),
                        sl("F", (P * j + g.part) * fp, g.op, i=2)) for g in down.gemms for j in range(S)]
                rl += [(pn, tok("PX", j, pn, i=0), sl("F", P * j * fp, pn, i=1), nxt, tok("PX", j, pn, i=3),
                        tok("PXN", j, pn, i=4)) for j in range(S)]
        for d in self.drafters:
            rl += d.end_items(T, tok, lambda b, off, op, i: sl(b, off, op, i=i))
        self._starts[T] = [*starts, len(rl)]
        self._moe_marks[T] = marks
        return rl

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def _own_sizes(self, own: dict[str, int]) -> None:
        for name, r in self.rb.items():  # (the GEMMs' padding rows past the last sub-chunk)
            if name in own:
                own[name] = max(own[name], (self.sizes[-1] + 64) * r)
        for k in self.kinds.values():  # (the tables, ``_bind``)
            if k.cs in own:
                own[k.cs] = self.cs_rows * PA.cs_table(np.zeros(self.shape.hd // 2), 1).nbytes

    def _external(self) -> set[str]:
        return set().union(*(d.external() for d in self.drafters))

    def _buffers(self, copy: int = 0) -> dict[str, object]:
        return super()._buffers(copy) | {k: v for d in self.drafters for k, v in d.buffers().items()}

    def _bind(self) -> None:
        """The norms' weights (NP), the q / k norms' weights (NW) and the sinks (SK) where the items take them, the
        cos / sin tables of the kinds; the drafters' static buffers."""
        ov, dev, H = self.ov, self.ov.dev, self.H

        def vec(name: str) -> np.ndarray:
            return np.asarray(ov.gguf.tensor(name).dequantize(), np.float32).reshape(-1)

        npb = dev.view("NP").view(np.uint16)

        def put(key: str | tuple[int, str], name: str, at: int = 0) -> None:
            o, v = self.np_off[key] // 2 + at * H, vec(name)  # (a padded hidden size: zeros past the file's)
            npb[o:o + H] = np.pad(v, (0, H - v.size)).astype(bfloat16).view(np.uint16)

        put("in", f"blk.{self.layers[0]}.attn_norm.weight")
        for i, L in enumerate(self.layers):
            put((L, "o"), f"blk.{L}.{self.FFN_NORM}.weight")
            if self.O_BIAS:
                put((L, "o"), f"blk.{L}.attn_output.bias", 1)
            put((L, "d"), f"blk.{self.layers[i + 1]}.attn_norm.weight" if i + 1 < len(self.layers)
                else "output_norm.weight")
        dev.flush("NP")
        if "NW" in self.own:
            nw = dev.view("NW")
            for i, L in enumerate(self.layers):
                w = np.concatenate([vec(f"blk.{L}.attn_{n}_norm.weight") for n in "qk"]).view(np.uint8)
                nw[i * self.nw:i * self.nw + w.size] = w
            dev.flush("NW")
        if "SK" in self.own:
            sk = dev.view("SK")
            for L, (a, b) in self.sk.items():
                sk[a:b] = self._attns(self._kind(L), self.sizes[0])[0].sinks(vec(f"blk.{L}.attn_sinks.weight"))
            dev.flush("SK")
        for k in self.kinds.values():
            if k.cs not in self.own:
                continue
            inv = np.zeros(self.shape.hd // 2)
            inv[:k.inv_freq.size] = k.inv_freq  # (the pairs past rot: cos 1, sin 0)
            cs = PA.cs_table(inv, self.cs_rows).view(np.uint8).reshape(-1)
            dev.view(k.cs)[:cs.size] = cs
            dev.flush(k.cs)
        if self.moe:
            self.moe.static(dev)
        for d in self.drafters:
            d.static(dev, ov)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def params(self, T: int, p0: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk of size T at position p0."""
        out = (self.moe.params(T) if self.moe else {}) | self.chunk_params(T)
        for d in self.drafters:
            out |= d.params(T, p0)
        for (k, _, pt), prep in self.sz[self._t(T)].preps.items():
            if pt == self._pt(T):
                out |= prep.params(p0) | prep.item_params()
                for j, at in enumerate(self._attns(k, T)):
                    out |= at.params(p0 + j * at.T) | at.item_params()
        return out

    def fits(self, T: int, p0: int) -> bool:
        """(and within one turn of a sliding-window ring: its window's history before the chunk is the ring's or its
        guard's, ``AttentionOverlay.mirror``)"""
        return super().fits(T, p0) and all(not k.wrap or (p0 // self.group) % k.wrap + T // self.group <= k.wrap
                                           for k in self.kinds.values())

    def run(self, x: np.ndarray, p0: int, T: int = 0) -> None:
        """A chunk of size T (default: the smallest that holds x): x (n, hidden) the embeddings of positions p0 .. p0 +
        n - 1 (the caches hold the positions before). Leaves the layers' K / V of the positions in the caches and the
        last layer's output in PX (``hidden``)."""
        n, dev = x.shape[0], self.ov.dev
        T = self._size(n, p0, T)
        self._stage_px(np.pad(x, ((0, 0), (0, self.H - x.shape[1]))) if self.pad_width else x, T, bfloat16)
        self.ov.mirror(p0)
        for d in self.drafters:
            d.before(dev, p0, T)
        hooks = {}
        for L, (_, i_e, i_g) in self._moe_marks.get(T, ()):
            hooks[i_e] = functools.partial(self.moe.host_route, L, n=n, T=T, dev=dev, lib=self.lib)
            hooks[i_g] = functools.partial(self.moe.host_streams, L, n=n, T=T, dev=dev, lib=self.lib)
        # (without a shared expert the routing reads the piece before it: the router's)
        synced = () if not self.moe or self.moe.shared else tuple(i for _, (_, i, _) in self._moe_marks.get(T, ()))
        self._launch(T, p0, self.params(T, p0), hooks or None, synced=synced)
        dev.stale = True  # (the chunk's configurations replaced the attention cores' code pages)
        for d in self.drafters:
            d.after(dev, p0, n, T)

    def _splits(self, T: int | tuple[str, int], p0: int, budget: float = PIECE_BUDGET_S) -> list[int]:
        """(an MoE layer: pieces from its shared expert and from its experts on: ``moe``)"""
        out = super()._splits(T, p0, budget)
        return sorted({*out, *(i for _, at in self._moe_marks.get(T, ()) for i in at)})

    def hidden(self, i: int, n: int = 1) -> np.ndarray:
        """Rows i .. i + n - 1 (n, hidden) of the last chunk's output residual (bf16 values, fp32; the LM head's input
        before its norm)."""
        return self._px_rows(i, n, bfloat16)

    # ------------------------------------------------------------------
    # Time estimates
    # ------------------------------------------------------------------

    def attention_seconds(self, L: int, p0: int, S: float) -> float:
        """Estimated time of layer L's flash attention over a chunk of S sub-chunks at p0: ``GroupAttnOperator``'s, or
        ``AttnOperator``'s cache records, those its passes stream, RECORD_S each."""
        kind = self._kind(L)
        return sum(at.seconds(p0 + j * at.T) if self.grouped[kind] else self.RECORD_S * at.records(p0 + j * at.T)
                   for j, at in enumerate(self._attns(kind, round(S * self.SUB))))

    def layer_seconds(self, L: int, p0: int, S: float = 1) -> float:
        """(per sub-chunk, or the fraction T / SUB of one, the GEMMs by the bytes of their weights, WEIGHT_S each (the
        norms and the prep included); an MoE layer's router and shared expert likewise, its experts by
        ``MoEPrefill.layer_seconds``; the flash attention; CFG_S per ConfigureOp)"""
        s = self._layer_static(L, S) + self.attention_seconds(L, p0, S)
        if self.cfg.moe_layer(L):
            s += S * self.WEIGHT_S * sum(self.img.region(L, n).nbytes for n in ("moe_in", "sdown") if self.img.has_region(L, n))
            s += self.moe.layer_seconds(L, max(round(S * self.SUB), 1), weight_s=self.MOE_WEIGHT_S,
                                        row_s=self.MOE_ROW_S)
        if L == self.layers[-1]:  # (the drafters' records after the last layer)
            for d in self.drafters:
                s += d.seconds(S, weight_s=self.WEIGHT_S, gemm_s=self.GEMM_S, norm_s=self.NORM_S, prep_s=self.PREP_S,
                               cfg_s=self.CFG_S)
        return s

    def layer_configs(self, L: int) -> int:
        """(its GEMM objects, the prep and attention, the norms; an MoE layer's block: 7, 5 without a shared expert)"""
        gemms = len({id(g.op) for name in self._phases(L) for g in self.plans[(L, name)].gemms})
        return gemms + 2 + 2 + ((7 if self.moe.shared else 5) if self.moe and self.cfg.moe_layer(L) else 0)


__all__ = ["PHASES", "FlashMoePrefill", "LayerKind"]

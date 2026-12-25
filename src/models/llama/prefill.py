"""The prefill of a Llama 3.x or Qwen3 model (Qwen3: the q / k norms' weights per layer in NW, hi + lo Q panels:
``prefill.attn``): a prompt chunk of up to ``MAX_T`` tokens through every layer on the decode overlay's buffers
(``overlay.LlamaOverlay``: the weight image, the KV caches), so the decode continues from the caches the chunk leaves;
the prompt's last token's logits from the LM head alone (``ModelOverlay.logits_of``).

A chunk of T tokens (``SIZES``: ``SMALL``, multiples of 256) runs layer-major in sub-chunks of ``SUB`` tokens, of
``BIG`` where T is a multiple of it (qkv in its ``SUB``-token items): each operator of a layer runs over the sub-chunks
back to back on buffer slices a sub-chunk apart (consecutive runs of one operator share its configuration: a ConfigureOp
per layer and operator), the attention prep in blocks of ``PREP_SIZES``, the flash attention once over the whole chunk.
The residual stream x is bf16 (PX, ``prefill.norm.PrefillNormOperator``: for Llama the same KL as an fp32 residual at
half the norms' bytes), its norms over blocks of up to 2048 tokens (``NORM_SIZES``). Per layer L (the decode's order):

- qkv GEMMs (``prefill.gemm``) of xn (the norm's bfp16 panels) -> G; the attention prep (``prefill.attn``: Q units
  into QS, the chunk's K / V records into the layer's cache: slices of the cache and the cos / sin table shifted by
  the sub-chunk's positions), the flash attention over the chunk -> A (the O GEMM's panels);
- O GEMM -> Y; norm ``add``: x += Y, xn = norm(x) ffn_norm;
- gate_up GEMMs with the SiLU epilogue -> HP; down GEMMs -> F; norm ``add``: x += F, xn = norm(x) of the next layer's
  attn_norm (the last layer: x; the LM head reads its last valid row through the overlay).

The first layer's input norm (``in``) starts the chunk. The control code is assembled on the host from one library ELF
and runs in pieces of whole layers (``prefill.chunks.ChunkPrefill``). A GEMM writes whole MAC tiles (GemmQd: 288 rows
for 256 tokens): its padding rows land on the next sub-chunk's first rows, which the next sub-chunk's GEMM writes
afterwards (the last's in the buffers' padding).

Chunks start at a cache group (64 positions at head_dim 128, 128 at 64: the attention's cache reads and writes are whole
groups); the padding tokens after the valid ones write cache records that later tokens overwrite.

A PARO checkpoint (``llama.image``'s regions; the decode's "Rotated inputs"): the norms' weights are ones (each is
folded into its consumers' rotations) and every projection's input goes through ``prefill.rotate`` first: the norm's
x / rms as bf16 blocks (``PrefillNormOperator``'s ``bf16``: bfp16 panels before the rotation round each block's small
channels to its outlier's exponent) into XR's panels, three copies (q, k, v; after o: gate and up, two) in one pass that reads them once (side by side:
[token group][copy][hidden / 8 panels], each GEMM reading its copy's columns), the attention's A into AR; q, k and v
write G in one
layout (``prefill.gemm.joined_layout``), gate and up in one GEMM whose epilogue forms h = silu(gate) up as bf16 panels
in GU (``plan_gate_up_pair``'s ``act``, where its A strip of both copies stays in the memtile at every sub-chunk
size; else gate and up as GU's bf16 panels, the activation on the way: ``prefill.rotate``'s ``gu``), which down's
rotation reads into HR. The rotation objects (``paro.TanForm.pair_objects``) are in RO, compiled at bind.

A readout model's prefill also runs packed chunks (``readout``, ``run_packed``): several inputs (segments) back to back in
one chunk of ``PACK_SIZES``, after a history every one of them sees (a shared prefix in the caches, or none). Only the
attention keeps them apart (``prefill.attn.AttnOperator(window=)``: each row its segment's keys up to itself; segments of
up to ``PACK_SPAN`` tokens; after a history of up to ``RING_HOLD`` cache groups, chunks from ``RING_MIN`` tokens run its
ring design, the window held in the memory tiles: ``("ring", T)`` programs, ``AttnOperator(ring=)``); every other
operator works row by row. Each token's rotary position counts from its
segment's start (after the history): the chunk's cos / sin rows, written past the table's positions (rows that only
padding tokens read otherwise), through the prep's ``P_CS``. The chunk's K / V records are not a sequence's: a packed
chunk leaves the caches valid up to its p0 only.
"""

import dataclasses
import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode.image import Region, TileImage
from artlite.operators.design import COLS
from artlite.operators.util import arg_bytes
from artlite.prefill import attn as PA
from artlite.prefill import gemm as PG
from artlite.prefill.chunks import CHUNK_T, ChunkPrefill, heads_ref, norm_blocks, positions_bound
from artlite.prefill.norm import PrefillNormOperator
from artlite.prefill.rotate import OBJ as ROT_OBJ
from artlite.prefill.rotate import PrefillRotOperator, row_floats

from .overlay import KV_PAD, LlamaOverlay

SUB = 256  # tokens per sub-chunk (the operators' T)
# the time model's constants (``layer_seconds``; fitted to the chunk times of 1B Q4_0 and 3B Q4_K_M, T = 64 .. 4096 at
# p0 = 0 and 4096: within ~5%, a chunk of 64 ~20% below): a ConfigureOp (without the array reset: ``fused.program``),
# per sub-chunk a byte of a layer's weights, a cache record a flash attention pass streams
CFG_S, WEIGHT_S, RECORD_S = 0.111e-3, 3.69e-11, 0.346e-6
# the ring attention's (``AttnOperator(ring=)``: bound by its cores; Qwen3-Reranker-0.6B's on a rerank request's
# operands, 2.6 ms a layer at 4096 tokens): per pass, per layer
RING_PASS_S, RING_FIXED_S = 39e-6, 0.12e-3
BIG = 1024  # the sub-chunk of the chunks made of them (the GEMMs but qkv once per 1024 tokens: fewer items and fills;
# qkv's items stay SUB: a 1024-token GemmQd is slower, a GemmQ no faster)
PREP_SIZES = (1024, 512)  # tokens per attention prep item where a chunk is made of them
NORM_SIZES = (2048, 1024, 512)  # tokens per norm item where a chunk holds them (its fill and drain once per item)
SMALL = (64, 128)  # chunk sizes with dedicated operators (short prompts: fewer passes)
PACK_SIZES = (64, 128, 256, 512, 1024, 2048, 3072, 4096)  # packed chunks' sizes (``run_packed``)
PACK_SPAN = 512  # a packed chunk's longest segment (its attention's window: PACK_SPAN / pg + 1 cache groups)
RING_HOLD = 1  # the history's cache groups the ring attention's memory tiles hold (a rerank query's prompt)
RING_MIN = 1024  # the smallest packed chunk with a ring attention design (at 512 tokens the window is faster)
# chunk sizes of whole cache groups; past 2048 in whole BIG sub-chunks (long prompts: half the ConfigureOps per token of
# 2048-token chunks)
SIZES = SMALL + tuple(range(SUB, 2049, SUB)) + (3072, 4096)
MAX_T = SIZES[-1]
PHASES = ("qkv", "o", "gate_up", "down")
PARO_REGIONS = ("q", "k", "v", "o", "gate", "up", "down")  # (a PARO checkpoint's image regions)
PARO_COPY = {"q": 0, "k": 1, "v": 2, "gate": 0, "up": 1}  # (each norm-fed projection's rotated copy in XR)
NORMS = ("o", "d")  # a layer's residual adds (after o, after down)
DOWN_CHUNKS = 4  # K chunks per down part (1B / 3B: 2 parts of 4; each part's A strip stays in the memtile, each sums 64
# k-tiles in its bf16 C tile; the norm adds the parts in fp32)


def plan_gemm(img: TileImage, region: Region, T: int, *, pitch: int = 0, ops: dict[tuple, Any] | None = None,
              k_parts: dict[tuple, int] | None = None) -> PG.PhasePlan:
    """A GEMM phase of the prefill (``prefill.gemm.plan_phase``): gate / up with the SiLU epilogue; down in K parts of
    ``DOWN_CHUNKS`` chunks where its chunk groups divide into them (1B, 3B: 2 x 4; its C tile's bf16 sums over fewer
    k-tiles: 3B KL(same) 0.00071 -> 0.00031 on a chat prompt); an output projection whose A strips would still be
    refetched per pass in the parts whose strips stay in the memtile, where they cost less
    (``prefill.gemm.resident_k_part``: 8B's Q4_K down in 4, 3B's Q6_K down at 1024 tokens in 4). ``k_parts``: the
    choices per region shape, kept across calls."""
    k = DOWN_CHUNKS if region.name == "down" and region.kc_group % DOWN_CHUNKS == 0 and \
        region.n_kc // DOWN_CHUNKS in (2, 4) else 0
    if region.name in PG.OUT:
        cache = {} if k_parts is None else k_parts
        key = (region.name, region.K_in, region.kc_group, tuple(b.fmt for b in region.blocks), T, pitch, k)
        if key not in cache:
            cache[key] = PG.resident_k_part(img, region, T, pitch=pitch, k_part=k)
        k = cache[key]
    return PG.plan_phase(img, region, T, pitch=pitch, ops=ops, k_part=k)


@dataclass
class _Ops:
    """The operators of a sub-chunk size: the GEMM plans, the norms, the attention preps."""

    plans: dict[tuple[int, str], PG.PhasePlan]
    rots: dict[str, PrefillRotOperator]  # (PARO: the rotations of a sub-chunk: "qkv", "gate_up", "o", "down")
    qt: int  # (qkv's tokens per item)
    pitch: int  # (the qkv layouts' column pitch)
    d_pitch: int  # (the output projections')
    parts: int  # (down's K parts: the most of any layer, F's slots per norm block)
    f_part: int  # (bytes of a down part's C)
    n_in: PrefillNormOperator
    # (per norm block size: after o, after down per K part count)
    norms: dict[int, tuple[PrefillNormOperator, dict[int, PrefillNormOperator]]]
    preps: dict[tuple, PA.PrepOperator]  # (qkv layout, tokens, whether QS is in ``GroupAttnOperator``'s order)


class LlamaPrefill(ChunkPrefill):
    """The prefill of an overlay (its layers) in chunks of the sizes ``CHUNKS`` (those within the overlay's caches and
    of whole cache groups); ``run`` runs one."""

    SUB, SMALL, MAX_T, NAME, KV_PAD = SUB, SMALL, MAX_T, "llama_prefill", KV_PAD
    SHARED_KV_RANGE = True  # (the attention's P_FO: one range for every size)
    CFG_S, WEIGHT_S = CFG_S, WEIGHT_S
    CHUNKS = SIZES
    gu_dual: set[bool] | None = None  # (a PARO checkpoint's: whether its gate / up GEMMs are dual, for every size's)

    def __init__(self, overlay: LlamaOverlay, *, readout: bool = False):
        """``readout``: a readout model's prefill: the attention's P as hi + lo panels (``prefill.attn.Shape.pp``: P V's
        error gone, at +1% of the attention at 512 tokens but +20% at 8K: the readout models' prompts are short) and
        packed chunks (``run_packed``) of the sizes of ``PACK_SIZES`` among ``CHUNKS``."""
        ov = overlay
        self.paro = ov.paro
        sizes = self.CHUNKS
        if self.paro:  # (``prefill.rotate``: items of 32 tokens, a column's 4 cores on one group)
            assert ov.cfg.intermediate_size == PG.input_k(ov.image, ("down",)), "down's rotation: K of whole chunks"
            sizes = tuple(t for t in sizes if t >= 128)
        per = ov.CHAIN  # (columns per KV head)
        assert per == 1 or not readout, "readout models: a column per KV head"
        s = PA.Shape(ov.hd, ov.nh // per, ov.kp, ov.T, 2 if ov.cfg.qk_norm else 1,  # (Qwen3: Q hi + lo)
                     2 if readout else 1, per=per)
        # (at most 64 passes of ``AttnOperator``: 8B's 2048 tokens; chunks of 4096 would take 0.5% less time a token, with
        # twice the buffers: 420 MB)
        super().__init__(overlay, tuple(t for t in sizes if t % ov.pg == 0 and (per > 1 or t <= 64 * s.queries)))
        self.layers = ov.layers
        self.kv_layers = [0]  # (the overlay's rings: one state for every layer, key 0)
        # (a KV head's cache of a layer, the same for every layer: the operators' at the library's bound, the overlay's
        # pitch per run)
        bound = positions_bound(ov.max_positions, self.cfg.max_position_embeddings)
        self.kv_bytes, self.kv_pitch = ov.kv_bytes(ov.layers[0], bound), ov.kv_bytes(ov.layers[0])
        self.shape = s
        self.group = s.pg
        # the norms' panel rows: the K of the GEMMs that read them (``Region.K_in``: the hidden size, or padded to whole
        # K chunks, the padding columns never written: zero)
        self.kh = PG.input_k(ov.image, ("q", "k", "v", "gate", "up") if self.paro else ("qkv", "gate_up"))
        self._out_pitch = self.kh if self.kh != ov.H else 0
        self.cs_rows, self.cs_bound = ov.max_positions + MAX_T, bound + MAX_T  # (the table's rows, the operators')
        self.pad = KV_PAD // s.pg * s.group  # (the KV arguments past a layer's caches: the overlay's padding)
        self._norm_ops: dict[tuple, PrefillNormOperator] = {}  # (one object per distinct norm)
        self._k_parts: dict[tuple, int] = {}  # (the output projections' K parts per region shape: plan_gemm)
        self._starts: dict[int, list[int]] = {}  # (per chunk size: its layers' first items, ``_layer_starts``)
        kv = {"shape": s, "kv_bytes": self.kv_bytes, "kv_pad": self.pad}
        self.attn = {T: self._attn(T, readout, kv) for T in self.sizes}
        gemms: dict[tuple, Any] = {}  # (one object per distinct GEMM)
        self.ops = {t: self._ops(t, gemms) for t in sorted({self._t(T) for T in self.sizes})}
        self.plans = self.ops[SUB].plans if SUB in self.ops else self.ops[max(self.ops)].plans
        self.pack_sizes = tuple(T for T in PACK_SIZES if T in self.sizes) if readout else ()
        win = PACK_SPAN // s.pg + 1
        self.pattn = {T: PA.AttnOperator(T=T, **kv, sub=self._pt(T), window=win) for T in self.pack_sizes}
        # (after a history of up to RING_HOLD groups: the window and the history in the memory tiles, each group read
        # once; hi + lo K and a pass a cache group)
        hold = min(RING_HOLD, PA.ring_groups(s, win, s.blocks[0])) if readout and s.kp == 2 and s.pg == s.queries else 0
        self.rattn = {T: PA.AttnOperator(T=T, **kv, sub=self._pt(T), window=win, ring=hold)
                      for T in self.pack_sizes if T >= RING_MIN} if hold else {}
        self.ring_sizes = tuple(self.rattn)
        self.span = PACK_SPAN if readout else 0
        self.lead = s.pg if readout else 0  # (a cache group: ``run_packed``'s lead)
        self._rows()
        self._library()

    def _attn(self, T: int, readout: bool, kv: dict[str, object]) -> PA.AttnOperator | PA.GroupAttnOperator:
        """The flash attention of a chunk of size T: a KV head's cache for 8 cores (``GroupAttnOperator``) where that
        operator takes the model's shape, a KV head a column (``AttnOperator``) where its passes would leave so many of
        those cores without queries that this is faster on a long history (3B: chunks below 512 tokens, Qwen3 0.6B:
        below 128) and for a readout model (hi + lo P)."""
        s = self.shape
        group = None
        if not readout and PA.GroupAttnOperator.takes(s):
            group = PA.GroupAttnOperator(T=T, t_param=CHUNK_T, periodic=True, **kv)
            if s.per > 1:
                return group
        own, far = PA.AttnOperator(T=T, **kv, sub=self._pt(T)), 32768
        return group if group and group.seconds(far) < RECORD_S * own.records(far) else own

    def _grouped(self, T: int) -> bool:
        """Whether a chunk of size T runs ``GroupAttnOperator`` (its preps write QS in that operator's order)."""
        return isinstance(self.attn[T], PA.GroupAttnOperator)

    @staticmethod
    def _t(T: int) -> int:
        """The sub-chunk of a chunk of size T: BIG where the chunk is made of them, else SUB (a short chunk: itself)."""
        return BIG if T % BIG == 0 else min(T, SUB)

    def _ops(self, t: int, gemms: dict[tuple, Any]) -> _Ops:
        """The operators of sub-chunks of t tokens (qkv's of qt: SUB in BIG ones)."""
        cfg, img, H = self.cfg, self.img, self.H
        qt = SUB if t == BIG else t
        dp = PG.d_pitch(img, t)
        rots: dict[str, PrefillRotOperator] = {}
        if self.paro:
            pitch = max(PG.joined_layout([img.region(L, n) for n in "qkv"], qt).pitch for L in self.layers)
            plans = {}
            for L in self.layers:
                regs = [img.region(L, n) for n in "qkv"]
                lay = PG.joined_layout(regs, qt, pitch)
                gs = [dataclasses.replace(g, a=f"XR3{PARO_COPY[r.name]}")
                      for r in regs for g in PG.plan_phase(img, r, qt, ops=gemms, layout=lay, a_width=3 * self.kh).gemms]
                plans[(L, "qkv")] = PG.PhasePlan(gs, lay)
                gu = PG.plan_gate_up_pair(img, img.region(L, "gate"), img.region(L, "up"), t, gemms, 2 * self.kh,
                                          act="silu", dual_T=max(map(self._t, self.sizes)))
                gu.gemms = [dataclasses.replace(g, a=a) for g, a in zip(gu.gemms, ("XR20", "XR21"))]
                plans[(L, "gate_up")] = gu
                for name in ("o", "down"):
                    plans[(L, name)] = plan_gemm(img, img.region(L, name), t, ops=gemms, pitch=dp, k_parts=self._k_parts)
            # (a norm's copies: q, k, v and gate, up; o's; down's: of h, the dual GEMM's (``plan_gate_up_pair``'s
            # ``act``), or of GU, the activation on the way)
            (ko,) = {img.region(L, "o").K_in for L in self.layers}
            # (``dual``: a geometry field, ``gemm.geometry.expose``)
            dual = {bool(plans[(L, "gate_up")].gemms[0].op.dual)  # ty: ignore[missing-attribute]
                    for L in self.layers}
            assert len(dual) == 1 and self.gu_dual in (None, dual), "one down rotation (its RO objects)"
            self.gu_dual = dual
            # (16-token items: a short chunk's groups over the cores)
            down = ({"K": cfg.intermediate_size, "bf16": True, "narrow": True} if True in dual else
                    {"K": cfg.intermediate_size, "gu": True})
            for name, kw in (("qkv", {"K": self.kh, "copies": 3, "bf16": True}),
                             ("gate_up", {"K": self.kh, "copies": 2, "bf16": True}),
                             ("o", {"K": ko}), ("down", down)):
                rots[name] = gemms.setdefault(("rot", t, *kw.items()), PrefillRotOperator(T=t, **kw))
        else:
            pitch = PG.phase_pitch(img, "qkv", qt)
            plans = {(L, name): plan_gemm(img, img.region(L, name), qt if name == "qkv" else t, ops=gemms,
                                          pitch=dp if name in PG.OUT else pitch if name == "qkv" else 0,
                                          k_parts=self._k_parts)
                     for L in self.layers for name in PHASES}
        down = [plans[(L, "down")] for L in self.layers]
        parts = max(d.parts for d in down)
        assert all(p.parts == 1 for (_, name), p in plans.items() if name != "down")
        f_part = max(arg_bytes(g.op, 2) for d in down for g in d.gemms)
        preps: dict[tuple, PA.PrepOperator] = {}  # (per qkv layout, prep block size and order of QS)
        for L in self.layers:
            lay = plans[(L, "qkv")].layout
            for pt, plain in {(self._pt(T), self._grouped(T)) for T in self.sizes if self._t(T) == t}:
                if (lay.key, pt, plain) not in preps:
                    preps[(lay.key, pt, plain)] = PA.PrepOperator(
                        T=pt, shape=self.shape, layout=lay, kv_bytes=self.kv_bytes, cs_positions=self.cs_bound,
                        kv_pad=self.pad, norm=cfg.qk_norm, eps=cfg.rms_norm_eps, plain=plain)
        o = _Ops(plans, rots, qt, pitch, dp, parts, f_part,
                 PrefillNormOperator(T=t, add=False, E=H, eps=cfg.rms_norm_eps, cols=self._norm_cols(t),
                                     out_pitch=self._out_pitch, bf16=self.paro), {}, preps)
        for n in {t, *(m for m in NORM_SIZES if t <= m <= max(T for T in self.sizes if self._t(T) == t))}:
            o.norms[n] = self._norms(n, o)
        return o

    @staticmethod
    def _pt(T: int) -> int:
        """The prep's block of a chunk of size T: the largest of PREP_SIZES the chunk is made of, else a sub-chunk."""
        return next((n for n in PREP_SIZES if T % n == 0), min(T, SUB))

    def _norms(self, n: int, o: _Ops) -> tuple[PrefillNormOperator, dict[int, PrefillNormOperator]]:
        """The norms of a block of n tokens (after o, after down per K part count: its parts n tokens of F apart)."""
        eps, H, dp = self.cfg.rms_norm_eps, self.H, o.d_pitch
        cols = self._norm_cols(n)

        def norm(deltas: int) -> PrefillNormOperator:
            key = (n, dp, deltas, cols)
            if key not in self._norm_ops:
                self._norm_ops[key] = PrefillNormOperator(T=n, E=H, eps=eps, d_pitch=dp, deltas=deltas, cols=cols,
                                                          out_pitch=self._out_pitch, bf16=self.paro,
                                                          d_stride=n * COLS * dp if deltas > 1 else 0)
            return self._norm_ops[key]

        return norm(1), {P: norm(P) for P in {o.plans[(L, "down")].parts for L in self.layers}}

    @staticmethod
    def _norm_cols(n: int) -> int:
        """A norm block's cores: half the columns for short blocks (in-process A/B at T = 64 / 128: 4 faster than 2 and
        than 8)."""
        return 4 if n <= 256 else COLS

    # ------------------------------------------------------------------
    # The runlists
    # ------------------------------------------------------------------

    def _rows(self) -> None:
        """Bytes per token of the chunk's buffers (the sub-chunk size's layouts: at most the largest); the norms'
        parameter objects."""
        cfg, H, s = self.cfg, self.H, self.shape
        pitch, dp = max(o.pitch for o in self.ops.values()), max(o.d_pitch for o in self.ops.values())
        # (the GEMMs' A rows: of their K, ``Region.K_in``: the norms' ``kh``, down's ffn padded to whole chunks)
        self.pr = 9 * self.kh // 8  # (a token's row of panels; PXN: a PARO checkpoint's bf16 blocks, its rotations')
        self.rb = {"PX": 2 * H, "PXN": 2 * self.kh if self.paro else self.pr, "G": 2 * COLS * pitch, "QS": COLS * s.qh * s.qunit // 8,
                   "A": 9 * COLS * s.qh * s.hd // 8, "Y": 2 * COLS * dp, "HP": 9 * PG.input_k(self.img, ("down",)) // 8}
        split = [] if self.paro else \
            [self.img.region(L, "gate_up") for L in self.layers if self.img.region(L, "gate_up").blocks[0].fmt2]
        if split:  # (split gate / up blocks: their GEMMs' rows, ``prefill.gemm``)
            self.rb["GU"] = max(2 * PG.gu_columns(self.img, r) for r in split)
        if self.paro:  # (GU: gate and up's rows; the rotated inputs as the panels they replace)
            self.rb |= {"GU": (2 if True in self.gu_dual else 4) * cfg.intermediate_size, "XR": 3 * self.pr, "AR": self.rb["A"],
                        "HR": self.rb["HP"]}
            self.ro_off: dict[tuple[int, str], int] = {}  # (the rotations' objects in RO)
            k = 0
            for L in self.layers:
                for name in PARO_REGIONS:
                    self.ro_off[(L, name)] = k
                    k += self.img.region(L, name).K_in // 128 * ROT_OBJ
        self.np_off: dict[str | tuple[int, str], int] = {"in": 0}  # (the norms' weights: H bf16 each)
        k = 1
        for L in self.layers:
            for n in NORMS:
                self.np_off[(L, n)] = k * 2 * H
                k += 1
        self.nw = PA.PrepOperator.nw_bytes(s.hd) if cfg.qk_norm else 0  # (a layer's q / k norm weights: NW)

    def _np(self, key: object) -> str:
        o = self.np_off[key]
        return f"NP[{o}:{o + 2 * self.H}]"

    def _runlist(self, S: int) -> list[tuple]:
        return self._runlist_of(S * SUB)

    def _runlist_of(self, T: int, *, packed: bool = False,  # ty: ignore[incompatible-method-override]  # (no trees)
                    ring: bool = False) -> list[tuple]:
        """(the sub-chunks of ``_t``, where a size below SUB runs on dedicated operators)"""
        t = self._t(T)
        return self._ops_runlist(T // t, self.ops[t], packed, ring)

    def _layer_starts(self, T: int) -> list[int]:
        return self._starts[T]

    def _ops_runlist(self, S: int, o: _Ops, packed: bool = False, ring: bool = False) -> list[tuple]:
        """The runlist of S sub-chunks of the operators ``o`` (their layers' first items in ``_starts``; ``packed``: the
        packed attention, the chunk's segments in SEG; ``ring``: its ring design)."""
        ov, s, sl = self.ov, self.shape, self._sl
        t = o.n_in.T  # (a sub-chunk's tokens)

        def tok(buf: str, j: int, op: object, *, i: int, row: int = 0, extra: int = 0) -> str:
            return sl(buf, j * t * (row or self.rb[buf]) + extra, op, i=i)

        rb, P = self.rb, o.parts
        ry = 2 * COLS * o.d_pitch  # (bytes per token of Y and F at these operators' pitch: a norm block's rows)
        rg = 2 * COLS * o.pitch  # (of G: a prep block's)
        # norm blocks; F per block [part][its tokens], then the down GEMMs' spill (their C rows past t tokens)
        blocks = norm_blocks(S * t, t, [m for m in NORM_SIZES if m in o.norms])
        spill = o.f_part - t * ry
        f_base = list(itertools.accumulate((P * nt * ry + spill for _, nt in blocks), initial=0))

        def f_at(tk: int, part: int) -> int:  # (token tk's row of a down part in F)
            k = max(i for i, (a, _) in enumerate(blocks) if a <= tk)
            return f_base[k] + (part * blocks[k][1] + tk - blocks[k][0]) * ry

        rl: list[tuple] = [(o.n_in, tok("PX", j, o.n_in, i=0), self._np("in"), tok("PXN", j, o.n_in, i=2))
                           for j in range(S)]

        def rot(L: int, name: str, src: str, dst: str) -> list[tuple]:  # (PARO: a projection's rotated input(s))
            op = o.rots[name]
            ro = self.ro_off[(L, {"qkv": "q", "gate_up": "gate"}.get(name, name))]  # (copies: their objects in turn)
            out = [sl("XR", j * t * op.copies * self.pr, op, i=2) if dst == "XR" else tok(dst, j, op, i=2)
                   for j in range(S)]  # (XR: the copies side by side)
            return [(op, tok(src, j, op, i=0), f"RO[{ro}:{ro + arg_bytes(op, 1)}]", out[j]) for j in range(S)]

        def a_in(g: PG.Gemm, tk: int) -> str:  # (a GEMM's A from token tk on: the norm's panels, or copy c of C in XR)
            if not g.a.startswith("XR"):
                return sl(g.a or "PXN", tk * rb[g.a or "PXN"], g.op, i=0)
            C, c = int(g.a[2]), int(g.a[3])
            return sl("XR", (tk * C + 8 * c) * self.pr, g.op, i=0)

        def kv(start: int) -> str:  # (a layer's KV heads from byte ``start`` of KV on)
            return heads_ref("KV", start, heads=s.kvh, pitch=self.kv_pitch, pad=self.pad)

        if self.paro:
            rl += rot(self.layers[0], "qkv", "PXN", "XR")
        starts = []
        for li, L in enumerate(self.layers):
            starts.append(len(rl))
            qt = o.qt
            rl += [(g.op, a_in(g, j * qt), self._w(g), sl("G", j * qt * rg, g.op, i=2))
                   for g in o.plans[(L, "qkv")].gemms for j in range(S * t // qt)]
            pt = self._pt(S * t)  # (the prep's blocks of the chunk)
            prep = o.preps[(o.plans[(L, "qkv")].layout.key, pt, self._grouped(S * t))]
            attn = (self.rattn if ring else self.pattn if packed else self.attn)[S * t]
            kv0 = ov.kv_off[L]
            pg = pt // s.pg * s.group
            nw = [f"NW[{self.nw * li}:{self.nw * (li + 1)}]"] if self.nw else []
            rl += [(prep, tok("G", 0, prep, i=0, row=rg, extra=b * pt * rg), sl("CS", b * pt * 4 * s.hd, prep, i=1),
                    tok("QS", 0, prep, i=2, extra=b * pt * rb["QS"]), kv(kv0 + b * pg), *nw)
                   for b in range(S * t // pt)]
            rl.append((attn, sl("QS", 0, attn, i=0), kv(kv0), sl("A", 0, attn, i=2),
                       *([sl("SEG", 0, attn, i=3)] if packed else [])))
            if self.paro:
                rl += rot(L, "o", "A", "AR")
            (g,) = o.plans[(L, "o")].gemms
            rl += [(g.op, tok("AR" if self.paro else "A", j, g.op, i=0), self._w(g), tok("Y", j, g.op, i=2, row=ry))
                   for j in range(S)]
            for a, nt in blocks:
                n = o.norms[nt][0]
                rl.append((n, tok("PX", 0, n, i=0, extra=a * rb["PX"]), tok("Y", 0, n, i=1, extra=a * ry),
                           self._np((L, "o")), tok("PX", 0, n, i=3, extra=a * rb["PX"]),
                           tok("PXN", 0, n, i=4, extra=a * rb["PXN"])))
            if self.paro:
                rl += rot(L, "gate_up", "PXN", "XR")
            gu = o.plans[(L, "gate_up")]
            rl += [(g.op, a_in(g, j * t), self._w(g), tok(g.c or "HP", j, g.op, i=2, extra=2 * g.c_off))
                   for g in gu.gemms for j in range(S)]
            if gu.act is not None:  # (a split block: its GEMMs' rows into the down's panels)
                rl += [(gu.act, tok("GU", j, gu.act, i=0), tok("HP", j, gu.act, i=1)) for j in range(S)]
            if self.paro:  # (gate and up's panels, their activation on the way)
                rl += rot(L, "down", "GU", "HR")
            hp = "HR" if self.paro else "HP"
            rl += [(g.op, tok(hp, j, g.op, i=0, extra=2 * g.a_off), self._w(g),
                    sl("F", f_at(j * t, g.part), g.op, i=2)) for g in o.plans[(L, "down")].gemms for j in range(S)]
            for (a, nt), base in zip(blocks, f_base):
                n = o.norms[nt][1][o.plans[(L, "down")].parts]
                rl.append((n, tok("PX", 0, n, i=0, extra=a * rb["PX"]), sl("F", base, n, i=1), self._np((L, "d")),
                           tok("PX", 0, n, i=3, extra=a * rb["PX"]), tok("PXN", 0, n, i=4, extra=a * rb["PXN"])))
            if self.paro and li + 1 < len(self.layers):
                rl += rot(self.layers[li + 1], "qkv", "PXN", "XR")
        self._starts[S * t] = [*starts, len(rl)]
        return rl

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def _own_sizes(self, own: dict[str, int]) -> None:
        own["F"] = own["F"] + max(o.f_part for o in self.ops.values())
        own["CS"] = self.cs_rows * PA.cs_table(np.zeros(self.shape.hd // 2), 1).nbytes  # (the table, ``_bind``)

    def _bind(self) -> None:
        """The norms' parameter objects (NP), the q / k norms' weights (NW: Qwen3), the cos / sin table (CS)."""
        dev, H = self.ov.dev, self.H
        npb = dev.view("NP").view(np.uint16)

        def put(key: object, w1: str) -> None:
            o = self.np_off[key] // 2
            if self.paro and w1 != "output_norm.weight":  # (in its consumers' rotations)
                w = np.ones(H, np.float32)
            else:
                w = np.asarray(self.ov.gguf.tensor(w1).dequantize(), np.float32).reshape(-1)
            npb[o:o + H] = w.astype(bfloat16).view(np.uint16)

        put("in", f"blk.{self.layers[0]}.attn_norm.weight")
        for i, L in enumerate(self.layers):
            put((L, "o"), f"blk.{L}.ffn_norm.weight")
            put((L, "d"), f"blk.{self.layers[i + 1]}.attn_norm.weight" if i + 1 < len(self.layers)
                else "output_norm.weight")
        dev.flush("NP")
        if self.nw:  # (per layer [q_norm | k_norm] fp32, the prep's NW objects)
            nw = dev.view("NW")
            for i, L in enumerate(self.layers):
                w = np.concatenate([np.asarray(self.ov.gguf.tensor(f"blk.{L}.attn_{n}_norm.weight").dequantize(),
                                               np.float32).reshape(-1) for n in "qk"]).view(np.uint8)
                nw[i * self.nw:i * self.nw + w.size] = w
            dev.flush("NW")
        if self.paro:  # (the rotations' objects, the norms' weights folded into their consumers')
            ro, g = dev.view("RO"), self.ov.gguf
            for (L, name), off in self.ro_off.items():
                norm = {"q": "attn_norm", "k": "attn_norm", "v": "attn_norm", "gate": "ffn_norm", "up": "ffn_norm"}.get(name)
                gamma = np.asarray(g.tensor(f"blk.{L}.{norm}.weight").dequantize(), np.float32).reshape(-1) if norm else None
                obj = g.tensor(self.ov.image.tensor_name(L, name)).rot().tan_form(gamma, unit=True).pair_objects(
                    row_floats(name == "down"))
                ro[off:off + obj.size] = obj.reshape(-1)
            dev.flush("RO")
        cs = PA.cs_table(self.cfg.rope_inv_freq(), self.cs_rows).view(np.uint8).reshape(-1)
        dev.view("CS")[:cs.size] = cs
        dev.flush("CS")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def params(self, T: int, p0: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk of size T at position p0."""
        prep = next(p for (_, pt, _), p in self.ops[self._t(T)].preps.items() if pt == self._pt(T))
        return prep.params(p0) | self.attn[T].params(p0) | self.chunk_params(T)

    def run(self, x: np.ndarray, p0: int, T: int = 0) -> None:
        """A chunk of size T (default: the smallest that holds x): x (n, hidden) the embeddings of positions p0 .. p0 +
        n - 1 (the caches hold the positions before). Leaves the layers' K / V of the positions in the caches and the
        last layer's output in PX (``hidden``)."""
        T = self._size(x.shape[0], p0, T)
        self._stage_px(x, T, bfloat16)
        self._launch(T, p0, self.params(T, p0))

    def run_packed(self, x: np.ndarray, p0: int, pos: np.ndarray, lo: np.ndarray, T: int = 0, lead: int = 0) -> None:
        """A packed chunk of size T (default: the smallest of ``pack_sizes`` that holds x): x (n, hidden) the segments'
        embeddings back to back, ``pos`` (n,) their rotary positions, ``lo`` (n,) per token its segment's first (an index
        into x); every row sees the caches' positions before p0 (a shared prefix) and its segment's tokens up to itself
        (segments of up to ``PACK_SPAN`` tokens). ``lead`` (0 or ``self.lead``): x's first rows a prompt at p0 that every
        segment after it sees too (the lead forms a separate segment; the caches then hold it as a sequence). Leaves the
        last layer's output rows in PX (``hidden``); the caches hold no sequence after p0 + lead."""
        n, dev, hd = x.shape[0], self.ov.dev, self.shape.hd
        T = T or next(t for t in self.pack_sizes if t >= n)
        self._size(n, p0, T)
        assert ((np.arange(n) - lo) < PACK_SPAN).all() and (lo <= np.arange(n)).all(), "segments of PACK_SPAN tokens"
        assert lead in (0, self.lead) and (lo[:lead] == 0).all() and (lo[lead:] >= lead).all(), "a lead of a group"
        self._stage_px(x, T, bfloat16)
        R = self.ov.max_positions  # (the chunk's cos / sin rows past the text positions'; padding rows: separate ones)
        rows = PA.cs_rows(self.cfg.rope_inv_freq(), np.concatenate([pos, p0 + np.arange(n, T)]))
        dev.view("CS")[4 * hd * R:4 * hd * (R + T)] = rows.view(np.uint8).reshape(-1)
        dev.flush("CS", 4 * hd * R, 4 * hd * T)
        seg = self.pattn[T].seg(np.concatenate([lo, np.arange(n, T)]))
        dev.view("SEG")[:seg.size] = seg
        dev.flush("SEG", 0, seg.size)
        ring = self._ring(T, p0, lead)
        attn = (self.rattn if ring else self.pattn)[T]
        self._launch(T, p0, self.params(T, p0) | {PA.P_CS: 2 * hd * R} | attn.params(p0, lead),
                     key=("ring" if ring else "pack", T))

    def _ring(self, T: int, p0: int, lead: int = 0) -> bool:
        """Whether a packed chunk of size T at p0 runs the ring attention (its memory tiles hold the history and the
        lead)."""
        return T in self.rattn and (p0 + lead) // self.shape.pg <= self.rattn[T].ring

    def hidden(self, i: int, n: int = 1) -> np.ndarray:
        """Rows i .. i + n - 1 (n, hidden) of the last chunk's output residual (bf16 values, fp32; the LM head's input
        before its norm)."""
        return self._px_rows(i, n, bfloat16)

    # ------------------------------------------------------------------
    # Time estimates
    # ------------------------------------------------------------------

    def attention_seconds(self, p0: int, S: float, packed: bool = False) -> float:
        """Estimated time of a layer's flash attention over a chunk of S sub-chunks at p0 (``packed``: the packed
        attention's): the cache records its passes stream, RECORD_S each; the ring attention's by its passes."""
        T = round(S * SUB)
        if packed and self._ring(T, p0):
            return RING_FIXED_S + RING_PASS_S * self.rattn[T].n_pass
        if not packed and self._grouped(T):
            return self.attn[T].seconds(p0)
        return RECORD_S * (self.pattn if packed else self.attn)[T].records(p0)

    def layer_seconds(self, L: int, p0: int, S: float = 1) -> float:
        """(per sub-chunk, or the fraction T / SUB of one, the GEMMs by the bytes of their weights, WEIGHT_S each (the
        norms and the prep included); the flash attention (``attention_seconds``); CFG_S per ConfigureOp)"""
        return self._layer_static(L, S) + self.attention_seconds(p0, S)

    def packed_seconds(self, T: int, p0: int) -> float:
        S = self.subs(T)
        return sum(self._layer_static(L, S) + self.attention_seconds(p0, S, packed=True) for L in self.layers)

    def _phases(self, L: int) -> tuple[str, ...]:
        return PARO_REGIONS if self.paro else PHASES

    def layer_configs(self, L: int) -> int:
        """(its GEMM objects, the prep and attention, the norms; PARO: the rotations of q / k / v, o, gate / up and down)"""
        n = len({id(g.op) for name in PHASES for g in self.plans[(L, name)].gemms}) + 2 + 2
        return n + 4 if self.paro else n

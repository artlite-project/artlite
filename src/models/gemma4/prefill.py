"""The prefill of a Gemma 4 model: a prompt chunk of up to ``MAX_T`` tokens through the layers that own a KV cache, on
the decode overlay's buffers (``overlay.GemmaOverlay``: the weight image, the KV caches), so the decode continues from
the caches the chunk leaves. The layers that share a cache (E4B's 24 .. 41) only matter for a prompt's last token: a
decode step from the last own-cache layer on (its input: ``residual``) finishes it, with the LM head
(``NpuGemma.forward``).

A chunk of T tokens (``SIZES``: multiples of 288) runs layer-major in S = T / ``SUB`` sub-chunks: each operator of a
layer runs over the sub-chunks back to back on buffer slices ``SUB`` tokens apart (consecutive runs of one operator
share its configuration: a ConfigureOp per layer and operator), the flash attention once over the whole chunk.
The residual stream x is fp32 (PX, ``prefill.norm.ResidualNormOperator``). The chunk starts with the per-layer
projection of the embeddings (``ple``, the decode image's Q8_0 copy, the own-cache layers' rows) on x's
panels (PXR: a ``plain`` norm of a zero delta, x unchanged) -> PP. Per layer L (the decode's order):

- qkv GEMM (``prefill.gemm``) of xn (the norm's bfp16 panels) -> G; the attention prep of the layer kind
  (``attn_prefill``: Q panels into QS, the chunk's K / V records into the layer's cache), the flash attention over the
  chunk -> A (the O GEMM's panels);
- O GEMM -> Y; norm ``post``: x += norm(Y) post_attention_norm, xn = norm(x) ffn_norm;
- gate_up GEMM with the GELU epilogue -> HP; down GEMM in four K parts -> F; norm ``plain``: x += norm(F)
  post_ffw_norm, xn = x (the per-layer input gate's input);
- gate GEMM -> GY; ``prefill_ple``: gelu(GY) pli -> HPL, pli from the layer's rows of PP and the host's per-layer
  token rows (E: the token lookup alone, ``GemmaHost.layer_rows``); proj GEMM -> P; norm ``post`` with the output
  scale: x = (x + norm(P) post_norm) layer_output_scale, xn = norm(x) of the next layer's attn_norm.

The last layer stops after its attention prep (its cache is all the prefill leaves). The first layer's input norm
(``in``) starts the chunk.

The control code is assembled on the host from one library ELF and runs in pieces of whole layers
(``prefill.chunks.ChunkPrefill``). A sub-chunk is the GEMMs' whole MAC tiles: 3 MAC rows of 96 tokens.

A PARO checkpoint (``image``'s PARO layout; the decode's ``paro_steps``): chunks of multiples of ``PARO_SUB`` (GemmQ's
passes of 64 tokens a core row), the norms' x / rms (the pgate's input: x itself) as bf16 blocks (``bf16``), their
weights folded into the consumers' rotations (``prefill.rotate``, objects in RO): after a norm its copies side by side
in XR (q, k, v; gate, up; pgate), the attention's A into AR, gate and up of row tile pairs in GEMMs of both
(``plan_gate_up_pair``'s ``act``: h = gelu(gate) up in their epilogue) into GU, which down's rotation reads (HR), the
per-layer input h dense (HPL) and rotated (HPR: proj's K 256 as row groups of 4, each a pass of the A strip). q, k and
v write G in one layout (``prefill.gemm.joined_layout``: k and v a KV head's quarters a column, the prep's ``k`` / ``v``
taps). The GEMMs but q / k / v, pgate and down and the rotations run in items of ``PARO_BIG`` tokens where a chunk is
made of them.

Precision: layer 23's caches end within 2-3% (K / V rms) of the decode path's, ~4% / 6% of the fp32 model's on long
prompts (the decode path: ~1% / 1.6%). The GEMMs' single bfp16 inputs, their weights as bfp16 panels (the Q4_0 scale
rounded into 8-bit mantissas) and the MAC loop's bf16 C tile between k-tiles cost about equally (a CPU simulation of
the rounding points); the down GEMM's K parts halve its C tile's share; the attention's P as single bfp16 panels
would double the error (hence hi + lo).
"""

import dataclasses
import math
from collections.abc import Sequence
from concurrent.futures import Future
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode.image import Region, TileImage
from artlite.operators.base import ArtcOperator
from artlite.operators.design import COLS
from artlite.operators.util import arg_bytes
from artlite.prefill import gemm as PG
from artlite.prefill.chunks import CONFIG_S, ChunkPrefill, heads_ref, positions_bound
from artlite.prefill.norm import ResidualNormOperator, residual_params
from artlite.prefill.rotate import OBJ as ROT_OBJ
from artlite.prefill.rotate import PrefillRotOperator
from artlite.prefill.row_group import row_group_gemm

from . import attn_prefill as AP
from .overlay import GUARD, KV_PAD, GemmaOverlay
from .prefill_ple import PleOperator

SUB = 288  # tokens per sub-chunk (the operators' T: the GEMMs' whole passes of 3 MAC rows x 96 tokens)
SIZES = tuple(range(SUB, 2049, SUB))  # chunk sizes (a flash attention design each per layer kind)
MAX_T = SIZES[-1]
# the time model's (``layer_seconds``: the GEMMs by the bytes of their weights, ~45 ms per GB: Gemma's tiles stream a third
# more than they hold; per GEMM and per norm and op)
WEIGHT_S, GEMM_S, OP_S = 0.045e-9, 0.1e-3, 0.15e-3
PAD_ROWS = 64  # rows past a chunk's buffers (a GEMM's padding rows past its tokens, if any)
PHASES = ("qkv", "o", "gate_up", "down", "gate", "proj")
DOWN_CHUNKS = 5  # K chunks per down part (4 of E4B's 20: each part's A strip stays in the memtile, each sums 40
# k-tiles in its bf16 C tile; the norm adds the parts in fp32)
NORMS = ("o", "d", "p")  # a layer's residual updates (after o, down, proj)
PARO_SUB = 256  # (a PARO checkpoint's sub-chunk: GemmQ's passes of 64 tokens a core row)
PARO_SIZES = tuple(range(PARO_SUB, 2049, PARO_SUB))
PARO_ROT = ("qkv", "o", "gu", "down", "pg", "proj")  # (a layer's rotations, ``_paro_init``)
PARO_REGIONS = ("q", "k", "v", "o", "gate", "up", "down", "pgate", "proj")  # (a PARO checkpoint's GEMM regions)
PARO_PLANS = ("qkv", "o", "gate_up", "down", "pgate", "proj")
PARO_BIG = 1024  # (PARO: most operators' block where a chunk is made of them, ``_paro_init``: fewer items)
PARO_MID = 512  # (PARO: down's, its norm's and the prep's)


def plan_gemm(img: TileImage, region: Region, T: int, *, pitch: int = 0, ops: dict[tuple, Any] | None = None
              ) -> PG.PhasePlan:
    """A GEMM phase of the prefill (``prefill.gemm.plan_phase``): gate / up with the GELU epilogue, down in K parts of
    ``DOWN_CHUNKS`` chunks."""
    return PG.plan_down_parts(img, region, T, pitch=pitch, ops=ops, act="gelu", down_chunks=DOWN_CHUNKS)


class GemmaPrefill(ChunkPrefill):
    """The prefill of an overlay's own-cache layers in chunks of the sizes ``SIZES`` (those within the overlay's
    caches); ``run`` runs one."""

    SUB, MAX_T, NAME, KV_PAD = SUB, MAX_T, "gemma_prefill", KV_PAD

    def __init__(self, overlay: GemmaOverlay):
        self.paro = overlay.paro
        sizes = SIZES
        if self.paro:  # (module docstring's "PARO")
            self.SUB, self.MAX_T = PARO_SUB, PARO_SIZES[-1]
            sizes = tuple(t for t in PARO_SIZES if t % PARO_SUB == 0)
        super().__init__(overlay, sizes)
        ov, cfg, img, H = overlay, self.cfg, self.img, self.H
        if self.paro:
            self._paro_init()
            return
        own = [L for L in ov.layers if cfg.kv_source(L) == L]
        assert own == ov.layers[:len(own)], "the own-cache layers first"
        self.layers = self.kv_layers = own
        self.d_pitch = dp = PG.d_pitch(img, SUB)
        self.pitch = {}  # (the qkv layout's pitch per head_dim)
        for L in own:
            hd = cfg.head_dim(L)
            r = img.region(L, "qkv")
            self.pitch[hd] = max(self.pitch.get(hd, 0), plan_gemm(img, r, SUB).layout.pitch)
        gemms: dict[tuple, Any] = {}  # (one object per distinct GEMM)
        self.plans = {(L, name): plan_gemm(img, img.region(L, name), SUB, ops=gemms, pitch=dp if name in PG.OUT else
                                           self.pitch[cfg.head_dim(L)] if name == "qkv" else 0)
                      for L in own for name in PHASES}
        down = [self.plans[(L, "down")] for L in own]
        self.parts = down[0].parts
        assert all(d.parts == self.parts for d in down) and self.parts in (1, 2, 4)
        self.f_part = max(arg_bytes(g.op, 2) for d in down for g in d.gemms)  # (a down part's C)
        gl = self.plans[(own[0], "gate")].layout
        assert gl.pitch == 64 and gl.off["gate"] == 0, gl
        self.ple_plan = plan_gemm(img, img.region(-1, "ple"), SUB, ops=gemms)  # (the own-cache layers' rows)
        eps = cfg.rms_norm_eps
        self.n_raw = ResidualNormOperator(T=SUB, E=H, mode="plain", eps=eps, d_pitch=dp)  # (x's panels: a zero delta)
        self.n_in = ResidualNormOperator(T=SUB, E=H, mode="in", eps=eps)
        self.n_o = ResidualNormOperator(T=SUB, E=H, mode="post", eps=eps, d_pitch=dp)
        self.n_d = ResidualNormOperator(T=SUB, E=H, mode="plain", eps=eps, d_pitch=dp, deltas=self.parts,
                                     d_stride=self.f_part // 2 if self.parts > 1 else 0)
        self.n_p = ResidualNormOperator(T=SUB, E=H, mode="post", eps=eps, d_pitch=dp, scale=True)
        self.ple = PleOperator(T=SUB, pitch=self.ple_plan.layout.pitch, eps=eps * H)
        self.hds = sorted({cfg.head_dim(L) for L in own})
        self.kind = {hd: AP.kind_of(cfg, hd, ov.at.kp) for hd in self.hds}
        bound = positions_bound(ov.max_positions, self.cfg.max_position_embeddings)
        self.cs_rows, cs_bound = ov.max_positions + self.MAX_T, bound + self.MAX_T  # (the table's rows, the operators')
        # (per KV head: the operators' at the library's bound, the overlay's pitch per run)
        self.kv_bytes = {cfg.head_dim(L): ov.kv_bytes(L, bound) for L in own}
        self.kv_pitch = {cfg.head_dim(L): ov.kv_bytes(L) for L in own}
        # (the KV arguments past a layer's caches: the overlay's padding at the end)
        pad = self.kv_pad = KV_PAD // 16 * ov.G * AP.OBJ
        self.prep = {hd: AP.GemmaPrepOperator(T=SUB, cfg=cfg, hd=hd, layout=self.plans[(next(
            L for L in own if cfg.head_dim(L) == hd), "qkv")].layout, kv_bytes=self.kv_bytes[hd],
            cs_positions=cs_bound, kp=ov.at.kp) for hd in self.hds}
        self.attn = {(hd, T): AP.GemmaAttnOperator(T=T, cfg=cfg, hd=hd, kv_bytes=self.kv_bytes[hd], kv_pad=pad,
                                                   kp=ov.at.kp) for hd in self.hds for T in self.sizes}
        self._starts: dict[int, list[int]] = {}  # (per chunk size: its layers' first items, ``_layer_starts``)
        self._rows()
        self._library()

    def _paro_init(self) -> None:
        """A PARO checkpoint's operators (module docstring's "PARO")."""
        ov, cfg, img, H, t = self.ov, self.cfg, self.img, self.H, self.SUB
        own = [L for L in ov.layers if cfg.kv_source(L) == L]
        assert own == ov.layers[:len(own)], "the own-cache layers first"
        self.layers = self.kv_layers = own
        self.hds = sorted({cfg.head_dim(L) for L in own})
        self.kh = PG.input_k(img, ("q", "k", "v", "gate", "up", "pgate"))
        assert self.kh == H, "the norms' bf16 blocks: the GEMMs' K"
        self.d_pitch = dp = PG.d_pitch(img, t)
        gemms: dict[tuple, ArtcOperator] = {}  # (one object per distinct GEMM)
        self.pitch = {}
        for L in own:
            hd = cfg.head_dim(L)
            lay = PG.joined_layout([img.region(L, n) for n in "qkv"], t)
            self.pitch[hd] = max(self.pitch.get(hd, 0), lay.pitch)
        # (blocks of u tokens: the GEMMs but down's, the rotations, the norms but the one after down, the PLE: PARO_BIG
        # where a chunk is made of them; of v: down, its norm (its K parts' C a block apart: a shim step's reach), the
        # prep: PARO_MID)
        self.big = PARO_BIG if any(T % PARO_BIG == 0 for T in self.sizes) else 0
        self.mid = PARO_MID if any(T % PARO_MID == 0 for T in self.sizes) else 0
        us, vs = sorted({t, self.big} - {0}), sorted({t, self.mid} - {0})
        self.gplans = {u: self._paro_plans(u, gemms) for u in us}
        self.plans = dict(self.gplans[t])
        self.dplans = {v: {L: plan_gemm(img, img.region(L, "down"), v, ops=gemms, pitch=dp) for L in own} for v in vs}
        for L in own:
            self.plans[(L, "down")] = self.dplans[t][L]
        down = [d for p in self.dplans.values() for d in p.values()]
        self.parts = down[0].parts
        assert all(d.parts == self.parts for d in down) and self.parts in (1, 2, 4)
        self.f_parts = {v: max(arg_bytes(g.op, 2) for d in p.values() for g in d.gemms) for v, p in self.dplans.items()}
        self.f_part = self.f_parts[t]
        gl = self.plans[(own[0], "pgate")].layout
        assert gl.pitch == 64 and gl.off["pgate"] == 0, gl
        self.ple_plans = {u: plan_gemm(img, img.region(-1, "ple"), u, ops=gemms) for u in self.gplans}
        self.ple_plan = self.ple_plans[t]
        assert all(p.layout == self.ple_plan.layout for p in self.ple_plans.values())
        self.rots = {u: self._paro_rots(u) for u in self.gplans}
        eps = cfg.rms_norm_eps
        self.norms = {u: {"raw": ResidualNormOperator(T=u, E=H, mode="plain", eps=eps, d_pitch=dp),  # (x's panels)
                          "in": ResidualNormOperator(T=u, E=H, mode="in", eps=eps, bf16=True),
                          "o": ResidualNormOperator(T=u, E=H, mode="post", eps=eps, d_pitch=dp, bf16=True),
                          "p": ResidualNormOperator(T=u, E=H, mode="post", eps=eps, d_pitch=dp, scale=True, bf16=True)}
                      for u in us}
        self.n_ds = {v: ResidualNormOperator(T=v, E=H, mode="plain", eps=eps, d_pitch=dp, deltas=self.parts,
                                             d_stride=self.f_parts[v] // 2 if self.parts > 1 else 0, bf16=True)
                     for v in vs}
        self.n_raw, self.n_in = self.norms[t]["raw"], self.norms[t]["in"]
        self.ples = {u: PleOperator(T=u, pitch=self.ple_plan.layout.pitch, eps=eps * H, dense=True) for u in us}
        self.ple = self.ples[t]
        self.kind = {hd: AP.kind_of(cfg, hd, ov.at.kp) for hd in self.hds}
        bound = positions_bound(ov.max_positions, self.cfg.max_position_embeddings)
        self.cs_rows, cs_bound = ov.max_positions + self.MAX_T, bound + self.MAX_T  # (the table's rows, the operators')
        # (per KV head: the operators' at the library's bound, the overlay's pitch per run)
        self.kv_bytes = {cfg.head_dim(L): ov.kv_bytes(L, bound) for L in own}
        self.kv_pitch = {cfg.head_dim(L): ov.kv_bytes(L) for L in own}
        pad = self.kv_pad = KV_PAD // 16 * ov.G * AP.OBJ
        self.preps = {(hd, v): AP.GemmaPrepOperator(T=v, cfg=cfg, hd=hd, layout=self.plans[(next(
            L for L in own if cfg.head_dim(L) == hd), "qkv")].layout, kv_bytes=self.kv_bytes[hd],
            cs_positions=cs_bound, kp=ov.at.kp) for hd in self.hds for v in vs}
        self.prep = {hd: self.preps[(hd, t)] for hd in self.hds}  # (``params``: every block size's)
        self.attn = {(hd, T): AP.GemmaAttnOperator(T=T, cfg=cfg, hd=hd, kv_bytes=self.kv_bytes[hd], kv_pad=pad,
                                                   kp=ov.at.kp) for hd in self.hds for T in self.sizes}
        self._starts: dict[int, list[int]] = {}
        self._rows()
        self._library()

    def _paro_plans(self, u: int, gemms: dict[tuple, ArtcOperator]) -> dict[tuple[int, str], PG.PhasePlan]:
        """(PARO) The GEMM plans of blocks of u tokens but down's: q, k, v into one layout, each from its copy in XR;
        gate and up of row tile pairs, h = gelu(gate) up into GU (``plan_gate_up_pair``'s ``act``); o; pgate from its
        copy; proj's row groups."""
        img, H, cfg = self.img, self.H, self.cfg
        plans = {}
        for L in self.layers:
            regs = [img.region(L, n) for n in "qkv"]
            lay = PG.joined_layout(regs, u, self.pitch[cfg.head_dim(L)])
            assert lay == PG.joined_layout(regs, self.SUB, self.pitch[cfg.head_dim(L)]), "one layout at every block size"
            gs = [dataclasses.replace(g, a=f"XR3{c}") for c, r in enumerate(regs)
                  for g in PG.plan_phase(img, r, u, ops=gemms, layout=lay, a_width=3 * H).gemms]
            plans[(L, "qkv")] = PG.PhasePlan(gs, lay)
            gu = PG.plan_gate_up_pair(img, img.region(L, "gate"), img.region(L, "up"), u, gemms, 2 * H, act="gelu")
            assert len(gu.gemms) == 2  # (per parity of the row tile pairs: gate on copy 0, up on copy 1)
            gu.gemms = [dataclasses.replace(g, a="XR20") for g in gu.gemms]
            plans[(L, "gate_up")] = gu
            plans[(L, "o")] = plan_gemm(img, img.region(L, "o"), u, ops=gemms, pitch=self.d_pitch)
            pg = PG.plan_phase(img, img.region(L, "pgate"), u, ops=gemms)
            pg.gemms = [dataclasses.replace(g, a="XR10") for g in pg.gemms]
            plans[(L, "pgate")] = pg
            proj = img.region(L, "proj")  # (a column's tiles in one pass, a weight pass per 256 tokens)
            plans[(L, "proj")] = PG.PhasePlan([row_group_gemm(proj, u, pitch=self.d_pitch, ops=gemms, mac_rows=2,
                                                                 m=128, tiles=proj.blocks[0].tiles)], None)
        return plans

    def _paro_rots(self, u: int) -> dict[str, PrefillRotOperator]:
        """(PARO) The rotations of blocks of u tokens: a norm's copies (q, k, v; gate, up; pgate: x itself), the
        attention's A per head_dim, down's of h (gate / up's bf16 blocks), proj's of the per-layer input h."""
        cfg, H, img = self.cfg, self.H, self.img
        I, D = cfg.intermediate_size, cfg.per_layer_dim
        rots = {"qkv": PrefillRotOperator(T=u, K=H, copies=3, bf16=True),
                "gu": PrefillRotOperator(T=u, K=H, copies=2, bf16=True),
                "down": PrefillRotOperator(T=u, K=I, bf16=True),
                "pg": PrefillRotOperator(T=u, K=H, bf16=True),
                "proj": PrefillRotOperator(T=u, K=D, narrow=True)}
        for hd in self.hds:
            L = next(L for L in self.layers if cfg.head_dim(L) == hd)
            rots[f"o{hd}"] = PrefillRotOperator(T=u, K=img.region(L, "o").K_in)
        return rots

    def _rot_tensors(self, L: int, kind: str) -> Sequence[tuple[str, str | None]]:
        """(PARO) The linears of a rotation of layer L (its copies in turn) and the norm weight folded into each."""
        b = f"blk.{L}."
        return {"qkv": [(f"{b}attn_{n}.weight", b + "attn_norm.weight") for n in "qkv"],
                "gu": [(f"{b}ffn_{n}.weight", b + "ffn_norm.weight") for n in ("gate", "up")],
                "down": [(b + "ffn_down.weight", None)], "pg": [(b + "inp_gate.weight", None)],
                "proj": [(b + "proj.weight", None)]}.get(kind) or [(b + "attn_output.weight", None)]

    def _layer_plans(self, L: int) -> list[PG.PhasePlan]:
        return [self.plans[(L, name)] for name in (PARO_PLANS if L != self.layers[-1] else ("qkv",))]

    # ------------------------------------------------------------------
    # The runlists
    # ------------------------------------------------------------------

    def _paro_rows(self) -> None:
        cfg, H = self.cfg, self.H
        hd = max(self.hds)
        self.pr = 9 * H // 8  # (a token's row of panels)
        self.rb = {"PX": 4 * H, "PXN": 2 * H, "XR": 3 * self.pr, "G": 2 * COLS * max(self.pitch.values()),
                   "A": 9 * COLS * hd // 8, "AR": 9 * COLS * hd // 8, "Y": 2 * COLS * self.d_pitch,
                   "GU": 2 * cfg.intermediate_size, "HR": 9 * cfg.intermediate_size // 8, "GY": 2 * COLS * 64,
                   "HPL": 9 * cfg.per_layer_dim // 8, "HPR": 9 * cfg.per_layer_dim // 8, "P": 2 * COLS * self.d_pitch,
                   "E": 2 * cfg.per_layer_dim, "QS": COLS * max(k.qp for k in self.kind.values()) // 8,
                   "PXR": 9 * H // 8, "PP": 2 * self.ple_plan.layout.N}
        self.np_off: dict[str | tuple[int, str], int] = {"in": 0, "raw": 16 * H}
        k = 2
        for L in self.layers[:-1]:
            for n in NORMS:
                self.np_off[(L, n)] = k * 16 * H
                k += 1
        self.prm_off = {L: i * 4096 for i, L in enumerate(self.layers)}
        self.ro_off: dict[tuple[int, str], int] = {}  # (the rotations' objects in RO: a copy's groups after another's)
        k = 0
        for L in self.layers:
            for kind in PARO_ROT if L != self.layers[-1] else ("qkv",):
                op = self.rots[self.SUB][f"o{cfg.head_dim(L)}" if kind == "o" else kind]
                self.ro_off[(L, kind)] = k
                k += op.copies * op.K // 128 * ROT_OBJ

    def _paro_runlist(self, S: int) -> list[tuple]:
        ov, cfg, rb = self.ov, self.cfg, self.rb
        sl, t = self._sl, self.SUB
        T = S * t
        u = self.big if self.big and T % self.big == 0 else t  # (``_paro_init``'s blocks: nb of u tokens, nv of v)
        v = self.mid if self.mid and T % self.mid == 0 else t
        nb, nv, gp, rots, nrm = T // u, T // v, self.gplans[u], self.rots[u], self.norms[u]
        fp, n_d, ple = self.f_parts[v], self.n_ds[v], self.ples[u]

        def blk(buf: str, j: int, op: ArtcOperator, *, i: int, row: int = 0, extra: int = 0, n: int = 0) -> str:
            # (block j's slice of n tokens a block, default u)
            return sl(buf, j * (n or u) * (row or rb[buf]) + extra, op, i=i)

        def rot(L: int, kind: str, src: str, dst: str, row: int = 0) -> list[tuple]:  # (a rotation's blocks; XR: the
            # copies side by side; row: of src and dst, default theirs)
            op = rots[f"o{cfg.head_dim(L)}" if kind == "o" else kind]
            ro = self.ro_off[(L, kind)]
            out = [sl("XR", j * u * op.copies * self.pr, op, i=2) if dst == "XR" else blk(dst, j, op, i=2, row=row)
                   for j in range(nb)]
            return [(op, blk(src, j, op, i=0, row=row), f"RO[{ro}:{ro + arg_bytes(op, 1)}]", out[j]) for j in range(nb)]

        def a_in(g: PG.Gemm, j: int) -> str:  # (copy c of C in XR, block j's)
            C, c = int(g.a[2]), int(g.a[3])
            return sl("XR", (j * u * C + 8 * c) * self.pr, g.op, i=0)

        n = nrm["raw"]
        rl: list[tuple] = [(n, self._np("raw", n), blk("PX", j, n, i=1), sl("Z", 0, n, i=2), blk("PX", j, n, i=3),
                            blk("PXR", j, n, i=4)) for j in range(nb)]
        rl += [(g.op, blk("PXR", j, g.op, i=0), self._w(g), blk("PP", j, g.op, i=2)) for g in self.ple_plans[u].gemms
               for j in range(nb)]
        n = nrm["in"]
        rl += [(n, self._np("in", n), blk("PX", j, n, i=1), blk("PXN", j, n, i=2)) for j in range(nb)]
        rl += rot(self.layers[0], "qkv", "PXN", "XR")
        ple_off = self.ple_plan.layout.off["ple"]
        starts = []
        for i, L in enumerate(self.layers):
            starts.append(len(rl))
            hd = cfg.head_dim(L)
            kd = self.kind[hd]
            rg, rq, ra = 2 * COLS * self.pitch[hd], COLS * kd.qp // 8, 9 * hd  # (the kind's G, QS, A rows)
            rl += [(g.op, a_in(g, j), self._w(g), blk("G", j, g.op, i=2, row=rg))
                   for g in gp[(L, "qkv")].gemms for j in range(nb)]
            prep, attn = self.preps[(hd, v)], self.attn[(hd, T)]
            kv0, pitch = ov.kv_off[L], self.kv_pitch[hd]
            grp = v // kd.pg * kd.group
            cs = "CSS" if kd.swa else "CSF"
            prm = f"PRM[{self.prm_off[L]}:{self.prm_off[L] + arg_bytes(prep, 2)}]"
            rl += [(prep, blk("G", j, prep, i=0, row=rg, n=v), sl(cs, j * v * 8 * kd.rot, prep, i=1), prm,
                    blk("QS", j, prep, i=3, row=rq, n=v), heads_ref("KV", kv0 + j * grp, heads=AP.KVH, pitch=pitch))
                   for j in range(nv)]
            if i == len(self.layers) - 1:
                break
            rl.append((attn, sl("QS", 0, attn, i=0), heads_ref("KV", kv0, heads=AP.KVH, pitch=pitch, pad=self.kv_pad),
                       sl("A", 0, attn, i=2)))
            rl += rot(L, "o", "A", "AR", ra)
            (g,) = gp[(L, "o")].gemms
            rl += [(g.op, blk("AR", j, g.op, i=0, row=ra), self._w(g), blk("Y", j, g.op, i=2)) for j in range(nb)]
            n = nrm["o"]
            rl += [(n, self._np((L, "o"), n), blk("PX", j, n, i=1), blk("Y", j, n, i=2), blk("PX", j, n, i=3),
                    blk("PXN", j, n, i=4)) for j in range(nb)]
            rl += rot(L, "gu", "PXN", "XR")
            rl += [(g.op, a_in(g, j), self._w(g), blk("GU", j, g.op, i=2)) for g in gp[(L, "gate_up")].gemms
                   for j in range(nb)]
            rl += rot(L, "down", "GU", "HR")
            P = self.parts  # (block j's down parts at (P j + part) fp)
            rl += [(g.op, blk("HR", j, g.op, i=0, extra=2 * g.a_off, n=v), self._w(g),
                    sl("F", (P * j + g.part) * fp, g.op, i=2)) for g in self.dplans[v][L].gemms for j in range(nv)]
            rl += [(n_d, self._np((L, "d"), n_d), blk("PX", j, n_d, i=1, n=v), sl("F", P * j * fp, n_d, i=2),
                    blk("PX", j, n_d, i=3, n=v), blk("PXN", j, n_d, i=4, n=v)) for j in range(nv)]
            rl += rot(L, "pg", "PXN", "XR")
            (g,) = gp[(L, "pgate")].gemms
            rl += [(g.op, a_in(g, j), self._w(g), blk("GY", j, g.op, i=2)) for j in range(nb)]
            li = self.layers.index(L)
            e = li * (self.MAX_T + PAD_ROWS) * rb["E"]
            rl += [(ple, blk("GY", j, ple, i=0), blk("PP", j, ple, i=1, extra=2 * (ple_off + 32 * li)),
                    blk("E", j, ple, i=2, extra=e), sl("PLW", 0, ple, i=3), blk("HPL", j, ple, i=4)) for j in range(nb)]
            rl += rot(L, "proj", "HPL", "HPR")
            (g,) = gp[(L, "proj")].gemms
            rl += [(g.op, blk("HPR", j, g.op, i=0), self._w(g), blk("P", j, g.op, i=2)) for j in range(nb)]
            n = nrm["p"]
            rl += [(n, self._np((L, "p"), n), blk("PX", j, n, i=1), blk("P", j, n, i=2), blk("PX", j, n, i=3),
                    blk("PXN", j, n, i=4)) for j in range(nb)]
            rl += rot(self.layers[i + 1], "qkv", "PXN", "XR")
        self._starts[T] = [*starts, len(rl)]
        return rl

    def _rows(self) -> None:
        """Bytes per token of the chunk's buffers."""
        if self.paro:
            return self._paro_rows()
        cfg, H = self.cfg, self.H
        hd = max(self.hds)
        self.rb = {"PX": 4 * H, "PXN": 9 * H // 8, "G": 2 * COLS * max(self.pitch.values()), "A": 9 * COLS * hd // 8,
                   "Y": 2 * COLS * self.d_pitch, "HP": 9 * cfg.intermediate_size // 8, "GY": 2 * COLS * 64,
                   "HPL": 9 * COLS * 64 // 8, "P": 2 * COLS * self.d_pitch, "E": 2 * cfg.per_layer_dim,
                   "QS": COLS * max(k.qp for k in self.kind.values()) // 8, "PXR": 9 * H // 8,
                   "PP": 2 * self.ple_plan.layout.N}
        self.np_off = {}  # (the norms' parameter objects: [8][H] bf16 each)
        self.np_off["in"], self.np_off["raw"] = 0, 16 * H
        k = 2
        for L in self.layers[:-1]:
            for n in NORMS:
                self.np_off[(L, n)] = k * 16 * H
                k += 1
        self.prm_off = {L: i * 4096 for i, L in enumerate(self.layers)}  # (the preps' parameter objects)

    def _np(self, key: str | tuple[int, str], op: ArtcOperator) -> str:
        o = self.np_off[key]
        return f"NP[{o}:{o + arg_bytes(op, 0)}]"

    def _runlist(self, S: int) -> list[tuple]:
        if self.paro:
            return self._paro_runlist(S)
        ov, cfg, rb = self.ov, self.cfg, self.rb
        sl, tok = self._sl, self._tok
        T, fp = S * SUB, self.f_part
        n = self.n_raw
        rl: list[tuple] = [(n, self._np("raw", n), tok("PX", j, n, i=1), sl("Z", 0, n, i=2), tok("PX", j, n, i=3),
                            tok("PXR", j, n, i=4)) for j in range(S)]
        rl += [(g.op, tok("PXR", j, g.op, i=0), self._w(g), tok("PP", j, g.op, i=2)) for g in self.ple_plan.gemms
               for j in range(S)]
        rl += [(self.n_in, self._np("in", self.n_in), tok("PX", j, self.n_in, i=1), tok("PXN", j, self.n_in, i=2))
               for j in range(S)]
        ple_off = self.ple_plan.layout.off["ple"]
        starts = []
        for i, L in enumerate(self.layers):
            starts.append(len(rl))
            hd = cfg.head_dim(L)
            kd = self.kind[hd]
            rg, rq, ra = 2 * COLS * self.pitch[hd], COLS * kd.qp // 8, 9 * hd  # (the kind's G, QS, A rows)
            rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("G", j, g.op, i=2, row=rg))
                   for g in self.plans[(L, "qkv")].gemms for j in range(S)]
            prep, attn = self.prep[hd], self.attn[(hd, T)]
            kv0, pitch = ov.kv_off[L], self.kv_pitch[hd]
            grp = SUB // kd.pg * kd.group  # (a sub-chunk's cache groups)
            cs = "CSS" if kd.swa else "CSF"
            prm = f"PRM[{self.prm_off[L]}:{self.prm_off[L] + arg_bytes(prep, 2)}]"
            rl += [(prep, tok("G", j, prep, i=0, row=rg), sl(cs, j * SUB * 8 * kd.rot, prep, i=1), prm,
                    tok("QS", j, prep, i=3, row=rq), heads_ref("KV", kv0 + j * grp, heads=AP.KVH, pitch=pitch))
                   for j in range(S)]
            if i == len(self.layers) - 1:  # (the last layer: its cache only)
                break
            rl.append((attn, sl("QS", 0, attn, i=0), heads_ref("KV", kv0, heads=AP.KVH, pitch=pitch, pad=self.kv_pad),
                       sl("A", 0, attn, i=2)))
            (g,) = self.plans[(L, "o")].gemms
            rl += [(g.op, tok("A", j, g.op, i=0, row=ra), self._w(g), tok("Y", j, g.op, i=2)) for j in range(S)]
            n = self.n_o
            rl += [(n, self._np((L, "o"), n), tok("PX", j, n, i=1), tok("Y", j, n, i=2), tok("PX", j, n, i=3),
                    tok("PXN", j, n, i=4)) for j in range(S)]
            rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("HP", j, g.op, i=2))
                   for g in self.plans[(L, "gate_up")].gemms for j in range(S)]
            P = self.parts  # (sub-chunk j's down parts at (P j + part) fp)
            rl += [(g.op, tok("HP", j, g.op, i=0, extra=2 * g.a_off), self._w(g), sl("F", (P * j + g.part) * fp, g.op, i=2))
                   for g in self.plans[(L, "down")].gemms for j in range(S)]
            n = self.n_d
            rl += [(n, self._np((L, "d"), n), tok("PX", j, n, i=1), sl("F", P * j * fp, n, i=2), tok("PX", j, n, i=3),
                    tok("PXN", j, n, i=4)) for j in range(S)]
            (g,) = self.plans[(L, "gate")].gemms
            rl += [(g.op, tok("PXN", j, g.op, i=0), self._w(g), tok("GY", j, g.op, i=2)) for j in range(S)]
            li = self.layers.index(L)
            e = li * (self.MAX_T + PAD_ROWS) * rb["E"]  # (the layer's rows of E; of PP: its 32 at 32 li in each column's)
            rl += [(self.ple, tok("GY", j, self.ple, i=0), tok("PP", j, self.ple, i=1, extra=2 * (ple_off + 32 * li)),
                    tok("E", j, self.ple, i=2, extra=e), sl("PLW", 0, self.ple, i=3), tok("HPL", j, self.ple, i=4))
                   for j in range(S)]
            (g,) = self.plans[(L, "proj")].gemms
            rl += [(g.op, tok("HPL", j, g.op, i=0), self._w(g), tok("P", j, g.op, i=2)) for j in range(S)]
            n = self.n_p
            rl += [(n, self._np((L, "p"), n), tok("PX", j, n, i=1), tok("P", j, n, i=2), tok("PX", j, n, i=3),
                    tok("PXN", j, n, i=4)) for j in range(S)]
        self._starts[T] = [*starts, len(rl)]
        return rl

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def _own_sizes(self, own: dict[str, int]) -> None:
        for name, r in self.rb.items():  # (the GEMMs' padding rows past the last sub-chunk)
            own[name] = max(own.get(name, 0), (self.MAX_T + PAD_ROWS) * r) + (
                (len(self.layers) - 1) * (self.MAX_T + PAD_ROWS) * r if name == "E" else 0)
        own["F"] = own["F"] + (max(self.f_parts.values()) if self.paro else self.f_part)
        own["Z"] = max(arg_bytes(n["raw"], 2) for n in self.norms.values()) if self.paro else arg_bytes(self.n_raw, 2)
        own["PLW"] = arg_bytes(self.ple, 3)
        for hd, name in ((256, "CSS"), (512, "CSF")):  # (the tables, ``_bind``)
            if hd in self.kind:
                own[name] = self.cs_rows * AP.cs_table(self.cfg, self.kind[hd], 1).nbytes

    def _bind(self) -> None:
        """The norms' parameter objects (NP), the preps' (PRM), the cos / sin tables (CSS, CSF), the per-layer inputs'
        norm weights (PLW: per_layer_proj_norm / sqrt 2, bf16 hi | lo), the zero delta (Z)."""
        ov, dev, cfg, img, H = self.ov, self.ov.dev, self.cfg, self.img, self.H
        npb = dev.view("NP").view(np.uint16)

        def put(key: str | tuple[int, str], wp: str | None, w1: str | None, scale: float) -> None:
            o = self.np_off[key] // 2
            w = None if w1 is None else np.ones(H, np.float32) if self.paro else img._vec(w1)  # (PARO: in the rotations)
            v = residual_params(None if wp is None else img._vec(wp), w, scale, H)
            npb[o:o + v.size] = v.reshape(-1)

        put("in", None, f"blk.{self.layers[0]}.attn_norm.weight", 1.0)
        put("raw", None, None, 1.0)
        w = (img._vec("per_layer_proj_norm.weight") / np.float32(math.sqrt(2.0))).astype(np.float32)
        hi = w.astype(bfloat16)
        plw = np.concatenate([hi, (w - hi.astype(np.float32)).astype(bfloat16)])
        dev.view("PLW")[:plw.nbytes] = plw.view(np.uint8)
        dev.flush("PLW")
        dev.view("Z")[:] = 0
        dev.flush("Z")
        for i, L in enumerate(self.layers[:-1]):
            b = f"blk.{L}."
            put((L, "o"), b + "post_attention_norm.weight", b + "ffn_norm.weight", 1.0)
            put((L, "d"), b + "post_ffw_norm.weight", None, 1.0)
            sc = b + "layer_output_scale.weight"
            put((L, "p"), b + "post_norm.weight", f"blk.{self.layers[i + 1]}.attn_norm.weight",
                ov._scalar(sc) if sc in ov.gguf else 1.0)
        dev.flush("NP")
        prm = dev.view("PRM")
        for L, o in self.prm_off.items():
            c = AP.score_constant(ov._scalar(f"blk.{L}.attn_q_norm.weight"), ov._scalar(f"blk.{L}.attn_k_norm.weight"))
            v = AP.prm_object(self.kind[cfg.head_dim(L)], c).view(np.uint8)
            prm[o:o + v.size] = v
        dev.flush("PRM")
        for hd, name in ((256, "CSS"), (512, "CSF")):
            if hd in self.kind:
                cs = AP.cs_table(cfg, self.kind[hd], self.cs_rows).view(np.uint8).reshape(-1)
                dev.view(name)[:cs.size] = cs
                dev.flush(name)
        if self.paro:  # (the rotations' objects, the norms' weights folded into their consumers')
            ro = dev.view("RO")
            for (L, kind), off in self.ro_off.items():
                tok = self.rots[self.SUB][f"o{cfg.head_dim(L)}" if kind == "o" else kind].tok  # (its items' tokens)
                obj = np.concatenate([ov.gguf.tensor(t).rot().tan_form(None if w is None else img._vec(w), unit=True)
                                      .pair_objects(tok).reshape(-1) for t, w in self._rot_tensors(L, kind)])
                ro[off:off + obj.size] = obj
            dev.flush("RO")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def params(self, T: int, p0: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk of size T at position p0."""
        out = {}
        for hd in self.hds:  # (the operators of the library: e.g. the last layer's kind has no attention there)
            out |= self.prep[hd].params(p0, GUARD if self.kind[hd].swa else 0)
            if self.attn[(hd, T)] in self.lib:
                out |= self.attn[(hd, T)].params(p0)
        return out

    def residual(self, i: int) -> np.ndarray:
        """Row i of the last chunk's residual stream (hidden,) fp32 where the chunk leaves it: the input of the last
        layer (which only writes its cache here). A decode step from that layer on (``GemmaOverlay.step(start=)``)
        finishes the token: a prompt's last token without the layers before."""
        return self._px_rows(i, 1, np.float32)[0]

    def _write_e(self, e: np.ndarray, n: int, T: int) -> None:
        dev, d = self.ov.dev, self.cfg.per_layer_dim
        stride = (self.MAX_T + PAD_ROWS) * d  # (a layer's rows, bf16)
        pl = dev.view("E").view(np.uint16)
        b = np.asarray(e).reshape(n, -1, d)[:, :len(self.layers)].astype(bfloat16).view(np.uint16)
        for i in range(len(self.layers) - 1):
            pl[i * stride:i * stride + n * d] = b[:, i].reshape(-1)
            pl[i * stride + n * d:i * stride + T * d] = 0
        dev.flush("E")

    def run(self, x: np.ndarray, e: np.ndarray | Future, p0: int, T: int = 0) -> None:
        """A chunk of size T (default: the smallest that holds x): x (n, hidden) the scaled embeddings and e (n, layers,
        per_layer_dim) the per-layer token rows (``GemmaHost.layer_rows``; of the first layers at least: those of the
        prefill) of positions p0 .. p0 + n - 1 (the caches hold the positions before). Leaves the own-cache layers' K /
        V of the positions in the caches. e may be a Future: the chunk starts without it, and its first PLE item waits
        for it (a new piece: the host looks the rows up while the chunk's first operators run)."""
        n = x.shape[0]
        T = self._size(n, p0, T)
        self._stage_px(x, T, np.float32)
        hooks = None
        if isinstance(e, Future):  # (a piece from the first PLE item on)
            hooks = {self._ple_at(T): lambda: self._write_e(e.result(), n, T)}
        else:
            self._write_e(e, n, T)
        self._launch(T, p0, self.params(T, p0), hooks)

    def hook_points(self, T: int, p0: int, *, first: bool) -> tuple[int, ...]:
        """(a prompt's first chunk: its per-layer rows' hook)"""
        return (self._ple_at(T),) if first else ()

    def _ple_at(self, T: int) -> int:
        """The program item of a chunk's first PLE operator, where its per-layer rows are needed."""
        return next(i for i, (op, *_) in enumerate(self.runlists[T]) if isinstance(op, PleOperator))

    # ------------------------------------------------------------------
    # Time estimates
    # ------------------------------------------------------------------

    def attention_seconds(self, L: int, p0: int, S: int) -> float:
        """Estimated time of layer L's flash attention over a chunk of S sub-chunks at p0: the KV bytes its passes
        stream at ~40 GB/s (a sliding-window pass: 17 groups; a full one: every group from position 0) plus ~0.3 ms per
        sub-chunk."""
        kd = self.kind[self.cfg.head_dim(L)]
        T = S * self.SUB
        if kd.swa:
            groups = T // 32 * AP.WINDOW_GROUPS
        else:
            groups = sum(p0 // 16 + 2 * b + 2 for b in range(T // 32))
        return 2 * groups * kd.group / 40e9 + 0.3e-3 * S

    def layer_seconds(self, L: int, p0: int, S: int = 1) -> float:
        """(per sub-chunk the GEMMs by the bytes of their weights (~45 ms per GB: Gemma's tiles stream a third more
        than they hold) plus ~0.1 ms each, ~0.15 ms per norm and op; the flash attention (``attention_seconds``);
        CONFIG_S per ConfigureOp)"""
        names = PARO_REGIONS if self.paro else PHASES
        wbytes = sum(self.img.region(L, name).nbytes for name in names)
        s = S * (WEIGHT_S * wbytes + GEMM_S * len(names) + OP_S * (5 + 6 * self.paro))
        return s + self.attention_seconds(L, p0, S) + CONFIG_S * self.layer_configs(L)

    def layer_configs(self, L: int) -> int:
        if self.paro:  # (its GEMMs, the prep; the attention, 3 norms, 6 rotations (the next layer's qkv), the PLE)
            gemms = {id(g.op) for p in self._layer_plans(L) for g in p.gemms}
            return len(gemms) + 1 + (0 if L == self.layers[-1] else 1 + 3 + 6 + 1)
        if L == self.layers[-1]:
            return len({id(g.op) for g in self.plans[(L, "qkv")].gemms}) + 1
        gemms = {id(g.op) for name in PHASES for g in self.plans[(L, name)].gemms}
        return len(gemms) + 2 + 3 + 1

    def _layer_starts(self, T: int) -> list[int]:
        return self._starts[T]

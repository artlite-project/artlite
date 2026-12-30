"""A prompt chunk's records of an MTP drafter's cache (``qwen35.draft.QwenDraft``) in the model's chunk prefill
(``qwen35.prefill.QwenPrefill(draft=)``): the drafter's row at position q takes token q's embedding and the model's
output-normed hidden state of q - 1, and only its attention layer's K / V records outlive the prompt (the decode's
drafts read them), so a chunk computes eh_proj, attn_norm and the attention's input projection over its rows and
writes the records (``AttnPrepOperator``) into the drafter's KV cache at the chunk's positions:

- at the chunk's start (PX holds the embeddings): enorm(emb) as bfp16 panels into columns 0 .. H of PEH's rows of
  2 H (``PrefillNormOperator(out_pitch=, out_col=)``);
- after the last layer (PX holds its output x): hnorm(output_norm(x)) = (x w_out) w_h / rms(x w_out) into columns H ..
  (``PrefillNormOperator(pre=)``);
- eh_proj in two K parts (``prefill.gemm.plan_phase(k_part=)``: the enorm half, the hnorm half) into DY's two regions
  of R0 rows (each of 8 column slices at eh's output pitch: a Q6_K eh_proj's passes end in padding rows), the hnorm half's
  one row later: row q of the second region holds the projection of h_{q - 1} (its row
  0 the previous chunk's last valid row: ``carry``, zeros at position 0, after decode steps the host's: ``carry_of``);
  the residual norm adds both parts to a zero x (DZ) in fp32 and writes attn_norm(x0)'s panels (DPN);
- the drafter's attn_in GEMMs (DG; a PARO checkpoint's drafter: its q, k, v regions into one layout,
  ``prefill.gemm.joined_layout``), then the attention prep into the drafter's cache (its q / k norms in the prefill's
  PQN; its Q slots into QS, unused).

Buffers of the drafter's device by "D" + their name (``buffers``): its weight image DW (a model's own block: the
model's W), its KV cache DKV.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from ml_dtypes import bfloat16

from artlite.operators.design import COLS
from artlite.overlay import OverlayDevice
from artlite.prefill import attn256 as AP
from artlite.prefill import gemm as PG
from artlite.prefill.chunks import SUB_T, heads_ref
from artlite.prefill.drafter import DrafterPrefill, Item, Slice, Tok
from artlite.prefill.norm import PrefillNormOperator

from .draft import QwenDraft

if TYPE_CHECKING:
    from .overlay import QwenOverlay
    from .prefill import QwenPrefill


class DraftPrefill(DrafterPrefill):
    """The records of ``draft``'s cache for chunks of ``sizes`` (sub-chunks of at most ``sub``) of the prefill of the
    model ``prefill`` (its GEMM objects, its prep operators)."""

    def __init__(self, draft: QwenDraft, prefill: QwenPrefill):
        self.d, self.pf = draft, prefill
        cfg, img, H = draft.cfg, draft.image, draft.H
        self.L, self.H, self.eps = draft.L, H, cfg.rms_norm_eps
        self.R0 = max(prefill.sizes) + 64  # (rows of each of DY's regions: a chunk, its GEMMs' padding, the carry)
        # (a PARO checkpoint's drafter, from ``QwenDraft``'s rotated image: separate q, k and v regions in one layout)
        self.qkv = [img.region(self.L, n) for n in ("attn_q", "attn_k", "attn_v")] if img.paro else None
        self.pitch = (PG.joined_layout(self.qkv, prefill.SUB).pitch if self.qkv else
                      PG.phase_pitch(img, "attn_in", prefill.SUB))
        eh = SimpleNamespace(regions=[img.region(self.L, "eh")])  # (eh's own pitch: its widest of the sub-chunk sizes')
        self.d_pitch = max(PG.d_pitch(eh, prefill._t(T)) for T in prefill.sizes)
        self.row = 2 * COLS * self.d_pitch  # (bytes of a row of DY)
        self.wbuf = "W" if draft.w_of is not None else "DW"  # (the buffer of the drafter's weights)
        self.carry = np.zeros(self.row, np.uint8)  # (DY's second region's row 0: the last chunk's last valid row)
        self._w_h: np.ndarray | None = None  # (eh_proj's hnorm half, fp32: ``carry_of``)
        self.ops = {t: self._ops(t) for t in sorted({prefill._t(T) for T in prefill.sizes})}

    def _ops(self, t: int) -> SimpleNamespace:
        img, H, eps = self.d.image, self.H, self.eps
        r = img.region(self.L, "eh")
        assert not r.half and H % r.kc == 0, "eh_proj's [enorm half | hnorm half]: whole K chunks each"
        eh = PG.plan_phase(img, r, t, pitch=self.d_pitch, ops=self.pf._gemms, k_part=r.n_kc // 2)
        assert eh.parts == 2, "eh_proj as [enorm half | hnorm half]"
        if self.qkv:  # (each region's GEMMs on the one input, DPN)
            lay = PG.joined_layout(self.qkv, self.pf.SUB, self.pitch)
            attn = PG.PhasePlan([g for r in self.qkv for g in PG.plan_phase(img, r, t, ops=self.pf._gemms, layout=lay).gemms],
                                lay)
        else:
            attn = PG.plan_phase(img, img.region(self.L, "attn_in"), t, pitch=self.pitch, ops=self.pf._gemms)
        return SimpleNamespace(
            eh=eh, attn=attn,
            ne=PrefillNormOperator(T=t, add=False, E=H, eps=eps, out_pitch=2 * H, out_col=0, t_param=SUB_T),
            nh=PrefillNormOperator(T=t, add=False, E=H, eps=eps, pre=True, out_pitch=2 * H, out_col=H, t_param=SUB_T),
            nx=PrefillNormOperator(T=t, E=H, eps=eps, deltas=2, d_stride=self.R0 * self.row // 2,
                                   d_pitch=self.d_pitch if self.d_pitch != H // COLS else 0, t_param=SUB_T))

    def rows(self) -> dict[str, int]:
        """Bytes per token of the token buffers."""
        H = self.H
        return {"PEH": 9 * 2 * H // 8, "DZ": 2 * H, "DX0": 2 * H, "DPN": 9 * H // 8, "DG": 2 * COLS * self.pitch}

    def buffers(self) -> dict[str, object]:
        """The drafter's device buffers by the names the items use (a sequence's under their plain names: the
        selected one's, as the model's)."""
        dev = self.d.dev
        bufs = dev.buffers | {name: dev.buffers[b] for name, b in dev.alias.items()}
        return {"D" + k: v for k, v in bufs.items() if k != "W" or self.wbuf == "DW"}

    def carried(self) -> tuple[str, ...]:
        """(enorm(emb): the chunk's first items write it, the records' read it)"""
        return ("PEH",)

    def external(self) -> set[str]:
        """(their names before the drafter is loaded)"""
        names = {"D" + k for k in ("W", *self.d.sizes)}
        return names - {"DW"} if self.wbuf == "W" else names

    def _w(self, g: PG.Gemm) -> str:
        return f"{self.wbuf}[{g.w_off}:{g.w_off + g.op.w_bytes}]"

    def start_items(self, T: int, tok: Tok) -> list[Item]:
        """A chunk's first items (PX: the embeddings): enorm(emb) into PEH. ``tok(buf, j, op, i=, row=, extra=)``:
        the prefill's sub-chunk slices."""
        t = self.pf._t(T)
        ne = self.ops[t].ne
        return [(ne, tok("PX", j, ne, i=0), self._norm(0), tok("PEH", j, ne, i=2)) for j in range(T // t)]

    def end_items(self, T: int, tok: Tok, sl: Slice) -> list[Item]:
        """A chunk's last items (PX: the last layer's output): the records (module docstring)."""
        t = self.pf._t(T)
        S, o, row = T // t, self.ops[t], self.row
        rl: list[tuple] = [(o.nh, tok("PX", j, o.nh, i=0), self._norm(1, 2), tok("PEH", j, o.nh, i=2))
                           for j in range(S)]
        for g in o.eh.gemms:  # (part 1's rows one later: row q the projection of h_{q - 1})
            base = (self.R0 + 1) * row if g.part else 0
            rl += [(g.op, tok("PEH", j, g.op, i=0, extra=2 * g.a_off), self._w(g), sl("DY", base + j * t * row, g.op, i=2))
                   for j in range(S)]
        rl += [(o.nx, tok("DZ", j, o.nx, i=0), sl("DY", j * t * row, o.nx, i=1), self._norm(3), tok("DX0", j, o.nx, i=3),
                tok("DPN", j, o.nx, i=4)) for j in range(S)]
        g_rb = self.rows()["DG"]
        rl += [(g.op, tok("DPN", j, g.op, i=0), self._w(g), tok("DG", j, g.op, i=2, row=g_rb))
               for g in o.attn.gemms for j in range(S)]
        prep = self.pf._prep(o.attn.layout, T)
        d, L = self.d, self.L
        kv0, kv = d.kv_off[L], {"heads": d.ash.kvh, "pitch": d.ash.head_bytes, "pad": self.pf.prep_pad}
        qn = f"PQN[{self.pf.qn_off[L]}:{self.pf.qn_off[L] + 4 * 2 * AP.HD}]"
        qs_g = COLS * 2 * prep.qc * AP.SLOT  # (bytes of a token group's Q slots)
        grp = t // 32 * AP.GROUP  # (a sub-chunk's cache groups)
        rl += [(prep, tok("DG", j, prep, i=0, row=g_rb), sl("PCS", j * t * 256, prep, i=1), qn,
                sl("QS", j * t // 8 * qs_g, prep, i=3), heads_ref("DKV", kv0 + j * grp, **kv)) for j in range(S)]
        return rl

    def seconds(self, Ss: float, *, weight_s: float, gemm_s: float, norm_s: float, prep_s: float, cfg_s: float) -> float:
        """Estimated time of a chunk's records (``QwenPrefill.layer_seconds``' constants; Ss sub-chunks)."""
        img = self.d.image
        wbytes = img.region(self.L, "eh").read_bytes + sum(r.read_bytes for r in self.qkv or [img.region(self.L, "attn_in")])
        heads = self.d.cfg.num_attention_heads
        return Ss * (weight_s * wbytes + 3 * gemm_s + 4 * norm_s * self.H + prep_s * heads) + 6 * cfg_s

    def _norm(self, k: int, n: int = 1) -> str:
        """Slots k .. k + n - 1 of PDN: [enorm | the model's output_norm | hnorm | attn_norm] (H bf16 each)."""
        return f"PDN[{2 * self.H * k}:{2 * self.H * (k + n)}]"

    def static(self, dev: OverlayDevice, ov: QwenOverlay) -> None:
        """PDN's weights and the drafter's q / k norms in PQN (``QwenPrefill._bind``)."""
        d, b = self.d, f"blk.{self.L}."
        w = [d.f32(b + "nextn.enorm.weight"), ov.f32("output_norm.weight"), d.f32(b + "nextn.hnorm.weight"),
             d.f32(b + "attn_norm.weight")]
        pdn = np.concatenate(w).astype(bfloat16).view(np.uint8)
        dev.view("PDN")[:pdn.size] = pdn
        dev.flush("PDN")
        o = self.pf.qn_off[self.L]
        qn = np.concatenate([d.f32(b + "attn_q_norm.weight"), d.f32(b + "attn_k_norm.weight")])
        dev.view("PQN")[o:o + qn.nbytes] = qn.view(np.uint8)
        dev.flush("PQN")

    def before(self, dev: OverlayDevice, p0: int, T: int) -> None:
        """The carry (row 0 of DY's second region) of a chunk at p0: the last chunk's, zeros at 0."""
        if p0 == 0:
            self.carry[:] = 0
        o = self.row * self.R0
        dev.view("DY")[o:o + self.carry.size] = self.carry
        dev.flush("DY", o, self.carry.size)

    def carry_of(self, h: np.ndarray) -> None:
        """The carry of a chunk after decode steps (not after a chunk): eh_proj's hnorm half of hnorm(h), h (hidden,) the
        model's output-normed hidden state of the position before the chunk."""
        if self._w_h is None:
            g = self.d.gguf
            w = g.tensor(f"blk.{self.L}.nextn.eh_proj.weight").dequantize().reshape(self.H, 2 * self.H)
            self._w_h = np.ascontiguousarray(w[:, self.H:])
        x = np.asarray(h, np.float32)
        x = x / np.sqrt((x * x).mean(dtype=np.float32) + np.float32(self.eps)) * self.d.f32(
            f"blk.{self.L}.nextn.hnorm.weight")
        c = np.zeros((COLS, self.d_pitch), bfloat16)  # (the column slices at eh's pitch)
        c[:, :self.H // COLS] = (self._w_h @ x).astype(bfloat16).reshape(COLS, -1)
        self.carry[:] = c.view(np.uint8).reshape(-1)

    def after(self, dev: OverlayDevice, p0: int, n: int, T: int) -> None:
        """The next chunk's carry: this one's projection of its last valid row's h; the drafter's cache records of the
        chunk's last record are its (the next step's ring from its V panels: ``attn_steps.AttentionSteps``'s ``_rings_from_prefill``)."""
        o = self.row * (self.R0 + n)
        dev.fetch("DY", o, self.carry.size)
        self.carry[:] = dev.view("DY")[o:o + self.carry.size]
        self.d.vring.from_prefill.add(self.L)

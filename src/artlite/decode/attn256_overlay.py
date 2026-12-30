"""The host side the decode overlays of the head_dim-256 gated attention share (``Attn256Overlay``: qwen35's and
Spark-X's), over ``model.ModelOverlay``: the generic phases (a K group's A fills, its inputs, its outputs), a
column-major image's weight runs, the LM head's phase, the attention layers' objects and rings in the buffers' layout,
the sub-steps and passes of one and of several sequences (``attn256_steps``), the second transaction buffer's copies and a
sequence's cache rows and residual.

A model's overlay supplies, besides ``ModelOverlay``'s: ``NORMS`` (a normed phase -> its norm's name in ``norm_off``),
``ash`` (the attention cores' shape), ``attn_steps`` (``attn256_steps.AttentionSteps``), its phases (``_phases``,
``_input``) and the layout (``_plan``: ``norm_off``, ``n_norm``, then per attention layer ``_take_attention``, ``fobj``
by ``_fatt_words`` and the rings by ``_take_rings``).
"""

import dataclasses
from typing import Any, ClassVar

import numpy as np
from ml_dtypes import bfloat16

from ..operators.design import COLS
from ..overlay import Sequence, Transaction
from . import attn256 as attn
from . import phases as mp
from . import qsa_gather
from .attn256_steps import AttentionSteps, AttnStep, pass_subs
from .model import CacheRows, ModelOverlay, StepKey
from .protocol import F_NORM, NX_PER_NORM, OBJ_K, XB
from .step import Part


class Attn256Overlay(ModelOverlay):
    """The decode overlay of a model of head_dim-256 gated attention (module docstring)."""

    NORMS: ClassVar[dict[str, str]]
    qsa: Any = None  # (QSA's transfers: ``qsa.QsaTransfers``)
    ash: attn.AttnShape | None  # (None: an overlay without attention layers)
    attn_steps: AttentionSteps
    norm_off: dict[Any, int]  # (byte offsets in NORM, keyed as each model and drafter names its norms)
    n_norm: int  # (norm-weight A objects of a phase)
    # per attention layer: its F_ATT and q objects in ACT, the second transaction buffer's F_ATT objects, the raw K / V
    # objects, the caches and the rings in KV; the F_ATT objects' first words [buffer][layer][column][sub-step]
    fatt: dict[int, int]
    fatt2: dict[int, int]
    rawkv: dict[int, int]
    kv_off: dict[int, int]
    ring_off: dict[int, int]
    fobj: np.ndarray

    def _phases(self) -> list[tuple[int, str]]:
        """The step's phases in order, a column-major step's weights among them (``_runs``)."""
        raise NotImplementedError

    def layer_kind(self, L: int) -> str:
        """(a windowed spec) An attention layer's kind: "full" or "swa"."""
        raise NotImplementedError

    def ring_groups(self, L: int) -> int:
        """(a windowed spec) The groups of an attention layer's caches' ring (0: linear)."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _take_attention(self, L: int, *, second: bool) -> None:
        """Attention layer L's objects in ACT ([column][F_ATT per sub-step], then [column][q objects SLOTS]; ``second``:
        the second transaction buffer's F_ATT objects; the raw K / V objects) and its caches in KV."""
        take, ash = self.take, self.ash
        self.fatt[L] = take("ACT", COLS * (ash.u + self.SLOTS) * XB)
        if second:
            self.fatt2[L] = take("ACT", COLS * ash.u * XB)
        self.rawkv[L] = take("ACT", self.SLOTS * XB)
        self.kv_off[L] = take("KV", ash.kvh * self.attn_steps.head_bytes(L))

    def _take_rings(self, n: int) -> None:
        """The rings in KV (``rings``): per attention layer and KV head n slots (``ring``)."""
        r0 = self._layout["KV"]
        for L in self.kv_off:
            self.ring_off[L] = self.take("KV", self.ash.kvh * n * self.T)
        self.rings = (r0, self._layout["KV"] - r0)

    def _fatt_words(self, buffers: int) -> np.ndarray:
        """``fobj`` of ``buffers`` transaction buffers."""
        return np.array([[[[self.fatt_object(L, c, u, b) // 4 for u in range(self.ash.u)] for c in range(COLS)]
                          for L in self.fatt] for b in range(buffers)], np.int64)

    def ring(self, L: int, h: int) -> int:
        """Byte offset in KV of KV head h's ring of attention layer L: ``vring.n`` slots of T bytes, slot r % n the V
        values of record r ([d-block][position 8][8] bf16: ``decode.vring``)."""
        return self.ring_off[L] + self.vring.n * h * self.T

    def fatt_object(self, L: int, c: int, u: int, b: int) -> int:
        """ACT offset of column c's F_ATT object of sub-step u of layer L (b: of the second transaction buffer)."""
        return (self.fatt2 if b else self.fatt)[L] + (c * self.ash.u + u) * XB

    def q_object(self, L: int, c: int, s: int) -> int:
        """ACT offset of column c's q object of slot s of layer L."""
        return self.fatt[L] + (COLS * self.ash.u + c * self.SLOTS + s) * XB

    # ------------------------------------------------------------------
    # The phases
    # ------------------------------------------------------------------

    def phase_weights(self, seq: Sequence, phase: tuple[int, str], gi: int) -> None:
        """The A fills of a phase's K group gi: its norm-weight objects (the first group of a normed phase), its tiles
        (a column-major image: none, ``_runs``)."""
        if self.image.column_major:
            return
        dev, (L, name) = self.dev, phase
        region = self.image.region(L, name)
        flags = self._flags(L, name)
        gr = mp.groups(region, flags, 1, slots=self.SLOTS)[gi]
        norm = self.norm_off[(-1, "output_norm") if L < 0 else (L, self.NORMS[name])] if flags & F_NORM else None
        for c in range(COLS):
            if self.SLOTS == 16:  # (every K group normed, its row windows' tasks: ``ModelOverlay._group_fills``)
                self._group_fills(seq, c, region, gr, norm=norm)
                continue
            if gi == 0 and norm is not None:  # (object n: T bytes from weight 4096 n on)
                seq.fill("A", c, dev.address("NORM", norm), self.n_norm * self.T,
                         (self.T // 16, 4, self.T // 16, NX_PER_NORM * OBJ_K // 2))
            for o, n, dims, rep, it in mp.a_reads(region, c, gr):
                seq.fill("A", c, dev.address("W", o), n, dims, rep, it)

    def gemv_phase(self, seq: Sequence, phase: tuple[int, str], S: int, to: tuple[int, str] | str | None) -> None:
        """A phase of the step: per K group its weights and inputs (after the drains so far: its producers'); its
        outputs (the last group's) -> ``to``."""
        name = phase[1]
        h8, ffn = self.H // COLS, self.cfg.intermediate_size // COLS
        for gi, rg in enumerate(self.inp[phase]):
            self.phase_weights(seq, phase, gi)
            if gi == 0:
                seq.sync()
            self.input_fills(seq, rg, S, phase)
        if to is None:
            return
        for c in range(COLS):
            if name == "gate_up":
                self.values_to(seq, c, to, e0=ffn * c, n=ffn, S=S)
            elif name == "lm":
                self._logits_out(seq, c, S)
            else:  # the residual
                self.values_to(seq, c, to, e0=h8 * c, n=h8, S=S, whole=self.SLOTS == 8)

    def _runs(self, lm: bool, iq: bool = False) -> list[tuple[tuple[int, str], ...]]:
        """A column-major step's weight runs: its phases up to the first attention's attn_in, then from each
        attention's attn_out up to the next one's attn_in (or the end); an MoE layer's run ends with its sdown (the
        array pushes its experts' slabs next). ``iq``: QSA's attn_iq after each attn_in (a step that selects)."""
        out: list[list[tuple[int, str]]] = [[]]
        for phase in self._phases():
            if phase[0] < 0 and not lm:  # (the LM head's phases: an HC head's mixer too)
                break
            if phase[1] == "attn_out":
                out.append([])
            out[-1].append(phase)
            if phase[1] == "attn_in" and iq:
                out[-1].append((phase[0], "attn_iq"))
            if phase[1] == "sdown":
                out.append([])
        return [tuple(r) for r in out if r]

    def _lm_out(self, seq: Sequence, S: int) -> None:
        """The LM head's phase, its logits into LOGITS."""
        self.gemv_phase(seq, (-1, "lm"), S, "LOGITS")

    def _lm_phase(self, seq: Sequence) -> None:
        if self.image.column_major:
            self.weight_run(seq, [(-1, "lm")])
        self._lm_out(seq, 1)

    # ------------------------------------------------------------------
    # The sub-steps and the transaction
    # ------------------------------------------------------------------

    def subs(self, p: int, S: int) -> tuple[tuple[int, int, int], ...]:
        """The attention's sub-steps of a step at p .. p + S - 1 (``attn.AttnShape.substeps``), a round each: (first
        slot, slots, how the chains divide the cache: by its group and slots alone, ``attn.AttnShape.split_of``)."""
        if self.ash is None:
            return ()
        if self.ash.one:
            return ((0, S, False),)
        q = attn.SPLIT_QSA if self.qsa and self.qsa.selects(p, S) else 0  # (QSA's selection, ``decode.qsa``)
        return tuple((a, n, split | q) for a, n in self.ash.substeps(p, S)
                     for split in self.ash.split_of((p + a) // attn.POS_PER_GROUP, n))

    def _join(self, parts: tuple[Part, ...]) -> tuple[tuple[int, int, int], ...]:
        """(a pass of each attention per part: one transaction for every way to deal the step's slots,
        ``attn256_steps.pass_subs``; a step of one part: that sequence's)"""
        return self.subs(parts[0].position, parts[0].n) if len(parts) == 1 else pass_subs(len(parts))

    def _joint_subs(self, S: int) -> set[tuple]:
        """(a pattern per number of sequences in the step)"""
        return {pass_subs(k) for k in range(2, min(S, self.sequences) + 1)}

    def _transaction(self, key: StepKey) -> AttnStep:
        """(the second buffer's: a copy of the first's whose F_ATT fills read that buffer's objects and whose drains of
        their first words (QSA's gather) write them, 1 ms instead of a build's 10 and more)"""
        if not key.b or key in self._steps:
            return super()._transaction(key)
        st = self._transaction(key._replace(b=0))
        words = np.array(st.tr.words)
        for bds, n in ((st.fatt, XB), (st.fatt_hdr, 4 * qsa_gather.HDR_WORDS)):
            if bds:
                at = np.array([f[0] for f in bds])
                objs = np.array([self.fatt_object(L, c, u, 1) for _, L, c, u in bds])
                self.bd_words(words, at, self.dev.address("ACT") + objs, np.full(len(at), n, np.int64))
        self._steps[key] = dataclasses.replace(st, tr=Transaction(self.dev, words), b=1)
        return self._steps[key]

    def _ran(self, p: int, S: int, seq: int | None = None) -> None:
        vring = self.vring if seq is None else self.vrings[seq]
        for L in self.fatt:
            vring.ran(L, p, S)

    # ------------------------------------------------------------------
    # A sequence's state
    # ------------------------------------------------------------------

    def cache_rows(self) -> list[CacheRows]:
        """(the linear caches, per attention layer and KV head: groups of 32 positions, 2 objects each; the rings:
        ``snapshot``)"""
        rows = [self.kv_off[L] + h * self.ash.head_bytes for L in self.kv_off if not self.attn_steps.ring_groups(L)
                for h in range(self.ash.kvh)]
        return [CacheRows(np.array(rows, np.int64), attn.OBJS * self.T, attn.POS_PER_GROUP)] if rows else []

    def hidden(self, L: int = -1, slot: int = 0) -> np.ndarray:
        """The residual stream that layer L (-1: the LM head) read in the last step, of a slot (bf16 values, fp32)."""
        v = self.phase_rows(self._tap(L), self.sp(self.last_s, self._input(L)), [slot])[0, :self.H]
        return np.ascontiguousarray(v).view(bfloat16).astype(np.float32)

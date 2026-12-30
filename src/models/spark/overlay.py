"""A Spark-X model on the decode overlay of 8 slots (``spark/decode.py``): buffers, the transaction of a step of S <= 8
token slots, the step.

``SparkOverlay`` (over ``decode.attn256_overlay``, shared with qwen35's) lays out the weight image
(``image.SparkImage``, packed at ``load``), the norm weights (NORM: contiguous bf16; a region-major image's phases read them as overlapping A objects, a column-major one's phases read them
from separate data regions), every phase's input (ACT: per K group [metadata object | x slot-interleaved],
``decode.protocol``; a producer drains its outputs straight into its consumer's x), the residual-slice objects
(F_LOADR), the attention layers' objects (per column its F_ATT object, then per column its q objects; the raw K / V
objects) and KV caches (KV, ``decode.kv``'s d-block-major layout in groups of 32 positions: a full layer's per KV head
linear up to ``max_positions``, a sliding-window layer's a ring of ``ring_groups`` groups, group g at slot g % NR, which
holds its window and a prefill chunk; then per layer and KV head a ring of the open V records' values,
``decode.vring``), and the logits ([slot][vocab] bf16).

A step is one dispatch of the transaction of its slot count (built at its first use), patched per step with its
position (``decode.attn256_steps``: the F_ATT objects' words, a sliding-window layer's window and masks, the angles of
each kind; the cache and ring reads, a ring's window in two fills; the record drains). While a step runs the host patches
the next one (S slots at the next position) into a second transaction buffer that reads separate F_ATT objects
(``ModelOverlay.AHEAD``: 0.7 / 1.0 ms of the 1.7B's / 4B's step at 1K that the NPU otherwise waits for; ``fatt2``, the
second buffer's transactions copies of the first's, made at their first use: ``_transaction``). Per step the columns
load the slots' residual slices (F_LOADR), then per layer

- attn_in (normed: ``attn_norm``; q and the heads' gate logits to the q objects, the column's parts of K / V to the raw
  objects) | the attention (one pass: the cache through A, a KV head's chain of columns; o into attn_out's x, the
  records into the cache) | attn_out (into the residual);
- gate_up (normed: ``ffn_norm``; gelu(gate) up) | down (into the residual);

and the LM head (normed: ``output_norm``) -> LOGITS. A column-major image (the 4B) streams a column's weights between two
attentions as one run (``ModelOverlay.weight_run``), a region-major one (the 1.7B) per phase and K group.

Several sequences (``sequences``: each one's caches and rings in a separate KV buffer, ``ModelOverlay.select``): a
step's slots may be several sequences' (``decode.step.Part``): each attention then runs a pass per sequence over that
sequence's cache, its rows drained into the sequence's slots of attn_out's staged x (``decode.attn256_steps``' "Several
sequences"), and every slot's logits are those of a step of one of its sequence, bit for bit.
"""

from collections.abc import Collection

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode import attn256 as attn
from artlite.decode import phases as mp
from artlite.decode.attn256 import F_ATT, KIND_FULL, KIND_SWA, M_KIND, M_WREC
from artlite.decode.attn256_overlay import Attn256Overlay
from artlite.decode.attn256_steps import AttentionSteps, AttnStep
from artlite.decode.model import Snapshot, paged_formats
from artlite.decode.protocol import (
    F_EMITR,
    F_GU,
    F_NORM,
    F_RESID,
    M_FLAGS,
    M_SP,
    META,
    NX_PER_NORM,
    OBJ_K,
    XB,
    interleave,
)
from artlite.decode.screen import Screened
from artlite.decode.step import Part
from artlite.gguf_model import GGUFFile
from artlite.model_config import SparkConfig
from artlite.operators.design import COLS
from artlite.operators.util import cos_sin_rows
from artlite.overlay import Sequence, Transaction, WeightBuffer

from .decode import SparkDecodeOperator, attn_spec
from .image import NORMS, SparkImage

FLAGS = {"attn_in": F_NORM, "attn_out": F_RESID | F_EMITR, "gate_up": F_NORM | F_GU, "down": F_RESID | F_EMITR,
         "lm": F_NORM}
CHUNK = 2048  # a prefill chunk's positions at most (a sliding-window layer's ring holds its window and a chunk)


def ring_groups(window: int) -> int:
    """The groups of a sliding-window layer's ring: its window and a prefill chunk, each from any position in its group,
    and the group after them."""
    return (window + CHUNK) // attn.POS_PER_GROUP + 2


class SparkOverlay(Attn256Overlay):
    """A Spark-X GGUF model on the decode overlay of 8 slots. ``layers``: the layers to run (default: all; tests run
    slices), ``vocab``: LM rows (default: the vocabulary), ``max_positions``: the full layers' caches' capacity,
    ``weights``: the image's buffer allocated ahead (its image's layers and vocabulary), ``formats``, ``gate_up``: tile
    formats and gate / up blocks' rows per tile the design runs besides the image's (a drafter's:
    ``dspark.DSparkOverlay.needs``), ``head``: the LM rows with a drafter's head (``SparkImage``), ``image``: an image
    laid out already (``ModelOverlay``'s), ``sequences``: the sequences whose caches the device holds
    (``ModelOverlay.select``)."""

    CONFIG, IMAGE = SparkConfig, SparkImage
    NORMS, NORMED = NORMS, frozenset(NORMS)
    AHEAD, AHEAD_PREPARED = True, False
    SEQ = ("KV",)

    def __init__(self, gguf: GGUFFile, *, layers: list[int] | None = None, vocab: int | None = None,
                 max_positions: int = 4096, weights: WeightBuffer | None = None, formats: tuple[str, ...] = (),
                 gate_up: Collection[tuple[int, int]] = (), head: bool = False,
                 image: SparkImage | None = None, sequences: int = 1):
        if image is None and weights is None:
            image = SparkImage(gguf, layers=layers, vocab=vocab, head=head)
        super().__init__(gguf, layers=layers, vocab=vocab, weights=weights, image=image, sequences=sequences)
        cfg, img = self.cfg, self.image
        if sequences > 8:
            raise ValueError(f"{sequences} sequences: a step has 8 slots, a sequence each at most")
        fmts = img.formats() | set(formats)
        gate_up = tuple(sorted({*img.gate_up_tiles(), *gate_up}))
        self.ash = attn.AttnShape(cfg, max_positions, a_bytes=img.tile_bytes, slots=8, spec=attn_spec(cfg),
                                  passes=sequences)
        self.max_positions = self.ash.max_positions
        self.nr = ring_groups(cfg.sliding_window)
        self.period = 1  # (one pass: a step's transaction is the same at every position)
        # (gate / up tiles of other than 16 rows: every one of four formats a page, ``paged_formats``' wide; bartowski's 4B
        # Q4_K_M, whose Q5_K page overflows the slot beside a resident Q4_K by 1.2 KB)
        self.op = SparkDecodeOperator(hidden=self.H, rows={f: img.R[f] for f in sorted(fmts)}, attn=self.ash,
                                      eps=cfg.rms_norm_eps, paged=paged_formats(gguf, fmts, wide=gate_up != ((16, 0),)),
                                      gate_up=gate_up, tails=any(r.half for r in img.regions),
                                      tail_pairs=any(b.pt for r in img.regions for b in r.blocks))
        self.attn_steps = AttentionSteps(self)
        self._plan()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def layer_kind(self, L: int) -> str:
        """A layer's kind ("full", "swa")."""
        return self.cfg.kinds[L]

    def ring_groups(self, L: int) -> int:
        """The groups of layer L's caches' ring (a full layer's linear caches: 0)."""
        return self.nr if self.cfg.kinds[L] == "swa" else 0

    def _flags(self, L: int, name: str) -> int:
        return FLAGS[name]

    def _groups(self, L: int, name: str, S: int) -> list[mp.Group]:
        out = super()._groups(L, name, S)
        for g in out:  # (the input's slots per k block, the host's per phase)
            g.meta[M_SP] = self.sp(S, (L, name))
        return out

    def sp(self, S: int, phase: tuple[int, str] | None = None) -> int:
        """(attn_out's input: the attention's rows of whole octets)"""
        return self.SLOTS if phase is not None and phase[1] == "attn_out" else super().sp(S, phase)

    def _phases(self) -> list[tuple[int, str]]:
        return [(L, n) for L in self.layers for n in ("attn_in", "attn_out", "gate_up", "down")] + [(-1, "lm")]

    def _input(self, L: int) -> tuple[int, str]:
        """The phase that reads layer L's input (L = -1: the LM head)."""
        return (-1, "lm") if L < 0 else (L, "attn_in")

    def _plan(self) -> None:
        """Byte offsets in ACT, NORM, KV."""
        self._layout = dict.fromkeys(("ACT", "NORM", "KV"), 0)
        take, ash, T = self.take, self.ash, self.T
        self.loadr = take("ACT", COLS * self.SLOTS * XB)  # [column][slot]
        for phase in self._phases():  # (several sequences: attn_out's x staged, the attention's passes write it)
            self._add_inputs(phase, staged=phase[1] == "attn_out" and ash.u > 1)
        self.norm_off: dict[str | tuple[int, str] | tuple[str, int], int] = {}
        self.n_norm = -(-self.H // (NX_PER_NORM * OBJ_K))  # norm-weight A objects of a phase
        nw = 2 * NX_PER_NORM * OBJ_K * (self.n_norm - 1) + T  # (the last object's extent)
        for L in self.layers:
            for name in ("attn_norm", "ffn_norm"):
                self.norm_off[(L, name)] = take("NORM", nw)
        self.norm_off[(-1, "output_norm")] = take("NORM", nw)
        self.fatt, self.fatt2, self.rawkv, self.kv_off, self.ring_off = {}, {}, {}, {}, {}
        for L in self.layers:
            self._take_attention(L, second=True)
        self.fobj = self._fatt_words(2)
        self._take_rings(2)
        take("KV", (CHUNK // attn.POS_PER_GROUP + 1) * attn.OBJS * T)  # (reads past the last cache's end)
        self._sizes()

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """The norm weights (NORM), the attention layers' F_ATT objects (their kind; a full layer's: no window)."""
        norm = self.dev.view("NORM")
        for key, off in self.norm_off.items():
            assert isinstance(key, tuple)
            L, name = key
            assert isinstance(L, int)  # (the model's keys: a drafter's others have its own ``_load``)
            w = self.f32("output_norm.weight" if L < 0 else f"blk.{L}.{name}.weight").astype(bfloat16)
            norm[off:off + 2 * self.H] = w.view(np.uint8)
        self.dev.flush("NORM")
        act = self.dev.view("ACT")
        for L in self.fatt:
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_KIND], m[M_WREC] = F_ATT, KIND_SWA if self.cfg.kinds[L] == "swa" else KIND_FULL, -1
            for b in range(2):
                for c in range(COLS):
                    for u in range(self.ash.u):
                        o = self.fatt_object(L, c, u, b)
                        act[o:o + 4 * META] = m.view(np.uint8)

    # ------------------------------------------------------------------
    # The transaction of a step
    # ------------------------------------------------------------------

    def _build(self, S: int, lm: bool, subs: tuple[tuple[int, int, int], ...], b: int) -> AttnStep:
        """The transaction of a step of S slots (``lm``: with the LM head; ``subs``: the attention's one pass)."""
        dev = self.dev
        seq = Sequence(self.op, inputs=("X",))
        st = AttnStep(S, subs)
        for c in range(COLS):
            seq.fill("X", c, dev.address("ACT", self.loadr + c * self.SLOTS * XB), S * XB)
        runs = self._runs(lm) if self.image.column_major else []
        if runs:
            self.weight_run(seq, runs[0])
        for i, L in enumerate(self.layers):
            run = next((r for r in runs if r[0] == (L, "attn_out")), None)
            self.attn_steps.build(seq, st, L, S, run)
            self.gemv_phase(seq, (L, "attn_out"), S, (L, "gate_up"))
            nxt = self._input(self.layers[i + 1]) if i + 1 < len(self.layers) else (-1, "lm")
            self.gemv_phase(seq, (L, "gate_up"), S, (L, "down"))
            self.gemv_phase(seq, (L, "down"), S, nxt)
        if lm:
            self.gemv_phase(seq, (-1, "lm"), S, "LOGITS")
        seq.sync(fills=True)
        st.tr = Transaction(dev, seq.words())
        st.patch = self.attn_steps.patch_tables(st)
        return st

    def _set_position(self, st: AttnStep, p: int, ahead: bool = False) -> bool:
        """The attention's F_ATT objects and cache, ring and record transfers of a step at p (``AttentionSteps``), with
        its slots' angles: a full layer's 32 pairs fp32 [cos | sin], a sliding-window layer's 128 bf16. ``ahead``: not
        when a prefill's caches still owe the rings their rows (KV, which the running step reads)."""
        if ahead and self.vring.from_prefill & set(self.fatt):
            return False
        self.attn_steps.set_position(st, p, self._cs(np.arange(p, p + st.S)))
        return True

    def _cs(self, pos: np.ndarray) -> dict[str, np.ndarray]:
        """The F_ATT objects' payloads of slots at positions ``pos``, per layer kind (``_set_position``)."""
        cfg = self.cfg
        return {"full": cos_sin_rows(cfg.rope_theta(pos, "full")).view(np.uint8),
                "swa": cos_sin_rows(cfg.rope_theta(pos, "swa")).astype(bfloat16).view(np.uint8)}

    def _set_parts(self, st: AttnStep, parts: tuple[Part, ...], ahead: bool = False) -> bool:
        """``_set_position`` of a step of several sequences' slots: a pass per part, by its sequence and position
        (``AttentionSteps.set_parts``)."""
        if ahead and any(self.vrings[q.seq].from_prefill & set(self.fatt) for q in parts):
            return False
        pos = np.concatenate([np.arange(q.position, q.position + q.n) for q in parts])
        self.attn_steps.set_parts(st, parts, self._cs(pos))
        return True

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def step(self, x: np.ndarray, position: int | tuple[Part, ...], *,
             logits: bool = True) -> np.ndarray | Screened | None:
        """One step of S = len(x) <= 8 token slots: x (S, hidden) the first layer's inputs (embeddings) at positions
        position .. position + S - 1 of the selected sequence (the positions before are in the caches), or of several
        sequences' slots: ``position`` their parts (``decode.step.Part``: x's rows in the parts' order, each
        sequence's rows at that sequence's next positions). Returns the slots' logits (S, vocab) bf16 (a view of the
        NPU's buffer, valid until the next step), or without ``logits`` None."""
        x = np.asarray(x, np.float32).reshape(-1, self.H)
        S = x.shape[0]
        assert 1 <= S <= self.SLOTS
        if self._metas_s != (S, self.start):
            self._metas(S)
        self._write_loadr(x)
        first = self._input(self.layers[0])
        self._write_input(self.inp[first][0], interleave(x, self.sp(S, first)).view(np.uint8).reshape(-1))
        return self._run(S, position, logits)

    # ------------------------------------------------------------------
    # A sequence's state
    # ------------------------------------------------------------------

    @property
    def window(self) -> int:
        """The sliding-window layers' window (positions before a row)."""
        return self.cfg.sliding_window

    def _window_groups(self, position: int) -> range:
        """The groups of the sliding-window layers' window before ``position`` and of the open records at it."""
        return range(max(position - self.window, 0) // attn.POS_PER_GROUP, position // attn.POS_PER_GROUP + 1)

    def snapshot(self, position: int) -> Snapshot:
        """(and the sliding-window layers' rings' groups of the window before ``position``: [layer][KV head][group]
        [2 T] from ``_window_groups``' first)"""
        out = super().snapshot(position)
        swa = [L for L in self.kv_off if self.ring_groups(L)]
        gs = self._window_groups(position)
        gb, kv = attn.OBJS * self.T, self.dev.view("KV")
        a = np.empty((len(swa), self.ash.kvh, len(gs), gb), np.uint8)
        for i, L in enumerate(swa):
            for h in range(self.ash.kvh):
                base = self.kv_off[L] + h * self.attn_steps.head_bytes(L)
                for j, g in enumerate(gs):
                    o = base + (g % self.nr) * gb
                    self.dev.fetch("KV", o, gb)
                    a[i, h, j] = kv[o:o + gb]
        out.extra["window"] = (gs.start, a)
        return out

    def restore(self, snapshot: Snapshot) -> None:
        super().restore(snapshot)
        g0, a = snapshot.extra["window"]
        swa = [L for L in self.kv_off if self.ring_groups(L)]
        gb, kv = attn.OBJS * self.T, self.dev.view("KV")
        for i, L in enumerate(swa):
            for h in range(self.ash.kvh):
                base = self.kv_off[L] + h * self.attn_steps.head_bytes(L)
                for j in range(a.shape[2]):
                    o = base + ((g0 + j) % self.nr) * gb
                    kv[o:o + gb] = a[i, h, j]
                    self.dev.flush("KV", o, gb)


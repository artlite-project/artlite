"""The DFlash2 block drafter of a model (GGUF architecture ``dflash``, llama.cpp's ``src/models/dflash.cpp`` and
``common/speculative.cpp``'s draft-dflash; Qwen3.8 27B's, Flint's) on a dedicated decode overlay (``decode.dflash.core``): one
dispatch per round, in its own hardware context, the model's verify between two of them (the model's overlay: ``DFlashTarget``).
A dispatch after another hardware context costs ~1.9 ms, a verify too: ~3.7 ms a round, against 10 ms of each of Qwen3.8 27B's
MTP drafts.

A dispatch holds up to two parts:

- the injection of the verify's kept rows. The drafter's cache takes the rows of the model's sequence: fc over the rows' taps (the
  model's residual before layers ``DFlashConfig.taps``, which are the x of those layers' first phases: its ACT holds them after
  its step, read in place, 5 K groups into the main cores' residual), bf16 g, normed by enc.output_norm; per layer K (RMS-normed,
  rotated) and V of g, into the open object (``decode.dflash.core``), a closed record into the ring.
- the block at position p: the anchor token and 7 mask tokens, non-causal. Per layer, the conv core holding the residual:

  ain (x normed: the conv projection's rows dyn) | conv-in -> aqkv (q, K, V) | the attention over the window and the block | aout
  (o) | conv-out, into the residual | fin (x normed: the FFN's conv projection) | conv-in -> gu (gate / up) | down | conv-out

  then, normed by output_norm, gate (``selector_hidden``, the selector's 256 dims) and lm: the head, the first rows of the model's
  LM head per column in the model's weight buffer (``DFlashTarget.drafter_view``: the fixed tokens and the table of the
  sequence's own, ``decode.head.HeadTable``).

The selector runs on the host (``Selector``): per position the top 16 logits, their rows of the file's ``selector_successor`` /
``selector_predecessor`` (dequantized on demand from the mapped file, read ahead after the load), a greedy walk; in a generation's
rounds also a sibling branch where the first draft is uncertain: two tokens from the first position's second candidate on, which the
round's step runs in its last two slots, branching off the round's token (the model's rounds: ``models.dflash``).

The main cores' residual is a scratch here: aout's, down's and fc's K groups sum into it (zero-loaded objects first) and go out
as whole x; the phases need no dedicated kernel.

A sequence's state (``snapshot``, ``restore``) holds the ring itself, and the KV records of the prompt cache none of the drafter's: the
ring keeps a window and a chunk's padding, so a position a few hundred back is already losing its window, while a restore in place, the
prompt cache's usual one, goes back over a whole answer.
"""

import dataclasses
from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

import numpy as np
from ml_dtypes import bfloat16

from artlite.decode import phases as mp
from artlite.decode.attn256 import F_ATT
from artlite.decode.design import WIN_FLOATS
from artlite.decode.head import HeadTable
from artlite.decode.image import Region
from artlite.decode.model import InputRegion, ModelOverlay, host_bytes, paged_formats
from artlite.decode.protocol import (
    BC_COL,
    BC_ID,
    C_LEN,
    DIMS_OBJ,
    F_EMITR,
    F_GU,
    F_NORM,
    F_RESID,
    M_FLAGS,
    M_NASKIP,
    M_NREL,
    M_NS,
    M_SKIP,
    M_SP,
    M_WIN,
    META,
    NX_PER_NORM,
    OBJ_K,
    STAGED_X,
    XB,
    XPAY,
    input_fill,
    region_bytes,
    staged_cell,
    staged_fill,
    staged_region_bytes,
)
from artlite.gguf_model import GGUFFile, tensor_f32
from artlite.model_config import DFlashConfig, DSpineConfig
from artlite.operators.design import COLS
from artlite.overlay import OverlayDevice, Sequence, Transaction

from .core import (
    CV_IN,
    CV_LOAD,
    CV_OUT,
    F_CV,
    F_SQ,
    HD,
    M_ANOBJ,
    M_CVC,
    M_CVNE,
    M_CVOP,
    M_G0,
    M_INJ,
    M_KEEP,
    M_POS,
    MAX_CHUNK,
    MAX_PADDING,
    ND,
    NE_BLOCK,
    NE_INJ,
    OPEN_BYTES,
    PAIR,
    POS_PER_GROUP,
    QC,
    REC_K,
    RS_ADD,
    RS_LOAD,
    RS_MSG,
    DFlashOperator,
    DFlashShape,
)
from .host import Lattice, Selector, angles
from .image import DFlashImage, DSpineImage

FLAGS = {"fc": F_RESID | F_EMITR, "ikv": F_NORM, "ain": F_NORM, "aqkv": 0, "aout": F_RESID | F_EMITR, "fin": F_NORM, "gu": F_GU,
         "down": F_RESID | F_EMITR, "gate": F_NORM, "lm": F_NORM}
SCATTER = (18, ND, 36, 36 * ND)  # a record's drain into its pair (words): ND panels 144 B apart
SLOTS_OF = 8  # the model's steps' slots at most (the drafter's injections read their x in place: packed like its own x, or an
# unpacked target's all slots, ``step``)


class Run(NamedTuple):
    """A ring fill: its BD word index, the layer, the column and which of the block's two runs (2, 3: a block of 16's part
    b's, ``DSpine16Overlay._attend``)."""

    at: int
    layer: int
    column: int
    run: int


class Rec(NamedTuple):
    """An injection's record drain: its BD word index, the layer, the column and 0: K, 1: V (2, 3: a block of 16's write-back's;
    4, 5: an injection's part b's)."""

    at: int
    layer: int
    column: int
    kv: int


@dataclasses.dataclass(eq=False)
class Step:
    """A dispatch's transaction and its words that follow the positions: the ring's fills and an injection's record
    drains."""

    S: int
    block: int  # (the block's rows: 0 none, 8, or 16)
    tr: Transaction | None = None
    runs: list[Run] = dataclasses.field(default_factory=list)
    recs: list[Rec] = dataclasses.field(default_factory=list)
    patch: dict[str, np.ndarray] | None = None  # (``_tables``)


class DFlashTarget(Protocol):
    """What the drafter needs of its model's overlay: its config, file, device and image (``kc``, ``payload``: the K groups
    of the drafter's own image; ``T``: the objects' size, its head's tiles being the model's), its steps' slots (``SLOTS``,
    its inputs packed or not, ``_sp``: the drafter's injections read their x in place), the taps (``tap_x``: a layer's
    input x in its ACT) and
    the drafter's head: the first rows of each column of its LM region (``drafter_view``: a ``decode.head`` view, its fixed
    tokens and its table; None: no such rows); ``KV_PAD``: the positions past its last layer's caches that its prefill's
    slices reach (the drafter's rings have as many past them); ``sequences``: the sequences it holds (several: the
    drafter holds one's records at a time, ``snapshot`` / ``restore`` change it, and an injection takes its rows given:
    ``step``'s ``rows``)."""

    cfg: Any
    gguf: GGUFFile
    dev: OverlayDevice
    image: Any
    T: int
    SLOTS: int
    KV_PAD: int
    sequences: int

    def tap_x(self, L: int) -> int: ...

    def drafter_view(self) -> Any: ...


class DFlashOverlay(ModelOverlay):
    """The drafter ``gguf`` of the model on overlay ``target`` (``DFlashTarget``; ``max_chunk``, ``max_padding``: its
    prefill's chunks and their padding rows at most, ``DFlashShape``). ``load`` after the target's (its device, weight
    and activation buffers); ``step`` runs a dispatch."""

    CONFIG: Any = DFlashConfig
    IMAGE: Any = DFlashImage
    FLAGS = FLAGS
    TARGET_SLOTS = SLOTS_OF  # the model's steps' slots at most
    DESIGN_SLOTS = 8  # the design's
    # a block's rows, the anchor's and mask tokens' (DSpine's trained 16's first 8, or all 16 on a design of 16 slots:
    # ``DSpine16Overlay``)
    block = 8

    def __init__(self, target: DFlashTarget, gguf: GGUFFile, *, max_chunk: int = MAX_CHUNK, max_padding: int = MAX_PADDING):
        self.target = target
        self.cfg = cfg = self.CONFIG.from_gguf(gguf)
        tc = target.cfg
        if (cfg.hidden != tc.hidden_size or len(cfg.taps) * cfg.hidden != gguf.tensor("fc.weight").cols
                or max(cfg.taps) >= tc.num_hidden_layers):
            raise ValueError(f"{gguf.path}: the drafter of another model than {target.gguf.path}")
        view = target.drafter_view()
        if view is None or target.SLOTS > self.TARGET_SLOTS:
            raise ValueError(f"{gguf.path}: a block drafter goes with a model of steps of at most {self.TARGET_SLOTS} tokens and "
                             f"a drafter head, not {target.gguf.path}")
        self.shape = DFlashShape(cfg, a_bytes=target.T, max_chunk=max_chunk, max_padding=max_padding, slots=self.DESIGN_SLOTS)
        self.image = self.IMAGE(gguf, cfg, kc=target.image.kc, payload=target.image.payload, tile_bytes=target.T)
        self.table = HeadTable(view, tc.vocab_size, lambda: target.dev)
        self.head = view.region(-1, "lm")
        self.image.vocab = self.head.n_rt * self.head.blocks[0].R * COLS
        super().__init__(gguf, layers=list(range(cfg.layers)), vocab=None, weights=None, image=self.image)
        fmts = self.image.formats() | {self.head.blocks[0].fmt}
        kw = self._design_kw(fmts)
        self.op = DFlashOperator(hidden=cfg.hidden, rows={f: self.image.R[f] for f in sorted(fmts)}, shape=self.shape,
                                 tile_bytes=target.T, eps=cfg.rms_norm_eps, **kw)
        self.flags = self.FLAGS
        self.n_norm = -(-cfg.hidden // (NX_PER_NORM * OBJ_K))
        self.selector = self._selector(gguf)
        # (a target of several sequences: whose sequence's records it holds, a ``models.dflash.DFlashDrafting``)
        self.owner: Any = None
        self._cs: dict[int, np.ndarray] = {}  # (``_angles``)
        self._plan()

    def _selector(self, gguf: GGUFFile) -> Any:
        """The drafts' walk on the host (a block's logits and the model's other outputs: ``gates``)."""
        return Selector(gguf, self.cfg)

    def _design_kw(self, fmts: set[str]) -> dict[str, Any]:
        """The design's slots and paged formats (default: 8 slots, none)."""
        return {}

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def region(self, L: int, name: str) -> Region:
        if name == "ikv":
            return self.image.ikv[L]
        return self.head if name == "lm" else self.image.region(L, name)

    def _lm_region(self) -> Region:
        return self.head

    def _flags(self, L: int, name: str) -> int:
        return self.flags[name]

    def _groups(self, L: int, name: str, S: int) -> list[mp.Group]:
        out = mp.groups(self.region(L, name), self.flags[name], S, slots=self.SLOTS)
        for g in out:
            g.meta[M_SP] = self._sp(S)
        return out

    def _input(self, L: int) -> tuple[int, str]:
        raise NotImplementedError

    def _add_meta(self, phase: tuple[int, str]) -> None:
        """A phase that reads another's x: its K groups' metadata objects only."""
        r = self.region(*phase)
        self.inp[phase] = [InputRegion(self._take("ACT", XB), k0 * r.kc, mp.group_K(r, k0, g))
                           for k0, g in mp.group_chunks(r, self.SLOTS)]

    def _add_inputs(self, phase: tuple[int, str], *, post: bool = False, extra: int = 0, staged: bool = False) -> None:
        r = self.region(*phase)
        assert not post
        regs = []
        for k0, g in mp.group_chunks(r, self.SLOTS):
            K = mp.group_K(r, k0, g)
            n = staged_region_bytes(K, self.SLOTS) if staged else region_bytes(K, self.SLOTS)
            regs.append(InputRegion(self._take("ACT", n + extra), k0 * r.kc, K, staged=staged, x0=STAGED_X if staged else XB))
        self.inp[phase] = regs

    def _plan(self) -> None:
        """Byte offsets in ACT (the objects), NORM, KV (per layer and KV head the ring, then the open objects)."""
        cfg, T = self.cfg, self.T
        self._layout = dict.fromkeys(("ACT", "NORM", "KV", "GATE"), 0)
        take = self._take
        self.loadr = take("ACT", COLS * self.SLOTS * XB)
        self._add_meta((-2, "fc"))
        # (a target of several sequences: per tap the x of an injection's rows, an object before it: ``step``'s ``rows``)
        self.stage = [take("ACT", region_bytes(rg.K, self.SLOTS)) + XB for rg in self.inp[(-2, "fc")]] \
            if self.target.sequences > 1 else []
        self._add_inputs((0, "ikv"))
        for L in range(1, cfg.layers):
            self._add_meta((L, "ikv"))
        for L in range(cfg.layers):
            for name in ("ain", "aqkv", "aout", "fin", "gu", "down"):
                self._add_inputs((L, name))
        self._add_inputs((-1, "gate"))
        self._add_meta((-1, "lm"))
        nw = 2 * NX_PER_NORM * OBJ_K * (self.n_norm - 1) + T
        self.norm_off = {name: take("NORM", nw) for name in ("enc", "output")}
        for L in range(cfg.layers):
            self.norm_off[(L, "attn")] = take("NORM", nw)
            self.norm_off[(L, "ffn")] = take("NORM", nw)
        sh = self.shape
        self.cload = take("ACT", COLS * (XB + sh.nobj_r * XPAY))  # [column][F_CV object | res]
        # (per layer and branch, per column: conv-in's object, dyn's object; conv-out's object | y)
        self.cvin = take("ACT", cfg.layers * 2 * COLS * 2 * XB)
        self.cvy = take("ACT", cfg.layers * 2 * COLS * (XB + sh.y_objs * XPAY))
        self.fatt = take("ACT", 2 * 2 * XB)  # ([block | injection][F_ATT object | rope object])
        self.norms = take("ACT", cfg.layers * XB)  # (a layer's q_norm, k_norm)
        self.qobj = take("ACT", cfg.layers * COLS * self.SLOTS * XB)  # [layer][column][slot]: q, K, V
        self.kvobj = take("ACT", cfg.layers * COLS * self.SLOTS * XB)  # [layer][column][slot]: K, V of an injection
        self.ring_bytes = (self.shape.ring + 1 + self.shape.over) * T  # (+ 1: an empty run's object; a chunk's writes past the ring)
        self.ring_off = take("KV", cfg.layers * COLS * self.ring_bytes)
        self.open_off = take("KV", cfg.layers * COLS * T)
        self.sink = take("KV", 2 * PAIR)  # (the records no injection closes)
        take("KV", self.target.KV_PAD // POS_PER_GROUP * T)  # (the prefill's sub-chunk slices of the last layer's rings run past them:
        # ``prefill.dflash``'s DFlashPrepOperator, a sub-chunk's rings from its first object on)
        take("GATE", 2 * COLS * self.SLOTS * C_LEN)
        self._sizes()

    def _ring(self, L: int, c: int) -> int:
        """KV offset of layer L's KV head c's ring of A objects."""
        return self.ring_off + (L * COLS + c) * self.ring_bytes

    def _open(self, L: int, c: int) -> int:
        return self.open_off + (L * COLS + c) * self.T

    def _cvin(self, L: int, b: int, c: int) -> int:
        """ACT offset of the conv-in object (b: 0 attention, 1 FFN), dyn's object after it."""
        return self.cvin + ((L * 2 + b) * COLS + c) * 2 * XB

    def _cvy(self, L: int, b: int, c: int) -> int:
        """ACT offset of the conv-out object, its y's objects overlapping it."""
        return self.cvy + ((L * 2 + b) * COLS + c) * (XB + self.shape.y_objs * XPAY)

    def _q(self, L: int, c: int) -> int:
        return self.qobj + (L * COLS + c) * self.SLOTS * XB

    def _kv(self, L: int, c: int) -> int:
        return self.kvobj + (L * COLS + c) * self.SLOTS * XB

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load(self, *, threads: int = 0) -> None:
        """The design in its own hardware context on the target's device, the image packed, the target's buffers adopted, the static
        objects written; then the file's pages given back and the selector's tables read ahead."""
        img, dev0 = self.image, self.target.dev
        self.dev = dev = OverlayDevice(self.op, device=dev0.device)
        dev.alloc_all({"W": img.nbytes, **self.sizes})
        if img.pack(dev.view("W"), threads=threads):
            dev.flush("W")
        dev.adopt("MW", dev0.buffers["W"])
        dev.adopt("MACT", dev0.buffers["ACT"])
        self._load()
        dev.flush("ACT")
        if (store := self.op.page_store()) is not None:  # (paged formats: ``ModelOverlay.load``)
            dev.set_prologue(self.op.page_prologue(store))
        self.gguf.release()
        self.selector.resident()
        self.reset()

    def _f32(self, name: str) -> np.ndarray:
        return tensor_f32(self.gguf, name)

    def _base(self, name: str) -> np.ndarray:
        """A conv's base (2 side, 2 tap, hidden) bf16 bits."""
        x = self._f32(name).astype(bfloat16).view(np.uint16)
        return x.reshape(2, 2, self.cfg.hidden)

    def _load(self) -> None:
        cfg, sh = self.cfg, self.shape
        norm, act = self.dev.view("NORM"), self.dev.view("ACT")
        H8, NE, Y_OBJS, NOBJ_R = sh.h8, sh.ne, sh.y_objs, sh.nobj_r

        def bf(x: np.ndarray) -> np.ndarray:
            return x.astype(bfloat16).view(np.uint8)

        for key, name in (("enc", "enc.output_norm.weight"), ("output", "output_norm.weight")):
            norm[self.norm_off[key]:][:2 * self.H] = bf(self._f32(name))
        for L in range(cfg.layers):
            b = f"blk.{L}."
            for key, name in (("attn", "attn_norm"), ("ffn", "ffn_norm")):
                norm[self.norm_off[(L, key)]:][:2 * self.H] = bf(self._f32(b + name + ".weight"))
            q = self._f32(b + "attn_q_norm.weight") * np.float32(np.log2(np.e) / np.sqrt(HD))
            act[self.norms + L * XB + 4 * META:][:4 * 2 * HD] = np.concatenate([q, self._f32(b + "attn_k_norm.weight")]).view(np.uint8)
            for k, (w, base) in enumerate((("attn_norm", "attn_conv_base"), ("ffn_norm", "ffn_conv_base"))):
                wb = self._f32(b + w + ".weight").astype(bfloat16).view(np.uint16).reshape(COLS, H8)
                bs = self._base(b + base)
                for c in range(COLS):
                    o = self._cvin(L, k, c)
                    m = np.zeros(META, np.int32)
                    m[M_FLAGS], m[M_CVOP], m[M_SKIP], m[M_CVNE] = F_CV, CV_IN, 1, NE
                    act[o:o + 4 * META] = m.view(np.uint8)
                    p0 = np.concatenate([wb[c], bs[0, 0, H8 * c:H8 * (c + 1)], bs[0, 1, H8 * c:H8 * (c + 1)]])
                    act[o + 4 * META:][:p0.nbytes] = p0.view(np.uint8)
                    o = self._cvy(L, k, c)
                    m[M_CVOP], m[M_SKIP] = CV_OUT, Y_OBJS
                    act[o:o + 4 * META] = m.view(np.uint8)
                    p1 = np.concatenate([bs[1, 0, H8 * c:H8 * (c + 1)], bs[1, 1, H8 * c:H8 * (c + 1)]])
                    act[o + 4 * META:][:p1.nbytes] = p1.view(np.uint8)
        m = np.zeros(META, np.int32)
        m[M_FLAGS], m[M_CVOP], m[M_SKIP], m[M_CVNE] = F_CV, CV_LOAD, NOBJ_R, NE
        for c in range(COLS):
            act[self.cload + c * (XB + NOBJ_R * XPAY):][:4 * META] = m.view(np.uint8)
        for s in range(self.SLOTS):
            for c in range(COLS):
                act[self.loadr + (c * self.SLOTS + s) * XB:][:4 * META] = mp.loadr_meta(s).view(np.uint8)
        for (L, name), regs in self.inp.items():  # (a block's phases: S 8, static)
            if name not in ("fc", "ikv"):
                for rg, gr in zip(regs, self._groups(L, name, self.SLOTS), strict=True):
                    act[rg.off:rg.off + 4 * META] = gr.meta.view(np.uint8)

    def reset(self) -> None:
        """A new sequence: no cached positions."""
        self.dev.view("KV")[:] = 0
        self.dev.flush("KV")
        self._metas_s = (0, 0)
        self.next = 0  # (the next position to inject)

    # ------------------------------------------------------------------
    # The transaction
    # ------------------------------------------------------------------

    def _meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """(an injection's phases: its S)"""
        return [(rg.off, gr.meta.view(np.uint8)) for (L, name), regs in self.inp.items() if name in ("fc", "ikv")
                for rg, gr in zip(regs, self._groups(L, name, S), strict=True)]

    def _weights(self, seq: Sequence, phase: tuple[int, str], gi: int, norm: object = None) -> None:
        """The A fills of a phase's K group gi: its norm-weight objects (``norm``: NORM's key), its tiles."""
        dev, (L, name) = self.dev, phase
        region = self.region(L, name)
        gr = mp.groups(region, self.flags[name], 1, slots=self.SLOTS)[gi]
        buf = "MW" if name == "lm" else "W"
        nn = -(-region.K_in // (NX_PER_NORM * OBJ_K))  # (the input's norm-weight objects)
        for c in range(COLS):
            if gi == 0 and norm is not None:  # (object n: T bytes from weight 4096 n on)
                seq.fill("A", c, dev.address("NORM", self.norm_off[norm]), nn * self.T,
                         (self.T // 16, 4, self.T // 16, NX_PER_NORM * OBJ_K // 2))
            for o, n, dims, rep, it in mp.a_reads(region, c, gr):
                seq.fill("A", c, dev.address(buf, o), n, dims, rep, it)

    def _bc(self, seq: Sequence, meta: int, K: int, sp: int, x: int | None = None) -> None:
        """A phase's input on the broadcast stream: its [metadata object | x] at ACT offset ``meta``, or x elsewhere (ACT offset x)."""
        nbytes, dims = input_fill(K, sp, self.SLOTS)
        dev = self.dev
        if x is None:
            seq.fill("X", BC_COL, dev.address("ACT", meta), nbytes, dims, packet=BC_ID)
            return
        seq.fill("X", BC_COL, dev.address("ACT", meta), XB, packet=BC_ID)
        seq.fill("X", BC_COL, dev.address("ACT", x + XB - 4 * META), nbytes - XB, dims, packet=BC_ID)

    def _d_to(self, seq: Sequence, phase: tuple[int, str]) -> None:
        """The conv core's x -> a phase's x."""
        rg = self.inp[phase][0]
        for c in range(COLS):
            seq.drain("D", c, self.dev.address("ACT", rg.off + XB + 2 * self.SLOTS * self.shape.h8 * c),
                      2 * self.SLOTS * self.shape.h8)

    def _x_drains(self, seq: Sequence, c: int, phase: tuple[int, str], S: int) -> None:
        """Column c's residual out of the main core (F_EMITR) -> a phase's x."""
        h8 = self.shape.h8
        self._values_to(seq, c, phase, e0=h8 * c, n=h8, S=S, whole=True)

    def _inject(self, seq: Sequence, st: Step, staged: bool = False) -> None:
        """fc over the rows' taps, g normed, per layer K and V, the attention core's records. ``staged``: the taps' x
        from ``stage`` (``step``'s ``rows``), else the target's ACT in place (``_tap_fills``)."""
        dev, cfg, S = self.dev, self.cfg, st.S
        sp = self._sp(S)
        for c in range(COLS):  # (the main cores' residual zero; fc's K groups local: nothing drained yet)
            seq.fill("X", c, dev.address("ACT", self.loadr + c * self.SLOTS * XB), S * XB)
        phase = (-2, "fc")
        for gi, rg in enumerate(self.inp[phase]):
            self._weights(seq, phase, gi)
            nbytes, dims = input_fill(rg.K, sp, self.SLOTS)
            for c in range(COLS):
                seq.fill("X", c, dev.address("ACT", rg.off), XB)
                if staged:
                    seq.fill("X", c, dev.address("ACT", self.stage[gi] - 4 * META), nbytes - XB, dims)
                else:
                    self._tap_fills(seq, c, cfg.taps[gi], sp)
        for c in range(COLS):
            self._x_drains(seq, c, (0, "ikv"), S)
        g0 = self.inp[(0, "ikv")][0]
        for L in range(cfg.layers):
            self._weights(seq, (L, "ikv"), 0, "enc")
            seq.sync()
            rg = self.inp[(L, "ikv")][0]
            self._bc(seq, rg.off, rg.K, sp, None if L == 0 else g0.off)
            for c in range(COLS):  # [K | V] per slot
                seq.drain("C", c, dev.address("ACT", self._kv(L, c) + 4 * META), S * 2 * 2 * HD, (C_LEN // 2, S, XB // 4, C_LEN // 2))
            seq.sync()
            for c in range(COLS):
                seq.fill("A", c, dev.address("KV", self._open(L, c)), self.T)
            for c in range(COLS):
                seq.fill("X", c, dev.address("ACT", self.fatt + 2 * XB), 2 * XB)
                seq.fill("X", c, dev.address("ACT", self.norms + L * XB), XB)
                seq.fill("X", c, dev.address("ACT", self._kv(L, c)), S * XB)
            for c in range(COLS):
                seq.drain("C", c, dev.address("KV", self._open(L, c)), OPEN_BYTES)
                st.recs.append(Rec(seq.drain("C", c, dev.address("KV", self.sink), REC_K, SCATTER)[0], L, c, 0))
                st.recs.append(Rec(seq.drain("C", c, dev.address("KV", self.sink + PAIR), REC_K, SCATTER)[0], L, c, 1))

    def _tap_fills(self, seq: Sequence, c: int, L: int, sp: int) -> None:
        """The X objects after fc's metadata object of tap layer L's x, read in place (of sp slots a k block) as
        overlapping objects."""
        (x, K), = self.target.tap_regions(L)  # (a model's design of 8 slots: a K group)
        seq.fill("X", c, self.dev.address("MACT", x - 4 * META), -(-K * sp * 2 // XPAY) * XB, DIMS_OBJ)

    def _conv_in(self, seq: Sequence, L: int, b: int, to: tuple[int, str]) -> None:
        """After a phase's rows: the conv core's objects; its x -> ``to``."""
        seq.sync()
        for c in range(COLS):
            seq.fill("X", c, self.dev.address("ACT", self._cvin(L, b, c)), 2 * XB)
        self._d_to(seq, to)

    def _rows_to(self, seq: Sequence, phase: tuple[int, str], L: int, b: int) -> None:
        """A normed phase's rows (dyn) -> its conv object."""
        for c in range(COLS):
            dr = self.shape.dyn_rows
            seq.drain("C", c, self.dev.address("ACT", self._cvin(L, b, c) + XB + 4 * META), 2 * self.SLOTS * dr,
                      (C_LEN // 2, self.SLOTS, dr // 2, C_LEN // 2))

    def _phase_in(self, seq: Sequence, phase: tuple[int, str], norm: object = None) -> None:
        """A phase's weights, its inputs after the drains so far."""
        for gi, rg in enumerate(self.inp[phase]):
            self._weights(seq, phase, gi, norm)
            if gi == 0:
                seq.sync()
            self._bc(seq, rg.off, rg.K, 8)

    def _conv_out(self, seq: Sequence, L: int, b: int, to: tuple[int, str]) -> None:
        """An output phase's x (F_EMITR) in DDR: conv-out; x -> ``to``."""
        seq.sync()
        for c in range(COLS):
            seq.fill("X", c, self.dev.address("ACT", self._cvy(L, b, c)), (1 + self.shape.y_objs) * XB, DIMS_OBJ)
        self._d_to(seq, to)

    def _y_drains(self, seq: Sequence, L: int, b: int) -> None:
        for c in range(COLS):
            seq.drain("C", c, self.dev.address("ACT", self._cvy(L, b, c) + XB), 2 * self.SLOTS * self.shape.h8)

    def _block(self, seq: Sequence, st: Step) -> None:
        dev, cfg, S, nr = self.dev, self.cfg, self.SLOTS, self.shape.nobj_r
        for c in range(COLS):
            seq.fill("X", c, dev.address("ACT", self.cload + c * (XB + nr * XPAY)), (1 + nr) * XB, DIMS_OBJ)
        self._d_to(seq, (0, "ain"))
        for L in range(cfg.layers):
            self._phase_in(seq, (L, "ain"), (L, "attn"))
            self._rows_to(seq, (L, "ain"), L, 0)
            self._conv_in(seq, L, 0, (L, "aqkv"))
            self._phase_in(seq, (L, "aqkv"))
            for c in range(COLS):
                seq.drain("C", c, dev.address("ACT", self._q(L, c) + 4 * META), S * 2 * (QC + 2) * HD, (C_LEN // 2, S, XB // 4, C_LEN // 2))
            seq.sync()
            for c in range(COLS):
                seq.fill("A", c, dev.address("KV", self._open(L, c)), self.T)
                for run in range(2):
                    st.runs.append(Run(seq.fill("A", c, dev.address("KV", self._ring(L, c)), self.T), L, c, run))
            for c in range(COLS):
                seq.fill("X", c, dev.address("ACT", self.loadr + c * S * XB), S * XB)  # (aout's sum: zero first)
                seq.fill("X", c, dev.address("ACT", self.fatt), 2 * XB)
                seq.fill("X", c, dev.address("ACT", self.norms + L * XB), XB)
                seq.fill("X", c, dev.address("ACT", self._q(L, c)), S * XB)
            for c in range(COLS):  # o: the column's heads in aout's x (its K groups: Flint's two of 2048)
                self._values_to(seq, c, (L, "aout"), e0=QC * HD * c, n=QC * HD, S=S, whole=True)
            self._phase_in(seq, (L, "aout"))
            self._y_drains(seq, L, 0)
            self._conv_out(seq, L, 0, (L, "fin"))
            self._phase_in(seq, (L, "fin"), (L, "ffn"))
            self._rows_to(seq, (L, "fin"), L, 1)
            seq.sync()
            for c in range(COLS):  # (down's sum: zero first; the conv objects' drains cover these fills)
                seq.fill("X", c, dev.address("ACT", self.loadr + c * S * XB), S * XB)
            for c in range(COLS):
                seq.fill("X", c, dev.address("ACT", self._cvin(L, 1, c)), 2 * XB)
            self._d_to(seq, (L, "gu"))
            self._phase_in(seq, (L, "gu"))
            for c in range(COLS):
                self._values_to(seq, c, (L, "down"), e0=cfg.ffn // COLS * c, n=cfg.ffn // COLS, S=S)
            self._phase_in(seq, (L, "down"))
            self._y_drains(seq, L, 1)
            self._conv_out(seq, L, 1, (L + 1, "ain") if L + 1 < cfg.layers else (-1, "gate"))
        self._phase_in(seq, (-1, "gate"), "output")
        for c in range(COLS):  # (32 rows of each slot's C object)
            seq.drain("C", c, dev.address("GATE", c * S * 2 * C_LEN), S * 2 * C_LEN)
        seq.sync()
        self._weights(seq, (-1, "lm"), 0, "output")
        rg = self.inp[(-1, "gate")][0]
        self._bc(seq, self.inp[(-1, "lm")][0].off, self.H, 8, rg.off)
        for c in range(COLS):
            self._logits_out(seq, c, S)

    def _build(self, S: int, block: int, staged: bool = False) -> Step:
        """The transaction of a dispatch: an injection of a verify's S rows (0: none; ``staged``: from ``stage``), the
        block of ``block`` rows (0: none)."""
        seq = Sequence(self.op, inputs=("X",))
        st = Step(S, block)
        if S:
            self._inject(seq, st, staged)
        if block:
            self._block(seq, st)
        seq.sync(fills=True)
        st.tr = Transaction(self.dev, seq.words())
        st.patch = self._tables(st)
        return st

    def _tables(self, st: Step) -> dict[str, np.ndarray]:
        r = np.array(st.runs, np.int64).reshape(-1, 4)
        k = np.array(st.recs, np.int64).reshape(-1, 4)
        at = np.concatenate([r[:, 0], k[:, 0], r[:, 0] + 2, k[:, 0] + 2])
        return {"r": r, "k": k, "lines": np.unique(4 * at & ~63)}

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def _fatt(self, kind: int, p: int, S: int, *, keep: int = 0, nobj: int = 0, g0: int = 0, slot: int | None = None) -> None:
        """The F_ATT and rope objects of a dispatch's block (kind 0), injection (1) or block's write-back (2: ``core.M_INJ``),
        in F_ATT slot ``slot`` (default: kind's; a block of 16's part b: 3, an injection's: 4)."""
        act = self.dev.view("ACT")
        o = self.fatt + (kind if slot is None else slot) * 2 * XB
        m = act[o:o + 4 * META].view(np.int32)
        m[:] = 0
        m[M_FLAGS], m[M_NS], m[M_POS], m[M_INJ], m[M_KEEP], m[M_ANOBJ], m[M_G0] = F_ATT, S, p, kind, keep, nobj, g0
        m[M_SKIP], m[M_NASKIP], m[M_NREL] = 2 + S, 1 + nobj, NE_INJ if kind else NE_BLOCK
        cs = np.zeros((8, HD), np.float32)  # (the attention core's rows: 8)
        cs[:S] = self._angles(p, S)
        act[o + XB + 4 * META:][:cs.nbytes] = cs.view(np.uint8).reshape(-1)
        self.dev.flush("ACT", o, 2 * XB)

    def _block_fatts(self, p: int, nobj: int, n: int) -> None:
        """The F_ATT objects of a block of n rows at p (its ring's objects nobj)."""
        _, first = self._window(p)
        self._fatt(0, p, 8, nobj=nobj, g0=first)

    def _angles(self, p: int, S: int) -> np.ndarray:
        """[cos | sin] (S, HD) fp32 of positions p .. p + S - 1, from tables of 64 positions (``rope_theta``'s loop over a head's pairs
        costs ~0.1 ms a call: a round's two dispatches read two or three tables)."""
        out = []
        for c in range(p >> 6, ((p + S - 1) >> 6) + 1):
            if c not in self._cs:
                if len(self._cs) > 8:
                    self._cs.clear()
                self._cs[c] = angles(self.cfg, np.arange(64 * c, 64 * c + 64))
            out.append(self._cs[c])
        return np.concatenate(out)[p & 63:(p & 63) + S]

    def _window(self, p: int) -> tuple[list[tuple[int, int]], int]:
        """A block at p: the ring's two runs (first object's slot, objects; an empty run the pad object) and the first object."""
        G = self.shape.ring
        ro = p >> 3
        first = max(p - self.shape.window + 1, 0) // POS_PER_GROUP
        last = (ro - 1) >> 2 if ro else 0
        n, a = last - first + 1, first % G
        n1 = min(n, G - a)
        return [(a, n1), (0, n - n1) if n > n1 else (G, 1)], first

    def _patch(self, st: Step, *, p: int | None, recs: dict[int, tuple[int, int]]) -> None:
        """The ring's fills of a block at p (a block of 16's part b's: of the window at p + 8), the ring's objects of each
        part in ``nobjs``; the record drains of each group (``Rec.kv // 2``: 0 an injection, 1 a block of 16's write-back,
        2 an injection's part b) into the ring (recs[group]: (record, its object in the ring)) or into the
        sink (no record closes)."""
        words = st.tr.words
        kv0, T = self.dev.address("KV"), self.T
        t = st.patch
        self.nobjs = [0, 0]
        if p is not None and len(t["r"]):
            r = t["r"]
            for g in range(2):
                sel = r[:, 3] >> 1 == g
                if not sel.any():
                    continue
                runs, _ = self._window(p + 8 * g)
                self.nobjs[g] = sum(n for _, n in runs)
                base = self.ring_off + (r[sel, 1] * COLS + r[sel, 2]) * self.ring_bytes
                a = np.array(runs)[r[sel, 3] & 1]
                self._bd_words(words, r[sel, 0], kv0 + base + a[:, 0] * T, a[:, 1] * T)
        k = t["k"]
        if len(k):
            off = self.sink + (k[:, 3] & 1) * PAIR
            for g, (r0, obj) in recs.items():
                sel = k[:, 3] >> 1 == g
                base = self.ring_off + (k[sel, 1] * COLS + k[sel, 2]) * self.ring_bytes
                off[sel] = base + obj * T + (k[sel, 3] & 1) * 2 * PAIR + ((r0 & 3) >> 1) * PAIR + (r0 & 1) * 72
            self._bd_words(words, k[:, 0], kv0 + off, np.full(len(off), REC_K, np.int64))
        st.tr.flush_lines(t["lines"])

    def _closes(self, q: int, keep: int) -> tuple[int, int] | None:
        """The record an injection of ``keep`` rows at q closes (record, its object in the ring), or None."""
        rc = ((q + keep) >> 3) - 1
        return (rc, (rc >> 2) % self.shape.ring) if keep and rc >= q >> 3 else None

    def _transaction_of(self, S: int, block: int, staged: bool = False) -> Step:
        key = (S, block, staged and S > 0)
        if key not in self._steps:
            self._steps[key] = self._build(*key)
        return self._steps[key]

    def prepare(self, S: int, logits: bool = True, start: int | None = None) -> None:
        """The transactions of an injection of S rows (0: none) with the block and of one alone (a target of several
        sequences: of rows from ``stage``; more than 8 rows: an injection of 16, ``step``)."""
        staged = bool(self.stage)
        S = 16 if S > 8 else S
        self._transaction_of(S, self.block, staged)
        if S:
            self._transaction_of(S, 0, staged)
            self._meta_of(S)

    def step(self, S: int, keep: int, q: int, x: np.ndarray | None, p: int, *, meanwhile: Callable[[], None] | None = None,
             rows: np.ndarray | None = None, anchor: int | None = None) -> None:
        """A dispatch: the injection of the first ``keep`` rows at q .. of the model's last step of S slots (S 0: none), then with rows x
        (a block's rows: 8, or 16 on a design of 16 slots; hidden) fp32 (the anchor's and the mask token's embeddings; None: no block) the block at p. The results: ``logits``,
        ``gates``. ``meanwhile``: host work run while the dispatch runs (the model's next step patched ahead). ``rows`` (a target
        of several sequences): the injection's taps (S, taps, K) bf16 bits (``ModelOverlay.tap_rows``: a sequence's rows of the
        model's steps, kept until its drafter's turn), written into ``stage``; ``anchor``: the block's anchor token (a DSpine
        drafter's code of it)."""
        assert not S or q == self.next, (q, self.next)
        assert (rows is not None) == (S > 0 and bool(self.stage)), "a sequence's rows: given with the injection"
        if S and not self.target.op.packed:  # (an unpacked target's taps, x of all its slots a k block: every slot
            # injected, ``keep`` of them kept)
            S = self.target.SLOTS
        if S > 8:  # (a target's step of more than 8 slots ran all 16, its taps x of 16 slots a k block: one transaction)
            S = 16
        st = self._transaction_of(S, 0 if x is None else len(x), rows is not None)
        if rows is not None:
            act, sp = self.dev.view("ACT"), self._sp(S)
            for i, off in enumerate(self.stage):
                v = np.zeros((rows.shape[2] // 8, sp, 8), np.uint16)
                v[:, :S] = rows[:, i].reshape(S, -1, 8).transpose(1, 0, 2)
                act[off:off + v.nbytes] = v.view(np.uint8).reshape(-1)
                self.dev.flush("ACT", off, v.nbytes)
        recs = {}
        if S:
            if self._metas_s[0] != S:
                self._metas(S)
            self.next = q + keep
            k0 = min(keep, 8)  # (a step of more than 8 slots: the attention core's two parts, ``_inj_parts``)
            recs = {g: r for g, r in ((0, self._closes(q, k0)), (2, self._closes(q + 8, keep - k0) if S > 8 else None))
                    if r is not None}
        if x is not None and len(x) == 16:  # (part a's write-back closes the record of p: ``DSpine16Overlay._attend``)
            recs[1] = (p >> 3, ((p >> 3) >> 2) % self.shape.ring)
        self._patch(st, p=p if x is not None else None, recs=recs)
        if S:  # (an injection's parts of 8 rows at most: F_ATT slots 1, 4)
            for slot, s0, n in self._inj_parts(S):
                self._fatt(1, q + s0, n, keep=min(max(keep - s0, 0), n), slot=slot)
        if x is not None:
            self._block_fatts(p, self.nobjs[0], len(x))
            self._block_rows(x, anchor)
        self.ready()
        if meanwhile is None:
            self.dev.dispatch(st.tr)
            return
        self.dev.submit(st.tr)
        try:
            meanwhile()
        finally:
            self.dev.wait()

    def _inj_parts(self, S: int) -> list[tuple[int, int, int]]:
        """The attention core's parts of an injection of S rows: (F_ATT slot, first row, rows) each."""
        return [(1, 0, min(S, 8))] + ([(4, 8, S - 8)] if S > 8 else [])

    def _block_rows(self, x: np.ndarray, anchor: int | None) -> None:
        """The block's rows (``_write_rows``; a DSpine drafter: and its anchor's code)."""
        self._write_rows(x)

    def _write_rows(self, x: np.ndarray) -> None:
        """The block's rows (8, hidden) fp32 -> the conv cores' res ([column][k block][slot 8][8])."""
        act, sh = self.dev.view("ACT"), self.shape
        n = x.reshape(8, COLS, sh.xk, 8).transpose(1, 2, 0, 3).astype(np.float32)
        for c in range(COLS):
            o = self.cload + c * (XB + sh.nobj_r * XPAY)
            act[o + XB:][:n[c].nbytes] = n[c].view(np.uint8).reshape(-1)
        self.dev.flush("ACT", self.cload, COLS * (XB + sh.nobj_r * XPAY))

    def snapshot(self, position: int) -> dict[str, Any]:
        """What continuing from ``position`` needs of the drafter (the module docstring): the ring's objects of the positions before it,
        the open objects, the next position."""
        assert position == self.next, (position, self.next)
        dev, kv, T = self.dev, self.dev.view("KV"), self.T
        n, heads = min(-(-position // POS_PER_GROUP), self.shape.ring), self.cfg.layers * COLS
        ring, opened = host_bytes((heads, n, T)), host_bytes((heads * T,))
        for i in range(heads):
            o = self.ring_off + i * self.ring_bytes
            dev.fetch("KV", o, n * T)
            ring[i] = kv[o:o + n * T].reshape(n, T)
        dev.fetch("KV", self.open_off, heads * T)
        opened[:] = kv[self.open_off:self.open_off + heads * T]
        return {"ring": ring, "open": opened, "next": self.next}

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Back to a ``snapshot``."""
        dev, kv, T = self.dev, self.dev.view("KV"), self.T
        ring, opened = snapshot["ring"], snapshot["open"]
        n = ring.shape[1]
        for i in range(ring.shape[0]):
            o = self.ring_off + i * self.ring_bytes
            kv[o:o + n * T] = ring[i].reshape(-1)
            dev.flush("KV", o, n * T)
        kv[self.open_off:self.open_off + opened.size] = opened
        dev.flush("KV", self.open_off, opened.size)
        self.next = snapshot["next"]

    def logits(self, n: int = 8) -> np.ndarray:
        """The block's head logits (8, vocab) bf16 (a view of the NPU's buffer; [slot][the head's rows]; n: its rows)."""
        assert n == 8, n
        self.dev.fetch("LOGITS")
        return self.dev.view("LOGITS").view(bfloat16).reshape(8, self.vocab)

    def gates(self, n: int = 8) -> np.ndarray:
        """The block's selector gates (8, rank) fp32 (n: its rows)."""
        assert n == 8, n
        self.dev.fetch("GATE")
        g = self.dev.view("GATE").view(np.uint16).reshape(COLS, 8, C_LEN)
        per = self.cfg.rank // COLS
        return g[:, :, :per].astype(np.uint16).view(bfloat16).astype(np.float32).transpose(1, 0, 2).reshape(8, -1)




SPINE_FLAGS = {"fc": F_RESID | F_EMITR, "ikv": F_NORM, "aqkv": F_NORM, "aout": F_RESID | F_EMITR, "gu": F_NORM | F_GU,
               "down": F_RESID | F_EMITR, "read": 0, "pack": F_NORM, "write": F_RESID | F_EMITR, "lm": F_NORM}


class DSpineOverlay(DFlashOverlay):
    """A DSpine drafter (``DSpineConfig``: Tencent's DSpine, the GGUF of Ajay9o9's llama.cpp fork) of the model on overlay
    ``target`` (``DFlashTarget``), on the DFlash2 drafter's design with the residual core (``decode.dflash.core``): its
    injections, ring and open records as DFlash2's (an 8192-position window), the block causal, 8 of its positions (the
    trained 16's first 8: a causal block's rows are those of any longer block). Per layer:

      aqkv (x normed: attn_norm) -> the attention over the window and the block, causal | aout -> RS_ADD | gu (normed:
      ffn_norm) | down -> RS_ADD (and the columns' sums of squares: rms of the layer's output, raw) | read (raw: the code's
      read, unnormed) | pack (normed: the code; G_q, G_p, A rows per column) -> RS_MSG (m) | write -> RS_ADD

    then lm on the output-normed residual. The anchor's G_p e and A e (its exact code from the codebook, slot 1's
    predecessor) are the host's, in each RS_MSG object. ``gates`` gives the last layer's raw (its read's x), rms (its sums
    of squares) and q (its pack's rows) to the lattice (``host.Lattice``), the drafts' walk."""

    CONFIG = DSpineConfig
    IMAGE = DSpineImage
    FLAGS = SPINE_FLAGS
    WRITES = 3  # (RS_ADD objects a layer: after aout, down, write)

    def _selector(self, gguf: GGUFFile) -> Any:
        return Lattice(gguf, self.target.gguf, self.cfg)

    def region(self, L: int, name: str) -> Region:
        return self.image.region(-1, "pack") if name == "pack" else super().region(L, name)

    def _plan(self) -> None:
        """Byte offsets in ACT (the objects), NORM, KV (per layer and KV head the ring, then the open objects)."""
        cfg, T, sh = self.cfg, self.T, self.shape
        self._layout = dict.fromkeys(("ACT", "NORM", "KV"), 0)
        take = self._take
        self.loadr = take("ACT", COLS * self.SLOTS * XB)
        self._add_meta((-2, "fc"))
        self.stage = [take("ACT", region_bytes(rg.K, self.SLOTS)) + XB for rg in self.inp[(-2, "fc")]] \
            if self.target.sequences > 1 else []
        self._add_inputs((0, "ikv"))
        for L in range(1, cfg.layers):
            self._add_meta((L, "ikv"))
        for L in range(cfg.layers):
            for name in ("aqkv", "aout", "gu", "down", "read", "pack", "write"):
                self._add_inputs((L, name))
        self._add_inputs((-1, "lm"))
        nw = 2 * NX_PER_NORM * OBJ_K * (self.n_norm - 1) + T
        self.norm_off = {name: take("NORM", nw) for name in ("enc", "output")}
        for L in range(cfg.layers):
            self.norm_off[(L, "attn")] = take("NORM", nw)
            self.norm_off[(L, "ffn")] = take("NORM", nw)
        self.norm_off["one"] = take("NORM", T)  # (pack's: over the code, one object)
        self.cload = take("ACT", COLS * (XB + sh.nobj_r * XPAY))  # [column][RS_LOAD object | res]
        self.cvy = take("ACT", cfg.layers * self.WRITES * COLS * (XB + sh.y_objs * XPAY))  # [RS_ADD object | y]
        self.rmsg = take("ACT", cfg.layers * COLS * (XB + XPAY))  # [RS_MSG object | gate rows]
        self.psq = take("ACT", cfg.layers * XB)  # (per layer an X object: the columns' sums of squares)
        self.fatt = take("ACT", 2 * 2 * XB)  # (F_ATT objects: the block's, an injection's)
        self.norms = take("ACT", cfg.layers * XB)
        self.qobj = take("ACT", cfg.layers * COLS * self.SLOTS * XB)
        self.kvobj = take("ACT", cfg.layers * COLS * self.SLOTS * XB)
        self.ring_bytes = (self.shape.ring + 1 + self.shape.over) * T
        self.ring_off = take("KV", cfg.layers * COLS * self.ring_bytes)
        self.open_off = take("KV", cfg.layers * COLS * T)
        self.sink = take("KV", 2 * PAIR)
        take("KV", self.target.KV_PAD // POS_PER_GROUP * T)
        self._sizes()

    def _cvy(self, L: int, b: int, c: int) -> int:
        """ACT offset of RS_ADD object b of layer L (0 after aout, 1 down, 2 write), its y's objects overlapping it."""
        return self.cvy + ((L * self.WRITES + b) * COLS + c) * (XB + self.shape.y_objs * XPAY)

    def _rmsg(self, L: int, c: int) -> int:
        """ACT offset of layer L's RS_MSG object of column c, its gate rows' object overlapping it."""
        return self.rmsg + (L * COLS + c) * (XB + XPAY)

    def _psq(self, L: int) -> int:
        return self.psq + L * XB

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load_norms(self) -> None:
        """The norms' weights (NORM) and the layers' q / k norm objects; ACT zero first."""
        cfg = self.cfg
        norm, act = self.dev.view("NORM"), self.dev.view("ACT")
        act[:] = 0

        def bf(x: np.ndarray) -> np.ndarray:
            return x.astype(bfloat16).view(np.uint8)

        for key, name in (("enc", "enc.output_norm.weight"), ("output", "output_norm.weight")):
            norm[self.norm_off[key]:][:2 * self.H] = bf(self._f32(name))
        # (pack's: the code normed to sqrt(code) / its length; the cores' norm divides by the hidden size, not the input's)
        norm[self.norm_off["one"]:][:2 * cfg.code] = bf(np.full(cfg.code, np.sqrt(cfg.code / cfg.hidden), np.float32))
        for L in range(cfg.layers):
            pre = f"blk.{L}."
            for key, name in (("attn", "attn_norm"), ("ffn", "ffn_norm")):
                norm[self.norm_off[(L, key)]:][:2 * self.H] = bf(self._f32(pre + name + ".weight"))
            q = self._f32(pre + "attn_q_norm.weight") * np.float32(np.log2(np.e) / np.sqrt(HD))
            act[self.norms + L * XB + 4 * META:][:4 * 2 * HD] = np.concatenate([q, self._f32(pre + "attn_k_norm.weight")]).view(np.uint8)

    def _load(self) -> None:
        cfg, sh = self.cfg, self.shape
        act = self.dev.view("ACT")
        self._load_norms()
        b = self._f32("dspine_gate.bias").reshape(COLS, sh.rq)
        for L in range(cfg.layers):
            for c in range(COLS):
                m = np.zeros(META, np.int32)
                m[M_FLAGS], m[M_CVOP] = F_CV, RS_ADD
                for w in range(self.WRITES):  # (RS_ADD after down: the sums of squares one more D object)
                    m[M_SKIP], m[M_CVNE] = sh.y_objs, sh.ne + (w == 1)
                    act[self._cvy(L, w, c):][:4 * META] = m.view(np.uint8)
                m[M_CVOP], m[M_SKIP], m[M_CVNE] = RS_MSG, 2, sh.rq * 8 * 2 // sh.d_bytes
                o = self._rmsg(L, c)
                act[o:o + 4 * META] = m.view(np.uint8)
                act[o + 4 * META:][:4 * sh.rq] = b[c].view(np.uint8)
        m = np.zeros(META, np.int32)
        m[M_FLAGS], m[M_CVOP], m[M_SKIP], m[M_CVNE] = F_CV, RS_LOAD, sh.nobj_r, sh.ne
        for c in range(COLS):
            act[self.cload + c * (XB + sh.nobj_r * XPAY):][:4 * META] = m.view(np.uint8)
        for s in range(self.SLOTS):
            for c in range(COLS):
                act[self.loadr + (c * self.SLOTS + s) * XB:][:4 * META] = mp.loadr_meta(s).view(np.uint8)
        for (L, name), regs in self.inp.items():  # (a block's phases: S 8, static)
            if name not in ("fc", "ikv"):
                for rg, gr in zip(regs, self._groups(L, name, self.SLOTS), strict=True):
                    act[rg.off:rg.off + 4 * META] = gr.meta.view(np.uint8)

    # ------------------------------------------------------------------
    # The transaction
    # ------------------------------------------------------------------

    def _zero_sum(self, seq: Sequence) -> None:
        """The main cores' residual zero (the next F_RESID phase's sum)."""
        for c in range(COLS):
            seq.fill("X", c, self.dev.address("ACT", self.loadr + c * self.SLOTS * XB), self.SLOTS * XB)

    def _add(self, seq: Sequence, L: int, w: int, to: tuple[int, str], *, zero: bool = False) -> None:
        """An output phase's y in DDR: RS_ADD w of layer L, x -> ``to`` (w 1: the columns' sums of squares into the layer's
        psq object); ``zero``: the main cores' sum zero first (in the columns' streams before the residual core's objects:
        its x's drains cover them)."""
        seq.sync()
        if zero:
            self._zero_sum(seq)
        for c in range(COLS):
            seq.fill("X", c, self.dev.address("ACT", self._cvy(L, w, c)), (1 + self.shape.y_objs) * XB, DIMS_OBJ)
        self._d_to(seq, to)
        if w == 1:
            for c in range(COLS):
                seq.drain("D", c, self.dev.address("ACT", self._psq(L) + 4 * META + self.shape.d_bytes * c), self.shape.d_bytes)

    def _block(self, seq: Sequence, st: Step) -> None:
        dev, cfg, S, sh = self.dev, self.cfg, self.SLOTS, self.shape
        nr, rq = sh.nobj_r, sh.rq
        for c in range(COLS):
            seq.fill("X", c, dev.address("ACT", self.cload + c * (XB + nr * XPAY)), (1 + nr) * XB, DIMS_OBJ)
        self._d_to(seq, (0, "aqkv"))
        for L in range(cfg.layers):
            self._phase_in(seq, (L, "aqkv"), (L, "attn"))
            for c in range(COLS):
                seq.drain("C", c, dev.address("ACT", self._q(L, c) + 4 * META), S * 2 * (QC + 2) * HD, (C_LEN // 2, S, XB // 4, C_LEN // 2))
            seq.sync()
            for c in range(COLS):
                seq.fill("A", c, dev.address("KV", self._open(L, c)), self.T)
                for run in range(2):
                    st.runs.append(Run(seq.fill("A", c, dev.address("KV", self._ring(L, c)), self.T), L, c, run))
            for c in range(COLS):
                seq.fill("X", c, dev.address("ACT", self.loadr + c * S * XB), S * XB)  # (aout's sum: zero first)
                seq.fill("X", c, dev.address("ACT", self.fatt), 2 * XB)
                seq.fill("X", c, dev.address("ACT", self.norms + L * XB), XB)
                seq.fill("X", c, dev.address("ACT", self._q(L, c)), S * XB)
            for c in range(COLS):
                self._values_to(seq, c, (L, "aout"), e0=QC * HD * c, n=QC * HD, S=S, whole=True)
            self._phase_in(seq, (L, "aout"))
            self._y_drains(seq, L, 0)
            self._add(seq, L, 0, (L, "gu"), zero=True)  # (down's sum)
            self._phase_in(seq, (L, "gu"), (L, "ffn"))
            for c in range(COLS):
                self._values_to(seq, c, (L, "down"), e0=cfg.ffn // COLS * c, n=cfg.ffn // COLS, S=S)
            self._phase_in(seq, (L, "down"))
            self._y_drains(seq, L, 1)
            self._add(seq, L, 1, (L, "read"))
            self._phase_in(seq, (L, "read"))
            for c in range(COLS):
                self._values_to(seq, c, (L, "pack"), e0=cfg.code // COLS * c, n=cfg.code // COLS, S=S)
            self._phase_in(seq, (L, "pack"), "one")
            for c in range(COLS):  # (the gate rows [slot][q | s | v] of the column's rank dims)
                seq.drain("C", c, dev.address("ACT", self._rmsg(L, c) + XB), 2 * S * 3 * rq, (C_LEN // 2, S, 3 * rq // 2, C_LEN // 2))
            seq.sync()
            self._zero_sum(seq)  # (write's sum)
            for c in range(COLS):
                seq.fill("X", c, dev.address("ACT", self._rmsg(L, c)), 2 * XB, DIMS_OBJ)
                seq.fill("X", c, dev.address("ACT", self._psq(L)), XB)
            rg = self.inp[(L, "write")][0]
            for c in range(COLS):  # (m: the column's rank dims of write's x)
                seq.drain("D", c, dev.address("ACT", rg.off + XB + 2 * S * rq * c), 2 * S * rq)
            self._phase_in(seq, (L, "write"))
            self._y_drains(seq, L, 2)
            self._add(seq, L, 2, (L + 1, "aqkv") if L + 1 < cfg.layers else (-1, "lm"))
        self._phase_in(seq, (-1, "lm"), "output")
        for c in range(COLS):
            self._logits_out(seq, c, S)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def _block_rows(self, x: np.ndarray, anchor: int | None) -> None:
        """The block's rows and its anchor's G_p e, A e (each RS_MSG object's sp, vp)."""
        assert anchor is not None, "a DSpine block: its anchor's token"
        act, sh = self.dev.view("ACT"), self.shape
        self._write_rows(x)
        s, v = self.selector.code(anchor)
        sv = np.concatenate([s.reshape(COLS, 1, sh.rq), v.reshape(COLS, 1, sh.rq)], 1).astype(np.float32)
        for L in range(self.cfg.layers):
            for c in range(COLS):
                o = self._rmsg(L, c) + 4 * META + 4 * sh.rq
                act[o:o + 8 * sh.rq] = sv[c].view(np.uint8).reshape(-1)
        self.dev.flush("ACT", self.rmsg, self.cfg.layers * COLS * (XB + XPAY))

    def logits(self, n: int = 8) -> np.ndarray:
        """The block's head logits (n, vocab) bf16 (a view of the NPU's buffer; [row][the head's rows])."""
        self.dev.fetch("LOGITS", 0, 2 * n * self.vocab)
        return self.dev.view("LOGITS")[:2 * n * self.vocab].view(bfloat16).reshape(n, self.vocab)

    def gates(self, n: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The lattice's parts of the last block (``host.Lattice``) of n rows: raw (n, hidden) (the last layer's output before
        its write, bf16 values as fp32), rms (n,), q (n, rank)."""
        L, sh, dev = self.cfg.layers - 1, self.shape, self.dev
        assert n == self.SLOTS, n
        act = dev.view("ACT")
        rg = self.inp[(L, "read")][0]
        nb = 2 * self.SLOTS * self.H
        dev.fetch("ACT", rg.off + XB, nb)
        raw = act[rg.off + XB:rg.off + XB + nb].view(np.uint16).reshape(self.H // 8, self.SLOTS, 8).transpose(1, 0, 2)
        raw = (raw.astype(np.uint32) << 16).view(np.float32).reshape(self.SLOTS, self.H)
        o, db = self._psq(L) + 4 * META, sh.d_bytes
        dev.fetch("ACT", o, COLS * db)
        ss = act[o:o + COLS * db].view(np.float32).reshape(COLS, db // 4)[:, :self.SLOTS].sum(0, dtype=np.float64)
        rms = np.sqrt(ss / self.H).astype(np.float32)
        q = np.empty((self.SLOTS, self.cfg.rank), np.float32)
        for c in range(COLS):
            o = self._rmsg(L, c) + XB
            dev.fetch("ACT", o, 2 * self.SLOTS * 3 * sh.rq)
            rows = act[o:o + 2 * self.SLOTS * 3 * sh.rq].view(np.uint16).reshape(self.SLOTS, 3 * sh.rq)[:, :sh.rq]
            q[:, sh.rq * c:sh.rq * (c + 1)] = (rows.astype(np.uint32) << 16).view(np.float32)
        return raw, rms, q


SPINE16_FLAGS = SPINE_FLAGS | {"read": F_NORM | F_SQ}


class DSpine16Overlay(DSpineOverlay):
    """A DSpine drafter of a model on the decode design of 16 slots (``target.SLOTS`` 16), on that design too: a block of 16
    rows in one pass (the weights streamed once), an injection of up to 16 rows likewise. The residual lives in the
    memtile (``decode.design``'s "Designs of 16 slots"): the block's rows come in as F_LOADR objects, aout, down and write
    add into it and stage it as the next phase's x; an injection's fc adds into a zero one (``zero``). Per layer:

      aqkv (normed: attn_norm) -> the attention core's part a (rows 0 .. 7 at p), its write-back (M_INJ 2: the rows as the
      sequence's, into ``open2`` and the record they close), part b (rows 8 .. 15 at p + 8 over the window and part a's
      rows) | aout (both parts' o in its staged x) | gu (normed: ffn_norm) | down | read (normed by ones: the code's scale,
      which pack's norm drops; F_SQ: the residual core sums the squares of its input, the rows' rms) | pack (normed: the
      code) -> RS_MSG of 16 rows (m) | write

    then lm in row ranges (``ModelOverlay._lm_ranged``). An injection: fc over the target's taps in place (its K groups
    the taps' regions, ``Region.part``) | per layer ikv (K, V of every row), the attention core's parts of 8 rows."""

    DESIGN_SLOTS = 16
    TARGET_SLOTS = 16
    block = 16
    FLAGS = SPINE16_FLAGS

    def _design_kw(self, fmts: set[str]) -> dict[str, Any]:
        n = max(r.n_rt for r in self.image.regions if r.layer >= 0)  # (the head: in ranges, ``_lm_ranged``)
        return {"slots": 16, "paged": paged_formats(self.gguf, fmts, slots=16), "rows_bytes": n * 4 * WIN_FLOATS}

    def _plan(self) -> None:
        cfg, T = self.cfg, self.T
        self._layout = dict.fromkeys(("ACT", "NORM", "KV"), 0)
        take = self._take
        self.loadr = take("ACT", COLS * self.n_loadr * XB)  # [column][F_LOADR object]: the block's rows
        self.zero = take("ACT", COLS * self.n_loadr * XB)  # (an injection's: fc's residual zero)
        self.stage = []  # (one sequence: the taps in place)
        self._add_meta((-2, "fc"))
        self._add_inputs((0, "ikv"))
        for L in range(1, cfg.layers):
            self._add_meta((L, "ikv"))
        for L in range(cfg.layers):
            for name in ("aqkv", "aout", "gu", "down", "read", "pack", "write"):
                self._add_inputs((L, name), staged=name == "aout")
        self._add_inputs((-1, "lm"))
        nw = 2 * NX_PER_NORM * OBJ_K * (self.n_norm - 1) + T
        self.norm_off = {name: take("NORM", nw) for name in ("enc", "output", "unit")}
        for L in range(cfg.layers):
            self.norm_off[(L, "attn")] = take("NORM", nw)
            self.norm_off[(L, "ffn")] = take("NORM", nw)
        self.norm_off["one"] = take("NORM", T)  # (pack's: over the code, one object)
        self.rmsg = take("ACT", cfg.layers * COLS * (XB + 2 * XPAY))  # [RS_MSG object | gate rows [slot 16][3 RQ] bf16]
        # (F_ATT objects: the block's part a, an injection's part a, the write-back, the block's part b, an injection's part b)
        self.fatt = take("ACT", 5 * 2 * XB)
        self.norms = take("ACT", cfg.layers * XB)
        self.qobj = take("ACT", cfg.layers * COLS * self.SLOTS * XB)
        self.kvobj = take("ACT", cfg.layers * COLS * self.SLOTS * XB)
        self.ring_bytes = (self.shape.ring + 1 + self.shape.over) * T
        self.ring_off = take("KV", cfg.layers * COLS * self.ring_bytes)
        self.open_off = take("KV", cfg.layers * COLS * T)
        self.open2 = take("KV", cfg.layers * COLS * T)  # (part a's open objects written back: part b's)
        self.sink = take("KV", 2 * PAIR)
        take("KV", self.target.KV_PAD // POS_PER_GROUP * T)
        self._lm_ranges()
        self._sizes()

    def _rmsg(self, L: int, c: int) -> int:
        return self.rmsg + (L * COLS + c) * (XB + 2 * XPAY)

    def _load(self) -> None:
        cfg, sh = self.cfg, self.shape
        act = self.dev.view("ACT")
        self._load_norms()
        self.dev.view("NORM")[self.norm_off["unit"]:][:2 * self.H] = np.ones(self.H, bfloat16).view(np.uint8)
        b = self._f32("dspine_gate.bias").reshape(COLS, sh.rq)
        m = np.zeros(META, np.int32)
        m[M_FLAGS], m[M_CVOP], m[M_SKIP], m[M_CVNE], m[M_CVC] = F_CV, RS_MSG, 2, 2 * 16 * sh.rq // sh.d_bytes, 16
        for L in range(cfg.layers):
            for c in range(COLS):
                o = self._rmsg(L, c)
                act[o:o + 4 * META] = m.view(np.uint8)
                act[o + 4 * META:][:4 * sh.rq] = b[c].view(np.uint8)
        for base in (self.loadr, self.zero):
            for c in range(COLS):
                for s in range(self.n_loadr):
                    act[base + (c * self.n_loadr + s) * XB:][:4 * META] = mp.loadr_meta(s).view(np.uint8)
        for (L, name), regs in self.inp.items():  # (a block's phases: S 16, static)
            if name not in ("fc", "ikv"):
                for rg, gr in zip(regs, self._groups(L, name, 16), strict=True):
                    act[rg.off:rg.off + 4 * META] = gr.meta.view(np.uint8)
        for o, v in self._lm_meta_writes(16):
            act[o:o + v.size] = v

    # ------------------------------------------------------------------
    # The transaction
    # ------------------------------------------------------------------

    def _group_weights(self, seq: Sequence, phase: tuple[int, str], gi: int, norm: object = None) -> None:
        """The A fills of a phase's K group gi: its row windows' memtile tasks, its norm-weight objects (normed, ``norm``:
        NORM's key: every group, its k range's), its tiles."""
        dev, (L, name), T = self.dev, phase, self.T
        region = self.region(L, name)
        gr = mp.groups(region, self.flags[name], 1, slots=16)[gi]
        nw = NX_PER_NORM * OBJ_K
        for c in range(COLS):
            if gr.meta[M_WIN]:
                self.op.win_tasks(seq, c, region, gr.meta)
            if norm is not None:
                seq.fill("A", c, dev.address("NORM", self.norm_off[norm] + 2 * region.kc * gr.k0), -(-gr.K // nw) * T,
                         (T // 16, 4, T // 16, nw // 2))
            for o, n, dims, rep, it in mp.a_reads(region, c, gr):
                seq.fill("A", c, dev.address("W", o), n, dims, rep, it)

    def _x_in(self, seq: Sequence, rg: InputRegion, S: int, *, local: bool = False, x: InputRegion | None = None) -> None:
        """A K group's metadata object and x (``x``: another phase's region's x) on the broadcast stream, or per column
        (``local``: after local objects with no drain since, a dispatch's first phase)."""
        if rg.staged:
            fills = [(rg.off, XB, None), (rg.off + XB, *staged_fill(rg.K, 16))]
        else:
            nbytes, dims = input_fill(rg.K, self._sp(S), 16)
            fills = [(rg.off, XB, None), ((x or rg).off + XPAY, nbytes - XB, dims)]
        for at, n, d in fills:
            if local:
                for c in range(COLS):
                    seq.fill("X", c, self.dev.address("ACT", at), n, d)
            else:
                seq.fill("X", BC_COL, self.dev.address("ACT", at), n, d, packet=BC_ID)

    def _phase16(self, seq: Sequence, phase: tuple[int, str], norm: object = None, *, S: int = 16, local: bool = False,
                 x: tuple[int, str] | None = None) -> None:
        """A phase: per K group its weights, its inputs after the drains so far (``x``: those of another phase's x)."""
        for gi, rg in enumerate(self.inp[phase]):
            self._group_weights(seq, phase, gi, norm)
            if gi == 0:
                seq.sync()
            self._x_in(seq, rg, S, local=local, x=None if x is None else self.inp[x][gi])

    def _emit(self, seq: Sequence, to: tuple[int, str], S: int = 16) -> None:
        """The residual staged by a residual phase's last group (F_EMITR) -> phase ``to``'s x."""
        h8 = self.shape.h8
        for c in range(COLS):
            self._values_to(seq, c, to, e0=h8 * c, n=h8, S=S)

    def _att_x(self, seq: Sequence, c: int, L: int, slot: int, objs: int, n: int) -> None:
        """Column c's X objects of an attention part: F_ATT slot ``slot`` and its rope object, the layer's norms, n row
        objects from ACT offset ``objs``."""
        dev = self.dev
        seq.fill("X", c, dev.address("ACT", self.fatt + slot * 2 * XB), 2 * XB)
        seq.fill("X", c, dev.address("ACT", self.norms + L * XB), XB)
        seq.fill("X", c, dev.address("ACT", objs), n * XB)

    def _records(self, seq: Sequence, st: Step, L: int, c: int, g: int, opened: int) -> None:
        """An injection part's drains (``Rec`` group g): the open object (KV offset ``opened``), the record it closes."""
        dev = self.dev
        seq.drain("C", c, dev.address("KV", opened), OPEN_BYTES)
        st.recs.append(Rec(seq.drain("C", c, dev.address("KV", self.sink), REC_K, SCATTER)[0], L, c, 2 * g))
        st.recs.append(Rec(seq.drain("C", c, dev.address("KV", self.sink + PAIR), REC_K, SCATTER)[0], L, c, 2 * g + 1))

    def _inject(self, seq: Sequence, st: Step, staged: bool = False) -> None:
        assert not staged, "a target of 16 slots: one sequence"
        dev, cfg, S = self.dev, self.cfg, st.S
        sp = self._sp(S)
        for c in range(COLS):  # (the memtile's residual zero: fc's rows add into it)
            self.op.loadr_task(seq, c)
            seq.fill("X", c, dev.address("ACT", self.zero + c * self.n_loadr * XB), self.n_loadr * XB)
        phase = (-2, "fc")
        for gi, rg in enumerate(self.inp[phase]):
            self._group_weights(seq, phase, gi)
            x, K = self._tap_region(rg.k0, rg.K)
            for c in range(COLS):  # (local: the target's x in place)
                seq.fill("X", c, dev.address("ACT", rg.off), XB)
                seq.fill("X", c, dev.address("MACT", x - 4 * META), -(-K * sp * 2 // XPAY) * XB, DIMS_OBJ)
        self._emit(seq, (0, "ikv"), S)
        for L in range(cfg.layers):
            self._phase16(seq, (L, "ikv"), "enc", S=S, x=None if L == 0 else (0, "ikv"))
            for c in range(COLS):  # [K | V] per row
                seq.drain("C", c, dev.address("ACT", self._kv(L, c) + 4 * META), S * 2 * 2 * HD, (C_LEN // 2, S, XB // 4, C_LEN // 2))
            for i, (slot, s0, n) in enumerate(self._inj_parts(S)):
                seq.sync()  # (the rows' K, V; part b: the open object part a wrote)
                for c in range(COLS):
                    seq.fill("A", c, dev.address("KV", self._open(L, c)), self.T)
                for c in range(COLS):
                    self._att_x(seq, c, L, slot, self._kv(L, c) + s0 * XB, n)
                for c in range(COLS):
                    self._records(seq, st, L, c, 2 * i, self._open(L, c))

    def _tap_region(self, k0: int, K: int) -> tuple[int, int]:
        """The target's tap region (ACT offset of its x, its K) that is fc's input elements k0 .. k0 + K."""
        H = self.cfg.hidden
        t, e = divmod(k0, H)
        for x, Kr in self.target.tap_regions(self.cfg.taps[t]):
            if e == 0:
                assert Kr == K, (k0, K, Kr)
                return x, K
            e -= Kr
        raise ValueError((k0, K))

    def _block(self, seq: Sequence, st: Step) -> None:
        dev, cfg, S, rq = self.dev, self.cfg, 16, self.shape.rq
        for c in range(COLS):  # (the block's rows: the memtile's residual)
            self.op.loadr_task(seq, c)
            seq.fill("X", c, dev.address("ACT", self.loadr + c * self.n_loadr * XB), self.n_loadr * XB)
        for L in range(cfg.layers):
            self._phase16(seq, (L, "aqkv"), (L, "attn"), local=L == 0)
            for c in range(COLS):
                seq.drain("C", c, dev.address("ACT", self._q(L, c) + 4 * META), S * 2 * (QC + 2) * HD, (C_LEN // 2, S, XB // 4, C_LEN // 2))
            self._attend(seq, st, L)
            self._phase16(seq, (L, "aout"))
            self._emit(seq, (L, "gu"))
            self._phase16(seq, (L, "gu"), (L, "ffn"))
            for c in range(COLS):
                self._values_to(seq, c, (L, "down"), e0=cfg.ffn // COLS * c, n=cfg.ffn // COLS, S=S)
            self._phase16(seq, (L, "down"))
            self._emit(seq, (L, "read"))
            self._phase16(seq, (L, "read"), "unit")
            for c in range(COLS):
                self._values_to(seq, c, (L, "pack"), e0=cfg.code // COLS * c, n=cfg.code // COLS, S=S)
            self._phase16(seq, (L, "pack"), "one")
            for c in range(COLS):  # (the gate rows [slot][q | s | v] of the column's rank dims)
                seq.drain("C", c, dev.address("ACT", self._rmsg(L, c) + XB), 2 * S * 3 * rq, (C_LEN // 2, S, 3 * rq // 2, C_LEN // 2))
            seq.sync()
            for c in range(COLS):
                seq.fill("X", c, dev.address("ACT", self._rmsg(L, c)), 3 * XB, DIMS_OBJ)
            rg = self.inp[(L, "write")][0]
            for c in range(COLS):  # (m: the column's rank dims of write's x)
                seq.drain("D", c, dev.address("ACT", rg.off + XB + 2 * S * rq * c), 2 * S * rq)
            self._phase16(seq, (L, "write"))
            self._emit(seq, (L + 1, "aqkv") if L + 1 < cfg.layers else (-1, "lm"))
        self._lm_ranged(seq, S, self.norm_off["output"], "MW")

    def _attend(self, seq: Sequence, st: Step, L: int) -> None:
        """Layer L's attention of a block of 16: part a (F_ATT slot 0: rows 0 .. 7 at p over the ring's runs of group 0), its
        write-back (slot 2: into open2, the record it closes), part b (slot 3: rows 8 .. 15 at p + 8 over open2 and the
        runs of group 1); each part's o into aout's staged x from its first row on."""
        dev = self.dev
        seq.sync()  # (the q objects)
        for i, (slot, opened) in enumerate(((0, self._open), (3, self._open2))):
            for c in range(COLS):
                seq.fill("A", c, dev.address("KV", opened(L, c)), self.T)
                for run in range(2):
                    st.runs.append(Run(seq.fill("A", c, dev.address("KV", self._ring(L, c)), self.T), L, c, 2 * i + run))
            for c in range(COLS):
                self._att_x(seq, c, L, slot, self._q(L, c) + 8 * i * XB, 8)
            if i == 0:  # (the write-back: an injection of part a's rows from its q objects)
                for c in range(COLS):
                    seq.fill("A", c, dev.address("KV", self._open(L, c)), self.T)
                for c in range(COLS):
                    self._att_x(seq, c, L, 2, self._q(L, c), 8)
            for c in range(COLS):
                at, left, _ = self.x_slot((L, "aout"), QC * HD * c, 16)
                assert left >= 2 * 16 * QC * HD, (c, left)
                cell = staged_cell(16) // 4
                seq.drain("C", c, dev.address("ACT", at + 16 * 8 * i), 2 * 8 * QC * HD, (32, QC * ND, cell, cell * QC * ND))
                if i == 0:
                    self._records(seq, st, L, c, 1, self._open2(L, c))
            if i == 0:
                seq.sync()  # (part b reads the open objects of the write-back)

    def _open2(self, L: int, c: int) -> int:
        return self.open2 + (L * COLS + c) * self.T

    def _block_fatts(self, p: int, nobj: int, n: int) -> None:
        """(part a at p; its write-back, M_INJ 2 at p; part b at p + 8)"""
        super()._block_fatts(p, nobj, n)
        self._fatt(2, p, 8, keep=8)
        _, first = self._window(p + 8)
        self._fatt(0, p + 8, 8, nobj=self.nobjs[1], g0=first, slot=3)

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def _block_rows(self, x: np.ndarray, anchor: int | None) -> None:
        """The block's 16 rows (F_LOADR objects, the first phase's x) and its anchor's G_p e, A e (each RS_MSG object's sp, vp)."""
        assert anchor is not None and len(x) == 16, "a DSpine block of 16: its anchor's token"
        act, sh = self.dev.view("ACT"), self.shape
        x = np.asarray(x, np.float32)
        self._write_loadr(x)
        self._write_phase_input((0, "aqkv"), x, 16)
        s, v = self.selector.code(anchor)
        sv = np.concatenate([s.reshape(COLS, 1, sh.rq), v.reshape(COLS, 1, sh.rq)], 1).astype(np.float32)
        for L in range(self.cfg.layers):
            for c in range(COLS):
                o = self._rmsg(L, c) + 4 * META + 4 * sh.rq
                act[o:o + 8 * sh.rq] = sv[c].view(np.uint8).reshape(-1)
        self.dev.flush("ACT", self.rmsg, self.cfg.layers * COLS * (XB + 2 * XPAY))

    def logits(self, n: int = 16) -> np.ndarray:
        return super().logits(n)

    def gates(self, n: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The lattice's parts of the last block of n rows: raw (n, hidden) (the last layer's output before its write, bf16
        values as fp32), rms (n,) (of raw: what the residual core's sums of squares are of), q (n, rank)."""
        L, sh, dev = self.cfg.layers - 1, self.shape, self.dev
        raw = (self.phase_rows((L, "read"), 16, range(n)).astype(np.uint32) << 16).view(np.float32)
        rms = np.sqrt(np.mean(raw.astype(np.float64) ** 2, -1)).astype(np.float32)
        q = np.empty((n, self.cfg.rank), np.float32)
        act = dev.view("ACT")
        for c in range(COLS):
            o = self._rmsg(L, c) + XB
            dev.fetch("ACT", o, 2 * 16 * 3 * sh.rq)
            rows = act[o:o + 2 * 16 * 3 * sh.rq].view(np.uint16).reshape(16, 3 * sh.rq)[:n, :sh.rq]
            q[:, sh.rq * c:sh.rq * (c + 1)] = (rows.astype(np.uint32) << 16).view(np.float32)
        return raw, rms, q


__all__ = ["DFlashOverlay", "DSpine16Overlay", "DSpineOverlay"]

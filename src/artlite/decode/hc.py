"""Hyper-connections (HC) on the decode overlay: a residual of ``hc`` streams of the hidden size (Qwen4's 4 of 2048,
``QwenConfig.hc``), each block's input mixed from them and its output scattered back into them (llama.cpp's
``src/models/qwen4exp.cpp``).

A mixer of the residual x (hc streams x_s of H) with the norm weights gamma (hc H), the down matrix D (K hc H, rows
r + hc: the rank's and the streams' scatter weights) and the up matrix U (K r, rows hc H):

    xn_s = x_s / rms(x_s) gamma_s,  [lo | inject] = D xn / hc,  y = U silu(lo),  mixed = sum_s xn_s sigmoid(y_s) / hc

and after its block's output o: x_s += 2 sigmoid(inject_s) o. The head mixer (``output_hc``) has no scatter weights;
its mixed input is the LM head's (no output norm).

The residual lives in DDR as fp32 state objects (``decode.protocol.F_STATES``, [k block][slot 4][8], a column's
H / 8 channels of one stream each): the main cores' L1 has no room for 4 streams. A step of one slot puts a column's
streams in one object instead, [k block][stream 4][8]: its combine, hcd and hcu take one object a column, the combine's
x and x gamma go out as they lie (an object of 4 slots a stream and 32-byte pieces 128 apart out cost 1.0 ms a step),
and the Engram reads stream t as a 4 slots' object's slot 0, 32 t bytes on. Column c owns channels
H / 8 c .. of every stream (the output projections' rows of the column, ``image.column_rows``). Per mixer:

- "hcd" (the down, split K): column c reads its own channels of each stream, times gamma (the states the combine before
  wrote, fp32), mixed by the slots' 1 / rms_s (``hcoef``'s sets from the streams' partial sums), as hi + lo panels; its
  tiles hold every row of D over its own K slice (``HcImage``); its rows' partial sums go out as fp32;
- "hcu" (the up and the mix): the 8 columns' partial sums of lo as states summed (an object each, in column order:
  a step of S slots gives the numbers of S steps of one), silu(lo / hc), U's rows of the column's channels (a block per
  stream), the mix into the block's input in the column's residual slice (fp32), out as the block's bf16 input;
- the block, its outputs into the zeroed residual slice (no norms);
- "hcc" (the combine, no tiles): the inject partials summed, x_s += 2 sigmoid(inject_s) o, x_s out, x_s gamma' (the
  next mixer's weights) out, the streams' partial sums of x_s^2 out.

Image (``HcImage``, a mixin of the model's image): per mixer m (``MIXERS``) of a layer, before its block's regions,
"hcd_<m>" (the down: the file's rows as rows of one super-block, ``TileImage.view``, hc of them a tile row,
``image.Block.cat``: a column's K permuted to [stream 0 | .. | stream hc - 1] x its channels; every column all the rows,
padded to whole tiles) and "hcu_<m>" (the up: K r as row groups of kc / r, ``image.group_rows``; a block per stream of
the column's channels, each padded to whole tiles), and after its block the data region "hcc_<m>" (the combine's A
object: per column the next mixer's gamma of its channels, fp32 [stream][H / 8]); the head's ("h") before the LM head.

Map: ``HcImage`` (the regions: ``hc_mixer``, ``hc_engram``, ``hc_combine``); ``HcTransfers`` (the buffers: ``plan``,
``load``; the metadata objects: ``meta_writes``, the combines' M_HCOMB .., ``mixer_meta``, a mixer's F_STATES /
F_HMIX phases; a step's transfers: ``combine``, ``mixer``, ``engram``; its patches: ``patch``; readbacks: ``streams``,
``rank``, ``inject``).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ..operators.design import COLS
from ..overlay import PatchRows, Sequence
from . import phases as mp
from .image import column_rows, group_rows
from .protocol import (
    B_F32,
    DIMS_OBJ,
    F_EMITR,
    F_HCOEF,
    F_HMIX,
    F_HSTATES,
    F_MAIN,
    M_CSET,
    M_FLAGS,
    M_HCOMB,
    M_HE,
    M_HNA,
    M_HNC,
    M_HNI,
    M_HS,
    M_NMIX,
    M_NQ,
    M_NR,
    M_NS,
    M_NT,
    M_NX,
    META,
    XB,
    XPAY,
    nr_word,
)

MIXERS = {"a": "attn", "f": "ffn"}  # (a layer's mixers: before its attention / GDN block, before its FFN)
# (the Engram's history rows per stream and position class by the design's slots, each with its mirror after them:
# ``HcTransfers.patch``)
RING_ROWS = {4: 5, 8: 8}
DIMS_ONE = (XB // 8, 2, XB // 8, 8)  # (of a step of one slot: the streams' objects, 32 bytes apart)


def dims_apart(n: int) -> tuple[int, int, int, int]:
    """Shim BD dims of X objects of XB bytes, n bytes apart (a column's hc state objects in HCX)."""
    return (XB // 8, 2, XB // 8, n // 4)


def hc_name(layer: int, m: str) -> str:
    """The tensors' prefix of mixer m ("a", "f"; "h": the head's) of a layer."""
    return "output_hc" if m == "h" else f"blk.{layer}.hc_{MIXERS[m]}"


def down_rows(n: int, hc: int, hidden: int) -> np.ndarray:
    """(COLS, t G R) the rows of a mixer's down (n rows of K hc H) as rows of its super-block view (``TileImage.view``
    of one super-block: file row i's super-block b at i hc H / 256 + b), column c's K permuted: tile row i holds row i's
    super-blocks of channels H / 8 c .. of streams 0 .. hc - 1 (G = hc of them per column's 256 channels, ``Block.cat``);
    the rows past n -1."""
    per = hidden // COLS // 256  # (a column's super-blocks of a stream)
    nsb = hc * hidden // 256
    s, j = np.meshgrid(np.arange(hc), np.arange(per), indexing="ij")
    sb = (s * (hidden // 256) + j).reshape(-1)  # (the column's super-blocks, column 0's)
    rows = np.arange(n)[None, :, None] * nsb + sb[None, None, :] + per * np.arange(COLS)[:, None, None]
    return rows.reshape(COLS, -1)


def up_rows(hidden: int, s: int) -> np.ndarray:
    """(COLS, H / 8) the rows of a mixer's up of stream s that column c computes: s H + H / 8 c .."""
    return s * hidden + column_rows(hidden)


def gamma_objects(gamma: np.ndarray, hc: int, tile_bytes: int) -> np.ndarray:
    """(COLS, tile_bytes) uint8: a combine's A object per column, the gamma (hc H fp32) of its channels [stream][H /
    8]."""
    h8 = gamma.size // hc // COLS
    g = np.asarray(gamma, np.float32).reshape(hc, COLS, h8).transpose(1, 0, 2).reshape(COLS, -1)
    out = np.zeros((COLS, tile_bytes), np.uint8)
    out[:, :g.shape[1] * 4] = g.view(np.uint8)
    return out


if TYPE_CHECKING:
    from .image import TileImage as _Image  # (the image ``HcImage`` is mixed into, for the type checker alone)
else:
    _Image = object


class HcImage(_Image):
    """An image's HC regions (module docstring): ``hc_mixer`` (a mixer's hcd / hcu regions), ``hc_combine`` (the data
    region of the combine after a mixer's block). The model's image holds ``cfg`` (``hidden_size``, ``hc``,
    ``hc_rank``), ``R``, ``kc``, ``tile_bytes`` and ``gguf``; ``hc_head``: the tensors' prefix of the head's mixer (an
    MTP drafter's: its block's, ``blk.L.nextn.hc_head``)."""

    hc_head = "output_hc"

    def hc_prefix(self, layer: int, m: str) -> str:
        """``hc_name`` of the image (the head's mixer: ``hc_head``)."""
        return self.hc_head if m == "h" else hc_name(layer, m)

    def hc_mixer(self, layer: int, m: str) -> None:
        """Mixer m's regions "hcd_<m>", "hcu_<m>" (the head's: layer -1, m "h")."""
        cfg, H, hc = self.cfg, self.cfg.hidden_size, self.cfg.hc
        p = self.hc_prefix(layer, m)
        down = f"{p}_down_inject.weight" if f"{p}_down_inject.weight" in self.gguf else f"{p}_down.weight"
        n = self.gguf.tensor_info[down][0][1]
        G = hc * H // COLS // 256
        assert G * 256 == self.kc and n == cfg.hc_rank + (hc if "inject" in down else 0), (down, G, n)
        self.view(down, 1)
        R = self.R[self.fmt(down)]
        rows = down_rows(n, hc, H)
        t = -(-rows.shape[1] // (G * R))
        rows = np.concatenate([rows, np.full((COLS, t * G * R - rows.shape[1]), -1, np.int64)], 1)
        self._add(layer, f"hcd_{m}", [("down", (down,), rows)], self.kc, G=G, cat=True)
        up = f"{p}_up.weight"
        R, Gu = self.R[self.fmt(up)], self.kc // cfg.hc_rank
        self._add(layer, f"hcu_{m}", [(f"s{s}", (up,), group_rows(up_rows(H, s), R, Gu)) for s in range(hc)],
                  cfg.hc_rank, G=Gu)

    def hc_engram(self, layer: int) -> None:
        """The Engram's regions at its layer, before its attention mixer's: "ekv" (the key and value projections of the
        gathered rows, ``engram_rows``) and the data region "hce" (its A objects, ``engram_objects``)."""
        p, H, hc = f"blk.{layer}.ple_", self.cfg.hidden_size, self.cfg.hc
        K = self.gguf.tensor_info[p + "key.weight"][0][0]
        key = np.concatenate([up_rows(H, s) for s in range(hc)], 1)
        self._add(layer, "ekv", [("key", (p + "key.weight",), key), ("value", (p + "value.weight",), column_rows(H))], K)
        self._add_data(layer, "hce", hc * self.tile_bytes)

    def engram_objects(self, layer: int) -> np.ndarray:
        """(COLS, hc, tile_bytes) uint8: the Engram's A object per column and stream t, fp32 [tap][H / 8] (the conv's
        taps of the column's channels of stream t), then the conv norm's gamma of them and the attention mixer's (the
        combine's: ``gamma_objects``)."""
        p, H, hc = f"blk.{layer}.ple_", self.cfg.hidden_size, self.cfg.hc
        h8 = H // COLS
        w = lambda name: np.asarray(self.gguf.tensor(name).dequantize(), np.float32)
        taps = w(p + "conv1d.weight").reshape(hc, COLS, h8, -1).transpose(1, 0, 3, 2)  # (COLS, hc, tap, h8)
        gc = w(p + "norm_conv.weight").reshape(hc, COLS, 1, h8).transpose(1, 0, 2, 3)
        ga = w(hc_name(layer, "a") + "_norm.weight").reshape(hc, COLS, 1, h8).transpose(1, 0, 2, 3)
        v = np.concatenate([taps, gc, ga], 2).reshape(COLS, hc, -1)
        out = np.zeros((COLS, hc, self.tile_bytes), np.uint8)
        out[..., :v.shape[2] * 4] = np.ascontiguousarray(v).view(np.uint8)
        return out

    def hc_combine(self, layer: int, m: str) -> None:
        """The data region "hcc_<m>" of the combine after mixer m's block (``gamma_objects``: the next mixer's gamma,
        ``hc_next``)."""
        self._add_data(layer, f"hcc_{m}", self.tile_bytes)

    def hc_next(self, layer: int, m: str) -> str:
        """The tensors' prefix of the mixer after mixer m's block (layer's): the layer's FFN mixer, the next layer's
        attention mixer, after the last layer the head's; m "i", the step's first combine (the first layer's): the
        layer's attention mixer."""
        if m == "i":
            return hc_name(layer, "a")
        if m == "a":
            return hc_name(layer, "f")
        i = self.layers.index(layer)
        return hc_name(self.layers[i + 1], "a") if i + 1 < len(self.layers) else self.hc_prefix(-1, "h")

    def hc_objects(self, layer: int, name: str) -> np.ndarray | None:
        """A data region's objects (COLS, n, tile_bytes) if it is an HC one ("hcc_<m>", "hce"), else None. The combine
        before the Engram's (its attention mixer next) multiplies x by the Engram's query and key norm weights instead
        (``heps``' dots)."""
        if name == "hce":
            return self.engram_objects(layer)
        if not name.startswith("hcc_"):
            return None
        nxt = self.hc_next(layer, name[4:])
        e = self.cfg.engram
        w = lambda n: np.asarray(self.gguf.tensor(n).dequantize(), np.float32).reshape(-1)
        if e is not None and e.layer in self.layers and nxt == hc_name(e.layer, "a"):
            g = w(f"blk.{e.layer}.ple_norm_query.weight") * w(f"blk.{e.layer}.ple_norm_key.weight")
        else:
            g = w(nxt + "_norm.weight")
        return gamma_objects(g, self.cfg.hc, self.tile_bytes)[:, None]


class HcTransfers:
    """A model overlay's HC buffers in ACT, the HC phases' metadata objects and their transfers (module docstring).
    ``ov``: the overlay (a ``decode.model.ModelOverlay`` of an ``HcImage`` and a design of 4 or 8 slots).

    ACT holds HCX ([column][stream][half][x | x gamma], fp32 state objects [k block 32][slot 4][8]: x the residual's
    streams, x gamma the next mixer's input, both of the combine before; a design of 8 slots has two halves, slots 0 .. 3
    and 4 .. 7, a step of up to 4 slots the first alone; of a step of one slot [column][x | x gamma][k block 32]
    [stream 4][8], the rest of a column's bytes idle), PS (the combine's partial sums: [half][column][slot 4][32]
    fp32, lane b the column's sum of stream b's squares; a half one X object's payload), INJ (the down's inject rows:
    [half][column][slot 4][32], lanes b < hc; ``inj0``: one of zeros, a combine's weights 2 sigmoid(0) = 1), LO (the
    down's rank rows: [column] state objects; a step of more than 4 slots: [column][k half 2][k block 16][slot 8][8],
    ``hlo8``); each with
    256 bytes before it (an X object reads its payload's 256 bytes before). The step's first combine (``first``,
    M_HCOMB 2, M_HE -2) takes the step's input streams from x (``write_input``) with res zeroed; the slots past the
    step's stay zero in x (``hcomb``).

    ``KEEP``: every combine writes HCX and PS buffers of its own and every mixer LO and INJ buffers of its own (combine
    i reads HCX i and writes HCX i + 1), so that a test reads each op's inputs and outputs after the step; otherwise
    one of each, rewritten in place (a combine reads a stream's objects before it writes them)."""

    KEEP = False

    def __init__(self, ov: Any):
        self.ov = ov
        self.hc, self.H = ov.cfg.hc, ov.cfg.hidden_size
        assert self.H // COLS * 4 * 4 == XPAY, "a column's slice of a stream for 4 slots: an X object's payload"
        assert self.hc == 4, "a step of one slot: a column's streams in the 4 slots' lanes"
        assert ov.SLOTS in (4, 8), ov.SLOTS
        self.slots, self.nh = ov.SLOTS, ov.SLOTS // 4  # (the halves of the layout)
        self.col = 2 * self.hc * self.nh * XPAY  # (HCX's bytes per column)
        self.meta: dict[tuple[int, str], int] = {}

    @staticmethod
    def halves(S: int) -> int:
        """A step's halves (its objects per stream)."""
        return 2 if S > 4 else 1

    def _at(self, t: int, h: int) -> int:
        """Byte offset in a column's HCX of stream t's half h (its x; its x gamma XPAY on)."""
        return 2 * XPAY * (self.nh * t + h)

    def _slot_at(self, t: int, s: int) -> int:
        """Byte offset in a column's HCX of slot s's lanes of stream t's x."""
        return self._at(t, s // 4) + 32 * (s % 4)

    def _streams_x(self, seq: Sequence, c: int, base: int, S: int) -> None:
        """Column c's X objects of the step's streams (S slots) from its HCX's ACT offset ``base`` (+ XPAY: their x
        gamma): of one slot its one object, else per stream its halves."""
        if S == 1:
            self._x(seq, c, base - 256, XB)
        else:
            hs = self.halves(S)
            self._x(seq, c, base - 256, self.hc * hs * XB, dims_apart(2 * XPAY * (self.nh if hs == 1 else 1)))

    def plan(self) -> None:
        """The buffers' and metadata objects' offsets in ACT (the overlay's ``take``)."""
        ov = self.ov
        take = ov.take
        e = ov.cfg.engram
        self.eng = e.layer if e is not None and e.layer in ov.layers else None  # (the Engram's layer in the slice)
        nc, nm = (1 + 2 * len(ov.layers) + (self.eng is not None), 1 + 2 * len(ov.layers)) if self.KEEP else (1, 1)
        nh = self.nh
        self.hcx = [take("ACT", 256 + COLS * self.col) + 256 for _ in range(nc + 1 if self.KEEP else 1)]
        self.ps = [take("ACT", 256 + nh * XPAY) + 256 for _ in range(nc)]
        self.inj = [take("ACT", 256 + nh * XPAY) + 256 for _ in range(nm)]
        self.inj0 = take("ACT", 256 + nh * XPAY) + 256
        self.lo = [take("ACT", 256 + COLS * nh * XPAY) + 256 for _ in range(nm)]
        mixers = [(L, m) for L in ov.layers for m in ("a", "f")] + [(-1, "h")]
        self.meta = {(L, f"{part}_{m}"): take("ACT", XB) for L, m in mixers for part in ("hcd", "hcu")}
        self.comb = take("ACT", XB)
        self.comb0 = take("ACT", XB)
        self.nc = self.nm = 0  # (a build's combines and mixers so far: ``begin``)
        if self.eng is not None:
            self.row = 4 * self.H // COLS  # (a history row: a column's channels of a stream, fp32)
            self.rrows = RING_ROWS[ov.SLOTS]
            self.rcol = self.hc * 3 * 2 * self.rrows * self.row  # (RING's bytes per column)
            self.eslot = 4 * (self.hc + 1) * self.H // COLS  # (EKV's bytes per column and slot: the keys, the value)
            # (EKV's bytes per column: the slots' keys and values, room for the last slot's value object's payload)
            self.ecol = (ov.SLOTS - 1) * self.eslot + self.hc * self.row + XPAY
            self.ekv = take("ACT", 256 + COLS * self.ecol) + 256
            self.ejunk = take("ACT", 512)  # (a pass's partial sums of the slots past its one, ``engram``)
            self.pse = take("ACT", 256 + XPAY) + 256
            self.eng_s, self.eng_c, self.eng_c2 = take("ACT", XB), take("ACT", XB), take("ACT", XB)
            self.ring = take("GOBJ", 256 + COLS * self.rcol) + 256

    def load(self) -> None:
        """The buffers zero (ACT is flushed after: the overlay's ``load``)."""
        act = self.ov.dev.view("ACT")
        nh = self.nh
        bufs = [(o, COLS * self.col) for o in self.hcx] + [(o, nh * XPAY) for o in (*self.ps, *self.inj, self.inj0)]
        if self.eng is not None:
            bufs += [(self.ekv, COLS * self.ecol), (self.pse, XPAY)]
        for off, n in bufs + [(o, COLS * nh * XPAY) for o in self.lo]:
            act[off - 256:off + n] = 0

    def reset(self) -> None:
        """A new sequence: the Engram's history zero (flushed)."""
        if self.eng is not None:
            dev = self.ov.dev
            dev.view("GOBJ")[self.ring - 256:self.ring + COLS * self.rcol] = 0
            dev.flush("GOBJ", self.ring - 256, 256 + COLS * self.rcol)

    @property
    def turn(self) -> tuple[int, int]:
        """The step's combines and mixers so far: their buffers are taken in turn."""
        return self.nc, self.nm

    @turn.setter
    def turn(self, turn: tuple[int, int]) -> None:
        self.nc, self.nm = turn

    def begin(self) -> None:
        """A step's build starts (its combines and mixers counted from 0)."""
        self.nc = self.nm = 0

    def meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """The HC phases' metadata objects for S slots: (ACT offset, bytes) each."""
        out = [(off, self.mixer_meta(L, name, S).view(np.uint8)) for (L, name), off in self.meta.items()]
        # (M_HCOMB; X objects through ``hxr`` from command e (-1: the inject objects'; -2 the step's first combine's,
        # ``hinj``), then A objects of X objects each through ``hcombc`` from stream t: ``protocol``'s M_HNI ..)
        hs = self.halves(S)
        nc = 1 if S == 1 else self.hc * hs  # (one slot: the column's streams in one object; else per stream its halves)
        heads = [(self.comb, 1, hs, -1, 1, nc, 0), (self.comb0, 2, hs, -2, 1, nc, 0)]
        if self.eng is not None:  # (the Engram's sums; its combine's halves: per stream its history and its states)
            h = self.hc // 2
            heads += [(self.eng_s, 4, 7, 8, 0, 0, 0), (self.eng_c, 3, 2, 0, h, 2, 0), (self.eng_c2, 5, 0, 2, h, 2, h)]
        for off, k, ni, e, na, nc, t in heads:
            m = np.zeros(META, np.int32)  # (the Engram's phases: one slot's, a pass per slot, ``engram``)
            m[M_FLAGS], m[M_NS], m[M_NX], m[M_NT], m[M_HCOMB] = F_MAIN, S if k < 3 else 1, ni + na * nc, na, k
            m[M_HNI], m[M_HE], m[M_HNA], m[M_HNC], m[M_HS] = ni, e, na, nc, t
            out.append((off, m.view(np.uint8)))
        return out

    def mixer_meta(self, L: int, name: str, S: int) -> np.ndarray:
        """The metadata object of a mixer's phase ``name`` (hcd_<m>: its streams' x gamma as 4 k ranges, each of
        coefficient set b = 1 / (hc rms_b) from the partial sums object (of one slot one object; of more than 4 slots one
        per half, and the x gamma objects per stream its halves), its rows fp32; hcu_<m>: the 8 columns' partials of the
        down's rank rows summed (more than 4 slots: two objects a column), then the x gamma objects of the mix)."""
        down = name.startswith("hcd")
        flags = F_HSTATES | (F_HCOEF if down else F_HMIX | F_EMITR)
        gr, = mp.groups(self.ov.image.region(L, name), flags, S, block_flags={"down": B_F32} if down else None,
                        slots=self.slots)
        m = gr.meta.copy()
        hs = self.halves(S)
        m[M_NR], m[M_CSET] = (nr_word(hs), 0) if down else (nr_word(COLS * hs), -1)
        # (all its X objects, the other cores skip them; of one slot the column's streams' x gamma in one object)
        m[M_NX] = (hs if down else COLS * hs) + (1 if S == 1 else self.hc * hs)
        m[M_NQ] = m[M_NMIX] = 0
        return m

    def write_input(self, x: np.ndarray) -> None:
        """The step's input streams x (S, hc, hidden), or (S, hidden) for every stream, into HCX's x (flushed)."""
        x = np.asarray(x, np.float32)
        S, hc, H = x.shape[0], self.hc, self.H
        x = np.broadcast_to(x.reshape(S, -1, H), (S, hc, H))
        act, nh = self.ov.dev.view("ACT"), self.nh
        hcx = act[self.hcx[0]:self.hcx[0] + COLS * self.col].view(np.float32).reshape(COLS, hc, nh, 2, -1)
        if S == 1:  # (a column's streams in stream 0's place, [k block][stream 4][8])
            hcx[:, 0, 0, 0] = x[0].reshape(hc, COLS, -1, 8).transpose(1, 2, 0, 3).reshape(COLS, -1)
            starts = self.hcx[0] + self.col * np.arange(COLS)[:, None]
        else:
            v = np.zeros((COLS, hc, H // COLS // 8, 4 * nh, 8), np.float32)
            v[:, :, :, :S] = x.reshape(S, hc, COLS, -1, 8).transpose(2, 1, 3, 0, 4)
            hcx[:, :, :, 0] = v.reshape(COLS, hc, -1, nh, 4, 8).transpose(0, 1, 3, 2, 4, 5).reshape(COLS, hc, nh, -1)
            starts = self.hcx[0] + self.col * np.arange(COLS)[:, None] + 2 * XPAY * np.arange(hc * nh)[None, :]
        self.ov.dev.flush_at("ACT", (starts[..., None] + 64 * np.arange(XPAY // 64)).astype(np.int64))

    def _read(self, off: int, n: int) -> np.ndarray:
        dev = self.ov.dev
        dev.fetch("ACT", off, n)
        return dev.view("ACT")[off:off + n].view(np.float32).copy()

    def streams(self, S: int, i: int = -1, *, gamma: bool = False) -> np.ndarray:
        """(S, hc, hidden) fp32: the residual's streams after the step's combine i (-1: its last; ``KEEP``), or their
        x gamma (``gamma``: the next mixer's input) (copies)."""
        off = self.hcx[(i % self.nc + 1) % len(self.hcx)]
        v = self._read(off, COLS * self.col).reshape(COLS, self.hc, self.nh, 2, -1, 4, 8)
        if S == 1:  # (stream 0's place: [k block][stream 4][8])
            return np.ascontiguousarray(v[:, 0, 0, int(gamma)].transpose(2, 0, 1, 3)).reshape(1, self.hc, self.H)
        v = v[:, :, :, int(gamma)].transpose(2, 4, 1, 0, 3, 5)  # ([half][slot 4][stream][column][k block][8])
        return np.ascontiguousarray(v.reshape(-1, self.hc, self.H)[:S])

    def rank(self, S: int, m: int) -> np.ndarray:
        """(S, rank) fp32: mixer m's rank rows lo (its columns' partials summed in column order; ``KEEP``)."""
        hs = self.halves(S)  # (column c: object c; two halves: objects 2 c, 2 c + 1, its k halves of [k block][slot 8][8])
        v = self._read(self.lo[m % len(self.lo)], COLS * hs * XPAY).reshape(COLS, hs, 32 // hs, 4 * hs, 8)[:, :, :, :S]
        out = v[0].copy()
        for c in range(1, COLS):
            out += v[c]
        return np.ascontiguousarray(out.transpose(2, 0, 1, 3)).reshape(S, -1)

    def inject(self, S: int, m: int) -> np.ndarray:
        """(S, hc) fp32: mixer m's inject rows (its columns' partials summed in fp32 in column order, as the combine
        after it sums them; ``KEEP``)."""
        nh = self.nh  # ([half][column][slot 4][32])
        v = self._read(self.inj[m % len(self.inj)], nh * XPAY).reshape(nh, COLS, 4, 32).transpose(1, 0, 2, 3)
        v = v.reshape(COLS, 4 * nh, 32)[:, :S, :self.hc]
        out = v[0].copy()
        for c in range(1, COLS):
            out += v[c]
        return out

    def _x(self, seq: Sequence, c: int, off: int, n: int, dims: tuple | None = None) -> None:
        seq.fill("X", c, self.ov.dev.address("ACT", off), n, dims)

    def _streams_out(self, seq: Sequence, c: int, off: int, S: int, streams: int = 1) -> None:
        """Column c's drain of a combine's states objects from ACT's byte ``off`` on: per stream (``streams`` of them,
        2 nh XPAY apart) per half of the step its x and x gamma (XPAY apart); of S <= 2 slots each object's slots compacted
        ([k block][sp][8], sp = S: the helper's ``hcomb``) into their places of [k block][slot 4][8], the slots past them
        left as they are."""
        sp, hs = 1 << ((S > 1) + (S > 2)), self.halves(S)
        dims = None if sp == 4 else (8 * sp, self.H // COLS // 8, 32, XPAY // 4)
        n = 2 * hs * self.H // COLS * 4 * sp  # (a stream's bytes)
        if streams == 1 or hs == self.nh:  # (in a row)
            seq.drain("C", c, self.ov.dev.address("ACT", off), streams * n, dims)
        else:  # (8 slots, a step of up to 4: each stream's first half)
            seq.drain("C", c, self.ov.dev.address("ACT", off), n, dims, streams, (2 * self.nh * XPAY // 4, streams))

    def combine(self, seq: Sequence, S: int, *, first: bool = False, inj: int | None = None) -> None:
        """A combine after a block's output phase (no sync: its objects are in DDR, its block's rows in res; ``first``:
        the step's first, of its input streams): X its metadata object, INJ (``inj``: another inject object, ``inj0``),
        its column's streams; A the next mixer's gamma (the weight run's); out its column's x and x gamma per stream,
        then its partial sums."""
        dev, n, hs = self.ov.dev, len(self.hcx), self.halves(S)
        src, dst = self.hcx[self.nc % n], self.hcx[(self.nc + 1) % n]
        ps = self.ps[self.nc % len(self.ps)]
        inj = self.inj[(self.nm - 1) % len(self.inj)] if inj is None else inj
        self.nc += 1
        for c in range(COLS):
            self._x(seq, c, self.comb0 if first else self.comb, XB)
            self._x(seq, c, inj - 256, hs * XB, DIMS_OBJ if hs > 1 else None)  # (per half of the step)
            self._streams_x(seq, c, src + c * self.col, S)  # (of one slot one object, out as it lies)
        for c in range(COLS):
            if S == 1:
                seq.drain("C", c, dev.address("ACT", dst + c * self.col), 2 * XPAY)
            else:
                self._streams_out(seq, c, dst + c * self.col, S, self.hc)
            if hs > 1:  # (the two halves' partial sums: 4 slots' 512 bytes each, XPAY apart)
                seq.drain("C", c, dev.address("ACT", ps + 512 * c), 1024, (128, 2, XPAY // 4, 256))
            else:
                seq.drain("C", c, dev.address("ACT", ps + 512 * c), 512)

    def mixer(self, seq: Sequence, L: int, m: str, S: int, to: tuple[int, str]) -> None:
        """Mixer m of layer L (-1, "h": the head's) after its combine: hcd (the partial sums object, the column's x gamma
        objects; out the column's partials of the rank rows into LO, of the inject rows into INJ), hcu (the column's x
        gamma objects, filled before the hcd's sync, then LO's objects; out the mixed input) into phase ``to``'s input.
        LO holds an X object per column, its partials in the slots' lanes (more than 4 slots: two, ``hlo8``)."""
        ov = self.ov
        dev, h8, nh, hs = ov.dev, self.H // COLS, self.nh, self.halves(S)
        hcx, ps = self.hcx[self.nc % len(self.hcx)], self.ps[(self.nc - 1) % len(self.ps)]
        lo, inj = self.lo[self.nm % len(self.lo)], self.inj[self.nm % len(self.inj)]
        self.nm += 1
        seq.sync()
        for c in range(COLS):
            self._x(seq, c, self.meta[(L, f"hcd_{m}")], XB)
            self._x(seq, c, ps - 256, hs * XB, DIMS_OBJ if hs > 1 else None)  # (per half of the step)
            self._streams_x(seq, c, hcx + c * self.col + XPAY, S)
        for c in range(COLS):  # (C objects of 32 rows, slot-minor: rows 32 j .. of slot s at k blocks 4 j .. of column c's
            # object, its slot s; more than 4 slots: of its objects' [k block][slot 8][8], k blocks 16 apart)
            if hs == 1:
                seq.drain("C", c, dev.address("ACT", lo + c * XPAY), S * 128, (8, 4, 32, 8), 8, (128, 8))
            else:
                seq.drain("C", c, dev.address("ACT", lo + 2 * c * XPAY), S * 128, (8, 4, 64, 8), 8, (256, 8))
            if m != "h":  # (per half of the step: [half][column][slot 4][32])
                for h in range(hs):
                    sh = min(S - 4 * h, 4)
                    seq.drain("C", c, dev.address("ACT", inj + h * XPAY + 512 * c), sh * 128)
        for c in range(COLS):  # (the hcu's first X objects need no drain of the hcd: in before its sync)
            self._x(seq, c, self.meta[(L, f"hcu_{m}")], XB)
            self._streams_x(seq, c, hcx + c * self.col + XPAY, S)
        seq.sync()
        for c in range(COLS):
            self._x(seq, c, lo - 256, COLS * hs * XB, DIMS_OBJ)
        for c in range(COLS):
            ov.values_to(seq, c, to, e0=h8 * c, n=h8, S=S, whole=nh > 1)

    def engram(self, seq: Sequence, S: int, rows: PatchRows, *, again: Callable[[], None] | None,
               rest: Callable[[], None] | None) -> None:
        """The Engram after the combine before its layer's attention mixer: "ekv" (the step's gathered rows by the key and
        value projections, fp32 into EKV: [column][slot][key 0 .. hc - 1 | value] x H / 8), then per slot s a pass of its
        sums (the combine's partial sums of x^2, the keys, the value, x gamma (the query's and the key's norm weights
        folded) -> PSE: per column lanes b the dot of key b with x_b gamma, 4 + b the keys' sums of squares, 8 the
        value's, 9 + b the streams' totals) and its combine (the gates from PSE, the value; per stream its history
        (``patch``) and x_t under its A object: the normed row out twice into the history, x' and x' gamma' out; the
        partial sums last). The combine is two phases of half the streams each: the other cores skip a phase's X objects
        before its A objects, so the main core, which takes an A object per stream between them, gets at most two
        (``protocol``'s M_HCOMB).

        A pass is one slot's work (its metadata's M_NS 1): its fills of the states and of the partial sums start 32 s
        and 128 s bytes on (slot s's lanes at slot 0's, all that a combine of one slot reads), its drains go into slot
        s's lanes (the other slots' zero partial sums into a junk buffer), and its history is position p + s's. Each
        pass syncs before its combine, so the last pass of a step of 4 reads the row its first pass wrote (position
        p + 3's tap at p). Each combine takes the hce region's A objects: the step's weight run holds them once, so
        ``again`` pushes them for each pass after the first (after its sums' sync: the oldest A task, the pass before's,
        can complete by then) and ``rest`` the run's weights after them, after the last pass. The history transfers go
        into ``rows`` for ``patch``: (BD word index, column, stream, kind: 0 the fill, 1 and 2 the row and its mirror,
        slot)."""
        ov = self.ov
        dev, L, n = ov.dev, self.eng, len(self.hcx)
        ov.gemv_phase(seq, (L, "ekv"), S, None)
        for c in range(COLS):  # (its C objects (j, slot) of 32 fp32 -> the slots' areas)
            seq.drain("C", c, dev.address("ACT", self.ekv + self.ecol * c), S * self.eslot,
                      None if S == 1 else (32, S, self.eslot // 4, 32))
        hcx, ps = self.hcx[self.nc % n], self.ps[(self.nc - 1) % len(self.ps)]
        src, dst, psn = hcx, self.hcx[(self.nc + 1) % n], self.ps[self.nc % len(self.ps)]
        self.nc += 1
        ring = dev.address("GOBJ", self.ring)
        apart = dims_apart(2 * XPAY * self.nh)  # (the streams' objects of slot s)
        for s in range(S):
            seq.sync()
            ss = (s // 4) * XPAY + 128 * (s % 4)  # (slot s's partial sums in PS: [half][column][slot 4][32])
            for c in range(COLS):
                e = self.ekv + self.ecol * c + self.eslot * s
                for off in (self.eng_s, ps - 256 + ss, e - 256, e + self.hc * self.row - 256):
                    self._x(seq, c, off, XB)
            for c in range(COLS):
                if S == 1:
                    self._x(seq, c, hcx + c * self.col + XPAY - 256, self.hc * XB, DIMS_ONE)
                else:
                    self._x(seq, c, hcx + c * self.col + self._slot_at(0, s) + XPAY - 256, self.hc * XB, apart)
            for c in range(COLS):
                seq.drain("C", c, dev.address("ACT", self.pse + 512 * c), 512)
            seq.sync()
            if s and again is not None:
                again()
            for c in range(COLS):
                for off in (self.eng_c, self.pse - 256, self.ekv + self.ecol * c + self.eslot * s + self.hc * self.row - 256):
                    self._x(seq, c, off, XB)
            for t in range(self.hc):  # (in rounds: a stream's drains before the next one's fills; the second half's phase)
                at = 32 * t if S == 1 else self._slot_at(t, s)  # (stream t's slot s, of one slot its place in stream 0's)
                for c in range(COLS):
                    if t == self.hc // 2:
                        self._x(seq, c, self.eng_c2, XB)
                    rows.append((seq.fill("X", c, ring, XB), c, t, 0, s))
                    self._x(seq, c, src + c * self.col + at - 256, XB)
                for c in range(COLS):
                    for k in (1, 2):
                        rows.append((seq.drain("C", c, ring, self.row)[0], c, t, k, s))
                    self._streams_out(seq, c, dst + c * self.col + at, 1)
            for c in range(COLS):
                seq.drain("C", c, dev.address("ACT", psn + 512 * c + ss), 128)
                seq.drain("C", c, dev.address("ACT", self.ejunk), 384)
        if rest is not None:
            rest()

    def patch(self, words: np.ndarray, bds: np.ndarray, p: int) -> np.ndarray:
        """The history transfers ``bds`` (``engram``) of a step at position p in its transaction's words: per slot s
        (its position u = p + s), stream and column the class u mod 3's rows of positions u - 9, u - 6, u - 3 (rows
        q + R - 3 .. q + R - 1 of its 2 R, q = u / 3 mod R, R = ``rrows``, a row the mirror of the one R before it) in,
        the position's normed row out into rows q and q + R (over position u - 3 R's). A step's rows past its accepted
        ones, a rejected draft's (or all of them: a run that does not count, ``moe.mailbox``), overwrite none that the
        next step reads: that one reads back to position p - 9, a step of S slots overwrites up to position p + S - 1 -
        3 R's (R 5 for S up to 4, 8 for 8). Returns the words' byte offsets (to flush)."""
        at, c, t, kind, s = bds.T
        u, R = p + s, self.rrows
        q = u // 3 % R
        base = self.ov.dev.address("GOBJ", self.ring) + c * self.rcol + (t * 3 + u % 3) * 2 * R * self.row
        addr = base + np.select([kind == 0, kind == 1], [(q + R - 3) * self.row - 256, q * self.row], (q + R) * self.row)
        self.ov.bd_words(words, at, addr, np.where(kind == 0, XB, self.row))
        return np.concatenate([4 * at, 4 * at + 8])

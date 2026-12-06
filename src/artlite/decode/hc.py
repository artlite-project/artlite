"""Hyper-connections (HC) on the decode overlay: a residual of ``hc`` streams of the hidden size (Qwen4's 4 of 2048,
``QwenConfig.hc``), each block's input mixed from them and its output scattered back into them (llama.cpp's
``src/models/qwen4exp.cpp``).

A mixer of the residual x (hc streams x_s of H) with the norm weights gamma (hc H), the down matrix D (K hc H, rows
r + hc: the rank's and the streams' scatter weights) and the up matrix U (K r, rows hc H):

    xn_s = x_s / rms(x_s) gamma_s,  [lo | inject] = D xn / hc,  y = U silu(lo),  mixed = sum_s xn_s sigmoid(y_s) / hc

and after its block's output o: x_s += 2 sigmoid(inject_s) o. The head mixer (``output_hc``) has no scatter weights;
its mixed input is the LM head's (no output norm).

The residual lives in DDR as fp32 state objects (``decode.protocol.F_STATES``, [k block][slot 4][8], a column's
H / 8 channels of one stream each): the main cores' L1 has no room for 4 streams. Column c owns channels H / 8 c ..
of every stream (the output projections' rows of the column, ``image.column_rows``). Per mixer:

- "hcd" (the down, split K): column c reads its own channels of each stream, times gamma (the states the combine before
  wrote, fp32), mixed by the slots' 1 / rms_s (``hcoef``'s sets from the streams' partial sums), as hi + lo panels; its
  tiles hold every row of D over its own K slice (``HcImage``); its rows' partial sums go out as fp32;
- "hcu" (the up and the mix): the 8 columns' partial sums of lo as states summed, silu(lo / hc), U's rows of the
  column's channels (a block per stream), the mix into the block's input in the column's residual slice (fp32), out
  as the block's bf16 input;
- the block, its outputs into the zeroed residual slice (no norms);
- "hcc" (the combine, no tiles): the inject partials summed, x_s += 2 sigmoid(inject_s) o, x_s out, x_s gamma' (the
  next mixer's weights) out, the streams' partial sums of x_s^2 out.

Image (``HcImage``, a mixin of the model's image): per mixer m (``MIXERS``) of a layer, before its block's regions,
"hcd_<m>" (the down: the file's rows as rows of one super-block, ``TileImage.view``, hc of them a tile row,
``image.Block.cat``: a column's K permuted to [stream 0 | .. | stream hc - 1] x its channels; every column all the rows,
padded to whole tiles) and "hcu_<m>" (the up: K r as row groups of kc / r, ``image.group_rows``; a block per stream of
the column's channels, each padded to whole tiles), and after its block the data region "hcc_<m>" (the combine's A
object: per column the next mixer's gamma of its channels, fp32 [stream][H / 8]); the head's ("h") before the LM head.
"""

from typing import Any

import numpy as np

from ..operators.design import COLS
from ..overlay import Sequence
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
    M_NMIX,
    M_NQ,
    M_NR,
    M_NS,
    M_NT,
    M_NX,
    META,
    XB,
    XPAY,
)

MIXERS = {"a": "attn", "f": "ffn"}  # (a layer's mixers: before its attention / GDN block, before its FFN)
DIMS_STREAMS = (XB // 8, 2, XB // 8, 2 * XPAY // 4)  # (shim BD dims of a column's hc state objects in HCX: 2 XPAY apart)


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


def up_rows(hc: int, hidden: int, s: int) -> np.ndarray:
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


class HcImage:
    """An image's HC regions (module docstring): ``hc_mixer`` (a mixer's hcd / hcu regions), ``hc_combine`` (the data
    region of the combine after a mixer's block). The model's image holds ``cfg`` (``hidden_size``, ``hc``,
    ``hc_rank``), ``R``, ``kc``, ``tile_bytes`` and ``gguf``."""

    def hc_mixer(self, layer: int, m: str) -> None:
        """Mixer m's regions "hcd_<m>", "hcu_<m>" (the head's: layer -1, m "h")."""
        cfg, H, hc = self.cfg, self.cfg.hidden_size, self.cfg.hc
        p = hc_name(layer, m)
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
        self._add(layer, f"hcu_{m}", [(f"s{s}", (up,), group_rows(up_rows(hc, H, s), R, Gu)) for s in range(hc)],
                  cfg.hc_rank, G=Gu)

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
        return hc_name(self.layers[i + 1], "a") if i + 1 < len(self.layers) else hc_name(-1, "h")

    def hc_objects(self, layer: int, name: str) -> np.ndarray | None:
        """A data region's objects (COLS, n, tile_bytes) if it is an HC one ("hcc_<m>"), else None."""
        if not name.startswith("hcc_"):
            return None
        g = np.asarray(self.gguf.tensor(self.hc_next(layer, name[4:]) + "_norm.weight").dequantize(), np.float32)
        return gamma_objects(g.reshape(-1), self.cfg.hc, self.tile_bytes)[:, None]


class HcTransfers:
    """A model overlay's HC buffers in ACT, the HC phases' metadata objects and their transfers (module docstring).
    ``ov``: the overlay (a ``decode.model.ModelOverlay`` of an ``HcImage`` and a design of 4 slots).

    ACT holds HCX ([column][stream][x | x gamma], fp32 state objects [k block 32][slot 4][8]: x the residual's streams,
    x gamma the next mixer's input, both of the combine before), PS (the combine's partial sums: [column][slot 4][32]
    fp32, lane b the column's sum of stream b's squares; one X object's payload), INJ (the down's inject rows: [column]
    [slot 4][32], lanes b < hc), LO (the down's rank rows: [column] state objects); each with 256 bytes before it (an X
    object reads its payload's 256 bytes before). The step's first combine (``first``, M_HCOMB 2) takes the step's
    input streams from x (``write_input``) with res zeroed; the slots past the step's stay zero in x (``hcomb``).

    ``KEEP``: every combine writes HCX and PS buffers of its own and every mixer LO and INJ buffers of its own (combine
    i reads HCX i and writes HCX i + 1), so that a test reads each op's inputs and outputs after the step; otherwise
    one of each, rewritten in place (a combine reads a stream's objects before it writes them)."""

    KEEP = False

    def __init__(self, ov: Any):
        self.ov = ov
        self.hc, self.H = ov.cfg.hc, ov.cfg.hidden_size
        assert self.H // COLS * 4 * 4 == XPAY, "a column's slice of a stream for 4 slots: an X object's payload"
        self.col = 2 * self.hc * XPAY  # (HCX's bytes per column)
        self.meta: dict[tuple[int, str], int] = {}

    def plan(self) -> None:
        """The buffers' and metadata objects' offsets in ACT (the overlay's ``_take``)."""
        ov = self.ov
        take = ov._take
        nc, nm = (1 + 2 * len(ov.layers), 1 + 2 * len(ov.layers)) if self.KEEP else (1, 1)
        self.hcx = [take("ACT", 256 + COLS * self.col) + 256 for _ in range(nc + 1 if self.KEEP else 1)]
        self.ps = [take("ACT", 256 + XPAY) + 256 for _ in range(nc)]
        self.inj = [take("ACT", 256 + XPAY) + 256 for _ in range(nm)]
        self.lo = [take("ACT", 256 + COLS * XPAY) + 256 for _ in range(nm)]
        mixers = [(L, m) for L in ov.layers for m in ("a", "f")] + [(-1, "h")]
        self.meta = {(L, f"{part}_{m}"): take("ACT", XB) for L, m in mixers for part in ("hcd", "hcu")}
        self.comb = take("ACT", XB)
        self.comb0 = take("ACT", XB)
        self.nc = self.nm = 0  # (a build's combines and mixers so far: ``begin``)

    def load(self) -> None:
        """The buffers zero (ACT is flushed after: the overlay's ``load``)."""
        act = self.ov.dev.view("ACT")
        bufs = [(o, COLS * self.col) for o in self.hcx] + [(o, XPAY) for o in self.ps + self.inj]
        for off, n in bufs + [(o, COLS * XPAY) for o in self.lo]:
            act[off - 256:off + n] = 0

    def begin(self) -> None:
        """A step's build starts (its combines and mixers counted from 0)."""
        self.nc = self.nm = 0

    def meta_writes(self, S: int) -> list[tuple[int, np.ndarray]]:
        """The HC phases' metadata objects for S slots: (ACT offset, bytes) each."""
        out = [(off, self.mixer_meta(L, name, S).view(np.uint8)) for (L, name), off in self.meta.items()]
        for off, k in ((self.comb, 1), (self.comb0, 2)):
            m = np.zeros(META, np.int32)
            m[M_FLAGS], m[M_NS], m[M_NX], m[M_NT], m[M_HCOMB] = F_MAIN, S, 1 + self.hc, 1, k
            out.append((off, m.view(np.uint8)))
        return out

    def mixer_meta(self, L: int, name: str, S: int) -> np.ndarray:
        """The metadata object of a mixer's phase ``name`` (hcd_<m>: its streams' x gamma as 4 k ranges, each of
        coefficient set b = 1 / (hc rms_b) from the partial sums object, its rows fp32; hcu_<m>: the 8 columns' partials
        of the down's rank rows summed, then the hc x gamma objects of the mix)."""
        down = name.startswith("hcd")
        flags = F_HSTATES | (F_HCOEF if down else F_HMIX | F_EMITR)
        gr, = mp.groups(self.ov.image.region(L, name), flags, S, block_flags={"down": B_F32} if down else None)
        m = gr.meta.copy()
        m[M_NR], m[M_CSET] = (1, 0) if down else (COLS, -1)
        m[M_NX] = 1 + self.hc if down else COLS + self.hc  # (all its X objects: the other cores skip them)
        m[M_NQ] = m[M_NMIX] = 0
        return m

    def write_input(self, x: np.ndarray) -> None:
        """The step's input streams x (S, hc, hidden), or (S, hidden) for every stream, into HCX's x (flushed)."""
        x = np.asarray(x, np.float32)
        S, hc, H = x.shape[0], self.hc, self.H
        x = np.broadcast_to(x.reshape(S, -1, H), (S, hc, H))
        v = np.zeros((COLS, hc, H // COLS // 8, 4, 8), np.float32)
        v[:, :, :, :S] = x.reshape(S, hc, COLS, -1, 8).transpose(2, 1, 3, 0, 4)
        act = self.ov.dev.view("ACT")
        hcx = act[self.hcx[0]:self.hcx[0] + COLS * self.col].view(np.float32).reshape(COLS, hc, 2, -1)
        hcx[:, :, 0] = v.reshape(COLS, hc, -1)
        starts = self.hcx[0] + self.col * np.arange(COLS)[:, None] + 2 * XPAY * np.arange(hc)[None, :]
        self.ov.dev.flush_at("ACT", (starts[..., None] + 64 * np.arange(XPAY // 64)).astype(np.int64))

    def _read(self, off: int, n: int) -> np.ndarray:
        dev = self.ov.dev
        dev.fetch("ACT", off, n)
        return dev.view("ACT")[off:off + n].view(np.float32).copy()

    def streams(self, S: int, i: int = -1, *, gamma: bool = False) -> np.ndarray:
        """(S, hc, hidden) fp32: the residual's streams after the step's combine i (-1: its last; ``KEEP``), or their
        x gamma (``gamma``: the next mixer's input) (copies)."""
        off = self.hcx[(i % self.nc + 1) % len(self.hcx)]
        v = self._read(off, COLS * self.col).reshape(COLS, self.hc, 2, -1, 4, 8)
        return np.ascontiguousarray(v[:, :, int(gamma), :, :S].transpose(3, 1, 0, 2, 4)).reshape(S, self.hc, self.H)

    def rank(self, S: int, m: int) -> np.ndarray:
        """(S, rank) fp32: mixer m's rank rows lo (its columns' partials summed in column order; ``KEEP``)."""
        v = self._read(self.lo[m % len(self.lo)], COLS * XPAY).reshape(COLS, -1, 4, 8)[:, :, :S]
        out = v[0].copy()
        for c in range(1, COLS):
            out += v[c]
        return np.ascontiguousarray(out.transpose(1, 0, 2)).reshape(S, -1)

    def inject(self, S: int, m: int) -> np.ndarray:
        """(S, hc) fp32: mixer m's inject rows (its columns' partials summed in fp32 in column order, as the combine
        after it sums them; ``KEEP``)."""
        v = self._read(self.inj[m % len(self.inj)], XPAY).reshape(COLS, 4, 32)[:, :S, :self.hc]
        out = v[0].copy()
        for c in range(1, COLS):
            out += v[c]
        return out

    def _x(self, seq: Sequence, c: int, off: int, n: int, dims: tuple | None = None) -> None:
        seq.fill("X", c, self.ov.dev.address("ACT", off), n, dims)

    def combine(self, seq: Sequence, S: int, *, first: bool = False) -> None:
        """A combine after a block's output phase (no sync: its objects are in DDR, its block's rows in res; ``first``:
        the step's first, of its input streams): X its metadata object, INJ, its column's streams; A the next mixer's
        gamma (the weight run's); out its column's x and x gamma per stream, then its partial sums."""
        dev, n = self.ov.dev, len(self.hcx)
        src, dst = self.hcx[self.nc % n], self.hcx[(self.nc + 1) % n]
        ps, inj = self.ps[self.nc % len(self.ps)], self.inj[(self.nm - 1) % len(self.inj)]
        self.nc += 1
        for c in range(COLS):
            self._x(seq, c, self.comb0 if first else self.comb, XB)
            self._x(seq, c, inj - 256, XB)
            self._x(seq, c, src + c * self.col - 256, self.hc * XB, DIMS_STREAMS)
        for c in range(COLS):
            seq.drain("C", c, dev.address("ACT", dst + c * self.col), self.col)
            seq.drain("C", c, dev.address("ACT", ps + 512 * c), 512)

    def mixer(self, seq: Sequence, L: int, m: str, S: int, to: tuple[int, str]) -> None:
        """Mixer m of layer L (-1, "h": the head's) after its combine: hcd (the partial sums object, the column's x gamma
        objects; out the column's partials of the rank rows into LO, of the inject rows into INJ), hcu (LO's 8 objects,
        the column's x gamma objects; out the mixed input) into phase ``to``'s input."""
        ov = self.ov
        dev, h8 = ov.dev, self.H // COLS
        hcx, ps = self.hcx[self.nc % len(self.hcx)], self.ps[(self.nc - 1) % len(self.ps)]
        lo, inj = self.lo[self.nm % len(self.lo)], self.inj[self.nm % len(self.inj)]
        self.nm += 1
        seq.sync()
        for c in range(COLS):
            self._x(seq, c, self.meta[(L, f"hcd_{m}")], XB)
            self._x(seq, c, ps - 256, XB)
            self._x(seq, c, hcx + c * self.col + XPAY - 256, self.hc * XB, DIMS_STREAMS)
        for c in range(COLS):  # (C objects of 32 rows, slot-minor: rows 32 j .. of slot s at LO_c's k blocks 4 j ..)
            seq.drain("C", c, dev.address("ACT", lo + c * XPAY), S * 128, (8, 4, 32, 8), 8, (128, 8))
            if m != "h":
                seq.drain("C", c, dev.address("ACT", inj + 512 * c), S * 128)
        seq.sync()
        for c in range(COLS):
            self._x(seq, c, self.meta[(L, f"hcu_{m}")], XB)
            self._x(seq, c, lo - 256, COLS * XB, DIMS_OBJ)
            self._x(seq, c, hcx + c * self.col + XPAY - 256, self.hc * XB, DIMS_STREAMS)
        for c in range(COLS):
            ov._values_to(seq, c, to, e0=h8 * c, n=h8, S=S)

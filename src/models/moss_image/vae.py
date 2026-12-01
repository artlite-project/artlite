"""MOSS-Image's VAE decoder (diffusers' ``AutoencoderKLFlux2``) on the vision overlay: one dispatch.

The decoder is FLUX.2's small one, the visual half of ``blur`` / ``vae``: the pipeline's latents of 128 channels at
H / 16, the 2 x 2 patch unpacked to the decoder's 32 channels at H / 8 (on the host: the BatchNorm's statistics undone
first), ``post_quant_conv`` (32 -> 32) folded into ``conv_in`` (32 -> 384), the middle block (two resnets around a
single-head attention on the 64 x 64 pixels), four up blocks of three resnets (384, 384, 192, 96 channels) with a 2 x 2
nearest upsampling + 3 x 3 conv between them, GroupNorm(32) + SiLU and ``conv_out`` (96 -> 3). The levels are Stable
Diffusion 1.x's x 0.5 decoder's (``models.sd15.vae``: 64 / 128 / 256 / 512 px, the two images the image's halves) — the
template this file follows — with FLUX.2's channels and 32 latent channels; SD 1.x has no SDXL to copy.

Channels (``Chans``: the layout's C channels in whole 80-channel passes per producing core row, the GroupNorm groups of
C / 32 channels of 16-group record windows) and the pads they cost (the overlay's GroupNorm wants >= 4 channels a group
(8-channel blocks span <= 2 groups, 16 <= 4) and <= 16 groups per core's pass):

- 384 (conv_in's, the middle block, up blocks 0 / 1): 4 slices of 96 real, padded to 160: P 640, 1.67 x the MACs and
  the weight rows (the padding rows / channels zero: the values in the C tiles and the panels are zero, so a padded
  conv adds zeros), as SD 1.x's 512 / 4 = 128 -> 160.
- 192 (up block 2's after its first resnet): 4 slices of 48, padded to 80: P 320, 1.67 x.
- 96 (up block 3, conv_norm_out, conv_out's input): a **128-channel layout**, 32 groups of 3 real channels and a zero
  one after each (the decoder's channels at 4 g + r, r < 3). The zero does not change a group's sums and
  ``norm``'s tokens are 3/4 of the image's, so mean = S1 / (4 3T / 4) = S1 / (3T) and rstd likewise: the GroupNorm is
  exact. The convs' weights are zero at the pad channels and the apply's gamma / beta too (SiLU(0) = 0), so the pads
  stay zero. 2 slices of 64 real, padded to 80: P 160 (1.67 x the MACs), ``tsplit`` 2 (two core rows a slice, half the
  tiles each).
- conv_out's 3: one slice (``tsplit`` 4).

MACs per image (decoder channels): 64 px 10 convs of 384 -> 54 G, 128 px 7 (6 + the upsampler) -> 152 G, 256 px 7
(384 -> 192, 192, 192, and the upsampler) -> 37 G, 512 px 7 (192 -> 96, 96, 96, conv_out) -> 244 G, the attention
4096 x 4096 x 384 = 26 G on the d-512 kernel (the 384 channels zero-padded to 512: the pad d-blocks' dot products and
V^T's are zero, so the scores and the output are the same) -> about 0.5 T real, 1.0-1.1 T with the pads.

The 1024 x 1024 image is the same decoder one level up (``CHAINS`` 1024: 128 / 256 / 512 / 1024 px): its convs are
4 x the 512 image's MACs (about 2 T real, 4.7-5 T with the pads) and its mid attention runs over 16384 keys, 16 x
(about 0.2 T real). Its 512 and 1024 levels' bands are quarter rows (``gb`` 8 / 16): the 512 image's half-row bands
(the 384-channel up block 1's C tiles) would be 506.9 KB, past the memtile's 510 KB - 32 KB.

The mid attention: the overlay's single-head d-512 attention (``core``'s attn512, role v; ``Attention512``) on the
384 channels zero-padded to 512 — SD 1.x's mid attention verbatim, the queries' scale log2 e / sqrt 384.

The latents' image (``VImage`` 64 channels): the host writes the decoder's 32 channels, a channel of ones and zeros:
``post_quant_conv``'s bias through ``conv_in``'s taps is a ones channel (zero past the image's edges, as
``post_quant_conv``'s output is not padded: ``conv_in`` pads with zeros); the 32 latents' weights are ``conv_in``
composed with ``post_quant_conv`` (``latent_conv_in``, computed at every load). No scaling factor: FLUX.2's VAE has
none (``config.json`` without ``scaling_factor``).

The decode is one dispatch (``Decoder``): the pipeline's latents (1, 128, H / 16, W / 16) -> the image (1, 3, H, W) of 512 or 1024 px (a level set the latents' size picks: 64 -> 512, 128 -> 1024).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from ml_dtypes import bfloat16

from artlite.operators.design import COLS
from artlite.overlay import Transaction
from artlite.vision import core as K
from artlite.vision import design as D
from artlite.vision import layout as L
from artlite.vision.builder import Builder
from artlite.vision.device import VisionDevice
from artlite.vision.layers import DTensor, Tensor, alloc, free, silu_words
from artlite.vision.levels import ImageLevel
from artlite.vision.ops import Apply, ConvSpec, Gemm
from artlite.vision.program import Program
from artlite.vision.seq import ColOps, MemTask, RowOps
from artlite.vision.weights import Wt, computed, flat, take, values

L64, L128, L256, L512 = (ImageLevel(64, 4, True), ImageLevel(128, 16, True), ImageLevel(256, 64, True),
                         ImageLevel(512, 128, True))
# (The 1024 x 1024 decoder's levels are one step up (128 / 256 / 512 / 1024). Its 512 and 1024 levels' bands are quarter
# rows (16 / 8 groups) rather than the 512 x 512 decoder's half rows: the 384-channel up block 1's C tiles at 512 (8
# passes of 80 stored channels, 4 tiles a band) are 506,880 B, past the memtile's (510 KB - 32 KB) 489,472 B with any
# input fill; the quarter row's 2 tiles are 253,440 B (and the upsampler's 192-channel input 124,416 B). At 1024 the
# half row's 8 tiles exceed it too (327,680 B a C tile, plus the upsampler's 192-channel fill of 373,248 B); a quarter
# row (16 groups, 4 tiles) is the 512 x 512 decoder's band (256 tokens).)
L512Q = ImageLevel(512, 256, True)
L1024 = ImageLevel(1024, 512, True)
LEVELS = {**{lv.H: lv for lv in (L64, L128, L256, L512)}, 1024: L1024}
CHAINS = {512: {lv.H: lv for lv in (L64, L128, L256, L512)},
          1024: {lv.H: lv for lv in (L128, L256, L512Q, L1024)}}  # (a decoder's levels, by the image's px)
APPLY_ROWS = (0, 1, 2, 3)
EPS = 1e-6  # (the decoder's GroupNorm epsilon: resnet_eps / the mid attention's; diffusers' Decoder)
SCALE = 1.0  # (no scaling factor: FLUX.2's VAE)
LATENT = 32  # (the decoder's latent channels: the pipeline's 128 unpacked 2 x 2)
CONV_IN_CH = 64  # (conv_in's input: the 32 latents, a ones channel, zeros; a multiple of 64: a conv's chunks)
UP = (384, 384, 384, 192, 96)  # (the up blocks' channels: out of block i, i 0..3, and the last block's 96)
DECODER_CHANNELS = (384, 192, 96)  # (the decoder's block_out_channels reversed; conv_in's 384 the first)


def layout(C: int) -> int:
    """The layout's channels of a decoder level of C channels: 128 for 96 (32 groups of 3 real + a zero; the GroupNorm's
    groups of 4: ``norm``'s tokens make the sums exact), else C."""
    return 128 if C == 96 else C


def layout_model(C: int) -> np.ndarray:
    """Each layout channel's decoder channel (-1: the 96-channel level's zero pads)."""
    n = layout(C)
    if n == 128 and C == 96:
        l = np.arange(n)
        return np.where(l % 4 < 3, 3 * (l // 4) + l % 4, -1)
    return np.arange(n)


@dataclass(frozen=True)
class Chans:
    """The layout's C channels in ``slices`` slices (a producing core row's each), each padded to whole 80-channel
    passes (``per`` real, ``pslice`` stored) at ``stride`` (16 GroupNorm groups) in the statistics' channel space.
    ``model``: each layout channel's decoder channel (-1: a pad of the decoder's own (the 96-channel level's zeros, the
    512-channel attention's past 384))."""

    C: int
    slices: int = 4
    model: np.ndarray | None = None

    @property
    def per(self) -> int:
        return self.C // self.slices

    @property
    def pslice(self) -> int:
        return -(-self.per // 80) * 80

    @property
    def P(self) -> int:  # (the stored channels)
        return self.slices * self.pslice

    @property
    def gsize(self) -> int:
        return self.C // 32

    @property
    def stride(self) -> int:
        return 16 * self.gsize

    def m(self) -> np.ndarray:
        """Each layout channel's decoder channel (-1: a pad)."""
        return self.model if self.model is not None else np.arange(self.C)

    def phys(self) -> np.ndarray:
        """Each layout channel's stored index."""
        c = np.arange(self.C)
        return c // self.per * self.pslice + c % self.per

    def index(self) -> np.ndarray:
        """Each stored channel's layout channel (-1: a slice's pad)."""
        idx = np.full(self.P, -1, np.int64)
        idx[self.phys()] = np.arange(self.C)
        return idx

    def pad(self, v: Wt | np.ndarray, dim: int = 0) -> Wt | np.ndarray:
        """The layout's C channels (a decoder tensor's) -> P: zeros at the pads of both kinds (a slice's, and the
        96-channel level's zeros)."""
        return take(v, self.rows(dim), dim)

    def rows(self, dim: int = 0) -> np.ndarray:
        """Each stored channel's decoder channel (-1: a pad), the index ``pad`` takes along dim."""
        l = self.index()
        m = self.m()
        return np.where(l >= 0, m[np.maximum(l, 0)], -1)

    def cols(self) -> np.ndarray:
        """Each layout channel's decoder channel (-1: a pad): the index a conv's input columns take."""
        return self.m()

    def stored_cols(self) -> np.ndarray:
        """Each stored channel's decoder channel: the index a 1x1 conv of stored panels takes along the channels."""
        return self.rows(1)

    def unpad(self, v: np.ndarray) -> np.ndarray:
        """P stored channels -> the layout's C."""
        return v[..., self.phys()]

    def real(self, v: np.ndarray) -> np.ndarray:
        """P stored channels -> the decoder's channels (the 96-channel level's zeros dropped)."""
        r = np.flatnonzero(self.m() >= 0)
        return v[..., self.phys()[r]]

    def tokens(self, lv: ImageLevel) -> int:
        """The GroupNorm's ``tokens`` of a level: the image's, 3/4 of it for the 96-channel level (a group of 4 channels
        counts 3: mean = S1 / (4 3T / 4) = S1 / (3 T))."""
        return lv.H ** 2 * (int((self.m() >= 0).sum()) // 32) // self.gsize if self.gsize else lv.H ** 2

    def kb_runs(self) -> list[tuple[int, int, int]]:
        """Per slice (its first stored kb, its first real kb, its real kbs)."""
        return [(s * self.pslice // 8, s * self.per // 8, self.per // 8) for s in range(self.slices)]


def chans(C: int, *, pad_to: int = 0) -> Chans:
    """The decoder's layout of C channels: 96 in the 128-channel layout's two slices (64 each: 32 groups of 3 channels
    and a zero), 384 / 192 in four; pad_to: the layout's count a few channels are zero-padded into (the mid attention's
    384 in 512)."""
    n = pad_to or layout(C)
    slices = 1 if n < 8 else 2 if n == 128 and C == 96 else 4
    if pad_to:  # (C channels, then zeros)
        m = np.where(np.arange(n) < C, np.arange(n), -1)
    elif n == 128 and C == 96:
        l = np.arange(n)
        m = np.where(l % 4 < 3, 3 * (l // 4) + l % 4, -1)
    else:
        m = np.arange(n)
    return Chans(n, slices, m)


def kind(lv: ImageLevel) -> str:
    return "rc" if lv.Lg == 4 else "il" if lv.Lg == 8 else "wide"


def gb(lv: ImageLevel) -> int:
    """A wide level's band: its groups of a row (16: 512 px, 1024 px's quarter row; 8: 256 px)."""
    assert kind(lv) == "wide" and lv.R * lv.Lg % lv.nb == 0, (lv.H, lv.nb)
    return lv.R * lv.Lg // lv.nb


def nrow(lv: ImageLevel) -> int:
    """A wide level's bands of a row (2: half rows, 4: the 1024 px level's quarter ones)."""
    assert lv.Lg % gb(lv) == 0, (lv.H, gb(lv))
    return lv.Lg // gb(lv)


def order(lv: ImageLevel) -> list[int]:
    """A row's groups in their storage order."""
    IL = _IL  # (the 64 x 64 level's groups' order: il is [g0 g1 | g2 g3] of a row's 8 groups)
    return list(IL) if lv.Lg == 8 else list(range(lv.Lg))


def _il_order() -> list[int]:
    """The il storage order of a row's 8 groups: ``IL`` of ``models.sd15`` (rows [even groups | odd ones])."""
    return [0, 2, 4, 6, 1, 3, 5, 7]


_IL = _il_order()


def tokens(x: np.ndarray, lv: ImageLevel) -> np.ndarray:
    """(1, C, H, H) -> per column its tokens (COLS, R 16 Lg, C): column c's rows c R .., token panel (row, group in the
    storage order, half), lane j = pixel half H / 2 + g + Lg j."""
    x = np.asarray(x, np.float32)
    C = x.shape[1]
    v = x.reshape(C, COLS, lv.R, 2, 8, lv.Lg)[..., order(lv)]  # C c row half j g
    return v.transpose(1, 2, 5, 3, 4, 0).reshape(COLS, lv.R * lv.Lg * 16, C)


def from_tokens(y: np.ndarray, lv: ImageLevel) -> np.ndarray:
    C = y.shape[-1]
    v = y.reshape(COLS, lv.R, lv.Lg, 2, 8, C).transpose(5, 0, 1, 3, 4, 2)  # C c row half j g
    return v[..., [order(lv).index(g) for g in range(lv.Lg)]].reshape(1, C, lv.H, lv.H)


@dataclass
class VImage:
    """A level's conv input in DDR (image ``name``): per column [kb][row R][the row's token panels] of C layout
    channels; wide rows as positions of 2 panels [its last group, groups 0 .. G - 1, its group 0] (the windows' edges).
    The pads of a slice's stored layout are the image's rows of kbs never written (zero); the 96-channel level's are
    conv inputs like any channel (the weights' columns zero)."""

    C: int
    name: str
    lv: ImageLevel

    @property
    def rowp(self) -> int:  # (a row's panels of a kb)
        return 2 * (self.lv.Lg + 2) if kind(self.lv) == "wide" else 2 * self.lv.Lg

    @property
    def colbytes(self) -> int:
        return self.C // 8 * self.lv.R * self.rowp * L.PANEL

    def base(self, bd: Builder) -> int:
        return bd.ddr(self.name, COLS * self.colbytes + 4096)  # (a wide window reads up to 2 positions past a row)

    def _drain(self, t: Tensor, ch: Chans | None, src_off: int, n_words: int, src_step: int, dst: int, dst_n0: int,
               dst_s1: int, nrun: int = 1) -> list[MemTask]:
        """A drain of t's real kbs (``ch``: t's slices; None: every kb is real): per real kb ``nrun`` strips of n_words
        from t's word src_off + src_step k, into DDR from dst (strips of dst_n0 words dst_s1 apart, the real kbs one
        image kb apart)."""
        kbw, ikb = t.np * 18, self.lv.R * self.rowp * 18  # (words: t's kb, the image's kb)
        ns, pk, nk = (ch.slices, ch.pslice // 8, ch.per // 8) if ch is not None else (1, 0, t.C // 8)
        dims = [(n_words, 1)] + ([(nrun, src_step)] if nrun > 1 else []) + [(nk, kbw)] + ([(0 if nrun > 1 else ns, pk * kbw)]
                                                                                           if ns > 1 else [])
        return [MemTask([{"addr": t.addr + 4 * src_off, "nwords": ns * nk * nrun * n_words, "dims": dims}],
                        ddr=(dst, 4 * ns * nk * nrun * n_words, (dst_n0, nrun * n_words // dst_n0, dst_s1, ikb)))]

    def store(self, bd: Builder, b: int, t: Tensor, ch: Chans | None = None) -> None:
        """Band b's panels t ([kb][band token panels], the stored channels ``ch``) into its rows (wide: its half row and
        the other end's edge position), drained with the next op (t's bytes released after it)."""
        base, lv = self.base(bd), self.lv
        bd.written(self.name)
        rp = self.rowp * 18  # (words: a row of a kb)
        cols = {}
        for c in range(COLS):
            col = base + c * self.colbytes
            if kind(lv) != "wide":
                rb = lv.R // lv.nb
                drains = self._drain(t, ch, 0, rb * rp, 0, col + 4 * rb * b * rp, rb * rp, rb * rp)
            else:
                nr, g2 = nrow(lv), gb(lv)
                r, h = divmod(b, nr)
                row = col + 4 * r * rp
                drains = self._drain(t, ch, 0, g2 * 36, 0, row + 4 * 36 * (1 + h * g2), g2 * 36, g2 * 36)
                if h == 0:  # (group 0 -> the row's last position)
                    drains += self._drain(t, ch, 0, 36, 0, row + 4 * 36 * (lv.Lg + 1), 36, 36)
                if h == nr - 1:  # (the band's last group -> the row's position 0)
                    drains += self._drain(t, ch, (g2 - 1) * 36, 36, 0, row, 36, 36)
            cols[c] = ColOps(drains=drains)
        bd.defer(cols, release=[(t.addr, t.size or t.nbytes)])

    def store_up(self, bd: Builder, b: int, t: Tensor, src: ImageLevel, ch: Chans | None = None) -> None:
        """Nearest 2x of band b of level src's panels t into this level's rows: src row y -> rows 2 y, 2 y + 1,
        group g -> groups 2 g, 2 g + 1 (the storage orders: rc -> il, il -> wide, wide -> wide; wide: the edge
        positions too), drained with the next op (t's bytes released after it)."""
        base, lv = self.base(bd), self.lv
        bd.written(self.name)
        rp = self.rowp * 18
        cols = {}
        for c in range(COLS):
            col, drains = base + c * self.colbytes, []
            if kind(src) == "rc":  # (a band's 2 rows of 4 groups -> il rows [g0 .. g3 | g0 .. g3] of 8 panels each)
                assert kind(lv) == "il"
                for j in range(2):
                    for f in range(2):
                        y2 = 2 * (2 * b + j) + f
                        for e in range(2):
                            drains += self._drain(t, ch, j * 144, 144, 0, col + 4 * (y2 * rp + e * 144), 144, 144)
            elif kind(src) == "il":  # (a row of 8 groups in il order -> wide rows: groups 2 g + e at positions 1 + 2 g + e)
                assert kind(lv) == "wide" and lv.Lg == 16
                for f in range(2):
                    row = col + 4 * (2 * b + f) * rp
                    for e in range(2):  # (t's groups in natural order: il positions a + 4 b of g = 2 a + b)
                        for a in range(2):
                            drains += self._drain(t, ch, 36 * 4 * a, 36, 36, row + 4 * 36 * (1 + 2 * a + e), 36, 144,
                                                  nrun=4)
                    drains += self._drain(t, ch, 36 * _IL.index(7), 36, 0, row, 36, 36)  # (group 15 <- 7 at position 0)
                    drains += self._drain(t, ch, 0, 36, 0, row + 4 * 36 * (lv.Lg + 1), 36, 36)  # (group 0 at the end)
            else:  # (a band of gb(src) groups -> 2 rows' groups 2 g + e)
                assert kind(lv) == "wide" and lv.Lg == 2 * src.Lg
                ns, g2 = nrow(src), gb(src)
                r, h = divmod(b, ns)
                for f in range(2):
                    row = col + 4 * (2 * r + f) * rp
                    for e in range(2):
                        drains += self._drain(t, ch, 0, 36, 36, row + 4 * 36 * (1 + 2 * h * g2 + e), 36, 72, nrun=g2)
                    if h == 0:  # (group 0 <- the band's first at the last position)
                        drains += self._drain(t, ch, 0, 36, 0, row + 4 * 36 * (lv.Lg + 1), 36, 36)
                    if h == ns - 1:  # (the last group <- the band's last at position 0)
                        drains += self._drain(t, ch, (g2 - 1) * 36, 36, 0, row, 36, 36)
            cols[c] = ColOps(drains=drains)
        bd.defer(cols, release=[(t.addr, t.size or t.nbytes)])

    def fill(self, bd: Builder, lo: int, hi: int, p0: int, npos: int, c0: int, n: int) -> tuple[Tensor, dict]:
        """Channels [c0, c0 + n) of rows [lo, hi) of every column (rows past the column's: the west column's last, the
        east column's first; zeros past the image), positions [p0, p0 + npos) of each (wide; else the whole rows), as
        memtile panels [kb][row][position]: the tensor and its fills (per column)."""
        R, nkb = self.lv.R, n // 8
        assert -1 <= lo and hi <= R + 1
        bd.reading(self.name)  # (first: the deferred drains pushed, their bytes released)
        nr = hi - lo
        x = alloc(bd, self.lv, n, "pn", pnp=2 * npos * nr, exact=True)
        rp = self.rowp * 18
        base = bd.npu.address(self.name) + c0 // 8 * R * rp * 4 + 4 * 36 * p0
        zero = bd.zeros(nkb * nr * npos * 144)
        kbx, kbs, pw = 2 * npos * nr * 18, R * rp, npos * 36  # (words: x's kb, the image's kb, a row's positions)

        def task(at: int, k: int, src: int, s1: int, s2: int) -> MemTask:  # (k rows to x's row at)
            return MemTask([{"addr": x.addr + 4 * at * pw, "nwords": nkb * k * pw, "dims": [(pw, 1), (k, pw), (nkb, kbx)]}],
                           ddr=(src, 4 * nkb * k * pw, (pw, k, s1, s2)))
        cols = {}
        for c in range(COLS):
            col, fills = base + c * self.colbytes, []
            if lo < 0:
                fills.append(task(0, 1, zero, pw, pw) if c == 0 else task(0, 1, col - self.colbytes + 4 * (R - 1) * rp, rp, kbs))
            if hi > R:
                fills.append(task(nr - 1, 1, zero, pw, pw) if c == COLS - 1 else task(nr - 1, 1, col + self.colbytes, rp, kbs))
            a, z = max(lo, 0), min(hi, R)
            fills.append(task(a - lo, z - a, col + 4 * a * rp, rp, kbs))
            cols[c] = ColOps(fills=fills)
        return x, cols

    def fill_bytes(self, n: int) -> int:
        """Memtile bytes of a band's conv input of n channels (``rows``)."""
        lv = self.lv
        if kind(lv) == "wide":
            return n // 8 * 3 * 2 * (gb(lv) + 4) * L.PANEL
        return n // 8 * (lv.R // lv.nb + 2) * self.rowp * L.PANEL

    def rows(self, bd: Builder, b: int, c0: int = 0, n: int | None = None) -> tuple[Tensor, dict, dict]:
        """Band b's conv input (channels [c0, c0 + n)): its rows and the halo rows (wide: the half row's window of
        Lg / 2 + 4 positions); returns it with its Gemm keywords and its fills."""
        n, lv = n or self.C - c0, self.lv
        if kind(lv) == "wide":
            nr, g2 = nrow(lv), gb(lv)
            r, h = divmod(b, nr)
            npos = g2 + 4  # (a band's window and its two halo groups)
            x, cols = self.fill(bd, r - 1, r + 2, h * g2, npos, c0, n)
            wide = "fm" if h == 0 else "ml" if h == nr - 1 else "mm"  # (the row's edges' lane-shifted neighbours)
            return x, {"Lg": 4, "rc": 3, "r0": 1, "wide": wide, "wpos": npos}, cols
        rb = lv.R // lv.nb
        x, cols = self.fill(bd, rb * b - 1, rb * b + rb + 1, 0, self.rowp // 2, c0, n)
        if kind(lv) == "il":
            return x, {"Lg": 8, "rc": rb + 2, "r0": 1, "il": True}, cols
        return x, {"Lg": 4, "rc": rb + 2, "r0": 1}, cols


def image_bytes(img: VImage, x: np.ndarray) -> np.ndarray:
    """The host's x (1, C, H, H) as img's DDR image (a model's input; tests)."""
    lv = img.lv
    t = tokens(x, lv)
    if kind(lv) == "wide":  # (the rows' positions: [the last group, groups 0 .. G - 1, group 0])
        t = t.reshape(COLS, lv.R, lv.Lg, 16, -1)
        t = np.concatenate([t[:, :, -1:], t, t[:, :, :1]], 2).reshape(COLS, -1, x.shape[1])
    return np.concatenate([L.panels(t[c]) for c in range(COLS)])


def write(bd: Builder, img: VImage, x: np.ndarray) -> None:
    img.base(bd)
    bd.npu.write(img.name, image_bytes(img, x))


def fetch(bd: Builder, x: DTensor, b: int) -> tuple[Tensor, dict]:
    """Band b of x in the memtile (allocated after the pending drains of an image written since the last sync are
    pushed): the tensor and its fills (per column), for a separate op or merged into the op before its use."""
    bd.reading(x.band(b))
    t = alloc(bd, x.lv, x.C, x.kind)
    base = bd.npu.address(x.band(b))
    t.rec = x.rec
    return t, {c: ColOps(fills=[MemTask([{"addr": t.addr, "nwords": t.nbytes // 4}], ddr=(base + c * x.nbytes, t.nbytes,
                                                                                         None))]) for c in range(COLS)}


def load(bd: Builder, x: DTensor, b: int) -> Tensor:
    """Band b of x in the memtile (an op of its fills)."""
    t, cols = fetch(bd, x, b)
    bd.op(cols, {})
    return t


def stf(b: int, nb: int) -> int:
    """C_STF of band b of nb: one GroupNorm record per core over a layer's bands."""
    return (K.ST_KEEP if b else 0) | (K.ST_HOLD if b < nb - 1 else 0)


def prefetch(bd: Builder, get: Callable[[], tuple]) -> tuple | None:
    """get()'s tensors and fills where the memtile holds them beside the current op's (None: it does not)."""
    free_before = list(bd.mem.free)
    try:
        return get()
    except MemoryError:
        bd.mem.free = free_before
        return None


def conv(bd: Builder, x: Tensor, kw: dict, w: np.ndarray, b: np.ndarray | None, *, ch: Chans, name: str,
         band: int, nb: int, out: Tensor, acc: bool = False, rec: int = 0, extra: dict | None = None) -> None:
    """A 3x3 conv (padding 1) of the input rows x (``VImage.rows``: their Gemm keywords kw; w: (P, C, 3, 3), its output
    rows stored as ``ch``: the same tensor for a layer's bands, C the input's layout channels) for band ``band`` of nb
    into out's C tiles (acc: + out, a residual or the partial sums); rec: GroupNorm records of the output there (one
    over the layer's bands: ``stf``); extra: fills merged into its op (the next band's inputs)."""
    g = {"m": 64, "ntile": x.lv.ntile, "K": w.shape[1], "N": ch.P, "x": x.addr, "y": out.addr, "out": "bf16", "x_np": x.np,
         "conv": ConvSpec(stride=1, R=1, zero=bd.zero, joined=True, **kw), "res": out.addr if acc else None,
         "ch_step": ch.stride, "ch_real": ch.per, "tsplit": 4 // ch.slices}
    if rec:
        g.update(stats="gn", rec=rec, gsize=ch.gsize, stf=stf(band, nb))
    bd.gemm(Gemm(**g), w, b, name=f"{name}.{kw.get('wide', '')}{g.get('stf', '')}", wname=f"{name}.w", extra=extra)


def norm(bd: Builder, x: DTensor, gamma: np.ndarray, beta: np.ndarray, *, ch: Chans, name: str, eps: float,
         silu: bool = True) -> VImage:
    """GroupNorm (+ SiLU) of x (its stored channels ``ch``, its records) into a VImage of the layout's channels, band by
    band: an apply on every core row (one slice each: a record window), the halves' statistics joined (gamma, beta:
    the decoder's channels'); the next band's load merged into an apply where the memtile holds both."""
    lv = x.lv
    img = VImage(ch.C, name, lv)
    g, bt = ch.pad(gamma), ch.pad(beta)
    def inputs(b: int) -> tuple:  # (band b's input, its fills, its output)
        xb, cols = fetch(bd, x, b)
        return xb, cols, alloc(bd, lv, ch.P, "pn")
    nxt = None
    for b in range(lv.nb):
        xb, _, t = nxt if nxt else (load(bd, x, b), None, None)
        t = t or alloc(bd, lv, ch.P, "pn")
        if silu:
            bd.table("silu", silu_words(), rows=APPLY_ROWS)
        nxt = prefetch(bd, lambda b=b: inputs(b + 1)) if b + 1 < lv.nb else None
        ap = Apply(m=64, nblk=ch.pslice // 80, mode="gnsilu" if silu else "gn", x=xb.addr, y=t.addr, ntile=lv.ntile,
                   y_np=t.np, gsize=ch.gsize, ch_step=ch.stride, tokens=ch.tokens(lv), eps=eps, rows=APPLY_ROWS[:ch.slices],
                   join=True, nreal=ch.per)
        bd.apply(ap, g, bt, name=name + ".a", records=xb.rec, extra=nxt[1] if nxt else None)
        free(bd, xb)
        img.store(bd, b, t, ch)
    return img


def records(bd: Builder, rec: int, *, ch: Chans, name: str) -> list:
    """A layer's GroupNorm records (``conv``'s rec: one per core over its bands) drained to DDR."""
    r = bd.records(rec, name=name, ch_off=0, nr=ch.stride, gsize=ch.gsize)
    r.split = 4 // ch.slices
    return [r]


def conv_layer(bd: Builder, img: VImage, w: np.ndarray, b: np.ndarray | None, *, ch: Chans, name: str,
               res: DTensor | None = None, stats: bool = True) -> DTensor:
    """A 3x3 conv of every band of img (w, b: the decoder's (N, C, 3, 3), (N,); + res: its band in place) -> a DTensor
    of the stored channels ``ch`` with records for its norm. K in parts where a band's input and output do not fit the
    memtile together (the partial sums in the output's C tiles); a conv's op takes the next one's input rows (and
    residual) where the memtile holds them too."""
    lv = img.lv
    K = w.shape[1]  # (the decoder's input channels)
    if img.C != K:  # (the 96-channel level's input: the layout's 128 channels, the pad columns zero)
        w = take(w, layout_model(K), 1)
        K = w.shape[1]  # (the layout's)
    wp = ch.pad(w)  # (the output's stored rows; the input columns the input layout's channels
    kp = K
    while img.fill_bytes(kp) + lv.ct(ch.P) > D.HEAP - 32768:
        kp //= 2
    assert kp % 64 == 0 and K % kp == 0, (K, kp)
    bp = ch.pad(b) if b is not None else None
    parts = [(c0, wp[:, c0:c0 + kp]) for c0 in range(0, K, kp)]
    out = DTensor(lv, ch.P, name, rec=[])
    rec = bd.mem.alloc(4 * D.OCH, top=True) if stats else 0
    steps = [(band, k) for band in range(lv.nb) for k in range(len(parts))]

    def inputs(i: int, out: bool) -> tuple:  # (step i's input rows, their Gemm keywords, where ``out`` its output
        # (part 0: its residual band, or a new one), the fills)
        band, k = steps[i]
        x, kw, cols = img.rows(bd, band, parts[k][0], kp)
        if not out or k:
            return x, kw, None, cols
        if res is None:
            return x, kw, alloc(bd, lv, ch.P), cols
        r, rc = fetch(bd, res, band)
        return x, kw, r, bd.merge(cols, rc)
    nxt, o = None, None
    for i, (band, k) in enumerate(steps):
        if nxt is None:  # (its op takes the drains pending: their bytes released before the output's allocation)
            nxt = inputs(i, False)
            bd.op(nxt[3], {})
        x, kw, r, _ = nxt
        if k == 0:
            o = r or (load(bd, res, band) if res is not None else alloc(bd, lv, ch.P))
        nxt = prefetch(bd, lambda i=i: inputs(i + 1, True)) if i + 1 < len(steps) else None
        last = k == len(parts) - 1
        conv(bd, x, kw, parts[k][1], bp if k == 0 else None, ch=ch, name=f"{name}.k{k}", band=band, nb=lv.nb, out=o,
             acc=bool(k) or res is not None, rec=rec if last else 0, extra=nxt[3] if nxt else None)
        free(bd, x)
        if last:
            out.store(bd, band, o)
    if stats:
        out.rec = records(bd, rec, ch=ch, name=name + ".rec")
    return out


def dtensor_bytes(t: DTensor, x: np.ndarray, ch: Chans) -> np.ndarray:
    """The host's x (1, C, H, H) as t's bands' DDR images ([band][col][80-channel block][tile][``layout.ct_bytes``]: C
    tiles of the stored channels ``ch``)."""
    lv, P, ct = t.lv, ch.P, L.ct_bytes(64)
    xt = ch.pad(np.asarray(tokens(x, lv), np.float32).transpose(2, 0, 1)).transpose(1, 2, 0)  # (COLS, tokens, P)
    v = xt.reshape(COLS, lv.nb, lv.ntile, 8, 8, P // 80, 10, 8).transpose(1, 0, 5, 2, 3, 6, 4, 7)  # band col cb80 t rb cb tok ch
    out = np.zeros((lv.nb, COLS, P // 80, lv.ntile, ct), np.uint8)
    out[..., :64 * 160] = v.astype(bfloat16).reshape(lv.nb, COLS, P // 80, lv.ntile, -1).view(np.uint8)
    return out.reshape(lv.nb, -1)


def write_dtensor(bd: Builder, t: DTensor, x: np.ndarray, ch: Chans) -> None:
    for b, v in enumerate(dtensor_bytes(t, x, ch)):
        bd.image(t.band(b), v)


def dtensor_values(npu: VisionDevice, t: DTensor) -> np.ndarray:
    """t's stored channels as (COLS, the level's tokens, P) fp32 (the C tiles' bytes read back)."""
    lv, P, ct = t.lv, t.C, L.ct_bytes(64)
    raw = np.stack([npu.read(t.band(b), COLS * t.nbytes) for b in range(lv.nb)]).reshape(lv.nb, COLS, P // 80, lv.ntile, ct)
    v = np.ascontiguousarray(raw[..., :64 * 160]).view(bfloat16)
    y = v.reshape(lv.nb, COLS, P // 80, lv.ntile, 8, 10, 8, 8).transpose(1, 0, 3, 4, 6, 2, 5, 7)  # col band t rb tok cb80 cb ch
    return y.astype(np.float32).reshape(COLS, -1, P)


def read_dtensor(npu: VisionDevice, t: DTensor, ch: Chans) -> np.ndarray:
    """t's stored channels as (1, P, H, H)."""
    return from_tokens(dtensor_values(npu, t), t.lv)


def read_model(npu: VisionDevice, t: DTensor, ch: Chans) -> np.ndarray:
    """t's decoder channels as (1, C, H, H) (the 96-channel level's zeros dropped)."""
    r = np.flatnonzero(ch.m() >= 0)
    return from_tokens(dtensor_values(npu, t)[..., ch.phys()[r]], t.lv)


def with_stats(bd: Builder, x: DTensor, ch: Chans, *, name: str) -> None:
    """x's GroupNorm records (a copy op per band: K 0, x as the residual), for a DTensor written by the host."""
    lv = x.lv
    rec = bd.mem.alloc(4 * D.OCH, top=True)
    for b in range(lv.nb):
        xb = load(bd, x, b)
        y = alloc(bd, lv, ch.P)
        g = Gemm(m=64, ntile=lv.ntile, K=0, N=ch.P, x=0, y=y.addr, out="bf16", res=xb.addr, stats="gn", rec=rec,
                 gsize=ch.gsize, ch_step=ch.stride, ch_real=ch.per, tsplit=4 // ch.slices, stf=stf(b, lv.nb))
        bd.gemm(g, None, None, name=f"{name}.{g.stf}")
        free(bd, y)
        free(bd, xb)
    x.rec = records(bd, rec, ch=ch, name=name + ".rec")


def shortcut(bd: Builder, x: DTensor, w: np.ndarray, b: np.ndarray, *, cin: Chans, cout: Chans, name: str) -> DTensor:
    """The resnet's 1x1 conv_shortcut of x (stored ``cin``) per band -> a DTensor (stored ``cout``)."""
    lv = x.lv
    wp = cout.pad(take(flat(w), cin.stored_cols(), 1), 0)  # ((P out, P in): zeros at both pads)
    bp = cout.pad(b)
    out = DTensor(lv, cout.P, name)
    for band in range(lv.nb):
        xb = load(bd, x, band)
        px = alloc(bd, lv, cin.P, "pn", top=True)
        plain(bd, xb, px, name=name + ".xpn")
        free(bd, xb)
        sb = alloc(bd, lv, cout.P)
        bd.gemm(Gemm(m=64, ntile=lv.ntile, K=cin.P, N=cout.P, x=px.addr, y=sb.addr, out="bf16", x_np=px.np,
                     tsplit=4 // cout.slices), wp, bp, name=name)
        free(bd, px)
        out.store(bd, band, sb, defer=False)
    return out


def plain(bd: Builder, x: Tensor, y: Tensor, *, name: str) -> None:
    """The C tiles x as panels y: a copy (K 0, x as the residual) on every core row."""
    bd.gemm(Gemm(m=x.lv.m, ntile=x.lv.ntile, K=0, N=x.C, x=0, y=y.addr, out="bfp16", res=x.addr, y_np=y.np), None, None,
            name=name)


def resnet(bd: Builder, w: dict, p: str, x: DTensor, *, cin: Chans, cout: Chans, eps: float, name: str) -> DTensor:
    """diffusers' ResnetBlock2D (no time embedding): GN1 + SiLU, conv1, GN2 + SiLU, conv2 + x (or its 1x1 shortcut);
    x and the output in DDR with their records."""
    p1 = norm(bd, x, w[p + "norm1.weight"], w[p + "norm1.bias"], ch=cin, name=name + ".n1", eps=eps)
    h = conv_layer(bd, p1, w[p + "conv1.weight"], w[p + "conv1.bias"], ch=cout, name=p + "conv1")
    sc = x
    if p + "conv_shortcut.weight" in w:
        sc = shortcut(bd, x, w[p + "conv_shortcut.weight"], w[p + "conv_shortcut.bias"], cin=cin, cout=cout,
                      name=p + "conv_shortcut")
    p2 = norm(bd, h, w[p + "norm2.weight"], w[p + "norm2.bias"], ch=cout, name=name + ".n2", eps=eps)
    return conv_layer(bd, p2, w[p + "conv2.weight"], w[p + "conv2.bias"], ch=cout, name=p + "conv2", res=sc)


def upsample(bd: Builder, w: dict, p: str, x: DTensor, *, ch: Chans, name: str, chain: dict) -> DTensor:
    """Nearest 2x of x into the next level (``chain``: the decoder's levels), then the upsampler's conv: x's panels
    drained into the next level's VImage with the duplication (``VImage.store_up``), the conv per band -> a DTensor with
    records for its norm."""
    lv2 = chain[2 * x.lv.H]
    img = VImage(ch.C, name + ".up", lv2)
    for band in range(x.lv.nb):
        xb = load(bd, x, band)
        t = alloc(bd, x.lv, ch.P, "pn")
        plain(bd, xb, t, name=p + "xpn")
        free(bd, xb)
        img.store_up(bd, band, t, x.lv, ch)
    return conv_layer(bd, img, w[p + "conv.weight"], w[p + "conv.bias"], ch=ch, name=name)


def conv_in(bd: Builder, w: dict, lat: VImage, *, scale: float, name: str) -> DTensor:
    """The latents' 1 / scaling_factor, post_quant_conv and conv_in as one 3x3 conv of the latents' image (``latents``:
    64 channels, the 32 latent ones, a ones channel (post_quant_conv's bias through conv_in's taps: zero past the
    image's edges, as the padding of post_quant_conv's output), zeros) -> 384 channels with records (the weights:
    ``latent_conv_in``)."""
    wi, bi = w["decoder.conv_in.weight"], w["decoder.conv_in.bias"]
    return conv_layer(bd, lat, latent_conv_in(w, scale), bi, ch=chans(wi.shape[0]), name=name)


def latent_conv_in(w: dict, scale: float) -> Wt:
    """``conv_in``'s weights (384, 64, 3, 3): conv_in's of the latents' 32 channels through post_quant_conv / scale,
    of the ones channel post_quant_conv's bias through conv_in, zeros (computed from the file's at every load:
    ``weights.computed``)."""
    wi, wq, bq = values(w["decoder.conv_in.weight"]), values(w["post_quant_conv.weight"])[:, :, 0, 0], \
        values(w["post_quant_conv.bias"])
    w64 = np.zeros((wi.shape[0], CONV_IN_CH, 3, 3), np.float32)
    w64[:, :wq.shape[1]] = np.einsum("omyx,mi->oiyx", wi, wq) / np.float32(scale)
    w64[:, wq.shape[1]] = np.einsum("omyx,m->oyx", wi, bq)
    return computed("vae.conv_in", w64)


def latents(lat: np.ndarray) -> np.ndarray:
    """The decoder's latents (1, 32, 64, 64) as ``conv_in``'s input channels (1, 64, 64, 64)."""
    x = np.zeros((1, CONV_IN_CH, *lat.shape[2:]), np.float32)
    x[:, :lat.shape[1]] = lat
    x[:, lat.shape[1]] = 1
    return x


def unpack(latents_: np.ndarray, bn: dict) -> np.ndarray:
    """The pipeline's latents (1, 128, H / 16, W / 16) -> the decoder's (1, 32, H / 8, W / 8) fp32: the BatchNorm's
    statistics undone (``bn``: running_mean / running_var / eps: ``bn_unpatchify`` of the CPU reference) and the 2 x 2
    patch unpacked (the model's ``flatten(2).transpose(1, 2)`` unsaid)."""
    z = np.asarray(latents_, np.float32)
    c = z.shape[1]
    mean, var = np.asarray(bn["running_mean"], np.float32), np.asarray(bn["running_var"], np.float32)
    z = z * np.sqrt(var + np.float32(bn["eps"])).reshape(1, c, 1, 1) + mean.reshape(1, c, 1, 1)
    b, _, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    return np.ascontiguousarray(z)


def outb(lv: ImageLevel) -> int:
    """conv_out's bytes per band and column ([tile][row block][64] of output channels 0..7)."""
    return lv.ntile * 8 * 128


def conv_out(bd: Builder, w: dict, x: DTensor, *, C: int, eps: float, name: str) -> None:
    """conv_norm_out (GroupNorm + SiLU) and conv_out of x's level (the decoder's C channels): its 3 output channels on
    every core row (one slice: Gemm tsplit 4), their first 8 channels' blocks drained into DDR image ``name``
    ([band][col][outb]: ``image``)."""
    ch = chans(C)
    img = norm(bd, x, w["decoder.conv_norm_out.weight"], w["decoder.conv_norm_out.bias"], ch=ch, name=name + ".n", eps=eps)
    ch3 = chans(w["decoder.conv_out.weight"].shape[0])
    wo = take(w["decoder.conv_out.weight"], layout_model(96), 1)  # (columns: the 96-channel level's 128 channels)
    wp = ch3.pad(wo)  # (rows: 3 real of 80)
    bp = ch3.pad(w["decoder.conv_out.bias"])
    lv, ct, ob = x.lv, L.ct_bytes(64), outb(x.lv)
    base = bd.ddr(name, lv.nb * COLS * ob)
    bd.written(name)
    nxt = None
    for band in range(lv.nb):
        if nxt is None:
            nxt = img.rows(bd, band)
            bd.op(nxt[2], {})
        x, kw, _, cb = (*nxt, None) if len(nxt) == 3 else nxt
        cb = cb or alloc(bd, lv, ch3.P)
        nxt = prefetch(bd, lambda band=band: (*img.rows(bd, band + 1), alloc(bd, lv, ch3.P))) if band + 1 < lv.nb else None
        conv(bd, x, kw, wp, bp, ch=ch3, name=name + ".c", band=band, nb=lv.nb, out=cb, extra=nxt[2] if nxt else None)
        free(bd, x)
        bd.defer({c: ColOps(drains=[MemTask([{"addr": cb.addr, "nwords": ob // 4, "dims": [(32, 1), (8, 320), (lv.ntile, ct // 4)]}],
                                            ddr=(base + (band * COLS + c) * ob, ob, None))]) for c in range(COLS)},
                 release=[(cb.addr, cb.size or cb.nbytes)])
    bd.op({}, {})
    bd.ddr_sync()


def image(raw: np.ndarray, lv: ImageLevel = L512, n: int = 3) -> np.ndarray:
    """conv_out's output image ([band][col][outb]) -> (1, n, H, H) of the level ``lv``."""
    v = np.ascontiguousarray(raw).reshape(lv.nb, COLS, lv.ntile, 8, 8, 16).view(bfloat16)[..., :n]
    t = v.astype(np.float32).transpose(1, 0, 2, 3, 4, 5).reshape(COLS, lv.nb * lv.T, n)  # (col, band tile rb token, ch)
    return from_tokens(t, lv)


def decoder(bd: Builder, w: dict, lat: VImage, *, scale: float, eps: float, name: str) -> None:
    """The decoder from the latents' image: conv_in, the mid block (resnet, attention, resnet), the up blocks (their
    upsamplers), conv_norm_out and conv_out into DDR image ``name``; its levels by the image's px (``CHAINS``: 512, the
    latents at 64; 1024, theirs at 128)."""
    h = conv_in(bd, w, lat, scale=scale, name="vae.conv_in")
    C = 384
    h = resnet(bd, w, "decoder.mid_block.resnets.0.", h, cin=chans(C), cout=chans(C), eps=eps, name="vae.mid0")
    h = mid_attention(bd, w, "decoder.mid_block.attentions.0.", h, eps=eps, name="vae.attn")
    h = resnet(bd, w, "decoder.mid_block.resnets.1.", h, cin=chans(C), cout=chans(C), eps=eps, name="vae.mid1")
    chain = CHAINS[8 * lat.lv.H]
    for i in range(4):
        for j in range(3):
            p = f"decoder.up_blocks.{i}.resnets.{j}."
            cout = w[p + "conv1.weight"].shape[0]
            h = resnet(bd, w, p, h, cin=chans(C), cout=chans(cout), eps=eps, name=f"vae.u{i}.{j}")
            C = cout
        if i < 3:
            h = upsample(bd, w, f"decoder.up_blocks.{i}.upsamplers.0.", h, ch=chans(C), name=f"vae.u{i}.up",
                         chain=chain)
    conv_out(bd, w, h, C=C, eps=eps, name=name)


class Decoder:
    """The VAE decoder on a VisionDevice as one dispatch: ``self(latents)``, the pipeline's latents (1, 128, H / 16,
    W / 16) -> the image (1, 3, H, W) in about [-1, 1] (the host unpacks the patch and undoes the BatchNorm first).
    Weights by diffusers name (``decoder.*``, ``post_quant_conv.*``, ``bn.*``)."""

    def __init__(self, npu: VisionDevice, *, program: Program, lat: VImage, bn: dict, bd: Builder | None = None):
        """program, lat: ``build``'s, or a ``state()``'s on a device whose images were restored (``VisionDevice.
        restore``); bd: the build's builder."""
        self.npu, self.program, self.lat, self.bn, self.bd = npu, program, lat, bn, bd
        self.out = LEVELS[8 * lat.lv.H]  # (the image's level: 8 times the latents image's)
        self.tr: Transaction | None = None

    @classmethod
    def build(cls, npu: VisionDevice, w: dict, *, bn: dict, scale: float = SCALE, eps: float = EPS,
              height: int = 512) -> "Decoder":
        """The decoder's program built over the weights ``w`` (diffusers names), for the image ``height`` px: its levels
        run from its latents' image (height / 8) to ``height`` (``CHAINS``)."""
        assert height // 8 in LEVELS and height // 8 * 8 == height, (height, sorted(LEVELS))
        bd = Builder(npu)
        lat = VImage(CONV_IN_CH, "vae.lat", LEVELS[height // 8])
        lat.base(bd)
        decoder(bd, w, lat, scale=scale, eps=eps, name="vae.out")
        return cls(npu, program=Program.of(npu, bd), lat=lat, bn=bn, bd=bd)

    def state(self) -> dict:
        """What the constructor takes besides the device: the program, the latents' image, the BatchNorm's."""
        return {"program": self.program, "lat": self.lat, "bn": self.bn}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.tr is None:
            self.tr = self.program.transaction(self.npu)
        self.npu.write(self.lat.name, image_bytes(self.lat, latents(unpack(x, self.bn))))
        self.npu.run(self.tr)
        return image(self.npu.read("vae.out"), self.out)


GK = 16  # (keys of a d-512 attention's group: four B slots)


@dataclass
class Attention512:
    """Single-head attention of d 512 (the mid block's, role v: ``core``'s attn512) for the queries of a band: per core
    row ``units`` query panels of the column's (q: panels [d-block 64][np], scaled by log2 e / sqrt d), every core
    against all ``nkeys`` keys of the K / V^T image at DDR kv ([group][K d-blocks 0..31, 32..63, V^T likewise][Q];
    ``kv_drains``); the output panels at o ([d-block 80][np]: d-blocks 64..79 junk, the output chunks' padding).

    The decoder's attention is 384 channels: the projections' weights are the model's, zero-padded to the 512-channel
    layout (rows 384.. zero: bufferizes the d-blocks 48.. zero), so the pad d-blocks' scores / V^T are zero and the
    result is the 384-channel attention's exact one."""

    np: int
    q: int
    o: int
    kv: int
    nkeys: int
    padded: bool = False  # (q's kbs in Chans(512)'s stored layout: 4 slices of 20, 16 real)

    def __post_init__(self) -> None:
        assert self.nkeys % GK == 0 and self.np % 8 == 0
        self.units = self.np // 4  # (per core row)
        self.ng = self.nkeys // GK

    def command(self) -> np.ndarray:
        cmd = np.zeros(D.Q // 4, np.int32)
        cmd[[K.C_KIND, K.C_NUNIT, K.C_NG]] = K.K_ATTN, self.units, self.ng
        return cmd.view(np.uint8)

    def kv_bytes(self) -> int:
        return self.ng * 4 * D.Q

    def col_ops(self) -> ColOps:
        """Per row its query panels [units r ..) as A objects of two ([unit 2][d-block 64][panel]), their outputs."""
        co, kb = ColOps(), self.np * 18  # (words: a kb's panels)
        u = self.units
        for r in range(4):
            p0 = r * u
            dims = [(18, 1), (16, kb), (4, 20 * kb), (0, 18)] if self.padded else [(18, 1), (64, kb), (2, 18)]
            co.sends[r] = [MemTask([{"addr": self.q + 72 * p0, "nwords": D.A_OBJ // 4, "dims": dims,
                                     "iteration": (36, u // 2)}], repeat=u // 2)]
            co.recvs[r] = [MemTask([{"addr": self.o + 72 * p0, "nwords": u * 80 * 18, "dims": [(18, 1), (80, kb), (u, 18)]}])]
        return co

    def row_ops(self, cmd: int) -> dict[int, RowOps]:
        """Per row the command, then per unit the K / V^T image (every core takes it: the row's broadcast)."""
        return {r: RowOps(runs=[(cmd, D.Q)] + [(self.kv, self.kv_bytes())] * self.units,
                          b_objects=1 + self.units * 4 * self.ng, parity=False, role="v") for r in range(4)}


def kv512_image(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """K and V (keys, 512) as Attention512's image ([group][slot 4][Q]: K panels [d-block 32][key panel 2] of d-blocks
    0..31, of 32..63, then V^T panels likewise; a slot's last 1152 bytes unused) (tests)."""
    nkp = k.shape[0] // 8
    kp, vp = L.panels(k).reshape(64, nkp, 72), L.vt_panels(v).reshape(64, nkp, 72)
    out = np.zeros((nkp // 2, 4, D.Q), np.uint8)
    for sl, src in enumerate((kp[:32], kp[32:], vp[:32], vp[32:])):
        out[:, sl, :4608] = src.reshape(32, nkp // 2, 2, 72).transpose(1, 0, 2, 3).reshape(nkp // 2, -1)
    return out.reshape(-1)


def kv_drains(at: Attention512, t: Tensor, slot: int, band: int, col: int) -> ColOps:
    """Column ``col``'s drains of band ``band``'s K (slot 0) or V^T (slot 2) panels t (Chans(512)'s stored layout
    [kb 80][np]) into the image's slots slot, slot + 1 (d-blocks 0..31, 32..63) of its key groups ([d-block 32][key
    panel 2] each)."""
    kb, ng = t.np * 18, t.np // 2  # (words: a kb's panels; the column's groups in the band)
    g0 = (band * COLS + col) * ng
    return ColOps(drains=[MemTask([{"addr": t.addr + 4 * 40 * h * kb, "nwords": ng * 1152,
                                    "dims": [(36, 1), (16, kb), (2, 20 * kb), (0, 36)]}],
                                  ddr=(at.kv + (4 * g0 + slot + h) * D.Q, ng * 4608, (576, 2, 576, 4 * D.Q // 4)))
                          for h in range(2)])


def proj_w(w: np.ndarray, cout: Chans, k: int) -> np.ndarray:
    """A projection's weights (384, 384) as the layouts': rows the model's into cout's stored (the pad rows 384.. zero:
    their output panels are zero), columns into k (the input tensor's channels: 384 for q / k / v, 512 for proj_attn,
    whose input is the attention's compacted d-blocks: the model's 384 then zero columns)."""
    w = flat(w)
    idx = np.arange(k)
    idx = np.where(idx < w.shape[1], idx, -1)
    return cout.pad(take(w, idx, 1), 0)


def mid_attention(bd: Builder, w: dict, p: str, x: DTensor, *, eps: float, name: str) -> DTensor:
    """The mid block's attention (one head of 384 over the 4096 pixels, on the d-512 kernel: the pads zero) of x (the
    64 level's, stored 384 channels): GroupNorm, then per band q (scaled by log2 e / sqrt 384: parked in DDR), k and
    v^T (into the K / V^T image), then per band the attention (``Attention512``, every core row in role v), proj_attn
    + x -> a DTensor with records for its norm."""
    lv, ch = x.lv, chans(384)
    ch5 = chans(384, pad_to=512)  # (the attention's: the projections' output layout, the model zero-padded to 512)
    ns = ("query.", "key.", "value.", "proj_attn.") if p + "query.weight" in w else ("to_q.", "to_k.", "to_v.", "to_out.0.")
    (wq, bq), (wk, bk), (wv, bv), (wo, bo) = ((flat(w[p + n + "weight"]), w[p + n + "bias"]) for n in ns)
    c = L.LOG2E / ch.C ** 0.5
    gn = norm(bd, x, w[p + "group_norm.weight"], w[p + "group_norm.bias"], ch=ch, name=name + ".n", eps=eps, silu=False)
    at0 = Attention512(np=lv.np, q=0, o=0, kv=0, nkeys=lv.H ** 2, padded=True)
    at0.kv = bd.ddr(name + ".kv", at0.kv_bytes())
    bd.written(name + ".kv")
    qd = DTensor(lv, ch5.P, name + ".q", "pn")
    rb = lv.R // lv.nb

    pw = {n: (proj_w(wt * (c if n == "q" else 1), ch5 if n != "o" else ch, ch.C if n != "o" else ch5.C),
              (ch5 if n != "o" else ch).pad(bt * (c if n == "q" else 1)))
          for n, wt, bt in (("q", wq, bq), ("k", wk, bk), ("v", wv, bv), ("o", wo, bo))}

    def proj(t: Tensor, n: str, out: str, extra: dict | None = None) -> Tensor:
        y = alloc(bd, lv, ch5.P, "pn")
        bd.gemm(Gemm(m=64, ntile=lv.ntile, K=ch.C, N=ch5.P, x=t.addr, y=y.addr, out=out, x_np=t.np, y_np=y.np),
                *pw[n], name=f"{name}.{n}", extra=extra)
        return y
    for b in range(lv.nb):
        xg, cols = gn.fill(bd, rb * b, rb * b + rb, 0, gn.rowp // 2, 0, ch.C)
        bd.op(cols, {})
        qt = proj(xg, "q", "bfp16")
        kt = proj(xg, "k", "bfp16")
        vt = proj(xg, "v", "vt", extra={col: kv_drains(at0, kt, 0, b, col) for col in range(COLS)})
        free(bd, xg)
        free(bd, kt)
        bd.defer({col: kv_drains(at0, vt, 2, b, col) for col in range(COLS)}, release=[(vt.addr, vt.size)])
        qd.store(bd, b, qt)
    out = DTensor(lv, ch.P, name, rec=[])
    rec = bd.mem.alloc(4 * D.OCH, top=True)
    cmd = bd.image(name + ".cmd", at0.command())
    bd.reading(name + ".kv")
    for b in range(lv.nb):
        qb = load(bd, qd, b)
        o = alloc(bd, lv, ch5.P, "pn")
        at = Attention512(np=lv.np, q=qb.addr, o=o.addr, kv=at0.kv, nkeys=at0.nkeys, padded=True)
        bd.op({col: at.col_ops() for col in range(COLS)}, at.row_ops(cmd))
        free(bd, qb)
        xb = load(bd, x, b)
        g = Gemm(m=64, ntile=lv.ntile, K=ch5.C, N=ch.P, x=o.addr, y=xb.addr, out="bf16", res=xb.addr, x_np=o.np,
                 stats="gn", rec=rec, gsize=ch.gsize, ch_step=ch.stride, ch_real=ch.per, stf=stf(b, lv.nb))
        bd.gemm(g, *pw["o"], name=f"{name}.o.{g.stf}", wname=name + ".o.w")
        free(bd, o)
        out.store(bd, b, xb)
    out.rec = records(bd, rec, ch=ch, name=name + ".rec")
    return out


# ---- the model's files ----------------------------------------------------------------------------------------------

FILE = "diffusion_pytorch_model.safetensors"
PREFIXES = ("bn.running", "decoder.", "post_quant_conv.")  # (the decoder's tensors and the latents' BatchNorm
# (its buffers only: ``bn.num_batches_tracked`` is an I64 the packer does not read))


def config(directory: str) -> dict:
    """A ``vae`` directory's configuration, checked to be MOSS-Image's (FLUX.2's small decoder)."""
    import json
    import os
    with open(os.path.join(directory, "config.json")) as f:
        cfg = json.load(f)
    assert cfg["_class_name"] == "AutoencoderKLFlux2" and cfg["decoder_block_out_channels"] == [96, 192, 384, 384] \
        and cfg["block_out_channels"] == [128, 256, 512, 512] and cfg["latent_channels"] == 32 \
        and list(cfg["patch_size"]) == [2, 2] and cfg["norm_num_groups"] == 32 and cfg["layers_per_block"] == 2 \
        and cfg["mid_block_add_attention"] and cfg["use_post_quant_conv"] and cfg["force_upcast"], \
        f"{directory}: not MOSS-Image's VAE (AutoencoderKLFlux2, the decoder 96 / 192 / 384)"
    return cfg


def vae_weights(directory: str) -> tuple[dict, dict]:
    """A ``vae`` directory's decoder weights (diffusers names) and its BatchNorm's (the pipeline's 128 latent channels:
    running_mean, running_var, the config's eps)."""
    import os

    from artlite.vision.weights import safetensors
    cfg = config(directory)
    w = safetensors(os.path.join(directory, FILE), PREFIXES, tag="vae")
    bn = {"running_mean": w["bn.running_mean"], "running_var": w["bn.running_var"], "eps": cfg["batch_norm_eps"]}
    return w, bn


def weight_sources(directory: str) -> dict:
    """The sources of the decoder's weights and of the computed conv_in (a cached build's restore packs them)."""
    from artlite.vision.weights import sources
    w, _ = vae_weights(directory)
    return sources(w) | sources(latent_conv_in(w, SCALE))


class NpuVae:
    """MOSS-Image's VAE decoder of a ``vae`` directory on the NPU (one dispatch): the pipeline's latents (B, 128, H / 16,
    W / 16) -> the images (B, 3, H, W) in [0, 1], one at a time, at 512 px or 1024 px (the design's two level sets: the
    decoder's image at H / 8, its levels up to H; built at the first decode from the latents' size, one size a
    decoder: the device's images are the program's names)."""

    def __init__(self, directory: str, npu: VisionDevice, *, state: dict | None = None,
                 height: int | None = None):
        """state: a restored decoder's (``Decoder.state``); height: the image's px (None: the first decode's latents,
        H = 16 times their height)."""
        self.directory, self.npu = directory, npu
        self.height = height
        self.dec: Decoder | None = None
        if state is not None:  # (a restored device's)
            self.dec = Decoder(npu, **state)
            self.height = 8 * self.dec.lat.lv.H
        elif height is not None:
            self._build(height)

    def _build(self, height: int) -> None:
        w, bn = vae_weights(self.directory)
        self.dec = Decoder.build(self.npu, w, bn=bn, scale=SCALE, eps=EPS, height=height)
        self.height = height

    def __call__(self, latents_: np.ndarray) -> np.ndarray:
        height = latents_.shape[2] * 16
        assert height in (512, 1024), latents_.shape
        assert self.height in (None, height), (self.height, height, "one decoder a size: its images' names")
        if self.dec is None:
            self._build(height)
        assert self.dec is not None
        out = np.concatenate([self.dec(latents_[i:i + 1]) for i in range(latents_.shape[0])])
        return (out * 0.5 + 0.5).clip(0, 1)

    def state(self) -> dict:
        return self.dec.state()

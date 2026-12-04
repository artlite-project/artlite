"""The DiT overlay's GEMM (``Gemm``): y = x W^T of M tokens in DDR, its layouts' host packers and its weight jobs.

Mapping (``design``): strips of 8 x m tokens, column c the c-th tile of m (``Strip``); core (c, r) computes core row
r's ``npass`` passes of 128 output channels (fp32 C: 64; global pass r npass + p) for its column's tile, over the K / 64
k-tiles of its A strip (in the memtile: [band][k-step K / 8][half 2] panels, the column's bands; filled once a strip)
and the row's weights (its B stream: per pass ``hdr`` header slots, then the pass's k-tiles). Strips take at most 6
bands (m 96; fp32 C: an even count); the M tokens' bands spread evenly over the fewest strips. A column changes tiles at
its own pass of a strip's command (``Gemm.phase``), so that the columns' A strips fill one after another.

DDR layouts (``panels`` / ``xrows`` and their inverses: the tests', the host's boundaries):
- panels (a GEMM's A, an ``O_BFP16`` output): bfp16 [band][k-step C / 8][half 2][8 tokens][9 B], a band ``xpitch`` /
  ``ypitch`` bytes apart where they are not C / 8 x 144 (one buffer of several GEMMs' operands: the down projection's
  two K parts read one ``Out.SITU`` output, the qkv GEMM's rope k-tiles after each band of the residual's panels);
- rows (bf16: the residual stream, an ``O_BF16`` output): [row block (8 tokens)][pass C / 128][``OCH``]: a chunk is
  two halves of 1152 B, each [block 4][cb 2][token 8][ch 8] (the pass's channel 64 half + 16 block + 8 cb + ch: 64
  channels' 1 KB in a row), then 128 B of padding; ``planes``: [row block][plane 2][pass][``OCH``], plane 1 a K
  part's partial C (``part``). An ``Out.RES`` stores in each half's padding of its rows (plane 0) the row block's fp32
  sums of x'^2 over its core row's channels so far: the half (r + 1) C / 256 - 1 of row block q holds core row r's
  sums of its tokens (``norm``: the next norm's statistics, token-addressed whatever the GEMMs' tiles);
- weights of core row r (``weights``): [pass][hdr header slots | k-tile slots], a slot [16-channel block 8][k-step 8]
  [half 2][8 outputs][9 B] (fp32 C: two k-tiles of the pass's 64 channels, [half 2][block 4][k-step 8][half 2][8][9]:
  per four k-tiles the slots (0, 2) and (1, 3), ``core``'s order); a header bf16 [3][128] (bias or norm weights | gate
  or Q / K's kind and scale | factors or K's mean key), then fp32 [128] (``norm``'s v) (``header``; 64-channel passes:
  the first 64 of each).
A 64-channel pass writes and reads 1152-byte pieces (a row block's channel half of rows, a band's of panels): its rows
and panels chunks are two pieces (a band's two row blocks, two bands), the drain sends them a piece at a time
(``seq.DitSeq.drain``) and its residual comes as pieces (six an A object).
A LoRA's extra rank columns are K columns like the others (x's panels and W's columns: the main GEMM's K + rank).

Split K (a K too long for the memtile with fp32 C: down): the first part's bf16 C into the residual stream's partial
plane (``Out.BF16`` at y = the rows + one plane), the second's epilogue adds it (``part``: its residual pieces come in
pairs, x and the partial, one arithmetic run of pieces in the planes layout).

A norm GEMM (``norm``: the RMS norm of its residual input, C := r C + v, ``core``'s C_NORM) gathers each tile's
statistics from the residual's rows (the paddings above) into a memtile object past its A strip, which every core row
takes at the passes its tiles start in a command (``issue``).
"""

import functools
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from ml_dtypes import bfloat16

from .. import _native
from ..operators import bfp16 as _bfp16
from ..operators.design import COLS, ROWS
from ..txn import HardwareLimitError
from ..vision.weights import Wt, as_wt
from ..vision.weights.jobs import _runs
from . import core as K
from . import design as D
from .seq import Area, DitSeq, ShimTask, Task

PANEL = 72
WALK = 8 * 36  # (words of a band's k-tile: 8 k-steps x 2 panels)


class Out(StrEnum):
    BF16 = "bf16"
    BFP16 = "bfp16"
    RES = "res"
    QKV = "qkv"
    SITU = "situ"


OUT_CODE = {Out.BF16: K.O_BF16, Out.BFP16: K.O_BFP16, Out.RES: K.O_RES, Out.QKV: K.O_QKV, Out.SITU: K.O_SITU}
RK = 4  # (Out.QKV: the A operand's rope k-tiles a band, after K's: ``rope_pieces``)


# -- layouts (host)

def panels(x: np.ndarray) -> np.ndarray:
    """(tokens, C) -> panels [band][C / 8][half 2][8][9] (bytes; tokens a multiple of 16)."""
    t, c = x.shape
    v = np.asarray(x, np.float32).reshape(t // 16, 2, 8, c // 8, 8).transpose(0, 3, 1, 2, 4)
    return _bfp16.block_bytes(v).reshape(-1)


def pack_panels(x: np.ndarray, out: np.ndarray, *, pitch: int, lo: bool = False, channels_first: bool = False,
                bf16: bool = False) -> None:
    """``panels`` of x (tokens, C; C a multiple of 16) into out (bytes) in C++ (AVX-512, bit for bit), a band
    ``pitch`` bytes apart, only x's tokens' blocks written: ``lo`` the panels of [x | x - bfp16(x)] (2 C channels: the
    bfp16 values, then the rest), ``channels_first`` x as (C, tokens), ``bf16`` x's values rounded to bf16 first."""
    _native.dit_panels(np.ascontiguousarray(x, np.float32), out, pitch, lo, channels_first, bf16)


def from_panels(b: np.ndarray, tokens: int, c: int) -> np.ndarray:
    raw = np.asarray(b, np.uint8)[:tokens * c // 8 * 9].reshape(tokens // 16, c // 8, 2, 8, 9)
    v = _bfp16.block_values(raw)
    return np.ascontiguousarray(v.transpose(0, 2, 3, 1, 4)).reshape(tokens, c)


def xrows(x: np.ndarray) -> np.ndarray:
    """(tokens, C) -> bf16 rows [rb][C / 128][OCH] (bytes; tokens a multiple of 8, C of 128)."""
    t, c = x.shape
    v = np.asarray(x, np.float32).astype(bfloat16).reshape(t // 8, 8, c // 128, 2, 4, 2, 8)  # rb tok p hc blk cb ch
    v = np.ascontiguousarray(v.transpose(0, 2, 3, 4, 5, 1, 6)).reshape(t // 8, c // 128, 2, -1)  # rb p hc blk cb tok ch
    out = np.zeros((t // 8, c // 128, 2, D.OCH // 2), np.uint8)
    out[..., :D.RB_BYTES // 2] = v.view(np.uint8)
    return out.reshape(-1)


def xplanes(x: np.ndarray) -> np.ndarray:
    """(tokens, C) -> rows in planes (``xrows`` in plane 0, plane 1 zero)."""
    v = xrows(x).reshape(x.shape[0] // 8, 1, -1)
    return np.concatenate([v, np.zeros_like(v)], 1).reshape(-1)


def plane(b: np.ndarray, c: int, p: int) -> np.ndarray:
    """Plane p's rows of rows in planes (C channels)."""
    s = c // D.PASS * D.OCH
    return np.asarray(b, np.uint8)[:len(b) // (2 * s) * 2 * s].reshape(-1, 2, s)[:, p].reshape(-1)


def from_xrows(b: np.ndarray, tokens: int, c: int) -> np.ndarray:
    raw = np.asarray(b, np.uint8)[:tokens // 8 * c // 128 * D.OCH].reshape(tokens // 8, c // 128, 2, D.OCH // 2)
    v = np.ascontiguousarray(raw[..., :D.RB_BYTES // 2]).view(bfloat16).astype(np.float32)
    v = v.reshape(tokens // 8, c // 128, 2, 4, 2, 8, 8)  # rb p hc blk cb tok ch
    return np.ascontiguousarray(v.transpose(0, 5, 1, 2, 3, 4, 6)).reshape(tokens, c)


def _stat_view(b: np.ndarray, tokens: int, c: int) -> np.ndarray:
    """The statistics' bytes in rows of c channels: (row block, core row 4, 32 B)."""
    raw = np.asarray(b, np.uint8)[:tokens // 8 * c // 128 * D.OCH].reshape(tokens // 8, c // 64, 1152)
    return raw[:, (np.arange(ROWS) + 1) * c // 256 - 1, 1024:1056]


def row_stats(b: np.ndarray, tokens: int, c: int) -> np.ndarray:
    """An Out.RES's statistics from its rows (c channels; plane 0 of planes: ``plane``) -> (tokens, 4): per core row
    the token's sum of x'^2 over its c / 4 channels."""
    v = np.ascontiguousarray(_stat_view(b, tokens, c)).view(np.float32)  # (row block, core row, token 8)
    return v.transpose(0, 2, 1).reshape(tokens, ROWS)


def set_row_stats(b: np.ndarray, sums: np.ndarray, c: int) -> None:
    """Write statistics (tokens, 4: ``row_stats``) into rows b (c channels), in place."""
    t = sums.shape[0]
    v = np.ascontiguousarray(np.asarray(sums, np.float32).reshape(t // 8, 8, ROWS).transpose(0, 2, 1))
    raw = np.asarray(b).reshape(-1)[:t // 8 * c // 128 * D.OCH].reshape(t // 8, c // 64, 1152)
    raw[:, (np.arange(ROWS) + 1) * c // 256 - 1, 1024:1056] = v.view(np.uint8).reshape(t // 8, ROWS, 32)


def rope_pieces(sc: np.ndarray) -> np.ndarray:
    """The tokens' RoPE rows (tokens, 128): [sin 64 | cos 64] (the official forward's bf16 rope, pair i turning
    channels i and i + 64; tokens a multiple of 16) -> per band its ``RK`` rope k-tiles (bytes [band][piece 4][1152]):
    piece i holds row block 2 b + i // 2's cos | sin of the pairs 32 j + 16 h + 8 cb + ch (j = i % 2) as [h 2][cb 2]
    [cos | sin 2][token 8][ch 8] bf16, then 128 B of padding (``core``'s O_QKV)."""
    t = sc.shape[0]
    cs = np.stack([sc[:, 64:], sc[:, :64]], 1).astype(np.float32).astype(bfloat16)  # (token, cos | sin, pair)
    v = cs.reshape(t // 16, 2, 8, 2, 2, 2, 2, 8).transpose(0, 1, 4, 5, 6, 3, 2, 7)  # band rbp j h cb cs token ch
    out = np.zeros((t // 16, RK, 576), bfloat16)
    out[:, :, :512] = v.reshape(t // 16, RK, 512)
    return out.view(np.uint8).reshape(-1)


def rope_panels(x: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """An Out.QKV GEMM's A operand: the panels of x (tokens, K) with each band's rope k-tiles (``rope_pieces`` of the
    tokens' rows sc) after its K."""
    t = x.shape[0]
    return np.concatenate([panels(x).reshape(t // 16, -1), rope_pieces(sc).reshape(t // 16, -1)], 1).reshape(-1)


HDR_BYTES = 1280  # (a header slot's bytes the cores read: ``header_slots``)


# -- the plan

@dataclass(frozen=True)
class Strip:
    """A strip: its first band, its tiles' bands (nbr per column)."""

    band0: int
    nbr: int

    def tile(self, col: int) -> int:
        """Column col's first band."""
        return self.band0 + col * self.nbr


def strips(m: int, nbr_max: int, *, pairs: bool = False) -> list[Strip]:
    """The strips of m tokens (bands of 16, a multiple of 8 of them: padded) at most nbr_max bands a tile (pairs: an
    even count, padded)."""
    u = 2 if pairs else 1
    q = -(-m // (16 * COLS * u))  # (band units per column)
    s = -(-q // (nbr_max // u))
    out, b = [], 0
    for i in range(s):
        n = (q // s + (1 if i < q % s else 0)) * u
        out.append(Strip(b, n))
        b += COLS * n
    return out


def mdims(*ds: tuple[int, int]) -> list[tuple[int, int]] | None:
    """A memtile walk's (size, stride) dims innermost first in the plainest form: None (linear) where it walks its
    words in a row, else without its 1-dims (a fourth one's size implied: 0). (The DMA hangs on walks of a size-1
    dimension; a hang in the DiT's walks of one k-tile a segment left the NPU dead, so contiguous walks go linear.)"""
    span = 1
    for size, stride in ds:
        if size == 1:
            continue
        if stride != span:
            break
        span *= size
    else:
        return None
    out = [d for d in ds if d[0] != 1] or [ds[0]]
    assert len(out) <= 4, ds
    if len(out) == 4:
        out[3] = (0, out[3][1])
    return out


def walks(f32: bool, nbr: int) -> np.ndarray:
    """The MAC's walks (``core.C_WALKS``: three dims_3d_t): per 16-row band, blocks 0 .. 7 (h fastest: the C halves
    alternate); A rewinds the band's 16 panels per block, B continues and rewinds 8 blocks per band; C (elements):
    half h at HO, block j at 128 j, band at 1024. fp32 C (64-channel passes, the tile's nbr bands): per band pair (q, q +
    nbr / 2), blocks 0 .. 3 of each band in turn (h: the token halves), A alternating between the two bands' panels, B
    repeating each block and rewinding 4 per pair; C the same."""
    ho = D.C_HALF // (4 if f32 else 2)
    if f32:
        h = nbr // 2
        a, b = (1, (h - 1) * 1152, 3, -(h + 1) * 1152, -h * 1152), (1, -1152, 3, 0, -4 * 1152)
    else:
        a, b = (1, -1152, 3, -1152, 0), (1, 0, 3, 0, -8 * 1152)
    w = [a, b, (1, ho, 3, 128 - ho, 1024 - 3 * 128 - ho)]
    return np.array([x for d in w for x in (*d, 0, 0)], np.int64).astype(np.int32)


@dataclass
class Gemm:
    """y = x W^T over M tokens: K (a multiple of 64; a LoRA's rank columns included), N output channels (a multiple of
    4 x 128), ``out`` the epilogue (``core``), f32: an fp32 C tile (passes of 64 channels), hdr: a header slot per pass
    (bias, gate, factors, v), bias: C starts from it, norm: C := r C + v, r the tokens' 1 / rms over the K channels of
    the residual stream whose panels x is (the statistics: ``issue``'s st), planes: rows (y's, the residual's) in
    planes, part: the residual's partial plane added to C (split K), xpitch / ypitch: the A operand's / the output
    panels' band pitch in bytes (0: their k-steps' bytes). DDR: x the panels of the A operand, w per core row its weight
    image, y the output (rows, or panels: ``Out.BFP16``, ``Out.SITU``; ``Out.RES``: rows y and panels yp), res the
    residual's rows.

    ``Out.SITU`` (the gate / up projection, ``core``'s O_SITU): W's rows N / 2 up projections, then N / 2 gates; core
    row r's pass p the hidden channels 64 (r npass + p) .. (``weight_rows``), y the down projection's panels (N / 2
    channels a band).

    ``Out.QKV`` (the attention's inputs, ``core``'s O_QKV): N = 3 H 128 (W's rows Q's H heads, K's, V's; H a multiple of
    4, ``heads``), core row r's pass p the head 4 (p % (H / 4)) + r of Q, K, V for p // (H / 4) = 0, 1, 2 (``pass_head``:
    every core row's pass p of one kind); x's bands carry ``RK`` rope k-tiles after K (``rope_panels``), each pass a
    header (``qkv_header``). y: Q's and K's panels, per band [Q's H heads | K's][``OCH``] (a band ``2 H OCH`` bytes,
    ``attn.Attn``'s pitch); vt: V^T, per head [d-band 8][key panel vk / 8][half 2] (``attn``'s layout, vk keys a row:
    at least the tokens, ``vt_keys``)."""

    M: int
    K: int
    N: int
    out: Out = Out.BF16
    f32: bool = False
    hdr: bool = False
    bias: bool = False
    norm: bool = False
    planes: bool = False
    part: bool = False
    xpitch: int = 0
    ypitch: int = 0

    def __post_init__(self) -> None:
        self.out = Out(self.out)
        if self.K % D.KT or self.N % (ROWS * D.PASS):
            raise HardwareLimitError(f"a DiT GEMM of K {self.K}, N {self.N}: K a multiple of 64, N of {ROWS * D.PASS}")
        if self.out == Out.RES and not self.hdr:
            raise HardwareLimitError("the residual epilogue takes its gate and factors from a header")
        if self.bias and not self.hdr:
            raise HardwareLimitError("a bias comes from a header")
        if self.part and not (self.out == Out.RES and self.f32 and self.planes):
            raise HardwareLimitError("a K part's partial C: the fp32 residual epilogue of rows in planes")
        if self.norm and (not self.hdr or self.bias or self.out == Out.RES or self.K % (ROWS * D.PASS)
                          or not (self.f32 or self.out in (Out.QKV, Out.SITU))):
            raise HardwareLimitError(f"a norm prologue: a header (its v carries a bias), K a multiple of "
                                     f"{ROWS * D.PASS} (a residual GEMM's N), fp32 C, Out.QKV or Out.SITU")
        self.heads = self.N // (3 * D.PASS) if self.out == Out.QKV else 0
        if self.out == Out.QKV and (self.f32 or not self.hdr or self.bias or self.N % (3 * ROWS * D.PASS)):
            raise HardwareLimitError("a Q / K / V epilogue: bf16 C, a header, no bias, N = 3 H 128 for H a multiple of 4")
        if self.out == Out.SITU and (self.f32 or self.N % (2 * ROWS * D.PASS)):
            raise HardwareLimitError("a situ epilogue: bf16 C")
        self.halves = self.f32 or self.out == Out.SITU  # (outputs of 1152-byte pieces, tiles of band pairs)
        self.rbs = self.N // D.PASS * D.OCH * (2 if self.planes else 1)  # (a row block's rows' bytes)
        self.nkt = self.K // D.KT
        self.nka = self.nkt + (RK if self.out == Out.QKV else 0)  # (the A operand's k-tiles a band)
        self.pc = D.PASS // 2 if self.f32 else D.PASS  # (a pass's channels)
        self.npass = self.N // (ROWS * self.pc)
        self.nbr_max = D.M_BF16 // 16
        self.strips = strips(self.M, self.nbr_max, pairs=self.halves)
        self.bands = sum(COLS * s.nbr for s in self.strips)
        # (B: per pass nbs slots of its k-tiles; fp32 C a half a k-tile, nkb halves: four at a time)
        self.nkb = -(-self.nkt // 4) * 4 if self.f32 else 0
        self.nbs = self.nkb // 2 if self.f32 else self.nkt
        # (the A objects, alike in every strip: kpo k-tiles of nbw bands, the widest strip's, the others' last bands
        # junk (fp32 C: an object a k-tile); a pass's k-tiles nkp, the last object's padding included; seg segments of
        # seg_words words a strip)
        nb = max(s.nbr for s in self.strips)
        self.kpo, self.nbw = (D.BANDS // nb, nb) if D.BANDS % nb == 0 and not self.f32 else (1, D.BANDS)
        self.nkp = -(-self.nka // self.kpo) * self.kpo
        if self.nka > self.nkt and self.nkt % self.kpo:
            raise HardwareLimitError(f"rope k-tiles after K {self.K}: K's k-tiles fill whole A objects of {self.kpo}")
        self.nro = (self.nkp - self.nkt) // self.kpo if self.nka > self.nkt else 0  # (the rope A objects a pass)
        self.seg = max(g for g in range(1, D.SEG + 1) if self.nkp // self.kpo % g == 0)
        self.seg_words = self.nbw * self.nkp // self.seg * WALK
        # (per column the pass its tiles change at: ``issue``; 0 in a residual GEMM, whose statistics sum a tile's passes
        # in one record)
        self.phase = [c * self.npass // COLS if self.out != Out.RES and len(self.strips) > 1 else 0
                      for c in range(COLS)]
        self.st_addr = 4 * self.seg * self.seg_words  # (the statistics object in the memtile: ``norm``)
        if self.max_nr() < 2:
            raise HardwareLimitError(f"a DiT GEMM of K {self.K}: its A strips and rings past the memtile")

    def area(self, nbr: int) -> Area | None:
        """An Out.RES's areas for the passes of a strip of tiles of nbr bands (``seq.Area``: as wide as the widest
        strip's residual objects or output chunks, so that its strips share them), else None (the rings)."""
        if self.out != Out.RES:
            return None
        na = max(max(3 * self.nres(s.nbr), self.chunks(s.nbr)) for s in self.strips)
        return Area(D.GATE - ROWS * na * D.OCH, na, self.chunks(nbr))

    def max_nr(self) -> int:
        """The deepest output rings (chunks a core row, at most ``design.NR_MAX``) the memtile leaves room for above
        the A strips (an Out.RES: any, if they fit below its areas)."""
        a = self.area(self.strips[0].nbr)
        end = self.st_addr + (D.A_OBJ if self.norm else 0)
        return max((nr for nr in range(1, D.NR_MAX + 1) if end <= (a.base if a else D.out_ring(nr))), default=0)

    @property
    def kind(self) -> int:
        """The cores' command kind (fp32 C's, Out.QKV's and Out.SITU's their own pages: ``core.PAGES``)."""
        return {Out.QKV: K.K_QKV, Out.SITU: K.K_SITU}.get(self.out, K.K_GEMMF if self.f32 else K.K_GEMM)

    @property
    def kb(self) -> int:
        """The A operand's band pitch (bytes)."""
        return self.xpitch or self.nka * D.KT // 8 * 144

    @property
    def pb(self) -> int:
        """The output panels' band pitch (bytes; Out.SITU: the hidden channels', N / 2)."""
        return self.ypitch or self.N // (16 if self.out == Out.SITU else 8) * 144

    @property
    def tokens(self) -> int:
        """The padded tokens the tensors hold (whole strips)."""
        return 16 * self.bands

    def nres(self, nbr: int) -> int:
        """Residual A objects of a pass (three row blocks each; fp32 C: six 64-channel pieces, a row block's one, with
        ``part`` two)."""
        if self.out != Out.RES:
            return 0
        return -(-2 * nbr * (1 + self.part) // 6) if self.f32 else -(-2 * nbr // 3)

    def chunks(self, nbr: int) -> int:
        """Output chunks of a pass of a core (Out.QKV's K sums not included: ``pass_chunks``)."""
        if self.f32:
            return {Out.BF16: nbr, Out.BFP16: nbr // 2, Out.RES: nbr + nbr // 2}[self.out]
        return {Out.BF16: 2 * nbr, Out.BFP16: nbr, Out.RES: 3 * nbr, Out.QKV: nbr, Out.SITU: nbr // 2}[self.out]

    def pass_chunks(self, nbr: int, p: int) -> int:
        """Output chunks of pass p of a core (Out.QKV's K passes: the sums' chunk first)."""
        return self.chunks(nbr) + int(self.out == Out.QKV and self.pass_head(0, p)[0] == 1)

    # -- the tensors' bytes
    def x_bytes(self) -> int:
        """The A operand's panels (and the k-tiles past K a last object's padding reads)."""
        return self.bands * self.kb + D.BANDS * 1152

    def w_bytes(self) -> int:
        """A core row's weight image."""
        return self.npass * (int(self.hdr) + self.nbs) * D.Q

    def y_bytes(self) -> int:
        """The output's rows (or panels: Out.BFP16; Out.QKV: Q's and K's)."""
        if self.out in (Out.BFP16, Out.SITU):
            return self.bands * self.pb
        if self.out == Out.QKV:
            return self.tokens * 2 * self.heads * D.PASS // 8 * 9
        return (self.tokens // 8 + 2) * self.rbs

    def yp_bytes(self) -> int:
        return self.bands * self.pb

    def ks_bytes(self) -> int:
        """Out.QKV's K sums: per command, column and K pass the core rows' chunks (``ksums``)."""
        return len(self.strips) * COLS * self.heads // ROWS * ROWS * D.OCH

    def ks_lines(self) -> np.ndarray:
        """The byte offsets of the 64-byte lines that hold the K sums (each chunk's first 512 bytes: ``ksums``)."""
        return (np.arange(self.ks_bytes() // D.OCH, dtype=np.int64)[:, None] * D.OCH + np.arange(0, 512, 64)).ravel()

    def ksums(self, b: np.ndarray) -> np.ndarray:
        """The K sums' bytes -> per head the sums of its keys (fp32 (H, 128): every token's, the padding's included)."""
        v = np.asarray(b, np.uint8)[:self.ks_bytes()].reshape(-1, self.heads // ROWS, ROWS, D.OCH)[..., :512]
        return np.ascontiguousarray(v).view(np.float32).sum(0, dtype=np.float64).reshape(self.heads, D.PASS)

    def vt_keys(self, keys: int = 0) -> int:
        """Out.QKV: V^T's keys a d-band row (at least ``keys`` and the tokens, whole blocks of 64)."""
        return -(-max(keys, self.tokens) // 64) * 64

    def vt_bytes(self, vk: int) -> int:
        return self.heads * vk * D.PASS * 9 // 8

    # -- the cores' commands
    def command(self, key: tuple[int, int, int]) -> np.ndarray:
        """A strip's command slot (Q bytes); key (``cmd_keys``): the strip's tiles' bands, the previous strip's (the
        passes below a column's phase), the first pass's junk A objects."""
        nbr, nlo, junk0 = key
        w = np.zeros(D.Q // 4, np.int32)
        w[[K.C_KIND, K.C_NBR, K.C_KPO, K.C_NPASS, K.C_NKT, K.C_OUT, K.C_F32, K.C_JUNK0, K.C_JUNK, K.C_HDR, K.C_NORM,
           K.C_BIAS, K.C_NBW, K.C_NKB, K.C_PART, K.C_NBRLO]] = (
            self.kind, nbr, self.kpo, self.npass, self.nkt, OUT_CODE[self.out], self.f32, junk0, self.junk(nbr),
            int(self.hdr), self.norm, self.bias, self.nbw, self.nkb, self.part, nlo)
        w[K.C_NKR] = self.nro
        w[K.C_INVN] = np.float32(1 / self.K).view(np.int32)
        w[K.C_WALKS:K.C_WALKS + 21] = walks(self.f32, nbr)
        w[K.C_WALKLO:K.C_WALKLO + 7] = walks(self.f32, nlo)[:7]
        w[K.C_PHASE:K.C_PHASE + COLS] = self.phase
        return w.view(np.uint8)

    def tile_pass(self, si: int, c: int, p: int) -> tuple[int, int]:
        """Pass p of strip si's command at column c: its index among its tile's passes, and their count (``issue``)."""
        ph = self.phase[c]
        if p < ph:
            return (p, ph) if si == 0 else (self.npass - ph + p, self.npass)
        return p - ph, self.npass - ph if si == len(self.strips) - 1 and ph else self.npass

    def cmd_keys(self) -> list[tuple[int, int, int]]:
        """The keys of the command slots a dispatch of this GEMM may take (``command``)."""
        return sorted({(sp.nbr, self.strips[i - 1].nbr, j) for i, sp in enumerate(self.strips) for j in (0, 1)})

    def junk(self, nbr: int) -> int:
        """Junk A objects before each pass after the first (the A / B parity: ``seq``)."""
        return (int(self.hdr) + self.nbs - self.nka - self.nres(nbr)) % 2 if self.kpo == 1 else 0

    # -- the weights
    def pass_head(self, row: int, p: int) -> tuple[int, int]:
        """Out.QKV: core row ``row``'s pass p: its kind (0 Q, 1 K, 2 V) and head."""
        n = self.heads // ROWS
        return p // n, ROWS * (p % n) + row

    def weight_rows(self, row: int) -> np.ndarray:
        """Core row ``row``'s weight rows of its passes in order."""
        if self.out == Out.QKV:
            return np.concatenate([(self.heads * kind + h) * D.PASS + np.arange(D.PASS)
                                   for kind, h in (self.pass_head(row, p) for p in range(self.npass))])
        if self.out == Out.SITU:  # (C channel c: up (16-channel block parity 0) or gate of hidden 64 g + 16 (c // 32) ..)
            c = np.arange(D.PASS)
            j = 16 * (c // 32) + c % 16 + self.N // 2 * ((c // 16) % 2)
            return (64 * (row * self.npass + np.arange(self.npass))[:, None] + j).reshape(-1)
        return np.arange(row * self.npass * self.pc, (row + 1) * self.npass * self.pc)

    def jobs(self, w: object, images: list[tuple[str, int]]) -> list[tuple]:
        """The weight jobs (``vision.weights.Slots``' tuples) of W (a ``Wt`` or an array, (N, K)) into the core rows'
        images (name, byte offset). A job's pass is 128 rows of a slot: the pass's channels, or (fp32 C) its 64
        channels twice, a part of W for each of a slot's two k-tiles (``core``'s order: the slots of four k-tiles
        (0, 2) and (1, 3))."""
        w = as_wt(w)
        kw = w.shape[1] * w.inner
        assert w.shape[0] == self.N and kw <= self.K, (w.shape, self.N, self.K)

        def runs(p: object, cols: np.ndarray) -> np.ndarray:  # (a part's runs over the slots' columns: W's or -1)
            return _runs(np.where((cols >= 0) & (cols < kw), p.cols[np.clip(cols, 0, kw - 1)], -1))
        if self.f32:  # (per half h of the slots: its k-tiles, its 64 rows of the pass's 128)
            j = np.arange(self.nbs)
            halves = []
            for h in range(2):
                kts = 4 * (j // 2) + j % 2 + 2 * h
                cols = np.where(np.repeat(kts < self.nkt, D.KT), (kts[:, None] * D.KT + np.arange(D.KT)).reshape(-1), -1)
                v = np.arange(D.PASS)
                ch = np.where(v // self.pc == h, v % self.pc, -1)  # (a pass's row -> its channel, -1: the other half)
                halves.append((cols, (np.arange(self.npass)[:, None] * self.pc + ch).reshape(-1), ch >= 0))
        else:
            halves = [(np.arange(self.K), np.arange(self.npass * D.PASS), np.ones(D.PASS, bool))]
        uses = [(rr, np.tile(on, self.npass), p, r) for cols, rr, on in halves for p in w.parts
                if len(r := runs(p, cols))]
        out = []
        for row, (image, offset) in enumerate(images):
            idx = self.weight_rows(row)
            parts = []
            for rr, sel, p, r in uses:
                ch = np.where(sel, idx[np.where(sel, rr, 0)], 0)  # (the rows' output channels; off: any, masked)
                parts.append((p.source, p.scale, np.where(sel & (p.rows[ch] >= 0), p.rows[ch], -1).astype(np.int32),
                              r, np.ones(len(ch), np.float32) if p.rscale is None else
                              np.where(sel, p.rscale[ch], 1).astype(np.float32)))
            out.append((image, offset + int(self.hdr) * D.Q, self.npass, self.nbs, False, parts, D.PASS,
                        int(self.hdr) + self.nbs))
        return out

    # -- the tasks
    def issue(self, s: DitSeq, *, x: int, w: list[int], y: int, cmd: dict, par: list[int], res: int = 0,
              yp: int = 0, st: int = 0, st_rbs: int = 0, vt: int = 0, vk: int = 0, ks: int = 0, fence: bool = False,
              fence_res: bool = False) -> list[tuple[int, int, int]]:
        """The GEMM's tasks into the dispatch s: device addresses of x, the core rows' weights w, the outputs y (yp: an
        Out.RES's panels; vt: an Out.QKV's V^T, vk keys a row: ``vt_keys``; ks: its K sums, ``ks_bytes``), the residual
        res, a norm's statistics st (the residual stream's rows, st_rbs bytes a row block: the Out.RES GEMM's ``rbs``
        that wrote them); cmd: a command key (``cmd_keys``) -> its slot's device address; par: [the cores' A objects -
        B slots, mod 2] (kept across GEMMs); fence: the inputs are the dispatch's earlier GEMMs' outputs, so the first
        fills wait for their drains; fence_res: only the residual (a K part's partials), so its fills wait. Returns per
        strip its command's key.

        A norm's statistics (``norm``): per tile a memtile object at ``st_addr`` (per band [row block 2][core row 4]
        [token 8] fp32, gathered from the rows' paddings), filled before the tile's A strip (SE: the four rows' sends of
        the previous one done; SF: the rows' sends), which each core row takes with a junk object where the tile starts
        in a command (pass 0 and the column's phase).

        The A strip in the memtile: ``seg`` segments of its k-tiles, segment g [band][k-tile of g][k-step][half]
        (``seg_words`` each); per segment the gate turns the four rows' FREEs into the fill and the fill into their
        FULLs; a tile's first pass takes its row's FULL per segment, its last pass gives its FREE per segment.

        Phases (``phase``): the B streams carry strip i's command and every pass to all columns at once; column c's
        passes below its phase are the last ones of its previous tile (in the first strip: the first ones of the last
        strip's tile, whose other passes end the last strip). So the columns change tiles at different passes, and a
        column's A strip fills next to the weight streams and the other columns' MACs (eight fills at once, at every
        strip's end, starve the weight streams for longer than they take)."""
        if s.nr > self.max_nr():
            raise HardwareLimitError(f"output rings of {s.nr} chunks: this GEMM's strips leave room for "
                                     f"{self.max_nr()}")
        kb = self.kb  # (a band's bytes of x)
        vk = vk or self.vt_keys()
        nst = 2 * (1 + (np.array(self.phase) > 0)) * self.norm  # (per column the statistics and junk objects a strip)
        kpo, nbw, nkp, g, sw = self.kpo, self.nbw, self.nkp, self.seg, self.seg_words
        nks = nkp // g  # (k-tiles of a segment)
        ph = self.phase
        cmds = []
        for si, sp in enumerate(self.strips):
            lo = self.strips[si - 1]  # (the strip whose tiles the passes below a column's phase end)
            nbr, nres, area = sp.nbr, self.nres(sp.nbr), self.area(sp.nbr)
            s.segments(g, sw)
            j0 = (1 + int(self.hdr) - par[0]) % 2 if kpo == 1 else 0
            jp = self.junk(nbr)
            cmds.append((nbr, lo.nbr, j0))
            par[0] = (par[0] + j0 + (self.npass - 1) * jp + self.npass * (nkp // kpo + nres) - 1
                      - self.npass * (int(self.hdr) + self.nbs)) % 2
            for r in range(ROWS):  # (the B streams: the command, the passes' headers and k-tiles)
                s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": cmd[cmds[-1]], "nbytes": D.Q},
                                                     {"address": w[r], "nbytes": self.w_bytes()}]))
            nch = [sum(self.pass_chunks(lo.nbr if p < ph[c] else nbr, p) for p in range(self.npass))
                   for c in range(COLS)]
            for c in range(COLS):
                for r in range(ROWS):  # (what the cores' commands take and give: ``seq.DitSeq.check``)
                    s.core(c, r, a=j0 + (self.npass - 1) * jp + self.npass * (nkp // kpo + nres) + int(nst[c]),
                           b=1 + self.npass * (int(self.hdr) + self.nbs), o=nch[c])
            if fence and si == 0:
                s.fence()
            for c in range(COLS):  # (the fills of every column first: a drain may wait for the last GEMM's, ``seq``)
                if self.norm and ph[c]:
                    self._stats(s, c, lo, st=st, st_rbs=st_rbs)
                tiles = ([self.strips[-1]] if si == 0 and ph[c] else []) + [sp]  # (the tiles starting this strip)
                for i, t in enumerate(tiles):
                    if self.norm and i == len(tiles) - 1:  # (after the A fill of the passes below the phase: those
                        # wait for nothing the sends of this strip give)
                        self._stats(s, c, sp, st=st, st_rbs=st_rbs)
                    s.below(c, 4 * g * sw)
                    s.gate(c, g)
                    s.mem(c, 0, 4, Task([{"addr": 0, "nwords": t.nbr * nks * WALK, "iteration": (sw, g),
                                          "acquire": (D.L_FILL_OK, 1), "release": (D.L_FILL_DONE, 1)}], repeat=g))
                    fill = {"dims": (WALK, nks, WALK, kb // 4)} if nks > 1 else \
                        {"dims": (WALK, t.nbr, kb // 4, kb // 4)} if t.nbr > 1 else {}
                    s.shim(c, 1, 0, ShimTask([{"address": x + t.tile(c) * kb, "nbytes": t.nbr * nks * 1152, **fill,
                                               "iteration": (nks * WALK, g)}], repeat=g))
            if nres and fence_res and si == 0:
                s.fence()
            for c in range(COLS):
                s.mode(c, halves=self.halves, area=area)
            for c in range(COLS if nres else 0):
                # (the passes' residual objects, a row's pass its area: rbs 0 .. 3 nres - 1 of pass r npass + p (fp32
                # C: the tile's 2 nbr pieces of 64 channels, with part each followed by its partial, the rest of the
                # objects stale), each once the previous pass's outputs are drained; pushed before the sends that take
                # them: a wait for a send's BD never waits for an unpushed fill)
                och = D.OCH // 4
                if self.f32:
                    n1 = 2 * nbr * (1 + self.part)
                    nw, sh = n1 * och // 2, {"nbytes": ROWS * n1 * D.OCH // 2,
                                             "dims": (och // 2, n1, self.rbs // 4 // (1 + self.part), self.npass * och // 2),
                                             "iteration": (och // 2, self.npass)}
                else:
                    nw, sh = nres * D.A_OBJ // 4, {"nbytes": ROWS * 3 * nres * D.OCH,
                                                   "dims": (och, 3 * nres, self.rbs // 4, self.npass * och),
                                                   "iteration": (och, self.npass)}
                s.mem(c, 0, 4, Task([{"addr": area.base + r * area.na * D.OCH, "nwords": nw,
                                      "acquire": (D.L_RE + r, 2 * area.opp), "release": (D.L_RF + r, 1)}
                                     for r in range(ROWS)], repeat=self.npass))
                s.shim(c, 1, 0, ShimTask([{"address": res + 2 * sp.tile(c) * self.rbs, **sh}], repeat=self.npass))
            late: list[tuple[int, int, ShimTask]] = []  # (Out.QKV's drains: (start pass, column, task), ``_drains_qkv``)
            for c in range(COLS):
                for r in range(ROWS):
                    s.receive(c, r, nch[c])
                s.drain(c, nch[c])
                ksc = ks + (si * COLS + c) * self.heads * D.OCH  # (the column's K sums of this command)
                if ph[c]:
                    self._drains(s, c, lo.tile(c), lo.nbr, passes=(0, ph[c]), y=y, yp=yp, vt=vt, vk=vk, ks=ksc,
                                 late=late)
                self._drains(s, c, sp.tile(c), nbr, passes=(ph[c], self.npass), y=y, yp=yp, vt=vt, vk=vk, ks=ksc,
                             late=late)
            seg = {"addr": 0, "nwords": sw, "dims": mdims((WALK, 1), (nbw, nks * WALK), (nks, WALK)),
                   "iteration": (sw, g)}
            whole = {"addr": 0, "nwords": g * sw, "dims": mdims((WALK, 1), (nbw, nks * WALK), (nks, WALK), (g, sw))}
            seg, whole = ({k: v for k, v in bd.items() if v is not None} for bd in (seg, whole))
            junk = {"addr": 0, "nwords": D.A_OBJ // 4}
            stat = {"addr": self.st_addr, "nwords": D.A_OBJ // 4, "acquire": (D.L_SF, 1), "release": (D.L_SE, 1)}
            # (per column its sends: a tile's first pass, its last, the middle ones of one tile and cycle in one task
            # (the cycle's first pass alone: its junk); pushed in rounds of the passes they start at, over the columns
            # and rows, so that a queue's wait waits for work every core can do)
            rounds: dict[int, list[tuple[int, int, int, int]]] = {}  # start pass -> (column, tile pass, its passes, runs)
            for c in range(COLS):
                p = 0
                while p < self.npass:
                    q, nq = self.tile_pass(si, c, p)
                    e = p + 1
                    while p and 0 < q < nq - 1 and e < self.npass and e != ph[c] \
                            and self.tile_pass(si, c, e)[0] < nq - 1:
                        e += 1
                    rounds.setdefault(p, []).append((c, q, nq, e - p))
                    p = e
            late.sort(key=lambda t: t[0])
            for p in sorted(rounds):
                while late and late[0][0] <= p:
                    s.shim(late[0][1], 0, 0, late.pop(0)[2])
                for c, q, nq, runs in rounds[p]:
                    sts = [stat, junk] if self.norm and p in (0, ph[c]) else []  # (runs > 1: neither)
                    for r in range(ROWS):
                        rs = [{"addr": area.base + r * area.na * D.OCH, "nwords": nres * D.A_OBJ // 4,
                               "acquire": (D.L_RF + r, 1)}] if nres else []
                        if 0 < q < nq - 1:
                            s.mem(c, 1, r, Task([junk] * (j0 if p == 0 else jp) + sts + [whole] + rs, repeat=runs))
                            continue
                        if (j0 if p == 0 else jp) or sts:
                            s.mem(c, 1, r, Task([junk] * (j0 if p == 0 else jp) + sts))
                        kt = dict(seg)  # (per segment: the row's FULL taken (first pass), its FREE given (last))
                        if q == 0:
                            kt["acquire"] = (D.L_FULL + r, 1)
                        if q == nq - 1:
                            kt["release"] = (D.L_FREE + r, 1)
                        s.mem(c, 1, r, Task([kt], repeat=g))
                        if rs:
                            s.mem(c, 1, r, Task(rs))
            for _, c, task in late:
                s.shim(c, 0, 0, task)
        return cmds

    def _stats(self, s: DitSeq, c: int, t: Strip, *, st: int, st_rbs: int) -> None:
        """Column c's fill of tile t's statistics (``issue``): row block q's records of core rows 0 .. 3, each in the
        padding of the half (r + 1) K / 256 - 1 of the rows (the last pass of the residual GEMM's core row r)."""
        s.below(c, self.st_addr + D.A_OBJ)
        s.mem(c, 0, 4, Task([{"addr": self.st_addr, "nwords": 64 * t.nbr, "acquire": (D.L_SE, ROWS),
                              "release": (D.L_SF, ROWS)}]))
        nh = self.K // 256  # (a core row's halves of 1152 B)
        s.shim(c, 1, 0, ShimTask([{"address": st + 2 * t.tile(c) * st_rbs + (nh - 1) * 1152 + 1024,
                                   "nbytes": 256 * t.nbr, "dims": (8, ROWS, nh * 288, st_rbs // 4)}]))

    def _drains(self, s: DitSeq, c: int, b0: int, nbr: int, *, passes: tuple[int, int], y: int, yp: int,
                vt: int, vk: int, ks: int, late: list[tuple[int, int, ShimTask]]) -> None:
        """Column c's shim tasks of the drained chunks of passes [p0, p1) of its tile from band b0 (a round: core rows
        0 .. 3), per pass p: rows (row block q of row r -> rb 2 b0 + q, pass r npass + p) then panels (band q -> band
        b0 + q). Of drained pieces (``halves``: a round a piece of each row): fp32 C's rows (row block q -> rb 2 b0 + q,
        64-channel half r npass + p), then panels (band q -> band b0 + q, k-steps 8 (r npass + p) ..); Out.SITU's
        panels the same. Out.QKV: ``_drains_qkv``."""
        if self.out == Out.QKV:
            self._drains_qkv(s, c, b0, nbr, passes=passes, y=y, vt=vt, vk=vk, ks=ks, late=late)
            return
        och = D.OCH // 4
        u = och // 2 if self.halves else och  # (a round's piece, its words)
        p0, np_ = passes[0], passes[1] - passes[0]
        rows = {"address": y + 2 * b0 * self.rbs + 4 * u * p0, "nbytes": 2 * nbr * ROWS * 4 * u,
                "dims": (u, ROWS, self.npass * u, self.rbs // 4), "iteration": (u, np_)}
        pb = self.pb
        pan = {"address": (yp if self.out == Out.RES else y) + b0 * pb + 4 * u * p0, "nbytes": nbr * ROWS * 4 * u,
               "dims": (u, ROWS, self.npass * u, pb // 4), "iteration": (u, np_)}
        chain = {Out.BF16: [rows], Out.BFP16: [pan], Out.SITU: [pan], Out.RES: [rows, pan]}[self.out]
        s.shim(c, 0, 0, ShimTask(chain, repeat=np_))

    def _drains_qkv(self, s: DitSeq, c: int, b0: int, nbr: int, *, passes: tuple[int, int], y: int, vt: int,
                    vk: int, ks: int, late: list[tuple[int, int, ShimTask]]) -> None:
        """``_drains`` of an Out.QKV into ``late`` as (start pass, column, task), which ``issue`` pushes before the
        first round of sends at or after the start pass, so that a push waiting for a queue entry or a BD waits only for
        passes whose sends are pushed: a task per run of Q's or K's passes (a round: four heads' chunks of band q ->
        band b0 + q; a pass the next four heads; K's passes first their sums' round -> ks + its K pass's ROWS chunks),
        V^T's a task per run, or per pass where four heads' rows are past a BD iteration's step (a round: four heads'
        chunks, a chunk's 8 d-bands -> those rows' key panels 2 (b0 + q) ..: the heads' d-band rows one stride
        apart)."""
        u, n, H = D.OCH // 4, self.heads // ROWS, self.heads
        pq = 2 * H * D.OCH  # (y's band)
        vd = vk // 8 * 144  # (a V^T d-band row)
        p = passes[0]
        while p < passes[1]:
            kind, h0 = self.pass_head(0, p)
            e = min(passes[1], (kind + 1) * n)
            if kind < 2:
                sums = [{"address": ks + (p - n) * ROWS * D.OCH, "nbytes": ROWS * D.OCH,
                         "iteration": (ROWS * u, e - p)}] if kind == 1 else []
                late.append((p, c, ShimTask([*sums, {"address": y + b0 * pq + (kind * H + h0) * D.OCH,
                                                     "nbytes": nbr * ROWS * D.OCH, "dims": (u, ROWS, u, pq // 4),
                                                     "iteration": (ROWS * u, e - p)}], repeat=e - p)))
            else:
                run = e - p if 2 * ROWS * vd <= 1 << 20 else 1
                for q in range(p, e, run):
                    m = min(run, e - q)
                    late.append((q, c, ShimTask([{"address": vt + self.pass_head(0, q)[1] * 8 * vd + b0 * 288,
                                                  "nbytes": nbr * ROWS * D.OCH, "dims": (72, 8 * ROWS, vd // 4, 72),
                                                  **({"iteration": (2 * ROWS * vd, m)} if m > 1 else {})}],
                                                repeat=m)))
            p = e


_SLOT_ROWS: dict[tuple, np.ndarray] = {}


def _slot_rows(g: Gemm) -> np.ndarray:
    """(ROWS, passes, channels) W's rows of each pass's header channels (kept per shape)."""
    key = (g.out, g.N, g.npass, g.pc, g.heads)
    if (rows := _SLOT_ROWS.get(key)) is None:
        rows = _SLOT_ROWS[key] = np.stack([g.weight_rows(r).reshape(g.npass, -1)[:, :g.pc] for r in range(ROWS)])
    return rows


def header_slots(g: Gemm, *, bias: np.ndarray | None = None, gate: np.ndarray | None = None,
                 fac: np.ndarray | None = None, v: np.ndarray | None = None) -> np.ndarray:
    """A weight image's header slots, (ROWS, passes, ``HDR_BYTES``) bytes, of vectors over the output channels (N
    each; None: zeros): per pass its channels' (W's rows') bias, gate and next-norm factors, bf16 at bytes 0, 256 and
    512, then the norm's v, fp32 at 768 (a 64-channel pass: the first 64 of each). Vectors (n, N): n images' slots at
    once (the vectors' leading dimensions broadcast), (n, ROWS, passes, ``HDR_BYTES``)."""
    rows = _slot_rows(g)
    lead = np.broadcast_shapes(*(np.shape(x)[:-1] for x in (bias, gate, fac, v) if x is not None))
    out = np.zeros(lead + (ROWS, g.npass, HDR_BYTES), np.uint8)
    for i, x in enumerate((bias, gate, fac)):
        if x is not None:
            out[..., 256 * i:256 * i + 2 * g.pc] = np.take(np.asarray(x, np.float32), rows, -1).astype(bfloat16).view(
                np.uint8)
    if v is not None:
        out[..., 768:768 + 4 * g.pc] = np.take(np.asarray(v, np.float32), rows, -1).view(np.uint8)
    return out


def qkv_slots(g: Gemm, *, q_norm: np.ndarray, k_norm: np.ndarray, c: np.ndarray | None = None,
              v: np.ndarray | None = None) -> np.ndarray:
    """An Out.QKV GEMM's header slots (``header_slots``' layout): Q's passes q_norm in the bias field, their kind
    (``core.QKV_Q``, ``QKV_K``, ``QKV_V``) and scale (fp32: Q's log2(e) / sqrt(128)) at words ``core.H_KIND`` /
    ``H_SCALE``, K's k_norm and their head's mean key c (H, 128: K smoothing; None: zeros) in the factors' field, V's
    none; each the norm's v of its rows (N; a norm GEMM). q_norm, k_norm: a head's 128 weights. With a leading
    dimension n on every argument (q_norm, k_norm (n, 128), c (n, H, 128), v (n, N)): n images' slots."""
    kind, head = np.array([[g.pass_head(r, p) for p in range(g.npass)] for r in range(ROWS)]).transpose(2, 0, 1)
    q_norm, k_norm = np.asarray(q_norm, np.float32), np.asarray(k_norm, np.float32)
    lead = q_norm.shape[:-1]
    w = np.stack([q_norm, k_norm, np.zeros_like(q_norm)], -2)  # (..., 3, 128)
    cm = np.zeros(lead + (g.heads, D.PASS), np.float32) if c is None else np.asarray(c, np.float32)
    out = header_slots(g, v=v) if v is not None else np.zeros(lead + (ROWS, g.npass, HDR_BYTES), np.uint8)
    out[..., :256] = np.take(w, kind, -2).astype(bfloat16).view(np.uint8)
    out[..., 512:768] = np.where((kind == 1)[..., None], np.take(cm, head, -2), 0).astype(bfloat16).view(np.uint8)
    code = np.array([K.QKV_Q, K.QKV_K, K.QKV_V], np.int32)[kind]
    scale = np.where(kind == 0, np.float32(np.log2(np.e) / np.sqrt(D.PASS)), np.float32(1)).astype(np.float32)
    out[..., 4 * K.H_KIND:4 * K.H_KIND + 8] = np.stack([code, scale.view(np.int32)], -1).view(np.uint8)
    return out


@functools.cache
def nop(junk: int = 0) -> np.ndarray:
    """A NOP command (junk: the A objects it takes and gives back)."""
    w = np.zeros(D.Q // 4, np.int32)
    w[[K.C_KIND, K.N_JUNK]] = K.K_NOP, junk
    return w.view(np.uint8)


__all__ = ["Gemm", "Out", "Strip", "Wt", "from_panels", "from_xrows", "header_slots", "nop", "pack_panels", "panels",
           "plane", "qkv_slots", "row_stats", "set_row_stats", "strips", "walks", "xplanes", "xrows"]

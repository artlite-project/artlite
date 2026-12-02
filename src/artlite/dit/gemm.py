"""The DiT overlay's GEMM (``Gemm``): y = x W^T of M tokens in DDR, its layouts' host packers and its weight jobs.

Mapping (``design``): strips of 8 x m tokens, column c the c-th tile of m (``Strip``); core (c, r) computes core row
r's ``npass`` passes of 128 output channels (global pass r npass + p) for its column's tile, over the K / 64 k-tiles of
its A strip (in the memtile: [band][k-step K / 8][half 2] panels, the column's bands; filled once a strip) and the
row's weights (its B stream: per pass ``hdr`` header slots, then the pass's k-tiles). Strips take at most 6 bands
(m 96) with bf16 C, 3 (m 48) with fp32 C; the M tokens' bands spread evenly over the fewest strips.

DDR layouts (``panels`` / ``xrows`` and their inverses: the tests', the host's boundaries):
- panels (a GEMM's A, an ``O_BFP16`` output): bfp16 [band][k-step C / 8][half 2][8 tokens][9 B];
- rows (bf16: the residual stream, an ``O_BF16`` output): [row block (8 tokens)][pass C / 128][``OCH``]: a chunk's
  2048 B are [h 2][block 4][cb 2][token 8][ch 8] (the pass's channel 16 (2 block + h) + 8 cb + ch), then 256 B of
  padding;
- statistics (``stats``): per tile (strip-major, column-minor) [core row 4][``OCH``]: the tile's tokens' fp32 sums of
  x'^2 over the row's channels first.
- weights of core row r (``weights``): [pass][hdr header slots | k-tile slots], a slot [16-channel block 8][k-step 8]
  [half 2][8 outputs][9 B]; a header [bias | gate | factors] bf16 [3][128] (``header``).
A LoRA's extra rank columns are K columns like the others (x's panels and W's columns: the main GEMM's K + rank).
"""

import functools
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from ml_dtypes import bfloat16

from ..operators import bfp16 as _bfp16
from ..operators.design import COLS, ROWS
from ..txn import HardwareLimitError
from ..vision.weights import Wt, as_wt
from . import core as K
from . import design as D
from .seq import DitSeq, ShimTask, Task

PANEL = 72
WALK = 8 * 36  # (words of a band's k-tile: 8 k-steps x 2 panels)


class Out(StrEnum):
    BF16 = "bf16"
    BFP16 = "bfp16"
    RES = "res"


OUT_CODE = {Out.BF16: K.O_BF16, Out.BFP16: K.O_BFP16, Out.RES: K.O_RES}


# -- layouts (host)

def panels(x: np.ndarray) -> np.ndarray:
    """(tokens, C) -> panels [band][C / 8][half 2][8][9] (bytes; tokens a multiple of 16)."""
    t, c = x.shape
    v = np.asarray(x, np.float32).reshape(t // 16, 2, 8, c // 8, 8).transpose(0, 3, 1, 2, 4)
    return _bfp16.block_bytes(v).reshape(-1)


def from_panels(b: np.ndarray, tokens: int, c: int) -> np.ndarray:
    raw = np.asarray(b, np.uint8)[:tokens * c // 8 * 9].reshape(tokens // 16, c // 8, 2, 8, 9)
    v = _bfp16.block_values(raw)
    return np.ascontiguousarray(v.transpose(0, 2, 3, 1, 4)).reshape(tokens, c)


def xrows(x: np.ndarray) -> np.ndarray:
    """(tokens, C) -> bf16 rows [rb][C / 128][OCH] (bytes; tokens a multiple of 8, C of 128)."""
    t, c = x.shape
    v = np.asarray(x, np.float32).astype(bfloat16).reshape(t // 8, 8, c // 128, 4, 2, 2, 8)  # rb tok p blk h cb ch
    v = np.ascontiguousarray(v.transpose(0, 2, 4, 3, 5, 1, 6)).reshape(t // 8, c // 128, -1)  # rb p h blk cb tok ch
    out = np.zeros((t // 8, c // 128, D.OCH), np.uint8)
    out[..., :D.RB_BYTES] = v.view(np.uint8)
    return out.reshape(-1)


def from_xrows(b: np.ndarray, tokens: int, c: int) -> np.ndarray:
    raw = np.asarray(b, np.uint8)[:tokens // 8 * c // 128 * D.OCH].reshape(tokens // 8, c // 128, D.OCH)
    v = np.ascontiguousarray(raw[..., :D.RB_BYTES]).view(bfloat16).astype(np.float32)
    v = v.reshape(tokens // 8, c // 128, 2, 4, 2, 8, 8)  # rb p h blk cb tok ch
    return np.ascontiguousarray(v.transpose(0, 5, 1, 3, 2, 4, 6)).reshape(tokens, c)


def header(bias: np.ndarray | None = None, gate: np.ndarray | None = None, fac: np.ndarray | None = None) -> np.ndarray:
    """A pass's header slot (Q bytes): its 128 channels' bias, gate and next-norm factors, bf16 (zeros where None)."""
    out = np.zeros(D.Q, np.uint8)
    for i, v in enumerate((bias, gate, fac)):
        if v is not None:
            out[256 * i:256 * (i + 1)] = np.asarray(v, np.float32).astype(bfloat16).view(np.uint8)
    return out


# -- the plan

@dataclass(frozen=True)
class Strip:
    """A strip: its first band, its tiles' bands (nbr per column)."""

    band0: int
    nbr: int

    def tile(self, col: int) -> int:
        """Column col's first band."""
        return self.band0 + col * self.nbr


def strips(m: int, nbr_max: int) -> list[Strip]:
    """The strips of m tokens (bands of 16, a multiple of 8 of them: padded) at most nbr_max bands a tile."""
    q = -(-m // (16 * COLS))  # (bands per column)
    s = -(-q // nbr_max)
    out, b = [], 0
    for i in range(s):
        n = q // s + (1 if i < q % s else 0)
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


def walks(f32: bool) -> np.ndarray:
    """The MAC's walks (``core.C_WALKS``: three dims_3d_t): per 16-row band, blocks 0 .. 7 (h fastest: the C halves
    alternate); A rewinds the band's 16 panels per block, B continues and rewinds 8 blocks per band; C (elements):
    half h at HO, block j at 128 j, band at 1024."""
    ho = D.C_HALF // (4 if f32 else 2)
    w = [(1, -1152, 3, -1152, 0), (1, 0, 3, 0, -8 * 1152), (1, ho, 3, 128 - ho, 1024 - 3 * 128 - ho)]
    return np.array([x for d in w for x in (*d, 0, 0)], np.int64).astype(np.int32)


@dataclass
class Gemm:
    """y = x W^T over M tokens: K (a multiple of 64; a LoRA's rank columns included), N output channels (a multiple of
    4 x 128), ``out`` the epilogue (``core``), f32: an fp32 C tile (m <= 48), hdr: a header slot per pass (bias,
    gate, factors), bias: C starts from it, stats: the x'^2 records (``Out.RES``). DDR: x the panels of the A operand,
    w per core row its weight image, y the output (rows, or panels: ``Out.BFP16``; ``Out.RES``: rows y and panels yp),
    res the residual's rows, st the statistics."""

    M: int
    K: int
    N: int
    out: Out = Out.BF16
    f32: bool = False
    hdr: bool = False
    bias: bool = False
    stats: bool = False

    def __post_init__(self) -> None:
        self.out = Out(self.out)
        if self.K % D.KT or self.N % (ROWS * D.PASS):
            raise HardwareLimitError(f"a DiT GEMM of K {self.K}, N {self.N}: K a multiple of 64, N of {ROWS * D.PASS}")
        if self.out == Out.RES and not self.hdr:
            raise HardwareLimitError("the residual epilogue takes its gate and factors from a header")
        self.nkt = self.K // D.KT
        self.npass = self.N // (ROWS * D.PASS)
        self.nbr_max = D.M_F32 // 16 if self.f32 else D.M_BF16 // 16
        self.strips = strips(self.M, self.nbr_max)
        self.bands = sum(COLS * s.nbr for s in self.strips)
        if self.max_nr() < 2:
            raise HardwareLimitError(f"a DiT GEMM of K {self.K}: its A strips and rings past the memtile")

    def top(self, nbr: int, nr: int) -> int:
        """The memtile bytes below the rings of a strip of tiles of nbr bands with output rings of nr chunks."""
        return D.res_ring(self.nres(nbr), nr) if self.out == Out.RES else D.out_ring(nr)

    def max_nr(self) -> int:
        """The deepest output rings (chunks a core row, at most ``design.NR_MAX``) the memtile leaves room for."""
        return max((nr for nr in range(1, D.NR_MAX + 1)
                    if all(self.strip_bytes(s.nbr) <= self.top(s.nbr, nr) for s in self.strips)), default=0)

    @property
    def tokens(self) -> int:
        """The padded tokens the tensors hold (whole strips)."""
        return 16 * self.bands

    @staticmethod
    def kpo(nbr: int) -> tuple[int, int]:
        """(k-tiles per A object, bands an A object's k-tile walks) of tiles of nbr bands."""
        return (D.BANDS // nbr, nbr) if D.BANDS % nbr == 0 else (1, D.BANDS)

    def nkp(self, nbr: int) -> int:
        """The k-tiles of a pass's A objects (the last one's padding included)."""
        kpo = self.kpo(nbr)[0]
        return -(-self.nkt // kpo) * kpo

    def seg(self, nbr: int) -> int:
        """Segments of a strip of tiles of nbr bands: ``design.SEG``, or fewer where its objects do not divide."""
        nobj = self.nkp(nbr) // self.kpo(nbr)[0]
        return next(g for g in (D.SEG, 2, 1) if nobj % g == 0)

    def strip_bytes(self, nbr: int) -> int:
        """Memtile bytes of an A strip: its k-tiles of the bands an object walks."""
        return self.kpo(nbr)[1] * self.nkp(nbr) * 1152

    def nres(self, nbr: int) -> int:
        """Residual A objects of a pass (three row blocks each)."""
        return -(-2 * nbr // 3) if self.out == Out.RES else 0

    def chunks(self, nbr: int) -> int:
        """Output chunks of a pass of a core."""
        return {Out.BF16: 2 * nbr, Out.BFP16: nbr, Out.RES: 3 * nbr}[self.out]

    # -- the tensors' bytes
    def x_bytes(self) -> int:
        """The A operand's panels (and the k-tiles past K a last object's padding reads)."""
        return self.tokens * self.K // 8 * 9 + D.BANDS * 1152

    def w_bytes(self) -> int:
        """A core row's weight image."""
        return self.npass * (int(self.hdr) + self.nkt) * D.Q

    def y_bytes(self) -> int:
        """The output's rows (or panels: Out.BFP16)."""
        if self.out == Out.BFP16:
            return self.tokens * self.N // 8 * 9
        return (self.tokens // 8 + 2) * self.N // D.PASS * D.OCH

    def yp_bytes(self) -> int:
        return self.tokens * self.N // 8 * 9

    def st_bytes(self) -> int:
        return len(self.strips) * COLS * ROWS * D.OCH

    # -- the cores' commands
    def command(self, nbr: int, junk0: int) -> np.ndarray:
        """The strip's command slot (Q bytes)."""
        w = np.zeros(D.Q // 4, np.int32)
        kpo, _ = self.kpo(nbr)
        w[[K.C_KIND, K.C_NBR, K.C_KPO, K.C_NPASS, K.C_NKT, K.C_OUT, K.C_F32, K.C_NRES, K.C_JUNK0, K.C_JUNK, K.C_HDR,
           K.C_STATS, K.C_BIAS]] = (K.K_GEMM, nbr, kpo, self.npass, self.nkt, OUT_CODE[self.out], self.f32,
                                    self.nres(nbr), junk0, self.junk(nbr), int(self.hdr), self.stats, self.bias)
        w[K.C_WALKS:K.C_WALKS + 21] = walks(self.f32)
        return w.view(np.uint8)

    def junk(self, nbr: int) -> int:
        """Junk A objects before each pass after the first (the A / B parity: ``seq``)."""
        return (int(self.hdr) + self.nres(nbr)) % 2 if self.kpo(nbr)[0] == 1 else 0

    # -- the weights
    def weight_rows(self, row: int) -> np.ndarray:
        """Core row ``row``'s weight rows of its passes in order."""
        return np.arange(row * self.npass * D.PASS, (row + 1) * self.npass * D.PASS)

    def jobs(self, w: object, images: list[tuple[str, int]]) -> list[tuple]:
        """The weight jobs (``vision.weights.Slots``' tuples) of W (a ``Wt`` or an array, (N, K)) into the core rows'
        images (name, byte offset)."""
        w = as_wt(w)
        assert w.shape[0] == self.N and w.shape[1] * w.inner <= self.K, (w.shape, self.N, self.K)
        from ..vision.weights.jobs import _runs
        cols = np.concatenate([np.arange(w.shape[1] * w.inner), np.full(self.K - w.shape[1] * w.inner, -1)])
        parts = [(p, _runs(np.where(cols >= 0, p.cols[np.maximum(cols, 0)], -1))) for p in w.parts]
        parts = [(p, r) for p, r in parts if len(r)]
        out = []
        for row, (image, offset) in enumerate(images):
            idx = self.weight_rows(row)
            out.append((image, offset + int(self.hdr) * D.Q, self.npass, self.nkt, False,
                        [(p.source, p.scale, np.where(p.rows[idx] >= 0, p.rows[idx], -1).astype(np.int32), r,
                          np.ones(len(idx), np.float32) if p.rscale is None else p.rscale[idx]) for p, r in parts],
                        D.PASS, int(self.hdr) + self.nkt))
        return out

    # -- the tasks
    def issue(self, s: DitSeq, *, x: int, w: list[int], y: int, cmd: dict, par: list[int], res: int = 0,
              yp: int = 0, st: int = 0) -> list[tuple[int, int]]:
        """The GEMM's tasks into the dispatch s: device addresses of x, the core rows' weights w, the outputs y (yp: an
        Out.RES's panels; st: its statistics), the residual res; cmd: (nbr, junk0) -> a command slot's device address
        (``commands``); par: [the cores' A objects - B slots, mod 2] (kept across GEMMs). Returns per strip its
        command's (bands, first junk objects).

        The A strip in the memtile: ``seg`` segments of its k-tiles, segment g [band][k-tile of g][k-step][half]
        (``strip_bytes``); per segment the gate turns the four rows' FREEs into the fill and the fill into their FULLs;
        a row's first pass takes its FULL per segment, its last pass gives its FREE per segment."""
        if s.nr > self.max_nr():
            raise HardwareLimitError(f"output rings of {s.nr} chunks: this GEMM's strips leave room for "
                                     f"{self.max_nr()}")
        kb = self.K // 8 * 144  # (a band's bytes of x)
        npr = self.N // D.PASS  # (the output's passes)
        cmds = []
        for si, sp in enumerate(self.strips):
            nbr = sp.nbr
            kpo, nbw = self.kpo(nbr)
            nkp, nres, g = self.nkp(nbr), self.nres(nbr), self.seg(nbr)
            nks = nkp // g  # (k-tiles of a segment)
            sw = nbw * nks * WALK  # (a segment's words)
            s.segments(g)
            j0 = (1 + int(self.hdr) - par[0]) % 2 if kpo == 1 else 0
            jp = self.junk(nbr)
            cmds.append((nbr, j0))
            par[0] = (par[0] + j0 + (self.npass - 1) * jp + self.npass * (nkp // kpo + nres) - 1
                      - self.npass * (int(self.hdr) + self.nkt)) % 2
            for r in range(ROWS):  # (the B streams: the command, the passes' headers and k-tiles)
                s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": cmd[nbr, j0], "nbytes": D.Q},
                                                     {"address": w[r], "nbytes": self.w_bytes()}]))
            nch = self.npass * self.chunks(nbr) + int(self.stats)
            for c in range(COLS):
                for r in range(ROWS):  # (what the cores' commands take and give: ``seq.DitSeq.check``)
                    s.core(c, r, a=j0 + (self.npass - 1) * jp + self.npass * (nkp // kpo + nres),
                           b=1 + self.npass * (int(self.hdr) + self.nkt), o=nch)
            for c in range(COLS):
                b0 = sp.tile(c)
                s.gate(c, g)
                s.mem(c, 0, 4, Task([{"addr": 0, "nwords": nbr * nks * WALK, "iteration": (sw, g),
                                      "acquire": (D.L_FILL_OK, 1), "release": (D.L_FILL_DONE, 1)}], repeat=g))
                fill = {"dims": (WALK, nks, WALK, kb // 4)} if nks > 1 else {"dims": (WALK, nbr, kb // 4, kb // 4)} \
                    if nbr > 1 else {}
                s.shim(c, 1, 0, ShimTask([{"address": x + b0 * kb, "nbytes": nbr * nks * 1152, **fill,
                                           "iteration": (nks * WALK, g)}], repeat=g))
                for r in range(ROWS):
                    s.receive(c, r, nch)
                s.drain(c, nch)
                self._drains(s, c, b0, nbr, y=y, yp=yp, npr=npr)
                if self.stats:
                    s.shim(c, 0, 0, ShimTask([{"address": st + (si * COLS + c) * ROWS * D.OCH,
                                               "nbytes": ROWS * D.OCH}]))
            seg = {"addr": 0, "nwords": sw, "dims": mdims((WALK, 1), (nbw, nks * WALK), (nks, WALK)),
                   "iteration": (sw, g)}
            whole = {"addr": 0, "nwords": g * sw, "dims": mdims((WALK, 1), (nbw, nks * WALK), (nks, WALK), (g, sw))}
            seg, whole = ({k: v for k, v in bd.items() if v is not None} for bd in (seg, whole))
            junk = {"addr": 0, "nwords": D.A_OBJ // 4}
            # (in rounds over the columns and rows, so that a queue's wait waits for work every core can do: the first
            # pass, the middle ones in one task, the last)
            rounds = [0, 1, self.npass - 1] if self.npass > 2 else list(range(self.npass))
            for p in rounds:
                for c in range(COLS):
                    for r in range(ROWS):
                        rs = [{"addr": D.res_ring(nres, s.nr) + r * nres * D.A_OBJ, "nwords": nres * D.A_OBJ // 4,
                               "acquire": (D.L_RF + r, 1), "release": (D.L_RE + r, 1)}] if nres else []
                        if 0 < p < self.npass - 1:
                            s.mem(c, 1, r, Task([junk] * jp + [whole] + rs, repeat=self.npass - 2))
                            continue
                        if j0 if p == 0 else jp:
                            s.mem(c, 1, r, Task([junk]))
                        kt = dict(seg)  # (per segment: the row's FULL taken (first pass), its FREE given (last))
                        if p == 0:
                            kt["acquire"] = (D.L_FULL + r, 1)
                        if p == self.npass - 1:
                            kt["release"] = (D.L_FREE + r, 1)
                        s.mem(c, 1, r, Task([kt], repeat=g))
                        if rs:
                            s.mem(c, 1, r, Task(rs))
            for c in range(COLS):
                if nres:  # (the passes' residual objects, a row's pass a slot: rbs 0 .. 3 nres - 1 of pass r npass + p)
                    s.mem(c, 0, 4, Task([{"addr": D.res_ring(nres, s.nr) + r * nres * D.A_OBJ,
                                          "nwords": nres * D.A_OBJ // 4, "acquire": (D.L_RE + r, 1),
                                          "release": (D.L_RF + r, 1)} for r in range(ROWS)], repeat=self.npass))
                    och = D.OCH // 4
                    s.shim(c, 1, 0, ShimTask([{"address": res + 2 * sp.tile(c) * npr * D.OCH,
                                               "nbytes": ROWS * 3 * nres * D.OCH,
                                               "dims": (och, 3 * nres, npr * och, self.npass * och),
                                               "iteration": (och, self.npass)}], repeat=self.npass))
        return cmds

    def _drains(self, s: DitSeq, c: int, b0: int, nbr: int, *, y: int, yp: int, npr: int) -> None:
        """Column c's shim tasks of the drained chunks (a round: core rows 0 .. 3), per pass: rows (row block q of
        row r -> rb 2 b0 + q, pass r npass + p) then panels (band q -> band b0 + q)."""
        och = D.OCH // 4
        rows = {"address": y + 2 * b0 * npr * D.OCH, "nbytes": 2 * nbr * ROWS * D.OCH,
                "dims": (och, ROWS, self.npass * och, npr * och), "iteration": (och, self.npass)}
        pb = self.N // 8 * 144

        def pan(addr: int) -> dict:
            return {"address": addr + b0 * pb, "nbytes": nbr * ROWS * D.OCH,
                    "dims": (och, ROWS, self.npass * och, pb // 4), "iteration": (och, self.npass)}
        chain = {Out.BF16: [rows], Out.BFP16: [pan(y)], Out.RES: [rows, pan(yp)]}[self.out]
        s.shim(c, 0, 0, ShimTask(chain, repeat=self.npass))


@functools.cache
def nop() -> np.ndarray:
    w = np.zeros(D.Q // 4, np.int32)
    w[K.C_KIND] = K.K_NOP
    return w.view(np.uint8)


__all__ = ["Gemm", "Out", "Strip", "Wt", "from_panels", "from_xrows", "header", "nop", "panels", "strips", "walks",
           "xrows"]

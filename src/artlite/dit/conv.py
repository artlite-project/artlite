"""The DiT overlay's convolutions (``Conv``): 3 x 3 / 1 x 1 convolutions of images in DDR, their layout's host packers
and their weight jobs (a VAE decoder's: ``models.moss_image.vae``).

Levels (``Level``): an image of h x w pixels as rows of ``lg`` groups of 16 lanes, group g lane l the pixel x = g + lg l
(a row's last lanes past w are pads). A pixel's left / right neighbour is the previous / next group's same lane, except
at a row's ends: group 0's left neighbours are group lg - 1's lanes one lane down (lane 0's: the zero padding), group lg
- 1's right ones group 0's one lane up. So a 3 x 3 tap's window of consecutive groups is a run of groups, two of them
(at the ends) shifted by a lane (``core``'s K_CONV shifts them in its A objects).

The layout P of every tensor: bfp16 [row][group ``ga``][k-step C / 8][half 2][8 tokens][9 B] (a group's 16 tokens'
panels: ``gpitch`` = 18 C bytes), rows y + 1 for the image's rows y (row 0 and the rows past h zero: the convolutions'
padding), groups past lg zero. A tensor that a convolution of s = Cout / 96 slices writes stores its channels in the
order ``order(C)``: its k-step 4 s k + 4 sigma + u holds slice sigma's channels 96 sigma + 8 (4 k + u) .. (each core row's
output chunk k, four k-steps of its four bands, lands in one run of every band); the weights' columns and the norms'
vectors follow the order of the tensor they read.

The mapping: a strip is a row of ``g`` = 16 / s groups (from group T): core row r computes slice sigma = r // (4 / s) of
the tile of 4 groups T + 4 j .. (j = r % (4 / s)), a pass of 96 output channels in an fp32 C tile (64 x 96), over the
k-tiles of its input's 64-channel chunks: per row tap and chunk an A object (the window's 6 bands T + 4 j - 1 .. of the
chunk's 8 k-steps), a k-tile per column tap (its bands from the tap's), B a k-tile of the slice's 96 output channels (a
``design.Q`` slot, its rows 96 .. 127 zero). Column c computes the rows c R .. c R + R - 1 of every strip column (``R`` =
``Level.rows``): all columns in step (the B streams: the weights once a strip). Per column the memtile holds the strip's
window (its rows of taps, the strip's groups and their two neighbours, all channels) and an x area (the strip's groups of
the residual or shortcut input) in two slot groups, filled ahead (``issue``).
"""

import functools
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .. import _native
from ..operators import bfp16 as _bfp16
from ..operators.design import COLS, ROWS
from ..operators.kmath import SILU
from ..txn import HardwareLimitError
from ..vision.weights import as_wt
from ..vision.weights.jobs import _runs
from . import core as K
from . import design as D
from .seq import DitSeq, ShimTask, Task

PAN = 144  # (bytes of a k-step's two panels: 16 tokens x 8 channels)
SLICE = 96  # (a pass's output channels)


@dataclass(frozen=True)
class Level:
    """An image level: h x w pixels, rows of lg groups of 16 lanes (group g lane l: pixel g + lg l)."""

    h: int
    w: int
    lg: int
    room: int = 0  # (rows R its tensors leave room for: an upsampler from the previous level writes 2 R of that level)

    @classmethod
    def of(cls, height: int, width: int, k: int) -> "Level":
        """Level k (0: 1/8 of the image's height x width, each next one twice the previous)."""
        assert height % 16 == 0 and width % 16 == 0, (height, width)
        return cls(height // 8 << k, width // 8 << k, -(-width // 128) << k, 2 * -(-height // 128) << k)

    def __post_init__(self) -> None:
        assert 0 < self.w <= 16 * self.lg and self.h > 0, self

    @property
    def rows(self) -> int:
        """Rows a column computes (an even count: ``Conv``'s slot groups alternate)."""
        return 2 * -(-self.h // 16)

    @property
    def ga(self) -> int:
        """Groups a row stores (the widest strips' tiles)."""
        return 16 * -(-self.lg // 16)

    @property
    def nrows(self) -> int:
        """Rows a tensor stores: 8 R + 2 (rows 0 and past h zero), one more for walks past the end (R at least
        ``room``)."""
        return 8 * max(self.rows, self.room) + 3

    def gpitch(self, c: int) -> int:
        return 18 * c

    def rowpitch(self, c: int) -> int:
        return self.ga * 18 * c

    def nbytes(self, c: int) -> int:
        return self.nrows * self.rowpitch(c)

    def lanes(self) -> np.ndarray:
        """Per group (``ga``) its valid lanes."""
        q, rem = divmod(self.w, self.lg)
        g = np.arange(self.ga)
        return np.where(g < self.lg, np.minimum(16, q + (g < rem)), 0)

    def mask(self) -> np.ndarray:
        """(h, ga, 16) bool: the pixels of the image."""
        return np.broadcast_to(np.arange(16) < self.lanes()[:, None], (self.h, self.ga, 16))


def order(c: int, s: int = 0) -> np.ndarray:
    """A tensor's storage channel -> its channel (C channels written by a convolution of s slices; 0: in order)."""
    if not s:
        return np.arange(c)
    assert c == SLICE * s, (c, s)
    k = np.arange(c // 8)
    sig, kk, u = (k % (4 * s)) // 4, k // (4 * s), k % 4
    return ((SLICE * sig + 8 * (4 * kk + u))[:, None] + np.arange(8)).reshape(-1)


def pack(x: np.ndarray, lv: Level, s: int = 0, *, out: np.ndarray | None = None) -> np.ndarray:
    """An image (h, w, C; C a multiple of 16) -> P bytes (``Level.nbytes``; storage order ``order(C, s)``), into out
    (bytes: its first ``Level.nbytes``, the border rows zeroed) where given. A row's group is a band of the DiT GEMM's
    A panels (``gemm.pack_panels``: C++) whose token l is the group's lane l."""
    h, w, c = x.shape
    assert (h, w) == (lv.h, lv.w) and c % 16 == 0, (x.shape, lv)
    x = x[..., order(c, s)] if s else x
    t = np.zeros((h, lv.ga, 16, c), np.float32)  # (row, g, lane, C)
    v = t[:, :lv.lg].transpose(0, 2, 1, 3)  # (row, lane, g, C): pixel g + lg lane
    full, rest = divmod(w, lv.lg)
    v[:, :full] = x[:, :full * lv.lg].reshape(h, full, lv.lg, c)
    if rest:
        v[:, full, :rest] = x[:, full * lv.lg:]
    n, rp = lv.nbytes(c), lv.rowpitch(c)
    out = np.empty(n, np.uint8) if out is None else out[:n]
    out[:rp] = 0
    out[(h + 1) * rp:] = 0
    _native.dit_panels(t.reshape(-1, c), out[rp:], lv.gpitch(c))
    return out


def values(b: np.ndarray, lv: Level, c: int) -> np.ndarray:
    """P bytes -> the stored values (nrows, ga, 16, C) in storage order."""
    raw = np.asarray(b, np.uint8)[:lv.nbytes(c)].reshape(lv.nrows, lv.ga, c // 8, 2, 8, 9)
    v = _bfp16.block_values(raw)  # (row, g, k-step, half, tok, 8)
    return np.ascontiguousarray(v.transpose(0, 1, 3, 4, 2, 5)).reshape(lv.nrows, lv.ga, 16, c)


def unpack(b: np.ndarray, lv: Level, c: int, s: int = 0) -> np.ndarray:
    """P bytes -> the image (h, w, C)."""
    v = values(b, lv, c)[1:lv.h + 1, :lv.lg]  # (h, lg, 16, C)
    img = v.transpose(0, 2, 1, 3).reshape(lv.h, 16 * lv.lg, c)[:, :lv.w]
    out = np.empty_like(img)
    out[..., order(c, s)] = img
    return out


def _run_dims(words: int, rows: int, pitch: int) -> tuple[int, int, int, int] | None:
    """Shim dims of ``rows`` runs of ``words`` contiguous words ``pitch`` words apart (None: one run)."""
    if rows == 1:
        return None
    if words < 1024:
        return (words, rows, pitch, pitch * rows)
    n0, n1 = _split(words)
    return (n0, n1, n0, pitch)


@functools.cache
def _split(words: int) -> tuple[int, int]:
    """A run of words as n0 x n1 (both below 1024)."""
    if words < 1024:
        return words, 1
    n0 = max(d for d in range(1, 1024) if words % d == 0 and words // d < 1024)
    return n0, words // n0


def _mdims(*ds: tuple[int, int]) -> dict:
    """A memtile walk's ``dims`` (innermost first; none where it is linear)."""
    from .gemm import mdims
    d = mdims(*ds)
    return {} if d is None else {"dims": d}


@dataclass
class Conv:
    """A convolution of a P tensor of ``cin`` channels at level lv into one of ``cout`` = 96 s channels at lv:
    ``k`` 3 (3 x 3, padding 1) or 1 (1 x 1); ``cx``: the channels of a shortcut input (a 1 x 1 convolution of it added: a
    resnet's ``conv_shortcut``), ``res``: an identity residual (cout channels) added; ``s_in`` / ``s_x``: the slices of
    the convolutions that wrote the input / the shortcut input (their channel order, ``order``); ``stats``: 1 the
    statistics start (zeroed), 2 they are written (the command's end), 3 both. ``up`` a: an upsampler's phase (the 3 x 3
    convolution of the input upsampled 2x, nearest, at the output level ``lvo``: its rows 2 y + a as a 2 x 2
    convolution of the input's rows y - 1 + a, y + a, two passes b for the columns 2 x + b, each with its combined
    weights ``up_weights``). ``out``: the output's order (``core.OUT_*``): P, or (a 1 x 1 convolution of 384 channels)
    the VAE attention's K or V^T (``attn.VAttn``: per strip a key block, the row's ``ntc`` blocks one after the
    other)."""

    lv: Level
    cin: int
    cout: int
    k: int = 3
    cx: int = 0
    res: bool = False
    s_in: int = 0
    s_x: int = 0
    stats: int = 3
    up: int = -1
    lvo: Level | None = None
    out: int = K.OUT_P
    kind: ClassVar[int] = K.K_CONV  # (the command's page)

    def __post_init__(self) -> None:
        if self.cout % SLICE or self.cout // SLICE not in (1, 2, 4):
            raise HardwareLimitError(f"a DiT convolution of {self.cout} output channels: 96, 192 or 384")
        if self.cin % 8 or self.cx % 8 or (self.res and self.cx):
            raise HardwareLimitError("input channels a multiple of 8; a residual or a shortcut")
        lv = self.lv
        self.lo = self.lvo or lv  # (the output's level)
        self.s = self.cout // SLICE
        self.g = 16 // self.s  # (groups a strip)
        self.halo = int(self.k == 3)
        self.nb = self.g + 2 * self.halo  # (the window's bands)
        self.nrt = self.nct = self.k  # (row taps, column taps)
        self.nrw = self.k  # (the window's rows)
        self.bs0 = 0  # (the first column tap's band in an A object; pass p's p further)
        self.npass = 1
        if self.up >= 0:
            lo = self.lo
            if self.k != 3 or self.cx or self.res or self.up > 1 or (lo.h, lo.w, lo.lg) != (2 * lv.h, 2 * lv.w, 2 * lv.lg):
                raise ValueError(f"an upsampler of phase {self.up}: 3 x 3, no residual, {lv} -> {lo}")
            if max(lo.rows, lo.room) < 2 * lv.rows:
                raise ValueError(f"an upsampler's output level {lo} without room for {2 * lv.rows} rows")
            self.nrt = self.nct = self.nrw = self.npass = 2
        if self.out != K.OUT_P and (self.k != 1 or self.cout != 4 * SLICE or self.cx or self.res or self.up >= 0):
            raise ValueError(f"the attention's K / V^T order out of a {self.k} x {self.k} convolution to {self.cout}")
        self.nkc = -(-self.cin // 64)
        self.nkx = -(-self.cx // 64)
        self.ntc = -(-lv.lg // self.g)
        if self.up >= 0 and 2 * self.ntc * self.g > self.lo.ga:  # (the drains' groups 2 g + b of the tiles' groups g)
            raise ValueError(f"an upsampler of {self.cout} channels: its strips' groups past the rows of {self.lo}")
        self.strips = self.ntc * lv.rows
        self.nkt = self.npass * self.nrt * self.nkc * self.nct + self.nkx  # (k-tiles a strip)
        self.nobj = self.npass * self.nrt * self.nkc + self.nkx + int(self.res)  # (A objects a strip)
        # (the memtile's slot group: the window [row][band][k-step], the x area [band][k-step], slack past both)
        k8, k8x = self.cin // 8, (self.cx or (self.cout if self.res else 0)) // 8
        self.win = self.nrw * self.nb * k8 * 36
        self.xw = self.g * k8x * 36
        slack = max((8 * self.nkc - k8) * 36, 2 * k8x * 36 + (8 * self.nkx - k8x) * 36 if self.cx else 0, 0)
        self.wg = -(-(self.win + self.xw + slack) // 16) * 16  # (words)
        if 8 * self.wg > D.out_ring(2):
            raise HardwareLimitError(f"a DiT convolution's windows of {8 * self.wg} B past the memtile")

    def max_nr(self) -> int:
        """The deepest output rings the memtile leaves room for."""
        return max((nr for nr in range(1, D.NR_MAX + 1) if 8 * self.wg <= D.out_ring(nr)), default=0)

    def sig_j(self, r: int) -> tuple[int, int]:
        """Core row r's slice and tile in a strip."""
        return r // (4 // self.s), r % (4 // self.s)

    # -- the cores' commands
    def command(self, r: int) -> np.ndarray:
        """Core row r's command slot (``design.Q`` bytes)."""
        lv = self.lv
        w = np.zeros(D.Q // 4, np.int32)
        q, rem = divmod(lv.w, lv.lg)
        w[[K.C_KIND, K.V_NKC, K.V_NRT, K.V_NCT, K.V_NPASS, K.V_BS0, K.V_NX, K.V_RES, K.V_NTC, K.V_R, K.V_G, K.V_J,
           K.V_LG, K.V_Q, K.V_REM, K.V_H, K.V_HALO, K.V_ST]] = (
            K.K_CONV, self.nkc, self.nrt, self.nct, self.npass, self.bs0, self.nkx, int(self.res), self.ntc, lv.rows,
            self.g, self.sig_j(r)[1], lv.lg, q, rem, lv.h, self.halo, self.stats)
        w[K.V_OUT] = self.out
        return w.view(np.uint8)

    def header(self, r: int, bias: np.ndarray | None) -> np.ndarray:
        """Core row r's header slot: its slice's bias (fp32 [96] from byte 0)."""
        out = np.zeros(D.Q, np.uint8)
        if bias is not None:
            sig = self.sig_j(r)[0]
            out[:4 * SLICE] = np.asarray(bias, np.float32)[SLICE * sig:SLICE * (sig + 1)].view(np.uint8)
        return out

    def w_bytes(self) -> int:
        """A slice's weight image: its k-tiles' slots of a strip."""
        return self.nkt * D.Q

    def jobs(self, w: object, images: list[tuple[str, int]], *, wx: object = None) -> list[tuple]:
        """The weight jobs of W (``Wt`` or array (cout, cin, k, k)) and the shortcut's Wx ((cout, cx, 1, 1)) into the
        slices' images (name, byte offset): a slot per k-tile, [pass][row tap][chunk][column tap], then the shortcut's
        chunks; 128 rows (the slice's 96 output channels, 32 zero)."""
        if self.up >= 0:  # (the phase's combined taps [b][rt][ct] as columns c 8 + 4 b + 2 rt + ct)
            w = up_weights(np.asarray(w, np.float32), self.up).reshape(self.cout, self.cin, 8, 1)
            nt, tap = 8, lambda p, rt, ct: 4 * p + 2 * rt + ct
        else:
            nt, tap = self.k * self.k, lambda p, rt, ct: self.k * rt + ct
        w = as_wt(w)
        assert w.shape[:2] == (self.cout, self.cin) and w.shape[2] * w.shape[3] == nt, w.shape
        oi = order(self.cin, self.s_in)
        e = np.arange(64)
        cols = []
        for p in range(self.npass):
            for rt in range(self.nrt):
                for kc in range(self.nkc):
                    ch = 64 * kc + e
                    ok = ch < self.cin
                    for ct in range(self.nct):
                        cols.append(np.where(ok, oi[np.minimum(ch, self.cin - 1)] * nt + tap(p, rt, ct), -1))
        mats = [(w, np.concatenate(cols))]
        if self.cx:
            wx = as_wt(wx)
            assert wx.shape[:2] == (self.cout, self.cx), wx.shape
            ox = order(self.cx, self.s_x)
            ch = np.arange(64 * self.nkx)
            xc = np.where(ch < self.cx, ox[np.minimum(ch, self.cx - 1)], -1)
            mats.append((wx, xc))
        nk = sum(len(c) for _, c in mats)
        assert nk == 64 * self.nkt, (nk, self.nkt)
        out = []
        for sig, (image, offset) in enumerate(images):
            rows = np.where(np.arange(D.PASS) < SLICE, SLICE * sig + np.arange(D.PASS), -1)
            parts, at = [], 0
            for m, c in mats:
                full = np.full(64 * self.nkt, -1, np.int64)
                full[at:at + len(c)] = c
                at += len(c)
                for p in m.parts:
                    src = np.where(full >= 0, p.cols[np.maximum(full, 0)], -1)
                    if not (src >= 0).any():
                        continue
                    pr = np.where(rows >= 0, p.rows[np.maximum(rows, 0)], -1).astype(np.int32)
                    rs = np.ones(D.PASS, np.float32) if p.rscale is None else \
                        np.where(rows >= 0, p.rscale[np.maximum(rows, 0)], 1).astype(np.float32)
                    parts.append((p.source, p.scale, pr, _runs(src), rs))
            out.append((image, offset, 1, self.nkt, False, parts, D.PASS, self.nkt))
        return out

    # -- the tasks
    def _pieces(self, t0: int) -> list[tuple[int, int, int]]:
        """The window's fill pieces of the strip column from group t0: (band, group, groups)."""
        lg, h = self.lv.lg, self.halo
        out = [(0, lg - 1, 1)] if h and t0 == 0 else []
        g0, g1 = max(0, t0 - h), min(lg, t0 - h + self.nb)
        out.append((g0 - (t0 - h), g0, g1 - g0))
        if h and t0 - h + self.nb > lg:
            out.append((lg - (t0 - h), 0, 1))
        return out

    def issue(self, s: DitSeq, *, x: int, w: list[int], y: int, cmd: list[int], hdr: list[int], st: int,
              xs: int = 0) -> None:
        """The convolution's tasks into the dispatch s: device addresses of the input x, the slices' weight images w,
        the output y, the core rows' command and header slots, the statistics st (per column 4 chunks: each core row's,
        ``design.OCH`` bytes), the shortcut input or residual xs."""
        lv, nb, wg = self.lv, self.nb, self.wg
        gp, rp = lv.gpitch(self.cin), lv.rowpitch(self.cin)
        gpo, rpo = self.lo.gpitch(self.cout), self.lo.rowpitch(self.cout)
        cx = self.cx or (self.cout if self.res else 0)
        gpx, rpx = lv.gpitch(cx), lv.rowpitch(cx)
        k8 = self.cin // 8
        r0 = max(self.up, 0) if self.k == 3 else 1  # (the window's first row: P row y + r0)
        up = self.up >= 0
        no = 3 * self.npass  # (output chunks a strip)
        s.fence()  # (the dispatch's earlier outputs in DDR: a window's rows and a group norm's statistics come from
        # every column, and the first strips' fills run while the earlier command's last strips drain)
        for r in range(ROWS):  # (the B streams: command, header (a group norm's statistics); each batch's weights with
            # its fills: a weight task completes only once its strips' fills ran, so none waits on fills pushed later)
            s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": cmd[r], "nbytes": D.Q}, {"address": hdr[r], "nbytes": D.Q}]))
            self._b_head(s, r, st=st)
        na, nbs = self.ab()
        for c in range(COLS):
            for r in range(ROWS):
                s.core(c, r, a=na, b=nbs, o=no * self.strips + (self.stats >> 1))
        s.segments(2, wg)
        for c in range(COLS):
            s.mode(c)
        # (per core row its sends: the window's objects, the shortcut's, the residual; each a walk of the slot group)
        sends = []
        for r in range(ROWS):
            chain = self._sends(r)
            for bd in chain:
                bd["iteration"] = (wg, 2)
            chain[0]["acquire"] = (D.L_FULL + r, 1)
            chain[-1]["release"] = (D.L_FREE + r, 1)
            sends.append(chain)
        rows = lv.rows
        for tc in range(self.ntc):
            t0 = tc * self.g
            pieces = self._pieces(t0)
            for y0 in range(0, rows, 64):
                n = min(64, rows - y0)
                for r in range(ROWS):
                    self._b_strips(s, r, w=w, n=n)
                for c in range(COLS):
                    yc = c * rows + y0  # (the batch's first image row)
                    s.below(c, 8 * wg)
                    s.gate(c, n)
                    sh, mm = [], []
                    for band, g, cnt in pieces:
                        words = cnt * gp // 4
                        sh.append({"address": x + (yc + r0) * rp + g * gp, "nbytes": self.nrw * cnt * gp,
                                   "iteration": (rp // 4, n),
                                   **({"dims": d} if (d := _run_dims(words, self.nrw, rp // 4)) else {})})
                        n0, n1 = _split(words)
                        mm.append({"addr": band * gp, "nwords": self.nrw * words, "iteration": (wg, 2),
                                   **_mdims((n0, 1), (n1, n0), (self.nrw, nb * k8 * 36))})
                    if cx:
                        cnt = min(self.g, lv.lg - t0)
                        sh.append({"address": xs + (yc + 1) * rpx + t0 * gpx, "nbytes": cnt * gpx,
                                   "iteration": (rpx // 4, n)})
                        mm.append({"addr": 4 * self.win, "nwords": cnt * gpx // 4, "iteration": (wg, 2)})
                    mm[0]["acquire"] = (D.L_FILL_OK, 1)
                    mm[-1]["release"] = (D.L_FILL_DONE, 1)
                    s.shim(c, 1, 0, ShimTask(sh, repeat=n))
                    s.mem(c, 0, 4, Task(mm, repeat=n))
                    for r in range(ROWS):
                        s.mem(c, 1, r, Task([dict(bd) for bd in sends[r]], repeat=n))
                    for r in range(ROWS):
                        s.receive(c, r, no * n)
                    s.drain(c, no * n)
                    # (a round: chunk k of every core row, its bands' k-steps 4 s k + 4 sigma ..; an upsampler's pass b
                    # at the output's row 2 y + a, groups 2 (t0 + i) + b)
                    if up:
                        rounds = [{"address": y + (2 * yc + self.up + 1) * rpo + (2 * t0 + b) * gpo + k * self.s * 576,
                                   "nbytes": ROWS * D.OCH, "iteration": (2 * rpo // 4, n),
                                   "dims": (144, 16 // self.s, 2 * gpo // 4, 144)} for b in range(2) for k in range(3)]
                    elif self.out != K.OUT_P:  # (key block (row, tc): [chunk 3][band 4][sigma 4][576 B], or V^T's
                        # [chunk 3][sigma 4][2304 B])
                        blk = 3 * D.Q
                        rounds = [{"address": y + (yc * self.ntc + tc) * blk + k * D.Q, "nbytes": ROWS * D.OCH,
                                   "iteration": (self.ntc * blk // 4, n),
                                   **({"dims": (144, 4, 576, 144)} if self.out == K.OUT_K else {})} for k in range(3)]
                    else:
                        rounds = [{"address": y + (yc + 1) * rpo + t0 * gpo + k * self.s * 576,
                                   "nbytes": ROWS * D.OCH, "iteration": (rpo // 4, n),
                                   "dims": (144, 16 // self.s, gpo // 4, 144)} for k in range(3)]
                    s.shim(c, 0, 0, ShimTask(rounds, repeat=n))
        if self.stats >> 1:
            for c in range(COLS):
                for r in range(ROWS):
                    s.receive(c, r, 1)
                s.drain(c, 1)
                s.shim(c, 0, 0, ShimTask([{"address": st + c * ROWS * D.OCH, "nbytes": ROWS * D.OCH}]))

    def _b_head(self, s: DitSeq, r: int, *, st: int) -> None:
        """Core row r's B stream after its command and header, before the strips (a convolution's: nothing)."""

    def _b_strips(self, s: DitSeq, r: int, *, w: list[int], n: int) -> None:
        """Core row r's B stream of the next n strips: the slice's weights, a strip at a time."""
        s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": w[self.sig_j(r)[0]], "nbytes": self.w_bytes()}], repeat=n))

    def _sends(self, r: int) -> list[dict]:
        """Core row r's A objects of a strip: walks of the slot group (the window's, the shortcut's, the residual)."""
        sig, j = self.sig_j(r)
        gp, k8 = self.lv.gpitch(self.cin), self.cin // 8
        cx = self.cx or (self.cout if self.res else 0)
        gpx = self.lv.gpitch(cx)
        chain = [{"addr": 4 * j * gp, "nwords": self.nrt * self.nkc * 6 * 288,  # (each pass's)
                  **_mdims((288, 1), (6, k8 * 36), (self.nkc, 288), (self.nrt, self.nb * k8 * 36))}
                 for _ in range(self.npass)]
        if self.cx:
            chain.append({"addr": 4 * self.win + 4 * j * gpx, "nwords": self.nkx * 6 * 288,
                          **_mdims((288, 1), (6, cx // 8 * 36), (self.nkx, 288))})
        if self.res:
            chain.append({"addr": 4 * self.win + 4 * j * gpx + 4 * 144 * sig, "nwords": D.A_OBJ // 4,
                          **_mdims((144, 1), (3, self.s * 144), (4, cx // 8 * 36))})
        return chain

    def ab(self) -> tuple[int, int]:
        """The cores' A objects and B slots of the convolution."""
        return self.strips * self.nobj, 2 + self.strips * self.nkt


@dataclass
class GnApply(Conv):
    """A group norm of a P tensor of ``cin`` = ``cout`` channels in ``groups`` groups whose statistics a convolution wrote
    (``Conv.issue``'s st: per core row its slice's sums and sums of squares; the tensor in the order of a convolution of
    cout channels, s_in = cout / 96), y = silu(x a + b) (``silu``; else x a + b) into a tensor in the same order: per
    strip a core row's object is its slice's channels of its 4 groups (a 1 x 1 convolution's strips), its B stream the
    statistics of its slice (``nst`` slots: 8 / s)."""

    silu: bool = True
    groups: int = 32
    eps: float = 1e-6
    kind: ClassVar[int] = K.K_GNA

    def __post_init__(self) -> None:
        if self.k != 1 or self.cin != self.cout or self.cx or self.res or self.s_in not in (0, self.cout // SLICE):
            raise ValueError(f"a group norm of {self.cin} -> {self.cout} channels, k {self.k}, order {self.s_in}")
        super().__post_init__()
        self.stats = 0
        self.nkt, self.nobj = 0, 1
        self.nst = 8 // self.s
        self.gs = self.cout // self.groups

    def command(self, r: int) -> np.ndarray:
        w = super().command(r).view(np.int32)
        w[K.C_KIND] = K.K_GNA
        w[[K.G_NST, K.G_GS, K.G_SILU]] = self.nst, self.gs, int(self.silu)
        w[[K.G_INVN, K.G_EPS]] = np.array([1 / (self.gs * self.lv.h * self.lv.w), self.eps], np.float32).view(np.int32)
        return w.view(np.uint8)

    def header(self, r: int, gb: np.ndarray | None) -> np.ndarray:
        """Core row r's header slot: its slice's gamma, beta (fp32 [96] each; gb (2, C)), the SiLU table."""
        out = np.zeros(D.Q, np.uint8)
        sig = self.sig_j(r)[0]
        g = np.asarray(gb, np.float32)[:, SLICE * sig:SLICE * (sig + 1)]
        out[:8 * SLICE] = np.ascontiguousarray(g).view(np.uint8).reshape(-1)
        t = SILU.table_words()
        out[8 * SLICE:8 * SLICE + 4 * t.size] = t.view(np.uint8)
        return out

    def _b_head(self, s: DitSeq, r: int, *, st: int) -> None:
        """The statistics of the slice's core rows (4 / s chunks a column)."""
        sig, n = self.sig_j(r)[0], ROWS // self.s
        d = _run_dims(n * D.OCH // 4, COLS, ROWS * D.OCH // 4)
        s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": st + n * sig * D.OCH, "nbytes": COLS * n * D.OCH,
                                             **({"dims": d} if self.s > 1 else {})}]))

    def _b_strips(self, s: DitSeq, r: int, *, w: list[int], n: int) -> None:
        """Nothing: a strip takes no B slot."""

    def _sends(self, r: int) -> list[dict]:
        """The slice's 12 k-steps of the core row's 4 groups."""
        sig, j = self.sig_j(r)
        return [{"addr": 4 * j * self.lv.gpitch(self.cin) + 576 * sig, "nwords": D.A_OBJ // 4,
                 **_mdims((144, 1), (3, self.s * 144), (4, self.cin // 8 * 36))}]

    def ab(self) -> tuple[int, int]:
        return self.strips, 2 + self.nst


def up_weights(w: np.ndarray, a: int) -> np.ndarray:
    """A 3 x 3 convolution's W (cout, cin, 3, 3) after a nearest 2x upsampling -> phase a's combined 2 x 2 taps
    (cout, cin, b 2, rt 2, ct 2): output row 2 y + a reads the input's rows y - 1 + a + rt, column 2 x + b its columns
    x - 1 + b + ct; tap t of W lands in rt / ct = (a + t + 1) // 2 - a (row y - 1 + (a + t + 1) // 2 of the input)."""
    out = np.zeros(w.shape[:2] + (2, 2, 2), np.float32)
    for t in range(3):
        for u in range(3):
            for b in range(2):
                out[:, :, b, (a + t + 1) // 2 - a, (b + u + 1) // 2 - b] += w[:, :, t, u]
    return out


def stats_values(b: np.ndarray, conv: Conv) -> np.ndarray:
    """The statistics' bytes (``Conv.issue``'s st) -> per output channel (sum, sum of squares) (2, cout) over all
    columns."""
    v = np.asarray(b, np.uint8)[:COLS * ROWS * D.OCH].reshape(COLS, ROWS, D.OCH)[..., :8 * SLICE]
    f = np.ascontiguousarray(v).view(np.float32).reshape(COLS, ROWS, 2, SLICE).astype(np.float64)
    out = np.zeros((2, conv.cout))
    for r in range(ROWS):
        sig = conv.sig_j(r)[0]
        out[:, SLICE * sig:SLICE * (sig + 1)] += f[:, r].sum(0)
    return out


__all__ = ["Conv", "GnApply", "Level", "order", "pack", "stats_values", "unpack", "up_weights", "values"]

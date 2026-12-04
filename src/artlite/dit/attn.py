"""The DiT overlay's attention (``Attn``): O = softmax(Q K^T) V of a sequence's S tokens per head, one head at a time
on all 32 cores (``core``'s K_ATTN, its arithmetic).

DDR layouts (bfp16 panels, ``gemm.panels``; heads of ``HD`` channels):
- Q, K, O: panels of the (tokens, H x 128) matrix: per band of 16 tokens [head][d-step 16][half 2] (a head's band:
  ``BAND`` bytes, a core's output chunk), ``pitch`` bytes a band of Q and K (``gemm.Out.QKV``'s: Q's heads and K's
  side by side), ``opitch`` of O. Q holds the scores' scale log2(e) / sqrt(128) (the cores' scores are in log2 units).
  Q and O are padded to whole passes of ``PASS_Q`` queries (their padding: any finite values, its outputs not read), K
  to whole blocks of 64 keys (any finite values: masked);
- V^T: per head the panels of its (128, keys) transpose: [d-band 8][key panel vk / 8][half 2] (blocks of 8 keys share
  an exponent, the P V MMUL's reduction; ``vk`` keys a row, at least nk), keys padded to the blocks with finite values
  (zeros: P is 0 there).

Work: a pass is ``PASS_Q`` queries of one head, core (c, r) holding bands 12 c + 3 r .. + 2 of it (48 queries). Core
rows 0 / 2 receive the head's key blocks on their B streams (64 keys: four bands of K), rows 1 / 3 its V^T blocks (the
block's 8 d-bands of 8 key panels), each core reads the other operand in its vertical neighbour's slot (``core``: rows 0
and 1, rows 2 and 3 pair up). The passes run head-minor: pass p of head h is execution p H + h. Per execution the
column's memtile receives the 12 bands of Q (a segment of ``SEG`` bytes, two in turn: the A strip's FULL / FREE locks
and the gate, ``seq``), sends core row r its 3 bands and a junk object (the core's scratch for the pass), and the cores'
outputs (3 chunks each, a band of O's panels) drain to DDR through the rings, a round (a chunk of every row) at a time.

The VAE decoder's attention (``VAttn``, ``core``'s K_VATT): one head of ``VD`` = 384 channels over the h x w tokens of
a level (``conv.Level``) whose tensors are P (``conv``: 384 channels in the order of a convolution of 4 slices, the same
for Q, K and V, so their dots and O's channels come out in it). A pass gives each core one group of a row (16 queries:
its 6912 B of Q, an A object) and every key: column c the tile of 4 groups (y, T) = divmod(8 p + c, ntc) (``ntc`` = the
row's tiles; past the last one: the last again). K and V^T come from 1 x 1 convolutions in their own orders
(``conv.Conv.out``): per key block, a tile of every row y < h ((y, T) at y ntc + T), 3 B slots, d-chunk t's: K [band
4][d-step 16][key panel 2] (each band a group's k-steps 16 t ..), V^T [d-band 8][key panel 8][half 2]; so their B
streams read one run a pass. The keys past a row's pixels (groups >= lg, lanes past the group's) are masked by the
cores, from the level's groups and lanes (the command's lg, q, rem: ``conv.Level``) and the block's tile column. Q holds
the scores' scale log2(e) / sqrt(384); O is P of the queries' tiles (each a contiguous 4 groups), its junk tokens finite.
A long attention runs as several commands of its passes, each in a dispatch (``VAttn.parts``: the 2 s limit).
"""

from dataclasses import dataclass

import numpy as np
from ml_dtypes import bfloat16

from ..operators.design import COLS, ROWS
from ..txn import QUEUE_DEPTH, HardwareLimitError
from . import core as K
from . import design as D
from .conv import Level
from .seq import DitSeq, ShimTask, Task

HD = 128  # head_dim
KB = 64  # keys a block (a B slot of K or V^T)
QB = 3  # bands a core holds (48 queries)
PASS_Q = COLS * ROWS * QB * 16  # 1536 queries a pass
BAND = 16 * HD * 9 // 8  # 2304 B: a head's band of panels
SEG = ROWS * QB * BAND  # a column's Q of one execution (the memtile segment)
MASKED = K.MASKED  # (a masked key's score offset)
assert BAND == D.OCH and QB * BAND == D.A_OBJ and KB * HD * 9 // 8 == D.Q


@dataclass
class Attn:
    """The attention of S tokens (queries and keys) of H heads; pitch, opitch: the bytes of a band of Q and K, of O
    (default H bands of a head: the panels of their own matrices); vk: V^T's keys a row (default the padded keys)."""

    S: int
    H: int
    pitch: int = 0
    opitch: int = 0
    vk: int = 0

    def __post_init__(self) -> None:
        if self.S < 1 or self.H < 1:
            raise HardwareLimitError(f"an attention of {self.S} tokens, {self.H} heads")
        self.pitch = self.pitch or self.H * BAND
        self.opitch = self.opitch or self.H * BAND
        self.nkb = -(-self.S // KB)  # (key blocks)
        self.nk = KB * self.nkb  # (padded keys)
        self.vk = self.vk or self.nk
        if self.vk < self.nk or self.vk % 8:
            raise HardwareLimitError(f"V^T rows of {self.vk} keys for {self.nk}")
        self.npass = -(-self.S // PASS_Q)
        self.nq = PASS_Q * self.npass  # (padded queries)
        self.execs = self.npass * self.H
        self.masked = self.S % KB != 0
        if self.H > 64:
            raise HardwareLimitError(f"{self.H} heads: a shim BD iterates over at most 64")

    # -- the tensors' bytes
    def q_bytes(self) -> int:
        """Q's padded bands."""
        return self.nq // 16 * self.pitch

    def o_bytes(self) -> int:
        return self.nq // 16 * self.opitch

    def k_bytes(self) -> int:
        return self.nk // 16 * self.pitch

    def vt_bytes(self) -> int:
        return self.H * self.vk * HD * 9 // 8

    # -- the cores' commands
    def mask(self) -> np.ndarray:
        """The last block's key offsets (bf16 [64]): 0, ``MASKED`` past the sequence."""
        return np.where(np.arange(KB) < self.S - KB * (self.nkb - 1), 0.0, MASKED).astype(bfloat16)

    def command(self, role: int) -> np.ndarray:
        """Core rows of ``role``'s command slot (Q bytes): role 0 (rows 0, 2) holds the K blocks, 1 the V^T blocks."""
        w = np.zeros(D.Q // 4, np.int32)
        w[[K.C_KIND, K.A_ROLE, K.A_NPASS, K.A_NKB, K.A_MASKED]] = K.K_ATTN, role, self.execs, self.nkb, self.masked
        w[K.A_MASK:K.A_MASK + KB // 2] = self.mask().view(np.int32)
        return w.view(np.uint8)

    # -- the tasks
    def issue(self, s: DitSeq, *, q: int, k: int, vt: int, o: int, cmd: dict[int, int], par: list[int]) -> None:
        """The attention's tasks into the dispatch s: device addresses of Q, K, V^T and O (module docstring), cmd: role
        -> its command's address (``command``), par: [the cores' A objects - B slots, mod 2] (``gemm.Gemm.issue``)."""
        E, H, pitch, opitch = self.execs, self.H, self.pitch, self.opitch
        par[0] = (par[0] + 2 * E - 1 - E * self.nkb) % 2
        s.fence()  # (Q, K and V^T may be the dispatch's earlier GEMM's outputs, every token's read from the start)
        s.segments(2, SEG // 4)
        for c in range(COLS):
            s.mode(c)
        # (the B streams: the command, then per execution the head's blocks; a task's iteration index restarts at 0, so
        # its runs are whole multiples of H)
        run = H * max(1, 256 // H)
        kv = {0: {"address": k, "nbytes": self.nkb * D.Q, "dims": (BAND // 4, 4, pitch // 4, pitch),
                  "iteration": (BAND // 4, H)},
              1: {"address": vt, "nbytes": self.nkb * D.Q, "dims": (BAND // 8, 8, self.vk * 9 // 2, BAND // 8),
                  "iteration": (self.vk * HD * 9 // 32, H)}}
        for r in range(ROWS):
            s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": cmd[r % 2], "nbytes": D.Q}]))
            for e0 in range(0, E, run):
                s.shim(D.B_SHIM[r], 1, 1, ShimTask([kv[r % 2]], repeat=min(run, E - e0)))
        for c in range(COLS):
            for r in range(ROWS):
                s.core(c, r, a=2 * E, b=1 + E * self.nkb, o=QB * E)
        # (the memtile: per execution a fill of the segment (index mod 2), each row's Q from it and a junk object; in
        # runs of at most 256, each starting at the segment the last one left: ``seq.DitSeq.mem``)
        runs = [(e0, min(256, E - e0)) for e0 in range(0, E, 256)]
        seg = {"addr": 0, "nwords": SEG // 4, "iteration": (SEG // 4, 2)}
        for c in range(COLS):
            s.below(c, 2 * SEG)
            for _, n in runs:
                s.gate(c, n)
                s.mem(c, 0, 4, Task([seg | {"acquire": (D.L_FILL_OK, 1), "release": (D.L_FILL_DONE, 1)}], repeat=n))
        for c in range(COLS):
            for _, n in runs:
                for r in range(ROWS):
                    qb = {"addr": r * D.A_OBJ, "nwords": D.A_OBJ // 4, "iteration": (SEG // 4, 2),
                          "acquire": (D.L_FULL + r, 1), "release": (D.L_FREE + r, 1)}
                    s.mem(c, 1, r, Task([qb, {"addr": 0, "nwords": D.A_OBJ // 4}], repeat=n))
            for r in range(ROWS):
                s.receive(c, r, QB * E)
            s.drain(c, QB * E)
        # (the shim: per pass the columns' Q fills and drains, a pass's after the previous pass's: a fill that waits for
        # room in its queue waits for work whose drains are pushed)
        for p in range(self.npass):
            for c in range(COLS):
                b0 = p * PASS_Q // 16 + ROWS * QB * c
                s.shim(c, 1, 0, ShimTask([{"address": q + b0 * pitch, "nbytes": SEG, "dims": (BAND // 4, ROWS * QB,
                                                                                               pitch // 4, pitch),
                                           "iteration": (BAND // 4, H)}], repeat=H))
                s.shim(c, 0, 0, ShimTask([{"address": o + b0 * opitch, "nbytes": SEG,
                                           "dims": (BAND // 4, ROWS, QB * opitch // 4, opitch // 4),
                                           "iteration": (BAND // 4, H)}], repeat=H))


VD = 384  # (the VAE attention's channels)
VBLK = 3 * D.Q  # (a key block of K or V^T: 64 keys x 384)
VPASS_MAX = QUEUE_DEPTH * 256 // 3  # (a command's passes: its 3 output chunks a pass are received and drained by tasks
# of 256 pushed ahead of the passes' Q fills; a fifth on a queue of 4 would wait for the first, whose outputs need fills
# pushed later)


@dataclass
class VAttn:
    """The VAE decoder's attention over the tokens of level ``lv`` (module docstring): its passes p0 .. p1 - 1 (p1 0: to
    the last; a dispatch's share of a long attention: ``parts``)."""

    lv: Level
    p0: int = 0
    p1: int = 0

    def __post_init__(self) -> None:
        lv = self.lv
        self.ntc = -(-lv.lg // 4)  # (key blocks, query tiles a row)
        self.nkb = lv.h * self.ntc
        self.passes = -(-self.nkb // COLS)  # (the attention's)
        self.p1 = self.p1 or self.passes
        if not 0 <= self.p0 < self.p1 <= self.passes:
            raise ValueError(f"passes {self.p0} .. {self.p1} of {self.passes}")
        self.npass = self.p1 - self.p0
        if self.npass > VPASS_MAX:
            raise HardwareLimitError(f"a VAE attention command of {self.npass} passes: at most {VPASS_MAX}")

    @classmethod
    def parts(cls, lv: Level, blocks: int) -> list["VAttn"]:
        """The attention over level lv's tokens in commands of at most ``blocks`` key blocks a core (a pass reads every
        block), each of at least one pass."""
        a = cls(lv, 0, 1)
        k = -(-a.passes // max(1, min(VPASS_MAX, blocks // a.nkb)))  # (commands, their passes balanced)
        return [cls(lv, a.passes * i // k, a.passes * (i + 1) // k) for i in range(k)]

    def command(self, role: int) -> np.ndarray:
        """Core rows of ``role``'s command slot: role 0 (rows 0, 2) holds the K blocks, 1 the V^T blocks."""
        lv = self.lv
        w = np.zeros(D.Q // 4, np.int32)
        w[[K.C_KIND, K.A_ROLE, K.A_NPASS, K.A_NKB, K.VA_NTC, K.VA_LG, K.VA_Q, K.VA_REM]] = (
            K.K_VATT, role, self.npass, self.nkb, self.ntc, lv.lg, *divmod(lv.w, lv.lg))
        return w.view(np.uint8)

    def kv_bytes(self) -> int:
        """K's or V^T's bytes: the key blocks of every row the convolutions compute."""
        return COLS * self.lv.rows * self.ntc * VBLK

    def ab(self) -> tuple[int, int]:
        """The cores' A objects and B slots of the command."""
        return 2 * self.npass, 1 + 3 * self.npass * self.nkb

    def issue(self, s: DitSeq, *, q: int, k: int, vt: int, o: int, cmd: dict[int, int]) -> None:
        """The command's tasks into the dispatch s: device addresses of Q, O (P tensors of the level), K and V^T (the
        convolutions' orders), cmd: role -> its command's address."""
        lv, P = self.lv, self.npass
        gp, rp = lv.gpitch(VD), lv.rowpitch(VD)
        s.fence()  # (Q, K and V^T are the dispatch's earlier convolutions' outputs, every token's read from the start)
        s.segments(2, SEG // 4)
        for c in range(COLS):
            s.mode(c)
        kv = {0: k, 1: vt}
        for r in range(ROWS):
            s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": cmd[r % 2], "nbytes": D.Q}]))
            for p0 in range(0, P, 256):
                s.shim(D.B_SHIM[r], 1, 1, ShimTask([{"address": kv[r % 2], "nbytes": self.nkb * VBLK}],
                                                   repeat=min(256, P - p0)))
        na, nb = self.ab()
        for c in range(COLS):
            for r in range(ROWS):
                s.core(c, r, a=na, b=nb, o=3 * P)
        runs = [min(256, P - p0) for p0 in range(0, P, 256)]
        seg = {"addr": 0, "nwords": SEG // 4, "iteration": (SEG // 4, 2)}
        for c in range(COLS):
            s.below(c, 2 * SEG)
            for n in runs:
                s.gate(c, n)
                s.mem(c, 0, 4, Task([seg | {"acquire": (D.L_FILL_OK, 1), "release": (D.L_FILL_DONE, 1)}], repeat=n))
        for c in range(COLS):
            for n in runs:
                for r in range(ROWS):
                    qb = {"addr": r * D.A_OBJ, "nwords": D.A_OBJ // 4, "iteration": (SEG // 4, 2),
                          "acquire": (D.L_FULL + r, 1), "release": (D.L_FREE + r, 1)}
                    s.mem(c, 1, r, Task([qb, {"addr": 0, "nwords": D.A_OBJ // 4}], repeat=n))
            for r in range(ROWS):
                s.receive(c, r, 3 * P)
            s.drain(c, 3 * P)
        # (the shim: per pass the columns' Q tiles and their O drains: a round is chunk t of every row's group)
        for p in range(self.p0, self.p1):
            for c in range(COLS):
                y, t = divmod(min(COLS * p + c, self.nkb - 1), self.ntc)
                at = (y + 1) * rp + 4 * t * gp
                s.shim(c, 1, 0, ShimTask([{"address": q + at, "nbytes": SEG}]))
                s.shim(c, 0, 0, ShimTask([{"address": o + at, "nbytes": SEG, "dims": (576, ROWS, gp // 4, 576)}]))


# -- layouts (host: the tests', the qkv epilogue's reference)

def vt_panels(v: np.ndarray, nk: int) -> np.ndarray:
    """V (keys, H x 128) -> V^T panels [head][d-band 8][key panel nk / 8][half 2][8][9] (bytes; keys padded with zeros
    to nk)."""
    from .gemm import panels
    t, c = v.shape
    vp = np.zeros((nk, c), np.float32)
    vp[:t] = v
    return panels(np.ascontiguousarray(vp.T))


def from_vt_panels(b: np.ndarray, keys: int, c: int, nk: int) -> np.ndarray:
    """The inverse of ``vt_panels``: V (keys, c)."""
    from .gemm import from_panels
    return np.ascontiguousarray(from_panels(b, c, nk).T[:keys])


__all__ = ["BAND", "HD", "KB", "MASKED", "PASS_Q", "VD", "VPASS_MAX", "Attn", "VAttn", "from_vt_panels",
           "vt_panels"]

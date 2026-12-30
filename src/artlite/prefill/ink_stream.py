"""Inkling's residual stream in the prefill: the operators between the GEMMs and the attention that carry a chunk's
states (``models.inkling2.prefill``: the normed embedding, the block states, the residual cur; rows of the hidden size
H, token-major; fp32, the finished states that the depth mixes read bf16).

- ``InkMixOperator``: a depth mix (``InklingConfig``'s attention residuals) of n states with one query, or with the
  several queries that read the same states (a full layer's q, k and v: the states read once): per token
  r_b = rms(s_b) (eps ``MIX_EPS``), w = softmax_b(q . s_b / r_b / sqrt(H)), x = sum_b w_b s_b / r_b, as bf16 rows (the
  next norm's input, ``prefill.norm.PrefillNormOperator``). The first ``fin`` states are bf16 rows (the finished ones,
  half the bytes: the DDR binds the mix), the others fp32. Two passes over the states: the scores, then the sum. Token t
  on column t % 8, core (t / 8) % 4: per column a chained task of a BD a state, each a token's row, repeated over the
  column's tokens; the memtile splits each 4 of them to the cores, each its token's rows twice (pass A, pass B) in chunks
  of ``CH`` channels, the finished states' bf16 first, then the others' fp32; the query resident (hi + lo).
- ``InkResidOperator``: a post conv and the residual: per token conv = (y_t + sum_k taps_k y_(t - 3 + k)) / sqrt(5) of its
  input rows y (the o GEMM's output, the MoE combine's; bf16), the 3 positions before the chunk from the visit's history
  window (the decode's: [row 8][column slice] fp32, ``P_HA`` its first row), cur += conv (a block visit: cur' = conv in
  another state); the inputs of the chunk's last 3 valid tokens (``P_N`` = n >= 3) into the window's rows 0 .. 2 (the
  decode's next step: its window's first position p0 + n - 3). Column c its slice of the hidden (``C`` channels), one core.
- ``InkGateOperator``: the attention's output gate: o (bfp16 panels, ``prefill.attn.InkGroupAttnOperator``'s A) times
  sigmoid of the gate logits (the q GEMM's "gate" block, bf16), per channel. Column c its KV head's query heads: per
  token group its panels and gates as one object (a chained fill), the memtile dealing each 4 of them to the column's
  cores; a core takes its group's sigmoids through kmath's table into a buffer, then scales the panels.
- ``InkBlendOperator``: a loop visit's controller of a stream: g = g_a + g_b (its down's two halves, the GEMMs' fp32 sums of
  plane pairs: 8 a column), out = (1 - tanh(F g)) cur + tanh(G g) msg (cur, msg: the stream's mix and message, bf16
  rows), F and G the image's ``ctl_<stream>`` rows (bf16 [288][64] a column, read in place). Column c its slice, core r
  its 72 channels: their -2 F, 2 G rows resident as hi + lo panels, a = -2 F g and b = 2 G g on the MMUL per 8 tokens,
  out = 2 sigmoid(a) cur + (2 sigmoid(b) - 1) msg (tanh x = 2 sigmoid(2 x) - 1; the sigmoids of fp32 arguments through
  their table (``kmath.act_vec``), doubled (minus 1 for G) in fp32, as bf16 hi + lo against cur and msg on the
  accumulator: one rounding).
- ``InkScoreOperator``, ``InkCoefOperator``, ``InkMessageOperator``: the messages of the loop visits, depth mixes of the bank's
  two states with four queries a layer (q, k, v, ffn). The bank does not change within a pass, so its norms, the 48 scores a
  token and from them each mix's two coefficients and its 1 / rms (from the states' mean squares and product: |w_0 n_0 +
  w_1 n_1|^2 = w_0^2 |n_0|^2 + w_1^2 |n_1|^2 + 2 w_0 w_1 n_0 . n_1) are made once a pass; a visit reads the bank once and
  writes its four messages as bf16 rows and those rows over their rms as the down GEMMs' panels.
"""

import numpy as np
from ml_dtypes import bfloat16

from ..array.model import Module
from ..iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    ObjectFifoHandle,
    Program,
    Runtime,
    RuntimeData,
    ScratchpadParameter,
    TaskGroup,
    Worker,
    sync_parameters,
)
from ..iron.controlflow import forever_, range_
from ..iron.device import Tile
from ..iron.taplib import TensorAccessPattern
from ..iron.types import array
from ..model_config import InklingConfig
from ..operators import kmath, templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.chain import ChainPart, chained_fill
from ..operators.design import COLS, MAX_BD_ITER, stream_walk
from ..operators.kernel_source import kernel_prefix
from ..operators.l1_layout import interleave_pools
from ..operators.util import Attr, regions
from .attn.ink import P_N

_SRC = templating.load("artlite/prefill/ink_stream.cc.jinja")

CH = 288  # channels of a chunk (fp32: 576 bf16 elements, a shim BD row)
HIDDEN = COLS * CH  # Inkling's hidden size
HEADS, HD, RANK = 3, 128, 64  # a column's attention heads, their dim; a controller's rank
P_HA = "is_ha"  # bf16 offset of the conv history's first row in a column's window (the decode's window rows a .. a + 2)
QG = 16  # queries of a score core: 4 layers' 4 message queries
CF_ROW = 3 * 3 * QG  # fp32 of a token's coefficients: [query group 3][state 0's, state 1's, 1 / rms][query 16]
PS_BLOCK = 4 * 256  # fp32 of a column's partial sums of 8 tokens (``InkScoreOperator``)
TB = 4  # tokens of a resid block (L1: its inputs and cur' in pairs)


class InkMixOperator(ArtcOperator):
    """A depth mix of T tokens (module docstring) with Q queries: runtime sequence S0 .. S(n - 1) (the states: the first
    ``fin`` (T, H) bf16, the others (T, H) fp32 as bf16 pairs), Q (the queries, (Q, H) fp32), X0 .. X(Q - 1) (out: (T, H)
    bf16 each). With several queries the states are read once: a core holds a token's row of every query while it sums, so
    that the memtile gathers 4 tokens' rows a query at a time.

    With finished and fp32 states in one mix, the memtile's one stride over a token's rows takes an fp32 row as two rows
    of H bf16 elements, the first halves of its chunks' elements in the first: the shim deals them, and a chunk's two
    halves are adjacent in the core's object."""

    STACK = 1536  # (the coefficients' frame and kmath's exp2)
    p = kernel_prefix("imx")

    def __init__(self, *, T: int, n: int, H: int = 2304, eps: float = InklingConfig.MIX_EPS, Q: int = 1, fin: int = 0):
        assert 1 <= n <= 8 and 0 <= fin <= n and T % (4 * COLS) == 0 and H % CH == 0 and H % 576 == 0 and CH % 32 == 0
        # (several queries: their parts, the states and a token's rows must fit L1 and the memtile)
        assert Q == 1 or (2 <= Q <= 3 and n <= 5 and T // (4 * COLS) <= MAX_BD_ITER), (Q, n, T)
        self.T, self.n, self.H, self.eps, self.Q, self.fin = T, n, H, eps, Q, fin
        super().__init__()

    def workspace(self) -> dict[str, int]:
        H, n, Q = self.H, self.n, self.Q
        if Q == 1:
            return regions([("qh", 2 * H), ("ql", 2 * H), ("acc", 128 * n), ("cv", 128 * n)])
        return regions([("qs", 4 * Q * H), ("acc", 64 * (1 + Q) * n), ("cv", 128 * Q * n)])

    def get_kernel_src(self) -> str:
        sc = float(np.float32(1 / np.log(2) / np.sqrt(self.H)))
        return _SRC.render(op="mix", p=self.p, w=Attr(self.workspace()), H=self.H, N=self.n, FIN=self.fin, Q=self.Q, CH=CH,
                           eps=repr(self.eps), SC=repr(sc))

    def _n_state(self, b: int) -> int:
        """bf16 elements of state b."""
        return (1 if b < self.fin else 2) * self.T * self.H

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H = self.T, self.H
        return [*(ArgSpec("in", (self._n_state(b),), bfloat16) for b in range(self.n)),
                ArgSpec("in", (2 * self.Q * H,), bfloat16), *(ArgSpec("out", (T * H,), bfloat16) for _ in range(self.Q))]

    def get_design(self) -> Module:
        p, T, H, n, Q, fin = self.p, self.T, self.H, self.n, self.Q, self.fin
        bf = bfloat16
        R = 2 * H  # (bf16 elements of an fp32 row)
        x_ty = array(((fin + 2 * (n - fin)) * CH,), bf)  # a chunk of a token's states
        q_ty = array((R if Q == 1 else 2 * CH,), bf)  # the query, or a chunk of the queries
        row_ty = array((H,), bf)  # a token's output row
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        k_q = Kernel(f"{p}_q", [q_ty, ws_ty] + ([] if Q == 1 else [np.int32]))
        k_a = Kernel(f"{p}_a", [x_ty, ws_ty, np.int32])
        k_c = Kernel(f"{p}_c", [ws_ty])
        k_b = Kernel(f"{p}_b", [x_ty, ws_ty, *[row_ty] * Q, np.int32])
        n_grp = T // (4 * COLS)  # (groups of 4 tokens a column)
        nk = H // CH

        # a group: 4 of the column's tokens (8 apart), each [state n][its row]; each core its token's twice ([pass 2][chunk]
        # and a chunk's states: [finished][CH bf16], [others][CH fp32])
        part = fin * H + (n - fin) * R
        a3 = [ObjectFifo(array((4 * part,), bf), name=f"mx_a{c}", depth=2) for c in range(COLS)]
        # (finished and fp32 states: an fp32 row as two rows of H elements, class docstring)
        dealt = 0 < fin < n
        walk = stream_walk(part, [(nk, CH), (fin + 2 * (n - fin), H), (CH, 1)] if fin else
                           [(nk, 2 * CH), (n, R), (2 * CH, 1)])
        a1 = [a3[c].cons().split([r * part for r in range(4)], tile=Tile(c, 1), depths=[2] * 4, obj_types=[x_ty] * 4,
                                 names=[f"mx_a{c}_{r}" for r in range(4)], to_stream=[walk] * 4, repeat_counts=[2] * 4)
              for c in range(COLS)]
        qf = [ObjectFifo(q_ty, name=f"mx_q{c}", depth=1) for c in range(COLS)]
        o3 = [ObjectFifo(array((4 * H,), bf), name=f"mx_o{c}", depth=2) for c in range(COLS)]
        # (a core's Q rows of a token one after another: the group's 4 rows of query 0, then of query 1, ..)
        o1 = [o3[c].prod().join([r * H for r in range(4)], tile=Tile(c, 1), depths=[max(2, Q)] * 4, obj_types=[row_ty] * 4,
                                names=[f"mx_o{c}_{r}" for r in range(4)]) for c in range(COLS)]

        def core(a_h: ObjectFifoHandle, q_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fq: Kernel, fa: Kernel,
                 fc: Kernel, fb: Kernel, ws: Buffer) -> None:
            for _ in forever_():
                if Q == 1:
                    q = q_h.acquire(1)
                    fq(q, ws)
                    q_h.release(1)
                else:
                    for j in range_(Q * nk):
                        q = q_h.acquire(1)
                        fq(q, ws, j)
                        q_h.release(1)
                for _ in range_(n_grp):
                    for k in range_(nk):
                        x = a_h.acquire(1)
                        fa(x, ws, k)
                        a_h.release(1)
                    fc(ws)
                    out = o_h.acquire(Q)
                    for k in range_(nk):
                        x = a_h.acquire(1)
                        fb(x, ws, *([out] if Q == 1 else [out[q] for q in range(Q)]), k)
                        a_h.release(1)
                    o_h.release(Q)

        workers = [Worker(core, [a1[c][r].cons(), qf[c].cons(), o1[c][r].prod(), k_q, k_a, k_c, k_b,
                                 Buffer(ws_ty, name=f"mx_ws{c}_{r}")],
                          tile=Tile(c, 2 + r), stack_size=self.STACK, while_true=False)
                   for c in range(COLS) for r in range(4)]

        def state_rows(b: int, t: int, m: int) -> TensorAccessPattern:  # (state b's tokens t, t + 8, .. of m)
            if b < fin:
                return TensorAccessPattern((T * H,), t * H, [m, 1, H // 576, 576], [COLS * H, 0, 576, 1])
            if dealt:
                return TensorAccessPattern((T * R,), t * R, [m, 2, nk, CH], [COLS * R, CH, 2 * CH, 1])
            return TensorAccessPattern((T * R,), t * R, [m, 1, R // 576, 576], [COLS * R, 0, 576, 1])

        def seq(*args: RuntimeData | list[ObjectFifoHandle]) -> None:
            *S, qs = args[:n + 1]
            X, (ah, qh, oh) = args[n + 1:-3], args[-3:]
            assert isinstance(ah, list) and isinstance(qh, list) and isinstance(oh, list)
            tg = TaskGroup()
            for c in range(COLS):
                nt = T // COLS  # (the column's tokens c, c + 8, ..)
                for t0 in range(0, nt, MAX_BD_ITER):  # (a chained fill repeats at most MAX_BD_ITER times)
                    m = min(MAX_BD_ITER, nt - t0)
                    parts = [ChainPart(s_, state_rows(b, c + COLS * t0, m)) for b, s_ in enumerate(S)]
                    chained_fill(ah[c], S[0], parts, tg)
                qh[c].fill(qs, TensorAccessPattern((Q * R,), 0, [1, Q, R // 576, 576], [0, R, 576, 1]), group=tg)
                # (a group's 4 rows, per query: tokens c + 8 (4 j + r))
                rows = TensorAccessPattern((T * H,), c * H, [n_grp, 4, 2, H // 2], [4 * COLS * H, COLS * H, H // 2, 1])
                if Q == 1:
                    oh[c].drain(X[0], rows, group=tg, wait=True)
                else:
                    chained_fill(oh[c], X[0], [ChainPart(x, rows) for x in X], tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [*(array((self._n_state(b),), bf) for b in range(n)), array((Q * R,), bf),
                           *([array((T * H,), bf)] * Q), [f.prod(tile=Tile(c, 0)) for c, f in enumerate(a3)],
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(qf)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        return Program(rt, workers=workers).resolve_program()


class InkResidOperator(ArtcOperator):
    """A post conv and the residual of T tokens (module docstring). Runtime sequence: Y (the conv's inputs: rows of
    ``y_pitch`` bf16, column c's slice at c ``y_col``), CUR (non-``block``: (T, H) fp32 as bf16 pairs), TAPS ([COLS][4][C]
    bf16), HIST (the visit's history windows: per column ``hist_rows`` rows of C fp32; read at ``P_HA``, its rows 0 .. 2
    written), OUT ((T, H) fp32: cur', in place over CUR or a block's new state). Parameters ``params``."""

    STACK = 1024
    p = kernel_prefix("irs")

    def __init__(self, *, T: int, block: bool, y_pitch: int, y_col: int, hist_rows: int = 8):
        H = HIDDEN
        self.C = H // COLS
        assert T % TB == 0 and T >= 8 and self.C % 32 == 0 and y_col >= self.C and y_pitch >= COLS * y_col - (y_col - self.C)
        self.T, self.block, self.y_pitch, self.y_col, self.H, self.hist_rows = T, block, y_pitch, y_col, H, hist_rows
        super().__init__()

    def workspace(self) -> dict[str, int]:
        C = self.C
        return regions([("taps", 8 * C), ("win", 16 * C), ("hl", 16 * C), ("snap", 12 * C), ("st", 64)])

    def get_kernel_src(self) -> str:
        return _SRC.render(op="resid", p=self.p, w=Attr(self.workspace()), C=self.C, TB=TB, BLOCK=self.block,
                           SC=repr(float(np.float32(5 ** -0.5))))

    @property
    def n_hist(self) -> int:
        return COLS * self.hist_rows * 2 * self.C

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H = self.T, self.H
        cur = [] if self.block else [ArgSpec("in", (2 * T * H,), bfloat16)]
        return [ArgSpec("in", (T * self.y_pitch,), bfloat16), *cur, ArgSpec("in", (COLS * 4 * self.C,), bfloat16),
                ArgSpec("out", (self.n_hist,), bfloat16), ArgSpec("out", (2 * T * H,), bfloat16)]

    def params(self, n: int, a: int) -> dict[str, int]:
        """The scratchpad parameters of a chunk of n valid tokens whose history is its windows' rows a .. a + 2."""
        assert 3 <= n <= self.T and 0 <= a <= self.hist_rows - 3, (n, a)
        return {P_N: n, P_HA: 2 * self.C * a}

    def get_design(self) -> Module:
        p, T, H, C = self.p, self.T, self.H, self.C
        bf = bfloat16
        x_ty = array((TB * C * (1 if self.block else 3),), bf)  # a block's inputs (and cur)
        b_ty = array((4 * C + 6 * C,), bf)  # the taps, the history
        o_ty = array((TB * C,), np.float32)
        s_ty = array((3 * C,), np.float32)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        k_prm = Kernel(f"{p}_prm", [b_ty, ws_ty])
        k_run = Kernel(f"{p}_run", [x_ty, ws_ty, o_ty, np.int32])
        k_snap = Kernel(f"{p}_snap", [ws_ty, s_ty])
        p_n, p_ha = ScratchpadParameter(P_N, np.int32), ScratchpadParameter(P_HA, np.int32)
        nb = T // TB
        af = [ObjectFifo(x_ty, name=f"rs_a{c}", depth=2) for c in range(COLS)]
        bf_ = [ObjectFifo(b_ty, name=f"rs_b{c}", depth=1) for c in range(COLS)]
        of = [ObjectFifo(o_ty, name=f"rs_o{c}", depth=2) for c in range(COLS)]
        sf = [ObjectFifo(s_ty, name=f"rs_s{c}", depth=1) for c in range(COLS)]

        def core(a_h: ObjectFifoHandle, b_h: ObjectFifoHandle, o_h: ObjectFifoHandle, s_h: ObjectFifoHandle,
                 fprm: Kernel, frun: Kernel, fsnap: Kernel, ws: Buffer, pn: ScratchpadParameter) -> None:
            for _ in forever_():
                b = b_h.acquire(1)
                fprm(b, ws)
                b_h.release(1)
                n = pn.read()
                for _ in range_(nb):
                    x = a_h.acquire(1)
                    out = o_h.acquire(1)
                    frun(x, ws, out, n)
                    o_h.release(1)
                    a_h.release(1)
                out = s_h.acquire(1)
                fsnap(ws, out)
                s_h.release(1)

        workers = [Worker(core, [af[c].cons(), bf_[c].cons(), of[c].prod(), sf[c].prod(), k_prm, k_run, k_snap,
                                 Buffer(ws_ty, name=f"rs_ws{c}"), p_n],
                          tile=Tile(c, 2), stack_size=self.STACK, while_true=False)
                   for c in range(COLS)]
        yp, yc, nh, hr = self.y_pitch, self.y_col, self.n_hist, self.hist_rows

        def fills(Y: RuntimeData, cur: list[RuntimeData], ah: list[ObjectFifoHandle], c: int, b0: int, b1: int,
                  tg: TaskGroup, wait: bool = False) -> None:  # (blocks b0 .. b1 of column c: a chained fill repeats
            # MAX_BD_ITER times at most; ``wait``: a batch's, its group awaiting them before the next batch takes their
            # BDs)
            for b in range(b0, b1, MAX_BD_ITER):
                m = min(MAX_BD_ITER, b1 - b)
                parts = [ChainPart(Y, TensorAccessPattern((T * yp,), c * yc + TB * b * yp, [m, 1, TB, C],
                                                          [TB * yp, 0, yp, 1]))]
                if cur:
                    parts.append(ChainPart(cur[0], TensorAccessPattern((2 * T * H,), 2 * C * c + TB * b * 2 * H,
                                                                       [m, 1, TB, 2 * C], [TB * 2 * H, 0, 2 * H, 1])))
                chained_fill(ah[c], Y, parts, tg, wait=wait)

        def rest(TAPS: RuntimeData, HIST: RuntimeData, OUT: RuntimeData, bh: list[ObjectFifoHandle],
                 oh: list[ObjectFifoHandle], sh: list[ObjectFifoHandle], c: int,
                 tg: TaskGroup) -> None:  # (column c's taps and history, its drains)
            chained_fill(bh[c], TAPS, [
                ChainPart(TAPS, TensorAccessPattern((COLS * 4 * C,), 4 * C * c, [1, 1, 1, 4 * C], [0, 0, 0, 1])),
                ChainPart(HIST, TensorAccessPattern((nh,), c * hr * 2 * C, [1, 1, 3, 2 * C], [0, 0, 2 * C, 1]),
                          offset_parameter=p_ha)], tg)
            rows = [1, T, 1, 2 * C], [0, 2 * H, 0, 1]
            if T > 1024:  # (a BD dimension's size: the rows as [T / 8][8])
                rows = [1, T // 8, 8, 2 * C], [0, 16 * H, 2 * H, 1]
            oh[c].drain(OUT, TensorAccessPattern((2 * T * H,), 2 * C * c, *rows), group=tg, wait=True)
            sh[c].drain(HIST, TensorAccessPattern((nh,), c * hr * 2 * C, [1, 1, 3, 2 * C], [0, 0, 2 * C, 1]),
                         group=tg, wait=True)

        batch = 4 * MAX_BD_ITER  # (a group's fills at most: blocks of a shim tile's 16 BDs; a longer chunk in batches)

        def seq(*args: RuntimeData | list[ObjectFifoHandle]) -> None:
            Y, *cur, TAPS, HIST, OUT, ah, bh, oh, sh = args
            assert isinstance(ah, list) and isinstance(bh, list) and isinstance(oh, list) and isinstance(sh, list)
            sync_parameters()
            if nb <= batch:
                tg = TaskGroup()
                for c in range(COLS):
                    fills(Y, cur, ah, c, 0, nb, tg)
                    rest(TAPS, HIST, OUT, bh, oh, sh, c, tg)
                tg.finish()
                return
            td = TaskGroup()  # (the taps and the drains: the chunk's; the fills in batches, each awaited)
            for c in range(COLS):
                rest(TAPS, HIST, OUT, bh, oh, sh, c, td)
            for f0 in range(0, nb, batch):
                tg = TaskGroup()
                for c in range(COLS):
                    fills(Y, cur, ah, c, f0, min(nb, f0 + batch), tg, wait=True)
                tg.finish()
            td.finish()

        types = [array((T * yp,), bf)] + ([] if self.block else [array((2 * T * H,), bf)]) + \
            [array((COLS * 4 * C,), bf), array((nh,), bf), array((2 * T * H,), bf)]
        rt = Runtime(seq, [*types, [f.prod(tile=Tile(c, 0)) for c, f in enumerate(af)],
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(bf_)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(of)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(sf)]])
        return Program(rt, workers=workers).resolve_program()


class InkGateOperator(ArtcOperator):
    """The attention output's gates of T tokens (module docstring). Runtime sequence: A (the attention's output: T x
    COLS ``heads`` hd as bfp16 panels [T / 8][COLS heads hd / 8]), G (the q GEMM's output, rows of ``lq_pitch`` COLS
    bf16, column c's gate logits from c ``lq_pitch`` + ``gate_off``), O (out: A's layout; A in place)."""

    STACK = 1024
    p = kernel_prefix("igt")

    def __init__(self, *, T: int, lq_pitch: int, gate_off: int):
        assert T % 32 == 0
        self.T, self.lq_pitch, self.gate_off, self.heads, self.hd = T, lq_pitch, gate_off, HEADS, HD
        self.np_ = HEADS * HD // 8  # (a column's panels of a token group)
        super().__init__()

    def get_kernel_src(self) -> str:
        return _SRC.render(op="gate", p=self.p, NP=self.np_)

    @property
    def n_a(self) -> int:
        return self.T * COLS * self.heads * self.hd * 9 // 16

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.n_a,), bfloat16), ArgSpec("in", (self.T * COLS * self.lq_pitch,), bfloat16),
                ArgSpec("out", (self.n_a,), bfloat16)]

    def get_design(self) -> Module:
        p, T, npn = self.p, self.T, self.np_
        bf = bfloat16
        pan = npn * 36  # (bf16 units of a column's panels of a token group)
        gr = 8 * 8 * npn  # (bf16 of a token group's gates)
        x_ty = array((pan + gr,), bf)
        a_ty = array((pan,), bf)
        s_ty = array((gr,), bf)  # (a group's sigmoids)
        k_run = Kernel(f"{p}_run", [x_ty, a_ty, s_ty])
        n_tg = T // 8
        n_obj = n_tg // 4  # (a column's objects: 4 token groups, one a core)
        x3 = [ObjectFifo(array((4 * (pan + gr),), bf), name=f"gt_x{c}", depth=2) for c in range(COLS)]
        x1 = [x3[c].cons().split([r * (pan + gr) for r in range(4)], tile=Tile(c, 1), depths=[2] * 4, obj_types=[x_ty] * 4,
                                 names=[f"gt_x{c}_{r}" for r in range(4)]) for c in range(COLS)]
        o3 = [ObjectFifo(array((4 * pan,), bf), name=f"gt_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([r * pan for r in range(4)], tile=Tile(c, 1), depths=[2] * 4, obj_types=[a_ty] * 4,
                                names=[f"gt_o{c}_{r}" for r in range(4)]) for c in range(COLS)]

        def core(x_h: ObjectFifoHandle, o_h: ObjectFifoHandle, frun: Kernel, sig: Buffer) -> None:
            for _ in forever_():
                for _ in range_(n_obj):
                    x = x_h.acquire(1)
                    o = o_h.acquire(1)
                    frun(x, o, sig)
                    o_h.release(1)
                    x_h.release(1)

        workers = [Worker(core, [x1[c][r].cons(), o1[c][r].prod(), k_run, Buffer(s_ty, name=f"gt_s{c}_{r}")],
                          tile=Tile(c, 2 + r), stack_size=self.STACK, while_true=False)
                   for c in range(COLS) for r in range(4)]
        n_a, N = self.n_a, COLS * self.lq_pitch
        row = COLS * pan  # (a token group's panels of every column)

        def seq(A: RuntimeData, G: RuntimeData, O: RuntimeData, xh: list[ObjectFifoHandle],
                oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for c in range(COLS):  # (per token group its panels, then its gates: a chained fill repeats MAX_BD_ITER times)
                for g0 in range(0, n_tg, MAX_BD_ITER):
                    m = min(MAX_BD_ITER, n_tg - g0)
                    chained_fill(xh[c], A, [
                        ChainPart(A, TensorAccessPattern((n_a,), c * pan + g0 * row, [m, 1, 1, pan], [row, 0, 0, 1])),
                        ChainPart(G, TensorAccessPattern((T * N,), c * self.lq_pitch + self.gate_off + 8 * g0 * N,
                                                         [m, 1, 8, 8 * npn], [8 * N, 0, N, 1]))], tg)
                oh[c].drain(O, TensorAccessPattern((n_a,), c * pan, [1, n_tg, 1, pan], [0, row, 0, 1]), group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((n_a,), bf), array((T * N,), bf), array((n_a,), bf),
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(x3)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        return Program(rt, workers=workers).resolve_program()


class InkBlendOperator(ArtcOperator):
    """A controller's blend of T tokens (module docstring). Runtime sequence: GA, GB (the down halves' outputs, fp32
    panels as bf16 pairs: [block of 8 tokens][k block 8][token 8][8], ``prefill.gemm.plan_phase``'s ``panels``; a block 2 KB,
    one run of the shim), CS, MS ((T, H) bf16), W (the image's ``ctl_<stream>`` region: per column [F 288][64] then
    [G 288][64] bf16, ``w_stride`` bf16 apart), OUT ((T, H) bf16).

    A column's inputs arrive in two streams of small objects, so that the next blocks stream in while a block is
    computed: one to all its cores (a ``G_PIECE``-bf16 object each: the weights, core by core and output tile by tile,
    F's 8 rows then G's; then per block of 8 tokens GA's 8 panels, 4 an object, and GB's), one split among them (core
    r's 8 tokens x 72 channels of CS, then of MS). The shim reads CS and MS and writes OUT as whole rows of the column's
    channels (576 bytes a run; a core's channels alone are 144): the memtile holds a block of 8 tokens as [core][token]
    [channel] and streams the whole side row by row (``l1_layout.interleave_pools``)."""

    STACK = 1280  # (the deepest frame: the gates' accumulators and table pass)
    G_PIECE = 512  # bf16 of an object of the broadcast stream: 8 rows of W, 4 panels of a g half
    G_DEPTH, S_DEPTH = 8, 4  # a core's objects of each stream: two blocks
    MEM_G, MEM_S = 4, 1  # the memtile's (cur's and msg's: a block of a column's rows, ``interleave_pools``)
    p = kernel_prefix("ibl")

    def __init__(self, *, T: int, w_stride: int):
        self.C = CH
        # (the broadcast stream's channel queues the weights' task and one per MAX_BD_ITER blocks: four at most)
        assert T % 8 == 0 and T <= 3 * 8 * MAX_BD_ITER and w_stride >= 2 * self.C * RANK
        self.T, self.w_stride, self.H = T, w_stride, HIDDEN
        super().__init__()

    def workspace(self) -> dict[str, int]:
        return regions([("wp", 2 * 9 * 16 * 72), ("gp", 16 * 72), ("c", 18 * 256)])

    def get_kernel_src(self) -> str:
        return _SRC.render(op="blend", p=self.p, wb=Attr(self.workspace()))

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H, nd = self.T, self.H, self.T * 2 * RANK
        return [ArgSpec("in", (nd,), bfloat16), ArgSpec("in", (nd,), bfloat16), ArgSpec("in", (T * H,), bfloat16),
                ArgSpec("in", (T * H,), bfloat16), ArgSpec("in", (COLS * self.w_stride,), bfloat16),
                ArgSpec("out", (T * H,), bfloat16)]

    def get_design(self) -> Module:
        p, T, H, C = self.p, self.T, self.H, self.C
        bf = bfloat16
        rows = C // 4  # (a core's channels)
        piece = self.G_PIECE
        g_ty = array((piece,), bf)  # 8 rows of W [64], or 4 panels of a g half (fp32)
        s_ty = array((8 * rows,), bf)  # a core's cur or msg of a block
        o_ty = array((8 * rows,), bf)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        words = kmath.SIGMOID.table_words()
        tab_ty = array((words.size,), np.uint32)
        k_prm = Kernel(f"{p}_prm", [g_ty, g_ty, ws_ty, np.int32, np.int32, np.int32])
        k_gate = Kernel(f"{p}_gate", [g_ty] * 4 + [ws_ty, tab_ty, tab_ty])
        k_mix = Kernel(f"{p}_mix", [s_ty, s_ty, ws_ty, o_ty])
        nb = T // 8
        g3 = [ObjectFifo(g_ty, name=f"bl_g{c}", depth=self.MEM_G) for c in range(COLS)]
        g1 = [g3[c].cons().forward(tile=Tile(c, 1), obj_type=g_ty, depth=self.MEM_G, name=f"bl_gm{c}")
              for c in range(COLS)]
        s3 = [ObjectFifo(array((4 * 8 * rows,), bf), name=f"bl_s{c}", depth=self.MEM_S) for c in range(COLS)]
        # (the memtile turns a core's [token 8][channel 72] into the kernel's [output tile 9][token 8][8], and back)
        walk = stream_walk(8 * rows, [(rows // 8, 8), (8, rows), (8, 1)])
        s1 = [s3[c].cons().split([r * 8 * rows for r in range(4)], tile=Tile(c, 1), depths=[self.MEM_S] * 4,
                                 obj_types=[s_ty] * 4, names=[f"bl_s{c}_{r}" for r in range(4)], to_stream=[walk] * 4)
              for c in range(COLS)]
        o3 = [ObjectFifo(array((4 * 8 * rows,), bf), name=f"bl_o{c}", depth=self.MEM_S) for c in range(COLS)]
        o1 = [o3[c].prod().join([r * 8 * rows for r in range(4)], tile=Tile(c, 1), depths=[2] * 4, obj_types=[o_ty] * 4,
                                names=[f"bl_o{c}_{r}" for r in range(4)], from_stream=[walk] * 4) for c in range(COLS)]

        def core(g_h: ObjectFifoHandle, s_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fprm: Kernel, fgate: Kernel,
                 fmix: Kernel, ws: Buffer, ta: Buffer, tb: Buffer, r: int) -> None:
            for _ in forever_():
                for rr in range_(4):
                    for j in range_(9):
                        w = g_h.acquire(2)
                        fprm(w[0], w[1], ws, rr, j, r)
                        g_h.release(2)
                for _ in range_(nb):
                    g = g_h.acquire(4)
                    fgate(g[0], g[1], g[2], g[3], ws, ta, tb)
                    g_h.release(4)
                    x = s_h.acquire(2)
                    o = o_h.acquire(1)
                    fmix(x[0], x[1], ws, o)
                    o_h.release(1)
                    s_h.release(2)

        # (the sigmoid table's two copies in two banks: ``kmath.table_pass``)
        tabs = [[Buffer(tab_ty, name=f"bl_t{c}_{r}_{i}", initial_value=words) for i in range(2)]
                for c in range(COLS) for r in range(4)]
        workers = [Worker(core, [g1[c].cons(depth=self.G_DEPTH), s1[c][r].cons(depth=self.S_DEPTH), o1[c][r].prod(), k_prm,
                                 k_gate, k_mix,
                                 Buffer(ws_ty, name=f"bl_ws{c}_{r}"), *tabs[4 * c + r], r],
                          tile=Tile(c, 2 + r), stack_size=self.STACK, while_true=False)
                   for c in range(COLS) for r in range(4)]
        nw, nd = COLS * self.w_stride, T * 2 * RANK
        g = 8 * 2 * RANK  # (a block of a g half)

        def seq(GA: RuntimeData, GB: RuntimeData, CS: RuntimeData, MS: RuntimeData, W: RuntimeData, OUT: RuntimeData,
                gh: list[ObjectFifoHandle], sh: list[ObjectFifoHandle], oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for c in range(COLS):
                # (core rr's output tile j: F's rows 72 rr + 8 j .., then G's)
                gh[c].fill(W, TensorAccessPattern((nw,), c * self.w_stride, [4, 9, 2, piece],
                                                  [rows * RANK, 8 * RANK, C * RANK, 1]), group=tg)
                for b0 in range(0, nb, MAX_BD_ITER):  # (a chained fill repeats at most MAX_BD_ITER times)
                    m = min(MAX_BD_ITER, nb - b0)
                    chained_fill(gh[c], GA, [
                        ChainPart(GA, TensorAccessPattern((nd,), b0 * g, [m, 1, 1, g], [g, 0, 0, 1])),
                        ChainPart(GB, TensorAccessPattern((nd,), b0 * g, [m, 1, 1, g], [g, 0, 0, 1]))], tg)
                    chained_fill(sh[c], CS, [  # (whole rows: the memtile deals them out, ``interleave_pools``)
                        ChainPart(CS, TensorAccessPattern((T * H,), c * C + 8 * b0 * H, [m, 1, 8, C], [8 * H, 0, H, 1])),
                        ChainPart(MS, TensorAccessPattern((T * H,), c * C + 8 * b0 * H, [m, 1, 8, C], [8 * H, 0, H, 1]))],
                        tg)
                oh[c].drain(OUT, TensorAccessPattern((T * H,), c * C, [nb, 1, 8, C], [8 * H, 0, H, 1]), group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((nd,), bf), array((nd,), bf), array((T * H,), bf),
                           array((T * H,), bf), array((nw,), bf), array((T * H,), bf),
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(g3)],
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(s3)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        module = Program(rt, workers=workers).resolve_program()
        interleave_pools(module, {f.name for f in (*s3, *o3)}, rows)
        return module


def coef_offset(i: int, t: int = 0) -> int:
    """Byte offset in the coefficients (``InkCoefOperator``'s CF) of token t's of the core's layer i: ``InkMessageOperator``'s
    argument (its 4 streams' three coefficients ``QG`` fp32 apart)."""
    return 4 * (t * CF_ROW + i // 4 * 3 * QG + i % 4 * 4)


class InkScoreOperator(ArtcOperator):
    """The messages' scores of T tokens, once a pass: per column its channels' part of the dots of the bank's two states with
    every message query, and of the states' squares and product (``InkCoefOperator`` sums the columns). Runtime sequence: M,
    X (the states, (T, H) fp32 as bf16 pairs), Q (rows of H fp32, ``q_rows`` a layer, its 4 message queries first; 12 layers),
    PS (out: [column 8][block][core 4][256] fp32). A column's channels go to its 4 cores in blocks of 8 tokens; cores 0 .. 2:
    16 queries each (4 layers'), hi + lo panels resident, their dots on the MMUL (three products); core 3 the squares."""

    STACK = 1536
    p = kernel_prefix("isc")

    def __init__(self, *, T: int, q_rows: int = 8):
        assert T % 8 == 0 and T // 8 <= MAX_BD_ITER, T
        self.T, self.q_rows, self.C, self.H = T, q_rows, CH, HIDDEN
        super().__init__()

    def workspace(self) -> dict[str, int]:
        return regions([("qp", 72 * 4 * self.C // 8), ("sp", 72 * 2 * self.C // 8)])

    def get_kernel_src(self) -> str:
        return _SRC.render(op="score", p=self.p, w=Attr(self.workspace()), C=self.C)

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H = self.T, self.H
        return [ArgSpec("in", (2 * T * H,), bfloat16), ArgSpec("in", (2 * T * H,), bfloat16),
                ArgSpec("in", (2 * 12 * self.q_rows * H,), bfloat16), ArgSpec("out", (2 * COLS * T // 8 * PS_BLOCK,), bfloat16)]

    def get_design(self) -> Module:
        p, T, H, C = self.p, self.T, self.H, self.C
        bf = bfloat16
        nb = T // 8
        x_ty = array((2 * QG * C,), bf)  # 8 tokens of both states, or 16 queries (the column's channels, fp32)
        o_ty = array((PS_BLOCK // 2,), bf)
        ws_ty = array((self.workspace()["size"] // 4,), np.float32)
        k_q = Kernel(f"{p}_q", [x_ty, ws_ty, np.int32, np.int32])
        k_run = Kernel(f"{p}_run", [x_ty, ws_ty, o_ty, np.int32])
        x3 = [ObjectFifo(x_ty, name=f"sc_x{c}", depth=2) for c in range(COLS)]
        x1 = [x3[c].cons().forward(tile=Tile(c, 1), obj_type=x_ty, depth=2, name=f"sc_xm{c}") for c in range(COLS)]
        o3 = [ObjectFifo(array((2 * PS_BLOCK,), bf), name=f"sc_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([r * PS_BLOCK // 2 for r in range(4)], tile=Tile(c, 1), depths=[2] * 4, obj_types=[o_ty] * 4,
                                names=[f"sc_o{c}_{r}" for r in range(4)]) for c in range(COLS)]

        def core(x_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fq: Kernel, frun: Kernel, ws: Buffer, r: int) -> None:
            for _ in forever_():
                for i in range_(3):
                    x = x_h.acquire(1)
                    fq(x, ws, i, r)
                    x_h.release(1)
                for _ in range_(nb):
                    x = x_h.acquire(1)
                    o = o_h.acquire(1)
                    frun(x, ws, o, r)
                    o_h.release(1)
                    x_h.release(1)

        workers = [Worker(core, [x1[c].cons(), o1[c][r].prod(), k_q, k_run, Buffer(ws_ty, name=f"sc_ws{c}_{r}"), r],
                          tile=Tile(c, 2 + r), stack_size=self.STACK, while_true=False)
                   for c in range(COLS) for r in range(4)]
        qr, n_q, n_ps = 2 * self.q_rows * H, 2 * 12 * self.q_rows * H, 2 * COLS * nb * PS_BLOCK

        def seq(M: RuntimeData, X: RuntimeData, Q: RuntimeData, PS: RuntimeData, xh: list[ObjectFifoHandle],
                oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for c in range(COLS):
                xh[c].fill(Q, TensorAccessPattern((n_q,), 2 * C * c, [3, 4, 4, 2 * C], [4 * qr, qr, 2 * H, 1]), group=tg)
                rows = [nb, 1, 8, 2 * C], [16 * H, 0, 2 * H, 1]
                chained_fill(xh[c], M, [ChainPart(s, TensorAccessPattern((2 * T * H,), 2 * C * c, *rows)) for s in (M, X)], tg)
                oh[c].drain(PS, TensorAccessPattern((n_ps,), 2 * PS_BLOCK * nb * c, [1, nb, 2, PS_BLOCK],
                                                    [0, 2 * PS_BLOCK, PS_BLOCK, 1]), group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((2 * T * H,), bf), array((2 * T * H,), bf), array((n_q,), bf),
                           array((n_ps,), bf), [f.prod(tile=Tile(c, 0)) for c, f in enumerate(x3)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        return Program(rt, workers=workers).resolve_program()


class InkCoefOperator(ArtcOperator):
    """The messages' coefficients of T tokens, once a pass, from ``InkScoreOperator``'s partial sums: for states s_0, s_1 of the
    bank and message query q, r_b = rms(s_b) (eps ``eps``), w = softmax_b(q . s_b / r_b / sqrt(H)): w_b / r_b and 1 / rms(sum_b
    w_b s_b / r_b). Runtime sequence: PS, CF (out: (T, ``CF_ROW``) fp32, ``coef_offset``). Block b of 8 tokens on the core of
    column b % 8."""

    STACK = 2560
    p = kernel_prefix("icf")

    def __init__(self, *, T: int, eps: float = InklingConfig.MIX_EPS):
        assert T % (8 * COLS) == 0 and T // (8 * COLS) <= MAX_BD_ITER, T
        self.T, self.eps, self.H = T, eps, HIDDEN
        super().__init__()

    def get_kernel_src(self) -> str:
        return _SRC.render(op="coef", p=self.p, H=self.H, eps=repr(self.eps),
                           SC=repr(float(np.float32(1 / np.log(2) / np.sqrt(self.H)))))

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (2 * COLS * self.T // 8 * PS_BLOCK,), bfloat16), ArgSpec("out", (2 * self.T * CF_ROW,), bfloat16)]

    def get_design(self) -> Module:
        p, T = self.p, self.T
        bf = bfloat16
        nb, n = T // 8, T // (8 * COLS)
        x_ty, o_ty = array((2 * PS_BLOCK,), bf), array((2 * 8 * CF_ROW,), bf)
        acc_ty = array((PS_BLOCK,), np.float32)
        k_add = Kernel(f"{p}_add", [x_ty, acc_ty, np.int32])
        k_run = Kernel(f"{p}_run", [acc_ty, o_ty])
        xf = [ObjectFifo(x_ty, name=f"cf_x{c}", depth=2) for c in range(COLS)]
        of = [ObjectFifo(o_ty, name=f"cf_o{c}", depth=2) for c in range(COLS)]

        def core(x_h: ObjectFifoHandle, o_h: ObjectFifoHandle, fadd: Kernel, frun: Kernel, acc: Buffer) -> None:
            for _ in forever_():
                for _ in range_(n):
                    for i in range_(COLS):
                        x = x_h.acquire(1)
                        fadd(x, acc, i)
                        x_h.release(1)
                    o = o_h.acquire(1)
                    frun(acc, o)
                    o_h.release(1)

        workers = [Worker(core, [xf[c].cons(), of[c].prod(), k_add, k_run, Buffer(acc_ty, name=f"cf_acc{c}")], tile=Tile(c, 2),
                          stack_size=self.STACK, while_true=False) for c in range(COLS)]
        n_ps, row = 2 * COLS * nb * PS_BLOCK, 2 * 8 * CF_ROW

        def seq(PS: RuntimeData, CF: RuntimeData, xh: list[ObjectFifoHandle], oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for c in range(COLS):  # (per block the columns' parts)
                xh[c].fill(PS, TensorAccessPattern((n_ps,), 2 * PS_BLOCK * c, [n, COLS, 2, PS_BLOCK],
                                                   [2 * PS_BLOCK * COLS, 2 * PS_BLOCK * nb, PS_BLOCK, 1]), group=tg)
                oh[c].drain(CF, TensorAccessPattern((nb * row,), row * c, [1, n, 2, row // 2], [0, COLS * row, row // 2, 1]),
                            group=tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((n_ps,), bf), array((nb * row,), bf), [f.prod(tile=Tile(c, 0)) for c, f in enumerate(xf)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(of)]])
        return Program(rt, workers=workers).resolve_program()


class InkMessageOperator(ArtcOperator):
    """The four messages of a loop visit of T tokens from one read of the bank: msg_s = c0_s M + c1_s X as bf16 rows, and
    msg_s / rms(msg_s) as bfp16 panels (the inputs of the controllers' message halves), the coefficients given
    (``InkCoefOperator``). Runtime sequence: M, X (the bank's states, (T, H) fp32 as bf16 pairs), CF (from the visit's first
    coefficient on, ``coef_offset``), the four streams' rows (out: (T, H) bf16 each), their panels (out: (T, H) bfp16 each).
    Column c its slice of the hidden, core r stream r, in blocks of 8 tokens."""

    STACK = 1536
    p = kernel_prefix("ims")

    def __init__(self, *, T: int):
        assert T % 8 == 0 and T // 8 <= MAX_BD_ITER, T  # (a chain of 8 BDs a column, one repeat a block)
        self.T, self.C, self.H = T, CH, HIDDEN
        super().__init__()

    def get_kernel_src(self) -> str:
        return _SRC.render(op="msg", p=self.p, C=self.C)

    @property
    def n_cf(self) -> int:
        """bf16 units of a visit's coefficients: from its first to its last (rows of ``CF_ROW`` fp32)."""
        return 2 * ((self.T - 1) * CF_ROW + 2 * QG + 4)

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H = self.T, self.H
        return [ArgSpec("in", (2 * T * H,), bfloat16), ArgSpec("in", (2 * T * H,), bfloat16),
                ArgSpec("in", (self.n_cf,), bfloat16)] + [
                    ArgSpec("out", (n,), bfloat16) for n in (T * H, T * H * 9 // 16) for _ in range(4)]

    def get_design(self) -> Module:
        p, T, H, C = self.p, self.T, self.H, self.C
        bf = bfloat16
        nb, pan, cw, cp = T // 8, C // 8 * 36, 2 * 12, 2 * CF_ROW
        x_ty = array((8 * cw + 2 * 8 * 2 * C,), bf)
        part = 8 * C + pan
        o_ty = array((part,), bf)
        k_run = Kernel(f"{p}_run", [x_ty, o_ty, np.int32])
        x3 = [ObjectFifo(x_ty, name=f"ms_x{c}", depth=2) for c in range(COLS)]
        x1 = [x3[c].cons().forward(tile=Tile(c, 1), obj_type=x_ty, depth=2, name=f"ms_xm{c}") for c in range(COLS)]
        o3 = [ObjectFifo(array((4 * part,), bf), name=f"ms_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([r * part for r in range(4)], tile=Tile(c, 1), depths=[2] * 4, obj_types=[o_ty] * 4,
                                names=[f"ms_o{c}_{r}" for r in range(4)]) for c in range(COLS)]

        def core(x_h: ObjectFifoHandle, o_h: ObjectFifoHandle, frun: Kernel, r: int) -> None:
            for _ in forever_():
                for _ in range_(nb):
                    x = x_h.acquire(1)
                    o = o_h.acquire(1)
                    frun(x, o, r)
                    o_h.release(1)
                    x_h.release(1)

        workers = [Worker(core, [x1[c].cons(), o1[c][r].prod(), k_run, r], tile=Tile(c, 2 + r), stack_size=self.STACK, while_true=False) for c in range(COLS) for r in range(4)]

        def seq(M: RuntimeData, X: RuntimeData, CF: RuntimeData, m0: RuntimeData, m1: RuntimeData, m2: RuntimeData,
                m3: RuntimeData, p0: RuntimeData, p1: RuntimeData, p2: RuntimeData, p3: RuntimeData,
                xh: list[ObjectFifoHandle], oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for c in range(COLS):
                rows = [nb, 1, 8, 2 * C], [16 * H, 0, 2 * H, 1]
                chained_fill(xh[c], M, [
                    ChainPart(CF, TensorAccessPattern((self.n_cf,), 0, [nb, 8, 3, 8], [8 * cp, cp, 2 * QG, 1])),
                    ChainPart(M, TensorAccessPattern((2 * T * H,), 2 * C * c, *rows)),
                    ChainPart(X, TensorAccessPattern((2 * T * H,), 2 * C * c, *rows))], tg)
                chained_fill(oh[c], m0, [q for m, d in ((m0, p0), (m1, p1), (m2, p2), (m3, p3)) for q in (
                    ChainPart(m, TensorAccessPattern((T * H,), c * C, [nb, 1, 8, C], [8 * H, 0, H, 1])),
                    ChainPart(d, TensorAccessPattern((nb * COLS * pan,), c * pan, [nb, 1, 1, pan],
                                                     [COLS * pan, 0, 0, 1])))], tg, wait=True)
            tg.finish()

        rt = Runtime(seq, [array((2 * T * H,), bf), array((2 * T * H,), bf), array((self.n_cf,), bf),
                           *[array((T * H,), bf)] * 4, *[array((nb * COLS * pan,), bf)] * 4,
                           [f.prod(tile=Tile(c, 0)) for c, f in enumerate(x3)],
                           [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]])
        return Program(rt, workers=workers).resolve_program()


__all__ = ["CF_ROW", "CH", "PS_BLOCK", "P_HA", "TB", "InkBlendOperator", "InkCoefOperator", "InkGateOperator",
           "InkMessageOperator", "InkMixOperator", "InkResidOperator", "InkScoreOperator", "coef_offset"]

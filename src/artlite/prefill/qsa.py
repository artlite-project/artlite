"""``QsaPoolOperator``: Qwen4's indexer keys of a prefill chunk (``decode.qsa``) from its attention layer's input
projection: per block of ``qsa_block`` = 4 positions the pooled key (the block's raw keys summed, normed by the key
norm's weights (16 eps: the mean's norm), its first 64 dims rotated by the block's first position, NeoX's halves) as
the decode's records (KEYS: 8 blocks' keys a record, [d-block dim / 8][key 8] bfp16 panels), and the raw keys as bf16
rows [token][dim] (the decode's rings of the last blocks' raw keys come from them: the host's copy, ``prefill_hc``).

The raw keys are the GEMM's "ik" rows of each column (G's layout: dim / 8 values at column c's ``off``). One call takes
a whole chunk: column c (core (c, 2)) its R = T / 256 consecutive records (T < 256: one each, on T / 32 columns), per
record its 32 tokens' keys from G (8 runs of dim / 8 values a token), the key norm's weights (W: fp32) and the 8
blocks' rotations (CS: rows [cos 32 | sin 32] fp32 of the prep's table, 4 rows apart, from the chunk's first token's
row: ``attn256``'s QA_CS parameter), and puts out the record and the 32 tokens' raw rows. The records go into the
decode's KEYS of the layer (``records``: from record QA_REC on, the chunk's first position / 32) or, without
``records``, into an argument of the call's records.

Past 2051 positions each query attends the top 512 of its complete blocks by their scores, and every key from its open
block on (``decode.qsa``). Three operators per attention layer (templates ``qsa_score.cc.jinja``) select them:
``QsaPrepOperator`` turns the chunk's index queries (the attn_iq GEMM's rows) into the decode's Q panels (normed,
rotated, 4 heads of 4 tokens a set), ``QsaScoreOperator`` scores every query against every block of the layer's KEYS
up to the chunk's end as the decode's 16-bit keys (K16, [token][block]), ``QsaSelectOperator`` turns each query's row
into its blocks' bits (BM: [window][token][a byte a cache group]), which the head_dim-256 attention reads as masks
(``attn256.PrefillAttnOperator(qsa=)``: per pass and window of ``WINDOW`` cache groups its token groups' bytes)."""

import numpy as np
from aie.dialects import arith
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import (
    Buffer,
    Kernel,
    ObjectFifo,
    Program,
    Runtime,
    ScratchpadParameter,
    TaskGroup,
    Worker,
    sync_parameters,
)
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from ..operators import templating
from ..operators.base import ArgSpec, ArtcOperator
from ..operators.chain import ChainPart, chained_fill
from ..operators.design import COLS, MAX_BD_ITER, plus_i32, range32, times_i32
from ..operators.kernel_source import kernel_prefix
from .attn256 import QA_CS, QSA_PITCH, QSA_WINDOW

QA_REC = "qa_rec"  # bf16 offset of the chunk's first record in a layer's KEYS (the record's bf16 values x p0 / 32)
_SRC = templating.load("artlite/prefill/qsa.cc.jinja")
RING = 4  # positions a block
KEYS = 8  # blocks a record


class QsaPoolOperator(ArtcOperator):
    """The pooled keys and raw keys of a chunk of T tokens (module docstring) from G ([T][N] bf16: ``ik_off`` the
    column's first raw-key row in its ``pitch``), the table of ``cs_positions`` rows (``AttnPrepOperator``'s CS: QA_CS);
    ``records``: the REC argument a layer's KEYS of that many records (QA_REC), else the call's records; ``pad``: the
    records the REC argument extends past them (QA_REC's range: the tightest of the chunk sizes', so their largest
    less their smallest, as ``attn256``'s ``kv_pad``)."""

    STACK = 1024
    p = kernel_prefix("qp")

    def __init__(self, *, T: int, pitch: int, ik_off: int, cs_positions: int, records: int = 0, dim: int = 128,
                 eps: float = 1e-6, pad: int = 0):
        n = T // (RING * KEYS)  # (the chunk's records)
        self.cols = min(COLS, n)
        self.R = n // self.cols  # (records a column)
        assert n * RING * KEYS == T and self.R * self.cols == n and self.R <= MAX_BD_ITER and dim == 128, (T, dim)
        assert not records or records >= n, (records, n)
        self.T, self.pitch, self.ik_off, self.cs_positions, self.dim, self.eps = T, pitch, ik_off, cs_positions, dim, eps
        self.records, self.pad = records, pad if records else 0
        super().__init__()

    @property
    def rec_bytes(self) -> int:
        """A record's bytes (8 keys' dim / 8 blocks of 9 bytes)."""
        return 9 * self.dim

    def get_arg_spec(self) -> list[ArgSpec]:
        T, d = self.T, self.dim
        return [ArgSpec("in", (T * COLS * self.pitch,), bfloat16), ArgSpec("in", (self.cs_positions * 128,), bfloat16),
                ArgSpec("in", (2 * d,), bfloat16),
                ArgSpec("out", ((self.records + self.pad or self.cols * self.R) * self.rec_bytes // 2,), bfloat16),
                ArgSpec("out", (T * d,), bfloat16)]

    def params(self, p0: int, cs_row: int | None = None) -> dict[str, int]:
        """The parameters of a chunk at position p0 (a multiple of 32) whose first token's rotation is table row
        ``cs_row`` (default p0)."""
        assert p0 % (RING * KEYS) == 0, p0
        out = {QA_CS: 128 * (p0 if cs_row is None else cs_row)}
        return out | ({QA_REC: p0 // (RING * KEYS) * self.rec_bytes // 2} if self.records else {})

    def get_kernel_src(self) -> str:
        return _SRC.render(p=self.p, D=self.dim, eps16=repr(16 * float(np.float32(self.eps))))

    def get_mlir_artifact(self) -> Module:
        T, d, p, N = self.T, self.dim, self.p, COLS * self.pitch
        bf, f32 = np.dtype[bfloat16], np.dtype[np.float32]
        tk = RING * KEYS  # (a record's tokens)
        in_ty = np.ndarray[(tk * d,), bf]
        wc_ty = np.ndarray[(2 * d + KEYS * 128,), bf]  # (W, then the blocks' rotations: fp32)
        rec_ty = np.ndarray[(self.rec_bytes // 2,), bf]
        k_ty = np.ndarray[(KEYS * d,), f32]
        k_pool = Kernel(f"{p}_pool", "kernel.o", [in_ty, wc_ty, rec_ty, in_ty, k_ty])
        R, dp = self.R, 2 if self.R > 1 else 1
        fi = [ObjectFifo(in_ty, name=f"qp_i{c}", depth=dp) for c in range(self.cols)]
        fw = [ObjectFifo(wc_ty, name=f"qp_w{c}", depth=dp) for c in range(self.cols)]
        fo = [ObjectFifo(rec_ty, name=f"qp_o{c}", depth=dp) for c in range(self.cols)]
        fr = [ObjectFifo(in_ty, name=f"qp_r{c}", depth=dp) for c in range(self.cols)]

        def core(f_i, f_w, f_o, f_r, kp, k):
            for _ in range_(R):
                x, w, o, r = f_i.acquire(1), f_w.acquire(1), f_o.acquire(1), f_r.acquire(1)
                kp(x, w, o, r, k)
                f_r.release(1)
                f_o.release(1)
                f_w.release(1)
                f_i.release(1)

        workers = [Worker(core, [fi[c].cons(), fw[c].cons(), fo[c].prod(), fr[c].prod(), k_pool,
                                 Buffer(k_ty, name=f"qp_k{c}")], tile=Tile(c, 2), stack_size=self.STACK)
                   for c in range(self.cols)]
        p_cs = ScratchpadParameter(QA_CS, np.int32)
        p_rec = ScratchpadParameter(QA_REC, np.int32) if self.records else None
        n_cs, rb = self.cs_positions * 128, self.rec_bytes // 2
        n_rec = (self.records + self.pad or self.cols * R) * rb

        def seq(G, CS, W, REC, RAW, ih, wh, oh, rh):
            sync_parameters()
            tg = TaskGroup()
            for c in range(self.cols):  # (column c's records R c ..: its tokens tk R c ..)
                t0 = tk * R * c
                ih[c].fill(G, TensorAccessPattern((T * N,), t0 * N + self.ik_off, [R, tk, COLS, d // COLS],
                                                  [tk * N, N, self.pitch, 1]), group=tg)
                chained_fill(wh[c], W, [TensorAccessPattern((2 * d,), 0, [R, 1, 1, 2 * d], [0, 0, 0, 1]),
                                        ChainPart(CS, TensorAccessPattern((n_cs,), t0 * 128, [R, 1, KEYS, 128],
                                                                          [tk * 128, 0, RING * 128, 1]),
                                                  offset_parameter=p_cs)], tg)
                oh[c].drain(REC, TensorAccessPattern((n_rec,), R * c * rb, [1, 1, R, rb], [0, 0, rb, 1]),
                            offset_parameter=p_rec, group=tg, wait=True)
                rh[c].drain(RAW, TensorAccessPattern((T * d,), t0 * d, [1, R, tk * d // 1024, 1024],
                                                     [0, tk * d, 1024, 1]), group=tg, wait=True)
            tg.finish()

        hs = [[f.prod(tile=Tile(c, 0)) for c, f in enumerate(fi)], [f.prod(tile=Tile(c, 0)) for c, f in enumerate(fw)],
              [f.cons(tile=Tile(c, 0)) for c, f in enumerate(fo)], [f.cons(tile=Tile(c, 0)) for c, f in enumerate(fr)]]
        types = [np.ndarray[(s.shape[0],), bf] for s in self.get_arg_spec()]
        rt = Runtime(seq, [*types, *hs])
        return Program(NPU2(), rt, workers=workers).resolve_program()


QS_N = "qs_n"  # the KEYS records a score pass streams, in objects of ``QsaScoreOperator.R`` ((p0 + T) / 32 / R)
QL_P0 = "ql_p0"  # the chunk's first position (the select's queries' positions from it)
QL_NW = "ql_nw"  # (the select's long form) the windows of a row it streams (the chunk's complete blocks)
WINDOW = QSA_WINDOW  # cache groups (32 positions) of a window of the masked attention: BM's bytes a query and window
QP_BYTES = 2304  # bytes of 4 queries' Q panels ([d-block 16][octet 2] of 72 B)
_SEL = templating.load("artlite/prefill/qsa_score.cc.jinja")


class QsaPrepOperator(ArtcOperator):
    """The index queries of a chunk of T tokens as the score's Q panels (QP: per 4 tokens [d-block dim / 8][octet 2],
    the rows 4 s + h of token s's head h): q / rms(q) w, its first 64 dims rotated by the token's position (the decode's
    ``qprep``). From IQ ([T][N] bf16: the attn_iq GEMM's rows, ``iq_off`` the column's first in its ``pitch``: heads x
    dim / 8 values a column), the prep's cos / sin table (CS: QA_CS the chunk's first token's row) and the q norm's
    weights (W: dim fp32). Core (c, 2) takes tokens c T / 8 .. in objects of 4 [IQ | W | CS rows]."""

    STACK = 1024
    p = kernel_prefix("qq")

    def __init__(self, *, T: int, pitch: int, iq_off: int, cs_positions: int, heads: int = 4, dim: int = 128,
                 eps: float = 1e-6):
        assert T % 32 == 0 and heads == 4 and dim == 128 and heads * dim % COLS == 0, (T, heads, dim)
        self.T, self.pitch, self.iq_off, self.cs_positions, self.heads, self.dim = T, pitch, iq_off, cs_positions, heads, dim
        self.eps = eps
        super().__init__()

    def get_arg_spec(self) -> list[ArgSpec]:
        T, d = self.T, self.dim
        return [ArgSpec("in", (T * COLS * self.pitch,), bfloat16), ArgSpec("in", (self.cs_positions * 128,), bfloat16),
                ArgSpec("in", (2 * d,), bfloat16), ArgSpec("out", (T // 4 * QP_BYTES // 2,), bfloat16)]

    def params(self, p0: int, cs_row: int | None = None) -> dict[str, int]:
        """The parameters of a chunk at position p0 whose first token's rotation is table row ``cs_row`` (default
        p0)."""
        return {QA_CS: 128 * (p0 if cs_row is None else cs_row)}

    def get_kernel_src(self) -> str:
        return _SEL.render(p=self.p, kind="prep", D=self.dim, eps=repr(float(np.float32(self.eps))))

    def get_mlir_artifact(self) -> Module:
        T, d, p, N, hd = self.T, self.dim, self.p, COLS * self.pitch, self.heads * self.dim
        bf = np.dtype[bfloat16]
        in_ty = np.ndarray[(4 * hd + 2 * d + 4 * 128,), bf]  # (4 tokens' queries, W, their rotations)
        qp_ty = np.ndarray[(QP_BYTES // 2,), bf]
        rows_ty = np.ndarray[(16 * d,), np.dtype[np.float32]]
        k_prep = Kernel(f"{p}_prep", "kernel.o", [in_ty, rows_ty, qp_ty])
        n = T // COLS // 4  # (a core's objects)
        fi = [ObjectFifo(in_ty, name=f"qq_i{c}", depth=2) for c in range(COLS)]
        fo = [ObjectFifo(qp_ty, name=f"qq_o{c}", depth=2) for c in range(COLS)]

        def core(f_i, f_o, kp, rows):
            for _ in range_(n):
                x, o = f_i.acquire(1), f_o.acquire(1)
                kp(x, rows, o)
                f_o.release(1)
                f_i.release(1)

        workers = [Worker(core, [fi[c].cons(), fo[c].prod(), k_prep, Buffer(rows_ty, name=f"qq_r{c}")],
                          tile=Tile(c, 2), stack_size=self.STACK) for c in range(COLS)]
        p_cs = ScratchpadParameter(QA_CS, np.int32)
        n_cs, n_qp, cv = self.cs_positions * 128, T // 4 * QP_BYTES // 2, hd // COLS

        def seq(IQ, CS, W, QP, ih, oh):
            sync_parameters()
            tg = TaskGroup()
            for c in range(COLS):
                for r0 in range(0, n, MAX_BD_ITER):  # (tasks of at most MAX_BD_ITER objects)
                    R, t0 = min(MAX_BD_ITER, n - r0), T // COLS * c + 4 * r0
                    chained_fill(ih[c], IQ, [TensorAccessPattern((T * N,), t0 * N + self.iq_off, [R, 4, COLS, cv],
                                                                 [4 * N, N, self.pitch, 1]),
                                             ChainPart(W, TensorAccessPattern((2 * d,), 0, [R, 1, 1, 2 * d], [0, 0, 0, 1])),
                                             ChainPart(CS, TensorAccessPattern((n_cs,), t0 * 128, [R, 1, 4, 128],
                                                                               [4 * 128, 0, 128, 1]),
                                                       offset_parameter=p_cs)], tg)
                    oh[c].drain(QP, TensorAccessPattern((n_qp,), t0 // 4 * QP_BYTES // 2, [1, 1, R, QP_BYTES // 2],
                                                        [0, 0, QP_BYTES // 2, 1]), group=tg, wait=True)
            tg.finish()

        hs = [[f.prod(tile=Tile(c, 0)) for c, f in enumerate(fi)], [f.cons(tile=Tile(c, 0)) for c, f in enumerate(fo)]]
        types = [np.ndarray[(s.shape[0],), bf] for s in self.get_arg_spec()]
        return Program(NPU2(), Runtime(seq, [*types, *hs]), workers=workers).resolve_program()


class QsaScoreOperator(ArtcOperator):
    """Every query of a chunk of T tokens against every block of the layer's KEYS records up to the chunk's end: the
    blocks' 16-bit keys (K16: [token][``nb``] int16; the decode's ``qrec``: relu per head, the heads summed, the fp32
    score's top bits). Passes of 1024 tokens (the last one's columns up to T); core (c, r) takes 32 consecutive tokens of a pass (their
    Q panels, QP, from the column's memtile object) and the records, ``R`` an object broadcast to the column's cores, from
    record 0 on, QS_N objects (``params``); its keys of 4 records [32 tokens][32] joined into the column's [128][32],
    drained into K16's rows. ``records``: KEYS' records (the layer's)."""

    STACK = 1024
    R = 4  # records an object
    p = kernel_prefix("qs")

    def __init__(self, *, T: int, nb: int, records: int, dim: int = 128):
        self.cols = min(COLS, T // 128)
        self.tp = COLS * 128  # (a pass's tokens; the last pass's columns up to T)
        assert T % 128 == 0 and dim == 128 and nb % 256 == 0, (T, nb)
        self.T, self.nb, self.records, self.dim = T, nb, records, dim
        super().__init__()

    @property
    def rec_bytes(self) -> int:
        return 9 * self.dim

    def get_arg_spec(self) -> list[ArgSpec]:
        T = self.T
        return [ArgSpec("in", (T // 4 * QP_BYTES // 2,), bfloat16), ArgSpec("in", (self.records * self.rec_bytes // 2,),
                                                                          bfloat16),
                ArgSpec("out", (T * self.nb,), bfloat16)]

    def params(self, p0: int) -> dict[str, int]:
        """The parameters of a chunk at position p0: its records' objects (the last one's records past the chunk too:
        their blocks' keys past every query's complete ones, which the selection drops)."""
        n = -(-(p0 + self.T) // (32 * self.R))
        assert 8 * self.R * n <= self.nb and self.R * n <= self.records, (p0, n)
        return {QS_N: n}

    def get_kernel_src(self) -> str:
        from ..decode.qsa import KEY_BASE, KEY_CLAMP
        return _SEL.render(p=self.p, kind="score", D=self.dim, R=self.R, Q=32, N=8 * self.R, KEY_BASE=KEY_BASE,
                           KEY_CLAMP=KEY_CLAMP)

    def get_mlir_artifact(self) -> Module:
        T, p, R = self.T, self.p, self.R
        bf, i16 = np.dtype[bfloat16], np.dtype[np.int16]
        q_ty = np.ndarray[(8 * QP_BYTES // 2,), bf]  # (a core's 32 tokens' panels)
        q4_ty = np.ndarray[(32 * QP_BYTES // 2,), bf]  # (the column's 128)
        k_ty = np.ndarray[(R * self.rec_bytes // 2,), bf]
        o_ty = np.ndarray[(32 * 8 * R,), i16]
        o4_ty = np.ndarray[(4 * 32 * 8 * R,), i16]
        k_score = Kernel(f"{p}_score", "kernel.o", [k_ty, q_ty, o_ty])
        cols, n_pass = self.cols, -(-T // self.tp)
        q3 = [ObjectFifo(q4_ty, name=f"qs_q{c}", depth=1) for c in range(cols)]
        q1 = [q3[c].cons().split([8 * QP_BYTES // 2 * r for r in range(4)], tile=Tile(c, 1), depths=[1] * 4,
                                 obj_types=[q_ty] * 4, names=[f"qs_qr{c}_{r}" for r in range(4)]) for c in range(cols)]
        fk = [ObjectFifo(k_ty, name=f"qs_k{c}", depth=2) for c in range(cols)]
        o3 = [ObjectFifo(o4_ty, name=f"qs_o{c}", depth=2) for c in range(cols)]
        o1 = [o3[c].prod().join([32 * 8 * R * r for r in range(4)], tile=Tile(c, 1), depths=[2] * 4,
                                obj_types=[o_ty] * 4, names=[f"qs_or{c}_{r}" for r in range(4)]) for c in range(cols)]
        p_n = ScratchpadParameter(QS_N, np.int32)

        def core(f_q, f_k, f_o, ks, n_p, passes):
            for _ in range_(passes):
                q = f_q.acquire(1)
                for _ in range32(n_p.read()):
                    k, o = f_k.acquire(1), f_o.acquire(1)
                    ks(k, q, o)
                    f_o.release(1)
                    f_k.release(1)
                f_q.release(1)

        workers = [Worker(core, [q1[c][r].cons(), fk[c].cons(), o1[c][r].prod(), k_score, p_n,
                                 -(-(T - 128 * c) // self.tp)], tile=Tile(c, 2 + r), stack_size=self.STACK)
                   for c in range(cols) for r in range(4)]
        n_qp, n_k, n_o, nb = T // 4 * QP_BYTES // 2, self.records * self.rec_bytes // 2, T * self.nb, self.nb
        ko = R * self.rec_bytes // 2  # (bf16 of an object of records)

        def seq(QP, KEYS, K16, qh, kh, oh):
            sync_parameters()
            tg = TaskGroup()
            for b in range(n_pass):
                for c in range(cols):  # (the column's 128 tokens of the pass: 1024 b + 128 c ..)
                    t0 = self.tp * b + 128 * c
                    if t0 >= T:
                        continue
                    qh[c].fill(QP, TensorAccessPattern((n_qp,), t0 // 4 * QP_BYTES // 2, [1, 1, 1, 32 * QP_BYTES // 2],
                                                       [0, 0, 0, 1]), group=tg)
                    chained_fill(kh[c], KEYS, [ChainPart(KEYS, TensorAccessPattern((n_k,), 0, [1, 2, 1, ko], [0, ko, 0, 1]),
                                                         length_parameter=p_n, length_unit=ko)], tg)
                    chained_fill(oh[c], K16, [ChainPart(K16, TensorAccessPattern((n_o,), t0 * nb, [1, 2, 128, 8 * R],
                                                                                 [0, 8 * R, nb, 1]),
                                                        length_parameter=p_n, length_unit=128 * 8 * R)], tg, wait=True)
            tg.finish()

        hs = [[f.prod(tile=Tile(c, 0)) for c, f in enumerate(q3)], [f.prod(tile=Tile(c, 0)) for c, f in enumerate(fk)],
              [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]]
        types = [np.ndarray[(s.shape[0],), np.dtype[s.dtype]] for s in self.get_arg_spec()]
        return Program(NPU2(), Runtime(seq, [*types, *hs]), workers=workers).resolve_program()


class QsaSelectOperator(ArtcOperator):
    """Per query of a chunk of T tokens at p0 (QL_P0) the blocks it attends (``decode.qsa``'s ``hsel``): the ``top`` of
    its complete blocks ((p0 + t + 1) / 4) by their keys (K16's row of ``nb``; ties: the first ones; all of them when
    there are at most ``top``) and every block from them on, a bit each: BM, [window ``windows``][token ``QSA_PITCH``]
    [``WINDOW`` bytes] (a byte a cache group, its window's part of the query's row: the masked attention's objects; a
    window's first T tokens the chunk's). Core (c, r)
    takes token 4 s + r of the column's T / 8 at step s (the column's 4 rows a memtile object, split). A row longer than
    a core holds (``LONG`` keys: past 64K positions) streams in the long form: ``PASSES`` times in windows of ``KW``
    keys (QL_NW of them, the chunk's complete blocks), 4 bits of the threshold a pass, then the bits (``lselect``: the
    decode's ``qstep``), the token's bits a row in L1."""

    STACK = 1024
    LONG = 16384  # keys of a row in a core's L1 (32 KB)
    KW, PASSES = 1024, 5  # (the long form) keys of a window (a BD's first dimension: at most 1023 words), passes
    p = kernel_prefix("ql")

    def __init__(self, *, T: int, windows: int, top: int):
        self.nb = 8 * WINDOW * windows
        self.long = self.nb > self.LONG
        assert T % 32 == 0 and T <= QSA_PITCH and self.nb % self.KW == 0, T
        self.T, self.windows, self.top = T, windows, top
        super().__init__()

    def get_arg_spec(self) -> list[ArgSpec]:
        return [ArgSpec("in", (self.T * self.nb,), bfloat16),
                ArgSpec("out", (self.windows * QSA_PITCH * WINDOW // 2,), bfloat16)]

    def params(self, p0: int) -> dict[str, int]:
        assert p0 + self.T <= 4 * self.nb, (p0, self.T)
        return {QL_P0: p0} | ({QL_NW: -(-(p0 + self.T) // 4 // self.KW)} if self.long else {})

    def get_kernel_src(self) -> str:
        return _SEL.render(p=self.p, kind="select", NB=self.nb, TOP=self.top, LONG=self.long, KW=self.KW)

    def get_mlir_artifact(self) -> Module:
        T, p, nb, k, long, kw = self.T, self.p, self.nb, self.windows, self.long, self.KW
        i16 = np.dtype[np.int16]
        rn = kw if long else nb  # (keys of a core's object: a window, or the row)
        r_ty, r4_ty = np.ndarray[(rn,), i16], np.ndarray[(4 * rn,), i16]
        o_ty, o4_ty = np.ndarray[(k * WINDOW // 4,), np.dtype[np.uint32]], np.ndarray[(4 * k * WINDOW // 4,),
                                                                                       np.dtype[np.uint32]]
        st_ty = np.ndarray[(32,), np.dtype[np.int32]]
        k_sel = Kernel(f"{p}_lselect", "kernel.o", [r_ty, o_ty, st_ty, np.int32, np.int32]) if long else \
            Kernel(f"{p}_select", "kernel.o", [r_ty, o_ty, np.int32])
        tc = T // COLS  # (a column's tokens)
        n = tc // 4  # (its steps)
        r3 = [ObjectFifo(r4_ty, name=f"ql_k{c}", depth=2) for c in range(COLS)]
        r1 = [r3[c].cons().split([rn * r for r in range(4)], tile=Tile(c, 1),
                                 depths=[2 if long else 1] * 4, obj_types=[r_ty] * 4,
                                 names=[f"ql_kr{c}_{r}" for r in range(4)]) for c in range(COLS)]
        o3 = [ObjectFifo(o4_ty, name=f"ql_o{c}", depth=2) for c in range(COLS)]
        o1 = [o3[c].prod().join([k * WINDOW // 4 * r for r in range(4)], tile=Tile(c, 1), depths=[1 if long else 2] * 4,
                                obj_types=[o_ty] * 4, names=[f"ql_or{c}_{r}" for r in range(4)]) for c in range(COLS)]
        p_p0 = ScratchpadParameter(QL_P0, np.int32)
        p_nw = ScratchpadParameter(QL_NW, np.int32) if long else None

        def core(f_k, f_o, ks, p0, t0):
            base = plus_i32(p0.read(), t0)
            for s in range32(n):
                x, o = f_k.acquire(1), f_o.acquire(1)
                ks(x, o, arith.addi(base, times_i32(s, 4)))
                f_o.release(1)
                f_k.release(1)

        def core_long(f_k, f_o, ks, p0, t0, st, nw):
            base = plus_i32(p0.read(), t0)
            for s in range32(n):
                o, n_w = f_o.acquire(1), nw.read()
                for _ in range32(times_i32(n_w, self.PASSES), unroll=False):  # (the row's windows, every pass)
                    x = f_k.acquire(1)
                    ks(x, o, st, arith.addi(base, times_i32(s, 4)), n_w)
                    f_k.release(1)
                f_o.release(1)

        workers = [Worker(core_long, [r1[c][r].cons(), o1[c][r].prod(), k_sel, p_p0, tc * c + r,
                                      Buffer(st_ty, name=f"ql_st{c}_{r}", initial_value=np.zeros(32, np.int32)), p_nw],
                          tile=Tile(c, 2 + r), stack_size=self.STACK) if long else
                   Worker(core, [r1[c][r].cons(), o1[c][r].prod(), k_sel, p_p0, tc * c + r], tile=Tile(c, 2 + r),
                          stack_size=self.STACK) for c in range(COLS) for r in range(4)]
        n_k, n_o, wb = T * nb, k * QSA_PITCH * WINDOW // 2, WINDOW // 2  # (bf16 of a window's row)

        def seq(K16, BM, kh, oh):
            sync_parameters()
            tg = TaskGroup()
            for c in range(COLS):
                for s0 in range(0, n, MAX_BD_ITER):  # (tasks of at most MAX_BD_ITER steps)
                    S, t0 = min(MAX_BD_ITER, n - s0), tc * c + 4 * s0
                    if long:  # (a step's 4 rows in windows, [window][row 4][KW] up to QL_NW windows, PASSES times)
                        row = ChainPart(K16, TensorAccessPattern((n_k,), t0 * nb, [S, nb // kw, 4, kw],
                                                                 [4 * nb, kw, nb, 1]),
                                        length_parameter=p_nw, length_unit=4 * kw)
                        chained_fill(kh[c], K16, [row] * self.PASSES, tg)
                    else:
                        kh[c].fill(K16, TensorAccessPattern((n_k,), t0 * nb, [1, 1, S, 4 * nb], [0, 0, 4 * nb, 1]),
                                   group=tg)
                    # (a step's 4 tokens' rows [token][window][WINDOW] into BM's [window][token][WINDOW])
                    oh[c].drain(BM, TensorAccessPattern((n_o,), t0 * wb, [S, 4, k, wb],
                                                        [4 * wb, wb, QSA_PITCH * wb, 1]),
                                group=tg, wait=True)
            tg.finish()

        hs = [[f.prod(tile=Tile(c, 0)) for c, f in enumerate(r3)], [f.cons(tile=Tile(c, 0)) for c, f in enumerate(o3)]]
        types = [np.ndarray[(s.shape[0],), np.dtype[s.dtype]] for s in self.get_arg_spec()]
        return Program(NPU2(), Runtime(seq, [*types, *hs]), workers=workers).resolve_program()

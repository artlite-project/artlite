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
``records``, into an argument of the call's records."""

import numpy as np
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
from ..operators.design import COLS, MAX_BD_ITER
from ..operators.kernel_source import kernel_prefix
from .attn256 import QA_CS

QA_REC = "qa_rec"  # bf16 offset of the chunk's first record in a layer's KEYS (the record's bf16 values x p0 / 32)
_SRC = templating.load("artlite/prefill/qsa.cc.jinja")
RING = 4  # positions a block
KEYS = 8  # blocks a record


class QsaPoolOperator(ArtcOperator):
    """The pooled keys and raw keys of a chunk of T tokens (module docstring) from G ([T][N] bf16: ``ik_off`` the
    column's first raw-key row in its ``pitch``), the table of ``cs_positions`` rows (``AttnPrepOperator``'s CS: QA_CS);
    ``records``: the REC argument a layer's KEYS of that many records (QA_REC), else the call's records."""

    STACK = 1024
    p = kernel_prefix("qp")

    def __init__(self, *, T: int, pitch: int, ik_off: int, cs_positions: int, records: int = 0, dim: int = 128,
                 eps: float = 1e-6):
        n = T // (RING * KEYS)  # (the chunk's records)
        self.cols = min(COLS, n)
        self.R = n // self.cols  # (records a column)
        assert n * RING * KEYS == T and self.R * self.cols == n and self.R <= MAX_BD_ITER and dim == 128, (T, dim)
        assert not records or records >= n, (records, n)
        self.T, self.pitch, self.ik_off, self.cs_positions, self.dim, self.eps = T, pitch, ik_off, cs_positions, dim, eps
        self.records = records
        super().__init__()

    @property
    def rec_bytes(self) -> int:
        """A record's bytes (8 keys' dim / 8 blocks of 9 bytes)."""
        return 9 * self.dim

    def get_arg_spec(self) -> list[ArgSpec]:
        T, d = self.T, self.dim
        return [ArgSpec("in", (T * COLS * self.pitch,), bfloat16), ArgSpec("in", (self.cs_positions * 128,), bfloat16),
                ArgSpec("in", (2 * d,), bfloat16),
                ArgSpec("out", ((self.records or self.cols * self.R) * self.rec_bytes // 2,), bfloat16),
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
        n_rec = (self.records or self.cols * R) * rb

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

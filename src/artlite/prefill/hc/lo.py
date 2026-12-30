"""``HcLoOperator``: a prefill mixer's middle step between its down and up GEMMs (``prefill.hc.gemm``):

    lo = sum_c C_c[:r] / hc,  L = bfp16(silu(lo)),  W = 2 sigmoid(sum_c C_c[r:r + hc] / hc)

C_c: the down's partial sums of column c (bf16, at c ``pitch`` of each token's row; r the rank, then the hc inject rows
of a mixer with scatter weights). L: the up's A (bfp16 panels of 8 tokens x 8 of the r channels; silu through
kmath's SiLU table, of lo rounded to bf16, in fp32); W: the combine's
scatter weights (``HcNormOperator``'s: [token][stream][hi, lo] bf16, hi + lo = W to ~2^-16). The sums run in fp32 in
column order.

Core (c, 2 + h) (h = 0, 1) takes column c's token groups c + 8 m of m = h mod 2: per token an object of its 8 columns'
partials (``P`` of each: the r + hc rows and their padding, in whole 64-byte lines) from the shim, per group an object
[L panels | W] back to the shim.
"""

import numpy as np
from ml_dtypes import bfloat16

from ...array.model import Module
from ...iron import (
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
)
from ...iron.controlflow import range_
from ...iron.device import Tile
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS
from ...operators.kernel_source import kernel_prefix
from ...operators.kmath import SILU

_SRC = templating.load("artlite/prefill/hc/lo.cc.jinja")


class HcLoOperator(ArtcOperator):
    """The middle step of T tokens (module docstring) from the down's C rows of COLS ``pitch``; ``inject``: a mixer
    with scatter weights (W out). ``t_param``: the scratchpad parameter holding T (``prefill.chunks``), which the
    cores' group loops read: one device for every T of two cores a column (from 128 tokens: ``item_params``)."""

    STACK = 2048
    p = kernel_prefix("hl")

    def __init__(self, *, T: int, pitch: int, rank: int = 256, hc: int = 4, inject: bool = True, t_param: str = ""):
        self.P = -(-(rank + (hc if inject else 0)) // 32) * 32  # (a column's partials read: whole 64-byte lines)
        assert T % (8 * COLS) == 0 and rank % 32 == 0 and hc == 4 and pitch >= self.P, (T, rank, pitch)
        assert not t_param or T >= 2 * 8 * COLS, "t_param: two cores a column"
        self.T, self.pitch, self.R, self.hc, self.inject, self.t_param = T, pitch, rank, hc, inject, t_param
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    @property
    def l_elems(self) -> int:
        """bf16 elements of L (T tokens' panel rows)."""
        return self.T * self.R * 9 // 16

    def get_arg_spec(self) -> list[ArgSpec]:
        T = self.T
        specs = [ArgSpec("in", (T * COLS * self.pitch,), bfloat16), ArgSpec("out", (self.l_elems,), bfloat16)]
        return specs + ([ArgSpec("out", (T * self.hc * 2,), bfloat16)] if self.inject else [])

    def get_kernel_src(self) -> str:
        return _SRC.render(p=self.p, R=self.R, P=self.P, hc=self.hc, COLS=COLS, inject=self.inject)

    def get_design(self) -> Module:
        T, R, P, hc, p, inject = self.T, self.R, self.P, self.hc, self.p, self.inject
        n_g = T // (8 * COLS)  # (token groups per column)
        bf = bfloat16
        lg = R // 8 * 36  # (a group's L panels)
        wg = 8 * hc * 2 if inject else 0  # (a group's W)
        in_ty = array((COLS * P,), bf)
        out_ty = array((lg + wg,), bf)
        st_ty = array((32,), np.float32)
        lb_ty = array((8 * R,), bf)
        y_ty = array((8 * R,), np.float32)
        tab = SILU.table_words()
        tab_ty = array((tab.size,), np.uint32)
        k_t = Kernel(f"{p}_t", [in_ty, lb_ty, st_ty, np.int32])
        k_f = Kernel(f"{p}_f", [lb_ty, st_ty, out_ty, lb_ty, y_ty, tab_ty, tab_ty])
        cores = [(c, h, (n_g - h + 1) // 2) for c in range(COLS) for h in range(2) if n_g > h]
        fi = {(c, h): ObjectFifo(in_ty, name=f"hl_i{c}_{h}", depth=2) for c, h, _ in cores}
        fo = {(c, h): ObjectFifo(out_ty, name=f"hl_o{c}_{h}", depth=2) for c, h, _ in cores}

        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None

        def core(f_i: ObjectFifoHandle, f_o: ObjectFifoHandle, kt: Kernel, kf: Kernel, lb: Buffer, st: Buffer,
                 ts: Buffer, y: Buffer, ta: Buffer, tb: Buffer, n_k: int, h: int,
                 t_p: ScratchpadParameter | None) -> None:  # (core h's groups: h, h + 2, ..)
            for _ in range_(n_k) if t_p is None else range_((t_p.read() + 8 * COLS * (1 - h)) // (2 * 8 * COLS)):
                for t in range(8):
                    x = f_i.acquire(1)
                    kt(x, lb, st, t)
                    f_i.release(1)
                o = f_o.acquire(1)
                kf(lb, st, o, ts, y, ta, tb)
                f_o.release(1)

        def bufs(c: int, h: int) -> list[Buffer]:
            return [Buffer(lb_ty, name=f"hl_lb{c}_{h}"), Buffer(st_ty, name=f"hl_st{c}_{h}"),
                    Buffer(lb_ty, name=f"hl_ts{c}_{h}"), Buffer(y_ty, name=f"hl_y{c}_{h}"),
                    Buffer(tab_ty, name=f"hl_ta{c}_{h}", initial_value=tab),
                    Buffer(tab_ty, name=f"hl_tb{c}_{h}", initial_value=tab)]

        workers = [Worker(core, [fi[c, h].cons(), fo[c, h].prod(), k_t, k_f, *bufs(c, h), n_k, h, p_t],
                          tile=Tile(c, 2 + h), stack_size=self.STACK) for c, h, n_k in cores]
        row = COLS * self.pitch  # (a token's C row)

        def seq(*a: RuntimeData | list[ObjectFifoHandle]) -> None:
            if inject:
                cd, lb, wb, ih, oh = a
            else:
                cd, lb, ih, oh = a
            assert isinstance(ih, list) and isinstance(oh, list)
            tg = TaskGroup()
            for i, (c, h, n_k) in enumerate(cores):
                g0 = c + COLS * h  # (the core's first group)
                ih[i].fill(cd, TensorAccessPattern((T * row,), 8 * g0 * row, [n_k, 8, COLS, P],
                                                   [2 * COLS * 8 * row, row, self.pitch, 1]), group=tg)
                ltap = TensorAccessPattern((self.l_elems,), g0 * lg, [n_k, 1, 1, lg], [2 * COLS * lg, 0, 0, 1])
                parts = [ltap]
                if inject:
                    parts.append(ChainPart(wb, TensorAccessPattern((T * hc * 2,), g0 * wg, [n_k, 1, 1, wg],
                                                                   [2 * COLS * wg, 0, 0, 1])))
                chained_fill(oh[i], lb, parts, tg, wait=True)
            tg.finish()

        i_h = [fi[c, h].prod(tile=Tile(c, 0)) for c, h, _ in cores]
        o_h = [fo[c, h].cons(tile=Tile(c, 0)) for c, h, _ in cores]
        types = [array((s.shape[0],), bf) for s in self.get_arg_spec()]
        rt = Runtime(seq, [*types, i_h, o_h])
        return Program(rt, workers=workers).resolve_program()

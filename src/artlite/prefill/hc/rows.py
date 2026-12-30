"""``HcRowsOperator``: Qwen4's residual of ``hc`` streams (bf16 [token group of 8][stream][token][H], ``prefill.hc.norm``)
as rows [token][stream][H]. An MTP drafter's row q takes the residual of position q - 1: in rows, a one-row shift is
the caller's slice (``qwen35.prefill_hc.HcDraftPrefill``: the rows one later, the carry before them).

Column c takes the token groups c, c + 8, ..: per group the shim sends its block (8 hc rows of H) to the memtile, which
walks it to core (c, 2) token-major, a row (H) per object; the core copies each to its output object, which the shim
writes to the group's rows."""

import numpy as np
from ml_dtypes import bfloat16

from ...array.model import Module
from ...iron import (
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
from ...iron.controlflow import forever_
from ...iron.device import Tile
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.design import COLS, steps, stream_walk
from ...operators.kernel_source import kernel_prefix

_SRC = templating.load("artlite/prefill/hc/rows.cc.jinja")


class HcRowsOperator(ArtcOperator):
    """The residual of T tokens as rows (module docstring). ``t_param``: the scratchpad parameter holding T
    (``prefill.chunks``), which the cores' loop reads: one device for every T (``item_params``)."""

    STACK = 512
    p = kernel_prefix("hr")

    def __init__(self, *, T: int, H: int = 2048, hc: int = 4, t_param: str = ""):
        assert T % (8 * COLS) == 0 and H % 1024 == 0 and hc == 4, (T, H, hc)
        self.T, self.H, self.hc, self.t_param = T, H, hc, t_param
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    def get_arg_spec(self) -> list[ArgSpec]:
        n = self.T * self.hc * self.H
        return [ArgSpec("in", (n,), bfloat16), ArgSpec("out", (n,), bfloat16)]

    def get_kernel_src(self) -> str:
        return _SRC.render(p=self.p, H=self.H)

    def get_design(self) -> Module:
        T, H, hc, p = self.T, self.H, self.hc, self.p
        n, blk = T * hc * H, 8 * hc * H
        n_g = T // (8 * COLS)  # token groups per column
        bf = bfloat16
        row_ty = array((H,), bf)
        k_copy = Kernel(f"{p}_copy", [row_ty, row_ty])
        walk = stream_walk(blk, [(8, H), (hc, 8 * H), (H // 512, 512), (512, 1)])  # ([token][stream][H])
        xm = [ObjectFifo(array((blk,), bf), name=f"hr_x{c}", depth=2) for c in range(COLS)]
        x1 = [xm[c].cons().forward(tile=Tile(c, 1), obj_type=row_ty, depth=2, name=f"hr_x1{c}", to_stream=walk)
              for c in range(COLS)]
        om = [ObjectFifo(row_ty, name=f"hr_o{c}", depth=2) for c in range(COLS)]

        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None

        def core(x_f: ObjectFifoHandle, o_f: ObjectFifoHandle, kc: Kernel, t_p: ScratchpadParameter | None) -> None:
            for _ in forever_():
                for _ in steps(n_g * 8 * hc, t_p, 8 * COLS // (8 * hc)):
                    x, o = x_f.acquire(1), o_f.acquire(1)
                    kc(x, o)
                    x_f.release(1)
                    o_f.release(1)

        workers = [Worker(core, [x1[c].cons(), om[c].prod(), k_copy, p_t], tile=Tile(c, 2), stack_size=self.STACK,
                          while_true=False) for c in range(COLS)]

        def seq(x: RuntimeData, y: RuntimeData, xh: list[ObjectFifoHandle], oh: list[ObjectFifoHandle]) -> None:
            tg = TaskGroup()
            for c in range(COLS):  # (a group's block in, its rows out: 8 hc H contiguous each)
                tap = TensorAccessPattern((n,), c * blk, [1, n_g, blk // 1024, 1024], [0, COLS * blk, 1024, 1])
                xh[c].fill(x, tap, group=tg)
                oh[c].drain(y, tap, group=tg, wait=True)
            tg.finish()

        x_h = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(xm)]
        o_h = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(om)]
        vt = array((n,), bf)
        return Program(Runtime(seq, [vt, vt, x_h, o_h]), workers=workers).resolve_program()

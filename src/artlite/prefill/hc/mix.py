"""``HcMixOperator``: a prefill mixer's last step, the block's input

    mixed = sum_s xn_s sigmoid(g_s) / hc

from the normed streams xn (``HcNormOperator``'s panels, the down's A: a token group's row [column][stream][the
column's H / 8 channels]) and the up's gates g (bf16, column c's at c ``g_pitch`` of each token's row: [stream][a block
of ``g_blk``, its H / 8 valid first]), as the block's consumers read it: bfp16 panels of the H channels (``panels`` 1:
an attention or GDN block's input projections), [hi | lo] panels (2: an MoE block's router and shared expert,
``PrefillNormOperator(lo=True)``'s layout), and / or bf16 rows (``rows``: the MoE gather's, plain). sigmoid(g) is
kmath's SIGMOID table (bf16); the terms' sum runs in fp32 in stream order.

Column c takes its channels (H / 8 of each stream: xn's [column c] part, the gates' column c) of every token group,
its cores (c, 2 + h) (h = 0, 1) the groups 2 m + h: the memtile splits objects of two groups' xn and gates to them
(per stream an L1 object of each), and joins their outputs, a group's [panels | rows] each, for the shim.
"""

import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, stream_walk
from ...operators.kernel_source import kernel_prefix
from ...operators.kmath import SIGMOID

_SRC = templating.load("artlite/prefill/hc/mix.cc.jinja")


class HcMixOperator(ArtcOperator):
    """The block input of T tokens (module docstring)."""

    STACK = 1536
    p = kernel_prefix("hm")

    def __init__(self, *, T: int, g_pitch: int, g_blk: int, H: int = 2048, hc: int = 4, panels: int = 1,
                 rows: bool = False):
        self.R = H // COLS  # (a column's channels)
        assert T % (8 * COLS) == 0 and hc == 4 and panels in (0, 1, 2) and (panels or rows), (T, panels, rows)
        assert g_blk >= self.R and g_pitch >= hc * g_blk, (g_pitch, g_blk)
        self.T, self.H, self.hc, self.g_pitch, self.g_blk, self.panels, self.rows = T, H, hc, g_pitch, g_blk, panels, rows
        super().__init__()

    @property
    def xn_elems(self) -> int:
        """bf16 elements of xn (T tokens' panel rows of the hc streams)."""
        return self.T * self.hc * self.H * 9 // 16

    @property
    def px_elems(self) -> int:
        """bf16 elements of the panels out (T tokens' rows of ``panels`` x H columns)."""
        return self.panels * self.T * self.H * 9 // 16

    def get_arg_spec(self) -> list[ArgSpec]:
        T = self.T
        specs = [ArgSpec("in", (self.xn_elems,), bfloat16), ArgSpec("in", (T * COLS * self.g_pitch,), bfloat16)]
        if self.panels:
            specs.append(ArgSpec("out", (self.px_elems,), bfloat16))
        if self.rows:
            specs.append(ArgSpec("out", (T * self.H,), bfloat16))
        return specs

    def get_kernel_src(self) -> str:
        return _SRC.render(p=self.p, R=self.R, GB=self.g_blk, hc=self.hc, panels=self.panels, rows=self.rows)

    def get_mlir_artifact(self) -> Module:
        T, R, hc, H, p, panels, rows, gb = self.T, self.R, self.hc, self.H, self.p, self.panels, self.rows, self.g_blk
        n_g = T // 8  # (token groups: every column's)
        bf = np.dtype[bfloat16]
        pg = R // 8 * 36  # (a column's panels of a group: one stream's, or one output's)
        xg, gg = hc * pg, 8 * hc * gb  # (a group's xn and gates of the column)
        og = panels * pg + (8 * R if rows else 0)  # (a group's outputs)
        x1_ty, g1_ty = np.ndarray[(pg,), bf], np.ndarray[(8 * gb,), bf]
        out_ty = np.ndarray[(og,), bf]
        acc_ty = np.ndarray[(8 * R,), np.dtype[np.float32]]
        tab = SIGMOID.table_words()
        tab_ty = np.ndarray[(tab.size,), np.dtype[np.uint32]]
        k_s0 = Kernel(f"{p}_s0", "kernel.o", [x1_ty, g1_ty, acc_ty, g1_ty, tab_ty, tab_ty])
        k_s = Kernel(f"{p}_s", "kernel.o", [x1_ty, g1_ty, acc_ty, g1_ty, tab_ty, tab_ty])
        k_o = Kernel(f"{p}_o", "kernel.o", [acc_ty, out_ty])
        gwalk = stream_walk(gg, [(hc, gb), (8, hc * gb), (gb, 1)])  # (a group's gates as per-stream objects)
        xm = [ObjectFifo(np.ndarray[(2 * xg,), bf], name=f"hm_x{c}", depth=2) for c in range(COLS)]
        gm = [ObjectFifo(np.ndarray[(2 * gg,), bf], name=f"hm_g{c}", depth=2) for c in range(COLS)]
        om = [ObjectFifo(np.ndarray[(2 * og,), bf], name=f"hm_o{c}", depth=2) for c in range(COLS)]
        x1 = [xm[c].cons().split([h * xg for h in range(2)], tile=Tile(c, 1), depths=[2] * 2, obj_types=[x1_ty] * 2,
                                 names=[f"hm_x{c}_{h}" for h in range(2)]) for c in range(COLS)]
        g1 = [gm[c].cons().split([h * gg for h in range(2)], tile=Tile(c, 1), depths=[2] * 2, obj_types=[g1_ty] * 2,
                                 names=[f"hm_g{c}_{h}" for h in range(2)], to_stream=[gwalk] * 2) for c in range(COLS)]
        o1 = [om[c].prod().join([h * og for h in range(2)], tile=Tile(c, 1), depths=[2] * 2, obj_types=[out_ty] * 2,
                                names=[f"hm_o{c}_{h}" for h in range(2)]) for c in range(COLS)]

        def core(f_x, f_g, f_o, ks0, ks, ko, acc, sg, ta, tb):
            for _ in range_(n_g // 2):
                for s in range(hc):
                    x = f_x.acquire(1)
                    g = f_g.acquire(1)
                    (ks0 if s == 0 else ks)(x, g, acc, sg, ta, tb)
                    f_g.release(1)
                    f_x.release(1)
                o = f_o.acquire(1)
                ko(acc, o)
                f_o.release(1)

        workers = [Worker(core, [x1[c][h].cons(), g1[c][h].cons(), o1[c][h].prod(), k_s0, k_s, k_o,
                                 Buffer(acc_ty, name=f"hm_a{c}_{h}"), Buffer(g1_ty, name=f"hm_sg{c}_{h}"),
                                 Buffer(tab_ty, name=f"hm_ta{c}_{h}", initial_value=tab),
                                 Buffer(tab_ty, name=f"hm_tb{c}_{h}", initial_value=tab)],
                          tile=Tile(c, 2 + h), stack_size=self.STACK)
                   for c in range(COLS) for h in range(2)]
        xrow = COLS * xg  # (a group's xn row)
        grow = COLS * self.g_pitch  # (a token's gate row)
        prow = COLS * pg  # (a group's row of one output's panels)

        def seq(*a):
            xn, g, *outs, xh, gh, oh = a
            tg = TaskGroup()
            for c in range(COLS):
                xh[c].fill(xn, TensorAccessPattern((self.xn_elems,), c * xg, [1, n_g, hc, pg], [0, xrow, pg, 1]), group=tg)
                gh[c].fill(g, TensorAccessPattern((T * grow,), c * self.g_pitch, [1, 1, T, hc * gb], [0, 0, grow, 1]),
                           group=tg)
                drains = []
                if panels:  # (MoE: [hi | lo] rows of 2 H columns)
                    drains.append(ChainPart(outs[0], TensorAccessPattern((self.px_elems,), c * pg, [n_g, 1, panels, pg],
                                                                         [panels * prow, 0, prow, 1])))
                if rows:
                    drains.append(ChainPart(outs[-1], TensorAccessPattern((T * H,), c * R, [n_g, 1, 8, R],
                                                                          [8 * H, 0, H, 1])))
                chained_fill(oh[c], None, drains, tg, wait=True)
            tg.finish()

        xh = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(xm)]
        gh = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(gm)]
        oh = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(om)]
        types = [np.ndarray[(s.shape[0],), bf] for s in self.get_arg_spec()]
        rt = Runtime(seq, [*types, xh, gh, oh])
        return Program(NPU2(), rt, workers=workers).resolve_program()

"""``HcMixOperator``: a prefill mixer's last step, the block's input

    mixed = sum_s xn_s sigmoid(g_s) / hc

from the normed streams xn (``HcNormOperator``'s panels, the down's A: a token group's row [column][stream][the
column's H / 8 channels]) and the up's gates as bytes b = round(255 sigmoid(g)) (the up's ``c_u8``, its bricks of a
token group: [token group][column, 8 ``g_pitch`` bytes each][pass][token 8][``g_pass`` bytes]; a token's passes in turn
are its [stream][a block of ``g_blk`` bytes, its H / 8 valid first]), as the block's consumers read it: bfp16 panels of
the H channels (``panels`` 1: an attention or GDN block's input projections), [hi | lo] panels (2: an MoE block's router
and shared expert, ``PrefillNormOperator(lo=True)``'s layout), and / or bf16 rows (``rows``: the MoE gather's, plain).
sigmoid(g) / hc is b times 1 / (255 hc) as its bf16 hi + lo, rounded once to bf16; the terms' sum runs in fp32 in stream
order.

Column c takes its channels (H / 8 of each stream: xn's [column c] part, the gates' column c) of every token group,
its cores (c, 2 + h) (h = 0, 1) the groups 2 m + h: the memtile splits objects of two groups' xn and gates to them
(per stream an L1 object of each; the gates, which it writes token by token as a group's brick arrives, as their
valid blocks [8-channel block][token 8][8 bytes], one 64-byte load each), and joins their outputs, a group's [panels |
rows] each, for the shim.
"""

import numpy as np
from ml_dtypes import bfloat16

from ...array.model import Module
from ...gemm.geometry import U8_BRICK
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
from ...iron.device import Tile
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, steps, stream_walk
from ...operators.kernel_source import kernel_prefix

_SRC = templating.load("artlite/prefill/hc/mix.cc.jinja")


class HcMixOperator(ArtcOperator):
    """The block input of T tokens (module docstring). ``t_param``: the scratchpad parameter holding T
    (``prefill.chunks``), which the cores' group loop reads: one device for every T (``item_params``)."""

    STACK = 1536
    p = kernel_prefix("hm")

    def __init__(self, *, T: int, g_pitch: int, g_blk: int, g_pass: int, H: int = 2048, hc: int = 4, panels: int = 1,
                 rows: bool = False, t_param: str = ""):
        self.R = H // COLS  # (a column's channels)
        self.passes = -(-hc * g_blk // g_pass)  # (the up's)
        assert T % (8 * COLS) == 0 and hc == 4 and panels in (0, 1, 2) and (panels or rows), (T, panels, rows)
        assert g_blk >= self.R and g_pitch >= self.passes * g_pass and g_blk % 4 == 0 and g_pitch % 4 == 0 \
            and g_pass % 4 == 0, (g_pitch, g_blk, g_pass)
        self.T, self.H, self.hc, self.g_pitch, self.g_blk, self.g_pass = T, H, hc, g_pitch, g_blk, g_pass
        self.panels, self.rows, self.t_param = panels, rows, t_param
        super().__init__()

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    @property
    def xn_elems(self) -> int:
        """bf16 elements of xn (T tokens' panel rows of the hc streams)."""
        return self.T * self.hc * self.H * 9 // 16

    @property
    def px_elems(self) -> int:
        """bf16 elements of the panels out (T tokens' rows of ``panels`` x H columns)."""
        return self.panels * self.T * self.H * 9 // 16

    def gate_tap(self, c: int) -> TensorAccessPattern:
        """The shim's read of column c's gates (bf16 units, two bytes each): its bricks, a token group's each."""
        B, row = U8_BRICK, COLS * self.g_pitch // 2  # (a brick's tokens; a token's row of HG)
        run = B * self.g_pass // 2  # (a brick's of a pass)
        return TensorAccessPattern((self.T * row,), c * B * self.g_pitch // 2,
                                   [1, self.T // B, self.passes, run], [0, B * row, run, 1])

    def gate_walks(self) -> tuple[TensorAccessPattern, TensorAccessPattern]:
        """The memtile's walks of a token group's gates (bf16 units). In: its brick, [pass][token][the pass's bytes],
        written token by token, each token's passes in a row. Out: per stream the block's valid bytes as [8-channel
        block][token 8][8 bytes]."""
        assert U8_BRICK == 8  # (a brick: the group of tokens a core takes, which the memtile receives on its own)
        pw, gb = self.g_pass // 2, self.g_blk
        tok = self.passes * pw  # (a token's)
        return (stream_walk(8 * tok, [(self.passes, pw), (8, tok), (pw, 1)]),
                stream_walk(8 * tok, [(self.hc, gb // 2), (self.R // 8, 4), (8, tok), (4, 1)], [(0, 0)] * 4))

    def get_arg_spec(self) -> list[ArgSpec]:
        T = self.T
        specs = [ArgSpec("in", (self.xn_elems,), bfloat16), ArgSpec("in", (T * COLS * self.g_pitch // 2,), bfloat16)]
        if self.panels:
            specs.append(ArgSpec("out", (self.px_elems,), bfloat16))
        if self.rows:
            specs.append(ArgSpec("out", (T * self.H,), bfloat16))
        return specs

    def get_kernel_src(self) -> str:
        q = 1.0 / (255 * self.hc)  # (a byte's scale: its bf16 hi and lo)
        qh = float(bfloat16(q))
        return _SRC.render(p=self.p, R=self.R, hc=self.hc, panels=self.panels, rows=self.rows,
                           qh=repr(qh), ql=repr(float(bfloat16(q - qh))))

    def get_design(self) -> Module:
        T, R, hc, H, p, panels, rows = self.T, self.R, self.hc, self.H, self.p, self.panels, self.rows
        n_g = T // 8  # (token groups: every column's)
        bf = bfloat16
        pg = R // 8 * 36  # (a column's panels of a group: one stream's, or one output's)
        xg, gg = hc * pg, 4 * self.passes * self.g_pass  # (a group's xn and gates of the column, bf16 units)
        og = panels * pg + (8 * R if rows else 0)  # (a group's outputs)
        x1_ty, g1_ty = array((pg,), bf), array((4 * R,), bf)
        out_ty = array((og,), bf)
        acc_ty = array((8 * R,), np.float32)
        k_s0 = Kernel(f"{p}_s0", [x1_ty, g1_ty, acc_ty])
        k_s = Kernel(f"{p}_s", [x1_ty, g1_ty, acc_ty])
        k_o = Kernel(f"{p}_o", [acc_ty, out_ty])
        g_in, gwalk = self.gate_walks()
        xm = [ObjectFifo(array((2 * xg,), bf), name=f"hm_x{c}", depth=2) for c in range(COLS)]
        gm = [ObjectFifo(array((2 * gg,), bf), name=f"hm_g{c}", depth=2, from_stream_per_cons=g_in)
              for c in range(COLS)]
        om = [ObjectFifo(array((2 * og,), bf), name=f"hm_o{c}", depth=2) for c in range(COLS)]
        x1 = [xm[c].cons().split([h * xg for h in range(2)], tile=Tile(c, 1), depths=[2] * 2, obj_types=[x1_ty] * 2,
                                 names=[f"hm_x{c}_{h}" for h in range(2)]) for c in range(COLS)]
        g1 = [gm[c].cons().split([h * gg for h in range(2)], tile=Tile(c, 1), depths=[2] * 2, obj_types=[g1_ty] * 2,
                                 names=[f"hm_g{c}_{h}" for h in range(2)], to_stream=[gwalk] * 2) for c in range(COLS)]
        o1 = [om[c].prod().join([h * og for h in range(2)], tile=Tile(c, 1), depths=[2] * 2, obj_types=[out_ty] * 2,
                                names=[f"hm_o{c}_{h}" for h in range(2)]) for c in range(COLS)]

        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None

        def core(f_x: ObjectFifoHandle, f_g: ObjectFifoHandle, f_o: ObjectFifoHandle, ks0: Kernel, ks: Kernel,
                 ko: Kernel, acc: Buffer, t_p: ScratchpadParameter | None) -> None:
            for _ in steps(n_g // 2, t_p, 16):
                for s in range(hc):
                    x = f_x.acquire(1)
                    g = f_g.acquire(1)
                    (ks0 if s == 0 else ks)(x, g, acc)
                    f_g.release(1)
                    f_x.release(1)
                o = f_o.acquire(1)
                ko(acc, o)
                f_o.release(1)

        workers = [Worker(core, [x1[c][h].cons(), g1[c][h].cons(), o1[c][h].prod(), k_s0, k_s, k_o,
                                 Buffer(acc_ty, name=f"hm_a{c}_{h}"), p_t],
                          tile=Tile(c, 2 + h), stack_size=self.STACK)
                   for c in range(COLS) for h in range(2)]
        xrow = COLS * xg  # (a group's xn row)
        prow = COLS * pg  # (a group's row of one output's panels)

        def seq(*a: RuntimeData | list[ObjectFifoHandle]) -> None:
            xn, g, *outs, xh, gh, oh = a
            assert isinstance(xh, list) and isinstance(gh, list) and isinstance(oh, list)
            tg = TaskGroup()
            for c in range(COLS):
                xh[c].fill(xn, TensorAccessPattern((self.xn_elems,), c * xg, [1, n_g, hc, pg], [0, xrow, pg, 1]), group=tg)
                gh[c].fill(g, self.gate_tap(c), group=tg)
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
        types = [array((s.shape[0],), bf) for s in self.get_arg_spec()]
        rt = Runtime(seq, [*types, xh, gh, oh])
        return Program(rt, workers=workers).resolve_program()

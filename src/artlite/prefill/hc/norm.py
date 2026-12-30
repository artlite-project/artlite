"""``HcNormOperator``: a prefill mixer's combine and norms (``decode.hc``) of Qwen4's residual of ``hc`` streams of H
channels, bf16 [token group of 8][stream][token][H]:

    add:  x_s += w_s o (the block's output o: bf16, column c's H / 8 channels at c ``d_pitch`` of a row of 8 d_pitch;
          its scatter weights w: [token][stream][hi, lo] bf16, ``W_PAD`` elements of padding after the last token's),
          then xn_s = bf16(x_s gamma_s) / rms(x_s)
    init: x_s = e (the embeddings: [token][H]; the first mixer), then the same norms
    norm: the norms of x alone (x unchanged: the mixer after the Engram, ``prefill.hc.engram``)

(``x_pitch``, add: x read as a GEMM's C, rows in the residual's order [token group][stream][token] of ``COLS`` column
blocks at x_pitch (``prefill.gemm``'s output projections: a Qwen4 drafter's eh_proj per stream), x' written in the
residual's layout to x_out, another buffer.)

with xn as the down GEMM's A (``prefill.hc.gemm.down``): bfp16 panels of 8 tokens x 8 channels, a token group's row
[column c][stream s][the column's H / 8 channels] (the image's K permutation: ``Block.cat``). x_s + w_s o is
x + o w_hi + o w_lo in fp32, rounded once to bf16.

Core (c, 2 + h) (h = 0, 1) takes streams h and 2 + h of the token groups c, c + 8, ..: per group and stream (step j:
stream 2 j + h), pass A streams its x (and o) in chunks of 8 tokens x ``CH`` channels into the stream's x' object (8 x
H: the column's two cores' join is the step's two streams' block of x, which x' overwrites) and sums the squares; pass
B emits the chunks' panels (the two cores' join per chunk; the shim places them in the token group's row). Per step the
memtile splits the group's block of x's two streams to the cores (walked [chunk][token][CH]; init: e's group,
broadcast, sent once per step) and broadcasts O's group object [the group's W slice (one chunk object of W from the
group's row on) | 8 chunks] (sent once per step). The call's first O object is gamma ([stream][H] bf16: core h takes
streams h and 2 + h; ``G_PAD`` elements past it read).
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
from ...iron.controlflow import forever_, range_
from ...iron.device import Tile
from ...iron.taplib import TensorAccessPattern
from ...iron.types import array
from ...operators import templating
from ...operators.base import ArgSpec, ArtcOperator
from ...operators.chain import ChainPart, chained_fill
from ...operators.design import COLS, steps, stream_walk
from ...operators.kernel_source import kernel_prefix

CH = 256  # channels per chunk (a column's H / 8)
W_PAD = 8 * CH  # (W's padding elements: a group's W object reads one chunk object from its row)
G_PAD = 8 * CH * 9 - 4 * 2048  # (gamma's: its object is O's, 9 chunk objects)
_SRC = templating.load("artlite/prefill/hc/norm.cc.jinja")


class HcNormOperator(ArtcOperator):
    """The combine and norms of T tokens (module docstring); ``mode``: "add", "init" (the first mixer's: x from the
    embeddings), "norm". ``t_param``: the scratchpad parameter holding T (``prefill.chunks``), which the cores'
    group loop reads: one device for every T (``item_params``)."""

    STACK = 1024
    p = kernel_prefix("hn")

    def __init__(self, *, T: int, H: int = 2048, hc: int = 4, eps: float = 1e-6, d_pitch: int = 0, mode: str = "add",
                 x_pitch: int = 0, t_param: str = ""):
        assert T % (8 * COLS) == 0 and H == COLS * CH and hc == 4 and mode in ("add", "init", "norm"), (T, H, hc, mode)
        self.T, self.H, self.hc, self.eps, self.mode = T, H, hc, eps, mode
        self.init = mode == "init"
        self.d_pitch = d_pitch or H // COLS
        self.x_pitch = x_pitch
        self.t_param = t_param
        assert self.d_pitch >= H // COLS and not (mode != "add" and (d_pitch or x_pitch)) and x_pitch in (0, *range(
            H // COLS, 1024, 32)), (d_pitch, x_pitch)
        super().__init__()

    @property
    def xn_elems(self) -> int:
        """bf16 elements of xn (T tokens' panel rows)."""
        return self.T * self.hc * self.H * 9 // 16

    def get_arg_spec(self) -> list[ArgSpec]:
        T, H, hc = self.T, self.H, self.hc
        n = T * hc * H
        if self.init:
            return [ArgSpec("in", (T * H,), bfloat16), ArgSpec("in", (hc * H + G_PAD,), bfloat16),
                    ArgSpec("out", (n,), bfloat16), ArgSpec("out", (self.xn_elems,), bfloat16)]
        if self.mode == "norm":
            return [ArgSpec("in", (n,), bfloat16), ArgSpec("in", (hc * H + G_PAD,), bfloat16),
                    ArgSpec("out", (self.xn_elems,), bfloat16)]
        nx = T * hc * COLS * self.x_pitch if self.x_pitch else n
        return [ArgSpec("in", (nx,), bfloat16), ArgSpec("in", (T * COLS * self.d_pitch,), bfloat16),
                ArgSpec("in", (T * hc * 2 + W_PAD,), bfloat16), ArgSpec("in", (hc * H + G_PAD,), bfloat16),
                ArgSpec("out", (n,), bfloat16), ArgSpec("out", (self.xn_elems,), bfloat16)]

    def item_params(self) -> dict[str, int]:
        return {self.t_param: self.T} if self.t_param else {}

    def get_kernel_src(self) -> str:
        return _SRC.render(p=self.p, H=self.H, C=CH, hc=self.hc, eps=repr(self.eps))

    def get_design(self) -> Module:
        T, H, hc, p, init = self.T, self.H, self.hc, self.p, self.init
        norm = self.mode == "norm"  # (x not written: a group's x' in a core buffer)
        n_g = T // (8 * COLS)  # token groups per column
        nk = H // CH  # chunks per stream row
        bf = bfloat16
        chunk_ty = array((8 * CH,), bf)
        xm_ty = array(((1 if init else 2) * 8 * H,), bf)  # (a step's two streams' block; init: e's group)
        om_ty = array(((nk + 1) * 8 * CH,), bf)  # (O's group object; the call's gamma object)
        grp_ty = array((8 * H,), bf)
        gm_ty = array((2 * 8 * H,), bf)
        pan_ty = array((CH // 8 * 36,), bf)
        pm_ty = array((2 * CH // 8 * 36,), bf)
        gam_ty = array((H,), bf)
        st_ty = array((256 + 64,), np.float32)
        ws_ty = array((16,), bf)
        k_gam = Kernel(f"{p}_gam", [chunk_ty, gam_ty])
        k_w = Kernel(f"{p}_w", [chunk_ty, ws_ty, np.int32])
        k_a = (Kernel(f"{p}_a0", [chunk_ty, grp_ty, st_ty, np.int32]) if init or norm else
               Kernel(f"{p}_a", [chunk_ty, chunk_ty, ws_ty, grp_ty, st_ty, np.int32]))
        k_b = Kernel(f"{p}_b", [grp_ty, gam_ty, st_ty, pan_ty, np.int32])
        walk = stream_walk(8 * H, [(nk, CH), (8, H), (CH, 1)])  # (a stream's block as chunks)

        xm = [ObjectFifo(xm_ty, name=f"hn_x{c}", depth=2) for c in range(COLS)]
        if init:  # (e's group to both cores, once per step)
            x1 = [[xm[c].cons().forward(tile=Tile(c, 1), obj_type=chunk_ty, depth=2, name=f"hn_x1{c}", to_stream=walk,
                                        repeat_count=2)] * 2 for c in range(COLS)]
        else:
            x1 = [xm[c].cons().split([h * 8 * H for h in range(2)], tile=Tile(c, 1), depths=[2] * 2,
                                     obj_types=[chunk_ty] * 2, names=[f"hn_x{c}_{h}" for h in range(2)],
                                     to_stream=[walk] * 2) for c in range(COLS)]
        om = [ObjectFifo(om_ty, name=f"hn_o{c}", depth=2) for c in range(COLS)]
        o1 = [om[c].cons().forward(tile=Tile(c, 1), obj_type=chunk_ty, depth=1, name=f"hn_o1{c}", repeat_count=2)
              for c in range(COLS)]
        gj = [ObjectFifo(gm_ty, name=f"hn_g{c}", depth=2) for c in range(COLS)] if not norm else []
        g1 = [gj[c].prod().join([h * 8 * H for h in range(2)], tile=Tile(c, 1), depths=[1] * 2,
                                obj_types=[grp_ty] * 2, names=[f"hn_g{c}_{h}" for h in range(2)])
              for c in range(len(gj))]
        pj = [ObjectFifo(pm_ty, name=f"hn_p{c}", depth=2) for c in range(COLS)]
        p1 = [pj[c].prod().join([h * CH // 8 * 36 for h in range(2)], tile=Tile(c, 1), depths=[2] * 2,
                                obj_types=[pan_ty] * 2, names=[f"hn_p{c}_{h}" for h in range(2)])
              for c in range(COLS)]

        p_t = ScratchpadParameter(self.t_param, np.int32) if self.t_param else None

        def core(x_f: ObjectFifoHandle, o_f: ObjectFifoHandle, g_f: ObjectFifoHandle | Buffer, p_f: ObjectFifoHandle,
                 kg: Kernel, kw: Kernel, ka: Kernel, kb: Kernel, gam0: Buffer, gam1: Buffer, st: Buffer, ws: Buffer,
                 h: int, t_p: ScratchpadParameter | None) -> None:
            gams = (gam0, gam1)
            for _ in forever_():
                for j in range(2):  # (the gamma object, sent twice: chunk object s is stream s's; core h's h, 2 + h)
                    for i in range(nk + 1):
                        gc = o_f.acquire(1)
                        if i == 2 * j + h:
                            kg(gc, gams[j])
                        o_f.release(1)
                for _ in steps(n_g, t_p, 8 * COLS):
                    for j in range(2):
                        g = g_f if norm else g_f.acquire(1)
                        if not (init or norm):
                            wo = o_f.acquire(1)
                            kw(wo, ws, 2 * j + h)
                            o_f.release(1)
                        for kc in range_(nk):
                            x = x_f.acquire(1)
                            if init or norm:
                                ka(x, g, st, kc)
                            else:
                                o = o_f.acquire(1)
                                ka(x, o, ws, g, st, kc)
                                o_f.release(1)
                            x_f.release(1)
                        for kc in range_(nk):
                            pp = p_f.acquire(1)
                            kb(g, gams[j], st, pp, kc)
                            p_f.release(1)
                        if not norm:
                            g_f.release(1)

        workers = []
        for c in range(COLS):
            for h in range(2):
                g = Buffer(grp_ty, name=f"hn_xg{c}_{h}") if norm else g1[c][h].prod()
                args = [x1[c][h].cons(), o1[c].cons(), g, p1[c][h].prod(), k_gam, k_w, k_a, k_b,
                        Buffer(gam_ty, name=f"hn_gma{c}_{h}"), Buffer(gam_ty, name=f"hn_gmb{c}_{h}"),
                        Buffer(st_ty, name=f"hn_st{c}_{h}"), Buffer(ws_ty, name=f"hn_ws{c}_{h}"), h, p_t]
                workers.append(Worker(core, args, tile=Tile(c, 2 + h), stack_size=self.STACK, while_true=False))

        n, dp, xp = T * hc * H, self.d_pitch, self.x_pitch
        row = hc * H  # (a token's x row)
        blk = 8 * row  # (a token group's block of x)
        g36 = row // 8 * 36  # (a token group's panel row)

        def seq(*a: RuntimeData | list[ObjectFifoHandle]) -> None:
            if init:
                e, gam, xo, xn, xh, oh, gh, ph = a
            elif norm:
                x, gam, xn, xh, oh, ph = a
            else:
                x, o, w, gam, xo, xn, xh, oh, gh, ph = a
            assert isinstance(xh, list) and isinstance(oh, list) and isinstance(ph, list)
            tg = TaskGroup()
            for c in range(COLS):
                t0 = 8 * c  # (the column's first token)
                oh[c].fill(gam, TensorAccessPattern((hc * H + G_PAD,), 0, [1, 1, (nk + 1) * 2, 4 * CH],
                                                    [0, 0, 4 * CH, 1]), group=tg)
                if init:
                    xh[c].fill(e, TensorAccessPattern((T * H,), t0 * H, [1, n_g, 8 * H // 1024, 1024],
                                                      [0, 8 * COLS * H, 1024, 1]), group=tg)
                elif xp:  # (a group's 8 hc rows of C, each its columns' blocks of CH)
                    xh[c].fill(x, TensorAccessPattern((T * hc * COLS * xp,), c * 8 * hc * COLS * xp,
                                                      [1, n_g, 8 * hc * COLS, CH], [0, COLS * 8 * hc * COLS * xp, xp, 1]),
                               group=tg)
                else:
                    xh[c].fill(x, TensorAccessPattern((n,), c * blk, [1, n_g, blk // 1024, 1024], [0, COLS * blk, 1024, 1]),
                               group=tg)
                if not (init or norm):
                    wtap = TensorAccessPattern((T * hc * 2 + W_PAD,), t0 * hc * 2, [n_g, 1, 2, 4 * CH],
                                               [8 * COLS * hc * 2, 0, 4 * CH, 1])
                    otap = TensorAccessPattern((T * COLS * dp,), t0 * COLS * dp, [n_g, nk, 8, CH],
                                               [8 * COLS * COLS * dp, dp, COLS * dp, 1])
                    chained_fill(oh[c], o, [ChainPart(w, wtap), otap], tg)
                if not norm:
                    assert isinstance(gh, list)
                    gh[c].drain(xo, TensorAccessPattern((n,), c * blk, [1, n_g, blk // 1024, 1024],
                                                        [0, COLS * blk, 1024, 1]), group=tg, wait=True)
                # (per group and step j: chunk kc's two streams 2 j, 2 j + 1 -> panels kc 4 CH / 8 + (2 j + h) CH / 8)
                pc = CH // 8 * 36  # (a chunk's panels)
                chained_fill(ph[c], xn, [TensorAccessPattern((self.xn_elems,), c * g36 + j * 2 * pc,
                                                             [n_g, nk, 2, pc], [COLS * g36, 4 * pc, pc, 1])
                                         for j in range(2)], tg, wait=True)
            tg.finish()

        x_h = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(xm)]
        o_h = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(om)]
        g_h = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(gj)]
        p_h = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(pj)]
        types = [array((s.shape[0],), bf) for s in self.get_arg_spec()]
        rt = Runtime(seq, [*types, x_h, o_h, *([] if norm else [g_h]), p_h])
        return Program(rt, workers=workers).resolve_program()

"""``PrefillNormOperator``'s replay design (E > 2048, or two deltas): the memtile holds a group and sends it twice."""

from typing import TYPE_CHECKING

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
from ...operators.chain import chained_fill
from ...operators.design import COLS, steps, stream_walk
from .plain import CH

if TYPE_CHECKING:
    from .prefill_norm import PrefillNormOperator


def replay_design(op: "PrefillNormOperator") -> Module:
    """E > 2048: x (and delta) groups through the memtile, sent twice (pass A, pass B); ``pre``: the weight objects
    w1, then w2; ``bias``: w, then b, both passes adding b; ``lo``: per chunk its hi panels, then its lo panels (the
    chunk's v in a core buffer between the two), into a group's [hi | lo] rows."""
    T, add, E, p, nd, pre, bias = op.T, op.add, op.E, op.p, op.deltas, op.pre, op.bias
    P, col = op.out_pitch, op.out_col
    n_g = T // (8 * op.cols)
    n_kc = E // CH
    bf = bfloat16
    chunk_ty = array((8 * CH,), bf)
    U = op.unit
    nl = 2 if op.lo else 1  # (lo: the chunk's hi panels, then its lo panels)
    pan_ty = array((nl * CH // 8 * U,), bf)
    w_ty = array((E,), bf)
    st_ty = array((256 + 64,), np.float32)
    k_w = Kernel(f"{p}_wc", [chunk_ty, w_ty, np.int32])
    sfx = {0: "0p" if pre else "0", 1: "", 2: "2"}[nd]
    dch = [array((8 * CH * nd,), bf)] if nd else []  # (two deltas: one object of both chunks)
    w1 = [w_ty] if pre or bias else []  # (pre: w1 before the deltas' place; bias: b after them)
    k_a = Kernel(f"{p}_rab" if bias else f"{p}_ra{sfx}", [chunk_ty, *dch, *w1, st_ty, np.int32])
    v_ty = array((8 * CH,), np.float32)  # (lo: a chunk's v between pass B's two loops)
    b_name = f"{p}_rbbl" if bias and op.lo else f"{p}_rbb" if bias else f"{p}_rbl" if add and op.lo else \
        f"{p}_rb0l" if op.lo else f"{p}_rb{sfx}"
    k_b = Kernel(b_name, [chunk_ty, *dch, *w1, w_ty, st_ty, pan_ty, *([chunk_ty] if add else []),
                          *([v_ty] if op.lo else []), np.int32])
    # memtile: a group [8 tokens][E] -> the core as chunks [kc][8 tokens][CH], twice; two deltas: their groups
    # side by side, as chunk pairs [kc][delta][8 tokens][CH] (a core has two input DMA channels, a shim two
    # output channels)
    chunks = stream_walk(8 * E, [(n_kc, CH), (8, E), (CH, 1)])
    pairs = stream_walk(16 * E, [(n_kc, CH), (2, 8 * E), (8, E), (CH, 1)])

    def replayed(name: str, c: int, k: int = 1) -> tuple[ObjectFifo, ObjectFifo]:
        l2 = ObjectFifo(array((8 * E * k,), bf), name=f"{name}{c}", depth=2)
        return l2, l2.cons().forward(obj_type=array((8 * CH * k,), bf), name=f"{name}1{c}", depth=2,
                                      tile=Tile(c, 1), to_stream=chunks if k == 1 else pairs, repeat_count=2)

    xf = [replayed("pnx", c) for c in range(op.cols)]
    df = [replayed("pnd", c, nd) for c in range(op.cols)] if nd else []
    of = [ObjectFifo(chunk_ty, name=f"pn_o{c}", depth=2) for c in range(op.cols)] if add else []
    pf = [ObjectFifo(pan_ty, name=f"pn_p{c}", depth=2) for c in range(op.cols)]

    p_t = ScratchpadParameter(op.t_param, np.int32) if op.t_param else None

    def core(x_f: ObjectFifoHandle, p_f: ObjectFifoHandle, kw: Kernel, ka: Kernel, kb: Kernel, wb: Buffer, st: Buffer,
             t_p: ScratchpadParameter | None, *rest: ObjectFifoHandle | Buffer) -> None:
        d_f, o_f = rest[:2] if add else (None, None)
        more = list(rest[2:] if add else rest)
        bb = [more.pop(0)] if bias else []  # (bias: b's buffer)
        wp = more if pre else []  # (pre: w1's buffer)
        vs = more if op.lo else []  # (lo: v's buffer)
        for _ in forever_():
            for wt in [*wp, wb, *bb]:  # the weight objects (w in every row), each sent twice
                for rep in range(2):
                    for kc in range_(n_kc):
                        w = x_f.acquire(1)
                        if rep == 0:
                            kw(w, wt, kc)
                        x_f.release(1)
            for _ in steps(n_g, t_p, 8 * op.cols):
                for kc in range_(n_kc):
                    x = x_f.acquire(1)
                    if add:
                        d = d_f.acquire(1)
                        ka(x, d, *bb, st, kc)
                        d_f.release(1)
                    else:
                        ka(x, *wp, st, kc)
                    x_f.release(1)
                for kc in range_(n_kc):
                    x = x_f.acquire(1)
                    pn = p_f.acquire(1)
                    if add:
                        d = d_f.acquire(1)
                        xo = o_f.acquire(1)
                        kb(x, d, *bb, wb, st, pn, xo, *vs, kc)
                        o_f.release(1)
                        d_f.release(1)
                    else:
                        kb(x, *wp, wb, st, pn, *vs, kc)
                    p_f.release(1)
                    x_f.release(1)

    workers = []
    for c in range(op.cols):
        args = [xf[c][1].cons(), pf[c].prod(), k_w, k_a, k_b, Buffer(w_ty, name=f"pn_w{c}"),
                Buffer(st_ty, name=f"pn_st{c}"), p_t]
        if add:
            args += [df[c][1].cons(), of[c].prod()]
            args += [Buffer(w_ty, name=f"pn_b{c}")] if bias else []
            args += [Buffer(v_ty, name=f"pn_v{c}")] if op.lo else []
        elif pre:
            args.append(Buffer(w_ty, name=f"pn_w1{c}"))
        elif op.lo:
            args.append(Buffer(v_ty, name=f"pn_v{c}"))
        workers.append(Worker(core, args, tile=Tile(c, 2), stack_size=op.STACK, while_true=False))

    n = T * E

    def groups(c: int) -> TensorAccessPattern:  # the core's groups (8 consecutive rows each)
        return TensorAccessPattern((n,), 8 * E * c, [1, n_g, 8 * E // 1024, 1024], [0, 8 * op.cols * E, 1024, 1])

    dp, n_d = op.d_pitch, T * COLS * op.d_pitch
    ed = COLS * dp

    def dgroups(c: int) -> TensorAccessPattern | list[TensorAccessPattern]:  # [group][8 tokens][column block][E / 8]
        if nd == 2:  # (both deltas of a group, [group][delta][8 tokens x column block][E / 8]: a chain of a tap per
            # delta, their stride may exceed a BD's)
            return [TensorAccessPattern((op.d_stride + n_d,), 8 * ed * c + k * op.d_stride,
                                        [n_g, 1, 8 * COLS, E // COLS], [8 * op.cols * ed, 0, dp, 1]) for k in range(2)]
        if dp == E // COLS:
            return groups(c)
        return TensorAccessPattern((n_d,), 8 * ed * c, [n_g, 8, COLS, E // COLS], [8 * op.cols * ed, ed, dp, 1])

    x_h = [f[0].prod(tile=Tile(c, 0)) for c, f in enumerate(xf)]
    d_h = [f[0].prod(tile=Tile(c, 0)) for c, f in enumerate(df)]
    o_h = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(of)]
    p_h = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(pf)]

    # (a group's row in pieces: bf16 blocks' within a shim BD's inner dimension, panels' as ever)
    ps = next(k for k in (1, 2, 4, 5, 8) if E // 64 % k == 0 and (U == 36 or E // 64 // k * U <= 2046))

    nw = 2 if pre or bias else 1  # (the weight argument's rows)

    def seq(*a: RuntimeData | list[ObjectFifoHandle]) -> None:
        if add:
            x, d, w, xo, xn, xh, ph, dh, oh = a
        else:
            x, w, xn, xh, ph = a
        assert isinstance(xh, list) and isinstance(ph, list)
        tg = TaskGroup()
        for c in range(op.cols):
            # w as a group-shaped object (8 copies; pre: w1's, then w2's)
            wr = 1024 if E % 1024 == 0 else 512 if E % 512 == 0 else 768  # (a shim BD's rows of at most 1023 words;
            # 768: Inkling's hidden 2304)
            for k in range(nw):
                xh[c].fill(w, TensorAccessPattern((nw * E,), k * E, [1, 8, E // wr, wr], [0, 0, wr, 1]), group=tg)
            xh[c].fill(x, groups(c), group=tg)
            if add:
                assert isinstance(dh, list) and isinstance(oh, list)
                dg = dgroups(c)
                if isinstance(dg, list):
                    chained_fill(dh[c], d, dg, tg)
                else:
                    dh[c].fill(d, dg, group=tg)
                # x_out chunks [group][kc][8 tokens][CH]
                oh[c].drain(xo, TensorAccessPattern((n,), 8 * E * c, [n_g, n_kc, 8, CH], [8 * op.cols * E, CH, E, 1]),
                            group=tg, wait=True)
            if op.lo:  # (a group's chunks [hi | lo] -> [hi panels | lo panels]: rows of 2 E)
                ph[c].drain(xn, TensorAccessPattern((2 * T * E // 64 * U,), c * (E // 4) * U,
                                                    [n_g, n_kc, 2, CH // 8 * U],
                                                    [op.cols * (E // 4) * U, CH // 8 * U, E // 8 * U, 1]),
                            group=tg, wait=True)
                continue
            ph[c].drain(xn, TensorAccessPattern((T * P // 64 * U,), (c * (P // 8) + col // 8) * U,
                                                [1, n_g, 8 * ps, E // 64 // ps * U],
                                                [0, op.cols * (P // 8) * U, E // 64 // ps * U, 1]),
                        group=tg, wait=True)
        tg.finish()

    vt = array((n,), bf)
    n_ds = (nd - 1) * op.d_stride + n_d
    types = [vt] + ([array((n_ds,), bf)] if add else []) + [array((nw * E,), bf)]
    types += [vt] if add else []
    types.append(array((nl * T * P // 64 * U,), bf))
    rt = Runtime(seq, [*types, x_h, p_h, *([d_h, o_h] if add else [])])
    return Program(rt, workers=workers).resolve_program()

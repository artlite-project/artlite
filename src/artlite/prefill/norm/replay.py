"""``PrefillNormOperator``'s replay design (E > 2048, or two deltas): the memtile holds a group and sends it twice.

With ``add`` and ``shift`` together (MOSS-Image's AdaLN norm: the residual add and the norm in one item) the core's
two input channels are x and the delta, so the shift's t row rides the x stream as one more weight-shaped object (8
copies of the row, the same copy kernel fills the core's buffer); the sum x + d is the x_out the kernel writes."""

from typing import TYPE_CHECKING

import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.ir import Module
from aie.iron import Buffer, Kernel, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import forever_, range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from ...operators.chain import chained_fill
from ...operators.design import COLS, stream_walk
from .plain import CH

if TYPE_CHECKING:
    from .prefill_norm import PrefillNormOperator


def replay_design(op: "PrefillNormOperator") -> Module:
    """E > 2048: x (and delta) groups through the memtile, sent twice (pass A, pass B); ``pre``: the weight objects
    w1, then w2; ``lo`` (no delta): per chunk its hi panels, then its lo panels, into a group's [hi | lo] rows."""
    T, add, E, p, nd, pre = op.T, op.add, op.E, op.p, op.deltas, op.pre
    P, col = op.out_pitch, op.out_col
    n_g = T // (8 * op.cols)
    n_kc = E // CH
    bf = np.dtype[bfloat16]
    chunk_ty = np.ndarray[(8 * CH,), bf]
    U = op.unit
    nl = 2 if op.lo else 1  # (lo: the chunk's hi panels, then its lo panels)
    pan_ty = np.ndarray[(nl * CH // 8 * U,), bf]
    w_ty = np.ndarray[(E,), bf]
    t_ty = np.ndarray[(E,), bf]  # (the shift's per-channel t: one row of E bf16, as the weight)
    st_ty = np.ndarray[(256 + 64,), np.dtype[np.float32]]
    k_w = Kernel(f"{p}_wc", "kernel.o", [chunk_ty, w_ty, np.int32])
    sfx = {0: "0p" if pre else "0", 1: "", 2: "2"}[nd]
    dch = [np.ndarray[(8 * CH * nd,), bf]] if nd else []  # (two deltas: one object of both chunks)
    w1 = [w_ty] if pre else []  # (pre: w1 before the deltas' place)
    ts = [t_ty] if op.shift else []  # (the shift: after the weight, before the outputs)
    k_a = Kernel(f"{p}_ra{sfx}", "kernel.o", [chunk_ty, *dch, *w1, st_ty, np.int32])
    k_b = Kernel(f"{p}_rb0l" if op.lo else f"{p}_rb{sfx}", "kernel.o",
                 [chunk_ty, *dch, *w1, w_ty, *ts, st_ty, pan_ty, *([chunk_ty] if add else []), np.int32])
    k_t = [Kernel(f"{p}_w", "kernel.o", [t_ty, t_ty])] if (op.shift and not add) else []  # (t's row into the core)
    # memtile: a group [8 tokens][E] -> the core as chunks [kc][8 tokens][CH], twice; two deltas: their groups
    # side by side, as chunk pairs [kc][delta][8 tokens][CH] (a core has two input DMA channels, a shim two
    # output channels)
    chunks = stream_walk(8 * E, [(n_kc, CH), (8, E), (CH, 1)])
    pairs = stream_walk(16 * E, [(n_kc, CH), (2, 8 * E), (8, E), (CH, 1)])

    def replayed(name: str, c: int, k: int = 1) -> tuple[ObjectFifo, ObjectFifo]:
        l2 = ObjectFifo(np.ndarray[(8 * E * k,), bf], name=f"{name}{c}", depth=2)
        return l2, l2.cons().forward(obj_type=np.ndarray[(8 * CH * k,), bf], name=f"{name}1{c}", depth=2,
                                      tile=Tile(c, 1), to_stream=chunks if k == 1 else pairs, repeat_count=2)

    xf = [replayed("pnx", c) for c in range(op.cols)]
    df = [replayed("pnd", c, nd) for c in range(op.cols)] if nd else []
    of = [ObjectFifo(chunk_ty, name=f"pn_o{c}", depth=2) for c in range(op.cols)] if add else []
    pf = [ObjectFifo(pan_ty, name=f"pn_p{c}", depth=2) for c in range(op.cols)]
    # (the shift: t straight from the shim, one row of E bf16, into the core's other input channel; with ``add`` the
    # core's two are x and the delta, so t rides the x stream as one more weight-shaped object)
    tf = [ObjectFifo(t_ty, name=f"pn_t{c}", depth=2) for c in range(op.cols)] if (op.shift and not add) else []

    def core(x_f, p_f, kw, ka, kb, wb, st, *rest):
        # (``rest``: the delta's fifo and the x_out's with ``add``; w1's buffer with ``pre``; the shift's fifo and its
        # copy kernel without ``add``, its buffer alone with it (the three exclude one another but add + shift meets)
        r = list(rest)
        d_f = o_f = w1b = t_f = kt = tb = None
        if add:
            d_f, o_f = r[0], r[1]
            r = r[2:]
        if pre:
            w1b = r[0]
        if op.shift:
            if add:
                tb = r[-1]
            else:
                t_f, kt, tb = r[0], r[1], r[2]
        wp = [w1b] if pre else []
        for _ in forever_():
            if t_f is not None:  # (t: one row into the core's buffer, once per run, as the weight objects)
                tt = t_f.acquire(1)
                kt(tt, tb)
                t_f.release(1)
            # (the weight objects (w in every row), each sent twice; with add + shift t is the last, the x stream's
            # second object: the same copy kernel fills it)
            for wt in [*wp, wb, *([tb] if (op.shift and add) else [])]:
                for rep in range(2):
                    for kc in range_(n_kc):
                        w = x_f.acquire(1)
                        if rep == 0:
                            kw(w, wt, kc)
                        x_f.release(1)
            for _ in range_(n_g):
                for kc in range_(n_kc):
                    x = x_f.acquire(1)
                    if add:
                        d = d_f.acquire(1)
                        ka(x, d, st, kc)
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
                        if op.shift:
                            kb(x, d, wb, tb, st, pn, xo, kc)
                        else:
                            kb(x, d, wb, st, pn, xo, kc)
                        o_f.release(1)
                        d_f.release(1)
                    elif op.shift:
                        kb(x, wb, tb, st, pn, kc)
                    else:
                        kb(x, *wp, wb, st, pn, kc)
                    p_f.release(1)
                    x_f.release(1)

    workers = []
    for c in range(op.cols):
        args = [xf[c][1].cons(), pf[c].prod(), k_w, k_a, k_b, Buffer(w_ty, name=f"pn_w{c}"),
                Buffer(st_ty, name=f"pn_st{c}")]
        if add:
            args += [df[c][1].cons(), of[c].prod()]
        elif pre:
            args.append(Buffer(w_ty, name=f"pn_w1{c}"))
        if op.shift:
            args += [Buffer(t_ty, name=f"pn_tb{c}")] if add else [tf[c].cons(), *k_t, Buffer(t_ty, name=f"pn_tb{c}")]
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
    t_h = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(tf)]

    # (a group's row in pieces: bf16 blocks' within a shim BD's inner dimension, panels' as ever)
    ps = next(k for k in (1, 2, 4, 5, 8) if E // 64 % k == 0 and (U == 36 or E // 64 // k * U <= 2046))

    def seq(*a):
        if add and op.shift:
            x, d, w, t, xo, xn, xh, ph, dh, oh = a
        elif add:
            x, d, w, xo, xn, xh, ph, dh, oh = a
        elif op.shift:
            x, w, t, xn, xh, th, ph = a
        else:
            x, w, xn, xh, ph = a
        tg = TaskGroup()
        for c in range(op.cols):
            # w as a group-shaped object (8 copies; pre: w1's, then w2's)
            nw = 2 if pre else 1
            wr = 1024 if E % 1024 == 0 else 512 if E % 512 == 0 else 768  # (a shim BD's rows of at most 1023 words;
            # 768: Inkling's hidden 2304)
            xh[c].fill(w, TensorAccessPattern((nw * E,), 0, [nw, 8, E // wr, wr], [E if pre else 0, 0, wr, 1]),
                       group=tg)
            if op.shift and add:  # (t: one row of E bf16, the x stream's second object (8 copies, the weight's shape))
                xh[c].fill(t, TensorAccessPattern((E,), 0, [1, 8, E // wr, wr], [0, 0, wr, 1]), group=tg)
            elif op.shift:  # (t: one row of E bf16, as the weight's rows without the copies)
                th[c].fill(t, TensorAccessPattern((E,), 0, [1, 1, E // wr, wr], [0, 0, wr, 1]), group=tg)
            xh[c].fill(x, groups(c), group=tg)
            if add:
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

    vt = np.ndarray[(n,), bf]
    n_ds = (nd - 1) * op.d_stride + n_d
    types = [vt] + ([np.ndarray[(n_ds,), bf]] if add else []) + [np.ndarray[((2 if pre else 1) * E,), bf]]
    types += ts  # (the shift's t)
    types += [vt] if add else []
    types.append(np.ndarray[(nl * T * P // 64 * U,), bf])
    rt = Runtime(seq, [*types, x_h, *([t_h] if (op.shift and not add) else []), p_h, *([d_h, o_h] if add else [])])
    return Program(NPU2(), rt, workers=workers).resolve_program()

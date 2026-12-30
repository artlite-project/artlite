"""``PrefillNormOperator``'s hold design (more than two deltas): a group's sum held in core L1 between the passes."""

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

if TYPE_CHECKING:
    from .prefill_norm import PrefillNormOperator

HG, HCH = 4, 64  # tokens per group, columns per chunk


def hold_design(op: "PrefillNormOperator") -> Module:
    """deltas > 2: core c takes tokens [c T / cols, (c + 1) T / cols) in groups of HG, a group's x + d1 + .. + dn held
    in L1 between pass A (x chunks straight from the shim, the deltas' chunks re-laid by the memtile:
    [kc][delta][HG][HCH]) and pass B (half panels: the group's HG tokens of each panel's 8); the memtile joins two
    groups' half panels into whole panel rows (the shim writes long runs: scattered 36-byte writes ran at a fraction
    of the DDR rate); each byte read once."""
    T, E, p, nd, cols = op.T, op.E, op.p, op.deltas, op.cols
    tc = T // cols  # (a core's tokens)
    n_g, n_kc, n_w, n_r = tc // HG, E // HCH, E // (HG * HCH), tc // 8
    bf = bfloat16
    chunk_ty = array((HG * HCH,), bf)
    dch_ty = array((nd * HG * HCH,), bf)
    U = op.unit  # (bf16 elements of a panel, or of a bf16 block)
    pan_ty = array((HCH // 8 * U // 2,), bf)  # (HCH / 8 half panels of 36 B)
    row_ty = array((E // 8 * U,), bf)  # (a panel row: 8 tokens)
    v_ty, w_ty = array((HG * E,), bf), array((E,), bf)
    st_ty = array((4 * 32 + 64,), np.float32)
    k_w = Kernel(f"{p}_w", [chunk_ty, w_ty, np.int32])
    k_a = Kernel(f"{p}_a", [chunk_ty, dch_ty, v_ty, chunk_ty, st_ty, np.int32])
    k_b = Kernel(f"{p}_b", [v_ty, w_ty, st_ty, pan_ty, np.int32])
    relay = stream_walk(nd * HG * E, [(n_kc, HCH), (nd, HG * E), (HG, E), (HCH, 1)])
    # (the memtile: a group's deltas double-buffered where they fit next to two panel rows)
    d_depth = 2 if 2 * nd * HG * E * 2 + 2 * E // 8 * 2 * U <= 500 * 1024 else 1

    def deltas(c: int) -> tuple[ObjectFifo, ObjectFifo]:  # (a group's deltas [delta][HG][E] -> chunks)
        l2 = ObjectFifo(array((nd * HG * E,), bf), name=f"pnhd{c}", depth=d_depth)
        return l2, l2.cons().forward(obj_type=dch_ty, name=f"pnhd1{c}", depth=2, tile=Tile(c, 1), to_stream=relay)

    def panels(c: int) -> tuple[ObjectFifo, ObjectFifo]:  # (two groups' half panels [half][panel][36 B] -> a row)
        rows = ObjectFifo(row_ty, name=f"pnhr{c}", depth=2)
        (halves,) = rows.prod().join([0], tile=Tile(c, 1), obj_types=[pan_ty], depths=[2], names=[f"pnhp{c}"],
                                     from_stream=[stream_walk(E // 8 * U, [(2, U // 2), (E // 8, U), (U // 2, 1)])])
        return halves, rows

    xf = [ObjectFifo(chunk_ty, name=f"pnh_x{c}", depth=2) for c in range(cols)]
    df = [deltas(c) for c in range(cols)]
    of = [ObjectFifo(chunk_ty, name=f"pnh_o{c}", depth=2) for c in range(cols)]
    pf = [panels(c) for c in range(cols)]

    p_t = ScratchpadParameter(op.t_param, np.int32) if op.t_param else None

    def core(x_f: ObjectFifoHandle, d_f: ObjectFifoHandle, o_f: ObjectFifoHandle, p_f: ObjectFifoHandle, kw: Kernel,
             ka: Kernel, kb: Kernel, vb: Buffer, wb: Buffer, st: Buffer, t_p: ScratchpadParameter | None) -> None:
        for _ in forever_():
            for j in range_(n_w):  # (w: the first objects of the x stream)
                w = x_f.acquire(1)
                kw(w, wb, j)
                x_f.release(1)
            for _ in steps(n_g, t_p, HG * cols):
                for kc in range_(n_kc):
                    x, d, xo = x_f.acquire(1), d_f.acquire(1), o_f.acquire(1)
                    ka(x, d, vb, xo, st, kc)
                    o_f.release(1)
                    d_f.release(1)
                    x_f.release(1)
                for kc in range_(n_kc):
                    pn = p_f.acquire(1)
                    kb(vb, wb, st, pn, kc)
                    p_f.release(1)

    workers = [Worker(core, [xf[c].cons(), df[c][1].cons(), of[c].prod(), pf[c][0].prod(), k_w, k_a, k_b,
                             Buffer(v_ty, name=f"pnh_v{c}"), Buffer(w_ty, name=f"pnh_w{c}"),
                             Buffer(st_ty, name=f"pnh_st{c}"), p_t],
                      tile=Tile(c, 2), stack_size=op.STACK, while_true=False) for c in range(cols)]
    n, dp, n_d = T * E, op.d_pitch, T * COLS * op.d_pitch
    ed = COLS * dp

    def chunks(c: int) -> TensorAccessPattern:  # (core c's groups as [group][kc][HG tokens][HCH])
        return TensorAccessPattern((n,), tc * E * c, [n_g, n_kc, HG, HCH], [HG * E, HCH, E, 1])

    x_h = [f.prod(tile=Tile(c, 0)) for c, f in enumerate(xf)]
    d_h = [f[0].prod(tile=Tile(c, 0)) for c, f in enumerate(df)]
    o_h = [f.cons(tile=Tile(c, 0)) for c, f in enumerate(of)]
    p_h = [f[1].cons(tile=Tile(c, 0)) for c, f in enumerate(pf)]
    n_ds = (nd - 1) * op.d_stride + n_d
    rb = E // 8 * U  # (a panel row's bf16; in runs of 1152, or 1024)
    run = 1152 if U == 36 else 1024
    assert rb % run == 0
    w_run = 1024 if E % 1024 == 0 else 512
    assert E % w_run == 0, E

    def seq(x: RuntimeData, d: RuntimeData, w: RuntimeData, xo: RuntimeData, xn: RuntimeData,
            xh: list[ObjectFifoHandle], dh: list[ObjectFifoHandle], oh: list[ObjectFifoHandle],
            ph: list[ObjectFifoHandle]) -> None:
        tg = TaskGroup()
        for c in range(cols):
            xh[c].fill(w, TensorAccessPattern((E,), 0, [1, 1, E // w_run, w_run], [0, 0, w_run, 1]), group=tg)
            xh[c].fill(x, chunks(c), group=tg)
            # (per group a tap per delta: its HG rows of 8 column blocks, d_pitch apart)
            chained_fill(dh[c], d, [TensorAccessPattern((n_ds,), tc * ed * c + k * op.d_stride,
                                                        [n_g, 1, HG * COLS, E // COLS], [HG * ed, 0, dp, 1])
                                    for k in range(nd)], tg)
            oh[c].drain(xo, chunks(c), group=tg, wait=True)
            ph[c].drain(xn, TensorAccessPattern((n // 64 * U,), n_r * rb * c, [1, n_r, rb // run, run],
                                                [0, rb, run, 1]), group=tg, wait=True)
        tg.finish()

    vt = array((n,), bf)
    rt = Runtime(seq, [vt, array((n_ds,), bf), w_ty, vt, array((n // 64 * U,), bf), x_h, d_h, o_h, p_h])
    return Program(rt, workers=workers).resolve_program()

"""What GemmQ and GemmQd designs share besides the weights' streams (``weight_stream``): A's strips (one per MAC row,
broadcast to the columns), C's join in each column's memtile, a core's loop over a pass's K chunks, the runtime sequence
over the shim's producers and consumers, and the pinning of the layout's L1 regions. The operators keep what differs:
their extra FIFOs (X or D), their cores and their buffers."""

from collections.abc import Iterator
from typing import Any

import numpy as np
from aie.dialects import arith
from aie.dialects.aie import T
from aie.ir import Module
from aie.iron import ObjectFifo, Port, Program, Runtime
from aie.iron.controlflow import range_
from aie.iron.device import NPU2, Tile
from ml_dtypes import bfloat16

from ..operators.design import COLS, range32
from ..operators.l1_layout import pin_l1_buffers, ring_pools
from .dataflow import Dataflow


def nbytes(ty: Any) -> int:
    """The bytes of an ``np.ndarray[shape, np.dtype[T]]`` type."""
    shape, dt = ty.__args__
    return int(np.prod(shape)) * np.dtype(dt.__args__[0]).itemsize


def a_chain(df: Dataflow, l2_ty: Any, l1_ty: Any, rows: int) -> tuple[list[ObjectFifo], list[Any]]:
    """A per core row: one strip in the memtile (2 row, 1), broadcast to the 8 columns."""
    l3 = [ObjectFifo(l2_ty, name=f"gqA_{row}", depth=1 if df.a_res else 2, from_stream_per_cons=df.a_wdims)
          for row in range(rows)]
    l1 = [l3[row].cons().forward(obj_type=l1_ty, name=f"gqA1_{row}", depth=2, tile=Tile(2 * row, 1),
                                 repeat_count=df.a_repeat if df.a_repeat > 1 else None)
          for row in range(rows)]
    return l3, l1


def a_split_chain(df: Dataflow, l2_ty: Any, l1_ty: Any, rows: int) -> tuple[list[ObjectFifo], list[list[Any]]]:
    """A per column (``a_split``): the column's core rows' strips as one object in its memtile (each strip's panels
    re-laid as ``a_chain``'s: a split writes its input per part), split to its core rows, each part resent per pass;
    the second list is indexed by column, then row."""
    strip = df.a_obj  # (bf16 units)
    l3 = [ObjectFifo(l2_ty, name=f"gqA_{c}", depth=1, from_stream_per_cons=df.a_wdims) for c in range(COLS)]
    l1 = [l3[c].cons().split([strip * r for r in range(rows)], tile=Tile(c, 1), depths=[2] * rows,
                             obj_types=[l1_ty] * rows, names=[f"gqA1_{c}_{r}" for r in range(rows)],
                             repeat_counts=[df.a_repeat] * rows if df.a_repeat > 1 else None) for c in range(COLS)]
    return l3, l1


def c_join(df: Dataflow, l2_ty: Any, l1_ty: Any, rows: int, depth: int) -> tuple[list[ObjectFifo], list[list[Any]]]:
    """C per column: the column's cores' objects (``gqC1_<c>_<row>``, ``l1_ty``) join in its memtile (``gqC_<c>``);
    the second list is indexed by row, then column."""
    l3: list[ObjectFifo] = []
    l1: list[list[Any]] = [[] for _ in range(rows)]
    for c in range(COLS):
        f = ObjectFifo(l2_ty, name=f"gqC_{c}", depth=2, to_stream=df.c_dims)
        l3.append(f)
        parts = f.prod().join([df.c_l1 * i for i in range(rows)], obj_types=[l1_ty] * rows,
                              names=[f"gqC1_{c}_{row}" for row in range(rows)], depths=[depth] * rows, tile=Tile(c, 1))
        for row in range(rows):
            l1[row].append(parts[row])
    return l3, l1


def k_chunks(n: int, nsb: int, *, tail: int = 0, first: object = 0) -> Iterator[Iterator[object]]:
    """A core's loop over a pass's n K chunks, per chunk the loop over its ``nsb`` super-blocks; ``tail``: a last chunk
    more, of the super-blocks first .. first + tail - 1 (first: an int or an i32 value) alone. One loop nest with
    run-time bounds: a chunk's loops hold every acquire and kernel call, and a copy of them for the tail doubles a core's
    program (4 KB of a paced gate / up core's 16)."""
    if not tail:
        for _ in range_(n):
            yield range_(nsb)
        return
    c0, c_n, c_nsb, c_tail = (arith.constant(T.i32(), x) for x in (0, n, nsb, tail))
    first = arith.constant(T.i32(), first) if isinstance(first, int) else first
    end = arith.addi(first, c_tail)
    for q in range32(n + 1):
        full = arith.cmpi(arith.CmpIPredicate.slt, q, c_n)
        yield range32(arith.select(full, c_nsb, end), start=arith.select(full, c0, first))


def resolve(op: Any, workers: list[Any], streams: tuple[list, list, list], rows: int) -> Module:
    """The design's module: the runtime sequence (``op._sequence``) over the shim's side of the A, B and C streams
    (A_l3, B_l3, C_l3) with the operator's A panels, weights and C as arguments (A per core row, or per column:
    ``a_split``; B_l3 of more than ``COLS`` FIFOs: a GEMM's two weight streams, packets on one channel per column, whose
    fills the sequence issues through the first)."""
    a_l3, b_l3, c_l3 = streams
    A_ty = np.ndarray[(op.M * op.a_K * 9 // 16,), np.dtype[bfloat16]]
    W_ty = np.ndarray[(op.w_bytes // 2,), np.dtype[bfloat16]]  # bf16: fused ELFs pass bf16 buffers
    C_ty = np.ndarray[(op.c_elems,), np.dtype[bfloat16]]
    shared = len(b_l3) > COLS
    a_port, b_port = ({"port": Port.dma(ch)} if shared else {} for ch in (0, 1))
    a_prods = [a_l3[c].prod(tile=Tile(c, 0), **a_port) for c in range(COLS)] if op.a_split else \
        [a_l3[row].prod(tile=Tile(2 * row, 0), **a_port) for row in range(rows)]
    b_prods = [f.prod(tile=Tile(i % COLS, 0), **b_port) for i, f in enumerate(b_l3)]
    c_conses = [c_l3[c].cons(tile=Tile(c, 0)) for c in range(COLS)]
    sequence = op._sequence(a_prods, b_prods, c_conses, rows)
    rt = Runtime(sequence, [A_ty, W_ty, C_ty, [a_prods, b_prods, c_conses]])
    module = Program(NPU2(), rt, workers=workers).resolve_program()
    if op.flow.a_pieces > 1:
        ring_pools(module, {f.name for f in a_l3}, op.flow.a_pieces)
    return module


def pin(module: Module, layout: dict[str, list[int]], name: str, roles: dict[str, str]) -> None:
    """Pin the layout's buffers: a FIFO ``<name><key>_...`` at each of its ends on a core to the first of ``roles[key]``'s
    addresses, a worker buffer ``<name>_<role>_...`` to its role's (``<role>1``: to the second)."""

    def worker_buffer(buffer: str) -> int | None:
        head, role, *_ = buffer.split("_")
        key = role.rstrip("1")
        at = layout.get(key, []) if head == name else []
        i = int(role != key)
        return at[i] if i < len(at) else None

    def fifo(fifo: str, depth: int) -> list[int] | None:
        pool = layout.get(roles.get(fifo.split("_")[0].removeprefix(name), ""))
        return pool and pool[:depth]

    pin_l1_buffers(module, fifo=fifo, buffer=worker_buffer)

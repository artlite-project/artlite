"""The C++ tests' design (``npu_test.cpp``): 1024 int32 values through one core that adds 1 to each, built into a directory
(``main.pdi``, ``insts.bin``).

    python addone.py DIR
"""

import os
import sys

import numpy as np

from artlite.array import build, model
from artlite.iron import Kernel, ObjectFifo, Program, Runtime, TaskGroup, Worker
from artlite.iron.device import Tile
from artlite.iron.objectfifo import ObjectFifoHandle
from artlite.iron.sequence import RuntimeData
from artlite.iron.types import array
from artlite.operators import toolchain

N = 1024
TILE_SIZE = 32
KERNEL = f"""
extern "C" void addone(const int *__restrict a, int *__restrict b) {{
  for (int i = 0; i < {TILE_SIZE}; i++)
    b[i] = a[i] + 1;
}}
"""


def addone_design() -> model.Module:
    vec_ty, tile_ty = array((N,), np.int32), array((TILE_SIZE,), np.int32)
    of_in, of_out = ObjectFifo(tile_ty, name="in0"), ObjectFifo(tile_ty, name="out0")

    def core_fn(of_in: ObjectFifoHandle, of_out: ObjectFifoHandle, addone: Kernel) -> None:
        addone(of_in.acquire(1), of_out.acquire(1))
        of_in.release(1)
        of_out.release(1)

    def seq_fn(inp: RuntimeData, out: RuntimeData, fill: ObjectFifoHandle, drain: ObjectFifoHandle) -> None:
        tg = TaskGroup()
        fill.fill(inp, group=tg)
        drain.drain(out, wait=True, group=tg)
        tg.finish()

    worker = Worker(core_fn, [of_in.cons(), of_out.prod(), Kernel("addone", [tile_ty, tile_ty])], tile=Tile(0, 2))
    rt = Runtime(seq_fn, [vec_ty, vec_ty, of_in.prod(tile=Tile(0, 0)), of_out.cons(tile=Tile(0, 0))])
    return Program(rt, workers=[worker]).resolve_program()


def main(out: str) -> None:
    source = os.path.join(out, "kernel.cc")
    with open(source, "w", encoding="utf-8") as f:
        f.write(KERNEL)

    def kernels() -> None:
        toolchain.run([*toolchain.clang_cmd_common(), f"--target={toolchain.AIE_TARGET}", "-c", source,
                       "-o", os.path.join(out, "kernel.o")])

    build.build(model.dumps(addone_design()), path=out, clang=toolchain.clangpp(), run=toolchain.run, kernels=kernels,
                fused=None)


if __name__ == "__main__":
    main(sys.argv[1])

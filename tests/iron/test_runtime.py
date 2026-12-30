"""The front end's runtime sequence (``artlite.iron``): shim transfers and their access patterns, task groups, parameters,
a memory tile's tasks and register operations (host only, no NPU)."""

from collections.abc import Callable, Sequence

import numpy as np
import pytest

from artlite.array import model as M
from artlite.iron import (
    Bd,
    Buffer,
    Flow,
    Lock,
    ObjectFifo,
    ObjectFifoHandle,
    Program,
    Runtime,
    RuntimeData,
    ScratchpadParameter,
    TaskGroup,
    registers,
    sync_parameters,
)
from artlite.iron.device import Tile
from artlite.iron.taplib import TensorAccessPattern as TAP
from artlite.iron.types import array

T = array((96,), np.int32)


def sequence(body: Callable[[RuntimeData, ObjectFifoHandle, ObjectFifoHandle], None]) -> tuple[M.Module, list[M.Op]]:
    """The module and its sequence's operations of ``body(buffer, fill end, drain end)`` over a FIFO the memory tile
    passes on."""
    inp = ObjectFifo(T, name="in")
    out = inp.cons().forward(tile=Tile(0, 1), name="out")
    src, dst = inp.prod(tile=Tile(0, 0)), out.cons(tile=Tile(0, 0))
    module = Program(Runtime(body, [T, src, dst])).resolve_program()
    return module, module.devices[0].sequences[0].body


def walk(offset: int, sizes: Sequence[int], strides: Sequence[int]) -> np.ndarray:
    """The elements an access pattern visits, in order, by brute force."""
    index = np.indices(tuple(sizes)).reshape(len(sizes), -1)
    return offset + np.asarray(strides) @ index


@pytest.mark.parametrize("offset, sizes, strides, repeat", [
    (0, [96], [1], 0),
    (7, [20], [1], 0),
    (0, [8, 12], [12, 1], 0),
    (13, [3, 5], [12, 1], 0),  # (a block of a matrix)
    (0, [12, 8], [1, 12], 0),  # (its transpose)
    (4, [3, 8], [0, 1], 2),  # (repeated reads: the task's runs)
    (1, [1, 4, 6], [96, 6, 1], 0),
    (0, [5, 2, 8], [0, 8, 1], 4),
    (2, [3, 2, 2, 4], [32, 12, 6, 1], 2),
    (0, [2, 1, 3, 4], [0, 0, 4, 1], 1),
])
def test_fill_walks_the_pattern(offset: int, sizes: list[int], strides: list[int], repeat: int) -> None:
    tap = TAP((8, 12), offset, sizes, strides)
    want = walk(offset, sizes, strides)
    np.testing.assert_array_equal(walk(tap.offset, tap.sizes, tap.strides), want)
    _, ops = sequence(lambda a, src, dst: src.fill(a, tap))
    configure = ops[0]
    assert isinstance(configure, M.Configure)
    (bd,) = configure.bds
    assert bd.sizes is not None and bd.strides is not None and len(bd.sizes) == 4 and configure.repeat == repeat
    # the BD's inner three dimensions are one run of ``length`` elements, the outermost steps it from run to run
    run = walk(bd.offset, bd.sizes[1:], bd.strides[1:])
    got = np.concatenate([run + i * bd.strides[0] for i in range(configure.repeat + 1)])
    assert bd.length == run.size
    np.testing.assert_array_equal(got, want)


def test_full_pattern() -> None:
    tap = TAP.full((2, 3, 4))
    np.testing.assert_array_equal(walk(tap.offset, tap.sizes, tap.strides), np.arange(24))
    assert tap.pad([[0, 0]] * 3) is tap
    padded = tap.pad([[1, 0], [0, 2], [3, 1]])
    assert padded.padded_sizes == (3, 5, 8) and padded.sizes == tap.sizes and tap.padding is None


@pytest.mark.parametrize("use, error, match", [
    (lambda: TAP((8,), 0, [], []), ValueError, "not an access pattern"),
    (lambda: TAP((8,), 0, [2, 4], [4]), ValueError, "not an access pattern"),
    (lambda: TAP((8,), 0, [0], [1]), ValueError, "not an access pattern"),
    (lambda: TAP((8,), 0, [8], [-1]), ValueError, "not an access pattern"),
    (lambda: TAP((8,), 8, [1], [1]), ValueError, "outside a tensor"),
    (lambda: TAP((8, 0), 0, [1], [1]), ValueError, "outside a tensor"),
    (lambda: TAP.full((8,)).pad([[1, 1], [0, 0]]), ValueError, "padding"),
    (lambda: TAP.full((8,)).pad([[-1, 0]]), ValueError, "padding"),
    (lambda: sequence(lambda a, src, dst: src.fill(a, TAP.full((96,)).pad([[0, 4]]))), ValueError, "cannot pad"),
    (lambda: sequence(lambda a, src, dst: src.fill(a, TAP((96,), 0, [2] * 5, [1] * 5))), NotImplementedError,
     "5 dimensions"),
    (lambda: sequence(lambda a, src, dst: dst.fill(a)), ValueError, "needs a producer's handle"),
    (lambda: sequence(lambda a, src, dst: src.drain(a)), ValueError, "needs a consumer's handle"),
    (lambda: sequence(lambda a, src, dst: src.fill(a, group=TaskGroup())), ValueError, "were not finished"),
])
def test_misuse(use: Callable[[], object], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        use()


def test_tasks_without_a_group_end_with_the_sequence() -> None:
    def body(a: RuntimeData, src: ObjectFifoHandle, dst: ObjectFifoHandle) -> None:
        src.fill(a)
        dst.drain(a, wait=True)

    _, ops = sequence(body)
    assert [type(op) for op in ops[:4]] == [M.Configure, M.Start, M.Configure, M.Start]
    assert [(c.end, c.token, c.bds[0].arg) for c in ops[:4] if isinstance(c, M.Configure)] == [
        ("in__prod__dma", False, 0), ("out__cons__dma", True, 0)]
    assert ops[4:] == [M.Await(1), M.Free(1), M.Free(0)]  # (awaited, then every BD freed)


def test_groups_and_parameters() -> None:
    off, length, runs = (ScratchpadParameter(n, np.int32) for n in ("off", "len", "runs"))

    def body(a: RuntimeData, src: ObjectFifoHandle, dst: ObjectFifoHandle) -> None:
        first, second = TaskGroup(), TaskGroup()
        src.fill(a, TAP((96,), 8, [16], [1]), group=first, offset_parameter=off, length_parameter=length,
                 length_unit=4, packet=5)
        dst.drain(a, TAP((96,), 0, [3, 32], [0, 1]), group=second, wait=True, repeat_parameter=runs)
        first.finish()
        sync_parameters()
        sync_parameters()
        second.finish()
        second.finish()

    module, ops = sequence(body)
    fill = M.SeqBd(0, None, T, 8, 0, [1, 1, 1, 16], [0, 0, 0, 1], "off", "len", 4, (0, 5))
    drain = M.SeqBd(0, None, T, 0, 32, [3, 1, 1, 32], [0, 0, 0, 1])
    assert M.diff(ops, [M.Configure(0, "in__prod__dma", [fill]), M.Start(0),
                        M.Configure(1, "out__cons__dma", [drain], True, 2), M.Start(1, "runs"), M.Free(0),
                        M.SyncParams(), M.Await(1), M.Free(1)]) == []
    assert module.params == [M.Param("off", "i32"), M.Param("len", "i32"), M.Param("runs", "i32")]


def test_memory_tile_task() -> None:
    mem = Tile(0, 1)
    flow = Flow(mem, Tile(0, 0), name="x")
    buf = Buffer(T, name="table", tile=mem)
    empty, full = Lock(mem, name="empty", init=1), Lock(mem, name="full")

    def body(a: RuntimeData) -> None:
        bds = [Bd(buf, TAP((96,), 8, [2, 4], [8, 1]), acquire=empty), Bd(buf, release=full, iteration=(3, 8))]
        task = flow.source.task(*bds, runs=3, wait=True)
        task.start()
        flow.drain(a, wait=True)
        task.await_()
        task.free()

    rt = Runtime(body, [T])
    rt.add_flow(flow)
    d = Program(rt).resolve_program().devices[0]
    first = M.SeqBd(None, "table", T, 8, 8, [2, 4], [8, 1], acquire=("empty", 1, True), next=1)
    second = M.SeqBd(None, "table", T, 0, 96, release=("full", 1), iteration=(3, 8, 0))
    ops = d.sequences[0].body
    assert M.diff(ops[:2], [M.Configure(0, "x_src", [first, second], True, 2), M.Start(0)]) == []
    assert isinstance(ops[2], M.Configure) and (ops[2].id, ops[2].end) == (1, "x_dst")
    assert ops[3:] == [M.Start(1), M.Await(0), M.Free(0), M.Await(1), M.Free(1)]
    # what only the tasks name is declared
    assert [b.name for b in d.buffers] == ["table"] and [k.name for k in d.locks] == ["empty", "full"]
    assert d.tiles == [(0, 0), (0, 1)]


def test_register_operations() -> None:
    def body() -> None:
        registers.npu_write32(0x100, 1, column=2, row=3)
        registers.npu_maskwrite32(0x104, 2, 3, column=2, row=3)
        registers.npu_maskpoll(0x108, 4, 5, column=2, row=3)
        registers.npu_sync(M.MM2S, 1, column=2, row=0)

    d = Program(Runtime(body, [])).resolve_program().devices[0]
    assert d.sequences[0].body == [M.Write32(0x100, 1, 2, 3), M.MaskWrite32(0x104, 2, 3, 2, 3),
                                   M.MaskPoll(0x108, 4, 5, 2, 3), M.Sync((2, 0), M.MM2S, 1)]

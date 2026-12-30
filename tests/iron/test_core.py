"""The front end (``artlite.iron``) on a core's side: what a worker's function records in the model, the i32 values it
computes, and what misuse raises (host only, no NPU)."""

import operator
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from ml_dtypes import bfloat16

from artlite.array import cores, lower
from artlite.array import model as M
from artlite.iron import (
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
    arith,
    registers,
    sync_parameters,
)
from artlite.iron.controlflow import else_, forever_, if_, range_
from artlite.iron.device import Tile
from artlite.iron.types import array

T = array((16,), np.int32)


def program(core_fn: Callable[..., None], *, extra: tuple[object, ...] = ()) -> Program:
    """A shim fill, one worker of ``core_fn(in, out, *extra)``, a drain."""
    inp, out = ObjectFifo(T, name="in", depth=4), ObjectFifo(T, name="out", depth=4)
    worker = Worker(core_fn, [inp.cons(), out.prod(), *extra], tile=Tile(0, 2))
    source, sink = inp.prod(tile=Tile(0, 0)), out.cons(tile=Tile(0, 0))

    def seq(a: RuntimeData, b: RuntimeData, src: ObjectFifoHandle, dst: ObjectFifoHandle) -> None:
        src.fill(a)
        dst.drain(b, wait=True)

    return Program(Runtime(seq, [T, T, source, sink]), [worker])


def small() -> Program:
    table = Buffer(array((4,), np.int32), name="table", initial_value=np.array([3, 1, 4, 1], np.int32))
    n, kernel = ScratchpadParameter("n", np.int32), Kernel("k", [T, T, np.int32])

    def core(inp: ObjectFifoHandle, out: ObjectFifoHandle, k: Kernel, tab: Buffer, count: ScratchpadParameter) -> None:
        for j in range_(count.read()):
            x, y = inp.acquire(1), out.acquire(1)
            with if_(arith.eq(j, tab[1])):
                k(x, y, j + 2)
            inp.release(1)
            out.release(1)

    return program(core, extra=(kernel, table, n))


def test_small_program() -> None:
    module = small().resolve_program()
    (d,) = module.devices
    loop = [M.Acquire("in__cons", ["%3"]), M.Acquire("out__prod", ["%4"]), M.Let("%5", "load", ["@table", 1]),
            M.Let("%6", "eq", ["%2", "%5"]), M.If("%6", [M.Let("%7", "add", ["%2", 2]),
                                                       M.Call("k", ["%3", "%4", "%7"])]),
            M.Release("in__cons", 1), M.Release("out__prod", 1)]
    assert M.diff(d.cores[0].body, [M.Forever([M.ReadParam("%1", "n"), M.For("%2", 0, "%1", 1, loop)])]) == []
    # a pool per core end, one object more than the core holds; the runtime's ends have none
    assert [(p.name, p.tile, p.depth) for p in d.pools] == [("in__cons__pool", (0, 2), 2),
                                                            ("out__prod__pool", (0, 2), 2)]
    assert [(e.name, e.role, e.pool) for e in d.core_ends] == [("in__cons", "drain", "in__cons__pool"),
                                                               ("out__prod", "fill", "out__prod__pool")]
    assert [(e.name, e.role) for e in d.dma_ends] == [("in__cons__dma", "fill"), ("out__prod__dma", "drain")]
    assert [(e.name, e.tile) for e in d.route_ends] == [("in__prod__dma", (0, 0)), ("out__cons__dma", (0, 0))]
    assert [(r.source, r.dests) for r in d.routes] == [("in__prod__dma", ["in__cons__dma"]),
                                                       ("out__prod__dma", ["out__cons__dma"])]
    assert d.functions == {"k": [T, T, "i32"]} and d.tiles == [(0, 0), (0, 2)]
    assert [(b.name, b.tile, b.init) for b in d.buffers] == [("table", (0, 2), [3, 1, 4, 1])]
    assert module.params == [M.Param("n", "i32")]
    cores.source(lower.lower(module))


def test_recording_again_and_in_two_threads() -> None:
    design = small()
    assert M.dumps(design.resolve_program()) == M.dumps(design.resolve_program())

    def build(n: int, barrier: threading.Barrier | None) -> str:
        """``barrier``: both threads are in the middle of their core's recording, and then of their sequence's."""

        def meet() -> None:
            if barrier:
                barrier.wait()

        def core(inp: ObjectFifoHandle, out: ObjectFifoHandle) -> None:
            for i in range_(n):
                meet()
                inp.acquire(1)
                _ = i * n
                inp.release(1)

        def seq(a: RuntimeData, src: ObjectFifoHandle, dst: ObjectFifoHandle) -> None:
            for _ in range(n):
                src.fill(a)
                meet()

        inp, out = ObjectFifo(T, name="in"), ObjectFifo(T, name="out")
        worker = Worker(core, [inp.cons(), out.prod()], tile=Tile(0, 2))
        ends = [inp.prod(tile=Tile(0, 0)), out.cons(tile=Tile(0, 0))]
        return M.dumps(Program(Runtime(seq, [T, *ends]), [worker]).resolve_program())

    alone = [build(3, None), build(3, None), build(4, None)]
    assert alone[0] == alone[1] != alone[2]
    barrier = threading.Barrier(2, timeout=10)
    # (the same number of sequence waits in both, so that the barrier is never left with one thread)
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(build, (3, 3), (barrier, barrier))) == [alone[0]] * 2


# --- values -----------------------------------------------------------------------------------------------------------

EVAL = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "and": operator.and_, "shr": operator.rshift,
        "lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge, "eq": operator.eq,
        "ne": operator.ne, "max": max, "min": min, "select": lambda c, a, b: a if c else b}


def run(body: list[M.Statement], env: dict[str, int], calls: list[list[int]]) -> None:
    """A tiny interpreter of a core's loops, branches and values: the arguments of each kernel call."""

    def value(v: int | str) -> int:
        return env[v] if isinstance(v, str) else v

    for s in body:
        if isinstance(s, M.For):
            for i in range(value(s.start), value(s.stop), value(s.step)):
                env[s.var] = i
                run(s.body, env, calls)
        elif isinstance(s, M.If):
            run(s.then if value(s.cond) else s.orelse, env, calls)
        elif isinstance(s, M.Let):
            env[s.var] = int(EVAL[s.op](*map(value, s.args)))
        else:
            assert isinstance(s, M.Call)
            calls.append([value(a) for a in s.args])


def recorded_calls(core_fn: Callable[[Kernel], None]) -> list[list[int]]:
    kernel = Kernel("k", [])
    design = Program(Runtime(lambda: None, []), [Worker(core_fn, [kernel], tile=Tile(0, 2), while_true=False)])
    calls: list[list[int]] = []
    run(design.resolve_program().devices[0].cores[0].body, {}, calls)
    return calls


# (of a core's value, the same of a Python int where the operators alone do not say it)
EXPRESSIONS = [
    lambda i: i + 3, lambda i: 3 + i, lambda i: 0 + i, lambda i: i - 5, lambda i: i - 0, lambda i: 10 - i,
    lambda i: 0 - i, lambda i: i * 7, lambda i: 7 * i, lambda i: i * 0, lambda i: i * 1, lambda i: i // 1,
    lambda i: i // 4, lambda i: i >> 1, lambda i: i & 5, lambda i: 5 & i, lambda i: i < 3, lambda i: 3 < i,
    lambda i: i <= 3, lambda i: i > 3, lambda i: i >= 3, lambda i: (i - 2) // 2 + i * i]
ARITH = [(lambda i: arith.eq(i, 3), lambda i: i == 3), (lambda i: arith.ne(i, 3), lambda i: i != 3),
         (lambda i: arith.maximum(2, i), lambda i: max(2, i)), (lambda i: arith.minimum(i, 2), lambda i: min(i, 2)),
         (lambda i: arith.select(i > 0, i, 9), lambda i: i if i > 0 else 9)]


def test_values_compute_what_python_does() -> None:
    both = [(f, f) for f in EXPRESSIONS] + ARITH

    def core(k: Kernel) -> None:
        for i in range_(-3, 9, 2):
            k(*(recorded(i) for recorded, _ in both))

    assert recorded_calls(core) == [[int(plain(i)) for _, plain in both] for i in range(-3, 9, 2)]


def test_nested_loops_and_branches() -> None:
    def core(k: Kernel) -> None:
        for i in range_(3):
            for j in range_(i, i + 4):
                with if_(arith.eq(j & 1, 0)) as branch:
                    k(i, j)
                with else_(branch):
                    k(j, i)
            k(i, -1)

    want = [call for i in range(3)
            for call in [*([i, j] if j % 2 == 0 else [j, i] for j in range(i, i + 4)), [i, -1]]]
    assert recorded_calls(core) == want


@pytest.mark.parametrize("use, error, match", [
    (bool, TypeError, "controlflow.if_"),
    (lambda i: i == 1, TypeError, "arith.eq"),
    (lambda i: 1 == i, TypeError, "arith.eq"),
    (lambda i: i != 1, TypeError, "arith.eq"),
    (lambda i: range(i), TypeError, "not known here"),
    (lambda i: i // 3, NotImplementedError, "not a power of two"),
    (lambda i: i + 0.5, TypeError, "not an operand"),
])
def test_value_has_no_python_value(use: Callable[..., object], error: type[Exception], match: str) -> None:
    def core(k: Kernel) -> None:
        for i in range_(4):
            use(i)

    with pytest.raises(error, match=match):
        recorded_calls(core)


# --- misuse -----------------------------------------------------------------------------------------------------------


def outside_handle() -> ObjectFifoHandle:
    return ObjectFifo(T, name="f").cons()


CORE, SEQUENCE = "outside a core's function", "outside a runtime sequence"


@pytest.mark.parametrize("op, match", [
    (lambda: next(range_(2)), CORE), (lambda: next(forever_()), CORE), (lambda: Kernel("k", [])(), CORE),
    (lambda: ScratchpadParameter("p", np.int32).read(), CORE), (lambda: Buffer(T, name="b")[0], CORE),
    (lambda: outside_handle().acquire(1), CORE), (lambda: outside_handle().release(1), CORE),
    (lambda: ObjectFifo(T, name="f").prod().fill(RuntimeData(0, T)), SEQUENCE),
    (lambda: outside_handle().drain(RuntimeData(0, T)), SEQUENCE), (TaskGroup, SEQUENCE), (sync_parameters, SEQUENCE),
    (lambda: registers.npu_write32(0, 0, column=0, row=2), SEQUENCE)])
def test_operation_outside_its_recording(op: Callable[[], object], match: str) -> None:
    with pytest.raises(RuntimeError, match=match):
        op()


def test_a_failed_recording_ends() -> None:
    def fail(*_: object) -> None:
        raise OSError("boom")

    with pytest.raises(OSError, match="boom"):
        Program(Runtime(lambda: None, []), [Worker(fail, tile=Tile(0, 2))]).resolve_program()
    with pytest.raises(OSError, match="boom"):
        Program(Runtime(fail, [])).resolve_program()
    with pytest.raises(RuntimeError, match=CORE):
        next(range_(2))
    with pytest.raises(RuntimeError, match=SEQUENCE):
        sync_parameters()


def built(body: Callable[[ObjectFifoHandle, ObjectFifoHandle, Kernel, Buffer], None], *,
          kernel: Kernel | None = None) -> None:
    """``body`` once in a core of the kernel ``k(T, i32)`` and a buffer, through the builder to the cores' C++."""

    def core(inp: ObjectFifoHandle, out: ObjectFifoHandle, buf: Buffer, *k: Kernel) -> None:
        body(inp, out, k[0] if k else Kernel("k", []), buf)

    extra = (Buffer(T, name="b"), kernel or Kernel("k", [T, np.int32]))
    cores.source(lower.lower(program(core, extra=extra).resolve_program()))


@pytest.mark.parametrize("body, match", [
    (lambda i, o, k, b: i.acquire(5), "acquire of 5 objects, depth 4"),
    (lambda i, o, k, b: i.acquire(0), "acquire of 0 objects"),
    (lambda i, o, k, b: i.release(5), "release of 5 objects, depth 4"),
    (lambda i, o, k, b: i.release(0), "release of 0 objects"),
    (lambda i, o, k, b: i.release(1), "releases 1 of in__cons, holds 0"),
    (lambda i, o, k, b: [i.acquire(1), i.release(2)], "releases 2 of in__cons, holds 1"),
    (lambda i, o, k, b: [i.acquire(1) for _ in range_(2)], "changes what the core holds"),
    (lambda i, o, k, b: k(b), "call of k with 1 arguments"),
    (lambda i, o, k, b: k(b, 1, 2), "call of k with 3 arguments"),
    (lambda i, o, k, b: k(5, 1), "the constant 5 as a ptr"),
    (lambda i, o, k, b: k(b, b), "the buffer @b as a i32"),
    (lambda i, o, k, b: Kernel("other", [T])(b), "call of other .* declared: None"),
])
def test_misuse_in_a_core(body: Callable[..., None], match: str) -> None:
    with pytest.raises((ValueError, NotImplementedError), match=match):
        built(body)


@pytest.mark.parametrize("declared", [array((16,), bfloat16), array((64,), np.int32)])
def test_kernel_argument_type(declared: M.MemType) -> None:
    with pytest.raises((TypeError, ValueError), match="argument"):
        built(lambda i, o, k, b: k(b, 1), kernel=Kernel("k", [declared, np.int32]))


def test_kernel_with_two_signatures() -> None:
    one, other = Kernel("k", [T]), Kernel("k", [np.int32])
    with pytest.raises(ValueError, match="two signatures"):
        program(lambda *_: None, extra=(one, other)).resolve_program()

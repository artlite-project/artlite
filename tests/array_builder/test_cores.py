"""``array.cores``: the C++ of the cores' control code, run on the host with stand-ins for the lock instructions and a
kernel; what ``cores.source`` and ``lower`` refuse in a core's body; a two-core design through ``array.build`` with
Peano (no NPU)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from artlite.array import build, cores, link, lower
from artlite.array import model as M
from artlite.elf_parser import parse_elf
from artlite.iron import ObjectFifo, ObjectFifoHandle, Program, Runtime, RuntimeData, Worker
from artlite.iron.device import Tile
from artlite.iron.types import array
from artlite.operators import toolchain

CORE = (0, 2)
I32 = M.MemType((4,), "i32")
KERNEL = {"k": [I32, "i32"]}
TAKE, GIVE = 49, 48  # (a consumer's locks as its core numbers them: filled (id 1), free (id 0) of its own tile)

HEADER = """#include <stdint.h>
#include <stdio.h>
static void acquire_greater_equal(int32_t lock, int32_t n) { printf("A %d %d\\n", lock, n); }
static void acquire_equal(int32_t lock, int32_t n) { printf("E %d %d\\n", lock, n); }
static void release(int32_t lock, int32_t n) { printf("R %d %d\\n", lock, n); }
"""


def consumer(body: list[M.Statement], *, buffers: int = 2, tile: M.Tile = CORE, name: str = "e",
             prefix: str = "x") -> tuple[M.Core, M.Port, list[M.Buffer], list[M.Lock]]:
    """A core that drains the FIFO end ``name`` of ``buffers`` buffers in its own memory."""
    bufs = [M.Buffer(f"{prefix}{i}", tile, I32) for i in range(buffers)]
    locks = [M.Lock(f"{name}_free", tile, buffers, 0), M.Lock(f"{name}_filled", tile, 0, 1)]
    port = M.Port(name, tile, [b.name for b in bufs], f"{name}_filled", f"{name}_free")
    return M.Core(tile, body), port, bufs, locks


def one_core(body: list[M.Statement], *, buffers: int = 2) -> M.Device:
    core, port, bufs, locks = consumer(body, buffers=buffers)
    return M.Device("main", cores=[core], ports=[port], buffers=bufs, locks=locks, functions=dict(KERNEL))


def run(d: M.Device, tmp_path: Path, words: dict[str, int]) -> list[str]:
    """The log of the core on CORE: its lock instructions and its calls of ``k(buffer, n)`` as "k <the buffer's first
    word> <n>". ``words``: the first word per buffer."""
    host = shutil.which("g++") or shutil.which("clang++")
    if host is None:
        pytest.skip("no host C++ compiler")
    program = cores.source(M.Module([d]))
    data = "".join(f"int32_t {s}[4] = {{{words.get(b, 0)}}};\n" for s, b in program.symbols["main", CORE].items())
    (tmp_path / "aie2pintrin.h").write_text(HEADER)
    (tmp_path / "run.cc").write_text(
        program.text + 'extern "C" {\n' + data + 'void k(void *p, int32_t n) { printf("k %d %d\\n", *(int32_t *)p, n); }'
        + "\n}\nint main() { " + program.function["main", CORE] + "(); }\n")
    subprocess.run([host, "-std=c++20", "-w", "-I.", "run.cc", "-o", "run"], cwd=tmp_path, check=True)
    return subprocess.run([tmp_path / "run"], capture_output=True, text=True, check=True).stdout.splitlines()


def acquire(*names: str) -> M.Acquire:
    return M.Acquire("e", list(names))


@pytest.mark.parametrize("passes", [3, 4])
def test_buffers_rotate_through_a_loop(tmp_path: Path, passes: int) -> None:
    """The end's buffers in turn, in the loop and after it, whether or not the passes are a multiple of them."""
    body: list[M.Statement] = [
        M.For("%i", 0, passes, 1, [acquire("%a"), M.Call("k", ["%a", "%i"]), M.Release("e")]),
        acquire("%b"), M.Call("k", ["%b", 9])]
    log = run(one_core(body), tmp_path, {"x0": 10, "x1": 11})
    calls = [(10 + i % 2, i) for i in range(passes)]
    assert log == [line for x, i in calls for line in (f"A {TAKE} 1", f"k {x} {i}", f"R {GIVE} 1")] + [
        f"A {TAKE} 1", f"k {10 + passes % 2} 9"]


def test_held_objects_are_not_acquired_again(tmp_path: Path) -> None:
    """A window of two over three buffers: each acquire asks for what the core does not hold, a release of two moves the
    window on by two."""
    body: list[M.Statement] = [
        acquire("%a", "%b"), M.Call("k", ["%a", 0]), M.Call("k", ["%b", 1]), M.Release("e"),
        acquire("%c", "%d"), M.Call("k", ["%c", 2]), M.Call("k", ["%d", 3]), M.Release("e", 2),
        acquire("%e", "%f"), M.Call("k", ["%e", 4]), M.Call("k", ["%f", 5])]
    assert run(one_core(body, buffers=3), tmp_path, {"x0": 10, "x1": 11, "x2": 12}) == [
        f"A {TAKE} 2", "k 10 0", "k 11 1", f"R {GIVE} 1",
        f"A {TAKE} 1", "k 11 2", "k 12 3", f"R {GIVE} 2",
        f"A {TAKE} 2", "k 10 4", "k 11 5"]


def test_object_held_across_a_loop_with_branches(tmp_path: Path) -> None:
    """One object held from before the loop, a second taken and the oldest given in each pass, on either side of a
    branch: the window moves through the ring of three."""
    step = [acquire("%p", "%q"), M.Call("k", ["%p", 0]), M.Call("k", ["%q", 1]), M.Release("e")]
    other = [acquire("%r", "%s"), M.Call("k", ["%r", 2]), M.Call("k", ["%s", 3]), M.Release("e")]
    body: list[M.Statement] = [acquire("%a"), M.For("%i", 0, 4, 1, [M.Let("%odd", "and", ["%i", 1]),
                                                                    M.If("%odd", step, other)])]
    log = run(one_core(body, buffers=3), tmp_path, {"x0": 10, "x1": 11, "x2": 12})
    assert [x for x in log if x.startswith("k")] == [
        "k 10 2", "k 11 3", "k 11 0", "k 12 1", "k 12 2", "k 10 3", "k 10 0", "k 11 1"]
    assert [x for x in log if x[0] in "AR"] == [f"A {TAKE} 1"] * 2 + [f"R {GIVE} 1", f"A {TAKE} 1"] * 3 + [
        f"R {GIVE} 1"]


@pytest.mark.parametrize("unroll", [True, False])
def test_unroll_by_the_ring(unroll: bool) -> None:
    """A loop of a constant count is unrolled by the ring of its end, where the count is a multiple of it."""
    def text(passes: int) -> str:
        loop = M.For("%i", 0, passes, 1, [acquire("%a"), M.Call("k", ["%a", "%i"]), M.Release("e")], unroll=unroll)
        return cores.source(M.Module([one_core([loop], buffers=3)])).text

    assert ("unroll_count(3)" in text(6)) == unroll and "unroll_count" not in text(4)
    assert ("unroll(disable)" in text(6)) != unroll


@pytest.mark.parametrize(("hardware", "call", "hint"), [(False, False, True), (True, False, False),
                                                        (False, True, False)])
def test_hardware_loops(hardware: bool, call: bool, hint: bool) -> None:
    """A loop without calls is a branch loop unless the design asks otherwise."""
    inner: list[M.Statement] = [M.Call("k", ["@x0", 0])] if call else [acquire("%a"), M.Release("e")]
    core = one_core([M.For("%i", 0, 8, 1, inner, hardware=hardware)])
    assert ("  BRANCH_LOOP\n" in cores.source(M.Module([core])).text) == hint


def test_operations_on_values(tmp_path: Path) -> None:
    """Values wrap around at 32 bits; comparisons, shifts and extrema are signed."""
    cases: list[tuple[str, list[int | str], int]] = [
        ("add", [0x7FFFFFFF, 1], -(1 << 31)), ("sub", [0, 8], -8), ("mul", [0x10000, 0x10000], 0), ("and", [13, 6], 4),
        ("eq", [3, 3], 1), ("ne", [3, 3], 0), ("select", [0, 5, 6], 6), ("lt", [-1, 0], 1), ("le", [1, 0], 0),
        ("gt", [-1, 0], 0), ("ge", [0, 0], 1), ("max", [-8, 3], 3), ("min", [-8, 3], -8), ("shr", [-8, 1], -4)]
    body: list[M.Statement] = []
    for i, (op, args, _) in enumerate(cases):
        body += [M.Let(f"%{i}", op, args), M.Call("k", ["@x0", f"%{i}"])]
    assert {c[0] for c in cases} == set(cores.OPERATIONS)
    assert run(one_core(body), tmp_path, {"x0": 7}) == [f"k 7 {expected}" for *_, expected in cases]


def test_parameter_is_read_behind_its_lock(tmp_path: Path) -> None:
    """``lower``'s form of a parameter's read: the core waits for the sequence's lock, then loads word 0 of its buffer,
    which is the value times 4."""
    body: list[M.Statement] = [M.ReadParam("%n", "n"), M.Call("k", ["@buf", "%n"])]
    split = M.Device("main", tiles=[CORE], buffers=[M.Buffer("buf", CORE, I32)], functions=dict(KERNEL),
                     cores=[M.Core(CORE, body)])
    (d,) = lower.lower(M.Module([split], [M.Param("n")])).devices
    assert run(d, tmp_path, {"buf": 7, "__param_n_0_2": 40}) == ["E 48 1", "k 7 10"]


# --- locks of neighbours ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("owner", "base", "memory"), [
    ((1, 3), 48, 0x70000),  # (its own)
    ((1, 2), 0, 0x40000),  # (south)
    ((0, 3), 16, 0x50000),  # (west)
    ((1, 4), 32, 0x60000),  # (north)
])
def test_neighbours(owner: M.Tile, base: int, memory: int) -> None:
    """A core numbers a neighbour's lock and addresses its memory by the same side."""
    core = (1, 3)
    assert cores.lock_id(core, M.Lock("k", owner, id=5)) == base + 5
    assert link.buffer_address(core, M.Buffer("b", owner, I32, address=0x400)) == memory + 0x400


@pytest.mark.parametrize(("core", "owner"), [((1, 3), (2, 3)), ((1, 3), (2, 4)), ((1, 3), (1, 5)),
                                             ((1, 2), (1, 1))])
def test_unreachable(core: M.Tile, owner: M.Tile) -> None:
    """East, a diagonal, two rows up, the memory tile below the first core."""
    with pytest.raises(NotImplementedError, match="not reachable"):
        cores.lock_id(core, M.Lock("k", owner, id=0))
    with pytest.raises(NotImplementedError, match="not reachable"):
        link.buffer_address(core, M.Buffer("b", owner, I32, address=0))


@pytest.mark.parametrize("ident", [None, -1, 16])
def test_lock_without_a_core_id(ident: int | None) -> None:
    with pytest.raises(NotImplementedError, match="lock k: id"):
        cores.lock_id(CORE, M.Lock("k", CORE, id=ident))


# --- sharing ----------------------------------------------------------------------------------------------------------


def two_cores(*, second: M.Tile = (0, 3), compact: bool = False, ident: int = 1,
              device: str = "main") -> cores.Program:
    body = [acquire("%a"), M.Call("k", ["%a", 1]), M.Release("e")]
    a = consumer(body)
    b = consumer([M.Acquire("f", ["%a"]), M.Call("k", ["%a", 1]), M.Release("f")], tile=second, name="f", prefix="y")
    b[0].compact, b[3][1].id = compact, ident
    return cores.source(M.Module([M.Device(device, cores=[a[0], b[0]], ports=[a[1], b[1]], buffers=a[2] + b[2],
                                           locks=a[3] + b[3], functions=dict(KERNEL))]))


def test_equal_cores_share_a_function() -> None:
    """Cores whose code differs only in their buffers' and ends' names have one function, each its own symbols."""
    p = two_cores()
    assert p.function == {("main", (0, 2)): "core_0_2", ("main", (0, 3)): "core_0_2"}
    assert p.symbols["main", (0, 2)] == {"b0": "x0", "b1": "x1"}
    assert p.symbols["main", (0, 3)] == {"b0": "y0", "b1": "y1"}
    assert p.text.count("void core_") == 1


@pytest.mark.parametrize("kw", [{"compact": True}, {"ident": 2}], ids=["compact", "other-lock"])
def test_different_cores_do_not_share(kw: dict[str, int]) -> None:
    p = two_cores(**kw)
    assert p.function["main", (0, 3)] == "core_0_3" and p.text.count("void core_") == 2
    assert ("[[clang::minsize]] void core_0_3" in p.text) == ("compact" in kw)


def test_functions_of_a_fused_device_are_named_after_it() -> None:
    assert set(two_cores(device="lib").function.values()) == {"lib_core_0_2"}


# --- refused bodies ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("body", "error", "match"), [
    ([acquire("%a", "%b", "%c")], ValueError, "3 objects of e, which has 2"),
    ([acquire("%a"), M.Let("%c", "eq", [0, 0]), M.If("%c", [M.Release("e")])], ValueError,
     "a branch that leaves other objects held"),
    ([M.For("%i", 0, 4, 1, [acquire("%a")])], ValueError, "a loop whose passes leave other objects held"),
    ([M.For("%i", 0, 4, 0, [])], NotImplementedError, "a loop with step 0"),
    ([M.Call("k", ["@x0"])], ValueError, "call of k with 1 arguments"),
    ([M.Call("other", [])], ValueError, "call of other"),
    ([M.Call("k", ["@nowhere", 0])], ValueError, "no buffer nowhere"),
    ([M.Call("k", [0, 0])], NotImplementedError, "the constant 0 as a ptr"),
    ([M.UseLock("e_free", "take")], NotImplementedError, "lock action take"),
])
def test_refused_body(body: list[M.Statement], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        cores.source(M.Module([one_core(body)]))


def test_refused_load_of_half_words() -> None:
    d = one_core([M.Let("%v", "load", ["@h", 0])])
    d.buffers.append(M.Buffer("h", CORE, M.MemType((4,), "i16")))
    with pytest.raises(NotImplementedError, match="not 32 bits"):
        cores.source(M.Module([d]))


def test_refused_kernel_of_two_signatures() -> None:
    a, b = one_core([M.Call("k", ["@x0", 0])]), one_core([M.Call("k", ["@x0"])])
    types: list[M.MemType | str] = [I32]
    b.name, b.functions = "other", {"k": types}
    with pytest.raises(NotImplementedError, match="kernel k with two signatures"):
        cores.source(M.Module([a, b]))


@pytest.mark.parametrize(("body", "match"), [
    ([M.Release("e")], "releases 1 of e, holds 0"),
    ([acquire("%a"), M.Release("e", 2)], "releases 2 of e, holds 1"),
    ([acquire("%a", "%b"), acquire("%c")], "acquires 1 of e, holds 2"),
    ([M.Forever([acquire("%a")])], "changes what the core holds"),
    ([acquire("%a"), M.For("%i", 0, 4, 1, [M.Release("e")])], "changes what the core holds"),
    ([M.For("%i", 0, 4, 1, [M.For("%j", 0, 4, 1, [acquire("%a")]), M.Release("e")])], "changes what the core holds"),
    ([acquire("%a"), M.If("%c", [], [M.Release("e")])], "changes what the core holds"),
])
def test_lower_refuses_unbalanced_holds(body: list[M.Statement], match: str) -> None:
    d = M.Device("main", tiles=[CORE], cores=[M.Core(CORE, body)])
    with pytest.raises(ValueError, match=match):
        lower.lower(M.Module([d]))


# --- with Peano -------------------------------------------------------------------------------------------------------


def _relay_design() -> str:
    """Two cores, one above the other, that pass objects from the shim and back to it."""
    t = array((16,), np.int32)
    inp, mid, out = (ObjectFifo(t, name=n, depth=2) for n in ("in", "mid", "out"))

    def relay(src: ObjectFifoHandle, dst: ObjectFifoHandle) -> None:
        src.acquire(1)
        dst.acquire(1)
        src.release(1)
        dst.release(1)

    def sequence(x: RuntimeData, y: RuntimeData, fill: ObjectFifoHandle, drain: ObjectFifoHandle) -> None:
        fill.fill(x)
        drain.drain(y, wait=True)

    workers = [Worker(relay, [inp.cons(), mid.prod()], tile=Tile(0, 2)),
               Worker(relay, [mid.cons(), out.prod()], tile=Tile(0, 3))]
    rt = Runtime(sequence, [t, t, inp.prod(tile=Tile(0, 0)), out.cons(tile=Tile(0, 0))])
    return M.dumps(Program(rt, workers).resolve_program())


def _built(text: str, path: Path, *, kernel_object: bool) -> dict[str, bytes]:
    """The files of a build. ``kernel_object``: the build has a ``kernel.o``, of no kernels."""
    path.mkdir()
    clang = toolchain.clangpp()

    def kernels() -> None:
        if kernel_object:
            (path / "kernel.cc").write_text("")
            toolchain.run([clang, "-c", f"--target={toolchain.AIE_TARGET}", "kernel.cc", "-o", link.KERNEL_OBJECT],
                          cwd=str(path))

    build.build(text, path=str(path), clang=clang, run=toolchain.run, kernels=kernels, fused=None)
    names = [link.CORE_SOURCE, "main.pdi", "insts.bin", *(f"cores/{p.name}" for p in (path / "cores").glob("*.elf"))]
    return {name: (path / name).read_bytes() for name in names}


def test_two_cores_build_and_build_the_same(tmp_path: Path) -> None:
    text = _relay_design()
    first = _built(text, tmp_path / "a", kernel_object=True)
    table = json.loads((tmp_path / "a" / "cores.json").read_text())["main"]
    assert set(table) == {"0_2", "0_3"}
    assert table["0_3"]["locks"] and all(0 <= k < 64 for c in table.values() for k in c["locks"])
    for core in table.values():
        sections = {s.name: s for s in parse_elf(first[f"cores/{core['program']}.elf"]).sections}
        assert sections[".text"].addr == 0 and 0 < sections[".text"].size <= 0x4000
    assert first["main.pdi"] and first["insts.bin"]
    assert _built(text, tmp_path / "b", kernel_object=True) == first


def test_design_without_kernels_builds(tmp_path: Path) -> None:
    assert _built(_relay_design(), tmp_path / "a", kernel_object=False)["main.pdi"]

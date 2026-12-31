"""``array.cores``: the C++ of the cores' control code, run on the host with stand-ins for the lock instructions and a
kernel, against the statements it was made of; what ``cores.source`` and ``lower`` refuse in a core's body; a two-core
design through ``array.build`` with Peano (no NPU)."""

import itertools
import json
import random
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from artlite.array import alloc, build, cores, link, lower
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

LINES = 400  # (of a log: an endless loop's run ends there)
HEADER = f"""#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static void log(char const *what, int32_t a, int32_t b) {{
  static int lines = 0;
  printf("%s %d %d\\n", what, a, b);
  if (++lines == {LINES}) exit(0);
}}
extern "C" void others();
static void __builtin_aie2p_acquire(int32_t lock, int32_t n) {{ log(n < 0 ? "A" : "E", lock, abs(n)); others(); }}
static void __builtin_aie2p_release(int32_t lock, int32_t n) {{ log("R", lock, n); }}
"""


def consumer(body: list[M.Statement], *, buffers: int = 2, tile: M.Tile = CORE, name: str = "e",
             prefix: str = "x") -> tuple[M.Core, M.Port, list[M.Buffer], list[M.Lock]]:
    """A core that drains the FIFO end ``name`` of ``buffers`` buffers in its own memory."""
    bufs = [M.Buffer(f"{prefix}{i}", tile, I32) for i in range(buffers)]
    locks = [M.Lock(f"{name}_free", tile, buffers, 0), M.Lock(f"{name}_filled", tile, 0, 1)]
    port = M.Port(name, tile, [b.name for b in bufs], f"{name}_filled", f"{name}_free")
    return M.Core(tile, body), port, bufs, locks


def one_core(body: list[M.Statement], *, buffers: int = 2) -> M.Device:
    """``consumer`` on CORE with a buffer ``w`` of its own."""
    core, port, bufs, locks = consumer(body, buffers=buffers)
    return M.Device("main", cores=[core], ports=[port], buffers=[*bufs, M.Buffer("w", CORE, I32)], locks=locks,
                    functions=dict(KERNEL))


def run(d: M.Device, path: Path, words: dict[str, int], *, shared: Collection[str] = ()) -> list[str]:
    """The log of the core on CORE: its lock instructions and its calls of ``k(buffer, n)`` as "k <the buffer's first
    word> <n>". ``words``: the first word per buffer; those of the buffers ``shared`` with a kernel and another core
    change with every call and acquire (``written``)."""
    host = shutil.which("g++") or shutil.which("clang++")
    if host is None:
        pytest.skip("no host C++ compiler")
    program = cores.source(M.Module([d]))
    at = "main", CORE
    data = "".join(f"int32_t {s}[4] = {{{words.get(b, 0)}}};\n" for s, b in program.symbols[at].items())
    others = "".join(f"{s}[0] = ({s}[0] + 1) & 3; " for s, b in program.symbols[at].items() if b in shared)
    text, linked = program.text, re.search(r"extern int32_t (x0.*);\n", program.text)  # (the linker's symbols)
    if linked:
        text = text.replace(linked[0], "")
    assert program.turns[at].keys() <= set(linked[1].replace("[]", "").split(", ") if linked else ())
    turns = "".join(f"#define {x} (int32_t *)((uintptr_t){a} ^ (uintptr_t){b})\n"
                    for x, (a, b) in program.turns[at].items())
    (path / "run.cc").write_text(
        HEADER + turns + text + 'extern "C" {\n' + data + f"void others() {{ {others}}}\n"
        + 'void k(void *p, int32_t n) { log("k", *(int32_t *)p, n); others(); }\n}\n'
        + "int main() { " + program.function[at] + "(); }\n")
    subprocess.run([host, "-std=c++20", "-w", "run.cc", "-o", "run"], cwd=path, check=True)
    return subprocess.run([path / "run"], capture_output=True, text=True, check=True).stdout.splitlines()


def written(words: dict[str, int], shared: Collection[str]) -> None:
    """What a kernel or, by the time that this core gets a lock, another core did to the words of ``shared``."""
    words.update({b: (words[b] + 1) & 3 for b in shared})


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


def test_window_held_already_takes_no_lock(tmp_path: Path) -> None:
    """(An acquire of 0 objects would be the lock instruction that waits for a lock at 0.)"""
    body: list[M.Statement] = [acquire("%a"), acquire("%b"), M.Call("k", ["%b", 0]), M.Release("e")]
    assert run(one_core(body), tmp_path, {"x0": 10}) == [f"A {TAKE} 1", "k 10 0", f"R {GIVE} 1"]


def _text(*body: M.Statement, buffers: int = 2) -> str:
    """The function of a core with this body."""
    text = cores.source(M.Module([one_core(list(body), buffers=buffers)])).text
    return text[text.index("void core_0_2()"):]


def test_loop_is_written_once_per_turn_of_the_ring() -> None:
    """A loop of a constant count names every buffer where the count is a multiple of its end's; else, and for a count
    known only at run time, the buffer is a variable."""
    def loop(passes: int | str) -> str:
        return _text(M.Let("%n", "load", ["@w", 0]),
                     M.For("%i", 0, passes, 1, [acquire("%a"), M.Call("k", ["%a", "%i"]), M.Release("e")]), buffers=3)

    written = loop(6)
    assert "e0" not in written and "i0 += 3" in written
    assert re.findall(r"k\((.*)\);", written) == ["b1, i0", "b2, (i0 + 1)", "b3, (i0 + 2)"]
    for passes in 4, "%n":
        assert "e0_2" in loop(passes) and loop(passes).count("k(") == 1
    assert "for (" not in loop(3) and re.findall(r"k\((.*)\);", loop(3)) == ["b1, 0", "b2, 1", "b3, 2"]


def test_loops_that_do_nothing_are_not_written() -> None:
    use: list[M.Statement] = [acquire("%a"), M.Call("k", ["%a", 7]), M.Release("e")]
    nest = M.For("%i", 0, 3, 1, [M.For("%j", 0, 1, 1, [M.For("%k", 0, 20, 2, use)])])
    assert re.findall(r"for \((.*)\) \{", _text(nest)) == ["int32_t i0 = 0; i0 < 15; ++i0"]  # (30 passes, two at a time)
    assert re.findall(r"for \((.*)\) \{", _text(M.Forever([nest]))) == [";;"]
    assert "k(" not in _text(M.For("%i", 4, 4, 1, use))
    many = M.For("%i", 0, 1 << 16, 1, [M.For("%j", 0, 1 << 16, 1, [M.Call("k", ["@w", 0])])])
    assert _text(many).count("< 65536") == 2  # (more passes than an int32_t counts)


def test_skipped_objects_need_no_variable() -> None:
    """A loop that only counts objects off: the call after it names its buffer."""
    skip: list[M.Statement] = [acquire("%a"), M.Release("e")]
    text = _text(M.For("%i", 0, 5, 1, skip), acquire("%b"), M.Call("k", ["%b", 0]))
    assert "e0" not in text and "k(b1, 0)" in text


def test_loads_wait_for_acquires_only() -> None:
    """Another core may write a word until this one gets a lock, not after this one gave its own."""
    text = _text(acquire("%a"), M.Release("e"), acquire("%b"), M.Release("e"), M.Let("%n", "load", ["@w", 0]),
                 M.Call("k", ["@w", "%n"]))
    assert re.findall(r"acquire|release|\[0\]", text) == ["acquire", "release", "acquire", "[0]", "release"]


def test_hardware_loops() -> None:
    """A loop without calls is a branch loop, and so is one that ends with it."""
    skip = M.For("%i", 0, 8, 1, [acquire("%a"), M.Release("e")])
    call = M.Call("k", ["@w", 0])
    assert _text(skip).count("BRANCH_LOOP") == 1
    assert _text(M.For("%j", 0, 8, 1, [call])).count("BRANCH_LOOP") == 0
    assert _text(M.For("%j", 0, 8, 1, [call, skip])).count("BRANCH_LOOP") == 2
    assert _text(M.For("%j", 0, 8, 1, [skip, call])).count("BRANCH_LOOP") == 1
    once = M.For("%k", 0, 1, 1, [acquire("%b"), M.Release("e")])  # (written without its loop)
    assert _text(M.For("%j", 0, 8, 1, [once, acquire("%a"), M.Release("e")])).count("BRANCH_LOOP") == 1


# --- any body ---------------------------------------------------------------------------------------------------------

ENDS = {"e": 2, "d": 2, "f": 3, "g": 4}  # (their buffers)
PROGRAMS = 200
COUNTS = 4  # (buffers n0, n1, ..: the words that count loops)


def _any_body(rng: random.Random, names: Iterator[int], values: list[str], depth: int) -> list[M.Statement]:
    """Statements that leave held what they find: objects used, skipped and held over a branch, windows, loops with
    constant bounds, loaded counts and other loops' counters, nests of loops, branches, a lock taken by hand."""
    body: list[M.Statement] = []

    def inner(*more: str) -> list[M.Statement]:
        return _any_body(rng, names, [*values, *more], depth - 1)

    def constant(var: str, inside: list[M.Statement]) -> M.For:
        start, step = rng.randint(-1, 3), rng.randint(1, 3)
        return M.For(var, start, start + step * rng.choice([0, 1, 2, 2, 3, 4, 5, 6, 6, 12]), step, inside)

    for _ in range(rng.randint(1, 3)):
        end, new, n = rng.choice(list(ENDS)), f"%{next(names)}", rng.choice([5, *values])
        load = M.Let(new, "load", [f"@n{rng.randrange(COUNTS)}", 0])
        flat, deep = ("use", "value", "skip", "window", "hand"), ("for", "nest", "count", "to", "if", "hold")
        match rng.choice(flat + deep if depth else flat):
            case "use":
                body += [M.Acquire(end, [new]), M.Call("k", [new, n]), M.Release(end)]
            case "value":
                body += [M.Let(new + "v", "and", [n, 7]), M.Acquire(end, [new]), M.Call("k", [new, new + "v"]),
                         M.Release(end)]
            case "skip":
                body += [M.Acquire(end, [new]), M.Release(end)]
            case "window":
                body += [M.Acquire(end, [new, new + "a"]), M.Call("k", [new + "a", 1]), M.Release(end),
                         M.Acquire(end, [new + "b"]), M.Call("k", [new + "b", 2]), M.Release(end)]
            case "hand":
                body += [M.UseLock("hand", "acquire_eq", 1), load, M.Call("k", ["@n0", new])]
            case "for":
                body.append(constant(new, inner(new)))
            case "nest":
                body.append(constant(new, [constant(new + "a", inner(new, new + "a"))]))
            case "count":
                body += [load, M.For(new + "i", 0, new, 1, inner(new + "i"))]
            case "to":
                body.append(M.For(new, 0, rng.choice([2, *values]), 1, inner(new)))
            case "if":
                test = M.Let(new, "and", [n, 1]) if rng.random() < 0.5 else load
                cond = rng.choice([new, *values])
                body += [test, M.If(cond, inner(), inner() if rng.random() < 0.5 else [])]
            case "hold":  # (two objects held, and the branch moves on by one)
                body += [M.Acquire(end, [new + "a", new + "b"]), load,
                         M.If(new, [M.Release(end), M.Acquire(end, [new + "c", new + "d"])]), M.Call("k", [new + "b", n]),
                         M.Release(end, 2)]
    return body


def _log(d: M.Device, words: dict[str, int], shared: Collection[str]) -> list[str]:
    """What ``run`` logs, from the core's statements."""
    words = dict(words)
    ports, locks = {p.name: p for p in d.ports}, {k.name: k for k in d.locks}
    out: list[str] = []
    at, held, values = Counter[str](), Counter[str](), dict[str, int]()

    def value(x: int | str) -> int:
        return x if isinstance(x, int) else words[x[1:]] if x.startswith("@") else values[x]

    def go(body: list[M.Statement]) -> None:
        for s in body:
            if len(out) >= LINES:
                return
            if isinstance(s, M.Acquire):
                port = ports[s.end]
                if n := len(s.objects) - held[s.end]:
                    out.append(f"A {cores.lock_id(CORE, locks[port.acquire])} {n}")
                    written(words, shared)
                held[s.end] = len(s.objects)
                values.update((x, words[port.buffers[(at[s.end] + i) % len(port.buffers)]])
                              for i, x in enumerate(s.objects))
            elif isinstance(s, M.Release):
                out.append(f"R {cores.lock_id(CORE, locks[ports[s.end].release])} {s.count}")
                held[s.end] -= s.count
                at[s.end] += s.count
            elif isinstance(s, M.Call):
                out.append("k " + " ".join(str(value(a)) for a in s.args))
                written(words, shared)
            elif isinstance(s, M.UseLock):
                out.append(f"E {cores.lock_id(CORE, locks[s.lock])} {s.value}")
                written(words, shared)
            elif isinstance(s, M.Let):
                values[s.var] = value(s.args[0]) & value(s.args[1]) if s.op == "and" else value(s.args[0])
            elif isinstance(s, M.If):
                go(s.then if value(s.cond) else s.orelse)
            elif isinstance(s, M.For):
                for i in range(value(s.start), value(s.stop), value(s.step)):
                    values[s.var] = i
                    go(s.body)
            elif isinstance(s, M.Forever):
                while len(out) < LINES:
                    go(s.body)

    go(d.cores[0].body)
    return out[:LINES]


def test_any_body_does_what_its_statements_say(tmp_path: Path) -> None:
    """Random bodies of nested loops and branches over rings of two, three and four buffers, whose loop counts and
    conditions kernels write, and another core before it gives a lock."""
    def check(seed: int) -> None:
        rng = random.Random(seed)
        body = _any_body(rng, itertools.count(), [], 3)
        ends = [consumer([], buffers=n, name=name, prefix=name) for name, n in ENDS.items()]
        for i, (_, _, _, locks) in enumerate(ends):
            for lock in locks:
                lock.id = 2 * i + (lock.id or 0)
        counts = [M.Buffer(f"n{i}", CORE, I32) for i in range(COUNTS)]
        if seed % 2:
            body = [M.Forever([M.Call("k", ["@n0", -1]), *body])]
        d = M.Device("main", cores=[M.Core(CORE, body)], ports=[e[1] for e in ends],
                     buffers=[*counts, *(b for e in ends for b in e[2])],
                     locks=[M.Lock("hand", CORE, id=15), *(k for e in ends for k in e[3])], functions=dict(KERNEL))
        words, shared = {b.name: i if b in counts else 100 + i for i, b in enumerate(d.buffers)}, [b.name for b in counts]
        path = tmp_path / str(seed)
        path.mkdir()
        assert run(d, path, words, shared=shared) == _log(d, words, shared), f"seed {seed}"

    with ThreadPoolExecutor() as pool:
        list(pool.map(check, range(PROGRAMS)))


# --- values -----------------------------------------------------------------------------------------------------------


def test_operations_on_values(tmp_path: Path) -> None:
    """Values wrap around at 32 bits; comparisons, shifts and extrema are signed, of constants and of computed values."""
    cases: list[tuple[str, list[int | str], int]] = [
        ("add", [0x7FFFFFFF, 1], -(1 << 31)), ("sub", [0, 8], -8), ("mul", [0x10000, 0x10000], 0), ("and", [13, 6], 4),
        ("eq", [3, 3], 1), ("ne", [3, 3], 0), ("select", [0, 5, 6], 6), ("lt", [-1, 0], 1), ("le", [1, 0], 0),
        ("gt", [-1, 0], 0), ("ge", [0, 0], 1), ("max", [-8, 3], 3), ("min", [-8, 3], -8), ("shr", [-8, 1], -4),
        ("lt", [1 << 31, 0], 1)]
    body: list[M.Statement] = []
    for i, (op, args, _) in enumerate(cases):
        computed: list[int | str] = [f"%{i}_{k}" for k in range(len(args))]
        body += [M.Let(f"%{i}", op, args), M.Call("k", ["@x0", f"%{i}"]),
                 *(M.Let(f"%{i}_{k}", "add", [a, 0]) for k, a in enumerate(args)),
                 M.Let(f"%{i}c", op, computed), M.Call("k", ["@x0", f"%{i}c"])]
    assert {c[0] for c in cases} == set(cores.OPERATIONS)
    assert run(one_core(body), tmp_path, {"x0": 7}) == [f"k 7 {expected}" for *_, expected in cases for _ in range(2)]


def test_constants_are_words(tmp_path: Path) -> None:
    body: list[M.Statement] = [M.Call("k", ["@x0", n]) for n in ((1 << 32) - 1, 1 << 31, -(1 << 31))]
    assert run(one_core(body), tmp_path, {}) == ["k 0 -1", f"k 0 {-(1 << 31)}", f"k 0 {-(1 << 31)}"]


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


def test_an_end_goes_to_its_other_buffer_by_a_symbol() -> None:
    """The linker script defines it as the exclusive or of the two buffers' addresses."""
    d = one_core([M.Forever([acquire("%a"), M.Call("k", ["%a", 0]), M.Release("e")])])
    program = cores.source(M.Module([d]))
    assert program.turns["main", CORE] == {"x0": ("b0", "b1")}
    for buffer, address in zip(d.buffers, (0x400, 0x1C40, 0)):
        buffer.address = address
    region = alloc.DataRegion((0, 1024), (0x4000, 0x1000), tuple((b * 0x4000 + 0x3000, 0x1000) for b in range(4)), True)
    script = link.core_script(program, "main", CORE, region=region, kernels=False, buffers={b.name: b for b in d.buffers})
    assert "\nb1 = .;" in script and "\nx0 = 0x1840;" in script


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
    ([M.Call("k", ["@x0", 1 << 32])], NotImplementedError, "the constant 4294967296 as a i32"),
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


def test_refused_argument_of_another_type() -> None:
    d = one_core([M.Call("k", ["@h", 0])])
    d.buffers.append(M.Buffer("h", CORE, M.MemType((4,), "f32")))
    with pytest.raises(ValueError, match="argument 0 of k is a .* given a "):
        cores.source(M.Module([d]))


def test_refused_ports_of_one_name() -> None:
    d = one_core([])
    d.ports.append(d.ports[0])
    with pytest.raises(ValueError, match="two ports of one name"):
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

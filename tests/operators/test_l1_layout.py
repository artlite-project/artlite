"""``artlite.operators.l1_layout`` on small designs (no NPU): the memtile rings of ``ring_pools`` and the dealt rows of
``interleave_pools``, run as MLIR-AIE lowers them (``pin_l1_buffers``' placement checks: ``tests/test_txn.py``)."""

import re
from dataclasses import dataclass

import numpy as np
import pytest
from aie.ir import Location, Module
from aie.iron import Kernel, ObjectFifo, Program, Runtime, TaskGroup, Worker
from aie.iron.controlflow import range_
from aie.iron.dataflow import objectfifo
from aie.iron.device import NPU2, Tile
from aie.passmanager import PassManager

from artlite.operators.design import stream_walk
from artlite.operators.l1_layout import interleave_pools, ring_pools

WALK = [(8, 32), (2, 4), (4, 8), (4, 1)]  # a part of 256 elements as it comes in: rows of 4 x 4 swapped with their pairs
PART = 256
ROW = 8  # elements of a part's row (``_dealt``)


def _module(parts: int, repeat: int) -> Module:
    """A shim's objects of ``parts`` parts of PART elements into a memtile, each part re-laid (``WALK``) and sent to a core
    of its own ``repeat`` times (one part: the whole object, broadcast to two cores)."""
    obj, l1 = (np.ndarray[(n,), np.dtype[np.int32]] for n in (parts * PART, PART // 8))
    a = ObjectFifo(obj, name="a", depth=1, from_stream_per_cons=stream_walk(PART, WALK))
    split = a.cons().split([PART * r for r in range(parts)], tile=Tile(0, 1), depths=[2] * parts, obj_types=[l1] * parts,
                           names=[f"a1_{r}" for r in range(parts)], repeat_counts=[repeat] * parts) if parts > 1 else \
        [a.cons().forward(obj_type=l1, name="a1", depth=2, tile=Tile(0, 1), repeat_count=repeat)] * 2
    take = Kernel("take", "kernel.o", [l1])

    def core(f: object, k: object) -> None:
        for _ in range_(4):
            k(f.acquire(1))
            f.release(1)

    def seq(x: object, fill: object) -> None:
        tg = TaskGroup()
        fill.fill(x, group=tg)
        tg.finish()

    rt = Runtime(seq, [obj, a.prod(tile=Tile(0, 0))])
    return Program(NPU2(), rt, workers=[Worker(core, [f.cons(), take], tile=Tile(0, 2 + r))
                                        for r, f in enumerate(split)]).resolve_program()


def _dealt(parts: int, rows: int, depth: int) -> Module:
    """A shim's objects through a memtile to ``parts`` cores, a part of ``rows`` rows of ROW elements each, which leaves it
    in half rows, column by column; and the cores' parts back through it into the shim's objects."""
    obj, l1 = (np.ndarray[(n,), np.dtype[np.int32]] for n in (parts * rows * ROW, rows * ROW))
    a, b = (ObjectFifo(obj, name=n, depth=depth) for n in "ab")
    at = [rows * ROW * r for r in range(parts)]
    walk = [stream_walk(rows * ROW, [(2, ROW // 2), (rows, ROW), (ROW // 2, 1)])] * parts
    split = a.cons().split(at, tile=Tile(0, 1), depths=[2] * parts, obj_types=[l1] * parts,
                           names=[f"a1_{r}" for r in range(parts)], to_stream=walk)
    join = b.prod().join(at, tile=Tile(0, 1), depths=[2] * parts, obj_types=[l1] * parts,
                         names=[f"b1_{r}" for r in range(parts)], from_stream=walk)
    copy = Kernel("copy", "kernel.o", [l1, l1])

    def core(i: object, o: object, k: object) -> None:
        for _ in range_(4):
            k(i.acquire(1), o.acquire(1))
            i.release(1)
            o.release(1)

    def seq(x: object, y: object, fill: object, drain: object) -> None:
        tg = TaskGroup()
        fill.fill(x, group=tg)
        drain.drain(y, group=tg, wait=True)
        tg.finish()

    rt = Runtime(seq, [obj, obj, a.prod(tile=Tile(0, 0)), b.cons(tile=Tile(0, 0))])
    return Program(NPU2(), rt, workers=[Worker(core, [split[r].cons(), join[r].prod(), copy], tile=Tile(0, 2 + r))
                                        for r in range(parts)]).resolve_program()


@dataclass
class Bd:
    """A memtile BD: its buffer, its locks (name, value) and the elements it moves, in stream order."""

    buffer: str
    acquire: tuple[str, int]
    at: np.ndarray
    release: tuple[str, int]


def _lowered(module: Module) -> tuple[dict[tuple[str, int], list[Bd]], dict[str, int]]:
    """The BDs of the memtile's channels, each in the order of its loop, and the locks' initial values."""
    with module.context, Location.unknown():
        PassManager.parse("builtin.module(aie.device(aie-objectfifo-allocate,aie-objectfifo-lower-dmas))").run(
            module.operation)
    text = str(module)
    locks = {n: int(v) for n, v in re.findall(r"(%[\w]+) = aie\.lock\(%mem_tile_0_1[^{]*\{init = (\d+)", text)}
    body = text[text.index("aie.memtile_dma("):]
    body = body[:body.index("\n    }")]
    const = {n: int(v) for n, v in re.findall(r"(%\w+) = arith\.constant (\d+) : i32", body)}
    starts = {f"^{b}": (d, int(c)) for d, c, b in re.findall(r"aie\.dma_start\((MM2S|S2MM), (\d+), \^(\w+),", body)}
    blocks = {}
    for label, code in re.findall(r"(\^bb\d+):[^\n]*\n(.*?)(?=\n\s*\^bb|\Z)", body, re.DOTALL):
        bd = re.search(r"aie\.dma_bd\((%\w+) : memref<[^>]*> offset = (\d+) len = (\d+)"
                       r"(?: sizes = \[([\d, ]+)\] strides = \[([\d, ]+)\])?", code)
        if bd is None:
            continue
        uses = [(n, const[v]) for n, v in re.findall(r"aie\.use_lock\((%\w+), \w+, (%\w+)\)", code)]
        at = np.arange(int(bd[3]))
        if bd[4]:
            sizes, strides = ([int(x) for x in g.split(",")] for g in (bd[4], bd[5]))
            at = (np.indices(sizes).reshape(len(sizes), -1).T * strides).sum(1)
            assert at.size == int(bd[3])
        (acq, rel) = uses
        blocks[label] = Bd(bd[1], acq, int(bd[2]) + at, rel), re.search(r"aie\.next_bd (\^\w+)", code)[1]
    chains = {}
    for first, channel in starts.items():
        chain, label = [], first
        while True:
            bd, nxt = blocks[label]
            chain.append(bd)
            label = nxt
            if label == first:
                break
        chains[channel] = chain
    return chains, locks


@pytest.mark.parametrize(("parts", "repeat", "pieces"), [(3, 8, 4), (3, 1, 2), (2, 52, 4), (3, 5, 1), (1, 32, 4)])
def test_ring_pools(parts: int, repeat: int, pieces: int) -> None:
    """Every consumer gets its part of each object ``repeat`` times, whatever the order in which the channels run, and the
    next object's first pieces can come in while this one's last ones are still to be read."""
    module = _module(parts, repeat)
    assert ring_pools(module, {"other"}, pieces) == 0
    assert ring_pools(module, {"a"}, pieces) == 1
    chains, init = _lowered(module)
    (fill,), drains = ([k for k in chains if k[0] == d] for d in ("S2MM", "MM2S"))
    assert len(chains[fill]) == parts * pieces and [len(chains[k]) for k in drains] == [pieces] * parts
    objects, piece = 3, PART // pieces
    value = np.arange(objects * parts * PART).reshape(objects, parts, PART)  # (as the memtile holds them)
    walk = (np.indices([n for n, _ in WALK]).reshape(len(WALK), -1).T * [s for _, s in WALK]).sum(1)
    stream = [value[o, r][q * piece + walk[:piece]] for o in range(objects) for q in range(pieces) for r in range(parts)]
    rng, early = np.random.default_rng(pieces), False
    for order in range(20):  # (a channel's chance to run next: even, or the fill's or the drains' first)
        mem, locks = np.full(parts * PART, -1), dict(init)
        done, got = dict.fromkeys(chains, 0), {k: [] for k in drains}
        todo = {fill: len(stream), **dict.fromkeys(drains, objects * repeat * pieces)}
        while any(done[k] < n for k, n in todo.items()):
            ready = [k for k, n in todo.items() if done[k] < n
                     and locks[(b := chains[k][done[k] % len(chains[k])]).acquire[0]] >= b.acquire[1]]
            assert ready, f"deadlock after {done}"
            k = ready[int(rng.integers(len(ready)))] if order < 10 else sorted(ready, reverse=order % 2 == 0)[0]
            b = chains[k][done[k] % len(chains[k])]
            locks[b.acquire[0]] -= b.acquire[1]
            if k == fill:
                mem[b.at] = stream[done[k]]
                early |= done[k] % (parts * pieces) == 0 and done[k] > 0 and \
                    any(done[d] < done[k] // parts * repeat for d in drains)
            else:
                got[k].append(mem[b.at].copy())
            locks[b.release[0]] += b.release[1]
            done[k] += 1
        seen = {int(got[k][0][0]) // PART: np.concatenate(got[k]) for k in drains}
        assert sorted(seen) == list(range(parts))
        for r, x in seen.items():
            assert np.array_equal(x, np.repeat(value[:, r][:, None], repeat, 1).reshape(-1))
        assert locks == init
    assert early


def test_ring_pools_refuses() -> None:
    """Parts that are no whole number of pieces."""
    with pytest.raises(AssertionError, match="3 equal pieces"):
        ring_pools(_module(2, 2), {"a"}, 3)


@pytest.mark.parametrize(("parts", "rows", "depth"), [(4, 8, 1), (3, 4, 2), (2, 2, 3)])
def test_interleave_pools(parts: int, rows: int, depth: int) -> None:
    """The shim's whole rows reach the parts, each in its own walk, and the parts' rows come back as whole rows, whatever
    the order in which the channels run."""
    module = _dealt(parts, rows, depth)
    assert interleave_pools(module, {"other"}, ROW) == 0
    assert interleave_pools(module, {"a", "b"}, ROW) == 2
    chains, init = _lowered(module)
    objects = 5
    whole = np.arange(objects * rows * parts * ROW).reshape(objects, rows, parts, ROW)
    part = whole.transpose(2, 0, 1, 3).reshape(parts, objects, rows, 2, ROW // 2).swapaxes(2, 3).reshape(parts, -1)
    is_whole = {k: len(c) == (parts + 1) * depth for k, c in chains.items()}
    assert sorted((k[0], w) for k, w in is_whole.items()) == \
        [("MM2S", False)] * parts + [("MM2S", True), *[("S2MM", False)] * parts, ("S2MM", True)]
    stream = {k: whole.reshape(-1) if w else part[chains[k][0].at.min() // (rows * ROW)] for k, w in is_whole.items()}
    rng = np.random.default_rng(parts)
    for order in range(20):  # (a channel's chance to run next: even, or the first or the last by name)
        mem = {b.buffer: np.full(parts * rows * ROW, -1) for c in chains.values() for b in c}
        locks, done, moved = dict(init), dict.fromkeys(chains, 0), dict.fromkeys(chains, 0)
        while any(moved[k] < x.size for k, x in stream.items()):
            ready = [k for k, x in stream.items() if moved[k] < x.size
                     and locks[(b := chains[k][done[k] % len(chains[k])]).acquire[0]] >= b.acquire[1]]
            assert ready, f"deadlock after {done}"
            k = ready[int(rng.integers(len(ready)))] if order < 10 else sorted(ready, reverse=order % 2 == 0)[0]
            b = chains[k][done[k] % len(chains[k])]
            locks[b.acquire[0]] -= b.acquire[1]
            x = stream[k][moved[k]:moved[k] + b.at.size]
            if k[0] == "S2MM":
                mem[b.buffer][b.at] = x
            else:
                assert np.array_equal(mem[b.buffer][b.at], x), (order, k, done)
            locks[b.release[0]] += b.release[1]
            done[k] += 1
            moved[k] += b.at.size
        assert locks == init


@pytest.mark.parametrize("emits", [None, 4, 16])
def test_padded_walk_size(emits: int | None) -> None:
    """The relaxed walk-size check (``design.install_iron_patches``) of a padded walk: whole objects of it pass, and so
    does a walk over a link's stream, for which IRON gives no object size (None)."""
    walk = stream_walk(8, [(2, 4), (4, 1)], pad=[(0, 0), (0, 4)])
    objectfifo._check_walk_size(walk, [8], emits, "a walk")


def test_padded_walk_size_refuses() -> None:
    walk = stream_walk(8, [(2, 4), (4, 1)], pad=[(0, 0), (0, 4)])
    with pytest.raises(ValueError, match="emits 16 elements"):
        objectfifo._check_walk_size(walk, [8], 5, "a walk")
